"""Run registry of a sweep: one row per grid point (config, seed, status, valid or not and why, final metrics, cost,
host, times, paths), plus one row per crash over every attempt of every run.

    python registry.py <sweep_dir> [--valid-out FILE]

Reads each run's run_info.json, attempts.jsonl, crash.json, metrics.csv and eval.csv (python/train.py writes them).
Writes <sweep>/analysis/registry.csv, registry.json and crashes.csv; --valid-out also writes the valid runs, one per
line (run_sweep.sh uses it as eval/logs/valid_runs.txt).

status   completed | crashed | diverged | killed | lost | not_started
         lost = run_info.json still says "running" but the training job is over: the process was killed without
         notice (SIGKILL after the Slurm time limit, out of memory, node failure); see the Slurm log
valid    completed, every planned eval present, the last metrics row at the planned iteration, no NaN/Inf anywhere.
         Whether a run learned (last-5 eval win rate >= LEARN_MIN, default 0.5) is the separate column `learned`.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

LEARN_MIN = float(os.environ.get("LEARN_MIN", 0.5))


def read_csv(path):
    """Columns of a CSV as lists (numbers as floats where they parse), or None."""
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        col = []
        for r in rows:
            try:
                col.append(float(r[k]))
            except (TypeError, ValueError):
                col.append(r[k])
        out[k] = col
    return out


def num(col):
    return np.array([x if isinstance(x, float) else math.nan for x in col], float)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def swept_keys(grid):
    return [k for k in grid[0] if k not in ("point", "task", "run_name")] if grid else []


def last5(e, key="win_rate"):
    if not e or key not in e:
        return math.nan
    it, v = num(e["iter"]), num(e[key])
    sel = it > 0
    v = v[sel][-5:]
    return float(np.mean(v)) if len(v) else math.nan


def run_record(sw, g, keys):
    name = g["run_name"]
    d = os.path.join(sw, name)
    info = read_json(os.path.join(d, "run_info.json")) or {}
    crash = read_json(os.path.join(d, "crash.json"))
    m, e = read_csv(os.path.join(d, "metrics.csv")), read_csv(os.path.join(d, "eval.csv"))
    done, diverged = os.path.isfile(os.path.join(d, "DONE")), os.path.isfile(os.path.join(d, "DIVERGED"))

    status = info.get("status")
    if not os.path.isdir(d) or (not info and not m):
        status = "not_started"
    elif status is None:
        status = "completed" if done else "lost"      # a run from before run_info.json existed
    elif status == "running":
        status = "lost"
    if diverged:
        status = "diverged"

    planned = info.get("iterations_planned")
    if planned is None:
        try:
            import yaml
            planned = int(yaml.safe_load(open(os.path.join(d, "config.yaml")))["train"]["iterations"])
        except Exception:
            planned = None
    last_it = int(num(m["iter"])[-1]) if m and m.get("iter") else 0
    eval_its = sorted(int(x) for x in num(e["iter"])) if e and e.get("iter") else []
    eval_every = None
    try:
        import yaml
        tr = yaml.safe_load(open(os.path.join(d, "config.yaml")))["train"]
        eval_every = int(tr["eval_every"])
    except Exception:
        pass
    want_evals = set(range(eval_every, planned + 1, eval_every)) | {planned} if planned and eval_every else set()
    missing_evals = sorted(want_evals - set(eval_its))
    nonfinite = [k for src in (m or {}, e or {}) for k, v in src.items()
                 if k not in ("mode",) and np.any(~np.isfinite(num(v)) & np.array([isinstance(x, float) for x in v]))]

    why = []
    if status == "crashed":
        why.append(f"crashed at iter {(info.get('crash') or {}).get('iteration', '?')} ({info.get('reason', '?')})")
    elif status == "diverged":
        why.append(f"diverged (NaN/Inf) at iter {(info.get('divergence') or {}).get('iteration', last_it)}")
    elif status == "lost":
        why.append(f"lost: killed without notice after iter {last_it} (time limit, OOM or node failure; see the Slurm log)")
    elif status == "killed":
        why.append(f"killed after iter {last_it} ({info.get('reason', 'SIGTERM')})")
    elif status != "completed":
        why.append(status)
    if status == "completed":
        if not done:
            why.append("no DONE file")
        if planned and last_it != planned:
            why.append(f"metrics stop at iter {last_it} of {planned}")
        if missing_evals:
            why.append(f"missing evals at {missing_evals[:5]}{'...' if len(missing_evals) > 5 else ''}")
        if nonfinite:
            why.append(f"NaN/Inf in {', '.join(sorted(set(nonfinite))[:5])}")
    valid = status == "completed" and not why

    def tail(col, n=100):
        if not m or col not in m:
            return math.nan
        v = num(m[col])[-n:]
        return float(np.nanmean(v)) if len(v) else math.nan

    ev = lambda k: float(num(e[k])[-1]) if e and k in e and len(e[k]) else math.nan
    attempts = []
    p = os.path.join(d, "attempts.jsonl")
    if os.path.isfile(p):
        for line in open(p):
            try:
                attempts.append(json.loads(line))
            except ValueError:
                pass
    l5 = last5(e)
    rec = {
        "run": name, **{k: g[k] for k in keys}, "status": status, "valid": valid, "why_not_valid": "; ".join(why),
        "learned": bool(np.isfinite(l5) and l5 >= LEARN_MIN),
        "iterations_done": last_it, "iterations_planned": planned,
        "final_iter": eval_its[-1] if eval_its else None,
        "final_win_rate": ev("win_rate"), "final_margin": ev("margin"), "final_norm_margin": ev("norm_margin"),
        "final_sampled_win_rate": ev("s_win_rate"),
        "last5_win_rate": l5, "last5_margin": last5(e, "margin"), "last5_sampled_win_rate": last5(e, "s_win_rate"),
        "iter0_win_rate": float(num(e["win_rate"])[0]) if e and eval_its and eval_its[0] == 0 else math.nan,
        "train_win_last100": tail("win_rate"), "explained_var_last100": tail("explained_var"),
        "entropy_norm_last100": tail("entropy_norm"), "p_max_last100": tail("p_max_mean"),
        "steps_per_round_mean": tail("steps_per_round", 10 ** 9),
        "cum_games": info.get("cum_games", tail("cum_games", 1)), "cum_steps": info.get("cum_steps", tail("cum_steps", 1)),
        "duration_h": (info["duration_s"] / 3600) if info.get("duration_s") else math.nan,
        "time_rollout_s": float(np.nansum(num(m["time_rollout"]))) if m and "time_rollout" in m else math.nan,
        "time_update_s": float(np.nansum(num(m["time_update"]))) if m and "time_update" in m else math.nan,
        "time_eval_s": float(np.nansum(num(e["time_eval"]))) if e and "time_eval" in e else math.nan,
        "host": info.get("host"), "slurm_job": (info.get("slurm") or {}).get("array_job_id") or (info.get("slurm") or {}).get("job_id"),
        "slurm_task": (info.get("slurm") or {}).get("array_task_id"),
        "start_time": info.get("start_time"), "end_time": info.get("end_time"),
        "git_commit": (info.get("git") or {}).get("commit"), "git_dirty": (info.get("git") or {}).get("dirty"),
        "crash_iteration": (info.get("crash") or {}).get("iteration"), "crash_phase": (info.get("crash") or {}).get("phase"),
        "crash_error": (info.get("crash") or {}).get("error"), "crash_java_error": (info.get("crash") or {}).get("java_error"),
        "crash_game_seed": (info.get("crash") or {}).get("game_seed"),
        "diverged_at": (info.get("divergence") or {}).get("iteration"),
        "attempts": len(attempts) + (1 if info else 0),
        "run_dir": d, "checkpoint": os.path.join(d, "latest.pkl") if os.path.isfile(os.path.join(d, "latest.pkl")) else "",
    }
    crashes = []
    for i, a in enumerate(attempts + ([info] if info else [])):
        c = a.get("crash")
        st = a.get("status")
        if st == "running" and i < len(attempts):
            st = "lost"
        if st in ("crashed", "lost", "killed", "diverged") or c:
            crashes.append({"run": name, **{k: g[k] for k in keys}, "attempt": i + 1, "status": st,
                            "iteration": (c or {}).get("iteration", (a.get("divergence") or {}).get("iteration", a.get("iterations_done"))),
                            "phase": (c or {}).get("phase"), "error": (c or {}).get("error"),
                            "java_error": (c or {}).get("java_error"), "game_seed": (c or {}).get("game_seed"),
                            "n_actions": (c or {}).get("n_actions"), "host": a.get("host"), "reason": a.get("reason")})
    return rec, crashes


def build(sw):
    with open(os.path.join(sw, "grid.tsv")) as f:
        grid = list(csv.DictReader(f, delimiter="\t"))
    keys = swept_keys(grid)
    recs, crashes = [], []
    for g in grid:
        r, c = run_record(sw, g, keys)
        recs.append(r)
        crashes += c
    return keys, recs, crashes


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r)) if rows else ["run"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir")
    ap.add_argument("--valid-out")
    a = ap.parse_args()
    sw = os.path.abspath(a.sweep_dir)
    keys, recs, crashes = build(sw)
    out = os.path.join(sw, "analysis")
    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, "registry.csv"), recs)
    write_csv(os.path.join(out, "crashes.csv"), crashes)
    with open(os.path.join(out, "registry.json"), "w") as f:
        json.dump({"swept": keys, "runs": recs, "crashes": crashes}, f, indent=1, default=str)
    if a.valid_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.valid_out)), exist_ok=True)
        with open(a.valid_out, "w") as f:
            f.write("".join(r["run"] + "\n" for r in recs if r["valid"]))
    by = {}
    for r in recs:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print(f"registry: {len(recs)} runs ({', '.join(f'{v} {k}' for k, v in by.items())}), "
          f"{sum(r['valid'] for r in recs)} valid, {len(crashes)} crash/kill records -> {out}/registry.csv, crashes.csv")


if __name__ == "__main__":
    sys.exit(main())
