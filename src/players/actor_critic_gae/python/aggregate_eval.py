"""Seed-averaged head-to-head results of a sweep's runs against every opponent it was evaluated against.

    python aggregate_eval.py <sweep>/eval [--runs FILE]

Layout of <sweep>/eval/ (as slurm/eval_sweep.sh makes it):
    RESULTS.md, results_by_setting.tsv, results.png     written here: what to look at
    vs_<opponent>/summary.tsv (+ plots, logs/)          one eval_vs.sh output dir per opponent
    logs/                                               everything else: tournament_eval.json, runs.txt, Slurm logs

Runs are named <setting>_s<seed> (e.g. lam0.9_lr1e-3_s2). Per setting and opponent: mean over its seeds of win rate
and mean final scores, with a 95% Student-t interval across seeds. The seeds column reads "<with a result>/<counted>
counted of <trained in the grid>". Only the runs listed in --runs are counted
(default: the first of logs/valid_runs.txt, logs/runs.txt, logs/completed_runs.txt that exists; else every model
in the summaries). Settings are ordered as in <sweep>/grid.tsv when it exists.
"""
import argparse
import csv
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
RUN = re.compile(r"^(.+)_s(\d+)$")
TOKEN = re.compile(r"^([A-Za-z]+)(.+)$")
LABEL = {"lam": "λ", "b": "β", "g": "γ"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9", "#e0457b", "#5c6b7a"]


def mci(xs):
    if not xs:
        return float("nan"), float("nan")
    m = float(np.mean(xs))
    if len(xs) < 2:
        return m, float("nan")
    t = T95.get(len(xs) - 1, 1.96)
    return m, t * float(np.std(xs, ddof=1)) / math.sqrt(len(xs))


def ci(m, h, d=3):
    if not np.isfinite(m):
        return "–"
    return f"{m:.{d}f} ± {h:.{d}f}" if np.isfinite(h) else f"{m:.{d}f} (n=1)"


UNTRAINED = "untrained"     # run_sweep.sh's untrained_s<seed> models: each seed's iteration-0 network


def params(setting):
    """lam0.9_lr1e-3 -> [("lam", "0.9"), ("lr", "1e-3")]."""
    if setting == UNTRAINED:
        return []
    out = []
    for tok in setting.split("_"):
        m = TOKEN.match(tok)
        out.append((m.group(1), m.group(2)) if m else (tok, ""))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", help="<sweep>/eval")
    ap.add_argument("--runs", help="file listing the runs to count, one per line")
    args = ap.parse_args()
    E = os.path.abspath(args.eval_dir)
    logs = os.path.join(E, "logs")
    sweep_dir = os.path.dirname(E)
    sweep = os.path.basename(sweep_dir)

    opps = sorted(d[3:] for d in os.listdir(E) if d.startswith("vs_") and os.path.isfile(os.path.join(E, d, "summary.tsv")))
    if not opps:
        raise SystemExit(f"no vs_*/summary.tsv in {E}")

    runs_file = args.runs or next((p for p in (os.path.join(logs, f) for f in ("valid_runs.txt", "runs.txt", "completed_runs.txt"))
                                   if os.path.isfile(p)), None)
    listed = [l.strip() for l in open(runs_file) if l.strip()] if runs_file else None

    res = {}   # (opp, run) -> dict
    for opp in opps:
        for r in csv.DictReader(open(os.path.join(E, f"vs_{opp}", "summary.tsv")), delimiter="\t"):
            if (listed is not None and r["model"] not in listed) or not r["games"] or r["games"] == "FAILED":
                continue
            n, a, o = int(r["games"]), float(r["acgae_score"]), float(r["opp_score"])
            res[(opp, r["model"])] = {"n": n, "win": int(r["acgae_wins"]) / n, "a": a, "o": o,
                                      "margin": a - o, "nmargin": (a - o) / (a + o) if a + o else 0.0}
    runs = listed if listed is not None else sorted({run for _, run in res})

    # settings, in grid order when the sweep has a grid.tsv
    seeds_of = {}
    for run in runs:
        m = RUN.match(run)
        setting = m.group(1) if m else run
        seeds_of.setdefault(setting, []).append(run)
    order, in_grid = [], {}   # in_grid: setting -> number of seeds the sweep trained
    grid = os.path.join(sweep_dir, "grid.tsv")
    if os.path.isfile(grid):
        for r in csv.DictReader(open(grid), delimiter="\t"):
            m = RUN.match(r["run_name"])
            s = m.group(1) if m else r["run_name"]
            in_grid[s] = in_grid.get(s, 0) + 1
            if s in seeds_of and s not in order:
                order.append(s)
    order += sorted(s for s in seeds_of if s not in order)
    if not order:
        # e.g. no run passed the checks: say so instead of leaving older results looking current
        for f in ("results_by_setting.tsv", "results.png"):
            if os.path.isfile(os.path.join(E, f)):
                os.remove(os.path.join(E, f))
        why = f"`logs/{os.path.basename(runs_file)}` lists no runs" if runs_file else "no run has a result"
        open(os.path.join(E, "RESULTS.md"), "w").write(
            f"# Head-to-head eval of the {sweep} runs vs {', '.join(opps)}\n\nNo runs counted: {why}. "
            f"Every evaluated run's results are in `vs_<opponent>/summary.tsv`.\n")
        print(f"no runs counted ({why}): wrote a RESULTS.md saying so in {E}")
        return
    keys = [k for k, _ in params(next((s for s in order if s != UNTRAINED), order[0]))]
    pv = lambda s, k: dict(params(s)).get(k, UNTRAINED if s == UNTRAINED else "")

    rows = []
    for opp in opps:
        for s in order:
            got = [res[(opp, run)] for run in seeds_of[s] if (opp, run) in res]
            n_grid = in_grid.get(s, len(seeds_of[s]))
            row = {"opp": opp, "setting": s, **{k: pv(s, k) for k in keys}, "seeds": f"{len(got)}/{len(seeds_of[s])} counted of {n_grid}",
                   "games": sum(g["n"] for g in got)}
            for k in ("win", "a", "o", "margin", "nmargin"):
                row[k], row[k + "_h"] = mci([g[k] for g in got])
            rows.append(row)

    cols = ["opp", *keys, "seeds", "games", "win", "win_h", "a", "a_h", "o", "o_h", "margin", "margin_h", "nmargin", "nmargin_h"]
    with open(os.path.join(E, "results_by_setting.tsv"), "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(k, "")) for k in cols) + "\n")

    # ---- RESULTS.md
    games = sorted({g["n"] for g in res.values()})
    setup = ""
    cfg_path = os.path.join(logs, "tournament_eval.json")
    if os.path.isfile(cfg_path):
        cfg = json.load(open(cfg_path))
        n_lv, reps = len(cfg.get("Level Seeds", [])), cfg.get("Repetitions", 1)
        setup = (f"{cfg.get('Game Mode', '?')}-mode games: {n_lv} fixed level seeds × {reps}"
                 f"{', alternating seats' if cfg.get('Shift Tribes') else ''} (`logs/tournament_eval.json`). ")
    hdr = [LABEL.get(k, k) for k in keys]
    L = [f"# Head-to-head eval of the {sweep} runs vs {', '.join(opps)}\n",
         f"{'/'.join(map(str, games))} games per run and opponent. {setup}"
         f"The greedy policy uses each run's final checkpoint (`latest.pkl`). Runs counted: "
         f"{len(runs)}{f' (`logs/{os.path.basename(runs_file)}`)' if runs_file else ''}.",
         "Values are means over each setting's seeds, ± a 95% t-interval across seeds. Scores are final game scores "
         "from Tournament. Normalised margin = (own − opp) / (own + opp).\n"]
    for opp in opps:
        rs = sorted([r for r in rows if r["opp"] == opp],
                    key=lambda r: (-r["win"] if np.isfinite(r["win"]) else 9, -r["margin"] if np.isfinite(r["margin"]) else 0))
        L.append(f"## vs {opp}\n")
        L.append("| rank | " + " | ".join(hdr) + " | seeds | games | win rate | AC-GAE score | opponent score | margin | normalised margin |")
        L.append("|---|" + "---|" * len(hdr) + "---|---|---|---|---|---|---|")
        for i, r in enumerate(rs, 1):
            L.append(f"| {i} | " + " | ".join(r[k] for k in keys) + f" | {r['seeds']} | {r['games']} | {ci(r['win'], r['win_h'])} | "
                     f"{ci(r['a'], r['a_h'], 0)} | {ci(r['o'], r['o_h'], 0)} | {ci(r['margin'], r['margin_h'], 0)} | "
                     f"{ci(r['nmargin'], r['nmargin_h'])} |")
        L.append("")
    L.append("## Per run\n")
    L.append("| run | " + " | ".join(f"vs {o}: games / win rate / score own–opp" for o in opps) + " |")
    L.append("|---|" + "---|" * len(opps))
    for run in runs:
        cells = [f"{g['n']} / {g['win']:.2f} / {g['a']:.0f}–{g['o']:.0f}" if (g := res.get((o, run))) else "–" for o in opps]
        L.append(f"| {run} | " + " | ".join(cells) + " |")
    open(os.path.join(E, "RESULTS.md"), "w").write("\n".join(L) + "\n")

    # ---- results.png: normalised margin per setting, seeds as dots, one panel per opponent, colour = first parameter
    first = list(dict.fromkeys(pv(s, keys[0]) for s in order)) if keys else [""]
    col = {v: COLORS[i % len(COLORS)] for i, v in enumerate(first)}
    fig, axes = plt.subplots(1, len(opps), figsize=(6.5 * len(opps), 4.5), sharey=True, squeeze=False)
    for ax, opp in zip(axes[0], opps):
        for i, s in enumerate(order):
            pts = [res[(opp, run)]["nmargin"] for run in seeds_of[s] if (opp, run) in res]
            c = "#999999" if s == UNTRAINED else col[pv(s, keys[0]) if keys else ""]
            if pts:
                ax.scatter([i] * len(pts), pts, s=28, color=c, zorder=3, edgecolor="white", linewidth=1)
                ax.plot([i - 0.3, i + 0.3], [np.mean(pts)] * 2, color=c, lw=2.5)
        ax.axhline(0, color="#666666", lw=1, ls="--")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([("\n".join(f"{LABEL.get(k, k)}{v}" for k, v in params(s)) or s) for s in order], fontsize=7)
        ax.set_title(f"vs {opp}: normalised score margin (dots = seeds, bar = mean)")
        ax.grid(axis="y", color="#e4e4e4")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("(own − opp) / (own + opp)")
    fig.tight_layout()
    fig.savefig(os.path.join(E, "results.png"), dpi=110)
    print(f"wrote RESULTS.md, results_by_setting.tsv, results.png in {E}; {len(res)} run results")


if __name__ == "__main__":
    main()
