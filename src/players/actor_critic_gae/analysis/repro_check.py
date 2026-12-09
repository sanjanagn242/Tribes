"""Reproducibility check: compares a run with a rerun of the same config and seed, iteration by iteration.

    python repro_check.py <original_run_dir> <rerun_dir> [out.json]

Compares metrics.csv and eval.csv on their common iterations, every column except timings. Reports for each file
whether the rerun is bit-identical, the first iteration where they differ and the largest absolute difference per
column. (Opponent search in Tribes copies game states with unseeded Random()s, so OSLA/MCTS games may not replay
exactly: then the first differing iteration says how far the runs agree.)
"""
import csv
import json
import math
import os
import sys


def rows(path):
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return {int(float(r["iter"])): r for r in csv.DictReader(f)}


def compare(a, b):
    its = sorted(set(a) & set(b))
    if not its:
        return {"iterations_compared": 0}
    cols = [c for c in a[its[0]] if c != "iter" and not c.startswith("time") and c in b[its[0]]]
    maxdiff, first = {}, None
    for it in its:
        for c in cols:
            x, y = a[it][c], b[it][c]
            if x == y:
                continue
            try:
                d = abs(float(x) - float(y))
            except ValueError:
                d = math.inf
            if math.isnan(d) and math.isnan(float(x)) and math.isnan(float(y)):
                continue
            maxdiff[c] = max(maxdiff.get(c, 0.0), d)
            first = it if first is None else min(first, it)
    return {"iterations_compared": len(its), "first_iter": its[0], "last_iter": its[-1],
            "identical": not maxdiff, "first_differing_iter": first,
            "max_abs_diff": dict(sorted(maxdiff.items(), key=lambda kv: -kv[1]))}


def main():
    orig, rerun = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else None
    res = {"original": os.path.abspath(orig), "rerun": os.path.abspath(rerun)}
    for f in ("metrics.csv", "eval.csv"):
        res[f] = compare(rows(os.path.join(orig, f)), rows(os.path.join(rerun, f)))
    infos = [json.load(open(p)) if os.path.isfile(p) else {} for p in
             (os.path.join(orig, "run_info.json"), os.path.join(rerun, "run_info.json"))]
    res["hosts"] = [i.get("host") for i in infos]
    res["cpus"] = [i.get("cpu") for i in infos]
    res["reproducible"] = all(res[f].get("identical") for f in ("metrics.csv", "eval.csv")
                              if res[f].get("iterations_compared"))
    for f in ("metrics.csv", "eval.csv"):
        r = res[f]
        if not r.get("iterations_compared"):
            print(f"{f}: nothing to compare")
        elif r["identical"]:
            print(f"{f}: identical over iterations {r['first_iter']}-{r['last_iter']} ({r['iterations_compared']} rows)")
        else:
            top = list(r["max_abs_diff"].items())[:5]
            print(f"{f}: differs from iteration {r['first_differing_iter']}; largest |diff|: "
                  + ", ".join(f"{k} {v:.3g}" for k, v in top))
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
