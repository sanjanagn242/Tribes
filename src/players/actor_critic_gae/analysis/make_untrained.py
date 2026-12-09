"""Makes <sweep>/untrained_s<seed>/ for every seed of the grid: that seed's iteration-0 network (ac_000000.pkl of the
first run with the seed; the init depends only on the seed and the network sizes) as a finished "run" with latest.pkl,
config.yaml and DONE, so that slurm/eval_sweep.sh plays it against the test opponents like any other model.

    python make_untrained.py <sweep_dir>
"""
import csv
import os
import shutil
import sys


def main():
    sw = sys.argv[1]
    grid = list(csv.DictReader(open(os.path.join(sw, "grid.tsv")), delimiter="\t"))
    if not grid or "seed" not in grid[0]:
        print("untrained baselines: the grid sweeps no seed column, skipped")
        return
    made = []
    for seed in dict.fromkeys(g["seed"] for g in grid):
        out = os.path.join(sw, f"untrained_s{seed}")
        if os.path.isfile(os.path.join(out, "DONE")):
            continue
        for g in grid:
            src = os.path.join(sw, g["run_name"])
            if g["seed"] == seed and os.path.isfile(os.path.join(src, "ac_000000.pkl")):
                os.makedirs(out, exist_ok=True)
                shutil.copy(os.path.join(src, "ac_000000.pkl"), os.path.join(out, "latest.pkl"))
                shutil.copy(os.path.join(src, "config.yaml"), os.path.join(out, "config.yaml"))
                with open(os.path.join(out, "SOURCE"), "w") as f:
                    f.write(f"iteration-0 network of {g['run_name']}\n")
                open(os.path.join(out, "DONE"), "w").close()
                made.append(os.path.basename(out))
                break
    print(f"untrained baselines: {len(made)} made" + (f" ({', '.join(made)})" if made else ""))


if __name__ == "__main__":
    main()
