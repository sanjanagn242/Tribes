"""Expands a sweep.yaml (see the comments there) into grid points for train.sbatch.

    python sweep_grid.py sweep.yaml --grid --nodes N      grid.tsv: point, task, run_name, one column per swept key
    python sweep_grid.py sweep.yaml --task K --nodes N    task K's points, one per line, tab-separated:
                                                          point, run_name, then the train.sh arguments of that run
    add --quick (QUICK_TEST=1) to leave out episodes_per_iter and the train options, so train.sh's tiny settings hold
"""
import argparse
import itertools
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_CONFIG = os.path.join(HERE, "..", "python", "config.yaml")
TRAIN_OPTIONS = {"iterations", "log_every", "eval_every", "eval_games", "eval_seed", "seed", "init", "java_heap", "no_plot"}


def die(msg):
    sys.exit(f"sweep config error: {msg}")


def number(v):
    """YAML reads 1e-3 as a string: make it a float."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def fmt_name(v):
    """Value as it appears in a run name: 0, 0.95, 1e-3, 64-64."""
    if isinstance(v, (list, tuple)):
        return "-".join(fmt_name(x) for x in v)
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        if v != 0 and abs(v) < 1e-2:
            m, e = f"{v:e}".split("e")
            return f"{m.rstrip('0').rstrip('.')}e{int(e)}"
        return f"{v:g}"
    return str(v)


def load(path):
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    unknown = set(doc) - {"config", "train"}
    if unknown:
        die(f"top-level sections must be config and train, got {sorted(unknown)}")
    with open(BASE_CONFIG) as f:
        base_keys = set(yaml.safe_load(f))

    params = []       # (section, key, spec) in file order
    for section in ("config", "train"):
        for key, spec in (doc.get(section) or {}).items():
            if section == "config" and key not in base_keys:
                die(f"config.{key} is not a key of python/config.yaml ({', '.join(sorted(base_keys))})")
            if section == "train" and key not in TRAIN_OPTIONS:
                die(f"train.{key} is not a train.py option ({', '.join(sorted(TRAIN_OPTIONS))})")
            params.append((section, key, spec))

    keys = {k for _, k, _ in params}
    swept, fixed, tied = [], {}, {}
    for section, key, spec in params:
        if isinstance(spec, dict) and "sweep" not in spec and "name" not in spec:
            fixed[key] = spec   # a mapping-valued setting (acgae_models), not a sweep
        elif isinstance(spec, dict):
            if "sweep" not in spec or set(spec) - {"sweep", "name"}:
                die(f"{key}: a mapping must be {{sweep: [...], name: ...}}, got {spec}")
            values = spec["sweep"]
            if not isinstance(values, list) or not values:
                die(f"{key}: sweep must be a non-empty list")
            swept.append((key, str(spec.get("name", key)), [number(v) for v in values]))
        elif isinstance(spec, str) and spec.startswith("="):
            target = spec[1:].strip()
            if target not in keys or target == key:
                die(f"{key}: tied to unknown key {target!r}")
            tied[key] = target
        else:
            fixed[key] = number(spec)
    for key, target in tied.items():
        if target in tied:
            die(f"{key}: tied to {target}, which is itself tied")
    section_of = {k: s for s, k, _ in params}
    return swept, fixed, tied, section_of


def points(swept, fixed, tied):
    """[(run_name, {key: value})] over the cartesian product, first swept key slowest."""
    out, names = [], set()
    for combo in itertools.product(*(vals for _, _, vals in swept)):
        values = dict(fixed)
        values.update({key: v for (key, _, _), v in zip(swept, combo)})
        for key, target in tied.items():
            values[key] = values[target]
        name = "_".join(f"{n}{fmt_name(v)}" for (_, n, _), v in zip(swept, combo)) or "run"
        if name in names:
            die(f"two grid points are both named {name!r}: give the swept keys distinct values or names")
        names.add(name)
        out.append((name, values))
    return out


def run_args(values, section_of, quick):
    sets, opts = [], []
    for key, v in values.items():
        if section_of[key] == "config":
            if quick and key == "episodes_per_iter":
                continue
            text = v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))
            sets.append(f"{key}={text}")
        elif not quick or key in ("seed", "eval_seed", "init", "java_heap"):
            if key == "no_plot":
                opts += ["--no_plot"] if v else []
            elif v is not None:
                opts += [f"--{key}", str(v)]
    return (["--set"] + sets if sets else []) + opts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--nodes", type=int, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grid", action="store_true")
    mode.add_argument("--task", type=int)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    swept, fixed, tied, section_of = load(args.config)
    grid = points(swept, fixed, tied)
    if args.grid:
        print("\t".join(["point", "task", "run_name"] + [k for k, _, _ in swept]))
        for p, (name, values) in enumerate(grid):
            print("\t".join([str(p), str(p % args.nodes + 1), name] + [fmt_name(values[k]) for k, _, _ in swept]))
    else:
        for p in range(args.task - 1, len(grid), args.nodes):
            name, values = grid[p]
            print("\t".join([str(p), name] + run_args(values, section_of, args.quick)))


if __name__ == "__main__":
    main()
