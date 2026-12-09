#!/usr/bin/env python3
"""
Merge several round_robin.py runs into one summary.

Each run directory holds one <i>-<A>_vs_<j>-<B>.out per pair. When the same pair appears in more than one directory,
the one from the LAST directory given wins (so list older runs first, reruns after). Results are counted game by game
from the .out files, so a pair that is still running (or was cut off) is included with the games it has finished.

Usage (from anywhere):
    python3 merge_round_robin.py results/round_robin_20261201_003119 results/round_robin_20261201_095541
    python3 merge_round_robin.py OLD NEW --out results/my_merged     # default: results/round_robin_merged_<timestamp>

Writes summary.txt / summary.csv (same format as round_robin.py) plus sources.txt (which directory each pair came from).
"""
import argparse
import os
import re
import sys
import time

from round_robin import REPO, write_summary

PAIR_RE = re.compile(r"^(\d+)-(.+)_vs_(\d+)-(.+)\.out$")
# Playing with [0:MCTS(XIN_XI), 1:TBETS(IMPERIUS)] (1/100)   -> pair player id per tribe
PLAYING_RE = re.compile(r"^Playing with \[(.*)\] \(\d+/(\d+)\)")
SEAT_RE = re.compile(r"(\d+):[^,(]+\(([A-Z_]+)\)")
GAME_END_RE = re.compile(r"^(\d+); Game Results:")
#  #1: Tribe IMPERIUS (TBETSAgent): WIN, 8388 points; ...
TRIBE_RESULT_RE = re.compile(r"^\s*#\d+: Tribe ([A-Z_]+) \([^)]*\): (WIN|LOSS|DRAW|INCOMPLETE)\w*, (-?\d+) points")


def parse_pair(path):
    """Counts the finished games in one pair's .out file.
    Returns (results, rounds, expected_games): results as in round_robin.run_pair."""
    stats = {0: {"games": 0, "wins": 0, "score_sum": 0.0}, 1: {"games": 0, "wins": 0, "score_sum": 0.0}}
    rounds = []
    expected = None
    seats, game_rounds, game = None, None, {}

    def finish():
        if seats and game_rounds is not None and len(game) == len(seats):
            for tribe, (outcome, score) in game.items():
                s = stats[seats[tribe]]
                s["games"] += 1
                s["wins"] += outcome == "WIN"
                s["score_sum"] += score
            rounds.append(game_rounds)

    with open(path) as f:
        for line in f:
            m = PLAYING_RE.match(line)
            if m:
                finish()  # the previous game, if it completed
                seats = {tribe: int(pid) for pid, tribe in SEAT_RE.findall(m.group(1))}
                expected = int(m.group(2))
                game_rounds, game = None, {}
                continue
            m = GAME_END_RE.match(line)
            if m:
                game_rounds = int(m.group(1))
                continue
            m = TRIBE_RESULT_RE.match(line)
            if m and seats and game_rounds is not None and m.group(1) in seats:
                game[m.group(1)] = (m.group(2), int(m.group(3)))
    finish()

    results = {}
    for pid, s in stats.items():
        g = s["games"]
        if g:
            results[pid] = {"games": g, "wins": s["wins"], "win_pct": 100.0 * s["wins"] / g, "score": s["score_sum"] / g}
    return results, rounds, expected


def main():
    ap = argparse.ArgumentParser(description="Merge round_robin.py runs; later directories override earlier ones per pair.")
    ap.add_argument("dirs", nargs="+", help="run directories, oldest first")
    ap.add_argument("--out", help="output directory (default results/round_robin_merged_<timestamp>)")
    args = ap.parse_args()

    pairs = {}  # (i, j) -> (a, b, path)
    for d in args.dirs:
        if not os.path.isdir(d):
            sys.exit(f"Not a directory: {d}")
        for name in sorted(os.listdir(d)):
            m = PAIR_RE.match(name)
            if m:
                i, a, j, b = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
                pairs[(i, j)] = (a, b, os.path.join(d, name))
    if not pairs:
        sys.exit("No <i>-<A>_vs_<j>-<B>.out files found.")

    names = {}
    for (i, j), (a, b, _) in pairs.items():
        for k, p in ((i, a), (j, b)):
            if names.setdefault(k, p) != p:
                sys.exit(f"Player {k} is {names[k]} in one run and {p} in another; the runs don't share a Players list.")
    if sorted(names) != list(range(len(names))):
        sys.exit(f"Player indices {sorted(names)} have gaps; can't build one table.")
    players = [names[k] for k in range(len(names))]

    done, source_lines, incomplete = [], [], []
    for (i, j), (a, b, path) in sorted(pairs.items()):
        results, rounds, expected = parse_pair(path)
        json_path = path[:-4] + ".json"
        secs = os.path.getmtime(path) - os.path.getmtime(json_path) if os.path.exists(json_path) else 0.0
        played = len(rounds)
        if len(results) != 2:
            # a pair with no finished games (or one side never recorded) shows as ERR, as in round_robin.py
            results = {}
        done.append((i, j, a, b, results, secs, rounds))
        status = f"{played}/{expected}" if expected else f"{played}"
        if expected and played < expected:
            incomplete.append(f"{a} vs {b} ({status})")
        source_lines.append(f"{a} vs {b}".ljust(32) + status.rjust(9) + "   " + os.path.relpath(path, REPO))

    outdir = args.out or os.path.join(REPO, "results", "round_robin_merged_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "sources.txt"), "w") as f:
        f.write("Pair".ljust(32) + "Games".rjust(9) + "   Source\n" + "\n".join(source_lines) + "\n")

    print("Sources (games finished / planned):")
    print("\n".join("  " + l for l in source_lines))
    if incomplete:
        print("\nWARNING: incomplete pairs, counted with the games finished so far: " + ", ".join(incomplete))

    write_summary(players, done, outdir, "n/a (merged)", sum(d[5] for d in done),
                  f"merged from {len(args.dirs)} runs; sum of per-pair times, not wall time")
    if incomplete:
        with open(os.path.join(outdir, "summary.txt"), "a") as f:
            f.write("\nWARNING: incomplete pairs: " + ", ".join(incomplete) + "\n")


if __name__ == "__main__":
    main()
