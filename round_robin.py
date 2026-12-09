#!/usr/bin/env python3
"""
Pairwise round-robin for Tribes.

Takes the settings from a tournament config (default: tournament.json), and for every pair of
entries in its "Players" list runs a separate 1v1 Tournament with exactly those settings (seeds,
repetitions, search depth, shift tribes, ...). Only "Players" and "Tribes" are changed per pair;
the pair always uses the first two entries of the config's "Tribes" list.

Usage (from anywhere; it runs from the repo root):
    python3 round_robin.py                      # uses tournament.json
    python3 round_robin.py my_config.json
    python3 round_robin.py --jobs 4             # run up to 4 pairs in parallel
    python3 round_robin.py --compile            # recompile src/ into out/ first
    python3 round_robin.py --players MCTS EMCTS RHEA   # only these agents (overrides "Players")
    python3 round_robin.py --with OEP               # only the pairs that include OEP
    python3 round_robin.py --progress-every 2       # progress.txt every 2 min (default 5, 0 = off)
    python3 round_robin.py --watch results/round_robin_<ts>   # progress.txt for a run already going

Outputs go to results/round_robin_<timestamp>/:
    <A>_vs_<B>.json      config used for the pair
    <A>_vs_<B>.out       game output (FM: lines filtered out)
    <A>_vs_<B>.err       stderr
    summary.txt          win-rate matrix + per-player totals (also printed)
    progress.txt         the same, counted from the games finished so far; rewritten every --progress-every minutes
    summary.csv          one row per player per pair
"""
import argparse
import csv
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.abspath(__file__))
CLASSPATH = "out:lib/json.jar"
# Final results line printed by Tournament, e.g.
# [N:2];[%:100.00];[W:2];[S:12550.50];[T:24.00];[C:3.00];[P:28.50];[D:23.00];[R:120.50];[Player:1:EMCTS]
# Per-game line printed by Game when a game ends, e.g. "44; Game Results: " (44 = rounds/turns played)
GAME_END_RE = re.compile(r"^(\d+); Game Results:")
RESULT_RE = re.compile(r"^\[N:(\d+)\];\[%:([\d.]+)\];\[W:(\d+)\];\[S:([\d.\-]+)\];.*\[Player:(\d+):([^\]]+)\]")


def fmt_duration(secs):
    secs = int(round(secs))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def compile_sources():
    srcs = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(REPO, "src")) for f in fs if f.endswith(".java")]
    os.makedirs(os.path.join(REPO, "out"), exist_ok=True)
    print("Compiling...", flush=True)
    subprocess.run(["javac", "-nowarn", "-cp", "lib/json.jar", "-d", "out"] + srcs, cwd=REPO, check=True)


def run_pair(i, j, a, b, base_cfg, outdir):
    name = pair_name(i, j, a, b)
    cfg = dict(base_cfg)
    cfg["Players"] = [a, b]
    cfg["Tribes"] = base_cfg["Tribes"][:2]
    cfg_path = os.path.join(outdir, name + ".json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"[start] {a} vs {b}", flush=True)
    t0 = time.time()
    results = {}
    rounds = []  # rounds (turns) played in each completed game
    with open(os.path.join(outdir, name + ".out"), "w") as out, open(os.path.join(outdir, name + ".err"), "w") as err:
        proc = subprocess.Popen(["java", "-cp", CLASSPATH, "Tournament", cfg_path],
                                cwd=REPO, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
        for line in proc.stdout:
            if line.startswith("FM:"):
                continue
            out.write(line)
            out.flush()
            g = GAME_END_RE.match(line)
            if g:
                rounds.append(int(g.group(1)))
            m = RESULT_RE.match(line.strip())
            if m:
                n, pct, wins, score, pid, ptype = m.groups()
                results[int(pid)] = {"games": int(n), "win_pct": float(pct), "wins": int(wins), "score": float(score)}
        proc.wait()

    status = "ok" if len(results) == 2 else f"FAILED (exit {proc.returncode}, see {name}.err)"
    print(f"[done ] {a} vs {b}: {status} in {time.time() - t0:.0f}s"
          + (f" -> {a} {results[0]['wins']}/{results[0]['games']}, {b} {results[1]['wins']}/{results[1]['games']}"
             if status == "ok" else ""), flush=True)
    return (i, j, a, b, results, time.time() - t0, rounds)


def format_summary(players, done, started_at, total, run_note, finished=None, planned_games=None):
    """The summary text and the summary.csv rows. Arguments as in write_summary."""
    labels = [f"{p}#{k}" if players.count(p) > 1 else p for k, p in enumerate(players)]
    n = len(players)
    matrix = [["-" if r == c else "" for c in range(n)] for r in range(n)]
    totals = {k: {"wins": 0, "games": 0, "score_sum": 0.0, "rounds_sum": 0} for k in range(n)}
    rows = []
    pair_lines = []
    all_rounds = []
    for i, j, a, b, res, secs, rounds in done:
        all_rounds += rounds
        rnd = (f"{sum(rounds) / len(rounds):>11.1f}{min(rounds):>6}{max(rounds):>6}{sum(rounds):>9}"
               if rounds else f"{'-':>11}{'-':>6}{'-':>6}{0:>9}")
        pair_lines.append(f"{labels[i]} vs {labels[j]}".ljust(32) + f"{len(rounds):>6}" + rnd + "   "
                          + fmt_duration(secs) + ("" if len(res) == 2 else "  (FAILED)"))
        avg_rounds = round(sum(rounds) / len(rounds), 1) if rounds else ""
        if len(res) != 2:
            matrix[i][j] = matrix[j][i] = "ERR"
            continue
        for me, opp, pid in ((i, j, 0), (j, i, 1)):
            r = res[pid]
            matrix[me][opp] = f"{r['win_pct']:.0f}% ({r['wins']}/{r['games']})"
            totals[me]["wins"] += r["wins"]
            totals[me]["games"] += r["games"]
            totals[me]["score_sum"] += r["score"] * r["games"]
            totals[me]["rounds_sum"] += sum(rounds)
            rows.append([labels[me], labels[opp], r["games"], r["wins"], r["win_pct"], r["score"], avg_rounds, round(secs, 1)])

    w = max(14, max(len(l) for l in labels) + 2)
    cw = max([w] + [len(c) + 2 for row in matrix for c in row])
    lines = ["Win rate of ROW player against COLUMN player (wins/games):", "",
             "".ljust(w) + "".join(l.ljust(cw) for l in labels)]
    for r in range(n):
        lines.append(labels[r].ljust(w) + "".join(matrix[r][c].ljust(cw) for c in range(n)))
    lines += ["", "Overall (sorted by win rate):", f"{'Player'.ljust(w)}{'Wins':>8}{'Games':>8}{'Win %':>9}{'Avg score':>12}{'Avg rounds':>12}"]
    order = sorted(range(n), key=lambda k: -(totals[k]["wins"] / totals[k]["games"]) if totals[k]["games"] else 1)
    for k in order:
        t = totals[k]
        g = t["games"]
        lines.append(f"{labels[k].ljust(w)}{t['wins']:>8}{g:>8}{(100 * t['wins'] / g if g else 0):>8.1f}%"
                     f"{(t['score_sum'] / g if g else 0):>12.1f}{(t['rounds_sum'] / g if g else 0):>12.1f}")
    lines += ["", "Games, rounds (turns per game) and time per pair:",
              "Pair".ljust(32) + f"{'Games':>6}{'Avg rounds':>11}{'Min':>6}{'Max':>6}{'Total':>9}   Time"] + pair_lines + ["",
              f"Total games: {len(all_rounds)}" + (f"/{planned_games}" if planned_games else "") + f", total rounds: {sum(all_rounds)}"
              + (f", avg rounds/game: {sum(all_rounds) / len(all_rounds):.1f}" if all_rounds else ""), "",
              f"Started:  {started_at}",
              f"Finished: {finished or time.strftime('%Y-%m-%d %H:%M:%S')}",
              f"Total wall time: {fmt_duration(total)} ({run_note})"]
    return "\n".join(lines), rows


def write_summary(players, done, outdir, started_at, total, run_note):
    """Writes summary.txt / summary.csv to outdir and prints the summary.
    done: one (i, j, a, b, results, secs, rounds) per pair, as returned by run_pair; results maps the pair's player
    id (0 = a, 1 = b) to {"games", "win_pct", "wins", "score"}. Pairs not in done show as blank in the matrix."""
    summary, rows = format_summary(players, done, started_at, total, run_note)
    print("\n" + summary)
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["player", "opponent", "games", "wins", "win_pct", "avg_score", "avg_rounds", "pair_seconds"])
        wr.writerows(rows)
    print(f"\nSaved to {outdir}")



def pair_name(i, j, a, b):
    return f"{i}-{a}_vs_{j}-{b}".replace(":", "-").replace("/", "-")  # e.g. "ACGAE:osla" -> file-safe


def write_progress(players, pairs, outdir, started_at, t0, games_per_pair, final=False, finished_at=None):
    """Writes outdir/progress.txt: wins/games so far per pair, counted game by game from the .out files
    (pairs that haven't started are left blank). Written to a temp file and renamed, so it is never half-written."""
    from merge_round_robin import parse_pair  # imported here: merge_round_robin imports this module
    n = len(players)
    labels = [f"{p}#{k}" if players.count(p) > 1 else p for k, p in enumerate(players)]
    cells = [["-" if r == c else "" for c in range(n)] for r in range(n)]  # games played, symmetric
    done = []
    played_all = 0
    for i, j in pairs:
        a, b = players[i], players[j]
        path = os.path.join(outdir, pair_name(i, j, a, b) + ".out")
        if not os.path.exists(path):
            cells[i][j] = cells[j][i] = "not started"
            continue
        results, rounds, expected = parse_pair(path)
        jp = path[:-4] + ".json"
        secs = os.path.getmtime(path) - os.path.getmtime(jp) if os.path.exists(jp) else 0.0
        if len(results) == 2:  # a pair with no finished game stays blank instead of ERR
            done.append((i, j, a, b, results, secs, rounds))
        planned = expected or games_per_pair
        played_all += len(rounds)
        cells[i][j] = cells[j][i] = (f"{len(rounds)}/{planned or '?'}"
                                     + (" done" if planned and len(rounds) >= planned else ""))
    planned_total = games_per_pair * len(pairs)
    end = finished_at or time.time()
    text, _ = format_summary(players, done, started_at, end - t0, "finished" if final else "running",
                             finished=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end)) if final
                             else "(still running)", planned_games=planned_total)
    head = [f"FINAL (run finished; see summary.txt) after {fmt_duration(end - t0)}" if final else
            f"PROGRESS at {time.strftime('%Y-%m-%d %H:%M:%S')} (running for {fmt_duration(end - t0)})",
            f"Games finished: {played_all}/{planned_total} ({100 * played_all / planned_total:.1f}%), {len(pairs)} pairs", "",
            "Games played between ROW and COLUMN player (finished/planned):", ""]
    w = max(14, max(len(l) for l in labels) + 2)
    cw = max([w] + [len(c) + 2 for row in cells for c in row])
    head.append("".ljust(w) + "".join(l.ljust(cw) for l in labels))
    for r in range(n):
        head.append(labels[r].ljust(w) + "".join(cells[r][c].ljust(cw) for c in range(n)))
    head += ["", ""]
    tmp = os.path.join(outdir, ".progress.txt.tmp")
    with open(tmp, "w") as f:
        f.write("\n".join(head) + text + "\n")
    os.replace(tmp, os.path.join(outdir, "progress.txt"))


def progress_loop(players, pairs, outdir, started_at, t0, games_per_pair, every_min, stop):
    """Calls write_progress every every_min minutes until stop (a threading.Event) is set."""
    while True:  # write one right away, then every every_min minutes
        try:
            write_progress(players, pairs, outdir, started_at, t0, games_per_pair)
        except Exception as e:  # progress is a convenience; never let it kill the run
            print(f"[progress] failed: {e}", flush=True)
        if stop.wait(every_min * 60):
            return


def watch(outdir, every_min):
    """--watch: progress.txt for a run started without it (e.g. by an older round_robin.py), until summary.txt exists."""
    pairs, names, games_per_pair = [], {}, 0
    for fn in os.listdir(outdir):
        if fn.endswith(".json"):
            with open(os.path.join(outdir, fn)) as f:
                cfg = json.load(f)
            m = re.match(r"^(\d+)-.+_vs_(\d+)-.+\.json$", fn)
            if m and len(cfg.get("Players", [])) == 2:
                i, j = int(m.group(1)), int(m.group(2))
                names[i], names[j] = cfg["Players"]
                games_per_pair = len(cfg["Level Seeds"]) * cfg["Repetitions"]
                pairs.append((i, j))
    if not pairs:
        sys.exit(f"No pair configs in {outdir}")
    players = [names.get(k, f"?{k}") for k in range(max(names) + 1)]
    pairs.sort()
    t0 = min(os.path.getmtime(os.path.join(outdir, pair_name(i, j, players[i], players[j]) + ".json")) for i, j in pairs)
    started_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))
    print(f"Watching {outdir}: {len(pairs)} pairs, progress.txt every {every_min} min", flush=True)
    while True:
        summary = os.path.join(outdir, "summary.txt")
        if os.path.exists(summary):
            write_progress(players, pairs, outdir, started_at, t0, games_per_pair, final=True,
                           finished_at=os.path.getmtime(summary))
            print("summary.txt written; done.", flush=True)
            return
        write_progress(players, pairs, outdir, started_at, t0, games_per_pair)
        time.sleep(every_min * 60)


def main():
    ap = argparse.ArgumentParser(description="Pairwise round-robin over the players in a Tribes tournament config.")
    ap.add_argument("config", nargs="?", default="tournament.json")
    ap.add_argument("--jobs", type=int, default=4, help="pairs to run in parallel (default 1)")
    ap.add_argument("--compile", action="store_true", help="recompile src/ into out/ before running")
    ap.add_argument("--players", nargs="+", metavar="NAME",
                    help='agents to include, overriding the config\'s "Players" (e.g. --players MCTS EMCTS "Rule Based")')
    ap.add_argument("--with", dest="with_players", nargs="+", metavar="NAME",
                    help="only run the pairs that include at least one of these agents (e.g. --with OEP)")
    ap.add_argument("--progress-every", type=float, default=5, metavar="MIN",
                    help="rewrite <outdir>/progress.txt (wins/games so far) every MIN minutes; 0 = off (default 5)")
    ap.add_argument("--watch", metavar="DIR",
                    help="don't run anything: keep DIR/progress.txt updated for a run already going, until it finishes")
    args = ap.parse_args()
    if args.watch:
        return watch(args.watch, args.progress_every or 5)

    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(os.getcwd(), args.config)
    with open(cfg_path) as f:
        base_cfg = json.load(f)
    if args.players:
        base_cfg["Players"] = args.players

    players = base_cfg["Players"]
    if len(players) < 2:
        sys.exit("Need at least 2 players in \"Players\".")
    if len(base_cfg["Tribes"]) < 2:
        sys.exit("Need at least 2 tribes in \"Tribes\".")
    if len(set(base_cfg["Tribes"][:2])) < 2:
        sys.exit("The first two \"Tribes\" must be different (results are matched to players by tribe).")

    if args.compile:
        compile_sources()

    run_start = time.time()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    outdir = os.path.join(REPO, "results", "round_robin_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(outdir)
    pairs = list(itertools.combinations(range(len(players)), 2))
    if args.with_players:
        unknown = set(args.with_players) - set(players)
        if unknown:
            sys.exit(f"--with: not in Players: {sorted(unknown)}")
        pairs = [(i, j) for i, j in pairs if players[i] in args.with_players or players[j] in args.with_players]
    n_games = len(base_cfg["Level Seeds"]) * base_cfg["Repetitions"]
    print(f"Players: {players}\n{len(pairs)} pairs x {n_games} games each, tribes {base_cfg['Tribes'][:2]}"
          f"\nOutput: {outdir}\n", flush=True)

    stop = threading.Event()
    if args.progress_every > 0:
        threading.Thread(target=progress_loop, daemon=True,
                         args=(players, pairs, outdir, started_at, run_start, n_games, args.progress_every, stop)).start()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        done = list(ex.map(lambda p: run_pair(p[0], p[1], players[p[0]], players[p[1]], base_cfg, outdir), pairs))
    stop.set()
    if args.progress_every > 0:
        write_progress(players, pairs, outdir, started_at, run_start, n_games, final=True)

    write_summary(players, done, outdir, started_at, time.time() - run_start,
                  f"{len(pairs)} pairs, --jobs {max(1, args.jobs)}")


if __name__ == "__main__":
    main()
