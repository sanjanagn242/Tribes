#!/usr/bin/env bash
# Evaluate a finished sweep against one or more opponents on Slurm, then aggregate the results: one eval_vs.sbatch
# array per opponent (one model per array task), plus an aggregate job that runs once they have all ended.
#
# Usage, from anywhere (run it on the login node; it calls sbatch itself):
#   src/players/actor_critic_gae/slurm/eval_sweep.sh <sweep> <opponent> [opponent ...]
#
#   src/players/actor_critic_gae/slurm/eval_sweep.sh sweep_mixed_phase1 MCTS OSLA RHEA
#   RUNS=my_runs.txt src/players/actor_critic_gae/slurm/eval_sweep.sh sweep_mixed_phase1 MCTS
#
# <sweep> is a sweep name under <repo>/runs/actor_critic_gae/ or a path to a sweep directory.
#
# Output, in <sweep>/eval/ (what you look at is on top, everything else is in logs/):
#   RESULTS.md, results_by_setting.tsv, results.png   seed-averaged results (python/aggregate_eval.py)
#   vs_<opponent>/                                     summary.tsv + plots; per-model logs in vs_<opponent>/logs/
#   logs/tournament_eval.json                          the tournament config every eval game uses
#   logs/runs.txt                                      the runs evaluated
#   logs/*.out                                         Slurm logs of the eval tasks and the aggregate job
#
# Environment:
#   RUNS         file listing the runs to evaluate, one per line (default: every run of the sweep with a DONE file)
#   BASE_CONFIG  tournament config (default: logs/tournament_eval.json if the eval dir already has one, else
#                slurm/tournament_eval.json: Score mode, 50 fixed level seeds x 2, alternating seats); copied to
#                logs/tournament_eval.json. Its "Game Mode" must match the game_mode the runs were trained in
#                (their config.yaml), or the script stops; ALLOW_MODE_MISMATCH=1 evaluates anyway.
#   CPUS         cpus per eval task (default 2)     TIME   time limit per eval task (default 12:00:00)
#   NO_AGGREGATE=1  don't submit the aggregate job (run_sweep.sh aggregates itself, once the valid runs are known)
#   plus what eval_vs.sbatch passes on to eval_vs.sh (GREEDY, JAVA_HEAP, OVERWRITE, TRIBES_PYTHON).
# Resuming: run the same command again. Models that already have a result are skipped, and the aggregate is redone.

set -euo pipefail

SWEEP=${1:?"usage: $0 <sweep> <opponent> [opponent ...]"}
shift
(( $# > 0 )) || { echo "usage: $0 <sweep> <opponent> [opponent ...]"; exit 1; }

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
AGENT_DIR=$REPO_DIR/src/players/actor_critic_gae
if [[ -d "$SWEEP" ]]; then SWEEP_DIR=$(realpath "$SWEEP"); else SWEEP_DIR=$REPO_DIR/runs/actor_critic_gae/$SWEEP; fi
[[ -d "$SWEEP_DIR" ]] || { echo "ERROR: sweep directory $SWEEP_DIR not found"; exit 1; }
EVAL_DIR=$SWEEP_DIR/eval
LOG_DIR=$EVAL_DIR/logs
mkdir -p "$LOG_DIR"

PYTHON=${TRIBES_PYTHON:-/storage/scratch1/6/snayak89/tic-tac-toe/venv/bin/python}
[[ -x "$PYTHON" ]] || PYTHON=python3

# ---- tournament config
if [[ -n "${BASE_CONFIG:-}" ]]; then
    [[ -f "$BASE_CONFIG" ]] || { echo "ERROR: BASE_CONFIG $BASE_CONFIG not found"; exit 1; }
    cp "$BASE_CONFIG" "$LOG_DIR/tournament_eval.json"
elif [[ ! -f "$LOG_DIR/tournament_eval.json" ]]; then
    cp "$AGENT_DIR/slurm/tournament_eval.json" "$LOG_DIR/tournament_eval.json"
fi

# ---- runs to evaluate
if [[ -n "${RUNS:-}" ]]; then
    [[ -f "$RUNS" ]] || { echo "ERROR: RUNS file $RUNS not found"; exit 1; }
    [[ "$(realpath "$RUNS")" == "$(realpath -m "$LOG_DIR/runs.txt")" ]] || grep -v '^\s*$' "$RUNS" > "$LOG_DIR/runs.txt"
else
    for d in "$SWEEP_DIR"/*/; do
        [[ -f "$d/DONE" && -f "$d/latest.pkl" ]] && basename "$d"
    done > "$LOG_DIR/runs.txt"
fi
mapfile -t MODELS < "$LOG_DIR/runs.txt"
N=${#MODELS[@]}
(( N > 0 )) || { echo "ERROR: no runs to evaluate (no run of $SWEEP_DIR has DONE and latest.pkl)"; exit 1; }

# ---- the eval game mode must be the one the runs were trained in (Score vs SCORE, Capitals vs CAPITALS)
EVAL_MODE=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("Game Mode", "?").upper())' \
            "$LOG_DIR/tournament_eval.json")
TRAIN_MODES=$("$PYTHON" -c '
import os, sys, yaml
modes = set()
for m in sys.argv[2:]:
    p = os.path.join(sys.argv[1], m, "config.yaml")
    if os.path.isfile(p):
        modes.add(str((yaml.safe_load(open(p)).get("config") or {}).get("game_mode", "?")).upper())
print(",".join(sorted(modes)))' "$SWEEP_DIR" "${MODELS[@]}")
echo "game mode: eval $EVAL_MODE (logs/tournament_eval.json), training ${TRAIN_MODES:-unknown}"
if [[ "$TRAIN_MODES" != "$EVAL_MODE" && "${ALLOW_MODE_MISMATCH:-0}" != 1 ]]; then
    echo "ERROR: the runs were trained in ${TRAIN_MODES:-an unknown mode} but logs/tournament_eval.json plays $EVAL_MODE."
    echo "       Pass a BASE_CONFIG with the training mode, or set ALLOW_MODE_MISMATCH=1 to evaluate anyway."
    exit 1
fi
echo "sweep: $SWEEP_DIR   runs: $N (logs/runs.txt)   opponents: $*"

# ---- one eval array per opponent
cd "$REPO_DIR"
IDS=()
for OPP in "$@"; do
    TAG=$(echo "$OPP" | tr -c 'A-Za-z0-9_.\n-' '_')
    id=$(OUT_DIR="$EVAL_DIR/vs_$TAG" BASE_CONFIG="$LOG_DIR/tournament_eval.json" NODES=$N \
         sbatch --parsable --array=1-"$N" --cpus-per-task="${CPUS:-2}" -t "${TIME:-12:00:00}" \
                -J "acgae-eval-$TAG" -o "$LOG_DIR/%x-%A_%a.out" \
                "$AGENT_DIR/slurm/eval_vs.sbatch" "$OPP" "$SWEEP_DIR" "${MODELS[@]}")
    echo "vs $OPP: job $id -> $EVAL_DIR/vs_$TAG"
    IDS+=("${id%%;*}")
done

echo "eval jobs: ${IDS[*]}"
[[ "${NO_AGGREGATE:-0}" == 1 ]] && exit 0

# ---- aggregate once every eval task has ended (whether it succeeded or not)
dep=$(IFS=:; echo "${IDS[*]}")
id=$(sbatch --parsable --dependency=afterany:"$dep" -A gts-mhale30 -q inferno -p cpu-gnr -N 1 -n 1 -c 1 --mem=4G \
            -t 00:20:00 -J acgae-eval-aggregate -o "$LOG_DIR/%x-%j.out" \
            --wrap "'$PYTHON' '$AGENT_DIR/python/aggregate_eval.py' '$EVAL_DIR'")
echo "aggregate: job $id (after ${IDS[*]}) -> $EVAL_DIR/RESULTS.md, results.png, results_by_setting.tsv"
