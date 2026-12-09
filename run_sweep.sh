#!/usr/bin/env bash
# Run a GAE actor-critic sweep end to end on Slurm: train every grid point, check which runs ran cleanly and rank them
# on training metrics, evaluate them head-to-head against Random, MCTS, OSLA and RHEA, and write REPORT.md.
#
# Usage, from anywhere (on the login node or in a job; it submits everything with sbatch and returns at once):
#   ./run_sweep.sh <sweep_name> [sweep_config.yaml]
#
#   ./run_sweep.sh sweep_beta_phase2 my_sweeps/beta.yaml
#   ./run_sweep.sh sweep_mixed_phase2                        # src/players/actor_critic_gae/slurm/sweep.yaml
#   OPPONENTS="MCTS RHEA" ./run_sweep.sh sweep_x cfg.yaml   # other eval opponents
#
# The sweep config has the format of src/players/actor_critic_gae/slurm/sweep.yaml (see the comments there).
# Results go to runs/actor_critic_gae/<sweep_name>/:
#   REPORT.md                       setup, which runs ran cleanly, ranking on training metrics, head-to-head results
#   analysis/sweep_report.md        any grid: sweep table, crashes, reproducibility, steps per round, behaviour, figure list
#   analysis/sweep_table.md/.csv    every setting: valid seeds, mean, SD, bootstrap interval, head-to-head, why not valid
#   analysis/registry.csv           one row per run: config, seed, status, valid or not and why, final metrics, cost,
#                                   host, start/end, crash details, paths; crashes.csv: every crash/kill of every attempt
#   analysis/figs/                  01-14 (analysis/sweep_report.py), plus the lam x alpha diagnostics (report.py)
#   analysis/behaviour/             untrained vs final network vs OSLA/MCTS/RHEA on fresh games, with replays
#   analysis/repro.json             grid point 0 trained twice: are the runs identical?
#   analysis/                       tables.md (lam x alpha diagnostics), posthoc/ (per-run checkpoint analysis)
#   eval/                           RESULTS.md, results.png, vs_<opponent>/ (eval_sweep.sh's layout); the untrained
#                                   networks are evaluated too, as untrained_s<seed>
#   <run>/                          each run's run_info.json, metrics.csv, eval.csv, eval_games.csv, eval_actions.csv,
#                                   replays/, train.log, java.err, latest.pkl, ac_000000.pkl (+ crash.json after a crash)
#   repro/<run 0>/                  the reproducibility rerun; untrained_s<seed>/ the iteration-0 networks
# Slurm logs: runs/actor_critic_gae/slurm_logs/ (training and pipeline jobs), <sweep>/analysis/logs/, <sweep>/eval/logs/
#
# The jobs, each waiting for the previous stage (whether or not every task of it succeeded):
#   1. training      src/players/actor_critic_gae/slurm/train.sbatch, one array task per grid point
#   1b. repro        grid point 0 trained again for REPRO_ITERS iterations into repro/ (REPRO=0 skips it)
#   2. after-train   a small job that makes untrained_s<seed>/ (each seed's iteration-0 network), submits 3 and 4
#                    (they need the finished runs) and then 5
#   3. analysis      analysis/behaviour.py on every finished run (untrained vs final vs BEHAVIOUR_OPPONENTS, replays);
#                    for a lam x alpha grid also analysis/posthoc.py (checkpoint replays: entropy, EV, policy drift)
#   4. eval          slurm/eval_sweep.sh: every finished run and untrained network vs each opponent, 100 Score-mode
#                    games on fixed levels
#   5. finish        analysis/registry.py (status + validity of every run) -> eval/logs/valid_runs.txt (for a lam x alpha
#                    grid also report.py's checks), analysis/repro_check.py, the head-to-head aggregate over the valid
#                    runs, analysis/sweep_report.py (figures, sweep table), REPORT.md, then deletes each finished run's
#                    classes/, python/ and ac_XXXXXX.pkl but ac_000000.pkl (KEEP_ALL=1 keeps everything)
# Every stage can be (re)run by hand, e.g. after a failure:
#   ./run_sweep.sh --after-train <sweep_dir>      submit 3, 4 and 5 again (finished work is skipped)
#   ./run_sweep.sh --finish <sweep_dir>           redo 5 right here (no Slurm), e.g. with another LEARN_MIN
# Submitting the same sweep name again resumes training: finished runs (DONE) are skipped.
#
# Environment:
#   OPPONENTS   eval opponents, Tournament player names    (default "Random MCTS OSLA RHEA")
#   LEARN_MIN   last-5 eval win rate a run must reach to count as having learned (default 0.5)
#   KEEP_ALL=1  keep classes/, python/ and every checkpoint after the report
#   ANALYSIS    auto (default): posthoc.py and report.py when they support the sweep (see below);
#               never: skip them; always: run them anyway (checks may misfire). Runs trained with the current train.py
#               (they have run_info.json) always get registry.py's validity, behaviour.py and sweep_report.py.
#   REPRO       1 (default): train grid point 0 a second time, for REPRO_ITERS (default 300) iterations, and compare
#   BEHAVIOUR_OPPONENTS, BEHAVIOUR_GAMES   behaviour.py's opponents and games each (default "OSLA MCTS RHEA", 20)
#   BASE_CONFIG tournament config for the eval (default slurm/tournament_eval.json: Score mode, 50 fixed levels x 2)
#   PYTHON      Python with jax, flax, optax, pyyaml, matplotlib (default: the tic-tac-toe venv)
#   ACCOUNT, QOS, PARTITION   Slurm settings of the pipeline's own jobs (default gts-mhale30, inferno, cpu-gnr)
# The old diagnostics report (analysis/report.py) needs a lam x alpha x seed grid trained for 2000 iterations. Every other
# grid (e.g. gamma x beta x seed) gets registry.py's validity checks and sweep_report.py's figures instead.

set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AGENT_DIR=$REPO_DIR/src/players/actor_critic_gae
RUNS_ROOT=$REPO_DIR/runs/actor_critic_gae
PIPE_LOGS=$RUNS_ROOT/slurm_logs
DEFAULT_VENV=/storage/scratch1/6/snayak89/tic-tac-toe/venv/bin/python
PYTHON=${PYTHON:-$DEFAULT_VENV}
[[ -x "$PYTHON" ]] || PYTHON=python3
export PYTHON TRIBES_PYTHON=${TRIBES_PYTHON:-$PYTHON}
JDK=/storage/home/hcoda1/6/snayak89/software/jdk25/bin
[[ -d "$JDK" && ":$PATH:" != *":$JDK:"* ]] && export PATH=$JDK:$PATH
export OPPONENTS=${OPPONENTS:-"Random MCTS OSLA RHEA"} LEARN_MIN=${LEARN_MIN:-0.5} KEEP_ALL=${KEEP_ALL:-0} ANALYSIS=${ANALYSIS:-auto}
export REPRO=${REPRO:-1} REPRO_ITERS=${REPRO_ITERS:-300}
export BEHAVIOUR_OPPONENTS=${BEHAVIOUR_OPPONENTS:-"OSLA MCTS RHEA"} BEHAVIOUR_GAMES=${BEHAVIOUR_GAMES:-20}
SLURM_ARGS=(-A "${ACCOUNT:-gts-mhale30}" -q "${QOS:-inferno}" -p "${PARTITION:-cpu-gnr}" -N 1 -n 1)

# True when analysis/report.py can handle the sweep: a lam x alpha x seed grid, 2000 iterations (or ANALYSIS says so).
report_supported() {
    local sw=$1
    case "${ANALYSIS:-auto}" in always) return 0 ;; never) return 1 ;; esac
    [[ "$(head -1 "$sw/grid.tsv")" == $'point\ttask\trun_name\tlam\talpha\tseed' ]] || return 1
    "$PYTHON" -c 'import sys, yaml; t = yaml.safe_load(open(sys.argv[1])).get("train", {}); sys.exit(0 if int(t.get("iterations", 0)) == 2000 else 1)' \
        "$sw/sweep.yaml"
}

# True when the sweep's runs were trained with the current train.py (run_info.json, per-iteration logging).
new_logging() {
    compgen -G "$1/*/run_info.json" > /dev/null
}

# <sweep>/untrained_s<seed>/: each seed's iteration-0 network (the init depends only on the seed and the network sizes),
# as a finished "run" with latest.pkl and DONE, so that the head-to-head eval plays it like any other model.
make_untrained() {
    "$PYTHON" "$AGENT_DIR/analysis/make_untrained.py" "$1"
}

# ------------------------------------------------------------------------------------------------ stage 2: after-train
after_train() {
    local sw=$1 n
    [[ -f "$sw/grid.tsv" ]] || { echo "ERROR: $sw/grid.tsv not found: did training start?"; exit 1; }
    n=$(( $(wc -l < "$sw/grid.tsv") - 1 ))
    echo "=== after-train: $sw ($n grid points, $(ls "$sw"/*/DONE 2>/dev/null | wc -l) finished), $(date)"
    mkdir -p "$sw/analysis/posthoc" "$sw/analysis/logs" "$sw/analysis/behaviour"
    local deps=() id
    [[ -f "$sw/repro/JOBID" ]] && deps+=("$(cat "$sw/repro/JOBID")")

    if report_supported "$sw" || new_logging "$sw"; then
        # One compile for the runs whose own classes/ is gone (posthoc.py and behaviour.py fall back to it).
        echo "compiling Tribes into $sw/analysis/classes ..."
        (cd "$REPO_DIR" && javac -nowarn -cp lib/json.jar -d "$sw/analysis/classes" $(find src -name "*.java") 2>&1 | grep -v '^Note:' || true)
        [[ -f "$sw/analysis/classes/players/actor_critic_gae/EnvServer.class" ]] || { echo "ERROR: compilation failed"; exit 1; }
    fi

    if new_logging "$sw"; then
        make_untrained "$sw"
        id=$(sbatch --parsable "${SLURM_ARGS[@]}" --constraint=graniterapids --cpus-per-task=4 --mem=16G -t 8:00:00 \
                 --array=1-"$n" -J acgae-behaviour -o "$sw/analysis/logs/%x-%A_%a.out" \
                 --export=ALL,SW="$sw",AGENT_DIR="$AGENT_DIR" --wrap '
set -euo pipefail
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 POSTHOC_CLASSES=$SW/analysis/classes
RUN=$(awk -F"\t" -v p=$((SLURM_ARRAY_TASK_ID - 1)) '"'"'NR > 1 && $1 == p {print $3}'"'"' "$SW/grid.tsv")
OUT=$SW/analysis/behaviour
if [[ -f "$OUT/$RUN.json" ]]; then echo "behaviour $RUN: already done"; exit 0; fi
if [[ ! -f "$SW/$RUN/DONE" ]]; then echo "behaviour $RUN: the run did not finish, nothing to analyse"; exit 0; fi
echo "behaviour $RUN vs $BEHAVIOUR_OPPONENTS ($(hostname), $(date))"
"$PYTHON" "$AGENT_DIR/analysis/behaviour.py" "$SW/$RUN" "$OUT"
echo "done $(date)"')
        id=${id%%;*}
        echo "behaviour: job $id ($n tasks, vs $BEHAVIOUR_OPPONENTS, $BEHAVIOUR_GAMES games each)"
        deps+=("$id")
    fi

    if report_supported "$sw"; then
        id=$(sbatch --parsable "${SLURM_ARGS[@]}" --constraint=graniterapids --cpus-per-task=4 --mem=32G -t 6:00:00 \
                 --array=1-"$n" -J acgae-posthoc -o "$sw/analysis/logs/%x-%A_%a.out" \
                 --export=ALL,SW="$sw",AGENT_DIR="$AGENT_DIR" --wrap '
set -euo pipefail
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 POSTHOC_CLASSES=$SW/analysis/classes
RUN=$(awk -F"\t" -v p=$((SLURM_ARRAY_TASK_ID - 1)) '"'"'NR > 1 && $1 == p {print $3}'"'"' "$SW/grid.tsv")
OUT=$SW/analysis/posthoc/$RUN.json
if [[ -f "$OUT" ]]; then echo "posthoc $RUN: already done"; exit 0; fi
if [[ ! -f "$SW/$RUN/config.yaml" ]]; then echo "posthoc $RUN: the run never started, nothing to analyse"; exit 0; fi
echo "posthoc $RUN ($(hostname), $(date))"
"$PYTHON" "$AGENT_DIR/analysis/posthoc.py" "$SW/$RUN" "$OUT"
echo "done $(date)"')
        echo "analysis: job $id ($n tasks)"
        deps+=("$id")
    else
        echo "analysis: skipped, analysis/report.py needs a lam x alpha x seed grid of 2000 iterations"
    fi

    local out ids
    rm -f "$sw/eval/logs/runs.txt"     # list the runs again: untrained_s<seed>/ may be new
    out=$(cd "$REPO_DIR" && NO_AGGREGATE=1 "$AGENT_DIR/slurm/eval_sweep.sh" "$sw" $OPPONENTS) || { echo "$out"; exit 1; }
    echo "$out"
    ids=$(sed -n 's/^eval jobs: //p' <<< "$out")
    deps+=($ids)

    local dep
    dep=$(IFS=:; echo "${deps[*]}")
    id=$(sbatch --parsable "${SLURM_ARGS[@]}" -c 1 --mem=8G -t 1:00:00 --dependency=afterany:"$dep" \
             -J acgae-finish -o "$PIPE_LOGS/%x-%j.out" --wrap "'$REPO_DIR/run_sweep.sh' --finish '$sw'")
    echo "finish: job $id (after ${deps[*]})"
}

# ------------------------------------------------------------------------------------------------ stage 5: finish
finish() {
    local sw=$1
    echo "=== finish: $sw, $(date)"
    rm -f "$sw/eval/logs/valid_runs.txt"
    mkdir -p "$sw/eval/logs"
    local reg_valid=""
    if new_logging "$sw"; then
        echo "run registry (LEARN_MIN=$LEARN_MIN) ..."
        reg_valid=$sw/analysis/registry_valid.txt
        "$PYTHON" "$AGENT_DIR/analysis/registry.py" "$sw" --valid-out "$reg_valid"
        local orig
        orig=$(awk -F'\t' 'NR == 2 {print $3}' "$sw/grid.tsv")
        if [[ -f "$sw/repro/$orig/metrics.csv" ]]; then
            echo "reproducibility: $orig vs repro/$orig"
            "$PYTHON" "$AGENT_DIR/analysis/repro_check.py" "$sw/$orig" "$sw/repro/$orig" "$sw/analysis/repro.json" || true
        fi
    fi
    if report_supported "$sw" && compgen -G "$sw/analysis/posthoc/*.json" > /dev/null; then
        echo "diagnostics report (LEARN_MIN=$LEARN_MIN) ..."
        "$PYTHON" "$AGENT_DIR/analysis/report.py" "$sw" 2>&1 | grep -v "Warning\|warn(" || true
        [[ -f "$sw/analysis/summary.json" ]] || { echo "ERROR: report.py wrote no summary.json"; exit 1; }
        "$PYTHON" - "$sw" <<'EOF'
import csv, json, os, sys
sw = sys.argv[1]
s = json.load(open(os.path.join(sw, "analysis", "summary.json")))["runs"]
order = [g["run_name"] for g in csv.DictReader(open(os.path.join(sw, "grid.tsv")), delimiter="\t")]
valid = [r for r in order if r in s and not s[r]["flags"]]
os.makedirs(os.path.join(sw, "eval", "logs"), exist_ok=True)
open(os.path.join(sw, "eval", "logs", "valid_runs.txt"), "w").write("".join(r + "\n" for r in valid))
print(f"valid runs: {len(valid)} of {len(order)} -> eval/logs/valid_runs.txt")
EOF
        if [[ -n "$reg_valid" ]]; then    # also drop the runs registry.py doesn't count
            grep -Fxf "$reg_valid" "$sw/eval/logs/valid_runs.txt" > "$sw/eval/logs/valid_runs.tmp" || true
            mv "$sw/eval/logs/valid_runs.tmp" "$sw/eval/logs/valid_runs.txt"
        fi
    elif [[ -n "$reg_valid" ]]; then
        cp "$reg_valid" "$sw/eval/logs/valid_runs.txt"
        echo "valid runs (registry.py): $(wc -l < "$reg_valid") of $(( $(wc -l < "$sw/grid.tsv") - 1 )) -> eval/logs/valid_runs.txt"
    else
        echo "diagnostics report skipped: every finished run is counted in the head-to-head aggregate"
    fi
    if [[ -f "$sw/eval/logs/valid_runs.txt" ]]; then    # the untrained baselines are always counted
        for d in "$sw"/untrained_s*/; do [[ -f "$d/DONE" ]] && basename "$d"; done >> "$sw/eval/logs/valid_runs.txt" || true
    fi
    if compgen -G "$sw/eval/vs_*/summary.tsv" > /dev/null; then
        "$PYTHON" "$AGENT_DIR/python/aggregate_eval.py" "$sw/eval"
    else
        echo "no eval results yet (eval/vs_*/summary.tsv): head-to-head skipped"
    fi
    if new_logging "$sw"; then
        echo "sweep report (figures 01-14, sweep table) ..."
        "$PYTHON" "$AGENT_DIR/analysis/sweep_report.py" "$sw" || echo "WARNING: sweep_report.py failed (see above)"
    fi
    "$PYTHON" "$AGENT_DIR/analysis/make_report.py" "$sw"

    if [[ "$KEEP_ALL" != 1 ]]; then
        local n=0 d
        for d in "$sw"/*/; do
            [[ -f "$d/DONE" && -f "$d/latest.pkl" ]] || continue
            rm -rf "$d/classes" "$d/python"
            find "$d" -maxdepth 1 -name 'ac_[0-9]*.pkl' ! -name ac_000000.pkl -delete
            n=$((n + 1))
        done
        rm -rf "$sw/analysis/classes"
        echo "cleaned up $n finished runs (kept latest.pkl, ac_000000.pkl, run_info.json, metrics, eval*.csv, replays/, train.log); KEEP_ALL=1 keeps everything"
    fi
    echo "=== done: $sw/REPORT.md, $(date)"
}

# ------------------------------------------------------------------------------------------------ main
case "${1:-}" in
    --after-train) after_train "$(realpath "${2:?usage: $0 --after-train <sweep_dir>}")"; exit 0 ;;
    --finish)      finish "$(realpath "${2:?usage: $0 --finish <sweep_dir>}")"; exit 0 ;;
    ""|-h|--help)  sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

NAME=$1
CONFIG=${2:-$AGENT_DIR/slurm/sweep.yaml}
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "ERROR: sweep name '$NAME': use letters, digits, _ . -"; exit 1; }
[[ -f "$CONFIG" ]] || { echo "ERROR: sweep config $CONFIG not found"; exit 1; }
CONFIG=$(realpath "$CONFIG")
SW=$RUNS_ROOT/$NAME

# Expand the grid now, so a bad config fails here and not in 36 jobs.
GRID=$("$PYTHON" "$AGENT_DIR/slurm/sweep_grid.py" "$CONFIG" --nodes 1 --grid) || exit 1
N=$(( $(wc -l <<< "$GRID") - 1 ))
if [[ -f "$SW/sweep.yaml" ]] && ! cmp -s "$CONFIG" "$SW/sweep.yaml"; then
    echo "ERROR: $SW already exists with a different sweep.yaml: pick another name (or compare the two files)"
    exit 1
fi
mkdir -p "$PIPE_LOGS"
echo "sweep $NAME: $N runs ($(head -1 <<< "$GRID" | cut -f4- | tr '\t' ' ')), config $CONFIG"
echo "eval opponents: $OPPONENTS   learning cutoff: $LEARN_MIN   keep everything: $KEEP_ALL"

TRAIN=$(cd "$REPO_DIR" && SWEEP_CONFIG=$CONFIG KEEP_ALL=1 NODES=$N \
        sbatch --parsable --array=1-"$N" "$AGENT_DIR/slurm/train.sbatch" "$NAME")
TRAIN=${TRAIN%%;*}
echo "1. training: job $TRAIN ($N tasks, ~1.5-3 h each)"
if [[ "$REPRO" == 1 ]]; then
    # Grid point 0 again, same config and seed, for REPRO_ITERS iterations, in repro/: finish compares the two.
    mkdir -p "$SW/repro"
    "$PYTHON" "$AGENT_DIR/slurm/sweep_grid.py" "$CONFIG" --nodes "$N" --task 1 | head -1 | tr '\t' '\n' > "$SW/repro/point0.txt"
    RUN0=$(sed -n 2p "$SW/repro/point0.txt")
    REPRO_ID=$(sbatch --parsable "${SLURM_ARGS[@]}" --constraint=graniterapids --cpus-per-task=4 --mem=32G -t 6:00:00 \
               -J acgae-repro -o "$PIPE_LOGS/%x-%j.out" \
               --export=ALL,RUNS_DIR="$SW/repro",OVERWRITE=1,KEEP_ALL=0,JAX_PLATFORMS=cpu,OMP_NUM_THREADS=4,OPENBLAS_NUM_THREADS=4,MKL_NUM_THREADS=4 \
               --wrap "set -euo pipefail; mapfile -t P < '$SW/repro/point0.txt'; echo \"repro of \${P[1]} on \$(hostname), \$(date)\"; \
'$AGENT_DIR/local/train.sh' \"\${P[1]}\" \"\${P[@]:2}\" --iterations $REPRO_ITERS; echo \"done \$(date)\"")
    REPRO_ID=${REPRO_ID%%;*}
    echo "$REPRO_ID" > "$SW/repro/JOBID"
    echo "1b. reproducibility rerun of $RUN0 ($REPRO_ITERS iterations): job $REPRO_ID -> $SW/repro/"
fi
AFTER=$(sbatch --parsable "${SLURM_ARGS[@]}" -c 4 --mem=8G -t 0:30:00 --dependency=afterany:"$TRAIN" \
        -J acgae-after-train -o "$PIPE_LOGS/%x-%j.out" --wrap "'$REPO_DIR/run_sweep.sh' --after-train '$SW'")
AFTER=${AFTER%%;*}
echo "2. after-train: job $AFTER, submits the analysis, the evals vs $OPPONENTS and the final report"
echo "logs: $PIPE_LOGS/   report: $SW/REPORT.md"
