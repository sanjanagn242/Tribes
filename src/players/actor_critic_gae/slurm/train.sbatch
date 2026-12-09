#!/bin/bash
#SBATCH -J acgae-sweep
#SBATCH -A gts-mhale30
#SBATCH -q inferno
#SBATCH -p cpu-gnr
#SBATCH --constraint=graniterapids
#SBATCH --array=1-20
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH -o /storage/scratch1/6/snayak89/Tribes/runs/actor_critic_gae/slurm_logs/%x-%A_%a.out
#
# Grid sweep of the GAE actor-critic (players.actor_critic_gae). Every tunable parameter, fixed or swept, is in
# slurm/sweep.yaml (next to this script); the grid is the cartesian product of its swept values.
# Array of 20 tasks = 20 cpu-gnr nodes with 4 CPUs each. The grid points are dealt out round-robin (task k gets points
# k-1, k-1+NODES, ...) and each task trains its points one after the other, each a complete local/train.sh run.
# ~1.5 h per run at the default 2000 iterations: the default 36-point grid (1-2 runs per task) takes ~3-4 h.
#
# Usage:
#   sbatch src/players/actor_critic_gae/slurm/train.sbatch <sweep_name> [train.py options for every run]
#
#   sbatch src/players/actor_critic_gae/slurm/train.sbatch sweep1
#   sbatch src/players/actor_critic_gae/slurm/train.sbatch sweep2 --iterations 5000     # overrides sweep.yaml
#   SWEEP_CONFIG=$PWD/my_sweep.yaml sbatch --array=1-4 src/players/actor_critic_gae/slurm/train.sbatch sweep3
#   QUICK_TEST=1 sbatch --array=1-2 -t 00:15:00 src/players/actor_critic_gae/slurm/train.sbatch quick
#
# Environment at submit time:
#   SWEEP_CONFIG  the sweep file (default slurm/sweep.yaml); absolute, or relative to the repo root
#   NODES         number of array tasks the grid is split over  (default: the highest array task id)
# Plus everything local/train.sh reads (PYTHON, QUICK_TEST, RUNS_DIR), and java on PATH: sbatch passes the
# submitting shell's environment on. The Java heap is java_heap in sweep.yaml.
# With a different --array, keep it 1-N (tasks with no grid point exit at once). Task ids above the grid size are idle.
#
# Output in $RUNS_DIR/<sweep_name>/ (RUNS_DIR default <repo>/runs/actor_critic_gae):
#   <run_name>/   one train.sh run dir per grid point (metrics.csv, eval.csv, checkpoints, train.log), named from
#                 its swept values (e.g. b0.01_lam0.95_lr3e-4), plus an empty DONE file once it finished successfully
#   grid.tsv      grid point -> array task, run name, swept values
#   sweep.yaml    copy of the sweep file used
# Slurm logs: <repo>/runs/actor_critic_gae/slurm_logs/acgae-sweep-<jobid>_<task>.out
#
# Resuming: a task skips runs that have DONE and restarts any run without it from scratch, so after failures or
# time-outs just submit the same sweep again, all tasks or only some, keeping the full-size grid split:
#   NODES=20 sbatch --array=3,7 src/players/actor_critic_gae/slurm/train.sbatch sweep1
# Don't edit sweep.yaml between a sweep's submissions: the grid (and so the task split) comes from it.

set -euo pipefail

SWEEP_NAME=${1:?"usage: sbatch $0 <sweep_name> [train.py options]"}
shift
: "${SLURM_ARRAY_TASK_ID:?not an array task: submit with sbatch (the script sets --array=1-20)}"
K=$SLURM_ARRAY_TASK_ID

NODES=${NODES:-${SLURM_ARRAY_TASK_MAX:-20}}

# sbatch runs a copy of this script from the Slurm spool directory, so locate the repo from the submit directory.
if [[ -z "${REPO_DIR:-}" ]]; then
    REPO_DIR=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || true)
    [[ -f "$REPO_DIR/src/players/actor_critic_gae/local/train.sh" ]] || REPO_DIR=/storage/scratch1/6/snayak89/Tribes
fi
TRAIN_SH="$REPO_DIR/src/players/actor_critic_gae/local/train.sh"
[[ -x "$TRAIN_SH" ]] || { echo "ERROR: $TRAIN_SH not found or not executable (set REPO_DIR)"; exit 1; }
SLURM_DIR="$REPO_DIR/src/players/actor_critic_gae/slurm"
SWEEP_CONFIG=${SWEEP_CONFIG:-$SLURM_DIR/sweep.yaml}
[[ "$SWEEP_CONFIG" = /* ]] || SWEEP_CONFIG="$REPO_DIR/$SWEEP_CONFIG"
[[ -f "$SWEEP_CONFIG" ]] || { echo "ERROR: sweep config $SWEEP_CONFIG not found"; exit 1; }

# Same Python as train.sh (it needs pyyaml); exported so train.sh uses it too.
DEFAULT_VENV=/storage/scratch1/6/snayak89/tic-tac-toe/venv/bin/python
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$DEFAULT_VENV" ]]; then PYTHON=$DEFAULT_VENV; else PYTHON=python3; fi
fi
export PYTHON

SWEEP_DIR="${RUNS_DIR:-$REPO_DIR/runs/actor_critic_gae}/$SWEEP_NAME"
export RUNS_DIR="$SWEEP_DIR"     # train.sh writes each run to $RUNS_DIR/$RUN_NAME
export OVERWRITE=1               # a run without DONE is unfinished: restart it from scratch
mkdir -p "$SWEEP_DIR"

QUICK=()
[[ "${QUICK_TEST:-0}" == 1 ]] && QUICK=(--quick)
GRID=$("$PYTHON" "$SLURM_DIR/sweep_grid.py" "$SWEEP_CONFIG" --nodes "$NODES" --grid) || exit 1
mapfile -t MY_POINTS < <("$PYTHON" "$SLURM_DIR/sweep_grid.py" "$SWEEP_CONFIG" --nodes "$NODES" --task "$K" "${QUICK[@]}")
N_POINTS=$(( $(wc -l <<< "$GRID") - 1 ))
if (( K == 1 )); then
    echo "$GRID" > "$SWEEP_DIR/grid.tsv"
    cp "$SWEEP_CONFIG" "$SWEEP_DIR/sweep.yaml"
fi

# JAX: CPU only (no GPU probing), and keep BLAS threads within the allocation.
export JAX_PLATFORMS=cpu
NCPU=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

echo "=== sweep $SWEEP_NAME: $N_POINTS grid points over $NODES tasks; this is task $K" \
     "(job ${SLURM_ARRAY_JOB_ID:-?}_$K on $(hostname), $(date))"
echo "repo: $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo 'no git'))   extra args: $*"
echo "sweep config: $SWEEP_CONFIG   java: $(command -v java || echo 'NOT FOUND')   cpus: $NCPU"

failed=0
for line in "${MY_POINTS[@]}"; do
    IFS=$'\t' read -ra F <<< "$line"
    p=${F[0]} RUN_NAME=${F[1]} RUN_ARGS=("${F[@]:2}")
    if [[ -f "$SWEEP_DIR/$RUN_NAME/DONE" ]]; then
        echo "=== point $p ($RUN_NAME) already done, skipping"
        continue
    fi
    if [[ -f "$SWEEP_DIR/$RUN_NAME/DIVERGED" && "${RETRY_DIVERGED:-0}" != 1 ]]; then
        echo "=== point $p ($RUN_NAME) diverged before, skipping (RETRY_DIVERGED=1 retrains it)"
        continue
    fi
    echo "=== point $p: ${RUN_ARGS[*]} -> $SWEEP_DIR/$RUN_NAME on $(hostname) ($(date))"
    rm -f "$SWEEP_DIR/$RUN_NAME/DIVERGED"
    # The sweep's arguments come first, so the extra args on the sbatch line still win.
    # train.py's exit status: 0 completed, 1 crashed, 3 diverged (NaN/Inf), 143 killed. Details: <run>/run_info.json.
    status=0
    "$TRAIN_SH" "$RUN_NAME" "${RUN_ARGS[@]}" "$@" || status=$?
    if (( status == 0 )); then
        touch "$SWEEP_DIR/$RUN_NAME/DONE"
        echo "=== point $p finished ($(date))"
    elif (( status == 3 )); then
        touch "$SWEEP_DIR/$RUN_NAME/DIVERGED"
        echo "=== point $p DIVERGED (NaN/Inf, see run_info.json) ($(date)); not retried on resubmission"
        failed=$(( failed + 1 ))
    else
        echo "=== point $p FAILED with status $status ($(date)), see $SWEEP_DIR/$RUN_NAME/run_info.json and crash.json;" \
             "continuing with the next point"
        failed=$(( failed + 1 ))
    fi
done
echo "=== task $K done, $failed failed run(s), $(date)"
(( failed == 0 ))
