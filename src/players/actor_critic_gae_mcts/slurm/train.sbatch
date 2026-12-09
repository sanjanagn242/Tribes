#!/bin/bash
#SBATCH -J acgm-sweep
#SBATCH -A gts-mhale30
#SBATCH -q inferno
#SBATCH -p cpu-gnr
#SBATCH --constraint=graniterapids
#SBATCH --array=1-20
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH -o /storage/scratch1/6/snayak89/Tribes/runs/actor_critic_gae_mcts/slurm_logs/%x-%A_%a.out
#
# Grid sweep of the GAE actor-critic + MCTS (players.actor_critic_gae_mcts) over entropy weight beta, GAE lambda and learning rate.
# Array of 20 tasks = 20 cpu-gnr nodes with 4 CPUs each. The grid points are dealt out round-robin (task k gets points
# k-1, k-1+NODES, ...) and each task trains its points one after the other, each a complete local/train.sh run.
# MCTS makes every game much slower than actor_critic_gae (measured vs random on one cpu-gnr core: ~6.5 s/game at
# sims=16, ~25 s/game at the default sims=50, i.e. ~3.5 min per iteration of 8 games; OSLA as the opponent is slower
# still). Size --iterations / sims / -t accordingly, e.g. --iterations 300 --set sims=16 fits in ~4.5 h per run.
#
# Usage:
#   sbatch src/players/actor_critic_gae_mcts/slurm/train.sbatch <sweep_name> [train.py options for every run]
#
#   sbatch src/players/actor_critic_gae_mcts/slurm/train.sbatch sweep1
#   sbatch src/players/actor_critic_gae_mcts/slurm/train.sbatch sweep2 --iterations 300 --set sims=16
#   BETAS="0 0.01" LAMS="0.95" LRS="1e-3 3e-4" sbatch --array=1-4 src/players/actor_critic_gae_mcts/slurm/train.sbatch sweep3
#   QUICK_TEST=1 sbatch --array=1-2 -t 00:15:00 src/players/actor_critic_gae_mcts/slurm/train.sbatch quick
#
# Sweep settings (environment variables at submit time; lists are space-separated):
#   BETAS   entropy bonus weights (config key beta)                             (default "0 0.01 0.05")
#   LAMS    GAE lambdas (config key lam)                                        (default "0 0.9 0.95 1")
#   LRS     learning rates, used for BOTH actor (alpha) and critic (alpha_phi)  (default "1e-3 3e-4 1e-4")
#   NODES   number of array tasks the grid is split over                        (default: the highest array task id)
# Plus everything local/train.sh reads (PYTHON, JAVA_HEAP, QUICK_TEST, RUNS_DIR), and java on PATH: sbatch passes the
# submitting shell's environment on.
# With a different --array, keep it 1-N (tasks with no grid point exit at once). Task ids above the grid size are idle.
#
# Output in $RUNS_DIR/<sweep_name>/ (RUNS_DIR default <repo>/runs/actor_critic_gae_mcts):
#   b<beta>_lam<lam>_lr<lr>/   one train.sh run dir per grid point (metrics.csv, eval.csv, checkpoints, train.log),
#                              plus an empty DONE file once that run finished successfully
#   grid.tsv                   grid point -> array task, beta, lam, lr
# Slurm logs: <repo>/runs/actor_critic_gae_mcts/slurm_logs/acgm-sweep-<jobid>_<task>.out
#
# Resuming: a task skips runs that have DONE and restarts any run without it from scratch, so after failures or
# time-outs just submit the same sweep again, all tasks or only some, keeping the full-size grid split:
#   NODES=20 sbatch --array=3,7 src/players/actor_critic_gae_mcts/slurm/train.sbatch sweep1
# With RESUME=1 a run without DONE instead continues from its latest.pkl (local/train.sh RESUME=1, train.py --resume):
#   RESUME=1 NODES=36 sbatch --array=2-9 -t 16:00:00 src/players/actor_critic_gae_mcts/slurm/train.sbatch sweep1
#
# Chunked training (long runs with a short -t, so less of the allocation is reserved at once): add
#   --signal=B:USR1@1800 --requeue --open-mode=append
# e.g. sbatch --array=1-36 -t 1-00:00:00 --signal=B:USR1@1800 --requeue --open-mode=append \
#          src/players/actor_critic_gae_mcts/slurm/train.sbatch sweep_50 --set sims=50
# 30 min before the time limit the run is asked to stop (STOP file): it finishes the current iteration, checkpoints
# latest.pkl and exits 75, and the task requeues itself (same job id, so afterany dependencies keep waiting) and
# resumes. Slurm here allows MaxBatchRequeue=5 requeues, i.e. at most 6 chunks per task; a task still unfinished
# after that says so in its log, and is continued by resubmitting it with RESUME=1 as above.

set -euo pipefail

SWEEP_NAME=${1:?"usage: sbatch $0 <sweep_name> [train.py options]"}
shift
: "${SLURM_ARRAY_TASK_ID:?not an array task: submit with sbatch (the script sets --array=1-20)}"
K=$SLURM_ARRAY_TASK_ID

BETAS=${BETAS:-"0 0.01 0.05"}
LAMS=${LAMS:-"0 0.9 0.95 1"}
LRS=${LRS:-"1e-3 3e-4 1e-4"}
read -ra BETA_LIST <<< "$BETAS"
read -ra LAM_LIST <<< "$LAMS"
read -ra LR_LIST <<< "$LRS"
NB=${#BETA_LIST[@]} NL=${#LAM_LIST[@]} NR=${#LR_LIST[@]}
N_POINTS=$(( NB * NL * NR ))
(( N_POINTS > 0 )) || { echo "ERROR: empty grid (BETAS='$BETAS' LAMS='$LAMS' LRS='$LRS')"; exit 1; }
NODES=${NODES:-${SLURM_ARRAY_TASK_MAX:-20}}

# Grid point $1 (0-based): sets BETA, LAM, LR, RUN_NAME (beta slowest, lr fastest).
grid_point() {
    BETA=${BETA_LIST[$(( $1 / (NL * NR) ))]}
    LAM=${LAM_LIST[$(( $1 / NR % NL ))]}
    LR=${LR_LIST[$(( $1 % NR ))]}
    RUN_NAME="b${BETA}_lam${LAM}_lr${LR}"
}

# sbatch runs a copy of this script from the Slurm spool directory, so locate the repo from the submit directory.
if [[ -z "${REPO_DIR:-}" ]]; then
    REPO_DIR=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || true)
    [[ -f "$REPO_DIR/src/players/actor_critic_gae_mcts/local/train.sh" ]] || REPO_DIR=/storage/scratch1/6/snayak89/Tribes
fi
TRAIN_SH="$REPO_DIR/src/players/actor_critic_gae_mcts/local/train.sh"
[[ -x "$TRAIN_SH" ]] || { echo "ERROR: $TRAIN_SH not found or not executable (set REPO_DIR)"; exit 1; }
SWEEP_DIR="${RUNS_DIR:-$REPO_DIR/runs/actor_critic_gae_mcts}/$SWEEP_NAME"
export RUNS_DIR="$SWEEP_DIR"     # train.sh writes each run to $RUNS_DIR/$RUN_NAME
export OVERWRITE=1               # a run without DONE is unfinished: restart it from scratch
RESTARTS=${SLURM_RESTART_COUNT:-0}
(( RESTARTS > 0 )) && export RESUME=1   # a requeued chunk continues its run instead of restarting it
MAX_REQUEUE=${MAX_REQUEUE:-5}           # = MaxBatchRequeue of this cluster (scontrol show config)
EXIT_STOPPED=75                         # train.py: stopped on request after checkpointing

# Time-limit warning (sbatch --signal=B:USR1@<s>): ask the current run to checkpoint and stop. train.sh runs in the
# background below so that this trap fires immediately instead of after the run ends.
STOP_FILE=""
STOP_REQUESTED=0
on_usr1() {
    STOP_REQUESTED=1
    echo "=== time limit near ($(date)): asking the current run to checkpoint and stop"
    [[ -n "$STOP_FILE" ]] && touch "$STOP_FILE"
}
trap on_usr1 USR1
mkdir -p "$SWEEP_DIR"

if (( K == 1 )); then
    { echo -e "point\ttask\tbeta\tlam\tlr\trun_name"
      for (( p = 0; p < N_POINTS; p++ )); do grid_point "$p"; echo -e "$p\t$(( p % NODES + 1 ))\t$BETA\t$LAM\t$LR\t$RUN_NAME"; done
    } > "$SWEEP_DIR/grid.tsv"
fi

# JAX: CPU only (no GPU probing), and keep BLAS threads within the allocation.
export JAX_PLATFORMS=cpu
NCPU=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

echo "=== sweep $SWEEP_NAME: $N_POINTS grid points over $NODES tasks; this is task $K" \
     "(job ${SLURM_ARRAY_JOB_ID:-?}_$K on $(hostname), $(date))"
echo "repo: $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo 'no git'))   extra args: $*"
echo "java: $(command -v java || echo 'NOT FOUND')   cpus: $NCPU"

failed=0
stopped=0
for (( p = K - 1; p < N_POINTS; p += NODES )); do
    grid_point "$p"
    if [[ -f "$SWEEP_DIR/$RUN_NAME/DONE" ]]; then
        echo "=== point $p ($RUN_NAME) already done, skipping"
        continue
    fi
    if (( STOP_REQUESTED )); then stopped=1; break; fi
    echo "=== point $p: beta=$BETA lam=$LAM lr=$LR -> $SWEEP_DIR/$RUN_NAME ($(date))"
    mkdir -p "$SWEEP_DIR/$RUN_NAME"
    STOP_FILE="$SWEEP_DIR/$RUN_NAME/STOP"
    rm -f "$STOP_FILE"
    # The sweep's --set comes first, so an explicit --set in the extra args still wins.
    "$TRAIN_SH" "$RUN_NAME" --set beta="$BETA" lam="$LAM" alpha="$LR" alpha_phi="$LR" "$@" &
    pid=$!
    while :; do
        wait "$pid" && rc=0 || rc=$?
        kill -0 "$pid" 2>/dev/null || break    # wait was only interrupted by USR1: keep waiting
    done
    STOP_FILE=""
    if (( rc == 0 )); then
        touch "$SWEEP_DIR/$RUN_NAME/DONE"
        echo "=== point $p finished ($(date))"
    elif (( rc == EXIT_STOPPED )); then
        echo "=== point $p checkpointed and stopped for the time limit ($(date))"
        stopped=1
        break
    else
        echo "=== point $p FAILED with status $rc ($(date)), continuing with the next point"
        failed=$(( failed + 1 ))
    fi
done

if (( stopped )); then
    if (( RESTARTS < MAX_REQUEUE )); then
        echo "=== task $K: requeueing for chunk $(( RESTARTS + 2 )) ($(date))"
        scontrol requeue "$SLURM_JOB_ID" && exit 0
        echo "=== task $K: requeue FAILED"
    fi
    echo "=== task $K: NOT FINISHED and not requeued (chunk $(( RESTARTS + 1 )), max $(( MAX_REQUEUE + 1 )))."
    echo "    continue it with: RESUME=1 NODES=$NODES sbatch --array=$K [same -t/--signal/... options] src/players/actor_critic_gae_mcts/slurm/train.sbatch $SWEEP_NAME $*"
    exit 1
fi
echo "=== task $K done, $failed failed run(s), $(date)"
(( failed == 0 ))
