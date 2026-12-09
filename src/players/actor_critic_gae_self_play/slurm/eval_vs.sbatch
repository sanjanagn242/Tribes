#!/bin/bash
#SBATCH -J acgae-eval
#SBATCH -A gts-mhale30
#SBATCH -q inferno
#SBATCH -p cpu-gnr
#SBATCH --constraint=graniterapids
#SBATCH --array=1-20
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -o /storage/scratch1/6/snayak89/Tribes/runs/actor_critic_gae_self_play/slurm_logs/%x-%A_%a.out
#
# Multi-node version of local/eval_vs.sh: every trained GAE actor-critic model of a sweep plays one-on-one against a
# single opponent, with tournament.json's setup. The models are dealt out round-robin over the array tasks (task k
# gets models k-1, k-1+NODES, ...), and each task runs local/eval_vs.sh on its share.
#
# Usage, from the repo root:
#   sbatch src/players/actor_critic_gae_self_play/slurm/eval_vs.sbatch <opponent> [sweep] [model ...]
#
#   sbatch src/players/actor_critic_gae_self_play/slurm/eval_vs.sbatch MCTS                    # every run in sweep1
#   sbatch src/players/actor_critic_gae_self_play/slurm/eval_vs.sbatch MCTS sweep2
#   sbatch src/players/actor_critic_gae_self_play/slurm/eval_vs.sbatch "Rule Based" sweep1 'b0_*'
#   sbatch --array=1-4 src/players/actor_critic_gae_self_play/slurm/eval_vs.sbatch Random sweep1
#   BASE_CONFIG=$PWD/my_tournament.json sbatch src/players/actor_critic_gae_self_play/slurm/eval_vs.sbatch RHEA sweep1
#
# Arguments are those of local/eval_vs.sh (see its header). Environment, passed on from the submitting shell:
#   NODES        number of array tasks the models are split over (default: the highest array task id)
#   JOBS         tournaments each task runs at once             (default: cpus-per-task / 2)
#   plus everything eval_vs.sh reads: BASE_CONFIG, OUT_DIR, GREEDY, TRIBES_PYTHON, JAVA_HEAP, OVERWRITE.
#   Give BASE_CONFIG/OUT_DIR as absolute paths, or relative to the repo root.
# With a different --array, keep it 1-N. Tasks with no model exit at once.
#
# Output in <repo>/runs/actor_critic_gae_self_play/eval/<sweep>_vs_<opponent>/ (see eval_vs.sh), with logs/summary_task<k>.tsv
# per task; summary.tsv is the merge of all of them and is complete once the last task has finished.
# Slurm logs: <repo>/runs/actor_critic_gae_self_play/slurm_logs/acgae-eval-<jobid>_<task>.out
#
# Resuming: models that already have a result are skipped, so after failures or time-outs submit the same command
# again (all tasks, or only some with the same split, e.g. NODES=20 sbatch --array=3,7 ...).

set -euo pipefail

: "${1:?usage: sbatch $0 <opponent> [sweep] [model ...]}"
: "${SLURM_ARRAY_TASK_ID:?not an array task: submit with sbatch (the script sets --array=1-20)}"

# sbatch runs a copy of this script from the Slurm spool directory, so locate the repo from the submit directory.
if [[ -z "${REPO_DIR:-}" ]]; then
    REPO_DIR=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || true)
    [[ -f "$REPO_DIR/src/players/actor_critic_gae_self_play/local/eval_vs.sh" ]] || REPO_DIR=/storage/scratch1/6/snayak89/Tribes
fi
EVAL_SH="$REPO_DIR/src/players/actor_critic_gae_self_play/local/eval_vs.sh"
[[ -x "$EVAL_SH" ]] || { echo "ERROR: $EVAL_SH not found or not executable (set REPO_DIR)"; exit 1; }

export TASK_ID=$SLURM_ARRAY_TASK_ID
export NUM_TASKS=${NODES:-${SLURM_ARRAY_TASK_MAX:-20}}
NCPU=${SLURM_CPUS_PER_TASK:-4}
export JOBS=${JOBS:-$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))}

# JAX (serve.py): CPU only, and keep BLAS threads within the allocation.
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"

echo "=== eval vs $1, task $TASK_ID/$NUM_TASKS (job ${SLURM_ARRAY_JOB_ID:-?}_$TASK_ID on $(hostname), $(date))"
echo "repo: $REPO_DIR ($(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo 'no git'))   args: $*"
echo "java: $(command -v java || echo 'NOT FOUND')   cpus: $NCPU   jobs: $JOBS"

"$EVAL_SH" "$@"
echo "=== task $TASK_ID done, $(date)"
