#!/bin/bash
#SBATCH -J round-robin
#SBATCH -A gts-mhale30
#SBATCH -q inferno
#SBATCH -p cpu-gnr
#SBATCH --constraint=graniterapids
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH -o /storage/scratch1/6/snayak89/Tribes/results/slurm_logs/%x-%j.out
#
# Pairwise round-robin (round_robin.py) on one node, every pair in parallel.
#
#   sbatch round_robin.sbatch [config] [round_robin.py options]
#   sbatch round_robin.sbatch round_robin_100.json            # 5 players, 10 pairs x 100 games
#   sbatch round_robin.sbatch round_robin_100.json --players MCTS RHEA
#
# Compiles src/ into out/ first. Results: results/round_robin_<timestamp>/ (summary.txt once all pairs finish).
# Slurm log: results/slurm_logs/round-robin-<jobid>.out

set -euo pipefail
REPO_DIR=${REPO_DIR:-$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel 2>/dev/null || echo /storage/scratch1/6/snayak89/Tribes)}
cd "$REPO_DIR"
CONFIG=${1:-tournament.json}
(( $# > 0 )) && shift
echo "=== round robin, config $CONFIG, job ${SLURM_JOB_ID:-?} on $(hostname), $(date)"
echo "repo: $REPO_DIR ($(git rev-parse --short HEAD 2>/dev/null || echo 'no git'))   args: $*"
# --jobs: all pairs at once (10 for 5 players); one CPU each is enough.
python3 -u round_robin.py "$CONFIG" --compile --jobs "${JOBS:-${SLURM_CPUS_PER_TASK:-12}}" "$@"
echo "=== done, $(date)"
