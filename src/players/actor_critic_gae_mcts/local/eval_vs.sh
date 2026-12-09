#!/usr/bin/env bash
# Play each trained GAE actor-critic + MCTS checkpoint one-on-one against a single opponent, using tournament.json's setup
# (game mode, seeds, repetitions, tribes, MCTS/RHEA settings, ...). For every model it writes a copy of the base config
# with "Players": ["AC-GAE-MCTS", <opponent>] and "AC-GAE-MCTS Model": <ckpt>, runs Tournament on it, and collects the results.
#
# Usage, from anywhere:
#   src/players/actor_critic_gae_mcts/local/eval_vs.sh <opponent> [sweep] [model ...]
#
#   src/players/actor_critic_gae_mcts/local/eval_vs.sh MCTS                                  # every run in sweep1
#   src/players/actor_critic_gae_mcts/local/eval_vs.sh MCTS sweep2                           # every run in sweep2
#   src/players/actor_critic_gae_mcts/local/eval_vs.sh Random sweep1 b0_lam0.9_lr3e-4 b0_lam0.95_lr3e-4
#   src/players/actor_critic_gae_mcts/local/eval_vs.sh Random sweep1 'b0_lam0.9_*'           # quoted: globbed in the sweep
#   src/players/actor_critic_gae_mcts/local/eval_vs.sh "Rule Based" runs/actor_critic_gae_mcts/gae runs/actor_critic_gae_mcts/gae/ac_002000.pkl
#   JOBS=8 BASE_CONFIG=my_tournament.json src/players/actor_critic_gae_mcts/local/eval_vs.sh RHEA sweep1
#
# <opponent> is a player name from Run.parsePlayerTypeStr: Random, "Rule Based", OSLA, MC, MCTS, RHEA, OEP, pMCTS,
#   EMCTS, "Do Nothing", ACGAE, AC-GAE-MCTS.
# [sweep] is a sweep name under <repo>/runs/actor_critic_gae_mcts/ or a path to a directory of runs (default sweep1).
#   It names the output directory and is where model names are looked up.
# A model is a run directory (its latest.pkl is used) or a .pkl file, given as a path or relative to the sweep
#   directory (globs allowed). Default: every run directory in the sweep.
#
# Environment:
#   BASE_CONFIG  tournament config to start from     (default <repo>/tournament.json)
#   OUT_DIR      where results go                    (default <repo>/runs/actor_critic_gae_mcts/eval/<sweep>_vs_<opponent>)
#   JOBS         tournaments run in parallel          (default 1)
#   GREEDY       true = most visited action / argmax over pi, false = sample (default: base config's "AC-GAE-MCTS Greedy", else true)
#   SEARCH       true = play with the MCTS, false = the raw actor (default: base config's "AC-GAE-MCTS Search", else true)
#   SIMS         simulations per decision (default: base config's "AC-GAE-MCTS Sims", else the checkpoint's config)
#   TRIBES_PYTHON Python with JAX for serve.py       (default: the tic-tac-toe venv if it exists, else python3)
#   JAVA_HEAP    heap of each Java process           (default 2g)
#   OVERWRITE=1  re-run models that already have a result
#   TASK_ID, NUM_TASKS  play only every NUM_TASKS-th model, starting at TASK_ID (1-based); slurm/eval_vs.sbatch
#                sets these so array tasks split the models. Each task compiles into its own classes_task<k>/,
#                writes summary_task<k>.tsv, and merges all task summaries into summary.tsv.
#
# Output, in $OUT_DIR/:
#   classes/               the compiled Java this evaluation uses (classes_task<k>/ for array tasks)
#   <model>.json           the tournament config for that model
#   <model>.out / .err     Tournament's stdout (FM: lines dropped) and stderr
#   summary.tsv            one line per model: games, AC-GAE-MCTS wins / win %, opponent wins / win %, mean score, model path

set -euo pipefail

OPP=${1:?"usage: $0 <opponent> [sweep] [model ...]"}
shift

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
cd "$REPO_DIR"

SWEEP=${1:-sweep1}
(( $# > 0 )) && shift
if [[ -d "$SWEEP" ]]; then SWEEP_DIR=$(realpath "$SWEEP")
else SWEEP_DIR=$REPO_DIR/runs/actor_critic_gae_mcts/$SWEEP; fi
BASE_CONFIG=${BASE_CONFIG:-$REPO_DIR/tournament.json}
OPP_TAG=$(echo "$OPP" | tr -c 'A-Za-z0-9_.\n-' '_')
OUT_DIR=${OUT_DIR:-$REPO_DIR/runs/actor_critic_gae_mcts/eval/$(basename "$SWEEP_DIR")_vs_$OPP_TAG}
JOBS=${JOBS:-1}
JAVA_HEAP=${JAVA_HEAP:-2g}
if [[ -z "${TRIBES_PYTHON:-}" ]]; then
    TRIBES_PYTHON=/storage/scratch1/6/snayak89/tic-tac-toe/venv/bin/python
    [[ -x "$TRIBES_PYTHON" ]] || TRIBES_PYTHON=python3
fi
export TRIBES_PYTHON
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}

[[ -f "$BASE_CONFIG" ]] || { echo "ERROR: base config $BASE_CONFIG not found"; exit 1; }

# ---- models: name|path pairs
MODELS=()
if (( $# == 0 )); then
    set -- "$SWEEP_DIR"/*/
fi
[[ -d "$SWEEP_DIR" ]] || { echo "ERROR: sweep directory $SWEEP_DIR not found"; exit 1; }
EXPANDED=()
for m in "$@"; do
    if [[ -e "$m" ]]; then EXPANDED+=("$m"); continue; fi
    shopt -s nullglob; matches=("$SWEEP_DIR"/$m); shopt -u nullglob     # relative to the sweep, glob allowed
    (( ${#matches[@]} > 0 )) && EXPANDED+=("${matches[@]}") || EXPANDED+=("$m")
done
for m in "${EXPANDED[@]}"; do
    m=${m%/}
    if [[ -d "$m" ]]; then
        [[ -f "$m/latest.pkl" ]] || { echo "skipping $m: no latest.pkl"; continue; }
        MODELS+=("$(basename "$m")|$(realpath "$m/latest.pkl")")
    elif [[ -f "$m" ]]; then
        MODELS+=("$(basename "$(dirname "$m")")_$(basename "$m" .pkl)|$(realpath "$m")")
    else
        echo "skipping $m: not a run directory or a .pkl file"
    fi
done
(( ${#MODELS[@]} > 0 )) || { echo "ERROR: no models found"; exit 1; }

# ---- array tasks: keep models TASK_ID-1, TASK_ID-1+NUM_TASKS, ...
CLASSES="$OUT_DIR/classes"
SUMMARY="$OUT_DIR/summary.tsv"
if [[ -n "${TASK_ID:-}" ]]; then
    NUM_TASKS=${NUM_TASKS:?"TASK_ID needs NUM_TASKS"}
    N_ALL=${#MODELS[@]}
    MINE=()
    for (( i = TASK_ID - 1; i < N_ALL; i += NUM_TASKS )); do MINE+=("${MODELS[$i]}"); done
    echo "task $TASK_ID/$NUM_TASKS: ${#MINE[@]} of $N_ALL models"
    (( ${#MINE[@]} > 0 )) || { echo "no models for this task"; exit 0; }
    MODELS=("${MINE[@]}")
    CLASSES="$OUT_DIR/classes_task$TASK_ID"
    SUMMARY="$OUT_DIR/summary_task$TASK_ID.tsv"
fi

# ---- compile once into OUT_DIR, so editing the repo during the evaluation is safe
mkdir -p "$CLASSES"
echo "compiling into $CLASSES"
javac -nowarn -cp lib/json.jar -d "$CLASSES" $(find src -name "*.java") 2>&1 | grep -v '^Note:' || true
[[ -f "$CLASSES/Tournament.class" ]] || { echo "ERROR: compilation failed"; exit 1; }

echo "opponent: $OPP   models: ${#MODELS[@]}   jobs: $JOBS   base config: $BASE_CONFIG"
echo "python: $TRIBES_PYTHON   output: $OUT_DIR"

# Writes $OUT_DIR/<name>.json from the base config: AC-GAE-MCTS vs the opponent, this model.
make_config() {
    "$TRIBES_PYTHON" -I - "$BASE_CONFIG" "$OUT_DIR/$1.json" "$OPP" "$2" "${GREEDY:-}" "${SEARCH:-}" "${SIMS:-}" <<'EOF'
import json, sys
base, out, opp, model, greedy, search, sims = sys.argv[1:8]
with open(base) as f:
    cfg = json.load(f)
tribes = cfg.get("Tribes", ["Xin Xi", "Imperius"])
if len(tribes) < 2:
    tribes = ["Xin Xi", "Imperius"]
cfg["Players"] = ["AC-GAE-MCTS", opp]
cfg["Tribes"] = tribes[:2]
cfg["AC-GAE-MCTS Model"] = model
if greedy:
    cfg["AC-GAE-MCTS Greedy"] = greedy.lower() == "true"
if search:
    cfg["AC-GAE-MCTS Search"] = search.lower() == "true"
if sims:
    cfg["AC-GAE-MCTS Sims"] = int(sims)
with open(out, "w") as f:
    json.dump(cfg, f, indent=2)
EOF
}

run_one() {
    local name=$1 ckpt=$2
    local out="$OUT_DIR/$name.out"
    if [[ -z "${OVERWRITE:-}" ]] && grep -q 'Player:0:AC_GAE_MCTS' "$out" 2>/dev/null; then
        echo "[$name] already done, skipping"
        return 0
    fi
    make_config "$name" "$ckpt"
    echo "[$name] started $(date +%T)"
    if java -Xmx"$JAVA_HEAP" -cp "$CLASSES:lib/json.jar" Tournament "$OUT_DIR/$name.json" \
            2> "$OUT_DIR/$name.err" | grep --line-buffered -v '^FM:' > "$out"; then
        echo "[$name] finished $(date +%T): $(grep 'Player:0:AC_GAE_MCTS' "$out" || echo 'no results line')"
    else
        echo "[$name] FAILED, see $OUT_DIR/$name.err"
    fi
}

for entry in "${MODELS[@]}"; do
    while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || true; done
    run_one "${entry%%|*}" "${entry#*|}" &
done
wait

# ---- summary: results lines look like [N:4];[%:75.00];[W:3];[S:...];...;[Player:0:AC_GAE_MCTS]
HEADER="model\tgames\tacgae_wins\tacgae_win_pct\topp_wins\topp_win_pct\tacgae_score\topp_score\tckpt"
{
    echo -e "model\tgames\tacgae_wins\tacgae_win_pct\topp_wins\topp_win_pct\tacgae_score\topp_score\tckpt"
    for entry in "${MODELS[@]}"; do
        name=${entry%%|*} ckpt=${entry#*|}
        a=$(grep -m1 'Player:0:' "$OUT_DIR/$name.out" 2>/dev/null || true)
        b=$(grep -m1 'Player:1:' "$OUT_DIR/$name.out" 2>/dev/null || true)
        field() { sed -nE "s/.*\[$1:([^]]*)\].*/\1/p" <<< "$2"; }
        if [[ -n "$a" ]]; then
            echo -e "$name\t$(field N "$a")\t$(field W "$a")\t$(field % "$a")\t$(field W "$b")\t$(field % "$b")\t$(field S "$a")\t$(field S "$b")\t$ckpt"
        else
            echo -e "$name\tFAILED\t\t\t\t\t\t\t$ckpt"
        fi
    done
} > "$SUMMARY"

echo
column -t -s $'\t' "$SUMMARY" | cut -c1-150
echo "summary: $SUMMARY"

# array task: merge every task's summary into summary.tsv (complete once the last task has finished)
if [[ -n "${TASK_ID:-}" ]]; then
    (
        flock 9
        { echo -e "$HEADER"; tail -q -n +2 "$OUT_DIR"/summary_task*.tsv | sort; } > "$OUT_DIR/summary.tsv.tmp"
        mv "$OUT_DIR/summary.tsv.tmp" "$OUT_DIR/summary.tsv"
    ) 9> "$OUT_DIR/.summary.lock"
    echo "merged summary ($(( $(wc -l < "$OUT_DIR/summary.tsv") - 1 )) models so far): $OUT_DIR/summary.tsv"
fi

# ---- plots (heatmaps.png, ranked.png, per_level.png here; overview.png across all evals). Best effort.
PLOT_PY=python3
"$TRIBES_PYTHON" -c "import matplotlib" 2>/dev/null && PLOT_PY=$TRIBES_PYTHON
if [[ -z "${TASK_ID:-}" ]] || (( $(ls "$OUT_DIR"/summary_task*.tsv 2>/dev/null | wc -l) >= ${NUM_TASKS:-1} )); then
    "$PLOT_PY" "$REPO_DIR/src/players/actor_critic_gae_mcts/python/plot_eval.py" "$OUT_DIR" || echo "plotting failed (non-fatal)"
fi
