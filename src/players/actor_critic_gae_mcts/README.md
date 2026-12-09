# GAE Actor-Critic + MCTS (`players.actor_critic_gae_mcts`)

The tic-tac-toe agent from `tic-tac-toe/actor-critic/mcts-actor-critic-with-greedy`, playing Tribes against a fixed opponent: `players.RandomAgent` or `players.osla.OneStepLookAheadAgent`.

It is [`actor_critic_gae`](../actor_critic_gae/README.md) with one change, made the same way as in tic-tac-toe: **MCTS picks the agent's actions in the training games.** The search uses the actor's priors and the critic's leaf values. Inside the search, the opponent's turns are played by the opponent's own agent. The actor and critic are then trained on those games.

```
actor    pi_theta(a|s)  ActionScorer: MLP([obs(s) ; act(s,a)]) -> one logit per legal action    (as in actor_critic_gae)
critic   U_phi(s)       MLP(obs(s)) -> scalar, regressed on the Monte Carlo reward-to-go G_t
behaviour             a ~ MCTS visit counts  (visits^(1/T) for the first temp_moves decisions, then argmax), prob mu(a)
actor    loss           -( mean gamma^k * rho_t * A_t * log pi(a_t|s_t)  +  beta * mean H(pi(.|s_t)) )
         rho_t          min(1, pi(a_t|s_t) / mu(a_t))   (stop-gradient; off_policy: false drops it)
         A_t (GAE)      sum_l (gamma*lam)^l delta_{t+l},  delta_t = r_t + gamma (1 - done_t) U(s'_t) - U(s_t)
critic   loss           0.5 * mean (U(s_t) - G_t)^2
```

**The opponent is fixed and is the same everywhere.** The `opponent` key (`random` | `osla`) sets who sits in the other seat in the training games, in the periodic eval, and inside the search.

## The search ([python/mcts.py](python/mcts.py))

This is tic-tac-toe's `mcts.py` with the same four steps. The tree branches only on the agent's decisions, and every value is from the agent's point of view.

1. **Select.** PUCT: `Qn + c_puct * P * sqrt(N) / (1 + N_edge)`, where `P` is the actor's softmax over the state's legal actions. At training time, Dirichlet noise is mixed into the root priors.
   - `Qn` is Q normalised to [0, 1] by the node's **bounds**: the min and max of all values backed up into its edges, the same as `bounds` in [`players.mcts.SingleTreeNode`](../mcts/SingleTreeNode.java).
   - This way the children are compared on one scale, and the exploration term keeps the same weight against them whatever range the values fall in at that node. Values are near 0 early in training and near ±1 late in a game.
   - Q is used raw until the node has seen two different values. Unvisited edges score 0.
   - `normalize_q: false` gives tic-tac-toe's raw Q.
2. **Step.** Java plays the edge's action on a copy of the node's state (`sim_step`), then plays on until the agent's next decision.
   - If the action ended the agent's turn, the opponent's whole turn is played by its own agent, so the outcome is a sample.
   - Each sample gets its own child, up to `max_outcomes` per edge. After that, a traversal reuses one of the stored samples, chosen uniformly.
   - An action inside the agent's own turn has a single child.
3. **Evaluate.** The critic gives `U(leaf)`, or 0 at a terminal state.
4. **Backup.** Each edge on the path gets `r + gamma * G`.

The game states stay in Java ([SearchModel.java](SearchModel.java)); Python holds only node ids plus the encoded obs and actions that the networks need. A decision with a single legal action is played without searching.

`GameState.advance()` alone never increases the tick, because only `Game` does that. So `SearchModel` increases it through [`core.game.SearchHooks`](../../core/game/SearchHooks.java) when a round ends. Simulated turns therefore collect income, and the 30-turn limit ends a simulated game as it does a real one.

## Running

From the repo root:

```bash
QUICK_TEST=1 src/players/actor_critic_gae_mcts/local/train.sh quick                      # few minutes, end-to-end check
src/players/actor_critic_gae_mcts/local/train.sh s16 --set sims=16 --iterations 300      # vs random
src/players/actor_critic_gae_mcts/local/train.sh osla_s16 --set opponent=osla sims=16 --iterations 300
python src/players/actor_critic_gae_mcts/python/plot.py runs/actor_critic_gae_mcts/s16
sbatch src/players/actor_critic_gae_mcts/slurm/train.sbatch sweep1 --iterations 300 --set sims=16
src/players/actor_critic_gae_mcts/local/eval_vs.sh MCTS sweep1                           # head-to-head, as for ACGAE
```

The scripts are the `actor_critic_gae` ones with the paths changed, so their headers apply. Runs go to `runs/actor_critic_gae_mcts/<name>/`, which contains:

- `metrics.csv`, which also has `rho_mean`
- `eval.csv`, which holds both evaluations, as in tic-tac-toe:
  - the greedy actor (`win_rate`, ...) on `--eval_games` games
  - the MCTS without noise, playing the most visited action (`mcts_win_rate`, ...), on `--mcts_eval_games` games (default 20)
- checkpoints, `train.log` and `metrics.png`

**Cost.** Every agent decision runs a search, so training is much slower than `actor_critic_gae`. Measured against random on one core:

| `sims` | Time per game | Time per iteration (8 games) |
|---|---|---|
| 16 | ~6.5 s | ~1 min |
| 50 (default) | ~25 s | ~3.5 min |

With `opponent=osla`, every simulated opponent turn is itself a one-step search, so expect it to be slower again.

### Playing a trained model in `Play` or `Tournament`

The player is registered as `"AC-GAE-MCTS"`. Java starts [python/serve.py](python/serve.py) with the checkpoint. For each decision, Python runs the MCTS and asks the Java player for every simulated step ([PythonSearchPolicy.java](PythonSearchPolicy.java)). The search models the other tribes as the opponent the checkpoint was trained against.

```bash
TRIBES_PYTHON=/storage/scratch1/6/snayak89/tic-tac-toe/venv/bin/python \
java -cp out:lib/json.jar Tournament tournament.json
```

Set it up with these `tournament.json` keys. The matching `-Dtribes.acgaemcts.*` properties take precedence.

| Key | Default | Meaning |
|---|---|---|
| `"AC-GAE-MCTS Model"` | none | path to `latest.pkl` |
| `"AC-GAE-MCTS Search"` | `true` | `false` plays the raw actor, like ACGAE |
| `"AC-GAE-MCTS Sims"` | the checkpoint's `sims` | simulations per decision |
| `"AC-GAE-MCTS Greedy"` | `true` | `true` plays the most visited action; `false` samples from the visit shares |

## Files

| File | Role (tic-tac-toe counterpart) |
|---|---|
| [python/mcts.py](python/mcts.py) | `mcts.py`: `MCTS.search`, `choose_action` |
| [python/agent.py](python/agent.py) | `agent.py`: `actor_critic_gae`'s agent plus the off-policy weight `rho` |
| [python/rollout.py](python/rollout.py) | `rollout.py`: MCTS picks the actions; transitions store `behavior_prob` |
| [python/train.py](python/train.py) | `train.py` + the variant's `__init__.py`: MCTS attached in `build_agent`, `rho_mean`, both evaluations |
| [python/tribes_env.py](python/tribes_env.py) | `game.py` + `env_step`, plus `root()` / `sim_step()` for the search |
| [python/serve.py](python/serve.py) | runs the search for the `AC-GAE-MCTS` player |
| [python/config.yaml](python/config.yaml) | `config.yaml`: the GAE keys + `off_policy`, `sims`, `c_puct`, `dirichlet_*`, `temperature`, `temp_moves`, `max_outcomes`, `normalize_q` |
| [EnvServer.java](EnvServer.java) | `actor_critic_gae`'s EnvServer + the ROOT / SIM_STEP ops |
| [SearchModel.java](SearchModel.java) | the search's forward model: node store, the agent's action, then the opponent's turn |
| [ActorCriticGAEMCTSPlayer.java](ActorCriticGAEMCTSPlayer.java), [PythonSearchPolicy.java](PythonSearchPolicy.java) | `"AC-GAE-MCTS"` in `Run` |
| [ActorCriticGAEMCTSParams.java](ActorCriticGAEMCTSParams.java) | `ActorCriticGAEParams` + `USE_SEARCH`, `SIMS` |

The state and action features are [`actor_critic_gae/Features.java`](../actor_critic_gae/Features.java) (encoders in [`actor_critic_gae/encoding/`](../actor_critic_gae/encoding/README.md)), shared with ACGAE.

## Differences from tic-tac-toe

| Tic-tac-toe | Here |
|---|---|
| The opponent's reply is one move, and each distinct reply is a child | The opponent's reply is a whole turn, and each sample is a child, up to `max_outcomes` |
| `temp_moves: 2`, out of ~4 agent moves | `temp_moves: 30`, out of ~100-200 agent decisions |
| `game.step` in Python | `sim_step` on a copy of the state, in Java |
| Raw Q in PUCT | Q normalised by the node's [min, max] bounds (`normalize_q`) |
| All actions are deterministic | Actions inside the agent's turn are treated as deterministic; the few random ones, such as examining ruins, keep their first sample |
