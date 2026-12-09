"""Post-hoc diagnostics of one sweep run from its checkpoints (no retraining).

    python posthoc.py <run_dir> <out.json>

1. Greedy replay of the run's fixed eval games (eval_seed, eval_games from config.yaml) with
   - the iteration-0 network (fresh init with the run's seed): the untrained baseline
   - the last 5 checkpoints: win rate (checked against eval.csv: a determinism check), score margin,
     agent decisions per game, action-type frequencies, turns ended immediately, repeated actions.
2. Sampled-policy games (fixed rng) at checkpoints 0/500/1000/1500/1900: critic explained variance,
   entropy, and KL(pi_k || pi_{k+100}) on those states (drift over 100 updates; per-update KL wasn't logged).

Score margin = own score - opponent score from the observation at the agent's last decision
(obs globals own:score, opp1:score = score / 10000 clipped to [0, 1]), so it misses the opponent's final turn.
"""
import csv
import json
import os
import sys

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src/players/actor_critic_gae/python"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from agent import pad_batch  # noqa: E402
from rollout import to_batch, reward_to_go  # noqa: E402
from train import build_agent, load_checkpoint, eval_game_seeds  # noqa: E402
from tribes_env import TribesEnv  # noqa: E402

N_TILES, NODE_DIM = 121, 104
OWN_SCORE, OPP_SCORE = N_TILES * NODE_DIM + 10, N_TILES * NODE_DIM + 62
ACTION_TYPES = ["BUILD", "BURN_FOREST", "CLEAR_FOREST", "DESTROY", "GROW_FOREST", "LEVEL_UP",
                "RESOURCE_GATHERING", "SPAWN", "BUILD_ROAD", "END_TURN", "RESEARCH_TECH", "DECLARE_WAR",
                "SEND_STARS", "ATTACK", "CAPTURE", "CONVERT", "DISBAND", "EXAMINE", "HEAL_OTHERS",
                "MAKE_VETERAN", "MOVE", "RECOVER", "CLIMB_MOUNTAIN", "UPGRADE_BOAT", "UPGRADE_SHIP"]
END_TURN = ACTION_TYPES.index("END_TURN")


class Env:
    """TribesEnv that restarts itself if the Java side dies (a rare engine bug in level generation)."""

    def __init__(self, cp, cfg):
        self.cp, self.cfg = cp, cfg
        self.e = TribesEnv(cp, cfg, repo_dir=REPO)

    def restart(self):
        try:
            self.e.proc.kill()
        except Exception:
            pass
        self.e = TribesEnv(self.cp, self.cfg, repo_dir=REPO)


def play(agent, env, game_seed, seat, greedy, rng, record):
    """One game; returns dict with result, margin, length, action types, transitions (if record)."""
    obs, acts, r, done = env.e.reset(game_seed, seat)
    types, trans, last_obs, k = [], [], obs, 0
    turn_first, immediate_end, turns = True, 0, 0
    while not done:
        a = agent.act(obs, acts, rng, greedy=greedy)
        t = int(np.argmax(acts[a][:25]))
        types.append(t)
        if t == END_TURN:
            turns += 1
            if turn_first and len(acts) > 1:
                immediate_end += 1
            turn_first = True
        else:
            turn_first = False
        nobs, nacts, r, done = env.e.step(a)
        if record:
            trans.append({"obs": obs, "acts": acts, "action": a, "reward": r,
                          "next_obs": np.zeros_like(obs) if done else nobs, "done": float(done), "k": k})
        last_obs = obs
        obs, acts, k = nobs, nacts, k + 1
    if record:
        for tr, g in zip(trans, reward_to_go([x["reward"] for x in trans], agent.gamma)):
            tr["rtg"] = g
    own, opp = float(last_obs[OWN_SCORE]), float(last_obs[OPP_SCORE])
    run, best = 1, 1
    for i in range(1, len(types)):
        run = run + 1 if types[i] == types[i - 1] and types[i] != END_TURN else 1
        best = max(best, run)
    return {"result": float(r), "margin": (own - opp) * 10000, "own": own * 10000, "opp": opp * 10000, "saturated": own >= 1.0 or opp >= 1.0,
            "length": len(types), "types": types, "turns": turns, "immediate_end": immediate_end,
            "max_repeat": best, "trans": trans}


def safe_play(env, *a, **kw):
    for _ in range(3):
        try:
            return play(*a[:1], env, *a[1:], **kw)
        except (EOFError, BrokenPipeError, OSError):
            env.restart()
    return None


def greedy_eval(agent, env, seeds):
    games = [safe_play(env, agent, s, i % 2, True, None, False) for i, s in enumerate(seeds)]
    games = [g for g in games if g is not None]
    counts = np.bincount([t for g in games for t in g["types"]], minlength=25)
    return {
        "n": len(games),
        "wins": int(sum(g["result"] > 0 for g in games)),
        "draws": int(sum(g["result"] == 0 for g in games)),
        "win_rate": float(np.mean([g["result"] > 0 for g in games])),
        "margin_mean": float(np.mean([g["margin"] for g in games])),
        "margin_median": float(np.median([g["margin"] for g in games])),
        "saturated_frac": float(np.mean([g["saturated"] for g in games])),
        "length_mean": float(np.mean([g["length"] for g in games])),
        "length_min": int(min(g["length"] for g in games)),
        "length_max": int(max(g["length"] for g in games)),
        "turns_mean": float(np.mean([g["turns"] for g in games])),
        "immediate_end_frac": float(sum(g["immediate_end"] for g in games) / max(1, sum(g["turns"] for g in games))),
        "max_repeat_mean": float(np.mean([g["max_repeat"] for g in games])),
        "max_repeat_max": int(max(g["max_repeat"] for g in games)),
        "action_freq": {ACTION_TYPES[i]: float(c / counts.sum()) for i, c in enumerate(counts) if c},
        "norm_margin_mean": float(np.mean([(g["own"] - g["opp"]) / max(g["own"] + g["opp"], 1e-9) for g in games])),
        "own_mean": float(np.mean([g["own"] for g in games])), "opp_mean": float(np.mean([g["opp"] for g in games])),
        "per_game": [{"result": g["result"], "margin": g["margin"], "own": g["own"], "opp": g["opp"],
                      "length": g["length"], "immediate_end": g["immediate_end"], "turns": g["turns"]} for g in games],
    }


def sampled_diag(agent, params_k, params_next, env, n_games, seed):
    agent.params = params_k
    rng = np.random.default_rng(seed)
    games = []
    while len(games) < n_games:
        g = safe_play(env, agent, int(rng.integers(2 ** 62)), -1, False, rng, True)
        if g is not None:
            games.append(g)
    batch = to_batch([t for g in games for t in g["trans"]])
    b = pad_batch({k: np.asarray(v) for k, v in batch.items()})
    b = {k: jnp.asarray(v, jnp.int32 if k == "action" else jnp.float32) for k, v in b.items()}
    m, n = b["mask"], jnp.sum(b["mask"])

    def logp(theta):
        lg = agent.actor.apply(theta, b["obs"], b["acts"])
        return jax.nn.log_softmax(jnp.where(b["legal_mask"] > 0, lg, -1e9))

    lp = logp(params_k["theta"])
    legal = b["legal_mask"] > 0
    ent = -jnp.sum(jnp.where(legal, jnp.exp(lp) * lp, 0.0), -1)
    nlegal = jnp.sum(b["legal_mask"], -1)
    v = agent.critic.apply(params_k["phi"], b["obs"]).squeeze(-1)
    var = lambda x: float(jnp.sum(m * (x - jnp.sum(m * x) / n) ** 2) / n)
    out = {"entropy": float(jnp.sum(m * ent) / n), "log_legal": float(jnp.sum(m * jnp.log(jnp.maximum(nlegal, 1))) / n),
           "explained_var": 1.0 - var(b["rtg"] - v) / max(var(b["rtg"]), 1e-12),
           "win_rate": float(np.mean([g["result"] > 0 for g in games])), "n_states": int(n)}
    if params_next is not None:
        lq = logp(params_next["theta"])
        kl = jnp.sum(jnp.where(legal, jnp.exp(lp) * (lp - lq), 0.0), -1)
        out["kl_next100"] = float(jnp.sum(m * kl) / n)
    return out


def main():
    run, out_path = sys.argv[1], sys.argv[2]
    conf = yaml.safe_load(open(os.path.join(run, "config.yaml")))
    cfg, tr = conf["config"], conf["train"]
    # A run whose train.sh cleaned up after itself has no classes/: use the shared compile in POSTHOC_CLASSES.
    classes = os.path.join(run, "classes")
    if not os.path.isfile(os.path.join(classes, "players/actor_critic_gae/EnvServer.class")):
        classes = os.environ["POSTHOC_CLASSES"]
    env = Env(classes + ":" + os.path.join(REPO, "lib/json.jar"), cfg)
    agent = build_agent(cfg, env.e.obs_size, env.e.act_size, seed=tr["seed"])
    params0 = jax.device_get(agent.params)
    ckpts = sorted(int(f[3:9]) for f in os.listdir(run) if f.startswith("ac_") and f.endswith(".pkl"))
    ckpt_path = lambda it: os.path.join(run, f"ac_{it:06d}.pkl")
    if not ckpts and os.path.isfile(os.path.join(run, "DONE")) and os.path.isfile(os.path.join(run, "latest.pkl")):
        # cleaned-up run: only latest.pkl (= the final checkpoint) is left
        final = int(yaml.safe_load(open(os.path.join(run, "config.yaml")))["train"]["iterations"])
        ckpts = [final]
        ckpt_path = lambda it: os.path.join(run, "latest.pkl")
    P = lambda it: params0 if it == 0 else load_checkpoint(ckpt_path(it))["params"]
    seeds = eval_game_seeds(tr["eval_games"], tr["eval_seed"])[:int(os.environ.get("POSTHOC_N", 10 ** 9))]
    eval_csv = {}
    if os.path.isfile(os.path.join(run, "eval.csv")):
        eval_csv = {int(r["iter"]): float(r["win_rate"]) for r in csv.DictReader(open(os.path.join(run, "eval.csv")))}

    res = {"run": os.path.basename(run.rstrip("/")), "ckpts": ckpts, "greedy": {}, "sampled": {}}
    for it in [0] + ckpts[-5:]:
        agent.params = P(it)
        g = greedy_eval(agent, env, seeds)
        if it in eval_csv:
            g["eval_csv_win_rate"] = eval_csv[it]
        res["greedy"][it] = g
        print(it, {k: g[k] for k in ("win_rate", "margin_mean", "length_mean", "immediate_end_frac")}, flush=True)
    for it in [0, 500, 1000, 1500, 1900]:
        if it != 0 and it not in ckpts:
            continue
        nxt = it + 100 if (it + 100) in ckpts else None
        res["sampled"][it] = sampled_diag(agent, P(it), P(nxt) if nxt else None, env, int(os.environ.get("POSTHOC_SAMPLED", 18)), 777 + it)
        print("sampled", it, res["sampled"][it], flush=True)
    json.dump(res, open(out_path, "w"))
    env.e.close()


if __name__ == "__main__":
    main()
