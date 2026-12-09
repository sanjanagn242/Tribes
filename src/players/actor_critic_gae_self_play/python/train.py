"""Trains the GAE actor-critic on Tribes by self-play (tic-tac-toe's train.py, one variant).

Both seats of every training game are played by the agent, with the same weights. Both collect data: each
seat's decisions are one trajectory from its own point of view. Every episodes_per_iter games, all their
trajectories (2 per game) make one batch and one gradient step, and the next games are played with the
updated weights. The periodic eval plays the greedy policy against a fixed opponent (config key opponent:
random | osla | mcts | mixed | acgae:<name>), since a self-play win rate is always about 50%.

    python train.py --classpath <compiled Tribes classes>:lib/json.jar --out <run dir> [--set lam=0.95 ...]

local/train.sh compiles Tribes and calls this for you. Writes to the run directory:
    config.yaml   the config used (+ training settings), so checkpoints can be reloaded
    metrics.csv   METRICS, averaged over every --log_every iterations (win/draw/loss rates: seat 0's, in self-play)
    eval.csv      greedy-policy win/draw/loss rates vs the fixed opponent, every --eval_every iterations, and the
                  mean final scores (own_score, opp_score), score margin (mean of per-game own - opp) and
                  normalised margin (mean of per-game (own - opp) / (own + opp)) on those games
    eval_games.csv  one row per eval game: final scores (Game.getScores(), as Tournament reports them) and result
    ac_*.pkl      checkpoints; latest.pkl is the most recent (load with --init, or play it from Run)
    metrics.png   plot of the above, redrawn at every eval (skip with --no_plot)
"""
import argparse
import csv
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from agent import ActorCriticAgent, pad_batch
from networks import ActionScorer, MLP
from rollout import play_episode, to_batch
from tribes_env import REPO_DIR, TribesEnv

HERE = os.path.dirname(os.path.abspath(__file__))

METRICS = ["actor_loss", "critic_loss", "entropy", "value_mean", "return_mean",
           "td_error_abs", "win_rate", "draw_rate", "loss_rate", "moves_per_game",
           "approx_kl", "grad_norm_actor", "grad_norm_critic", "explained_var"]


# ---------------------------------------------------------------- config

def load_config(path, overrides=()):
    """config.yaml with KEY=VALUE overrides applied (values parsed as YAML)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        if key not in cfg:
            raise SystemExit(f"unknown config key {key!r}; keys: {', '.join(cfg)}")
        v = yaml.safe_load(value)
        if isinstance(v, str) and key not in ("game_mode", "opponent"):
            try:
                v = float(v)            # YAML reads 5e-4 as a string
            except ValueError:
                pass
        if key == "tribes" and isinstance(v, str):
            v = [s.strip() for s in v.split(",")]
        cfg[key] = v
    check_opponent(cfg)
    return cfg


def check_opponent(cfg):
    """opponent: random | osla | mcts | mixed, or acgae:<name> with <name> a key of acgae_models."""
    opp = str(cfg.get("opponent", "random")).strip()
    kind, _, name = opp.partition(":")
    if kind.lower() == "acgae":
        models = cfg.get("acgae_models") or {}
        if name not in models:
            raise SystemExit(f"opponent {opp!r}: no acgae_models entry {name!r} (entries: {', '.join(models) or 'none'})")
        if not os.path.isfile(models[name]):
            raise SystemExit(f"opponent {opp!r}: checkpoint not found: {models[name]}")
        cfg["opponent"] = f"acgae:{name}"
    elif opp.lower() in ("random", "osla", "mcts", "mixed"):
        cfg["opponent"] = opp.lower()
    else:
        raise SystemExit(f"opponent must be random, osla, mcts, mixed or acgae:<name>, got {opp!r}")


def build_agent(cfg, obs_size, act_size, seed=0):
    hidden = tuple(cfg["hidden"])
    return ActorCriticAgent(ActionScorer(hidden=hidden), MLP(1, hidden=hidden), obs_size, act_size,
                            gamma=cfg["gamma"], alpha=cfg["alpha"], alpha_phi=cfg["alpha_phi"],
                            beta=cfg.get("beta", 0.0), lam=cfg.get("lam", 0.95), seed=seed)


def save(agent, path, cfg, env):
    with open(path, "wb") as f:
        pickle.dump({"params": jax.device_get(agent.params), "config": cfg, "obs_size": env.obs_size,
                     "act_size": env.act_size, "board_size": env.board_size}, f)


def load_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- collect + diagnostics (__init__.py)

def collect(agent, env, rng, cfg):
    """Plays episodes_per_iter self-play games with the current weights; returns (batch, pre-update stats).
    The batch holds both seats' trajectories of every game."""
    games = [play_episode(agent, env, rng, self_play=True) for _ in range(cfg["episodes_per_iter"])]
    batch = to_batch([t for trajs, _ in games for traj in trajs.values() for t in traj])
    return batch, {**game_stats(games), **batch_stats(agent, batch)}


_stats_jit = {}


def batch_stats(agent, batch):
    """Diagnostics on a batch, using the parameters before this iteration's update.

        entropy       mean policy entropy over legal moves (falls as the policy sharpens)
        value_mean    mean critic U(s)
        return_mean   mean reward-to-go, the critic's target (U(s) should track it)
        td_error_abs  mean |r + gamma * U(s') * (1 - done) - U(s)|, the one-step TD error
    """
    if agent not in _stats_jit:
        def stats(params, b):
            logits = agent.actor.apply(params["theta"], b["obs"], b["acts"])
            logp = jax.nn.log_softmax(jnp.where(b["legal_mask"] > 0, logits, -1e9))
            p = jnp.exp(logp)
            entropy = -jnp.sum(jnp.where(b["legal_mask"] > 0, p * logp, 0.0), axis=-1)
            v = agent.critic.apply(params["phi"], b["obs"]).squeeze(-1)
            v_next = agent.critic.apply(params["phi"], b["next_obs"]).squeeze(-1)
            td = b["reward"] + agent.gamma * (1.0 - b["done"]) * v_next - v
            n = jnp.sum(b["mask"])
            mean = lambda x: jnp.sum(b["mask"] * x) / n
            return mean(entropy), mean(v), mean(jnp.abs(td))
        _stats_jit[agent] = jax.jit(stats)

    b = pad_batch({k: np.asarray(v) for k, v in batch.items()})
    entropy, v, td = _stats_jit[agent](agent.params, b)
    return {"entropy": float(entropy), "value_mean": float(v),
            "return_mean": float(np.mean(batch["rtg"])), "td_error_abs": float(td)}


_diag_jit = {}


def prepare(batch):
    """The padded float32/int32 batch agent.update() builds internally."""
    b = {k: jnp.asarray(v) for k, v in pad_batch({k: np.asarray(v) for k, v in batch.items()}).items()}
    for key in ("obs", "acts", "next_obs", "reward", "done", "rtg", "k", "legal_mask", "mask"):
        b[key] = b[key].astype(jnp.float32)
    b["action"] = b["action"].astype(jnp.int32)
    return b


def update_diagnostics(agent, batch):
    """Diagnostics of one update, computed outside agent.update (which is left untouched, so runs reproduce
    bit for bit whether or not these are logged). Call as  pre = ...pre(b); agent.update(...); ...post(pre, b).

        grad_norm_actor/critic  global L2 norm of each network's gradient (no clipping is applied)
        explained_var           1 - Var(rtg - U(s)) / Var(rtg) on the batch, before the update
        approx_kl               mean over the batch's states of KL(pi_old || pi_new) over legal moves
    """
    if agent not in _diag_jit:
        def logp_all(theta, b):
            logits = agent.actor.apply(theta, b["obs"], b["acts"])
            return jax.nn.log_softmax(jnp.where(b["legal_mask"] > 0, logits, -1e9))

        def pre(params, b):
            ga = jax.grad(agent.actor_loss)(params["theta"], params["phi"], b)
            gc = jax.grad(agent.critic_loss)(params["phi"], b)
            gnorm = lambda g: jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
            v = agent.critic.apply(params["phi"], b["obs"]).squeeze(-1)
            m, n = b["mask"], jnp.sum(b["mask"])
            var = lambda x: jnp.sum(m * (x - jnp.sum(m * x) / n) ** 2) / n
            ev = 1.0 - var(b["rtg"] - v) / jnp.maximum(var(b["rtg"]), 1e-12)
            return logp_all(params["theta"], b), gnorm(ga), gnorm(gc), ev

        def kl(theta_new, logp_old, b):
            logp_new = logp_all(theta_new, b)
            legal = b["legal_mask"] > 0
            per_state = jnp.sum(jnp.where(legal, jnp.exp(logp_old) * (logp_old - logp_new), 0.0), axis=-1)
            return jnp.sum(b["mask"] * per_state) / jnp.sum(b["mask"])

        _diag_jit[agent] = (jax.jit(pre), jax.jit(kl))
    return _diag_jit[agent]


def game_stats(games):
    """Outcome rates and length of the self-play training games (sampled, not greedy, policy).
    The rates are seat 0's (both seats are the agent, so this shows any first-mover advantage);
    moves_per_game is decisions per seat per game, comparable with the fixed-opponent agent's."""
    results = np.array([outcomes[0] for _, outcomes in games])   # seat 0's final reward = +1 / 0 / -1
    return {"win_rate": float(np.mean(results > 0)), "draw_rate": float(np.mean(results == 0)),
            "loss_rate": float(np.mean(results < 0)),
            "moves_per_game": float(np.mean([len(traj) for trajs, _ in games for traj in trajs.values()]))}


def log_line(m):
    return (f"actor {m['actor_loss']:+.4f} critic {m['critic_loss']:.4f} "
            f"entropy {m['entropy']:.3f} |td| {m['td_error_abs']:.3f} | "
            f"self-play seat0 W/D/L {m['win_rate']:.2f}/{m['draw_rate']:.2f}/{m['loss_rate']:.2f} | "
            f"moves {m['moves_per_game']:.0f} | kl {m['approx_kl']:.2e} |g| {m['grad_norm_actor']:.2f} "
            f"EV {m['explained_var']:+.2f}")


def eval_game_seeds(n, eval_seed):
    """The eval's fixed game list: game i is always the same game (level, engine, opponent) for a given eval_seed,
    whatever the training seed or n (a longer list extends a shorter one)."""
    return [int(s) for s in np.random.default_rng(eval_seed).integers(2 ** 62, size=n)]


def evaluate(agent, env, game_seeds, games=None):
    """Greedy policy vs the env's fixed opponent (cfg["opponent"]) on the fixed game list, seats alternating
    (game i: seat i % 2). The same games at every evaluation and in every run with the same eval_seed,
    so changes in the win rate come from the policy, not from which games were drawn.
    Returns (wins, draws, losses); if `games` is a list, one game_scores() row per game is appended to it."""
    w = d = l = 0
    for i, game_seed in enumerate(game_seeds):
        _, outcomes = play_episode(agent, env, None, greedy=True, seat=i % 2, record=False, game_seed=game_seed,
                                   self_play=False)
        # The engine numbers players by the level's tribe order, so the agent's player id (which indexes
        # outcomes) is not always the seat requested: EnvServer reports the real one at the end of the game.
        r = outcomes[env.agent_seat]
        w, d, l = w + (r > 0), d + (r == 0), l + (r < 0)
        if games is not None:
            games.append(game_scores(env, i, game_seed, i % 2, r))
    return w, d, l

def game_scores(env, i, game_seed, seat, result):
    """One eval game's row for eval_games.csv: final scores of the game that just ended, from EnvServer."""
    agent_id, scores = env.final_scores()
    own = scores[agent_id]
    opp = max(s for j, s in enumerate(scores) if j != agent_id)
    return {"game": i, "game_seed": game_seed, "seat": seat, "agent_id": agent_id, "result": result,
            "own_score": own, "opp_score": opp, "margin": own - opp}


def score_summary(games):
    """eval.csv score columns: means over the eval games of the final scores and of the per-game margins."""
    own = np.array([g["own_score"] for g in games], float)
    opp = np.array([g["opp_score"] for g in games], float)
    return {"own_score": own.mean(), "opp_score": opp.mean(), "margin": (own - opp).mean(),
            "norm_margin": np.mean((own - opp) / np.maximum(own + opp, 1.0))}


# ---------------------------------------------------------------- main loop

class CsvLog:
    """Writes one row per call to a CSV file, starting a fresh file each run."""

    def __init__(self, path, columns):
        self.columns = ["iter"] + list(columns)
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.columns)

    def write(self, it, row):
        self.w.writerow([it] + [row[c] for c in self.columns[1:]])
        self.f.flush()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classpath", required=True, help="compiled Tribes classes + lib/json.jar")
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                    help="override config.yaml keys (may be repeated)")
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_games", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_seed", type=int, default=10_000,
                    help="seed of the fixed eval game list, independent of --seed (10000 = the old list of seed-0 runs)")
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights (fresh Adam state)")
    ap.add_argument("--java_heap", default="2g")
    ap.add_argument("--repo", default=REPO_DIR, help="Tribes repo root (the game reads terrainProbs.json there)")
    ap.add_argument("--no_plot", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        settings = {k: v for k, v in vars(args).items() if k not in ("set", "out", "no_plot", "classpath", "repo")}
        yaml.safe_dump({"agent": "actor_critic_gae_self_play", "config": cfg, "train": settings}, f, sort_keys=False)

    env = TribesEnv(args.classpath, cfg, heap=args.java_heap, repo_dir=args.repo)
    agent = build_agent(cfg, env.obs_size, env.act_size, seed=args.seed)
    if args.init:
        agent.params = load_checkpoint(args.init)["params"]
        agent.a_state = agent.actor_opt.init(agent.params["theta"])
        agent.c_state = agent.critic_opt.init(agent.params["phi"])
    rng = np.random.default_rng(args.seed)
    eval_seeds = eval_game_seeds(args.eval_games, args.eval_seed)
    print(f"agent actor_critic_gae_self_play | config {cfg} | obs {env.obs_size} act {env.act_size} | out {args.out}",
          flush=True)

    metrics_log = CsvLog(os.path.join(args.out, "metrics.csv"), METRICS)
    eval_log = CsvLog(os.path.join(args.out, "eval.csv"), ["win_rate", "draw_rate", "loss_rate", "own_score", "opp_score", "margin", "norm_margin"])
    games_log = CsvLog(os.path.join(args.out, "eval_games.csv"), ["game", "game_seed", "seat", "agent_id", "result", "own_score", "opp_score", "margin"])
    running, t0 = [], time.time()
    try:
        for it in range(1, args.iterations + 1):
            # 1. Collect experience
            batch, stats = collect(agent, env, rng, cfg)

            # 2. Update the agent (diagnostics around it don't change the update)
            pre_fn, kl_fn = update_diagnostics(agent, batch)
            b = prepare(batch)
            logp_old, gna, gnc, ev = pre_fn(agent.params, b)
            losses = agent.update(batch)
            diag = {"approx_kl": float(kl_fn(agent.params["theta"], logp_old, b)),
                    "grad_norm_actor": float(gna), "grad_norm_critic": float(gnc), "explained_var": float(ev)}
            running.append({**stats, **losses, **diag})

            # 3. Log, evaluate, checkpoint
            if it % args.log_every == 0:
                m = {k: float(np.mean([r[k] for r in running])) for k in METRICS}
                metrics_log.write(it, m)
                print(f"iter {it:6d} | {log_line(m)} | {time.time() - t0:.1f}s", flush=True)
                running = []

            if it % args.eval_every == 0 or it == args.iterations:
                n = args.eval_games
                games = []
                wdl = evaluate(agent, env, eval_seeds, games=games)
                sc = score_summary(games)
                eval_log.write(it, {**dict(zip(["win_rate", "draw_rate", "loss_rate"], (x / n for x in wdl))), **sc})
                for g in games:
                    games_log.write(it, g)
                print(f"   eval vs {cfg.get('opponent', 'random')}  W/D/L {tuple(int(x) for x in wdl)}"
                      f"  score {sc['own_score']:.0f}-{sc['opp_score']:.0f}  margin {sc['margin']:+.0f}", flush=True)
                save(agent, os.path.join(args.out, f"ac_{it:06d}.pkl"), cfg, env)
                save(agent, os.path.join(args.out, "latest.pkl"), cfg, env)
                if not args.no_plot:
                    try:
                        from plot import plot
                        plot([args.out])
                    except Exception as exc:   # a plotting problem shouldn't stop training
                        print(f"   plot failed: {exc}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
