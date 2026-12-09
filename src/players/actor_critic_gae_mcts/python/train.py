"""Trains the GAE actor-critic + MCTS on Tribes against a fixed opponent (config key opponent: random | osla)
(tic-tac-toe's train.py with the mcts-actor-critic-with-greedy variant).

    python train.py --classpath <compiled Tribes classes>:lib/json.jar --out <run dir> [--set lam=0.95 sims=16 ...]

MCTS (mcts.py) picks the agent's actions in the training games; the actor and critic are trained on those games
(GAE advantage, off-policy weight rho = min(1, pi/mu)). As in tic-tac-toe, every evaluation measures both the raw
greedy actor and the search (no root noise, most visited action).

local/train.sh compiles Tribes and calls this for you. Writes to the run directory:
    config.yaml   the config used (+ training settings), so checkpoints can be reloaded
    metrics.csv   METRICS, averaged over every --log_every iterations
    eval.csv      win/draw/loss rates vs the same opponent, every --eval_every iterations: the greedy actor
                  (win_rate, ...) on --eval_games games and the MCTS (mcts_win_rate, ...) on --mcts_eval_games
    ac_*.pkl      checkpoints; latest.pkl is the most recent (load with --init, or play it from Run)
                  A file named STOP in the run directory makes training checkpoint latest.pkl after the current
                  iteration and exit with status 75 (EXIT_STOPPED); continue later with --resume. slurm/train.sbatch
                  uses this to train in time-limited chunks.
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
from mcts import MCTS
from rollout import play_episode, to_batch
from tribes_env import REPO_DIR, TribesEnv

HERE = os.path.dirname(os.path.abspath(__file__))

METRICS = ["actor_loss", "critic_loss", "entropy", "value_mean", "return_mean",
           "td_error_abs", "rho_mean", "win_rate", "draw_rate", "loss_rate", "moves_per_game"]
EVAL_COLUMNS = ["win_rate", "draw_rate", "loss_rate", "mcts_win_rate", "mcts_draw_rate", "mcts_loss_rate"]
OPPONENTS = ("random", "osla")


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
        if key == "opponent":
            v = str(v).lower()
            if v not in OPPONENTS:
                raise SystemExit(f"opponent must be random or osla, got {v!r}")
        if key == "tribes" and isinstance(v, str):
            v = [s.strip() for s in v.split(",")]
        cfg[key] = v
    return cfg


def build_agent(cfg, obs_size, act_size, seed=0):
    hidden = tuple(cfg["hidden"])
    agent = ActorCriticAgent(ActionScorer(hidden=hidden), MLP(1, hidden=hidden), obs_size, act_size,
                             gamma=cfg["gamma"], alpha=cfg["alpha"], alpha_phi=cfg["alpha_phi"],
                             beta=cfg.get("beta", 0.0), lam=cfg.get("lam", 0.95), seed=seed,
                             off_policy=cfg.get("off_policy", True))
    agent.mcts = MCTS(agent, n_simulations=cfg["sims"], c_puct=cfg["c_puct"], gamma=cfg["gamma"],
                      dirichlet_alpha=cfg["dirichlet_alpha"], dirichlet_eps=cfg["dirichlet_eps"],
                      max_outcomes=cfg.get("max_outcomes", 4), normalize_q=cfg.get("normalize_q", True))
    return agent



def save(agent, path, cfg, env, it=None):
    with open(path, "wb") as f:
        pickle.dump({"params": jax.device_get(agent.params), "config": cfg, "obs_size": env.obs_size,
                     "act_size": env.act_size, "board_size": env.board_size, "iter": it}, f)


EXIT_STOPPED = 75   # stopped on request (STOP file) after checkpointing; resumable


def resume_point(out):
    """Iteration latest.pkl was saved at: its "iter" field, else the last eval.csv row (latest.pkl is written right
    after every eval row)."""
    ckpt = os.path.join(out, "latest.pkl")
    if not os.path.isfile(ckpt):
        raise SystemExit(f"--resume: no {ckpt}")
    it = load_checkpoint(ckpt).get("iter")
    if it is None:
        with open(os.path.join(out, "eval.csv"), newline="") as f:
            rows = [r for r in csv.reader(f)][1:]
        it = int(rows[-1][0]) if rows else 0
    return int(it)


def load_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- collect + diagnostics (__init__.py)

def collect(agent, env, rng, cfg):
    """Plays episodes_per_iter MCTS games vs the opponent; returns (batch, pre-update stats)."""
    games = [play_episode(agent, env, rng, temperature=cfg["temperature"], temp_moves=cfg["temp_moves"])
             for _ in range(cfg["episodes_per_iter"])]
    batch = to_batch([t for g, _ in games for t in g])
    return batch, {**game_stats(games), **batch_stats(agent, batch)}


_stats_jit = {}


def batch_stats(agent, batch):
    """Diagnostics on a batch, using the parameters before this iteration's update.

        entropy       mean policy entropy over legal moves (falls as the policy sharpens)
        value_mean    mean critic U(s)
        return_mean   mean reward-to-go, the critic's target (U(s) should track it)
        td_error_abs  mean |r + gamma * U(s') * (1 - done) - U(s)|, the one-step TD error
        rho_mean      mean min(1, pi(a|s) / mu(a)); rises toward 1 as the actor agrees with MCTS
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
            p_a = jnp.take_along_axis(p, b["action"][:, None], 1)[:, 0]
            rho = jnp.minimum(1.0, p_a / jnp.maximum(b["behavior_prob"], 1e-8))
            n = jnp.sum(b["mask"])
            mean = lambda x: jnp.sum(b["mask"] * x) / n
            return mean(entropy), mean(v), mean(jnp.abs(td)), mean(rho)
        _stats_jit[agent] = jax.jit(stats)

    b = pad_batch({k: np.asarray(v) for k, v in batch.items()})
    entropy, v, td, rho = _stats_jit[agent](agent.params, b)
    return {"entropy": float(entropy), "value_mean": float(v),
            "return_mean": float(np.mean(batch["rtg"])), "td_error_abs": float(td), "rho_mean": float(rho)}


def game_stats(games):
    """Outcome rates and length (agent decisions) of the training games (MCTS, with noise and temperature)."""
    results = np.array([r for _, r in games])          # final reward = +1 / 0 / -1
    return {"win_rate": float(np.mean(results > 0)), "draw_rate": float(np.mean(results == 0)),
            "loss_rate": float(np.mean(results < 0)),
            "moves_per_game": float(np.mean([len(g) for g, _ in games]))}


def log_line(m):
    return (f"actor {m['actor_loss']:+.4f} critic {m['critic_loss']:.4f} "
            f"entropy {m['entropy']:.3f} |td| {m['td_error_abs']:.3f} rho {m['rho_mean']:.2f} | "
            f"train W/D/L {m['win_rate']:.2f}/{m['draw_rate']:.2f}/{m['loss_rate']:.2f} | "
            f"moves {m['moves_per_game']:.0f}")


def evaluate(agent, env, n, seed, search=False):
    """n games vs the env's opponent (the training one), seats alternating; the same games at every evaluation.
    search=False: the greedy actor. search=True: the MCTS without root noise, playing the most visited action."""
    rng = np.random.default_rng(10_000 + seed)
    w = d = l = 0
    for i in range(n):
        _, r = play_episode(agent, env, rng, greedy=True, seat=i % 2, record=False,
                            search=search, temp_moves=0, noise=False)
        w, d, l = w + (r > 0), d + (r == 0), l + (r < 0)
    return w, d, l


# ---------------------------------------------------------------- main loop

class CsvLog:
    """Writes one row per call to a CSV file, starting a fresh file each run.

    With keep_upto=N (resuming), rows of an existing file with iter <= N are kept and the rest dropped, then appended to.
    """

    def __init__(self, path, columns, keep_upto=None):
        self.columns = ["iter"] + list(columns)
        kept = []
        if keep_upto is not None and os.path.isfile(path):
            with open(path, newline="") as f:
                kept = [r for r in csv.reader(f)][1:]
            kept = [r for r in kept if r and int(r[0]) <= keep_upto]
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.columns)
        self.w.writerows(kept)
        self.f.flush()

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
    ap.add_argument("--eval_games", type=int, default=50, help="games for the greedy-actor evaluation")
    ap.add_argument("--mcts_eval_games", type=int, default=20,
                    help="games for the MCTS evaluation (slower: a search per decision); 0 = skip it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights (fresh Adam state)")
    ap.add_argument("--resume", action="store_true",
                    help="continue this run dir from its latest.pkl (fresh Adam state): iterations continue from the "
                         "last checkpoint up to --iterations, metrics.csv / eval.csv rows past it are dropped and "
                         "appended to")
    ap.add_argument("--java_heap", default="2g")
    ap.add_argument("--repo", default=REPO_DIR, help="Tribes repo root (the game reads terrainProbs.json there)")
    ap.add_argument("--no_plot", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    os.makedirs(args.out, exist_ok=True)
    start = 0
    if args.resume:
        if args.init:
            raise SystemExit("--resume and --init are exclusive")
        args.init = os.path.join(args.out, "latest.pkl")
        start = resume_point(args.out)
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        settings = {k: v for k, v in vars(args).items() if k not in ("set", "out", "no_plot", "classpath", "repo")}
        yaml.safe_dump({"agent": "actor_critic_gae_mcts", "config": cfg, "train": settings}, f, sort_keys=False)

    env = TribesEnv(args.classpath, cfg, heap=args.java_heap, repo_dir=args.repo)
    agent = build_agent(cfg, env.obs_size, env.act_size, seed=args.seed)
    if args.init:
        agent.params = load_checkpoint(args.init)["params"]
        agent.a_state = agent.actor_opt.init(agent.params["theta"])
        agent.c_state = agent.critic_opt.init(agent.params["phi"])
    # resumed segments get their own game stream instead of replaying the first segment's
    rng = np.random.default_rng(args.seed if start == 0 else [args.seed, start])
    if start:
        print(f"resuming from {args.init} at iteration {start} (fresh Adam state), up to {args.iterations}", flush=True)
    print(f"agent actor_critic_gae_mcts | config {cfg} | obs {env.obs_size} act {env.act_size} | out {args.out}",
          flush=True)

    keep = start if args.resume else None
    metrics_log = CsvLog(os.path.join(args.out, "metrics.csv"), METRICS, keep_upto=keep)
    eval_log = CsvLog(os.path.join(args.out, "eval.csv"), EVAL_COLUMNS, keep_upto=keep)
    running, t0 = [], time.time()
    try:
        for it in range(start + 1, args.iterations + 1):
            # 1. Collect experience
            batch, stats = collect(agent, env, rng, cfg)

            # 2. Update the agent
            running.append({**stats, **agent.update(batch)})

            # 3. Log, evaluate, checkpoint
            if it % args.log_every == 0:
                m = {k: float(np.mean([r[k] for r in running])) for k in METRICS}
                metrics_log.write(it, m)
                print(f"iter {it:6d} | {log_line(m)} | {time.time() - t0:.1f}s", flush=True)
                running = []

            if it % args.eval_every == 0 or it == args.iterations:
                opp, row = cfg.get("opponent", "random"), {}
                for search, n, prefix in ((False, args.eval_games, ""), (True, args.mcts_eval_games, "mcts_")):
                    wdl = evaluate(agent, env, n, args.seed, search=search) if n > 0 else None
                    for col, x in zip(["win_rate", "draw_rate", "loss_rate"], wdl or (np.nan,) * 3):
                        row[prefix + col] = x / n if wdl else x
                    if wdl:
                        print(f"   eval vs {opp} ({'mcts' if search else 'greedy actor'})  "
                              f"W/D/L {tuple(int(x) for x in wdl)}", flush=True)
                eval_log.write(it, row)
                save(agent, os.path.join(args.out, f"ac_{it:06d}.pkl"), cfg, env, it)
                save(agent, os.path.join(args.out, "latest.pkl"), cfg, env, it)
                if not args.no_plot:
                    try:
                        from plot import plot
                        plot([args.out])
                    except Exception as exc:   # a plotting problem shouldn't stop training
                        print(f"   plot failed: {exc}", flush=True)
                saved = it
            else:
                saved = None

            stop_file = os.path.join(args.out, "STOP")
            if os.path.exists(stop_file) and it < args.iterations:
                if saved != it:
                    save(agent, os.path.join(args.out, "latest.pkl"), cfg, env, it)
                os.remove(stop_file)
                print(f"stop requested: checkpointed latest.pkl at iteration {it}, exiting "
                      f"(continue with --resume)", flush=True)
                raise SystemExit(EXIT_STOPPED)
    finally:
        env.close()


if __name__ == "__main__":
    main()
