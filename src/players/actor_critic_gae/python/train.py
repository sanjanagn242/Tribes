"""Trains the GAE actor-critic on Tribes against a fixed opponent (config key opponent: random | osla | mixed) (tic-tac-toe's train.py, one variant).

    python train.py --classpath <compiled Tribes classes>:lib/json.jar --out <run dir> [--set lam=0.95 ...]

local/train.sh compiles Tribes and calls this for you. Writes to the run directory:
    config.yaml       the config used (+ training settings), so checkpoints can be reloaded
    run_info.json     bookkeeping: host, Slurm ids, git commit, start/end time, status (running / completed / crashed /
                      diverged / killed), iterations done, final eval, crash or divergence details
    attempts.jsonl    the run_info.json of every earlier attempt of this run directory (a restarted run appends here)
    crash.json        only after a crash: traceback, Java stderr tail, iteration, phase, the game being played (seed,
                      seat, actions so far), the training rng state; crash_params.pkl = the parameters at the crash
                      (analysis/replay_crash.py replays it)
    java.err          the Java game process's stderr (replaced levels, stack traces)
    metrics.csv       METRICS (see METRIC_DOC), averaged over every --log_every iterations (1 = every iteration)
    eval.csv          greedy (and with --eval_sampled_games, sampled) policy vs the training opponent on a fixed game
                      list, at iteration 0 (untrained) and every --eval_every iterations
    eval_games.csv    one row per eval game: mode, seed, seat, result, final scores, learner steps, rounds, early end
    eval_actions.csv  per eval and mode: action-type frequencies, game length, rounds, steps per round
    replays/iter_<it>.jsonl   the first --replays eval games at iteration 0 and the final one: seed, seat, result,
                      scores and the agent's action sequence (indices and Types.ACTION names)
    ac_*.pkl          checkpoints (ac_000000.pkl = the untrained network); latest.pkl is the most recent
    metrics.png       plot of the above, redrawn at every eval (skip with --no_plot)
Exit status: 0 completed, 1 crashed, 3 diverged (NaN/Inf), 143 killed (SIGTERM, e.g. the Slurm time limit).
"""
import argparse
import csv
import datetime
import json
import os
import pickle
import platform
import signal
import socket
import subprocess
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from agent import ActorCriticAgent, pad_batch
from networks import ActionScorer, MLP
from rollout import ACTION_TYPES, END_TURN, N_TYPES, play_episode, to_batch
from tribes_env import REPO_DIR, TribesEnv

HERE = os.path.dirname(os.path.abspath(__file__))
EXIT_CRASHED, EXIT_DIVERGED, EXIT_KILLED = 1, 3, 143
ACT_COLS = [f"act_{t}" for t in ACTION_TYPES]

# metrics.csv columns: name -> (how rows are combined over --log_every iterations, meaning). Training-batch columns
# come from the sampled-policy games of the iteration, with the parameters before its update.
METRIC_DOC = {
    # batch
    "games": ("mean", "games played this iteration"),
    "learner_steps": ("mean", "agent decisions (transitions) this iteration"),
    "steps_mean": ("mean", "agent decisions per game"),
    "steps_min": ("min", "fewest agent decisions in one game"),
    "steps_max": ("max", "most agent decisions in one game"),
    "moves_per_game": ("mean", "= steps_mean (old name)"),
    "win_rate": ("mean", "training games won (sampled policy)"),
    "draw_rate": ("mean", "training games drawn"),
    "loss_rate": ("mean", "training games lost"),
    "own_score": ("mean", "agent's final score (Game.getScores)"),
    "opp_score": ("mean", "opponent's final score"),
    "margin": ("mean", "mean per-game own - opp final score"),
    "rounds_mean": ("mean", "final tick (rounds played) per game"),
    "early_end_frac": ("mean", "games ended before the turn limit (elimination / capitals win)"),
    "steps_per_round": ("mean", "mean over games of agent decisions / rounds"),
    "return_mean": ("mean", "mean discounted reward-to-go over the batch's states (critic target)"),
    "ep_return_mean": ("mean", "mean undiscounted return per game (= final reward)"),
    "reward_mean": ("mean", "mean reward per transition"),
    "reward_sd": ("mean", "SD of the reward per transition"),
    # losses and critic
    "actor_loss": ("mean", "actor loss as optimised = pg_loss - entropy_bonus"),
    "pg_loss": ("mean", "policy-gradient part: -mean(gamma^k * A * log pi(a|s))"),
    "entropy_bonus": ("mean", "beta * entropy (subtracted in actor_loss)"),
    "critic_loss": ("mean", "0.5 * MSE(U(s), reward-to-go)"),
    "total_loss": ("mean", "actor_loss + critic_loss"),
    "explained_var": ("mean", "1 - Var(rtg - U(s)) / Var(rtg), before the update"),
    "value_mean": ("mean", "mean U(s)"),
    "value_sd": ("mean", "SD of U(s)"),
    "td_error_abs": ("mean", "mean |r + gamma U(s') (1 - done) - U(s)|"),
    "adv_mean": ("mean", "mean GAE advantage (no normalisation is applied)"),
    "adv_sd": ("mean", "SD of the GAE advantage"),
    # policy
    "entropy": ("mean", "mean policy entropy over legal actions (nats)"),
    "entropy_norm": ("mean", "mean of entropy / log(#legal) over states with >1 legal action (1 = uniform)"),
    "approx_kl": ("mean", "mean KL(pi_before || pi_after) of this update over the batch's states"),
    "p_max_mean": ("mean", "mean of max_a pi(a|s): collapse detector"),
    "p_chosen_mean": ("mean", "mean probability of the sampled action"),
    "end_turn_mass": ("mean", "mean probability on END_TURN"),
    "n_legal_mean": ("mean", "mean number of legal actions"),
    **{c: ("mean", f"fraction of this batch's actions of type {c[4:]}") for c in ACT_COLS},
    # optimisation
    "grad_norm_actor": ("mean", "global L2 norm of the actor gradient, before any clipping"),
    "grad_norm_critic": ("mean", "global L2 norm of the critic gradient"),
    "grad_clipped": ("mean", "1 if a gradient was clipped (agent.py applies no clipping: always 0)"),
    "param_norm_actor": ("mean", "L2 norm of the actor parameters after the update"),
    "param_norm_critic": ("mean", "L2 norm of the critic parameters after the update"),
    "update_norm_actor": ("mean", "L2 norm of this update's change of the actor parameters"),
    "update_norm_critic": ("mean", "L2 norm of this update's change of the critic parameters"),
    "nonfinite": ("max", "1 if any value of this iteration was NaN/Inf (the run stops as diverged)"),
    # cost
    "time_rollout": ("mean", "seconds collecting the batch"),
    "time_update": ("mean", "seconds in agent.update"),
    "time_diag": ("mean", "seconds computing these diagnostics"),
    "time_iter": ("mean", "seconds for the whole iteration, eval excluded"),
    "time_total": ("last", "seconds since training started, evals included"),
    "cum_games": ("last", "training games so far"),
    "cum_steps": ("last", "training agent decisions so far"),
}
METRICS = list(METRIC_DOC)
EVAL_COLS = ["win_rate", "draw_rate", "loss_rate", "own_score", "opp_score", "margin", "norm_margin",
             "steps_mean", "rounds_mean", "early_end_frac", "steps_per_round"]
GAME_COLS = ["mode", "game", "game_seed", "seat", "agent_id", "result", "own_score", "opp_score", "margin",
             "learner_steps", "rounds", "early_end"]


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
            if v not in ("random", "osla", "mixed"):
                raise SystemExit(f"opponent must be random, osla or mixed, got {v!r}")
        if key == "tribes" and isinstance(v, str):
            v = [s.strip() for s in v.split(",")]
        cfg[key] = v
    return cfg


def build_agent(cfg, obs_size, act_size, seed=0):
    hidden = tuple(cfg["hidden"])
    return ActorCriticAgent(ActionScorer(hidden=hidden), MLP(1, hidden=hidden), obs_size, act_size,
                            gamma=cfg["gamma"], alpha=cfg["alpha"], alpha_phi=cfg["alpha_phi"],
                            beta=cfg.get("beta", 0.0), lam=cfg.get("lam", 0.95), seed=seed)


def save(agent, path, cfg, env, params=None):
    with open(path, "wb") as f:
        pickle.dump({"params": jax.device_get(params if params is not None else agent.params), "config": cfg,
                     "obs_size": env.obs_size, "act_size": env.act_size, "board_size": env.board_size}, f)


def load_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- crash context and bookkeeping

# What the run is doing right now, for the crash report: phase (setup / rollout / update / eval), iteration and the
# trace of the game being played (play_episode fills it as the game goes).
CTX = {"phase": "setup", "iteration": 0, "trace": None, "mode": None}


class Killed(Exception):
    """SIGTERM: Slurm's time limit, scancel or preemption."""


class Diverged(Exception):
    pass


def _on_sigterm(signum, frame):
    raise Killed(f"signal {signum} (SIGTERM: Slurm time limit, scancel or preemption)")


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def git_info(repo):
    def git(*a):
        try:
            return subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


class RunInfo:
    """run_info.json, rewritten atomically on every change. An earlier attempt's file is appended to attempts.jsonl."""

    def __init__(self, out, args, cfg):
        self.path = os.path.join(out, "run_info.json")
        if os.path.isfile(self.path):
            try:
                prev = json.load(open(self.path))
                with open(os.path.join(out, "attempts.jsonl"), "a") as f:
                    f.write(json.dumps(prev) + "\n")
            except (OSError, ValueError):
                pass
        env = os.environ
        self.d = {
            "run": os.path.basename(os.path.abspath(out)), "run_dir": os.path.abspath(out),
            "status": "running", "exit_code": None, "reason": None,
            "host": socket.gethostname(), "cpu": platform.processor() or platform.machine(),
            "slurm": {k.lower(): env.get(f"SLURM_{k}") for k in
                      ("JOB_ID", "ARRAY_JOB_ID", "ARRAY_TASK_ID", "JOB_NODELIST", "CPUS_PER_TASK", "JOB_PARTITION")},
            "pid": os.getpid(), "start_time": now(), "end_time": None, "duration_s": None,
            "git": git_info(args.repo), "python": platform.python_version(), "jax": jax.__version__,
            "argv": sys.argv, "seed": args.seed, "iterations_planned": args.iterations,
            "iterations_done": 0, "cum_games": 0, "cum_steps": 0,
            "config": cfg, "last_eval": None, "crash": None, "divergence": None,
        }
        self.t0 = time.time()
        self.save()

    def update(self, **kw):
        self.d.update(kw)
        self.save()

    def finish(self, status, exit_code, reason=None):
        self.update(status=status, exit_code=exit_code, reason=reason, end_time=now(),
                    duration_s=round(time.time() - self.t0, 1))

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.d, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        os.replace(tmp, self.path)


# ---------------------------------------------------------------- collect + diagnostics

def collect(agent, env, rng, cfg):
    """Plays episodes_per_iter games vs the opponent; returns (batch, game-level stats).
    Each game's seed is drawn here exactly as play_episode would draw it, so the rng stream (and the run) is the
    same as before; drawing it first lets a crash report name the game."""
    games = []
    for _ in range(cfg["episodes_per_iter"]):
        trace = {}
        CTX["trace"] = trace
        game_seed = int(rng.integers(2 ** 62))
        transitions, r = play_episode(agent, env, rng, game_seed=game_seed, trace=trace)
        games.append((transitions, r, trace, env.result()))
    CTX["trace"] = None
    batch = to_batch([t for g in games for t in g[0]])
    return batch, game_stats(games, batch)


def game_stats(games, batch):
    """Outcomes, scores, lengths, rewards and action types of the iteration's training games (sampled policy)."""
    results = np.array([r for _, r, _, _ in games], float)
    lens = np.array([len(t) for t, _, _, _ in games], float)
    res = [x for _, _, _, x in games]
    rounds = np.array([x["rounds"] for x in res], float)
    types = np.bincount([t for _, _, tr, _ in games for t in tr["types"]], minlength=N_TYPES)
    rew = batch["reward"]
    return {"games": len(games), "learner_steps": float(lens.sum()), "steps_mean": float(lens.mean()),
            "steps_min": float(lens.min()), "steps_max": float(lens.max()), "moves_per_game": float(lens.mean()),
            "win_rate": float(np.mean(results > 0)), "draw_rate": float(np.mean(results == 0)),
            "loss_rate": float(np.mean(results < 0)),
            "own_score": float(np.mean([x["own"] for x in res])), "opp_score": float(np.mean([x["opp"] for x in res])),
            "margin": float(np.mean([x["margin"] for x in res])),
            "rounds_mean": float(rounds.mean()), "early_end_frac": float(np.mean([x["early_end"] for x in res])),
            "steps_per_round": float(np.mean(lens / np.maximum(rounds, 1))),
            "return_mean": float(np.mean(batch["rtg"])), "ep_return_mean": float(results.mean()),
            "reward_mean": float(np.mean(rew)), "reward_sd": float(np.std(rew)),
            **{c: float(types[i] / max(types.sum(), 1)) for i, c in enumerate(ACT_COLS)}}


def prepare(batch):
    """The padded float32/int32 batch agent.update() builds internally."""
    b = {k: jnp.asarray(v) for k, v in pad_batch({k: np.asarray(v) for k, v in batch.items()}).items()}
    for key in ("obs", "acts", "next_obs", "reward", "done", "rtg", "k", "legal_mask", "mask"):
        b[key] = b[key].astype(jnp.float32)
    b["action"] = b["action"].astype(jnp.int32)
    return b


def _norm(tree):
    return jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(tree)))


_diag_jit = {}


def update_diagnostics(agent):
    """Diagnostics of one update, computed outside agent.update (which is left untouched, so runs reproduce
    bit for bit whether or not these are logged). Call as  pre = pre_fn(params, b); agent.update(...);
    post = post_fn(old_params, agent.params, pre["logp"], b). See METRIC_DOC for the meaning of each value."""
    if agent not in _diag_jit:
        def logp_all(theta, b):
            logits = agent.actor.apply(theta, b["obs"], b["acts"])
            return jax.nn.log_softmax(jnp.where(b["legal_mask"] > 0, logits, -1e9))

        def pre(params, b):
            from agent import gae
            theta, phi = params["theta"], params["phi"]
            m, n = b["mask"], jnp.sum(b["mask"])
            mean = lambda x: jnp.sum(m * x) / n
            sd = lambda x: jnp.sqrt(jnp.maximum(mean((x - mean(x)) ** 2), 0.0))
            legal = b["legal_mask"] > 0

            logp = logp_all(theta, b)
            p = jnp.where(legal, jnp.exp(logp), 0.0)
            ent = -jnp.sum(jnp.where(legal, p * logp, 0.0), axis=-1)
            nlegal = jnp.sum(b["legal_mask"], -1)
            multi = m * (nlegal > 1)
            ent_norm = jnp.sum(multi * ent / jnp.log(jnp.maximum(nlegal, 2.0))) / jnp.maximum(jnp.sum(multi), 1.0)
            logp_a = jnp.take_along_axis(logp, b["action"][:, None], 1)[:, 0]
            end_slot = legal & (b["acts"][..., END_TURN] > 0.5)

            v = agent.critic.apply(phi, b["obs"]).squeeze(-1)
            v_next = agent.critic.apply(phi, b["next_obs"]).squeeze(-1)
            delta = b["reward"] + agent.gamma * (1.0 - b["done"]) * v_next - v
            adv = gae(delta, b["done"], agent.gamma, agent.lam)
            pg = mean(agent.gamma ** b["k"] * adv * logp_a)
            var = lambda x: mean((x - mean(x)) ** 2)

            ga = jax.grad(agent.actor_loss)(theta, phi, b)
            gc = jax.grad(agent.critic_loss)(phi, b)
            return {"logp": logp, "grad_norm_actor": _norm(ga), "grad_norm_critic": _norm(gc),
                    "explained_var": 1.0 - var(b["rtg"] - v) / jnp.maximum(var(b["rtg"]), 1e-12),
                    "entropy": mean(ent), "entropy_norm": ent_norm,
                    "pg_loss": -pg, "entropy_bonus": agent.beta * mean(ent),
                    "value_mean": mean(v), "value_sd": sd(v), "td_error_abs": mean(jnp.abs(delta)),
                    "adv_mean": mean(adv), "adv_sd": sd(adv),
                    "p_max_mean": mean(jnp.max(p, -1)), "p_chosen_mean": mean(jnp.exp(logp_a)),
                    "end_turn_mass": mean(jnp.sum(jnp.where(end_slot, p, 0.0), -1)), "n_legal_mean": mean(nlegal)}

        def post(old, new, logp_old, b):
            logp_new = logp_all(new["theta"], b)
            legal = b["legal_mask"] > 0
            per_state = jnp.sum(jnp.where(legal, jnp.exp(logp_old) * (logp_old - logp_new), 0.0), axis=-1)
            diff = lambda a, c: _norm(jax.tree_util.tree_map(lambda x, y: x - y, a, c))
            return {"approx_kl": jnp.sum(b["mask"] * per_state) / jnp.sum(b["mask"]),
                    "param_norm_actor": _norm(new["theta"]), "param_norm_critic": _norm(new["phi"]),
                    "update_norm_actor": diff(new["theta"], old["theta"]),
                    "update_norm_critic": diff(new["phi"], old["phi"])}

        _diag_jit[agent] = (jax.jit(pre), jax.jit(post))
    return _diag_jit[agent]


def combine(rows):
    """One metrics.csv row from the iterations since the last one (METRIC_DOC says how each column combines)."""
    out = {}
    for k, (how, _) in METRIC_DOC.items():
        xs = [r[k] for r in rows]
        out[k] = {"mean": np.mean, "min": np.min, "max": np.max, "last": lambda x: x[-1]}[how](xs)
        out[k] = float(out[k])
    return out


def log_line(m):
    return (f"actor {m['actor_loss']:+.4f} critic {m['critic_loss']:.4f} "
            f"entropy {m['entropy']:.3f} ({m['entropy_norm']:.2f}) pmax {m['p_max_mean']:.2f} | "
            f"train W/D/L {m['win_rate']:.2f}/{m['draw_rate']:.2f}/{m['loss_rate']:.2f} margin {m['margin']:+.0f} | "
            f"moves {m['steps_mean']:.0f} | kl {m['approx_kl']:.2e} |g| {m['grad_norm_actor']:.2f} "
            f"EV {m['explained_var']:+.2f} | {m['time_iter']:.1f}s/it")


# ---------------------------------------------------------------- evaluation

def eval_game_seeds(n, eval_seed):
    """The eval's fixed game list: game i is always the same game (level, engine, opponent) for a given eval_seed,
    whatever the training seed or n (a longer list extends a shorter one)."""
    return [int(s) for s in np.random.default_rng(eval_seed).integers(2 ** 62, size=n)]


def evaluate(agent, env, game_seeds, greedy=True, rng=None):
    """The policy (greedy, or sampled with `rng`) vs the env's opponent (the training one) on the fixed game list,
    seats alternating (game i: seat i % 2). The same games at every evaluation and in every run with the same
    eval_seed, so changes in the win rate come from the policy, not from which games were drawn.
    Returns one dict per game (GAME_COLS plus the action trace)."""
    mode = "greedy" if greedy else "sampled"
    CTX["mode"] = mode
    games = []
    for i, game_seed in enumerate(game_seeds):
        trace = {}
        CTX["trace"] = trace
        _, r = play_episode(agent, env, rng, greedy=greedy, seat=i % 2, record=False, game_seed=game_seed, trace=trace)
        res = env.result()
        games.append({"mode": mode, "game": i, "game_seed": game_seed, "seat": i % 2, "agent_id": res["agent_id"],
                      "result": r, "own_score": res["own"], "opp_score": res["opp"], "margin": res["margin"],
                      "learner_steps": len(trace["actions"]), "rounds": res["rounds"], "early_end": res["early_end"],
                      "actions": trace["actions"], "types": trace["types"]})
    CTX["trace"] = None
    return games


def eval_summary(games):
    """eval.csv values of one mode: outcome rates, mean final scores, mean margin, mean normalised margin
    (mean of per-game (own - opp) / (own + opp)), game length, rounds, early ends, steps per round."""
    res = np.array([g["result"] for g in games], float)
    own = np.array([g["own_score"] for g in games], float)
    opp = np.array([g["opp_score"] for g in games], float)
    steps = np.array([g["learner_steps"] for g in games], float)
    rounds = np.array([g["rounds"] for g in games], float)
    return {"win_rate": np.mean(res > 0), "draw_rate": np.mean(res == 0), "loss_rate": np.mean(res < 0),
            "own_score": own.mean(), "opp_score": opp.mean(), "margin": (own - opp).mean(),
            "norm_margin": np.mean((own - opp) / np.maximum(own + opp, 1.0)),
            "steps_mean": steps.mean(), "rounds_mean": rounds.mean(),
            "early_end_frac": np.mean([g["early_end"] for g in games]),
            "steps_per_round": np.mean(steps / np.maximum(rounds, 1))}


def action_summary(games):
    """eval_actions.csv row of one mode."""
    types = np.bincount([t for g in games for t in g["types"]], minlength=N_TYPES)
    steps = np.array([g["learner_steps"] for g in games], float)
    return {"games": len(games), "steps_mean": steps.mean(), "steps_min": steps.min(), "steps_max": steps.max(),
            "rounds_mean": np.mean([g["rounds"] for g in games]),
            "steps_per_round": np.mean(steps / np.maximum([g["rounds"] for g in games], 1)),
            **{c: types[i] / max(types.sum(), 1) for i, c in enumerate(ACT_COLS)}}


def write_replays(path, it, games, n):
    """The first n games of each mode, with the agent's full action sequence."""
    with open(path, "w") as f:
        for mode in ("greedy", "sampled"):
            for g in [g for g in games if g["mode"] == mode][:n]:
                f.write(json.dumps({"iter": it, **{k: g[k] for k in GAME_COLS},
                                    "actions": g["actions"], "types": [ACTION_TYPES[t] for t in g["types"]]}) + "\n")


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
    ap.add_argument("--log_every", type=int, default=10, help="iterations per metrics.csv row (1 = every iteration)")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_games", type=int, default=50)
    ap.add_argument("--eval_sampled_games", type=int, default=0,
                    help="also play the first N eval games with the sampled policy (argmax-vs-sampled gap); 0 = off")
    ap.add_argument("--replays", type=int, default=5,
                    help="eval games per mode whose action sequence is saved at iteration 0 and the final one")
    ap.add_argument("--no_eval_at_start", action="store_true", help="skip the iteration-0 (untrained) eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_seed", type=int, default=10_000,
                    help="seed of the fixed eval game list, independent of --seed (10000 = the old list of seed-0 runs)")
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights (fresh Adam state)")
    ap.add_argument("--java_heap", default="2g")
    ap.add_argument("--repo", default=REPO_DIR, help="Tribes repo root (the game reads terrainProbs.json there)")
    ap.add_argument("--no_plot", action="store_true")
    return ap.parse_args()


def finite(row):
    return [k for k, v in row.items() if isinstance(v, float) and not np.isfinite(v)]


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "replays"), exist_ok=True)
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        settings = {k: v for k, v in vars(args).items() if k not in ("set", "out", "no_plot", "classpath", "repo")}
        yaml.safe_dump({"agent": "actor_critic_gae", "config": cfg, "train": settings}, f, sort_keys=False)
    info = RunInfo(args.out, args, cfg)
    signal.signal(signal.SIGTERM, _on_sigterm)
    print(f"run_info: {info.path} (host {info.d['host']}, started {info.d['start_time']})", flush=True)

    env = agent = rng = None
    try:
        env = TribesEnv(args.classpath, cfg, heap=args.java_heap, repo_dir=args.repo,
                        stderr_path=os.path.join(args.out, "java.err"))
        agent = build_agent(cfg, env.obs_size, env.act_size, seed=args.seed)
        if args.init:
            agent.params = load_checkpoint(args.init)["params"]
            agent.a_state = agent.actor_opt.init(agent.params["theta"])
            agent.c_state = agent.critic_opt.init(agent.params["phi"])
        rng = np.random.default_rng(args.seed)
        eval_seeds = eval_game_seeds(args.eval_games, args.eval_seed)
        print(f"agent actor_critic_gae | config {cfg} | obs {env.obs_size} act {env.act_size} | out {args.out}",
              flush=True)
        train_loop(args, cfg, env, agent, rng, eval_seeds, info)
        info.finish("completed", 0)
        return 0
    except Diverged as e:
        info.finish("diverged", EXIT_DIVERGED, str(e))
        print(f"DIVERGED: {e}", flush=True)
        return EXIT_DIVERGED
    except (Killed, KeyboardInterrupt) as e:
        info.finish("killed", EXIT_KILLED, str(e) or type(e).__name__)
        print(f"KILLED at iteration {CTX['iteration']}: {e}", flush=True)
        return EXIT_KILLED
    except Exception as e:
        crash = crash_report(args, e, env, agent, rng)
        info.update(crash={k: crash[k] for k in ("iteration", "phase", "mode", "error", "message", "game_seed",
                                                  "seat", "n_actions", "java_error")})
        info.finish("crashed", EXIT_CRASHED, f"{crash['error']}: {crash['message']}"[:500])
        print(f"CRASHED at iteration {CTX['iteration']} ({CTX['phase']}): {crash['error']}: {crash['message']}\n"
              f"{crash['traceback']}\nsee {os.path.join(args.out, 'crash.json')}", flush=True)
        return EXIT_CRASHED
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def crash_report(args, exc, env, agent, rng):
    """crash.json (and crash_params.pkl): everything needed to replay the crash and test whether it depends on the
    policy (analysis/replay_crash.py)."""
    tr = CTX["trace"] or {}
    java = env.java_stderr_tail() if env is not None else ""
    java_err = next((l.strip() for l in java.splitlines() if "Exception" in l or "Error" in l), None)
    crash = {"time": now(), "iteration": CTX["iteration"], "phase": CTX["phase"], "mode": CTX["mode"],
             "error": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
             "java_error": java_err, "java_stderr_tail": java,
             "game_seed": tr.get("game_seed"), "seat": tr.get("seat"), "n_actions": len(tr.get("actions", [])),
             "actions": tr.get("actions"), "types": [ACTION_TYPES[t] for t in tr.get("types", [])],
             "n_legal": tr.get("n_legal"),
             "rng_state": rng.bit_generator.state if rng is not None else None,
             "params": None}
    if agent is not None and env is not None:
        try:
            save(agent, os.path.join(args.out, "crash_params.pkl"), load_config(args.config, args.set), env)
            crash["params"] = "crash_params.pkl"
        except Exception as e2:
            crash["params"] = f"could not save: {e2}"
    with open(os.path.join(args.out, "crash.json"), "w") as f:
        json.dump(crash, f, indent=1, default=str)
    return crash


def train_loop(args, cfg, env, agent, rng, eval_seeds, info):
    metrics_log = CsvLog(os.path.join(args.out, "metrics.csv"), METRICS)
    eval_cols = EVAL_COLS + ([f"s_{c}" for c in EVAL_COLS] if args.eval_sampled_games > 0 else []) + ["time_eval"]
    eval_log = CsvLog(os.path.join(args.out, "eval.csv"), eval_cols)
    games_log = CsvLog(os.path.join(args.out, "eval_games.csv"), GAME_COLS)
    actions_log = CsvLog(os.path.join(args.out, "eval_actions.csv"),
                         ["mode", "games", "steps_mean", "steps_min", "steps_max", "rounds_mean", "steps_per_round"]
                         + ACT_COLS)
    pre_fn, post_fn = update_diagnostics(agent)
    running, t0 = [], time.time()
    cum_games = cum_steps = 0

    def run_eval(it):
        CTX["phase"], CTX["iteration"] = "eval", it
        te = time.time()
        games = evaluate(agent, env, eval_seeds, greedy=True)
        row = eval_summary(games)
        if args.eval_sampled_games > 0:
            srng = np.random.default_rng([args.eval_seed, it, 1])     # fixed per iteration, not the training rng
            sgames = evaluate(agent, env, eval_seeds[:args.eval_sampled_games], greedy=False, rng=srng)
            row.update({f"s_{k}": v for k, v in eval_summary(sgames).items()})
            games += sgames
        row["time_eval"] = time.time() - te
        eval_log.write(it, {k: float(v) for k, v in row.items()})
        for g in games:
            games_log.write(it, g)
        for mode in ("greedy", "sampled"):
            gm = [g for g in games if g["mode"] == mode]
            if gm:
                actions_log.write(it, {"mode": mode, **action_summary(gm)})
        if it == 0 or it == args.iterations:
            write_replays(os.path.join(args.out, "replays", f"iter_{it:06d}.jsonl"), it, games, args.replays)
        info.update(last_eval={"iter": it, "win_rate": float(row["win_rate"]), "margin": float(row["margin"]),
                               **({"s_win_rate": float(row["s_win_rate"])} if "s_win_rate" in row else {})})
        n = len(eval_seeds)
        print(f"   eval {it} vs {cfg.get('opponent', 'random')}  W/D/L {row['win_rate'] * n:.0f}/{row['draw_rate'] * n:.0f}"
              f"/{row['loss_rate'] * n:.0f}  score {row['own_score']:.0f}-{row['opp_score']:.0f}  margin {row['margin']:+.0f}"
              + (f"  | sampled win {row['s_win_rate']:.2f}" if "s_win_rate" in row else "")
              + f"  ({row['time_eval']:.0f}s)", flush=True)
        save(agent, os.path.join(args.out, f"ac_{it:06d}.pkl"), cfg, env)
        if it > 0:
            save(agent, os.path.join(args.out, "latest.pkl"), cfg, env)
            if not args.no_plot:
                try:
                    from plot import plot
                    plot([args.out])
                except Exception as exc:   # a plotting problem shouldn't stop training
                    print(f"   plot failed: {exc}", flush=True)

    if not args.no_eval_at_start:
        run_eval(0)

    for it in range(1, args.iterations + 1):
        CTX["iteration"], CTX["mode"] = it, "train"
        # 1. Collect experience
        CTX["phase"] = "rollout"
        ti = time.time()
        batch, stats = collect(agent, env, rng, cfg)
        t_roll = time.time() - ti

        # 2. Update the agent (diagnostics around it don't change the update)
        CTX["phase"] = "update"
        td = time.time()
        b = prepare(batch)
        pre = pre_fn(agent.params, b)
        old = dict(agent.params)
        t_diag = time.time() - td
        tu = time.time()
        losses = agent.update(batch)
        t_upd = time.time() - tu
        td = time.time()
        post = post_fn(old, agent.params, pre.pop("logp"), b)
        diag = {k: float(v) for k, v in {**pre, **post}.items()}
        t_diag += time.time() - td

        cum_games += stats["games"]
        cum_steps += int(stats["learner_steps"])
        row = {**stats, **losses, **diag, "total_loss": losses["actor_loss"] + losses["critic_loss"],
               "grad_clipped": 0.0, "time_rollout": t_roll, "time_update": t_upd, "time_diag": t_diag,
               "time_iter": time.time() - ti, "time_total": time.time() - t0,
               "cum_games": float(cum_games), "cum_steps": float(cum_steps)}
        row = {k: float(v) for k, v in row.items()}
        bad = finite(row)
        row["nonfinite"] = float(bool(bad))
        running.append(row)

        # 3. Log, evaluate, checkpoint
        if it % args.log_every == 0 or bad:
            m = combine(running)
            metrics_log.write(it, m)
            print(f"iter {it:6d} | {log_line(m)} | {m['time_total']:.1f}s", flush=True)
            running = []
            info.update(iterations_done=it, cum_games=cum_games, cum_steps=cum_steps)
        if bad:
            info.update(iterations_done=it, divergence={"iteration": it, "nonfinite": bad})
            raise Diverged(f"NaN/Inf at iteration {it} in {', '.join(bad)}")

        if it % args.eval_every == 0 or it == args.iterations:
            run_eval(it)
    info.update(iterations_done=args.iterations, cum_games=cum_games, cum_steps=cum_steps)


if __name__ == "__main__":
    sys.exit(main())
