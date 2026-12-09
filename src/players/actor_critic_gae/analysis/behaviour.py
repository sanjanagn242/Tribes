"""Behaviour of one run's untrained (iteration 0) and final networks against test opponents, on fresh games.

    python behaviour.py <run_dir> <out_dir>

For the iteration-0 network (ac_000000.pkl, else a fresh init with the run's seed) and the final one (latest.pkl),
plays BEHAVIOUR_GAMES (default 20) greedy games against each of BEHAVIOUR_OPPONENTS (default "OSLA MCTS RHEA"; any
Run.PlayerType name EnvServer accepts, set up as slurm/tournament_eval.json does) on a fixed list of random levels drawn
from BEHAVIOUR_SEED (default 20000, so not the training eval's games), seats alternating. Writes
    <out_dir>/<run>.json                       per checkpoint and opponent: outcome, scores, margin, game length,
                                               rounds, learner steps per round (mean / min / max per game),
                                               action-type frequencies, and every game's row
    <out_dir>/replays/<run>.jsonl              the first REPLAYS (default 5) games of each checkpoint and opponent:
                                               seed, seat, result, scores, the agent's actions (indices and types)
The classes come from <run_dir>/classes, else POSTHOC_CLASSES (run_sweep.sh compiles one copy for the sweep).
"""
import json
import os
import sys

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src/players/actor_critic_gae/python"))
from rollout import ACTION_TYPES, play_episode  # noqa: E402
from train import build_agent, load_checkpoint  # noqa: E402
from tribes_env import TribesEnv  # noqa: E402


class Env:
    """TribesEnv that restarts itself if the Java side dies."""

    def __init__(self, cp, cfg, err):
        self.cp, self.cfg, self.err = cp, cfg, err
        self.e = TribesEnv(cp, cfg, repo_dir=REPO, stderr_path=err)

    def restart(self):
        try:
            self.e.proc.kill()
        except Exception:
            pass
        self.e = TribesEnv(self.cp, self.cfg, repo_dir=REPO, stderr_path=self.err)


def play(agent, env, seed, seat):
    for attempt in range(3):
        try:
            trace = {}
            _, r = play_episode(agent, env.e, None, greedy=True, seat=seat, record=False, game_seed=seed, trace=trace)
            res = env.e.result()
            return {"game_seed": seed, "seat": seat, "result": r, "own": res["own"], "opp": res["opp"],
                    "margin": res["margin"], "steps": len(trace["actions"]), "rounds": res["rounds"],
                    "early_end": res["early_end"], "actions": trace["actions"], "types": trace["types"]}
        except (EOFError, BrokenPipeError, OSError) as e:
            print(f"   game {seed}: Java died ({e}), restarting (attempt {attempt + 1})", flush=True)
            env.restart()
    return None


def summary(games):
    steps = np.array([g["steps"] for g in games], float)
    rounds = np.maximum([g["rounds"] for g in games], 1)
    spr = steps / rounds
    types = np.bincount([t for g in games for t in g["types"]], minlength=len(ACTION_TYPES))
    own, opp = np.array([g["own"] for g in games], float), np.array([g["opp"] for g in games], float)
    return {"n": len(games), "win_rate": float(np.mean([g["result"] > 0 for g in games])),
            "draw_rate": float(np.mean([g["result"] == 0 for g in games])),
            "own_mean": float(own.mean()), "opp_mean": float(opp.mean()), "margin_mean": float((own - opp).mean()),
            "norm_margin_mean": float(np.mean((own - opp) / np.maximum(own + opp, 1))),
            "steps_mean": float(steps.mean()), "steps_min": int(steps.min()), "steps_max": int(steps.max()),
            "rounds_mean": float(np.mean(rounds)), "early_end_frac": float(np.mean([g["early_end"] for g in games])),
            "steps_per_round_mean": float(spr.mean()), "steps_per_round_min": float(spr.min()),
            "steps_per_round_max": float(spr.max()),
            "action_freq": {ACTION_TYPES[i]: float(c / max(types.sum(), 1)) for i, c in enumerate(types) if c},
            "games": [{k: v for k, v in g.items() if k not in ("actions", "types")} for g in games]}


def main():
    run, out_dir = sys.argv[1].rstrip("/"), sys.argv[2]
    name = os.path.basename(run)
    os.makedirs(os.path.join(out_dir, "replays"), exist_ok=True)
    conf = yaml.safe_load(open(os.path.join(run, "config.yaml")))
    cfg, tr = dict(conf["config"]), conf["train"]
    classes = os.path.join(run, "classes")
    if not os.path.isfile(os.path.join(classes, "players/actor_critic_gae/EnvServer.class")):
        classes = os.environ["POSTHOC_CLASSES"]
    cp = classes + ":" + os.path.join(REPO, "lib/json.jar")
    opponents = os.environ.get("BEHAVIOUR_OPPONENTS", "OSLA MCTS RHEA").split()
    n_games = int(os.environ.get("BEHAVIOUR_GAMES", 20))
    n_replays = int(os.environ.get("REPLAYS", 5))
    seeds = [int(s) for s in np.random.default_rng(int(os.environ.get("BEHAVIOUR_SEED", 20000))).integers(2 ** 62, size=n_games)]

    ckpts = {}
    p0 = os.path.join(run, "ac_000000.pkl")
    ckpts[0] = load_checkpoint(p0)["params"] if os.path.isfile(p0) else None    # None: fresh init below
    if os.path.isfile(os.path.join(run, "latest.pkl")):
        final = int(tr["iterations"])
        ckpts[final] = load_checkpoint(os.path.join(run, "latest.pkl"))["params"]

    res = {"run": name, "opponents": opponents, "games_per_opponent": n_games,
           "behaviour_seed": int(os.environ.get("BEHAVIOUR_SEED", 20000)), "by_ckpt": {}}
    replay_path = os.path.join(out_dir, "replays", f"{name}.jsonl")
    with open(replay_path, "w") as rep:
        for opp in opponents:
            cfg["opponent"] = opp
            env = Env(cp, cfg, os.path.join(out_dir, f"{name}.java.err"))
            agent = build_agent(cfg, env.e.obs_size, env.e.act_size, seed=int(tr["seed"]))
            for it, params in ckpts.items():
                if params is not None:
                    agent.params = params
                games = [g for i, s in enumerate(seeds) if (g := play(agent, env, s, i % 2)) is not None]
                if not games:
                    continue
                res["by_ckpt"].setdefault(str(it), {})[opp] = summary(games)
                s = res["by_ckpt"][str(it)][opp]
                print(f"{name} iter {it} vs {opp}: win {s['win_rate']:.2f} margin {s['margin_mean']:+.0f} "
                      f"steps/round {s['steps_per_round_mean']:.2f} ({s['steps_per_round_min']:.2f}-{s['steps_per_round_max']:.2f})",
                      flush=True)
                for g in games[:n_replays]:
                    rep.write(json.dumps({"run": name, "iter": it, "opponent": opp,
                                          **{k: v for k, v in g.items() if k != "types"},
                                          "types": [ACTION_TYPES[t] for t in g["types"]]}) + "\n")
            env.e.close()
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(res, f)
    print(f"wrote {os.path.join(out_dir, name + '.json')} and {replay_path}")


if __name__ == "__main__":
    main()
