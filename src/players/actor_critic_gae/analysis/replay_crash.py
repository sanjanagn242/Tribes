"""Replays a training crash and tests whether it depends on the policy's behaviour.

    python replay_crash.py <run_dir> [--trials 5] [--classpath DIR]

Reads <run_dir>/crash.json (python/train.py writes it, with crash_params.pkl) and plays the crashed game's seed again:
  recorded        the recorded actions of the crashed game, in order (the game is replayed exactly as far as the
                  engine is deterministic; a different number of legal actions at some step is reported as
                  "replay diverged", which is not a crash)
  crash_greedy    the network at the crash, greedy
  crash_sampled   the network at the crash, sampled (--trials rng seeds)
  untrained       the run's iteration-0 network, sampled (--trials)
  uniform         uniformly random legal actions (--trials)
A crash that comes back with the recorded actions but not with other policies points at the policy's behaviour; one
that comes back whatever the policy (or at reset, before any action) points at the level / engine.
Writes <run_dir>/crash_replay.json and prints a summary. Uses <run_dir>/classes (kept for failed runs) unless
--classpath is given.
"""
import argparse
import json
import os
import sys

import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src/players/actor_critic_gae/python"))
from train import build_agent, load_checkpoint  # noqa: E402
from tribes_env import TribesEnv  # noqa: E402


class Uniform:
    def act(self, obs, acts, rng, greedy=False):
        return int(rng.integers(len(acts)))


def trial(cp, cfg, err, seed, seat, policy, rng=None, greedy=False, actions=None):
    """One game; returns {"outcome": finished | crashed | replay_diverged, "step", "error"}."""
    env = TribesEnv(cp, cfg, repo_dir=REPO, stderr_path=err)
    step = 0
    try:
        obs, acts, r, done = env.reset(seed, seat)
        while not done:
            if actions is not None:
                if step >= len(actions):
                    return {"outcome": "replay_ended", "step": step,
                            "error": "the recorded actions ran out before the crash came back"}
                a = actions[step]
                if a >= len(acts):
                    return {"outcome": "replay_diverged", "step": step,
                            "error": f"action {a} recorded, {len(acts)} legal now"}
            else:
                a = policy.act(obs, acts, rng, greedy=greedy)
            obs, acts, r, done = env.step(a)
            step += 1
        return {"outcome": "finished", "step": step, "result": r}
    except (EOFError, BrokenPipeError, OSError) as e:
        java = env.java_stderr_tail(30)
        line = next((l.strip() for l in java.splitlines() if "Exception" in l or "Error" in l), str(e))
        return {"outcome": "crashed", "step": step, "error": line}
    finally:
        try:
            env.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--classpath", help="compiled Tribes classes (default <run_dir>/classes)")
    a = ap.parse_args()
    run = a.run_dir.rstrip("/")
    crash = json.load(open(os.path.join(run, "crash.json")))
    conf = yaml.safe_load(open(os.path.join(run, "config.yaml")))
    cfg, tr = conf["config"], conf["train"]
    cp = (a.classpath or os.path.join(run, "classes")) + ":" + os.path.join(REPO, "lib/json.jar")
    err = os.path.join(run, "crash_replay.java.err")
    seed, seat = crash.get("game_seed"), crash.get("seat", -1)
    if seed is None:
        sys.exit(f"crash.json names no game (phase {crash.get('phase')}): the crash wasn't inside a game")
    print(f"crash at iter {crash['iteration']} ({crash['phase']}, {crash.get('mode')}): {crash['error']}: "
          f"{crash['message']}\n  java: {crash.get('java_error')}\n  game seed {seed}, seat {seat}, "
          f"{crash.get('n_actions')} actions played", flush=True)

    probe = TribesEnv(cp, cfg, repo_dir=REPO)
    obs_size, act_size = probe.obs_size, probe.act_size
    probe.close()
    agent = build_agent(cfg, obs_size, act_size, seed=int(tr["seed"]))
    untrained = dict(agent.params)
    p0 = os.path.join(run, "ac_000000.pkl")
    if os.path.isfile(p0):
        untrained = load_checkpoint(p0)["params"]
    crash_params = None
    if crash.get("params") == "crash_params.pkl" and os.path.isfile(os.path.join(run, "crash_params.pkl")):
        crash_params = load_checkpoint(os.path.join(run, "crash_params.pkl"))["params"]

    results = {"recorded": [trial(cp, cfg, err, seed, seat, None, actions=crash.get("actions") or [])]}
    if crash_params is not None:
        agent.params = crash_params
        results["crash_greedy"] = [trial(cp, cfg, err, seed, seat, agent, greedy=True)]
        results["crash_sampled"] = [trial(cp, cfg, err, seed, seat, agent, rng=np.random.default_rng(k))
                                    for k in range(a.trials)]
    agent.params = untrained
    results["untrained"] = [trial(cp, cfg, err, seed, seat, agent, rng=np.random.default_rng(100 + k))
                            for k in range(a.trials)]
    results["uniform"] = [trial(cp, cfg, err, seed, seat, Uniform(), rng=np.random.default_rng(200 + k))
                          for k in range(a.trials)]

    summ = {k: f"{sum(r['outcome'] == 'crashed' for r in v)}/{len(v)} crashed" for k, v in results.items()}
    rec = results["recorded"][0]["outcome"] == "crashed"
    others = sum(r["outcome"] == "crashed" for k, v in results.items() if k != "recorded" for r in v)
    n_others = sum(len(v) for k, v in results.items() if k != "recorded")
    verdict = ("crashes at reset, before any action: level / engine, not the policy" if crash.get("n_actions") == 0 and rec
               else "reproduces with the recorded actions only: depends on the policy's actions" if rec and others == 0
               else "reproduces whatever the policy: level / engine" if rec and others == n_others
               else "reproduces with some policies" if others
               else "does not reproduce (the engine isn't deterministic here, or the replay diverged)")
    out = {"crash": {k: crash.get(k) for k in ("iteration", "phase", "mode", "error", "message", "java_error",
                                               "game_seed", "seat", "n_actions")},
           "results": results, "summary": summ, "verdict": verdict}
    with open(os.path.join(run, "crash_replay.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in summ.items():
        print(f"  {k:14s} {v}   " + ", ".join(f"{r['outcome']}@{r['step']}" for r in results[k]))
    print(f"verdict: {verdict}\nwrote {os.path.join(run, 'crash_replay.json')}")


if __name__ == "__main__":
    main()
