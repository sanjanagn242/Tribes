"""Tribes as an environment for the agent (the Java side is EnvServer.java), in one of two kinds of game:

    env = TribesEnv(classpath, cfg)

    # self-play (training): Python plays every seat; each decision says whose it is
    seat, obs, acts, outcomes, done = env.reset(seed, self_play=True)
    seat, obs, acts, outcomes, done = env.step(action)   # action = index into acts (the legal actions)

    # vs the fixed opponent cfg["opponent"] (random | osla | mcts | mixed | acgae:<name>; the periodic eval)
    seat, obs, acts, outcomes, done = env.reset(seed, seat=-1)   # seat = the agent's seat (-1 = random)

step() plays the action of the seat that was to move, then everything up to the next decision of a
Python-controlled seat. In self-play that is the next decision of either seat (the same seat again
until it ends its turn, then the other one); against the fixed opponent it is the agent's next
decision, after the opponent's whole turn. When done, seat/obs/acts are None and outcomes[s] is seat s's
result (+1 win / -1 loss / 0 otherwise); self.agent_seat is the agent's seat (None in self-play).

    obs   [obs_size]           the state from the agent's point of view (121 tiles x 104 + 80 globals)
    acts  [A, act_size]        one feature row per legal action (A changes from state to state)
"""
import os
import struct
import subprocess
import sys

from tribes_io import MAGIC, read_decision, read_double, read_int, write_ints

OP_QUIT, OP_RESET, OP_STEP, OP_SCORES = 0, 1, 2, 3
# Repo root, when this file is at src/players/actor_critic_gae_self_play/python/ (run copies pass repo_dir instead).
REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


class TribesEnv:
    def __init__(self, classpath, cfg, java="java", heap="2g", repo_dir=REPO_DIR):
        opponent = str(cfg.get("opponent", "random"))
        if opponent.lower().startswith("acgae:"):   # acgae:<name> -> the checkpoint acgae_models[<name>]
            opponent = "ACGAE:" + os.path.abspath(cfg["acgae_models"][opponent.split(":", 1)[1]])
        args = [f"tribes={','.join(cfg['tribes'])}", f"game_mode={cfg['game_mode']}",
                f"level_seed={cfg['level_seed']}", f"opponent={opponent}"]
        # An ACGAE opponent's policy is served by Python (serve.py, with JAX): use this interpreter.
        env = {**os.environ, "TRIBES_PYTHON": os.environ.get("TRIBES_PYTHON", sys.executable)}
        # Tribes reads terrainProbs.json etc. relative to the working directory: run from the repo root.
        self.proc = subprocess.Popen([java, f"-Xmx{heap}", "-cp", classpath,
                                      "players.actor_critic_gae_self_play.EnvServer", *args],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=repo_dir, env=env)
        self.r, self.w = self.proc.stdout, self.proc.stdin
        if read_int(self.r) != MAGIC:
            raise RuntimeError("EnvServer didn't answer with the expected header")
        self.obs_size, self.act_size, self.board_size = read_int(self.r), read_int(self.r), read_int(self.r)
        self.agent_seat = None

    def _response(self):
        if read_int(self.r):   # done
            agent_seat = read_int(self.r)
            self.agent_seat = None if agent_seat < 0 else agent_seat
            outcomes = [read_double(self.r) for _ in range(read_int(self.r))]
            return None, None, None, outcomes, True
        seat = read_int(self.r)
        obs, acts = read_decision(self.r, self.obs_size, self.act_size)
        return seat, obs, acts, None, False

    def reset(self, seed, seat=-1, self_play=False):
        """New game. self_play: Python plays every seat (seat is ignored). Otherwise the agent sits in
        `seat` (-1 = random, from `seed`) and cfg["opponent"] in the other."""
        self.agent_seat = None if self_play else seat
        write_ints(self.w, OP_RESET)
        self.w.write(struct.pack(">q", seed))
        write_ints(self.w, seat, int(bool(self_play)))
        self.w.flush()
        return self._response()

    def step(self, action):
        write_ints(self.w, OP_STEP, int(action))
        self.w.flush()
        return self._response()

    def final_scores(self):
        """(agent_id, scores) of the last game that ended: the agent's player id (-1 in self-play / before any game
        has ended) and every player's final score by player id, as Tournament reports them (Game.getScores())."""
        write_ints(self.w, OP_SCORES)
        self.w.flush()
        agent_id, n = read_int(self.r), read_int(self.r)
        return agent_id, [read_int(self.r) for _ in range(n)]

    def close(self):
        try:
            write_ints(self.w, OP_QUIT)
            self.w.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
