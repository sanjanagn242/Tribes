"""Serves a trained actor-critic and its MCTS to Java (PythonSearchPolicy.java), so ActorCriticGAEMCTSPlayer can play
from Run (play.json / tournament.json as "AC-GAE-MCTS"). Java starts it as:

    python serve.py <checkpoint.pkl>

and sends one encoded state at a time. With search on, this runs the agent's MCTS from that state (no root noise),
asking Java for every simulated step (Java holds the game states: SearchModel), and replies with the visit shares;
with search off it replies with pi(.|s), like actor_critic_gae's serve.py. See PythonSearchPolicy.java for the protocol.
"""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                   # noqa: E402

from tribes_io import MAGIC, read_decision, read_int, read_step, write_ints  # noqa: E402
from train import build_agent, load_checkpoint                        # noqa: E402

OP_QUIT, OP_DECIDE, OP_SIM_STEP, OP_RESULT = 0, 1, 4, 9


class JavaModel:
    """The search's forward model when playing from Run: the Java player's SearchModel, over this process's pipe.
    Java sets the root (node 0) before every decision."""

    def __init__(self, r, w, obs_size, act_size):
        self.r, self.w, self.obs_size, self.act_size = r, w, obs_size, act_size

    def root(self):
        return 0

    def sim_step(self, node, action):
        write_ints(self.w, OP_SIM_STEP, int(node), int(action))
        self.w.flush()
        return read_step(self.r, self.obs_size, self.act_size)


def main():
    ckpt = load_checkpoint(sys.argv[1])
    agent = build_agent(ckpt["config"], ckpt["obs_size"], ckpt["act_size"])
    agent.params = ckpt["params"]
    rng = np.random.default_rng(0)

    r, w = sys.stdin.buffer, sys.stdout.buffer
    model = JavaModel(r, w, ckpt["obs_size"], ckpt["act_size"])
    name = str(ckpt["config"].get("opponent", "random")).upper().encode()   # the fixed opponent, modelled in the search
    write_ints(w, MAGIC, ckpt["obs_size"], ckpt["act_size"], ckpt["board_size"], len(name))
    w.write(name)
    w.flush()
    while True:
        try:
            op = read_int(r)
        except EOFError:
            break
        if op == OP_QUIT:
            break
        use_search, sims = read_int(r), read_int(r)
        obs, acts = read_decision(r, ckpt["obs_size"], ckpt["act_size"])
        if use_search and len(acts) > 1:
            visits = agent.mcts.search(model, obs, acts, rng, noise=False,
                                       n_simulations=sims if sims > 0 else None)
            probs = visits / visits.sum()
        else:
            probs = agent.policy(obs, acts)
        write_ints(w, OP_RESULT, len(probs))
        w.write(struct.pack(f">{len(probs)}d", *probs))
        w.flush()


if __name__ == "__main__":
    main()
