"""Serves only the critic U(s) of a trained actor-critic checkpoint to Java (LearnedValueHeuristic.java), so search
agents such as EMCTS can use it in place of a hand-made state heuristic. Java starts it as:

    python value_server.py <checkpoint.pkl>

Works with checkpoints from actor_critic_gae and actor_critic_gae_mcts: both store the critic as params["phi"] of
networks.MLP(1, hidden=config["hidden"]). The actor is not loaded.

Protocol (big-endian), see LearnedValueHeuristic.ValueServer:
    startup  -> int MAGIC, int obs_size, int board_size
    VALUE    <- int 1, sparse obs        -> float64 U(s)
    QUIT     <- int 0
"""
import os
import pickle
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "actor_critic_gae", "python"))

import jax                                                    # noqa: E402
import jax.numpy as jnp                                       # noqa: E402

from networks import MLP                                      # noqa: E402
from tribes_io import MAGIC, read_int, read_sparse, write_ints  # noqa: E402


def main():
    with open(sys.argv[1], "rb") as f:
        ckpt = pickle.load(f)
    critic = MLP(1, hidden=tuple(ckpt["config"]["hidden"]))
    phi = ckpt["params"]["phi"]
    forward = jax.jit(lambda x: critic.apply(phi, x)[0, 0])
    obs_size = ckpt["obs_size"]

    r, w = sys.stdin.buffer, sys.stdout.buffer
    write_ints(w, MAGIC, obs_size, ckpt["board_size"])
    w.flush()
    while True:
        try:
            op = read_int(r)
        except EOFError:
            break
        if op == 0:
            break
        obs = read_sparse(r, obs_size)
        v = float(forward(jnp.asarray(obs)[None]))
        w.write(struct.pack(">d", v))
        w.flush()


if __name__ == "__main__":
    main()
