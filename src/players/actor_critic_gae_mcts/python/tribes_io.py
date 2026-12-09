"""Reading and writing the binary messages exchanged with Java (EnvServer.java, PythonSearchPolicy.java).

Everything is big-endian. A sparse vector is: int nnz, nnz x int32 indices, nnz x float32 values.
A decision (Features.Encoded in Java) is: obs (sparse), int A, then A action rows (sparse).
A search step (SearchModel.Step in Java) is: int node, int done, double reward, int opponent_moved, then the
decision if not done.
"""
import struct

import numpy as np

MAGIC = 0x4143474D          # "ACGM", must match actor_critic_gae_mcts.EnvServer.MAGIC


def read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise EOFError("Java process closed the pipe (see its error output above)")
    return data


def read_int(f):
    return struct.unpack(">i", read_exact(f, 4))[0]


def read_double(f):
    return struct.unpack(">d", read_exact(f, 8))[0]


def read_sparse(f, size):
    """A sparse vector from Java -> dense float32 array of length `size`."""
    nnz = read_int(f)
    idx = np.frombuffer(read_exact(f, 4 * nnz), ">i4")
    val = np.frombuffer(read_exact(f, 4 * nnz), ">f4")
    out = np.zeros(size, np.float32)
    out[idx] = val
    return out


def read_decision(f, obs_size, act_size):
    """-> obs [obs_size], acts [A, act_size] (one row per legal action, in Java's order)."""
    obs = read_sparse(f, obs_size)
    n = read_int(f)
    acts = np.stack([read_sparse(f, act_size) for _ in range(n)]) if n else np.zeros((0, act_size), np.float32)
    return obs, acts


def write_ints(f, *values):
    f.write(struct.pack(">" + "i" * len(values), *values))


def read_step(f, obs_size, act_size):
    """A search step from Java -> (node, done, reward, opponent_moved, obs, acts); obs/acts are None when done."""
    node, done = read_int(f), read_int(f)
    reward, moved = read_double(f), read_int(f)
    if done:
        return node, True, reward, bool(moved), None, None
    obs, acts = read_decision(f, obs_size, act_size)
    return node, False, reward, bool(moved), obs, acts
