"""Collecting experience: self-play games (both seats are the agent) -> transitions -> batches.

Same as tic-tac-toe's rollout.py, with the Tribes environment (tribes_env.TribesEnv) in place of
game.py + env_step. In a self-play game the environment does not play an opponent: it waits until the
other seat, played by the same agent with the same weights, has made its moves. Each seat's decisions
form their own trajectory, from that seat's point of view, so one game gives two trajectories: one that
ends +1 and one that ends -1 (or two draws). The same code plays the agent against the env's fixed
opponent (random, OSLA, MCTS or a random/OSLA 50/50 mix per game, config key `opponent`) for the periodic eval.
"""
import numpy as np

from agent import padded_size, MIN_ACTIONS


def reward_to_go(rewards, gamma):
    """Discounted return from each step to the end: G_t = r_t + gamma * G_{t+1}."""
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return out[::-1]


def play_episode(agent, env, rng, greedy=False, seat=-1, record=True, game_seed=None, self_play=True):
    """One game. self_play=True: the agent plays every seat (training); False: it plays `seat` (-1 = random)
    against the env's fixed opponent (evaluation).

    Each transition is one decision (one Tribes action) of one seat, from that seat's point of view:
        obs, acts       : s with that seat to move, and its legal actions' features
        action, reward  : the action (index into acts) and its reward (+1/-1/0 at the end, else 0)
        next_obs        : s', at the SAME seat's next decision (the other seat's moves in between are part
                          of the environment's transition, as the fixed opponent's were)
        done            : 1.0 if the game ended before that seat's next decision
        k               : index of the decision among that seat's decisions in the game (0, 1, 2, ...)
        rtg             : discounted return from this decision to the end
    Returns (trajectories, outcomes): trajectories[s] is seat s's list of transitions (only the seats the
    agent played; None when record=False), outcomes[s] is seat s's final reward.
    game_seed fixes the game (level, engine, seat, opponent); None draws it from rng.
    """
    if game_seed is None:
        game_seed = int(rng.integers(2 ** 62))
    to_move, obs, acts, outcomes, done = env.reset(game_seed, seat, self_play=self_play)
    trajectories, pending = {}, {}   # pending[s]: s's last decision, waiting for its s' (s's next decision)
    while not done:
        if record:
            traj = trajectories.setdefault(to_move, [])
            if to_move in pending:
                traj.append({**pending.pop(to_move), "reward": 0.0, "next_obs": obs, "done": 0.0})
        action = agent.act(obs, acts, rng, greedy=greedy)
        if record:
            pending[to_move] = {"obs": obs, "acts": acts, "action": action, "k": len(trajectories[to_move])}
        to_move, obs, acts, outcomes, done = env.step(action)

    if not record:
        return None, outcomes
    for s, t in pending.items():
        # Nobody moves at a terminal s'; U(s') is multiplied by 0, so zeros are fine.
        trajectories[s].append({**t, "reward": float(outcomes[s]), "next_obs": np.zeros_like(t["obs"]), "done": 1.0})
    # Returns need the whole game, so they are filled in after it ends.
    for traj in trajectories.values():
        for t, g in zip(traj, reward_to_go([t["reward"] for t in traj], agent.gamma)):
            t["rtg"] = g
    return trajectories, outcomes


def to_batch(transitions):
    """Stacks a list of transitions into a dict of arrays for agent.update().
    Action lists are zero-padded to the same length A; legal_mask marks the real ones."""
    A = padded_size(max(len(t["acts"]) for t in transitions), MIN_ACTIONS)
    act_size = transitions[0]["acts"].shape[1]
    acts = np.zeros((len(transitions), A, act_size), np.float32)
    legal = np.zeros((len(transitions), A), np.float32)
    for i, t in enumerate(transitions):
        acts[i, :len(t["acts"])] = t["acts"]
        legal[i, :len(t["acts"])] = 1.0
    return {
        "obs": np.stack([t["obs"] for t in transitions]).astype(np.float32),
        "acts": acts,
        "legal_mask": legal,
        "action": np.array([t["action"] for t in transitions], dtype=np.int32),
        "reward": np.array([t["reward"] for t in transitions], dtype=np.float32),
        "next_obs": np.stack([t["next_obs"] for t in transitions]).astype(np.float32),
        "done": np.array([t["done"] for t in transitions], dtype=np.float32),
        "k": np.array([t["k"] for t in transitions], dtype=np.float32),
        "rtg": np.array([t["rtg"] for t in transitions], dtype=np.float32),
    }
