"""Collecting experience: MCTS games against the env's opponent (random or OSLA, config key `opponent`) -> transitions
-> batches.

Same as tic-tac-toe's mcts-actor-critic-with-greedy/rollout.py, with the Tribes environment (tribes_env.TribesEnv) in
place of game.py + env_step: the agent takes one of the two seats at random each game, and after each of its
decisions the environment plays on until the agent is to move again.

The agent's actions are chosen by MCTS (mcts.py): actor priors, critic leaf values, and the opponent's turns simulated
in Java by the opponent's own agent. Each transition stores behavior_prob = mu(a) for agent.py's off-policy weight.
"""
import numpy as np

from agent import padded_size, MIN_ACTIONS
from mcts import choose_action


def reward_to_go(rewards, gamma):
    """Discounted return from each step to the end: G_t = r_t + gamma * G_{t+1}."""
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return out[::-1]


def play_episode(agent, env, rng, greedy=False, seat=-1, record=True, search=True, temperature=1.0, temp_moves=0,
                 noise=True):
    """One game of the agent against the env's opponent (whatever TribesEnv was started with).

    search=True (training, and the MCTS evaluation): the agent's MCTS picks each action, sampled from the visit
    counts for the first temp_moves decisions, then the most visited one; noise = root Dirichlet noise.
    search=False: the raw actor picks (argmax with greedy=True, else a sample), as in actor_critic_gae.
    A decision with a single legal action (an END_TURN with nothing else to do) is played without searching.

    Each transition is one agent decision (one Tribes action), all from the agent's point of view:
        obs, acts       : s with the agent to move, and its legal actions' features
        action, reward  : the agent's action (index into acts) and its reward (+1/-1/0 at the end, else 0)
        behavior_prob   : mu(action), the probability the action had under MCTS's choice (1 without search)
        next_obs        : s', at the agent's next decision
        done            : 1.0 if the game ended before the agent's next decision
        k               : index of the agent's decision in the game (0, 1, 2, ...)
        rtg             : discounted return from this decision to the end
    Returns (transitions, final reward); transitions is None when record=False (evaluation).
    """
    obs, acts, reward, done = env.reset(int(rng.integers(2 ** 62)), seat)
    transitions, k = [], 0
    while not done:
        if len(acts) == 1:
            action, mu = 0, 1.0
        elif search:
            # The agent's MCTS (actor priors, critic values, the opponent modelled as part of the env) picks the
            # action: sampled from the visit counts for the first temp_moves decisions, then the most visited one.
            visits = agent.mcts.search(env, obs, acts, rng, noise=noise)
            action, mu = choose_action(visits, rng, temperature if k < temp_moves else 0)
        else:
            action, mu = agent.act(obs, acts, rng, greedy=greedy), 1.0
        next_obs, next_acts, reward, done = env.step(action)
        if record:
            # Nobody moves at a terminal s'; U(s') is multiplied by 0, so zeros are fine.
            transitions.append({
                "obs": obs, "acts": acts, "action": action, "reward": reward,
                "next_obs": np.zeros_like(obs) if done else next_obs, "done": float(done), "k": k,
                "behavior_prob": mu,
            })
        obs, acts = next_obs, next_acts
        k += 1

    if not record:
        return None, reward
    # Returns need the whole game, so they are filled in after it ends.
    rtg = reward_to_go([t["reward"] for t in transitions], agent.gamma)
    for t, g in zip(transitions, rtg):
        t["rtg"] = g
    return transitions, reward


play_vs_random = play_episode   # old name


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
        "behavior_prob": np.array([t["behavior_prob"] for t in transitions], dtype=np.float32),
    }
