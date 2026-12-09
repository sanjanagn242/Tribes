"""MCTS for an agent playing a FIXED opponent that is part of the environment: tic-tac-toe's
mcts-actor-critic-with-greedy/mcts.py, adapted to Tribes.

As in tic-tac-toe, the tree only branches on the AGENT's decisions. After an agent action the rest of the
environment's transition (the opponent's whole turn, if the action ended the agent's turn) is played by Java's
SearchModel with the fixed opponent's own agent (config opponent: random | osla, the same one the real games use), so
the search plans against the real opponent, not against a copy of the network.

Every value is from the agent's point of view, with no sign flips, and matches what the critic learns (U(s) for
agent-to-move states, discounted per agent decision):

  1. Select   at an agent-to-move node, take the edge maximising
                  Qn(edge) + c_puct * P(edge) * sqrt(N(node)) / (1 + N(edge))
              with P from the ACTOR (softmax over that state's legal actions) and Qn = Q normalised to [0, 1] by
              the node's bounds (normalize_q, as players.mcts.SingleTreeNode does; see Node.bounds).
  2. Step     play the edge's action in Java (model.sim_step). If the opponent moved, the outcome was sampled:
              each sample gets its own child node, up to max_outcomes per edge; after that a traversal follows one
              of the stored samples, picked uniformly (they are i.i.d. draws, so this still follows the opponent's
              distribution). If no opponent moved (an action inside the agent's own turn) the edge has one child.
  3. Evaluate at the first unexpanded node, expand it and score it with the CRITIC: G = U(leaf)  (0 at a terminal node).
  4. Backup   walking up, each edge gets  r + gamma * G  (r = the agent's final result if the game ended on that
              step, else 0), and its node's bounds widen to include that value.

Differences from tic-tac-toe, all forced by Tribes:
  - States live in Java (Node keeps a node id plus the encoded obs / legal-action features the networks need);
    `model` is anything with root() and sim_step(node, action): tribes_env.TribesEnv while training, serve.JavaModel
    when playing from Run.
  - The legal actions differ per state, so visits are indexed like that state's action list (acts).
  - Opponent turns are long, so outcomes are keyed by sample (max_outcomes), not by "the reply".
  - Actions inside the agent's own turn are treated as deterministic (one child). A few Tribes actions are random
    (e.g. examining ruins); their first sampled outcome stands for all of them.
"""

import math

import numpy as np


def policy_and_value(agent, obs, acts):
    """(probs [A], U(s)) from the agent's actor and critic, over the state's A legal actions."""
    return agent.policy(obs, acts), agent.value(obs)


class Edge:
    """An agent action out of a node."""

    def __init__(self, prior):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0          # sum of r + gamma * G, agent's view
        self.outcomes = []            # [(Node, reward)], one per sampled outcome
        self.stochastic = False       # True once an opponent moved on this edge

    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0


class Node:
    """A state with the agent to move (or a terminal state).

    bounds = [min, max] of every value r + gamma * G backed up into this node's edges, as in
    players.mcts.SingleTreeNode. Select compares the children's Q on this common scale, (Q - min) / (max - min), so
    the exploration term always has the same weight against it, whatever range the values at this depth fall in
    (U(s) near 0 early in training, near +-1 close to the end of a game). Until two different values have been seen
    the bounds are invalid and Q is used as is (SingleTreeNode.normalise does the same).
    """

    def __init__(self, node_id, obs, acts, terminal=False):
        self.node_id = node_id        # the state's id in Java's SearchModel
        self.obs = obs
        self.acts = acts
        self.is_terminal = terminal
        self.visits = 0
        self.edges = {}               # agent action (index into acts) -> Edge
        self.bounds = [math.inf, -math.inf]

    def terminal(self):
        return self.is_terminal

    def update_bounds(self, value):
        self.bounds[0] = min(self.bounds[0], value)
        self.bounds[1] = max(self.bounds[1], value)

    def normalise(self, q):
        lo, hi = self.bounds
        return (q - lo) / (hi - lo) if lo < hi else q


class MCTS:
    def __init__(self, agent, n_simulations=50, c_puct=1.5, gamma=0.99,
                 dirichlet_alpha=0.3, dirichlet_eps=0.25, max_outcomes=4, normalize_q=True):
        self.agent = agent
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.gamma = gamma            # discount per AGENT decision, as in the critic's targets
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.max_outcomes = max_outcomes
        self.normalize_q = normalize_q  # compare children's Q on the node's [min, max] bounds (SingleTreeNode)

    def expand(self, node):
        """Creates the edges with actor priors; returns the critic's U(node)."""
        probs, value = policy_and_value(self.agent, node.obs, node.acts)
        for a in range(len(node.acts)):
            node.edges[a] = Edge(probs[a])
        return value

    def q_value(self, node, edge):
        """The edge's Q for selection: normalised by the node's bounds when normalize_q. An unvisited edge scores 0,
        the bottom of the normalised range, so it is tried on the strength of its prior alone."""
        if not edge.visits:
            return 0.0
        return node.normalise(edge.q()) if self.normalize_q else edge.q()

    def select(self, node):
        sqrt_n = math.sqrt(node.visits)
        return max(node.edges.items(),
                   key=lambda kv: self.q_value(node, kv[1]) + self.c_puct * kv[1].prior * sqrt_n / (1 + kv[1].visits))

    def env_step(self, model, node, action, edge, rng):
        """The agent's action and everything up to its next decision; returns (child, reward)."""
        if edge.outcomes and (not edge.stochastic or len(edge.outcomes) >= self.max_outcomes):
            return edge.outcomes[int(rng.integers(len(edge.outcomes)))]
        child_id, done, reward, opp_moved, obs, acts = model.sim_step(node.node_id, action)
        edge.stochastic = edge.stochastic or opp_moved
        edge.outcomes.append((Node(child_id, obs, acts, terminal=done), float(reward) if done else 0.0))
        return edge.outcomes[-1]

    def add_exploration_noise(self, root, rng):
        actions = list(root.edges)
        noise = rng.dirichlet([self.dirichlet_alpha] * len(actions))
        for a, n in zip(actions, noise):
            e = root.edges[a]
            e.prior = (1 - self.dirichlet_eps) * e.prior + self.dirichlet_eps * n

    def search(self, model, obs, acts, rng, noise=True, n_simulations=None):
        """Runs n_simulations from the current decision (obs, acts; agent to move) and returns visits [A], indexed
        like acts. rng picks among stored outcomes and draws the root noise; noise=True mixes Dirichlet noise into
        the root priors (training only). model.root() must refer to this decision's state."""
        root = Node(model.root(), obs, acts)
        self.expand(root)
        if noise and self.dirichlet_eps > 0 and len(acts) > 1:
            self.add_exploration_noise(root, rng)

        for _ in range(self.n_simulations if n_simulations is None else n_simulations):
            node, path = root, []                 # path: (node, edge, reward)
            while node.edges and not node.terminal():
                action, edge = self.select(node)
                child, reward = self.env_step(model, node, action, edge, rng)
                path.append((node, edge, reward))
                node = child
            g = 0.0 if node.terminal() else self.expand(node)
            node.visits += 1
            for parent, edge, reward in reversed(path):
                g = reward + self.gamma * g
                edge.visits += 1
                edge.value_sum += g
                parent.visits += 1
                parent.update_bounds(g)

        visits = np.zeros(len(acts), dtype=np.float64)
        for a, e in root.edges.items():
            visits[a] = e.visits
        return visits


def choose_action(visits, rng, temperature=1.0):
    """Picks an action from the visit counts; returns (action, mu(action)).

    temperature 0 -> the most visited action (mu = 1); 1 -> proportional to visits.
    """
    if temperature == 0:
        return int(np.argmax(visits)), 1.0
    p = visits ** (1.0 / temperature)
    p /= p.sum()
    a = int(rng.choice(len(p), p=p))
    return a, float(p[a])
