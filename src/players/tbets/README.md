# TBETS: Turn-Based Evolutionary Tree Search

`players.tbets` implements TBETS (T. Neller, *Towards Better Turn-Based Strategy Planning Agents: Turn-Based
Evolutionary Tree Search*, MSc thesis, Virginia Tech, 2025, Section 4.2.2) for Tribes. It is adapted to
Tribes in the same way as [`players.emcts`](../emcts/README.md): a genome is the list of actions of one
tribe's turn, closed by `END_TURN`, and any action that is no longer feasible is replaced.

Run it with the player name `"TBETS"` (`Run.PlayerType.TBETS`). `Run.getAgent` gives it the same setup as
EMCTS: a budget of `num_fmcalls` = 2000 forward-model calls per `act()`, and the diff heuristic.

| File | Purpose |
|---|---|
| [TBETSAgent.java](TBETSAgent.java) | The search: selection, expansion, simulation, backpropagation, and the genome operators |
| [TBETSNode.java](TBETSNode.java) | A tree node: a turn-start state, reached by a whole turn (the genome) |
| [TBETSParams.java](TBETSParams.java) | Parameters (extends `AlgParams`) |

## The tree

Each node is the state at the **start of a turn**. Each edge is a **whole turn**: the parent's mover plays
the child's genome, then `END_TURN`. The root's children are therefore turns of the searching tribe, their
children are turns of the next tribe, and so on. Intermediate states inside a turn are never nodes.

## One iteration

1. **Selection.** Starting at the root, the search moves to the child with the highest UCB1 score,
   `fitness + K·sqrt(ln N_parent / N_child)`, while the current node has children and is not due an
   evolved child. A node's fitness is its mean value, normalised to [0,1] over the values seen in the
   tree. It is measured from the point of view of the tribe that chose the node: the searching player's
   value, or 1 minus it for an opponent's turn.
2. **Expansion.** There are three cases:
   - **Exploitation.** The search has reached a leaf. Up to `INIT_POP` children are seeded with biased
     turns. If the leaf has a cached ghost turn (see simulation), that turn is the first child.
   - **Mutation** (probability `P_MUTATION`) **or crossover.** The search has reached a node with children,
     and the node has fewer than `PW_C·visits^PW_ALPHA` children. Parents are picked by tournament selection:
     `TOURNAMENT_SIZE` = 3 draws, with replacement, from the top `ELITE_FRACTION` = 20% of the node's
     children by fitness.
     - **Mutation** works as in EMCTS. One position is picked at random, from the genome or its closing
       `END_TURN`, and replaced by a uniformly random legal action. Picking `END_TURN` cuts the turn at that
       point. The rest of the genome is replayed and repaired.
     - **Crossover** is uniform by position, as in Tribes' RHEA. Each gene comes from a random parent. If that
       gene is infeasible, the other parent's gene is used, and if that also fails, the gene is repaired.
     - **Repair** replaces each infeasible action with a biased action.
     - If the new genome is already a child of the node, that child is evaluated again instead of adding
       a duplicate.
3. **Simulation.** From each new child, the search plays `ROLLOUT_TURNS` = 2 turns with the biased rule-based
   policy and evaluates the resulting state with the heuristic. These turns are stored on the child as
   ghost genomes, which seed its children if it is ever expanded by exploitation.
4. **Backpropagation.** The value is added to every node on the path back to the root, and each node's
   visit count is incremented.

A **biased action** is `SimpleAgent`'s rule-based choice with probability `GREEDY_PROB`. Otherwise it is a
uniformly random action, with Destroy and Disband excluded. A turn is closed with `END_TURN` after
`MAX_TURN_ACTIONS` actions, the same limit as EMCTS's `NODE_SIZE`.

**Answer.** The agent plays the first action of the most-visited root child, with best fitness breaking
ties. If that child's turn is empty, it plays `END_TURN`.

**Within a turn**, Tribes calls `act()` once per action. On the next call, the root children whose turn
started with the action just played are kept, with that action removed, together with their subtrees.
Their cached states are dropped, so they are replayed and repaired against the real state, which fog of
war may have changed. A new turn starts a fresh tree with `INIT_ROOT` seeded children.

## Parameters (`TBETSParams`)

| Field | Default | Meaning |
|---|---|---|
| `K` | √2 | UCB1 exploration constant |
| `MAX_TURN_ACTIONS` | 20 | actions per turn genome before `END_TURN` is forced |
| `INIT_ROOT` / `INIT_POP` | 10 / 5 | children seeded at a fresh root / at a leaf (exploitation) |
| `P_MUTATION` | 0.5 | probability that evolution uses mutation rather than crossover |
| `TOURNAMENT_SIZE` | 3 | parents drawn per tournament, with replacement |
| `ELITE_FRACTION` | 0.2 | tournaments draw from this top fraction of a node's children |
| `PW_C`, `PW_ALPHA` | 2, 0.5 | a node with children gets an evolved child while `#children < PW_C·visits^PW_ALPHA` |
| `ROLLOUT_TURNS` | 2 | rule-based turns simulated after a new node (kept as ghosts) |
| `GREEDY_PROB` | 0.8 | probability that a biased action is the rule-based choice |

The inherited `AlgParams` fields still apply: `stop_type` (time, iterations or FM calls, with the same
stopping rules as EMCTS), `num_fmcalls`, `num_iterations` and `heuristic_method`. With
`SIMPLE_HEURISTIC`, the single-state `evaluateState` is used.

## Differences from the thesis (TUBSTAP) version

- **Turn length.** In TUBSTAP a turn is one action per unit. In Tribes the length is open, so genomes end
  with `END_TURN` and are capped at `MAX_TURN_ACTIONS`, as in EMCTS.
- **When a node gets a new child.** The thesis does not say when selection stops at a node that already has
  children to evolve a new one. Here that is decided by progressive widening (`PW_C`, `PW_ALPHA`).
- **Evaluation.** The thesis uses its TUBSTAP heuristic: 0.7·value ratio + 0.3·unit ratio, with 1 for a
  win and 0 for a loss. Here the evaluation is Tribes' `StateHeuristic`, normalised to [0,1] by the range
  of values seen in the tree.
- **More than two players.** Every tribe other than the searching one is treated as an opponent: the
  value of its turns is inverted.
- **Tree reuse across turns.** The thesis re-roots on the opponent's actual turn if that turn was explored.
  That is not done here, because observations under fog of war rarely match a simulated turn exactly.
