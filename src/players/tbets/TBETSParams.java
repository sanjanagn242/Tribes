package players.tbets;

import players.heuristics.AlgParams;

/**
 * Parameters of Turn-Based Evolutionary Tree Search (Neller, 2025), adapted to Tribes.
 * Budget (stop_type, num_fmcalls, ...) and heuristic_method are inherited from AlgParams.
 */
public class TBETSParams extends AlgParams {

    // UCB1 exploration constant: fitness + K * sqrt(ln(N_parent) / N_child), fitness normalised to [0, 1].
    public double K = Math.sqrt(2);

    // Most actions in one turn genome before END_TURN is forced (as EMCTS's NODE_SIZE).
    public int MAX_TURN_ACTIONS = 20;

    // Children seeded at a fresh root (INIT_ROOT) and at any other leaf the search reaches (INIT_POP).
    public int INIT_ROOT = 10;
    public int INIT_POP = 5;

    // Evolutionary expansion of a node that already has children.
    public double P_MUTATION = 0.5;      // chance of mutation; otherwise crossover
    public int TOURNAMENT_SIZE = 3;      // tournament selection of parents, with replacement...
    public double ELITE_FRACTION = 0.2;  // ...among this top fraction of the node's children by fitness

    // When a visited node with children gets a new (evolved) child instead of being descended through:
    // while #children < PW_C * visits^PW_ALPHA (progressive widening; the thesis leaves this rule open).
    public double PW_C = 2.0;
    public double PW_ALPHA = 0.5;

    // Simulation: whole turns played by the rule-based policy after a new node before it is evaluated.
    // These turns are kept as "ghost" genomes to seed that node's children later.
    public int ROLLOUT_TURNS = 2;

    // Biased random action: SimpleAgent's (rule-based) choice with this probability, else uniform random.
    public double GREEDY_PROB = 0.8;
}
