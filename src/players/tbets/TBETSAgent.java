package players.tbets;

import core.Types;
import core.actions.Action;
import core.actions.cityactions.CityAction;
import core.actions.tribeactions.EndTurn;
import core.actions.unitactions.UnitAction;
import core.actors.Actor;
import core.actors.City;
import core.actors.units.Unit;
import core.game.GameState;
import players.Agent;
import players.SimpleAgent;
import players.heuristics.StateHeuristic;
import utils.ElapsedCpuTimer;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Random;

/**
 * Turn-Based Evolutionary Tree Search (TBETS; T. Neller, "Towards Better Turn-Based Strategy Planning Agents:
 * Turn-Based Evolutionary Tree Search", MSc thesis, Virginia Tech, 2025), adapted to Tribes the way
 * players.emcts adapts EMCTS: a genome is a list of actions of one tribe's turn, closed by END_TURN, and
 * repair replaces actions that are no longer feasible.
 *
 * Nodes are turn-start states and edges whole turns, so each level of the tree is the next tribe's turn.
 * One iteration: UCB1 selection down the tree; expansion of the node reached, either by seeding a leaf
 * with biased (rule-based) turns, the first one its rollout's ghost turn, or by evolving a node's children
 * (mutation or crossover of parents picked by tournament among its fittest children); each new child is
 * simulated (ROLLOUT_TURNS rule-based turns, kept as ghosts) and evaluated with the heuristic; the value
 * is backed up to the root. The first action of the most visited root child is played. Within a turn,
 * the root children that start with the action just played are kept, with that action removed.
 */
public class TBETSAgent extends Agent {

    private final Random m_rnd;
    private final TBETSParams params;
    private SimpleAgent rulePolicy;
    private StateHeuristic heuristic;

    private TBETSNode root;
    private GameState rootState;        // the state act() was called with: the reference for diff heuristics
    private double minV, maxV;          // range of values seen in this tree, to normalise fitness

    // The plan for the rest of this turn, to keep the tree between act() calls of the same turn.
    private int lastTick = -1;
    private String lastAction = null;

    private int fmCallsCount;           // forward-model calls in this act()
    private int fmCallsRun;             // forward-model calls in this iteration

    public TBETSAgent(long seed, TBETSParams params) {
        super(seed);
        this.m_rnd = new Random(seed);
        this.params = params;
        this.rulePolicy = new SimpleAgent(m_rnd.nextLong());
    }

    @Override
    public Agent copy() {
        return new TBETSAgent(seed, params);
    }

    @Override
    public Action act(GameState gs, ElapsedCpuTimer ect) {
        heuristic = params.getStateHeuristic(playerID, allPlayerIDs);
        fmCallsCount = 0;
        rootState = gs.copy();

        if (!reuseTree(gs)) {
            root = new TBETSNode(null, new ArrayList<>());
            minV = Double.POSITIVE_INFINITY;
            maxV = Double.NEGATIVE_INFINITY;
        }
        root.state = rootState;
        root.mover = playerID;

        if (root.children.isEmpty())
            seedChildren(root, params.INIT_ROOT);

        // Search loop, with EMCTS's stopping rules.
        int numIters = 0;
        double acumTimeTaken = 0;
        boolean stop = budgetSpent(ect, numIters, acumTimeTaken);
        while (!stop) {
            ElapsedCpuTimer iterTimer = new ElapsedCpuTimer();
            fmCallsRun = 0;
            iterate();
            numIters++;
            acumTimeTaken += iterTimer.elapsedMillis();
            stop = budgetSpent(ect, numIters, acumTimeTaken);
        }

        return choose(gs);
    }

    private boolean budgetSpent(ElapsedCpuTimer ect, int numIters, double acumTimeTaken) {
        if (params.stop_type == params.STOP_TIME) {
            if (numIters == 0) return ect.remainingTimeMillis() <= 5;
            double avg = acumTimeTaken / numIters;
            long remaining = ect.remainingTimeMillis();
            return remaining <= 2 * avg || remaining <= 5;
        } else if (params.stop_type == params.STOP_ITERATIONS) {
            return numIters >= params.num_iterations;
        }
        return fmCallsCount > params.num_fmcalls || (numIters > 0 && fmCallsRun > params.num_fmcalls - fmCallsCount);
    }

    // ---------------------------------------------------------------------------------------------
    // Tree reuse within a turn
    // ---------------------------------------------------------------------------------------------

    /** Keeps the root children that start with the action played last (that action removed), if we are
     *  still in the same turn. Returns false when the tree has to be built again. */
    private boolean reuseTree(GameState gs) {
        if (root == null || lastAction == null || gs.getTick() != lastTick || gs.getActiveTribeID() != playerID)
            return false;
        TBETSNode newRoot = new TBETSNode(null, new ArrayList<>());
        for (TBETSNode c : root.children) {
            if (!c.genome.isEmpty() && c.genome.get(0).toString().equals(lastAction)) {
                c.genome = new ArrayList<>(c.genome.subList(1, c.genome.size()));
                c.parent = newRoot;
                c.state = null;              // the real state may differ (e.g. fog revealed): replay and repair
                c.invalidateSubtree();
                newRoot.children.add(c);
                newRoot.visits += c.visits;
                newRoot.totValue += c.totValue;
            }
        }
        if (newRoot.children.isEmpty()) return false;
        root = newRoot;
        return true;
    }

    private Action choose(GameState gs) {
        TBETSNode best = null;
        for (TBETSNode c : root.children) {
            if (best == null || c.visits > best.visits || (c.visits == best.visits && fitness(c) > fitness(best)))
                best = c;
        }
        lastTick = gs.getTick();
        lastAction = null;
        if (best != null) {
            ensureState(best);   // repairs the genome against the current state if it was invalidated
            if (!best.genome.isEmpty() && feasible(best.genome.get(0), gs.copy())) {
                Action a = best.genome.get(0);
                lastAction = a.toString();
                return a;
            }
        }
        return endTurnAction(gs);
    }

    // ---------------------------------------------------------------------------------------------
    // One iteration: selection, expansion, simulation, backpropagation
    // ---------------------------------------------------------------------------------------------

    private void iterate() {
        TBETSNode node = root;
        while (true) {
            if (node.state.isGameOver()) {             // terminal: evaluate it again
                backup(node, evaluate(node.state));
                return;
            }
            if (node.children.isEmpty()) {             // leaf: exploitation (seed its children)
                seedChildren(node, params.INIT_POP);
                return;
            }
            if (node.children.size() < params.PW_C * Math.pow(node.visits, params.PW_ALPHA)) {
                evolveChild(node);                     // mutation or crossover of its children
                return;
            }
            node = selectUCB(node);
            ensureState(node);
        }
    }

    private TBETSNode selectUCB(TBETSNode node) {
        TBETSNode best = null;
        double bestScore = Double.NEGATIVE_INFINITY;
        double logN = Math.log(Math.max(1, node.visits));
        for (TBETSNode c : node.children) {
            double ucb = fitness(c) + params.K * Math.sqrt(logN / Math.max(1, c.visits))
                    + params.epsilon * m_rnd.nextDouble();
            if (ucb > bestScore) {
                bestScore = ucb;
                best = c;
            }
        }
        return best;
    }

    /** A child's mean value normalised to [0,1], from the point of view of the tribe that chose it
     *  (its parent's mover): the searching player's value, or its complement for an opponent. */
    private double fitness(TBETSNode c) {
        double norm = (maxV - minV) > 1e-9 ? (c.mean() - minV) / (maxV - minV) : 0.5;
        return c.parent.mover == playerID ? norm : 1.0 - norm;
    }

    /** Exploitation: up to n children of a leaf, each a biased turn; the first one is the leaf's ghost turn
     *  (the turn its own rollout played) when it has one. Each child is simulated and backed up. */
    private void seedChildren(TBETSNode node, int n) {
        HashMap<String, Boolean> seen = new HashMap<>();
        int attempts = 0;
        while (node.children.size() < n && attempts < 2 * n) {
            attempts++;
            GameState s = node.state.copy();
            ArrayList<Action> g;
            if (attempts == 1 && !node.ghosts.isEmpty())
                g = repairTurn(node.ghosts.get(0), s);
            else
                g = biasedTurn(s);
            if (seen.put(TBETSNode.key(g), true) != null) continue;   // duplicate turn
            addAndSimulate(node, g, s);
            if (node != root && fmCallsCount > params.num_fmcalls && params.stop_type == params.STOP_FMCALLS) break;
        }
    }

    /** Evolutionary expansion: a new child of node, mutated from or crossed over its fittest children. */
    private void evolveChild(TBETSNode node) {
        GameState s = node.state.copy();
        ArrayList<Action> g;
        if (m_rnd.nextDouble() < params.P_MUTATION)
            g = mutate(tournament(node).genome, s);
        else
            g = crossover(tournament(node).genome, tournament(node).genome, s);

        String k = TBETSNode.key(g);
        for (TBETSNode c : node.children) {
            if (TBETSNode.key(c.genome).equals(k)) {    // already a child: evaluate it again
                ensureState(c);
                simulateAndBackup(c);
                return;
            }
        }
        addAndSimulate(node, g, s);
    }

    /** Tournament selection (with replacement) among the top ELITE_FRACTION of node's children by fitness. */
    private TBETSNode tournament(TBETSNode node) {
        ArrayList<TBETSNode> pool = new ArrayList<>(node.children);
        pool.sort(Comparator.comparingDouble(this::fitness).reversed());
        int top = Math.max(1, (int) Math.ceil(params.ELITE_FRACTION * pool.size()));
        TBETSNode best = null;
        for (int i = 0; i < params.TOURNAMENT_SIZE; i++) {
            TBETSNode cand = pool.get(m_rnd.nextInt(top));
            if (best == null || fitness(cand) > fitness(best)) best = cand;
        }
        return best;
    }

    private void addAndSimulate(TBETSNode parent, ArrayList<Action> genome, GameState endState) {
        TBETSNode child = new TBETSNode(parent, genome);
        child.state = endState;
        child.mover = endState.isGameOver() ? -1 : endState.getActiveTribeID();
        parent.children.add(child);
        simulateAndBackup(child);
    }

    /** Simulation: ROLLOUT_TURNS rule-based turns from the node (kept as its ghosts), then the heuristic. */
    private void simulateAndBackup(TBETSNode node) {
        GameState s = node.state.copy();
        ArrayList<ArrayList<Action>> ghosts = new ArrayList<>();
        for (int t = 0; t < params.ROLLOUT_TURNS && !s.isGameOver(); t++)
            ghosts.add(biasedTurn(s));
        node.ghosts = ghosts;
        backup(node, evaluate(s));
    }

    private double evaluate(GameState s) {
        if (params.heuristic_method == params.SIMPLE_HEURISTIC)
            return heuristic.evaluateState(s);           // TribesSimpleHeuristic is single-state only
        return heuristic.evaluateState(rootState, s);
    }

    private void backup(TBETSNode node, double v) {
        minV = Math.min(minV, v);
        maxV = Math.max(maxV, v);
        for (TBETSNode n = node; n != null; n = n.parent) {
            n.visits++;
            n.totValue += v;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Genomes: building, repairing, mutating and crossing whole turns
    // ---------------------------------------------------------------------------------------------

    /** Rebuilds a node's state from its parent's, repairing its genome where it is no longer feasible. */
    private void ensureState(TBETSNode node) {
        if (node.state != null) return;
        ensureState(node.parent);
        GameState s = node.parent.state.copy();
        node.genome = repairTurn(node.genome, s);
        node.state = s;
        node.mover = s.isGameOver() ? -1 : s.getActiveTribeID();
    }

    /** Plays a biased turn on s (then END_TURN) and returns its actions. */
    private ArrayList<Action> biasedTurn(GameState s) {
        int mover = s.getActiveTribeID();
        ArrayList<Action> turn = new ArrayList<>();
        while (turn.size() < params.MAX_TURN_ACTIONS && inTurn(s, mover)) {
            Action a = biasedAction(s);
            if (a == null) break;
            advance(s, a);
            turn.add(a);
        }
        endTurn(s, mover);
        return turn;
    }

    /** Plays genome on s, replacing each infeasible action by a biased one (then END_TURN), as EMCTS repairs. */
    private ArrayList<Action> repairTurn(ArrayList<Action> genome, GameState s) {
        int mover = s.getActiveTribeID();
        ArrayList<Action> turn = new ArrayList<>();
        for (Action a : genome) {
            if (turn.size() >= params.MAX_TURN_ACTIONS || !inTurn(s, mover)) break;
            if (!playOrRepair(a, s, turn)) break;
        }
        endTurn(s, mover);
        return turn;
    }

    /** EMCTS-style mutation: one gene, at a random position of the genome or its closing END_TURN, becomes a
     *  uniformly random legal action (END_TURN cuts the turn there); the rest is kept and repaired. */
    private ArrayList<Action> mutate(ArrayList<Action> genome, GameState s) {
        int mover = s.getActiveTribeID();
        int pos = m_rnd.nextInt(genome.size() + 1);
        ArrayList<Action> turn = new ArrayList<>();
        for (int i = 0; i < pos && inTurn(s, mover); i++)
            if (!playOrRepair(genome.get(i), s, turn)) break;

        if (turn.size() < params.MAX_TURN_ACTIONS && inTurn(s, mover)) {
            ArrayList<Action> options = allGoodActions(s, m_rnd);
            Action r = options.isEmpty() ? null : options.get(m_rnd.nextInt(options.size()));
            if (r != null && r.getActionType() != Types.ACTION.END_TURN) {
                advance(s, r);
                turn.add(r);
                for (int i = pos + 1; i < genome.size(); i++) {
                    if (turn.size() >= params.MAX_TURN_ACTIONS || !inTurn(s, mover)) break;
                    if (!playOrRepair(genome.get(i), s, turn)) break;
                }
            }
        }
        endTurn(s, mover);
        return turn;
    }

    /** Uniform crossover by position (as RHEA in Tribes): each gene from a random parent, from the other
     *  if infeasible, else repaired with a biased action. A parent past its last action ends the turn. */
    private ArrayList<Action> crossover(ArrayList<Action> g1, ArrayList<Action> g2, GameState s) {
        int mover = s.getActiveTribeID();
        ArrayList<Action> turn = new ArrayList<>();
        for (int i = 0; turn.size() < params.MAX_TURN_ACTIONS && inTurn(s, mover); i++) {
            boolean firstP = m_rnd.nextBoolean();
            ArrayList<Action> from = firstP ? g1 : g2, other = firstP ? g2 : g1;
            if (i >= from.size()) break;                      // this parent ends its turn here
            Action a = from.get(i);
            if (!feasible(a, s)) {
                if (i >= other.size()) break;
                a = other.get(i);
            }
            if (!playOrRepair(a, s, turn)) break;
        }
        endTurn(s, mover);
        return turn;
    }

    /** Plays a if feasible, else a biased replacement; false if nothing can be played. */
    private boolean playOrRepair(Action a, GameState s, ArrayList<Action> turn) {
        if (a == null || a.getActionType() == Types.ACTION.END_TURN || !feasible(a, s)) {
            a = biasedAction(s);
            if (a == null) return false;
        }
        advance(s, a);
        turn.add(a);
        return true;
    }

    /** A non-END_TURN action: the rule-based choice with probability GREEDY_PROB, else uniformly random
     *  (Destroy and Disband excluded). Null when only END_TURN is left. */
    private Action biasedAction(GameState s) {
        ArrayList<Action> options = new ArrayList<>();
        for (Action a : allGoodActions(s, m_rnd))
            if (a.getActionType() != Types.ACTION.END_TURN) options.add(a);
        if (options.isEmpty()) return null;
        if (m_rnd.nextDouble() < params.GREEDY_PROB) {
            Action a;
            try {
                a = rulePolicy.act(s, null);
            } catch (RuntimeException e) {
                a = null;   // SimpleAgent.evalConvert indexes the allegiance matrix by unit id and can throw
            }
            if (a != null && a.getActionType() != Types.ACTION.END_TURN
                    && a.getActionType() != Types.ACTION.DESTROY && a.getActionType() != Types.ACTION.DISBAND)
                return a;
        }
        return options.get(m_rnd.nextInt(options.size()));
    }

    private boolean inTurn(GameState s, int mover) {
        return !s.isGameOver() && s.getActiveTribeID() == mover;
    }

    private void endTurn(GameState s, int mover) {
        if (inTurn(s, mover)) advance(s, endTurnAction(s));
    }

    private Action endTurnAction(GameState s) {
        for (Action a : s.getTribeActions())
            if (a.getActionType() == Types.ACTION.END_TURN) return a;
        return new EndTurn(s.getActiveTribeID());
    }

    private boolean feasible(Action a, GameState gs) {
        if (gs.isGameOver()) return false;
        if (a instanceof UnitAction) {
            Actor act = gs.getActor(((UnitAction) a).getUnitId());
            if (!(act instanceof Unit) || act.getTribeId() != gs.getActiveTribeID()) return false;
        } else if (a instanceof CityAction) {
            Actor act = gs.getActor(((CityAction) a).getCityId());
            if (!(act instanceof City) || act.getTribeId() != gs.getActiveTribeID()) return false;
        }
        try {
            return a.isFeasible(gs);
        } catch (Exception e) {
            return false;
        }
    }

    private void advance(GameState gs, Action a) {
        fmCallsCount++;
        fmCallsRun++;
        gs.advance(a, true);
    }
}
