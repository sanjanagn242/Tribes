package players.actor_critic_gae_mcts;

import core.Types;
import core.actions.Action;
import core.actions.tribeactions.EndTurn;
import core.game.GameState;
import core.game.SearchHooks;
import players.Agent;
import players.actor_critic_gae.EnvServer;
import players.actor_critic_gae.Features;
import utils.ElapsedCpuTimer;

import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * The forward model behind the Python MCTS (python/mcts.py), the Tribes counterpart of game.step + the opponent's
 * reply in tic-tac-toe's mcts.py. It keeps the game states of the search tree in Java, by node id:
 *
 *   setRoot(gs, agent)   node 0 = a copy of the state the agent has to decide in (clears the previous tree)
 *   step(node, a)        copies node's state, plays the agent's legal action a there and then everything up to the
 *                        agent's next decision: the rest of its turn is forced to end when only END_TURN is left
 *                        (as Game does), and every other tribe's whole turn is played by its opponent model.
 *                        The result is stored as a new node; returns its id, done, the agent's reward (+1 win /
 *                        -1 loss / 0, only when done), whether an opponent moved (i.e. the step was stochastic),
 *                        and, if not done, the encoded decision (obs + one row per legal action).
 *
 * The opponent model is a regular Tribes agent (EnvServer.makeOpponent: RANDOM or OSLA), so the search plans against
 * the same kind of player the agent trains against, as in tic-tac-toe where the replies come from the opponent's own
 * move function. Every value is from the agent's point of view.
 *
 * GameState.advance() doesn't increase the tick (only Game does, after a full round); this class does it through
 * SearchHooks when a round ends, so simulated turns collect income and the turn limit can end a simulated game.
 */
public final class SearchModel {

    /** An opponent turn longer than this is cut short with END_TURN (safety net; never reached in normal play). */
    static final int MAX_OPPONENT_ACTIONS = 2000;

    private final Features features;
    private final String opponentName;
    private final Random rnd;
    private final List<GameState> nodes = new ArrayList<>();
    private Agent[] opponents;          // by tribe id; null at the agent's own seat
    private int agentId = -1;

    public SearchModel(Features features, String opponentName, long seed) {
        this.features = features;
        this.opponentName = opponentName;
        this.rnd = new Random(seed);
        EnvServer.makeOpponent(opponentName, 0);   // fail now on a bad name
    }

    /** The result of step(): the new node and what happened. */
    public static final class Step {
        public final int node;
        public final boolean done;
        public final double reward;
        public final boolean opponentMoved;
        public final Features.Encoded decision;   // null when done

        Step(int node, boolean done, double reward, boolean opponentMoved, Features.Encoded decision) {
            this.node = node; this.done = done; this.reward = reward;
            this.opponentMoved = opponentMoved; this.decision = decision;
        }

        /** int node, int done, double reward, int opponentMoved, then the decision if not done (python/tribes_io.read_step). */
        public void write(DataOutputStream out) throws IOException {
            out.writeInt(node);
            out.writeInt(done ? 1 : 0);
            out.writeDouble(reward);
            out.writeInt(opponentMoved ? 1 : 0);
            if (!done) decision.write(out);
        }
    }

    /** Starts a new tree at a copy of gs (agent `agent` to move); returns the root's node id (0). */
    public int setRoot(GameState gs, int agent) {
        if (gs.getActiveTribeID() != agent)
            throw new IllegalStateException("root: tribe " + gs.getActiveTribeID() + " is to move, not the agent " + agent);
        nodes.clear();
        int n = gs.getTribes().length;
        if (opponents == null || opponents.length != n || agentId != agent) {
            agentId = agent;
            opponents = new Agent[n];
            ArrayList<Integer> ids = new ArrayList<>();
            for (int i = 0; i < n; i++) ids.add(i);
            for (int i = 0; i < n; i++) {
                if (i == agent) continue;
                opponents[i] = EnvServer.makeOpponent(opponentName, rnd.nextLong());
                opponents[i].setPlayerIDs(i, ids);
            }
        }
        nodes.add(gs.copy());
        return 0;
    }

    public void clear() {
        nodes.clear();
    }

    public int size() {
        return nodes.size();
    }

    /** The stored state of a node (not a copy: don't modify it). For debugging and tests. */
    GameState state(int node) {
        return nodes.get(node);
    }

    public Step step(int node, int action) {
        if (node < 0 || node >= nodes.size()) throw new IllegalArgumentException("unknown search node " + node);
        GameState gs = nodes.get(node).copy();
        if (gs.isGameOver() || gs.getActiveTribeID() != agentId)
            throw new IllegalStateException("search node " + node + " is not an agent decision");
        ArrayList<Action> actions = gs.getAllAvailableActions();
        if (action < 0 || action >= actions.size())
            throw new IllegalArgumentException("action " + action + " out of range: " + actions.size() + " legal actions");

        // The agent's action; if it leaves only END_TURN, Game would end the turn without asking: so do we.
        Action a = actions.get(action);
        play(gs, a);
        if (!over(gs) && gs.getActiveTribeID() == agentId && a.getActionType() != Types.ACTION.END_TURN && onlyEndTurn(gs))
            play(gs, new EndTurn(agentId));

        // Every other tribe's turn, played by its opponent model, until the agent is to move again.
        boolean opponentMoved = false;
        int count = 0;
        while (!over(gs) && gs.getActiveTribeID() != agentId) {
            opponentMoved = true;
            int tribe = gs.getActiveTribeID();
            ArrayList<Action> acts = gs.getAllAvailableActions();
            Action o;
            if (acts.isEmpty() || ++count > MAX_OPPONENT_ACTIONS) o = new EndTurn(tribe);
            else o = opponents[tribe].act(gs, new ElapsedCpuTimer());   // RandomAgent and OSLA don't modify gs
            if (o == null) o = new EndTurn(tribe);
            play(gs, o);
            if (o.getActionType() == Types.ACTION.END_TURN) count = 0;
            else if (!over(gs) && gs.getActiveTribeID() == tribe && onlyEndTurn(gs)) {
                play(gs, new EndTurn(tribe));
                count = 0;
            }
        }

        boolean done = over(gs);
        double reward = 0.0;
        Features.Encoded decision = null;
        if (done) {
            Types.RESULT res = gs.getTribe(agentId).getWinner();
            reward = res == Types.RESULT.WIN ? 1.0 : res == Types.RESULT.LOSS ? -1.0 : 0.0;
        } else {
            decision = features.encode(gs, gs.getAllAvailableActions(), agentId);
        }
        nodes.add(gs);
        return new Step(nodes.size() - 1, done, reward, opponentMoved, decision);
    }

    /** Game over, or the agent has been eliminated (with more than two tribes the others could play on). */
    private boolean over(GameState gs) {
        return gs.isGameOver() || gs.getTribe(agentId).getWinner() == Types.RESULT.LOSS;
    }

    /** True when END_TURN is the only legal action (Game's existAvailableActions() == false). */
    private static boolean onlyEndTurn(GameState gs) {
        ArrayList<Action> acts = gs.getAllAvailableActions();
        return acts.size() == 1 && acts.get(0).getActionType() == Types.ACTION.END_TURN;
    }

    /**
     * gs.advance(a), plus the tick increase Game does once every tribe has played: when a feasible END_TURN hands the
     * turn to a tribe with a lower or equal id (the next round), the tick goes up first, so that gameOver() and the
     * next tribe's initTurn() see the new round, as they do in Game.
     */
    private static void play(GameState gs, Action a) {
        if (a.getActionType() == Types.ACTION.END_TURN && a.isFeasible(gs) && endsRound(gs))
            SearchHooks.incTick(gs);
        gs.advance(a, true);
    }

    /** True when the active tribe is the last one still playing in this round. */
    private static boolean endsRound(GameState gs) {
        int cur = gs.getActiveTribeID(), n = gs.getTribes().length, next = cur;
        do {
            next = (next + 1) % n;
        } while (next != cur && gs.getTribe(next).getWinner() == Types.RESULT.LOSS);
        return next <= cur;
    }
}
