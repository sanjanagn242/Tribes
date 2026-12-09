package players.actor_critic_gae_mcts;

import core.actions.Action;
import core.game.GameState;
import players.Agent;
import players.actor_critic_gae.Features;
import utils.ElapsedCpuTimer;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * The trained GAE actor-critic + MCTS as a Tribes player, for Run (play.json / tournament.json: "AC-GAE-MCTS").
 * Each act() is one decision. With params.USE_SEARCH (default) the Python MCTS (python/serve.py, loading
 * params.MODEL_PATH) searches from this state, simulating steps with SearchModel here in Java, and the action is the
 * most visited one (params.GREEDY) or sampled from the visit shares. Without search it is pi(.|s) from the actor,
 * exactly like ACGAE. The search has no root noise at play time.
 *
 * Inside the search the other tribes are played by the fixed opponent the checkpoint was trained against
 * (python/config.yaml opponent: random | osla). Training doesn't go through this class: python/train.py plays games
 * through EnvServer.
 */
public class ActorCriticGAEMCTSPlayer extends Agent {

    private final Random rnd;
    private final ActorCriticGAEMCTSParams params;
    private PythonSearchPolicy policy;
    private Features features;
    private SearchModel search;

    public ActorCriticGAEMCTSPlayer(long seed, ActorCriticGAEMCTSParams params) {
        super(seed);
        this.rnd = new Random(seed);
        this.params = params;
    }

    @Override
    public Action act(GameState gs, ElapsedCpuTimer ect) {
        ArrayList<Action> actions = gs.getAllAvailableActions();
        if (actions.size() == 1) return actions.get(0);   // nothing to decide (usually END_TURN)
        try {
            if (policy == null) start(gs.getTribes().length);
            search.setRoot(gs, playerID);
            double[] probs = policy.decide(features.encode(gs, actions, playerID), params.USE_SEARCH, params.SIMS, search);
            search.clear();
            return actions.get(params.GREEDY ? argmax(probs) : sample(probs));
        } catch (IOException e) {
            throw new RuntimeException("AC-GAE-MCTS: Python search failed", e);
        }
    }

    /**
     * One Python server per checkpoint per JVM, shared by every ActorCriticGAEMCTSPlayer. Run/Tournament create a new player for
     * every game, and the server (a JAX process) is only closed by a shutdown hook, so starting one per player leaked a
     * process per game until the job ran out of memory. Sharing is safe: decide() is synchronized and carries the
     * caller's own SearchModel for the whole conversation, and the Python MCTS builds a fresh tree every decision.
     */
    private static final Map<String, PythonSearchPolicy> SERVERS = new HashMap<>();

    private static synchronized PythonSearchPolicy server(String checkpoint) throws IOException {
        PythonSearchPolicy p = SERVERS.get(checkpoint);
        if (p == null) {
            p = new PythonSearchPolicy(checkpoint);
            SERVERS.put(checkpoint, p);
        }
        return p;
    }

    private void start(int numTribes) throws IOException {
        if (params.MODEL_PATH == null)
            throw new IllegalStateException("AC-GAE-MCTS needs a checkpoint: -Dtribes.acgaemcts.model=<run dir>/latest.pkl");
        policy = server(params.MODEL_PATH);
        features = Features.forTribes(numTribes);
        if (features.obsDim != policy.obsDim || features.actDim != policy.actDim)
            throw new IllegalStateException("checkpoint was trained on a " + policy.boardSize + "x" + policy.boardSize
                    + " board; this game is " + features.boardSize + "x" + features.boardSize);
        search = new SearchModel(features, policy.opponent, rnd.nextLong());
    }

    /** First maximum, like np.argmax. */
    static int argmax(double[] p) {
        int best = 0;
        for (int j = 1; j < p.length; j++) if (p[j] > p[best]) best = j;
        return best;
    }

    private int sample(double[] p) {
        double u = rnd.nextDouble(), c = 0.0;
        for (int j = 0; j < p.length; j++) {
            c += p[j];
            if (u < c) return j;
        }
        return p.length - 1;
    }

    @Override
    public Agent copy() {
        return null;
    }
}
