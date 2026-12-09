package players.actor_critic_gae_self_play;

import core.actions.Action;
import core.game.GameState;
import players.Agent;
import utils.ElapsedCpuTimer;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * The trained GAE actor-critic as a Tribes player, for Run (play.json / tournament.json: "ACGAE-SP").
 * Each act() is one decision: pi(.|s) from the Python actor (PythonPolicy, loading params.MODEL_PATH),
 * then argmax when params.GREEDY, else a sample.
 *
 * Training doesn't go through this class: python/train.py plays games through EnvServer.
 */
public class ActorCriticGAEPlayer extends Agent {

    private final Random rnd;
    private final ActorCriticGAEParams params;
    private PythonPolicy policy;
    private Features features;

    public ActorCriticGAEPlayer(long seed, ActorCriticGAEParams params) {
        super(seed);
        this.rnd = new Random(seed);
        this.params = params;
    }

    @Override
    public Action act(GameState gs, ElapsedCpuTimer ect) {
        ArrayList<Action> actions = gs.getAllAvailableActions();
        try {
            if (policy == null) start(gs.getTribes().length);
            double[] probs = policy.policy(features.encode(gs, actions, playerID));
            return actions.get(params.GREEDY ? argmax(probs) : sample(probs));
        } catch (IOException e) {
            throw new RuntimeException("ACGAE-SP: Python policy failed", e);
        }
    }

    /**
     * One Python server per checkpoint per JVM, shared by every ACGAEPlayer. Run/Tournament create a new player for
     * every game, and the server (a JAX process, ~450 MB) is only closed by a shutdown hook, so starting one per
     * player leaked a process per game until the job ran out of memory. PythonPolicy.policy() is synchronized.
     */
    private static final Map<String, PythonPolicy> SERVERS = new HashMap<>();

    private static synchronized PythonPolicy server(String checkpoint) throws IOException {
        PythonPolicy p = SERVERS.get(checkpoint);
        if (p == null) {
            p = new PythonPolicy(checkpoint);
            SERVERS.put(checkpoint, p);
        }
        return p;
    }

    private void start(int numTribes) throws IOException {
        if (params.MODEL_PATH == null)
            throw new IllegalStateException("ACGAE-SP needs a checkpoint: -Dtribes.acgaesp.model=<run dir>/latest.pkl");
        policy = server(params.MODEL_PATH);
        features = Features.forTribes(numTribes);
        if (features.obsDim != policy.obsDim || features.actDim != policy.actDim)
            throw new IllegalStateException("checkpoint was trained on a " + policy.boardSize + "x" + policy.boardSize
                    + " board; this game is " + features.boardSize + "x" + features.boardSize);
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
