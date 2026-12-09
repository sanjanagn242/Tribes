package players.heuristics;

import core.Types;
import core.game.GameState;
import players.actor_critic_gae.Features;

import java.io.*;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Evaluates a state with the critic U(s) of a trained actor-critic checkpoint instead of a hand-made heuristic.
 * Only the critic is used: the actor is never queried. Works with checkpoints from actor_critic_gae and from
 * actor_critic_gae_mcts (both save the critic as params["phi"] of the same MLP).
 *
 * The state is encoded from this player's point of view with actor_critic_gae.Features (as in training), and the
 * critic runs in Python (python/value_server.py) as a subprocess, one per checkpoint per JVM, shared by every player.
 * Terminal states are not sent to the critic: they score +1 (win), -1 (loss) or 0, the rewards the critic was
 * trained on.
 *
 * evaluateState(old, new) returns U(new): old is ignored, since it would only shift every value by the same amount.
 *
 * System properties: tribes.python (default $TRIBES_PYTHON or python3),
 *                    tribes.value.server (default src/players/heuristics/python/value_server.py).
 */
public class LearnedValueHeuristic implements StateHeuristic {

    private final int playerID;
    private final ValueServer server;
    private Features features;

    public LearnedValueHeuristic(int playerID, ArrayList<Integer> allIDs, String checkpoint) {
        if (checkpoint == null)
            throw new IllegalStateException("the learned value heuristic needs a checkpoint (value_model)");
        this.playerID = playerID;
        try {
            this.server = ValueServer.get(checkpoint);
        } catch (IOException e) {
            throw new RuntimeException("could not start the value server for " + checkpoint, e);
        }
    }

    @Override
    public double evaluateState(GameState gs) {
        Types.RESULT res = gs.getTribe(playerID).getWinner();
        if (res == Types.RESULT.WIN) return 1.0;
        if (res == Types.RESULT.LOSS) return -1.0;
        if (gs.isGameOver()) return 0.0;

        if (features == null) {
            features = Features.forTribes(gs.getTribes().length);
            if (features.obsDim != server.obsDim)
                throw new IllegalStateException("checkpoint was trained on a " + server.boardSize + "x" + server.boardSize
                        + " board; this game is " + features.boardSize + "x" + features.boardSize);
        }
        Features.Encoded enc = features.encode(gs, Collections.emptyList(), playerID);
        try {
            return server.value(enc);
        } catch (IOException e) {
            throw new RuntimeException("learned value heuristic: Python critic failed", e);
        }
    }

    @Override
    public double evaluateState(GameState oldState, GameState newState) {
        return evaluateState(newState);
    }

    /**
     * The critic in Python. Protocol on the subprocess's stdin/stdout, big-endian:
     *   startup  -> int MAGIC, int obsDim, int boardSize
     *   VALUE    <- int 1, obs (SparseVec.write)      -> float64 U(s)
     *   QUIT     <- int 0
     */
    static final class ValueServer {
        static final int MAGIC = 0x41434745;   // "ACGE", as actor_critic_gae.EnvServer and tribes_io.py
        private static final Map<String, ValueServer> SERVERS = new HashMap<>();

        static synchronized ValueServer get(String checkpoint) throws IOException {
            ValueServer s = SERVERS.get(checkpoint);
            if (s == null) {
                s = new ValueServer(checkpoint);
                SERVERS.put(checkpoint, s);
            }
            return s;
        }

        private final Process process;
        private final DataOutputStream toServer;
        private final DataInputStream fromServer;
        final int obsDim, boardSize;

        private ValueServer(String checkpoint) throws IOException {
            if (!new File(checkpoint).isFile()) throw new FileNotFoundException("checkpoint not found: " + checkpoint);
            String python = System.getProperty("tribes.python",
                    System.getenv("TRIBES_PYTHON") != null ? System.getenv("TRIBES_PYTHON") : "python3");
            String script = System.getProperty("tribes.value.server", "src/players/heuristics/python/value_server.py");
            if (!new File(script).isFile())
                throw new FileNotFoundException(script + " not found (run from the repo root or set -Dtribes.value.server=...)");

            List<String> cmd = new ArrayList<>();
            cmd.add(python); cmd.add(script); cmd.add(checkpoint);
            process = new ProcessBuilder(cmd).redirectError(ProcessBuilder.Redirect.INHERIT).start();
            toServer = new DataOutputStream(new BufferedOutputStream(process.getOutputStream()));
            fromServer = new DataInputStream(new BufferedInputStream(process.getInputStream()));
            if (fromServer.readInt() != MAGIC) throw new IOException("unexpected reply from " + script);
            obsDim = fromServer.readInt();
            boardSize = fromServer.readInt();
            Runtime.getRuntime().addShutdownHook(new Thread(this::close));
        }

        synchronized double value(Features.Encoded enc) throws IOException {
            toServer.writeInt(1);
            enc.obs.write(toServer);
            toServer.flush();
            return fromServer.readDouble();
        }

        synchronized void close() {
            try {
                toServer.writeInt(0);
                toServer.flush();
            } catch (IOException ignored) {
            }
            process.destroy();
        }
    }
}
