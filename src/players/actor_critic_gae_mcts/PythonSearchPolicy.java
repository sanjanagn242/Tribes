package players.actor_critic_gae_mcts;

import players.actor_critic_gae.Features;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * The trained actor-critic and its MCTS, running in Python (python/serve.py) as a subprocess; used by
 * ActorCriticGAEMCTSPlayer when it plays from Run (play.json / tournament.json). Training doesn't use this: there
 * Python drives the game through EnvServer.
 *
 * The search's forward model is Java's (SearchModel), so a decision is a conversation: Java sends the state, Python
 * runs its MCTS and asks Java for every simulated step, then answers with the distribution to pick from.
 *
 * Protocol on the subprocess's stdin/stdout, big-endian (python/tribes_io.py):
 *   startup   -> int MAGIC, int obsDim, int actDim, int boardSize, int len, len bytes (UTF-8): the opponent the
 *                checkpoint was trained against (RANDOM / OSLA), which the search models the other tribes as
 *   DECIDE    <- int 1, int useSearch, int sims (-1 = checkpoint's), Features.Encoded.write
 *                then, any number of times:  -> int 4, int node, int action   <- SearchModel.Step.write
 *                and finally:                -> int 9, int n, n x float64     (visit shares, or pi without search)
 *   QUIT      <- int 0
 *
 * System properties: tribes.python (default $TRIBES_PYTHON or python3),
 *                    tribes.acgaemcts.server (default src/players/actor_critic_gae_mcts/python/serve.py).
 */
public final class PythonSearchPolicy implements AutoCloseable {

    static final int OP_QUIT = 0, OP_DECIDE = 1, OP_SIM_STEP = 4, OP_RESULT = 9;

    private final Process process;
    private final DataOutputStream toServer;
    private final DataInputStream fromServer;
    public final int obsDim, actDim, boardSize;
    public final String opponent;

    public PythonSearchPolicy(String checkpoint) throws IOException {
        if (!new File(checkpoint).isFile()) throw new FileNotFoundException("checkpoint not found: " + checkpoint);
        String python = System.getProperty("tribes.python",
                System.getenv("TRIBES_PYTHON") != null ? System.getenv("TRIBES_PYTHON") : "python3");
        String server = System.getProperty("tribes.acgaemcts.server", "src/players/actor_critic_gae_mcts/python/serve.py");
        if (!new File(server).isFile())
            throw new FileNotFoundException(server + " not found (run from the repo root or set -Dtribes.acgaemcts.server=...)");

        List<String> cmd = new ArrayList<>();
        cmd.add(python); cmd.add(server); cmd.add(checkpoint);
        process = new ProcessBuilder(cmd).redirectError(ProcessBuilder.Redirect.INHERIT).start();
        toServer = new DataOutputStream(new BufferedOutputStream(process.getOutputStream()));
        fromServer = new DataInputStream(new BufferedInputStream(process.getInputStream()));
        if (fromServer.readInt() != EnvServer.MAGIC) throw new IOException("unexpected reply from " + server);
        obsDim = fromServer.readInt();
        actDim = fromServer.readInt();
        boardSize = fromServer.readInt();
        byte[] name = new byte[fromServer.readInt()];
        fromServer.readFully(name);
        opponent = new String(name, StandardCharsets.UTF_8);
        Runtime.getRuntime().addShutdownHook(new Thread(this::close));
    }

    /**
     * The distribution to pick an action from (over the legal actions, in the order they were encoded): MCTS visit
     * shares when useSearch, else pi(.|s). `search` must already hold the root (node 0 = this state).
     */
    public synchronized double[] decide(Features.Encoded enc, boolean useSearch, int sims, SearchModel search)
            throws IOException {
        toServer.writeInt(OP_DECIDE);
        toServer.writeInt(useSearch ? 1 : 0);
        toServer.writeInt(sims);
        enc.write(toServer);
        toServer.flush();
        while (true) {
            int op = fromServer.readInt();
            if (op == OP_SIM_STEP) {
                int node = fromServer.readInt(), action = fromServer.readInt();
                search.step(node, action).write(toServer);
                toServer.flush();
            } else if (op == OP_RESULT) {
                int n = fromServer.readInt();
                double[] probs = new double[n];
                for (int i = 0; i < n; i++) probs[i] = fromServer.readDouble();
                return probs;
            } else {
                throw new IOException("unexpected op " + op + " from serve.py");
            }
        }
    }

    @Override
    public synchronized void close() {
        try {
            toServer.writeInt(OP_QUIT);
            toServer.flush();
        } catch (IOException ignored) {
        }
        process.destroy();
    }
}
