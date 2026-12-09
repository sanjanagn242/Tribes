package players.actor_critic_gae_mcts;

import core.Constants;
import core.Types;
import core.actions.Action;
import core.game.Game;
import core.game.GameState;
import players.Agent;
import players.actor_critic_gae.Features;
import utils.ElapsedCpuTimer;

import java.io.*;
import java.util.ArrayList;
import java.util.Random;
import java.util.concurrent.LinkedBlockingQueue;

import static players.actor_critic_gae.EnvServer.makeOpponent;

/**
 * Tribes as an environment for the Python trainer (python/tribes_env.py starts this as a subprocess): the
 * actor_critic_gae EnvServer (reset / step against a fixed opponent, see its header) plus a forward model for the
 * agent's MCTS, which python/mcts.py drives while the agent is deciding:
 *
 *   root()               node 0 = the state the agent is deciding in now (starts a new search tree)
 *   sim_step(node, a)    a's outcome from that node, up to the agent's next decision (see SearchModel)
 *
 * Search nodes live here, in Java (SearchModel); Python only holds their ids. Inside the search the other tribe is
 * played by the same fixed opponent as in the real games (opponent=RANDOM|OSLA), like tic-tac-toe's MCTS sampling the
 * opponent's replies from the opponent's own move function.
 *
 * Protocol on stdin/stdout, big-endian (python/tribes_io.py):
 *   startup   -> int MAGIC, int obsDim, int actDim, int boardSize
 *   RESET     <- int 1, long seed, int seat      -> response
 *   STEP      <- int 2, int action               -> response
 *   ROOT      <- int 3                           -> int node              (only while the agent is deciding)
 *   SIM_STEP  <- int 4, int node, int action     -> SearchModel.Step.write
 *   QUIT      <- int 0
 *   response  =  int done (0/1), double reward, int seat, and if not done: Features.Encoded.write
 *
 * Arguments (KEY=VALUE): tribes=XIN_XI,IMPERIUS  game_mode=SCORE  level_seed=-1  opponent=RANDOM|OSLA
 */
public final class EnvServer {

    static final int MAGIC = 0x4143474D;   // "ACGM"
    static final int OP_QUIT = 0, OP_RESET = 1, OP_STEP = 2, OP_ROOT = 3, OP_SIM_STEP = 4;

    /** What the game thread hands to the main thread: a decision of the agent, or the end of the game. */
    private static final class Msg {
        final Features.Encoded decision;   // null when done
        final double reward;
        final Throwable error;

        Msg(Features.Encoded decision, double reward, Throwable error) {
            this.decision = decision; this.reward = reward; this.error = error;
        }
    }

    /**
     * The agent's seat: sends each state to Python (through the main thread) and plays the index it gets back.
     * While it waits, `current` is the state it was asked to decide in, which root() searches from.
     */
    private static final class BridgePlayer extends Agent {
        private final Features features;
        private final LinkedBlockingQueue<Msg> toMain;
        private final LinkedBlockingQueue<Integer> toGame;
        volatile GameState current;

        BridgePlayer(long seed, Features features, LinkedBlockingQueue<Msg> toMain, LinkedBlockingQueue<Integer> toGame) {
            super(seed);
            this.features = features; this.toMain = toMain; this.toGame = toGame;
        }

        @Override
        public Action act(GameState gs, ElapsedCpuTimer ect) {
            ArrayList<Action> actions = gs.getAllAvailableActions();
            try {
                current = gs;
                toMain.put(new Msg(features.encode(gs, actions, playerID), 0.0, null));
                int a = toGame.take();
                current = null;
                if (a < 0 || a >= actions.size())
                    throw new IllegalArgumentException("action " + a + " out of range: " + actions.size() + " legal actions");
                return actions.get(a);
            } catch (InterruptedException e) {
                throw new RuntimeException(e);
            }
        }

        @Override
        public Agent copy() { return null; }
    }

    public static void main(String[] args) throws Exception {
        ActorCriticGAEMCTSParams p = new ActorCriticGAEMCTSParams();
        for (String a : args) {
            int eq = a.indexOf('=');
            if (eq <= 0) throw new IllegalArgumentException("arguments are KEY=VALUE, got '" + a + "'");
            p.set(a.substring(0, eq).trim(), a.substring(eq + 1));
        }
        makeOpponent(p.OPPONENT, 0);   // fail at startup, not at the first reset, on a bad name

        // stdout carries the protocol; the game's own prints (final ranking, FM warnings etc.) go nowhere.
        DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(FileDescriptor.out)));
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(FileDescriptor.in)));
        System.setOut(new PrintStream(new OutputStream() {
            @Override public void write(int b) {}
            @Override public void write(byte[] b, int off, int len) {}
        }));
        Constants.VISUALS = false;
        Constants.VERBOSE = false;
        Constants.LOG_STATS = false;

        Features features = Features.forTribes(p.TRIBES.length);
        SearchModel search = new SearchModel(features, p.OPPONENT, 12345L);
        out.writeInt(MAGIC);
        out.writeInt(features.obsDim);
        out.writeInt(features.actDim);
        out.writeInt(features.boardSize);
        out.flush();

        LinkedBlockingQueue<Msg> toMain = new LinkedBlockingQueue<>();
        LinkedBlockingQueue<Integer> toGame = new LinkedBlockingQueue<>();
        Thread gameThread = null;
        BridgePlayer bridge = null;
        int seat = -1;

        while (true) {
            int op;
            try { op = in.readInt(); } catch (EOFException e) { break; }
            if (op == OP_QUIT) break;

            if (op == OP_ROOT) {
                // The game thread is blocked in bridge.act() (Python only searches between a response and its STEP),
                // so reading bridge.current from this thread is safe.
                GameState gs = bridge == null ? null : bridge.current;
                if (gs == null) throw new IllegalStateException("root: the agent isn't deciding (no game running?)");
                out.writeInt(search.setRoot(gs, bridge.getPlayerID()));
                out.flush();
                continue;
            }
            if (op == OP_SIM_STEP) {
                int node = in.readInt(), action = in.readInt();
                search.step(node, action).write(out);
                out.flush();
                continue;
            }

            if (op == OP_RESET) {
                long seed = in.readLong();
                int wantSeat = in.readInt();
                if (gameThread != null && gameThread.isAlive())
                    throw new IllegalStateException("reset while a game is still running; play every game to the end");
                toMain.clear();
                toGame.clear();
                search.clear();

                Random r = new Random(seed);
                seat = wantSeat >= 0 ? wantSeat : r.nextInt(p.TRIBES.length);
                long levelSeed = p.LEVEL_SEED >= 0 ? p.LEVEL_SEED : r.nextInt(Integer.MAX_VALUE);
                long engineSeed = r.nextLong();
                ArrayList<Agent> players = new ArrayList<>();
                BridgePlayer b = new BridgePlayer(r.nextLong(), features, toMain, toGame);
                bridge = b;
                for (int i = 0; i < p.TRIBES.length; i++)
                    players.add(i == seat ? b : makeOpponent(p.OPPONENT, r.nextLong()));

                gameThread = new Thread(() -> {
                    try {
                        Game game = new Game();
                        game.init(players, levelSeed, p.TRIBES, engineSeed, p.GAME_MODE);
                        game.run(null, null);
                        Types.RESULT res = game.getWinnerStatus()[b.getPlayerID()];
                        double outcome = res == Types.RESULT.WIN ? 1.0 : res == Types.RESULT.LOSS ? -1.0 : 0.0;
                        toMain.put(new Msg(null, outcome, null));
                    } catch (Throwable t) {
                        toMain.add(new Msg(null, 0.0, t));
                    }
                }, "tribes-game");
                gameThread.setDaemon(true);
                gameThread.start();

            } else if (op == OP_STEP) {
                search.clear();
                toGame.put(in.readInt());
            } else {
                throw new IllegalArgumentException("unknown op " + op);
            }

            Msg m = toMain.take();
            if (m.error != null) {
                m.error.printStackTrace();
                System.exit(1);
            }
            if (m.decision == null) gameThread.join();   // game over: its thread is just returning
            out.writeInt(m.decision == null ? 1 : 0);
            out.writeDouble(m.reward);
            out.writeInt(seat);
            if (m.decision != null) m.decision.write(out);
            out.flush();
        }
        out.flush();
        System.exit(0);
    }
}
