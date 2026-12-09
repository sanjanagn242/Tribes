package players.actor_critic_gae_self_play;

import core.Constants;
import core.Types;
import core.actions.Action;
import core.game.Game;
import core.game.GameState;
import players.Agent;
import players.RandomAgent;
import players.mcts.MCTSParams;
import players.mcts.MCTSPlayer;
import players.osla.OSLAParams;
import players.osla.OneStepLookAheadAgent;
import utils.ElapsedCpuTimer;

import java.io.*;
import java.util.ArrayList;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.LinkedBlockingQueue;

/**
 * Tribes as an environment for the Python trainer (python/tribes_env.py starts this as a subprocess).
 * It plays the role of env_step in tic-tac-toe's rollout.py:
 *
 *   reset(seed, seat, selfPlay)
 *       selfPlay = 0: the agent sits in `seat` (-1 = random) and the fixed opponent (opponent=RANDOM:
 *                     players.RandomAgent, opponent=OSLA: players.osla.OneStepLookAheadAgent, opponent=MCTS:
 *                     players.mcts.MCTSPlayer, opponent=MIXED: RANDOM or OSLA, 50/50, drawn per game,
 *                     opponent=ACGAE:<checkpoint.pkl>: that players.actor_critic_gae checkpoint, greedy, as "ACGAE:<name>"
 *                     plays in tournament.json) in the other. Used for the periodic eval.
 *       selfPlay = 1: EVERY seat is the agent (a BridgePlayer): Python plays both sides of the game with the
 *                     same policy. `seat` is ignored. Used for training.
 *       Returns the first decision of a Python-controlled seat.
 *   step(action)       plays the action (an index into the legal actions just sent) for the seat that was
 *                      to move, then everything up to the next decision of a Python-controlled seat (in a
 *                      fixed-opponent game: the opponent's whole turn, if the action ended the agent's turn);
 *                      returns that decision, or the end of the game
 *
 * Every state sent is one where a Python-controlled seat is to move, tagged with that seat: obs(s) and one
 * feature row per legal action (see Features), from that seat's point of view. At the end of the game the
 * outcome of every seat is sent: +1 win / -1 loss / 0 otherwise.
 *
 * Tribes' own Game loop runs the game (in a separate thread) through the forward model, just as Play
 * and Tournament do. The agent's seat is a BridgePlayer whose act() hands the state to Python and waits
 * for the chosen index. (GameState.advance() alone can't run a full game: it never increments the
 * tick, which only Game can do, so turn limits and per-turn income would break.)
 *
 * Protocol on stdin/stdout, big-endian (python/tribes_io.py):
 *   startup   -> int MAGIC, int obsDim, int actDim, int boardSize
 *   RESET     <- int 1, long seed, int seat, int selfPlay (0/1)   -> response
 *   STEP      <- int 2, int action                                -> response
 *   SCORES    <- int 3                           -> int agentId (the agent's player id; -1 in self-play or before any
 *                                                   game has ended), int n, n x int final score (by player id) of the
 *                                                   last game that ended (Game.getScores(), as Tournament reports them)
 *   QUIT      <- int 0
 *   response  =  int done (0/1), then
 *                  not done: int seat (to move), Features.Encoded.write
 *                  done:     int agentSeat (the agent's player id; -1 in self-play), int nSeats, nSeats x double outcome (by player id)
 *
 * Arguments (KEY=VALUE): tribes=XIN_XI,IMPERIUS  game_mode=SCORE  level_seed=-1 (random level per game)
 *                        opponent=RANDOM|OSLA|MCTS|MIXED|ACGAE:<checkpoint.pkl>
 */
public final class EnvServer {

    static final int MAGIC = 0x41434745;   // "ACGE"
    static final int OP_QUIT = 0, OP_RESET = 1, OP_STEP = 2, OP_SCORES = 3;
    /** Final scores (by player id) and the agent's player id of the last game that ended, for OP_SCORES. Written by the
     *  game thread before it hands the end of the game to the main thread (the queue makes them visible there). */
    private static volatile int[] lastScores = null;
    private static volatile int lastAgentId = -1;

    /** What the game thread hands to the main thread: a decision of the agent, or the end of the game. */
    private static final class Msg {
        final Features.Encoded decision;   // null when done
        final int seat;                    // the seat to move (decisions only)
        final double[] outcomes;           // by seat, when done
        final Throwable error;

        Msg(Features.Encoded decision, int seat, double[] outcomes, Throwable error) {
            this.decision = decision; this.seat = seat; this.outcomes = outcomes; this.error = error;
        }
    }

    /** A seat played by Python: sends each state (tagged with the seat) to Python through the main thread and plays
     *  the index it gets back. In self-play every seat is one of these; the game asks one seat at a time, so they
     *  can share the two queues. */
    private static final class BridgePlayer extends Agent {
        private final Features features;
        private final LinkedBlockingQueue<Msg> toMain;
        private final LinkedBlockingQueue<Integer> toGame;

        BridgePlayer(long seed, Features features, LinkedBlockingQueue<Msg> toMain, LinkedBlockingQueue<Integer> toGame) {
            super(seed);
            this.features = features; this.toMain = toMain; this.toGame = toGame;
        }

        @Override
        public Action act(GameState gs, ElapsedCpuTimer ect) {
            ArrayList<Action> actions = gs.getAllAvailableActions();
            try {
                toMain.put(new Msg(features.encode(gs, actions, playerID), playerID, null, null));
                int a = toGame.take();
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

    /** The agent in the opponent's seat (made anew for each game). OSLA and MCTS are set up exactly as Run.getAgent does
     *  it ("OSLA" / "MCTS" in tournament.json), MCTS with tournament.json's "Search Depth": 20, "Force End": false,
     *  "Rollouts": false. */
    public static Agent makeOpponent(String name, long seed) {
        if (name.trim().toUpperCase(Locale.ROOT).startsWith("ACGAE:")) {
            // A trained players.actor_critic_gae checkpoint, greedy (as "ACGAE:<name>" with "ACGAE Greedy": true).
            // Its policy is served by src/players/actor_critic_gae/python/serve.py (relative to the repo root, the
            // working directory) with $TRIBES_PYTHON; one server per checkpoint is shared by every game.
            players.actor_critic_gae.ActorCriticGAEParams acp = new players.actor_critic_gae.ActorCriticGAEParams();
            acp.MODEL_PATH = name.trim().substring("ACGAE:".length());
            acp.GREEDY = true;
            if (!new File(acp.MODEL_PATH).isFile())
                throw new IllegalArgumentException("opponent checkpoint not found: " + acp.MODEL_PATH);
            return new players.actor_critic_gae.ActorCriticGAEPlayer(seed, acp);
        }
        switch (name.trim().toUpperCase(Locale.ROOT)) {
            case "RANDOM":
                return new RandomAgent(seed);
            case "OSLA":
                OSLAParams oslaParams = new OSLAParams();
                oslaParams.stop_type = oslaParams.STOP_FMCALLS;
                oslaParams.heuristic_method = oslaParams.DIFF_HEURISTIC;
                return new OneStepLookAheadAgent(seed, oslaParams);
            case "MCTS":
                MCTSParams mctsParams = new MCTSParams();
                mctsParams.stop_type = mctsParams.STOP_FMCALLS;
                mctsParams.heuristic_method = mctsParams.DIFF_HEURISTIC;
                mctsParams.PRIORITIZE_ROOT = true;
                mctsParams.ROLLOUT_LENGTH = 20;                              // "Search Depth": 20
                mctsParams.FORCE_TURN_END = mctsParams.ROLLOUT_LENGTH + 1;   // "Force End": false
                mctsParams.ROLOUTS_ENABLED = false;                          // "Rollouts": false
                return new MCTSPlayer(seed, mctsParams);
            case "MIXED":
                // A fresh opponent is made for every game: a fair coin (seeded, so reproducible) picks RANDOM or OSLA.
                return makeOpponent(new Random(seed).nextBoolean() ? "RANDOM" : "OSLA", seed);
            default:
                throw new IllegalArgumentException("unknown opponent '" + name + "'; known: RANDOM, OSLA, MCTS, MIXED, ACGAE:<checkpoint.pkl>");
        }
    }

    public static void main(String[] args) throws Exception {
        ActorCriticGAEParams p = new ActorCriticGAEParams();
        for (String a : args) {
            int eq = a.indexOf('=');
            if (eq <= 0) throw new IllegalArgumentException("arguments are KEY=VALUE, got '" + a + "'");
            p.set(a.substring(0, eq).trim(), a.substring(eq + 1));
        }
        makeOpponent(p.OPPONENT, 0);   // fail at startup, not at the first reset, on a bad name

        // stdout carries the protocol; the game's own prints (final ranking etc.) go nowhere.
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
        out.writeInt(MAGIC);
        out.writeInt(features.obsDim);
        out.writeInt(features.actDim);
        out.writeInt(features.boardSize);
        out.flush();

        LinkedBlockingQueue<Msg> toMain = new LinkedBlockingQueue<>();
        LinkedBlockingQueue<Integer> toGame = new LinkedBlockingQueue<>();
        Thread gameThread = null;
        int seat = -1;

        while (true) {
            int op;
            try { op = in.readInt(); } catch (EOFException e) { break; }
            if (op == OP_QUIT) break;

            if (op == OP_SCORES) {   // final scores of the last finished game; answered at once, no game step
                int[] sc = lastScores;
                out.writeInt(sc == null ? -1 : lastAgentId);
                out.writeInt(sc == null ? 0 : sc.length);
                if (sc != null) for (int v : sc) out.writeInt(v);
                out.flush();
                continue;
            }

            if (op == OP_RESET) {
                long seed = in.readLong();
                int wantSeat = in.readInt();
                boolean selfPlay = in.readInt() != 0;
                if (gameThread != null && gameThread.isAlive())
                    throw new IllegalStateException("reset while a game is still running; play every game to the end");
                toMain.clear();
                toGame.clear();
                lastScores = null;

                Random r = new Random(seed);
                seat = wantSeat >= 0 ? wantSeat : r.nextInt(p.TRIBES.length);
                long levelSeed = p.LEVEL_SEED >= 0 ? p.LEVEL_SEED : r.nextInt(Integer.MAX_VALUE);
                long engineSeed = r.nextLong();
                ArrayList<Agent> players = new ArrayList<>();
                for (int i = 0; i < p.TRIBES.length; i++) {
                    long agentSeed = r.nextLong();
                    players.add(selfPlay || i == seat ? new BridgePlayer(agentSeed, features, toMain, toGame)
                                                      : makeOpponent(p.OPPONENT, agentSeed));
                }

                // Some generated levels crash the engine during init (e.g. Board.copy
                // indexing a missing tribe). Skip such a level and draw another one.
                Game game = null;
                Random retry = new Random(levelSeed);
                long lvl = levelSeed;
                for (int attempt = 0; game == null; attempt++) {
                    try {
                        Game g = new Game();
                        g.init(players, lvl, p.TRIBES, engineSeed, p.GAME_MODE);
                        game = g;
                    } catch (RuntimeException e) {
                        if (p.LEVEL_SEED >= 0 || attempt >= 20) throw e;
                        System.err.println("EnvServer: level seed " + lvl + " failed to init (" + e + "), trying another");
                        lvl = retry.nextInt(Integer.MAX_VALUE);
                    }
                }
                final Game theGame = game;
                // The engine numbers players by the level's tribe order, not by their place in `players`, so the
                // agent's player id (which indexes getWinnerStatus) is not always the seat it asked for.
                if (!selfPlay) seat = players.get(seat).getPlayerID();
                if (selfPlay) seat = -1;
                final int agentId = seat;

                gameThread = new Thread(() -> {
                    try {
                        theGame.run(null, null);
                        Types.RESULT[] res = theGame.getWinnerStatus();   // indexed by player id = seat
                        double[] outcomes = new double[res.length];
                        for (int i = 0; i < res.length; i++)
                            outcomes[i] = res[i] == Types.RESULT.WIN ? 1.0 : res[i] == Types.RESULT.LOSS ? -1.0 : 0.0;
                        lastAgentId = agentId;
                        lastScores = theGame.getScores();
                        toMain.put(new Msg(null, -1, outcomes, null));
                    } catch (Throwable t) {
                        toMain.add(new Msg(null, -1, null, t));
                    }
                }, "tribes-game");
                gameThread.setDaemon(true);
                gameThread.start();

            } else if (op == OP_STEP) {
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
            if (m.decision != null) {
                out.writeInt(0);
                out.writeInt(m.seat);
                m.decision.write(out);
            } else {
                out.writeInt(1);
                out.writeInt(seat);
                out.writeInt(m.outcomes.length);
                for (double o : m.outcomes) out.writeDouble(o);
            }
            out.flush();
        }
        out.flush();
        System.exit(0);
    }
}
