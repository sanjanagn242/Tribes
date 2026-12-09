package players.actor_critic_gae;

import core.Constants;
import core.Types;
import core.actions.Action;
import core.game.Game;
import core.game.GameState;
import players.Agent;
import players.RandomAgent;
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
 *   reset(seed, seat)  new game: the agent sits in `seat` (-1 = random) and the opponent (opponent=RANDOM:
 *                      players.RandomAgent, opponent=OSLA: players.osla.OneStepLookAheadAgent,
 *                      opponent=MIXED: one of the two, 50/50, drawn per game) in the other; returns the first state where the agent is to move.
 *                      A random level the engine can't set up is replaced by another one (see initGame).
 *   step(action)       plays the agent's action (an index into the legal actions it was sent), then
 *                      everything up to the agent's next decision, including the opponent's whole turn
 *                      if the action ended the agent's turn; returns that state, or the end of the game
 *
 * Every state sent is one where the agent is to move: obs(s) and one feature row per legal action
 * (see Features). The reward is 0 until the game ends, then +1 win / -1 loss / 0 otherwise.
 *
 * Tribes' own Game loop runs the game (in a separate thread) through the forward model, just as Play
 * and Tournament do. The agent's seat is a BridgePlayer whose act() hands the state to Python and waits
 * for the chosen index. (GameState.advance() alone can't run a full game: it never increments the
 * tick, which only Game can do, so turn limits and per-turn income would break.)
 *
 * Protocol on stdin/stdout, big-endian (python/tribes_io.py):
 *   startup   -> int MAGIC, int obsDim, int actDim, int boardSize
 *   RESET     <- int 1, long seed, int seat      -> response
 *   STEP      <- int 2, int action               -> response
 *   SCORES    <- int 3                           -> int agentId (the agent's player id; -1 in self-play or before any
 *                                                   game has ended), int n, n x int final score (by player id) of the
 *                                                   last game that ended (Game.getScores(), as Tournament reports them)
 *   RESULT    <- int 4                           -> int agentId, int finalTick, int maxTurns, int earlyEnd (1 = the game
 *                                                   ended before the turn limit: a tribe was eliminated / a capital
 *                                                   win), int n, n x int final score: the last game that ended
 *   QUIT      <- int 0
 *   response  =  int done (0/1), double reward, int seat, and if not done: Features.Encoded.write
 *
 * Arguments (KEY=VALUE): tribes=XIN_XI,IMPERIUS  game_mode=SCORE  level_seed=-1 (random level per game)
 *                        opponent=RANDOM|OSLA|MIXED, or any other Run.PlayerType (MCTS, RHEA, ...), set up as Tournament
 *                        does with slurm/tournament_eval.json (Search Depth 20, Force End false, Rollouts false,
 *                        Population Size 1); those are for post-hoc evaluation, not for training
 */
public final class EnvServer {

    static final int MAGIC = 0x41434745;   // "ACGE"
    static final int OP_QUIT = 0, OP_RESET = 1, OP_STEP = 2, OP_SCORES = 3, OP_RESULT = 4;
    /** Final scores (by player id) and the agent's player id of the last game that ended, for OP_SCORES. Written by the
     *  game thread before it hands the end of the game to the main thread (the queue makes them visible there). */
    private static volatile int[] lastScores = null;
    private static volatile int lastAgentId = -1;
    /** Final tick of the last game that ended, for OP_RESULT. */
    private static volatile int lastTick = -1;

    /** What the game thread hands to the main thread: a decision of the agent, or the end of the game. */
    private static final class Msg {
        final Features.Encoded decision;   // null when done
        final double reward;
        final Throwable error;

        Msg(Features.Encoded decision, double reward, Throwable error) {
            this.decision = decision; this.reward = reward; this.error = error;
        }
    }

    /** The agent's seat: sends each state to Python (through the main thread) and plays the index it gets back. */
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
                toMain.put(new Msg(features.encode(gs, actions, playerID), 0.0, null));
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

    /** The agent in the opponent's seat (made anew for each game). OSLA is set up exactly as Run.getAgent does it ("OSLA" in tournament.json). */
    public static Agent makeOpponent(String name, long seed) {
        switch (name.trim().toUpperCase(Locale.ROOT)) {
            case "RANDOM":
                return new RandomAgent(seed);
            case "OSLA":
                OSLAParams oslaParams = new OSLAParams();
                oslaParams.stop_type = oslaParams.STOP_FMCALLS;
                oslaParams.heuristic_method = oslaParams.DIFF_HEURISTIC;
                return new OneStepLookAheadAgent(seed, oslaParams);
            case "MIXED":
                // A fresh opponent is made for every game: a fair coin (seeded, so reproducible) picks RANDOM or OSLA.
                return makeOpponent(new Random(seed).nextBoolean() ? "RANDOM" : "OSLA", seed);
            default:
                // Any other Run.PlayerType (MCTS, RHEA, ...), with Tournament's settings from slurm/tournament_eval.json.
                // Run is in the default package, which a named package can't import: reach it by reflection.
                try {
                    Class<?> run = Class.forName("Run");
                    @SuppressWarnings({"unchecked", "rawtypes"})
                    Class<Enum> typeClass = (Class<Enum>) Class.forName("Run$PlayerType");
                    Object type;
                    try {
                        type = Enum.valueOf(typeClass, name.trim().toUpperCase(Locale.ROOT));
                    } catch (IllegalArgumentException e) {
                        throw new IllegalArgumentException("unknown opponent '" + name + "'; known: RANDOM, OSLA, MIXED, or a Run.PlayerType");
                    }
                    // Run itself isn't public: open its members up before use.
                    java.lang.reflect.Field f;
                    f = run.getField("MAX_LENGTH"); f.setAccessible(true); f.setInt(null, 20);
                    f = run.getField("FORCE_TURN_END"); f.setAccessible(true); f.setBoolean(null, false);
                    f = run.getField("MCTS_ROLLOUTS"); f.setAccessible(true); f.setBoolean(null, false);
                    f = run.getField("POP_SIZE"); f.setAccessible(true); f.setInt(null, 1);
                    java.lang.reflect.Method get = run.getMethod("getAgent", typeClass, long.class);
                    get.setAccessible(true);
                    Agent a = (Agent) get.invoke(null, type, seed);
                    if (a == null) throw new IllegalArgumentException("opponent '" + name + "' can't be built here");
                    return a;
                } catch (ReflectiveOperationException e) {
                    throw new IllegalStateException("can't build opponent '" + name + "' through Run.getAgent", e);
                }
        }
    }

    /** Replacement levels tried when a random level can't be set up, before giving up. */
    static final int MAX_LEVEL_RETRIES = 20;

    /**
     * Game.init on the game's level. Rarely (about one game in a million) the level generator produces a board the
     * engine can't set up, and Game.init throws (seen: ArrayIndexOutOfBoundsException in Board.copy, a board holding
     * one tribe instead of two). With random levels (level_seed=-1) the level is then replaced by another random one,
     * drawn from a generator of its own so that every other game keeps exactly its old level, seats and opponents.
     * A fixed level_seed is the user's choice: it is not replaced, the error is raised.
     */
    static Game initGame(ArrayList<Agent> players, long levelSeed, long engineSeed, long gameSeed, ActorCriticGAEParams p) {
        Random replacements = null;
        for (int attempt = 0; ; attempt++) {
            try {
                Game game = new Game();
                game.init(players, levelSeed, p.TRIBES, engineSeed, p.GAME_MODE);
                return game;
            } catch (RuntimeException e) {
                if (p.LEVEL_SEED >= 0)
                    throw new IllegalStateException("level_seed=" + levelSeed + " can't be set up by the engine", e);
                if (attempt >= MAX_LEVEL_RETRIES)
                    throw new IllegalStateException("game seed " + gameSeed + ": " + (attempt + 1)
                            + " random levels in a row could not be set up", e);
                if (replacements == null) replacements = new Random(gameSeed ^ 0x5DEECE66DL);
                long next = replacements.nextInt(Integer.MAX_VALUE);
                System.err.println("EnvServer: game seed " + gameSeed + ": level " + levelSeed + " could not be set up ("
                        + e + "); using level " + next + " instead");
                levelSeed = next;
            }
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
            if (op == OP_RESULT) {   // like SCORES, plus how the game ended
                int[] sc = lastScores;
                out.writeInt(sc == null ? -1 : lastAgentId);
                out.writeInt(sc == null ? -1 : lastTick);
                out.writeInt(p.GAME_MODE.getMaxTurns());
                out.writeInt(sc != null && lastTick <= p.GAME_MODE.getMaxTurns() ? 1 : 0);
                out.writeInt(sc == null ? 0 : sc.length);
                if (sc != null) for (int v : sc) out.writeInt(v);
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
                lastScores = null;

                Random r = new Random(seed);
                seat = wantSeat >= 0 ? wantSeat : r.nextInt(p.TRIBES.length);
                long levelSeed = p.LEVEL_SEED >= 0 ? p.LEVEL_SEED : r.nextInt(Integer.MAX_VALUE);
                long engineSeed = r.nextLong();
                ArrayList<Agent> players = new ArrayList<>();
                BridgePlayer bridge = new BridgePlayer(r.nextLong(), features, toMain, toGame);
                for (int i = 0; i < p.TRIBES.length; i++)
                    players.add(i == seat ? bridge : makeOpponent(p.OPPONENT, r.nextLong()));

                // Set the game up here, before its thread starts: no agent has acted yet, so a level the engine can't
                // set up can be replaced without Python noticing.
                Game game = initGame(players, levelSeed, engineSeed, seed, p);

                gameThread = new Thread(() -> {
                    try {
                        game.run(null, null);
                        Types.RESULT res = game.getWinnerStatus()[bridge.getPlayerID()];
                        double outcome = res == Types.RESULT.WIN ? 1.0 : res == Types.RESULT.LOSS ? -1.0 : 0.0;
                        lastAgentId = bridge.getPlayerID();
                        lastTick = game.getTick();
                        lastScores = game.getScores();
                        toMain.put(new Msg(null, outcome, null));
                    } catch (Throwable t) {
                        toMain.add(new Msg(null, 0.0, t));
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
