import core.Types;
import core.game.Game;
import org.json.JSONArray;
import players.*;
import gui.GUI;
import gui.WindowInput;
import players.actor_critic_gae.ActorCriticGAEParams;
import players.actor_critic_gae.ActorCriticGAEPlayer;
import players.actor_critic_gae_mcts.ActorCriticGAEMCTSParams;
import players.actor_critic_gae_mcts.ActorCriticGAEMCTSPlayer;
import players.emcts.EMCTSAgent;
import players.emcts.EMCTSParams;
import players.tbets.TBETSAgent;
import players.tbets.TBETSParams;
import players.heuristics.PrunePortfolioHeuristic;
import players.mc.MCParams;
import players.mc.MonteCarloAgent;
import players.mcts.MCTSParams;
import players.mcts.MCTSPlayer;
import players.oep.OEPAgent;
import players.oep.OEPParams;
import players.osla.OSLAParams;
import players.osla.OneStepLookAheadAgent;
import players.portfolio.Portfolio;
import players.portfolio.SimplePortfolio;
import players.portfolioMCTS.PortfolioMCTSParams;
import players.portfolioMCTS.PortfolioMCTSPlayer;
import players.rhea.RHEAAgent;
import players.rhea.RHEAParams;

import static core.Constants.*;
import static core.Types.TRIBE.*;
import static core.Types.TRIBE.OUMAJI;

class Run {

    /**
     * Runs 1 game.
     * @param g - game to run
     * @param ki - Key controller
     * @param ac - Action controller
     */
    static void runGame(Game g, KeyController ki, ActionController ac) {
        WindowInput wi = null;
        GUI frame = null;
        if (VISUALS) {
            wi = new WindowInput();
            wi.windowClosed = false;
            frame = new GUI(g, "Tribes", ki, wi, ac, false);
            frame.addWindowListener(wi);
            frame.addKeyListener(ki);
        }

        g.run(frame, wi);
    }


    /**
     * Runs a game, no visuals nor human player
     * @param g - game to run
     */
    static void runGame(Game g) {
        g.run(null, null);
    }


    public enum PlayerType
    {
        DONOTHING,
        HUMAN,
        RANDOM,
        OSLA,
        MC,
        SIMPLE,
        MCTS,
        RHEA,
        OEP,
        EMCTS,
        EMCTS_VALUE,
        TBETS,
        PORTFOLIO_MCTS,
        AC_GAE,
        AC_GAE_SP,
        AC_GAE_MCTS
    }

    public static double K_INIT_MULT = 0.5;
    public static double T_MULT = 2.0;
    public static double A_MULT = 1.5;
    public static double B = 1.3;
    public static double[] pMCTSweights;

    public static int MAX_LENGTH;
    public static boolean PRUNING;
    public static boolean PROGBIAS;
    public static boolean FORCE_TURN_END;
    public static boolean MCTS_ROLLOUTS;
    public static int POP_SIZE;

    // ACGAE player: checkpoint (.pkl) and greedy flag, from tournament.json ("ACGAE Model", "ACGAE Greedy").
    // -Dtribes.acgae.model / -Dtribes.acgae.greedy on the command line take precedence.
    public static String ACGAE_MODEL = null;
    public static boolean ACGAE_GREEDY = true;
    // Named ACGAE variants: player "ACGAE:<name>" loads ACGAE_MODELS.get(name), from tournament.json ("ACGAE Models":
    // {"<name>": "<path>.pkl", ...}), so several checkpoints can play in the same tournament.
    public static java.util.Map<String, String> ACGAE_MODELS = new java.util.HashMap<>();

    // ACGAE-SP player (players.actor_critic_gae_self_play, trained by self-play): checkpoint and greedy flag, from
    // tournament.json ("ACGAE-SP Model", "ACGAE-SP Greedy"); -Dtribes.acgaesp.model / .greedy take precedence.
    // Named variants: player "ACGAE-SP:<name>" loads ACGAESP_MODELS.get(name) ("ACGAE-SP Models": {"<name>": "<path>.pkl"}).
    public static String ACGAESP_MODEL = null;
    public static boolean ACGAESP_GREEDY = true;
    public static java.util.Map<String, String> ACGAESP_MODELS = new java.util.HashMap<>();

    // AC-GAE-MCTS player: checkpoint, greedy flag, search on/off and simulations per decision, from tournament.json
    // ("AC-GAE-MCTS Model", "AC-GAE-MCTS Greedy", "AC-GAE-MCTS Search", "AC-GAE-MCTS Sims").
    // -Dtribes.acgaemcts.model / .greedy / .search / .sims on the command line take precedence.
    public static String ACGAEMCTS_MODEL = null;
    public static boolean ACGAEMCTS_GREEDY = true;
    public static boolean ACGAEMCTS_SEARCH = true;
    public static int ACGAEMCTS_SIMS = -1;

    // EMCTS-Value player: EMCTS with the critic of this actor-critic checkpoint as its state evaluation, from
    // tournament.json ("EMCTS Value Model"). -Dtribes.emcts.value_model on the command line takes precedence.
    public static String EMCTS_VALUE_MODEL = null;


    static Run.PlayerType parsePlayerTypeStr(String arg) throws Exception
    {
        if (arg.startsWith("ACGAE:")) return Run.PlayerType.AC_GAE;
        if (arg.startsWith("ACGAE-SP:")) return Run.PlayerType.AC_GAE_SP;
        if (arg.startsWith("EMCTS-Value:")) return Run.PlayerType.EMCTS_VALUE;
        switch(arg)
        {
            case "Human": return Run.PlayerType.HUMAN;
            case "Do Nothing": return Run.PlayerType.DONOTHING;
            case "Random": return Run.PlayerType.RANDOM;
            case "Rule Based": return Run.PlayerType.SIMPLE;
            case "OSLA": return Run.PlayerType.OSLA;
            case "MC": return Run.PlayerType.MC;
            case "MCTS": return Run.PlayerType.MCTS;
            case "RHEA": return Run.PlayerType.RHEA;
            case "OEP": return Run.PlayerType.OEP;
            case "pMCTS": return Run.PlayerType.PORTFOLIO_MCTS;
            case "EMCTS": return Run.PlayerType.EMCTS;
            case "EMCTS-Value": return Run.PlayerType.EMCTS_VALUE;
            case "TBETS": return Run.PlayerType.TBETS;
            case "ACGAE": return Run.PlayerType.AC_GAE;
            case "ACGAE-SP": return Run.PlayerType.AC_GAE_SP;
            case "AC-GAE-MCTS": return Run.PlayerType.AC_GAE_MCTS;
        }
        throw new Exception("Error: unrecognized Player Type: " + arg);
    }

    static Types.TRIBE parseTribeStr(String arg) throws Exception
    {
        switch(arg)
        {
            case "Xin Xi": return XIN_XI;
            case "Imperius": return IMPERIUS;
            case "Bardur": return BARDUR;
            case "Oumaji": return OUMAJI;
            case "Kickoo": return KICKOO;
            case "Hoodrick": return HOODRICK;
            case "Luxidoor": return LUXIDOOR;
            case "Vengir": return VENGIR;
            case "Zebasi": return ZEBASI;
            case "Ai-Mo": return AI_MO;
            case "Quetzali": return QUETZALI;
            case "Yadakk": return YADAKK;
        }
        throw new Exception("Error: unrecognized Tribe: " + arg);
    }

    public static double[] getWeights(JSONArray w) {
        if (w == null) return null;
        double[] weights = new double[w.length()];
        for (int i = 0; i < weights.length; ++i)
        {
            weights[i] = w.getDouble(i);
        }
        return weights;
    }

    /**
     * As getAgent(playerType, agentSeed), but a player named "ACGAE:<name>" uses the checkpoint ACGAE_MODELS.get(name),
     * "ACGAE-SP:<name>" the checkpoint ACGAESP_MODELS.get(name), and "EMCTS-Value:<name>" the critic of ACGAE_MODELS.get(name).
     */
    public static Agent getAgent(Run.PlayerType playerType, long agentSeed, String playerName)
    {
        if (playerType == PlayerType.AC_GAE && playerName != null && playerName.startsWith("ACGAE:")) {
            String name = playerName.substring("ACGAE:".length());
            String model = ACGAE_MODELS.get(name);
            if (model == null)
                throw new IllegalArgumentException("No \"ACGAE Models\" entry for player " + playerName);
            ActorCriticGAEParams acgaeParams = new ActorCriticGAEParams();
            acgaeParams.MODEL_PATH = model;
            acgaeParams.GREEDY = Boolean.parseBoolean(System.getProperty("tribes.acgae.greedy", String.valueOf(ACGAE_GREEDY)));
            return new ActorCriticGAEPlayer(agentSeed, acgaeParams);
        }
        if (playerType == PlayerType.AC_GAE_SP && playerName != null && playerName.startsWith("ACGAE-SP:")) {
            String model = ACGAESP_MODELS.get(playerName.substring("ACGAE-SP:".length()));
            if (model == null)
                throw new IllegalArgumentException("No \"ACGAE-SP Models\" entry for player " + playerName);
            return acgaeSelfPlay(agentSeed, model);
        }
        if (playerType == PlayerType.EMCTS_VALUE && playerName != null && playerName.startsWith("EMCTS-Value:")) {
            String model = ACGAE_MODELS.get(playerName.substring("EMCTS-Value:".length()));
            if (model == null)
                throw new IllegalArgumentException("No \"ACGAE Models\" entry for player " + playerName);
            return emctsValue(agentSeed, model);
        }
        return getAgent(playerType, agentSeed);
    }

    /** The self-play GAE actor-critic (players.actor_critic_gae_self_play) playing checkpoint `model`. Its classes have the
     *  same simple names as players.actor_critic_gae's, hence the fully qualified names. */
    private static Agent acgaeSelfPlay(long agentSeed, String model)
    {
        players.actor_critic_gae_self_play.ActorCriticGAEParams p = new players.actor_critic_gae_self_play.ActorCriticGAEParams();
        p.MODEL_PATH = model;
        p.GREEDY = Boolean.parseBoolean(System.getProperty("tribes.acgaesp.greedy", String.valueOf(ACGAESP_GREEDY)));
        return new players.actor_critic_gae_self_play.ActorCriticGAEPlayer(agentSeed, p);
    }

    /** EMCTS with the standard settings, but states are scored by the critic of the actor-critic checkpoint `model`. */
    private static Agent emctsValue(long agentSeed, String model)
    {
        EMCTSParams p = new EMCTSParams();
        p.stop_type = p.STOP_FMCALLS;
        p.heuristic_method = p.LEARNED_VALUE_HEURISTIC;
        p.value_model = model;
        return new EMCTSAgent(agentSeed, p);
    }

    public static Agent getAgent(Run.PlayerType playerType, long agentSeed)
    {
        switch (playerType)
        {
            case DONOTHING: return new DoNothingAgent(agentSeed);
            case RANDOM: return new RandomAgent(agentSeed);
            case SIMPLE: return new SimpleAgent(agentSeed);
            case OSLA:
                OSLAParams oslaParams = new OSLAParams();
                oslaParams.stop_type = oslaParams.STOP_FMCALLS; //Upper bound
                oslaParams.heuristic_method = oslaParams.DIFF_HEURISTIC;
                return new OneStepLookAheadAgent(agentSeed, oslaParams);
            case MC:
                MCParams mcparams = new MCParams();
                mcparams.stop_type = mcparams.STOP_FMCALLS;
                mcparams.heuristic_method = mcparams.DIFF_HEURISTIC;
                mcparams.PRIORITIZE_ROOT = true;
                mcparams.ROLLOUT_LENGTH = MAX_LENGTH;
                mcparams.FORCE_TURN_END = FORCE_TURN_END ? 5 : mcparams.ROLLOUT_LENGTH + 1;
                return new MonteCarloAgent(agentSeed, mcparams);
            case MCTS:
                MCTSParams mctsParams = new MCTSParams();
                mctsParams.stop_type = mctsParams.STOP_FMCALLS;
                mctsParams.heuristic_method = mctsParams.DIFF_HEURISTIC;
                mctsParams.PRIORITIZE_ROOT = true;
                mctsParams.ROLLOUT_LENGTH = MAX_LENGTH;
                mctsParams.FORCE_TURN_END = FORCE_TURN_END ? 5 : mctsParams.ROLLOUT_LENGTH + 1;
                mctsParams.ROLOUTS_ENABLED = MCTS_ROLLOUTS;
                return new MCTSPlayer(agentSeed, mctsParams);
            case PORTFOLIO_MCTS:
                PortfolioMCTSParams portfolioMCTSParams = new PortfolioMCTSParams();
                portfolioMCTSParams.stop_type = portfolioMCTSParams.STOP_FMCALLS;
                portfolioMCTSParams.heuristic_method = portfolioMCTSParams.DIFF_HEURISTIC;
                portfolioMCTSParams.PRIORITIZE_ROOT = false;
                portfolioMCTSParams.ROLLOUT_LENGTH = MAX_LENGTH;
                portfolioMCTSParams.PRUNING = PRUNING;
                portfolioMCTSParams.PROGBIAS = PROGBIAS;
                portfolioMCTSParams.K_init_mult = K_INIT_MULT;
                portfolioMCTSParams.A_mult = A_MULT;
                portfolioMCTSParams.B = B;
                portfolioMCTSParams.T_mult = T_MULT;
                Portfolio p = new SimplePortfolio(agentSeed);
                portfolioMCTSParams.setPortfolio(p);
                portfolioMCTSParams.pruneHeuristic = new PrunePortfolioHeuristic(p);
                if(Run.pMCTSweights != null)
                    portfolioMCTSParams.pruneHeuristic.setWeights(Run.pMCTSweights);
                return new PortfolioMCTSPlayer(agentSeed, portfolioMCTSParams);
            case OEP:
                OEPParams oepParams = new OEPParams();
                oepParams.stop_type = oepParams.STOP_FMCALLS;
                oepParams.heuristic_method = oepParams.DIFF_HEURISTIC;
                return new OEPAgent(agentSeed, oepParams);
            case EMCTS:
                EMCTSParams emctsParams = new EMCTSParams();
                emctsParams.stop_type = emctsParams.STOP_FMCALLS;
                emctsParams.heuristic_method = emctsParams.DIFF_HEURISTIC;
                return new EMCTSAgent(agentSeed,emctsParams);
            case EMCTS_VALUE:
                // EMCTS as above, but states are scored by the critic of an actor-critic checkpoint
                return emctsValue(agentSeed, System.getProperty("tribes.emcts.value_model", EMCTS_VALUE_MODEL));
            case TBETS:
                TBETSParams tbetsParams = new TBETSParams();
                tbetsParams.stop_type = tbetsParams.STOP_FMCALLS;
                tbetsParams.heuristic_method = tbetsParams.DIFF_HEURISTIC;
                return new TBETSAgent(agentSeed, tbetsParams);
            case AC_GAE:
                // GAE actor-critic; checkpoint from -Dtribes.acgae.model=<run dir>/latest.pkl (python/train.py), served by python/serve.py
                ActorCriticGAEParams acgaeParams = new ActorCriticGAEParams();
                acgaeParams.MODEL_PATH = System.getProperty("tribes.acgae.model", ACGAE_MODEL);
                acgaeParams.GREEDY = Boolean.parseBoolean(System.getProperty("tribes.acgae.greedy", String.valueOf(ACGAE_GREEDY)));
                return new ActorCriticGAEPlayer(agentSeed, acgaeParams);
            case AC_GAE_SP:
                // Self-play GAE actor-critic; checkpoint from -Dtribes.acgaesp.model=<run dir>/latest.pkl
                // (actor_critic_gae_self_play/python/train.py), served by actor_critic_gae_self_play/python/serve.py
                return acgaeSelfPlay(agentSeed, System.getProperty("tribes.acgaesp.model", ACGAESP_MODEL));
            case AC_GAE_MCTS:
                // GAE actor-critic + MCTS; checkpoint from -Dtribes.acgaemcts.model=<run dir>/latest.pkl
                // (actor_critic_gae_mcts/python/train.py), searched by actor_critic_gae_mcts/python/serve.py
                ActorCriticGAEMCTSParams acgmParams = new ActorCriticGAEMCTSParams();
                acgmParams.MODEL_PATH = System.getProperty("tribes.acgaemcts.model", ACGAEMCTS_MODEL);
                acgmParams.GREEDY = Boolean.parseBoolean(System.getProperty("tribes.acgaemcts.greedy", String.valueOf(ACGAEMCTS_GREEDY)));
                acgmParams.USE_SEARCH = Boolean.parseBoolean(System.getProperty("tribes.acgaemcts.search", String.valueOf(ACGAEMCTS_SEARCH)));
                acgmParams.SIMS = Integer.parseInt(System.getProperty("tribes.acgaemcts.sims", String.valueOf(ACGAEMCTS_SIMS)));
                return new ActorCriticGAEMCTSPlayer(agentSeed, acgmParams);
            case RHEA:
                RHEAParams rheaParams = new RHEAParams();
                rheaParams.stop_type = rheaParams.STOP_FMCALLS;
                rheaParams.heuristic_method = rheaParams.DIFF_HEURISTIC;
                rheaParams.INDIVIDUAL_LENGTH = MAX_LENGTH;
                rheaParams.FORCE_TURN_END = rheaParams.INDIVIDUAL_LENGTH + 1;
                rheaParams.POP_SIZE = POP_SIZE;
                return new RHEAAgent(agentSeed, rheaParams);
        }
        return null;
    }
}
