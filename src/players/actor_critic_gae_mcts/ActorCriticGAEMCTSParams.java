package players.actor_critic_gae_mcts;

import players.actor_critic_gae.ActorCriticGAEParams;

/**
 * Java-side settings of the GAE actor-critic + MCTS. Everything of ActorCriticGAEParams (tribes, game mode, level seed,
 * the fixed opponent RANDOM | OSLA, model path, greedy flag), plus the playing options of ActorCriticGAEMCTSPlayer.
 * The search always models the other tribes as that same fixed opponent (OPPONENT). The learning and search
 * hyperparameters (sims, c_puct, ...) live in python/config.yaml.
 *
 * set("sims", "16") etc. works for these fields too (ActorCriticGAEParams.set looks up public fields, including
 * inherited ones).
 */
@SuppressWarnings("WeakerAccess")
public class ActorCriticGAEMCTSParams extends ActorCriticGAEParams {

    /** ActorCriticGAEMCTSPlayer: true = pick from the MCTS visit counts, false = from the raw actor pi. */
    public boolean USE_SEARCH = true;

    /** ActorCriticGAEMCTSPlayer: simulations per decision; -1 = the checkpoint's config (sims). */
    public int SIMS = -1;
}
