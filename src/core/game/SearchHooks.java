package core.game;

/**
 * Access to the parts of the turn loop that Game runs itself and the forward model doesn't, for search agents
 * that simulate whole turns (players.actor_critic_gae_mcts.SearchModel).
 *
 * GameState.advance(EndTurn) ends the turn and starts the next tribe's, but the tick (one round of turns) is only
 * increased by Game.tick(), through the package-private GameState.incTick(). Without it, a simulated game never
 * collects per-turn income after the first round (initTurn resets stars at tick 0) and never reaches the turn limit.
 */
public final class SearchHooks {

    private SearchHooks() {}

    /** Increases the tick by one, as Game does after every tribe has played its turn. */
    public static void incTick(GameState gs) {
        gs.incTick();
    }
}
