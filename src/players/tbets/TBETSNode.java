package players.tbets;

import core.actions.Action;
import core.game.GameState;

import java.util.ArrayList;

/**
 * A TBETS tree node: a turn-start state. The edge from the parent is a whole turn (the genome), played
 * from the parent's state by the parent's mover; END_TURN is implicit at the end of every genome.
 */
class TBETSNode {

    TBETSNode parent;
    ArrayList<Action> genome;                 // the turn leading here (empty for the root)
    final ArrayList<TBETSNode> children = new ArrayList<>();

    GameState state;                          // state after the genome + END_TURN; cached, rebuilt lazily when null
    int mover = -1;                           // tribe to move in state (plays this node's children); -1 if game over

    int visits;
    double totValue;                          // sum of backed-up values, from the searching player's point of view

    // Turns the rule-based policy played after this node in its rollout ("ghost nodes"): seeds for its children.
    ArrayList<ArrayList<Action>> ghosts = new ArrayList<>();

    TBETSNode(TBETSNode parent, ArrayList<Action> genome) {
        this.parent = parent;
        this.genome = genome;
    }

    double mean() {
        return visits == 0 ? 0 : totValue / visits;
    }

    /** Forgets the cached states of this node's subtree, so they are replayed (and repaired) on the next visit. */
    void invalidateSubtree() {
        for (TBETSNode c : children) {
            c.state = null;
            c.invalidateSubtree();
        }
    }

    static String key(ArrayList<Action> genome) {
        StringBuilder sb = new StringBuilder();
        for (Action a : genome) sb.append(a).append('|');
        return sb.toString();
    }
}
