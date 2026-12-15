package src.pas.chess.rewards;


// SYSTEM IMPORTS
import edu.bu.pas.chess.Action;
import edu.bu.pas.chess.GameView;
import edu.bu.pas.chess.GenericGame;
import edu.bu.pas.chess.trees.evaluators.rewards.RewardFunction;

import java.util.Random;


// JAVA PROJECT IMPORTS


public class MyRewardFunction extends RewardFunction<Action> {

    public MyRewardFunction() {
        super();
    }

    //model predicts probability that white wins, so rewards are in between 0 and 1
    //must match sigmoid output of the network
    public double getLowerBound() { return -100.0; }    // white loses for sure
    public double getUpperBound() { return +100.0; }    // white wins for sure

    //turns who won the game into the label for every position in that game
    //always from white's perspective and then getPlayerPerspective will flip it for black
    @Override
    public double getStateReward(final Integer winningPlayerIdx) {
        //null means draw, check this first or comparing null to 0 throws NullPointerException
        if (winningPlayerIdx == null) {
            return 0.5;
        }
        //white is player 0
        if (winningPlayerIdx == 0) {
            return 1.0;
        }

        //otherwise black (player 1) won
        return 0.0;
    }

}

