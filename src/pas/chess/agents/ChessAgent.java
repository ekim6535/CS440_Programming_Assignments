package src.pas.chess.agents;

// SYSTEM IMPORTS
import edu.bu.jmat.Matrix;
import edu.bu.jnn.layers.*;
import edu.bu.jnn.models.Sequential;
import edu.bu.jnn.Model;

import edu.bu.pas.chess.Action;
import edu.bu.pas.chess.GameView;
import edu.bu.pas.chess.GenericGame;
import edu.bu.pas.chess.agents.Agent;
import edu.bu.pas.chess.trees.searchers.*;
import edu.bu.pas.chess.trees.evaluators.*;
import edu.bu.pas.chess.trees.evaluators.rewards.*;
import edu.bu.pas.chess.trees.evaluators.senses.*;

// JAVA PROJECT IMPORTS
import src.pas.chess.rewards.MyRewardFunction;
import src.pas.chess.senses.MySensorArray;



public class ChessAgent extends Object implements Agent {

    /**
     * You get to decide whether this is predicting a utility or a q-value and what that prediction looks like
     * (note that predicting a probability *could* be a utility and it *could* be a q-value).
     * I have by default configured this to tell my infrastructure that it is predicting a probability given a single
     * state (which makes that prediction a utility). You can change this if you want.
     */
    public static class MyChessModel extends LearnableEvaluator {

        public MyChessModel() {
            super();
        }

        @Override
        public Model createModel() {
            // sensor array tells me how many features my model needs to accept
            final int numFeatures = MySensorArray.NUM_FEATURES;

            // making some stuff up...if I wanted more layers in my model I could keep making
            // more hiddenDim variables (e.g. 'hiddenDim2', 'hiddenDim3', etc.) or I could
            // make an array of ints to represent all of the hidden dimensions. Up to you.
            //the board squares make ~950 inputs, 2 * numFeatures would be way too big and slow, 64 is plenty
            final int hiddenDim = 64;

            // number of outputs of my model is 1. My model is either
            // going to predict a probability or a utility or a q-value
            // but in all cases this is a scalar (since the game is zero-sum two-player).
            // If the game was not two-player zero-sum we would need to predict a
            // value per player or something.
            final int outDim = 1;


            // once the number of layers is decided the rest of this
            //method is building the model with that number of layers for each dimension specified.

            // the only decisions left to be made are what nonlinearities do you want each layer to have
            // except the input layer which gets no nonlinearity as it does no processing of its own
            // the nonlinearity of the output layer is chosen by what permissible values the model is
            // allowed to predict.

            // For instance I have setup the starter code to predict probabilities
            // so the model is only allowed to predict values in the range [0,1]. I must choose a
            // nonlinearity for the output layer that can only produce values within [0,1]. im
            // going to choose the sigmoid function for this purpose because it is the only
            // nonlinearity that produces [0,1] values I implemented in my neural network package.




            // a sequential model is a stack of layers. The output of one layer
            // is the direct input to the next layer and so on.
            Sequential model = new Sequential();

            // a feedforward block to map vectors in (numFeatures) space to (hiddenDim) space
            model.add(smallStart(new Dense(numFeatures, hiddenDim), numFeatures));

            // add some nonlinearity to the output of this feedforward block. You can play
            // around with different nonlinearities in the jnn.layers package!
            //relu instead of tanh, tanh goes flat past about +-2 and those weights stop learning
            model.add(new ReLU());

            // you can add as many layers here as you want but be careful, the bigger your model
            // gets the more likely it is to overfit (and the longer it will take to run)!

            // need to eventually map to the scalar output
            model.add(smallStart(new Dense(hiddenDim, outDim), hiddenDim));

            // this enforces my model will produce values in [0,1]
            // you would want to do this if you are choosing your model
            //to predict a probability.
            // If you want to predict a utility or something you should take
            // a look at the Tank(coeff) layer. This will produce values between [-coeff, +coeff]
            // the default value of the coeff is 1.
            model.add(new Sigmoid());

            return model;
        }

        //the library starts every weight with spread 1 no matter how many inputs there are,
        //with ~950 inputs that makes the starting guesses way too confident, so shrink them to sqrt(2 / inputs) and start biases at 0
        private static Dense smallStart(final Dense layer, final int numInputs) {
            Matrix w = layer.getWeight().getValue();
            double scale = Math.sqrt(2.0 / numInputs);
            for (int r = 0; r < w.getShape().numRows(); r++) {
                for (int c = 0; c < w.getShape().numCols(); c++) {
                    w.set(r, c, w.get(r, c) * scale);
                }
            }
            Matrix b = layer.getBias().getValue();
            for (int c = 0; c < b.getShape().numCols(); c++) {
                b.set(0, c, 0.0);
            }
            return layer;
        }

        @Override
        public final EvalType getEvalType() {
            return Evaluator.EvalType.UTILITY;
        }

        @Override
        public SensorArray createSensorArray() {
            return new MySensorArray();
        }

        @Override
        public RewardFunction<Action> createRewardFunction() {
            return new MyRewardFunction();
        }

        @Override
        public Matrix getFeatureVector(final GenericGame game, final Action action) throws Exception {
            return this.getSensorArray().getSensorValues(game, action);
        }

        @Override
        public double getPlayerPerspective(final Matrix yHat, final int playerIdx) throws Exception {
            // TODO: convert the prediction of your model into something useable for the requested player
            //model output is probability that white wins
            double pWhiteWins = yHat.item();

            //shift to -1..1 so an even position scores 0, same as a draw on the course's +-100 scale
            double whiteUtility = 2.0 * pWhiteWins - 1.0;

            //white is player 0, so prediction is already from their perspective
            if (playerIdx == 0) {
                return whiteUtility;
            }

            //black is player 1, flip it because black's utility is just the negative of white's
            return -whiteUtility;
        }

        @Override
        public Matrix getGroundTruth(final Integer winningPlayerIdx) {
            return Matrix.full(1, 1, this.getRewardFunction().getStateReward(winningPlayerIdx));
        }
    }

    private int             playerIdx;
    private final long      maxThinkingTimeInMs;

    private MyChessModel    model;
    private TreeSearcher    treeSearcher;

    private boolean         isTraining;

    public ChessAgent(int playerIdx, long maxThinkingTimeInMs) {
        this.playerIdx = playerIdx;
        this.maxThinkingTimeInMs = maxThinkingTimeInMs;

        this.model = new MyChessModel();

        this.treeSearcher = makeTreeSearcher(playerIdx, maxThinkingTimeInMs, this.getMyChessModel());

        this.isTraining = false;
    }

    public ChessAgent(int playerIdx, long maxThinkingTimeInMs, MyChessModel myChessModel) {
        this.playerIdx = playerIdx;
        this.maxThinkingTimeInMs = maxThinkingTimeInMs;

        this.model = myChessModel;
        this.treeSearcher = makeTreeSearcher(playerIdx, maxThinkingTimeInMs, this.getMyChessModel());

        this.isTraining = false;
    }

    public MyChessModel getMyChessModel() { return this.model; }
    public TreeSearcher getTreeSearcher() { return this.treeSearcher; }

    @Override
    public final int getPlayerIdx() { return this.playerIdx; }

    @Override
    public void setPlayerIdx(int playerIdx) { this.playerIdx = playerIdx; }

    @Override
    public final long getMaxThinkingTimeInMs() { return this.maxThinkingTimeInMs; }

    @Override
    public Action getAction(final GameView game) throws Exception {
        //search with the tree searcher from makeTreeSearcher, same path the grader uses
        return this.getTreeSearcher().search(game).getLastAction();
    }


    @Override
    public void train() {
        this.isTraining = true;
    }

    @Override
    public void evaluate() {
        this.isTraining = false;
    }

    /**
     * Build a {@link TreeSearcher} object which uses the provided {@link Evaluator} to rank artificial leaf nodes
     * in the game tree.
     *
     */
    public static TreeSearcher makeTreeSearcher(int playerIdx, long maxThinkingTimeInMs, Evaluator evaluator) {
        // here is an example on how to make a tree searcher that uses alphabeta pruning configured
        // with iterative deepening, a specific move ordering scheme, and your evaluator used to guess
        //the value of artificial leaf nodes during each call of iterative deepening.
        return AlphaBetaSearcher.makeInstance(
            playerIdx,
            maxThinkingTimeInMs,
            AlphaBetaSearcher.Config.ConfigBuilder.empty()
                // perform iterative deepening. You can change this to depth
                // thresholding if you want and it has a separate config value to provide
                // (i.e. the max depth).
                .withMethod(AlphaBetaSearcher.Config.Method.ITERATIVE_DEEPENING)

                // these options control how iterative deepening orders moves.
                //My implementation of iterative deepening uses a tranposition table
                //to cach the values of nodes from smaller depths to reuse for larger depths.
                //One strategy is to order moves accordign to the cached values (if they exist).
                // We still want this to be fast so I have been playing around with doing a version
                // of bubbling moves around rather than doing a full sort
                .withMoveOrderType(AlphaBetaSearcher.Config.OrderType.BUBBLE)
                .withMaxBubbleIters(3)


                // specifies what percentage of the maxThinkingTime the searcher actually uses to do work
                // the reason this is not always 1.0 is because there is typically some like post-procesing that
                // happens after the search is done (for instance argmaxing the root).
                .withThinkingTimePercentage(0.7)

                // create a Config object so we can use it
                .build(),
            evaluator
        );
    }
}

