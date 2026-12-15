package src.pas.chess;


// SYSTEM IMPORTS
import java.util.ArrayList;
import java.util.Collection;
import java.util.Iterator;
import java.util.List;
import java.util.Random;
import java.util.function.BiFunction;

import edu.bu.pas.chess.Action;
import edu.bu.pas.chess.agents.Agent;
import edu.bu.pas.chess.agents.TimedAgent;
import edu.bu.pas.chess.training.Config;
import edu.bu.pas.chess.training.data.Dataset;
import edu.bu.pas.chess.training.data.ReplayBuffer;
import edu.bu.pas.chess.training.trainers.Trainer;
import edu.bu.pas.chess.trees.evaluators.LearnableEvaluator;
import edu.bu.pas.chess.utils.*;

import edu.bu.jmat.Matrix;
import edu.bu.jnn.LossFunction;
import edu.bu.jnn.Optimizer;
import edu.bu.jnn.losses.*;
import edu.bu.jnn.optimizers.*;


// JAVA PROJECT IMPORTS
import src.pas.chess.agents.ChessAgent;


/**
 * Represents an entity which will train a {@link LearnableEvaluator}
 */
public class CurriculumTrainer implements Trainer {

    private final Config                            config;
    private final double                            selfPlayProb;   // probability of making a self-play training game
    private ChessAgent.MyChessModel                 chessModel;

    // function pointers which, if called with the arguments (playerIdx, maxThinkingTimeInMs) will
    // produce an {@link Agent} instance. Think of these like function pointers which wrap around
    // the constructors (or construction logic) of {@link Agent} instances.
    private List<BiFunction<Integer, Long, Agent> > otherAgentCreatorFunctions;

    // for training the neural network
    private Optimizer                               optimizer;      // how we take a gradient descent step
    private LossFunction                            lossFunction;   // how we measure error


    // curriculum fields. Feel free to add stuff here if you want! For instance maybe it would be a good idea
    // to select opponents for your {@link ChessAgent} as a function of how well your {@link ChessAgent} performs
    // against them (or ELO or something)? Maybe you want the curriculum to be a function of "time" (e.g. the
    // number of cycles)?


    public CurriculumTrainer(final Config config, final double selfPlayProb,
                             final ChessAgent.MyChessModel chessModel,
                             final List<BiFunction<Integer, Long, Agent> > otherAgentCreatorFunctions)
    {
        this.config = config;
        this.selfPlayProb = selfPlayProb;
        this.chessModel = chessModel;
        this.otherAgentCreatorFunctions = otherAgentCreatorFunctions;

        // I currently only support two types of optimizers: SGD optimizer (the vanilla gradient descent update)
        // and the ADAptive Moment estimation (ADAM) optimizer which performs a more complicated update.
        this.optimizer = null;
        if(config.optimizerName().equals("sgd")) {
            this.optimizer = new SGDOptimizer(this.chessModel.getModel().getParameters(),
                                              config.lr(), -config.clipValue(), +config.clipValue());
        } else if(config.optimizerName().equals("adam")) {
            this.optimizer = new AdamOptimizer(this.chessModel.getModel().getParameters(),
                                               config.lr(),
                                               config.beta1(), config.beta2(),
                                               -config.clipValue(), +config.clipValue());
        }

        // I have my model producing probabilities so I need to use this loss function
        // if you want to have your model produce non-probabilities you should use MeanSquaredError
        this.lossFunction = new BinaryCrossEntropy();
    }

    // getters
    public ChessAgent.MyChessModel getMyChessModel() { return this.chessModel; }
    public double getSelfPlayProb() { return this.selfPlayProb; }
    public List<BiFunction<Integer, Long, Agent> > getOtherAgentCreatorFunctions() {
        return this.otherAgentCreatorFunctions;
    }

    @Override
    public Config getConfig() { return this.config; }

    @Override
    public LearnableEvaluator getEvaluator() { return this.chessModel; }

    @Override
    public Collection<BiFunction<Integer, Long, Agent> > getAgentCreationLibrary() {
        return this.otherAgentCreatorFunctions;
    }

    // if you want to increase the library of opponent agents your {@link ChessAgent} could play games against.
    @Override
    public void addAgentFunctionToLibrary(BiFunction<Integer, Long, Agent> function) {
        this.otherAgentCreatorFunctions.add(function);
    }

    /**
     * A method to create two instance of your {@link ChessAgent} which have shallow copies (i.e. pointers)
     * to the same {@link LearnableEvaluator}. This is ok because your {@link LearnableEvaluator} is read-only
     * while games are playing (i.e. *don't* violate this assumption). If both agents are the most recent version
     * then this should *not* be used to make any evaluation games. If you do, how will we know how to measure
     * performance (since the most recent versions are playing both sides)? If you can answer this question in a
     * satisfying manner than you can use this during evaluation games but if you can't then don't use this during
     * any evaluation games.
     *
     * <p>You could change this so that one {@link ChessAgent} contains the most recent version of your
     * {@link LearnableAgent} and another contains an older version if you want. Note that if you do so then you
     * *can* use this during evalution games but the starter code that checks for "who won" will need to change.
     *
     * @param maxThinkingTimeInMs   How long (in milliseconds) each {@link ChessAgent} gets to think per {@link Action}
     * @param cycleIdx              The current cycle index (zero-indexed). Use this if you want to make
     *                              your most recent {@link LearnableEvaluator} face off against different versions
     *                              as a function of the number of cycles.
     * @param gameInCycleIdx        The current game index (zero-indexed) within the current cycle. Use this if you
     *                              want to make your most recent {@link LearnableEvaluator} face off against different
     *                              versions as a function of the number of games.
     * @return The two {@link ChessAgent}s wrapped by {@link TimedAgent}s.
     */
    public TimedAgent[] makeSelfPlayAgents(long maxThinkingTimeInMs,
                                           long cycleIdx, long gameInCycleIdx) {
        // one needs to have the most current version of the chessModel but another could potentially use
        // an outdated one if you want. You'd have to make a scheme for chosing.

        // The <code>WHITE</code> player is playerIdx=0
        // and the <code>BLACK</code> player is playerIdx=1 (see {@link GameView})
        return new TimedAgent[]{
            new TimedAgent(new ChessAgent(0, maxThinkingTimeInMs, this.getMyChessModel()), maxThinkingTimeInMs),
            new TimedAgent(new ChessAgent(1, maxThinkingTimeInMs, this.getMyChessModel()), maxThinkingTimeInMs)
        };
    }

    /**
     * A method to create one {@link ChessAgent} and an opponent {@link Agent} for your {@link ChessAgent} to compete
     * against. Your {@link ChessAgent} should contain your most recent version of your {@link LearnableEvaluator}.
     * By default this method just picks uniformly at random from the opponent library but you can do something
     * more sophisticated if you want. You will want to vary who is <code>WHITE</code> and who is <code>BLACK</code>.
     * I did it by flipping a (fair) coin but you can do something more sophisticated if you want!
     *
     * @param maxThinkingTimeInMs   How long (in milliseconds) each {@link Agent} gets to think per {@link Action}
     * @param cycleIdx              The current cycle index (zero-indexed). Use this if you want to make
     *                              your {@link ChessAgent} face off against different opponents as a function
     *                              of the number of cycles.
     * @param gameInCycleIdx        The current game index (zero-indexed) within the current cycle. Use this if you
     *                              want to make your {@link ChessAgent} face off against different opponents as a
     *                              function of the number of games.
     * @return The two {@link Agent}s wrapped by {@link TimedAgent}s.
     */
    public TimedAgent[] makeNonSelfPlayAgents(long maxThinkingTimeInMs,
                                              long cycleIdx, long gameInCycleIdx) {
        // one of these agents has always got to be your 'ChessAgent' (which wraps your most recent 'MyChessModel')
        // I'm just randomly (uniformly) choosing an opponent but you can do something more sophisticated if you want!
        int randIdx = new Random().nextInt(this.getOtherAgentCreatorFunctions().size());
        BiFunction<Integer, Long, Agent> oppAgentFunction = this.getOtherAgentCreatorFunctions().get(randIdx);

        // who is white and who is black? I'm flipping a (fair) coin but you can do something
        // more sophisticated if you want!
        boolean isChessAgentWhite = new Random().nextDouble() <= 0.5;

        // make the agent instances. The <code>WHITE</code> player is playerIdx=0
        // and the <code>BLACK</code> player is playerIdx=1 (see {@link GameView})
        Agent whiteAgent = isChessAgentWhite
            ? new ChessAgent(0, maxThinkingTimeInMs, this.getMyChessModel())
            : oppAgentFunction.apply(0, maxThinkingTimeInMs);
        Agent blackAgent = isChessAgentWhite
            ? oppAgentFunction.apply(1, maxThinkingTimeInMs)
            : new ChessAgent(1, maxThinkingTimeInMs, this.getMyChessModel());

        return new TimedAgent[]{new TimedAgent(whiteAgent, whiteAgent.getMaxThinkingTimeInMs()),
                                new TimedAgent(blackAgent, blackAgent.getMaxThinkingTimeInMs())};
    }

    /**
     * A method to select which agents should play in this training game. This method will return fresh instances
     * of the {@link Agent}s participating. At least one {@link Agent} must be your {@link ChessAgent}.
     *
     * @param maxThinkingTimeInMs   How much thinking time (in milliseconds) each {@link Agent} gets per {@link Action}
     * @param cycleIdx              The current cycle index (zero indexed)
     * @param gameInCycleIdx        The index of the training game within this cycle
     * @return  The {@link TimedAgent} instances wrapping the {@link Agent}s playing the game.
     */
    @Override
    public TimedAgent[] chooseAgentsForTrainingGame(long maxThinkingTimeInMs,
                                                    long cycleIdx, long gameInCycleIdx) {
        // I'm just flipping a (arbitraryily-weighted) coin to determine if its a self-play game or not
        // but you can do something more sophisticated if you want!
        
        boolean isSelfPlay = new Random().nextDouble() <= this.getSelfPlayProb();

        // call the appropriate factory method
        return isSelfPlay ? this.makeSelfPlayAgents(maxThinkingTimeInMs, cycleIdx, gameInCycleIdx)
            : this.makeNonSelfPlayAgents(maxThinkingTimeInMs, cycleIdx, gameInCycleIdx);
    }

    /**
     * A method to select which agents should play in this training game. This method will return fresh instances
     * of the {@link Agent}s participating. There is *no* self-play here so only one of the {@link Agent}s is allowed
     * to be your @{link ChessAgent}. If both are your {@link ChessAgent} then how do we calculate performance scores
     * from the outcome of that game?
     *
     * @param maxThinkingTimeInMs   How much thinking time (in milliseconds) each {@link Agent} gets per {@link Action}
     * @param cycleIdx              The current cycle index (zero indexed)
     * @param gameInCycleIdx        The index of the training game within this cycle
     * @return  The {@link TimedAgent} instances wrapping the {@link Agent}s playing the game.
     */
    @Override
    public TimedAgent[] chooseAgentsForEvalGame(long maxThinkingTimeInMs,
                                                long cycleIdx, long gameInCycleIdx) {
        return this.makeNonSelfPlayAgents(maxThinkingTimeInMs, cycleIdx, gameInCycleIdx);
    }

    /**
     * A method responsible for actually updating your neural network on a {@link Dataset} built from
     * a {@link ReplayBuffer} (which was populated during the training phase of each cycle). This method is called
     * after the training phase of a cycle finishes and before the evaluation phase of a cycle begins.
     *
     * @param dataset   The supervised learning {@link Dataset} built from a {@link ReplayBuffer}.
     */
    @Override
    public void fit(final Dataset dataset) throws Exception {
        // TODO: fit your model on the provide dataset!
        // Here is an example of how you might want to do this.
        for(int epochIdx = 0; epochIdx < this.getConfig().numUpdates(); ++epochIdx) {

            // don't forget to shuffle your data! You don't want your neural network to accidentally pick
            // up on any points always occurring within the same batch or something, so we shuffle the entire
            // dataset before training on it just to prevent any accidental correlations from forming.
            dataset.shuffle();

            // rather than traverse the entire dataset you may want to just sample a batch (the first one
            // since the dataset is already shuffled) and apply that single update.
            Iterator<Pair<Matrix, Matrix> > batchIterator = dataset.batchIterator(config.batchSize(),
                                                                                  this.getEvaluator());
            while(batchIterator.hasNext()) {

                // get a batch of data
                Pair<Matrix, Matrix> batch = batchIterator.next();

                // predict the batch of features
                Matrix YHat = this.getEvaluator().getModel().forward(batch.first());

                // clear any values the optimizer has cached from previous gradient descent updates
                optimizer.reset();

                // calculate gradients
                this.getEvaluator().getModel().backwards(batch.first(),
                                                         lossFunction.backwards(YHat, batch.second()));

                // perform a gradient descent step
                optimizer.step();
            }
        }
    }
}

