package src.pas.hex.agents;


// SYSTEM IMPORTS
import edu.bu.pas.hex.*;
import edu.bu.pas.hex.agents.ATPZSMCTSAgent;
import edu.bu.pas.hex.enums.*;
import edu.bu.pas.hex.exceptions.*;
import edu.bu.pas.hex.tree.*;
import edu.bu.pas.hex.utils.*;
import edu.bu.pas.hex.agents.RandomAgent;

import java.util.HashSet;
import java.util.Queue;
import java.util.LinkedList;
import java.util.Random;
import java.util.Set;
import java.util.Iterator;
import java.util.ArrayList;
import java.util.List;


// JAVA PROJECT IMPORTS


/**
 * Represents an {@link Agent} that solves the Hex game (an Alternating Two-Player Zero-Sum) game using a particular
 * flavor of the Monte-Carlo Tree-Search (MCTS) algorithm called Upper-Confidence Tree (UCT) algorithm.
 *
 * <p>Rather than have you develop a generic UCT solver and then adapt it specifically for the game of Hex, I have
 * decided for you to focus on the game of Hex to begin with. Even though I have provided enough abstraction
 * through datatypes like the {@link GenericGame} interface, tailoring the UCT algorithm to perform well on Hex
 * will be challenging enough.
 *
 * <p>Your agent is implementing a flavor of MCTS called UCT. The way any MCTS algorithm functions can be found in
 * the documentation for the {@link ATPZSMCTSAgent}, so I would really consider taking a look at it!
 *
 * <p>The way this agnet is designed is that the four methods <code>selectArtificialLeaf</code>,
 * <code>chooseChild</code>, <code>getRolloutOutcome</code>, and <code>backupStatistics</code> implement the four
 * parts of a single MCTS iteration, while your <code>treeSearch</code> method is where the main logic of othe MCTS
 * algorithm will take place.
 *
 */
public class UCTAgent extends ATPZSMCTSAgent<ATPZSQNode> {

    private Action firstRolloutAction = null;

    public UCTAgent(final int playerIdx, final long maxThinkingTimeInMs) {
        super(playerIdx, maxThinkingTimeInMs);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public ATPZSQNode toNode(final GameView game) {
        // you shouldn't need to change this
        return new ATPZSQNode(game, ATPZSNode.PlayerType.MAXIMIZING_PLAYER);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public ATPZSQNode selectArtificialLeaf(final ATPZSQNode rootNode) {
        // TODO: choose an artificial leaf node in the tree! Remember that whenever you arrive at a nonterminal
        //       who'se action set has yet to be fully visited, you are required to choose that node! If you
        //       encounter a nonterminal in your walk who'se action set has been enumerated you should choose
        //       a child who'se "worth it score" (defined by the Upper-Confidence Bound) is maximized.

        //Exploration Constant that is multiplied by 100 to match utility of +100 or -100 
        final double C = 100 * Math.sqrt(.8);
        // Start at root node
        ATPZSQNode current = rootNode;
        while (true) {
            //base case: if current is terminal, it is a leaf: return it
            if (current.isTerminal()) {
                return current;
            }
            //walk down tree until artificial leaf node is reached
            //if action is untried, it has infinite UCB score so this node is the artificial leaf node we want to expand
            List<Node> children = current.getChildList();
            if (children.size() < current.getState().getNumActions()) {
                return current;
            }
            boolean isMax = current.getPlayerType() == ATPZSNode.PlayerType.MAXIMIZING_PLAYER;
            double logN = Math.log(current.getNumSamples());
            ATPZSQNode next = null;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (Node node : children) {
                Action a = node.getLastAction();
                int n = current.getNumSamples(a);
                double ucbScore;
                if (n==0) {
                    ucbScore = Double.POSITIVE_INFINITY;
                } else {
                    double q = current.getAverageQValue(a);
                //q is stored in our pov so if it is minimizing turn q is negative.
                if (isMax == false) {
                    q = -q;
                }
                ucbScore = q + C * ( Math.sqrt(logN / n));
            }
            if (ucbScore > bestScore) {
            bestScore = ucbScore;
            next = (ATPZSQNode) node;
        }
    }
    current = next;
    }
}

    /**
     * {@inheritDoc}
     */
    @Override
    public ATPZSQNode chooseChild(final ATPZSQNode artificialLeafNode) {
        // TODO: choose a child node from the leaf node. Since there is at least one action that has yet to be
        //       explored in order for this node to have been picked as the artificial leaf node than you need
        //       to choose one of the unexplored actions!

        //another base case: if node is terminal, rollout will read the utility from node directly
        if (artificialLeafNode.isTerminal()) {
            return artificialLeafNode;
        }
        //find all untried actions
        Set<Action> expanded = new HashSet<>();
        for (Node node : artificialLeafNode.getChildList()) {
            expanded.add(node.getLastAction());
        }
        //list of legal actions with no cached child yet
        List<Action> untried = new ArrayList<>();
        Iterator<Action> it = artificialLeafNode.getState().getActionIterator();
        while (it.hasNext()) {
            Action a = it.next();
            if (expanded.contains(a) == false) {
                untried.add(a);
            }

        } 
        //pick one unexpanded action at random
        Action chosen = untried.get(this.getRandom().nextInt(untried.size()));
        ATPZSQNode child;
        try {
            child = (ATPZSQNode) artificialLeafNode.getChild(chosen);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
        //cache child so we can find it in getChildList later
        artificialLeafNode.addChild(child);
        return child;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public double getRolloutOutcome(final ATPZSQNode leafNode) {
        // TODO: perform a rollout to sample an outcome from the true leaves under this node and return its utility.
        //       remember that if this node is terminal you can just ask the utility function otherwise you need
        //       to perform a full rollout (by playing the game until completion). See
        //       {@link ATPZSMCTSAgent}'s documentation on this.
        
        //find root node and current team
        Node root = leafNode;
        while (true) {
            Node parent = root.getParent();
            if (parent == null) {
                break;
            }
            root = parent;

        }
        Owner myTeam = ((GameView) root.getState()).getCurrentTeam();

        //find winner and return utility
        GameView leafState = (GameView) leafNode.getState();
        Owner winner;
        if (leafNode.isTerminal()) {
            winner = leafState.getOutcome();
        } else {
            List<Action> legal = new ArrayList<>();
            Iterator<Action> moves = leafState.getActionIterator();
            while (moves.hasNext()) {
                legal.add(moves.next());
            }
            this.firstRolloutAction = legal.get(this.getRandom().nextInt(legal.size()));
            long t = this.getMaxThiningTimeInMs();
            try {
                Node afterFirst = leafNode.getChild(this.firstRolloutAction);
                GameView afterState = (GameView) afterFirst.getState();
                if (afterFirst.isTerminal()) {
                    winner = afterState.getOutcome();
                } else {
                    //random moves for both teams until game ends
                    GenericGame finished = afterState.getMutableInstance(new RandomAgent(0,t), new RandomAgent(1,t)).playUntilCompletion();
                    winner = ((GameView) finished).getOutcome();
                }
            } catch (Exception e) {
                throw new RuntimeException(e);
            }
        }
        //score in our pov
        if (winner == null) {
            return 0.0;
        } else if (winner == myTeam) {
            return 100.0;
        } else {
            return -100.0;
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void backupStatistics(final ATPZSQNode leafNode, double rolloutOutcomeUtility) {
        // TODO: walk back up the path from your new leaf to the root updating statistics for each node in the path
        //       on the way. See {@link ATPZSMCTSAgent}'s documentation on this.
        
        Action first = this.firstRolloutAction;
        this.firstRolloutAction = null;
        //terminal nodes know their exact utility
        if (leafNode.isTerminal()) {
            first = null;
            leafNode.setTerminalUtility(rolloutOutcomeUtility);
        }
        //walk from leaf up to the root, updating the results to each edge on the path
        ATPZSQNode child = leafNode; 
        //root has no incoming edg so nothing to update
        if (child.getParent() == null) {
            return;
        }
        if (first == null) {
            child.addSample(child.getLastAction(), rolloutOutcomeUtility);
        } else {
            child.addSample(first, rolloutOutcomeUtility);
        }
        while (true) {
            ATPZSQNode parent = (ATPZSQNode) child.getParent();
            if (parent == null) {
                break;
            }
            //update parent with rollout outcome utility of child
            parent.addSample(child.getLastAction(), rolloutOutcomeUtility);
            child = parent;
        }
    }

    /**
     * This is where your Upper-Confidenct Tree (UCT) MCTS algorithm will go. When called, you should repeatedly
     * perform the four steps of the MCTS algorithm until you run out of resources.
     *
     * @param   rootNode    The root of the game tree
     * @return  A child of the root. {@link Node} instances contain incoming edges as discussed in class, so you want
     *          to return the child of the root that contains the action you want your {@link Agent} to emit.
     */
    @Override
    public ATPZSQNode treeSearch(final ATPZSQNode rootNode) {
        // TODO: as the javadoc string says, perform the four steps of MCTS until you run out of resources.
        //       Make sure you return the best child of the root for you!
        
        //stop at 80% of time budget so we have time to pick the move
        long deadline = System.currentTimeMillis() + (long) (this.getMaxThiningTimeInMs() * .8);
        //MCTS steps
        while (System.currentTimeMillis() < deadline) {
            ATPZSQNode leaf = this.selectArtificialLeaf(rootNode);
            ATPZSQNode child = this.chooseChild(leaf);
            double utility = this.getRolloutOutcome(child);
            this.backupStatistics(child, utility);
        }
        //play move with the highest average q at the root
        ATPZSQNode bestChild = null; 
        double bestQ = Double.NEGATIVE_INFINITY;
        //compare only the children that were actually sampled
        for (Node node : rootNode.getChildList()) {
            Action a = node.getLastAction();
            if (rootNode.getNumSamples(a) ==0) {
                continue;
            }
            double q = rootNode.getAverageQValue(a);
            if (q > bestQ) {
                bestQ = q;
                bestChild = (ATPZSQNode) node;
            }
        }
        //if the search never ran, just choose a random move
        if (bestChild == null) { 
                bestChild = this.chooseChild(rootNode);
        }  
        return bestChild;
    }
}
