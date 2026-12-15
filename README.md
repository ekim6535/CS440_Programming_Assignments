CS440 is a course that introduces AI search and machine learning in a game context. Students used their knowledge of machine learning, which was gained throughout the course, to create agents 
that could play games. The three main programming assignments that we were given involved the n-puzzle game, hex, and chess. The n-puzzle game used A*, a heuristic based search algorithm to 
view current states and heuristics of remaining costs to calculate shortest paths to a sorted n-puzzle board. The hex game used a monte-carlo tree search using UCT (Upper Confidence bounds 
applied to Trees), performing many rollouts for each current state and using stored stats of rollouts to choose next moves. The Exploration/Exploitation tradeoff was vital in this project.
Finally, for chess, I combined reinforcement learning (to train the agent using previous games) with a neural network (a feedforward network with a sigmoid output that told us the 
probability of winning), an alpha beta search (the learned network scored positions using an alpha beta search), and a knowledge of chess principles (i.e. take control of the center, keep 
knights centered, advance pawns, don't lose high value pieces). 
