CS440 is a course that introduces AI search and machine learning in a game
  context. Students used the search and machine learning techniques taught
  throughout the course to create agents that could play games. The three main
  programming assignments that we were given involved the n-puzzle game, hex,
  and chess. The n-puzzle game used A*, a search algorithm that expands board 
  states in order of the cost so far plus a heuristic estimate of the remaining 
  cost, to find the shortest path to a solved n-puzzle board. The hex game used 
  a Monte Carlo tree search using UCT (Upper Confidence bounds applied to 
  Trees), performing many rollouts from the current state and using the stored 
  stats of those rollouts to choose the next move. The exploration/exploitation 
  tradeoff was vital in this project. Finally, for chess, I combined 
  reinforcement learning (training the agent on positions from games of 
  self-play and games against Stockfish, stored in a replay buffer) with a 
  neural network (a feedforward network with a sigmoid output that predicts the 
  probability of white winning), an alpha-beta search (which uses the learned 
  network to score positions), and knowledge of chess principles (hand-built 
  features fed into the network, such as center control, knight placement, pawn 
  advancement, and material so high-value pieces aren't lost).
