# CS440 Programming Assignments

CS440 (Intro to Artificial Intelligence, Boston University) is a course that introduces AI search and machine learning in a game context. Students used the search and machine learning techniques taught throughout the course to create agents that could play games. This repo holds my three main programming assignments, written in Java: the n-puzzle, Hex, and chess.

The game engines, opponent agents, and unit tests were provided by the course (the jars in `lib/` and the files in `tests/`). The agents in `src/pas/` are my work.

## N-Puzzle: A* Search

**Code:** [`src/pas/npuzzle/planners/AStarPlanner.java`](src/pas/npuzzle/planners/AStarPlanner.java), [`src/pas/npuzzle/agents/NPuzzleAgent.java`](src/pas/npuzzle/agents/NPuzzleAgent.java)

The n-puzzle agent uses A*, a search algorithm that expands board states in order of the cost so far plus a heuristic estimate of the remaining cost, to find the shortest path to a solved board. The heuristic is Manhattan distance: the sum of how many rows and columns each tile is from its goal square. It never overestimates the true number of moves, so A* still finds the shortest solution.

**Results:** With the Manhattan heuristic, 4x4 puzzles scrambled 40 moves are solved in under a second. Without a heuristic, the same puzzles ran out of memory after 83 seconds.

## Hex: Monte Carlo Tree Search (UCT)

**Code:** [`src/pas/hex/agents/UCTAgent.java`](src/pas/hex/agents/UCTAgent.java)

The Hex agent uses Monte Carlo tree search with UCT (Upper Confidence bounds applied to Trees). It performs many random rollouts from the current state and uses the stored statistics of those rollouts to choose its next move. The UCB rule balances exploring rarely tried moves against exploiting moves that have done well, and tuning that exploration/exploitation tradeoff was vital in this project.

**Results:** The agent beats a random opponent. Against the course's Easy and Medium opponents (2 seconds per move), it wins on 5x5 boards when it moves first but struggles on 7x7 boards, where faster and smarter rollouts would help.

## Chess: Reinforcement Learning + Neural Network + Alpha-Beta Search

**Code:** [`src/pas/chess/agents/ChessAgent.java`](src/pas/chess/agents/ChessAgent.java), [`src/pas/chess/senses/MySensorArray.java`](src/pas/chess/senses/MySensorArray.java), [`src/pas/chess/rewards/MyRewardFunction.java`](src/pas/chess/rewards/MyRewardFunction.java), [`src/pas/chess/CurriculumTrainer.java`](src/pas/chess/CurriculumTrainer.java), [`src/pas/chess/ParallelTrain.java`](src/pas/chess/ParallelTrain.java)

For chess, I combined:

- **Reinforcement learning:** the agent trains on positions from games of self-play and games against Stockfish, stored in a replay buffer. Training follows a curriculum against stronger and stronger opponents and was run on BU's Shared Computing Cluster (`train_chess.qsub`).
- **A neural network:** a feedforward network with a sigmoid output that predicts the probability of white winning. The final trained weights are in `params.model`.
- **Alpha-beta search:** uses the learned network to score positions.
- **Chess principles:** hand-built features fed into the network, such as center control, knight placement, pawn advancement, and material, so high-value pieces aren't lost.

## How to Run

Requires Java 17+. Run everything from the repo's root folder (macOS/Linux; on Windows use `;` instead of `:` in the classpath).

```bash
# N-Puzzle: compile and run the unit tests
javac -cp "./lib/*:." @npuzzle.srcs tests/pas/npuzzle/*.java tests/pas/npuzzle/*/*.java
java -cp "./lib/*:." tests.pas.npuzzle.RunAllTests

# Hex: play 5 games of my UCT agent against the course's Medium opponent
javac -cp "./lib/*:." @hex.srcs
java -cp "./lib/*:." edu.bu.pas.hex.SilentMain -e 5 -d 5 src.pas.hex.agents.UCTAgent edu.bu.pas.hex.agents.MediumAgent

# Chess: play one game of my agent (white, using params.model) against a random opponent
javac -cp "./lib/*:." @chess.srcs
java -cp "./lib/*:." edu.bu.pas.chess.SilentMain -t 200 src.pas.chess.agents.ChessAgent edu.bu.pas.chess.agents.RandomAgent
```

Each game has a visual version too: replace `SilentMain` with `DebugMain`.
