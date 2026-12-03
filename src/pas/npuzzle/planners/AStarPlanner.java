package src.pas.npuzzle.planners;


// SYSTEM IMPORTS
import edu.bu.pas.npuzzle.graph.Edge;
import edu.bu.pas.npuzzle.graph.Path;
import edu.bu.pas.npuzzle.graph.Vertex;
import edu.bu.pas.npuzzle.planners.Heuristic;
import edu.bu.pas.npuzzle.planners.Planner;

import java.util.Collection;
import java.util.Queue;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedList;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;


// JAVA PROJECT IMPORTS


public class AStarPlanner implements Planner {

    // object that represents the heuristic function used by this AStarPlanner
    private final Heuristic heuristic;

    public AStarPlanner(final Heuristic heuristic) {
        this.heuristic = heuristic;
    }

    public Heuristic getHeuristic() { return this.heuristic; }

    public Path<Vertex> plan(final Vertex src, final Collection<Vertex> dsts) {
        // TODO: use the A* algorithm to find the shortest path from 'src' to the closest vertex in 'dsts'.
        //       Specifically (see the documentation for Planner::plan for more details), if there are n vertices
        //       in 'dsts' then the path your return from this method should be the smallest of the n shortest paths
        //       (one shortest path from 'src' per vertex in 'dsts').
        final Set<Vertex> goals = new HashSet<>(dsts);
        //Priority queue that returns the path with lowest f value. 
        final PriorityQueue<Path<Vertex>> frontier = new PriorityQueue<>((a,b) -> {
            int cmp = Float.compare(a.getTrueCost() + a.getEstimatedPathCostToGoal(), b.getTrueCost() + b.getEstimatedPathCostToGoal());
            if (cmp != 0) {return cmp; }
            //Breaks ties with path that traveled furthest so far. 
            return Float.compare(b.getTrueCost(), a.getTrueCost());    
        });
        //Map to keep track of best cost and set to keep track of closed verticse
        final Map<Vertex, Float> bestCost = new HashMap<>();
        final Set<Vertex> closed = new HashSet<>();

        //Initialize frontier with source vertex and heuristic value to closest goal vertex
        double srcH = Double.POSITIVE_INFINITY;
        for(Vertex g : goals) {
            srcH = Math.min(srcH, this.getHeuristic().getValue(src,g));
        }
        Path<Vertex> start = new Path<>(src);
        start.setEstimatedPathCostToGoal((float)srcH);
        frontier.add(start);
        bestCost.put(src, 0f);
        
        //Pulls the path with the lowest f value from frontier and expands path.
        while(!frontier.isEmpty()) {
            //pulls best path so far
            Path<Vertex> current = frontier.poll();
            //gets the vertex from the end of the best path(current), so we can expand from v.
            Vertex v = current.getDestination();

            //sanity check to see if vertex is closed already
            if(closed.contains(v)) { continue; }
            //if v is goal, return the path
            if(goals.contains(v)) {return current; }

            closed.add(v);
            //Expand the current path by adding all outgoing edges from vertex v to frontier 
            for(Edge e: v.getOutgoingEdges()) {
                Vertex u = e.apply(v);
                //skips invalid moves and vertices whose shortest path is already found
                if(u == null || closed.contains(u)) { continue; }

                float edgeCost = (float)e.getWeight();
                float newCost = current.getTrueCost() + edgeCost;
                //only add u if route is cheaper than any found so far
                if(newCost < bestCost.getOrDefault(u, Float.POSITIVE_INFINITY)) {
                    bestCost.put(u, newCost);
                    // calculates heuristic value to closest goal 
                    double h = Double.POSITIVE_INFINITY;
                    for(Vertex g : goals) {
                        h = Math.min(h, this.getHeuristic().getValue(u, g));
                    }
                    //extend current path to u
                    frontier.add(new Path<>(u, edgeCost, (float)h, current));
                }
            }
        }
        return null;
    }

    public Queue<Edge> toEdges(final Path<Vertex> path) {
        // TODO: convert the Path of vertices into an executable queue of actions.
        //       Specifically (see the documentation for Planner::toEdges and the Path datatype), the queue of actions
        //       you return should, if executed in the order defined by the queue (e.g. iterating over the queue)
        //       take one from the source of the path to the destination of that path.
        LinkedList<Edge> edges = new LinkedList<>();
        Path<Vertex> current = path;
        //walk from goal back to start to get path in correct order
        while(current != null && current.getParentPath() != null) {
            Path<Vertex> parent = current.getParentPath();
            edges.addFirst(parent.getDestination().getEdgeTo(current.getDestination()));
            current = parent;
        }
        return edges;
    }

}

