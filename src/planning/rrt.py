"""RRT and RRT* sampling-based path planning in continuous space.

Builds a tree of collision-free paths by sampling random configurations
and extending the nearest node. RRT* adds rewiring for asymptotic optimality.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class RRTNode:
    """A node in the RRT tree.

    Attributes:
        position: 2D position [x, y].
        parent: Index of parent node (-1 for root).
        cost: Cost from root to this node.
    """

    position: NDArray[np.float64]
    parent: int = -1
    cost: float = 0.0


@dataclass
class RRTConfig:
    """Configuration for RRT/RRT* planner.

    Attributes:
        bounds: ((x_min, x_max), (y_min, y_max)) workspace bounds.
        step_size: Maximum extension distance per step.
        goal_threshold: Distance to goal for success.
        goal_bias: Probability of sampling the goal directly.
        max_iterations: Maximum number of samples.
        rewire_radius: Base radius for RRT* rewiring (None = auto).
    """

    bounds: tuple[tuple[float, float], tuple[float, float]] = ((0, 10), (0, 10))
    step_size: float = 0.5
    goal_threshold: float = 0.5
    goal_bias: float = 0.1
    max_iterations: int = 5000
    rewire_radius: float | None = None


class ObstacleSet:
    """Collection of circular obstacles for collision checking."""

    def __init__(self, obstacles: list[tuple[float, float, float]] | None = None) -> None:
        """Initialize with list of (cx, cy, radius) obstacles."""
        self.obstacles = obstacles or []

    def is_collision_free_point(self, point: NDArray[np.float64]) -> bool:
        """Check if a point doesn't collide with any obstacle."""
        for cx, cy, r in self.obstacles:
            if (point[0] - cx) ** 2 + (point[1] - cy) ** 2 <= r**2:
                return False
        return True

    def is_collision_free_edge(
        self, p1: NDArray[np.float64], p2: NDArray[np.float64], resolution: float = 0.05
    ) -> bool:
        """Check if a line segment is collision-free by sampling along it."""
        dist = float(np.linalg.norm(p2 - p1))
        if dist < 1e-9:
            return self.is_collision_free_point(p1)
        steps = max(2, int(dist / resolution))
        for i in range(steps + 1):
            point = p1 + (i / steps) * (p2 - p1)
            if not self.is_collision_free_point(point):
                return False
        return True


class RRTPlanner:
    """RRT and RRT* planner for 2D continuous space.

    Attributes:
        config: Planner configuration.
        obstacles: Obstacle set for collision checking.
        nodes: List of tree nodes.
    """

    def __init__(self, config: RRTConfig, obstacles: ObstacleSet) -> None:
        """Initialize the planner."""
        self.config = config
        self.obstacles = obstacles
        self.nodes: list[RRTNode] = []
        self._rng = np.random.default_rng(42)

    def _sample(self, goal: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sample a random point, with goal bias."""
        if self._rng.random() < self.config.goal_bias:
            return goal.copy()
        (xmin, xmax), (ymin, ymax) = self.config.bounds
        return np.array([self._rng.uniform(xmin, xmax), self._rng.uniform(ymin, ymax)])

    def _nearest(self, point: NDArray[np.float64]) -> int:
        """Find the nearest node index to a point."""
        dists = [float(np.linalg.norm(n.position - point)) for n in self.nodes]
        return int(np.argmin(dists))

    def _steer(self, from_pos: NDArray[np.float64], to_pos: NDArray[np.float64]) -> NDArray[np.float64]:
        """Steer from one point toward another, limited by step size."""
        diff = to_pos - from_pos
        dist = float(np.linalg.norm(diff))
        if dist <= self.config.step_size:
            return to_pos.copy()
        return from_pos + (diff / dist) * self.config.step_size

    def _near_indices(self, point: NDArray[np.float64], radius: float) -> list[int]:
        """Find all node indices within a radius."""
        return [i for i, n in enumerate(self.nodes)
                if float(np.linalg.norm(n.position - point)) <= radius]

    def plan_rrt(self, start: NDArray[np.float64], goal: NDArray[np.float64]) -> list[NDArray[np.float64]] | None:
        """Plan a path using basic RRT. Returns waypoints or None."""
        self.nodes = [RRTNode(position=start.copy())]
        for _ in range(self.config.max_iterations):
            x_rand = self._sample(goal)
            nearest_idx = self._nearest(x_rand)
            x_near = self.nodes[nearest_idx].position
            x_new = self._steer(x_near, x_rand)

            if self.obstacles.is_collision_free_edge(x_near, x_new):
                cost = self.nodes[nearest_idx].cost + float(np.linalg.norm(x_new - x_near))
                self.nodes.append(RRTNode(position=x_new, parent=nearest_idx, cost=cost))

                if float(np.linalg.norm(x_new - goal)) < self.config.goal_threshold:
                    return self._extract_path(len(self.nodes) - 1)

        return None

    def plan_rrt_star(self, start: NDArray[np.float64], goal: NDArray[np.float64]) -> list[NDArray[np.float64]] | None:
        """Plan a path using RRT* with rewiring for asymptotic optimality."""
        self.nodes = [RRTNode(position=start.copy())]
        best_goal_idx: int | None = None
        best_goal_cost = float("inf")
        dim = 2

        for iteration in range(self.config.max_iterations):
            x_rand = self._sample(goal)
            nearest_idx = self._nearest(x_rand)
            x_near = self.nodes[nearest_idx].position
            x_new = self._steer(x_near, x_rand)

            if not self.obstacles.is_collision_free_edge(x_near, x_new):
                continue

            # Compute rewiring radius: gamma * (log(n)/n)^(1/d)
            n = len(self.nodes)
            if self.config.rewire_radius is not None:
                radius = self.config.rewire_radius
            else:
                gamma = 2.0 * (1 + 1 / dim) ** (1 / dim) * 2.0
                radius = min(
                    gamma * (math.log(max(n, 2)) / max(n, 2)) ** (1 / dim),
                    self.config.step_size * 3,
                )

            near_indices = self._near_indices(x_new, radius)

            # Choose best parent
            best_parent = nearest_idx
            best_cost = self.nodes[nearest_idx].cost + float(np.linalg.norm(x_new - x_near))

            for idx in near_indices:
                candidate_cost = self.nodes[idx].cost + float(
                    np.linalg.norm(x_new - self.nodes[idx].position)
                )
                if candidate_cost < best_cost and self.obstacles.is_collision_free_edge(
                    self.nodes[idx].position, x_new
                ):
                    best_parent = idx
                    best_cost = candidate_cost

            new_node = RRTNode(position=x_new, parent=best_parent, cost=best_cost)
            new_idx = len(self.nodes)
            self.nodes.append(new_node)

            # Rewire nearby nodes through new node
            for idx in near_indices:
                rewire_cost = best_cost + float(
                    np.linalg.norm(self.nodes[idx].position - x_new)
                )
                if rewire_cost < self.nodes[idx].cost and self.obstacles.is_collision_free_edge(
                    x_new, self.nodes[idx].position
                ):
                    self.nodes[idx].parent = new_idx
                    self.nodes[idx].cost = rewire_cost

            # Check goal
            dist_to_goal = float(np.linalg.norm(x_new - goal))
            if dist_to_goal < self.config.goal_threshold and best_cost < best_goal_cost:
                best_goal_idx = new_idx
                best_goal_cost = best_cost

        if best_goal_idx is not None:
            return self._extract_path(best_goal_idx)
        return None

    def _extract_path(self, goal_idx: int) -> list[NDArray[np.float64]]:
        """Trace back from goal node to root."""
        path: list[NDArray[np.float64]] = []
        idx = goal_idx
        while idx >= 0:
            path.append(self.nodes[idx].position)
            idx = self.nodes[idx].parent
        return path[::-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RRT/RRT* path planning demo")
    parser.add_argument("--samples", type=int, default=3000, help="Max samples")
    parser.add_argument("--start", type=str, default="0.5,0.5", help="Start x,y")
    parser.add_argument("--goal", type=str, default="9.5,9.5", help="Goal x,y")
    args = parser.parse_args()

    start = np.array([float(x) for x in args.start.split(",")])
    goal = np.array([float(x) for x in args.goal.split(",")])

    obstacles = ObstacleSet([
        (3.0, 3.0, 1.0), (5.0, 5.0, 1.5), (7.0, 3.0, 0.8),
        (2.0, 7.0, 1.0), (8.0, 7.0, 1.2), (5.0, 1.5, 0.7),
    ])

    config = RRTConfig(max_iterations=args.samples, step_size=0.5)

    print("=== RRT Path Planning Demo ===\n")
    planner = RRTPlanner(config, obstacles)
    path_rrt = planner.plan_rrt(start, goal)
    if path_rrt:
        length = sum(float(np.linalg.norm(path_rrt[i+1] - path_rrt[i]))
                      for i in range(len(path_rrt) - 1))
        print(f"RRT:  {len(path_rrt)} waypoints, length={length:.2f}, "
              f"tree={len(planner.nodes)} nodes")
    else:
        print("RRT:  No path found")

    print("\n=== RRT* Path Planning Demo ===\n")
    planner2 = RRTPlanner(config, obstacles)
    path_star = planner2.plan_rrt_star(start, goal)
    if path_star:
        length = sum(float(np.linalg.norm(path_star[i+1] - path_star[i]))
                      for i in range(len(path_star) - 1))
        print(f"RRT*: {len(path_star)} waypoints, length={length:.2f}, "
              f"tree={len(planner2.nodes)} nodes")
    else:
        print("RRT*: No path found")
