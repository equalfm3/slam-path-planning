"""A* search on occupancy grids.

Finds the shortest collision-free path on a 2D grid using A* with
configurable heuristics (Euclidean, Manhattan, Octile). Supports
8-connected grids with diagonal movement costs of sqrt(2).
"""

from __future__ import annotations

import argparse
import heapq
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray


@dataclass(order=True)
class AStarNode:
    """Priority queue node for A* search.

    Attributes:
        f_cost: Total estimated cost f = g + h.
        g_cost: Actual cost from start.
        position: (row, col) grid cell.
        parent: Parent node for path reconstruction.
    """

    f_cost: float
    g_cost: float = field(compare=False)
    position: tuple[int, int] = field(compare=False)
    parent: AStarNode | None = field(default=None, compare=False, repr=False)


def euclidean_heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Euclidean distance heuristic (admissible for any movement).

    Args:
        a: Current cell (row, col).
        b: Goal cell (row, col).

    Returns:
        Euclidean distance.
    """
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def manhattan_heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Manhattan distance heuristic (admissible for 4-connected grids).

    Args:
        a: Current cell.
        b: Goal cell.

    Returns:
        Manhattan distance.
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def octile_heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Octile distance heuristic (admissible for 8-connected grids).

    Args:
        a: Current cell.
        b: Goal cell.

    Returns:
        Octile distance.
    """
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)


# 8-connected neighbors: (delta_row, delta_col, cost)
NEIGHBORS_8 = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
]


def astar_search(
    grid: NDArray[np.float64],
    start: tuple[int, int],
    goal: tuple[int, int],
    heuristic: Callable[[tuple[int, int], tuple[int, int]], float] | None = None,
    occupancy_threshold: float = 0.7,
    allow_diagonal: bool = True,
) -> tuple[list[tuple[int, int]], float, int]:
    """Run A* search on an occupancy grid.

    Args:
        grid: 2D occupancy probability grid (values in [0, 1] or log-odds).
        start: Start cell (row, col).
        goal: Goal cell (row, col).
        heuristic: Heuristic function. Defaults to octile for diagonal, manhattan otherwise.
        occupancy_threshold: Cells above this are obstacles.
        allow_diagonal: Whether to allow 8-connected movement.

    Returns:
        Tuple of (path as list of cells, total cost, nodes expanded).
        Path is empty if no path exists.
    """
    rows, cols = grid.shape

    if heuristic is None:
        heuristic = octile_heuristic if allow_diagonal else manhattan_heuristic

    neighbors = NEIGHBORS_8 if allow_diagonal else NEIGHBORS_8[:4]

    def is_valid(r: int, c: int) -> bool:
        return 0 <= r < rows and 0 <= c < cols and grid[r, c] < occupancy_threshold

    if not is_valid(*start) or not is_valid(*goal):
        return [], 0.0, 0

    h = heuristic(start, goal)
    start_node = AStarNode(f_cost=h, g_cost=0.0, position=start)
    open_set: list[AStarNode] = [start_node]
    closed_set: set[tuple[int, int]] = set()
    g_scores: dict[tuple[int, int], float] = {start: 0.0}
    expanded = 0

    while open_set:
        current = heapq.heappop(open_set)

        if current.position == goal:
            # Reconstruct path
            path: list[tuple[int, int]] = []
            node: AStarNode | None = current
            while node is not None:
                path.append(node.position)
                node = node.parent
            return path[::-1], current.g_cost, expanded

        if current.position in closed_set:
            continue
        closed_set.add(current.position)
        expanded += 1

        for dr, dc, cost in neighbors:
            nr, nc = current.position[0] + dr, current.position[1] + dc
            neighbor_pos = (nr, nc)

            if not is_valid(nr, nc) or neighbor_pos in closed_set:
                continue

            # Check diagonal corner-cutting
            if abs(dr) + abs(dc) == 2:
                if not is_valid(current.position[0] + dr, current.position[1]) or \
                   not is_valid(current.position[0], current.position[1] + dc):
                    continue

            tentative_g = current.g_cost + cost
            if tentative_g < g_scores.get(neighbor_pos, float("inf")):
                g_scores[neighbor_pos] = tentative_g
                h_val = heuristic(neighbor_pos, goal)
                neighbor_node = AStarNode(
                    f_cost=tentative_g + h_val,
                    g_cost=tentative_g,
                    position=neighbor_pos,
                    parent=current,
                )
                heapq.heappush(open_set, neighbor_node)

    return [], 0.0, expanded


def smooth_path(
    path: list[tuple[int, int]], grid: NDArray[np.float64],
    occupancy_threshold: float = 0.7,
) -> list[tuple[int, int]]:
    """Simplify a grid path by removing unnecessary waypoints.

    Uses line-of-sight checks to skip intermediate points where
    a straight line is collision-free.

    Args:
        path: Original A* path.
        grid: Occupancy grid.
        occupancy_threshold: Obstacle threshold.

    Returns:
        Simplified path with fewer waypoints.
    """
    if len(path) <= 2:
        return path

    from src.mapping.ray_casting import bresenham_line

    smoothed = [path[0]]
    current_idx = 0

    while current_idx < len(path) - 1:
        # Find the farthest visible point
        farthest = current_idx + 1
        for check_idx in range(len(path) - 1, current_idx, -1):
            r0, c0 = path[current_idx]
            r1, c1 = path[check_idx]
            cells = bresenham_line(c0, r0, c1, r1)
            clear = all(
                grid[r, c] < occupancy_threshold
                for r, c in cells
                if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]
            )
            if clear:
                farthest = check_idx
                break
        smoothed.append(path[farthest])
        current_idx = farthest

    return smoothed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A* path planning demo")
    parser.add_argument("--size", type=int, default=30, help="Grid size")
    parser.add_argument("--start", type=str, default="1,1", help="Start cell r,c")
    parser.add_argument("--goal", type=str, default="0,0", help="Goal cell r,c")
    args = parser.parse_args()

    from src.mapping.map_io import create_test_map, grid_to_ascii
    from src.mapping.map_io import log_odds_to_probability

    start = tuple(int(x) for x in args.start.split(","))
    goal_parts = args.goal.split(",")
    goal = tuple(int(x) for x in goal_parts)
    # Default goal to near bottom-right if 0,0
    if goal == (0, 0) and args.goal == "0,0":
        goal = (args.size - 2, args.size - 2)

    print("=== A* Path Planning Demo ===\n")

    grid_lo = create_test_map(args.size, args.size, num_obstacles=6, seed=42)
    # Ensure start and goal are free
    grid_lo[start[0], start[1]] = -2.0
    grid_lo[goal[0], goal[1]] = -2.0

    # Convert to probability for A*
    grid_prob = 1.0 - 1.0 / (1.0 + np.exp(grid_lo))

    path, cost, expanded = astar_search(grid_prob, start, goal)

    if path:
        print(f"Path found: {len(path)} cells, cost={cost:.2f}, expanded={expanded}")
        smoothed = smooth_path(path, grid_prob)
        print(f"Smoothed:   {len(smoothed)} waypoints\n")

        ascii_map = grid_to_ascii(grid_lo, robot_cell=start, path_cells=path)
        print(ascii_map)
    else:
        print(f"No path found! Expanded {expanded} nodes.")
        print("Try a different seed or fewer obstacles.\n")
        ascii_map = grid_to_ascii(grid_lo, robot_cell=start)
        print(ascii_map)
