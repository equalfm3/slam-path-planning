"""Artificial potential field for local path planning.

Combines an attractive potential pulling the robot toward the goal
with repulsive potentials pushing it away from obstacles. The robot
follows the negative gradient of the total potential. Simple and
reactive, but susceptible to local minima.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class PotentialFieldConfig:
    """Configuration for the potential field planner.

    Attributes:
        k_att: Attractive potential gain.
        k_rep: Repulsive potential gain.
        rho_0: Obstacle influence distance (beyond this, no repulsion).
        step_size: Gradient descent step size.
        goal_threshold: Distance to goal for convergence.
        max_steps: Maximum planning steps.
    """

    k_att: float = 1.0
    k_rep: float = 100.0
    rho_0: float = 2.0
    step_size: float = 0.1
    goal_threshold: float = 0.2
    max_steps: int = 1000


def attractive_potential(
    position: NDArray[np.float64], goal: NDArray[np.float64], k_att: float
) -> float:
    """Compute quadratic attractive potential: U_att = 0.5 * k_att * ||pos - goal||^2."""
    return 0.5 * k_att * float(np.sum((position - goal) ** 2))


def attractive_gradient(
    position: NDArray[np.float64], goal: NDArray[np.float64], k_att: float
) -> NDArray[np.float64]:
    """Gradient of attractive potential: k_att * (position - goal)."""
    return k_att * (position - goal)


def repulsive_potential(
    position: NDArray[np.float64], obstacle: NDArray[np.float64],
    radius: float, k_rep: float, rho_0: float,
) -> float:
    """Repulsive potential: 0.5*k_rep*(1/rho - 1/rho_0)^2 if rho <= rho_0, else 0."""
    dist = max(float(np.linalg.norm(position - obstacle)) - radius, 0.01)
    if dist > rho_0:
        return 0.0
    return 0.5 * k_rep * (1.0 / dist - 1.0 / rho_0) ** 2


def repulsive_gradient(
    position: NDArray[np.float64], obstacle: NDArray[np.float64],
    radius: float, k_rep: float, rho_0: float,
) -> NDArray[np.float64]:
    """Gradient of repulsive potential from one obstacle."""
    diff = position - obstacle
    dist_center = float(np.linalg.norm(diff))
    if dist_center < 1e-6:
        return np.zeros(2)
    rho = max(dist_center - radius, 0.01)
    if rho > rho_0:
        return np.zeros(2)
    magnitude = -k_rep * (1.0 / rho - 1.0 / rho_0) / (rho**2)
    return magnitude * (diff / dist_center)


class PotentialFieldPlanner:
    """Artificial potential field planner for 2D navigation.

    Computes a path by following the negative gradient of the combined
    attractive + repulsive potential field.

    Attributes:
        config: Planner configuration.
        obstacles: List of (center_x, center_y, radius) obstacles.
    """

    def __init__(
        self,
        config: PotentialFieldConfig | None = None,
        obstacles: list[tuple[float, float, float]] | None = None,
    ) -> None:
        """Initialize the planner.

        Args:
            config: Planner configuration.
            obstacles: List of circular obstacles.
        """
        self.config = config or PotentialFieldConfig()
        self.obstacles = obstacles or []

    def total_potential(
        self, position: NDArray[np.float64], goal: NDArray[np.float64]
    ) -> float:
        """Compute total potential at a position.

        Args:
            position: Current position.
            goal: Goal position.

        Returns:
            Total potential value.
        """
        u = attractive_potential(position, goal, self.config.k_att)
        for cx, cy, r in self.obstacles:
            u += repulsive_potential(
                position, np.array([cx, cy]), r, self.config.k_rep, self.config.rho_0
            )
        return u

    def total_gradient(
        self, position: NDArray[np.float64], goal: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Compute total potential gradient at a position.

        Args:
            position: Current position.
            goal: Goal position.

        Returns:
            2D gradient vector.
        """
        grad = attractive_gradient(position, goal, self.config.k_att)
        for cx, cy, r in self.obstacles:
            grad += repulsive_gradient(
                position, np.array([cx, cy]), r, self.config.k_rep, self.config.rho_0
            )
        return grad

    def plan(
        self, start: NDArray[np.float64], goal: NDArray[np.float64]
    ) -> tuple[list[NDArray[np.float64]], bool]:
        """Plan a path using gradient descent on the potential field.

        Args:
            start: Start position [x, y].
            goal: Goal position [x, y].

        Returns:
            Tuple of (path waypoints, reached_goal).
        """
        path = [start.copy()]
        position = start.copy()

        for step in range(self.config.max_steps):
            if float(np.linalg.norm(position - goal)) < self.config.goal_threshold:
                path.append(goal.copy())
                return path, True

            grad = self.total_gradient(position, goal)
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm < 1e-8:
                # Stuck in local minimum — add random perturbation
                position += np.random.default_rng(step).normal(0, 0.1, size=2)
                continue

            # Normalize and step
            direction = -grad / grad_norm
            position = position + self.config.step_size * direction
            path.append(position.copy())

        return path, False

    def compute_field(
        self,
        goal: NDArray[np.float64],
        bounds: tuple[float, float, float, float],
        resolution: float = 0.2,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Compute the potential field over a grid for visualization.

        Args:
            goal: Goal position.
            bounds: (x_min, x_max, y_min, y_max).
            resolution: Grid spacing.

        Returns:
            Tuple of (X meshgrid, Y meshgrid, potential values).
        """
        x_min, x_max, y_min, y_max = bounds
        xs = np.arange(x_min, x_max, resolution)
        ys = np.arange(y_min, y_max, resolution)
        X, Y = np.meshgrid(xs, ys)
        U = np.zeros_like(X)

        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                pos = np.array([X[i, j], Y[i, j]])
                U[i, j] = self.total_potential(pos, goal)

        # Clamp for visualization
        U = np.clip(U, 0, np.percentile(U, 95))
        return X, Y, U


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Potential field planning demo")
    parser.add_argument("--start", type=str, default="0.5,0.5", help="Start x,y")
    parser.add_argument("--goal", type=str, default="9.0,9.0", help="Goal x,y")
    args = parser.parse_args()

    start = np.array([float(x) for x in args.start.split(",")])
    goal = np.array([float(x) for x in args.goal.split(",")])

    obstacles = [
        (3.0, 5.0, 0.8), (7.0, 3.0, 0.8), (7.0, 7.0, 0.8),
    ]

    config = PotentialFieldConfig(k_att=5.0, k_rep=50.0, rho_0=1.5, step_size=0.15)
    planner = PotentialFieldPlanner(config, obstacles)

    print("=== Potential Field Planning Demo ===\n")
    path, reached = planner.plan(start, goal)
    length = sum(float(np.linalg.norm(path[i+1] - path[i]))
                  for i in range(len(path) - 1))

    print(f"Start: ({start[0]:.1f}, {start[1]:.1f})")
    print(f"Goal:  ({goal[0]:.1f}, {goal[1]:.1f})")
    print(f"Reached goal: {reached}")
    print(f"Path length:  {length:.2f}")
    print(f"Waypoints:    {len(path)}")

    # Show potential at key points
    print("\nPotential values along path:")
    for i in range(0, len(path), max(1, len(path) // 8)):
        p = path[i]
        u = planner.total_potential(p, goal)
        print(f"  ({p[0]:5.2f}, {p[1]:5.2f}) -> U = {u:.3f}")
