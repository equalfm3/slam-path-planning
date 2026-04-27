"""Log-odds occupancy grid mapping.

Maintains a 2D grid where each cell stores the log-odds probability
of being occupied. Sensor observations update cells via Bayesian
inference in log-odds form, converting multiplication to addition
for numerical stability. Supports ray-casting-based updates from
range sensor data.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from src.mapping.ray_casting import bresenham_line


@dataclass
class GridConfig:
    """Configuration for an occupancy grid.

    Attributes:
        width: Grid width in cells.
        height: Grid height in cells.
        resolution: Cell size in meters.
        origin_x: World x-coordinate of grid origin.
        origin_y: World y-coordinate of grid origin.
        log_odds_prior: Prior log-odds (0 = 0.5 probability).
        log_odds_occ: Log-odds update for occupied cells.
        log_odds_free: Log-odds update for free cells.
        log_odds_max: Clamp ceiling to prevent saturation.
        log_odds_min: Clamp floor to prevent saturation.
    """

    width: int = 200
    height: int = 200
    resolution: float = 0.1
    origin_x: float = -10.0
    origin_y: float = -10.0
    log_odds_prior: float = 0.0
    log_odds_occ: float = 0.85
    log_odds_free: float = -0.4
    log_odds_max: float = 5.0
    log_odds_min: float = -5.0


class OccupancyGrid:
    """Log-odds occupancy grid with Bayesian sensor updates.

    Each cell stores a log-odds value representing the belief that
    the cell is occupied. Updates use the inverse sensor model:
    cells along a beam are marked free, the endpoint is marked occupied.

    Attributes:
        config: Grid configuration parameters.
        grid: 2D array of log-odds values.
    """

    def __init__(self, config: GridConfig | None = None) -> None:
        """Initialize the occupancy grid.

        Args:
            config: Grid configuration. Uses defaults if None.
        """
        self.config = config or GridConfig()
        self.grid = np.full(
            (self.config.height, self.config.width),
            self.config.log_odds_prior,
            dtype=np.float64,
        )

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates to grid cell indices.

        Args:
            x: World x-coordinate.
            y: World y-coordinate.

        Returns:
            (row, col) grid indices.
        """
        col = int((x - self.config.origin_x) / self.config.resolution)
        row = int((y - self.config.origin_y) / self.config.resolution)
        return row, col

    def grid_to_world(self, row: int, col: int) -> tuple[float, float]:
        """Convert grid cell indices to world coordinates (cell center).

        Args:
            row: Grid row index.
            col: Grid column index.

        Returns:
            (x, y) world coordinates.
        """
        x = self.config.origin_x + (col + 0.5) * self.config.resolution
        y = self.config.origin_y + (row + 0.5) * self.config.resolution
        return x, y

    def _in_bounds(self, row: int, col: int) -> bool:
        """Check if a cell is within grid bounds."""
        return 0 <= row < self.config.height and 0 <= col < self.config.width

    def get_probability(self, row: int, col: int) -> float:
        """Get occupancy probability for a cell.

        Args:
            row: Grid row.
            col: Grid column.

        Returns:
            Probability in [0, 1].
        """
        if not self._in_bounds(row, col):
            return 0.5
        return 1.0 - 1.0 / (1.0 + math.exp(self.grid[row, col]))

    def get_probability_map(self) -> NDArray[np.float64]:
        """Convert entire grid from log-odds to probability.

        Returns:
            2D array of occupancy probabilities.
        """
        return 1.0 - 1.0 / (1.0 + np.exp(self.grid))

    def update_beam(
        self,
        robot_x: float,
        robot_y: float,
        endpoint_x: float,
        endpoint_y: float,
        hit: bool = True,
    ) -> None:
        """Update the grid along a single sensor beam.

        Uses Bresenham ray tracing to mark cells along the beam as free,
        and the endpoint cell as occupied (if hit is True).

        Args:
            robot_x: Robot x position in world frame.
            robot_y: Robot y position in world frame.
            endpoint_x: Beam endpoint x in world frame.
            endpoint_y: Beam endpoint y in world frame.
            hit: Whether the beam hit an obstacle at the endpoint.
        """
        r0, c0 = self.world_to_grid(robot_x, robot_y)
        r1, c1 = self.world_to_grid(endpoint_x, endpoint_y)

        # Trace free cells along the beam
        cells = bresenham_line(c0, r0, c1, r1)
        for row, col in cells:
            if self._in_bounds(row, col):
                self.grid[row, col] = np.clip(
                    self.grid[row, col] + self.config.log_odds_free,
                    self.config.log_odds_min,
                    self.config.log_odds_max,
                )

        # Mark endpoint as occupied
        if hit and self._in_bounds(r1, c1):
            self.grid[r1, c1] = np.clip(
                self.grid[r1, c1] + self.config.log_odds_occ,
                self.config.log_odds_min,
                self.config.log_odds_max,
            )

    def update_scan(
        self,
        robot_x: float,
        robot_y: float,
        robot_theta: float,
        ranges: NDArray[np.float64],
        angle_min: float,
        angle_increment: float,
        max_range: float,
    ) -> int:
        """Update the grid from a full LiDAR scan.

        Args:
            robot_x: Robot x position.
            robot_y: Robot y position.
            robot_theta: Robot heading.
            ranges: Array of range measurements.
            angle_min: Angle of the first beam (relative to heading).
            angle_increment: Angle step between beams.
            max_range: Maximum valid range.

        Returns:
            Number of beams processed.
        """
        count = 0
        for i, r in enumerate(ranges):
            angle = robot_theta + angle_min + i * angle_increment
            if r <= 0 or r > max_range:
                continue
            ex = robot_x + r * math.cos(angle)
            ey = robot_y + r * math.sin(angle)
            hit = r < max_range * 0.99
            self.update_beam(robot_x, robot_y, ex, ey, hit=hit)
            count += 1
        return count

    def is_free(self, row: int, col: int, threshold: float = 0.3) -> bool:
        """Check if a cell is free (low occupancy probability).

        Args:
            row: Grid row.
            col: Grid column.
            threshold: Probability below which cell is considered free.

        Returns:
            True if the cell is free.
        """
        return self.get_probability(row, col) < threshold


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Occupancy grid mapping demo")
    parser.add_argument("--resolution", type=float, default=0.1, help="Cell size (m)")
    parser.add_argument("--range", type=float, default=10.0, help="Max sensor range")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    config = GridConfig(width=200, height=200, resolution=args.resolution)
    grid = OccupancyGrid(config)

    print("=== Occupancy Grid Mapping Demo ===\n")

    # Simulate a robot moving in a circle, observing walls
    walls = [
        ((-5, -5), (-5, 5)),   # Left wall
        ((-5, 5), (5, 5)),     # Top wall
        ((5, 5), (5, -5)),     # Right wall
        ((5, -5), (-5, -5)),   # Bottom wall
    ]

    num_steps = 100
    for step in range(num_steps):
        t = step * 2 * math.pi / num_steps
        rx, ry = 2 * math.cos(t), 2 * math.sin(t)
        theta = t + math.pi / 2

        # Simulate range scan
        num_beams = 60
        angle_min = -math.pi / 2
        angle_inc = math.pi / (num_beams - 1)
        ranges = np.full(num_beams, args.range)

        for i in range(num_beams):
            angle = theta + angle_min + i * angle_inc
            dx, dy = math.cos(angle), math.sin(angle)
            for (wx0, wy0), (wx1, wy1) in walls:
                # Ray-segment intersection
                for frac in np.linspace(0, 1, 50):
                    px = wx0 + frac * (wx1 - wx0)
                    py = wy0 + frac * (wy1 - wy0)
                    dist = math.sqrt((px - rx) ** 2 + (py - ry) ** 2)
                    dot = (px - rx) * dx + (py - ry) * dy
                    perp = abs((px - rx) * dy - (py - ry) * dx)
                    if perp < 0.15 and dot > 0 and dist < ranges[i]:
                        ranges[i] = dist + rng.normal(0, 0.02)

        grid.update_scan(rx, ry, theta, ranges, angle_min, angle_inc, args.range)

    prob_map = grid.get_probability_map()
    occupied = np.sum(prob_map > 0.7)
    free = np.sum(prob_map < 0.3)
    unknown = prob_map.size - occupied - free

    print(f"Grid: {config.width}x{config.height} @ {config.resolution}m resolution")
    print(f"Occupied cells: {occupied}")
    print(f"Free cells:     {free}")
    print(f"Unknown cells:  {unknown}")
    print(f"Map coverage:   {(occupied + free) / prob_map.size * 100:.1f}%")
