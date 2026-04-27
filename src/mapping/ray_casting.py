"""Bresenham ray tracing for sensor beam simulation.

Implements the Bresenham line algorithm to efficiently trace a ray
through a discrete grid, identifying all cells the beam passes through
(free) and the cell where it terminates (occupied). This is the
foundation for occupancy grid updates from range sensor data.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class RayResult:
    """Result of casting a single ray through the grid.

    Attributes:
        free_cells: List of (row, col) cells the ray passes through.
        hit_cell: The (row, col) cell where the ray terminates, or None.
        hit_distance: Distance to the hit point.
    """

    free_cells: list[tuple[int, int]]
    hit_cell: tuple[int, int] | None
    hit_distance: float


def bresenham_line(
    x0: int, y0: int, x1: int, y1: int
) -> list[tuple[int, int]]:
    """Trace a line between two grid cells using Bresenham's algorithm.

    Returns all cells along the line from (x0, y0) to (x1, y1),
    excluding the endpoint.

    Args:
        x0: Start column.
        y0: Start row.
        x1: End column.
        y1: End row.

    Returns:
        List of (row, col) cells along the line (excluding endpoint).
    """
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    cx, cy = x0, y0

    while cx != x1 or cy != y1:
        cells.append((cy, cx))
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
    return cells


def cast_ray(
    origin: NDArray[np.float64],
    angle: float,
    max_range: float,
    grid: NDArray[np.float64],
    resolution: float,
    origin_cell: tuple[int, int],
    occupancy_threshold: float = 0.7,
) -> RayResult:
    """Cast a single ray through an occupancy grid.

    Traces from the origin cell along the given angle, checking each
    cell for occupancy. Returns the free cells traversed and the
    hit cell (if any).

    Args:
        origin: World-frame origin [x, y].
        angle: Ray angle in radians.
        max_range: Maximum ray distance in world units.
        grid: 2D occupancy probability grid.
        resolution: Grid cell size in world units.
        origin_cell: (row, col) of the ray origin in the grid.
        occupancy_threshold: Probability above which a cell is occupied.

    Returns:
        RayResult with free cells and optional hit cell.
    """
    rows, cols = grid.shape
    end_x = origin[0] + max_range * math.cos(angle)
    end_y = origin[1] + max_range * math.sin(angle)

    end_col = int(end_x / resolution)
    end_row = int(end_y / resolution)

    # Clamp to grid bounds
    end_col = max(0, min(cols - 1, end_col))
    end_row = max(0, min(rows - 1, end_row))

    cells = bresenham_line(origin_cell[1], origin_cell[0], end_col, end_row)

    free_cells: list[tuple[int, int]] = []
    for r, c in cells:
        if r < 0 or r >= rows or c < 0 or c >= cols:
            continue
        if grid[r, c] > occupancy_threshold:
            dist = math.sqrt(
                ((c * resolution - origin[0]) ** 2)
                + ((r * resolution - origin[1]) ** 2)
            )
            return RayResult(free_cells=free_cells, hit_cell=(r, c), hit_distance=dist)
        free_cells.append((r, c))

    return RayResult(free_cells=free_cells, hit_cell=None, hit_distance=max_range)


def cast_rays(
    origin: NDArray[np.float64],
    heading: float,
    fov: float,
    num_beams: int,
    max_range: float,
    grid: NDArray[np.float64],
    resolution: float,
) -> list[RayResult]:
    """Cast multiple rays in a fan pattern from the robot's pose.

    Args:
        origin: World-frame position [x, y].
        heading: Robot heading in radians.
        fov: Field of view in radians.
        num_beams: Number of beams to cast.
        max_range: Maximum range per beam.
        grid: 2D occupancy probability grid.
        resolution: Grid cell size.

    Returns:
        List of RayResult for each beam.
    """
    origin_col = int(origin[0] / resolution)
    origin_row = int(origin[1] / resolution)
    origin_cell = (origin_row, origin_col)

    angles = np.linspace(heading - fov / 2, heading + fov / 2, num_beams)
    results = []
    for angle in angles:
        results.append(
            cast_ray(origin, float(angle), max_range, grid, resolution, origin_cell)
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ray casting demo")
    parser.add_argument("--grid-size", type=int, default=50, help="Grid dimension")
    parser.add_argument("--beams", type=int, default=36, help="Number of beams")
    args = parser.parse_args()

    print("=== Ray Casting Demo ===\n")

    # Create a grid with some obstacles
    grid = np.zeros((args.grid_size, args.grid_size))
    grid[10, 15:25] = 1.0  # Horizontal wall
    grid[20:30, 30] = 1.0  # Vertical wall
    grid[35, 10:20] = 1.0  # Another wall

    resolution = 0.1
    origin = np.array([2.0, 2.0])

    results = cast_rays(
        origin, heading=0.0, fov=math.pi, num_beams=args.beams,
        max_range=5.0, grid=grid, resolution=resolution,
    )

    hits = sum(1 for r in results if r.hit_cell is not None)
    print(f"Grid size: {args.grid_size}x{args.grid_size}")
    print(f"Resolution: {resolution}m")
    print(f"Beams cast: {len(results)}")
    print(f"Beams hitting obstacles: {hits}")
    print(f"Beams reaching max range: {len(results) - hits}\n")

    # Bresenham demo
    line = bresenham_line(0, 0, 10, 7)
    print(f"Bresenham line (0,0)->(10,7): {len(line)} cells")
    print(f"  First 5: {line[:5]}")
    print(f"  Last 5:  {line[-5:]}")
