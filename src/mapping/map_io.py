"""Map serialization, loading, and ASCII visualization.

Provides utilities to save and load occupancy grids in YAML format,
convert between probability and log-odds representations, and render
maps as ASCII art for terminal-based inspection.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray


def probability_to_log_odds(p: float) -> float:
    """Convert occupancy probability to log-odds.

    Args:
        p: Probability in (0, 1). Clamped to avoid infinities.

    Returns:
        Log-odds value.
    """
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


def log_odds_to_probability(l: float) -> float:
    """Convert log-odds to occupancy probability.

    Args:
        l: Log-odds value.

    Returns:
        Probability in [0, 1].
    """
    return 1.0 - 1.0 / (1.0 + math.exp(l))


def grid_to_ascii(
    grid: NDArray[np.float64],
    is_log_odds: bool = True,
    robot_cell: tuple[int, int] | None = None,
    path_cells: list[tuple[int, int]] | None = None,
) -> str:
    """Render an occupancy grid as ASCII art.

    Characters: '#' occupied, '.' free, '?' unknown, 'R' robot, '*' path.

    Args:
        grid: 2D grid (log-odds or probability).
        is_log_odds: If True, grid values are log-odds; else probability.
        robot_cell: Optional (row, col) to mark with 'R'.
        path_cells: Optional list of (row, col) to mark with '*'.

    Returns:
        Multi-line ASCII string.
    """
    path_set = set(path_cells) if path_cells else set()
    lines: list[str] = []

    for r in range(grid.shape[0]):
        row_chars: list[str] = []
        for c in range(grid.shape[1]):
            if robot_cell and (r, c) == robot_cell:
                row_chars.append("R")
                continue
            if (r, c) in path_set:
                row_chars.append("*")
                continue

            val = grid[r, c]
            prob = log_odds_to_probability(val) if is_log_odds else val

            if prob > 0.7:
                row_chars.append("#")
            elif prob < 0.3:
                row_chars.append(".")
            else:
                row_chars.append("?")
        lines.append("".join(row_chars))
    return "\n".join(lines)


def save_grid(
    filepath: str | Path,
    grid: NDArray[np.float64],
    resolution: float,
    origin: tuple[float, float],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save an occupancy grid to a YAML file.

    Stores the grid as a nested list with metadata for reconstruction.

    Args:
        filepath: Output file path.
        resolution: Grid cell size in meters.
        origin: (x, y) world coordinates of grid origin.
        metadata: Optional extra metadata to include.
    """
    data: dict[str, Any] = {
        "resolution": resolution,
        "origin": list(origin),
        "width": int(grid.shape[1]),
        "height": int(grid.shape[0]),
        "grid": grid.tolist(),
    }
    if metadata:
        data["metadata"] = metadata

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=True)


def load_grid(filepath: str | Path) -> tuple[NDArray[np.float64], float, tuple[float, float]]:
    """Load an occupancy grid from a YAML file.

    Args:
        filepath: Input file path.

    Returns:
        Tuple of (grid array, resolution, origin).

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file format is invalid.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Map file not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    required = {"resolution", "origin", "width", "height", "grid"}
    if not required.issubset(data.keys()):
        raise ValueError(f"Map file missing keys: {required - data.keys()}")

    grid = np.array(data["grid"], dtype=np.float64)
    resolution = float(data["resolution"])
    origin = (float(data["origin"][0]), float(data["origin"][1]))
    return grid, resolution, origin


def create_test_map(
    width: int = 50, height: int = 50, num_obstacles: int = 8, seed: int = 42
) -> NDArray[np.float64]:
    """Generate a random test occupancy grid with obstacles.

    Creates a grid with walls around the border and random rectangular
    obstacles inside. Values are log-odds.

    Args:
        width: Grid width in cells.
        height: Grid height in cells.
        num_obstacles: Number of random obstacles.
        seed: Random seed for reproducibility.

    Returns:
        2D log-odds occupancy grid.
    """
    rng = np.random.default_rng(seed)
    grid = np.full((height, width), -2.0)  # Free space

    # Border walls
    grid[0, :] = 3.0
    grid[-1, :] = 3.0
    grid[:, 0] = 3.0
    grid[:, -1] = 3.0

    # Random rectangular obstacles
    for _ in range(num_obstacles):
        r = rng.integers(2, height - 5)
        c = rng.integers(2, width - 5)
        h = rng.integers(2, 6)
        w = rng.integers(2, 6)
        grid[r : min(r + h, height - 1), c : min(c + w, width - 1)] = 3.0

    return grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map I/O and visualization demo")
    parser.add_argument("--size", type=int, default=30, help="Grid size")
    parser.add_argument("--obstacles", type=int, default=5, help="Number of obstacles")
    args = parser.parse_args()

    print("=== Map I/O Demo ===\n")

    grid = create_test_map(args.size, args.size, args.obstacles)
    print(f"Generated {args.size}x{args.size} test map with {args.obstacles} obstacles\n")

    # Show ASCII visualization
    ascii_map = grid_to_ascii(grid, robot_cell=(args.size // 2, args.size // 2))
    print(ascii_map)

    # Save and reload
    tmp_path = Path("/tmp/test_map.yaml")
    save_grid(tmp_path, grid, resolution=0.1, origin=(-1.5, -1.5))
    loaded, res, origin = load_grid(tmp_path)
    print(f"\nSaved and reloaded map: shape={loaded.shape}, res={res}, origin={origin}")
    print(f"Grids match: {np.allclose(grid, loaded)}")

    # Conversion demo
    test_probs = [0.1, 0.3, 0.5, 0.7, 0.9]
    print("\nProbability <-> Log-odds conversion:")
    for p in test_probs:
        lo = probability_to_log_odds(p)
        p_back = log_odds_to_probability(lo)
        print(f"  p={p:.1f} -> log_odds={lo:+.3f} -> p={p_back:.4f}")
