"""Iterative Closest Point (ICP) scan matching for LiDAR localization.

Aligns two 2D point clouds by iteratively finding closest-point
correspondences and computing the rigid transform (rotation + translation)
that minimizes the sum of squared distances. Used to estimate relative
motion between consecutive LiDAR scans.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class ICPResult:
    """Result of an ICP alignment.

    Attributes:
        rotation: 2x2 rotation matrix.
        translation: 2D translation vector.
        error: Final mean squared correspondence error.
        converged: Whether the algorithm converged.
        iterations: Number of iterations performed.
    """

    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]
    error: float
    converged: bool
    iterations: int

    @property
    def angle(self) -> float:
        """Extract rotation angle in radians."""
        return float(math.atan2(self.rotation[1, 0], self.rotation[0, 0]))

    @property
    def transform_matrix(self) -> NDArray[np.float64]:
        """Build 3x3 homogeneous transform matrix."""
        T = np.eye(3)
        T[:2, :2] = self.rotation
        T[:2, 2] = self.translation
        return T


def _find_correspondences(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Find nearest-neighbor correspondences from source to target.

    Args:
        source: Nx2 source point cloud.
        target: Mx2 target point cloud.

    Returns:
        Tuple of (indices into target, squared distances).
    """
    # Brute-force nearest neighbor (fine for moderate point counts)
    diffs = source[:, np.newaxis, :] - target[np.newaxis, :, :]
    dists_sq = np.sum(diffs**2, axis=2)
    indices = np.argmin(dists_sq, axis=1)
    min_dists = dists_sq[np.arange(len(source)), indices]
    return indices, min_dists


def _compute_rigid_transform(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute optimal rigid transform (R, t) aligning source to target.

    Uses SVD of the cross-covariance matrix. Minimizes
    sum ||R @ s_i + t - t_i||^2.

    Args:
        source: Nx2 source points.
        target: Nx2 corresponding target points.

    Returns:
        Tuple of (2x2 rotation, 2D translation).
    """
    centroid_s = np.mean(source, axis=0)
    centroid_t = np.mean(target, axis=0)
    s_centered = source - centroid_s
    t_centered = target - centroid_t

    W = s_centered.T @ t_centered
    U, _, Vt = np.linalg.svd(W)

    # Ensure proper rotation (det = +1)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, np.sign(d)])
    R = Vt.T @ S @ U.T
    t = centroid_t - R @ centroid_s
    return R, t


def icp(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    max_iterations: int = 50,
    tolerance: float = 1e-6,
    max_correspondence_dist: float = float("inf"),
) -> ICPResult:
    """Run Iterative Closest Point to align source to target.

    Args:
        source: Nx2 source point cloud.
        target: Mx2 target point cloud.
        max_iterations: Maximum ICP iterations.
        tolerance: Convergence threshold on error change.
        max_correspondence_dist: Reject correspondences beyond this distance.

    Returns:
        ICPResult with the computed transform and diagnostics.
    """
    current = source.copy()
    cumulative_R = np.eye(2)
    cumulative_t = np.zeros(2)
    prev_error = float("inf")

    for iteration in range(max_iterations):
        indices, dists_sq = _find_correspondences(current, target)

        # Filter by max correspondence distance
        mask = dists_sq < max_correspondence_dist**2
        if np.sum(mask) < 3:
            return ICPResult(cumulative_R, cumulative_t, prev_error, False, iteration)

        matched_source = current[mask]
        matched_target = target[indices[mask]]

        R, t = _compute_rigid_transform(matched_source, matched_target)
        current = (R @ current.T).T + t

        cumulative_R = R @ cumulative_R
        cumulative_t = R @ cumulative_t + t

        error = float(np.mean(dists_sq[mask]))
        if abs(prev_error - error) < tolerance:
            return ICPResult(cumulative_R, cumulative_t, error, True, iteration + 1)
        prev_error = error

    return ICPResult(cumulative_R, cumulative_t, prev_error, False, max_iterations)


def apply_transform(
    points: NDArray[np.float64], R: NDArray[np.float64], t: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply rigid transform to a point cloud.

    Args:
        points: Nx2 point cloud.
        R: 2x2 rotation matrix.
        t: 2D translation vector.

    Returns:
        Transformed Nx2 point cloud.
    """
    return (R @ points.T).T + t


def generate_scan(
    pose: NDArray[np.float64],
    obstacles: NDArray[np.float64],
    num_beams: int = 180,
    max_range: float = 10.0,
) -> NDArray[np.float64]:
    """Simulate a 2D LiDAR scan from a given pose.

    Casts rays and returns hit points for obstacles within range.

    Args:
        pose: Robot pose [x, y, theta].
        obstacles: Kx2 array of obstacle center points.
        num_beams: Number of beams in the scan.
        max_range: Maximum sensor range.

    Returns:
        Nx2 array of hit points in world frame.
    """
    x, y, theta = pose
    angles = np.linspace(-math.pi, math.pi, num_beams, endpoint=False) + theta
    points = []
    for angle in angles:
        direction = np.array([math.cos(angle), math.sin(angle)])
        best_dist = max_range
        for obs in obstacles:
            diff = obs - np.array([x, y])
            proj = float(np.dot(diff, direction))
            if proj <= 0:
                continue
            perp = float(np.linalg.norm(diff - proj * direction))
            if perp < 0.3 and proj < best_dist:
                best_dist = proj
        if best_dist < max_range:
            hit = np.array([x, y]) + best_dist * direction
            points.append(hit)
    return np.array(points) if points else np.empty((0, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ICP scan matching demo")
    parser.add_argument("--points", type=int, default=100, help="Points per scan")
    parser.add_argument("--noise", type=float, default=0.02, help="Point noise std")
    args = parser.parse_args()

    rng = np.random.default_rng(42)

    # Generate a reference scan (arc of points)
    angles = np.linspace(0, math.pi, args.points)
    reference = np.column_stack([3 * np.cos(angles), 3 * np.sin(angles)])

    # Create a transformed + noisy version
    true_angle = 0.3
    true_t = np.array([0.5, -0.2])
    R_true = np.array([
        [math.cos(true_angle), -math.sin(true_angle)],
        [math.sin(true_angle), math.cos(true_angle)],
    ])
    moved = (R_true @ reference.T).T + true_t
    moved += rng.normal(0, args.noise, moved.shape)

    print("=== ICP Scan Matching Demo ===\n")
    print(f"True transform: angle={math.degrees(true_angle):.1f}°, "
          f"t=({true_t[0]:.2f}, {true_t[1]:.2f})")

    result = icp(moved, reference, max_iterations=100)
    print(f"\nICP result:")
    print(f"  Angle:       {math.degrees(result.angle):.2f}°")
    print(f"  Translation: ({result.translation[0]:.4f}, {result.translation[1]:.4f})")
    print(f"  Error:       {result.error:.6f}")
    print(f"  Converged:   {result.converged}")
    print(f"  Iterations:  {result.iterations}")

    angle_err = abs(result.angle + true_angle)  # ICP finds inverse transform
    print(f"\n  Angle error: {math.degrees(angle_err):.2f}°")
