"""Data association for SLAM: matching observations to known landmarks.

Implements nearest-neighbor association using Mahalanobis distance and
Joint Compatibility Branch and Bound (JCBB) for robust multi-hypothesis
matching. Correct data association is critical — a wrong match corrupts
the entire map.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class Association:
    """Result of associating an observation with a landmark.

    Attributes:
        observation_idx: Index of the observation.
        landmark_idx: Index of the matched landmark (-1 = new landmark).
        distance: Mahalanobis distance of the match.
    """

    observation_idx: int
    landmark_idx: int
    distance: float


def mahalanobis_distance(
    innovation: NDArray[np.float64], S: NDArray[np.float64]
) -> float:
    """Compute Mahalanobis distance for an innovation vector.

    d = sqrt(innovation^T S^{-1} innovation)

    Args:
        innovation: Difference between observed and expected measurement.
        S: Innovation covariance matrix.

    Returns:
        Mahalanobis distance (scalar).
    """
    S_inv = np.linalg.inv(S)
    return float(np.sqrt(innovation @ S_inv @ innovation))


def nearest_neighbor(
    observations: list[NDArray[np.float64]],
    landmarks: NDArray[np.float64],
    robot_pose: NDArray[np.float64],
    covariance: NDArray[np.float64],
    observation_noise: NDArray[np.float64],
    gate_threshold: float = 5.0,
) -> list[Association]:
    """Associate observations to landmarks using nearest-neighbor.

    For each observation, finds the landmark with the smallest
    Mahalanobis distance. If no landmark is within the gating
    threshold, the observation is marked as a new landmark.

    Args:
        observations: List of [range, bearing] measurements.
        landmarks: Nx2 array of landmark positions.
        robot_pose: [x, y, theta] robot pose.
        covariance: Full state covariance matrix.
        observation_noise: 2x2 measurement noise covariance.
        gate_threshold: Mahalanobis distance gate.

    Returns:
        List of Association results.
    """
    associations: list[Association] = []
    x, y, theta = robot_pose

    for obs_idx, z in enumerate(observations):
        best_dist = float("inf")
        best_lm = -1

        for lm_idx in range(len(landmarks)):
            lx, ly = landmarks[lm_idx]
            dx, dy = lx - x, ly - y
            q = dx**2 + dy**2
            dist = math.sqrt(q)
            if dist < 1e-6:
                continue

            # Expected observation
            z_hat = np.array([
                dist,
                _normalize_angle(math.atan2(dy, dx) - theta),
            ])

            # Observation Jacobian w.r.t. robot pose
            H_robot = np.array([
                [-dx / dist, -dy / dist, 0],
                [dy / q, -dx / q, -1],
            ])

            # Innovation covariance (simplified: robot pose uncertainty only)
            P_robot = covariance[:3, :3]
            S = H_robot @ P_robot @ H_robot.T + observation_noise

            innovation = z - z_hat
            innovation[1] = _normalize_angle(innovation[1])

            d = mahalanobis_distance(innovation, S)
            if d < best_dist:
                best_dist = d
                best_lm = lm_idx

        if best_dist < gate_threshold:
            associations.append(Association(obs_idx, best_lm, best_dist))
        else:
            associations.append(Association(obs_idx, -1, best_dist))

    return associations


def jcbb(
    observations: list[NDArray[np.float64]],
    landmarks: NDArray[np.float64],
    robot_pose: NDArray[np.float64],
    covariance: NDArray[np.float64],
    observation_noise: NDArray[np.float64],
    gate_threshold: float = 5.0,
    joint_threshold: float = 15.0,
) -> list[Association]:
    """Joint Compatibility Branch and Bound data association.

    Finds the largest set of jointly compatible observation-landmark
    pairings. More robust than individual nearest-neighbor because
    it considers the joint consistency of all pairings together.

    Args:
        observations: List of [range, bearing] measurements.
        landmarks: Nx2 array of landmark positions.
        robot_pose: [x, y, theta] robot pose.
        covariance: Full state covariance matrix.
        observation_noise: 2x2 measurement noise covariance.
        gate_threshold: Individual Mahalanobis gate.
        joint_threshold: Joint compatibility threshold.

    Returns:
        List of Association results (best jointly compatible set).
    """
    n_obs = len(observations)
    if n_obs == 0 or len(landmarks) == 0:
        return [Association(i, -1, float("inf")) for i in range(n_obs)]

    # First pass: compute individual compatibilities
    candidates: list[list[tuple[int, float, NDArray[np.float64], NDArray[np.float64]]]] = []
    x, y, theta = robot_pose

    for obs_idx, z in enumerate(observations):
        obs_candidates = []
        for lm_idx in range(len(landmarks)):
            lx, ly = landmarks[lm_idx]
            dx, dy = lx - x, ly - y
            q = dx**2 + dy**2
            dist = math.sqrt(q)
            if dist < 1e-6:
                continue

            z_hat = np.array([dist, _normalize_angle(math.atan2(dy, dx) - theta)])
            H = np.array([[-dx / dist, -dy / dist, 0], [dy / q, -dx / q, -1]])
            S = H @ covariance[:3, :3] @ H.T + observation_noise
            innovation = z - z_hat
            innovation[1] = _normalize_angle(innovation[1])
            d = mahalanobis_distance(innovation, S)

            if d < gate_threshold:
                obs_candidates.append((lm_idx, d, innovation, S))
        candidates.append(obs_candidates)

    # Branch and bound: find best jointly compatible assignment
    best_assignment: list[Association] = []
    best_size = 0

    def _branch(
        obs_idx: int,
        current: list[Association],
        used_landmarks: set[int],
        joint_cost: float,
    ) -> None:
        nonlocal best_assignment, best_size

        if obs_idx == n_obs:
            matched = sum(1 for a in current if a.landmark_idx >= 0)
            if matched > best_size or (matched == best_size and joint_cost < sum(
                a.distance for a in best_assignment if a.landmark_idx >= 0
            )):
                best_assignment = list(current)
                best_size = matched
            return

        # Pruning: can't beat current best
        remaining = n_obs - obs_idx
        current_matched = sum(1 for a in current if a.landmark_idx >= 0)
        if current_matched + remaining <= best_size:
            return

        # Try each compatible landmark
        for lm_idx, d, _, _ in candidates[obs_idx]:
            if lm_idx in used_landmarks:
                continue
            new_cost = joint_cost + d**2
            if new_cost > joint_threshold**2:
                continue
            current.append(Association(obs_idx, lm_idx, d))
            used_landmarks.add(lm_idx)
            _branch(obs_idx + 1, current, used_landmarks, new_cost)
            used_landmarks.discard(lm_idx)
            current.pop()

        # Try marking as new landmark
        current.append(Association(obs_idx, -1, float("inf")))
        _branch(obs_idx + 1, current, used_landmarks, joint_cost)
        current.pop()

    _branch(0, [], set(), 0.0)

    if not best_assignment:
        return [Association(i, -1, float("inf")) for i in range(n_obs)]
    return best_assignment


def _normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data association demo")
    parser.add_argument("--landmarks", type=int, default=5, help="Number of landmarks")
    parser.add_argument("--noise", type=float, default=0.2, help="Observation noise")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    landmarks = rng.uniform(-5, 5, size=(args.landmarks, 2))
    robot_pose = np.array([0.0, 0.0, 0.0])
    cov = np.eye(3) * 0.1
    R = np.diag([args.noise**2, (args.noise * 0.5) ** 2])

    # Generate observations from known landmarks + noise
    observations = []
    for lm in landmarks:
        dx, dy = lm[0] - robot_pose[0], lm[1] - robot_pose[1]
        r = math.sqrt(dx**2 + dy**2) + rng.normal(0, args.noise)
        b = math.atan2(dy, dx) + rng.normal(0, args.noise * 0.5)
        observations.append(np.array([r, b]))

    # Add a spurious observation (new landmark)
    observations.append(np.array([8.0, 1.5]))

    print("=== Data Association Demo ===\n")
    print(f"Landmarks: {len(landmarks)}, Observations: {len(observations)}\n")

    nn_result = nearest_neighbor(observations, landmarks, robot_pose, cov, R)
    print("Nearest-Neighbor:")
    for a in nn_result:
        status = f"landmark {a.landmark_idx}" if a.landmark_idx >= 0 else "NEW"
        print(f"  obs {a.observation_idx} -> {status} (d={a.distance:.3f})")

    print()
    jcbb_result = jcbb(observations, landmarks, robot_pose, cov, R)
    print("JCBB:")
    for a in jcbb_result:
        status = f"landmark {a.landmark_idx}" if a.landmark_idx >= 0 else "NEW"
        print(f"  obs {a.observation_idx} -> {status} (d={a.distance:.3f})")
