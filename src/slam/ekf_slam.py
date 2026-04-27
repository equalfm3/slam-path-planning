"""EKF-SLAM with landmark management.

Maintains a joint Gaussian over robot pose and all landmark positions.
Observing a landmark reduces uncertainty for the robot and all other
landmarks through the shared covariance structure.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from src.slam.data_association import Association, nearest_neighbor


@dataclass
class SLAMState:
    """Joint state for EKF-SLAM.

    Attributes:
        mean: State vector [x, y, theta, lx1, ly1, lx2, ly2, ...].
        cov: Full covariance matrix.
        num_landmarks: Number of landmarks in the state.
    """

    mean: NDArray[np.float64]
    cov: NDArray[np.float64]
    num_landmarks: int = 0


class EKFSLAM:
    """Extended Kalman Filter SLAM.

    Jointly estimates robot pose and landmark positions. The covariance
    matrix captures correlations between all state variables.

    Attributes:
        state: Current joint Gaussian belief.
        motion_noise: Process noise parameters.
        observation_noise: 2x2 measurement noise covariance.
    """

    def __init__(
        self,
        motion_noise: NDArray[np.float64] | None = None,
        observation_noise: NDArray[np.float64] | None = None,
    ) -> None:
        """Initialize EKF-SLAM."""
        self.state = SLAMState(
            mean=np.zeros(3),
            cov=np.eye(3) * 0.001,
        )
        self.motion_noise = (
            motion_noise if motion_noise is not None else np.array([0.1, 0.01, 0.01, 0.1])
        )
        self.observation_noise = (
            observation_noise if observation_noise is not None else np.diag([0.1, 0.05])
        )

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return (angle + math.pi) % (2 * math.pi) - math.pi

    @property
    def robot_pose(self) -> NDArray[np.float64]:
        """Current robot pose estimate [x, y, theta]."""
        return self.state.mean[:3].copy()

    @property
    def landmarks(self) -> NDArray[np.float64]:
        """Current landmark position estimates as Nx2 array."""
        if self.state.num_landmarks == 0:
            return np.empty((0, 2))
        return self.state.mean[3:].reshape(-1, 2)

    def predict(self, v: float, omega: float, dt: float) -> None:
        """Prediction step: propagate robot pose through motion model."""
        n = len(self.state.mean)
        x, y, theta = self.state.mean[:3]
        a1, a2, a3, a4 = self.motion_noise

        if abs(omega) < 1e-6:
            dx = v * dt * math.cos(theta)
            dy = v * dt * math.sin(theta)
            dtheta = 0.0
            G_robot = np.array([
                [1, 0, -v * dt * math.sin(theta)],
                [0, 1, v * dt * math.cos(theta)],
                [0, 0, 1],
            ])
        else:
            ratio = v / omega
            dx = ratio * (math.sin(theta + omega * dt) - math.sin(theta))
            dy = ratio * (-math.cos(theta + omega * dt) + math.cos(theta))
            dtheta = omega * dt
            G_robot = np.array([
                [1, 0, ratio * (math.cos(theta + omega * dt) - math.cos(theta))],
                [0, 1, ratio * (math.sin(theta + omega * dt) - math.sin(theta))],
                [0, 0, 1],
            ])

        self.state.mean[0] += dx
        self.state.mean[1] += dy
        self.state.mean[2] = self._normalize_angle(theta + dtheta)

        # Build full Jacobian (identity for landmarks)
        F = np.eye(n)
        F[:3, :3] = G_robot

        # Process noise on robot pose only
        Q = np.zeros((n, n))
        Q[0, 0] = a1 * v**2 + a2 * omega**2
        Q[1, 1] = a1 * v**2 + a2 * omega**2
        Q[2, 2] = a3 * v**2 + a4 * omega**2

        self.state.cov = F @ self.state.cov @ F.T + Q
        # Enforce symmetry to prevent numerical drift
        self.state.cov = 0.5 * (self.state.cov + self.state.cov.T)

    def _add_landmark(self, z: NDArray[np.float64]) -> int:
        """Initialize a new landmark from a range-bearing observation."""
        x, y, theta = self.state.mean[:3]
        r, phi = z
        lx = x + r * math.cos(theta + phi)
        ly = y + r * math.sin(theta + phi)

        # Extend state vector
        old_n = len(self.state.mean)
        self.state.mean = np.append(self.state.mean, [lx, ly])

        # Extend covariance — new landmark block initialized from
        # observation Jacobian to properly capture correlations
        n = len(self.state.mean)
        new_cov = np.zeros((n, n))
        new_cov[:old_n, :old_n] = self.state.cov

        # Jacobian of landmark init w.r.t. robot pose and measurement
        G_pose = np.array([
            [1, 0, -r * math.sin(theta + phi)],
            [0, 1, r * math.cos(theta + phi)],
        ])
        G_z = np.array([
            [math.cos(theta + phi), -r * math.sin(theta + phi)],
            [math.sin(theta + phi), r * math.cos(theta + phi)],
        ])

        P_robot = self.state.cov[:3, :3]
        P_lm = G_pose @ P_robot @ G_pose.T + G_z @ self.observation_noise @ G_z.T

        # Cross-covariance between new landmark and existing state
        cross = G_pose @ self.state.cov[:3, :old_n]
        new_cov[old_n:, :old_n] = cross
        new_cov[:old_n, old_n:] = cross.T
        new_cov[old_n:, old_n:] = P_lm

        self.state.cov = new_cov
        self.state.num_landmarks += 1
        return self.state.num_landmarks - 1

    def update(self, z: NDArray[np.float64], landmark_idx: int) -> None:
        """Update step: correct state using observation of a known landmark."""
        n = len(self.state.mean)
        x, y, theta = self.state.mean[:3]
        lm_start = 3 + 2 * landmark_idx
        lx, ly = self.state.mean[lm_start], self.state.mean[lm_start + 1]

        dx, dy = lx - x, ly - y
        q = dx**2 + dy**2
        dist = math.sqrt(q)

        z_hat = np.array([dist, self._normalize_angle(math.atan2(dy, dx) - theta)])

        # Jacobian w.r.t. full state
        H = np.zeros((2, n))
        H[0, 0] = -dx / dist
        H[0, 1] = -dy / dist
        H[1, 0] = dy / q
        H[1, 1] = -dx / q
        H[1, 2] = -1.0
        H[0, lm_start] = dx / dist
        H[0, lm_start + 1] = dy / dist
        H[1, lm_start] = -dy / q
        H[1, lm_start + 1] = dx / q

        S = H @ self.state.cov @ H.T + self.observation_noise
        K = self.state.cov @ H.T @ np.linalg.inv(S)

        innovation = z - z_hat
        innovation[1] = self._normalize_angle(innovation[1])

        self.state.mean = self.state.mean + K @ innovation
        self.state.mean[2] = self._normalize_angle(self.state.mean[2])
        self.state.cov = (np.eye(n) - K @ H) @ self.state.cov
        self.state.cov = 0.5 * (self.state.cov + self.state.cov.T)

    def process_observations(
        self, observations: list[NDArray[np.float64]], gate_threshold: float = 5.0,
    ) -> list[Association]:
        """Process observations with data association, adding new landmarks as needed."""
        landmarks = self.landmarks
        associations = nearest_neighbor(
            observations, landmarks, self.robot_pose,
            self.state.cov, self.observation_noise, gate_threshold,
        )

        for assoc in associations:
            z = observations[assoc.observation_idx]
            if assoc.landmark_idx < 0:
                new_idx = self._add_landmark(z)
                assoc.landmark_idx = new_idx
            else:
                self.update(z, assoc.landmark_idx)

        return associations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EKF-SLAM demo")
    parser.add_argument("--landmarks", type=int, default=10, help="True landmarks")
    parser.add_argument("--steps", type=int, default=100, help="Simulation steps")
    parser.add_argument("--noise", type=float, default=0.1, help="Sensor noise")
    args = parser.parse_args()

    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    rng = np.random.default_rng(42)
    true_landmarks = rng.uniform(-8, 8, size=(args.landmarks, 2))

    slam = EKFSLAM(
        observation_noise=np.diag([args.noise**2, (args.noise * 0.5) ** 2])
    )
    true_pose = np.array([0.0, 0.0, 0.0])

    print("=== EKF-SLAM Demo ===\n")
    print(f"True landmarks: {args.landmarks}")

    for step in range(args.steps):
        v, omega, dt = 0.5, 0.05 * math.sin(step * 0.1), 0.2
        true_pose[0] += v * dt * math.cos(true_pose[2])
        true_pose[1] += v * dt * math.sin(true_pose[2])
        true_pose[2] += omega * dt

        slam.predict(v + rng.normal(0, 0.02), omega + rng.normal(0, 0.01), dt)

        # Observe nearby landmarks
        observations = []
        for lm in true_landmarks:
            dx, dy = lm[0] - true_pose[0], lm[1] - true_pose[1]
            r = math.sqrt(dx**2 + dy**2)
            if r > 6.0:
                continue
            z = np.array([
                r + rng.normal(0, args.noise),
                math.atan2(dy, dx) - true_pose[2] + rng.normal(0, args.noise * 0.5),
            ])
            observations.append(z)

        if observations:
            slam.process_observations(observations)

        if step % 20 == 0:
            pose_err = np.linalg.norm(slam.robot_pose[:2] - true_pose[:2])
            print(f"Step {step:3d} | Pose error: {pose_err:.4f} | "
                  f"Landmarks: {slam.state.num_landmarks} | "
                  f"State dim: {len(slam.state.mean)}")

    print(f"\nFinal pose error: {np.linalg.norm(slam.robot_pose[:2] - true_pose[:2]):.4f}")
    print(f"Total landmarks discovered: {slam.state.num_landmarks}")
    print(f"Covariance trace: {np.trace(slam.state.cov):.4f}")
