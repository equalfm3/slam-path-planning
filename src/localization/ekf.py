"""Extended Kalman Filter for robot pose estimation.

Maintains a Gaussian belief over the robot's 2D pose (x, y, theta)
using a velocity motion model and range-bearing observation model.
The EKF linearizes the nonlinear models via Jacobians, propagating
mean and covariance through prediction and update steps.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class EKFState:
    """Gaussian belief over robot pose.

    Attributes:
        mean: State vector [x, y, theta].
        cov: 3x3 covariance matrix.
    """

    mean: NDArray[np.float64]
    cov: NDArray[np.float64]


class ExtendedKalmanFilter:
    """EKF for 2D robot localization with known landmarks.

    Uses a velocity motion model (linear + angular velocity) and
    range-bearing observations to known landmark positions.

    Attributes:
        state: Current Gaussian belief.
        motion_noise: Diagonal process noise coefficients [alpha1..alpha4].
    """

    def __init__(
        self,
        initial_pose: NDArray[np.float64] | None = None,
        motion_noise: NDArray[np.float64] | None = None,
        observation_noise: NDArray[np.float64] | None = None,
    ) -> None:
        """Initialize the EKF.

        Args:
            initial_pose: Initial [x, y, theta]. Defaults to origin.
            motion_noise: 4-element array of motion noise params.
            observation_noise: 2x2 measurement noise covariance (range, bearing).
        """
        pose = initial_pose if initial_pose is not None else np.zeros(3)
        self.state = EKFState(mean=pose.copy(), cov=np.eye(3) * 0.01)
        self.motion_noise = (
            motion_noise if motion_noise is not None else np.array([0.1, 0.01, 0.01, 0.1])
        )
        self.observation_noise = (
            observation_noise if observation_noise is not None else np.diag([0.1, 0.05])
        )

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Wrap angle to [-pi, pi].

        Args:
            angle: Angle in radians.

        Returns:
            Normalized angle.
        """
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def predict(self, v: float, omega: float, dt: float) -> None:
        """Prediction step using velocity motion model.

        Propagates the belief forward: x' = f(x, u) with Jacobian-based
        covariance update P' = F P F^T + Q.

        Args:
            v: Linear velocity.
            omega: Angular velocity.
            dt: Time step.
        """
        x, y, theta = self.state.mean
        a1, a2, a3, a4 = self.motion_noise

        # Avoid division by zero for straight-line motion
        if abs(omega) < 1e-6:
            dx = v * dt * math.cos(theta)
            dy = v * dt * math.sin(theta)
            dtheta = 0.0
            # Jacobian of motion w.r.t. state
            F = np.array([
                [1, 0, -v * dt * math.sin(theta)],
                [0, 1, v * dt * math.cos(theta)],
                [0, 0, 1],
            ])
        else:
            ratio = v / omega
            dx = ratio * (math.sin(theta + omega * dt) - math.sin(theta))
            dy = ratio * (-math.cos(theta + omega * dt) + math.cos(theta))
            dtheta = omega * dt
            F = np.array([
                [1, 0, ratio * (math.cos(theta + omega * dt) - math.cos(theta))],
                [0, 1, ratio * (math.sin(theta + omega * dt) - math.sin(theta))],
                [0, 0, 1],
            ])

        self.state.mean = np.array([
            x + dx, y + dy, self._normalize_angle(theta + dtheta)
        ])

        # Process noise in control space mapped to state space
        Q = np.diag([a1 * v**2 + a2 * omega**2, a3 * v**2 + a4 * omega**2, 0.001])
        self.state.cov = F @ self.state.cov @ F.T + Q

    def update(self, z: NDArray[np.float64], landmark: NDArray[np.float64]) -> None:
        """Update step using a range-bearing observation to a known landmark.

        Computes the Kalman gain and corrects the belief:
        K = P H^T (H P H^T + R)^{-1}, x = x + K(z - h(x)).

        Args:
            z: Observation [range, bearing].
            landmark: Known landmark position [lx, ly].
        """
        x, y, theta = self.state.mean
        lx, ly = landmark
        dx = lx - x
        dy = ly - y
        q = dx**2 + dy**2
        dist = math.sqrt(q)

        # Expected observation
        z_hat = np.array([dist, self._normalize_angle(math.atan2(dy, dx) - theta)])

        # Jacobian of observation model
        H = np.array([
            [-dx / dist, -dy / dist, 0],
            [dy / q, -dx / q, -1],
        ])

        S = H @ self.state.cov @ H.T + self.observation_noise
        K = self.state.cov @ H.T @ np.linalg.inv(S)

        innovation = z - z_hat
        innovation[1] = self._normalize_angle(innovation[1])

        self.state.mean = self.state.mean + K @ innovation
        self.state.mean[2] = self._normalize_angle(self.state.mean[2])
        self.state.cov = (np.eye(3) - K @ H) @ self.state.cov

    def mahalanobis_distance(
        self, z: NDArray[np.float64], landmark: NDArray[np.float64]
    ) -> float:
        """Compute Mahalanobis distance between observation and expected.

        Args:
            z: Observation [range, bearing].
            landmark: Landmark position [lx, ly].

        Returns:
            Mahalanobis distance (scalar).
        """
        x, y, theta = self.state.mean
        dx, dy = landmark[0] - x, landmark[1] - y
        q = dx**2 + dy**2
        dist = math.sqrt(q)
        z_hat = np.array([dist, self._normalize_angle(math.atan2(dy, dx) - theta)])
        H = np.array([[-dx / dist, -dy / dist, 0], [dy / q, -dx / q, -1]])
        S = H @ self.state.cov @ H.T + self.observation_noise
        inn = z - z_hat
        inn[1] = self._normalize_angle(inn[1])
        return float(inn @ np.linalg.inv(S) @ inn)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EKF localization demo")
    parser.add_argument("--steps", type=int, default=50, help="Simulation steps")
    parser.add_argument("--noise", type=float, default=0.1, help="Sensor noise scale")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    landmarks = np.array([[5.0, 5.0], [10.0, 0.0], [5.0, -5.0], [0.0, 10.0]])
    ekf = ExtendedKalmanFilter(
        observation_noise=np.diag([args.noise, args.noise * 0.5])
    )
    true_pose = np.array([0.0, 0.0, 0.0])

    print("=== EKF Localization Demo ===\n")
    for step in range(args.steps):
        v, omega, dt = 1.0, 0.1, 0.1
        true_pose[0] += v * dt * math.cos(true_pose[2])
        true_pose[1] += v * dt * math.sin(true_pose[2])
        true_pose[2] += omega * dt

        ekf.predict(v + rng.normal(0, 0.05), omega + rng.normal(0, 0.02), dt)

        for lm in landmarks:
            dx, dy = lm[0] - true_pose[0], lm[1] - true_pose[1]
            true_range = math.sqrt(dx**2 + dy**2)
            true_bearing = math.atan2(dy, dx) - true_pose[2]
            z = np.array([
                true_range + rng.normal(0, args.noise),
                true_bearing + rng.normal(0, args.noise * 0.5),
            ])
            ekf.update(z, lm)

        if step % 10 == 0:
            err = np.linalg.norm(ekf.state.mean[:2] - true_pose[:2])
            print(f"Step {step:3d} | True: ({true_pose[0]:6.2f}, {true_pose[1]:6.2f}) "
                  f"| Est: ({ekf.state.mean[0]:6.2f}, {ekf.state.mean[1]:6.2f}) "
                  f"| Error: {err:.4f}")

    final_err = np.linalg.norm(ekf.state.mean[:2] - true_pose[:2])
    print(f"\nFinal position error: {final_err:.4f}")
    print(f"Final covariance trace: {np.trace(ekf.state.cov):.6f}")
