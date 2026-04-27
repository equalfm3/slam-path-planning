"""FastSLAM with Rao-Blackwellized particle filter.

Each particle carries a robot pose hypothesis and per-landmark EKF
estimates. The particle filter handles nonlinear robot motion while
per-particle EKFs handle landmark estimation.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class LandmarkEKF:
    """Per-landmark EKF maintained by each particle.

    Attributes:
        mean: Landmark position estimate [x, y].
        cov: 2x2 covariance matrix.
        observed: Number of times this landmark has been observed.
    """

    mean: NDArray[np.float64]
    cov: NDArray[np.float64]
    observed: int = 0

    def copy(self) -> LandmarkEKF:
        """Create a deep copy."""
        return LandmarkEKF(
            mean=self.mean.copy(), cov=self.cov.copy(), observed=self.observed
        )


@dataclass
class FastSLAMParticle:
    """A single particle in FastSLAM.

    Attributes:
        pose: Robot pose [x, y, theta].
        weight: Importance weight.
        landmarks: Dict mapping landmark_id to LandmarkEKF.
    """

    pose: NDArray[np.float64]
    weight: float = 1.0
    landmarks: dict[int, LandmarkEKF] = field(default_factory=dict)

    def copy(self) -> FastSLAMParticle:
        """Create a deep copy."""
        return FastSLAMParticle(
            pose=self.pose.copy(),
            weight=self.weight,
            landmarks={k: v.copy() for k, v in self.landmarks.items()},
        )


class FastSLAM:
    """FastSLAM 1.0 with Rao-Blackwellized particle filter.

    Maintains a set of particles, each with its own pose and landmark
    map. Robot pose is sampled from the motion model; landmarks are
    updated with per-particle EKFs.

    Attributes:
        particles: List of FastSLAM particles.
        num_particles: Number of particles.
    """

    def __init__(
        self,
        num_particles: int = 100,
        motion_noise: NDArray[np.float64] | None = None,
        observation_noise: NDArray[np.float64] | None = None,
        initial_landmark_cov: float = 10.0,
    ) -> None:
        """Initialize FastSLAM.

        Args:
            num_particles: Number of particles.
            motion_noise: [alpha1..alpha4] motion noise params.
            observation_noise: 2x2 measurement noise.
            initial_landmark_cov: Initial landmark uncertainty.
        """
        self.num_particles = num_particles
        self.motion_noise = (
            motion_noise if motion_noise is not None else np.array([0.05, 0.01, 0.01, 0.05])
        )
        self.observation_noise = (
            observation_noise if observation_noise is not None else np.diag([0.1, 0.05])
        )
        self._initial_lm_cov = initial_landmark_cov
        self._rng = np.random.default_rng(42)
        self._next_landmark_id = 0

        w = 1.0 / num_particles
        self.particles = [
            FastSLAMParticle(pose=np.zeros(3), weight=w)
            for _ in range(num_particles)
        ]

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def predict(self, v: float, omega: float, dt: float) -> None:
        """Sample new poses for all particles from the motion model.

        Args:
            v: Linear velocity.
            omega: Angular velocity.
            dt: Time step.
        """
        a1, a2, a3, a4 = self.motion_noise
        for p in self.particles:
            v_n = v + self._rng.normal(0, math.sqrt(a1 * v**2 + a2 * omega**2 + 1e-6))
            w_n = omega + self._rng.normal(0, math.sqrt(a3 * v**2 + a4 * omega**2 + 1e-6))
            theta = p.pose[2]
            if abs(w_n) < 1e-6:
                p.pose[0] += v_n * dt * math.cos(theta)
                p.pose[1] += v_n * dt * math.sin(theta)
            else:
                r = v_n / w_n
                p.pose[0] += r * (math.sin(theta + w_n * dt) - math.sin(theta))
                p.pose[1] += r * (-math.cos(theta + w_n * dt) + math.cos(theta))
                p.pose[2] += w_n * dt
            p.pose[2] = self._normalize_angle(p.pose[2])

    def update(
        self, observations: list[tuple[int, NDArray[np.float64]]]
    ) -> None:
        """Update particles with observations.

        For each observation, either initializes a new landmark or
        updates the existing one and adjusts the particle weight.

        Args:
            observations: List of (landmark_id, [range, bearing]) pairs.
                Use landmark_id = -1 for new landmarks.
        """
        for p in self.particles:
            log_weight = 0.0
            for lm_id, z in observations:
                if lm_id < 0:
                    lm_id = self._next_landmark_id
                    self._next_landmark_id += 1

                if lm_id not in p.landmarks:
                    # Initialize new landmark
                    r, phi = z
                    lx = p.pose[0] + r * math.cos(p.pose[2] + phi)
                    ly = p.pose[1] + r * math.sin(p.pose[2] + phi)
                    p.landmarks[lm_id] = LandmarkEKF(
                        mean=np.array([lx, ly]),
                        cov=np.eye(2) * self._initial_lm_cov,
                        observed=1,
                    )
                else:
                    # Update existing landmark with EKF
                    lm = p.landmarks[lm_id]
                    dx = lm.mean[0] - p.pose[0]
                    dy = lm.mean[1] - p.pose[1]
                    q = dx**2 + dy**2
                    dist = math.sqrt(q)
                    if dist < 1e-6:
                        continue

                    z_hat = np.array([
                        dist,
                        self._normalize_angle(math.atan2(dy, dx) - p.pose[2]),
                    ])

                    # Jacobian w.r.t. landmark position
                    H = np.array([
                        [dx / dist, dy / dist],
                        [-dy / q, dx / q],
                    ])

                    S = H @ lm.cov @ H.T + self.observation_noise
                    K = lm.cov @ H.T @ np.linalg.inv(S)

                    innovation = z - z_hat
                    innovation[1] = self._normalize_angle(innovation[1])

                    lm.mean = lm.mean + K @ innovation
                    lm.cov = (np.eye(2) - K @ H) @ lm.cov
                    lm.observed += 1

                    # Weight update: likelihood of observation
                    log_weight -= 0.5 * float(innovation @ np.linalg.inv(S) @ innovation)
                    log_weight -= 0.5 * math.log(max(np.linalg.det(S), 1e-10))

            p.weight *= math.exp(log_weight)

        # Normalize weights
        total = sum(p.weight for p in self.particles)
        if total > 0:
            for p in self.particles:
                p.weight /= total

    def resample(self) -> None:
        """Low-variance resampling."""
        weights = np.array([p.weight for p in self.particles])
        cumsum = np.cumsum(weights)
        step = 1.0 / self.num_particles
        start = self._rng.uniform(0, step)

        new_particles = []
        idx = 0
        for i in range(self.num_particles):
            target = start + i * step
            while idx < len(cumsum) - 1 and cumsum[idx] < target:
                idx += 1
            new_particles.append(self.particles[idx].copy())
            new_particles[-1].weight = step
        self.particles = new_particles

    def effective_sample_size(self) -> float:
        """Compute ESS for resampling decisions."""
        weights = np.array([p.weight for p in self.particles])
        return 1.0 / max(np.sum(weights**2), 1e-10)

    def best_particle(self) -> FastSLAMParticle:
        """Return the particle with the highest weight."""
        return max(self.particles, key=lambda p: p.weight)

    def estimate_pose(self) -> NDArray[np.float64]:
        """Weighted mean pose estimate."""
        poses = np.array([p.pose for p in self.particles])
        weights = np.array([p.weight for p in self.particles])
        mean_xy = np.average(poses[:, :2], weights=weights, axis=0)
        sin_sum = np.average(np.sin(poses[:, 2]), weights=weights)
        cos_sum = np.average(np.cos(poses[:, 2]), weights=weights)
        return np.array([mean_xy[0], mean_xy[1], math.atan2(sin_sum, cos_sum)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FastSLAM demo")
    parser.add_argument("--particles", type=int, default=50, help="Number of particles")
    parser.add_argument("--landmarks", type=int, default=8, help="True landmarks")
    parser.add_argument("--steps", type=int, default=80, help="Simulation steps")
    args = parser.parse_args()

    rng = np.random.default_rng(7)
    true_landmarks = rng.uniform(-6, 6, size=(args.landmarks, 2))
    slam = FastSLAM(num_particles=args.particles)
    true_pose = np.array([0.0, 0.0, 0.0])

    # Track landmark IDs for consistent association
    lm_ids: dict[int, int] = {}
    next_id = 0

    print("=== FastSLAM Demo ===\n")
    for step in range(args.steps):
        v, omega, dt = 0.5, 0.08 * math.sin(step * 0.15), 0.2
        true_pose[0] += v * dt * math.cos(true_pose[2])
        true_pose[1] += v * dt * math.sin(true_pose[2])
        true_pose[2] += omega * dt

        slam.predict(v, omega, dt)

        obs = []
        for i, lm in enumerate(true_landmarks):
            dx, dy = lm[0] - true_pose[0], lm[1] - true_pose[1]
            r = math.sqrt(dx**2 + dy**2)
            if r > 5.0:
                continue
            if i not in lm_ids:
                lm_ids[i] = next_id
                next_id += 1
            z = np.array([
                r + rng.normal(0, 0.15),
                math.atan2(dy, dx) - true_pose[2] + rng.normal(0, 0.08),
            ])
            obs.append((lm_ids[i], z))

        if obs:
            slam.update(obs)

        ess = slam.effective_sample_size()
        if ess < args.particles / 2:
            slam.resample()

        if step % 20 == 0:
            est = slam.estimate_pose()
            err = np.linalg.norm(est[:2] - true_pose[:2])
            best = slam.best_particle()
            print(f"Step {step:3d} | Error: {err:.4f} | "
                  f"ESS: {ess:.0f} | "
                  f"Best particle landmarks: {len(best.landmarks)}")

    est = slam.estimate_pose()
    print(f"\nFinal pose error: {np.linalg.norm(est[:2] - true_pose[:2]):.4f}")
    print(f"Landmarks tracked: {len(slam.best_particle().landmarks)}")
