"""Monte Carlo Localization (MCL) using a particle filter.

Represents the robot's belief as a set of weighted particles.
Each particle is a pose hypothesis. The filter resamples particles
proportional to their likelihood given sensor observations, converging
on the true pose even with multi-modal distributions.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class Particle:
    """A single pose hypothesis.

    Attributes:
        pose: [x, y, theta] state vector.
        weight: Importance weight (unnormalized).
    """

    pose: NDArray[np.float64]
    weight: float = 1.0


class ParticleFilter:
    """Monte Carlo Localization for 2D robot pose estimation.

    Maintains a weighted particle set and uses low-variance resampling
    to avoid particle depletion. Supports velocity motion model and
    range-bearing observations to known landmarks.

    Attributes:
        particles: List of weighted pose hypotheses.
        num_particles: Number of particles in the filter.
    """

    def __init__(
        self,
        num_particles: int = 500,
        initial_pose: NDArray[np.float64] | None = None,
        initial_spread: float = 0.5,
        motion_noise: NDArray[np.float64] | None = None,
        sensor_noise: float = 0.5,
    ) -> None:
        """Initialize the particle filter.

        Args:
            num_particles: Number of particles.
            initial_pose: Center of initial distribution.
            initial_spread: Std dev of initial pose spread.
            motion_noise: [alpha1, alpha2, alpha3, alpha4] noise params.
            sensor_noise: Std dev for range measurements.
        """
        self.num_particles = num_particles
        self.sensor_noise = sensor_noise
        self.motion_noise = (
            motion_noise if motion_noise is not None else np.array([0.05, 0.01, 0.01, 0.05])
        )
        self._rng = np.random.default_rng(42)
        pose = initial_pose if initial_pose is not None else np.zeros(3)
        self.particles = self._init_particles(pose, initial_spread)

    def _init_particles(
        self, center: NDArray[np.float64], spread: float
    ) -> list[Particle]:
        """Create initial particle set around a center pose.

        Args:
            center: Mean initial pose.
            spread: Standard deviation of spread.

        Returns:
            List of particles with uniform weights.
        """
        particles = []
        w = 1.0 / self.num_particles
        for _ in range(self.num_particles):
            noise = self._rng.normal(0, spread, size=3)
            noise[2] *= 0.5  # Less angular spread
            particles.append(Particle(pose=center + noise, weight=w))
        return particles

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def predict(self, v: float, omega: float, dt: float) -> None:
        """Propagate each particle through the motion model with noise.

        Args:
            v: Commanded linear velocity.
            omega: Commanded angular velocity.
            dt: Time step.
        """
        a1, a2, a3, a4 = self.motion_noise
        for p in self.particles:
            v_noisy = v + self._rng.normal(0, math.sqrt(a1 * v**2 + a2 * omega**2))
            w_noisy = omega + self._rng.normal(0, math.sqrt(a3 * v**2 + a4 * omega**2))
            theta = p.pose[2]
            if abs(w_noisy) < 1e-6:
                p.pose[0] += v_noisy * dt * math.cos(theta)
                p.pose[1] += v_noisy * dt * math.sin(theta)
            else:
                r = v_noisy / w_noisy
                p.pose[0] += r * (math.sin(theta + w_noisy * dt) - math.sin(theta))
                p.pose[1] += r * (-math.cos(theta + w_noisy * dt) + math.cos(theta))
                p.pose[2] += w_noisy * dt
            p.pose[2] = self._normalize_angle(p.pose[2])

    def update(
        self, observations: list[tuple[float, NDArray[np.float64]]]
    ) -> None:
        """Update particle weights given range observations to landmarks.

        Each observation is (measured_range, landmark_xy). Weight is the
        product of Gaussian likelihoods across all observations.

        Args:
            observations: List of (range, landmark_position) tuples.
        """
        for p in self.particles:
            log_w = 0.0
            for measured_range, landmark in observations:
                dx = landmark[0] - p.pose[0]
                dy = landmark[1] - p.pose[1]
                expected_range = math.sqrt(dx**2 + dy**2)
                diff = measured_range - expected_range
                log_w -= 0.5 * (diff / self.sensor_noise) ** 2
            p.weight = math.exp(log_w)

        # Normalize weights
        total = sum(p.weight for p in self.particles)
        if total > 0:
            for p in self.particles:
                p.weight /= total

    def resample(self) -> None:
        """Low-variance resampling to avoid particle depletion.

        Draws particles proportional to their weights using a single
        random offset, ensuring even coverage of the weight distribution.
        """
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
            new_particles.append(
                Particle(pose=self.particles[idx].pose.copy(), weight=step)
            )
        self.particles = new_particles

    def effective_sample_size(self) -> float:
        """Compute effective sample size (ESS) for resampling decisions.

        Returns:
            ESS value. Low ESS indicates weight degeneracy.
        """
        weights = np.array([p.weight for p in self.particles])
        return 1.0 / np.sum(weights**2)

    def estimate(self) -> NDArray[np.float64]:
        """Compute weighted mean pose estimate.

        Returns:
            Weighted average [x, y, theta].
        """
        poses = np.array([p.pose for p in self.particles])
        weights = np.array([p.weight for p in self.particles])
        mean_xy = np.average(poses[:, :2], weights=weights, axis=0)
        # Circular mean for angle
        sin_sum = np.average(np.sin(poses[:, 2]), weights=weights)
        cos_sum = np.average(np.cos(poses[:, 2]), weights=weights)
        mean_theta = math.atan2(sin_sum, cos_sum)
        return np.array([mean_xy[0], mean_xy[1], mean_theta])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Particle filter localization demo")
    parser.add_argument("--particles", type=int, default=500, help="Number of particles")
    parser.add_argument("--steps", type=int, default=80, help="Simulation steps")
    args = parser.parse_args()

    rng = np.random.default_rng(7)
    landmarks = np.array([[5.0, 5.0], [10.0, 0.0], [5.0, -5.0], [-2.0, 8.0]])
    pf = ParticleFilter(num_particles=args.particles)
    true_pose = np.array([0.0, 0.0, 0.0])

    print("=== Particle Filter Localization Demo ===\n")
    for step in range(args.steps):
        v, omega, dt = 0.8, 0.15, 0.1
        true_pose[0] += v * dt * math.cos(true_pose[2])
        true_pose[1] += v * dt * math.sin(true_pose[2])
        true_pose[2] += omega * dt

        pf.predict(v, omega, dt)

        obs = []
        for lm in landmarks:
            dx, dy = lm[0] - true_pose[0], lm[1] - true_pose[1]
            true_range = math.sqrt(dx**2 + dy**2)
            obs.append((true_range + rng.normal(0, 0.3), lm))
        pf.update(obs)

        ess = pf.effective_sample_size()
        if ess < args.particles / 2:
            pf.resample()

        if step % 10 == 0:
            est = pf.estimate()
            err = np.linalg.norm(est[:2] - true_pose[:2])
            print(f"Step {step:3d} | True: ({true_pose[0]:6.2f}, {true_pose[1]:6.2f}) "
                  f"| Est: ({est[0]:6.2f}, {est[1]:6.2f}) "
                  f"| Error: {err:.4f} | ESS: {ess:.0f}")

    est = pf.estimate()
    print(f"\nFinal error: {np.linalg.norm(est[:2] - true_pose[:2]):.4f}")
