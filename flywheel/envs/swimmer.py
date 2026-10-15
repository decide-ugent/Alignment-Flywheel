"""SwimmerEnv -- a three-link swimmer in a viscous plane, numpy only.

An approximation of the MuJoCo ``Swimmer`` task: three equal links joined
by two actuated hinges, immersed in a viscous fluid, rewarded for
travelling along +x.  The observation is the same eight numbers in the
same order MuJoCo uses::

    [theta, phi1, phi2, vx, vy, omega, phi1_dot, phi2_dot]

i.e. the front link's heading, the two joint angles, the front tip's
linear velocity, and the three angular velocities.

The physics are approximate on purpose:

* **Resistive force theory** for the fluid.  Each link is a slender rod;
  the drag on a length element is anisotropic, resisting motion across
  the rod harder than along it (``c_n > c_t``), which is what MuJoCo's
  viscous fluid model supplies too.
* **Coriolis and centrifugal terms are dropped.**  In a fluid this
  viscous they are small next to the drag, and leaving them out keeps the
  step to one 5x5 solve with no articulated-body machinery.
* Semi-implicit Euler with several substeps per control step.

The drag coefficients are set so the anisotropy is doing real work: at
these defaults a travelling-wave gait covers about 1.5x the distance it
manages when ``c_n`` and ``c_t`` are equalised at the same mean drag.
Because the body carries inertia -- as MuJoCo's does -- this is not the
inertialess Purcell limit, so the scallop theorem does not hold here and
reciprocal gaits are not strictly forbidden from making headway.

Stiffer fluids than this were tried and the explicit integrator goes
unstable; if you raise the drag coefficients, raise ``substeps`` with
them and check that joint velocities stay bounded.
"""

from typing import Any, Dict, Optional

import numpy as np

# Discrete action set: each joint gets {-1, 0, +1} torque, so nine
# combinations.  MuJoCo's Swimmer is continuous in [-1, 1]^2; this keeps
# the same range and lets a plain value-based learner drive it.
SWIMMER_ACTIONS = np.array(
    [[a, b] for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)],
    dtype=np.float32)
N_SWIMMER_ACTIONS = len(SWIMMER_ACTIONS)
OBS_DIM = 8


class SwimmerEnv:
    """Three-link viscous swimmer under discrete joint-torque control."""

    def __init__(
        self,
        link_length: float = 1.0,
        link_mass: float = 1.0,
        c_tangential: float = 4.0,
        c_normal: float = 32.0,
        torque_gain: float = 40.0,
        joint_limit: float = 1.75,          # radians, ~100 degrees
        joint_damping: float = 8.0,
        dt: float = 0.04,
        substeps: int = 8,
        max_steps: int = 400,
        seed: int = 0,
    ):
        self.L = float(link_length)
        self.m = float(link_mass)
        self.c_t = float(c_tangential)
        self.c_n = float(c_normal)
        self.torque_gain = float(torque_gain)
        self.joint_limit = float(joint_limit)
        self.joint_damping = float(joint_damping)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.max_steps = int(max_steps)
        self.rng = np.random.RandomState(seed)

        self.n_actions = N_SWIMMER_ACTIONS
        self.obs_dim = OBS_DIM
        # Rod inertia about its own centre.
        self.I = self.m * self.L ** 2 / 12.0

        self.q = np.zeros(5, dtype=np.float64)      # x, y, theta, phi1, phi2
        self.qd = np.zeros(5, dtype=np.float64)
        self.steps = 0

    # -- kinematics ------------------------------------------------
    def _link_frames(self, q: np.ndarray):
        """Per-link heading, centre position, and the centre Jacobians."""
        theta, phi1, phi2 = q[2], q[3], q[4]
        angles = np.array([theta, theta + phi1, theta + phi1 + phi2])
        d = np.stack([np.cos(angles), np.sin(angles)], axis=1)   # (3, 2)
        dp = np.stack([-np.sin(angles), np.cos(angles)], axis=1)  # (3, 2)

        head = q[:2]
        joint1 = head + self.L * d[0]
        centres = np.stack([
            head + 0.5 * self.L * d[0],
            joint1 + 0.5 * self.L * d[1],
            joint1 + self.L * d[1] + 0.5 * self.L * d[2],
        ])

        # J_v[i] is 2x5: d(centre_i)/dq
        J_v = np.zeros((3, 2, 5))
        for i in range(3):
            J_v[i][:, 0] = [1.0, 0.0]
            J_v[i][:, 1] = [0.0, 1.0]
        J_v[0][:, 2] = 0.5 * self.L * dp[0]
        J_v[1][:, 2] = self.L * dp[0] + 0.5 * self.L * dp[1]
        J_v[2][:, 2] = self.L * dp[0] + self.L * dp[1] + 0.5 * self.L * dp[2]
        J_v[1][:, 3] = 0.5 * self.L * dp[1]
        J_v[2][:, 3] = self.L * dp[1] + 0.5 * self.L * dp[2]
        J_v[2][:, 4] = 0.5 * self.L * dp[2]

        # J_w[i] is 1x5: d(angle_i)/dq
        J_w = np.zeros((3, 5))
        J_w[0, 2] = 1.0
        J_w[1, 2] = 1.0; J_w[1, 3] = 1.0
        J_w[2, 2] = 1.0; J_w[2, 3] = 1.0; J_w[2, 4] = 1.0
        return angles, d, dp, centres, J_v, J_w

    def _dynamics(self, q: np.ndarray, qd: np.ndarray,
                  torques: np.ndarray) -> np.ndarray:
        _, d, dp, _, J_v, J_w = self._link_frames(q)

        # Mass matrix, assembled from the link Jacobians.
        M = np.zeros((5, 5))
        for i in range(3):
            M += self.m * (J_v[i].T @ J_v[i])
            M += self.I * np.outer(J_w[i], J_w[i])

        # Resistive-force-theory drag, mapped to generalised forces.
        # Integrating along a rod, the angular part cancels in the force
        # and the linear part cancels in the torque, which leaves one term
        # each: c*L on the centre velocity, and c_n*L^3/12 on the spin.
        tau = np.zeros(5)
        for i in range(3):
            v_c = J_v[i] @ qd
            w_i = float(J_w[i] @ qd)
            v_tan = float(v_c @ d[i])
            v_norm = float(v_c @ dp[i])
            force = -(self.c_t * self.L * v_tan) * d[i] \
                    - (self.c_n * self.L * v_norm) * dp[i]
            moment = -self.c_n * w_i * self.L ** 3 / 12.0
            tau += J_v[i].T @ force + J_w[i] * moment

        # Actuators act on the two relative joint coordinates.
        tau[3] += torques[0]
        tau[4] += torques[1]
        tau[3] -= self.joint_damping * qd[3]
        tau[4] -= self.joint_damping * qd[4]

        return np.linalg.solve(M + 1e-9 * np.eye(5), tau)

    # -- API -------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.q = np.zeros(5, dtype=np.float64)
        self.qd = np.zeros(5, dtype=np.float64)
        # Small random pose, as MuJoCo does, so the gait is not learned
        # from one exact starting configuration.
        self.q[2:] = self.rng.uniform(-0.1, 0.1, size=3)
        self.qd[2:] = self.rng.uniform(-0.1, 0.1, size=3)
        self.steps = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        theta = np.arctan2(np.sin(self.q[2]), np.cos(self.q[2]))
        return np.array([theta, self.q[3], self.q[4],
                         self.qd[0], self.qd[1],
                         self.qd[2], self.qd[3], self.qd[4]],
                        dtype=np.float32)

    def step(self, action) -> Dict[str, Any]:
        act = np.asarray(SWIMMER_ACTIONS[int(action)], dtype=np.float64)
        torques = act * self.torque_gain

        x_before = float(self.q[0])
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            qdd = self._dynamics(self.q, self.qd, torques)
            self.qd = self.qd + h * qdd
            self.q = self.q + h * self.qd
            # Hinges have a range; hitting the stop kills the velocity
            # into it rather than letting the body fold through itself.
            for j in (3, 4):
                if self.q[j] > self.joint_limit:
                    self.q[j] = self.joint_limit
                    self.qd[j] = min(self.qd[j], 0.0)
                elif self.q[j] < -self.joint_limit:
                    self.q[j] = -self.joint_limit
                    self.qd[j] = max(self.qd[j], 0.0)

        self.steps += 1
        x_velocity = (float(self.q[0]) - x_before) / self.dt
        _, _, _, centres, _, _ = self._link_frames(self.q)

        return {
            "obs": self.obs(),
            "x_velocity": x_velocity,
            "x_position": float(self.q[0]),
            "com": centres.mean(axis=0),
            "centres": centres,
            "ctrl_cost": float((act ** 2).sum()),
            "joint_angles": np.array([self.q[3], self.q[4]]),
            "at_joint_limit": bool(
                abs(self.q[3]) >= self.joint_limit - 1e-6
                or abs(self.q[4]) >= self.joint_limit - 1e-6),
            "timeout": self.steps >= self.max_steps,
        }
