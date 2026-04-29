"""SO-101 Forward / Inverse Kinematics (pure numpy).

Migrated from ILStudio's lerobot-kinematics implementation
(``deploy/robot/so101_sim/kinematics.py`` and ``deploy/robot/so101/kinematics.py``)
so the hil-serl-sim project can compute end-effector poses without
depending on an external robotics toolbox.

Convention (matches ILStudio)
-----------------------------
SO-101 has 6 joints in total: ``[Rotation, Pitch, Elbow, Wrist_Pitch,
Wrist_Roll, Jaw]``.  The FK/IK chain only models the 4 arm joints
(``[Pitch, Elbow, Wrist_Pitch, Wrist_Roll]`` = ``qpos[1:5]``); base
``Rotation`` and ``Jaw`` (gripper) are handled outside the chain.

* :func:`lerobot_FK` returns the 6-D pose ``[x, y, z, roll, pitch, yaw]``
  in the chain's local frame (i.e. excluding base rotation).
* :func:`compute_world_pose` composes ``Rz(joint[0]) * T_local`` to
  return the world-frame TCP pose.
* :func:`world_pose_delta` computes a wrap-around-safe 6-D pose
  difference between two world-frame poses.
"""

from __future__ import annotations

import math
from math import sqrt
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R


# ---------------------------------------------------------------------------
#  Precision rounding helpers (kept identical to ILStudio for parity)
# ---------------------------------------------------------------------------

def _atan2(first: float, second: float) -> float:
    return round(math.atan2(first, second), 6)


def _sin(angle: float) -> float:
    return round(math.sin(angle), 6)


def _cos(angle: float) -> float:
    return round(math.cos(angle), 6)


# ---------------------------------------------------------------------------
#  Elementary Transform chain
# ---------------------------------------------------------------------------

class ET:
    """Elementary Transform: a single fixed translation or rotational joint."""

    __slots__ = ("transform_type", "value", "is_joint")

    def __init__(self, transform_type: str, value: Optional[float] = None,
                 is_joint: bool = False):
        self.transform_type = transform_type
        self.value = value
        self.is_joint = is_joint

    @staticmethod
    def tx(value: float) -> "ET":
        return ET("tx", value, is_joint=False)

    @staticmethod
    def ty(value: float) -> "ET":
        return ET("ty", value, is_joint=False)

    @staticmethod
    def tz(value: float) -> "ET":
        return ET("tz", value, is_joint=False)

    @staticmethod
    def Rx() -> "ET":
        return ET("Rx", None, is_joint=True)

    @staticmethod
    def Ry() -> "ET":
        return ET("Ry", None, is_joint=True)

    @staticmethod
    def Rz() -> "ET":
        return ET("Rz", None, is_joint=True)

    def __mul__(self, other):
        chain = ETChain()
        chain.add(self)
        if isinstance(other, ETChain):
            for et in other.elements:
                chain.add(et)
        else:
            chain.add(other)
        return chain

    def get_transform(self, q: Optional[float] = None) -> np.ndarray:
        T = np.eye(4)
        if self.transform_type == "tx":
            T[0, 3] = self.value
        elif self.transform_type == "ty":
            T[1, 3] = self.value
        elif self.transform_type == "tz":
            T[2, 3] = self.value
        elif self.transform_type == "Rx":
            angle = q if q is not None else 0.0
            c, s = np.cos(angle), np.sin(angle)
            T[1, 1] = c; T[1, 2] = -s
            T[2, 1] = s; T[2, 2] = c
        elif self.transform_type == "Ry":
            angle = q if q is not None else 0.0
            c, s = np.cos(angle), np.sin(angle)
            T[0, 0] = c;  T[0, 2] = s
            T[2, 0] = -s; T[2, 2] = c
        elif self.transform_type == "Rz":
            angle = q if q is not None else 0.0
            c, s = np.cos(angle), np.sin(angle)
            T[0, 0] = c; T[0, 1] = -s
            T[1, 0] = s; T[1, 1] = c
        return T


class SE3:
    """Minimal SE3 wrapper used by :class:`ETChain` to mimic Spatial Math."""

    __slots__ = ("_T",)

    def __init__(self, T: np.ndarray):
        self._T = T if isinstance(T, np.ndarray) else np.eye(4)

    @property
    def A(self) -> np.ndarray:
        return self._T

    @property
    def t(self) -> np.ndarray:
        return self._T[:3, 3]

    @property
    def R(self) -> np.ndarray:
        return self._T[:3, :3]


class IKSolution:
    """Container returned by :meth:`ETChain.ikine_LM`."""

    __slots__ = ("q", "success")

    def __init__(self, q: np.ndarray, success: bool):
        self.q = q
        self.success = success


class ETChain:
    """Chain of :class:`ET` elements representing a serial robot arm."""

    def __init__(self):
        self.elements: List[ET] = []
        self.qlim: Optional[List[List[float]]] = None
        self.q: Optional[np.ndarray] = None

    def add(self, et: ET) -> None:
        self.elements.append(et)

    def __mul__(self, other):
        chain = ETChain()
        for et in self.elements:
            chain.add(et)
        if isinstance(other, ETChain):
            for et in other.elements:
                chain.add(et)
        else:
            chain.add(other)
        return chain

    def fkine(self, q) -> SE3:
        """Forward kinematics: joint angles -> SE3 pose."""
        T = np.eye(4)
        joint_idx = 0
        for et in self.elements:
            if et.is_joint:
                T = T @ et.get_transform(q[joint_idx])
                joint_idx += 1
            else:
                T = T @ et.get_transform()
        return SE3(T)

    def jacob0(self, q) -> np.ndarray:
        """Geometric Jacobian in the base frame."""
        n = len(q)
        J = np.zeros((6, n))

        T_ee = self.fkine(q).A
        p_ee = T_ee[:3, 3]

        joint_idx = 0
        T = np.eye(4)
        for et in self.elements:
            if et.is_joint:
                if et.transform_type == "Rx":
                    axis = T[:3, 0]
                elif et.transform_type == "Ry":
                    axis = T[:3, 1]
                elif et.transform_type == "Rz":
                    axis = T[:3, 2]
                else:
                    axis = np.zeros(3)

                p_joint = T[:3, 3]
                J[:3, joint_idx] = np.cross(axis, p_ee - p_joint)
                J[3:, joint_idx] = axis

                T = T @ et.get_transform(q[joint_idx])
                joint_idx += 1
            else:
                T = T @ et.get_transform()
        return J

    def ikine_LM(self, Tep: np.ndarray, q0, ilimit: int = 50,
                 slimit: int = 10, tol: float = 1e-6) -> IKSolution:
        """Levenberg-Marquardt inverse kinematics."""
        q = np.array(q0, dtype=float)

        for _ in range(slimit):
            for _ in range(ilimit):
                T_current = self.fkine(q)
                e = self._pose_error(Tep, T_current.A)

                if np.linalg.norm(e) < tol:
                    return IKSolution(q, True)

                J = self.jacob0(q)
                lambda_val = 0.01
                Jt = J.T
                H = Jt @ J + lambda_val * np.eye(len(q))
                dq = np.linalg.solve(H, Jt @ e)
                q = q + dq

                if self.qlim is not None:
                    q = np.clip(q, self.qlim[0], self.qlim[1])

        return IKSolution(q, False)

    @staticmethod
    def _pose_error(Tep: np.ndarray, T_current: np.ndarray) -> np.ndarray:
        """6-D error: 3-D position + 3-D angle-axis rotation."""
        e_pos = Tep[:3, 3] - T_current[:3, 3]

        R_err = Tep[:3, :3] @ T_current[:3, :3].T
        angle = np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1))

        if angle < 1e-6:
            e_rot = np.zeros(3)
        else:
            axis = np.array([
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ]) / (2 * np.sin(angle))
            e_rot = angle * axis

        return np.concatenate([e_pos, e_rot])


# ---------------------------------------------------------------------------
#  SO-101 specific factory and FK/IK helpers
# ---------------------------------------------------------------------------

def create_so101() -> ETChain:
    """Build the 4-DOF SO-101 chain (excludes base rotation and gripper).

    Joint order in the returned chain: ``[Pitch, Elbow, Wrist_Pitch,
    Wrist_Roll]`` (i.e. ``qpos[1:5]``).
    """
    # Joint 1: Pitch (shoulder_lift)
    E4 = ET.tx(0.02943);  E5 = ET.tz(0.05504);  E6 = ET.Ry()
    # Joint 2: Elbow
    E7 = ET.tx(0.1127);   E8 = ET.tz(-0.02798); E9 = ET.Ry()
    # Joint 3: Wrist Pitch
    E10 = ET.tx(0.13504); E11 = ET.tz(0.00519); E12 = ET.Ry()
    # Joint 4: Wrist Roll
    E13 = ET.tx(0.0593);  E14 = ET.tz(0.00996); E15 = ET.Rx()

    so101 = E4 * E5 * E6 * E7 * E8 * E9 * E10 * E11 * E12 * E13 * E14 * E15

    so101.qlim = [[-3.14158, -0.2, -1.5, -3.14158],
                  [0.2,      3.14158, 1.5, 3.14158]]

    return so101


# Module-level singleton avoids rebuilding the chain on every step.
_DEFAULT_ROBOT: Optional[ETChain] = None


def default_robot() -> ETChain:
    """Return a process-wide cached SO-101 chain instance."""
    global _DEFAULT_ROBOT
    if _DEFAULT_ROBOT is None:
        _DEFAULT_ROBOT = create_so101()
    return _DEFAULT_ROBOT


def lerobot_FK(qpos_data, robot: Optional[ETChain] = None) -> np.ndarray:
    """Forward kinematics in the chain's local frame.

    Parameters
    ----------
    qpos_data : array-like, shape (4,)
        Joint angles ``[Pitch, Elbow, Wrist_Pitch, Wrist_Roll]`` in
        radians.
    robot : ETChain, optional
        Defaults to :func:`default_robot`.

    Returns
    -------
    np.ndarray, shape (6,)
        ``[X, Y, Z, roll, pitch, yaw]`` (ZYX intrinsic Euler).
    """
    if robot is None:
        robot = default_robot()
    if len(qpos_data) != len(robot.qlim[0]):
        raise ValueError(
            f"Joint dimensions mismatch: expected {len(robot.qlim[0])}, "
            f"got {len(qpos_data)}"
        )

    T = robot.fkine(qpos_data)
    X, Y, Z = T.t
    R_mat = T.R

    # ZYX Euler decomposition (matches ILStudio):
    #   beta  -> pitch  (Y)
    #   alpha -> yaw    (Z)
    #   gamma -> roll   (X)
    beta = _atan2(-R_mat[2, 0], sqrt(R_mat[0, 0] ** 2 + R_mat[1, 0] ** 2))

    cos_b = _cos(beta)
    if cos_b != 0:
        alpha = _atan2(R_mat[1, 0] / cos_b, R_mat[0, 0] / cos_b)
        gamma = _atan2(R_mat[2, 1] / cos_b, R_mat[2, 2] / cos_b)
    else:
        alpha = 0.0
        gamma = _atan2(R_mat[0, 1], R_mat[1, 1])

    return np.array([X, Y, Z, gamma, beta, alpha], dtype=np.float64)


def lerobot_IK(q_now, target_pose, robot: Optional[ETChain] = None,
               fast_mode: bool = False) -> Tuple[np.ndarray, bool]:
    """Inverse kinematics: ``[X, Y, Z, roll, pitch, yaw]`` -> joint angles.

    Parameters
    ----------
    q_now : array-like, shape (4,)
        Seed joint configuration (typically the current joints).
    target_pose : array-like, shape (6,)
        Desired pose ``[X, Y, Z, roll, pitch, yaw]`` (radians) in the
        chain's local frame.
    robot : ETChain, optional
        Defaults to :func:`default_robot`.
    fast_mode : bool, default False
        If True use a single fast LM attempt suitable for real-time
        control (~ms latency).  Otherwise try a sequence of progressively
        looser attempts to maximise success rate.

    Returns
    -------
    (np.ndarray, bool)
        Recovered joint configuration and success flag.  If all
        attempts fail in non-fast mode, the joint vector is filled with
        ``-1`` (matches ILStudio behaviour) and ``success=False``.
    """
    if robot is None:
        robot = default_robot()
    if len(q_now) != len(robot.qlim[0]):
        raise ValueError(
            f"Joint dimensions mismatch: expected {len(robot.qlim[0])}, "
            f"got {len(q_now)}"
        )

    x, y, z, roll, pitch, yaw = target_pose
    R_mat = R.from_euler("xyz", [roll, pitch, yaw], degrees=False).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R_mat
    T[:3, 3] = [x, y, z]

    q_now = np.array(q_now, dtype=np.float64)

    if fast_mode:
        sol = robot.ikine_LM(Tep=T, q0=q_now, ilimit=10, slimit=1, tol=5e-3)
        return sol.q, sol.success

    # Try 1: standard LM seeded from current pose.
    sol = robot.ikine_LM(Tep=T, q0=q_now, ilimit=30, slimit=10, tol=1e-3)
    if sol.success:
        return sol.q, True

    # Try 2: looser tolerance.
    sol = robot.ikine_LM(Tep=T, q0=q_now, ilimit=50, slimit=20, tol=5e-3)
    if sol.success:
        return sol.q, True

    # Try 3: random seed perturbations.
    for _ in range(3):
        q_perturbed = q_now + np.random.uniform(-0.1, 0.1, len(q_now))
        q_perturbed = np.clip(q_perturbed, robot.qlim[0], robot.qlim[1])
        sol = robot.ikine_LM(Tep=T, q0=q_perturbed, ilimit=50, slimit=10,
                             tol=5e-3)
        if sol.success:
            return sol.q, True

    return -1.0 * np.ones(len(q_now), dtype=np.float64), False


def compute_jacobian(qpos_data, robot: Optional[ETChain] = None) -> np.ndarray:
    """Geometric Jacobian for the 4-DOF chain."""
    if robot is None:
        robot = default_robot()
    if len(qpos_data) != len(robot.qlim[0]):
        raise ValueError("Joint dimensions mismatch")
    return robot.jacob0(qpos_data)


def manipulability(J: np.ndarray) -> Tuple[float, float]:
    """Yoshikawa manipulability measure and condition number."""
    s = np.linalg.svd(J, compute_uv=False)
    m = sqrt(np.prod(s))
    condition = s[0] / s[-1] if s[-1] > 1e-10 else float("inf")
    return m, condition


# ---------------------------------------------------------------------------
#  World-frame helpers (compose base rotation with the local FK chain)
# ---------------------------------------------------------------------------

def _rz_matrix(angle: float) -> np.ndarray:
    """3x3 rotation about the Z axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]])


def _matrix_to_zyx_euler(R_mat: np.ndarray) -> np.ndarray:
    """Decompose a rotation matrix into ZYX intrinsic Euler ``[roll, pitch, yaw]``.

    Uses the same convention as :func:`lerobot_FK` (gamma=roll, beta=pitch,
    alpha=yaw).  Robust to the singularity at ``cos(pitch) ~= 0`` by
    falling back to a different formula.
    """
    sy = sqrt(R_mat[0, 0] ** 2 + R_mat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll = math.atan2(R_mat[2, 1], R_mat[2, 2])
        pitch = math.atan2(-R_mat[2, 0], sy)
        yaw = math.atan2(R_mat[1, 0], R_mat[0, 0])
    else:
        roll = math.atan2(-R_mat[1, 2], R_mat[1, 1])
        pitch = math.atan2(-R_mat[2, 0], sy)
        yaw = 0.0

    return np.array([roll, pitch, yaw], dtype=np.float64)


def compute_world_pose(qpos_full, robot: Optional[ETChain] = None) -> np.ndarray:
    """World-frame TCP pose ``[x, y, z, roll, pitch, yaw]``.

    Composes ``T_world = Rz(qpos_full[0]) @ T_local``, where ``T_local``
    is the SE3 returned by the 4-DOF chain on ``qpos_full[1:5]``.

    Parameters
    ----------
    qpos_full : array-like, shape (5,) or (6,)
        Full joint vector ``[Rotation, Pitch, Elbow, Wrist_Pitch,
        Wrist_Roll, (Jaw)]``.  The optional last gripper component is
        ignored.
    robot : ETChain, optional
        Defaults to :func:`default_robot`.

    Returns
    -------
    np.ndarray, shape (6,)
        ``[x, y, z, roll, pitch, yaw]`` in the world frame, radians.
    """
    qpos_full = np.asarray(qpos_full, dtype=np.float64)
    if qpos_full.shape[0] < 5:
        raise ValueError(
            f"compute_world_pose expects at least 5 joints, got "
            f"{qpos_full.shape[0]}"
        )

    if robot is None:
        robot = default_robot()

    j0 = float(qpos_full[0])
    arm_q = qpos_full[1:5]

    T_local = robot.fkine(arm_q).A
    Rz = _rz_matrix(j0)

    R_local = T_local[:3, :3]
    t_local = T_local[:3, 3]

    R_world = Rz @ R_local
    t_world = Rz @ t_local

    rpy = _matrix_to_zyx_euler(R_world)
    return np.array([t_world[0], t_world[1], t_world[2],
                     rpy[0], rpy[1], rpy[2]], dtype=np.float64)


def _wrap_angle(a: float) -> float:
    """Wrap an angle to the half-open interval ``(-pi, pi]``."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def world_pose_delta(curr_pose, prev_pose) -> np.ndarray:
    """Compute ``curr_pose - prev_pose`` with wrap-around on the rotation part.

    Parameters
    ----------
    curr_pose, prev_pose : array-like, shape (6,)
        Two world-frame poses ``[x, y, z, roll, pitch, yaw]``.

    Returns
    -------
    np.ndarray, shape (6,)
        Delta pose with the rotation components wrapped to ``(-pi, pi]``
        so that two consecutive observations near ``±pi`` produce a small
        delta rather than a ``2*pi`` jump.
    """
    curr = np.asarray(curr_pose, dtype=np.float64)
    prev = np.asarray(prev_pose, dtype=np.float64)
    delta = np.zeros(6, dtype=np.float64)
    delta[:3] = curr[:3] - prev[:3]
    for i in range(3, 6):
        delta[i] = _wrap_angle(curr[i] - prev[i])
    return delta


# Friendly aliases for downstream code.
forward_kinematics_local = lerobot_FK
inverse_kinematics_local = lerobot_IK
forward_kinematics_world = compute_world_pose


# ---------------------------------------------------------------------------
#  JAX-friendly batched world-frame FK (used by data pipeline learner side)
# ---------------------------------------------------------------------------
#
# This is a hand-rolled re-implementation of ``compute_world_pose`` that
# works entirely on ``jax.numpy`` arrays so it can be ``vmap``-ed over a
# batch dimension and run under JIT inside the learner.  The chain
# constants are hardcoded to match :func:`create_so101`; the IK side is
# **not** ported (actor uses the numpy LM solver for single-step IK).
#
# Layout matches :func:`compute_world_pose`:
#     qpos5 = [j0=base_yaw, j1=Pitch, j2=Elbow, j3=WristPitch, j4=WristRoll]
#     output = [x, y, z, roll, pitch, yaw]   (world frame, ZYX Euler)
#
# Numerical agreement with the numpy implementation: ~1e-6 (numpy version
# rounds intermediate trig to 6 decimals; jax version does not).

try:  # pragma: no cover - jax is already a project dep
    import jax.numpy as _jnp
    _HAS_JAX = True
except ImportError:  # pragma: no cover
    _jnp = None
    _HAS_JAX = False


# SO-101 chain constants (must match create_so101).  Joint order is
# [j1=Pitch (Ry), j2=Elbow (Ry), j3=WristPitch (Ry), j4=WristRoll (Rx)].
_LINK_TRANSLATIONS = (
    (0.02943, 0.0, 0.05504),   # before joint 1
    (0.11270, 0.0, -0.02798),  # before joint 2
    (0.13504, 0.0, 0.00519),   # before joint 3
    (0.05930, 0.0, 0.00996),   # before joint 4
)


def _const_translation_jax(t_xyz):
    """Build a constant 4x4 translation matrix on jnp."""
    T = _jnp.eye(4)
    T = T.at[0, 3].set(t_xyz[0])
    T = T.at[1, 3].set(t_xyz[1])
    T = T.at[2, 3].set(t_xyz[2])
    return T


def _Ry_jax(angle):
    """Ry rotation matrix for batched ``angle`` of shape ``(...,)``.

    Returns ``(..., 4, 4)``.
    """
    c = _jnp.cos(angle)
    s = _jnp.sin(angle)
    zero = _jnp.zeros_like(angle)
    one = _jnp.ones_like(angle)
    row0 = _jnp.stack([c,    zero, s,    zero], axis=-1)
    row1 = _jnp.stack([zero, one,  zero, zero], axis=-1)
    row2 = _jnp.stack([-s,   zero, c,    zero], axis=-1)
    row3 = _jnp.stack([zero, zero, zero, one],  axis=-1)
    return _jnp.stack([row0, row1, row2, row3], axis=-2)


def _Rx_jax(angle):
    """Rx rotation matrix for batched ``angle`` of shape ``(...,)``.

    Returns ``(..., 4, 4)``.
    """
    c = _jnp.cos(angle)
    s = _jnp.sin(angle)
    zero = _jnp.zeros_like(angle)
    one = _jnp.ones_like(angle)
    row0 = _jnp.stack([one,  zero, zero, zero], axis=-1)
    row1 = _jnp.stack([zero, c,    -s,   zero], axis=-1)
    row2 = _jnp.stack([zero, s,    c,    zero], axis=-1)
    row3 = _jnp.stack([zero, zero, zero, one],  axis=-1)
    return _jnp.stack([row0, row1, row2, row3], axis=-2)


def _Rz_jax(angle):
    """Rz rotation matrix for batched ``angle`` of shape ``(...,)``.

    Returns ``(..., 4, 4)``.
    """
    c = _jnp.cos(angle)
    s = _jnp.sin(angle)
    zero = _jnp.zeros_like(angle)
    one = _jnp.ones_like(angle)
    row0 = _jnp.stack([c,    -s,   zero, zero], axis=-1)
    row1 = _jnp.stack([s,    c,    zero, zero], axis=-1)
    row2 = _jnp.stack([zero, zero, one,  zero], axis=-1)
    row3 = _jnp.stack([zero, zero, zero, one],  axis=-1)
    return _jnp.stack([row0, row1, row2, row3], axis=-2)


def _matrix_to_zyx_euler_jax(R_mat):
    """Decompose batched 3x3 rotation matrices into ZYX Euler.

    Same convention as :func:`_matrix_to_zyx_euler` and :func:`lerobot_FK`.
    Robust to the singularity at ``cos(pitch) ~= 0`` via :func:`jnp.where`.

    Parameters
    ----------
    R_mat : jnp.ndarray, shape ``(..., 3, 3)``

    Returns
    -------
    jnp.ndarray, shape ``(..., 3)``  — ``[roll, pitch, yaw]``.
    """
    sy = _jnp.sqrt(R_mat[..., 0, 0] ** 2 + R_mat[..., 1, 0] ** 2)
    singular = sy < 1e-6

    roll = _jnp.arctan2(R_mat[..., 2, 1], R_mat[..., 2, 2])
    pitch = _jnp.arctan2(-R_mat[..., 2, 0], sy)
    yaw = _jnp.arctan2(R_mat[..., 1, 0], R_mat[..., 0, 0])

    roll_s = _jnp.arctan2(-R_mat[..., 1, 2], R_mat[..., 1, 1])
    pitch_s = _jnp.arctan2(-R_mat[..., 2, 0], sy)
    yaw_s = _jnp.zeros_like(yaw)

    roll = _jnp.where(singular, roll_s, roll)
    pitch = _jnp.where(singular, pitch_s, pitch)
    yaw = _jnp.where(singular, yaw_s, yaw)

    return _jnp.stack([roll, pitch, yaw], axis=-1)


def compute_world_pose_jax(qpos5):
    """Batched JAX implementation of :func:`compute_world_pose`.

    Parameters
    ----------
    qpos5 : array-like, shape ``(..., 5)``
        Joint vector ``[base_yaw, Pitch, Elbow, WristPitch, WristRoll]``.

    Returns
    -------
    jnp.ndarray, shape ``(..., 6)``
        World-frame ``[x, y, z, roll, pitch, yaw]`` (radians).

    Notes
    -----
    Hardcodes the SO-101 chain constants from :func:`create_so101` so it
    can run under JIT.  Numerical agreement with the numpy version is
    ~1e-6 (the numpy version rounds intermediate trig to 6 decimals).
    """
    if not _HAS_JAX:
        raise ImportError(
            "compute_world_pose_jax requires jax; install jax to use it."
        )
    qpos5 = _jnp.asarray(qpos5)

    j0 = qpos5[..., 0]
    j1 = qpos5[..., 1]
    j2 = qpos5[..., 2]
    j3 = qpos5[..., 3]
    j4 = qpos5[..., 4]

    T1_t = _const_translation_jax(_LINK_TRANSLATIONS[0])
    T2_t = _const_translation_jax(_LINK_TRANSLATIONS[1])
    T3_t = _const_translation_jax(_LINK_TRANSLATIONS[2])
    T4_t = _const_translation_jax(_LINK_TRANSLATIONS[3])

    R_j1 = _Ry_jax(j1)
    R_j2 = _Ry_jax(j2)
    R_j3 = _Ry_jax(j3)
    R_j4 = _Rx_jax(j4)

    # Local chain: T_local = T1 @ Ry(j1) @ T2 @ Ry(j2) @ T3 @ Ry(j3) @ T4 @ Rx(j4)
    # ``T*_t`` are (4, 4) constants; ``R_*`` are (..., 4, 4); jnp.matmul
    # broadcasts the leading dims automatically.
    T_local = T1_t @ R_j1
    T_local = T_local @ T2_t @ R_j2
    T_local = T_local @ T3_t @ R_j3
    T_local = T_local @ T4_t @ R_j4

    Rz = _Rz_jax(j0)
    T_world = Rz @ T_local

    t_world = T_world[..., :3, 3]
    rpy = _matrix_to_zyx_euler_jax(T_world[..., :3, :3])
    return _jnp.concatenate([t_world, rpy], axis=-1)


__all__ = [
    "ET",
    "ETChain",
    "SE3",
    "IKSolution",
    "create_so101",
    "default_robot",
    "lerobot_FK",
    "lerobot_IK",
    "compute_jacobian",
    "manipulability",
    "compute_world_pose",
    "compute_world_pose_jax",
    "world_pose_delta",
    "forward_kinematics_local",
    "inverse_kinematics_local",
    "forward_kinematics_world",
]
