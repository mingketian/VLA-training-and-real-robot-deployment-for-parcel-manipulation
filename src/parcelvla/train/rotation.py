"""Which rotation convention is ``(rx, ry, rz)`` actually in?

The recorded pose is ``(x, y, z, rx, ry, rz)``. The first three are metres and nobody
argues about them. The last three are three numbers in radians, and there are at least
two incompatible things they could be:

* a **rotation vector** (axis-angle): direction is the axis, magnitude is the angle
* **Euler angles**: three sequential rotations about named axes, in one of twelve orders

Both are three floats in radians. Both look identical in a CSV. They agree exactly at
zero and approximately for small rotations, which is the worst possible failure mode:
a converter written for the wrong one passes every unit test built from short motions
and then produces a wrist that rolls the wrong way on the one trajectory with a real
reorientation in it.

This module answers the question with data instead of with a guess. The answer for the
deployed cell is **rotation vector** — that is what Duco's ``get_tcp_pose_coord``
returns and what ``servoj_pose`` accepts — but the check is what makes that a finding
rather than an assumption, and it is worth re-running on any new recording rig.

The test
--------
:func:`identify_convention` replays a recorded trajectory under each candidate
convention and measures how well the *composition* closes:

    R(pose[t]) composed with the recorded delta should equal R(pose[t+1])

Under the correct convention the residual is numerical noise. Under the wrong one it
grows with the size of the rotation, because the two parameterisations only coincide
near the identity. Ranking conventions by residual therefore identifies the right one
from any trajectory that actually rotates.

Nothing here needs SciPy. The rotations are 3x3 matrices built by hand, which keeps the
module importable in the same places as the rest of the package.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "Convention",
    "ConventionScore",
    "rotvec_to_matrix",
    "matrix_to_rotvec",
    "euler_to_matrix",
    "matrix_to_euler",
    "to_matrix",
    "from_matrix",
    "compose",
    "relative",
    "geodesic_distance",
    "identify_convention",
]

Vector3 = Sequence[float]
Matrix3 = tuple[tuple[float, float, float], ...]

_EPS = 1e-12
_IDENTITY: Matrix3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class Convention(str, Enum):
    """What ``(rx, ry, rz)`` means."""

    ROTVEC = "rotvec"
    """Axis-angle. What the Duco API speaks, and what this deployment uses."""

    EULER_XYZ = "euler_xyz"
    """Extrinsic X, then Y, then Z."""

    EULER_ZYX = "euler_zyx"
    """Extrinsic Z, then Y, then X - i.e. intrinsic yaw-pitch-roll."""


# ── primitives ────────────────────────────────────────────────────────────
def _matmul(a: Matrix3, b: Matrix3) -> Matrix3:
    return tuple(
        tuple(sum(a[row][k] * b[k][col] for k in range(3)) for col in range(3))
        for row in range(3)
    )


def _transpose(a: Matrix3) -> Matrix3:
    return tuple(tuple(a[row][col] for row in range(3)) for col in range(3))


def _axis_matrix(axis: str, angle: float) -> Matrix3:
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    if axis == "y":
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    if axis == "z":
        return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    raise ValueError(f"unknown axis {axis!r}")


def rotvec_to_matrix(rotvec: Vector3) -> Matrix3:
    """Rodrigues' formula."""
    rx, ry, rz = (float(value) for value in rotvec)
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < _EPS:
        return _IDENTITY
    kx, ky, kz = rx / theta, ry / theta, rz / theta
    c, s, v = math.cos(theta), math.sin(theta), 1.0 - math.cos(theta)
    return (
        (kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s),
        (ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s),
        (kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c),
    )


def _rotation_angle(matrix: Matrix3) -> tuple[float, float, float, float]:
    """Return ``(theta, ax, ay, az)`` where ``a`` is 2*sin(theta) times the unit axis.

    ``theta`` comes from ``atan2(sin, cos)`` rather than ``acos(cos)``. That matters:
    ``acos`` has infinite derivative at +-1, so a rotation matrix carrying 1e-16 of
    floating-point noise reports an angle of ~1e-8 rad instead of 0. Across a chunk of
    16 composed steps that noise is larger than several of the differences these
    functions exist to measure. ``atan2`` is well conditioned over the whole range.
    """
    ax = matrix[2][1] - matrix[1][2]
    ay = matrix[0][2] - matrix[2][0]
    az = matrix[1][0] - matrix[0][1]
    sin_theta = 0.5 * math.sqrt(ax * ax + ay * ay + az * az)
    cos_theta = (matrix[0][0] + matrix[1][1] + matrix[2][2] - 1.0) / 2.0
    return math.atan2(sin_theta, cos_theta), ax, ay, az


def matrix_to_rotvec(matrix: Matrix3) -> tuple[float, float, float]:
    """Inverse of :func:`rotvec_to_matrix`, valid through theta = pi."""
    theta, ax, ay, az = _rotation_angle(matrix)

    if theta < 1e-9:
        return (0.0, 0.0, 0.0)

    if math.pi - theta > 1e-5:
        scale = theta / (2.0 * math.sin(theta))
        return (ax * scale, ay * scale, az * scale)

    # Near pi the antisymmetric part vanishes. R + I = 2 k k^T, so every column of
    # R + I is parallel to the axis; take the longest one, which is the best
    # conditioned, and fix its sign against the antisymmetric part where that still
    # carries signal.
    plus_identity = tuple(
        tuple(matrix[row][col] + (1.0 if row == col else 0.0) for row in range(3))
        for col in range(3)
    )
    column = max(plus_identity, key=lambda col: sum(value * value for value in col))
    norm = math.sqrt(sum(value * value for value in column))
    if norm < 1e-12:  # pragma: no cover - only reachable for a non-rotation matrix
        return (0.0, 0.0, 0.0)
    axis = [value / norm for value in column]
    if axis[0] * ax + axis[1] * ay + axis[2] * az < 0:
        axis = [-value for value in axis]
    return (axis[0] * theta, axis[1] * theta, axis[2] * theta)


def euler_to_matrix(angles: Vector3, order: str = "xyz") -> Matrix3:
    """Extrinsic Euler angles applied in ``order``."""
    if sorted(order) != ["x", "y", "z"]:
        raise ValueError(
            f"order={order!r} must be a permutation of 'xyz'; got {sorted(order)}"
        )
    first, second, third = (float(value) for value in angles)
    # The tuple is always (rx, ry, rz); `order` changes only which is applied first.
    values = {"x": first, "y": second, "z": third}
    matrix = _IDENTITY
    for axis in order:
        matrix = _matmul(_axis_matrix(axis, values[axis]), matrix)
    return matrix


def matrix_to_euler(matrix: Matrix3, order: str = "xyz") -> tuple[float, float, float]:
    """Inverse of :func:`euler_to_matrix`, returned as ``(rx, ry, rz)``.

    The decomposition has to match how :func:`euler_to_matrix` composes, which is
    extrinsic: ``"xyz"`` builds ``Rz @ Ry @ Rx`` and ``"zyx"`` builds ``Rx @ Ry @ Rz``.
    Reading the formula for one out of a textbook and pairing it with the other is a
    silent bug - both round-trip perfectly at zero rotation and diverge smoothly from
    there, so it survives any test built from small motions.

    At gimbal lock only the sum or difference of ``rx`` and ``rz`` is determined. The
    convention here is to set ``rz = 0`` and put the whole rotation into ``rx``, which
    keeps the returned triple a valid decomposition even though it is not the only one.
    """
    if order == "xyz":  # R = Rz @ Ry @ Rx
        sin_b = min(max(-matrix[2][0], -1.0), 1.0)
        ry = math.asin(sin_b)
        if abs(sin_b) < 1.0 - 1e-9:
            return (
                math.atan2(matrix[2][1], matrix[2][2]),
                ry,
                math.atan2(matrix[1][0], matrix[0][0]),
            )
        if sin_b > 0:
            return (math.atan2(matrix[0][1], matrix[0][2]), ry, 0.0)
        return (math.atan2(-matrix[0][1], -matrix[0][2]), ry, 0.0)

    if order == "zyx":  # R = Rx @ Ry @ Rz
        sin_b = min(max(matrix[0][2], -1.0), 1.0)
        ry = math.asin(sin_b)
        if abs(sin_b) < 1.0 - 1e-9:
            return (
                math.atan2(-matrix[1][2], matrix[2][2]),
                ry,
                math.atan2(-matrix[0][1], matrix[0][0]),
            )
        if sin_b > 0:
            return (math.atan2(matrix[1][0], matrix[1][1]), ry, 0.0)
        return (-math.atan2(matrix[1][0], matrix[1][1]), ry, 0.0)

    raise ValueError(f"unsupported Euler order {order!r}")


def to_matrix(angles: Vector3, convention: Convention) -> Matrix3:
    if convention is Convention.ROTVEC:
        return rotvec_to_matrix(angles)
    if convention is Convention.EULER_XYZ:
        return euler_to_matrix(angles, "xyz")
    return euler_to_matrix(angles, "zyx")


def from_matrix(matrix: Matrix3, convention: Convention) -> tuple[float, float, float]:
    if convention is Convention.ROTVEC:
        return matrix_to_rotvec(matrix)
    if convention is Convention.EULER_XYZ:
        return matrix_to_euler(matrix, "xyz")
    return matrix_to_euler(matrix, "zyx")


def compose(
    current: Vector3, delta: Vector3, convention: Convention = Convention.ROTVEC
) -> tuple[float, float, float]:
    """Apply a rotation delta to a current rotation, in the given convention.

    This is the operation :mod:`parcelvla.control.arm` performs on every chunk step.
    Composing on SO(3) rather than adding component-wise is only necessary once the
    per-step rotation stops being small — which is exactly why the guards cap it.
    """
    result = _matmul(to_matrix(delta, convention), to_matrix(current, convention))
    return from_matrix(result, convention)


def relative(
    start: Vector3, end: Vector3, convention: Convention = Convention.ROTVEC
) -> tuple[float, float, float]:
    """The delta that takes ``start`` to ``end``. Inverse of :func:`compose`."""
    result = _matmul(to_matrix(end, convention), _transpose(to_matrix(start, convention)))
    return from_matrix(result, convention)


def geodesic_distance(first: Vector3, second: Vector3, convention: Convention) -> float:
    """Angle of the rotation taking ``first`` to ``second``, in radians.

    The only honest error metric for rotations. Euclidean distance between angle
    triples is discontinuous at wrap-around and meaningless near gimbal lock, and will
    report a large error for two rotations that are in fact identical.
    """
    delta = _matmul(
        to_matrix(second, convention), _transpose(to_matrix(first, convention))
    )
    return _rotation_angle(delta)[0]


# ── identification ────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ConventionScore:
    """How well one candidate convention explains a recorded trajectory."""

    convention: Convention
    mean_residual_rad: float
    max_residual_rad: float
    samples: int

    @property
    def mean_residual_deg(self) -> float:
        return math.degrees(self.mean_residual_rad)

    def __str__(self) -> str:
        return (
            f"{self.convention.value:<10} mean {self.mean_residual_deg:8.4f} deg  "
            f"max {math.degrees(self.max_residual_rad):8.4f} deg  "
            f"({self.samples} samples)"
        )


def identify_convention(
    rotations: Iterable[Vector3],
    deltas: Iterable[Vector3],
    *,
    min_rotation_rad: float = math.radians(2.0),
) -> list[ConventionScore]:
    """Rank conventions by how well ``rotation[t] * delta[t] == rotation[t+1]`` holds.

    Args:
        rotations: The recorded ``(rx, ry, rz)`` at each frame.
        deltas: The recorded delta between consecutive frames.
        min_rotation_rad: Frames whose rotation is smaller than this are skipped. Every
            convention agrees near the identity, so near-identity frames carry no
            information and only dilute the mean. Two degrees is enough to separate
            them and small enough that most trajectories have some.

    Returns:
        Scores sorted best-first. If the top two are within an order of magnitude, the
        trajectory did not rotate enough to decide, and the caller should say so rather
        than believing the ranking.
    """
    rotation_list = [tuple(float(v) for v in item) for item in rotations]
    delta_list = [tuple(float(v) for v in item) for item in deltas]
    if len(rotation_list) < 2:
        raise ValueError("need at least two frames to identify a rotation convention")
    if len(delta_list) < len(rotation_list) - 1:
        raise ValueError(
            f"got {len(delta_list)} deltas for {len(rotation_list)} rotations; "
            "expected at least one fewer delta than frames"
        )

    scores: list[ConventionScore] = []
    for convention in Convention:
        residuals: list[float] = []
        for index in range(len(rotation_list) - 1):
            delta = delta_list[index]
            if math.sqrt(sum(value * value for value in delta)) < min_rotation_rad:
                continue
            predicted = compose(rotation_list[index], delta, convention)
            residuals.append(
                geodesic_distance(predicted, rotation_list[index + 1], convention)
            )
        if not residuals:
            continue
        scores.append(
            ConventionScore(
                convention=convention,
                mean_residual_rad=sum(residuals) / len(residuals),
                max_residual_rad=max(residuals),
                samples=len(residuals),
            )
        )

    if not scores:
        raise ValueError(
            "no frame rotated more than min_rotation_rad; this trajectory cannot "
            "distinguish rotation conventions"
        )
    return sorted(scores, key=lambda score: score.mean_residual_rad)
