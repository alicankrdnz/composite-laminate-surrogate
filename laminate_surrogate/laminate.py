"""Laminate definition and laminate configuration generator.

Ply ordering convention: ply index 0 is the **bottom** ply (z = -h/2) and the
last ply is the top ply (z = +h/2). Angles are in degrees, measured from the
laminate x-axis to the fibre direction (counter-clockwise positive).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .materials import Lamina

DEFAULT_ANGLES = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)


@dataclass
class Laminate:
    """A stack of plies made of one lamina material."""

    angles: np.ndarray  # [deg], shape (n,)
    material: Lamina
    thicknesses: Optional[np.ndarray] = None  # [mm], shape (n,); default t_ply
    name: str = ""
    _z: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.angles = np.asarray(self.angles, dtype=float).ravel()
        if self.angles.size == 0:
            raise ValueError("Laminate needs at least one ply")
        if self.thicknesses is None:
            self.thicknesses = np.full(self.angles.size, self.material.t_ply)
        self.thicknesses = np.asarray(self.thicknesses, dtype=float).ravel()
        if self.thicknesses.shape != self.angles.shape:
            raise ValueError("angles and thicknesses must have the same length")
        if np.any(self.thicknesses <= 0):
            raise ValueError("ply thicknesses must be positive")
        h = self.thicknesses.sum()
        self._z = np.concatenate([[-h / 2.0], -h / 2.0 + np.cumsum(self.thicknesses)])

    # ---------------------------------------------------------------- geometry
    @property
    def n_plies(self) -> int:
        return int(self.angles.size)

    @property
    def thickness(self) -> float:
        return float(self.thicknesses.sum())

    @property
    def z(self) -> np.ndarray:
        """Ply interface coordinates, shape (n+1,), from bottom to top."""
        return self._z

    @property
    def z_mid(self) -> np.ndarray:
        return 0.5 * (self._z[:-1] + self._z[1:])

    @property
    def areal_mass(self) -> float:
        """Areal mass [kg/m^2] (rho [kg/m^3] * h [mm] * 1e-3)."""
        return self.material.rho * self.thickness * 1e-3

    def is_symmetric(self, tol: float = 1e-9) -> bool:
        return bool(
            np.allclose(self.angles, self.angles[::-1], atol=tol)
            and np.allclose(self.thicknesses, self.thicknesses[::-1], atol=tol)
        )

    def is_balanced(self, tol: float = 1e-9) -> bool:
        """Every off-axis ply +theta has a matching -theta ply of equal thickness."""
        for a in np.unique(np.round(self.angles, 6)):
            if np.isclose(a % 90.0, 0.0):
                continue
            tp = self.thicknesses[np.isclose(self.angles, a)].sum()
            tm = self.thicknesses[np.isclose(self.angles, -a)].sum()
            if abs(tp - tm) > tol:
                return False
        return True

    def stacking_string(self) -> str:
        """Compact notation, e.g. ``[0/45/-45/90]s`` for symmetric laminates."""
        ang = [f"{a:g}" for a in self.angles]
        if self.is_symmetric() and self.n_plies % 2 == 0:
            return "[" + "/".join(ang[: self.n_plies // 2]) + "]s"
        return "[" + "/".join(ang) + "]"

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"Laminate({self.stacking_string()}, {self.material.name}, "
                f"h={self.thickness:.3f} mm)")


# ---------------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------------
def symmetric(half_angles: Sequence[float], material: Lamina,
              t_ply: Optional[float] = None, name: str = "") -> Laminate:
    """Build ``[half]s`` (half listed from bottom ply to mid-plane)."""
    half = list(half_angles)
    angles = np.array(half + half[::-1], dtype=float)
    t = np.full(angles.size, material.t_ply if t_ply is None else t_ply)
    return Laminate(angles, material, t, name=name)


def stacking_signature(half_angles: Sequence[float]) -> str:
    """Canonical key of a stacking sequence (used for leakage-free splits)."""
    return "/".join(f"{int(round(a))}" for a in half_angles)


def random_half_stack(
    rng: np.random.Generator,
    n_half: int,
    allowed_angles: Sequence[float] = DEFAULT_ANGLES,
    balanced: bool = False,
) -> List[float]:
    """Random half stack (bottom -> mid-plane) for a symmetric laminate.

    If ``balanced`` is True every off-axis +theta ply is paired with a -theta
    ply (adjacent, random order), so the full laminate is symmetric and
    balanced (A16 = A26 = 0).
    """
    allowed = list(allowed_angles)
    if not balanced:
        return [float(allowed[i]) for i in rng.integers(len(allowed), size=n_half)]

    abs_angles = sorted({abs(a) for a in allowed})
    off_axis = [a for a in abs_angles if a not in (0, 90) and -a in allowed and a in allowed]
    on_axis = [a for a in abs_angles if a in (0, 90) and a in allowed]
    out: List[float] = []
    while len(out) < n_half:
        remaining = n_half - len(out)
        if remaining >= 2 and off_axis and (not on_axis or rng.random() < 0.6):
            a = float(off_axis[rng.integers(len(off_axis))])
            pair = [a, -a] if rng.random() < 0.5 else [-a, a]
            out.extend(pair)
        elif on_axis:
            out.append(float(on_axis[rng.integers(len(on_axis))]))
        else:  # only off-axis allowed and one slot left -> restart
            out = []
    return out


def coupled_half_stack(
    rng: np.random.Generator,
    n_half: int,
    allowed_angles: Sequence[float] = DEFAULT_ANGLES,
) -> List[float]:
    """Half stack biased towards strong shear-extension coupling (A16, A26 ≠ 0).

    Uniform random stacks almost never contain many off-axis plies of the same
    sign, so these layups (which optimisers like to find) are rare in a purely
    random dataset. Here 1-2 off-axis orientations of one sign are drawn,
    optionally mixed with 0°/90° plies; a random fraction of the off-axis plies
    may be flipped to -θ so that the whole range between fully coupled and
    nearly balanced is covered. Plies are shuffled or kept in blocks.
    """
    allowed = [float(a) for a in allowed_angles]
    off = sorted({abs(a) for a in allowed if not np.isclose(a % 90.0, 0.0)})
    on = [a for a in allowed if np.isclose(a % 90.0, 0.0)]
    if not off:
        return random_half_stack(rng, n_half, allowed)
    sign = rng.choice([-1.0, 1.0])
    mags = rng.choice(off, size=min(len(off), int(rng.integers(1, 3))), replace=False)
    pool = [sign * m for m in mags if sign * m in allowed] or [m for m in mags]
    if on and rng.random() < 0.6:
        pool += list(rng.choice(on, size=min(len(on), int(rng.integers(1, 3))), replace=False))
    w = rng.dirichlet(np.ones(len(pool)))
    half = [float(pool[i]) for i in rng.choice(len(pool), size=n_half, p=w)]
    if not any(not np.isclose(a % 90.0, 0.0) for a in half):  # guarantee an off-axis ply
        half[int(rng.integers(n_half))] = float(pool[0])
    flip = rng.random() * 0.5 if rng.random() < 0.4 else 0.0
    half = [(-a if (not np.isclose(a % 90.0, 0.0) and rng.random() < flip and -a in allowed)
             else a) for a in half]
    if rng.random() < 0.5:
        rng.shuffle(half)
    else:
        half = sorted(half, key=lambda a: (abs(a), a))  # blocked plies
        if rng.random() < 0.5:
            half = half[::-1]
    return half


class LaminateGenerator:
    """Generates random, valid symmetric laminate configurations."""

    def __init__(self, allowed_angles: Sequence[float] = DEFAULT_ANGLES,
                 min_plies: int = 4, max_plies: int = 24,
                 balanced_fraction: float = 0.5):
        if min_plies < 2 or min_plies % 2 or max_plies % 2:
            raise ValueError("ply counts must be even (symmetric laminates) and >= 2")
        self.allowed_angles = tuple(float(a) for a in allowed_angles)
        self.min_plies = min_plies
        self.max_plies = max_plies
        self.balanced_fraction = balanced_fraction

    def sample_half(self, rng: np.random.Generator) -> List[float]:
        n_half = int(rng.integers(self.min_plies // 2, self.max_plies // 2 + 1))
        balanced = rng.random() < self.balanced_fraction
        return random_half_stack(rng, n_half, self.allowed_angles, balanced)

    def sample(self, rng: np.random.Generator, material: Lamina) -> Laminate:
        half = self.sample_half(rng)
        return symmetric(half, material, name=stacking_signature(half))
