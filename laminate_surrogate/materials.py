"""Material properties database for unidirectional (UD) composite laminae.

Units used throughout the package
---------------------------------
* Moduli and strengths : MPa
* Thickness / lengths  : mm
* Density              : kg/m^3
* Line loads N         : N/mm
* Moments M            : N*mm/mm

The nominal lamina properties below are representative textbook values
(Tsai & Hahn; Daniel & Ishai, *Engineering Mechanics of Composite Materials*;
Kaw, *Mechanics of Composite Materials*; manufacturer data sheets). They are
suitable for research and design-space exploration, **not** for certification.

Fibre-volume-fraction (Vf) variation
------------------------------------
Lamina properties at a fibre volume fraction other than the nominal one are
obtained with a *ratio* approach: each property is multiplied by the ratio of a
micromechanics prediction at the new Vf to the prediction at the nominal Vf.

* E1, nu12 : rule of mixtures
* E2, G12  : Halpin-Tsai (xi = 2 for E2, xi = 1 for G12)
* Xt, Xc   : scaled with the E1 ratio (fibre-dominated)
* Yt, Yc, S: kept at nominal (matrix-dominated, only weakly Vf dependent)
* density  : scaled with the rule-of-mixtures density ratio (no jump at the
             nominal Vf)
* alpha1, alpha2, dT_cure : nominal values (thermal residual stresses)

Anchoring the micromechanics to measured nominal values keeps every generated
material physically consistent while still producing continuous variation.

Nominal design values vs. hidden manufactured specimen
------------------------------------------------------
The engineer (and the surrogate) sees only *nominal* design values: the
lamina at the target Vf, nominal ply angles and nominal ply thickness.
:func:`sample_specimen` draws the specimen that is actually analysed, with
hidden manufacturing tolerances (ply misalignment, ply-thickness and Vf
variation, Weibull strength scatter). These are never model inputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import gamma
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

PUCK_FRACTURE_ANGLE_DEG = 53.0  # matrix compression fracture plane (Puck / LaRC03)


@dataclass(frozen=True)
class Lamina:
    """Orthotropic UD lamina (plane-stress) with strengths and thermal data."""

    name: str
    E1: float  # longitudinal modulus [MPa]
    E2: float  # transverse modulus [MPa]
    G12: float  # in-plane shear modulus [MPa]
    nu12: float  # major Poisson's ratio [-]
    Xt: float  # longitudinal tensile strength [MPa]
    Xc: float  # longitudinal compressive strength (positive) [MPa]
    Yt: float  # transverse tensile strength [MPa]
    Yc: float  # transverse compressive strength (positive) [MPa]
    S: float  # in-plane shear strength [MPa]
    rho: float  # density [kg/m^3]
    t_ply: float  # nominal cured ply thickness [mm]
    Vf: float  # fibre volume fraction [-]
    alpha1: float = 0.0  # longitudinal thermal expansion [1/K]
    alpha2: float = 0.0  # transverse thermal expansion [1/K]
    dT_cure: float = 0.0  # stress-free temperature -> service temperature [K] (< 0)

    # ------------------------------------------------------------------ derived
    @property
    def nu21(self) -> float:
        return self.nu12 * self.E2 / self.E1

    @property
    def S_T(self) -> float:
        """Transverse shear strength for Hashin matrix compression,
        S_T = Yc / (2 tan 53°) (Puck / LaRC03 fracture-plane estimate)."""
        return self.Yc / (2.0 * np.tan(np.deg2rad(PUCK_FRACTURE_ANGLE_DEG)))

    @property
    def strain_allowables(self) -> Dict[str, float]:
        """Linear-elastic strain allowables used by the maximum-strain criterion."""
        return {
            "e1t": self.Xt / self.E1,
            "e1c": self.Xc / self.E1,
            "e2t": self.Yt / self.E2,
            "e2c": self.Yc / self.E2,
            "g12": self.S / self.G12,
        }

    def validate(self) -> None:
        """Raise ``ValueError`` if the lamina is not physically admissible."""
        positive = ["E1", "E2", "G12", "Xt", "Xc", "Yt", "Yc", "S", "rho", "t_ply"]
        for key in positive:
            if getattr(self, key) <= 0:
                raise ValueError(f"{self.name}: {key} must be > 0")
        if not 0.0 < self.Vf < 1.0:
            raise ValueError(f"{self.name}: Vf must be in (0, 1)")
        # Thermodynamic admissibility of the orthotropic compliance matrix
        if not abs(self.nu12) < np.sqrt(self.E1 / self.E2):
            raise ValueError(f"{self.name}: |nu12| < sqrt(E1/E2) violated")
        if 1.0 - self.nu12 * self.nu21 <= 0:
            raise ValueError(f"{self.name}: 1 - nu12*nu21 must be > 0")

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Constituents:
    """Fibre / matrix properties used only for Vf scaling ratios."""

    Ef1: float
    Ef2: float
    Gf12: float
    nuf12: float
    rho_f: float
    Em: float = 3500.0
    num: float = 0.35
    rho_m: float = 1200.0
    Vf_min: float = 0.45
    Vf_max: float = 0.70

    @property
    def Gm(self) -> float:
        return self.Em / (2.0 * (1.0 + self.num))


def _halpin_tsai(Pf: float, Pm: float, Vf: float, xi: float) -> float:
    eta = (Pf / Pm - 1.0) / (Pf / Pm + xi)
    return Pm * (1.0 + xi * eta * Vf) / (1.0 - eta * Vf)


def micromechanics(c: Constituents, Vf: float) -> Dict[str, float]:
    """Micromechanics estimates (used as ratios, not absolute values)."""
    return {
        "E1": c.Ef1 * Vf + c.Em * (1.0 - Vf),
        "E2": _halpin_tsai(c.Ef2, c.Em, Vf, xi=2.0),
        "G12": _halpin_tsai(c.Gf12, c.Gm, Vf, xi=1.0),
        "nu12": c.nuf12 * Vf + c.num * (1.0 - Vf),
        "rho": c.rho_f * Vf + c.rho_m * (1.0 - Vf),
    }


# ---------------------------------------------------------------------------
# Database (alpha in 1/K; dT_cure = service - stress-free temperature)
# ---------------------------------------------------------------------------
MATERIALS: Dict[str, Lamina] = {
    "T300/5208": Lamina("T300/5208", 181000, 10300, 7170, 0.28,
                        1500, 1500, 40, 246, 68, 1600, 0.125, 0.70,
                        0.02e-6, 22.5e-6, -120.0),
    "AS4/3501-6": Lamina("AS4/3501-6", 142000, 10300, 7200, 0.27,
                         2280, 1440, 57, 228, 71, 1580, 0.130, 0.63,
                         -0.9e-6, 27.0e-6, -120.0),
    "IM7/8552": Lamina("IM7/8552", 171400, 9080, 5290, 0.32,
                       2326, 1200, 62.3, 200, 92.3, 1570, 0.131, 0.59,
                       -0.1e-6, 31.0e-6, -120.0),
    "E-glass/epoxy": Lamina("E-glass/epoxy", 38600, 8270, 4140, 0.26,
                            1062, 610, 31, 118, 72, 1800, 0.150, 0.45,
                            8.6e-6, 22.1e-6, -80.0),
    "Kevlar49/epoxy": Lamina("Kevlar49/epoxy", 80000, 5500, 2200, 0.34,
                             1400, 335, 30, 158, 49, 1380, 0.130, 0.60,
                             -4.0e-6, 57.6e-6, -70.0),  # effective dT (viscoelastic relaxation)
}

CONSTITUENTS: Dict[str, Constituents] = {
    "T300/5208": Constituents(230000, 15000, 15000, 0.20, 1760, Vf_min=0.55, Vf_max=0.72),
    "AS4/3501-6": Constituents(231000, 15000, 15000, 0.20, 1790, Vf_min=0.52, Vf_max=0.70),
    "IM7/8552": Constituents(276000, 15000, 15000, 0.20, 1780, Vf_min=0.50, Vf_max=0.68),
    "E-glass/epoxy": Constituents(72400, 72400, 30000, 0.22, 2550, Vf_min=0.35, Vf_max=0.60),
    "Kevlar49/epoxy": Constituents(131000, 7000, 2900, 0.35, 1440, Vf_min=0.50, Vf_max=0.68),
}

MATERIAL_NAMES = list(MATERIALS.keys())


def get_material(name: str) -> Lamina:
    try:
        return MATERIALS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown material '{name}'. Available: {MATERIAL_NAMES}") from exc


def material_at_vf(name: str, Vf: float, t_ply: Optional[float] = None) -> Lamina:
    """Return the lamina ``name`` re-evaluated at fibre volume fraction ``Vf``.

    Every property, including the density, is scaled by its micromechanics
    ratio, so ``material_at_vf(name, nominal Vf)`` returns the database values
    exactly. Thermal expansion coefficients are kept at their nominal values.
    """
    base = get_material(name)
    c = CONSTITUENTS[name]
    m0 = micromechanics(c, base.Vf)
    m1 = micromechanics(c, Vf)
    r = {k: m1[k] / m0[k] for k in m0}
    lam = replace(
        base,
        E1=base.E1 * r["E1"],
        E2=base.E2 * r["E2"],
        G12=base.G12 * r["G12"],
        nu12=base.nu12 * r["nu12"],
        Xt=base.Xt * r["E1"],
        Xc=base.Xc * r["E1"],
        rho=base.rho * r["rho"],
        Vf=Vf,
        t_ply=base.t_ply if t_ply is None else t_ply,
    )
    lam.validate()
    return lam


def sample_material(
    rng: np.random.Generator,
    name: Optional[str] = None,
    scatter: float = 0.0,
    t_range: tuple = (0.10, 0.30),
) -> Lamina:
    """Draw a *nominal design* material: random target Vf and ply thickness.

    With the default ``scatter = 0`` the result contains no manufacturing
    scatter; hidden scatter belongs to :func:`sample_specimen`. ``scatter > 0``
    reproduces the legacy behaviour (uniform +-scatter on moduli and strengths;
    Xt and Xc share one factor so the nominal Xc/Xt ratio is kept).
    """
    if name is None:
        name = MATERIAL_NAMES[rng.integers(len(MATERIAL_NAMES))]
    c = CONSTITUENTS[name]
    Vf = float(rng.uniform(c.Vf_min, c.Vf_max))
    t_ply = float(rng.uniform(*t_range))
    lam = material_at_vf(name, Vf, t_ply)
    # the 8 draws are always made so the random stream (and thus every layup and
    # load sampled afterwards) does not depend on the scatter setting
    fE1, fE2, fG12, fXt, _unused, fYt, fYc, fS = (
        float(1.0 + rng.uniform(-scatter, scatter)) if scatter > 0
        else (rng.uniform(), 1.0)[1] for _ in range(8))
    if scatter > 0:
        lam = replace(lam, E1=lam.E1 * fE1, E2=lam.E2 * fE2, G12=lam.G12 * fG12,
                      Xt=lam.Xt * fXt, Xc=lam.Xc * fXt, Yt=lam.Yt * fYt, Yc=lam.Yc * fYc,
                      S=lam.S * fS)
        lam.validate()
    return lam


# ---------------------------------------------------------------------------
# Hidden manufacturing variability
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Tolerances:
    """Manufacturing variability of a laminate specimen (1-sigma values).

    Defaults follow typical prepreg / autoclave data: ply misalignment
    sigma = 1.2°, ply thickness and fibre volume fraction CoV 2.5 %, Weibull
    strength scatter with CoV 4 % (fibre-dominated Xt, Xc) and 7 %
    (matrix-dominated Yt, Yc, S).
    """

    angle_sd_deg: float = 1.2
    thickness_cv: float = 0.025
    vf_cv: float = 0.025
    fibre_strength_cv: float = 0.04
    matrix_strength_cv: float = 0.07

    @classmethod
    def none(cls) -> "Tolerances":
        return cls(0.0, 0.0, 0.0, 0.0, 0.0)


@lru_cache(maxsize=None)
def weibull_shape(cv: float) -> float:
    """Weibull modulus m whose coefficient of variation equals ``cv``."""
    from scipy.optimize import brentq

    def f(m):
        g1, g2 = gamma(1 + 1 / m), gamma(1 + 2 / m)
        return np.sqrt(g2 / g1 ** 2 - 1) - cv

    return float(brentq(f, 1.05, 2000.0))


def weibull_factor(rng: np.random.Generator, cv: float) -> float:
    """Unit-mean Weibull multiplier with coefficient of variation ``cv``."""
    if cv <= 0:
        return 1.0
    m = weibull_shape(round(cv, 6))
    return float(rng.weibull(m) / gamma(1 + 1 / m))


def sample_specimen(rng: np.random.Generator, nominal: Lamina, angles: Sequence[float],
                    thicknesses: Sequence[float], tol: Tolerances
                    ) -> Tuple[Lamina, np.ndarray, np.ndarray]:
    """Draw the manufactured specimen for a nominal design.

    Returns (actual lamina, actual ply angles [deg], actual ply thicknesses [mm]).
    Ply angles and thicknesses vary ply by ply, so the specimen is in general
    slightly unsymmetric (B != 0) and unbalanced. Vf varies per specimen and
    moves the moduli and the fibre strengths via micromechanics; strengths
    then receive Weibull scatter (Xt and Xc share the fibre factor so that the
    nominal Xc/Xt ratio is kept).
    """
    angles = np.asarray(angles, float)
    thicknesses = np.asarray(thicknesses, float)
    n = angles.size
    ang = angles + rng.normal(0.0, tol.angle_sd_deg, n) if tol.angle_sd_deg > 0 else angles.copy()
    t = thicknesses * (1.0 + rng.normal(0.0, tol.thickness_cv, n)) if tol.thickness_cv > 0 \
        else thicknesses.copy()
    t = np.maximum(t, 0.5 * thicknesses)
    c = CONSTITUENTS[nominal.name]
    if tol.vf_cv > 0:
        vf = float(np.clip(nominal.Vf * (1.0 + rng.normal(0.0, tol.vf_cv)),
                           c.Vf_min - 0.05, c.Vf_max + 0.05))
        lam = material_at_vf(nominal.name, vf, nominal.t_ply)
        # carry over the nominal-to-database offsets of the nominal design
        ref = material_at_vf(nominal.name, nominal.Vf, nominal.t_ply)
        lam = replace(lam, **{k: getattr(lam, k) * getattr(nominal, k) / getattr(ref, k)
                              for k in ("E1", "E2", "G12", "nu12", "Xt", "Xc", "Yt", "Yc",
                                        "S", "rho")})
    else:
        lam = nominal
    ff = weibull_factor(rng, tol.fibre_strength_cv)
    lam = replace(lam, Xt=lam.Xt * ff, Xc=lam.Xc * ff,
                  Yt=lam.Yt * weibull_factor(rng, tol.matrix_strength_cv),
                  Yc=lam.Yc * weibull_factor(rng, tol.matrix_strength_cv),
                  S=lam.S * weibull_factor(rng, tol.matrix_strength_cv))
    lam.validate()
    return lam, ang, t
