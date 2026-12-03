"""PyTorch surrogate architectures.

All models share the same multi-output interface::

    scalar_pred, ply_pred = model(ply_feats, scalar_feats)
    ply_feats   : (B, L, C_ply)   ply_pred   : (B, L, P)   P = 4 ply targets + 1 logit
    scalar_feats: (B, C_s)        scalar_pred: (B, T)      standardised target space

* ``MLPSurrogate``    - fully connected network on the flattened inputs.
* ``ResMLPSurrogate`` - pre-activation residual MLP (ResNet-style).
* ``CNNSurrogate``    - 1D CNN over the stacking sequence with masked pooling.
* ``PhysicsInformedSurrogate`` - learned compliance + closed-form lamina
  mechanics (approximate physics) + learned corrections.

Physical structure enforced *by construction* in every architecture
    stiffness (Ex, Ey, Gxy, A, D)   load-free trunk only -> load-independent
    FPF, LPF, 1/N_cr (buckling)     layup + load *direction* only -> invariant
                                    under proportional scaling N -> cN
    safety factor                   FPF / |N|              (exact identity)
    max strain, max displacement    |N| x f(layup, direction) (exactly linear)
    LPF                             FPF x exp(softplus(.)) >= FPF
    fi_max                          SF^(-k), k = exp(g) > 0  -> fi_max > 1 exactly
                                    when SF < 1 (no "failed but safe" output)
    ply stresses                    depend on the load magnitude (residual
                                    stresses make them affine in |N|)
The buckling output is the inverse buckling load 1/N_cr >= 0, which is exactly
0 for loads that cannot buckle the plate (no artificial cap value).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

STIFFNESS_TARGETS = ("Ex", "Ey", "Gxy", "A11", "A22", "A66", "D11", "D22", "D66")
DIRECTION_TARGETS = ("fpf_load", "lpf_load", "buckling_inv", "max_abs_strain",
                     "max_displacement", "delam_inv")
LOAD_FEATURES = ("Nx", "Ny", "Nxy", "sx_avg", "sy_avg", "sxy_avg", "log_N_mag")
THERMAL_FEATURES = ("eps1_free_e6", "eps2_free_e6", "T_service", "moisture")
N_DIR_OUT = 6  # fpf, lpf logit, inv. buckling load, unit strain, unit displacement, inv. delam. load
FI_EXP_RANGE = 3.0  # k = exp(3 tanh(g / 3)) in [0.05, 20]; data: 0.07 ... 10.7


def fi_exponent(g: torch.Tensor) -> torch.Tensor:
    """k = exp(3 tanh(g / 3)) in [0.05, 20]."""
    return torch.exp(FI_EXP_RANGE * torch.tanh(g / FI_EXP_RANGE))


def fi_from_sf(log_sf: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """log fi_max = -k log SF with k = exp(g) > 0 learned: fi_max and SF always
    agree on failure (fi > 1 <=> SF < 1, fi = 1 <=> SF = 1). Ensembles average
    k and log SF and apply the same relation (training.Surrogate.predict)."""
    return -fi_exponent(g) * log_sf


def project_self_equilibrated(res: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor,
                              w: torch.Tensor) -> torch.Tensor:
    """Remove the net in-plane force of per-ply residual stresses.

    res (B, L, 3) material-axis stresses, c2/s2 = cos 2θ / sin 2θ, w (B, L) ply
    thickness weights (0 on empty slots). Stresses are rotated to laminate axes,
    the thickness-weighted mean is subtracted (sum_k sigma_k t_k = 0, i.e. N_res = 0)
    and rotated back. For mid-plane symmetric fields M_res = 0 holds as well, and
    a field that is already self-equilibrated is left unchanged."""
    r1, r2, rt = res[..., 0], res[..., 1], res[..., 2]
    hm, hd = 0.5 * (r1 + r2), 0.5 * (r1 - r2)
    sx, sy, txy = hm + hd * c2 - rt * s2, hm - hd * c2 + rt * s2, hd * s2 + rt * c2
    W = w.sum(1, keepdim=True).clamp(min=1e-12)
    sx = sx - (sx * w).sum(1, keepdim=True) / W
    sy = sy - (sy * w).sum(1, keepdim=True) / W
    txy = txy - (txy * w).sum(1, keepdim=True) / W
    gm, gd = 0.5 * (sx + sy), 0.5 * (sx - sy)
    out = torch.stack([gm + gd * c2 + txy * s2, gm - gd * c2 - txy * s2,
                       -gd * s2 + txy * c2], -1)
    return out * (w > 0).unsqueeze(-1).to(out.dtype)


def _mlp(sizes: Sequence[int], dropout: float = 0.0, act=nn.SiLU) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class _ConsistentOutputs(nn.Module):
    """Index bookkeeping, statistics buffers and the physically consistent
    assembly of the scalar output vector (shared by all data-driven models)."""

    def __init__(self, c_scalar: int, n_scalar_out: int):
        super().__init__()
        from .preprocessing import SCALAR_FEATURES, SCALAR_TARGETS
        self.target_names = list(SCALAR_TARGETS)
        self.kinds = [SCALAR_TARGETS[k] for k in self.target_names]
        assert n_scalar_out == len(self.target_names) and c_scalar == len(SCALAR_FEATURES)
        self.fi = {k: i for i, k in enumerate(SCALAR_FEATURES)}
        self.load_idx = [self.fi[k] for k in LOAD_FEATURES]
        self.mat_idx = [i for i in range(c_scalar) if i not in self.load_idx]
        self.t = {k: i for i, k in enumerate(self.target_names)}
        self.stiff_out = [self.t[k] for k in STIFFNESS_TARGETS]
        self.register_buffer("x_mean", torch.zeros(c_scalar))
        self.register_buffer("x_std", torch.ones(c_scalar))
        self.register_buffer("y_mean", torch.zeros(n_scalar_out))
        self.register_buffer("y_std", torch.ones(n_scalar_out))
        self.register_buffer("p_mean", torch.zeros(4))
        self.register_buffer("p_std", torch.ones(4))

    def set_stats(self, pre) -> None:
        assert list(pre.target_names) == self.target_names
        for k in ("x_mean", "x_std", "y_mean", "y_std", "p_mean", "p_std"):
            getattr(self, k).copy_(torch.as_tensor(getattr(pre, k), dtype=torch.float32))

    # ------------------------------------------------------------- helpers
    def raw(self, sc: torch.Tensor, name: str) -> torch.Tensor:
        i = self.fi[name]
        return sc[:, i] * self.x_std[i] + self.x_mean[i]

    def load_vector(self, sc):
        N = torch.stack([self.raw(sc, "Nx"), self.raw(sc, "Ny"), self.raw(sc, "Nxy")], 1)
        n = N.norm(dim=1, keepdim=True).clamp(min=1e-9)
        return N, n.squeeze(1), N / n

    def _std(self, name: str, log_value: torch.Tensor) -> torch.Tensor:
        i = self.t[name]
        return (log_value - self.y_mean[i]) / self.y_std[i]

    def _unstd(self, name: str, col: torch.Tensor) -> torch.Tensor:
        i = self.t[name]
        return col * self.y_std[i] + self.y_mean[i]

    def assemble(self, stiff: torch.Tensor, dirout: torch.Tensor, fi_g: torch.Tensor,
                 sc: torch.Tensor) -> torch.Tensor:
        """stiff (B, 9), dirout (B, 6) from layup + load direction only,
        fi_g (B,) log-exponent of fi_max = SF^-k; returns (B, T)."""
        cols = [None] * len(self.target_names)
        for j, i in enumerate(self.stiff_out):
            cols[i] = stiff[:, j]
        log_N = torch.log(self.load_vector(sc)[1])
        logN_mean = self.x_mean[self.fi["log_N_mag"]]
        log_fpf = self._unstd("fpf_load", dirout[:, 0])
        log_lpf = log_fpf + nn.functional.softplus(dirout[:, 1])
        cols[self.t["fpf_load"]] = dirout[:, 0]
        cols[self.t["lpf_load"]] = self._std("lpf_load", log_lpf)
        cols[self.t["buckling_inv"]] = dirout[:, 2]
        cols[self.t["delam_inv"]] = dirout[:, 5]
        cols[self.t["safety_factor"]] = self._std("safety_factor", log_fpf - log_N)
        for j, name in ((3, "max_abs_strain"), (4, "max_displacement")):
            unit = self._unstd(name, dirout[:, j]) - logN_mean  # log(value / |N|)
            cols[self.t[name]] = self._std(name, unit + log_N)
        self.last_fi_k = fi_exponent(fi_g).detach()
        cols[self.t["fi_max"]] = self._std("fi_max", fi_from_sf(log_fpf - log_N, fi_g))
        return torch.stack(cols, 1)


class MLPSurrogate(_ConsistentOutputs):
    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, hidden: Sequence[int] = (512, 512, 512, 256),
                 dropout: float = 0.05):
        super().__init__(c_scalar, n_scalar_out)
        self.L, self.P = n_plies, n_ply_out
        w = hidden[-1]
        self.body = _mlp([n_plies * c_ply + len(self.mat_idx), *hidden], dropout)  # load-free
        self.head_stiff = nn.Linear(w, len(STIFFNESS_TARGETS))
        self.dir_body = _mlp([w + 3, w, w], dropout)
        self.head_dir = nn.Linear(w, N_DIR_OUT)
        self.load_body = _mlp([w + len(self.load_idx), w, w], dropout)
        self.head_fi = nn.Linear(w, 1)
        self.head_ply = nn.Linear(w, n_plies * n_ply_out)

    def forward(self, ply, sc):
        _, _, d = self.load_vector(sc)
        z = self.body(torch.cat([ply.flatten(1), sc[:, self.mat_idx]], dim=1))
        zd = self.dir_body(torch.cat([z, d], 1))
        zl = self.load_body(torch.cat([z, sc[:, self.load_idx]], dim=1))
        y = self.assemble(self.head_stiff(z), self.head_dir(zd), self.head_fi(zl)[:, 0], sc)
        return y, self.head_ply(zl).view(-1, self.L, self.P)


class _ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class _ResStack(nn.Module):
    def __init__(self, d_in: int, width: int, n_blocks: int, dropout: float):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.Sequential(*[_ResBlock(width, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(self.blocks(self.inp(x)))


class ResMLPSurrogate(_ConsistentOutputs):
    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, width: int = 384, n_blocks: int = 4, dropout: float = 0.05):
        super().__init__(c_scalar, n_scalar_out)
        self.L, self.P = n_plies, n_ply_out
        self.trunk = _ResStack(n_plies * c_ply + len(self.mat_idx), width, n_blocks, dropout)
        self.head_stiff = nn.Linear(width, len(STIFFNESS_TARGETS))
        self.dir_net = _ResStack(width + 3, width, 2, dropout)
        self.head_dir = nn.Linear(width, N_DIR_OUT)
        self.load_net = _ResStack(width + len(self.load_idx), width, 2, dropout)
        self.head_fi = nn.Linear(width, 1)
        self.head_ply = nn.Linear(width, n_plies * n_ply_out)

    def forward(self, ply, sc):
        _, _, d = self.load_vector(sc)
        z = self.trunk(torch.cat([ply.flatten(1), sc[:, self.mat_idx]], 1))
        zd = self.dir_net(torch.cat([z, d], 1))
        zl = self.load_net(torch.cat([z, sc[:, self.load_idx]], 1))
        y = self.assemble(self.head_stiff(z), self.head_dir(zd), self.head_fi(zl)[:, 0], sc)
        return y, self.head_ply(zl).view(-1, self.L, self.P)


def _masked_pool(h: torch.Tensor, mask: torch.Tensor):
    """h (B, C, L), mask (B, 1, L) -> mean and max over valid plies."""
    n = mask.sum(-1).clamp(min=1.0)
    mean = (h * mask).sum(-1) / n
    mx = h.masked_fill(mask == 0, -1e4).max(-1).values
    return mean, mx


class _ConvBlock(nn.Module):
    """Residual conv block with global-context injection."""

    def __init__(self, ch: int, kernel: int, dilation: int):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv1 = nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 1)
        self.ctx = nn.Linear(2 * ch, ch)
        self.norm = nn.GroupNorm(1, ch)
        self.act = nn.SiLU()

    def forward(self, h, mask):
        mean, mx = _masked_pool(h, mask)
        g = self.ctx(torch.cat([mean, mx], 1)).unsqueeze(-1)
        y = self.act(self.conv1(self.norm(h)) + g)
        return (h + self.conv2(y)) * mask


class CNNSurrogate(_ConsistentOutputs):
    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, channels: int = 128, kernel: int = 3,
                 dilations: Sequence[int] = (1, 2, 4, 1), head_hidden: int = 256,
                 dropout: float = 0.05):
        super().__init__(c_scalar, n_scalar_out)
        C = channels
        self.mat_embed = _mlp([len(self.mat_idx), C, C])
        self.load_embed = _mlp([len(self.load_idx), C, C])
        self.dir_embed = _mlp([3, C, C])
        self.inp = nn.Conv1d(c_ply + C, C, 1)
        self.blocks = nn.ModuleList([_ConvBlock(C, kernel, d) for d in dilations])  # load-free
        self.head_stiff = nn.Sequential(_mlp([3 * C, head_hidden, head_hidden], dropout),
                                        nn.Linear(head_hidden, len(STIFFNESS_TARGETS)))
        self.head_dir = nn.Sequential(_mlp([4 * C, head_hidden, head_hidden], dropout),
                                      nn.Linear(head_hidden, N_DIR_OUT))
        self.head_fi = nn.Sequential(_mlp([4 * C, head_hidden, head_hidden], dropout),
                                     nn.Linear(head_hidden, 1))
        self.head_ply = nn.Sequential(nn.Conv1d(4 * C, C, 1), nn.SiLU(), nn.Conv1d(C, C, 1),
                                      nn.SiLU(), nn.Conv1d(C, n_ply_out, 1))

    def forward(self, ply, sc):
        mask = ply[..., 4].unsqueeze(1)  # presence channel, (B,1,L)
        L = ply.shape[1]
        _, _, d = self.load_vector(sc)
        s = self.mat_embed(sc[:, self.mat_idx])
        ld = self.load_embed(sc[:, self.load_idx])
        de = self.dir_embed(d)
        x = torch.cat([ply.transpose(1, 2), s.unsqueeze(-1).expand(-1, -1, L)], 1)
        h = self.inp(x) * mask
        for blk in self.blocks:
            h = blk(h, mask)
        mean, mx = _masked_pool(h, mask)
        y = self.assemble(self.head_stiff(torch.cat([mean, mx, s], 1)),
                          self.head_dir(torch.cat([mean, mx, s, de], 1)),
                          self.head_fi(torch.cat([mean, mx, s, ld], 1))[:, 0], sc)
        g = torch.cat([mean, s, ld], 1).unsqueeze(-1).expand(-1, -1, L)
        y_p = self.head_ply(torch.cat([h, g], 1)).transpose(1, 2)
        return y, y_p


class PhysicsInformedSurrogate(_ConsistentOutputs):
    """Hybrid surrogate: approximate closed-form physics + learned corrections.

    Learned, load-free (linear elasticity):
        * in-plane compliance a* = h E2 A^-1 = L L^T (Cholesky, positive diagonal)
        * per-ply hygrothermal residual stress sigma_res,k = s_th * g(ply_k, laminate),
          s_th = E2 |e2_free - e1_free|; g uses |z| so it is mid-plane symmetric,
          and it is projected to be self-equilibrated (N_res = M_res = 0)
        * bending stiffness D11, D22, D66 (data head)
    Closed form (re-implemented here, the solver is never called):
        eps0 = a* N / (h E2)  (kappa = 0)  ->  ply strains (double-angle rotation)
        sigma_mech,k = Q eps_k ,  sigma_k = sigma_res,k + sigma_mech,k
        R_TW,k : Tsai-Wu strength ratio with residual stress (quadratic root)
        Ex = E2 / a*11, A = h E2 (a*)^-1, strain and displacement from eps0
    Learned corrections (the ground truth uses Hashin, residual stresses and
    hidden manufacturing variability, which this physics does not reproduce):
        log R_k = log R_TW,k + delta_k(ply_k, laminate, load direction)
        fi_max = SF^(-k), k > 0 from a data head  -> agrees with SF on failure
        LPF = FPF exp(softplus(h(layup, direction)))   -> >= FPF, scale invariant
        inverse buckling and free-edge delamination loads from a data head on
        (layup, direction)
    SF = min_k R_k, FPF = SF |N|, critical ply = argmin_k R_k.
    """

    LOGIT_TEMPERATURE = 0.05
    PANEL = 500.0  # mm, reference panel of analysis.corner_displacement
    STRESS_REF = 50.0

    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, width: int = 384, n_blocks: int = 4, dropout: float = 0.0,
                 ply_hidden: int = 128):
        super().__init__(c_scalar, n_scalar_out)
        self.L = n_plies
        self.th_idx = [self.fi[k] for k in THERMAL_FEATURES]
        self.trunk = _ResStack(n_plies * c_ply + len(self.mat_idx), width, n_blocks, dropout)
        self.head_compliance = nn.Linear(width, 6)
        self.head_D = nn.Linear(width, 3)
        self.ctx = nn.Linear(width, 64)
        self.res_net = nn.Sequential(_mlp([c_ply + 64 + len(THERMAL_FEATURES), ply_hidden,
                                           ply_hidden]), nn.Linear(ply_hidden, 3))
        self.corr_net = nn.Sequential(_mlp([c_ply + 64 + 3, ply_hidden, ply_hidden]),
                                      nn.Linear(ply_hidden, 1))
        self.dir_net = _mlp([width + 3, 256, 256])
        self.head_dir = nn.Linear(256, 3)  # lpf logit, inverse buckling / delamination load
        self.fi_net = _mlp([width + len(self.load_idx) + 1, 256, 256])
        self.head_fi = nn.Linear(256, 1)
        for lin in (self.head_compliance, self.res_net[-1], self.corr_net[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def physics(self, ply, sc):
        """Physical quantities (dict of tensors)."""
        E1, E2, G12 = (torch.exp(self.raw(sc, k)) for k in ("log_E1", "log_E2", "log_G12"))
        nu12 = self.raw(sc, "nu12")
        Xt, Xc, Yt, Yc, S = (torch.exp(self.raw(sc, k)) for k in
                             ("log_Xt", "log_Xc", "log_Yt", "log_Yc", "log_S"))
        h = torch.exp(self.raw(sc, "log_thickness"))
        e1f, e2f = self.raw(sc, "eps1_free_e6") * 1e-6, self.raw(sc, "eps2_free_e6") * 1e-6
        N, N_mag, d = self.load_vector(sc)
        mask = ply[..., 4]
        L = ply.shape[1]

        z = self.trunk(torch.cat([ply.flatten(1), sc[:, self.mat_idx]], 1))
        c = self.head_compliance(z)
        Lc = torch.zeros(len(sc), 3, 3, dtype=sc.dtype)
        Lc[:, 0, 0], Lc[:, 1, 1], Lc[:, 2, 2] = torch.exp(c[:, 0]), torch.exp(c[:, 1]), torch.exp(c[:, 2])
        Lc[:, 1, 0], Lc[:, 2, 0], Lc[:, 2, 1] = c[:, 3], c[:, 4], c[:, 5]
        a_star = Lc @ Lc.transpose(1, 2)
        eps0 = (a_star @ N.unsqueeze(-1)).squeeze(-1) / (h * E2).unsqueeze(-1)

        # mechanical ply strains / stresses (double-angle form of the rotation)
        c2, s2 = ply[..., 0], ply[..., 1]
        ex, ey, gxy = (eps0[:, i:i + 1] for i in range(3))
        em, ed = 0.5 * (ex + ey), 0.5 * (ex - ey)
        e1 = em + ed * c2 + 0.5 * gxy * s2
        e2 = em - ed * c2 - 0.5 * gxy * s2
        g12 = -2 * ed * s2 + gxy * c2
        den = 1 - nu12 * nu12 * E2 / E1
        Q11, Q22, Q12 = E1 / den, E2 / den, nu12 * E2 / den
        m1 = Q11[:, None] * e1 + Q12[:, None] * e2
        m2 = Q12[:, None] * e1 + Q22[:, None] * e2
        mt = G12[:, None] * g12

        # learned residual stress (symmetric about the mid-plane: |z|)
        pf = torch.cat([ply[..., :5], ply[..., 5:6].abs(), ply[..., 6:]], -1)
        ctx = self.ctx(z).unsqueeze(1).expand(-1, L, -1)
        th_n = sc[:, self.th_idx].unsqueeze(1).expand(-1, L, -1)
        s_th = (E2 * (e2f - e1f).abs()).clamp(min=1e-3)[:, None, None]
        res = s_th * self.res_net(torch.cat([pf, ctx, th_n], -1))
        res = project_self_equilibrated(res, c2, s2, mask * ply[..., 6])
        r1, r2, rt = res[..., 0], res[..., 1], res[..., 2]

        # Tsai-Wu with residual stress: a R^2 + b R + c = 0 (only N is scaled)
        F1, F2 = (1 / Xt - 1 / Xc)[:, None], (1 / Yt - 1 / Yc)[:, None]
        F11, F22, F66 = (1 / (Xt * Xc))[:, None], (1 / (Yt * Yc))[:, None], (1 / S ** 2)[:, None]
        F12 = -0.5 * torch.sqrt(F11 * F22)
        qa = (F11 * m1 ** 2 + F22 * m2 ** 2 + F66 * mt ** 2 + 2 * F12 * m1 * m2).clamp(min=1e-20)
        qb = (2 * (F11 * r1 * m1 + F22 * r2 * m2 + F66 * rt * mt + F12 * (r1 * m2 + r2 * m1))
              + F1 * m1 + F2 * m2)
        qc = (F11 * r1 ** 2 + F22 * r2 ** 2 + F66 * rt ** 2 + 2 * F12 * r1 * r2
              + F1 * r1 + F2 * r2 - 1).clamp(max=-1e-3)
        sq = torch.sqrt(qb * qb - 4 * qa * qc)
        R_tw = torch.where(qb >= 0, -2 * qc / (qb + sq), (sq - qb) / (2 * qa))
        delta = 1.5 * torch.tanh(self.corr_net(
            torch.cat([pf, ctx, d.unsqueeze(1).expand(-1, L, -1)], -1)).squeeze(-1))
        logR = torch.log(R_tw.clamp(min=1e-9)) + delta

        big = 1e4
        log_sf = torch.where(mask > 0, logR, torch.full_like(logR, big)).min(1).values
        A = torch.linalg.inv(a_star) * (h * E2)[:, None, None]
        P = self.PANEL
        d1 = torch.sqrt(((ex + 0.5 * gxy) * P) ** 2 + ((0.5 * gxy + ey) * P) ** 2 + 1e-30)
        d2 = torch.sqrt(((ex - 0.5 * gxy) * P) ** 2 + ((0.5 * gxy - ey) * P) ** 2 + 1e-30)
        return {
            "z": z, "d": d, "N_mag": N_mag, "log_sf": log_sf, "logR": logR, "delta": delta,
            "R_tw": R_tw, "ply_stress": torch.stack([r1 + m1, r2 + m2, rt + mt], -1),
            "ply_stress_residual": res,
            "Ex": E2 / a_star[:, 0, 0], "Ey": E2 / a_star[:, 1, 1], "Gxy": E2 / a_star[:, 2, 2],
            "A11": A[:, 0, 0], "A22": A[:, 1, 1], "A66": A[:, 2, 2],
            "max_abs_strain": eps0.abs().max(1).values,
            "max_displacement": torch.maximum(d1, d2).squeeze(1),
        }

    def forward(self, ply, sc):
        ph = self.physics(ply, sc)
        z, d, N_mag = ph["z"], ph["d"], ph["N_mag"]
        log_N = torch.log(N_mag)
        cols = [None] * len(self.target_names)
        for name in ("Ex", "Ey", "Gxy", "A11", "A22", "A66", "max_abs_strain",
                     "max_displacement"):
            cols[self.t[name]] = self._std(name, torch.log(ph[name].clamp(min=1e-12)))
        Dout = self.head_D(z)
        for j, name in enumerate(("D11", "D22", "D66")):
            cols[self.t[name]] = Dout[:, j]
        log_fpf = ph["log_sf"] + log_N
        dir_out = self.head_dir(self.dir_net(torch.cat([z, d], 1)))
        cols[self.t["safety_factor"]] = self._std("safety_factor", ph["log_sf"])
        cols[self.t["fpf_load"]] = self._std("fpf_load", log_fpf)
        cols[self.t["lpf_load"]] = self._std(
            "lpf_load", log_fpf + nn.functional.softplus(dir_out[:, 0]))
        cols[self.t["buckling_inv"]] = dir_out[:, 1]
        cols[self.t["delam_inv"]] = dir_out[:, 2]
        g = self.head_fi(self.fi_net(
            torch.cat([z, sc[:, self.load_idx], -ph["log_sf"].unsqueeze(1)], 1)))[:, 0]
        self.last_fi_k = fi_exponent(g).detach()
        cols[self.t["fi_max"]] = self._std("fi_max", fi_from_sf(ph["log_sf"], g))
        y_s = torch.stack(cols, 1)
        s = torch.asinh(ph["ply_stress"] / self.STRESS_REF)
        p = torch.cat([s, ph["logR"].unsqueeze(-1)], -1)
        p = (p - self.p_mean) / self.p_std
        logits = -ph["logR"] / self.LOGIT_TEMPERATURE
        return y_s, torch.cat([p, logits.unsqueeze(-1)], -1)


ARCHITECTURES = {"mlp": MLPSurrogate, "resmlp": ResMLPSurrogate, "cnn": CNNSurrogate,
                 "physics": PhysicsInformedSurrogate}


def build_model(arch: str, dims, **kwargs) -> nn.Module:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{arch}'. Options: {list(ARCHITECTURES)}")
    return ARCHITECTURES[arch](**dims, **kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
