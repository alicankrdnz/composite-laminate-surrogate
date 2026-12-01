"""PyTorch surrogate architectures.

All models share the same multi-output interface::

    scalar_pred, ply_pred = model(ply_feats, scalar_feats)
    ply_feats   : (B, L, C_ply)   ply_pred   : (B, L, P)
    scalar_feats: (B, C_s)        scalar_pred: (B, T)

* ``MLPSurrogate``    - deep fully connected network on the flattened inputs.
* ``ResMLPSurrogate`` - pre-activation residual MLP (ResNet-style).
* ``CNNSurrogate``    - 1D CNN over the stacking sequence with masked global
  pooling. Mean pooling of per-ply embeddings mirrors the structure of CLT
  (A = Σ Q̄_k t_k, D = Σ Q̄_k z_k² t_k ...), and the pooled context is fed back
  to every ply so ply stresses can depend on the whole laminate.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import nn


def _mlp(sizes: Sequence[int], dropout: float = 0.0, act=nn.SiLU) -> nn.Sequential:
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class MLPSurrogate(nn.Module):
    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, hidden: Sequence[int] = (512, 512, 512, 256),
                 dropout: float = 0.05):
        super().__init__()
        self.L, self.P = n_plies, n_ply_out
        self.body = _mlp([n_plies * c_ply + c_scalar, *hidden], dropout)
        self.head_scalar = nn.Linear(hidden[-1], n_scalar_out)
        self.head_ply = nn.Linear(hidden[-1], n_plies * n_ply_out)

    def forward(self, ply, sc):
        h = self.body(torch.cat([ply.flatten(1), sc], dim=1))
        return self.head_scalar(h), self.head_ply(h).view(-1, self.L, self.P)


class _ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)


class ResMLPSurrogate(nn.Module):
    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, width: int = 384, n_blocks: int = 4, dropout: float = 0.05):
        super().__init__()
        self.L, self.P = n_plies, n_ply_out
        self.inp = nn.Linear(n_plies * c_ply + c_scalar, width)
        self.blocks = nn.Sequential(*[_ResBlock(width, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(width)
        self.head_scalar = nn.Linear(width, n_scalar_out)
        self.head_ply = nn.Linear(width, n_plies * n_ply_out)

    def forward(self, ply, sc):
        h = self.norm(self.blocks(self.inp(torch.cat([ply.flatten(1), sc], dim=1))))
        return self.head_scalar(h), self.head_ply(h).view(-1, self.L, self.P)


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


class CNNSurrogate(nn.Module):
    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, channels: int = 128, kernel: int = 3,
                 dilations: Sequence[int] = (1, 2, 4, 1), head_hidden: int = 256,
                 dropout: float = 0.05):
        super().__init__()
        self.sc_embed = _mlp([c_scalar, channels, channels])
        self.inp = nn.Conv1d(c_ply + channels, channels, 1)
        self.blocks = nn.ModuleList([_ConvBlock(channels, kernel, d) for d in dilations])
        self.head_scalar = nn.Sequential(
            _mlp([3 * channels, head_hidden, head_hidden], dropout),
            nn.Linear(head_hidden, n_scalar_out))
        self.head_ply = nn.Sequential(nn.Conv1d(3 * channels, channels, 1), nn.SiLU(),
                                      nn.Conv1d(channels, n_ply_out, 1))

    def forward(self, ply, sc):
        mask = ply[..., 4].unsqueeze(1)  # presence channel, (B,1,L)
        s = self.sc_embed(sc)  # (B,C)
        x = torch.cat([ply.transpose(1, 2), s.unsqueeze(-1).expand(-1, -1, ply.shape[1])], 1)
        h = self.inp(x) * mask
        for blk in self.blocks:
            h = blk(h, mask)
        mean, mx = _masked_pool(h, mask)
        y_s = self.head_scalar(torch.cat([mean, mx, s], 1))
        g = torch.cat([mean, s], 1).unsqueeze(-1).expand(-1, -1, ply.shape[1])
        y_p = self.head_ply(torch.cat([h, g], 1)).transpose(1, 2)
        return y_s, y_p


class PhysicsInformedSurrogate(nn.Module):
    """Hybrid surrogate: learned laminate compliance + exact lamina mechanics.

    The network learns only what CLT homogenisation would provide - the
    in-plane compliance ``a = A^-1`` - as a function of the layup and the
    lamina properties, *not* of the load (linear elasticity: compliance is
    load-independent, so the load features are withheld from this trunk).
    It is parameterised as ``a = L L^T / (h E2)`` with a lower-triangular
    Cholesky factor ``L`` (positive diagonal), which guarantees a symmetric,
    positive-definite compliance.

    Everything downstream is evaluated in closed form inside the network:

        ε⁰ = a N                                  (mid-plane strain)
        ε_ply = T(θ) ε⁰                           (κ = 0: symmetric, in-plane)
        σ_ply = Q ε_ply                           (lamina stiffness)
        R_ply = Tsai-Wu strength ratio, FI_ply    (closed form)
        SF = min R, FPF load = SF |N|, critical ply = argmin R,
        Ex = E2 / a*11, A = h E2 (a*)^-1, displacement from ε⁰ ...

    Bending stiffness D and the progressive LPF load (as ``ln(LPF/FPF) ≥ 0``)
    come from small data-driven heads. The model reproduces exact mechanics
    *given* the compliance, so its errors are compliance errors. It assumes
    symmetric laminates under in-plane loads (κ = 0), as in the dataset, and
    the Tsai-Wu criterion as the governing criterion.

    The lamina formulas are re-implemented here in PyTorch; the model does not
    call the numerical solver.
    """

    LOAD_FEATURES = ("Nx", "Ny", "Nxy", "sx_avg", "sy_avg", "sxy_avg", "log_N_mag")
    DATA_TARGETS = ("D11", "D22", "D66")
    LOGIT_TEMPERATURE = 0.05
    PANEL = 500.0  # mm, reference panel of analysis.corner_displacement
    STRESS_REF = 50.0

    def __init__(self, n_plies: int, c_ply: int, c_scalar: int, n_scalar_out: int,
                 n_ply_out: int, width: int = 384, n_blocks: int = 4, dropout: float = 0.0):
        super().__init__()
        from .preprocessing import SCALAR_FEATURES, SCALAR_TARGETS
        self.L = n_plies
        self.target_names = list(SCALAR_TARGETS)
        assert n_scalar_out == len(self.target_names)
        self.fi = {k: i for i, k in enumerate(SCALAR_FEATURES)}
        self.load_idx = [self.fi[k] for k in self.LOAD_FEATURES]
        self.mat_idx = [i for i in range(c_scalar) if i not in self.load_idx]
        self.kinds = [SCALAR_TARGETS[k] for k in self.target_names]
        for name, size in (("x_mean", c_scalar), ("x_std", c_scalar), ("y_mean", n_scalar_out),
                           ("y_std", n_scalar_out), ("p_mean", 4), ("p_std", 4)):
            self.register_buffer(name, torch.ones(size))

        self.inp = nn.Linear(n_plies * c_ply + len(self.mat_idx), width)
        self.blocks = nn.Sequential(*[_ResBlock(width, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(width)
        self.head_compliance = nn.Linear(width, 6)
        self.head_D = nn.Linear(width, len(self.DATA_TARGETS))
        self.head_lpf = _mlp([width + len(self.load_idx), 128, 128])
        self.head_lpf_out = nn.Linear(128, 1)
        nn.init.zeros_(self.head_compliance.weight)
        nn.init.zeros_(self.head_compliance.bias)

    # ------------------------------------------------------------- helpers
    def set_stats(self, pre) -> None:
        """Copy the training-set standardisation statistics into the buffers."""
        assert list(pre.target_names) == self.target_names
        for k in ("x_mean", "x_std", "y_mean", "y_std", "p_mean", "p_std"):
            getattr(self, k).copy_(torch.as_tensor(getattr(pre, k), dtype=torch.float32))

    def _feat(self, x, name):
        return x[:, self.fi[name]]

    def physics(self, ply, sc):
        """Return physical quantities (dict of tensors)."""
        x = sc * self.x_std + self.x_mean  # raw scalar features
        E1, E2, G12 = (torch.exp(self._feat(x, k)) for k in ("log_E1", "log_E2", "log_G12"))
        nu12 = self._feat(x, "nu12")
        Xt, Xc, Yt, Yc, S = (torch.exp(self._feat(x, k)) for k in
                             ("log_Xt", "log_Xc", "log_Yt", "log_Yc", "log_S"))
        h = torch.exp(self._feat(x, "log_thickness"))
        N = torch.stack([self._feat(x, "Nx"), self._feat(x, "Ny"), self._feat(x, "Nxy")], 1)
        mask = ply[..., 4]

        z = self.norm(self.blocks(self.inp(torch.cat([ply.flatten(1), sc[:, self.mat_idx]], 1))))
        c = self.head_compliance(z)
        Lc = torch.zeros(len(sc), 3, 3, dtype=sc.dtype)
        Lc[:, 0, 0], Lc[:, 1, 1], Lc[:, 2, 2] = torch.exp(c[:, 0]), torch.exp(c[:, 1]), torch.exp(c[:, 2])
        Lc[:, 1, 0], Lc[:, 2, 0], Lc[:, 2, 1] = c[:, 3], c[:, 4], c[:, 5]
        a_star = Lc @ Lc.transpose(1, 2)  # dimensionless compliance h E2 A^-1
        eps0 = (a_star @ N.unsqueeze(-1)).squeeze(-1) / (h * E2).unsqueeze(-1)

        # ply strains in material axes (double-angle form of the rotation)
        c2, s2 = ply[..., 0], ply[..., 1]
        ex, ey, gxy = (eps0[:, i:i + 1] for i in range(3))
        em, ed = 0.5 * (ex + ey), 0.5 * (ex - ey)
        e1 = em + ed * c2 + 0.5 * gxy * s2
        e2 = em - ed * c2 - 0.5 * gxy * s2
        g12 = -2 * ed * s2 + gxy * c2
        # lamina stresses
        d = 1 - nu12 * nu12 * E2 / E1
        Q11, Q22, Q12 = E1 / d, E2 / d, nu12 * E2 / d
        sig1 = Q11[:, None] * e1 + Q12[:, None] * e2
        sig2 = Q12[:, None] * e1 + Q22[:, None] * e2
        tau = G12[:, None] * g12
        # Tsai-Wu
        F1, F2 = 1 / Xt - 1 / Xc, 1 / Yt - 1 / Yc
        F11, F22, F66 = 1 / (Xt * Xc), 1 / (Yt * Yc), 1 / S ** 2
        F12 = -0.5 * torch.sqrt(F11 * F22)
        qa = (F11[:, None] * sig1 ** 2 + F22[:, None] * sig2 ** 2 + F66[:, None] * tau ** 2
              + 2 * F12[:, None] * sig1 * sig2).clamp(min=1e-20)
        qb = F1[:, None] * sig1 + F2[:, None] * sig2
        sq = torch.sqrt(qb * qb + 4 * qa)
        R = torch.where(qb >= 0, 2 / (qb + sq), (sq - qb) / (2 * qa))
        fi = qa + qb

        big = 1e30
        sf = torch.where(mask > 0, R, torch.full_like(R, big)).min(1).values
        fi_max = torch.where(mask > 0, fi, torch.full_like(fi, -big)).max(1).values
        N_mag = N.norm(dim=1)
        A = torch.linalg.inv(a_star) * (h * E2)[:, None, None]
        u = (ex + 0.5 * gxy).squeeze(1) * self.PANEL
        v = (ey + 0.5 * gxy).squeeze(1) * self.PANEL
        lpf_extra = nn.functional.softplus(self.head_lpf_out(
            self.head_lpf(torch.cat([z, sc[:, self.load_idx]], 1)))).squeeze(1)
        return {
            "fi_max": fi_max, "safety_factor": sf, "fpf_load": sf * N_mag,
            "lpf_load": sf * N_mag * torch.exp(lpf_extra),
            "Ex": E2 / a_star[:, 0, 0], "Ey": E2 / a_star[:, 1, 1], "Gxy": E2 / a_star[:, 2, 2],
            "A11": A[:, 0, 0], "A22": A[:, 1, 1], "A66": A[:, 2, 2],
            "max_abs_strain": eps0.abs().max(1).values,
            "max_displacement": torch.sqrt(u * u + v * v + 1e-30),
            "ply_stress": torch.stack([sig1, sig2, tau], -1), "ply_R": R,
            "D_std": self.head_D(z),
        }

    def forward(self, ply, sc):
        ph = self.physics(ply, sc)
        cols = []
        d_iter = iter(range(len(self.DATA_TARGETS)))
        for i, (name, kind) in enumerate(zip(self.target_names, self.kinds)):
            if name in self.DATA_TARGETS:
                cols.append(ph["D_std"][:, next(d_iter)])
                continue
            v = ph[name]
            t = torch.log(v.clamp(min=1e-12)) if kind == "log" else torch.asinh(v)
            cols.append((t - self.y_mean[i]) / self.y_std[i])
        y_s = torch.stack(cols, 1)
        s = torch.asinh(ph["ply_stress"] / self.STRESS_REF)
        logR = torch.log(ph["ply_R"].clamp(min=1e-12))
        p = torch.cat([s, logR.unsqueeze(-1)], -1)
        p = (p - self.p_mean) / self.p_std
        logits = -logR / self.LOGIT_TEMPERATURE
        return y_s, torch.cat([p, logits.unsqueeze(-1)], -1)


ARCHITECTURES = {"mlp": MLPSurrogate, "resmlp": ResMLPSurrogate, "cnn": CNNSurrogate,
                 "physics": PhysicsInformedSurrogate}


def build_model(arch: str, dims: Dict[str, int], **kwargs) -> nn.Module:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture '{arch}'. Options: {list(ARCHITECTURES)}")
    return ARCHITECTURES[arch](**dims, **kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
