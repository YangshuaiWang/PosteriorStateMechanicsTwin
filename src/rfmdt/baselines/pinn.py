"""Inverse-PINN baseline for the 1D heat equation (HANDOFF Phase 6 comparison).

An HONEST physics-informed neural network baseline that *simultaneously*
    - reconstructs the field u(x,t), and
    - infers the unknown diffusivity kappa (a TRAINABLE scalar),
from the SAME E1 sensor data our recursive-twin method consumes.

Physics (matches rfmdt.pdes.Heat1DProblem):
    d_t u = kappa d_xx u,   x in [0,1],   u(0,t)=u(1,t)=0,
    u(x,0) = sum_k b_k sin(k pi x).

Design choices that keep the baseline *fair and strong*:
  * Hard-encoded Dirichlet BC: the network output is multiplied by x(1-x), so
    u(0,t)=u(1,t)=0 *exactly* for any weights -> no BC loss term, no BC weight to tune.
  * kappa is a free positive parameter (kappa = softplus(raw)), learned jointly.
  * Three loss terms: PDE residual (collocation), IC fit (analytic IC at t=0),
    sensor-data fit (the real noisy E1 readings). Weights are exposed and tuned.
  * Adam to convergence, optional LBFGS polish.

UQ note: a single PINN gives a point estimate with no closed-form predictive
variance. We provide a lightweight *deep-ensemble* (a few seeds) whose spread is
used as an (approximate, not calibrated) predictive std for coverage/NLPD. This
is the standard cheap PINN-UQ proxy and we report it honestly as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# network
# --------------------------------------------------------------------------- #
class _MLP(nn.Module):
    """Tanh MLP (x,t) -> scalar, with hard Dirichlet BC factor x(1-x)."""

    def __init__(self, width: int = 64, depth: int = 3):
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)
        # Glorot init for tanh nets
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.net(torch.cat([x, t], dim=1))
        # hard Dirichlet boundary: u(0,t)=u(1,t)=0 for all weights
        return x * (1.0 - x) * h


@dataclass
class PINNConfig:
    width: int = 64
    depth: int = 3                 # hidden layers (=> ~3x64)
    n_collocation: int = 2500      # interior PDE residual points
    n_ic: int = 256                # IC sampling points (x at t=0)
    adam_iters: int = 15000
    adam_lr: float = 3e-3
    lbfgs_iters: int = 400         # LBFGS polish (0 disables)
    w_pde: float = 1.0
    w_ic: float = 50.0             # IC is exact & informative -> weight up
    w_data: float = 50.0           # sensor fit (few but real observations)
    kappa_init: float = 0.05       # initial guess for raw->softplus inversion
    print_every: int = 2000
    device: str = "cpu"


# --------------------------------------------------------------------------- #
# single PINN model
# --------------------------------------------------------------------------- #
class InversePINN:
    """One PINN: trainable field net + trainable scalar kappa."""

    def __init__(self, ic_coeffs: Dict[int, float], T: float, cfg: PINNConfig,
                 seed: int = 0):
        self.cfg = cfg
        self.T = float(T)
        self.ic_coeffs = {int(k): float(v) for k, v in ic_coeffs.items()}
        self.device = torch.device(cfg.device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.net = _MLP(width=cfg.width, depth=cfg.depth).to(self.device)
        # kappa = softplus(raw_kappa); invert softplus for the init value
        k0 = float(cfg.kappa_init)
        raw0 = np.log(np.expm1(max(k0, 1e-4)))
        self.raw_kappa = nn.Parameter(torch.tensor(float(raw0), device=self.device))

    # ---- analytic IC (matches Heat1DProblem at t=0) ----
    def _ic_field(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for k, b in self.ic_coeffs.items():
            out = out + b * torch.sin(k * np.pi * x)
        return out

    @property
    def kappa(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_kappa)

    def kappa_value(self) -> float:
        return float(self.kappa.detach().cpu())

    # ---- forward field ----
    def u(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(x, t)

    # ---- PDE residual r = u_t - kappa u_xx ----
    def _residual(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_(True)
        t = t.requires_grad_(True)
        u = self.net(x, t)
        u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
        u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
        return u_t - self.kappa * u_xx

    def fit(self, sx: np.ndarray, st: np.ndarray, sy: np.ndarray,
            verbose: bool = True) -> Dict[str, float]:
        cfg = self.cfg
        dev = self.device

        # collocation points (interior, t in [0,T])
        def sample_colloc(n):
            xc = torch.rand(n, 1, device=dev)
            tc = torch.rand(n, 1, device=dev) * self.T
            return xc, tc

        # IC points
        x_ic = torch.linspace(0, 1, cfg.n_ic, device=dev).view(-1, 1)
        t_ic = torch.zeros_like(x_ic)
        u_ic_true = self._ic_field(x_ic)

        # data points (the SAME E1 sensor readings)
        x_d = torch.tensor(sx, dtype=torch.float32, device=dev).view(-1, 1)
        t_d = torch.tensor(st, dtype=torch.float32, device=dev).view(-1, 1)
        y_d = torch.tensor(sy, dtype=torch.float32, device=dev).view(-1, 1)

        params = list(self.net.parameters()) + [self.raw_kappa]
        opt = torch.optim.Adam(params, lr=cfg.adam_lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(cfg.adam_iters // 3, 1),
                                                gamma=0.5)
        mse = nn.MSELoss()

        xc, tc = sample_colloc(cfg.n_collocation)
        for it in range(cfg.adam_iters):
            opt.zero_grad()
            # resample collocation every so often for coverage
            if it % 200 == 0 and it > 0:
                xc, tc = sample_colloc(cfg.n_collocation)
            r = self._residual(xc, tc)
            loss_pde = mse(r, torch.zeros_like(r))
            loss_ic = mse(self.net(x_ic, t_ic), u_ic_true)
            loss_data = mse(self.net(x_d, t_d), y_d)
            loss = cfg.w_pde * loss_pde + cfg.w_ic * loss_ic + cfg.w_data * loss_data
            loss.backward()
            opt.step()
            sched.step()
            if verbose and (it % cfg.print_every == 0 or it == cfg.adam_iters - 1):
                print(f"  [adam {it:5d}] loss={loss.item():.3e} "
                      f"pde={loss_pde.item():.3e} ic={loss_ic.item():.3e} "
                      f"data={loss_data.item():.3e} kappa={self.kappa_value():.5f}",
                      flush=True)

        # ---- LBFGS polish (with safety snapshot/revert) ----
        if cfg.lbfgs_iters > 0:
            # large fixed collocation set so the quasi-Newton step sees a stable loss
            xc2, tc2 = sample_colloc(max(cfg.n_collocation, 4000))

            def total_loss():
                # NB: residual needs autograd graph (u_t, u_xx), so this must run
                # with grad ENABLED even when we only want the scalar value.
                r = self._residual(xc2, tc2)
                loss_pde = mse(r, torch.zeros_like(r))
                loss_ic = mse(self.net(x_ic, t_ic), u_ic_true)
                loss_data = mse(self.net(x_d, t_d), y_d)
                return cfg.w_pde * loss_pde + cfg.w_ic * loss_ic + cfg.w_data * loss_data

            def loss_value() -> float:
                with torch.enable_grad():
                    return float(total_loss().detach())

            # snapshot in case LBFGS destabilises (it can collapse kappa on flat regions)
            snap = {k: v.detach().clone() for k, v in
                    {**dict(self.net.named_parameters()),
                     "raw_kappa": self.raw_kappa}.items()}
            loss_before = loss_value()

            opt2 = torch.optim.LBFGS(params, max_iter=cfg.lbfgs_iters,
                                     history_size=50, line_search_fn="strong_wolfe",
                                     tolerance_grad=1e-9, tolerance_change=1e-12)

            def closure():
                opt2.zero_grad()
                loss = total_loss()
                loss.backward()
                return loss

            opt2.step(closure)
            loss_after = loss_value()
            # revert if LBFGS made it worse or pushed kappa to a degenerate value
            k_after = self.kappa_value()
            if (not np.isfinite(loss_after) or loss_after > loss_before * 1.001
                    or k_after < 1e-3):
                with torch.no_grad():
                    for name, p in self.net.named_parameters():
                        p.copy_(snap[name])
                    self.raw_kappa.copy_(snap["raw_kappa"])
                if verbose:
                    print(f"  [lbfgs reverted] before={loss_before:.3e} "
                          f"after={loss_after:.3e} k_after={k_after:.5f} "
                          f"-> kept Adam result kappa={self.kappa_value():.5f}",
                          flush=True)
            elif verbose:
                print(f"  [lbfgs done] loss {loss_before:.3e}->{loss_after:.3e} "
                      f"kappa={self.kappa_value():.5f}", flush=True)

        return dict(kappa_hat=self.kappa_value())

    @torch.no_grad()
    def predict(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        dev = self.device
        xt = torch.tensor(np.asarray(x, np.float32).reshape(-1, 1), device=dev)
        tt = torch.tensor(np.asarray(t, np.float32).reshape(-1, 1), device=dev)
        return self.net(xt, tt).cpu().numpy().ravel()


# --------------------------------------------------------------------------- #
# deep ensemble (cheap UQ proxy)
# --------------------------------------------------------------------------- #
@dataclass
class PINNEnsemble:
    """A few independently-seeded PINNs; spread used as an approximate predictive std."""
    ic_coeffs: Dict[int, float]
    T: float
    cfg: PINNConfig
    n_members: int = 4
    base_seed: int = 0
    members: List[InversePINN] = field(default_factory=list)

    def fit(self, sx, st, sy, verbose: bool = True):
        self.members = []
        for m in range(self.n_members):
            if verbose:
                print(f"[ensemble member {m+1}/{self.n_members}]", flush=True)
            pinn = InversePINN(self.ic_coeffs, self.T, self.cfg,
                               seed=self.base_seed + 1000 * (m + 1))
            pinn.fit(sx, st, sy, verbose=verbose)
            self.members.append(pinn)
        return self

    def kappa_hats(self) -> List[float]:
        return [m.kappa_value() for m in self.members]

    def predict(self, x: np.ndarray, t: np.ndarray,
                noise: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) over ensemble members.

        `noise` (observation std) is added in quadrature to the epistemic spread so
        the predictive band is not pathologically narrow where members agree.
        """
        preds = np.stack([m.predict(x, t) for m in self.members], axis=0)
        mean = preds.mean(axis=0)
        # epistemic std across members; floor + observation noise for a usable band
        epi = preds.std(axis=0, ddof=1) if preds.shape[0] > 1 else np.zeros_like(mean)
        std = np.sqrt(epi ** 2 + float(noise) ** 2) + 1e-12
        return mean, std
