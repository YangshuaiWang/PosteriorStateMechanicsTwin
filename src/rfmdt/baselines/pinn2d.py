"""Inverse-PINN baseline for the 2D heat equation with sources (E2 comparison, red-team R3).

An HONEST physics-informed neural network baseline that *simultaneously*
    - reconstructs the field u(x,y,t), and
    - infers the unknown diffusivity kappa AND the source intensities q_m (all TRAINABLE),
from the SAME E2 sparse sensor data our recursive-twin method consumes (run_e2.py).

Physics (matches rfmdt.pdes.heat2d.Heat2DProblem):
    d_t u = kappa (u_xx + u_yy) + sum_m q_m g_m(x,y),  (x,y) in [0,1]^2, u=0 on boundary,
    g_m(x,y) = exp(-((x-x0)^2 + (y-y0)^2) / (2 width^2))   (UNNORMALISED Gaussian, peak 1),
    u(x,y,0) = sum_{kl} b_{kl} sin(k pi x) sin(l pi y).

Fairness choices (mirroring the 1D baseline in pinn.py):
  * Hard Dirichlet BC: network output multiplied by x(1-x)y(1-y) -> u=0 on the boundary exactly.
  * kappa = softplus(raw_kappa); source intensities q_m = softplus(raw_q_m); learned jointly.
  * Known source LOCATIONS/widths (as our engine also assumes), unknown intensities -> apples-to-apples
    with our T2 source-intensity estimation.
  * PDE-residual + IC + sensor-data losses; Adam to convergence + optional LBFGS polish (with revert).
  * Deep-ensemble spread as an approximate (uncalibrated) predictive std -> coverage/NLPD, reported as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class _MLP2D(nn.Module):
    """Tanh MLP (x,y,t) -> scalar, with hard Dirichlet BC factor x(1-x)y(1-y)."""

    def __init__(self, width: int = 64, depth: int = 4):
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(3, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.net(torch.cat([x, y, t], dim=1))
        return x * (1.0 - x) * y * (1.0 - y) * h


@dataclass
class PINN2DConfig:
    width: int = 64
    depth: int = 4
    n_collocation: int = 2000      # interior PDE residual points
    n_ic: int = 1024               # IC sampling points (x,y at t=0)
    adam_iters: int = 12000
    adam_lr: float = 3e-3
    lbfgs_iters: int = 400
    w_pde: float = 1.0
    w_ic: float = 50.0
    w_data: float = 50.0
    kappa_init: float = 0.05
    q_init: float = 1.0            # neutral source-intensity init (truth is 4,3 -> not seeded at truth)
    print_every: int = 2000
    device: str = "cpu"


def _inv_softplus(v: float) -> float:
    return float(np.log(np.expm1(max(v, 1e-4))))


class InversePINN2D:
    """One PINN: trainable field net + trainable scalar kappa + trainable source intensities q_m."""

    def __init__(self, ic_coeffs: Dict, sources: List[dict], T: float,
                 cfg: PINN2DConfig, seed: int = 0):
        self.cfg = cfg
        self.T = float(T)
        # ic_coeffs keys are (k,l) tuples
        self.ic_coeffs = {(int(k[0]), int(k[1])): float(v) for k, v in ic_coeffs.items()}
        self.sources = [dict(x=float(s["x"]), y=float(s["y"]), width=float(s["width"])) for s in sources]
        self.device = torch.device(cfg.device)
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.net = _MLP2D(width=cfg.width, depth=cfg.depth).to(self.device)
        self.raw_kappa = nn.Parameter(torch.tensor(_inv_softplus(cfg.kappa_init), device=self.device))
        self.raw_q = nn.Parameter(torch.full((len(self.sources),),
                                             _inv_softplus(cfg.q_init), device=self.device))

    # ---- physics pieces ----
    def _ic_field(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for (k, l), amp in self.ic_coeffs.items():
            out = out + amp * torch.sin(k * np.pi * x) * torch.sin(l * np.pi * y)
        return out

    def _source_term(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        q = torch.nn.functional.softplus(self.raw_q)
        out = torch.zeros_like(x)
        for m, s in enumerate(self.sources):
            gm = torch.exp(-((x - s["x"]) ** 2 + (y - s["y"]) ** 2) / (2.0 * s["width"] ** 2))
            out = out + q[m] * gm
        return out

    @property
    def kappa(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_kappa)

    def kappa_value(self) -> float:
        return float(self.kappa.detach().cpu())

    def q_values(self) -> List[float]:
        return [float(v) for v in torch.nn.functional.softplus(self.raw_q).detach().cpu().numpy()]

    # ---- PDE residual r = u_t - kappa (u_xx + u_yy) - sum_m q_m g_m ----
    def _residual(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_(True)
        y = y.requires_grad_(True)
        t = t.requires_grad_(True)
        u = self.net(x, y, t)
        ones = torch.ones_like(u)
        u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
        u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
        u_y = torch.autograd.grad(u, y, ones, create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, y, torch.ones_like(u_y), create_graph=True)[0]
        return u_t - self.kappa * (u_xx + u_yy) - self._source_term(x, y)

    def fit(self, P: np.ndarray, st: np.ndarray, sy: np.ndarray, verbose: bool = True) -> Dict:
        cfg = self.cfg
        dev = self.device

        def sample_colloc(n):
            xc = torch.rand(n, 1, device=dev)
            yc = torch.rand(n, 1, device=dev)
            tc = torch.rand(n, 1, device=dev) * self.T
            return xc, yc, tc

        # IC points on an interior grid (t=0)
        s = int(np.sqrt(cfg.n_ic))
        g = torch.linspace(0, 1, s, device=dev)
        GX, GY = torch.meshgrid(g, g, indexing="ij")
        x_ic = GX.reshape(-1, 1)
        y_ic = GY.reshape(-1, 1)
        t_ic = torch.zeros_like(x_ic)
        u_ic_true = self._ic_field(x_ic, y_ic)

        P = np.atleast_2d(np.asarray(P, np.float32))
        x_d = torch.tensor(P[:, 0:1], dtype=torch.float32, device=dev)
        y_d = torch.tensor(P[:, 1:2], dtype=torch.float32, device=dev)
        t_d = torch.tensor(np.asarray(st, np.float32).reshape(-1, 1), device=dev)
        y_obs = torch.tensor(np.asarray(sy, np.float32).reshape(-1, 1), device=dev)

        params = list(self.net.parameters()) + [self.raw_kappa, self.raw_q]
        opt = torch.optim.Adam(params, lr=cfg.adam_lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(cfg.adam_iters // 3, 1), gamma=0.5)
        mse = nn.MSELoss()

        xc, yc, tc = sample_colloc(cfg.n_collocation)
        for it in range(cfg.adam_iters):
            opt.zero_grad()
            if it % 200 == 0 and it > 0:
                xc, yc, tc = sample_colloc(cfg.n_collocation)
            r = self._residual(xc, yc, tc)
            loss_pde = mse(r, torch.zeros_like(r))
            loss_ic = mse(self.net(x_ic, y_ic, t_ic), u_ic_true)
            loss_data = mse(self.net(x_d, y_d, t_d), y_obs)
            loss = cfg.w_pde * loss_pde + cfg.w_ic * loss_ic + cfg.w_data * loss_data
            loss.backward()
            opt.step()
            sched.step()
            if verbose and (it % cfg.print_every == 0 or it == cfg.adam_iters - 1):
                print(f"  [adam {it:5d}] loss={loss.item():.3e} pde={loss_pde.item():.3e} "
                      f"ic={loss_ic.item():.3e} data={loss_data.item():.3e} "
                      f"kappa={self.kappa_value():.5f} q={[round(v,3) for v in self.q_values()]}",
                      flush=True)

        if cfg.lbfgs_iters > 0:
            xc2, yc2, tc2 = sample_colloc(max(cfg.n_collocation, 3000))

            def total_loss():
                r = self._residual(xc2, yc2, tc2)
                loss_pde = mse(r, torch.zeros_like(r))
                loss_ic = mse(self.net(x_ic, y_ic, t_ic), u_ic_true)
                loss_data = mse(self.net(x_d, y_d, t_d), y_obs)
                return cfg.w_pde * loss_pde + cfg.w_ic * loss_ic + cfg.w_data * loss_data

            def loss_value() -> float:
                with torch.enable_grad():
                    return float(total_loss().detach())

            snap = {k: v.detach().clone() for k, v in
                    {**dict(self.net.named_parameters()),
                     "raw_kappa": self.raw_kappa, "raw_q": self.raw_q}.items()}
            loss_before = loss_value()

            opt2 = torch.optim.LBFGS(params, max_iter=cfg.lbfgs_iters, history_size=50,
                                     line_search_fn="strong_wolfe",
                                     tolerance_grad=1e-9, tolerance_change=1e-12)

            def closure():
                opt2.zero_grad()
                loss = total_loss()
                loss.backward()
                return loss

            opt2.step(closure)
            loss_after = loss_value()
            k_after = self.kappa_value()
            if (not np.isfinite(loss_after) or loss_after > loss_before * 1.001 or k_after < 1e-3):
                with torch.no_grad():
                    for name, p in self.net.named_parameters():
                        p.copy_(snap[name])
                    self.raw_kappa.copy_(snap["raw_kappa"])
                    self.raw_q.copy_(snap["raw_q"])
                if verbose:
                    print(f"  [lbfgs reverted] before={loss_before:.3e} after={loss_after:.3e} "
                          f"k_after={k_after:.5f} -> kept Adam result kappa={self.kappa_value():.5f}",
                          flush=True)
            elif verbose:
                print(f"  [lbfgs done] loss {loss_before:.3e}->{loss_after:.3e} "
                      f"kappa={self.kappa_value():.5f} q={[round(v,3) for v in self.q_values()]}",
                      flush=True)

        return dict(kappa_hat=self.kappa_value(), q_hat=self.q_values())

    @torch.no_grad()
    def predict(self, P: np.ndarray, t) -> np.ndarray:
        dev = self.device
        P = np.atleast_2d(np.asarray(P, np.float32))
        x = torch.tensor(P[:, 0:1], dtype=torch.float32, device=dev)
        y = torch.tensor(P[:, 1:2], dtype=torch.float32, device=dev)
        tt = np.asarray(t, np.float32)
        if tt.ndim == 0:
            tt = np.full(P.shape[0], float(tt), np.float32)
        tt = torch.tensor(tt.reshape(-1, 1), device=dev)
        return self.net(x, y, tt).cpu().numpy().ravel()


@dataclass
class PINN2DEnsemble:
    """A few independently-seeded 2D PINNs; spread used as an approximate predictive std."""
    ic_coeffs: Dict
    sources: List[dict]
    T: float
    cfg: PINN2DConfig
    n_members: int = 4
    base_seed: int = 0
    members: List[InversePINN2D] = field(default_factory=list)

    def fit(self, P, st, sy, verbose: bool = True):
        self.members = []
        for m in range(self.n_members):
            if verbose:
                print(f"[2D ensemble member {m+1}/{self.n_members}]", flush=True)
            pinn = InversePINN2D(self.ic_coeffs, self.sources, self.T, self.cfg,
                                 seed=self.base_seed + 1000 * (m + 1))
            pinn.fit(P, st, sy, verbose=verbose)
            self.members.append(pinn)
        return self

    def kappa_hats(self) -> List[float]:
        return [m.kappa_value() for m in self.members]

    def q_hats(self) -> List[List[float]]:
        return [m.q_values() for m in self.members]

    def predict(self, P: np.ndarray, t, noise: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        preds = np.stack([m.predict(P, t) for m in self.members], axis=0)
        mean = preds.mean(axis=0)
        epi = preds.std(axis=0, ddof=1) if preds.shape[0] > 1 else np.zeros_like(mean)
        std = np.sqrt(epi ** 2 + float(noise) ** 2) + 1e-12
        return mean, std
