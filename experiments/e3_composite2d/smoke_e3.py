#!/usr/bin/env python
"""Smoke checks for E3: feature derivative correctness (finite difference) and
truth-solver sanity. Cheap; runs on the small grid."""
import os, sys
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _HERE)
from run_e3 import (Tanh2DSpaceTimeFeatures, CompositeHeatTruth, kappa_and_grad_at,
                    kappa_field)

def fd_check():
    f = Tanh2DSpaceTimeFeatures(8, seed=3, t0=0.1)
    P = np.array([[0.31, 0.42], [0.6, 0.27], [0.5, 0.5]])
    t = np.array([0.2, 0.25, 0.3])
    eps = 1e-6
    # d_x
    dx_an = f.dx_phi(P, t)
    dx_fd = (f.phi(P + [eps, 0], t) - f.phi(P - [eps, 0], t)) / (2 * eps)
    # d_y
    dy_an = f.dy_phi(P, t)
    dy_fd = (f.phi(P + [0, eps], t) - f.phi(P - [0, eps], t)) / (2 * eps)
    # d_t
    dt_an = f.dt_phi(P, t)
    dt_fd = (f.phi(P, t + eps) - f.phi(P, t - eps)) / (2 * eps)
    # laplacian
    lap_an = f.lap_phi(P, t)
    lap_fd = ((f.phi(P + [eps, 0], t) - 2 * f.phi(P, t) + f.phi(P - [eps, 0], t)) / eps ** 2
              + (f.phi(P + [0, eps], t) - 2 * f.phi(P, t) + f.phi(P - [0, eps], t)) / eps ** 2)
    print("max|dx err| =", np.max(np.abs(dx_an - dx_fd)))
    print("max|dy err| =", np.max(np.abs(dy_an - dy_fd)))
    print("max|dt err| =", np.max(np.abs(dt_an - dt_fd)))
    print("max|lap err|=", np.max(np.abs(lap_an - lap_fd)))
    # boundary envelope: phi must vanish on boundary
    Pb = np.array([[0.0, 0.5], [1.0, 0.3], [0.4, 0.0], [0.7, 1.0]])
    print("max|phi on boundary| =", np.max(np.abs(f.phi(Pb, np.zeros(4)))))

def kappa_grad_check():
    inc_t = dict(xc=0.65, yc=0.65, w=0.12)
    degraded = [dict(xc=0.30, yc=0.35, w=0.10, amp=-0.030)]
    P = np.array([[0.4, 0.4], [0.65, 0.65], [0.3, 0.35]])
    K, dKx, dKy = kappa_and_grad_at(P, 0.05, inc_t, degraded, 0.06)
    eps = 1e-6
    Kp = lambda PP: kappa_and_grad_at(PP, 0.05, inc_t, degraded, 0.06)[0]
    dKx_fd = (Kp(P + [eps, 0]) - Kp(P - [eps, 0])) / (2 * eps)
    dKy_fd = (Kp(P + [0, eps]) - Kp(P - [0, eps])) / (2 * eps)
    print("kappa at incl center =", K[1], "(should be ~0.11)")
    print("max|dKx err| =", np.max(np.abs(dKx - dKx_fd)))
    print("max|dKy err| =", np.max(np.abs(dKy - dKy_fd)))

def truth_check():
    inc = [dict(xc=0.65, yc=0.65, w=0.12, amp=0.06)]
    deg = [dict(xc=0.30, yc=0.35, w=0.10, amp=-0.030)]
    u0 = lambda X, Y: np.sin(np.pi * X) * np.sin(np.pi * Y)
    p = CompositeHeatTruth(31, 0.05, inc, deg, 0.5, 200, u0)
    U0 = p.field_grid(0.0); UT = p.field_grid(0.5)
    print("truth max u0 =", U0.max(), " max uT =", UT.max(), " (should decay)")
    print("truth min kappa =", p.Kmap.min(), " max kappa =", p.Kmap.max())
    # energy must decay (parabolic, homogeneous BC)
    e0 = np.sum(U0 ** 2); eT = np.sum(UT ** 2)
    print("energy decay e0=%.4f eT=%.4f ratio=%.4f" % (e0, eT, eT / e0))

if __name__ == "__main__":
    print("--- feature FD checks ---"); fd_check()
    print("--- kappa grad checks ---"); kappa_grad_check()
    print("--- truth solver checks ---"); truth_check()
