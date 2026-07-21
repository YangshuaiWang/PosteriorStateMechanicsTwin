"""Mixed-boundary heat features satisfy their PDE and boundary conditions exactly."""
import numpy as np

from rfmdt.features import Heat1DMixedBCExactFeatures


def test_mixed_neumann_dirichlet_bc():
    f = Heat1DMixedBCExactFeatures(M=8, kappa=0.05, t0=0.0)
    t = np.linspace(0.0, 0.5, 7)
    h = 1e-6

    # Neumann at x=0: d_x phi(0,t)=0.
    d0 = (f.phi(np.full_like(t, h), t) - f.phi(np.full_like(t, -h), t)) / (2 * h)
    assert np.allclose(d0, 0.0, atol=1e-8)

    # Dirichlet at x=1: phi(1,t)=0.
    phi1 = f.phi(np.ones_like(t), t)
    assert np.allclose(phi1, 0.0, atol=1e-12)


def test_mixed_bc_pde_residual_is_zero():
    kappa = 0.07
    f = Heat1DMixedBCExactFeatures(M=7, kappa=kappa, t0=0.0)
    x = np.linspace(0.05, 0.95, 11)
    t = np.full_like(x, 0.2)
    h = 1e-5
    dt = (f.phi(x, t + h) - f.phi(x, t - h)) / (2 * h)
    dxx = (f.phi(x + h, t) - 2 * f.phi(x, t) + f.phi(x - h, t)) / h**2
    residual = dt - kappa * dxx
    assert np.max(np.abs(residual)) < 1e-4


def test_mixed_bc_block_start_decay_is_one():
    f = Heat1DMixedBCExactFeatures(M=6, kappa=0.05, t0=0.3)
    x = np.linspace(0.1, 0.9, 5)
    assert np.allclose(f.phi(x, np.full_like(x, 0.3)), f.phi_at_block_start(x))
