"""PDE-exact heat features must satisfy the PDE residual and homogeneous BCs."""
import numpy as np
from rfmdt.features import Heat1DExactFeatures


def test_homogeneous_dirichlet_bc():
    f = Heat1DExactFeatures(M=10, kappa=0.05, t0=0.0)
    t = np.linspace(0, 0.5, 7)
    phi0 = f.phi(np.zeros_like(t), t)
    phi1 = f.phi(np.ones_like(t), t)
    assert np.allclose(phi0, 0.0, atol=1e-12)
    assert np.allclose(phi1, 0.0, atol=1e-12)


def test_pde_residual_is_zero():
    """d_t phi - kappa d_xx phi ~ 0 (finite-difference check)."""
    kappa = 0.07
    f = Heat1DExactFeatures(M=8, kappa=kappa, t0=0.0)
    x = np.linspace(0.05, 0.95, 11)
    t = np.full_like(x, 0.2)
    h = 1e-5
    dt = (f.phi(x, t + h) - f.phi(x, t - h)) / (2 * h)
    dxx = (f.phi(x + h, t) - 2 * f.phi(x, t) + f.phi(x - h, t)) / h**2
    residual = dt - kappa * dxx
    assert np.max(np.abs(residual)) < 1e-4, f"max residual {np.max(np.abs(residual)):.2e}"


def test_block_start_decay_is_one():
    f = Heat1DExactFeatures(M=6, kappa=0.05, t0=0.3)
    x = np.linspace(0.1, 0.9, 5)
    phi_start = f.phi(x, np.full_like(x, 0.3))
    sine = f.phi_at_block_start(x)
    assert np.allclose(phi_start, sine, atol=1e-12)
