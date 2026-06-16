"""Manufactured-solution accuracy, convergence vs M, and two-block propagation stability."""
import numpy as np
from rfmdt.features import Heat1DExactFeatures
from rfmdt.engine import RecursiveTwin, EngineConfig
from rfmdt.pdes import Heat1DProblem, make_blocks


def _factory(M):
    return lambda t0, kappa: Heat1DExactFeatures(M=M, kappa=kappa, t0=t0)


def test_single_block_reconstruction_accuracy():
    """With M >= #IC modes and dense noiseless sensors, posterior mean reconstructs the field."""
    prob = Heat1DProblem(kappa_true=0.05)
    rng = np.random.default_rng(0)
    xs = np.linspace(0.05, 0.95, 19)
    ts = np.linspace(0.0, 0.5, 11)
    samp = prob.sample(xs, ts, noise=0.0, rng=rng)
    blocks = make_blocks([0.0, 0.5], samp, sigma_override=1e-4)
    twin = RecursiveTwin(_factory(M=12), EngineConfig(M=12, lam=1e-10, sigma_Q=1e-4))
    run = twin.run(prob.ic_spec(n_nodes=41, sigma=1e-6), blocks, kappa=prob.kappa_true)

    xq = np.linspace(0.02, 0.98, 50)
    tq = np.full_like(xq, 0.5)
    mean, _ = twin.predict(run, xq, tq)
    truth = prob.field(xq, tq)
    l2 = np.sqrt(np.mean((mean - truth) ** 2))
    assert l2 < 1e-4, f"L2 error {l2:.2e} too large"


def test_convergence_with_M():
    """L2 error should drop as M grows past the IC spectral content."""
    prob = Heat1DProblem(kappa_true=0.05)
    rng = np.random.default_rng(1)
    xs = np.linspace(0.05, 0.95, 25)
    ts = np.linspace(0.0, 0.5, 11)
    samp = prob.sample(xs, ts, noise=0.0, rng=rng)
    blocks = make_blocks([0.0, 0.5], samp, sigma_override=1e-4)
    xq = np.linspace(0.02, 0.98, 60); tq = np.full_like(xq, 0.4)
    truth = prob.field(xq, tq)

    errs = []
    for M in (2, 3, 5, 8):
        twin = RecursiveTwin(_factory(M), EngineConfig(M=M, lam=1e-10, sigma_Q=1e-4))
        run = twin.run(prob.ic_spec(41, 1e-6), blocks, kappa=prob.kappa_true)
        mean, _ = twin.predict(run, xq, tq)
        errs.append(np.sqrt(np.mean((mean - truth) ** 2)))
    # error at M=8 (>= 5 IC modes) much smaller than at M=2
    assert errs[-1] < errs[0]
    assert errs[-1] < 1e-3


def test_two_block_propagation_stable():
    """Propagation across two blocks stays positive-definite and accurate."""
    prob = Heat1DProblem(kappa_true=0.05)
    rng = np.random.default_rng(2)
    xs = np.linspace(0.05, 0.95, 15)
    ts = np.linspace(0.0, 0.5, 21)
    samp = prob.sample(xs, ts, noise=1e-3, rng=rng)
    blocks = make_blocks([0.0, 0.25, 0.5], samp)
    twin = RecursiveTwin(_factory(8), EngineConfig(M=8, lam=1e-8, sigma_Q=1e-3))
    run = twin.run(prob.ic_spec(41, 1e-3), blocks, kappa=prob.kappa_true)

    for br in run.blocks:
        w = np.linalg.eigvalsh(br.post.Sigma)
        assert np.all(w > -1e-10), "posterior covariance lost positive-definiteness"

    xq = np.linspace(0.05, 0.95, 40); tq = np.full_like(xq, 0.5)
    mean, std = twin.predict(run, xq, tq)
    truth = prob.field(xq, tq)
    l2 = np.sqrt(np.mean((mean - truth) ** 2))
    assert l2 < 5e-2, f"two-block L2 {l2:.2e}"
    assert np.all(std > 0)
