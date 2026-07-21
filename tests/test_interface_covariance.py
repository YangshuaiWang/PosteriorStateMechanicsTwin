import numpy as np

from rfmdt.assimilation import GaussianPosterior
from rfmdt.assimilation.interface_covariance import (
    StructuredInterfaceCovariance,
    inverse_sqrt_lowrank_action,
)
from rfmdt.assimilation.propagation import whiten_interface_rows
from rfmdt.calibration.interface_covariance import best_interface_covariance


def test_lowrank_inverse_sqrt_matches_dense_information():
    rng = np.random.default_rng(11)
    m, r, p = 31, 7, 5
    W = rng.normal(size=(m, r))
    X = rng.normal(size=(m, p))
    sigma = 0.17
    Y = inverse_sqrt_lowrank_action(sigma, W, X)
    K = sigma**2 * np.eye(m) + W @ W.T
    expected = X.T @ np.linalg.solve(K, X)
    np.testing.assert_allclose(Y.T @ Y, expected, rtol=2e-10, atol=2e-10)


def test_structured_covariance_is_positive_definite():
    x = np.linspace(0.0, 1.0, 41)
    spec = StructuredInterfaceCovariance(
        diag_sigma=0.01, corr_sigma=0.04, length_scale=0.18, rank=8
    )
    Q = spec.matrix(x)
    np.testing.assert_allclose(Q, Q.T, atol=1e-14)
    assert np.linalg.eigvalsh(Q)[0] > 0.0
    assert spec.lowrank_factor(x).shape == (x.size, 8)


def test_structured_and_explicit_interface_rows_have_same_information():
    rng = np.random.default_rng(19)
    m, M = 27, 6
    points = np.linspace(0.0, 1.0, m)
    Phi_curr = rng.normal(size=(m, M))
    Phi_next = rng.normal(size=(m, M))
    mu = rng.normal(size=M)
    C = rng.normal(size=(M, M))
    Sigma = C @ C.T + 0.1 * np.eye(M)
    post = GaussianPosterior(mu=mu, Sigma=Sigma)
    u_bar = Phi_curr @ mu
    spec = StructuredInterfaceCovariance(
        diag_sigma=0.03, corr_sigma=0.05, length_scale=0.25, rank=5
    )

    A_lr, b_lr = whiten_interface_rows(
        post, Phi_curr, Phi_next, u_bar, points, spec
    )
    A_dense, b_dense = whiten_interface_rows(
        post, Phi_curr, Phi_next, u_bar, points, spec.matrix(points)
    )
    np.testing.assert_allclose(A_lr.T @ A_lr, A_dense.T @ A_dense, rtol=5e-9, atol=5e-9)
    np.testing.assert_allclose(A_lr.T @ b_lr, A_dense.T @ b_dense, rtol=5e-9, atol=5e-9)


def test_prequential_grid_selects_largest_score():
    candidates = [
        StructuredInterfaceCovariance(0.01),
        StructuredInterfaceCovariance(0.02, 0.03, 0.2, 3),
    ]

    class Run:
        def __init__(self, score):
            self.loglik = score
            self.innov = [{"z": 0.2}, {"z": -0.1}]

    def run_candidate(candidate):
        return Run(3.0 if candidate.corr_sigma > 0.0 else 1.0)

    best, scores = best_interface_covariance(run_candidate, candidates)
    assert best == candidates[1]
    assert scores[0].loglik > scores[1].loglik


def test_component_aware_reduces_to_blind_and_scales_exactly():
    from rfmdt.assimilation.interface_covariance import ComponentAwareInterfaceCovariance

    rng = np.random.default_rng(3)
    pts = rng.normal(size=(15, 3))
    comps = np.array([0, 1, 2] * 5)
    blind = StructuredInterfaceCovariance(
        diag_sigma=1.0e-3, corr_sigma=2.0e-3, length_scale=0.5, rank=6
    )
    ones = ComponentAwareInterfaceCovariance(
        diag_sigma=1.0e-3, corr_sigma=2.0e-3, length_scale=0.5, rank=6,
        component_scales=(1.0, 1.0, 1.0),
    )
    # all-equal component scaling recovers the component-blind factor exactly
    assert np.allclose(blind.lowrank_factor(pts), ones.lowrank_factor(pts, comps))

    scales = (0.5, 1.0, 0.8)
    aware = ComponentAwareInterfaceCovariance(
        diag_sigma=1.0e-3, corr_sigma=2.0e-3, length_scale=0.5, rank=6,
        component_scales=scales,
    )
    expected = np.asarray(scales)[comps][:, None] * blind.lowrank_factor(pts)
    assert np.allclose(aware.lowrank_factor(pts, comps), expected)

    # the assembled covariance is symmetric positive definite
    cov = aware.matrix(pts, comps)
    assert np.allclose(cov, cov.T)
    assert np.min(np.linalg.eigvalsh(cov)) > 0.0


def test_component_aware_requires_components_when_correlated():
    from rfmdt.assimilation.interface_covariance import ComponentAwareInterfaceCovariance

    pts = np.random.default_rng(0).normal(size=(9, 3))
    aware = ComponentAwareInterfaceCovariance(
        diag_sigma=1.0e-3, corr_sigma=2.0e-3, length_scale=0.4, rank=4,
        component_scales=(1.0, 0.5, 0.7),
    )
    try:
        aware.lowrank_factor(pts)  # missing component labels
    except ValueError:
        return
    raise AssertionError("expected ValueError when component labels are missing")


def test_component_candidate_grid_contains_blind_and_normalises():
    from rfmdt.assimilation.interface_covariance import component_candidate_grid

    grid = component_candidate_grid(
        [1.0e-3], [2.0e-3], [0.5], [4],
        [[1.0, 1.0, 1.0], [1.0, 2.0, 1.6], [0.5, 1.0, 0.8]],
    )
    # [1,2,1.6] normalises to the same peak-one pattern as [0.5,1,0.8]
    patterns = {tuple(round(s, 6) for s in c.component_scales) for c in grid}
    assert (1.0, 1.0, 1.0) in patterns
    assert (0.5, 1.0, 0.8) in patterns
    assert len(patterns) == 2
