"""QR closed-form posterior vs. the analytic Bayesian-linear-regression solution."""
import numpy as np
from rfmdt.assimilation import WLSAssembler, solve_qr


def test_posterior_matches_normal_equations():
    """mu, Sigma from QR must equal the textbook ridge / Gaussian-posterior formulas."""
    rng = np.random.default_rng(3)
    M, n = 7, 30
    A = rng.normal(size=(n, M))
    y = rng.normal(size=n)
    sigma = 0.1
    lam = 0.5

    asm = WLSAssembler(M)
    asm.add(A, y, sigma)
    asm.add_tikhonov(lam)
    post = asm.solve()

    # analytic: precision = A^T A / sigma^2 + lam I ; mu = precision^{-1} A^T y / sigma^2
    prec = (A.T @ A) / sigma**2 + lam * np.eye(M)
    Sigma_ref = np.linalg.inv(prec)
    mu_ref = Sigma_ref @ (A.T @ y) / sigma**2

    assert np.allclose(post.mu, mu_ref, atol=1e-10, rtol=1e-8)
    assert np.allclose(post.Sigma, Sigma_ref, atol=1e-10, rtol=1e-7)


def test_R_is_information_sqrt():
    """R^T R must equal the whitened information matrix A_tilde^T A_tilde."""
    rng = np.random.default_rng(4)
    M = 5
    A = rng.normal(size=(20, M))
    b = rng.normal(size=20)
    post = solve_qr(A, b)
    assert np.allclose(post.R.T @ post.R, A.T @ A, atol=1e-9)
    # Sigma = (R^T R)^{-1}
    assert np.allclose(post.Sigma, np.linalg.inv(A.T @ A), atol=1e-8)


def test_predict_variance_nonnegative_and_shrinks_with_data():
    rng = np.random.default_rng(5)
    M = 6
    Phi_q = rng.normal(size=(4, M))

    asm0 = WLSAssembler(M); asm0.add_tikhonov(1e-3)
    p0 = asm0.solve()
    _, v0 = p0.predict(Phi_q)

    asm1 = WLSAssembler(M); asm1.add_tikhonov(1e-3)
    asm1.add(rng.normal(size=(40, M)), rng.normal(size=40), 0.05)
    p1 = asm1.solve()
    _, v1 = p1.predict(Phi_q)

    assert np.all(v0 >= 0) and np.all(v1 >= 0)
    assert np.all(v1 <= v0 + 1e-12)   # data reduces predictive variance
