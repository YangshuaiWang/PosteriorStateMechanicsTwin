"""Regression test (HANDOFF §6.3, mandatory): sequential rank-1 updates applied from a
prior posterior must reproduce the batch QR solve that includes the same sensor rows."""
import numpy as np
from rfmdt.assimilation import WLSAssembler, rank1_update


def test_rank1_matches_full_resolve():
    rng = np.random.default_rng(0)
    M = 8
    lam = 1e-3

    # prior = Tikhonov + a few IC-like rows
    ic_A = rng.normal(size=(5, M))
    ic_b = rng.normal(size=5)
    ic_sigma = 0.05

    # sensor rows to be assimilated
    n = 14
    A = rng.normal(size=(n, M))
    y = rng.normal(size=n)
    sig = rng.uniform(0.02, 0.1, n)

    # ---- batch: prior rows + all sensor rows in one QR ----
    asm = WLSAssembler(M)
    asm.add(ic_A, ic_b, ic_sigma)
    asm.add_tikhonov(lam)
    asm.add(A, y, sig)
    batch = asm.solve()

    # ---- sequential: prior solve, then rank-1 each sensor ----
    pri = WLSAssembler(M)
    pri.add(ic_A, ic_b, ic_sigma)
    pri.add_tikhonov(lam)
    post = pri.solve()
    for i in range(n):
        rank1_update(post, A[i], float(y[i]), float(sig[i]))

    assert np.allclose(post.mu, batch.mu, atol=1e-9, rtol=1e-7), \
        f"mean mismatch: max |d|={np.max(np.abs(post.mu - batch.mu)):.2e}"
    assert np.allclose(post.Sigma, batch.Sigma, atol=1e-9, rtol=1e-6), \
        f"cov mismatch: max |d|={np.max(np.abs(post.Sigma - batch.Sigma)):.2e}"


def test_rank1_order_invariance():
    """Posterior is independent of the order in which independent data are assimilated."""
    rng = np.random.default_rng(1)
    M = 6
    A = rng.normal(size=(10, M)); y = rng.normal(size=10); sig = 0.05

    def run(order):
        asm = WLSAssembler(M); asm.add_tikhonov(1e-2)
        post = asm.solve()
        for i in order:
            rank1_update(post, A[i], float(y[i]), sig)
        return post

    p1 = run(range(10))
    p2 = run(list(reversed(range(10))))
    assert np.allclose(p1.mu, p2.mu, atol=1e-9)
    assert np.allclose(p1.Sigma, p2.Sigma, atol=1e-9)


def test_gating_rejects_outlier():
    rng = np.random.default_rng(2)
    M = 6
    asm = WLSAssembler(M); asm.add(rng.normal(size=(8, M)), rng.normal(size=8), 0.05)
    asm.add_tikhonov(1e-3)
    post = asm.solve()
    mu0 = post.mu.copy()
    a = rng.normal(size=M)
    # a wildly inconsistent datum should be gated out (mu unchanged)
    res = rank1_update(post, a, y=1e6, sigma=0.05, gate=3.0)
    assert not res.accepted
    assert np.allclose(post.mu, mu0)
