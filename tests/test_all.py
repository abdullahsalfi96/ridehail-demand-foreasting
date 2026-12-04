"""Correctness tests: every algorithm is checked against an independent reference."""
import numpy as np
import pandas as pd
import pytest
import scipy.optimize as sopt
from scipy.stats import multivariate_normal

from ridehail import (simulate_demand, build_design, aggregate_trips, fisher_scoring, lbfgs,
                      lbfgs_scipy, sgd, cg, obj_grad, randomized_svd, poisson_mf,
                      kalman_filter, rts_smoother, fit_ar1, poisson_deviance)
from ridehail.glm import _pen


@pytest.fixture(scope="module")
def small():
    d = simulate_demand(n_zones=12, n_weeks=4, seed=1)
    X, y = build_design(d, np.arange(d.T), "main")
    return d, X, y


def test_simulator_shapes_and_sparsity():
    d = simulate_demand(n_zones=20, n_weeks=3, seed=0)
    assert d.Y.shape == (20, 3 * 168)
    assert d.Y.min() >= 0 and 0 < d.sparsity() < 1
    assert set(d.how) == set(range(168))


def test_design_is_sparse_and_consistent(small):
    d, X, y = small
    assert X.shape[0] == len(y) == d.Y.size
    assert X.nnz / (X.shape[0] * X.shape[1]) < 0.05
    Xr, _ = build_design(d, np.arange(d.T), "rich")
    assert Xr.shape[1] == X.shape[1] + 12 * 24


def test_gradient_matches_finite_differences(small):
    _, X, y = small
    pen = _pen(X.shape[1])
    rng = np.random.default_rng(0)
    b = rng.normal(0, 0.1, X.shape[1]); b[0] = 1.0
    f, g, _ = obj_grad(b, X, y, 0.5, pen)
    for j in rng.choice(X.shape[1], 6, replace=False):
        e = np.zeros_like(b); e[j] = 1e-6
        fd = (obj_grad(b + e, X, y, 0.5, pen)[0] - obj_grad(b - e, X, y, 0.5, pen)[0]) / 2e-6
        assert fd == pytest.approx(g[j], rel=1e-4, abs=1e-4)


def test_cg_matches_direct_solve():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(40, 40)); A = A @ A.T + 40 * np.eye(40)
    b = rng.normal(size=40)
    x, k, res = cg(lambda v: A @ v, b, tol=1e-12)
    assert np.allclose(x, np.linalg.solve(A, b), atol=1e-8) and k <= 40
    x2, k2, _ = cg(lambda v: A @ v, b, tol=1e-12, Minv=1 / np.diag(A))
    assert np.allclose(x2, x, atol=1e-8)


def test_all_exact_solvers_agree(small):
    _, X, y = small
    ref = fisher_scoring(X, y, lam=1.0, gtol=1e-6, solver="cholesky")
    assert ref.converged
    for res in (fisher_scoring(X, y, lam=1.0, gtol=1e-6, solver="cg"),
                lbfgs(X, y, lam=1.0, gtol=1e-5),
                lbfgs_scipy(X, y, lam=1.0, gtol=1e-6)):
        assert res.f == pytest.approx(ref.f, rel=1e-9), res.name
        assert np.allclose(res.beta, ref.beta, atol=2e-3), res.name


def test_newton_matches_scipy_reference(small):
    _, X, y = small
    pen = _pen(X.shape[1])
    ref = sopt.minimize(lambda b: obj_grad(b, X, y, 1.0, pen)[:2], np.r_[np.log(y.mean()), np.zeros(X.shape[1] - 1)],
                        jac=True, method="BFGS", options=dict(gtol=1e-8, maxiter=500))
    mine = fisher_scoring(X, y, lam=1.0, gtol=1e-6)
    assert mine.f == pytest.approx(ref.fun, rel=1e-9)


def test_newton_quadratic_convergence(small):
    _, X, y = small
    r = fisher_scoring(X, y, lam=1.0, gtol=1e-6)
    assert r.n_iter <= 12                      # Newton needs very few iterations


def test_sgd_gets_close(small):
    _, X, y = small
    ref = fisher_scoring(X, y, lam=1.0, gtol=1e-6)
    s = sgd(X, y, lam=1.0, epochs=30, batch=256)
    assert (s.f - ref.f) / abs(ref.f) < 1e-3


def test_randomized_svd_recovers_spectrum():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 150)) + 0.01 * rng.normal(size=(200, 150))
    s_true = np.linalg.svd(A, compute_uv=False)[:5]
    _, s, _ = randomized_svd(A, 5)
    assert np.allclose(s, s_true, rtol=1e-3)


def test_poisson_mf_is_monotone_em():
    d = simulate_demand(n_zones=25, n_weeks=4, seed=2)
    F = d.Y.reshape(25, -1, 168).sum(axis=1)
    _, _, hist = poisson_mf(F, rank=3, exposure=4, n_iter=100, tol=0)
    assert np.all(np.diff(hist) <= 1e-8)       # deviance never increases


def test_kalman_loglik_matches_exact_gaussian():
    phi, q, T = 0.8, 0.3, 30
    rng = np.random.default_rng(0)
    R = rng.uniform(0.05, 0.3, T)
    x = np.zeros(T); x[0] = rng.normal(0, np.sqrt(q / (1 - phi ** 2)))
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.normal(0, np.sqrt(q))
    z = x + rng.normal(0, np.sqrt(R))
    # exact joint Gaussian: Cov(z) = Cov(x) + diag(R), Cov(x)_ij = q/(1-phi^2) phi^|i-j|
    idx = np.arange(T)
    C = q / (1 - phi ** 2) * phi ** np.abs(idx[:, None] - idx[None, :]) + np.diag(R)
    exact = multivariate_normal(mean=np.zeros(T), cov=C).logpdf(z)
    kf = kalman_filter(z, np.array([[phi]]), np.array([1.0]), np.array([[q]]), R,
                       np.zeros(1), np.array([[q / (1 - phi ** 2)]]))
    assert kf["loglik"] == pytest.approx(exact, abs=1e-8)


def test_smoother_reduces_variance_and_fit_recovers_params():
    phi, q, T = 0.9, 0.05, 1500
    rng = np.random.default_rng(3)
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.normal(0, np.sqrt(q))
    R = np.full(T, 0.05)
    z = 0.3 + x + rng.normal(0, np.sqrt(R))
    fit = fit_ar1(z, R)
    assert abs(fit["phi"] - phi) < 0.05 and abs(fit["m"] - 0.3) < 0.3
    F = np.array([[fit["phi"]]])
    kf = kalman_filter(z - fit["m"], F, np.array([1.0]), np.array([[fit["q"]]]), R, np.zeros(1),
                       np.array([[fit["q"] / (1 - fit["phi"] ** 2)]]))
    xs, Ps = rts_smoother(kf, F)
    assert np.all(Ps[:, 0, 0] <= kf["Pf"][:, 0, 0] + 1e-12)
    assert np.mean((xs[:, 0] + fit["m"] - (x + 0.3)) ** 2) < np.mean((z - x - 0.3) ** 2)


def test_aggregate_trips_counts():
    # Monday 2024-01-01 is a Monday; 3 full weeks of trips
    base = pd.Timestamp("2024-01-01")
    rows = []
    for h in range(3 * 168):
        rows += [dict(t=base + pd.Timedelta(hours=h, minutes=5), z=10)] * 2
        rows += [dict(t=base + pd.Timedelta(hours=h, minutes=40), z=20)]
    d = aggregate_trips(pd.DataFrame(rows), "t", "z", min_zone_trips=1)
    assert d.Y.shape == (2, 3 * 168)
    assert list(d.zone_ids) == [10, 20]
    assert np.all(d.Y[0] == 2) and np.all(d.Y[1] == 1)


def test_deviance_zero_when_perfect():
    y = np.array([0, 1, 5, 9.0])
    assert poisson_deviance(y, y) == pytest.approx(0, abs=1e-9)
    assert poisson_deviance(y, y + 1) > 0


def test_sgd_stable_on_sparse_rich_design():
    """Regression test: SGD used to diverge on rare one-hot columns (exp link overflow)."""
    d = simulate_demand(n_zones=40, n_weeks=5, seed=4)
    X, y = build_design(d, np.arange(d.T), "rich")
    ref = fisher_scoring(X, y, lam=3.0, solver="cg", gtol=1e-3)
    s = sgd(X, y, lam=3.0, epochs=10)
    assert np.isfinite(s.f) and (s.f - ref.f) / abs(ref.f) < 5e-3


def test_aggregate_trips_ignores_junk_timestamps():
    base = pd.Timestamp("2024-01-01")
    rows = [dict(t=base + pd.Timedelta(hours=h, minutes=5), z=7) for h in range(3 * 168)]
    rows += [dict(t=pd.Timestamp("2002-12-31 23:10"), z=7), dict(t=pd.Timestamp("2098-03-01"), z=7)]
    d = aggregate_trips(pd.DataFrame(rows), "t", "z", min_zone_trips=1)
    assert d.Y.shape == (1, 3 * 168) and d.Y.sum() == 3 * 168
