"""Poisson regression (log link) solved four ways.

Model:   y_i ~ Poisson(mu_i),  mu_i = exp(x_i' beta)
Objective (penalised negative log-likelihood, constants dropped):
    f(beta) = sum_i [ mu_i - y_i * eta_i ] + (lam/2) * ||beta_{-intercept}||^2
    grad    = X'(mu - y) + lam * pen * beta
    Hessian = X' diag(mu) X + lam * diag(pen)        (positive definite for lam>0 => strictly convex)

For the canonical log link the *expected* and *observed* information coincide, so
Fisher scoring == Newton-Raphson == IRLS. (Week 2)

Solvers
    fisher_scoring(solver="cholesky") : direct linear solve each iteration     (Weeks 2, 4)
    fisher_scoring(solver="cg")       : matrix-free preconditioned CG inside    (Weeks 3, 5)
    lbfgs / lbfgs_scipy               : quasi-Newton, no Hessian at all          (Week 3)
    sgd                               : Robbins-Monro stochastic gradient        (Week 11)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.sparse as sp

ETA_CLIP = 30.0


@dataclass
class FitResult:
    beta: np.ndarray
    f: float
    gnorm: float
    n_iter: int
    converged: bool
    seconds: float
    history: list = field(default_factory=list)   # dicts: iter, time, f, gnorm
    n_matvec: int = 0                              # number of X / X' products (cost unit)
    name: str = ""


# ------------------------------------------------------------------ basics
def _pen(p):
    pen = np.ones(p)
    pen[0] = 0.0
    return pen


def init_beta(X, y):
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.mean(), 1e-8))
    return b


def obj_grad(beta, X, y, lam, pen, offset=0.0):
    eta = np.clip(X @ beta + offset, -ETA_CLIP, ETA_CLIP)
    mu = np.exp(eta)
    f = mu.sum() - y @ eta + 0.5 * lam * np.sum(pen * beta ** 2)
    g = X.T @ (mu - y) + lam * pen * beta
    return f, g, mu


def predict(beta, X, offset=0.0):
    return np.exp(np.clip(X @ beta + offset, -ETA_CLIP, ETA_CLIP))


def poisson_deviance(y, mu):
    """Mean Poisson deviance 2*mean[y log(y/mu) - (y-mu)]  (0 = perfect)."""
    y = np.asarray(y, float).ravel()
    mu = np.maximum(np.asarray(mu, float).ravel(), 1e-10)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(2.0 * np.mean(t - (y - mu)))


def _hessian_dense(X, mu, lam, pen):
    H = (X.T.multiply(mu) @ X).toarray()
    H[np.diag_indices_from(H)] += lam * pen
    return H


# ------------------------------------------------------------------ CG
def cg(matvec, b, x0=None, tol=1e-6, maxit=500, Minv=None):
    """Preconditioned conjugate gradients for SPD  A x = b  (A given as a function).

    Minv: vector, the diagonal of the inverse preconditioner (Jacobi).
    Returns (x, n_iter, relative_residual).
    """
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - matvec(x)
    z = r * Minv if Minv is not None else r
    d = z.copy()
    rz = r @ z
    bnorm = max(np.linalg.norm(b), 1e-30)
    k = 0
    for k in range(1, maxit + 1):
        Ad = matvec(d)
        alpha = rz / (d @ Ad)
        x += alpha * d
        r -= alpha * Ad
        rel = np.linalg.norm(r) / bnorm
        if rel < tol:
            break
        z = r * Minv if Minv is not None else r
        rz_new = r @ z
        d = z + (rz_new / rz) * d
        rz = rz_new
    return x, k, np.linalg.norm(r) / bnorm


# ------------------------------------------------------------------ Newton / Fisher
def fisher_scoring(X, y, lam=1e-3, offset=0.0, beta0=None, gtol=1e-3, maxit=60,
                   solver="cholesky"):
    """Fisher scoring (= Newton = IRLS) with Armijo backtracking line search.

    solver='cholesky': form H = X'WX + lam I (sparse product -> dense) and Cholesky-solve.
    solver='cg'      : never form H; solve H d = -g by Jacobi-preconditioned CG using only
                       products with X and X' (inexact Newton, forcing term ~ sqrt(||g||)).
    """
    n, p = X.shape
    pen = _pen(p)
    beta = init_beta(X, y) if beta0 is None else beta0.copy()
    t0 = time.perf_counter()
    f, g, mu = obj_grad(beta, X, y, lam, pen, offset)
    hist = [dict(iter=0, time=0.0, f=f, gnorm=np.abs(g).max())]
    X2 = X.multiply(X).tocsr() if solver == "cg" else None
    nmv, conv, it = 1, False, 0
    for it in range(1, maxit + 1):
        gn = np.abs(g).max()
        if gn <= gtol:
            conv = True
            it -= 1
            break
        if solver == "cholesky":
            H = _hessian_dense(X, mu, lam, pen)
            d = -sla.cho_solve(sla.cho_factor(H, lower=True), g)
            nmv += 2
        elif solver == "cg":
            diag = X2.T @ mu + lam * pen
            mv = lambda v: X.T @ (mu * (X @ v)) + lam * pen * v
            forcing = min(0.5, np.sqrt(np.linalg.norm(g)))
            d, k, _ = cg(mv, -g, tol=forcing, maxit=1000, Minv=1.0 / diag)
            nmv += 2 * k + 2
        else:
            raise ValueError(solver)
        slope = g @ d
        step = 1.0
        ok = False
        for _ in range(30):                                   # Armijo backtracking
            fn, gn_vec, mun = obj_grad(beta + step * d, X, y, lam, pen, offset)
            nmv += 1
            if fn <= f + 1e-4 * step * slope:
                ok = True
                break
            step *= 0.5
        if not ok:                                            # floating-point floor reached
            conv = np.abs(g).max() <= max(gtol, 1e-6 * (1 + abs(f)) ** 0.5)
            it -= 1
            break
        beta = beta + step * d
        f, g, mu = fn, gn_vec, mun
        hist.append(dict(iter=it, time=time.perf_counter() - t0, f=f, gnorm=np.abs(g).max()))
    else:
        conv = np.abs(g).max() <= gtol
    return FitResult(beta, f, float(np.abs(g).max()), it, bool(conv),
                     time.perf_counter() - t0, hist, nmv, f"fisher_{solver}")


# ------------------------------------------------------------------ L-BFGS
def lbfgs(X, y, lam=1e-3, offset=0.0, beta0=None, m=10, gtol=1e-3, maxit=2000):
    """Didactic L-BFGS: two-loop recursion + Armijo backtracking (Week 3).

    Keeps only the last m pairs (s_k = dbeta, y_k = dgrad); never forms a Hessian.
    """
    n, p = X.shape
    pen = _pen(p)
    beta = init_beta(X, y) if beta0 is None else beta0.copy()
    t0 = time.perf_counter()
    f, g, _ = obj_grad(beta, X, y, lam, pen, offset)
    S, Yv, hist, nev = [], [], [dict(iter=0, time=0.0, f=f, gnorm=np.abs(g).max())], 1
    conv, it = False, 0
    for it in range(1, maxit + 1):
        if np.abs(g).max() <= gtol:
            conv, it = True, it - 1
            break
        q = g.copy()
        alphas = []
        for s, yv in zip(reversed(S), reversed(Yv)):
            a = (s @ q) / (yv @ s)
            alphas.append(a)
            q -= a * yv
        gamma = (S[-1] @ Yv[-1]) / (Yv[-1] @ Yv[-1]) if S else 1.0 / max(np.linalg.norm(g), 1.0)
        r = gamma * q
        for (s, yv), a in zip(zip(S, Yv), reversed(alphas)):
            b = (yv @ r) / (yv @ s)
            r += s * (a - b)
        d = -r
        slope = g @ d
        if slope >= 0:                                       # safeguard: restart
            S, Yv, d = [], [], -g / max(np.linalg.norm(g), 1.0)
            slope = g @ d
        step = 1.0
        for _ in range(40):
            fn, gnew, _ = obj_grad(beta + step * d, X, y, lam, pen, offset)
            nev += 1
            if fn <= f + 1e-4 * step * slope:
                break
            step *= 0.5
        s, yv = step * d, gnew - g
        if s @ yv > 1e-10 * np.linalg.norm(s) * np.linalg.norm(yv):   # curvature condition
            S.append(s); Yv.append(yv)
            if len(S) > m:
                S.pop(0); Yv.pop(0)
        beta, f, g = beta + s, fn, gnew
        hist.append(dict(iter=it, time=time.perf_counter() - t0, f=f, gnorm=np.abs(g).max()))
    return FitResult(beta, f, float(np.abs(g).max()), it, bool(conv),
                     time.perf_counter() - t0, hist, 2 * nev, "lbfgs_own")


def lbfgs_scipy(X, y, lam=1e-3, offset=0.0, beta0=None, gtol=1e-3, maxit=2000):
    """Reference: SciPy's L-BFGS-B on the same objective (used to cross-check ours)."""
    n, p = X.shape
    pen = _pen(p)
    b0 = init_beta(X, y) if beta0 is None else beta0
    t0 = time.perf_counter()
    hist, cnt = [], [0]

    def fun(b):
        f, g, _ = obj_grad(b, X, y, lam, pen, offset)
        cnt[0] += 1
        hist.append(dict(iter=cnt[0], time=time.perf_counter() - t0, f=f, gnorm=np.abs(g).max()))
        return f, g

    res = sopt.minimize(fun, b0, jac=True, method="L-BFGS-B",
                        options=dict(maxiter=maxit, gtol=gtol, ftol=1e-15, maxcor=10))
    f, g, _ = obj_grad(res.x, X, y, lam, pen, offset)
    return FitResult(res.x, f, float(np.abs(g).max()), res.nit, bool(np.abs(g).max() <= gtol * 10),
                     time.perf_counter() - t0, hist, 2 * cnt[0], "lbfgs_scipy")


# ------------------------------------------------------------------ SGD
def sgd(X, y, lam=1e-3, offset=0.0, beta0=None, epochs=15, batch=2048, a0=0.2,
        kappa=0.75, tau=50.0, seed=0, average=True, max_step=0.3):
    """Mini-batch SGD with Robbins-Monro steps  a_t = a0 / (1 + t/tau)^kappa  (Week 11).

    * Robbins-Monro conditions: sum a_t = inf, sum a_t^2 < inf  need 0.5 < kappa <= 1.
    * Jacobi preconditioning (divide by the diagonal curvature at the start) puts the very
      differently-scaled columns (intercept vs one-hot) on a common footing.
    * Polyak-Ruppert averaging of the iterates reduces the final noise.
    * ``max_step`` caps the change of any coefficient in one update (a trust region). Without it
      the exponential link can blow up: a rare one-hot column that happens to appear several
      times in one mini-batch gets a step far too large and exp(eta) overflows.
    The full objective is evaluated once per epoch (not used by the algorithm itself).
    """
    n, p = X.shape
    pen = _pen(p)
    rng = np.random.default_rng(seed)
    beta = init_beta(X, y) if beta0 is None else beta0.copy()
    _, _, mu0 = obj_grad(beta, X, y, lam, pen, offset)
    curv = (X.multiply(X).T @ mu0) / n + lam / n * pen + 1e-8
    avg, navg, t = beta.copy(), 1, 0
    t0 = time.perf_counter()
    f, g, _ = obj_grad(beta, X, y, lam, pen, offset)
    hist = [dict(iter=0, time=0.0, f=f, gnorm=np.abs(g).max())]
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            Xb = X[idx]
            eta = np.clip(Xb @ beta + (offset if np.isscalar(offset) else offset[idx]), -ETA_CLIP, ETA_CLIP)
            gb = Xb.T @ (np.exp(eta) - y[idx]) / len(idx) + lam / n * pen * beta
            a = a0 / (1.0 + t / tau) ** kappa
            beta = beta - np.clip(a * gb / curv, -max_step, max_step)
            t += 1
            navg += 1
            avg += (beta - avg) / navg
        out = avg if average else beta
        f, g, _ = obj_grad(out, X, y, lam, pen, offset)
        hist.append(dict(iter=ep, time=time.perf_counter() - t0, f=f, gnorm=np.abs(g).max()))
    out = avg if average else beta
    f, g, _ = obj_grad(out, X, y, lam, pen, offset)
    return FitResult(out, f, float(np.abs(g).max()), epochs, False,
                     time.perf_counter() - t0, hist, 2 * epochs, "sgd")
