"""Low-rank structure of the zone x hour demand matrix.

1. randomized_svd : Halko-Martinsson-Tropp randomized range finder (Week 4)
2. poisson_mf     : Poisson matrix factorisation Y ~ Poisson(W H) fitted by EM (Weeks 2, 4)

Why Poisson MF is "EM": write y_zh = sum_k c_zhk with c_zhk ~ Poisson(W_zk H_kh) (hidden
sub-counts per latent pattern k). E-step: E[c_zhk | y] = y_zh * W_zk H_kh / (WH)_zh.
M-step: W_zk = sum_h E[c_zhk] / sum_h H_kh, H_kh = sum_z E[c_zhk] / sum_z W_zk.
These are exactly the Lee-Seung multiplicative updates for the KL divergence, and each
iteration can only increase the Poisson likelihood (EM monotonicity).
"""
from __future__ import annotations

import time

import numpy as np


def randomized_svd(A, rank, n_oversample=10, n_iter=2, seed=0):
    """Approximate top-`rank` SVD of A using a random sketch + power iterations.

    Cost O(m n (rank+p)) instead of O(m n min(m,n)) for a full SVD.
    """
    rng = np.random.default_rng(seed)
    m, n = A.shape
    k = min(rank + n_oversample, min(m, n))
    Q = np.linalg.qr(A @ rng.standard_normal((n, k)))[0]
    for _ in range(n_iter):                                   # power iterations sharpen the spectrum
        Q = np.linalg.qr(A.T @ Q)[0]
        Q = np.linalg.qr(A @ Q)[0]
    B = Q.T @ A                                               # small k x n matrix
    Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
    return (Q @ Ub)[:, :rank], s[:rank], Vt[:rank]


def poisson_mf(Y, rank, exposure=1.0, n_iter=300, seed=0, tol=1e-9):
    """Fit E[Y] = exposure * W @ H  (W:(Z,k)>=0, H:(k,168)>=0) by EM / multiplicative updates.

    Returns W, H (rates per unit exposure) and the history of the Poisson deviance.
    """
    rng = np.random.default_rng(seed)
    Z, C = Y.shape
    Y = Y.astype(float)
    W = rng.uniform(0.5, 1.5, (Z, rank)) * np.sqrt(Y.mean() / exposure / rank)
    H = rng.uniform(0.5, 1.5, (rank, C)) * np.sqrt(Y.mean() / exposure / rank)
    hist = []
    prev = np.inf
    for i in range(n_iter):
        R = Y / np.maximum(exposure * (W @ H), 1e-12)         # E-step ratio y / mu
        W *= (R @ H.T) / np.maximum(H.sum(axis=1)[None, :] * exposure, 1e-12) * exposure
        R = Y / np.maximum(exposure * (W @ H), 1e-12)
        H *= (W.T @ R) / np.maximum(W.sum(axis=0)[:, None] * exposure, 1e-12) * exposure
        mu = exposure * (W @ H)
        dev = _dev(Y, mu)
        hist.append(dev)
        if abs(prev - dev) < tol * max(1.0, abs(prev)):
            break
        prev = dev
    return W, H, hist


def _dev(Y, mu):
    mu = np.maximum(mu, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(Y > 0, Y * np.log(Y / mu), 0.0)
    return float(2 * np.sum(t - (Y - mu)))


def time_svd_methods(A, rank):
    """Wall-clock of full SVD vs randomized SVD and the error of the latter."""
    t = time.perf_counter(); U, s, Vt = np.linalg.svd(A, full_matrices=False)
    t_full = time.perf_counter() - t
    t = time.perf_counter(); Ur, sr, Vtr = randomized_svd(A, rank)
    t_rand = time.perf_counter() - t
    return dict(t_full=t_full, t_rand=t_rand, s_full=s[:rank], s_rand=sr,
                rel_err=float(np.linalg.norm(s[:rank] - sr) / np.linalg.norm(s[:rank])))
