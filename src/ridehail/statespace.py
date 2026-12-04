"""Linear-Gaussian state-space models: Kalman filter, RTS smoother, MLE fitting.

State model for the city-wide demand shock (weather, events, disruptions):
    x_t = phi * x_{t-1} + w_t,       w_t ~ N(0, q)         (latent, AR(1))
    z_t = m + x_t + v_t,             v_t ~ N(0, R_t)       (observed log-ratio actual/expected)

The observation z_t is log((sum_z y_zt + .5) / (sum_z mu_zt + .5)). Because total counts are
approximately Poisson, Var(log ratio) ~ 1/(sum y) by the delta method, which gives a
*known, time-varying* R_t. We fit (phi, q, m) by maximising the innovations likelihood with
a quasi-Newton optimiser (Week 3). Kalman filtering = Gaussian message passing on a chain,
the same idea as forward-backward in an HMM (Weeks 8, 10).
"""
from __future__ import annotations

import numpy as np
import scipy.optimize as sopt


def kalman_filter(z, F, H, Q, R, x0, P0):
    """Scalar-observation Kalman filter with state dimension m.

    z: (T,) observations (NaN = missing);  F:(m,m);  H:(m,);  Q:(m,m);  R:(T,) variances.
    Returns dict with predicted (xp, Pp) and filtered (xf, Pf) moments, the innovations
    v_t = z_t - H xp_t, their variances S_t, and the log-likelihood.
    """
    T, m = len(z), len(x0)
    xp, xf = np.zeros((T, m)), np.zeros((T, m))
    Pp, Pf = np.zeros((T, m, m)), np.zeros((T, m, m))
    v, S = np.full(T, np.nan), np.full(T, np.nan)
    ll = 0.0
    x, P = x0.copy(), P0.copy()
    for t in range(T):
        if t > 0:
            x, P = F @ x, F @ P @ F.T + Q
        xp[t], Pp[t] = x, P
        if np.isnan(z[t]):
            xf[t], Pf[t] = x, P
            continue
        PH = P @ H
        S[t] = H @ PH + R[t]
        v[t] = z[t] - H @ x
        K = PH / S[t]
        x = x + K * v[t]
        P = P - np.outer(K, PH)
        P = 0.5 * (P + P.T)
        xf[t], Pf[t] = x, P
        ll += -0.5 * (np.log(2 * np.pi * S[t]) + v[t] ** 2 / S[t])
    return dict(xp=xp, Pp=Pp, xf=xf, Pf=Pf, v=v, S=S, loglik=ll)


def rts_smoother(kf, F):
    """Rauch-Tung-Striebel backward pass: E[x_t | z_{1:T}] and its covariance."""
    xf, Pf, xp, Pp = kf["xf"], kf["Pf"], kf["xp"], kf["Pp"]
    T = len(xf)
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(T - 2, -1, -1):
        J = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + J @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
    return xs, Ps


def _ar1_mats(phi, q):
    F = np.array([[phi]]); H = np.array([1.0]); Q = np.array([[q]])
    P0 = np.array([[q / max(1 - phi ** 2, 1e-8)]])
    return F, H, Q, P0


def ar1_negloglik(theta, z, R):
    phi, q, m = np.tanh(theta[0]), np.exp(theta[1]), theta[2]
    F, H, Q, P0 = _ar1_mats(phi, q)
    kf = kalman_filter(z - m, F, H, Q, R, np.zeros(1), P0)
    return -kf["loglik"]


def fit_ar1(z, R, theta0=None):
    """MLE of (phi, q, m) via L-BFGS-B on the innovations likelihood."""
    th0 = np.array([np.arctanh(0.9), np.log(0.01), np.nanmean(z)]) if theta0 is None else theta0
    res = sopt.minimize(ar1_negloglik, th0, args=(z, R), method="L-BFGS-B")
    phi, q, m = np.tanh(res.x[0]), float(np.exp(res.x[1])), float(res.x[2])
    return dict(phi=float(phi), q=q, m=m, loglik=-res.fun, success=bool(res.success))


def log_ratio_series(Y_obs, mu):
    """z_t and R_t from observed counts (Z,T) and model means (Z,T)."""
    sy, sm = Y_obs.sum(axis=0) + 0.5, mu.sum(axis=0) + 0.5
    return np.log(sy / sm), 1.0 / sy


def kalman_adjust(mu, Y, n_train_cols, params):
    """One-step-ahead demand correction.

    Runs the filter over the whole series but uses ONLY the predicted state xp[t], which
    depends on observations up to t-1 - exactly what an operator would know in real time.
    Returns the corrected means (Z,T), the filtered/smoothed shock estimates, and the filter.
    """
    z, R = log_ratio_series(Y, mu)
    F, H, Q, P0 = _ar1_mats(params["phi"], params["q"])
    kf = kalman_filter(z - params["m"], F, H, Q, R, np.zeros(1), P0)
    xs, _ = rts_smoother(kf, F)
    shock_pred = params["m"] + kf["xp"][:, 0]
    return mu * np.exp(shock_pred)[None, :], dict(pred=shock_pred, smooth=params["m"] + xs[:, 0],
                                                  filt=params["m"] + kf["xf"][:, 0], z=z, R=R)
