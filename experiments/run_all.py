"""End-to-end experiment: data -> solvers -> low-rank -> state-space -> forecast comparison.

Usage
    python experiments/run_all.py                       # simulated data (works anywhere)
    python experiments/run_all.py --data tlc --files yellow_tripdata_2024-01.parquet \
           yellow_tripdata_2024-02.parquet --kind yellow --out results_tlc
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ridehail import (simulate_demand, load_tlc, build_design, fisher_scoring, lbfgs, lbfgs_scipy,
                      sgd, predict, poisson_deviance, poisson_mf, randomized_svd, fit_ar1,
                      kalman_adjust, HOURS_WEEK)

# colour-blind-safe palette (Okabe-Ito); text stays neutral
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7",
         sky="#56B4E9", grey="#6b6b6b")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "grid.linewidth": 0.6, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 130,
                     "lines.linewidth": 1.6})


def mats(data, beta, kind, ts_all):
    X, _ = build_design(data, ts_all, kind)
    return predict(beta, X).reshape(data.n_zones, len(ts_all))


def metrics(Y, mu):
    return dict(deviance=poisson_deviance(Y, mu), mae=float(np.mean(np.abs(Y - mu))),
                rmse=float(np.sqrt(np.mean((Y - mu) ** 2))),
                city_mape=float(np.mean(np.abs(Y.sum(0) - mu.sum(0)) / np.maximum(Y.sum(0), 1)) * 100))


def run_solver(name, X, y, lam, ref_f, **kw):
    fn = dict(fisher_cholesky=lambda: fisher_scoring(X, y, lam, solver="cholesky", **kw),
              fisher_cg=lambda: fisher_scoring(X, y, lam, solver="cg", **kw),
              lbfgs_own=lambda: lbfgs(X, y, lam, **kw),
              lbfgs_scipy=lambda: lbfgs_scipy(X, y, lam, **kw),
              sgd=lambda: sgd(X, y, lam, **kw))[name]
    r = fn()
    gap = max((r.f - ref_f) / abs(ref_f), 0.0)
    return r, dict(solver=name, iters=r.n_iter, seconds=round(r.seconds, 3), matvecs=r.n_matvec,
                   rel_gap=float(gap), gnorm=float(r.gnorm), converged=r.converged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sim", choices=["sim", "tlc"])
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--kind", default="yellow")
    ap.add_argument("--zones", type=int, default=60)
    ap.add_argument("--weeks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    R = {"data_source": a.data}

    # ------------------------------------------------------------ 1. data
    data = simulate_demand(a.zones, a.weeks, a.seed) if a.data == "sim" else load_tlc(a.files, a.kind)
    Z, T, W = data.n_zones, data.T, data.n_weeks
    R["data"] = dict(zones=Z, hours=T, weeks=W, cells=int(Z * T), zero_fraction=data.sparsity(),
                     total_trips=int(data.Y.sum()))
    print("data:", R["data"])
    all_ts = np.arange(T)
    test_ts = all_ts[(W - 1) * HOURS_WEEK:]
    val_ts = all_ts[(W - 2) * HOURS_WEEK:(W - 1) * HOURS_WEEK]
    tr_ts = all_ts[:(W - 2) * HOURS_WEEK]
    trval_ts = all_ts[:(W - 1) * HOURS_WEEK]

    # ------------------------------------------------------------ 2. solver comparison
    R["solvers"] = {}
    conv_hist = {}
    for kind in ("main", "rich"):
        X, y = build_design(data, tr_ts, kind)
        lam = 1.0
        ref, row0 = run_solver("fisher_cholesky", X, y, lam, 1.0, gtol=1e-4)
        ref_f = ref.f
        rows, hists = [], {}
        for name, kw in [("fisher_cholesky", dict(gtol=1e-3)), ("fisher_cg", dict(gtol=1e-3)),
                         ("lbfgs_own", dict(gtol=1e-3)), ("lbfgs_scipy", dict(gtol=1e-3)),
                         ("sgd", dict(epochs=15))]:
            r, row = run_solver(name, X, y, lam, ref_f, **kw)
            rows.append(row); hists[name] = r.history
            print(f"[{kind}] p={X.shape[1]:5d} {row}")
        R["solvers"][kind] = dict(n=int(X.shape[0]), p=int(X.shape[1]), nnz=int(X.nnz), rows=rows)
        conv_hist[kind] = (hists, ref_f)

    # ------------------------------------------------------------ 3. lambda / rank selection
    grid = [0.3, 3.0, 30.0, 300.0]
    sel = {}
    for kind in ("main", "rich"):
        X, y = build_design(data, tr_ts, kind)
        Xv, yv = build_design(data, val_ts, kind)
        best = None
        scores = {}
        b0 = None
        for lam in grid:
            r = fisher_scoring(X, y, lam, solver="cg", gtol=1e-2, beta0=b0)
            b0 = r.beta
            scores[lam] = poisson_deviance(yv, predict(r.beta, Xv))
        lam_star = min(scores, key=scores.get)
        sel[kind] = dict(lam=lam_star, val_deviance=scores)
    R["lambda_selection"] = {k: dict(lam=v["lam"], val_deviance={str(l): d for l, d in v["val_deviance"].items()})
                             for k, v in sel.items()}
    print("lambda:", {k: v["lam"] for k, v in sel.items()})

    def fold(ts):
        n_w = len(ts) // HOURS_WEEK
        Yb = data.Y[:, ts].reshape(Z, n_w, HOURS_WEEK)
        return Yb.sum(axis=1), n_w

    Ftr, nw_tr = fold(tr_ts)
    Fval = data.Y[:, val_ts]
    rank_scores = {}
    for k in range(1, 9):
        Wm, Hm, _ = poisson_mf(Ftr, k, exposure=nw_tr, n_iter=400, seed=0)
        rank_scores[k] = poisson_deviance(Fval, Wm @ Hm)
    k_star = min(rank_scores, key=rank_scores.get)
    R["rank_selection"] = dict(k=k_star, val_deviance={str(k): v for k, v in rank_scores.items()})
    print("rank:", k_star, {k: round(v, 3) for k, v in rank_scores.items()})

    # ------------------------------------------------------------ 4. final fits on train+val
    mu_all, params_n = {}, {}
    for kind in ("main", "rich"):
        X, y = build_design(data, trval_ts, kind)
        r = fisher_scoring(X, y, sel[kind]["lam"], solver="cg", gtol=1e-3)
        mu_all[f"GLM-{kind}"] = mats(data, r.beta, kind, all_ts)
        params_n[kind] = int(X.shape[1])
    Ftv, nw_tv = fold(trval_ts)
    Wm, Hm, hist_pmf = poisson_mf(Ftv, k_star, exposure=nw_tv, n_iter=600, seed=0)
    mu_all["PoissonMF"] = (Wm @ Hm)[:, data.how]
    R["n_params"] = dict(main=params_n["main"], rich=params_n["rich"], pmf=int(k_star * (Z + HOURS_WEEK)),
                         full_table=int(Z * HOURS_WEEK))

    # ------------------------------------------------------------ 5. Kalman correction
    R["kalman"] = {}
    kf_extra = {}
    for name in list(mu_all):
        mu = mu_all[name]
        from ridehail.statespace import log_ratio_series
        z, Rv = log_ratio_series(data.Y[:, trval_ts], mu[:, trval_ts])
        par = fit_ar1(z, Rv)
        adj, extra = kalman_adjust(mu, data.Y, len(trval_ts), par)
        mu_all[name + "+Kalman"] = adj
        R["kalman"][name] = par
        kf_extra[name] = extra
        print("kalman", name, {k: round(v, 4) if isinstance(v, float) else v for k, v in par.items()})

    # ------------------------------------------------------------ 6. forecast comparison (test week)
    Ytest = data.Y[:, test_ts]
    mu_all["SeasonalNaive"] = np.maximum(data.Y[:, test_ts - HOURS_WEEK], 0.1).astype(float)  # placed below
    table = {}
    for name, mu in mu_all.items():
        mt = mu if name == "SeasonalNaive" else mu[:, test_ts]
        table[name] = metrics(Ytest, mt)
    if "lam" in data.truth:
        table["Oracle(true rate)"] = metrics(Ytest, data.truth["lam"][:, test_ts])
    R["forecast_table"] = table
    for k, v in table.items():
        print(f"{k:22s} dev={v['deviance']:.4f} mae={v['mae']:.3f} rmse={v['rmse']:.3f} cityMAPE={v['city_mape']:.2f}%")

    if "shock" in data.truth:
        s = data.truth["shock"]
        sm = kf_extra["GLM-rich"]["smooth"]
        R["shock_recovery"] = dict(corr=float(np.corrcoef(s[trval_ts], sm[trval_ts])[0, 1]),
                                   true_phi=float(data.truth["shock_phi"]))
        print("shock recovery corr:", R["shock_recovery"])

    # ------------------------------------------------------------ 7. low-rank diagnostics
    A = np.log1p(data.Y[:, trval_ts].astype(float))
    A = A - A.mean(axis=1, keepdims=True)
    s_full = np.linalg.svd(A, compute_uv=False)
    _, s_r, _ = randomized_svd(A, 10)
    R["svd"] = dict(top10=s_full[:10].tolist(), rand_top10=s_r.tolist(),
                    energy_top3=float((s_full[:3] ** 2).sum() / (s_full ** 2).sum()))

    (out / "results.json").write_text(json.dumps(R, indent=2, default=float))
    write_markdown(R, out)

    # ------------------------------------------------------------ 8. figures
    figs = out / "figures"
    # (a) demand structure
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
    M = data.Y.reshape(Z, -1, HOURS_WEEK).mean(axis=1)
    order = np.argsort(-M.sum(1))
    im = ax[0].imshow(np.log1p(M[order]), aspect="auto", cmap="Blues", extent=[0, 168, Z, 0])
    ax[0].set_xlabel("hour of week (Mon 00:00 = 0)"); ax[0].set_ylabel("zone (busiest first)")
    ax[0].set_title("Mean pickups per zone-hour, log scale"); ax[0].grid(False)
    for d in range(1, 7): ax[0].axvline(24 * d, color="white", lw=0.5)
    fig.colorbar(im, ax=ax[0], label="log(1 + mean pickups)")
    tot = data.Y.sum(0)
    ax[1].plot(np.arange(2 * HOURS_WEEK), tot[:2 * HOURS_WEEK], color=C["blue"])
    ax[1].set_title("City total, first two weeks"); ax[1].set_xlabel("hour"); ax[1].set_ylabel("pickups / hour")
    fig.tight_layout(); fig.savefig(figs / "01_demand_structure.png"); plt.close(fig)

    # (b) solver convergence
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    cols = dict(fisher_cholesky=C["blue"], fisher_cg=C["green"], lbfgs_own=C["orange"],
                lbfgs_scipy=C["purple"], sgd=C["red"])
    for a_, kind in zip(ax, ("main", "rich")):
        hists, ref_f = conv_hist[kind]
        for name, h in hists.items():
            t = np.array([x["time"] for x in h]); g = np.maximum((np.array([x["f"] for x in h]) - ref_f) / abs(ref_f), 1e-16)
            a_.semilogy(np.maximum(t, 1e-3), g, label=name, color=cols[name], marker="o" if len(t) < 40 else None, ms=3)
        a_.set_xscale("log"); a_.set_xlabel("seconds"); a_.set_title(f"{kind} model: p = {R['solvers'][kind]['p']}")
    ax[0].set_ylabel("relative objective gap to optimum"); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "02_solver_convergence.png"); plt.close(fig)

    # (c) low rank
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    ax[0].semilogy(np.arange(1, 21), s_full[:20], "o-", color=C["blue"], ms=4, label="full SVD")
    ax[0].semilogy(np.arange(1, 11), s_r, "x", color=C["orange"], label="randomized SVD")
    ax[0].set_title("Singular values of log demand"); ax[0].set_xlabel("component"); ax[0].legend(frameon=False)
    ks = sorted(rank_scores)
    ax[1].plot(ks, [rank_scores[k] for k in ks], "o-", color=C["green"], ms=4)
    ax[1].axvline(k_star, color=C["grey"], ls="--"); ax[1].set_title("Poisson MF: validation deviance")
    ax[1].set_xlabel("rank k")
    ax[2].plot(np.arange(1, len(hist_pmf) + 1), np.array(hist_pmf) / hist_pmf[0], color=C["purple"])
    ax[2].set_title("EM iterations: deviance falls monotonically"); ax[2].set_xlabel("iteration")
    ax[2].set_ylabel("deviance / initial")
    fig.tight_layout(); fig.savefig(figs / "03_low_rank.png"); plt.close(fig)

    # (d) Kalman
    ex = kf_extra["GLM-rich"]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    rng_ = slice(0, 3 * HOURS_WEEK)
    ax.plot(ex["z"][rng_], color=C["sky"], lw=0.8, label="observed log(actual / expected)")
    ax.plot(ex["smooth"][rng_], color=C["blue"], label="Kalman smoothed shock")
    if "shock" in data.truth:
        ax.plot(data.truth["shock"][rng_], color=C["red"], ls="--", label="true shock (simulation)")
    ax.set_xlabel("hour"); ax.set_title("City-wide demand shock recovered by the Kalman smoother")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "04_kalman_shock.png"); plt.close(fig)

    # (e) forecast comparison
    names = [k for k in table if k != "Oracle(true rate)"]
    names = sorted(names, key=lambda k: table[k]["deviance"], reverse=True)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colr = [C["blue"] if "Kalman" in k else C["grey"] for k in names]
    ax.barh(names, [table[k]["deviance"] for k in names], color=colr, height=0.6)
    if "Oracle(true rate)" in table:
        ax.axvline(table["Oracle(true rate)"]["deviance"], color=C["red"], ls="--", label="oracle (true rate)")
        ax.legend(frameon=False)
    ax.set_xlabel("mean Poisson deviance on held-out week (lower is better)")
    ax.set_title("Out-of-sample accuracy  (blue = with Kalman correction)")
    fig.tight_layout(); fig.savefig(figs / "05_forecast_comparison.png"); plt.close(fig)

    # (f) test week
    best = min((k for k in table if k not in ("Oracle(true rate)", "SeasonalNaive")), key=lambda k: table[k]["deviance"])
    base_name = best.replace("+Kalman", "")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(Ytest.sum(0), color="#222222", lw=1.0, label="actual")
    ax.plot(mu_all[base_name][:, test_ts].sum(0), color=C["orange"], label=base_name)
    ax.plot(mu_all[base_name + "+Kalman"][:, test_ts].sum(0), color=C["blue"], label=base_name + "+Kalman")
    ax.set_title("Held-out week: city total pickups per hour"); ax.set_xlabel("hour of the test week")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(figs / "06_test_week.png"); plt.close(fig)
    print("done ->", out)


def write_markdown(R, out):
    L = [f"# Results ({'SIMULATED data' if R['data_source']=='sim' else 'NYC TLC data'})\n",
         f"Zones {R['data']['zones']}, hours {R['data']['hours']}, weeks {R['data']['weeks']}, "
         f"zero-count cells {R['data']['zero_fraction']:.1%}, total trips {R['data']['total_trips']:,}\n"]
    for kind, d in R["solvers"].items():
        L += [f"\n## Solver comparison - {kind} model (n={d['n']:,} rows, p={d['p']:,} columns, nnz={d['nnz']:,})\n",
              "| solver | iterations | seconds | X-products | rel. objective gap | converged |", "|---|---|---|---|---|---|"]
        for r in d["rows"]:
            L.append(f"| {r['solver']} | {r['iters']} | {r['seconds']} | {r['matvecs']} | {r['rel_gap']:.2e} | {r['converged']} |")
    L += ["\n## Held-out week forecast accuracy\n", "| model | deviance | MAE | RMSE | city-total MAPE % |", "|---|---|---|---|---|"]
    for k, v in sorted(R["forecast_table"].items(), key=lambda kv: kv[1]["deviance"]):
        L.append(f"| {k} | {v['deviance']:.4f} | {v['mae']:.3f} | {v['rmse']:.3f} | {v['city_mape']:.2f} |")
    (out / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
