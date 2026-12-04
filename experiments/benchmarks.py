"""Scalability benchmark (Week 1 theme): how do time and memory grow with problem size?

We grow the number of zones Z (6 weeks of hourly data each). For the 'rich' model the number
of parameters is p = 25 Z + 167 and rows n = 1008 Z, so a dense Hessian costs O(p^2) memory and
O(p^3) time per Newton step while CG / L-BFGS only touch the sparse X.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing

import json
import time
import tracemalloc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ridehail import simulate_demand, build_design, fisher_scoring, lbfgs_scipy, sgd, time_svd_methods

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "axes.titleweight": "bold", "figure.dpi": 130})
COL = dict(chol="#0072B2", cg="#009E73", lbfgs="#E69F00", sgd="#D55E00")


def timed(fn):
    tracemalloc.start()
    t = time.perf_counter()
    r = fn()
    dt = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return r, dt, peak


def main(out="results"):
    out = Path(out); (out / "figures").mkdir(parents=True, exist_ok=True)
    rows = []
    for Z in (25, 50, 100, 150, 200):
        d = simulate_demand(Z, 6, seed=1)
        X, y = build_design(d, np.arange(d.T), "rich")
        lam = 3.0
        rc, tc, mc = timed(lambda: fisher_scoring(X, y, lam, solver="cholesky", gtol=1e-3))
        rg, tg, mg = timed(lambda: fisher_scoring(X, y, lam, solver="cg", gtol=1e-3))
        rl, tl, ml = timed(lambda: lbfgs_scipy(X, y, lam, gtol=1e-3))
        rs, ts, ms = timed(lambda: sgd(X, y, lam, epochs=10))
        row = dict(zones=Z, n=int(X.shape[0]), p=int(X.shape[1]),
                   chol_s=tc, chol_mb=mc, cg_s=tg, cg_mb=mg, lbfgs_s=tl, lbfgs_mb=ml, sgd_s=ts, sgd_mb=ms,
                   cg_gap=(rg.f - rc.f) / abs(rc.f), lbfgs_gap=(rl.f - rc.f) / abs(rc.f),
                   sgd_gap=(rs.f - rc.f) / abs(rc.f),
                   chol_iters=rc.n_iter, cg_iters=rg.n_iter, cg_xprod=rg.n_matvec, lbfgs_iters=rl.n_iter,
                   dense_H_mb=X.shape[1] ** 2 * 8 / 1e6,
                   X_dense_mb=X.shape[0] * X.shape[1] * 8 / 1e6, X_sparse_mb=(X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    # randomized SVD scaling
    rng = np.random.default_rng(0)
    svd_rows = []
    for m, n in ((500, 700), (1000, 1500), (2000, 3000)):
        A = rng.normal(size=(m, 8)) @ rng.normal(size=(8, n)) + 0.05 * rng.normal(size=(m, n))
        r = time_svd_methods(A, 8)
        svd_rows.append(dict(m=m, n=n, full_s=r["t_full"], rand_s=r["t_rand"], rel_err=r["rel_err"]))
        print(svd_rows[-1], flush=True)
    json.dump(dict(glm=rows, svd=svd_rows), open(out / "benchmarks.json", "w"), indent=2, default=float)

    # md table
    L = ["# Scalability benchmark (simulated data, 'rich' model, 6 weeks/zone)\n",
         "| zones | rows n | params p | Cholesky s | CG s | L-BFGS s | SGD s | Cholesky MB | CG MB | L-BFGS MB | dense X would be (MB) | sparse X (MB) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['zones']} | {r['n']:,} | {r['p']:,} | {r['chol_s']:.2f} | {r['cg_s']:.2f} | {r['lbfgs_s']:.2f} | {r['sgd_s']:.2f} | "
                 f"{r['chol_mb']:.0f} | {r['cg_mb']:.0f} | {r['lbfgs_mb']:.0f} | {r['X_dense_mb']:.0f} | {r['X_sparse_mb']:.1f} |")
    L += ["", "| matrix | full SVD s | randomized SVD s | rel. error top-8 singular values |", "|---|---|---|---|"]
    for r in svd_rows:
        L.append(f"| {r['m']}x{r['n']} | {r['full_s']:.3f} | {r['rand_s']:.3f} | {r['rel_err']:.1e} |")
    (out / "benchmarks.md").write_text("\n".join(L) + "\n")

    p = np.array([r["p"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, lab, c in (("chol", "Fisher + Cholesky", "chol"), ("cg", "Fisher + CG (matrix-free)", "cg"),
                        ("lbfgs", "L-BFGS", "lbfgs"), ("sgd", "SGD (10 epochs)", "sgd")):
        ax[0].loglog(p, [r[f"{key}_s"] for r in rows], "o-", color=COL[c], label=lab, ms=4)
        ax[1].loglog(p, [r[f"{key}_mb"] for r in rows], "o-", color=COL[c], label=lab, ms=4)
    ax[0].set_xlabel("number of parameters p"); ax[0].set_ylabel("seconds"); ax[0].set_title("Time to fit")
    ax[1].set_xlabel("number of parameters p"); ax[1].set_ylabel("peak Python memory (MB)"); ax[1].set_title("Peak memory")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figures" / "07_scalability.png"); plt.close(fig)


if __name__ == "__main__":
    main()
