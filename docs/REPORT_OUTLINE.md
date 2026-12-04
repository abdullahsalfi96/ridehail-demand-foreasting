# Report outline (about 12-15 pages)

1. **Introduction** - the demand-forecasting problem, why scale matters, objectives (3-4 bullets).
2. **Data** - NYC TLC description (and the simulator, if used); zone x hour matrix, sparsity, train/validation/test by time. Figure `01_demand_structure.png`.
3. **Statistical model** - Poisson regression, likelihood, gradient, Hessian, convexity, ridge. (THEORY sections 1-2, 7)
4. **Computational methods**
   4.1 Fisher scoring/Newton and IRLS (3)
   4.2 Cholesky vs preconditioned CG, sparse CSR storage (4)
   4.3 L-BFGS (5)   4.4 SGD, Robbins-Monro, step cap (6)
5. **Low-rank methods** - SVD, randomized SVD, Poisson MF by EM (8). Figure `03_low_rank.png`.
6. **State-space model** - Kalman filter, smoother, MLE (9). Figure `04_kalman_shock.png`.
7. **Experiments** - solver comparison table, scalability figure `07_scalability.png`, forecast table, figure `05_forecast_comparison.png`, `06_test_week.png`.
8. **Discussion** - which method to use when (small p: Newton+Cholesky; large sparse p: Newton+CG; data larger than memory: SGD); limitations (THEORY section 11).
9. **Conclusion and future work** - Bayesian/MCMC/VI, particle filter, spatial effects (THEORY section 12).
10. **References** - Nelder & Wedderburn (1972) GLMs; Nocedal & Wright, *Numerical Optimization*; Hestenes & Stiefel (1952) CG; Liu & Nocedal (1989) L-BFGS; Robbins & Monro (1951); Halko, Martinsson & Tropp (2011) randomized SVD; Lee & Seung (2001) NMF; Dempster, Laird & Rubin (1977) EM; Kalman (1960); Rauch, Tung & Striebel (1965); Durbin & Koopman, *Time Series Analysis by State Space Methods*; NYC TLC Trip Record Data.

**Presentation tip (10 slides):** problem -> data -> model -> three solver ideas (one slide each: Newton, CG, SGD) -> low rank -> Kalman -> results (scalability + accuracy) -> limitations/future work.
