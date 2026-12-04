# Results (SIMULATED data)

Zones 60, hours 1680, weeks 10, zero-count cells 10.6%, total trips 1,079,865


## Solver comparison - main model (n=80,640 rows, p=227 columns, nnz=240,096)

| solver | iterations | seconds | X-products | rel. objective gap | converged |
|---|---|---|---|---|---|
| fisher_cholesky | 8 | 0.152 | 26 | 0.00e+00 | True |
| fisher_cg | 11 | 0.069 | 87 | 1.45e-16 | True |
| lbfgs_own | 301 | 0.756 | 750 | 0.00e+00 | True |
| lbfgs_scipy | 273 | 0.691 | 626 | 9.58e-15 | True |
| sgd | 15 | 0.293 | 30 | 1.31e-03 | False |

## Solver comparison - rich model (n=80,640 rows, p=1,667 columns, nnz=320,736)

| solver | iterations | seconds | X-products | rel. objective gap | converged |
|---|---|---|---|---|---|
| fisher_cholesky | 9 | 1.254 | 29 | 0.00e+00 | True |
| fisher_cg | 17 | 0.518 | 661 | 4.68e-15 | True |
| lbfgs_own | 1928 | 6.555 | 4966 | 1.47e-14 | True |
| lbfgs_scipy | 1387 | 4.769 | 3122 | 3.51e-13 | False |
| sgd | 15 | 0.263 | 30 | 3.19e-04 | False |

## Held-out week forecast accuracy

| model | deviance | MAE | RMSE | city-total MAPE % |
|---|---|---|---|---|
| Oracle(true rate) | 1.0367 | 2.217 | 3.291 | 3.25 |
| PoissonMF+Kalman | 1.0714 | 2.279 | 3.419 | 5.10 |
| PoissonMF | 1.1724 | 2.449 | 3.847 | 9.31 |
| GLM-rich+Kalman | 1.3352 | 2.626 | 4.081 | 5.11 |
| GLM-rich | 1.4361 | 2.761 | 4.433 | 9.31 |
| SeasonalNaive | 2.9639 | 3.480 | 5.653 | 16.05 |
| GLM-main+Kalman | 4.7347 | 5.673 | 9.403 | 5.24 |
| GLM-main | 4.8337 | 5.720 | 9.519 | 9.32 |
