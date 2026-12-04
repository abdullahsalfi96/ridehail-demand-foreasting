# Results (NYC TLC data)

Zones 136, hours 1344, weeks 8, zero-count cells 32.4%, total trips 5,503,500


## Solver comparison - main model (n=137,088 rows, p=303 columns, nnz=409,440)

| solver | iterations | seconds | X-products | rel. objective gap | converged |
|---|---|---|---|---|---|
| fisher_cholesky | 9 | 0.229 | 29 | 0.00e+00 | True |
| fisher_cg | 20 | 0.245 | 144 | 1.25e-16 | True |
| lbfgs_own | 2000 | 114.096 | 46122 | 0.00e+00 | False |
| lbfgs_scipy | 1234 | 6.884 | 2808 | 2.68e-14 | False |
| sgd | 15 | 0.475 | 30 | 1.82e-03 | False |

## Solver comparison - rich model (n=137,088 rows, p=3,567 columns, nnz=546,528)

| solver | iterations | seconds | X-products | rel. objective gap | converged |
|---|---|---|---|---|---|
| fisher_cholesky | 11 | 6.523 | 36 | 0.00e+00 | True |
| fisher_cg | 21 | 2.266 | 1793 | 3.18e-15 | True |
| lbfgs_own | 2000 | 13.613 | 4842 | 1.68e-09 | False |
| lbfgs_scipy | 2000 | 12.47 | 4508 | 8.12e-10 | False |
| sgd | 15 | 0.532 | 30 | 7.22e-04 | False |

## Held-out week forecast accuracy

| model | deviance | MAE | RMSE | city-total MAPE % |
|---|---|---|---|---|
| PoissonMF+Kalman | 2.2570 | 5.276 | 12.882 | 6.18 |
| PoissonMF | 2.5283 | 5.633 | 14.316 | 10.39 |
| GLM-rich+Kalman | 3.1912 | 6.561 | 18.137 | 6.18 |
| GLM-rich | 3.4628 | 6.865 | 19.159 | 10.40 |
| SeasonalNaive | 4.8444 | 7.815 | 19.882 | 17.60 |
| GLM-main+Kalman | 8.3809 | 10.588 | 29.750 | 6.18 |
| GLM-main | 8.6523 | 10.639 | 29.862 | 10.39 |
