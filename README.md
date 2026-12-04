# Large-Scale Ride-Hailing Demand Forecasting via Poisson Regression, Low-Rank Methods, and State-Space Models

**Author:** Abdullah Salfi  |  MS Statistics with Data Science  |  Course: Computational Statistics

Ride-hailing platforms must predict how many ride requests arrive in every city zone every hour. The data is large, sparse and noisy. This project builds the whole computational pipeline from scratch (NumPy/SciPy) and studies **which algorithms scale**:

| Layer | Method | Course weeks |
|---|---|---|
| Model | Poisson regression, log link, ridge-penalised | 1, 2, 6 |
| Solvers | Fisher scoring / Newton (Cholesky **and** matrix-free preconditioned CG), L-BFGS (own + SciPy), SGD with Robbins-Monro steps | 2, 3, 4, 11 |
| Data structures | CSR sparse design matrices (>99% zeros) | 5 |
| Low rank | SVD, randomized SVD, **Poisson matrix factorisation by EM** | 2, 4 |
| Time dynamics | AR(1) state-space model, **Kalman filter, RTS smoother**, MLE of parameters | 8 (link), 10 |

All algorithms are validated by unit tests against independent references (finite differences, SciPy, exact Gaussian likelihood). **[docs/THEORY.md](docs/THEORY.md)** teaches all the maths and includes viva questions.

> **Data status - please read.** The numbers below come from a **simulated** city (60 zones, 10 weeks, 1.08 M trips) with the same zone-by-hour structure as NYC TLC data. The true rates and shock are known, so every method can be checked against the truth. The simulation is built from exactly rank-3 patterns plus an AR(1) shock, so these results show that the algorithms work and how they scale; they are **not** a claim about accuracy on real data. The loader for real NYC TLC files is included (see below); run it and replace the table with your real numbers.

## Results on simulated data

**Scalability (interaction model, 6 weeks per zone):** the dense solver's cost explodes; matrix-free Newton-CG does not.

| zones | rows | parameters p | Newton + Cholesky | Newton + CG | L-BFGS (SciPy) | peak memory Cholesky / CG |
|---|---|---|---|---|---|---|
| 25 | 25,200 | 792 | 0.13 s | 0.13 s | 0.62 s | 15 / 4 MB |
| 100 | 100,800 | 2,667 | 1.86 s | 0.50 s | 2.34 s | 172 / 14 MB |
| 200 | 201,600 | 5,167 | 10.83 s | 1.04 s | 6.47 s | 643 / 29 MB |

A dense design matrix for 200 zones would need 8.3 GB; the CSR version needs 10 MB. Randomized SVD of a 2000 x 3000 matrix: 0.075 s vs 6.4 s for the full SVD, same singular values.

**Iterations to optimum (interaction model, p = 1,667):** Newton 9, Newton-CG 17 (713 sparse products), L-BFGS 1,815, SGD never exact (relative objective error ~3e-4 after 15 passes).

**Out-of-sample forecast of a held-out week** (mean Poisson deviance, lower is better):

| model | deviance | city-total error |
|---|---|---|
| Oracle (true rates, best possible) | 1.037 | 3.3% |
| **Poisson MF (rank 3) + Kalman** | **1.071** | 5.1% |
| Poisson MF (rank 3) | 1.172 | 9.3% |
| GLM zone x hour + Kalman | 1.335 | 5.1% |
| GLM zone x hour | 1.436 | 9.3% |
| Seasonal naive (same hour last week) | 2.964 | 16.1% |
| GLM main effects only | 4.834 | 9.3% |

Full tables: [`results/results.md`](results/results.md), [`results/benchmarks.md`](results/benchmarks.md). Figures: `results/figures/`.

![solver convergence](results/figures/02_solver_convergence.png)
![scalability](results/figures/07_scalability.png)
![forecast comparison](results/figures/05_forecast_comparison.png)

## Repository layout

```
src/ridehail/
  data.py        simulator, NYC-TLC loader/aggregator, sparse design matrices
  glm.py         Poisson objective, Fisher scoring (Cholesky | CG), CG, L-BFGS, SGD
  lowrank.py     randomized SVD, Poisson matrix factorisation (EM)
  statespace.py  Kalman filter, RTS smoother, AR(1) MLE, forecast correction
tests/           16 correctness tests
experiments/     run_all.py (full study + figures), benchmarks.py (scalability)
docs/            THEORY.md (teaching guide), GITHUB_GUIDE.md, REPORT_OUTLINE.md
results/         generated tables, JSON and figures
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                  # 16 passed
python experiments/run_all.py                           # simulated study -> results/
python experiments/benchmarks.py                        # scalability     -> results/
```

## Running on the real NYC TLC data

1. Download two or more **consecutive monthly** Parquet files from the official [TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) (yellow taxi is the smallest; `fhvhv` = Uber/Lyft is much larger). You need at least 4 full weeks; 8-10 is better.
2. `pip install -e ".[tlc]"` (installs `pyarrow`).
3. ```bash
   python experiments/run_all.py --data tlc --kind yellow --out results_tlc \
       --files yellow_tripdata_2024-01.parquet yellow_tripdata_2024-02.parquet
   ```
   (`--kind fhvhv` for ride-hailing files.) The loader keeps zones with >= 500 trips, drops junk timestamps and aggregates to zone x hour. For very large files pass a row sample by calling `load_tlc(..., max_rows_per_file=2_000_000)` in Python.

The real-data loader is unit-tested on synthetic trip tables but **has not been run on actual TLC files in the environment where this repository was built** (no internet there). If a column name differs in a given year's file, adjust `load_tlc` in `data.py`.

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


## Limitations

- Simulated results are optimistic by construction (see Data status).
- The Kalman step treats log(actual/expected) as Gaussian; a particle filter would be exact for Poisson counts.
- No weather/holiday covariates, and zones are modelled independently apart from the shared shock (no spatial neighbour effects).

## License

MIT (see `LICENSE`).
