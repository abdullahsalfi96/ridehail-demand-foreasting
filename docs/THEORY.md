# Theory guide: everything behind the code



## 0. The problem in one paragraph

A ride-hailing platform (Uber, Careem, inDrive) wants to know, for every city zone and every hour, **how many ride requests will arrive**. Too few drivers in a zone means long waits and lost customers; too many means idle drivers. The data is a table of counts, $Y_{z,t}$ = pickups in zone $z$ during hour $t$. It is *large* (hundreds of zones x thousands of hours), *sparse* (many zone-hours have zero trips), and *noisy* (counts, plus city-wide shocks like rain). The computational questions are: **how do we fit these models fast and with little memory, and how do we exploit structure (sparsity, low rank, time dependence)?**

---

## 1. Why a Poisson model? (Week 1)

Counts of independent rare arrivals in a fixed window are Poisson: $P(Y=y)=\frac{\mu^y e^{-\mu}}{y!}$, with mean = variance = $\mu$. A Gaussian/least-squares model is wrong for small counts: it predicts negative demand and treats a miss of 3 rides the same in a quiet zone (mean 1) and a busy one (mean 100). Poisson handles both properly.

We model $\mu_i=\exp(x_i^\top\beta)$ (log link). The exponential keeps $\mu>0$ and makes effects **multiplicative**: "Friday 11 pm in zone 7 is 2.3x a typical hour" is a sum on the log scale.

**Numerical issue to remember:** $\exp(\eta)$ overflows for large $\eta$. We clip $\eta\in[-30,30]$ (`ETA_CLIP` in `glm.py`). This is a "numerical issues in statistical computing" example (Week 1).

---

## 2. The likelihood, gradient and Hessian (Weeks 2, 6) - `glm.py: obj_grad`

Log-likelihood (dropping the constant $-\log y!$):

$$\ell(\beta)=\sum_i \big(y_i\eta_i-\mu_i\big),\qquad \eta_i=x_i^\top\beta,\ \mu_i=e^{\eta_i}.$$

We minimise the **penalised negative log-likelihood**

$$f(\beta)=\sum_i(\mu_i-y_i\eta_i)+\tfrac{\lambda}{2}\|\beta_{-0}\|^2 .$$

Differentiate:

$$\nabla f=X^\top(\mu-y)+\lambda\,\mathrm{pen}\odot\beta,\qquad 
\nabla^2 f=X^\top\mathrm{diag}(\mu)X+\lambda\,\mathrm{diag}(\mathrm{pen}).$$

(`pen` is 1 for every coefficient except the intercept.)

**Convexity (Week 6).** $X^\top \mathrm{diag}(\mu)X\succeq0$ because $\mu>0$, so $f$ is convex; the ridge term adds $\lambda I$, making the Hessian **positive definite**, so $f$ is *strictly* convex with a **unique** minimiser. Without the ridge, our one-hot columns are collinear (zone + hour + interaction columns sum to the same thing) and the Hessian is singular; ridge fixes that and also prevents over-fitting. **KKT:** for an unconstrained convex problem the KKT condition is simply $\nabla f(\beta^\star)=0$; that is what every solver below checks through the gradient norm.

**Test:** `test_gradient_matches_finite_differences` compares our gradient to $(f(\beta+h e_j)-f(\beta-h e_j))/2h$. Always do this when you code a gradient.

---

## 3. Newton-Raphson = Fisher scoring = IRLS (Week 2) - `fisher_scoring`

Newton step: $\beta\leftarrow\beta-[\nabla^2 f]^{-1}\nabla f$.

**Fisher scoring** replaces the Hessian by its *expectation* (the Fisher information). For the **canonical link** (log link for Poisson) the observed and expected information are identical, because $\nabla^2 f$ does not contain $y$. So Newton and Fisher scoring are literally the same algorithm here.

**IRLS view.** The step equals a weighted least squares problem with weights $w_i=\mu_i$ and working response $z_i=\eta_i+(y_i-\mu_i)/\mu_i$:
$\beta_{new}=(X^\top W X+\lambda I)^{-1}X^\top W z$. Each iteration re-weights and re-solves, hence "iteratively re-weighted least squares."

**Convergence:** near the optimum Newton converges **quadratically** (error roughly squares each step). In our runs it needs **8-9 iterations** whatever the problem size (see results). Far from the optimum Newton can overshoot, so we add an **Armijo backtracking line search**: halve the step until $f(\beta+sd)\le f(\beta)+10^{-4}s\,\nabla f^\top d$.

---

## 4. The linear solve inside Newton: direct vs iterative (Weeks 3, 4, 5)

Each Newton step needs $d=-H^{-1}g$ with $H=X^\top WX+\lambda I$ ($p\times p$).

### 4a. Cholesky (Week 4) - `solver="cholesky"`
$H$ is symmetric positive definite, so $H=LL^\top$ (Cholesky) and we solve two triangular systems. Cost: forming $H$ is cheap because $X$ is sparse, but $H$ is **dense** $p\times p$; factorising costs $\approx p^3/3$ flops and $8p^2$ bytes. With $p=5{,}167$ (200 zones, interaction model) that is 214 MB for $H$ and 10.8 s per fit in our benchmark.

### 4b. Conjugate gradients (Week 3) - `cg`, `solver="cg"`
CG solves $Hd=b$ using **only matrix-vector products** $v\mapsto Hv$. And we never form $H$:

$$Hv = X^\top\big(\mu\odot(Xv)\big)+\lambda\,\mathrm{pen}\odot v ,$$

two sparse products. Memory $O(\mathrm{nnz}(X)+p)$.

*Why CG works:* it minimises $\tfrac12 d^\top Hd-b^\top d$ over the Krylov space $\mathrm{span}\{b,Hb,H^2b,\dots\}$, with search directions that are $H$-conjugate. In exact arithmetic it finishes in $\le p$ steps; in practice the error shrinks like $\big(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^k$, where $\kappa$ is the condition number of $H$. **Preconditioning** replaces $H$ by $M^{-1}H$ with $\kappa$ smaller. We use the **Jacobi (diagonal)** preconditioner $M=\mathrm{diag}(H)$, computed cheaply as `X.multiply(X).T @ mu`. It matters because one-hot columns have very different scales (the intercept column has curvature $\sum\mu$, a rare interaction column has a tiny one).

*Inexact Newton:* we do not need an exact solve while far from the optimum. We stop CG at relative residual $\min(0.5,\sqrt{\|g\|})$ (a forcing sequence), which keeps the fast local convergence of Newton but saves most of the work.

### 4c. Result
For the largest problem CG-Newton is **~10x faster and uses ~20x less memory** than Cholesky-Newton (see `results/benchmarks.md`), and the gap grows with $p$: direct is $O(p^3)$ time/$O(p^2)$ memory; CG is roughly $O(\mathrm{nnz}\cdot k)$ time/$O(\mathrm{nnz})$ memory.

### 4d. Sparse storage (Week 5)
Each row of $X$ has 3-4 non-zeros out of up to 5,167 columns. We store $X$ in **CSR** (compressed sparse row): three arrays `data`, `indices`, `indptr`. Dense $X$ for 200 zones would be **8.3 GB**; CSR is **10 MB**. Products $Xv$ and $X^\top u$ cost $O(\mathrm{nnz})$ instead of $O(np)$.

**Kronecker structure.** The interaction block "zone x hour-of-day" is a Kronecker-type design: each row is the outer product of a zone indicator and an hour-of-day indicator. That is why every row stays sparse; for a full tensor model $X=A\otimes B$ one can use $(A\otimes B)\mathrm{vec}(V)=\mathrm{vec}(BVA^\top)$ to avoid ever forming the product. *(Mentioned as an extension; the code uses the explicit sparse form.)*

---

## 5. Quasi-Newton: L-BFGS (Week 3) - `lbfgs`, `lbfgs_scipy`

Newton needs $H$ (or CG with many products). **BFGS** builds an approximation to $H^{-1}$ from the history of steps $s_k=\beta_{k+1}-\beta_k$ and gradient changes $y_k=g_{k+1}-g_k$, satisfying the **secant equation** $H^{-1}_{k+1}y_k=s_k$. **L-BFGS** keeps only the last $m=10$ pairs and applies the inverse-Hessian approximation by the **two-loop recursion** (`lbfgs` in `glm.py`), costing $O(mp)$ per iteration. We skip an update unless the **curvature condition** $s_k^\top y_k>0$ holds, which keeps the approximation positive definite.

*Trade-off seen in the results:* L-BFGS iterations are cheap but there are **hundreds to thousands** of them (1,815 for the interaction model) versus 9 for Newton, because it only has *superlinear*, not quadratic, convergence and ignores the very ill-conditioned parts of $H$ that the Jacobi-preconditioned CG handles well.

Our own `lbfgs` is checked against SciPy's `L-BFGS-B` in the tests; both reach the same optimum (objective gap $\sim10^{-13}$). SciPy's routine reports `converged=False` in our table only because it stops on its own function-value tolerance (`ftol`), not on our gradient tolerance; its solution is already at the optimum.

---

## 6. Stochastic gradient descent and Robbins-Monro (Week 11) - `sgd`

When $n$ is enormous even one pass over the data per iteration is costly. SGD uses a random mini-batch $B$:

$$\beta_{t+1}=\beta_t-a_t\,\widehat g_t,\qquad \widehat g_t=\tfrac1{|B|}\sum_{i\in B}(\mu_i-y_i)x_i+\tfrac{\lambda}{n}\mathrm{pen}\odot\beta_t .$$

$\widehat g_t$ is an **unbiased** estimate of the full gradient. The **Robbins-Monro conditions** $\sum a_t=\infty$ and $\sum a_t^2<\infty$ guarantee convergence; the schedule $a_t=a_0(1+t/\tau)^{-\kappa}$ satisfies them when $\tfrac12<\kappa\le1$. We use $\kappa=0.75$.

Three practical ingredients (all in `sgd`):
1. **Diagonal (Jacobi) scaling** of the step so very different columns learn at comparable rates.
2. **Polyak-Ruppert averaging**: report the running average of the iterates; this reduces the final noise and is asymptotically optimal.
3. **Step cap (trust region)** `max_step=0.3`. *This is a real lesson from this project:* without it, SGD **diverged** on the interaction model, because a rare one-hot column that appears several times in one mini-batch receives a step too large and $e^{\eta}$ explodes. The regression test `test_sgd_stable_on_sparse_rich_design` locks the fix in.

*Result:* SGD is the cheapest per pass and reaches ~$10^{-3}$-$10^{-4}$ relative objective error in a few epochs, but never gets to $10^{-12}$ like Newton. Use it when the data does not fit in memory and rough accuracy is enough.

---

## 7. Choosing $\lambda$ and validation design

We split time (never randomly - that would leak the future): weeks 1-8 train, week 9 validation, week 10 test. $\lambda\in\{0.3,3,30,300\}$ is chosen by **validation deviance** using warm starts (each fit starts from the previous solution - cheap with Newton-CG). The final model is refitted on weeks 1-9 and scored once on week 10.

**Poisson deviance** $D=2\,\mathrm{mean}\big[y\log(y/\mu)-(y-\mu)\big]$ is the proper loss for counts: 0 is perfect, and a model with the true rates still has $D>0$ because of irreducible Poisson noise. That is why we report an **oracle** line (true rates) in the simulation: it is the best possible score.

---

## 8. Low-rank structure (Weeks 2, 4)

### 8a. SVD and Eckart-Young (Week 4)
Take the zone x time matrix $A$ (log demand, row-centred). $A=U\Sigma V^\top$. **Eckart-Young:** the best rank-$k$ approximation in Frobenius/spectral norm is the truncated SVD $U_k\Sigma_kV_k^\top$. A sharp drop in singular values (fig `03_low_rank.png`) means demand is driven by a few city-wide patterns (commuter, nightlife, midday) combined differently in each zone.

### 8b. Randomized SVD - `randomized_svd`
A full SVD of an $m\times n$ matrix costs $O(mn\min(m,n))$. The randomized algorithm (Halko-Martinsson-Tropp):
1. Sketch: $Y=A\Omega$, $\Omega$ a random $n\times(k+p)$ Gaussian matrix; $Q=\mathrm{qr}(Y)$ spans (nearly) the top range of $A$.
2. Power iterations $Q\leftarrow\mathrm{qr}(A(\mathrm{qr}(A^\top Q)))$ sharpen the spectrum.
3. SVD of the small matrix $B=Q^\top A$.
Cost $O(mn(k+p))$. On a 2000x3000 matrix: **6.4 s -> 0.075 s (85x faster)** with singular-value error $\sim10^{-15}$ (`results/benchmarks.md`).

### 8c. Poisson matrix factorisation fitted by EM - `poisson_mf`
Fold the data into the zone x hour-of-week table $F_{z,h}$ (sum over training weeks). Model $F_{z,h}\sim\mathrm{Poisson}\big(n_w\,(WH)_{z,h}\big)$ with $W\ge0$ ($Z\times k$), $H\ge0$ ($k\times168$). Parameters: $k(Z+168)$ instead of $168Z$.

**This is EM.** Write $F_{zh}=\sum_k C_{zhk}$ with hidden $C_{zhk}\sim\mathrm{Poisson}(n_wW_{zk}H_{kh})$ (how many of the rides came from pattern $k$).
- **E-step:** $E[C_{zhk}\mid F]=F_{zh}\,\dfrac{W_{zk}H_{kh}}{(WH)_{zh}}$ (a Poisson split is Binomial/multinomial given the total).
- **M-step:** $W_{zk}=\dfrac{\sum_hE[C_{zhk}]}{n_w\sum_hH_{kh}}$, $\ H_{kh}=\dfrac{\sum_zE[C_{zhk}]}{n_w\sum_zW_{zk}}$.

Substituting the E-step into the M-step gives the **multiplicative updates** coded in `poisson_mf` (identical to Lee-Seung updates for KL divergence). **EM guarantee:** the likelihood never decreases - proven by Jensen's inequality, and checked in `test_poisson_mf_is_monotone_em` (and figure `03_low_rank.png`, right panel).

Rank selection by validation deviance picks $k=3$, exactly the number of true patterns in the simulation; beyond 3 the score is flat/slightly worse (over-fitting).

---

## 9. State-space models and the Kalman filter (Week 10) - `statespace.py`

Weather, events and disruptions move demand in **all** zones together and persist for hours. A static model cannot see that. We model the city-wide log-multiplier as a latent AR(1):

$$x_t=\phi x_{t-1}+w_t,\ w_t\sim N(0,q)\qquad z_t=m+x_t+v_t,\ v_t\sim N(0,R_t),$$

where $z_t=\log\frac{\sum_zY_{zt}+0.5}{\sum_z\hat\mu_{zt}+0.5}$ (observed/expected total demand in hour $t$). Since the total is Poisson, the delta method gives $\mathrm{Var}(z_t)\approx1/\sum_zY_{zt}$, so $R_t$ is **known** and time-varying (busy hours are measured more precisely).

**Kalman filter = recursive Bayes for Gaussians.** With $x_{t-1}\mid z_{1:t-1}\sim N(\hat x,P)$:
- *Predict:* $x_t^-=\phi\hat x$, $P_t^-=\phi^2P+q$.
- *Update:* innovation $v_t=z_t-m-x_t^-$, $S_t=P_t^-+R_t$, gain $K_t=P_t^-/S_t$, then $\hat x_t=x_t^-+K_tv_t$, $P_t=(1-K_t)P_t^-$.

The gain automatically trusts the data more when $R_t$ is small and the model more when it is large.

**Likelihood.** The innovations are independent Gaussians, so $\log L=-\tfrac12\sum_t\big[\log(2\pi S_t)+v_t^2/S_t\big]$ (a "prediction error decomposition"). `test_kalman_loglik_matches_exact_gaussian` verifies this equals the exact multivariate-normal log-density.

**Parameter estimation.** We maximise $\log L(\phi,q,m)$ with L-BFGS-B, reparametrising $\phi=\tanh a$ (so $|\phi|<1$) and $q=e^{b}$ (so $q>0$). Estimates in our run: $\hat\phi=0.978$ vs true 0.97.

**RTS smoother.** A backward pass gives $E[x_t\mid z_{1:T}]$ using *all* data; used for analysis (fig `04_kalman_shock.png`: correlation 0.979 with the true shock). **Forecasting uses only the predicted state** $x_t^-$, which depends on data up to $t-1$, exactly what an operator knows in real time.

**Link to Week 8.** Forward-backward in an HMM and the Kalman filter + RTS smoother are the same message-passing idea on a chain; the HMM has discrete states (sums), the Kalman filter has Gaussian states (closed-form integrals).

---

## 10. How the pieces fit

```
trip records -> zone x hour counts Y (sparse-ish)
      |
      +--> sparse design matrix X (CSR) ---------> Poisson GLM  [Fisher/Newton + Cholesky|CG, L-BFGS, SGD]
      |                                                   |
      +--> fold to zone x hour-of-week table ---> Poisson MF (EM) / SVD / randomized SVD   (low rank)
                                                          |
                          expected demand mu[z,t] --------+
                                      |
              log(actual/expected) city series -> Kalman filter (AR(1)) -> real-time correction
```

---

## 11. Reading the simulated results (honestly)

| Finding | Evidence |
|---|---|
| Newton is far fewer iterations than L-BFGS | 9 vs 1,815 (interaction model) |
| Matrix-free Newton-CG scales; dense Cholesky does not | 1.0 s / 29 MB vs 10.8 s / 643 MB at p = 5,167 |
| Low rank beats a bigger model out-of-sample | Poisson MF deviance 1.17 vs 1.44 (interaction GLM), oracle 1.04 |
| Kalman correction helps | City-total MAPE 9.3% -> 5.1%; deviance -7% |
| A static seasonal model with no zone x hour term is weak | main-effects GLM deviance 4.83 |

**Caveats you must state in your report:**
1. These numbers come from **simulated** data whose true structure is exactly rank-3 + an AR(1) shock, so the methods are well matched to it. They demonstrate the algorithms; they do not predict the accuracy on real TLC data. Re-run on real files (README) and report those numbers.
2. Wall-clock times are from a 2-core machine and will differ on yours; the **ratios and growth rates** are what to quote.
3. The Gaussian approximation in the Kalman step (log-ratio with delta-method variance) is an approximation for the Poisson counts; a particle filter (Week 15) would remove it.
4. Course weeks not used directly: 7 (interior point), 9 (exam), 12-13 (integration/Monte Carlo), 14 (MCMC), 15 (particle filter), 16 (VI). See "Extensions".

## 12. Optional extensions (if time allows)

- **Week 14/16:** Bayesian Poisson regression with a Laplace approximation (the Newton Hessian at the optimum gives the posterior covariance), then HMC or variational inference for the zone effects.
- **Week 15:** replace the Gaussian Kalman step with a particle filter on the latent shock using the exact Poisson likelihood.
- **Week 5:** exploit the Kronecker structure of the hour x zone design with `vec(BVA')`.
- **Week 7:** a non-negativity-constrained fit via projected gradients.

## 13. Viva questions with short answers

1. **Why is Fisher scoring the same as Newton here?** Canonical (log) link: the Hessian does not depend on $y$, so observed = expected information.
2. **Why is the problem convex and the solution unique?** $X^\top WX\succeq0$ and $\lambda I\succ0$, so the Hessian is positive definite.
3. **Why CG instead of Cholesky?** Cholesky forms a dense $p\times p$ matrix ($O(p^2)$ memory, $O(p^3)$ time); CG needs only sparse products with $X$.
4. **What does the preconditioner do?** Rescales by $\mathrm{diag}(H)$ to reduce the condition number, hence the CG iteration count.
5. **Why is L-BFGS slower in iterations than Newton?** It only approximates curvature from 10 past steps: superlinear, not quadratic, convergence.
6. **State the Robbins-Monro conditions.** $\sum a_t=\infty$, $\sum a_t^2<\infty$.
7. **Why did SGD diverge without a step cap?** Rare columns in one mini-batch get a huge step; $\exp$ amplifies it.
8. **Why is Poisson MF an EM algorithm?** Hidden pattern-wise sub-counts; E-step splits each count by posterior share, M-step re-estimates $W,H$; likelihood is monotone.
9. **What does randomized SVD trade?** A tiny approximation error for an $O(mn(k+p))$ cost.
10. **Why a time-based split?** Random splits leak future information into training.
11. **What is $R_t$ and why is it known?** Observation variance $\approx1/\sum y$ by the delta method for Poisson totals.
12. **How do you know your Kalman filter is right?** Its log-likelihood equals the exact Gaussian likelihood in a unit test, and it recovers the true shock (corr 0.98) in simulation.
