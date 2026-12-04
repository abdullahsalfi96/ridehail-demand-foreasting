"""Large-scale ride-hailing demand forecasting: Poisson GLM, low-rank methods, state-space models."""
from .data import DemandData, simulate_demand, aggregate_trips, load_tlc, build_design, HOURS_WEEK
from .glm import (fisher_scoring, lbfgs, lbfgs_scipy, sgd, cg, predict, poisson_deviance,
                  obj_grad, FitResult)
from .lowrank import randomized_svd, poisson_mf, time_svd_methods
from .statespace import (kalman_filter, rts_smoother, fit_ar1, kalman_adjust, log_ratio_series)

__version__ = "1.0.0"
