"""Data layer: demand tables, simulator, NYC-TLC aggregation and sparse design matrices.

Everything downstream works on a ``DemandData`` object:
    Y    : (n_zones, T) integer matrix of pickups per zone per hour
    how  : (T,) hour-of-week index 0..167 (Monday 00:00 = 0)
The simulator and the real-TLC loader both produce this same object, so the
statistical code never needs to know where the data came from.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

HOURS_WEEK = 168


@dataclass
class DemandData:
    Y: np.ndarray                      # (Z, T) counts
    how: np.ndarray                    # (T,) hour-of-week 0..167
    zone_ids: np.ndarray               # (Z,)
    truth: dict = field(default_factory=dict)   # only filled for simulated data

    @property
    def n_zones(self) -> int:
        return self.Y.shape[0]

    @property
    def T(self) -> int:
        return self.Y.shape[1]

    @property
    def n_weeks(self) -> int:
        return self.T // HOURS_WEEK

    def sparsity(self) -> float:
        """Fraction of zone-hour cells that are exactly zero."""
        return float((self.Y == 0).mean())


# --------------------------------------------------------------------------
# 1. Simulator (used when real data is unavailable, and for validation)
# --------------------------------------------------------------------------
def _bump(h, centre, width):
    d = np.abs(h - centre)
    d = np.minimum(d, 24 - d)                      # circular distance on a 24h clock
    return np.exp(-0.5 * (d / width) ** 2)


def simulate_demand(n_zones=60, n_weeks=10, seed=0, mean_rides=6.0,
                    shock_phi=0.97, shock_sd=0.15) -> DemandData:
    """Simulate hourly pickups with the structure real ride-hailing data has.

    lambda[z,t] = scale_z * M[z, how(t)] * exp(sens_z * s_t)
      * M = W @ P : rank-3 mixture of daily/weekly profiles (commuter, nightlife, midday)
      * s_t       : city-wide AR(1) shock (weather, events) -> target of the Kalman filter
      * y ~ Poisson(lambda)
    Because we know lambda and s_t we can *verify* every method against the truth.
    """
    rng = np.random.default_rng(seed)
    T = n_weeks * HOURS_WEEK
    t = np.arange(T)
    how = t % HOURS_WEEK
    hh = np.arange(24)

    shapes = [_bump(hh, 8, 1.5) + _bump(hh, 18, 2.0),            # commuter
              _bump(hh, 23, 2.5) + 0.5 * _bump(hh, 1, 2.0),      # nightlife
              _bump(hh, 13, 3.0)]                                # midday / shopping
    day_w = np.array([[1, 1, 1, 1, 1, .35, .30],                 # Mon..Sun weights
                      [.4, .4, .5, .6, 1.2, 1.6, .9],
                      [.7, .7, .7, .7, .8, 1.2, 1.2]])
    P = np.zeros((3, HOURS_WEEK))
    for k in range(3):
        for d in range(7):
            P[k, d * 24:(d + 1) * 24] = shapes[k] * day_w[k, d]
    P += 0.05

    W = rng.dirichlet([0.4, 0.4, 0.4], size=n_zones)            # zone "personalities"
    M = W @ P
    M /= M.mean(axis=1, keepdims=True)
    scale = np.exp(rng.normal(np.log(mean_rides), 1.0, n_zones))  # some zones are very quiet
    sens = rng.uniform(0.8, 1.2, n_zones)

    sd_stat = shock_sd
    s = np.zeros(T)
    s[0] = rng.normal(0, sd_stat)
    inn = sd_stat * np.sqrt(1 - shock_phi ** 2)
    for i in range(1, T):
        s[i] = shock_phi * s[i - 1] + rng.normal(0, inn)

    lam = scale[:, None] * M[:, how] * np.exp(sens[:, None] * s[None, :])
    Y = rng.poisson(lam).astype(np.int32)
    return DemandData(Y=Y, how=how, zone_ids=np.arange(n_zones),
                      truth=dict(lam=lam, shock=s, W=W, P=P, scale=scale, shock_phi=shock_phi))


# --------------------------------------------------------------------------
# 2. Real NYC-TLC data
# --------------------------------------------------------------------------
def aggregate_trips(df: pd.DataFrame, time_col: str, zone_col: str,
                    min_zone_trips: int = 500, max_span_days: int = 120) -> DemandData:
    """Turn a trip table (one row per trip) into a zone x hour count matrix.

    * floors each pickup time to the hour and counts trips per (zone, hour)
    * keeps zones with at least ``min_zone_trips`` trips (drops near-empty zones)
    * fills hours with no trips with 0 (this is why the matrix is sparse)
    * trims to whole weeks starting on a Monday so ``how`` lines up cleanly
    * drops junk timestamps: real TLC files contain a few trips dated e.g. 2002 or 2098, so
      only trips within +-max_span_days/2 of the median pickup time are kept
    """
    ts = pd.to_datetime(df[time_col]).dt.floor("h")
    centre = ts.median()
    ok = (ts - centre).abs() <= pd.Timedelta(days=max_span_days / 2)
    df, ts = df[ok], ts[ok]
    zones = df[zone_col].astype(int)
    keep = zones.map(zones.value_counts()) >= min_zone_trips
    ts, zones = ts[keep], zones[keep]

    start = ts.min().normalize()
    start += pd.Timedelta(days=(7 - start.dayofweek) % 7)       # first Monday 00:00
    end = ts.max().floor("h") + pd.Timedelta(hours=1)      # end of the last observed hour
    n_weeks = int((end - start) // pd.Timedelta(weeks=1))
    if n_weeks < 3:
        raise ValueError("Need at least 3 full weeks of data after trimming.")
    stop = start + pd.Timedelta(weeks=n_weeks)
    m = (ts >= start) & (ts < stop)
    ts, zones = ts[m], zones[m]

    hour_idx = ((ts - start) // pd.Timedelta(hours=1)).to_numpy()
    zone_ids = np.sort(zones.unique())
    z_idx = np.searchsorted(zone_ids, zones.to_numpy())
    T = n_weeks * HOURS_WEEK
    Y = np.zeros((len(zone_ids), T), dtype=np.int32)
    np.add.at(Y, (z_idx, hour_idx), 1)
    return DemandData(Y=Y, how=np.arange(T) % HOURS_WEEK, zone_ids=zone_ids)


def load_tlc(paths, kind="yellow", max_rows_per_file=None, **kw) -> DemandData:
    """Read TLC parquet files (needs ``pip install pyarrow``) and aggregate.

    kind: 'yellow' -> tpep_pickup_datetime ; 'fhvhv' (Uber/Lyft) -> pickup_datetime
    """
    tcol = {"yellow": "tpep_pickup_datetime", "green": "lpep_pickup_datetime",
            "fhvhv": "pickup_datetime"}[kind]
    frames = []
    for p in paths:
        d = pd.read_parquet(p, columns=[tcol, "PULocationID"])
        if max_rows_per_file:
            d = d.sample(min(max_rows_per_file, len(d)), random_state=0)
        frames.append(d)
    return aggregate_trips(pd.concat(frames, ignore_index=True), tcol, "PULocationID", **kw)


# --------------------------------------------------------------------------
# 3. Sparse design matrices
# --------------------------------------------------------------------------
def build_design(data: DemandData, ts: np.ndarray, kind: str = "main"):
    """Sparse design matrix X (CSR) and response y for the hours in ``ts``.

    Rows are (zone, hour) pairs in zone-major order. Columns:
      0                intercept (never penalised)
      1..Z-1           zone effects (zone 0 is the reference)
      Z..Z+166         hour-of-week effects (hour 0 is the reference)
      [rich only]      zone x hour-of-day interactions (Z*24 columns, ridge-identified)

    'main' has ~Z+167 columns; 'rich' has ~25*Z+167. Every row has only 3-4
    non-zeros, so X is >99% sparse - the reason sparse storage (Week 5) matters.
    """
    Z = data.n_zones
    nt = len(ts)
    z_idx = np.repeat(np.arange(Z), nt)
    t_idx = np.tile(ts, Z)
    how = data.how[t_idx]
    hod = how % 24
    n = Z * nt

    rows, cols = [np.arange(n)], [np.zeros(n, dtype=np.int64)]
    m = z_idx > 0
    rows.append(np.nonzero(m)[0]); cols.append(z_idx[m])                   # zone dummies
    m = how > 0
    rows.append(np.nonzero(m)[0]); cols.append(Z - 1 + how[m])             # how dummies
    p = 1 + (Z - 1) + (HOURS_WEEK - 1)
    if kind == "rich":
        rows.append(np.arange(n)); cols.append(p + z_idx * 24 + hod)
        p += Z * 24
    elif kind != "main":
        raise ValueError(kind)
    r, c = np.concatenate(rows), np.concatenate(cols)
    X = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, p))
    y = data.Y[:, ts].reshape(-1).astype(float)
    return X, y
