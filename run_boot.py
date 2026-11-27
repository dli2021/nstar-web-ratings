"""Section 7: the closed form against the resampling alternatives a reader would
reach for instead of a model.

  closed   : z sqrt(v (1/N*_past + 1/N*_hat_future) + tau_d^2)
  cluster  : month-cluster bootstrap of the past mean, same future and drift terms
  block(3) : moving-block bootstrap over three-month blocks, which does not
             assume uncorrelated month effects (assumption A1)

Timings are wall-clock seconds for a whole population on one CPU core. The
closed form is repeated REPS times and averaged, because a single evaluation is
too fast to measure reliably.
"""
import sys, time
import numpy as np
import pandas as pd
from nstar import window, icc, split, drift_budget, Z

T = 2020 * 12 + 1
B = 200
REPS = 200
POPS = sys.argv[1:] or ["All_Beauty", "Software", "Video_Games", "Yelp"]

print(f"{'population':16s} {'items':>6s} {'closed':>7s} {'cluster':>8s} {'block':>7s} "
      f"{'t_closed':>9s} {'t_cluster':>10s} {'t_block':>9s} {'speedup':>8s}")
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    tau2_l2, tau2_l3, _ = drift_budget(agg, T, rho)
    S = split(agg, T, rho)
    past = agg[(agg.month < T) & (agg.item.isin(S.index))].sort_values(["item", "month"])
    grp = past.groupby("item", sort=False)
    keys = list(grp.groups.keys())
    cnts = {k: g.cnt.to_numpy(np.float64) for k, g in grp}
    sums = {k: g.s1.to_numpy(np.float64) for k, g in grp}
    rng = np.random.default_rng(3)

    t0 = time.perf_counter()
    for _ in range(REPS):
        base = S.v * (1.0 / S.nstar + 1.0 / S.nstar_fhat)
        h_closed = Z * np.sqrt(base + tau2_l3)
    t_closed = (time.perf_counter() - t0) / REPS

    se_c, se_b = {}, {}
    t0 = time.perf_counter()
    for k in keys:
        c, s = cnts[k], sums[k]
        m = len(c)
        idx = rng.integers(0, m, size=(B, m))
        se_c[k] = float((s[idx].sum(1) / c[idx].sum(1)).std())
    t_cluster = time.perf_counter() - t0

    L = 3
    t0 = time.perf_counter()
    for k in keys:
        c, s = cnts[k], sums[k]
        m = len(c)
        nb = int(np.ceil(m / L))
        st = rng.integers(0, m, size=(B, nb))
        idx = (st[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1) % m
        se_b[k] = float((s[idx].sum(1) / c[idx].sum(1)).std())
    t_block = time.perf_counter() - t0

    sc = pd.Series(se_c).reindex(S.index).fillna(0.0)
    sb = pd.Series(se_b).reindex(S.index).fillna(0.0)
    fut = S.v / S.nstar_fhat
    h_c = Z * np.sqrt(sc ** 2 + fut + tau2_l3)
    h_b = Z * np.sqrt(sb ** 2 + fut + tau2_l3)
    err = (S.mean_f - S["mean"]).abs()
    cov = lambda h: float((err <= h).mean())
    se_cf = np.sqrt(S.v / S.nstar)
    top = S.disc >= S.disc.quantile(.9)
    print(f"    {p}: median ratio of closed-form past-window SE to bootstrap SE: cluster {float((se_cf / sc.replace(0, np.nan)).median()):.2f} "
          f"(top discount decile {float((se_cf / sc.replace(0, np.nan))[top].median()):.2f}), moving block {float((se_cf / sb.replace(0, np.nan)).median()):.2f} "
          f"(top decile {float((se_cf / sb.replace(0, np.nan))[top].median()):.2f})")
    print(f"{p:16s} {len(S):6d} {cov(h_closed):7.1%} {cov(h_c):8.1%} {cov(h_b):7.1%} "
          f"{t_closed:8.4f}s {t_cluster:9.2f}s {t_block:8.2f}s {t_cluster/t_closed:7.0f}x", flush=True)
    del agg, past
