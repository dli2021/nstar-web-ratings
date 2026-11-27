"""Robustness: does the block length or the qualifying threshold change either
the estimate or the calibration outcome?"""
import numpy as np, pandas as pd
import nstar as NS
from nstar import window, icc, nstar, split, drift_budget, ladder

T = 2020 * 12 + 1
POPS = ["All_Beauty", "Software", "Video_Games", "Yelp"]

print("### block length: rho, implied ceiling per block, and L3 coverage")
print(f"{'population':14s} {'block':>7s} {'rho':>7s} {'1/rho':>7s} {'per month':>10s} "
      f"{'L0':>7s} {'L3':>7s} {'L3 flag':>8s}")
for p in POPS:
    agg0 = pd.read_parquet(f"agg/{p}.parquet")
    for L in (1, 3, 6):
        agg = agg0.copy()
        NS.UPY = 12 // L                # calendar year in block units
        if L > 1:
            agg["month"] = (agg.month // L)
            agg = agg.groupby(["item", "month"], as_index=False).agg(
                cnt=("cnt", "sum"), s1=("s1", "sum"), s2=("s2", "sum"))
        Tl = T // L
        rho_full = float(np.median(icc(window(agg, -10**9, 10**9))))
        rho = max(0.0, float(np.median(icc(window(agg, -10**9, Tl)))))   # clipped: two blocks per year leave the 6-month estimate near zero
        t2, t3, _ = drift_budget(agg, Tl, rho, horizon=max(1, 12 // L))
        S = split(agg, Tl, rho, horizon=max(1, 12 // L))
        h, ins = ladder(S, t2, t3)
        d = S.disc.to_numpy(); hi = d >= np.quantile(d, .75)
        print(f"{p:14s} {L:5d}mo {rho_full:7.4f} {1/rho_full:7.1f} {1/(rho_full*L):10.1f} "
              f"{ins['L0'].mean():7.1%} {ins['L3'].mean():7.1%} {ins['L3'][hi].mean():8.1%}", flush=True)
    del agg0

NS.UPY = 12
print("\n### qualifying threshold: median rho at n >= 30, 50, 100")
print(f"{'population':14s} {'n>=30':>16s} {'n>=50':>16s} {'n>=100':>16s}")
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    g = window(agg, -10**9, 10**9)
    out = []
    for thr in (30, 50, 100):
        r = icc(g, min_n=thr)
        out.append(f"{np.median(r):.4f} ({len(r):,})")
    print(f"{p:14s} " + " ".join(f"{o:>16s}" for o in out))
    del agg
