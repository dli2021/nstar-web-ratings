"""Sections 1 and 3.2: effective active months, the single-month saturation
example, the Figure 1 item, and the median interval width of each rung.

Produces:
  - m_eff (effective active months) per population, and the N* <= m_eff/rho cap
  - the worth of a single month of k reviews at rho = 0.05
  - median interval width in stars for rungs L0..L3 (width column of Table 5)
"""
import numpy as np
import pandas as pd
from nstar import window, icc, nstar, split, drift_budget, ladder

T = 2020 * 12 + 1
FIG1_ITEM = "B00BGA9WK2"

print("### effective active months (m_eff = 1/sum w^2) versus nominal active months")
for p in ["All_Beauty", "Video_Games", "Software", "Yelp"]:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    g = window(agg, -10**9, 10**9)
    r = icc(g)
    q = g.loc[r.index]
    rho = float(np.median(r))
    meff = 1 / q.sw2
    ns = nstar(q.n, q.sw2, rho)
    print(f"  {p:14s} rho={rho:.4f} m_med={q.m.median():.0f} m_eff_med={meff.median():.1f} "
          f"ratio={float((meff/q.m).median()):.2f} N*_med={ns.median():.0f} n_med={q.n.median():.0f} "
          f"cap=m_eff/rho med={float((meff/rho).median()):.0f}")
    if p == "Video_Games" and FIG1_ITEM in q.index:
        row = q.loc[FIG1_ITEM]
        print(f"    Figure 1 item: n={row.n:.0f} months={row.m:.0f} m_eff={1/row.sw2:.1f} "
              f"N*={nstar(row.n, row.sw2, rho):.0f} cap={1/(rho*row.sw2):.0f}")
    del agg

print("\n### evidence in a single month of k reviews at rho = 0.05 (one block)")
for k in [10, 20, 50, 100, 200, 1000]:
    print(f"  k={k:5d}  N*={1/(0.05 + 0.95/k):5.1f}")
print("  limit as k grows without bound: 20.0")

print("\n### median interval width in stars by rung, prospective protocol (Table 5)")
for p in ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
          "Software", "Video_Games", "Yelp"]:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    t2, t3, _ = drift_budget(agg, T, rho)
    S = split(agg, T, rho)
    h, _ = ladder(S, t2, t3)
    print(f"  {p:26s} " + "  ".join(f"{k}={2*h[k].median():.2f}" for k in ["L0", "L1", "L2", "L3"]))
    del agg
