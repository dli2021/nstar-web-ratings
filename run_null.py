"""Exact null for the within-year estimator (Section 5).

For independent Gaussian ratings with each item's observed month and year sizes,
the nested ANOVA sums of squares are independent scaled chi-square variables,
SS_months-within-years / sigma^2 ~ chi2(m - Y) and SS_within / sigma^2 ~ chi2(n - m).
Drawing them reproduces, exactly, the null distribution of the item estimates and
hence of their population median, without the raw ratings.
"""
import numpy as np
import pandas as pd
from nstar import window, icc

R = 200
POPS = ["Digital_Music", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "All_Beauty", "Video_Games", "Yelp"]
rng = np.random.default_rng(23)
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    g = window(agg, -10**9, 10**9)
    r = icc(g)
    d = g.loc[r.index]
    df1 = (d.m - d.Y).to_numpy(float); df2 = (d.n - d.m).to_numpy(float)
    k0 = ((d.n - d.sum_hy) / (d.m - d.Y)).to_numpy(float)
    meds = np.empty(R)
    for k in range(R):
        msb = rng.chisquare(df1) / df1; msw = rng.chisquare(df2) / df2
        den = msb + (k0 - 1) * msw
        meds[k] = np.median(np.where(den > 0, (msb - msw) / den, 0.0))
    obs = float(np.median(r))
    print(f"{p:26s} items={len(r):6,} observed median={obs:+.4f}  null median {meds.mean():+.5f} +- {meds.std():.5f} "
          f"(max {meds.max():+.5f}); gap={(obs - meds.mean()) / meds.std():.0f} null SDs; p={(np.sum(meds >= obs) + 1) / (R + 1):.4f}",
          flush=True)
    del agg
