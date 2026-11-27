"""Does the drift ceiling hold across review volume and item age? (Section 6)

If predictive evidence really is capped near v / tau_d^2 regardless of volume,
L3 should be calibrated in every quintile of past review count; if volume did
buy precision about next year, L3 would overcover the high-volume quintiles.
Also compares the all-history mean with a recency-weighted predictor (the mean
of the trailing twelve months) as a forecast of next year's mean.
"""
import numpy as np
import pandas as pd
from nstar import window, icc, split, Z

POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
for YEAR in (2020, 2019):
    T = YEAR * 12 + 1
    frames = []
    for p in POPS:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        rho = float(np.median(icc(window(agg, -10**9, T))))
        S = split(agg, T, rho)
        t2 = []
        for k in (3, 2, 1):
            C = split(agg, T - 12 * k, rho)
            if len(C) >= 30:
                d2 = ((C.mean_f - C["mean"]) ** 2).mean()
                t2.append(max(0.0, float(d2 - (C.v * (1 / C.nstar + 1 / C.nstar_fhat)).mean())))
        tau2 = max(t2)
        err = (S.mean_f - S["mean"]).abs()
        hL3 = Z * np.sqrt(S.v * (1 / S.nstar + 1 / S.nstar_fhat) + tau2)
        hL0 = Z * np.sqrt(S.v * (1 / S.n + 1 / S.n_fhat))
        first = agg.groupby("item").month.min().reindex(S.index)
        recent = window(agg, T - 12, T)["mean"].reindex(S.index)
        frames.append(pd.DataFrame({"pop": p, "n": S.n, "age": (T - first).astype(float),
                                    "inL3": err <= hL3, "inL0": err <= hL0,
                                    "isL3": 2 * hL3 + 40 * (err - hL3).clip(lower=0),
                                    "e_all": (S.mean_f - S["mean"]) ** 2,
                                    "e_rec": (S.mean_f - recent) ** 2}))
        del agg
    A = pd.concat(frames)
    A["nq"] = A.groupby("pop").n.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    A["aq"] = A.groupby("pop").age.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    print(f"### {YEAR}: coverage by within-population quintile of past review count (L0 / L3)")
    g = A.groupby("nq").agg(n_med=("n", "median"), L0=("inL0", "mean"), L3=("inL3", "mean"), IS=("isL3", "mean"))
    print(g.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"### {YEAR}: coverage by within-population quintile of item age in months")
    g = A.groupby("aq").agg(age_med=("age", "median"), L0=("inL0", "mean"), L3=("inL3", "mean"))
    print(g.to_string(float_format=lambda x: f"{x:.3f}"))
    ok = A.e_rec.notna()
    print(f"### {YEAR}: forecast MSE of next-year mean, all-history mean {A.e_all[ok].mean():.4f} "
          f"vs trailing-12-month mean {A.e_rec[ok].mean():.4f} ({ok.sum():,} items)\n")
