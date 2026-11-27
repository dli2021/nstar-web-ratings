"""Table 2 and Section 5: dependence band with bootstrap CIs, qualifying populations, active-month
and evidence-discount distributions, and a lag-1 check on month effects."""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from nstar import window, icc, icc_full_window, nstar

POPS = ["Digital_Music", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "All_Beauty", "Video_Games", "Yelp"]
B = 1000
rows, extra = [], {}
for p in POPS:
    t0 = time.time()
    agg = pd.read_parquet(f"agg/{p}.parquet")
    n_reviews = int(agg.cnt.sum()); n_items = agg.item.nunique()
    g = window(agg, -10**9, 10**9)
    r = icc(g)
    med = float(np.median(r))
    rng = np.random.default_rng(7)
    v = r.to_numpy()
    bs = np.median(v[rng.integers(0, len(v), size=(B, len(v)))], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    q = g.loc[r.index]
    ns = nstar(q.n, q.sw2, med)
    disc = 1 - ns / q.n
    # lag-1 autocorrelation of month means, centred within item, sampled for speed
    sub = agg[agg.item.isin(set(pd.Series(r.index).sample(min(2000, len(r)), random_state=1)))]
    sub = sub.assign(mm=sub.s1 / sub.cnt).sort_values(["item", "month"])
    lags = []
    for it, gg in sub.groupby("item", sort=False):
        x = gg.mm.to_numpy() - gg.mm.mean()
        if len(x) >= 6 and x.std() > 0:
            lags.append(float(np.corrcoef(x[:-1], x[1:])[0, 1]))
    rows.append(dict(pop=p, reviews=n_reviews, items_total=n_items, items_qual=len(r),
                     reviews_qual=int(q.n.sum()), rho=med, lo=float(lo), hi=float(hi),
                     mint=1/med, mint_lo=1/hi, mint_hi=1/lo,
                     m_med=float(q.m.median()), m_q90=float(q.m.quantile(.9)),
                     disc_med=float(disc.median()), disc_q90=float(disc.quantile(.9)),
                     lag1=float(np.median(lags)) if lags else float("nan"), secs=time.time()-t0))
    extra[p] = dict(disc=disc.describe().to_dict())
    print(f"{p:26s} rev={n_reviews:>10,} items={n_items:>7,} qual={len(r):>6,} "
          f"rho={med:.4f} [{lo:.4f},{hi:.4f}] mint={1/med:5.1f} m_med={q.m.median():.0f} "
          f"disc_med={disc.median():.3f} q90={disc.quantile(.9):.3f} lag1={np.median(lags) if lags else float('nan'):+.3f} "
          f"full-window rho={float(np.median(icc_full_window(g))):.4f} ({time.time()-t0:.0f}s)", flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/out_law.csv", index=False)
# between-population heterogeneity of the medians
print("\nband:", f"{df.rho.min():.4f}-{df.rho.max():.4f}", "mint:", f"{df.mint.min():.1f}-{df.mint.max():.1f}")
am = df[df["pop"] != "Yelp"]
print(f"\nSection 4 totals: Amazon reviews {int(am.reviews.sum()):,} in {len(am)} categories; "
      f"Yelp reviews {int(df[df['pop']=='Yelp'].reviews.sum()):,}; "
      f"all reviews {int(df.reviews.sum()):,}")
print(f"Qualifying: {int(df.items_qual.sum()):,} items covering {int(df.reviews_qual.sum()):,} reviews "
      f"(Amazon {int(am.items_qual.sum()):,} items / {int(am.reviews_qual.sum()):,} reviews)")
print("widest CI:", df.loc[(df.hi-df.lo).idxmax(), ["pop", "lo", "hi"]].to_dict())
print("all CIs overlap the pooled median?", bool(((df.lo <= df.rho.median()) & (df.hi >= df.rho.median())).all()))
