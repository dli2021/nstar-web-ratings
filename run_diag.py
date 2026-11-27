"""Derived statistics quoted in Sections 5 and 6, computed from the result files.

  - agreement of the closed-form coverage prediction with observation, by decile
    (prospective test years and the drift-free interleaved test)
  - the tolerance bound kappa of Proposition 4 and the variance-ratio spreads
  - rank correlation, over 14 population-years, between the spread and the gain of
    L3 over uniform widening, compared with the 90th percentile of the discount
  - per-population quintile shape of L3 and uniform widening (2020)
  - conformal transplant: N*-normalised against n-normalised split conformal
  - overlap of the two test years' item sets
Run after run_ladder.py 2020/2019, run_interleave.py and run_controls.py 2020/2019.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, spearmanr

print("### closed-form coverage prediction against observation, by decile")
for y in (2020, 2019):
    t = pd.read_csv(f"results/out_theory_{y}.csv")
    b, a = np.polyfit(t.pred, t.obs, 1)
    print(f"  prospective {y}: Pearson r={pearsonr(t.pred, t.obs)[0]:.3f} MAE={np.abs(t.pred - t.obs).mean():.3f} "
          f"slope={b:.2f} intercept={a:.2f} bottom decile predicted={t.pred.min():.3f} observed={t.obs.iloc[t.pred.idxmin()]:.3f}")
for d in ("forward", "reverse"):
    t = pd.read_csv(f"results/out_interleave_deciles_{d}.csv")
    print(f"  interleaved {d}: Pearson r={pearsonr(t.pred, t.naive)[0]:.3f} MAE={np.abs(t.pred - t.naive).mean():.3f} "
          f"top-decile naive={t.naive.iloc[-1]:.3f} predicted={t.pred.iloc[-1]:.3f} N* worst decile={t.nstar.min():.3f}")

print("\n### Proposition 4: tolerance bound kappa = (z+/z-)^2 at alpha = 0.05")
for eps in (0.01, 0.02, 0.03):
    zp, zm = norm.ppf(1 - 0.025 + eps / 2), norm.ppf(1 - 0.025 - eps / 2)
    print(f"  eps={eps:.2f}: kappa={(zp / zm) ** 2:.3f}")

import os
YEARS = [y for y in (2018, 2019, 2020, 2021) if os.path.exists(f"results/out_controls_{y}.csv")]
rows = []
for y in YEARS:
    R = pd.read_csv(f"results/out_controls_{y}.csv")
    I = pd.read_parquet(f"results/out_controls_items_{y}.parquet")
    for _, r in R.iterrows():
        g = I[I["pop"] == r["pop"]].copy()
        g["q"] = pd.qcut(g.disc, 5, labels=False, duplicates="drop")
        dce = lambda k: float(np.abs(g.groupby("q")[f"in_{k}"].mean() - 0.95).mean())
        rows.append(dict(pop=r["pop"], year=y, spread_unif=r.spread_unif, spread_drift=r.spread_drift,
                         q90=r.q90_disc, gain_flag=r.covf_L3 - r.covf_Pmean, gain_dce=dce("Pmean") - dce("L3"),
                         gain_D3=dce("D3") - dce("L3")))
D = pd.DataFrame(rows)
D.to_csv("results/out_prop4_diag.csv", index=False)
print(f"\n### variance-ratio spreads over {len(D)} population-years (test years {YEARS})")
print(f"  uniform widening V/B:        {D.spread_unif.min():.2f} to {D.spread_unif.max():.2f}")
print(f"  drift-only V/(B + tau_n^2): {D.spread_drift.min():.2f} to {D.spread_drift.max():.2f}")
for col, lab in (("gain_flag", "flagged-coverage gain of L3 over U_mean"), ("gain_dce", "gain in quintile calibration error")):
    s = spearmanr(D.spread_unif, D[col]); s2 = spearmanr(D.q90, D[col])
    print(f"  Spearman(spread, {lab}) = {s[0]:.2f} (p={s[1]:.4f});  Spearman(q90 discount, same) = {s2[0]:.2f} (p={s2[1]:.3f})")
print(f"  drift-only minus L3 quintile calibration error: {D.gain_D3.min():+.3f} to {D.gain_D3.max():+.3f}")

print("\n### per-population quintile shape, 2020 (L3 lowest quintile; U_mean most-discounted quintile)")
I = pd.read_parquet("results/out_controls_items_2020.parquet")
lo3, top_u = [], []
for p, g in I.groupby("pop"):
    g = g.copy(); g["q"] = pd.qcut(g.disc, 5, labels=False, duplicates="drop")
    c = g.groupby("q")[["in_L3", "in_Pmean"]].mean()
    lo3.append(c.in_L3.min()); top_u.append(c.in_Pmean.iloc[-1])
    print(f"  {p:26s} L3 min over quintiles={c.in_L3.min():.3f}  U_mean top quintile={c.in_Pmean.iloc[-1]:.3f}")
print(f"  L3 lowest quintile coverage across populations >= {min(lo3):.3f}; U_mean top quintile {min(top_u):.3f} to {max(top_u):.3f}")

print("\n### rolling origin: pooled coverage / flagged coverage / interval score by test year")
for y in YEARS:
    P = pd.read_csv(f"results/out_controls_pooled_{y}.csv").set_index("method")
    nit = int(pd.read_csv(f"results/out_controls_{y}.csv")["items"].sum())
    print(f"  {y} ({nit:,} items): " + "; ".join(
        f"{k} {P.loc[k, 'cov']:.3f}/{P.loc[k, 'flag']:.3f}/{P.loc[k, 'IS']:.3f}" for k in ("L0", "L3", "D3", "Pmean", "CFD", "CFL")))

print("\n### conformal transplant: CF_star (N* scale) against CF_n (n scale) and CF_D (drift-only scale)")
for y in YEARS:
    P = pd.read_csv(f"results/out_controls_pooled_{y}.csv").set_index("method")
    print(f"  {y}: IS {P.loc['CFn', 'IS']:.3f} -> {P.loc['CFs', 'IS']:.3f} (difference {P.loc['CFn', 'IS'] - P.loc['CFs', 'IS']:.3f}); "
          f"flagged coverage {P.loc['CFn', 'flag']:.3f} -> {P.loc['CFs', 'flag']:.3f}; CF_D IS {P.loc['CFD', 'IS']:.3f} flagged {P.loc['CFD', 'flag']:.3f}")

a = pd.read_parquet("results/out_controls_items_2020.parquet")
b = pd.read_parquet("results/out_controls_items_2019.parquet")
ka, kb = set(zip(a["pop"], a["item"])), set(zip(b["pop"], b["item"]))
print(f"\n### test-year overlap: {len(ka & kb):,} of {len(ka):,} 2020 test items also in 2019 ({len(ka & kb) / len(ka):.1%})")

print("\n### uncertainty with the population as the unit (bootstrap over the seven populations)")
rng = np.random.default_rng(31)
for y in (2020, 2019):
    I = pd.read_parquet(f"results/out_controls_items_{y}.parquet")
    pops = sorted(I["pop"].unique()); by = {p: I[I["pop"] == p] for p in pops}
    stats = []
    for _ in range(2000):
        pick = rng.choice(pops, size=len(pops), replace=True)
        G = pd.concat([by[p] for p in pick])
        stats.append((G.in_L3.mean(), G.in_D3.mean(), G.is_Pmean.mean() - G.is_L3.mean(), G.is_D3.mean() - G.is_L3.mean()))
    S = np.array(stats)
    lab = ["L3 coverage", "D3 coverage", "IS(U_mean) - IS(L3)", "IS(D3) - IS(L3)"]
    print(f"  {y}: " + "; ".join(f"{l} 95% CI ({np.quantile(S[:, k], .025):+.3f}, {np.quantile(S[:, k], .975):+.3f})" for k, l in enumerate(lab)))
print("\n### the Proposition 4 rank correlations within each test year (7 populations)")
for y, g in D.groupby("year"):
    a = spearmanr(g.spread_unif, g.gain_flag); b = spearmanr(g.spread_unif, g.gain_dce)
    print(f"  {y}: flagged-coverage gain {a[0]:.2f} (p={a[1]:.3f}); quintile calibration gain {b[0]:.2f} (p={b[1]:.3f})")
