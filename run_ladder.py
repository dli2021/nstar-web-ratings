"""Section 6 and Figure 3b: the prospective interval ladder and the closed-form
prediction of naive coverage (Eq. 6), for the 2020 test year and the 2019 replication.

Usage: python run_ladder.py <YEAR>   (2020 = main protocol, 2019 = replication)
"""
import json, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm
from nstar import window, icc, nstar, split, drift_budget, ladder, boot_p, Z

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2020
T = YEAR * 12 + 1
POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
RUNGS = ["L0", "L1", "L2", "L3"]
pooled, rows, per_item = [], [], []
print(f"### prospective ladder, test date {YEAR}-01\n")
for p in POPS:
    t0 = time.time()
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))          # past-only estimate
    tau2_l2, tau2_l3, taus = drift_budget(agg, T, rho)
    S = split(agg, T, rho)
    if len(S) < 30:
        print(f"{p}: too few test items ({len(S)})"); continue
    h, ins = ladder(S, tau2_l2, tau2_l3)
    h_o, ins_o = ladder(S, tau2_l2, tau2_l3, oracle=True)
    disc = S.disc.to_numpy()
    hi = disc >= np.quantile(disc, 0.75)
    # closed-form predicted coverage of the naive interval for the future-window mean
    ratio = (1/S.n + 1/S.n_fhat) / ((1/S.nstar + 1/S.nstar_fhat) + tau2_l3/S.v)
    S["pred_cov"] = 2*norm.cdf(Z*np.sqrt(ratio)) - 1
    for k in RUNGS + ["P1", "P2", "P3"]:
        S[f"ins_{k}"] = ins[k]
    S["pop"] = p
    per_item.append(S.reset_index()[["pop", "item", "n", "n_f", "nstar", "disc", "v",
                                     "mean", "mean_f", "pred_cov"] + [f"ins_{k}" for k in RUNGS+["P1","P2","P3"]]])
    pooled.append(pd.DataFrame({"pop": p, "hi": hi, **{k: ins[k] for k in ins}}))
    rows.append(dict(pop=p, items=len(S), rho=rho, tau_l2=np.sqrt(tau2_l2), tau_l3=np.sqrt(tau2_l3),
                     **{k: float(ins[k].mean()) for k in RUNGS},
                     **{f"{k}_hi": float(ins[k][hi].mean()) for k in RUNGS},
                     **{f"{k}_or": float(ins_o[k].mean()) for k in RUNGS},
                     **{f"w_{k}": float(2*h[k].median()) for k in RUNGS},
                     disc_med=float(np.median(disc)), disc_q90=float(np.quantile(disc, .9)),
                     n_med=float(S.n.median()), nf_med=float(S.n_f.median()), nfhat_med=float(S.n_fhat.median())))
    print(f"{p:26s} items={len(S):5d} rho={rho:.4f} tauL2={np.sqrt(tau2_l2):.3f} tauL3={np.sqrt(tau2_l3):.3f} "
          f"L0={ins['L0'].mean():.1%} L1={ins['L1'].mean():.1%} L2={ins['L2'].mean():.1%} L3={ins['L3'].mean():.1%} "
          f"| oracle L3={ins_o['L3'].mean():.1%} | flagged L0={ins['L0'][hi].mean():.1%} L3={ins['L3'][hi].mean():.1%} "
          f"({time.time()-t0:.0f}s)", flush=True)
    del agg
df = pd.DataFrame(rows); df.to_csv(f"results/out_ladder_{YEAR}.csv", index=False)
A = pd.concat(pooled, ignore_index=True); A.to_csv(f"results/out_pooled_{YEAR}.csv", index=False)
PI = pd.concat(per_item, ignore_index=True); PI.to_parquet(f"results/out_items_{YEAR}.parquet", index=False)
hi = A.hi.to_numpy()
print(f"\nPOOLED ({len(A):,} items, {A['pop'].nunique()} populations)")
print(f"{'rung':4s} {'global':>8s} {'flagged':>8s} {'placebo_g':>10s} {'placebo_f':>10s} {'p_hi':>8s} {'p_all':>8s}")
res = {}
for k, plc in (("L0", None), ("L1", "P1"), ("L2", "P2"), ("L3", "P3")):
    g, f = A[k].mean(), A.loc[A.hi, k].mean()
    if plc is None:
        print(f"{k:4s} {g:8.1%} {f:8.1%} {'--':>10s} {'--':>10s}"); res[k] = (g, f)
        continue
    pg, pf = A[plc].mean(), A.loc[A.hi, plc].mean()
    p_hi = boot_p(A[k].to_numpy(), A[plc].to_numpy(), hi)
    p_all = boot_p(A[k].to_numpy(), A[plc].to_numpy(), np.ones(len(A), bool))
    print(f"{k:4s} {g:8.1%} {f:8.1%} {pg:10.1%} {pf:10.1%} {p_hi:8.4f} {p_all:8.4f}")
    res[k] = (g, f, pg, pf, p_hi, p_all)
# amazon-only pooled (excluding Yelp) for the targeting claim
Am = A[A['pop'] != 'Yelp']
print(f"\nAmazon-only pooled ({len(Am):,} items): " + " ".join(
    f"{k}={Am[k].mean():.1%}/{Am.loc[Am.hi,k].mean():.1%}" for k in RUNGS))
print("Amazon-only placebo p (flagged): " + " ".join(
    f"{k}:{boot_p(Am[k].to_numpy(), Am[p2].to_numpy(), Am.hi.to_numpy()):.4f}"
    for k, p2 in (("L1","P1"),("L2","P2"),("L3","P3"))))
# closed-form theory test: predicted vs observed naive coverage by decile
PI["dec"] = pd.qcut(PI.pred_cov, 10, labels=False, duplicates="drop")
tt = PI.groupby("dec").agg(pred=("pred_cov", "mean"), obs=("ins_L0", "mean"), k=("ins_L0", "size"))
print("\nclosed-form naive coverage vs observed, by predicted decile")
print(tt.to_string(float_format=lambda x: f"{x:.3f}"))
print("corr(pred,obs) across deciles:", f"{np.corrcoef(tt.pred, tt.obs)[0,1]:.3f}",
      " MAE:", f"{np.abs(tt.pred-tt.obs).mean():.3f}")
tt.to_csv(f"results/out_theory_{YEAR}.csv")
