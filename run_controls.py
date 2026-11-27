"""Tables 5 and 6, Figure 5 and Proposition 4: the prospective interval against every control.

For each population and test year the script builds, from pre-T data only:
  L0   naive interval            z sqrt(B),          B = v (1/n_P + 1/n_F_hat)
  L1   dependence only           z sqrt(A),          A = v (1/N*_P + 1/N*_F_hat)
  D3   drift only                z sqrt(B + tau_n^2) tau_n^2 calibrated with n in place of N*
  L3   full interval             z sqrt(A + tau^2)   (L2 uses the most recent year)
  Pmed uniform inflation of L0 to the median width of L3
  Pmean uniform inflation of L0 to the mean width of L3
  CF0  split conformal, constant half-width (quantile of |d| on calibration splits)
  CFn  split conformal, scale sqrt(B)
  CFs  split conformal, scale sqrt(A)
  CFD  split conformal, scale sqrt(B + tau_n^2) (drift-only scale)
  CFL  split conformal, scale sqrt(A + tau^2)
Conformal quantiles use the three calibration splits pooled, the same data the
drift budget sees. Metrics: coverage (all, flagged), mean width, interval score
IS = width + (2/alpha) * distance outside, coverage by decile of the evidence
discount, and the variance-ratio spread used by Proposition 4.

Usage: python run_controls.py <YEAR>
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from nstar import window, icc, nstar, split, Z

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2020
T = YEAR * 12 + 1
ALPHA = 0.05
POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
METHODS = ["L0", "L1", "D3", "L2", "L3", "Pmed", "Pmean", "CF0", "CFn", "CFs", "CFD", "CFL"]


def cal_splits(agg, rho, years=3):
    out = []
    for k in range(years, 0, -1):
        C = split(agg, T - 12 * k, rho)
        if len(C) >= 30:
            C = C.assign(cal_year=k)
            out.append(C)
    return out


def tau2(C, use_nstar=True):
    d2 = ((C.mean_f - C["mean"]) ** 2).mean()
    if use_nstar:
        base = (C.v * (1 / C.nstar + 1 / C.nstar_fhat)).mean()
    else:
        base = (C.v * (1 / C.n + 1 / C.n_fhat)).mean()
    return max(0.0, float(d2 - base))


def conf_q(scores, alpha=ALPHA):
    s = np.sort(np.asarray(scores))
    k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
    return float(s[min(k, len(s) - 1)])


def interval_score(h, err):
    return 2 * h + (2 / ALPHA) * np.clip(err - h, 0, None)


rows, items = [], []
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    S = split(agg, T, rho)
    Cs = cal_splits(agg, rho)
    t_s = [tau2(C, True) for C in Cs]
    t_n = [tau2(C, False) for C in Cs]
    tau_rec, tau_max = t_s[-1], max(t_s)
    taun_max = max(t_n)
    A = S.v * (1 / S.nstar + 1 / S.nstar_fhat)
    B = S.v * (1 / S.n + 1 / S.n_fhat)
    err = (S.mean_f - S["mean"]).abs().to_numpy()
    h = {"L0": Z * np.sqrt(B), "L1": Z * np.sqrt(A), "D3": Z * np.sqrt(B + taun_max),
         "L2": Z * np.sqrt(A + tau_rec), "L3": Z * np.sqrt(A + tau_max)}
    h["Pmed"] = h["L0"] * (h["L3"].median() / h["L0"].median())
    h["Pmean"] = h["L0"] * (h["L3"].mean() / h["L0"].mean())
    # split conformal on the pooled calibration splits
    C = pd.concat(Cs)
    dC = (C.mean_f - C["mean"]).abs()
    AC = C.v * (1 / C.nstar + 1 / C.nstar_fhat)
    BC = C.v * (1 / C.n + 1 / C.n_fhat)
    tauC = C.cal_year.map({k: t for k, t in zip([c.cal_year.iloc[0] for c in Cs], t_s)})
    q0 = conf_q(dC)
    qn = conf_q(dC / np.sqrt(BC))
    qs = conf_q(dC / np.sqrt(AC))
    qL = conf_q(dC / np.sqrt(AC + tauC))
    tauCn = C.cal_year.map({k: t for k, t in zip([c.cal_year.iloc[0] for c in Cs], t_n)})
    qD = conf_q(dC / np.sqrt(BC + tauCn))
    h["CF0"] = pd.Series(q0, index=S.index)
    h["CFn"] = qn * np.sqrt(B)
    h["CFs"] = qs * np.sqrt(A)
    h["CFL"] = qL * np.sqrt(A + tau_rec)
    h["CFD"] = qD * np.sqrt(B + t_n[-1])
    disc = S.disc.to_numpy()
    hi = disc >= np.quantile(disc, 0.75)
    # Proposition 4 diagnostic: spread of V/B_tilde, all pre-T quantities
    V = (A + tau_max).to_numpy()
    R_unif = V / B.to_numpy()
    R_drift = V / (B + taun_max).to_numpy()
    spread = lambda r: float(np.quantile(r, 0.9) / np.quantile(r, 0.1))
    row = dict(pop=p, year=YEAR, items=len(S), rho=rho, tau_rec=np.sqrt(tau_rec), tau_max=np.sqrt(tau_max),
               taun_max=np.sqrt(taun_max), cal_items=len(C), spread_unif=spread(R_unif),
               spread_drift=spread(R_drift), q90_disc=float(np.quantile(disc, .9)))
    rec = pd.DataFrame({"pop": p, "item": S.index, "disc": disc, "hi": hi, "err": err})
    for k in METHODS:
        hk = np.asarray(h[k], float)
        ins = err <= hk
        rec[f"in_{k}"] = ins
        rec[f"w_{k}"] = 2 * hk
        rec[f"is_{k}"] = interval_score(hk, err)
        c = S["mean"].to_numpy()
        rec[f"isc_{k}"] = (np.minimum(5, c + hk) - np.maximum(1, c - hk)) + (2 / ALPHA) * np.clip(err - hk, 0, None)
        row[f"cov_{k}"] = ins.mean(); row[f"covf_{k}"] = ins[hi].mean()
        row[f"mw_{k}"] = 2 * hk.mean(); row[f"medw_{k}"] = 2 * np.median(hk)
        row[f"is_{k}"] = interval_score(hk, err).mean()
    # Gaussian-model prediction of each item's coverage under the uniform and drift-only families
    c_mean = float(h["Pmean"].mean() / h["L0"].mean())
    rec["pred_Pmean"] = 2 * norm.cdf(Z * c_mean / np.sqrt(R_unif)) - 1
    rec["pred_D3"] = 2 * norm.cdf(Z / np.sqrt(R_drift)) - 1
    rec["pred_L0"] = 2 * norm.cdf(Z / np.sqrt(R_unif)) - 1
    rows.append(row); items.append(rec)
    print(f"{p:26s} n={len(S):5d} rho={rho:.4f} tau3={np.sqrt(tau_max):.3f} taun3={np.sqrt(taun_max):.3f} "
          + " ".join(f"{k}={row[f'cov_{k}']:.3f}/{row[f'covf_{k}']:.3f}" for k in METHODS), flush=True)
    del agg

R = pd.DataFrame(rows); R.to_csv(f"results/out_controls_{YEAR}.csv", index=False)
I = pd.concat(items, ignore_index=True); I.to_parquet(f"results/out_controls_items_{YEAR}.parquet", index=False)

# ---- pooled summary -----------------------------------------------------------
I["dec"] = pd.qcut(I.disc, 10, labels=False, duplicates="drop")
rng = np.random.default_rng(11)
B_ = 2000
idx = rng.integers(0, len(I), size=(B_, len(I)))
print(f"\nPOOLED {YEAR}: {len(I):,} items")
print(f"{'method':6s} {'cov':>6s} {'95%CI':>13s} {'flag':>6s} {'meanW':>6s} {'medW':>6s} {'IS':>6s} "
      f"{'dIS vs L3 (95%CI)':>24s} {'DCE':>6s} {'worst':>6s}")
isL3 = I["is_L3"].to_numpy()
summ = []
for k in METHODS:
    ins = I[f"in_{k}"].to_numpy(float)
    cov = ins.mean()
    lo, hi_ = np.quantile(ins[idx].mean(1), [.025, .975])
    dec = I.groupby("dec")[f"in_{k}"].mean()
    dce = float(np.abs(dec - 0.95).mean())
    d = I[f"is_{k}"].to_numpy() - isL3
    dm = d.mean(); dlo, dhi = np.quantile(d[idx].mean(1), [.025, .975])
    summ.append(dict(method=k, cov=cov, lo=lo, hi=hi_, flag=I.loc[I.hi, f"in_{k}"].mean(),
                     meanw=I[f"w_{k}"].mean(), medw=I[f"w_{k}"].median(), IS=I[f"is_{k}"].mean(),
                     dIS=dm, dIS_lo=dlo, dIS_hi=dhi, DCE=dce, worst=float(dec.min()), best=float(dec.max())))
    print(f"{k:6s} {cov:6.3f} ({lo:.3f},{hi_:.3f}) {summ[-1]['flag']:6.3f} {summ[-1]['meanw']:6.3f} "
          f"{summ[-1]['medw']:6.3f} {summ[-1]['IS']:6.3f} {dm:+8.3f} ({dlo:+.3f},{dhi:+.3f}) {dce:6.3f} "
          f"{dec.min():6.3f}")
pd.DataFrame(summ).to_csv(f"results/out_controls_pooled_{YEAR}.csv", index=False)
print("\ninterval score with every interval clipped to the 1-5 star scale (coverage unchanged):")
print("  " + " ".join(f"{k}={I[f'isc_{k}'].mean():.3f}" for k in METHODS))

print("\ncoverage by decile of evidence discount (pooled)")
D = I.groupby("dec").agg(disc=("disc", "mean"), **{k: (f"in_{k}", "mean") for k in METHODS},
                         pred_Pmean=("pred_Pmean", "mean"), pred_D3=("pred_D3", "mean"),
                         pred_L0=("pred_L0", "mean"), k=("disc", "size"))
print(D.to_string(float_format=lambda x: f"{x:.3f}"))
D.to_csv(f"results/out_controls_deciles_{YEAR}.csv")
for k in ("Pmean", "D3", "L0"):
    print(f"Gaussian prediction of {k} decile coverage: MAE={np.abs(D[f'pred_{k}'] - D[k]).mean():.3f} "
          f"corr={np.corrcoef(D[f'pred_{k}'], D[k])[0, 1]:.3f}")

print("\nper-population L3 coverage with Wilson 95% intervals")
for r in rows:
    n = r["items"]; c = r["cov_L3"]
    zz = 1.96; den = 1 + zz**2 / n
    ctr = (c + zz**2 / (2 * n)) / den; half = zz * np.sqrt(c * (1 - c) / n + zz**2 / (4 * n**2)) / den
    print(f"  {r['pop']:26s} L3={c:.3f} ({ctr-half:.3f},{ctr+half:.3f})  spread_unif={r['spread_unif']:.2f} "
          f"spread_drift={r['spread_drift']:.2f}")
