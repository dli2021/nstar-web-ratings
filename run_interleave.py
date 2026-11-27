"""Drift-free test of the variance accounting (Proposition 2).

Inside one window, split each item's months by calendar parity and compare the
mean rating of odd months with that of even months. Both halves share the latent
level, and slow drift cancels to first order because the halves interleave, so
d = mean_odd - mean_even has variance v (1/N*_odd + 1/N*_even) under A1 to A3,
whereas the usual accounting gives v (1/n_odd + 1/n_even).

rho is estimated on a different period from the one tested (out of sample in
time). Two replications:
  forward : rho from data before 2020-01, test window 2020-01 onward
  reverse : rho from data from 2020-01 onward, test window 2016-01 to 2019-12
The additive-constant and conformal controls are calibrated on the period that
supplied rho, never on the test window.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from nstar import window, icc, nstar, Z

T = 2020 * 12 + 1
ALPHA = 0.05
POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
MIN_HALF = 10


def halves(agg, lo, hi, rho):
    w = agg[(agg.month >= lo) & (agg.month < hi)]
    out = {}
    for par in (0, 1):
        h = w[(w.month % 2) == par]
        out[par] = window(h, -10**9, 10**9)
    tot = window(w, -10**9, 10**9)
    idx = out[0].index.intersection(out[1].index)
    o, e = out[1].loc[idx], out[0].loc[idx]
    ok = (o.n >= MIN_HALF) & (e.n >= MIN_HALF) & (o.m >= 2) & (e.m >= 2)
    o, e = o[ok], e[ok]
    D = pd.DataFrame(index=o.index)
    D["n_o"], D["n_e"] = o.n, e.n
    D["d"] = o["mean"] - e["mean"]
    D["v"] = tot.loc[o.index, "v"]
    D["ns_o"] = nstar(o.n, o.sw2, rho)
    D["ns_e"] = nstar(e.n, e.sw2, rho)
    t = tot.loc[o.index]
    D["disc"] = 1 - nstar(t.n, t.sw2, rho) / t.n
    D["B"] = D.v * (1 / D.n_o + 1 / D.n_e)
    D["V"] = D.v * (1 / D.ns_o + 1 / D.ns_e)
    return D


def conf_q(s):
    s = np.sort(np.asarray(s)); k = int(np.ceil((len(s) + 1) * (1 - ALPHA))) - 1
    return float(s[min(k, len(s) - 1)])


def run(direction):
    if direction == "forward":
        est_lo, est_hi, te_lo, te_hi = -10**9, T, T, 10**9
        cal_lo, cal_hi = T - 48, T
    else:
        est_lo, est_hi, te_lo, te_hi = T, 10**9, T - 48, T
        cal_lo, cal_hi = T, 10**9
    recs, rows = [], []
    for p in POPS:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        rho = float(np.median(icc(window(agg, est_lo, est_hi))))
        C = halves(agg, cal_lo, cal_hi, rho)          # calibration period (same as rho's)
        D = halves(agg, te_lo, te_hi, rho)            # test period
        if len(D) < 30:
            continue
        c_add = max(0.0, float((C.d ** 2).mean() - C.B.mean()))
        q_n = conf_q(C.d.abs() / np.sqrt(C.B))
        err = D.d.abs().to_numpy()
        h = {"naive": Z * np.sqrt(D.B), "nstar": Z * np.sqrt(D.V),
             "additive": Z * np.sqrt(D.B + c_add), "conformal_n": q_n * np.sqrt(D.B)}
        h["unif_med"] = h["naive"] * (h["nstar"].median() / h["naive"].median())
        h["unif_mean"] = h["naive"] * (h["nstar"].mean() / h["naive"].mean())
        disc = D.disc.to_numpy(); hi_ = disc >= np.quantile(disc, .75)
        rec = pd.DataFrame({"pop": p, "item": D.index, "disc": disc, "hi": hi_,
                            "pred_naive": 2 * norm.cdf(Z * np.sqrt(D.B / D.V)) - 1})
        row = dict(pop=p, items=len(D), rho=rho, c_add=np.sqrt(c_add), q_n=q_n,
                   spread_unif=float(np.quantile(D.V / D.B, .9) / np.quantile(D.V / D.B, .1)),
                   spread_add=float(np.quantile(D.V / (D.B + c_add), .9) / np.quantile(D.V / (D.B + c_add), .1)))
        for k, hk in h.items():
            hk = np.asarray(hk, float); ins = err <= hk
            rec[f"in_{k}"] = ins; rec[f"w_{k}"] = 2 * hk
            rec[f"is_{k}"] = 2 * hk + (2 / ALPHA) * np.clip(err - hk, 0, None)
            row[f"cov_{k}"] = ins.mean(); row[f"covf_{k}"] = ins[hi_].mean(); row[f"mw_{k}"] = 2 * hk.mean()
        rows.append(row); recs.append(rec)
        print(f"[{direction}] {p:26s} items={len(D):5d} rho={rho:.4f} c={np.sqrt(c_add):.3f} "
              + " ".join(f"{k}={row[f'cov_{k}']:.3f}/{row[f'covf_{k}']:.3f}" for k in h)
              + f" spread_u={row['spread_unif']:.2f} spread_a={row['spread_add']:.2f}", flush=True)
        del agg
    R = pd.DataFrame(rows); R.to_csv(f"results/out_interleave_{direction}.csv", index=False)
    I = pd.concat(recs, ignore_index=True)
    I.to_parquet(f"results/out_interleave_items_{direction}.parquet", index=False)
    I["dec"] = pd.qcut(I.disc, 10, labels=False, duplicates="drop")
    meths = ["naive", "nstar", "additive", "conformal_n", "unif_med", "unif_mean"]
    print(f"\n[{direction}] POOLED {len(I):,} items")
    for k in meths:
        dec = I.groupby("dec")[f"in_{k}"].mean()
        print(f"  {k:12s} cov={I[f'in_{k}'].mean():.3f} flagged={I.loc[I.hi, f'in_{k}'].mean():.3f} "
              f"meanW={I[f'w_{k}'].mean():.3f} IS={I[f'is_{k}'].mean():.3f} "
              f"DCE={np.abs(dec - .95).mean():.3f} worst={dec.min():.3f}")
    tt = I.groupby("dec").agg(disc=("disc", "mean"), pred=("pred_naive", "mean"),
                              **{k: (f"in_{k}", "mean") for k in meths}, k=("disc", "size"))
    print(tt.to_string(float_format=lambda x: f"{x:.3f}"))
    r = np.corrcoef(tt.pred, tt.naive)[0, 1]
    print(f"  closed-form naive coverage vs observed across deciles: r={r:.3f} "
          f"MAE={np.abs(tt.pred - tt.naive).mean():.3f}")
    tt.to_csv(f"results/out_interleave_deciles_{direction}.csv")


if __name__ == "__main__":
    for direction in (sys.argv[1:] or ["forward", "reverse"]):
        run(direction)
