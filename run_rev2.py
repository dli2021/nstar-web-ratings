"""Further analyses reported in Sections 5 to 7.

  A. Level-target predictive evidence N*_level = (1/N*_P + tau_d^2/v)^(-1), which
     removes the sampling noise of the target mean, next to N*_pred.
  B. Recency-centred forecasts: the past window is the trailing 12 or 24 months,
     with its own N*, its own drift budget, and the same evaluation items.
  C. Does the budget grow with the arrival-weighted age of the past window?
  E. Arrival-weighted time-centroid gap between the odd and even halves, by decile.
  G. Median, mean and pooled estimates of rho, and the coverage each gives.
  H. Closed-form failure prediction against a drift-only comparator, with an
     item-level Brier score, and naive coverage by discount within volume bins.
  I. Future-activity thresholds with the budget recalibrated at the same threshold.
  J. Conformalized quantile regression with gradient boosting on item features.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr
from nstar import window, icc, nstar, prospective_future, Z

T0 = 2020 * 12 + 1
POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
SECTIONS = (sys.argv[1:2] if len(sys.argv) > 1 else list("ABCEGHIJ"))


def wmonth(agg, lo, hi):
    w = agg[(agg.month >= lo) & (agg.month < hi)]
    return (w.cnt * w.month).groupby(w.item).sum() / w.cnt.groupby(w.item).sum()


def split2(agg, T, rho, past_lo=-10**9, min_p=20, min_f=20, keep=None):
    P = window(agg, -10**9, T)
    P = P[P.n >= min_p]
    F = window(agg, T, T + 12); F = F[F.n >= min_f]
    fut = prospective_future(agg, T, rho)
    idx = P.index.intersection(F.index).intersection(fut.index)
    if keep is not None:
        idx = idx.intersection(keep)
    R = window(agg, past_lo, T) if past_lo > -10**9 else P
    idx = idx.intersection(R.index)
    S = pd.DataFrame(index=idx)
    S["n"] = R.n[idx]; S["mean"] = R["mean"][idx]; S["sw2"] = R.sw2[idx]
    S["v"] = P.v[idx]                                  # variance of one rating from the whole past
    S["nstar"] = nstar(S.n, S.sw2, rho)
    S["n_all"] = P.n[idx]; S["disc"] = 1 - nstar(P.n[idx], P.sw2[idx], rho) / P.n[idx]
    S["n_fhat"] = fut.n_fhat[idx]; S["nstar_fhat"] = fut.nstar_fhat[idx]
    S["n_f"] = F.n[idx]; S["mean_f"] = F["mean"][idx]
    S["age_w"] = T - wmonth(agg, -10**9, T).reindex(idx)
    return S


def budget(C):
    d2 = ((C.mean_f - C["mean"]) ** 2).mean()
    return max(0.0, float(d2 - (C.v * (1 / C.nstar + 1 / C.nstar_fhat)).mean()))


def cal(agg, T, rho, **kw):
    out = [split2(agg, T - 12 * k, rho, **kw) for k in (3, 2, 1)]
    return [C for C in out if len(C) >= 30]


def iscore(h, err):
    return 2 * h + 40 * np.clip(err - h, 0, None)


AGG = {p: pd.read_parquet(f"agg/{p}.parquet") for p in POPS} if len(POPS) else {}
RHO = {p: float(np.median(icc(window(AGG[p], -10**9, T0)))) for p in POPS}

if "A" in SECTIONS or "B" in SECTIONS or "C" in SECTIONS:
    print("### A/B/C. level-target evidence, recency-centred forecasts, budget by age (T = 2020)")
    rec = []
    for p in POPS:
        agg, rho = AGG[p], RHO[p]
        S = split2(agg, T0, rho)
        Cs = cal(agg, T0, rho)
        t3 = max(budget(C) for C in Cs); t2 = budget(Cs[-1])
        samp = S.v * (1 / S.nstar + 1 / S.nstar_fhat)
        npred = S.v / (samp + t3)
        nlev3 = 1 / (1 / S.nstar + t3 / S.v); nlev2 = 1 / (1 / S.nstar + t2 / S.v)
        terms = (float(np.median(S.v / S.nstar)), float(np.median(S.v / S.nstar_fhat)), t3)
        err = (S.mean_f - S["mean"]).abs(); h3 = Z * np.sqrt(samp + t3)
        row = dict(pop=p, items=len(S), npred=npred.median(), nlev3=nlev3.median(), nlev2=nlev2.median(),
                   ceil3=(S.v / t3).median(), vP=terms[0], vF=terms[1], tau2=terms[2],
                   cov_L3=float((err <= h3).mean()), is_L3=float(iscore(h3, err).mean()))
        # budget by tercile of arrival-weighted age of the past window, pooled over calibration splits
        C = pd.concat(Cs)
        C["at"] = pd.qcut(C.age_w, 3, labels=False)
        row["tau_age"] = [round(np.sqrt(budget(g)), 3) for _, g in C.groupby("at")]
        row["age_cut"] = [round(float(x)) for x in C.groupby("at").age_w.median()]
        for W in (12, 24):
            SR = split2(agg, T0, rho, past_lo=T0 - W, min_p=20, keep=S.index)
            SR = SR[SR.n >= 1]
            CR = [split2(agg, T0 - 12 * k, rho, past_lo=T0 - 12 * k - W) for k in (3, 2, 1)]
            CR = [c[c.n >= 1] for c in CR if len(c) >= 30]
            tR = max(budget(c) for c in CR)
            sR = SR.v * (1 / SR.nstar + 1 / SR.nstar_fhat)
            eR = (SR.mean_f - SR["mean"]).abs(); hR = Z * np.sqrt(sR + tR)
            row[f"R{W}_items"] = len(SR); row[f"R{W}_tau"] = np.sqrt(tR)
            row[f"R{W}_cov"] = float((eR <= hR).mean()); row[f"R{W}_is"] = float(iscore(hR, eR).mean())
            row[f"R{W}_mse"] = float(((SR.mean_f - SR["mean"]) ** 2).mean())
            row[f"R{W}_nlev"] = float((1 / (1 / SR.nstar + tR / SR.v)).median())
        row["mse_all"] = float(((S.mean_f - S["mean"]) ** 2).mean())
        rec.append(row)
        print(f"{p:26s} Npred={row['npred']:.1f} Nlevel(L3)={row['nlev3']:.1f} Nlevel(L2)={row['nlev2']:.1f} "
              f"ceil={row['ceil3']:.1f} | median v/N*_P={terms[0]:.4f} v/N*_F={terms[1]:.4f} tau2={t3:.4f} | "
              f"tau by age tercile {row['tau_age']} (median age {row['age_cut']} mo)", flush=True)
        print(f"{'':26s} all-history: cov={row['cov_L3']:.3f} IS={row['is_L3']:.3f} MSE={row['mse_all']:.4f} | "
              + " | ".join(f"trailing {W}m: tau={row[f'R{W}_tau']:.3f} cov={row[f'R{W}_cov']:.3f} IS={row[f'R{W}_is']:.3f} "
                           f"MSE={row[f'R{W}_mse']:.4f} Nlevel={row[f'R{W}_nlev']:.1f}" for W in (12, 24)), flush=True)
    D = pd.DataFrame(rec); D.to_csv("results/out_rev2_level.csv", index=False)
    w = D["items"]
    print("pooled (item-weighted): " + " ".join(f"{c}={np.sum(w * D[c]) / w.sum():.3f}" for c in
          ["cov_L3", "is_L3", "mse_all", "R12_cov", "R12_is", "R12_mse", "R24_cov", "R24_is", "R24_mse"]))
    print(f"median Nlevel(L3) range {D.nlev3.min():.1f} to {D.nlev3.max():.1f}; (L2) {D.nlev2.min():.1f} to {D.nlev2.max():.1f}; "
          f"Npred {D.npred.min():.1f} to {D.npred.max():.1f}; ceiling {D.ceil3.min():.1f} to {D.ceil3.max():.1f}\n")

if "E" in SECTIONS:
    print("### E. time-centroid gap between the interleaved halves")
    from run_interleave import halves  # noqa: E402  (pure function; module run is guarded below)
if "E" in SECTIONS:
    for p in ("Video_Games", "Software", "Yelp"):
        agg = AGG[p]
        w = agg[agg.month >= T0]
        mo = (w.month * w.cnt)
        cen = {}
        for par in (0, 1):
            h = w[(w.month % 2) == par]
            cen[par] = (h.month * h.cnt).groupby(h.item).sum() / h.cnt.groupby(h.item).sum()
        D = halves(agg, T0, 10**9, RHO[p])
        gap = (cen[1].reindex(D.index) - cen[0].reindex(D.index)).abs()
        D["gap"] = gap; D["dec"] = pd.qcut(D.disc, 10, labels=False, duplicates="drop")
        print(f"{p:26s} median |centroid gap| (months) by discount decile: "
              + " ".join(f"{x:.1f}" for x in D.groupby("dec").gap.median()), flush=True)
    print()

if "G" in SECTIONS:
    print("### G. median, mean and pooled rho (pre-T), and L3 coverage with each")
    for p in POPS:
        agg = AGG[p]
        g = window(agg, -10**9, T0); r = icc(g); q = g.loc[r.index]
        ssb = (q.sum_q - q.sum_qy).sum(); ssw = (q.S2 - q.sum_q).sum()
        dfb = (q.m - q.Y).sum(); dfw = (q.n - q.m).sum()
        k0 = (q.n - q.sum_hy).sum() / dfb
        msb, msw = ssb / dfb, ssw / dfw
        pooled = float((msb - msw) / (msb + (k0 - 1) * msw))
        res = []
        for lab, rho in (("median", float(np.median(r))), ("mean", float(r.mean())), ("pooled", pooled)):
            S = split2(agg, T0, rho); Cs = cal(agg, T0, rho)
            t3 = max(budget(C) for C in Cs)
            err = (S.mean_f - S["mean"]).abs()
            h = Z * np.sqrt(S.v * (1 / S.nstar + 1 / S.nstar_fhat) + t3)
            h1 = Z * np.sqrt(S.v * (1 / S.nstar + 1 / S.nstar_fhat))
            res.append(f"{lab}={rho:.4f} L1={float((err <= h1).mean()):.3f} L3={float((err <= h).mean()):.3f}")
        print(f"{p:26s} " + " | ".join(res), flush=True)
    print()

if "H" in SECTIONS:
    print("### H. closed-form failure prediction vs drift-only comparator, item-level Brier score")
    for YEAR in (2020, 2019):
        T = YEAR * 12 + 1
        fr = []
        for p in POPS:
            agg = AGG[p]; rho = float(np.median(icc(window(agg, -10**9, T))))
            S = split2(agg, T, rho); Cs = cal(agg, T, rho)
            t3 = max(budget(C) for C in Cs)
            B = S.v * (1 / S.n + 1 / S.n_fhat); A = S.v * (1 / S.nstar + 1 / S.nstar_fhat)
            Cn = [C.assign(Bc=C.v * (1 / C.n + 1 / C.n_fhat)) for C in Cs]
            tn = max(max(0.0, float(((C.mean_f - C["mean"]) ** 2).mean() - C.Bc.mean())) for C in Cn)
            err = (S.mean_f - S["mean"]).abs()
            fr.append(pd.DataFrame({"pop": p, "n": S.n_all, "disc": S.disc, "in0": (err <= Z * np.sqrt(B)).astype(float),
                                    "p_eq6": 2 * norm.cdf(Z * np.sqrt(B / (A + t3))) - 1,
                                    "p_drift": 2 * norm.cdf(Z * np.sqrt(B / (B + tn))) - 1}))
        F = pd.concat(fr)
        base = F.in0.mean()
        for col in ("p_eq6", "p_drift"):
            F["dec"] = pd.qcut(F[col], 10, labels=False, duplicates="drop")
            tt = F.groupby("dec").agg(pred=(col, "mean"), obs=("in0", "mean"))
            brier = float(((F[col] - F.in0) ** 2).mean())
            print(f"  {YEAR} {col:8s}: decile r={pearsonr(tt.pred, tt.obs)[0]:.3f} MAE={np.abs(tt.pred - tt.obs).mean():.3f} "
                  f"Brier={brier:.4f} (constant {base:.3f}: {float(((base - F.in0) ** 2).mean()):.4f})")
        F["nq"] = F.groupby("pop").n.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
        F["dq"] = F.groupby(["pop", "nq"]).disc.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
        tab = F.groupby(["nq", "dq"]).in0.mean().unstack()
        print(f"  {YEAR} naive coverage by volume tercile (rows) and discount tercile within it (columns):")
        print(tab.round(3).to_string())
    print()

if "I" in SECTIONS:
    print("### I. future-activity thresholds, budget recalibrated at the same threshold (T = 2020)")
    for thr in (5, 10, 50):
        tot = c0 = c3 = 0
        for p in POPS:
            agg, rho = AGG[p], RHO[p]
            S = split2(agg, T0, rho, min_f=thr)
            Cs = [C for C in (split2(agg, T0 - 12 * k, rho, min_f=thr) for k in (3, 2, 1)) if len(C) >= 30]
            t3 = max(budget(C) for C in Cs)
            err = (S.mean_f - S["mean"]).abs()
            c0 += float((err <= Z * np.sqrt(S.v * (1 / S.n + 1 / S.n_fhat))).sum())
            c3 += float((err <= Z * np.sqrt(S.v * (1 / S.nstar + 1 / S.nstar_fhat) + t3)).sum()); tot += len(S)
        print(f"  threshold {thr:2d}: items={tot:,} L0={c0 / tot:.3f} L3 (recalibrated)={c3 / tot:.3f}", flush=True)
    print()

if "J" in SECTIONS:
    from sklearn.ensemble import GradientBoostingRegressor
    print("### J. conformalized quantile regression (gradient boosting), trained on calibration splits only")

    def feats(S, agg, T):
        rec_m = window(agg, T - 6, T)["mean"].reindex(S.index)
        pri_m = window(agg, T - 12, T - 6)["mean"].reindex(S.index)
        first = agg.groupby("item").month.min().reindex(S.index)
        return pd.DataFrame({"logn": np.log(S.n), "lognf": np.log(S.n_fhat), "logmeff": np.log(1 / S.sw2),
                             "v": S.v, "mean": S["mean"], "disc": S.disc, "age": (T - first).astype(float),
                             "trend": (rec_m - pri_m).fillna(0.0), "rec": (rec_m - S["mean"]).fillna(0.0)})
    DROP = [c for c in (sys.argv[2:] if len(sys.argv) > 2 else [])]
    print(f"  features dropped: {DROP or 'none'}")
    for YEAR in [int(y) for y in os.environ.get("CQR_YEARS", "2020,2019").split(",")]:
        T = YEAR * 12 + 1
        tot = 0; cov = 0; isc = 0.0; cov_f = []; isl3 = 0.0; covl3 = 0; iscs = []; worst = []; wsum = 0.0
        for p in POPS:
            agg = AGG[p]; rho = float(np.median(icc(window(agg, -10**9, T))))
            parts = [(split2(agg, T - 12 * k, rho), T - 12 * k) for k in (3, 2, 1)]
            parts = [(C, t) for C, t in parts if len(C) >= 30]
            tr = pd.concat([feats(C, agg, t).assign(y=(C.mean_f - C["mean"]).to_numpy()) for C, t in parts[:-1]]).drop(columns=DROP)
            Cc, tc = parts[-1]
            Xc = feats(Cc, agg, tc).drop(columns=DROP); yc = (Cc.mean_f - Cc["mean"]).to_numpy()
            S = split2(agg, T, rho); Xs = feats(S, agg, T).drop(columns=DROP); ys = (S.mean_f - S["mean"]).to_numpy()
            qs = {}
            for a in (0.025, 0.975):
                m = GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=200, max_depth=3,
                                              learning_rate=0.05, subsample=0.8, random_state=0)
                m.fit(tr.drop(columns="y"), tr.y)
                qs[a] = (m.predict(Xc), m.predict(Xs))
            sc = np.maximum(qs[0.025][0] - yc, yc - qs[0.975][0])
            k = int(np.ceil((len(sc) + 1) * 0.95)) - 1
            qhat = np.sort(sc)[min(k, len(sc) - 1)]
            lo, hi = qs[0.025][1] - qhat, qs[0.975][1] + qhat
            ins = (ys >= lo) & (ys <= hi)
            isv = (hi - lo) + 40 * np.clip(lo - ys, 0, None) + 40 * np.clip(ys - hi, 0, None)
            cen = S["mean"].to_numpy()
            iscs.append((np.minimum(5, cen + hi) - np.maximum(1, cen + lo)) + 40 * np.clip(lo - ys, 0, None)
                        + 40 * np.clip(ys - hi, 0, None))
            worst.append(pd.DataFrame({"disc": S.disc.to_numpy(), "ins": ins}))
            t3 = max(budget(C) for C, _ in parts)
            e = np.abs(ys); h3 = Z * np.sqrt(S.v * (1 / S.nstar + 1 / S.nstar_fhat) + t3)
            flag = (S.disc >= S.disc.quantile(.75)).to_numpy()
            tot += len(S); cov += ins.sum(); isc += isv.sum(); cov_f.append(ins[flag]); wsum += float(np.sum(hi - lo))
            isl3 += float(iscore(h3, e).sum()); covl3 += float((e <= h3).sum())
            print(f"  {YEAR} {p:26s} CQR cov={ins.mean():.3f} flagged={ins[flag].mean():.3f} IS={isv.mean():.3f} "
                  f"width={np.mean(hi - lo):.3f} | L3 cov={float((e <= h3).mean()):.3f} IS={float(iscore(h3, e).mean()):.3f}", flush=True)
        Wd = pd.concat(worst, ignore_index=True)
        Wd["dec"] = pd.qcut(Wd.disc, 10, labels=False, duplicates="drop")
        print(f"  {YEAR} POOLED CQR cov={cov / tot:.3f} flagged={np.concatenate(cov_f).mean():.3f} IS={isc / tot:.3f} width={wsum / tot:.3f} "
              f"IS clipped to [1,5]={np.concatenate(iscs).mean():.3f} worst decile={Wd.groupby('dec').ins.mean().min():.3f} | "
              f"L3 cov={covl3 / tot:.3f} IS={isl3 / tot:.3f}\n", flush=True)
