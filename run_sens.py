"""Sensitivity and scope analyses (Sections 5 and 7, Table 7).

  A. Item-level dependence: distribution of the untruncated item estimates, their
     association with volume, concentration, age and level, and median rho by era.
  B. Estimator variants for the L3 interval at T = 2020-01-01:
       base         as in the main protocol
       v_corr       v replaced by the bias-corrected n/(n-1) s^2 / (1 - 1/N*) form
       centred      drift budget from the centred second moment Var(d) instead of E[d^2]
       rho_strat    rho estimated within quartiles of arrival concentration
       tau_strat    drift budget calibrated within quartiles of the evidence discount
  C. Evaluation-set eligibility: items eligible at T from past data alone, the share
     that reach the future-activity threshold, their pre-T profile, and coverage
     under future thresholds of 5, 10, 20 and 50 ratings.
  D. Predictive effective sample size N_pred = v / Var(future - past) and the drift
     ceiling v / tau^2.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from nstar import window, icc, nstar, split, prospective_future, Z

T = 2020 * 12 + 1
POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]


def tau2_of(C, vcol="v", centred=False):
    d = C.mean_f - C["mean"]
    m2 = float(d.var()) if centred else float((d ** 2).mean())
    return max(0.0, m2 - float((C[vcol] * (1 / C.nstar + 1 / C.nstar_fhat)).mean()))


def add_vcorr(S):
    f = (S.n - 1) / S.n / (1 - 1 / S.nstar).clip(lower=0.05)
    return S.assign(vc=S.v * f)


def cover(S, var, tau2):
    h = Z * np.sqrt(var * (1 / S.nstar + 1 / S.nstar_fhat) + tau2)
    return (S.mean_f - S["mean"]).abs() <= h


print("### A. item-level dependence (full history; untruncated item estimates)")
print(f"{'population':26s} {'q10':>7s} {'q25':>7s} {'q50':>7s} {'q75':>7s} {'q90':>7s} "
      f"{'sp(logn)':>9s} {'sp(conc)':>9s} {'sp(age)':>8s} {'sp(mean)':>9s}")
era_rows = []
for p in POPS + ["Digital_Music"]:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    g = window(agg, -10**9, 10**9)
    r = icc(g); q = g.loc[r.index]
    first = agg.groupby("item").month.min().reindex(q.index)
    last = agg.groupby("item").month.max().reindex(q.index)
    age = (last - first).astype(float)
    sp = lambda x: spearmanr(r, x)[0]
    qs = np.quantile(r, [.1, .25, .5, .75, .9])
    print(f"{p:26s} " + " ".join(f"{x:+7.3f}" for x in qs)
          + f" {sp(np.log(q.n)):+9.3f} {sp(q.sw2):+9.3f} {sp(age):+8.3f} {sp(q['mean']):+9.3f}")
    eras = {}
    for lo, hi, lab in ((2012, 2016, "2012-15"), (2016, 2020, "2016-19"), (2020, 2024, "2020-23")):
        rr = icc(window(agg, lo * 12 + 1, hi * 12 + 1))
        eras[lab] = (float(np.median(rr)) if len(rr) >= 30 else np.nan, len(rr))
    era_rows.append((p, eras))
    del agg
print("\nmedian rho by era (items qualifying within the era)")
for p, e in era_rows:
    print(f"  {p:26s} " + "  ".join(f"{k}: {v[0]:.4f} ({v[1]:,})" for k, v in e.items()))

print("\n### B. L3 coverage under estimator variants, T = 2020-01-01 (all / flagged)")
B_rows = []
POOL = {}
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    S = add_vcorr(split(agg, T, rho))
    Cs = [add_vcorr(split(agg, T - 12 * k, rho)) for k in (3, 2, 1)]
    Cs = [C for C in Cs if len(C) >= 30]
    hi = S.disc >= S.disc.quantile(.75)
    out = {}
    out["base"] = cover(S, S.v, max(tau2_of(C) for C in Cs))
    out["v_corr"] = cover(S, S.vc, max(tau2_of(C, "vc") for C in Cs))
    out["centred"] = cover(S, S.v, max(tau2_of(C, centred=True) for C in Cs))
    # rho within quartiles of concentration, estimated on pre-T data
    gP = window(agg, -10**9, T); rP = icc(gP); qP = gP.loc[rP.index]
    cuts = np.quantile(qP.sw2, [.25, .5, .75])
    rq = [float(np.median(rP[np.digitize(qP.sw2, cuts) == k])) for k in range(4)]
    def restrat(D):
        k = np.digitize(D.sw2, cuts); rr = np.array(rq)[k]
        D = D.copy(); D["nstar"] = nstar(D.n, D.sw2, rr)
        return D
    Sq, Cq = restrat(S), [restrat(C) for C in Cs]
    out["rho_strat"] = cover(Sq, Sq.v, max(tau2_of(C) for C in Cq))
    # drift budget within quartiles of the evidence discount
    dcuts = np.quantile(pd.concat(Cs).disc, [.25, .5, .75])
    t2q = np.zeros(4)
    for k in range(4):
        t2q[k] = max(tau2_of(C[np.digitize(C.disc, dcuts) == k]) for C in Cs)
    out["tau_strat"] = cover(S, S.v, t2q[np.digitize(S.disc, dcuts)])
    row = {"pop": p, "items": len(S), "rho_q": rq, "tau_q": np.sqrt(t2q).round(3).tolist()}
    for k, ins in out.items():
        row[k] = (float(ins.mean()), float(ins[hi].mean()))
        POOL.setdefault(k, []).append((ins.to_numpy(), hi.to_numpy()))
    B_rows.append(row)
    print(f"{p:26s} " + " ".join(f"{k}={v[0]:.3f}/{v[1]:.3f}" for k, v in row.items() if isinstance(v, tuple))
          + f"  rho by conc. quartile={[round(x, 3) for x in rq]} tau by disc. quartile={row['tau_q']}", flush=True)
    del agg

print("\npooled over populations (all / flagged):")
for k, parts in POOL.items():
    a = np.concatenate([x for x, _ in parts]); f = np.concatenate([x[h] for x, h in parts])
    print(f"  {k:10s} {a.mean():.3f} / {f.mean():.3f}  ({len(a):,} items)")

print("\n### C. eligibility: items with >=20 past ratings and a trailing-12-month forecast at T")
print(f"{'population':26s} {'eligible':>8s} {'no-recent':>9s} {'evaluated':>9s} {'share':>6s} | medians included vs excluded: "
      f"n_P, discount, mean, age(mo), n_hat_F")
C_rows = []
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    P = window(agg, -10**9, T); P = P[P.n >= 20]
    fut = prospective_future(agg, T, rho)
    F = window(agg, T, T + 12)
    no_recent = len(P.index.difference(fut.index))
    E = P.index.intersection(fut.index)
    nF = F.n.reindex(E).fillna(0)
    first = agg.groupby("item").month.min().reindex(E)
    disc = 1 - nstar(P.n[E], P.sw2[E], rho) / P.n[E]
    inc = nF >= 20
    def med(x): return f"{np.median(x[inc]):.2f}/{np.median(x[~inc]):.2f}"
    print(f"{p:26s} {len(E)+no_recent:8d} {no_recent:9d} {int(inc.sum()):9d} {inc.mean():6.1%} | "
          f"n {med(P.n[E])}  disc {med(disc)}  mean {med(P['mean'][E])}  age {med((T - first).astype(float))}  "
          f"nF_hat {med(fut.n_fhat[E])}")
    C_rows.append(dict(pop=p, eligible=len(E) + no_recent, no_recent=no_recent, evaluated=int(inc.sum())))
    del agg
print(f"  total: eligible {sum(r['eligible'] for r in C_rows):,}, no recent review {sum(r['no_recent'] for r in C_rows):,}, "
      f"evaluated {sum(r['evaluated'] for r in C_rows):,}")
print("\ncoverage (L0 / L3, all items) by the future-activity threshold used to define the evaluation set")
THR = {}
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    Cs = [split(agg, T - 12 * k, rho) for k in (3, 2, 1)]
    t2 = max(tau2_of(C) for C in Cs if len(C) >= 30)
    res = []
    for thr in (5, 10, 20, 50):
        P = window(agg, -10**9, T); P = P[P.n >= 20]
        F = window(agg, T, T + 12); F = F[F.n >= thr]
        fut = prospective_future(agg, T, rho)
        idx = P.index.intersection(F.index).intersection(fut.index)
        ns = nstar(P.n[idx], P.sw2[idx], rho)
        nfs = fut.nstar_fhat[idx]
        err = (F["mean"][idx] - P["mean"][idx]).abs()
        v = P.v[idx]
        c0 = (err <= Z * np.sqrt(v * (1 / P.n[idx] + 1 / fut.n_fhat[idx]))).mean()
        # the realised future window is smaller than forecast for low thresholds; use the realised count
        # for the sampling term of the future mean only through N*_F forecast, as in the main protocol
        c3 = (err <= Z * np.sqrt(v * (1 / ns + 1 / nfs) + t2)).mean()
        res.append(f"thr {thr:2d}: n={len(idx):5d} L0={c0:.3f} L3={c3:.3f}")
        THR.setdefault(thr, []).append((len(idx), c0, c3))
    print(f"  {p:26s} " + " | ".join(res), flush=True)
    del agg
for thr, parts in THR.items():
    w = np.array([x[0] for x in parts]); c0 = np.array([x[1] for x in parts]); c3 = np.array([x[2] for x in parts])
    print(f"  pooled thr {thr:2d}: items={w.sum():,} L0={np.sum(w * c0) / w.sum():.3f} L3={np.sum(w * c3) / w.sum():.3f}")

print("\n### D. predictive effective sample size at T = 2020-01-01 (L2 and L3 budgets)")
print(f"{'population':26s} {'med n':>7s} {'med N*':>7s} {'med Npred(L2)':>13s} {'med Npred(L3)':>13s} "
      f"{'med v/tau2(L2)':>14s} {'med v/tau2(L3)':>14s} {'share drift(L3)':>15s}")
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    S = split(agg, T, rho)
    Cs = [split(agg, T - 12 * k, rho) for k in (3, 2, 1)]
    t = [tau2_of(C) for C in Cs if len(C) >= 30]
    t2, t3 = t[-1], max(t)
    samp = S.v * (1 / S.nstar + 1 / S.nstar_fhat)
    npred2 = S.v / (samp + t2); npred3 = S.v / (samp + t3)
    share = t3 / (samp + t3)
    print(f"{p:26s} {S.n.median():7.0f} {S.nstar.median():7.0f} {npred2.median():13.1f} {npred3.median():13.1f} "
          f"{(S.v / t2).median():14.1f} {(S.v / t3).median():14.1f} {share.median():15.2f}", flush=True)
    del agg
