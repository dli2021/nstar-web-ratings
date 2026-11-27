"""Further analyses reported in Sections 5 to 7 (second set).

  K. Drift-free interleaved test as a table: coverage, flagged coverage, worst
     decile, largest decile error of the closed form, and interval score with
     paired item-bootstrap intervals, including a per-item cluster-robust
     (Liang-Zeger) variance that uses no model of the dependence.
  M. Median rho by era with 95% item-bootstrap intervals, per population.
  Q. Interleaved test: mean d^2 / V by discount decile and the discount gradient
     of naive coverage within volume terciles.
  R. Drift budget calibrated within volume quintiles, and N*_lev by quintile.
  S. Drift-free test with the whole-window estimator of rho and v.
Usage: python run_rev3.py [K|M|Q|R|S]
"""
import itertools, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from nstar import window, icc, nstar, Z

T0 = 2020 * 12 + 1
POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
SEC = sys.argv[1] if len(sys.argv) > 1 else "KMQRS"


def cr_var(h):
    """Cluster-robust variance of each item's mean over its months (CR1)."""
    w = h.assign(mm=0.0)
    n = w.groupby("item").cnt.transform("sum"); S = w.groupby("item").s1.transform("sum")
    w = w.assign(u=(w.s1 - w.cnt * S / n) ** 2)
    g = w.groupby("item").agg(u=("u", "sum"), n=("cnt", "sum"), m=("cnt", "size"))
    return g.u / g.n ** 2 * g.m / (g.m - 1).clip(lower=1)


if "K" in SEC:
    from run_interleave import halves
    print("### K. drift-free interleaved test")
    for direction in ("forward", "reverse"):
        if direction == "forward":
            est = (-10**9, T0); te = (T0, 10**9); cal = (T0 - 48, T0)
        else:
            est = (T0, 10**9); te = (T0 - 48, T0); cal = (T0, 10**9)
        recs = []
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            rho = float(np.median(icc(window(agg, *est))))
            C = halves(agg, *cal, rho); D = halves(agg, *te, rho)
            c_add = max(0.0, float((C.d ** 2).mean() - C.B.mean()))
            w = agg[(agg.month >= te[0]) & (agg.month < te[1])]
            cro = cr_var(w[(w.month % 2) == 1]).reindex(D.index); cre = cr_var(w[(w.month % 2) == 0]).reindex(D.index)
            err = D.d.abs().to_numpy()
            hs = {"naive": Z * np.sqrt(D.B), "N*": Z * np.sqrt(D.V), "additive": Z * np.sqrt(D.B + c_add),
                  "cluster-robust": Z * np.sqrt(cro + cre)}
            hs["uniform"] = hs["naive"] * (hs["N*"].mean() / hs["naive"].mean())
            r = pd.DataFrame({"pop": p, "disc": D.disc.to_numpy(), "pred": 2 * norm.cdf(Z * np.sqrt(D.B / D.V)) - 1})
            r["hi"] = r.disc >= r.disc.quantile(.75)
            for k, h in hs.items():
                h = np.asarray(h, float); r[f"in_{k}"] = err <= h
                r[f"is_{k}"] = 2 * h + 40 * np.clip(err - h, 0, None)
            recs.append(r); del agg
        I = pd.concat(recs, ignore_index=True)
        I["dec"] = pd.qcut(I.disc, 10, labels=False, duplicates="drop")
        rng = np.random.default_rng(41); idx = rng.integers(0, len(I), size=(2000, len(I)))
        base = I["is_N*"].to_numpy()
        print(f"[{direction}] {len(I):,} items")
        for k in ("naive", "N*", "additive", "uniform", "cluster-robust"):
            dec = I.groupby("dec")[f"in_{k}"].mean()
            d = I[f"is_{k}"].to_numpy() - base
            lo, hi = np.quantile(d[idx].mean(1), [.025, .975])
            print(f"  {k:15s} cover={I[f'in_{k}'].mean():.3f} flag={I.loc[I.hi, f'in_{k}'].mean():.3f} "
                  f"worst={dec.min():.3f} calib={np.abs(dec - .95).mean():.4f} IS={I[f'is_{k}'].mean():.4f} "
                  f"IS-IS(N*)={d.mean():+.4f} ({lo:+.4f},{hi:+.4f})")
        tt = I.groupby("dec").agg(pred=("pred", "mean"), obs=("in_naive", "mean"))
        e = (tt.pred - tt.obs)
        print(f"  closed form: mean |error| {e.abs().mean():.4f}; largest |error| {e.abs().max():.4f} "
              f"(decile {int(e.abs().idxmax())}: predicted {tt.pred[e.abs().idxmax()]:.3f}, observed {tt.obs[e.abs().idxmax()]:.3f})")

if "M" in SEC:
    print("\n### M. median rho by era with 95% item-bootstrap intervals")
    rng = np.random.default_rng(7)
    for p in POPS:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        cells = []
        for lo, hi in ((2012, 2016), (2016, 2020), (2020, 2024)):
            r = icc(window(agg, lo * 12 + 1, hi * 12 + 1)).to_numpy()
            b = np.median(r[rng.integers(0, len(r), size=(1000, len(r)))], axis=1)
            cells.append(f"{np.median(r):.3f} ({np.quantile(b, .025):.3f},{np.quantile(b, .975):.3f}) n={len(r)}")
        print(f"  {p:26s} 2012-15: {cells[0]} | 2016-19: {cells[1]} | 2020-23: {cells[2]}", flush=True)
        del agg

def split_halves(agg, lo, hi, rho, key, min_half=10):
    """Two disjoint sets of months of each item, chosen by key(month) in {0, 1}."""
    w = agg[(agg.month >= lo) & (agg.month < hi)]
    k = key(w.month)
    parts = {par: window(w[k == par], -10**9, 10**9) for par in (0, 1)}
    tot = window(w, -10**9, 10**9)
    idx = parts[0].index.intersection(parts[1].index)
    a, b = parts[0].loc[idx], parts[1].loc[idx]
    ok = (a.n >= min_half) & (b.n >= min_half) & (a.m >= 2) & (b.m >= 2)
    a, b = a[ok], b[ok]
    D = pd.DataFrame(index=a.index)
    D["d"] = a["mean"] - b["mean"]
    D["v"] = tot.loc[a.index, "v"]
    D["B"] = D.v * (1 / a.n + 1 / b.n)
    D["V"] = D.v * (1 / nstar(a.n, a.sw2, rho) + 1 / nstar(b.n, b.sw2, rho))
    t = tot.loc[a.index]
    D["disc"] = 1 - nstar(t.n, t.sw2, rho) / t.n
    D["ntot"] = t.n
    return D


if "Q" in SEC:
    print("\n### Q. interleaved test: variance calibration and the discount gradient within volume terciles")
    from run_interleave import halves
    for direction in ("forward", "reverse"):
        est, te = ((-10**9, T0), (T0, 10**9)) if direction == "forward" else ((T0, 10**9), (T0 - 48, T0))
        recs = []
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            rho = float(np.median(icc(window(agg, *est))))
            D = halves(agg, *te, rho)
            err = D.d.abs()
            recs.append(pd.DataFrame({"pop": p, "disc": D.disc, "n": D.n_o + D.n_e, "ratio": D.d ** 2 / D.V,
                                      "in0": err <= Z * np.sqrt(D.B), "ins": err <= Z * np.sqrt(D.V)}))
            del agg
        I = pd.concat(recs, ignore_index=True)
        I["dec"] = pd.qcut(I.disc, 10, labels=False, duplicates="drop")
        g = I.groupby("dec").agg(ratio=("ratio", "mean"), ins=("ins", "mean"))
        print(f"[{direction}] mean d^2/V by discount decile: " + " ".join(f"{x:.2f}" for x in g.ratio)
              + f" | N* coverage by decile min {g.ins.min():.3f} max {g.ins.max():.3f} top {g.ins.iloc[-1]:.3f}")
        I["nq"] = I.groupby("pop").n.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
        I["dq"] = I.groupby(["pop", "nq"]).disc.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
        print("  naive coverage by volume tercile (rows) and discount tercile within it (columns):")
        print(I.groupby(["nq", "dq"]).in0.mean().unstack().round(3).to_string())

if "R" in SEC:
    print("\n### R. drift budget calibrated within quintiles of past volume, and N*_lev by quintile (T = 2020)")
    from run_rev2 import split2, budget
    rows = []
    for p in POPS:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        rho = float(np.median(icc(window(agg, -10**9, T0))))
        S = split2(agg, T0, rho)
        Cs = [split2(agg, T0 - 12 * k, rho) for k in (3, 2, 1)]
        Cs = [C for C in Cs if len(C) >= 30]
        cuts = np.quantile(pd.concat(Cs).n_all, [.2, .4, .6, .8])
        tq = [max(budget(C[np.digitize(C.n_all, cuts) == q]) for C in Cs) for q in range(5)]
        qS = np.digitize(S.n_all, cuts)
        t2 = np.array(tq)[qS]
        nlev = 1 / (1 / S.nstar + t2 / S.v)
        err = (S.mean_f - S["mean"]).abs()
        ins = err <= Z * np.sqrt(S.v * (1 / S.nstar + 1 / S.nstar_fhat) + t2)
        for q in range(5):
            m = qS == q
            rows.append(dict(pop=p, q=q, n=float(S.n_all[m].median()), tau=np.sqrt(tq[q]), nlev=float(nlev[m].median()),
                             cov=float(ins[m].mean()), items=int(m.sum())))
        del agg
    R = pd.DataFrame(rows)
    for q, g in R.groupby("q"):
        print(f"  volume quintile {q}: median n {g.n.min():.0f}-{g.n.max():.0f}; budget {g.tau.min():.2f}-{g.tau.max():.2f} stars; "
              f"median N*_lev {g.nlev.min():.1f}-{g.nlev.max():.1f}; L3 coverage {g['cov'].min():.3f}-{g['cov'].max():.3f}")
    print(f"  pooled coverage with quintile budgets: {np.average(R['cov'], weights=R['items']):.3f}")

if "S" in SEC:
    print("\n### S. drift-free interleaved test with the whole-window estimator (months against the whole window)")
    import nstar as NS
    from nstar import icc_full_window
    from run_interleave import halves
    for direction in ("forward", "reverse"):
        est, te = ((-10**9, T0), (T0, 10**9)) if direction == "forward" else ((T0, 10**9), (T0 - 48, T0))
        tot = ins = tot_hi = ins_hi = 0
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            g = window(agg, *est)
            rho = float(np.median(icc_full_window(g)))
            D = halves(agg, *te, rho)
            Pw = window(agg[(agg.month >= te[0]) & (agg.month < te[1])], -10**9, 10**9).loc[D.index]
            vfull = ((Pw.S2 - Pw.S1 ** 2 / Pw.n) / (Pw.n - 1)).clip(lower=0.05)
            V = vfull * (D.V / D.v)
            ok = (D.d.abs() <= Z * np.sqrt(V))
            hi = D.disc >= D.disc.quantile(.9)
            tot += len(D); ins += int(ok.sum()); tot_hi += int(hi.sum()); ins_hi += int(ok[hi].sum())
            del agg
        print(f"  [{direction}] N* interval with whole-window rho and variance: coverage {ins / tot:.3f}, top discount decile {ins_hi / tot_hi:.3f}")
