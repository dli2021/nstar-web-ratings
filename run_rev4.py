"""Further analyses reported in Sections 5 to 7 (third set).

  T. A local-level (random-walk) state-space baseline per item. Monthly means are
     observations of a level that moves by a random walk with variance q per month;
     the observation variance is rho v + (1 - rho) v / n_j (month effect plus
     sampling noise), or v / n_j when rho = 0. q is chosen per population on the
     calibration splits only. The forecast of next year's mean is the filtered
     level at T; its variance is the filtered variance, the random-walk growth over
     the next twelve months, and the sampling variance of next year's mean.
  U. Power of the drift-free test: the interleaved test with rho multiplied by 0.5 and 2.
  V. Evidence about next year's level, N*_lev, for every test year.
  W. L0, L1 and L3 coverage for the median, mean and pooled estimators of rho.
  X. Signed bursts: slope of month deviation on log volume, busiest-month deviation.
  Y. rho after removing population-month means (platform-wide shocks).
  Z. N*_lev under the local-level forecaster.
  A. Drift-free test with the mean and pooled estimators of rho.
  F. The single-month example of Section 3.2.
  G. Evidence about the present with AR(1) month effects (Table 2 populations, Figure 1 item).
  P. Proposition 4 spread on every item eligible at T, against the measured gains.
  L. Half-year rating-change alerts per item-year: n, N*, N* with AR(1) month effects, uniform
     widening and additive terms, with detection power and item-cluster bootstrap intervals.
  I. Drift-free test with AR(1) month effects, median and pooled estimators.
Usage: python run_rev4.py [T|U|V|W|X|Y|Z|A|F|L|G|P|I]
"""
import sys
import numpy as np
import pandas as pd
from nstar import window, icc, nstar, prospective_future, Z

POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
SEC = sys.argv[1] if len(sys.argv) > 1 else "TUVW"
QGRID = np.array([0.0, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 1.2e-2])
GROW = sum(((12 - k + 1) / 12) ** 2 for k in range(1, 13))       # random-walk growth of a 12-month average


def evalset(agg, T, rho, min_n=20):
    P = window(agg, -10**9, T); P = P[P.n >= min_n]
    F = window(agg, T, T + 12); F = F[F.n >= min_n]
    fut = prospective_future(agg, T, rho)
    idx = P.index.intersection(F.index).intersection(fut.index)
    return idx, P, F, fut


def kalman(agg, T, idx, v, rho, qs):
    """Filtered level and variance at T for each item, for every q in qs (vectorised over q)."""
    w = agg[(agg.month < T) & agg.item.isin(idx)].sort_values(["item", "month"])
    out_m = {}; out_p = {}
    for it, g in w.groupby("item", sort=False):
        vv = v[it]
        mo = g.month.to_numpy(); y = (g.s1 / g.cnt).to_numpy(); n = g.cnt.to_numpy(float)
        R = rho * vv + (1 - rho) * vv / n
        m = np.full(len(qs), y[0]); P = np.full(len(qs), R[0])
        for k in range(1, len(y)):
            P = P + qs * (mo[k] - mo[k - 1])
            K = P / (P + R[k])
            m = m + K * (y[k] - m); P = (1 - K) * P
        P = P + qs * (T - 1 - mo[-1])                               # months without reviews up to T
        out_m[it] = m; out_p[it] = P
    return out_m, out_p


def ll_frame(agg, T, rho, qs):
    idx, P, F, fut = evalset(agg, T, rho)
    m, p = kalman(agg, T, idx, P.v, rho, qs)
    M = np.vstack([m[i] for i in idx]); Pp = np.vstack([p[i] for i in idx])
    v = P.v[idx].to_numpy()[:, None]
    nsf = (fut.nstar_fhat[idx] if rho > 0 else fut.n_fhat[idx]).to_numpy()[:, None]
    V = Pp + GROW * qs[None, :] + v / nsf
    y = F["mean"][idx].to_numpy()[:, None]
    h = Z * np.sqrt(V)
    IS = 2 * h + 40 * np.clip(np.abs(y - M) - h, 0, None)
    cov = np.abs(y - M) <= h
    disc = (1 - nstar(P.n[idx], P.sw2[idx], max(rho, 1e-9)) / P.n[idx]).to_numpy()
    return IS, cov, disc


if "T" in SEC:
    print("### T. local-level state-space baseline")
    for YEAR in (2018, 2019, 2020, 2021):
        T = YEAR * 12 + 1
        res = {}
        for lab in ("LL (with rho)", "LL (rho = 0)"):
            tot = cv = isum = 0.0; flags = []
            for p in POPS:
                agg = pd.read_parquet(f"agg/{p}.parquet")
                rho_hat = float(np.median(icc(window(agg, -10**9, T))))
                rho = rho_hat if lab == "LL (with rho)" else 0.0
                # choose q on the three calibration splits pooled, by mean interval score
                cal_is = []
                for k in (3, 2, 1):
                    ISc, _, _ = ll_frame(agg, T - 12 * k, rho, QGRID)
                    cal_is.append(ISc)
                qi = int(np.argmin(np.vstack(cal_is).mean(0)))
                IS, cov, disc = ll_frame(agg, T, rho, QGRID[[qi]])
                hi = disc >= np.quantile(disc, .75)
                tot += len(IS); cv += cov.sum(); isum += IS.sum(); flags.append(cov[hi, 0])
                del agg
            res[lab] = (cv / tot, np.concatenate(flags).mean(), isum / tot, int(tot))
        print(f"  {YEAR}: " + " | ".join(f"{k}: cover {a:.3f} flagged {b:.3f} IS {c:.3f} (items {d:,})" for k, (a, b, c, d) in res.items()),
              flush=True)

if "U" in SEC:
    from run_interleave import halves
    print("\n### U. drift-free interleaved test with rho scaled by 0.5, 1 and 2")
    T0 = 2020 * 12 + 1
    for direction in ("forward", "reverse"):
        est, te = ((-10**9, T0), (T0, 10**9)) if direction == "forward" else ((T0, 10**9), (T0 - 48, T0))
        for mult in (0.5, 1.0, 2.0):
            recs = []
            for p in POPS:
                agg = pd.read_parquet(f"agg/{p}.parquet")
                rho = mult * float(np.median(icc(window(agg, *est))))
                D = halves(agg, *te, rho)
                recs.append(pd.DataFrame({"disc": D.disc, "ins": D.d.abs() <= Z * np.sqrt(D.V)}))
                del agg
            I = pd.concat(recs, ignore_index=True)
            I["dec"] = pd.qcut(I.disc.rank(method="first"), 10, labels=False)
            g = I.groupby("dec").ins.mean()
            print(f"  [{direction}] rho x {mult}: N* coverage {I.ins.mean():.3f}; by decile min {g.min():.3f} max {g.max():.3f} "
                  f"top {g.iloc[-1]:.3f}; mean |coverage - 0.95| over deciles {np.abs(g - .95).mean():.4f}", flush=True)

if "V" in SEC:
    from run_rev2 import split2, budget
    print("\n### V. N*_lev (median per population) by test year, conservative and recent budgets")
    for YEAR in (2018, 2019, 2020, 2021):
        T = YEAR * 12 + 1
        c3, c2 = [], []
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            rho = float(np.median(icc(window(agg, -10**9, T))))
            S = split2(agg, T, rho)
            Cs = [C for C in (split2(agg, T - 12 * k, rho) for k in (3, 2, 1)) if len(C) >= 30]
            t3 = max(budget(C) for C in Cs); t2 = budget(Cs[-1])
            c3.append(float((1 / (1 / S.nstar + t3 / S.v)).median())); c2.append(float((1 / (1 / S.nstar + t2 / S.v)).median()))
            del agg
        print(f"  {YEAR}: conservative {min(c3):.1f} to {max(c3):.1f}; recent {min(c2):.1f} to {max(c2):.1f}", flush=True)

if "W" in SEC:
    from run_rev2 import split2, budget
    print("\n### W. pooled L0, L1 and L3 coverage under the median, mean and pooled estimators of rho (T = 2020)")
    T0 = 2020 * 12 + 1
    acc = {k: [0, 0, 0, 0] for k in ("median", "mean", "pooled")}
    for p in POPS:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        g = window(agg, -10**9, T0); r = icc(g); q = g.loc[r.index]
        ssb = (q.sum_q - q.sum_qy).sum(); ssw = (q.S2 - q.sum_q).sum()
        dfb = (q.m - q.Y).sum(); dfw = (q.n - q.m).sum(); k0 = (q.n - q.sum_hy).sum() / dfb
        msb, msw = ssb / dfb, ssw / dfw
        for lab, rho in (("median", float(np.median(r))), ("mean", float(r.mean())),
                         ("pooled", float((msb - msw) / (msb + (k0 - 1) * msw)))):
            S = split2(agg, T0, rho)
            Cs = [C for C in (split2(agg, T0 - 12 * k, rho) for k in (3, 2, 1)) if len(C) >= 30]
            t3 = max(budget(C) for C in Cs)
            err = (S.mean_f - S["mean"]).abs()
            A = S.v * (1 / S.nstar + 1 / S.nstar_fhat); B = S.v * (1 / S.n + 1 / S.n_fhat)
            a = acc[lab]
            a[0] += len(S); a[1] += float((err <= Z * np.sqrt(B)).sum())
            a[2] += float((err <= Z * np.sqrt(A)).sum()); a[3] += float((err <= Z * np.sqrt(A + t3)).sum())
        del agg
    for lab, a in acc.items():
        print(f"  {lab:7s}: L0 {a[1] / a[0]:.3f}  L1 {a[2] / a[0]:.3f}  L3 {a[3] / a[0]:.3f}  ({a[0]:,} items)")

ALLPOPS = ["All_Beauty", "Digital_Music", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
           "Software", "Video_Games", "Yelp"]

if "X" in SEC:
    print("\n### X. signed bursts: do busy months rate differently? (qualifying items, whole window)")
    print("  slope of a month's deviation from its item-year mean on log volume (centred within item-year),")
    print("  item-clustered SE; and the mean deviation of each item-year's busiest month")
    for p in ALLPOPS:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        keep = icc(window(agg, -10**9, 10**9)).index
        w = agg[agg.item.isin(keep)].copy()
        w["yr"] = (w.month - 1) // 12
        g = w.groupby(["item", "yr"])
        w["mu"] = g.s1.transform("sum") / g.cnt.transform("sum")
        w["k"] = g.cnt.transform("size")
        w = w[w.k >= 2]
        g = w.groupby(["item", "yr"])
        w["d"] = w.s1 / w.cnt - w.mu
        w["lx"] = np.log(w.cnt.astype(float)); w["x"] = w.lx - g.lx.transform("mean")
        sxx = float((w.x ** 2).sum()); b = float((w.x * w.d).sum()) / sxx
        e = w.d - b * w.x
        u = (w.x * e).groupby(w.item).sum()
        se = float(np.sqrt((u ** 2).sum())) / sxx
        top = w.loc[w.groupby(["item", "yr"]).cnt.idxmax()]
        dev = float(top.d.mean()); sdev = float(top.d.groupby(top.item).mean().std() / np.sqrt(top.item.nunique()))
        print(f"  {p:26s} items {len(keep):6,d}  slope {b:+.4f} (SE {se:.4f}, z {b / se:+.1f})  "
              f"busiest-month deviation {dev:+.4f} (SE {sdev:.4f})", flush=True)
        del agg, w

if "Y" in SEC:
    print("\n### Y. median within-year rho before and after removing each population's month means (whole window)")
    for p in ALLPOPS:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        r0 = icc(window(agg, -10**9, 10**9))
        c = agg.groupby("month").s1.transform("sum") / agg.groupby("month").cnt.transform("sum")
        a2 = agg.assign(s1=agg.s1 - agg.cnt * c, s2=agg.s2 - 2 * c * agg.s1 + agg.cnt * c ** 2)
        r1 = icc(window(a2, -10**9, 10**9))
        print(f"  {p:26s} raw {np.median(r0):.4f}  after removing population-month means {np.median(r1):.4f}  "
              f"(items {len(r0):,})", flush=True)
        del agg, a2

if "Z" in SEC:
    print("\n### Z. N*_lev under the local-level forecaster: v / (filtered level variance + 12-month growth)")
    for YEAR in (2018, 2019, 2020, 2021):
        T = YEAR * 12 + 1
        med = []
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            rho = float(np.median(icc(window(agg, -10**9, T))))
            cal_is = [ll_frame(agg, T - 12 * k, rho, QGRID)[0] for k in (3, 2, 1)]
            q = QGRID[int(np.argmin(np.vstack(cal_is).mean(0)))]
            idx, P, F, fut = evalset(agg, T, rho)
            m, pv = kalman(agg, T, idx, P.v, rho, np.array([q]))
            lev = np.array([pv[i][0] for i in idx]) + GROW * q
            med.append(float(np.median(P.v[idx].to_numpy() / lev)))
            del agg
        print(f"  {YEAR}: median N*_lev (LL) {min(med):.1f} to {max(med):.1f}", flush=True)

if "A" in SEC:
    from run_interleave import halves
    print("\n### A. drift-free interleaved test with the mean and pooled estimators of rho")
    T0 = 2020 * 12 + 1
    for direction in ("forward", "reverse"):
        est, te = ((-10**9, T0), (T0, 10**9)) if direction == "forward" else ((T0, 10**9), (T0 - 48, T0))
        recs = {k: [] for k in ("median", "mean", "pooled")}
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            g = window(agg, *est); r = icc(g); q = g.loc[r.index]
            msb = (q.sum_q - q.sum_qy).sum() / (q.m - q.Y).sum(); msw = (q.S2 - q.sum_q).sum() / (q.n - q.m).sum()
            k0 = (q.n - q.sum_hy).sum() / (q.m - q.Y).sum()
            for lab, rho in (("median", float(np.median(r))), ("mean", float(r.mean())),
                             ("pooled", float((msb - msw) / (msb + (k0 - 1) * msw)))):
                D = halves(agg, *te, rho)
                recs[lab].append(pd.DataFrame({"disc": D.disc, "ins": D.d.abs() <= Z * np.sqrt(D.V)}))
            del agg
        for lab, L in recs.items():
            I = pd.concat(L, ignore_index=True)
            I["dec"] = pd.qcut(I.disc.rank(method="first"), 10, labels=False)
            g = I.groupby("dec").ins.mean()
            print(f"  [{direction}] {lab:6s}: N* coverage {I.ins.mean():.3f}; deciles {g.min():.3f} to {g.max():.3f}, top {g.iloc[-1]:.3f}", flush=True)

if "F" in SEC:
    print("\n### F. single-month example of Section 3.2: N* of one month of n reviews at rho = 0.03")
    for n in (20, 1000):
        print(f"  n = {n:5d}: N* = {1 / (0.03 + 0.97 / n):.1f}")

def ar1_r(agg, lo, hi, rho, min_m=3):
    """Correlation r of adjacent month effects under AR(1) (corr r^|j-k| within a calendar year), by moments:
    E[e_j e_k / v] = rho r^|j-k| + c for item-year-centred month means e; c is taken from lags 6 to 11 and
    r in [0, 0.95] is fitted by least squares to lags 1 to 3."""
    w = agg[(agg.month >= lo) & (agg.month < hi)].copy()
    w["yr"] = (w.month - 1) // 12; w["mo"] = (w.month - 1) % 12
    g = w.groupby(["item", "yr"])
    w["k"] = g.cnt.transform("size")
    w = w[w.k >= min_m].copy()
    g = w.groupby(["item", "yr"])
    ny = g.cnt.transform("sum").astype(float)
    mu = g.s1.transform("sum") / ny
    vy = ((g.s2.transform("sum") - g.s1.transform("sum") ** 2 / ny) / (ny - 1)).clip(lower=0.05)
    w["e"] = (w.s1 / w.cnt - mu) / np.sqrt(vy)
    w = w.sort_values(["item", "yr", "mo"])
    M = w.pivot_table(index=["item", "yr"], columns="mo", values="e")
    X = M.to_numpy()
    C = {}
    for L in range(1, 12):
        p = X[:, :-L] * X[:, L:]
        C[L] = np.nanmean(p)
    far = np.mean([C[L] for L in range(6, 12)])
    grid = np.linspace(0, .95, 96)
    loss = [sum((C[L] - far - rho * g ** L) ** 2 for L in (1, 2, 3)) for g in grid]
    r = float(grid[int(np.argmin(loss))])
    return r, [round((C[L] - far) / rho, 3) for L in (1, 2, 3, 4)]


def var_ar(cnt, rho, r):
    """Model variance (in units of v) of first-half minus second-half mean for 12-column month counts, AR(1) month effects."""
    J = np.arange(12)
    Rm = r ** np.abs(J[:, None] - J[None, :])
    A = cnt.copy(); A[:, 6:] = 0
    B = cnt.copy(); B[:, :6] = 0
    nA = A.sum(1); nB = B.sum(1)
    wA = A / nA[:, None]; wB = B / nB[:, None]
    q = lambda a, b: np.einsum("ij,jk,ik->i", a, Rm, b)
    return rho * (q(wA, wA) + q(wB, wB) - 2 * q(wA, wB)) + (1 - rho) * (1 / nA + 1 / nB)


if "L" in SEC:
    from run_rev3 import split_halves
    print("\n### L. half-year alerts per item-year: n, N*, N* with AR(1) month effects, uniform widening and additive terms")
    print("  (items with at least 10 ratings and 2 active months in each half; rho, r and additive terms from the other period)")
    key = lambda m: (((m - 1) % 12) // 6).astype(int)
    T0 = 2020 * 12 + 1
    FWD, REV = (2020, 2021, 2022), (2016, 2017, 2018, 2019)
    for direction in ("forward", "reverse"):
        est = (-10**9, T0) if direction == "forward" else (T0, 10**9)
        tys, cys = (FWD, REV) if direction == "forward" else (REV, FWD)
        recs = []
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            rho = float(np.median(icc(window(agg, *est))))
            r1, obs = ar1_r(agg, *est, rho)
            print(f"  {p:26s} rho {rho:.4f}  AR(1) r fitted to lags 1-3: {r1:.2f}; observed correlation at lags 1-4: {obs}", flush=True)

            def sh(y):
                lo, hi = y * 12 + 1, (y + 1) * 12 + 1
                mo = agg.month[(agg.month >= lo) & (agg.month < hi)]
                if mo.empty or key(mo).nunique() < 2:
                    return None
                D = split_halves(agg, lo, hi, rho, key)
                if len(D) == 0:
                    return None
                sub = agg[(agg.month >= lo) & (agg.month < hi) & agg.item.isin(D.index)]
                cm = sub.assign(mo=(sub.month - 1) % 12).pivot_table(index="item", columns="mo", values="cnt", aggfunc="sum", fill_value=0)
                cm = cm.reindex(columns=range(12), fill_value=0).loc[D.index].to_numpy(float)
                D = D.copy(); D["VAR"] = D.v.to_numpy() * var_ar(cm, rho, r1)
                return D
            Cc = pd.concat([x for x in (sh(y) for y in cys) if x is not None])
            c_add = max(0.0, float((Cc.d ** 2).mean() - Cc.B.mean()))
            c_star = max(0.0, float((Cc.d ** 2).mean() - Cc.V.mean()))
            for y in tys:
                D = sh(y)
                if D is None:
                    continue
                recs.append(pd.DataFrame({"item": p + ":" + D.index.astype(str), "disc": D.disc.to_numpy(), "d": D.d.to_numpy(),
                                          "h_naive": Z * np.sqrt(D.B.to_numpy()), "h_N*": Z * np.sqrt(D.V.to_numpy()),
                                          "h_N* AR(1)": Z * np.sqrt(D.VAR.to_numpy()),
                                          "h_additive": Z * np.sqrt((D.B + c_add).to_numpy()),
                                          "h_N*+additive": Z * np.sqrt((D.V + c_star).to_numpy())}))
            del agg
        I = pd.concat(recs, ignore_index=True)
        I["pop"] = I.item.str.split(":").str[0]
        fac = I.groupby("pop")["h_N*"].transform("mean") / I.groupby("pop")["h_naive"].transform("mean")
        I["h_uniform"] = I["h_naive"] * fac                      # one factor per population, equal mean width to N*
        I["dec"] = pd.qcut(I.disc.rank(method="first"), 10, labels=False)
        top = I.dec == 9
        print(f"[{direction}] {len(I):,} item-years, {I.item.nunique():,} items")
        err = I.d.abs().to_numpy(); isk = {}
        for k in ("naive", "uniform", "N*", "N* AR(1)", "additive", "N*+additive"):
            h = I[f"h_{k}"].to_numpy(); isk[k] = 2 * h + 40 * np.clip(err - h, 0, None)
            al = err > h
            dec = pd.Series(al).groupby(I.dec).mean()
            pw = {sft: float((np.abs(I.d[top] + sft) > I[f"h_{k}"][top]).mean()) for sft in (0.25, 0.5)}
            print(f"  {k:12s} alert rate all {al.mean():.3f}, top decile {dec.iloc[-1]:.3f}, deciles {dec.min():.3f} to {dec.max():.3f}; "
                  f"top-decile power at +0.25 stars {pw[0.25]:.3f}, at +0.5 {pw[0.5]:.3f}; IS {isk[k].mean():.4f}", flush=True)
        rng = np.random.default_rng(0)
        u, inv = np.unique(I.item.to_numpy(), return_inverse=True)
        for a_, b_ in (("N*", "uniform"), ("N* AR(1)", "N*"), ("N* AR(1)", "N*+additive"), ("N*+additive", "additive")):
            dif = isk[a_] - isk[b_]
            s_ = np.bincount(inv, weights=dif); c_ = np.bincount(inv)
            bs = [s_[pk].sum() / c_[pk].sum() for pk in (rng.integers(0, len(u), len(u)) for _ in range(500))]
            print(f"  IS {a_} minus {b_}: {dif.mean():+.4f} (500 item-cluster bootstrap resamples: {np.quantile(bs, .025):+.4f} to {np.quantile(bs, .975):+.4f})", flush=True)
        # size-adjusted comparison: each interval rescaled by one factor so that its overall alert rate is 5%
        # (this uses test-period outcomes, so it is a power comparison at equal size, not a deployable rule)
        print("  matched size: every interval rescaled to a 5% overall alert rate")
        for k in ("naive", "N*", "N* AR(1)", "N*+additive"):
            h = I[f"h_{k}"].to_numpy()
            c = float(np.quantile(err / h, .95))
            hh = c * h; al = err > hh
            dec = pd.Series(al).groupby(I.dec).mean()
            pw = {sft: float((np.abs(I.d.to_numpy() + sft) > hh).mean()) for sft in (0.1, 0.25)}
            pwt = float((np.abs(I.d[top].to_numpy() + 0.25) > hh[top.to_numpy()]).mean())
            print(f"    {k:12s} scale {c:.2f}: alert-rate range over deciles {dec.min():.3f} to {dec.max():.3f} (top {dec.iloc[-1]:.3f}); "
                  f"power overall at +0.1 stars {pw[0.1]:.3f}, at +0.25 {pw[0.25]:.3f}; top-decile power at +0.25 {pwt:.3f}", flush=True)

if "G" in SEC:
    print("\n### G. evidence about the present with AR(1) month effects within a year (whole window, qualifying items)")
    FIG1_ITEM = "B00BGA9WK2"                     # the Figure 1 item (run_facts.py)
    J = np.arange(12); 
    for p in ["All_Beauty", "Digital_Music", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
              "Software", "Video_Games", "Yelp"]:
        agg = pd.read_parquet(f"agg/{p}.parquet")
        g = window(agg, -10**9, 10**9); r_ = icc(g); q = g.loc[r_.index]
        rho = float(np.median(r_))
        r1, _ = ar1_r(agg, -10**9, 10**9, rho)
        Rm = r1 ** np.abs(J[:, None] - J[None, :])
        w = agg[agg.item.isin(q.index)]
        w = w.assign(yr=(w.month - 1) // 12, mo=(w.month - 1) % 12)
        cm = w.pivot_table(index=["item", "yr"], columns="mo", values="cnt", aggfunc="sum", fill_value=0)
        cm = cm.reindex(columns=range(12), fill_value=0)
        it = cm.index.get_level_values(0)
        W = cm.to_numpy(float) / q.n.reindex(it).to_numpy()[:, None]
        quad = pd.Series(np.einsum("ij,jk,ik->i", W, Rm, W), index=it).groupby(level=0).sum().reindex(q.index)
        ns0 = nstar(q.n, q.sw2, rho); nsa = 1 / (rho * quad + (1 - rho) / q.n)
        d0 = 1 - ns0 / q.n; da = 1 - nsa / q.n
        print(f"  {p:26s} r {r1:.2f}: median discount {d0.median():.3f} -> {da.median():.3f}; 90th pct {d0.quantile(.9):.3f} -> {da.quantile(.9):.3f}", flush=True)
        if p == "Video_Games" and FIG1_ITEM in q.index:
            print(f"    Figure 1 item: N* {ns0[FIG1_ITEM]:.0f} -> {nsa[FIG1_ITEM]:.0f} with AR(1) months; its discount "
                  f"{d0[FIG1_ITEM]:.3f} exceeds that of {int((d0 < d0[FIG1_ITEM]).sum()):,} of {len(d0):,} qualifying items", flush=True)
        del agg

if "P" in SEC:
    import itertools
    from scipy.stats import spearmanr
    from run_rev2 import split2, budget
    print("\n### P. Proposition 4 spread of V/B on every item a platform can score at T (>= 20 past ratings and a volume")
    print("  forecast; no condition on future ratings), against the gains measured on the evaluation set")
    G = pd.read_csv("results/out_prop4_diag.csv")
    rows = []
    for YEAR in (2018, 2019, 2020, 2021):
        T = YEAR * 12 + 1
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            rho = float(np.median(icc(window(agg, -10**9, T))))
            P = window(agg, -10**9, T); P = P[P.n >= 20]
            fut = prospective_future(agg, T, rho)
            idx = P.index.intersection(fut.index); P = P.loc[idx]; f = fut.loc[idx]
            Cs = [C for C in (split2(agg, T - 12 * k, rho) for k in (3, 2, 1)) if len(C) >= 30]
            t3 = max(budget(C) for C in Cs)
            A = P.v * (1 / nstar(P.n, P.sw2, rho) + 1 / f.nstar_fhat); B = P.v * (1 / P.n + 1 / f.n_fhat)
            R = ((A + t3) / B).to_numpy()
            rows.append(dict(pop=p, year=YEAR, eligible=len(idx), spread_elig=float(np.quantile(R, .9) / np.quantile(R, .1))))
            del agg
    E = pd.DataFrame(rows).merge(G, on=["pop", "year"])
    print(f"  spread on eligible items: {E.spread_elig.min():.2f} to {E.spread_elig.max():.2f} "
          f"(on the evaluation set: {E.spread_unif.min():.2f} to {E.spread_unif.max():.2f}); eligible items {E.eligible.min():,} to {E.eligible.max():,}")
    for col in ("gain_flag", "gain_dce"):
        s_ = spearmanr(E.spread_elig, E[col])
        print(f"  over {len(E)} population-years: Spearman(spread on eligible items, {col}) = {s_[0]:.2f}")
    for y, g in E.groupby("year"):
        x = g.spread_elig.to_numpy()
        out = []
        for col in ("gain_flag", "gain_dce"):
            yv = g[col].to_numpy(); obs = spearmanr(x, yv)[0]
            perms = [spearmanr(x, yv[list(pp)])[0] for pp in itertools.permutations(range(len(yv)))]
            out.append(f"{col} {obs:.2f} (exact p={np.mean(np.abs(perms) >= abs(obs) - 1e-12):.3f})")
        print(f"  {y}: " + "; ".join(out) + f"; spread {x.min():.2f} to {x.max():.2f}", flush=True)

def var_ar_parity(agg, lo, hi, items, rho, r):
    """Model variance (units of v) of odd-month minus even-month mean, AR(1) month effects within a calendar year."""
    J = np.arange(12); Rm = r ** np.abs(J[:, None] - J[None, :])
    w = agg[(agg.month >= lo) & (agg.month < hi) & agg.item.isin(items)]
    w = w.assign(yr=(w.month - 1) // 12, mo=(w.month - 1) % 12)
    cm = w.pivot_table(index=["item", "yr"], columns="mo", values="cnt", aggfunc="sum", fill_value=0)
    cm = cm.reindex(columns=range(12), fill_value=0)
    it = cm.index.get_level_values(0); X = cm.to_numpy(float)
    odd = ((J + 1) % 2 == 1)                                  # calendar months 1, 3, ..., 11
    A = X * odd; B = X * ~odd
    nA = pd.Series(A.sum(1), index=it).groupby(level=0).transform("sum").to_numpy()
    nB = pd.Series(B.sum(1), index=it).groupby(level=0).transform("sum").to_numpy()
    wA = A / nA[:, None]; wB = B / nB[:, None]
    q = lambda a, b: np.einsum("ij,jk,ik->i", a, Rm, b)
    s = pd.Series(q(wA, wA) + q(wB, wB) - 2 * q(wA, wB), index=it).groupby(level=0).sum()
    n_ = pd.DataFrame({"nA": nA, "nB": nB}, index=it).groupby(level=0).first()
    return (rho * s + (1 - rho) * (1 / n_.nA + 1 / n_.nB)).reindex(items)


if "I" in SEC:
    from run_interleave import halves
    print("\n### I. drift-free interleaved test with AR(1) month effects (r fitted on the estimation period)")
    T0 = 2020 * 12 + 1
    for direction in ("forward", "reverse"):
        est, te = ((-10**9, T0), (T0, 10**9)) if direction == "forward" else ((T0, 10**9), (T0 - 48, T0))
        recs = {k: [] for k in ("median", "pooled")}
        for p in POPS:
            agg = pd.read_parquet(f"agg/{p}.parquet")
            g = window(agg, *est); rr = icc(g); q = g.loc[rr.index]
            msb = (q.sum_q - q.sum_qy).sum() / (q.m - q.Y).sum(); msw = (q.S2 - q.sum_q).sum() / (q.n - q.m).sum()
            k0 = (q.n - q.sum_hy).sum() / (q.m - q.Y).sum()
            for lab, rho in (("median", float(np.median(rr))), ("pooled", float((msb - msw) / (msb + (k0 - 1) * msw)))):
                r1, _ = ar1_r(agg, *est, rho)
                D = halves(agg, *te, rho)
                VA = D.v * var_ar_parity(agg, *te, D.index, rho, r1)
                recs[lab].append(pd.DataFrame({"disc": D.disc.to_numpy(), "d": D.d.to_numpy(),
                                               "V": D.V.to_numpy(), "VA": VA.to_numpy()}))
                print(f"  [{direction}] {p:26s} {lab:6s} rho {rho:.4f} r {r1:.2f}", flush=True)
            del agg
        for lab, L in recs.items():
            I = pd.concat(L, ignore_index=True)
            I["dec"] = pd.qcut(I.disc.rank(method="first"), 10, labels=False)
            for k in ("V", "VA"):
                ins = I.d.abs() <= Z * np.sqrt(I[k]); dec = ins.groupby(I.dec).mean()
                h = Z * np.sqrt(I[k]); IS = (2 * h + 40 * np.clip(I.d.abs() - h, 0, None)).mean()
                print(f"  [{direction}] {lab:6s} {'N*' if k == 'V' else 'N* AR(1)':9s} coverage {ins.mean():.3f}; deciles {dec.min():.3f} to {dec.max():.3f}, "
                      f"top {dec.iloc[-1]:.3f}; IS {IS:.4f}", flush=True)
