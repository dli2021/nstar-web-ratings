"""Core library: window statistics, ICC, N*, prospective forecasts, ladder."""
import numpy as np
import pandas as pd

Z = 1.96
VAR_FLOOR = 0.05
UPY = 12          # time units per calendar year (12 for months; run_robust.py changes it for blocks)


def window(agg, lo, hi):
    """Aggregate item-month rows with lo <= month < hi into per-item statistics.

    Besides counts and sums, it keeps per-item calendar-year statistics so that
    month effects and the variance of one rating are measured relative to the
    item's level in the same calendar year: slow change in level between years
    is drift, not month dependence, and enters the predictive budget instead.
    """
    w = agg[(agg.month >= lo) & (agg.month < hi)]
    if len(w) == 0:
        return pd.DataFrame()
    w = w.assign(n2=w.cnt.astype(np.float64) ** 2, q=w.s1 ** 2 / w.cnt, yr=(w.month - 1) // UPY)
    g = w.groupby("item", sort=False).agg(
        n=("cnt", "sum"), S1=("s1", "sum"), S2=("s2", "sum"),
        m=("cnt", "size"), sum_n2=("n2", "sum"), sum_q=("q", "sum"))
    y = w.groupby(["item", "yr"], sort=False).agg(ny=("cnt", "sum"), s1y=("s1", "sum"), n2y=("n2", "sum"))
    y = y.assign(qy=y.s1y ** 2 / y.ny, hy=y.n2y / y.ny)
    gy = y.groupby(level=0, sort=False).agg(Y=("ny", "size"), sum_qy=("qy", "sum"), sum_hy=("hy", "sum"))
    g = g.join(gy)
    g["n"] = g["n"].astype(np.float64)
    g["mean"] = g.S1 / g.n
    within = (g.S2 - g.sum_qy) / (g.n - g.Y)
    total = (g.S2 - g.S1 ** 2 / g.n) / (g.n - 1).clip(lower=1)
    g["v"] = within.where(g.n - g.Y >= 2, total).clip(lower=VAR_FLOOR)   # variance within a calendar year
    g["sw2"] = g.sum_n2 / g.n ** 2                      # sum of squared month shares
    return g


def icc(g, min_n=50, min_m=3, min_df=10):
    """Nested ANOVA intraclass correlation of months within calendar years.

    Unbalanced one-way ANOVA of months with the k0 correction, where each month
    mean is compared with the item's mean in the same calendar year. Item-level
    estimates are not truncated at zero.
    """
    ok = ((g.n >= min_n) & (g.m >= min_m) & (g.m - g.Y >= 2) & (g.n - g.m >= min_df)
          & (g.S2 - g.sum_q > 0))
    d = g[ok]
    if len(d) == 0:
        return pd.Series(dtype=float)
    msb = (d.sum_q - d.sum_qy) / (d.m - d.Y)
    msw = (d.S2 - d.sum_q) / (d.n - d.m)
    k0 = (d.n - d.sum_hy) / (d.m - d.Y)
    den = msb + (k0 - 1) * msw
    r = (msb - msw) / den
    return r.where(den > 0, 0.0)


def icc_full_window(g, min_n=50, min_m=3, min_df=10):
    """The one-way ANOVA ICC of months over the whole window (no year term)."""
    ok = (g.n >= min_n) & (g.m >= min_m) & (g.n - g.m >= min_df) & (g.S2 - g.S1 ** 2 / g.n > 0)
    d = g[ok]
    ssb = d.sum_q - d.S1 ** 2 / d.n
    msb = ssb / (d.m - 1)
    msw = (d.S2 - d.sum_q) / (d.n - d.m)
    k0 = (d.n - d.sum_n2 / d.n) / (d.m - 1)
    den = msb + (k0 - 1) * msw
    return ((msb - msw) / den).where(den > 0, 0.0)


def nstar(n, sw2, rho):
    return 1.0 / (rho * sw2 + (1.0 - rho) / n)


def prospective_future(agg, T, rho, horizon=12):
    """Forecast the next window's effective sample size using only pre-T data:
    persistence of the trailing 12-month volume and of its monthly concentration."""
    b = window(agg, T - horizon, T)
    if len(b) == 0:
        return pd.DataFrame(columns=["n_fhat", "nstar_fhat"])
    n_hat = b.n.clip(lower=1.0)
    sw2_hat = b.sw2.clip(lower=1.0 / horizon)
    out = pd.DataFrame({"n_fhat": n_hat, "nstar_fhat": nstar(n_hat, sw2_hat, rho)}, index=b.index)
    return out


def split(agg, T, rho, horizon=12, min_n=20):
    """Build the evaluation frame for a test date T (month index)."""
    P = window(agg, -10 ** 9, T)
    F = window(agg, T, T + horizon)
    if len(P) == 0 or len(F) == 0:
        return pd.DataFrame()
    P = P[P.n >= min_n]
    F = F[F.n >= min_n]
    fut = prospective_future(agg, T, rho, horizon)
    idx = P.index.intersection(F.index).intersection(fut.index)
    S = pd.DataFrame(index=idx)
    S["n"] = P.n[idx]; S["mean"] = P["mean"][idx]; S["v"] = P.v[idx]
    S["m_active"] = P.m[idx]; S["sw2"] = P.sw2[idx]
    S["nstar"] = nstar(S.n, S.sw2, rho)
    S["n_f"] = F.n[idx]; S["mean_f"] = F["mean"][idx]
    S["nstar_f_oracle"] = nstar(F.n[idx], F.sw2[idx], rho)
    S["n_fhat"] = fut.n_fhat[idx]; S["nstar_fhat"] = fut.nstar_fhat[idx]
    S["disc"] = 1.0 - S.nstar / S.n
    return S


def drift_budget(agg, T, rho, years=3, horizon=12, min_n=20):
    """Calibrate the latent drift variance on earlier splits, using only pre-T data.
    tau2_y = max(0, mean(d^2) - mean(model sampling variance)) at calibration date y."""
    taus = {}
    for k in range(years, 0, -1):
        Ty = T - horizon * k          # one year back per step, in the window's own time units
        C = split(agg, Ty, rho, horizon, min_n)
        if len(C) < 30:
            continue
        d2 = ((C.mean_f - C["mean"]) ** 2).mean()
        vhat = (C.v * (1.0 / C.nstar + 1.0 / C.nstar_fhat)).mean()
        taus[Ty] = max(0.0, float(d2 - vhat))
    if not taus:
        return 0.0, 0.0, {}
    tau2_recent = taus[max(taus)]
    tau2_max = max(taus.values())
    return tau2_recent, tau2_max, taus


def ladder(S, tau2_l2, tau2_l3, oracle=False):
    """Half-widths for every rung and its equal-median-width placebo."""
    nf = S.nstar_f_oracle if oracle else S.nstar_fhat
    nfn = S.n_f if oracle else S.n_fhat
    base = S.v * (1.0 / S.nstar + 1.0 / nf)
    h = {"L0": Z * np.sqrt(S.v * (1.0 / S.n + 1.0 / nfn)),
         "L1": Z * np.sqrt(base),
         "L2": Z * np.sqrt(base + tau2_l2),
         "L3": Z * np.sqrt(base + tau2_l3)}
    for p, r in (("P1", "L1"), ("P2", "L2"), ("P3", "L3")):
        h[p] = h["L0"] * (h[r].median() / h["L0"].median())
    err = (S.mean_f - S["mean"]).abs()
    ins = {k: (err <= v).to_numpy() for k, v in h.items()}
    return h, ins


def boot_p(trt, plc, mask, B=4000, seed=17):
    """P(|coverage(trt) - .95| >= |coverage(plc) - .95|) under an item bootstrap."""
    rng = np.random.default_rng(seed)
    a, b = trt[mask], plc[mask]
    k = len(a)
    if k < 10:
        return 1.0
    idx = rng.integers(0, k, size=(B, k))
    ga = np.abs(a[idx].mean(axis=1) - 0.95)
    gb = np.abs(b[idx].mean(axis=1) - 0.95)
    return float(((ga >= gb).sum() + 1) / (B + 1))

