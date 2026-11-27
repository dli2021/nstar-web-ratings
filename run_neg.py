"""Section 7: point prediction and top-K re-ranking with N* in place of n, per population."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, kendalltau
from nstar import window, icc, nstar, split, Z

T = 2020 * 12 + 1
TV = T - 12
GRID = [1, 2, 5, 10, 20, 50, 100, 200]
POPS = ["All_Beauty", "Health_and_Personal_Care", "Appliances", "Musical_Instruments",
        "Software", "Video_Games", "Yelp"]
print("dMSE% = 100 (MSE with N* - MSE with n) / MSE with n; positive means N* is worse.")
print(f"{'pop':22s} {'items':>6s} {'MSE_raw':>8s} {'MSE_bayes':>10s} {'MSE_nstar':>10s} {'dMSE%':>7s} "
      f"{'95%CI':>17s} {'p_wil':>7s} {'rho_b':>6s} {'rho_n':>6s} {'topK':>7s} {'kendall':>8s} {'dec_LB':>7s} {'dec_N*':>7s}")
for p in POPS:
    agg = pd.read_parquet(f"agg/{p}.parquet")
    rho = float(np.median(icc(window(agg, -10**9, T))))
    V = split(agg, TV, rho); S = split(agg, T, rho)
    mc = float(window(agg, -10**9, T).S1.sum() / window(agg, -10**9, T).n.sum())
    def tune(D, col):
        best, bm = None, np.inf
        for k in GRID:
            e = D[col]; pr = (e * D["mean"] + k * mc) / (e + k)
            v = float(((pr - D.mean_f) ** 2).mean())
            if v < bm: best, bm = k, v
        return best
    kb, kn = tune(V, "n"), tune(V, "nstar")
    pr_raw = S["mean"]
    pr_b = (S.n * S["mean"] + kb * mc) / (S.n + kb)
    pr_n = (S.nstar * S["mean"] + kn * mc) / (S.nstar + kn)
    e_b, e_n = (pr_b - S.mean_f) ** 2, (pr_n - S.mean_f) ** 2
    d = (e_n - e_b).to_numpy()
    pw = wilcoxon(d[d != 0])[1] if (d != 0).sum() > 10 else 1.0
    rng = np.random.default_rng(5)
    bi = rng.integers(0, len(d), size=(4000, len(d)))
    lo, hi = np.quantile(d[bi].mean(1), [.025, .975]) / e_b.mean() * 100
    lb_naive = S["mean"] - Z * np.sqrt(S.v / S.n)
    lb_nstar = S["mean"] - Z * np.sqrt(S.v / S.nstar)
    K = min(100, len(S) // 4)          # top 100, or the top quarter in small populations
    kt = kendalltau(lb_naive, lb_nstar)[0]
    t1, t2 = set(lb_naive.nlargest(K).index), set(lb_nstar.nlargest(K).index)
    dec = lambda ix: float((S.loc[list(ix)].mean_f - S.loc[list(ix)]["mean"]).mean())
    print(f"{p:22s} {len(S):6d} {float(((pr_raw-S.mean_f)**2).mean()):8.4f} {float(e_b.mean()):10.4f} "
          f"{float(e_n.mean()):10.4f} {100*(e_n.mean()-e_b.mean())/e_b.mean():+7.2f} ({lo:+.2f},{hi:+.2f}) {pw:7.3f} "
          f"{spearmanr(pr_b, S.mean_f)[0]:6.3f} {spearmanr(pr_n, S.mean_f)[0]:6.3f} "
          f"{len(t1&t2):4d}/{K:<3d} {kt:8.3f} {dec(t1):+7.3f} {dec(t2):+7.3f}", flush=True)
    del agg
