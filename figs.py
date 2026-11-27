"""All four figures, as vector PDF, recomputed from the aggregates and result files.

  figure1.pdf  counter versus effective evidence for one item
  figure2.pdf  distribution of the evidence discount per population
  figure3.pdf  closed-form coverage prediction against observation, two tests
  figure4.pdf  reviews, present and predictive effective sample size per population
  figure5.pdf  coverage by decile of evidence discount for each interval family
Run after run_interleave.py, run_controls.py 2020 and run_ladder.py 2020/2019.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from nstar import window, icc, nstar

OUT = "figures"
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "legend.fontsize": 6.8})
W = 3.33
C = {"blue": "#1f5fbf", "orange": "#d9730d", "green": "#2a9d5b", "red": "#c0392b",
     "purple": "#7b4fb3", "brown": "#8c5a3c", "gray": "#6b6f80", "teal": "#118a8a"}


def tidy(ax, grid="both"):
    ax.grid(axis=grid, color="#e6e6e2", lw=.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------- Figure 1 ----------
agg = pd.read_parquet("agg/Video_Games.parquet")
rho = float(np.median(icc(window(agg, -10**9, 10**9))))
g = agg[agg.item == "B00BGA9WK2"].sort_values("month")
c = g.cnt.to_numpy(float); n_cum = c.cumsum(); sw2 = (c ** 2).cumsum() / n_cum ** 2
ns = 1.0 / (rho * sw2 + (1 - rho) / n_cum)
x = pd.to_datetime([f"{(m-1)//12:04d}-{(m-1)%12+1:02d}-01" for m in g.month])
fig, ax = plt.subplots(figsize=(W, 1.85))
ax.plot(x, n_cum, color=C["gray"], lw=1.2, ls=(0, (4, 2)), label="reviews received (counter)")
ax.plot(x, ns, color=C["blue"], lw=1.8, label=r"effective sample size $N^{\star}$")
ax.set_yscale("log"); ax.set_ylim(1, 2.5e4)
ax.annotate(f"{int(n_cum[-1]):,}", xy=(x[-1], n_cum[-1]), xytext=(-2, 4), textcoords="offset points",
            ha="right", va="bottom", color=C["gray"], fontsize=7)
ax.annotate(f"{ns[-1]:.0f}", xy=(x[-1], ns[-1]), xytext=(-2, 4), textcoords="offset points",
            ha="right", va="bottom", color=C["blue"], fontsize=7)
ax.set_ylabel("count (log scale)")
ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
tidy(ax, "y"); ax.legend(loc="lower right", frameon=False)
fig.tight_layout(pad=.25); fig.savefig(f"{OUT}/figure1.pdf"); plt.close(fig)
print(f"fig1: n={n_cum[-1]:.0f} N*={ns[-1]:.1f} m_eff={1/sw2[-1]:.1f} months={len(c)} rho={rho:.4f}")
del agg

# ---------- Figure 2 ----------
POPS = [("Software", C["red"], "o"), ("Video_Games", C["orange"], "s"), ("Health_and_Personal_Care", C["purple"], "D"),
        ("All_Beauty", C["brown"], "v"), ("Appliances", C["teal"], "^"), ("Musical_Instruments", C["gray"], "P"),
        ("Yelp", C["green"], "X"), ("Digital_Music", C["blue"], "*")]
LAB = {"Health_and_Personal_Care": "Health & P.C.", "Musical_Instruments": "Musical Instr.",
       "Video_Games": "Video Games", "All_Beauty": "All Beauty", "Digital_Music": "Digital Music"}
fig, ax = plt.subplots(figsize=(W, 1.8))
for p, col, mk in POPS:
    a = pd.read_parquet(f"agg/{p}.parquet"); gg = window(a, -10**9, 10**9); r = icc(gg); q = gg.loc[r.index]
    rr = float(np.median(r)); d = np.sort(1 - nstar(q.n, q.sw2, rr) / q.n)
    y = np.arange(1, len(d) + 1) / len(d)
    ax.plot(d, y, color=col, lw=1.1, marker=mk, ms=3.2, markevery=max(1, len(d) // 7),
            label=LAB.get(p, p))
    del a
ax.axhline(.9, color="#9a9a96", lw=.6, ls=(0, (2, 2)))
ax.text(.012, .912, "q90", ha="left", va="bottom", fontsize=6.3, color="#6b6f80")
ax.set_xlabel(r"evidence discount $1-N^{\star}/n$"); ax.set_ylabel("fraction of items")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
tidy(ax)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.02), frameon=False, handlelength=1.6, borderaxespad=.2)
fig.tight_layout(pad=.25); fig.savefig(f"{OUT}/figure2.pdf"); plt.close(fig)
print("fig2 done")

# ---------- Figure 3 ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.95), gridspec_kw={"wspace": .34})
for d, col, mk, lab in (("forward", C["blue"], "o", "forward"), ("reverse", C["orange"], "s", "reverse")):
    t = pd.read_csv(f"results/out_interleave_deciles_{d}.csv")
    a1.plot(t.pred, t.naive, ls="none", marker=mk, ms=4, mfc=col if mk == "o" else "none", mec=col,
            mew=1.0, label=lab, zorder=3)
lo, hi = .84, .975
a1.plot([lo, hi], [lo, hi], color="#b5b5b0", lw=.8, zorder=1)
a1.set_xlim(lo, hi); a1.set_ylim(lo, hi)
a1.set_xticks([.85, .90, .95]); a1.set_yticks([.85, .90, .95])
a1.set_xticklabels(["0.85", "0.90", "0.95"]); a1.set_yticklabels(["0.85", "0.90", "0.95"])
a1.set_title("(a) within window (drift-free)", fontsize=6.9)
a1.set_xlabel("predicted coverage"); a1.set_ylabel("observed coverage")
tidy(a1); a1.legend(loc="lower right", frameon=True, framealpha=.85, edgecolor="none")
for y, col, mk in ((2020, C["blue"], "o"), (2019, C["orange"], "s")):
    t = pd.read_csv(f"results/out_theory_{y}.csv")
    a2.plot(t.pred, t.obs, ls="none", marker=mk, ms=4, mfc=col if mk == "o" else "none", mec=col,
            mew=1.0, label=f"{y}", zorder=3)
lo, hi = .28, .95
a2.plot([lo, hi], [lo, hi], color="#b5b5b0", lw=.8, zorder=1)
a2.set_xlim(lo, hi); a2.set_ylim(lo, hi)
a2.set_title("(b) next-year mean", fontsize=6.9)
a2.set_xlabel("predicted coverage"); a2.set_ylabel("observed coverage")
tidy(a2); a2.legend(loc="lower right", frameon=True, framealpha=.85, edgecolor="none")
fig.subplots_adjust(left=.14, right=.99, bottom=.2, top=.88, wspace=.44)
fig.savefig(f"{OUT}/figure3.pdf"); plt.close(fig)
print("fig3 done")

# ---------- Figure 5: coverage by discount decile ----------
D = pd.read_csv("results/out_controls_deciles_2020.csv")
fig, ax = plt.subplots(figsize=(W, 2.15))
ax.axhline(.95, color="#9a9a96", lw=.7, ls=(0, (3, 2)), zorder=1)
ax.plot(D.disc, D.L0, color=C["gray"], marker="^", ms=3.6, lw=1.2, label="naive (L0)", zorder=3)
ax.plot(D.disc, D.L1, color=C["purple"], marker="v", ms=3.6, lw=1.2, label=r"$N^{\star}$ only (L1)", zorder=3)
ax.plot(D.disc, D.Pmean, color=C["orange"], marker="s", ms=3.4, lw=1.2, label="uniform widening", zorder=3)
ax.plot(D.disc, D.pred_Pmean, color=C["orange"], lw=.9, ls=(0, (2, 1.5)), label="Prop. 4 prediction", zorder=2)
ax.plot(D.disc, D.D3, color=C["green"], marker="D", ms=5.2, mfc="none", mew=1.0, lw=1.0, label="drift only (D3)", zorder=4)
ax.plot(D.disc, D.L3, color=C["blue"], marker="o", ms=3.0, lw=1.5, label=r"$N^{\star}$+drift (L3)", zorder=5)
ax.set_xscale("log"); ax.set_xticks([.05, .1, .2, .4, .7]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4", "0.7"])
ax.set_xlabel(r"evidence discount $1-N^{\star}/n$ (decile mean, log scale)"); ax.set_ylabel("coverage")
ax.set_ylim(.44, 1.0)
tidy(ax)
ax.legend(loc="lower center", bbox_to_anchor=(.47, 1.0), frameon=False, ncol=3, handlelength=1.7,
          columnspacing=.7, handletextpad=.4, borderaxespad=.15, fontsize=6.3)
fig.tight_layout(pad=.25); fig.savefig(f"{OUT}/figure5.pdf"); plt.close(fig)
print(D[["disc", "L0", "L1", "Pmean", "pred_Pmean", "D3", "L3"]].round(3).to_string())

# ---------- Figure 4: three counts per population (2020 test set) ----------
from nstar import split
T = 2020 * 12 + 1
P5 = [("Yelp", "Yelp"), ("Video_Games", "Video Games"), ("Software", "Software"), ("Musical_Instruments", "Musical Instr."),
      ("Appliances", "Appliances"), ("Health_and_Personal_Care", "Health & P.C."), ("All_Beauty", "All Beauty")]
rows = []
for p, lab in P5:
    a = pd.read_parquet(f"agg/{p}.parquet")
    rr = float(np.median(icc(window(a, -10**9, T))))
    S = split(a, T, rr)
    t2 = []
    for k in (3, 2, 1):
        Cc = split(a, T - 12 * k, rr)
        if len(Cc) >= 30:
            d2 = ((Cc.mean_f - Cc["mean"]) ** 2).mean()
            t2.append(max(0.0, float(d2 - (Cc.v * (1 / Cc.nstar + 1 / Cc.nstar_fhat)).mean())))
    tau2 = max(t2)
    npred = 1 / (1 / S.nstar + tau2 / S.v)          # evidence about next year's level (Eq. 6)
    q = lambda s: np.quantile(s, [.25, .5, .75])
    rows.append((lab, q(S.n), q(S.nstar), q(npred), float(np.median(S.v / tau2))))
    del a
fig, ax = plt.subplots(figsize=(W, 1.8))
for i, (lab, qn, qs, qp, ceil) in enumerate(rows):
    y = len(rows) - 1 - i
    for qq, col, mk, dy in ((qn, C["gray"], "o", .22), (qs, C["blue"], "s", 0), (qp, C["red"], "D", -.22)):
        ax.plot([qq[0], qq[2]], [y + dy, y + dy], color=col, lw=1.4, alpha=.6, solid_capstyle="butt")
        ax.plot(qq[1], y + dy, marker=mk, color=col, ms=4.2, ls="none")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xscale("log"); ax.set_xlim(2, 2000)
ax.set_xticks([3, 10, 30, 100, 300, 1000]); ax.set_xticklabels(["3", "10", "30", "100", "300", "1000"])
ax.set_xlabel("rating equivalents (median and IQR, log scale)")
from matplotlib.lines import Line2D
hh = [Line2D([], [], color=C["gray"], marker="o", ms=4.2, lw=1.4), Line2D([], [], color=C["blue"], marker="s", ms=4.2, lw=1.4),
      Line2D([], [], color=C["red"], marker="D", ms=4.2, lw=1.4)]
ax.legend(hh, [r"reviews $n_P$", r"present $N^{\star}_P$", r"next-year level $N^{\star}_{\mathrm{lev}}$"], loc="lower center",
          bbox_to_anchor=(.42, 1.0), ncol=3, frameon=False, handlelength=1.6, columnspacing=.9, fontsize=6.6, borderaxespad=.1)
tidy(ax, "x"); ax.set_ylim(-.55, len(rows) - .45)
fig.tight_layout(pad=.25); fig.savefig(f"{OUT}/figure4.pdf"); plt.close(fig)
for r in rows: print("fig4", r[0], "n", r[1][1], "N*", round(r[2][1], 1), "Nlev", round(r[3][1], 1), "v/tau2", round(r[4], 1))
