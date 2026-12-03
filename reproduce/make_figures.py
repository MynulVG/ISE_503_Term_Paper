"""Figures 1 to 6 of the report, drawn from the committed results.

    python reproduce/make_figures.py

Writes PNG (300 dpi) and SVG files to reproduce/output/figures/. Times New Roman is used when it
is installed, with Liberation Serif as the fallback.
"""
import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, LogLocator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REP = os.path.join(ROOT, "studies", "1_replication", "results")
EXT = os.path.join(ROOT, "studies", "2_extensions", "results")
ADA = os.path.join(ROOT, "studies", "3_adaptive_certification", "results")
OUT = os.path.join(ROOT, "reproduce", "output", "figures")
os.makedirs(OUT, exist_ok=True)
EXT_LIMIT = 3 * 3600

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "serif", "mathtext.it": "serif:italic", "mathtext.bf": "serif:italic:bold",
    "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.5, "grid.linestyle": "-",
    "legend.frameon": True, "legend.edgecolor": "#bfbfbf", "legend.fancybox": False, "legend.framealpha": 1,
    "svg.fonttype": "none", "svg.hashsalt": "benders-by-batch", "axes.labelweight": "bold", "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
ORDER = ["LandS", "gbd", "ssn", "storm", "20term", "Fleet20_3", "product"]
COL = {"LandS": "#999999", "gbd": "#56B4E9", "ssn": "#009E73", "storm": "#E69F00", "20term": "#0072B2",
       "Fleet20_3": "#D55E00", "product": "#CC79A7"}                       # Okabe-Ito palette
MK = {"LandS": "o", "gbd": "s", "ssn": "^", "storm": "v", "20term": "D", "Fleet20_3": "P", "product": "X"}
NS = [1000, 5000, 10000, 20000]


def latest(path):
    return pd.read_csv(path).sort_values("finished_at").drop_duplicates("run_id", keep="last")


def boldticks(fig):
    for ax in fig.axes:
        for t in ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both"):
            t.set_fontweight("bold")


def save(fig, name):
    boldticks(fig)
    fig.savefig(f"{OUT}/{name}.png")
    fig.savefig(f"{OUT}/{name}.svg", metadata={"Date": None})    # no time stamp: identical files on every run
    plt.close(fig)
    print("wrote", f"reproduce/output/figures/{name}.png and .svg")


def nax(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(NS))
    ax.xaxis.set_major_formatter(FixedFormatter(["1,000", "5,000", "10,000", "20,000"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(800, 25000)
    ax.set_xlabel(r"Number of scenarios, $\mathbf{N}$")


def panel(ax, s, right=False):
    ax.text(0.97 if right else 0.03, 0.96, s, transform=ax.transAxes, ha="right" if right else "left", va="top",
            fontsize=10, bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))


R = latest(f"{REP}/runs.csv")
ok = R[R.status == "ok"]

# ---------------------------------------------------------------- Figure 1: subproblems solved
x = ok[ok.method.isin(["BbB 1% CutAggr", "Classic 1% CutAggr"])].groupby(["problem", "N", "method"]).subproblems.mean().unstack("method")
rat = (x["Classic 1% CutAggr"] / x["BbB 1% CutAggr"]).unstack("N")
fig, ax = plt.subplots(figsize=(5.2, 3.5))
for p in ORDER:
    ax.plot(NS, rat.loc[p, NS], marker=MK[p], color=COL[p], lw=1.4, ms=5.5, label=p, mec="white", mew=0.5)
ax.axhline(1, color="black", lw=0.8, ls="--")
nax(ax)
ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))
ax.yaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10", "20"]))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(0.45, 30)
ax.set_ylabel("Ratio of subproblems solved\n(Classic 1% CutAggr / BbB 1% CutAggr)")
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), handlelength=2.0, columnspacing=1.0)
save(fig, "figure1_subproblems")

# ---------------------------------------------------------------- Figure 2: lower bound convergence
ef = latest(f"{REP}/runs_ef.csv")
ef = ef[(ef.status == "ok") & (ef.N == 20000) & (ef.seed == 20000)]
ok20 = ok[(ok.N == 20000) & (ok.seed == 20000)]
fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.8))
for ax, p, lab in zip(axs.flat, ["20term", "Fleet20_3", "ssn", "product"], "abcd"):
    e = ef[ef.problem == p]
    ref = float(e.obj.iloc[0]) if len(e) else float(ok20[(ok20.problem == p) & ok20.method.str.startswith("BbB")].obj.median())
    for f, c, ls, name in [("BbB_1__CutAggr_a=0.5", "#0072B2", "-", "BbB 1% CutAggr ($\\gamma$ = 0.5)"),
                           ("In-out_1__CutAggr", "#D55E00", "--", "In-out 1% CutAggr")]:
        a = np.load(f"{REP}/traces/{p}_20000_20000_{f}.npy")       # columns: ..., time (2), lower bound (3)
        g = np.maximum((ref - a[:, 3]) / abs(ref), 1e-9)
        ax.step(a[:, 2], g, where="post", color=c, ls=ls, lw=1.5, label=name)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 3)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.set_xlim(left=0)
    ax.axhline(1e-6, color="black", lw=0.7, ls=":")
    panel(ax, f"({lab}) {p}", right=True)
for ax in axs[1]:
    ax.set_xlabel("Computing time (s)")
for ax in axs[:, 0]:
    ax.set_ylabel("Relative gap of the lower bound")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.95))
save(fig, "figure2_lower_bound")


# ---------------------------------------------------------------- Figure 3: stabilization settings
def gm(table, prefix):
    t = pd.read_csv(f"{REP}/analysis/{table}.csv", header=[0, 1], index_col=[0, 1, 2])
    out = {}
    for m in t.columns.get_level_values(0).unique():
        r = t[(m, "ratio")].astype(float).replace(np.inf, np.nan).dropna()
        out[m.replace(prefix, "").strip()] = float(np.exp(np.log(r).mean()))
    return out


g1, g5 = gm("tableF3", "BbB 1% CutAggr"), gm("tableF4", "BbB 5% CutAggr")


def lab(k):
    if k == "":
        return "Unstabilized"
    a = re.search(r"a=([\d.]+)", k).group(1)
    b = re.search(r"b=([\d.]+)", k)
    return f"$\\mathbf{{\\gamma}}$ = {a}" + (f", $\\mathbf{{\\rho}}$ = {b.group(1)}" if b else " (basic)")


keys = sorted(g1, key=lambda k: g1[k])
fig, ax = plt.subplots(figsize=(5.2, 4.2))
y = np.arange(len(keys))[::-1]
for k, yy in zip(keys, y):
    ax.plot([g1[k], g5[k]], [yy, yy], color="#bfbfbf", lw=1, zorder=1)
ax.scatter([g1[k] for k in keys], y, marker="o", s=34, color="#0072B2", zorder=3, label="Batch size 1%")
ax.scatter([g5[k] for k in keys], y, marker="s", s=30, color="#E69F00", zorder=3, label="Batch size 5%")
ax.set_yticks(y)
ax.set_yticklabels([lab(k) for k in keys])
ax.tick_params(axis="y", which="both", right=False, length=0)
ax.set_xlabel("Geometric mean of the time ratio to the fastest setting")
ax.grid(axis="y", visible=False)
ax.set_xlim(1.05, 2.45)
ax.legend(loc="upper right")
save(fig, "figure3_stabilization")

# ---------------------------------------------------------------- Figure 4: 500 initial orders
o = ok[ok.method.str.contains("order=")]
t6 = pd.read_csv(f"{REP}/analysis/table6.csv")
insts = [(p, n) for p in ORDER for n in (5000, 10000)]
fig, ax = plt.subplots(figsize=(6.0, 5.2))
data, io, labels = [], [], []
for p, n in insts:
    s = o[(o.problem == p) & (o.N == n)].time
    data.append((s / s.min()).values)
    labels.append(f"{p}, $\\mathbf{{N}}$ = {n:,}")
    io.append(float(t6[(t6.problem == p) & (t6.N == n)]["In-out 1% CutAggr (same instance) ratio"].iloc[0]))
pos = np.arange(len(insts))[::-1]
box_style = dict(positions=pos, widths=0.6, whis=(5, 95), showfliers=True, patch_artist=True,
                 flierprops=dict(marker=".", ms=2.5, mfc="#7f7f7f", mec="none"), medianprops=dict(color="black", lw=1.2),
                 boxprops=dict(lw=0.8), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
try:
    bp = ax.boxplot(data, orientation="horizontal", **box_style)      # matplotlib >= 3.10
except TypeError:
    bp = ax.boxplot(data, vert=False, **box_style)
for patch, (p, n) in zip(bp["boxes"], insts):
    patch.set_facecolor(COL[p])
    patch.set_alpha(0.55)
ax.scatter(io, pos, marker="x", color="black", s=28, lw=1.1, zorder=4, label="In-out 1% CutAggr")
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([0.8, 1, 1.5, 2, 3, 5, 10, 20]))
ax.xaxis.set_major_formatter(FixedFormatter(["0.8", "1", "1.5", "2", "3", "5", "10", "20"]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(0.75, 30)
ax.axvline(1, color="black", lw=0.6, ls=":")
ax.set_yticks(pos)
ax.set_yticklabels(labels)
ax.tick_params(axis="y", which="both", right=False, length=0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Computing time divided by the fastest of 500 orders")
ax.legend(loc="lower right")
save(fig, "figure4_initial_orders")

# ---------------------------------------------------------------- Figure 5: basis certification (study 3)
A = latest(f"{ADA}/runs.csv")
A["t"] = A.time.where(A.status == "ok", EXT_LIMIT)
b = A[A.method == "BbB 1% CutAggr a=0.5"].set_index(["problem", "N", "seed"])
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
for ax, v, lab_ in zip(axs, [" cert", " acert"], ["(a) BC", "(b) ABC"]):
    xx = A[A.method == "BbB 1% CutAggr a=0.5" + v].set_index(["problem", "N", "seed"])
    j = b.join(xx, lsuffix="_b", rsuffix="_v", how="inner")
    j["sp"] = j.t_b / j.t_v
    sp = j.groupby(["problem", "N"]).sp.median().unstack("N")
    for p in ORDER:
        ax.plot(NS, sp.loc[p, NS], marker=MK[p], color=COL[p], lw=1.4, ms=5.5, label=p, mec="white", mew=0.5)
    ax.axhline(1, color="black", lw=0.8, ls="--")
    nax(ax)
    panel(ax, lab_)
    ax.set_ylim(0.7, 3.1)
axs[0].set_ylabel("Speed-up over BbB 1% CutAggr ($\\mathbf{\\gamma}$ = 0.5)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.03), handlelength=1.6, columnspacing=0.8)
fig.tight_layout(rect=(0, 0, 1, 0.92))
save(fig, "figure5_certification")

# ---------------------------------------------------------------- Figure 6: cut deletion (study 2)
E = latest(f"{EXT}/runs.csv")
E["t"] = E.time.where(E.status == "ok", EXT_LIMIT)
bb = E[E.method == "BbB 1%"].set_index(["problem", "N", "seed"])
vv = E[E.method == "BbB 1% del100"].set_index(["problem", "N", "seed"])
j = bb.join(vv, lsuffix="_b", rsuffix="_v", how="inner")
j["sp"] = j.t_b / j.t_v
S = j.groupby(["problem", "N"]).apply(lambda g: pd.Series(dict(
    sp=g.sp.median(), tob=int((g.status_b != "ok").sum()), tov=int((g.status_v != "ok").sum()),
    share=g.time_master_b.sum() / g.t_b.sum())), include_groups=False).reset_index()
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2))
sh = S.pivot(index="problem", columns="N", values="share") * 100
for p in ORDER:
    axs[0].plot(NS, sh.loc[p, NS], marker=MK[p], color=COL[p], lw=1.4, ms=5.5, label=p, mec="white", mew=0.5)
nax(axs[0])
axs[0].set_ylim(0, 105)
axs[0].set_ylabel("Share of the BbB 1% time in the RMP (%)")
panel(axs[0], "(a)")
g = S[(S.tob == 0) & (S.tov == 0)]                  # groups in which both methods converged on every seed
for p in ORDER:
    q = g[g.problem == p]
    axs[1].scatter(100 * q.share, q.sp, marker=MK[p], color=COL[p], s=36, edgecolor="white", lw=0.5, zorder=3)
xs, ys = 100 * g.share.values, np.log(g.sp.values)
c = np.polyfit(xs, ys, 1)
xl = np.linspace(0, 100, 50)
axs[1].plot(xl, np.exp(np.polyval(c, xl)), color="black", lw=0.8, ls="-.", zorder=2, label="Log-linear fit")
axs[1].axhline(1, color="black", lw=0.8, ls="--")
axs[1].set_xlim(0, 105)
axs[1].set_ylim(0.8, 2.9)
axs[1].set_xlabel("Share of the BbB 1% time in the RMP (%)")
axs[1].set_ylabel("Speed-up of CD-100 over BbB 1%")
panel(axs[1], "(b)")
axs[1].legend(loc="upper left", bbox_to_anchor=(0.1, 0.985))
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.03), handlelength=1.6, columnspacing=0.8)
fig.tight_layout(rect=(0, 0, 1, 0.92))
save(fig, "figure6_cut_deletion")
print(f"Figure 6(b): {len(g)} groups in which both methods converged on every seed")
