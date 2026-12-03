"""Analysis of the replication runs: tables in the paper's format, side by side with the paper."""
import os, glob, zipfile
import numpy as np
import pandas as pd

ORDER = ["LandS", "gbd", "ssn", "storm", "20term", "Fleet20_3", "product"]
T3 = ["Classic monocut", "Classic multicut", "BbB 1%", "BbB 5%", "BbB 10%", "BbB 20%"]
T4 = ["Classic monocut", "Classic 1% CutAggr", "Classic 5% CutAggr", "BbB 1% CutAggr",
      "BbB 5% CutAggr", "BbB 10% CutAggr", "BbB 20% CutAggr"]
T5 = ["EF (HiGHS IPM)", "Level Bundle", "In-out multicut", "In-out monocut", "In-out 1% CutAggr",
      "In-out 5% CutAggr", "BbB 1% CutAggr a=0.5"]
PAPER_NAME = {"EF (HiGHS IPM)": "CPLEX Barrier"}
BASE6 = "BbB 1% CutAggr a=0.5"


def stab_methods(pct):
    m = [f"BbB {pct}% CutAggr"]
    for a in (0.1, 0.5, 0.9):
        m.append(f"BbB {pct}% CutAggr a={a}")
    for a in (0.1, 0.5, 0.9):
        for b in (0.1, 0.5, 0.9):
            m.append(f"BbB {pct}% CutAggr a={a} b={b}")
    return m


def load(out_dir):
    from experiments import stale_v1, read_runs
    df = read_runs(out_dir)                        # runs.csv + runs_ef.csv, latest row per run, numeric
    keep = [not stale_v1({k: ("" if pd.isna(v) else v) for k, v in r.items()}) for r in df.to_dict("records")]
    df = df[keep].copy()
    df["t"] = np.where(df.status == "ok", df.time, np.inf)     # timeouts count as +inf, like the paper
    return df


def load_paper(path):
    p = pd.read_csv(path)
    p["paper_time"] = p.paper_time.astype(float)
    return p


# ------------------------------------------------------------ consistency
def consistency(df, tol=1e-5):
    """Relative difference of every converged run's objective from the instance reference
    (EF optimum if solved, else the median of converged Benders-by-batch runs)."""
    ok = df[df.status == "ok"].copy()
    rows = []
    for (p, N, s), g in ok.groupby(["problem", "N", "seed"]):
        ef = g[g.method.str.startswith("EF")]
        if len(ef):
            ref, src = ef.obj.iloc[0], "EF"
        else:
            b = g[g.method.str.startswith("BbB") & ~g.method.str.contains("gap=")]
            ref, src = (b.obj.median(), "BbB median") if len(b) else (g.obj.median(), "median")
        for _, r in g.iterrows():
            rows.append(dict(problem=p, N=N, seed=s, method=r.method, obj=r.obj, reference=ref,
                             ref_source=src, rel_diff=abs(r.obj - ref) / max(abs(ref), 1e-12)))
    c = pd.DataFrame(rows, columns=["problem", "N", "seed", "method", "obj", "reference",
                                    "ref_source", "rel_diff"])
    gap_runs = c.method.astype(str).str.contains("gap=")
    bad = c[(c.rel_diff > tol) & ~gap_runs]
    return c, bad


# ------------------------------------------------------------------ tables
def paper_style_table(df, methods):
    """Average time over seeds and expected performance ratio (paper Section 5.3)."""
    sub = df[df.method.isin(methods)]
    out = []
    for (p, N), g in sub.groupby(["problem", "N"]):
        piv = g.pivot_table(index="seed", columns="method", values="t", aggfunc="first")
        piv = piv.reindex(columns=[m for m in methods if m in piv.columns])
        best = piv.min(axis=1)
        ratio = piv.div(best, axis=0)
        for m in piv.columns:
            out.append(dict(problem=p, N=N, method=m, time=piv[m].mean(), ratio=ratio[m].mean(),
                            seeds=int(piv[m].notna().sum()),
                            timeouts=int(np.isinf(piv[m]).sum())))
    return pd.DataFrame(out, columns=["problem", "N", "method", "time", "ratio", "seeds", "timeouts"])


def compare_with_paper(df, paper, table, methods):
    ours = paper_style_table(df, methods)
    pp = paper[paper.table == table].copy()
    inv = {v: k for k, v in PAPER_NAME.items()}
    pp["method"] = pp.method.map(lambda m: inv.get(m, m))
    pp = pp[pp.method.isin(methods)]
    m = ours.merge(pp[["problem", "N", "method", "paper_time", "paper_ratio"]],
                   on=["problem", "N", "method"], how="left")
    m["order"] = m.problem.map({p: i for i, p in enumerate(ORDER)})
    m["morder"] = m.method.map({x: i for i, x in enumerate(methods)})
    return m.sort_values(["order", "N", "morder"]).drop(columns=["order", "morder"])


def _fmt_ours(v, value):
    if pd.isna(v):
        return ""
    if np.isinf(v):
        return "TL"
    if value == "ratio":
        return f"{v:.1f}"
    return f"{v:.0f}" if v >= 100 else f"{v:.2g}" if v < 1 else f"{v:.1f}"


def _fmt_paper(v):
    if isinstance(v, str):
        return v.replace("inf", "+∞")
    if pd.isna(v):
        return "–"
    return "+∞" if np.isinf(v) else f"{v:g}"


def wide(cmp, value="ratio", paper_value="paper_ratio"):
    """One row per instance; columns = methods; cells 'ours | paper'."""
    cmp = cmp.copy()
    cmp["cell"] = [f"{_fmt_ours(a, value)} | {_fmt_paper(b)}" for a, b in zip(cmp[value], cmp[paper_value])]
    w = cmp.pivot_table(index=["problem", "N"], columns="method", values="cell", aggfunc="first")
    cols = [m for m in cmp.method.drop_duplicates() if m in w.columns]
    w = w[cols]
    w = w.reindex(sorted(w.index, key=lambda x: (ORDER.index(x[0]), x[1])))
    return w


def winners(cmp):
    """Per instance: our fastest method vs the paper's fastest; rank correlation of the times."""
    from scipy.stats import spearmanr
    rows = []
    for (p, N), g in cmp.groupby(["problem", "N"]):
        g = g.dropna(subset=["paper_time"])
        if len(g) < 3:
            continue
        ours_best = g.loc[g.time.idxmin(), "method"]
        paper_best = g.loc[g.paper_time.idxmin(), "method"]
        rho = spearmanr(g.time.replace(np.inf, 1e12), g.paper_time.replace(np.inf, 1e12)).statistic
        rows.append(dict(problem=p, N=N, our_fastest=ours_best, paper_fastest=paper_best,
                         same_winner=ours_best == paper_best, spearman=rho))
    return pd.DataFrame(rows, columns=["problem", "N", "our_fastest", "paper_fastest",
                                       "same_winner", "spearman"])


def report(cmp, display=print):
    """Show the side-by-side ratio table and the fastest-method agreement."""
    if cmp.empty:
        print("no finished runs for this table yet")
        return None
    display(wide(cmp))
    w = winners(cmp)
    if w.empty:
        print("Fastest-method comparison: needs at least 3 finished methods of this table on an "
              "instance size the paper reports (N = 1000, 5000, 10000, 20000); not yet.")
        return w
    display(w)
    print(f"Same fastest method as the paper on {int(w.same_winner.sum())} of {len(w)} instance groups; "
          f"median Spearman rank correlation of method times: {w.spearman.median():.2f}")
    return w


# --------------------------------------------------------- performance profiles
def perf_profile(df, methods, ax, title, tau_max=8):
    sub = df[df.method.isin(methods)]
    piv = sub.pivot_table(index=["problem", "N", "seed"], columns="method", values="t", aggfunc="first")
    piv = piv.dropna()
    if piv.empty:
        ax.set_title(title + " (no complete instances yet)")
        return piv
    r = piv.div(piv.min(axis=1), axis=0)
    taus = np.logspace(0, np.log2(tau_max), 200, base=2)
    colors = {None: "black", "0.1": "#1f77b4", "0.5": "#d62728", "0.9": "#2ca02c"}
    styles = {None: "-", "0.1": "--", "0.5": ":", "0.9": "-."}
    for m in [m for m in methods if m in r.columns]:
        rho = [(r[m] <= t).mean() for t in taus]
        a = m.split("a=")[1].split()[0] if "a=" in m else None      # colour = alpha
        b = m.split("b=")[1].split()[0] if "b=" in m else None      # line style = beta
        lw = 2.2 if b is None else 1.3
        ax.step(taus, rho, where="post", label=m, lw=lw, color=colors.get(a, "grey"),
                linestyle=styles.get(b, "-"))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("performance ratio τ (time / best time)")
    ax.set_ylabel("fraction of instances")
    ax.set_title(f"{title} ({len(piv)} instances)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    return piv


# ----------------------------------------------------------- figure 3 analog
def trace(out_dir, run_id):
    from experiments import safe
    f = f"{out_dir}/traces/{safe(run_id)}.npy"
    return np.load(f) if os.path.isfile(f) else None


def subproblems_per_master_iteration(tr):
    """trace columns: pass, master iter, seconds, LB, best UB, subproblems solved."""
    s = pd.DataFrame(tr, columns=["pass", "master", "t", "lb", "ub", "subs"])
    return s.groupby("master").subs.sum()


# --------------------------------------------------------------- packaging
def package(out_dir, extra_files=()):
    z = f"{out_dir.rstrip('/')}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for path in glob.glob(f"{out_dir}/**/*", recursive=True):
            if os.path.isfile(path):
                f.write(path, os.path.relpath(path, os.path.dirname(out_dir.rstrip("/"))))
        for e in extra_files:
            if os.path.isfile(e):
                f.write(e, os.path.basename(e))
    return z
