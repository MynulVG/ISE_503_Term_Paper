"""Tables and key numbers of the report, computed from the committed results.

    python reproduce/make_tables.py

Reads studies/*/results and writes reproduce/output/tables/*.md (and .csv) and
reproduce/output/report_numbers.md. Runs in a few seconds.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import analysis  # noqa: E402

REP = os.path.join(ROOT, "studies", "1_replication", "results")
EXT = os.path.join(ROOT, "studies", "2_extensions", "results")
ADA = os.path.join(ROOT, "studies", "3_adaptive_certification", "results")
OUT = os.path.join(ROOT, "reproduce", "output")
os.makedirs(f"{OUT}/tables", exist_ok=True)

ORDER = ["LandS", "gbd", "ssn", "storm", "20term", "Fleet20_3", "product"]
NS = [1000, 5000, 10000, 20000]
EXT_LIMIT = 3 * 3600                     # time limit of the extension studies
BASE = analysis.BASE6                    # "BbB 1% CutAggr a=0.5", gamma = 0.5 in the report
KEY = []                                 # lines of report_numbers.md


def key(section, text):
    KEY.append((section, text))


def write_table(name, df, title, index=False):
    df.to_csv(f"{OUT}/tables/{name}.csv", index=index)
    with open(f"{OUT}/tables/{name}.md", "w") as f:
        f.write(f"**{title}**\n\n{df.to_markdown(index=index)}\n")
    print(f"\n{title}\n{df.to_string(index=index)}")


def latest(path):
    d = pd.read_csv(path)
    return d.sort_values("finished_at").drop_duplicates("run_id", keep="last")


def nfmt(x):
    return f"{x:,.0f}"


def sci(x):
    m, e = f"{x:.1e}".split("e")
    sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m} × 10{sup}"


# ====================================================================== replication
df = analysis.load(REP)                              # latest row per run; time-outs get t = +inf
paper = analysis.load_paper(os.path.join(ROOT, "src", "paper_tables.csv"))
ok = df[df.status == "ok"]

# ---- correctness
cons, _ = analysis.consistency(df)
gap_run = cons.method.str.contains("gap=")
c6 = cons[~gap_run]
key("Correctness", f"{len(df):,} runs recorded: {int((df.status == 'ok').sum()):,} converged, "
    f"{int((df.status == 'timeout').sum())} reached the 12-hour limit, {int((~df.status.isin(['ok', 'timeout'])).sum())} "
    f"recorded as interrupted (the study plan has 10,780 runs, and 4 of them were stopped before the end).")
key("Correctness", f"{len(c6):,} converged runs with tolerance 1e-6: reference = EF optimum for "
    f"{int((c6.ref_source == 'EF').sum()):,} runs and the median of converged BbB runs for "
    f"{int((c6.ref_source != 'EF').sum()):,} runs. Largest relative difference {c6.rel_diff.max():.1e}.")
gr = cons[gap_run].copy()
gr["tol"] = gr.method.str.extract(r"gap=([0-9.e-]+)")[0].astype(float)
key("Correctness", f"{len(gr)} converged runs of the tolerance study; largest relative difference divided by its own "
    f"tolerance {(gr.rel_diff / gr.tol).max():.2f} (below 1 means within the tolerance).")

# ---- Table 3 of the report: agreement with the paper
groups = [("With aggregation (seven methods)", "T4", analysis.T4),
          ("Stabilized methods and the EF", "T5", analysis.T5),
          ("Stabilized methods without the EF", "T5", [m for m in analysis.T5 if not m.startswith("EF")]),
          ("Without aggregation (six methods)", "T3", analysis.T3)]
rows = []
for name, tab, meths in groups:
    m = analysis.compare_with_paper(df, paper, tab, meths)
    res = []
    for (p, N), g in m.groupby(["problem", "N"]):
        ours, pt = g.set_index("method").time, g.set_index("method").paper_time
        fastest_paper = pt[pt == pt.min()].index          # ties in the paper's rounded times all count
        rho = spearmanr(ours.replace(np.inf, 1e12), pt.replace(np.inf, 1e12)).correlation
        res.append(dict(N=N, agree=ours.idxmin() in fastest_paper, rho=rho))
    r = pd.DataFrame(res)
    s = r.groupby("N").agg(a=("agree", "sum"), rho=("rho", "median"))
    row = {"Group of methods": name}
    for N in NS:
        row[f"N = {N:,}"] = f"{int(s.loc[N, 'a'])} / {s.loc[N, 'rho']:.2f}"
    row["All sizes"] = f"{int(r.agree.sum())} of {len(r)} / {r.rho.median():.2f}"
    rows.append(row)
write_table("table3_agreement", pd.DataFrame(rows),
            "Table 3. Agreement of the fastest method with Blanchot et al. (2023), number of agreeing groups out of 7 "
            "and median Spearman rank correlation of the method orderings")

# ---- Table 4 of the report: mean times at N = 20,000
t4m = [("Classic monocut", "T4"), ("Classic 1% CutAggr", "T4"), ("BbB 1% CutAggr", "T4"),
       ("In-out 1% CutAggr", "T5"), (BASE, "T5")]
rows = []
for p in ORDER:
    row = {"Problem": p}
    for meth, tab in t4m:
        g = df[(df.problem == p) & (df.N == 20000) & (df.method == meth)]
        ours = "†" if np.isinf(g.t).any() else nfmt(g.t.mean())
        pt = paper[(paper.table == tab) & (paper.problem == p) & (paper.N == 20000) & (paper.method == meth)].paper_time
        pv = "†" if np.isinf(pt.iloc[0]) else nfmt(pt.iloc[0])
        row["BbB 1% CutAggr γ = 0.5" if meth == BASE else meth] = f"{ours} / {pv}"
    rows.append(row)
write_table("table4_times_N20000", pd.DataFrame(rows),
            "Table 4. Mean solution time in seconds at N = 20,000, this study / Blanchot et al. (2023). "
            "† marks a group in which at least one run reached the 12-hour limit")

# ---- Figure 1 numbers: subproblems solved
x = ok[ok.method.isin(["BbB 1% CutAggr", "Classic 1% CutAggr"])].groupby(["problem", "N", "method"]).subproblems.mean().unstack("method")
rat = (x["Classic 1% CutAggr"] / x["BbB 1% CutAggr"]).unstack("N")
rat.round(2).to_csv(f"{OUT}/tables/figure1_subproblem_ratio.csv")
key("Figure 1", f"Subproblems solved, Classic 1% CutAggr / BbB 1% CutAggr at N = 20,000: 20term {rat.loc['20term', 20000]:.1f}, "
    f"product {rat.loc['product', 20000]:.1f}.")
ms = ok[ok.method.isin(["BbB 1% CutAggr", "Classic 1% CutAggr"])].groupby(["problem", "N", "method"]).master_solves.mean().unstack("method")
f = ms["BbB 1% CutAggr"] / ms["Classic 1% CutAggr"]
key("Figure 1", f"RMP solves, BbB 1% CutAggr / Classic 1% CutAggr: {f.min():.1f} to {f.max():.1f}.")

# ---- RMP share without aggregation, and EF
b1 = df[df.method == "BbB 1%"]                     # all runs, time-outs with their time at the limit
share = (b1.time_master / b1.time).groupby(b1.N).median()
key("Section 6.4", f"Median share of the RMP in the time of BbB 1%: {share.loc[1000]:.0%} at N = 1,000, "
    f"{share.loc[20000]:.0%} at N = 20,000.")
ef_ok = ok[ok.method.str.startswith("EF")]
key("Section 6.4", "EF solved by HiGHS: " + ", ".join(f"{len(ef_ok[ef_ok.N == N])} of 21 at N = {N:,}" for N in NS) + ".")

# ---- Figure 2 numbers: time to reach a gap of 1e-6
ef20 = df[df.method.str.startswith("EF") & (df.N == 20000) & (df.seed == 20000) & (df.status == "ok")].set_index("problem").obj
sp = {}
for p in ["20term", "Fleet20_3", "ssn", "product"]:
    ref = float(ef20.get(p, np.nan))
    if np.isnan(ref):
        ref = float(ok[(ok.problem == p) & (ok.N == 20000) & (ok.seed == 20000) & ok.method.str.startswith("BbB")].obj.median())
    tt = {}
    for meth, fn in [(BASE, "BbB_1__CutAggr_a=0.5"), ("In-out 1% CutAggr", "In-out_1__CutAggr")]:
        a = np.load(f"{REP}/traces/{p}_20000_20000_{fn}.npy")
        g = (ref - a[:, 3]) / abs(ref)
        hit = np.flatnonzero(g <= 1e-6)
        tt[meth] = a[hit[0], 2] if hit.size else np.inf
    sp[p] = tt["In-out 1% CutAggr"] / tt[BASE]
key("Figure 2", "Time to a lower bound gap of 1e-6, In-out 1% CutAggr / stabilized BbB 1% CutAggr: "
    + ", ".join(f"{p} {v:.1f}" for p, v in sp.items()) + ".")

# ---- Figure 3 and Table 5: stabilization
def gmean_ratio(table, prefix):
    t = pd.read_csv(f"{REP}/analysis/{table}.csv", header=[0, 1], index_col=[0, 1, 2])
    out = {}
    for m in t.columns.get_level_values(0).unique():
        r = t[(m, "ratio")].astype(float).replace(np.inf, np.nan).dropna()
        out[m.replace(prefix, "").strip() or "unstabilized"] = float(np.exp(np.log(r).mean()))
    return pd.Series(out)


g1, g5 = gmean_ratio("tableF3", "BbB 1% CutAggr"), gmean_ratio("tableF4", "BbB 5% CutAggr")
fig3 = pd.DataFrame({"1% batches": g1, "5% batches": g5}).sort_values("1% batches")
fig3.round(3).to_csv(f"{OUT}/tables/figure3_stabilization_gmean.csv")
key("Figure 3", "Geometric mean time ratio to the fastest setting (1% / 5% batches): "
    + "; ".join(f"{k} {v1:.2f} / {v5:.2f}" for k, (v1, v5) in fig3.iterrows()) + ".")

rows, best_max = [], {}
labels = [("a=0.5 b=0.5", "γ = 0.5, ρ = 0.5"), ("a=0.5", "γ = 0.5 (basic)"), ("a=0.5 b=0.1", "γ = 0.5, ρ = 0.1"),
          ("a=0.9 b=0.5", "γ = 0.9, ρ = 0.5"), ("a=0.1 b=0.9", "γ = 0.1, ρ = 0.9")]
for pct in (1, 5):
    piv = df[df.method.isin(analysis.stab_methods(pct))].pivot_table(index=["problem", "N", "seed"], columns="method", values="t")
    base = piv[f"BbB {pct}% CutAggr"]
    for s, _ in labels:
        piv[f"sp {s}"] = base / piv[f"BbB {pct}% CutAggr {s}"]
    best_max[pct] = max(piv[f"sp {s}"].replace(np.inf, np.nan).max() for s, _ in labels[:4])
    for s, lab in labels:
        rows.append(dict(setting=lab, batches=f"{pct}% batches", sp=piv[f"sp {s}"].median()))
t5 = pd.DataFrame(rows).pivot(index="setting", columns="batches", values="sp").reindex([l for _, l in labels]).round(2)
write_table("table5_stabilization_speedup", t5.reset_index().rename(columns={"setting": "Setting"}),
            "Table 5. Median speed-up over the unstabilized algorithm, over 84 instances")
key("Table 5", f"Largest speed-up of the four best settings on one instance: {best_max[1]:.1f} with 1% batches, "
    f"{best_max[5]:.1f} with 5% batches.")

# ---- Table 6: initial orders
PAPER_T6 = {  # Blanchot et al. (2023), Table 6: 90th percentile and slowest of 500 orders / fastest
    ("LandS", 5000): (1.5, 1.78), ("LandS", 10000): (1.4, 1.88), ("gbd", 5000): (1.6, 2.29), ("gbd", 10000): (1.7, 2.33),
    ("ssn", 5000): (1.2, 1.35), ("ssn", 10000): (1.2, 1.48), ("storm", 5000): (1.2, 1.55), ("storm", 10000): (1.2, 1.43),
    ("20term", 5000): (1.4, 1.77), ("20term", 10000): (1.4, 1.66), ("Fleet20_3", 5000): (1.1, 1.15),
    ("Fleet20_3", 10000): (1.1, 1.17), ("product", 5000): (1.2, 1.32), ("product", 10000): (1.1, 1.29)}
o = ok[ok.method.str.startswith(BASE + " order=")]
io = df[(df.method == "In-out 1% CutAggr") & (df.seed == df.N)].set_index(["problem", "N"]).t
rows = []
for p in ORDER:
    for N in (5000, 10000):
        s = o[(o.problem == p) & (o.N == N)].time
        rows.append({"Instance": f"{p}, N = {N:,}", "90th percentile, original": PAPER_T6[(p, N)][0],
                     "90th percentile, this study": round(s.quantile(0.9) / s.min(), 2),
                     "Slowest, original": PAPER_T6[(p, N)][1], "Slowest, this study": round(s.max() / s.min(), 2),
                     "Orders faster than In-out 1% CutAggr": f"{(s < io.loc[(p, N)]).mean():.0%}"})
t6 = pd.DataFrame(rows)
write_table("table6_initial_orders", t6, "Table 6. Time of the 90th percentile and of the slowest of 500 orders divided by "
            "the fastest time, and share of orders faster than In-out 1% CutAggr")
key("Table 6", f"90th percentile within 0.2 of the original on "
    f"{int(((t6['90th percentile, this study'] - t6['90th percentile, original']).abs() <= 0.2 + 1e-9).sum())} of 14 instances.")

# ---- tolerance and time split
gp = df[(df.method == BASE) | df.method.str.startswith(BASE + " gap=")].copy()
gp["gap"] = gp.method.str.extract(r"gap=([0-9.e-]+)")[0].fillna("1e-06").astype(float)
tm = gp.pivot_table(index=["problem", "N", "seed"], columns="gap", values="t")
mt = tm.groupby(level=["problem", "N"]).mean()      # mean time over the three seeds
f = (mt[1e-6] / mt[1e-3]).replace(np.inf, np.nan)
fN = f.groupby(level="N").median()
fp = f.xs("product", level="problem")
key("Section 6.7", f"Mean time with tolerance 1e-6 / 1e-3, median factor over the problems: {fN.min():.2f} to {fN.max():.2f} "
    f"across sizes; product: {fp.min():.2f} to {fp.max():.2f}.")
sh = {}
for meth in (BASE, "In-out 1% CutAggr", "Level Bundle"):
    g = ok[ok.method == meth]
    v = (g.time_sub / g.time).groupby(g.N).median()
    sh[meth] = f"{v.min():.0%} to {v.max():.0%}"
key("Section 6.7", "Median share of the subproblems in the run time: " + "; ".join(f"{k} {v}" for k, v in sh.items()) + ".")


# ====================================================================== extensions
def pairs(d, base, variant, limit=EXT_LIMIT):
    d = d.copy()
    d["tt"] = d.time.where(d.status == "ok", limit)
    b = d[d.method == base].set_index(["problem", "N", "seed"])
    v = d[d.method == base + variant].set_index(["problem", "N", "seed"])
    return b.join(v, lsuffix="_b", rsuffix="_v", how="inner")


# ---- basis certification (study 3)
A = latest(f"{ADA}/runs.csv")
sp_tab = {}
for v in (" cert", " acert"):
    j = pairs(A, BASE, v)
    j["sp"] = j.tt_b / j.tt_v
    j["lp_saved"] = 1 - j.lp_calls_v / j.subproblems_v
    g = j.groupby(["problem", "N"]).agg(sp=("sp", "median"), lp_saved=("lp_saved", "median"),
                                        bases=("bases_cached_v", "median"), frac_on=("cert_frac_on_v", "median"))
    sp_tab[v.strip()] = g
fig5 = pd.concat({k: v.sp.unstack("N") for k, v in sp_tab.items()}, names=["variant", "problem"]).round(3)
fig5.to_csv(f"{OUT}/tables/figure5_certification_speedup.csv")
bc, abc = sp_tab["cert"], sp_tab["acert"]
key("Figure 5", f"LP solves replaced by certificates with BC: LandS {bc.loc['LandS'].lp_saved.min():.0%} to "
    f"{bc.loc['LandS'].lp_saved.max():.0%}, gbd {bc.loc['gbd'].lp_saved.min():.0%} to {bc.loc['gbd'].lp_saved.max():.0%}; "
    f"other problems {bc.drop(['LandS', 'gbd'], level=0).lp_saved.min():.0%} to {bc.drop(['LandS', 'gbd'], level=0).lp_saved.max():.0%}.")
key("Figure 5", f"BC speed-up at N = 20,000: LandS {bc.loc[('LandS', 20000)].sp:.2f}, gbd {bc.loc[('gbd', 20000)].sp:.2f}. "
    f"Distinct bases at N = 20,000 (median): LandS {bc.loc[('LandS', 20000)].bases:,.0f}, gbd {bc.loc[('gbd', 20000)].bases:,.0f}, "
    f"ssn {bc.loc[('ssn', 20000)].bases:,.0f}. Slowest BC group: {1 / bc.sp.min():.2f} times the base time.")
oth = abc.drop(["LandS", "gbd"], level=0)
oth5 = oth[oth.index.get_level_values("N") >= 5000]
key("Figure 5", f"ABC: test active for {abc.loc[['LandS', 'gbd']].frac_on.min():.0%} to {abc.loc[['LandS', 'gbd']].frac_on.max():.0%} "
    f"of the subproblems on LandS and gbd, largest difference from BC there {(abc.loc[['LandS', 'gbd']].sp - bc.loc[['LandS', 'gbd']].sp).abs().max():.2f}; "
    f"on the other problems at N >= 5,000 active for {oth5.frac_on.min():.0%} to {oth5.frac_on.max():.0%} with speed-ups "
    f"{oth5.sp.min():.2f} to {oth5.sp.max():.2f}.")
key("Figure 5", f"Groups slowed down by more than 5%: {int((bc.sp < 1 / 1.05).sum())} of 28 with BC, "
    f"{int((abc.sp < 1 / 1.05).sum())} of 28 with ABC ({int(((abc.sp < 1 / 1.05) & (abc.index.get_level_values('N') == 1000)).sum())} of them at N = 1,000). "
    f"Largest ABC speed-up {abc.sp.max():.2f}.")

# ---- cut management (study 2)
E = latest(f"{EXT}/runs.csv")
summ = []
for v in (" del100", " del200", " skip"):
    j = pairs(E, "BbB 1%", v)
    j["sp"] = j.tt_b / j.tt_v
    for (p, N), g in j.groupby(["problem", "N"]):
        summ.append(dict(variant=v.strip(), problem=p, N=N, sp=g.sp.median(),
                         timeouts_base=int((g.status_b != "ok").sum()), timeouts_var=int((g.status_v != "ok").sum()),
                         share=g.time_master_b.sum() / g.tt_b.sum()))
S = pd.DataFrame(summ)
S.round(4).to_csv(f"{OUT}/tables/figure6_cut_management_summary.csv", index=False)

d100 = S[S.variant == "del100"].set_index(["problem", "N"])
rows = []
for p in ["ssn", "gbd", "LandS", "storm", "20term", "Fleet20_3", "product"]:
    sh = d100.loc[p].share
    row = {"Problem": p, "RMP share": f"{sh.min() * 100:.0f}–{sh.max() * 100:.0f}%"}
    for N in NS:
        r = d100.loc[(p, N)]
        row[f"N = {N:,}"] = ("Limit" if r.timeouts_base and r.timeouts_var else
                             f"more than {r.sp:.2f}" if r.timeouts_base else f"{r.sp:.2f}")
    rows.append(row)
write_table("table7_cut_deletion", pd.DataFrame(rows),
            "Table 7. Speed-up of CD-100 over BbB 1% (median over seeds) and share of the BbB 1% time spent in the RMP. "
            "\"Limit\" marks groups in which both methods reached the 3-hour limit on at least one seed")

tot = S.groupby(["problem", "N"])[["timeouts_base", "timeouts_var"]].sum().sum(axis=1)
conv = tot[tot == 0].index                       # groups in which every run of every method converged
rows = []
for v, name in (("del100", "CD-100"), ("del200", "CD-200"), ("skip", "CS")):
    g = S[S.variant == v].set_index(["problem", "N"]).loc[conv]
    hi = g.share >= 0.7
    rows.append({"Setting": name, "Mean speed-up": round(float(np.exp(np.log(g.sp).mean())), 2),
                 "Groups faster by more than 5%": int((g.sp > 1.05).sum()),
                 "Groups slower by more than 5%": int((g.sp < 1 / 1.05).sum()),
                 "Mean speed-up where the RMP share is at least 70%": round(float(np.exp(np.log(g.sp[hi]).mean())), 2)})
write_table("table8_cut_management", pd.DataFrame(rows),
            f"Table 8. Summary of the cut management settings over the {len(conv)} groups in which all methods converged "
            "(geometric mean of the median speed-ups)")
g = d100.loc[conv]
hi = g.share >= 0.7
key("Table 7", f"CD-100 over {len(conv)} groups: geometric mean speed-up {np.exp(np.log(g.sp).mean()):.2f}; "
    f"{np.exp(np.log(g.sp[hi]).mean()):.2f} over the {int(hi.sum())} groups with an RMP share of at least 70%, "
    f"{np.exp(np.log(g.sp[~hi]).mean()):.2f} over the others; correlation of log speed-up and share "
    f"{pearsonr(np.log(g.sp), g.share)[0]:.2f}.")
j = pairs(E, "BbB 1%", " skip")
j = j[(j.status_b == "ok") & (j.status_v == "ok")]
cs = (1 - j.cuts_v / j.cuts_b).groupby(level="problem").median()
key("Table 8", f"CS added {cs.min():.0%} to {cs.max():.0%} fewer cuts than BbB 1% (median per problem, converged runs).")

# ---- Table 9: gaps at the limit, against the best known optimal value of the instance
# reference: median objective of the converged runs of this study on the instance (as in the study notebook),
# else the replication's reference (EF optimum or median of the converged BbB runs)
ref_ext = E[E.status == "ok"].groupby(["problem", "N", "seed"])["obj"].median()
ref_rep = cons.groupby(["problem", "N", "seed"]).reference.first()
E["ref"] = [ref_ext.get((p, N, s), ref_rep.get((p, N, s), np.nan)) for p, N, s in zip(E.problem, E.N, E.seed)]
E["gap"] = ((E.ref - E.lb_best).abs() / E.ref.abs()).where(E.status != "ok", 0.0)
lim = E[(E.method == "BbB 1%") & (E.status != "ok")][["problem", "N"]].drop_duplicates()
rows = []
for p, N in sorted(map(tuple, lim.values), key=lambda x: (ORDER[::-1].index(x[0]), x[1])):
    row = {"Instance group": f"{p}, N = {N:,}" + (" (one seed)" if p in ("product", "Fleet20_3") and N == 20000 else "")}
    for v, name in (("", "BbB 1%"), (" del100", "CD-100"), (" del200", "CD-200"), (" skip", "CS")):
        g = E[(E.problem == p) & (E.N == N) & (E.method == "BbB 1%" + v)]
        nconv = int((g.status == "ok").sum())
        if nconv == len(g):
            row[name] = f"converged on {nconv} of {len(g)} seeds"
        else:
            row[name] = sci(g.gap.median()) + (f" ({'one seed' if nconv == 1 else f'{nconv} seeds'} converged)" if nconv else "")
    rows.append(row)
write_table("table9_gaps_at_limit", pd.DataFrame(rows), "Table 9. Median relative gap of the best lower bound at the 3-hour limit")

# ---- key numbers file
with open(f"{OUT}/report_numbers.md", "w") as f:
    f.write("# Numbers quoted in the report\n\nComputed by `reproduce/make_tables.py` from the committed results.\n")
    sec = None
    for s, t in KEY:
        if s != sec:
            f.write(f"\n## {s}\n")
            sec = s
        f.write(f"- {t}\n")
print("\n" + open(f"{OUT}/report_numbers.md").read())
