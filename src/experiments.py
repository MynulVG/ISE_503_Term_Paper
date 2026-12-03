"""Experiment registry and resumable parallel runner for the Benders-by-batch replication.

Usage (from the notebook, or a terminal on the compute node):
    python experiments.py config.json
Results are appended to <out_dir>/runs.csv as each run finishes; traces go to
<out_dir>/traces/. Re-running the same command skips finished runs.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one core per run, as in the paper

import csv, json, sys, time, socket, traceback, datetime
import multiprocessing as mp
import re, resource
import numpy as np

PROBLEMS = ["LandS", "gbd", "20term", "ssn", "storm", "Fleet20_3", "product"]
PROBLEM_RANK = {p: i for i, p in enumerate(["LandS", "gbd", "ssn", "storm", "20term", "Fleet20_3", "product"])}
THETA_LB = {"product": -1e10}               # options files: 0 elsewhere
GROUP_RANK = {"T3": 0, "T4": 1, "T5": 2, "STAB1": 3, "STAB5": 4, "GAP": 5, "T6": 6, "FIG6": 7, "EXT1": 8, "EXT2": 9}
# extension variants: method label suffix -> Options fields (on top of the base method)
EXT_SUFFIX = {" cert": dict(CERTIFY=True),
              " acert": dict(CERTIFY=True, CERTIFY_ADAPTIVE=True),
              " del200": dict(CUT_DELETE=True, CUT_DELETE_AGE=200, CUT_DELETE_EVERY=50),
              " del100": dict(CUT_DELETE=True, CUT_DELETE_AGE=100, CUT_DELETE_EVERY=25),
              " skip": dict(CUT_SKIP=True)}
EF_LABEL = "EF (HiGHS IPM)"
# 3 also adds the level bundle method (new runs only; existing methods unchanged).
# 4: level bundle confirms every infeasibility verdict with an exact LP test (other methods unchanged;
#    rerun_methods = ["Level Bundle"] re-runs its earlier runs).
# 5: extensions (EXT1: basis-certified batches, EXT2: cut deletion / skipping); base methods unchanged.
# 1: first HPC session. 2: valid dual bounds instead of THETA_LB = -1e10 (product) and time limits
#    enforced inside every LP solve. Results of version 1 are re-run where these changes matter.
CODE_VERSION = 5


def batch(N, pct):
    return max(1, int(round(N * pct / 100.0)))


def method_registry():
    """label -> (set of groups, builder(N, theta_lb) -> Options or 'EF')."""
    from bbb import Options
    R = {}

    def add(label, groups, fn):
        if label in R:
            R[label][0].update(groups)
        else:
            R[label] = (set(groups), fn)

    add("Classic monocut", {"T3", "T4"}, lambda N, lb: Options(
        ALGORITHM="BASE", CUT_AGGREGATION=True, CUT_AGGREGATION_LEVEL=2, THETA_LB=lb))
    add("Classic multicut", {"T3"}, lambda N, lb: Options(ALGORITHM="BASE", THETA_LB=lb))
    for pct in (1, 5, 10, 20):
        add(f"BbB {pct}%", {"T3"}, lambda N, lb, pct=pct: Options(BATCH_SIZE=batch(N, pct), THETA_LB=lb))
    for pct in (1, 5):
        add(f"Classic {pct}% CutAggr", {"T4"}, lambda N, lb, pct=pct: Options(
            ALGORITHM="BASE", CUT_AGGREGATION=True, CUT_AGGREGATION_LEVEL=1,
            BATCH_SIZE=batch(N, pct), THETA_LB=lb))
    for pct in (1, 5, 10, 20):
        g = {"T4"} | ({f"STAB{pct}"} if pct in (1, 5) else set())
        add(f"BbB {pct}% CutAggr", g, lambda N, lb, pct=pct: Options(
            BATCH_SIZE=batch(N, pct), CUT_AGGREGATION=True, THETA_LB=lb))
    for pct in (1, 5):
        for a in (0.1, 0.5, 0.9):                       # basic stabilization (Scheme 1)
            g = {f"STAB{pct}"} | ({"T5"} if (pct, a) == (1, 0.5) else set())
            add(f"BbB {pct}% CutAggr a={a}", g, lambda N, lb, pct=pct, a=a: Options(
                BATCH_SIZE=batch(N, pct), CUT_AGGREGATION=True, STEP_SIZE=a,
                ALPHA_STRAT="STATIQUE", THETA_LB=lb))
            for b in (0.1, 0.5, 0.9):                   # solution memory stabilization (Scheme 2)
                add(f"BbB {pct}% CutAggr a={a} b={b}", {f"STAB{pct}"},
                    lambda N, lb, pct=pct, a=a, b=b: Options(
                        BATCH_SIZE=batch(N, pct), CUT_AGGREGATION=True, STEP_SIZE=a,
                        ALPHA_STRAT="STATIQUE", MEMORY_TYPE="SOLUTION", BETA=b, THETA_LB=lb))
    add("In-out multicut", {"T5"}, lambda N, lb: Options(ALGORITHM="IN-OUT", STEP_SIZE=0.5, THETA_LB=lb))
    add("In-out monocut", {"T5"}, lambda N, lb: Options(
        ALGORITHM="IN-OUT", STEP_SIZE=0.5, CUT_AGGREGATION=True, CUT_AGGREGATION_LEVEL=2, THETA_LB=lb))
    for pct in (1, 5):
        add(f"In-out {pct}% CutAggr", {"T5"}, lambda N, lb, pct=pct: Options(
            ALGORITHM="IN-OUT", STEP_SIZE=0.5, CUT_AGGREGATION=True, CUT_AGGREGATION_LEVEL=1,
            BATCH_SIZE=batch(N, pct), THETA_LB=lb))
    # Level bundle (supplement Algorithm 2, C++ ALGORITHM=LEVEL): one aggregated cut per iteration.
    # The paper does not state lambda; 0.5 is our choice (C++ STEP_SIZE), kappa = 0.1 is fixed in the C++.
    add("Level Bundle", {"T5"}, lambda N, lb: Options(
        ALGORITHM="LEVEL", STEP_SIZE=0.5, CUT_AGGREGATION=True, CUT_AGGREGATION_LEVEL=2, THETA_LB=lb))
    add(EF_LABEL, {"T5"}, lambda N, lb: "EF")
    return R


def make_jobs(cfg):
    """List of job dicts, sorted so that small instances come first."""
    R = method_registry()
    groups = set(cfg["groups"])
    jobs = []
    for p in cfg["problems"]:
        for N in cfg["Ns"]:
            for k in cfg["seeds_k"]:
                for label, (g, _) in R.items():
                    gg = g & groups
                    if gg:
                        jobs.append(dict(problem=p, N=N, seed=N + k, method=label,
                                         group=min(gg, key=GROUP_RANK.get), groups="+".join(sorted(g))))
    base = "BbB 1% CutAggr a=0.5"
    if "GAP" in groups:
        for p in cfg["problems"]:
            for N in cfg["Ns"]:
                for k in cfg["seeds_k"]:
                    for gap in cfg.get("gaps", [1e-3, 1e-4, 1e-5]):
                        jobs.append(dict(problem=p, N=N, seed=N + k, method=f"{base} gap={gap:g}",
                                         group="GAP", groups="GAP"))
    if "T6" in groups:
        for p in cfg["problems"]:
            for N in cfg.get("t6_Ns", [5000]):
                for r in range(cfg.get("t6_orders", 20)):
                    jobs.append(dict(problem=p, N=N, seed=N, method=f"{base} order={r}",
                                     group="T6", groups="T6"))
    if "FIG6" in groups:      # Fig. 6: lower-bound gap over time, N = 20000, seed 20000
        N = cfg.get("fig6_N", 20000)
        for p in cfg.get("fig6_problems", ["20term", "product", "ssn", "Fleet20_3"]):
            for m in (base, "In-out 1% CutAggr"):
                jobs.append(dict(problem=p, N=N, seed=N, method=m, group="FIG6", groups="FIG6"))
    single = {tuple(x) for x in cfg.get("ext_single_seed", [])}    # (problem, N) run with one seed only
    for grp, base_m, variants in (("EXT1", "BbB 1% CutAggr a=0.5", cfg.get("ext1_variants", ["", " cert"])),
                                  ("EXT2", "BbB 1%", cfg.get("ext2_variants", ["", " del200", " del100", " skip"]))):
        if grp not in groups:
            continue
        for p in cfg["problems"]:
            for N in cfg["Ns"]:
                ks = cfg["seeds_k"][:1] if (p, N) in single else cfg["seeds_k"]
                for k in ks:
                    for v in variants:
                        jobs.append(dict(problem=p, N=N, seed=N + k, method=base_m + v, group=grp, groups=grp))
    uniq = {}
    for j in jobs:                                  # same run requested by two groups: keep one
        uniq.setdefault((j["problem"], j["N"], j["seed"], j["method"]), j)
    jobs = list(uniq.values())
    pt = paper_times(cfg.get("paper_tables", "paper_tables.csv"))
    obs = {}
    for pr in cfg.get("prior_runs", []):          # e.g. the replication's runs.csv, for time estimates
        if os.path.isfile(pr):
            obs.update(observed_times(pr))
    obs.update(observed_times(f'{cfg["out_dir"]}/runs.csv'))
    for j in jobs:
        j["run_id"] = f'{j["problem"]}|{j["N"]}|{j["seed"]}|{j["method"]}'
        j["is_ef"] = j["method"] == EF_LABEL
        j["est"] = estimate_seconds(j, cfg, pt, obs)
    if cfg.get("order") == "longest_first":
        # long runs (hours) must start at the beginning of a session to finish inside it
        jobs.sort(key=lambda j: (-j["est"], j["N"], GROUP_RANK[j["group"]], PROBLEM_RANK[j["problem"]],
                                 j["seed"], j["method"]))
    else:
        # smallest N first (complete picture early); within an N, longest runs first
        jobs.sort(key=lambda j: (j["N"], -j["est"], GROUP_RANK[j["group"]], PROBLEM_RANK[j["problem"]],
                                 j["seed"], j["method"]))
    return jobs


def _base_method(m):
    m = m.split(" gap=")[0].split(" order=")[0]
    for suf in EXT_SUFFIX:
        if m.endswith(suf):
            return m[:-len(suf)]
    return m


def run_files(path):
    """The results files that belong together: runs.csv (Benders job) and runs_ef.csv (the
    extensive-form job, written by a separate batch job). Later files supersede earlier ones."""
    base = os.path.dirname(path) or "."
    return [f for f in (f"{base}/runs.csv", f"{base}/runs_ef.csv") if os.path.isfile(f)]


def _latest_rows(path):
    latest = {}
    for fn in run_files(path):
        with open(fn, newline="") as f:
            for r in csv.DictReader(f):
                latest[r["run_id"]] = r
    return latest


def read_runs(out_dir):
    """All results as one DataFrame (latest row per run)."""
    import pandas as pd
    rows = list(_latest_rows(f"{out_dir}/runs.csv").values())
    df = pd.DataFrame(rows, columns=FIELDS) if rows else pd.DataFrame(columns=FIELDS)
    for c in NUMERIC_FIELDS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def observed_times(path):
    """(problem, method, N) -> mean time of finished runs; a time-out counts as its limit."""
    obs = {}
    for r in _latest_rows(path).values():
        if r["status"] not in ("ok", "timeout") or not r.get("time"):
            continue
        k = (r["problem"], _base_method(r["method"]), int(r["N"]))
        obs.setdefault(k, []).append(float(r["time"]))
    return {k: float(np.mean(v)) for k, v in obs.items()}


def paper_times(path):
    pt = {}
    if os.path.isfile(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                pt[(r["problem"], int(r["N"]), r["method"])] = float(r["paper_time"])
    return pt


def estimate_seconds(j, cfg, pt, obs=None):
    """Rough run time, capped at the limit: our own time for the same problem and method at the
    same N if we have one, else at the largest smaller N scaled by (N / N_small)^1.1, else the
    paper's C++ time x3 (Benders) or x10 (extensive form)."""
    lim = cfg.get("ef_time_limit", 3600) if j["method"] == EF_LABEL else cfg.get("time_limit", 3600)
    base = _base_method(j["method"])
    if obs:
        smaller = [n for (p, m, n) in obs if p == j["problem"] and m == base and n <= j["N"]]
        if smaller:
            n0 = max(smaller)
            return min(lim, obs[(j["problem"], base, n0)] * (j["N"] / n0) ** 1.1)
    m = "CPLEX Barrier" if j["method"] == EF_LABEL else base
    t = pt.get((j["problem"], j["N"], m), pt.get((j["problem"], j["N"], "BbB 1% CutAggr a=0.5"), 600.0))
    return min(lim, (10 if j["method"] == EF_LABEL else 3) * (t if np.isfinite(t) else lim))


def build_options(job, R=None):
    from bbb import Options
    from dataclasses import replace
    R = R or method_registry()
    lb = THETA_LB.get(job["problem"], 0.0)
    m = job["method"]
    extra = {}
    if " gap=" in m:
        m, g = m.split(" gap=")
        extra["GAP"] = float(g)
    if " order=" in m:
        m, r = m.split(" order=")
        extra["SHUFFLE_SEED"] = int(r)
    for suf, fields in EXT_SUFFIX.items():
        if m.endswith(suf):
            m = m[:-len(suf)]
            extra.update(fields)
    o = R[m][1](job["N"], lb)
    return o if o == "EF" else replace(o, **extra)


# ------------------------------------------------------------------ worker
_CACHE = {}


def _instance(data_dir, p, N, seed):
    from smps import load_problem, sample_scenarios
    from bbb import solve_mean_value
    key = (p, N, seed)
    if key not in _CACHE:
        if len(_CACHE) >= 3:
            _CACHE.pop(next(iter(_CACHE)))
        if ("P", p) not in _CACHE:
            _CACHE[("P", p)] = load_problem(f"{data_dir}/{p}", p)
        P = _CACHE[("P", p)]
        D = P.rhs_matrix(sample_scenarios(P.entries, N, seed))
        t = time.perf_counter(); xi = solve_mean_value(P, D); t = time.perf_counter() - t
        _CACHE[key] = (P, D, xi, t)
    return _CACHE[key]


def run_job(job, cfg, hard_stop=None):
    """Run one job. hard_stop (epoch seconds): the session ends then, so the run's own limit is
    cut to the time left; a run stopped by the session end (not by its own limit) is recorded
    as "interrupted" and re-run in a later session."""
    from bbb import run_benders, solve_extensive_form
    row = dict(run_id=job["run_id"], problem=job["problem"], N=job["N"], seed=job["seed"],
               method=job["method"], group=job["group"], groups=job["groups"],
               host=socket.gethostname(), code_version=CODE_VERSION)
    lim = cfg["ef_time_limit"] if job["method"] == EF_LABEL else cfg["time_limit"]
    eff = lim if hard_stop is None else min(lim, hard_stop - time.time())
    cut = eff < lim - 1
    try:
        if eff < 30:
            raise TimeoutError("session ending")
        P, D, xi, t_mv = _instance(cfg["data_dir"], job["problem"], job["N"], job["seed"])
        o = build_options(job)
        if hard_stop is not None:                      # instance loading took time too
            eff = min(lim, hard_stop - time.time()); cut = eff < lim - 1
        if o == "EF":
            r = solve_extensive_form(P, D, time_limit=eff)
            row.update(status="ok" if r["converged"] else ("interrupted" if cut else "timeout"),
                       obj=r["obj"], lb=r["obj"], time=r["time"], time_limit=lim, ef_rows=r["rows"],
                       ef_cols=r["cols"], ef_status=r["status"])
        else:
            o.TIME_LIMIT = eff
            r, _ = run_benders(P, D, o, x_init=xi)
            tr = r.pop("trace", None)
            if tr is not None:
                os.makedirs(f'{cfg["out_dir"]}/traces', exist_ok=True)
                np.save(f'{cfg["out_dir"]}/traces/{safe(job["run_id"])}.npy', tr)
            st = "ok" if r["converged"] else ("timeout" if r["timed_out"] else "not_converged")
            if st == "timeout" and cut:
                st = "interrupted"
            row.update(status=st, time_limit=lim, **{k: v for k, v in r.items()})
            row["time_mean_value"] = t_mv
    except TimeoutError:
        row.update(status="interrupted", time_limit=lim, error="session ending")
    except MemoryError:
        row.update(status="error", error="MemoryError")
    except Exception as e:
        row.update(status="error", error=f"{type(e).__name__}: {e}"[:300],
                   tb=traceback.format_exc()[-800:])
    row["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    return row


def safe(s):
    return "".join(ch if ch.isalnum() or ch in "-_.=" else "_" for ch in s)


# ------------------------------------------------------------------ runner
FIELDS = ["run_id", "problem", "N", "seed", "method", "group", "groups", "status", "obj", "lb",
          "converged", "time", "time_limit", "time_master", "time_sub", "time_mean_value",
          "iterations", "master_solves", "subproblems", "cuts", "lp_recoveries", "timed_out",
          "ef_rows", "ef_cols", "ef_status", "theta_lb_mode", "code_version", "host",
          "finished_at", "error", "tb", "max_rss_gb", "attempt",
          "lp_calls", "certified", "time_certify", "bases_cached", "cert_switch_off", "cert_frac_on",
          "lb_best", "cuts_skipped", "cuts_deleted", "deletions", "time_delete", "max_master_rows"]


NUMERIC_FIELDS = ["N", "seed", "obj", "lb", "time", "time_limit", "time_master", "time_sub",
                  "time_mean_value", "iterations", "master_solves", "subproblems", "cuts",
                  "lp_recoveries", "ef_rows", "ef_cols", "code_version", "max_rss_gb", "attempt",
                  "lp_calls", "certified", "time_certify", "bases_cached", "cert_switch_off", "cert_frac_on",
                  "lb_best", "cuts_skipped", "cuts_deleted", "deletions", "time_delete", "max_master_rows"]


def stale_v1(r):
    """Version-1 results that version 2 must redo: every 'product' run (different epigraph
    bound), errors, and timeouts that overran the limit (limit checked only between iterations)."""
    if int(float(r.get("code_version") or 1)) >= 2:
        return False
    if r["problem"] == "product" or r["status"] == "error":
        return True
    lim = float(r.get("time_limit") or 0)
    return r["status"] == "timeout" and lim > 0 and float(r.get("time") or 0) > 1.05 * lim


def load_done(path, cfg):
    """Run ids whose latest row counts as finished (over runs.csv and runs_ef.csv)."""
    latest = _latest_rows(path)
    done = set()
    for rid, r in latest.items():
        if stale_v1(r) or r["status"] == "interrupted":
            continue
        if r["status"] == "crashed" and int(float(r.get("attempt") or 1)) < 2:
            continue                        # a run whose process died is retried once, with more memory
        if r["status"] == "timeout" and float(r.get("time_limit") or 0) < cfg["time_limit"] - 1:
            continue                        # re-run timeouts if the limit was raised
        if (r["problem"] in cfg.get("rerun_problems", []) and not r["method"].startswith("EF")
                and int(float(r.get("code_version") or 1)) < CODE_VERSION):
            continue                        # problems whose Benders runs are redone with new code
        if (_base_method(r["method"]) in cfg.get("rerun_methods", [])
                and int(float(r.get("code_version") or 1)) < CODE_VERSION):
            continue                        # methods whose runs are redone with new code
        if r["status"] == "error" and (cfg.get("retry_errors", False)
                                       or int(float(r.get("code_version") or 1)) < CODE_VERSION):
            continue                        # errors from an older code version are retried
        done.add(rid)
    return done


def migrate_csv(path):
    """Rewrite runs.csv with the current column list if it was written by an older version."""
    if not os.path.isfile(path):
        return
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames == FIELDS:
            return
        rows = list(rd)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def session_deadline(cfg):
    """When to stop starting runs: the earlier of session_hours from now and the SLURM job's end."""
    end = time.time() + cfg["session_hours"] * 3600
    jid = os.environ.get("SLURM_JOB_ID")
    if jid:
        try:
            import subprocess
            out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%e"], capture_output=True,
                                 text=True, timeout=20).stdout.strip()
            end = min(end, datetime.datetime.fromisoformat(out).timestamp())
        except Exception:
            pass
    return end - cfg["stop_margin_min"] * 60


def log(cfg, msg):
    line = f'{datetime.datetime.now():%H:%M:%S} {msg}'
    print(line, flush=True)
    with open(f'{cfg["out_dir"]}/{cfg.get("log_name", "run.log")}', "a") as f:
        f.write(line + "\n")


# ------------------------------------------------- one process per run, memory-aware
HEAVY = re.compile(r"^(Classic multicut|In-out multicut|BbB \d+%( del\d+| skip)?)$")   # one cut per subproblem: big masters


def memory_estimate(j, obs_mem, attempt=0):
    """Expected peak memory of a run in GB: our own measured peak for the same problem and method
    at the same or the largest smaller N (scaled by N), else a default by kind of method.
    A run whose process died before gets twice its estimate."""
    base = _base_method(j["method"])
    smaller = [n for (p, m, n) in obs_mem if p == j["problem"] and m == base and n <= j["N"]]
    est_obs = None
    if smaller:
        n0 = max(smaller)
        est_obs = obs_mem[(j["problem"], base, n0)] * (1.1 if n0 == j["N"] else 1.2 * j["N"] / n0)
    if j["is_ef"]:
        est = 1.0 + 2.2 * j["N"] / 1000
    elif HEAVY.match(base):
        # these masters keep one cut per subproblem solved, each with one coefficient per
        # first-stage variable; calibrated so that product (1500 variables) at N = 20,000 counts as
        # ~40 GB (measured: 9,050 product cuts = 1.05 GB, 100,000 20term cuts = 0.67 GB)
        est = 0.5 + HEAVY_GB_PER_VAR_1000 * N1.get(j["problem"], 100) * j["N"] / 1000
    else:
        est = 0.5 + 0.05 * j["N"] / 1000
    if est_obs is not None:
        # a measured peak replaces the default, except for the cut-heavy methods, whose memory
        # keeps growing with run time: a shorter measured run must not lower their estimate
        est = max(est, est_obs) if HEAVY.match(base) else est_obs
    return est * (2 ** attempt)


HEAVY_GB_PER_VAR_1000 = 0.0013
N1 = {"LandS": 4, "gbd": 17, "20term": 63, "ssn": 89, "storm": 121, "Fleet20_3": 60, "product": 1500}


def observed_memory(path):
    obs = {}
    for r in _latest_rows(path).values():
        try:
            g = float(r.get("max_rss_gb") or "nan")
        except ValueError:
            continue
        if g == g and r["status"] in ("ok", "timeout"):
            k = (r["problem"], _base_method(r["method"]), int(r["N"]))
            obs[k] = max(obs.get(k, 0.0), g)
    return obs


def memory_budget_gb(cfg):
    mb = os.environ.get("SLURM_MEM_PER_NODE")
    if mb:
        total = float(mb) / 1024
    elif cfg.get("mem_gb"):
        total = float(cfg["mem_gb"])
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    return 0.85 * total


def _child(job, cfg, hard_stop, path):
    """Runs one job in its own process and writes its result row to path (JSON)."""
    if os.environ.get("BBB_CRASH_TEST") and os.environ["BBB_CRASH_TEST"] in job["run_id"]:
        os.kill(os.getpid(), 9)                                  # test hook: simulate an OOM kill
    row = run_job(job, cfg, hard_stop)
    row["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # kB -> GB
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(row, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def main(cfg_path, only=None):
    """only: None (all runs), "bd" (Benders runs only) or "ef" (extensive forms only, written to
    runs_ef.csv so that two batch jobs never append to the same file).

    Every run gets its own process. A run whose process dies (usually killed for using too much
    memory) is recorded as "crashed" and retried once with twice the memory estimate; the other
    runs are not affected. New runs start only while (a) a worker is free, (b) the run is
    expected to finish before the session ends, and (c) the expected memory of all running runs
    stays within 85% of the job's memory."""
    cfg = json.load(open(cfg_path))
    sfx = "_ef" if only == "ef" else ""
    cfg["log_name"] = f"run{sfx}.log"
    if cfg.get("workers") in (None, 0, "auto"):        # batch job: use the cores of this job
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        cfg["workers"] = max(1, n - 1)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    tmpdir = f'{cfg["out_dir"]}/tmp{sfx}'
    os.makedirs(tmpdir, exist_ok=True)
    csv_path = f'{cfg["out_dir"]}/runs{sfx}.csv'
    migrate_csv(csv_path)
    jobs = make_jobs(cfg)
    done = load_done(csv_path, cfg)
    latest = _latest_rows(csv_path)
    prev_attempt = {k: int(float(r.get("attempt") or 1)) for k, r in latest.items() if r["status"] == "crashed"}
    todo = [j for j in jobs if j["run_id"] not in done
            and (only is None or j["is_ef"] == (only == "ef"))]
    obs_mem = {}
    for pr in cfg.get("prior_runs", []):
        if os.path.isfile(pr):
            obs_mem.update(observed_memory(pr))
    obs_mem.update(observed_memory(csv_path))
    for j in todo:
        j["attempt"] = prev_attempt.get(j["run_id"], 0)
        j["mem"] = memory_estimate(j, obs_mem, j["attempt"])
    deadline = session_deadline(cfg)
    hard_stop = deadline + cfg["stop_margin_min"] * 60 - 180     # results written, script can resubmit
    budget = memory_budget_gb(cfg)
    with open(f'{cfg["out_dir"]}/runner_deadline{sfx}.txt', "w") as f:
        f.write(str(deadline))
    log(cfg, f"code version {CODE_VERSION}; new runs start until "
             f"{datetime.datetime.fromtimestamp(deadline):%Y-%m-%d %H:%M}")
    log(cfg, f"{len(jobs)} runs in the plan, {len(jobs) - len(todo)} already done, {len(todo)} to run; "
             f"time limit {cfg['time_limit']} s" + (f" (this job: {only} runs only)" if only else ""))
    queues = {"ef": [j for j in todo if j["is_ef"]], "bd": [j for j in todo if not j["is_ef"]]}
    caps = {"ef": (min(cfg["ef_workers"], cfg["workers"]) if only == "ef"
                   else min(cfg["ef_workers"], max(1, cfg["workers"] // 2))) if queues["ef"] else 0}
    caps["bd"] = (max(1, cfg["workers"] - caps["ef"]) if queues["bd"] else 0)
    log(cfg, f"workers: {caps['bd']} for Benders runs, {caps['ef']} for extensive forms; "
             f"memory budget {budget:.0f} GB")
    ctx = mp.get_context("spawn")
    running = {}                 # run_id -> dict(proc, job, kind, path)
    n_done, n_final, t0 = 0, 0, time.time()
    new_file = not os.path.isfile(csv_path)
    fcsv = open(csv_path, "a", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=FIELDS, extrasaction="ignore")
    if new_file:
        writer.writeheader(); fcsv.flush()
    lim = lambda j: cfg["ef_time_limit"] if j["is_ef"] else cfg["time_limit"]

    def record(row, j):
        nonlocal n_done, n_final
        writer.writerow(row); fcsv.flush()
        n_done += 1
        n_final += row.get("status") != "interrupted"
        t = row.get("time")
        t = float(t) if t not in (None, "") else float("nan")
        log(cfg, f'[{n_done}/{len(todo)}] {row["status"]:8s} {t:9.1f}s  {j["run_id"]}'
                 + (f'  ({row["error"]})' if row.get("status") in ("crashed", "error") else ""))

    def start_runs():
        started = 0
        for kind in ("ef", "bd"):
            while sum(1 for v in running.values() if v["kind"] == kind) < caps.get(kind, 0) and queues[kind]:
                left = deadline - time.time()
                if left <= 0 or hard_stop - time.time() < 60:
                    return started
                used = sum(v["job"]["mem"] for v in running.values())
                k = next((i for i, j in enumerate(queues[kind])
                          if min(1.2 * j["est"], lim(j)) <= left
                          and (used + j["mem"] <= budget or not running)), None)
                if k is None:
                    break
                j = queues[kind].pop(k)
                path = f'{tmpdir}/{safe(j["run_id"])}.json'
                if os.path.exists(path):
                    os.remove(path)
                pr = ctx.Process(target=_child, args=(j, cfg, hard_stop, path), daemon=False)
                pr.start()
                running[j["run_id"]] = dict(proc=pr, job=j, kind=kind, path=path)
                started += 1
        return started

    start_runs()
    while running:
        time.sleep(1.0)
        for rid, v in list(running.items()):
            pr, j = v["proc"], v["job"]
            if pr.is_alive():
                if time.time() > hard_stop + 150:            # safety net: the run ignored its limit
                    pr.kill()
                continue
            pr.join()
            running.pop(rid)
            row = None
            if os.path.exists(v["path"]):
                try:
                    row = json.load(open(v["path"]))
                except Exception:
                    row = None
                os.remove(v["path"])
            if row is None:
                code = pr.exitcode
                interrupted = time.time() > hard_stop
                row = dict(run_id=j["run_id"], problem=j["problem"], N=j["N"], seed=j["seed"],
                           method=j["method"], group=j["group"], groups=j["groups"],
                           status="interrupted" if interrupted else "crashed",
                           time_limit=lim(j), code_version=CODE_VERSION, host=socket.gethostname(),
                           attempt=j["attempt"] + 1,
                           error=("killed at the session end" if interrupted else
                                  f"process died (exit code {code}; {'killed: out of memory?' if code in (-9, 137) else 'see slurm output'}); "
                                  f"memory estimate {j['mem']:.1f} GB"),
                           finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
            else:
                row["attempt"] = j["attempt"] + 1
            record(row, j)
        start_runs()
    fcsv.close()
    left = sum(len(q) for q in queues.values())
    log(cfg, f"finished this session: {n_done} runs in {(time.time() - t0) / 3600:.2f} h; "
             f"{left} runs left (re-launch to continue)")
    with open(f'{cfg["out_dir"]}/last_session{sfx}.json', "w") as f:      # read by the batch script
        json.dump(dict(finished=n_final, recorded=n_done, not_started=left,
                       ended=datetime.datetime.now().isoformat()), f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
