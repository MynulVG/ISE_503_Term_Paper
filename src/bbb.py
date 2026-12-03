"""Python/HiGHS port of the Benders algorithms of Blanchot et al. (2023).

The control flow follows the authors' C++ reference implementation
(https://gitlab.inria.fr/edge/benders-by-batch, files Benders.cpp and
BendersFunctions.cpp) as closely as possible, so that iteration counts and
subproblem counts are comparable with the paper. Option names are the C++ ones.

Algorithms (ALGORITHM):
  BASE              classic Benders (Algorithm 1): all subproblems at every iteration
  IN-OUT            classic Benders with in-out stabilization (dynamic alpha)
  BENDERS_BY_BATCH  Benders by batch (Algorithms 2 and 3)
  LEVEL             level bundle with one aggregated cut per iteration (supplement, Algorithm 2;
                    C++ Benders::solve_level). Its master is a convex QP, solved by HiGHS's QP solver.
Cuts:
  CUT_AGGREGATION=False                 multicut (one epigraph variable per scenario)
  CUT_AGGREGATION=True, LEVEL=1         one aggregated cut per batch ("CutAggr")
  CUT_AGGREGATION=True, LEVEL=2         monocut (BASE / IN-OUT only)

Places where the C++ code differs from the paper's text are kept as in the
C++ and marked "C++:" in comments.
"""
from dataclasses import dataclass, asdict
import time
import numpy as np
import scipy.sparse as sp
import highspy

INF = highspy.kHighsInf


# ------------------------------------------------------------------ options
@dataclass
class Options:
    ALGORITHM: str = "BENDERS_BY_BATCH"   # BASE | IN-OUT | BENDERS_BY_BATCH | LEVEL
    GAP: float = 1e-6
    GAP_TYPE: str = "RELATIVE"
    TIME_LIMIT: float = -1.0              # seconds, -1 = none (checked between iterations, as in C++)
    MAX_ITERATIONS: int = -1
    THETA_LB: float = 0.0
    INIT_MEAN_VALUE_SOLUTION: bool = True
    BATCH_SIZE: int = 1                   # number of subproblems per batch (not a percentage)
    CUT_AGGREGATION: bool = False
    CUT_AGGREGATION_LEVEL: int = 2
    STEP_SIZE: float = 1.0                # alpha in (0, 1]; 1 = no stabilization; LEVEL: lambda in [0, 1)
    ALPHA_STRAT: str = "DYNAMIC"          # IN-OUT only
    BETA: float = 0.0                     # memory parameter (BbB, MEMORY_TYPE=SOLUTION)
    MEMORY_TYPE: str = "WITHOUT"          # WITHOUT | SOLUTION
    CUT_MASTER_TOL: float = -1e-1         # C++ default
    SHUFFLE_SEED: int = -1                # >= 0: random initial order of subproblems (Table 6)
    AUTO_THETA_LB: bool = True            # replace THETA_LB <= -1e9 by valid dual bounds (see dual_theta_bounds)
    CERTIFY: bool = False                 # extension 1: certify subproblems with cached optimal bases
    CERTIFY_MAX_BASES: int = 4096         # cache size (least recently used basis evicted)
    CERTIFY_MAX_TRIES: int = 4            # shared bases tried per batch after each scenario's own
    CERTIFY_ADAPTIVE: bool = False        # switch certification off while it costs more than it saves
    CERTIFY_WINDOW: int = 1000            # subproblems per adaptive decision
    CUT_DELETE: bool = False              # extension 2: delete cuts inactive for CUT_DELETE_AGE solves
    CUT_DELETE_AGE: int = 10              # consecutive master solves with positive slack
    CUT_DELETE_EVERY: int = 10            # try a deletion every this many master solves
    CUT_DELETE_MIN: int = 100             # do not delete fewer cuts than this at once
    CUT_SLACK_TOL: float = 1e-7           # relative slack above which a cut counts as inactive
    CUT_SKIP: bool = False                # extension 2b: do not add a per-scenario cut that the master
    CUT_SKIP_TOL: float = 1e-9            #   already satisfies at x0 (relative), BbB without aggregation


# ------------------------------------------------------------ HiGHS helpers
def _inf(a):
    a = np.asarray(a, dtype=float).copy()
    a[a == np.inf] = INF
    a[a == -np.inf] = -INF
    return a


def _highs(**opts):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    for k, v in opts.items():
        h.setOptionValue(k, v)
    return h


def _pass_lp(h, cost, col_lo, col_up, row_lo, row_up, M):
    lp = highspy.HighsLp()
    M = sp.csc_matrix(M)
    lp.num_col_, lp.num_row_ = M.shape[1], M.shape[0]
    lp.col_cost_ = np.asarray(cost, dtype=float)
    lp.col_lower_, lp.col_upper_ = _inf(col_lo), _inf(col_up)
    lp.row_lower_, lp.row_upper_ = _inf(row_lo), _inf(row_up)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = M.indptr.astype(np.int32)
    lp.a_matrix_.index_ = M.indices.astype(np.int32)
    lp.a_matrix_.value_ = M.data.astype(float)
    h.passModel(lp)


def _row_bounds(sense, rhs):
    lo = np.where(sense == "L", -np.inf, rhs)
    up = np.where(sense == "G", np.inf, rhs)
    return lo, up


def _status(h):
    return h.getModelStatus() == highspy.HighsModelStatus.kOptimal


class TimeUp(Exception):
    """The run's time limit was reached inside an LP solve."""


def _robust_run(h, deadline=None, primal_only=False):
    """Run; if warm-started simplex stalls or fails, restart from scratch, then try fallbacks.
    With a deadline (time.perf_counter() value), every solve is limited to the time left:
    HiGHS's time_limit is compared with the object's cumulative run time, hence the offset."""
    def go():
        if deadline is not None:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                raise TimeUp
            h.setOptionValue("time_limit", h.getRunTime() + rem)
        # Cap simplex iterations: a warm-started dual simplex can stall on a degenerate storm
        # master (775,000 iterations, 90 s, for an LP of 1,107 rows and 10,121 columns). The cap
        # sends it to the fallbacks below; most solves need under 4 (rows + cols) iterations.
        # The last fallback (interior point, whose crossover counts simplex iterations) is uncapped.
        last = h.getOptionValue("solver")
        last = (last[1] if isinstance(last, tuple) else last) == "ipm"
        h.setOptionValue("simplex_iteration_limit",
                         2**31 - 1 if last else int(max(50000, 10 * (h.getNumRow() + h.getNumCol()))))
        h.run()
        if h.getModelStatus() == highspy.HighsModelStatus.kTimeLimit:
            raise TimeUp
        return _status(h)
    if go():
        return 0
    h.clearSolver()
    if go():
        return 1
    # Fallbacks, each from scratch. On the storm master (|A| up to 8e6, rhs up to 6e8) the warm
    # dual simplex sometimes ends "Unknown" with a small unscaled primal infeasibility; primal
    # simplex, no scaling, no presolve or IPM each solve it to the same optimum.
    # The master needs only its primal solution, so for it interior point without crossover is
    # tried early: near the end of a storm run, crossover alone took over 10^6 iterations.
    fallbacks = [{"simplex_strategy": 4}]
    if primal_only:
        fallbacks.append({"solver": "ipm", "run_crossover": "off"})
    fallbacks += [{"simplex_scale_strategy": 0}, {"presolve": "off"}, {"solver": "ipm"}]
    defaults = {"simplex_strategy": None, "simplex_scale_strategy": None, "presolve": None,
                "solver": None, "run_crossover": None}
    for k in defaults:
        v = h.getOptionValue(k)
        defaults[k] = v[1] if isinstance(v, tuple) else v
    for opts in fallbacks:
        for k, v in opts.items():
            h.setOptionValue(k, v)
        h.clearSolver()
        try:
            ok = go()
        finally:
            for k in opts:
                h.setOptionValue(k, defaults[k])
        if ok:
            return 1
    raise RuntimeError(f"LP status {h.modelStatusToString(h.getModelStatus())}")


def dual_theta_bounds(P, D, x_ref):
    """Valid lower bounds L_s <= phi_s(x) for every scenario s and every first-stage-feasible x.

    For any dual vector pi with the right signs, weak duality gives
        phi_s(x) >= pi'(d_s - T x) + sum_j min_{y_j in [lb_j, ub_j]} (g - W'pi)_j y_j
                 >= pi'd_s + min_{x in X} (-(T'pi)'x) + const_y.
    pi is taken from the subproblem with the average right-hand side at x_ref. Used instead of
    the authors' THETA_LB = -1e10 for 'product', which makes HiGHS's master LP numerically
    unstable (warm-started and restarted solves stall). Returns None if no finite bound exists."""
    sense = P.row_sense
    h = _highs(solver="simplex", simplex_strategy=1)
    lo, up = _row_bounds(sense, D.mean(axis=0) - P.T @ x_ref)
    _pass_lp(h, P.g, P.y_lb, P.y_ub, lo, up, P.W)
    _robust_run(h)
    pi = np.array(h.getSolution().row_dual)
    pi = np.where(sense == "G", np.maximum(pi, 0), np.where(sense == "L", np.minimum(pi, 0), pi))
    rc = P.g - P.W.T @ pi
    with np.errstate(invalid="ignore"):
        y_term = np.where(rc >= 0, rc * P.y_lb, rc * P.y_ub)   # min of rc_j * y_j over the box
    if not np.all(np.isfinite(y_term)):
        bad = rc < 0
        if np.any(rc[bad] < -1e-9 * np.maximum(1.0, np.abs(P.g[bad]))):
            return None
        y_term = np.where(np.isfinite(y_term), y_term, 0.0)     # rounding-level negatives only
    q = -(P.T.T @ pi)
    hx = _highs(solver="simplex")
    _pass_lp(hx, q, P.x_lb, P.x_ub, P.A_lo, P.A_up, P.A)
    hx.run()
    if not _status(hx):
        return None
    const = hx.getInfo().objective_function_value + y_term.sum()
    L = D @ pi + const
    return L - (1e-6 * np.abs(L) + 1.0)                         # safety margin for rounding


# ---------------------------------------------------- deterministic problems
def solve_extensive_form(P, D, time_limit=None, solver="ipm"):
    """Deterministic equivalent ("CPLEX Barrier" baseline of the paper) with HiGHS."""
    N = D.shape[0]
    M = sp.bmat([[P.A, None],
                 [sp.vstack([P.T] * N), sp.block_diag([P.W] * N)]], format="csc")
    lo2, up2 = _row_bounds(np.tile(P.row_sense, N), D.ravel())
    h = _highs(solver=solver, run_crossover="on")
    if time_limit and time_limit > 0:
        h.setOptionValue("time_limit", float(time_limit))
    _pass_lp(h, np.concatenate([P.c, np.tile(P.g / N, N)]),
             np.concatenate([P.x_lb, np.tile(P.y_lb, N)]),
             np.concatenate([P.x_ub, np.tile(P.y_ub, N)]),
             np.concatenate([P.A_lo, lo2]), np.concatenate([P.A_up, up2]), M)
    t = time.perf_counter(); h.run(); t = time.perf_counter() - t
    ok = _status(h)
    return dict(obj=h.getInfo().objective_function_value if ok else np.nan,
                status=h.modelStatusToString(h.getModelStatus()), time=t,
                converged=ok, rows=M.shape[0], cols=M.shape[1])


def solve_mean_value(P, D):
    """Mean-value problem: one second stage with the average sampled right-hand side."""
    M = sp.bmat([[P.A, None], [P.T, P.W]], format="csc")
    lo2, up2 = _row_bounds(P.row_sense, D.mean(axis=0))
    h = _highs(solver="simplex", simplex_strategy=1)
    _pass_lp(h, np.concatenate([P.c, P.g]), np.concatenate([P.x_lb, P.y_lb]),
             np.concatenate([P.x_ub, P.y_ub]), np.concatenate([P.A_lo, lo2]),
             np.concatenate([P.A_up, up2]), M)
    _robust_run(h)
    return np.array(h.getSolution().col_value[:P.c.size])


# -------------------------------------------------------------- subproblems
class Subproblems:
    """phi_s(x) = min g'y s.t. W y (sense) d_s - T x. One warm-started HiGHS model is shared
    by all scenarios (the C++ keeps one CPLEX model per scenario)."""

    def __init__(self, P, D):
        self.P, self.D = P, D
        self.h = _highs(solver="simplex", simplex_strategy=1, presolve="off")
        lo, up = _row_bounds(P.row_sense, P.d_base)
        _pass_lp(self.h, P.g, P.y_lb, P.y_ub, lo, up, P.W)
        self.rows = np.arange(P.W.shape[0], dtype=np.int32)
        self.Tt = P.T.T.tocsr()
        self.n_solves = 0
        self.time = 0.0
        self.recoveries = 0
        self.deadline = None

    def solve(self, ids, x):
        """Costs phi_s(x) and subgradients s_s = -T' pi_s for scenarios ids."""
        t = time.perf_counter()
        Tx = self.P.T @ x
        k, m2 = len(ids), self.P.W.shape[0]
        costs, duals = np.empty(k), np.empty((k, m2))
        sense = self.P.row_sense
        for j, s in enumerate(ids):
            lo, up = _row_bounds(sense, self.D[s] - Tx)
            self.h.changeRowsBounds(m2, self.rows, _inf(lo), _inf(up))
            try:
                self.recoveries += _robust_run(self.h, self.deadline)
            finally:
                self.time += time.perf_counter() - t; t = time.perf_counter()
            costs[j] = self.h.getInfo().objective_function_value
            duals[j] = self.h.getSolution().row_dual
        self.n_solves += k
        subgrads = -(duals @ self.P.T)        # (k, n1)
        self.time += time.perf_counter() - t
        return costs, subgrads


# ------------------------------------------------------------------- master
class Master:
    """min c'x + alpha, alpha = (1/N) sum_i alpha_i (multicut / batch cuts) or a single
    epigraph variable alpha (monocut), alpha_i >= theta_lb (scalar or one value per scenario)."""

    def __init__(self, P, N, mono, theta_lb):
        self.P, self.N, self.mono, self.n1 = P, N, mono, P.c.size
        self.theta_lb = theta_lb
        nt = 1 if mono else N
        w = np.array([1.0]) if mono else np.full(N, 1.0 / N)
        self.h = _highs(solver="simplex")
        A = sp.hstack([P.A, sp.csr_matrix((P.A.shape[0], nt))])
        _pass_lp(self.h, np.concatenate([P.c, w]),
                 np.concatenate([P.x_lb, np.broadcast_to(np.asarray(theta_lb, dtype=float), (nt,))]),
                 np.concatenate([P.x_ub, np.full(nt, np.inf)]), P.A_lo, P.A_up, A)
        self.n_cuts, self.time, self.recoveries, self.n_solves = 0, 0.0, 0, 0
        self._buf = []
        self.deadline = None
        # extension 2 (cut deletion); off unless enable_deletion() is called
        self.m0 = P.A.shape[0]                 # rows of X; cuts are the rows after them
        self.delete = False
        self.cut_lo = np.zeros(0)
        self.cut_age = np.zeros(0, dtype=np.int32)
        self.n_deleted, self.n_deletions, self.time_delete, self.max_rows = 0, 0, 0.0, 0
        self.lb_at_delete = -np.inf
        self.best_obj = -np.inf                # deletion can lower the master value: keep the best

    def enable_deletion(self, age, every, min_del, slack_tol):
        self.delete = True
        self.del_age, self.del_every, self.del_min, self.slack_tol = age, every, min_del, slack_tol

    def solve(self):
        self._flush()
        t = time.perf_counter()
        try:
            self.recoveries += _robust_run(self.h, self.deadline, primal_only=True)
        finally:
            self.time += time.perf_counter() - t
        self.n_solves += 1
        sol = self.h.getSolution()
        v = np.array(sol.col_value)
        obj = self.h.getInfo().objective_function_value
        self.best_obj = max(self.best_obj, obj)
        if self.delete and self.cut_lo.size:
            self._age_and_delete(sol, obj)
        x0, th = v[:self.n1], v[self.n1:]
        if self.mono:
            alpha, alpha_i = th[0], np.zeros(self.N)
        else:
            alpha, alpha_i = th.sum() / self.N, th
        return obj, x0, alpha, alpha_i

    def _age_and_delete(self, sol, obj):
        """A cut whose row has positive slack at the master optimum is basic and inactive: it ages
        by one; a tight cut is reset to age 0. Every del_every solves, cuts of age >= del_age are
        removed, but only if the master value has strictly increased since the previous removal
        (the usual safeguard that keeps the cutting-plane method finitely convergent). Removing
        rows whose slack is basic keeps the optimal basis valid, so the next solve stays warm.
        Removing valid cuts only relaxes the master, so its value stays a valid lower bound and the
        BbB stopping test (all N subproblems within the gap at the same master solution) is
        unchanged: the method stays exact."""
        t = time.perf_counter()
        rv = np.asarray(sol.row_value)[self.m0:]
        slack = rv - self.cut_lo
        inactive = slack > self.slack_tol * (1.0 + np.abs(self.cut_lo))
        self.cut_age = np.where(inactive, self.cut_age + 1, 0).astype(np.int32)
        self.max_rows = max(self.max_rows, self.cut_lo.size)
        if self.n_solves % self.del_every == 0 and obj > self.lb_at_delete + 1e-9 * (1.0 + abs(obj)):
            old = np.flatnonzero(self.cut_age >= self.del_age)
            if old.size >= self.del_min:
                rows = (self.m0 + old).astype(np.int32)
                self.h.deleteRows(rows.size, rows)
                keep = np.ones(self.cut_lo.size, dtype=bool)
                keep[old] = False
                self.cut_lo, self.cut_age = self.cut_lo[keep], self.cut_age[keep]
                self.n_deleted += old.size
                self.n_deletions += 1
                self.lb_at_delete = obj
        self.time_delete += time.perf_counter() - t

    # cut: sum_{i in ids} alpha_i >= rhs + s'(x - x_cut)   (C++ add_cut_subproblem /
    #      add_agregated_cut_subproblems);  monocut: alpha >= (rhs + s'(x - x_cut)) / N
    def add_cut(self, ids, s, x_cut, rhs):
        n1 = self.n1
        nz = np.flatnonzero(s)
        if self.mono:
            idx = np.concatenate([nz, [n1]])
            val = np.concatenate([-s[nz] / self.N, [1.0]])
            lo = (rhs - s @ x_cut) / self.N
        else:
            ids = np.atleast_1d(ids)
            idx = np.concatenate([nz, n1 + ids])
            val = np.concatenate([-s[nz], np.ones(len(ids))])
            lo = rhs - s @ x_cut
        self._buf.append((lo, idx, val))

    def _flush(self):
        if not self._buf:
            return
        k = len(self._buf)
        starts = np.cumsum([0] + [len(b[1]) for b in self._buf[:-1]]).astype(np.int32)
        idx = np.concatenate([b[1] for b in self._buf]).astype(np.int32)
        val = np.concatenate([b[2] for b in self._buf]).astype(float)
        lo = np.array([b[0] for b in self._buf])
        self.h.addRows(k, lo, np.full(k, INF), len(idx), starts, idx, val)
        self.n_cuts += k
        if self.delete:
            self.cut_lo = np.concatenate([self.cut_lo, lo])
            self.cut_age = np.concatenate([self.cut_age, np.zeros(k, dtype=np.int32)])
        self._buf = []


class LevelMaster:
    """QP master of the level bundle method (supplement Algorithm 2; C++ WorkerMaster with
    ALGORITHM == "LEVEL"):  min 1/2 ||x - center||^2  s.t.  x in X,  cuts on one epigraph
    variable alpha (monocut),  alpha >= theta_lb,  c'x + alpha <= level.

    Solved with Clarabel (interior point, certificates of infeasibility). HiGHS's active-set QP
    solver was tried first and is used only if Clarabel is not installed: on 20term it ended with
    "Solve error" (absolute feasibility check) and on Fleet20_3 it declared a bounded QP
    "Unbounded". A false "infeasible" would wrongly raise the lower bound, so the solver must be
    reliable here, so every infeasibility verdict, Clarabel's included, is confirmed by an exact LP
    test before the lower bound is raised. Every row is divided by its largest coefficient."""

    def __init__(self, P, N, theta_lb):
        self.P, self.N, self.n1 = P, N, P.c.size
        n1 = self.n1
        self.nv = n1 + 1                                    # x, alpha
        A = sp.csr_matrix(sp.hstack([P.A, sp.csr_matrix((P.A.shape[0], 1))]))
        lo, up = np.asarray(P.A_lo, float), np.asarray(P.A_up, float)
        r = np.maximum(abs(A).max(axis=1).toarray().ravel(), 1e-12)
        A = sp.diags(1.0 / r) @ A; lo, up = lo / r, up / r
        fin = lambda v: np.abs(v) < 1e20
        eq = fin(lo) & fin(up) & (np.abs(up - lo) <= 1e-12 * np.maximum(1, np.abs(up)))
        self.A_eq, self.b_eq = A[eq], up[eq]
        iu, il = fin(up) & ~eq, fin(lo) & ~eq
        I = sp.eye(self.nv, format="csr")
        xlo = np.append(np.asarray(P.x_lb, float), float(np.mean(theta_lb)))
        xup = np.append(np.asarray(P.x_ub, float), np.inf)
        bu, bl = fin(xup), fin(xlo)
        self.G0 = sp.vstack([A[iu], -A[il], I[bu], -I[bl]]).tocsr()
        self.h0 = np.concatenate([up[iu], -lo[il], xup[bu], -xlo[bl]])
        self.lev_row = sp.csr_matrix(np.append(P.c, 1.0) / max(np.abs(np.append(P.c, 1.0)).max(), 1e-12))
        self.lev_scale = max(np.abs(np.append(P.c, 1.0)).max(), 1e-12)
        self.cuts, self.cut_rhs = [], []
        self.Pq = sp.csc_matrix(sp.diags(np.append(np.ones(n1), 0.0)))
        self.q = np.zeros(self.nv)
        self.level = 0.0
        self.n_cuts, self.time, self.recoveries, self.n_solves = 0, 0.0, 0, 0
        self.deadline = None
        try:
            import clarabel
            self.clarabel = clarabel
        except ImportError:
            self.clarabel = None

    def add_cut(self, ids, s, x_cut, rhs):
        """alpha >= (rhs + s'(x - x_cut)) / N, stored as  s'x/N - alpha <= (s'x_cut - rhs)/N."""
        row = np.append(s / self.N, -1.0); b = (s @ x_cut - rhs) / self.N
        sc = max(np.abs(row).max(), 1e-12)
        self.cuts.append(sp.csr_matrix(row / sc)); self.cut_rhs.append(b / sc)
        self.n_cuts += 1

    def set_level_center(self, center):
        self.q = np.append(-np.asarray(center, float), 0.0)

    def set_level(self, lev):
        self.level = float(lev)

    def _system(self):
        G = sp.vstack([self.G0] + self.cuts + [self.lev_row]).tocsc()
        h = np.concatenate([self.h0, np.array(self.cut_rhs, float), [self.level / self.lev_scale]])
        return G, h

    def solve_level(self):
        """Returns x0, or None if the level makes the QP infeasible."""
        t = time.perf_counter()
        try:
            rem = None
            if self.deadline is not None:
                rem = self.deadline - time.perf_counter()
                if rem <= 0:
                    raise TimeUp
            G, h = self._system()
            if self.clarabel is not None:
                return self._solve_clarabel(G, h, rem)
            return self._solve_highs(G, h, rem)
        finally:
            self.time += time.perf_counter() - t
            self.n_solves += 1

    def _solve_clarabel(self, G, h, rem):
        cl = self.clarabel
        st = cl.DefaultSettings(); st.verbose = False
        if rem is not None:
            st.time_limit = rem
        neq = self.A_eq.shape[0]
        Aall = sp.vstack([self.A_eq, G]).tocsc() if neq else G
        ball = np.concatenate([self.b_eq, h]) if neq else h
        cones = ([cl.ZeroConeT(neq)] if neq else []) + [cl.NonnegativeConeT(G.shape[0])]
        sol = cl.DefaultSolver(self.Pq, self.q, Aall, ball, cones, st).solve()
        name = str(sol.status).split(".")[-1]
        if name in ("Solved", "AlmostSolved"):
            return np.array(sol.x)[:self.n1]
        if name == "PrimalInfeasible":
            # confirmed with the exact LP test: on 20term (N = 10,000) Clarabel once reported a
            # feasible level as infeasible, which pushed the lower bound above the optimum
            if self._lp_says_infeasible(G, h):
                return None
            self.recoveries += 1
            return self._solve_highs(G, h, rem)
        if name == "MaxTime":
            raise TimeUp
        self.recoveries += 1             # AlmostPrimalInfeasible or numerical trouble (storm, near
        if name == "AlmostPrimalInfeasible":                # the optimum): decide with the LP check
            return None if self._lp_says_infeasible(G, h) else self._solve_highs(G, h, rem)
        return self._solve_highs(G, h, rem)

    def _lp_says_infeasible(self, G, h):
        """Exact test: the level QP is infeasible iff min c'x + alpha over X and the cuts (an LP,
        solved by dual simplex) exceeds the level."""
        hh = _highs(solver="simplex")
        Gm, hm = G[:-1], h[:-1]                             # without the level row
        neq = self.A_eq.shape[0]
        M = sp.vstack([self.A_eq, Gm]) if neq else Gm
        lo = np.concatenate([self.b_eq, np.full(Gm.shape[0], -np.inf)]) if neq else np.full(Gm.shape[0], -np.inf)
        up = np.concatenate([self.b_eq, hm]) if neq else hm
        _pass_lp(hh, np.append(self.P.c, 1.0), np.full(self.nv, -np.inf), np.full(self.nv, np.inf), lo, up, M)
        _robust_run(hh)
        v = hh.getInfo().objective_function_value
        return v > self.level + 1e-9 * max(1.0, abs(self.level))

    def _solve_highs(self, G, h, rem):
        hh = _highs(solver="simplex", primal_feasibility_tolerance=1e-6)
        neq = self.A_eq.shape[0]
        M = sp.vstack([self.A_eq, G]) if neq else G
        lo = np.concatenate([self.b_eq, np.full(G.shape[0], -np.inf)]) if neq else np.full(G.shape[0], -np.inf)
        up = np.concatenate([self.b_eq, h]) if neq else h
        _pass_lp(hh, self.q, np.full(self.nv, -np.inf), np.full(self.nv, np.inf), lo, up, M)
        hh.passHessian(self.nv, self.n1, highspy.HessianFormat.kTriangular,
                       np.concatenate([np.arange(self.n1 + 1), [self.n1]]).astype(np.int32),
                       np.arange(self.n1, dtype=np.int32), np.ones(self.n1))
        if rem is not None:
            hh.setOptionValue("time_limit", rem)
        hh.run()
        st = hh.getModelStatus()
        if st == highspy.HighsModelStatus.kOptimal:
            return np.array(hh.getSolution().col_value)[:self.n1]
        if st == highspy.HighsModelStatus.kTimeLimit:
            raise TimeUp
        # HiGHS's QP verdict is not trusted for infeasibility (or after a failure): LP check
        if self._lp_says_infeasible(G, h):
            return None
        # the level is reachable but HiGHS's QP solver failed: use a feasible point of the
        # level set instead of its projection (min c'x + alpha with the level row; rare)
        hh2 = _highs(solver="simplex")
        neq = self.A_eq.shape[0]
        M = sp.vstack([self.A_eq, G]) if neq else G
        lo = np.concatenate([self.b_eq, np.full(G.shape[0], -np.inf)]) if neq else np.full(G.shape[0], -np.inf)
        up = np.concatenate([self.b_eq, h]) if neq else h
        _pass_lp(hh2, np.append(self.P.c, 1.0), np.full(self.nv, -np.inf), np.full(self.nv, np.inf), lo, up, M)
        self.recoveries += 1
        try:
            _robust_run(hh2)
        except RuntimeError:
            # the LP minimum lies within 1e-9 (relative) of the level: raising the lower bound to
            # the level is then valid to that accuracy, far inside the 1e-6 optimality gap
            return None
        return np.array(hh2.getSolution().col_value)[:self.n1]


# -------------------------------------------------------------- main driver
def run_benders(P, D, opt: Options, x_init=None, record_trace=True):
    """Run one algorithm on one instance. Returns a result dict (and a per-iteration trace)."""
    o = opt
    N, n1 = D.shape[0], P.c.size
    algo = o.ALGORITHM
    bbb = algo == "BENDERS_BY_BATCH"
    mono = (not bbb) and o.CUT_AGGREGATION and o.CUT_AGGREGATION_LEVEL == 2
    c = P.c

    t_mv = 0.0
    if o.INIT_MEAN_VALUE_SOLUTION and x_init is None:
        t = time.perf_counter(); x_init = solve_mean_value(P, D); t_mv = time.perf_counter() - t

    theta_lb, theta_lb_mode = o.THETA_LB, "fixed"
    if o.AUTO_THETA_LB and o.THETA_LB <= -1e9:
        L = dual_theta_bounds(P, D, x_init if x_init is not None else solve_mean_value(P, D))
        if L is not None:
            theta_lb, theta_lb_mode = np.maximum(L, o.THETA_LB), "dual"
    if mono:
        theta_lb = float(np.mean(theta_lb))
    alpha_lb = float(np.mean(theta_lb))       # value of alpha when every alpha_i is at its bound
    level = algo == "LEVEL"
    master = LevelMaster(P, N, theta_lb) if level else Master(P, N, mono, theta_lb)
    if o.CUT_DELETE and not level:
        master.enable_deletion(o.CUT_DELETE_AGE, o.CUT_DELETE_EVERY, o.CUT_DELETE_MIN, o.CUT_SLACK_TOL)
    if o.CERTIFY:
        from certify import CertifiedSubproblems
        subs = CertifiedSubproblems(P, D, max_bases=o.CERTIFY_MAX_BASES, max_tries=o.CERTIFY_MAX_TRIES,
                                    adaptive=o.CERTIFY_ADAPTIVE, window=o.CERTIFY_WINDOW)
    else:
        subs = Subproblems(P, D)
    T0 = time.perf_counter()
    elapsed = lambda: time.perf_counter() - T0
    if o.TIME_LIMIT > 0:
        master.deadline = subs.deadline = T0 + o.TIME_LIMIT

    # ---- init (BendersFunctions.cpp: init)
    S = dict(lb=-1e20, ub=1e20, best_ub=1e20, it=0, alpha=0.0, n_no_cut=0, has_cut=True,
             batch_size=o.BATCH_SIZE, step=o.STEP_SIZE, stab=o.STEP_SIZE, misprices=0,
             eps_x=0.0, remaining=0.0, stay=False, n_solved=0, stop=False, skipped=0)
    alpha_i = np.zeros(N)
    x0 = np.zeros(n1)                       # C++: empty map read as zeros before the first master solve
    x_cut = x_stab = x_mem = np.zeros(n1)
    bestx = None
    indices = np.arange(N)
    if o.SHUFFLE_SEED >= 0:
        indices = np.random.default_rng(o.SHUFFLE_SEED).permutation(N)
    batch_of = np.empty(N, dtype=np.int64)            # fixed batches (classic CutAggr)
    batch_of[indices] = np.arange(N) // o.BATCH_SIZE
    n_batches = int(batch_of.max()) + 1
    pass_costs = np.full(N, np.nan)                   # costs at the current separation point (BbB)
    trace = []

    def gap_value():
        return abs(S["lb"]) * o.GAP if o.GAP_TYPE == "RELATIVE" else o.GAP

    def compute_gap():
        g = gap_value()
        if S["n_no_cut"] == 0:
            S["remaining"] = g - S["eps_x"]
        return g

    def has_cut_master(i, cost, s):
        if S["alpha"] == alpha_lb:          # C++: data.alpha == THETA_LB
            return True
        return cost - alpha_i[i] + s @ (x0 - x_cut) >= o.CUT_MASTER_TOL

    def update_nocut(n_nocut, n_tot):
        if n_nocut == n_tot:
            S["n_no_cut"] += n_nocut
            if S["n_no_cut"] < N:
                S["stay"] = True
        else:
            S["n_no_cut"] = 0

    def build_cut():
        if bbb:
            n = min(S["batch_size"], N - S["n_no_cut"])
            ids = indices[S["n_no_cut"]:S["n_no_cut"] + n]
        else:
            ids = np.arange(N)
        costs, sg = subs.solve(ids, x_cut)
        if bbb:
            pass_costs[ids] = costs
            S["stay"] = False
            if o.CUT_AGGREGATION:                      # add_aggregated_cuts_bendersbybatch
                compute_gap()
                S["ub"] += costs.sum() / N
                for j, i in enumerate(ids):
                    if has_cut_master(i, costs[j], sg[j]):
                        S["has_cut"] = True
                    else:
                        S["misprices"] += 1
                S["n_solved"] += len(ids)
                diff = max(costs.sum() - alpha_i[ids].sum(), 0.0)
                opt = len(ids) if diff < S["remaining"] else 0
                S["remaining"] -= diff
                master.add_cut(ids, sg.sum(axis=0), x_cut, costs.sum())
                update_nocut(opt, len(ids))
            else:                                      # add_cuts_bendersbybatch
                g = compute_gap()
                opt = 0
                for j, i in enumerate(ids):
                    # skipped cuts leave a total gap of at most 0.1 * gap over all N subproblems,
                    # so a pass over unchanged x0 still meets the stopping test (no cycling)
                    if not o.CUT_SKIP or (costs[j] + sg[j] @ (x0 - x_cut) - alpha_i[i]
                                          > min(o.CUT_SKIP_TOL * (1.0 + abs(costs[j])), 0.1 * g / N)):
                        master.add_cut(i, sg[j], x_cut, costs[j])
                    else:
                        S["skipped"] += 1
                    if has_cut_master(i, costs[j], sg[j]):
                        S["has_cut"] = True
                    else:
                        S["misprices"] += 1
                    eps_s = min(g - S["eps_x"], S["remaining"])
                    if costs[j] - alpha_i[i] < eps_s:
                        opt += 1
                    S["n_solved"] += 1
                    S["remaining"] -= max(costs[j] - alpha_i[i], 0.0)
                update_nocut(opt, len(ids))
        else:
            S["ub"] += costs.sum() / N
            if not o.CUT_AGGREGATION:                  # multicut
                for i in range(N):
                    master.add_cut(i, sg[i], x_cut, costs[i])
            elif o.CUT_AGGREGATION_LEVEL == 1:         # one cut per fixed batch
                for b in range(n_batches):
                    m = batch_of == b
                    master.add_cut(np.flatnonzero(m), sg[m].sum(axis=0), x_cut, costs[m].sum())
            else:                                      # monocut
                master.add_cut(None, sg.sum(axis=0), x_cut, costs.sum())
        return len(ids)

    def clip(x):
        x = x.copy()
        x[x < 0] = 0.0
        x[(x > 0) & (x < 1e-10)] = 0.0
        return x

    def compute_x_cut():
        nonlocal x_cut, x_stab, x_mem
        if algo in ("BASE", "LEVEL"):
            x_stab = x_cut = x0.copy()
        elif algo == "IN-OUT":
            if S["it"] <= 1 and not o.INIT_MEAN_VALUE_SOLUTION:
                x_stab = x_cut = x0.copy()
            else:
                x_cut = S["stab"] * x0 + (1 - S["stab"]) * x_stab
        else:
            if S["it"] == 0:
                x_stab = x_cut = x_mem = x0.copy()
            else:
                x_stab = x_cut
                if o.MEMORY_TYPE == "SOLUTION":
                    x_mem = (1.0 - o.BETA) * x0 + o.BETA * x_mem
                    x_cut = S["step"] * x_mem + (1.0 - S["step"]) * x_stab
                else:
                    x_cut = S["step"] * x0 + (1.0 - S["step"]) * x_stab
        x_cut = clip(x_cut)
        S["ub"] = 0.0

    def time_up():
        return o.TIME_LIMIT > 0 and elapsed() > o.TIME_LIMIT

    def stopping():
        if (o.MAX_ITERATIONS != -1 and S["it"] > o.MAX_ITERATIONS) or time_up():
            return True
        if bbb:
            return S["n_no_cut"] == N
        if o.GAP_TYPE == "ABSOLUTE":
            return S["lb"] + o.GAP >= S["best_ub"]
        return (S["best_ub"] - S["lb"]) <= o.GAP * abs(S["best_ub"])

    # ---- Benders::run
    hit_limit = False
    fsc = np.nan
    try:
        if o.INIT_MEAN_VALUE_SOLUTION:
            x_cut = x_stab = clip(x_init)
            S["ub"] = 0.0
            build_cut()
            S["ub"] += c @ x_cut                         # compute_ub
            bestx, S["best_ub"] = x_cut.copy(), S["ub"]

        if level:                                        # Benders::solve_level
            # C++: lb starts at THETA_LB (a valid bound on the whole objective for the instances
            # where it is 0). With a dual epigraph bound (product), the valid start is
            # min_{x in X} c'x + mean(theta_lb).
            if theta_lb_mode == "dual":
                hx = _highs(solver="simplex"); _pass_lp(hx, c, P.x_lb, P.x_ub, P.A_lo, P.A_up, P.A); hx.run()
                S["lb"] = hx.getInfo().objective_function_value + alpha_lb
            else:
                S["lb"] = o.THETA_LB
            lam, kappa = o.STEP_SIZE, 0.1                # C++: accept_param = 0.9
            if o.INIT_MEAN_VALUE_SOLUTION:
                master.set_level_center(bestx)
            while not S["stop"]:
                S["level"] = lam * S["lb"] + (1 - lam) * S["best_ub"]
                master.set_level(S["level"])
                xq = master.solve_level()
                nsol = 0
                if xq is None:                           # level too low
                    S["lb"] = S["level"]
                else:
                    x0 = xq
                    compute_x_cut()
                    nsol = build_cut()
                    S["ub"] += c @ x_cut
                    if S["ub"] < (1 - kappa) * S["best_ub"] + kappa * S["level"]:
                        S["best_ub"], bestx = S["ub"], x_cut.copy()
                        master.set_level_center(bestx)
                S["it"] += 1
                if record_trace:
                    trace.append((S["it"], S["it"], elapsed(), S["lb"], S["best_ub"], nsol))
                S["stop"] = stopping()
            obj, x_sol = S["best_ub"], bestx
            converged = (S["best_ub"] - S["lb"]) <= o.GAP * abs(S["best_ub"])
        elif not bbb:                                    # classic_iteration loop
            while not S["stop"]:
                S["it"] += 1
                S["ub"] = 0.0
                S["lb"], x0, S["alpha"], alpha_i = master.solve()
                compute_x_cut()
                nsol = build_cut()
                S["ub"] += c @ x_cut
                # update_in_out_stabilisation (the C++ calls it for BASE too; it has no effect there)
                if S["ub"] < S["best_ub"]:
                    x_stab = x_cut.copy()
                    if o.ALPHA_STRAT == "DYNAMIC":
                        S["stab"] = min(1.0, 1.2 * S["stab"])
                elif o.ALPHA_STRAT == "DYNAMIC":
                    S["stab"] = max(0.1, 0.8 * S["stab"])
                if S["best_ub"] > S["ub"]:
                    S["best_ub"], bestx = S["ub"], x0.copy()
                if record_trace:
                    trace.append((S["it"], S["it"], elapsed(), S["lb"], S["best_ub"], nsol))
                S["stop"] = stopping()
            obj, x_sol = S["best_ub"], bestx
            converged = (S["best_ub"] - S["lb"]) <= o.GAP * abs(S["best_ub"])
        else:                                            # master_loop / separation_loop / optimality_loop
            S["n_solved"] = 1
            master_iter = 0
            while not S["stop"]:
                S["lb"], x0, S["alpha"], alpha_i = master.solve()
                master_iter += 1
                S["has_cut"] = False
                S["misprices"] = 0
                x_stab = x_cut
                while not S["has_cut"]:
                    S["n_solved"] = 0
                    # set_subproblems_order (ORDERED): C++ rotates by n_no_cut + BATCH_SIZE
                    indices = np.roll(indices, -((S["n_no_cut"] + o.BATCH_SIZE) % N))
                    compute_x_cut()
                    S["eps_x"] = c @ (x_cut - x0)
                    fsc = c @ x_cut
                    S["n_no_cut"] = 0
                    pass_costs[:] = np.nan
                    while True:                          # optimality_loop
                        S["ub"] = 0.0
                        if S["it"] > 0:
                            S["batch_size"] = min(N - S["n_no_cut"], o.BATCH_SIZE)
                        build_cut()
                        if not S["stay"]:
                            break
                    S["stop"] = stopping()
                    if S["has_cut"]:
                        S["step"] = o.STEP_SIZE
                    else:
                        S["misprices"] += 1
                        S["step"] = min(1.0, S["step"] * (1.0 + 1.0 / S["misprices"]))
                    S["it"] += 1
                    if record_trace:
                        trace.append((S["it"], master_iter, elapsed(), S["lb"], np.nan, S["n_solved"]))
                    if S["stop"]:
                        break                            # guard: C++ would keep looping if no cut cut
            x_sol = x_cut
            converged = S["n_no_cut"] == N
            obj = fsc + np.nanmean(pass_costs) if converged else np.nan
    except TimeUp:                                   # time limit reached inside an LP solve
        hit_limit = True
        converged = False
        x_sol = bestx if not bbb else x_cut
        obj = S["best_ub"] if (not bbb and S["best_ub"] < 1e19) else np.nan

    T = elapsed()
    res = dict(obj=obj, lb=S["lb"], converged=bool(converged), time=T,
               time_master=master.time, time_sub=subs.time, time_mean_value=t_mv,
               iterations=S["it"], master_solves=master.n_solves,
               subproblems=subs.n_solves, cuts=master.n_cuts,
               lp_calls=getattr(subs, "n_lp", subs.n_solves), certified=getattr(subs, "n_certified", 0),
               time_certify=getattr(subs, "time_certify", 0.0), cert_switch_off=getattr(subs, "n_switch_off", 0),
               cert_frac_on=getattr(subs, "n_handled_on", 0) / max(1, subs.n_solves), bases_cached=getattr(subs, "n_bases_added", 0),
               lb_best=max(S["lb"], getattr(master, "best_obj", -np.inf)), cuts_skipped=S["skipped"], cuts_deleted=getattr(master, "n_deleted", 0), deletions=getattr(master, "n_deletions", 0),
               time_delete=getattr(master, "time_delete", 0.0),
               max_master_rows=max(getattr(master, "max_rows", 0), getattr(master, "cut_lo", np.zeros(0)).size),
               lp_recoveries=master.recoveries + subs.recoveries,
               timed_out=bool((hit_limit or time_up()) and not converged),
               theta_lb_mode=theta_lb_mode)
    if record_trace:   # columns: separation pass, master iteration, seconds, LB, best UB, subproblems solved
        res["trace"] = np.array(trace, dtype=float).reshape(-1, 6)
    return res, x_sol
