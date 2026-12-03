"""Extension 1: basis-certified subproblems for Benders by batch.

With randomness only in the right-hand side (fixed W and g, as in all seven test problems), an
optimal basis of one scenario's subproblem stays dual feasible for every scenario. It is optimal
for scenario s exactly when it is primal feasible there, which one solve with the factorized basis
matrix decides. Then the subproblem value and its optimal duals (hence the Benders cut) follow
without calling the LP solver.

    phi_s(x) = min g'y  s.t.  W y (>=, =, <=) r_s := d_s - T_s x,  y >= 0.

A basis is given by HiGHS's status of every column (basic or at its lower bound 0) and every row
(basic, or nonbasic with its activity at the row bound, which is r_s for every row sense here).
With y_N = 0 and the nonbasic rows' activities fixed at r_s,

    M y_B = r_s[NB],   M = W[NB rows, B cols]   (square and nonsingular for a basis),

and the basis is optimal for s iff y_B >= 0 and every basic row satisfies its bound. Its value is
g_B' y_B, and its row duals are those the solver returned when the basis was found (they depend
only on the basis, not on r_s). So a certified scenario gets exactly the cost and cut the solver
would have produced (up to a choice among optimal duals when the dual is degenerate).
"""
import time
from collections import OrderedDict
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import highspy

from bbb import Subproblems, _row_bounds, _inf, _robust_run

BASIC = int(highspy.HighsBasisStatus.kBasic)


def _submatrix_csc(Wc, rowmap, cols, nrows):
    """Wc[rows, cols] for a CSC matrix, with rowmap[r] = new row index or -1 (dropped), built
    directly from the CSC arrays (SciPy's fancy indexing costs more than the factorization)."""
    starts, ends = Wc.indptr[cols], Wc.indptr[cols + 1]
    lens = ends - starts
    idx = np.repeat(starts - np.concatenate(([0], np.cumsum(lens)[:-1])), lens) + np.arange(lens.sum())
    r = rowmap[Wc.indices[idx]]
    keep = r >= 0
    colid = np.repeat(np.arange(len(cols)), lens)[keep]
    indptr = np.concatenate(([0], np.cumsum(np.bincount(colid, minlength=len(cols)))))
    return sp.csc_matrix((Wc.data[idx][keep], r[keep], indptr), shape=(nrows, len(cols)))


class CachedBasis:
    """An optimal basis: its basic columns and rows and the row duals the solver returned. The
    factorization of M = W[nonbasic rows, basic columns] is built on first use."""
    __slots__ = ("bcols", "nbrows", "brows", "lu", "duals", "gB", "W_brows", "hits", "ready")

    def __init__(self, g, bcols, brows, duals):
        self.bcols, self.brows = bcols, brows
        self.duals = np.asarray(duals, dtype=float)
        self.gB = g[bcols]
        self.hits, self.ready, self.lu, self.W_brows, self.nbrows = 0, False, None, None, None

    def prepare(self, Wc, m2):
        rowmap = np.full(m2, -1)
        nb = np.ones(m2, bool); nb[self.brows] = False
        self.nbrows = np.flatnonzero(nb)
        rowmap[self.nbrows] = np.arange(self.nbrows.size)
        M = _submatrix_csc(Wc, rowmap, self.bcols, self.nbrows.size)
        self.lu = spla.splu(M, diag_pivot_thresh=0.1) if M.shape[0] else None
        rowmap2 = np.full(m2, -1); rowmap2[self.brows] = np.arange(self.brows.size)
        self.W_brows = _submatrix_csc(Wc, rowmap2, self.bcols, self.brows.size).tocsr()
        self.ready = True


class CertifiedSubproblems(Subproblems):
    """Drop-in replacement for Subproblems. Each scenario of a batch is first tested against its
    own last optimal basis (as x settles, most scenarios keep theirs), then against the most
    recently successful cached bases; only scenarios that no basis certifies are solved by HiGHS,
    and their new optimal bases are cached (least recently used evicted beyond max_bases)."""

    def __init__(self, P, D, max_bases=4096, max_tries=4, rel_tol=1e-9, validate=False,
                 adaptive=False, window=1000):
        super().__init__(P, D)
        self.Wc = P.W.tocsc()
        self.m2 = P.W.shape[0]
        self.g = np.asarray(P.g, dtype=float)
        sense = np.asarray(P.row_sense)
        self.is_G, self.is_L, self.is_E = sense == "G", sense == "L", sense == "E"
        self.bases = OrderedDict()              # id -> CachedBasis, least recently used first
        self.keys = {}                          # set of basic variables -> id
        self.own = np.full(len(D), -1)          # each scenario's last optimal basis id
        self.next_id = 0
        self.cur_id = -1                        # id of the basis HiGHS currently holds
        self.max_bases, self.max_tries, self.rel_tol = max_bases, max_tries, rel_tol
        self.validate = validate
        self.n_certified, self.n_cert_own, self.n_lp, self.time_certify, self.n_bases_added = 0, 0, 0, 0.0, 0
        self.max_val_err, self.max_dual_err = 0.0, 0.0
        self.clock = 0
        # adaptive switch: over each window of `window` subproblems handled while certification
        # is on, compare its measured cost (time_certify) with the LP time it saved (hits x mean
        # LP time in the window). If it cost more than it saved, switch it off for off_len
        # subproblems (doubling after each failed probe), then probe again for one window.
        self.adaptive, self.window = adaptive and not validate, window
        self.on, self.off_until, self.off_len = True, 0, 4 * window
        self.n_switch_off, self.n_handled_on = 0, 0
        self._w = [0, 0, 0.0, 0.0, 0]          # subproblems, hits, certify time, LP time, LP count
        self.warmup = True                     # the first window (empty cache) only fills the cache

    # ------------------------------------------------------------------ certification
    def _try_basis(self, b, R):
        """R: (m2, k) right-hand sides. Returns (ok mask, values) for the k scenarios."""
        if not b.ready:
            try:
                b.prepare(self.Wc, self.m2)
            except RuntimeError:                   # singular (should not happen for a basis)
                b.ready, b.lu = True, None
                b.nbrows = np.arange(0)
                return np.zeros(R.shape[1], bool), np.zeros(R.shape[1])
        if b.lu is None and b.nbrows.size:
            return np.zeros(R.shape[1], bool), np.zeros(R.shape[1])
        k = R.shape[1]
        tol = self.rel_tol * (1.0 + np.abs(R).max(axis=0))
        if b.lu is not None:
            yB = b.lu.solve(np.ascontiguousarray(R[b.nbrows]))
            if yB.ndim == 1:
                yB = yB[:, None]
        else:
            yB = np.zeros((0, k))
        ok = (yB >= -tol).all(axis=0)
        if b.brows.size:
            act = b.W_brows @ yB
            rb = R[b.brows]
            G, L, E = self.is_G[b.brows], self.is_L[b.brows], self.is_E[b.brows]
            ok &= ((act[G] >= rb[G] - tol).all(axis=0) & (act[L] <= rb[L] + tol).all(axis=0)
                   & (np.abs(act[E] - rb[E]) <= tol).all(axis=0))
        return ok, b.gB @ yB

    def _mark(self, i, n):
        self.bases.move_to_end(i); self.bases[i].hits += n

    def _certify(self, ids, R):
        """Returns (certified mask, values, basis id per scenario)."""
        k = R.shape[1]
        done = np.zeros(k, bool); vals = np.empty(k); which = np.full(k, -1)
        # 1. each scenario's own last basis (scenarios sharing a basis in one solve)
        own = self.own[ids]
        for i in np.unique(own[own >= 0]):
            if i not in self.bases:
                continue
            cols = np.flatnonzero(own == i)
            ok, v = self._try_basis(self.bases[i], R[:, cols])
            if ok.any():
                idx = cols[ok]; done[idx], vals[idx], which[idx] = True, v[ok], i
                self._mark(i, int(ok.sum()))
        self.n_cert_own += int(done.sum())
        # 2. the most recently successful bases
        recent = []
        for i in reversed(self.bases):
            recent.append(i)
            if len(recent) >= self.max_tries:
                break
        for i in recent:
            todo = np.flatnonzero(~done)
            if todo.size == 0:
                break
            ok, v = self._try_basis(self.bases[i], R[:, todo])
            if ok.any():
                idx = todo[ok]; done[idx], vals[idx], which[idx] = True, v[ok], i
                self._mark(i, int(ok.sum()))
        return done, vals, which

    def _current_basis_id(self):
        """Id of the basis HiGHS holds now (factorized and cached if new). getBasicVariables
        lists the basic variable of each row: >= 0 a column, -(1 + i) the slack of row i."""
        bv = np.asarray(self.h.getBasicVariables()[1], dtype=np.int64)
        key = np.sort(bv).tobytes()
        i = self.keys.get(key)
        if i is not None and i in self.bases:
            self.bases.move_to_end(i)
            return i
        bcols = np.sort(bv[bv >= 0]); brows = np.sort(-bv[bv < 0] - 1)
        cb = CachedBasis(self.g, bcols, brows, self.h.getSolution().row_dual)
        if len(self.bases) >= self.max_bases:      # evict the least recently used
            self.bases.popitem(last=False)
        i = self.next_id; self.next_id += 1
        self.bases[i] = cb; self.keys[key] = i; self.n_bases_added += 1
        return i

    # ------------------------------------------------------------------ main entry
    def solve(self, ids, x):
        t0 = time.perf_counter()
        ids = np.asarray(ids)
        Tx = self.P.T @ x
        R = (self.D[ids] - Tx).T                                  # (m2, k)
        k, m2 = len(ids), self.P.W.shape[0]
        costs, duals = np.empty(k), np.empty((k, m2))
        if not self.on and self.n_solves >= self.off_until:   # probe again
            self.on = True
        cert_t0, lp_t0, lp_n0 = self.time_certify, self.time, self.n_lp
        tc = time.perf_counter()
        if self.bases and self.on:
            done, vals, which = self._certify(ids, R)
        else:
            done, vals, which = np.zeros(k, bool), np.empty(k), np.full(k, -1)
        self.time_certify += time.perf_counter() - tc
        for j in np.flatnonzero(done):
            costs[j] = vals[j]; duals[j] = self.bases[which[j]].duals
            self.own[ids[j]] = which[j]
        self.n_certified += int(done.sum())
        sense = self.P.row_sense
        todo = np.flatnonzero(~done) if not self.validate else np.arange(k)
        t = time.perf_counter()
        for j in todo:
            lo, up = _row_bounds(sense, R[:, j])
            self.h.changeRowsBounds(m2, self.rows, _inf(lo), _inf(up))
            try:
                rec = _robust_run(self.h, self.deadline)
                self.recoveries += rec
            finally:
                self.time += time.perf_counter() - t; t = time.perf_counter()
            info = self.h.getInfo()
            if self.validate and done[j]:
                v = info.objective_function_value
                e = abs(v - costs[j]) / max(1.0, abs(v))
                if e > self.max_val_err:
                    self.max_val_err = e
                    sol = self.h.getSolution(); y = np.asarray(sol.col_value); act = self.P.W @ y
                    lo_, up_ = _row_bounds(sense, R[:, j])
                    viol = max(np.max(np.maximum(lo_ - act, 0), initial=0), np.max(np.maximum(act - up_, 0), initial=0),
                               np.max(np.maximum(-y, 0), initial=0))
                    self.worst = dict(lp=v, cert=costs[j], lp_primal_viol=viol, lp_dual_obj=float(np.asarray(sol.row_dual) @ R[:, j]),
                                      cert_dual_obj=float(self.bases[which[j]].duals @ R[:, j]))
                continue
            costs[j] = info.objective_function_value
            duals[j] = self.h.getSolution().row_dual
            self.n_lp += 1
            # the basis changed (pivots or a recovery): read and cache it; else it is the one held
            if not self.on:
                continue
            if info.simplex_iteration_count > 0 or rec or self.cur_id not in self.bases:
                tc = time.perf_counter()
                self.cur_id = self._current_basis_id()
                self.time_certify += time.perf_counter() - tc
            self.own[ids[j]] = self.cur_id
        self.n_solves += k
        subgrads = -(duals @ self.P.T)
        self.time += time.perf_counter() - t
        if self.on:
            self.n_handled_on += k
            if self.adaptive:
                w = self._w
                w[0] += k; w[1] += int(done.sum()); w[2] += self.time_certify - cert_t0
                w[3] += self.time - lp_t0; w[4] += self.n_lp - lp_n0
                if w[0] >= self.window and self.warmup:
                    self.warmup = False; self._w = [0, 0, 0.0, 0.0, 0]
                elif w[0] >= self.window:
                    lp_avg = w[3] / w[4] if w[4] else np.inf
                    if w[2] > w[1] * lp_avg:        # certification cost more than it saved
                        self.on, self.off_until = False, self.n_solves + self.off_len
                        self.off_len *= 2; self.n_switch_off += 1
                        self.cur_id = -1             # the held basis is no longer tracked
                    else:
                        self.off_len = 4 * self.window
                    self._w = [0, 0, 0.0, 0.0, 0]
        return costs, subgrads
