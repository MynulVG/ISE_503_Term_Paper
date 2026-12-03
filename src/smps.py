"""SMPS reader, exact scenario sampler, and two-stage data structures.

Reproduces the conventions of the authors' C++ code (Blanchot et al., 2023,
https://gitlab.inria.fr/edge/benders-by-batch):
  * .sto INDEP DISCRETE blocks are kept in file order, one random entry per
    consecutive (key1, row) group;
  * scenario k draws one U(0,1) per random entry, in order, from std::mt19937
    seeded with SEED, using libstdc++'s uniform_real_distribution<double>;
  * the outcome is the first index whose cumulative probability reaches U.
"""
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------- core (.cor)
@dataclass
class Core:
    obj_row: str
    row_names: list            # constraint rows in file order (objective excluded)
    row_type: dict             # name -> 'L' | 'G' | 'E'
    col_names: list            # columns in file order
    coefs: dict                # (col, row) -> value   (row may be obj_row)
    rhs: dict                  # row -> value
    lb: dict = field(default_factory=dict)
    ub: dict = field(default_factory=dict)


def read_cor(path):
    rows, rtype, cols, coefs, rhs, lb, ub = [], {}, [], {}, {}, {}, {}
    obj_row, section, seen_cols = None, None, set()
    with open(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip() or line.startswith("*"):
                continue
            if not line[0].isspace():
                section = line.split()[0]
                if section not in {"NAME", "ROWS", "COLUMNS", "RHS", "BOUNDS",
                                   "RANGES", "ENDATA"}:
                    raise ValueError(f"unsupported section {section!r} in {path}")
                if section == "RANGES":
                    raise ValueError("RANGES section not supported")
                continue
            tok = line.split()
            if section == "ROWS":
                t, name = tok[0].upper(), tok[1]
                if t == "N":
                    if obj_row is None:
                        obj_row = name
                    continue
                rows.append(name)
                rtype[name] = t
            elif section == "COLUMNS":
                if "MARKER" in tok:
                    raise ValueError("integer markers found: model is not an LP")
                col = tok[0]
                if col not in seen_cols:
                    seen_cols.add(col)
                    cols.append(col)
                for r, v in zip(tok[1::2], tok[2::2]):
                    coefs[(col, r)] = coefs.get((col, r), 0.0) + float(v)
            elif section == "RHS":
                for r, v in zip(tok[1::2], tok[2::2]):
                    rhs[r] = float(v)
            elif section == "BOUNDS":
                btype, col = tok[0].upper(), tok[2]
                val = float(tok[3]) if len(tok) > 3 else None
                if btype == "LO":
                    lb[col] = val
                elif btype == "UP":
                    ub[col] = val
                elif btype == "FX":
                    lb[col] = ub[col] = val
                elif btype == "FR":
                    lb[col], ub[col] = -np.inf, np.inf
                elif btype == "MI":
                    lb[col] = -np.inf
                elif btype == "PL":
                    ub[col] = np.inf
                else:
                    raise ValueError(f"bound type {btype} not supported (non-LP?)")
    if obj_row in rhs and rhs[obj_row] != 0:
        raise ValueError("objective constant not supported")
    return Core(obj_row, rows, rtype, cols, coefs, rhs, lb, ub)


# ---------------------------------------------------------------- time (.tim)
def read_tim(path):
    """Implicit-format time file: list of (first_col, first_row) per period."""
    periods, section = [], None
    with open(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip() or line.startswith("*"):
                continue
            if not line[0].isspace():
                section = line.split()[0]
                continue
            if section == "PERIODS":
                tok = line.split()
                periods.append((tok[0], tok[1]))
    if len(periods) != 2:
        raise ValueError(f"expected 2 periods, found {len(periods)}")
    return periods


# ------------------------------------------------------------- stoch (.sto)
@dataclass
class RandomEntry:
    key1: str          # 'RHS' (or the RHS set name) for a right-hand side
    row: str
    values: np.ndarray
    probs: np.ndarray


def read_sto(path):
    entries, part, cur = [], None, None
    with open(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if line[0] != " ":
                if line[0] != "*":
                    part = line.split()[0]
                continue
            if part != "INDEP":
                raise ValueError(f"unsupported .sto section {part}")
            tok = line.split()
            key1, key2, val = tok[0], tok[1], float(tok[2])
            prob = float(tok[-1])          # same rule as the C++: last token
            if cur is None or (cur[0], cur[1]) != (key1, key2):
                cur = [key1, key2, [], []]
                entries.append(cur)
            cur[2].append(val)
            cur[3].append(prob)
    return [RandomEntry(k1, k2, np.array(v), np.array(p)) for k1, k2, v, p in entries]


# ------------------------------------------------------------ exact sampler
def cxx_uniforms(seed, n):
    """First n values of libstdc++ uniform_real_distribution<double>(0,1) on std::mt19937(seed)."""
    bg = np.random.MT19937()
    bg._legacy_seeding(int(seed))
    raw = bg.random_raw(2 * n).astype(np.float64)       # 32-bit outputs, exact in float64
    u = (raw[0::2] + raw[1::2] * 4294967296.0) / 18446744073709551616.0
    return np.minimum(u, np.nextafter(1.0, 0.0))


def sample_scenarios(entries, n_scen, seed):
    """(n_scen, n_entries) outcome indices, drawn exactly as the authors' C++ does.

    Scenario k uses draws k*n_entries ... (k+1)*n_entries - 1, one per random entry
    in .sto order; the outcome is the first index whose running probability sum
    (accumulated left to right, as in the C++ loop) reaches the draw.
    """
    m = len(entries)
    U = cxx_uniforms(seed, n_scen * m).reshape(n_scen, m)
    idx = np.empty((n_scen, m), dtype=np.int64)
    for i, e in enumerate(entries):
        cum = np.cumsum(e.probs)                        # sequential sums, same order as C++
        idx[:, i] = np.minimum(np.searchsorted(cum, U[:, i], side="left"), len(cum) - 1)
    return idx


# ------------------------------------------------------- two-stage problem
@dataclass
class TwoStage:
    name: str
    c: np.ndarray; A: sp.csr_matrix; A_lo: np.ndarray; A_up: np.ndarray
    x_lb: np.ndarray; x_ub: np.ndarray
    g: np.ndarray; W: sp.csr_matrix; T: sp.csr_matrix
    y_lb: np.ndarray; y_ub: np.ndarray
    row_sense: np.ndarray        # stage-2 row types 'L','G','E'
    d_base: np.ndarray           # deterministic stage-2 right-hand side
    rand_rows: np.ndarray        # stage-2 row index of each random entry
    entries: list
    x_names: list; y_names: list; r2_names: list

    def rhs_matrix(self, scen_idx):
        """(N, m2) matrix of stage-2 right-hand sides for sampled outcome indices."""
        D = np.tile(self.d_base, (scen_idx.shape[0], 1))
        for i, e in enumerate(self.entries):
            D[:, self.rand_rows[i]] = e.values[scen_idx[:, i]]
        return D


def _row_bounds(sense, rhs):
    lo = np.where(sense == "L", -np.inf, rhs)
    up = np.where(sense == "G", np.inf, rhs)
    return lo, up


def load_problem(folder, name):
    core = read_cor(f"{folder}/{name}.cor")
    (c1, r1), (c2, r2) = read_tim(f"{folder}/{name}.tim")
    if core.col_names[0] != c1 or core.row_names[0] != r1:
        raise ValueError("time file does not start at the first column/row")
    kc, kr = core.col_names.index(c2), core.row_names.index(r2)
    xn, yn = core.col_names[:kc], core.col_names[kc:]
    r1n, r2n = core.row_names[:kr], core.row_names[kr:]
    xi = {n: i for i, n in enumerate(xn)}
    yi = {n: i for i, n in enumerate(yn)}
    r1i = {n: i for i, n in enumerate(r1n)}
    r2i = {n: i for i, n in enumerate(r2n)}

    c, g = np.zeros(len(xn)), np.zeros(len(yn))
    A, T, W = ([], [], []), ([], [], []), ([], [], [])
    for (col, row), v in core.coefs.items():
        if row == core.obj_row:
            if col in xi: c[xi[col]] += v
            else: g[yi[col]] += v
        elif row in r1i:
            if col in yi:
                raise ValueError(f"second-stage column {col} in first-stage row {row}")
            A[0].append(r1i[row]); A[1].append(xi[col]); A[2].append(v)
        elif row in r2i:
            M = T if col in xi else W
            M[0].append(r2i[row]); M[1].append((xi if col in xi else yi)[col]); M[2].append(v)
        else:
            raise ValueError(f"unknown row {row}")

    def mat(trip, m, n):
        return sp.csr_matrix((trip[2], (trip[0], trip[1])), shape=(m, n))

    s1 = np.array([core.row_type[r] for r in r1n])
    s2 = np.array([core.row_type[r] for r in r2n])
    b1 = np.array([core.rhs.get(r, 0.0) for r in r1n])
    d0 = np.array([core.rhs.get(r, 0.0) for r in r2n])
    A_lo, A_up = _row_bounds(s1, b1)
    lb = lambda n: core.lb.get(n, 0.0)
    ub = lambda n: core.ub.get(n, np.inf)

    entries = read_sto(f"{folder}/{name}.sto")
    for e in entries:
        if e.row not in r2i:
            raise ValueError(f"random entry on non-stage-2 row {e.row}")
        if not np.isclose(e.probs.sum(), 1.0, atol=1e-9):
            raise ValueError(f"probabilities of {e.row} sum to {e.probs.sum()}")
    rand_rows = np.array([r2i[e.row] for e in entries])

    return TwoStage(name, c, mat(A, len(r1n), len(xn)), A_lo, A_up,
                    np.array([lb(n) for n in xn]), np.array([ub(n) for n in xn]),
                    g, mat(W, len(r2n), len(yn)), mat(T, len(r2n), len(xn)),
                    np.array([lb(n) for n in yn]), np.array([ub(n) for n in yn]),
                    s2, d0, rand_rows, entries, xn, yn, r2n)
