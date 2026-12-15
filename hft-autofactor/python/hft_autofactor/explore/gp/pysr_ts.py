"""Session-preserving PySR fit and typed Julia objective on the snapshot grid."""
from dataclasses import dataclass
from threading import Lock

import numpy as np

from .fitness import PanelCache
from .pysr_compiler import TS_UNARY_OPS, _tree, _walk, eval_math_np, eval_ts_math_np
from .pysr_env import require_pysr
from .pysr_loss import DEFAULT_BINARY_OPS, DEFAULT_NESTED_CONSTRAINTS, DEFAULT_UNARY_OPS
from .pysr_macros import macro_map
from .types import COLUMN_TYPES, ColType

PX, DIR, MAG, CONST = range(4)
COL_TYPE_CODES = {ColType.PX: PX, ColType.DIR: DIR, ColType.MAG: MAG}
_BINARY_NAMES = ("+", "-", "*", "pdiv")
_UNARY_NAMES = ("tanh", "abs", "slog1p", *TS_UNARY_OPS)
_FIT_LOCK = Lock()


@dataclass(frozen=True)
class _Equation:
    expr_str: str
    size: int


class _SearchPanel(PanelCache):
    native_ts = False
    macros = ()

    def prepare(self, atoms, scaling=None):
        self.env = {}
        params = {}
        if self.native_ts:
            for name, node in atoms.items():
                raw = self.evaluate(node)
                if scaling is None:
                    valid = raw[self.good & np.isfinite(raw)]
                    if not valid.size:
                        continue
                    if COLUMN_TYPES.get(name) == ColType.PX:
                        mean, scale = 0.0, 1.0
                    else:
                        rms = float(np.sqrt(np.mean(valid * valid)))
                        mean, scale = 0.0, (rms if np.isfinite(rms) and rms > 1e-12 else 1.0)
                else:
                    mean, scale = scaling[name]
                self.env[name] = raw if (mean == 0.0 and scale == 1.0) else (raw - mean) / scale
                params[name] = (mean, scale)
            self._last_expr = None
            return params
        for name, node in atoms.items():
            raw = self.evaluate(node)
            if scaling is None:
                valid = raw[self.good & np.isfinite(raw)]
                if not valid.size:
                    continue
                mean, std = float(valid.mean()), float(valid.std()) or 1.
            else:
                mean, std = scaling[name]
            self.env[name] = (raw - mean) / std
            params[name] = (mean, std)
        return params

    def evaluate(self, node):
        if isinstance(node, _Equation):
            if self.native_ts:
                if node.expr_str != self._last_expr:
                    self._last_values = eval_ts_math_np(node.expr_str, self.env, self.groups, self.macros)
                    self._last_expr = node.expr_str
                return self._last_values
            return eval_math_np(node.expr_str, self.env)
        return super().evaluate(node)


def select_contiguous_sessions(groups, max_train_rows, group_keys=None):
    """Return original row indices and half-open session bounds in the packed matrix."""
    if not groups or max_train_rows < 1:
        raise ValueError("expected sessions and a positive training row budget")
    lengths = np.array([g.stop - g.start for g in groups])
    if np.any(lengths <= 0) or any(g.step not in (None, 1) for g in groups):
        raise ValueError("expected nonempty contiguous session slices")
    count = min(len(groups), max(1, int(max_train_rows / lengths.mean())))
    chosen = []
    remaining = max_train_rows
    if group_keys is not None:
        if len(group_keys) != len(groups):
            raise ValueError("group_keys length must match groups")
        dates = sorted({d for d, _ in group_keys})
        day_idx = {d: idx for idx, d in enumerate(dates)}
        insts = sorted({inst for _, inst in group_keys})
        by_inst = {inst: [] for inst in insts}
        for idx, (d, inst) in enumerate(group_keys):
            by_inst[inst].append((day_idx[d], idx))
        target_days = np.linspace(0, max(0, len(dates) - 1), count, dtype=int)
        chosen_set = set()
        for k in range(count):
            inst = insts[k % len(insts)]
            tday = int(target_days[k])
            best = min(
                ((abs(d_i - tday), idx) for d_i, idx in by_inst[inst]
                 if idx not in chosen_set and lengths[idx] <= remaining),
                default=None,
            )
            if best is not None:
                _, idx = best
                chosen.append(idx)
                chosen_set.add(idx)
                remaining -= lengths[idx]
    else:
        for i in np.linspace(0, len(groups) - 1, count, dtype=int):
            if lengths[i] <= remaining:
                chosen.append(int(i))
                remaining -= lengths[i]
    # For unequal lengths, fill unused capacity farthest from already selected sessions.
    distance = np.full(len(groups), len(groups))
    indices = np.arange(len(groups))
    if chosen:
        selected = np.sort(np.array(chosen))
        nearest = np.searchsorted(selected, indices)
        distance = np.minimum(abs(indices - selected[np.maximum(nearest - 1, 0)]),
                              abs(indices - selected[np.minimum(nearest, len(selected) - 1)]))
    while True:
        valid = (distance > 0) & (lengths <= remaining)
        if not valid.any():
            break
        i = int(np.argmax(np.where(valid, distance, -1)))
        chosen.append(i)
        remaining -= lengths[i]
        distance = np.minimum(distance, abs(indices - i))
    chosen = sorted(chosen or [0])
    ends = np.cumsum(lengths[chosen], dtype=np.int64)
    rows = np.concatenate([np.arange(groups[i].start, groups[i].stop) for i in chosen])
    return rows, np.r_[0, ends[:-1]], ends


def _binary_kind(op, a, b):
    if PX in (a, b):
        return -1
    if CONST in (a, b):
        kind = min(a, b)
        return DIR if op == "-" and kind == MAG else kind
    if op in ("+", "-") and a != b:
        return -1
    return MAG if a == b == MAG and op != "-" else DIR


def _unary_kind(op, a):
    temporal = TS_UNARY_OPS.get(op)
    if temporal and temporal[0] in ("ts_zscore", "ts_delta"):
        return -1 if a == CONST else DIR
    if a == PX or (a == CONST and op in TS_UNARY_OPS):
        return -1
    if a == CONST or op in TS_UNARY_OPS:
        return a
    return MAG if op == "abs" else DIR


def _macro_kind(m, kinds):
    return COL_TYPE_CODES[m.spec.return_type] if tuple(COL_TYPE_CODES[t] for t in m.spec.arg_types) == tuple(kinds) else -1


def check_ts_expr_types(expr_str, col_types, macros=(), *, allow_mag_root: bool = False):
    macros = macro_map(macros)
    def apply(op, *args):
        kinds, depths = zip(*args)
        depth = max(depths) + (macros[op].ts_span if op in macros else int(op in TS_UNARY_OPS))
        if depth > 2:
            raise ValueError("more than two nested temporal operators")
        if op == "neg":
            if kinds[0] == PX:
                raise ValueError("unexpected negation of raw price")
            return kinds[0], depth
        if op in macros:
            kind = _macro_kind(macros[op], kinds)
        elif op in _BINARY_NAMES:
            kind = _binary_kind(op, *kinds)
        elif op in _UNARY_NAMES:
            kind = _unary_kind(op, *kinds)
        else:
            raise ValueError("unsupported native operator")
        if kind < 0:
            raise ValueError("incompatible operands")
        return kind, depth

    env = {name: (COL_TYPE_CODES.get(kind, kind), 0) for name, kind in col_types.items()}
    try:
        root_kind = _walk(_tree(expr_str), env, lambda _: (CONST, 0), apply, macros)[0]
        return root_kind == DIR or (allow_mag_root and root_kind == MAG)
    except (TypeError, ValueError):
        return False


# Generate Julia's type tables from the very same rules as the Python validator.
def _julia_table(rows):
    return "Int8[" + "; ".join(" ".join(map(str, row)) for row in rows) + "]"


_UNARY_TABLE = _julia_table([[_unary_kind(op, a) for a in range(4)] for op in _UNARY_NAMES])
_BINARY_TABLE = _julia_table([[_binary_kind(op, a, b) for a in range(4) for b in range(4)]
                              for op in _BINARY_NAMES])

HFT_TS_JULIA_SETUP = r"""
module HftTsCtx
using SymbolicRegression: Dataset
using LinearAlgebra: mul!, norm
using Statistics: mean, std

const group_starts = Ref(Int[])
const group_ends = Ref(Int[])
const good_mask = Ref(Bool[])
const good_idx = Ref(Int[])
const lib_q = Ref(zeros(0, 0))
const feat_types = Ref(Int8[])
const cs_rows = Ref(Int[])
const cs_starts = Ref(Int[])
const cs_ends = Ref(Int[])
const prev_rows = Ref(Int[])
const min_cs = Ref(3)
const allow_mag_root = Ref(false)
const lag_groups = Ref(Int[])
const feat_cols = Ref(Vector{Vector{Float64}}())
const v_buf = Ref(Float64[])
const ics_buf = Ref(Float64[])
const proj_buf = Ref(Float64[])
const r2_thresh = Ref(0.55)
const r2_hard = Ref(0.85)
const lag_target = Ref(0.50)
const unary_kind = Ref(UNARY_TABLE)
const binary_kind = Ref(BINARY_TABLE)
const unary_span = Ref(Int8[zeros(Int8,3); ones(Int8,9)])
const binary_span = Ref(zeros(Int8,4))
const unary_macros = Ref(Any[])
const binary_macros = Ref(Any[])
const empty_vals = Float64[]
const invalid = (empty_vals, false, NaN, Int8(-1), false)

function set_ctx(starts, ends, good, q, types, lag, xcols=Vector{Vector{Float64}}(),
                 uk=UNARY_TABLE, bk=BINARY_TABLE, us=Int8[zeros(Int8,3); ones(Int8,9)],
                 bs=zeros(Int8,4), um=Any[], bm=Any[]; rows=Int[], cs_lo=Int[], cs_hi=Int[], prev=Int[], min_n=3, allow_mag=false)
    cs_rows[], cs_starts[], cs_ends[], prev_rows[], min_cs[], allow_mag_root[] = rows, cs_lo, cs_hi, prev, min_n, allow_mag
    unary_kind[], binary_kind[] = uk, bk
    unary_span[], binary_span[] = us, bs
    unary_macros[], binary_macros[] = um, bm
    group_starts[] = starts
    group_ends[] = ends
    good_mask[] = good
    gidx = findall(good)
    good_idx[] = gidx
    lib_q[] = q
    feat_types[] = types
    lag_groups[] = lag
    feat_cols[] = isempty(um) && isempty(bm) ? xcols : [ifelse.(isfinite.(x), x, NaN) for x in xcols]
    v_buf[] = Vector{Float64}(undef, length(gidx))
    ics_buf[] = Vector{Float64}(undef, max(length(starts), length(cs_lo)))
    proj_buf[] = Vector{Float64}(undef, size(q, 2))
    return nothing
end
reset_ctx() = set_ctx(Int[], Int[], Bool[], zeros(0,0), Int8[], Int[])

@inline scalar1(op, a) = op == 1 ? tanh(a) : op == 2 ? abs(a) : sign(a)*log1p(abs(a))
@inline scalar2(op, a, b) = op == 1 ? a+b : op == 2 ? a-b : op == 3 ? a*b : a/(abs(b)+1e-4)

temporal(op, x, starts, ends) = temporal_w((1,1,2,2,2,2,3,3,4)[op-3],
    (5,20,5,10,20,40,20,100,20)[op-3], x, starts, ends)

function temporal_w(kind::Int, w::Int, x, starts, ends)
    n = length(x)
    out = fill(NaN, n)
    denom = 0.5 * w * (w + 1)
    alpha = 2.0/(w+1)
    @inbounds for g in eachindex(starts)
        lo, hi = starts[g], ends[g]
        if kind == 1
            for i in lo+w:hi
                a, b = x[i], x[i-w]
                if isfinite(a) && isfinite(b)
                    out[i] = a - b
                end
            end
        elseif kind == 3
            state = NaN
            for i in lo:hi
                v = x[i]
                if isfinite(v)
                    state = isnan(state) ? v : alpha*v + (1.0-alpha)*state
                    out[i] = state
                end
            end
        elseif kind == 4
            # O(N) sliding linear decay with exact rebuild after non-finite gaps
            hi - lo + 1 < w && continue
            s_sum = 0.0
            s_lin = 0.0
            bad = 0
            x0 = 0.0
            has_anchor = false
            for i in lo:lo+w-1
                v = x[i]
                if isfinite(v)
                    if !has_anchor
                        x0 = v
                        has_anchor = true
                    end
                    u = v - x0
                    s_sum += u
                    s_lin += (i - lo + 1) * u
                else
                    bad += 1
                end
            end
            if bad == 0
                out[lo+w-1] = x0 + s_lin / denom
            end
            for i in lo+w:hi
                v_in = x[i]
                v_out = x[i-w]
                if !isfinite(v_in)
                    bad += 1
                end
                if !isfinite(v_out)
                    bad -= 1
                end
                if bad == 0
                    if !isfinite(v_out) || ((i - lo) & 255) == 0
                        x0 = x[i-w+1]
                        s_sum = 0.0
                        s_lin = 0.0
                        for k in 1:w
                            u = x[i-w+k] - x0
                            s_sum += u
                            s_lin += k * u
                        end
                    else
                        u_in = v_in - x0
                        u_out = v_out - x0
                        s_lin = s_lin + w * u_in - s_sum
                        s_sum = s_sum + u_in - u_out
                    end
                    out[i] = x0 + s_lin / denom
                end
            end
        else
            # O(N) anchored sliding z-score (re-anchored periodically & after NaNs for <1e-12 precision)
            hi - lo + 1 < w && continue
            last_change = lo
            s1 = 0.0
            s2 = 0.0
            bad = 0
            x0 = 0.0
            has_anchor = false
            for i in lo:lo+w-1
                v = x[i]
                if i > lo && v != x[i-1]
                    last_change = i
                end
                if isfinite(v)
                    if !has_anchor
                        x0 = v
                        has_anchor = true
                    end
                    u = v - x0
                    s1 += u
                    s2 += u * u
                else
                    bad += 1
                end
            end
            if bad == 0
                m = s1 / w
                var = max(0.0, s2 / w - m * m)
                out[lo+w-1] = ((x[lo+w-1] - x0) - m) / (sqrt(var) + 1e-8)
            end
            for i in lo+w:hi
                v_in = x[i]
                if v_in != x[i-1]
                    last_change = i
                end
                v_out = x[i-w]
                if !isfinite(v_in)
                    bad += 1
                end
                if !isfinite(v_out)
                    bad -= 1
                end
                if bad == 0
                    if i-last_change >= w-1
                        # A flat window has exactly zero centered moments.
                        x0 = v_in
                        s1 = s2 = 0.0
                    elseif !isfinite(v_out) || ((i - lo) & 255) == 0
                        x0 = x[i]
                        s1 = 0.0
                        s2 = 0.0
                        for j in i-w+1:i
                            u = x[j] - x0
                            s1 += u
                            s2 += u * u
                        end
                    else
                        u_in = v_in - x0
                        u_out = v_out - x0
                        s1 += u_in - u_out
                        s2 += u_in * u_in - u_out * u_out
                    end
                    m = s1 / w
                    var = max(0.0, s2 / w - m * m)
                    out[i] = ((v_in - x0) - m) / (sqrt(var) + 1e-8)
                end
            end
        end
    end
    return out
end

function eval_ts_node(node, X::AbstractMatrix{Float64}, starts, ends, types, depth=0)
    @inbounds if node.degree == 0
        node.constant && return (empty_vals, true, Float64(node.val), Int8(3), true)
        f = Int(node.feature)
        cols = feat_cols[]
        if length(cols) == size(X, 1) && length(cols[f]) == size(X, 2)
            return (cols[f], false, NaN, types[f], true)
        end
        vals = X[f,:]
        if !isempty(unary_macros[]) || !isempty(binary_macros[])
            vals = ifelse.(isfinite.(vals), vals, NaN)
        end
        return (vals, false, NaN, types[f], true)
    end
    op = Int(node.op)
    spans = node.degree == 1 ? unary_span[] : binary_span[]
    op in eachindex(spans) || return invalid
    depth += spans[op]
    depth > 2 && return invalid
    a, ac, av, ak, ok = eval_ts_node(node.children[1][], X, starts, ends, types, depth)
    ok || return invalid
    @inbounds if node.degree == 1
        kind = unary_kind[][op, ak+1]
        kind < 0 && return invalid
        ac && return (empty_vals, true, scalar1(op,av), kind, true)
        vals = op > 12 ? unary_macros[][op-12](a,starts,ends) : op >= 4 ? temporal(op,a,starts,ends) : scalar1.(op,a)
    else
        b, bc, bv, bk, ok = eval_ts_node(node.children[2][], X, starts, ends, types, depth)
        ok || return invalid
        kind = binary_kind[][op, 4*ak+bk+1]
        kind < 0 && return invalid
        ac && bc && return (empty_vals, true, scalar2(op,av,bv), kind, true)
        vals = op > 4 ? binary_macros[][op-4](a,b,starts,ends) : ac ? scalar2.(op,av,b) : bc ? scalar2.(op,a,bv) : scalar2.(op,a,b)
    end
    return (vals, false, NaN, kind, true)
end

# Online centered covariance avoids subtracting large raw second moments.
function session_corr(x, y, lo, hi, good, lag)
    n = 0
    mx = my = xx = yy = xy = 0.0
    @inbounds for i in lo:hi-lag
        j = i+lag
        a, b = x[i], y[j]
        good[i] && good[j] && isfinite(a) && isfinite(b) || continue
        n += 1
        dx, dy = a-mx, b-my
        mx += dx/n
        my += dy/n
        xx += dx*(a-mx)
        yy += dy*(b-my)
        xy += dx*(b-my)
    end
    return n >= 2 && min(xx, yy) > 0 ? xy/sqrt(xx)/sqrt(yy) : NaN
end

function cs_corr(x, y, rows, lo, hi, good, prev, lag, min_n)
    n = 0
    mx = my = xx = yy = xy = 0.0
    @inbounds for k in lo:hi
        j = rows[k]
        i = lag == 0 ? j : prev[j]
        i > 0 || continue
        a, b = x[i], y[j]
        good[j] && isfinite(a) && isfinite(b) || continue
        n += 1
        dx, dy = a-mx, b-my
        mx += dx/n
        my += dy/n
        xx += dx*(a-mx)
        yy += dy*(b-my)
        xy += dx*(b-my)
    end
    return n >= min_n && min(xx, yy) > 0 ? xy/sqrt(xx)/sqrt(yy) : NaN
end

function hft_ts_loss(tree, dataset::Dataset{T,L}, options) where {T,L}
    inner = hasproperty(tree, :tree) ? tree.tree : tree
    starts, ends, good = group_starts[], group_ends[], good_mask[]
    gidx = good_idx[]
    size(dataset.X, 2) == length(good) || return L(Inf)
    daily = !isempty(cs_starts[])
    x, c, _, kind, ok = eval_ts_node(inner, dataset.X, starts, ends, feat_types[])
    root_ok = (kind == 1) || ((daily || allow_mag_root[]) && kind == 2)
    (!ok || c || !root_ok) && return L(Inf)

    n_good = length(gidx)
    n_fin = 0
    s_fin = 0.0
    vb = v_buf[]
    @inbounds for k in 1:n_good
        val = x[gidx[k]]
        vb[k] = val
        if isfinite(val)
            n_fin += 1
            s_fin += val
        end
    end
    n_fin >= max(20, 0.2 * n_good) || return L(Inf)

    y = dataset.y
    ib = ics_buf[]
    n_ic = 0
    s_ic = 0.0
    blocks = daily ? cs_starts[] : starts
    @inbounds for g in eachindex(blocks)
        r = daily ? cs_corr(x, y, cs_rows[], blocks[g], cs_ends[][g], good, prev_rows[], 0, min_cs[]) :
                    session_corr(x, y, starts[g], ends[g], good, 0)
        if isfinite(r)
            n_ic += 1
            ib[n_ic] = r
            s_ic += r
        end
    end
    n_ic >= max(3, length(blocks) ÷ 3) || return L(Inf)
    ic = s_ic / n_ic
    ss_ic = 0.0
    n_win = 0
    @inbounds for k in 1:n_ic
        d = ib[k] - ic
        ss_ic += d * d
        if ib[k] * ic > 0
            n_win += 1
        end
    end
    sd_ic = sqrt(ss_ic / (n_ic - 1))
    ir = abs(ic) / (sd_ic + 0.002)
    win = n_win / n_ic

    r2 = 0.0
    q = lib_q[]
    if size(q, 2) > 0
        m = s_fin / n_fin
        ss_v = 0.0
        @inbounds for k in 1:n_good
            val = vb[k]
            if isfinite(val)
                u = val - m
                vb[k] = u
                ss_v += u * u
            else
                vb[k] = 0.0
            end
        end
        ss_v > 0 || return L(Inf)
        inv_scale = 1.0 / sqrt(ss_v)
        @inbounds for k in 1:n_good
            vb[k] *= inv_scale
        end
        pb = proj_buf[]
        mul!(pb, q', vb)
        r2_raw = 0.0
        @inbounds for k in eachindex(pb)
            r2_raw += pb[k] * pb[k]
        end
        r2 = clamp(r2_raw, 0.0, 1.0)
        r2 > r2_hard[] && return L(Inf)
    end

    lgs = lag_groups[]
    n_lag = 0
    s_lag = 0.0
    @inbounds for k in eachindex(lgs)
        g = lgs[k]
        r = daily ? cs_corr(x, y, cs_rows[], blocks[g], cs_ends[][g], good, prev_rows[], 1, min_cs[]) :
                    session_corr(x, y, starts[g], ends[g], good, 1)
        if isfinite(r)
            n_lag += 1
            s_lag += r
        end
    end
    lag = (n_lag == 0 || ic == 0) ? 0.0 : clamp((s_lag / n_lag) / ic, 0.0, 1.0)
    loss = 1.0 - ir / (1.0 + ir) + 0.35 * max(0.0, r2 - r2_thresh[]) +
           0.15 * max(0.0, lag_target[] - lag) + 0.10 * max(0.0, 0.55 - win)
    return isfinite(loss) ? L(loss) : L(Inf)
end
end
""".replace("UNARY_TABLE", _UNARY_TABLE).replace("BINARY_TABLE", _BINARY_TABLE)

HFT_TS_LOSS_JULIA = "hft_native_ts(tree, dataset, options) = Main.HftTsCtx.hft_ts_loss(tree, dataset, options)"


def harvest_candidates(model, max_candidates=48):
    from pysr.julia_import import jl

    selected = {}

    def register(bucket, equation, complexity, loss):
        loss = float(loss)
        if np.isfinite(loss):
            row = dict(equation=str(equation), complexity=int(complexity), loss=loss)
            prev = bucket.get(row["equation"])
            if prev is None or (loss, complexity) < (prev["loss"], prev["complexity"]):
                bucket[row["equation"]] = row

    hof = {}
    for record in model.equations_.to_dict("records"):
        register(hof, record["equation"], record["complexity"], record["loss"])
    for row in sorted(hof.values(), key=lambda r: (r["loss"], r["complexity"], r["equation"])):
        if len(selected) < max_candidates:
            selected[row["equation"]] = row

    opts = model.julia_options_
    sr = jl.SymbolicRegression
    islands = []
    for population in model.julia_state_[0][0]:
        island = {}
        for member in population.members:
            if np.isfinite(member.loss):
                register(island, sr.string_tree(member.tree, opts), sr.compute_complexity(member, opts), member.loss)
        islands.append(sorted(island.values(), key=lambda r: (r["loss"], r["complexity"], r["equation"])))

    # Round-robin across islands so one converged island cannot crowd out orthogonal families.
    cursors = [0] * len(islands)
    while len(selected) < max_candidates:
        progressed = False
        for idx, rows in enumerate(islands):
            while cursors[idx] < len(rows):
                row = rows[cursors[idx]]
                cursors[idx] += 1
                eq = row["equation"]
                prev = selected.get(eq)
                if prev is None:
                    selected[eq] = row
                    progressed = True
                    break
                if (row["loss"], row["complexity"]) < (prev["loss"], prev["complexity"]):
                    selected[eq] = row
            if len(selected) >= max_candidates:
                break
        if not progressed:
            break
    return sorted(selected.values(), key=lambda row: (row["loss"], row["complexity"], row["equation"]))


_JULIA_MACRO_CACHE = {}


def _macro_context(jl, jl_array, unary, binary):
    def functions(ms):
        funcs = jl.seval("Any[]")
        for m in ms:
            key = m.julia_function()
            if key not in _JULIA_MACRO_CACHE:
                _JULIA_MACRO_CACHE[key] = jl.seval(key)
            jl.push_b(funcs, _JULIA_MACRO_CACHE[key])
        return funcs

    uk = [[_unary_kind(op, a) for a in range(4)] for op in _UNARY_NAMES]
    bk = [[_binary_kind(op, a, b) for a in range(4) for b in range(4)] for op in _BINARY_NAMES]
    uk.extend([_macro_kind(m, (a,)) for a in range(4)] for m in unary)
    bk.extend([_macro_kind(m, (a,b)) for a in range(4) for b in range(4)] for m in binary)
    us = [0]*3 + [1]*9 + [m.ts_span for m in unary]
    bs = [0]*4 + [m.ts_span for m in binary]
    return (*(jl_array(np.array(a, dtype=np.int8)) for a in (uk,bk,us,bs)), functions(unary), functions(binary))


def fit_native_ts_candidates(matrix, target, names, *, group_starts, group_ends, good_mask, lib_q,
                             feat_types, seed, niterations, populations, population_size, maxsize,
                             parsimony=0.0005, macros=(), cs_rows=None, cs_starts=None, cs_ends=None,
                             prev_rows=None, min_cs_size=3, allow_mag_root=False):
    starts, ends = np.asarray(group_starts), np.asarray(group_ends)
    n, d = matrix.shape
    if (not n or len(starts) == 0 or starts.shape != ends.shape or starts[0] != 0 or ends[-1] != n
            or np.any(starts >= ends) or not np.array_equal(starts[1:], ends[:-1])
            or np.shape(target) != (n,) or np.shape(good_mask) != (n,) or len(names) != d
            or len(feat_types) != d or not np.isin(feat_types, [PX, DIR, MAG]).all()
            or lib_q.ndim != 2 or len(lib_q) != np.count_nonzero(good_mask)):
        raise ValueError("misaligned native PySR session inputs")
    if min(population_size, maxsize) < 2 or min(niterations, populations) < 1:
        raise ValueError("invalid PySR fit limits")
    blocks = len(starts)
    buffers = (cs_rows, cs_starts, cs_ends, prev_rows)
    if any(buf is not None for buf in buffers):
        if any(buf is None for buf in buffers):
            raise ValueError("daily PySR requires all cross-sectional index arrays")
        cs_rows, cs_starts, cs_ends, prev_rows = map(np.asarray, buffers)
        if any(a.ndim != 1 or a.dtype.kind not in "iu" for a in (cs_rows, cs_starts, cs_ends, prev_rows)):
            raise ValueError("daily PySR indices must be integer vectors")
        blocks = len(cs_starts)
        if (np.shape(prev_rows) != (n,) or np.shape(cs_ends) != (blocks,)
                or np.any(cs_rows < 1) or np.any(cs_rows > n) or np.any(prev_rows < 0) or np.any(prev_rows > n)
                or (blocks and (cs_starts[0] != 1 or cs_ends[-1] != len(cs_rows)
                                or np.any(cs_starts > cs_ends) or np.any(cs_starts[1:] != cs_ends[:-1] + 1)))):
            raise ValueError("misaligned native PySR cross-sectional inputs")
    if blocks < 3 or np.count_nonzero(good_mask) < 20:
        return []

    pysr, sym = require_pysr()
    from pysr.julia_helpers import jl_array
    from pysr.julia_import import jl
    from sklearn import config_context

    macros = macro_map(macros)
    unary = [m for m in macros.values() if m.arity == 1]
    binary = [m for m in macros.values() if m.arity == 2]
    unary_names = [*TS_UNARY_OPS, *(m.spec.name for m in unary)]
    model = pysr.PySRRegressor(
        precision=64, batching=False, loss_function=HFT_TS_LOSS_JULIA,
        binary_operators=[*DEFAULT_BINARY_OPS, *(f"{m.spec.name}(x, y) = x + y" for m in binary)],
        unary_operators=[*DEFAULT_UNARY_OPS, *(f"{name}(x) = x" for name in unary_names)],
        nested_constraints={**DEFAULT_NESTED_CONSTRAINTS,
                            **{name: dict.fromkeys(TS_UNARY_OPS, 1) for name in TS_UNARY_OPS}},
        extra_sympy_mappings={name: sym.Function(name) for name in ("pdiv", "slog1p", *TS_UNARY_OPS, *macros)},
        optimizer_algorithm="NelderMead", should_optimize_constants=True, should_simplify=False,
        optimizer_nrestarts=1, optimizer_iterations=4, optimize_probability=0.05,
        ncycles_per_iteration=40,
        complexity_of_operators={k: m.operator_complexity for k, m in macros.items()} or None,
        complexity_of_constants=2, maxsize=maxsize, parsimony=parsimony, niterations=niterations,
        populations=populations, population_size=population_size,
        tournament_selection_n=min(10, population_size - 1),
        parallelism="serial", deterministic=True, random_state=seed, verbosity=0,
        progress=False, temp_equation_file=True, delete_tempfiles=True,
    )
    lag = np.linspace(1, blocks, min(16, blocks), dtype=np.int64)
    xcols = [np.ascontiguousarray(matrix[:, j], dtype=np.float64) for j in range(d)]
    with _FIT_LOCK:
        if not jl.seval("isdefined(Main, :HftTsCtx)"):
            jl.seval(HFT_TS_JULIA_SETUP)
        ctx = jl.HftTsCtx
        try:
            jl_xcols = jl.seval("Vector{Vector{Float64}}")([jl_array(c) for c in xcols])
            cs_options = {} if cs_starts is None else dict(rows=jl_array(cs_rows), cs_lo=jl_array(cs_starts),
                                                         cs_hi=jl_array(cs_ends), prev=jl_array(prev_rows),
                                                         min_n=min_cs_size)
            ctx.set_ctx(*(jl_array(a) for a in (starts + 1, ends, np.asarray(good_mask, dtype=bool),
                                                lib_q, np.asarray(feat_types, dtype=np.int8), lag)),
                        jl_xcols, *(_macro_context(jl, jl_array, unary, binary) if macros else ()),
                        allow_mag=bool(allow_mag_root), **cs_options)
            # Keep missing feature observations on the original grid. The objective
            # handles them per operator and masks non-finite targets in correlations.
            with config_context(assume_finite=True):
                model.fit(matrix, target, variable_names=list(names))
            return harvest_candidates(model)
        finally:
            ctx.reset_ctx()

