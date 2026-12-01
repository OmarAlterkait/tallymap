"""Reverse mode: the item VJP program, reverse-differentiable while loops, sparse table cotangents.

JAX refuses to reverse-differentiate lax.while_loop (unknown trip count).  _rewrite.retrace(rev=...) replaces every
while loop (recursively) by a CHECKPOINTED LOOP (checkpointed_while): a custom_vjp loop whose forward stores only
(consts, initial carry, trip count K, the first C states) and whose VJP re-creates any other state it needs from the
initial carry:

  Per item, a HEAD buffer of C+1 states, a checkpoint buffer of C states and a segment tape of C states (C: option
    rev_checkpoints, by default chosen from the state's size, see auto_checkpoints; a state is the carries the step
    or predicate READS, _rewrite._live_carries).  The forward pass of the loop counts the steps K and stores the
    states before steps 0..C-1 in the head (slot C is an unconditional scratch sink for k >= C).  The backward
    pass then:
      K <= C: sweeps the head directly, newest first: K step VJPs and NO replay.
      K >  C: replays the loop once, storing every m-th state with a stride of m = max(C, ceil(K/C)) (so at most C
              checkpoints, every segment tape full); then walks the segments from the last one, refilling a
              segment's (<= m) states from its checkpoint into the tape (the first C states: straight from the
              head) and applying the VJP of one body step to each, newest first.
    Work: K body steps + K step-VJPs for K <= C; ~3K + K VJPs for K <= C^2 (O(K)); K^2/(2C^2) + 3K beyond.  Memory
    3C+1 states per item.  No bound on K is needed in advance.  (The original O(K^2) replay-from-the-start scheme
    was 3.4-13x slower everywhere it was measured and was removed; a counting pass that stores nothing -- which
    makes every K <= C item replay its whole loop once more -- was 1.7x slower on a photon-transport gradient,
    lumen SK, and 1.4x on SBND.)

Only ACTIVE float carries are differentiated in a step VJP: a carry is active if it can depend on a perturbed
operand of the loop (a fixpoint over the body, probed with JAX's own symbolic zeros).  Tally carries get a
pass-through cotangent (emit is additive), so no dense per-item cotangent of an output is ever formed.

Sparse table cotangents: a perturbed broadcast operand with >= SPARSE_MIN elements that is read only by
gather / dynamic_slice / slice (through pjit, loops, cond and scan) never gets a dense per-item cotangent.  Each
read is rewritten into a custom_vjp `tread` that threads a cotangent token (a virtual tally) linearly through
the item: the transpose of a read is an emit of the read's cotangent at the flat indices it read, i.e. an
atomic scatter-add into ONE shared accumulator in the kernel.  A table with any other use keeps the dense
per-item cotangent for ALL its uses (decided by a trace-time pass; never silently dropped).

The item VJP is again a plain JAX function with forward-only loops that every backend runs.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import ShapedArray as _SA
from jax.custom_derivatives import SymbolicZero
from jax.extend.core import ClosedJaxpr, Literal, Primitive
from jax.interpreters import ad as _jad
from jax.interpreters import batching as _batching
from jax.interpreters import mlir as _mlir

from ._api import ItemProgram, TSpec, _mk, _sds
from ._diagnostics import record_reverse
from ._jaxpr import bind, contains, is_dropvar, lit, scan_counts, scan_reshaped, subjaxprs, while_parts
from ._rewrite import TallyError, _walk_eqn, check_tallies, isfloat, retrace
from ._tally import emit_p

FLOAT0 = jax.dtypes.float0
SPARSE_MIN = 32    # tables of >= this many elements get sparse (emitted) cotangents (tests patch it, like codegen.FILL)


@dataclasses.dataclass(frozen=True)
class RevOpts:
    checkpoints: int = 0       # C: states per checkpoint buffer (public option rev_checkpoints); 0 = auto_checkpoints
    single: bool = False       # T3: the top-level loop's adjoint is ONE while loop (checkpointed_while_single); set
                               # by vjp_prog only for a program it folded (fold_post)
    probe: tuple = None        # T3: (probe carry, truncation carry) of the folded loop (fold_post)
    local: int = 0             # bytes per thread the checkpoint buffers may take (option rev_local, set by
                               # _primitive._fit for a kernel over the GPU's memory outside JAX's pool); 0 = none

    # the re-tracer's hooks into reverse mode (_rewrite.retrace(rev=this)): _rewrite never imports this module
    def loop(self, top):
        """the reverse-differentiable loop builder for a while loop (top: the item's top-level loop)."""
        return checkpointed_while_single if top and self.single else checkpointed_while

    def big(self, body):
        """does a loop with this body jaxpr have a step of >= T3_MIN_EQNS equations (auto_checkpoints)?"""
        return _n_eqns(body) >= T3_MIN_EQNS

    def tread(self, eqn, tok, ins):
        """a sparse table read (see tread)."""
        return tread(eqn, tok, ins)


def rev_opts(opts=None):
    """RevOpts from the tallymap.vmap option rev_checkpoints (an int >= 1, or 'auto' / None)."""
    if isinstance(opts, RevOpts):
        return opts
    opts = dict(opts or {})
    c = opts.get("rev_checkpoints")
    auto = c is None or (isinstance(c, str) and c == "auto")
    r = RevOpts(checkpoints=0 if auto else int(c), local=int(opts.get("rev_local") or 0))
    if not auto and r.checkpoints < 1:
        raise ValueError("tallymap: rev_checkpoints must be >= 1 (or 'auto' / None)")
    return r


# The automatic C (rev_checkpoints unset).  A loop whose step has fewer than T3_MIN_EQNS equations (recursive) keeps
# C = AUTO_C_SMALL; a larger step gets AUTO_C_MAX; either way the largest power of two in [AUTO_C_MIN, that] whose
# 3C+1 states (head C+1, checkpoints C, segment tape C; T3: 2C+1) fit AUTO_CKPT_BYTES.
#   MEASURED on an L40S (lumen/perf 762da14, 830c071).  lumen's photon transport (states of 306-318 B; per-photon
#   trip counts K: SK mean 7.1 / warp(32)-max over mean 2.29, SBND 15.0 / 2.35, ANNIE 12.4 / 3.83, longest 1263):
#   the adjoint runs the item schedule, a warp pays its LONGEST item, and an item of K <= C steps needs no
#   replay, so C must cover the warp maximum (16 to 60 steps); C = 64 against 16: SK 0.685 against 0.878 s, ANNIE
#   5.22 against 8.21 s.  The benchmarks/vs_jax problems (states of 8-25 B; mean K 4.5 to 252): C = 64 was 1.5x to
#   3x SLOWER than 16 at 2^19 items (random_walk 2.53 against 0.92 ms, transport 3.86 against 1.81).  The emitter
#   writes arrays of <= 32 elements (codegen.UNROLL) as straight-line code that ptxas can keep in registers: a
#   scalar's C = 16 buffers can, C >= 32 cannot, while a 28-carry state lives in local memory at any C.
#   The split was first made on the stored state's BYTES (< 128 B: C = 16).  That proxy depends on JAX's own carry
#   layout: JAX >= 0.7's lax.while_loop moves a carry the body forwards unchanged to a body const, so lumen SK's
#   stored state is 35 carries / 324 B on JAX 0.5.3 and 23 / 123 B on 0.11.2 for the same program, which dropped
#   C to 16 there (MEASURED, L40S, revfit 389b6be: grad / value 4.71 / 4.62 / 5.12 on 0.11.2 against 2.59 / 2.95 /
#   3.39 on 0.5.3; dev's nested adjoint 10.2 against 4.94 on SK).  The step's equation count separates the same
#   measured cases (lumen 16.5k-26k, vs_jax 35-190) and does not depend on where JAX keeps a loop invariant; it is
#   the T3 threshold too, so ONE "large step" rule decides the adjoint's shape and its C.
#   KNOWN LIMIT: AUTO_CKPT_BYTES counts LOGICAL state bytes and ignores the device.  Per-item memory is local
#   memory, which the CUDA driver reserves for EVERY resident thread outside JAX's pool (bytes/thread x max
#   threads/SM x SMs); the right rule sizes C from the compiled frame (tm.diagnostics()["kernels"][i]["resources"])
#   against free device memory.  Not done yet.
AUTO_C_SMALL = 16
AUTO_C_MIN, AUTO_C_MAX = 4, 64
AUTO_CKPT_BYTES = 65536          # of LOGICAL state bytes: lumen (306 B per state) gets C = 64
#   The device bound (RevOpts.local): on a GPU the buffers are per-thread local memory, which the driver reserves for
#   every resident thread outside JAX's pool; when a compiled adjoint's frame does not fit there, _primitive._fit
#   derives it again with C also halved while the buffers exceed `local` bytes.  lumen SBND (189 B states, 27,296 B
#   frame at C = 64) ran out of it on an A100 at XLA_PYTHON_CLIENT_MEM_FRACTION 0.95 (5.6 GiB to reserve) and on an
#   RTX 2080 Ti at 0.8.
LEAN_C = 16                      # C of an adjoint that is itself differentiated (second order): _primitive._lean


def state_bytes(xs):
    """bytes of one loop state (the stored carries), as stored in a checkpoint buffer slot"""
    return int(sum(int(np.prod(jnp.shape(_phys(x)), dtype=np.int64)) * np.dtype(_dt(_phys(x))).itemsize for x in xs))


def auto_checkpoints(sb, big, slots=3, local=0):
    """C for a loop state of sb bytes whose step is `big` (>= T3_MIN_EQNS equations): AUTO_C_MAX if big else
    AUTO_C_SMALL, halved while slots*C+1 states exceed AUTO_CKPT_BYTES (checkpointed_while keeps 3C+1, the
    single-loop adjoint 2C+1) or, with `local` (bytes per resident thread, RevOpts.local), that, at least
    AUTO_C_MIN."""
    C = AUTO_C_MAX if big else AUTO_C_SMALL
    while C > AUTO_C_MIN and ((slots * C + 1) * sb > AUTO_CKPT_BYTES or 0 < local < (slots * C + 1) * sb):
        C //= 2
    return C


class _Static:
    """pytree node carrying static python data through custom_vjp residuals."""

    def __init__(self, v):
        self.v = v


jax.tree_util.register_pytree_node(_Static, lambda s: ((), s.v), lambda v, _: _Static(v))


def _dt(x):
    return x.dtype if hasattr(x, "dtype") else jnp.result_type(x)


def _is_key(x):
    return jax.dtypes.issubdtype(_dt(x), jax.dtypes.prng_key)


def _phys(x):
    return jax.random.key_data(x) if _is_key(x) else x


def _unphys(d, like):
    return jax.random.wrap_key_data(d, impl=jax.random.key_impl(like)) if _is_key(like) else d


# An UNINITIALISED per-item buffer (a checkpoint buffer: every slot is written before it is read, by construction).
# The kernel backend declares it without a fill; everywhere else it is zeros.  MEASURED (lumen/perf d6cb9fc): zero-
# filling 3C+1 states per item (C = 64) cost the cheap-step benchmarks/vs_jax gradients up to 5x at 2^19 items
# (random_walk 0.80 -> 3.98 ms) -- more than their whole step.  tests/reverse.py gates it: the cuda per-item
# cotangents are bitwise equal with every uninitialised declaration filled with 0x00 and with 0xFF.
uninit_p = Primitive("tallymap_uninit")


def _uninit_impl(*, shape, dtype):
    return jnp.zeros(shape, dtype)


uninit_p.def_impl(_uninit_impl)
uninit_p.def_abstract_eval(lambda *, shape, dtype: _SA(shape, dtype))
_mlir.register_lowering(uninit_p, _mlir.lower_fun(_uninit_impl, multiple_results=False))


def _uninit_jvp(primals, tangents, *, shape, dtype):
    out = uninit_p.bind(shape=shape, dtype=dtype)
    return out, _jad.Zero(_SA(shape, dtype).to_tangent_aval())


_jad.primitive_jvps[uninit_p] = _uninit_jvp


def _uninit_batch(args, dims, *, shape, dtype):         # (no operands: never batched)
    return uninit_p.bind(shape=shape, dtype=dtype), None


_batching.primitive_batchers[uninit_p] = _uninit_batch


def _buf_new(C, xs):
    return [uninit_p.bind(shape=(C,) + tuple(jnp.shape(_phys(x))), dtype=np.dtype(_dt(_phys(x)))) for x in xs]


def _buf_set(buf, i, xs):
    return [lax.dynamic_update_index_in_dim(b, jnp.asarray(_phys(x), b.dtype), i, 0) for b, x in zip(buf, xs)]


def _buf_get(buf, i, likes):
    return [_unphys(lax.dynamic_index_in_dim(b, i, 0, keepdims=False), l) for b, l in zip(buf, likes)]


# ------------------------------------------------------------------------------------------- activity
def _active(bfn, bc, init, pb, pc, cand, w_idx):
    """float state carries (indices in `cand`) whose value can depend on a perturbed body const / initial carry
    / table token: fixpoint of 'output tangent is not a symbolic zero' over one body step (probed under
    jax.vjp's linearization, which handles the custom_vjp loops and table reads inside)."""
    fb = [i for i, x in enumerate(bc) if pb[i] and isfloat(_dt(x))]
    act = {j for j in cand if pc[j]}
    while True:
        rec = {}

        @jax.custom_jvp
        def probe(xs):
            return xs

        def _rule(p, t):
            rec["nz"] = [not isinstance(ti, SymbolicZero) for ti in t[0]]
            return p[0], [jnp.zeros_like(x) if isinstance(ti, SymbolicZero) else ti for x, ti in zip(p[0], t[0])]
        probe.defjvp(_rule, symbolic_zeros=True)
        a = sorted(act)

        def h(bc_, init_):
            def g(bv, cv, wv):
                b, c = list(bc_), list(init_)
                for i, v in zip(fb, bv):
                    b[i] = v
                for j, v in zip(a, cv):
                    c[j] = v
                for j, v in zip(w_idx, wv):
                    c[j] = v
                out = bfn(b, c)
                return probe([out[j] for j in cand])
            jax.vjp(g, [bc_[i] for i in fb], [init_[j] for j in a], [init_[j] for j in w_idx])
            return 0
        jax.eval_shape(h, list(bc), list(init))
        nz = {j for j, z in zip(cand, rec.get("nz", [False] * len(cand))) if z}
        if nz <= act:
            return a
        act |= nz


# ------------------------------------------------------------------------------------------- the two loop adjoints'
# shared parts (checkpointed_while, checkpointed_while_single): plain python around the same JAX calls, so each traces
# what it wrote inline.  What they do NOT share stays in each: the forward store, the sweep driver, the step VJP's form
# (T3: has_aux, the next state) and where the tally cotangents are built (T3: inside its micro-step).
def _carry_sets(kinds, init, live):
    """-> (s_idx state carries, f_idx float state carries, o_idx float output tallies, w_idx table tokens, l_idx the
    stored state: the state carries the step or the predicate reads)."""
    kinds = ["o" if k is True else (k or None) for k in kinds]
    n = len(init)
    s_idx = [j for j in range(n) if kinds[j] is None]
    f_idx = [j for j in s_idx if isfloat(_dt(init[j]))]
    o_idx = [j for j in range(n) if kinds[j] == "o" and isfloat(_dt(init[j]))]
    w_idx = [j for j in range(n) if kinds[j] == "w"]
    l_idx = [j for j in s_idx if live is None or live[j]]
    return s_idx, f_idx, o_idx, w_idx, l_idx


def _fwd_operands(cc, bc, init, btal):
    """a custom_vjp forward's operands (symbolic_zeros=True) -> (pb: perturbed non-tally body consts, pc: perturbed
    carries, cc, bc, init as values)."""
    pb = tuple(bool(x.perturbed) and not t for x, t in zip(bc, btal))
    pc = tuple(bool(x.perturbed) for x in init)
    return pb, pc, [x.value for x in cc], [x.value for x in bc], [x.value for x in init]


def _inst(c, x):
    """cotangent c, or a zero like x when it is a symbolic zero / None."""
    return jnp.zeros(jnp.shape(x), _dt(x)) if c is None or isinstance(c, SymbolicZero) else c


def _restore(init, l_idx, vals):
    """the carry: the stored state `vals` in the slots l_idx, the initial carry elsewhere."""
    c = list(init)
    for j, v in zip(l_idx, vals):
        c[j] = v
    return c


def _step_args(c, bc, act, o_idx, w_idx, fb, dv, bv, ov, wv):
    """(carry, body consts) of one step at c with the differentiated slots replaced by dv, bv, ov, wv."""
    cf, b = list(c), list(bc)
    for j, v in zip(act, dv):
        cf[j] = v
    for j, v in zip(o_idx, ov):
        cf[j] = v
    for j, v in zip(w_idx, wv):
        cf[j] = v
    for i, v in zip(fb, bv):
        b[i] = v
    return cf, b


def _grads(cc, bc, init, pc, fb, act, o_idx, w_idx, ctb, ctd, ct_o, ctw):
    """the loop's cotangents (of cc, bc, init) from the sweep's accumulators."""
    g_bc = [None] * len(bc)
    for i, v in zip(fb, ctb):
        g_bc[i] = v
    g_init = [None] * len(init)
    for j, v in zip(act, ctd):
        if pc[j]:
            g_init[j] = v
    for j, v in zip(o_idx, ct_o):
        if pc[j]:
            g_init[j] = v
    for j, v in zip(w_idx, ctw):
        g_init[j] = v
    return [None] * len(cc), g_bc, g_init


def _shifted(K):
    """the number of steps the adjoint replays and sweeps for a loop the forward ran K steps: K.  (tests/reverse.py's
    REPLAY GATE patches it to K - 1 as its negative control: the adjoint then differentiates a trajectory the forward
    did not run.  Called when the adjoint program is traced, so the patched adjoint is a different program.)"""
    return K


# ------------------------------------------------------------------------------------------- checkpointed_while
def checkpointed_while(cfn, bfn, cc, bc, init, kinds, opts=None, bflags=None, live=None, big=False):
    """cfn(cc, carry) -> bool, bfn(bc, carry) -> carry (lists).
    kinds[j]: None/False = state, True/'o' = output Tally (pass-through cotangent), 'w' = table cotangent token
    (its cotangent is threaded through the backward sweep).  bflags[i]: body const i is a tally (never
    differentiated: a closed-over tally is a discarded one).  live[j]: does the body or the predicate READ carry j
    (_rewrite._live_carries; None: all do)?  Only read state carries are stored: one that is never read is restored
    as its initial value, which no replayed step and no step VJP can tell apart.  big: the step has >= T3_MIN_EQNS
    equations (auto_checkpoints)."""
    o = rev_opts(opts)
    btal = list(bflags) if bflags is not None else [False] * len(bc)
    s_idx, f_idx, o_idx, w_idx, l_idx = _carry_sets(kinds, init, live)

    @jax.custom_vjp
    def loop(cc, bc, init):
        return lax.while_loop(lambda c: cfn(cc, c), lambda c: bfn(bc, c), init)

    sb = state_bytes([init[j] for j in l_idx])
    C = int(o.checkpoints) if o.checkpoints else auto_checkpoints(sb, big, local=o.local)

    def fwd(cc, bc, init):
        pb, pc, cc, bc, init = _fwd_operands(cc, bc, init, btal)
        # the forward counts the steps and stores the states before steps 0..C-1 in the HEAD (slot C: a scratch
        # sink, so the store is unconditional and in place): an item of K <= C steps then needs no replay at all
        def b_(s):
            k, c, h = s
            return k + 1, bfn(bc, c), _buf_set(h, jnp.minimum(k, C), [c[j] for j in l_idx])
        k, out, head = lax.while_loop(lambda s: cfn(cc, s[1]), b_,
                                      (jnp.int32(0), init, _buf_new(C + 1, [init[j] for j in l_idx])))
        act = tuple(_active(bfn, bc, init, pb, pc, f_idx, w_idx))
        record_reverse("loop", dict(checkpoints=C, auto=not o.checkpoints, local=o.local,
                                    n_state=len(s_idx), n_live=len(l_idx),
                                    n_float=len(f_idx), n_active=len(act), n_tok=len(w_idx), state_bytes=sb,
                                    ckpt_bytes=(3 * C + 1) * sb))
        return out, (cc, bc, init, k, head, _Static((pb, pc, act)))

    def bwd(res, ct):
        cc, bc, init, K, head, st = res
        K = _shifted(K)
        pb, pc, act = st.v
        act = list(act)
        fb = [i for i, x in enumerate(bc) if pb[i] and isfloat(_dt(x))]
        ct = list(ct)
        ct_o = [_inst(ct[j], init[j]) for j in o_idx]
        acc0 = ([_inst(ct[j], init[j]) for j in act], [_inst(ct[j], init[j]) for j in w_idx],
                [jnp.zeros_like(bc[i]) for i in fb])

        def vjp_step(c, acc):
            ctd, ctw, ctb = acc

            def f(dv, bv, ov, wv):
                cf, b = _step_args(c, bc, act, o_idx, w_idx, fb, dv, bv, ov, wv)
                out = bfn(b, cf)
                return [out[j] for j in act], [out[j] for j in o_idx], [out[j] for j in w_idx]
            _, vjp = jax.vjp(f, [c[j] for j in act], [bc[i] for i in fb], [c[j] for j in o_idx],
                             [c[j] for j in w_idx])
            dc, db, _, dw = vjp((list(ctd), ct_o, list(ctw)))
            return list(dc), list(dw), [a + b for a, b in zip(ctb, db)]

        def adv(c, steps):
            return lax.fori_loop(0, steps, lambda i, c: bfn(bc, c), c)

        lst = list(init)
        likes = [init[j] for j in l_idx]

        def state(c):
            return [c[j] for j in l_idx]

        def restore(vals):
            return _restore(init, l_idx, vals)
        # Checkpoint stride.  C, not ceil(K/C): a SEGMENT TAPE of C slots is allocated once per segment, and
        # allocating it costs C stores whatever the segment's length is, so the sweep's local-memory traffic is
        # ns * C states, not K.  ceil(K/C) makes ns = K for K <= C (one state per segment, C-1 slots wasted):
        # measured on a 2080 Ti at 2^19 items, the transport adjoint (K ~ 16 = C) cost 15.6 ms at stride ceil(K/C)
        # and 5.8 ms at rev_checkpoints=8, i.e. the waste, not the arithmetic, was most of the kernel.  A stride of
        # C fills every tape: ns * C ~ K for every K, and ns <= C still holds (for K > C^2 the stride is ceil(K/C)
        # again and the sub-chunk loop below splits a segment into ceil(m/C) tapes, which are also full).
        m = jnp.maximum(C, (K + C - 1) // C)            # checkpoint stride
        ns = (K + m - 1) // m                           # segments (<= C)
        # checkpoint pass: empty when K <= C (then ns = 1 and the only checkpoint is slot 0 = the initial state)
        def fill1(s, cb):
            c, b = cb
            c = adv(c, m)
            return c, _buf_set(b, s, state(c))
        _, buf1 = lax.fori_loop(1, ns, fill1, (lst, _buf_set(_buf_new(C, likes), 0, state(init))))

        # The FIRST tape (states 0..min(K, C)-1) is the head itself, read-only: for K <= C (ns = nsub = 1) that is
        # the whole sweep, with no replay.  Every other tape is a fresh C-slot buffer refilled from its checkpoint.
        # (The head and the tape are separate buffers: measured on lumen SK, reusing the head as the tape -- a loop
        # carry of the segment loops -- made the emitter copy it, a 28 KB stack frame against 12 KB, 17% slower,
        # and multiplied second-order memory.  ONE reverse loop with a select between two buffers defeats the
        # emitter's in-place updates and is 2-5x slower than these nested loops; L40S toy bench.)
        def seg(sr, acc):
            s = ns - 1 - sr
            L = jnp.minimum(m, K - s * m)
            c0 = restore(_buf_get(buf1, s, likes))
            nsub = (L + C - 1) // C

            def sub(ur, acc):
                u = nsub - 1 - ur
                LL = jnp.minimum(C, L - u * C)
                first = (s == 0) & (u == 0)                         # states 0..LL-1: the head's slots 0..LL-1
                c = adv(c0, u * C)
                b2 = _buf_set(_buf_new(C, likes), 0, state(c))      # (segment tape)

                def fill2(v, cb):
                    c, b = cb
                    c = bfn(bc, c)
                    return c, _buf_set(b, v, state(c))
                _, b2 = lax.fori_loop(1, jnp.where(first, 1, LL), fill2, (c, b2))

                def rv(vr, acc):
                    i = LL - 1 - vr
                    raw = [jnp.where(first, lax.dynamic_index_in_dim(h_, i, 0, keepdims=False),
                                     lax.dynamic_index_in_dim(t_, i, 0, keepdims=False)) for h_, t_ in zip(head, b2)]
                    return vjp_step(restore([_unphys(v, l) for v, l in zip(raw, likes)]), acc)
                return lax.fori_loop(0, LL, rv, acc)
            return lax.fori_loop(0, nsub, sub, acc)
        ctd, ctw, ctb = lax.fori_loop(0, ns, seg, acc0)
        return _grads(cc, bc, init, pc, fb, act, o_idx, w_idx, ctb, ctd, ct_o, ctw)

    loop.defvjp(fwd, bwd, symbolic_zeros=True)
    return loop(list(cc), list(bc), list(init))


# ------------------------------------------------------------------------------------------- T3: single-loop adjoint
# The adjoint of checkpointed_while is a nest of loops (count pass; checkpoint pass; per segment: advance, fill,
# sweep), so the kernel backend runs it under the item schedule: every phase costs the warp its LONGEST item (lumen:
# warp max / mean trip count 2.3-3.8), and the step is instantiated five times (NVRTC time).  Here the adjoint of an
# item's ONE top-level loop is ONE while loop whose iteration is one MICRO-STEP of a per-item state machine:
#
#   COUNT  x = c          store x in the head (slot min(k, C))       c = step(x)     until the loop's predicate fails
#   CKPT   x = c          store x as checkpoint j/m when m | j       c = step(x)     (only K > C)
#   ADV    x = c|ckpt     -                                          c = step(x)     (advance u*C into a segment)
#   FILL   x = c|ckpt     store x in tape slot v                     c = step(x)
#   SWEEP  x = tape[i]    -                                          acc = VJP(step at x)(acc)
#
# Every micro-step evaluates the SAME linearized step at its x (jax.vjp(..., has_aux=True): the forward with its
# residuals, the next state as aux), and only SWEEP lanes run the transpose (under a cond).  So lanes in different
# phases execute the same instructions, the step is instantiated once, and the adjoint program has exactly one
# top-level while: the kernel backend's step-granular refill applies.  Work and memory are those of checkpointed_while
# (head of C+1 states, C checkpoints; the head doubles as the tape; stride max(C, ceil(K/C))).  The states are
# advanced by the LINEARIZED step's primal, which is what jax.grad itself evaluates (a custom_jvp rule's primal
# output; JAX requires it to equal the function's).  The item's post-loop code is FOLDED into the loop as one
# extra iteration (fold_post), so the loop's outputs are the item's outputs and the custom_vjp's forward does no
# work (its outputs are dead in vjp_prog).
# MEASURED (lumen/perf ec953da against the same tree with the nested adjoint, L40S, 524,288 photons): grad / value
# 2.66 / 2.78 / 3.31x against 3.99 / 5.78 / 8.46x on SK / SBND / ANNIE; cold first grad 22 / 65 / 34 s against
# 115 / 484 / 190 s.  T3_MIN_EQNS: below it the per-micro-step overhead (bookkeeping, a state select, a buffer load
# and store, the cond) dominates: the toy walk (~30 equations) was 2-50x slower, lumen (16.5k-26k) 8-47% faster;
# the benchmarks/vs_jax problems have 35-190.  The threshold lies in the measured gap.
COUNT, CKPT, ADV, FILL, SWEEP, DONE = range(6)
T3_MIN_EQNS = 1000
SINGLE = "auto"                  # 'auto' (by single_blocker) | 'force' (whenever the shape allows) | 'off' (tests)


def _n_eqns(jaxpr):
    return sum(1 + sum(_n_eqns(sj.jaxpr) for sj in subjaxprs(e)) for e in jaxpr.eqns)


def single_blocker(p):
    """-> None if the single-loop adjoint is used for program p, else why not."""
    if SINGLE == "off":
        return "off"
    ws = [e for e in p.cj.jaxpr.eqns if e.primitive.name == "while"]
    if len(ws) != 1:
        return f"{len(ws)} top-level loops"
    n = _n_eqns(while_parts(ws[0]).body.jaxpr)
    if SINGLE != "force" and n < T3_MIN_EQNS:
        return f"a step of {n} equations (< T3_MIN_EQNS = {T3_MIN_EQNS})"
    return None


def _tally_slots(jaxpr, kinds):
    """var -> the item tally it descends from, for the TOP-LEVEL vars of an item jaxpr (check_tallies' walk)."""
    from jax.extend.core import Literal

    slot, state, prod = {}, {}, {}
    for k, v in enumerate(jaxpr.invars[:len(kinds)]):
        slot[v], state[v] = k, "live"

    def use(v, what):
        if v in slot:
            state[v] = "used"
    lin = lambda s_: s_ is not None and kinds[s_] != "discard"
    tslots = lambda vs: [None if isinstance(v, Literal) else slot.get(v) for v in vs]
    for e in jaxpr.eqns:
        _walk_eqn(e, slot, state, prod, tslots, use, lin, kinds, "fold_post")
    return slot


def fold_post(p):
    """-> (an ItemProgram equal to p whose post-loop code runs INSIDE its one top-level while loop, as one extra
    iteration after the predicate fails, meta), or None when p is not of that shape (a loop in the pre / post code,
    key-typed results).  The folded program takes one extra per-item operand after p's, the PROBE (float32[1]),
    carried through the loop unchanged: checkpointed_while_single returns the item's truncation flag, as the COUNT
    phase computed it, as the probe's cotangent (the adjoint's primal outputs are dead, so vjp_prog reads it there).
    meta = (probe carry, truncation carry or -1)."""
    from jax.extend.core import Literal, jaxpr_as_fun

    cj, nT = p.cj, p.nT
    jx = cj.jaxpr
    w = [i for i, e in enumerate(jx.eqns) if e.primitive.name == "while"][0]
    pre_e, we, post_e = jx.eqns[:w], jx.eqns[w], jx.eqns[w + 1:]
    if any(contains(sj.jaxpr, ("while",)) for e in pre_e + post_e for sj in subjaxprs(e)):
        return None
    if any(jax.dtypes.issubdtype(v.aval.dtype, jax.dtypes.prng_key) for v in jx.outvars[nT:]):
        return None
    kinds = [s.kind for s in p.tallies]
    slot = _tally_slots(jx, kinds)
    wp = while_parts(we)
    nc, nb = wp.nc, wp.nb
    wops = list(we.invars)
    nI = len(wops) - nc - nb
    loop_slot = {slot[v]: j for j, v in enumerate(wops[nc + nb:]) if not isinstance(v, Literal) and v in slot}
    cur = {k: jx.invars[k] for k in range(nT)}   # tally -> its var at loop entry
    for e in pre_e:
        for v in e.outvars:
            if v in slot and not is_dropvar(v):
                cur[slot[v]] = v
    extra = [k for k in range(nT) if k not in loop_slot]
    nE = len(extra)
    consts = dict(zip(jx.constvars, cj.consts))
    yav = [v.aval for v in jx.outvars[nT:]]

    def ev(eqns, env):
        rd = lambda v: lit(v) if isinstance(v, Literal) else env[v]
        for e in eqns:
            for v, x in zip(e.outvars, bind(e, [rd(v) for v in e.invars])):
                env[v] = x
        return rd
    nPi = nT + p.nP                              # position of the probe among the folded item's operands
    cond_f, body_f = jaxpr_as_fun(wp.cond), jaxpr_as_fun(wp.body)

    def item2(*a):
        a = list(a)
        probe = a.pop(nPi)
        env = dict(consts)
        env.update(zip(jx.invars, a))
        rd = ev(pre_e, env)
        ops = [rd(v) for v in wops]
        cc, bc, init = ops[:nc], ops[nc:nc + nb], ops[nc + nb:]

        def body2(c):
            ci, ce, cy = list(c[:nI]), list(c[nI:nI + nE]), list(c[nI + nE:-2])
            go = cond_f(*cc, *ci)[0]

            def run_post(ci, ce, cy, pz):
                env2 = dict(env)
                for v, x in zip(we.outvars, ci):
                    if not is_dropvar(v):
                        env2[v] = x
                for k, x in zip(extra, ce):
                    env2[cur[k]] = x
                rd2 = ev(post_e, env2)
                outs = [rd2(v) for v in jx.outvars]
                ci2, ce2 = list(ci), list(ce)
                for k in range(nT):
                    if k in loop_slot:
                        ci2[loop_slot[k]] = outs[k]
                    else:
                        ce2[extra.index(k)] = outs[k]
                ys = [jnp.asarray(o, av.dtype) for o, av in zip(outs[nT:], yav)]
                # the post iteration WRITES the probe (the truncation flag, else 0): a carry the body passed through
                # unchanged would be hoisted out of the loop as a constant by JAX >= 0.7 (loop-invariant carry
                # forwarding), and the probe would no longer be the carry the adjoint returns its cotangent for
                pz2 = (jnp.reshape(ys[p.trunc].astype(jnp.float32), (1,)) if p.trunc is not None else
                       jnp.zeros_like(pz))
                return ci2, ce2, ys, pz2
            ci2, ce2, cy2, pz2 = lax.cond(go, lambda ci, ce, cy, pz: (list(body_f(*bc, *ci)), list(ce), list(cy), pz),
                                          run_post, ci, ce, cy, c[-2])
            return list(ci2) + list(ce2) + list(cy2) + [pz2, jnp.logical_not(go)]
        y0 = [jnp.zeros(av.shape, av.dtype) for av in yav]
        res = lax.while_loop(lambda c: jnp.logical_not(c[-1]), body2,
                             list(init) + [env[cur[k]] for k in extra] + y0 + [probe, jnp.bool_(False)])
        ci, ce, cy = res[:nI], res[nI:nI + nE], res[nI + nE:-2]
        return [ci[loop_slot[k]] if k in loop_slot else ce[extra.index(k)] for k in range(nT)] + list(cy)
    avs = [_sds(v.aval) for v in jx.invars]
    avs.insert(nPi, jax.ShapeDtypeStruct((1,), jnp.float32))
    cj2 = _mk(item2, avs)
    w2 = [e for e in cj2.jaxpr.eqns if e.primitive.name == "while"]
    # JAX drops the carries the body passes through unchanged (loop-invariant forwarding): a tally that neither the
    # step nor the post code adds to is one, so the carries are located from the END, which is always written
    # (the per-item results, the probe and the done flag; the order is kept)
    tail = yav + [jax.ShapeDtypeStruct((1,), jnp.float32), jax.ShapeDtypeStruct((), jnp.bool_)]
    ov = w2[0].outvars if len(w2) == 1 else []
    if len(ov) < len(tail) or any(v.aval.shape != t.shape or v.aval.dtype != t.dtype
                                  for v, t in zip(ov[len(ov) - len(tail):], tail)):
        raise AssertionError(f"tallymap: fold_post built {len(w2)} top-level loops / "
                             f"{[len(e.outvars) for e in w2]} carries, want 1 ending in the {len(tail)} written ones "
                             f"(internal error)")
    meta = (len(ov) - 2, len(ov) - len(tail) + p.trunc if p.trunc is not None else -1)
    check_tallies(cj2, kinds, name=f"fold_post({p.where})")
    return dataclasses.replace(p, cj=cj2, nP=p.nP + 1, tag=p.tag + "+fold"), meta


def checkpointed_while_single(cfn, bfn, cc, bc, init, kinds, opts=None, bflags=None, live=None, big=True):
    """checkpointed_while whose adjoint is ONE while loop (T3, see the section comment).  Its forward returns the
    INITIAL carry in place of the loop's outputs: only for the top-level loop of a fold_post program inside vjp_prog,
    whose primal outputs nothing reads."""
    o = rev_opts(opts)
    btal = list(bflags) if bflags is not None else [False] * len(bc)
    s_idx, f_idx, o_idx, w_idx, l_idx = _carry_sets(kinds, init, live)
    pidx, tr_c = o.probe
    if tr_c >= 0 and tr_c not in l_idx:
        raise ValueError("tallymap: the single-loop adjoint cannot see the truncation carry (internal error)")
    tpos = l_idx.index(tr_c) if tr_c >= 0 else None
    sb = state_bytes([init[j] for j in l_idx])
    C = int(o.checkpoints) if o.checkpoints else auto_checkpoints(sb, big, slots=2, local=o.local)

    @jax.custom_vjp
    def loop(cc, bc, init):
        return lax.while_loop(lambda c: cfn(cc, c), lambda c: bfn(bc, c), init)

    def fwd(cc, bc, init):
        pb, pc, cc, bc, init = _fwd_operands(cc, bc, init, btal)
        act = tuple(j for j in _active(bfn, bc, init, pb, pc, f_idx, w_idx) if j != pidx)
        record_reverse("loop", dict(checkpoints=C, auto=not o.checkpoints, local=o.local,
                                    n_state=len(s_idx), n_live=len(l_idx),
                                    n_float=len(f_idx), n_active=len(act), n_tok=len(w_idx), state_bytes=sb,
                                    ckpt_bytes=(2 * C + 1) * sb, single=True))
        return list(init), (cc, bc, init, _Static((pb, pc, act)))   # (dead outputs: see the docstring)

    def bwd(res, ct):
        cc, bc, init, st = res
        pb, pc, act = st.v
        act = list(act)
        fb = [i for i, x in enumerate(bc) if pb[i] and isfloat(_dt(x))]
        ct = list(ct)
        # the tally cotangents are built INSIDE the micro-step: a value computed before the machine loop and read in
        # it is per-thread state of the step schedule, so a symbolic-zero tally cotangent instantiated here would be a
        # tally-sized local array per lane (lumen SK: (88768,), "too large")
        ct_o_of = lambda: [_inst(ct[j], init[j]) for j in o_idx]
        acc0 = ([_inst(ct[j], init[j]) for j in act], [_inst(ct[j], init[j]) for j in w_idx],
                [jnp.zeros_like(bc[i]) for i in fb])
        likes = [init[j] for j in l_idx]

        def restore(vals):
            return _restore(init, l_idx, vals)

        def lin_step(x):
            """the linearized step at state x: (next state, vjp of the differentiated outputs)"""
            c = restore(x)

            def f(dv, bv, ov, wv):
                cf, b = _step_args(c, bc, act, o_idx, w_idx, fb, dv, bv, ov, wv)
                out = bfn(b, cf)
                return ([out[j] for j in act], [out[j] for j in o_idx], [out[j] for j in w_idx]), \
                    [out[j] for j in l_idx]
            _, vjp, y = jax.vjp(f, [c[j] for j in act], [bc[i] for i in fb], [c[j] for j in o_idx],
                                [c[j] for j in w_idx], has_aux=True)
            return y, vjp

        I32 = jnp.int32
        cdiv = lambda a, b: (a + b - 1) // b
        sel = lambda p_, a, b: jnp.where(p_, a, b)

        def body(stt):
            ph, k, K, m, ns, j, s, L, u, na, v, LL, i, ldc, c, B, acc, fin = stt
            sweep = ph == SWEEP
            ld = sweep | ldc
            x = [jnp.where(ld, a, b) for a, b in zip(_buf_get(B, sel(sweep, i, C + 1 + s), likes), c)]
            y, vjp = lin_step(x)

            def dv(a):
                ctd, ctw, ctb = a
                dc, db, _, dw = vjp((list(ctd), ct_o_of(), list(ctw)))
                return list(dc), list(dw), [p_ + q_ for p_, q_ in zip(ctb, db)]
            acc = lax.cond(sweep, dv, lambda a: (list(a[0]), list(a[1]), list(a[2])), acc)
            # the store of x: head slot (COUNT, FILL), checkpoint slot (CKPT), else the scratch slot C
            si = sel(ph == COUNT, jnp.minimum(k, C),
                     sel(ph == CKPT, sel(j % m == 0, C + 1 + j // m, C), sel(ph == FILL, v, C)))
            B = _buf_set(B, si, x)
            # ---- transitions (scalar)
            go = cfn(cc, restore(y))
            k1 = k + 1
            cnt_end = (ph == COUNT) & jnp.logical_not(go)
            if tpos is not None:                 # the probe: the truncation flag COUNT computed
                fin = jnp.where(cnt_end, jnp.reshape(y[tpos].astype(jnp.float32), (1,)), fin)
            K2 = sel(cnt_end, _shifted(k1), K)
            short = K2 <= C
            m2 = sel(cnt_end, jnp.maximum(C, cdiv(K2, C)), m)
            ns2 = sel(cnt_end, cdiv(K2, m2), ns)
            j1 = j + 1
            ck_end = (ph == CKPT) & (j1 > (ns - 1) * m)
            na1 = na - 1
            ad_end = (ph == ADV) & (na1 == 0)
            v1 = v + 1
            fi_end = (ph == FILL) & (v1 == LL)
            i1 = i - 1
            sw_end = sweep & (i1 < 0)
            # begin a chunk: after the checkpoint pass (segment ns-1, its last chunk), or after a sweep (the previous
            # chunk of this segment, or the last chunk of the previous segment)
            seg_new = ck_end | (sw_end & (u == 0) & (s > 0))
            s_b = sel(ck_end, ns - 1, sel(sw_end & (u == 0), s - 1, s))
            L_b = sel(seg_new, jnp.minimum(m, K - s_b * m), L)
            u_b = sel(seg_new, cdiv(L_b, C) - 1, u - 1)
            begin = ck_end | (sw_end & ((u > 0) | (s > 0)))
            done = sw_end & (u == 0) & (s == 0)
            LL_b = jnp.minimum(C, L_b - u_b * C)
            na_b = u_b * C
            ph2 = sel(ph == COUNT, sel(go, COUNT, sel(short, SWEEP, CKPT)), ph)
            ph2 = sel(begin, sel(na_b > 0, ADV, FILL), ph2)
            ph2 = sel(ad_end, FILL, ph2)
            ph2 = sel(fi_end, SWEEP, ph2)
            ph2 = sel(done, DONE, ph2)
            i2 = sel(cnt_end & short, K2 - 1, sel(fi_end, LL - 1, sel(sweep, i1, i)))
            # the next primal state: y after a primal micro-step; the initial state when the checkpoint pass starts
            # (COUNT -> CKPT); unchanged by a sweep (and replaced by a checkpoint load after `begin`)
            c2 = [sel(cnt_end, a0, sel(sweep, a, b)) for a0, a, b in zip(likes, c, y)]
            return (ph2, sel(ph == COUNT, k1, k), K2, m2, ns2, sel(cnt_end, 0, sel(ph == CKPT, j1, j)),
                    sel(begin, s_b, sel(cnt_end, 0, s)), sel(begin, L_b, L), sel(begin, u_b, sel(cnt_end, 0, u)),
                    sel(begin, na_b, sel(ph == ADV, na1, na)), sel(begin | ad_end, 0, sel(ph == FILL, v1, v)),
                    sel(begin, LL_b, LL), i2, begin, c2, B, acc, fin)

        z = I32(0)
        ph0 = sel(cfn(cc, list(init)), I32(COUNT), I32(DONE))
        st0 = (ph0, z, z, I32(C), I32(1), z, z, z, z, z, z, z, z, jnp.bool_(False), list(likes),
               _buf_new(2 * C + 1, likes), acc0, jnp.zeros((1,), jnp.float32))
        out = lax.while_loop(lambda st_: st_[0] != DONE, body, st0)
        ctd, ctw, ctb = out[-2]
        g_cc, g_bc, g_init = _grads(cc, bc, init, pc, fb, act, o_idx, w_idx, ctb, ctd, ct_o_of(), ctw)
        g_init[pidx] = out[-1]          # the probe: what COUNT saw (fold_post)
        return g_cc, g_bc, g_init

    loop.defvjp(fwd, bwd, symbolic_zeros=True)
    return loop(list(cc), list(bc), list(init))


def _dce(cj):
    """ClosedJaxpr -> the same with its dead code removed (all inputs and outputs kept), INCLUDING inside while
    bodies and cond branches (no tested JAX has a dce rule for while), and with every use of a value that provably
    EQUALS another one where it is read (an alias, below) reading that one instead.

    Why the aliases: the backends hold every value of the item program per item (cuda: a per-thread local array, "too
    large" from 2^14 elements; xla: items x the value).  Two kinds of per-item copies arise in a reverse program:
      * the transpose of a cond (or of a jitted helper) passes each tally's cotangent through unchanged (emit is
        additive): an output-sized cotangent (a Records output: the capacity) returned as an output, chained into
        the next transposed cond (T3's fold too: lumen SK, an (88768,) local array);
      * RESIDUALS of an item-invariant value: JAX's cond partial eval (0.6.2-0.11; 0.12 forwards them itself)
        returns each branch's residuals as cond outputs, a zero where a branch has none.  A table that a
        checkpointed loop keeps as its body const (a broadcast operand, never per item) in ONE branch of a
        lax.switch becomes a per-item array of the table's size; through nested conds, scans and the single-loop
        adjoint's sweep cond (lumen SBND: (257, 65), "too large").
    The analysis (_alias) records GUARDED aliases v == X if every guard (index variable i, branches S) has i in S,
    and replaces a read of v by X where the guards provably hold: inside branch b of a cond whose index is i (b in
    S), with the guards carried into branches and calls through their operands (X added as an operand when the
    branch does not have it) and across a scan pair (the residual stacked by the forward scan, read by the
    transposed one).  Everything else keeps reading v; the dead copies then go.
    INVARIANT: a read of v is replaced by X only at a program point where every guard of the alias (v == X if i in
    S) is implied by the enclosing branch choices (or there is no guard), so each replaced read sees the value it
    read before, whatever JAX put in v elsewhere.  It does not depend on how the program was produced.  Where JAX
    forwards the residual itself (0.12) no guarded alias arises and the program is unchanged."""
    from jax._src.interpreters import partial_eval as pe

    def closed(c, seed=None, info=None):
        # consts -> leading invars (kept: instantiate=True), DCE, then the same leading invars back as constvars with
        # the same consts.  Only convert_constvars_jaxpr / dce_jaxpr / replace / ClosedJaxpr(jaxpr, consts), which
        # every tested JAX has (convert_invars_to_constvars is gone in 0.11).
        nc = len(c.consts)
        jd = deep(pe.convert_constvars_jaxpr(c.jaxpr), seed, info)
        return ClosedJaxpr(jd.replace(constvars=list(jd.invars[:nc]), invars=list(jd.invars[nc:])), list(c.consts))

    def deep(jaxpr, seed=None, info=None):
        eqns, fw, al, stk = [], {}, {}, {}    # fw: exact aliases (var -> var); al: guarded ones (var -> (X, guards))
        for v, (x, g) in (seed or {}).items():
            (al.__setitem__(v, (x, g)) if g else fw.__setitem__(v, x))
        sub = lambda v: v if isinstance(v, Literal) else fw.get(v, v)                    # noqa: E731
        for e in jaxpr.eqns:
            e = e.replace(invars=[sub(v) for v in e.invars])
            nm = e.primitive.name
            if nm == "while":
                e = e.replace(params=dict(e.params, body_jaxpr=closed(e.params["body_jaxpr"]),
                                          cond_jaxpr=closed(e.params["cond_jaxpr"])))
            elif nm == "cond":
                e = branches(e, list(e.params["branches"]), e.invars[0], e.invars[1:], al, fw)
            elif nm == "scan":
                e = scan(e, stk)
            elif isinstance(e.params.get(_FWD_CALLS.get(nm)), ClosedJaxpr):
                e = branches(e, [e.params[_FWD_CALLS[nm]]], None, e.invars, al, fw)
            eqns.append(e)
        jaxpr = jaxpr.replace(eqns=eqns, outvars=[sub(v) for v in jaxpr.outvars])
        if info is not None:
            info["al"] = al
        return pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars), instantiate=True)[0]

    def branches(e, brs, idx, ops, al, fw):
        """a cond (idx: its index, brs: its branches) or a call (idx None, brs: [its jaxpr]) with operands ops:
        carry the aliases of its operands into each sub-jaxpr, DCE it, then record its outputs' aliases (_alias)."""
        pos = {}
        for p, v in enumerate(ops):
            if not isinstance(v, Literal):
                pos.setdefault(v, p)
        extra = []                            # alias targets the branches read but do not receive: new operands
        if GUARDED and idx is not None:       # (a cond only: a call's parameters are sized by its operands)
            for v in ops:
                a = None if isinstance(v, Literal) else al.get(v)
                if a is not None and a[0] not in pos and a[0] not in extra:
                    extra.append(a[0])
        new, infos, evs = [], [], []
        for b, br in enumerate(brs):
            inv = list(br.jaxpr.invars)
            ev = [type(x)(x.aval) for x in extra]
            seed = {}
            for p, v in enumerate(ops):
                a = None if isinstance(v, Literal) else al.get(v)
                g = None if a is None else _enter(a[1], idx, b, pos, inv)
                if g is not None and (a[0] in pos or a[0] in extra):
                    x = a[0]
                    seed[inv[p]] = (inv[pos[x]] if x in pos else ev[extra.index(x)], g)
            info = {}
            new.append(closed(br, seed, info))
            infos.append(info)
            evs.append(ev)
        keep = [i for i in range(len(extra)) if any(_reads(n.jaxpr, ev[i]) for n, ev in zip(new, evs))]
        if keep:
            new = [ClosedJaxpr(_with_invars(n.jaxpr, list(n.jaxpr.invars) + [ev[i] for i in keep]), n.consts)
                   for n, ev in zip(new, evs)]
            ops = list(ops) + [extra[i] for i in keep]
        if idx is None:
            nm = _FWD_CALLS[e.primitive.name]
            e = e.replace(invars=list(ops), params={**e.params, nm: new[0]})
        else:
            e = e.replace(invars=[idx] + list(ops), params=dict(e.params, branches=tuple(new)))
        _alias(e, [n.jaxpr for n in new], [i.get("al", {}) for i in infos], idx, list(ops), al, fw)
        return e

    def scan(e, stk):
        """a scan, DCE'd inside, with guarded aliases carried ACROSS a scan pair: the linearization of a scan stacks
        a cond's residual (an alias of a scan CONST X, every iteration's same value) as a per-iteration output
        ys[k], next to its guards' index variables, also stacked; the transposed scan slices them and reads the
        slice of ys[k] (cuda: a local array of length x the table).  Producer: record in stk the outputs that stack
        an alias of a const ('full': the body returns X itself, no guards).  Consumer: a scanned input in stk whose
        guards' stacks are scanned inputs of the same scan seeds its slice as an alias of a new const X (guards:
        the slices), and the scanned input goes when nothing reads it any more."""
        p = e.params
        body, (nc, nk) = p["jaxpr"], scan_counts(p)
        ops, bin_ = list(e.invars), list(body.jaxpr.invars)
        nx = len(ops) - nc - nk
        xs = {v: a for a, v in enumerate(ops[nc + nk:]) if not isinstance(v, Literal)}
        seed, moves = {}, []                  # moves: (scanned position a, X, its const variable in the body)
        for a, v in enumerate(ops[nc + nk:]):
            r = None if isinstance(v, Literal) else stk.get(v)
            s = bin_[nc + nk + a]
            if r is None or not GUARDED:
                continue
            x, g = r
            if not g:
                moves.append((a, x, s))       # every slice IS x: the slice variable becomes the const
            elif all(w in xs for w, _ in g):
                nv = type(s)(s.aval)
                seed[s] = (nv, frozenset((bin_[nc + nk + xs[w]], S) for w, S in g))
                moves.append((a, x, nv))
        info = {}
        body = closed(body, seed, info)
        bj = body.jaxpr
        if moves:
            drop = {a for a, _, v in moves if v is bin_[nc + nk + a] or not _reads(bj, bin_[nc + nk + a])}
            add = [(x, v) for a, x, v in moves if v is bin_[nc + nk + a] or _reads(bj, v)]
            keep = [a for a in range(nx) if a not in drop]
            bj = _with_invars(bj, [v for _, v in add] + list(bj.invars[:nc + nk])
                              + [bj.invars[nc + nk + a] for a in keep])
            body = ClosedJaxpr(bj, list(body.consts))
            ops = [x for x, _ in add] + ops[:nc + nk] + [ops[nc + nk + a] for a in keep]
            p = scan_reshaped(p, len(add), [a not in drop for a in range(nx)])
            nc += len(add)
        e = e.replace(invars=ops, params=dict(p, jaxpr=body))
        cin = {v: i for i, v in enumerate(bj.invars[:nc])}
        ys = {v: k for k, v in enumerate(bj.outvars[nk:]) if not isinstance(v, Literal)}
        bal = info.get("al", {})
        for v, o in zip(bj.outvars[nk:], e.outvars[nk:]):
            if isinstance(v, Literal) or is_dropvar(o):
                continue
            if v in cin:
                stk[o] = (ops[cin[v]], frozenset())
            elif v in bal and bal[v][0] in cin and all(w in ys and not is_dropvar(e.outvars[nk + ys[w]])
                                                       for w, _ in bal[v][1]):
                stk[o] = (ops[cin[bal[v][0]]], frozenset((e.outvars[nk + ys[w]], S) for w, S in bal[v][1]))
        return e
    return closed(cj)


GUARDED = True       # _dce's guarded aliases (tests/reverse.py turns them off as a NEGATIVE CONTROL: exact ones only)

# call-like equations whose sub-jaxpr maps its invars / outvars 1:1 onto the equation's (_dce forwards through them)
_FWD_CALLS = {"pjit": "jaxpr", "jit": "jaxpr", "closed_call": "call_jaxpr"}


def _enter(g, idx, b, pos, inv):
    """the guards g of an operand's alias inside branch b of a cond with index idx (None: a call), or None when they
    cannot hold there (a guard on idx without b) or cannot be expressed there (a guard variable it does not receive)"""
    out = set()
    for w, S in g:
        if idx is not None and w is idx:
            if b not in S:
                return None
        elif w in pos:
            out.add((inv[pos[w]], S))
        else:
            return None
    return frozenset(out)


def _alias(e, subs, als, idx, ops, al, fw):
    """record the aliases of the outputs of a cond (subs: its branches, idx: its index) or a call (subs: [its jaxpr],
    idx None) with operands ops.  A sub-jaxpr's output k is X if it returns its input r (X = operand ops[r]), or an
    alias (X, guards) of its own (als: X an input; each guard variable an input, or an index variable it also
    RETURNS, so the guard moves onto that output: lumen's nested conds).  When the branches that give such an X
    all give the SAME (X, guards), output k is an alias of X with those guards, plus (idx, those branches) when some
    branch gives something else -- whatever it returns (JAX's cond partial eval fills a residual slot a branch does
    not have with a zero, 0.11 with an uninitialised value): the guard excludes it.  No guard at all: exact (fw)."""
    maps = [({v: r for r, v in enumerate(j.invars)},
             {v: q for q, v in enumerate(j.outvars) if not isinstance(v, Literal)}) for j in subs]
    for k, o in enumerate(e.outvars):
        if is_dropvar(o):
            continue
        cand = {}
        for b, j in enumerate(subs):
            u = j.outvars[k]
            inv, outs = maps[b]
            r = None
            if isinstance(u, Literal):
                pass
            elif u in inv:
                r = (ops[inv[u]], frozenset())
            elif GUARDED and u in als[b] and als[b][u][0] in inv:
                x, g = als[b][u]
                gg = set()
                for w, S in g:
                    if w in inv and not isinstance(ops[inv[w]], Literal):
                        gg.add((ops[inv[w]], S))
                    elif w in outs and not is_dropvar(e.outvars[outs[w]]):
                        gg.add((e.outvars[outs[w]], S))
                    else:
                        gg = None
                        break
                r = None if gg is None else (ops[inv[x]], frozenset(gg))
            if r is not None and not isinstance(r[0], Literal) and r[0].aval == o.aval:
                cand.setdefault(r, []).append(b)
        if len(cand) != 1:
            continue
        (x, g), live = cand.popitem()
        if len(live) < len(subs):
            if not GUARDED or idx is None:
                continue
            if isinstance(idx, Literal):              # a static branch: it returns x or not
                if int(np.asarray(idx.val)) not in live:
                    continue
            else:
                g = g | {(idx, frozenset(live))}
        if g:
            al[o] = (x, g)
        else:
            fw[o] = x


def _reads(jaxpr, v):
    """does the jaxpr read its variable v (an equation operand or an output)?"""
    return any(v is u for u in jaxpr.outvars) or any(v is u for q in jaxpr.eqns for u in q.invars)


def _with_invars(jaxpr, invars):
    """jaxpr with new invars (the debug info's argument names follow them; a new one is unnamed)"""
    d = jaxpr.debug_info
    names = getattr(d, "arg_names", None)
    if names is not None and len(names) == len(jaxpr.invars):
        nm = dict(zip(jaxpr.invars, names))
        d = d._replace(arg_names=tuple(nm.get(v, "") for v in invars))
        return jaxpr.replace(invars=invars, debug_info=d)
    return jaxpr.replace(invars=invars)


# ------------------------------------------------------------------------------------------- table reads
_IOTA = {}           # shape -> iota table (bounded: cleared past 64 shapes)


def _iota(shape):
    k = tuple(shape)
    if k not in _IOTA:
        if len(_IOTA) >= 64:
            _IOTA.clear()
        _IOTA[k] = np.arange(int(np.prod(k, dtype=np.int64)), dtype=np.int32).reshape(k)
    return _IOTA[k]


# tlin_p: the LINEAR part of a table read.  (y', tok_dot') = tlin_p(tok_dot, flat): y' = tok_dot[flat] (the read of
# the table perturbation carried by the token), tok_dot' = tok_dot.  Its transpose is ONE emit into the token
# cotangent, threaded linearly: ct_tok_in = emit(ct_tok_out, flat, ct_y).  It only ever exists inside a
# linearization (JAX transposes it away), so no backend sees it.

tlin_p = Primitive("tallymap_tread_lin")
tlin_p.multiple_results = True


def _tlin_impl(tok, flat):
    S = tok.shape[-1]
    f = jnp.where((flat >= 0) & (flat < S), flat, 0)
    return [jnp.where((flat >= 0) & (flat < S), tok[f], jnp.zeros((), tok.dtype)), tok]


tlin_p.def_impl(_tlin_impl)
tlin_p.def_abstract_eval(lambda tok, flat: [_SA(flat.shape, tok.dtype), _SA(tok.shape, tok.dtype)])
_mlir.register_lowering(tlin_p, _mlir.lower_fun(_tlin_impl, multiple_results=True))


def _tlin_transpose(cts, tok, flat):
    cy, ctok = cts
    if type(ctok) is _jad.Zero:
        ctok = jnp.zeros(ctok.aval.shape, ctok.aval.dtype)          # never on the threaded chain
    if type(cy) is not _jad.Zero:
        ctok = emit_p.bind(ctok, flat, cy.astype(ctok.dtype))
    return [ctok, None]


_jad.primitive_transposes[tlin_p] = _tlin_transpose


_FWD = [0]


class forward_tangents:
    """while tracing a FORWARD-mode program (jvp_prog: jvp / lin of any program, e.g. the jvp of an adjoint in second
    order), a table read's token tangent contributes nothing: the primal token is a fresh zero tally that is only
    passed through (its cotangent receives the emits, never the token itself), so its tangent is identically zero
    and tlin_p -- meaningful only inside a linearization that is transposed (vjp_prog) -- is not emitted."""

    def __enter__(self):
        _FWD[0] += 1

    def __exit__(self, *a):
        _FWD[0] -= 1


def tread(eqn, tok, ins):
    """a selection equation (gather / dynamic_slice / slice) reading table ins[0]: returns (outs, tok').
    A custom_jvp: primal = the equation itself (and tok passes through), tangent = the read of the table tangent
    (dense uses only, symbolic zero otherwise) + tlin_p of the token tangent.  The flat indices read are the same
    equation applied to an iota table (out-of-range fill -> index -1 -> dropped by emit)."""
    p2 = dict(eqn.params)
    if "fill_value" in p2:
        p2["fill_value"] = -1
    iota = _iota(jnp.shape(ins[0]))

    @jax.custom_jvp
    def rd(tok, tab, *rest):
        return bind(eqn, [tab] + list(rest))[0], tok

    def rd_jvp(primals, tangents):
        tok, tab, *rest = primals
        dtok, dtab = tangents[0], tangents[1]
        y = bind(eqn, [tab] + list(rest))[0]
        if isinstance(dtok, SymbolicZero) or _FWD[0]:
            dy, dtok2 = jnp.zeros_like(y), (jnp.zeros_like(tok) if isinstance(dtok, SymbolicZero) else dtok)
        else:
            flat = eqn.primitive.bind(jnp.asarray(iota), *rest, **p2)
            dy, dtok2 = tlin_p.bind(dtok, flat)
        if not isinstance(dtab, SymbolicZero):
            dy = dy + bind(eqn, [dtab] + list(rest))[0]
        return (y, tok), (dy, dtok2)
    rd.defjvp(rd_jvp, symbolic_zeros=True)
    y, tok2 = rd(tok, *ins)
    return [y], tok2


# ------------------------------------------------------------------------------------------- the item VJP
def vjp_prog(p, pert_pi, pert_bc, opts=None):
    """ItemProgram of the item VJP: inputs [discard tallies][ct tallies of perturbed broadcast operands][discard table
    tokens] + [per-item operands, per-item result cotangents] + [broadcast operands, output cotangents]; outputs
    [same tallies] + [per-item operand cotangents] + [(the replay's truncation flag, bool: max_steps only)].
    The truncation flag is the adjoint's OWN (its replay runs the same capped loops as the forward): _vjp_call
    poisons the cotangents with it, so a gradient needs no forward launch."""
    if p.spawn is not None:          # (spawning programs go through the tree adjoint, _reverse_spawn.tree_vjp)
        raise NotImplementedError("tallymap: vjp_prog of a spawning program (internal error: use the tree adjoint)")
    o = rev_opts(opts)
    why = single_blocker(p)
    r = fold_post(p) if why is None else None
    if why is None and r is None:
        why = "a loop in the pre / post code, or key-typed results"
    record_reverse("single", dict(used=r is not None, why=why))      # (diagnostics()['reverse']['single'])
    pc_ = p
    if r is not None:                # T3: the adjoint retraces the folded program
        pc_, meta = r
        o = dataclasses.replace(o, single=True, probe=meta)
    sh = int(r is not None)          # (the folded program's probe operand follows the per-item operands)
    nT, nP, nB = p.nT, p.nP, p.nB
    ya = p.y_avals()
    tf = [p.out_tallies[j] for j in p.float_outs]        # (tally indices of the float sums)
    yf = p.float_ys
    ip = [i for i in range(nP) if pert_pi[i]]
    ib = [i for i in range(nB) if pert_bc[i]]
    av = p.in_avals()
    tav, pav, bav = av[:nT], av[nT:nT + nP], av[nT + nP:]
    size = lambda i: int(np.prod(bav[i].shape, dtype=np.int64))
    flat_aval = lambda i: jax.ShapeDtypeStruct((size(i),), bav[i].dtype)
    big = [i for i in ib if size(i) >= SPARSE_MIN]
    tables = {nT + nP + sh + i: k for k, i in enumerate(big)}
    dense = set()
    if big:                                   # trace-time pass: which tables have non-read (dense) uses
        dense = {big[k] for k in _mixed_use_tables(pc_.cj, o, nT, tables,
                                                   [_sds(a) for a in pc_.in_avals()] + [flat_aval(i) for i in big])}
    big = [i for i in big if i not in dense]  # a table with any other use is differentiated densely for ALL uses
    tables = {nT + nP + sh + i: k for k, i in enumerate(big)}
    dib = [i for i in ib if i not in big]
    fr = retrace(pc_.cj, rev=o, n_tally=nT, tables=tables)
    # what this adjoint is built from (tests and benchmarks read it: _diagnostics.REVERSE["build"]); its loops are
    # appended as the retrace below builds them
    record_reverse("build", dict(opts=o, sparse=[(i, size(i)) for i in big], dense=[(i, size(i)) for i in dib],
                                 loops=[]))

    def V(*a):
        t = list(a[:nT])
        k = nT
        tc = list(a[k:k + len(ib)])
        k += len(ib)
        tk = list(a[k:k + len(big)])
        k += len(big)
        pi, cy = list(a[k:k + nP]), list(a[k + nP:k + nP + len(yf)])
        k += nP + len(yf)
        bc, ct = list(a[k:k + nB]), list(a[k + nB:])

        def g(ps, bs, ks, *zz):
            pp, bb = list(pi), list(bc)
            for i, v in zip(ip, ps):
                pp[i] = v
            for i, v in zip(dib, bs):
                bb[i] = v
            return fr(*t, *pp, *zz, *bb, *ks)
        zz = [jnp.zeros((1,), jnp.float32)] if sh else []          # T3: the probe (fold_post)
        out, vjp = jax.vjp(g, [pi[i] for i in ip], [bc[i] for i in dib], tk, *zz)
        nout = len(out) - len(big)
        cts = []
        for j, x in enumerate(out[:nout]):
            if j < nT:          # (TX) discarded float tallies: zero cotangent (not float0)
                cts.append(ct[tf.index(j)] if j in tf else
                           jnp.zeros(x.shape, x.dtype) if isfloat(x.dtype) else np.zeros(x.shape, FLOAT0))
            else:
                q = j - nT
                cts.append(cy[yf.index(q)] if q in yf else np.zeros(x.shape, FLOAT0))
        cts += [tc[ib.index(i)] for i in big]
        dpi, dbc, dtk, *dz = vjp(cts)
        tc2 = []
        for q, i in enumerate(ib):
            c = dtk[big.index(i)] if i in big else tc[q]
            if i in dib:
                d = dbc[dib.index(i)]
                c = emit_p.bind(c, jnp.arange(d.size, dtype=jnp.int32), jnp.ravel(d).astype(c.dtype))
            tc2.append(c)
        tr = []
        if p.trunc is not None:  # the replay's truncation flag (T3: from the COUNT phase, through the probe)
            tr = [dz[0][0] > 0.5 if sh else jnp.asarray(out[nT + p.trunc], jnp.bool_)]
        return t + tc2 + tk + list(dpi) + tr
    avals = (tav + [flat_aval(i) for i in ib] + [flat_aval(i) for i in big] + pav + [ya[j] for j in yf] + bav
             + [jax.ShapeDtypeStruct(tuple(p.tallies[i].lead) + (p.tallies[i].S,), p.tallies[i].dtype) for i in tf])
    cj = _mk(V, [_sds(x) for x in avals])
    # dead code out, inside loop bodies and cond branches too: the transpose of a cond returns each tally operand's
    # pass-through cotangent as a cond output, unused but materialised per item by the kernel emitter (a tally-sized
    # local array: "too large" for an emit inside a lax.cond in a loop; tests/records.py "big tally"), on every path
    cj = _dce(cj)
    tl = (tuple(dataclasses.replace(s, kind="discard") for s in p.tallies)
          # a broadcast operand's cotangent sums one contribution per item (or per table read) into one bin: exact
          # (TSpec.exact), since float32 atomics drop each add's part below the bin's ulp, one-signed, in a different
          # order each run (lumen WCTE BSSkin, 524288 photons: -1.1e-3 against jvp)
          + tuple(TSpec(f"ct{i}", size(i), bav[i].dtype, exact=np.dtype(bav[i].dtype) == np.float32) for i in ib)
          + tuple(TSpec(f"tok{i}", size(i), bav[i].dtype, kind="discard") for i in big))
    check_slots(cj, tl, p.tag + "+vjp")             # the cotangent tallies are threaded linearly (or raise)
    return ItemProgram(cj, tl, nP + len(yf), nB + len(tf), len(ip) if p.trunc is not None else None, None,
                       p.tag + ("+fold" if sh else "") + "+vjp", where=p.where, nact=p.nact)


def _mixed_use_tables(cj, o, nT, tables, avals):
    """the trace-time pass of vjp_prog: the token indices (of `tables`) of the tables that also have uses other than
    reads, which need the dense cotangent for every use.  (tests/reverse.py patches it to return nothing as a
    NEGATIVE CONTROL: the mixed table's gradient must then be wrong.)"""
    rep = {}
    jax.make_jaxpr(retrace(cj, rev=o, n_tally=nT, tables=tables, report=rep))(*avals)
    return rep["dense"]


def check_slots(cj, tl, tag):
    """check_tallies with the program's SLOT LEGEND appended to a refusal: a reverse program's slots are the user's
    tallies, then one cotangent tally per perturbed broadcast operand, then one cotangent token per sparse table,
    which the user never wrote and cannot recognise from an index alone."""
    try:
        check_tallies(cj, [s.kind for s in tl], name=tag)
    except TallyError as e:
        legend = ", ".join(f"{k}={s.name}({s.kind},S={s.S})" for k, s in enumerate(tl))
        new = TallyError(f"{e}\n  the {len(tl)} tally slot(s) of {tag}, in order: {legend}")
        new.__dict__.update(e.__dict__)
        raise new from None
