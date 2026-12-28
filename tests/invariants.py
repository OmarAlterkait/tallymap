"""Invariants the library must keep whatever it does internally.  python tests/invariants.py
env: BACKENDS=xla,cuda  TEST_X64=1  ONLY=substr

docs: the consolidation plan's section 9 ("fundamental tests") -- the suite that makes removing internal paths safe.
Sections (cell name prefixes):
  [sched]  schedule invariance: schedule step/item (also through spawn), jax.vmap (lax.map), _primitive.LANES
           chunking under jacfwd (T = 1/16/17/33, MAX_LANES = 16), codegen.INPLACE, xla vs cuda, item order.
           BITWISE wherever the arithmetic is the same program (fixed-point and integer tallies, per-item results);
           a float tally is a sum whose ORDER the schedule decides, so it is held to the stated reassociation
           tolerance FT.
  [key]    cache-key soundness: programs that differ only in a closed-over array's values, a closed-over Python
           scalar, dtype, shape, an option, max_steps or table contents never share a compiled program (one process,
           one fresh TALLYMAP_CACHE).  NEGATIVE CONTROLS: the same pairs under a deliberately coarse key
           (jaxpr text only / the real keys' structural digest only / avals only) MUST be caught; the control cell
           PASSES when the stale reuse is detected.
  [tdep]   tangent-dependent control flow: a while loop whose trip count follows the tangent-carrying primal, and
           one whose predicate reads the tangent itself (a per-lane predicate under dual lanes).
  [size]   run-or-raise: per-item carries on a size ladder either run and match jax.vmap, or raise a tallymap
           error that names the size.
  [ad]     AD self-consistency without finite differences: <u, J v> by jvp == by vjp; jacfwd == jacrev; the
           gradient does not depend on rev_checkpoints.
  [trunc]  truncation (max_steps): flags, n_truncated, partial integer tallies, poisoned float tallies and per-item
           results agree between cuda, xla and the dense reference, with n_active and across cuda schedules.
  (Replay: gated by tests/reverse.py, cell "REPLAY GATE" with its NEGATIVE CONTROL (_reverse._shifted patched).  Not
  duplicated here.)

Each cell prints one line: PASS | RAISES-OK (an expected, clear error) | FAIL <why> | RAISE <exception> |
XFAIL <reason> (a KNOWN library defect, pinned: the cell fails the way the reason says) | XPASS (an XFAIL cell that
now passes: the defect is gone, remove the marker -- tests/run_all.py counts XPASS as a failure).  A cell that
has nothing to test on this JAX version prints SKIP and is not counted.
Summary: TOTAL n PASS k RAISES-OK m XFAIL x (then FAIL / RAISE / XPASS counts).
"""
import atexit
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# [key] one FRESH cubin cache for the whole suite: every kernel this process uses is compiled here, so a stale entry
# from another process cannot hide (or fake) a key collision.  Set before tallymap reads it (cache_dir() reads the
# environment at every compile).
_CACHE = tempfile.mkdtemp(prefix="tm_invariants_cache_", dir=os.environ.get("LSCRATCH") or None)
os.environ["TALLYMAP_CACHE"] = _CACHE
atexit.register(shutil.rmtree, _CACHE, True)
if os.environ.get("TEST_X64"):
    import jax
    jax.config.update("jax_enable_x64", True)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from ab_rule import assert_arms_differ, patched  # noqa: E402
from jax import lax  # noqa: E402

import tallymap as tm  # noqa: E402
from tallymap import _diagnostics as _D  # noqa: E402
from tallymap import _primitive as _P  # noqa: E402
from tallymap import reference  # noqa: E402
from tallymap.backends.kernel import codegen as _CG  # noqa: E402

if os.environ.get("TX_UNFUSED") == "1":                 # run_all --unfused: the two-node jvp design
    _P.FUSE_JVP = False
if os.environ.get("TX_T3") == "1":                      # run_all --t3: the single-loop adjoint wherever it applies
    from tallymap import _reverse as _R0
    _R0.SINGLE = "force"
jax.config.update("jax_default_matmul_precision", "highest")
X64 = bool(jax.config.jax_enable_x64)
F = jnp.float64 if X64 else jnp.float32
GPU = jax.default_backend() == "gpu"
BACKENDS = os.environ.get("BACKENDS", "xla,auto").split(",")
ONLY = os.environ.get("ONLY", "")
# fixed_point=True outputs: both backends, with or without jax_enable_x64 (the xla backend keeps int32 words without).
FIXED = {"xla": True, "auto": True}
# FT: a float tally is a SUM whose order the schedule decides (atomics on cuda, block / lane order on xla), so
# two schedules agree only up to reassociation.  The sums here have at most a few hundred positive terms of similar
# size: reassociation moves a bin by a few ulps of the bin, 1e-5 (f32) leaves 2 orders of margin, and a LOGIC error
# (an emit lost, doubled or landing in the wrong bin) moves a bin by >= one term / bin total ~ 1e-2.
FT = 1e-12 if X64 else 1e-5
print("jax", jax.__version__, jax.__file__, jax.devices(), "x64", X64, "tallymap", tm.__file__, "cache", _CACHE,
      flush=True)
RES = []
NB = 8


class Fail(Exception):
    pass


class Expected(Exception):
    """an expected, clear error (RAISES-OK)"""


class Skip(Exception):
    """the cell has nothing to test here: it is not counted"""


def case(name, backends=None, xfail=None):
    """xfail: {backend: reason}.  On that backend the cell is EXPECTED to fail with Fail (a known library defect,
    pinned with its hypothesis): it then prints XFAIL; if it passes it prints XPASS, which fails the run so that the
    marker is removed when the defect is fixed.  An unexpected exception stays RAISE."""
    def deco(fn):
        for b in (backends or BACKENDS):
            if b not in BACKENDS or (ONLY and ONLY not in name):
                continue
            xf = (xfail or {}).get(b)
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    r = fn(b)
                msg = "PASS" + (f" ({r})" if isinstance(r, str) and r else "")
                if xf:
                    msg = f"XPASS (marked XFAIL: {xf}) {msg}"
                ws = [str(x.message) for x in w if "tallymap" in str(x.message)]
                if ws:
                    msg += f" [warn: {ws[0][:90]}]"
            except Skip as e:
                print(f"{name:62s} {b:8s} SKIP ({e})  [not counted]", flush=True)
                continue
            except Expected as e:
                msg = f"RAISES-OK {e}" if not xf else f"XPASS (marked XFAIL: {xf}) raised as expected: {e}"
            except Fail as e:
                msg = f"XFAIL ({xf}) -- {e}" if xf else f"FAIL {e}"
            except Exception as e:
                msg = f"RAISE {type(e).__name__}: {str(e)[:300]}"
                traceback.print_exc()
            RES.append((name, b, msg))
            print(f"{name:62s} {b:8s} {msg}  [{time.perf_counter() - t0:.1f}s]", flush=True)
        return fn
    return deco


# ------------------------------------------------------------------------------------------- comparisons
def _leaves(x):
    return [np.asarray(v) for v in jax.tree_util.tree_leaves(x)]


def same(a, b, what):
    """BITWISE: every leaf identical (value and dtype; NaN in the same places)."""
    la, lb = _leaves(a), _leaves(b)
    if len(la) != len(lb):
        raise Fail(f"{what}: {len(la)} leaves vs {len(lb)}")
    for x, y in zip(la, lb):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise Fail(f"{what}: {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
        eq = np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y)
        if not eq:
            d = x != y if x.dtype.kind not in "fc" else ~((x == y) | (np.isnan(x) & np.isnan(y)))
            md = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))[d])) if d.any() else 0.0
            raise Fail(f"{what}: not bitwise ({int(d.sum())}/{x.size} differ, max |diff| {md:.3g})")
    return "bitwise"


def near(a, b, rtol, what, atol=0.0):
    """every leaf within rtol * max|b| + atol; NaN in the same places.  -> 'bitwise' or the max relative error."""
    la, lb = _leaves(a), _leaves(b)
    if len(la) != len(lb):
        raise Fail(f"{what}: {len(la)} leaves vs {len(lb)}")
    worst, bit = 0.0, True
    for x, y in zip(la, lb):
        if x.shape != y.shape:
            raise Fail(f"{what}: shape {x.shape} vs {y.shape}")
        x, y = x.astype(np.float64), y.astype(np.float64)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            raise Fail(f"{what}: NaN pattern differs ({int(np.isnan(x).sum())} vs {int(np.isnan(y).sum())} NaN)")
        m = ~np.isnan(y)
        if not m.any():
            continue
        err = float(np.max(np.abs(x[m] - y[m])))
        scale = float(np.max(np.abs(y[m])))
        bit = bit and err == 0
        if not err <= rtol * scale + atol:
            raise Fail(f"{what}: max err {err:.3g} > {rtol:.1e} * {scale:.3g} + {atol:.1e}")
        worst = max(worst, err / max(scale, 1e-300))
    return "bitwise" if bit else f"rel {worst:.1e}"


def split_res(r):
    """Result -> (float outputs, fixed-point / integer outputs, per-item float leaves, per-item int leaves, stats)"""
    fo = {k: v for k, v in r.outputs.items() if k == "Q"}
    xo = {k: v for k, v in r.outputs.items() if k != "Q"}
    pl = jax.tree_util.tree_leaves(r.per_item)
    pf = [v for v in pl if np.asarray(v).dtype.kind == "f"]
    pi = [v for v in pl if np.asarray(v).dtype.kind != "f"]
    return fo, xo, pf, pi, {k: np.asarray(v) for k, v in r.stats.items()}


def agree(A, B, what, per_item="bitwise", pi_tol=None):
    """two Results of the same item program under different internal choices.  Exact and integer tallies, integer
    per-item results, truncation flags and stats: bitwise.  Float tallies: FT.  Float per-item results: bitwise
    (per_item='bitwise': the same per-item arithmetic) or within pi_tol (another compiler)."""
    fa, xa, pfa, pia, sa = split_res(A)
    fb, xb, pfb, pib, sb = split_res(B)
    same(xa, xb, f"{what} fixed-point/int tallies")
    same(pia, pib, f"{what} per-item int")
    same(A.truncated, B.truncated, f"{what} truncated flags")
    for k in sa:
        if not np.array_equal(sa[k], sb[k]):
            raise Fail(f"{what} stats[{k}] {sa[k]} vs {sb[k]}")
    m = [near(fa, fb, FT, f"{what} float tally")]
    m.append(same(pfa, pfb, f"{what} per-item float") if per_item == "bitwise" else
             near(pfa, pfb, pi_tol, f"{what} per-item float"))
    return f"Q {m[0]}, per-item {m[1]}"


def bits(key, k):
    return jax.random.bits(jax.random.fold_in(key, k))


# Per-item TANGENTS of a laned program vs the single-column jvp.  cuda: each lane executes the same emitted scalar
# arithmetic as the one-column kernel (no FMA contraction, -fmad=false) -> bitwise.  xla: the laned program is a
# different XLA program (jax.vmap of the item), and XLA:CPU is free to vectorise / fuse it differently (MEASURED,
# JAX 0.11.2 CPU: 11/37 per-item tangents differ by <= 1.5e-8 for T=1; JAX 0.5.3: bitwise) -> a few ulps.
PI_LANE_TOL = 1e-13 if X64 else 1e-6


def lanes_same(b, a, ref, what):
    return same(a, ref, what) if b == "auto" else near(a, ref, PI_LANE_TOL, what)


def kernel_hashes():
    return [k["hash"] for k in _D.KERNELS]


# =================================================================================================== [sched]
# A divergent walk: the trip count is decided by the item's RNG bits (integer-exact, so every backend takes the same
# path), a table read per step, emits into a float tally Q, an integer tally C and (where supported) a fixed-point tally
# E, a per-item array h updated in place every step (the codegen.INPLACE path), and per-item results (w, k, h).  The
# emitted weights use only IEEE +, * (no div / sqrt / transcendental), so cuda_math does not enter and the fixed-point
# tally can be compared bitwise across compilers.
N1 = 37
XS = jnp.linspace(0.5, 1.5, N1).astype(F)
KEYS = jax.random.split(jax.random.PRNGKey(0), N1)
TAB = (0.5 + 0.25 * jnp.arange(NB)).astype(F)
AX1 = (0, 0, None, None)


def mk_walk(fixed_point):
    def item(t, x, key, tab, th):
        P = th.shape[0]

        def body(c):
            k, w, h, t = c
            i = (bits(key, k) % NB).astype(jnp.int32)
            v = w * tab[i] * th[k % P]
            t = t.add("Q", i, v).add("C", i, 1)
            if fixed_point:
                t = t.add("E", i, v)
            # two dynamic_update_slices: the first copies the loop carry (a carry is never mutated), the second
            # updates that fresh copy IN PLACE -- the path codegen.INPLACE = False switches off
            j = i % 4
            h = lax.dynamic_update_index_in_dim(h, h[j] + v, j, 0)
            h = lax.dynamic_update_index_in_dim(h, h[(j + 1) % 4] * 0.5, (j + 1) % 4, 0)
            return k + 1, w * (0.75 + 0.05 * th[(k + 1) % P]), h, t
        k, w, h, t = lax.while_loop(lambda c: (bits(key, c[0] + 1000) % 5 != 0) | (c[0] == 0), body,
                                    (jnp.int32(0), x, jnp.zeros((4,), x.dtype), t))
        return t, (w, k, h)
    return item


def outs1(b, fixed_point=True):
    o = {"Q": tm.Sum((NB,), F), "C": tm.Sum((NB,), jnp.int32)}
    if fixed_point and FIXED[b]:
        o["E"] = tm.Sum((NB,), F, fixed_point=True, scale=2.0 ** 20)
    return o


def walk_fn(b, fixed_point=True, **opts):
    o = outs1(b, fixed_point)
    return tm.vmap(mk_walk("E" in o), outputs=o, in_axes=AX1, backend=b, **opts)


def th_of(T):
    return (0.9 + 0.01 * jnp.arange(T)).astype(F)


@case("[sched] trip counts are divergent (instrument)")
def _(b):
    r = walk_fn(b)(XS, KEYS, TAB, th_of(3))
    k = np.asarray(r.per_item[1])
    if len(set(k.tolist())) < 4:
        raise Fail(f"instrument: trip counts {sorted(set(k.tolist()))} are not divergent enough")
    return f"trip counts {k.min()}..{k.max()} ({len(set(k.tolist()))} distinct); fixed-point tally {'E' in r.outputs}"


@case("[sched] schedule step == item (cuda)", ["auto"])
def _(b):
    fs, fi = walk_fn(b, schedule="step"), walk_fn(b, schedule="item")
    th = th_of(3)
    assert_arms_differ(lambda t: fs(XS, KEYS, TAB, t).outputs["Q"], lambda t: fi(XS, KEYS, TAB, t).outputs["Q"],
                          th)
    # the same per-item arithmetic in both kernels: per-item results bitwise; Q's atomics order differs: FT
    return agree(fs(XS, KEYS, TAB, th), fi(XS, KEYS, TAB, th), "step vs item")


def zero_step_item(n_arr):
    """zero-step items (2 of 5), unequal lengths, and a loop carry of n_arr floats (in place)"""
    def item(t, x, key):
        n = jnp.where(bits(key, 0) % 5 < 2, 0, bits(key, 1) % 17).astype(jnp.int32)

        def body(c):
            k, h, t = c
            return k + 1, h.at[k % n_arr].add(x), t.add("C", (bits(key, k + 2) % NB).astype(jnp.int32), 1)
        k, h, t = lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), jnp.zeros((n_arr,), x.dtype), t))
        return t, (k, h.sum())
    return item


@case("[sched] step == item: zero-step items, n_active, array carries (cuda)", ["auto"])
def _(b):
    n = 5000
    xs, keys = jnp.linspace(0.5, 1.5, n).astype(F), jax.random.split(jax.random.PRNGKey(4), n)
    for a in (8, 128):
        for na in (0, 1, 1234, n):
            R = {}
            for s in ("step", "item"):
                f = tm.vmap(zero_step_item(a), outputs={"C": tm.Sum((NB,), jnp.int32)}, backend=b, schedule=s)
                R[s] = jax.jit(lambda m, f=f: f(xs, keys, n_active=m))(jnp.int32(na))
            agree(R["step"], R["item"], f"carry {a}, n_active {na}")
            if na == n and not bool((np.asarray(R["step"].per_item[0]) == 0).any()):
                raise Fail("instrument: no zero-step item")
    return "carries of 8 and 128 floats, n_active 0 / 1 / 1234 / all"


@case("[sched] the generated step kernel has the warp's wait, the item kernel has not (cuda; text only)", ["auto"])
def _(b):
    if not GPU:
        return "GPU only"
    for s in ("step", "item"):
        _D.KERNELS.clear()
        f = tm.vmap(zero_step_item(8), outputs={"C": tm.Sum((NB,), jnp.int32)}, backend=b, schedule=s)
        jax.block_until_ready(f(XS, KEYS))
        src = open(list(_D.KERNELS)[-1]["source"]).read()
        if (s == "step") != ("__all_sync(sj_warp, ready || out)" in src):
            raise Fail(f"schedule {s}: the warp's wait is {'missing' if s == 'step' else 'present'}")
    return "step: present; item: absent"


def pool_item(n_arr, keyed):
    """zero-step items, unequal lengths, a carry of every width (bool, 8 / 16 / 32-bit, a key, n_arr floats) and a value
    that outlives the loop's start; exact sums, integer sums and records"""
    def item(t, x, key, tab):
        n = jnp.where(bits(key, 0) % 5 < 2, 0, bits(key, 1) % 17).astype(jnp.int32)
        late = x * tab[bits(key, 2) % NB]                               # (read after the loop only)

        def body(c):
            k, odd, small, short, g, kk, h, t = c
            u = bits(kk, k)
            g = (u % 5000).astype(jnp.int32)                            # (more groups than the pool keeps apart)
            v = x * tab[u % NB] * jnp.where(odd, 0.5, 1.25).astype(x.dtype)
            t = t.add("E", (u % NB).astype(jnp.int32), v).add("C", (u % NB).astype(jnp.int32), 1)
            t = t.append("r", {"v": v, "k": k, "s": small.astype(jnp.int32) + short}, when=u % 3 == 0)
            return (k + 1, ~odd, (small + u.astype(jnp.uint8)).astype(jnp.uint8), (short - k).astype(jnp.int16),
                    tm.group_key(g) if keyed else g, jax.random.fold_in(kk, 7), h.at[k % n_arr].add(v), t)
        k, odd, small, short, g, kk, h, t = lax.while_loop(
            lambda c: c[0] < n, body, (jnp.int32(0), bits(key, 3) % 2 == 0, jnp.uint8(250), jnp.int16(3), jnp.int32(0),
                                       key, jnp.zeros((n_arr,), x.dtype), t))
        return t, (h.sum() + late, (k, odd, small, short, g, kk))
    return item


_KERNEL = sys.modules["tallymap.backends.kernel.kernel"]     # (the package's own name `kernel` is a function)


@case("[sched] pool == step BITWISE: more items than slots, n_active, max_steps, records, value / jvp / grad", ["auto"])
def _(b):
    n = 5000
    xs, keys = jnp.linspace(0.5, 1.5, n).astype(F), jax.random.split(jax.random.PRNGKey(4), n)
    o = {"E": tm.Sum((NB,), F, fixed_point=True), "C": tm.Sum((NB,), jnp.int32),
         "r": tm.Records({"v": F, "k": jnp.int32, "s": jnp.int32}, capacity=1 << 15)}
    loss = lambda r: jnp.sum(r.outputs["E"] * TAB) + jnp.sum(r.outputs["r"]["v"]) + jnp.sum(r.per_item[0])
    for a, keyed, cap, slots in ((3, True, None, 512), (40, True, None, 100), (3, False, None, 512), (3, True, 9, 512),
                                 (3, True, None, 1 << 20)):
        R = {}
        for s in ("step", "pool"):
            with patched(_KERNEL, POOL_SLOTS=slots):
                _D.KERNELS.clear()
                f = tm.vmap(pool_item(a, keyed), outputs=o, in_axes=(0, 0, None), backend=b, schedule=s, max_steps=cap)
                R[s] = [jax.jit(lambda m, f=f: f(xs, keys, TAB, n_active=m))(jnp.int32(m)) for m in (0, 1, 1234, n)]
                R[s].append(jax.jit(lambda x, f=f: jax.jvp(lambda q: loss(f(q, keys, TAB)), (x,), (x,)))(xs))
                ran = {k["schedule"] for k in _D.KERNELS}
                if cap is None:
                    R[s].append(jax.jit(jax.grad(lambda x, f=f: loss(f(x, keys, TAB))))(xs))
                    adj = {k["schedule"] for k in _D.KERNELS if "vjp" in k["tag"]}
                    if "pool" in adj or not adj:
                        raise Fail(f"the adjoint ran {adj}")
            if ran != {s if GPU else "step"}:
                raise Fail(f"instrument: schedule {s} ran {ran}")
        what = f"carry {a}, keyed {keyed}, max_steps {cap}, slots {slots}"
        same(R["pool"], R["step"], what)
        r = R["step"][3]
        if not bool((np.asarray(r.per_item[1][0]) == 0).any()) or int(r.stats["appended"]["r"]) < n:
            raise Fail(f"instrument: {what}: no zero-step item, or too few records")
    return "5 programs, n_active 0 / 1 / 1234 / all"


@case("[sched] pool: with spawn it raises; group_key wants an integer scalar; call_memory states the pool")
def _(b):
    for f, err, say in (
            (lambda: tm.vmap(lambda t, x: t, outputs={"Q": tm.Sum((NB,), F)}, spawn=tm.Queue(8), backend=b,
                             schedule="pool"), ValueError, "spawn"),
            (lambda: tm.group_key(jnp.float32(1.0)), TypeError, "integer scalar"),
            (lambda: tm.group_key(jnp.zeros(3, jnp.int32)), TypeError, "integer scalar")):
        try:
            f()
        except err as e:
            if say not in str(e):
                raise Fail(f"wrong message: {e}") from None
        else:
            raise Fail(f"{say}: did not raise")
    o = [tm.Sum((NB,), F)]
    for plat, want in (("gpu", _KERNEL.POOL_BYTES if b == "auto" else 0), ("cpu", 0)):
        d = tm.call_memory(o, b, platform=plat, schedule="pool") - tm.call_memory(o, b, platform=plat)
        if d != want:
            raise Fail(f"call_memory on {plat}: the pool adds {d}, want {want}")
    f = tm.vmap(lambda t, x: t.add("Q", tm.group_key(x), 1.0), outputs={"Q": tm.Sum((NB,), F)}, backend=b)
    if np.asarray(f(jnp.arange(NB)).outputs["Q"]).tolist() != [1.0] * NB:
        raise Fail("group_key is not the identity")
    slots = sys.modules["tallymap.backends.kernel"].pool_slots
    m = slots(10 ** 7, 10 ** 6)                              # (1 MB per slot: what fits, a power of two)
    if slots(37, 200) != 37 or m & (m - 1) or not 0 < m * 10 ** 6 <= _KERNEL.POOL_BYTES or slots(9, 1 << 40) != 1:
        raise Fail(f"slots: {slots(37, 200)}, {m}, {slots(9, 1 << 40)}")
    if b != "auto" or not GPU:
        return "no pool here"
    n = 1 << 21
    mem = {}
    for s in ("step", "pool"):                               # (the compiled call's temporaries: the pool is among them)
        g = tm.vmap(zero_step_item(40), outputs={"C": tm.Sum((NB,), jnp.int32)}, schedule=s)
        a = jax.ShapeDtypeStruct((n,), F), jax.ShapeDtypeStruct((n, 2), jnp.uint32)
        mem[s] = jax.jit(g).lower(*a).compile().memory_analysis().temp_size_in_bytes
    more = mem["pool"] - mem["step"]
    if not 0 < more <= _KERNEL.POOL_BYTES + (1 << 20):
        raise Fail(f"the pool holds {more} bytes, stated {_KERNEL.POOL_BYTES}")
    return f"the pool holds {more} bytes, stated {_KERNEL.POOL_BYTES}"


@case("[sched] the step schedule's time for a 16 / 64 / 256 / 512 float carry, 32 steps: in place, not rebuilt (cuda)",
      ["auto"])
def _(b):
    if not GPU:
        return "GPU only"
    # 2080 Ti, ms: 0.6 / 0.6 / 1.5 / 2.6; with the refills as a nested loop 0.6 / 8.5 / 38 / 321
    n, ms = 1 << 18, {}
    xs = jnp.linspace(0.5, 1.5, n).astype(F)
    for m in (16, 64, 256, 512):
        def item(x, m=m):
            return lax.while_loop(lambda c: c[0] < 32, lambda c: (c[0] + 1, c[1].at[c[0] % m].add(x * c[0])),
                                  (jnp.int32(0), jnp.zeros((m,), F)))[1].sum()
        f = jax.jit(tm.vmap(lambda t, x, item=item: (t, item(x)), outputs={}, backend=b, schedule="step"))
        jax.block_until_ready(f(xs))
        ts = []
        for _ in range(9):
            t0 = time.perf_counter()
            jax.block_until_ready(f(xs))
            ts.append(time.perf_counter() - t0)
        ms[m] = 1e3 * min(ts)
    if ms[64] > 5 * ms[16] or ms[512] > 20 * ms[16]:
        raise Fail(f"ms {ms}")
    return "ms " + ", ".join(f"{m}: {v:.2f}" for m, v in ms.items())


def two_loops(t, x, key, tab, th):
    """an item with TWO top-level while loops: the step schedule cannot split it"""
    k, t = lax.while_loop(lambda c: c[0] < 3, lambda c: (c[0] + 1, c[1].add("Q", c[0] % NB, x)), (jnp.int32(0), t))
    k, t = lax.while_loop(lambda c: c[0] < 5, lambda c: (c[0] + 1, c[1].add("C", c[0] % NB, 1)), (k, t))
    return t, k


@case("[sched] schedule='step' on an item it cannot split raises, naming why; a bad value raises")
def _(b):
    try:
        tm.vmap(mk_walk(False), outputs=outs1(b, False), in_axes=AX1, backend=b, schedule="steps")
    except ValueError as e:
        if "'item', 'step' or 'pool'" not in str(e):
            raise Fail(f"bad schedule value: {e}") from None
    else:
        raise Fail("schedule='steps' was accepted")
    f = tm.vmap(two_loops, outputs=outs1(b, False), in_axes=AX1, backend=b, schedule="step")
    if b != "auto":
        jax.block_until_ready(f(XS, KEYS, TAB, th_of(3)))                      # xla has no schedules
        return "xla ignores schedule"
    try:
        jax.block_until_ready(f(XS, KEYS, TAB, th_of(3)))
    except tm.UnsupportedError as e:
        if "2 top-level while loops" not in str(e) or "exactly one" not in str(e):
            raise Fail(f"the refusal does not say why: {e}") from None
        jax.block_until_ready(tm.vmap(two_loops, outputs=outs1(b, False), in_axes=AX1, backend=b)(
            XS, KEYS, TAB, th_of(3)))                                          # the default (item) runs it
        raise Expected(str(e)[:160]) from None
    raise Fail("schedule='step' ran an item with two top-level while loops")


def spawn_walk(t, g, x):
    """a divergent walk with one top-level while loop that spawns a child (generation g + 1) while g < 3"""
    def body(c):
        k, w, t = c
        return k + 1, w * 0.75, t.add("Q", k % NB, w).add("C", k % NB, 1)
    n = 2 + g + (x > 1.0).astype(jnp.int32)
    k, w, t = lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), x, t))
    return t.spawn((g + 1, w), when=g < 3), k


@case("[sched] schedule step == item through spawn; kernels record the schedule that ran (cuda)", ["auto"])
def _(b):
    o = {"Q": tm.Sum((NB,), F), "C": tm.Sum((NB,), jnp.int32)}
    G = jnp.zeros((N1,), jnp.int32)
    res, ran = {}, {}
    for s in ("step", "item"):
        _D.KERNELS.clear()
        res[s] = tm.vmap(spawn_walk, outputs=o, spawn=tm.Queue(1024), backend=b, schedule=s)(G, XS)
        ran[s] = {k["schedule"] for k in _D.KERNELS}
    if ran != {"step": {"step"}, "item": {"item"}}:
        raise Fail(f"instrument: the schedules that ran {ran}")
    if int(res["step"].stats["spawned"]) != 3 * N1:
        raise Fail(f"spawned {int(res['step'].stats['spawned'])}, want {3 * N1}")
    return agree(res["step"], res["item"], "step vs item through spawn") + f"; schedules {ran}"


@case("[sched] codegen.INPLACE on == off (cuda)", ["auto"])
def _(b):
    f = walk_fn(b)
    th = th_of(3)
    g = lambda t: f(XS, KEYS, TAB, t).per_item[2]
    assert_arms_differ(g, g, th, patch_b=(_CG, dict(INPLACE=False)))
    A = f(XS, KEYS, TAB, th)
    with patched(_CG, INPLACE=False):
        B = f(XS, KEYS, TAB, th)
    return agree(A, B, "inplace on vs off")


@case("[sched] xla == cuda (fixed-point/int bitwise, float to tol)", ["auto"])
def _(b):
    th = th_of(3)
    A = walk_fn("auto")(XS, KEYS, TAB, th)
    B = walk_fn("xla")(XS, KEYS, TAB, th)
    # Two compilers (NVRTC vs XLA:GPU).  The item uses only IEEE +, * without contraction (cuda: -fmad=false), so the
    # per-item floats are expected to agree to the last bit; held to 1e-6 rather than bitwise because XLA is free to
    # pick its own (exactly rounded, but differently associated) evaluation of a fused expression.
    m = agree(A, B, "cuda vs xla", per_item="tol", pi_tol=1e-12 if X64 else 1e-6)
    return m + "; fixed-point E bitwise"


@case("[sched] permuted items: fixed-point/int tallies bitwise, per-item permuted bitwise")
def _(b):
    perm = np.random.default_rng(1).permutation(N1)
    f = walk_fn(b)
    th = th_of(3)
    A = f(XS, KEYS, TAB, th)
    B = f(XS[perm], KEYS[perm], TAB, th)
    Ap = A._replace(per_item=jax.tree_util.tree_map(lambda v: v[perm], A.per_item), truncated=A.truncated[perm])
    m = agree(Ap, B, "permuted")
    return m + ("; fixed-point E bitwise" if "E" in A.outputs else "; (no fixed-point tally: xla without x64)")


@case("[sched] jax.vmap of tm.vmap (lax.map, one launch per member): every member == its unbatched call")
def _(b):
    ths = jnp.stack([th_of(3) * s for s in (1.0, 1.1, 0.95)])
    fo = walk_fn(b)
    jx = str(jax.make_jaxpr(jax.vmap(lambda th: fo(XS, KEYS, TAB, th)))(ths))
    if "tallymap" not in jx or "dual_lanes" in jx:
        raise Fail("instrument: the batched call is not a plain (lax.map) tallymap call")
    A = jax.jit(jax.vmap(lambda th: fo(XS, KEYS, TAB, th)))(ths)
    for j in range(ths.shape[0]):
        # (xla: the member runs inside lax.map's loop, a different XLA program: per-item floats within a few ulps)
        m = agree(jax.tree_util.tree_map(lambda v: v[j], A), fo(XS, KEYS, TAB, ths[j]), f"member {j} vs unbatched",
                  per_item="bitwise" if b == "auto" else "tol", pi_tol=PI_LANE_TOL)
    return f"{ths.shape[0]} members == their unbatched calls; last: {m}"


LANE_VARIANTS = [("auto", "auto"), ("off", "off"), ("chunk4", 4), ("chunk16", 16), ("force", "force")]   # LANES


def _chunk(b, T, mode):
    """the dual-lane width _primitive._dual_lanes picks under _primitive.LANES = mode (None: no lanes)"""
    if mode == "off":
        return None
    if isinstance(mode, int):
        return _P._balanced(T, min(T, mode))
    if mode == "auto" and b == "auto":
        return _P._balanced(T, min(T, _P.MAX_LANES))
    return _P._balanced(T, T)


for T in (1, 16, 17, 33):
    @case(f"[sched] jacfwd T={T}: every lane chunking == stacked jvp columns")
    def _(b, T=T):
        th0 = th_of(T)
        ref = None
        msgs = []
        f = walk_fn(b)

        def g(th):
            r = f(XS, KEYS, TAB, th)
            return {k: v for k, v in r.outputs.items() if k != "C"}, (r.per_item[0], r.per_item[2])
        for name, mode in LANE_VARIANTS:
            want = _chunk(b, T, mode)
            with patched(_P, LANES=mode):
                got = set(int(x) for x in re.findall(r"dual_lanes(\d+)", str(jax.make_jaxpr(jax.jacfwd(g))(th0))))
                J = jax.jit(jax.jacfwd(g))(th0)
            if got != ({want} if want else set()):
                raise Fail(f"instrument: {name} built dual lanes {sorted(got)}, expected {want}")
            if ref is None:      # the meaning: column j of the Jacobian is jax.jvp along e_j (one launch each)
                jv = jax.jit(lambda th, v, g=g: jax.jvp(g, (th,), (v,))[1])
                cols = [jv(th0, jnp.zeros((T,), F).at[j].set(1)) for j in range(T)]
                ref = jax.tree_util.tree_map(lambda *c: jnp.stack(c, -1), *cols)
            o, (w, h) = J
            ro, (rw, rh) = ref
            if "E" in o:          # the fixed-point tangent tally: integer accumulation, order-free -> bitwise
                same(o["E"], ro["E"], f"{name} fixed-point tangent tally")
            mq = near(o["Q"], ro["Q"], FT, f"{name} Q tangent")
            # the per-item tangents: each lane runs the same tangent arithmetic as the single-column jvp
            mp = lanes_same(b, (w, h), (rw, rh), f"{name} per-item tangents")
            msgs.append(f"{name}[{want or '-'}] Q {mq}, per-item {mp}")
        return "; ".join(msgs)


# =================================================================================================== [key]
NK = 64
XK = jnp.linspace(0.5, 1.5, NK).astype(F)


def _np(x):
    return np.asarray(x)


class Pair:
    """two programs that must NOT share a compiled kernel / eager-cache entry.  a, b: () -> Result;
    ok_a, ok_b: Result -> None (raise Fail when the result is not what the math says); differ: (ra, rb) -> bool,
    the instrument that the two results really differ (else the pair is void).  safe: the two programs have the same
    operand avals and tally layout, so a coarse key may reuse a kernel without reading out of bounds (only these
    run under the negative controls)."""

    def __init__(self, name, a, b, ok_a, ok_b, differ, safe=True, cuda_only=False):
        self.name, self.a, self.b, self.ok_a, self.ok_b, self.differ = name, a, b, ok_a, ok_b, differ
        self.safe, self.cuda_only = safe, cuda_only


def _check(cond, msg):
    if not cond:
        raise Fail(msg)


def make_pairs(b):
    P = []
    Q = {"Q": tm.Sum((NB,), F)}

    # 1. a closed-over constant array: same shape / dtype, different VALUES
    def mk_c(cv):
        C = jnp.asarray(cv, F)

        def item(t, x):
            return t.add("Q", jnp.arange(3), x * C), x * C[2]
        return tm.vmap(item, outputs=Q, backend=b)
    fa, fb = mk_c([1.0, 2.0, 3.0]), mk_c([1.0, 2.0, 5.0])

    def ok_c(c2):
        def ok(r):
            same(r.per_item, (_np(XK) * np.asarray(c2, _np(XK).dtype)).astype(_np(XK).dtype), "per-item x*C[2]")
            near(r.outputs["Q"][2], np.sum(_np(XK).astype(np.float64)) * c2, 1e-5, "Q[2]")
        return ok
    P.append(Pair("closed-over array values", lambda: fa(XK), lambda: fb(XK), ok_c(3.0), ok_c(5.0),
                  lambda ra, rb: not np.array_equal(_np(ra.per_item), _np(rb.per_item))))

    # 2. a closed-over Python scalar, ONE ulp apart in the item's dtype
    sa = 0.1
    sb = float(np.nextafter(np.asarray(0.1, F), np.asarray(1.0, F)))

    def mk_s(s):
        def item(t, x):
            y = x * s
            return t.add("Q", 0, y), y
        return tm.vmap(item, outputs=Q, backend=b)
    ga, gb = mk_s(sa), mk_s(sb)

    def ok_s(s):
        def ok(r):
            same(r.per_item, _np(XK) * np.asarray(s, _np(XK).dtype), f"per-item x*{s!r}")
        return ok
    P.append(Pair("closed-over Python scalar (1 ulp apart)", lambda: ga(XK), lambda: gb(XK), ok_s(sa), ok_s(sb),
                  lambda ra, rb: not np.array_equal(_np(ra.per_item), _np(rb.per_item))))

    # 3. dtype: the SAME Python function on float vs int per-item inputs
    def item_d(t, x):
        y = x * 3
        return t.add("Q", 0, y.astype(F)), y
    hd = tm.vmap(item_d, outputs=Q, backend=b)
    xi = jnp.arange(NK, dtype=jnp.int32)
    P.append(Pair("dtype (float vs int32 input)", lambda: hd(XK), lambda: hd(xi),
                  lambda r: same(r.per_item, _np(XK) * np.asarray(3, _np(XK).dtype), "float per-item"),
                  lambda r: same(r.per_item, np.arange(NK, dtype=np.int32) * 3, "int per-item"),
                  lambda ra, rb: _np(ra.per_item).dtype != _np(rb.per_item).dtype, safe=False))

    # 4. shape: the SAME Python function on per-item (2,) vs (3,) inputs
    def item_sh(t, x):
        return t.add("Q", jnp.arange(x.shape[0]), x), x * 2
    hs = tm.vmap(item_sh, outputs=Q, backend=b)
    x2 = jnp.stack([XK * (j + 1) for j in range(2)], 1)
    x3 = jnp.stack([XK * (j + 1) for j in range(3)], 1)

    def ok_sh(x):
        def ok(r):
            same(r.per_item, _np(x) * np.asarray(2, _np(x).dtype), "per-item x*2")
            q = _np(r.outputs["Q"])
            near(q[:x.shape[1]], _np(x).astype(np.float64).sum(0), 1e-5, "Q")
            _check(not q[x.shape[1]:].any(), "Q beyond the per-item length is not zero")
        return ok
    P.append(Pair("shape (per-item (2,) vs (3,))", lambda: hs(x2), lambda: hs(x3), ok_sh(x2), ok_sh(x3),
                  lambda ra, rb: _np(ra.per_item).shape != _np(rb.per_item).shape, safe=False))

    # 5. an option: cuda_math approx vs ieee (f32 div / sqrt; cuda only: the host target is IEEE whatever the option).
    #    ieee must be correctly rounded (numpy f32); approx must differ from it somewhere (else the pair is void)
    #    but stay within a few ulps.
    if b == "auto" and GPU:
        rng = np.random.default_rng(5)
        a32 = jnp.asarray(rng.uniform(0.1, 10.0, 4096), jnp.float32)
        c32 = jnp.asarray(rng.uniform(0.1, 10.0, 4096), jnp.float32)

        def item_m(t, a, c):
            y = a / c
            return t.add("Q", 0, y.astype(F)), (y, jnp.sqrt(a))
        mk_m = lambda m: tm.vmap(item_m, outputs=Q, backend=b, cuda_math=m)
        ma, mb = mk_m("approx"), mk_m("ieee")
        na, nc = _np(a32), _np(c32)

        def ok_ieee(r):
            same(r.per_item, (na / nc, np.sqrt(na)), "ieee per-item vs numpy f32 (correctly rounded)")

        def ok_approx(r):
            y, z = (_np(v) for v in r.per_item)
            ulp = lambda v, w: np.max(np.abs(v.view(np.int32).astype(np.int64) - w.view(np.int32).astype(np.int64)))
            u = max(ulp(y, na / nc), ulp(z, np.sqrt(na)))
            _check(u <= 4, f"approx div/sqrt {u} ulps from correctly rounded")
            _check(u > 0, "instrument: approx is bitwise the correctly rounded result here (pair void)")
        P.append(Pair("option cuda_math approx vs ieee", lambda: ma(a32, c32), lambda: mb(a32, c32), ok_approx,
                      ok_ieee, lambda ra, rb: True, cuda_only=True))

    # 6. max_steps: 8 truncates every item (trip count 10..14), 64 truncates none
    idx = jnp.arange(NK, dtype=jnp.int32)
    L = 10 + np.arange(NK) % 5

    def item_t(t, x, i):
        def body(c):
            k, w, t = c
            return k + 1, w * 0.5 + x, t.add("Q", k % NB, w).add("C", 0, 1)
        k, w, t = lax.while_loop(lambda c: c[0] < 10 + i % 5, body, (jnp.int32(0), x, t))
        return t, k
    QC = {"Q": tm.Sum((NB,), F), "C": tm.Sum((1,), jnp.int32)}
    ta = tm.vmap(item_t, outputs=QC, backend=b, max_steps=8)
    tb = tm.vmap(item_t, outputs=QC, backend=b, max_steps=64)

    def ok_ta(r):
        _check(bool(np.all(_np(r.truncated))) and int(r.stats["n_truncated"]) == NK, "max_steps=8: not all truncated")
        same(r.per_item, np.full(NK, 8, np.int32), "max_steps=8 trip counts")
        _check(int(_np(r.outputs["C"])[0]) == 8 * NK, "max_steps=8 partial integer tally")
        _check(bool(np.all(np.isnan(_np(r.outputs["Q"])))), "max_steps=8: float tally not poisoned")

    def ok_tb(r):
        _check(not np.any(_np(r.truncated)) and int(r.stats["n_truncated"]) == 0, "max_steps=64 truncated an item")
        same(r.per_item, L.astype(np.int32), "max_steps=64 trip counts")
        _check(int(_np(r.outputs["C"])[0]) == int(L.sum()), "max_steps=64 integer tally")
        _check(bool(np.all(np.isfinite(_np(r.outputs["Q"])))), "max_steps=64 float tally not finite")
    P.append(Pair("max_steps 8 vs 64", lambda: ta(XK, idx), lambda: tb(XK, idx), ok_ta, ok_tb,
                  lambda ra, rb: int(ra.stats["n_truncated"]) != int(rb.stats["n_truncated"])))

    # 7. table contents as a broadcast OPERAND: the same compiled program must follow the operand
    t1 = (1.0 + 0.5 * jnp.arange(NB)).astype(F)
    t2 = (3.0 - 0.25 * jnp.arange(NB)).astype(F)
    ii = jnp.asarray(np.arange(NK) % NB, jnp.int32)

    def item_o(t, x, i, tab):
        y = x * tab[i]
        return t.add("Q", i, y), y
    ho = tm.vmap(item_o, outputs=Q, in_axes=(0, 0, None), backend=b)

    def ok_o(tab):
        def ok(r):
            same(r.per_item, _np(XK) * _np(tab)[_np(ii)], "per-item x*tab[i]")
        return ok
    P.append(Pair("table contents (broadcast operand)", lambda: ho(XK, ii, t1), lambda: ho(XK, ii, t2), ok_o(t1),
                  ok_o(t2), lambda ra, rb: not np.array_equal(_np(ra.per_item), _np(rb.per_item))))

    # 8. table contents CLOSED OVER (a 256-entry constant table: a kernel constant buffer, not a literal)
    big1 = (1.0 + jnp.sin(jnp.arange(256))).astype(F)
    big2 = big1.at[17].add(1.0)
    ij = jnp.asarray((np.arange(NK) * 7 + 17) % 256, jnp.int32)

    def mk_tab(tab):
        def item(t, x, i):
            y = x * tab[i]
            return t.add("Q", i % NB, y), y
        return tm.vmap(item, outputs=Q, backend=b)
    pa, pb = mk_tab(big1), mk_tab(big2)

    def ok_tab(tab):
        def ok(r):
            same(r.per_item, _np(XK) * _np(tab)[_np(ij)], "per-item x*tab[i]")
        return ok
    P.append(Pair("table contents (closed-over 256 entries)", lambda: pa(XK, ij), lambda: pb(XK, ij), ok_tab(big1),
                  ok_tab(big2), lambda ra, rb: not np.array_equal(_np(ra.per_item), _np(rb.per_item))))
    return P


def run_pair(p):
    """A, then B, then A again (eager: the eager cache + the kernel cache), then each under its own jax.jit."""
    ra = p.a()
    p.ok_a(ra)
    rb = p.b()
    p.ok_b(rb)
    _check(p.differ(ra, rb), "instrument: the two programs give the same result (pair void)")
    p.ok_a(p.a())
    p.ok_b(jax.jit(p.b)())
    p.ok_a(jax.jit(p.a)())


def _pair_cell(b, pairs):
    """-> {pair name: None (sound) | failure message}"""
    out = {}
    for p in pairs:
        try:
            run_pair(p)
            out[p.name] = None
        except Fail as e:
            out[p.name] = str(e)[:160]
    return out


@case("[key] programs that differ only in const/scalar/dtype/shape/option/max_steps/table never share a kernel")
def _(b):
    _P._EAGER.clear()
    pairs = make_pairs(b)
    res = _pair_cell(b, pairs)
    bad = {k: v for k, v in res.items() if v}
    if bad:
        raise Fail("; ".join(f"{k}: {v}" for k, v in bad.items()))
    return f"{len(res)} pairs sound: " + ", ".join(res)


def _coarse_kernel_key(kind):
    def text_only(p, opts):                # the plan's "str()-only key": the jaxpr text, nothing else
        return ("NEG", str(p.cj.jaxpr))

    def digest_only(p, opts):              # the real keys' structural part alone (_jaxpr.digest, no consts / options)
        from tallymap._jaxpr import digest
        return ("NEG", digest(p.cj.jaxpr))

    def avals_only(p, opts):               # operand / result avals and the tally layout: no program text at all
        return ("NEG", tuple((tuple(v.aval.shape), str(v.aval.dtype)) for v in p.cj.jaxpr.invars),
                tuple((tuple(v.aval.shape), str(v.aval.dtype)) for v in p.cj.jaxpr.outvars),
                tuple((s.S, str(np.dtype(s.dtype)), tuple(s.lead), s.fixed_point, s.kind) for s in p.tallies),
                p.nP, p.nB, p.trunc, len(p.cj.consts))
    return {"text": text_only, "digest": digest_only, "avals": avals_only}[kind]


# under the coarse key these pairs collide (same text / same avals) and MUST be caught
NEG_EXPECT = {"text": {"closed-over array values", "table contents (closed-over 256 entries)",
                       "option cuda_math approx vs ieee"},
              "digest": {"closed-over array values", "table contents (closed-over 256 entries)",
                         "option cuda_math approx vs ieee"},
              "avals": {"closed-over array values", "table contents (closed-over 256 entries)",
                        "option cuda_math approx vs ieee", "closed-over Python scalar (1 ulp apart)",
                        "max_steps 8 vs 64"}}


@case("[key] _jaxpr.digest: equal where str(jaxpr) is equal, different where it differs or a literal's bytes do",
      ["xla"])
def _(b):
    from tallymap._jaxpr import digest
    S, I = jax.ShapeDtypeStruct((4,), F), jax.ShapeDtypeStruct((), jnp.int32)
    D = lambda f, *a: digest(jax.make_jaxpr(f)(*a).jaxpr)
    base = lambda x: jnp.sum(x * x) + jnp.sin(x[0])
    cnd = lambda k: (lambda n, x: lax.cond(n > 0, lambda a: a * k, lambda a: a + 1.0, x))
    wh = lambda k: (lambda x: lax.while_loop(lambda c: c[0] < k, lambda c: c + 1.0, x))
    a1 = float(np.nextafter(np.asarray(0.1, F), np.asarray(1.0, F)))
    same_ = [("traced twice", D(base, S), D(base, S)),
             ("alpha-equivalent", D(lambda x: (lambda a: a + a)(x * 2.0), S),
              D(lambda x: (lambda zz: zz + zz)(x * 2.0), S)),
             ("same cond body", D(cnd(2.0), I, S), D(cnd(2.0), I, S))]
    differ = [("primitive", D(jnp.sin, S), D(jnp.cos, S)),
              ("operand order", D(lambda x: x[0] - x[1], S), D(lambda x: x[1] - x[0], S)),
              ("shape", D(base, S), D(base, jax.ShapeDtypeStruct((5,), F))),
              ("dtype", D(base, S), D(base, jax.ShapeDtypeStruct((4,), jnp.int32))),
              ("slice parameter", D(lambda x: lax.slice(x, (0,), (2,)), S), D(lambda x: lax.slice(x, (1,), (3,)), S)),
              ("cond branch", D(cnd(2.0), I, S), D(cnd(3.0), I, S)),
              ("while condition", D(wh(10.0), S), D(wh(11.0), S)),
              ("scan length", D(lambda x: lax.scan(lambda c, _: (c + 1.0, c), x, length=3)[0], S),
               D(lambda x: lax.scan(lambda c, _: (c + 1.0, c), x, length=4)[0], S)),
              ("float literal 1 ulp apart", D(lambda x: x * 0.1, S), D(lambda x: x * a1, S))]
    bad = [n for n, x, y in same_ if x != y] + [n for n, x, y in differ if x == y]
    if bad:
        raise Fail(f"digest wrong for {bad}")
    return f"{len(same_)} equal, {len(differ)} different"


def _with_power(kind, pairs, expect):
    """the expected pairs under which the coarse key really COLLIDES (both programs get the same coarse key): only
    there can a stale reuse happen, so only there does the control have power.  Not every key collides on every
    JAX: on 0.11 a closed-over array reaches the item jaxpr where _jaxpr.digest hashes its bytes (not as a top-level
    const), so the digest-only key already separates those pairs -- the real keys' structural part is then sound on
    its own.  -> (pairs with power, {pair without power: why})"""
    from tallymap import _diagnostics as D
    ck = _coarse_kernel_key(kind)
    held, orig = [], D.record_program
    D.record_program = lambda q: (held.append(q), orig(q))[1]
    power, none = set(), {}
    try:
        for p in pairs:
            if p.name not in expect:
                continue
            del held[:]
            p.a()
            pa = held[-1]
            del held[:]
            p.b()
            pb = held[-1]
            if ck(pa, {}) == ck(pb, {}):
                power.add(p.name)
            else:
                none[p.name] = f"top-level consts {len(pa.cj.consts)}/{len(pb.cj.consts)}"
    finally:
        D.record_program = orig
    return power, none


def _neg_verdict(kind, res, expect, none):
    caught = {k for k, v in res.items() if v}
    miss = expect - caught
    if miss:
        raise Fail(f"the coarse key was NOT detected for {sorted(miss)}: the [key] test is blind there")
    if not expect:
        raise Skip(f"no power on JAX {jax.__version__}: the {kind}-only key already separates every expected pair "
                   f"({none})")
    return f"stale reuse caught in {sorted(caught)}" + (f"; no collision (no power) for {none}" if none else "")


for _kind in ("text", "digest", "avals"):
    @case(f"[key] NEGATIVE CONTROL: kernel key = {_kind} only must be caught (cuda _KERNELS)", ["auto"])
    def _(b, kind=_kind):
        from tallymap.backends import kernel as CB
        real = CB._key
        CB._KERNELS.clear()
        _P._EAGER.clear()
        pairs = [p for p in make_pairs(b) if p.safe]
        expect, none = _with_power(kind, pairs, NEG_EXPECT[kind])
        if "option cuda_math approx vs ieee" in NEG_EXPECT[kind] and GPU:      # (a cuda-only pair)
            expect.add("option cuda_math approx vs ieee")     # the coarse keys ignore options: always collides
            none.pop("option cuda_math approx vs ieee", None)
        CB._KERNELS.clear()
        _P._EAGER.clear()
        CB._key = _coarse_kernel_key(kind)
        try:
            res = _pair_cell(b, pairs)
        finally:
            CB._key = real
            CB._KERNELS.clear()
            _P._EAGER.clear()
        return _neg_verdict(kind, res, expect, none)

    @case(f"[key] NEGATIVE CONTROL: eager-cache Node.key = {_kind} only must be caught", ["xla"])
    def _(b, kind=_kind):
        real = _P.Node.key
        ck = _coarse_kernel_key(kind)
        pairs = [p for p in make_pairs(b) if p.safe]
        expect, none = _with_power(kind, pairs, {k for k in NEG_EXPECT[kind] if "cuda_math" not in k})
        _P._EAGER.clear()
        _P.Node.key = lambda self: (ck(self.prog, {}), self.backend, self.kind)
        try:
            res = _pair_cell(b, pairs)
        finally:
            _P.Node.key = real
            _P._EAGER.clear()
        return _neg_verdict(kind, res, expect, none)


# =================================================================================================== [tdep]
def tdep_item(t, x, th):
    """the trip count follows y, a float that carries the tangent of th: under jvp the loop runs on the PRIMAL y
    (the legitimate case: the trip count is piecewise constant in th, and its tangent is zero)."""
    T = th.shape[0]

    def body(c):
        k, y, w, t = c
        y2 = y + 0.05 * (1.0 + x * th[k % T] * th[k % T])
        w2 = w * (1.0 + 0.01 * th[(k + 1) % T])
        return k + 1, y2, w2, t.add("Q", k % NB, w2 * y2)
    k, y, w, t = lax.while_loop(lambda c: (c[1] < 3.0) & (c[0] < 500), body, (jnp.int32(0), 0.1 * x, x, t))
    return t, (y, w, k)


for T in (3, 17):
    @case(f"[tdep] while on the tangent-carrying primal: jacfwd T={T} == stacked jvp == reference")
    def _(b, T=T):
        th0 = (0.8 + 0.03 * jnp.arange(T)).astype(F)
        f = tm.vmap(tdep_item, outputs={"Q": tm.Sum((NB,), F)}, in_axes=(0, None), backend=b)
        r = reference(tdep_item, outputs={"Q": tm.Sum((NB,), F)}, in_axes=(0, None))
        g = lambda th, f=f: (f(XS, th).outputs["Q"], f(XS, th).per_item[:2])
        gr = lambda th: (r(XS, th).outputs["Q"], r(XS, th).per_item[:2])
        k = np.asarray(f(XS, th0).per_item[2])
        if len(set(k.tolist())) < 3:
            raise Fail(f"instrument: trip counts {sorted(set(k.tolist()))} not divergent")
        J = jax.jit(jax.jacfwd(g))(th0)
        jv = jax.jit(lambda th, v: jax.jvp(g, (th,), (v,))[1])
        cols = [jv(th0, jnp.zeros((T,), F).at[j].set(1)) for j in range(T)]
        S = jax.tree_util.tree_map(lambda *c: jnp.stack(c, -1), *cols)
        m1 = near(J[0], S[0], FT, "Q jacfwd vs jvp columns")
        m2 = lanes_same(b, J[1], S[1], "per-item jacfwd vs jvp columns")
        m3 = near(J, jax.jit(jax.jacfwd(gr))(th0), 1e-10 if X64 else 2e-5, "jacfwd vs reference jacfwd")
        return f"trip counts {k.min()}..{k.max()}; vs jvp: Q {m1}, per-item {m2}; vs reference {m3}"


# A loop whose PREDICATE reads the tangent: a hand-written conjugate-gradient solve inside a custom_jvp whose tangent
# rule is a second CG on the tangent residual (round2/unproven item 3).  Under jacfwd with dual lanes the tangent
# CG's predicate is per lane (bool[T]): JAX's while contract is "run while ANY lane's predicate holds, select each
# lane's carries by its own predicate".  The RHS columns are chosen so the tangent solves of different columns take
# different numbers of iterations (checked: the per-lane trip counts must differ).
CG_N, CG_T, CG_RTOL, CG_ATOL, CG_MAXIT = 12, 10, 1e-5, 1e-7, 400


def _cg_setup():
    rng = np.random.default_rng(0)
    Qm, _ = np.linalg.qr(rng.standard_normal((CG_N, CG_N)))
    Bm = np.zeros((CG_N, CG_T))
    Bm[:, 0], Bm[:, 1], Bm[:, 2] = Qm[:, 0], Qm[:, 6], Qm[:, 0] + Qm[:, 11]
    Bm[:, 3], Bm[:, 4] = Qm[:, :3].sum(1), Qm[:, 2] - Qm[:, 9]
    Bm[:, 5:] = rng.standard_normal((CG_N, CG_T - 5))
    return jnp.asarray(Qm, F), jnp.asarray(np.logspace(0, 3, CG_N), F), jnp.asarray(Bm, F)


CG_Q, CG_L, CG_B = _cg_setup()


def cg_A(x):
    return (CG_Q * (CG_L * (1.0 + 0.3 * x * jnp.linspace(0.0, 1.0, CG_N)))) @ CG_Q.T


def cg_while(A, b):
    bb = b @ b

    def body(c):
        k, x, r, p, rr = c
        Ap = A @ p
        a = rr / (p @ Ap)
        x, r = x + a * p, r - a * Ap
        rr2 = r @ r
        return k + 1, x, r, r + (rr2 / rr) * p, rr2
    k, x, _, _, _ = lax.while_loop(lambda c: (c[4] > (CG_RTOL * CG_RTOL) * bb + CG_ATOL * CG_ATOL) & (c[0] < CG_MAXIT),
                                   body, (jnp.int32(0), jnp.zeros_like(b), b, b, bb))
    return x, k


@jax.custom_jvp
def cg_solve(A, b):
    return cg_while(A, b)[0]


@cg_solve.defjvp
def _cg_solve_jvp(pr, tg):
    A, b = pr
    dA, db = tg
    x = cg_solve(A, b)
    return x, cg_while(A, db - dA @ x)[0]      # the tangent solve: its while predicate reads the tangent residual


def cg_item(t, x, th):
    y = cg_solve(cg_A(x), CG_B @ th)
    return t.add("Q", jnp.arange(CG_N), y), y


class _NoTally:
    def add(self, *a):
        return self


@case("[tdep] while whose PREDICATE reads the tangent (hand-written CG): jacfwd with dual lanes == jax.jacfwd of "
      "plain JAX == stacked jvp")
def _(b):
    xs = jnp.linspace(0.5, 1.5, 64).astype(F)
    th0 = jnp.asarray(0.5 + 0.1 * np.arange(CG_T), F)
    tk = np.asarray(jax.jit(jax.vmap(lambda x: jnp.stack([cg_while(cg_A(x), CG_B[:, k])[1]
                                                          for k in range(CG_T)])))(xs))
    if len(set(tk[0].tolist())) < 3:
        raise Fail(f"instrument: per-lane trip counts of item 0 {sorted(set(tk[0].tolist()))} are not divergent")
    f = tm.vmap(cg_item, outputs={"Q": tm.Sum((CG_N,), F)}, in_axes=(0, None), backend=b)
    g = lambda th: (f(xs, th).outputs["Q"], f(xs, th).per_item)
    jx = str(jax.make_jaxpr(jax.jacfwd(g))(th0))
    if "dual_lanes" not in jx:
        raise Fail("instrument: jacfwd did not build a dual-lanes program")
    J = jax.jit(jax.jacfwd(g))(th0)
    ref_y = jax.jit(jax.jacfwd(lambda th: jax.vmap(lambda x: cg_item(_NoTally(), x, th)[1])(xs)))(th0)
    # the CG stops at a relative residual of 1e-5 after more iterations than its size (rounding-driven), so two
    # correct evaluations that associate a dot product differently differ far above epsilon: plain JAX's own jacfwd
    # and stacked jvp differ by 1.51e-5 in f32 (CPU, JAX 0.6.2) and 1.1e-7 in f64 (2080 Ti, JAX 0.12: round9 x64
    # job 46083362); the bounds sit about 10x above those floors
    tol = 1e-6 if X64 else 2e-4
    m1 = near(J[1], ref_y, tol, "per-item jacfwd vs jax.jacfwd of plain JAX")
    m2 = near(J[0], jnp.sum(ref_y, axis=0), tol, "Q jacfwd vs jax.jacfwd of plain JAX")
    jv = jax.jit(lambda th, v: jax.jvp(g, (th,), (v,))[1])
    cols = [jv(th0, jnp.zeros((CG_T,), F).at[j].set(1)) for j in range(CG_T)]
    S = jax.tree_util.tree_map(lambda *c: jnp.stack(c, -1), *cols)
    m3 = near(J, S, 1e-6 if X64 else 1e-4, "jacfwd (lanes) vs stacked jvp columns")
    return (f"lane trip counts item 0 {sorted(set(tk[0].tolist()))}; vs plain JAX: per-item {m1}, Q {m2}; "
            f"vs stacked jvp {m3}")


# =================================================================================================== [size]
NS = 64


def _kernel_resources():
    """the measured resources (registers, local bytes per thread: compile.kernel_info, the same numbers
    tm.diagnostics() reports as kernels[i]['resources']) of the cuda kernels recorded in the diagnostics history
    that have run; the callers clear the history first, so these are the kernels of the call under test"""
    from tallymap.backends.kernel.compile import kernel_info
    out = []
    for rec in list(_D.KERNELS):
        info = kernel_info(rec["kid"])
        if info is not None:
            out.append(dict(info, hash=rec["hash"]))
    return out


def _tm_error(e, size):
    """a CLEAR tallymap error for a size limit: tallymap's own exception class (or a message naming tallymap) that
    names the offending size (`size`: the exact text, e.g. ' 2048')"""
    return (isinstance(e, tm.UnsupportedError) or "tallymap" in str(e)) and str(size) in str(e)


def _res_str(res):
    return "; ".join(f"regs {r['regs']} local {r['local_bytes']} B" for r in res) or "no kernel info"


def mk_carry(S):
    def item(t, x, key):
        L = 3 + (bits(key, 0) % 6).astype(jnp.int32)

        def body(c):
            k, h, t = c
            h = h * 0.9 + 0.05 * jnp.flip(h) + x
            return k + 1, h, t.add("Q", 0, h[k % S])
        k, h, t = lax.while_loop(lambda c: c[0] < L, body, (0, jnp.full((S,), x, x.dtype), t))
        return t, h
    return item


def carry_ref(S):
    def one(x, key):
        L = 3 + (bits(key, 0) % 6).astype(jnp.int32)
        h = jnp.full((S,), x, x.dtype)
        return lax.fori_loop(0, L, lambda k, h: h * 0.9 + 0.05 * jnp.flip(h) + x, h)
    return lambda xs, keys: jax.jit(jax.vmap(one))(xs, keys)


for S in (8, 64, 512, 2048):
    @case(f"[size] per-item carry of {S} floats in a while loop: runs and matches jax.vmap, or raises")
    def _(b, S=S):
        keys = jax.random.split(jax.random.PRNGKey(S), NS)
        xs = jnp.linspace(0.5, 1.5, NS).astype(F)
        ref = carry_ref(S)
        f = tm.vmap(mk_carry(S), outputs={"Q": tm.Sum((1,), F)}, backend=b)
        _D.KERNELS.clear()
        try:
            r = jax.block_until_ready(f(xs, keys))
        except Exception as e:
            if not _tm_error(e, f" {S}"):
                raise Fail(f"raised without naming the size {S}: {type(e).__name__}: {str(e)[:200]}") from None
            raise Expected(f"{type(e).__name__}: {str(e).splitlines()[0][:160]}") from None
        res = _kernel_resources() if b == "auto" else []
        m = near(r.per_item, ref(xs, keys), 1e-12 if X64 else 1e-5, "per-item carry vs jax.vmap")
        return f"{m}; {_res_str(res)}" if b == "auto" else m


FRAME_K, FRAME_S = 12, 16384      # 12 live per-item arrays of 16,384 floats: >= 768 KiB of local memory per thread


def frame_item(t, x, key):
    """FRAME_K per-item arrays, each updated at a data-dependent index every step and read back at another: all
    of them live in per-thread local memory at once, over CUDA's 512 KiB per-thread limit"""
    L = 3 + (bits(key, 0) % 4).astype(jnp.int32)

    def body(c):
        k, hs, t = c
        hs = tuple(h.at[(k * (j + 3) + 1) % FRAME_S].set(h[(k * (j + 5)) % FRAME_S] * 0.5 + x)
                   for j, h in enumerate(hs))
        return k + 1, hs, t.add("Q", 0, sum(h[(k * 7 + j) % FRAME_S] for j, h in enumerate(hs)))
    hs0 = tuple(jnp.full((FRAME_S,), x + j, F) for j in range(FRAME_K))
    _, _, t = lax.while_loop(lambda c: c[0] < L, body, (0, hs0, t))
    return t


HOST_FRAME_S = 1 << 14          # the emitter's largest local array (codegen.MAX_LOCAL), 64 KiB as f32 ...
HOST_FRAME_K = 136              # ... 136 of them live at once: 8.5 MiB, over the host limit (8 MiB)


def host_frame_item(t, x):
    """HOST_FRAME_K per-item arrays of HOST_FRAME_S floats, all live at once: over the host target's stack limit"""
    def body(c):
        k, hs, t = c
        hs = tuple(h.at[(k * (j + 3) + 1) % HOST_FRAME_S].set(h[(k * (j + 5)) % HOST_FRAME_S] * 0.5 + x)
                   for j, h in enumerate(hs))
        return k + 1, hs, t.add("Q", 0, sum(h[(k * 7 + j) % HOST_FRAME_S] for j, h in enumerate(hs)))
    hs0 = tuple(jnp.full((HOST_FRAME_S,), x + j, F) for j in range(HOST_FRAME_K))
    _, _, t = lax.while_loop(lambda c: c[0] < 3, body, (0, hs0, t))
    return t


def _host_frame():
    from tallymap.backends.kernel.host import stack_limit
    lim = stack_limit()
    f = tm.vmap(host_frame_item, outputs={"Q": tm.Sum((1,), F)}, backend="auto")
    try:
        jax.block_until_ready(f(jnp.linspace(0.5, 1.5, 8).astype(F)))
    except tm.UnsupportedError as e:
        s = str(e)
        if f"{lim:,}" not in s or "bytes of stack" not in s or "host_frame_item" not in s:
            raise Fail(f"the refusal does not name the stack bound, the limit and the item: {s[:300]}") from None
        need = int(s.split(" up to ")[1].split(" bytes")[0].replace(",", ""))
        if need <= lim:
            raise Fail(f"refused a stack of {need} B, which is under the limit {lim}") from None
        raise Expected(f"{need:,} B > {lim:,} B: {s.splitlines()[0][:140]}") from None
    raise Fail("a host kernel over the stack limit was run instead of refused")


@case("[size] a per-item frame over the target's per-thread limit (cuda: 512 KiB local memory; cpu: half the host "
      "thread's stack, from -fstack-usage) raises before launch, naming both", ["auto"])
def _(b):
    if not GPU:
        return _host_frame()
    from tallymap.backends.kernel.compile import LOCAL_LIMIT
    keys = jax.random.split(jax.random.PRNGKey(3), NS)
    xs = jnp.linspace(0.5, 1.5, NS).astype(F)
    f = tm.vmap(frame_item, outputs={"Q": tm.Sum((1,), F)}, backend=b)
    try:
        jax.block_until_ready(f(xs, keys))
    except tm.UnsupportedError as e:
        s = str(e)
        if f"{LOCAL_LIMIT:,}" not in s or "bytes of local memory per thread" not in s or "frame_item" not in s:
            raise Fail(f"the refusal does not name the frame, the limit and the item: {s[:300]}") from None
        if "ran the item schedule" not in s or "schedule='step' gives a smaller frame" not in s:
            raise Fail(f"the refusal does not name the schedule that ran and the step hint: {s[:600]}") from None
        need = int(s.split(" needs ")[1].split(" bytes")[0].replace(",", ""))
        if need <= LOCAL_LIMIT:
            raise Fail(f"refused a frame of {need} B, which is under the limit {LOCAL_LIMIT}") from None
        raise Expected(f"{need:,} B > {LOCAL_LIMIT:,} B: {s.splitlines()[0][:140]}") from None
    raise Fail("a kernel over the per-thread local limit was launched instead of refused")


# =================================================================================================== [ad]
NA = 24
NBA = 16


def ad_item(t, x, key, tab, th):
    L = (5 + bits(key, 999) % 36).astype(jnp.int32)          # 5..40 steps: K > C^2 at C=1, 4; K < C^2 at C=16

    def body(c):
        k, w, y, t = c
        i = (bits(key, k) % NBA).astype(jnp.int32)
        v = w * tab[i] * (1.0 + 0.1 * y * y) * th[0]
        y2 = y + 0.05 * jnp.sin(3.0 * y + th[1])
        w2 = w * (0.999 + 0.001 * jnp.cos(y * th[2]))
        return k + 1, w2, y2, t.add("Q", i % NB, v)
    k, w, y, t = lax.while_loop(lambda c: c[0] < L, body, (0, x, 0.5 * x, t))
    return t, (w, y)


def ad_inputs():
    xs = jnp.linspace(0.5, 1.5, NA).astype(F)
    keys = jax.random.split(jax.random.PRNGKey(3), NA)
    tab = (1.0 + 0.5 * jnp.sin(jnp.arange(NBA))).astype(F)
    th = jnp.asarray([0.9, 0.3, 1.7], F)
    return xs, keys, tab, th


def ad_fn(b, **opts):
    f = tm.vmap(ad_item, outputs={"Q": tm.Sum((NB,), F)}, in_axes=(0, 0, None, None), backend=b, **opts)
    xs, keys, tab, th = ad_inputs()

    def G(x, tab, th):                    # (x, tab, th) -> (Q, per-item w, per-item y)
        r = f(x, keys, tab, th)
        return r.outputs["Q"], r.per_item[0], r.per_item[1]
    return G, (xs, tab, th)


AD_TOL = 1e-10 if X64 else 1e-5


def _dot(a, b):
    return sum(float(np.sum(np.asarray(x, np.float64) * np.asarray(y, np.float64)))
               for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


@case("[ad] <u, J v>: jax.jvp == jax.vjp (3 random direction pairs)")
def _(b):
    G, P = ad_fn(b)
    rng = np.random.default_rng(7)
    rnd = lambda t: jax.tree_util.tree_map(lambda a: jnp.asarray(rng.normal(size=np.shape(a)), F), t)
    out = jax.eval_shape(G, *P)
    jvp = jax.jit(lambda p, v: jax.jvp(G, p, v)[1])
    vjp = jax.jit(lambda p, u: jax.vjp(G, *p)[1](u))
    worst = 0.0
    absl = lambda t: jax.tree_util.tree_map(jnp.abs, t)
    for _ in range(3):
        v, u = rnd(P), rnd(out)
        jv = jvp(P, v)
        a = _dot(u, jv)
        c = _dot(vjp(P, u), v)
        # relative to sum |u_i (Jv)_i|: random directions make <u, Jv> a sum of terms of both signs, and rounding
        # is relative to the TERMS, not to their (possibly cancelling) sum
        e = abs(a - c) / max(abs(a), _dot(absl(u), absl(jv)), 1e-30)
        if not e <= AD_TOL:
            raise Fail(f"<u, Jv> {a:.9g} (jvp) vs {c:.9g} (vjp): rel {e:.2e} > {AD_TOL:.0e}")
        worst = max(worst, e)
    return f"max rel {worst:.1e}"


@case("[ad] jacfwd == jacrev (wrt per-item x, table, params)")
def _(b):
    G, P = ad_fn(b)
    Jf = jax.jit(jax.jacfwd(G, argnums=(0, 1, 2)))(*P)
    Jr = jax.jit(jax.jacrev(G, argnums=(0, 1, 2)))(*P)
    return near(Jf, Jr, AD_TOL, "jacfwd vs jacrev", atol=AD_TOL * 1e-3)


@case("[ad] grad identical for rev_checkpoints 1 / 4 / 16 / default")
def _(b):
    rng = np.random.default_rng(11)
    wq = jnp.asarray(rng.normal(size=NB), F)
    gs = {}
    for C in (1, 4, 16, None):
        G, P = ad_fn(b, **({} if C is None else dict(rev_checkpoints=C)))
        L = lambda x, tab, th, G=G: (jnp.sum(G(x, tab, th)[0] * wq) + jnp.sum(G(x, tab, th)[1] ** 2)
                                     + jnp.sum(jnp.sin(G(x, tab, th)[2])))
        gs[C] = jax.jit(jax.grad(L, argnums=(0, 1, 2)))(*P)
    msgs = []
    for C in (1, 4, 16):
        # the per-item cotangents (x) are each item's own replayed adjoint: the checkpoint count changes which states
        # are stored and which are recomputed, never their values -> bitwise.  The table / parameter cotangents are
        # SUMS over items (atomics on cuda: order-dependent) -> FT.
        msgs.append(f"C={C}: x " + same(gs[C][0], gs[None][0], f"C={C} per-item cotangent")
                    + ", tab/th " + near(gs[C][1:], gs[None][1:], FT, f"C={C} summed cotangents"))
    return "; ".join(msgs)


_TOKEN_XFAIL = ("round-2 band-aid audit A5: a reverse program's sparse-table cotangent TOKEN is a discard tally, "
                "i.e. modelled as a VALUE, so JAX's partial evaluation can put it at the same cond output as a "
                "plain array of the same aval (DTRAX item VJP: a 128-entry token and a 128-entry table) and the "
                "merged output's tally mark is a guess; reading it raises 'reads a Tally' here and, past the "
                "checker, in the emitter. Fix: a scatter-add EFFECT primitive with no value (not dtrax's Soft slot, "
                "which only silences the checker)")


@case("[ad] reverse cond: a cotangent token that meets a same-aval array at a cond output is not refused",
      ["xla"], xfail={"xla": _TOKEN_XFAIL})
def _(b):
    # hand-built, as the reverse program builds it (dtrax tests_wavefront/test_revtables.py T4)
    from tallymap import _rewrite
    from tallymap._tally import emit_p

    def f(t, a):
        def b0(c):
            tt, aa = c
            return emit_p.bind(tt, jnp.int32(0), jnp.asarray(1.0, F)), aa

        def b1(c):
            tt, aa = c
            return aa, tt                       # the filler: branch 1 swaps them
        u, v = lax.cond(a[0] > 0, b0, b1, (t, a))
        return t, jnp.sum(u[1:3]) + jnp.sum(v)  # and the merged outputs are READ
    cj = jax.make_jaxpr(f)(jnp.zeros((8,), F), jnp.ones((8,), F))
    try:
        _rewrite.check_tallies(cj, ["discard"], name="token meets array")
    except tm.TallyError as e:
        raise Fail(f"refused: {str(e).splitlines()[0][:160]}") from None
    return "accepted"


@case("[ad] jvp through spawn: a child whose float payload is a constant (no tangent) builds, and its tangent is 0 "
      "in a reused queue slot")
def _(b):
    # JAX does not call spawn_p's jvp rule when every tangent reaching it is a symbolic zero, so that spawn carries
    # only its primal leaves; the backends write the missing tangent leaves as zero.  Generations alternate a traced
    # child (x * 0.5) and a CONSTANT child (0.25); 8 roots, depth 6 = 48 children through a 24-slot ring, so constant
    # children land in slots that traced children wrote before (a stale tangent would show).  (Found by
    # tests/dice.py's 'noinherit' plant: xla raised a while_loop carry-structure TypeError, cuda wrote nothing
    # into the tangent slot.)
    def item(t, g, x):
        t = t.add("Q", 0, x)
        t = t.spawn((g + 1, x * 0.5), when=(g < 6) & (g % 2 == 0))
        return t.spawn((g + 1, jnp.asarray(0.25, F)), when=(g < 6) & (g % 2 == 1))
    f = tm.vmap(item, outputs={"Q": tm.Sum((1,), F)}, spawn=tm.Queue(24), backend=b)
    xs = jnp.linspace(0.5, 1.5, 8).astype(F)
    g0 = jnp.zeros((8,), jnp.int32)
    r = f(g0, xs)
    _check(int(r.stats["spawned"]) == 48 and int(r.stats["children_dropped"]) == 0,
           f"spawned {int(r.stats['spawned'])} dropped {int(r.stats['children_dropped'])}")
    d = jax.jvp(lambda s: f(g0, xs * s).outputs["Q"], (F(1),), (F(1),))[1]
    # d/ds: the roots (sum xs) and their traced children (sum xs / 2); every later generation descends from a
    # constant child, so its tangent is exactly 0
    return near(d, (1.5 * jnp.sum(xs)).reshape(1), FT, "tangent")


# =================================================================================================== [trunc]
CAP = 10


def trunc_item_of(fixed_point):
    def item(t, x, key):
        L = 2 + (bits(key, 7) % 19).astype(jnp.int32)         # 2..20 steps; CAP = 10 truncates about half

        def body(c):
            k, w, t = c
            i = (bits(key, k) % NB).astype(jnp.int32)
            t = t.add("Q", i, w).add("C", i, 1)
            if fixed_point:
                t = t.add("E", i, w)
            return k + 1, w * 0.75 + 0.125, t
        k, w, t = lax.while_loop(lambda c: c[0] < L, body, (jnp.int32(0), x, t))
        return t, (w, k)
    return item


def trunc_fn(b, fixed_point=True, **opts):
    o = outs1(b, fixed_point)
    return tm.vmap(trunc_item_of("E" in o), outputs=o, backend=b, max_steps=CAP, **opts)


def trunc_check(r, what):
    """the resource-limit rule itself: float tallies NaN (fixed-point included), integer tallies partial and finite"""
    nt = int(r.stats["n_truncated"])
    _check(nt == int(np.sum(np.asarray(r.truncated))), f"{what}: n_truncated {nt} != sum(truncated)")
    _check(0 < nt < len(np.asarray(r.truncated)), f"instrument: {nt} truncated items (want some, not all)")
    for k, v in r.outputs.items():
        if np.asarray(v).dtype.kind == "f":
            _check(bool(np.all(np.isnan(np.asarray(v)))), f"{what}: float tally {k} not poisoned")
    k = np.asarray(r.per_item[1])
    _check(bool(np.all(k[np.asarray(r.truncated)] == CAP)), f"{what}: truncated items did not stop at {CAP}")
    return nt


@case("[trunc] max_steps: flags, n_truncated, partial int tally, NaN floats, per-item == dense reference")
def _(b):
    A = trunc_fn(b)(XS, KEYS)
    nt = trunc_check(A, b)
    Rr = reference(trunc_item_of(False), outputs=outs1(b, fixed_point=False), max_steps=CAP)(XS, KEYS)
    same(A.truncated, Rr.truncated, "truncated flags vs reference")
    # (values only: under x64 tm.reference returns an int32 Sum as int64 -- its jnp.sum promotes -- while tm.vmap
    # keeps the declared int32)
    same(A.outputs["C"], np.asarray(Rr.outputs["C"]).astype(np.asarray(A.outputs["C"]).dtype),
         "partial int tally vs reference")
    same(A.per_item[1], Rr.per_item[1], "per-item trip counts vs reference")
    m = near(A.per_item[0], Rr.per_item[0], 1e-12 if X64 else 1e-6, "per-item w vs reference")
    return f"{nt}/{N1} truncated; per-item w {m}"


@case("[trunc] max_steps: cuda == xla (flags, counts, partial tallies, per-item)", ["auto"])
def _(b):
    A, B = trunc_fn("auto", fixed_point=X64)(XS, KEYS), trunc_fn("xla", fixed_point=X64)(XS, KEYS)
    trunc_check(A, "auto")
    trunc_check(B, "xla")
    # per-item floats: two compilers, IEEE +, * only (see the [sched] xla == cuda cell)
    return agree(A, B, "cuda vs xla", per_item="tol", pi_tol=1e-12 if X64 else 1e-6)


@case("[trunc] max_steps: schedule step == item (cuda)", ["auto"])
def _(b):
    A, B = trunc_fn(b, schedule="step")(XS, KEYS), trunc_fn(b, schedule="item")(XS, KEYS)
    trunc_check(A, "step")
    trunc_check(B, "item")
    return agree(A, B, "step vs item")


@case("[trunc] max_steps + n_active: inactive items never truncated, tallies of the active prefix only")
def _(b):
    f = trunc_fn(b)
    g = jax.jit(lambda n: f(XS, KEYS, n_active=n))
    na = 20
    A = g(jnp.int32(na))
    full = trunc_fn(b)(XS[:na], KEYS[:na])
    tr = np.asarray(A.truncated)
    _check(not tr[na:].any(), "an inactive item is reported truncated")
    same(tr[:na], np.asarray(full.truncated), "active-prefix flags vs a call on the prefix")
    _check(int(A.stats["n_truncated"]) == int(full.stats["n_truncated"]), "n_truncated vs a call on the prefix")
    same(A.outputs["C"], full.outputs["C"], "partial int tally vs a call on the prefix")
    same(jax.tree_util.tree_map(lambda v: v[:na], A.per_item), full.per_item, "active per-item vs a call on the prefix")
    k = np.asarray(A.per_item[1])
    _check(not k[na:].any(), "inactive items ran")
    z = g(jnp.int32(0))
    _check(int(z.stats["n_truncated"]) == 0 and all(np.all(np.asarray(v) == 0) for v in z.outputs.values()),
           "n_active=0: something ran or was truncated")
    return f"n_active={na}: {int(A.stats['n_truncated'])} truncated, all in the prefix; n_active=0: zero, finite"


@case("[trunc] n_active + schedule='step': runs the step schedule (value and jvp) and == item (cuda)", ["auto"])
def _(b):
    # n_active is the launch's item count, not a cond around the item: the item keeps its one top-level loop, so
    # schedule='step' splits it (it used to raise: the cond hid the loop)
    na = 20
    res, tan, ran = {}, {}, {}
    for s in ("step", "item"):
        f = trunc_fn(b, schedule=s)
        _D.KERNELS.clear()
        res[s] = jax.jit(lambda n, f=f: f(XS, KEYS, n_active=n))(jnp.int32(na))
        ran[s] = {k["schedule"] for k in _D.KERNELS}
        tan[s] = jax.jit(lambda n, f=f: jax.jvp(lambda x: f(x, KEYS, n_active=n).per_item[0], (XS,),
                                                (jnp.ones_like(XS),))[1])(jnp.int32(na))
    if ran != {"step": {"step"}, "item": {"item"}}:
        raise Fail(f"instrument: the schedules that ran {ran}")
    A = res["step"]
    trunc_check(A._replace(outputs={}, truncated=A.truncated[:na],
                           per_item=jax.tree_util.tree_map(lambda v: v[:na], A.per_item)), "step, active prefix")
    _check(not np.asarray(A.truncated)[na:].any(), "step: an inactive item is reported truncated")
    _check(not np.asarray(A.per_item[1])[na:].any(), "step: inactive items ran")
    _check(not np.asarray(tan["step"])[na:].any(), "step: inactive items have a non-zero tangent")
    m = same(tan["step"], tan["item"], "per-item tangent step vs item")
    return agree(A, res["item"], "n_active step vs item") + f"; tangent {m}; schedules {ran}"


# =================================================================================================== [lbounds]
@case("[lbounds] min_blocks_per_sm (removed in 0.9): a value warns at the caller's line and is ignored; None is silent")
def _(b):
    args = (XS, KEYS, TAB, th_of(3))
    o = outs1(b)
    item = mk_walk("E" in o)

    def calls(v):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r1 = walk_fn(b, min_blocks_per_sm=v)(*args)
            r2 = tm.vmap(outputs=o, in_axes=AX1, backend=b, min_blocks_per_sm=v)(item)(*args)
            line2 = sys._getframe().f_lineno - 1
        return [r1, r2], [x for x in w if issubclass(x.category, DeprecationWarning)], line2

    _, w0, _ = calls(None)
    _check(not w0, f"min_blocks_per_sm=None warned: {[str(x.message) for x in w0]}")
    rs, w8, line2 = calls(8)
    _check(len(w8) == 2 and all("min_blocks_per_sm" in str(x.message) for x in w8),
           f"want 2 DeprecationWarnings, got {[str(x.message) for x in w8]}")
    # call form: the warning names walk_fn's tm.vmap line (the caller); decorator form: the line above
    _check(os.path.samefile(w8[0].filename, __file__) and w8[0].lineno == walk_fn.__code__.co_firstlineno + 2,
           f"call form: warning at {w8[0].filename}:{w8[0].lineno}")
    _check(os.path.samefile(w8[1].filename, __file__) and w8[1].lineno == line2,
           f"decorator form: warning at {w8[1].filename}:{w8[1].lineno}, want line {line2}")
    ref = walk_fn(b)(*args)
    return agree(rs[0], ref, "call form vs default") + "; " + agree(rs[1], ref, "decorator form vs default")


print("\n================ SUMMARY", jax.__version__, "x64" if X64 else "", jax.devices()[0].device_kind)
for n, b, m in RES:
    print(f"{n:62s} {b:8s} {m[:220]}")
cnt = lambda p: sum(m.startswith(p) for _, _, m in RES)
print("TOTAL", len(RES), "PASS", cnt("PASS"), "RAISES-OK", cnt("RAISES-OK"), "XFAIL", cnt("XFAIL"), "FAIL", cnt("FAIL"),
      "RAISE", cnt("RAISE "), "XPASS", cnt("XPASS"))
