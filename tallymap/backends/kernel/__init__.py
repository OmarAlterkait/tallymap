"""The kernel backend: item jaxpr -> C (codegen, kernel) -> one compiled kernel, for one of two TARGETS:

  'cuda'  the GPU: NVRTC -> cubin, launched by shim.cc's jax.ffi CUDA handler (compile.py).
  'cpu'   the host: the same source with host.HOST_PRELUDE, the system C++ compiler -> a shared object, run by
          host_shim.cc's jax.ffi CPU handler on one host thread per CUDA thread (host.py).

The target is the platform JAX lowers the computation for (_primitive), never a tallymap decision.

Float semantics on cuda (cuda_math=): 'approx' (DEFAULT) = XLA:GPU's own f32 div/sqrt/rsqrt PTX (div.full /
sqrt.approx / rsqrt.approx), everything else IEEE round-to-nearest without FMA contraction; 'ieee' = correctly
rounded div/sqrt as well: portable.  On cpu every operation is IEEE without FMA contraction, with libm's math
functions; cuda_math is ignored.

run(prog, pi, bc, target=, cuda_math=, schedule=) -> [sum tallies] + [stats i32[5]] + [per-item results]
Unsupported constructs raise tallymap.UnsupportedError on both targets (backend='xla' runs them).
"""
import collections
import hashlib
import os

import jax
import jax.numpy as jnp
import numpy as np

from ..._api import UnsupportedError
from ..._compat import key_impl
from ..._jaxpr import digest
from . import codegen, ranges
from . import compile as C
from . import kernel as K
from .codegen import CodegenError, is_key_dtype
from .kernel import BLOCK, build_source

# structural key -> built Kernel, least recently used first.  Bounded: an entry holds its program (the canonical
# jaxprs and their constants), and a process that builds many distinct programs (a constant that changes per call)
# must not keep them all.  An evicted program is rebuilt on its next launch (its cubin / shared object comes from the
# disk cache; registering an already registered kernel id is a no-op).
_KERNELS = collections.OrderedDict()
KERNEL_CACHE = 256
BUILDS = [0]         # Kernels built in this process (tests: "no new kernel" checks read this, not len(_KERNELS))


def _const_sig(c):
    if isinstance(c, (int, float, bool, np.generic)) or np.ndim(c) == 0:
        a = np.asarray(c)
        return (a.shape, str(a.dtype), a.tobytes())
    a = np.asarray(c)
    # the VALUE is part of the key: a launch passes the constants of the program its kernel was built from
    # (Layout.cjs / Layout.consts), so two programs that differ only in a constant's value must not share it
    return (a.shape, str(a.dtype), hashlib.sha1(a.tobytes()).hexdigest())


def _key(p, opts):
    # the structural part is _jaxpr.digest (was str(p.cj.jaxpr): JAX's pretty-printer, 95 s per build on DTRAX)
    return (digest(p.cj.jaxpr), tuple(_const_sig(c) for c in p.cj.consts),
            tuple((s.S, str(np.dtype(s.dtype)), tuple(s.lead), s.fixed_point, s.scale, s.kind, s.exact)
                  for s in p.tallies),
            p.nP, p.nB, p.trunc, None if p.spawn is None else int(p.spawn.capacity), p.nact, p.rec,
            tuple(sorted(opts.items())),
            codegen.FILL, codegen.INPLACE, codegen.GUARDED, ranges.ENABLE, K.POOL_GROUPS)   # (test-only: the source)


# 'fast' (opt-in; validated statistically, never bitwise): approx's div / sqrt plus FMA contraction of every f32 / f64
# multiply-add (the emitter writes plain * and + and NVRTC fuses them with -fmad=true)
MATH_OPTS = {"ieee": [], "approx": ["-DTALLYMAP_APPROX_DIVSQRT", "--prec-div=false", "--prec-sqrt=false"],
             "fast": ["-DTALLYMAP_APPROX_DIVSQRT", "--prec-div=false", "--prec-sqrt=false", "-fmad=true"]}


class Kernel:
    def __init__(self, p, target="cuda", schedule="item", strict=False, math="approx"):
        self.block = BLOCK
        self.target = target
        if math not in MATH_OPTS:
            raise ValueError("tallymap: cuda_math must be 'approx', 'ieee' or 'fast'")
        try:
            self.src, self.L = build_source(p, schedule=schedule, strict=strict, target=target,
                                            fast=target == "cuda" and math == "fast")
        except CodegenError as e:
            raise UnsupportedError(str(e)) from None
        note = schedule_note(self.L)
        if target == "cpu":
            from . import host
            host.toolchain()                                           # (UnsupportedError naming the fix)
            self.src = host.source(self.src, self.L)
            so, self.info = host.compile_so(self.src, p.where, note)   # run-or-raise on the stack bound
            self.kid = host.register(so, self.info)
            return
        cubin, self.info = C.compile_cubin(self.src, C.device_arch(), MATH_OPTS[math])
        C.check_frame(cubin, p.where, note)      # run-or-raise: over CUDA's per-thread local limit never launches
        self.frame = max(C.frame_bytes(cubin).values(), default=0)     # per-thread local bytes (_primitive._fit)
        self.kid = C.register_kernel(cubin, note)


def schedule_note(L):
    """the schedule part of a frame-size or launch out-of-memory error: which schedule ran, and when the item
    schedule ran on a program the step schedule can split, that schedule='step' gives a smaller frame."""
    s = f"The kernel ran the {L.mode} schedule"
    if L.mode == "item" and L.splittable:
        s += (" on an item with one top-level while loop: schedule='step' gives a smaller frame (only the loop "
              "state stays live from step to step)")
    return s + "."


def pool_slots(N, slot_bytes):
    """schedule='pool': how many slots a launch of N items keeps.  Every item where they are few; else a power of two
    (so that the count, a shape XLA compiles, does not follow every change of the free memory) that is at most
    POOL_SLOTS and whose slots fit in POOL_BYTES and in an eighth of what JAX's pool has free.  Fewer slots cost time
    only."""
    room = K.POOL_BYTES
    st = jax.local_devices()[0].memory_stats() or {}
    if "bytes_limit" in st:
        room = min(room, max(0, st["bytes_limit"] - st.get("bytes_in_use", 0)) // 8)
    most = min(K.POOL_SLOTS, max(1, room // slot_bytes))
    return max(1, N) if N <= most else 1 << (most.bit_length() - 1)


def kernel(p, **opts):
    if opts.get("schedule") == "pool" and (opts.get("target") == "cpu" or "vjp" in p.tag or "adj" in p.tag):
        # the CPU has no warps to fill; an adjoint's loop state is its checkpoint buffer (2C + 1 states per item), too
        # much to keep for every slot and to move at every step
        opts["schedule"] = "step"
    k = _key(p, opts)
    kern = _KERNELS.get(k)
    if kern is None:
        kern = _KERNELS[k] = Kernel(p, **opts)
        BUILDS[0] += 1
        while len(_KERNELS) > KERNEL_CACHE:
            _KERNELS.popitem(last=False)
    else:
        _KERNELS.move_to_end(k)
    from ..._diagnostics import record_kernel
    rec = dict(tag=p.tag, target=kern.target, schedule=kern.L.mode, hash=kern.info["hash"],
               cached=kern.info["cached"], kid=kern.kid, compile_s=round(kern.info["seconds"], 1),
               prims=list(kern.L.prims), options=dict(opts))
    if kern.target == "cpu":
        from . import host
        # the host target's resource: the per-thread stack bound (-fstack-usage) against the limit it is refused at
        rec.update(source=os.path.join(C.cache_dir(), "host", f"k_{kern.info['hash']}.cc"),
                   resources=dict(stack_bytes=kern.info["stack"], stack_limit=host.stack_limit()))
    else:
        rec.update(source=os.path.join(C.cache_dir(), kern.info["hash"] + ".cu"))
    record_kernel(rec)
    return kern


def _phys_in(x):
    return jax.random.key_data(x) if is_key_dtype(x.dtype) else x


def run(p, pi, bc, target="cuda", cuda_math="approx", schedule="item", ndev=1, **_):
    """schedule: 'item' (DEFAULT: a thread runs one whole item at a time) | 'step' (a thread is refilled with a new
    item at loop-STEP granularity: the item program must have exactly one top-level while loop, else
    UnsupportedError; a program derived from it (jvp, lanes, an adjoint) uses the step schedule
    where it splits and the item schedule otherwise; tm.diagnostics()['kernels'][i]['schedule'] is what ran) |
    'pool' (the live items wait in global memory and every launch moves each by one step, sorted by the group the item
    states with tallymap.group_key: kernel.POOL; what 'step' needs; an adjoint and the CPU run 'step').
    Measurements: docs/design_notes.md section 1b.
    cuda_math: 'approx' (DEFAULT: div.full / sqrt.approx / rsqrt.approx, the PTX XLA:GPU itself emits for f32;
    measured 1.5x fwd / 1.65x jvp faster than ieee; validated by the pre-registered compare runs,
    docs/validation.md) |
    'ieee' (correctly rounded f32 div/sqrt: portable) |
    'fast' (opt-in, statistical: approx plus FMA contraction of every float multiply-add; the CPU target ignores
    it)."""
    math = cuda_math or "approx"
    if target == "cpu":
        math = "ieee"                       # (no approx PTX on the host: every operation is IEEE)
    # strict: the user's own item program (tag 'primal') must split under schedule='step' / 'pool'
    kern = kernel(p, target=target, schedule=schedule, strict=schedule != "item" and p.tag == "primal", math=math)
    L = kern.L
    N = int(pi[0].shape[0])
    consts = []
    for c in L.consts:
        if c[0] == "static":
            consts.append(jnp.asarray(c[2]))
        else:
            _, fn, k, shape, dt = c
            consts.append(jnp.asarray(L.cjs[fn].consts[k]).astype(dt).reshape(shape))
    args = [_phys_in(jnp.asarray(x)) for x in pi] + [_phys_in(jnp.asarray(x)) for x in bc] + consts
    lead = {False: (), True: (N,), "slot": (pool_slots(N, L.slot_bytes),) if L.slot_bytes else ()}
    rs = [jax.ShapeDtypeStruct(lead[per_item] + sh, dt) for sh, dt, per_item in L.res]               # (build_source)
    if target == "cpu":
        from . import host
        call = jax.ffi.ffi_call(host.TARGET, rs, has_side_effect=False)
        stack = kern.info["stack"] if kern.info["stack"] is not None else 1 << 62    # (unknown: the caller waits)
        res = call(*args, kernel_id=np.int64(kern.kid), n_zero=np.int32(L.n_zero), flags=np.int32(L.flags),
                   n_items=np.int64(N), stack=np.int64(stack), n_dev=np.int32(ndev))
    else:
        call = jax.ffi.ffi_call(C.TARGET, rs, has_side_effect=False)
        res = call(*args, kernel_id=np.int64(kern.kid), block=np.int32(kern.block), n_zero=np.int32(L.n_zero),
                   flags=np.int32(L.flags), n_items=np.int64(N))
    at = lambda r: res[r - L.n_in]                     # buffer r of the kernel (Layout.r_*) among the results
    ys = [at(r) for r in L.r_ys]
    yav = [v.aval for v in p.cj.jaxpr.outvars[p.nT:]]
    ys = [jax.random.wrap_key_data(y, impl=key_impl(a.dtype).name) if is_key_dtype(a.dtype) else y
          for y, a in zip(ys, yav)]
    ring = []
    if p.rec is not None:               # the queue leaves (_reverse_spawn.rec_primal)
        ring = [at(r).reshape((int(p.spawn.capacity),) + tuple(sh)) for r, (sh, _, _) in zip(L.r_q, L.pav)]
    return [at(L.r_out[k]) for k in p.out_tallies] + [at(L.r_stats)] + ys + ring
