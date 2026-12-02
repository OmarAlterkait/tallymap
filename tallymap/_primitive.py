"""The primitive: ONE JAX primitive for every backend call, so that every JAX transformation composes.

    tallymap_call(*per_item_operands, *broadcast_operands, node=Node)
        -> [sum tallies] + [stats i32[5]] + [per-item results]

A Node is an ItemProgram (the item jaxpr + layout, _api.ItemProgram) plus how it was derived.  The rules only ever
build new ItemPrograms by applying jax.jvp / jax.vjp / jax.vmap to an ITEM function and bind the primitive again, so
they recurse to any order.  Node kinds:

  kind          operands                    meaning                                         linear in
  primal        pi, bc                      the user's program
  tangent       pi, dpi | bc, dbc           tangent part of jax.jvp(base item)              dpi, dbc (trailing operands)
  adjoint       pi, cy  | bc, ct            jax.vjp(base item) (replay adjoint)             cy, ct   (trailing operands)
  dual_lanes    pi, bc (some with T lanes)  jax.vmap of a linear node's item over T dual lanes (batched linear operands)
  fused_jvp     pi, dpi | bc, dbc           jax.jvp(item): primal + tangent in one kernel (primitive tallymap_jvp;
                                            split into primal + tangent wherever JAX partially evaluates it)

  jvp rule     (any node): primal = the same node; tangent = a `tangent` node of node.prog that takes the PRIMAL
               operands as inputs (residuals = operands, O(1) memory per item; linearize/grad need no partial-eval
               rule: JAX's default partial evaluation keeps the primal node known and stages the tangent node).
  transpose    tangent -> adjoint of the base (vjp_prog: replay adjoint); adjoint -> tangent of the base; dual_lanes
               (or anything else linear) -> the generic vjp of its own item.
  batching     only linear operands batched (jacfwd, jacrev, vmap of jvp/vjp tangents; for a fused_jvp node: only its
               tangents) -> `dual_lanes`: T dual lanes per item, the primal computed once; on cuda in chunks of at
               most MAX_LANES (16) lanes whose lane-dependent loop arrays stay < LANES_MAX_LOCAL (512) elements, one
               launch per chunk.  Anything else (a batched non-linear operand: jax.vmap of a call) -> lax.map (one
               launch per member).
  lowering     per PLATFORM (the one JAX lowers for): on 'cuda' and 'cpu' the kernel backend for that target
               (backend='auto'), elsewhere the xla backend.
  impl         eager calls go through a jax.jit cached on the node's structure.

Registries used (the same ones emit_p uses): Primitive, ad.primitive_jvps, ad.primitive_transposes,
batching.fancy_primitive_batchers (through _compat.register_batcher), mlir.register_lowering + mlir.lower_fun; the
fused jvp alone also uses the two legacy partial-eval registries (feature-detected, see below).  No remat / dce rules.
"""
import collections
import dataclasses
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import ShapedArray
from jax.extend.core import ClosedJaxpr, Primitive, jaxpr_as_fun
from jax.interpreters import ad, mlir
from jax.interpreters import partial_eval as _pe

from . import _errors
from . import _records as _R
from ._api import _WARNED, ST, STATS, ItemProgram, UnsupportedError, _mk, _psel, _sds, jvp_prog
from ._compat import NM, convert_constvars_jaxpr, drop_var, register_batcher, requires_devices
from ._jaxpr import call_jaxpr, cond_branches, digest, host_callbacks, scan_parts, subjaxprs, while_parts
from ._reverse import LEAN_C, vjp_prog
from ._reverse_spawn import rec_primal, tree_vjp
from ._rewrite import isfloat
from .backends import kernel as KB
from .backends import xla as XB

tallymap_call_p = Primitive("tallymap_call")
tallymap_call_p.multiple_results = True
# the fused jvp (primal + tangent outputs from ONE kernel).  A separate primitive so that only it carries the
# two partial-eval rules that split it into a known primal call + a staged linear call (see _fused_pe below).
tallymap_jvp_p = Primitive("tallymap_jvp")
tallymap_jvp_p.multiple_results = True


# ------------------------------------------------------------------------------------------- nodes
@dataclasses.dataclass(frozen=True, eq=False)
class Node:
    prog: ItemProgram
    backend: str
    opts: tuple                 # sorted (name, value) backend options
    kind: str = "primal"        # 'primal' | 'tangent' | 'adjoint' | 'dual_lanes' | 'fused_jvp'
    base: Any = None            # tangent / adjoint: the ItemProgram they were derived from
    pp: tuple = ()              # tangent / adjoint: which per-item operands of `base` carry tangents / get cotangents
    pb: tuple = ()              # tangent / adjoint: same for the broadcast operands
    lin_pi: tuple = ()          # which of this node's per-item operands it is linear in (empty: not linear)
    lin_bc: tuple = ()
    site: Any = None            # (file, line) of the user's call, for warnings raised when the program is lowered

    def __repr__(self):         # shows up in jaxprs (make_jaxpr): keep it short
        return f"tallymap:{self.kind}[{self.prog.tag}|{self.backend}]"

    def derived(self, prog, kind, **kw):
        opts = kw.pop("opts", self.opts)
        kw.setdefault("site", self.site)
        return Node(prog, self.backend, opts, kind, **kw)

    @property
    def linear(self):
        return any(self.lin_pi) or any(self.lin_bc)

    def key(self):
        """structural identity: equal keys -> the same compiled program (used for the eager-call cache): the
        structural digest of the item jaxpr (_jaxpr.digest).  Host callbacks enter by identity (the jaxpr only names
        them; a cached entry keeps its objects alive)."""
        k = self.__dict__.get("_key")
        if k is None:
            p = self.prog
            k = (digest(p.cj.jaxpr), tuple(id(c) for c in p.cj.consts),
                 tuple(id(c) for c in host_callbacks(p.cj.jaxpr)),
                 tuple((s.S, str(np.dtype(s.dtype)), tuple(s.lead), s.fixed_point, s.scale, s.kind, s.exact)
                       for s in p.tallies),
                 p.nP, p.nB, p.trunc, None if p.spawn is None else int(p.spawn.capacity), p.nact, p.rec, p.app,
                 self.backend, self.opts, bool(jax.config.jax_enable_x64))
            object.__setattr__(self, "_key", k)
        return k


def bind_call(*args, node):
    return _prim_of(node).bind(*args, node=node)


def _prim_of(node):
    return tallymap_jvp_p if node.kind == "fused_jvp" else tallymap_call_p


def make_node(prog, backend, opts, site=None):
    return Node(prog, backend, tuple(sorted(opts.items())), site=site)


def _split(node, args):
    n = node.prog.nP
    return list(args[:n]), list(args[n:])


_aval = jax.typeof


def _zero(aval):
    return ad.Zero(aval.to_tangent_aval())


def _is_zero(t):
    return t is None or type(t) is ad.Zero


# ------------------------------------------------------------------------------------------- abstract eval
def _abstract(*args, node):
    p = node.prog
    if p.nP and len(args[0].shape) == 0:
        raise TypeError("tallymap_call: per-item operands need a leading item axis")
    N = args[0].shape[0]
    outs = [ShapedArray(tuple(p.tallies[k].lead) + (p.tallies[k].S,), p.tallies[k].dtype) for k in p.out_tallies]
    outs.append(ShapedArray((len(STATS),), jnp.int32))
    outs += [ShapedArray((N,) + tuple(a.shape), a.dtype) for a in p.y_avals()]
    if p.rec is not None:               # the queue ring (_reverse_spawn.rec_primal)
        outs += [ShapedArray((p.spawn.capacity,) + tuple(a.shape), a.dtype) for a in p.in_avals()[p.nT:p.nT + p.nP]]
    return outs


tallymap_call_p.def_abstract_eval(_abstract)
tallymap_jvp_p.def_abstract_eval(_abstract)


# ------------------------------------------------------------------------------------------- lowering / impl
KERNEL_PLATFORMS = ("cuda", "cpu")     # platforms the kernel backend compiles for; JAX's lowering platform decides


def _run(node, args, platform, ndev=1, axes=()):
    outs = _run1(node, args, platform, ndev)
    if node.prog.app is not None:       # a one-pass Records launch: its raw record layout -> the canonical one
        pi = args[:node.prog.nP]
        c = pi[node.prog.app[0]]
        outs = _R.canon(node.prog, outs, axes, c[0] if c.shape[0] else 0)
    return outs


def _run1(node, args, platform, ndev=1):
    """platform: the one JAX is lowering this computation for ('cuda', 'cpu', or another).  tallymap never picks a
    device: jax.default_device, device_put and jit placement decide where the computation runs, and so which
    kernel target (or, on a platform the kernel backend does not compile for, the xla backend) runs it."""
    p = node.prog
    pi, bc = _split(node, args)
    opts = dict(node.opts)
    b = node.backend
    if b == "xla":
        return list(XB.run(p, pi, bc, target=platform, **opts))
    if b != "auto":
        raise ValueError(f"tallymap: unknown backend {b!r}")
    if platform not in KERNEL_PLATFORMS:
        _warn_once(f"tallymap: the kernel backend compiles for CUDA GPUs and CPUs, not for {platform!r}; running the "
                   "xla backend (plain JAX)", node.site)
        return list(XB.run(p, pi, bc, target=platform, **opts))
    if platform == "cuda":
        p = _fit(node, opts)
    try:
        return list(KB.run(p, pi, bc, target=platform, ndev=ndev, **opts))
    except UnsupportedError as e:
        # (C1) backend='auto' never falls back: the xla backend is the portable interpreter, not a fast path
        # (measured: a 7 ms cuda program took 678 ms on it), so a silent fallback is a silent ~100x slowdown
        raise UnsupportedError(f"{e}\ntallymap: the kernel backend cannot compile this program; pass "
                               "backend='xla' to run it in plain JAX (the portable interpreter, much slower; "
                               "it runs every JAX primitive that has no side effects)") from None


def _fit(node, opts):
    """node's program, or for an adjoint whose C is automatic the same adjoint at the largest C whose kernel fits the
    GPU's memory outside JAX's pool.  A kernel's local memory (an adjoint's checkpoint buffers) is reserved by the
    driver for every resident thread from what JAX did not preallocate (_device.outside_pool), so a compiled frame F
    fits when F x resident threads <= the free bytes there.  When it does not, the adjoint is derived again (as
    _lean does) with its checkpoint buffers' bytes per thread lowered by the overflow (RevOpts.local), until a kernel
    fits or C cannot shrink (then the launch's own out-of-memory error names the bytes).  C changes the work, not the
    values.  Every candidate is compiled (its cubin cached), and the frame read from it: nothing is estimated."""
    if node.kind != "adjoint" or node.base is None or opts.get("rev_checkpoints") is not None:
        return node.prog
    got = node.__dict__.get("_fit")
    if got is not None:
        return got
    from ._device import outside_pool
    o = outside_pool()
    p = node.prog
    if o is not None and o[1] > 0:
        per = o[0] // o[1]                     # free bytes outside the pool per resident thread
        schedule, math = opts.get("schedule", "item"), opts.get("cuda_math") or "approx"
        budget, seen = None, set()
        while True:
            kern = KB.kernel(p, target="cuda", schedule=schedule, strict=False, math=math)
            over = kern.frame - per
            if over <= 0 or kern.kid in seen:
                break
            seen.add(kern.kid)
            budget = (kern.frame if budget is None else budget) - over     # (the buffers are at most the frame)
            if budget <= 0:
                break
            p = vjp_prog(node.base, node.pp, node.pb, dict(node.opts, rev_local=budget))
    object.__setattr__(node, "_fit", p)
    return p


def _warn_once(msg, site=None):
    """Warn once per message, attributed to the user's call site (Node.site) when it is known: the warning is
    raised while the program is LOWERED, where the python stack is all JAX internals."""
    if msg in _WARNED:
        return
    _WARNED.add(msg)
    if site is None:
        warnings.warn(msg, stacklevel=4)
    else:
        warnings.warn_explicit(msg, UserWarning, site[0], site[1])


# ------------------------------------------------------------------------------------------- sharding
# Under a sharded jax.jit, items are independent: each device runs the call on its own items (the per-item operands
# split along the item axis, the broadcast operands whole), per-item results stay split, and the tallies and stats,
# which are sums over items, are summed over the devices (psum).  Registered with JAX's custom_partitioning, the
# usual way for a custom call; without it XLA gathers every operand and runs the whole call on every device.
# `c` (the one static argument) = (node, platform, nc, call): the call's nc array constants come first among the
# operands (replicated: custom_partitioning takes no closed-over constants), `call` is the whole-array program.
def _item_axes(c, arg_shapes):
    """the mesh axes the first per-item operand's item axis is split over (None: not split)."""
    node, _, nc, _ = c
    if not node.prog.nP:
        return None
    spec = getattr(arg_shapes[nc].sharding, "spec", None)
    return spec[0] if spec is not None and len(spec) and spec[0] is not None else None


def _shardings(c, mesh, arg_shapes, result_shape):
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    node, _, nc, _ = c
    p = node.prog
    out_avals = jax.tree_util.tree_leaves(result_shape)
    ax = _item_axes(c, arg_shapes)
    rep = NamedSharding(mesh, P())
    item = (lambda nd: NamedSharding(mesh, P(ax, *([None] * (nd - 1))))) if ax is not None else (lambda nd: rep)
    args = [rep] * nc + [item(len(a.shape)) for a in arg_shapes[nc:nc + p.nP]] + [rep] * (len(arg_shapes) - nc - p.nP)
    nr = 0 if p.rec is None else p.nP                # the tree adjoint's record (rec_primal): replicated, _global_ring
    nsum = len(out_avals) - p.nY - nr                # [sum tallies] + [stats]: replicated
    outs = [rep] * nsum + [item(len(a.shape)) for a in out_avals[nsum:nsum + p.nY]] + [rep] * nr
    return ax, tuple(args), outs                     # (pytrees: the operands are a tuple, the results a list)


def _cp_infer(c, mesh, arg_shapes, result_shape):
    return _shardings(c, mesh, arg_shapes, result_shape)[2]


def _cp_partition(c, mesh, arg_shapes, result_shape):
    node, plat, nc, _ = c
    ax, args_sh, outs_sh = _shardings(c, mesh, arg_shapes, result_shape)
    axes = () if ax is None else ax if isinstance(ax, tuple) else (ax,)
    ndev = int(np.prod([mesh.shape[a] for a in axes]))
    p = node.prog
    nr = 0 if p.rec is None else p.nP
    nsum = len(outs_sh) - p.nY - nr
    N = int(arg_shapes[nc].shape[0]) if p.nP else 0
    if N % ndev:                 # (XLA would pad each device's items to N/ndev rounded up, and the padding would run)
        raise ValueError(f"tallymap: N={N} items do not split evenly over the {ndev} devices of the item axis; pad "
                         f"the items to a multiple of {ndev} and pass n_active={N}")

    def lower(*a):                                   # the call on this device's items
        if axes and p.nact is not None:              # n_active counts the call's items: -> this device's count
            a, n, j = list(a), a[nc].shape[0], nc + p.nP + p.nact
            a[j] = jnp.clip(a[j] - lax.axis_index(axes) * n, 0, n).astype(a[j].dtype)
        outs = _run(node, a[nc:], plat, ndev=ndev, axes=axes)
        if not axes:
            return outs
        ring = _global_ring(p, outs[len(outs) - nr:], outs[nsum - 1], axes, a[nc].shape[0]) if nr else []
        sl = [p.tallies[k].slots for k in p.out_tallies] + [False]       # (a slot-indexed tally: as the ring)
        red = [_global_slots(o, outs[nsum - 1], axes) if s else lax.psum(o, axes) for o, s in zip(outs[:nsum], sl)]
        return red + list(outs[nsum:nsum + p.nY]) + ring
    return mesh, lower, outs_sh, args_sh


def _global_slots(t, stats, axes):
    """a tally indexed by this device's queue slots (TSpec.slots) -> indexed by the call's slots (the devices'
    children packed in device order, as _global_ring packs the ring)"""
    cnt = lax.all_gather(stats[ST["spawned"]], axes)
    off = jnp.cumsum(cnt, dtype=jnp.int32) - cnt
    Q = t.shape[-1]
    dest = jnp.where(jnp.arange(Q)[None] < cnt[:, None], off[:, None] + jnp.arange(Q)[None], Q).reshape(-1)
    return jnp.zeros_like(t).at[..., dest].set(lax.all_gather(t, axes, axis=t.ndim - 1, tiled=True), mode="drop")


def _global_ring(p, ring, stats, axes, n):
    """the record (queue leaves) of this device's items -> the call's: the devices' children packed in device order,
    parents renumbered (a child slot -> its global slot, a root -> -1 - its global index; n roots per device)"""
    d = lax.axis_index(axes)
    cnt = lax.all_gather(stats[ST["spawned"]], axes)
    off = jnp.cumsum(cnt, dtype=jnp.int32) - cnt
    par = ring[p.rec + 1]
    ring = list(ring)
    ring[p.rec + 1] = jnp.where(par >= 0, off[d] + par, par - d * n).astype(par.dtype)
    Q = ring[0].shape[0]
    dest = jnp.where(jnp.arange(Q)[None] < cnt[:, None], off[:, None] + jnp.arange(Q)[None], Q).reshape(-1)
    return [jnp.zeros_like(r).at[dest].set(lax.all_gather(r, axes).reshape((-1,) + r.shape[1:]), mode="drop")
            for r in ring]


def _sharding_rule(c, mesh, arg_shapes, result_shape):
    """the Shardy form of the same rule: factor i = the item axis; every other dimension its own factor."""
    from jax.experimental.custom_partitioning import SdyShardingRule
    node, _, nc, _ = c
    p = node.prog
    out_avals = jax.tree_util.tree_leaves(result_shape)
    n = iter(range(1 << 30))
    dims = lambda a, lead: (("i",) if lead else ()) + tuple(f"d{next(n)}" for _ in a.shape[lead:])
    nsum = len(out_avals) - p.nY - (0 if p.rec is None else p.nP)
    ins = [dims(a, int(nc <= k < nc + p.nP)) for k, a in enumerate(arg_shapes)]
    outs = [dims(a, int(nsum <= k < nsum + p.nY)) for k, a in enumerate(out_avals)]
    return SdyShardingRule(tuple(ins), tuple(outs))


def _cp_fun(c, *a):
    return jaxpr_as_fun(c[3])(*a)


_CP = []


def _partitioned(node, plat, args):
    if not _CP:
        from jax.experimental.custom_partitioning import custom_partitioning
        f = custom_partitioning(_cp_fun, static_argnums=(0,))
        f.def_partition(partition=_cp_partition, infer_sharding_from_operands=_cp_infer,
                        sharding_rule=_sharding_rule)
        _CP.append(f)
    cj = jax.make_jaxpr(lambda *a: _run(node, a, plat))(*args)
    call = ClosedJaxpr(convert_constvars_jaxpr(cj.jaxpr), ())
    return _CP[0]((node, plat, len(cj.consts), call), *cj.consts, *args)


def _multi_device(ctx):
    """lowered for more than one device (a sharded jit); a single device needs no partitioning rule."""
    da = getattr(ctx.module_context.axis_context, "device_assignment", None)
    return da is not None and len(da) > 1


def _lowering(platform):
    def f(*args, node, plat):
        return _run(node, args, plat)

    def fp(*args, node, plat):
        return _partitioned(node, plat, args)
    low, lowp = mlir.lower_fun(f, multiple_results=True), mlir.lower_fun(fp, multiple_results=True)

    def rule(ctx, *args, node):
        # the default rule (platform None) serves every platform without its own: name the one being lowered for
        plat = platform or (ctx.module_context.platforms[0] if ctx.module_context.platforms else "unknown")
        try:
            return (lowp if _multi_device(ctx) else low)(ctx, *args, node=node, plat=plat)
        except UnsupportedError:
            raise
        except Exception as e:
            if _errors.holds_tracer(node.prog.cj):
                raise UnsupportedError(f"tallymap: cannot lower this item program.{_errors.CLOSED_TRACER}\n"
                                       f"{type(e).__name__}: {str(e)[:300]}") from None
            raise
    return rule


for _p in (tallymap_call_p, tallymap_jvp_p):
    requires_devices(_p)
    mlir.register_lowering(_p, _lowering(None))
    for _plat in KERNEL_PLATFORMS:
        mlir.register_lowering(_p, _lowering(_plat), platform=_plat)

_EAGER = collections.OrderedDict()
EAGER_CACHE = 64


def _platform_of(args):
    """the platform op-by-op execution runs on, decided the way JAX decides it: the device of a committed argument,
    else jax.default_device, else the default backend's first device.  ('gpu' devices report 'cuda'.)"""
    for a in args:
        try:
            if getattr(a, "committed", False):
                return next(iter(a.devices())).platform
        except Exception:
            continue
    d = jax.config.jax_default_device
    if d is not None:
        return d if isinstance(d, str) else d.platform
    return jax.devices()[0].platform


def _impl(*args, node):
    if jax.config.jax_disable_jit or jax.config.jax_debug_nans or jax.config.jax_debug_infs:
        # disable_jit: jit would re-enter this impl; debug_nans/infs: JAX re-runs a failing jit op by op, and that
        # re-run must not call the same cached jit again (RecursionError) -> run the backend op by op
        return _run(node, args, _platform_of(args))
    k = node.key()
    f = _EAGER.get(k)
    if f is None:
        f = jax.jit(lambda *a: _prim_of(node).bind(*a, node=node))
        _EAGER[k] = f
        while len(_EAGER) > EAGER_CACHE:
            _EAGER.popitem(last=False)
    else:
        _EAGER.move_to_end(k)
    return f(*args)


tallymap_call_p.def_impl(_impl)
tallymap_jvp_p.def_impl(_impl)


# ------------------------------------------------------------------------------------------- derived programs
def tangent_prog(p, pp, pb, extra=()):
    """tangent part of jax.jvp(item) w.r.t. the per-item / broadcast operands flagged in pp / pb.
    invars [t (primal tallies, discarded), t'] [pi, dpi] [bc, dbc] [extra (unread: the tree adjoint's record)]
    -> outvars [t, t'] + [dy (float results)]."""
    q = jvp_prog(p, pp, pb)
    nT = p.nT
    ntf = q.nT - nT
    nY = p.nY
    f = jaxpr_as_fun(q.cj)

    def L(*a):
        o = f(*a[:len(a) - len(extra)])
        return list(o[:nT + ntf]) + list(o[nT + ntf + nY:])
    cj = _mk(L, [_sds(a) for a in q.in_avals()] + list(extra))
    tl = tuple(dataclasses.replace(s, kind="discard") if (k < nT and s.kind == "sum") else s
               for k, s in enumerate(q.tallies))
    return ItemProgram(cj, tl, q.nP, q.nB + len(extra), None, p.spawn, p.tag + "+tangent", where=p.where,
                       nact=p.nact)


def dual_lanes_prog(p, T, bpi, bbc, shared=(0, 0)):
    """jax.vmap the item of a LINEAR program over T lanes of its batched (linear) operands: every tally gets a
    leading lane dim, every per-item result a lane axis after the item axis.  Control flow is unbatched (the
    lanes are tangents / cotangents), so this is one kernel with T dual lanes per item.
    shared = (nT0, nY0): the first nT0 tallies / nY0 results are lane-INVARIANT (a fused jvp program, jvp_prog of a
    program with nT0 tallies and nY0 results: its primal part) and computed once per item in the same kernel
    (jacfwd = ONE launch, primal included)."""
    f = jaxpr_as_fun(p.cj)
    lt = [s.kind != "spawn" and k >= shared[0] for k, s in enumerate(p.tallies)]
    ly = [j >= shared[1] for j in range(p.nY)]
    in_axes = [0 if l else None for l in lt] + [0 if b else None for b in bpi] + [0 if b else None for b in bbc]
    av = p.in_avals()
    avals = [jax.ShapeDtypeStruct((T,) + tuple(a.shape), a.dtype) if ax == 0 else _sds(a) for a, ax in zip(av, in_axes)]
    out_axes = [0 if l else None for l in lt] + [0 if l else None for l in ly]
    vf = jax.vmap(lambda *a: list(f(*a)), in_axes=tuple(in_axes), out_axes=out_axes, axis_size=T)
    cj = _mk(vf, avals)
    tl = tuple(dataclasses.replace(s, lead=(T,) + tuple(s.lead)) if l else s for s, l in zip(p.tallies, lt))
    return dataclasses.replace(p, cj=cj, tallies=tl, tag=p.tag + f"+dual_lanes{T}"), lt, ly


# ------------------------------------------------------------------------------------------- jvp
def _lean(node):
    """an ADJOINT node about to be differentiated again (second order: hvp, grad-of-grad) -> the same adjoint built
    with C = _reverse.LEAN_C (unless the call set rev_checkpoints).  Its outputs are the same function (C changes the
    work, not the values), but every loop of the first-order adjoint whose state holds a checkpoint buffer becomes a
    loop the second-order adjoint checkpoints in turn, so its memory is ~C1 x C2 states: measured (lumen/perf
    762da14), the toy's rev-over-rev cuda kernel needed 290 KB of local memory per thread at C1 = 64 (59 GiB of
    driver reservation on an L40S: launch OOM)."""
    if node.kind != "adjoint" or node.base is None or dict(node.opts).get("rev_checkpoints") is not None:
        return node
    k = node.__dict__.get("_lean")
    if k is None:
        o = dict(node.opts, rev_checkpoints=LEAN_C)
        q = vjp_prog(node.base, node.pp, node.pb, o)
        k = node.derived(q, "adjoint", base=node.base, pp=node.pp, pb=node.pb, lin_pi=node.lin_pi,
                         lin_bc=node.lin_bc, opts=tuple(sorted(o.items())))
        object.__setattr__(node, "_lean", k)
    return k


def _jvp(primals, tangents, *, node):
    node = _lean(node)
    p = node.prog
    pi, bc = _split(node, primals)
    dpi, dbc = _split(node, tangents)
    pp = [isfloat(x.dtype) and not _is_zero(t) for x, t in zip(pi, dpi)]
    pb = [isfloat(x.dtype) and not _is_zero(t) for x, t in zip(bc, dbc)]
    if not any(pp) and not any(pb):
        outs = bind_call(*primals, node=node)
        return outs, [_zero(_aval(o)) for o in outs]
    if p.spawn is not None:            # spawned children carry tangents for every float per-item leaf
        pp = [isfloat(x.dtype) for x in pi]
    pp, pb = tuple(pp), tuple(pb)
    dl = [ad.instantiate_zeros(t) if not _is_zero(t) else jnp.zeros(x.shape, x.dtype)
          for x, t, f in zip(pi, dpi, pp) if f]
    db = [ad.instantiate_zeros(t) for t, f in zip(dbc, pb) if f]
    if FUSE_JVP:
        jn = _fused_node(node, pp, pb)
        o = bind_call(*pi, *dl, *bc, *db, node=jn)
        prim_idx, tan_idx = _fused_layout(p)
        outs = [o[j] for j in prim_idx]
        touts = [o[j] for j in tan_idx]
        return outs, _tangents_out(p, outs, touts[:len(p.float_outs)] + [None] + touts[len(p.float_outs):])
    if p.app is not None:               # one-pass Records: the tangent replays the FILL TWIN at the primal's slots
        outs = bind_call(*primals, node=node)
        tabs = _R.tables(p, outs)
        touts = bind_call(*pi, *tabs, *dl, *bc, *db, node=_app_lin(node, pp, pb))
        return outs, _tangents_out(p, outs, touts)
    if p.spawn is not None and node.kind == "primal":      # (the tree adjoint's record: _ring_node)
        outs, ring = _bind_recorded(node, pi, bc)
        touts = bind_call(*pi, *dl, *bc, *db, *ring, node=_ring_node(node, pp, pb))
        return outs, _tangents_out(p, outs, touts)
    outs = bind_call(*primals, node=node)
    touts = bind_call(*pi, *dl, *bc, *db, node=_tangent_node(node, pp, pb))
    return outs, _tangents_out(p, outs, touts)


def _tangent_node(node, pp, pb, ring=()):
    """ring: avals of the tree adjoint's record (a spawning call under reverse mode, _recorded), trailing operands"""
    p = node.prog
    q = tangent_prog(p, pp, pb, ring)
    return node.derived(q, "tangent", base=p, pp=pp, pb=pb, lin_pi=(False,) * p.nP + (True,) * sum(pp),
                        lin_bc=(False,) * p.nB + (True,) * sum(pb) + (False,) * len(ring))


def _app_lin(fwd, pp, pb, chain=()):
    """the tangent node of a ONE-PASS Records program (fwd.prog.app) under any split (partial evaluation, unfused
    jvp, unfused batching): the tangent node of its fill twin (_records.twin), whose per-item operands are fwd's,
    then the twin's tables (_records.tables of fwd's own launch: the record), then the tangents; chain: the dual-lanes
    chain of a batched fused node (_fused_parts).  Its transpose is the twin's replay adjoint, which gathers each
    record's cotangent at the primal's canonical slot.  Cached on fwd."""
    key = (tuple(pp), tuple(pb), tuple(chain))
    c = fwd.__dict__.setdefault("_app_cache", {})
    if key in c:
        return c[key]
    P, nt = fwd.prog.nP, _R.ntab(fwd.prog)
    ln = _tangent_node(fwd.derived(_R.twin(fwd.prog), "primal"), tuple(pp) + (False,) * nt, tuple(pb))
    for T, bpi, bbc in chain:
        bpi = tuple(bpi[:P]) + (False,) * nt + tuple(bpi[P:])
        ln = ln.derived(dual_lanes_prog(ln.prog, T, bpi, bbc)[0], "dual_lanes", lin_pi=ln.lin_pi, lin_bc=ln.lin_bc)
    c[key] = ln
    return ln


def _app_args(p, args, tabs):
    """a fused node's (or a primal node's tangent-call) operands [pi, dpi | bc, dbc] -> those of its fill twin's tangent
    node (_app_lin): [pi, tables, dpi | bc, dbc]"""
    return list(args[:p.nP]) + list(tabs) + list(args[p.nP:])


def _ring_node(node, pp, pb):
    """the tangent node of a spawning call under reverse mode: its trailing operands are the tree adjoint's record,
    [stats] + [queue leaves] of the recording primal (_reverse_spawn.rec_primal; _bind_recorded)"""
    r = rec_primal(node.prog)
    Q = r.spawn.capacity
    ring = [jax.ShapeDtypeStruct((len(STATS),), jnp.int32)] + [
        jax.ShapeDtypeStruct((Q,) + tuple(a.shape), a.dtype) for a in r.in_avals()[r.nT:r.nT + r.nP]]
    return _tangent_node(node, pp, pb, ring)


def _bind_recorded(node, pi, bc):
    """-> (the primal outputs, the record) of a spawning call run as its recording primal"""
    N = pi[0].shape[0]
    o = bind_call(*pi, *[jnp.zeros((N,), jnp.int32)] * 4, *bc, node=node.derived(rec_primal(node.prog), "primal"))
    nt, nY = len(node.prog.out_tallies), node.prog.nY
    return o[:nt + 1 + nY], [o[nt]] + o[nt + 1 + nY:]


def _tangents_out(p, outs, touts):
    """map a tangent node's outputs ([float sum tallies'] + [stats] + [float results']) onto the primal outputs."""
    nt, tf, yf = len(p.out_tallies), p.float_outs, p.float_ys
    dt_it, dy_it = iter(touts[:len(tf)]), iter(touts[len(tf) + 1:])
    res = [next(dt_it) if j in tf else _zero(_aval(outs[j])) for j in range(nt)]
    res.append(_zero(_aval(outs[nt])))
    res += [next(dy_it) if j in yf else _zero(_aval(o)) for j, o in enumerate(outs[nt + 1:nt + 1 + p.nY])]
    return res


ad.primitive_jvps[tallymap_call_p] = _jvp


# ------------------------------------------------------------------------------------------- transpose
def _inst(c, shape, dtype):
    return jnp.zeros(shape, dtype) if _is_zero(c) else c


def _vjp_call(node, base, pi, bc, U_pi, U_bc, cts, N, ring=()):
    """cotangents of base's operands flagged U_pi / U_bc, given cotangents `cts` of ALL base outputs.  ring: the
    tree adjoint's record (a spawning base, _ring_node)."""
    if base.spawn is not None:          # reverse through spawn: the tree adjoint (one adjoint launch per generation)
        if len(ring) != base.nP + 5:    # ([stats] + the queue leaves of rec_primal(base))
            raise NotImplementedError("tallymap: reverse mode through spawn is supported for a spawning call's own "
                                      "first-order jvp only (no second order)")
        return tree_vjp(node, base, pi, bc, U_pi, U_bc, cts, N, ring)
    ot, tf, yf = base.out_tallies, base.float_outs, base.float_ys
    nt = len(ot)
    ya = base.y_avals()
    ct_t = []
    for j in tf:
        s = base.tallies[ot[j]]
        ct_t.append(_inst(cts[j], tuple(s.lead) + (s.S,), s.dtype))
    ct_y = [_inst(cts[nt + 1 + j], (N,) + tuple(ya[j].shape), ya[j].dtype) for j in yf]
    q = vjp_prog(base, tuple(U_pi), tuple(U_bc), dict(node.opts))   # (RV: rev_* options)
    tn = node.derived(q, "adjoint", base=base, pp=tuple(U_pi), pb=tuple(U_bc),
                      lin_pi=(False,) * base.nP + (True,) * len(yf),
                      lin_bc=(False,) * base.nB + (True,) * len(tf))
    outs = bind_call(*pi, *ct_y, *bc, *ct_t, node=tn)
    if q.trunc is not None:
        tr = outs.pop()                 # the replay's own truncation flags (max_steps)
        if any(not _is_zero(cts[j]) for j in tf):
            # a truncated call's TALLIES are NaN, so a gradient through one is NaN; one through per-item results
            # only stays exact.  The adjoint's own flags: no forward launch.  (_api._psel: a select, bitwise o when
            # not truncated -- a multiply by 1.0 flushes a subnormal on XLA:CPU --, whose tangent is NaN when
            # truncated: differentiated again, NaN * d stays NaN.)
            f = jnp.where(jnp.any(tr), np.nan, 1.0)
            outs = [_psel(o, f.astype(o.dtype)) if isfloat(o.dtype) else o for o in outs]
    nib = sum(U_bc)
    g_bc_it, g_pi_it = iter(outs[:nib]), iter(outs[nib + 1:])
    g_pi = [next(g_pi_it) if u else None for u in U_pi]
    g_bc = [next(g_bc_it).reshape(x.aval.shape if ad.is_undefined_primal(x) else jnp.shape(x)) if u else None
            for x, u in zip(bc, U_bc)]
    return g_pi, g_bc


def _transpose(cts, *args, node):
    p = node.prog
    U = [ad.is_undefined_primal(a) for a in args]
    lin = list(node.lin_pi) + list(node.lin_bc)
    if not node.linear or any(u and not l for u, l in zip(U, lin)):
        raise NotImplementedError("tallymap: transposing a tallymap call w.r.t. an operand it is not linear in "
                                  "(this is an internal error: please report it)")
    if all(_is_zero(c) for c in cts) or not any(U):
        return [None] * len(args)
    pi, bc = _split(node, args)
    N = (pi[0].aval.shape if ad.is_undefined_primal(pi[0]) else jnp.shape(pi[0]))[0]
    if node.kind == "tangent":
        # tangent map of `base` -> its transpose is the replay adjoint (vjp) of base w.r.t. the undefined tangents
        base = node.base
        nPb, nBb = base.nP, base.nB
        ip = [i for i, f in enumerate(node.pp) if f]
        ib = [i for i, f in enumerate(node.pb) if f]
        U_pi = [False] * nPb
        U_bc = [False] * nBb
        for k, i in enumerate(ip):
            U_pi[i] = ad.is_undefined_primal(pi[nPb + k])
        for k, i in enumerate(ib):
            U_bc[i] = ad.is_undefined_primal(bc[nBb + k])
        # tangent outputs = [float tallies'] + [stats] + [float results']: re-expand to all base outputs
        ot, tf, yf = base.out_tallies, base.float_outs, base.float_ys
        full = [None] * len(ot) + [None] + [None] * base.nY
        for c, j in zip(cts[:len(tf)], tf):
            full[j] = c
        for c, j in zip(cts[len(tf) + 1:], yf):
            full[len(ot) + 1 + j] = c
        ring = bc[nBb + len(ib):]                         # (a spawning base: the tree adjoint's record, _ring_node)
        g_pi, g_bc = _vjp_call(node, base, pi[:nPb], bc[:nBb], U_pi, U_bc, full, N, ring)
        res_pi = [None] * nPb + [g_pi[i] for i in ip]
        res_bc = [None] * nBb + [g_bc[i] for i in ib] + [None] * len(ring)
        return res_pi + res_bc
    if node.kind == "adjoint":
        # adjoint of `base` -> its transpose is the tangent map of base, fed with the cotangents of the adjoint's
        # outputs
        base = node.base
        nPb, nBb = base.nP, base.nB
        ip = [i for i, f in enumerate(node.pp) if f]
        ib = [i for i, f in enumerate(node.pb) if f]
        nib = len(ib)
        dpi = [_inst(c, (N,) + tuple(base.in_avals()[base.nT + i].shape), base.in_avals()[base.nT + i].dtype)
               for c, i in zip(cts[nib + 1:], ip)]
        dbc = []
        for c, i in zip(cts[:nib], ib):
            a = base.in_avals()[base.nT + nPb + i]
            dbc.append(_inst(c, (int(np.prod(a.shape, dtype=np.int64)),), a.dtype).reshape(a.shape))
        q = tangent_prog(base, node.pp, node.pb)
        ln = node.derived(q, "tangent", base=base, pp=node.pp, pb=node.pb,
                          lin_pi=(False,) * nPb + (True,) * len(ip), lin_bc=(False,) * nBb + (True,) * nib)
        touts = bind_call(*pi[:nPb], *dpi, *bc[:nBb], *dbc, node=ln)
        tf = base.float_outs
        g_ct = list(touts[:len(tf)])                      # -> cotangents of the adjoint node's tally-ct operands
        g_cy = list(touts[len(tf) + 1:])                  # -> cotangents of its per-item cy operands
        res_pi = [None] * nPb + [g if ad.is_undefined_primal(x) else None for g, x in zip(g_cy, pi[nPb:])]
        res_bc = [None] * nBb + [g if ad.is_undefined_primal(x) else None for g, x in zip(g_ct, bc[nBb:])]
        return res_pi + res_bc
    # any other linear node (lanes): the generic replay adjoint of its OWN item (linear in the undefined operands,
    # so the point at which they are evaluated does not matter: zeros)
    val = lambda x: jnp.zeros(x.aval.shape, x.aval.dtype) if ad.is_undefined_primal(x) else x
    U_pi, U_bc = U[:p.nP], U[p.nP:]
    g_pi, g_bc = _vjp_call(node, p, [val(x) for x in pi], [val(x) for x in bc], U_pi, U_bc, list(cts), N)
    return g_pi + g_bc


ad.primitive_transposes[tallymap_call_p] = _transpose


# ------------------------------------------------------------------------------------------- batching
def _batch(args, dims, *, node):
    r = _dual_lanes(args, dims, node, fused=False)
    if r is not None:
        return r
    bat = [d is not NM for d in dims]
    # general batching (jax.vmap of a call): one launch per batch member (full SIMT divergence per member, no
    # per-lane tally selects)
    idx = [k for k, b in enumerate(bat) if b]
    xs = [jnp.moveaxis(args[k], dims[k], 0) for k in idx]

    def one(sl):
        a = list(args)
        for k, v in zip(idx, sl):
            a[k] = v
        return bind_call(*a, node=node)
    outs = lax.map(one, xs)
    return list(outs), [0] * len(outs)


def _dual_lanes(args, dims, node, fused):
    """dual lanes: when only operands the node is LINEAR in are batched (tangent / cotangent lanes: jacfwd, jacrev,
    vmap of jvp / vjp), ONE kernel with T lanes per item.  fused: a fused jvp node whose primal operands are
    unbatched -> one kernel computing the primal once and T tangent lanes.  -> (outs, out dims) or None."""
    p = node.prog
    nP = p.nP
    if fused:
        fwd, pp, pb, chain = node.base
        lin_pi = (False,) * fwd.prog.nP + (True,) * sum(pp)
        lin_bc = (False,) * fwd.prog.nB + (True,) * sum(pb)
    else:
        lin_pi, lin_bc = node.lin_pi, node.lin_bc
    bat = [d is not NM for d in dims]
    lin = list(lin_pi) + list(lin_bc)
    mode = LANES
    if not any(lin) or any(b and not l for b, l in zip(bat, lin)) or mode == "off":
        return None
    size = next(a.shape[d] for a, d in zip(args, dims) if d is not NM)
    bpi, bbc = tuple(bat[:nP]), tuple(bat[nP:])
    if p.spawn is not None:     # spawned children carry per-lane tangents: every linear per-item leaf is laned
        bpi = tuple(b or l for b, l in zip(bpi, lin_pi))
    shared = (fwd.prog.nT, fwd.prog.nY) if fused else (0, 0)
    kern = mode == "auto" and node.backend == "auto"
    T = _balanced(size, min(size, mode) if isinstance(mode, int) else min(size, MAX_LANES) if kern else size)
    if kern:
        # see LANES_MAX_LOCAL: the kernel keeps T copies of every lane-dependent loop array in local memory.
        # Too big -> chunks of Tc < T lanes, one launch per chunk.  The lane state is LINEAR in T (every
        # lane-dependent value of the T-lane program is the unbatched one with a leading T axis), so it is measured
        # once on the UNBATCHED program and T is decided before the T-lane program is built: vmapping a large item
        # over T lanes only to measure it and throw it away was hours on an exact Geant4 port.
        lt0 = [s.kind != "spawn" and k >= shared[0] for k, s in enumerate(p.tallies)]
        m1 = _taint_max(p.cj.jaxpr, lt0 + list(bpi) + list(bbc), False)[0]
        if T * m1 >= LANES_MAX_LOCAL:
            T = min(T - 1, (LANES_MAX_LOCAL - 1) // m1)
            if T < 2:
                return None
            T = _balanced(size, T)
            if T * m1 >= LANES_MAX_LOCAL:
                return None
    q, lt, ly = dual_lanes_prog(p, T, bpi, bbc, shared)
    if fused:
        ln = node.derived(q, "fused_jvp", base=(fwd, pp, pb, chain + ((T, bpi, bbc),)), pp=pp, pb=pb)
    else:
        ln = node.derived(q, "dual_lanes", lin_pi=lin_pi, lin_bc=lin_bc)
    nC = -(-size // T)                                   # chunks of T lanes (the last one zero-padded)

    def lanes_of(x, ax):                                 # [.., size, ..] (lane axis ax) -> [nC, .., T, ..]
        if nC == 1:
            return x
        x = jnp.pad(x, [(0, nC * T - size) if i == ax else (0, 0) for i in range(x.ndim)])
        x = x.reshape(x.shape[:ax] + (nC, T) + x.shape[ax + 1:])
        return jnp.moveaxis(x, ax, 0)
    a2 = [lanes_of(jnp.moveaxis(x, d, 1), 1) if b and k < nP else lanes_of(jnp.moveaxis(x, d, 0), 0) if b else
          (jnp.broadcast_to(jnp.expand_dims(x, 1), (x.shape[0], T) + tuple(x.shape[1:])) if k < nP and bpi[k] else x)
          for k, (x, d, b) in enumerate(zip(args, dims, bat))]
    ot = p.out_tallies
    od = [0 if lt[k] else NM for k in ot] + [NM] + [1 if l else NM for l in ly]
    if nC == 1:
        return bind_call(*a2, node=ln), od
    ch = [k for k, b in enumerate(bat) if b]

    def one(xs):
        a3 = list(a2)
        for k, x in zip(ch, xs):
            a3[k] = x
        return bind_call(*a3, node=ln)
    outs = lax.map(one, [a2[k] for k in ch])
    res = []                                             # [nC, ..] -> the T-lane layout, lanes [:size]
    for o, d in zip(outs, od):
        if d is NM:
            res.append(o[0])                             # lane-invariant (primal, stats): identical in every chunk
        elif d == 0:
            res.append(o.reshape((nC * T,) + o.shape[2:])[:size])
        else:
            o = jnp.moveaxis(o, 0, 1)
            res.append(o.reshape((o.shape[0], nC * T) + o.shape[3:])[:, :size])
    return res, od


register_batcher(tallymap_call_p, _batch)


# Lanes vmap the item: a dense intermediate of S elements inside a loop becomes [T, S].  The kernel backend keeps such
# arrays in per-thread local memory; measured (L40S, 65k items): jacfwd(grad) of a walk gathering a 256-entry table
# (its replay adjoint scatters the table cotangent into a dense [256] array every step) -> lanes kernel with [2, 256]
# arrays: 6 KB stack frame, 95 ms vs 2.3 ms for one lane.  A particle-shower item with 129 lane-dependent elements
# per lane (L40S): T lanes in one kernel cost 1.34 / 1.99 / 2.27 / 2.57 x fwd for T = 1..4 but 14 / 23 / 32 x for
# T = 6 / 8 / 10
# (one launch per column: 2.2 + 1.2 (T-1) x).  On cuda the lane-dependent loop state is kept below LANES_MAX_LOCAL
# elements by splitting the lanes into chunks (one launch each); a single lane over the limit -> lax.map.
LANES_MAX_LOCAL = 512
# ... and at most MAX_LANES lanes per kernel (the guard sees the largest lane array, not the sum of many small lane
# values).  Measured (L40S, toy walk 1M items, jacrev of 256 outputs = 256 cotangent lanes of the adjoint): one
# kernel per chunk of 4 / 8 / 16 / 32 / 64 lanes 229 / 191 / 175 / 176 / 325 ms, all 256 at once 4.3 s, a folded
# batch (since removed) 533 ms; hessian 8x8 (8 lanes) 83 ms vs 102 ms folded.  A photon-transport jacfwd of 10
# parameters stays one kernel.
MAX_LANES = 16
# TEST-ONLY (tests patch it, like FUSE_JVP): 'auto' (MAX_LANES and the LANES_MAX_LOCAL guard for backend='auto', the
# kernel backend on either target; every lane in one call for backend='xla') | 'off' (never dual lanes) | 'force'
# (ignore the guard) | int (chunks of at most this many)
LANES = "auto"


def _balanced(size, cap):
    """lanes per chunk: the fewest chunks of at most `cap` lanes, sized evenly (26 lanes, cap 16 -> 13 + 13, not
    16 + 16 with 6 zero-padded: every chunk recomputes the primal, so padding costs a primal's worth of lanes).
    MEASURED (LUCiD recon jacfwd, L40S): one chunk costs the primal plus ~12 ms per column, and 20 or 26 columns
    cost the same two 16-lane passes."""
    return -(-size // -(-size // max(1, cap)))


def _taint_max(jaxpr, tin, in_loop):
    """(max size of a tainted first-order loop intermediate, taint of the outvars)."""
    from jax.extend.core import Literal
    tv = {v: t for v, t in zip(jaxpr.invars, tin)}
    m = 0
    for e in jaxpr.eqns:
        ti = [False if isinstance(v, Literal) else tv.get(v, False) for v in e.invars]
        name = e.primitive.name
        to = None
        if name == "while":
            w = while_parts(e)
            nc, nb = w.nc, w.nb
            car = ti[nc + nb:]
            for _ in range(len(car) + 1):
                mb, ob = _taint_max(w.body.jaxpr, ti[nc:nc + nb] + car, True)
                new = [a or b for a, b in zip(car, ob)]
                if new == car:
                    break
                car = new
            m = max(m, mb)
            to = car
        elif name == "scan":
            sc = scan_parts(e)
            nc, nk = sc.nconsts, sc.ncarry
            car = ti[nc:nc + nk]
            for _ in range(len(car) + 1):
                mb, ob = _taint_max(sc.body.jaxpr, ti[:nc] + car + ti[nc + nk:], True)
                new = [a or b for a, b in zip(car, ob[:nk])]
                if new == car:
                    break
                car = new
            m = max(m, mb)
            to = car + ob[nk:]
        elif name == "cond":
            outs = [_taint_max(b.jaxpr, ti[1:], in_loop) for b in cond_branches(e)]
            m = max([m] + [o[0] for o in outs])
            to = [any(o[1][j] for o in outs) or ti[0] for j in range(len(e.outvars))]
        elif call_jaxpr(e) is not None:
            mb, to = _taint_max(call_jaxpr(e).jaxpr, ti, in_loop)
            m = max(m, mb)
        elif subjaxprs(e):
            to = [any(ti)] * len(e.outvars)
            if any(ti):
                m = max([m] + [_largest_loop_array(sj.jaxpr, in_loop) for sj in subjaxprs(e)])
        else:
            to = [any(ti)] * len(e.outvars)
            if in_loop and any(ti) and name != "tallymap_emit":
                for v in e.outvars:
                    sh = getattr(v.aval, "shape", ())
                    m = max(m, int(np.prod(sh, dtype=np.int64)) if sh else 1)
        for v, t in zip(e.outvars, to):
            tv[v] = t
    return m, [False if isinstance(v, Literal) else tv.get(v, False) for v in jaxpr.outvars]


def _largest_loop_array(jaxpr, in_loop=False):
    m = 0
    for e in jaxpr.eqns:
        subs = subjaxprs(e)
        if in_loop and not subs and e.primitive.name != "tallymap_emit":     # first-order, non-tally intermediates
            for v in e.outvars:
                sh = getattr(v.aval, "shape", ())
                m = max(m, int(np.prod(sh, dtype=np.int64)) if sh else 1)
        loop = in_loop or e.primitive.name in ("while", "scan")
        for sj in subs:
            m = max(m, _largest_loop_array(sj.jaxpr, loop))
    return m


# ------------------------------------------------------------------------------------------- fused jvp
# jax.jvp of a tallymap call that returns the primal too would otherwise run two kernels (primal node + tangent node;
# the tangent kernel recomputes the primal internally).  The fused_jvp node is jax.jvp(item) itself: ONE kernel.  It is
# not linear, so wherever JAX partially evaluates it (linearize / grad / vjp, jax.checkpoint, scan/cond/pjit partial
# eval) the two rules below split it back into a KNOWN primal node and a STAGED tangent node (the unfused design), and
# its batching rule unfuses too (jacfwd etc. are unchanged).  These are the two legacy registries
# pe.custom_partial_eval_rules and pe.partial_eval_jaxpr_custom_rules (present on every tested version; if a JAX
# release drops them, set FUSE_JVP = False and everything keeps working: two kernels per jvp).
FUSE_JVP = True               # (tests may set tallymap._primitive.FUSE_JVP = False to exercise the two-node design)


def _fused_layout(p):
    """fused_jvp outputs = [primal sums (nt)] [tangent sums (ntf)] [stats] [primal results (nY)]
    [tangent results (nyf)];
    -> (indices of the primal outputs, indices of the tangent outputs) in the fused output list."""
    nt, ntf, nY, nyf = len(p.out_tallies), len(p.float_outs), p.nY, len(p.float_ys)
    prim = list(range(nt)) + [nt + ntf] + list(range(nt + ntf + 1, nt + ntf + 1 + nY))
    tan = list(range(nt, nt + ntf)) + list(range(nt + ntf + 1 + nY, nt + ntf + 1 + nY + nyf))
    return prim, tan


def _fused_node(node, pp, pb):
    p = node.prog
    q = jvp_prog(p, pp, pb)
    return node.derived(q, "fused_jvp", base=(node, pp, pb, ()), pp=pp, pb=pb)


def _fused_parts(jn):
    """-> (primal node, tangent node, primal operand positions).  base = (primal node, pp, pb, lanes chain): a fused_jvp
    node batched into dual lanes (_dual_lanes) keeps the chain of (T, bpi, bbc) so that its tangent part is the same
    dual_lanes node.  A one-pass Records program (p.app): the tangent node of its fill twin (_app_lin), whose
    operands are the fused node's with the twin's tables inserted after the primal per-item operands (_app_args)."""
    fwd, pp, pb, chain = jn.base
    p = fwd.prog
    if p.app is not None:
        nPj = p.nP + sum(pp)
        return fwd, _app_lin(fwd, pp, pb, chain), list(range(p.nP)) + list(range(nPj, nPj + p.nB))
    ln = jn.__dict__.get("_lin")
    if ln is None:
        ln = _tangent_node(fwd, pp, pb)
        for T, bpi, bbc in chain:
            ln = ln.derived(dual_lanes_prog(ln.prog, T, bpi, bbc)[0], "dual_lanes", lin_pi=ln.lin_pi, lin_bc=ln.lin_bc)
        object.__setattr__(jn, "_lin", ln)
    nPj = p.nP + sum(pp)
    pos = list(range(p.nP)) + list(range(nPj, nPj + p.nB))
    return fwd, ln, pos


def _assemble(p, outs, touts):
    prim_idx, tan_idx = _fused_layout(p)
    ntf = len(p.float_outs)
    res = [None] * (len(prim_idx) + len(tan_idx))
    for j, o in zip(prim_idx, outs):
        res[j] = o
    for j, o in zip(tan_idx, list(touts[:ntf]) + list(touts[ntf + 1:])):
        res[j] = o
    return res


def _fused_jvp(primals, tangents, *, node):
    # second order through a fused_jvp node: the generic rule on its own prog (jvp of jvp(item))
    return _jvp(primals, tangents, node=node)


def _fused_batch(args, dims, *, node):
    fwd, pp, pb, _ = node.base
    nPj = fwd.prog.nP + sum(pp)
    if all(dims[i] is NM for i in list(range(fwd.prog.nP)) + list(range(nPj, nPj + fwd.prog.nB))):
        r = _dual_lanes(args, dims, node, fused=True)        # jacfwd / vmap of jvp: ONE kernel, primal + T lanes
        if r is not None:
            return r
    fwd, ln, pos = _fused_parts(node)
    p = fwd.prog
    pd = [dims[i] for i in pos]
    if all(d is NM for d in pd):
        outs, od = bind_call(*[args[i] for i in pos], node=fwd), [NM] * (len(p.out_tallies) + 1 + p.nY)
    else:
        outs, od = (_fused_batch if fwd.kind == "fused_jvp" else _batch)([args[i] for i in pos], pd, node=fwd)
    if p.app is not None:               # (the twin's tables: from the primal launch(es), batched like its counts)
        nt = len(p.out_tallies)
        cd = [od[nt + 1 + cy] for _, _, cy in p.app[1]]
        tabs = _R.tables(p, [jnp.moveaxis(o, d, 0) if d is not NM and k in [nt + 1 + cy for _, _, cy in p.app[1]]
                             else o for k, (o, d) in enumerate(zip(outs, od))])
        td0 = [NM if d is NM else 0 for d in cd for _ in (0, 1)]
        touts, td = _batch(_app_args(p, list(args), tabs), _app_args(p, list(dims), td0), node=ln)
    else:
        touts, td = _batch(list(args), list(dims), node=ln)
    return _assemble(p, outs, touts), _assemble(p, od, td)


def _fused_transpose(cts, *args, node):
    raise NotImplementedError("tallymap: a fused jvp node reached transposition without partial evaluation (internal "
                              "error: please report it)")


def _fused_pe(trace, *tracers, node):
    """JaxprTrace (linearize / vjp / partial_eval_jaxpr_nounits): primal operands known, some tangent unknown ->
    known primal node + staged tangent node (residuals = the operands); otherwise the default."""
    fwd, ln, pos = _fused_parts(node)
    kn = [t.pval.get_known() for t in tracers]
    if all(k is not None for k in kn) or any(kn[i] is None for i in pos):
        return trace.default_process_primitive(tallymap_jvp_p, tracers, dict(node=node))
    _, pp, pb, chain = node.base
    if fwd.prog.spawn is not None and fwd.kind == "primal" and not chain:   # the tree adjoint's record: _ring_node
        rn = node.__dict__.get("_ring")
        if rn is None:
            rn = _ring_node(fwd, pp, pb)
            object.__setattr__(node, "_ring", rn)
        nP = fwd.prog.nP
        outs, ring = _bind_recorded(fwd, [kn[i] for i in pos[:nP]], [kn[i] for i in pos[nP:]])
        touts = trace.default_process_primitive(tallymap_call_p, list(tracers) + [trace.new_const(r) for r in ring],
                                                dict(node=rn))
        return _assemble(fwd.prog, [trace.new_const(o) for o in outs], touts)
    outs = bind_call(*[kn[i] for i in pos], node=fwd)
    if fwd.prog.app is not None:        # one-pass Records: the twin's tables (the primal's counts) are residuals
        tabs = [trace.new_const(t) for t in _R.tables(fwd.prog, outs)]
        touts = trace.default_process_primitive(tallymap_call_p, _app_args(fwd.prog, list(tracers), tabs),
                                                dict(node=ln))
        return _assemble(fwd.prog, [trace.new_const(o) for o in outs], touts)
    touts = trace.default_process_primitive(tallymap_call_p, tracers, dict(node=ln))
    return _assemble(fwd.prog, [trace.new_const(o) for o in outs], touts)


def _fused_pe_custom(saveable, unks_in, inst_in, eqn):
    """partial_eval_jaxpr_custom (jax.checkpoint / remat, scan & cond inside remat): same split at the eqn level."""
    from jax.extend.core import Literal
    node = eqn.params["node"]
    fwd, ln, pos = _fused_parts(node)
    n = len(eqn.outvars)
    res_of = lambda vs, insts: [v for v, i in zip(vs, insts) if not isinstance(v, Literal) and not i]
    if not any(unks_in):          # all known: keep it known, its outputs saved (correct for every policy)
        return eqn, None, [False] * n, [False] * n, []
    if any(unks_in[i] for i in pos):                 # primal unknown: everything staged
        return None, eqn, [True] * n, [True] * n, res_of(eqn.invars, inst_in)
    prim_idx, tan_idx = _fused_layout(fwd.prog)
    ntf = len(fwd.prog.float_outs)
    _, pp, pb, chain = node.base
    if fwd.prog.app is not None:        # one-pass Records (_fused_pe): the known side is a closed call returning the
        # primal outputs + the fill twin's tables, which become residuals of the staged twin tangent node
        from jax.extend.core import Var
        from jax.extend.core.primitives import closed_call_p
        pin = [eqn.invars[i] for i in pos]
        cj = jax.make_jaxpr(lambda *a: (lambda o: list(o) + _R.tables(fwd.prog, o))(bind_call(*a, node=fwd)))(
            *[jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in pin])
        tabs = [Var(a) for a in cj.out_avals[len(prim_idx):]]
        known = eqn.replace(primitive=closed_call_p, invars=pin, outvars=[eqn.outvars[j] for j in prim_idx] + tabs,
                            params=dict(call_jaxpr=cj))
        drop = drop_var(eqn.outvars[prim_idx[len(fwd.prog.out_tallies)]].aval)
        tvars = [eqn.outvars[j] for j in tan_idx]
        staged = eqn.replace(primitive=tallymap_call_p, outvars=tvars[:ntf] + [drop] + tvars[ntf:],
                             params=dict(node=ln), invars=_app_args(fwd.prog, list(eqn.invars), tabs))
        unk = [j in tan_idx for j in range(n)]
        return known, staged, unk, list(unk), res_of(pin, [inst_in[i] for i in pos]) + tabs
    _, pp, pb, chain = node.base
    if fwd.prog.spawn is not None and fwd.kind == "primal" and not chain:   # the tree adjoint's record (_fused_pe):
        # the known side runs the recording primal (a closed call: its outputs + the record), the record becomes
        # a residual, and the staged side is the ring tangent node
        from jax.extend.core import Var
        from jax.extend.core.primitives import closed_call_p
        rn = node.__dict__.get("_ring")
        if rn is None:
            rn = _ring_node(fwd, pp, pb)
            object.__setattr__(node, "_ring", rn)
        nP, pin = fwd.prog.nP, [eqn.invars[i] for i in pos]
        cj = jax.make_jaxpr(lambda *a: (lambda o, r: list(o) + list(r))(*_bind_recorded(fwd, a[:nP], a[nP:])))(
            *[jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in pin])
        ring = [Var(a) for a in cj.out_avals[len(prim_idx):]]
        known = eqn.replace(primitive=closed_call_p, invars=pin, outvars=[eqn.outvars[j] for j in prim_idx] + ring,
                            params=dict(call_jaxpr=cj))
        drop = drop_var(eqn.outvars[prim_idx[len(fwd.prog.out_tallies)]].aval)
        tvars = [eqn.outvars[j] for j in tan_idx]
        staged = eqn.replace(primitive=tallymap_call_p, outvars=tvars[:ntf] + [drop] + tvars[ntf:],
                             params=dict(node=rn), invars=list(eqn.invars) + ring)
        unk = [j in tan_idx for j in range(n)]
        return known, staged, unk, list(unk), res_of(pin, [inst_in[i] for i in pos]) + ring
    known = eqn.replace(primitive=tallymap_call_p, invars=[eqn.invars[i] for i in pos],
                        outvars=[eqn.outvars[j] for j in prim_idx], params=dict(node=fwd))
    # the tangent node has its own stats output: give it a fresh (dropped) var (reusing the fused node's stats var is
    # wrong),
    # so build its outvars as [tangent sums] + [a dropped var] + [tangent results]
    drop = drop_var(eqn.outvars[prim_idx[len(fwd.prog.out_tallies)]].aval)
    tvars = [eqn.outvars[j] for j in tan_idx]
    staged = eqn.replace(primitive=tallymap_call_p, outvars=tvars[:ntf] + [drop] + tvars[ntf:], params=dict(node=ln),
                         invars=list(eqn.invars))
    unk = [False] * n
    for j in tan_idx:
        unk[j] = True
    return known, staged, unk, list(unk), res_of([eqn.invars[i] for i in pos], [inst_in[i] for i in pos])


ad.primitive_jvps[tallymap_jvp_p] = _fused_jvp
ad.primitive_transposes[tallymap_jvp_p] = _fused_transpose
register_batcher(tallymap_jvp_p, _fused_batch)
_pe.custom_partial_eval_rules[tallymap_jvp_p] = _fused_pe
_pe.partial_eval_jaxpr_custom_rules[tallymap_jvp_p] = _fused_pe_custom
