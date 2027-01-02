"""tm.fma(a, b, c) = a*b + c rounded ONCE, for float64, as a JAX primitive.

XLA has no such operation and may or may not fuse a multiply and an add on its own.  On a CUDA GPU this is one
instruction (__fma_rn), in the CPU kernel the C function.  Under XLA (backend="xla", or a call outside tm.vmap) it is
computed from ordinary float64 operations with the algorithm of Boldo and Melquiond, "Emulation of FMA and correctly rounded sums: proved algorithms using rounding to
odd", IEEE Trans. Comp. 57(4), 2008.  All give the same bits while |a|, |b| < 2^996, a*b does not overflow and its
error term is not below the normal range (|a*b| > 2^-969, or a*b = 0); outside that only the kernels are right.
"""
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, mlir

from ._compat import NM, register_batcher

fma_p = Primitive("tm_fma")


def fma(a, b, c):
    """a*b + c rounded once (float64; the operands are broadcast)."""
    a, b, c = (jnp.asarray(v) for v in (a, b, c))
    for v in (a, b, c):
        if v.dtype != jnp.float64 and not v.weak_type:
            raise TypeError(f"tm.fma takes float64, not {v.dtype}")
    a, b, c = jnp.broadcast_arrays(*(v.astype(jnp.float64) for v in (a, b, c)))
    if a.dtype != jnp.float64:
        raise TypeError("tm.fma needs float64: set jax_enable_x64")
    return fma_p.bind(a, b, c)


def _emulated(a, b, c):
    a, b, c = lax.optimization_barrier((a, b, c))         # else XLA copies cheap operands into every use

    def split(x):
        t = 134217729.0 * x
        h = t - (t - x)
        return h, x - h

    def two_sum(x, y):
        s = x + y
        t = s - x
        return s, (x - (s - t)) + (y - t)

    def bits(x):
        return lax.bitcast_convert_type(x, jnp.uint64)
    (ah, al), (bh, bl), p = split(a), split(b), a * b
    e = (((ah * bh - p) + ah * bl) + al * bh) + al * bl
    th, tl = two_sum(c, p)
    s, r = two_sum(tl, e)
    u = bits(s)                                           # s rounded to odd
    outward = ((u ^ bits(r)) >> np.uint64(63)) ^ np.uint64(1)
    u = jnp.where((r != 0.0) & (u & np.uint64(1) == 0), u + (outward + outward - np.uint64(1)), u)
    y = th + lax.bitcast_convert_type(u, jnp.float64)
    return jnp.where(y == 0.0, th, y)


def _batch(args, dims):
    n = next(x.shape[d] for x, d in zip(args, dims) if d is not NM)
    args = [jnp.broadcast_to(x, (n,) + x.shape) if d is NM else jnp.moveaxis(x, d, 0)
            for x, d in zip(args, dims)]
    return fma_p.bind(*args), 0


def _jvp(primals, tangents):
    a, b, _ = primals
    da, db, dc = (ad.instantiate_zeros(t) for t in tangents)
    return fma_p.bind(*primals), da * b + a * db + dc


fma_p.def_impl(lambda *x: _emulated(*x))
fma_p.def_abstract_eval(lambda a, b, c: ShapedArray(a.shape, a.dtype))
mlir.register_lowering(fma_p, mlir.lower_fun(_emulated, multiple_results=False))
register_batcher(fma_p, _batch)
ad.primitive_jvps[fma_p] = _jvp
