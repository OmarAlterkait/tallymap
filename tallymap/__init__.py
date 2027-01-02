"""tallymap: jax.vmap for divergent per-item loops whose results are sums ("tallies").

    import tallymap as tm

    @tm.vmap(outputs={"Q": tm.Sum((n_sens,))}, in_axes=(0, None), max_steps=64)
    def transport(t, photon, tables):          # ONE item; t is its Tally
        ...  t = t.add("Q", sensor, w)  ...     # thread t through loops like a PRNG key
        return t, final_time                    # or just `t`
    res = transport(photons, tables)            # res.outputs["Q"], res.per_item, res.truncated, res.stats

The meaning of a tm.vmap function is jax.vmap(item) followed by a sum over items; every JAX transformation works on
it.  See README.md and docs/.
"""
from . import _primitive  # noqa: F401  (registers tallymap_call / tallymap_jvp and their rules)
from ._api import Queue, Records, Result, Sum, UnsupportedError, vmap
from ._compare import reference
from ._compat import TESTED_JAX, _check_jax_version
from ._diagnostics import diagnostics, history
from ._fma import fma
from ._memory import OutputMemory, call_memory, cell_bytes, max_cells, output_memory
from ._rewrite import TallyError
from ._tally import Tally, group_key


def supported_primitives():
    """-> [dict(name, how)]: every primitive the kernel backend compiles, and how ('rule' | 'canonicalised' |
    'tally').  Anything else raises UnsupportedError on cuda; the xla backend runs every JAX primitive.
    The same table: docs/primitives.md."""
    from .backends.kernel.census import supported_primitives as f
    return f()


def clear_caches():
    """Free what tallymap's caches hold: the item programs (tm.vmap's), the compiled eager launches, the kernel
    backend's loaded kernels, and the diagnostics history; then jax.clear_caches().  A cached program keeps the
    arrays its item function closed over alive (they are its constants) until it is evicted: up to 64 programs, 64
    eager launches and 256 kernels.  A loop that closes over a new large array per call can call this to free them.
    The next call of each function traces and compiles again (kernels from the disk cache)."""
    from . import _api, _diagnostics
    from . import _primitive as P
    from .backends import kernel as K
    for c in (_api._PROGS, P._EAGER, K._KERNELS, _diagnostics.PROGRAMS):
        c.clear()
    import jax
    jax.clear_caches()


__version__ = "0.9.7"
_check_jax_version()       # one warning at import, only when JAX is newer than the newest tested version
__all__ = ["vmap", "fma", "Sum", "Queue", "Records", "Result", "Tally", "reference", "diagnostics", "history",
           "supported_primitives", "TallyError", "UnsupportedError", "TESTED_JAX", "cell_bytes", "max_cells",
           "output_memory", "OutputMemory", "call_memory", "clear_caches", "group_key"]
