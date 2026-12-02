"""tm.diagnostics(): the ONE place to look when something is wrong (and what a bug report should contain).

    tm.diagnostics()                       # environment + the host-side counters + the last programs / kernels
    tm.diagnostics(f, *args)               # ... and what jax.jit(f).lower(*args) builds: item jaxprs, cuda kernels
    tm.diagnostics(reset=True)             # read, then clear the counters and the history
    tm.history()                           # cheap: the last programs' closed_over_floats and the kernel records

Keys:
  versions   tallymap / jax / jaxlib / numpy / python
  env        TALLYMAP_CACHE, JAX_PLATFORMS, XLA_FLAGS, CUDA_VISIBLE_DEVICES (when set), machine
  platform   jax.default_backend(), devices; on a GPU: name, compute capability, driver
  cuda       compiler (the NVRTC build), cubin cache directory (on a GPU)
  host       the CPU target: host C++ compiler and -march=native identity, kernel cache directory, threads
  reverse    single = whether the last adjoint built is the single-loop one (T3), and if not why not;
             tree   = stats of the last tree adjoint (reverse through spawn), filled only by tm.vmap(...,
                      rev_stats=True) calls (a host callback costs jax.jit's C++ fast path): generations, children,
                      launches, generation_overflow, drop_risk, replay_mismatch (any of the last three -> NaN
                      gradient)
  programs   the last item programs bound by tm.vmap: tag, item jaxpr (text), and closed_over_floats: [(shape,
             dtype, size)] of the FLOAT constants the item function closed over, the values a derivative cannot reach
             (a constant's tangent is zero, silently): anything you differentiate must be an argument
  kernels    the last kernels used: tag, target ('cuda' | 'cpu'), schedule, binary hash, cached source (.cu / .cc),
             primitives, compile seconds, and once a cuda kernel has run `resources`: registers and local memory
             per thread, static shared memory, resident blocks per SM, and the local memory the CUDA driver reserves
             for every resident thread outside JAX's pool (local_reserved_gib: what an out-of-memory error at launch
             is about)
With f: `programs` / `kernels` are those of f only (JAX's caches are cleared first so that everything is re-traced
and re-lowered), plus `stablehlo_sha256` of the lowered program's text (from JAX 0.6.2 a host callback lowers
without the address of the Python callable, so the text of one program is the same on every lowering).
"""
import collections
import contextlib
import hashlib
import os
import platform
import sys
import weakref

import jax
import numpy as np

from ._rewrite import isfloat

# (the kernel backend is imported inside the functions that read it: it imports _api, which imports this module)
HISTORY = 16
PROGRAMS = collections.deque(maxlen=HISTORY)       # (tag, jaxpr object) of item programs bound by tm.vmap
KERNELS = collections.deque(maxlen=HISTORY)        # dicts recorded by backends/kernel.kernel()
_CAPTURE = []                                      # active diagnostics(f, ...) captures: dict(programs=, kernels=)
# reverse-mode instrumentation (record_reverse): build = what the last vjp_prog built (its sparse / dense tables,
# its checkpointed loops: tests and benchmarks read it), single = its single-loop decision, tree = the stats of the
# tree adjoints run with rev_stats=True
REVERSE = dict(build={}, single={}, tree=[])


def record_program(prog):
    # the jaxpr OBJECT, printed only when diagnostics() is read: str(jaxpr) at every bind was 102 s of a 260 s fully
    # cached build on DTRAX (JAX's pretty-printer).  Weakly, and of the constants only their shapes and dtypes: the
    # history must not keep a program (and the arrays its item closed over: on JAX 0.12 the jaxpr refers to them too)
    # alive past tallymap's caches.
    rec = dict(tag=prog.tag, jaxpr=weakref.ref(prog.cj.jaxpr), floats=float_consts(prog.cj.consts))
    PROGRAMS.append(rec)
    for c in _CAPTURE:
        c["programs"].append(rec)


def _render(rec):
    """a program record as returned by diagnostics(): the jaxpr as text and the float constants (built now, not at
    bind time)."""
    j = rec["jaxpr"]()
    return dict(tag=rec["tag"], jaxpr="(freed with tallymap's caches)" if j is None else str(j),
                closed_over_floats=rec["floats"])


def float_consts(consts):
    """[(shape, dtype, size)] of the FLOAT ones among an item program's constants: the values its item function
    closed over, which a derivative cannot reach (a constant's tangent is zero, silently)."""
    out = []
    for c in consts:
        dt = c.dtype if hasattr(c, "dtype") else np.asarray(c).dtype
        if isfloat(dt):
            sh = tuple(np.shape(c))
            out.append((sh, str(dt), int(np.prod(sh, dtype=np.int64))))
    return out


def record_reverse(kind, rec):
    """kind 'build' / 'single': replace that record; 'loop': append a checkpointed loop to build['loops']; 'tree':
    append a tree adjoint's stats."""
    if kind == "loop":
        REVERSE["build"].setdefault("loops", []).append(rec)
    elif kind == "tree":
        REVERSE["tree"].append(rec)
        del REVERSE["tree"][:-HISTORY]          # (only the last is read: bounded)
    else:
        REVERSE[kind].clear()
        REVERSE[kind].update(rec)


def record_kernel(rec):
    KERNELS.append(rec)
    for c in _CAPTURE:
        c["kernels"].append(rec)


@contextlib.contextmanager
def _capture():
    c = dict(programs=[], kernels=[])
    _CAPTURE.append(c)
    try:
        yield c
    finally:
        _CAPTURE.remove(c)


def history():
    """-> dict(programs=[dict(tag, closed_over_floats)], kernels=[kernel records]): the history diagnostics() reports
    (the last HISTORY item programs bound by tm.vmap and the last kernels used, oldest first), without its cost: no
    jaxpr is rendered (JAX's printer: see record_program), no environment, GPU or compiler is probed, and no kernel
    resources are queried.  history()["programs"][-1]["closed_over_floats"] is what the last tm.vmap
    call's item function closed over; history()["kernels"][i]["schedule"] the schedule kernel i ran."""
    return dict(programs=[dict(tag=r["tag"], closed_over_floats=r["floats"]) for r in PROGRAMS],
                kernels=[dict(r) for r in KERNELS])


def _versions():
    import jaxlib

    from . import __version__  # (here: the package imports this module before it sets __version__)
    return dict(tallymap=__version__, jax=jax.__version__, jaxlib=getattr(jaxlib, "__version__", "?"),
                numpy=np.__version__, python=sys.version.split()[0])


_PLATFORM = {}


def _platform():
    if _PLATFORM:
        return dict(_PLATFORM)
    d = dict(backend=jax.default_backend(), devices=[str(x) for x in jax.devices()])
    if jax.default_backend() == "gpu":
        dev = jax.devices()[0]
        d.update(gpu=dev.device_kind, compute_capability=getattr(dev, "compute_capability", None))
        try:
            import subprocess
            d["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                         capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        except Exception:
            d["driver"] = None
    _PLATFORM.update(d)
    return d


def _cuda():
    try:
        from .backends.kernel import compile as C
        return dict(compiler=C.compiler_identity(), cache_dir=C.cache_dir())
    except Exception as e:                                   # no CUDA toolchain on this machine
        return dict(error=f"{type(e).__name__}: {e}")


def _host():
    """the CPU target: the host compiler build and -march=native target identity, and the thread count."""
    try:
        from .backends.kernel import compile as C
        from .backends.kernel import host as H
        omp = os.environ.get("OMP_NUM_THREADS", "")
        n = int(omp) if omp.isdigit() and int(omp) > 0 else len(os.sched_getaffinity(0))
        return dict(compiler=H.compiler_identity(), cache_dir=os.path.join(C.cache_dir(), "host"), threads=n)
    except Exception as e:                                   # no host C++ compiler on this machine
        return dict(error=f"{type(e).__name__}: {e}")


def _reverse():
    t = REVERSE["tree"]
    return dict(single=dict(REVERSE["single"]), tree=t[-1] if t else None)


def diagnostics(fn=None, *args, reset=False, **kwargs):
    """-> dict (see the module docstring).  fn, args: also lower jax.jit(fn)(*args, **kwargs) and report its
    programs / kernels.  reset: clear the counters and the history after reading them."""
    d = dict(versions=_versions(), platform=_platform(), env=_env(),
             cuda=_cuda() if jax.default_backend() == "gpu" else None, host=_host(), reverse=_reverse())
    if fn is not None:
        jax.clear_caches()
        with _capture() as c:
            low = jax.jit(fn).lower(*args, **kwargs)
        txt = low.as_text()
        d.update(programs=[_render(r) for r in c["programs"]], kernels=c["kernels"],
                 stablehlo_sha256=hashlib.sha256(txt.encode()).hexdigest())
    else:
        d.update(programs=[_render(r) for r in PROGRAMS], kernels=list(KERNELS))
    d["kernels"] = [_with_resources(k) for k in d["kernels"]]
    if reset:
        for r in REVERSE.values():
            r.clear()
        PROGRAMS.clear()
        KERNELS.clear()
    return d


def _with_resources(rec):
    """a kernel record plus sj_main's measured resources (registers, local memory, occupancy, the driver's
    local-memory reservation) once the kernel has run; the record is not modified."""
    if "kid" not in rec or rec.get("target") == "cpu":
        return rec
    from .backends.kernel.compile import kernel_info
    info = kernel_info(rec["kid"])
    return dict(rec, resources=info) if info is not None else rec


def _env():                                                    # the environment variables that matter
    keys = ("TALLYMAP_CACHE", "JAX_PLATFORMS", "XLA_FLAGS", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "CXX")
    return {k: os.environ.get(k) for k in keys if os.environ.get(k) is not None} | {"machine": platform.machine()}
