# tallymap

`jax.vmap` for per-item loops of different lengths whose results are sums.

You write an ordinary JAX function of ONE item (one photon, one walker, one trajectory) with its own
`lax.while_loop`, its own trip count and its own `jax.random` draws. `tm.vmap` maps it over N independent items
whose results go into commutative sums, called tallies. On an NVIDIA GPU the item compiles to one CUDA kernel in
which each thread runs one item for exactly as many steps as that item needs, then claims the next; on the CPU the
same kernel is compiled for the host. It is one JAX primitive, so `jit`, `vmap`, `grad`, `jvp`, `jacfwd`,
`jacrev`, `hessian`, `checkpoint` and sharded `jit` work on it, and the result means exactly `jax.vmap(item)`
followed by a sum.

What it gives you that plain JAX does not:

- **Divergent loops at the cost of the average item, not the longest.**
- **Reverse mode through `lax.while_loop`**, which plain JAX cannot differentiate at all. tallymap replays each
  item from its inputs, so gradient memory does not grow with the trip count and there is no step cap.

Requirements: Linux, Python >= 3.10, JAX >= 0.6.2. The kernel backend needs a C++17 compiler, and on a GPU CUDA 12
with NVRTC and compute capability 7.0 or newer; `backend='xla'` (plain JAX) runs anywhere JAX does. The tested
JAX versions are `tm.TESTED_JAX`, the tested GPUs are in `docs/maintenance.md`.

## Install

```
pip install "tallymap @ git+https://github.com/OmarAlterkait/tallymap@v0.10.0"         # CPU
pip install "tallymap[cuda] @ git+https://github.com/OmarAlterkait/tallymap@v0.10.0"   # + JAX's CUDA 12 plugin
```

Pin a tag: until 1.0 a minor release may change the API (`CHANGELOG.md` lists every change). The C++ compiler
(`$CXX` if set) builds the `jax.ffi` launch shim once per toolchain, and on the CPU each program's kernel (cached on
disk, in `TALLYMAP_CACHE`, default `~/.cache/tallymap`).

## Quickstart

```python
import jax, jax.numpy as jnp
from jax import lax
import tallymap as tm

NB = 16                                                    # histogram bins

def walker(t, x, key, theta):
    """ONE item.  t is its Tally: thread it through the loop like a PRNG key."""
    def body(c):
        k, x, t = c
        u = jax.random.uniform(jax.random.fold_in(key, k))
        t = t.add("hist", (x * NB).astype(jnp.int32), theta * (1.0 - x))
        return k + 1, x * (0.5 + 0.5 * u), t
    k, x, t = lax.while_loop(lambda c: c[1] > 0.05, body, (0, x, t))
    return t, k                                            # the Tally, plus an optional per-item result

f = tm.vmap(walker, outputs={"hist": tm.Sum((NB,))}, in_axes=(0, 0, None), max_steps=100)

N = 10_000
xs = jnp.linspace(0.1, 0.99, N)
keys = jax.random.split(jax.random.PRNGKey(0), N)
theta = jnp.float32(2.0)

res = jax.jit(f)(xs, keys, theta)
print(res.outputs["hist"], res.per_item.mean(), res.stats)
g = jax.jit(jax.grad(lambda th: f(xs, keys, th).outputs["hist"].sum()))(theta)
```

`examples/quickstart.py` is this program with its checks. Every function, option and `stats` key is in
**`docs/api.md`**.

**The rules of a Tally.** `t = t.add(name, index, value)` returns a NEW Tally. Tallies are write-only and used
linearly: no reads, no forks, no dropped results. A violation raises `tm.TallyError` when the function is traced.
`index` is an int array (a flat index for a 1-D output) or a tuple of int arrays, one per output dimension; a
`Sum((N, K))` indexed by `(item_id, slot)` gives each item its own K-element result.

## Good and bad fits

Good: many independent items whose loop lengths depend on the data, results that are sums, gradients through
those loops. Interacting systems work when each time step is one call (an outer `lax.scan` over steps, the
interaction between calls in plain JAX); items reading each other or a tally inside one call raise `TallyError`.

Bad: a per-item dense state (a D x D matrix per item), per-step trajectories as the output, a single item.
Measured speed against plain JAX: `docs/performance.md` (GPU tables on an L40S with JAX 0.5.3, below the
supported floor; the CPU table on an EPYC 7713 with JAX 0.6.2; each states its caveats).

## Correctness rules

- **Resource limits poison, never truncate silently.** A call deviates from `jax.vmap(item)` + sum only where a
  tallymap limit intervenes: `max_steps` (default None: no limit; set it generously as a safety net) and the
  spawn `Queue` capacity. Then every float tally of the call is NaN and `stats` says which limit
  (`n_truncated`, `children_dropped`). Integer tallies cannot be NaN: check the counters. A deliberate budget
  belongs in the loop condition (`alive & (step < K)`), which is exact JAX semantics.
- **Out-of-range emit indices are dropped**, as JAX's scatter drops them, and counted in
  `stats['dropped_emits']`. A non-zero count is almost always an off-by-one in the binning.
- **Float sums.** A plain float32 `Sum` accumulates in an order that varies, so forward and reverse mode agree to
  the accumulation error only. `Sum(..., fixed_point=True)` of float32 is exact: each bin is the correctly rounded
  sum of every finite value emitted into it, bitwise the same in any order, on both backends, in every AD mode (a
  non-finite emit makes its bin NaN). For other dtypes `fixed_point=True` is fixed point at `scale`; a bin past
  the output dtype is NaN (float) or saturated (integer), and counted in `stats['fixed_point_overflow']`.
- **64-bit outputs need `jax_enable_x64`.** A float64 or int64 `Sum` or Records field without it raises.
- **Keys.** tallymap invents no randomness: pass per-item keys, or fold an item id in. `fold_in` takes 32 bits,
  so fold the item id and the step separately: `fold_in(fold_in(key, id), step)`.
- **Spawn.** `t.spawn(child, when=...)` with `spawn=tm.Queue(capacity)` appends an item that runs the same
  function. The Queue holds the pending children; measure `stats['spawned']` once and size it from that. Reverse
  mode through spawn, and Records with spawn, need a capacity of at least ALL the call's children (a larger tree
  gives NaN, not a wrong value).
- **Records.** `tm.Records({field: dtype}, capacity=)` collects a variable number of records per item with
  `t.append(name, {...}, when=)`, in (item, append order), deterministically. Overflow poisons like a full Queue;
  `stats['appended']` is exact also then, so a caller can rerun at a larger capacity.

## Derivatives

Forward mode (`jvp`, `jacfwd`, `linearize`) runs one kernel with the tangents beside the primal; `jacfwd` over P
parameters shares the primal's control flow and random numbers across P dual lanes. Reverse mode (`grad`, `vjp`,
`jacrev`) stores the first C states of each loop (`rev_checkpoints`) and replays each item from there; programs
that spawn use the tree adjoint, one launch per generation. Use `jacfwd` for few parameters, `grad` for many; the
break-even is typically tens of parameters and worth measuring. Second order composes, except through spawn.

**Exactly computed is not the same as what you want.** tallymap returns the exact derivative of the program you
wrote. When a parameter changes the number of steps an item takes, or enters only a discrete decision, the
pathwise derivative misses a boundary term or is zero (`examples/gradient_pitfall.py` shows both).
Test a gradient against a central finite difference on the same keys (`docs/validation.md`). Differentiating
through an adaptive step-size controller is chaotic: stop-gradient its factor, as diffrax does.

**A NaN gradient**, in this order: is `jvp` NaN too (then it is the program's own arithmetic)? Do `stats` show a
truncated item or a dropped child? Only then a reverse-mode check: rerun with `rev_stats=True` and read
`tm.diagnostics()['reverse']`. `tm.diagnostics()` is also what to attach to a bug report.

## Backends and devices

`backend='auto'` (the default) runs the kernel backend wherever JAX places the computation, a CUDA GPU or the CPU;
tallymap never picks a device. On the CPU it uses `OMP_NUM_THREADS` threads (default: the CPUs the process may
use), and every operation is IEEE (subnormals kept, libm transcendentals, a few ulps from XLA:CPU). A program the
kernel backend cannot compile raises `tm.UnsupportedError`; it never falls back on its own. `backend='xla'` is the
plain-JAX interpreter: correct, portable and much slower. Other platforms (TPU, ROCm) run it with a warning.

**Several devices.** Shard the item axis the usual JAX way; each device runs its own items, tallies and stats are
summed over the devices, per-item results stay sharded like the items:

```python
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
mesh = Mesh(jax.devices(), ("d",))
items = NamedSharding(mesh, P("d"))
res = jax.jit(f)(jax.device_put(xs, items), jax.device_put(keys, items), theta)
```

The item count must divide evenly among the devices (an uneven split raises: pad the items and pass
`n_active=`, which counts the call's items, not a device's). A spawn `Queue` holds its capacity per device.

**Memory.** `tm.output_memory(output, backend, derivative)` gives the device memory an output holds while a call
runs as `per_cell * cells + fixed`; `tm.call_memory`, `tm.cell_bytes` and `tm.max_cells` derive from it. They are
upper bounds of the measured peak (`tests/cellbytes.py`); the items' own memory comes on top. On a GPU, the CUDA
driver reserves a kernel's per-thread local memory outside JAX's pool: if a launch fails with `out of memory`, set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` or a lower `XLA_PYTHON_CLIENT_MEM_FRACTION`. A cached program keeps the
arrays its item closed over alive; `tm.clear_caches()` frees them.

## Support boundary

- No TPU or ROCm kernel; the CPU kernel needs Linux and a C++17 compiler (else `backend='auto'` on the CPU raises,
  naming the fix).
- The kernel backend indexes an input table with 32-bit offsets: an input of more than 2^31 elements raises at
  lowering (`backend='xla'` runs it). An output has at most 2^31 - 1 cells, a call at most 2^31 - 1 items.
- `shard_map` around a call and `jax.export` of a kernel program are unsupported (shard with `NamedSharding`;
  programs on the xla backend export normally).
- Raises: coupling between items inside the loop, reading, forking or dropping a tally, `n_active` with spawn,
  effects inside the item (`jax.debug.print`, callbacks), second order through spawn, `grad` through a
  `lax.while_loop` around a call (JAX's own limit), unknown option names.
- An `UnsupportedError` on a primitive the kernel emitter does not know is a normal bug report: `backend='xla'`
  runs the program meanwhile (`docs/primitives.md` lists the covered ones, `CONTRIBUTING.md` how to add one).

## Tests, docs, citation, licence

```
python tests/run_all.py [--x64] [--unfused] [--t3] [--canary] [--only edge,reverse]
```

`tests/run_all.py` is the one entry point (not `pytest`: each suite runs in its own process); its docstring lists
the suites and flags. `examples/` holds runnable programs (transport, showers with spawn, ensembles with
`n_active`, the gradient pitfalls, and more).

| document | what |
|---|---|
| `docs/api.md` | every public name, option and `stats` key |
| `docs/design.md`, `docs/design_notes.md` | why each part exists, with the measurements |
| `docs/float_semantics.md` | what is bitwise, what is not, and why |
| `docs/validation.md` | how results and derivatives are checked |
| `docs/maintenance.md` | supported JAX versions and hardware, tuned constants, the release process |
| `docs/performance.md` | speed against plain JAX |
| `docs/primitives.md`, `docs/glossary.md` | covered primitives; terms |

If you use tallymap in published work, please cite it (`CITATION.cff`). Licensed under the Apache License 2.0; see
`LICENSE` and `NOTICE`.
