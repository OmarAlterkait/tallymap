# API reference

Every public name of `tallymap` (`tm.__all__`), in that order. The docstrings carry the full detail; this page is
the map. `tests/edge.py` checks that every name and every signature below matches the package.

## Mapping

### `vmap(fn=None, *, outputs, in_axes=0, max_steps=None, spawn=None, backend='auto', **opts)`

Maps `fn(tally, *args) -> tally | (tally, y)` over the leading axis of the mapped args; the result is
`jax.vmap(fn)` over the items followed by a sum of their tallies. Without `fn` it is a decorator.

| argument | meaning |
|---|---|
| `outputs` | `{name: Sum(...) \| Records(...)}`; a bare shape means a float32 `Sum` |
| `in_axes` | `0` (mapped) or `None` (broadcast) per positional arg, as `jax.vmap` |
| `max_steps` | cap on every top-level `while_loop` of an item; None (default) is no cap. An item that hits it is flagged in `Result.truncated` and makes every float tally of the call NaN |
| `spawn` | `Queue(capacity)` to allow `t.spawn(child)` |
| `backend` | `'auto'` (the kernel backend, on the CUDA GPU or CPU JAX places the call on; other platforms run `'xla'` with a warning) \| `'xla'` (plain JAX) |

`opts` (any other name raises):

| option | values |
|---|---|
| `cuda_math` | `'approx'` (default) \| `'ieee'` \| `'fast'`: CUDA float32 division and sqrt |
| `schedule` | `'item'` (default) \| `'step'`: CUDA refills a thread per item or per loop step \| `'pool'`: the live items wait in global memory, each launch moves every one by one step, sorted by `group_key`. For costly, divergent steps; slower for cheap ones, and a plain float `Sum` rounds more (`docs/design_notes.md`). The CPU and a reverse-mode adjoint run `'step'` for `'pool'`; with `spawn` it raises |
| `xla_batch_size` | xla backend: items per batch (default 2^18) |
| `rev_checkpoints` | reverse mode: states per checkpoint buffer; `'auto'` (default; the same as unset) or an int |
| `rev_stats` | reverse through spawn: report the tree adjoint's stats in `diagnostics()['reverse']` (default off) |

`min_blocks_per_sm` was removed in 0.9: None is accepted, any other value warns and is ignored.

The returned function takes the mapped and broadcast args and optionally `n_active=` (a traced int): only items
`i < n_active` run, without retracing. Under a sharded `jit` it counts the call's items, not one device's. Not
with `spawn`.

### `Sum(shape, dtype=float32, fixed_point=False, scale=2**32)`

A summed output. `fixed_point=True` with float32 is exact: each bin is the correctly rounded sum of every finite
value emitted into it, in any order (`scale` unused). With another dtype it is fixed point at `scale`. A 64-bit
dtype needs `jax_enable_x64`. A fixed-point bin past its dtype is NaN (float) or saturated (integer), counted in
`stats['fixed_point_overflow']`.

### `group_key(k)`

Returns the integer scalar `k` unchanged and states it as the item's group for its next loop step: with
`schedule='pool'` on a CUDA GPU, items of one group are stepped side by side (the low 10 bits count). It changes the
speed only; without it the pool is not sorted, and everything else ignores it. Use the returned value.

### `Queue(capacity)`

The spawn queue: `capacity` pending children (per device). A child that does not fit is dropped, counted in
`stats['children_dropped']`, and makes every float tally NaN. Reverse mode and Records with spawn need capacity
at least the call's total children.

### `Records(*args, fields=None, capacity=None)`

A variable number of records per item: `Records({field: dtype}, capacity=n)` (or `Records(n, {...})`).
`Result.outputs[name]` is `{field: array[capacity]}`, the records in (item, append order), zero past the last.
`capacity=None` works eagerly only (the counted total, rounded up to a power of two). Overflow poisons like a full
Queue: float outputs NaN, integer fields -1.

### `Result(outputs, per_item, truncated, stats)`

What a mapped function returns. `outputs`: `{name: array}` (a Records output: `{field: array}`). `per_item`: the
pytree of `[N, ...]` per-item results, or None. `truncated`: `bool[N]`, the item hit `max_steps`. `stats`:

| key | present | meaning |
|---|---|---|
| `n_truncated` | always | items that hit `max_steps` |
| `dropped_emits` | always | out-of-range emit indices (dropped, as JAX's scatter drops them; a 64-bit index is first cut to 32 bits, so 2^32 + 3 lands in cell 3) |
| `fixed_point_overflow` | always | fixed-point emits that could not be represented |
| `spawned` | with `spawn` | children spawned |
| `children_dropped` | with `spawn` | children that did not fit the Queue |
| `children_truncated` | with `spawn` | children that hit `max_steps` |
| `appended` | with Records | `{name: count}`: records appended, exact also on overflow |
| `records_dropped` | with Records | `{name: count}`: records past the capacity |
| `records_mismatch` | with Records | `{name: count}`: items whose replay appended a different count (always 0 in one pass) |

### `Tally`

An item's write-only outputs; every method returns a new Tally, and the old one must not be used again.

- `t.add(name, index, value)`: add `value` at `index` of a `Sum` (a flat int for a 1-D output, or a tuple of int
  arrays, one per dimension).
- `t.spawn(child, when=True)`: append a child item (needs `spawn=Queue(...)`).
- `t.append(name, values, when=True)`: append one record `{field: value}` to a `Records` output.

### `fma(a, b, c)`

`a*b + c` rounded once, for float64 (needs `jax_enable_x64`). One instruction in the kernel backend; the same bits under
XLA within the range named in `tallymap/_fma.py`.

### `reference(fn, *, outputs, in_axes=0, max_steps=None)`

The dense meaning of a `vmap` function: `jax.vmap` with real per-item tally arrays, summed. O(N x output size)
memory: for tests on small problems.

## Diagnostics

### `diagnostics(fn=None, *args, reset=False, **kwargs)`

A dict for bug reports: `versions`, `env`, `platform`, `cuda`, `host`, `reverse`, `programs`, `kernels` (the
`tallymap._diagnostics` module docstring lists each). With `fn`, also lowers `jax.jit(fn)(*args, **kwargs)` and
reports only its programs and kernels. `reset=True` clears the counters and the history after reading them.

### `history()`

The cheap part of `diagnostics()`: `{programs: [{tag, closed_over_floats}], kernels: [...]}`, oldest first.

### `supported_primitives()`

`[{name, how}]`: every primitive the kernel backend compiles (`docs/primitives.md`).

### `TallyError`, `UnsupportedError`

`TallyError`: a Tally read, forked, dropped or closed over, raised at trace time. `UnsupportedError`: the backend
cannot run the program (the kernel backend never falls back: pass `backend='xla'`).

### `TESTED_JAX`

The tuple of JAX versions the test suite runs on.

## Memory

All take `backend` (`'auto'` \| `'xla'`), `derivative` (None / `'forward'` \| `'jvp'` \| `'vjp'` \| `'grad'`),
`platform` (`'gpu'` \| `'cpu'`, default JAX's default backend), `x64` (default the current setting), `batch`
(members of a `jax.vmap` of the call that run one launch each) and `schedule` (the call's option: `'pool'` adds its
pool's bound, 256 MiB, on a GPU). They bound the outputs' memory and that pool, not the items' other memory.

### `output_memory(output, backend='auto', derivative=None, *, cells=None, platform=None, x64=None, batch=1, schedule=None)`

`OutputMemory(per_cell, fixed)`: the call's peak memory for one output (a `Sum`, a `Records` or a shape) is at most
`per_cell * cells + fixed` for every cell count up to `cells` (default: the output's own size).

### `OutputMemory(per_cell, fixed)`

`.total(cells)` gives the bytes at `cells` cells.

### `cell_bytes(output, backend='auto', derivative=None, *, cells=None, platform=None, x64=None, batch=1, schedule=None)`

`output_memory(...).total(cells) / cells`.

### `max_cells(output, backend='auto', derivative=None, *, memory=None, platform=None, x64=None, batch=1, schedule=None)`

The largest cell count of one output: 2^31 - 1, and with `memory=` (bytes) the largest count that fits it.

### `call_memory(outputs, backend='auto', derivative=None, *, platform=None, x64=None, batch=1, schedule=None)`

Bytes the outputs of one call hold while it runs (an `outputs=` dict or a list).

## Caches

### `clear_caches()`

Frees tallymap's caches (item programs, eager launches, loaded kernels, the diagnostics history), then
`jax.clear_caches()`. A cached program keeps the arrays its item closed over alive; the caches hold up to 64
programs, 64 eager launches and 256 kernels. The next call traces and compiles again (kernels from the disk
cache).
