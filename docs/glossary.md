# Glossary

Terms used in the code, the docs and the error messages.

## User-facing

| term | meaning |
|---|---|
| **item** | one mapped element: one walker, path, chain, particle.  The user writes the function of ONE item. |
| **Tally** | the item's write-only, commutative outputs.  Threaded linearly through the item like a pseudo-random-number-generator key: `t = t.add(name, index, value)`.  Outside tallymap it is a dense array; inside, the backends write straight into one shared accumulator. |
| **tally output** / `Sum` | one named output: the sum over items of everything emitted into it.  `Sum(fixed_point=True)` is bitwise order-independent: for float32 the exact sum (the correctly rounded f32 of the exact total), for other dtypes int64 fixed point (each value rounded to a multiple of `1/scale`). |
| **emit** | one `t.add(...)`: `tally[index] += value`.  An out-of-range or negative index is dropped, exactly as JAX's own scatter drops an out-of-bounds update, and counted in `stats['dropped_emits']`. |
| **spawn** / `Queue` | `t.spawn(child, when)` appends a new item with the same input structure; `Queue(capacity)` bounds the PENDING children.  A child that does not fit is dropped, counted in `stats['children_dropped']`, and makes the call's float tallies NaN. |
| **truncation** | an item that hits `max_steps`.  Counted in `stats['n_truncated']`, flagged per item in `Result.truncated`, and it makes the call's float tallies NaN, exactly like a dropped spawn child. |
| **resource limit** | the two limits that can make a tallymap result differ from `jax.vmap` of the same item: `max_steps` and the spawn `Queue` capacity.  Both report themselves.  With `max_steps=None`, the default, and no spawn, there is no limit and no deviation. |
| **per-item result** | the optional second return value of the item: `Result.per_item[N, ...]`. |
| **dense reference** | `tm.reference`: `jax.vmap(item)` with real per-item tally arrays, summed.  The definition every backend and every transformation must reproduce. |
| **compare** | the frozen statistical comparison of two implementations of one item program, a test protocol in `tests/compare_protocol.py` (`docs/validation.md`). |
| **question A / question B** | A (mechanics): is the derivative the exact derivative of the program as written?  tallymap's job.  B (estimator): is it an unbiased estimate of d E[loss] / d theta?  The program's job. |

## Backends

| term | meaning |
|---|---|
| **cuda** | the item jaxpr compiled to one CUDA kernel with NVRTC, NVIDIA's runtime compiler, launched through one `jax.ffi` handler (`tallymap_cuda_launch`). |
| **xla** | the plain-JAX backend, on every platform: a masked interpreter of the item jaxpr over a batch of items, compiled and run by XLA.  Slow by design, about 100 times the kernel backend. |
| **item schedule** | cuda scheduling (`schedule='item'`, the default): a thread runs one whole item, then claims the next. |
| **step schedule** | cuda scheduling (`schedule='step'`): a thread takes a new item when its current one finishes, at loop-STEP granularity (path regeneration, in GPU path tracing).  Needs exactly one top-level while loop, else it raises. |
| **pool schedule** | cuda scheduling (`schedule='pool'`): the live items wait in slots in global memory; a launch (a round) moves each by one loop step, in the order of the group it stated with `tm.group_key`.  Needs what the step schedule needs. |
| **privatised tally** | a small sum output kept in shared memory per block and flushed once, instead of going to global atomics. |
| **op table** | `backends/kernel/op_table.py`: one emission rule per JAX primitive.  The main maintenance surface. |
| **cuda_math** | `approx`, the default, uses the f32 division, sqrt and rsqrt PTX that XLA:GPU itself emits; `ieee` is correctly rounded.  `docs/float_semantics.md`. |

## Transformations (internal)

| term | meaning |
|---|---|
| **ItemProgram** | the item jaxpr plus its operand and output layout: tally specs, and which operands are per-item and which are broadcast. |
| **node** | an ItemProgram plus how it was derived; the parameter of the primitive. |
| node kind **primal** | the user's program. |
| node kind **tangent** | the linear tangent map: the tangent part of `jax.jvp(item)`, taking the primal operands as inputs. |
| node kind **adjoint** | the replay vector-Jacobian product of the item (`vjp_prog`). |
| **lane** | one tangent (or cotangent) direction of a dual-lanes kernel, and nothing else: a GPU worker is a thread, an element of an xla batch is an item. |
| node kind **dual_lanes** | T tangent or cotangent lanes of a linear node in ONE kernel (`jacfwd`, `jacrev`, vmap of a jvp). |
| node kind **fused_jvp** | primal and tangent in one kernel (`jax.jvp` of a call); split back into primal plus tangent wherever JAX partially evaluates it.  A separate primitive, `tallymap_jvp`. |
| **activity** | which loop carries can depend on perturbed inputs.  Only active float carries are differentiated in a step VJP. |

## Reverse mode (internal)

| term | meaning |
|---|---|
| **checkpointed loop** | the reverse-differentiable replacement of every `while_loop` in an adjoint: the forward stores the first C states (the head); the VJP replays from the initial carry with two-level checkpointing when the loop is longer than C. |
| **checkpoint buffer** | C states per item (`rev_checkpoints`, default `'auto'` from the state size): O(K) work for loops of K <= C^2 steps, 3C+1 states of memory (head, checkpoints, tape). The checkpoint stride is C, so every buffer the sweep allocates is full. |
| **sparse table cotangent** | the cotangent of a large read-only table (32 elements or more, read only by gathers): an atomic scatter of the read cotangents into ONE accumulator through a threaded cotangent token, never a dense per-item array. |
| **single-loop adjoint (T3)** | the adjoint of an item's one top-level loop as ONE while loop of micro-steps (count, checkpoint, advance, fill, sweep), so the step schedule can split it; used for steps of >= 1000 equations (`_reverse.T3_MIN_EQNS`). |
| **tree adjoint** | reverse mode through spawn: the run is recorded generation by generation, then one adjoint launch per generation, deepest first. |
| **drop risk** | the recorded spawn tree may exceed the Queue capacity, which means the forward may have dropped children: the tree adjoint's gradient is NaN. |
| **rev_stats** | opt-in host reporting of the tree adjoint's counts (`tm.diagnostics()['reverse']`).  It costs `jax.jit`'s C++ fast path, so it is off by default. |
