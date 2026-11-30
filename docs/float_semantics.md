# Float semantics

Every backend runs the same per-item program.  This page states what "the same result" means across backends,
math modes, schedules and JAX versions.

## Guarantees

1. **RNG is bit-exact.**  `jax.random` inside an item (threefry2x32, typed and raw keys) is emitted bitwise by the
   kernel backend; the xla backend runs JAX's own ops.  `tests/ops.py` checks bits / uniform / split / randint
   bitwise against `jax.jit(jax.vmap(op))`.
2. **Per-item results do not depend on scheduling.**  Each item is a pure function of its inputs; the schedule (item or step), block
   size, the item count N and the claim order do not change an item's trajectory on the kernel backend.
3. **f32 sums agree within float reassociation.**  Sum outputs are accumulated with atomics (cuda) or a scatter-add
   (xla; on a GPU also atomic), so their summation order, and their last bits, change from run to run on a GPU.
   On the CPU the xla backend is deterministic, and so is the kernel backend with ONE thread (`OMP_NUM_THREADS=1`).
   With several threads the kernel backend's threads claim items dynamically and add into shared bins with atomics,
   so its f32 sums change from run to run as on a GPU (measured: a 65 536-item f32 `Sum`, 4 threads, 4 runs, 4
   different results in the last bits; 1 thread or the xla backend, 4 identical runs). Use `fixed_point=True` for
   sums that must be bitwise reproducible.
4. **`Sum(fixed_point=True)` is order-independent; for float32 it is exact.**
   - **float32 (the default dtype): the exact sum.**  Every finite f32 is an integer multiple of 2^-149 below
     2^128 (277 bits), so a bin keeps the INTEGER sum of every value emitted into it, and the output is that sum
     rounded once to f32 (to nearest, ties to even): the correctly rounded f32 of the exact sum, with no scale, no
     floor and no cap (`scale` is not used).  Integer adds commute, so the result is bitwise the same for every
     order of the emits: run to run, schedules, `vmap`, the AD modes and the two backends.  A jvp / jacfwd tangent
     of the output is exact in the same way (a tangent far below the primal is not rounded away).
     On the kernel backend a bin keeps that integer in five signed int64 words, word j of weight 2^(63 j): an
     emit adds its (at most two) signed pieces below 2^63 with atomic adds, and a word whose add overflows int64
     (read from the atomic's old value) adds +-2 into the next word (2^64 = 2 x 2^63).  A carry is needed only
     when a word drifts by 2^63, never because the total changes sign.  44 bytes per bin with the output.  A
     carry out of the top word (weight 2^252: a running sum past about 2^166, i.e. 2^38 emits near f32's maximum)
     is detected the same way and makes the bin NaN, so a bin is exact or NaN, never silently wrong (only in that
     regime can whether it is NaN depend on the order: a running sum that passes 2^166 and comes back).
     The xla backend keeps the same integer as 32-bit digits in nine int64 words (scatter-adds cannot carry; the
     words are carry-normalised before 2^29 pieces can have reached one, and a top word past 2^62 makes its bin NaN
     in the same way) and rounds it the same way, so the two backends agree bitwise.  A non-finite emit makes its
     bin NaN, and a total beyond f32's range makes its bin NaN; all of these are counted in
     `stats['fixed_point_overflow']`.
     **Without `jax_enable_x64`** the xla backend keeps the same integer as 16-bit digits in 19 int32 words
     (80 bytes per bin with a per-bin count, about 82-92 held with the flags and the readout on a GPU:
     `tallymap.output_memory`; a bin's words are carry-normalised before 2^15 values can have reached
     it; the top word is flagged at 2^30, the same threshold as the int64 format's) and rounds it the same way: an exact `Sum`, its tangents and the reverse cotangents
     below are the same bits with or without x64, on both backends.  (Earlier versions raised for an exact `Sum` on
     the xla backend without x64.)
   - **other dtypes: fixed point.**  Each value is rounded to int64 fixed point (`round(v * scale)`) before an
     integer add: bitwise results across schedules, `vmap`, and the two backends.  Without `jax_enable_x64` the xla
     backend keeps the same integers as 16-bit digits in 8 int32 words and reproduces the float64 readout below
     exactly (bitwise the x64 result), for a power-of-two `scale` in [2^-600, 2^600] and a float16, bfloat16 or
     (u)int8/16/32 dtype; another scale or dtype raises there (enable x64, or use the kernel backend).  Unrepresentable values are dropped and counted (`stats['fixed_point_overflow']`), and the
     bin each was emitted to is NaN (primal and tangent bins each by their own emits).  A bin's running sum does
     not wrap: each bin keeps the net signed carry out of its int64 word as a high word (from the old value of each
     atomic add, so it is a sum of +-1 and order-independent), and the readout is the exact 128-bit total rounded
     once to float64, then cast.  A total that does not fit the output dtype is counted in
     `stats['fixed_point_overflow']` too, and a float bin then is NaN.

   **Reverse-mode cotangents of broadcast operands are exact.**  An f32 broadcast operand's cotangent (a
   parameter's or a table's gradient under `jax.grad`) is a sum of one contribution per item, or per table read,
   into a few bins.  It is accumulated as the exact sum above, so it is exact and order-independent for every finite
   f32 contribution, then rounded once to f32, on both backends, with or without `jax_enable_x64` (the same bits):
   a gradient does not change by a bit with the item order, the batch size, the schedule or the run.  (Earlier
   versions of the xla backend added them in f32 without x64: a GPU scatter-add is an atomic, so `grad`, `jacrev`
   and `hessian` changed in their last bits from run to run.)  A non-finite
   contribution makes that gradient entry NaN.  Cotangents of other dtypes (f64, f16, bf16) are added in their own
   dtype.
5. **Forward, tangent and adjoint share one item program.**  The adjoint replays the same jaxpr with the same options
   (same math), so a replay is bit-exact on the same backend (gated in tests/reverse.py, "REPLAY GATE").
6. **Subnormal values are kept, as XLA's arithmetic keeps them on a GPU.**  A GPU's f32 atomic add into global
   memory (PTX `red` / `atom.add.f32`, which XLA's own scatter-add uses too) flushes subnormal inputs and results to
   zero whatever `--ftz` says; measured on a 2080 Ti, 4 x 1.4e-44 added that way is 0, and so is
   1.5 x 2^-126 - 2^-126.  tallymap's f32 sums do not use it for those adds:
   - **kernel backend**: an emit of |v| >= 2^-102 (or a NaN / inf) is the one-instruction atomic, which is bitwise
     the IEEE add there: a subnormal bin is below half an ulp of v, and v + bin is never subnormal (it is a
     multiple of 2^-126, or |bin| < 2^-103 and |v + bin| > 2^-126).  A smaller nonzero v is added by a
     compare-and-swap loop of the IEEE add.  An emit of +-0 is skipped: it changes no bin (a bin starts at +0 and
     never becomes -0).  The same holds for the block's flush of a privatised (shared-memory) tally.  All three
     `cuda_math` modes, `fast` included, emit this way.  f64 atomics do not flush; the CPU target's atomics are an
     IEEE compare-and-swap loop.
   - **xla backend**: the adds below 2^-102 (subnormals and zeros) go, times 2^100 (exact, and normal), into one
     more row of the tally, and the readout adds that row times 2^-100 (exact) to the others: the other rows only
     ever hold multiples of 2^-125, so no add meets a subnormal.  One more rounding, a reassociation of the same
     adds (item 3); memory: one more row of the tally.
   So a float `Sum` keeps subnormals in its adds, and a `Records` float field stores every value exactly (-0.0 as
   +0.0), in the primal, its jvp tangents and its reverse-mode cotangents.  `Sum(fixed_point=True)` of f32 (item 4)
   sums integers in units of 2^-149 and was always exact for subnormals.  The NaN poison of a call that hit a resource
   limit is a select, not a multiply by 1.0 (which flushes a subnormal on XLA:CPU), so an unpoisoned output passes
   through bitwise.
   **The exception: the xla backend on a CPU.**  XLA:CPU flushes subnormals to zero in its own arithmetic (its
   `jnp.sum` of two 2^-149 is 0), so there subnormal emits become 0, in every kind of `Sum` and in `Records`: the
   xla backend follows XLA's platform arithmetic.  JAX's own operations outside a call (your loss, a cotangent sum
   in an eager `jax.grad`) run on XLA:CPU as well.  `tests/edge.py` "subnormal f32 emits".

## Arithmetic per backend

- **xla**: whatever XLA emits for the platform (it is plain JAX).
- **cuda, `cuda_math='approx'` (default)**: f32 division, sqrt and rsqrt use the PTX that XLA:GPU itself emits
  (`div.full.f32`, `sqrt.approx.f32`, `rsqrt.approx.f32`).  Everything else is as in `ieee`.  The justification for
  the default is that sentence: it is the arithmetic a plain JAX program on the same GPU already gets, so choosing
  `ieee` makes the CUDA target differ from XLA:GPU, not agree with it.  It became the default after the
  pre-registered `compare` validation (`validation.md`), because IEEE division and square root were the whole gap
  to a hand-tuned kernel.
- **cuda, `cuda_math='ieee'`**: correctly rounded f32 add / sub / mul / div / sqrt (round to nearest), rsqrt as
  rcp(sqrt) (two roundings): the portable choice.  Use it when portability matters more than speed.
- **The approx and ieee modes**: no FMA contraction (`-fmad=false`), no flush-to-zero (`--ftz=false`); transcendentals call the
  CUDA math library (libdevice) with its documented maximum ulp errors; f64 arithmetic is IEEE.  No attempt is made
  to reproduce XLA's own algebraic rewrites or polynomial approximations, so cuda and xla agree statistically,
  not bitwise.
- **cuda, `cuda_math='fast'` (opt-in, never the default)**: `approx` plus FMA contraction (f32 / f64 add, sub and
  mul are written as plain operators and compiled with `-fmad=true`, so multiply-add chains become FFMA); division
  and sqrt are those of `approx`.  Results agree with the other modes statistically only; validate a fast run with
  the statistics of your problem.  The CPU target ignores it (IEEE).
- `cuda_math` is an option only (no environment default: a process-global numerics switch is a hidden input).  A
  driver frozen with the old default passes `cuda_math='ieee'` explicitly.

`tests/ops.py` states the per-operation bounds (bitwise for exact ops; <= 1 ulp for ieee arithmetic; 2-3 ulp for
the approx PTX; the CUDA Programming Guide bounds for libdevice) and records the measured numbers per GPU and JAX
version in the `tests/ops.py` baseline.

## Rules for users

- Set `jax_default_matmul_precision='highest'` for any GPU parity test: JAX's default TF32 matmul on A100 / L40S
  biases results.
- For run-to-run bitwise sums on a GPU, use `Sum(fixed_point=True)`.
- Compare per-output vectors, never scalar ratios.  Rerun the same keys as a control before blaming a difference.
- `grad` and `jacfwd` (or two backends) agree to rounding only when the derivative is well conditioned.  Through
  an adaptive step-size controller it is not.  An ODE ensemble's f32 gradient had the opposite sign to its f64
  one, and the two modes agreed only where XLA happened to round both programs identically.  Stop-gradient the
  controller's factor (README, "An adaptive step-size controller").  An f64 run is the test.
- Pass the evaluation point as a `jit` argument (`validation.md`).
