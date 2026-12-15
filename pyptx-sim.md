# pyptx CPU Simulator: run kernels and device functions without a GPU

Status: **M2 implemented** — `pyptx/sim/` (softfloat, state, cfg, program,
ops, engine) + `Kernel.simulate()` + `tests/test_sim_m0.py` (30 tests) +
`tests/test_sim_m1.py` (24 tests) + `tests/test_sim_m2.py` (13 tests).
M0: full SIMT warp-token engine with strict errors; the softfloat core
passed a 600k-case differential sweep against numpy/exact-arithmetic
references. M1: shfl/vote/redux/elect/activemask/atomics, shared window
addressing, approx ops — **rms_norm** (the real examples/hopper kernel)
runs and matches numpy. M2: `mma.sync` fragment layouts (bf16/f16/tf32/
s8/f64 into f32/f16/s32/f64 accumulators), `ldmatrix` ±`.trans`,
`cvt` `.ftz`, full rounding-mode matrix — **the Ampere bf16 GEMM**
(examples/ampere/gemm.py) runs through `Kernel.simulate()` **bit-exact**
against the ISA-defined sequential-k semantics at every size tried, up to
(128, 64, 128). See §12 for resolved decisions and §10 for milestones.

## 1. Goal

Execute pyptx kernels and `@device_function`s on the CPU, with float semantics
faithful enough to test kernel *logic and behavior* (indexing, lane mappings,
fragment handling, control flow, sync structure, numerics) without a GPU:

- **CI without hardware** — today every behavior test needs a GPU
  (`tests/test_gpu_execution.py`); the simulator gives those tests CPU twins.
- **Debugging without a GPU** — full observability: per-instruction trace,
  register/smem state, divergence reports. No `printf`-through-global-memory.
- **Race/sync bug hunting** — deterministic scheduling plus a *chaos mode*
  that surfaces missing `bar.sync` / `wait_group` that real hardware may mask.
- **A conformance harness for the simulator itself** — differential sim-vs-GPU
  runs whenever a GPU *is* available.

Non-goals (v1): performance simulation (no timing/cycles model), multi-GPU,
graphics interop, bit-exact reproduction of hardware mma accumulation order.

## 2. The central decision: where the simulator hooks in

Three possible interception points, in decreasing "distance from the metal":

| Point | What it executes | Pros | Cons |
|---|---|---|---|
| A. Trace-time | each `ptx.*` call during tracing | fast, no parser | tests a *parallel* implementation; reg/smem/sugar bugs (`reg.py` operators, swizzle math) never exercised; raw PTX & device functions need separate paths |
| B. **IR-level** | `kernel.ptx()` text → parser → `ir.Module` → interpret `Function` bodies | tests the *actual artifact*; reuses parser+IR; uniform handling of traced kernels, raw PTX, `.func`, handwritten modules | needs a text round-trip (cheap; parser already round-trips 218+ files) |
| C. SASS | impossible without ptxas/GPU | — | out |

**Decision: B.** The rule it buys us: *if the simulator runs it, it ran
the same bytes the driver would JIT.* The text round-trip is also a free
linter — a kernel that doesn't parse back can't simulate, and the failure is
the real bug. The existing `pyptx.ir.simulate` (symbolic differential checker)
already walks these exact IR statements, so the statement-walking skeleton has
a proven sibling. When speed matters later, an opt-out can execute
`module()` directly; artifact-level checking stays the default.

## 3. Floating-point fidelity: a small softfloat core

Repo policy is zero required dependencies, and cross-platform determinism
matters for tests — so the reference numerics core is **pure-Python softfloat**
(decided: `struct` + big-int mantissa math), with an optional numpy-backed
engine later (`pyptx[sim]`) kept semantically identical. Python ≥3.13's
`math.fma` exists but is f64 — see below.

Fidelity tiers, honestly labeled:

**Tier A — exact.** f32/f64/bf16/f16/tf32/fp8 arithmetic as *single-rounded*
IEEE-754 ops; all integer ops (wraparound `u32/s32/u64/s64`, `add.cc` carry,
shifts, min/max/clamp/abs/sad); all `cvt` roundings; NaN/Inf propagation;
denormals with `ftz` honored as a modifier flag. Two bf16/f16 implementations
notes:

- bf16/f16 math: widen to f32 (exact), compute single-rounded, narrow with the
  op's rounding mode. This matches the "compute wide, round once" hardware
  behavior for the common cases; the residual double-rounding hazard for
  extreme exponent gaps is documented and deterministic.
- f32 `fma`: the accumulator of every kernel — implement *exactly* via big-int
  mantissa alignment (~50 lines, one rounding). No f64 shortcut.

**Tier B — exact by construction, but "a" defined order.** `cvt` conversion
matrix: {f64, f32, tf32, f16, bf16, e4m3, e5m2} × {u8..u64, s8..s64} ×
{.rn/.rz/.rm/.rp, .satfinite, .ftz}. Implemented as an explicit conversion
table; `tests/test_cvt_packed.py` and the packed variants (`.b16x2` etc.)
handled by unpack/compute/pack. fp8/fp4 per `pyptx-nvfp4.md`.

**Tier C — deterministic stand-ins (documented, spec'd ulp where PTX specs
it).** This is the honest boundary of simulation:

- `mma.sync` / `wgmma` / `tcgen05` **accumulation order**: the PTX ISA does
  not pin hardware's internal order. The simulator uses sequential-k
  accumulation in f32. Deterministic, tolerance-comparable against references
  and against real GPUs; not bit-identical to hardware.
- approx ops (`ex2/lg2/rcp/sqrt/div.approx`, `rsqrt`, `tanh`): implemented as
  correctly-rounded f32 (or within the ulp bound the PTX spec states for the
  op). Deterministic; not hardware's table-lookup result.

The tier of every opcode is declared in its handler's metadata and visible in
docs + in trace output — "you are here comparing against a stand-in".

## 4. SIMT execution model

The second big decision. Per-thread sequential execution (SPMD) breaks every
warp-collective the kernels actually use (`shfl`, `vote`/ballot, `elect.sync`,
mma fragment semantics, mbarrier arrive counts). So:

**Warp-token model.** Execution state is per-warp: a program counter, an
active-lane mask, and 32 lanes of registers. Instructions execute once *per
warp* with the mask applied. Divergent `bra` **forks the warp into tokens**
`(pc, mask)`; tokens reconverge at the immediate post-dominator of the branch
(computed once from the CFG — `ir.analysis.build_cfg` already exists). This
is the textbook model of Volta+ independent thread scheduling, and it makes
cross-lane ops natural: `shfl.sync` exchanges lanes inside the token's mask,
`vote`/ballot reduces over it, `mma` fragment layouts map lanes→matrix
elements exactly as the PTX ISA "Matrix Fragments" sections define.

**Cooperative scheduler.** A CTA's warps run as coroutines: a token that
blocks (`bar.sync`, `mbarrier.try_wait`, `wait_group` in strict mode) yields;
the scheduler round-robins ready warps. Warps are scheduled in a fixed order
→ **run-to-run determinism** (same input → same output, always). CTAs run to
completion one at a time (or interleaved, deterministically).

**Chaos mode** (the differentiator): scheduler order is seeded-random and/or
smem is poisoned with garbage before each run, and (in strict async mode)
`cp.async` copies land only when waited on. Run the same kernel 50× under
chaos: an output that varies across schedules = a missing sync, reported with
the racing instruction's trace. This catches the bug class that makes GPU
tests flaky, on a machine with no GPU.

Fragment layouts (`mma.sync` A/B/C/D per-lane element mapping, wgmma register
fragments, tcgen05 TMEM lane/word layout) get encoded once, next to
`wgmma_layout.py`, as pure data — reusable by the simulator, the docs, and
future verification passes.

## 5. Memory and async machinery

- **Spaces**: global (one arena; host tensors copied in), shared (per-CTA
  arena sized from the module's `.shared` decl / dynamic smem), local
  (per-thread), param (per launch frame + per `.func` call frame). Addresses
  are `(space, offset)` pairs; generic-space ops resolve through a tag.
  `cvta.to.shared` / `cvta.shared` map exactly like the corpus kernels use
  them. TMA descriptors are sim-side stand-in objects (`TmaDescriptor`:
  shape, element strides, elem size, box, base) registered by address —
  `Kernel.simulate()` synthesizes them from the `Tile` specs and passes a
  fake `.param .u64` pointer; `run()` accepts a `tma_descriptors=` dict
  keyed by the same fake addresses. See §12.4 for the copy model.
- **ld/st**: scalar + `.v2/.v4` vectors, cache modifiers as no-ops,
  `.volatile`/`.relaxed`/`.acquire`/`.release` tracked but no-ops under
  deterministic scheduling (meaningful again in chaos mode).
- **atom/red**: global atomics with sequential semantics.
- **cp.async + commit_group/wait_group**: per-thread pending-copy queues.
  Copies read their source at *issue* and write shared memory at *landing*
  (`wait_group N` / `wait_all` / `cp.async.mbarrier.arrive` / thread
  exit). Strict mode (the default): catches read-before-wait. Fast mode
  (`strict_async=False`): land immediately, counts still tracked.
- **mbarrier**: full phase/count/expect-tx model; `arrive*` decrements,
  `try_wait` parks the token until the phase completes, `test_wait` is a
  pure poll; blocked warps yield to the scheduler. This plus warp tokens
  is what makes Hopper/Blackwell kernels run.
- **cp.async.bulk(.tensor) (TMA)**: loads read the box from global at
  issue and land it when the mbarrier phase their `complete_tx::bytes`
  feeds completes; stores write through at issue (there is no consumer
  wait to defer visibility for). Coordinates are PTX-order
  (innermost-first) and are flipped against the row-major descriptor;
  out-of-box coordinates zero-fill. Cross-CTA forms (`.multicast`,
  `.cta_group`, plain bulk into `.shared::cluster`) are tiered M5;
  tensor loads into `.shared::cluster` resolve as own-CTA shared memory.
- **wgmma.mma_async / commit / wait_group**: mma_async stages its result into
  a pending accumulator set tagged with the group id; `wait_group N` lands
  groups ≤ N. Strict mode: un-waited accumulators read as poison.
- **tcgen05**: TMEM arena per CTA; `tcgen05.alloc/dealloc/ld/st/mma/shift`
  against the documented TMEM layout; `tcgen05.commit` ties mma completion to
  mbarriers (the existing probes in `examples/blackwell/tcgen05_*` become the
  test set).
- **Unsupported opcode policy**: raise `UnsupportedPTXError(opcode, modifiers,
  pc, function)` with a registry escape hatch —
  `sim.register_handler(opcode+mods, python_fn)` — mirroring "one call = one
  instruction" with "one instruction = one handler".

## 6. Device functions

Interpreting `.func` bodies falls out of the IR interpreter: `call.uni` pushes
a frame (param space per frame), `st.param`/`ld.param` move arguments and
returns, `ret` pops. Two entry points:

```python
# unit-test entry: scalars in, scalars out (or numpy arrays for .ptr params)
assert add_one.simulate(5) == 6

# integration entry: called from kernels via call.uni, no extra machinery
```

`extern .func` (device libm like `__nv_expf`) resolves through a handler
registry (Python implementations of the libm functions, correctly rounded)
or errors, same as §5's escape hatch.

## 7. Host API sketch

Mirrors `Kernel.__call__` dispatch (grid/block resolution, shape env, raw
params, out-spec buffers) without JAX/torch/cubin machinery:

```python
out = gemm.simulate(a, b)                    # numpy or CPU torch in, numpy out
out = sim.run(gemm, a, b, template_kwargs={...}, chaos=seed)

res = sim.run(gemm, a, b, record=True)       # instrumented
res.outputs                                  # (c,)
res.trace                                    # [Exec(pc, op, mods, warp, mask, reads, writes)]
res.divergence_report()                      # where warps actually diverged
res.nan_report()                             # first NaN producer + provenance chain

# device functions
y = add_one.simulate(5)

# raw PTX from tests/corpus/ — no kernel object needed
out = sim.run_ptx(Path("tests/corpus/vector_add.ptx"), a=a, b=b)
```

Testing helpers (new `pyptx.testing`):

```python
pyptx.testing.assert_matches_reference(gemm, np_ref, a, b, rtol=1e-2, atol=1e-3)
pyptx.testing.assert_matches_gpu(gemm, a, b)   # skipped without a GPU; validates the sim itself
pyptx.testing.assert_schedule_invariant(gemm, a, b, runs=50)  # chaos mode
```

`debugkit` synergy: debugkit kernels write timestamps through global memory —
the simulator runs them as-is and `decode()` works unchanged, giving GPU-style
instrumented timelines on CPU with zero instrumentation cost.

## 8. Naming

`pyptx.ir.simulate` (symbolic differential checker for pass validation)
collides with this feature's natural name. Options:

1. new package `pyptx/sim/`; leave `ir.simulate` as-is (it's internal),
2. rename `ir.simulate` → `ir.diffcheck` and take `pyptx.simulate`.

Public API is `pyptx.sim.run` either way. Leaning (1) + eventually renaming
the internal module when convenient.

## 9. Performance envelope

Pure-Python interpretation ≈ 1–2 M dynamic instructions/s. Test-sized kernels
(rms_norm 1×1024, softmax 4×128, small GEMMs) are sub-second; full-size
benchmark shapes are out of scope by design (the sim tests *logic*, the GPU
tests *scale*). Mitigations when needed: numpy fast paths for bulk
memory/mma, `max_steps` guard, per-opcode handler fast paths. Never a goal:
cycle accuracy.

## 10. Milestones

- **M0 — skeleton + SIMT core. ✅ done.** IR interpreter with the warp-token
  engine built in from the start: per-warp tokens `(pc, mask, owed, …)`,
  branch forking with absorb-at-creation, immediate-post-dominator
  reconvergence (own `cfg.py`, not `ir.analysis.build_cfg`). Straight-line
  ALU (int + softfloat across all formats), `mov`/`cvt`/`cvta`, `setp`/
  predicates, `bra`/labels, ld/st global/shared/param/local (space
  validation), special regs, `call`/`ret` with per-lane frames,
  `bar.sync` + deadlock detection, dynamic smem (`.extern .shared`);
  `Kernel.simulate()` (numpy host glue) and `run`/`run_ptx` for raw PTX.
  `vector_add.ptx`, divergence/reconvergence, nested device calls, raw
  params all covered in `tests/test_sim_m0.py`.
- **M0.5 (found during testing, folded into M0):** strict errors work as
  designed — uninitialized reads raise `ReadBeforeWriteError`, divergent
  early return inside `.func` raises `DivergentReturnError`, partial-mask
  `bar.sync` raises `DivergentBarrierError`, unmapped-space access raises
  `SimError`, unsupported opcodes report their milestone tier.
- **M1 — warp collectives. ✅ done.** `shfl.sync` (all four modes, exact
  PTX pseudo-code incl. segment masks), `vote.sync`
  (all/any/eq/ballot), `redux.sync` (int ops), `elect.sync`,
  `activemask`, `bar.warp.sync` (no-op in the token model, valid under
  divergence), `atom`/`red` (add/min/max/and/or/xor/exch/cas, int+float,
  global+shared), shared/local **window addressing** (`mov.b32 %r, smem`
  yields the 32-bit window offset; `cvta.to.shared`/`cvta.shared`
  convert), and Tier C approx ops (`rsqrt`/`rcp`/`sqrt`/`ex2`/`lg2`,
  `div.approx`). **rms_norm** (examples/hopper) runs through
  `Kernel.simulate()` at N=64/256/1024 — butterfly shfl, cross-warp smem
  reduction, v4 loads — and matches numpy (≤5e-7). Covered by
  `tests/test_sim_m1.py` (24 tests).
- **M2 — mma/ldmatrix + numerics fidelity. ✅ done.** Softfloat core covers
  bf16/f16/tf32/f64; full `cvt` matrix with all rounding modes and `.ftz`;
  `mma.sync.m16n8k*` fragment layouts for bf16/f16 (k8/k16), tf32 (k4/k8),
  s8/u8 (k16/k32) and f64 (m16n8k4) into f32/f16/s32/f64 accumulators;
  `ldmatrix.sync.aligned.m8n8.x{1,2,4}` ± `.trans` (b16). **Ampere GEMM**
  (examples/ampere/gemm.py) runs through `Kernel.simulate()` **bit-exact**
  vs the ascending-k sequential reference (products exact in f32 for 16-bit
  inputs; only hardware's k-sum tree order can differ — the documented
  stand-in). Covered by `tests/test_sim_m2.py` (13 tests). Remaining M2-tier
  opcodes (`stmatrix`, `movmatrix`, `match`, `stack`) stay in LATER_TIERS.
- **M3 — async. ✅ done.** `cp.async` group model (per-lane
  `cp_pending`/`cp_groups`; read at issue, write at landing; `wait_group N`
  keeps the newest N groups, `wait_all` ≡ commit + wait_group 0, empty
  commits count, `ret` flushes only the retiring token's lanes); 4th
  operand forms (src-size zero-fill/short-read, `.pred` ignore-src);
  full mbarrier model (phase completes when pending arrivals **and**
  tx-count reach zero, parity flips, expected reloads; `arrive.expect_tx`,
  `complete_tx`, `.noComplete` misuse raises; `try_wait` parks the token,
  `test_wait` is a pure poll); `cp.async.mbarrier.arrive` (net-zero vs
  `.noinc`). **TMA**: sim-side `TmaDescriptor` stand-ins, 2D g2s box
  loads via `complete_tx::bytes`, s2g stores, contiguous bulk, PTX-order
  coords, OOB zero-fill; `Kernel.simulate()` synthesizes descriptors from
  the `Tile` specs and wires the `<name>_tma_desc` param. **Chaos mode**
  (`chaos=<seed>`): per-CTA seeded RNG shuffles warp dispatch and CTA
  visit order — schedule-invariance testable. Memory-ordering ops
  (`fence`/`membar`/`nanosleep`/`griddepcontrol`) are no-ops.
  **Ampere pipelined GEMM** (examples/ampere/gemm_highperf_ampere.py:
  4-stage cp.async ring, 64KB smem) and **softmax** run through
  `Kernel.simulate()` bit-exact / ≤6e-8, chaos-invariant. Covered by
  `tests/test_sim_m3.py` (50 tests).
- **M4 — Hopper. ✅ done.** wgmma + SMEM descriptors: matrix descriptors
  encode/decode per PTX ISA §9.7.17.5.2.2 (`make_descriptor` emits the
  runtime `shr/and/or` chain; `auto_descriptor` picks layout/offsets from
  the tile), swizzled GMMA smem tiles (`alloc_with_layout` defaults to the
  swizzle-atom size; TMA box loads land pre-swizzled), and the full
  **async wgmma group model**: per-warp `commit_group`/`wait_group N` FIFO,
  `scale_d` accumulate from the *pending* predecessor's result, unlanded
  accumulator reads raise `ReadBeforeWriteError` (strict mode;
  `strict_async=False` lands at issue), full-warp convergence required.
  Every operand form is covered: descriptor A and B, A-in-registers
  (packed f16x2), MN-major B via `imm-trans-b`, and the trans-less tf32/fp8
  shapes. **Hopper-style GEMM** — a (64,64) bf16 warpgroup GEMM fed by TMA
  with k16 sub-tile descriptors offset 32B apart (the
  examples/hopper/gemm_highperf_hopper.py pattern), plus single-slice /
  accumulate / negative-scale / chaos variants, tf32 m64n8k8 and fp8 e4m3
  m64n16k32 — runs through `Kernel.simulate()` **bit-exact** vs numpy.
  Corpus fixtures `wgmma_simple.ptx` / `wgmma_gemm_tile.ptx` smoke the
  parser→handler path (the non-spec m64n256k16.e4m3 shape reports its M4
  tier; the tile kernel runs until its deliberately-unbound descriptor
  registers are read). Covered by `tests/test_sim_m4.py` (25 tests).
  Flagship hopper GEMM (clusters, 3D TMA, multicast) → M5.
- **M5 — Blackwell tcgen05/TMEM. ✅ done.** The TMEM arena (`TmemState`,
  128×512×32-bit cells per CTA) and the tcgen05 op set: alloc/dealloc/
  relinquish, mma over UMMA smem descriptors + the 32-bit instruction
  descriptor (f16/bf16/tf32 → f32 D), commit's deferred-arrive mbarrier
  model, ld/st `.32x32b` with the derived lane rule, and shift. All six
  `examples/blackwell/tcgen05_*` probes pass through `Kernel.simulate()`
  (sentinels 11/33/22, per-thread roundtrip, all-ones mma = 16.0,
  ld_register x16/x32/x64, ld_phase base-offset full-matrix + shift
  window, accumulation 16..64 and scale-input-d = 30), chaos-invariant
  across seeds; strict-contract and descriptor unit tests live in
  `tests/test_sim_m5.py`. **Blackwell flash-attention**
  (examples/blackwell/flash_attention_blackwell.py, the sm_100a builder:
  16-warp softmax/corr/mma/load handoff, 64 tcgen05.mma slices per tile,
  f32x2 packed softmax, named-barrier arrive/sync producer-consumer
  rings) runs end-to-end through `Kernel.simulate()` — max|err| ≈ 8e-4
  vs a numpy fp32 SDPA reference on bf16-rounded inputs — and the
  handshake holds under chaos seeds. **`pyptx.testing`** ships the three
  differential assertions (`assert_matches_reference`,
  `assert_matches_gpu` — `unittest.SkipTest` without a GPU stack,
  `assert_schedule_invariant`), covered by `tests/test_sim_testing.py`;
  the GPU job in ci.yml (opt-in via the `GPU_RUNNER` repo variable) runs
  sim-vs-hardware conformance on a self-hosted runner. Covered by
  `tests/test_sim_m5.py` (28 tests). Next: clusters/3D-TMA/multicast,
  the Hopper flagship GEMM, and the FA 2-CTA (`cta_group::2`) variant.
- **Ongoing** — every new example kernel adds a `test_sim_*` twin; every
  optimizer pass gets concrete-value validation alongside the symbolic check.

## 11. Decisions

1. Hook-in point: **IR-level** — the simulator executes the parsed emitted
   PTX (`kernel.ptx()` text → parser → `ir.Module`), not trace-time calls.
2. Numerics: **pure-Python softfloat** as the reference core; an optional
   numpy-backed engine (`pyptx[sim]`) may be added later and must stay
   semantically identical (it is an accelerator, not a second source of truth).
3. SIMT: **full warp-token model from day one** — per-warp tokens, branch
   forking, immediate-post-dominator reconvergence. No "assume convergent"
   intermediate stage.
4. First milestone kernel: **rms_norm** (f32, butterfly `shfl`, `bar.sync` —
   broadest coverage per line of kernel code).
5. Naming: **`pyptx/sim/` package**, public API `pyptx.sim.run` /
   `Kernel.simulate()`. `ir/simulate.py` keeps its name for now; rename to
   `ir/diffcheck.py` later if convenient.

## 12. Remaining open points (defaults chosen, revisit at the milestone)

6. TMA descriptor synthesis (M3): resolved as a **sim-side stand-in**
   (`TmaDescriptor`, pure data) rather than a shared object —
   `jax_support.synthesize_tma_descriptor` builds the real 128-byte
   `CUtensorMap` blob with cuda-python and stays GPU-only; see §12.4.
7. Approx-op stand-in policy: correctly-rounded (or spec'd-ulp) deterministic
   versions, declared Tier C per-opcode (§3) — acceptable default.
8. `ptx(optimized=True)` output simulable: **yes** — zero extra cost, and it
   doubles as concrete-value validation of optimizer passes alongside the
   symbolic checker. (M0 already runs `self._emit_optimized(module)`.)
9. Cluster features (DSMEM, `mapa`, `barrier.cluster`): explicitly unsupported
   before M5 and rejected via `UnsupportedPTXError` until then.

### 12.1 Resolved by M0 (recorded for posterity)

- Buffer/param keys in `run()`/`run_ptx()`/`simulate()` normalize to the
  *PTX parameter name* (positional ints map through `fn.params[i].name`);
  `SimResult.buffers`/`.buffer_addrs` use the same names.
- Scalar raw params from `Kernel.simulate()` arrive pre-packed
  (little-endian bit patterns) and are written to the param region as
  bytes; the DSL itself inlines raw-param *values* at trace time, so the
  `.param` slot is launch-ABI-only in practice.
- Bare-identifier registers (`.reg .b32 t;` referenced as `t`) resolve
  through lane registers via `sym_value` fallback; `.func` params resolve
  through per-lane frame slots. `call (t), f, (x)` accepts both `%r` and
  bare-name return destinations.
- `.shared` var decls inside function bodies parse only with plain names
  (nvcc emits plain names; `%`-prefixed var names hit a parser limitation —
  harmless in practice). Module-level `.extern .shared name[]` maps to the
  dynamic shared arena (`dyn_smem=` launch arg); sized module-level shared
  vars are allocated per CTA.
- `_trace`'s cache now stores `(module, smem)` so `_last_trace_smem` is
  always fresh for `simulate()`'s dyn_smem sizing.
- `bar.sync` under a predicate uses the predicate mask (not the token
  mask) for the divergent-barrier check.

### 12.2 Resolved by M1

- **shfl segment mask**: `segmask = c[12:8]` *unconditionally* — there is
  no reg/imm distinction (an early implementation assumed imm `c=0x1f`
  meant `segmask=0x1f`, which breaks every butterfly: `maxLane` must be
  31, not `lane`). With `c=0x1f`: segmask=0, cval=31, pval always true.
- **Shared/local window addressing**: real kernels hold shared addresses
  in 32-bit registers (`mov.b32 %r, smem_0`), so `sym_value`/window
  addresses are region-relative offsets. `Memory._locate` accepts both
  the window offset and the full generic address (values ≥ the region
  base get the base subtracted) — safe because real window offsets are
  far below `SHARED_BASE`. `mov.b32` truncation performs the generic→
  window conversion implicitly; `cvta.to.shared`/`cvta.shared` do it
  explicitly (`Memory.to_window`/`to_generic`).
- **Atomics** are atomic by construction: the engine runs one token at a
  time, and each handler does its read-modify-write inside a single
  per-lane iteration. Note `atom.add` returns the *old* value — with 32
  serialized lanes adding 1, lane *i* observes old = *i*.
- **shfl.sync source outside the participating set** is UB per the ISA;
  documented stand-in: copy the lane's own value, keep the arithmetic
  pval. Membermasks are validated per lane (raises `SimError`).
- **approx ops are Tier C**: computed exactly through f64 and rounded
  once — *not* bit-matching hardware's ~2-ulp approximations. `div.rn`
  uses the exact softfloat division; only `.approx`/`.full` and the
  directed-rounding `div` forms take the stand-in.
- `.sync` collectives validate `membermask` per lane; `bar.warp.sync`
  is a no-op (tokens execute an instruction with all their lanes at
  once) and, unlike `bar.sync`, is allowed under divergence.

### 12.3 Resolved by M2

- **mma is warp-wide gather → compute → scatter.** A/B/C fragments
  *collectively* describe full matrices: each lane holds only a slice of
  the k range, so per-lane compute is impossible. The handler gathers
  every lane's fragment registers per the PTX ISA 9.7.16.5 formulas
  (groupID = lane>>2, threadID_in_group = lane&3), forms A (M×K),
  B (K×N), C (M×N), computes D = A·B+C once, and scatters each lane its
  D fragment registers. A/B types must match; `.row.col` only (anything
  else raises — no kernel in the corpus uses other layouts).
- **k-order stand-in (Tier C).** Accumulation is ascending-k with a single
  rounded `sf.mul` + `sf.add` per step. For 16-bit/tf32 inputs into f32
  every product is exact, so results are *bit-exact* vs the ISA-defined
  sequential semantics; hardware may tree-reduce the k sum and differ by
  an ulp on f32 multiplicands or f16 accumulators. The f16-accumulator
  path rounds products to f16 per step (spec leaves intermediate
  precision open).
- **Partial mask is UB → SimError.** `mma.sync`/`ldmatrix` under a
  non-converged warp raise immediately (per spec); this also keeps the
  gather well-defined. Vector-operand register counts are validated
  against the fragment size (m16n8k16 → A4/B2/D4, etc.).
- **f64 uses mma.m16n8k4** (the Ampere fp64 tensor-core shape): A 2 regs
  (row g/g+8, col t), B 1 reg (row t, col g), D standard 4 regs — fits
  the gather model directly. The older **mma.m8n8k4 .f64 computes four
  independent 8×8×4 sub-MMAs over lane groups** (lanes 4i..4i+3 and
  16+4i..+3), which does not fit; it is deferred with the fp8 shapes
  (M4). Unsupported shape/type combos raise `SimError` listing what is
  supported (a malformed `.f32.f32.f32.f32` multiplicand is rejected, not
  KeyError'd).
- **ldmatrix** `.x1/.x2/.x4` (+ `.trans`), `.b16` only: matrix j's row r
  comes from lane 8j+r's register (`eng.mem_read(addr + 2c, 2, "shared")`);
  lane L receives reg j = {mat_j[L>>2][2(L&3)], mat_j[L>>2][2(L&3)+1]} —
  exactly the mma fragment mapping. Verified two ways: the no-`.trans`
  load from (N,K)-major smem (the hardware-verified highperf-GEMM idiom)
  and the `.trans` load from (K,N)-major smem produce identical D
  matrices in one kernel. Generic-address ldmatrix (no `.shared`) is not
  accepted yet — kernels pass window offsets (`mov.b32 %r, smem`).
- **TF32 is a padded container**: sign 31, exponent 23-30, mantissa
  13-22, bits 0-12 zero — `Fmt(total=32, pad=13)`. The original
  `Fmt("tf32", 10, 8, 127)` computed `total=19` and decoded the exponent
  from the wrong bits (1.0 → 0.0). All field accesses now shift by
  `pad`; padded formats encode with the pad zeroed.
- **`cvt` gained `.ftz`** (was parsed but never passed to `sf.cvt_ff`):
  flushes subnormal inputs and outputs on float→float conversions;
  normals are untouched.
- Softfloat values must be plain `int`s — numpy scalars reaching
  `_encode` (`sig.bit_length()`) crash; `_op_mma`'s fragment reads
  coerce via `int()`.

### 12.4 Resolved by M3

- **cp.async: read at issue, write at landing.** Each lane holds
  `cp_pending` (uncommitted copies, `(dst_window, data)` pairs — the
  source bytes are read from global *when the `cp.async` issues*) and
  `cp_groups` (committed FIFO of batches). `wait_group N` lands all but
  the newest N groups; `wait_all` ≡ commit + `wait_group 0` (uncommitted
  copies included); `commit_group` with nothing pending counts (the group
  structure matters even when empty); thread exit (`ret`) flushes only
  the retiring token's lanes — a divergent half-warp retiring does not
  land the other token's copies. `strict_async=False` (fast mode) lands
  copies at issue; counts are still tracked so `wait_group` stays valid.
- **cp.async 4th operand**: an immediate is the *src-size* — the copy
  reads `src_size` bytes and zero-fills to cp-size (`src_size == 0`
  reads nothing, all zeros; `src_size > cp_size` raises SimError as
  UB). A `.pred` register instead means *ignore-src*: predicate true →
  all zeros. A trailing cache-policy register (with `.L2::cache_hint`)
  is ignored. cp-size must be 4, 8 or 16.
- **mbarrier model**: objects keyed by shared window offset (`.b64`
  scalar or `mbar[1]` array element). Phase completion requires
  `pending == 0` **and** `tx_pending == 0`; on completion the phase bit
  flips, `pending` reloads from `expected`, and parked waiters whose
  parity matches the completed phase wake. `arrive.expect_tx` adds an
  arrival plus tx-count; `complete_tx` (standalone) subtracts tx-count
  only; driving either count negative raises SimError (strict), as does
  `.noComplete` on an arrival that would complete the phase. tx-count is
  *not* reloaded on phase completion (it must return to zero first).
- **`cp.async.mbarrier.arrive`**: without `.noinc` the pending count is
  incremented by 1 and the async arrive decrements it — net zero, but
  the thread's copies land (the stand-in for "upon completion of all
  prior cp.asyncs"); with `.noinc` the arrival is a real decrement that
  the init count must account for.
- **`test_wait` vs `try_wait`**: `test_wait` is a pure poll (predicate =
  phase-completed check, token keeps running — a spin loop burns steps
  and hits the step limit if the phase never completes);
  `try_wait` *parks the token* until the phase completes (wakes with the
  predicate written true).
- **Wake resolution advances `pc += 1`.** A woken token resumes *past*
  the `try_wait` with its predicate already set — it does not re-poll
  current mbarrier state. Re-polling loses wakes when a second phase
  completion flips the parity bit back (ABA) before the woken token is
  rescheduled.
- **`bar.sync` is strict; mbarrier waits are not.** `bar.sync` under a
  partial mask raises `DivergentBarrierError` (hardware UB). Mbarrier
  arrive/wait, in contrast, are per-lane async ops and legitimately
  appear under divergence (producer/consumer warp patterns); the model
  handles them per-lane. The default `bar.sync` expectation is
  `nthreads - retired`: threads that already retired (including a whole
  early-exiting warp) no longer count.
- **Partial warps are clipped, not phantom.** The initial token mask for
  warp *w* is clipped to `min(32, nthreads - 32*w)` lanes: a block of 48
  runs warp 1 as a 16-lane warp. Phantom lanes would compute real
  `tid`s and race real threads. Every mask-popcount comparison uses
  `_warp_full_mask(warp)`.
- **Chaos mode** (`chaos=<seed>` on `Engine`/`run()`/`Kernel.simulate()`):
  a per-CTA seeded RNG shuffles the warp dispatch order each scheduling
  round and shuffles the CTA visit order. The deterministic path is
  byte-identical to before (z-major `(x, y, z)`, warp 0's tokens run to
  completion first — rely on that for ordering tests, not on intra-warp
  token split order, which is LIFO after a divergent `bra`). Any seed
  producing a different result than the deterministic run exposes a
  race (see `test_chaos_detects_missing_sync`).
- **TMA descriptors are sim-side stand-ins.** `TmaDescriptor` is pure
  data (shape, element strides row-major, elem size, box, global base,
  `base_buffer` name); the engine resolves the descriptor by the *param
  pointer value*, with fake addresses at `0x5A7A_0000 + k*128` (one
  "blob" apart, like the real thing). `Kernel.simulate()` re-traces,
  picks up `ctx.tma_tensor_names` (stashed as `_last_tma_names`), maps
  each name to its `Tile` spec, and refuses non-ROW layouts /
  non-rank-2 descriptors (swizzled layouts are M4). The engine patches
  `base` from the named buffer's arena address at `_setup` time.
- **TMA coordinate order is flipped.** PTX `tensorCoords` are
  innermost-first (the DSL emits `coord=(k, m)` for a row-major (M, K)
  tile); the descriptor is outermost-first row-major. The handler
  reverses the coordinate list so `idx[i]` pairs with `strides[i]`.
  Box elements land in shared memory row-major (innermost contiguous);
  out-of-box coordinates (clipped against the tensor shape) zero-fill.
- **TMA stores write through at issue.** The simulator is sequentially
  consistent; there is no consumer-side wait to defer visibility for,
  so s2g copies hit global immediately (`commit_group`/`wait_group`
  still track for correctness of the group model). Loads defer exactly
  like cp.async: data lands when the phase completes — a reader that
  skips the wait sees stale shared memory (`test_tma_load_race_is_stale`).
- **`.shared::cluster` on tensor loads is own-CTA shared memory.** The
  DSL emits `.shared::cluster` unconditionally for TMA loads (the
  generic-safe spelling); the sim resolves such loads against the
  current CTA's shared window. A genuinely remote address fails window
  resolution loudly. Plain `cp.async.bulk` into `.shared::cluster`,
  `.multicast`, and `.cta_group::2` forms stay tiered M5.
- **Memory-ordering ops are no-ops under the deterministic scheduler**:
  `fence.*`, `membar.*`, `nanosleep`, `griddepcontrol.*` execute as
  nothing (single-threaded execution is already sequentially
  consistent). Chaos mode reorders warps but not individual memory ops
  of a token, so fences remain no-ops — the documented stand-in.
- **The engine is deterministic; two orderings are load-bearing.** CTA
  order is z-major `(x, y, z)`; within a CTA, warp 0's tokens run to
  completion (or block) before warp 1 is scheduled. *Intra*-warp token
  order after a divergent branch is an implementation detail (LIFO) —
  tests must not depend on which side of a `bra` runs first.

### 12.5 Resolved by M4

- **Descriptors are decoded per the spec, not invented.** `start =
  (desc & 0x3FFF) << 4`, `LBO = ((desc >> 16) & 0x3FFF) << 4`, `SBO =
  ((desc >> 32) & 0x3FFF) << 4`, `base_offset = (desc >> 49) & 7`,
  `swizzle = (desc >> 62) & 3` (PTX ISA §9.7.17.5.2.2). `make_descriptor`
  emits the runtime `shr.and.or` chain (so descriptor construction is
  itself simulated PTX), while the sim decodes natively; `desc.start =
  addr & ~0xF` because the low bits carry base-offset swizzle, not
  address.
- **Swizzle is an absolute-address XOR permutation.** `phys(o) = o ^
  (((o >> shift) & mask) << 4)` with `(shift, mask)` = (7,7) for 128B,
  (6,3) for 64B, (5,1) for 32B — an involution, verified over the full
  4KB range for every layout. TMA box loads land *pre-swizzled*; the
  wgmma reader (row-major canonical layout + the same XOR) applies the
  identical permutation, so a lane that fills smem by hand through the
  software swizzle composes to the identity (`test_raw_ptx_swizzled_
  fill_matches_fragment_map` proves reader and writer agree element-wise).
- **wgmma async group model.** Per warp: `wg_open` (the in-flight group)
  and a `wg_groups` FIFO; `commit_group` seals; `wait_group N` lands all
  but the newest N groups; a *plain* register read of an unlanded
  accumulator raises `ReadBeforeWriteError(detail="unlanded wgmma…")`
  (strict mode). Back-to-back `scale_d=1` wgmmas read their predecessor
  through a pending stash (`_wgmma_old_d`) — accumulate-from-pending is
  exact, not via memory. `ret` flushes the retiring token's lanes
  (`_flush_wgmma`); `strict_async=False` lands each wgmma at issue.
  `wgmma.*.sync.aligned` under a partial warp mask raises SimError
  ("fully converged") — hardware UB.
- **tf32/fp8 have no `imm-trans` operands (spec-verified).** For f16/bf16,
  `imm-trans-a/b` select K-major (0) vs MN-major (1). For tf32 and fp8,
  the operands don't exist: **A is always K-major (row-major M×K) and B
  is always K-major** — the K×N matrix stored column-contiguous, i.e. as
  an (n, k) array with k contiguous. The handler forces trans=0 there;
  test kernels store B as `(n, kk)`. (Found the hard way: an early
  transposed-B read failed bit-exactness only on tf32/fp8.)
- **K-major B reads `b_read(col, kk)`, not `b_read(kk, col)`.** The
  canonical layout's *row* index for operand B is the n coordinate; the
  first numeric mismatch on the main GEMM traced to exactly this swap.
  With `imm-trans-b=1` (MN-major) the read is `b_read(kk, col)`.
- **Swizzled GMMA tiles are atom-aligned by default.** `alloc_with_layout`
  now defaults the alignment to the swizzle-atom size ({128B: 1024,
  64B: 512, 32B: 256}, otherwise 128) in *both* allocation paths, and the
  engine's dynamic-smem base is 1024-aligned. Rationale: the XOR swizzle
  permutes 16B chunks *within* an atom, so an atom-straddling base
  address would make the permutation depend on the (unknowable) base.
  This intentionally changes emitted `.align` for B128 tiles from 128 to
  1024 (one DSL-wrapper expectation updated).
- **`canonical_offset` collapses to plain row-major when it can.** For
  tiles whose row width equals the layout's atom row (W·16B), the
  MN-major branch reduces to the row-major formula before the swizzle —
  asserted element-exactly for all four operand dtypes in
  `test_canonical_offset_collapses_to_row_major`.
- **Fragment maps are spec-shaped, and tested as maps.** D (f32
  accumulators): `row = warp*16 + g + 8*((i>>1)&1)`, `col = 8*(i>>2) +
  2*t + (i&1)` with `g=(tid&31)>>2`, `t=(tid&3)`; for a fixed register
  the quad covers an 8-row × 4-column block (column parity fixed per
  register — the neighbor lives in register `i^1`). A-fragments: `epb`
  elements per packed register = 2 for 16-bit k16, 1 for tf32 k8, 4 for
  fp8 k32; A-in-registers f16x2 fragments are one aligned `.b32` load of
  two adjacent columns.
- **m64n256k16 .e4m3 is not a Hopper shape** (fp8 wgmma is k32-only), so
  the corpus fixture `wgmma_simple.ptx` reports `UnsupportedPTXError`
  with tier M4 from the shape table — a tier gap, not a handler crash.
  `wgmma_gemm_tile.ptx` (spec-count m64n128k16 + mbars + setmaxnreg)
  runs the full fence/setmaxnreg/mma_async path and dies exactly where
  it should: reading its deliberately-unbound descriptor registers.
- **`mbarrier.init` is lane-0 work.** The corpus tile kernel initializes
  its barriers un-predicated; warp 1's re-init of the live barrier hit
  the M3 live-object guard. The fixture now predicates on `%tid.x==0`
  (`@%p1`), which is also what real kernels emit.
### 12.6 Resolved by M5 (tcgen05 probes)

- **TMEM addresses and the derived `.32x32b` lane rule.** A TMEM address
  is lane field in bits 16-22, column in bits 15-0. A thread of warp `w`
  touches effective lane `(taddr.lane & ~0x1F) | laneid` — the lane
  field's low five bits are *ignored*, which is why both probe encodings
  work: `(tid << 16) & 0x600000` (the warp chunk) and
  `(lane << 16) & 0x1F0000` (a bare laneid). The §9.7.18.8.1 access
  restriction (warp w ↔ lanes 32w..32w+31) is **not enforced**: the
  smoke probe's `ld_only` kernel issues `tcgen05.ld` from all 128
  threads with lane field 0 and relies on hardware leniency.
- **UMMA smem descriptors reuse the wgmma field frame** (start>>4 bits
  0-13, LBO>>4 @16, SBO>>4 @32, base_offset @49) with the swizzle code
  moved to bits 61-63: 2→128B, 4→64B, 6→32B (mapped to the wgmma layout
  numbers 1/2/3); 0 (NONE) and 1 (128B_BASE32B) are rejected loudly.
- **The 32-bit instruction descriptor decodes as**: bit2 sparse, bit3
  saturate, bits4-6 C format (only f32=1 modeled), bits7-9/10-12 A/B
  format (f16=0, bf16=1, tf32=2), bit13/14 negate A/B, bit15/16 A/B
  major (K=0, MN=1), bits17-23 N>>3, bits24-29 M>>4 (64/128 modeled,
  256 = the cta_group::2 datapath → tiered).
- **mma async model: eager compute, pending visibility.** `tcgen05.mma`
  computes its rectangle immediately but parks it in `mma_pending`;
  `enable-input-d` false ⇒ `D = A·B`, true ⇒ `D = A·B + D'` where D'
  reads *pending* rectangles first (back-to-back accumulation without an
  intervening commit — the accumulation probe proves 16/32/48/64).
  `scale-input-d` (immediate, [0,15]) scales the D' input by 2^-s
  exactly (exponent-field arithmetic). Any `ld`/`st`/`shift`/`dealloc`
  touching a pending rectangle raises instead of reading stale cells.
- **commit lands data but *defers* its mbarrier arrive.** The probes
  poll `try_wait.parity(bar, 1)` on a phase-0 barrier and keep running —
  the hardware poll is satisfied whenever the polled parity is not the
  current phase (`mbar.phase != p`), so a parity *ahead* of the arrive
  never blocks. The sim therefore defers the commit's arrive; see the
  on-demand landing rule below (refined after the FA bring-up).
- **ld/st land eagerly; the waits are no-ops.** The roundtrip probe reads
  `tcgen05.ld` destinations without any `wait::ld`; hardware wins that
  race, so the sim models the load as synchronous. `wait::ld`/`wait::st`
  are accepted and ignored, matching `tcgen05.st`'s sequential model.
- **mbarrier re-init of a quiescent object is allowed.** The ld probes
  re-init their barrier between phases with no intervening `inval`.
  `mbarrier.init` now raises only when the object is live *and* not
  quiescent (no completed phase, or pending arrivals/tx/waiters/inflight);
  the M3 fresh-object contract is unchanged.
- **shift is a documented stand-in.** The references disagree on
  direction and neither names the per-instruction column scope; both
  agree on one 32-byte (8-column) segment per instruction over the
  warp's 32 lanes. The sim shifts the segment *down* (row r ← r-1, row 0
  keeps). The ld_phase probe's shift path cannot produce a correct full
  epilogue under *any* lane-shift reading (a 64-column shift would be
  needed), so its testable output is the pre-shift tile-0 window —
  rows 0/1, columns 0..31 — which the test asserts in both modes.
- **The accumulation probe's `advance_descs=True` variant is excluded.**
  With `BK_MMA=16` the per-mma descriptor advance (+32 B) is degenerate —
  the operand tile *is* one K-slice — so the advanced descriptor reads
  past the tile end; hardware survives only because the adjacent smem
  holds the same all-ones pattern. The sim's strict bounds check rejects
  the out-of-tile read; the advance mechanism is exercised in-tile by
  the ld_register and ld_phase probes (whose A/B rows are 64 elements).
- **mbarrier.init validates all lanes against the pre-init state.** The
  FA softmax path initializes a barrier from all 32 lanes of a warp; the
  original per-lane check-then-assign loop saw lane 1 read lane 0's
  freshly-written object as "already live". The object is now validated
  for every lane first, then assigned (the M3 fresh-object contract and
  the quiescent re-init rule are unchanged).
- **bf16 out tiles are uint16 bit patterns.** numpy has no bfloat16
  dtype, so `Kernel.simulate()` allocates bf16 out-specs as `uint16`
  (matching how bf16 *inputs* are passed) — FA is the first kernel to
  need this. `pyptx.testing` widens both sides to float32 before
  comparing.
- **Packed-SIMD register idioms for the softmax.** FA's softmax runs
  `fma/add/sub.rn.ftz.f32x2` on a b64 register holding two f32 lanes:
  `mov.b64 %rd, {%fA, %fB}` / `mov.b64 {%fA, %fB}, %rd` pack/split via
  VectorOperand in `_op_mov`, and `_apply_f32x2` runs the scalar
  softfloat op per 32-bit half.
- **`cvt.rn.{f16x2,bf16x2}.f32` had no packed path** (found by FA
  bring-up: P landed as u32 truncations of the ex2 outputs, i.e. 0/1
  words, so PV produced denormals and O was all zero). The two-source
  form now converts each f32 and packs — first source to the *high*
  half, second to the low half (the `__floats2bfloat162_rn` convention,
  same as the e2m1x2/e4m3x2 path tested by test_cvt_packed.py).
- **FA end-to-end contract.** The sm_100a builder (seqlen 256, one CTA,
  block 512: softmax warps 0-7, corr 8-11, mma 12, load 14) runs all 64
  `tcgen05.mma` slices, the packed f32x2 softmax, and the TMA feed
  through `Kernel.simulate()`: max|err| ≈ 8e-4 vs a numpy fp32 SDPA
  reference on bf16-rounded inputs, bitwise-identical under chaos
  seeds 0/7/123 (`test_flash_attention_*` in tests/test_sim_m5.py).
  The out tile is bf16-as-uint16, matching the input convention.
- **`bar.arrive` is non-blocking.** `_barrier` used to park the warp on
  *any* bar instruction, but PTX §9.7.13.2 `bar.arrive` is a
  non-blocking arrival: the warp announces participation and keeps
  running (only `bar.sync` parks). FA's softmax/corr handoff is
  arrive+sync pairs on the same named barrier — a blocking arrive
  deadlocks the pair (the arriver waits on the sync that only the
  arrived-at count can release).
- **The pre-deadlock flush counts released waiters as progress.** The
  deadlock check flushes deferred commit arrives as a last chance; FA's
  corr warps park on PV_DONE parities whose arrives are still deferred
  at that point, so the flush *does* wake them — but the check used to
  raise immediately without re-scheduling the woken tokens. It now
  re-runs the scheduler loop when the flush released at least one
  waiter.
- **The async proxy lands arrives on demand.** Two further chaos-mode
  deadlocks refined the deferred-arrive model into a single rule: a
  deferred `tcgen05.commit` arrive lands only when a waiter needs it —
  a parking `try_wait` lands one arrive for the barrier it parks on
  (every parked waiter's parity equals the current phase, so one flip
  satisfies them all), the scheduling pass lands one for any barrier
  with waiters, and the pre-deadlock check does the same as a last
  resort. `mbarrier.init` still flushes everything (quiescence for the
  re-init the probes perform). Nothing lands while polls race *ahead*
  of the stream — the probes' idiom, where the poll must beat the
  async proxy exactly as on hardware; and no burst ever lands, so a
  slow waiter cannot be lapped into a parity-the-phase-never-leaves
  park (both failure shapes were observed as FA corr-warp deadlocks
  under chaos).
- **`bar.sync` with an explicit count admits partial-warp arrivals —
  and reconverges them.** FA's softmax warps legally have a sibling
  token parked on an mbarrier while the rest of the warp arrives at a
  named barrier (count=64 pairings), and unremerged split tokens that
  both satisfy `if_(warp == 12)` would execute the epilogue's single
  `tcgen05.dealloc` twice. So: a partial-mask `bar.sync`/`bar.arrive`
  with an explicit count arrives by its actual lane count and parks at
  token level (the warp's other tokens keep running); the default-count
  partial-mask form stays a `DivergentBarrierError` (the M0/M1
  contract). On release, a warp's split sibling tokens merge back into
  one full-mask token — hardware threads reconverge at the barrier —
  and their pc resumes after the bar.
- **`pyptx.testing` (§7 sketch, realized).** `assert_matches_reference`
  (numpy oracle, bf16 plumbing in both directions),
  `assert_matches_gpu` (same emitted PTX through the jax.ffi →
  cuLaunchKernel chain; `unittest.SkipTest` without jax[cuda]+shim+GPU —
  honored by pytest), and `assert_schedule_invariant` (bitwise-identical
  output across `chaos=0..runs-1`; a mismatch is a race). The ci.yml
  `test-gpu` job runs sim-vs-hardware conformance on a self-hosted GPU
  runner (opt-in via the `GPU_RUNNER` repository variable; the test
  files self-skip everywhere else, so the CPU job is unaffected).
