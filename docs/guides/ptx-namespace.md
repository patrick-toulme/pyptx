# PTX Namespace

`pyptx.ptx` is the center of the DSL.

If `reg` gives you registers and `smem` gives you shared-memory objects, `ptx` is where the kernel actually becomes PTX.

The namespace covers a few different layers at once:

- direct instruction wrappers
- structured control flow
- Hopper-specific helpers
- convenience wrappers for very common idioms

## Control Flow

Structured control flow helpers let you write branchy PTX without dropping into labels immediately:

```python
tid = reg.from_(ptx.special.tid.x(), u32)

with ptx.if_(tid == 0):
    ptx.inst.mov.u32(tid, 1)

with ptx.loop("k_loop", pred=(tid < 4)):
    tid += 1
```

Important point: these are still PTX control-flow emitters. They are not high-level dataflow constructs.

### Dispatch: `ptx.switch`

For branching on a run-time index — selecting one of several code
paths from a value the kernel reads at run time (an op id, a state
machine stage, a per-CTA variant) — use `ptx.switch`. It emits a
bounds check, a `.branchtargets` table and one `brx.idx` (PTX ISA
6.0+, every current target):

```python
selector = reg.from_(ptx.sreg("%ctaid.x"), u32)  # e.g. a warp- or CTA-uniform id

with ptx.switch(selector, n=len(handlers)) as sw:
    for i, handler in enumerate(handlers):
        with sw.case(i):
            handler()                   # or inline case bodies
    with sw.default():
        ptx.trap()                      # unknown selector fails loudly
```

- The index must be a 32-bit register (`cvt` a 64-bit value first).
  `uniform=True` (the default) emits `brx.idx.uni`, promising every
  active thread in the warp takes the same target — true whenever the
  index is warp-uniform, e.g. read from CTA-uniform state. Pass
  `uniform=False` for a per-thread index.
- Cases may be written in any order; each index in `[0, n)` at most
  once. A case never written falls to the default.
- Without `sw.default()`, an index outside the written cases does
  nothing: it jumps to the end of the switch. The bounds check always
  routes an out-of-range index to the default — an unguarded `brx.idx`
  on an out-of-range index is undefined behaviour.
- `mode="chain"` emits a `setp.eq.u32` + `@p bra` compare chain with
  identical semantics instead of the table: the fallback if a pass or
  toolchain mishandles `brx`, and the A/B baseline when measuring the
  cost of the dispatch itself.

The low-level form is `ptx.brx_idx(index, targets)`, which emits a
table plus one `brx.idx` and returns the table name — use it when you
want the raw instruction without the case machinery. See
`examples/select_op.py` and `tests/test_dispatch_gpu.py` (runs the
dispatch on a real device through the raw CUDA driver).

## Special Registers And Addresses

Examples:

```python
tid = reg.from_(ptx.special.tid.x(), u32)
cta_rank = reg.from_(ptx.sreg("%cluster_ctarank"), u32)
ptr = ptx.param(u64, "ptr")
global_ptr = ptx.cvta.to_global(ptr)
```

This is the common boundary between symbolic kernel parameters, special registers, and ordinary PTX registers.

### The `ptx.special` accessors

The accessor methods return a `Reg` that names the special register with its PTX type — each emits nothing itself. `clock()` is the 32-bit `%clock`; the rest:

| Accessor | Register | Type | Notes |
| --- | --- | --- | --- |
| `globaltimer()` | `%globaltimer` | u64 | ns since an arbitrary origin, one clock for every SM |
| `globaltimer_lo()` / `globaltimer_hi()` | `%globaltimer_lo` / `_hi` | u32 | cheaper when 32 bits do |
| `clock64()` | `%clock64` | u64 | SM cycles |
| `smid()` | `%smid` | u32 | the SM the CTA runs on |
| `nsmid()` | `%nsmid` | u32 | an upper bound on `smid`, not the SM count |
| `gridid()` | `%gridid` | u64 | tells launches apart |
| `dynamic_smem_size()` | `%dynamic_smem_size` | u32 | lets a scheduler check its smem window |
| `total_smem_size()` | `%total_smem_size` | u32 | |

For anything without an accessor, `ptx.sreg(name)` returns the register with the right width — the clocks, timers, `%lanemask_*`, `%cluster*`, `%envreg<n>` and `%pm<n>` counters are all typed by a lookup table, and an explicit `ptx.sreg(name, dtype)` overrides it. An unknown name is u32.

### Volatile registers and the optimizer

The time and counter registers — `%clock`, `%clock64`, `%globaltimer*`, `%pm*` — change on every read. A read of one of them is a timestamp sample, and the optimizer treats it that way: two reads are never merged into one, a read is never hoisted out of a loop, the list scheduler never moves it across a memory operation, and DCE keeps it while its result is stored. "A stamp means now, between these two stores."

Identity registers (`%smid`, `%warpid`, `%tid`, ...) are treated as values: duplicate reads fold to one. The PTX ISA hedges `%warpid` (and `%smid`) as changeable across preemption, but both are deliberately treated as values: their uses want value semantics, and a kernel that needs a stable warp index computes it from `%ctaid`/`%tid` as the ISA recommends.

## Arithmetic Helpers

At the lowest level you can always write instruction wrappers:

```python
ptx.inst.add.s32(dst, a, b)
ptx.inst.mad.lo.s32(dst, a, b, c)
```

For common cases, the DSL also supports expression-style forms:

```python
x = a + b
y = x - 1
z = ptx.mad(a, b, c)
```

The rule of thumb is:

- use expression sugar when the operation is obvious
- drop to `ptx.inst.*` when you need exact modifier control

## Shared Memory And Barriers

`ptx` also holds the barrier and memory-operation wrappers that are too PTX-specific to live in `smem` alone:

```python
full = ptx.mbarrier.array(smem_base, SMEM_FULL, 3)
pipe = ptx.pipeline(3)

stage, phase = pipe.advance()
full.at(stage).wait(phase)
```

This is where a lot of the “handwritten kernel ergonomics” work has gone: the PTX is still explicit, but repetitive patterns are compressed.

## Hopper Features

This is also where the Hopper-specific surface lives:

```python
desc = ptx.wgmma.masked_descriptor(base, byte_offset=-8192, mask=262016)
ptx.tma.load_3d(dst=dst, src=tma_A, coords=(0, row, col), mbar=bar)
ptx.tma.load_3d_multicast(..., issuer=ptx.cluster.rank(0))
ptx.stmatrix_x4_trans_f32_bf16(...)
```

These helpers matter because Hopper kernels are where the PTX is hardest to read and the most bug-prone to write by hand.

## How To Read The API Page

The generated API reference for `pyptx.ptx` is comprehensive, but it is intentionally flat because it follows the source.

When you browse `pyptx.ptx`, think in these groups:

1. control flow: `if_`, `loop`, `kloop`, `scope`, `switch`
2. addressing and params: `addr`, `param`, `cvta`
3. barriers and pipeline: `mbarrier`, `named_barrier`, `pipeline`
4. matrix/tensor ops: `wgmma`, `tma`, `stmatrix`, `ldmatrix`
5. direct wrappers: `mov`, `add`, `mad`, `cvt`, `ld`, `st`

That grouping is the real mental model even if the generated API page is alphabetical or source-ordered.
