# Device Functions

A `@device_function` is a reusable PTX function you define once in Python
and call from two places:

- **from other pyptx kernels** — an *internal* call: the `call.uni` lives
  in the same `.ptx` module. No toolchain required: the driver JITs the
  module exactly like a plain kernel. This is the primary path.
- **from CUDA C++** — an *external* call: export the function as a PTX
  module plus an `extern "C"` declaration header, and device-link it with
  NVCC.

A device function is not a kernel. It never launches; it is *called*.

## Defining One

```python
from pyptx import device_function, reg, ptx
from pyptx.types import u32


@device_function(args=(u32,), return_type=u32)
def add_one(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r
```

The body is ordinary pyptx DSL. Each parameter binds to a register loaded
from the function's declared `.param` slot, and the value the body returns
becomes the function's return value: pyptx emits the `st.param` + `ret`
sequence for you. A `return_type=None` function is a void function and
returns nothing.

Arguments and return types are one of the six scalar PTX types
(`u32`, `s32`, `u64`, `s64`, `f32`, `f64`). Keyword-only body parameters
are *template parameters* — see [Template Parameters](#template-parameters)
below. Every other type — narrower scalars (`u8`, `s16`, `f16`, `bf16`),
packed halves (`f16x2`, `bf16x2`), untyped `b32`/`b64`, and `pred` — is
rejected at decoration time.

## Calls From a Kernel

Calling a device function inside a `@kernel` body emits an ABI-conformant
PTX call. The definition is **not** embedded: the kernel's module declares
the callee `.extern .func` and you provide the definition at link time —
either another pyptx module (JIT-linked with `pyptx.linker`) or a cubin
compiled from CUDA C++.

```python
from pyptx import kernel, reg, ptx
from pyptx.types import u32, u64


@kernel(raw_params=(("u64.ptr.global.palign1", "out"),), block=(256, 1, 1), arch="sm_90")
def call_add_one(out):
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = add_one(tid)                      # the call — that's the whole story
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), y)
    ptx.ret()
```

(The `ld.param` / `cvta` / address arithmetic is ordinary kernel plumbing —
the new part is the `y = add_one(tid)` line.)

Inspect it:

```python
print(call_add_one.ptx())
```

The module declares the reference and the entry — nothing else:

```ptx
.extern .func (.param .b32 func_retval0) add_one
(
	.param .b32 add_one_param_0
)
;

.visible .entry call_add_one(
	.param .u64 .ptr .global .align 1 out
)
{
	// ... register declarations and address arithmetic elided ...
	mov.u32 %r0, %tid.x;
	{
		.param .b32 param0;
		st.param.u32 [param0], %r0;
		.param .b32 retval0;
		call.uni (retval0), add_one, (param0);
		ld.param.u32 %r1, [retval0];
	}
	// ... store to out ...
}
```

What to notice:

- Each call is a `{ ... }` callseq block: values are marshalled through
  block-local `.param` declarations with `st.param`, the call is
  `call.uni (retval0), name, (param0, ...);` — return parameters come
  *before* the function name — and the result is `ld.param`-ed back.
  Block-local names like `param0` may repeat across callseq blocks; that is
  how NVCC emits calls too.
- The callee appears as an `.extern .func` declaration — NVCC's
  separate-compilation spelling. ptxas rejects a call without such a
  prototype ("requires call prototype"), so every referenced function gets
  one, once per module.
- Because the module carries references only, it is **not loadable
  standalone**: `cuModuleLoadData` fails on unresolved symbols until the
  definitions are linked in.

### Providing the Definition at Link Time

**From pyptx.** Export each device function to its own module
(`add_one.ptx()`), then JIT-link caller and definitions with
`pyptx.linker.link()`; the returned cubin goes to `cuModuleLoadData` as
usual:

```python
from pyptx.linker import link

cubin = link([
    call_add_one.ptx(),
    add_one.ptx(arch="sm_120"),
])
```

**Linking needs no GPU.** `link()` goes through `libnvJitLink` (CUDA
toolkit 12+, or the `nvidia-nvjitlink` pip wheel) and requires no CUDA
context and no visible device — pass `arch=` explicitly and link on a
build box or in CI, then load and launch the cubin wherever the GPU is.
Without `arch=`, the architecture is detected from CUDA device 0 when one
is visible, and linking fails with a request to pass `arch=` otherwise.
The library must be at least as new as the PTX it is handed (it carries
its own ptxas): a CUDA 12.0 `libnvJitLink` cannot assemble PTX ISA 8.7
for sm_120, so pin the wheel to a toolkit minor that knows your target.
Failures carry the nvJitLink log: a missing definition is reported by
name (`Undefined reference to 'add_one'`), as are duplicate definitions
and architecture mismatches.

**From CUDA C++.** Write the definition against the generated header and
compile it to a cubin; the bytes link the same way:

```bash
nvcc -arch=sm_120 -rdc=true -cubin def.cu -o def.cubin
```

```python
cubin = link([call_add_one.ptx(), open("def.cubin", "rb").read()])
```

A **relocatable object** from `nvcc -dc` works too, passed as a
`(data, kind)` pair — device code objects and cubins share the ELF magic,
so the kind must be stated:

```bash
nvcc -arch=sm_120 -rdc=true -dc def.cu -o def.o
```

```python
cubin = link([call_add_one.ptx(), (open("def.o", "rb").read(), "object")])
```

Accepted kinds are `"ptx"`, `"cubin"`, `"object"`, `"fatbin"`, `"ltoir"`
and `"library"`; plain `str` inputs are PTX and plain `bytes` are assumed
cubins.

The two sources mix freely — a kernel can reference one device function
exported from pyptx and another written in CUDA C++.

### From Another Device Function

Device functions compose: a body can call other device functions. The
call is the same callseq block, and the callee is declared `.extern` in
the exported module — never embedded. Every device function is its own
module: `add_two.ptx()` declares `add_one` and defines `add_two`, so
link every definition module you use:

```python
@device_function(args=(u32,), return_type=u32)
def add_two(x):
    y = add_one(x)      # same machinery, one level deeper
    r = reg.scalar(u32)
    ptx.add(u32, r, y, 1)
    return r
```

```python
cubin = link([
    call_add_two.ptx(),
    add_two.ptx(arch=arch),
    add_one.ptx(arch=arch),   # add_two's own reference
])
```

The `extern "C"` header declares only the function you exported; helpers
stay private unless you export (and link) them too.

## Template Parameters

Keyword-only parameters in the body's signature are **template
parameters**: they are baked into the trace as plain Python values, the
same rule `@kernel` uses. The unspecialized function traces with the
signature defaults; `.specialize(**kw)` returns a *variant* with the
values pinned — and a variant is a distinct PTX symbol:

```python
@device_function(args=(u32,), return_type=u32)
def scale_add(x, *, SCALE=2):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, SCALE)          # SCALE is a plain int at trace time
    ptx.add(u32, r, r, 1)
    return r

fast = scale_add.specialize(SCALE=4)   # binds the symbol scale_add_SCALE4
```

Bind once (a variant object *is* one symbol), then call the variant like
any device function. The callseq, the `.extern .func` declaration and the
`extern "C"` header all carry the mangled name; each variant exports its
own definition module, so link every variant you call:

```python
cubin = link([
    caller.ptx(),
    scale_add.specialize(SCALE=2).ptx(arch=arch),
    scale_add.specialize(SCALE=4).ptx(arch=arch),
])
```

The rules:

- **One bind, one symbol.** The default name is the root name suffixed
  with the sorted values (`scale_add_SCALE4`); pass `name="fast_path"` to
  choose your own. Binds are memoized per function, so repeated
  `.specialize(SCALE=4)` calls return the same object — and the same
  traced `.func`. Specializing a specialization merges the values and
  re-mangles from the root name (`fast.specialize(SCALE=8)` is
  `scale_add_SCALE8`, not `..._SCALE4_SCALE8`).
- **Values are trace-time Python, never registers.** Use them for array
  counts (`reg.array(f32, N // 32)`), immediate operands, and Python
  `if`-elision in the body. The `.param` ABI (`args=`/`return_type`) is
  fixed at decoration and shared by every variant — positional parameters
  stay registers, exactly like `@kernel` (keyword-only = baked in,
  positional = runtime).
- **Collisions fail at bind time.** Shadowing the base's own symbol,
  reusing a sibling variant's name for different values, or aliasing an
  existing bind to a new name all raise immediately — not later, inside
  ptxas or the linker.
- **A template parameter without a default must be pinned.** A body with
  `def scale_add(x, *, SCALE)` cannot trace or be called until
  `.specialize(SCALE=...)` fixes the value: the symbol would otherwise
  reference a definition that cannot be built.

## External Calls: From CUDA C++

Export the function as a standalone PTX module plus a matching C++
declaration:

```python
add_one.export(
    path="build/add_one.ptx",
    header="build/add_one.cuh",
    arch="sm_120",
)
```

`add_one.ptx`:

```ptx
.version 8.7
.target sm_120
.address_size 64

.visible .func (.param .b32 add_one_retval0) add_one(
	.param .b32 add_one_param_0
)
{
	.reg .u32 %r0;
	.reg .u32 %r1;
	ld.param.u32 %r0, [add_one_param_0];
	add.u32 %r1, %r0, 1;
	st.param.u32 [add_one_retval0], %r1;
	ret;
}
```

`add_one.cuh`:

```cpp
// Generated by pyptx from device function 'add_one'.
// Do not edit: must match the PTX ABI of add_one.ptx.
#pragma once

extern "C" __device__
unsigned int add_one(unsigned int x);
```

Any CUDA C++ translation unit can now call it. The caller only needs the
declaration — put it in its own `.cu` (see the inlining note below):

```cpp
#include "add_one.cuh"

__global__ void test_kernel(unsigned int* out, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        out[tid] = add_one((unsigned)tid);
    }
}
```

Build with separate compilation and device linking:

```bash
# Python-generated PTX into a relocatable device object
nvcc -arch=sm_120 --device-c add_one.ptx -o add_one.o

# CUDA C++ caller as relocatable device code
nvcc -arch=sm_120 -dc caller.cu -o caller.o

# Device-link and host-link
nvcc -arch=sm_120 caller.o add_one.o -o app
```

If your host GCC is newer than the toolkit supports, NVCC will tell you to
add `-allow-unsupported-compiler`.

The declaration is `extern "C"` because device-function symbols are
**unmangled** — kernels get C++-mangled names (`_Z11test_kernelPji`), while
`extern "C" __device__` functions keep their plain name in the SASS.

## ABI Conventions

The generated PTX matches what NVCC itself emits:

| Convention | Value |
|---|---|
| Parameter slots | untyped `.param .bN` — the `ld.param`/`st.param` access width carries the type |
| Return value | leading `(.param .bN <fn>_retval0)` group, written with `st.param` before `ret`; void functions carry none |
| Call site | `call.uni (ret), name, (args);` inside a `{ // callseq }` block (no `(ret)` group for void) |
| References | `.extern .func` declarations (NVCC rdc spelling, `;` after the parameter list, retval slot named `func_retval0`); a call requires a prototype in its module |
| Symbol naming | `extern "C"` device functions are unmangled |

You rarely need to think about these — they are listed because generated
PTX is meant to be read.

## Toolchain Notes (External Calls)

Three NVCC behaviors surprise people.

- **Unreferenced functions are stripped.** `nvcc -ptx` on a `.cu` file drops
  a device function that no kernel in that file calls, unless you compile
  with `-rdc=true`. The PTX *pyptx exports* always keeps the `.func` — you
  compile it directly with `nvcc --device-c`.
- **Same-TU calls are inlined.** If you define the function in the same
  `.cu` file that calls it, NVVM inlines it even under `-rdc=true` and no
  ABI call remains. That is not a failure — it is how NVCC treats
  `extern "C"` device functions. The real ABI call only exists when caller
  and callee are in *different* translation units, which is exactly the
  exported-PTX setup above.
- **Runtime and toolkit versions must match.** Device linking a CUDA 13.3
  `nvlink` against a 13.5 pip-installed runtime fails with
  `newer than toolkit`. Pin the pip runtime wheel to the toolkit's minor
  version (e.g. `nvidia-cuda-runtime==13.3.*`), or pass `-cudadevrt=none`
  at device-link time when your device code does not use CUDA Dynamic
  Parallelism.
- **Static shared memory is module-private under separate compilation.**
  A `__shared__` variable in a separately compiled device function gets
  its own copy: two modules declaring the same-named static `.shared`
  end up with two distinct buffers, and a device function cannot reach
  the kernel's static shared memory by redeclaring the same name. To
  share a buffer across separately compiled code, use extern shared —
  the kernel side with `@kernel(extern_smem=...)` (`.extern .shared`,
  backed by dynamic shared memory at launch) and `extern __shared__`
  in the CUDA C++ definition. pyptx device functions have no
  shared-memory API, so this only arises for C++ definitions.

## Limitations

The ABI covers the six scalar types listed above.
Not supported:

- **Any other scalar** — 8/16-bit (`u8`, `s8`, `u16`, `s16`, `f16`,
  `bf16`), packed halves (`f16x2`, `bf16x2`), untyped (`b32`, `b64`) —
  rejected at decoration time: no param ABI is defined for them.
- **`pred` parameters or returns; pointer, aggregate, or multiple
  return values.** Each needs its own param-ABI variant
  (predicates cannot cross the `.param` interface directly, pointers need
  address-space handling, aggregates need alignment rules). All are
  incremental additions on the same skeleton and can be layered on later.
- **Returning from Python control flow** — a device-function body has a
  single exit: return once at the end. Write explicit control flow with
  `ptx` primitives (labels and `bra`) inside the body instead.
- **jax/torch launch paths** — kernels that reference device functions
  must be linked before loading (`pyptx.linker` or `nvcc -dlink`); the
  higher-level launchers compile whole-program shims and cannot link yet.
  Kernels that don't call device functions are unaffected. Calling such a
  kernel fails fast with the unresolved names (e.g. ``kernel 'x' references
  device function(s) 'add_one' ...``) rather than a cryptic driver error.

## Reference

- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [PTX Writers Guide to Interoperability](https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/)
- [NVCC separate compilation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
