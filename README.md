LoFloat is a library for simulating varying precision and length floating point formats.

This project is funded by an STTR grant with University of California, Berkeley and Arith Inc.

## Building

The CUDA GEMM path depends on a forked CUTLASS (`SudhanvaKulkarni123/cutlass`) that threads LoFloat accumulation parameters through the GEMM stack. It is vendored as a git submodule under `third_party/cutlass`.

Fresh clone:

```bash
git clone --recursive git@github.com:SudhanvaKulkarni123/LoFloat.git
```

Existing clone:

```bash
git submodule update --init --recursive
```

Build PyTorch extension either via `./install.sh` or `LOFLOAT_USE_CUDA=1 pip install -e /path/to/LoFloat --no-build-isolation`).

## Build configuration flags

Every flag is spelled the same way in all three places it appears: as an environment variable, as a
`-D` define, and as a macro in the source. They are read by `setup.py`, `CMakeLists.txt` and
`test/Makefile` alike, and derived in `src/platform_macros.h`.

Set these to turn a backend on or off:

| Flag | Description |
| --- | --- |
| `LOFLOAT_USE_CUDA` | Build the GPU paths, so a linked CUDA kernel may be called. Requires `nvcc`; auto-detects `CUDA_HOME`. Off by default. |
| `LOFLOAT_USE_OPENMP` | Compile the multithreaded CPU GEMM loops. Also pass `-fopenmp`, or the flag is downgraded to 0 with a warning. Off by default. |
| `LOFLOAT_USE_BLIS` | Compile in the BLIS micro-kernel backend (`src/blis_lof_gemm.hpp`). Needs a built `libblis` on the include path. Off by default. |
| `LOFLOAT_USE_CUTLASS` | Compile in the CUTLASS GEMM/conv backend. Defaults to on whenever `LOFLOAT_USE_CUDA` is set and CUTLASS is reachable. |
| `LOFLOAT_USE_XSIMD` | Use the xsimd SIMD backend in this translation unit. Defaults to on wherever xsimd is reachable and `nvcc` is not the compiler. |
| `LOFLOAT_USE_TORCH` | Enable the `c10::Half` support (`Traits`, `abs`, `bit_cast`). Defaults to on wherever `<c10/util/Half.h>` is reachable, including CPU-only Torch builds. |
| `LOFLOAT_ENABLE_EXCEPT` | Enable IEEE-754 exception-flag signalling. The exception environment is host-only and unsynchronized, so this is really only valid single-threaded on the CPU. Off by default. |
| `LOFLOAT_USE_FENV_INEXACT` | Read the hardware `FE_INEXACT` flag, used mainly by `RoundToOdd`. Host-only. Off by default. |

Derived from the compiler, never set by hand:

| Flag | Description |
| --- | --- |
| `LOFLOAT_NVCC` | Is `nvcc` parsing this translation unit (either pass)? Gates nvcc-only syntax such as `__device__` and `cuda::std::*`. |
| `LOFLOAT_COMPILER_GCC` / `_CLANG` / `_MSVC` | Which host compiler is in use; at most one is 1. |
| `__CUDA_ARCH__` | Not a LoFloat flag — the device-codegen pass is detected with the compiler's own macro, used raw and deliberately left unwrapped. |

Two conventions matter when reading or editing the source:

- Every flag above is **always defined**, as `0` or `1`. Test them with `#if LOFLOAT_USE_XSIMD`, never
  with `#ifdef` (always true) or `#ifndef` (always false). They also work inside `if constexpr`.
- An undefined macro silently evaluates to `0` inside `#if`, so any translation unit testing a flag
  must `#include "platform_macros.h"` first.

`LOFLOAT_NVCC` and `LOFLOAT_USE_CUDA` are separate on purpose and cannot be merged: `LoPy_bind.cpp`
is a host `.cpp` compiled by clang++/g++ in a GPU build, so it has `LOFLOAT_USE_CUDA=1` and
`LOFLOAT_NVCC=0` at the same time. This is also why `LOFLOAT_USE_XSIMD` keys off `LOFLOAT_NVCC`
rather than the build flag — xsimd is unusable because nvcc cannot parse its batch types, which is a
fact about the compiler, not about the build.

The pre-rename spellings `USE_CUDA`, `_LOFOPENMP`, `LOFLOAT_EXCEPTIONS` / `ENABLE_EXCEPT` and
`USE_FENV_INEXACT` are still accepted as inputs, so existing build lines keep working.
