# ADR-0002: Safe Unrolled Distance Kernels (`#![forbid(unsafe_code)]`)

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

`std::arch::aarch64` NEON and `std::arch::x86_64` AVX2 intrinsics require `unsafe` blocks and platform-specific verification paths.

## Decision

Forbid `unsafe` crate-wide (`#![forbid(unsafe_code)]`) and implement distance kernels using safe 8-lane unrolled slice accumulators dispatched via `#[cfg(target_arch)]` on `aarch64` and `x86_64`, paired with a 4-lane scalar fallback verified within `1e-5` across dimensions `1..1536`.

## Consequences

- Zero undefined-behavior surface and strict clippy compliance without exemptions.
- LLVM autovectorizes the 8-lane loops cleanly in `--release` builds (`7,292.78 QPS` at `dim=512`, `n=2000`, `k=10`, `123.97x` over the pure-Python baseline).
- Raw intrinsics can be revisited behind feature flags if future profiling shows a bottleneck on larger datasets.
