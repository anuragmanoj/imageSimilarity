# ADR-0001: Zero External Dependencies (`std` Only)

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

An approximate nearest-neighbor CLI for image embeddings needs fast clean compilation, predictable portability, and minimal maintenance overhead.

## Decision

Keep `[dependencies]` empty in `Cargo.toml` and build the entire crate—including the `SplitMix64` RNG, HNSW graph, distance kernels, and strict JSON codec (`src/json_io.rs`)—strictly on the Rust standard library (Edition 2021, MSRV 1.70).

## Consequences

- Release compilation takes under 2 seconds on Apple Silicon (`1.85s` measured).
- No third-party crate graph or transitive dependency updates.
- JSON parsing is scoped to RFC 8259 values with exact `u64`/`i64` numbers and a 128-level nesting cap.
