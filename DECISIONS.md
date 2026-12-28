# Decisions

## ADR-001: Zero External Dependencies (`std` only)
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Build `image-similarity` strictly on the Rust standard library with an empty `[dependencies]` table and a minimal custom JSON codec in `src/json_io.rs`.
- **Rationale:** Keeps clean compilation under a few seconds, eliminates supply-chain maintenance, and ensures portable builds across architectures without external crate graphs.
- **Alternatives considered:** `serde`/`serde_json` for JSON parsing and `rand`/`ordered-float` crates; rejected to keep zero external dependencies.

## ADR-002: Safe Unrolled Distance Kernels (`#![forbid(unsafe_code)]`)
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Implement distance kernels using safe 8-lane unrolled slice loops with architecture-gated dispatch (`aarch64` / `x86_64`) and a 4-lane scalar reference fallback instead of `unsafe` SIMD intrinsics.
- **Rationale:** Eliminates undefined-behavior surface, passes strict clippy checks without `unsafe` exemptions, and allows LLVM autovectorization in release builds while remaining verified against the scalar fallback within `1e-5`.
- **Alternatives considered:** Raw `std::arch::aarch64` NEON and `std::arch::x86_64` AVX2 intrinsics; deferred until benchmark profiling justifies unsafe blocks.

## ADR-003: Uniform Lower-Is-Closer Search Scores & Pre-Normalized Cosine
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Store pre-normalized unit vectors for `Metric::Cosine` (using `f64` norm accumulation to prevent `f32` overflow/underflow) and return distance scores where lower is always closer (`1 - cos_sim`, `||x - y||^2`, and `-dot(x, y)`), breaking ties by `EmbeddingId` ascending.
- **Rationale:** Unifies HNSW heap ordering across metrics, guards against zero-norm division producing `NaN`, and ensures deterministic query results across runs.
- **Alternatives considered:** Returning raw similarity for cosine/dot; rejected to keep heap invariants and result comparison uniform.

## ADR-004: Deterministic Topology via SplitMix64 & Node-Indexed Layers
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Sample HNSW levels with a seeded `SplitMix64` PRNG and store graph edges, heaps, and flat vector storage in index-ordered `Vec` structures rather than iterating `HashMap`.
- **Rationale:** Guarantees identical graph construction and query outputs for any fixed seed and vector sequence.
- **Alternatives considered:** Default `HashMap` iteration or OS entropy seeding; rejected because results would not be reproducible.

## ADR-005: v0.2 Adversarial Hardening & Bounded Resource Guards
- **Status:** Accepted
- **Date:** 2026-12-28
- **Summary:** Bound CLI stdin reads (`64 MiB`) and synthetic benchmark sizes, guard `Visited::mark` against out-of-bounds indexing, clamp negative/out-of-range RNG inputs in `level_from_unit`, and migrate fixed-width distance kernels to `slice::as_chunks` (MSRV `1.88`).
- **Rationale:** Prevents untrusted CLI payloads from triggering OOM aborts or panics and keeps strict `clippy -D warnings` clean on modern Rust toolchains.
- **Alternatives considered:** Leaving stdin unbounded or allowing `chunks_exact` warnings; rejected to maintain strict hardening invariants.
