# image-similarity

Zero-dependency Rust HNSW approximate nearest-neighbor search engine for fixed-dimension image embeddings (e.g., 384/512/768/1024-d vectors).

## Highlights

- Pure `std` Rust (Edition 2021, empty `[dependencies]`, `#![forbid(unsafe_code)]`)
- Metrics: `Cosine` (pre-normalized unit vectors), `L2Squared`, `DotProduct`
- Deterministic graph topology via seeded `SplitMix64` level sampling
- Safe unrolled distance kernels with scalar fallback parity checks
- JSON CLI (`index`, `query`, `bench`) plus Python benchmark harness

## Build & Verify

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

Detailed benchmark results and architecture notes will be added as milestones complete.
