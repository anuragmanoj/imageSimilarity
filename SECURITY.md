# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x / main | Yes |

## Security Architecture & Invariants

`image-similarity` is designed as a zero-dependency, memory-safe Rust library and CLI:

- **No `unsafe` code:** Both the library (`src/lib.rs`) and binary (`src/main.rs`) enforce `#![forbid(unsafe_code)]`.
- **Zero external dependencies:** `[dependencies]` in `Cargo.toml` is empty, eliminating third-party supply-chain exposure.
- **Strict input validation:**
  - Vector dimensions must be non-zero and match the configured index dimension.
  - All vector components must be finite (`NaN`, `+inf`, `-inf` are rejected).
  - Cosine indexing and querying reject zero-norm vectors and use `f64` norm accumulation to prevent `f32` overflow/underflow.
  - Embedding IDs must be non-zero and unique.
- **Resource & DoS bounds:**
  - `src/json_io.rs` enforces a maximum container nesting depth (`MAX_DEPTH = 128`) and rejects trailing tokens, unescaped control bytes, and invalid UTF-16 surrogate pairs.
  - `src/main.rs` caps stdin payloads at `64 MiB` (`MAX_STDIN_BYTES`) and bounds synthetic benchmark allocations (`MAX_BENCH_DIM`, `MAX_BENCH_ITEMS`, `MAX_BENCH_QUERIES`).
  - `src/rng.rs` clamps level sampling strictly to `0..=MAX_LEVEL` (`32`).
  - `src/hnsw.rs` guards visited-set indexing against out-of-bounds node access.

## Reporting a Vulnerability

If you discover a security issue (such as a panic on untrusted input, unbounded memory allocation, or integrity bug), please report it privately via GitHub Security Advisories on `anuragmanoj/imageSimilarity` rather than opening a public issue.

Please include:
- A minimal reproducer (JSON payload or Rust test case)
- Expected vs. actual behavior
- Rust toolchain version (`rustc --version`)

Reports are acknowledged within 72 hours.
