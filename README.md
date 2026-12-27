# image-similarity

Zero-dependency Rust HNSW approximate nearest-neighbor search engine for fixed-dimension image embeddings (e.g., 384/512/768/1024/1536-d vectors).

## Features

- Pure `std` Rust (Edition 2021, MSRV 1.70, empty `[dependencies]`, `#![forbid(unsafe_code)]`)
- Metrics with uniform lower-is-closer distance scores:
  - `Cosine`: `1.0 - cos_sim(x, y)` over pre-normalized unit vectors (`f64` norm accumulation)
  - `L2Squared`: sum of squared coordinate differences
  - `DotProduct`: negated inner product `-dot(x, y)`
- Deterministic topology via seeded `SplitMix64` level sampling and index-ordered graph storage
- Layer-0 sole-incoming-edge preservation so runs of identical vectors stay reachable beyond `m_max0` and `ef_construction`
- Safe 8-lane unrolled distance kernels (`aarch64`/`x86_64`) verified within `1e-5` against the 4-lane scalar fallback
- Runtime `ef_search` policy (`set_ef_search`, `search_with_policy`) and validated unit-vector fast path (`search_unit`)
- Strict zero-dependency JSON CLI (`index`, `query`, `bench`) and Python subprocess adapter (`benchmarks/adapter.py`)

## Build & Verify

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
python3 benchmarks/bench.py --dim 512 --n 2000 --queries 200 --k 10 --min-recall 0.90
```

## CLI Usage

Pass `--mode <index|query|bench>` (or a positional mode) with a JSON request on `stdin`:

```sh
echo '{"dim":3,"metric":"cosine","items":[{"id":1,"vector":[1,0,0]},{"id":2,"vector":[0,1,0]}]}' \
  | ./target/release/image-similarity --mode index
```

## Benchmark Snapshot (`dim=512`, `n=2000`, `queries=200`, `k=10`)

Clustered unit-norm embeddings (`clusters=40`, `noise_scale=0.35`, `m=16`, `ef_construction=120`, `ef_search=96`, `seed=42`). See `benchmarks/results/summary.md` and `benchmarks/results/latest.json` for full details.

| Implementation | Recall@10 | QPS | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Python exact baseline | 1.0000 | 58.25 | 17.008 | 18.432 |
| Rust exact brute-force | 1.0000 | 6259.56 | - | - |
| Rust HNSW (`aarch64-unrolled8`) | 0.9390 | 7365.57 | 0.135 | 0.147 |

- Rust HNSW vs Python exact baseline speedup: **`126.45x`**
- Rust exact vs Python exact baseline speedup: **`107.46x`**
- Recall vs Python exact ground truth: **`0.9390`**
- Rust index build time: **`2069.12 ms`**

## Architecture Decisions

- `DECISIONS.md` — summary index of project decisions
- `docs/adr/0001-zero-dependency-rust.md`
- `docs/adr/0002-safe-unrolled-distance-kernels.md`
