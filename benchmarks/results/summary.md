# Benchmark Results

- **Dataset:** `dim=512`, `n=2000`, `queries=200`, `k=10`, `metric=cosine`, `clusters=40`, `noise_scale=0.35`
- **HNSW Params:** `m=16`, `ef_construction=120`, `ef_search=96`, `seed=42`
- **Kernel:** `aarch64-unrolled8`

| Implementation | Recall@k | QPS | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Python exact baseline | 1.0000 | 58.82 | 16.885 | 17.666 |
| Rust exact brute-force | 1.0000 | 6167.01 | - | - |
| Rust HNSW (`aarch64-unrolled8`) | 0.9390 | 7292.78 | 0.135 | 0.154 |

- **Rust HNSW vs Python baseline QPS speedup:** `123.97x`
- **Rust exact vs Python baseline QPS speedup:** `104.84x`
- **Rust index build time:** `2045.18 ms`
- **Rust end-to-end subprocess wall time (incl. JSON I/O + build + exact check):** `2568.96 ms`
- **Recall vs Python exact ground truth:** `0.9390`
