# Benchmark Results

- **Dataset:** `dim=512`, `n=2000`, `queries=200`, `k=10`, `metric=cosine`, `clusters=40`, `noise_scale=0.35`
- **HNSW Params:** `m=16`, `ef_construction=120`, `ef_search=96`, `seed=42`
- **Kernel:** `aarch64-unrolled8`

| Implementation | Recall@k | QPS | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Python exact baseline | 1.0000 | 58.25 | 17.008 | 18.432 |
| Rust exact brute-force | 1.0000 | 6259.56 | - | - |
| Rust HNSW (`aarch64-unrolled8`) | 0.9390 | 7365.57 | 0.135 | 0.147 |

- **Rust HNSW vs Python baseline QPS speedup:** `126.45x`
- **Rust exact vs Python baseline QPS speedup:** `107.46x`
- **Rust index build time:** `2069.12 ms`
- **Rust end-to-end subprocess wall time (incl. JSON I/O + build + exact check):** `2615.03 ms`
- **Recall vs Python exact ground truth:** `0.9390`
