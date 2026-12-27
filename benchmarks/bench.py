#!/usr/bin/env python3
"""Reproducible benchmark comparing pure-Python baseline vs image-similarity Rust CLI.

Generates deterministic clustered unit-norm embeddings (reflecting semantic
image-embedding structure) and evaluates both a pure-Python brute-force cosine
baseline and the compiled Rust HNSW binary on the exact same dataset and queries.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from adapter import ImageSimilarityClient, default_binary_path  # noqa: E402


def _normalize(vec: list[float]) -> list[float]:
    norm_sq = 0.0
    for x in vec:
        norm_sq += x * x
    inv = 1.0 / math.sqrt(norm_sq)
    return [x * inv for x in vec]


def generate_dataset(
    dim: int,
    n: int,
    num_queries: int,
    seed: int = 1234,
    clusters: int = 40,
    noise_scale: float = 0.35,
) -> tuple[list[dict[str, Any]], list[list[float]]]:
    """Generates deterministic clustered unit-norm embeddings and query vectors."""
    rng = random.Random(seed)
    centers = [_normalize([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(clusters)]

    items: list[dict[str, Any]] = []
    for idx in range(1, n + 1):
        center = centers[(idx - 1) % clusters]
        raw = [c + rng.gauss(0.0, noise_scale) for c in center]
        items.append({"id": idx, "vector": _normalize(raw)})

    queries: list[list[float]] = []
    for idx in range(num_queries):
        center = centers[idx % clusters]
        raw = [c + rng.gauss(0.0, noise_scale) for c in center]
        queries.append(_normalize(raw))

    return items, queries


def _cosine_dist_unit(a: list[float], b: list[float]) -> float:
    dot = 0.0
    for x, y in zip(a, b):
        dot += x * y
    if dot > 1.0:
        dot = 1.0
    elif dot < -1.0:
        dot = -1.0
    return 1.0 - dot


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((len(sorted_vals) - 1) * p))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return sorted_vals[idx]


def run_python_baseline(
    items: list[dict[str, Any]],
    queries: list[list[float]],
    k: int,
) -> tuple[list[set[int]], dict[str, float]]:
    """Runs pure-Python exact brute-force cosine search and records latency stats."""
    vecs = [item["vector"] for item in items]
    ids = [int(item["id"]) for item in items]
    latencies_ms: list[float] = []
    truth_sets: list[set[int]] = []

    t_start = time.perf_counter()
    for q in queries:
        q0 = time.perf_counter()
        scored = [(_cosine_dist_unit(q, v), item_id) for v, item_id in zip(vecs, ids)]
        top_k = heapq.nsmallest(k, scored)
        latencies_ms.append((time.perf_counter() - q0) * 1000.0)
        truth_sets.append({item_id for _, item_id in top_k})
    total_ms = (time.perf_counter() - t_start) * 1000.0

    sorted_lat = sorted(latencies_ms)
    qps = len(queries) / max(total_ms / 1000.0, 1e-9)
    return truth_sets, {
        "total_query_ms": total_ms,
        "qps": qps,
        "p50_ms": _percentile(sorted_lat, 0.50),
        "p95_ms": _percentile(sorted_lat, 0.95),
        "p99_ms": _percentile(sorted_lat, 0.99),
    }


def compute_recall(
    results: list[list[dict[str, Any]]],
    truth_sets: list[set[int]],
) -> float:
    """Computes deduplicated recall@k and rejects mismatched result counts."""
    if len(results) != len(truth_sets):
        raise ValueError(
            f"result count mismatch: got {len(results)}, expected {len(truth_sets)}"
        )
    hits = 0
    total = 0
    for approx_list, truth in zip(results, truth_sets):
        seen_ids = {int(row["id"]) for row in approx_list}
        hits += len(seen_ids & truth)
        total += len(truth)
    return hits / total if total else 1.0


def render_markdown(report: dict[str, Any]) -> str:
    params = report["parameters"]
    py = report["python_baseline"]
    rs = report["rust_hnsw"]
    return (
        "# Benchmark Results\n\n"
        f"- **Dataset:** `dim={params['dim']}`, `n={params['n']}`, "
        f"`queries={params['queries']}`, `k={params['k']}`, "
        f"`metric={params['metric']}`, `clusters={params['clusters']}`, "
        f"`noise_scale={params['noise_scale']}`\n"
        f"- **HNSW Params:** `m={params['m']}`, "
        f"`ef_construction={params['ef_construction']}`, "
        f"`ef_search={params['ef_search']}`, `seed={params['seed']}`\n"
        f"- **Kernel:** `{rs['kernel']}`\n\n"
        "| Implementation | Recall@k | QPS | p50 (ms) | p95 (ms) |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"| Python exact baseline | 1.0000 | {py['qps']:.2f} | {py['p50_ms']:.3f} | {py['p95_ms']:.3f} |\n"
        f"| Rust exact brute-force | 1.0000 | {rs['exact_qps']:.2f} | - | - |\n"
        f"| Rust HNSW (`{rs['kernel']}`) | {rs['recall_at_k']:.4f} | {rs['qps']:.2f} | "
        f"{rs['p50_ms']:.3f} | {rs['p95_ms']:.3f} |\n\n"
        f"- **Rust HNSW vs Python baseline QPS speedup:** `{report['speedup_rust_hnsw_vs_python']:.2f}x`\n"
        f"- **Rust exact vs Python baseline QPS speedup:** `{report['speedup_rust_exact_vs_python']:.2f}x`\n"
        f"- **Rust index build time:** `{rs['build_ms']:.2f} ms`\n"
        f"- **Rust end-to-end subprocess wall time (incl. JSON I/O + build + exact check):** "
        f"`{rs['subprocess_wall_ms']:.2f} ms`\n"
        f"- **Recall vs Python exact ground truth:** `{report['recall_vs_python']:.4f}`\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Python baseline vs Rust HNSW CLI")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", choices=["cosine"], default="cosine")
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=120)
    parser.add_argument("--ef-search", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=1234)
    parser.add_argument("--clusters", type=int, default=40)
    parser.add_argument("--noise-scale", type=float, default=0.35)
    parser.add_argument("--min-recall", type=float, default=0.90)
    parser.add_argument("--binary", type=str, default=None)
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()
    for name in ("dim", "n", "queries", "k", "clusters", "ef_search"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.m < 2:
        parser.error("--m must be at least 2")
    if args.ef_construction < args.m:
        parser.error("--ef-construction must be >= --m")
    if args.noise_scale < 0.0:
        parser.error("--noise-scale must be non-negative")
    if not (0.0 <= args.min_recall <= 1.0):
        parser.error("--min-recall must be within [0.0, 1.0]")

    bin_path = Path(args.binary).resolve() if args.binary else default_binary_path()
    client = ImageSimilarityClient(bin_path)

    items, queries = generate_dataset(
        dim=args.dim,
        n=args.n,
        num_queries=args.queries,
        seed=args.data_seed,
        clusters=args.clusters,
        noise_scale=args.noise_scale,
    )

    py_truth, py_stats = run_python_baseline(items, queries, args.k)

    payload = {
        "dim": args.dim,
        "metric": args.metric,
        "m": args.m,
        "ef_construction": args.ef_construction,
        "ef_search": args.ef_search,
        "seed": args.seed,
        "k": args.k,
        "items": items,
        "queries": queries,
    }
    wall_start = time.perf_counter()
    rs_bench = client.bench(payload)
    wall_ms = (time.perf_counter() - wall_start) * 1000.0

    # Cross-check recall against pure-Python exact ground truth via query mode.
    query_payload = {
        "dim": args.dim,
        "metric": args.metric,
        "m": args.m,
        "ef_construction": args.ef_construction,
        "ef_search": args.ef_search,
        "seed": args.seed,
        "items": items,
        "queries": [{"vector": q, "k": args.k} for q in queries],
    }
    rs_query = client.query(query_payload)
    recall_vs_python = compute_recall(rs_query["results"], py_truth)

    report: dict[str, Any] = {
        "parameters": {
            "dim": args.dim,
            "n": args.n,
            "queries": args.queries,
            "k": args.k,
            "metric": args.metric,
            "m": args.m,
            "ef_construction": args.ef_construction,
            "ef_search": args.ef_search,
            "seed": args.seed,
            "data_seed": args.data_seed,
            "clusters": args.clusters,
            "noise_scale": args.noise_scale,
            "min_recall": args.min_recall,
        },
        "python_baseline": py_stats,
        "rust_hnsw": {
            "kernel": rs_bench["kernel"],
            "build_ms": rs_bench["build_ms"],
            "total_query_ms": rs_bench["total_query_ms"],
            "qps": rs_bench["qps"],
            "p50_ms": rs_bench["p50_ms"],
            "p95_ms": rs_bench["p95_ms"],
            "p99_ms": rs_bench["p99_ms"],
            "recall_at_k": rs_bench["recall_at_k"],
            "exact_total_query_ms": rs_bench["exact_total_query_ms"],
            "exact_qps": rs_bench["exact_qps"],
            "subprocess_wall_ms": wall_ms,
        },
        "recall_vs_python": recall_vs_python,
        "speedup_rust_hnsw_vs_python": rs_bench["qps"] / max(py_stats["qps"], 1e-9),
        "speedup_rust_exact_vs_python": rs_bench["exact_qps"] / max(py_stats["qps"], 1e-9),
    }

    if args.write_results:
        out_dir = SCRIPT_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest.json").write_text(json.dumps(report, indent=2) + "\n")
        (out_dir / "summary.md").write_text(render_markdown(report))

    print(json.dumps(report, indent=2))
    if rs_bench["recall_at_k"] < args.min_recall or recall_vs_python < args.min_recall:
        print(
            f"FAIL: recall below threshold {args.min_recall:.4f} "
            f"(rust={rs_bench['recall_at_k']:.4f}, vs_python={recall_vs_python:.4f})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
