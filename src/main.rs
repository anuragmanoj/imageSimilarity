#![forbid(unsafe_code)]
//! Stdin/stdout JSON CLI supporting `index`, `query`, and `bench` modes.

use std::collections::HashSet;
use std::io::{self, Read};
use std::time::Instant;

use image_similarity::json_io::{parse_json, JsonValue};
use image_similarity::simd::active_kernel_name;
use image_similarity::{
    normalize_vector, EmbeddingId, Error, HnswConfig, HnswIndex, Metric, SearchResult, SplitMix64,
};

/// Maximum accepted stdin payload size (64 MiB) to prevent unbounded allocation DoS.
const MAX_STDIN_BYTES: usize = 64 * 1024 * 1024;
/// Maximum synthetic benchmark vector dimension.
const MAX_BENCH_DIM: usize = 65_536;
/// Maximum synthetic benchmark corpus size.
const MAX_BENCH_ITEMS: usize = 1_000_000;
/// Maximum synthetic benchmark query count.
const MAX_BENCH_QUERIES: usize = 100_000;
/// Maximum aggregate synthetic benchmark vector memory budget (256 MiB).
const MAX_BENCH_VECTOR_BYTES: usize = 256 * 1024 * 1024;

fn main() {
    if let Err(err) = run() {
        let msg = JsonValue::Object(vec![(
            "error".to_string(),
            JsonValue::String(err.to_string()),
        )])
        .to_json_string()
        .unwrap_or_else(|_| "{\"error\":\"internal serialization error\"}".to_string());
        eprintln!("{msg}");
        std::process::exit(1);
    }
}

fn parse_mode(args: &[String]) -> Result<String, Error> {
    match args {
        [mode] if matches!(mode.as_str(), "index" | "query" | "bench") => Ok(mode.clone()),
        [flag, mode]
            if flag == "--mode" && matches!(mode.as_str(), "index" | "query" | "bench") =>
        {
            Ok(mode.clone())
        }
        _ => Err(Error::ParseError(
            "usage: image-similarity <index|query|bench> | --mode <index|query|bench>".to_string(),
        )),
    }
}

fn read_bounded_stdin<R: Read>(reader: R, max_bytes: usize) -> Result<String, Error> {
    let limit = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::new();
    reader
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| Error::ParseError(format!("failed reading stdin: {e}")))?;
    if buf.len() > max_bytes {
        return Err(Error::ParseError(format!(
            "stdin payload exceeds maximum size of {max_bytes} bytes"
        )));
    }
    String::from_utf8(buf)
        .map_err(|e| Error::ParseError(format!("stdin payload is not valid UTF-8: {e}")))
}

fn run() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = parse_mode(&args)?;

    let input = read_bounded_stdin(io::stdin(), MAX_STDIN_BYTES)?;
    let req = parse_json(&input)?;

    let resp = match mode.as_str() {
        "index" => handle_index(&req)?,
        "query" => handle_query(&req)?,
        "bench" => handle_bench(&req)?,
        _ => unreachable!(),
    };
    let out = resp.to_json_string()?;
    println!("{out}");
    Ok(())
}

fn parse_config(req: &JsonValue) -> Result<(usize, Metric, HnswConfig), Error> {
    let dim = req
        .get("dim")
        .ok_or_else(|| Error::ParseError("missing required field: dim".to_string()))?
        .as_usize()?;
    let metric = match req.get("metric") {
        Some(v) => Metric::parse_name(v.as_str()?)?,
        None => Metric::Cosine,
    };
    let defaults = HnswConfig::default();
    let m = match req.get("m") {
        Some(v) => v.as_usize()?,
        None => defaults.m,
    };
    let ef_construction = match req.get("ef_construction") {
        Some(v) => v.as_usize()?,
        None => defaults.ef_construction,
    };
    let ef_search = match req.get("ef_search") {
        Some(v) => v.as_usize()?,
        None => defaults.ef_search,
    };
    let seed = match req.get("seed") {
        Some(v) => v.as_u64()?,
        None => defaults.seed,
    };
    let cfg = HnswConfig::new(m, ef_construction, ef_search, seed)?;
    Ok((dim, metric, cfg))
}

fn build_index_from_items(
    items: &[JsonValue],
    dim: usize,
    metric: Metric,
    cfg: HnswConfig,
) -> Result<(HnswIndex, f64), Error> {
    let mut index = HnswIndex::new(dim, metric, cfg)?;
    let start = Instant::now();
    for item in items {
        let raw_id = item
            .get("id")
            .ok_or_else(|| Error::ParseError("item missing field: id".to_string()))?
            .as_u64()?;
        let id = EmbeddingId::new(raw_id)?;
        let vec = item
            .get("vector")
            .ok_or_else(|| Error::ParseError("item missing field: vector".to_string()))?
            .as_f32_vec()?;
        index.insert(id, &vec)?;
    }
    let build_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((index, build_ms))
}

fn results_to_json(results: &[SearchResult]) -> JsonValue {
    JsonValue::Array(
        results
            .iter()
            .map(|r| {
                JsonValue::Object(vec![
                    ("id".to_string(), JsonValue::Uint(r.id.get())),
                    ("score".to_string(), JsonValue::Float(f64::from(r.score))),
                ])
            })
            .collect(),
    )
}

fn handle_index(req: &JsonValue) -> Result<JsonValue, Error> {
    let (dim, metric, cfg) = parse_config(req)?;
    let items = req
        .get("items")
        .ok_or_else(|| Error::ParseError("missing required field: items".to_string()))?
        .as_array()?;
    let (index, build_ms) = build_index_from_items(items, dim, metric, cfg)?;
    let entry_id = match index.entry_id() {
        Some(id) => JsonValue::Uint(id.get()),
        None => JsonValue::Null,
    };
    Ok(JsonValue::Object(vec![
        ("mode".to_string(), JsonValue::String("index".to_string())),
        ("count".to_string(), JsonValue::Uint(index.len() as u64)),
        ("dim".to_string(), JsonValue::Uint(index.dim() as u64)),
        (
            "metric".to_string(),
            JsonValue::String(index.metric().as_str().to_string()),
        ),
        (
            "kernel".to_string(),
            JsonValue::String(active_kernel_name().to_string()),
        ),
        (
            "max_level".to_string(),
            JsonValue::Uint(index.max_level() as u64),
        ),
        ("entry_id".to_string(), entry_id),
        ("build_ms".to_string(), JsonValue::Float(build_ms)),
    ]))
}

fn handle_query(req: &JsonValue) -> Result<JsonValue, Error> {
    let (dim, metric, cfg) = parse_config(req)?;
    let items = req
        .get("items")
        .ok_or_else(|| Error::ParseError("missing required field: items".to_string()))?
        .as_array()?;
    let queries = req
        .get("queries")
        .ok_or_else(|| Error::ParseError("missing required field: queries".to_string()))?
        .as_array()?;
    let (index, build_ms) = build_index_from_items(items, dim, metric, cfg)?;

    let mut all_results = Vec::with_capacity(queries.len());
    let mut latencies_ms = Vec::with_capacity(queries.len());
    let q_start = Instant::now();
    for q_obj in queries {
        let vec = q_obj
            .get("vector")
            .ok_or_else(|| Error::ParseError("query missing field: vector".to_string()))?
            .as_f32_vec()?;
        let k = q_obj
            .get("k")
            .ok_or_else(|| Error::ParseError("query missing field: k".to_string()))?
            .as_usize()?;
        let ef = match q_obj.get("ef_search") {
            Some(v) => v.as_usize()?,
            None => cfg.ef_search,
        };
        let t0 = Instant::now();
        let hits = index.search_with_ef(&vec, k, ef)?;
        latencies_ms.push(JsonValue::Float(t0.elapsed().as_secs_f64() * 1000.0));
        all_results.push(results_to_json(&hits));
    }
    let total_query_ms = q_start.elapsed().as_secs_f64() * 1000.0;

    Ok(JsonValue::Object(vec![
        ("mode".to_string(), JsonValue::String("query".to_string())),
        ("count".to_string(), JsonValue::Uint(index.len() as u64)),
        ("dim".to_string(), JsonValue::Uint(index.dim() as u64)),
        (
            "metric".to_string(),
            JsonValue::String(index.metric().as_str().to_string()),
        ),
        (
            "kernel".to_string(),
            JsonValue::String(active_kernel_name().to_string()),
        ),
        ("build_ms".to_string(), JsonValue::Float(build_ms)),
        (
            "total_query_ms".to_string(),
            JsonValue::Float(total_query_ms),
        ),
        ("latencies_ms".to_string(), JsonValue::Array(latencies_ms)),
        ("results".to_string(), JsonValue::Array(all_results)),
    ]))
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn make_unit_vec(rng: &mut SplitMix64, dim: usize) -> Result<Vec<f32>, Error> {
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        v.push((rng.next_f64_open01() as f32) * 2.0 - 1.0);
    }
    normalize_vector(&v, dim)
}

fn validate_bench_bounds(dim: usize, n: usize, q_count: usize) -> Result<(), Error> {
    if dim > MAX_BENCH_DIM {
        return Err(Error::InvalidConfig("bench dim exceeds maximum bound"));
    }
    if n > MAX_BENCH_ITEMS {
        return Err(Error::InvalidConfig("bench n exceeds maximum bound"));
    }
    if q_count > MAX_BENCH_QUERIES {
        return Err(Error::InvalidConfig("bench queries exceeds maximum bound"));
    }
    let total_bytes = n
        .checked_add(q_count)
        .and_then(|total| total.checked_mul(dim))
        .and_then(|floats| floats.checked_mul(std::mem::size_of::<f32>()))
        .ok_or(Error::InvalidConfig(
            "bench allocation size exceeds maximum byte budget",
        ))?;
    if total_bytes > MAX_BENCH_VECTOR_BYTES {
        return Err(Error::InvalidConfig(
            "bench allocation size exceeds maximum byte budget",
        ));
    }
    Ok(())
}

fn handle_bench(req: &JsonValue) -> Result<JsonValue, Error> {
    let (dim, metric, cfg) = parse_config(req)?;
    let k = match req.get("k") {
        Some(v) => v.as_usize()?,
        None => 10,
    };

    let (index, build_ms, query_vecs): (HnswIndex, f64, Vec<Vec<f32>>) =
        if let Some(items_val) = req.get("items") {
            let items = items_val.as_array()?;
            let q_items = req
                .get("queries")
                .ok_or_else(|| Error::ParseError("bench with items requires queries".to_string()))?
                .as_array()?;
            let (idx, b_ms) = build_index_from_items(items, dim, metric, cfg)?;
            let mut qs = Vec::with_capacity(q_items.len());
            for q in q_items {
                qs.push(q.as_f32_vec()?);
            }
            (idx, b_ms, qs)
        } else {
            let n = req
                .get("n")
                .ok_or_else(|| Error::ParseError("bench requires either items or n".to_string()))?
                .as_usize()?;
            let q_count = match req.get("queries") {
                Some(v) => v.as_usize()?,
                None => 100,
            };
            validate_bench_bounds(dim, n, q_count)?;
            let data_seed = match req.get("data_seed") {
                Some(v) => v.as_u64()?,
                None => 1234,
            };
            let mut rng = SplitMix64::new(data_seed);
            let mut idx = HnswIndex::new(dim, metric, cfg)?;
            let b_start = Instant::now();
            for i in 1..=(n as u64) {
                let v = make_unit_vec(&mut rng, dim)?;
                idx.insert(EmbeddingId::new(i)?, &v)?;
            }
            let b_ms = b_start.elapsed().as_secs_f64() * 1000.0;
            let mut qs = Vec::with_capacity(q_count);
            for _ in 0..q_count {
                qs.push(make_unit_vec(&mut rng, dim)?);
            }
            (idx, b_ms, qs)
        };

    let mut exact_sets: Vec<HashSet<EmbeddingId>> = Vec::with_capacity(query_vecs.len());
    let ex_start = Instant::now();
    for q in &query_vecs {
        let exact = index.exact_search(q, k)?;
        exact_sets.push(exact.into_iter().map(|r| r.id).collect());
    }
    let exact_total_ms = ex_start.elapsed().as_secs_f64() * 1000.0;

    let mut latencies_ms = Vec::with_capacity(query_vecs.len());
    let mut hits_total = 0usize;
    let mut expected_total = 0usize;
    let q_start = Instant::now();
    for (q, truth) in query_vecs.iter().zip(exact_sets.iter()) {
        let t0 = Instant::now();
        let approx = if metric == Metric::Cosine {
            let unit = normalize_vector(q, dim)?;
            index.search_unit(&unit, k, cfg.ef_search)?
        } else {
            index.search(q, k)?
        };
        latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        hits_total += approx.iter().filter(|r| truth.contains(&r.id)).count();
        expected_total += truth.len();
    }
    let total_query_ms = q_start.elapsed().as_secs_f64() * 1000.0;
    let mut sorted_lat = latencies_ms;
    sorted_lat.sort_by(|a, b| a.total_cmp(b));

    let q_secs = (total_query_ms / 1000.0).max(1e-9);
    let ex_secs = (exact_total_ms / 1000.0).max(1e-9);
    let qps = query_vecs.len() as f64 / q_secs;
    let exact_qps = query_vecs.len() as f64 / ex_secs;
    let recall = if expected_total == 0 {
        1.0
    } else {
        hits_total as f64 / expected_total as f64
    };

    Ok(JsonValue::Object(vec![
        ("mode".to_string(), JsonValue::String("bench".to_string())),
        ("dim".to_string(), JsonValue::Uint(dim as u64)),
        ("n".to_string(), JsonValue::Uint(index.len() as u64)),
        (
            "queries".to_string(),
            JsonValue::Uint(query_vecs.len() as u64),
        ),
        ("k".to_string(), JsonValue::Uint(k as u64)),
        (
            "metric".to_string(),
            JsonValue::String(metric.as_str().to_string()),
        ),
        (
            "kernel".to_string(),
            JsonValue::String(active_kernel_name().to_string()),
        ),
        ("m".to_string(), JsonValue::Uint(cfg.m as u64)),
        (
            "ef_construction".to_string(),
            JsonValue::Uint(cfg.ef_construction as u64),
        ),
        (
            "ef_search".to_string(),
            JsonValue::Uint(cfg.ef_search as u64),
        ),
        ("seed".to_string(), JsonValue::Uint(cfg.seed)),
        ("build_ms".to_string(), JsonValue::Float(build_ms)),
        (
            "total_query_ms".to_string(),
            JsonValue::Float(total_query_ms),
        ),
        ("qps".to_string(), JsonValue::Float(qps)),
        (
            "p50_ms".to_string(),
            JsonValue::Float(percentile_ms(&sorted_lat, 0.50)),
        ),
        (
            "p95_ms".to_string(),
            JsonValue::Float(percentile_ms(&sorted_lat, 0.95)),
        ),
        (
            "p99_ms".to_string(),
            JsonValue::Float(percentile_ms(&sorted_lat, 0.99)),
        ),
        ("recall_at_k".to_string(), JsonValue::Float(recall)),
        (
            "exact_total_query_ms".to_string(),
            JsonValue::Float(exact_total_ms),
        ),
        ("exact_qps".to_string(), JsonValue::Float(exact_qps)),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_stdin_enforces_byte_limit() {
        let ok = read_bounded_stdin("hello".as_bytes(), 5).unwrap();
        assert_eq!(ok, "hello");
        let err = read_bounded_stdin("hello!".as_bytes(), 5).unwrap_err();
        assert!(matches!(err, Error::ParseError(_)));
    }

    #[test]
    fn bench_bounds_reject_aggregate_overflow_and_overbudget_combos() {
        assert!(validate_bench_bounds(128, 1000, 100).is_ok());
        // Individually within limits, but 65536 * (1_000_000 + 100_000) * 4 >> 256 MiB.
        assert!(matches!(
            validate_bench_bounds(MAX_BENCH_DIM, MAX_BENCH_ITEMS, MAX_BENCH_QUERIES),
            Err(Error::InvalidConfig(_))
        ));
        assert!(matches!(
            validate_bench_bounds(MAX_BENCH_DIM, 2000, 0),
            Err(Error::InvalidConfig(_))
        ));
    }
}
