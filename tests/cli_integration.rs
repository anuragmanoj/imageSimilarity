//! End-to-end stdin/stdout integration tests for the `image-similarity` binary.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use image_similarity::json_io::parse_json;

fn run_cli(args: &[&str], stdin_body: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_image-similarity"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn image-similarity");
    if !stdin_body.is_empty() {
        if let Some(mut pipe) = child.stdin.take() {
            let _ = pipe.write_all(stdin_body.as_bytes());
        }
    }
    child.wait_with_output().expect("wait image-similarity")
}

#[test]
fn cli_index_mode_reports_metadata() {
    let req = r#"{"dim":3,"metric":"cosine","items":[{"id":1,"vector":[1,0,0]},{"id":2,"vector":[0,1,0]}]}"#;
    let out = run_cli(&["--mode", "index"], req);
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val = parse_json(&String::from_utf8(out.stdout).unwrap()).unwrap();
    assert_eq!(val.get("count").unwrap().as_u64().unwrap(), 2);
    assert_eq!(val.get("dim").unwrap().as_u64().unwrap(), 3);
    assert_eq!(val.get("metric").unwrap().as_str().unwrap(), "cosine");
    let entry_id = val.get("entry_id").unwrap().as_u64().unwrap();
    assert!(matches!(entry_id, 1 | 2), "entry_id={entry_id}");
}

#[test]
fn cli_query_mode_returns_ranked_results() {
    let req = r#"{
        "dim": 2,
        "metric": "l2_squared",
        "items": [
            {"id": 10, "vector": [1.0, 0.0]},
            {"id": 20, "vector": [0.0, 1.0]},
            {"id": 30, "vector": [0.9, 0.1]}
        ],
        "queries": [
            {"vector": [1.0, 0.0], "k": 2}
        ]
    }"#;
    let out = run_cli(&["query"], req);
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val = parse_json(&String::from_utf8(out.stdout).unwrap()).unwrap();
    let first_q = val.get("results").unwrap().as_array().unwrap()[0]
        .as_array()
        .unwrap();
    assert_eq!(first_q.len(), 2);
    assert_eq!(first_q[0].get("id").unwrap().as_u64().unwrap(), 10);
    assert_eq!(first_q[1].get("id").unwrap().as_u64().unwrap(), 30);
}

#[test]
fn cli_bench_mode_computes_recall_and_latency() {
    let req = r#"{"dim":16,"n":120,"queries":20,"k":5,"m":8,"ef_construction":48,"ef_search":32,"seed":7}"#;
    let out = run_cli(&["--mode", "bench"], req);
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val = parse_json(&String::from_utf8(out.stdout).unwrap()).unwrap();
    let recall = val.get("recall_at_k").unwrap().as_f64().unwrap();
    assert!((0.90..=1.0).contains(&recall), "recall={recall}");
    assert!(val.get("qps").unwrap().as_f64().unwrap() > 0.0);
    assert!(val.get("p95_ms").unwrap().as_f64().unwrap() >= 0.0);
}

#[test]
fn cli_rejects_invalid_mode_malformed_json_and_duplicate_id() {
    assert!(!run_cli(&["--mode", "bogus"], "").status.success());
    assert!(!run_cli(&["index"], "{invalid").status.success());
    let dup = r#"{"dim":2,"items":[{"id":1,"vector":[1,0]},{"id":1,"vector":[0,1]}]}"#;
    let out = run_cli(&["index"], dup);
    assert!(!out.status.success());
    let err = parse_json(&String::from_utf8(out.stderr).unwrap()).unwrap();
    assert!(err
        .get("error")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("duplicate"));
}
