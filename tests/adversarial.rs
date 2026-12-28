//! Deterministic adversarial and malformed-input stress suite.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use image_similarity::json_io::{parse_json, JsonValue, MAX_DEPTH};
use image_similarity::{
    normalize_vector, validate_vector, EmbeddingId, Error, HnswConfig, HnswIndex, Metric,
    SplitMix64, MAX_LEVEL,
};

fn run_cli_bytes(args: &[&str], stdin_bytes: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_image-similarity"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn image-similarity");
    if let Some(mut pipe) = child.stdin.take() {
        let _ = pipe.write_all(stdin_bytes);
    }
    child.wait_with_output().expect("wait image-similarity")
}

#[test]
fn json_nesting_dos_is_rejected_without_stack_overflow() {
    let deep_arr = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
    let deep_obj = "{\"a\":".repeat(MAX_DEPTH + 1) + "null" + &"}".repeat(MAX_DEPTH + 1);
    let mut mixed = String::new();
    let mut close = String::new();
    for i in 0..=MAX_DEPTH {
        if i % 2 == 0 {
            mixed.push('[');
            close.insert(0, ']');
        } else {
            mixed.push_str("{\"k\":");
            close.insert(0, '}');
        }
    }
    mixed.push('0');
    mixed.push_str(&close);

    for payload in [&deep_arr, &deep_obj, &mixed] {
        let err = parse_json(payload).unwrap_err();
        assert!(matches!(err, Error::ParseError(_)), "unexpected err: {err}");
    }
}

#[test]
fn malformed_json_escapes_and_numbers_are_rejected() {
    let hostile = [
        r#""\uD800\u0041""#,
        r#""\uDC00""#,
        r#""\u12""#,
        r#""\x41""#,
        "\"ctrl\u{0001}byte\"",
        "1e9999",
        "-1e9999",
        "-01",
        "{1:2}",
        r#"{"a":1,"b":}"#,
    ];
    for payload in hostile {
        assert!(
            matches!(parse_json(payload), Err(Error::ParseError(_))),
            "expected ParseError for {payload:?}"
        );
    }

    let overflow_u64 = parse_json("18446744073709551616").unwrap();
    assert!(matches!(overflow_u64.as_u64(), Err(Error::ParseError(_))));
    let huge = parse_json("1e308").unwrap();
    assert!(matches!(huge.as_f32(), Err(Error::ParseError(_))));
    assert!(matches!(
        JsonValue::Float(f64::NEG_INFINITY).to_json_string(),
        Err(Error::ParseError(_))
    ));
}

#[test]
fn non_finite_and_zero_norm_vectors_are_rejected() {
    let dim = 4;
    let non_finite_cases: [[f32; 4]; 4] = [
        [f32::NAN, 0.0, 0.0, 1.0],
        [0.0, f32::INFINITY, 0.0, 1.0],
        [0.0, 0.0, f32::NEG_INFINITY, 1.0],
        [1.0, 0.0, 0.0, f32::NAN],
    ];
    for (idx, vec) in non_finite_cases.iter().enumerate() {
        assert_eq!(
            validate_vector(vec, dim),
            Err(Error::NonFiniteVector { index: idx })
        );
        assert_eq!(
            normalize_vector(vec, dim),
            Err(Error::NonFiniteVector { index: idx })
        );
    }

    for zero in [[0.0_f32; 4], [-0.0_f32; 4]] {
        assert_eq!(normalize_vector(&zero, dim), Err(Error::ZeroNormVector));
    }

    // Extreme finite magnitudes must normalize without overflow or underflow to NaN.
    let huge = normalize_vector(&[f32::MAX, 0.0, 0.0, 0.0], dim).unwrap();
    assert!((huge[0] - 1.0).abs() < 1e-6);
    let tiny = normalize_vector(&[f32::MIN_POSITIVE, 0.0, 0.0, 0.0], dim).unwrap();
    assert!((tiny[0] - 1.0).abs() < 1e-6);
}

#[test]
fn rng_level_from_unit_stays_within_bounds_for_hostile_inputs() {
    let unit_samples = [
        0.0,
        -0.0,
        -1.0,
        1.0,
        2.0,
        f64::MIN_POSITIVE,
        1.0 - f64::EPSILON,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let ml_values = [
        0.0,
        -1.0,
        0.5,
        1.0,
        f64::MAX,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    for u in unit_samples {
        for ml in ml_values {
            let level = SplitMix64::level_from_unit(u, ml);
            assert!(
                level <= MAX_LEVEL,
                "out of bounds level={level} for u={u}, ml={ml}"
            );
        }
    }

    assert_eq!(SplitMix64::level_from_unit(0.0, 1.0), MAX_LEVEL);
    assert_eq!(SplitMix64::level_from_unit(1.0, 1.0), 0);
    assert_eq!(SplitMix64::level_from_unit(f64::NAN, 1.0), 0);
    assert_eq!(SplitMix64::level_from_unit(0.5, f64::INFINITY), MAX_LEVEL);
    assert_eq!(SplitMix64::level_from_unit(2.0, -10.0), 0);
}

#[test]
fn hostile_config_and_extreme_vectors_never_panic() {
    assert!(HnswConfig::new(0, 10, 10, 1).is_err());
    assert!(HnswConfig::new(usize::MAX, usize::MAX, 10, 1).is_err());
    assert!(HnswIndex::new(0, Metric::Cosine, HnswConfig::default()).is_err());

    let cfg = HnswConfig::new(4, 16, 16, 42).unwrap();
    for metric in [Metric::L2Squared, Metric::DotProduct] {
        let mut idx = HnswIndex::new(2, metric, cfg).unwrap();
        idx.insert(EmbeddingId::new(1).unwrap(), &[1e38, 1e38])
            .unwrap();
        idx.insert(EmbeddingId::new(2).unwrap(), &[-1e38, -1e38])
            .unwrap();
        let hits = idx.search_with_ef(&[1e38, 0.0], usize::MAX, 32).unwrap();
        assert_eq!(hits.len(), 2);
    }
}

#[test]
fn cli_rejects_oversized_bench_bounds_and_invalid_utf8() {
    let huge_bench = r#"{"dim":16,"n":100000000,"queries":10,"k":5}"#;
    let out = run_cli_bytes(&["--mode", "bench"], huge_bench.as_bytes());
    assert!(!out.status.success());
    let err = parse_json(&String::from_utf8(out.stderr).unwrap()).unwrap();
    assert!(err
        .get("error")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("maximum bound"));

    let bad_utf8 = run_cli_bytes(&["index"], &[0xff, 0xfe, 0xfd]);
    assert!(!bad_utf8.status.success());
    let err = parse_json(&String::from_utf8(bad_utf8.stderr).unwrap()).unwrap();
    assert!(err
        .get("error")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("UTF-8"));
}
