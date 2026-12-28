//! Minimal zero-dependency strict JSON parser and serializer.

use std::fmt::Write as _;

use crate::types::Error;

/// Maximum permitted container nesting depth during parsing.
pub const MAX_DEPTH: usize = 128;

/// Owned JSON value with exact `u64`/`i64` integer preservation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Non-negative integer preserving full `u64` precision.
    Uint(u64),
    /// Signed negative integer preserving full `i64` precision.
    Int(i64),
    /// Finite IEEE-754 floating-point number.
    Float(f64),
    /// Owned UTF-8 string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Insertion-ordered JSON object entries.
    Object(Vec<(String, JsonValue)>),
}

/// Parses a complete UTF-8 JSON document, rejecting trailing tokens and excessive nesting.
pub fn parse_json(input: &str) -> Result<JsonValue, Error> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(Error::ParseError(format!(
            "unexpected trailing token at byte {}",
            parser.pos
        )));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), Error> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(Error::ParseError(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, Error> {
        if depth > MAX_DEPTH {
            return Err(Error::ParseError("JSON nesting depth exceeded".to_string()));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => Ok(JsonValue::String(self.parse_string()?)),
            Some(b'[') => {
                if depth >= MAX_DEPTH {
                    return Err(Error::ParseError("JSON nesting depth exceeded".to_string()));
                }
                self.parse_array(depth + 1)
            }
            Some(b'{') => {
                if depth >= MAX_DEPTH {
                    return Err(Error::ParseError("JSON nesting depth exceeded".to_string()));
                }
                self.parse_object(depth + 1)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(Error::ParseError(format!(
                "unexpected byte 0x{ch:02x} at byte {}",
                self.pos
            ))),
            None => Err(Error::ParseError(
                "unexpected end of JSON input".to_string(),
            )),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, Error> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => {
                    return Err(Error::ParseError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, Error> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(Error::ParseError(format!(
                    "expected object key string at byte {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next() != Some(b':') {
                return Err(Error::ParseError(format!(
                    "expected ':' at byte {}",
                    self.pos
                )));
            }
            let value = self.parse_value(depth)?;
            entries.push((key, value));
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(entries)),
                _ => {
                    return Err(Error::ParseError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, Error> {
        if self.bytes.len().saturating_sub(self.pos) < 4 {
            return Err(Error::ParseError("truncated unicode escape".to_string()));
        }
        let slice = &self.bytes[self.pos..self.pos + 4];
        if !slice.iter().all(u8::is_ascii_hexdigit) {
            return Err(Error::ParseError(
                "invalid hex digit in unicode escape".to_string(),
            ));
        }
        let s = std::str::from_utf8(slice)
            .map_err(|_| Error::ParseError("invalid unicode escape bytes".to_string()))?;
        let code = u16::from_str_radix(s, 16)
            .map_err(|_| Error::ParseError("invalid unicode escape value".to_string()))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, Error> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' {
                    break;
                }
                if b < 0x20 {
                    return Err(Error::ParseError(format!(
                        "unescaped control byte 0x{b:02x} in string"
                    )));
                }
                self.pos += 1;
            }
            if self.pos > start {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| Error::ParseError("invalid UTF-8 in JSON string".to_string()))?;
                out.push_str(chunk);
            }
            match self.next() {
                Some(b'"') => return Ok(out),
                Some(b'\\') => match self.next() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'b') => out.push('\u{0008}'),
                    Some(b'f') => out.push('\u{000c}'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(b'u') => {
                        let first = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&first) {
                            if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                return Err(Error::ParseError(
                                    "missing low surrogate in unicode escape".to_string(),
                                ));
                            }
                            let second = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err(Error::ParseError(
                                    "invalid low surrogate value".to_string(),
                                ));
                            }
                            let cp = 0x10000
                                + (((u32::from(first) - 0xD800) << 10)
                                    | (u32::from(second) - 0xDC00));
                            char::from_u32(cp).ok_or_else(|| {
                                Error::ParseError("invalid surrogate scalar value".to_string())
                            })?
                        } else if (0xDC00..=0xDFFF).contains(&first) {
                            return Err(Error::ParseError("unexpected low surrogate".to_string()));
                        } else {
                            char::from_u32(u32::from(first)).ok_or_else(|| {
                                Error::ParseError("invalid unicode scalar value".to_string())
                            })?
                        };
                        out.push(ch);
                    }
                    _ => {
                        return Err(Error::ParseError(
                            "unsupported JSON string escape".to_string(),
                        ))
                    }
                },
                None => return Err(Error::ParseError("unterminated JSON string".to_string())),
                Some(_) => unreachable!(),
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, Error> {
        let start = self.pos;
        let negative = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        match self.next() {
            Some(b'0') => {
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(Error::ParseError(
                        "leading zeros are invalid in JSON".to_string(),
                    ));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(Error::ParseError("invalid JSON number".to_string())),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(Error::ParseError(
                    "missing digits after decimal point".to_string(),
                ));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(Error::ParseError("missing digits in exponent".to_string()));
            }
        }

        let token = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::ParseError("invalid number bytes".to_string()))?;
        if !is_float {
            if negative {
                if let Ok(v) = token.parse::<i64>() {
                    return if v == 0 {
                        Ok(JsonValue::Uint(0))
                    } else {
                        Ok(JsonValue::Int(v))
                    };
                }
            } else if let Ok(v) = token.parse::<u64>() {
                return Ok(JsonValue::Uint(v));
            }
        }
        let f = token
            .parse::<f64>()
            .map_err(|_| Error::ParseError(format!("invalid float literal: {token}")))?;
        if !f.is_finite() {
            return Err(Error::ParseError(format!(
                "non-finite float literal: {token}"
            )));
        }
        Ok(JsonValue::Float(f))
    }
}

impl JsonValue {
    /// Serializes this value into compact deterministic JSON text.
    pub fn to_json_string(&self) -> Result<String, Error> {
        let mut out = String::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    fn write_to(&self, out: &mut String) -> Result<(), Error> {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Uint(v) => {
                let _ = write!(out, "{v}");
            }
            Self::Int(v) => {
                let _ = write!(out, "{v}");
            }
            Self::Float(v) => {
                if !v.is_finite() {
                    return Err(Error::ParseError(
                        "cannot serialize non-finite float to JSON".to_string(),
                    ));
                }
                let normalized = if *v == 0.0 { 0.0 } else { *v };
                let _ = write!(out, "{normalized}");
            }
            Self::String(s) => write_escaped_string(s, out),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out)?;
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (key, val)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(key, out);
                    out.push(':');
                    val.write_to(out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }

    /// Looks up a field value by key when this value is a JSON object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Extracts an exact non-negative `u64` integer.
    pub fn as_u64(&self) -> Result<u64, Error> {
        match self {
            Self::Uint(v) => Ok(*v),
            Self::Int(v) if *v >= 0 => Ok(*v as u64),
            _ => Err(Error::ParseError(
                "expected non-negative integer".to_string(),
            )),
        }
    }

    /// Extracts a `usize` integer, rejecting negative or overflowing values.
    pub fn as_usize(&self) -> Result<usize, Error> {
        let v = self.as_u64()?;
        usize::try_from(v).map_err(|_| Error::ParseError("integer overflows usize".to_string()))
    }

    /// Extracts a finite `f64` from any JSON number representation.
    pub fn as_f64(&self) -> Result<f64, Error> {
        let v = match self {
            Self::Uint(u) => *u as f64,
            Self::Int(i) => *i as f64,
            Self::Float(f) => *f,
            _ => return Err(Error::ParseError("expected JSON number".to_string())),
        };
        if !v.is_finite() {
            return Err(Error::ParseError("expected finite JSON number".to_string()));
        }
        Ok(v)
    }

    /// Extracts a finite `f32` from any JSON number representation.
    pub fn as_f32(&self) -> Result<f32, Error> {
        let v = self.as_f64()? as f32;
        if !v.is_finite() {
            return Err(Error::ParseError("number overflows finite f32".to_string()));
        }
        Ok(v)
    }

    /// Extracts a string slice.
    pub fn as_str(&self) -> Result<&str, Error> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err(Error::ParseError("expected JSON string".to_string())),
        }
    }

    /// Extracts an array slice.
    pub fn as_array(&self) -> Result<&[JsonValue], Error> {
        match self {
            Self::Array(items) => Ok(items.as_slice()),
            _ => Err(Error::ParseError("expected JSON array".to_string())),
        }
    }

    /// Extracts a JSON vector of finite `f32` values.
    pub fn as_f32_vec(&self) -> Result<Vec<f32>, Error> {
        let items = self.as_array()?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(item.as_f32()?);
        }
        Ok(out)
    }
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_exact_u64_and_nested_objects() {
        let raw =
            r#"{"id":18446744073709551615,"neg":-42,"vec":[1,2.5,-0.25],"ok":true,"empty":null}"#;
        let parsed = parse_json(raw).unwrap();
        assert_eq!(parsed.get("id").unwrap().as_u64().unwrap(), u64::MAX);
        assert_eq!(parsed.get("neg").unwrap().as_f64().unwrap(), -42.0);
        assert_eq!(
            parsed.get("vec").unwrap().as_f32_vec().unwrap(),
            vec![1.0, 2.5, -0.25]
        );
        let serialized = parsed.to_json_string().unwrap();
        assert_eq!(parse_json(&serialized).unwrap(), parsed);
    }

    #[test]
    fn decodes_unicode_escapes_and_surrogate_pairs() {
        let parsed = parse_json(r#""line1\n\u0041\uD83D\uDE00""#).unwrap();
        assert_eq!(parsed.as_str().unwrap(), "line1\nA\u{1f600}");
    }

    #[test]
    fn rejects_malformed_json_inputs() {
        for bad in [
            "",
            "01",
            "1.",
            "1e",
            "true trailing",
            r#""\u123g""#,
            r#""\uD800""#,
            "\"raw\nnewline\"",
            "[1,]",
        ] {
            assert!(parse_json(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn rejects_deeply_nested_and_non_finite_json() {
        let ok_empty = "[".repeat(MAX_DEPTH) + &"]".repeat(MAX_DEPTH);
        let ok_pop = "[".repeat(MAX_DEPTH) + "1" + &"]".repeat(MAX_DEPTH);
        let too_deep_empty = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
        let too_deep_pop = "[".repeat(MAX_DEPTH + 1) + "1" + &"]".repeat(MAX_DEPTH + 1);
        let ok_obj = "{\"a\":".repeat(MAX_DEPTH) + "1" + &"}".repeat(MAX_DEPTH);
        let too_deep_obj = "{\"a\":".repeat(MAX_DEPTH + 1) + "1" + &"}".repeat(MAX_DEPTH + 1);
        assert!(parse_json(&ok_empty).is_ok());
        assert!(parse_json(&ok_pop).is_ok());
        assert!(parse_json(&ok_obj).is_ok());
        assert!(parse_json(&too_deep_empty).is_err());
        assert!(parse_json(&too_deep_pop).is_err());
        assert!(parse_json(&too_deep_obj).is_err());
        assert!(JsonValue::Float(f64::NAN).to_json_string().is_err());
        assert!(JsonValue::Float(f64::INFINITY).to_json_string().is_err());
    }

    #[test]
    fn rejects_float_as_integer_id() {
        let v = parse_json("1.5").unwrap();
        assert!(v.as_u64().is_err());
    }
}
