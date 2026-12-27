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
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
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
        if self.pos + 4 > self.bytes.len() {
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
