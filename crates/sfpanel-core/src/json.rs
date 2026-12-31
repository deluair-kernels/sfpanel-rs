use std::collections::BTreeMap;

use crate::error::SfError;

/// Minimal zero-dependency JSON value AST.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (`f64`).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key ordering.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON string into a `JsonValue`.
    pub fn parse(input: &str) -> Result<Self, SfError> {
        let bytes = input.as_bytes();
        let mut pos = 0usize;
        let val = parse_value(bytes, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err(SfError::ParseError(format!(
                "trailing characters at byte {pos}"
            )));
        }
        Ok(val)
    }

    /// Serializes this value into compact JSON.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this value into pretty-printed JSON.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    /// Returns object field by key if `self` is an `Object`.
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Extracts an `f64` number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            _ => None,
        }
    }

    /// Extracts a `usize` integer if non-negative and exact.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(v) if v.is_finite() && *v >= 0.0 && v.fract() == 0.0 => Some(*v as usize),
            _ => None,
        }
    }

    /// Extracts a `&str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts a `bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extracts a slice of `JsonValue` if `Array`.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => {
                if n.is_finite() {
                    out.push_str(&format!("{n}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(arr) if !arr.is_empty() => {
                let all_prim = arr
                    .iter()
                    .all(|v| matches!(v, Self::Number(_) | Self::Bool(_) | Self::Null));
                if all_prim && arr.len() <= 16 {
                    self.write_compact(out);
                    return;
                }
                out.push_str("[\n");
                for (i, item) in arr.iter().enumerate() {
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    item.write_pretty(out, indent + 2);
                    if i + 1 < arr.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(map) if !map.is_empty() => {
                out.push_str("{\n");
                for (i, (k, v)) in map.iter().enumerate() {
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    write_escaped_str(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if i + 1 < map.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\n' | b'\r' | b'\t') {
        *pos += 1;
    }
}

fn parse_value(b: &[u8], pos: &mut usize) -> Result<JsonValue, SfError> {
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err(SfError::ParseError(
            "unexpected end of JSON input".to_string(),
        ));
    }
    match b[*pos] {
        b'n' => {
            if b[*pos..].starts_with(b"null") {
                *pos += 4;
                Ok(JsonValue::Null)
            } else {
                Err(SfError::ParseError(format!(
                    "invalid literal at byte {}",
                    *pos
                )))
            }
        }
        b't' => {
            if b[*pos..].starts_with(b"true") {
                *pos += 4;
                Ok(JsonValue::Bool(true))
            } else {
                Err(SfError::ParseError(format!(
                    "invalid literal at byte {}",
                    *pos
                )))
            }
        }
        b'f' => {
            if b[*pos..].starts_with(b"false") {
                *pos += 5;
                Ok(JsonValue::Bool(false))
            } else {
                Err(SfError::ParseError(format!(
                    "invalid literal at byte {}",
                    *pos
                )))
            }
        }
        b'"' => Ok(JsonValue::String(parse_string(b, pos)?)),
        b'[' => {
            *pos += 1;
            skip_ws(b, pos);
            let mut arr = Vec::new();
            if *pos < b.len() && b[*pos] == b']' {
                *pos += 1;
                return Ok(JsonValue::Array(arr));
            }
            loop {
                arr.push(parse_value(b, pos)?);
                skip_ws(b, pos);
                if *pos >= b.len() {
                    return Err(SfError::ParseError("unterminated JSON array".to_string()));
                }
                match b[*pos] {
                    b',' => *pos += 1,
                    b']' => {
                        *pos += 1;
                        return Ok(JsonValue::Array(arr));
                    }
                    c => {
                        return Err(SfError::ParseError(format!(
                            "unexpected byte '{}' in array at {}",
                            c as char, *pos
                        )))
                    }
                }
            }
        }
        b'{' => {
            *pos += 1;
            skip_ws(b, pos);
            let mut map = BTreeMap::new();
            if *pos < b.len() && b[*pos] == b'}' {
                *pos += 1;
                return Ok(JsonValue::Object(map));
            }
            loop {
                skip_ws(b, pos);
                if *pos >= b.len() || b[*pos] != b'"' {
                    return Err(SfError::ParseError(format!(
                        "expected string key in object at byte {}",
                        *pos
                    )));
                }
                let key = parse_string(b, pos)?;
                skip_ws(b, pos);
                if *pos >= b.len() || b[*pos] != b':' {
                    return Err(SfError::ParseError(format!(
                        "expected ':' after key '{key}' at byte {}",
                        *pos
                    )));
                }
                *pos += 1;
                let val = parse_value(b, pos)?;
                map.insert(key, val);
                skip_ws(b, pos);
                if *pos >= b.len() {
                    return Err(SfError::ParseError("unterminated JSON object".to_string()));
                }
                match b[*pos] {
                    b',' => *pos += 1,
                    b'}' => {
                        *pos += 1;
                        return Ok(JsonValue::Object(map));
                    }
                    c => {
                        return Err(SfError::ParseError(format!(
                            "unexpected byte '{}' in object at {}",
                            c as char, *pos
                        )))
                    }
                }
            }
        }
        b'-' | b'0'..=b'9' => parse_number(b, pos),
        c => Err(SfError::ParseError(format!(
            "unexpected byte '{}' at {}",
            c as char, *pos
        ))),
    }
}

fn parse_string(b: &[u8], pos: &mut usize) -> Result<String, SfError> {
    if *pos >= b.len() || b[*pos] != b'"' {
        return Err(SfError::ParseError("expected '\"'".to_string()));
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let ch = b[*pos];
        if ch == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if ch == b'\\' {
            *pos += 1;
            if *pos >= b.len() {
                return Err(SfError::ParseError(
                    "unterminated escape sequence".to_string(),
                ));
            }
            match b[*pos] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if *pos + 4 >= b.len() {
                        return Err(SfError::ParseError("incomplete unicode escape".to_string()));
                    }
                    let hex = std::str::from_utf8(&b[*pos + 1..*pos + 5]).map_err(|_| {
                        SfError::ParseError("invalid unicode escape utf8".to_string())
                    })?;
                    let code = u32::from_str_radix(hex, 16).map_err(|_| {
                        SfError::ParseError("invalid unicode escape hex".to_string())
                    })?;
                    let c = char::from_u32(code)
                        .ok_or_else(|| SfError::ParseError("invalid unicode scalar".to_string()))?;
                    out.push(c);
                    *pos += 4;
                }
                other => {
                    return Err(SfError::ParseError(format!(
                        "invalid escape '\\{}'",
                        other as char
                    )))
                }
            }
            *pos += 1;
        } else if ch < 0x80 {
            out.push(ch as char);
            *pos += 1;
        } else {
            let s = std::str::from_utf8(&b[*pos..])
                .map_err(|_| SfError::ParseError("invalid UTF-8 inside JSON string".to_string()))?;
            if let Some(c) = s.chars().next() {
                out.push(c);
                *pos += c.len_utf8();
            }
        }
    }
    Err(SfError::ParseError("unterminated JSON string".to_string()))
}

fn parse_number(b: &[u8], pos: &mut usize) -> Result<JsonValue, SfError> {
    let start = *pos;
    if b[*pos] == b'-' {
        *pos += 1;
    }
    while *pos < b.len() && b[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos < b.len() && b[*pos] == b'.' {
        *pos += 1;
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }
    if *pos < b.len() && (b[*pos] == b'e' || b[*pos] == b'E') {
        *pos += 1;
        if *pos < b.len() && (b[*pos] == b'+' || b[*pos] == b'-') {
            *pos += 1;
        }
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
        }
    }
    let slice = std::str::from_utf8(&b[start..*pos])
        .map_err(|_| SfError::ParseError("invalid number bytes".to_string()))?;
    let val = slice
        .parse::<f64>()
        .map_err(|_| SfError::ParseError(format!("invalid floating point literal '{slice}'")))?;
    if !val.is_finite() {
        return Err(SfError::ParseError(format!(
            "non-finite JSON number '{slice}'"
        )));
    }
    Ok(JsonValue::Number(val))
}
