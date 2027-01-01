//! Lossless, zero-panic parser and deterministic serializer for `.fscn` scene documents.

use crate::{IrNode, IrScene, IrValue, NodeId, SignalConnection};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Maximum allowed nesting depth for `[` arrays and `{` maps in `.fscn` values.
const MAX_DEPTH: u16 = 128;

/// Exact powers of ten representable in IEEE-754 binary64 (`5^22 < 2^53`).
const POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Maximum integer exactly representable in IEEE-754 binary64 (`2^53 - 1`).
const MAX_EXACT_F64_INT: u64 = (1u64 << 53) - 1;

/// Errors that can occur when parsing a `.fscn` document.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum FscnParseError {
    #[error("unexpected end of file: {0}")]
    UnexpectedEof(String),
    #[error("invalid header: {0}")]
    InvalidHeader(String),
    #[error("invalid section: {0}")]
    InvalidSection(String),
    #[error("invalid attribute '{0}'")]
    InvalidAttribute(String),
    #[error("invalid value: {0}")]
    InvalidValue(String),
    #[error("invalid node id '{0}'")]
    InvalidNodeId(String),
    #[error("duplicate node id {0:?}")]
    DuplicateNode(NodeId),
    #[error("syntax error at line {line}: {message}")]
    SyntaxError { line: usize, message: String },
}

/// Serializes an `IrValue` to a deterministic string.
pub fn serialize_ir_value(val: &IrValue) -> String {
    match val {
        IrValue::Nil => "nil".to_string(),
        IrValue::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        IrValue::I64(n) => format!("{n}"),
        IrValue::F64(f) => format_f64(*f),
        IrValue::String(s) => format!("\"{}\"", escape_str(s)),
        IrValue::Vec2([x, y]) => format!("Vec2({}, {})", format_f32(*x), format_f32(*y)),
        IrValue::Vec3([x, y, z]) => format!(
            "Vec3({}, {}, {})",
            format_f32(*x),
            format_f32(*y),
            format_f32(*z)
        ),
        IrValue::Quat([x, y, z, w]) => {
            format!(
                "Quat({}, {}, {}, {})",
                format_f32(*x),
                format_f32(*y),
                format_f32(*z),
                format_f32(*w)
            )
        }
        IrValue::Color([r, g, b, a]) => {
            format!(
                "Color({}, {}, {}, {})",
                format_f32(*r),
                format_f32(*g),
                format_f32(*b),
                format_f32(*a)
            )
        }
        IrValue::NodePath(s) => format!("NodePath(\"{}\")", escape_str(s)),
        IrValue::ResourcePath(s) => format!("ResourcePath(\"{}\")", escape_str(s)),
        IrValue::Array(arr) => {
            let mut out = String::from("[");
            for (i, elem) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serialize_ir_value(elem));
            }
            out.push(']');
            out
        }
        IrValue::Map(map) => {
            let mut out = String::from("{");
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format!("\"{}\": {}", escape_str(k), serialize_ir_value(v)));
            }
            out.push('}');
            out
        }
    }
}

/// Formats an `f64` deterministically and losslessly.
pub fn format_f64(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else {
        let s = format!("{v}");
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            format!("{s}.0")
        } else {
            s
        }
    }
}

/// Formats an `f32` deterministically and losslessly.
pub fn format_f32(v: f32) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else {
        let s = format!("{v}");
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            format!("{s}.0")
        } else {
            s
        }
    }
}

/// Escapes special characters in string literals.
pub fn escape_str(s: &str) -> String {
    let bytes = s.as_bytes();
    let Some(first) = bytes
        .iter()
        .position(|&b| matches!(b, b'"' | b'\\' | b'\n' | b'\r' | b'\t'))
    else {
        return s.to_owned();
    };
    let mut out = String::with_capacity(s.len() + 8);
    out.push_str(&s[..first]);
    let mut chunk_start = first;
    for (i, &b) in bytes.iter().enumerate().skip(first) {
        let esc = match b {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            _ => continue,
        };
        out.push_str(&s[chunk_start..i]);
        out.push_str(esc);
        chunk_start = i + 1;
    }
    out.push_str(&s[chunk_start..]);
    out
}

/// Unescapes special characters in string literals without panicking.
pub fn unescape_str(s: &str) -> Result<String, FscnParseError> {
    let bytes = s.as_bytes();
    let Some(first_bs) = bytes.iter().position(|&b| b == b'\\') else {
        return Ok(s.to_owned());
    };
    let mut out = String::with_capacity(s.len());
    out.push_str(&s[..first_bs]);
    let mut pos = first_bs;
    let mut chunk_start = first_bs;
    while pos < bytes.len() {
        if bytes[pos] == b'\\' {
            out.push_str(&s[chunk_start..pos]);
            pos += 1;
            if pos >= bytes.len() {
                return Err(FscnParseError::InvalidValue(
                    "unclosed escape sequence".into(),
                ));
            }
            match bytes[pos] {
                b'"' => {
                    out.push('"');
                    pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    pos += 1;
                }
                b't' => {
                    out.push('\t');
                    pos += 1;
                }
                b if b < 0x80 => {
                    out.push(b as char);
                    pos += 1;
                }
                _ => {
                    let ch = s[pos..].chars().next().unwrap();
                    out.push(ch);
                    pos += ch.len_utf8();
                }
            }
            chunk_start = pos;
        } else {
            pos += 1;
        }
    }
    out.push_str(&s[chunk_start..]);
    Ok(out)
}

#[inline]
fn trim_fast(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start = 0;
    let mut end = bytes.len();
    while start < end && matches!(bytes[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    while end > start && matches!(bytes[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let trimmed = &s[start..end];
    if let (Some(&first), Some(&last)) = (trimmed.as_bytes().first(), trimmed.as_bytes().last())
        && (!(0x20..0x80).contains(&first) || !(0x20..0x80).contains(&last))
    {
        return trimmed.trim();
    }
    trimmed
}

#[inline]
fn split_tag_rest(inside: &str) -> (&str, &str) {
    let bytes = inside.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C) {
            return (&inside[..i], trim_fast(&inside[i..]));
        } else if b >= 0x80 {
            if let Some(ch) = inside[i..].chars().next() {
                if ch.is_whitespace() {
                    return (&inside[..i], trim_fast(&inside[i..]));
                }
                i += ch.len_utf8();
                continue;
            }
            break;
        }
        i += 1;
    }
    (inside, "")
}

#[inline]
fn parse_u32_fast(s: &str) -> Option<u32> {
    let trimmed = trim_fast(s);
    let bytes = trimmed.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if !bytes[0].is_ascii_digit() {
        return trimmed.parse::<u32>().ok();
    }
    let mut acc: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
    }
    Some(acc)
}

/// Parses a `NodeId` from format `"index:generation"`.
pub fn parse_node_id(s: &str) -> Result<NodeId, FscnParseError> {
    let clean = trim_fast(s).trim_matches('"');
    let Some((idx_str, gen_str)) = clean.split_once(':') else {
        return Err(FscnParseError::InvalidNodeId(s.to_string()));
    };
    let index =
        parse_u32_fast(idx_str).ok_or_else(|| FscnParseError::InvalidNodeId(s.to_string()))?;
    let generation =
        parse_u32_fast(gen_str).ok_or_else(|| FscnParseError::InvalidNodeId(s.to_string()))?;
    NodeId::new(index, generation).ok_or_else(|| FscnParseError::InvalidNodeId(s.to_string()))
}

/// Parses an `IrValue` from a trimmed string slice without panicking.
pub fn parse_ir_value(input: &str) -> Result<IrValue, FscnParseError> {
    let mut cursor = Cursor::new(input);
    let val = parse_ir_value_cursor(&mut cursor)?;
    cursor.skip_whitespace();
    if !cursor.is_eof() {
        return Err(FscnParseError::InvalidValue(format!(
            "trailing unexpected characters: '{}'",
            cursor.rest()
        )));
    }
    Ok(val)
}

struct Cursor<'a> {
    src: &'a str,
    pos: usize,
    depth: u16,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            depth: 0,
        }
    }

    #[inline]
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    #[inline]
    fn consume_byte(&mut self, expected: u8) -> bool {
        if self.src.as_bytes().get(self.pos) == Some(&expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn consume_tag(&mut self, tag: &str) -> bool {
        if self.rest().strip_prefix(tag).is_some() {
            self.pos += tag.len();
            true
        } else {
            false
        }
    }

    #[inline]
    fn skip_whitespace(&mut self) {
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                self.pos += 1;
            } else if b < 0x80 {
                if b == 0x0B || b == 0x0C {
                    self.pos += 1;
                } else {
                    break;
                }
            } else if let Some(ch) = self.rest().chars().next() {
                if ch.is_whitespace() {
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }

    #[inline]
    fn scan_ident(&mut self) -> &'a str {
        let bytes = self.src.as_bytes();
        let start = self.pos;
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else if b < 0x80 {
                break;
            } else if let Some(ch) = self.rest().chars().next() {
                if ch.is_alphanumeric() {
                    self.pos += ch.len_utf8();
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        &self.src[start..self.pos]
    }
}

fn parse_ir_value_cursor(cur: &mut Cursor<'_>) -> Result<IrValue, FscnParseError> {
    cur.skip_whitespace();
    let Some(first) = cur.peek_byte() else {
        return Err(FscnParseError::UnexpectedEof("expected IrValue".into()));
    };

    match first {
        b'0'..=b'9' | b'+' | b'.' => parse_number_cursor(cur),
        b'-' => {
            if cur.consume_tag("-inf") {
                Ok(IrValue::F64(f64::NEG_INFINITY))
            } else {
                parse_number_cursor(cur)
            }
        }
        b'"' => Ok(IrValue::String(
            parse_quoted_string_cow(cur)?.into_owned(),
        )),
        b't' if cur.consume_tag("true") => Ok(IrValue::Bool(true)),
        b'f' if cur.consume_tag("false") => Ok(IrValue::Bool(false)),
        b'n' => {
            if cur.consume_tag("nil") || cur.consume_tag("null") {
                Ok(IrValue::Nil)
            } else if cur.consume_tag("nan") {
                Ok(IrValue::F64(f64::NAN))
            } else {
                Err(FscnParseError::InvalidValue(format!(
                    "unexpected token when parsing number: '{}'",
                    cur.rest()
                )))
            }
        }
        b'i' if cur.consume_tag("inf") => Ok(IrValue::F64(f64::INFINITY)),
        b'V' => {
            if cur.consume_tag("Vec3") {
                Ok(IrValue::Vec3(parse_parenthesized_floats::<3>(cur)?))
            } else if cur.consume_tag("Vec2") {
                Ok(IrValue::Vec2(parse_parenthesized_floats::<2>(cur)?))
            } else {
                Err(FscnParseError::InvalidValue(format!(
                    "unexpected token when parsing number: '{}'",
                    cur.rest()
                )))
            }
        }
        b'Q' if cur.consume_tag("Quat") => Ok(IrValue::Quat(parse_parenthesized_floats::<4>(cur)?)),
        b'C' if cur.consume_tag("Color") => {
            Ok(IrValue::Color(parse_parenthesized_floats::<4>(cur)?))
        }
        b'N' if cur.consume_tag("NodePath") => {
            cur.skip_whitespace();
            if !cur.consume_byte(b'(') {
                return Err(FscnParseError::InvalidValue(
                    "expected '(' after NodePath".into(),
                ));
            }
            let s = parse_quoted_string_cow(cur)?.into_owned();
            cur.skip_whitespace();
            if !cur.consume_byte(b')') {
                return Err(FscnParseError::InvalidValue(
                    "expected ')' after NodePath".into(),
                ));
            }
            Ok(IrValue::NodePath(s))
        }
        b'R' if cur.consume_tag("ResourcePath") => {
            cur.skip_whitespace();
            if !cur.consume_byte(b'(') {
                return Err(FscnParseError::InvalidValue(
                    "expected '(' after ResourcePath".into(),
                ));
            }
            let s = parse_quoted_string_cow(cur)?.into_owned();
            cur.skip_whitespace();
            if !cur.consume_byte(b')') {
                return Err(FscnParseError::InvalidValue(
                    "expected ')' after ResourcePath".into(),
                ));
            }
            Ok(IrValue::ResourcePath(s))
        }
        b'[' => {
            if cur.depth >= MAX_DEPTH {
                return Err(FscnParseError::InvalidValue(format!(
                    "maximum nesting depth exceeded (limit: {MAX_DEPTH})"
                )));
            }
            cur.depth += 1;
            cur.pos += 1;
            let mut arr = Vec::new();
            cur.skip_whitespace();
            while !cur.is_eof() && cur.peek_byte() != Some(b']') {
                let elem = parse_ir_value_cursor(cur)?;
                arr.push(elem);
                cur.skip_whitespace();
                if cur.consume_byte(b',') {
                    cur.skip_whitespace();
                } else if cur.peek_byte() != Some(b']') {
                    cur.depth -= 1;
                    return Err(FscnParseError::InvalidValue(
                        "expected ',' or ']' in array".into(),
                    ));
                }
            }
            cur.depth -= 1;
            if !cur.consume_byte(b']') {
                return Err(FscnParseError::InvalidValue("unclosed array '['".into()));
            }
            Ok(IrValue::Array(arr))
        }
        b'{' => {
            if cur.depth >= MAX_DEPTH {
                return Err(FscnParseError::InvalidValue(format!(
                    "maximum nesting depth exceeded (limit: {MAX_DEPTH})"
                )));
            }
            cur.depth += 1;
            cur.pos += 1;
            let mut map = BTreeMap::new();
            cur.skip_whitespace();
            while !cur.is_eof() && cur.peek_byte() != Some(b'}') {
                let key = if cur.peek_byte() == Some(b'"') {
                    parse_quoted_string_cow(cur)?.into_owned()
                } else {
                    let ident = cur.scan_ident();
                    if ident.is_empty() {
                        cur.depth -= 1;
                        return Err(FscnParseError::InvalidValue("expected map key".into()));
                    }
                    ident.to_owned()
                };
                cur.skip_whitespace();
                if !cur.consume_byte(b':') {
                    cur.depth -= 1;
                    return Err(FscnParseError::InvalidValue(
                        "expected ':' after map key".into(),
                    ));
                }
                let val = parse_ir_value_cursor(cur)?;
                map.insert(key, val);
                cur.skip_whitespace();
                if cur.consume_byte(b',') {
                    cur.skip_whitespace();
                } else if cur.peek_byte() != Some(b'}') {
                    cur.depth -= 1;
                    return Err(FscnParseError::InvalidValue(
                        "expected ',' or '}' in map".into(),
                    ));
                }
            }
            cur.depth -= 1;
            if !cur.consume_byte(b'}') {
                return Err(FscnParseError::InvalidValue("unclosed map '{'".into()));
            }
            Ok(IrValue::Map(map))
        }
        _ => Err(FscnParseError::InvalidValue(format!(
            "unexpected token when parsing number: '{}'",
            cur.rest()
        ))),
    }
}

#[inline]
fn parse_quoted_string_cow<'a>(cur: &mut Cursor<'a>) -> Result<Cow<'a, str>, FscnParseError> {
    cur.skip_whitespace();
    if !cur.consume_byte(b'"') {
        return Err(FscnParseError::InvalidValue("expected leading '\"'".into()));
    }
    let bytes = cur.src.as_bytes();
    let mut chunk_start = cur.pos;
    let mut out: Option<String> = None;

    while cur.pos < bytes.len() {
        let b = bytes[cur.pos];
        if b == b'"' {
            let tail = &cur.src[chunk_start..cur.pos];
            cur.pos += 1;
            return Ok(match out {
                None => Cow::Borrowed(tail),
                Some(mut buf) => {
                    buf.push_str(tail);
                    Cow::Owned(buf)
                }
            });
        }
        if b == b'\\' {
            let buf = out.get_or_insert_with(|| String::with_capacity((cur.pos - chunk_start) + 24));
            buf.push_str(&cur.src[chunk_start..cur.pos]);
            cur.pos += 1;
            if cur.pos >= bytes.len() {
                return Err(FscnParseError::UnexpectedEof(
                    "unclosed escape in string".into(),
                ));
            }
            match bytes[cur.pos] {
                b'"' => {
                    buf.push('"');
                    cur.pos += 1;
                }
                b'\\' => {
                    buf.push('\\');
                    cur.pos += 1;
                }
                b'n' => {
                    buf.push('\n');
                    cur.pos += 1;
                }
                b'r' => {
                    buf.push('\r');
                    cur.pos += 1;
                }
                b't' => {
                    buf.push('\t');
                    cur.pos += 1;
                }
                esc if esc < 0x80 => {
                    buf.push(esc as char);
                    cur.pos += 1;
                }
                _ => {
                    let ch = cur.rest().chars().next().unwrap();
                    buf.push(ch);
                    cur.pos += ch.len_utf8();
                }
            }
            chunk_start = cur.pos;
        } else {
            cur.pos += 1;
        }
    }

    Err(FscnParseError::UnexpectedEof(
        "unclosed string literal".into(),
    ))
}

#[inline]
fn parse_parenthesized_floats<const N: usize>(
    cur: &mut Cursor<'_>,
) -> Result<[f32; N], FscnParseError> {
    cur.skip_whitespace();
    if !cur.consume_byte(b'(') {
        return Err(FscnParseError::InvalidValue("expected '('".into()));
    }
    let mut nums = [0.0f32; N];
    for (i, slot) in nums.iter_mut().enumerate() {
        cur.skip_whitespace();
        *slot = parse_float_raw_trimmed(cur)? as f32;
        cur.skip_whitespace();
        if i + 1 < N && !cur.consume_byte(b',') {
            return Err(FscnParseError::InvalidValue(
                "expected ',' separating floats".into(),
            ));
        }
    }
    cur.skip_whitespace();
    if !cur.consume_byte(b')') {
        return Err(FscnParseError::InvalidValue(
            "expected ')' closing vector".into(),
        ));
    }
    Ok(nums)
}

#[inline]
fn parse_float_raw_trimmed(cur: &mut Cursor<'_>) -> Result<f64, FscnParseError> {
    let bytes = cur.src.as_bytes();
    let Some(&first) = bytes.get(cur.pos) else {
        return Err(FscnParseError::InvalidValue("expected number".into()));
    };
    match first {
        b'n' if cur.consume_tag("nan") => return Ok(f64::NAN),
        b'i' if cur.consume_tag("inf") => return Ok(f64::INFINITY),
        b'-' if cur.consume_tag("-inf") => return Ok(f64::NEG_INFINITY),
        _ => {}
    }

    let start = cur.pos;
    let mut neg = false;
    if first == b'-' {
        neg = true;
        cur.pos += 1;
    } else if first == b'+' {
        cur.pos += 1;
    }

    let mut mantissa: u64 = 0;
    let mut fast_ok = true;
    let mut saw_digit = false;
    let mut saw_dot = false;
    let mut frac_digits: usize = 0;

    while cur.pos < bytes.len() {
        let b = bytes[cur.pos];
        if b.is_ascii_digit() {
            saw_digit = true;
            if fast_ok {
                let d = u64::from(b - b'0');
                if let Some(next) = mantissa.checked_mul(10).and_then(|v| v.checked_add(d)) {
                    if next <= MAX_EXACT_F64_INT {
                        mantissa = next;
                    } else {
                        fast_ok = false;
                    }
                } else {
                    fast_ok = false;
                }
                if saw_dot {
                    frac_digits += 1;
                }
            }
            cur.pos += 1;
        } else if b == b'.' {
            if saw_dot {
                fast_ok = false;
            }
            saw_dot = true;
            cur.pos += 1;
        } else if b == b'e'
            || b == b'E'
            || ((b == b'+' || b == b'-')
                && cur.pos > start
                && matches!(bytes[cur.pos - 1], b'e' | b'E'))
        {
            fast_ok = false;
            cur.pos += 1;
        } else {
            break;
        }
    }

    if cur.pos == start {
        return Err(FscnParseError::InvalidValue("expected number".into()));
    }
    if fast_ok && saw_digit && frac_digits <= 22 {
        let mut val = if frac_digits == 0 {
            mantissa as f64
        } else {
            (mantissa as f64) / POW10_F64[frac_digits]
        };
        if neg {
            val = -val;
        }
        return Ok(val);
    }

    let tok = &cur.src[start..cur.pos];
    tok.parse::<f64>()
        .map_err(|e| FscnParseError::InvalidValue(format!("invalid float '{tok}': {e}")))
}

#[inline]
fn parse_number_cursor(cur: &mut Cursor<'_>) -> Result<IrValue, FscnParseError> {
    let bytes = cur.src.as_bytes();
    let start = cur.pos;
    let mut neg = false;

    if cur.pos < bytes.len() {
        if bytes[cur.pos] == b'-' {
            neg = true;
            cur.pos += 1;
        } else if bytes[cur.pos] == b'+' {
            cur.pos += 1;
        }
    }

    let mut acc: u64 = 0;
    let mut int_ok = true;
    let mut f64_fast_ok = true;
    let mut saw_digit = false;
    let mut is_float = false;
    let mut saw_dot = false;
    let mut frac_digits: usize = 0;

    while cur.pos < bytes.len() {
        let b = bytes[cur.pos];
        if b.is_ascii_digit() {
            saw_digit = true;
            let d = u64::from(b - b'0');
            if int_ok || f64_fast_ok {
                match acc.checked_mul(10).and_then(|v| v.checked_add(d)) {
                    Some(next) => {
                        acc = next;
                        if next > MAX_EXACT_F64_INT {
                            f64_fast_ok = false;
                        }
                    }
                    None => {
                        int_ok = false;
                        f64_fast_ok = false;
                    }
                }
            }
            if saw_dot {
                frac_digits += 1;
            }
            cur.pos += 1;
        } else if b == b'.' {
            if saw_dot {
                f64_fast_ok = false;
            }
            saw_dot = true;
            is_float = true;
            int_ok = false;
            cur.pos += 1;
        } else if b == b'e' || b == b'E' {
            is_float = true;
            int_ok = false;
            f64_fast_ok = false;
            cur.pos += 1;
        } else if (b == b'+' || b == b'-')
            && cur.pos > start
            && matches!(bytes[cur.pos - 1], b'e' | b'E')
        {
            int_ok = false;
            f64_fast_ok = false;
            cur.pos += 1;
        } else {
            break;
        }
    }

    let tok = &cur.src[start..cur.pos];
    if tok.is_empty() || tok == "-" || tok == "+" {
        return Err(FscnParseError::InvalidValue(format!(
            "unexpected token when parsing number: '{}'",
            cur.rest()
        )));
    }

    if is_float {
        if f64_fast_ok && saw_digit && frac_digits <= 22 {
            let mut val = if frac_digits == 0 {
                acc as f64
            } else {
                (acc as f64) / POW10_F64[frac_digits]
            };
            if neg {
                val = -val;
            }
            return Ok(IrValue::F64(val));
        }
        let val = tok.parse::<f64>().map_err(|e| {
            FscnParseError::InvalidValue(format!("failed to parse float '{tok}': {e}"))
        })?;
        Ok(IrValue::F64(val))
    } else {
        if int_ok && saw_digit {
            if !neg && acc <= i64::MAX as u64 {
                return Ok(IrValue::I64(acc as i64));
            }
            if neg {
                if acc <= i64::MAX as u64 {
                    return Ok(IrValue::I64(-(acc as i64)));
                }
                if acc == (i64::MAX as u64) + 1 {
                    return Ok(IrValue::I64(i64::MIN));
                }
            }
        }
        // If exceeds i64, fall back to f64
        let val = tok.parse::<f64>().map_err(|e| {
            FscnParseError::InvalidValue(format!("failed to parse integer '{tok}': {e}"))
        })?;
        Ok(IrValue::F64(val))
    }
}

/// Streams key-value attributes inside section headers like `[node id="0:1" name="Root"]`
/// without allocating an intermediate `BTreeMap`.
fn visit_attributes<'a>(
    attr_str: &'a str,
    mut on_attr: impl FnMut(&'a str, Cow<'a, str>) -> Result<(), FscnParseError>,
) -> Result<(), FscnParseError> {
    let mut cur = Cursor::new(attr_str);
    cur.skip_whitespace();

    while !cur.is_eof() {
        let key = cur.scan_ident();
        if key.is_empty() {
            return Err(FscnParseError::InvalidAttribute(format!(
                "expected attribute key in: '{attr_str}'"
            )));
        }
        cur.skip_whitespace();
        if !cur.consume_byte(b'=') {
            return Err(FscnParseError::InvalidAttribute(format!(
                "expected '=' after attribute key '{key}'"
            )));
        }
        cur.skip_whitespace();
        let val = if cur.peek_byte() == Some(b'"') {
            parse_quoted_string_cow(&mut cur)?
        } else if cur.peek_byte() == Some(b'[') {
            // Slice raw array token e.g. ["group1", "group2"] while respecting quoted strings
            let arr_start = cur.pos;
            let mut depth = 0usize;
            let mut in_quotes = false;
            let bytes = cur.src.as_bytes();
            while cur.pos < bytes.len() {
                let b = bytes[cur.pos];
                if in_quotes {
                    if b == b'\\' {
                        cur.pos = (cur.pos + 2).min(bytes.len());
                        continue;
                    } else if b == b'"' {
                        in_quotes = false;
                    }
                    cur.pos += 1;
                } else {
                    match b {
                        b'"' => {
                            in_quotes = true;
                            cur.pos += 1;
                        }
                        b'[' => {
                            depth += 1;
                            cur.pos += 1;
                        }
                        b']' => {
                            depth -= 1;
                            cur.pos += 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => cur.pos += 1,
                    }
                }
            }
            Cow::Borrowed(&cur.src[arr_start..cur.pos])
        } else {
            let val_start = cur.pos;
            let bytes = cur.src.as_bytes();
            while cur.pos < bytes.len() {
                let b = bytes[cur.pos];
                if b == b']' || b.is_ascii_whitespace() {
                    break;
                } else if b < 0x80 {
                    cur.pos += 1;
                } else if let Some(ch) = cur.rest().chars().next() {
                    if ch.is_whitespace() {
                        break;
                    }
                    cur.pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            Cow::Borrowed(&cur.src[val_start..cur.pos])
        };

        on_attr(key, val)?;
        cur.skip_whitespace();
    }

    Ok(())
}

/// Parses a groups array string like `["group1", "group2"]` directly without intermediate `IrValue`.
fn parse_groups(s: &str) -> Result<Vec<String>, FscnParseError> {
    let mut cur = Cursor::new(s);
    cur.skip_whitespace();
    if cur.peek_byte() != Some(b'[') {
        let other = parse_ir_value(s)?;
        return Err(FscnParseError::InvalidAttribute(format!(
            "expected array for groups, found {other:?}"
        )));
    }
    cur.pos += 1;
    cur.depth = 1;
    let mut groups = Vec::new();
    cur.skip_whitespace();
    while !cur.is_eof() && cur.peek_byte() != Some(b']') {
        if cur.peek_byte() == Some(b'"') {
            groups.push(parse_quoted_string_cow(&mut cur)?.into_owned());
        } else {
            let other = parse_ir_value_cursor(&mut cur)?;
            return Err(FscnParseError::InvalidAttribute(format!(
                "expected string in groups array, found {other:?}"
            )));
        }
        cur.skip_whitespace();
        if cur.consume_byte(b',') {
            cur.skip_whitespace();
        } else if cur.peek_byte() != Some(b']') {
            return Err(FscnParseError::InvalidValue(
                "expected ',' or ']' in array".into(),
            ));
        }
    }
    if !cur.consume_byte(b']') {
        return Err(FscnParseError::InvalidValue("unclosed array '['".into()));
    }
    cur.skip_whitespace();
    if !cur.is_eof() {
        return Err(FscnParseError::InvalidValue(format!(
            "trailing unexpected characters: '{}'",
            cur.rest()
        )));
    }
    Ok(groups)
}

/// Parses a complete `.fscn` scene document.
pub fn parse_fscn(input: &str) -> Result<IrScene, FscnParseError> {
    let mut scene = IrScene::default();
    let mut current_node: Option<IrNode> = None;
    let mut header_seen = false;

    for (line_idx, raw_line) in input.lines().enumerate() {
        let line_num = line_idx + 1;
        let line = trim_fast(raw_line);
        let bytes = line.as_bytes();

        // Skip blank lines and comments
        if bytes.is_empty() || bytes[0] == b'#' || bytes[0] == b';' {
            continue;
        }

        if bytes[0] == b'[' && bytes[bytes.len() - 1] == b']' {
            // If we had an active node, save it before opening a new section
            if let Some(node) = current_node.take() {
                let id = node.id;
                if scene.nodes.insert(id, node).is_some() {
                    return Err(FscnParseError::DuplicateNode(id));
                }
            }

            let inside = trim_fast(&line[1..line.len() - 1]);
            let (tag, rest) = split_tag_rest(inside);

            match tag {
                "node" => {
                    let mut id_str: Option<Cow<'_, str>> = None;
                    let mut name: Option<Cow<'_, str>> = None;
                    let mut class_name: Option<Cow<'_, str>> = None;
                    let mut parent_str: Option<Cow<'_, str>> = None;
                    let mut instance_scene: Option<Cow<'_, str>> = None;
                    let mut groups_str: Option<Cow<'_, str>> = None;

                    visit_attributes(rest, |k, v| {
                        match k {
                            "id" => id_str = Some(v),
                            "name" => name = Some(v),
                            "type" => class_name = Some(v),
                            "parent" => parent_str = Some(v),
                            "instance" => instance_scene = Some(v),
                            "groups" => groups_str = Some(v),
                            _ => {}
                        }
                        Ok(())
                    })
                    .map_err(|e| FscnParseError::SyntaxError {
                        line: line_num,
                        message: format!("invalid node section: {e}"),
                    })?;

                    let id_str = id_str.ok_or_else(|| FscnParseError::SyntaxError {
                        line: line_num,
                        message: "missing 'id' attribute in node".into(),
                    })?;
                    let id = parse_node_id(&id_str)?;
                    let parent = match parent_str {
                        Some(p_str) => Some(parse_node_id(&p_str)?),
                        None => None,
                    };
                    let groups = match groups_str {
                        Some(g_str) => parse_groups(&g_str).map_err(|e| {
                            FscnParseError::SyntaxError {
                                line: line_num,
                                message: format!("invalid groups attribute: {e}"),
                            }
                        })?,
                        None => Vec::new(),
                    };

                    current_node = Some(IrNode {
                        id,
                        name: name.map(Cow::into_owned).unwrap_or_default(),
                        class_name: class_name
                            .map(Cow::into_owned)
                            .unwrap_or_else(|| "Node".to_string()),
                        parent,
                        instance_scene: instance_scene.map(Cow::into_owned),
                        properties: BTreeMap::new(),
                        groups,
                    });
                }
                "foreplay_scene" => {
                    header_seen = true;
                    visit_attributes(rest, |k, v| {
                        if k == "name" {
                            scene.name = v.into_owned();
                        }
                        Ok(())
                    })
                    .map_err(|e| FscnParseError::SyntaxError {
                        line: line_num,
                        message: format!("invalid foreplay_scene header: {e}"),
                    })?;
                }
                "feel_spec" => {
                    let mut key: Option<Cow<'_, str>> = None;
                    let mut val_str: Option<Cow<'_, str>> = None;

                    visit_attributes(rest, |k, v| {
                        match k {
                            "key" => key = Some(v),
                            "value" => val_str = Some(v),
                            _ => {}
                        }
                        Ok(())
                    })
                    .map_err(|e| FscnParseError::SyntaxError {
                        line: line_num,
                        message: format!("invalid feel_spec section: {e}"),
                    })?;

                    let key = key.ok_or_else(|| FscnParseError::SyntaxError {
                        line: line_num,
                        message: "missing 'key' in feel_spec".into(),
                    })?;
                    let val_str = val_str.ok_or_else(|| FscnParseError::SyntaxError {
                        line: line_num,
                        message: "missing 'value' in feel_spec".into(),
                    })?;
                    let val = val_str
                        .parse::<f64>()
                        .map_err(|e| FscnParseError::SyntaxError {
                            line: line_num,
                            message: format!("invalid float in feel_spec value '{val_str}': {e}"),
                        })?;
                    scene.feel_overrides.insert(key.into_owned(), val);
                }
                "connection" => {
                    let mut signal_name: Option<Cow<'_, str>> = None;
                    let mut from_str: Option<Cow<'_, str>> = None;
                    let mut to_str: Option<Cow<'_, str>> = None;
                    let mut method_name: Option<Cow<'_, str>> = None;

                    visit_attributes(rest, |k, v| {
                        match k {
                            "signal" => signal_name = Some(v),
                            "from" => from_str = Some(v),
                            "to" => to_str = Some(v),
                            "method" => method_name = Some(v),
                            _ => {}
                        }
                        Ok(())
                    })
                    .map_err(|e| FscnParseError::SyntaxError {
                        line: line_num,
                        message: format!("invalid connection section: {e}"),
                    })?;

                    let signal_name =
                        signal_name.ok_or_else(|| FscnParseError::SyntaxError {
                            line: line_num,
                            message: "missing 'signal' in connection".into(),
                        })?;
                    let from_str = from_str.ok_or_else(|| FscnParseError::SyntaxError {
                        line: line_num,
                        message: "missing 'from' in connection".into(),
                    })?;
                    let to_str = to_str.ok_or_else(|| FscnParseError::SyntaxError {
                        line: line_num,
                        message: "missing 'to' in connection".into(),
                    })?;
                    let method_name =
                        method_name.ok_or_else(|| FscnParseError::SyntaxError {
                            line: line_num,
                            message: "missing 'method' in connection".into(),
                        })?;

                    scene.connections.push(SignalConnection {
                        from_node: parse_node_id(&from_str)?,
                        signal_name: signal_name.into_owned(),
                        to_node: parse_node_id(&to_str)?,
                        method_name: method_name.into_owned(),
                    });
                }
                other => {
                    return Err(FscnParseError::SyntaxError {
                        line: line_num,
                        message: format!("unknown section header: [{other}]"),
                    });
                }
            }
        } else if let Some(ref mut node) = current_node {
            // Property line: key = value
            if let Some((k_part, v_part)) = line.split_once('=') {
                let key = trim_fast(k_part);
                let val = parse_ir_value(v_part).map_err(|e| FscnParseError::SyntaxError {
                    line: line_num,
                    message: format!("error parsing property '{key}': {e}"),
                })?;
                node.properties.insert(key.to_owned(), val);
            } else {
                return Err(FscnParseError::SyntaxError {
                    line: line_num,
                    message: format!("expected 'key = value' line in node, found '{line}'"),
                });
            }
        } else {
            return Err(FscnParseError::SyntaxError {
                line: line_num,
                message: format!("property line outside of [node] section: '{line}'"),
            });
        }
    }

    // Flush last node if any
    if let Some(node) = current_node {
        let id = node.id;
        if scene.nodes.insert(id, node).is_some() {
            return Err(FscnParseError::DuplicateNode(id));
        }
    }

    if !header_seen && trim_fast(input).is_empty() {
        return Ok(scene);
    }

    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn hostile_deep_array_nesting_2048_returns_err_without_stack_overflow() {
        let depth = 2048;
        let mut payload = String::with_capacity(depth * 2 + 1);
        for _ in 0..depth {
            payload.push('[');
        }
        payload.push('1');
        for _ in 0..depth {
            payload.push(']');
        }

        let err = parse_ir_value(&payload).expect_err("2048-deep array must return Err");
        assert!(
            err.to_string().contains("maximum nesting depth"),
            "unexpected error: {err}"
        );

        let doc = format!("[foreplay_scene name=\"Hostile\" format=1]\n[node id=\"0:1\" name=\"N\" type=\"Node\"]\ndeep = {payload}\n");
        let doc_err = parse_fscn(&doc).expect_err("2048-deep array in .fscn must return Err");
        assert!(
            doc_err.to_string().contains("maximum nesting depth"),
            "unexpected error: {doc_err}"
        );
    }

    #[test]
    fn hostile_deep_map_nesting_2048_returns_err_without_stack_overflow() {
        let depth = 2048;
        let mut payload = String::with_capacity(depth * 7 + 1);
        for _ in 0..depth {
            payload.push_str("{\"a\":");
        }
        payload.push('1');
        for _ in 0..depth {
            payload.push('}');
        }

        let err = parse_ir_value(&payload).expect_err("2048-deep map must return Err");
        assert!(
            err.to_string().contains("maximum nesting depth"),
            "unexpected error: {err}"
        );

        let doc = format!("[foreplay_scene name=\"Hostile\" format=1]\n[node id=\"0:1\" name=\"N\" type=\"Node\"]\ndeep = {payload}\n");
        let doc_err = parse_fscn(&doc).expect_err("2048-deep map in .fscn must return Err");
        assert!(
            doc_err.to_string().contains("maximum nesting depth"),
            "unexpected error: {doc_err}"
        );
    }

    #[test]
    fn nesting_depth_boundary_128_ok_and_129_err() {
        let make_arr = |d: usize| format!("{}1{}", "[".repeat(d), "]".repeat(d));
        let make_map = |d: usize| format!("{}1{}", "{\"k\":".repeat(d), "}".repeat(d));

        assert!(parse_ir_value(&make_arr(MAX_DEPTH as usize)).is_ok());
        assert!(parse_ir_value(&make_arr(MAX_DEPTH as usize + 1)).is_err());
        assert!(parse_ir_value(&make_map(MAX_DEPTH as usize)).is_ok());
        assert!(parse_ir_value(&make_map(MAX_DEPTH as usize + 1)).is_err());
    }

    #[test]
    fn multibyte_utf8_and_escape_sequences_roundtrip_identically() {
        let cases = [
            "héllo 🚀 日本語",
            "\"quoted\" \\backslash\\ \nnewline\r\ttab 🚀",
            "plain_ascii_fast_path_12345",
            "日本語/パス/🚀_actor",
            "",
        ];
        for text in cases {
            let escaped = escape_str(text);
            let unescaped = unescape_str(&escaped).expect("unescape must succeed");
            assert_eq!(unescaped, text);

            let serialized = serialize_ir_value(&IrValue::String(text.to_owned()));
            let parsed = parse_ir_value(&serialized).expect("parse_ir_value must succeed");
            assert_eq!(parsed, IrValue::String(text.to_owned()));
        }

        // Non-standard escaped UTF-8 character (`\é` -> `é`) must preserve parity.
        assert_eq!(unescape_str("\\é").unwrap(), "é");
        assert_eq!(
            parse_ir_value("\"héllo \\é 🚀 日本語\"").unwrap(),
            IrValue::String("héllo é 🚀 日本語".into())
        );

        let mut scene = IrScene::new("UTF8_🚀_日本語");
        let id = NodeId::new(1, 1).unwrap();
        let mut props = BTreeMap::new();
        props.insert("greeting".into(), IrValue::String("héllo 🚀 日本語".into()));
        props.insert(
            "escaped".into(),
            IrValue::String("line1\n\"héllo 🚀\"\r\t\\日本語\\".into()),
        );
        props.insert(
            "path".into(),
            IrValue::NodePath("世界/héllo/🚀".into()),
        );
        props.insert(
            "res".into(),
            IrValue::ResourcePath("res://日本語/🚀.glb".into()),
        );
        scene.nodes.insert(
            id,
            IrNode {
                id,
                name: "ノード_🚀".into(),
                class_name: "Node3D".into(),
                parent: None,
                instance_scene: None,
                properties: props,
                groups: vec!["héllo".into(), "🚀".into(), "日本語".into()],
            },
        );

        let doc = scene.to_fscn_string();
        let reparsed = parse_fscn(&doc).expect("UTF-8 scene must parse cleanly");
        assert_eq!(reparsed, scene);
    }

    #[test]
    fn exact_parity_across_all_ir_value_variants_and_special_floats() {
        assert_eq!(parse_ir_value("nil").unwrap(), IrValue::Nil);
        assert_eq!(parse_ir_value("null").unwrap(), IrValue::Nil);
        assert_eq!(parse_ir_value("true").unwrap(), IrValue::Bool(true));
        assert_eq!(parse_ir_value("false").unwrap(), IrValue::Bool(false));

        assert_eq!(parse_ir_value("0").unwrap(), IrValue::I64(0));
        assert_eq!(parse_ir_value("-0").unwrap(), IrValue::I64(0));
        assert_eq!(parse_ir_value("+42").unwrap(), IrValue::I64(42));
        assert_eq!(parse_ir_value("-1337").unwrap(), IrValue::I64(-1337));
        assert_eq!(
            parse_ir_value("9223372036854775807").unwrap(),
            IrValue::I64(i64::MAX)
        );
        assert_eq!(
            parse_ir_value("-9223372036854775808").unwrap(),
            IrValue::I64(i64::MIN)
        );
        assert_eq!(
            parse_ir_value("9223372036854775808").unwrap(),
            IrValue::F64("9223372036854775808".parse::<f64>().unwrap())
        );

        // Special floats: NaN, Inf, -Inf, -0.0, leading dot, scientific notation
        match parse_ir_value("nan").unwrap() {
            IrValue::F64(v) => assert!(v.is_nan()),
            other => panic!("expected NaN, got {other:?}"),
        }
        assert_eq!(
            parse_ir_value("inf").unwrap(),
            IrValue::F64(f64::INFINITY)
        );
        assert_eq!(
            parse_ir_value("-inf").unwrap(),
            IrValue::F64(f64::NEG_INFINITY)
        );
        match parse_ir_value("-0.0").unwrap() {
            IrValue::F64(v) => assert_eq!(v.to_bits(), (-0.0_f64).to_bits()),
            other => panic!("expected -0.0, got {other:?}"),
        }
        assert_eq!(parse_ir_value(".5").unwrap(), IrValue::F64(0.5));
        assert_eq!(parse_ir_value("1e-9").unwrap(), IrValue::F64(1e-9));
        assert_eq!(parse_ir_value("-2.5E+12").unwrap(), IrValue::F64(-2.5e12));

        // Vectors, Quat, Color (including special float components)
        match parse_ir_value("Vec2(nan, -inf)").unwrap() {
            IrValue::Vec2([x, y]) => {
                assert!(x.is_nan());
                assert!(y.is_infinite() && y.is_sign_negative());
            }
            other => panic!("expected Vec2, got {other:?}"),
        }
        assert_eq!(
            parse_ir_value("Vec3(1.5, -2.25, inf)").unwrap(),
            IrValue::Vec3([1.5, -2.25, f32::INFINITY])
        );
        assert_eq!(
            parse_ir_value("Quat(0.0, 0.70710677, 0.0, 0.70710677)").unwrap(),
            IrValue::Quat([0.0, 0.70710677, 0.0, 0.70710677])
        );
        assert_eq!(
            parse_ir_value("Color(1.0, 0.5, 0.25, 0.8)").unwrap(),
            IrValue::Color([1.0, 0.5, 0.25, 0.8])
        );
        assert_eq!(
            parse_ir_value("NodePath(\"Root/Child\")").unwrap(),
            IrValue::NodePath("Root/Child".into())
        );
        assert_eq!(
            parse_ir_value("ResourcePath(\"res://a.glb\")").unwrap(),
            IrValue::ResourcePath("res://a.glb".into())
        );

        // Arrays, Maps (quoted + bare + Unicode keys, Unicode whitespace)
        assert_eq!(
            parse_ir_value("[1, 2.5, \"x\", nil, true, false]").unwrap(),
            IrValue::Array(vec![
                IrValue::I64(1),
                IrValue::F64(2.5),
                IrValue::String("x".into()),
                IrValue::Nil,
                IrValue::Bool(true),
                IrValue::Bool(false),
            ])
        );
        let parsed_map =
            parse_ir_value("\u{00A0}{ bare_key: 1, \"quoted\": [2], 日本語: true }\u{00A0}")
                .unwrap();
        let mut expected_map = BTreeMap::new();
        expected_map.insert("bare_key".into(), IrValue::I64(1));
        expected_map.insert("quoted".into(), IrValue::Array(vec![IrValue::I64(2)]));
        expected_map.insert("日本語".into(), IrValue::Bool(true));
        assert_eq!(parsed_map, IrValue::Map(expected_map));

        // NodeId parsing edge cases
        assert_eq!(parse_node_id("0:1").unwrap(), NodeId::new(0, 1).unwrap());
        assert_eq!(
            parse_node_id(" \"42 : 7\" ").unwrap(),
            NodeId::new(42, 7).unwrap()
        );
        assert!(parse_node_id("1:0").is_err());
        assert!(parse_node_id("1:2:3").is_err());
        assert!(parse_node_id("bad").is_err());
    }

    #[test]
    fn fast_decimal_float_parser_is_bit_exact_vs_std_parse() {
        let samples = [
            "0.0",
            "-0.0",
            "0.1",
            "0.2",
            "0.3",
            "0.123456789012345",
            "0.12345678901234567",
            "9007199254740991.0",
            "9007199254740992.0",
            "9007199254740993.0",
            "123456789.987654",
            "-3.141592653589793",
            "0.0000000000000000000001",
            "0.00000000000000000000001",
            "12345678901234567890.12345",
            "42.",
            ".25",
            "1.7976931348623157e308",
            "2.2250738585072014e-308",
            "5e-324",
        ];
        for s in samples {
            let expected: f64 = s.parse().unwrap();
            let IrValue::F64(actual) = parse_ir_value(s).unwrap() else {
                panic!("expected F64 for '{s}'");
            };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "bit mismatch for '{s}': actual={actual} expected={expected}"
            );
        }
        // Sweep 500 synthetic decimals across multiple precisions.
        for i in 1u64..=500 {
            let s = format!("{}.{:06}", i * 17, (i * 7919) % 1_000_000);
            let expected: f64 = s.parse().unwrap();
            let IrValue::F64(actual) = parse_ir_value(&s).unwrap() else {
                panic!("expected F64 for '{s}'");
            };
            assert_eq!(actual.to_bits(), expected.to_bits(), "mismatch for '{s}'");
        }
    }

    #[test]
    fn error_handling_on_malformed_inputs_never_panics() {
        for bad in [
            "",
            "   ",
            "true trailing",
            "\"unclosed",
            "\"bad escape\\",
            "[1, 2",
            "[1 2]",
            "{a: 1",
            "{: 1}",
            "{a 1}",
            "Vec2(1.0)",
            "Vec3(1.0, 2.0, )",
            "NodePath(123)",
            "ResourcePath(\"x\"",
            "1.2.3",
            "-",
            "+",
            "Vec4(1,2,3,4)",
            "unknown_ident",
        ] {
            assert!(
                parse_ir_value(bad).is_err(),
                "expected Err for malformed input: {bad:?}"
            );
        }
    }

    fn build_bench_scene(node_count: usize) -> String {
        let mut scene = IrScene::new(format!("BenchScene_{node_count}"));
        scene.feel_overrides.insert("gravity".into(), 9.81);
        scene.feel_overrides.insert("air_drag".into(), 0.045);
        scene.feel_overrides.insert("camera_fov".into(), 72.5);
        scene.feel_overrides.insert("step_height".into(), 0.35);

        let root_id = NodeId::new(0, 1).unwrap();
        for i in 0..node_count {
            let id = NodeId::new(i as u32, 1).unwrap();
            let mut props = BTreeMap::new();
            props.insert("active".into(), IrValue::Bool(i % 2 == 0));
            props.insert("tag".into(), IrValue::Nil);
            props.insert("layer".into(), IrValue::I64((i as i64) * 3 - 500));
            props.insert("mass".into(), IrValue::F64(1.25 + (i as f64) * 0.125));
            props.insert("label".into(), IrValue::String(format!("Actor_{i}_mesh")));
            props.insert(
                "desc".into(),
                IrValue::String(format!("line1\n\"quoted_{i}\"\ttab")),
            );
            props.insert("uv".into(), IrValue::Vec2([0.25, (i % 16) as f32 * 0.0625]));
            props.insert(
                "position".into(),
                IrValue::Vec3([i as f32 * 1.5, -3.25, (i % 64) as f32 * 2.5]),
            );
            props.insert(
                "rotation".into(),
                IrValue::Quat([0.0, 0.70710677, 0.0, 0.70710677]),
            );
            props.insert(
                "albedo".into(),
                IrValue::Color([0.85, 0.42, 0.15, 1.0]),
            );
            props.insert(
                "target".into(),
                IrValue::NodePath(format!("World/Zone_{}/Actor_{i}", i % 8)),
            );
            props.insert(
                "mesh".into(),
                IrValue::ResourcePath(format!("res://meshes/prop_{}.glb", i % 32)),
            );
            props.insert(
                "weights".into(),
                IrValue::Array(vec![
                    IrValue::I64(i as i64),
                    IrValue::F64(2.5),
                    IrValue::String("fast".into()),
                    IrValue::Vec3([1.0, 2.0, 3.0]),
                    IrValue::Bool(true),
                    IrValue::Nil,
                ]),
            );
            let mut meta = BTreeMap::new();
            meta.insert("lod".into(), IrValue::I64((i % 4) as i64));
            meta.insert("scale".into(), IrValue::F64(1.5));
            meta.insert("name".into(), IrValue::String("mesh_lod".into()));
            meta.insert(
                "flags".into(),
                IrValue::Array(vec![IrValue::Bool(true), IrValue::Bool(false)]),
            );
            props.insert("meta".into(), IrValue::Map(meta));

            scene.nodes.insert(
                id,
                IrNode {
                    id,
                    name: format!("Node_{i}"),
                    class_name: if i % 3 == 0 {
                        "MeshInstance3D".into()
                    } else {
                        "Node3D".into()
                    },
                    parent: if i == 0 { None } else { Some(root_id) },
                    instance_scene: if i % 10 == 0 {
                        Some("res://prefabs/prop.fscn".into())
                    } else {
                        None
                    },
                    properties: props,
                    groups: vec!["world".into(), "dynamic".into()],
                },
            );
            if i > 0 && i % 10 == 0 {
                scene.connections.push(SignalConnection {
                    from_node: id,
                    signal_name: "triggered".into(),
                    to_node: root_id,
                    method_name: "_on_triggered".into(),
                });
            }
        }
        scene.to_fscn_string()
    }

    #[test]
    #[ignore]
    fn bench_fscn_parse_release() {
        for &(nodes, iters) in &[(100usize, 20usize), (1000, 5), (5000, 2)] {
            let doc = build_bench_scene(nodes);
            let warmup = parse_fscn(black_box(&doc)).expect("warmup parse must succeed");
            assert_eq!(warmup.nodes.len(), nodes);

            let mut e2e_samples = Vec::with_capacity(5);
            let mut parse_only_samples = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    let s = parse_fscn(black_box(&doc)).expect("parse must succeed");
                    black_box(s);
                }
                e2e_samples.push(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64));

                let mut keep = Vec::with_capacity(iters);
                let t1 = Instant::now();
                for _ in 0..iters {
                    keep.push(parse_fscn(black_box(&doc)).expect("parse must succeed"));
                }
                parse_only_samples.push(t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64));
                black_box(keep);
            }
            e2e_samples.sort_by(f64::total_cmp);
            parse_only_samples.sort_by(f64::total_cmp);
            let med_e2e = e2e_samples[2];
            let med_parse = parse_only_samples[2];
            let mib = doc.len() as f64 / (1024.0 * 1024.0);
            println!(
                "scene={nodes:4} nodes ({:7} B): e2e={med_e2e:7.3} ms ({:6.1} MiB/s) | parse_only={med_parse:7.3} ms ({:6.1} MiB/s)",
                doc.len(),
                mib / (med_e2e / 1000.0),
                mib / (med_parse / 1000.0),
            );
        }

        // Pure zero-alloc scalar parse_ir_value throughput check
        let scalars = [
            "nil",
            "true",
            "false",
            "-1337",
            "123.456",
            "Vec2(1.5, -2.5)",
            "Vec3(12.5, -3.25, 108.75)",
            "Quat(0.0, 0.70710677, 0.0, 0.70710677)",
            "Color(0.85, 0.42, 0.15, 1.0)",
        ];
        let reps = 200_000usize;
        let t0 = Instant::now();
        for r in 0..reps {
            let v = parse_ir_value(black_box(scalars[r % scalars.len()])).unwrap();
            black_box(v);
        }
        let ns_per_scalar = t0.elapsed().as_nanos() as f64 / (reps as f64);
        println!("scalar parse_ir_value ({reps} calls, zero-alloc variants): {ns_per_scalar:.1} ns/val");
    }
}
