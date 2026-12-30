//! A small, strict JSON parser.
//!
//! `serde` is not a dependency and will not become one: the reader needs a
//! typed error for every malformed shape, a depth limit and no allocation
//! before the input size is bounded. The parser builds a DOM, which is fine
//! because the whole model file is already in memory.

use crate::error::FormatError;
use crate::limits::LoadOptions;

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    Number { value: f64, integral: bool },
    String(String),
    Array(Vec<Self>),
    Object(Vec<(String, Self)>),
}

impl Value {
    pub(crate) fn as_object(&self) -> Result<&[(String, Self)], FormatError> {
        match self {
            Self::Object(entries) => Ok(entries),
            Self::Null | Self::Bool(_) | Self::Number { .. } | Self::String(_) | Self::Array(_) => {
                Err(FormatError::UnexpectedType)
            }
        }
    }

    pub(crate) fn as_array(&self) -> Result<&[Self], FormatError> {
        match self {
            Self::Array(values) => Ok(values),
            Self::Null
            | Self::Bool(_)
            | Self::Number { .. }
            | Self::String(_)
            | Self::Object(_) => Err(FormatError::UnexpectedType),
        }
    }

    pub(crate) fn as_str(&self) -> Result<&str, FormatError> {
        match self {
            Self::String(value) => Ok(value),
            Self::Null | Self::Bool(_) | Self::Number { .. } | Self::Array(_) | Self::Object(_) => {
                Err(FormatError::UnexpectedType)
            }
        }
    }

    pub(crate) const fn as_f64(&self) -> Result<f64, FormatError> {
        match self {
            Self::Number { value, .. } => Ok(*value),
            Self::Null | Self::Bool(_) | Self::String(_) | Self::Array(_) | Self::Object(_) => {
                Err(FormatError::UnexpectedType)
            }
        }
    }

    /// A signed integer, as written for a one-hot value or a CTR count.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "the value is checked to be integral and inside the i32 range first"
    )]
    pub(crate) fn as_i32(&self) -> Result<i32, FormatError> {
        if let Self::Number { value, integral: true } = *self {
            if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&value) {
                return Ok(value as i32);
            }
        }
        Err(FormatError::UnexpectedType)
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a JSON index is validated integral, non-negative and below the usize limit first"
    )]
    pub(crate) fn as_usize(&self) -> Result<usize, FormatError> {
        if let Self::Number { value, integral: true } = *self {
            if (0.0_f64..USIZE_LIMIT).contains(&value) {
                return Ok(value as usize);
            }
        }
        Err(FormatError::UnexpectedType)
    }
}

#[cfg(target_pointer_width = "64")]
const USIZE_LIMIT: f64 = 1.0e19;

#[cfg(target_pointer_width = "32")]
const USIZE_LIMIT: f64 = 4.0e9;

#[cfg(not(any(target_pointer_width = "64", target_pointer_width = "32")))]
const USIZE_LIMIT: f64 = 6.0e4;

pub(crate) fn required_field<'object>(
    object: &'object [(String, Value)],
    name: &str,
) -> Result<&'object Value, FormatError> {
    optional_field(object, name).ok_or(FormatError::MissingField)
}

pub(crate) fn optional_field<'object>(
    object: &'object [(String, Value)],
    name: &str,
) -> Option<&'object Value> {
    object.iter().find(|(key, _)| key == name).map(|(_, value)| value)
}

/// Parse one JSON value with the default [`LoadOptions`].
/// Trailing non-whitespace bytes are an error.
#[cfg(test)]
pub(crate) fn parse(text: &str) -> Result<Value, FormatError> {
    parse_with_options(text, &LoadOptions::default())
}

/// Parse one JSON value with explicit byte, node and depth budgets.
/// Trailing non-whitespace bytes are an error.
pub(crate) fn parse_with_options(text: &str, options: &LoadOptions) -> Result<Value, FormatError> {
    parse_within(text, options.max_json_bytes(), options.max_json_nodes(), options.max_json_depth())
}

/// Parse with explicit limits so the byte, node and depth budgets are testable without a
/// quarter-gigabyte fixture.
fn parse_within(
    text: &str,
    max_bytes: usize,
    max_nodes: usize,
    max_depth: usize,
) -> Result<Value, FormatError> {
    if text.len() > max_bytes {
        return Err(FormatError::LimitExceeded);
    }
    let mut parser = Parser { bytes: text.as_bytes(), position: 0, nodes: 0, max_nodes, max_depth };
    parser.skip_whitespace();
    let value = parser.parse_value(0)?;
    parser.skip_whitespace();
    if parser.position == parser.bytes.len() { Ok(value) } else { Err(FormatError::TrailingBytes) }
}

struct Parser<'input> {
    bytes: &'input [u8],
    position: usize,
    nodes: usize,
    max_nodes: usize,
    max_depth: usize,
}

impl Parser<'_> {
    #[must_use]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.position += 1;
        Some(byte)
    }

    const fn advance(&mut self) {
        self.position += 1;
    }

    fn expect(&mut self, expected: u8) -> Result<(), FormatError> {
        match self.bump() {
            Some(byte) if byte == expected => Ok(()),
            Some(_) => Err(FormatError::Json),
            None => Err(FormatError::Truncated),
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.position += 1;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, FormatError> {
        if depth > self.max_depth {
            return Err(FormatError::LimitExceeded);
        }
        self.nodes = self.nodes.checked_add(1).ok_or(FormatError::LimitExceeded)?;
        if self.nodes > self.max_nodes {
            return Err(FormatError::LimitExceeded);
        }
        match self.peek().ok_or(FormatError::Truncated)? {
            b'{' => self.parse_object(depth),
            b'[' => self.parse_array(depth),
            b'"' => Ok(Value::String(self.parse_string()?)),
            b't' => {
                self.parse_literal(b"true")?;
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.parse_literal(b"false")?;
                Ok(Value::Bool(false))
            }
            b'n' => {
                self.parse_literal(b"null")?;
                Ok(Value::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(FormatError::Json),
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, FormatError> {
        self.expect(b'{')?;
        let mut entries: Vec<(String, Value)> = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.advance();
            return Ok(Value::Object(entries));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            if entries.iter().any(|(existing, _)| existing == &key) {
                return Err(FormatError::DuplicateKey);
            }
            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_whitespace();
            let value = self.parse_value(depth + 1)?;
            entries.push((key, value));
            self.skip_whitespace();
            match self.bump().ok_or(FormatError::Truncated)? {
                b',' => {}
                b'}' => break,
                _ => return Err(FormatError::Json),
            }
        }
        Ok(Value::Object(entries))
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, FormatError> {
        self.expect(b'[')?;
        let mut values = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.advance();
            return Ok(Value::Array(values));
        }
        loop {
            self.skip_whitespace();
            values.push(self.parse_value(depth + 1)?);
            self.skip_whitespace();
            match self.bump().ok_or(FormatError::Truncated)? {
                b',' => {}
                b']' => break,
                _ => return Err(FormatError::Json),
            }
        }
        Ok(Value::Array(values))
    }

    fn parse_string(&mut self) -> Result<String, FormatError> {
        self.expect(b'"')?;
        let mut bytes = Vec::new();
        loop {
            match self.bump().ok_or(FormatError::Truncated)? {
                b'"' => break,
                b'\\' => self.parse_escape(&mut bytes)?,
                0x00..=0x1F => return Err(FormatError::Json),
                byte => bytes.push(byte),
            }
        }
        String::from_utf8(bytes).map_err(|_invalid_utf8| FormatError::Json)
    }

    fn parse_escape(&mut self, output: &mut Vec<u8>) -> Result<(), FormatError> {
        match self.bump().ok_or(FormatError::Truncated)? {
            b'"' => output.push(b'"'),
            b'\\' => output.push(b'\\'),
            b'/' => output.push(b'/'),
            b'b' => output.push(0x08),
            b'f' => output.push(0x0C),
            b'n' => output.push(b'\n'),
            b'r' => output.push(b'\r'),
            b't' => output.push(b'\t'),
            b'u' => {
                let character = self.parse_unicode_escape()?;
                let mut buffer = [0_u8; 4];
                let encoded = character.encode_utf8(&mut buffer);
                output.extend_from_slice(encoded.as_bytes());
            }
            _ => return Err(FormatError::Json),
        }
        Ok(())
    }

    fn parse_unicode_escape(&mut self) -> Result<char, FormatError> {
        let first = self.parse_hex_quad()?;
        let code = if (0xD800..=0xDBFF).contains(&first) {
            if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                return Err(FormatError::Json);
            }
            let second = self.parse_hex_quad()?;
            if !(0xDC00..=0xDFFF).contains(&second) {
                return Err(FormatError::Json);
            }
            let high = u32::from(first - 0xD800);
            let low = u32::from(second - 0xDC00);
            0x1_0000 + (high << 10_u32) + low
        } else if (0xDC00..=0xDFFF).contains(&first) {
            return Err(FormatError::Json);
        } else {
            u32::from(first)
        };
        char::from_u32(code).ok_or(FormatError::Json)
    }

    fn parse_hex_quad(&mut self) -> Result<u16, FormatError> {
        let mut value = 0_u16;
        for _ in 0_u8..4_u8 {
            let byte = self.bump().ok_or(FormatError::Truncated)?;
            let digit = match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10_u8,
                b'A'..=b'F' => byte - b'A' + 10_u8,
                _ => return Err(FormatError::Json),
            };
            value = value * 16_u16 + u16::from(digit);
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value, FormatError> {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.advance();
        }
        match self.bump().ok_or(FormatError::Truncated)? {
            b'0' => {}
            b'1'..=b'9' => self.skip_digits(),
            _ => return Err(FormatError::Json),
        }
        let mut integral = true;
        if self.peek() == Some(b'.') {
            integral = false;
            self.advance();
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(FormatError::Json);
            }
            self.skip_digits();
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            integral = false;
            self.advance();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance();
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(FormatError::Json);
            }
            self.skip_digits();
        }
        let slice = self.bytes.get(start..self.position).ok_or(FormatError::Truncated)?;
        let text = std::str::from_utf8(slice).map_err(|_invalid_utf8| FormatError::Json)?;
        let value: f64 = text.parse().map_err(|_invalid_number| FormatError::Json)?;
        if !value.is_finite() {
            return Err(FormatError::NonFiniteValue);
        }
        Ok(Value::Number { value, integral })
    }

    fn skip_digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.advance();
        }
    }

    fn parse_literal(&mut self, text: &[u8]) -> Result<(), FormatError> {
        let end = self.position.checked_add(text.len()).ok_or(FormatError::LimitExceeded)?;
        let slice = self.bytes.get(self.position..end).ok_or(FormatError::Truncated)?;
        if slice == text {
            self.position = end;
            Ok(())
        } else {
            Err(FormatError::Json)
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "in tests a panic is a failed test")]

    use super::{Value, optional_field, parse, parse_within, required_field};
    use crate::error::FormatError;
    use crate::limits::MAX_JSON_DEPTH;

    fn object(value: &Value) -> &[(String, Value)] {
        value.as_object().expect("value is an object")
    }

    #[test]
    fn parses_scalars_arrays_and_objects() {
        let value = parse(r#"{"a":1,"b":[true,false,null],"c":"x"}"#).expect("valid JSON");
        let entries = object(&value);
        assert_eq!(
            required_field(entries, "a")
                .expect("field a exists")
                .as_usize()
                .expect("a is an index"),
            1
        );
        assert_eq!(
            required_field(entries, "c").expect("field c exists").as_str().expect("c is a string"),
            "x"
        );
        let array = required_field(entries, "b")
            .expect("field b exists")
            .as_array()
            .expect("b is an array");
        assert_eq!(array.len(), 3);
        assert!(optional_field(entries, "missing").is_none());
    }

    #[test]
    fn decodes_escapes_and_surrogate_pairs() {
        let value = parse(r#""a\nb\u00e9\ud83d\ude00""#).expect("valid JSON");
        assert_eq!(value.as_str().expect("value is a string"), "a\nbé😀");
    }

    #[test]
    fn rejects_a_lone_surrogate() {
        assert!(matches!(parse(r#""\ud800""#), Err(FormatError::Json)));
        assert!(matches!(parse(r#""\udc00""#), Err(FormatError::Json)));
    }

    #[test]
    fn rejects_a_duplicate_key() {
        assert!(matches!(parse(r#"{"a":1,"a":2}"#), Err(FormatError::DuplicateKey)));
    }

    #[test]
    fn rejects_trailing_bytes_and_truncation() {
        assert!(matches!(parse(r#"{"a":1} x"#), Err(FormatError::TrailingBytes)));
        assert!(matches!(parse(r#"{"a":"#), Err(FormatError::Truncated)));
        assert!(matches!(parse(""), Err(FormatError::Truncated)));
    }

    #[test]
    fn rejects_a_non_finite_number() {
        assert!(matches!(parse("1e999"), Err(FormatError::NonFiniteValue)));
    }

    #[test]
    fn enforces_the_nesting_limit() {
        let text = format!("{}{}", "[".repeat(70), "]".repeat(70));
        assert!(matches!(parse(&text), Err(FormatError::LimitExceeded)));
    }

    #[test]
    fn enforces_the_byte_limit_before_parsing() {
        assert!(matches!(
            parse_within("{}", 1, 10, MAX_JSON_DEPTH),
            Err(FormatError::LimitExceeded)
        ));
        assert!(matches!(parse_within("{}", 2, 10, MAX_JSON_DEPTH), Ok(Value::Object(_))));
    }

    #[test]
    fn enforces_the_node_budget_before_allocating_a_dense_array() {
        // `[1,2,3]` is four values: the array and three numbers.
        assert!(matches!(
            parse_within("[1,2,3]", 64, 3, MAX_JSON_DEPTH),
            Err(FormatError::LimitExceeded)
        ));
        assert!(matches!(parse_within("[1,2,3]", 64, 4, MAX_JSON_DEPTH), Ok(Value::Array(_))));
    }

    #[test]
    fn enforces_a_configured_depth_limit() {
        assert!(matches!(parse_within("[[[]]]", 64, 10, 1), Err(FormatError::LimitExceeded)));
        assert!(matches!(parse_within("[[[]]]", 64, 10, 2), Ok(Value::Array(_))));
    }

    #[test]
    fn a_number_with_a_fraction_is_not_an_index() {
        let value = parse("1.5").expect("valid JSON");
        assert!(matches!(value.as_usize(), Err(FormatError::UnexpectedType)));
        let negative = parse("-1").expect("valid JSON");
        assert!(matches!(negative.as_usize(), Err(FormatError::UnexpectedType)));
    }

    #[test]
    fn a_wrong_type_is_reported() {
        let value = parse("[]").expect("valid JSON");
        assert!(matches!(value.as_object(), Err(FormatError::UnexpectedType)));
        let string = parse(r#""x""#).expect("valid JSON");
        assert!(matches!(string.as_f64(), Err(FormatError::UnexpectedType)));
    }
}
