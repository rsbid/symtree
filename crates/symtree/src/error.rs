//! Typed errors for loading a model and scoring a row.
//!
//! There is one variant per caller action. A malformed model is a load error;
//! a malformed row is a shape error; a model that is well formed but outside
//! the supported surface is an unsupported error. No variant carries a free-form
//! `String`: the message is assembled from the variant.

use std::fmt;

/// Why a model file could not be parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatError {
    /// The bytes are neither a JSON object nor a recognised container.
    UnknownSignature,
    /// The input ended in the middle of a value.
    Truncated,
    /// A value was followed by more bytes than one model.
    TrailingBytes,
    /// `leaf_values` does not match the number of splits in a tree.
    TreeShape,
    /// A leaf, border, scale or bias is `NaN` or infinite.
    NonFiniteValue,
    /// A count or a nesting depth exceeds the documented limit.
    LimitExceeded,
    /// A required field or metadata key is absent.
    MissingField,
    /// A model repeats a key.
    DuplicateKey,
    /// A value has the wrong type for its position.
    UnexpectedType,
    /// The JSON text is syntactically invalid.
    Json,
}

/// Why a feature vector cannot be scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeError {
    /// The row length differs from the model's feature count.
    WrongLength {
        /// Number of features the model expects.
        expected: usize,
        /// Number of values supplied by the caller.
        actual: usize,
    },
    /// A `NaN` reached a feature whose `nan_mode` is `Forbidden`.
    NanForbidden,
    /// A feature value has the wrong kind: a float where the model expects a
    /// category, or the reverse.
    FeatureType {
        /// Flat position of the feature.
        index: usize,
    },
    /// A scalar prediction was requested from a model that produces one value
    /// per class. The vector methods expose it without truncation.
    ScalarOutput {
        /// Number of values the model produces.
        dimension: usize,
    },
}

/// Why a well-formed model is outside the supported surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedError {
    /// A feature or split type other than a float feature.
    FeatureType,
    /// A loss whose output shape this API does not expose.
    Loss,
    /// The external class positions differ from the model's internal output positions.
    ClassLayout,
    /// A CTR feature or table.
    CtrType,
    /// A tree structure other than an oblivious tree.
    TreeType,
    /// A text-processing component this reader does not support.
    TextProcessing,
    /// A container or core format version this reader does not support.
    ContainerVersion,
}

/// The error returned by every fallible `symtree` operation.
#[derive(Debug)]
pub enum Error {
    /// The model file could not be read from disk.
    Io(std::io::Error),
    /// The model bytes are malformed.
    Format(FormatError),
    /// The feature vector does not fit the model.
    Shape(ShapeError),
    /// The model is valid but not supported.
    Unsupported(UnsupportedError),
}

impl fmt::Display for FormatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSignature => formatter.write_str("unknown model signature"),
            Self::Truncated => formatter.write_str("model input is truncated"),
            Self::TrailingBytes => formatter.write_str("model input has trailing bytes"),
            Self::TreeShape => formatter.write_str("tree splits and leaves do not match"),
            Self::NonFiniteValue => formatter.write_str("model contains a non-finite value"),
            Self::LimitExceeded => formatter.write_str("model exceeds a documented limit"),
            Self::MissingField => formatter.write_str("model is missing a required field"),
            Self::DuplicateKey => formatter.write_str("model repeats a key"),
            Self::UnexpectedType => formatter.write_str("model value has an unexpected type"),
            Self::Json => formatter.write_str("model JSON is malformed"),
        }
    }
}

impl fmt::Display for ShapeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongLength { expected, actual } => {
                write!(formatter, "expected {expected} features, got {actual}")
            }
            Self::NanForbidden => formatter.write_str("NaN is forbidden for this feature"),
            Self::FeatureType { index } => {
                write!(formatter, "feature {index} has the wrong kind of value")
            }
            Self::ScalarOutput { dimension } => {
                write!(
                    formatter,
                    "the model produces {dimension} values; use the vector prediction methods"
                )
            }
        }
    }
}

impl fmt::Display for UnsupportedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FeatureType => formatter.write_str("unsupported feature or split type"),
            Self::Loss => formatter.write_str("unsupported loss function"),
            Self::ClassLayout => formatter.write_str("unsupported class layout"),
            Self::CtrType => formatter.write_str("unsupported CTR feature"),
            Self::TreeType => formatter.write_str("unsupported tree structure"),
            Self::TextProcessing => formatter.write_str("unsupported text processing"),
            Self::ContainerVersion => formatter.write_str("unsupported model container"),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(source) => write!(formatter, "cannot read model: {source}"),
            Self::Format(source) => write!(formatter, "cannot parse model: {source}"),
            Self::Shape(source) => write!(formatter, "cannot score row: {source}"),
            Self::Unsupported(source) => write!(formatter, "unsupported model: {source}"),
        }
    }
}

impl std::error::Error for FormatError {}
impl std::error::Error for ShapeError {}
impl std::error::Error for UnsupportedError {}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(source) => Some(source),
            Self::Format(source) => Some(source),
            Self::Shape(source) => Some(source),
            Self::Unsupported(source) => Some(source),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::Io(source)
    }
}

impl From<FormatError> for Error {
    fn from(source: FormatError) -> Self {
        Self::Format(source)
    }
}

impl From<ShapeError> for Error {
    fn from(source: ShapeError) -> Self {
        Self::Shape(source)
    }
}

impl From<UnsupportedError> for Error {
    fn from(source: UnsupportedError) -> Self {
        Self::Unsupported(source)
    }
}

#[cfg(test)]
mod tests {
    use super::{Error, FormatError, ShapeError, UnsupportedError};

    #[test]
    fn format_errors_have_distinct_messages() {
        let variants = [
            FormatError::UnknownSignature,
            FormatError::Truncated,
            FormatError::TrailingBytes,
            FormatError::TreeShape,
            FormatError::NonFiniteValue,
            FormatError::LimitExceeded,
            FormatError::MissingField,
            FormatError::DuplicateKey,
            FormatError::UnexpectedType,
            FormatError::Json,
        ];
        let mut messages = Vec::new();
        for variant in variants {
            messages.push(variant.to_string());
        }
        for (index, message) in messages.iter().enumerate() {
            assert!(!message.is_empty(), "variant {index} has an empty message");
            for other in messages.iter().skip(index + 1) {
                assert_ne!(message, other, "two format errors share a message");
            }
        }
    }

    #[test]
    fn shape_error_reports_lengths() {
        let error = ShapeError::WrongLength { expected: 3, actual: 2 };
        assert_eq!(error.to_string(), "expected 3 features, got 2");
    }

    #[test]
    fn shape_error_reports_the_offending_feature() {
        assert_eq!(ShapeError::NanForbidden.to_string(), "NaN is forbidden for this feature");
        assert_eq!(
            ShapeError::FeatureType { index: 2 }.to_string(),
            "feature 2 has the wrong kind of value"
        );
        assert_eq!(
            ShapeError::ScalarOutput { dimension: 3 }.to_string(),
            "the model produces 3 values; use the vector prediction methods"
        );
    }

    #[test]
    fn unsupported_errors_have_distinct_messages() {
        let variants = [
            UnsupportedError::FeatureType,
            UnsupportedError::Loss,
            UnsupportedError::ClassLayout,
            UnsupportedError::CtrType,
            UnsupportedError::TreeType,
            UnsupportedError::TextProcessing,
            UnsupportedError::ContainerVersion,
        ];
        let mut messages = Vec::new();
        for variant in variants {
            messages.push(variant.to_string());
        }
        for (index, message) in messages.iter().enumerate() {
            assert!(!message.is_empty(), "variant {index} has an empty message");
            for other in messages.iter().skip(index + 1) {
                assert_ne!(message, other, "two unsupported errors share a message");
            }
        }
        assert_eq!(UnsupportedError::CtrType.to_string(), "unsupported CTR feature");
    }

    #[test]
    fn top_level_error_delegates_and_exposes_a_source() {
        let error = Error::from(FormatError::TreeShape);
        assert_eq!(error.to_string(), "cannot parse model: tree splits and leaves do not match");
        assert!(std::error::Error::source(&error).is_some());
    }

    #[test]
    fn every_error_layer_is_wrapped_and_exposes_a_source() {
        let io = Error::from(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
        assert_eq!(io.to_string(), "cannot read model: missing");
        let shape = Error::from(ShapeError::NanForbidden);
        assert_eq!(shape.to_string(), "cannot score row: NaN is forbidden for this feature");
        let unsupported = Error::from(UnsupportedError::Loss);
        assert_eq!(unsupported.to_string(), "unsupported model: unsupported loss function");
        for error in [io, shape, unsupported] {
            assert!(std::error::Error::source(&error).is_some(), "{error} has no source");
        }
    }
}
