//! Typed access to one input row inside the kernel.
//!
//! The float path and the categorical path share the split evaluation through
//! this trait. A value of the wrong kind is a [`ShapeError::FeatureType`], never
//! a silently reinterpreted float or a zero hash.

use crate::error::ShapeError;
use crate::features::{FeatureValue, Features};
use crate::types::FeatureIndex;

/// One row of feature values in the model's flat order.
pub(crate) trait Row {
    /// The float value at a flat position.
    fn float(&self, index: FeatureIndex) -> Result<f64, ShapeError>;

    /// The category hash at a flat position.
    fn category(&self, index: FeatureIndex) -> Result<u32, ShapeError>;

    /// The text value at a flat position.
    fn text(&self, index: FeatureIndex) -> Result<&str, ShapeError>;
}

/// A row of float values, the shape [`crate::Model::predict`] accepts.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FloatRow<'values> {
    values: &'values [f64],
}

impl<'values> FloatRow<'values> {
    pub(crate) const fn new(values: &'values [f64]) -> Self {
        Self { values }
    }
}

impl Row for FloatRow<'_> {
    fn float(&self, index: FeatureIndex) -> Result<f64, ShapeError> {
        self.values
            .get(index.get())
            .copied()
            .ok_or_else(|| ShapeError::FeatureType { index: index.get() })
    }

    fn category(&self, index: FeatureIndex) -> Result<u32, ShapeError> {
        Err(ShapeError::FeatureType { index: index.get() })
    }

    fn text(&self, index: FeatureIndex) -> Result<&str, ShapeError> {
        Err(ShapeError::FeatureType { index: index.get() })
    }
}

/// A row built from [`Features`], which may mix floats and categories.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FeatureRow<'values> {
    values: &'values Features,
}

impl<'values> FeatureRow<'values> {
    pub(crate) const fn new(values: &'values Features) -> Self {
        Self { values }
    }
}

impl Row for FeatureRow<'_> {
    fn float(&self, index: FeatureIndex) -> Result<f64, ShapeError> {
        match self.values.get(index.get()) {
            Some(FeatureValue::Float(value)) => Ok(*value),
            Some(FeatureValue::Category { .. } | FeatureValue::Text(_)) | None => {
                Err(ShapeError::FeatureType { index: index.get() })
            }
        }
    }

    fn category(&self, index: FeatureIndex) -> Result<u32, ShapeError> {
        match self.values.get(index.get()) {
            Some(FeatureValue::Category { hash }) => Ok(*hash),
            Some(FeatureValue::Float(_) | FeatureValue::Text(_)) | None => {
                Err(ShapeError::FeatureType { index: index.get() })
            }
        }
    }

    fn text(&self, index: FeatureIndex) -> Result<&str, ShapeError> {
        match self.values.get(index.get()) {
            Some(FeatureValue::Text(value)) => Ok(value),
            Some(FeatureValue::Float(_) | FeatureValue::Category { .. }) | None => {
                Err(ShapeError::FeatureType { index: index.get() })
            }
        }
    }
}
