//! The input row for models with categorical features.
//!
//! A float-only model still takes `&[f64]` through [`crate::Model::predict`].
//! A model that splits on categories needs the category strings, so the caller
//! builds a [`Features`] row in the model's flat feature order.
//!
//! The category hash is computed when the value is pushed, at the boundary
//! between user input and the kernel: prediction then never re-hashes a string
//! and never allocates.

use crate::hash::category_hash;

/// One value in a row, already carrying its category hash.
#[derive(Debug, Clone)]
pub(crate) enum FeatureValue {
    /// A float feature value; `NaN` is handled by the model's `nan_mode`.
    Float(f64),
    /// A category and its CatBoost hash.
    Category { hash: u32 },
    /// A text value, tokenized by the model at prediction time.
    Text(String),
}

/// One feature row in the model's flat feature order.
///
/// ```
/// use symtree::{Features, Model};
///
/// # fn score(model: &Model) -> Result<f64, symtree::Error> {
/// let row = Features::new().float(0.5).cat("Moscow").float(1.0);
/// model.predict_features(&row)
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Features {
    values: Vec<FeatureValue>,
}

impl Features {
    /// An empty row. Push values in the model's flat feature order.
    #[must_use]
    pub const fn new() -> Self {
        Self { values: Vec::new() }
    }

    /// Build the float prefix of a row.
    ///
    /// This is a convenience for models whose flat order starts with the float
    /// features; categories are appended with [`Self::cat`].
    #[must_use]
    pub fn from_floats(values: &[f64]) -> Self {
        Self { values: values.iter().copied().map(FeatureValue::Float).collect() }
    }

    /// Append a float feature value.
    #[must_use]
    pub fn float(mut self, value: f64) -> Self {
        self.values.push(FeatureValue::Float(value));
        self
    }

    /// Append a categorical feature value.
    #[must_use]
    pub fn cat(mut self, value: &str) -> Self {
        self.values.push(FeatureValue::Category { hash: category_hash(value) });
        self
    }

    /// Append a text feature value.
    ///
    /// The string is tokenized by the model with the tokenizer stored in the
    /// `.cbm`; passing pre-tokenized text or a different delimiter changes the
    /// estimated features and therefore the prediction.
    #[must_use]
    pub fn text(mut self, value: &str) -> Self {
        self.values.push(FeatureValue::Text(value.to_owned()));
        self
    }

    /// Number of values in the row.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the row is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub(crate) fn get(&self, index: usize) -> Option<&FeatureValue> {
        self.values.get(index)
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::float_cmp,
        reason = "test literals are exact and compared against exact inputs"
    )]

    use super::{FeatureValue, Features};

    #[test]
    fn a_row_keeps_the_order_it_was_built_in() {
        let row = Features::new().float(0.5).cat("Moscow").text("red apple");
        assert_eq!(row.len(), 3);
        assert!(!row.is_empty());
        assert!(matches!(row.get(0), Some(FeatureValue::Float(value)) if *value == 0.5));
        assert!(matches!(
            row.get(1),
            Some(FeatureValue::Category { hash }) if *hash == 605_890_862
        ));
        assert!(matches!(
            row.get(2),
            Some(FeatureValue::Text(value)) if value == "red apple"
        ));
        assert!(row.get(3).is_none());
    }

    #[test]
    fn a_row_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Features>();
    }

    #[test]
    fn the_float_prefix_helper_keeps_every_value() {
        let row = Features::from_floats(&[1.0, 2.0]);
        assert_eq!(row.len(), 2);
        assert!(matches!(row.get(1), Some(FeatureValue::Float(value)) if *value == 2.0));
        assert!(Features::new().is_empty());
    }
}
