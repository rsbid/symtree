//! The input row for models with categorical features.
//!
//! A float-only model still takes `&[f64]` through [`crate::Model::predict`].
//! A model that splits on categories needs the category strings, so the caller
//! builds a [`Features`] row in the model's flat feature order.
//!
//! The category hash is computed when the value is pushed, at the boundary
//! between user input and the kernel: prediction then never re-hashes a string
//! and never allocates. A category hash can be computed once with [`CatHash`]
//! and reused across rows and models through [`Features::cat_hash`].

use crate::hash::category_hash;

/// A CatBoost category hash that can be reused across rows and models.
///
/// `CatHash::new` runs CatBoost's `CityHash` version 1 once; the resulting
/// value can be pushed into any number of [`Features`] rows with
/// [`Features::cat_hash`]. A whole `Features` row can also be reused directly
/// by another model with the same flat feature layout.
///
/// The raw signed representation matches `GetStringCatFeatureHash` from the
/// CatBoost C API and `CalcModelPredictionWithHashedCatFeatures`:
///
/// ```
/// use symtree::{CatHash, Features};
///
/// let city = CatHash::new("Moscow");
/// let row = Features::new().cat_hash(city);
/// assert_eq!(row.len(), 1);
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CatHash(u32);

impl CatHash {
    /// Compute the CatBoost hash of a category value.
    #[must_use]
    #[inline]
    pub fn new(value: &str) -> Self {
        Self(category_hash(value))
    }

    /// Build a hash from the signed representation used by the CatBoost C API.
    ///
    /// All 32-bit values are accepted and preserved bit for bit. A value that
    /// was not produced by CatBoost's category hash is not validated and can
    /// lead to a wrong prediction.
    #[must_use]
    #[inline]
    pub const fn from_raw(value: i32) -> Self {
        Self(u32::from_ne_bytes(value.to_ne_bytes()))
    }

    /// Return the signed representation used by the CatBoost C API.
    ///
    /// This is the value `GetStringCatFeatureHash` returns and
    /// `CalcModelPredictionWithHashedCatFeatures` accepts.
    #[must_use]
    #[inline]
    pub const fn to_raw(self) -> i32 {
        i32::from_ne_bytes(self.0.to_ne_bytes())
    }
}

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
    ///
    /// The string is hashed with CatBoost's category hash when it is pushed.
    /// Use [`Self::cat_hash`] to hash a value once and reuse it across rows.
    #[must_use]
    #[inline]
    pub fn cat(self, value: &str) -> Self {
        self.cat_hash(CatHash::new(value))
    }

    /// Append a categorical feature value from a precomputed [`CatHash`].
    ///
    /// This does not run `CityHash`; the cost of hashing is paid once in
    /// [`CatHash::new`] (or in the CatBoost C API that produced the value).
    #[must_use]
    #[inline]
    pub fn cat_hash(mut self, value: CatHash) -> Self {
        self.values.push(FeatureValue::Category { hash: value.0 });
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

    use std::hash::Hash;

    use super::{CatHash, FeatureValue, Features};

    /// Reference values from CatBoost 1.2.10 `GetStringCatFeatureHash`, the
    /// call shown in `ci/bench/reference/capi_bench.cpp`. The values were
    /// collected with the CatBoost C API; the ordinary tests never link it.
    #[test]
    fn cat_hash_matches_catboost_c_api_reference_values() {
        let cases = [
            ("", 797_982_799),
            ("Moscow", 605_890_862),
            ("alpha", 1_296_865_003),
            ("beta", 1_564_428_181),
            ("gamma", -1_422_732_714),
            ("delta", 1_773_912_545),
            ("a", -805_065_478),
            ("mobile", -898_883_819),
            ("hello world", 1_807_130_789),
            ("Москва", -630_735_754),
            ("a\0b", 723_434_961),
            ("0123456789abcdefghij", -1_017_816_078),
            ("The quick brown fox jumps over the lazy dog!!", 1_612_613_062),
        ];
        for (text, expected) in cases {
            let first = CatHash::new(text);
            let second = CatHash::new(text);
            assert_eq!(first, second, "{text:?}: the hash must be deterministic");
            assert_eq!(first.to_raw(), expected, "{text:?}: signed C API hash differs");
            assert_eq!(
                CatHash::from_raw(expected),
                first,
                "{text:?}: signed raw hash does not reconstruct the value"
            );
        }
        let long = "q".repeat(130);
        assert_eq!(CatHash::new(&long).to_raw(), 2_070_528_039, "long value");
        let eight_m = "M".repeat(8);
        assert_eq!(CatHash::new(&eight_m).to_raw(), -1_693_167_512, "eight bytes");
    }

    #[test]
    fn cat_hash_round_trips_the_signed_raw_representation() {
        for raw in [i32::MIN, -1, 0, 1, i32::MAX] {
            assert_eq!(CatHash::from_raw(raw).to_raw(), raw, "{raw} did not round trip");
        }
        let high_bit = CatHash::new("gamma");
        assert!(high_bit.to_raw() < 0, "the fixture has the high bit set");
        assert_eq!(
            CatHash::from_raw(high_bit.to_raw()),
            high_bit,
            "a signed high-bit hash keeps every bit"
        );
        assert_eq!(CatHash::from_raw(-1).to_raw(), -1, "all bits set stay all bits set");
        assert_eq!(CatHash::from_raw(i32::MIN).to_raw(), i32::MIN, "sign bit only");
    }

    #[test]
    fn cat_hash_has_the_c_api_layout_and_value_traits() {
        fn assert_traits<T: Copy + Send + Sync + Hash>() {}
        assert_traits::<CatHash>();
        assert_eq!(size_of::<CatHash>(), 4, "CatHash is one 32-bit word");
        let original = CatHash::new("Moscow");
        let copied = original;
        assert_eq!(original, copied, "CatHash is Copy");
        assert_eq!(original.to_raw(), copied.to_raw(), "copy preserves the hash");
    }

    #[test]
    fn cat_and_cat_hash_build_the_same_mixed_row() {
        let from_string = Features::new().float(0.5).cat("gamma").text("red apple");
        let from_hash =
            Features::new().float(0.5).cat_hash(CatHash::new("gamma")).text("red apple");
        let from_raw = Features::new()
            .float(0.5)
            .cat_hash(CatHash::from_raw(-1_422_732_714))
            .text("red apple");
        assert_eq!(from_string.values.len(), 3, "mixed row keeps every field");
        assert!(matches!(from_string.get(0), Some(FeatureValue::Float(value)) if *value == 0.5));
        let string_hash = match from_string.get(1) {
            Some(FeatureValue::Category { hash }) => *hash,
            _ => 0,
        };
        assert_eq!(string_hash, 2_872_234_582, "gamma has the high bit set");
        for row in [&from_hash, &from_raw] {
            assert!(matches!(
                row.get(1),
                Some(FeatureValue::Category { hash }) if *hash == string_hash
            ));
            assert!(matches!(
                row.get(2),
                Some(FeatureValue::Text(value)) if value == "red apple"
            ));
        }
    }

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
