//! Domain types at the reader boundary.
//!
//! A raw `usize` or `f64` is only legal while it is being turned into one of
//! these types or inside a local loop. The model stores `FeatureIndex` and
//! `Border`, never bare primitives with a hidden meaning.

use crate::error::FormatError;
use crate::limits::MAX_FEATURES;

/// How a feature treats `NaN` before its split comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NanMode {
    /// `NaN` behaves as a value below every border.
    Min,
    /// `NaN` behaves as a value above every border.
    Max,
    /// `NaN` is rejected with [`crate::ShapeError::NanForbidden`].
    ///
    /// A CatBoost model records only [`Self::Min`] (`AsIs`, `AsFalse`) and [`Self::Max`]
    /// (`AsTrue`); `Forbidden` is a training option, so a file cannot ask for it. The kernel
    /// still defines the behaviour and the split tests exercise it.
    Forbidden,
}

/// The kind of value a flat feature expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureKind {
    /// A float feature with its `NaN` treatment.
    Float(NanMode),
    /// A categorical feature; the value is a string hashed at the boundary.
    Category,
    /// A text feature; the value is a string tokenized by the model.
    Text,
}

/// Position of a feature in the model's flat input vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FeatureIndex(usize);

/// Decide whether a float value takes the right branch of a split.
///
/// `NaN` is resolved by [`NanMode`] before the comparison, and a finite value
/// is narrowed to the `f32` CatBoost compares in.
pub(crate) fn float_goes_right(
    value: f64,
    nan_mode: NanMode,
    border: Border,
) -> Result<bool, crate::error::ShapeError> {
    if value.is_nan() {
        match nan_mode {
            NanMode::Min => Ok(false),
            NanMode::Max => Ok(true),
            NanMode::Forbidden => Err(crate::error::ShapeError::NanForbidden),
        }
    } else {
        Ok(narrow_to_f32(value) > border.get())
    }
}

impl FeatureIndex {
    pub(crate) const fn new(value: usize) -> Result<Self, FormatError> {
        if value < MAX_FEATURES { Ok(Self(value)) } else { Err(FormatError::LimitExceeded) }
    }

    #[must_use]
    pub(crate) const fn get(self) -> usize {
        self.0
    }
}

/// A split border stored and compared as `f32`, exactly like CatBoost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Border(f32);

impl Border {
    pub(crate) const fn new(value: f64) -> Result<Self, FormatError> {
        let narrowed = narrow_to_f32(value);
        if narrowed.is_finite() { Ok(Self(narrowed)) } else { Err(FormatError::NonFiniteValue) }
    }

    #[must_use]
    pub(crate) const fn get(self) -> f32 {
        self.0
    }
}

/// Narrow a value to the `f32` CatBoost uses for float features and borders.
///
/// This is the only lossy cast in the crate. It lives in one place so the
/// split semantics are auditable: a finite `f64` above `f32::MAX` becomes
/// infinite here, which is what the reference implementation does when it
/// narrows the input. A model border that becomes non-finite is rejected
/// before it reaches the kernel.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "CatBoost compares float32 values; this is the single documented narrowing point"
)]
pub(crate) const fn narrow_to_f32(value: f64) -> f32 {
    value as f32
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "in tests a panic is a failed test")]

    use super::{Border, FeatureIndex, NanMode, float_goes_right, narrow_to_f32};
    use crate::error::FormatError;

    fn next_up(value: f32) -> f32 {
        f32::from_bits(value.to_bits() + 1)
    }

    #[test]
    fn a_border_keeps_catboost_f32_value() {
        let border = Border::new(0.1).expect("0.1 is a finite border");
        assert_eq!(border.get().to_bits(), 0.1_f32.to_bits());
        assert_eq!(narrow_to_f32(0.1).to_bits(), 0.1_f32.to_bits());
    }

    #[test]
    fn a_value_between_two_f32_neighbours_narrows_to_the_lower_one() {
        let lower = 0.5_f32;
        let upper = next_up(lower);
        let midpoint = f64::from(upper).midpoint(f64::from(lower));
        assert_ne!(
            midpoint.to_bits(),
            f64::from(lower).to_bits(),
            "the midpoint is not the border"
        );
        assert_eq!(narrow_to_f32(midpoint).to_bits(), lower.to_bits());
        assert_ne!(narrow_to_f32(midpoint).to_bits(), upper.to_bits());
    }

    #[test]
    fn the_split_comparison_narrows_to_f32_first() {
        let lower = 0.5_f32;
        let upper = next_up(lower);
        let midpoint = f64::from(upper).midpoint(f64::from(lower));
        let border = Border::new(f64::from(lower)).expect("the border is finite");
        assert!(!float_goes_right(f64::from(lower), NanMode::Min, border).expect("finite value"));
        assert!(!float_goes_right(midpoint, NanMode::Min, border).expect("finite midpoint"));
        assert!(float_goes_right(f64::from(upper), NanMode::Min, border).expect("finite value"));
    }

    #[test]
    fn a_non_finite_border_is_rejected() {
        assert!(matches!(Border::new(f64::NAN), Err(FormatError::NonFiniteValue)));
        assert!(matches!(Border::new(f64::INFINITY), Err(FormatError::NonFiniteValue)));
        assert!(matches!(Border::new(1.0e300), Err(FormatError::NonFiniteValue)));
    }

    #[test]
    fn feature_index_is_capped() {
        assert_eq!(FeatureIndex::new(0).expect("zero is valid").get(), 0);
        assert!(matches!(
            FeatureIndex::new(crate::limits::MAX_FEATURES),
            Err(FormatError::LimitExceeded)
        ));
    }

    #[test]
    fn nan_modes_are_distinct() {
        assert_ne!(NanMode::Min, NanMode::Max);
        assert_ne!(NanMode::Max, NanMode::Forbidden);
    }
}
