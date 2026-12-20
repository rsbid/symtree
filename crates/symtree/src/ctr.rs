//! Categorical splits, one-hot values and CTR tables.
//!
//! A CatBoost model can split on a categorical feature directly (one-hot) or on
//! a target statistic computed from a category combination (CTR). Both are
//! finite lookups once the category hashes are known: the model stores the
//! tables, and prediction never counts anything over data.
//!
//! The hash of a projection and the CTR formula are part of the prediction
//! contract. They are implemented exactly as the reference does: categories are
//! sign-extended 32-bit `CityHash` values folded with [`crate::hash::combine`],
//! and a table value is `(count + prior) / (total + prior_denom)`, scaled and
//! shifted.

use crate::error::{FormatError, ShapeError, UnsupportedError};
use crate::hash::{combine, sign_extend};
use crate::row::Row;
use crate::types::{Border, FeatureIndex, NanMode, narrow_to_f32};

/// How a CTR table turns counts into a feature value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum CtrType {
    /// The target is split by borders; the statistic is per bucket.
    Borders,
    /// The target is discretized into buckets.
    Buckets,
    /// A binarized target mean.
    BinarizedTargetMeanValue,
    /// A continuous target mean.
    FloatTargetMeanValue,
    /// The frequency of the category.
    Counter,
    /// The frequency of the feature value.
    FeatureFreq,
}

impl CtrType {
    /// Resolve the name CatBoost writes into the model.
    pub(crate) fn from_name(name: &str) -> Result<Self, UnsupportedError> {
        match name {
            "Borders" => Ok(Self::Borders),
            "Buckets" => Ok(Self::Buckets),
            "BinarizedTargetMeanValue" => Ok(Self::BinarizedTargetMeanValue),
            "FloatTargetMeanValue" => Ok(Self::FloatTargetMeanValue),
            "Counter" => Ok(Self::Counter),
            "FeatureFreq" => Ok(Self::FeatureFreq),
            _ => Err(UnsupportedError::CtrType),
        }
    }

    /// Resolve the enum value stored in the `.cbm` core.
    pub(crate) const fn from_u8(value: u8) -> Result<Self, UnsupportedError> {
        match value {
            0_u8 => Ok(Self::Borders),
            1_u8 => Ok(Self::Buckets),
            2_u8 => Ok(Self::BinarizedTargetMeanValue),
            3_u8 => Ok(Self::FloatTargetMeanValue),
            4_u8 => Ok(Self::Counter),
            5_u8 => Ok(Self::FeatureFreq),
            _ => Err(UnsupportedError::CtrType),
        }
    }

    /// Whether the table stores a mean history (`sum`, `count`) per bucket.
    pub(crate) const fn is_mean(self) -> bool {
        matches!(self, Self::BinarizedTargetMeanValue | Self::FloatTargetMeanValue)
    }

    /// Whether the table stores one integer counter per bucket.
    pub(crate) const fn is_counter(self) -> bool {
        matches!(self, Self::Counter | Self::FeatureFreq)
    }
}

/// One float split used inside a CTR projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FloatSplit {
    /// Flat position of the float feature.
    pub(crate) feature: FeatureIndex,
    /// The border the feature is compared against.
    pub(crate) border: Border,
    /// How the feature treats `NaN`.
    pub(crate) nan_mode: NanMode,
}

/// One one-hot split used inside a CTR projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OneHotSplit {
    /// Flat position of the categorical feature.
    pub(crate) feature: FeatureIndex,
    /// The category hash that selects this value.
    pub(crate) value: u32,
}

/// The identity of a CTR table: the projection, the statistic and the target
/// classifier. The reference orders tables by this key, so the readers keep the
/// same total order and look a table up by binary search.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CtrBaseKey {
    /// Categorical feature indices, in projection order.
    pub(crate) cats: Vec<usize>,
    /// Float feature index and border bits, in projection order.
    pub(crate) floats: Vec<(usize, u32)>,
    /// Categorical feature index and one-hot value, in projection order.
    pub(crate) one_hots: Vec<(usize, u32)>,
    pub(crate) ctr_type: CtrType,
    /// Which target binarization the table belongs to.
    pub(crate) target_classifier: u32,
}

/// The categories, splits and one-hot values a CTR is computed from.
///
/// The hash folds every category first, then the float splits, then the one-hot
/// splits, each through [`combine`]. That order is the reference order and is
/// pinned by the fixtures.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Projection {
    pub(crate) cats: Vec<FeatureIndex>,
    pub(crate) floats: Vec<FloatSplit>,
    pub(crate) one_hots: Vec<OneHotSplit>,
}

impl Projection {
    /// Hash one row for this projection.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::FeatureType`] when the row does not carry the kind
    /// of value the projection references.
    pub(crate) fn hash(&self, row: &impl Row) -> Result<u64, ShapeError> {
        let mut hash = 0_u64;
        for feature in &self.cats {
            hash = combine(hash, sign_extend(row.category(*feature)?));
        }
        for split in &self.floats {
            let right = crate::types::float_goes_right(
                row.float(split.feature)?,
                split.nan_mode,
                split.border,
            )?;
            hash = combine(hash, u64::from(right));
        }
        for split in &self.one_hots {
            hash = combine(hash, u64::from(row.category(split.feature)? == split.value));
        }
        Ok(hash)
    }
}

/// One CTR feature: a projection, a table and the transform applied to it.
#[derive(Debug, Clone)]
pub(crate) struct CtrFeature {
    /// Index into the model's table array.
    pub(crate) table: usize,
    pub(crate) ctr_type: CtrType,
    /// Which target class (or target border) the statistic is about.
    pub(crate) target_border: usize,
    pub(crate) prior_num: f32,
    pub(crate) prior_denom: f32,
    pub(crate) shift: f32,
    pub(crate) scale: f32,
    pub(crate) projection: Projection,
}

impl CtrFeature {
    /// Compute this CTR feature for one row.
    ///
    /// The arithmetic is `f32` in the exact order the reference uses; the
    /// comparison against a split border comes later and is also `f32`.
    ///
    /// # Errors
    ///
    /// Propagates [`ShapeError::FeatureType`] from the projection.
    pub(crate) fn evaluate(&self, table: &CtrTable, row: &impl Row) -> Result<f32, ShapeError> {
        let hash = self.projection.hash(row)?;
        let bucket = table.lookup(hash);
        Ok(table.value(self, bucket))
    }
}

/// One entry of a mean-history blob.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CtrMean {
    pub(crate) sum: f32,
    pub(crate) count: i32,
}

/// The value blob of a CTR table, typed by the CTR kind.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CtrValues {
    /// `sum` and `count` per bucket.
    Mean(Vec<CtrMean>),
    /// One count per bucket; the denominator is table-wide.
    Count(Vec<i32>),
    /// One integer history of `classes` counts per bucket.
    History { counts: Vec<i32>, classes: usize },
}

impl CtrValues {
    /// Number of buckets the blob can address.
    fn buckets(&self) -> usize {
        match self {
            Self::Mean(values) => values.len(),
            Self::Count(values) => values.len(),
            Self::History { classes, counts } => {
                if *classes == 0 {
                    0
                } else {
                    counts.len() / classes
                }
            }
        }
    }
}

/// One CTR lookup table: sorted `(hash, bucket)` pairs and the bucket blob.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CtrTable {
    entries: Vec<(u64, u32)>,
    values: CtrValues,
    counter_denominator: i32,
}

impl CtrTable {
    /// Validate and build a table.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::DuplicateKey`] for a repeated hash,
    /// [`FormatError::TreeShape`] when a bucket index has no blob entry or a
    /// history has fewer than two classes or a partial class row, and
    /// [`FormatError::NonFiniteValue`] for a non-finite mean sum.
    pub(crate) fn new(
        mut entries: Vec<(u64, u32)>,
        values: CtrValues,
        counter_denominator: i32,
    ) -> Result<Self, FormatError> {
        entries.sort_unstable_by_key(|(hash, _index)| *hash);
        let buckets = values.buckets();
        let mut previous: Option<u64> = None;
        for (hash, index) in &entries {
            if Some(*hash) == previous {
                return Err(FormatError::DuplicateKey);
            }
            previous = Some(*hash);
            if usize::try_from(*index).map_or(true, |index| index >= buckets) {
                return Err(FormatError::TreeShape);
            }
        }
        if counter_denominator < 0_i32 {
            return Err(FormatError::TreeShape);
        }
        match &values {
            CtrValues::Mean(means) => {
                if means.iter().any(|mean| !mean.sum.is_finite()) {
                    return Err(FormatError::NonFiniteValue);
                }
                if means.iter().any(|mean| mean.count < 0_i32) {
                    return Err(FormatError::TreeShape);
                }
            }
            CtrValues::Count(counts) => {
                if counts.iter().any(|count| *count < 0_i32) {
                    return Err(FormatError::TreeShape);
                }
            }
            CtrValues::History { counts, classes } => {
                if *classes < 2_usize || counts.len() % *classes != 0 {
                    return Err(FormatError::TreeShape);
                }
                if counts.iter().any(|count| *count < 0_i32) {
                    return Err(FormatError::TreeShape);
                }
            }
        }
        Ok(Self { entries, values, counter_denominator })
    }

    /// Validate that a feature's CTR type and target border exist in this table.
    ///
    /// # Errors
    ///
    /// Returns [`FormatError::TreeShape`] when the table shape does not match
    /// `ctr_type`, a `Borders` table has no border above `target_border`, or a
    /// `Buckets` table has no bucket with that index.
    pub(crate) const fn validate_usage(
        &self,
        ctr_type: CtrType,
        target_border: usize,
    ) -> Result<(), FormatError> {
        match (&self.values, ctr_type) {
            (CtrValues::History { classes, .. }, CtrType::Borders) => {
                if *classes < 2_usize || target_border >= classes.saturating_sub(1) {
                    return Err(FormatError::TreeShape);
                }
            }
            (CtrValues::History { classes, .. }, CtrType::Buckets) => {
                if *classes < 2_usize || target_border >= *classes {
                    return Err(FormatError::TreeShape);
                }
            }
            (
                CtrValues::Mean(_),
                CtrType::BinarizedTargetMeanValue | CtrType::FloatTargetMeanValue,
            )
            | (CtrValues::Count(_), CtrType::Counter | CtrType::FeatureFreq) => {}
            (CtrValues::History { .. } | CtrValues::Mean(_) | CtrValues::Count(_), _) => {
                return Err(FormatError::TreeShape);
            }
        }
        Ok(())
    }

    pub(crate) fn lookup(&self, hash: u64) -> Option<usize> {
        let position = self.entries.binary_search_by_key(&hash, |(stored, _)| *stored).ok()?;
        let (_hash, index) = self.entries.get(position)?;
        usize::try_from(*index).ok()
    }

    /// Compute the feature value for `feature` and an optional bucket.
    #[expect(
        clippy::indexing_slicing,
        reason = "the table validates every bucket index against the blob length at load"
    )]
    pub(crate) fn value(&self, feature: &CtrFeature, bucket: Option<usize>) -> f32 {
        let calc = |count: f32, total: f32| -> f32 {
            let ratio = (count + feature.prior_num) / (total + feature.prior_denom);
            (ratio + feature.shift) * feature.scale
        };
        let Some(bucket) = bucket else {
            return if feature.ctr_type.is_counter() {
                calc(0.0, count_to_f32(self.counter_denominator))
            } else {
                calc(0.0, 0.0)
            };
        };
        match (&self.values, feature.ctr_type) {
            (CtrValues::Mean(values), _) => {
                let mean = values[bucket];
                calc(mean.sum, count_to_f32(mean.count))
            }
            (CtrValues::Count(values), _) => {
                calc(count_to_f32(values[bucket]), count_to_f32(self.counter_denominator))
            }
            (CtrValues::History { counts, classes }, CtrType::Buckets) => {
                let start = bucket * classes;
                let good = counts[start + feature.target_border];
                let total = counts[start..start + classes]
                    .iter()
                    .fold(0_i32, |sum, value| sum.saturating_add(*value));
                calc(count_to_f32(good), count_to_f32(total))
            }
            (CtrValues::History { counts, classes }, _) => {
                let history = &counts[bucket * classes..(bucket + 1) * classes];
                let (good, total) = border_counts(history, feature.target_border);
                calc(count_to_f32(good), count_to_f32(total))
            }
        }
    }
}

/// The reference `Borders` statistic: the positive class is everything above
/// the target border; two-class models keep the same rule with one border.
fn border_counts(history: &[i32], target_border: usize) -> (i32, i32) {
    if history.len() > 2 {
        let mut good = 0_i32;
        let mut total = 0_i32;
        for (class, count) in history.iter().enumerate() {
            if class > target_border {
                good = good.saturating_add(*count);
            } else {
                total = total.saturating_add(*count);
            }
        }
        total = total.saturating_add(good);
        (good, total)
    } else {
        let negative = history.first().copied().unwrap_or(0_i32);
        let positive = history.get(1_usize).copied().unwrap_or(0_i32);
        (positive, negative.saturating_add(positive))
    }
}

/// Convert a bucket count to `f32` the way the reference's `(float)int` does.
fn count_to_f32(value: i32) -> f32 {
    narrow_to_f32(f64::from(value))
}

/// Compare two `f32` values within the golden tolerance, for tests only.
#[cfg(test)]
fn close(actual: f32, expected: f32) -> bool {
    (actual - expected).abs() <= 1.0e-6
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "in tests a panic is a failed test"
    )]

    use super::{
        CtrFeature, CtrMean, CtrTable, CtrType, CtrValues, FloatSplit, OneHotSplit, Projection,
    };
    use crate::error::{FormatError, UnsupportedError};
    use crate::features::Features;
    use crate::hash::{category_hash, combine, sign_extend};
    use crate::row::{FeatureRow, FloatRow};
    use crate::types::{Border, FeatureIndex, NanMode};

    fn feature(ctr_type: CtrType, target_border: usize) -> CtrFeature {
        CtrFeature {
            table: 0,
            ctr_type,
            target_border,
            prior_num: 0.0,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            projection: Projection::default(),
        }
    }

    fn evaluate(feature: &CtrFeature, table: &CtrTable) -> f32 {
        let row = FloatRow::new(&[]);
        feature.evaluate(table, &row).expect("the empty projection hashes")
    }

    #[test]
    fn a_projection_folds_categories_then_floats_then_one_hots() {
        let category = category_hash("a");
        let projection = Projection {
            cats: vec![FeatureIndex::new(0).expect("index fits")],
            floats: vec![FloatSplit {
                feature: FeatureIndex::new(1).expect("index fits"),
                border: Border::new(0.5).expect("border is finite"),
                nan_mode: NanMode::Min,
            }],
            one_hots: vec![OneHotSplit {
                feature: FeatureIndex::new(0).expect("index fits"),
                value: category,
            }],
        };
        let features = Features::new().cat("a").float(1.0);
        let row = FeatureRow::new(&features);
        let actual = projection.hash(&row).expect("row is valid");
        let expected = combine(combine(combine(0, sign_extend(category)), 1), 1);
        assert_eq!(actual, expected);

        let below = Features::new().cat("a").float(0.0);
        let folded = projection.hash(&FeatureRow::new(&below)).expect("row is valid");
        // The float split is false, the one-hot comparison is still true.
        assert_eq!(folded, combine(combine(combine(0, sign_extend(category)), 0), 1));
    }

    #[test]
    fn every_ctr_name_and_enum_value_is_resolved_or_rejected() {
        assert_eq!(CtrType::from_name("Borders"), Ok(CtrType::Borders));
        assert_eq!(CtrType::from_name("Buckets"), Ok(CtrType::Buckets));
        assert_eq!(
            CtrType::from_name("BinarizedTargetMeanValue"),
            Ok(CtrType::BinarizedTargetMeanValue)
        );
        assert_eq!(CtrType::from_name("FloatTargetMeanValue"), Ok(CtrType::FloatTargetMeanValue));
        assert_eq!(CtrType::from_name("Counter"), Ok(CtrType::Counter));
        assert_eq!(CtrType::from_name("FeatureFreq"), Ok(CtrType::FeatureFreq));
        assert_eq!(CtrType::from_name("SomethingNew"), Err(UnsupportedError::CtrType));
        assert_eq!(CtrType::from_u8(0), Ok(CtrType::Borders));
        assert_eq!(CtrType::from_u8(5), Ok(CtrType::FeatureFreq));
        assert_eq!(CtrType::from_u8(6), Err(UnsupportedError::CtrType));
    }

    #[test]
    fn a_missing_bucket_uses_the_prior() {
        let table =
            CtrTable::new(Vec::new(), CtrValues::History { counts: Vec::new(), classes: 2 }, 0)
                .expect("an empty table is valid");
        let ctr = feature(CtrType::Borders, 0);
        assert_eq!(evaluate(&ctr, &table), 0.0);
    }

    #[test]
    fn a_borders_table_uses_the_positive_class() {
        let table = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::History { counts: vec![3, 1], classes: 2 },
            0,
        )
        .expect("the table is valid");
        let ctr = feature(CtrType::Borders, 0);
        assert!(super::close(evaluate(&ctr, &table), 0.2));
    }

    #[test]
    fn a_counter_table_uses_the_stored_denominator() {
        let table = CtrTable::new(vec![(0_u64, 0_u32)], CtrValues::Count(vec![3]), 9)
            .expect("the table is valid");
        let ctr = feature(CtrType::Counter, 0);
        assert!(super::close(evaluate(&ctr, &table), 0.3));
        let empty = CtrTable::new(vec![(1_u64, 0_u32)], CtrValues::Count(vec![3]), 9)
            .expect("the table is valid");
        assert!(super::close(evaluate(&feature(CtrType::Counter, 0), &empty), 0.0));
    }

    #[test]
    fn a_mean_table_uses_sum_and_count() {
        let table = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::Mean(vec![CtrMean { sum: 3.0, count: 2 }]),
            0,
        )
        .expect("the table is valid");
        let ctr = feature(CtrType::FloatTargetMeanValue, 0);
        assert!(super::close(evaluate(&ctr, &table), 1.0));
    }

    #[test]
    fn a_buckets_table_counts_every_class_in_the_total() {
        let table = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::History { counts: vec![1, 2, 3], classes: 3 },
            0,
        )
        .expect("the table is valid");
        let ctr = feature(CtrType::Buckets, 2);
        assert!(super::close(evaluate(&ctr, &table), 3.0 / 7.0));
    }

    #[test]
    fn a_borders_table_with_three_classes_sums_above_the_border() {
        let table = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::History { counts: vec![1, 2, 3], classes: 3 },
            0,
        )
        .expect("the table is valid");
        let ctr = feature(CtrType::Borders, 1);
        assert!(super::close(evaluate(&ctr, &table), 3.0 / 7.0));
    }

    #[test]
    fn a_repeated_hash_is_rejected() {
        let result =
            CtrTable::new(vec![(7_u64, 0_u32), (7_u64, 1_u32)], CtrValues::Count(vec![1, 2]), 0);
        assert!(matches!(result, Err(FormatError::DuplicateKey)));
    }

    #[test]
    fn a_bucket_outside_the_blob_is_rejected() {
        let result = CtrTable::new(vec![(7_u64, 3_u32)], CtrValues::Count(vec![1, 2]), 0);
        assert!(matches!(result, Err(FormatError::TreeShape)));
    }

    #[test]
    fn a_negative_count_is_rejected() {
        assert!(matches!(
            CtrTable::new(vec![(7_u64, 0_u32)], CtrValues::Count(vec![-1]), 0),
            Err(FormatError::TreeShape)
        ));
        assert!(matches!(
            CtrTable::new(vec![(7_u64, 0_u32)], CtrValues::Count(vec![1]), -1),
            Err(FormatError::TreeShape)
        ));
        assert!(matches!(
            CtrTable::new(
                vec![(7_u64, 0_u32)],
                CtrValues::Mean(vec![CtrMean { sum: 1.0, count: -1 }]),
                0
            ),
            Err(FormatError::TreeShape)
        ));
    }

    #[test]
    fn a_non_finite_mean_is_rejected() {
        let result = CtrTable::new(
            vec![(7_u64, 0_u32)],
            CtrValues::Mean(vec![CtrMean { sum: f32::NAN, count: 1 }]),
            0,
        );
        assert!(matches!(result, Err(FormatError::NonFiniteValue)));
    }

    #[test]
    fn a_history_table_needs_at_least_two_whole_classes() {
        for (counts, classes) in [(vec![1_i32], 1_usize), (Vec::new(), 0), (vec![1, 2, 3], 2)] {
            let result = CtrTable::new(Vec::new(), CtrValues::History { counts, classes }, 0);
            assert!(matches!(result, Err(FormatError::TreeShape)));
        }
    }

    #[test]
    fn ctr_usage_bounds_the_target_border_by_table_type() {
        let two_classes = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::History { counts: vec![1, 2], classes: 2 },
            0,
        )
        .expect("the table is valid");
        two_classes
            .validate_usage(CtrType::Borders, 0)
            .expect("border zero exists with two classes");
        assert!(matches!(
            two_classes.validate_usage(CtrType::Borders, 1),
            Err(FormatError::TreeShape)
        ));
        two_classes
            .validate_usage(CtrType::Buckets, 1)
            .expect("bucket one exists with two classes");
        assert!(matches!(
            two_classes.validate_usage(CtrType::Buckets, 2),
            Err(FormatError::TreeShape)
        ));

        let three_classes = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::History { counts: vec![1, 2, 3], classes: 3 },
            0,
        )
        .expect("the table is valid");
        three_classes
            .validate_usage(CtrType::Borders, 1)
            .expect("border one exists with three classes");
        assert!(matches!(
            three_classes.validate_usage(CtrType::Borders, 2),
            Err(FormatError::TreeShape)
        ));
        three_classes
            .validate_usage(CtrType::Buckets, 2)
            .expect("bucket two exists with three classes");

        let count = CtrTable::new(vec![(0_u64, 0_u32)], CtrValues::Count(vec![1]), 0)
            .expect("the table is valid");
        count.validate_usage(CtrType::Counter, 0).expect("counter has no border");
        assert!(matches!(count.validate_usage(CtrType::Borders, 0), Err(FormatError::TreeShape)));
    }
}
