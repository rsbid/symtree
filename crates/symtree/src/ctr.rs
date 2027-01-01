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

use crate::error::{Error, FormatError, ShapeError, UnsupportedError};
use crate::hash::{combine, sign_extend};
use crate::model::{Model, Split, TreeLayout};
use crate::row::Row;
use crate::types::{Border, FeatureIndex, NanMode, narrow_to_f32};

/// Used CTR features a single-row call precomputes without allocating.
///
/// A larger model keeps the per-split evaluation, which repeats a lookup for
/// every tree that shares the feature instead of allocating a row scratch.
pub(crate) const STACK_CTR: usize = 12;

/// One CTR feature a tree actually uses, with the slot of its table.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UsedCtr {
    /// Index into the model's CTR feature array.
    pub(crate) feature: usize,
    /// Index into the grouped table array.
    pub(crate) table: usize,
}

/// One projection slot per distinct projection, one table slot per table.
pub(crate) struct CtrGroups {
    /// A representative feature index for each distinct projection.
    pub(crate) projections: Vec<usize>,
    /// `(model table index, projection slot)` for each distinct table.
    pub(crate) tables: Vec<(usize, usize)>,
    /// Every used CTR feature with its table slot.
    pub(crate) used: Vec<UsedCtr>,
}

/// A sortable identity of a projection; equal keys hash identically.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ProjectionKey {
    cats: Vec<usize>,
    floats: Vec<(usize, u32)>,
    one_hots: Vec<(usize, u32)>,
}

fn projection_key(projection: &Projection) -> ProjectionKey {
    ProjectionKey {
        cats: projection.cats.iter().map(|feature| feature.get()).collect(),
        floats: projection
            .floats
            .iter()
            .map(|split| (split.feature.get(), split.border.get().to_bits()))
            .collect(),
        one_hots: projection
            .one_hots
            .iter()
            .map(|split| (split.feature.get(), split.value))
            .collect(),
    }
}

/// Group the distinct projections and tables used by `used_features`.
///
/// The input is expected sorted and deduplicated, as produced when scanning
/// the tree splits in model order.
pub(crate) fn group_ctr(
    features: &[CtrFeature],
    used_features: &[usize],
) -> Result<CtrGroups, Error> {
    let mut entries = Vec::with_capacity(used_features.len());
    for (position, feature) in used_features.iter().enumerate() {
        let projection = &features.get(*feature).ok_or(FormatError::TreeShape)?.projection;
        entries.push((projection_key(projection), position));
    }
    entries.sort_by(|left, right| left.0.cmp(&right.0).then(left.1.cmp(&right.1)));
    let mut projections = Vec::new();
    let mut projection_of = vec![usize::MAX; used_features.len()];
    let mut previous: Option<&ProjectionKey> = None;
    for (key, position) in &entries {
        if previous != Some(key) {
            projections.push(*used_features.get(*position).ok_or(FormatError::TreeShape)?);
            previous = Some(key);
        }
        let slot = projections.len().saturating_sub(1);
        *projection_of.get_mut(*position).ok_or(FormatError::TreeShape)? = slot;
    }
    let mut table_entries = Vec::with_capacity(used_features.len());
    for (position, feature) in used_features.iter().enumerate() {
        let table = features.get(*feature).ok_or(FormatError::TreeShape)?.table;
        let projection = *projection_of.get(position).ok_or(FormatError::TreeShape)?;
        table_entries.push((table, projection, position));
    }
    table_entries.sort_unstable();
    let mut tables: Vec<(usize, usize)> = Vec::new();
    let mut table_of = vec![usize::MAX; used_features.len()];
    for (table, projection, position) in table_entries {
        let slot = match tables.last() {
            Some((known, known_projection)) if *known == table => {
                if *known_projection != projection {
                    return Err(FormatError::TreeShape.into());
                }
                tables.len().saturating_sub(1)
            }
            _ => {
                tables.push((table, projection));
                tables.len().saturating_sub(1)
            }
        };
        *table_of.get_mut(position).ok_or(FormatError::TreeShape)? = slot;
    }
    let mut used = Vec::with_capacity(used_features.len());
    for (position, feature) in used_features.iter().enumerate() {
        used.push(UsedCtr {
            feature: *feature,
            table: *table_of.get(position).ok_or(FormatError::TreeShape)?,
        });
    }
    Ok(CtrGroups { projections, tables, used })
}

/// The used CTR feature indices in ascending order.
pub(crate) fn used_ctr_features(trees: &[TreeLayout]) -> Result<Vec<usize>, Error> {
    let mut used = Vec::new();
    for tree in trees {
        for split in tree.splits() {
            if let Split::Ctr { feature, .. } = *split {
                used.push(usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?);
            }
        }
    }
    used.sort_unstable();
    used.dedup();
    Ok(used)
}

/// A single-row CTR cache: the projections and tables a model uses, grouped
/// once at load so every row hashes each projection and looks up each table
/// once instead of redoing the work for every tree split.
#[derive(Debug, Clone)]
pub(crate) struct CtrKernel {
    projections: Vec<usize>,
    tables: Vec<(usize, usize)>,
    used: Vec<UsedCtr>,
    slot_of_feature: Vec<usize>,
}

/// The row-local arrays of one CTR precomputation.
#[derive(Debug)]
pub(crate) struct CtrScratch {
    projection_hashes: [u64; STACK_CTR],
    buckets: [u32; STACK_CTR],
    values: [f32; STACK_CTR],
}

impl Default for CtrScratch {
    fn default() -> Self {
        Self {
            projection_hashes: [0_u64; STACK_CTR],
            buckets: [u32::MAX; STACK_CTR],
            values: [0.0_f32; STACK_CTR],
        }
    }
}

impl CtrScratch {
    /// The precomputed value of one used CTR slot.
    pub(crate) fn value(&self, slot: usize) -> Option<f32> {
        self.values.get(slot).copied()
    }
}

impl CtrKernel {
    /// Build the row plan when the model uses few enough CTR features to fit
    /// the stack scratch. Large models return `None` and keep the generic path.
    pub(crate) fn new(
        trees: &[TreeLayout],
        features: &[CtrFeature],
    ) -> Result<Option<Self>, Error> {
        let used_features = used_ctr_features(trees)?;
        if used_features.is_empty() || used_features.len() > STACK_CTR {
            return Ok(None);
        }
        let groups = group_ctr(features, &used_features)?;
        if groups.projections.len() > STACK_CTR || groups.tables.len() > STACK_CTR {
            return Ok(None);
        }
        let mut slot_of_feature = vec![usize::MAX; features.len()];
        for (slot, used) in groups.used.iter().enumerate() {
            let owner = slot_of_feature.get_mut(used.feature).ok_or(FormatError::TreeShape)?;
            *owner = slot;
        }
        Ok(Some(Self {
            projections: groups.projections,
            tables: groups.tables,
            used: groups.used,
            slot_of_feature,
        }))
    }

    /// Precompute every used CTR value for one row.
    pub(crate) fn prepare(
        &self,
        model: &Model,
        row: &impl Row,
        scratch: &mut CtrScratch,
    ) -> Result<(), Error> {
        for (slot, feature) in self.projections.iter().enumerate() {
            let projection = &model.ctr_feature(*feature)?.projection;
            let hash = projection.hash(row)?;
            *scratch.projection_hashes.get_mut(slot).ok_or(FormatError::TreeShape)? = hash;
        }
        for (slot, (table_index, projection)) in self.tables.iter().enumerate() {
            let hash = *scratch.projection_hashes.get(*projection).ok_or(FormatError::TreeShape)?;
            let bucket = match model.ctr_table(*table_index)?.lookup(hash) {
                Some(index) => u32::try_from(index).map_err(|_error| FormatError::LimitExceeded)?,
                None => u32::MAX,
            };
            *scratch.buckets.get_mut(slot).ok_or(FormatError::TreeShape)? = bucket;
        }
        for (slot, used) in self.used.iter().enumerate() {
            let feature = model.ctr_feature(used.feature)?;
            let raw = *scratch.buckets.get(used.table).ok_or(FormatError::TreeShape)?;
            let bucket = match raw {
                u32::MAX => None,
                value => Some(usize::try_from(value).map_err(|_error| FormatError::LimitExceeded)?),
            };
            let value = model.ctr_table(feature.table)?.value(feature, bucket);
            *scratch.values.get_mut(slot).ok_or(FormatError::TreeShape)? = value;
        }
        Ok(())
    }

    /// The precomputed value of a used CTR feature, if it has a slot.
    pub(crate) fn value(&self, feature: usize, scratch: &CtrScratch) -> Option<f32> {
        let slot = *self.slot_of_feature.get(feature)?;
        if slot == usize::MAX {
            return None;
        }
        scratch.values.get(slot).copied()
    }

    /// The used-slot index of a CTR feature, if it has one that fits `u8`.
    pub(crate) fn slot(&self, feature: usize) -> Option<u8> {
        let slot = *self.slot_of_feature.get(feature)?;
        (slot != usize::MAX).then(|| u8::try_from(slot).ok()).flatten()
    }
}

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

/// Smallest table that gets a high-hash-bit prefix index.
const PREFIX_MIN_ENTRIES: usize = 4096;

/// Largest number of prefix bins; 21 bits is `8 MiB` of `u32` offsets.
const PREFIX_MAX_BITS: u32 = 21;

/// Target average entries per prefix bin.
const PREFIX_ENTRIES_PER_BIN: usize = 4;

/// Ranges of the sorted entries selected by the high bits of a hash.
///
/// A binary search over a multi-million-entry table follows a different cache
/// line at almost every step. The prefix narrows it to a few entries first.
#[derive(Debug, Clone, PartialEq)]
struct PrefixIndex {
    /// `offsets[bin]..offsets[bin + 1]` is the sorted range for that bin.
    offsets: Vec<u32>,
    /// Number of hash bits dropped to obtain the bin.
    shift: u32,
}

impl PrefixIndex {
    /// Build an index, or return `None` when the table is small enough or
    /// cannot address every entry with `u32`.
    fn build(entries: &[(u64, u32)]) -> Option<Self> {
        if entries.len() < PREFIX_MIN_ENTRIES || u32::try_from(entries.len()).is_err() {
            return None;
        }
        let target = entries.len() / PREFIX_ENTRIES_PER_BIN;
        let bits = usize::BITS
            .saturating_sub(1)
            .saturating_sub(target.leading_zeros())
            .min(PREFIX_MAX_BITS);
        let shift = 64_u32.checked_sub(bits)?;
        let bin_count = 1_usize.checked_shl(bits)?;
        let offset_count = bin_count.checked_add(1)?;
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(offset_count).ok()?;
        offsets.resize(offset_count, 0_u32);
        for (hash, _bucket) in entries {
            let bin = usize::try_from(*hash >> shift).ok()?.checked_add(1)?;
            let slot = offsets.get_mut(bin)?;
            *slot = slot.checked_add(1)?;
        }
        let mut total = 0_u32;
        for slot in &mut offsets {
            total = total.checked_add(*slot)?;
            *slot = total;
        }
        Some(Self { offsets, shift })
    }

    /// Narrow `entries` to the bin that can contain `hash`.
    fn range<'entries>(
        &self,
        hash: u64,
        entries: &'entries [(u64, u32)],
    ) -> Option<&'entries [(u64, u32)]> {
        let bin = usize::try_from(hash >> self.shift).ok()?;
        let first_bin = usize::try_from(*self.offsets.get(bin)?).ok()?;
        let next_bin = bin.checked_add(1)?;
        let last_bin = usize::try_from(*self.offsets.get(next_bin)?).ok()?;
        entries.get(first_bin..last_bin)
    }
}

/// One CTR lookup table: sorted `(hash, bucket)` pairs and the bucket blob.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CtrTable {
    entries: Vec<(u64, u32)>,
    prefix: Option<PrefixIndex>,
    values: CtrValues,
    counter_denominator: i32,
}

impl CtrTable {
    /// The number of buckets the hashes lead to.
    pub(crate) fn buckets(&self) -> usize {
        self.values.buckets()
    }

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
        let prefix = PrefixIndex::build(&entries);
        Ok(Self { entries, prefix, values, counter_denominator })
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
        let entries = match &self.prefix {
            Some(prefix) => prefix.range(hash, &self.entries)?,
            None => self.entries.as_slice(),
        };
        let position = entries.binary_search_by_key(&hash, |(stored, _)| *stored).ok()?;
        let (_hash, index) = entries.get(position)?;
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
                calc(0.0_f32, count_to_f32(self.counter_denominator))
            } else {
                calc(0.0_f32, 0.0_f32)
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
        CtrFeature, CtrMean, CtrTable, CtrType, CtrValues, FloatSplit, OneHotSplit, PrefixIndex,
        Projection,
    };
    use crate::error::{FormatError, UnsupportedError};
    use crate::features::Features;
    use crate::hash::{category_hash, combine, sign_extend};
    use crate::model::Model;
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
    fn the_ctr_kernel_fits_the_stack_scratch_and_falls_back() {
        use crate::model::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
        use crate::types::FeatureKind;
        let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/cat-ctr/model.cbm");
        let mut model = Model::from_path(fixture).expect("corpus model loads");
        model.quantized_row = None;
        assert!(model.ctr_kernel.is_some(), "a small CTR model fits the stack scratch");
        let table = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::History { counts: vec![1, 3], classes: 2 },
            0,
        )
        .expect("the table is valid");
        let build = |count: usize| {
            let trees = (0..count)
                .map(|index| {
                    let feature =
                        u32::try_from(index).expect("the test count fits the CTR feature id");
                    ObliviousTree::new(
                        vec![Split::ctr(feature, Border::new(0.5).expect("border"))],
                        vec![1.0, 2.0],
                    )
                    .expect("tree is valid")
                })
                .collect();
            let features = vec![feature(CtrType::Borders, 0); count];
            Model::new(ModelParts {
                trees,
                features: FeatureMap::new(vec![(FeatureKind::Category, None)]),
                scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
                loss: crate::loss::Loss::Rmse,
                ctr_features: features,
                ctr_tables: vec![table.clone()],
                estimated: Vec::new(),
                text: None,
            })
            .expect("the model is valid")
        };
        let row = Features::new().cat("row");
        let mut small = build(12);
        small.quantized_row = None;
        assert!(small.ctr_kernel.is_some(), "twelve used CTRs fit the stack scratch");
        let fast = small.predict_features(&row).expect("the row is valid");
        assert_eq!(fast.to_bits(), 24.0_f64.to_bits(), "twelve CTRs select the right leaves");
        small.feature_kernel = None;
        small.ctr_kernel = None;
        let generic = small.predict_features(&row).expect("the generic row is valid");
        assert_eq!(
            generic.to_bits(),
            fast.to_bits(),
            "the stack CTR kernel changed the prediction"
        );
        let mut large = build(13);
        assert!(large.ctr_kernel.is_none(), "thirteen used CTRs exceed the stack scratch");
        assert!(large.quantized_row.is_some(), "thirteen used CTRs fit the quantized row");
        let quantized = large.predict_features(&row).expect("the quantized row is valid");
        assert_eq!(quantized.to_bits(), 26.0_f64.to_bits(), "quantized selects every leaf");
        large.quantized_row = None;
        let fallback = large.predict_features(&row).expect("the fallback row is valid");
        assert_eq!(fallback.to_bits(), 26.0_f64.to_bits(), "the fallback selects every leaf");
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
    fn a_large_table_looks_up_through_the_prefix_index() {
        let count = 10_000_usize;
        let mix = |mut x: u64| {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        let entries: Vec<(u64, u32)> = (0..count)
            .map(|index| {
                let index = u64::try_from(index).expect("index fits u64");
                let bucket = u32::try_from(index).expect("bucket index fits u32");
                (mix(index), bucket)
            })
            .collect();
        let table = CtrTable::new(entries.clone(), CtrValues::Count(vec![1_i32; count]), 0)
            .expect("the table is valid");
        let prefix = table.prefix.as_ref().expect("a large table gets a prefix index");
        for (hash, bucket) in &entries {
            let narrowed = prefix.range(*hash, &table.entries).expect("the bin exists");
            assert!(
                narrowed.len() < table.entries.len(),
                "the prefix index must narrow the range it searches"
            );
            let expected = usize::try_from(*bucket).expect("bucket index fits usize");
            assert_eq!(table.lookup(*hash), Some(expected));
        }
        for index in 0..count {
            let index = u64::try_from(index).expect("index fits u64");
            let missing = mix(index.wrapping_add(1_000_000));
            assert_eq!(table.lookup(missing), None);
        }
    }

    #[test]
    fn lookup_is_confined_to_the_prefix_range() {
        let mut entries: Vec<(u64, u32)> =
            (0..4_096_u32).map(|index| (u64::from(index) << 1, index)).collect();
        let prefix = PrefixIndex::build(&entries).expect("a 4096-entry table gets a prefix index");
        let extra = (1_u64 << 63, 4_096_u32);
        entries.push(extra);
        let table = CtrTable {
            entries,
            prefix: Some(prefix),
            values: CtrValues::Count(vec![1_i32; 4_097]),
            counter_denominator: 0,
        };
        assert_eq!(
            table.lookup(extra.0),
            None,
            "lookup must search the prefix range, not the whole table"
        );
    }

    #[test]
    fn the_large_corpus_table_uses_the_prefix_index() {
        let fixture =
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/cat-ctr-prefix/model.cbm");
        let model = Model::from_path(fixture).expect("corpus model loads");
        let indexed = model.ctr_features().iter().any(|feature| {
            model.ctr_table(feature.table).is_ok_and(|table| table.prefix.is_some())
        });
        assert!(indexed, "the cat-ctr-prefix golden case must exercise the prefix index");
    }

    #[test]
    fn a_small_table_looks_up_without_a_prefix_index() {
        let table = CtrTable::new(vec![(7_u64, 0_u32)], CtrValues::Count(vec![1]), 0)
            .expect("the table is valid");
        assert!(table.prefix.is_none());
        assert_eq!(table.lookup(7), Some(0));
        assert_eq!(table.lookup(8), None);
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
