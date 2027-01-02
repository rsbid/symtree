//! A pre-binarized single-row kernel for models whose splits are float,
//! one-hot, CTR or estimated (text) conditions.
//!
//! The generic kernel evaluates every split against the typed row on every
//! tree. A model can reuse the same float borders and estimated, category or
//! CTR values across trees, so this kernel resolves each distinct input once
//! per row: float features become bin indices, category hashes and CTR values
//! are read once, the conditions are evaluated kind by kind into one byte per
//! split, and the tree loop only reads those bytes. Models that do not fit the stack
//! scratch or reference a CTR the CTR kernel could not cache fall back to the
//! generic path.

use crate::ctr::{CtrKernel, CtrScratch};
use crate::error::{Error, FormatError, ShapeError};
use crate::model::{FeatureMap, Leaves, Split, TreeLayout};
use crate::row::Row;
use crate::types::{FeatureIndex, FeatureKind, NanMode, narrow_to_f32};

/// Float features a single-row call binarizes without allocating.
pub(crate) const STACK_FLOAT_SLOTS: usize = 32;

/// Category hashes a single-row call precomputes without allocating.
pub(crate) const STACK_CAT_SLOTS: usize = 16;

/// Split conditions a single-row call evaluates into the stack bit buffer.
pub(crate) const STACK_PREDICATES: usize = 256;

/// One split in the compact tree plan: the value it reads, what it is compared
/// with, and the byte of the row's bits it writes.
#[derive(Debug, Clone, Copy)]
struct Condition<Slot, Limit> {
    slot: Slot,
    bit: u8,
    limit: Limit,
}

/// The splits of every tree by their kind.
///
/// A row evaluates one kind after another. In the order of the trees the kind
/// of the next split is a jump the processor often guesses wrong, and how often
/// depended on where the code lay.
#[derive(Debug, Clone)]
struct Conditions {
    floats: Vec<Condition<u8, u32>>,
    one_hot: Vec<Condition<u8, u32>>,
    ctrs: Vec<Condition<u8, f32>>,
    estimated: Vec<Condition<u32, f32>>,
}

/// The row values a [`FeatureKernel`] reads besides its own scratch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FeatureInputs<'row> {
    pub(crate) estimated: &'row [f32],
    pub(crate) ctr: Option<&'row CtrScratch>,
}

/// The key of a float slot: the flat feature and its `NaN` treatment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FloatKey {
    flat: usize,
    mode: u8,
}

const fn mode_code(mode: NanMode) -> u8 {
    match mode {
        NanMode::Min => 0,
        NanMode::Max => 1,
        NanMode::Forbidden => 2,
    }
}

const fn mode_from_code(code: u8) -> Result<NanMode, FormatError> {
    match code {
        0 => Ok(NanMode::Min),
        1 => Ok(NanMode::Max),
        2 => Ok(NanMode::Forbidden),
        _ => Err(FormatError::TreeShape),
    }
}

/// A single-row kernel over float, one-hot and estimated splits.
#[derive(Debug, Clone)]
pub(crate) struct FeatureKernel {
    float_flats: Vec<usize>,
    float_modes: Vec<NanMode>,
    float_borders: Vec<Vec<f32>>,
    cat_slots: Vec<FeatureIndex>,
    conditions: Conditions,
    tree_offsets: Vec<usize>,
}

/// The row-local arrays of one feature-kernel evaluation.
#[derive(Debug)]
pub(crate) struct FeatureScratch {
    float_bins: [u32; STACK_FLOAT_SLOTS],
    cat_hashes: [u32; STACK_CAT_SLOTS],
    bits: [u8; STACK_PREDICATES],
}

impl Default for FeatureScratch {
    fn default() -> Self {
        Self {
            float_bins: [0_u32; STACK_FLOAT_SLOTS],
            cat_hashes: [0_u32; STACK_CAT_SLOTS],
            bits: [0_u8; STACK_PREDICATES],
        }
    }
}

/// The scanning state of [`FeatureKernel::new`].
struct Builder<'model> {
    features: &'model FeatureMap,
    estimated: &'model [usize],
    ctr: Option<&'model CtrKernel>,
    float_keys: Vec<FloatKey>,
    float_borders: Vec<Vec<f32>>,
    cat_slots: Vec<usize>,
    conditions: Conditions,
    tree_offsets: Vec<usize>,
}

impl<'model> Builder<'model> {
    const fn new(
        features: &'model FeatureMap,
        estimated: &'model [usize],
        ctr: Option<&'model CtrKernel>,
    ) -> Self {
        Self {
            features,
            estimated,
            ctr,
            float_keys: Vec::new(),
            float_borders: Vec::new(),
            cat_slots: Vec::new(),
            conditions: Conditions {
                floats: Vec::new(),
                one_hot: Vec::new(),
                ctrs: Vec::new(),
                estimated: Vec::new(),
            },
            tree_offsets: Vec::new(),
        }
    }

    fn finish(self) -> Result<FeatureKernel, Error> {
        let float_flats = self.float_keys.iter().map(|key| key.flat).collect::<Vec<_>>();
        let float_modes = self
            .float_keys
            .iter()
            .map(|key| mode_from_code(key.mode))
            .collect::<Result<Vec<_>, _>>()?;
        let cat_slots = self
            .cat_slots
            .iter()
            .map(|flat| FeatureIndex::new(*flat))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(FeatureKernel {
            float_flats,
            float_modes,
            float_borders: self.float_borders,
            cat_slots,
            conditions: self.conditions,
            tree_offsets: self.tree_offsets,
        })
    }
}

impl Conditions {
    /// Write one byte per split.
    fn evaluate(
        &self,
        inputs: FeatureInputs<'_>,
        scratch: &mut FeatureScratch,
    ) -> Result<(), FormatError> {
        let FeatureScratch { float_bins, cat_hashes, bits } = scratch;
        for Condition { slot, bit, limit } in &self.floats {
            let bin = *float_bins.get(usize::from(*slot)).ok_or(FormatError::TreeShape)?;
            *bits.get_mut(usize::from(*bit)).ok_or(FormatError::TreeShape)? =
                u8::from(bin > *limit);
        }
        for Condition { slot, bit, limit } in &self.one_hot {
            let hash = *cat_hashes.get(usize::from(*slot)).ok_or(FormatError::TreeShape)?;
            *bits.get_mut(usize::from(*bit)).ok_or(FormatError::TreeShape)? =
                u8::from(hash == *limit);
        }
        for Condition { slot, bit, limit } in &self.ctrs {
            let ctr = inputs.ctr.ok_or(FormatError::TreeShape)?;
            let value = ctr.value(usize::from(*slot)).ok_or(FormatError::TreeShape)?;
            *bits.get_mut(usize::from(*bit)).ok_or(FormatError::TreeShape)? =
                u8::from(value > *limit);
        }
        for Condition { slot, bit, limit } in &self.estimated {
            let index = usize::try_from(*slot).map_err(|_error| FormatError::TreeShape)?;
            let value = *inputs.estimated.get(index).ok_or(FormatError::TreeShape)?;
            *bits.get_mut(usize::from(*bit)).ok_or(FormatError::TreeShape)? =
                u8::from(value > *limit);
        }
        Ok(())
    }
}

impl FeatureKernel {
    /// Build the kernel when every split is float, one-hot, CTR or estimated
    /// and the plan fits the stack scratch. Unsupported or oversized plans
    /// return `None` and keep the generic path.
    pub(crate) fn new(
        trees: &[TreeLayout],
        features: &FeatureMap,
        estimated: &[usize],
        ctr: Option<&CtrKernel>,
    ) -> Result<Option<Self>, Error> {
        if trees.iter().map(|tree| tree.splits().len()).sum::<usize>() > STACK_PREDICATES {
            return Ok(None);
        }
        let mut builder = Builder::new(features, estimated, ctr);
        builder.tree_offsets.push(0);
        let Some(has_non_float) = collect_keys(&mut builder, trees) else {
            return Ok(None);
        };
        if !has_non_float {
            return Ok(None);
        }
        builder.float_keys.sort_unstable();
        builder.float_keys.dedup();
        builder.cat_slots.sort_unstable();
        builder.cat_slots.dedup();
        if builder.float_keys.len() > STACK_FLOAT_SLOTS || builder.cat_slots.len() > STACK_CAT_SLOTS
        {
            return Ok(None);
        }
        builder.float_borders = vec![Vec::new(); builder.float_keys.len()];
        fill_borders(&mut builder, trees)?;
        for borders in &mut builder.float_borders {
            borders.sort_by(f32::total_cmp);
            borders.dedup_by(|left, right| left.to_bits() == right.to_bits());
        }
        let mut position = 0_usize;
        for tree in trees {
            for split in tree.splits() {
                let bit = u8::try_from(position).map_err(|_error| FormatError::LimitExceeded)?;
                add_condition(&mut builder, *split, bit)?;
                position += 1;
            }
            builder.tree_offsets.push(position);
        }
        builder.finish().map(Some)
    }

    /// Resolve the row values and evaluate every split condition into bits.
    pub(crate) fn prepare(
        &self,
        row: &impl Row,
        inputs: FeatureInputs<'_>,
        scratch: &mut FeatureScratch,
    ) -> Result<(), Error> {
        for (slot, flat) in self.float_flats.iter().enumerate() {
            let feature = FeatureIndex::new(*flat)?;
            let value = row.float(feature)?;
            let bin = binarize(value, self.float_modes.get(slot), self.float_borders.get(slot))?;
            *scratch.float_bins.get_mut(slot).ok_or(FormatError::TreeShape)? = bin;
        }
        for (slot, feature) in self.cat_slots.iter().enumerate() {
            let hash = row.category(*feature)?;
            *scratch.cat_hashes.get_mut(slot).ok_or(FormatError::TreeShape)? = hash;
        }
        self.conditions.evaluate(inputs, scratch).map_err(Error::from)
    }

    /// Sum the scalar leaf of every tree from the prepared bit buffer.
    pub(crate) fn sum(&self, scratch: &FeatureScratch, leaves: Leaves<'_>) -> Result<f64, Error> {
        let tree_count = self.tree_count()?;
        if tree_count != leaves.tree_count() {
            return Err(FormatError::TreeShape.into());
        }
        let mut raw = 0.0_f64;
        for tree in 0..tree_count {
            let index = self.leaf_index(tree, scratch)?;
            let tree_leaves = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
            raw += *tree_leaves.get(index).ok_or(FormatError::TreeShape)?;
        }
        Ok(raw)
    }

    /// Add every tree's leaf block into the per-output vector.
    pub(crate) fn sum_vector(
        &self,
        scratch: &FeatureScratch,
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        let tree_count = self.tree_count()?;
        if tree_count != leaves.tree_count() || output.is_empty() {
            return Err(FormatError::TreeShape.into());
        }
        let dimension = output.len();
        for tree in 0..tree_count {
            let index = self.leaf_index(tree, scratch)?;
            let start = index.checked_mul(dimension).ok_or(FormatError::TreeShape)?;
            let end = start.checked_add(dimension).ok_or(FormatError::TreeShape)?;
            let tree_leaves = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
            let block = tree_leaves.get(start..end).ok_or(FormatError::TreeShape)?;
            for (slot, value) in output.iter_mut().zip(block) {
                *slot += *value;
            }
        }
        Ok(())
    }

    fn tree_count(&self) -> Result<usize, FormatError> {
        self.tree_offsets.len().checked_sub(1).ok_or(FormatError::TreeShape)
    }

    fn leaf_index(&self, tree: usize, scratch: &FeatureScratch) -> Result<usize, Error> {
        let start = *self.tree_offsets.get(tree).ok_or(FormatError::TreeShape)?;
        let next = tree.checked_add(1).ok_or(FormatError::TreeShape)?;
        let end = *self.tree_offsets.get(next).ok_or(FormatError::TreeShape)?;
        let bits = scratch.bits.get(start..end).ok_or(FormatError::TreeShape)?;
        let mut index = 0_usize;
        for (position, bit) in bits.iter().enumerate() {
            index |= usize::from(*bit) << position;
        }
        Ok(index)
    }
}

/// Collect the used float and category keys; return whether a non-float split
/// exists so a pure float model keeps its own kernel.
fn collect_keys(builder: &mut Builder<'_>, trees: &[TreeLayout]) -> Option<bool> {
    let mut has_non_float = false;
    for tree in trees {
        for split in tree.splits() {
            match *split {
                Split::Float { feature, nan_mode, .. } => {
                    let key = FloatKey { flat: feature.get(), mode: mode_code(nan_mode) };
                    verify_float(builder.features, key.flat)?;
                    builder.float_keys.push(key);
                }
                Split::OneHot { feature, .. } => {
                    has_non_float = true;
                    verify_category(builder.features, feature.get())?;
                    builder.cat_slots.push(feature.get());
                }
                Split::Estimated { feature, .. } => {
                    has_non_float = true;
                    verify_estimated(builder.estimated, feature)?;
                }
                Split::Ctr { feature, .. } => {
                    has_non_float = true;
                    verify_ctr(builder.ctr, feature)?;
                }
            }
        }
    }
    Some(has_non_float)
}

fn verify_ctr(ctr: Option<&CtrKernel>, feature: u32) -> Option<()> {
    let index = usize::try_from(feature).ok()?;
    let _slot = ctr?.slot(index)?;
    Some(())
}

fn verify_estimated(estimated: &[usize], feature: u32) -> Option<()> {
    let index = usize::try_from(feature).ok()?;
    let _slot = estimated.get(index)?;
    Some(())
}

fn verify_float(features: &FeatureMap, flat: usize) -> Option<()> {
    match features.kinds().get(flat) {
        Some(FeatureKind::Float(_)) => Some(()),
        _ => None,
    }
}

fn verify_category(features: &FeatureMap, flat: usize) -> Option<()> {
    match features.kinds().get(flat) {
        Some(FeatureKind::Category) => Some(()),
        _ => None,
    }
}

fn fill_borders(builder: &mut Builder<'_>, trees: &[TreeLayout]) -> Result<(), Error> {
    for tree in trees {
        for split in tree.splits() {
            let Split::Float { feature, border, nan_mode } = *split else {
                continue;
            };
            let key = FloatKey { flat: feature.get(), mode: mode_code(nan_mode) };
            let slot =
                builder.float_keys.binary_search(&key).map_err(|_error| FormatError::TreeShape)?;
            let target = builder.float_borders.get_mut(slot).ok_or(FormatError::TreeShape)?;
            target.push(border.get());
        }
    }
    Ok(())
}

fn add_condition(builder: &mut Builder<'_>, split: Split, bit: u8) -> Result<(), Error> {
    let narrow = |slot: usize| u8::try_from(slot).map_err(|_error| FormatError::LimitExceeded);
    match split {
        Split::Float { feature, border, nan_mode } => {
            let key = FloatKey { flat: feature.get(), mode: mode_code(nan_mode) };
            let slot =
                builder.float_keys.binary_search(&key).map_err(|_error| FormatError::TreeShape)?;
            let borders = builder.float_borders.get(slot).ok_or(FormatError::TreeShape)?;
            let threshold = borders
                .binary_search_by(|probe| probe.total_cmp(&border.get()))
                .map_err(|_error| FormatError::TreeShape)?;
            let limit = u32::try_from(threshold).map_err(|_error| FormatError::LimitExceeded)?;
            builder.conditions.floats.push(Condition { slot: narrow(slot)?, bit, limit });
        }
        Split::OneHot { feature, value } => {
            let slot = builder
                .cat_slots
                .binary_search(&feature.get())
                .map_err(|_error| FormatError::TreeShape)?;
            builder.conditions.one_hot.push(Condition { slot: narrow(slot)?, bit, limit: value });
        }
        Split::Estimated { feature, border } => {
            let index = usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?;
            let slot = *builder.estimated.get(index).ok_or(FormatError::TreeShape)?;
            let slot = u32::try_from(slot).map_err(|_error| FormatError::LimitExceeded)?;
            builder.conditions.estimated.push(Condition { slot, bit, limit: border.get() });
        }
        Split::Ctr { feature, border } => {
            let index = usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?;
            let ctr = builder.ctr.ok_or(FormatError::TreeShape)?;
            let slot = ctr.slot(index).ok_or(FormatError::TreeShape)?;
            builder.conditions.ctrs.push(Condition { slot, bit, limit: border.get() });
        }
    }
    Ok(())
}

fn binarize(value: f64, mode: Option<&NanMode>, borders: Option<&Vec<f32>>) -> Result<u32, Error> {
    let mode = *mode.ok_or(FormatError::TreeShape)?;
    let borders = borders.ok_or(FormatError::TreeShape)?;
    let below = if value.is_nan() {
        match mode {
            NanMode::Min => 0,
            NanMode::Max => borders.len(),
            NanMode::Forbidden => return Err(ShapeError::NanForbidden.into()),
        }
    } else {
        let narrowed = narrow_to_f32(value);
        borders.partition_point(|border| *border < narrowed)
    };
    u32::try_from(below).map_err(|_error| FormatError::LimitExceeded.into())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use std::path::PathBuf;

    use super::FeatureKernel;
    use crate::features::Features;
    use crate::hash::category_hash;
    use crate::loss::Loss;
    use crate::model::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
    use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

    const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1");

    fn border(value: f64) -> Border {
        Border::new(value).expect("test borders are finite")
    }

    fn feature(value: usize) -> FeatureIndex {
        FeatureIndex::new(value).expect("test feature indices are in range")
    }

    fn mixed_model(trees: Vec<ObliviousTree>, kinds: Vec<(FeatureKind, Option<String>)>) -> Model {
        Model::new(ModelParts {
            trees,
            features: FeatureMap::new(kinds),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    fn parse_row(line: &str, kinds: &[FeatureKind]) -> Features {
        let mut row = Features::new();
        for (field, kind) in line.split('\t').zip(kinds) {
            row = match kind {
                FeatureKind::Float(_) => row.float(field.parse().expect("field is a float")),
                FeatureKind::Category => row.cat(field),
                FeatureKind::Text => row.text(field),
            };
        }
        row
    }

    fn load_rows(directory: &std::path::Path, model: &Model) -> Vec<Features> {
        let kinds = model.features().kinds().to_vec();
        std::fs::read_to_string(directory.join("rows.tsv"))
            .expect("rows are readable")
            .lines()
            .map(|line| parse_row(line, &kinds))
            .collect()
    }

    #[test]
    fn the_feature_kernel_matches_the_generic_path_bit_for_bit() {
        for case in [
            "named-features",
            "cat-onehot",
            "cat-ctr",
            "cat-combo-ctr",
            "cat-ctr-mean",
            "cat-ctr-buckets",
            "cat-mixed",
            "cat-regression",
            "cat-only",
            "text-bow",
        ] {
            let directory = PathBuf::from(FIXTURE_DIR).join(case);
            let model = Model::from_path(directory.join("model.cbm")).expect("corpus model loads");
            assert!(model.feature_kernel.is_some(), "{case} should build the feature kernel");
            let mut feature_model = model.clone();
            feature_model.quantized_row = None;
            let rows = load_rows(&directory, &model);
            let fast = rows
                .iter()
                .map(|row| feature_model.predict_features(row).expect("fast score").to_bits())
                .collect::<Vec<_>>();
            let quantized: Vec<_> = rows
                .iter()
                .map(|row| model.predict_features(row).expect("model score").to_bits())
                .collect();
            assert_eq!(fast, quantized, "{case} quantized and feature kernels diverged");
            let mut generic = feature_model;
            generic.feature_kernel = None;
            generic.ctr_kernel = None;
            for (row, expected) in rows.iter().zip(fast) {
                assert_eq!(
                    generic.predict_features(row).expect("generic score").to_bits(),
                    expected,
                    "{case} diverged from the independent generic CTR path"
                );
            }
        }
    }

    #[test]
    fn the_vector_feature_kernel_matches_leaf_order_and_the_generic_path() {
        let split_float = Split::float(feature(0), border(0.5), NanMode::Min);
        let split_cat = Split::one_hot(feature(1), category_hash("a"));
        let leaves = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let tree = ObliviousTree::with_dimension(vec![split_float, split_cat], leaves, 3)
            .expect("the vector tree is valid");
        let model = Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![
                (FeatureKind::Float(NanMode::Min), None),
                (FeatureKind::Category, None),
            ]),
            scale_and_bias: ScaleAndBias::with_bias(2.0, vec![0.5, -0.5, 1.0])
                .expect("scale and bias are finite"),
            loss: Loss::MultiClassOneVsAll,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("the model is valid");
        assert!(model.feature_kernel.is_some(), "a mixed vector model builds the kernel");
        let mut feature_model = model;
        feature_model.quantized_row = None;
        let row = Features::new().float(1.0).cat("a");
        let fast = feature_model.verdict_vector_features(&row).expect("the row is valid");
        assert_eq!(fast.raw(), &[20.5, 21.5, 25.0], "leaf order and scale/bias are pinned");
        let probability = fast.probability().expect("one-vs-all has a probability");
        for (raw, value) in fast.raw().iter().zip(probability) {
            assert_eq!(
                value.to_bits(),
                crate::loss::sigmoid(*raw).to_bits(),
                "one-vs-all probability differs"
            );
        }
        let mut generic = feature_model;
        generic.feature_kernel = None;
        generic.ctr_kernel = None;
        let expected = generic.verdict_vector_features(&row).expect("the generic row is valid");
        assert_eq!(
            fast.raw().iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            expected.raw().iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            "the vector feature kernel changed the raw values"
        );
        assert_eq!(
            probability.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            expected
                .probability()
                .expect("the generic path has a probability")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "the vector feature kernel changed the probabilities"
        );
    }

    #[test]
    fn category_slots_fall_back_above_the_stack_limit() {
        let value = category_hash("x");
        let build = |count: usize| {
            let kinds = vec![(FeatureKind::Category, None); count];
            let trees = (0..count)
                .map(|index| {
                    ObliviousTree::new(vec![Split::one_hot(feature(index), value)], vec![0.0, 1.0])
                        .expect("the tree is valid")
                })
                .collect();
            mixed_model(trees, kinds)
        };
        let mut row = Features::new();
        for _ in 0..16 {
            row = row.cat("x");
        }
        let mut at_limit = build(16);
        at_limit.quantized_row = None;
        assert!(at_limit.feature_kernel.is_some(), "sixteen categories fit the stack");
        assert_eq!(
            at_limit.predict_features(&row).expect("the row is valid").to_bits(),
            16.0_f64.to_bits(),
            "sixteen category slots are all read"
        );
        let mut wide_row = Features::new();
        for _ in 0..17 {
            wide_row = wide_row.cat("x");
        }
        let mut over = build(17);
        over.quantized_row = None;
        assert!(over.feature_kernel.is_none(), "seventeen categories fall back");
        assert_eq!(
            over.predict_features(&wide_row).expect("the row is valid").to_bits(),
            17.0_f64.to_bits(),
            "the fallback reads all category slots"
        );
    }

    #[test]
    fn more_than_the_stack_float_slots_falls_back() {
        let mut kinds = vec![(FeatureKind::Category, None)];
        for _index in 1..=33_usize {
            kinds.push((FeatureKind::Float(NanMode::Min), None));
        }
        let mut trees = vec![
            ObliviousTree::new(vec![Split::one_hot(feature(0), 7)], vec![1.0, 2.0])
                .expect("tree is valid"),
        ];
        for index in 1..=33_usize {
            trees.push(
                ObliviousTree::new(
                    vec![Split::float(feature(index), border(0.5), NanMode::Min)],
                    vec![0.0, 1.0],
                )
                .expect("tree is valid"),
            );
        }
        let mut model = mixed_model(trees, kinds);
        assert!(model.feature_kernel.is_none());
        model.quantized_row = None;
        let mut row = Features::new().cat("x");
        for _index in 1..=33_usize {
            row = row.float(1.0);
        }
        let score = model.predict_features(&row).expect("fallback scores");
        assert!(score.is_finite());
    }

    #[test]
    fn more_than_the_stack_predicates_falls_back() {
        let kinds = vec![(FeatureKind::Float(NanMode::Min), None), (FeatureKind::Category, None)];
        let mut trees = vec![
            ObliviousTree::new(vec![Split::one_hot(feature(1), 7)], vec![1.0, 2.0])
                .expect("tree is valid"),
        ];
        for _tree in 0..256_usize {
            trees.push(
                ObliviousTree::new(
                    vec![Split::float(feature(0), border(0.5), NanMode::Min)],
                    vec![0.0, 1.0],
                )
                .expect("tree is valid"),
            );
        }
        let row = Features::new().float(1.0).cat("x");
        let at_limit = mixed_model(trees.iter().take(256).cloned().collect(), kinds.clone());
        assert!(at_limit.feature_kernel.is_some(), "256 splits fit the stack");
        let fits = at_limit.predict_features(&row).expect("the row is valid");
        assert_eq!(fits.to_bits(), 256.0_f64.to_bits(), "every split is read");

        let mut model = mixed_model(trees, kinds);
        assert!(model.feature_kernel.is_none());
        model.quantized_row = None;
        let score = model.predict_features(&row).expect("fallback scores");
        assert_eq!(score.to_bits(), 257.0_f64.to_bits(), "the fallback reads them too");
    }

    #[test]
    fn a_pure_float_model_keeps_the_float_kernel() {
        let model =
            Model::from_path(format!("{FIXTURE_DIR}/float-deep/model.cbm")).expect("float model");
        assert!(
            FeatureKernel::new(&[], &FeatureMap::new(Vec::new()), &[], None)
                .expect("empty plan builds")
                .is_none()
        );
        assert!(model.feature_kernel.is_none());
    }
}
