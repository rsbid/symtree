//! A compact block kernel for float-only models.
//!
//! The generic batch plan turns every distinct split condition into a
//! predicate column, one byte per row and predicate. A float-only model can be
//! represented more compactly: every used float feature is binarized once per
//! row into a byte, and a tree split is just a compare of that feature bin
//! against the split's threshold. The bin matrix has one column per feature
//! instead of one column per predicate, and leaf indexes need at most eight
//! bits because the kernel only handles trees up to depth eight.
//!
//! Rows are scored in small blocks so the bin columns, indexes and row sums
//! stay in cache. Within a block the loop is still tree outside, rows inside:
//! every row visits the trees in model order and accumulates the same `f64`
//! leaves in the same order as the single-row kernel.

use crate::error::{Error, FormatError, ShapeError};
use crate::model::{Model, Split};
use crate::types::{FeatureIndex, NanMode, narrow_to_f32};

/// Rows per block. The bin matrix of a block is `slots * rows` bytes, so a
/// small block keeps it in L1 next to the indexes and the row sums.
const BLOCK_ROWS: usize = 512_usize;

/// Largest tree the byte-index kernel handles.
pub(crate) const MAX_DEPTH: usize = 8_usize;

/// Padded scalar leaf table per tree: every `u8` index is in range.
const SCALAR_TABLE: usize = 256_usize;

/// Largest total scalar leaf table the compact kernel may add.
///
/// A table pads every tree to 256 values; above this budget that copy costs
/// more than the compact kernel saves, so the generic batch path handles the
/// model instead.
const MAX_SCALAR_TABLE_BYTES: usize = 8 * 1024 * 1024;

/// One float feature's binarization state.
#[derive(Debug)]
struct FloatSlot {
    flat: FeatureIndex,
    nan_mode: NanMode,
    /// Sorted unique borders; a bin is the number of borders below the value.
    borders: Vec<f32>,
}

/// One split compiled to a feature slot and a threshold in that slot's bins.
#[derive(Debug, Clone, Copy)]
struct TreeSplit {
    slot: usize,
    threshold: u8,
}

/// Identity of a float slot: the flat feature and its NaN treatment.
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

/// A reusable compact scorer for float-only models.
#[derive(Debug)]
pub(crate) struct FloatBatch<'model> {
    model: &'model Model,
    slots: Vec<FloatSlot>,
    tree_offsets: Vec<usize>,
    splits: Vec<TreeSplit>,
    /// Scalar leaf tables padded to [`SCALAR_TABLE`] entries per tree.
    scalar_leaves: Vec<f64>,
    /// Float features whose `NaN` handling rejects a row.
    forbidden: Vec<FeatureIndex>,
    /// Feature bins in column-major order for the current block.
    bins: Vec<u8>,
    /// One leaf index per row of the current block.
    indexes: Vec<u8>,
}

impl<'model> FloatBatch<'model> {
    /// Builds the compact plan for a float-only model.
    ///
    /// Returns `None` when the model has a non-float feature or split, a tree
    /// deeper than [`MAX_DEPTH`], or more borders on one feature than a byte
    /// bin can hold; the generic batch paths handle those models.
    pub(crate) fn new(model: &'model Model) -> Result<Option<Self>, Error> {
        if model.features().first_non_float().is_some() {
            return Ok(None);
        }
        if model.tree_slices().iter().any(|tree| tree.splits().len() > MAX_DEPTH) {
            return Ok(None);
        }
        if model.dimension() == 1_usize && !scalar_table_fits(model.trees())? {
            return Ok(None);
        }
        let Some(collected) = collect_slots(model)? else {
            return Ok(None);
        };
        let Collected { keys, slots } = collected;
        let forbidden = slots
            .iter()
            .filter(|slot| matches!(slot.nan_mode, NanMode::Forbidden))
            .map(|slot| slot.flat)
            .collect();
        let (tree_offsets, splits) = compile_splits(model, &keys, &slots)?;
        let scalar_leaves =
            if model.dimension() == 1_usize { build_scalar_leaves(model)? } else { Vec::new() };
        Ok(Some(Self {
            model,
            slots,
            tree_offsets,
            splits,
            scalar_leaves,
            forbidden,
            bins: Vec::new(),
            indexes: Vec::new(),
        }))
    }

    /// Scores float rows into `scores`, one value per row or one row-major
    /// vector per row.
    pub(crate) fn score(
        &mut self,
        rows: &[&[f64]],
        scores: &mut [f64],
        dimension: usize,
    ) -> Result<(), Error> {
        for (start, end) in block_ranges(rows.len()) {
            let block = rows.get(start..end).ok_or(FormatError::TreeShape)?;
            let output_start = start.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
            let output_end = end.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
            let output = scores.get_mut(output_start..output_end).ok_or(FormatError::TreeShape)?;
            self.score_block(block, output, dimension)?;
        }
        Ok(())
    }

    fn score_block(
        &mut self,
        rows: &[&[f64]],
        output: &mut [f64],
        dimension: usize,
    ) -> Result<(), Error> {
        let (valid, first_error) = match self.first_invalid_row(rows) {
            Some((index, error)) => (index, Some(error)),
            None => (rows.len(), None),
        };
        if valid > 0_usize {
            let prefix = rows.get(..valid).ok_or(FormatError::TreeShape)?;
            let width = valid.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
            let prefix_output = output.get_mut(..width).ok_or(FormatError::TreeShape)?;
            self.score_valid_block(prefix, prefix_output, dimension)?;
        }
        first_error.map_or(Ok(()), Err)
    }

    fn first_invalid_row(&self, rows: &[&[f64]]) -> Option<(usize, Error)> {
        for (index, values) in rows.iter().enumerate() {
            if let Err(error) = self.model.check_float_row(values) {
                return Some((index, error.into()));
            }
            if let Some(error) = self.forbidden_error(values) {
                return Some((index, error));
            }
        }
        None
    }

    fn forbidden_error(&self, values: &[f64]) -> Option<Error> {
        self.forbidden.iter().find_map(|feature| match values.get(feature.get()) {
            Some(value) if value.is_nan() => Some(ShapeError::NanForbidden.into()),
            Some(_) => None,
            None => Some(ShapeError::FeatureType { index: feature.get() }.into()),
        })
    }

    fn score_valid_block(
        &mut self,
        rows: &[&[f64]],
        output: &mut [f64],
        dimension: usize,
    ) -> Result<(), Error> {
        let stride = rows.len();
        self.indexes.clear();
        self.indexes.resize(stride, 0);
        self.fill_bins(rows)?;
        self.accumulate(output, dimension, stride)?;
        apply_scale_and_bias(self.model, output, dimension)
    }

    /// Binarizes every used feature for every row of the block into its column.
    fn fill_bins(&mut self, rows: &[&[f64]]) -> Result<(), Error> {
        let stride = rows.len();
        let Self { slots, bins, .. } = self;
        let total = slots.len().checked_mul(stride).ok_or(FormatError::LimitExceeded)?;
        bins.clear();
        bins.resize(total, 0);
        for (slot_index, slot) in slots.iter().enumerate() {
            let start = slot_index.checked_mul(stride).ok_or(FormatError::LimitExceeded)?;
            let end = start.checked_add(stride).ok_or(FormatError::LimitExceeded)?;
            let column = bins.get_mut(start..end).ok_or(FormatError::TreeShape)?;
            for (cell, values) in column.iter_mut().zip(rows.iter()) {
                let feature = slot.flat.get();
                let value = values
                    .get(feature)
                    .copied()
                    .ok_or(ShapeError::FeatureType { index: feature })?;
                *cell = binarize_value(value, slot)?;
            }
        }
        Ok(())
    }

    /// Sums every tree over the whole block, one tree at a time.
    fn accumulate(
        &mut self,
        output: &mut [f64],
        dimension: usize,
        stride: usize,
    ) -> Result<(), Error> {
        if dimension == 1_usize {
            return self.accumulate_scalar(output, stride);
        }
        self.accumulate_vector(output, dimension, stride)
    }

    fn accumulate_scalar(&mut self, output: &mut [f64], stride: usize) -> Result<(), Error> {
        let Self { model, tree_offsets, splits, scalar_leaves, bins, indexes, .. } = self;
        for tree in 0..model.trees() {
            let tree_splits = tree_splits(tree, tree_offsets, splits)?;
            build_indexes(tree_splits, bins.as_slice(), indexes.as_mut_slice(), stride)?;
            let base = tree.checked_mul(SCALAR_TABLE).ok_or(FormatError::LimitExceeded)?;
            let end = base.checked_add(SCALAR_TABLE).ok_or(FormatError::LimitExceeded)?;
            let slice = scalar_leaves.get(base..end).ok_or(FormatError::TreeShape)?;
            let table: &[f64; SCALAR_TABLE] =
                slice.try_into().map_err(|_error| FormatError::TreeShape)?;
            add_scalar_leaves(table, indexes.as_slice(), output)?;
        }
        Ok(())
    }

    fn accumulate_vector(
        &mut self,
        output: &mut [f64],
        dimension: usize,
        stride: usize,
    ) -> Result<(), Error> {
        let Self { model, tree_offsets, splits, bins, indexes, .. } = self;
        let leaves = model.leaves();
        for tree in 0..model.trees() {
            let tree_splits = tree_splits(tree, tree_offsets, splits)?;
            build_indexes(tree_splits, bins.as_slice(), indexes.as_mut_slice(), stride)?;
            let leaf_values = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
            add_vector_leaves(leaf_values, indexes.as_slice(), output, dimension)?;
        }
        Ok(())
    }
}

/// Whether the padded scalar leaf tables stay inside the compact kernel's budget.
fn scalar_table_fits(trees: usize) -> Result<bool, Error> {
    let entries = trees.checked_mul(SCALAR_TABLE).ok_or(FormatError::LimitExceeded)?;
    let bytes = entries.checked_mul(size_of::<f64>()).ok_or(FormatError::LimitExceeded)?;
    Ok(bytes <= MAX_SCALAR_TABLE_BYTES)
}

/// Copies every scalar tree's leaves into a fixed 256-entry table.
fn build_scalar_leaves(model: &Model) -> Result<Vec<f64>, Error> {
    let leaves = model.leaves();
    let total = model.trees().checked_mul(SCALAR_TABLE).ok_or(FormatError::LimitExceeded)?;
    let mut table = vec![0.0_f64; total];
    for tree in 0..model.trees() {
        let values = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
        if values.len() > SCALAR_TABLE {
            return Err(FormatError::TreeShape.into());
        }
        let start = tree.checked_mul(SCALAR_TABLE).ok_or(FormatError::LimitExceeded)?;
        let end = start.checked_add(values.len()).ok_or(FormatError::LimitExceeded)?;
        let target = table.get_mut(start..end).ok_or(FormatError::TreeShape)?;
        target.copy_from_slice(values);
    }
    Ok(table)
}

/// The distinct float slots and their identity keys.
#[derive(Debug)]
struct Collected {
    keys: Vec<FloatKey>,
    slots: Vec<FloatSlot>,
}

/// Collects the distinct float slots and their sorted borders.
fn collect_slots(model: &Model) -> Result<Option<Collected>, Error> {
    let mut keys = Vec::new();
    for tree in model.tree_slices() {
        for split in tree.splits() {
            let Split::Float { feature, nan_mode, .. } = *split else {
                return Ok(None);
            };
            keys.push(FloatKey { flat: feature.get(), mode: mode_code(nan_mode) });
        }
    }
    keys.sort_unstable();
    keys.dedup();
    let mut slots = Vec::with_capacity(keys.len());
    for key in &keys {
        slots.push(FloatSlot {
            flat: FeatureIndex::new(key.flat)?,
            nan_mode: mode_from_code(key.mode)?,
            borders: Vec::new(),
        });
    }
    for tree in model.tree_slices() {
        for split in tree.splits() {
            let Split::Float { feature, border, nan_mode } = *split else {
                return Ok(None);
            };
            let key = FloatKey { flat: feature.get(), mode: mode_code(nan_mode) };
            let index = keys.binary_search(&key).map_err(|_error| FormatError::TreeShape)?;
            let slot = slots.get_mut(index).ok_or(FormatError::TreeShape)?;
            slot.borders.push(border.get());
        }
    }
    for slot in &mut slots {
        slot.borders.sort_by(f32::total_cmp);
        slot.borders.dedup_by(|left, right| left.to_bits() == right.to_bits());
        if slot.borders.len() > usize::from(u8::MAX) {
            return Ok(None);
        }
    }
    Ok(Some(Collected { keys, slots }))
}

/// Compiles each model split to its slot and border threshold.
fn compile_splits(
    model: &Model,
    keys: &[FloatKey],
    slots: &[FloatSlot],
) -> Result<(Vec<usize>, Vec<TreeSplit>), Error> {
    let mut tree_offsets = Vec::with_capacity(model.trees().saturating_add(1_usize));
    tree_offsets.push(0_usize);
    let mut splits = Vec::new();
    for tree in model.tree_slices() {
        for split in tree.splits() {
            let Split::Float { feature, border, nan_mode } = *split else {
                return Err(FormatError::TreeShape.into());
            };
            let key = FloatKey { flat: feature.get(), mode: mode_code(nan_mode) };
            let slot = keys.binary_search(&key).map_err(|_error| FormatError::TreeShape)?;
            let borders = &slots.get(slot).ok_or(FormatError::TreeShape)?.borders;
            let threshold = borders
                .binary_search_by(|probe| probe.total_cmp(&border.get()))
                .map_err(|_error| FormatError::TreeShape)?;
            splits.push(TreeSplit {
                slot,
                threshold: u8::try_from(threshold).map_err(|_error| FormatError::LimitExceeded)?,
            });
        }
        tree_offsets.push(splits.len());
    }
    Ok((tree_offsets, splits))
}

/// The split slice of one tree.
fn tree_splits<'plan>(
    tree: usize,
    tree_offsets: &'plan [usize],
    splits: &'plan [TreeSplit],
) -> Result<&'plan [TreeSplit], Error> {
    let start = *tree_offsets.get(tree).ok_or(FormatError::TreeShape)?;
    let next = tree.checked_add(1_usize).ok_or(FormatError::LimitExceeded)?;
    let end = *tree_offsets.get(next).ok_or(FormatError::TreeShape)?;
    splits.get(start..end).ok_or_else(|| FormatError::TreeShape.into())
}

/// One split's bin column for the block.
fn bin_column(split: TreeSplit, bins: &[u8], stride: usize) -> Result<&[u8], Error> {
    let start = split.slot.checked_mul(stride).ok_or(FormatError::LimitExceeded)?;
    let end = start.checked_add(stride).ok_or(FormatError::LimitExceeded)?;
    bins.get(start..end).ok_or_else(|| FormatError::TreeShape.into())
}

/// Assembles the leaf index of one tree for every row of the block.
fn build_indexes(
    splits: &[TreeSplit],
    bins: &[u8],
    indexes: &mut [u8],
    stride: usize,
) -> Result<(), Error> {
    let Some((first, rest)) = splits.split_first() else {
        indexes.fill(0);
        return Ok(());
    };
    let first_column = bin_column(*first, bins, stride)?;
    for (slot, bin) in indexes.iter_mut().zip(first_column.iter()) {
        *slot = u8::from(*bin > first.threshold);
    }
    for (position, &split) in rest.iter().enumerate() {
        let rest_column = bin_column(split, bins, stride)?;
        let bit = position.checked_add(1_usize).ok_or(FormatError::LimitExceeded)?;
        let shift = u8::try_from(bit).map_err(|_error| FormatError::LimitExceeded)?;
        for (slot, bin) in indexes.iter_mut().zip(rest_column.iter()) {
            *slot |= u8::from(*bin > split.threshold) << shift;
        }
    }
    Ok(())
}

/// Adds one scalar tree's padded leaf table to every row of the block.
fn add_scalar_leaves(
    table: &[f64; SCALAR_TABLE],
    indexes: &[u8],
    output: &mut [f64],
) -> Result<(), Error> {
    for (sum, index) in output.iter_mut().zip(indexes.iter()) {
        let leaf = usize::from(*index);
        *sum += *table.get(leaf).ok_or(FormatError::TreeShape)?;
    }
    Ok(())
}

/// Adds one vector tree's leaf block to every row of the block.
fn add_vector_leaves(
    leaf_values: &[f64],
    indexes: &[u8],
    output: &mut [f64],
    dimension: usize,
) -> Result<(), Error> {
    for (row, index) in output.chunks_mut(dimension).zip(indexes.iter()) {
        let leaf = usize::from(*index);
        let base = leaf.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
        let end = base.checked_add(dimension).ok_or(FormatError::LimitExceeded)?;
        let values = leaf_values.get(base..end).ok_or(FormatError::TreeShape)?;
        for (sum, value) in row.iter_mut().zip(values.iter()) {
            *sum += *value;
        }
    }
    Ok(())
}

/// The count of sorted borders strictly below `value`; NaN follows its mode.
fn binarize_value(value: f64, slot: &FloatSlot) -> Result<u8, Error> {
    let below = if value.is_nan() {
        match slot.nan_mode {
            NanMode::Min => 0_usize,
            NanMode::Max => slot.borders.len(),
            NanMode::Forbidden => return Err(ShapeError::NanForbidden.into()),
        }
    } else {
        let narrowed = narrow_to_f32(value);
        slot.borders.partition_point(|border| *border < narrowed)
    };
    u8::try_from(below).map_err(|_error| FormatError::LimitExceeded.into())
}

fn apply_scale_and_bias(model: &Model, target: &mut [f64], dimension: usize) -> Result<(), Error> {
    if dimension == 1_usize {
        for value in target {
            *value = model.scale_and_bias().apply(*value);
        }
        return Ok(());
    }
    for row in target.chunks_mut(dimension) {
        model.scale_and_bias().apply_into(row)?;
    }
    Ok(())
}

/// Row ranges of one batch, each at most [`BLOCK_ROWS`] rows long.
fn block_ranges(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows).step_by(BLOCK_ROWS).map(move |start| {
        let end = start.saturating_add(BLOCK_ROWS).min(rows);
        (start, end)
    })
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are exact and a panic is a failed test"
    )]

    use super::{
        FloatBatch, MAX_DEPTH, MAX_SCALAR_TABLE_BYTES, SCALAR_TABLE, block_ranges,
        scalar_table_fits,
    };
    use crate::loss::Loss;
    use crate::model::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
    use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

    fn border(value: f64) -> Border {
        Border::new(value).expect("test borders are finite")
    }

    fn feature(value: usize) -> FeatureIndex {
        FeatureIndex::new(value).expect("test feature indices are in range")
    }

    fn model_with(splits: Vec<Vec<Split>>, leaves: Vec<Vec<f64>>, features: usize) -> Model {
        let trees = splits
            .into_iter()
            .zip(leaves)
            .map(|(tree_splits, tree_leaves)| {
                ObliviousTree::new(tree_splits, tree_leaves).expect("test tree is valid")
            })
            .collect();
        let kinds =
            (0..features).map(|_| (FeatureKind::Float(NanMode::Min), None)).collect::<Vec<_>>();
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

    fn score(model: &Model, rows: &[&[f64]]) -> Vec<f64> {
        let mut batch = model.batch().expect("the plan builds");
        let mut scores = Vec::new();
        batch.predict_many(rows, &mut scores).expect("rows are valid");
        scores
    }

    #[test]
    fn a_two_level_model_matches_the_single_row_path() {
        let splits = vec![
            Split::float(feature(0), border(0.5), NanMode::Min),
            Split::float(feature(1), border(1.5), NanMode::Min),
        ];
        let model = model_with(vec![splits], vec![vec![10.0, 11.0, 12.0, 13.0]], 2);
        let rows: [&[f64]; 4] = [&[0.0, 0.0], &[1.0, 0.0], &[0.0, 2.0], &[1.0, 2.0]];
        let scores = score(&model, &rows);
        let expected: Vec<f64> =
            rows.iter().map(|row| model.predict(row).expect("row is valid")).collect();
        assert_eq!(
            scores.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            "the compact kernel keeps the single-row bits"
        );
    }

    #[test]
    fn the_compact_kernel_keeps_the_f32_boundary_and_nan_modes() {
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        let midpoint = f64::from(next).midpoint(0.5);
        let values = [0.5_f64, midpoint, f64::from(next), f64::NAN];
        for (mode, nan_leaf) in [(NanMode::Min, 1.0_f64), (NanMode::Max, 2.0)] {
            let split = Split::float(feature(0), border(0.5), mode);
            let model = model_with(vec![vec![split]], vec![vec![1.0, 2.0]], 1);
            let rows = values.map(|value| [value]);
            let refs: Vec<&[f64]> = rows.iter().map(<[f64; 1]>::as_slice).collect();
            let scores = score(&model, &refs);
            assert_eq!(
                scores.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                [1.0, 1.0, 2.0, nan_leaf].map(f64::to_bits),
                "compact predictions with {mode:?}"
            );
        }
    }

    #[test]
    fn a_forbidden_nan_is_a_compact_batch_shape_error() {
        let split = Split::float(feature(0), border(0.5), NanMode::Forbidden);
        let model = model_with(vec![vec![split]], vec![vec![1.0, 2.0]], 1);
        let mut batch = FloatBatch::new(&model).expect("the plan builds").expect("float model");
        let mut scores = vec![0.0_f64; 2];
        let error =
            batch.score(&[&[0.0], &[f64::NAN]], &mut scores, 1).expect_err("NaN is forbidden");
        assert!(matches!(error, crate::Error::Shape(crate::ShapeError::NanForbidden)));
        assert_eq!(
            scores.first().copied().map(f64::to_bits),
            Some(1.0_f64.to_bits()),
            "the valid prefix keeps its score"
        );
    }

    #[test]
    fn a_bad_row_keeps_the_valid_prefix() {
        let split = Split::float(feature(0), border(0.5), NanMode::Min);
        let model = model_with(vec![vec![split]], vec![vec![1.0, 3.0]], 1);
        let mut batch = FloatBatch::new(&model).expect("the plan builds").expect("float model");
        let mut scores = vec![0.0_f64; 2];
        let error = batch.score(&[&[0.0], &[]], &mut scores, 1).expect_err("bad row");
        assert!(matches!(
            error,
            crate::Error::Shape(crate::ShapeError::WrongLength { expected: 1, actual: 0 })
        ));
        assert_eq!(
            scores.first().copied().map(f64::to_bits),
            Some(1.0_f64.to_bits()),
            "the valid prefix keeps its score"
        );
        assert_eq!(
            scores.get(1).copied().map(f64::to_bits),
            Some(0.0_f64.to_bits()),
            "the failing row keeps the output's initial value"
        );
    }

    #[test]
    fn a_large_scalar_leaf_table_falls_back() {
        let max_trees = MAX_SCALAR_TABLE_BYTES / (SCALAR_TABLE * size_of::<f64>());
        assert!(scalar_table_fits(max_trees).expect("the limit check runs"));
        assert!(!scalar_table_fits(max_trees + 1_usize).expect("the limit check runs"));
        let trees = (0..=max_trees).map(|_| Vec::new()).collect::<Vec<_>>();
        let leaves = vec![vec![1.0_f64]; max_trees + 1_usize];
        let model = model_with(trees, leaves, 0);
        assert!(FloatBatch::new(&model).expect("the plan check runs").is_none());
        let expected = f64::from(u32::try_from(max_trees + 1_usize).expect("fits in u32"));
        assert_eq!(score(&model, &[&[]]).first().copied(), Some(expected));
    }

    #[test]
    fn rows_cross_block_boundaries_and_reuse_the_scratch() {
        let splits = vec![Split::float(feature(0), border(0.5), NanMode::Min)];
        let model = model_with(vec![splits], vec![vec![1.0, 3.0]], 1);
        let source: Vec<[f64; 1]> = (0..(super::BLOCK_ROWS * 2 + 7))
            .map(|index| [if index % 2 == 0 { 0.0 } else { 1.0 }])
            .collect();
        let refs: Vec<&[f64]> = source.iter().map(<[f64; 1]>::as_slice).collect();
        let mut batch = model.batch().expect("the plan builds");
        let mut first = Vec::new();
        let mut second = Vec::new();
        batch.predict_many(&refs, &mut first).expect("rows are valid");
        batch.predict_many(&refs, &mut second).expect("rows are valid");
        assert_eq!(
            first.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            second.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            "a second batch does not leak scratch state"
        );
        for (index, expected) in first.iter().enumerate() {
            let want: f64 = if index % 2 == 0 { 1.0 } else { 3.0 };
            assert_eq!(expected.to_bits(), want.to_bits(), "row {index}");
        }
    }

    #[test]
    fn a_tree_deeper_than_the_index_byte_falls_back() {
        let depth = MAX_DEPTH + 1;
        let splits = (0..depth)
            .map(|_| Split::float(feature(0), border(0.5), NanMode::Min))
            .collect::<Vec<_>>();
        let leaves = vec![1.0; 1_usize << depth];
        let model = model_with(vec![splits], vec![leaves], 1);
        assert!(FloatBatch::new(&model).expect("the plan check runs").is_none());
        assert_eq!(score(&model, &[&[1.0]]).first().copied(), Some(1.0));
    }

    #[test]
    fn more_than_a_byte_of_borders_falls_back() {
        let trees = (0..=usize::from(u8::MAX))
            .map(|index| {
                vec![Split::float(
                    feature(0),
                    border(f64::from(u32::try_from(index).expect("index fits in u32"))),
                    NanMode::Min,
                )]
            })
            .collect::<Vec<_>>();
        let leaves = vec![vec![0.0, 1.0]; trees.len()];
        let model = model_with(trees, leaves, 1);
        assert!(FloatBatch::new(&model).expect("the plan check runs").is_none());
        assert!(score(&model, &[&[300.0]]).first().copied().is_some());
    }

    #[test]
    fn a_model_with_a_category_is_not_a_float_batch() {
        let tree = ObliviousTree::new(vec![Split::one_hot(feature(0), 7)], vec![1.0, 2.0])
            .expect("tree is valid");
        let model = Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Category, None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid");
        assert!(FloatBatch::new(&model).expect("the plan check runs").is_none());
    }

    #[test]
    fn blocks_cover_every_row_once() {
        let mut seen = Vec::new();
        for (start, end) in block_ranges(super::BLOCK_ROWS * 2 + 5) {
            seen.extend(start..end);
        }
        assert_eq!(seen, (0..(super::BLOCK_ROWS * 2 + 5)).collect::<Vec<_>>());
        assert_eq!(block_ranges(0).count(), 0);
    }
}
