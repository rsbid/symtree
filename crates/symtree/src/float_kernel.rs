//! A pre-binarized kernel for models whose features and splits are all float.
//!
//! The generic kernel evaluates every split as `value > border` on the original
//! `f64` input, narrowing to `f32` each time. That is the right fallback, but it
//! repeats the same work for every tree. On load we can collect the borders a
//! float feature is actually split on, sort them once, and at prediction time
//! turn the row into one bin index per used feature. A split then becomes an
//! integer compare against a precomputed threshold.
//!
//! The transformation is exact: with borders `b0 < b1 < ...`, the number of
//! borders strictly below a value is `j + 1` for every border it exceeds, so
//! `value > bj` is `bin > j`. NaN is resolved once per feature from its
//! [`NanMode`], not once per split.

use crate::batch::{FEW_ROWS, FEW_ROWS_BY_LEVELS};
use crate::border_rows::{BorderRows, FloatColumn};
use crate::error::{Error, FormatError, ShapeError};
use crate::levels::Levels;
use crate::limits::MAX_DEPTH;
use crate::model::{FeatureMap, Leaves, Split, TreeLayout};
use crate::row::Row;
use crate::strips::StripSplit;
use crate::types::{FeatureIndex, FeatureKind, NanMode, narrow_to_f32};

/// Float slots covered by the small single-row buffer.
pub(crate) const STACK_BINS: usize = 64;

/// Float slots covered by the large single-row buffer. Above this limit the
/// generic kernel keeps scalar prediction allocation-free.
pub(crate) const LARGE_STACK_BINS: usize = 512;

/// Whether the compiler uses vectors of 32 bytes. It then compares the bytes of
/// a block of 8 to 15 rows one by one, and with vectors of 16 it does not, so
/// such a block takes less time there than single rows. The leaves of several
/// outputs cost it more, and single rows stay ahead.
const LONG_VECTORS: bool = cfg!(target_feature = "avx2");

/// One split after binarization: a slot into the row bins and its threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FastSplit {
    slot: u16,
    threshold: u16,
}

const _: () = assert!(size_of::<FastSplit>() == 4, "a compiled float split must fit four bytes");

impl FastSplit {
    const ZERO: Self = Self { slot: 0, threshold: 0 };
}

/// One tree's pre-binarized splits in a fixed-size array.
#[derive(Debug, Clone, Copy)]
struct FastTree {
    splits: [FastSplit; MAX_DEPTH],
    depth: u8,
}

/// Pre-binarized trees for a float-only model.
#[derive(Debug, Clone)]
pub(crate) struct FloatKernel {
    /// Flat feature position for each bin slot.
    slots: Vec<FeatureIndex>,
    /// Sorted unique borders for each slot; a bin is the count below the value.
    borders: Vec<Vec<f32>>,
    /// NaN treatment for each slot.
    nan_modes: Vec<NanMode>,
    /// One entry per tree, in model order.
    trees: Vec<FastTree>,
    /// Whether leaf lookups are deep enough to benefit from batching them.
    pipelined: bool,
    /// Common tree depth when every tree has the same depth.
    uniform_depth: Option<u8>,
    /// Present when the levels cost a row less than a walk over the trees.
    levels: Option<Box<FloatLevels>>,
}

/// The same bins and splits laid out for many trees at once.
#[derive(Debug, Clone)]
struct FloatLevels {
    borders: BorderRows,
    levels: Levels,
}

impl FloatLevels {
    fn new(kernel: &FloatKernel) -> Option<Self> {
        let mut splits = Vec::new();
        for (tree, fast) in kernel.trees.iter().enumerate() {
            for (position, split) in fast.splits.iter().take(usize::from(fast.depth)).enumerate() {
                let column = usize::from(split.slot);
                let first = usize::from(split.threshold) + 1;
                let last = kernel.borders.get(column)?.len();
                splits.push(StripSplit { tree, position, column, first, last });
            }
        }
        let levels = Levels::new(kernel.trees.len(), &splits, usize::MAX)?;
        if levels.cost() >= splits.len() {
            return None;
        }
        let features = kernel.slots.iter().zip(&kernel.nan_modes).zip(&kernel.borders);
        let columns = features
            .enumerate()
            .map(|(column, ((feature, nan_mode), borders))| FloatColumn {
                feature: *feature,
                nan_mode: *nan_mode,
                borders: borders.clone(),
                column,
            })
            .collect();
        Some(Self { borders: BorderRows::new(columns)?, levels })
    }

    /// Call `visit` with the leaf index of each tree, in the order of the trees.
    #[inline]
    fn for_each_leaf(
        &self,
        row: &impl Row,
        visit: impl FnMut(usize) -> Result<(), FormatError>,
    ) -> Result<(), Error> {
        let mut bins = [0_u8; LARGE_STACK_BINS];
        self.borders.fill(row, &mut bins)?;
        Ok(self.levels.for_each_leaf(&bins, visit)?)
    }

    fn sum(&self, row: &impl Row, leaves: Leaves<'_>) -> Result<f64, Error> {
        let mut raw = 0.0_f64;
        let mut tree = 0_usize;
        self.for_each_leaf(row, |index| {
            raw += leaves.value(tree, index).ok_or(FormatError::TreeShape)?;
            tree += 1;
            Ok(())
        })?;
        Ok(raw)
    }

    fn sum_vector(
        &self,
        row: &impl Row,
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        match output.len() {
            2 => self.sum_vector_fixed::<2>(row, leaves, output),
            3 => self.sum_vector_fixed::<3>(row, leaves, output),
            4 => self.sum_vector_fixed::<4>(row, leaves, output),
            _ => {
                let mut tree = 0_usize;
                self.for_each_leaf(row, |index| {
                    leaves.add_to(tree, index, output)?;
                    tree += 1;
                    Ok(())
                })
            }
        }
    }

    fn sum_vector_fixed<const N: usize>(
        &self,
        row: &impl Row,
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        let output: &mut [f64; N] = output.try_into().map_err(|_error| FormatError::TreeShape)?;
        let mut sums = *output;
        let mut tree = 0_usize;
        self.for_each_leaf(row, |index| {
            add_block(&mut sums, leaf_block::<N>(leaves, tree, index)?);
            tree += 1;
            Ok(())
        })?;
        *output = sums;
        Ok(())
    }
}

/// Collects the borders each float feature is split on, then flattens the trees.
struct Builder<'features> {
    kinds: &'features [FeatureKind],
    flat_to_slot: Vec<Option<u32>>,
    slots: Vec<FeatureIndex>,
    borders: Vec<Vec<f32>>,
    nan_modes: Vec<NanMode>,
}

impl<'features> Builder<'features> {
    fn new(features: &'features FeatureMap) -> Self {
        let kinds = features.kinds();
        Self {
            kinds,
            flat_to_slot: vec![None; kinds.len()],
            slots: Vec::new(),
            borders: Vec::new(),
            nan_modes: Vec::new(),
        }
    }

    fn add(&mut self, split: Split) -> Option<()> {
        let Split::Float { feature, border, nan_mode } = split else {
            return None;
        };
        let slot = self.slot(feature.get(), nan_mode)?;
        self.borders.get_mut(usize::try_from(slot).ok()?)?.push(border.get());
        Some(())
    }

    fn slot(&mut self, flat: usize, nan_mode: NanMode) -> Option<u32> {
        if let Some(slot) = self.flat_to_slot.get(flat).copied().flatten() {
            let index = usize::try_from(slot).ok()?;
            return (self.nan_modes.get(index).copied() == Some(nan_mode)).then_some(slot);
        }
        let FeatureKind::Float(feature_mode) = self.kinds.get(flat)? else {
            return None;
        };
        if *feature_mode != nan_mode {
            return None;
        }
        let slot = u32::try_from(self.slots.len()).ok()?;
        *self.flat_to_slot.get_mut(flat)? = Some(slot);
        self.slots.push(FeatureIndex::new(flat).ok()?);
        self.borders.push(Vec::new());
        self.nan_modes.push(nan_mode);
        Some(slot)
    }

    fn finish(mut self, trees: &[TreeLayout]) -> Option<FloatKernel> {
        if self.slots.len() > LARGE_STACK_BINS {
            return None;
        }
        for list in &mut self.borders {
            list.sort_by(f32::total_cmp);
            list.dedup_by(|left, right| left.to_bits() == right.to_bits());
        }

        let mut fast_trees = Vec::with_capacity(trees.len());
        for tree in trees {
            fast_trees.push(self.append_tree(tree)?);
        }

        let pipelined = fast_trees.iter().any(|tree| usize::from(tree.depth) >= 8_usize);
        let uniform_depth = fast_trees
            .first()
            .map(|tree| tree.depth)
            .filter(|depth| fast_trees.iter().all(|tree| tree.depth == *depth));
        let mut kernel = FloatKernel {
            slots: self.slots,
            borders: self.borders,
            nan_modes: self.nan_modes,
            trees: fast_trees,
            pipelined,
            uniform_depth,
            levels: None,
        };
        kernel.levels = FloatLevels::new(&kernel).map(Box::new);
        Some(kernel)
    }

    fn append_tree(&self, tree: &TreeLayout) -> Option<FastTree> {
        if tree.splits().len() > MAX_DEPTH {
            return None;
        }
        let mut splits = [FastSplit::ZERO; MAX_DEPTH];
        for (entry, split) in splits.iter_mut().zip(tree.splits()) {
            let Split::Float { feature, border, .. } = *split else {
                return None;
            };
            let slot = self.flat_to_slot.get(feature.get()).copied().flatten()?;
            let list = self.borders.get(usize::try_from(slot).ok()?)?;
            let threshold = list.binary_search_by(|probe| probe.total_cmp(&border.get())).ok()?;
            *entry = FastSplit {
                slot: u16::try_from(slot).ok()?,
                threshold: u16::try_from(threshold).ok()?,
            };
        }
        Some(FastTree { splits, depth: u8::try_from(tree.splits().len()).ok()? })
    }
}

impl FloatKernel {
    /// Builds the kernel when every split is a float split and every used float
    /// feature matches its split's `NanMode`. Other features may be present in
    /// the map as long as no split references them; any other model keeps the
    /// generic kernel.
    pub(crate) fn new(trees: &[TreeLayout], features: &FeatureMap) -> Option<Self> {
        let mut builder = Builder::new(features);
        for tree in trees {
            for split in tree.splits() {
                builder.add(*split)?;
            }
        }
        builder.finish(trees)
    }

    /// Fewer rows than this take less time one by one than as a block. The
    /// fewer splits a model has, the less a block has to pay for.
    pub(crate) fn few_rows(&self, dimension: usize) -> usize {
        if self.has_levels() {
            let long = LONG_VECTORS || dimension > 1;
            return if long { FEW_ROWS_BY_LEVELS } else { FEW_ROWS };
        }
        let splits: usize = self.trees.iter().map(|tree| usize::from(tree.depth)).sum();
        match splits {
            0..=31 => 4,
            32..=63 => 6,
            _ => FEW_ROWS,
        }
    }

    /// Whether a row is scored by levels and not by a walk over the trees.
    const fn has_levels(&self) -> bool {
        self.levels.is_some()
    }

    /// Number of distinct float features the kernel binarizes per row.
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[expect(
        clippy::large_stack_arrays,
        reason = "a bounded 2 KiB buffer keeps large rows allocation-free"
    )]
    fn with_bins<T>(&self, score: impl FnOnce(&mut [u32]) -> Result<T, Error>) -> Result<T, Error> {
        if self.slot_count() <= STACK_BINS {
            score(&mut [0; STACK_BINS])
        } else {
            score(&mut [0; LARGE_STACK_BINS])
        }
    }

    /// The sum of the leaves one row selects.
    pub(crate) fn score(&self, row: &impl Row, leaves: Leaves<'_>) -> Result<f64, Error> {
        if let Some(levels) = &self.levels {
            return levels.sum(row, leaves);
        }
        self.with_bins(|bins| self.sum(row, leaves, bins))
    }

    /// Add the leaf vectors one row selects to `output`.
    pub(crate) fn score_vector(
        &self,
        row: &impl Row,
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        if let Some(levels) = &self.levels {
            return levels.sum_vector(row, leaves, output);
        }
        self.with_bins(|bins| {
            self.fill_bins(row, bins)?;
            self.sum_vector(bins, leaves, output)
        })
    }

    /// [`Self::score`] with the bins of the caller, who scores many rows.
    pub(crate) fn sum(
        &self,
        row: &impl Row,
        leaves: Leaves<'_>,
        bins: &mut [u32],
    ) -> Result<f64, Error> {
        if let Some(levels) = &self.levels {
            return levels.sum(row, leaves);
        }
        self.fill_bins(row, bins)?;
        self.sum_bins(bins, leaves)
    }

    /// Select a leaf in every tree from bins that [`Self::fill_bins`] has
    /// filled, and sum the tree leaves.
    #[inline]
    fn sum_bins(&self, bins: &[u32], leaves: Leaves<'_>) -> Result<f64, Error> {
        if self.trees.len() != leaves.tree_count() {
            return Err(FormatError::TreeShape.into());
        }
        if self.pipelined {
            return sum_bins_pipelined(&self.trees, bins, leaves);
        }
        if let Some(depth) = self.uniform_depth {
            match depth {
                4 => return sum_bins_short::<4, 16>(&self.trees, bins, leaves),
                6 => return sum_bins_short::<6, 64>(&self.trees, bins, leaves),
                _ => {}
            }
        }
        let mut raw = 0.0_f64;
        for (tree_index, fast) in self.trees.iter().enumerate() {
            let tree_leaves = leaves.tree(tree_index).ok_or(FormatError::TreeShape)?;
            let index = leaf_index_of(fast, bins)?;
            raw += *tree_leaves.get(index).ok_or(FormatError::TreeShape)?;
        }
        Ok(raw)
    }

    /// Sum the per-class leaf blocks of a multiclass model into `output`.
    ///
    /// The leaf layout is leaf-major: a tree's block is
    /// `leaf * dimension + value`. `bins` must come from [`Self::fill_bins`].
    pub(crate) fn sum_vector(
        &self,
        bins: &[u32],
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        if self.trees.len() != leaves.tree_count() {
            return Err(FormatError::TreeShape.into());
        }
        let dimension = output.len();
        match dimension {
            0 => Err(FormatError::TreeShape.into()),
            2 => self.sum_vector_fixed::<2>(bins, leaves, output),
            3 => self.sum_vector_fixed::<3>(bins, leaves, output),
            4 => self.sum_vector_fixed::<4>(bins, leaves, output),
            _ => self.sum_vector_dynamic(bins, leaves, output),
        }
    }

    /// Keep the per-class sums in fixed-size locals for the common small
    /// dimensions, so each tree only adds its leaf block and never reloads or
    /// stores the accumulators through a slice.
    fn sum_vector_fixed<const N: usize>(
        &self,
        bins: &[u32],
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        if output.len() != N {
            return Err(FormatError::TreeShape.into());
        }
        let mut sums = [0.0_f64; N];
        for (sum, value) in sums.iter_mut().zip(output.iter()) {
            *sum = *value;
        }
        let chunks = self.trees.chunks_exact(4);
        let remaining = chunks.remainder();
        let mut tree_index = 0_usize;
        for chunk in chunks {
            let [first, second, third, fourth] = chunk else {
                return Err(FormatError::TreeShape.into());
            };
            let first_index = leaf_index_of(first, bins)?;
            let second_index = leaf_index_of(second, bins)?;
            let third_index = leaf_index_of(third, bins)?;
            let fourth_index = leaf_index_of(fourth, bins)?;
            let blocks = [
                leaf_block::<N>(leaves, tree_index, first_index)?,
                leaf_block::<N>(leaves, tree_index + 1, second_index)?,
                leaf_block::<N>(leaves, tree_index + 2, third_index)?,
                leaf_block::<N>(leaves, tree_index + 3, fourth_index)?,
            ];
            add_blocks(&mut sums, blocks);
            tree_index += 4;
        }
        for fast in remaining {
            let index = leaf_index_of(fast, bins)?;
            let block = leaf_block::<N>(leaves, tree_index, index)?;
            add_block(&mut sums, block);
            tree_index += 1;
        }
        for (slot, sum) in output.iter_mut().zip(sums) {
            *slot = sum;
        }
        Ok(())
    }

    fn sum_vector_dynamic(
        &self,
        bins: &[u32],
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        let dimension = output.len();
        for (tree_index, fast) in self.trees.iter().enumerate() {
            let tree_leaves = leaves.tree(tree_index).ok_or(FormatError::TreeShape)?;
            let index = leaf_index_of(fast, bins)?;
            let start = index.checked_mul(dimension).ok_or(FormatError::TreeShape)?;
            let end = start.checked_add(dimension).ok_or(FormatError::TreeShape)?;
            let block = tree_leaves.get(start..end).ok_or(FormatError::TreeShape)?;
            for (slot, value) in output.iter_mut().zip(block) {
                *slot += *value;
            }
        }
        Ok(())
    }

    /// Binarize the float features the kernel uses.
    pub(crate) fn fill_bins(&self, row: &impl Row, bins: &mut [u32]) -> Result<(), Error> {
        for (slot, feature) in self.slots.iter().enumerate() {
            self.fill_slot(slot, row.float(*feature)?, bins)?;
        }
        Ok(())
    }

    fn fill_slot(&self, slot: usize, value: f64, bins: &mut [u32]) -> Result<(), Error> {
        let nan_mode = *self.nan_modes.get(slot).ok_or(FormatError::TreeShape)?;
        let borders = self.borders.get(slot).ok_or(FormatError::TreeShape)?;
        let bin = if value.is_nan() {
            nan_bin(nan_mode, borders.len())?
        } else {
            let narrowed = narrow_to_f32(value);
            let below = borders.partition_point(|border| *border < narrowed);
            u32::try_from(below).map_err(|_error| FormatError::LimitExceeded)?
        };
        *bins.get_mut(slot).ok_or(FormatError::TreeShape)? = bin;
        Ok(())
    }
}

fn nan_bin(mode: NanMode, borders: usize) -> Result<u32, Error> {
    match mode {
        NanMode::Min => Ok(0),
        NanMode::Max => u32::try_from(borders).map_err(|_error| FormatError::LimitExceeded.into()),
        NanMode::Forbidden => Err(ShapeError::NanForbidden.into()),
    }
}

#[inline]
fn sum_bins_short<const D: usize, const L: usize>(
    trees: &[FastTree],
    bins: &[u32],
    leaves: Leaves<'_>,
) -> Result<f64, Error> {
    let mut raw = 0.0_f64;
    for (tree_index, tree) in trees.iter().enumerate() {
        let mut index = 0_usize;
        for (position, split) in tree.splits.iter().take(D).enumerate() {
            let bin = *bins.get(usize::from(split.slot)).ok_or(FormatError::TreeShape)?;
            index |= usize::from(bin > u32::from(split.threshold)) << position;
        }
        let window = leaves.window::<L>(tree_index).ok_or(FormatError::TreeShape)?;
        raw += *window.get(index).ok_or(FormatError::TreeShape)?;
    }
    Ok(raw)
}

#[inline(never)]
fn sum_bins_pipelined(trees: &[FastTree], bins: &[u32], leaves: Leaves<'_>) -> Result<f64, Error> {
    let mut raw = 0.0_f64;
    let chunks = trees.chunks_exact(4);
    let remaining = chunks.remainder();
    let mut tree_index = 0_usize;
    for chunk in chunks {
        let [first, second, third, fourth] = chunk else {
            return Err(FormatError::TreeShape.into());
        };
        let first_index = leaf_index_of(first, bins)?;
        let second_index = leaf_index_of(second, bins)?;
        let third_index = leaf_index_of(third, bins)?;
        let fourth_index = leaf_index_of(fourth, bins)?;
        let first_value = leaf_value(leaves, tree_index, first_index)?;
        let second_value = leaf_value(leaves, tree_index + 1, second_index)?;
        let third_value = leaf_value(leaves, tree_index + 2, third_index)?;
        let fourth_value = leaf_value(leaves, tree_index + 3, fourth_index)?;
        raw += first_value;
        raw += second_value;
        raw += third_value;
        raw += fourth_value;
        tree_index += 4;
    }
    for fast in remaining {
        let index = leaf_index_of(fast, bins)?;
        raw += leaf_value(leaves, tree_index, index)?;
        tree_index += 1;
    }
    Ok(raw)
}

fn add_blocks<const N: usize>(sums: &mut [f64; N], blocks: [[f64; N]; 4]) {
    for block in blocks {
        add_block(sums, block);
    }
}

fn add_block<const N: usize>(sums: &mut [f64; N], block: [f64; N]) {
    for (sum, value) in sums.iter_mut().zip(block) {
        *sum += value;
    }
}

fn leaf_block<const N: usize>(
    leaves: Leaves<'_>,
    tree: usize,
    index: usize,
) -> Result<[f64; N], FormatError> {
    let values = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
    let start = index.checked_mul(N).ok_or(FormatError::TreeShape)?;
    let end = start.checked_add(N).ok_or(FormatError::TreeShape)?;
    let block = values.get(start..end).ok_or(FormatError::TreeShape)?;
    block.try_into().map_err(|_error| FormatError::TreeShape)
}

fn leaf_value(leaves: Leaves<'_>, tree: usize, index: usize) -> Result<f64, Error> {
    let values = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
    values.get(index).copied().ok_or_else(|| FormatError::TreeShape.into())
}

fn leaf_index_of(tree: &FastTree, bins: &[u32]) -> Result<usize, Error> {
    let mut index = 0_usize;
    for (position, split) in tree.splits.iter().take(usize::from(tree.depth)).enumerate() {
        let bin = *bins.get(usize::from(split.slot)).ok_or(FormatError::TreeShape)?;
        index |= usize::from(bin > u32::from(split.threshold)) << position;
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::expect_used,
        clippy::default_numeric_fallback,
        reason = "a panic in a test is a failed test"
    )]

    use std::path::PathBuf;

    use crate::loss::Loss;
    use crate::model::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
    use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

    const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1");

    fn two_border_model(nan_mode: NanMode) -> Model {
        let feature = FeatureIndex::new(0).expect("feature index");
        let first = Border::new(1.0).expect("border");
        let second = Border::new(2.0).expect("border");
        let tree = ObliviousTree::new(
            vec![Split::float(feature, first, nan_mode), Split::float(feature, second, nan_mode)],
            vec![0.0, 1.0, 2.0, 3.0],
        )
        .expect("tree");
        Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Float(nan_mode), None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn a_border_is_strict_and_binarization_keeps_the_bit_order() {
        let model = two_border_model(NanMode::Min);
        for (value, expected) in
            [(0.5_f64, 0.0_f64), (1.0, 0.0), (1.5, 1.0), (2.0, 1.0), (2.5, 3.0)]
        {
            assert_eq!(
                model.predict(&[value]).expect("score").to_bits(),
                expected.to_bits(),
                "value {value}"
            );
        }
    }

    #[test]
    fn nan_follows_the_feature_mode_once() {
        let min = two_border_model(NanMode::Min);
        assert_eq!(min.predict(&[f64::NAN]).expect("score").to_bits(), 0.0_f64.to_bits());
        let max = two_border_model(NanMode::Max);
        assert_eq!(max.predict(&[f64::NAN]).expect("score").to_bits(), 3.0_f64.to_bits());
    }

    #[test]
    fn the_kernel_is_built_when_every_split_is_float() {
        let float_model =
            Model::from_path(format!("{FIXTURE_DIR}/float-deep/model.cbm")).expect("float model");
        assert!(float_model.float_kernel.is_some());
        let mixed_model = Model::from_path(format!("{FIXTURE_DIR}/multiclass-ovr/model.cbm"))
            .expect("mixed feature map with float splits");
        assert!(mixed_model.float_kernel.is_some());
        let cat_model =
            Model::from_path(format!("{FIXTURE_DIR}/cat-ctr/model.cbm")).expect("cat model");
        assert!(cat_model.float_kernel.is_none());
    }

    #[test]
    fn a_model_with_more_than_the_small_stack_bins_still_quantizes() {
        let mut trees = Vec::new();
        let mut kinds = Vec::new();
        for index in 0..65_usize {
            let feature = FeatureIndex::new(index).expect("feature index");
            let border = Border::new(0.5).expect("border");
            trees.push(
                ObliviousTree::new(
                    vec![Split::float(feature, border, NanMode::Min)],
                    vec![0.0, 1.0],
                )
                .expect("tree"),
            );
            kinds.push(FeatureKind::Float(NanMode::Min));
        }
        let slots = kinds.into_iter().map(|kind| (kind, None)).collect();
        let model = Model::new(ModelParts {
            trees,
            features: FeatureMap::new(slots),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid");
        assert!(model.float_kernel.is_some());
        assert_eq!(model.predict(&[1.0; 65]).expect("score").to_bits(), 65.0_f64.to_bits());
    }

    fn one_split_per_feature(count: usize) -> Model {
        let mut trees = Vec::with_capacity(count);
        let mut kinds = Vec::with_capacity(count);
        for index in 0..count {
            let feature = FeatureIndex::new(index).expect("feature index");
            let border = Border::new(0.5).expect("border");
            trees.push(
                ObliviousTree::new(
                    vec![Split::float(feature, border, NanMode::Min)],
                    vec![0.0, 1.0],
                )
                .expect("tree"),
            );
            kinds.push(FeatureKind::Float(NanMode::Min));
        }
        let slots = kinds.into_iter().map(|kind| (kind, None)).collect();
        Model::new(ModelParts {
            trees,
            features: FeatureMap::new(slots),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn the_large_stack_bin_boundary_keeps_scalar_prediction() {
        let fits = one_split_per_feature(super::LARGE_STACK_BINS);
        assert!(fits.float_kernel.is_some(), "512 slots fit the large stack buffer");
        assert_eq!(
            fits.predict(&vec![1.0; super::LARGE_STACK_BINS]).expect("score").to_bits(),
            512.0_f64.to_bits()
        );
        let over = one_split_per_feature(super::LARGE_STACK_BINS + 1);
        assert!(over.float_kernel.is_none(), "513 slots fall back to the generic kernel");
        assert_eq!(
            over.predict(&vec![1.0; super::LARGE_STACK_BINS + 1]).expect("score").to_bits(),
            513.0_f64.to_bits()
        );
    }

    #[test]
    fn the_u16_threshold_boundary_falls_back_past_65536_borders() {
        let feature = FeatureIndex::new(0).expect("feature index");
        let build = |count: usize| {
            let trees = (0..count)
                .map(|index| {
                    let value = f64::from(u32::try_from(index).expect("index fits in u32"));
                    let border = Border::new(value).expect("border");
                    ObliviousTree::new(
                        vec![Split::float(feature, border, NanMode::Min)],
                        vec![0.0, 1.0],
                    )
                    .expect("tree")
                })
                .collect();
            Model::new(ModelParts {
                trees,
                features: FeatureMap::new(vec![(FeatureKind::Float(NanMode::Min), None)]),
                scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale"),
                loss: Loss::Rmse,
                ctr_features: Vec::new(),
                ctr_tables: Vec::new(),
                estimated: Vec::new(),
                text: None,
            })
            .expect("model is valid")
        };
        let fits = build(65_536);
        assert!(fits.float_kernel.is_some(), "65,536 borders keep the last u16 threshold");
        assert_eq!(fits.predict(&[65_536.5]).expect("score").to_bits(), 65_536.0_f64.to_bits());
        let over = build(65_537);
        assert!(over.float_kernel.is_none(), "65,537 borders exceed a u16 threshold");
        assert_eq!(over.predict(&[65_536.5]).expect("score").to_bits(), 65_537.0_f64.to_bits());
    }

    #[test]
    fn the_fast_path_matches_the_generic_kernel_bit_for_bit() {
        for case in [
            "float-shallow",
            "float-deep",
            "float-regression",
            "float-nan-min",
            "float-nan-max",
            "many-trees",
        ] {
            let directory = PathBuf::from(FIXTURE_DIR).join(case);
            let mut model =
                Model::from_path(directory.join("model.cbm")).expect("corpus model loads");
            let rows = read_rows(&directory.join("rows.tsv"));
            let fast: Vec<u64> =
                rows.iter().map(|row| model.predict(row).expect("fast score").to_bits()).collect();
            let batch = model
                .predict_many(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>())
                .expect("fast batch");
            for (row, score) in rows.iter().zip(&batch) {
                assert_eq!(model.predict(row).expect("fast score").to_bits(), score.to_bits());
            }

            model.float_kernel = None;
            for (row, expected) in rows.iter().zip(fast) {
                assert_eq!(
                    model.predict(row).expect("generic score").to_bits(),
                    expected,
                    "{case} diverged on the fast path"
                );
            }
        }
    }

    /// 300 trees over 120 features with every `NaN` treatment.
    fn level_model(dimension: usize) -> Model {
        let mode = |flat: usize| if flat.is_multiple_of(2) { NanMode::Min } else { NanMode::Max };
        let trees = (0..300_u16).map(|tree| {
            let splits = (0..=tree % 7).map(|position| {
                let flat = usize::from((tree * 31 + position * 17) % 120);
                let border = Border::new(f64::from(tree % 5) - 2.0).expect("border");
                Split::float(FeatureIndex::new(flat).expect("feature"), border, mode(flat))
            });
            let splits: Vec<Split> = splits.collect();
            let values = u32::try_from(dimension << splits.len()).expect("a small tree");
            let leaves = (0..values).map(|leaf| f64::from(leaf) / f64::from(tree + 3)).collect();
            ObliviousTree::with_dimension(splits, leaves, dimension).expect("tree")
        });
        Model::new(ModelParts {
            trees: trees.collect(),
            features: FeatureMap::new(
                (0..120).map(|flat| (FeatureKind::Float(mode(flat)), None)).collect(),
            ),
            scale_and_bias: ScaleAndBias::with_bias(1.0, vec![0.0; dimension]).expect("scale"),
            loss: if dimension == 1 { Loss::Rmse } else { Loss::MultiClass },
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn a_model_with_few_trees_keeps_the_walk() {
        let directory = PathBuf::from(FIXTURE_DIR);
        for (case, chosen) in [("float-nan-min", false), ("many-trees", true)] {
            let model =
                Model::from_path(directory.join(case).join("model.cbm")).expect("corpus model");
            let kernel = model.float_kernel.as_ref().expect("the kernel is built");
            assert_eq!(kernel.has_levels(), chosen, "{case}");
        }
    }

    #[test]
    fn the_levels_match_the_walk_and_every_batch_bit_for_bit() {
        let special = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 1e300];
        let rows: Vec<Vec<f64>> = (0..40_usize)
            .map(|row| {
                let value = |flat: usize| {
                    let place = (row * 13 + flat * 7) % 29;
                    let half = f64::from(u32::try_from(place).expect("small")) / 2.0 - 5.0;
                    special.get(place).copied().unwrap_or(half)
                };
                (0..120).map(value).collect()
            })
            .collect();
        let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        for dimension in [1, 3] {
            let model = level_model(dimension);
            let mut walk = model.clone();
            let kernel = walk.float_kernel.as_mut().expect("the kernel is built");
            assert!(kernel.levels.take().is_some(), "the levels are chosen");
            let expected: Vec<u64> = rows
                .iter()
                .flat_map(|row| walk.predict_vector(row).expect("the walk"))
                .map(f64::to_bits)
                .collect();
            for count in [1, 7, 8, 15, 16, 17, 40] {
                let mut scores = Vec::new();
                let mut batch = model.batch().expect("the batch");
                let few = rows.get(..count).expect("enough rows");
                batch.predict_vector_many(few, &mut scores).expect("the rows are valid");
                let scores: Vec<u64> = scores.into_iter().map(f64::to_bits).collect();
                assert_eq!(Some(scores.as_slice()), expected.get(..count * dimension), "{count}");
            }
        }
    }

    fn read_rows(path: &std::path::Path) -> Vec<Vec<f64>> {
        std::fs::read_to_string(path)
            .expect("rows are readable")
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| {
                line.split('\t')
                    .map(|field| field.parse::<f64>().expect("field is a float"))
                    .collect()
            })
            .collect()
    }
}
