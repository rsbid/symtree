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

use crate::error::{Error, FormatError, ShapeError};
use crate::limits::MAX_DEPTH;
use crate::model::{FeatureMap, Leaves, Split, TreeLayout};
use crate::row::Row;
use crate::types::{FeatureIndex, FeatureKind, NanMode, narrow_to_f32};

/// Used float features a single-row call may binarize without allocating.
///
/// A larger model falls back to the generic kernel rather than allocating in
/// [`crate::Model::predict`]; `predict_many` is unaffected because it may reuse
/// one buffer for the batch.
pub(crate) const STACK_BINS: usize = 64;

/// One split after binarization: a slot into the row bins and a threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FastSplit {
    slot: u8,
    threshold: u32,
}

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
    slots: Vec<usize>,
    /// Sorted unique borders for each slot; a bin is the count below the value.
    borders: Vec<Vec<f32>>,
    /// NaN treatment for each slot.
    nan_modes: Vec<NanMode>,
    /// One entry per tree, in model order.
    trees: Vec<FastTree>,
}

/// Collects the borders each float feature is split on, then flattens the trees.
struct Builder<'features> {
    kinds: &'features [FeatureKind],
    flat_to_slot: Vec<Option<u32>>,
    slots: Vec<usize>,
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
        self.slots.push(flat);
        self.borders.push(Vec::new());
        self.nan_modes.push(nan_mode);
        Some(slot)
    }

    fn finish(mut self, trees: &[TreeLayout]) -> Option<FloatKernel> {
        if self.slots.len() > STACK_BINS {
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

        Some(FloatKernel {
            slots: self.slots,
            borders: self.borders,
            nan_modes: self.nan_modes,
            trees: fast_trees,
        })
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
                slot: u8::try_from(slot).ok()?,
                threshold: u32::try_from(threshold).ok()?,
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

    /// Number of distinct float features the kernel binarizes per row.
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Binarizes the row into `bins`, selects a leaf in every tree and sums.
    pub(crate) fn sum(
        &self,
        values: &[f64],
        leaves: Leaves<'_>,
        bins: &mut [u32],
    ) -> Result<f64, Error> {
        self.fill_bins(values, bins)?;
        self.sum_bins(bins, leaves)
    }

    /// Select a leaf in every tree from bins that [`Self::fill_bins`] or
    /// [`Self::fill_bins_features`] has filled, and sum the tree leaves.
    pub(crate) fn sum_bins(&self, bins: &[u32], leaves: Leaves<'_>) -> Result<f64, Error> {
        if self.trees.len() != leaves.tree_count() {
            return Err(FormatError::TreeShape.into());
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
        for (tree_index, fast) in self.trees.iter().enumerate() {
            let tree_leaves = leaves.tree(tree_index).ok_or(FormatError::TreeShape)?;
            let index = leaf_index_of(fast, bins)?;
            let start = index.checked_mul(N).ok_or(FormatError::TreeShape)?;
            let end = start.checked_add(N).ok_or(FormatError::TreeShape)?;
            let block = tree_leaves.get(start..end).ok_or(FormatError::TreeShape)?;
            for (sum, value) in sums.iter_mut().zip(block) {
                *sum += *value;
            }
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

    pub(crate) fn fill_bins(&self, values: &[f64], bins: &mut [u32]) -> Result<(), Error> {
        for (slot, flat) in self.slots.iter().enumerate() {
            let value =
                values.get(*flat).copied().ok_or(ShapeError::FeatureType { index: *flat })?;
            self.fill_slot(slot, value, bins)?;
        }
        Ok(())
    }

    /// Binarize the float features a mixed row uses, reading them through the
    /// typed row interface.
    pub(crate) fn fill_bins_features(&self, row: &impl Row, bins: &mut [u32]) -> Result<(), Error> {
        for (slot, flat) in self.slots.iter().enumerate() {
            let feature = FeatureIndex::new(*flat)?;
            let value = row.float(feature)?;
            self.fill_slot(slot, value, bins)?;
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

fn leaf_index_of(tree: &FastTree, bins: &[u32]) -> Result<usize, Error> {
    let mut index = 0_usize;
    for (position, split) in tree.splits.iter().take(usize::from(tree.depth)).enumerate() {
        let bin = *bins.get(usize::from(split.slot)).ok_or(FormatError::TreeShape)?;
        index |= usize::from(bin > split.threshold) << position;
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
    fn a_model_with_more_than_the_stack_bins_falls_back() {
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
        assert!(model.float_kernel.is_none());
        assert_eq!(model.predict(&[1.0; 65]).expect("score").to_bits(), 65.0_f64.to_bits());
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
