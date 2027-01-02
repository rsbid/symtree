//! A reusable batch scorer.
//!
//! The per-row kernel evaluates every split of every tree. A batch can do the
//! tree-independent work once per row — float bins, category hashes, CTR
//! projections and table lookups — and it can order the remaining work so that
//! one tree's leaf block is read once per row block instead of once per row.
//!
//! [`Batch`] scores rows in blocks. The plan groups split conditions by their
//! input: a feature contributes one byte bin per row, even when many trees
//! split it at different borders. Plans that exceed the byte-bin limits use
//! one column per distinct split condition. In either case the tree loop is
//! "tree outside, rows inside": a tree's leaves are reused within the block.
//!
//! The arithmetic is unchanged: the same CTR table and formula, the same `f32`
//! narrowing and strict comparison, and each row is still summed over the trees
//! in model order. Only the loop order and the redundant work are different.

use crate::border_rows::{BorderRows, FloatColumn};
use crate::ctr::{CtrFeature, CtrTable, UsedCtr, group_ctr};
use crate::error::{Error, FormatError, ShapeError};
use crate::features::Features;
use crate::float_batch::FloatBatch;
use crate::float_bins::{FloatCells, GROUP_ROWS};
use crate::float_kernel::{FloatKernel, STACK_BINS};
use crate::leaf_sum::{add_leaf_vectors, add_leaves};
use crate::levels::Levels;
use crate::model::{Leaves, Model, Split};
use crate::predict::RowScratch;
use crate::row::{FeatureRow, FloatRow, Row};
use crate::strips::{StripSplit, Strips};
use crate::types::{FeatureIndex, NanMode, narrow_to_f32};

/// Smallest batch that pays for building the split plan.
///
/// Below it the public `*_many` methods keep the per-row loop: a plan is
/// proportional to the model, not to the batch, so for a few rows it would cost
/// more than it saves.
pub(crate) const BATCH_MIN_ROWS: usize = 64;

/// Fewer rows than this are scored one by one by a large model with a fast
/// single-row path: a block pays for its columns and for a pass over every
/// tree, and a few rows do not return that.
pub(crate) const FEW_ROWS: usize = 8;

/// The same for a model with categories whose leaves miss the cache: a block
/// reads the leaves of one tree together.
const FEW_LARGE_ROWS: usize = 3;

/// Most bytes of leaves of a model with categories that keeps [`FEW_ROWS`].
const FEW_ROWS_LEAF_BYTES: usize = 4 * 1024 * 1024;

/// The same for a small model with categories: a block has little to pay for.
const FEW_SMALL_ROWS: usize = 5;

/// The same for a small model with texts. Most of its work is the tokenizer's,
/// which both ways do alike.
const FEW_TEXT_ROWS: usize = 4;

/// The same for a model whose single row is scored by levels, which takes less
/// time than a walk over the trees.
pub(crate) const FEW_ROWS_BY_LEVELS: usize = 16;

/// Largest row block; more rows do not improve the leaf reuse.
const BLOCK_MAX: usize = 8192;

/// Byte budget for the predicate columns of one block.
const BITS_BUDGET: usize = 256 * 1024;

/// Byte budget for the per-row sums of one block (the caller's output slice).
const SUMS_BUDGET: usize = 1024 * 1024;

/// Leaf values larger than this no longer fit a small cache, so the per-row
/// kernel refetches them for every row and the blocked path pays off.
const LEAF_BUDGET: usize = 256 * 1024;

impl Model {
    /// A reusable batch scorer for this model.
    ///
    /// The returned [`Batch`] reuses a compiled model plan when available and
    /// otherwise builds its plan on first use. Scratch buffers are reused
    /// across calls. Predictions are identical to the
    /// single-row methods, bit for bit; the convenience `*_many` methods use the
    /// same plan for a batch of 64 rows or more.
    ///
    /// # Errors
    ///
    /// This call cannot fail for a model built by a reader; a model whose trees
    /// cannot be planned reports [`Error::Format`] from the scoring method.
    pub fn batch(&self) -> Result<Batch<'_>, Error> {
        Ok(Batch::new(self))
    }

    /// Whether the blocked path is expected to beat the per-row kernel.
    ///
    /// A float-only model whose kernel fits the stack bins and whose leaves
    /// stay in cache keeps the kernel: the leaves are cheap to refetch and the
    /// block only adds predicate bookkeeping. Any category or text feature, a
    /// model without a fast kernel, or a leaf array larger than the cache
    /// budget uses the blocked path.
    #[must_use]
    pub(crate) fn uses_blocked_batch(&self) -> bool {
        let kernel_fits =
            self.float_kernel.as_ref().is_some_and(|kernel| kernel.slot_count() <= STACK_BINS);
        !kernel_fits
            || self.features().has_categories()
            || self.features().has_text()
            || self.leaf_bytes() > LEAF_BUDGET
    }

    /// Fewer mixed rows than this take less time one by one than as a block.
    fn few_feature_rows(&self) -> usize {
        if self.dimension() != 1_usize {
            return 0;
        }
        if let Some(kernel) = &self.float_kernel {
            return kernel.few_rows(1);
        }
        if let Some(row) = &self.quantized_row {
            if row.counts_by_levels() {
                return FEW_ROWS_BY_LEVELS;
            }
            let large = self.leaf_bytes() > FEW_ROWS_LEAF_BYTES;
            return if large { FEW_LARGE_ROWS } else { FEW_ROWS };
        }
        match (self.feature_kernel.is_some(), self.features().has_text()) {
            (true, false) => FEW_SMALL_ROWS,
            (true, true) => FEW_TEXT_ROWS,
            (false, _) => 0,
        }
    }

    /// Whether a float-only model may take the compact float batch kernel.
    ///
    /// The kernel builds its own plan from the float splits; this cheap check
    /// lets the convenience batch methods choose the batch path without
    /// building it twice.
    #[must_use]
    pub(crate) fn uses_float_batch(&self) -> bool {
        self.features().first_non_float().is_none()
            && self
                .tree_slices()
                .iter()
                .all(|tree| tree.splits().len() <= crate::float_batch::MAX_DEPTH)
    }
}

/// A reusable batch scorer with one lazily built plan and one set of scratch
/// buffers.
///
/// Every method writes into a caller-owned [`Vec`], which keeps its capacity
/// across calls. A scalar prediction appends one value per row; a vector
/// prediction appends one row-major block of
/// [`Model::dimension`](crate::Model::dimension) values per row.
///
/// ```
/// use symtree::{Features, Model};
///
/// # fn score(model: &Model, rows: &[Features]) -> Result<(), symtree::Error> {
/// let mut batch = model.batch()?;
/// let mut scores = Vec::new();
/// batch.predict_many_features(rows, &mut scores)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Batch<'model> {
    model: &'model Model,
    plan: Option<Plan>,
    scratch: Scratch,
    kernel: Option<&'model FloatKernel>,
    /// Compact byte-index kernel state for float-only models whose trees fit.
    compact: CompactState<'model>,
    /// Whether float rows should use the blocked plan. A small float model
    /// keeps the per-row kernel; a large leaf array or any category/text
    /// feature uses the block.
    blocked: bool,
    /// Fewer rows of floats than this are scored one by one.
    few_float_rows: usize,
    /// Fewer mixed rows than this are scored one by one.
    few_feature_rows: usize,
    /// Scratch of the single-row path, which scores a few rows.
    row: RowScratch,
}

/// The lazy state of the compact float batch kernel.
#[derive(Debug)]
enum CompactState<'model> {
    Untried,
    Unsupported,
    Ready(Box<FloatBatch<'model>>),
}

impl<'model> Batch<'model> {
    fn new(model: &'model Model) -> Self {
        let kernel = model.float_kernel.as_ref();
        let blocked = model.uses_blocked_batch();
        Self {
            model,
            plan: None,
            scratch: Scratch::default(),
            kernel,
            compact: CompactState::Untried,
            blocked,
            few_float_rows: kernel.map_or(0, |kernel| kernel.few_rows(model.dimension())),
            few_feature_rows: model.few_feature_rows(),
            row: RowScratch::default(),
        }
    }

    /// Score float rows and append one value per row to `scores`.
    ///
    /// The vector is cleared and resized, so its capacity is reused.
    ///
    /// # Errors
    ///
    /// Returns the same shape errors as
    /// [`Model::predict`](crate::Model::predict) for the first bad row, and
    /// [`ShapeError::ScalarOutput`] when the model produces more than one value
    /// per row.
    pub fn predict_many(&mut self, rows: &[&[f64]], scores: &mut Vec<f64>) -> Result<(), Error> {
        self.model.require_scalar()?;
        scores.clear();
        scores.resize(rows.len(), 0.0_f64);
        self.score_float(rows, scores.as_mut_slice(), 1)
    }

    /// Score mixed rows and append one value per row to `scores`.
    ///
    /// # Errors
    ///
    /// Returns the same shape errors as
    /// [`Model::predict_features`](crate::Model::predict_features) for the first
    /// bad row, and [`ShapeError::ScalarOutput`] on a vector model.
    pub fn predict_many_features(
        &mut self,
        rows: &[Features],
        scores: &mut Vec<f64>,
    ) -> Result<(), Error> {
        self.model.require_scalar()?;
        scores.clear();
        scores.resize(rows.len(), 0.0_f64);
        self.score_features(rows, scores.as_mut_slice(), 1)
    }

    /// Score float rows and append one row-major vector per row to `scores`.
    ///
    /// The vector holds `rows.len() * dimension` values.
    ///
    /// # Errors
    ///
    /// Returns the same shape errors as
    /// [`Model::predict_vector`](crate::Model::predict_vector) for the first bad
    /// row.
    pub fn predict_vector_many(
        &mut self,
        rows: &[&[f64]],
        scores: &mut Vec<f64>,
    ) -> Result<(), Error> {
        let dimension = self.model.dimension();
        resize_vectors(self.model, rows.len(), scores)?;
        self.score_float(rows, scores.as_mut_slice(), dimension)
    }

    /// Score mixed rows and append one row-major vector per row to `scores`.
    ///
    /// # Errors
    ///
    /// Returns the same shape errors as
    /// [`Model::predict_vector_features`](crate::Model::predict_vector_features)
    /// for the first bad row.
    pub fn predict_vector_many_features(
        &mut self,
        rows: &[Features],
        scores: &mut Vec<f64>,
    ) -> Result<(), Error> {
        let dimension = self.model.dimension();
        resize_vectors(self.model, rows.len(), scores)?;
        self.score_features(rows, scores.as_mut_slice(), dimension)
    }

    fn score_float(
        &mut self,
        rows: &[&[f64]],
        scores: &mut [f64],
        dimension: usize,
    ) -> Result<(), Error> {
        if scores.len() != rows.len().checked_mul(dimension).ok_or(FormatError::LimitExceeded)? {
            return Err(FormatError::TreeShape.into());
        }
        if rows.len() < self.few_float_rows {
            return self.score_float_kernel(rows, scores, dimension);
        }
        if matches!(self.compact, CompactState::Untried) {
            self.compact = FloatBatch::new(self.model)?
                .map_or(CompactState::Unsupported, |compact| {
                    CompactState::Ready(Box::new(compact))
                });
        }
        if let CompactState::Ready(compact) = &mut self.compact {
            return compact.score(rows, scores, dimension);
        }
        if !self.blocked {
            return self.score_float_kernel(rows, scores, dimension);
        }
        self.score_blocks(rows, scores, dimension)
    }

    fn score_blocks<T: BatchRow>(
        &mut self,
        rows: &[T],
        scores: &mut [f64],
        dimension: usize,
    ) -> Result<(), Error> {
        let stride = self.begin_blocks(dimension, rows.len())?;
        let model = self.model;
        for (start, end) in blocks(rows.len(), stride) {
            let target = scores
                .get_mut(start.saturating_mul(dimension)..end.saturating_mul(dimension))
                .ok_or(FormatError::TreeShape)?;
            let block = rows.get(start..end).ok_or(FormatError::TreeShape)?;
            self.prepare_block(block, stride)?;
            self.accumulate_block(&mut BlockTarget {
                output: target,
                dimension,
                len: end - start,
                stride,
            })?;
            apply_scale_and_bias(model, target, dimension)?;
        }
        Ok(())
    }

    /// The per-row kernel for a float model whose leaves stay in cache; it
    /// reuses one bin buffer and writes into the caller's output.
    fn score_float_kernel(
        &mut self,
        rows: &[&[f64]],
        scores: &mut [f64],
        dimension: usize,
    ) -> Result<(), Error> {
        let model = self.model;
        let Some(kernel) = self.kernel else {
            return Err(FormatError::TreeShape.into());
        };
        self.scratch.bins.resize(kernel.slot_count(), 0);
        for (index, values) in rows.iter().enumerate() {
            model.check_float_row(values)?;
            if dimension == 1 {
                let raw =
                    kernel.sum(&FloatRow::new(values), model.leaves(), &mut self.scratch.bins)?;
                let target = scores.get_mut(index).ok_or(FormatError::TreeShape)?;
                *target = model.scale_and_bias().apply(raw);
                continue;
            }
            let start = index.checked_mul(dimension).ok_or(FormatError::TreeShape)?;
            let end = start.checked_add(dimension).ok_or(FormatError::TreeShape)?;
            let target = scores.get_mut(start..end).ok_or(FormatError::TreeShape)?;
            target.fill(0.0_f64);
            kernel.score_vector(&FloatRow::new(values), model.leaves(), target)?;
            model.scale_and_bias().apply_into(target)?;
        }
        Ok(())
    }

    fn score_features(
        &mut self,
        rows: &[Features],
        scores: &mut [f64],
        dimension: usize,
    ) -> Result<(), Error> {
        if scores.len() != rows.len().checked_mul(dimension).ok_or(FormatError::LimitExceeded)? {
            return Err(FormatError::TreeShape.into());
        }
        if rows.len() < self.few_feature_rows {
            for (row, score) in rows.iter().zip(scores) {
                *score = self.model.predict_features_with(row, &mut self.row)?;
            }
            return Ok(());
        }
        self.score_blocks(rows, scores, dimension)
    }

    /// Build the split plan on first use.
    fn ensure_plan(&mut self) -> Result<&Plan, Error> {
        if let Some(kernel) = &self.model.quantized_row {
            return Ok(&kernel.plan);
        }
        if self.plan.is_none() {
            self.plan = Some(Plan::build(self.model)?);
        }
        self.plan.as_ref().ok_or(Error::Format(FormatError::TreeShape))
    }

    /// Size the scratch for one block and return the stride every row uses.
    fn begin_blocks(&mut self, dimension: usize, rows: usize) -> Result<usize, Error> {
        let columns = self.ensure_plan()?.column_count();
        let stride = block_rows(columns, dimension, rows);
        let bits = columns.checked_mul(stride).ok_or(FormatError::LimitExceeded)?;
        self.scratch.bits.clear();
        self.scratch.bits.resize(bits, 0);
        if self.model.max_depth() <= 8 {
            self.scratch.byte_indexes.clear();
            self.scratch.byte_indexes.resize(stride, 0);
        } else {
            self.scratch.wide_indexes.clear();
            self.scratch.wide_indexes.resize(stride, 0);
        }
        Ok(stride)
    }

    /// Write the columns of one block.
    ///
    /// The rows are checked before their floats are read by columns, so the
    /// first bad row still gives the error.
    fn prepare_block<T: BatchRow>(&mut self, rows: &[T], stride: usize) -> Result<(), Error> {
        for (number, group) in rows.chunks(GROUP_ROWS).enumerate() {
            let position = BlockPosition { index: number * GROUP_ROWS, stride };
            let plan = active_plan(self.model, self.plan.as_ref())?;
            for row in group {
                row.check(self.model)?;
                plan.check_nan(&row.view())?;
            }
            write_float_columns(plan, group, &mut self.scratch.bits, position)?;
            for (offset, row) in group.iter().enumerate() {
                let position = BlockPosition { index: position.index + offset, stride };
                self.prepare_row(&row.view(), position)?;
            }
        }
        Ok(())
    }

    /// Evaluate the predicates of one row and write its column bytes. Float
    /// columns of a quantized plan are written by [`write_float_columns`].
    fn prepare_row(&mut self, row: &impl Row, position: BlockPosition) -> Result<(), Error> {
        let plan = active_plan(self.model, self.plan.as_ref())?;
        if plan.columns.quantized().is_none() {
            prepare_floats(plan, &mut self.scratch, row)?;
        }
        prepare_categories(plan, &mut self.scratch, row)?;
        prepare_ctr(self.model, plan, &mut self.scratch, row)?;
        self.model.text_outputs(row, &mut self.scratch.estimated)?;
        write_bits(plan, &mut self.scratch, position)
    }

    /// Sum one block "tree outside, rows inside": a tree's leaf block is read
    /// once for the whole block, and every row still accumulates trees in order.
    fn accumulate_block(&mut self, block: &mut BlockTarget<'_>) -> Result<(), Error> {
        let model = self.model;
        let plan = active_plan(model, self.plan.as_ref())?;
        let Scratch { bits, byte_indexes, wide_indexes, .. } = &mut self.scratch;
        if model.max_depth() <= 8 {
            let indexes = byte_indexes.get_mut(..block.len).ok_or(FormatError::TreeShape)?;
            let mut columns = Columns { bits: bits.as_slice(), indexes, stride: block.stride };
            accumulate_trees(model, plan, block, &mut columns)
        } else {
            let indexes = wide_indexes.get_mut(..block.len).ok_or(FormatError::TreeShape)?;
            let mut columns = Columns { bits: bits.as_slice(), indexes, stride: block.stride };
            accumulate_trees(model, plan, block, &mut columns)
        }
    }
}

/// A row of a batch as the caller passes it.
trait BatchRow {
    fn check(&self, model: &Model) -> Result<(), ShapeError>;

    fn view(&self) -> impl Row;
}

impl BatchRow for &[f64] {
    fn check(&self, model: &Model) -> Result<(), ShapeError> {
        model.check_float_row(self)
    }

    fn view(&self) -> impl Row {
        FloatRow::new(self)
    }
}

impl BatchRow for Features {
    fn check(&self, model: &Model) -> Result<(), ShapeError> {
        model.check_feature_row(self)
    }

    fn view(&self) -> impl Row {
        FeatureRow::new(self)
    }
}

/// Out of line, so the loop over the rows has the registers to itself.
#[inline(never)]
fn accumulate_trees<I: LeafIndex>(
    model: &Model,
    plan: &Plan,
    block: &mut BlockTarget<'_>,
    columns: &mut Columns<'_, I>,
) -> Result<(), Error> {
    let leaves = model.leaves();
    for tree in 0..model.trees() {
        columns.tree(plan, tree)?;
        if I::NARROW && block.dimension == 1 {
            if let Some(window) = leaves.window::<256>(tree) {
                add_leaves(window, columns.indexes, &mut *block.output)?;
                continue;
            }
        }
        let leaf_values = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
        gather(leaf_values, &*columns.indexes, &mut *block.output, block.dimension)?;
    }
    Ok(())
}

fn active_plan<'plan>(
    model: &'plan Model,
    batch: Option<&'plan Plan>,
) -> Result<&'plan Plan, FormatError> {
    model.quantized_row.as_ref().map(|kernel| &kernel.plan).or(batch).ok_or(FormatError::TreeShape)
}

fn resize_vectors(model: &Model, rows: usize, scores: &mut Vec<f64>) -> Result<(), Error> {
    let total = rows.checked_mul(model.dimension()).ok_or(FormatError::LimitExceeded)?;
    scores.clear();
    scores.resize(total, 0.0_f64);
    Ok(())
}

/// The post-processing is the same two-step `scale * raw + bias` as the
/// single-row path; it runs once per block, after the tree order is complete.
fn apply_scale_and_bias(model: &Model, target: &mut [f64], dimension: usize) -> Result<(), Error> {
    if dimension == 1 {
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

/// The row ranges of one batch, each at most `stride` rows long.
fn blocks(rows: usize, stride: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows).step_by(stride.max(1)).map(move |start| {
        let end = start.saturating_add(stride).min(rows);
        (start, end)
    })
}

/// Rows per block: bounded by the predicate columns and by the sums.
fn block_rows(predicates: usize, dimension: usize, rows: usize) -> usize {
    if rows == 0 {
        return 1;
    }
    let by_bits = BITS_BUDGET.checked_div(predicates).unwrap_or(BLOCK_MAX);
    let by_sums = SUMS_BUDGET / size_of::<f64>().saturating_mul(dimension.max(1));
    by_bits.min(by_sums).clamp(1, BLOCK_MAX).min(rows)
}

/// A float feature and its `NaN` treatment: one bin per row.
#[derive(Debug, Clone)]
struct FloatSlot {
    flat: FeatureIndex,
    nan_mode: NanMode,
    borders: Vec<f32>,
}

/// One distinct split condition. CatBoost shares splits between trees, so a
/// predicate is evaluated once per row and every tree reads the same bit.
///
/// A border is stored as its `f32` bits so the enum is `Ord` and can be
/// deduplicated without a hash map; `f32::from_bits` restores the exact value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Predicate {
    Float { slot: usize, threshold: u32 },
    OneHot { slot: usize, value: u32 },
    Ctr { value: usize, border: u32 },
    Estimated { slot: usize, border: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinSource {
    Float(usize),
    OneHot(usize),
    Ctr(usize),
    Estimated(usize),
}

impl Predicate {
    const fn source(self) -> BinSource {
        match self {
            Self::Float { slot, .. } => BinSource::Float(slot),
            Self::OneHot { slot, .. } => BinSource::OneHot(slot),
            Self::Ctr { value, .. } => BinSource::Ctr(value),
            Self::Estimated { slot, .. } => BinSource::Estimated(slot),
        }
    }

    const fn key(self) -> u32 {
        match self {
            Self::Float { threshold, .. } => threshold,
            Self::OneHot { value, .. } => value,
            Self::Ctr { border, .. } | Self::Estimated { border, .. } => border,
        }
    }
}

/// One byte column per used float, category, CTR or estimated value.
#[derive(Debug, Clone)]
struct Quantized {
    /// The float columns; they come before the others.
    floats: usize,
    bins: Vec<Bin>,
    splits: Vec<BinSplit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarWalk {
    General,
    Numeric6,
    Numeric8,
}

/// The column codes of every bucket of one CTR table, computed at load: a row
/// then reads bytes that lie together in place of a division and a search for
/// each CTR of the table.
#[derive(Debug, Clone)]
struct TableCodes {
    /// The column of each CTR of the table.
    columns: Vec<u32>,
    /// `columns.len()` codes per bucket, the last row for a hash not in the table.
    codes: Vec<u8>,
    buckets: usize,
}

/// One CTR of a table: the column it fills and what its code is computed from.
struct CtrColumn<'model> {
    column: u32,
    feature: &'model CtrFeature,
    bin: &'model Bin,
}

impl TableCodes {
    /// The codes of every table of the plan, or nothing when they take more than `budget` bytes.
    fn for_plan(
        model: &Model,
        plan: &Plan,
        quantized: &Quantized,
        budget: usize,
    ) -> Option<Vec<Self>> {
        let mut columns: Vec<Vec<_>> = plan.tables.iter().map(|_table| Vec::new()).collect();
        for (column, bin) in quantized.bins.iter().enumerate() {
            let BinSource::Ctr(slot) = bin.source else { continue };
            let used = plan.used_ctr.get(slot)?;
            let feature = model.ctr_feature(used.feature).ok()?;
            let column = u32::try_from(column).ok()?;
            columns.get_mut(used.table)?.push(CtrColumn { column, feature, bin });
        }
        let mut left = budget;
        let mut tables = Vec::with_capacity(plan.tables.len());
        for ((table, _projection), used) in plan.tables.iter().zip(&columns) {
            let table = Self::new(model.ctr_table(*table).ok()?, used, left)?;
            left = left.saturating_sub(table.codes.len());
            tables.push(table);
        }
        Some(tables)
    }

    fn new(table: &CtrTable, used: &[CtrColumn<'_>], budget: usize) -> Option<Self> {
        let buckets = table.buckets();
        let total = buckets.checked_add(1)?.checked_mul(used.len())?;
        if total > budget {
            return None;
        }
        let mut codes = Vec::new();
        codes.try_reserve_exact(total).ok()?;
        for bucket in (0..buckets).map(Some).chain([None]) {
            for ctr in used {
                let code = ctr.bin.numeric_code(table.value(ctr.feature, bucket));
                codes.push(u8::try_from(code).ok()?);
            }
        }
        Some(Self { columns: used.iter().map(|ctr| ctr.column).collect(), codes, buckets })
    }

    fn write(&self, bucket: Option<usize>, cells: &mut [u8]) -> Result<(), FormatError> {
        let width = self.columns.len();
        let start = bucket.unwrap_or(self.buckets) * width;
        let codes = self.codes.get(start..start + width).ok_or(FormatError::TreeShape)?;
        for (column, code) in self.columns.iter().zip(codes) {
            let column = usize::try_from(*column).map_err(|_error| FormatError::TreeShape)?;
            *cells.get_mut(column).ok_or(FormatError::TreeShape)? = *code;
        }
        Ok(())
    }
}

/// The splits of a model as ranges of codes, which the strips and the levels
/// are built from.
struct SplitRanges {
    trees: usize,
    /// The largest code of every column.
    codes: Vec<usize>,
    splits: Vec<StripSplit>,
}

impl SplitRanges {
    fn new(plan: &Plan, quantized: &Quantized) -> Option<Self> {
        let codes = quantized
            .bins
            .iter()
            .map(|bin| match bin.source {
                BinSource::Float(slot) => Some(plan.float_slots.get(slot)?.borders.len()),
                BinSource::OneHot(_) | BinSource::Ctr(_) | BinSource::Estimated(_) => {
                    Some(bin.keys.len())
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let mut splits = Vec::with_capacity(quantized.splits.len());
        for (tree, range) in plan.tree_offsets.windows(2).enumerate() {
            let [start, end] = range else { return None };
            for (position, split) in quantized.splits.get(*start..*end)?.iter().enumerate() {
                splits.push(split.strip(tree, position, &codes)?);
            }
        }
        Some(Self { trees: plan.tree_offsets.len().checked_sub(1)?, codes, splits })
    }

    /// The levels, when they cost less than a walk over the splits.
    fn levels(&self, budget: usize) -> Option<Levels> {
        Levels::new(self.trees, &self.splits, budget)
            .filter(|levels| levels.cost() < self.splits.len())
    }
}

/// The strips of a model, by the width of its deepest leaf index.
#[derive(Debug, Clone)]
enum RowStrips {
    Byte(Strips<u8>),
    Word(Strips<u16>),
}

impl RowStrips {
    fn new(ranges: &SplitRanges, budget: usize) -> Option<Self> {
        let SplitRanges { trees, codes, splits } = ranges;
        if splits.iter().all(|split| split.position < 8) {
            return Strips::new(*trees, codes, splits, budget).map(Self::Byte);
        }
        Strips::new(*trees, codes, splits, budget).map(Self::Word)
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Byte(strips) => strips.bytes(),
            Self::Word(strips) => strips.bytes(),
        }
    }

    /// Whether the strips cost this row less than a walk over that many splits.
    fn pays(&self, codes: &[u8], splits: usize) -> bool {
        // A chunk counts in one byte, which the compiler turns into wide additions.
        let active = codes
            .chunks(usize::from(u8::MAX))
            .map(|chunk| chunk.iter().map(|code| u8::from(*code != 0)).sum::<u8>())
            .fold(0_usize, |total, count| total + usize::from(count));
        match self {
            Self::Byte(strips) => strips.pays(active, splits),
            Self::Word(strips) => strips.pays(active, splits),
        }
    }

    /// Sum the trees in model order.
    fn sum(&self, codes: &[u8], starts: &mut [u32], leaves: Leaves<'_>) -> Result<f64, Error> {
        let mut raw = 0.0_f64;
        let mut tree = 0_usize;
        let add = |index: usize| {
            raw += leaves.value(tree, index).ok_or(FormatError::TreeShape)?;
            tree += 1;
            Ok(())
        };
        match self {
            Self::Byte(strips) => strips.for_each_leaf(codes, starts, add)?,
            Self::Word(strips) => strips.for_each_leaf(codes, starts, add)?,
        }
        Ok(raw)
    }
}

#[derive(Debug, Clone)]
struct Bin {
    source: BinSource,
    /// Sorted category hashes, or borders stored as their exact `f32` bits.
    keys: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct BinSplit {
    column: u32,
    threshold: u8,
    one_hot: bool,
}

const _: () = assert!(size_of::<BinSplit>() == 8, "a compiled byte-bin split must fit eight bytes");

impl BinSplit {
    const fn matches(self, bin: u8) -> bool {
        if self.one_hot { bin == self.threshold } else { bin > self.threshold }
    }

    /// The split as the strips need it; `codes` holds the largest code of every column.
    fn strip(self, tree: usize, position: usize, codes: &[usize]) -> Option<StripSplit> {
        let column = usize::try_from(self.column).ok()?;
        let threshold = usize::from(self.threshold);
        let (first, last) = if self.one_hot {
            (threshold, threshold)
        } else {
            (threshold.checked_add(1)?, *codes.get(column)?)
        };
        Some(StripSplit { tree, position, column, first, last })
    }
}

impl Quantized {
    fn new(conditions: &[Predicate], tree_splits: &[usize]) -> Option<Self> {
        let mut bins = Vec::new();
        let mut predicates = Vec::with_capacity(conditions.len());
        for group in conditions.chunk_by(|left, right| left.source() == right.source()) {
            let source = group.first()?.source();
            if group.len() > usize::from(u8::MAX) {
                return None;
            }
            let column = u32::try_from(bins.len()).ok()?;
            let mut keys = Vec::new();
            if !matches!(source, BinSource::Float(_)) {
                keys.extend(group.iter().map(|predicate| predicate.key()));
            }
            if matches!(source, BinSource::Ctr(_) | BinSource::Estimated(_)) {
                keys.sort_unstable_by_key(|bits| float_order(*bits));
            }
            let one_hot = matches!(source, BinSource::OneHot(_));
            for (position, predicate) in group.iter().enumerate() {
                let threshold = quantized_threshold(*predicate, position, &keys)?;
                predicates.push(BinSplit { column, threshold, one_hot });
            }
            bins.push(Bin { source, keys });
        }
        let splits = tree_splits
            .iter()
            .map(|index| predicates.get(*index).copied())
            .collect::<Option<_>>()?;
        let floats = bins.iter().take_while(|bin| matches!(bin.source, BinSource::Float(_)));
        Some(Self { floats: floats.count(), bins, splits })
    }

    /// Write the columns of one row that are not float.
    fn write_bins(&self, scratch: &mut Scratch, position: BlockPosition) -> Result<(), Error> {
        let Scratch { cat_hashes, ctr_values, estimated, bits, .. } = scratch;
        let first = self.floats * position.stride + position.index;
        let cells = bits.iter_mut().skip(first).step_by(position.stride);
        for (bin, cell) in self.bins.iter().skip(self.floats).zip(cells) {
            let value = match bin.source {
                BinSource::Float(_) => return Err(FormatError::TreeShape.into()),
                BinSource::OneHot(slot) => {
                    let hash = cat_hashes.get(slot).ok_or(FormatError::TreeShape)?;
                    bin.category_code(*hash)
                }
                BinSource::Ctr(slot) => {
                    let value = *ctr_values.get(slot).ok_or(FormatError::TreeShape)?;
                    bin.numeric_code(value)
                }
                BinSource::Estimated(slot) => {
                    let value = *estimated.get(slot).ok_or(FormatError::TreeShape)?;
                    bin.numeric_code(value)
                }
            };
            *cell = u8::try_from(value).map_err(|_error| FormatError::LimitExceeded)?;
        }
        Ok(())
    }
}

/// Unsigned sort key for the same finite-float order as `f32::total_cmp`.
const fn float_order(bits: u32) -> u32 {
    if bits >> 31 == 0 { bits ^ (1 << 31) } else { !bits }
}

fn uniform_depth(tree_offsets: &[usize]) -> Option<usize> {
    let mut ranges = tree_offsets.windows(2);
    let [first, second] = ranges.next()? else { return None };
    let depth = second.checked_sub(*first)?;
    for range in ranges {
        let [start, end] = range else { return None };
        if end.checked_sub(*start)? != depth {
            return None;
        }
    }
    Some(depth)
}

fn quantized_threshold(condition: Predicate, position: usize, keys: &[u32]) -> Option<u8> {
    match condition {
        Predicate::Float { threshold, .. } => u8::try_from(threshold).ok(),
        Predicate::OneHot { .. } => u8::try_from(position + 1).ok(),
        Predicate::Ctr { border, .. } | Predicate::Estimated { border, .. } => {
            let rank =
                keys.binary_search_by_key(&float_order(border), |bits| float_order(*bits)).ok()?;
            u8::try_from(rank).ok()
        }
    }
}

impl Bin {
    fn category_code(&self, hash: u32) -> usize {
        self.keys.binary_search(&hash).map_or(0, |index| index + 1)
    }

    fn numeric_code(&self, value: f32) -> usize {
        self.keys.partition_point(|border| f32::from_bits(*border) < value)
    }
}

/// The model compiled for batch scoring.
#[derive(Debug, Clone)]
struct Plan {
    float_keys: Vec<FloatKey>,
    float_slots: Vec<FloatSlot>,
    cat_slots: Vec<FeatureIndex>,
    tree_offsets: Vec<usize>,
    projections: Vec<usize>,
    tables: Vec<(usize, usize)>,
    used_ctr: Vec<UsedCtr>,
    /// Float features whose `NaN` rejects a row.
    forbidden: Vec<FeatureIndex>,
    columns: SplitColumns,
}

#[derive(Debug, Clone)]
enum SplitColumns {
    /// Predicate indexes in model order, one column per distinct condition.
    Bits {
        splits: Vec<usize>,
        predicates: Vec<Predicate>,
    },
    Quantized(Quantized),
}

impl SplitColumns {
    const fn quantized(&self) -> Option<&Quantized> {
        match self {
            Self::Bits { .. } => None,
            Self::Quantized(plan) => Some(plan),
        }
    }
}

const QUANTIZED_STACK_COLUMNS: usize = 512;
const QUANTIZED_STACK_CTRS: usize = 128;

/// A row-local buffer that stays inline up to `N` and grows on the heap above it.
#[derive(Debug)]
enum ScratchBuffer<T, const N: usize> {
    Stack([T; N]),
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> ScratchBuffer<T, N> {
    fn new() -> Self {
        Self::Stack([T::default(); N])
    }

    fn slice(&mut self, len: usize) -> Result<&mut [T], Error> {
        if len <= N {
            if let Self::Stack(values) = self {
                return values.get_mut(..len).ok_or_else(|| FormatError::TreeShape.into());
            }
        }
        let replace = matches!(self, Self::Stack(_));
        if replace {
            let mut values = Vec::new();
            values.try_reserve_exact(len).map_err(|_error| FormatError::LimitExceeded)?;
            values.resize(len, T::default());
            *self = Self::Heap(values);
        }
        match self {
            Self::Heap(values) => {
                if values.len() < len {
                    values
                        .try_reserve(len.saturating_sub(values.len()))
                        .map_err(|_error| FormatError::LimitExceeded)?;
                    values.resize(len, T::default());
                }
                values.get_mut(..len).ok_or_else(|| FormatError::TreeShape.into())
            }
            Self::Stack(values) => {
                values.get_mut(..len).ok_or_else(|| FormatError::TreeShape.into())
            }
        }
    }
}

/// Row-local buffers of the quantized single-row kernel.
#[derive(Debug)]
pub(crate) struct QuantizedScratch {
    projection_hashes: ScratchBuffer<u64, QUANTIZED_STACK_CTRS>,
    buckets: ScratchBuffer<usize, QUANTIZED_STACK_CTRS>,
    ctr_values: ScratchBuffer<f32, QUANTIZED_STACK_CTRS>,
    bins: ScratchBuffer<u8, QUANTIZED_STACK_COLUMNS>,
    starts: ScratchBuffer<u32, QUANTIZED_STACK_COLUMNS>,
}

impl Default for QuantizedScratch {
    fn default() -> Self {
        Self {
            projection_hashes: ScratchBuffer::new(),
            buckets: ScratchBuffer::new(),
            ctr_values: ScratchBuffer::new(),
            bins: ScratchBuffer::new(),
            starts: ScratchBuffer::new(),
        }
    }
}

/// What one row is scored from: the model, the row and its text outputs.
pub(crate) struct QuantizedInput<'call, R> {
    model: &'call Model,
    row: &'call R,
    /// The text calcer outputs of the row; empty for a model without text.
    estimated: &'call [f32],
}

impl<'call, R> QuantizedInput<'call, R> {
    pub(crate) const fn new(model: &'call Model, row: &'call R, estimated: &'call [f32]) -> Self {
        Self { model, row, estimated }
    }
}

impl<R> Clone for QuantizedInput<'_, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R> Copy for QuantizedInput<'_, R> {}

pub(crate) struct QuantizedCall<'call, R> {
    input: QuantizedInput<'call, R>,
    output: &'call mut [f64],
    scratch: &'call mut QuantizedScratch,
}

impl<'call, R> QuantizedCall<'call, R> {
    pub(crate) const fn new(
        input: QuantizedInput<'call, R>,
        output: &'call mut [f64],
        scratch: &'call mut QuantizedScratch,
    ) -> Self {
        Self { input, output, scratch }
    }
}

/// Single-row counterpart of the columnar kernel for typed models.
#[derive(Debug, Clone)]
pub(crate) struct QuantizedRow {
    plan: Plan,
    /// Absent for a model whose strips are too large; its splits are walked.
    strips: Option<RowStrips>,
    /// Absent for a model with too few trees or too many columns.
    levels: Option<Levels>,
    /// Absent for a model whose bins are found one by one.
    borders: Option<BorderRows>,
    /// Absent for a model whose tables are too large; each CTR is computed.
    codes: Option<Vec<TableCodes>>,
    /// The scalar leaf walk selected when the model was loaded.
    walk: ScalarWalk,
}

impl QuantizedRow {
    /// `budget` is the most bytes the strips and the codes take together.
    pub(crate) fn new(model: &Model, budget: usize) -> Option<Self> {
        if !model.features().has_categories() && !model.features().has_text() {
            return None;
        }
        let keys = collect_keys(model).ok()?;
        // An unavailable fast plan must not change which models the reader accepts.
        let plan = Plan::build_from_keys(model, keys).ok()?;
        let quantized = plan.columns.quantized()?;
        // One-hot splits need equality even when all trees have the same depth.
        let walk = if quantized.bins.iter().any(|bin| matches!(bin.source, BinSource::OneHot(_))) {
            ScalarWalk::General
        } else {
            match uniform_depth(&plan.tree_offsets) {
                Some(6) => ScalarWalk::Numeric6,
                Some(8) => ScalarWalk::Numeric8,
                _ => ScalarWalk::General,
            }
        };
        let ranges = SplitRanges::new(&plan, quantized)?;
        let levels = ranges.levels(budget);
        let left = budget.saturating_sub(levels.as_ref().map_or(0, Levels::bytes));
        // The strips sum one value per tree.
        let scalar = model.dimension() == 1_usize;
        let strips = scalar.then(|| RowStrips::new(&ranges, left)).flatten();
        let left = left.saturating_sub(strips.as_ref().map_or(0, RowStrips::bytes));
        let codes = TableCodes::for_plan(model, &plan, quantized, left);
        // Few bytes for any model, so a budget of zero is all that stops them.
        let borders = if budget == 0 { None } else { border_rows(&plan, quantized) };
        let borders = borders.filter(BorderRows::counts);
        Some(Self { plan, strips, levels, borders, codes, walk })
    }

    /// Whether both the bins and the trees of a row take the faster way.
    const fn counts_by_levels(&self) -> bool {
        self.levels.is_some() && self.borders.is_some()
    }

    pub(crate) fn sum_with(
        &self,
        input: QuantizedInput<'_, impl Row>,
        scratch: &mut QuantizedScratch,
    ) -> Result<f64, Error> {
        let mut raw = 0.0_f64;
        self.score_with(QuantizedCall::new(input, std::slice::from_mut(&mut raw), scratch))?;
        Ok(raw)
    }

    pub(crate) fn score_with<R: Row>(&self, call: QuantizedCall<'_, R>) -> Result<(), Error> {
        let QuantizedCall { input, output, scratch } = call;
        let QuantizedInput { model, row, estimated } = input;
        let plan = &self.plan;
        let quantized = plan.columns.quantized().ok_or(FormatError::TreeShape)?;
        let QuantizedScratch { projection_hashes, buckets, ctr_values, bins, starts } = scratch;
        let hashes = projection_hashes.slice(plan.projections.len())?;
        let bucket_slots = buckets.slice(plan.tables.len())?;
        let ctr_slice = ctr_values.slice(plan.used_ctr.len())?;
        let cells = bins.slice(quantized.bins.len())?;
        if let Some(codes) = &self.codes {
            for (feature, hash) in plan.projections.iter().zip(hashes.iter_mut()) {
                *hash = model.ctr_feature(*feature)?.projection.hash(row)?;
            }
            // Every cached projection and table is referenced by at least one used CTR.
            for ((table, projection), table_codes) in plan.tables.iter().zip(codes) {
                let hash = *hashes.get(*projection).ok_or(FormatError::TreeShape)?;
                table_codes.write(model.ctr_table(*table)?.lookup(hash), &mut *cells)?;
            }
        } else {
            fill_ctrs(
                model,
                plan,
                row,
                CtrBuffers {
                    hashes: &mut *hashes,
                    buckets: &mut *bucket_slots,
                    values: &mut *ctr_slice,
                },
            )?;
        }
        if let Some(borders) = &self.borders {
            borders.fill(row, &mut *cells)?;
        }
        for (bin, cell) in quantized.bins.iter().zip(cells.iter_mut()) {
            let value = match bin.source {
                BinSource::Float(_) if self.borders.is_some() => continue,
                BinSource::Float(slot) => {
                    let slot = plan.float_slots.get(slot).ok_or(FormatError::TreeShape)?;
                    usize::try_from(binarize(row.float(slot.flat)?, slot)?)
                        .map_err(|_error| FormatError::LimitExceeded)?
                }
                BinSource::OneHot(slot) => {
                    let feature = *plan.cat_slots.get(slot).ok_or(FormatError::TreeShape)?;
                    let hash = row.category(feature)?;
                    bin.category_code(hash)
                }
                BinSource::Ctr(_) if self.codes.is_some() => continue,
                BinSource::Ctr(slot) => {
                    let value = *ctr_slice.get(slot).ok_or(FormatError::TreeShape)?;
                    bin.numeric_code(value)
                }
                BinSource::Estimated(slot) => {
                    let value = *estimated.get(slot).ok_or(FormatError::TreeShape)?;
                    bin.numeric_code(value)
                }
            };
            *cell = u8::try_from(value).map_err(|_error| FormatError::LimitExceeded)?;
        }
        let leaves = model.leaves();
        if output.len() == 1_usize {
            let sum = output.first_mut().ok_or(FormatError::TreeShape)?;
            let cost = self.levels.as_ref().map_or(quantized.splits.len(), Levels::cost);
            if let Some(strips) = self.strips_for(cells, cost) {
                *sum += strips.sum(cells, starts.slice(cells.len())?, leaves)?;
                return Ok(());
            }
            if let Some(levels) = &self.levels {
                *sum += sum_levels(levels, cells, leaves)?;
                return Ok(());
            }
            return self.sum_scalar(cells, leaves, sum);
        }
        if let Some(levels) = &self.levels {
            let mut tree = 0_usize;
            return Ok(levels.for_each_leaf(cells, |index| {
                leaves.add_to(tree, index, output)?;
                tree += 1;
                Ok(())
            })?);
        }
        self.sum_vector(cells, leaves, output)
    }

    /// The strips, when they cost the row less than a walk over that many splits.
    fn strips_for(&self, cells: &[u8], splits: usize) -> Option<&RowStrips> {
        self.strips.as_ref().filter(|strips| strips.pays(cells, splits))
    }

    fn sum_vector(
        &self,
        cells: &[u8],
        leaves: Leaves<'_>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        let plan = &self.plan;
        let quantized = plan.columns.quantized().ok_or(FormatError::TreeShape)?;
        for (tree, range) in plan.tree_offsets.windows(2).enumerate() {
            let [split_start, split_end] = range else { return Err(FormatError::TreeShape.into()) };
            let splits =
                quantized.splits.get(*split_start..*split_end).ok_or(FormatError::TreeShape)?;
            let mut index = 0_usize;
            for (position, split) in splits.iter().enumerate() {
                let column =
                    usize::try_from(split.column).map_err(|_error| FormatError::TreeShape)?;
                let bin = *cells.get(column).ok_or(FormatError::TreeShape)?;
                index |= usize::from(split.matches(bin)) << position;
            }
            let leaf_values = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
            let start = index.checked_mul(output.len()).ok_or(FormatError::TreeShape)?;
            let end = start.checked_add(output.len()).ok_or(FormatError::TreeShape)?;
            let values = leaf_values.get(start..end).ok_or(FormatError::TreeShape)?;
            for (slot, value) in output.iter_mut().zip(values) {
                *slot += *value;
            }
        }
        Ok(())
    }

    fn sum_scalar(&self, bins: &[u8], leaves: Leaves<'_>, output: &mut f64) -> Result<(), Error> {
        let plan = &self.plan;
        let quantized = plan.columns.quantized().ok_or(FormatError::TreeShape)?;
        match self.walk {
            ScalarWalk::Numeric6 => return self.sum_scalar_fixed::<6>(bins, leaves, output),
            ScalarWalk::Numeric8 => return self.sum_scalar_fixed::<8>(bins, leaves, output),
            ScalarWalk::General => {}
        }
        let count = plan.tree_offsets.len().saturating_sub(1);
        let chunks = count / 4;
        let mut tree = 0_usize;
        for _ in 0..chunks {
            let first = quantized_index(plan, quantized, bins, tree)?;
            let second = quantized_index(plan, quantized, bins, tree + 1)?;
            let third = quantized_index(plan, quantized, bins, tree + 2)?;
            let fourth = quantized_index(plan, quantized, bins, tree + 3)?;
            let first_value = leaves.value(tree, first).ok_or(FormatError::TreeShape)?;
            let second_value = leaves.value(tree + 1, second).ok_or(FormatError::TreeShape)?;
            let third_value = leaves.value(tree + 2, third).ok_or(FormatError::TreeShape)?;
            let fourth_value = leaves.value(tree + 3, fourth).ok_or(FormatError::TreeShape)?;
            *output += first_value;
            *output += second_value;
            *output += third_value;
            *output += fourth_value;
            tree += 4;
        }
        while tree < count {
            let index = quantized_index(plan, quantized, bins, tree)?;
            *output += leaves.value(tree, index).ok_or(FormatError::TreeShape)?;
            tree += 1;
        }
        Ok(())
    }

    #[inline(never)]
    fn sum_scalar_fixed<const DEPTH: usize>(
        &self,
        bins: &[u8],
        leaves: Leaves<'_>,
        output: &mut f64,
    ) -> Result<(), Error> {
        let plan = &self.plan;
        let quantized = plan.columns.quantized().ok_or(FormatError::TreeShape)?;
        let count = plan.tree_offsets.len().saturating_sub(1);
        let chunks = count / 4;
        let mut tree = 0_usize;
        for _ in 0..chunks {
            let first = fixed_index::<DEPTH>(plan, quantized, bins, tree)?;
            let second = fixed_index::<DEPTH>(plan, quantized, bins, tree + 1)?;
            let third = fixed_index::<DEPTH>(plan, quantized, bins, tree + 2)?;
            let fourth = fixed_index::<DEPTH>(plan, quantized, bins, tree + 3)?;
            let first_value = leaves.value(tree, first).ok_or(FormatError::TreeShape)?;
            let second_value = leaves.value(tree + 1, second).ok_or(FormatError::TreeShape)?;
            let third_value = leaves.value(tree + 2, third).ok_or(FormatError::TreeShape)?;
            let fourth_value = leaves.value(tree + 3, fourth).ok_or(FormatError::TreeShape)?;
            *output += first_value;
            *output += second_value;
            *output += third_value;
            *output += fourth_value;
            tree += 4;
        }
        while tree < count {
            let index = fixed_index::<DEPTH>(plan, quantized, bins, tree)?;
            *output += leaves.value(tree, index).ok_or(FormatError::TreeShape)?;
            tree += 1;
        }
        Ok(())
    }
}

/// The rows of borders of the float columns.
fn border_rows(plan: &Plan, quantized: &Quantized) -> Option<BorderRows> {
    let columns = quantized.bins.iter().enumerate().filter_map(|(column, bin)| {
        let BinSource::Float(slot) = bin.source else { return None };
        let slot = plan.float_slots.get(slot)?;
        Some(FloatColumn {
            feature: slot.flat,
            nan_mode: slot.nan_mode,
            borders: slot.borders.clone(),
            column,
        })
    });
    BorderRows::new(columns.collect())
}

/// Out of line, so that its table of codes is no part of the other ways.
#[inline(never)]
fn sum_levels(levels: &Levels, cells: &[u8], leaves: Leaves<'_>) -> Result<f64, Error> {
    let mut raw = 0.0_f64;
    let mut tree = 0_usize;
    levels.for_each_leaf(cells, |index| {
        raw += leaves.value(tree, index).ok_or(FormatError::TreeShape)?;
        tree += 1;
        Ok(())
    })?;
    Ok(raw)
}

#[inline]
fn numeric_leaf_index(splits: &[BinSplit], bins: &[u8]) -> Result<usize, Error> {
    let mut index = 0_usize;
    for (position, split) in splits.iter().enumerate() {
        let column = usize::try_from(split.column).map_err(|_error| FormatError::TreeShape)?;
        let bin = *bins.get(column).ok_or(FormatError::TreeShape)?;
        index |= usize::from(bin > split.threshold) << position;
    }
    Ok(index)
}

fn fixed_index<const DEPTH: usize>(
    plan: &Plan,
    quantized: &Quantized,
    bins: &[u8],
    tree: usize,
) -> Result<usize, Error> {
    let start = *plan.tree_offsets.get(tree).ok_or(FormatError::TreeShape)?;
    let end = start.checked_add(DEPTH).ok_or(FormatError::TreeShape)?;
    let splits = quantized.splits.get(start..end).ok_or(FormatError::TreeShape)?;
    numeric_leaf_index(splits, bins)
}

fn quantized_index(
    plan: &Plan,
    quantized: &Quantized,
    bins: &[u8],
    tree: usize,
) -> Result<usize, Error> {
    let end = tree.checked_add(1).ok_or(FormatError::TreeShape)?;
    let range = plan.tree_offsets.get(tree..=end).ok_or(FormatError::TreeShape)?;
    let [split_start, split_end] = range else { return Err(FormatError::TreeShape.into()) };
    let splits = quantized.splits.get(*split_start..*split_end).ok_or(FormatError::TreeShape)?;
    let mut index = 0_usize;
    for (position, split) in splits.iter().enumerate() {
        let column = usize::try_from(split.column).map_err(|_error| FormatError::TreeShape)?;
        let bin = *bins.get(column).ok_or(FormatError::TreeShape)?;
        index |= usize::from(split.matches(bin)) << position;
    }
    Ok(index)
}

/// The key of a float slot: the flat feature and the split's `NaN` treatment.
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

impl Plan {
    fn build(model: &Model) -> Result<Self, Error> {
        Self::build_from_keys(model, collect_keys(model)?)
    }

    fn build_from_keys(model: &Model, sets: KeySets) -> Result<Self, Error> {
        let KeySets { float, cat, ctr } = sets;
        let groups = group_ctr(model.ctr_features(), &ctr)?;
        let mut plan = Self {
            float_keys: float,
            float_slots: Vec::new(),
            cat_slots: Vec::new(),
            tree_offsets: Vec::new(),
            projections: groups.projections,
            tables: groups.tables,
            used_ctr: groups.used,
            forbidden: Vec::new(),
            columns: SplitColumns::Bits { splits: Vec::new(), predicates: Vec::new() },
        };
        plan.float_slots = plan
            .float_keys
            .iter()
            .map(|key| {
                Ok(FloatSlot {
                    flat: FeatureIndex::new(key.flat)?,
                    nan_mode: mode_from_code(key.mode)?,
                    borders: Vec::new(),
                })
            })
            .collect::<Result<_, FormatError>>()?;
        plan.forbidden = plan
            .float_slots
            .iter()
            .filter(|slot| matches!(slot.nan_mode, NanMode::Forbidden))
            .map(|slot| slot.flat)
            .collect();
        plan.cat_slots =
            cat.iter().map(|flat| FeatureIndex::new(*flat)).collect::<Result<_, FormatError>>()?;
        fill_borders(model, &plan.float_keys, &mut plan.float_slots)?;
        for slot in &mut plan.float_slots {
            slot.borders.sort_by(f32::total_cmp);
            slot.borders.dedup_by(|left, right| left.to_bits() == right.to_bits());
        }
        let mut keys = Vec::new();
        plan.tree_offsets = Vec::with_capacity(model.trees().saturating_add(1));
        plan.tree_offsets.push(0);
        for tree in model.tree_slices() {
            for split in tree.splits() {
                keys.push(predicate(model, &plan, *split)?);
            }
            plan.tree_offsets.push(keys.len());
        }
        let mut predicates = keys.clone();
        predicates.sort_unstable();
        predicates.dedup();
        let mut splits = Vec::with_capacity(keys.len());
        for key in keys {
            splits.push(predicates.binary_search(&key).map_err(|_error| FormatError::TreeShape)?);
        }
        plan.columns = Quantized::new(&predicates, &splits)
            .map_or(SplitColumns::Bits { splits, predicates }, SplitColumns::Quantized);
        Ok(plan)
    }

    fn check_nan(&self, row: &impl Row) -> Result<(), ShapeError> {
        for feature in &self.forbidden {
            if row.float(*feature)?.is_nan() {
                return Err(ShapeError::NanForbidden);
            }
        }
        Ok(())
    }

    fn column_count(&self) -> usize {
        match &self.columns {
            SplitColumns::Bits { predicates, .. } => predicates.len(),
            SplitColumns::Quantized(plan) => plan.bins.len(),
        }
    }
}

/// The distinct feature keys collected in the first planning pass.
struct KeySets {
    float: Vec<FloatKey>,
    cat: Vec<usize>,
    ctr: Vec<usize>,
}

fn collect_keys(model: &Model) -> Result<KeySets, Error> {
    let mut float_keys = Vec::new();
    let mut cat_keys = Vec::new();
    let mut used_features = Vec::new();
    for tree in model.tree_slices() {
        for split in tree.splits() {
            match *split {
                Split::Float { feature, nan_mode, .. } => {
                    float_keys.push(FloatKey { flat: feature.get(), mode: mode_code(nan_mode) });
                }
                Split::OneHot { feature, .. } => cat_keys.push(feature.get()),
                Split::Ctr { feature, .. } => {
                    used_features
                        .push(usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?);
                }
                Split::Estimated { .. } => {}
            }
        }
    }
    float_keys.sort_unstable();
    float_keys.dedup();
    cat_keys.sort_unstable();
    cat_keys.dedup();
    used_features.sort_unstable();
    used_features.dedup();
    Ok(KeySets { float: float_keys, cat: cat_keys, ctr: used_features })
}

fn fill_borders(model: &Model, keys: &[FloatKey], slots: &mut [FloatSlot]) -> Result<(), Error> {
    for tree in model.tree_slices() {
        for split in tree.splits() {
            let Split::Float { feature, border, nan_mode } = *split else {
                continue;
            };
            let key = FloatKey { flat: feature.get(), mode: mode_code(nan_mode) };
            let slot = keys.binary_search(&key).map_err(|_error| FormatError::TreeShape)?;
            let target = slots.get_mut(slot).ok_or(FormatError::TreeShape)?;
            target.borders.push(border.get());
        }
    }
    Ok(())
}

fn predicate(model: &Model, plan: &Plan, split: Split) -> Result<Predicate, Error> {
    match split {
        Split::Float { feature, border, nan_mode } => {
            let key = FloatKey { flat: feature.get(), mode: mode_code(nan_mode) };
            let slot =
                plan.float_keys.binary_search(&key).map_err(|_error| FormatError::TreeShape)?;
            let borders =
                plan.float_slots.get(slot).ok_or(FormatError::TreeShape)?.borders.as_slice();
            let threshold = borders
                .binary_search_by(|probe| probe.total_cmp(&border.get()))
                .map_err(|_error| FormatError::TreeShape)?;
            Ok(Predicate::Float {
                slot,
                threshold: u32::try_from(threshold).map_err(|_error| FormatError::LimitExceeded)?,
            })
        }
        Split::OneHot { feature, value } => {
            let slot = plan
                .cat_slots
                .binary_search_by_key(&feature.get(), |candidate| candidate.get())
                .map_err(|_error| FormatError::TreeShape)?;
            Ok(Predicate::OneHot { slot, value })
        }
        Split::Ctr { feature, border } => {
            let feature = usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?;
            let value = plan
                .used_ctr
                .binary_search_by_key(&feature, |used| used.feature)
                .map_err(|_error| FormatError::TreeShape)?;
            Ok(Predicate::Ctr { value, border: border.get().to_bits() })
        }
        Split::Estimated { feature, border } => {
            let feature = usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?;
            let slot = *model.estimated.get(feature).ok_or(FormatError::TreeShape)?;
            Ok(Predicate::Estimated { slot, border: border.get().to_bits() })
        }
    }
}

/// The row-local values and the columnar predicate block.
#[derive(Debug, Default)]
struct Scratch {
    bins: Vec<u32>,
    cat_hashes: Vec<u32>,
    projection_hashes: Vec<u64>,
    buckets: Vec<usize>,
    ctr_values: Vec<f32>,
    estimated: Vec<f32>,
    /// Predicate columns: `bits[predicate * stride + row]`.
    bits: Vec<u8>,
    /// One leaf index per row of the current block for trees of depth at most 8.
    byte_indexes: Vec<u8>,
    /// One leaf index per row of the current block for deeper trees.
    wide_indexes: Vec<u16>,
}

/// One row's place in the block: its index and the column stride.
#[derive(Debug, Clone, Copy)]
struct BlockPosition {
    index: usize,
    stride: usize,
}

/// The output slice of one block and the shape it describes.
struct BlockTarget<'output> {
    output: &'output mut [f64],
    dimension: usize,
    len: usize,
    stride: usize,
}

/// The predicate columns of one block and the leaf indices being assembled.
struct Columns<'columns, I> {
    bits: &'columns [u8],
    indexes: &'columns mut [I],
    stride: usize,
}

/// Write the float columns of a quantized plan for a group of checked rows.
fn write_float_columns<T: BatchRow>(
    plan: &Plan,
    rows: &[T],
    bits: &mut [u8],
    position: BlockPosition,
) -> Result<(), Error> {
    let Some(quantized) = plan.columns.quantized() else { return Ok(()) };
    let columns = bits.chunks_exact_mut(position.stride);
    let mut buffer = None;
    for (bin, column) in quantized.bins.iter().take(quantized.floats).zip(columns) {
        let BinSource::Float(slot) = bin.source else { return Err(FormatError::TreeShape.into()) };
        let slot = plan.float_slots.get(slot).ok_or(FormatError::TreeShape)?;
        let cells = column
            .get_mut(position.index..position.index + rows.len())
            .ok_or(FormatError::TreeShape)?;
        FloatCells { nan_mode: slot.nan_mode, borders: &slot.borders, cells }.write(
            rows,
            &mut buffer,
            |row| row.view().float(slot.flat),
        )?;
    }
    Ok(())
}

fn prepare_floats(plan: &Plan, scratch: &mut Scratch, row: &impl Row) -> Result<(), Error> {
    scratch.bins.resize(plan.float_slots.len(), 0);
    for (slot, bin) in plan.float_slots.iter().zip(scratch.bins.iter_mut()) {
        *bin = binarize(row.float(slot.flat)?, slot)?;
    }
    Ok(())
}

fn prepare_categories(plan: &Plan, scratch: &mut Scratch, row: &impl Row) -> Result<(), Error> {
    scratch.cat_hashes.resize(plan.cat_slots.len(), 0);
    for (slot, hash) in plan.cat_slots.iter().zip(scratch.cat_hashes.iter_mut()) {
        *hash = row.category(*slot)?;
    }
    Ok(())
}

fn prepare_ctr(
    model: &Model,
    plan: &Plan,
    scratch: &mut Scratch,
    row: &impl Row,
) -> Result<(), Error> {
    if plan.used_ctr.is_empty() {
        return Ok(());
    }
    scratch.projection_hashes.resize(plan.projections.len(), 0);
    scratch.buckets.resize(plan.tables.len(), usize::MAX);
    scratch.ctr_values.resize(plan.used_ctr.len(), 0.0);
    let buffers = CtrBuffers {
        hashes: &mut scratch.projection_hashes,
        buckets: &mut scratch.buckets,
        values: &mut scratch.ctr_values,
    };
    fill_ctrs(model, plan, row, buffers)
}

struct CtrBuffers<'scratch> {
    hashes: &'scratch mut [u64],
    buckets: &'scratch mut [usize],
    values: &'scratch mut [f32],
}

fn fill_ctrs(
    model: &Model,
    plan: &Plan,
    row: &impl Row,
    scratch: CtrBuffers<'_>,
) -> Result<(), Error> {
    let CtrBuffers { hashes, buckets, values } = scratch;
    for (feature, hash) in plan.projections.iter().zip(hashes.iter_mut()) {
        *hash = model.ctr_feature(*feature)?.projection.hash(row)?;
    }
    for ((table, projection), bucket) in plan.tables.iter().zip(buckets.iter_mut()) {
        let hash = *hashes.get(*projection).ok_or(FormatError::TreeShape)?;
        *bucket = model.ctr_table(*table)?.lookup(hash).unwrap_or(usize::MAX);
    }
    for (used, value) in plan.used_ctr.iter().zip(values) {
        let feature = model.ctr_feature(used.feature)?;
        let bucket = *buckets.get(used.table).ok_or(FormatError::TreeShape)?;
        *value = model
            .ctr_table(feature.table)?
            .value(feature, (bucket != usize::MAX).then_some(bucket));
    }
    Ok(())
}

/// Evaluate every distinct predicate for one row and write the column byte.
fn write_bits(plan: &Plan, scratch: &mut Scratch, position: BlockPosition) -> Result<(), Error> {
    let predicates = match &plan.columns {
        SplitColumns::Bits { predicates, .. } => predicates,
        SplitColumns::Quantized(quantized) => return quantized.write_bins(scratch, position),
    };
    let Scratch { bins, cat_hashes, ctr_values, estimated, bits, .. } = scratch;
    let mut offset = position.index;
    for predicate in predicates {
        let bit = u8::from(match *predicate {
            Predicate::Float { slot, threshold } => {
                *bins.get(slot).ok_or(FormatError::TreeShape)? > threshold
            }
            Predicate::OneHot { slot, value } => {
                *cat_hashes.get(slot).ok_or(FormatError::TreeShape)? == value
            }
            Predicate::Ctr { value, border } => {
                *ctr_values.get(value).ok_or(FormatError::TreeShape)? > f32::from_bits(border)
            }
            Predicate::Estimated { slot, border } => {
                *estimated.get(slot).ok_or(FormatError::TreeShape)? > f32::from_bits(border)
            }
        });
        *bits.get_mut(offset).ok_or(FormatError::TreeShape)? = bit;
        offset = offset.checked_add(position.stride).ok_or(FormatError::LimitExceeded)?;
    }
    Ok(())
}

fn binarize(value: f64, slot: &FloatSlot) -> Result<u32, Error> {
    let below = if value.is_nan() {
        match slot.nan_mode {
            NanMode::Min => 0,
            NanMode::Max => slot.borders.len(),
            NanMode::Forbidden => return Err(ShapeError::NanForbidden.into()),
        }
    } else {
        let narrowed = narrow_to_f32(value);
        slot.borders.partition_point(|border| *border < narrowed)
    };
    u32::try_from(below).map_err(|_error| FormatError::LimitExceeded.into())
}

trait LeafIndex: Copy + Default + Into<usize> {
    const ZERO: Self;
    const NARROW: bool;
    fn with_bit(self, bit: bool, position: usize) -> Self;
    fn position(self) -> usize;
}

impl LeafIndex for u8 {
    const ZERO: Self = 0;
    const NARROW: bool = true;

    fn with_bit(self, bit: bool, position: usize) -> Self {
        if bit { self | (1_u8 << position) } else { self }
    }

    fn position(self) -> usize {
        usize::from(self)
    }
}

impl LeafIndex for u16 {
    const ZERO: Self = 0;
    const NARROW: bool = false;

    fn with_bit(self, bit: bool, position: usize) -> Self {
        if bit { self | (1_u16 << position) } else { self }
    }

    fn position(self) -> usize {
        usize::from(self)
    }
}

impl<I: LeafIndex> Columns<'_, I> {
    /// Assemble one tree's leaf index for every row of the block.
    fn tree(&mut self, plan: &Plan, tree: usize) -> Result<(), Error> {
        self.indexes.fill(I::ZERO);
        let start = *plan.tree_offsets.get(tree).ok_or(FormatError::TreeShape)?;
        let next = tree.checked_add(1).ok_or(FormatError::TreeShape)?;
        let end = *plan.tree_offsets.get(next).ok_or(FormatError::TreeShape)?;
        let splits = match &plan.columns {
            SplitColumns::Bits { splits, .. } => {
                splits.get(start..end).ok_or(FormatError::TreeShape)?
            }
            SplitColumns::Quantized(quantized) => {
                let splits = quantized.splits.get(start..end).ok_or(FormatError::TreeShape)?;
                return self.quantized_tree(splits);
            }
        };
        for (position, predicate) in splits.iter().enumerate() {
            let column = predicate.checked_mul(self.stride).ok_or(FormatError::LimitExceeded)?;
            let column_end =
                column.checked_add(self.indexes.len()).ok_or(FormatError::LimitExceeded)?;
            let column = self.bits.get(column..column_end).ok_or(FormatError::TreeShape)?;
            for (slot, bit) in self.indexes.iter_mut().zip(column) {
                *slot = slot.with_bit(*bit != 0, position);
            }
        }
        Ok(())
    }

    fn quantized_tree(&mut self, splits: &[BinSplit]) -> Result<(), Error> {
        for (position, split) in splits.iter().enumerate() {
            let split_column =
                usize::try_from(split.column).map_err(|_error| FormatError::TreeShape)?;
            let start = split_column.checked_mul(self.stride).ok_or(FormatError::LimitExceeded)?;
            let end = start.checked_add(self.indexes.len()).ok_or(FormatError::LimitExceeded)?;
            let column = self.bits.get(start..end).ok_or(FormatError::TreeShape)?;
            if split.one_hot {
                add_split::<I, true>(self.indexes, column, split.threshold, position);
            } else {
                add_split::<I, false>(self.indexes, column, split.threshold, position);
            }
        }
        Ok(())
    }
}

#[inline]
fn add_split<I: LeafIndex, const ONE_HOT: bool>(
    indexes: &mut [I],
    column: &[u8],
    threshold: u8,
    position: usize,
) {
    for (index, &bin) in indexes.iter_mut().zip(column) {
        let right = if ONE_HOT { bin == threshold } else { bin > threshold };
        *index = index.with_bit(right, position);
    }
}

fn gather<I: LeafIndex>(
    leaf_values: &[f64],
    indexes: &[I],
    output: &mut [f64],
    dimension: usize,
) -> Result<(), Error> {
    match dimension {
        1 => return Ok(add_leaves(leaf_values, indexes, output)?),
        2 => return Ok(add_leaf_vectors::<2, _, I>(leaf_values, indexes, output)?),
        3 => return Ok(add_leaf_vectors::<3, _, I>(leaf_values, indexes, output)?),
        4 => return Ok(add_leaf_vectors::<4, _, I>(leaf_values, indexes, output)?),
        _ => {}
    }
    for (row, index) in indexes.iter().enumerate() {
        let leaf = index.position();
        let base = leaf.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
        let end = base.checked_add(dimension).ok_or(FormatError::LimitExceeded)?;
        let values = leaf_values.get(base..end).ok_or(FormatError::TreeShape)?;
        let start = row.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
        let stop = start.checked_add(dimension).ok_or(FormatError::LimitExceeded)?;
        let target = output.get_mut(start..stop).ok_or(FormatError::TreeShape)?;
        for (slot, value) in target.iter_mut().zip(values) {
            *slot += *value;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        clippy::panic,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::{
        BLOCK_MAX, BinSource, BinSplit, CompactState, FEW_ROWS, FEW_ROWS_BY_LEVELS, QuantizedInput,
        QuantizedScratch, RowStrips, ScalarWalk, ScratchBuffer, block_rows, blocks,
        numeric_leaf_index, uniform_depth,
    };
    use std::path::Path;

    use crate::ctr::{CtrFeature, CtrTable, CtrType, CtrValues, Projection};
    use crate::features::Features;
    use crate::float_bins::GROUP_ROWS;
    use crate::hash::{category_hash, combine, sign_extend};
    use crate::limits::LoadOptions;
    use crate::loss::Loss;
    use crate::model::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
    use crate::row::FeatureRow;
    use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

    fn border(value: f64) -> Border {
        Border::new(value).expect("test borders are finite")
    }

    fn feature(value: usize) -> FeatureIndex {
        FeatureIndex::new(value).expect("test feature indices are in range")
    }

    fn float_model(nan_mode: NanMode, splits: Vec<Split>, leaves: Vec<f64>) -> Model {
        let tree = ObliviousTree::new(splits, leaves).expect("test tree is valid");
        Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Float(nan_mode), None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    fn score(model: &Model, values: &[f64]) -> f64 {
        let mut batch = model.batch().expect("the plan builds");
        let mut scores = Vec::new();
        batch.predict_many(&[values], &mut scores).expect("the row is valid");
        scores.first().copied().expect("one score")
    }

    #[test]
    fn a_shared_float_split_uses_one_bin_column() {
        let split = Split::float(feature(0), border(0.5), NanMode::Min);
        let tree = ObliviousTree::new(vec![split], vec![1.0, 2.0]).expect("tree is valid");
        let model = Model::new(ModelParts {
            trees: vec![tree.clone(), tree],
            features: FeatureMap::new(vec![(FeatureKind::Float(NanMode::Min), None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid");
        let mut batch = model.batch().expect("the plan builds");
        let plan = batch.ensure_plan().expect("the plan builds on demand");
        let quantized = plan.columns.quantized().expect("the plan is quantized");
        assert_eq!(quantized.bins.len(), 1, "two trees share one bin column");
        assert_eq!(quantized.splits.len(), 2, "one entry per split use");
        assert_eq!(score(&model, &[1.0]).to_bits(), 4.0_f64.to_bits());
    }

    #[test]
    fn batch_builds_only_the_plan_it_uses() {
        let split = Split::float(feature(0), border(0.5), NanMode::Min);
        let model = float_model(NanMode::Min, vec![split], vec![1.0, 2.0]);
        let mut batch = model.batch().expect("the batch is valid");
        assert!(batch.plan.is_none(), "constructing a batch does not build a plan");
        assert!(
            matches!(batch.compact, CompactState::Untried),
            "constructing a batch does not compile splits"
        );
        let mut scores = Vec::new();
        let few_rows = model.few_feature_rows();
        let rows = vec![[1.0].as_slice(); few_rows];
        batch
            .predict_many(rows.get(1..).expect("fewer rows"), &mut scores)
            .expect("the rows are valid");
        assert!(matches!(batch.compact, CompactState::Untried), "a few rows are scored one by one");
        batch.predict_many(&rows, &mut scores).expect("the rows are valid");
        assert!(
            matches!(batch.compact, CompactState::Ready(_)),
            "float rows use the compact kernel"
        );
        assert!(batch.plan.is_none(), "compact float rows do not build the generic plan");

        let mut feature_batch = model.batch().expect("the batch is valid");
        let feature_rows = vec![Features::new().float(1.0); few_rows];
        let few = feature_rows.get(1..).expect("fewer rows");
        feature_batch.predict_many_features(few, &mut scores).expect("the rows are valid");
        assert!(feature_batch.plan.is_none(), "a few feature rows build no plan");
        feature_batch
            .predict_many_features(&feature_rows, &mut scores)
            .expect("the rows are valid");
        assert!(
            matches!(feature_batch.compact, CompactState::Untried),
            "feature rows never build or try the compact kernel"
        );
        assert!(feature_batch.plan.is_some(), "feature rows build the general plan");
    }

    #[test]
    fn the_cutoff_of_a_few_rows_depends_on_the_model() {
        let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/v1");
        for (case, few) in [
            ("float-shallow", 6),
            ("float-nan-min", 8),
            ("many-trees", if cfg!(target_feature = "avx2") { 16 } else { 8 }),
            ("cat-onehot", 5),
            ("cat-combo-ctr-depth10", 8),
            ("text-mixed-wide", 8),
            ("text-bow", 4),
        ] {
            let model = Model::from_path(corpus.join(case).join("model.cbm")).expect("it loads");
            assert_eq!(model.few_feature_rows(), few, "{case}");
        }
        let vector = Model::from_path(corpus.join("multiclass/model.cbm")).expect("it loads");
        let kernel = vector.float_kernel.as_ref().expect("the model has only floats");
        assert_eq!(kernel.few_rows(vector.dimension()), 8, "multiclass");

        let mut parts = mixed_model_parts();
        assert_eq!(model(parts.clone()).few_feature_rows(), 8, "leaves that fit the cache");
        let splits: Vec<Split> = (0..16_u32)
            .map(|index| Split::float(feature(1), border(f64::from(index)), NanMode::Min))
            .collect();
        let deep = ObliviousTree::new(splits, vec![0.0; 1 << 16]).expect("test tree is valid");
        parts.trees.extend(vec![deep; 9]);
        assert_eq!(model(parts).few_feature_rows(), 3, "leaves that miss it");
    }

    #[test]
    fn the_batch_keeps_the_f32_boundary_and_nan_modes() {
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        let midpoint = f64::from(next).midpoint(0.5);
        let values =
            [0.5, midpoint, f64::from(next), f64::NAN].map(|value| Features::new().float(value));
        for (mode, nan_leaf) in [(NanMode::Min, 1.0_f64), (NanMode::Max, 2.0)] {
            let split = Split::float(feature(0), border(0.5), mode);
            let model = float_model(mode, vec![split], vec![1.0, 2.0]);
            let leaves = [1.0, 1.0, 2.0, nan_leaf].map(f64::to_bits);
            for count in [4, 8, 16, 19, GROUP_ROWS, GROUP_ROWS + 1] {
                let rows: Vec<Features> = values.iter().cycle().take(count).cloned().collect();
                let mut batch = model.batch().expect("the plan builds");
                let mut scores = Vec::new();
                batch.predict_many_features(&rows, &mut scores).expect("the rows are valid");
                assert_eq!(
                    scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>(),
                    leaves.iter().copied().cycle().take(count).collect::<Vec<_>>(),
                    "{count} rows with {mode:?}"
                );
            }
        }
    }

    #[test]
    fn a_forbidden_nan_is_a_batch_shape_error() {
        let split = Split::float(feature(0), border(0.5), NanMode::Forbidden);
        let model = float_model(NanMode::Forbidden, vec![split], vec![1.0, 2.0]);
        let mut batch = model.batch().expect("the plan builds");
        let mut scores = Vec::new();
        let error = batch
            .predict_many_features(&[Features::new().float(f64::NAN)], &mut scores)
            .expect_err("NaN is forbidden");
        assert!(matches!(error, crate::Error::Shape(crate::ShapeError::NanForbidden)));
    }

    fn ctr_model_parts() -> ModelParts {
        let projection =
            Projection { cats: vec![feature(0)], floats: Vec::new(), one_hots: Vec::new() };
        let first = CtrFeature {
            table: 0,
            ctr_type: CtrType::Borders,
            target_border: 0,
            prior_num: 0.0,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            projection,
        };
        let second = CtrFeature { prior_num: 1.0, ..first.clone() };
        let hash = combine(0, sign_extend(category_hash("a")));
        let table = CtrTable::new(
            vec![(hash, 0_u32)],
            CtrValues::History { counts: vec![0, 10], classes: 2 },
            0,
        )
        .expect("table is valid");
        let trees = vec![
            ObliviousTree::new(vec![Split::ctr(0, border(0.5))], vec![1.0, 2.0])
                .expect("tree is valid"),
            ObliviousTree::new(vec![Split::ctr(1, border(0.5))], vec![3.0, 4.0])
                .expect("tree is valid"),
        ];
        ModelParts {
            trees,
            features: FeatureMap::new(vec![(FeatureKind::Category, None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: vec![first, second],
            ctr_tables: vec![table],
            estimated: Vec::new(),
            text: None,
        }
    }

    /// Floats with every `NaN` treatment and up to 255 borders beside a CTR.
    fn mixed_model_parts() -> ModelParts {
        let mut parts = ctr_model_parts();
        parts.features = FeatureMap::new(vec![
            (FeatureKind::Category, None),
            (FeatureKind::Float(NanMode::Min), None),
            (FeatureKind::Float(NanMode::Max), None),
            (FeatureKind::Float(NanMode::Forbidden), None),
        ]);
        let stump = |flat: usize, index: u32, mode: NanMode| {
            let split = Split::float(feature(flat), border(f64::from(index)), mode);
            let leaves = vec![0.0, 0.1 * f64::from(index + 1)];
            ObliviousTree::new(vec![split], leaves).expect("test tree is valid")
        };
        parts.trees.extend((0..255).map(|index| stump(1, index, NanMode::Min)));
        parts.trees.extend((0..64).map(|index| stump(2, index, NanMode::Max)));
        parts.trees.extend((0..65).map(|index| stump(3, index, NanMode::Forbidden)));
        parts
    }

    fn model(parts: ModelParts) -> Model {
        Model::new(parts).expect("model is valid")
    }

    #[test]
    fn float_columns_of_a_mixed_model_match_the_single_row_path() {
        let special = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300, -1e300, -0.0];
        let values: Vec<f64> =
            special.into_iter().chain((0..520_u32).map(|half| f64::from(half) / 2.0)).collect();
        let rows: Vec<Features> = values
            .iter()
            .zip(values.iter().rev())
            .map(|(up, down)| {
                let checked = if up.is_nan() { 0.0 } else { *up };
                let category = if down.is_nan() { "a" } else { "b" };
                Features::new().cat(category).float(*up).float(*down).float(checked)
            })
            .collect();
        let quantized = model(mixed_model_parts());
        assert!(quantized.quantized_row.is_some(), "the float columns are quantized");
        let mut bits = quantized.clone();
        bits.quantized_row = None;
        for model in [&quantized, &bits] {
            for count in [1, FEW_ROWS - 1, FEW_ROWS, 15, 16, 17, 63, GROUP_ROWS + 1, rows.len()] {
                check_batch(model, rows.get(..count).expect("enough rows"));
            }
        }
    }

    /// A CTR beside 300 trees over 120 floats.
    fn mixed_level_model() -> Model {
        let mut parts = ctr_model_parts();
        let mut kinds = vec![(FeatureKind::Category, None)];
        kinds.extend((0..120).map(|_| (FeatureKind::Float(NanMode::Min), None)));
        parts.features = FeatureMap::new(kinds);
        parts.trees.extend((0..300_u16).map(|tree| {
            let split = |position: u16| {
                let flat = 1 + usize::from((tree * 31 + position * 17) % 120);
                Split::float(feature(flat), border(f64::from(tree % 5)), NanMode::Min)
            };
            let leaves = (0..64_u32).map(|leaf| f64::from(leaf) / f64::from(tree + 3));
            ObliviousTree::new((0..6).map(split).collect(), leaves.collect())
                .expect("test tree is valid")
        }));
        Model::new(parts).expect("model is valid")
    }

    #[test]
    fn a_mixed_model_with_levels_scores_up_to_fifteen_rows_one_by_one() {
        let model = mixed_level_model();
        assert_eq!(model.few_feature_rows(), FEW_ROWS_BY_LEVELS, "both faster ways are chosen");
        let mut walk = model.clone();
        let slow = walk.quantized_row.as_mut().expect("the quantized plan is loaded");
        slow.levels = None;
        slow.borders = None;
        let value = |place: u32| if place == 0 { f64::NAN } else { f64::from(place) / 3.0 };
        let rows: Vec<Features> = (0..40_u32)
            .map(|index| {
                let category = Features::new().cat(if index % 3 == 0 { "a" } else { "b" });
                (0..120).fold(category, |all, flat| all.float(value((index * 13 + flat * 7) % 23)))
            })
            .collect();
        for row in &rows {
            let expected = walk.predict_features(row).expect("the walk");
            assert_eq!(model.predict_features(row).expect("levels").to_bits(), expected.to_bits());
        }
        for count in [1, 15, 16, 17, 40] {
            check_batch(&model, rows.get(..count).expect("enough rows"));
        }
        assert_eq!(walk.few_feature_rows(), FEW_ROWS);
    }

    fn check_batch(model: &Model, rows: &[Features]) {
        let mut scores = Vec::new();
        let mut batch = model.batch().expect("the plan builds");
        batch.predict_many_features(rows, &mut scores).expect("rows are valid");
        assert_eq!(scores.len(), rows.len());
        for (row, score) in rows.iter().zip(&scores) {
            let single = model.predict_features(row).expect("row is valid");
            assert_eq!(score.to_bits(), single.to_bits(), "{} rows, {row:?}", rows.len());
        }
    }

    #[test]
    fn the_first_bad_row_of_a_mixed_batch_gives_the_error() {
        let good = || Features::new().cat("a").float(1.0).float(1.0).float(1.0);
        let nan = || Features::new().cat("a").float(1.0).float(1.0).float(f64::NAN);
        let model = model(mixed_model_parts());
        let mut batch = model.batch().expect("the plan builds");
        let mut scores = Vec::new();
        let places = [(3, 5), (3, 9), (3, GROUP_ROWS + 1), (GROUP_ROWS, GROUP_ROWS + 1)];
        for (first, second) in places {
            let count = if second < FEW_ROWS { FEW_ROWS - 1 } else { GROUP_ROWS * 2 };
            let mut rows: Vec<Features> = (0..count).map(|_| good()).collect();
            *rows.get_mut(first).expect("a row") = nan();
            *rows.get_mut(second).expect("a row") = Features::new();
            let nan_first = batch.predict_many_features(&rows, &mut scores);
            assert!(matches!(nan_first, Err(crate::Error::Shape(crate::ShapeError::NanForbidden))));
            rows.swap(first, second);
            let short_first = batch.predict_many_features(&rows, &mut scores);
            assert!(matches!(
                short_first,
                Err(crate::Error::Shape(crate::ShapeError::WrongLength { expected: 4, actual: 0 }))
            ));
        }
    }

    #[test]
    fn one_projection_and_one_table_are_shared_by_both_ctr_features() {
        let model = Model::new(ctr_model_parts()).expect("model is valid");
        let mut batch = model.batch().expect("the plan builds");
        let mut scores = Vec::new();
        batch
            .predict_many_features(&[Features::new().cat("a")], &mut scores)
            .expect("the row is valid");
        let plan = batch.ensure_plan().expect("the model quantized plan was loaded");
        assert_eq!(plan.projections.len(), 1, "both features share the projection");
        assert_eq!(plan.tables.len(), 1, "both features share the table");
        assert_eq!(plan.used_ctr.len(), 2, "both features still have a value");
        let single = model.predict_features(&Features::new().cat("a")).expect("the row is valid");
        assert_eq!(
            scores.first().copied().expect("one score").to_bits(),
            single.to_bits(),
            "the shared plan changes the CTR value"
        );
    }

    #[test]
    fn large_mixed_models_preserve_the_generic_scores() {
        let mut parts = ctr_model_parts();
        parts.features = FeatureMap::new(vec![
            (FeatureKind::Category, None),
            (FeatureKind::Float(NanMode::Max), None),
        ]);
        let one_hot = Split::one_hot(feature(0), category_hash("b"));
        let float = Split::float(feature(1), border(0.5), NanMode::Max);
        parts.trees.extend([
            ObliviousTree::new(vec![one_hot, float], vec![0.0, 1.0, 2.0, 3.0])
                .expect("tree is valid"),
            ObliviousTree::new(vec![], vec![1e16]).expect("tree is valid"),
            ObliviousTree::new(vec![], vec![1.0]).expect("tree is valid"),
            ObliviousTree::new(vec![], vec![-1e16]).expect("tree is valid"),
        ]);
        parts.trees = parts.trees.iter().cycle().take(515).cloned().collect();
        let model = Model::new(parts).expect("model is valid");
        assert!(model.quantized_row.is_some(), "the large mixed plan is selected");
        let mut generic = model.clone();
        generic.quantized_row = None;
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        let midpoint = f64::from(next).midpoint(0.5);
        let examples = [
            Features::new().cat("a").float(midpoint),
            Features::new().cat("b").float(f64::from(next)),
            Features::new().cat("unseen").float(f64::NAN),
        ];
        let rows: Vec<_> = examples.into_iter().cycle().take(8_197).collect();
        let expected: Vec<_> = rows
            .iter()
            .map(|row| generic.predict_features(row).expect("generic score").to_bits())
            .collect();
        let single: Vec<_> = rows
            .iter()
            .map(|row| model.predict_features(row).expect("quantized score").to_bits())
            .collect();
        let mut batch = model.batch().expect("batch");
        let mut scores = Vec::new();
        batch.predict_many_features(&rows, &mut scores).expect("batch scores");
        assert_eq!(single, expected, "single-row quantization preserves the bits");
        assert_eq!(
            scores.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
            expected,
            "the batch preserves the bits across the block boundary"
        );
        let short = rows.get(..128).expect("short batch");
        batch.predict_many_features(short, &mut scores).expect("short batch scores");
        assert_eq!(
            scores.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected.get(..128).expect("expected short batch"),
            "reusing the batch for fewer rows preserves the bits"
        );
        assert!(batch.plan.is_none(), "the batch reuses the loaded plan");
    }

    fn many_ctr_model(count: usize) -> Model {
        let mut parts = ctr_model_parts();
        let first = parts.ctr_features.first().expect("one CTR feature").clone();
        parts.ctr_features = (0..count)
            .map(|index| {
                let prior = f32::from(u16::try_from(index).expect("index fits in u16"));
                CtrFeature { prior_num: prior, ..first.clone() }
            })
            .collect();
        let trees = (0..count)
            .map(|index| {
                let feature = u32::try_from(index).expect("index fits in u32");
                ObliviousTree::new(vec![Split::ctr(feature, border(0.5))], vec![1.0, 2.0])
                    .expect("tree is valid")
            })
            .collect::<Vec<_>>();
        parts.trees = trees.iter().cycle().take(515).cloned().collect();
        Model::new(parts).expect("model is valid")
    }

    fn assert_quantized_matches_generic(model: &Model, rows: &[Features]) {
        assert!(model.quantized_row.is_some(), "the model must keep the quantized row plan");
        let mut generic = model.clone();
        generic.quantized_row = None;
        generic.feature_kernel = None;
        generic.ctr_kernel = None;
        let mut row_scorer = model.scorer().expect("the scorer builds");
        let expected: Vec<_> = rows
            .iter()
            .map(|row| generic.predict_features(row).expect("generic").to_bits())
            .collect();
        let single: Vec<_> = rows
            .iter()
            .map(|row| model.predict_features(row).expect("quantized").to_bits())
            .collect();
        let reused: Vec<_> = rows
            .iter()
            .map(|row| row_scorer.predict_features(row).expect("scorer").to_bits())
            .collect();
        assert_eq!(single, expected, "single-row quantization preserves the bits");
        assert_eq!(reused, expected, "the reused scorer preserves the bits");
        let mut batch = model.batch().expect("batch");
        let mut batch_scores = Vec::new();
        batch.predict_many_features(rows, &mut batch_scores).expect("batch scores");
        assert_eq!(
            batch_scores.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected,
            "the batch preserves the bits"
        );
    }

    #[test]
    fn the_ctr_boundary_grows_the_quantized_scratch_on_the_heap() {
        let at_limit = many_ctr_model(128);
        assert!(at_limit.quantized_row.is_some(), "128 CTR slots fit the stack scratch");
        let row = Features::new().cat("a");
        assert_quantized_matches_generic(&at_limit, std::slice::from_ref(&row));
        let over_limit = many_ctr_model(129);
        assert!(over_limit.quantized_row.is_some(), "129 CTR slots use the heap scratch");
        assert_quantized_matches_generic(&over_limit, std::slice::from_ref(&row));
        let wide = many_ctr_model(513);
        assert!(wide.quantized_row.is_some(), "513 columns use the heap scratch");
        assert_quantized_matches_generic(&wide, std::slice::from_ref(&row));
    }

    #[test]
    fn the_quantized_heap_scratch_is_reused_across_calls() {
        let model = many_ctr_model(513);
        let kernel = model.quantized_row.as_ref().expect("the quantized plan is loaded");
        let row = Features::new().cat("a");
        let row = FeatureRow::new(&row);
        let input = QuantizedInput::new(&model, &row, &[]);
        let mut scratch = QuantizedScratch::default();
        let first = kernel.sum_with(input, &mut scratch).expect("first score");
        let second = kernel.sum_with(input, &mut scratch).expect("second score");
        assert_eq!(first.to_bits(), second.to_bits());
        let (bin_ptr, bin_capacity) = match &scratch.bins {
            ScratchBuffer::Heap(values) => (values.as_ptr(), values.capacity()),
            ScratchBuffer::Stack(_) => panic!("the wide scratch must live on the heap"),
        };
        let (value_ptr, value_capacity) = match &scratch.ctr_values {
            ScratchBuffer::Heap(values) => (values.as_ptr(), values.capacity()),
            ScratchBuffer::Stack(_) => panic!("the CTR scratch must live on the heap"),
        };
        let warm = kernel.sum_with(input, &mut scratch).expect("warm score");
        assert_eq!(warm.to_bits(), first.to_bits());
        match &scratch.bins {
            ScratchBuffer::Heap(values) => {
                assert_eq!(values.as_ptr(), bin_ptr, "the bin buffer is reused");
                assert_eq!(values.capacity(), bin_capacity, "the bin capacity is reused");
            }
            ScratchBuffer::Stack(_) => panic!("the bin buffer must stay on the heap"),
        }
        match &scratch.ctr_values {
            ScratchBuffer::Heap(values) => {
                assert_eq!(values.as_ptr(), value_ptr, "the CTR buffer is reused");
                assert_eq!(values.capacity(), value_capacity, "the CTR capacity is reused");
            }
            ScratchBuffer::Stack(_) => panic!("the CTR buffer must stay on the heap"),
        }
    }

    #[test]
    fn a_small_mixed_model_keeps_the_feature_kernel() {
        let model = Model::new(ctr_model_parts()).expect("model is valid");
        assert!(model.feature_kernel.is_some(), "the stack feature kernel fits");
        assert!(model.quantized_row.is_none(), "the feature kernel does not keep a second plan");
        let rows =
            [Features::new().cat("a"), Features::new().cat("b"), Features::new().cat("unseen")];
        let mut generic = model.clone();
        generic.feature_kernel = None;
        generic.ctr_kernel = None;
        for row in &rows {
            assert_eq!(
                model.predict_features(row).expect("feature score").to_bits(),
                generic.predict_features(row).expect("generic score").to_bits(),
                "the feature kernel and generic path agree"
            );
        }
    }

    #[test]
    fn a_small_quantized_plan_keeps_its_scratch_inline() {
        let model = many_ctr_model(13);
        assert!(model.quantized_row.is_some(), "thirteen CTRs force the quantized row");
        let row = Features::new().cat("a");
        let kernel = model.quantized_row.as_ref().expect("the quantized plan is loaded");
        let row = FeatureRow::new(&row);
        let input = QuantizedInput::new(&model, &row, &[]);
        let mut scratch = QuantizedScratch::default();
        let _score = kernel.sum_with(input, &mut scratch).expect("small row scores");
        assert!(matches!(&scratch.bins, ScratchBuffer::Stack(_)), "small bins stay inline");
        assert!(matches!(&scratch.ctr_values, ScratchBuffer::Stack(_)), "small CTRs stay inline");
    }

    #[test]
    fn declared_unused_features_do_not_disable_the_quantized_row() {
        let kinds = vec![(FeatureKind::Category, None); 600];
        let tree = ObliviousTree::new(
            vec![Split::one_hot(feature(0), category_hash("a"))],
            vec![1.0, 2.0],
        )
        .expect("tree is valid");
        let trees = (0..257_usize).map(|_| tree.clone()).collect();
        let model = Model::new(ModelParts {
            trees,
            features: FeatureMap::new(kinds),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid");
        let mut row = Features::new().cat("a");
        for _ in 1..600 {
            row = row.cat("unused");
        }
        assert_quantized_matches_generic(&model, std::slice::from_ref(&row));
    }

    fn target_mixed_model(dimension: usize) -> Model {
        let kinds = vec![(FeatureKind::Category, None); 6];
        let table = CtrTable::new(
            vec![(0_u64, 0_u32)],
            CtrValues::History { counts: vec![0, 10], classes: 2 },
            0,
        )
        .expect("the table is valid");
        let projections =
            [vec![0_usize, 1, 2, 3], vec![1, 2, 3, 4], vec![2, 3, 4, 5], vec![0, 2, 4, 5]];
        let ctr_features = projections
            .iter()
            .enumerate()
            .map(|(table_index, cats)| CtrFeature {
                table: table_index,
                ctr_type: CtrType::Borders,
                target_border: 0,
                prior_num: 0.0,
                prior_denom: 1.0,
                shift: 0.0,
                scale: 1.0,
                projection: Projection {
                    cats: cats.iter().map(|index| feature(*index)).collect(),
                    floats: Vec::new(),
                    one_hots: Vec::new(),
                },
            })
            .collect();
        let mut splits: Vec<_> =
            (0..6_usize).map(|index| Split::one_hot(feature(index), category_hash("a"))).collect();
        splits.extend((0..4_u32).map(|index| Split::ctr(index, border(0.5))));
        let leaves: Vec<_> = (0..1024 * dimension)
            .map(|index| {
                let value = f64::from(u16::try_from(index).expect("leaf index fits u16"));
                value * 0.001
            })
            .collect();
        let trees = (0..50)
            .map(|_| {
                ObliviousTree::with_dimension(splits.clone(), leaves.clone(), dimension)
                    .expect("tree is valid")
            })
            .collect();
        Model::new(ModelParts {
            trees,
            features: FeatureMap::new(kinds),
            scale_and_bias: ScaleAndBias::with_bias(1.0, vec![0.0; dimension])
                .expect("scale is finite"),
            loss: if dimension == 1 { Loss::Rmse } else { Loss::MultiClass },
            ctr_features,
            ctr_tables: vec![table; 4],
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    fn corpus_rows(model: &Model, rows: &str) -> Vec<Features> {
        let kinds = model.features().kinds();
        rows.lines()
            .map(|line| {
                kinds.iter().zip(line.split('\t')).fold(Features::new(), |row, (kind, field)| {
                    match kind {
                        FeatureKind::Float(_) => row.float(field.parse().expect("a float field")),
                        FeatureKind::Category => row.cat(field),
                        FeatureKind::Text => row.text(field),
                    }
                })
            })
            .collect()
    }

    fn score_bits(
        batch: &mut super::Batch<'_>,
        dimension: usize,
        rows: &[Features],
        scores: &mut Vec<f64>,
    ) -> Vec<u64> {
        if dimension == 1 {
            batch.predict_many_features(rows, scores).expect("valid rows");
        } else {
            batch.predict_vector_many_features(rows, scores).expect("valid rows");
        }
        scores.iter().map(|score| score.to_bits()).collect()
    }

    #[test]
    fn a_reused_batch_keeps_the_bits_on_both_sides_of_every_cutoff() {
        let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
        for case in [
            "v1/float-shallow",
            "v1/float-nan-min",
            "v1/many-trees",
            "v1/multiclass",
            "v1/cat-onehot",
            "v1/cat-ctr",
            "v1/cat-combo-ctr-depth10",
            "v1/text-bow",
            "v1/text-mixed-wide",
            "v2/multi-logloss",
        ] {
            let model = Model::from_path(corpus.join(case).join("model.cbm")).expect("it loads");
            let text = std::fs::read_to_string(corpus.join(case).join("rows.tsv")).expect("rows");
            let rows: Vec<_> = corpus_rows(&model, &text).into_iter().cycle().take(65).collect();
            let mut generic = model.clone();
            generic.quantized_row = None;
            generic.feature_kernel = None;
            generic.ctr_kernel = None;
            generic.float_kernel = None;
            let score = |row| generic.predict_vector_features(row).expect("generic scores");
            let expected: Vec<Vec<f64>> = rows.iter().map(score).collect();
            let mut batch = model.batch().expect("the plan builds");
            let mut scores = Vec::new();
            for count in [65, 1, 16, 2, 15, 3, 64, 4, 17, 5, 8, 6, 9, 7, 7, 8, 1, 65] {
                let (taken, _rest) = rows.split_at(count);
                let bits = score_bits(&mut batch, model.dimension(), taken, &mut scores);
                let wanted: Vec<_> =
                    expected.iter().take(count).flatten().map(|value| value.to_bits()).collect();
                assert_eq!(bits, wanted, "{case}, {count} rows");
            }
        }
    }

    #[test]
    fn the_wide_text_corpus_model_uses_the_quantized_row() {
        let case = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/text-mixed-wide");
        let model = Model::from_path(format!("{case}/model.cbm")).expect("corpus model loads");
        assert!(model.feature_kernel.is_none(), "the case must exceed the compact kernel");
        let kernel = model.quantized_row.as_ref().expect("the quantized plan is loaded");
        let quantized = kernel.plan.columns.quantized().expect("the columns are quantized");
        let splits_on =
            |source: fn(&BinSource) -> bool| quantized.bins.iter().any(|bin| source(&bin.source));
        assert!(splits_on(|source| matches!(source, BinSource::Estimated(_))), "a text output");
        assert!(splits_on(|source| matches!(source, BinSource::OneHot(_))), "a category value");
        assert!(splits_on(|source| matches!(source, BinSource::Ctr(_))), "a category statistic");
        let rows = std::fs::read_to_string(format!("{case}/rows.tsv")).expect("corpus rows load");
        assert_quantized_matches_generic(&model, &corpus_rows(&model, &rows));
    }

    #[test]
    fn multiclass_text_scores_match_the_generic_kernel_bit_for_bit() {
        let case = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/text-mixed-wide");
        let source = Model::from_path(format!("{case}/model.cbm")).expect("corpus model loads");
        let rows = std::fs::read_to_string(format!("{case}/rows.tsv")).expect("corpus rows");
        // Keep real text calcers and splits, but give each leaf three distinct outputs.
        let splits = source
            .tree_slices()
            .iter()
            .flat_map(crate::model::TreeLayout::splits)
            .filter(|split| matches!(split, Split::Estimated { .. }))
            .copied()
            .collect::<Vec<_>>();
        assert!(splits.len() > 1, "exercise multiple text splits");
        let trees = splits
            .into_iter()
            .cycle()
            .take(crate::feature_kernel::STACK_PREDICATES + 1)
            .map(|split| {
                ObliviousTree::with_dimension(vec![split], vec![0.0, 1.0, -2.0, 3.0, -4.0, 5.0], 3)
                    .expect("valid three-class stump")
            })
            .collect();
        let model = Model::new(ModelParts {
            trees,
            features: source.features().clone(),
            scale_and_bias: ScaleAndBias::with_bias(1.5, vec![0.0, 0.25, -0.75])
                .expect("finite scale and biases"),
            loss: Loss::MultiClass,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: source.estimated,
            text: source.text,
        })
        .expect("valid multiclass text model");
        let kernel = model.quantized_row.as_ref().expect("quantized vector plan");
        assert!(kernel.strips.is_none());
        let mut generic = model.clone();
        generic.quantized_row = None;
        let mut scorer = model.scorer().expect("reusable scorer");
        let bits = |scores: Vec<f64>| scores.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let mut distinct = std::collections::BTreeSet::new();
        for row in corpus_rows(&model, &rows) {
            let expected = bits(generic.predict_vector_features(&row).expect("generic scores"));
            assert_eq!(bits(model.predict_vector_features(&row).expect("vector scores")), expected);
            assert_eq!(
                bits(scorer.predict_vector_features(&row).expect("reused scores")),
                expected
            );
            let _new_score = distinct.insert(expected);
        }
        assert!(distinct.len() > 1, "the text splits must change the scores");
    }

    #[test]
    fn the_strip_of_a_split_holds_the_codes_the_split_matches() {
        const LAST: u8 = 5;
        for threshold in 0..=LAST {
            for one_hot in [false, true] {
                let split = BinSplit { column: 0, threshold, one_hot };
                let strip = split.strip(3, 2, &[usize::from(LAST)]).expect("the column is known");
                assert_eq!((strip.tree, strip.position, strip.column), (3, 2, 0));
                let held: Vec<_> = (0..=LAST)
                    .filter(|code| (strip.first..=strip.last).contains(&usize::from(*code)))
                    .collect();
                let matched: Vec<_> = (0..=LAST).filter(|code| split.matches(*code)).collect();
                assert_eq!(held, matched, "threshold {threshold}, one-hot {one_hot}");
            }
        }
    }

    #[test]
    fn a_uniform_depth_is_the_common_tree_depth() {
        assert_eq!(uniform_depth(&[0, 6, 12, 18]), Some(6));
        assert_eq!(uniform_depth(&[0, 6, 12, 20]), None);
        assert_eq!(uniform_depth(&[0]), None);
        assert_eq!(uniform_depth(&[]), None);
    }

    #[test]
    fn the_numeric_leaf_index_matches_the_split_walk() {
        let numeric: Vec<_> = (0..6)
            .map(|column| BinSplit {
                column: u32::try_from(column).expect("small column index"),
                threshold: 1,
                one_hot: false,
            })
            .collect();
        let bins = [0_u8, 2, 1, 3, 0, 2];
        // Only positions 1, 3 and 5 exceed the threshold.
        assert_eq!(numeric_leaf_index(&numeric, &bins).expect("numeric splits"), 42);
        let short = bins.get(..4).expect("the fixture has six bins");
        assert!(matches!(
            numeric_leaf_index(&numeric, short),
            Err(crate::Error::Format(crate::FormatError::TreeShape))
        ));
    }

    #[test]
    fn scalar_walk_preserves_leaf_bits_and_tree_order_with_a_tail() {
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        let rows = [
            Features::new().cat("a").float(0.5),
            Features::new().cat("b").float(f64::from(next).midpoint(0.5)),
            Features::new().cat("unseen").float(f64::from(next)),
            Features::new().cat("a").float(f64::NAN),
        ];
        for (depth, one_hot, expected) in [
            (6_usize, false, ScalarWalk::Numeric6),
            (8, false, ScalarWalk::Numeric8),
            (6, true, ScalarWalk::General),
            (8, true, ScalarWalk::General),
        ] {
            let mut model = scalar_walk_model(depth, one_hot);
            let kernel = model.quantized_row.as_mut().expect("quantized row");
            kernel.strips = None;
            assert_eq!(kernel.walk, expected);
            assert_quantized_matches_generic(&model, &rows);
        }
    }

    fn scalar_walk_model(depth: usize, one_hot: bool) -> Model {
        let mut parts = ctr_model_parts();
        parts.features = FeatureMap::new(vec![
            (FeatureKind::Category, None),
            (FeatureKind::Float(NanMode::Max), None),
        ]);
        let mut splits = vec![Split::ctr(0, border(0.5)); depth - 1];
        splits.push(Split::float(feature(1), border(0.5), NanMode::Max));
        parts.trees = (0..513_u32)
            .map(|tree| {
                splits.rotate_left(1);
                if one_hot && tree == 512 {
                    *splits.last_mut().expect("nonempty tree") =
                        Split::one_hot(feature(0), category_hash("b"));
                }
                let leaves = (0..(1_u32 << depth))
                    .map(|leaf| match tree {
                        0 => 1e16,
                        1 => 1.0,
                        2 => -1e16,
                        _ => f64::from(tree + leaf) / 7.0,
                    })
                    .collect();
                ObliviousTree::new(splits.clone(), leaves).expect("valid tree")
            })
            .collect();
        Model::new(parts).expect("valid model")
    }

    #[test]
    fn the_row_tables_change_no_bit_and_keep_to_their_budget() {
        for case in ["text-mixed-wide", "cat-combo-ctr-depth10"] {
            let case = format!("{}/../../corpus/v1/{case}", env!("CARGO_MANIFEST_DIR"));
            let file = format!("{case}/model.cbm");
            let rows = std::fs::read_to_string(format!("{case}/rows.tsv")).expect("corpus rows");
            let model = Model::from_path(&file).expect("corpus model loads");
            let kernel = model.quantized_row.as_ref().expect("the quantized plan is loaded");
            assert!(kernel.strips.is_some(), "{case} must use the strips");
            assert!(
                kernel.codes.as_ref().is_some_and(|codes| !codes.is_empty()),
                "{case} must use the codes of its tables"
            );
            let rows = corpus_rows(&model, &rows);
            assert_quantized_matches_generic(&model, &rows);

            let strips = kernel.strips.as_ref().map_or(0, RowStrips::bytes);
            let codes = kernel.codes.iter().flatten().map(|table| table.codes.len()).sum::<usize>();
            let full =
                kernel.levels.as_ref().map_or(0, crate::levels::Levels::bytes) + strips + codes;
            for (budget, built) in
                [(full, (true, true)), (full - 1, (true, false)), (0, (false, false))]
            {
                let options = LoadOptions::default().with_max_row_table_bytes(budget);
                let limited =
                    Model::from_path_with_options(&file, &options).expect("the model loads");
                let plan = limited.quantized_row.as_ref().expect("the quantized plan is loaded");
                assert_eq!((plan.strips.is_some(), plan.codes.is_some()), built, "{budget} bytes");
                assert_quantized_matches_generic(&limited, &rows);
            }
        }
    }

    #[test]
    fn a_fifty_tree_depth_ten_ctr_model_uses_the_quantized_row() {
        let model = target_mixed_model(1);
        assert_eq!(model.trees(), 50, "the target model has fifty trees");
        assert_eq!(model.max_depth(), 10, "the target model is depth ten");
        assert!(model.quantized_row.is_some(), "the target model uses the quantized row");
        assert!(model.feature_kernel.is_none(), "the legacy kernel rejects over 256 predicates");
        let build_row = |value: &str| {
            let mut row = Features::new();
            for _ in 0..6 {
                row = row.cat(value);
            }
            row
        };
        let rows = [build_row("a"), build_row("b"), build_row("unseen"), build_row("a")];
        assert_quantized_matches_generic(&model, &rows);
    }

    /// Stumps over `columns` float columns, one split each, and a one-hot split.
    fn wide_model(columns: usize) -> Model {
        let mut kinds = vec![(FeatureKind::Float(NanMode::Min), None); columns];
        kinds.push((FeatureKind::Category, None));
        let mut trees: Vec<_> = (0..columns)
            .map(|column| {
                let low = f64::from(u32::try_from(column).expect("the column fits"));
                let split = Split::float(feature(column), border(0.0), NanMode::Min);
                ObliviousTree::new(vec![split], vec![low / 7.0, -low / 3.0]).expect("a stump")
            })
            .collect();
        let split = Split::one_hot(feature(columns), category_hash("b"));
        trees.push(ObliviousTree::new(vec![split], vec![0.5, 1.5]).expect("a stump"));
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

    fn wide_uniform_model(depth: usize) -> Model {
        let mut kinds = vec![(FeatureKind::Float(NanMode::Min), None); 1_000];
        kinds.push((FeatureKind::Category, None));
        let projection =
            Projection { cats: vec![feature(1_000)], floats: Vec::new(), one_hots: Vec::new() };
        let ctr = CtrFeature {
            table: 0,
            ctr_type: CtrType::Borders,
            target_border: 0,
            prior_num: 0.0,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            projection,
        };
        let hash = combine(0, sign_extend(category_hash("a")));
        let table = CtrTable::new(
            vec![(hash, 0_u32)],
            CtrValues::History { counts: vec![0, 10], classes: 2 },
            0,
        )
        .expect("table is valid");
        let leaves = 1_usize << depth;
        let trees = (0..64_usize)
            .map(|tree| {
                let mut splits: Vec<_> = (0..depth)
                    .map(|position| {
                        let column = (tree * depth + position) % 1_000;
                        Split::float(feature(column), border(0.5), NanMode::Min)
                    })
                    .collect();
                if tree == 0 {
                    *splits.first_mut().expect("a nonzero depth") = Split::ctr(0, border(0.5));
                }
                let values = (0..leaves)
                    .map(|leaf| f64::from(u32::try_from(tree * leaves + leaf).expect("fits")) / 7.0)
                    .collect();
                ObliviousTree::new(splits, values).expect("a uniform tree")
            })
            .collect();
        Model::new(ModelParts {
            trees,
            features: FeatureMap::new(kinds),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: vec![ctr],
            ctr_tables: vec![table],
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn wide_uniform_depth_models_select_the_fixed_walk() {
        let row = (0..1_000).fold(Features::new(), |row, _| row.float(0.5)).cat("unused");
        for (depth, expected) in [(6_usize, ScalarWalk::Numeric6), (8, ScalarWalk::Numeric8)] {
            let model = wide_uniform_model(depth);
            let kernel = model.quantized_row.as_ref().expect("the quantized plan is loaded");
            assert!(kernel.strips.is_some(), "the strips fit their limit");
            let plan = kernel.plan.columns.quantized().expect("quantized columns");
            assert_eq!(kernel.walk, expected, "depth {depth}");
            let codes = vec![1_u8; plan.bins.len()];
            assert!(
                kernel.strips_for(&codes, plan.splits.len()).is_none(),
                "a wide row walks the depth-{depth} splits"
            );
            assert_quantized_matches_generic(&model, std::slice::from_ref(&row));
        }
    }

    #[test]
    fn a_wide_model_reads_the_strips_only_for_a_row_with_few_active_columns() {
        const COLUMNS: usize = 2_800;
        // 2801 splits in 44 groups: a strip costs two splits, so 31 columns pay.
        const PAYING: usize = 31;
        let model = wide_model(COLUMNS);
        let kernel = model.quantized_row.as_ref().expect("the quantized plan is loaded");
        assert!(kernel.strips.is_some(), "the strips fit their limit");
        let pays = |active: usize| {
            let codes: Vec<_> = (0..=COLUMNS).map(|column| u8::from(column < active)).collect();
            kernel.strips_for(&codes, COLUMNS + 1).is_some()
        };
        assert!(pays(0) && pays(PAYING) && !pays(PAYING + 1) && !pays(COLUMNS));
        let row = |active: usize| {
            let floats = (0..COLUMNS).map(|column| f64::from(u8::from(column < active)));
            floats.fold(Features::new(), Features::float).cat("unseen")
        };
        let rows = [0, 1, PAYING, PAYING + 1, COLUMNS / 2, COLUMNS].map(row);
        assert_quantized_matches_generic(&model, &rows);
    }

    #[test]
    fn a_multiclass_ctr_model_reads_the_table_codes_and_builds_no_strips() {
        let model = target_mixed_model(3);
        let kernel = model.quantized_row.as_ref().expect("the quantized plan is loaded");
        assert!(kernel.strips.is_none(), "a vector model does not read strips");
        assert!(kernel.codes.as_ref().is_some_and(|codes| codes.len() == 4), "one per table");
        let mut generic = model.clone();
        generic.quantized_row = None;
        for values in [["a"; 6], ["b"; 6], ["a", "b", "a", "a", "unseen", "a"]] {
            let row = values.into_iter().fold(Features::new(), Features::cat);
            let bits = |scores: Vec<f64>| scores.into_iter().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(
                bits(model.predict_vector_features(&row).expect("quantized scores")),
                bits(generic.predict_vector_features(&row).expect("generic scores")),
                "the table codes preserve the vector bits of {values:?}"
            );
        }
    }

    #[test]
    fn a_large_mixed_multiclass_model_preserves_the_generic_vector_scores() {
        let mut kinds = vec![(FeatureKind::Category, None)];
        kinds.extend((0..33).map(|_| (FeatureKind::Float(NanMode::Min), None)));
        let mut trees = vec![
            ObliviousTree::with_dimension(
                vec![Split::one_hot(feature(0), category_hash("b"))],
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                3,
            )
            .expect("tree is valid"),
        ];
        for index in 0..33_usize {
            trees.push(
                ObliviousTree::with_dimension(
                    vec![Split::float(feature(index + 1), border(0.5), NanMode::Min)],
                    vec![0.5, -0.25, 1.5, 2.0, -1.0, 0.75],
                    3,
                )
                .expect("tree is valid"),
            );
        }
        let trees = trees.iter().cycle().take(513).cloned().collect();
        let model = Model::new(ModelParts {
            trees,
            features: FeatureMap::new(kinds),
            scale_and_bias: ScaleAndBias::with_bias(1.0, vec![0.0, 0.0, 0.0])
                .expect("scale is finite"),
            loss: Loss::MultiClass,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid");
        assert!(model.quantized_row.is_some(), "the mixed multiclass plan is selected");
        assert!(model.feature_kernel.is_none(), "the feature kernel does not cover this shape");
        let mut generic = model.clone();
        generic.quantized_row = None;
        let build_row = |cat: &str, value: f64| {
            let mut row = Features::new().cat(cat);
            for _ in 0..33 {
                row = row.float(value);
            }
            row
        };
        let examples = [build_row("a", 0.0), build_row("b", 1.0), build_row("unseen", f64::NAN)];
        let rows: Vec<_> = examples.into_iter().cycle().take(8_197).collect();
        let mut expected = Vec::new();
        for row in &rows {
            let generic_row = generic.predict_vector_features(row).expect("generic score");
            let single_row = model.predict_vector_features(row).expect("quantized score");
            assert_eq!(
                generic_row.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                single_row.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                "single-row quantization preserves the vector bits"
            );
            expected.extend(generic_row.into_iter().map(f64::to_bits));
        }
        let mut batch = model.batch().expect("batch");
        let mut scores = Vec::new();
        batch.predict_vector_many_features(&rows, &mut scores).expect("batch scores");
        assert_eq!(
            scores.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected,
            "the batch preserves the vector bits across the block boundary"
        );
    }

    #[test]
    fn a_category_with_more_than_255_values_keeps_the_predicate_path() {
        let trees = (0..256_u32)
            .map(|code| {
                let hash = category_hash(&code.to_string());
                ObliviousTree::new(vec![Split::one_hot(feature(0), hash)], vec![0.0, 1.0])
                    .expect("tree is valid")
            })
            .collect();
        let model = Model::new(ModelParts {
            trees,
            features: FeatureMap::new(vec![(FeatureKind::Category, None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid");
        let mut batch = model.batch().expect("batch");
        let plan = batch.ensure_plan().expect("plan");
        assert!(
            plan.columns.quantized().is_none(),
            "256 category codes cannot fit with a miss code"
        );
        let rows = ["0", "255", "unseen"].map(|cat| Features::new().cat(cat));
        let mut scores = Vec::new();
        batch.predict_many_features(&rows, &mut scores).expect("batch scores");
        assert_eq!(scores, [1.0, 1.0, 0.0], "known hashes match and the miss does not");
    }

    #[test]
    fn the_block_size_respects_both_budgets() {
        assert_eq!(block_rows(460, 1, 100_000), 569, "bits budget wins");
        assert_eq!(block_rows(10, 10_000, 100_000), 13, "sums budget wins");
        assert_eq!(block_rows(0, 1, 100_000), BLOCK_MAX, "no predicates means the cap");
        assert_eq!(block_rows(460, 1, 100), 100, "never beyond the batch");
        assert_eq!(block_rows(460, 1, 0), 1, "an empty batch still has one row slot");
    }

    #[test]
    fn every_row_belongs_to_exactly_one_block() {
        let mut seen = Vec::new();
        for (start, end) in blocks(1000, 128) {
            seen.extend(start..end);
        }
        assert_eq!(seen, (0..1000).collect::<Vec<_>>());
        assert_eq!(blocks(0, 128).count(), 0);
    }
}
