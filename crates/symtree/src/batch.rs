//! A reusable batch scorer.
//!
//! The per-row kernel evaluates every split of every tree. A batch can do the
//! tree-independent work once per row — float bins, category hashes, CTR
//! projections and table lookups — and it can order the remaining work so that
//! one tree's leaf block is read once per row block instead of once per row.
//!
//! [`Batch`] builds a plan once: each distinct split condition becomes a
//! predicate, predicates are deduplicated (CatBoost shares splits between
//! trees), and the tree splits are stored as predicate indices. Rows are scored
//! in blocks. Inside a block the predicates are computed column by column, one
//! byte per row, and the tree loop is "tree outside, rows inside": a tree's
//! leaf block is loaded once and reused by every row of the block.
//!
//! The arithmetic is unchanged: the same CTR table and formula, the same `f32`
//! narrowing and strict comparison, and each row is still summed over the trees
//! in model order. Only the loop order and the redundant work are different.

use crate::error::{Error, FormatError, ShapeError};
use crate::features::Features;
use crate::float_batch::FloatBatch;
use crate::float_kernel::{FloatKernel, STACK_BINS};
use crate::model::{Model, Split};
use crate::row::{FeatureRow, FloatRow, Row};
use crate::types::{FeatureIndex, NanMode, narrow_to_f32};

/// Smallest batch that pays for building the split plan.
///
/// Below it the public `*_many` methods keep the per-row loop: a plan is
/// proportional to the model, not to the batch, so for a few rows it would cost
/// more than it saves.
pub(crate) const BATCH_MIN_ROWS: usize = 64;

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
    /// The returned [`Batch`] builds a split plan once and reuses its scratch
    /// buffers across calls. Predictions are identical to the single-row
    /// methods, bit for bit; the convenience `*_many` methods use the same plan
    /// for a batch of 64 rows or more.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] only for a model whose validated trees cannot be
    /// planned, which the readers reject before this call.
    pub fn batch(&self) -> Result<Batch<'_>, Error> {
        Batch::new(self)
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

/// A reusable batch scorer with one plan and one set of scratch buffers.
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
    plan: Plan,
    scratch: Scratch,
    kernel: Option<&'model FloatKernel>,
    /// Compact byte-index kernel for float-only models whose trees fit.
    compact: Option<FloatBatch<'model>>,
    /// Whether float rows should use the blocked plan. A small float model
    /// keeps the per-row kernel; a large leaf array or any category/text
    /// feature uses the block.
    blocked: bool,
}

impl<'model> Batch<'model> {
    fn new(model: &'model Model) -> Result<Self, Error> {
        let kernel = model.float_kernel.as_ref().filter(|kernel| kernel.slot_count() <= STACK_BINS);
        let blocked = model.uses_blocked_batch();
        let compact = FloatBatch::new(model)?;
        Ok(Self {
            model,
            plan: Plan::build(model)?,
            scratch: Scratch::default(),
            kernel,
            compact,
            blocked,
        })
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
        if let Some(compact) = self.compact.as_mut() {
            return compact.score(rows, scores, dimension);
        }
        if !self.blocked {
            return self.score_float_kernel(rows, scores, dimension);
        }
        let stride = self.begin_blocks(dimension, rows.len())?;
        let model = self.model;
        for (start, end) in blocks(rows.len(), stride) {
            let target = scores
                .get_mut(start.saturating_mul(dimension)..end.saturating_mul(dimension))
                .ok_or(FormatError::TreeShape)?;
            let block = rows.get(start..end).ok_or(FormatError::TreeShape)?;
            for (offset, values) in block.iter().enumerate() {
                model.check_float_row(values)?;
                let position = BlockPosition { index: offset, stride };
                self.prepare_row(&FloatRow::new(values), position)?;
            }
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
                let raw = kernel.sum(values, model.leaves(), &mut self.scratch.bins)?;
                let target = scores.get_mut(index).ok_or(FormatError::TreeShape)?;
                *target = model.scale_and_bias().apply(raw);
                continue;
            }
            let start = index.checked_mul(dimension).ok_or(FormatError::TreeShape)?;
            let end = start.checked_add(dimension).ok_or(FormatError::TreeShape)?;
            let target = scores.get_mut(start..end).ok_or(FormatError::TreeShape)?;
            target.fill(0.0_f64);
            kernel.fill_bins(values, &mut self.scratch.bins)?;
            kernel.sum_vector(&self.scratch.bins, model.leaves(), target)?;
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
        let stride = self.begin_blocks(dimension, rows.len())?;
        let model = self.model;
        for (start, end) in blocks(rows.len(), stride) {
            let target = scores
                .get_mut(start.saturating_mul(dimension)..end.saturating_mul(dimension))
                .ok_or(FormatError::TreeShape)?;
            let block = rows.get(start..end).ok_or(FormatError::TreeShape)?;
            for (offset, values) in block.iter().enumerate() {
                model.check_feature_row(values)?;
                let position = BlockPosition { index: offset, stride };
                self.prepare_row(&FeatureRow::new(values), position)?;
            }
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

    /// Size the scratch for one block and return the stride every row uses.
    fn begin_blocks(&mut self, dimension: usize, rows: usize) -> Result<usize, Error> {
        let stride = block_rows(self.plan.predicates.len(), dimension, rows);
        let predicates = self.plan.predicates.len();
        let bits = predicates.checked_mul(stride).ok_or(FormatError::LimitExceeded)?;
        self.scratch.bits.clear();
        self.scratch.bits.resize(bits, 0);
        self.scratch.indexes.clear();
        self.scratch.indexes.resize(stride, 0);
        Ok(stride)
    }

    /// Evaluate every predicate for one row and write its column byte.
    fn prepare_row(&mut self, row: &impl Row, position: BlockPosition) -> Result<(), Error> {
        prepare_floats(&self.plan, &mut self.scratch, row)?;
        prepare_categories(&self.plan, &mut self.scratch, row)?;
        prepare_ctr(self.model, &self.plan, &mut self.scratch, row)?;
        self.model.text_outputs(row, &mut self.scratch.estimated)?;
        write_bits(&self.plan, &mut self.scratch, position)
    }

    /// Sum one block "tree outside, rows inside": a tree's leaf block is read
    /// once for the whole block, and every row still accumulates trees in order.
    fn accumulate_block(&mut self, block: &mut BlockTarget<'_>) -> Result<(), Error> {
        let model = self.model;
        let plan = &self.plan;
        let Scratch { bits, indexes, .. } = &mut self.scratch;
        let indexes = indexes.get_mut(..block.len).ok_or(FormatError::TreeShape)?;
        let mut columns = Columns { bits: bits.as_slice(), indexes, stride: block.stride };
        let leaves = model.leaves();
        for tree in 0..model.trees() {
            columns.tree(plan, tree)?;
            let leaf_values = leaves.tree(tree).ok_or(FormatError::TreeShape)?;
            gather(leaf_values, &*columns.indexes, &mut *block.output, block.dimension)?;
        }
        Ok(())
    }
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
#[derive(Debug)]
struct FloatSlot {
    flat: FeatureIndex,
    nan_mode: NanMode,
    borders: Vec<f32>,
}

/// A sortable identity of a projection; equal keys hash identically.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ProjectionKey {
    cats: Vec<usize>,
    floats: Vec<(usize, u32)>,
    one_hots: Vec<(usize, u32)>,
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

/// One CTR feature a tree actually uses, with the slot of its table.
#[derive(Debug, Clone, Copy)]
struct UsedCtr {
    feature: usize,
    table: usize,
}

/// The model compiled for batch scoring.
#[derive(Debug, Default)]
struct Plan {
    float_keys: Vec<FloatKey>,
    float_slots: Vec<FloatSlot>,
    cat_slots: Vec<FeatureIndex>,
    tree_offsets: Vec<usize>,
    /// Predicate indices in model order; a tree owns a range of this vector.
    splits: Vec<usize>,
    predicates: Vec<Predicate>,
    projections: Vec<usize>,
    tables: Vec<(usize, usize)>,
    used_ctr: Vec<UsedCtr>,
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
        let KeySets { float, cat, ctr } = collect_keys(model)?;
        let groups = group_ctr(model, &ctr)?;
        let mut plan = Self {
            float_keys: float,
            float_slots: Vec::new(),
            cat_slots: Vec::new(),
            tree_offsets: Vec::new(),
            splits: Vec::new(),
            predicates: Vec::new(),
            projections: groups.projections,
            tables: groups.tables,
            used_ctr: groups.used,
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
        plan.predicates.clone_from(&keys);
        plan.predicates.sort_unstable();
        plan.predicates.dedup();
        for key in keys {
            plan.splits.push(
                plan.predicates.binary_search(&key).map_err(|_error| FormatError::TreeShape)?,
            );
        }
        Ok(plan)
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

fn projection_key(projection: &crate::ctr::Projection) -> ProjectionKey {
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

/// One projection slot per distinct projection, one table slot per table.
struct CtrGroups {
    projections: Vec<usize>,
    tables: Vec<(usize, usize)>,
    used: Vec<UsedCtr>,
}

fn group_ctr(model: &Model, used_features: &[usize]) -> Result<CtrGroups, Error> {
    let mut entries = Vec::with_capacity(used_features.len());
    for (position, feature) in used_features.iter().enumerate() {
        let projection = &model.ctr_feature(*feature)?.projection;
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
        let table = model.ctr_feature(*feature)?.table;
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
    buckets: Vec<Option<usize>>,
    ctr_values: Vec<f32>,
    estimated: Vec<f32>,
    /// Predicate columns: `bits[predicate * stride + row]`.
    bits: Vec<u8>,
    /// One leaf index per row of the current block.
    indexes: Vec<u32>,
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
struct Columns<'columns> {
    bits: &'columns [u8],
    indexes: &'columns mut [u32],
    stride: usize,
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
    scratch.projection_hashes.clear();
    for feature in &plan.projections {
        let projection = &model.ctr_feature(*feature)?.projection;
        scratch.projection_hashes.push(projection.hash(row)?);
    }
    scratch.buckets.clear();
    for (table_index, projection) in &plan.tables {
        let hash = *scratch.projection_hashes.get(*projection).ok_or(FormatError::TreeShape)?;
        scratch.buckets.push(model.ctr_table(*table_index)?.lookup(hash));
    }
    scratch.ctr_values.clear();
    for used in &plan.used_ctr {
        let feature = model.ctr_feature(used.feature)?;
        let bucket = *scratch.buckets.get(used.table).ok_or(FormatError::TreeShape)?;
        scratch.ctr_values.push(model.ctr_table(feature.table)?.value(feature, bucket));
    }
    Ok(())
}

/// Evaluate every distinct predicate for one row and write the column byte.
fn write_bits(plan: &Plan, scratch: &mut Scratch, position: BlockPosition) -> Result<(), Error> {
    let Scratch { bins, cat_hashes, ctr_values, estimated, bits, .. } = scratch;
    let mut offset = position.index;
    for predicate in &plan.predicates {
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

impl Columns<'_> {
    /// Assemble one tree's leaf index for every row of the block.
    fn tree(&mut self, plan: &Plan, tree: usize) -> Result<(), Error> {
        self.indexes.fill(0);
        let start = *plan.tree_offsets.get(tree).ok_or(FormatError::TreeShape)?;
        let next = tree.checked_add(1).ok_or(FormatError::TreeShape)?;
        let end = *plan.tree_offsets.get(next).ok_or(FormatError::TreeShape)?;
        let splits = plan.splits.get(start..end).ok_or(FormatError::TreeShape)?;
        for (position, predicate) in splits.iter().enumerate() {
            let column = predicate.checked_mul(self.stride).ok_or(FormatError::LimitExceeded)?;
            let column_end =
                column.checked_add(self.indexes.len()).ok_or(FormatError::LimitExceeded)?;
            let column = self.bits.get(column..column_end).ok_or(FormatError::TreeShape)?;
            for (slot, bit) in self.indexes.iter_mut().zip(column) {
                *slot |= u32::from(*bit) << position;
            }
        }
        Ok(())
    }
}

fn gather(
    leaf_values: &[f64],
    indexes: &[u32],
    output: &mut [f64],
    dimension: usize,
) -> Result<(), Error> {
    if dimension == 1 {
        for (sum, index) in output.iter_mut().zip(indexes) {
            let leaf = usize::try_from(*index).map_err(|_error| FormatError::TreeShape)?;
            *sum += *leaf_values.get(leaf).ok_or(FormatError::TreeShape)?;
        }
        return Ok(());
    }
    for (row, index) in indexes.iter().enumerate() {
        let leaf = usize::try_from(*index).map_err(|_error| FormatError::TreeShape)?;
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
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::{BLOCK_MAX, block_rows, blocks};
    use crate::ctr::{CtrFeature, CtrTable, CtrType, CtrValues, Projection};
    use crate::features::Features;
    use crate::hash::{category_hash, combine, sign_extend};
    use crate::loss::Loss;
    use crate::model::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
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
    fn a_shared_float_split_becomes_one_predicate() {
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
        let batch = model.batch().expect("the plan builds");
        assert_eq!(batch.plan.predicates.len(), 1, "two trees share one condition");
        assert_eq!(batch.plan.splits.len(), 2, "one predicate index per split use");
        assert_eq!(score(&model, &[1.0]).to_bits(), 4.0_f64.to_bits());
    }

    #[test]
    fn the_batch_keeps_the_f32_boundary_and_nan_modes() {
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        let midpoint = f64::from(next).midpoint(0.5);
        let rows =
            [0.5, midpoint, f64::from(next), f64::NAN].map(|value| Features::new().float(value));
        for (mode, nan_leaf) in [(NanMode::Min, 1.0_f64), (NanMode::Max, 2.0)] {
            let split = Split::float(feature(0), border(0.5), mode);
            let model = float_model(mode, vec![split], vec![1.0, 2.0]);
            let mut batch = model.batch().expect("the plan builds");
            let mut scores = Vec::new();
            batch.predict_many_features(&rows, &mut scores).expect("the rows are valid");
            assert_eq!(
                scores.iter().map(|score| score.to_bits()).collect::<Vec<_>>(),
                [1.0, 1.0, 2.0, nan_leaf].map(f64::to_bits),
                "blocked predictions with {mode:?}"
            );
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

    fn ctr_model() -> Model {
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
        Model::new(ModelParts {
            trees,
            features: FeatureMap::new(vec![(FeatureKind::Category, None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: vec![first, second],
            ctr_tables: vec![table],
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn one_projection_and_one_table_are_shared_by_both_ctr_features() {
        let model = ctr_model();
        let mut batch = model.batch().expect("the plan builds");
        assert_eq!(batch.plan.projections.len(), 1, "both features share the projection");
        assert_eq!(batch.plan.tables.len(), 1, "both features share the table");
        assert_eq!(batch.plan.used_ctr.len(), 2, "both features still have a value");
        let mut scores = Vec::new();
        batch
            .predict_many_features(&[Features::new().cat("a")], &mut scores)
            .expect("the row is valid");
        let single = model.predict_features(&Features::new().cat("a")).expect("the row is valid");
        assert_eq!(
            scores.first().copied().expect("one score").to_bits(),
            single.to_bits(),
            "the shared plan changes the CTR value"
        );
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
