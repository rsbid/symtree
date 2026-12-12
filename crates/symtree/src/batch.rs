//! A reusable batch scorer.
//!
//! The per-row kernel evaluates every split of every tree: a CTR projection is
//! re-hashed and a CTR table re-searched for every tree that uses the same
//! feature, and a float feature is narrowed to `f32` once per split. A batch
//! has a better order: the split kinds that depend only on the row are computed
//! once per row into a compact block, and every tree then reads that block.
//!
//! The plan is built once per [`Batch`] from the validated model. The scratch
//! buffers grow on the first call and are reused afterwards, so a steady batch
//! call allocates only what the caller adds to the output vector.
//!
//! The arithmetic is unchanged: the same CTR table and formula, the same `f32`
//! narrowing and strict comparison, and each row is still summed over the trees
//! in model order. Only work that does not depend on the tree is moved.

use crate::error::{Error, FormatError, ShapeError};
use crate::features::Features;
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
}

impl<'model> Batch<'model> {
    fn new(model: &'model Model) -> Result<Self, Error> {
        Ok(Self { model, plan: Plan::build(model)?, scratch: Scratch::default() })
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
        let model = self.model;
        for (index, values) in rows.iter().enumerate() {
            model.check_float_row(values)?;
            let raw = self.raw_scalar_float(values)?;
            let target = scores.get_mut(index).ok_or(FormatError::TreeShape)?;
            *target = model.scale_and_bias().apply(raw);
        }
        Ok(())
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
        let model = self.model;
        for (index, values) in rows.iter().enumerate() {
            model.check_feature_row(values)?;
            let raw = self.raw_scalar_features(values)?;
            let target = scores.get_mut(index).ok_or(FormatError::TreeShape)?;
            *target = model.scale_and_bias().apply(raw);
        }
        Ok(())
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
        self.resize_vectors(rows.len(), scores)?;
        let model = self.model;
        for (index, values) in rows.iter().enumerate() {
            model.check_float_row(values)?;
            let target = vector_slice(scores, index, dimension)?;
            self.raw_vector_float(values, target)?;
            model.scale_and_bias().apply_into(target)?;
        }
        Ok(())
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
        self.resize_vectors(rows.len(), scores)?;
        let model = self.model;
        for (index, values) in rows.iter().enumerate() {
            model.check_feature_row(values)?;
            let target = vector_slice(scores, index, dimension)?;
            self.raw_vector_features(values, target)?;
            model.scale_and_bias().apply_into(target)?;
        }
        Ok(())
    }

    fn resize_vectors(&self, rows: usize, scores: &mut Vec<f64>) -> Result<(), Error> {
        let total = rows.checked_mul(self.model.dimension()).ok_or(FormatError::LimitExceeded)?;
        scores.clear();
        scores.resize(total, 0.0_f64);
        Ok(())
    }

    fn raw_scalar_float(&mut self, values: &[f64]) -> Result<f64, Error> {
        let model = self.model;
        if let Some(kernel) = fast_kernel(model) {
            self.scratch.bins.resize(kernel.slot_count(), 0);
            return kernel.sum(values, model.leaves(), &mut self.scratch.bins);
        }
        prepare(model, &self.plan, &mut self.scratch, &FloatRow::new(values))?;
        sum_scalar(model, &self.plan, &self.scratch)
    }

    fn raw_scalar_features(&mut self, values: &Features) -> Result<f64, Error> {
        prepare(self.model, &self.plan, &mut self.scratch, &FeatureRow::new(values))?;
        sum_scalar(self.model, &self.plan, &self.scratch)
    }

    fn raw_vector_float(&mut self, values: &[f64], output: &mut [f64]) -> Result<(), Error> {
        let model = self.model;
        if let Some(kernel) = fast_kernel(model) {
            self.scratch.bins.resize(kernel.slot_count(), 0);
            kernel.fill_bins(values, &mut self.scratch.bins)?;
            return kernel.sum_vector(&self.scratch.bins, model.leaves(), output);
        }
        prepare(model, &self.plan, &mut self.scratch, &FloatRow::new(values))?;
        output.fill(0.0_f64);
        sum_vector(model, &self.plan, &self.scratch, output)
    }

    fn raw_vector_features(&mut self, values: &Features, output: &mut [f64]) -> Result<(), Error> {
        prepare(self.model, &self.plan, &mut self.scratch, &FeatureRow::new(values))?;
        output.fill(0.0_f64);
        sum_vector(self.model, &self.plan, &self.scratch, output)
    }
}

fn vector_slice(scores: &mut [f64], index: usize, dimension: usize) -> Result<&mut [f64], Error> {
    let start = index.checked_mul(dimension).ok_or(FormatError::TreeShape)?;
    let end = start.checked_add(dimension).ok_or(FormatError::TreeShape)?;
    scores.get_mut(start..end).ok_or_else(|| FormatError::TreeShape.into())
}

fn fast_kernel(model: &Model) -> Option<&FloatKernel> {
    model.float_kernel.as_ref().filter(|kernel| kernel.slot_count() <= STACK_BINS)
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

/// The row block every tree reads.
#[derive(Debug, Default)]
struct Scratch {
    bins: Vec<u32>,
    cat_hashes: Vec<u32>,
    projection_hashes: Vec<u64>,
    buckets: Vec<Option<u32>>,
    ctr_values: Vec<f32>,
    estimated: Vec<f32>,
    bits: Vec<u8>,
}

fn prepare(model: &Model, plan: &Plan, scratch: &mut Scratch, row: &impl Row) -> Result<(), Error> {
    prepare_floats(plan, scratch, row)?;
    prepare_categories(plan, scratch, row)?;
    prepare_ctr(model, plan, scratch, row)?;
    model.text_outputs(row, &mut scratch.estimated)?;
    prepare_bits(plan, scratch)
}

/// Evaluate every distinct predicate once; the tree loop only reads bits.
fn prepare_bits(plan: &Plan, scratch: &mut Scratch) -> Result<(), Error> {
    let Scratch { bins, cat_hashes, ctr_values, estimated, bits, .. } = scratch;
    bits.resize(plan.predicates.len(), 0);
    for (predicate, bit) in plan.predicates.iter().zip(bits.iter_mut()) {
        *bit = u8::from(match *predicate {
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

fn leaf_index(plan: &Plan, scratch: &Scratch, tree: usize) -> Result<usize, Error> {
    let start = *plan.tree_offsets.get(tree).ok_or(FormatError::TreeShape)?;
    let next = tree.checked_add(1).ok_or(FormatError::TreeShape)?;
    let end = *plan.tree_offsets.get(next).ok_or(FormatError::TreeShape)?;
    let splits = plan.splits.get(start..end).ok_or(FormatError::TreeShape)?;
    let bits = scratch.bits.as_slice();
    let mut index = 0_usize;
    for (position, predicate) in splits.iter().enumerate() {
        if *bits.get(*predicate).ok_or(FormatError::TreeShape)? != 0 {
            index |= 1_usize << position;
        }
    }
    Ok(index)
}

fn sum_scalar(model: &Model, plan: &Plan, scratch: &Scratch) -> Result<f64, Error> {
    let leaves = model.leaves();
    let mut raw = 0.0_f64;
    for tree_index in 0..model.trees() {
        let index = leaf_index(plan, scratch, tree_index)?;
        let tree_leaves = leaves.tree(tree_index).ok_or(FormatError::TreeShape)?;
        raw += *tree_leaves.get(index).ok_or(FormatError::TreeShape)?;
    }
    Ok(raw)
}

fn sum_vector(
    model: &Model,
    plan: &Plan,
    scratch: &Scratch,
    output: &mut [f64],
) -> Result<(), Error> {
    let dimension = output.len();
    if dimension != model.dimension() {
        return Err(FormatError::TreeShape.into());
    }
    let leaves = model.leaves();
    for tree_index in 0..model.trees() {
        let index = leaf_index(plan, scratch, tree_index)?;
        let start = index.checked_mul(dimension).ok_or(FormatError::TreeShape)?;
        let end = start.checked_add(dimension).ok_or(FormatError::TreeShape)?;
        let block = leaves
            .tree(tree_index)
            .ok_or(FormatError::TreeShape)?
            .get(start..end)
            .ok_or(FormatError::TreeShape)?;
        for (slot, value) in output.iter_mut().zip(block) {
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
        let split = Split::float(feature(0), border(0.5), NanMode::Max);
        let model = float_model(NanMode::Max, vec![split], vec![1.0, 2.0]);
        for value in [0.0_f64, 0.5, midpoint, f64::from(next), f64::NAN] {
            let mut generic = model.clone();
            generic.float_kernel = None;
            assert_eq!(
                score(&model, &[value]).to_bits(),
                generic.predict(&[value]).expect("the row is valid").to_bits(),
                "value {value} diverged on the batch path"
            );
        }
    }

    #[test]
    fn a_forbidden_nan_is_a_batch_shape_error() {
        let split = Split::float(feature(0), border(0.5), NanMode::Forbidden);
        let model = float_model(NanMode::Forbidden, vec![split], vec![1.0, 2.0]);
        let mut batch = model.batch().expect("the plan builds");
        let mut scores = Vec::new();
        let error = batch.predict_many(&[&[f64::NAN]], &mut scores).expect_err("NaN is forbidden");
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
}
