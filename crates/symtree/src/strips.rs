//! Leaf indexes of every tree from one precomputed strip per feature value.
//!
//! An oblivious tree's leaf index is an `OR` of its split bits, and a split
//! reads one column. So for each column and each of its codes the bits of all
//! trees are known when the model loads: a strip with one lane per tree. A row
//! then costs one `OR` of strips per column instead of one branch per split.
//! A wide model has few splits per column, so a row that reads many columns is
//! cheaper to walk: [`Strips::pays`] decides for each row.

use crate::error::FormatError;

/// Trees of one group: the strip is read by groups, so the accumulator stays
/// in registers.
const LANES: usize = 64;

/// The largest table kept: past it the strips leave the processor's cache, and
/// reading them costs more than the walk over the splits.
const MAX_BYTES: usize = 1 << 23;

/// A lane of a strip: one byte for trees of depth at most eight.
pub(crate) trait Lane: Copy + Default + Into<usize> + std::ops::BitOrAssign {
    /// The lane with only the bit of split `position` set.
    fn bit(position: usize) -> Option<Self>;
}

impl Lane for u8 {
    fn bit(position: usize) -> Option<Self> {
        1_u8.checked_shl(u32::try_from(position).ok()?)
    }
}

impl Lane for u16 {
    fn bit(position: usize) -> Option<Self> {
        1_u16.checked_shl(u32::try_from(position).ok()?)
    }
}

/// One split as the strips need it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StripSplit {
    pub(crate) tree: usize,
    pub(crate) position: usize,
    pub(crate) column: usize,
    /// The codes of the column for which the split holds.
    pub(crate) first: usize,
    pub(crate) last: usize,
}

/// The strips of every column. Code zero satisfies no split and has no strip.
#[derive(Debug, Clone)]
pub(crate) struct Strips<L> {
    lanes: Vec<[L; LANES]>,
    /// The first group of each column's strip for code one.
    columns: Vec<u32>,
    groups: usize,
    trees: usize,
}

impl<L: Lane> Strips<L> {
    /// Build the strips, or nothing when they take more than `budget` bytes.
    ///
    /// `codes[column]` is the largest code of a column.
    pub(crate) fn new(
        trees: usize,
        codes: &[usize],
        splits: &[StripSplit],
        budget: usize,
    ) -> Option<Self> {
        let groups = trees.div_ceil(LANES);
        let mut columns = Vec::with_capacity(codes.len());
        let mut total = 0_usize;
        for count in codes {
            columns.push(u32::try_from(total).ok()?);
            total = total.checked_add(count.checked_mul(groups)?)?;
        }
        if total.checked_mul(size_of::<[L; LANES]>())? > budget.min(MAX_BYTES) {
            return None;
        }
        let mut lanes = vec![[L::default(); LANES]; total];
        for split in splits {
            let start = usize::try_from(*columns.get(split.column)?).ok()?;
            for code in split.first..=split.last {
                let strip = code.checked_sub(1)?.checked_mul(groups)?;
                let group = start.checked_add(strip)?.checked_add(split.tree / LANES)?;
                *lanes.get_mut(group)?.get_mut(split.tree % LANES)? |= L::bit(split.position)?;
            }
        }
        Some(Self { lanes, columns, groups, trees })
    }

    /// The memory of the strips.
    pub(crate) fn bytes(&self) -> usize {
        size_of_val(self.lanes.as_slice())
    }

    /// Whether the strips of `active` columns cost less than a walk over `splits`.
    ///
    /// Every group of trees reads one strip per active column. Measured on
    /// x86-64, a strip takes as long as about two splits with lanes of one
    /// byte, and as about three with lanes of two.
    pub(crate) const fn pays(&self, active: usize, splits: usize) -> bool {
        let reads = active.saturating_mul(self.groups);
        reads.saturating_mul(1 + size_of::<L>()) <= splits
    }

    /// Call `visit` with the leaf index of each tree, in the order of the trees.
    pub(crate) fn for_each_leaf(
        &self,
        codes: &[u8],
        starts: &mut [u32],
        mut visit: impl FnMut(usize) -> Result<(), FormatError>,
    ) -> Result<(), FormatError> {
        let groups = u32::try_from(self.groups).map_err(|_error| FormatError::LimitExceeded)?;
        let mut active = 0_usize;
        for (code, column) in codes.iter().zip(&self.columns) {
            if let Some(strip) = code.checked_sub(1) {
                let slot = starts.get_mut(active).ok_or(FormatError::TreeShape)?;
                *slot = column + u32::from(strip) * groups;
                active += 1;
            }
        }
        let starts = starts.get(..active).ok_or(FormatError::TreeShape)?;
        let mut left = self.trees;
        for group in 0..self.groups {
            let indexes = self.group(group, starts)?;
            for index in indexes.iter().take(left) {
                visit((*index).into())?;
            }
            left = left.saturating_sub(LANES);
        }
        Ok(())
    }

    /// The leaf indexes of one group of trees.
    #[inline]
    fn group(&self, group: usize, starts: &[u32]) -> Result<[L; LANES], FormatError> {
        let mut indexes = [L::default(); LANES];
        for start in starts {
            let start = usize::try_from(*start).map_err(|_error| FormatError::LimitExceeded)?;
            let strip = self.lanes.get(start + group).ok_or(FormatError::TreeShape)?;
            for (index, lane) in indexes.iter_mut().zip(strip) {
                *index |= *lane;
            }
        }
        Ok(indexes)
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "a panic in a test is a failed test")]

    use super::{LANES, Lane, StripSplit, Strips};

    const COLUMNS: usize = 5;
    const CODES: usize = 7;

    /// A fixed sequence of numbers below `limit`.
    fn sequence(mut state: u64) -> impl FnMut(usize) -> usize {
        move |limit| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from(state >> 40_u32).expect("24 bits fit") % limit
        }
    }

    fn splits(trees: usize, depth: usize) -> Vec<StripSplit> {
        let mut next = sequence(7);
        let mut splits = Vec::new();
        for split in 0..trees * depth {
            let first = 1 + next(CODES);
            let last = if next(3) == 0 { first } else { CODES };
            let (tree, position) = (split / depth, split % depth);
            splits.push(StripSplit { tree, position, column: next(COLUMNS), first, last });
        }
        splits
    }

    fn assert_matches_the_walk<L: Lane>(trees: usize, depth: usize) {
        let splits = splits(trees, depth);
        let strips = Strips::<L>::new(trees, &[CODES; COLUMNS], &splits, usize::MAX)
            .expect("the strips are built");
        let mut next = sequence(11);
        for _row in 0..50_usize {
            let codes: [u8; COLUMNS] =
                std::array::from_fn(|_| u8::try_from(next(CODES + 1)).expect("a code fits"));
            let mut actual = Vec::new();
            strips
                .for_each_leaf(&codes, &mut [0_u32; COLUMNS], |index| {
                    actual.push(index);
                    Ok(())
                })
                .expect("the codes are in range");
            assert_eq!(actual, walk(trees, &splits, &codes), "{trees} trees, codes {codes:?}");
        }
    }

    fn walk(trees: usize, splits: &[StripSplit], codes: &[u8]) -> Vec<usize> {
        let mut indexes = vec![0_usize; trees];
        for split in splits {
            let code = codes.get(split.column).copied().map_or(0, usize::from);
            let holds = (split.first..=split.last).contains(&code);
            *indexes.get_mut(split.tree).expect("a tree") |= usize::from(holds) << split.position;
        }
        indexes
    }

    #[test]
    fn the_strips_give_the_leaf_indexes_of_the_walk() {
        for trees in [1, LANES - 1, LANES, LANES + 1, 3 * LANES + 5] {
            assert_matches_the_walk::<u8>(trees, 8);
            assert_matches_the_walk::<u16>(trees, 12);
        }
    }

    #[test]
    fn the_strips_pay_while_their_reads_are_fewer_than_the_splits() {
        let trees = 2 * LANES;
        let splits = splits(trees, 4);
        let bytes = Strips::<u8>::new(trees, &[CODES; COLUMNS], &splits, usize::MAX)
            .expect("the strips are built");
        let words = Strips::<u16>::new(trees, &[CODES; COLUMNS], &splits, usize::MAX)
            .expect("the strips are built");
        // Two groups: a column costs four splits with byte lanes and six with word lanes.
        assert!(bytes.pays(3, 12) && !bytes.pays(3, 11));
        assert!(words.pays(3, 18) && !words.pays(3, 17));
        assert!(bytes.pays(0, 0), "a row without active columns reads nothing");
        assert!(!bytes.pays(usize::MAX, usize::MAX - 1), "the product does not wrap");
    }

    #[test]
    fn strips_over_the_budget_are_not_built() {
        let splits = splits(LANES, 4);
        let bytes = COLUMNS * CODES * LANES;
        let strips = Strips::<u8>::new(LANES, &[CODES; COLUMNS], &splits, bytes);
        assert_eq!(strips.expect("the strips fit").bytes(), bytes);
        assert!(Strips::<u8>::new(LANES, &[CODES; COLUMNS], &splits, bytes - 1).is_none());
    }

    #[test]
    fn a_split_too_deep_for_its_lane_builds_nothing() {
        assert!(Strips::<u8>::new(1, &[CODES; COLUMNS], &splits(1, 9), usize::MAX).is_none());
    }
}
