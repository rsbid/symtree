//! Leaf indexes of 64 trees at once, one level of their splits at a time.
//!
//! A walk reads a tree's splits one after another. Here the splits that stand
//! at the same position in 64 trees lie together, so the codes they read become
//! one array of bytes, and the compiler compares several of them in one
//! instruction. A split holds for the codes `first..=first + span`, which covers
//! a border and a category alike.
//!
//! The cost of a row does not depend on its values, unlike that of the
//! [`Strips`](crate::strips::Strips): see [`Levels::cost`].

use crate::error::FormatError;
use crate::strips::StripSplit;

/// Trees of one group.
const LANES: usize = 64;

/// Codes read into one word. A loop over single codes is easy to vectorize,
/// and with AVX-512 enabled the compiler reads them with a gather instruction,
/// which takes longer than separate loads.
const WORD: usize = 8;

/// Columns of a row at most: an index below it needs no check.
const COLUMNS: usize = 1024;

/// The work of one level of a group, in splits of a walk.
///
/// Measured on x86-64 with 128-bit and 256-bit registers.
const LEVEL_COST: usize = 24;

/// The time to lay out the codes of a row, in the same units, whatever the
/// number of trees. A model with few trees does not return it.
const SETUP_COST: usize = 96;

/// The splits at one position of 64 trees.
#[derive(Debug, Clone, Copy)]
struct Level {
    columns: [[u16; WORD]; LANES / WORD],
    first: [u8; LANES],
    span: [u8; LANES],
}

impl Level {
    /// A tree without a split at this position has the code 255, which no
    /// column holds, and its bit stays zero.
    const EMPTY: Self =
        Self { columns: [[0; WORD]; LANES / WORD], first: [u8::MAX; LANES], span: [0; LANES] };
}

/// The splits of a model by groups of trees and by levels.
#[derive(Debug, Clone)]
pub(crate) struct Levels {
    /// `depth` levels for each group of trees.
    splits: Vec<Level>,
    depth: usize,
    trees: usize,
}

impl Levels {
    /// Group the splits, or nothing when a code or a column is out of range or
    /// when the levels take more than `budget` bytes.
    pub(crate) fn new(trees: usize, splits: &[StripSplit], budget: usize) -> Option<Self> {
        let depth = splits.iter().map(|split| split.position).max()?.checked_add(1)?;
        let total = trees.div_ceil(LANES).checked_mul(depth)?;
        if depth > 2 * 8 || total.checked_mul(size_of::<Level>())? > budget {
            return None;
        }
        let mut levels = vec![Level::EMPTY; total];
        for split in splits {
            if split.column >= COLUMNS || split.last >= usize::from(u8::MAX) {
                return None;
            }
            let lane = split.tree % LANES;
            let level = levels.get_mut(split.tree / LANES * depth + split.position)?;
            *level.columns.get_mut(lane / WORD)?.get_mut(lane % WORD)? =
                u16::try_from(split.column).ok()?;
            *level.first.get_mut(lane)? = u8::try_from(split.first).ok()?;
            *level.span.get_mut(lane)? = u8::try_from(split.last.checked_sub(split.first)?).ok()?;
        }
        Some(Self { splits: levels, depth, trees })
    }

    /// The memory of the levels.
    pub(crate) fn bytes(&self) -> usize {
        size_of_val(self.splits.as_slice())
    }

    /// The work of one row, in splits of a walk.
    pub(crate) fn cost(&self) -> usize {
        self.splits.len().saturating_mul(LEVEL_COST).saturating_add(SETUP_COST)
    }

    /// Call `visit` with the leaf index of each tree, in the order of the trees.
    #[inline]
    pub(crate) fn for_each_leaf(
        &self,
        codes: &[u8],
        mut visit: impl FnMut(usize) -> Result<(), FormatError>,
    ) -> Result<(), FormatError> {
        let mut padded = [0_u8; COLUMNS];
        padded.get_mut(..codes.len()).ok_or(FormatError::TreeShape)?.copy_from_slice(codes);
        let mut left = self.trees;
        for group in self.splits.chunks_exact(self.depth) {
            let [low_bytes, high_bytes] = leaf_indexes(group, &padded);
            for (low, high) in low_bytes.iter().zip(&high_bytes).take(left) {
                visit(usize::from(*low) | usize::from(*high) << 8_u32)?;
            }
            left = left.saturating_sub(LANES);
        }
        Ok(())
    }
}

/// The low and the high bytes of the leaf indexes of one group.
#[inline(never)]
fn leaf_indexes(group: &[Level], codes: &[u8; COLUMNS]) -> [[u8; LANES]; 2] {
    let mut indexes = [[0_u8; LANES]; 2];
    for (bytes, levels) in indexes.iter_mut().zip(group.chunks(8)) {
        for (position, level) in levels.iter().enumerate() {
            add_level(level, codes, 1_u8 << position, bytes);
        }
    }
    indexes
}

/// Set `bit` in the byte of every tree whose split holds.
#[inline]
fn add_level(level: &Level, codes: &[u8; COLUMNS], bit: u8, bytes: &mut [u8; LANES]) {
    let mut read = [[0_u8; WORD]; LANES / WORD];
    for (word, columns) in read.iter_mut().zip(&level.columns) {
        *word = read_word(*columns, codes);
    }
    let ranges = level.first.iter().zip(&level.span);
    for ((byte, code), (first, span)) in bytes.iter_mut().zip(read.as_flattened()).zip(ranges) {
        *byte |= u8::from(code.wrapping_sub(*first) <= *span) * bit;
    }
}

/// The codes of eight trees. With AVX-512 the compiler would take the bytes of
/// the word apart into vectors, which is slower than eight plain reads; a call
/// keeps it from that.
#[cfg_attr(target_feature = "avx512f", inline(never))]
#[cfg_attr(not(target_feature = "avx512f"), inline)]
fn read_word(columns: [u16; WORD], codes: &[u8; COLUMNS]) -> [u8; WORD] {
    let mut word = 0_u64;
    for (place, column) in columns.into_iter().enumerate() {
        // The columns were checked when the levels were built.
        let code = codes.get(usize::from(column) % COLUMNS).copied().unwrap_or_default();
        word |= u64::from(code) << (8 * place);
    }
    word.to_le_bytes()
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "a panic in a test is a failed test")]

    use super::{COLUMNS, LANES, Level, Levels};
    use crate::strips::StripSplit;

    const USED: usize = 700;
    const CODES: usize = 254;

    /// A fixed sequence of numbers below `limit`.
    fn sequence(mut state: u64) -> impl FnMut(usize) -> usize {
        move |limit| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from(state >> 40_u32).expect("24 bits fit") % limit
        }
    }

    /// Trees of every depth up to `depth`, with borders and categories.
    fn splits(trees: usize, depth: usize) -> Vec<StripSplit> {
        let mut next = sequence(7);
        let mut splits = Vec::new();
        let places = (0..trees)
            .flat_map(|tree| (0..depth - tree % depth).map(move |position| (tree, position)));
        for (tree, position) in places {
            let first = 1 + next(CODES);
            let last = if next(3) == 0 { first } else { CODES };
            splits.push(StripSplit { tree, position, column: next(USED), first, last });
        }
        splits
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
    fn the_levels_give_the_leaf_indexes_of_the_walk() {
        for trees in [1, LANES - 1, LANES, LANES + 1, 3 * LANES + 5] {
            for depth in [1, 6, 8, 9, 16] {
                assert_matches_the_walk(trees, depth);
            }
        }
    }

    fn assert_matches_the_walk(trees: usize, depth: usize) {
        let splits = splits(trees, depth);
        let levels = Levels::new(trees, &splits, usize::MAX).expect("the splits fit");
        let mut next = sequence(11);
        for _row in 0..20_usize {
            let codes: Vec<u8> =
                (0..USED).map(|_| u8::try_from(next(CODES + 1)).expect("a code fits")).collect();
            let mut actual = Vec::new();
            let visited = levels.for_each_leaf(&codes, |index| {
                actual.push(index);
                Ok(())
            });
            visited.expect("the codes are in range");
            assert_eq!(actual, walk(trees, &splits, &codes), "{trees} trees of {depth}");
        }
    }

    #[test]
    fn splits_out_of_range_build_nothing() {
        let split =
            StripSplit { tree: 0, position: 15, column: COLUMNS - 1, first: 254, last: 254 };
        let bytes = 16 * size_of::<Level>();
        let levels = Levels::new(1, &[split], bytes).expect("the largest split fits");
        assert_eq!(levels.bytes(), bytes);
        assert!(Levels::new(1, &[split], bytes - 1).is_none(), "over the budget");
        let column = StripSplit { column: COLUMNS, ..split };
        let code = StripSplit { last: 255, ..split };
        let position = StripSplit { position: 16, ..split };
        for refused in [column, code, position] {
            assert!(Levels::new(1, &[refused], usize::MAX).is_none(), "{refused:?}");
        }
        assert!(Levels::new(1, &[], usize::MAX).is_none(), "no split, no level");
    }

    #[test]
    fn more_codes_than_columns_are_an_error() {
        let levels = Levels::new(1, &splits(1, 1), usize::MAX).expect("the splits fit");
        assert!(levels.for_each_leaf(&vec![0; COLUMNS + 1], |_index| Ok(())).is_err());
    }
}
