//! Text-feature runtime: tokenizer, dictionary and the text calcers.
//!
//! CatBoost turns a text feature into estimated float features before the
//! trees are applied. The model stores a `text_process_v2` part with the
//! tokenizer options, a hash-based dictionary and the calcer parameters; this
//! module reproduces the inference path from raw text to those estimated
//! values.
//!
//! The dictionary stores only `MurmurHash2` buckets, never the token strings.
//! Tokenization and hashing are therefore part of the parity contract: a
//! different delimiter or seed silently drops tokens as unknown and changes
//! the prediction.

use std::borrow::Cow;

use crate::error::{Error, FormatError, UnsupportedError};
use crate::limits::{LoadOptions, MAX_TOKEN_COUNT};
use crate::row::Row;
use crate::types::{FeatureIndex, narrow_to_f32};

/// The largest word n-gram order CatBoost can serialize.
///
/// `TMMapDictionary::Load` handles a `Word` dictionary with gram order 1 to 5
/// and rejects anything above; `Letter` dictionaries have no such cap.
pub(crate) const MAX_WORD_GRAM_ORDER: usize = 5;

/// One CatBoost GUID: four little-endian words stored inline in `FlatBuffers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Guid([u32; 4]);

impl Guid {
    /// Build a GUID from its four words.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn new(words: [u32; 4]) -> Self {
        Self(words)
    }

    /// The four words, in the order they are serialized.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn words(self) -> [u32; 4] {
        self.0
    }

    /// Read the 16-byte inline struct.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        if bytes.len() != 16 {
            return Err(FormatError::Truncated);
        }
        let mut words = [0_u32; 4];
        for (slot, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
            let array: Result<[u8; 4], _> = chunk.try_into();
            *slot = u32::from_le_bytes(array.map_err(|_error| FormatError::Truncated)?);
        }
        Ok(Self(words))
    }
}

/// How a tokenizer treats tokens that look like numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumberPolicy {
    /// Drop numeric tokens.
    Skip,
    /// Keep numeric tokens as they are.
    Leave,
    /// Replace every numeric token with one fixed token.
    Replace,
}

/// Whether tokens are lowercased before the dictionary lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lowercasing {
    /// Keep the original case.
    Off,
    /// Lowercase every token.
    On,
}

/// How the delimiter string is interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DelimiterMode {
    /// Split on the whole delimiter string.
    Single,
    /// Split on every character in the delimiter set.
    Set,
}

/// What to do with empty tokens produced by the split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmptyTokens {
    /// Keep empty tokens.
    Keep,
    /// Drop empty tokens.
    Skip,
}

/// The subset of CatBoost tokenizer options used by `ByDelimiter`.
#[derive(Debug, Clone)]
pub(crate) struct TokenizerOptions {
    pub(crate) lowercasing: Lowercasing,
    pub(crate) number_policy: NumberPolicy,
    pub(crate) number_token: String,
    pub(crate) delimiter: String,
    pub(crate) delimiter_mode: DelimiterMode,
    pub(crate) empty_tokens: EmptyTokens,
}

/// A validated tokenizer.
#[derive(Debug, Clone)]
pub(crate) struct Tokenizer {
    lowercasing: Lowercasing,
    number_policy: NumberPolicy,
    number_token: String,
    delimiter: String,
    delimiter_mode: DelimiterMode,
    empty_tokens: EmptyTokens,
}

impl Tokenizer {
    pub(crate) fn new(options: TokenizerOptions) -> Result<Self, Error> {
        if options.delimiter.is_empty() {
            return Err(UnsupportedError::TextProcessing.into());
        }
        Ok(Self {
            lowercasing: options.lowercasing,
            number_policy: options.number_policy,
            number_token: options.number_token,
            delimiter: options.delimiter,
            delimiter_mode: options.delimiter_mode,
            empty_tokens: options.empty_tokens,
        })
    }

    /// Tokenize one text value. The delimiter path borrows slices from `text`
    /// and only allocates when lowercasing or number replacement rewrites a
    /// token.
    pub(crate) fn tokenize<'text>(
        &'text self,
        text: &'text str,
        tokens: &mut Vec<Cow<'text, str>>,
    ) {
        tokens.clear();
        match self.delimiter_mode {
            DelimiterMode::Set => {
                for token in text.split(|character| self.delimiter.contains(character)) {
                    self.push(token, tokens);
                }
            }
            DelimiterMode::Single => self.tokenize_single(text, tokens),
        }
    }

    fn tokenize_single<'text>(&'text self, text: &'text str, tokens: &mut Vec<Cow<'text, str>>) {
        let delimiter = self.delimiter.as_str();
        if let Some(character) = single_character(delimiter) {
            for token in text.split(character) {
                self.push(token, tokens);
            }
            return;
        }
        for token in text.split(delimiter) {
            self.push(token, tokens);
        }
    }

    fn push<'text>(&'text self, token: &'text str, tokens: &mut Vec<Cow<'text, str>>) {
        if self.empty_tokens == EmptyTokens::Skip && token.is_empty() {
            return;
        }
        let mut token = Cow::Borrowed(token);
        if self.lowercasing == Lowercasing::On {
            token = Cow::Owned(simple_lowercase(token.as_ref()));
        }
        match self.number_policy {
            NumberPolicy::Leave => {}
            NumberPolicy::Skip => {
                if is_number(&token) {
                    return;
                }
            }
            NumberPolicy::Replace => {
                if is_number(&token) {
                    token = Cow::Borrowed(self.number_token.as_str());
                }
            }
        }
        tokens.push(token);
    }
}

fn single_character(delimiter: &str) -> Option<char> {
    if delimiter.len() == 1_usize { delimiter.chars().next() } else { None }
}

/// CatBoost's `IsNumber`: a non-empty string of ASCII digits.
fn is_number(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|byte| byte.is_ascii_digit())
}

/// Lowercase one token the way CatBoost does: map every character to the first
/// character of its Unicode lowercase mapping.
///
/// `str::to_lowercase` applies the full mapping, so it expands `İ` into two
/// characters and picks the final sigma `ς` for a word-final `Σ`. CatBoost
/// lowercases one `wchar16` at a time, which yields `i` and `σ`; matching it is
/// part of the dictionary parity contract.
fn simple_lowercase(token: &str) -> String {
    let mut lowered = String::with_capacity(token.len());
    for character in token.chars() {
        if let Some(lowered_character) = character.to_lowercase().next() {
            lowered.push(lowered_character);
        }
    }
    lowered
}

/// One bucket of the CatBoost mmap dictionary.
#[derive(Debug, Clone, Copy)]
struct Bucket {
    hash: u64,
    token_id: u32,
}

/// The immutable hash table of one CatBoost mmap dictionary.
#[derive(Debug, Clone)]
struct BucketTable {
    buckets: Vec<Bucket>,
    seed: u64,
}

impl BucketTable {
    fn new(buckets: Vec<(u64, u32)>, seed: u64, max_buckets: usize) -> Result<Self, Error> {
        if buckets.is_empty() || !buckets.len().is_power_of_two() {
            return Err(FormatError::UnexpectedType.into());
        }
        if buckets.len() > max_buckets {
            return Err(FormatError::LimitExceeded.into());
        }
        let buckets =
            buckets.into_iter().map(|(hash, token_id)| Bucket { hash, token_id }).collect();
        Ok(Self { buckets, seed })
    }

    fn lookup(&self, token: &str) -> Option<u32> {
        self.probe(murmur_hash64(token.as_bytes(), self.seed))
    }

    fn probe(&self, hash: u64) -> Option<u32> {
        let mask = self.buckets.len().wrapping_sub(1);
        let mut index = usize::try_from(hash & u64::try_from(mask).ok()?).ok()?;
        for _step in 0..self.buckets.len() {
            let bucket = self.buckets.get(index)?;
            if bucket.hash == u64::MAX {
                return None;
            }
            if bucket.hash == hash {
                return Some(bucket.token_id);
            }
            index = (index + 1) & mask;
        }
        None
    }
}

/// The end-of-sentence policy of a `Word` dictionary.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DictionaryPolicies {
    pub(crate) end_of_sentence: u32,
    pub(crate) insert_end_of_sentence: bool,
    pub(crate) max_buckets: usize,
}

/// The options of one `Letter` dictionary.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LetterPolicy {
    pub(crate) insert_end_of_word: bool,
    pub(crate) max_buckets: usize,
}

/// The two hash tables of a `Word` dictionary with gram order `N >= 2`.
#[derive(Debug, Clone)]
pub(crate) struct MultigramTables {
    pub(crate) tokens: Vec<(u64, u32)>,
    pub(crate) token_seed: u64,
    pub(crate) grams: Vec<(u64, u32)>,
    pub(crate) gram_seed: u64,
}

/// Buffers reused across the dictionary applications of one row.
#[derive(Debug, Default)]
pub(crate) struct DictionaryScratch {
    internal: Vec<u32>,
    starts: Vec<usize>,
    suffix: String,
}

/// Buffers reused across the digitizers of one row.
#[derive(Debug, Default)]
struct RowBuffers<'text> {
    text: &'text str,
    tokens: Vec<Cow<'text, str>>,
    ids: Vec<u32>,
    scratch: DictionaryScratch,
}

/// A unigram `Word` dictionary: one table from token to token id.
#[derive(Debug, Clone)]
struct Unigram {
    table: BucketTable,
    end_of_sentence: u32,
    insert_end_of_sentence: bool,
}

impl Unigram {
    fn apply(&self, tokens: &[Cow<'_, str>], ids: &mut Vec<u32>) {
        ids.extend(tokens.iter().filter_map(|token| self.table.lookup(token)));
        if self.insert_end_of_sentence {
            ids.push(self.end_of_sentence);
        }
    }
}

/// A `Word` dictionary with gram order `N >= 2`: a token table and a gram table.
#[derive(Debug, Clone)]
struct Multigram {
    tokens: BucketTable,
    grams: BucketTable,
    gram_order: usize,
    skip_step: usize,
    insert_end_of_sentence: bool,
}

impl Multigram {
    fn apply(&self, tokens: &[Cow<'_, str>], ids: &mut Vec<u32>, scratch: &mut DictionaryScratch) {
        scratch.internal.clear();
        scratch
            .internal
            .extend(tokens.iter().map(|token| self.tokens.lookup(token).unwrap_or(u32::MAX)));
        if self.insert_end_of_sentence {
            scratch.internal.push(self.tokens.lookup("").unwrap_or(u32::MAX));
        }
        let step = self.skip_step.saturating_add(1);
        let window = GramWindow { step, order: self.gram_order };
        let span = self.gram_order.saturating_sub(1).saturating_mul(step);
        let end = scratch.internal.len().saturating_sub(span);
        let mut key_buffer = [0_u32; MAX_WORD_GRAM_ORDER];
        for index in 0..end {
            let Some(key) = gram_key(&scratch.internal, index, window, &mut key_buffer) else {
                continue;
            };
            if let Some(token_id) = self.grams.probe(gram_hash(key, self.grams.seed)) {
                ids.push(token_id);
            }
        }
    }
}

/// The stride and length of one word n-gram.
#[derive(Debug, Clone, Copy)]
struct GramWindow {
    step: usize,
    order: usize,
}

/// Fill `key` with the `order` internal ids of the gram that starts at
/// `index`, or return `None` when the gram runs past the tokens or contains an
/// unknown id.
fn gram_key<'key>(
    internal: &[u32],
    index: usize,
    window: GramWindow,
    key: &'key mut [u32; MAX_WORD_GRAM_ORDER],
) -> Option<&'key [u32]> {
    for (gram_index, slot) in key.iter_mut().take(window.order).enumerate() {
        let position = index.checked_add(gram_index.checked_mul(window.step)?)?;
        let internal = internal.get(position).copied()?;
        if internal == u32::MAX {
            return None;
        }
        *slot = internal;
    }
    key.get(..window.order)
}

/// A `Letter` dictionary: one table, keyed by letter n-grams.
#[derive(Debug, Clone)]
struct Letter {
    table: BucketTable,
    gram_order: usize,
    insert_end_of_word: bool,
}

impl Letter {
    fn apply(&self, tokens: &[Cow<'_, str>], ids: &mut Vec<u32>, scratch: &mut DictionaryScratch) {
        for token in tokens {
            self.apply_token(token.as_ref(), ids, scratch);
        }
    }

    fn apply_token(&self, token: &str, ids: &mut Vec<u32>, scratch: &mut DictionaryScratch) {
        fill_starts(token, &mut scratch.starts);
        let letters = scratch.starts.len().saturating_sub(1);
        if let Some(prefix) = letter_prefix(self.gram_order, token, &scratch.starts) {
            self.push_lookup(prefix, ids);
        }
        let count = letters.saturating_add(1).saturating_sub(self.gram_order);
        for start_index in 0..count {
            if let Some(gram) = letter_gram(self.gram_order, start_index, token, &scratch.starts) {
                self.push_lookup(gram, ids);
            }
        }
        if self.insert_end_of_word {
            if let Some(suffix) = letter_end_of_word(self.gram_order, token, &scratch.starts) {
                scratch.suffix.clear();
                scratch.suffix.push_str(suffix);
                scratch.suffix.push(' ');
                self.push_lookup(&scratch.suffix, ids);
            }
        }
    }

    fn push_lookup(&self, gram: &str, ids: &mut Vec<u32>) {
        if let Some(token_id) = self.table.lookup(gram) {
            ids.push(token_id);
        }
    }
}

/// Fill `starts` with the byte offset of every character boundary, plus the
/// token length, matching CatBoost's `GetLetterIndices`.
fn fill_starts(token: &str, starts: &mut Vec<usize>) {
    starts.clear();
    starts.extend(token.char_indices().map(|(index, _character)| index));
    starts.push(token.len());
}

/// The start-of-word gram: the first `order - 1` characters.
fn letter_prefix<'token>(
    order: usize,
    token: &'token str,
    starts: &[usize],
) -> Option<&'token str> {
    let letters = starts.len().checked_sub(1)?;
    if order > letters.saturating_add(1) {
        return None;
    }
    let end = starts.get(order.checked_sub(1)?).copied()?;
    token.get(..end)
}

/// The `order`-character gram that begins at `start_index`.
fn letter_gram<'token>(
    order: usize,
    start_index: usize,
    token: &'token str,
    starts: &[usize],
) -> Option<&'token str> {
    let begin = starts.get(start_index).copied()?;
    let end = starts.get(start_index.checked_add(order)?).copied()?;
    token.get(begin..end)
}

/// The end-of-word gram: the last `order - 1` characters; the caller appends a
/// space to the returned suffix.
fn letter_end_of_word<'token>(
    order: usize,
    token: &'token str,
    starts: &[usize],
) -> Option<&'token str> {
    let letters = starts.len().checked_sub(1)?;
    if order > letters.saturating_add(2) {
        return None;
    }
    let last = letters.saturating_add(1).saturating_sub(order);
    let begin = starts.get(last).copied()?;
    token.get(begin..)
}

/// A dictionary serialized as one or more open-addressing hash tables.
#[derive(Debug, Clone)]
pub(crate) struct Dictionary {
    kind: DictionaryKind,
}

/// The three serialized dictionary layouts this reader understands.
#[derive(Debug, Clone)]
enum DictionaryKind {
    Unigram(Unigram),
    Multigram(Multigram),
    Letter(Letter),
}

impl Dictionary {
    pub(crate) fn new_unigram(
        buckets: Vec<(u64, u32)>,
        seed: u64,
        policies: DictionaryPolicies,
    ) -> Result<Self, Error> {
        Ok(Self {
            kind: DictionaryKind::Unigram(Unigram {
                table: BucketTable::new(buckets, seed, policies.max_buckets)?,
                end_of_sentence: policies.end_of_sentence,
                insert_end_of_sentence: policies.insert_end_of_sentence,
            }),
        })
    }

    pub(crate) fn new_multigram(
        tables: MultigramTables,
        gram_order: usize,
        skip_step: usize,
        policies: DictionaryPolicies,
    ) -> Result<Self, Error> {
        if !(2..=MAX_WORD_GRAM_ORDER).contains(&gram_order) {
            return Err(FormatError::UnexpectedType.into());
        }
        Ok(Self {
            kind: DictionaryKind::Multigram(Multigram {
                tokens: BucketTable::new(tables.tokens, tables.token_seed, policies.max_buckets)?,
                grams: BucketTable::new(tables.grams, tables.gram_seed, policies.max_buckets)?,
                gram_order,
                skip_step,
                insert_end_of_sentence: policies.insert_end_of_sentence,
            }),
        })
    }

    pub(crate) fn new_letter(
        buckets: Vec<(u64, u32)>,
        seed: u64,
        gram_order: usize,
        policy: LetterPolicy,
    ) -> Result<Self, Error> {
        if gram_order == 0 {
            return Err(FormatError::UnexpectedType.into());
        }
        Ok(Self {
            kind: DictionaryKind::Letter(Letter {
                table: BucketTable::new(buckets, seed, policy.max_buckets)?,
                gram_order,
                insert_end_of_word: policy.insert_end_of_word,
            }),
        })
    }

    /// Map tokens to token ids. Unknown tokens are skipped, matching
    /// `TDictionaryProxy::Apply`'s default policy.
    pub(crate) fn apply(
        &self,
        tokens: &[Cow<'_, str>],
        ids: &mut Vec<u32>,
        scratch: &mut DictionaryScratch,
    ) {
        ids.clear();
        match &self.kind {
            DictionaryKind::Unigram(dictionary) => dictionary.apply(tokens, ids),
            DictionaryKind::Multigram(dictionary) => dictionary.apply(tokens, ids, scratch),
            DictionaryKind::Letter(dictionary) => dictionary.apply(tokens, ids, scratch),
        }
    }
}

/// Hash a gram key of little-endian `u32` internal ids.
fn gram_hash(ids: &[u32], seed: u64) -> u64 {
    let mut bytes = [0_u8; MAX_WORD_GRAM_ORDER * 4];
    for (chunk, id) in bytes.chunks_exact_mut(4).zip(ids.iter()) {
        chunk.copy_from_slice(&id.to_le_bytes());
    }
    let length = ids.len().min(MAX_WORD_GRAM_ORDER).saturating_mul(4);
    murmur_hash64(bytes.get(..length).unwrap_or(&[]), seed)
}

/// The dictionary output for one text value: sorted token ids, possibly
/// repeated, borrowed from the row buffers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextBag<'ids> {
    ids: &'ids [u32],
}

impl<'ids> TextBag<'ids> {
    /// Sort the dictionary ids in place and borrow them as one bag.
    fn new(ids: &'ids mut [u32]) -> Self {
        ids.sort_unstable();
        Self { ids }
    }

    fn contains(self, token_id: u32) -> bool {
        self.ids.binary_search(&token_id).is_ok()
    }

    const fn iter(self) -> BagRuns<'ids> {
        BagRuns { ids: self.ids, index: 0 }
    }
}

/// Iterates the distinct token ids and their multiplicities of a sorted bag.
struct BagRuns<'ids> {
    ids: &'ids [u32],
    index: usize,
}

impl Iterator for BagRuns<'_> {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<Self::Item> {
        let first = *self.ids.get(self.index)?;
        let mut end = self.index.saturating_add(1);
        while self.ids.get(end).copied() == Some(first) {
            end = end.saturating_add(1);
        }
        let count = end.saturating_sub(self.index);
        self.index = end;
        Some((first, u32::try_from(count).unwrap_or(u32::MAX)))
    }
}

/// One text feature estimator.
#[derive(Debug, Clone)]
pub(crate) enum Calcer {
    /// Bag of words: one binary output per active token id.
    BagOfWords {
        /// Token ids whose presence is emitted.
        active: Vec<u32>,
    },
    /// Multinomial Naive Bayes: one probability per active class.
    NaiveBayes(NaiveBayes),
    /// BM25: one score per active class.
    Bm25(Bm25),
}

/// The parameters and per-class frequency tables of a Naive Bayes calcer.
#[derive(Debug, Clone)]
pub(crate) struct NaiveBayes {
    active: Vec<u32>,
    token_prior: f64,
    token_log_prior: f64,
    class_log_prior: Vec<f64>,
    class_tokens: Vec<f64>,
    log_frequencies: Vec<Vec<(u32, f64)>>,
}

/// The parameters and per-class frequency tables of a BM25 calcer.
#[derive(Debug, Clone)]
pub(crate) struct Bm25 {
    active: Vec<u32>,
    k: f64,
    class_bases: Vec<f64>,
    frequencies: Vec<Vec<(u32, u32)>>,
    truncated_inverse_class_frequency: Vec<f64>,
}

/// Per-class accumulators a text calcer keeps on the stack for common models.
const STACK_TEXT_CLASSES: usize = 64;

const fn bow_bit(present: bool) -> f32 {
    if present { 1.0 } else { 0.0 }
}

impl Calcer {
    #[must_use]
    pub(crate) fn feature_count(&self) -> usize {
        match self {
            Self::BagOfWords { active } => active.len(),
            Self::NaiveBayes(calcer) => calcer.active.len(),
            Self::Bm25(calcer) => calcer.active.len(),
        }
    }

    pub(crate) fn compute(&self, text: TextBag<'_>, output: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::BagOfWords { active } => compute_bow(active, text, output),
            Self::NaiveBayes(calcer) => calcer.compute(text, output),
            Self::Bm25(calcer) => calcer.compute(text, output),
        }
    }
}

fn compute_bow(active: &[u32], text: TextBag<'_>, output: &mut [f32]) -> Result<(), Error> {
    if output.len() != active.len() {
        return Err(FormatError::TreeShape.into());
    }
    for (slot, token_id) in output.iter_mut().zip(active) {
        *slot = bow_bit(text.contains(*token_id));
    }
    Ok(())
}

impl NaiveBayes {
    #[expect(
        clippy::too_many_arguments,
        reason = "the calcer parameters and tables are all required"
    )]
    #[expect(
        clippy::suboptimal_flops,
        reason = "FMA changes the last bits; CatBoost uses separate multiplications and additions"
    )]
    pub(crate) fn new(
        active: Vec<u32>,
        num_classes: u32,
        class_prior: f64,
        token_prior: f64,
        num_seen_tokens: u64,
        class_docs: Vec<u32>,
        class_total_tokens: Vec<u64>,
        frequencies: Vec<Vec<(u32, u32)>>,
    ) -> Result<Self, Error> {
        if frequencies.len() != usize::try_from(num_classes).unwrap_or(0)
            || class_docs.len() != frequencies.len()
            || class_total_tokens.len() != frequencies.len()
            || frequencies.is_empty()
        {
            return Err(FormatError::UnexpectedType.into());
        }
        if !class_prior.is_finite() || !token_prior.is_finite() {
            return Err(FormatError::NonFiniteValue.into());
        }
        if active.iter().any(|class| *class >= num_classes) {
            return Err(FormatError::TreeShape.into());
        }
        if num_seen_tokens > MAX_TOKEN_COUNT
            || class_total_tokens.iter().any(|count| *count > MAX_TOKEN_COUNT)
        {
            return Err(FormatError::LimitExceeded.into());
        }
        let class_log_prior =
            class_docs.into_iter().map(|docs| (f64::from(docs) + class_prior).ln()).collect();
        let class_tokens = class_total_tokens
            .into_iter()
            .map(|total| {
                let mut tokens = u64_to_f64(total);
                tokens += token_prior * (u64_to_f64(num_seen_tokens) + 1.0_f64);
                tokens
            })
            .collect();
        let token_log_prior = token_prior.ln();
        let log_frequencies = frequencies
            .into_iter()
            .map(|table| {
                table
                    .into_iter()
                    .map(|(token_id, count)| (token_id, (token_prior + f64::from(count)).ln()))
                    .collect()
            })
            .collect();
        Ok(Self {
            active,
            token_prior,
            token_log_prior,
            class_log_prior,
            class_tokens,
            log_frequencies,
        })
    }

    fn compute(&self, text: TextBag<'_>, output: &mut [f32]) -> Result<(), Error> {
        if output.len() != self.active.len() {
            return Err(FormatError::TreeShape.into());
        }
        let classes = self.log_frequencies.len();
        if classes <= STACK_TEXT_CLASSES {
            let mut stack = [0.0_f64; STACK_TEXT_CLASSES];
            let Some(scores) = stack.get_mut(..classes) else {
                return Err(FormatError::TreeShape.into());
            };
            self.compute_scores(text, scores)?;
            softmax(scores);
            return self.write_output(scores, output);
        }
        let mut scores = vec![0.0_f64; classes];
        self.compute_scores(text, &mut scores)?;
        softmax(&mut scores);
        self.write_output(&scores, output)
    }

    fn compute_scores(&self, text: TextBag<'_>, scores: &mut [f64]) -> Result<(), Error> {
        let mut text_length = 0.0_f64;
        for (_token_id, count) in text.iter() {
            text_length += f64::from(count);
        }
        for (class, score) in scores.iter_mut().enumerate() {
            *score = self.log_prob(class, text, text_length)?;
        }
        Ok(())
    }

    #[expect(
        clippy::suboptimal_flops,
        reason = "FMA changes the last bits; CatBoost uses separate multiplications and additions"
    )]
    fn log_prob(&self, class: usize, text: TextBag<'_>, text_length: f64) -> Result<f64, Error> {
        let mut value = *self.class_log_prior.get(class).ok_or(FormatError::TreeShape)?;
        let mut class_tokens = *self.class_tokens.get(class).ok_or(FormatError::TreeShape)?;
        let table = self.log_frequencies.get(class).ok_or(FormatError::TreeShape)?;
        for (token_id, count) in text.iter() {
            let count = f64::from(count);
            if let Some(log) = log_frequency(table, token_id) {
                value += count * log;
            } else {
                class_tokens += self.token_prior;
                value += count * self.token_log_prior;
            }
        }
        Ok(value - text_length * class_tokens.ln())
    }

    fn write_output(&self, scores: &[f64], output: &mut [f32]) -> Result<(), Error> {
        for (slot, class) in output.iter_mut().zip(&self.active) {
            let value = scores
                .get(usize::try_from(*class).map_err(|_error| FormatError::TreeShape)?)
                .ok_or(FormatError::TreeShape)?;
            *slot = narrow_to_f32(*value);
        }
        Ok(())
    }
}

impl Bm25 {
    #[expect(
        clippy::too_many_arguments,
        reason = "the calcer parameters and tables are all required"
    )]
    pub(crate) fn new(
        active: Vec<u32>,
        num_classes: u32,
        k: f64,
        b: f64,
        truncate_border: f64,
        total_tokens: u64,
        class_total_tokens: Vec<u64>,
        frequencies: Vec<Vec<(u32, u32)>>,
    ) -> Result<Self, Error> {
        let class_count = usize::try_from(num_classes).unwrap_or(0);
        if frequencies.len() != class_count
            || class_total_tokens.len() != class_count
            || class_count == 0
        {
            return Err(FormatError::UnexpectedType.into());
        }
        if !k.is_finite() || !b.is_finite() || !truncate_border.is_finite() {
            return Err(FormatError::NonFiniteValue.into());
        }
        if active.iter().any(|class| *class >= num_classes) {
            return Err(FormatError::TreeShape.into());
        }
        if total_tokens > MAX_TOKEN_COUNT
            || class_total_tokens.iter().any(|count| *count > MAX_TOKEN_COUNT)
        {
            return Err(FormatError::LimitExceeded.into());
        }
        let classes = u32::try_from(class_count).map_err(|_error| FormatError::LimitExceeded)?;
        let mut truncated_inverse_class_frequency = Vec::with_capacity(class_count + 1);
        for classes_with_term in 0..=classes {
            let numerator = f64::from(classes.saturating_sub(classes_with_term)) + 0.5_f64;
            let denominator = f64::from(classes_with_term) + 0.5_f64;
            truncated_inverse_class_frequency
                .push((numerator / denominator).ln().max(truncate_border));
        }
        let mean_length = u64_to_f64(total_tokens) / f64::from(num_classes);
        let class_bases = class_total_tokens
            .into_iter()
            .map(|total| bm25_base(k, b, mean_length, u64_to_f64(total)))
            .collect();
        Ok(Self { active, k, class_bases, frequencies, truncated_inverse_class_frequency })
    }

    fn compute(&self, text: TextBag<'_>, output: &mut [f32]) -> Result<(), Error> {
        if output.len() != self.active.len() {
            return Err(FormatError::TreeShape.into());
        }
        let classes = self.frequencies.len();
        if classes <= STACK_TEXT_CLASSES {
            let mut stack_scores = [0.0_f64; STACK_TEXT_CLASSES];
            let mut stack_terms = [0_u32; STACK_TEXT_CLASSES];
            let Some(scores) = stack_scores.get_mut(..classes) else {
                return Err(FormatError::TreeShape.into());
            };
            let Some(terms) = stack_terms.get_mut(..classes) else {
                return Err(FormatError::TreeShape.into());
            };
            self.compute_scores(text, scores, terms)?;
            return self.write_output(scores, output);
        }
        let mut scores = vec![0.0_f64; classes];
        let mut terms = vec![0_u32; classes];
        self.compute_scores(text, &mut scores, &mut terms)?;
        self.write_output(&scores, output)
    }

    #[expect(
        clippy::suboptimal_flops,
        reason = "FMA changes the last bits; CatBoost uses separate multiplications and additions"
    )]
    fn compute_scores(
        &self,
        text: TextBag<'_>,
        scores: &mut [f64],
        terms: &mut [u32],
    ) -> Result<(), Error> {
        for (token_id, count) in text.iter() {
            let nonzero = self.fill_terms(token_id, terms);
            let inverse = *self
                .truncated_inverse_class_frequency
                .get(nonzero)
                .ok_or(FormatError::TreeShape)?;
            let count = f64::from(count);
            for ((score, term_frequency), base) in
                scores.iter_mut().zip(terms.iter()).zip(&self.class_bases)
            {
                let term = score_term(f64::from(*term_frequency), self.k, *base);
                *score += inverse * term * count;
            }
        }
        Ok(())
    }

    fn fill_terms(&self, token_id: u32, terms: &mut [u32]) -> usize {
        terms.fill(0);
        let mut nonzero = 0_usize;
        for (class, term_frequency) in terms.iter_mut().enumerate() {
            let Some(frequency) = frequency(&self.frequencies, class, token_id) else {
                continue;
            };
            *term_frequency = frequency;
            nonzero = nonzero.saturating_add(1);
        }
        nonzero
    }

    fn write_output(&self, scores: &[f64], output: &mut [f32]) -> Result<(), Error> {
        for (slot, class) in output.iter_mut().zip(&self.active) {
            let value = scores
                .get(usize::try_from(*class).map_err(|_error| FormatError::TreeShape)?)
                .ok_or(FormatError::TreeShape)?;
            *slot = narrow_to_f32(*value);
        }
        Ok(())
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "token counts are far below the 2^53 integers f64 represents exactly"
)]
const fn u64_to_f64(value: u64) -> f64 {
    value as f64
}

fn bm25_base(k: f64, b: f64, mean_length: f64, class_length: f64) -> f64 {
    k * (1.0 - b + b * mean_length / class_length)
}

fn score_term(term_frequency: f64, k: f64, base: f64) -> f64 {
    if term_frequency == 0.0_f64 {
        return 0.0;
    }
    term_frequency * (k + 1.0) / (term_frequency + base)
}

fn frequency(frequencies: &[Vec<(u32, u32)>], class: usize, token_id: u32) -> Option<u32> {
    let table = frequencies.get(class)?;
    let index = table.binary_search_by_key(&token_id, |(stored, _count)| *stored).ok()?;
    table.get(index).map(|(_id, count)| *count)
}

fn log_frequency(table: &[(u32, f64)], token_id: u32) -> Option<f64> {
    let index = table.binary_search_by_key(&token_id, |(stored, _log)| *stored).ok()?;
    table.get(index).map(|(_id, log)| *log)
}

fn softmax(values: &mut [f64]) {
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0_f64;
    for value in values.iter_mut() {
        *value = (*value - maximum).exp();
        total += *value;
    }
    if total > 0.0_f64 {
        for value in values.iter_mut() {
            *value /= total;
        }
    }
}

/// One digitizer: a tokenizer and the calcers that consume its dictionary.
#[derive(Debug, Clone)]
pub(crate) struct Digitizer {
    tokenizer: usize,
    dictionary: usize,
    calcers: Vec<CalcerSlot>,
}

/// A calcer and its absolute offset in the collection output buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CalcerSlot {
    calcer: usize,
    offset: usize,
}

/// Estimated outputs a single-row call writes to the stack without allocating.
pub(crate) const STACK_TEXT_OUTPUTS: usize = 64;

/// The output buffer of one single-row text computation.
#[derive(Debug)]
pub(crate) struct TextOutputs {
    stack: [f32; STACK_TEXT_OUTPUTS],
    heap: Vec<f32>,
}

impl TextOutputs {
    pub(crate) const fn new() -> Self {
        Self { stack: [0.0_f32; STACK_TEXT_OUTPUTS], heap: Vec::new() }
    }

    /// Compute the text outputs of one row and borrow the filled slice.
    pub(crate) fn compute<'outputs>(
        &'outputs mut self,
        text: &TextModel,
        row: &impl Row,
    ) -> Result<&'outputs [f32], Error> {
        let total = text.total_outputs();
        if total <= STACK_TEXT_OUTPUTS {
            let output = self.stack.get_mut(..total).ok_or(FormatError::TreeShape)?;
            text.compute(row, output)?;
            return Ok(output);
        }
        self.heap.clear();
        self.heap.resize(total, 0.0_f32);
        text.compute(row, self.heap.as_mut_slice())?;
        Ok(self.heap.as_slice())
    }
}

/// One text feature's processing graph.
#[derive(Debug, Clone)]
pub(crate) struct TextFeature {
    digitizers: Vec<Digitizer>,
    flat: usize,
}

/// The complete text-processing model read from `text_process_v2`.
#[derive(Debug, Clone)]
pub(crate) struct TextModel {
    tokenizers: Vec<Tokenizer>,
    dictionaries: Vec<Dictionary>,
    calcers: Vec<Calcer>,
    calcer_guids: Vec<Guid>,
    features: Vec<TextFeature>,
    total_outputs: usize,
    calcer_offsets: Vec<usize>,
    calcer_features: Vec<usize>,
}

/// Assigns output offsets while the collection graph is assembled.
struct GraphBuilder<'calcers> {
    calcers: &'calcers [Calcer],
    offsets: Vec<usize>,
    features: Vec<usize>,
    total_outputs: usize,
    max_outputs: usize,
}

impl<'calcers> GraphBuilder<'calcers> {
    fn new(calcers: &'calcers [Calcer], max_outputs: usize) -> Self {
        Self {
            calcers,
            offsets: vec![usize::MAX; calcers.len()],
            features: vec![usize::MAX; calcers.len()],
            total_outputs: 0,
            max_outputs,
        }
    }

    fn add(&mut self, calcer_id: usize, feature_index: usize) -> Result<CalcerSlot, Error> {
        let calcer = self.calcers.get(calcer_id).ok_or(FormatError::MissingField)?;
        let offset = self.total_outputs;
        self.total_outputs = self
            .total_outputs
            .checked_add(calcer.feature_count())
            .ok_or(FormatError::LimitExceeded)?;
        if self.total_outputs > self.max_outputs {
            return Err(FormatError::LimitExceeded.into());
        }
        let slot = self.offsets.get_mut(calcer_id).ok_or(FormatError::MissingField)?;
        if *slot != usize::MAX {
            return Err(FormatError::DuplicateKey.into());
        }
        *slot = offset;
        let owner = self.features.get_mut(calcer_id).ok_or(FormatError::MissingField)?;
        if *owner != usize::MAX {
            return Err(FormatError::DuplicateKey.into());
        }
        *owner = feature_index;
        Ok(CalcerSlot { calcer: calcer_id, offset })
    }
}

fn check_digitizer(
    tokenizers: usize,
    dictionaries: usize,
    digitizer_id: usize,
) -> Result<(), Error> {
    if digitizer_id >= tokenizers || digitizer_id >= dictionaries {
        return Err(FormatError::MissingField.into());
    }
    Ok(())
}

fn collect_slots(
    builder: &mut GraphBuilder<'_>,
    calcer_ids: &[usize],
    feature_index: usize,
) -> Result<Vec<CalcerSlot>, Error> {
    let mut slots = Vec::with_capacity(calcer_ids.len());
    for calcer_id in calcer_ids {
        slots.push(builder.add(*calcer_id, feature_index)?);
    }
    Ok(slots)
}

impl TextModel {
    #[expect(
        clippy::too_many_arguments,
        reason = "the collection header has one vector per component kind; passing them together is clearer than a builder"
    )]
    pub(crate) fn new(
        tokenizers: Vec<Tokenizer>,
        dictionaries: Vec<Dictionary>,
        calcers: Vec<Calcer>,
        calcer_guids: Vec<Guid>,
        per_feature_digitizers: Vec<Vec<usize>>,
        per_tokenized_feature_calcers: &[Vec<usize>],
        options: &LoadOptions,
    ) -> Result<Self, Error> {
        if tokenizers.len() != dictionaries.len() || calcers.len() != calcer_guids.len() {
            return Err(FormatError::MissingField.into());
        }
        if per_feature_digitizers.len() > options.max_text_features()
            || calcers.len() > options.max_text_calcers()
        {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut builder = GraphBuilder::new(&calcers, options.max_calcer_outputs());
        let mut features = Vec::with_capacity(per_feature_digitizers.len());
        let mut tokenized_index = 0_usize;
        for (feature_index, digitizer_ids) in per_feature_digitizers.into_iter().enumerate() {
            let mut digitizers = Vec::with_capacity(digitizer_ids.len());
            for digitizer_id in digitizer_ids {
                let calcer_ids = per_tokenized_feature_calcers
                    .get(tokenized_index)
                    .ok_or(FormatError::MissingField)?;
                let slots = collect_slots(&mut builder, calcer_ids, feature_index)?;
                check_digitizer(tokenizers.len(), dictionaries.len(), digitizer_id)?;
                digitizers.push(Digitizer {
                    tokenizer: digitizer_id,
                    dictionary: digitizer_id,
                    calcers: slots,
                });
                tokenized_index += 1;
            }
            features.push(TextFeature { digitizers, flat: 0 });
        }
        if tokenized_index != per_tokenized_feature_calcers.len() {
            return Err(FormatError::MissingField.into());
        }
        let GraphBuilder { offsets, features: calcer_features, total_outputs, .. } = builder;
        Ok(Self {
            tokenizers,
            dictionaries,
            calcers,
            calcer_guids,
            features,
            total_outputs,
            calcer_offsets: offsets,
            calcer_features,
        })
    }

    /// Attach the flat input position of every text feature, in internal order.
    pub(crate) fn attach_flats(&mut self, flats: &[usize]) -> Result<(), Error> {
        if flats.len() != self.features.len() {
            return Err(FormatError::MissingField.into());
        }
        for (feature, flat) in self.features.iter_mut().zip(flats) {
            feature.flat = *flat;
        }
        Ok(())
    }

    #[must_use]
    pub(crate) const fn total_outputs(&self) -> usize {
        self.total_outputs
    }

    /// Resolve each estimated feature to a slot in the output buffer.
    ///
    /// `references` carries the source text feature index, the calcer GUID and
    /// the local output index for every estimated feature, in model order.
    pub(crate) fn resolve_estimated(
        &self,
        references: &[(usize, Guid, usize)],
    ) -> Result<Vec<usize>, Error> {
        let mut resolved = Vec::with_capacity(references.len());
        for (text_index, calcer_guid, local_id) in references {
            if *text_index >= self.features.len() {
                return Err(FormatError::MissingField.into());
            }
            let calcer_index = self.find_calcer(*calcer_guid).ok_or(FormatError::MissingField)?;
            let calcer = self.calcers.get(calcer_index).ok_or(FormatError::MissingField)?;
            if *local_id >= calcer.feature_count() {
                return Err(FormatError::TreeShape.into());
            }
            let owner = *self.calcer_features.get(calcer_index).ok_or(FormatError::MissingField)?;
            if owner != *text_index {
                return Err(FormatError::UnexpectedType.into());
            }
            let offset = *self.calcer_offsets.get(calcer_index).ok_or(FormatError::MissingField)?;
            if offset == usize::MAX {
                return Err(FormatError::MissingField.into());
            }
            let slot = offset.checked_add(*local_id).ok_or(FormatError::LimitExceeded)?;
            if slot >= self.total_outputs {
                return Err(FormatError::TreeShape.into());
            }
            resolved.push(slot);
        }
        Ok(resolved)
    }

    fn find_calcer(&self, guid: Guid) -> Option<usize> {
        self.calcer_guids.iter().position(|candidate| *candidate == guid)
    }

    /// Compute every estimated feature for one row into `output`.
    pub(crate) fn compute(&self, row: &impl Row, output: &mut [f32]) -> Result<(), Error> {
        if output.len() != self.total_outputs() {
            return Err(FormatError::TreeShape.into());
        }
        output.fill(0.0_f32);
        let mut buffers = RowBuffers::default();
        for feature in &self.features {
            if feature.digitizers.is_empty() {
                continue;
            }
            let index = FeatureIndex::new(feature.flat)?;
            buffers.text = row.text(index)?;
            for digitizer in &feature.digitizers {
                self.compute_digitizer(digitizer, output, &mut buffers)?;
            }
        }
        Ok(())
    }

    fn compute_digitizer<'text>(
        &'text self,
        digitizer: &Digitizer,
        output: &mut [f32],
        buffers: &mut RowBuffers<'text>,
    ) -> Result<(), Error> {
        let tokenizer =
            self.tokenizers.get(digitizer.tokenizer).ok_or(FormatError::MissingField)?;
        tokenizer.tokenize(buffers.text, &mut buffers.tokens);
        let dictionary =
            self.dictionaries.get(digitizer.dictionary).ok_or(FormatError::MissingField)?;
        dictionary.apply(&buffers.tokens, &mut buffers.ids, &mut buffers.scratch);
        let bag = TextBag::new(&mut buffers.ids);
        for slot in &digitizer.calcers {
            // `TextBag` is a shared copy of the sorted slice.
            let calcer = self.calcers.get(slot.calcer).ok_or(FormatError::MissingField)?;
            let end = slot
                .offset
                .checked_add(calcer.feature_count())
                .ok_or(FormatError::LimitExceeded)?;
            let Some(target) = output.get_mut(slot.offset..end) else {
                return Err(FormatError::TreeShape.into());
            };
            calcer.compute(bag, target)?;
        }
        Ok(())
    }
}

/// `MurmurHash2`, 64-bit, by Austin Appleby, as used by the CatBoost
/// dictionary for token lookup. The algorithm is public-domain and the exact
/// constants are part of the model contract.
pub(crate) fn murmur_hash64(bytes: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4_a793_5bd1_e995;
    const R: u32 = 47;
    let mut hash = seed ^ u64::try_from(bytes.len()).unwrap_or(u64::MAX).wrapping_mul(M);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let array: Result<[u8; 8], _> = chunk.try_into();
        let mut word = array.map_or(0_u64, u64::from_le_bytes);
        word = word.wrapping_mul(M);
        word ^= word >> R;
        word = word.wrapping_mul(M);
        hash ^= word;
        hash = hash.wrapping_mul(M);
    }
    let tail = chunks.remainder();
    if !tail.is_empty() {
        for (index, byte) in tail.iter().enumerate() {
            let shift = u32::try_from(index.saturating_mul(8)).unwrap_or(0);
            hash ^= u64::from(*byte) << shift;
        }
        hash = hash.wrapping_mul(M);
    }
    hash ^= hash >> R;
    hash = hash.wrapping_mul(M);
    hash ^= hash >> R;
    hash
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "a panic in a test is a failed test")]

    use std::borrow::Cow;

    use super::{
        Bm25, Calcer, DelimiterMode, Dictionary, DictionaryPolicies, DictionaryScratch,
        EmptyTokens, Guid, LetterPolicy, Lowercasing, MAX_WORD_GRAM_ORDER, MultigramTables,
        NaiveBayes, NumberPolicy, TextBag, TextModel, TextOutputs, Tokenizer, TokenizerOptions,
        gram_hash, murmur_hash64, simple_lowercase,
    };
    use crate::error::{Error, FormatError, UnsupportedError};
    use crate::features::Features;
    use crate::limits::{LoadOptions, MAX_TOKEN_COUNT};
    use crate::row::FeatureRow;
    use crate::types::narrow_to_f32;

    fn tokenizer() -> Tokenizer {
        Tokenizer::new(TokenizerOptions {
            lowercasing: Lowercasing::Off,
            number_policy: NumberPolicy::Leave,
            number_token: "x".to_owned(),
            delimiter: " ".to_owned(),
            delimiter_mode: DelimiterMode::Single,
            empty_tokens: EmptyTokens::Skip,
        })
        .expect("tokenizer is valid")
    }

    fn policies(end_of_sentence: u32, insert_end_of_sentence: bool) -> DictionaryPolicies {
        DictionaryPolicies {
            end_of_sentence,
            insert_end_of_sentence,
            max_buckets: crate::limits::MAX_DICTIONARY_BUCKETS,
        }
    }

    /// Insert one hashed entry with CatBoost's linear probing.
    fn insert_bucket(table: &mut [(u64, u32)], hash: u64, token_id: u32, mask: usize) {
        let mut index = usize::try_from(hash & u64::try_from(mask).expect("mask fits usize"))
            .expect("index fits usize");
        while table.get(index).is_some_and(|slot| slot.0 != u64::MAX && slot.0 != hash) {
            index = (index + 1) & mask;
        }
        if let Some(slot) = table.get_mut(index) {
            *slot = (hash, token_id);
        }
    }

    /// Build a CatBoost-style open-addressing table from already-hashed entries.
    fn bucket_table(entries: &[(u64, u32)]) -> Vec<(u64, u32)> {
        let size = entries.len().saturating_mul(4).next_power_of_two().max(1);
        let mask = size.wrapping_sub(1);
        let mut table = vec![(u64::MAX, 0_u32); size];
        for (hash, token_id) in entries {
            insert_bucket(&mut table, *hash, *token_id, mask);
        }
        table
    }

    fn word_table(entries: &[(&str, u32)], seed: u64) -> Vec<(u64, u32)> {
        let hashes: Vec<(u64, u32)> = entries
            .iter()
            .map(|(token, id)| (murmur_hash64(token.as_bytes(), seed), *id))
            .collect();
        bucket_table(&hashes)
    }

    fn gram_table(entries: &[(&[u32], u32)], seed: u64) -> Vec<(u64, u32)> {
        let hashes: Vec<(u64, u32)> =
            entries.iter().map(|(gram, id)| (gram_hash(gram, seed), *id)).collect();
        bucket_table(&hashes)
    }

    fn multigram(
        tables: MultigramTables,
        gram_order: usize,
        skip_step: usize,
        policies: DictionaryPolicies,
    ) -> Dictionary {
        Dictionary::new_multigram(tables, gram_order, skip_step, policies)
            .expect("multigram dictionary is valid")
    }

    fn letter(
        entries: &[(&str, u32)],
        seed: u64,
        gram_order: usize,
        insert_end_of_word: bool,
    ) -> Dictionary {
        Dictionary::new_letter(
            word_table(entries, seed),
            seed,
            gram_order,
            LetterPolicy { insert_end_of_word, max_buckets: crate::limits::MAX_DICTIONARY_BUCKETS },
        )
        .expect("letter dictionary is valid")
    }

    fn ids(dictionary: &Dictionary, tokens: &[&str]) -> Vec<u32> {
        let tokens: Vec<Cow<'_, str>> = tokens.iter().map(|token| Cow::Borrowed(*token)).collect();
        let mut ids = Vec::new();
        let mut scratch = DictionaryScratch::default();
        dictionary.apply(&tokens, &mut ids, &mut scratch);
        ids
    }

    #[test]
    fn tokenizer_splits_on_the_delimiter() {
        let tokenizer = tokenizer();
        let mut tokens = Vec::new();
        tokenizer.tokenize("red  apple ", &mut tokens);
        assert_eq!(tokens.as_slice(), ["red", "apple"]);
    }

    #[test]
    fn tokenizer_lowercases_and_replaces_numbers() {
        let tokenizer = Tokenizer::new(TokenizerOptions {
            lowercasing: Lowercasing::On,
            number_policy: NumberPolicy::Replace,
            number_token: "NUM".to_owned(),
            delimiter: " ".to_owned(),
            delimiter_mode: DelimiterMode::Single,
            empty_tokens: EmptyTokens::Skip,
        })
        .expect("tokenizer is valid");
        let mut tokens = Vec::new();
        tokenizer.tokenize("Red 42", &mut tokens);
        assert_eq!(tokens.as_slice(), ["red", "NUM"]);
    }

    #[test]
    fn tokenizer_skips_numbers() {
        let tokenizer = Tokenizer::new(TokenizerOptions {
            lowercasing: Lowercasing::Off,
            number_policy: NumberPolicy::Skip,
            number_token: "x".to_owned(),
            delimiter: " ".to_owned(),
            delimiter_mode: DelimiterMode::Single,
            empty_tokens: EmptyTokens::Skip,
        })
        .expect("tokenizer is valid");
        let mut tokens = Vec::new();
        tokenizer.tokenize("red 42 apple", &mut tokens);
        assert_eq!(tokens.as_slice(), ["red", "apple"]);
    }

    #[test]
    fn simple_lowercase_matches_catboost_per_character_mapping() {
        assert_eq!(simple_lowercase("İ"), "i");
        assert_eq!(simple_lowercase("ΣΣ"), "σσ");
        assert_eq!(simple_lowercase("ΟΔΟΣ"), "οδοσ");
        assert_eq!(simple_lowercase("ẞ"), "ß");
        assert_eq!(simple_lowercase("Straße"), "straße");
        assert_eq!(simple_lowercase("ПРИВЕТ"), "привет");
        assert_eq!(simple_lowercase("ASCII 123"), "ascii 123");
    }

    #[test]
    fn tokenizer_uses_the_catboost_lowercasing() {
        let tokenizer = Tokenizer::new(TokenizerOptions {
            lowercasing: Lowercasing::On,
            number_policy: NumberPolicy::Leave,
            number_token: "x".to_owned(),
            delimiter: " ".to_owned(),
            delimiter_mode: DelimiterMode::Single,
            empty_tokens: EmptyTokens::Skip,
        })
        .expect("tokenizer is valid");
        let mut tokens = Vec::new();
        tokenizer.tokenize("İSTANBUL ΟΔΟΣ", &mut tokens);
        assert_eq!(tokens.as_slice(), ["istanbul", "οδοσ"]);
    }

    #[test]
    fn murmur_matches_the_reference_vectors() {
        // Reference values are pinned by a separate CatBoost fixture; these
        // two vectors guard the constants and the tail.
        assert_eq!(murmur_hash64(b"", 0), 0);
        assert_eq!(murmur_hash64(b"a", 0), 510_903_276_987_443_985);
        assert_eq!(murmur_hash64(b"red", 0), 11_208_870_015_262_361_521);
    }

    #[test]
    fn dictionary_maps_known_tokens_and_skips_unknown() {
        let dictionary =
            Dictionary::new_unigram(word_table(&[("red", 0)], 7), 7, policies(3, false))
                .expect("dictionary is valid");
        assert_eq!(ids(&dictionary, &["red"]), [0]);
        assert_eq!(ids(&dictionary, &["blue"]), Vec::<u32>::new());
    }

    #[test]
    fn unigram_word_dictionary_inserts_the_end_of_sentence() {
        let dictionary =
            Dictionary::new_unigram(word_table(&[("red", 0)], 7), 7, policies(9, true))
                .expect("dictionary is valid");
        assert_eq!(ids(&dictionary, &["red"]), [0, 9]);
        assert_eq!(ids(&dictionary, &["blue"]), [9]);
    }

    #[test]
    fn word_trigram_dictionary_emits_every_gram() {
        let token_seed = 11;
        let gram_seed = 13;
        let tables = MultigramTables {
            tokens: word_table(&[("a", 0), ("b", 1), ("c", 2), ("d", 3)], token_seed),
            token_seed,
            grams: gram_table(&[(&[0, 1, 2], 10), (&[1, 2, 3], 11)], gram_seed),
            gram_seed,
        };
        let dictionary = multigram(tables, 3, 0, policies(0, false));
        assert_eq!(ids(&dictionary, &["a", "b", "c", "d"]), [10, 11]);
    }

    #[test]
    fn word_trigram_skip_emits_the_tail() {
        let token_seed = 17;
        let gram_seed = 19;
        let tables = MultigramTables {
            tokens: word_table(
                &[("a", 0), ("b", 1), ("c", 2), ("d", 3), ("e", 4), ("f", 5)],
                token_seed,
            ),
            token_seed,
            grams: gram_table(&[(&[0, 2, 4], 20), (&[1, 3, 5], 21)], gram_seed),
            gram_seed,
        };
        let dictionary = multigram(tables, 3, 1, policies(0, false));
        assert_eq!(ids(&dictionary, &["a", "b", "c", "d", "e", "f"]), [20, 21]);
    }

    #[test]
    fn word_multigram_skips_grams_with_an_unknown_token() {
        let token_seed = 23;
        let gram_seed = 29;
        let tables = MultigramTables {
            tokens: word_table(&[("a", 0), ("b", 1), ("c", 2), ("d", 3)], token_seed),
            token_seed,
            grams: gram_table(&[(&[0, 1, 2], 7)], gram_seed),
            gram_seed,
        };
        let dictionary = multigram(tables, 3, 0, policies(0, false));
        assert_eq!(ids(&dictionary, &["a", "b", "c", "X", "d"]), [7]);
    }

    #[test]
    fn word_multigram_appends_the_end_of_sentence_token() {
        let token_seed = 31;
        let gram_seed = 37;
        let tables = MultigramTables {
            tokens: word_table(&[("a", 0), ("", 5)], token_seed),
            token_seed,
            grams: gram_table(&[(&[0, 5], 42)], gram_seed),
            gram_seed,
        };
        let dictionary = multigram(tables, 2, 0, policies(5, true));
        assert_eq!(ids(&dictionary, &["a"]), [42]);
    }

    #[test]
    fn letter_unigram_emits_the_prefix_and_each_letter() {
        let dictionary = letter(&[("", 0), ("a", 1), ("b", 2)], 3, 1, false);
        assert_eq!(ids(&dictionary, &["ab"]), [0, 1, 2]);
    }

    #[test]
    fn letter_unigram_with_end_of_word_inserts_a_space_gram() {
        let dictionary = letter(&[("", 0), ("a", 1), ("b", 2), (" ", 3)], 3, 1, true);
        assert_eq!(ids(&dictionary, &["ab"]), [0, 1, 2, 3]);
    }

    #[test]
    fn letter_bigram_emits_the_prefix_and_bigrams() {
        let dictionary = letter(&[("a", 0), ("ab", 1), ("bc", 2)], 3, 2, false);
        assert_eq!(ids(&dictionary, &["abc"]), [0, 1, 2]);
    }

    #[test]
    fn letter_trigram_emits_the_prefix_and_the_trigram() {
        let dictionary = letter(&[("ab", 0), ("abc", 1)], 3, 3, false);
        assert_eq!(ids(&dictionary, &["abc"]), [0, 1]);
    }

    #[test]
    fn letter_gram_order_above_the_word_length_emits_nothing() {
        let dictionary = letter(&[("abc", 0)], 3, 7, false);
        assert_eq!(ids(&dictionary, &["abc"]), Vec::<u32>::new());
    }

    #[test]
    fn letter_inserts_the_end_of_word_gram() {
        let dictionary = letter(&[("a", 0), ("ab", 1), ("bc", 2), ("c ", 3)], 3, 2, true);
        assert_eq!(ids(&dictionary, &["abc"]), [0, 1, 2, 3]);
    }

    #[test]
    fn letter_end_of_word_skip_omits_the_gram() {
        let dictionary = letter(&[("a", 0), ("ab", 1), ("bc", 2), ("c ", 3)], 3, 2, false);
        assert_eq!(ids(&dictionary, &["abc"]), [0, 1, 2]);
    }

    #[test]
    fn letter_handles_a_short_word() {
        let dictionary = letter(&[("a", 0), ("a ", 1)], 3, 2, true);
        assert_eq!(ids(&dictionary, &["a"]), [0, 1]);
    }

    #[test]
    fn letter_handles_cyrillic_words() {
        let dictionary = letter(&[("а", 0), ("аб", 1)], 3, 2, false);
        assert_eq!(ids(&dictionary, &["аб"]), [0, 1]);
    }

    #[test]
    fn the_word_gram_order_limit_is_five() {
        assert_eq!(MAX_WORD_GRAM_ORDER, 5);
    }

    #[test]
    fn a_multigram_dictionary_rejects_an_order_above_five() {
        let tables = MultigramTables {
            tokens: word_table(&[("a", 0)], 1),
            token_seed: 1,
            grams: gram_table(&[(&[0, 0], 0)], 2),
            gram_seed: 2,
        };
        assert!(matches!(
            Dictionary::new_multigram(tables, 6, 0, policies(0, false)),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn a_letter_dictionary_rejects_gram_order_zero() {
        assert!(matches!(
            Dictionary::new_letter(
                vec![(u64::MAX, 0)],
                0,
                0,
                LetterPolicy {
                    insert_end_of_word: false,
                    max_buckets: crate::limits::MAX_DICTIONARY_BUCKETS,
                },
            ),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn bag_of_words_outputs_one_for_present_tokens() {
        let calcer = Calcer::BagOfWords { active: vec![0, 2, 5] };
        let mut ids = [0, 5];
        let bag = TextBag::new(&mut ids);
        let mut output = [0.0_f32; 3];
        calcer.compute(bag, &mut output).expect("output has the right size");
        assert_eq!(output, [1.0, 0.0, 1.0]);
    }

    #[test]
    fn a_borrowed_bag_groups_repeated_ids_in_order() {
        let mut ids = [2, 1, 2, 1, 1];
        let bag = TextBag::new(&mut ids);
        assert!(bag.contains(1));
        assert!(!bag.contains(3));
        assert_eq!(bag.iter().collect::<Vec<_>>(), vec![(1, 3), (2, 2)]);
    }

    #[test]
    fn naive_bayes_keeps_the_same_result_at_the_stack_class_limit() {
        for classes in [64_usize, 65] {
            let classes_u32 = u32::try_from(classes).expect("the test class count fits u32");
            let active = vec![classes_u32 - 1];
            let calcer = NaiveBayes::new(
                active,
                classes_u32,
                1.0_f64,
                1.0_f64,
                0_u64,
                vec![0_u32; classes],
                vec![0_u64; classes],
                vec![Vec::new(); classes],
            )
            .expect("the calcer is valid");
            let mut ids = [];
            let bag = TextBag::new(&mut ids);
            let mut output = [0.0_f32];
            calcer.compute(bag, &mut output).expect("the output has one slot");
            let expected = narrow_to_f32(1.0_f64 / f64::from(classes_u32));
            assert_eq!(
                output[0].to_bits(),
                expected.to_bits(),
                "class count {classes} changed the Naive Bayes score"
            );
        }
    }

    #[test]
    fn bm25_keeps_the_same_result_at_the_stack_class_limit() {
        for classes in [64_usize, 65] {
            let classes_u32 = u32::try_from(classes).expect("the test class count fits u32");
            let mut frequencies = vec![Vec::<(u32, u32)>::new(); classes];
            frequencies.get_mut(classes - 1).expect("the last class exists").push((0_u32, 1_u32));
            let calcer = Bm25::new(
                vec![classes_u32 - 1],
                classes_u32,
                1.5_f64,
                0.75_f64,
                0.001_f64,
                u64::try_from(classes).expect("the test class count fits u64"),
                vec![1_u64; classes],
                frequencies,
            )
            .expect("the calcer is valid");
            let mut ids = [0_u32];
            let bag = TextBag::new(&mut ids);
            let mut output = [0.0_f32];
            calcer.compute(bag, &mut output).expect("the output has one slot");
            let numerator = f64::from(classes_u32.saturating_sub(1)) + 0.5_f64;
            let expected = narrow_to_f32((numerator / 1.5_f64).ln().max(0.001_f64));
            assert_eq!(
                output[0].to_bits(),
                expected.to_bits(),
                "class count {classes} changed the BM25 score"
            );
        }
    }

    #[test]
    fn text_outputs_switch_to_the_heap_above_the_stack_limit() {
        let tokenizer = tokenizer();
        let dictionary =
            Dictionary::new_unigram(word_table(&[("red", 0)], 7), 7, policies(0, false))
                .expect("the dictionary is valid");
        let guid = Guid::new([1, 2, 3, 4]);
        for count in [64_usize, 65] {
            let calcers = vec![Calcer::BagOfWords { active: vec![0_u32; count] }];
            let mut model = TextModel::new(
                vec![tokenizer.clone()],
                vec![dictionary.clone()],
                calcers,
                vec![guid],
                vec![vec![0]],
                &[vec![0]],
                &LoadOptions::default(),
            )
            .expect("the text model is valid");
            model.attach_flats(&[0]).expect("the text feature is attached");
            let features = Features::new().text("red");
            let row = FeatureRow::new(&features);
            let mut outputs = TextOutputs::new();
            let computed = outputs.compute(&model, &row).expect("the row is valid");
            assert_eq!(computed.len(), count, "count {count} changed the output length");
            assert!(
                computed.iter().all(|value| value.to_bits() == 1.0_f32.to_bits()),
                "count {count} lost a bag-of-words output"
            );
            assert_eq!(
                outputs.heap.len(),
                if count <= super::STACK_TEXT_OUTPUTS { 0 } else { count },
                "count {count} chose the wrong output buffer"
            );
        }
    }

    #[test]
    fn a_non_power_of_two_dictionary_is_rejected() {
        assert!(matches!(
            Dictionary::new_unigram(vec![(u64::MAX, 0); 3], 0, policies(0, false)),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn an_unsupported_calcer_type_is_a_text_processing_error() {
        assert_eq!(UnsupportedError::TextProcessing.to_string(), "unsupported text processing");
    }

    #[test]
    fn guid_keeps_all_words() {
        let guid = Guid::new([1, 2, 3, 4]);
        assert_eq!(guid.words(), [1, 2, 3, 4]);
    }

    #[test]
    fn an_empty_collection_has_no_outputs() {
        let model = TextModel::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            &[],
            &LoadOptions::default(),
        )
        .expect("empty model is valid");
        assert_eq!(model.total_outputs(), 0);
    }

    #[test]
    fn text_calcers_reject_non_finite_parameters() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                NaiveBayes::new(
                    Vec::new(),
                    1,
                    value,
                    0.5_f64,
                    0,
                    vec![1],
                    vec![1],
                    vec![Vec::new()],
                ),
                Err(Error::Format(FormatError::NonFiniteValue))
            ));
            assert!(matches!(
                NaiveBayes::new(
                    Vec::new(),
                    1,
                    0.5_f64,
                    value,
                    0,
                    vec![1],
                    vec![1],
                    vec![Vec::new()],
                ),
                Err(Error::Format(FormatError::NonFiniteValue))
            ));
            assert!(matches!(
                Bm25::new(Vec::new(), 1, value, 0.75_f64, 0.001_f64, 0, vec![1], vec![Vec::new()],),
                Err(Error::Format(FormatError::NonFiniteValue))
            ));
            assert!(matches!(
                Bm25::new(Vec::new(), 1, 1.5_f64, value, 0.001_f64, 0, vec![1], vec![Vec::new()],),
                Err(Error::Format(FormatError::NonFiniteValue))
            ));
            assert!(matches!(
                Bm25::new(Vec::new(), 1, 1.5_f64, 0.75_f64, value, 0, vec![1], vec![Vec::new()],),
                Err(Error::Format(FormatError::NonFiniteValue))
            ));
        }
    }

    #[test]
    fn text_calcers_reject_active_classes_outside_the_model() {
        let naive_bayes = |active: Vec<u32>| {
            NaiveBayes::new(
                active,
                2,
                0.5_f64,
                0.5_f64,
                0,
                vec![1, 1],
                vec![1, 1],
                vec![Vec::new(), Vec::new()],
            )
        };
        let _valid_naive_bayes = naive_bayes(vec![0, 1]).expect("classes zero and one exist");
        assert!(matches!(naive_bayes(vec![2]), Err(Error::Format(FormatError::TreeShape))));

        let bm25 = |active: Vec<u32>| {
            Bm25::new(
                active,
                2,
                1.5_f64,
                0.75_f64,
                0.001_f64,
                0,
                vec![1, 1],
                vec![Vec::new(), Vec::new()],
            )
        };
        let _valid_bm25 = bm25(vec![0, 1]).expect("classes zero and one exist");
        assert!(matches!(bm25(vec![2]), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn text_calcers_accept_token_counts_at_f64_precision_limit() {
        let naive_bayes = |num_seen_tokens: u64, class_total_tokens: u64| {
            NaiveBayes::new(
                Vec::new(),
                1,
                0.5_f64,
                0.5_f64,
                num_seen_tokens,
                vec![1],
                vec![class_total_tokens],
                vec![Vec::new()],
            )
        };
        let _nb_seen_at_limit = naive_bayes(MAX_TOKEN_COUNT, 1).expect("the limit is inclusive");
        let _nb_total_at_limit = naive_bayes(0, MAX_TOKEN_COUNT).expect("the limit is inclusive");

        let bm25 = |total_tokens: u64, class_total_tokens: u64| {
            Bm25::new(
                Vec::new(),
                1,
                1.5_f64,
                0.75_f64,
                0.001_f64,
                total_tokens,
                vec![class_total_tokens],
                vec![Vec::new()],
            )
        };
        let _bm25_total_at_limit = bm25(MAX_TOKEN_COUNT, 1).expect("the limit is inclusive");
        let _bm25_class_at_limit = bm25(0, MAX_TOKEN_COUNT).expect("the limit is inclusive");
    }

    #[test]
    fn text_calcers_reject_token_counts_beyond_f64_precision() {
        let too_large = MAX_TOKEN_COUNT + 1;
        assert!(matches!(
            NaiveBayes::new(
                Vec::new(),
                1,
                0.5_f64,
                0.5_f64,
                too_large,
                vec![1],
                vec![1],
                vec![Vec::new()],
            ),
            Err(Error::Format(FormatError::LimitExceeded))
        ));
        assert!(matches!(
            NaiveBayes::new(
                Vec::new(),
                1,
                0.5_f64,
                0.5_f64,
                0,
                vec![1],
                vec![too_large],
                vec![Vec::new()],
            ),
            Err(Error::Format(FormatError::LimitExceeded))
        ));
        assert!(matches!(
            Bm25::new(
                Vec::new(),
                1,
                1.5_f64,
                0.75_f64,
                0.001_f64,
                too_large,
                vec![1],
                vec![Vec::new()],
            ),
            Err(Error::Format(FormatError::LimitExceeded))
        ));
        assert!(matches!(
            Bm25::new(
                Vec::new(),
                1,
                1.5_f64,
                0.75_f64,
                0.001_f64,
                0,
                vec![too_large],
                vec![Vec::new()],
            ),
            Err(Error::Format(FormatError::LimitExceeded))
        ));
    }
}
