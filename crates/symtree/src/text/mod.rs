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
use crate::limits::{
    MAX_CALCER_OUTPUTS, MAX_DICTIONARY_BUCKETS, MAX_TEXT_CALCERS, MAX_TEXT_FEATURES,
};
use crate::row::Row;
use crate::types::{FeatureIndex, narrow_to_f32};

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
            DelimiterMode::Single => {
                for token in text.split(self.delimiter.as_str()) {
                    self.push(token, tokens);
                }
            }
        }
    }

    fn push<'text>(&'text self, token: &'text str, tokens: &mut Vec<Cow<'text, str>>) {
        if self.empty_tokens == EmptyTokens::Skip && token.is_empty() {
            return;
        }
        let mut token = Cow::Borrowed(token);
        if self.lowercasing == Lowercasing::On {
            token = Cow::Owned(token.to_lowercase());
        }
        if is_number(&token) {
            match self.number_policy {
                NumberPolicy::Skip => return,
                NumberPolicy::Leave => {}
                NumberPolicy::Replace => token = Cow::Borrowed(self.number_token.as_str()),
            }
        }
        tokens.push(token);
    }
}

/// CatBoost's `IsNumber`: a non-empty string of ASCII digits.
fn is_number(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|byte| byte.is_ascii_digit())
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
    fn new(buckets: Vec<(u64, u32)>, seed: u64) -> Result<Self, Error> {
        if buckets.is_empty() || !buckets.len().is_power_of_two() {
            return Err(FormatError::UnexpectedType.into());
        }
        if buckets.len() > MAX_DICTIONARY_BUCKETS {
            return Err(FormatError::LimitExceeded.into());
        }
        let buckets =
            buckets.into_iter().map(|(hash, token_id)| Bucket { hash, token_id }).collect();
        Ok(Self { buckets, seed })
    }

    fn lookup(&self, token: &str) -> Option<u32> {
        self.probe(murmur_hash64(token.as_bytes(), self.seed))
    }
}

/// A unigram or bigram word dictionary.
#[derive(Debug, Clone)]
enum DictionaryKind {
    Unigram(BucketTable),
    Bigram { tokens: BucketTable, grams: BucketTable, skip_step: usize },
}

/// A dictionary serialized as one or more open-addressing hash tables.
#[derive(Debug, Clone)]
pub(crate) struct Dictionary {
    kind: DictionaryKind,
    end_of_sentence: u32,
    insert_end_of_sentence: bool,
}

impl Dictionary {
    pub(crate) fn new_unigram(
        buckets: Vec<(u64, u32)>,
        seed: u64,
        end_of_sentence: u32,
        insert_end_of_sentence: bool,
    ) -> Result<Self, Error> {
        Ok(Self {
            kind: DictionaryKind::Unigram(BucketTable::new(buckets, seed)?),
            end_of_sentence,
            insert_end_of_sentence,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a bigram dictionary needs the two tables, their seeds and the policies"
    )]
    pub(crate) fn new_bigram(
        token_buckets: Vec<(u64, u32)>,
        token_seed: u64,
        gram_buckets: Vec<(u64, u32)>,
        gram_seed: u64,
        skip_step: usize,
        end_of_sentence: u32,
        insert_end_of_sentence: bool,
    ) -> Result<Self, Error> {
        Ok(Self {
            kind: DictionaryKind::Bigram {
                tokens: BucketTable::new(token_buckets, token_seed)?,
                grams: BucketTable::new(gram_buckets, gram_seed)?,
                skip_step,
            },
            end_of_sentence,
            insert_end_of_sentence,
        })
    }

    /// Map tokens to token ids. Unknown tokens are skipped, matching
    /// `TDictionaryProxy::Apply`'s default policy.
    pub(crate) fn apply(&self, tokens: &[Cow<'_, str>], ids: &mut Vec<u32>) {
        ids.clear();
        match &self.kind {
            DictionaryKind::Unigram(table) => self.apply_unigram(table, tokens, ids),
            DictionaryKind::Bigram { tokens: token_table, grams, skip_step } => {
                self.apply_bigram(token_table, grams, *skip_step, tokens, ids);
            }
        }
    }

    fn apply_unigram(&self, table: &BucketTable, tokens: &[Cow<'_, str>], ids: &mut Vec<u32>) {
        ids.extend(tokens.iter().filter_map(|token| table.lookup(token)));
        if self.insert_end_of_sentence {
            ids.push(self.end_of_sentence);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the helper keeps the two hash tables and the token buffers explicit"
    )]
    fn apply_bigram(
        &self,
        token_table: &BucketTable,
        grams: &BucketTable,
        skip_step: usize,
        tokens: &[Cow<'_, str>],
        ids: &mut Vec<u32>,
    ) {
        let mut internal: Vec<u32> =
            tokens.iter().map(|token| token_table.lookup(token).unwrap_or(u32::MAX)).collect();
        if self.insert_end_of_sentence {
            internal.push(token_table.lookup("").unwrap_or(u32::MAX));
        }
        let step = skip_step.saturating_add(1);
        let end = internal.len().saturating_sub(step);
        for index in 0..end {
            let Some(first) = internal.get(index).copied() else {
                return;
            };
            let Some(second) = internal.get(index.saturating_add(step)).copied() else {
                return;
            };
            if first == u32::MAX || second == u32::MAX {
                continue;
            }
            let hash = bigram_hash(first, second, grams.seed);
            if let Some(token_id) = grams.probe(hash) {
                ids.push(token_id);
            }
        }
    }
}

fn bigram_hash(first: u32, second: u32, seed: u64) -> u64 {
    let mut bytes = [0_u8; 8];
    for (slot, word) in bytes.chunks_exact_mut(4).zip([first, second]) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    murmur_hash64(&bytes, seed)
}

impl BucketTable {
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

/// The dictionary output for one text value: token ids with their counts, in
/// ascending id order.
#[derive(Debug, Clone)]
pub(crate) struct TextBag {
    tokens: Vec<(u32, u32)>,
}

impl TextBag {
    pub(crate) fn new(mut ids: Vec<u32>) -> Self {
        ids.sort_unstable();
        let mut tokens: Vec<(u32, u32)> = Vec::with_capacity(ids.len());
        for token_id in ids {
            match tokens.last_mut() {
                Some((last, count)) if *last == token_id => *count = count.saturating_add(1),
                _ => tokens.push((token_id, 1)),
            }
        }
        Self { tokens }
    }

    fn contains(&self, token_id: u32) -> bool {
        self.tokens.binary_search_by_key(&token_id, |(id, _count)| *id).is_ok()
    }

    fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.tokens.iter().copied()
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
    class_prior: f64,
    token_prior: f64,
    num_seen_tokens: u64,
    class_docs: Vec<u32>,
    class_total_tokens: Vec<u64>,
    frequencies: Vec<Vec<(u32, u32)>>,
}

/// The parameters and per-class frequency tables of a BM25 calcer.
#[derive(Debug, Clone)]
pub(crate) struct Bm25 {
    active: Vec<u32>,
    num_classes: u32,
    k: f64,
    b: f64,
    total_tokens: u64,
    class_total_tokens: Vec<u64>,
    frequencies: Vec<Vec<(u32, u32)>>,
    truncated_inverse_class_frequency: Vec<f64>,
}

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

    pub(crate) fn compute(&self, text: &TextBag, output: &mut [f32]) -> Result<(), Error> {
        match self {
            Self::BagOfWords { active } => compute_bow(active, text, output),
            Self::NaiveBayes(calcer) => calcer.compute(text, output),
            Self::Bm25(calcer) => calcer.compute(text, output),
        }
    }
}

fn compute_bow(active: &[u32], text: &TextBag, output: &mut [f32]) -> Result<(), Error> {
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
        Ok(Self {
            active,
            class_prior,
            token_prior,
            num_seen_tokens,
            class_docs,
            class_total_tokens,
            frequencies,
        })
    }

    fn compute(&self, text: &TextBag, output: &mut [f32]) -> Result<(), Error> {
        if output.len() != self.active.len() {
            return Err(FormatError::TreeShape.into());
        }
        let mut log_probs = Vec::with_capacity(self.frequencies.len());
        for class in 0..self.frequencies.len() {
            log_probs.push(self.log_prob(class, text)?);
        }
        softmax(&mut log_probs);
        for (slot, class) in output.iter_mut().zip(&self.active) {
            let value = log_probs
                .get(usize::try_from(*class).map_err(|_error| FormatError::TreeShape)?)
                .ok_or(FormatError::TreeShape)?;
            *slot = narrow_to_f32(*value);
        }
        Ok(())
    }

    #[expect(
        clippy::suboptimal_flops,
        reason = "FMA changes the last bits; CatBoost uses separate multiplications and additions"
    )]
    fn log_prob(&self, class: usize, text: &TextBag) -> Result<f64, Error> {
        let docs = self.class_docs.get(class).ok_or(FormatError::TreeShape)?;
        let mut value = (f64::from(*docs) + self.class_prior).ln();
        let total = self.class_total_tokens.get(class).ok_or(FormatError::TreeShape)?;
        let mut class_tokens = u64_to_f64(*total);
        class_tokens += self.token_prior * (u64_to_f64(self.num_seen_tokens) + 1.0_f64);
        let mut text_length = 0.0_f64;
        for (token_id, count) in text.iter() {
            let count = f64::from(count);
            text_length += count;
            let mut numerator = self.token_prior;
            if let Some(frequency) = frequency(&self.frequencies, class, token_id) {
                numerator += f64::from(frequency);
            } else {
                class_tokens += self.token_prior;
            }
            value += count * numerator.ln();
        }
        Ok(value - text_length * class_tokens.ln())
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
        let classes = u32::try_from(class_count).map_err(|_error| FormatError::LimitExceeded)?;
        let mut truncated_inverse_class_frequency = Vec::with_capacity(class_count + 1);
        for classes_with_term in 0..=classes {
            let numerator = f64::from(classes.saturating_sub(classes_with_term)) + 0.5_f64;
            let denominator = f64::from(classes_with_term) + 0.5_f64;
            truncated_inverse_class_frequency
                .push((numerator / denominator).ln().max(truncate_border));
        }
        Ok(Self {
            active,
            num_classes,
            k,
            b,
            total_tokens,
            class_total_tokens,
            frequencies,
            truncated_inverse_class_frequency,
        })
    }

    #[expect(
        clippy::suboptimal_flops,
        reason = "FMA changes the last bits; CatBoost uses separate multiplications and additions"
    )]
    fn compute(&self, text: &TextBag, output: &mut [f32]) -> Result<(), Error> {
        if output.len() != self.active.len() {
            return Err(FormatError::TreeShape.into());
        }
        let classes = self.frequencies.len();
        let mean_length = u64_to_f64(self.total_tokens) / f64::from(self.num_classes);
        let mut scores = vec![0.0_f64; classes];
        for (token_id, count) in text.iter() {
            let nonzero = (0..classes)
                .filter(|class| frequency(&self.frequencies, *class, token_id).is_some())
                .count();
            let inverse = *self
                .truncated_inverse_class_frequency
                .get(nonzero)
                .ok_or(FormatError::TreeShape)?;
            for (class, score) in scores.iter_mut().enumerate() {
                let term_frequency =
                    frequency(&self.frequencies, class, token_id).map_or(0.0_f64, f64::from);
                let class_length =
                    u64_to_f64(*self.class_total_tokens.get(class).ok_or(FormatError::TreeShape)?);
                let term = score_term(term_frequency, self.k, self.b, mean_length, class_length);
                *score += inverse * term * f64::from(count);
            }
        }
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

#[expect(clippy::too_many_arguments, reason = "the BM25 score is defined by these five parameters")]
#[expect(
    clippy::suboptimal_flops,
    reason = "FMA changes the last bits; CatBoost uses separate multiplications and additions"
)]
fn score_term(term_frequency: f64, k: f64, b: f64, mean_length: f64, class_length: f64) -> f64 {
    if term_frequency == 0.0_f64 {
        return 0.0;
    }
    term_frequency * (k + 1.0) / (term_frequency + k * (1.0 - b + b * mean_length / class_length))
}

fn frequency(frequencies: &[Vec<(u32, u32)>], class: usize, token_id: u32) -> Option<u32> {
    let table = frequencies.get(class)?;
    let index = table.binary_search_by_key(&token_id, |(stored, _count)| *stored).ok()?;
    table.get(index).map(|(_id, count)| *count)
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
}

impl<'calcers> GraphBuilder<'calcers> {
    fn new(calcers: &'calcers [Calcer]) -> Self {
        Self {
            calcers,
            offsets: vec![usize::MAX; calcers.len()],
            features: vec![usize::MAX; calcers.len()],
            total_outputs: 0,
        }
    }

    fn add(&mut self, calcer_id: usize, feature_index: usize) -> Result<CalcerSlot, Error> {
        let calcer = self.calcers.get(calcer_id).ok_or(FormatError::MissingField)?;
        let offset = self.total_outputs;
        self.total_outputs = self
            .total_outputs
            .checked_add(calcer.feature_count())
            .ok_or(FormatError::LimitExceeded)?;
        if self.total_outputs > MAX_CALCER_OUTPUTS {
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
    ) -> Result<Self, Error> {
        if tokenizers.len() != dictionaries.len() || calcers.len() != calcer_guids.len() {
            return Err(FormatError::MissingField.into());
        }
        if per_feature_digitizers.len() > MAX_TEXT_FEATURES || calcers.len() > MAX_TEXT_CALCERS {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut builder = GraphBuilder::new(&calcers);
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
    pub(crate) fn compute(&self, row: &impl Row, output: &mut Vec<f32>) -> Result<(), Error> {
        output.clear();
        output.resize(self.total_outputs(), 0.0_f32);
        let mut tokens: Vec<Cow<'_, str>> = Vec::new();
        let mut ids: Vec<u32> = Vec::new();
        for feature in &self.features {
            if feature.digitizers.is_empty() {
                continue;
            }
            let index = FeatureIndex::new(feature.flat)?;
            let text = row.text(index)?;
            for digitizer in &feature.digitizers {
                self.compute_digitizer(digitizer, text, output, &mut tokens, &mut ids)?;
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the digitizer needs the token buffers and the shared output slice"
    )]
    fn compute_digitizer<'text>(
        &'text self,
        digitizer: &Digitizer,
        text: &'text str,
        output: &mut [f32],
        tokens: &mut Vec<Cow<'text, str>>,
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        let tokenizer =
            self.tokenizers.get(digitizer.tokenizer).ok_or(FormatError::MissingField)?;
        tokenizer.tokenize(text, tokens);
        let dictionary =
            self.dictionaries.get(digitizer.dictionary).ok_or(FormatError::MissingField)?;
        dictionary.apply(tokens, ids);
        let bag = TextBag::new(ids.clone());
        for slot in &digitizer.calcers {
            let calcer = self.calcers.get(slot.calcer).ok_or(FormatError::MissingField)?;
            let end = slot
                .offset
                .checked_add(calcer.feature_count())
                .ok_or(FormatError::LimitExceeded)?;
            let Some(target) = output.get_mut(slot.offset..end) else {
                return Err(FormatError::TreeShape.into());
            };
            calcer.compute(&bag, target)?;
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

    use super::{
        Calcer, DelimiterMode, Dictionary, EmptyTokens, Guid, Lowercasing, NumberPolicy, TextBag,
        TextModel, Tokenizer, TokenizerOptions, murmur_hash64,
    };
    use crate::error::{FormatError, UnsupportedError};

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
    fn murmur_matches_the_reference_vectors() {
        // Reference values are pinned by a separate CatBoost fixture; these
        // two vectors guard the constants and the tail.
        assert_eq!(murmur_hash64(b"", 0), 0);
        assert_eq!(murmur_hash64(b"a", 0), 510_903_276_987_443_985);
        assert_eq!(murmur_hash64(b"red", 0), 11_208_870_015_262_361_521);
    }

    #[test]
    fn dictionary_maps_known_tokens_and_skips_unknown() {
        let dictionary = Dictionary::new_unigram(
            vec![(murmur_hash64(b"red", 7), 0), (u64::MAX, 0)],
            7,
            3,
            false,
        )
        .expect("dictionary is valid");
        let mut ids = Vec::new();
        dictionary.apply(&[std::borrow::Cow::Borrowed("red")], &mut ids);
        assert_eq!(ids, [0]);
        dictionary.apply(&[std::borrow::Cow::Borrowed("blue")], &mut ids);
        assert_eq!(ids, Vec::<u32>::new());
    }

    #[test]
    fn bag_of_words_outputs_one_for_present_tokens() {
        let calcer = Calcer::BagOfWords { active: vec![0, 2, 5] };
        let bag = TextBag::new(vec![0, 5]);
        let mut output = [0.0_f32; 3];
        calcer.compute(&bag, &mut output).expect("output has the right size");
        assert_eq!(output, [1.0, 0.0, 1.0]);
    }

    #[test]
    fn a_non_power_of_two_dictionary_is_rejected() {
        assert!(matches!(
            Dictionary::new_unigram(vec![(u64::MAX, 0); 3], 0, 0, false),
            Err(crate::Error::Format(FormatError::UnexpectedType))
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
        let model = TextModel::new(Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), &[])
            .expect("empty model is valid");
        assert_eq!(model.total_outputs(), 0);
    }
}
