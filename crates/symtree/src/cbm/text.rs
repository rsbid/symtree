//! Reader for the `text_process_v2` model part.
//!
//! The part is a header followed by self-describing tokenizer, dictionary and
//! calcer components. Every component starts with a magic string and a GUID,
//! so a part is parsed by walking it in order; the terminator ends the part and
//! the caller resumes at the next model part.

use super::flatbuffers::{Buffer, Table};
use crate::error::{Error, FormatError, UnsupportedError};
use crate::limits::LoadOptions;
use crate::text::{
    Bm25, Calcer, DelimiterMode, Dictionary, DictionaryPolicies, EmptyTokens, Guid, LetterPolicy,
    Lowercasing, MAX_WORD_GRAM_ORDER, MultigramTables, NaiveBayes, NumberPolicy, TextModel,
    Tokenizer, TokenizerOptions,
};

const PART_ID: &[u8; 16] = b"text_process_v2\0";
const TOKENIZER_MAGIC: &[u8] = b"TokenizerV1";
const DICTIONARY_MAGIC: &[u8] = b"DictionaryV1";
const MMAP_MAGIC: &[u8] = b"MMapDictionary";
const CALCER_MAGIC: &[u8] = b"FeatureCalcerV1";
const EMPTY_HASH: u64 = u64::MAX;
const MAX_TOKEN_TYPES: usize = 64;

/// A bounds-checked cursor over the text part.
struct Cursor<'bytes> {
    bytes: &'bytes [u8],
    position: usize,
}

impl<'bytes> Cursor<'bytes> {
    const fn new(bytes: &'bytes [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'bytes [u8], FormatError> {
        let end = self.position.checked_add(length).ok_or(FormatError::Truncated)?;
        let slice = self.bytes.get(self.position..end).ok_or(FormatError::Truncated)?;
        self.position = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, FormatError> {
        let bytes = self.take(1)?;
        bytes.first().copied().ok_or(FormatError::Truncated)
    }

    fn u32(&mut self) -> Result<u32, FormatError> {
        let bytes = self.take(4)?;
        read_u32(bytes)
    }

    fn u64(&mut self) -> Result<u64, FormatError> {
        let bytes = self.take(8)?;
        read_u64(bytes)
    }

    fn string(&mut self) -> Result<&'bytes str, FormatError> {
        let length = usize::try_from(self.u32()?).map_err(|_error| FormatError::LimitExceeded)?;
        let bytes = self.take(length)?;
        std::str::from_utf8(bytes).map_err(|_utf8_error| FormatError::UnexpectedType)
    }

    const fn position(&self) -> usize {
        self.position
    }
}

/// Read the whole text part and return the model plus the bytes consumed.
pub(crate) fn read(bytes: &[u8], options: &LoadOptions) -> Result<(TextModel, usize), Error> {
    let mut cursor = Cursor::new(bytes);
    let identifier = cursor.take(16)?;
    if identifier != PART_ID {
        return Err(UnsupportedError::TextProcessing.into());
    }
    let header_length =
        usize::try_from(cursor.u64()?).map_err(|_error| FormatError::LimitExceeded)?;
    if header_length > bytes.len() {
        return Err(FormatError::LimitExceeded.into());
    }
    let header = Buffer::new(cursor.take(header_length)?);
    let root = header.root()?;

    let tokenizer_ids = read_guid_vector(header, root, 0, options.max_text_features())?;
    let dictionary_ids = read_guid_vector(header, root, 1, options.max_text_features())?;
    let calcer_ids = read_guid_vector(header, root, 2, options.max_text_calcers())?;
    let per_feature = read_adjacency(header, root, 3, options.max_text_features())?;
    let per_tokenized = read_adjacency(header, root, 4, options.max_text_features())?;

    let mut tokenizers: Vec<Option<Tokenizer>> = tokenizer_ids.iter().map(|_id| None).collect();
    let mut dictionaries: Vec<Option<Dictionary>> = dictionary_ids.iter().map(|_id| None).collect();
    let mut calcers: Vec<Option<Calcer>> = calcer_ids.iter().map(|_id| None).collect();

    loop {
        let part_length =
            usize::try_from(cursor.u64()?).map_err(|_error| FormatError::LimitExceeded)?;
        if part_length > bytes.len() {
            return Err(FormatError::LimitExceeded.into());
        }
        let part_bytes = cursor.take(part_length)?;
        let part = Buffer::new(part_bytes);
        let part_root = part.root()?;
        let part_type = part.u8_field(part_root, 0)?.unwrap_or(0_u8);
        let guid_bytes = part.struct_field(part_root, 1, 16)?.ok_or(FormatError::MissingField)?;
        let guid = Guid::from_bytes(guid_bytes)?;
        match part_type {
            0 => {
                let (component_guid, tokenizer) = read_tokenizer(&mut cursor)?;
                if component_guid != guid {
                    return Err(FormatError::MissingField.into());
                }
                store_component(&tokenizer_ids, &mut tokenizers, guid, tokenizer)?;
            }
            1 => {
                let (component_guid, dictionary) = read_dictionary(&mut cursor, options)?;
                if component_guid != guid {
                    return Err(FormatError::MissingField.into());
                }
                store_component(&dictionary_ids, &mut dictionaries, guid, dictionary)?;
            }
            2 => {
                let (component_guid, calcer) = read_calcer(&mut cursor, options)?;
                if component_guid != guid {
                    return Err(FormatError::MissingField.into());
                }
                store_component(&calcer_ids, &mut calcers, guid, calcer)?;
            }
            3 => break,
            _ => return Err(UnsupportedError::TextProcessing.into()),
        }
    }

    let tokenizers = collect_components(tokenizers)?;
    let dictionaries = collect_components(dictionaries)?;
    let calcers = collect_components(calcers)?;
    let model = TextModel::new(
        tokenizers,
        dictionaries,
        calcers,
        calcer_ids,
        per_feature,
        &per_tokenized,
        options,
    )?;
    Ok((model, cursor.position()))
}

fn store_component<T>(
    ids: &[Guid],
    slots: &mut [Option<T>],
    guid: Guid,
    value: T,
) -> Result<(), Error> {
    let position =
        ids.iter().position(|candidate| *candidate == guid).ok_or(FormatError::MissingField)?;
    let slot = slots.get_mut(position).ok_or(FormatError::MissingField)?;
    if slot.is_some() {
        return Err(FormatError::DuplicateKey.into());
    }
    *slot = Some(value);
    Ok(())
}

fn collect_components<T>(slots: Vec<Option<T>>) -> Result<Vec<T>, Error> {
    slots.into_iter().map(|slot| slot.ok_or_else(|| FormatError::MissingField.into())).collect()
}

fn read_guid_vector(
    buffer: Buffer<'_>,
    table: Table,
    index: usize,
    limit: usize,
) -> Result<Vec<Guid>, Error> {
    let Some(vector) = buffer.vector(table, index, 16)? else {
        return Ok(Vec::new());
    };
    if vector.len() > limit {
        return Err(FormatError::LimitExceeded.into());
    }
    let bytes = buffer.raw_bytes(vector)?;
    let mut guids = Vec::with_capacity(vector.len());
    for chunk in bytes.chunks_exact(16) {
        guids.push(Guid::from_bytes(chunk)?);
    }
    Ok(guids)
}

fn read_adjacency(
    buffer: Buffer<'_>,
    table: Table,
    index: usize,
    limit: usize,
) -> Result<Vec<Vec<usize>>, Error> {
    let Some(vector) = buffer.vector(table, index, 4)? else {
        return Ok(Vec::new());
    };
    if vector.len() > limit {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut lists = Vec::with_capacity(vector.len());
    for position in 0..vector.len() {
        let list = buffer.table_element(vector, position)?;
        let ids = read_indices(buffer, list, 0, limit)?;
        lists.push(ids);
    }
    Ok(lists)
}

fn read_indices(
    buffer: Buffer<'_>,
    table: Table,
    index: usize,
    limit: usize,
) -> Result<Vec<usize>, Error> {
    let Some(vector) = buffer.vector(table, index, 4)? else {
        return Ok(Vec::new());
    };
    if vector.len() > limit {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut values = Vec::with_capacity(vector.len());
    for position in 0..vector.len() {
        let value = buffer.i32_element(vector, position)?;
        values.push(usize::try_from(value).map_err(|_error| FormatError::UnexpectedType)?);
    }
    Ok(values)
}

fn read_tokenizer(cursor: &mut Cursor<'_>) -> Result<(Guid, Tokenizer), Error> {
    check_magic(cursor.take(16)?, TOKENIZER_MAGIC)?;
    let guid = Guid::from_bytes(cursor.take(16)?)?;
    let lowercasing = cursor.u8()? != 0;
    let lemmatizing = cursor.u8()? != 0;
    if lemmatizing {
        return Err(UnsupportedError::TextProcessing.into());
    }
    let number_policy = match cursor.u32()? {
        0 => NumberPolicy::Skip,
        1 => NumberPolicy::Leave,
        2 => NumberPolicy::Replace,
        _ => return Err(UnsupportedError::TextProcessing.into()),
    };
    let number_token = cursor.string()?.to_owned();
    let separator_type = cursor.u32()?;
    if separator_type != 0 {
        return Err(UnsupportedError::TextProcessing.into());
    }
    let delimiter = cursor.string()?.to_owned();
    let split_by_set = cursor.u8()? != 0;
    let skip_empty = cursor.u8()? != 0;
    let token_type_count = cursor.u32()?;
    skip_values(cursor, token_type_count, MAX_TOKEN_TYPES)?;
    let _subtokens_policy = cursor.u32()?;
    let language_count = cursor.u32()?;
    skip_values(cursor, language_count, MAX_TOKEN_TYPES)?;
    let tokenizer = Tokenizer::new(TokenizerOptions {
        lowercasing: if lowercasing { Lowercasing::On } else { Lowercasing::Off },
        number_policy,
        number_token,
        delimiter,
        delimiter_mode: if split_by_set { DelimiterMode::Set } else { DelimiterMode::Single },
        empty_tokens: if skip_empty { EmptyTokens::Skip } else { EmptyTokens::Keep },
    })?;
    Ok((guid, tokenizer))
}

fn skip_values(cursor: &mut Cursor<'_>, count: u32, limit: usize) -> Result<(), Error> {
    let count = usize::try_from(count).map_err(|_error| FormatError::LimitExceeded)?;
    if count > limit {
        return Err(FormatError::LimitExceeded.into());
    }
    for _ in 0..count {
        let _value = cursor.u32()?;
    }
    Ok(())
}

/// How a dictionary is tokenized: whole words or letter n-grams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenLevel {
    Word,
    Letter,
}

/// Whether an end-of-word or end-of-sentence token is appended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Policy {
    Skip,
    Insert,
}

impl Policy {
    const fn is_insert(self) -> bool {
        matches!(self, Self::Insert)
    }
}

/// The validated metadata of one mmap dictionary.
#[derive(Debug, Clone, Copy)]
struct DictionaryOptions {
    dictionary_size: usize,
    token_level: TokenLevel,
    gram_order: usize,
    skip_step: usize,
    end_of_sentence: u32,
    end_of_sentence_policy: Policy,
    end_of_word_policy: Policy,
}

impl DictionaryOptions {
    const fn policies(self, max_buckets: usize) -> DictionaryPolicies {
        DictionaryPolicies {
            end_of_sentence: self.end_of_sentence,
            insert_end_of_sentence: self.end_of_sentence_policy.is_insert(),
            max_buckets,
        }
    }
}

fn read_dictionary(
    cursor: &mut Cursor<'_>,
    limits: &LoadOptions,
) -> Result<(Guid, Dictionary), Error> {
    check_magic(cursor.take(16)?, DICTIONARY_MAGIC)?;
    let guid = Guid::from_bytes(cursor.take(16)?)?;
    check_magic(cursor.take(16)?, MMAP_MAGIC)?;
    let total_length = cursor.u64()?;
    let meta_length = cursor.u64()?;
    let meta =
        cursor.take(usize::try_from(meta_length).map_err(|_error| FormatError::LimitExceeded)?)?;
    let options = read_dictionary_options(meta)?;
    let max_buckets = limits.max_dictionary_buckets();
    let (first, first_seed, first_length) = read_bucket_table(cursor, max_buckets)?;
    let mut expected = 16_u64
        .checked_add(meta_length)
        .and_then(|value| value.checked_add(16))
        .and_then(|value| value.checked_add(first_length))
        .ok_or(FormatError::LimitExceeded)?;
    let dictionary = match options.token_level {
        TokenLevel::Letter => {
            validate_token_ids(&first, options.dictionary_size)?;
            Dictionary::new_letter(
                first,
                first_seed,
                options.gram_order,
                LetterPolicy {
                    insert_end_of_word: options.end_of_word_policy.is_insert(),
                    max_buckets,
                },
            )?
        }
        TokenLevel::Word if options.gram_order == 1 => {
            validate_token_ids(&first, options.dictionary_size)?;
            Dictionary::new_unigram(first, first_seed, options.policies(max_buckets))?
        }
        TokenLevel::Word => {
            let (grams, gram_seed, gram_length) = read_bucket_table(cursor, max_buckets)?;
            expected = expected
                .checked_add(16)
                .and_then(|value| value.checked_add(gram_length))
                .ok_or(FormatError::LimitExceeded)?;
            validate_token_ids(&grams, options.dictionary_size)?;
            Dictionary::new_multigram(
                MultigramTables { tokens: first, token_seed: first_seed, grams, gram_seed },
                options.gram_order,
                options.skip_step,
                options.policies(max_buckets),
            )?
        }
    };
    if total_length != expected {
        return Err(FormatError::UnexpectedType.into());
    }
    Ok((guid, dictionary))
}

fn read_dictionary_options(meta: &[u8]) -> Result<DictionaryOptions, Error> {
    let buffer = Buffer::new(meta);
    let root = buffer.root()?;
    let dictionary_size = buffer.i32_field(root, 0)?.unwrap_or(0_i32);
    let dictionary_size =
        usize::try_from(dictionary_size).map_err(|_error| FormatError::UnexpectedType)?;
    let options = buffer.table_field(root, 1)?.ok_or(FormatError::MissingField)?;
    let token_level = match buffer.u8_field(options, 0)?.unwrap_or(0_u8) {
        0 => TokenLevel::Word,
        1 => TokenLevel::Letter,
        _ => return Err(FormatError::UnexpectedType.into()),
    };
    let gram_order = buffer.i32_field(options, 1)?.unwrap_or(1_i32);
    let gram_order = usize::try_from(gram_order).map_err(|_error| FormatError::UnexpectedType)?;
    let skip_step = buffer.i32_field(options, 2)?.unwrap_or(0_i32);
    let skip_step = usize::try_from(skip_step).map_err(|_error| FormatError::UnexpectedType)?;
    validate_dictionary_options(token_level, gram_order, skip_step)?;
    // The mmap tables store 0-based table indices regardless of `StartTokenId`;
    // only `UnknownTokenId` and `EndOfSentenceTokenId` carry the shift, and they
    // are read from the root below. Read the field so a malformed value is still
    // bounds-checked, but do not apply it.
    let _start_token_id = buffer.i32_field(options, 3)?.unwrap_or(0_i32);
    let end_of_word_policy = match buffer.u8_field(options, 4)?.unwrap_or(1_u8) {
        0 => Policy::Skip,
        1 => Policy::Insert,
        _ => return Err(FormatError::UnexpectedType.into()),
    };
    let end_of_sentence_policy = match buffer.u8_field(options, 5)?.unwrap_or(0_u8) {
        0 => Policy::Skip,
        1 => Policy::Insert,
        _ => return Err(FormatError::UnexpectedType.into()),
    };
    let _unknown = buffer.i32_field(root, 2)?.unwrap_or(0_i32);
    let end_of_sentence = buffer.i32_field(root, 3)?.unwrap_or(0_i32);
    let end_of_sentence =
        u32::try_from(end_of_sentence).map_err(|_error| FormatError::UnexpectedType)?;
    Ok(DictionaryOptions {
        dictionary_size,
        token_level,
        gram_order,
        skip_step,
        end_of_sentence,
        end_of_sentence_policy,
        end_of_word_policy,
    })
}

fn validate_dictionary_options(
    token_level: TokenLevel,
    gram_order: usize,
    skip_step: usize,
) -> Result<(), Error> {
    if gram_order == 0 {
        return Err(FormatError::UnexpectedType.into());
    }
    match token_level {
        TokenLevel::Word => {
            if gram_order > MAX_WORD_GRAM_ORDER {
                return Err(UnsupportedError::TextProcessing.into());
            }
        }
        TokenLevel::Letter => {
            if skip_step != 0 {
                return Err(FormatError::UnexpectedType.into());
            }
        }
    }
    Ok(())
}

type BucketData = (Vec<(u64, u32)>, u64, u64);

fn read_bucket_table(cursor: &mut Cursor<'_>, max_buckets: usize) -> Result<BucketData, Error> {
    let length = cursor.u64()?;
    let seed = cursor.u64()?;
    let bytes =
        cursor.take(usize::try_from(length).map_err(|_error| FormatError::LimitExceeded)?)?;
    if length % 16 != 0 {
        return Err(FormatError::Truncated.into());
    }
    let count = usize::try_from(length / 16).map_err(|_error| FormatError::LimitExceeded)?;
    if count > max_buckets {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut buckets = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(16) {
        let hash = read_u64(chunk.get(0..8).ok_or(FormatError::Truncated)?)?;
        let token_id = read_u32(chunk.get(8..12).ok_or(FormatError::Truncated)?)?;
        buckets.push((hash, token_id));
    }
    Ok((buckets, seed, length))
}

fn validate_token_ids(buckets: &[(u64, u32)], dictionary_size: usize) -> Result<(), Error> {
    if dictionary_size == 0 {
        return Ok(());
    }
    for (hash, token_id) in buckets {
        if *hash == EMPTY_HASH {
            continue;
        }
        let token_id = usize::try_from(*token_id).map_err(|_error| FormatError::UnexpectedType)?;
        if token_id >= dictionary_size {
            return Err(FormatError::UnexpectedType.into());
        }
    }
    Ok(())
}

fn read_calcer(cursor: &mut Cursor<'_>, limits: &LoadOptions) -> Result<(Guid, Calcer), Error> {
    check_magic(cursor.take(16)?, CALCER_MAGIC)?;
    let calcer_type = cursor.u32()?;
    let length = usize::try_from(cursor.u64()?).map_err(|_error| FormatError::LimitExceeded)?;
    let bytes = cursor.take(length)?;
    let buffer = Buffer::new(bytes);
    let root = buffer.root()?;
    let guid =
        Guid::from_bytes(buffer.struct_field(root, 0, 16)?.ok_or(FormatError::MissingField)?)?;
    let active = read_indices(buffer, root, 1, limits.max_calcer_outputs())?
        .into_iter()
        .map(|token_id| u32::try_from(token_id).map_err(|_error| FormatError::UnexpectedType))
        .collect::<Result<Vec<u32>, FormatError>>()?;
    let union_type = buffer.u8_field(root, 2)?.ok_or(FormatError::MissingField)?;
    let parameters = buffer.table_field(root, 3)?.ok_or(FormatError::MissingField)?;
    let calcer = match (calcer_type, union_type) {
        (0, 3) => {
            let num_tokens = buffer.i32_field(parameters, 0)?.unwrap_or(0_i32);
            let num_tokens =
                u32::try_from(num_tokens).map_err(|_error| FormatError::UnexpectedType)?;
            if active.iter().any(|token_id| *token_id >= num_tokens) {
                return Err(FormatError::UnexpectedType.into());
            }
            Calcer::BagOfWords { active }
        }
        (1, 2) => {
            let num_classes = class_count(buffer, parameters)?;
            let class_prior = f64::from(buffer.f32_field(parameters, 1)?.unwrap_or(0.5_f32));
            let token_prior = f64::from(buffer.f32_field(parameters, 2)?.unwrap_or(0.5_f32));
            let num_seen_tokens = buffer.u64_field(parameters, 3)?.unwrap_or(0_u64);
            let class_docs = read_u32_values(buffer, parameters, 4, num_classes)?;
            let class_total_tokens = read_u64_values(buffer, parameters, 5, num_classes)?;
            let frequencies = read_frequencies(cursor, limits)?;
            Calcer::NaiveBayes(NaiveBayes::new(
                active,
                num_classes,
                class_prior,
                token_prior,
                num_seen_tokens,
                class_docs,
                class_total_tokens,
                frequencies,
            )?)
        }
        (2, 1) => {
            let num_classes = class_count(buffer, parameters)?;
            let k = f64::from(buffer.f32_field(parameters, 1)?.unwrap_or(1.5_f32));
            let b = f64::from(buffer.f32_field(parameters, 2)?.unwrap_or(0.75_f32));
            let truncate_border = f64::from(buffer.f32_field(parameters, 3)?.unwrap_or(0.001_f32));
            let total_tokens = buffer.u64_field(parameters, 4)?.unwrap_or(0_u64);
            let class_total_tokens = read_u64_values(buffer, parameters, 5, num_classes)?;
            let frequencies = read_frequencies(cursor, limits)?;
            Calcer::Bm25(Bm25::new(
                active,
                num_classes,
                k,
                b,
                truncate_border,
                total_tokens,
                class_total_tokens,
                frequencies,
            )?)
        }
        _ => return Err(UnsupportedError::TextProcessing.into()),
    };
    Ok((guid, calcer))
}

fn class_count(buffer: Buffer<'_>, parameters: Table) -> Result<u32, Error> {
    let num_classes = buffer.i32_field(parameters, 0)?.unwrap_or(0_i32);
    let num_classes = u32::try_from(num_classes).map_err(|_error| FormatError::UnexpectedType)?;
    if num_classes == 0 {
        return Err(FormatError::UnexpectedType.into());
    }
    Ok(num_classes)
}

fn read_u32_values(
    buffer: Buffer<'_>,
    parameters: Table,
    field: usize,
    expected: u32,
) -> Result<Vec<u32>, Error> {
    let Some(vector) = buffer.vector(parameters, field, 4)? else {
        return Err(FormatError::MissingField.into());
    };
    if vector.len() != usize::try_from(expected).map_err(|_error| FormatError::LimitExceeded)? {
        return Err(FormatError::UnexpectedType.into());
    }
    let mut values = Vec::with_capacity(vector.len());
    for index in 0..vector.len() {
        values.push(
            u32::try_from(buffer.i32_element(vector, index)?)
                .map_err(|_error| FormatError::UnexpectedType)?,
        );
    }
    Ok(values)
}

fn read_u64_values(
    buffer: Buffer<'_>,
    parameters: Table,
    field: usize,
    expected: u32,
) -> Result<Vec<u64>, Error> {
    let Some(vector) = buffer.vector(parameters, field, 8)? else {
        return Err(FormatError::MissingField.into());
    };
    if vector.len() != usize::try_from(expected).map_err(|_error| FormatError::LimitExceeded)? {
        return Err(FormatError::UnexpectedType.into());
    }
    let mut values = Vec::with_capacity(vector.len());
    for index in 0..vector.len() {
        values.push(buffer.u64_element(vector, index)?);
    }
    Ok(values)
}

fn read_frequencies(
    cursor: &mut Cursor<'_>,
    limits: &LoadOptions,
) -> Result<Vec<Vec<(u32, u32)>>, Error> {
    let class_count = cursor.u32()?;
    let class_count = usize::try_from(class_count).map_err(|_error| FormatError::LimitExceeded)?;
    if class_count == 0 || class_count > limits.max_calcer_outputs() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut tables = Vec::with_capacity(class_count);
    let mut total_buckets = 0_usize;
    for _class in 0..class_count {
        let _bucket_mask = cursor.u64()?;
        let filled = cursor.u64()?;
        let _grow_threshold = cursor.u64()?;
        let bucket_count = cursor.u32()?;
        let bucket_count =
            usize::try_from(bucket_count).map_err(|_error| FormatError::LimitExceeded)?;
        if filled > u64::try_from(bucket_count).unwrap_or(u64::MAX) {
            return Err(FormatError::UnexpectedType.into());
        }
        total_buckets =
            total_buckets.checked_add(bucket_count).ok_or(FormatError::LimitExceeded)?;
        if total_buckets > limits.max_calcer_outputs() {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut frequencies = Vec::with_capacity(bucket_count);
        for _bucket in 0..bucket_count {
            let key = cursor.u32()?;
            let value = cursor.u32()?;
            if key != u32::MAX {
                frequencies.push((key, value));
            }
        }
        let empty_marker = cursor.u32()?;
        let _default_value = cursor.u32()?;
        if empty_marker != u32::MAX {
            return Err(FormatError::UnexpectedType.into());
        }
        frequencies.sort_unstable_by_key(|(key, _value)| *key);
        if frequencies.windows(2).any(|pair| match pair {
            [left, right] => left.0 == right.0,
            _ => false,
        }) {
            return Err(FormatError::DuplicateKey.into());
        }
        tables.push(frequencies);
    }
    Ok(tables)
}

fn check_magic(bytes: &[u8], magic: &[u8]) -> Result<(), FormatError> {
    let prefix = bytes.get(0..magic.len()).ok_or(FormatError::Truncated)?;
    if prefix != magic {
        return Err(FormatError::UnexpectedType);
    }
    if bytes.get(magic.len()..).is_none_or(|rest| rest.iter().any(|byte| *byte != 0)) {
        return Err(FormatError::UnexpectedType);
    }
    Ok(())
}

fn read_u32(bytes: &[u8]) -> Result<u32, FormatError> {
    let array: [u8; 4] = bytes.try_into().map_err(|_error| FormatError::Truncated)?;
    Ok(u32::from_le_bytes(array))
}

fn read_u64(bytes: &[u8]) -> Result<u64, FormatError> {
    let array: [u8; 8] = bytes.try_into().map_err(|_error| FormatError::Truncated)?;
    Ok(u64::from_le_bytes(array))
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "in tests a panic is a failed test")]

    use super::{Cursor, PART_ID, TokenLevel, read_tokenizer, validate_dictionary_options};
    use crate::error::{Error, FormatError, UnsupportedError};
    use crate::limits::LoadOptions;
    use crate::text::{Guid, MAX_WORD_GRAM_ORDER};

    fn read(bytes: &[u8]) -> Result<(crate::text::TextModel, usize), Error> {
        super::read(bytes, &LoadOptions::default())
    }

    /// One `TokenizerV1` component: magic, zero guid, options, no token types.
    #[derive(Clone, Copy)]
    struct Options {
        lowercasing: u8,
        lemmatizing: u8,
        policy: u32,
        separator: u32,
        delimiter: &'static str,
    }

    const DEFAULT: Options =
        Options { lowercasing: 0, lemmatizing: 0, policy: 0, separator: 0, delimiter: "," };

    fn tokenizer(options: Options) -> Vec<u8> {
        let mut bytes = b"TokenizerV1\0\0\0\0\0".to_vec();
        bytes.extend_from_slice(&[0_u8; 16]);
        bytes.push(options.lowercasing);
        bytes.push(options.lemmatizing);
        bytes.extend_from_slice(&options.policy.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&options.separator.to_le_bytes());
        let length = u32::try_from(options.delimiter.len()).expect("delimiter fits u32");
        bytes.extend_from_slice(&length.to_le_bytes());
        bytes.extend_from_slice(options.delimiter.as_bytes());
        bytes.push(0);
        bytes.push(0);
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes
    }

    #[test]
    fn a_part_with_the_wrong_identifier_is_unsupported() {
        assert!(matches!(
            read(&[0_u8; 16]),
            Err(Error::Unsupported(UnsupportedError::TextProcessing))
        ));
    }

    #[test]
    fn a_part_that_ends_before_its_header_is_a_format_error() {
        assert!(matches!(read(&[]), Err(Error::Format(FormatError::Truncated))));
        let mut bytes = PART_ID.to_vec();
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::Truncated))));
    }

    #[test]
    fn a_header_length_beyond_the_part_is_rejected() {
        let mut bytes = PART_ID.to_vec();
        bytes.extend_from_slice(&1_000_u64.to_le_bytes());
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::LimitExceeded))));
    }

    #[test]
    fn a_tokenizer_with_the_wrong_magic_is_rejected() {
        assert!(matches!(
            read_tokenizer(&mut Cursor::new(b"NotATokenizer!!!")),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
        assert!(matches!(
            read_tokenizer(&mut Cursor::new(b"TokenizerV1\0\0\0\0\x01")),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn unsupported_tokenizer_variants_are_typed_errors() {
        let lemmatizing = tokenizer(Options { lemmatizing: 1, ..DEFAULT });
        assert!(matches!(
            read_tokenizer(&mut Cursor::new(&lemmatizing)),
            Err(Error::Unsupported(UnsupportedError::TextProcessing))
        ));
        let policy = tokenizer(Options { policy: 9, ..DEFAULT });
        assert!(matches!(
            read_tokenizer(&mut Cursor::new(&policy)),
            Err(Error::Unsupported(UnsupportedError::TextProcessing))
        ));
        let separator = tokenizer(Options { separator: 1, ..DEFAULT });
        assert!(matches!(
            read_tokenizer(&mut Cursor::new(&separator)),
            Err(Error::Unsupported(UnsupportedError::TextProcessing))
        ));
        let empty = tokenizer(Options { delimiter: "", ..DEFAULT });
        assert!(matches!(
            read_tokenizer(&mut Cursor::new(&empty)),
            Err(Error::Unsupported(UnsupportedError::TextProcessing))
        ));
    }

    #[test]
    fn dictionary_options_accept_word_one_to_five_and_any_letter_order() {
        assert_eq!(MAX_WORD_GRAM_ORDER, 5);
        for order in 1..=MAX_WORD_GRAM_ORDER {
            assert!(
                matches!(validate_dictionary_options(TokenLevel::Word, order, 0), Ok(())),
                "word gram order {order} must be accepted"
            );
        }
        assert!(matches!(
            validate_dictionary_options(TokenLevel::Word, MAX_WORD_GRAM_ORDER + 1, 0),
            Err(Error::Unsupported(UnsupportedError::TextProcessing))
        ));
        assert!(matches!(
            validate_dictionary_options(TokenLevel::Word, 0, 0),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
        assert!(
            matches!(validate_dictionary_options(TokenLevel::Letter, 7, 0), Ok(())),
            "a letter dictionary has no gram-order cap"
        );
        assert!(matches!(
            validate_dictionary_options(TokenLevel::Letter, 2, 1),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn a_tokenizer_round_trips_its_options() {
        let bytes = tokenizer(Options { lowercasing: 1, ..DEFAULT });
        let (guid, tokenizer) =
            read_tokenizer(&mut Cursor::new(&bytes)).expect("the tokenizer is valid");
        assert_eq!(guid, Guid::from_bytes(&[0_u8; 16]).expect("the guid is valid"));
        let mut tokens = Vec::new();
        tokenizer.tokenize("A,b", &mut tokens);
        let tokens: Vec<&str> = tokens.iter().map(AsRef::as_ref).collect();
        assert_eq!(tokens, ["a", "b"]);
    }
}
