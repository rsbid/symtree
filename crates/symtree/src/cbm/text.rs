//! Reader for the `text_process_v2` model part.
//!
//! The part is a header followed by self-describing tokenizer, dictionary and
//! calcer components. Every component starts with a magic string and a GUID,
//! so a part is parsed by walking it in order; the terminator ends the part and
//! the caller resumes at the next model part.

use super::flatbuffers::{Buffer, Table};
use crate::error::{Error, FormatError, UnsupportedError};
use crate::limits::{
    MAX_CALCER_OUTPUTS, MAX_DICTIONARY_BUCKETS, MAX_TEXT_CALCERS, MAX_TEXT_FEATURES,
};
use crate::text::{
    Calcer, DelimiterMode, Dictionary, EmptyTokens, Guid, Lowercasing, NumberPolicy, TextModel,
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
pub(crate) fn read(bytes: &[u8]) -> Result<(TextModel, usize), Error> {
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

    let tokenizer_ids = read_guid_vector(header, root, 0, MAX_TEXT_FEATURES)?;
    let dictionary_ids = read_guid_vector(header, root, 1, MAX_TEXT_FEATURES)?;
    let calcer_ids = read_guid_vector(header, root, 2, MAX_TEXT_CALCERS)?;
    let per_feature = read_adjacency(header, root, 3, MAX_TEXT_FEATURES)?;
    let per_tokenized = read_adjacency(header, root, 4, MAX_TEXT_FEATURES)?;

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
                let (component_guid, dictionary) = read_dictionary(&mut cursor)?;
                if component_guid != guid {
                    return Err(FormatError::MissingField.into());
                }
                store_component(&dictionary_ids, &mut dictionaries, guid, dictionary)?;
            }
            2 => {
                let (component_guid, calcer) = read_calcer(&mut cursor)?;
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
    let model =
        TextModel::new(tokenizers, dictionaries, calcers, calcer_ids, per_feature, &per_tokenized)?;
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

fn read_dictionary(cursor: &mut Cursor<'_>) -> Result<(Guid, Dictionary), Error> {
    check_magic(cursor.take(16)?, DICTIONARY_MAGIC)?;
    let guid = Guid::from_bytes(cursor.take(16)?)?;
    check_magic(cursor.take(16)?, MMAP_MAGIC)?;
    let total_length = cursor.u64()?;
    let meta_length = cursor.u64()?;
    let meta =
        cursor.take(usize::try_from(meta_length).map_err(|_error| FormatError::LimitExceeded)?)?;
    let bucket_length = cursor.u64()?;
    let seed = cursor.u64()?;
    let bucket_bytes = cursor
        .take(usize::try_from(bucket_length).map_err(|_error| FormatError::LimitExceeded)?)?;
    let expected = 16_u64
        .checked_add(meta_length)
        .and_then(|value| value.checked_add(16))
        .and_then(|value| value.checked_add(bucket_length))
        .ok_or(FormatError::LimitExceeded)?;
    if total_length != expected {
        return Err(FormatError::UnexpectedType.into());
    }
    let buffer = Buffer::new(meta);
    let root = buffer.root()?;
    let dictionary_size = buffer.i32_field(root, 0)?.unwrap_or(0_i32);
    let dictionary_size =
        usize::try_from(dictionary_size).map_err(|_error| FormatError::UnexpectedType)?;
    let options = buffer.table_field(root, 1)?.ok_or(FormatError::MissingField)?;
    let token_level = buffer.u8_field(options, 0)?.unwrap_or(0_u8);
    let gram_order = buffer.i32_field(options, 1)?.unwrap_or(1_i32);
    if token_level != 0 || gram_order != 1_i32 {
        return Err(UnsupportedError::TextProcessing.into());
    }
    let _unknown = buffer.i32_field(root, 2)?.unwrap_or(0_i32);
    let end_of_sentence = buffer.i32_field(root, 3)?.unwrap_or(0_i32);
    let end_of_sentence =
        u32::try_from(end_of_sentence).map_err(|_error| FormatError::UnexpectedType)?;
    let end_policy = buffer.u8_field(options, 5)?.unwrap_or(0_u8);
    if end_policy > 1 {
        return Err(FormatError::UnexpectedType.into());
    }
    let insert_end_of_sentence = end_policy == 1;
    if bucket_length % 16 != 0 {
        return Err(FormatError::Truncated.into());
    }
    let bucket_count =
        usize::try_from(bucket_length / 16).map_err(|_error| FormatError::LimitExceeded)?;
    if bucket_count > MAX_DICTIONARY_BUCKETS {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut buckets = Vec::with_capacity(bucket_count);
    for chunk in bucket_bytes.chunks_exact(16) {
        let hash = read_u64(chunk.get(0..8).ok_or(FormatError::Truncated)?)?;
        let token_id = read_u32(chunk.get(8..12).ok_or(FormatError::Truncated)?)?;
        if hash != EMPTY_HASH && dictionary_size != 0 {
            let token_id =
                usize::try_from(token_id).map_err(|_error| FormatError::UnexpectedType)?;
            if token_id >= dictionary_size {
                return Err(FormatError::UnexpectedType.into());
            }
        }
        buckets.push((hash, token_id));
    }
    let dictionary = Dictionary::new(buckets, seed, end_of_sentence, insert_end_of_sentence)?;
    Ok((guid, dictionary))
}

fn read_calcer(cursor: &mut Cursor<'_>) -> Result<(Guid, Calcer), Error> {
    check_magic(cursor.take(16)?, CALCER_MAGIC)?;
    let calcer_type = cursor.u32()?;
    let length = usize::try_from(cursor.u64()?).map_err(|_error| FormatError::LimitExceeded)?;
    let bytes = cursor.take(length)?;
    let buffer = Buffer::new(bytes);
    let root = buffer.root()?;
    let guid =
        Guid::from_bytes(buffer.struct_field(root, 0, 16)?.ok_or(FormatError::MissingField)?)?;
    let active = read_indices(buffer, root, 1, MAX_CALCER_OUTPUTS)?
        .into_iter()
        .map(|token_id| u32::try_from(token_id).map_err(|_error| FormatError::UnexpectedType))
        .collect::<Result<Vec<u32>, FormatError>>()?;
    let union_type = buffer.u8_field(root, 2)?.ok_or(FormatError::MissingField)?;
    let parameters = buffer.table_field(root, 3)?.ok_or(FormatError::MissingField)?;
    if calcer_type != 0 || union_type != 3 {
        return Err(UnsupportedError::TextProcessing.into());
    }
    let num_tokens = buffer.i32_field(parameters, 0)?.unwrap_or(0_i32);
    let num_tokens = u32::try_from(num_tokens).map_err(|_error| FormatError::UnexpectedType)?;
    if active.iter().any(|token_id| *token_id >= num_tokens) {
        return Err(FormatError::UnexpectedType.into());
    }
    Ok((guid, Calcer::BagOfWords { active }))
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
