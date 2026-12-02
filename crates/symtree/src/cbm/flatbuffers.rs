//! A minimal, bounded `FlatBuffers` reader for the CatBoost model core.
//!
//! The schema is not generated: `build.rs` is forbidden and the crate has no
//! dependencies. This module implements only the primitives the model reader
//! needs (tables, vtables, strings, vectors and scalars), with a bounds check
//! on every read. An out-of-range offset is a typed error, never a panic.

use crate::error::FormatError;

/// A bounds-checked view over one `FlatBuffers` buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Buffer<'bytes> {
    bytes: &'bytes [u8],
}

/// One table inside a [`Buffer`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Table {
    position: usize,
    vtable: usize,
    vtable_size: u16,
    object_size: u16,
}

/// One vector inside a [`Buffer`]. Elements are addressed by index only.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Vector {
    start: usize,
    length: usize,
    element_size: usize,
}

impl<'bytes> Buffer<'bytes> {
    #[must_use]
    pub(crate) const fn new(bytes: &'bytes [u8]) -> Self {
        Self { bytes }
    }

    /// Read the root table. The root offset is a `uoffset` at byte zero.
    pub(crate) fn root(self) -> Result<Table, FormatError> {
        let offset = usize::try_from(self.read_u32(0)?).map_err(|_error| FormatError::Truncated)?;
        self.table(offset)
    }

    /// Read a table at an absolute buffer position.
    pub(crate) fn table(self, position: usize) -> Result<Table, FormatError> {
        let soffset = self.read_i32(position)?;
        let position_signed = isize::try_from(position).map_err(|_error| FormatError::Truncated)?;
        let offset = isize::try_from(soffset).map_err(|_error| FormatError::Truncated)?;
        let vtable_signed = position_signed.checked_sub(offset).ok_or(FormatError::Truncated)?;
        let vtable = usize::try_from(vtable_signed).map_err(|_error| FormatError::Truncated)?;
        let vtable_size = self.read_u16(vtable)?;
        if vtable_size < 4 || vtable_size % 2 != 0 {
            return Err(FormatError::Truncated);
        }
        let object_size = self.read_u16(vtable.checked_add(2).ok_or(FormatError::Truncated)?)?;
        if object_size < 4 {
            return Err(FormatError::Truncated);
        }
        self.check_range(vtable, usize::from(vtable_size))?;
        self.check_range(position, usize::from(object_size))?;
        Ok(Table { position, vtable, vtable_size, object_size })
    }

    /// Resolve a table field to its value position, or `None` when absent.
    fn field(self, table: Table, index: usize) -> Result<Option<usize>, FormatError> {
        let count = usize::from(table.vtable_size.saturating_sub(4)) / 2;
        if index >= count {
            return Ok(None);
        }
        let entry = 4_usize
            .checked_add(index.checked_mul(2).ok_or(FormatError::Truncated)?)
            .ok_or(FormatError::Truncated)?;
        let entry_position = table.vtable.checked_add(entry).ok_or(FormatError::Truncated)?;
        let offset = usize::from(self.read_u16(entry_position)?);
        if offset == 0 {
            return Ok(None);
        }
        // The first four bytes of a table are its own soffset; a field cannot live there.
        if offset < 4 || offset >= usize::from(table.object_size) {
            return Err(FormatError::Truncated);
        }
        let position = table.position.checked_add(offset).ok_or(FormatError::Truncated)?;
        self.check_range(position, 1)?;
        Ok(Some(position))
    }

    /// Resolve a `uoffset` at `position` to an absolute target.
    fn target(self, position: usize) -> Result<usize, FormatError> {
        let offset =
            usize::try_from(self.read_u32(position)?).map_err(|_error| FormatError::Truncated)?;
        position.checked_add(offset).ok_or(FormatError::Truncated)
    }

    /// Read a string field. The string must be UTF-8 and NUL-terminated.
    pub(crate) fn string(
        self,
        table: Table,
        index: usize,
    ) -> Result<Option<&'bytes str>, FormatError> {
        let Some(position) = self.field(table, index)? else {
            return Ok(None);
        };
        let target = self.target(position)?;
        let length =
            usize::try_from(self.read_u32(target)?).map_err(|_error| FormatError::Truncated)?;
        let start = target.checked_add(4).ok_or(FormatError::Truncated)?;
        let data = self.range(start, length)?;
        let terminator = start.checked_add(length).ok_or(FormatError::Truncated)?;
        if self.read_u8(terminator)? != 0 {
            return Err(FormatError::Truncated);
        }
        std::str::from_utf8(data).map(Some).map_err(|_utf8_error| FormatError::UnexpectedType)
    }

    /// Read an inline struct field of `size` bytes, without a `uoffset`.
    pub(crate) fn struct_field(
        self,
        table: Table,
        index: usize,
        size: usize,
    ) -> Result<Option<&'bytes [u8]>, FormatError> {
        let Some(position) = self.field(table, index)? else {
            return Ok(None);
        };
        self.range(position, size).map(Some)
    }

    /// Read a table field.
    pub(crate) fn table_field(
        self,
        table: Table,
        index: usize,
    ) -> Result<Option<Table>, FormatError> {
        let Some(position) = self.field(table, index)? else {
            return Ok(None);
        };
        let target = self.target(position)?;
        self.table(target).map(Some)
    }

    /// Read a vector field. `element_size` is the encoded element size.
    pub(crate) fn vector(
        self,
        table: Table,
        index: usize,
        element_size: usize,
    ) -> Result<Option<Vector>, FormatError> {
        let Some(position) = self.field(table, index)? else {
            return Ok(None);
        };
        let target = self.target(position)?;
        let length =
            usize::try_from(self.read_u32(target)?).map_err(|_error| FormatError::Truncated)?;
        let byte_length = length.checked_mul(element_size).ok_or(FormatError::LimitExceeded)?;
        let start = target.checked_add(4).ok_or(FormatError::Truncated)?;
        self.check_range(start, byte_length)?;
        Ok(Some(Vector { start, length, element_size }))
    }

    /// Read an `i32` field.
    pub(crate) fn i32_field(self, table: Table, index: usize) -> Result<Option<i32>, FormatError> {
        self.field(table, index)?.map_or(Ok(None), |position| self.read_i32(position).map(Some))
    }

    /// Read a `u8` field.
    pub(crate) fn u8_field(self, table: Table, index: usize) -> Result<Option<u8>, FormatError> {
        self.field(table, index)?.map_or(Ok(None), |position| self.read_u8(position).map(Some))
    }

    /// Read an `f32` field.
    pub(crate) fn f32_field(self, table: Table, index: usize) -> Result<Option<f32>, FormatError> {
        self.field(table, index)?.map_or(Ok(None), |position| self.read_f32(position).map(Some))
    }

    /// Read an `f64` field.
    pub(crate) fn f64_field(self, table: Table, index: usize) -> Result<Option<f64>, FormatError> {
        self.field(table, index)?.map_or(Ok(None), |position| self.read_f64(position).map(Some))
    }

    /// Read a `u64` field.
    pub(crate) fn u64_field(self, table: Table, index: usize) -> Result<Option<u64>, FormatError> {
        self.field(table, index)?.map_or(Ok(None), |position| self.read_u64(position).map(Some))
    }

    /// Read the `i32` at a vector element.
    pub(crate) fn i32_element(self, vector: Vector, index: usize) -> Result<i32, FormatError> {
        let position = vector.element(index)?;
        self.read_i32(position)
    }

    /// Read the `f32` at a vector element.
    pub(crate) fn f32_element(self, vector: Vector, index: usize) -> Result<f32, FormatError> {
        let position = vector.element(index)?;
        self.read_f32(position)
    }

    /// Read the `f64` at a vector element.
    pub(crate) fn f64_element(self, vector: Vector, index: usize) -> Result<f64, FormatError> {
        let position = vector.element(index)?;
        self.read_f64(position)
    }

    /// Read the `u64` at a vector element.
    pub(crate) fn u64_element(self, vector: Vector, index: usize) -> Result<u64, FormatError> {
        let position = vector.element(index)?;
        self.read_u64(position)
    }

    /// Read the table at a vector element.
    pub(crate) fn table_element(self, vector: Vector, index: usize) -> Result<Table, FormatError> {
        let position = vector.element(index)?;
        let target = self.target(position)?;
        self.table(target)
    }

    /// Read the string at a vector element.
    pub(crate) fn string_element(
        self,
        vector: Vector,
        index: usize,
    ) -> Result<&'bytes str, FormatError> {
        let position = vector.element(index)?;
        let target = self.target(position)?;
        let length =
            usize::try_from(self.read_u32(target)?).map_err(|_error| FormatError::Truncated)?;
        let start = target.checked_add(4).ok_or(FormatError::Truncated)?;
        let data = self.range(start, length)?;
        let terminator = start.checked_add(length).ok_or(FormatError::Truncated)?;
        if self.read_u8(terminator)? != 0 {
            return Err(FormatError::Truncated);
        }
        std::str::from_utf8(data).map_err(|_utf8_error| FormatError::UnexpectedType)
    }

    /// Read a field of a struct vector element.
    pub(crate) fn struct_i32(
        self,
        vector: Vector,
        index: usize,
        offset: usize,
    ) -> Result<i32, FormatError> {
        let position = vector.element(index)?.checked_add(offset).ok_or(FormatError::Truncated)?;
        self.read_i32(position)
    }

    /// Read an `f32` field of a struct vector element.
    pub(crate) fn struct_f32(
        self,
        vector: Vector,
        index: usize,
        offset: usize,
    ) -> Result<f32, FormatError> {
        let position = vector.element(index)?.checked_add(offset).ok_or(FormatError::Truncated)?;
        self.read_f32(position)
    }

    /// The raw bytes behind a vector of scalars.
    pub(crate) fn raw_bytes(self, vector: Vector) -> Result<&'bytes [u8], FormatError> {
        let length =
            vector.len().checked_mul(vector.element_size).ok_or(FormatError::LimitExceeded)?;
        self.range(vector.start, length)
    }

    fn check_range(self, position: usize, length: usize) -> Result<(), FormatError> {
        self.range(position, length).map(|_bytes| ())
    }

    fn range(self, position: usize, length: usize) -> Result<&'bytes [u8], FormatError> {
        let end = position.checked_add(length).ok_or(FormatError::Truncated)?;
        self.bytes.get(position..end).ok_or(FormatError::Truncated)
    }

    fn read_array<const N: usize>(self, position: usize) -> Result<[u8; N], FormatError> {
        let slice = self.range(position, N)?;
        slice.try_into().map_err(|_slice_error| FormatError::Truncated)
    }

    fn read_u8(self, position: usize) -> Result<u8, FormatError> {
        let bytes = self.read_array::<1>(position)?;
        Ok(bytes[0])
    }

    fn read_u16(self, position: usize) -> Result<u16, FormatError> {
        let bytes = self.read_array::<2>(position)?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn read_u32(self, position: usize) -> Result<u32, FormatError> {
        let bytes = self.read_array::<4>(position)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_i32(self, position: usize) -> Result<i32, FormatError> {
        let bytes = self.read_array::<4>(position)?;
        Ok(i32::from_le_bytes(bytes))
    }

    fn read_f32(self, position: usize) -> Result<f32, FormatError> {
        let bytes = self.read_array::<4>(position)?;
        Ok(f32::from_le_bytes(bytes))
    }

    fn read_f64(self, position: usize) -> Result<f64, FormatError> {
        let bytes = self.read_array::<8>(position)?;
        Ok(f64::from_le_bytes(bytes))
    }

    fn read_u64(self, position: usize) -> Result<u64, FormatError> {
        let bytes = self.read_array::<8>(position)?;
        Ok(u64::from_le_bytes(bytes))
    }
}

impl Table {
    /// Absolute position of the vtable, used by tests that blank an optional field.
    #[cfg(test)]
    pub(crate) const fn vtable(self) -> usize {
        self.vtable
    }
}

impl Vector {
    /// Number of elements, already checked against the buffer length.
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        self.length
    }

    /// Absolute position of the first element, used by tests that mutate a
    /// corpus fixture to reach an error path.
    #[cfg(test)]
    pub(crate) const fn start(self) -> usize {
        self.start
    }

    fn element(self, index: usize) -> Result<usize, FormatError> {
        if index >= self.length {
            return Err(FormatError::Truncated);
        }
        let offset = index.checked_mul(self.element_size).ok_or(FormatError::Truncated)?;
        self.start.checked_add(offset).ok_or(FormatError::Truncated)
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "in tests a panic is a failed test"
    )]

    use super::Buffer;
    use crate::error::FormatError;

    /// A root table with one field: a `uoffset` at byte 20.
    const ONE_FIELD: [u8; 24] = [
        16, 0, 0, 0, // root table at 16
        6, 0, 8, 0, 4, 0, // vtable: size 6, object 8, field 0 at 4
        0, 0, 0, 0, 0, 0, // padding so the table starts at 16
        12, 0, 0, 0, // table soffset: 16 - 12 = 4
        42, 0, 0, 0, // field 0: i32 42
    ];

    #[test]
    fn reads_a_root_and_a_scalar_field() {
        let buffer = Buffer::new(&ONE_FIELD);
        let root = buffer.root().expect("root is valid");
        assert_eq!(buffer.i32_field(root, 0).expect("field is readable"), Some(42));
        assert_eq!(buffer.i32_field(root, 1).expect("absent field"), None);
    }

    #[test]
    fn reads_a_string_field() {
        let mut bytes = ONE_FIELD.to_vec();
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(b"hi\0");
        let field = 20_usize;
        bytes
            .get_mut(field..field + 4)
            .expect("field is in range")
            .copy_from_slice(&4_u32.to_le_bytes());
        let buffer = Buffer::new(&bytes);
        let root = buffer.root().expect("root is valid");
        assert_eq!(buffer.string(root, 0).expect("string is readable"), Some("hi"));
    }

    #[test]
    fn reads_an_i32_vector() {
        let mut bytes = ONE_FIELD.to_vec();
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&7_i32.to_le_bytes());
        bytes.extend_from_slice(&9_i32.to_le_bytes());
        let field = 20_usize;
        bytes
            .get_mut(field..field + 4)
            .expect("field is in range")
            .copy_from_slice(&4_u32.to_le_bytes());
        let buffer = Buffer::new(&bytes);
        let root = buffer.root().expect("root is valid");
        let vector =
            buffer.vector(root, 0, 4).expect("vector is readable").expect("vector is present");
        assert_eq!(vector.len(), 2);
        assert_eq!(buffer.i32_element(vector, 0).expect("first element"), 7);
        assert_eq!(buffer.i32_element(vector, 1).expect("second element"), 9);
        assert!(matches!(buffer.i32_element(vector, 2), Err(FormatError::Truncated)));
    }

    #[test]
    fn rejects_a_field_offset_inside_the_table_soffset() {
        let mut bytes = ONE_FIELD;
        // The vtable entry for field 0 lives at 8..10 and holds the offset from the table.
        bytes
            .get_mut(8_usize..10_usize)
            .expect("field entry is in range")
            .copy_from_slice(&1_u16.to_le_bytes());
        let buffer = Buffer::new(&bytes);
        let root = buffer.root().expect("root is valid");
        assert!(matches!(buffer.i32_field(root, 0), Err(FormatError::Truncated)));
    }

    #[test]
    fn rejects_a_buffer_that_ends_before_the_root() {
        let buffer = Buffer::new(&[0_u8; 3]);
        assert!(matches!(buffer.root(), Err(FormatError::Truncated)));
    }

    #[test]
    fn rejects_an_offset_past_the_buffer() {
        let mut bytes = ONE_FIELD;
        bytes.get_mut(16..20).expect("soffset is in range").copy_from_slice(&1_i32.to_le_bytes());
        let buffer = Buffer::new(&bytes);
        assert!(matches!(buffer.root(), Err(FormatError::Truncated)));
    }

    #[test]
    fn rejects_a_vector_length_that_does_not_fit() {
        let mut bytes = ONE_FIELD.to_vec();
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        let field = 20_usize;
        bytes
            .get_mut(field..field + 4)
            .expect("field is in range")
            .copy_from_slice(&4_u32.to_le_bytes());
        let buffer = Buffer::new(&bytes);
        let root = buffer.root().expect("root is valid");
        assert!(matches!(
            buffer.vector(root, 0, 4),
            Err(FormatError::Truncated | FormatError::LimitExceeded)
        ));
    }

    #[test]
    fn rejects_invalid_utf8_in_a_string() {
        let mut bytes = ONE_FIELD.to_vec();
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.push(0xFF);
        bytes.push(0);
        let field = 20_usize;
        bytes
            .get_mut(field..field + 4)
            .expect("field is in range")
            .copy_from_slice(&4_u32.to_le_bytes());
        let buffer = Buffer::new(&bytes);
        let root = buffer.root().expect("root is valid");
        assert!(matches!(buffer.string(root, 0), Err(FormatError::UnexpectedType)));
    }
}
