//! CatBoost's category hash and the CTR combination hash.
//!
//! CatBoost does not use a mainstream hash build: `CalcCatFeatureHash` is the low
//! 32 bits of **`CityHash` version 1**, not the mainline `CityHash`, and a category
//! combination is folded with a fixed multiplier. Both functions are part of the
//! prediction contract: a different function, seed or separator moves every CTR
//! lookup and changes the number the model produces.
//!
//! The implementation follows `CityHash` 1.0 as vendored by CatBoost and is pinned
//! by the reference values in the tests below.

#![expect(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::default_numeric_fallback,
    reason = "the names and literal widths follow the vendored CityHash reference so it can be audited line by line"
)]

/// The multiplier CatBoost uses to fold one projection element into the hash.
const MAGIC_MULT: u64 = 0x4906_ba49_4954_cb65;

// Primes between 2^63 and 2^64, named as in the reference implementation.
const K0: u64 = 0xc3a5_c85c_97cb_3127;
const K1: u64 = 0xb492_b66f_be98_f273;
const K2: u64 = 0x9ae1_6a3b_2f90_404f;
const K3: u64 = 0xc949_d7c7_509e_6557;

/// `Hash128to64` from the reference header: Murmur-inspired folding.
const fn hash_128_to_64(low: u64, high: u64) -> u64 {
    const K_MUL: u64 = 0x9ddf_ea08_eb38_2d69;
    let mut a = (low ^ high).wrapping_mul(K_MUL);
    a ^= a >> 47;
    let mut b = (high ^ a).wrapping_mul(K_MUL);
    b ^= b >> 47;
    b.wrapping_mul(K_MUL)
}

const fn rotate(value: u64, shift: u32) -> u64 {
    if shift == 0 { value } else { value.rotate_right(shift) }
}

const fn shift_mix(value: u64) -> u64 {
    value ^ (value >> 47)
}

const fn hash_len_16(u: u64, v: u64) -> u64 {
    hash_128_to_64(u, v)
}

/// Load eight little-endian bytes at `offset`.
///
/// Every call site derives `offset` from the slice length, so the range is
/// inside the slice; the `expect` reason documents that the fallback is
/// unreachable rather than a silent default.
#[expect(
    clippy::indexing_slicing,
    reason = "every offset is derived from the slice length and stays inside the slice"
)]
fn load64(bytes: &[u8], offset: usize) -> u64 {
    let mut array = [0_u8; 8];
    array.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(array)
}

/// Load four little-endian bytes at `offset`.
#[expect(
    clippy::indexing_slicing,
    reason = "every offset is derived from the slice length and stays inside the slice"
)]
fn load32(bytes: &[u8], offset: usize) -> u32 {
    let mut array = [0_u8; 4];
    array.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(array)
}

#[expect(clippy::as_conversions, reason = "a slice length fits u64 on every target Rust supports")]
const fn length_u64(length: usize) -> u64 {
    length as u64
}

#[expect(
    clippy::indexing_slicing,
    reason = "the caller passes a slice of exactly the asserted length"
)]
fn hash_len_0_to_16(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len > 8 {
        let a = load64(bytes, 0);
        let b = load64(bytes, len - 8);
        return hash_len_16(a, rotate(b.wrapping_add(length_u64(len)), u32_len(len))) ^ b;
    }
    if len >= 4 {
        let a = load32(bytes, 0);
        return hash_len_16(
            length_u64(len).wrapping_add(u64::from(a) << 3),
            u64::from(load32(bytes, len - 4)),
        );
    }
    if len > 0 {
        let a = u32::from(bytes[0]);
        let b = u32::from(bytes[len >> 1]);
        let c = u32::from(bytes[len - 1]);
        let y = a + (b << 8);
        let z = length_u32(len) + (c << 2);
        return shift_mix(u64::from(y).wrapping_mul(K2) ^ u64::from(z).wrapping_mul(K3))
            .wrapping_mul(K2);
    }
    K2
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "a CityHash rotation depends only on the low bits of a small length"
)]
const fn u32_len(length: usize) -> u32 {
    length as u32
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the short-string branch is only reached with a length below sixteen"
)]
const fn length_u32(length: usize) -> u32 {
    length as u32
}

fn hash_len_17_to_32(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let a = load64(bytes, 0).wrapping_mul(K1);
    let b = load64(bytes, 8);
    let c = load64(bytes, len - 8).wrapping_mul(K2);
    let d = load64(bytes, len - 16).wrapping_mul(K0);
    hash_len_16(
        rotate(a.wrapping_sub(b), 43).wrapping_add(rotate(c, 30)).wrapping_add(d),
        a.wrapping_add(rotate(b ^ K3, 20)).wrapping_sub(c).wrapping_add(length_u64(len)),
    )
}

/// The 16-byte weak hash for 32 bytes and two seeds.
#[expect(
    clippy::too_many_arguments,
    reason = "the signature mirrors the reference helper, which takes the four words and two seeds"
)]
const fn weak_len_32_with_seeds(w: u64, x: u64, y: u64, z: u64, a: u64, b: u64) -> (u64, u64) {
    let a = a.wrapping_add(w);
    let b = rotate(b.wrapping_add(a).wrapping_add(z), 21);
    let c = a;
    let a = a.wrapping_add(x).wrapping_add(y);
    let b = b.wrapping_add(rotate(a, 44));
    (a.wrapping_add(z), b.wrapping_add(c))
}

fn weak_len_32(bytes: &[u8], offset: usize, a: u64, b: u64) -> (u64, u64) {
    weak_len_32_with_seeds(
        load64(bytes, offset),
        load64(bytes, offset + 8),
        load64(bytes, offset + 16),
        load64(bytes, offset + 24),
        a,
        b,
    )
}

fn hash_len_33_to_64(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let z = load64(bytes, 24);
    let mut a = load64(bytes, 0)
        .wrapping_add(length_u64(len).wrapping_add(load64(bytes, len - 16)).wrapping_mul(K0));
    let mut b = rotate(a.wrapping_add(z), 52);
    let mut c = rotate(a, 37);
    a = a.wrapping_add(load64(bytes, 8));
    c = c.wrapping_add(rotate(a, 7));
    a = a.wrapping_add(load64(bytes, 16));
    let vf = a.wrapping_add(z);
    let vs = b.wrapping_add(rotate(a, 31)).wrapping_add(c);
    a = load64(bytes, 16).wrapping_add(load64(bytes, len - 32));
    let tail_z = load64(bytes, len - 8);
    b = rotate(a.wrapping_add(tail_z), 52);
    c = rotate(a, 37);
    a = a.wrapping_add(load64(bytes, len - 24));
    c = c.wrapping_add(rotate(a, 7));
    a = a.wrapping_add(load64(bytes, len - 16));
    let wf = a.wrapping_add(tail_z);
    let ws = b.wrapping_add(rotate(a, 31)).wrapping_add(c);
    let r = shift_mix(
        vf.wrapping_add(ws).wrapping_mul(K2).wrapping_add(wf.wrapping_add(vs).wrapping_mul(K0)),
    );
    shift_mix(r.wrapping_mul(K0).wrapping_add(vs)).wrapping_mul(K2)
}

/// `CityHash` version 1, the function CatBoost's `CalcCatFeatureHash` uses.
fn city_hash_64(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len <= 32 {
        return if len <= 16 { hash_len_0_to_16(bytes) } else { hash_len_17_to_32(bytes) };
    }
    if len <= 64 {
        return hash_len_33_to_64(bytes);
    }

    let mut x = load64(bytes, 0);
    let mut y = load64(bytes, len - 16) ^ K1;
    let mut z = load64(bytes, len - 56) ^ K0;
    let (mut v0, mut v1) = weak_len_32(bytes, len - 64, length_u64(len), y);
    let (mut w0, mut w1) = weak_len_32(bytes, len - 32, length_u64(len).wrapping_mul(K1), K0);
    z = z.wrapping_add(shift_mix(v1).wrapping_mul(K1));
    x = rotate(z.wrapping_add(x), 39).wrapping_mul(K1);
    y = rotate(y, 33).wrapping_mul(K1);

    let mut offset = 0_usize;
    let mut remaining = (len - 1) & !63_usize;
    loop {
        x = rotate(x.wrapping_add(y).wrapping_add(v0).wrapping_add(load64(bytes, offset + 16)), 37)
            .wrapping_mul(K1);
        y = rotate(y.wrapping_add(v1).wrapping_add(load64(bytes, offset + 48)), 42)
            .wrapping_mul(K1);
        x ^= w1;
        y ^= v0;
        z = rotate(z ^ w0, 33);
        let (next_v0, next_v1) =
            weak_len_32(bytes, offset, v1.wrapping_mul(K1), x.wrapping_add(w0));
        let (next_w0, next_w1) = weak_len_32(bytes, offset + 32, z.wrapping_add(w1), y);
        v0 = next_v0;
        v1 = next_v1;
        w0 = next_w0;
        w1 = next_w1;
        core::mem::swap(&mut z, &mut x);
        offset += 64;
        remaining -= 64;
        if remaining == 0 {
            break;
        }
    }
    hash_len_16(
        hash_len_16(v0, w0).wrapping_add(shift_mix(y).wrapping_mul(K1)).wrapping_add(z),
        hash_len_16(v1, w1).wrapping_add(x),
    )
}

/// The 32-bit category hash CatBoost stores in a model.
///
/// It is the low half of `CityHash` version 1; the caller compares it as an
/// unsigned value, while combinations sign-extend it exactly like the C++
/// `(ui64)(int)` cast.
pub(crate) fn category_hash(value: &str) -> u32 {
    let hash = city_hash_64(value.as_bytes());
    let [b0, b1, b2, b3, _, _, _, _] = hash.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

/// Fold one projection element into a CTR hash.
///
/// The reference implementation is `MAGIC_MULT * (a + MAGIC_MULT * b)`, with
/// wrapping arithmetic. The element is sign-extended for a category and `0`/`1`
/// for a split decision.
pub(crate) const fn combine(accumulator: u64, element: u64) -> u64 {
    MAGIC_MULT.wrapping_mul(accumulator.wrapping_add(MAGIC_MULT.wrapping_mul(element)))
}

/// Sign-extend a category hash to 64 bits, matching `(ui64)(int)hash`.
pub(crate) fn sign_extend(hash: u32) -> u64 {
    let signed = i32::from_le_bytes(hash.to_le_bytes());
    u64::from_le_bytes(i64::from(signed).to_le_bytes())
}

#[cfg(test)]
mod tests {

    use super::{category_hash, city_hash_64, combine, sign_extend};

    /// Reference values from the CatBoost 1.2.10 Python package and its
    /// one-hot model export: a wrong `CityHash` variant fails these.
    #[test]
    fn city_hash_matches_the_reference_for_every_length_class() {
        let cases = [
            (String::new(), 0x9ae1_6a3b_2f90_404f),
            ("beta".to_owned(), 0x28de_ea07_5d3f_4795),
            ("Moscow".to_owned(), 0xad94_fe24_241d_292e),
            ("hello world".to_owned(), 0xabe4_036b_6bb6_a0a5),
            ("0123456789abcdefghij".to_owned(), 0x739a_3bde_c355_5bf2),
            ("The quick brown fox jumps over the lazy dog!!".to_owned(), 0x137a_8fb6_601e_85c6),
            ("x".repeat(33), 0x83d2_f4e9_54e9_c837),
            ("y".repeat(64), 0xca96_4e29_4856_9a16),
            ("z".repeat(65), 0x7b79_fa13_7591_3d3f),
            ("q".repeat(130), 0x887d_035f_7b69_c027),
            ("q".repeat(200), 0xe0bd_a0fb_1503_5407),
        ];
        for (text, expected) in cases {
            assert_eq!(city_hash_64(text.as_bytes()), expected, "{text:?}");
        }
    }

    #[test]
    fn the_category_hash_is_the_low_32_bits() {
        assert_eq!(category_hash(""), 797_982_799);
        assert_eq!(category_hash("alpha"), 1_296_865_003);
        assert_eq!(category_hash("beta"), 1_564_428_181);
        assert_eq!(category_hash("gamma"), 2_872_234_582);
        assert_eq!(category_hash("delta"), 1_773_912_545);
        assert_eq!(category_hash("Moscow"), 605_890_862);
    }

    #[test]
    fn combinations_sign_extend_the_category_hash() {
        // `a` has the high bit set, so the reference casts it through `int`.
        let hash = category_hash("a");
        assert_eq!(hash, 3_489_901_818);
        assert_eq!(sign_extend(hash), 0xffff_ffff_d003_acfa);
        assert_eq!(combine(0, sign_extend(hash)), 0xe759_3956_5546_a1ea);
        assert_eq!(sign_extend(0x0000_0001), 0x0000_0000_0000_0001);
    }

    #[test]
    fn combination_folds_in_order() {
        let first = combine(0, 0);
        let second = combine(first, 1);
        assert_eq!(first, 0);
        assert_eq!(second, 4_731_097_034_409_465_305);
        assert_ne!(combine(combine(0, 1), 2), combine(combine(0, 2), 1));
    }
}
