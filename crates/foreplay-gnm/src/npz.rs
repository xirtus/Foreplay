// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A small reader for NumPy `.npz` archives (plain arrays only, no pickles).

use crate::{GnmError, bad};
use std::collections::BTreeMap;
use std::io::{Cursor, Read};

/// Largest single array accepted, in bytes. GNM Body's biggest basis is
/// 383 x 37,105 x 3 floats (163 MB).
const MAX_ARRAY_BYTES: u64 = 1 << 30;
/// Maximum element count permitted for zero-width (`<U0`) string arrays to
/// prevent OOM DoS from tiny crafted headers claiming huge shapes.
const MAX_ZERO_WIDTH_ELEMENTS: usize = 1 << 20;

/// One array, converted to a simple element type.
#[derive(Clone, Debug, PartialEq)]
pub enum Array {
    F32 {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    I64 {
        shape: Vec<usize>,
        data: Vec<i64>,
    },
    Str {
        shape: Vec<usize>,
        data: Vec<String>,
    },
}

impl Array {
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        match self {
            Array::F32 { shape, .. } | Array::I64 { shape, .. } | Array::Str { shape, .. } => shape,
        }
    }
}

/// The arrays of an `.npz` file by name.
#[derive(Clone, Debug, Default)]
pub struct Npz {
    pub arrays: BTreeMap<String, Array>,
}

impl Npz {
    /// Reads the arrays that `keep` accepts.
    ///
    /// # Errors
    /// On a damaged archive or an element type this reader does not know.
    pub fn from_bytes(bytes: &[u8], keep: impl Fn(&str) -> bool) -> Result<Self, GnmError> {
        let mut zip = zip::ZipArchive::new(Cursor::new(bytes))?;
        let mut arrays = BTreeMap::new();
        for i in 0..zip.len() {
            let file = zip.by_index(i)?;
            let full = file.name()?.to_string();
            let Some(name) = full.strip_suffix(".npy").map(str::to_owned) else {
                continue;
            };
            if !keep(&name) {
                continue;
            }
            let mut raw = Vec::new();
            file.take(MAX_ARRAY_BYTES + 1).read_to_end(&mut raw)?;
            if raw.len() as u64 > MAX_ARRAY_BYTES {
                return Err(bad(&name, "larger than 1 GiB"));
            }
            let array = parse_npy(&name, &raw)?;
            arrays.insert(name, array);
        }
        Ok(Self { arrays })
    }

    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }

    pub(crate) fn floats(&self, name: &str) -> Result<(&[usize], &[f32]), GnmError> {
        match self.arrays.get(name) {
            Some(Array::F32 { shape, data }) => Ok((shape, data)),
            Some(_) => Err(bad(name, "expected floating point values")),
            None => Err(GnmError::Missing(name.into())),
        }
    }

    pub(crate) fn ints(&self, name: &str) -> Result<(&[usize], &[i64]), GnmError> {
        match self.arrays.get(name) {
            Some(Array::I64 { shape, data }) => Ok((shape, data)),
            Some(_) => Err(bad(name, "expected integers")),
            None => Err(GnmError::Missing(name.into())),
        }
    }

    pub(crate) fn strings(&self, name: &str) -> Result<&[String], GnmError> {
        match self.arrays.get(name) {
            Some(Array::Str { data, .. }) => Ok(data),
            Some(_) => Err(bad(name, "expected text")),
            None => Err(GnmError::Missing(name.into())),
        }
    }
}

/// The text after `'key':` in a `.npy` header.
fn field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let at = header.find(&format!("'{key}':"))?;
    Some(header[at + key.len() + 3..].trim_start())
}

fn parse_npy(name: &str, raw: &[u8]) -> Result<Array, GnmError> {
    let short = || bad(name, "truncated .npy data");
    if raw.get(..6) != Some(b"\x93NUMPY") {
        return Err(bad(name, "not a .npy array"));
    }
    let (start, len): (usize, usize) = match raw.get(6).ok_or_else(short)? {
        1 => {
            let b = raw.get(8..10).ok_or_else(short)?;
            (10, usize::from(u16::from_le_bytes([b[0], b[1]])))
        }
        _ => {
            let b = raw.get(8..12).ok_or_else(short)?;
            (12, u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        }
    };
    let header_end = start.checked_add(len).ok_or_else(short)?;
    let header = raw.get(start..header_end).ok_or_else(short)?;
    let header = std::str::from_utf8(header).map_err(|_| bad(name, "header is not text"))?;
    let descr = field(header, "descr")
        .and_then(|s| s.strip_prefix('\''))
        .and_then(|s| s.split('\'').next())
        .ok_or_else(|| bad(name, "header has no simple element type"))?;
    if field(header, "fortran_order").is_some_and(|s| s.starts_with("True")) {
        return Err(bad(name, "column-major arrays are not supported"));
    }
    let shape = field(header, "shape")
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| bad(name, "header has no shape"))?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| bad(name, "bad shape"))?;
    let count = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| bad(name, "shape overflows"))?;

    let body = &raw[header_end..];
    let kind = descr.trim_start_matches(['<', '|', '=']);
    if descr.starts_with('>') {
        return Err(bad(name, "big-endian arrays are not supported"));
    }
    let size = match kind {
        "?" | "b1" | "i1" | "u1" => 1,
        "f2" | "i2" | "u2" => 2,
        "f4" | "i4" | "u4" => 4,
        "f8" | "i8" | "u8" => 8,
        k => k
            .strip_prefix('U')
            .and_then(|n| n.parse::<usize>().ok())
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| bad(name, format!("element type `{descr}` is not supported")))?,
    };
    let need = count.checked_mul(size).ok_or_else(short)?;
    let body = body.get(..need).ok_or_else(short)?;
    // Zero-width text ('<U0') has no bytes to chunk; cap `count` to prevent OOM DoS.
    if size == 0 {
        if count > MAX_ZERO_WIDTH_ELEMENTS {
            return Err(bad(
                name,
                format!("zero-width string array element count {count} exceeds limit {MAX_ZERO_WIDTH_ELEMENTS}"),
            ));
        }
        return Ok(Array::Str {
            shape,
            data: vec![String::new(); count],
        });
    }
    let el = body.chunks_exact(size);
    macro_rules! num {
        ($t:ty) => {
            el.map(|c| <$t>::from_le_bytes(c.try_into().expect("chunk size")))
        };
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    Ok(match kind {
        "f2" => Array::F32 {
            shape,
            data: el.map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect(),
        },
        "f4" => Array::F32 {
            shape,
            data: num!(f32).collect(),
        },
        "f8" => Array::F32 {
            shape,
            data: num!(f64).map(|v| v as f32).collect(),
        },
        k if k.starts_with('U') => Array::Str {
            shape,
            data: el
                .map(|c| {
                    c.chunks_exact(4)
                        .map(|u| u32::from_le_bytes([u[0], u[1], u[2], u[3]]))
                        .take_while(|&u| u != 0)
                        .map(|u| char::from_u32(u).unwrap_or('\u{fffd}'))
                        .collect()
                })
                .collect(),
        },
        k => Array::I64 {
            shape,
            data: match k {
                "i1" => num!(i8).map(i64::from).collect(),
                "i2" => num!(i16).map(i64::from).collect(),
                "u2" => num!(u16).map(i64::from).collect(),
                "i4" => num!(i32).map(i64::from).collect(),
                "u4" => num!(u32).map(i64::from).collect(),
                "i8" => num!(i64).collect(),
                "u8" => num!(u64).map(|v| v as i64).collect(),
                _ => num!(u8).map(i64::from).collect(),
            },
        },
    })
}

/// IEEE half to single precision.
fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (e, m) = (i32::from((h >> 10) & 31), f32::from(h & 1023));
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        for (h, f) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (1, 5.960_464_5e-8),
        ] {
            assert!((half(h) - f).abs() <= f.abs() * 1e-6, "{h:x}");
        }
    }

    #[test]
    fn damaged_arrays_are_errors() {
        assert!(parse_npy("a", b"nope").is_err());
        let mut raw = b"\x93NUMPY\x01\x00".to_vec();
        let head = "{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }";
        raw.extend(u16::try_from(head.len()).unwrap().to_le_bytes());
        raw.extend(head.as_bytes());
        raw.extend([0u8; 12]); // one float short
        assert!(parse_npy("a", &raw).is_err());
        raw.extend([0u8; 4]);
        assert_eq!(parse_npy("a", &raw).unwrap().shape(), [4]);
    }

    #[test]
    fn zero_width_huge_shape_is_rejected_without_oom() {
        let make_u0 = |shape: &str| {
            let mut raw = b"\x93NUMPY\x01\x00".to_vec();
            let head = format!("{{'descr': '<U0', 'fortran_order': False, 'shape': ({shape}), }}");
            raw.extend(u16::try_from(head.len()).unwrap().to_le_bytes());
            raw.extend(head.as_bytes());
            raw
        };
        // Huge <U0 shape must fail cleanly instead of attempting multi-GiB allocation.
        assert!(parse_npy("evil_u0", &make_u0("1000000000,")).is_err());
        assert!(parse_npy("evil_u0_2d", &make_u0("10000, 10000")).is_err());
        // Small valid <U0 shape still succeeds.
        let ok = parse_npy("small_u0", &make_u0("4,")).unwrap();
        assert_eq!(
            ok,
            Array::Str {
                shape: vec![4],
                data: vec![String::new(); 4],
            }
        );
    }
}
