// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Structural inspection of indexed OpenRigLogic DNA. Use OpenRigLogic to
//! decode and evaluate the layers. Persona's native codec has a separate layout.
//!
//! Layout reference: EpicGames/OpenRigLogic, `src/dna/DNA.h` and
//! `src/dna/stream/FilteredBinaryInputArchive.h` (MIT).

use std::collections::BTreeSet;
use std::ops::Range;

use serde::Serialize;
use thiserror::Error;

const HEADER_SIZE: usize = 11;
const ENTRY_SIZE: usize = 16;
const MAX_LAYERS: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DnaInterchangeLayer {
    pub tag: [u8; 4],
    pub version: [u16; 2],
    /// Byte range relative to the beginning of the DNA stream.
    pub bytes: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DnaInterchangeIndex {
    pub version: [u16; 2],
    pub layers: Vec<DnaInterchangeLayer>,
    /// End of the last layer. Excludes trailing bytes in an enclosing asset.
    pub byte_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum DnaInterchangeError {
    #[error("expected indexed DNA generation 2, version 2 or newer")]
    UnsupportedHeader,
    #[error("missing or truncated DNA layer table")]
    InvalidIndex,
    #[error("overlapping, duplicate, or out-of-bounds DNA layer")]
    InvalidLayer,
}

impl DnaInterchangeIndex {
    /// Finds every plausible indexed DNA stream in an enclosing asset (for
    /// example a UE `.uasset`). A candidate counts only when its complete
    /// layer table validates against the remaining bytes. The returned offset
    /// is relative to `bytes`.
    #[must_use]
    pub fn find_all(bytes: &[u8]) -> Vec<(usize, Self)> {
        let mut found = Vec::new();
        let mut cursor = 0_usize;
        while cursor + HEADER_SIZE <= bytes.len() {
            let Some(relative) = bytes[cursor..]
                .windows(4)
                .position(|window| window == b"DNA\0")
            else {
                break;
            };
            let offset = cursor + relative;
            match Self::read(&bytes[offset..]) {
                Ok(index) if !index.layers.is_empty() => {
                    let consumed = index.byte_len.max(HEADER_SIZE);
                    found.push((offset, index));
                    cursor = offset.saturating_add(consumed);
                }
                _ => cursor = offset + 1,
            }
        }
        found
    }

    /// Reads a standalone stream or a slice beginning at its signature inside
    /// another format. Versions 2.2 and later use the network-order layer table.
    pub fn read(bytes: &[u8]) -> Result<Self, DnaInterchangeError> {
        let Some([b'D', b'N', b'A', 0, 2, minor_hi, minor_lo, ..]) = bytes.get(..HEADER_SIZE)
        else {
            return Err(DnaInterchangeError::UnsupportedHeader);
        };
        let minor = u16::from_be_bytes([*minor_hi, *minor_lo]);
        if minor < 2 {
            return Err(DnaInterchangeError::UnsupportedHeader);
        }

        let count = read_u32(&bytes[7..11]) as usize;
        let table_end = count
            .checked_mul(ENTRY_SIZE)
            .and_then(|size| size.checked_add(HEADER_SIZE))
            .filter(|&end| (1..=MAX_LAYERS).contains(&count) && end <= bytes.len())
            .ok_or(DnaInterchangeError::InvalidIndex)?;
        let mut layers = Vec::with_capacity(count);
        let mut keys = BTreeSet::new();
        for entry in bytes[HEADER_SIZE..table_end].chunks_exact(ENTRY_SIZE) {
            let tag = [entry[0], entry[1], entry[2], entry[3]];
            let version = [
                u16::from_be_bytes([entry[4], entry[5]]),
                u16::from_be_bytes([entry[6], entry[7]]),
            ];
            let start = read_u32(&entry[8..12]) as usize;
            let end = start
                .checked_add(read_u32(&entry[12..16]) as usize)
                .filter(|&end| start >= table_end && end <= bytes.len())
                .ok_or(DnaInterchangeError::InvalidLayer)?;
            if !keys.insert((tag, version)) {
                return Err(DnaInterchangeError::InvalidLayer);
            }
            layers.push(DnaInterchangeLayer {
                tag,
                version,
                bytes: start..end,
            });
        }

        let mut spans: Vec<_> = layers
            .iter()
            .filter(|layer| !layer.bytes.is_empty())
            .map(|layer| &layer.bytes)
            .collect();
        spans.sort_unstable_by_key(|span| span.start);
        if spans.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(DnaInterchangeError::InvalidLayer);
        }
        let byte_len = layers
            .iter()
            .map(|layer| layer.bytes.end)
            .max()
            .unwrap_or(table_end);
        Ok(Self {
            version: [2, minor],
            layers,
            byte_len,
        })
    }
}

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indexed_dna() -> Vec<u8> {
        let mut bytes = b"DNA\0\x02\0\x08\0\0\0\x02".to_vec();
        bytes.extend_from_slice(b"desc\0\x01\0\x01\0\0\0\x2b\0\0\0\x04");
        bytes.extend_from_slice(b"geom\0\x01\0\x01\0\0\0\x2f\0\0\0\x08");
        bytes.extend_from_slice(&[0; 16]);
        bytes
    }

    #[test]
    fn separates_indexed_stream_from_trailing_carrier_data() {
        let bytes = indexed_dna();
        let index = DnaInterchangeIndex::read(&bytes).unwrap();
        assert_eq!(index.version, [2, 8]);
        assert_eq!(index.layers[1].tag, *b"geom");
        assert_eq!(index.layers[1].bytes, 47..55);
        assert_eq!(index.byte_len, bytes.len() - 4);
    }

    #[test]
    fn rejects_truncated_layers_and_dna_signatures_without_a_table() {
        let mut bytes = indexed_dna();
        assert_eq!(
            DnaInterchangeIndex::read(&bytes[..50]),
            Err(DnaInterchangeError::InvalidLayer)
        );
        bytes[7..11].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(
            DnaInterchangeIndex::read(&bytes),
            Err(DnaInterchangeError::InvalidIndex)
        );
        let mut bytes = indexed_dna();
        bytes[38] = 44;
        assert_eq!(
            DnaInterchangeIndex::read(&bytes),
            Err(DnaInterchangeError::InvalidLayer)
        );
    }
    #[test]
    fn finds_a_valid_stream_after_noise_and_skips_false_signatures() {
        let dna = indexed_dna();
        let mut bytes = b"not DNA\0\0\x02\x00\x05 noise".to_vec();
        let start = bytes.len();
        bytes.extend_from_slice(&dna);
        bytes.extend_from_slice(b"trailer");
        let found = DnaInterchangeIndex::find_all(&bytes);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, start);
        assert_eq!(found[0].1.byte_len, dna.len() - 4);
    }
}
