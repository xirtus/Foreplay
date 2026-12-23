// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! LOD0 root attachments transferred to a specific authored Persona GLB.

use sha2::{Digest, Sha256};
use thiserror::Error;

const HEADER_BYTES: usize = 48;
const ROOT_BYTES: usize = 36;
const MAX_ROOTS: usize = 200_000;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GroomAttachmentError {
    #[error("invalid Persona groom attachment header or length")]
    Format,
    #[error("groom attachment belongs to another authored GLB")]
    Source,
    #[error("invalid target triangle, barycentrics, or offset on groom root {0}")]
    Root(usize),
    #[error("expected {expected} authored head positions, received {actual}")]
    FaceLength { expected: usize, actual: usize },
}

#[derive(Debug, Clone, PartialEq)]
struct AttachedRoot {
    corners: [usize; 3],
    weights: [f32; 3],
    rest_offset: [f32; 3],
}

/// Roots are stored in original source-strand order. Feed `roots_at_pose`
/// the authored `head_lod0_mesh` position accessor after morphing and skinning.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredGroomAttachment {
    head_vertex_count: usize,
    roots: Vec<AttachedRoot>,
}

impl AuthoredGroomAttachment {
    /// Opens a verified LOD0 sidecar against its exact source GLB bytes.
    pub fn from_bytes(bytes: &[u8], source_glb: &[u8]) -> Result<Self, GroomAttachmentError> {
        if bytes.len() < HEADER_BYTES || &bytes[..8] != b"PGBIND01" {
            return Err(GroomAttachmentError::Format);
        }
        let head_vertex_count = read_u32(bytes, 40) as usize;
        let count = read_u32(bytes, 44) as usize;
        if head_vertex_count == 0
            || count == 0
            || count > MAX_ROOTS
            || bytes.len() != HEADER_BYTES + count * ROOT_BYTES
        {
            return Err(GroomAttachmentError::Format);
        }
        if Sha256::digest(source_glb)[..] != bytes[8..40] {
            return Err(GroomAttachmentError::Source);
        }
        let mut roots = Vec::with_capacity(count);
        for (index, row) in bytes[HEADER_BYTES..].chunks_exact(ROOT_BYTES).enumerate() {
            let corners = std::array::from_fn(|axis| read_u32(row, axis * 4) as usize);
            let weights = std::array::from_fn(|axis| f32::from_bits(read_u32(row, 12 + axis * 4)));
            let rest_offset =
                std::array::from_fn(|axis| f32::from_bits(read_u32(row, 24 + axis * 4)));
            if corners.iter().any(|&vertex| vertex >= head_vertex_count)
                || corners[0] == corners[1]
                || corners[0] == corners[2]
                || corners[1] == corners[2]
                || weights
                    .iter()
                    .any(|weight| !(-0.002..=1.002).contains(weight))
                || (weights.iter().sum::<f32>() - 1.0).abs() > 1.0e-5
                || rest_offset.iter().any(|offset| !offset.is_finite())
            {
                return Err(GroomAttachmentError::Root(index));
            }
            roots.push(AttachedRoot {
                corners,
                weights,
                rest_offset,
            });
        }
        Ok(Self {
            head_vertex_count,
            roots,
        })
    }

    pub fn root_count(&self) -> usize {
        self.roots.len()
    }

    pub fn head_vertex_count(&self) -> usize {
        self.head_vertex_count
    }

    pub(super) fn corners(&self, strand: usize) -> Option<[usize; 3]> {
        self.roots.get(strand).map(|root| root.corners)
    }

    /// Reconstructs each root from the animated scalp triangle and preserves
    /// the original rest offset. Strand interpolation is a separate stage.
    pub fn roots_at_pose(
        &self,
        positions: &[[f32; 3]],
    ) -> Result<Vec<[f32; 3]>, GroomAttachmentError> {
        if positions.len() != self.head_vertex_count {
            return Err(GroomAttachmentError::FaceLength {
                expected: self.head_vertex_count,
                actual: positions.len(),
            });
        }
        self.roots
            .iter()
            .enumerate()
            .map(|(index, root)| {
                let pos: [f32; 3] = std::array::from_fn(|axis| {
                    root.weights[0] * positions[root.corners[0]][axis]
                        + root.weights[1] * positions[root.corners[1]][axis]
                        + root.weights[2] * positions[root.corners[2]][axis]
                        + root.rest_offset[axis]
                });
                if pos.iter().any(|value| !value.is_finite()) {
                    Err(GroomAttachmentError::Root(index))
                } else {
                    Ok(pos)
                }
            })
            .collect()
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked input bounds"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_follows_authored_triangle_and_preserves_rest_offset() {
        let source = b"authored-source";
        let mut bytes = b"PGBIND01".to_vec();
        bytes.extend_from_slice(&Sha256::digest(source));
        for value in [3u32, 1, 0, 1, 2] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in [0.5f32, 0.25, 0.25, 0.0, 0.002, 0.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            AuthoredGroomAttachment::from_bytes(&bytes, b"other"),
            Err(GroomAttachmentError::Source)
        );
        let attachment = AuthoredGroomAttachment::from_bytes(&bytes, source).unwrap();
        assert_eq!(attachment.root_count(), 1);
        let sc = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            attachment.roots_at_pose(&sc).unwrap(),
            [[0.25, 0.002, 0.25]]
        );
        let bent = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            attachment.roots_at_pose(&bent).unwrap(),
            [[0.25, 0.502, 0.25]]
        );
        assert!(matches!(
            attachment.roots_at_pose(&bent[..2]),
            Err(GroomAttachmentError::FaceLength { .. })
        ));
        bytes[52] = 8;
        assert_eq!(
            AuthoredGroomAttachment::from_bytes(&bytes, source),
            Err(GroomAttachmentError::Root(0))
        );
    }
}
