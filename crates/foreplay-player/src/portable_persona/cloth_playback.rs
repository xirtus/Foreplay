// SPDX-License-Identifier: MPL-2.0

//! Opt-in precomputed cloth-playback sidecar.
//!
//! A scene node may name a scene-relative `FPCLOTH1` file with
//! `persona_cloth_playback = "…"`. Only that node's character gets the
//! per-frame displacement field applied to one validated draw. The default
//! path (no property) is untouched.
//!
//! The file is a plain little-endian binary:
//! `b"FPCLOTH1"`, `u32 frames`, `u32 vertices`, `u32 draw_index`,
//! `u32 source_node`, `u32 source_primitive`, `f32 fps`, then
//! `frames × vertices × 3` f32 world-space offsets (metres) appended in
//! frame/vertex order. Offsets are interpolated linearly in time.

use std::path::Path;

use bevy_math::{Mat4, Vec3};
use foreplay_render::HardwareDrawItem3D;

const MAGIC: &[u8; 8] = b"FPCLOTH1";
const HEADER_BYTES: usize = 32;

/// One validated precomputed garment-playback field.
#[derive(Debug, Clone)]
pub struct ClothPlayback {
    frames: Vec<Vec<[f32; 3]>>,
    pub vertex_count: usize,
    pub draw_index: usize,
    pub source_node: usize,
    pub source_primitive: usize,
    pub fps: f32,
}

impl ClothPlayback {
    /// Parse an `FPCLOTH1` byte buffer. Rejects bad sizes, non-finite values
    /// and a zero frame rate or empty field.
    ///
    /// # Errors
    /// Returns a descriptive string for a malformed sidecar.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_BYTES || &bytes[0..8] != MAGIC {
            return Err("cloth playback: expected an FPCLOTH1 header".into());
        }
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let frame_count = word(8) as usize;
        let vertex_count = word(12) as usize;
        let draw_index = word(16) as usize;
        let source_node = word(20) as usize;
        let source_primitive = word(24) as usize;
        let fps = f32::from_le_bytes(bytes[28..32].try_into().unwrap());
        if frame_count == 0 || vertex_count == 0 || !(fps > 0.0 && fps.is_finite()) {
            return Err("cloth playback: invalid frame/vertex count or fps".into());
        }
        let expected = HEADER_BYTES
            .checked_add(frame_count * vertex_count * 12)
            .ok_or("cloth playback: size overflow")?;
        if bytes.len() != expected {
            return Err(format!(
                "cloth playback: expected {expected} bytes, found {}",
                bytes.len()
            ));
        }
        let mut frames = Vec::with_capacity(frame_count);
        let mut at = HEADER_BYTES;
        for _ in 0..frame_count {
            let mut frame = Vec::with_capacity(vertex_count);
            for _ in 0..vertex_count {
                let value = |offset: usize| {
                    let start = at + offset;
                    f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
                };
                let v = [value(0), value(4), value(8)];
                if v.iter().any(|c| !c.is_finite()) {
                    return Err("cloth playback: non-finite offset".into());
                }
                frame.push(v);
                at += 12;
            }
            frames.push(frame);
        }
        Ok(Self {
            frames,
            vertex_count,
            draw_index,
            source_node,
            source_primitive,
            fps,
        })
    }

    /// Read and parse an `FPCLOTH1` file.
    ///
    /// # Errors
    /// Returns a string when the file cannot be read or parsed.
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("cloth playback {}: {error}", path.display()))?;
        Self::from_bytes(&bytes)
            .map_err(|error| format!("cloth playback {}: {error}", path.display()))
    }

    /// Number of sampled frames in the sidecar.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// World-space offset field (metres) at `elapsed` seconds, linearly
    /// interpolated between adjacent frames and clamped to the field range.
    /// Sample times are `i / fps`; the Tina playback covers 0..1 s at 120 fps.
    #[must_use]
    pub fn offset_at(&self, elapsed: f64) -> Vec<[f32; 3]> {
        let last = self.frames.len() - 1;
        let position = elapsed * f64::from(self.fps);
        if !position.is_finite() || position <= 0.0 {
            return self.frames[0].clone();
        }
        if position >= last as f64 {
            return self.frames[last].clone();
        }
        let index = position.floor() as usize;
        let fraction = (position - index as f64) as f32;
        let (a, b) = (&self.frames[index], &self.frames[index + 1]);
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                [
                    x[0] + (y[0] - x[0]) * fraction,
                    x[1] + (y[1] - x[1]) * fraction,
                    x[2] + (y[2] - x[2]) * fraction,
                ]
            })
            .collect()
    }

    /// Apply the field to one draw item if `draw_index` matches this playback.
    /// Returns `true` when the draw was modified.
    ///
    /// The offsets are world-space (capture-space) metres; item vertices are
    /// local, so they are converted through the node transform and back.
    #[must_use]
    pub fn apply(
        &self,
        draw_index: usize,
        elapsed: f64,
        transform: &Mat4,
        item: &mut HardwareDrawItem3D,
    ) -> bool {
        if draw_index != self.draw_index || item.vertices.len() != self.vertex_count {
            return false;
        }
        let offsets = self.offset_at(elapsed);
        let inverse = transform.inverse();
        for (vertex, offset) in item.vertices.iter_mut().zip(offsets) {
            let local = Vec3::from_array(vertex.position);
            let world = transform.transform_point3(local);
            let target = world + Vec3::from_array(offset);
            vertex.position = inverse.transform_point3(target).to_array();
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&2.0_f32.to_le_bytes());
        for value in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 4.0,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn parses_and_interpolates() {
        let playback = ClothPlayback::from_bytes(&tiny()).unwrap();
        assert_eq!(playback.frame_count(), 2);
        assert_eq!(playback.vertex_count, 2);
        assert_eq!(playback.offset_at(0.0)[0], [0.0, 0.0, 0.0]);
        assert_eq!(playback.offset_at(0.5)[0], [2.0, 0.0, 0.0]);
        assert_eq!(playback.offset_at(0.25)[0], [1.0, 0.0, 0.0]);
        assert_eq!(playback.offset_at(0.25)[1], [0.5, 1.0, 2.0]);
        assert_eq!(playback.offset_at(99.0), playback.offset_at(0.5));
    }

    #[test]
    fn rejects_bad_input() {
        assert!(ClothPlayback::from_bytes(b"nope").is_err());
        assert!(ClothPlayback::from_bytes(&tiny()[..20]).is_err());
        let mut bad = tiny();
        bad[28..32].copy_from_slice(&0.0_f32.to_le_bytes());
        assert!(ClothPlayback::from_bytes(&bad).is_err());
    }
}
