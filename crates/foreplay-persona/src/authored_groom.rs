// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Source-pinned curves for an authored LOD0 scalp, independent of the renderer.

use std::io::{Cursor, Read};

use bevy_math::{Mat3, Vec3};
use thiserror::Error;

use crate::{
    HairStrand,
    authored_groom_attachment::{AuthoredGroomAttachment, GroomAttachmentError},
};

pub const MAX_GROOM_BINDING_BYTES: u64 = 8 * 1024 * 1024;
pub const MAX_GROOM_CURVE_BYTES: u64 = 64 * 1024 * 1024;

/// Default authored-groom draw budget shared by Studio and the portable Player:
/// `usize::MAX` means draw every authored curve (Tina MessyWavy = 68,005).
/// `AuthoredGroom::strands_at_pose` clamps the budget to the curve count.
pub const AUTHORED_GROOM_ALL_CURVES: usize = usize::MAX;

/// Studio/Player authored-groom dual-scatter (multiple-bounce) weight base
/// (multiplied by `AuthoredGroomLook::dual_scatter_scale`).
pub const AUTHORED_GROOM_DUAL_SCATTER_WEIGHT: f32 = 0.55;

/// Round-20 H06: HSV saturation of the mean tint for the Round-17 MessyWavy
/// reference look (grey 0.44133 × the Round-14 tint_rgb [1,.85,.72]).
pub const H06_REFERENCE_TINT_SATURATION: f32 = 0.28;

/// Round-20 H06 source-tint-derived fill normalisation (shared by Studio and
/// the Player). Returns `(fill, chroma_retention)` from the mean strand tint:
/// `r = saturation / 0.28`, `fill = 3 * r^0.75`, `chroma = 1/r` (clamped).
/// Wavy (r≈1) falls back to the Round-17 fill 3 / chroma 1 state; the bun
/// tint (r≈3.13) gives fill≈7.06, chroma≈0.319.
#[must_use]
pub fn h06_shadow_normalization(mean_tint: Vec3) -> (f32, f32) {
    let mx = mean_tint.max_element();
    let mn = mean_tint.min_element();
    if !mx.is_finite() || mx <= 1.0e-5 {
        return (3.0, 1.0);
    }
    let sat = ((mx - mn) / mx).max(0.0);
    let mut r = (sat / H06_REFERENCE_TINT_SATURATION).max(0.05);
    // f32 mean-tint noise must not move the MessyWavy reference off its hash.
    if (r - 1.0).abs() < 0.01 {
        r = 1.0;
    }
    (3.0 * r.powf(0.75), (1.0 / r).clamp(0.0, 1.0))
}

/// Authored-groom shading look shared by the Studio source intake and the
/// portable Player runtime (Round 13).
///
/// `ROUND12` is the Round-12 H19 look-dev default. `LEGACY` is the Round 9/10
/// look (hair-card sheen defaults) and exists so an explicit legacy capture
/// can reproduce the old pixels. Studio maps the first six fields through the
/// dispatch (`hair_sheen` + `hair_redness`); `ior`/`backlit` are its fixed
/// Marschner values. Player maps all eight directly into
/// `MarschnerHairParams`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuthoredGroomLook {
    pub melanin: f32,
    pub pheomelanin_redness: f32,
    pub roughness_longitudinal: f32,
    pub roughness_azimuthal: f32,
    pub cuticle_tilt_rad: f32,
    pub ior: f32,
    pub backlit: f32,
    pub specular_scale: f32,
    /// Linear RGB multiplier applied to the per-strand tint (hue calibration).
    /// `[1, 1, 1]` is the Round-12 default (no colour change).
    pub tint_rgb: [f32; 3],
    /// Multiplier on the hero-strand multiple-scattering (dual scatter) weight
    /// (base `AUTHORED_GROOM_DUAL_SCATTER_WEIGHT = 0.55`). `1.0` is the
    /// Round-14 default; Round 15 sweeps this as the H05 dual-scatter handle.
    pub dual_scatter_scale: f32,
}

impl AuthoredGroomLook {
    /// Round-15 H05 dual-scatter pass: the Round-14 look with melanin
    /// 0.83 -> 0.93 and `dual_scatter_scale` 2.25 (multiple-bounce weight
    /// 0.55 -> 1.2375). At 68,005: mean a* 10.36 -> 11.70, chroma 18.97 ->
    /// 20.19, spec 8.380 -> 8.252, hairline 63/97 unchanged, mask +0.09 %.
    pub const ROUND15: Self = Self {
        melanin: 0.93,
        pheomelanin_redness: 0.60,
        roughness_longitudinal: 0.55,
        roughness_azimuthal: 0.75,
        cuticle_tilt_rad: 0.058,
        ior: 1.55,
        backlit: 1.05,
        specular_scale: 1.15,
        tint_rgb: [1.0, 0.85, 0.72],
        dual_scatter_scale: 2.25,
    };
    /// Thick-hair look (2026-12-22, chosen from side-by-side close-ups): the
    /// Round-15 look with a narrower, weaker primary sheen (longitudinal
    /// roughness 0.55 -> 0.25, specular 1.15 -> 0.03) and less multiple
    /// scattering (2.25 -> 1.4). The wide sheen read as a pale grey film over
    /// the whole groom, and at 0.45 flat strands beside the parting still
    /// mirrored the sky as grey-lilac patches (still visible at 0.2 once
    /// the Player's self-shadow fill dropped; a narrow 0.12 lobe instead
    /// sparkles like grey hairs). At 0.08 the lifted crown still showed a grey
    /// sky band that read as scalp; 0.03 does not.
    pub const THICK: Self = Self {
        roughness_longitudinal: 0.25,
        specular_scale: 0.03,
        dual_scatter_scale: 1.4,
        ..Self::ROUND15
    };
    /// Round-14 hue calibration: the Round-12 look with redness 0.24 -> 0.60
    /// and tint 1 / 0.85 / 0.72. Measured at 68,005: mean a* 8.50 -> 10.36,
    /// chroma +10.0 %, spec p95/p50 8.439 -> 8.380, hairline 63/97 unchanged.
    /// `--hair-round14-look` / `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND14=1`
    /// reproduce this previous default.
    pub const ROUND14: Self = Self {
        melanin: 0.83,
        pheomelanin_redness: 0.60,
        roughness_longitudinal: 0.55,
        roughness_azimuthal: 0.75,
        cuticle_tilt_rad: 0.058,
        ior: 1.55,
        backlit: 1.05,
        specular_scale: 1.15,
        tint_rgb: [1.0, 0.85, 0.72],
        dual_scatter_scale: 1.0,
    };
    /// Round-12 H19 look: roughness 0.55 / 0.75 (was 0.22 / 0.34).
    /// `--hair-round12-look` / `FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12=1`
    /// reproduce this previous default.
    pub const ROUND12: Self = Self {
        melanin: 0.83,
        pheomelanin_redness: 0.24,
        roughness_longitudinal: 0.55,
        roughness_azimuthal: 0.75,
        cuticle_tilt_rad: 0.058,
        ior: 1.55,
        backlit: 1.05,
        specular_scale: 1.15,
        tint_rgb: [1.0, 1.0, 1.0],
        dual_scatter_scale: 1.0,
    };
    /// Studio Round 9/10 look (hair-card sheen defaults), legacy reproductions
    /// only (`--hair-legacy-look` in the Studio CLI).
    pub const LEGACY: Self = Self {
        melanin: 0.83,
        pheomelanin_redness: 0.24,
        roughness_longitudinal: 0.22,
        roughness_azimuthal: 0.34,
        cuticle_tilt_rad: 0.058,
        ior: 1.55,
        backlit: 1.05,
        specular_scale: 1.15,
        tint_rgb: [1.0, 1.0, 1.0],
        dual_scatter_scale: 1.0,
    };
    /// The old portable Player unified-pass look: the stage overrode melanin
    /// and redness to 0.83/0.24 but left the rest of `MarschnerHairParams::
    /// default()` (dark-raven: 0.18 / 0.24, tilt 0.035, backlit 1.0, gain 1.0).
    /// Used only when `FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY` is set.
    pub const PLAYER_LEGACY: Self = Self {
        melanin: 0.83,
        pheomelanin_redness: 0.24,
        roughness_longitudinal: 0.18,
        roughness_azimuthal: 0.24,
        cuticle_tilt_rad: 0.035,
        ior: 1.55,
        backlit: 1.0,
        specular_scale: 1.0,
        tint_rgb: [1.0, 1.0, 1.0],
        dual_scatter_scale: 1.0,
    };
}

impl AuthoredGroomLook {
    /// Applies the look's hue tint to per-strand tints in place (Round 14
    /// calibrated hue pass). `[1,1,1]` is a no-op. Studio applies this to the
    /// posed strands before the hero upload; Player applies it before
    /// `UnifiedAuthoredGroomDraw::from_world_strands_with_look`.
    pub fn tint_strands(&self, strands: &mut [HairStrand]) {
        let tint = Vec3::from_array(self.tint_rgb);
        if tint != Vec3::ONE {
            for strand in strands {
                strand.tint *= tint;
            }
        }
    }
}

impl Default for AuthoredGroomLook {
    fn default() -> Self {
        Self::ROUND15
    }
}

#[derive(Debug, Error)]
pub enum AuthoredGroomError {
    #[error(transparent)]
    Attachment(#[from] GroomAttachmentError),
    #[error("invalid authored groom curve header, length, or source fingerprint")]
    Format,
    #[error("invalid authored groom curve for source strand {0}")]
    Curve(usize),
    #[error("degenerate posed triangle or curve for source strand {0}")]
    Pose(usize),
}

#[derive(Debug)]
struct Curve {
    source_id: usize,
    corners: [usize; 3],
    source_frame_inverse: Mat3,
    offsets: Vec<Vec3>,
    widths: Vec<f32>,
    tint: Vec3,
}

/// Immutable renderer input. Adapt positions in the original GLB accessor order.
#[derive(Debug)]
pub struct AuthoredGroom {
    attachment: AuthoredGroomAttachment,
    curves: Vec<Curve>,
}

impl AuthoredGroom {
    pub fn from_bytes(
        source: &[u8],
        binding: &[u8],
        packet: &[u8],
    ) -> Result<Self, AuthoredGroomError> {
        if binding.len() as u64 > MAX_GROOM_BINDING_BYTES
            || packet.len() as u64 > MAX_GROOM_CURVE_BYTES
        {
            return Err(AuthoredGroomError::Format);
        }
        let attachment = AuthoredGroomAttachment::from_bytes(binding, source)?;
        let mut input = Cursor::new(packet);
        let mut header = [0; 40];
        input
            .read_exact(&mut header)
            .map_err(|_| AuthoredGroomError::Format)?;
        let count = read_u32(&mut input)? as usize;
        let head_count = read_u32(&mut input)? as usize;
        if &header[..8] != b"PGDRAW01"
            || header[8..] != binding[8..40]
            || count == 0
            || count > attachment.root_count()
            || head_count != attachment.head_vertex_count()
        {
            return Err(AuthoredGroomError::Format);
        }
        let mut curves: Vec<Curve> = Vec::with_capacity(count);
        for _ in 0..count {
            let source_id = read_u32(&mut input)? as usize;
            let point_count = read_u32(&mut input)? as usize;
            let corners = [
                read_u32(&mut input)? as usize,
                read_u32(&mut input)? as usize,
                read_u32(&mut input)? as usize,
            ];
            if !(2..=2048).contains(&point_count)
                || attachment.corners(source_id) != Some(corners)
                || curves
                    .last()
                    .is_some_and(|previous| previous.source_id >= source_id)
            {
                return Err(AuthoredGroomError::Curve(source_id));
            }
            let source_frame = triangle_frame([
                read_vec3(&mut input)?,
                read_vec3(&mut input)?,
                read_vec3(&mut input)?,
            ])
            .ok_or(AuthoredGroomError::Curve(source_id))?;
            let tint = read_vec3(&mut input)?;
            let mut offsets = Vec::with_capacity(point_count);
            let mut widths = Vec::with_capacity(point_count);
            for _ in 0..point_count {
                offsets.push(read_vec3(&mut input)?);
                widths.push(f32::from_bits(read_u32(&mut input)?));
            }
            if offsets[0] != Vec3::ZERO
                || offsets[1].try_normalize().is_none()
                || offsets.iter().any(|point| !point.is_finite())
                || widths
                    .iter()
                    .any(|width| !width.is_finite() || *width < 0.0)
                || !tint.is_finite()
            {
                return Err(AuthoredGroomError::Curve(source_id));
            }
            curves.push(Curve {
                source_id,
                corners,
                source_frame_inverse: source_frame.transpose(),
                offsets,
                widths,
                tint,
            });
        }
        if input.position() as usize != packet.len() {
            return Err(AuthoredGroomError::Format);
        }
        Ok(Self { attachment, curves })
    }

    pub fn root_count(&self) -> usize {
        self.attachment.root_count()
    }

    pub fn curve_count(&self) -> usize {
        self.curves.len()
    }

    /// Keep source widths and color. Rotate offsets with the same authored
    /// triangles used to place roots after the caller morphs and skins the head.
    /// The optional cap samples the stored order across the full packet.
    pub fn strands_at_pose(
        &self,
        head_positions: &[Vec3],
        max_curves: usize,
    ) -> Result<Vec<HairStrand>, AuthoredGroomError> {
        let positions: Vec<_> = head_positions
            .iter()
            .map(|point| point.to_array())
            .collect();
        let roots = self.attachment.roots_at_pose(&positions)?;
        let count = self.curves.len().min(max_curves);
        (0..count)
            .map(|index| {
                let sample = index as u64 * self.curves.len() as u64 / count as u64;
                let curve = &self.curves[sample as usize];
                let root = Vec3::from_array(roots[curve.source_id]);
                let frame = triangle_frame(curve.corners.map(|vertex| head_positions[vertex]))
                    .ok_or(AuthoredGroomError::Pose(curve.source_id))?;
                let rotation = frame * curve.source_frame_inverse;
                let control_points: Vec<_> = curve.offsets[1..]
                    .iter()
                    .map(|offset| root + rotation * offset)
                    .collect();
                let root_normal = (control_points[0] - root)
                    .try_normalize()
                    .ok_or(AuthoredGroomError::Pose(curve.source_id))?;
                if control_points.iter().any(|point| !point.is_finite()) {
                    return Err(AuthoredGroomError::Pose(curve.source_id));
                }
                Ok(HairStrand {
                    root_pos: root,
                    root_normal,
                    control_points,
                    widths: curve.widths.clone(),
                    tint: curve.tint,
                })
            })
            .collect()
    }
}

fn triangle_frame([a, b, c]: [Vec3; 3]) -> Option<Mat3> {
    let along = (b - a).try_normalize()?;
    let normal = along.cross(c - a).try_normalize()?;
    Some(Mat3::from_cols(along, normal.cross(along), normal))
}

fn read_u32(input: &mut impl Read) -> Result<u32, AuthoredGroomError> {
    let mut bytes = [0; 4];
    input
        .read_exact(&mut bytes)
        .map_err(|_| AuthoredGroomError::Format)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_vec3(input: &mut impl Read) -> Result<Vec3, AuthoredGroomError> {
    Ok(Vec3::new(
        f32::from_bits(read_u32(input)?),
        f32::from_bits(read_u32(input)?),
        f32::from_bits(read_u32(input)?),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn round14_tint_scales_strand_tint_only_when_set() {
        let mut strand = HairStrand::default();
        strand.tint = Vec3::splat(0.5);
        AuthoredGroomLook::ROUND12.tint_strands(std::slice::from_mut(&mut strand));
        assert_eq!(strand.tint, Vec3::splat(0.5));
        let warm = AuthoredGroomLook {
            tint_rgb: [1.0, 0.85, 0.72],
            ..AuthoredGroomLook::ROUND12
        };
        warm.tint_strands(std::slice::from_mut(&mut strand));
        assert!((strand.tint.x - 0.5).abs() < 1e-6);
        assert!((strand.tint.y - 0.425).abs() < 1e-6);
        assert!((strand.tint.z - 0.36).abs() < 1e-6);
    }

    #[test]
    fn round15_look_scales_chromatic_source_tint_without_changing_hue() {
        // The coiled-bun PGDRAWs carry a warm source tint (mean 0.2389, 0.1037,
        // 0.0408) unlike MessyWavy's grey 0.4413. The shared tint multiplier
        // must scale it without collapsing its hue.
        let mut strand = HairStrand::default();
        strand.tint = Vec3::new(0.2389, 0.1037, 0.0408);
        AuthoredGroomLook::ROUND15.tint_strands(std::slice::from_mut(&mut strand));
        let expected = Vec3::new(0.2389, 0.1037 * 0.85, 0.0408 * 0.72);
        assert!((strand.tint - expected).length() < 1e-6);
        // The shared look multiplier warms the ratio (1/.85) — the point is
        // that a chromatic source tint is scaled, not replaced by a grey value.
        let ratio_before = 0.2389 / 0.1037;
        let ratio_after = strand.tint.x / strand.tint.y;
        assert!(ratio_after > ratio_before);
        assert!(strand.tint.x > strand.tint.y && strand.tint.y > strand.tint.z);
    }

    #[test]
    fn round20_h06_shadow_normalization_follows_tint_saturation() {
        let wavy = Vec3::new(0.44133, 0.37513, 0.31776);
        let (fill, chroma) = h06_shadow_normalization(wavy);
        assert!((fill - 3.0).abs() < 0.01);
        assert!((chroma - 1.0).abs() < 0.01);
        let bun = Vec3::new(0.23888, 0.08811, 0.02940);
        let (fill, chroma) = h06_shadow_normalization(bun);
        assert!((fill - 7.06).abs() < 0.1);
        assert!((chroma - 0.319).abs() < 0.01);
    }

    #[test]
    fn shared_authored_groom_look_and_budget_defaults() {
        let round15 = AuthoredGroomLook::default();
        assert_eq!(round15, AuthoredGroomLook::ROUND15);
        assert!((round15.melanin - 0.93).abs() < 1e-6);
        assert!((round15.dual_scatter_scale - 2.25).abs() < 1e-6);
        let round14 = AuthoredGroomLook::ROUND14;
        assert_eq!(
            round14,
            AuthoredGroomLook {
                melanin: 0.83,
                dual_scatter_scale: 1.0,
                ..AuthoredGroomLook::ROUND15
            }
        );
        assert!((round14.pheomelanin_redness - 0.60).abs() < 1e-6);
        assert_eq!(round14.tint_rgb, [1.0, 0.85, 0.72]);
        let round12 = AuthoredGroomLook::ROUND12;
        assert!((round12.pheomelanin_redness - 0.24).abs() < 1e-6);
        assert_eq!(round12.tint_rgb, [1.0, 1.0, 1.0]);
        assert!((round12.roughness_longitudinal - 0.55).abs() < 1e-6);
        assert!((round12.roughness_azimuthal - 0.75).abs() < 1e-6);
        assert!((round12.melanin - 0.83).abs() < 1e-6);
        assert!((round12.pheomelanin_redness - 0.24).abs() < 1e-6);
        assert!((round12.cuticle_tilt_rad - 0.058).abs() < 1e-6);
        assert!((round12.ior - 1.55).abs() < 1e-6);
        assert!((round12.backlit - 1.05).abs() < 1e-6);
        assert!((round12.specular_scale - 1.15).abs() < 1e-6);
        let legacy = AuthoredGroomLook::LEGACY;
        assert!((legacy.roughness_longitudinal - 0.22).abs() < 1e-6);
        assert!((legacy.roughness_azimuthal - 0.34).abs() < 1e-6);
        assert_eq!(AUTHORED_GROOM_ALL_CURVES, usize::MAX);
        let player_legacy = AuthoredGroomLook::PLAYER_LEGACY;
        assert!((player_legacy.roughness_longitudinal - 0.18).abs() < 1e-6);
        assert!((player_legacy.roughness_azimuthal - 0.24).abs() < 1e-6);
        assert!((player_legacy.cuticle_tilt_rad - 0.035).abs() < 1e-6);
        assert!((player_legacy.backlit - 1.0).abs() < 1e-6);
        assert!((player_legacy.specular_scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn curves_follow_pinned_triangles_and_refuse_invalid_packets() {
        let source = b"authored glb bytes";
        let hash = Sha256::digest(source);
        let mut binding = b"PGBIND01".to_vec();
        binding.extend(hash);
        binding.extend([3_u32, 1, 0, 1, 2].into_iter().flat_map(u32::to_le_bytes));
        binding.extend(
            [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );

        let mut packet = b"PGDRAW01".to_vec();
        packet.extend(hash);
        packet.extend(
            [1_u32, 3, 0, 2, 0, 1, 2]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        );
        packet.extend(
            [
                0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // triangle
                0.2, 0.3, 0.4, // tint
                0.0, 0.0, 0.0, 0.00003, // root
                0.0, 0.0, 0.08, 0.00002, // tip
            ]
            .into_iter()
            .flat_map(f32::to_le_bytes),
        );

        let groom = AuthoredGroom::from_bytes(source, &binding, &packet).unwrap();
        // Budget semantics: 0 is the groomless reference, >= curve_count draws all.
        assert!(
            groom
                .strands_at_pose(&[Vec3::ZERO, Vec3::X, Vec3::Y], 0)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            groom
                .strands_at_pose(&[Vec3::ZERO, Vec3::X, Vec3::Y], 99)
                .unwrap()
                .len(),
            1
        );
        let before = groom
            .strands_at_pose(&[Vec3::ZERO, Vec3::X, Vec3::Y], 1)
            .unwrap();
        let after = groom
            .strands_at_pose(&[Vec3::Z, Vec3::X + Vec3::Z, Vec3::Y + Vec3::Z], 1)
            .unwrap();
        assert_eq!(before[0].root_pos, Vec3::new(0.25, 0.25, 0.0));
        assert_eq!(after[0].root_pos, before[0].root_pos + Vec3::Z);
        assert_eq!(
            after[0].control_points[0],
            before[0].control_points[0] + Vec3::Z
        );
        assert_eq!(after[0].widths, before[0].widths);
        assert!(groom.strands_at_pose(&[Vec3::ZERO; 3], 1).is_err());
        assert!(AuthoredGroom::from_bytes(b"other glb", &binding, &packet).is_err());
        packet[56] ^= 1;
        assert!(matches!(
            AuthoredGroom::from_bytes(source, &binding, &packet),
            Err(AuthoredGroomError::Curve(0))
        ));
    }
}
