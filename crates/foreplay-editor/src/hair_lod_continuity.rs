// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round 41 — G5-4 bounded fixed-pose LOD continuity probe for authored hair.
//!
//! Measures the **hair silhouette mask** of the existing pinned Studio front
//! captures (LOD0 default `hero_strand_subdivisions = 2` vs the round-24 LOD1
//! compact `subdiv = 1`), using the same >2/255 RGB-difference threshold as
//! `persona_hair_metrics` against the shared groomless baseline.
//!
//! This is a *fixed-pose, single-view, hair-only* silhouette check. It is not
//! a combined hair/cloth-body intersection or multi-pose stability proof and
//! makes no G5-4 pass claim.

use serde::{Deserialize, Serialize};

/// Same per-channel threshold as `persona_hair_metrics`: a pixel belongs to the
/// hair mask when its RGB differs from the groomless baseline by more than 2.
pub const HAIR_MASK_CHANNEL_THRESHOLD: i32 = 2;

/// Bounded LOD0→LOD1 hair silhouette continuity measurements.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HairLodSilhouetteContinuity {
    pub width: usize,
    pub height: usize,
    pub lod0_mask_px: usize,
    pub lod1_mask_px: usize,
    pub intersection_px: usize,
    pub union_px: usize,
    pub symmetric_difference_px: usize,
    /// Intersection / union of the two hair masks (1.0 = identical silhouette).
    pub iou: f64,
    /// `[min_x, min_y, max_x, max_y]` inclusive bounding box of each mask.
    pub lod0_bbox: [usize; 4],
    pub lod1_bbox: [usize; 4],
    /// LOD1 bbox − LOD0 bbox per coordinate (pixels).
    pub bbox_shift_px: [i64; 4],
}

/// Builds a hair mask from an RGBA groomed capture and its groomless baseline.
/// Returns `None` for zero pixels, wrong lengths, or a completely empty mask.
#[must_use]
pub fn hair_mask_from_baseline(
    groomed_rgba: &[u8],
    baseline_rgba: &[u8],
    width: usize,
    height: usize,
) -> Option<Vec<bool>> {
    if width == 0 || height == 0 {
        return None;
    }
    let pixels = width.checked_mul(height)?;
    let expected = pixels.checked_mul(4)?;
    if groomed_rgba.len() != expected || baseline_rgba.len() != expected {
        return None;
    }
    let mask: Vec<bool> = (0..pixels)
        .map(|pixel| {
            let offset = pixel * 4;
            (0..3).any(|channel| {
                i32::from(groomed_rgba[offset + channel])
                    - i32::from(baseline_rgba[offset + channel])
                    > HAIR_MASK_CHANNEL_THRESHOLD
                    || i32::from(baseline_rgba[offset + channel])
                        - i32::from(groomed_rgba[offset + channel])
                        > HAIR_MASK_CHANNEL_THRESHOLD
            })
        })
        .collect();
    mask.iter().any(|inside| *inside).then_some(mask)
}

fn mask_bbox(mask: &[bool], width: usize) -> Option<[usize; 4]> {
    let mut bbox: Option<[usize; 4]> = None;
    for (index, inside) in mask.iter().enumerate() {
        if !inside {
            continue;
        }
        let x = index % width;
        let y = index / width;
        bbox = Some(match bbox {
            None => [x, y, x, y],
            Some([min_x, min_y, max_x, max_y]) => {
                [min_x.min(x), min_y.min(y), max_x.max(x), max_y.max(y)]
            }
        });
    }
    bbox
}

/// Compares the hair silhouettes of two groomed captures against the same
/// groomless baseline. Returns `None` when the buffers differ in size or either
/// hair mask is empty.
#[must_use]
pub fn compare_hair_lod_silhouettes(
    lod0_rgba: &[u8],
    lod1_rgba: &[u8],
    baseline_rgba: &[u8],
    width: usize,
    height: usize,
) -> Option<HairLodSilhouetteContinuity> {
    let lod0 = hair_mask_from_baseline(lod0_rgba, baseline_rgba, width, height)?;
    let lod1 = hair_mask_from_baseline(lod1_rgba, baseline_rgba, width, height)?;
    let lod0_mask_px = lod0.iter().filter(|inside| **inside).count();
    let lod1_mask_px = lod1.iter().filter(|inside| **inside).count();
    let intersection_px = lod0
        .iter()
        .zip(&lod1)
        .filter(|(left, right)| **left && **right)
        .count();
    let union_px = lod0
        .iter()
        .zip(&lod1)
        .filter(|(left, right)| **left || **right)
        .count();
    let symmetric_difference_px = union_px - intersection_px;
    let lod0_bbox = mask_bbox(&lod0, width)?;
    let lod1_bbox = mask_bbox(&lod1, width)?;
    Some(HairLodSilhouetteContinuity {
        width,
        height,
        lod0_mask_px,
        lod1_mask_px,
        intersection_px,
        union_px,
        symmetric_difference_px,
        iou: intersection_px as f64 / union_px as f64,
        lod0_bbox,
        lod1_bbox,
        bbox_shift_px: std::array::from_fn(|index| {
            lod1_bbox[index] as i64 - lod0_bbox[index] as i64
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_rgba(path: &PathBuf) -> Option<(Vec<u8>, usize, usize)> {
        let image = image::open(path).ok()?.to_rgba8();
        let (width, height) = (image.width() as usize, image.height() as usize);
        Some((image.into_raw(), width, height))
    }

    #[test]
    fn synthetic_silhouette_iou_and_bbox_are_exact() {
        // 3x3; threshold is >2 so a 2-level difference is not hair.
        let baseline = vec![0u8; 3 * 3 * 4];
        let mut lod0 = baseline.clone();
        let mut lod1 = baseline.clone();
        for index in [0usize, 1, 3, 4] {
            lod0[index * 4] = 9;
            lod1[index * 4] = 9;
        }
        lod1[8 * 4] = 9;
        let report = compare_hair_lod_silhouettes(&lod0, &lod1, &baseline, 3, 3).unwrap();
        assert_eq!(report.lod0_mask_px, 4);
        assert_eq!(report.lod1_mask_px, 5);
        assert_eq!(report.intersection_px, 4);
        assert_eq!(report.union_px, 5);
        assert_eq!(report.symmetric_difference_px, 1);
        assert!((report.iou - 0.8).abs() < 1e-12);
        assert_eq!(report.lod0_bbox, [0, 0, 1, 1]);
        assert_eq!(report.lod1_bbox, [0, 0, 1, 2]);
        assert_eq!(report.bbox_shift_px, [0, 0, 0, 1]);
    }

    #[test]
    fn mc_tina_hair_lod0_vs_lod1_fixed_pose_hair_silhouette_continuity() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let baseline_path =
            root.join("port_mounts/persona-mc-tina-hair-round10/pinned-face-front-0k-baseline.png");
        let lod0_path = root.join("port_mounts/persona-mc-tina-hair-round24/verify-default.png");
        let lod1_path = root.join("port_mounts/persona-mc-tina-hair-round24/lod-subdiv1.png");
        if !baseline_path.is_file() || !lod0_path.is_file() || !lod1_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping hair LOD silhouette continuity: pinned PNGs are absent"));
            return;
        }
        let (baseline, bw, bh) = load_rgba(&baseline_path).unwrap();
        let (lod0, w0, h0) = load_rgba(&lod0_path).unwrap();
        let (lod1, w1, h1) = load_rgba(&lod1_path).unwrap();
        assert_eq!((bw, bh), (512, 512));
        assert_eq!((w0, h0), (512, 512));
        assert_eq!((w1, h1), (512, 512));
        let report = compare_hair_lod_silhouettes(&lod0, &lod1, &baseline, 512, 512)
            .expect("pinned captures must yield a non-empty hair mask");
        assert_eq!(report.lod0_mask_px, 35_362);
        assert_eq!(report.lod1_mask_px, 35_260);
        assert_eq!(report.symmetric_difference_px, 850);
        assert_eq!(report.lod0_bbox, [96, 49, 410, 431]);
        assert_eq!(report.lod1_bbox, [96, 49, 409, 431]);
        assert_eq!(report.bbox_shift_px, [0, 0, -1, 0]);
        assert!(report.iou > 0.97, "hair silhouette IoU {}", report.iou);
        eprintln!(
            "G5_4_HAIR_LOD_CONTINUITY mask {}->{} inter {} union {} symdiff {} iou {:.6} bbox {:?}->{:?}",
            report.lod0_mask_px,
            report.lod1_mask_px,
            report.intersection_px,
            report.union_px,
            report.symmetric_difference_px,
            report.iou,
            report.lod0_bbox,
            report.lod1_bbox
        );
    }

    #[test]
    fn mc_tina_hair_lod0_vs_lod1_head_turn_frame9_silhouette_continuity() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-mc-tina-hair-round43");
        let baseline_path = dir.join("baseline-pose9.png");
        let lod0_path = dir.join("lod0-subdiv2-pose9.png");
        let lod1_path = dir.join("lod1-subdiv1-pose9.png");
        if !baseline_path.is_file() || !lod0_path.is_file() || !lod1_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping head-turn hair LOD silhouette continuity: round43 PNGs are absent"));
            return;
        }
        let (baseline, bw, bh) = load_rgba(&baseline_path).unwrap();
        let (lod0, w0, h0) = load_rgba(&lod0_path).unwrap();
        let (lod1, w1, h1) = load_rgba(&lod1_path).unwrap();
        assert_eq!((bw, bh), (512, 512));
        assert_eq!((w0, h0), (512, 512));
        assert_eq!((w1, h1), (512, 512));
        let report = compare_hair_lod_silhouettes(&lod0, &lod1, &baseline, 512, 512)
            .expect("pinned head-turn captures must yield a non-empty hair mask");
        assert_eq!(report.lod0_mask_px, 22_187);
        assert_eq!(report.lod1_mask_px, 22_134);
        assert_eq!(report.symmetric_difference_px, 439);
        assert_eq!(report.lod0_bbox, [54, 43, 298, 347]);
        assert_eq!(report.lod1_bbox, [54, 43, 298, 347]);
        assert_eq!(report.bbox_shift_px, [0, 0, 0, 0]);
        assert!(report.iou > 0.98, "head-turn hair silhouette IoU {}", report.iou);

        // Frame 9 is a real pose change: the groomless baseline differs from the
        // pinned neutral baseline by 116,686 RGB pixels.
        let neutral_path =
            root.join("port_mounts/persona-mc-tina-hair-round10/pinned-face-front-0k-baseline.png");
        if let Some((neutral, nw, nh)) = load_rgba(&neutral_path) {
            assert_eq!((nw, nh), (512, 512));
            let changed = neutral
                .chunks_exact(4)
                .zip(baseline.chunks_exact(4))
                .filter(|(left, right)| left[..3] != right[..3])
                .count();
            assert_eq!(changed, 116_686);
        }
        eprintln!(
            "G5_4_HAIR_LOD_POSE9 mask {}->{} inter {} union {} symdiff {} iou {:.6} bbox {:?} shift {:?}",
            report.lod0_mask_px,
            report.lod1_mask_px,
            report.intersection_px,
            report.union_px,
            report.symmetric_difference_px,
            report.iou,
            report.lod0_bbox,
            report.bbox_shift_px
        );
    }


    #[test]
    fn mc_tina_hair_lod0_vs_lod1_head_turn_frame27_silhouette_continuity() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("port_mounts/persona-mc-tina-hair-round43");
        let baseline_path = dir.join("baseline-pose27.png");
        let lod0_path = dir.join("lod0-subdiv2-pose27.png");
        let lod1_path = dir.join("lod1-subdiv1-pose27.png");
        if !baseline_path.is_file() || !lod0_path.is_file() || !lod1_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping head-turn frame27 hair LOD continuity: round43 PNGs are absent"));
            return;
        }
        let (baseline, bw, bh) = load_rgba(&baseline_path).unwrap();
        let (lod0, w0, h0) = load_rgba(&lod0_path).unwrap();
        let (lod1, w1, h1) = load_rgba(&lod1_path).unwrap();
        assert_eq!((bw, bh), (512, 512));
        assert_eq!((w0, h0), (512, 512));
        assert_eq!((w1, h1), (512, 512));
        let report = compare_hair_lod_silhouettes(&lod0, &lod1, &baseline, 512, 512)
            .expect("pinned frame27 captures must yield a non-empty hair mask");
        assert_eq!(report.lod0_mask_px, 22_642);
        assert_eq!(report.lod1_mask_px, 22_531);
        assert_eq!(report.intersection_px, 22_348);
        assert_eq!(report.union_px, 22_825);
        assert_eq!(report.symmetric_difference_px, 477);
        assert_eq!(report.lod0_bbox, [209, 43, 454, 345]);
        assert_eq!(report.lod1_bbox, [209, 43, 453, 345]);
        assert_eq!(report.bbox_shift_px, [0, 0, -1, 0]);
        assert!(report.iou > 0.97, "frame27 hair silhouette IoU {}", report.iou);
        if let Some((neutral, nw, nh)) = load_rgba(
            &root.join("port_mounts/persona-mc-tina-hair-round10/pinned-face-front-0k-baseline.png"),
        ) {
            assert_eq!((nw, nh), (512, 512));
            let changed = neutral
                .chunks_exact(4)
                .zip(baseline.chunks_exact(4))
                .filter(|(left, right)| left[..3] != right[..3])
                .count();
            assert_eq!(changed, 116_980);
        }
        eprintln!(
            "G5_4_HAIR_LOD_POSE27 mask {}->{} inter {} union {} symdiff {} iou {:.6} bbox {:?} shift {:?}",
            report.lod0_mask_px,
            report.lod1_mask_px,
            report.intersection_px,
            report.union_px,
            report.symmetric_difference_px,
            report.iou,
            report.lod0_bbox,
            report.bbox_shift_px
        );
    }

}
