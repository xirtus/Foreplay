// SPDX-License-Identifier: MPL-2.0
//! Cross-repo zero-copy binary bridge tests for `raysgauss::CausalSplat48` <->
//! `foreplay_render::gaussian_causal_splats::RelightableCausalSplat48` plus live Metal execution.

use std::fs;
use std::path::Path;

use bevy_math::{Quat, Vec3};
use foreplay_core::causal_field::{
    CausalClusterBinding16, ClusterProjectionDelta, ResponseCardId, ResponsePalette,
};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::gaussian_causal_splats::{
    CAUSAL_SPLAT48_BIN_HEADER_LEN, CAUSAL_SPLAT48_BIN_MAGIC, CAUSAL_SPLAT48_BIN_VERSION,
    CausalMaterialKind, CausalSplatBinError, RelightableCausalSplat48,
    RelightableCausalSplatPipeline, SplatRelightUniforms,
};
use foreplay_render::wgpu_backend::WgpuRenderDevice;
use wgpu::util::DeviceExt;

const COLMAP_BOX_POINTS_PATH: &str = "/tmp/hdr-gs-live/real/box/sparse/0/points3D.bin";
const PROOF_PNG_PATH: &str =
    "/Users/xmacbookm5/Projects/raysgauss/docs/maxvalue/amok-moonshot-w4/img/w4_s3_foreplay_causal_splat_bridge.png";

fn sample_splats() -> Vec<RelightableCausalSplat48> {
    vec![
        RelightableCausalSplat48::new(
            Vec3::new(-0.75, 0.35, -2.6),
            Quat::from_axis_angle(Vec3::Y, 0.45),
            Vec3::new(0.22, 0.14, 0.18),
            0.88,
            [0.82, 0.24, 0.16],
            Vec3::new(0.2, 0.85, 0.48).normalize(),
            0.42,
            0.08,
            0.15,
            0.10,
            0,
            [0.05, 0.01, 0.0],
            0x0003,
            1,
            CausalMaterialKind::Foliage,
        ),
        RelightableCausalSplat48::new(
            Vec3::new(0.15, 0.55, -2.2),
            Quat::from_axis_angle(Vec3::new(1.0, 1.0, 0.0).normalize(), 1.1),
            Vec3::new(0.26, 0.20, 0.16),
            0.92,
            [0.18, 0.68, 0.86],
            Vec3::new(-0.35, 0.72, 0.60).normalize(),
            0.25,
            0.65,
            0.40,
            0.55,
            1,
            [0.0, 0.02, 0.06],
            0x0011,
            0,
            CausalMaterialKind::WaterMist,
        ),
        RelightableCausalSplat48::new(
            Vec3::new(0.85, 0.20, -2.9),
            Quat::from_axis_angle(Vec3::Z, -0.7),
            Vec3::new(0.19, 0.28, 0.15),
            0.74,
            [0.92, 0.74, 0.22],
            Vec3::new(-0.6, 0.4, -0.7).normalize(),
            0.60,
            0.0,
            0.05,
            0.0,
            2,
            [0.35, 0.18, 0.04],
            0x0105,
            2,
            CausalMaterialKind::Debris,
        ),
    ]
}

#[test]
fn raw_and_framed_roundtrip_and_zero_copy_borrow() {
    let splats = sample_splats();

    // Ensure 4-byte aligned backing allocation via Vec<u32>.
    let raw_ref = RelightableCausalSplat48::to_raw_bytes(&splats);
    assert_eq!(raw_ref.len(), splats.len() * 48);
    assert_eq!(raw_ref.as_ptr() as usize, splats.as_ptr() as usize);

    let borrowed =
        RelightableCausalSplat48::slice_from_raw_bytes(raw_ref).expect("zero-copy raw borrow");
    assert_eq!(borrowed.len(), splats.len());
    assert_eq!(
        borrowed.as_ptr() as usize,
        raw_ref.as_ptr() as usize,
        "slice_from_raw_bytes must return a zero-copy borrow of aligned input bytes"
    );
    assert_eq!(borrowed, splats.as_slice());

    let decoded_raw =
        RelightableCausalSplat48::from_bin_bytes(raw_ref).expect("raw decode succeeds");
    assert_eq!(decoded_raw, splats);

    // Framed FPCSPL48 roundtrip
    let framed = RelightableCausalSplat48::to_framed_bin_bytes(&splats);
    assert_eq!(framed.len(), CAUSAL_SPLAT48_BIN_HEADER_LEN + splats.len() * 48);
    assert_eq!(&framed[..8], CAUSAL_SPLAT48_BIN_MAGIC);
    assert_eq!(
        u32::from_le_bytes(framed[8..12].try_into().unwrap()),
        CAUSAL_SPLAT48_BIN_VERSION
    );
    assert_eq!(
        u32::from_le_bytes(framed[12..16].try_into().unwrap()),
        splats.len() as u32
    );
    assert_eq!(&framed[16..], raw_ref);

    let decoded_framed =
        RelightableCausalSplat48::from_bin_bytes(&framed).expect("framed decode succeeds");
    assert_eq!(decoded_framed, splats);
}

#[test]
fn unaligned_pointer_fallback_and_rejection_paths() {
    let splats = sample_splats();
    let raw = RelightableCausalSplat48::to_raw_bytes(&splats);

    // Shift by 1 byte inside an aligned Vec<u32> to guarantee non-4-byte alignment.
    let mut padded_raw = vec![0_u8; raw.len() + 4];
    padded_raw[1..1 + raw.len()].copy_from_slice(raw);
    let unaligned_raw = &padded_raw[1..1 + raw.len()];
    assert_ne!(unaligned_raw.as_ptr() as usize % 4, 0);

    assert_eq!(
        RelightableCausalSplat48::slice_from_raw_bytes(unaligned_raw),
        Err(CausalSplatBinError::UnalignedPointer)
    );
    let decoded = RelightableCausalSplat48::from_bin_bytes(unaligned_raw)
        .expect("from_bin_bytes must safely copy unaligned raw payloads");
    assert_eq!(decoded, splats);

    // Unaligned framed payload
    let framed = RelightableCausalSplat48::to_framed_bin_bytes(&splats);
    let mut padded_framed = vec![0_u8; framed.len() + 4];
    padded_framed[1..1 + framed.len()].copy_from_slice(&framed);
    let unaligned_framed = &padded_framed[1..1 + framed.len()];
    assert_ne!(unaligned_framed.as_ptr() as usize % 4, 0);
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(unaligned_framed)
            .expect("from_bin_bytes must safely copy unaligned framed payloads"),
        splats
    );

    // Empty inputs
    assert_eq!(
        RelightableCausalSplat48::slice_from_raw_bytes(&[]),
        Err(CausalSplatBinError::Empty)
    );
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&[]),
        Err(CausalSplatBinError::Empty)
    );
    let empty_framed = RelightableCausalSplat48::to_framed_bin_bytes(&[]);
    assert_eq!(empty_framed.len(), CAUSAL_SPLAT48_BIN_HEADER_LEN);
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&empty_framed),
        Err(CausalSplatBinError::Empty)
    );

    // Misaligned lengths (including 16-byte non-magic buffer)
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&[0_u8; 16]),
        Err(CausalSplatBinError::MisalignedLength(16))
    );
    assert_eq!(
        RelightableCausalSplat48::slice_from_raw_bytes(&[0_u8; 47]),
        Err(CausalSplatBinError::MisalignedLength(47))
    );
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&raw[..49]),
        Err(CausalSplatBinError::MisalignedLength(49))
    );
    let mut bad_framed_len = framed.clone();
    bad_framed_len.push(0xAA);
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&bad_framed_len),
        Err(CausalSplatBinError::MisalignedLength(raw.len() + 1))
    );

    // Truncated & bad-version headers
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(CAUSAL_SPLAT48_BIN_MAGIC),
        Err(CausalSplatBinError::BadHeader)
    );
    let mut trunc_hdr = Vec::from(&CAUSAL_SPLAT48_BIN_MAGIC[..]);
    trunc_hdr.extend_from_slice(&CAUSAL_SPLAT48_BIN_VERSION.to_le_bytes());
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&trunc_hdr),
        Err(CausalSplatBinError::BadHeader)
    );

    let mut bad_ver = framed.clone();
    bad_ver[8..12].copy_from_slice(&2_u32.to_le_bytes());
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&bad_ver),
        Err(CausalSplatBinError::BadHeader)
    );

    // Count mismatch
    let mut bad_count = framed.clone();
    bad_count[12..16].copy_from_slice(&((splats.len() + 1) as u32).to_le_bytes());
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&bad_count),
        Err(CausalSplatBinError::CountMismatch {
            expected: splats.len() + 1,
            actual: splats.len(),
        })
    );
    let mut zero_count_with_payload = framed.clone();
    zero_count_with_payload[12..16].copy_from_slice(&0_u32.to_le_bytes());
    assert_eq!(
        RelightableCausalSplat48::from_bin_bytes(&zero_count_with_payload),
        Err(CausalSplatBinError::CountMismatch {
            expected: 0,
            actual: splats.len(),
        })
    );

    // Error trait & Display formatting check
    let err: &dyn std::error::Error = &CausalSplatBinError::NonFiniteSplat { index: 7 };
    assert!(err.to_string().contains('7'));
}

#[test]
fn rejects_non_finite_positions_and_fp16_scales_or_opacity() {
    for bad_pos in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for axis in 0..3 {
            let mut splats = sample_splats();
            splats[1].pos_xyz[axis] = bad_pos;
            let raw = RelightableCausalSplat48::to_raw_bytes(&splats);
            assert_eq!(
                RelightableCausalSplat48::slice_from_raw_bytes(raw),
                Err(CausalSplatBinError::NonFiniteSplat { index: 1 })
            );
            assert_eq!(
                RelightableCausalSplat48::from_bin_bytes(raw),
                Err(CausalSplatBinError::NonFiniteSplat { index: 1 })
            );
            let framed = RelightableCausalSplat48::to_framed_bin_bytes(&splats);
            assert_eq!(
                RelightableCausalSplat48::from_bin_bytes(&framed),
                Err(CausalSplatBinError::NonFiniteSplat { index: 1 })
            );
        }
    }

    // IEEE-754 binary16 exponent == 0x1F encodes +Inf (0x7C00), -Inf (0xFC00), NaN (0x7E00).
    for bad_h16 in [0x7C00_u16, 0xFC00_u16, 0x7E00_u16, 0x7FFF_u16] {
        for word_idx in 0..2 {
            for shift in [0_u32, 16_u32] {
                let mut splats = sample_splats();
                let mask = !(0xFFFF_u32 << shift);
                splats[2].scale_opacity_fp16[word_idx] =
                    (splats[2].scale_opacity_fp16[word_idx] & mask) | (u32::from(bad_h16) << shift);
                let raw = RelightableCausalSplat48::to_raw_bytes(&splats);
                assert_eq!(
                    RelightableCausalSplat48::slice_from_raw_bytes(raw),
                    Err(CausalSplatBinError::NonFiniteSplat { index: 2 })
                );
                let mut unaligned = vec![0_u8; raw.len() + 3];
                unaligned[1..1 + raw.len()].copy_from_slice(raw);
                assert_eq!(
                    RelightableCausalSplat48::from_bin_bytes(&unaligned[1..1 + raw.len()]),
                    Err(CausalSplatBinError::NonFiniteSplat { index: 2 })
                );
            }
        }
    }

    // RG11B10F 5-bit exponent == 0x1F encodes Inf (mant == 0) or NaN (mant != 0)
    // in R (bits 6..11), G (bits 17..22), and B (bits 27..32).
    let bad_rg11b10_words = [
        0x7C0_u32,         // R = +Inf
        0x7C1_u32,         // R = NaN
        0x7C0_u32 << 11,   // G = +Inf
        0x7E0_u32 << 11,   // G = NaN
        0x3E0_u32 << 22,   // B = +Inf
        0x3E1_u32 << 22,   // B = NaN
        0xFFFF_FFFF_u32,   // all lanes NaN
    ];
    for field in 0..2 {
        for bad_word in bad_rg11b10_words {
            let mut splats = sample_splats();
            if field == 0 {
                splats[1].albedo_rg11b10_wet = bad_word;
            } else {
                splats[1].emissive_rg11b10 = bad_word;
            }
            let raw = RelightableCausalSplat48::to_raw_bytes(&splats);
            assert_eq!(
                RelightableCausalSplat48::slice_from_raw_bytes(raw),
                Err(CausalSplatBinError::NonFiniteSplat { index: 1 })
            );
            assert_eq!(
                RelightableCausalSplat48::from_bin_bytes(raw),
                Err(CausalSplatBinError::NonFiniteSplat { index: 1 })
            );
            let mut unaligned = vec![0_u8; raw.len() + 3];
            unaligned[1..1 + raw.len()].copy_from_slice(raw);
            assert_eq!(
                RelightableCausalSplat48::from_bin_bytes(&unaligned[1..1 + raw.len()]),
                Err(CausalSplatBinError::NonFiniteSplat { index: 1 })
            );
            let framed = RelightableCausalSplat48::to_framed_bin_bytes(&splats);
            assert_eq!(
                RelightableCausalSplat48::from_bin_bytes(&framed),
                Err(CausalSplatBinError::NonFiniteSplat { index: 1 })
            );
        }
    }
}

/// Independent reference encoder mirroring `raysgauss_core::CausalSplat48` byte-for-byte.
fn encode_raysgauss_reference_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16).max(1)
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u32) << 10;
        let h_mant = mant >> 13;
        let rem = mant & 0x1FFF;
        let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0));
        return sign | ((h_exp + h_mant + round) as u16);
    }
    sign
}

fn encode_raysgauss_reference_bytes(
    pos: [f32; 3],
    quat_xyzw: [f32; 4],
    scale: [f32; 3],
    opacity: f32,
    albedo: [f32; 3],
    normal: [f32; 3],
    pbr: [f32; 4],
    cluster_binding_idx: u32,
    emissive: [f32; 3],
    flags: u16,
    lod: u8,
    material_kind_u8: u8,
) -> [u8; 48] {
    let qn = Quat::from_array(quat_xyzw).normalize();
    let mut comps = [qn.x, qn.y, qn.z, qn.w];
    let mut largest = 0usize;
    for i in 1..4 {
        if comps[i].abs() > comps[largest].abs() {
            largest = i;
        }
    }
    if comps[largest] < 0.0 {
        for c in &mut comps {
            *c = -*c;
        }
    }
    let mut small = [0.0_f32; 3];
    let mut cur = 0usize;
    for (i, &c) in comps.iter().enumerate() {
        if i != largest {
            small[cur] = c;
            cur += 1;
        }
    }
    let q10 = |v: f32| -> u32 {
        (((v * std::f32::consts::SQRT_2).clamp(-1.0, 1.0) * 511.0 + 511.0).round() as i32)
            .clamp(0, 1022) as u32
    };
    let rot_spz_u32 = q10(small[0]) | (q10(small[1]) << 10) | (q10(small[2]) << 20) | ((largest as u32) << 30);

    let f16x2 = |a: f32, b: f32| -> u32 {
        u32::from(encode_raysgauss_reference_f16(a))
            | (u32::from(encode_raysgauss_reference_f16(b)) << 16)
    };
    let rg11b10 = |rgb: [f32; 3]| -> u32 {
        let u15 = |c: f32| u32::from(encode_raysgauss_reference_f16(c.clamp(0.0, 65024.0)) & 0x7FFF);
        ((u15(rgb[0]) >> 4) & 0x7FF)
            | (((u15(rgb[1]) >> 4) & 0x7FF) << 11)
            | (((u15(rgb[2]) >> 5) & 0x3FF) << 22)
    };
    let n = Vec3::from_array(normal).normalize();
    let l1 = (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-6);
    let (mut ox, mut oy) = (n.x / l1, n.y / l1);
    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let (nx, ny) = ((1.0 - oy.abs()) * sx, (1.0 - ox.abs()) * sy);
        ox = nx;
        oy = ny;
    }
    let ix = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let iy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let normal_oct = u32::from(ix) | (u32::from(iy) << 16);

    let q8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
    let pbr_u8x4 = q8(pbr[0]) | (q8(pbr[1]) << 8) | (q8(pbr[2]) << 16) | (q8(pbr[3]) << 24);
    let flags_lod =
        u32::from(flags) | (u32::from(lod) << 16) | (u32::from(material_kind_u8) << 24);

    let mut out = [0_u8; 48];
    out[0..4].copy_from_slice(&pos[0].to_le_bytes());
    out[4..8].copy_from_slice(&pos[1].to_le_bytes());
    out[8..12].copy_from_slice(&pos[2].to_le_bytes());
    out[12..16].copy_from_slice(&rot_spz_u32.to_le_bytes());
    out[16..20].copy_from_slice(&f16x2(scale[0], scale[1]).to_le_bytes());
    out[20..24].copy_from_slice(&f16x2(scale[2], opacity).to_le_bytes());
    out[24..28].copy_from_slice(&rg11b10(albedo).to_le_bytes());
    out[28..32].copy_from_slice(&normal_oct.to_le_bytes());
    out[32..36].copy_from_slice(&pbr_u8x4.to_le_bytes());
    out[36..40].copy_from_slice(&cluster_binding_idx.to_le_bytes());
    out[40..44].copy_from_slice(&rg11b10(emissive).to_le_bytes());
    out[44..48].copy_from_slice(&flags_lod.to_le_bytes());
    out
}

#[test]
fn byte_level_parity_with_raysgauss_causal_splat48_layout() {
    let pos = [1.25_f32, -2.5, 3.75];
    let quat = Quat::from_axis_angle(Vec3::new(0.3, -0.8, 0.5).normalize(), 1.9);
    let scale = [0.25_f32, 0.5, 0.125];
    let opacity = 0.75_f32;
    let albedo = [0.85_f32, 0.42, 0.19];
    let normal = Vec3::new(0.25, -0.45, -0.85).normalize();
    let pbr = [0.35_f32, 0.8, 0.2, 0.6];
    let cluster_idx = 42_u32;
    let emissive = [0.5_f32, 1.5, 0.25];
    let flags = 0x1234_u16;
    let lod = 3_u8;
    let mat = CausalMaterialKind::Smoke;

    let rg_bytes = encode_raysgauss_reference_bytes(
        pos,
        quat.to_array(),
        scale,
        opacity,
        albedo,
        normal.to_array(),
        pbr,
        cluster_idx,
        emissive,
        flags,
        lod,
        mat as u8,
    );

    let fp_splat = RelightableCausalSplat48::new(
        Vec3::from_array(pos),
        quat,
        Vec3::from_array(scale),
        opacity,
        albedo,
        normal,
        pbr[0],
        pbr[1],
        pbr[2],
        pbr[3],
        cluster_idx,
        emissive,
        flags,
        lod,
        mat,
    );

    assert_eq!(
        RelightableCausalSplat48::to_raw_bytes(&[fp_splat]),
        &rg_bytes[..],
        "RelightableCausalSplat48 must match raysgauss CausalSplat48 bit-for-bit"
    );

    let decoded = RelightableCausalSplat48::from_bin_bytes(&rg_bytes)
        .expect("decode raysgauss-encoded 48-byte record");
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0], fp_splat);
    assert_eq!(decoded[0].cluster_binding_idx, cluster_idx);
    assert_eq!(decoded[0].material_kind(), mat);
    assert!((decoded[0].position() - Vec3::from_array(pos)).length() < 1e-6);
    assert!((decoded[0].opacity() - opacity).abs() < 1e-3);
    assert!((decoded[0].normal() - normal).length() < 1e-3);
}

/// Parses COLMAP `points3D.bin` into `RelightableCausalSplat48` records (zero external deps).
fn load_colmap_points3d_as_splats(path: &Path, max_splats: usize) -> Option<(Vec<RelightableCausalSplat48>, Vec3, f32)> {
    let data = fs::read(path).ok()?;
    if data.len() < 8 {
        return None;
    }
    let total_points = u64::from_le_bytes(data[0..8].try_into().ok()?) as usize;
    let mut off = 8usize;
    let mut raw_pts = Vec::with_capacity(total_points.min(max_splats * 2));
    for _ in 0..total_points {
        if off + 43 > data.len() {
            break;
        }
        // point3D_id: u64 (8B), xyz: [f64; 3] (24B), rgb: [u8; 3] (3B), error: f64 (8B)
        let x = f64::from_le_bytes(data[off + 8..off + 16].try_into().ok()?) as f32;
        let y = f64::from_le_bytes(data[off + 16..off + 24].try_into().ok()?) as f32;
        let z = f64::from_le_bytes(data[off + 24..off + 32].try_into().ok()?) as f32;
        let r = data[off + 32] as f32 / 255.0;
        let g = data[off + 33] as f32 / 255.0;
        let b = data[off + 34] as f32 / 255.0;
        off += 43;
        if off + 8 > data.len() {
            break;
        }
        let track_len = u64::from_le_bytes(data[off..off + 8].try_into().ok()?) as usize;
        off += 8;
        let track_bytes = track_len.checked_mul(8)?;
        if off + track_bytes > data.len() {
            break;
        }
        off += track_bytes;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            raw_pts.push((Vec3::new(x, y, z), [r, g, b]));
        }
    }
    if raw_pts.is_empty() {
        return None;
    }

    // Center & robust-radius frame using median-ish bounds (trim 5% outliers).
    let mut xs: Vec<f32> = raw_pts.iter().map(|p| p.0.x).collect();
    let mut ys: Vec<f32> = raw_pts.iter().map(|p| p.0.y).collect();
    let mut zs: Vec<f32> = raw_pts.iter().map(|p| p.0.z).collect();
    xs.sort_by(f32::total_cmp);
    ys.sort_by(f32::total_cmp);
    zs.sort_by(f32::total_cmp);
    let mid = xs.len() / 2;
    let center = Vec3::new(xs[mid], ys[mid], zs[mid]);
    let lo = xs.len() / 20;
    let hi = xs.len().saturating_sub(lo + 1);
    let span = Vec3::new(xs[hi] - xs[lo], ys[hi] - ys[lo], zs[hi] - zs[lo]);
    let max_span = span.x.max(span.y).max(span.z).max(1e-3);
    let norm_scale = 2.6 / max_span;

    let step = (raw_pts.len() / max_splats).max(1);
    let mut splats = Vec::with_capacity(max_splats.min(raw_pts.len()));
    for (idx, (p, rgb)) in raw_pts.iter().step_by(step).take(max_splats).enumerate() {
        let local = (*p - center) * norm_scale;
        if local.length() > 3.2 {
            continue;
        }
        // Convert sRGB bytes -> linear HDR albedo.
        let lin = [rgb[0].powf(2.2), rgb[1].powf(2.2), rgb[2].powf(2.2)];
        let n = (-local).normalize_or(Vec3::Y);
        splats.push(RelightableCausalSplat48::new(
            local,
            Quat::IDENTITY,
            Vec3::splat(0.055),
            0.90,
            lin,
            n,
            0.55,
            0.05,
            0.0,
            0.0,
            idx as u32,
            [0.0, 0.0, 0.0],
            1,
            0,
            CausalMaterialKind::Debris,
        ));
    }
    if splats.is_empty() {
        return None;
    }
    Some((splats, Vec3::ZERO, 2.2))
}

fn build_fallback_fixture_splats() -> (Vec<RelightableCausalSplat48>, Vec3, f32) {
    let count = 768usize;
    let mut splats = Vec::with_capacity(count);
    for i in 0..count {
        let t = i as f32;
        let phi = t * 2.399_963_2;
        let y = -0.9 + 1.8 * (t / count as f32);
        let r = 0.25 + 0.95 * (1.0 - y * y * 0.55).max(0.2);
        let pos = Vec3::new(phi.cos() * r, y, phi.sin() * r);
        let color = [
            0.35 + 0.55 * (0.5 + 0.5 * (phi).cos()),
            0.30 + 0.55 * (0.5 + 0.5 * (y * 2.0).sin()),
            0.35 + 0.55 * (0.5 + 0.5 * (phi).sin()),
        ];
        splats.push(RelightableCausalSplat48::new(
            pos,
            Quat::from_axis_angle(Vec3::Y, phi * 0.5),
            Vec3::new(0.11, 0.09, 0.09),
            0.88,
            color,
            pos.normalize_or(Vec3::Y),
            0.40,
            0.15,
            0.20,
            0.15,
            i as u32,
            [color[0] * 0.08, color[1] * 0.08, color[2] * 0.08],
            1,
            0,
            CausalMaterialKind::Foliage,
        ));
    }
    (splats, Vec3::ZERO, 2.6)
}

fn tonemap_to_srgb_u8(v: f32) -> u8 {
    let x = (v.max(0.0) / (1.0 + v.max(0.0))).clamp(0.0, 1.0);
    let srgb = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

#[test]
fn metal_live_causal_splat48_bin_bridge_render_and_proof_png() {
    let dev_wrap = WgpuRenderDevice::new_or_fallback();
    let Some((device, queue)) = dev_wrap.device().zip(dev_wrap.queue()) else {
        eprintln!("No hardware wgpu adapter available; skipping live Metal test.");
        return;
    };

    let (source_label, rest_splats, target, cam_dist) =
        match load_colmap_points3d_as_splats(Path::new(COLMAP_BOX_POINTS_PATH), 2048) {
            Some((pts, center, dist)) => ("colmap_box_points3D.bin", pts, center, dist),
            None => {
                let (pts, center, dist) = build_fallback_fixture_splats();
                ("synthetic_spiral_fixture", pts, center, dist)
            }
        };

    // Roundtrip through both raw N*48 B and framed FPCSPL48 streams before GPU upload.
    let raw_bytes = RelightableCausalSplat48::to_raw_bytes(&rest_splats);
    let raw_decoded =
        RelightableCausalSplat48::from_bin_bytes(raw_bytes).expect("ingest raw binary splats");
    let framed_bytes = RelightableCausalSplat48::to_framed_bin_bytes(&raw_decoded);
    let ingested_splats =
        RelightableCausalSplat48::from_bin_bytes(&framed_bytes).expect("ingest framed binary splats");
    assert_eq!(ingested_splats, rest_splats);

    let count = ingested_splats.len();
    let cards = ResponsePalette::curated_default().gpu_cards();
    let deltas = vec![ClusterProjectionDelta::identity()];
    let bindings: Vec<CausalClusterBinding16> = (0..count)
        .map(|i| {
            CausalClusterBinding16::new(
                0,
                ResponseCardId::DryTimber.as_u16(),
                0,
                0.5,
                1.0,
                ingested_splats[i].position().clamp(Vec3::splat(-1.0), Vec3::splat(1.0)),
                0,
            )
        })
        .collect();

    const W: u32 = 320;
    const H: u32 = 180;
    let mut camera = PerspectiveCamera3D::new(
        target + Vec3::new(cam_dist * 0.55, cam_dist * 0.35, cam_dist),
        52.0,
        W as f32 / H as f32,
    );
    camera.look_at(target, Vec3::Y);
    let relight_u = SplatRelightUniforms {
        sun_dir_intensity: [0.45, 0.72, 0.52, 2.8],
        sun_color_ambient: [1.0, 0.96, 0.90, 0.45],
        haar_nrc_indirect: [0.22, 0.28, 0.36, 0.9],
        camera_pos_count: [
            camera.position.x,
            camera.position.y,
            camera.position.z,
            count as f32,
        ],
    };

    let pipeline = RelightableCausalSplatPipeline::new(device);
    let frame1 = pipeline
        .execute_frame(
            device,
            queue,
            &ingested_splats,
            &bindings,
            &deltas,
            &cards,
            &relight_u,
            &camera,
            W,
            H,
            None,
        )
        .expect("live Metal RelightableCausalSplatPipeline frame 1");

    let mut non_finite_pixels = 0usize;
    let mut lit_pixels = 0usize;
    for px in &frame1.hdr_rgba {
        if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() || !px[3].is_finite() {
            non_finite_pixels += 1;
        }
        if px[0] + px[1] + px[2] > 1e-4 {
            lit_pixels += 1;
        }
    }
    assert_eq!(non_finite_pixels, 0, "rendered HDR frame must contain zero NaN/Inf");
    assert!(lit_pixels > 100, "expected substantial lit coverage, got {lit_pixels}");
    assert!(frame1.total_tile_pairs > 0);
    assert!(frame1.total_hdr_energy > 10.0);

    // Frame 2 zero-readback rerun reusing persistent scene GPU buffers.
    // Note: encode_frame_zero_readback / BinnedRadixRasterizer currently allocates transient
    // per-dispatch scratch buffers internally; we record the exact live buffer counter delta.
    let rest_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bridge_rest"),
        contents: RelightableCausalSplat48::to_raw_bytes(&ingested_splats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let live_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bridge_live"),
        contents: RelightableCausalSplat48::to_raw_bytes(&ingested_splats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bindings_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bridge_bindings"),
        contents: bytemuck::cast_slice(&bindings),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let deltas_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bridge_deltas"),
        contents: bytemuck::cast_slice(&deltas),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let cards_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("bridge_cards"),
        contents: bytemuck::cast_slice(&cards),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bridge_hdr"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let before_counters = device.get_internal_counters();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    for _ in 0..2 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bridge_reuse_enc"),
        });
        let _meta = pipeline.encode_frame_zero_readback(
            device,
            &mut enc,
            &rest_buf,
            &live_buf,
            &bindings_buf,
            &deltas_buf,
            &cards_buf,
            &relight_u,
            &camera,
            W,
            H,
            count as u32,
            None,
            &hdr_view,
            None,
        );
        queue.submit(Some(enc.finish()));
    }
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("Metal poll");
    let validation_err = pollster::block_on(scope.pop());
    assert!(
        validation_err.is_none(),
        "frame-2 buffer-reuse zero-readback pass produced validation error: {validation_err:?}"
    );
    let after_counters = device.get_internal_counters();
    let live_buf_delta = after_counters.hal.buffers.read() as i64
        - before_counters.hal.buffers.read() as i64;

    // Write rendered proof PNG.
    let out_path = Path::new(PROOF_PNG_PATH);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create proof PNG directory");
    }
    let mut rgb = Vec::with_capacity((W * H * 3) as usize);
    for px in &frame1.hdr_rgba {
        // Subtle dark studio background where transmittance stays high.
        let t = px[3].clamp(0.0, 1.0);
        let r = px[0] + t * 0.018;
        let g = px[1] + t * 0.022;
        let b = px[2] + t * 0.032;
        rgb.push(tonemap_to_srgb_u8(r));
        rgb.push(tonemap_to_srgb_u8(g));
        rgb.push(tonemap_to_srgb_u8(b));
    }
    image::RgbImage::from_raw(W, H, rgb)
        .expect("valid RGB buffer")
        .save(out_path)
        .expect("save Metal proof PNG");

    eprintln!(
        "W4-S3 Metal bridge OK: source={source_label} splats={count} res={W}x{H} \
         lit_pixels={lit_pixels}/{} ({:.1}%) non_finite={non_finite_pixels} \
         tile_pairs={} total_hdr_energy={:.2} min_T={:.4} max_T={:.4} \
         gpu_ms={:.3} live_buf_delta={live_buf_delta} png={PROOF_PNG_PATH}",
        (W * H) as usize,
        100.0 * lit_pixels as f64 / (W * H) as f64,
        frame1.total_tile_pairs,
        frame1.total_hdr_energy,
        frame1.min_transmittance,
        frame1.max_transmittance,
        frame1.total_gpu_ms,
    );
}
