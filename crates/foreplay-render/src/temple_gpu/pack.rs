//! Host-side scene cooker. All offsets below are u32 words. The reference
//! stores continuous quantities before half, integer or normalized packing.
use crate::ntc::f32_to_f16_bits as half;
use std::f32::consts::TAU;

fn pair(a: f32, b: f32) -> u32 {
    u32::from(half(a)) | (u32::from(half(b)) << 16)
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn noise(seed: u32, i: usize) -> f32 {
    (hash(seed ^ i as u32) >> 8) as f32 / 16777216.0
}

/// Stable 32 KiB upload, independent of frame and viewport.
pub fn pack_banks(seed: u32) -> [u32; 8192] {
    let mut banks = [0; 8192];
    fill(seed, &mut banks, &mut []);
    banks
}

/// The reference starts with the 512 original f32 synthesis/motion words,
/// then has 4096 detail, 3072 material, 2048 light, 4096 ocean, 360 joint,
/// 2048 Bézier and 1477 meshlet words. Only topology/colour codes are discrete.
pub fn pack_reference(seed: u32) -> Vec<u32> {
    let mut buffer = vec![0; 17709];
    let mut banks = [0; 8192];
    fill(seed, &mut banks, &mut buffer[512..]);
    buffer[..512].copy_from_slice(&banks[7680..]);
    buffer
}

fn fill(seed: u32, b: &mut [u32], reference: &mut [u32]) {
    let rand = |i| noise(seed, i);
    // Detail: independent grains, 8 palettes of 16 shades, luma and flow.
    let colors = [
        [0.20, 0.29, 0.33],
        [0.27, 0.48, 0.26],
        [0.51, 0.30, 0.18],
        [0.13, 0.31, 0.25],
        [0.77, 0.52, 0.23],
        [0.61, 0.19, 0.14],
        [0.08, 0.44, 0.49],
        [0.74, 0.73, 0.59],
    ];
    for (i, dst) in b[..1024].iter_mut().enumerate() {
        let mut rgba = [0.0; 4];
        for (j, c) in rgba.iter_mut().enumerate() {
            let k = i * 4 + j;
            let x = (k % 32) as f32 / 16.0 - 1.0;
            let y = (k / 32 % 32) as f32 / 16.0 - 1.0;
            *c = match i {
                0..512 => rand(k),
                512..640 => {
                    if j == 3 {
                        0.4 + rand(k) * 0.55
                    } else {
                        colors[(i - 512) / 16][j] * (0.70 + 0.037 * (i % 16) as f32)
                    }
                }
                640..896 => (0.56 + 0.28 * (1.0 - x * x - y * y).max(0.0).sqrt() - 0.23 * x
                    + 0.16 * y)
                    .clamp(0.0, 1.0),
                _ => 0.5 + 0.47 * (TAU * (x + 0.25 * y + j as f32 * 0.43)).sin(),
            };
            if !reference.is_empty() {
                reference[k] = c.to_bits();
            }
        }
        *dst = u32::from_le_bytes(rgba.map(|c| (c * 255.0).round() as u8));
    }
    // Two dense 760-coefficient KANs. The remaining 440 scalars in each
    // 2400-byte slot hold a 20×11 two-axis cloth/bronze response LUT.
    let mut write = |i: usize, a: f32, d: f32| {
        b[1024 + i] = pair(a, d);
        if !reference.is_empty() {
            reference[4096 + 2 * i] = a.to_bits();
            reference[4096 + 2 * i + 1] = d.to_bits();
        }
    };
    let fitted = super::fit::materials(seed);
    for slot in 0..2 {
        for (i, pair) in fitted.kan[slot].chunks_exact(2).enumerate() {
            write(slot * 600 + i, pair[0], pair[1]);
        }
        for i in 0..220 {
            let u = (i % 20) as f32 / 19.0;
            let v = (i / 20) as f32 / 10.0;
            write(
                slot * 600 + 380 + i,
                0.8 + 0.2 * u + 0.12 * v,
                (1.0 - v).powi(4) * (0.2 + 0.8 * u),
            );
        }
    }
    // Two bicubic patches for each of six surfaces and the sky fill
    // the last 336 words. Both halves agree exactly on their common edge.
    for (i, pair) in fitted
        .rgb
        .as_flattened()
        .as_flattened()
        .chunks_exact(2)
        .enumerate()
    {
        write(1200 + i, pair[0], pair[1]);
    }
    // 16 spherical Gaussian lights: center xyz, concentration, power and range.
    for i in 0..16 {
        let side = if i < 8 { -1.0 } else { 1.0 };
        let row = i % 8;
        let z = [22.0, 15.0, 9.0, 5.0, 1.0, -3.0, -7.0, -11.0][row];
        write(1536 + i * 3, side * if row < 2 { 1.75 } else { 5.2 }, 3.8);
        write(1537 + i * 3, z, 1.6 + rand(i));
        write(1538 + i * 3, 14.0, 10.0);
    }
    // 8×16 spatial probes. Per-channel c0, tangent, vertical, ZH2.
    for i in 0..128 {
        let x = (i % 8) as f32 / 7.0;
        let z = (i / 8) as f32 / 15.0;
        for c in 0..3 {
            let k = 1536 + 48 + 6 * i + 2 * c;
            write(
                k,
                [0.43, 0.55, 0.64][c] * (0.7 + 0.25 * z + 0.15 * x),
                0.06 * (x - 0.5),
            );
            write(
                k + 1,
                [0.20, 0.21, 0.19][c] + 0.06 * z,
                0.025 + rand(k) * 0.025,
            );
        }
    }
    // 16 pairs of x/z half spaces framing soft shadow footprints.
    for i in 0..16 {
        let side = if i < 8 { -1.0 } else { 1.0 };
        let row = i % 8;
        let z = [22.0, 15.0, 9.0, 5.0, 1.0, -3.0, -7.0, -11.0][row];
        let x = if row < 2 { 1.75 } else { 6.2 };
        let width = if row < 2 { 0.12 } else { 0.56 };
        let off = 1536 + 816 + i * 8;
        write(off, side, 0.0);
        write(off + 1, 0.0, -x);
        write(off + 2, width, 2.0);
        write(off + 3, 0.35, 0.62);
        write(off + 4, 0.0, 0.0);
        write(off + 5, 1.0, -z);
        write(off + 6, width, 0.65);
        write(off + 7, -0.14, 0.44);
    }
    for i in 0..80 {
        let t = i as f32 / 79.0;
        write(
            1536 + 944 + i,
            0.92 + 0.13 * (TAU * t * 0.58).sin(),
            0.08 * (1.0 - t),
        );
    }
    // 64×32 directed wave seeds. The shader pairs opposite frequencies
    // before the inverse transform. DC and Nyquist bins have zero amplitude.
    for i in 0..2048 {
        let x = ((i % 64 + 32) % 64) as f32 - 32.0;
        let z = ((i / 64 + 16) % 32) as f32 - 16.0;
        let k = x * x + z * z;
        let energy = if k == 0.0 || x == -32.0 || z == -16.0 {
            0.0
        } else {
            0.24 * (-2.5 / k).exp() * (0.18 + (0.4 * x + 0.92 * z).powi(2) / k) / (k + 1.0)
        };
        let (s, c) = (TAU * rand(11500 + i)).sin_cos();
        b[3584 + i] = pair(c * energy, s * energy);
        if !reference.is_empty() {
            reference[9216 + i * 2] = (c * energy).to_bits();
            reference[9217 + i * 2] = (s * energy).to_bits();
        }
    }
    let geom = reference.get_mut(13312..).unwrap_or_default();
    geometry(seed, &mut b[5632..7680], geom);
    modes(seed, &mut b[7680..]);
}

fn geometry(seed: u32, b: &mut [u32], reference: &mut [u32]) {
    let rand = |i| noise(seed ^ 0xa56712, i);
    // Octahedral swing, signed twist, root-space translation. 12 body
    // joints + an 8×6 cape rig driven at evaluation time.
    for i in 0..60 {
        let (x, y, z) = if i < 12 {
            [
                (0.0, 1.68, 0.0),
                (0.0, 1.32, 0.0),
                (-0.24, 1.39, 0.0),
                (0.24, 1.39, 0.0),
                (-0.34, 1.08, 0.0),
                (0.34, 1.08, 0.0),
                (-0.14, 0.77, 0.0),
                (0.14, 0.77, 0.0),
                (-0.15, 0.49, 0.0),
                (0.15, 0.49, 0.0),
                (-0.16, 0.17, 0.0),
                (0.16, 0.17, 0.0),
            ][i]
        } else {
            let u = ((i - 12) % 8) as f32 / 7.0 - 0.5;
            let v = ((i - 12) / 8) as f32 / 5.0;
            (u * (0.64 + 0.59 * v), 1.46 - 1.05 * v, 0.16 + v * 0.22)
        };
        let to_i16 = |x: f32| ((x * 16384.0).round() as i16 as u16) as u32;
        let swing_x = 0.5 + 0.12 * x;
        let swing_y = 0.5 + 0.08 * (y - 1.0);
        let twist = (rand(i) - 0.5) * 0.25;
        b[3 * i] = (swing_x * 65535.0) as u32 | (((swing_y * 65535.0) as u32) << 16);
        b[3 * i + 1] = to_i16(twist) | (to_i16(x) << 16);
        b[3 * i + 2] = to_i16(y) | (to_i16(z) << 16);
        if !reference.is_empty() {
            reference[6 * i..6 * i + 6]
                .copy_from_slice(&[swing_x, swing_y, twist, x, y, z].map(f32::to_bits));
        }
    }
    // World-space half floats move a blade by several millimetres. Store
    // one exact root and four local displacements at the cutout's Q12
    // precision instead. The control points share their depth plane.
    let q12 = |v: f32| (v * 4096.0).round_ties_even() as u16 as u32;
    for i in 0..128 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let x = side * (2.4 + rand(70 + i) * 8.3);
        let z = 10.0 - (i / 2) as f32 * 0.39;
        let h = 0.29 + rand(300 + i) * 0.74;
        let bend = 0.1 + rand(500 + i) * 0.41;
        let k = 180 + 8 * i;
        b[k] = x.to_bits();
        b[k + 1] = z.to_bits();
        b[k + 2..k + 4].fill(0);
        for j in 0..4 {
            let t = j as f32 / 3.0;
            let point = [x + t * t * bend, z, h * t, 0.04 + 0.35 * (1.0 - t)];
            b[k + 2 + j / 2] |= q12(point[0] - x) << (16 * (j % 2));
            b[k + 4 + j] = q12(point[2]) | (q12(point[3]) << 16);
            if !reference.is_empty() {
                let offset = 360 + 16 * i + 4 * j;
                reference[offset..offset + 4].copy_from_slice(&point.map(f32::to_bits));
            }
        }
    }
    // 211 closed tetrahedral basalt meshlets: seed center and extents,
    // azimuth, and a C + L/R + E traversal after the seed face.
    for i in 0..211 {
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let a = rand(1000 + i);
        let r = rand(1500 + i);
        let (x, z, w, h) = if i < 64 {
            (
                side * (2.4 + ((i / 2) % 16) as f32 * 0.96),
                10.1 + 1.9 * a,
                0.8 + r,
                1.35 + a,
            )
        } else if i < 144 {
            (
                side * (12.5 + 3.0 * a),
                10.5 - ((i - 64) / 2) as f32 * 0.74,
                1.3 + r,
                2.5 + a * 2.8,
            )
        } else {
            (
                side * (17.0 + 42.0 * r),
                6.0 - 65.0 * a,
                3.5 + 6.0 * a,
                2.5 + rand(2000 + i) * 13.0,
            )
        };
        let k = 1204 + 4 * i;
        // Use the high half of the topology word for the most significant
        // bytes of two signed Q6.17 centres. Range is [-64,64) metres.
        let center = |v: f32| ((v * 131072.0).round() as i32 as u32) & 0x00ff_ffff;
        let (cx, cz) = (center(x), center(z));
        b[k] = (cx & 0xffff) | (cz << 16);
        b[k + 1] = q12(w) | (q12(h) << 16);
        let depth = 0.9 * w + 0.8 * r;
        let azimuth = TAU * rand(2400 + i);
        b[k + 2] = q12(depth) | (((azimuth * 8192.0).round() as u32) << 16);
        let code = if i % 3 == 0 { 0b0_110_111 } else { 0b0_101_111 };
        let appearance = code | (hash(i as u32 ^ seed) & 0xff00);
        b[k + 3] = appearance | (cx & 0x00ff_0000) | ((cz >> 16) << 24);
        if !reference.is_empty() {
            let offset = 2408 + i * 7;
            reference[offset..offset + 6]
                .copy_from_slice(&[x, z, w, h, depth, azimuth].map(f32::to_bits));
            reference[offset + 6] = appearance;
        }
    }
}

// Two neighboring, fixed-end rails per surface. Each has 12 lumped-mass
// axial elements. A shared impulse at node 5 is read by a displacement
// pickup at node 7 (10,000 PCM units/m). These are synthetic material
// parameters, not recordings. The independent verifier integrates nodal
// forces directly in tests/temple_audio/bar.rs.
fn rail_mode(wood: bool, mode: usize) -> [f32; 8] {
    // Length (m), cross section (m²), density (kg/m³), Young's modulus
    // (Pa) and mass-proportional damping C = 2 * decay * M.
    let (length, area, density, modulus, decay): (f64, f64, f64, f64, f64) = if wood {
        (12., 0.010, 720., 9e9, 12.)
    } else {
        (3.8, 0.0064, 2550., 38e9, 8.)
    };
    let theta = std::f64::consts::PI * mode as f64 / 12.;
    let wave_number = 24. / length * (theta * 0.5).sin();
    let frequency =
        |stiffness: f64| (wave_number.powi(2) * stiffness / density - decay.powi(2)).sqrt();
    let a = frequency(modulus);
    let b = frequency(modulus * 1.07);
    // phiᵀ M phi equals half the mass for each sine basis vector. The
    // strike distributes 70% and 30% of the impulse to the two rails.
    let coupling =
        10_000. * (5. * theta).sin() * (7. * theta).sin() / (0.5 * density * area * length);
    let weights = [0.70 / a, 0.30 / b];
    let total = weights[0] + weights[1];
    // Keep the common oscillator layout. The two surf-only words instead
    // carry the amplitude and phase advance for one previous 400 ms stride.
    [
        a,
        0.,
        decay,
        coupling * total,
        (-0.4 * decay).exp(),
        b / a,
        0.4 * a,
        weights[1] / total,
    ]
    .map(|v| v as f32)
}

fn modes(seed: u32, b: &mut [u32]) {
    let rand = |i| noise(seed ^ 821, i);
    for i in 0..16 {
        let t = i as f32;
        let mode = [
            0.7 + 0.16 * t,
            TAU * rand(i),
            0.5 / (1.0 + t),
            0.32 + rand(i + 17),
            0.4 + rand(i + 42),
            0.13 + 0.01 * t,
            0.66 + rand(i + 67),
            0.8 + rand(i + 93),
        ];
        for (j, x) in mode.into_iter().enumerate() {
            b[8 * i + j] = x.to_bits();
        }
    }
    for i in 0..32 {
        let voice = if i % 3 == 2 {
            let rate = 37.0 * (1.0 + (i / 3) as f32 * 1.34 + 0.2 * rand(300 + i));
            [
                TAU * rate,
                TAU * rand(320 + i),
                2.8 + rand(360 + i) * 7.0,
                0.055 / (1.0 + (i / 3) as f32),
                0.05 + rand(390 + i) * 0.1,
                1.0 + 0.03 * rand(440 + i),
                0.12 * rand(500 + i),
                0.5 + 0.4 * rand(530 + i),
            ]
        } else {
            rail_mode(i % 3 == 1, i / 3 + 1)
        };
        for (j, x) in voice.into_iter().enumerate() {
            b[128 + 8 * i + j] = x.to_bits();
        }
    }
    // 4 tracks × 16 notes, angular frequency and gain.
    for i in 0..64 {
        let semitones = [0.0, 7.0, 10.0, 14.0, 12.0, 10.0, 7.0, 5.0][(i + i / 16 * 3) % 8];
        b[384 + 2 * i] =
            (TAU * [55.0, 110.0, 165.0, 220.0][i / 16] * 2.0_f32.powf(semitones / 12.0)).to_bits();
        b[385 + 2 * i] = (0.021 + rand(900 + i) * 0.022).to_bits();
    }
}
