// SPDX-License-Identifier: MPL-2.0
//! Procedural tack, mantle and antlers in rig space. Joint indices bind to
//! the same palette as the hart. Colours are 24-bit linear RGB on instance 1.
use super::*;
type Row = [u32; 20];
const BRASS: u32 = 0x269fff;
const HIDE: u32 = 0x090f34;
const SEA: u32 = 0x453405;
const IVORY: u32 = 0x89cbef;

fn vertex(p: Vec3, n: Vec3, color: u32, joint: u32) -> Row {
    let mut v = [0; 20];
    v[..7].copy_from_slice(
        &[
            -p.z * 100.,
            p.x * 100.,
            p.y * 100.,
            -n.z,
            n.x,
            n.y,
            color as f32,
        ]
        .map(f32::to_bits),
    );
    v[8] = joint << 16 | 65535;
    v
}
fn quad(v: &mut Vec<Row>, points: [Vec3; 4], color: u32, joint: u32) {
    let [a, b, c, d] = points;
    let n = (b - a).cross(c - a).normalize();
    v.extend([a, b, c, a, c, d].map(|p| vertex(p, n, color, joint)));
}
fn rod(v: &mut Vec<Row>, a: Vec3, b: Vec3, r: f32, t: f32, color: u32, joint: u32) {
    let axis = (b - a).normalize();
    let u = axis.any_orthonormal_vector();
    let w = axis.cross(u);
    let rim = |i: usize| {
        let (s, c) = (TAU * i as f32 / 7.).sin_cos();
        u * c + w * s
    };
    for i in 0..7 {
        let x = rim(i);
        let y = rim(i + 1);
        quad(
            v,
            [a + x * r, a + y * r, b + y * t, b + x * t],
            color,
            joint,
        );
    }
}
pub(super) fn mesh() -> Vec<Row> {
    let mut v = Vec::new();
    // Saddle cloth with contrasting trim. The pad wraps the barrel.
    for sign in [-1.0_f32, 1.] {
        let p = |x, y, z: f32| Vec3::new(x, y, z * sign);
        let profile = [
            (0., 1.211),
            (0.135, 1.175),
            (0.217, 1.048),
            (0.244, 0.911),
            (0.241, 0.88),
        ];
        for (j, pair) in profile.windows(2).enumerate() {
            let (a, b) = (pair[0], pair[1]);
            for (left, right, paint) in [
                (-0.312, -0.288, BRASS),
                (-0.288, 0.225, if j == 3 { BRASS } else { SEA }),
                (0.225, 0.245, BRASS),
            ] {
                quad(
                    &mut v,
                    [
                        p(left, a.1, a.0),
                        p(right, a.1, a.0),
                        p(right, b.1, b.0),
                        p(left, b.1, b.0),
                    ],
                    paint,
                    3,
                );
            }
        }
        // Stitched lozenges, ranging from the ochre selvedge up the curved
        // flank. Raise successive layers off the cloth to avoid coplanar faces.
        let motif = |x: f32, y: f32, depth: f32| p(x, y, 0.245 - (y - 0.911) * 0.197 + depth);
        for (i, x) in [-0.215, -0.09, 0.035, 0.16].into_iter().enumerate() {
            for (r, d, color) in [
                (0.055, 0.003, BRASS),
                (0.041, 0.006, 0x221502),
                (0.021, 0.009, if i % 2 == 0 { IVORY } else { 0x087edd }),
            ] {
                quad(
                    &mut v,
                    [
                        motif(x - r, 0.98, d),
                        motif(x, 0.98 + r, d),
                        motif(x + r, 0.98, d),
                        motif(x, 0.98 - r, d),
                    ],
                    color,
                    3,
                );
            }
            let n = p(x, 0.878, 0.236);
            rod(
                &mut v,
                n,
                n + Vec3::new(-0.006, -0.042, 0.),
                0.006,
                0.009,
                BRASS,
                3,
            );
        }
        let mut segment = |a, b, r, t, col, bone| rod(&mut v, a, b, r, t, col, bone);
        segment(
            p(0.1, 1.15, 0.15),
            p(0.09, 1.023, 0.248),
            0.018,
            0.012,
            HIDE,
            3,
        );
        segment(
            p(0.09, 1.023, 0.248),
            p(0.085, 0.74, 0.264),
            0.017,
            0.012,
            HIDE,
            3,
        );
        segment(
            p(0.085, 0.74, 0.216),
            p(0.085, 0.74, 0.32),
            0.014,
            0.014,
            BRASS,
            3,
        );
        segment(
            p(0.32, 1.31, 0.09),
            p(1., 1.23, 0.113),
            0.008,
            0.008,
            HIDE,
            6,
        );
        segment(
            p(1., 1.23, 0.113),
            p(1.104, 1.363, 0.109),
            0.015,
            0.013,
            BRASS,
            8,
        );
        // Branching crown with tapered tips. All surfaces follow the head.
        let a = p(1.045, 1.39, 0.064);
        let b = p(0.975, 1.545, 0.165);
        let c = p(0.793, 1.68, 0.328);
        let d = p(0.65, 1.825, 0.341);
        segment(a, b, 0.035, 0.026, BRASS, 8);
        segment(b, c, 0.027, 0.021, IVORY, 8);
        segment(c, d, 0.021, 0.003, IVORY, 8);
        segment(b, p(1.1, 1.702, 0.21), 0.02, 0.003, IVORY, 8);
        segment(
            b.lerp(c, 0.54),
            p(0.94, 1.84, 0.323),
            0.019,
            0.003,
            IVORY,
            8,
        );
        segment(c, p(0.755, 1.884, 0.419), 0.016, 0.002, IVORY, 8);
    }
    for (x, r) in [(-0.18, 0.052), (0.18, 0.04)] {
        rod(
            &mut v,
            Vec3::new(x, 1.206, -0.127),
            Vec3::new(x, 1.206, 0.127),
            r,
            r,
            HIDE,
            3,
        );
    }
    rod(
        &mut v,
        Vec3::new(0.22, 1.16, 0.),
        Vec3::new(0.275, 1.327, 0.),
        0.05,
        0.022,
        HIDE,
        3,
    );
    rod(
        &mut v,
        Vec3::new(0.29, 1.334, -0.12),
        Vec3::new(0.29, 1.334, 0.12),
        0.021,
        0.021,
        BRASS,
        3,
    );
    v
}
