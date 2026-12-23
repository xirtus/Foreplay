// SPDX-License-Identifier: MPL-2.0
//! Furniture, fixtures and small things, drawn from the size, place and seed of each [`Item`].
//!
//! An item's own axes: X to its left and right, front towards -Y, Z up from its underside.

use crate::craft;
use crate::dress::{OAK, WHITE, at, plate, scheme};
use crate::look::Look;
use crate::mainstreet;
use crate::mesh::{HouseMesh, P, Pen, PlantKind};
use crate::victorian;
use bevy_math::{Quat, Vec3};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::Owner;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

type C = [f32; 3];
const NICKEL: C = [0.62, 0.60, 0.57];
const BLACK: C = [0.020, 0.020, 0.022];
const WALNUT: C = [0.20, 0.105, 0.052];
const MAHOGANY: C = [0.235, 0.088, 0.040];
/// Seat cloth of formal chairs.
const DAMASK: [C; 3] = [
    [0.44, 0.36, 0.22],
    [0.10, 0.17, 0.155],
    [0.33, 0.085, 0.075],
];
const LINEN: C = [0.70, 0.67, 0.61];
const CHINA: C = [0.82, 0.82, 0.80];

pub(crate) fn furnish(b: &Building, s: usize, m: &mut HouseMesh) {
    let st = &b.storeys[s];
    let sch = scheme(b);
    for r in &st.rooms {
        let own = Owner {
            storey: s as u16,
            room: r.id,
            ..Owner::default()
        };
        for i in &r.items {
            let own = Owner { item: i.id, ..own };
            let p = [i.position[0], i.position[1]];
            let mut pen = Pen::new(
                m,
                at(p, st.elevation + i.position[2] + 0.0005),
                i.yaw as f32,
                own,
                i.variant as u32,
            );
            // chairs of one set share their looks, not their exact place
            if i.kind == ItemKind::Chair {
                let turn = (pen.chance(i.id.0 as u32) - 0.5) * 0.14;
                thing(
                    &mut pen.within(Vec3::ZERO, Quat::from_rotation_z(turn)),
                    i,
                    &sch,
                    r,
                );
            } else {
                thing(&mut pen, i, &sch, r);
            }
        }
        if r.kind == RoomKind::Kitchen {
            counters(b, s, r, m);
        }
    }
}

/// Shaker front: frame, recessed panel and a bar or cup pull.
fn front(p: &mut Pen, color: C, x: [f32; 2], z: [f32; 2], y: f32, pull: Option<(f32, f32, bool)>) {
    let (t, r) = (0.019, 0.057_f32.min((z[1] - z[0]) * 0.28));
    let g = 0.0016;
    let (a, b, c, d) = (x[0] + g, x[1] - g, z[0] + g, z[1] - g);
    let bl = |p: &mut Pen, x: [f32; 2], z: [f32; 2]| {
        p.block(
            Look::Paint,
            color,
            [x[0], y - t, z[0]],
            [x[1], y, z[1]],
            0.0018,
        )
    };
    if d - c < 0.13 {
        bl(p, [a, b], [c, d]);
    } else {
        bl(p, [a, a + r], [c, d]);
        bl(p, [b - r, b], [c, d]);
        bl(p, [a + r, b - r], [c, c + r]);
        bl(p, [a + r, b - r], [d - r, d]);
        p.block(
            Look::Paint,
            color,
            [a + r, y - t + 0.008, c + r],
            [b - r, y - 0.003, d - r],
            0.0,
        );
    }
    if let Some((px, pz, upright)) = pull {
        let y = y - t;
        let (u, v) = if upright {
            (Vec3::Z * 0.064, 0.0045)
        } else {
            (Vec3::X * 0.064, 0.0045)
        };
        let c = Vec3::new(px, y - 0.028, pz);
        p.bar(
            Look::Steel,
            NICKEL,
            (c - u * 1.2).to_array(),
            (c + u * 1.2).to_array(),
            v,
            10,
        );
        for s in [-0.8f32, 0.8] {
            let q = c + u * s;
            p.bar(Look::Steel, NICKEL, q.to_array(), [q.x, y, q.z], v, 8);
        }
    }
}

fn legs(p: &mut Pen, look: Look, c: C, w: f32, d: f32, h: f32, t: f32, taper: f32) {
    for (x, y) in [(-w, -d), (w, -d), (-w, d), (w, d)] {
        // tapered square leg: a four-sided turning, corners along the sides
        let r = t * 0.707;
        let mut q = p.within(
            Vec3::new(x - x.signum() * t / 2.0, y - y.signum() * t / 2.0, 0.0),
            Quat::from_rotation_z(PI / 4.0),
        );
        q.lathe(
            look,
            c,
            [0.0; 3],
            &[[r * taper, 0.0], [r, h * 0.8], [r, h]],
            4,
        );
    }
}

fn mug(p: &mut Pen, c: C, r: f32, h: f32) {
    p.lathe(
        Look::Porcelain,
        c,
        [0.0; 3],
        &[
            [r * 0.86, 0.0],
            [r, 0.006],
            [r, h],
            [r - 0.004, h],
            [r - 0.005, 0.008],
            [0.0, 0.007],
        ],
        20,
    );
    let mut last: Option<Vec3> = None;
    for k in 0..=7 {
        let a = -1.25 + 2.5 * k as f32 / 7.0;
        let q = Vec3::new(r - 0.006 + 0.026 * a.cos(), 0.0, h * 0.52 + 0.028 * a.sin());
        if let Some(l) = last {
            p.bar(Look::Porcelain, c, l.to_array(), q.to_array(), 0.0042, 8);
        }
        last = Some(q);
    }
}

/// Upright books of random size and colour between `x0` and `x1`.
pub(crate) fn books(p: &mut Pen, x0: f32, x1: f32, y: f32, z: f32, room: f32, salt: u32) {
    const INK: [C; 9] = [
        [0.30, 0.05, 0.04],
        [0.04, 0.09, 0.17],
        [0.06, 0.14, 0.09],
        [0.42, 0.34, 0.20],
        [0.07, 0.07, 0.08],
        [0.50, 0.46, 0.38],
        [0.36, 0.17, 0.05],
        [0.10, 0.17, 0.23],
        [0.55, 0.52, 0.47],
    ];
    let mut x = x0;
    let mut k = salt * 97;
    while x < x1 - 0.045 {
        k += 1;
        let (t, h, d) = (
            0.014 + 0.032 * p.chance(k),
            (0.165 + 0.10 * p.chance(k + 1000)).min(room - 0.01),
            0.125 + 0.07 * p.chance(k + 2000),
        );
        let c = INK[(p.chance(k + 3000) * 8.99) as usize];
        let lean = if p.chance(k + 4000) > 0.90 { 0.13 } else { 0.0 };
        let mut q = p.within(Vec3::new(x + lean * h, y, z), Quat::from_rotation_y(-lean));
        q.block(Look::Leather, c, [0.0, 0.0, 0.0], [0.002, d, h], 0.0008);
        q.block(Look::Leather, c, [t - 0.002, 0.0, 0.0], [t, d, h], 0.0008);
        q.block(Look::Leather, c, [0.0, -0.003, 0.0], [t, 0.001, h], 0.0025);
        q.block(
            Look::Paper,
            [0.72, 0.68, 0.58],
            [0.002, 0.001, 0.004],
            [t - 0.002, d - 0.004, h - 0.004],
            0.0,
        );
        x += t + 0.001 + lean * h;
    }
}

fn pillow(p: &mut Pen, look: Look, c: C, at: [f32; 3], size: [f32; 3], turn: Quat) {
    let h = Vec3::from(size) / 2.0;
    p.within(Vec3::from(at), turn)
        .cushion(look, c, (-h).to_array(), h.to_array(), 0.62);
}

/// Single leaf: a pointed blade folded a little along its middle.
pub(crate) fn leaf(p: &mut Pen, c: C, base: Vec3, dir: Vec3, up: Vec3, len: f32, wide: f32) {
    let d = dir.normalize_or(Vec3::Z);
    let side = d.cross(up).normalize_or(Vec3::X);
    let n = side.cross(d);
    let piece = p.begin(Look::Leaf, c);
    let mid = base + d * len * 0.45 - n * len * 0.05;
    let tip = base + d * len - n * len * 0.22;
    let v = |p: &mut Pen, q: Vec3, m: Vec3| p.vertex(q, m, q - base);
    let (l, r) = (
        mid + side * wide / 2.0 + n * wide * 0.16,
        mid - side * wide / 2.0 + n * wide * 0.16,
    );
    let (nl, nr) = ((n - side * 0.3).normalize(), (n + side * 0.3).normalize());
    for (e, m, flip) in [(l, nl, false), (r, nr, true)] {
        let i = [v(p, base, m), v(p, e, m), v(p, tip, m), v(p, mid, m)];
        p.quad(piece, if flip { i } else { [i[3], i[2], i[1], i[0]] });
    }
}

fn plant(p: &mut Pen, w: f32, h: f32) {
    const POT: [C; 4] = [
        [0.62, 0.60, 0.56],
        [0.36, 0.15, 0.085],
        [0.08, 0.08, 0.085],
        [0.30, 0.34, 0.33],
    ];
    let pot = (h * 0.27).clamp(0.08, 0.34);
    let r = (w * 0.40).min(pot * 0.72);
    let c = POT[(p.chance(1) * 3.99) as usize];
    p.lathe(
        Look::Porcelain,
        c,
        [0.0; 3],
        &[
            [r * 0.70, 0.0],
            [r * 0.76, 0.01],
            [r * 0.97, pot * 0.86],
            [r, pot * 0.88],
            [r, pot],
            [r * 0.90, pot],
            [r * 0.86, pot * 0.90],
            [0.0, pot * 0.90],
        ],
        28,
    );
    p.lathe(
        Look::Soil,
        [0.055, 0.036, 0.022],
        [0.0, 0.0, pot * 0.88],
        &[[r * 0.87, 0.0], [r * 0.6, 0.012], [0.0, 0.018]],
        20,
    );
    p.plant(
        PlantKind::Potted,
        Vec3::new(0.0, 0.0, pot * 0.9),
        h - pot * 0.9,
        w,
        5,
    );
}

/// Lamp with a turned foot and an open linen shade.
fn lamp(p: &mut Pen, w: f32, h: f32) {
    let r = w * 0.48;
    let shade = (h * 0.42).min(0.30);
    let z = h - shade;
    if h > 1.0 {
        p.lathe(
            Look::Brass,
            [0.55, 0.40, 0.20],
            [0.0; 3],
            &[
                [0.135, 0.0],
                [0.135, 0.012],
                [0.03, 0.026],
                [0.0095, 0.05],
                [0.0095, h - 0.09],
            ],
            24,
        );
    } else {
        let c = [[0.66, 0.64, 0.60], [0.10, 0.17, 0.20], [0.42, 0.22, 0.12]]
            [(p.chance(5) * 2.99) as usize];
        p.lathe(
            Look::Porcelain,
            c,
            [0.0; 3],
            &[
                [r * 0.55, 0.0],
                [r * 0.55, 0.012],
                [r * 0.30, 0.022],
                [r * 0.62, z * 0.32],
                [r * 0.60, z * 0.52],
                [r * 0.22, z * 0.82],
                [r * 0.12, z],
                [0.008, z + 0.02],
                [0.008, h - 0.06],
            ],
            28,
        );
    }
    p.lathe(
        Look::Fabric,
        [0.80, 0.74, 0.62],
        [0.0, 0.0, z],
        &[
            [r, 0.0],
            [r * 0.74, shade],
            [r * 0.74 - 0.003, shade],
            [r - 0.003, 0.0],
            [r, 0.0],
        ],
        36,
    );
    p.lathe(
        Look::Glow,
        [1.0, 0.80, 0.52],
        [0.0, 0.0, z + shade * 0.3],
        &[[0.012, 0.0], [0.028, 0.035], [0.026, 0.06], [0.0, 0.075]],
        14,
    );
}

fn chair(p: &mut Pen, w: f32, d: f32, h: f32, wood: C) {
    let (x, y) = (w / 2.0, d / 2.0);
    let seat = 0.455;
    // front legs, and back legs that rise into a leaning back
    legs(
        p,
        Look::Varnish,
        wood,
        x - 0.012,
        y - 0.010,
        seat - 0.03,
        0.038,
        0.72,
    );
    let lean = 0.10;
    for s in [-1.0f32, 1.0] {
        let (a, b) = (
            Vec3::new(s * (x - 0.032), y - 0.03, seat - 0.03),
            Vec3::new(s * (x - 0.040), y - 0.03 + lean, h),
        );
        p.bar(Look::Varnish, wood, a.to_array(), b.to_array(), 0.0165, 10);
    }
    for (z, th) in [
        (h - 0.055, 0.085f32),
        (seat + 0.23, 0.045),
        (seat + 0.115, 0.045),
    ] {
        let t = (z - seat) / (h - seat);
        let mut q = p.within(
            Vec3::new(0.0, y - 0.03 + lean * t, z),
            Quat::from_rotation_x(-0.2),
        );
        q.block(
            Look::Varnish,
            wood,
            [-x + 0.035, -0.010, -th / 2.0],
            [x - 0.035, 0.010, th / 2.0],
            0.005,
        );
    }
    for (a, b) in [
        ([-x + 0.03, -y + 0.022], [x - 0.03, -y + 0.036]),
        ([-x + 0.03, y - 0.05], [x - 0.03, y - 0.036]),
    ] {
        p.block(
            Look::Varnish,
            wood,
            [a[0], a[1], seat - 0.085],
            [b[0], b[1], seat - 0.028],
            0.002,
        );
    }
    p.block(
        Look::Varnish,
        wood,
        [-x + 0.004, -y - 0.004, seat - 0.030],
        [x - 0.004, y - 0.018, seat - 0.012],
        0.006,
    );
    p.cushion(
        Look::Fabric,
        [0.52, 0.49, 0.43],
        [-x + 0.02, -y + 0.012, seat - 0.022],
        [x - 0.02, y - 0.045, seat + 0.034],
        0.25,
    );
}

fn sofa(p: &mut Pen, w: f32, d: f32, h: f32, seats: usize) {
    const CLOTH: [C; 5] = [
        [0.42, 0.40, 0.36],
        [0.135, 0.175, 0.225],
        [0.30, 0.285, 0.265],
        [0.22, 0.26, 0.20],
        [0.50, 0.44, 0.34],
    ];
    let c = CLOTH[(p.chance(1) * 4.99) as usize];
    let (x, y) = (w / 2.0, d / 2.0);
    let arm = 0.15;
    let base = 0.27;
    for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        // turned bun feet on brass castors
        let f = [sx * (x - 0.075), sy * (y - 0.085), 0.0];
        p.lathe(
            Look::Varnish,
            WALNUT,
            [f[0], f[1], 0.022],
            &[
                [0.012, 0.0],
                [0.020, 0.010],
                [0.036, 0.022],
                [0.040, 0.036],
                [0.030, 0.050],
                [0.034, 0.056],
                [0.042, 0.072],
            ],
            22,
        );
        p.cushion(
            Look::Brass,
            craft::BRASS,
            [f[0] - 0.013, f[1] - 0.013, 0.0],
            [f[0] + 0.013, f[1] + 0.013, 0.026],
            1.0,
        );
    }
    p.cushion(
        Look::Fabric,
        c,
        [-x + 0.01, -y + 0.05, 0.085],
        [x - 0.01, y, base + 0.03],
        0.10,
    );
    for s in [-1.0f32, 1.0] {
        let (a, b) = (s * x, s * (x - arm));
        p.cushion(
            Look::Fabric,
            c,
            [a.min(b), -y + 0.02, 0.085],
            [a.max(b), y - 0.02, 0.60],
            0.20,
        );
        p.bar(
            Look::Fabric,
            c,
            [s * (x - arm / 2.0), -y + 0.02, 0.575],
            [s * (x - arm / 2.0), y - 0.05, 0.575],
            arm / 2.0 + 0.012,
            18,
        );
        // pleated face of the rolled arm with a covered button
        let mut f = p.within(
            Vec3::new(s * (x - arm / 2.0), -y + 0.02, 0.575),
            Quat::from_rotation_x(FRAC_PI_2),
        );
        f.lathe(
            Look::Fabric,
            c,
            [0.0; 3],
            &[
                [arm / 2.0 + 0.012, 0.0],
                [arm / 2.0 + 0.010, 0.008],
                [arm / 2.0 - 0.012, 0.013],
                [0.020, 0.006],
                [0.015, 0.010],
                [0.008, 0.015],
                [0.0, 0.016],
            ],
            30,
        );
    }
    p.cushion(
        Look::Fabric,
        c,
        [-x + arm * 0.6, y - 0.22, 0.10],
        [x - arm * 0.6, y, h - 0.07],
        0.18,
    );
    let inner = w - 2.0 * arm;
    for k in 0..seats {
        let (a, b) = (
            -inner / 2.0 + inner * k as f32 / seats as f32,
            -inner / 2.0 + inner * (k + 1) as f32 / seats as f32,
        );
        p.cushion(
            Look::Fabric,
            c,
            [a + 0.002, -y - 0.005, base],
            [b - 0.002, y - 0.19, base + 0.18],
            0.26,
        );
        for z in [base + 0.030, base + 0.150] {
            craft::piping(
                p,
                [a + 0.006, -y - 0.001],
                [b - 0.006, y - 0.20],
                z,
                0.05,
                c,
            );
        }
        let mut q = p.within(
            Vec3::new((a + b) / 2.0, y - 0.24, base + 0.165),
            Quat::from_rotation_x(-0.20),
        );
        q.cushion(
            Look::Fabric,
            c,
            [-(b - a) / 2.0 + 0.004, -0.095, 0.0],
            [(b - a) / 2.0 - 0.004, 0.085, h - base - 0.10],
            0.38,
        );
    }
    const PILLOW: [C; 5] = [
        [0.55, 0.30, 0.12],
        [0.62, 0.58, 0.50],
        [0.12, 0.22, 0.24],
        [0.42, 0.14, 0.10],
        [0.36, 0.38, 0.30],
    ];
    let n = if seats > 1 { 3 } else { 1 };
    for k in 0..n {
        let s = [-1.0f32, 1.0, -0.62][k];
        let px = if seats > 1 {
            s * (inner / 2.0 - 0.21)
        } else {
            0.02
        };
        let t = Quat::from_rotation_z(s * -0.30) * Quat::from_rotation_x(-0.32);
        pillow(
            p,
            Look::Fabric,
            PILLOW[((p.chance(9) * 4.99) as usize + k * 2) % 5],
            [px, y - 0.40 - 0.06 * (k / 2) as f32, base + 0.36],
            [0.44, 0.15, 0.44],
            t,
        );
    }
}

#[allow(clippy::too_many_lines)]
fn bed(p: &mut Pen, w: f32, d: f32, h: f32, dark: Option<C>) {
    let (x, y) = (w / 2.0, d / 2.0);
    let wood = dark.unwrap_or([WALNUT, OAK, [0.62, 0.60, 0.56]][(p.chance(1) * 2.99) as usize]);
    let head = 1.18;
    // head at the wall (+Y)
    // four turned posts with acorn tops
    let post = |p: &mut Pen, at: [f32; 2], h: f32| {
        let w = 0.036;
        p.block(
            Look::Varnish,
            wood,
            [at[0] - w, at[1] - w, 0.13],
            [at[0] + w, at[1] + w, 0.45],
            0.004,
        );
        p.lathe(
            Look::Varnish,
            wood,
            [at[0], at[1], 0.0],
            &[
                [0.018, 0.0],
                [0.024, 0.010],
                [0.034, 0.040],
                [0.036, 0.060],
                [0.024, 0.085],
                [0.022, 0.095],
                [0.036, 0.112],
                [0.036, 0.130],
            ],
            20,
        );
        let l = h - 0.45;
        let mut prof: Vec<P> = [
            [0.95, 0.0],
            [0.62, 0.03],
            [1.0, 0.07],
            [0.98, 0.10],
            [0.56, 0.15],
            [0.66, 0.24],
            [0.98, 0.46],
            [0.94, 0.60],
            [0.60, 0.80],
            [0.54, 0.84],
            [0.90, 0.88],
            [0.92, 0.91],
            [0.56, 0.95],
            [0.60, 1.0],
        ]
        .iter()
        .map(|q| [q[0] * w, q[1] * l])
        .collect();
        prof.extend([
            [0.040, l + 0.012],
            [0.042, l + 0.026],
            [0.026, l + 0.036],
            [0.034, l + 0.052],
            [0.037, l + 0.075],
            [0.026, l + 0.105],
            [0.010, l + 0.122],
            [0.0, l + 0.126],
        ]);
        p.lathe(Look::Varnish, wood, [at[0], at[1], 0.45], &prof, 22);
    };
    for s in [-1.0f32, 1.0] {
        post(p, [s * (x + 0.004), y - 0.036], head + 0.06);
        post(p, [s * (x + 0.004), -y + 0.036], 0.74);
        p.block(
            Look::Varnish,
            wood,
            [s * x - 0.013, -y + 0.05, 0.17],
            [s * x + 0.013, y - 0.05, 0.36],
            0.004,
        );
    }
    // shaped boards: a swan-neck top over spindles at the head, a low one at the foot
    let board = |p: &mut Pen, z0: f32, z1: f32, rise: f32, y0: f32| {
        let half = x - 0.030;
        let mut v: Vec<P> = vec![[-half, z0], [half, z0]];
        for k in 0..=48 {
            let u = 1.0 - k as f32 / 24.0;
            let hump = (1.0 - u.abs()).clamp(0.0, 1.0);
            v.push([
                u * half,
                z1 + rise * (hump * PI / 2.0).sin().powf(1.6)
                    - 0.35 * rise * (-((u.abs() - 0.80) / 0.09).powi(2)).exp(),
            ]);
        }
        plate(p, Look::Varnish, wood, &v, y0, y0 + 0.022);
        let path: Vec<Vec3> = v[2..]
            .iter()
            .map(|q| Vec3::new(q[0], y0 + 0.011, q[1] + 0.006))
            .collect();
        craft::sweep(p, Look::Varnish, wood, &path, Vec3::Z, 2.6, 12, |_| {
            [0.020, 0.011]
        });
    };
    board(p, 0.92, head - 0.13, 0.17, y - 0.047);
    p.block(
        Look::Varnish,
        wood,
        [-x + 0.03, y - 0.050, 0.44],
        [x - 0.03, y - 0.022, 0.52],
        0.004,
    );
    let n = (w / 0.105).round() as usize;
    for k in 1..n {
        let c = -x + w * k as f32 / n as f32;
        craft::rung(
            p,
            Look::Varnish,
            wood,
            Vec3::new(c, y - 0.036, 0.515),
            Vec3::new(c, y - 0.036, 0.925),
            0.0125,
        );
    }
    board(p, 0.17, 0.50, 0.10, -y + 0.025);
    let top = h - 0.06;
    p.cushion(
        Look::Fabric,
        LINEN,
        [-x + 0.02, -y + 0.07, 0.20],
        [x - 0.02, y - 0.06, top],
        0.12,
    );
    // duvet falls over the sides in soft folds
    const COVER: [C; 5] = [
        [0.60, 0.59, 0.56],
        [0.17, 0.235, 0.30],
        [0.36, 0.40, 0.34],
        [0.55, 0.45, 0.36],
        [0.68, 0.66, 0.61],
    ];
    let c = COVER[(p.chance(2) * 4.99) as usize];
    let half = x + 0.045;
    let drop = 0.27;
    let (c3, c4) = (p.chance(3) * 6.0, p.chance(4) * 6.0);
    let rows: Vec<Vec<Vec3>> = (0..=34)
        .map(|i| {
            let t = i as f32 / 34.0;
            let v = -y + 0.045 + t * (d - 0.68);
            (0..=52)
                .map(|k| {
                    let u = (k as f32 / 52.0) * 2.0 - 1.0;
                    let s = u * (half + drop);
                    let over = (s.abs() - half + 0.05).max(0.0);
                    let round = (over / 0.10).min(1.0);
                    let xx =
                        s.signum() * (s.abs().min(half - 0.05) + 0.05 * (round * FRAC_PI_2).sin());
                    let fold =
                        (v * 11.0 + c3 + s.signum() * 1.3).sin() * 0.016 * (over / drop).min(1.0);
                    let puff = 0.016 * ((v * 5.2 + c4).sin() * (s * 4.7 + c3).sin())
                        + 0.010 * (v * 13.0 + s * 9.0 + c4).sin();
                    let z = top + 0.045 + puff * (1.0 - round)
                        - 0.05 * (1.0 - (round * FRAC_PI_2).cos())
                        - (over - 0.10).max(0.0);
                    // the foot end turns down as well
                    let foot = ((0.10 - t) / 0.10).max(0.0);
                    Vec3::new(
                        xx + s.signum() * fold,
                        v - 0.01 * foot,
                        z - 0.11 * foot * foot,
                    )
                })
                .collect()
        })
        .collect();
    p.cloth(Look::Fabric, c, &rows, 0.020);
    // folded-back edge
    p.cushion(
        Look::Fabric,
        LINEN,
        [-half + 0.0, y - 0.86, top + 0.035],
        [half - 0.0, y - 0.58, top + 0.085],
        0.35,
    );
    let m = if w > 1.3 { 2 } else { 1 };
    for k in 0..m {
        let px = if m == 1 {
            0.0
        } else {
            (k as f32 - 0.5) * (w * 0.49)
        };
        let wide = if m == 1 { 0.66 } else { w * 0.45 };
        pillow(
            p,
            Look::Fabric,
            LINEN,
            [px, y - 0.24, top + 0.19],
            [wide, 0.17, 0.44],
            Quat::from_rotation_x(-0.62),
        );
        pillow(
            p,
            Look::Fabric,
            c,
            [px * 0.96, y - 0.40, top + 0.17],
            [wide * 0.92, 0.15, 0.40],
            Quat::from_rotation_x(-0.75),
        );
    }
    if m == 2 {
        pillow(
            p,
            Look::Fabric,
            [0.50, 0.30, 0.14],
            [0.02, y - 0.53, top + 0.17],
            [0.46, 0.13, 0.30],
            Quat::from_rotation_x(-0.85),
        );
    }
}

#[allow(clippy::too_many_lines)]
fn thing(p: &mut Pen, i: &Item, sch: &crate::dress::Scheme, room: &Room) {
    use ItemKind as I;
    let (w, d, h) = (i.size[0] as f32, i.size[1] as f32, i.size[2] as f32);
    let (x, y) = (w / 2.0, d / 2.0);
    let set = (i.variant % 7) as usize;
    let old = sch.era == Era::Victorian;
    let wood = if old {
        [WALNUT, MAHOGANY][(p.chance(77) * 1.99) as usize]
    } else {
        [WALNUT, OAK, [0.33, 0.185, 0.09], [0.55, 0.385, 0.225]][(p.chance(77) * 3.99) as usize]
    };
    if let (Some(what), RoomKind::SalesFloor) = (sch.trade, room.kind) {
        let oak = [0.265, 0.125, 0.052];
        let done = match i.kind {
            I::Shelving => mainstreet::wall_case(p, [w, d, h], oak, what),
            I::CashDesk => mainstreet::counter(p, [w, d, h], oak, what),
            I::Monitor => mainstreet::till(p, w, d, h),
            I::Box => mainstreet::package(p, [w, d, h], what),
            I::CeilingLight => mainstreet::shop_lamp(p, x, h),
            _ => {
                return thing(
                    p,
                    i,
                    &crate::dress::Scheme {
                        trade: None,
                        ..*sch
                    },
                    room,
                );
            }
        };
        return done;
    }
    match i.kind {
        I::Sofa | I::Armchair if sch.era == Era::Victorian => {
            const VELVET: [C; 4] = [
                [0.230, 0.030, 0.032],
                [0.060, 0.130, 0.085],
                [0.290, 0.150, 0.045],
                [0.070, 0.100, 0.170],
            ];
            victorian::settee(p, w, d, h, VELVET[((room.id.0 >> 3) % 4) as usize]);
        }
        I::Sofa => sofa(p, w, d, h, if w > 1.7 { 3 } else { 2 }),
        I::Armchair => sofa(p, w, d, h, 1),
        I::Bed => bed(p, w, d, h, old.then_some(wood)),
        I::Chair => match room.kind {
            RoomKind::Dining => craft::formal_chair(
                p,
                w,
                d,
                h.max(1.0),
                MAHOGANY,
                DAMASK[(room.id.0 % 3) as usize],
            ),
            RoomKind::Kitchen | RoomKind::Living => craft::windsor(
                p,
                w,
                d,
                h.max(0.95),
                if sch.era == Era::Victorian {
                    [0.170, 0.072, 0.034]
                } else if sch.oak[0] < 0.4 {
                    [0.36, 0.20, 0.095]
                } else {
                    OAK
                },
            ),
            _ => chair(p, w, d, h, OAK),
        },
        I::Stool => craft::stool(p, w, d, h, [0.36, 0.20, 0.095]),
        I::DiningTable | I::MeetingTable | I::CoffeeTable => {
            let c = if room.kind == RoomKind::Dining {
                WALNUT
            } else {
                wood
            };
            if i.kind == I::DiningTable && (w - d).abs() < 0.01 {
                craft::round_table(
                    p,
                    x,
                    h,
                    if sch.era == Era::Victorian {
                        [0.170, 0.072, 0.034]
                    } else {
                        [0.36, 0.20, 0.095]
                    },
                );
            } else if i.kind == I::DiningTable {
                craft::dining_table(p, x, y, h, MAHOGANY);
            } else if i.kind == I::CoffeeTable {
                craft::low_table(p, x, y, h, MAHOGANY);
            } else {
                // planked top with breadboard ends
                let t = 0.032;
                let n = (d / 0.14).round().max(2.0);
                let e = 0.09;
                for k in 0..n as usize {
                    let (a, b) = (-y + d * k as f32 / n, -y + d * (k + 1) as f32 / n);
                    p.block(
                        Look::Varnish,
                        c,
                        [-x + e, a + 0.0004, h - t],
                        [x - e, b - 0.0004, h],
                        0.0016,
                    );
                }
                p.block(
                    Look::Varnish,
                    c,
                    [-x, -y, h - t],
                    [-x + e - 0.0006, y, h],
                    0.004,
                );
                p.block(
                    Look::Varnish,
                    c,
                    [x - e + 0.0006, -y, h - t],
                    [x, y, h],
                    0.004,
                );
                let (ix, iy) = (x - 0.09, y - 0.07);
                legs(p, Look::Varnish, c, ix, iy, h - t, 0.075, 0.62);
                let a = if h > 0.6 { 0.095 } else { 0.06 };
                for s in [-1.0f32, 1.0] {
                    p.block(
                        Look::Varnish,
                        c,
                        [-ix + 0.06, s * (iy - 0.03) - 0.011, h - t - a],
                        [ix - 0.06, s * (iy - 0.03) + 0.011, h - t],
                        0.002,
                    );
                    p.block(
                        Look::Varnish,
                        c,
                        [s * (ix - 0.03) - 0.011, -iy + 0.06, h - t - a],
                        [s * (ix - 0.03) + 0.011, iy - 0.06, h - t],
                        0.002,
                    );
                }
            }
            if room.kind == RoomKind::Dining && i.kind == I::DiningTable {
                // bowl in the middle
                p.lathe(
                    Look::Porcelain,
                    [0.24, 0.32, 0.34],
                    [0.0, 0.0, h],
                    &[
                        [0.055, 0.0],
                        [0.06, 0.008],
                        [0.13, 0.055],
                        [0.165, 0.10],
                        [0.160, 0.10],
                        [0.125, 0.058],
                        [0.05, 0.014],
                        [0.0, 0.012],
                    ],
                    36,
                );
                for k in 0..7u32 {
                    let a = k as f32 * 2.4;
                    let r = if k == 0 { 0.0 } else { 0.065 };
                    let c = [[0.55, 0.07, 0.03], [0.50, 0.28, 0.03], [0.24, 0.34, 0.05]]
                        [k as usize % 3];
                    p.cushion(
                        Look::Porcelain,
                        c,
                        [a.cos() * r - 0.038, a.sin() * r - 0.038, h + 0.045],
                        [a.cos() * r + 0.038, a.sin() * r + 0.038, h + 0.118],
                        1.0,
                    );
                }
            }
        }
        I::MediaUnit => {
            let c = wood;
            legs(p, Look::Varnish, c, x - 0.03, y - 0.03, 0.12, 0.05, 0.7);
            p.block(Look::Varnish, c, [-x, -y, h - 0.028], [x, y, h], 0.005);
            p.block(Look::Varnish, c, [-x, -y, 0.12], [x, y, 0.146], 0.004);
            for u in [-x, -x + w / 3.0 - 0.01, x - w / 3.0 - 0.01, x - 0.022] {
                p.block(
                    Look::Varnish,
                    c,
                    [u, -y + 0.004, 0.146],
                    [u + 0.022, y, h - 0.028],
                    0.002,
                );
            }
            p.block(
                Look::Varnish,
                c,
                [-x + 0.02, y - 0.008, 0.146],
                [x - 0.02, y, h - 0.028],
                0.0,
            );
            p.block(
                Look::Varnish,
                c,
                [-x + w / 3.0 + 0.012, -y + 0.02, 0.30],
                [x - w / 3.0 - 0.010, y - 0.01, 0.316],
                0.002,
            );
            front(
                p,
                c,
                [-x + 0.022, -x + w / 3.0 - 0.01],
                [0.148, h - 0.03],
                -y + 0.022,
                Some((-x + w / 3.0 - 0.05, 0.32, true)),
            );
            front(
                p,
                c,
                [x - w / 3.0 + 0.012, x - 0.022],
                [0.148, h - 0.03],
                -y + 0.022,
                Some((x - w / 3.0 + 0.05, 0.32, true)),
            );
            p.block(
                Look::Plastic,
                BLACK,
                [-0.17, -y + 0.05, 0.317],
                [0.15, y - 0.08, 0.36],
                0.004,
            );
            books(p, -0.20, 0.02, -y + 0.08, 0.147, 0.15, 3);
        }
        I::Television => {
            let z = 0.055;
            p.block(Look::Plastic, BLACK, [-x, -0.016, z], [x, 0.016, h], 0.004);
            p.block(
                Look::Screen,
                [0.008, 0.009, 0.011],
                [-x + 0.008, -0.0168, z + 0.012],
                [x - 0.008, -0.0155, h - 0.008],
                0.0,
            );
            for s in [-1.0f32, 1.0] {
                p.block(
                    Look::BlackMetal,
                    BLACK,
                    [s * x * 0.62 - 0.012, -d / 2.0, 0.0],
                    [s * x * 0.62 + 0.012, d / 2.0, 0.010],
                    0.003,
                );
                p.block(
                    Look::BlackMetal,
                    BLACK,
                    [s * x * 0.62 - 0.008, -0.012, 0.008],
                    [s * x * 0.62 + 0.008, 0.012, z + 0.01],
                    0.002,
                );
            }
        }
        I::Bookcase => {
            let c = if set.is_multiple_of(2) { WHITE } else { wood };
            let look = if set.is_multiple_of(2) {
                Look::Paint
            } else {
                Look::Varnish
            };
            let t = 0.022;
            p.block(look, c, [-x, -y, 0.0], [-x + t, y, h - 0.03], 0.002);
            p.block(look, c, [x - t, -y, 0.0], [x, y, h - 0.03], 0.002);
            p.block(
                look,
                c,
                [-x + t, y - 0.008, 0.08],
                [x - t, y, h - 0.03],
                0.0,
            );
            p.block(
                look,
                c,
                [-x - 0.02, -y - 0.02, h - 0.03],
                [x + 0.02, y, h],
                0.006,
            );
            p.block(
                look,
                c,
                [-x + t, -y + 0.012, 0.0],
                [x - t, -y + 0.03, 0.08],
                0.002,
            );
            let n = 5;
            let gap = (h - 0.03 - 0.08) / n as f32;
            for k in 0..n {
                let z = 0.08 + gap * k as f32;
                p.block(
                    look,
                    c,
                    [-x + t, -y + 0.004, z],
                    [x - t, y - 0.008, z + t],
                    0.002,
                );
                let full = 0.45 + 0.5 * p.chance(k + 60);
                let inner = w - 2.0 * t - 0.02;
                books(
                    p,
                    -x + t + 0.01,
                    -x + t + 0.01 + inner * full,
                    -y + 0.05,
                    z + t,
                    gap - t,
                    k + 5,
                );
                if full < 0.75 {
                    let vx = x - t - 0.10;
                    let c = [[0.20, 0.30, 0.31], [0.66, 0.62, 0.55], [0.40, 0.17, 0.09]]
                        [k as usize % 3];
                    p.lathe(
                        Look::Porcelain,
                        c,
                        [vx, -0.01, z + t],
                        &[
                            [0.032, 0.0],
                            [0.055, 0.05],
                            [0.050, 0.10],
                            [0.022, 0.14],
                            [0.028, 0.165],
                            [0.024, 0.165],
                            [0.0, 0.15],
                        ],
                        24,
                    );
                }
            }
        }
        I::Books => {
            // a stack lying flat
            let n = ((h / 0.032).round() as u32).max(1);
            let mut z = 0.0;
            const INK: [C; 5] = [
                [0.33, 0.07, 0.05],
                [0.06, 0.12, 0.20],
                [0.55, 0.50, 0.42],
                [0.09, 0.17, 0.12],
                [0.44, 0.30, 0.13],
            ];
            for k in 0..n {
                let t = h / n as f32;
                let turn = (p.chance(k + 5) - 0.5) * 0.4;
                let s = 1.0 - 0.16 * k as f32 / n as f32;
                let mut q = p.within(Vec3::new(0.0, 0.0, z), Quat::from_rotation_z(turn));
                let c = INK[(q.chance(k) * 4.99) as usize];
                let (a, b) = (x * s, y * s);
                q.block(Look::Leather, c, [-a, -b, 0.0], [a, b, 0.0024], 0.001);
                q.block(
                    Look::Paper,
                    [0.72, 0.68, 0.58],
                    [-a + 0.004, -b + 0.004, 0.0024],
                    [a - 0.004, b - 0.001, t - 0.0024],
                    0.0,
                );
                q.block(
                    Look::Leather,
                    c,
                    [-a, b - 0.002, 0.0],
                    [a, b + 0.002, t],
                    0.0015,
                );
                q.block(Look::Leather, c, [-a, -b, t - 0.0024], [a, b, t], 0.001);
                z += t;
            }
        }
        I::Rug => {
            const DYE: [[C; 2]; 4] = [
                [[0.30, 0.07, 0.05], [0.52, 0.46, 0.36]],
                [[0.10, 0.155, 0.215], [0.56, 0.52, 0.44]],
                [[0.50, 0.46, 0.38], [0.24, 0.22, 0.19]],
                [[0.23, 0.26, 0.19], [0.54, 0.49, 0.38]],
            ];
            let c = DYE[(p.chance(4) * 3.99) as usize];
            let z = h.max(0.010);
            let (a, b) = (x, y);
            // border, field and guard stripes are separate weaves
            for (k, (e, col)) in [(0.0, c[0]), (0.10, c[1]), (0.125, c[0]), (0.26, c[1])]
                .into_iter()
                .enumerate()
            {
                p.block(
                    Look::Carpet,
                    col,
                    [-a + e, -b + e, 0.0],
                    [a - e, b - e, z + 0.0006 * k as f32],
                    0.001,
                );
            }
            let (nx, ny) = (((a - 0.35) / 0.22) as i32, ((b - 0.35) / 0.22) as i32);
            for i in -nx..=nx {
                for j in -ny..=ny {
                    if (i + j) % 2 == 0 {
                        let mut q = p.within(
                            Vec3::new(i as f32 * 0.22, j as f32 * 0.22, 0.0),
                            Quat::from_rotation_z(PI / 4.0),
                        );
                        q.block(
                            Look::Carpet,
                            c[0],
                            [-0.052, -0.052, 0.0],
                            [0.052, 0.052, z + 0.0025],
                            0.001,
                        );
                        q.block(
                            Look::Carpet,
                            c[1],
                            [-0.022, -0.022, 0.0],
                            [0.022, 0.022, z + 0.0031],
                            0.001,
                        );
                    }
                }
            }
        }
        I::Picture => picture(p, w, h),
        I::Lamp => lamp(p, w, h),
        I::Plant => plant(p, w, h),
        I::Nightstand => craft::chest(p, Look::Varnish, WALNUT, w, d, h, 1, 2),
        I::Dresser => {
            craft::chest(
                p,
                Look::Varnish,
                wood,
                w,
                d,
                h,
                (w / 0.62).round().max(1.0) as usize,
                3,
            );
            if w > 0.9 {
                lamp(
                    &mut p.within(Vec3::new(-x + 0.20, 0.03, h), Quat::IDENTITY),
                    0.26,
                    0.48,
                );
                p.lathe(
                    Look::Porcelain,
                    [0.30, 0.37, 0.38],
                    [x - 0.22, 0.02, h],
                    &[
                        [0.035, 0.0],
                        [0.075, 0.07],
                        [0.065, 0.15],
                        [0.025, 0.21],
                        [0.036, 0.245],
                        [0.030, 0.245],
                        [0.0, 0.22],
                    ],
                    28,
                );
            }
        }
        I::Wardrobe => {
            let (paint, tone) = if old {
                (Look::Varnish, wood)
            } else {
                (Look::Paint, WHITE)
            };
            p.block(paint, tone, [-x, -y + 0.021, 0.07], [x, y, h - 0.05], 0.002);
            p.block(
                paint,
                tone,
                [-x + 0.02, -y + 0.05, 0.0],
                [x - 0.02, y, 0.07],
                0.0,
            );
            p.block(
                paint,
                tone,
                [-x - 0.03, -y - 0.015, h - 0.05],
                [x + 0.03, y, h],
                0.010,
            );
            for (a, b, k) in [(-x, 0.0, -0.045), (0.0, x, 0.045)] {
                front(
                    p,
                    WHITE,
                    [a, b],
                    [0.40, h - 0.055],
                    -y + 0.021,
                    Some((k, 1.05, true)),
                );
                front(
                    p,
                    WHITE,
                    [a, b],
                    [0.075, 0.398],
                    -y + 0.021,
                    Some(((a + b) / 2.0, 0.24, false)),
                );
            }
        }
        I::Shelving => {
            let c = if room.kind == RoomKind::Garage {
                [0.10; 3]
            } else {
                WHITE
            };
            let look = if room.kind == RoomKind::Garage {
                Look::BlackMetal
            } else {
                Look::Paint
            };
            for (a, b) in [
                (-x, -y),
                (x - 0.03, -y),
                (-x, y - 0.03),
                (x - 0.03, y - 0.03),
            ] {
                p.block(look, c, [a, b, 0.0], [a + 0.03, b + 0.03, h], 0.002);
            }
            for k in 0..4 {
                let z = 0.12 + (h - 0.16) * k as f32 / 3.0;
                p.block(look, c, [-x, -y, z], [x, y, z + 0.022], 0.002);
                if k == 3 {
                    continue;
                }
                let mut u = -x + 0.05;
                let mut j = 0;
                while u < x - 0.36 {
                    j += 1;
                    let salt = k * 31 + j;
                    let bw = 0.26 + 0.16 * p.chance(salt);
                    let bh = 0.16 + 0.20 * p.chance(salt + 100);
                    if p.chance(salt + 200) < 0.8 && u + bw < x - 0.03 {
                        if room.kind == RoomKind::Closet {
                            // folded clothes
                            const DYE: [C; 6] = [
                                [0.12, 0.17, 0.26],
                                [0.60, 0.57, 0.52],
                                [0.28, 0.09, 0.08],
                                [0.20, 0.24, 0.17],
                                [0.42, 0.34, 0.24],
                                [0.09, 0.09, 0.10],
                            ];
                            for f in 0..(bh / 0.05) as u32 {
                                let c = DYE[(p.chance(salt + 300 + f * 7) * 5.99) as usize];
                                let z = z + 0.022 + 0.047 * f as f32;
                                p.cushion(
                                    Look::Fabric,
                                    c,
                                    [u, -y + 0.05, z],
                                    [u + bw, y - 0.05, z + 0.052],
                                    0.22,
                                );
                            }
                        } else {
                            carton(
                                p,
                                [u, -y + 0.04, z + 0.022],
                                [u + bw, y - 0.04, z + 0.022 + bh],
                            );
                        }
                    }
                    u += bw + 0.04;
                }
            }
        }
        I::Box => carton(p, [-x, -y, 0.0], [x, y, h]),
        I::BaseCabinet => {
            let c = sch.cabinet;
            p.block(
                Look::Paint,
                c,
                [-x, -y + 0.021, 0.105],
                [x, y, h - 0.032],
                0.0,
            );
            p.block(
                Look::Paint,
                [0.05; 3],
                [-x, -y + 0.085, 0.0],
                [x, y, 0.105],
                0.0,
            );
            let top = h - 0.036;
            let sink = w > 0.8;
            let drawer = 0.155;
            if !sink {
                front(
                    p,
                    c,
                    [-x, x],
                    [top - drawer, top],
                    -y + 0.021,
                    Some((0.0, top - drawer / 2.0, false)),
                );
            } else {
                front(p, c, [-x, x], [top - drawer, top], -y + 0.021, None);
            }
            let z1 = top - drawer - 0.003;
            if w > 0.52 {
                front(
                    p,
                    c,
                    [-x, 0.0],
                    [0.108, z1],
                    -y + 0.021,
                    Some((-0.035, z1 - 0.12, true)),
                );
                front(
                    p,
                    c,
                    [0.0, x],
                    [0.108, z1],
                    -y + 0.021,
                    Some((0.035, z1 - 0.12, true)),
                );
            } else {
                front(
                    p,
                    c,
                    [-x, x],
                    [0.108, z1],
                    -y + 0.021,
                    Some((x - 0.035, z1 - 0.12, true)),
                );
            }
        }
        I::WallCabinet => {
            let c = sch.cabinet;
            p.block(Look::Paint, c, [-x, -y + 0.021, 0.0], [x, y, h - 0.06], 0.0);
            if w > 0.52 {
                front(
                    p,
                    c,
                    [-x, 0.0],
                    [0.0, h - 0.063],
                    -y + 0.021,
                    Some((-0.035, 0.12, true)),
                );
                front(
                    p,
                    c,
                    [0.0, x],
                    [0.0, h - 0.063],
                    -y + 0.021,
                    Some((0.035, 0.12, true)),
                );
            } else {
                front(
                    p,
                    c,
                    [-x, x],
                    [0.0, h - 0.063],
                    -y + 0.021,
                    Some((x - 0.035, 0.12, true)),
                );
            }
            p.mould(
                Look::Paint,
                c,
                &[
                    [-y + 0.02, h - 0.075],
                    [-y - 0.006, h - 0.07],
                    [-y - 0.014, h - 0.045],
                    [-y - 0.045, h - 0.012],
                    [-y - 0.045, h],
                    [y, h],
                    [y, h - 0.06],
                    [-y + 0.02, h - 0.06],
                ],
                -x,
                x,
                [[0.0; 2]; 2],
            );
        }
        I::Sink => {
            // undermount basin and a gooseneck tap; the counter leaves the hole
            let (t, z) = (0.004, -0.030);
            let steel = [0.60, 0.60, 0.59];
            p.block(
                Look::Steel,
                steel,
                [-x, -y, z - 0.21],
                [x, y, z - 0.21 + t],
                0.0,
            );
            for s in [-1.0f32, 1.0] {
                p.block(
                    Look::Steel,
                    steel,
                    [s * x, -y, z - 0.21],
                    [s * (x - t), y, z],
                    0.0,
                );
                p.block(
                    Look::Steel,
                    steel,
                    [-x, s * y, z - 0.21],
                    [x, s * (y - t), z],
                    0.0,
                );
            }
            p.lathe(
                Look::Steel,
                [0.3; 3],
                [0.0, 0.02, z - 0.206],
                &[[0.045, 0.0], [0.045, 0.002], [0.0, 0.001]],
                20,
            );
            let c = Vec3::new(0.0, y + 0.045, 0.0);
            tap(p, c, 0.36, 0.20, NICKEL, Look::Steel);
        }
        I::Stove => stove(p, x, y, h),
        I::RangeHood => {
            let c = [0.62, 0.62, 0.61];
            let (fx, fy) = (0.15, 0.13);
            p.block(Look::Steel, c, [-x, -y, 0.0], [x, y, 0.055], 0.002);
            // canopy narrows to the chimney
            let lower = [[-x, -y], [x, -y], [x, y], [-x, y]];
            let upper = [[-fx, y - 2.0 * fy], [fx, y - 2.0 * fy], [fx, y], [-fx, y]];
            solid(p, Look::Steel, c, &lower, 0.055, &upper, 0.24);
            p.block(Look::Steel, c, [-fx, y - 2.0 * fy, 0.24], [fx, y, h], 0.001);
            p.block(
                Look::Glow,
                [1.0, 0.90, 0.72],
                [-0.22, -0.03, -0.001],
                [-0.16, 0.03, 0.002],
                0.0,
            );
            p.block(
                Look::Glow,
                [1.0, 0.90, 0.72],
                [0.16, -0.03, -0.001],
                [0.22, 0.03, 0.002],
                0.0,
            );
        }
        I::Fridge => {
            let c = [0.58, 0.58, 0.575];
            p.block(
                Look::Steel,
                [0.16; 3],
                [-x, -y + 0.075, 0.02],
                [x, y, h - 0.01],
                0.003,
            );
            let split = 0.62;
            for (a, b) in [(-x, 0.0), (0.0, x)] {
                p.block(
                    Look::Steel,
                    c,
                    [a + 0.002, -y, split + 0.004],
                    [b - 0.002, -y + 0.072, h],
                    0.010,
                );
            }
            p.block(
                Look::Steel,
                c,
                [-x + 0.002, -y, 0.05],
                [x - 0.002, -y + 0.072, split],
                0.010,
            );
            for s in [-1.0f32, 1.0] {
                handle(p, [s * 0.045, -y, 0.95], [s * 0.045, -y, 1.55]);
            }
            handle(
                p,
                [-x + 0.12, -y, split - 0.07],
                [x - 0.12, -y, split - 0.07],
            );
            p.block(
                Look::Plastic,
                BLACK,
                [-x + 0.12, -y - 0.001, 1.12],
                [-x + 0.30, -y + 0.01, 1.42],
                0.004,
            );
        }
        I::Fireplace => {
            let stain = [0.205, 0.098, 0.046];
            victorian::fireplace(p, x, y, h, room.finishes.wall, stain);
        }
        I::Dishwasher => {
            p.block(
                Look::Steel,
                [0.58; 3],
                [-x + 0.003, -y, 0.11],
                [x - 0.003, -y + 0.05, h - 0.036],
                0.004,
            );
            p.block(
                Look::Paint,
                [0.05; 3],
                [-x, -y + 0.05, 0.0],
                [x, y, h - 0.033],
                0.0,
            );
            handle(p, [-x + 0.06, -y, h - 0.12], [x - 0.06, -y, h - 0.12]);
        }
        I::KitchenIsland => {
            let c = if sch.cabinet == WHITE {
                [0.10, 0.155, 0.20]
            } else {
                WHITE
            };
            // working side towards the counters (+Y), seats under the overhang (-Y)
            let (f, b) = (y - 0.03, -y + 0.30);
            p.block(
                Look::Paint,
                c,
                [-x + 0.03, b, 0.09],
                [x - 0.03, f - 0.021, h - 0.04],
                0.0,
            );
            p.block(
                Look::Paint,
                [0.05; 3],
                [-x + 0.06, b + 0.05, 0.0],
                [x - 0.06, f - 0.08, 0.09],
                0.0,
            );
            let n = ((w - 0.06) / 0.5).round().max(2.0);
            let cw = (w - 0.06) / n;
            {
                let mut q = p.within(Vec3::ZERO, Quat::from_rotation_z(PI));
                for k in 0..n as usize {
                    let a = -x + 0.03 + cw * k as f32;
                    for (z0, z1) in [(0.095, 0.40), (0.403, 0.70), (0.703, h - 0.042)] {
                        front(
                            &mut q,
                            c,
                            [a, a + cw],
                            [z0, z1],
                            -f + 0.021,
                            Some((a + cw / 2.0, (z0 + z1) / 2.0, false)),
                        );
                    }
                }
            }
            for k in 0..n as usize {
                let a = -x + 0.03 + cw * k as f32;
                front(p, c, [a, a + cw], [0.095, h - 0.042], b, None);
            }
            for s in [-1.0f32, 1.0] {
                // ends: turned so that their face looks along +X or -X
                let mut q = p.within(Vec3::ZERO, Quat::from_rotation_z(s * FRAC_PI_2));
                let span = if s > 0.0 { [b, f] } else { [-f, -b] };
                front(&mut q, c, span, [0.095, h - 0.042], -x + 0.03, None);
            }
            p.block(
                Look::Stone,
                sch.counter,
                [-x, -y, h - 0.040],
                [x, y, h],
                0.004,
            );
        }
        I::Microwave => {
            p.block(
                Look::Steel,
                [0.55; 3],
                [-x, -y + 0.02, 0.008],
                [x, y, h],
                0.006,
            );
            p.block(
                Look::Screen,
                [0.012; 3],
                [-x + 0.01, -y, 0.02],
                [x - 0.13, -y + 0.02, h - 0.012],
                0.003,
            );
            p.block(
                Look::Plastic,
                BLACK,
                [x - 0.125, -y + 0.004, 0.02],
                [x - 0.008, -y + 0.02, h - 0.012],
                0.002,
            );
            handle(p, [x - 0.145, -y, 0.05], [x - 0.145, -y, h - 0.05]);
        }
        I::Mug => {
            const GLAZE: [C; 4] = [
                [0.70, 0.68, 0.64],
                [0.07, 0.13, 0.18],
                [0.46, 0.20, 0.08],
                [0.24, 0.32, 0.25],
            ];
            mug(p, GLAZE[set % 4], 0.040, 0.095);
        }
        I::Plate => {
            if h > 0.05 {
                // bowl with fruit
                p.lathe(
                    Look::Varnish,
                    OAK,
                    [0.0; 3],
                    &[
                        [x * 0.35, 0.0],
                        [x * 0.8, h * 0.4],
                        [x, h * 0.8],
                        [x - 0.008, h * 0.8],
                        [x * 0.75, h * 0.42],
                        [x * 0.3, 0.012],
                        [0.0, 0.010],
                    ],
                    32,
                );
                for k in 0..6u32 {
                    let a = k as f32 * 2.4;
                    let r = if k == 0 { 0.0 } else { x * 0.45 };
                    let c = [[0.52, 0.10, 0.03], [0.58, 0.42, 0.04], [0.26, 0.36, 0.05]]
                        [k as usize % 3];
                    p.cushion(
                        Look::Porcelain,
                        c,
                        [a.cos() * r - 0.036, a.sin() * r - 0.036, h * 0.36],
                        [a.cos() * r + 0.036, a.sin() * r + 0.036, h * 0.36 + 0.070],
                        1.0,
                    );
                }
            } else {
                p.lathe(
                    Look::Porcelain,
                    CHINA,
                    [0.0; 3],
                    &[
                        [x * 0.55, 0.0],
                        [x * 0.6, 0.004],
                        [x, 0.018],
                        [x, 0.021],
                        [x * 0.62, 0.0075],
                        [0.0, 0.0065],
                    ],
                    36,
                );
                p.lathe(
                    Look::Porcelain,
                    CHINA,
                    [0.0, 0.0, 0.008],
                    &[
                        [x * 0.35, 0.0],
                        [x * 0.4, 0.004],
                        [x * 0.72, 0.015],
                        [x * 0.72, 0.018],
                        [x * 0.42, 0.007],
                        [0.0, 0.006],
                    ],
                    32,
                );
            }
        }
        I::Papers => {
            for k in 0..3u32 {
                let t = (p.chance(k) - 0.5) * 0.25;
                p.within(Vec3::Z * 0.0016 * k as f32, Quat::from_rotation_z(t))
                    .block(
                        Look::Paper,
                        [0.80, 0.80, 0.77],
                        [-x, -y, 0.0],
                        [x, y, 0.0014],
                        0.0,
                    );
            }
        }
        I::Toilet => toilet(p, x, y, h),
        I::Basin => vanity(p, x, y, h, sch),
        I::Bathtub => tub(p, x, y, h),
        I::Shower => shower(p, x, y, h),
        I::Washer => {
            p.block(Look::Paint, CHINA, [-x, -y + 0.02, 0.012], [x, y, h], 0.010);
            let c = Vec3::new(0.0, -y + 0.02, h * 0.50);
            let t = Quat::from_rotation_x(FRAC_PI_2);
            p.within(c, t).lathe(
                Look::Chrome,
                [0.65; 3],
                [0.0; 3],
                &[
                    [0.225, 0.0],
                    [0.225, 0.022],
                    [0.205, 0.034],
                    [0.175, 0.030],
                    [0.170, 0.012],
                    [0.225, 0.0],
                ],
                40,
            );
            p.within(c, t).lathe(
                Look::Screen,
                [0.02; 3],
                [0.0; 3],
                &[[0.172, 0.0], [0.172, 0.014], [0.10, 0.030], [0.0, 0.034]],
                32,
            );
            p.block(
                Look::Plastic,
                [0.55; 3],
                [-x + 0.02, -y + 0.012, h - 0.13],
                [x - 0.02, -y + 0.022, h - 0.02],
                0.004,
            );
            p.within(Vec3::new(0.0, -y + 0.012, h - 0.075), t).lathe(
                Look::Chrome,
                [0.65; 3],
                [0.0; 3],
                &[[0.034, 0.0], [0.032, 0.022], [0.0, 0.024]],
                24,
            );
        }
        I::WaterHeater => {
            p.lathe(
                Look::Paint,
                [0.62, 0.62, 0.60],
                [0.0; 3],
                &[[x * 0.95, 0.03], [x, 0.05], [x, h - 0.05], [x * 0.9, h]],
                36,
            );
            p.bar(
                Look::Steel,
                [0.6; 3],
                [0.0, 0.0, h],
                [0.0, 0.0, h + 0.55],
                0.05,
                18,
            );
            for s in [-1.0f32, 1.0] {
                p.bar(
                    Look::Brass,
                    [0.72, 0.36, 0.20],
                    [s * 0.14, 0.0, h - 0.01],
                    [s * 0.14, 0.0, h + 0.55],
                    0.011,
                    10,
                );
            }
        }
        I::CeilingLight => {
            let best = matches!(
                room.kind,
                RoomKind::Dining | RoomKind::Living | RoomKind::Hall | RoomKind::Office
            );
            if sch.era == Era::Victorian && best {
                let drop = 0.25;
                victorian::gasolier(&mut p.within(Vec3::Z * (h - drop), Quat::IDENTITY), drop);
            } else if h > 0.35 {
                // pendant: canopy, cord, metal shade, bulb
                p.lathe(
                    Look::BlackMetal,
                    BLACK,
                    [0.0, 0.0, h - 0.025],
                    &[[0.055, 0.0], [0.060, 0.010], [0.060, 0.025]],
                    24,
                );
                p.bar(
                    Look::BlackMetal,
                    BLACK,
                    [0.0, 0.0, 0.20],
                    [0.0, 0.0, h - 0.02],
                    0.003,
                    6,
                );
                p.lathe(
                    Look::BlackMetal,
                    BLACK,
                    [0.0; 3],
                    &[
                        [x, 0.0],
                        [x * 0.92, 0.05],
                        [x * 0.45, 0.145],
                        [0.025, 0.185],
                        [0.020, 0.21],
                        [0.0, 0.21],
                        [0.018, 0.180],
                        [x * 0.42, 0.140],
                        [x * 0.89, 0.048],
                        [x - 0.004, 0.0],
                        [x, 0.0],
                    ],
                    40,
                );
                p.lathe(
                    Look::Glow,
                    [1.0, 0.82, 0.55],
                    [0.0, 0.0, 0.055],
                    &[
                        [0.0, 0.0],
                        [0.022, 0.010],
                        [0.031, 0.034],
                        [0.022, 0.062],
                        [0.013, 0.085],
                    ],
                    16,
                );
            } else if h < 0.03 {
                p.lathe(
                    Look::Paint,
                    WHITE,
                    [0.0, 0.0, 0.010],
                    &[[x, 0.0], [x, 0.010]],
                    30,
                );
                p.lathe(
                    Look::Glow,
                    [1.0, 0.88, 0.68],
                    [0.0, 0.0, 0.007],
                    &[[x * 0.72, 0.0], [x * 0.72, 0.004]],
                    28,
                );
            } else if room.kind == RoomKind::Dining {
                chandelier(p);
            } else {
                p.lathe(
                    Look::Brass,
                    [0.60, 0.44, 0.22],
                    [0.0, 0.0, h - 0.025],
                    &[[x * 0.98, 0.0], [x, 0.010], [x, 0.025]],
                    36,
                );
                p.lathe(
                    Look::Glow,
                    [1.0, 0.87, 0.66],
                    [0.0, 0.0, h - 0.105],
                    &[
                        [0.0, 0.0],
                        [x * 0.45, 0.012],
                        [x * 0.78, 0.040],
                        [x * 0.92, 0.082],
                    ],
                    32,
                );
            }
        }
        I::Desk | I::WorkBench => {
            let c = if i.kind == I::WorkBench {
                [0.52, 0.36, 0.19]
            } else {
                wood
            };
            p.block(Look::Varnish, c, [-x, -y, h - 0.030], [x, y, h], 0.005);
            legs(
                p,
                Look::Varnish,
                c,
                x - 0.03,
                y - 0.03,
                h - 0.03,
                0.055,
                0.7,
            );
            p.block(
                Look::Varnish,
                c,
                [-x + 0.07, y - 0.055, h - 0.15],
                [x - 0.07, y - 0.037, h - 0.03],
                0.002,
            );
            for k in 0..2 {
                let a = -x + 0.09 + (w - 0.18) * k as f32 / 2.0;
                p.block(
                    Look::Varnish,
                    c,
                    [a, -y + 0.025, h - 0.135],
                    [a + (w - 0.18) / 2.0 - 0.006, -y + 0.045, h - 0.034],
                    0.003,
                );
                p.bar(
                    Look::Brass,
                    [0.6, 0.43, 0.2],
                    [a + 0.16, -y + 0.005, h - 0.085],
                    [a + 0.28, -y + 0.005, h - 0.085],
                    0.005,
                    10,
                );
            }
        }
        I::OfficeChair => office_chair(p),
        I::Monitor => {
            p.block(
                Look::Plastic,
                BLACK,
                [-x, -0.02, h - 0.36],
                [x, 0.012, h],
                0.004,
            );
            p.block(
                Look::Screen,
                [0.010, 0.012, 0.016],
                [-x + 0.008, -0.0206, h - 0.348],
                [x - 0.008, -0.019, h - 0.008],
                0.0,
            );
            p.block(
                Look::BlackMetal,
                BLACK,
                [-0.03, 0.012, 0.01],
                [0.03, 0.03, h - 0.15],
                0.003,
            );
            p.block(
                Look::BlackMetal,
                BLACK,
                [-0.12, -0.08, 0.0],
                [0.12, 0.09, 0.010],
                0.004,
            );
        }
        I::Keyboard => {
            p.block(
                Look::Plastic,
                [0.05; 3],
                [-x, -y, 0.0],
                [x, y, 0.012],
                0.003,
            );
            for r in 0..5 {
                for k in 0..15 {
                    let (a, b) = (
                        -x + 0.008 + k as f32 * (w - 0.016) / 15.0,
                        -y + 0.008 + r as f32 * (d - 0.016) / 5.0,
                    );
                    p.block(
                        Look::Plastic,
                        [0.09; 3],
                        [a, b, 0.012],
                        [a + 0.025, b + 0.021, 0.019],
                        0.002,
                    );
                }
            }
        }
        I::Laptop => {
            p.block(Look::Steel, [0.42; 3], [-x, -y, 0.0], [x, y, 0.014], 0.003);
            p.block(
                Look::Plastic,
                [0.03; 3],
                [-x + 0.02, -y + 0.09, 0.0135],
                [x - 0.02, y - 0.02, 0.0148],
                0.0,
            );
            let mut q = p.within(
                Vec3::new(0.0, y - 0.004, 0.012),
                Quat::from_rotation_x(-0.30),
            );
            q.block(
                Look::Steel,
                [0.42; 3],
                [-x, 0.0, 0.0],
                [x, 0.006, 0.215],
                0.002,
            );
            q.block(
                Look::Screen,
                [0.012; 3],
                [-x + 0.008, -0.0008, 0.012],
                [x - 0.008, 0.0004, 0.207],
                0.0,
            );
        }
        I::FilingCabinet => {
            p.block(
                Look::Paint,
                [0.22; 3],
                [-x, -y + 0.02, 0.0],
                [x, y, h],
                0.003,
            );
            for k in 0..4 {
                let z = 0.03 + (h - 0.05) * k as f32 / 4.0;
                p.block(
                    Look::Paint,
                    [0.22; 3],
                    [-x + 0.008, -y, z + 0.004],
                    [x - 0.008, -y + 0.02, z + (h - 0.05) / 4.0 - 0.004],
                    0.004,
                );
                p.block(
                    Look::Steel,
                    NICKEL,
                    [-0.06, -y - 0.018, z + 0.20],
                    [0.06, -y, z + 0.214],
                    0.004,
                );
            }
        }
        I::Car => car(p, w, d, h),
        _ => p.block(Look::Paint, [0.5; 3], [-x, -y, 0.0], [x, y, h], 0.01),
    }
}

/// Prism between two rectangles or other rings with the same number of corners, one above the other.
fn solid(p: &mut Pen, look: Look, c: C, lower: &[P], z0: f32, upper: &[P], z1: f32) {
    let piece = p.begin(look, c);
    let n = lower.len();
    let face = |p: &mut Pen, ring: &[Vec3]| {
        let m = (ring[1] - ring[0])
            .cross(ring[2] - ring[0])
            .normalize_or(Vec3::Z);
        let ids: Vec<u32> = ring.iter().map(|q| p.vertex(*q, m, *q)).collect();
        for k in 1..ids.len() - 1 {
            p.tri(piece, [ids[0], ids[k], ids[k + 1]]);
        }
    };
    let a = |k: usize| Vec3::new(lower[k % n][0], lower[k % n][1], z0);
    let b = |k: usize| Vec3::new(upper[k % n][0], upper[k % n][1], z1);
    for k in 0..n {
        face(p, &[a(k), a(k + 1), b(k + 1), b(k)]);
    }
    face(p, &(0..n).map(b).collect::<Vec<_>>());
    face(p, &(0..n).rev().map(a).collect::<Vec<_>>());
}

fn carton(p: &mut Pen, lo: [f32; 3], hi: [f32; 3]) {
    p.block(Look::Paper, [0.40, 0.27, 0.15], lo, hi, 0.003);
    let c = (lo[0] + hi[0]) / 2.0;
    p.block(
        Look::Plastic,
        [0.48, 0.36, 0.20],
        [c - 0.024, lo[1] - 0.0006, hi[2] - 0.05],
        [c + 0.024, hi[1] + 0.0006, hi[2] + 0.0006],
        0.0,
    );
}

fn handle(p: &mut Pen, a: [f32; 3], b: [f32; 3]) {
    let (a, b) = (Vec3::from(a), Vec3::from(b));
    let o = Vec3::NEG_Y * 0.045;
    p.bar(
        Look::Steel,
        NICKEL,
        (a + o).to_array(),
        (b + o).to_array(),
        0.0095,
        14,
    );
    for t in [0.06, 0.94] {
        let q = a.lerp(b, t);
        p.bar(
            Look::Steel,
            NICKEL,
            q.to_array(),
            (q + o).to_array(),
            0.007,
            10,
        );
    }
}

/// Gooseneck tap standing at `c`, reaching towards -Y.
fn tap(p: &mut Pen, c: Vec3, h: f32, reach: f32, color: C, look: Look) {
    p.lathe(
        look,
        color,
        c.to_array(),
        &[[0.026, 0.0], [0.026, 0.008], [0.016, 0.016], [0.0125, 0.05]],
        20,
    );
    let r = reach / 2.0;
    let mut last = c + Vec3::Z * 0.04;
    let mut go = |p: &mut Pen, q: Vec3| {
        p.bar(look, color, last.to_array(), q.to_array(), 0.0115, 14);
        last = q;
    };
    go(p, c + Vec3::Z * (h - r));
    for k in 1..=10 {
        let a = PI * k as f32 / 10.0;
        go(p, c + Vec3::new(0.0, -r + r * a.cos(), h - r + r * a.sin()));
    }
    go(p, c + Vec3::new(0.0, -reach, h - r - 0.055));
    p.bar(
        look,
        color,
        [c.x + 0.012, c.y, c.z + 0.055],
        [c.x + 0.085, c.y - 0.01, c.z + 0.085],
        0.006,
        10,
    );
}

fn picture(p: &mut Pen, w: f32, h: f32) {
    let (x, f) = (w / 2.0, 0.026);
    let frame = [BLACK, WALNUT, [0.62, 0.46, 0.20], WHITE][(p.chance(1) * 3.99) as usize];
    let look = if frame == WALNUT {
        Look::Varnish
    } else {
        Look::Paint
    };
    p.block(look, frame, [-x, -0.022, 0.0], [-x + f, 0.012, h], 0.003);
    p.block(look, frame, [x - f, -0.022, 0.0], [x, 0.012, h], 0.003);
    p.block(look, frame, [-x + f, -0.022, 0.0], [x - f, 0.012, f], 0.003);
    p.block(
        look,
        frame,
        [-x + f, -0.022, h - f],
        [x - f, 0.012, h],
        0.003,
    );
    let mat = 0.055_f32.min(w * 0.12);
    p.block(
        Look::Paper,
        [0.80, 0.79, 0.75],
        [-x + f, -0.010, f],
        [x - f, 0.010, h - f],
        0.0,
    );
    // a small landscape in bands: sky, hills, field
    let (a, b, z0, z1) = (-x + f + mat, x - f - mat, f + mat, h - f - mat);
    const SKY: [C; 4] = [
        [0.42, 0.52, 0.60],
        [0.66, 0.46, 0.30],
        [0.52, 0.55, 0.52],
        [0.20, 0.27, 0.38],
    ];
    let k = (p.chance(2) * 3.99) as usize;
    p.block(Look::Paper, SKY[k], [a, -0.0108, z0], [b, -0.0098, z1], 0.0);
    for j in 0..4u32 {
        let t = 0.62 - 0.17 * j as f32;
        let s = 0.75 - 0.19 * j as f32;
        let c = [
            SKY[k][0] * s * 0.62,
            SKY[k][1] * s * 0.78,
            SKY[k][2] * s * 0.62,
        ];
        let n = 14;
        let (q, r) = (p.chance(10 + j) * 6.0, 2.0 + 3.0 * p.chance(20 + j));
        let mut poly: Vec<P> = vec![[b, z0], [a, z0]];
        for i in 0..=n {
            let u = i as f32 / n as f32;
            let z = t + 0.07 * (u * r + q).sin() + 0.022 * (u * 13.0 + q * 3.0).sin();
            poly.push([a + (b - a) * u, z0 + (z1 - z0) * z.clamp(0.02, 0.98)]);
        }
        let y = -0.0111 - 0.0003 * j as f32;
        plate(p, Look::Paper, c, &poly, y, -0.0100);
    }
}

fn chandelier(p: &mut Pen) {
    let brass = [0.62, 0.45, 0.22];
    let top = 0.20;
    p.lathe(
        Look::Brass,
        brass,
        [0.0, 0.0, top - 0.03],
        &[[0.05, 0.0], [0.065, 0.012], [0.065, 0.03]],
        24,
    );
    p.bar(
        Look::Brass,
        brass,
        [0.0, 0.0, -0.45],
        [0.0, 0.0, top - 0.02],
        0.006,
        10,
    );
    p.lathe(
        Look::Brass,
        brass,
        [0.0, 0.0, -0.62],
        &[
            [0.0, 0.0],
            [0.022, 0.03],
            [0.012, 0.06],
            [0.036, 0.10],
            [0.016, 0.15],
            [0.010, 0.20],
        ],
        20,
    );
    for k in 0..6 {
        let a = TAU * k as f32 / 6.0;
        let d = Vec3::new(a.cos(), a.sin(), 0.0);
        let mut last = Vec3::Z * -0.52;
        for i in 1..=7 {
            let t = i as f32 / 7.0;
            let q = d * 0.31 * t + Vec3::Z * (-0.52 - 0.07 * (t * PI).sin() + 0.05 * t);
            p.bar(Look::Brass, brass, last.to_array(), q.to_array(), 0.0055, 8);
            last = q;
        }
        let e = last.to_array();
        p.lathe(
            Look::Brass,
            brass,
            e,
            &[[0.012, 0.0], [0.032, 0.010], [0.012, 0.014]],
            16,
        );
        p.lathe(
            Look::Paint,
            [0.80, 0.77, 0.68],
            e,
            &[[0.0105, 0.012], [0.0105, 0.085]],
            12,
        );
        p.lathe(
            Look::Glow,
            [1.0, 0.80, 0.50],
            [e[0], e[1], e[2] + 0.085],
            &[[0.007, 0.0], [0.014, 0.018], [0.009, 0.040], [0.0, 0.055]],
            12,
        );
    }
}

fn office_chair(p: &mut Pen) {
    let c = [0.045, 0.045, 0.05];
    for k in 0..5 {
        let a = TAU * k as f32 / 5.0 + 0.3;
        let e = Vec3::new(a.cos() * 0.30, a.sin() * 0.30, 0.062);
        p.bar(
            Look::BlackMetal,
            c,
            [0.0, 0.0, 0.10],
            e.to_array(),
            0.016,
            10,
        );
        p.within(
            e + Vec3::new(0.0, 0.0, -0.032),
            Quat::from_rotation_z(a) * Quat::from_rotation_x(FRAC_PI_2),
        )
        .lathe(
            Look::Plastic,
            BLACK,
            [0.0, 0.0, -0.018],
            &[[0.030, 0.0], [0.030, 0.036]],
            16,
        );
    }
    p.bar(
        Look::Chrome,
        [0.6; 3],
        [0.0, 0.0, 0.08],
        [0.0, 0.0, 0.42],
        0.022,
        16,
    );
    p.cushion(
        Look::Fabric,
        c,
        [-0.25, -0.25, 0.42],
        [0.25, 0.24, 0.51],
        0.30,
    );
    p.within(Vec3::new(0.0, 0.25, 0.60), Quat::from_rotation_x(-0.12))
        .cushion(
            Look::Fabric,
            c,
            [-0.22, -0.035, 0.0],
            [0.22, 0.035, 0.50],
            0.35,
        );
    p.bar(
        Look::BlackMetal,
        c,
        [0.0, 0.18, 0.45],
        [0.0, 0.28, 0.66],
        0.014,
        8,
    );
    for s in [-1.0f32, 1.0] {
        p.bar(
            Look::BlackMetal,
            c,
            [s * 0.24, 0.05, 0.46],
            [s * 0.28, 0.05, 0.68],
            0.011,
            8,
        );
        p.cushion(
            Look::Plastic,
            c,
            [s * 0.28 - 0.035, -0.13, 0.67],
            [s * 0.28 + 0.035, 0.15, 0.70],
            0.3,
        );
    }
}

fn stove(p: &mut Pen, x: f32, y: f32, h: f32) {
    let c = [0.58, 0.58, 0.575];
    p.block(
        Look::Steel,
        [0.20; 3],
        [-x + 0.002, -y + 0.045, 0.02],
        [x - 0.002, y, h - 0.02],
        0.0,
    );
    p.block(
        Look::Steel,
        c,
        [-x + 0.004, -y + 0.004, 0.27],
        [x - 0.004, -y + 0.045, h - 0.135],
        0.006,
    );
    p.block(
        Look::Screen,
        [0.012; 3],
        [-x + 0.09, -y + 0.0032, 0.36],
        [x - 0.09, -y + 0.02, h - 0.26],
        0.002,
    );
    p.block(
        Look::Steel,
        c,
        [-x + 0.004, -y + 0.004, 0.06],
        [x - 0.004, -y + 0.045, 0.262],
        0.006,
    );
    handle(
        p,
        [-x + 0.05, -y + 0.004, h - 0.175],
        [x - 0.05, -y + 0.004, h - 0.175],
    );
    p.block(
        Look::Steel,
        c,
        [-x + 0.002, -y, h - 0.13],
        [x - 0.002, -y + 0.05, h - 0.01],
        0.004,
    );
    for k in 0..5 {
        let u = -x + 0.10 + (2.0 * x - 0.20) * k as f32 / 4.0;
        p.within(
            Vec3::new(u, -y, h - 0.070),
            Quat::from_rotation_x(FRAC_PI_2),
        )
        .lathe(
            Look::BlackMetal,
            BLACK,
            [0.0; 3],
            &[[0.026, 0.0], [0.024, 0.026], [0.0, 0.028]],
            20,
        );
    }
    p.block(
        Look::BlackMetal,
        BLACK,
        [-x + 0.004, -y + 0.004, h - 0.02],
        [x - 0.004, y - 0.03, h + 0.002],
        0.003,
    );
    p.block(
        Look::Steel,
        c,
        [-x + 0.004, y - 0.03, h - 0.02],
        [x - 0.004, y, h + 0.045],
        0.004,
    );
    for (a, b) in [(-0.21, -0.15), (0.21, -0.15), (-0.21, 0.13), (0.21, 0.13)] {
        p.lathe(
            Look::BlackMetal,
            [0.03; 3],
            [a, b, h + 0.002],
            &[[0.050, 0.0], [0.050, 0.010], [0.036, 0.018], [0.0, 0.020]],
            20,
        );
    }
    for u in [-0.35f32, -0.21, -0.07, 0.07, 0.21, 0.35] {
        p.block(
            Look::BlackMetal,
            [0.03; 3],
            [u - 0.006, -y + 0.05, h + 0.022],
            [u + 0.006, y - 0.06, h + 0.036],
            0.002,
        );
    }
    for v in [-0.27f32, -0.15, -0.01, 0.13, 0.25] {
        p.block(
            Look::BlackMetal,
            [0.03; 3],
            [-0.355, v - 0.006, h + 0.022],
            [0.355, v + 0.006, h + 0.036],
            0.002,
        );
    }
    // kettle on the back burner
    let k = [0.21, 0.13, h + 0.036];
    p.lathe(
        Look::Paint,
        [0.36, 0.045, 0.03],
        k,
        &[
            [0.085, 0.0],
            [0.095, 0.02],
            [0.090, 0.07],
            [0.055, 0.115],
            [0.030, 0.122],
            [0.012, 0.128],
            [0.014, 0.140],
            [0.0, 0.145],
        ],
        28,
    );
    p.bar(
        Look::Paint,
        [0.36, 0.045, 0.03],
        [k[0] - 0.07, k[1], k[2] + 0.06],
        [k[0] - 0.135, k[1], k[2] + 0.115],
        0.013,
        12,
    );
    let mut last: Option<Vec3> = None;
    for i in 0..=8 {
        let a = PI * i as f32 / 8.0;
        let q = Vec3::new(k[0] + 0.075 * a.cos(), k[1], k[2] + 0.095 + 0.10 * a.sin());
        if let Some(l) = last {
            p.bar(
                Look::BlackMetal,
                BLACK,
                l.to_array(),
                q.to_array(),
                0.006,
                8,
            );
        }
        last = Some(q);
    }
}

fn toilet(p: &mut Pen, x: f32, y: f32, h: f32) {
    let c = CHINA;
    p.cushion(
        Look::Porcelain,
        c,
        [-x, y - 0.19, 0.38],
        [x, y - 0.005, h - 0.035],
        0.12,
    );
    p.cushion(
        Look::Porcelain,
        c,
        [-x - 0.008, y - 0.20, h - 0.038],
        [x + 0.008, y, h],
        0.20,
    );
    p.bar(
        Look::Chrome,
        [0.65; 3],
        [-x + 0.05, y - 0.195, h - 0.10],
        [-x + 0.05, y - 0.22, h - 0.10],
        0.011,
        12,
    );
    p.bar(
        Look::Chrome,
        [0.65; 3],
        [-x + 0.05, y - 0.218, h - 0.10],
        [-x + 0.11, y - 0.222, h - 0.105],
        0.006,
        10,
    );
    // bowl: an oval turned from foot to rim
    let oval = |p: &mut Pen, look: Look, c: C, rings: &[(f32, f32, f32, f32)]| {
        let piece = p.begin(look, c);
        const N: u32 = 32;
        let mut at: Vec<u32> = Vec::new();
        for (k, &(rx, ry, cy, z)) in rings.iter().enumerate() {
            let (a, b) = (
                rings[k.saturating_sub(1)],
                rings[(k + 1).min(rings.len() - 1)],
            );
            let lean = (b.3 - a.3).hypot(b.0 - a.0).max(1e-5);
            at.push(p.mesh.positions.len() as u32);
            for i in 0..=N {
                let t = (i % N) as f32 / N as f32 * TAU;
                let q = Vec3::new(rx * t.cos(), cy + ry * t.sin(), z);
                let m = Vec3::new(
                    t.cos() * (b.3 - a.3) / lean,
                    t.sin() * (b.3 - a.3) / lean,
                    -(b.0 - a.0) / lean,
                )
                .normalize_or(Vec3::Z);
                p.vertex(q, m, q);
            }
        }
        for w in at.windows(2) {
            for i in 0..N {
                p.quad(piece, [w[0] + i, w[0] + i + 1, w[1] + i + 1, w[1] + i]);
            }
        }
        for (r, up) in [(rings[0], -1.0f32), (rings[rings.len() - 1], 1.0)] {
            let m = p.vertex(Vec3::new(0.0, r.2, r.3), Vec3::Z * up, Vec3::ZERO);
            let first = p.mesh.positions.len() as u32;
            for i in 0..=N {
                let t = (i % N) as f32 / N as f32 * TAU;
                p.vertex(
                    Vec3::new(r.0 * t.cos(), r.2 + r.1 * t.sin(), r.3),
                    Vec3::Z * up,
                    Vec3::ZERO,
                );
            }
            for i in 0..N {
                p.tri(
                    piece,
                    if up > 0.0 {
                        [m, first + i, first + i + 1]
                    } else {
                        [m, first + i + 1, first + i]
                    },
                );
            }
        }
    };
    let cy = -0.09;
    oval(
        p,
        Look::Porcelain,
        c,
        &[
            (0.105, 0.24, 0.04, 0.0),
            (0.10, 0.23, 0.04, 0.05),
            (0.105, 0.21, 0.02, 0.16),
            (0.155, 0.23, -0.04, 0.28),
            (0.182, 0.245, cy, 0.37),
            (0.185, 0.25, cy, 0.395),
        ],
    );
    p.block(
        Look::Porcelain,
        c,
        [-0.13, y - 0.22, 0.20],
        [0.13, y - 0.03, 0.40],
        0.03,
    );
    oval(
        p,
        Look::Porcelain,
        c,
        &[
            (0.186, 0.252, cy, 0.398),
            (0.190, 0.256, cy, 0.405),
            (0.188, 0.254, cy, 0.420),
            (0.180, 0.246, cy, 0.425),
        ],
    );
    oval(
        p,
        Look::Porcelain,
        c,
        &[
            (0.184, 0.250, cy, 0.427),
            (0.188, 0.254, cy, 0.433),
            (0.182, 0.248, cy, 0.444),
            (0.12, 0.17, cy, 0.450),
        ],
    );
    // paper on a holder
    p.bar(
        Look::Paper,
        [0.80, 0.79, 0.76],
        [x + 0.10, 0.10, 0.62],
        [x + 0.10, 0.20, 0.62],
        0.052,
        24,
    );
    p.bar(
        Look::Chrome,
        [0.65; 3],
        [x + 0.10, 0.08, 0.62],
        [x + 0.10, 0.22, 0.62],
        0.008,
        10,
    );
}

fn vanity(p: &mut Pen, x: f32, y: f32, h: f32, sch: &crate::dress::Scheme) {
    let c = sch.cabinet;
    p.block(
        Look::Paint,
        c,
        [-x, -y + 0.021, 0.10],
        [x, y, h - 0.03],
        0.0,
    );
    p.block(
        Look::Paint,
        [0.05; 3],
        [-x, -y + 0.07, 0.0],
        [x, y, 0.10],
        0.0,
    );
    front(
        p,
        c,
        [-x, 0.0],
        [0.105, h - 0.034],
        -y + 0.021,
        Some((-0.035, h - 0.17, true)),
    );
    front(
        p,
        c,
        [0.0, x],
        [0.105, h - 0.034],
        -y + 0.021,
        Some((0.035, h - 0.17, true)),
    );
    p.block(
        Look::Stone,
        [0.78, 0.77, 0.75],
        [-x - 0.012, -y - 0.012, h - 0.030],
        [x + 0.012, y, h],
        0.003,
    );
    p.block(
        Look::Stone,
        [0.78, 0.77, 0.75],
        [-x - 0.012, y - 0.02, h],
        [x + 0.012, y, h + 0.10],
        0.002,
    );
    p.lathe(
        Look::Porcelain,
        CHINA,
        [0.0, -0.03, h],
        &[
            [0.10, 0.0],
            [0.15, 0.03],
            [0.195, 0.11],
            [0.188, 0.112],
            [0.14, 0.036],
            [0.04, 0.020],
            [0.0, 0.018],
        ],
        40,
    );
    tap(
        p,
        Vec3::new(0.0, y - 0.05, h),
        0.27,
        0.13,
        [0.65; 3],
        Look::Chrome,
    );
    // mirror and light over it
    let (mx, z0, z1) = (x * 0.92, h + 0.24, h + 1.08);
    p.block(
        Look::BlackMetal,
        BLACK,
        [-mx, y - 0.026, z0],
        [mx, y - 0.004, z1],
        0.003,
    );
    p.block(
        Look::Mirror,
        [0.90; 3],
        [-mx + 0.012, y - 0.0275, z0 + 0.012],
        [mx - 0.012, y - 0.0255, z1 - 0.012],
        0.0,
    );
    p.block(
        Look::Chrome,
        [0.65; 3],
        [-0.20, y - 0.03, z1 + 0.10],
        [0.20, y - 0.004, z1 + 0.15],
        0.004,
    );
    for s in [-0.13f32, 0.13] {
        p.lathe(
            Look::Glow,
            [1.0, 0.88, 0.70],
            [s, y - 0.075, z1 + 0.07],
            &[[0.030, 0.0], [0.042, 0.03], [0.036, 0.11], [0.02, 0.12]],
            20,
        );
    }
    // soap and a folded towel
    p.lathe(
        Look::Plastic,
        [0.20, 0.30, 0.26],
        [x - 0.09, y - 0.09, h],
        &[
            [0.028, 0.0],
            [0.030, 0.01],
            [0.030, 0.10],
            [0.012, 0.12],
            [0.008, 0.15],
            [0.0, 0.152],
        ],
        18,
    );
    p.cushion(
        Look::Fabric,
        [0.62, 0.60, 0.54],
        [-x + 0.02, -0.08, h],
        [-x + 0.15, 0.12, h + 0.06],
        0.25,
    );
}

fn tub(p: &mut Pen, x: f32, y: f32, h: f32) {
    // apron tub with a sloped, rounded inside made of nested rings
    let c = CHINA;
    let piece = p.begin(Look::Porcelain, c);
    let ring = |rx: f32, ry: f32, r: f32, z: f32| -> Vec<Vec3> {
        let mut v = Vec::new();
        for (sx, sy, a0) in [
            (1.0f32, 1.0f32, 0.0f32),
            (-1.0, 1.0, 1.0),
            (-1.0, -1.0, 2.0),
            (1.0, -1.0, 3.0),
        ] {
            for k in 0..=6 {
                let a = (a0 + k as f32 / 6.0) * FRAC_PI_2;
                v.push(Vec3::new(
                    sx * (rx - r) + r * a.cos(),
                    sy * (ry - r) + r * a.sin(),
                    z,
                ));
            }
        }
        v
    };
    let rings = [
        ring(x, y, 0.004, 0.0),
        ring(x, y, 0.004, h - 0.012),
        ring(x - 0.004, y - 0.004, 0.006, h - 0.003),
        ring(x - 0.012, y - 0.012, 0.012, h),
        ring(x - 0.075, y - 0.075, 0.10, h),
        ring(x - 0.088, y - 0.088, 0.10, h - 0.010),
        ring(x - 0.12, y - 0.11, 0.12, h - 0.20),
        ring(x - 0.17, y - 0.15, 0.13, 0.17),
        ring(x - 0.24, y - 0.21, 0.10, 0.135),
    ];
    let n = rings[0].len() as u32;
    let first = p.mesh.positions.len() as u32;
    for (k, r) in rings.iter().enumerate() {
        for i in 0..n as usize {
            let (a, b) = (
                rings[k.saturating_sub(1)][i],
                rings[(k + 1).min(rings.len() - 1)][i],
            );
            let along = r[(i + 1) % n as usize] - r[(i + n as usize - 1) % n as usize];
            let m = along.cross(b - a).normalize_or(Vec3::Z);
            p.vertex(
                r[i],
                if k == 0 || k == 1 {
                    along.cross(Vec3::Z).normalize_or(Vec3::Y)
                } else {
                    m
                },
                r[i],
            );
        }
    }
    for k in 0..rings.len() as u32 - 1 {
        for i in 0..n {
            let j = (i + 1) % n;
            p.quad(
                piece,
                [
                    first + k * n + i,
                    first + k * n + j,
                    first + (k + 1) * n + j,
                    first + (k + 1) * n + i,
                ],
            );
        }
    }
    for (k, up) in [(rings.len() - 1, 1.0f32), (0, -1.0)] {
        let z = rings[k][0].z;
        let m = p.vertex(Vec3::Z * z, Vec3::Z * up, Vec3::ZERO);
        let ids: Vec<u32> = rings[k]
            .iter()
            .map(|q| p.vertex(*q, Vec3::Z * up, *q))
            .collect();
        for i in 0..n as usize {
            let j = (i + 1) % n as usize;
            p.tri(
                piece,
                if up > 0.0 {
                    [m, ids[i], ids[j]]
                } else {
                    [m, ids[j], ids[i]]
                },
            );
        }
    }
    p.lathe(
        Look::Chrome,
        [0.65; 3],
        [x - 0.34, 0.0, 0.1355],
        &[[0.03, 0.0], [0.03, 0.003], [0.0, 0.002]],
        18,
    );
    // spout and handle out of the wall behind
    p.bar(
        Look::Chrome,
        [0.65; 3],
        [x - 0.25, y + 0.0, h + 0.14],
        [x - 0.25, y - 0.15, h + 0.13],
        0.020,
        16,
    );
    p.within(
        Vec3::new(x - 0.25, y, h + 0.36),
        Quat::from_rotation_x(FRAC_PI_2),
    )
    .lathe(
        Look::Chrome,
        [0.65; 3],
        [0.0; 3],
        &[
            [0.075, 0.0],
            [0.072, 0.008],
            [0.026, 0.014],
            [0.024, 0.05],
            [0.0, 0.052],
        ],
        28,
    );
    wall_tiles(p, [-x, x], [h + 0.004, h + 1.55], y);
}

/// Running-bond tiles against the wall plane at `y`, facing -Y.
fn wall_tiles(p: &mut Pen, x: [f32; 2], z: [f32; 2], y: f32) {
    p.block(
        Look::Concrete,
        [0.62, 0.61, 0.58],
        [x[0], y - 0.0040, z[0]],
        [x[1], y + 0.004, z[1]],
        0.0,
    );
    let (tw, th, g) = (0.152, 0.076, 0.002);
    let rows = ((z[1] - z[0]) / th).ceil() as usize;
    for r in 0..rows {
        let (a, b) = (
            z[0] + th * r as f32,
            (z[0] + th * (r + 1) as f32 - g).min(z[1]),
        );
        let mut u = x[0] - if r % 2 == 1 { tw / 2.0 } else { 0.0 };
        while u < x[1] {
            let (p0, p1) = (u.max(x[0]), (u + tw - g).min(x[1]));
            if p1 - p0 > 0.008 && b - a > 0.006 {
                p.block(
                    Look::Porcelain,
                    [0.76, 0.76, 0.73],
                    [p0, y - 0.0068, a],
                    [p1, y - 0.002, b],
                    0.0014,
                );
            }
            u += tw;
        }
    }
}

fn shower(p: &mut Pen, x: f32, y: f32, h: f32) {
    p.block(Look::Porcelain, CHINA, [-x, -y, 0.0], [x, y, 0.09], 0.010);
    wall_tiles(p, [-x, x], [0.092, h], y);
    let g = [0.93, 0.96, 0.95];
    for s in [-1.0f32, 1.0] {
        p.block(
            Look::Glass,
            g,
            [s * x - s * 0.008, -y + 0.01, 0.092],
            [s * x, y - 0.01, h - 0.05],
            0.0,
        );
        p.block(
            Look::Chrome,
            [0.65; 3],
            [s * x - s * 0.014, -y + 0.004, 0.09],
            [s * x + s * 0.004, -y + 0.022, h - 0.04],
            0.002,
        );
    }
    p.block(
        Look::Glass,
        g,
        [-x + 0.02, -y + 0.008, 0.10],
        [x - 0.02, -y + 0.016, h - 0.06],
        0.0,
    );
    p.block(
        Look::Chrome,
        [0.65; 3],
        [-x, -y + 0.004, h - 0.05],
        [x, -y + 0.022, h - 0.03],
        0.002,
    );
    p.bar(
        Look::Chrome,
        [0.65; 3],
        [x - 0.10, -y - 0.03, 0.95],
        [x - 0.10, -y - 0.03, 1.25],
        0.009,
        12,
    );
    p.bar(
        Look::Chrome,
        [0.65; 3],
        [0.0, y, h - 0.12],
        [0.0, y - 0.22, h - 0.06],
        0.010,
        12,
    );
    p.lathe(
        Look::Chrome,
        [0.65; 3],
        [0.0, y - 0.24, h - 0.09],
        &[[0.095, 0.0], [0.095, 0.010], [0.02, 0.022], [0.012, 0.04]],
        28,
    );
    p.within(
        Vec3::new(0.0, y - 0.006, 1.10),
        Quat::from_rotation_x(FRAC_PI_2),
    )
    .lathe(
        Look::Chrome,
        [0.65; 3],
        [0.0; 3],
        &[
            [0.075, 0.0],
            [0.072, 0.008],
            [0.026, 0.014],
            [0.024, 0.05],
            [0.0, 0.052],
        ],
        28,
    );
}

/// Family car as a lofted body: rings from bumper to bumper.
fn car(p: &mut Pen, w: f32, d: f32, h: f32) {
    const PAINT: [C; 4] = [
        [0.30, 0.03, 0.025],
        [0.05, 0.09, 0.16],
        [0.42, 0.43, 0.44],
        [0.035, 0.038, 0.042],
    ];
    let c = PAINT[(p.chance(3) * 3.99) as usize];
    let loft = |p: &mut Pen, look: Look, c: C, secs: &[(f32, f32, f32, f32, f32)]| {
        // y, half width at the bottom, half width at the top, z0, z1
        let piece = p.begin(look, c);
        const N: usize = 20;
        let ring = |s: &(f32, f32, f32, f32, f32)| -> Vec<Vec3> {
            (0..N)
                .map(|k| {
                    let a = k as f32 / N as f32 * TAU;
                    let (cx, cz) = (a.cos(), a.sin());
                    let e = |v: f32| v.signum() * v.abs().powf(0.38);
                    let t = (e(cz) + 1.0) / 2.0;
                    Vec3::new(e(cx) * (s.1 + (s.2 - s.1) * t), s.0, s.3 + (s.4 - s.3) * t)
                })
                .collect()
        };
        let rings: Vec<Vec<Vec3>> = secs.iter().map(ring).collect();
        let first = p.mesh.positions.len() as u32;
        for (k, r) in rings.iter().enumerate() {
            for i in 0..N {
                let along = rings[(k + 1).min(rings.len() - 1)][i] - rings[k.saturating_sub(1)][i];
                let m = (r[(i + 1) % N] - r[(i + N - 1) % N])
                    .cross(along)
                    .normalize_or(Vec3::Z);
                p.vertex(r[i], -m, r[i]);
            }
        }
        for k in 0..rings.len() as u32 - 1 {
            for i in 0..N as u32 {
                let j = (i + 1) % N as u32;
                let (a, b) = (first + k * N as u32, first + (k + 1) * N as u32);
                p.quad(piece, [a + i, b + i, b + j, a + j].map(|v| v));
            }
        }
        for (k, up) in [(0usize, -1.0f32), (rings.len() - 1, 1.0)] {
            let m0 = rings[k].iter().sum::<Vec3>() / N as f32;
            let m = p.vertex(m0, Vec3::Y * up, m0);
            let ids: Vec<u32> = rings[k]
                .iter()
                .map(|q| p.vertex(*q, Vec3::Y * up, *q))
                .collect();
            for i in 0..N {
                let j = (i + 1) % N;
                p.tri(
                    piece,
                    if up < 0.0 {
                        [m, ids[i], ids[j]]
                    } else {
                        [m, ids[j], ids[i]]
                    },
                );
            }
        }
    };
    let (x, y) = (w / 2.0, d / 2.0);
    loft(
        p,
        Look::Chrome,
        c,
        &[
            (-y, x * 0.72, x * 0.70, 0.32, 0.56),
            (-y + 0.08, x * 0.88, x * 0.84, 0.24, 0.68),
            (-y + 0.35, x * 0.97, x * 0.90, 0.20, 0.76),
            (-y * 0.45, x, x * 0.92, 0.20, 0.88),
            (0.0, x, x * 0.93, 0.20, 0.91),
            (y * 0.55, x, x * 0.92, 0.20, 0.92),
            (y - 0.22, x * 0.96, x * 0.88, 0.22, 0.92),
            (y - 0.04, x * 0.88, x * 0.82, 0.28, 0.84),
            (y, x * 0.76, x * 0.74, 0.34, 0.74),
        ],
    );
    loft(
        p,
        Look::Screen,
        [0.015; 3],
        &[
            (-y * 0.36, x * 0.78, x * 0.70, 0.82, 0.86),
            (-y * 0.05, x * 0.85, x * 0.68, 0.84, h - 0.03),
            (y * 0.40, x * 0.85, x * 0.68, 0.84, h - 0.03),
            (y * 0.76, x * 0.78, x * 0.68, 0.84, 0.90),
        ],
    );
    loft(
        p,
        Look::Chrome,
        c,
        &[
            (-y * 0.05, x * 0.66, x * 0.60, h - 0.05, h - 0.012),
            (y * 0.15, x * 0.69, x * 0.62, h - 0.05, h),
            (y * 0.42, x * 0.68, x * 0.60, h - 0.05, h - 0.012),
        ],
    );
    for (a, b) in [
        (-x, -y * 0.63),
        (x, -y * 0.63),
        (-x, y * 0.60),
        (x, y * 0.60),
    ] {
        let s = a.signum();
        let mut q = p.within(
            Vec3::new(a - s * 0.20, b, 0.325),
            Quat::from_rotation_y(s * FRAC_PI_2),
        );
        q.lathe(
            Look::Plastic,
            [0.018; 3],
            [0.0; 3],
            &[
                [0.30, 0.0],
                [0.325, 0.02],
                [0.325, 0.19],
                [0.30, 0.212],
                [0.225, 0.205],
                [0.215, 0.17],
            ],
            40,
        );
        q.lathe(
            Look::Steel,
            [0.55; 3],
            [0.0; 3],
            &[
                [0.215, 0.10],
                [0.215, 0.195],
                [0.19, 0.19],
                [0.06, 0.165],
                [0.04, 0.185],
                [0.0, 0.188],
            ],
            30,
        );
    }
    for s in [-1.0f32, 1.0] {
        p.cushion(
            Look::Glow,
            [0.9, 0.9, 0.88],
            [s * x * 0.80 - 0.15, -y + 0.045, 0.56],
            [s * x * 0.80 + 0.10, -y + 0.20, 0.68],
            0.4,
        );
        p.cushion(
            Look::Plastic,
            [0.30, 0.012, 0.010],
            [s * x * 0.80 - 0.12, y - 0.10, 0.62],
            [s * x * 0.80 + 0.10, y - 0.005, 0.76],
            0.3,
        );
    }
}

/// One stone top over each leg of cabinets, cut out for the sink, and tiles up to the wall
/// cabinets.
fn counters(b: &Building, s: usize, room: &Room, m: &mut HouseMesh) {
    let st = &b.storeys[s];
    let sch = scheme(b);
    let below = |k: ItemKind| matches!(k, ItemKind::BaseCabinet | ItemKind::Dishwasher);
    let own = Owner {
        storey: s as u16,
        room: room.id,
        ..Owner::default()
    };
    let mut yaws: Vec<f64> = Vec::new();
    for i in room.items.iter().filter(|i| below(i.kind)) {
        if !yaws.iter().any(|y| (y - i.yaw).abs() < 0.01) {
            yaws.push(i.yaw);
        }
    }
    for (leg, yaw) in yaws.iter().enumerate() {
        let (c, k) = (yaw.cos(), yaw.sin());
        // positions along and across the leg
        let along = |p: [f64; 3]| (p[0] * c + p[1] * k, p[1] * c - p[0] * k);
        let of = |f: &dyn Fn(ItemKind) -> bool| -> Vec<(f64, f64, f64, f64)> {
            room.items
                .iter()
                .filter(|i| f(i.kind) && (i.yaw - yaw).abs() < 0.01)
                .map(|i| {
                    let (u, v) = along(i.position);
                    (
                        u - i.size[0] / 2.0,
                        u + i.size[0] / 2.0,
                        v + i.size[1] / 2.0,
                        i.size[1],
                    )
                })
                .collect()
        };
        let mut tops = of(&below);
        tops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut joined: Vec<(f64, f64, f64, f64)> = Vec::new();
        for t in tops {
            match joined.last_mut() {
                Some(l) if t.0 - l.1 < 0.02 => l.1 = l.1.max(t.1),
                _ => joined.push(t),
            }
        }
        let sinks = of(&|k| k == ItemKind::Sink);
        let uppers = of(&|k| k == ItemKind::WallCabinet);
        let stoves = of(&|k| k == ItemKind::Stove);
        let mut pen = Pen::new(
            m,
            at([0.0; 2], st.elevation),
            *yaw as f32,
            own,
            room.id.0 as u32 ^ leg as u32,
        );
        // the other leg's corner cabinet carries the corner of the top
        let corner = |u: f64, v: f64| {
            room.items.iter().any(|i| {
                below(i.kind) && (i.yaw - yaw).abs() > 0.01 && {
                    let (a, b) = along(i.position);
                    (a - u).abs() < i.size[1] / 2.0 + 0.02 && (b - v).abs() < i.size[0] / 2.0 + 0.02
                }
            })
        };
        let (z0, z1) = (0.883f32, 0.915f32);
        for (a, z, back, deep) in &joined {
            let (y1, y0) = (*back as f32 + 0.004, (*back - *deep) as f32 - 0.026);
            let (a, z) = (*a as f32, *z as f32);
            let mut runs = vec![(a, z)];
            for q in &sinks {
                let (p, r) = (q.0 as f32 + 0.008, q.1 as f32 - 0.008);
                if p > a && r < z {
                    let (f, g) = ((q.2 - q.3) as f32 + 0.008, q.2 as f32 - 0.008);
                    pen.block(Look::Stone, sch.counter, [p, y0, z0], [r, f, z1], 0.0025);
                    pen.block(Look::Stone, sch.counter, [p, g, z0], [r, y1, z1], 0.0025);
                    runs = vec![(a, p), (r, z)];
                }
            }
            for (p, r) in runs {
                pen.block(Look::Stone, sch.counter, [p, y0, z0], [r, y1, z1], 0.0025);
            }
            let mut spans = vec![(a, z, 1.40f32)];
            // behind the stove the tiles go up to the hood
            for s in &stoves {
                if ((s.0 as f32) - z).abs() < 0.03 {
                    spans.push((s.0 as f32, s.1 as f32, 1.62));
                }
            }
            // up to the window stool where there is no cabinet
            for (p, r, top) in spans {
                let mut u = p;
                while u < r - 0.01 {
                    let next = (u + 0.152).min(r);
                    let mid = f64::from(u + next) / 2.0;
                    let covered = uppers.iter().any(|q| mid > q.0 && mid < q.1) || top > 1.5;
                    if !corner(mid, *back) || leg == 0 {
                        let head = if covered { top } else { 1.0 };
                        if covered {
                            wall_tiles(&mut pen, [u, next], [0.916, head], y1);
                        } else {
                            pen.block(
                                Look::Stone,
                                sch.counter,
                                [u, y1 - 0.02, 0.915],
                                [next, y1, 0.985],
                                0.0,
                            );
                        }
                    }
                    u = next;
                }
            }
        }
    }
}
