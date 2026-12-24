// SPDX-License-Identifier: MPL-2.0
//! Static, two-sided coastal vegetation. All dimensions are metres, +Y up.
//! Design references in xtricky are mtsummer/src/world/vegetation.js
//! (clear corridors, detail by distance) and src/forest-geometry.js (needle
//! sprays). Foreplay's hydration/ravine.rs informs the layered understory.
//! Geometry is generated here from the showcase's course and tree anchors.
use bevy_math::{Vec3, vec3};
use foreplay_player::showcase::{
    Game,
    api::{LabView, Shape},
};
use std::f32::consts::TAU;

#[path = "showcase_grove_copse.rs"]
mod copse;
#[path = "showcase_grove_stock.rs"]
pub(crate) mod stock;
pub(crate) use copse::margins;

const LEAF: u32 = 1 << 24;
const WOOD: u32 = 2 << 24;
const ROCK: u32 = 3 << 24;
const FLOWER: u32 = 4 << 24;
const UP: Vec3 = Vec3::Y;
const GOLDEN: f32 = 2.3999631;
type Faces<'a> = dyn FnMut([Vec3; 3], u32) + 'a;

struct Seed(u32);
impl Seed {
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        lo + (hi - lo) * ((x >> 8) as f32 / 16777216.)
    }
    fn angle(&mut self) -> f32 {
        self.range(0., TAU)
    }
    fn offset(&mut self, r: f32) -> Vec3 {
        radial(self.angle()) * r * self.range(0., 1.).sqrt()
    }
}

fn radial(angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    vec3(c, 0., -s)
}
fn tint(c: u32, g: f32) -> u32 {
    let ch = |i: u32| (((((c >> i) & 255) as f32 * g).round().min(255.)) as u32) << i;
    (c & 0xff00_0000) | ch(16) | ch(8) | ch(0)
}

fn join<const N: usize>(face: &mut Faces, a: [Vec3; N], b: [Vec3; N], color: u32) {
    for i in 0..N {
        let j = (i + 1) % N;
        let c = tint(color, 1. - 0.06 * (i % 3) as f32);
        face([a[i], a[j], b[j]], c);
        face([a[i], b[j], b[i]], c);
    }
}

// Branch ends are buried in the next joint or tuft.
fn stem<const N: usize>(face: &mut Faces, a: Vec3, b: Vec3, ra: f32, rb: f32, color: u32) {
    let dir = (b - a).normalize();
    let x = dir.any_orthonormal_vector();
    let z = dir.cross(x);
    let ring: [Vec3; N] = std::array::from_fn(|i| {
        let (s, c) = (i as f32 * TAU / N as f32).sin_cos();
        c * x + s * z
    });
    join(
        face,
        ring.map(|v| a + v * ra),
        ring.map(|v| b + v * rb),
        color,
    );
}

// Creased leaf with a raised central vein and separate shaded underside
// supplied by the two-sided foliage material. The tip may droop below the base.
fn leaf(face: &mut Faces, base: Vec3, tip: Vec3, half: Vec3, color: u32) {
    let mid = base.lerp(tip, 0.48);
    let ridge = mid + UP * (0.38 * half.length());
    for (side, c) in [(half, color), (-half, tint(color, 0.87))] {
        face([base, mid + side, ridge], c);
        face([ridge, mid + side, tip], c);
    }
}

// Branch-aligned sprays. Tags encode the species and the two triangles
// sharing a UV diagonal. These never face the camera. Both the sun and
// the colour pass use the same alpha silhouette from showcase_botany.
fn spray(f: &mut Faces, root: Vec3, axis: Vec3, side: Vec3, color: u32, needle: bool) {
    let tag = if needle { 18 } else { 16 };
    let c = (color & 0x00ffffff) | (tag << 24);
    let a = root - side;
    let b = root + side;
    let end = root + axis;
    f([a, b, end + side], c);
    f([a, end + side, end - side], c + (1 << 24));
}

fn crown(f: &mut Faces, r: &mut Seed, p: Vec3, size: Vec3, angle: f32, color: u32, n: usize) {
    for i in 0..n {
        let v = radial(angle + GOLDEN * i as f32 + r.range(-0.27, 0.27));
        let t = i as f32 / n as f32;
        let rise = 1.58 * t - 0.42;
        let axis = (v * (1. - 0.57 * t * t) + UP * rise) * size * r.range(1.02, 1.28);
        let w = UP.cross(v);
        let u = w.cross(axis).normalize();
        let tilt = r.range(-1.22, 1.22);
        let side = (w * tilt.cos() + u * tilt.sin()) * size * 0.55;
        let hue = tint(color, r.range(0.73, 1.24) * (0.82 + 0.36 * t));
        spray(f, p - axis * 0.12, axis, side, hue, false);
    }
}

// Seamed bark ridges follow the trunk bend. Exposed roots taper into the soil.
fn trunk<const N: usize>(
    f: &mut Faces,
    r: &mut Seed,
    p: Vec3,
    h: f32,
    bend: Vec3,
    detail: bool,
) -> impl Fn(f32) -> Vec3 + use<N> {
    let center =
        move |t: f32| p + UP * (h * t) + bend * (t * t) + Vec3::Z * (h * 0.022 * (t * TAU).sin());
    let bark = WOOD | if detail { 0x815643 } else { 0x675042 };
    let radius = h * r.range(0.028, 0.043);
    let ribs: [Vec3; N] =
        std::array::from_fn(|i| radial(i as f32 * TAU / N as f32) * radius * r.range(0.85, 1.12));
    let mut last = ribs.map(|v| center(-0.015) + v * 1.63);
    for (t, w) in [
        (0.09, 1.08),
        (0.29, 0.89),
        (0.52, 0.62),
        (0.71, 0.39),
        (0.92, 0.10),
    ] {
        let ring = ribs.map(|v| center(t) + v * w);
        join(f, last, ring, tint(bark, 0.78 + t * 0.38));
        if detail && t < 0.52 {
            for i in (0..N).step_by(2) {
                let j = (i + 1) % N;
                let edge = last[i].lerp(last[j], 0.34);
                f([last[i], edge, ring[i] + ribs[i] * 0.035], tint(bark, 0.64));
            }
        }
        last = ring;
    }
    if detail {
        for v in ribs.iter().step_by(2) {
            let joint = p + *v * 1.85 + UP * radius * 0.42;
            stem::<5>(f, center(0.085), joint, radius * 0.64, radius * 0.42, bark);
            stem::<4>(
                f,
                joint,
                p + *v * r.range(2.9, 4.6) - UP * radius * 0.10,
                radius * 0.46,
                radius * 0.13,
                bark,
            );
        }
    }
    center
}

fn orchard(f: &mut Faces, r: &mut Seed, p: Vec3, h: f32, color: u32, sprays: usize) {
    let axis = trunk::<10>(f, r, p, h, vec3(h * 0.034, 0., 0.19), true);
    let angle = r.angle();
    // Fan the longest limbs along the garden boundary, away from the walk.
    for i in 0..11 {
        let t = i as f32 / 11.;
        let a = angle + GOLDEN * i as f32;
        let v = radial(a) * vec3(0.55, 1., 1.);
        let root = axis(0.28 + 0.46 * t);
        let elbow = root + v * h * 0.12 + UP * h * r.range(0.07, 0.15);
        let end = elbow + v * h * (0.14 - 0.10 * t) + UP * h * 0.11;
        stem::<6>(f, root, elbow, h * 0.026, h * 0.016, WOOD | 0x85523b);
        stem::<5>(f, elbow, end, h * 0.017, h * 0.008, WOOD | 0x975b3f);
        let base = tint(color, r.range(0.84, 1.07) * (0.85 + 0.26 * t));
        for j in -1..=1 {
            let branch = radial(a + j as f32 * 1.4);
            let bud = end + branch * vec3(0.14, 0., 0.37) + UP * r.range(-0.22, 0.18);
            stem::<4>(
                f,
                elbow.lerp(end, 0.7),
                bud,
                h * 0.009,
                h * 0.003,
                WOOD | 0x9a6948,
            );
            let size = vec3(0.42, 0.44, 0.51) * r.range(0.78, 1.22);
            let tone = if j == 0 && i % 3 == 0 {
                LEAF | 0xffb33b
            } else {
                base
            };
            crown(f, r, bud, size, a, tone, sprays);
        }
    }
}

// Two forms share an exposed stem. Maritime pines spread in flat windward
// tiers, while firs carry deeper green, ascending leaders and drooping tips.
fn evergreen(f: &mut Faces, r: &mut Seed, p: Vec3, h: f32, pine: bool, detail: bool) {
    let wind = vec3(0.78, 0., -0.63);
    let bend = wind
        * h
        * if pine {
            r.range(0.12, 0.21)
        } else {
            r.range(0.025, 0.08)
        };
    let axis = trunk::<7>(f, r, p, h, bend, detail);
    let phase = r.angle();
    let green = tint(
        LEAF | if pine { 0x617549 } else { 0x3f644d },
        r.range(0.82, 1.17),
    );
    let count = if detail { 21 } else { 13 };
    for i in 0..count {
        let t = i as f32 / count as f32;
        let a = phase + GOLDEN * i as f32 + r.range(-0.22, 0.22);
        let dir = radial(a);
        let len = if pine {
            0.24 - 0.12 * t
        } else {
            0.185 - 0.139 * t
        };
        let span = h * len * r.range(0.79, 1.15);
        let start = axis(if pine {
            0.36 + 0.51 * t
        } else {
            0.19 + 0.72 * t
        });
        let travel = (dir + wind * if pine { 0.31 } else { 0.11 }) * span;
        let rise = h * if pine {
            0.095 + t * 0.022
        } else {
            -0.042 + 0.083 * t
        };
        let tip = start + travel + UP * rise;
        let width = span * if pine { 0.46 } else { 0.43 };
        let thick = h * if pine { 0.087 } else { 0.052 };
        let tone = tint(green, 0.76 + 0.36 * t);
        if detail {
            let joint = start + travel * 0.45 + UP * (0.42 * rise - 0.024 * h);
            stem::<4>(f, start, joint, h * 0.013, h * 0.009, WOOD | 0x825437);
            stem::<4>(f, joint, tip, h * 0.010, h * 0.003, WOOD | 0x98694c);
            let side = UP.cross(dir);
            for j in 0..5 {
                let u = j as f32 / 5.;
                let pivot = if j < 2 {
                    start.lerp(joint, 0.87 * u * 2.)
                } else {
                    joint.lerp(tip, (u - 0.35) * 1.53)
                };
                for s in [-1., 1.] {
                    let bend = r.range(0.43, 0.96);
                    let span = dir * span * (0.35 - 0.06 * u)
                        + side * s * (width * (1.04 - u * 0.33))
                        + UP * thick * r.range(-0.79, 0.92);
                    let cross = (UP * (s * bend) - side * 0.63 + dir * s * 0.27)
                        * (width * 0.60 + thick * 0.34);
                    spray(
                        f,
                        pivot - span * 0.09,
                        span,
                        cross,
                        tint(tone, r.range(0.79, 1.38)),
                        true,
                    );
                }
            }
            let leader = tip - joint;
            for cross in [UP, side] {
                spray(
                    f,
                    joint - leader * 0.15,
                    leader * 1.69,
                    cross * width * 0.79,
                    tint(tone, 1.16),
                    true,
                );
            }
        } else {
            stem::<3>(f, start, tip, h * 0.014, h * 0.004, WOOD | 0x734c37);
            for cross in [UP, UP.cross(dir)] {
                spray(
                    f,
                    start,
                    (tip - start) * 1.29,
                    cross * (width * 1.29 + thick * 0.21),
                    tone,
                    true,
                );
            }
        }
    }
    for k in 0..5 {
        let v = radial(phase + k as f32 * GOLDEN);
        spray(
            f,
            axis(0.82),
            h * (0.075 * v + UP * 0.22),
            UP.cross(v) * h * 0.10,
            tint(green, 1.14),
            true,
        );
    }
}

// Fans of recurved pinnate fronds. The midrib is a continuous ribbon with
// pairs of tapered leaflets growing from successive stations on its arch.
fn fern(f: &mut Faces, r: &mut Seed, p: Vec3, size: f32) {
    let phase = r.angle();
    for i in 0..6 {
        let dir = radial(phase + GOLDEN * i as f32);
        let side = UP.cross(dir);
        let length = size * r.range(0.62, 1.12);
        let arch = |t: f32| p + length * (dir * t + UP * t * (1.56 - 1.18 * t));
        let color = tint(LEAF | 0x639a45, r.range(0.78, 1.21));
        for j in 0..5 {
            let t = j as f32 * 0.2;
            let a = arch(t);
            let b = arch(t + 0.2);
            let w = side * length * 0.014;
            f([a - w, a + w, b - w], color);
            f([a + w, b + w, b - w], color);
            for s in [-1., 1.] {
                let v = length * (side * s * (0.22 - 0.15 * t) + dir * 0.16);
                f(
                    [
                        a.lerp(b, 0.17),
                        a.lerp(b, 0.76),
                        a.lerp(b, 0.56) + v + UP * length * 0.056,
                    ],
                    tint(color, 0.91 + 0.27 * t),
                );
            }
        }
    }
}

fn bloom(f: &mut Faces, r: &mut Seed, p: Vec3, h: f32, color: u32) {
    let angle = r.angle();
    let tilt = radial(angle);
    let center = p + (UP + tilt * 0.24) * h;
    stem::<3>(f, p, center, h * 0.022, h * 0.011, LEAF | 0x548c45);
    for i in 0..5 {
        let dir = radial(angle + i as f32 * TAU / 5.);
        let rim = center + (dir + UP * (0.33 - 0.29 * tilt.dot(dir))) * h * 0.21;
        leaf(f, center, rim, UP.cross(dir) * h * 0.072, color);
        f(
            [
                center + UP * h * 0.056,
                center + dir * h * 0.065,
                center + radial(angle + (i + 1) as f32 * TAU / 5.) * h * 0.065,
            ],
            FLOWER | 0xffac31,
        );
    }
}

fn thicket(f: &mut Faces, r: &mut Seed, p: Vec3, size: f32, autumn: bool) {
    let phase = r.angle();
    let tone = if autumn {
        LEAF | 0x92a745
    } else {
        LEAF | 0x427e52
    };
    crown(
        f,
        r,
        p + UP * size * 0.18,
        vec3(0.55, 0.43, 0.49) * size,
        phase,
        tone,
        12,
    );
    let color = if autumn {
        0xffb72d
    } else if phase < 3. {
        0xfff3cf
    } else {
        0xba9ef0
    };
    for i in 0..4 {
        let base = p + r.offset(size * 0.64);
        let height = size * r.range(0.49, 0.84);
        bloom(f, r, base, height, FLOWER | color);
        for j in 0..4 {
            let dir = radial(phase + (i * 4 + j) as f32 * GOLDEN);
            let tip = base + height * (dir * 0.44 + UP * r.range(0.29, 0.79));
            leaf(
                f,
                base,
                tip,
                UP.cross(dir) * size * 0.047,
                tint(tone, r.range(0.98, 1.42)),
            );
        }
    }
}

// Tilted strata with a fractured moss shelf. Preserve the actual tree
// anchor but vary the rim, bedding and contour of each exposed outcrop.
fn crag(f: &mut Faces, r: &mut Seed, p: Vec3, radius: f32, height: f32) -> Vec3 {
    let phase = r.angle();
    let edge: [Vec3; 8] = std::array::from_fn(|i| {
        radial(phase + TAU * i as f32 / 8. + r.range(-0.19, 0.19)) * radius * r.range(0.67, 1.19)
    });
    let foot = edge.map(|v| p + v - UP * height * 0.18);
    let lean = radial(r.angle()) * radius * 0.11;
    let belt = edge.map(|v| {
        p + v * r.range(0.83, 1.06)
            + lean
            + UP * (height * (r.range(0.29, 0.49) + 0.13 * v.x / radius))
    });
    let cap = p + UP * height;
    let lip = edge
        .map(|v| cap + v * r.range(0.48, 0.89) + lean * 0.7 - UP * height * r.range(0.095, 0.33));
    let top = edge.map(|v| {
        cap + v * r.range(0.26, 0.45)
            + UP * height * (0.055 * v.x / radius + r.range(-0.083, 0.041))
    });
    let stone = tint(ROCK | 0x738084, r.range(0.74, 1.12));
    join(f, foot, belt, tint(stone, 0.76));
    join(f, belt, lip, stone);
    join(f, lip, top, ROCK | 0x6c835c);
    for i in 0..8 {
        f([cap, top[i], top[(i + 1) % 8]], ROCK | 0x63784d);
    }
    cap
}

fn garden(out: &mut Faces, r: &mut Seed, base: Vec3, h: f32, color: u32) {
    // Train the orchard against the narrow strip outside the playable 12 m
    // garden. Leave space for the lamps between crowns.
    let f = &mut |points: [Vec3; 3], c| {
        out(points.map(|p| base + (p - base) * vec3(0.72, 1., 0.94)), c);
    };
    orchard(f, r, base, h, LEAF | color, 12);
    for i in 0..9 {
        let mut p = base + r.offset(0.51);
        p.z = base.z + (i as f32 - 4.) * 0.35;
        let size = r.range(0.36, 0.68);
        thicket(f, r, p, size, true);
        fern(f, r, p + Vec3::X * base.x.signum() * 0.15, size * 0.96);
        if i % 4 == 1 {
            crag(f, r, p, 0.32, 0.29);
        }
        // Loose leaves along the foot of the orchard wall.
        for _ in 0..9 {
            let leaf_base = p + r.offset(0.51) + UP * 0.008;
            let v = radial(r.angle());
            leaf(
                f,
                leaf_base,
                leaf_base + v * 0.13,
                UP.cross(v) * 0.05,
                tint(LEAF | color, r.range(0.81, 1.13)),
            );
        }
    }
}

fn verge(f: &mut Faces, r: &mut Seed, base: Vec3, side: f32, air: bool, slot: usize) {
    let across = Vec3::X * side;
    let h = if air {
        r.range(7.2, 13.2)
    } else {
        r.range(4.8, 8.6)
    };
    copse::maritime(f, r, base, h, slot % 7 < 3, true);
    // Secondary clumps fill negative space without repeating a roadside row.
    for j in 0..if air && slot % 2 == 0 { 2 } else { 1 } {
        let p = base
            + across * r.range(4., 8.)
            + Vec3::Z * (if air { 6. + j as f32 * 7. } else { 3.7 });
        let height = h * r.range(0.62, 1.35);
        copse::maritime(f, r, p, height, slot % 5 == 2, false);
    }
    for k in 0..3 {
        let p = base + r.offset(1.75) - across * 1.48;
        let size = r.range(0.65, 1.23);
        thicket(f, r, p, size, false);
        fern(f, r, p + Vec3::Z * size * 0.5, size * 0.79);
        if k == 0 {
            let height = r.range(0.57, 1.36);
            crag(f, r, p + across * size * 1.24, size, height);
        }
    }
}

fn islet(f: &mut Faces, r: &mut Seed, foot: Vec3, radius: f32, height: f32, near: bool) {
    // The natural crown is not level. Root the plants against the exact
    // triangles of this skerry instead of a plane through its high point.
    let mut rock = Vec::with_capacity(392);
    let mut deposit = |tri, c| {
        rock.push(tri);
        f(tri, c);
    };
    let cap = crag(&mut deposit, r, foot, radius, height);
    let phase = r.angle();
    for i in 0..6 {
        let v = radial(phase + i as f32 * GOLDEN);
        let out = foot + radius * v * r.range(0.72, 1.14);
        let h = height * r.range(0.20, 0.77);
        crag(&mut deposit, r, out, radius * 0.41, h);
    }
    let h = r.range(4.9, 8.5);
    copse::maritime(f, r, copse::shelf(&rock, cap).unwrap_or(cap), h, true, near);
    if !near {
        let foot = copse::shelf(&rock, cap - Vec3::Z * radius * 0.24).unwrap_or(cap);
        copse::maritime(f, r, foot, h * 0.66, false, false);
    }
    for i in 0..4 {
        let p = cap + radial(phase + i as f32 * GOLDEN) * radius * 0.25;
        let p = copse::shelf(&rock, p).unwrap_or(cap);
        thicket(f, r, p, 0.82, false);
        fern(f, r, p, 0.66);
    }
    copse::rock_roses(f, &rock, cap, phase, radius, near);
}

/// Stream the static geometry directly to the host's vertex builder.
/// The high byte is the material, with display-space RGB in the low bytes.
pub(crate) fn emit(game: Game, view: &LabView, mut face: impl FnMut([Vec3; 3], u32)) {
    let Some(ground) = view.items.iter().find(|item| item.shape == Shape::Box) else {
        return;
    };
    let center = ground.position;
    let half = ground.size * 0.5;
    let top = center.y + half.y;
    let mut r = Seed(0x3d71_5cb9);
    let f = &mut face;
    if game == Game::Skating {
        let sea = view
            .items
            .iter()
            .find(|item| item.shape == Shape::Box && item.size.x > ground.size.x * 3.)
            .map_or(-1.70, |item| item.position.y + item.size.y * 0.5);
        // Distant breakwaters and a closer chain of new basalt islets.
        for item in view
            .items
            .iter()
            .filter(|item| item.shape == Shape::Box && item.color == 0x496b80)
        {
            let h = item.position.y + item.size.y * 0.5 - sea + 0.97;
            islet(f, &mut r, item.position.with_y(sea), 5.3, h, false);
        }
        for side in [-1., 1.] {
            for i in 0..6 {
                let p = vec3(
                    center.x + side * (half.x + r.range(9., 15.)),
                    sea,
                    center.z + half.z - 4. - i as f32 * 10.5 + r.range(-1.5, 1.5),
                );
                let h = r.range(2.6, 5.2);
                islet(f, &mut r, p, 3.7, h, true);
            }
        }
        return;
    }
    let mut meadow = Seed(0x50bb_1ef3);
    let verge_y = view
        .items
        .iter()
        .find(|item| item.shape == Shape::Box && item.size.x > ground.size.x)
        .map_or(top, |item| item.position.y + item.size.y * 0.5);
    for (slot, tree) in view
        .items
        .iter()
        .filter(|p| p.shape == Shape::Tree)
        .enumerate()
    {
        let side = (tree.position.x - center.x).signum();
        let mut base = tree.position.with_y(top);
        match game {
            Game::Hyper => {
                let height = tree.size.y * r.range(0.88, 1.14);
                // A village has over a hundred trees and its own continuous
                // understory. Retain the branching silhouette without repeating
                // a nine-plant garden bed underneath every individual tree.
                let p = base.with_y(0.);
                let mut local = |points: [Vec3; 3], color| {
                    f(points.map(|q| p + (q - p) * vec3(0.72, 1., 0.82)), color)
                };
                orchard(&mut local, &mut r, p, height, LEAF | tree.color, 7);
                let foot = p + r.offset(0.72);
                crag(&mut local, &mut r, foot, 0.38, 0.25);
                bloom(
                    &mut local,
                    &mut r,
                    foot + Vec3::X * 0.42,
                    0.36,
                    FLOWER | 0xffba46,
                );
            }
            Game::Adventure => {
                base.z = base.z.max(center.z - half.z + 1.95);
                let height = tree.size.y * r.range(0.86, 1.23);
                garden(f, &mut r, base, height, tree.color);
            }
            Game::Driving => {
                base.x += side * r.range(1.9, 4.7);
                base.y = verge_y;
                base.z += r.range(-1.5, 1.5);
                verge(f, &mut r, base, side, false, slot);
                // Close, low ribbons of sea grass mark the asphalt edge.
                for j in 0..16 {
                    let p = vec3(
                        center.x + side * (half.x + meadow.range(0.59, 1.94)),
                        verge_y,
                        tree.position.z + j as f32 * 0.48 + meadow.range(-0.18, 0.18),
                    );
                    let height = meadow.range(0.21, 0.56);
                    let hue = tint(LEAF | 0x91ac56, meadow.range(0.80, 1.18));
                    for k in 0..5 {
                        let d = radial(GOLDEN * k as f32 + meadow.angle() * 0.35);
                        let tip =
                            p + height * (d * 0.43 + UP * meadow.range(0.45, 1.) + Vec3::X * 0.20);
                        leaf(f, p, tip, UP.cross(d) * 0.034, hue);
                    }
                }
            }
            Game::Flying => {
                base.x = center.x + side * (half.x - r.range(14., 18.));
                base.z = (base.z + r.range(-3., 3.)).min(center.z + half.z - 21.);
                verge(f, &mut r, base, side, true, slot);
            }
            Game::Skating => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::showcase::{Session, terrain};

    fn audit(game: Game, view: &LabView) -> (usize, u64) {
        let (mid, clear, envelope, z_min, z_max) = match game {
            Game::Hyper => (0., 0., 35., -55., 27.),
            Game::Adventure => (0., 6.1, 8.5, -19., 13.),
            Game::Driving => (0., 12.1, 37., -158., 26.),
            Game::Flying => (5., 22., 50., -520., 20.),
            Game::Skating => (0., 7., 85., -117.5, 67.5),
        };
        let mut hash = 0xcbf29ce484222325u64;
        let mut counts = [0usize; 4];
        let mut add = |v: u32| hash = (hash ^ u64::from(v)).wrapping_mul(0x100000001b3);
        emit(game, view, |points, color| {
            let class = match color >> 24 {
                16..=19 => 1,
                c => c,
            };
            counts[(class - 1) as usize] += 1;
            add(color);
            let [a, b, c] = points;
            assert!((b - a).cross(c - a).length_squared() > 1e-14);
            // Entire triangles stay on one side of the route. This catches
            // crossing edges even if every vertex lies outside the lane.
            // The Hyper trail ends before the lighthouse. Its grove can
            // cross the centerline there, so measure against the route SDF.
            let side = (a.x - mid).signum();
            for p in points {
                assert!(p.is_finite());
                if game == Game::Hyper {
                    // Curved, branching trails must leave a walkable central strip.
                    assert!(
                        p.y > 2.2 || terrain::village_clearance(p.x, p.z) > 0.1,
                        "{p:?}"
                    );
                }
                let lateral = if game == Game::Hyper {
                    (p.x - mid).abs()
                } else {
                    side * (p.x - mid)
                };
                assert!((clear..=envelope).contains(&lateral), "{game:?} {p:?}");
                assert!((z_min..=z_max).contains(&p.z), "{game:?} {p:?}");
                if game == Game::Skating && color >> 24 != 3 {
                    assert!(p.y > -1.70, "submerged plant {p:?}");
                }
                for v in p.to_array() {
                    add(v.to_bits());
                }
            }
        });
        let total = counts.iter().sum::<usize>();
        assert!(counts.iter().all(|&n| n > 0));
        assert!((1..=150_000).contains(&total), "{game:?}: {total}");
        (total, hash)
    }

    #[test]
    fn grove_fits_each_course_and_stays_static_during_replay() {
        for game in Game::ALL {
            let mut session = Session::new(game, true).unwrap();
            let first = audit(game, &session.view());
            for _ in 0..game.replay_ticks() / 2 {
                session.step(Default::default());
            }
            assert_eq!(first, audit(game, &session.view()));
            eprintln!("{game:?} {} triangles at {:016x}", first.0, first.1);
        }
    }

    #[test]
    fn distant_trees_retain_volume_at_reduced_cost() {
        let count = |detail| {
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = -min;
            let mut n = 0;
            copse::maritime(
                &mut |points, _| {
                    n += 1;
                    for p in points {
                        min = min.min(p);
                        max = max.max(p);
                    }
                },
                &mut Seed(81),
                Vec3::ZERO,
                8.,
                false,
                detail,
            );
            let extent = max - min;
            assert!(extent.x > 1.5 && extent.y > 7. && extent.z > 1.5);
            n
        };
        assert!(count(false) * 3 < count(true));
    }
}

/// Per-course near field. The source field determines both species and
/// spacing, so a dense, damp hollow opens into shorter grass on a crest.
/// Each paired spray is oriented across the slope and rooted in the
/// collision mesh. Material 22/23 selects the arched meadow blades.
pub(crate) fn understory(game: Game, mut face: impl FnMut([Vec3; 3], u32)) {
    use foreplay_player::showcase::terrain;
    let mut seed = Seed(0xe591_f337);
    let (tries, xmin, xmax, zmin, zmax) = match game {
        Game::Hyper => (14800, 3., 32., -51., 23.),
        Game::Adventure => (6300, 2.68, 8.58, -17.4, 12.3),
        Game::Driving => (6700, 12.48, 23., -151., 18.),
        Game::Skating => (1200, 6.08, 7.44, -54., 4.),
        Game::Flying => (6800, 0., 46., -515., 16.),
    };
    let mut groves = 0;
    for i in 0..tries {
        let side = if i % 2 == 0 { -1. } else { 1. };
        let x = side * seed.range(xmin, xmax) + if game == Game::Flying { 5. } else { 0. };
        let z = seed.range(zmin, zmax);
        if game == Game::Hyper
            && (terrain::village_clearance(x, z) < 0.45
                || foreplay_player::showcase::village::blocked(Vec3::new(x, 0., z), 0.5))
        {
            continue;
        }
        if game == Game::Flying
            && ((x.abs() < 10.7 && z > -76.) || ((x - 12.).abs() < 14.6 && z < -376.))
        {
            continue;
        }
        let y = terrain::offset(game, x, z);
        if y < -1.11 {
            continue;
        }
        let pos = vec3(x, y, z);
        let normal = terrain::normal(game, x, z);
        let openness = (0.49 * x + z * 0.32).sin() * 0.32
            + (z * 0.65 - x * 0.46).cos() * 0.48
            + ((x * 0.31).sin() * 0.83 + z * 0.13).cos() * 0.35;
        let cluster = openness + 0.25 * seed.range(-1., 1.);
        if game == Game::Flying
            && groves < 96
            && (x - 5.).abs() > 9.5
            && z > -374.
            && z < -80.
            && normal.y > 0.8
            && cluster > 0.57
            && i % 3 == 0
        {
            // Low stands in sheltered gullies. Stay below the flight path.
            let h = seed.range(1.25, 3.65) * (1. - (y * 0.05).clamp(0., 0.5));
            copse::maritime(&mut face, &mut seed, pos, h, i % 4 == 0, false);
            groves += 1;
        }
        if cluster < -0.43 || normal.y < 0.68 {
            if i % 11 == 4 {
                let s = seed.range(0.61, 1.31)
                    * match game {
                        Game::Flying => 0.83,
                        Game::Adventure => 0.15,
                        _ => 0.30,
                    };
                let h = seed.range(0.4, 1.) * s;
                crag(&mut face, &mut seed, pos - UP * h * 0.17, s, h);
            }
            continue;
        }
        let base = match game {
            Game::Adventure => 0.23 * (((x.abs() - 3.0) * 0.6).clamp(0.21, 1.)),
            Game::Driving => 0.39,
            Game::Flying => 0.86,
            Game::Skating => 0.31,
            Game::Hyper => 0.32,
        };
        let size = base * seed.range(0.51, 1.33) * (0.87 + 0.32 * cluster);
        let dry = (x * 0.53 + z * 0.42).sin() + 0.35 * seed.range(-1., 1.) + y * 0.19;
        let tone = if dry > 0.81 {
            0xc4ab62
        } else if cluster > 0.45 {
            0x738945
        } else {
            0x95a34d
        };
        let color = tint(tone, seed.range(0.81, 1.15));
        let heading = seed.angle();
        for j in 0..2 {
            let dir = radial(heading + j as f32 * 1.34);
            let cross = dir.cross(normal).normalize() * size * seed.range(0.87, 1.43);
            let lift = (UP + dir * 0.23 + Vec3::X * 0.11) * size;
            let p = pos - UP * (0.12 * size);
            let [a, b, c, d] = [p - cross, p + cross, p + cross + lift, p - cross + lift];
            face([a, b, c], (22 << 24) | color);
            face([a, c, d], (23 << 24) | color);
        }
        if game == Game::Adventure && i % 25 == 0 {
            let sun = seed.range(0.19, 0.38);
            let c = if i % 3 == 0 { 0xfdc677 } else { 0xfff6d7 };
            bloom(&mut face, &mut seed, pos, sun, FLOWER | c);
        }
    }
}

#[test]
fn ground_cover_budget_and_shared_terrain_roots() {
    use foreplay_player::showcase::terrain;
    for game in Game::ALL {
        let mut count = 0;
        let mut rooted = 0;
        understory(game, |p, c| {
            count += 1;
            assert!(p.iter().all(|q| q.is_finite()));
            assert!((p[1] - p[0]).cross(p[2] - p[0]).length_squared() > 1e-15);
            if c >> 24 == 22 {
                let base = (p[0] + p[1]) * 0.5;
                let sink = terrain::offset(game, base.x, base.z) - base.y;
                assert!((-0.0001..0.3).contains(&sink));
                rooted += 1;
            }
        });
        assert!(count < 65_000 && rooted > 600, "{game:?} {count} {rooted}");
    }
}
