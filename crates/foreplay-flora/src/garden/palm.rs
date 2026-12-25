// SPDX-License-Identifier: MPL-2.0
//! The coconut palm: a leaning ringed trunk, a crown of pinnate leaves that sink as they age,
//! and bunches of nuts under it.
//!
//! Measured (World Agroforestry's tree database; US Forest Service; Virginia Tech Dendrology):
//! leaves 4 to 7 m long and 1 to 1.5 m wide, leaflets 0.6 to 0.9 m, trunk 20 to 30 cm through at
//! breast height and 40 to 50 cm at the swollen base, mostly 10 to 20 m tall. The number of leaves
//! (about 30), of leaflets (about 100 a side) and the bend of a leaf are taken from pictures.
use super::LandLod;
use super::mesh::{LandMesh, LandVertex, Tissue};
use super::style::{Dial, Style};
use crate::rng::{Rng, vnoise};
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

/// Turn from one leaf to the next.
const GOLDEN: f32 = 2.399_963;
/// Leaf length of a full-grown palm, stalk and all.
const LEAF_M: f32 = 5.2;

/// How finely each part is drawn.
struct Fine {
    sides: usize,
    /// Metres between rings of the trunk.
    ring_m: f32,
    /// Leaflets on each side of a leaf.
    leaflets: usize,
    /// Pieces along a leaflet.
    joints: usize,
    /// Leaflets with a fold along the middle.
    folded: bool,
    /// Far away the leaflets of one side are one toothed band.
    ribbon: bool,
    /// Pieces along a leaf.
    spine: usize,
    nuts: usize,
}

const fn fine(lod: LandLod) -> Fine {
    let (sides, ring_m, leaflets, joints, folded, spine, nuts) = match lod {
        LandLod::Near => (16, 0.055, 96, 3, true, 14, 9),
        LandLod::Middle => (10, 0.4, 44, 2, false, 9, 4),
        LandLod::Far => (6, 1.6, 18, 2, false, 6, 0),
        LandLod::Distant => (4, 4.0, 6, 1, false, 3, 0),
    };
    Fine {
        sides,
        ring_m,
        leaflets,
        joints,
        folded,
        ribbon: matches!(lod, LandLod::Distant),
        spine,
        nuts,
    }
}

pub(super) fn put(out: &mut LandMesh, at: Vec3, normal: Vec3, c: Vec3, leaf: [f32; 2], tissue: Tissue) -> u32 {
    let glow = if matches!(tissue, Tissue::Leaf) {
        0.45
    } else {
        0.0
    };
    out.vertices.push(LandVertex {
        position: at.to_array(),
        normal: normal.normalize_or(Vec3::Y).to_array(),
        color: c.max(Vec3::ZERO).to_array(),
        leaf,
        glow,
        tissue,
    });
    out.vertices.len() as u32 - 1
}

pub(super) fn grow(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let mut out = LandMesh::default();
    let mut rng = Rng::new(seed ^ 0xC0C0);
    let f = fine(lod);
    let high = style.at(Dial::Height);
    // a young palm has shorter leaves
    let age = (high / 12.0).powf(0.6).clamp(0.2, 1.15);
    let long = LEAF_M * age * style.at(Dial::Spread);
    let top = (high - long * 0.42).max(high * 0.25);
    let heart = trunk(&mut out, &mut rng, &f, top, age * style.at(Dial::Trunk));
    crown(&mut out, &mut rng, &f, heart, long, age, style.at(Dial::Fullness));
    out
}

/// Grows the trunk and gives back where it ends.
fn trunk(out: &mut LandMesh, rng: &mut Rng, f: &Fine, top: f32, thick: f32) -> Vec3 {
    // it starts at a slant and turns upright: the curve of a palm that leaned out for light
    let (way, slant) = (rng.f() * TAU, rng.range(0.05, 0.20));
    let sway = (rng.f() * TAU, rng.range(0.01, 0.035));
    let phase = rng.f() * 20.0;
    let out_to = Vec3::new(way.cos(), 0.0, way.sin());
    let at = |y: f32| {
        let t = (y / top).clamp(-0.1, 1.0);
        out_to * (slant * top * (1.6 * t - 0.6 * t * t))
            + Vec3::new(-out_to.z, 0.0, out_to.x) * ((t * 5.0 + sway.0).sin() - sway.0.sin()) * sway.1 * top * 0.5
            + Vec3::Y * y
    };
    let foot = -0.35;
    let rings = (((top - foot) / f.ring_m).ceil() as usize).clamp(3, 420);
    let scar_m = 0.11;
    let first = out.vertices.len() as u32;
    for i in 0..=rings {
        let y = foot + (top - foot) * i as f32 / rings as f32;
        let (p, q) = (at(y), at(y + 0.05));
        let along = (q - p).normalize_or(Vec3::Y);
        let side = along.any_orthonormal_vector();
        let swell = 0.115 * (-(y.max(0.0)) / 0.45).exp();
        let slim = 0.128 - 0.030 * (y / top).clamp(0.0, 1.0);
        // where a leaf sat the trunk has a shallow step
        let step = ((y / scar_m + 0.35 * (phase + y * 0.7).sin()).rem_euclid(1.0) - 0.5).abs() * 2.0;
        for s in 0..=f.sides {
            let a = s as f32 / f.sides as f32 * TAU;
            let round = side * a.cos() + along.cross(side) * a.sin();
            let lump = 1.0
                + 0.06 * (vnoise(a.cos() * 1.5 + phase, y * 1.7 + a.sin(), 11) - 0.5)
                + 0.03 * step
                + 0.10 * swell / 0.115 * (3.0 * a + phase).sin();
            let grain = vnoise(a * 7.0 + phase, y * 2.6, 5);
            let crack = vnoise(a * 21.0 + phase, y * 0.9, 6);
            let grey = Vec3::new(0.245, 0.215, 0.175).lerp(Vec3::new(0.34, 0.32, 0.28), grain);
            let c = grey * (0.62 + 0.38 * step) * (0.72 + 0.4 * crack) * (0.72 + 0.28 * (y + 0.3).clamp(0.0, 1.0));
            put(out, p + round * (slim + swell) * thick * lump, round, c, [0.0; 2], Tissue::Wood);
        }
    }
    let row = f.sides as u32 + 1;
    for i in 0..rings as u32 {
        for s in 0..f.sides as u32 {
            let a = first + i * row + s;
            out.indices.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
        }
    }
    at(top)
}

fn crown(out: &mut LandMesh, rng: &mut Rng, f: &Fine, heart: Vec3, long: f32, age: f32, full: f32) {
    let count = (31.0 * full).round().max(4.0) as usize;
    let turn = rng.f() * TAU;
    // the woven sheaths that hold the leaves
    let sheath = [(-0.30, 0.10), (0.0, 0.17), (0.28, 0.15), (0.75, 0.04)];
    tube(
        out,
        &sheath.map(|(y, r)| (heart + Vec3::Y * y * age, r * age)),
        f.sides,
        |t| Vec3::new(0.20, 0.135, 0.07).lerp(Vec3::new(0.17, 0.20, 0.06), t),
        Tissue::Wood,
    );
    for i in 0..count {
        // 0 is the new spear, 1 the leaf that falls next
        let old = (i as f32 + 0.5) / count as f32;
        let az = turn + i as f32 * GOLDEN + rng.range(-0.12, 0.12);
        let dead = old > 0.945 && rng.f() < 0.75;
        let up = 1.42 - 1.95 * old.powf(0.85) + rng.range(-0.09, 0.09) - if dead { 0.55 } else { 0.0 };
        let size = long * (0.72 + 0.28 * (old * 5.0).min(1.0)) * rng.range(0.9, 1.06);
        let foot = heart + Vec3::Y * (0.34 - 0.42 * old) * age;
        leaf(out, rng, f, foot, az, up, size, old, dead);
    }
    if f.nuts == 0 {
        return;
    }
    for b in 0..5 {
        let az = turn + (b as f32 * 5.0 + 17.0) * GOLDEN;
        let away = Vec3::new(az.cos(), 0.0, az.sin());
        let ripe = b as f32 / 4.0;
        let from = heart + away * 0.12 * age + Vec3::Y * 0.12 * age;
        let hang = from + (away * 0.42 - Vec3::Y * (0.10 + 0.32 * ripe)) * age;
        let mid = (from + hang) * 0.5 + Vec3::Y * 0.10 * age;
        tube(out, &[(from, 0.028 * age), (mid, 0.024 * age), (hang, 0.012 * age)], 4, |_| Vec3::new(0.26, 0.24, 0.07), Tissue::Stem);
        for n in 0..f.nuts {
            let a = n as f32 * GOLDEN;
            let layer = n as f32 / f.nuts as f32;
            let r = 0.15 * (0.5 + layer);
            let at = hang + (Vec3::new(a.cos() * r, -0.26 * layer + 0.06, a.sin() * r)) * age;
            let green = Vec3::new(0.15, 0.21, 0.035).lerp(Vec3::new(0.26, 0.17, 0.05), ripe * rng.range(0.5, 1.0));
            nut(out, at, 0.105 * age * rng.range(0.85, 1.1), (at - hang).normalize_or(-Vec3::Y), green, if f.folded { 9 } else { 5 });
        }
    }
}

pub(super) fn nut(out: &mut LandMesh, at: Vec3, r: f32, tip: Vec3, c: Vec3, sides: usize) {
    let turn = Quat::from_rotation_arc(Vec3::Y, tip);
    let first = out.vertices.len() as u32;
    let rows = sides / 2 + 1;
    for j in 0..=rows {
        let v = j as f32 / rows as f32 * std::f32::consts::PI;
        for i in 0..=sides {
            let u = i as f32 / sides as f32 * TAU;
            // three blunt edges, a little longer than wide
            let edge = 1.0 + 0.055 * (3.0 * u).cos();
            let n = Vec3::new(v.sin() * u.cos(), -v.cos(), v.sin() * u.sin());
            let p = Vec3::new(n.x * edge, n.y * 1.28, n.z * edge) * r;
            let shade = 0.72 + 0.28 * (0.5 - 0.5 * n.y);
            put(out, at + turn * p, turn * n, c * shade, [0.0; 2], Tissue::Heart);
        }
    }
    let row = sides as u32 + 1;
    for j in 0..rows as u32 {
        for i in 0..sides as u32 {
            let a = first + j * row + i;
            out.indices.extend([a, a + row, a + 1, a + 1, a + row, a + row + 1]);
        }
    }
}

pub(super) fn tube(out: &mut LandMesh, pts: &[(Vec3, f32)], sides: usize, colour: impl Fn(f32) -> Vec3, tissue: Tissue) {
    let first = out.vertices.len() as u32;
    for (i, &(p, r)) in pts.iter().enumerate() {
        let along = (pts[(i + 1).min(pts.len() - 1)].0 - pts[i.saturating_sub(1)].0).normalize_or(Vec3::Y);
        let side = along.any_orthonormal_vector();
        let c = colour(i as f32 / (pts.len() - 1) as f32);
        for s in 0..=sides {
            let a = s as f32 / sides as f32 * TAU;
            let round = side * a.cos() + along.cross(side) * a.sin();
            put(out, p + round * r, round, c, [0.0; 2], tissue);
        }
    }
    let row = sides as u32 + 1;
    for i in 0..pts.len() as u32 - 1 {
        for s in 0..sides as u32 {
            let a = first + i * row + s;
            out.indices.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
        }
    }
}

/// One leaf: a stalk that bows under its own weight, and leaflets down both sides of it.
#[allow(clippy::too_many_arguments)]
fn leaf(out: &mut LandMesh, rng: &mut Rng, f: &Fine, foot: Vec3, az: f32, up: f32, long: f32, old: f32, dead: bool) {
    let away = Vec3::new(az.cos(), 0.0, az.sin());
    let side = Vec3::new(-az.sin(), 0.0, az.cos());
    // the new ones stand stiff, the rest bow; each also bends and twists a little of its own
    let bow = (0.45 + 0.85 * (old * 2.2).min(1.0)) * rng.range(0.8, 1.2);
    let (yaw, twist) = (rng.range(-0.16, 0.16), rng.range(-0.5, 0.5));
    let fresh = Vec3::new(0.105, 0.19, 0.030);
    let green = Vec3::new(0.052, 0.122, 0.022);
    let yellow = Vec3::new(0.21, 0.20, 0.045);
    let brown = Vec3::new(0.235, 0.150, 0.070);
    let tone = if dead {
        brown * rng.range(0.8, 1.15)
    } else {
        fresh.lerp(green, (old * 3.5).min(1.0)).lerp(yellow, ((old - 0.72) * 2.0).clamp(0.0, 0.55)) * rng.range(0.88, 1.12)
    };
    // the spine: place, direction and the side of it at `t`
    const N: usize = 24;
    let mut spine = Vec::with_capacity(N + 1);
    let mut p = foot;
    for i in 0..=N {
        let t = i as f32 / N as f32;
        let pitch = (up - bow * t.powf(1.35)).max(-1.45);
        let head = (away + side * yaw * t).normalize();
        let along = head * pitch.cos() + Vec3::Y * pitch.sin();
        let across = Quat::from_axis_angle(along, twist * t) * side;
        spine.push((p, along, across));
        p += along * long / N as f32;
    }
    let at = |t: f32| {
        let x = t.clamp(0.0, 1.0) * N as f32;
        let i = (x as usize).min(N - 1);
        let (a, b) = (spine[i], spine[i + 1]);
        let k = x - i as f32;
        (a.0.lerp(b.0, k), a.1.lerp(b.1, k).normalize(), a.2.lerp(b.2, k).normalize())
    };
    let stalk: Vec<_> = (0..=f.spine)
        .map(|i| {
            let t = i as f32 / f.spine as f32;
            let r = long * (0.0068 * (1.0 - t).powf(0.8) + 0.0008 + 0.009 * (-t * 22.0).exp());
            (at(t).0, r)
        })
        .collect();
    let rib = tone.lerp(Vec3::new(0.24, 0.25, 0.07), if dead { 0.0 } else { 0.7 });
    tube(out, &stalk, if f.folded { 5 } else { 3 }, |t| rib * (0.6 + 0.4 * (t * 4.0).min(1.0)), Tissue::Stem);

    // leaflets start where the bare stalk ends
    let bare = 0.17;
    if f.ribbon {
        ribbon(out, &at, long, old, bare, tone);
        return;
    }
    let missing = 0.02 + 0.10 * (old - 0.5).max(0.0) + if dead { 0.3 } else { 0.0 };
    // fewer leaflets are wider ones
    let wide_by = (96.0 / f.leaflets as f32).powf(0.82);
    for i in 0..f.leaflets {
        for s in [-1.0_f32, 1.0] {
            let jitter = (rng.f() - 0.5) * 0.7;
            let (gone, sag_by, tint, ahead_by) = (rng.f(), rng.range(0.75, 1.3), rng.range(0.85, 1.15), rng.range(-0.09, 0.09));
            if gone < missing && f.leaflets > 20 {
                continue;
            }
            let u = (i as f32 + 0.5 + jitter) / f.leaflets as f32;
            let t = bare + (1.0 - bare) * u.clamp(0.0, 0.995);
            let (p, along, across) = at(t);
            let over = across.cross(along) * if across.cross(along).y < 0.0 { -1.0 } else { 1.0 };
            let len = leaflet_m(long, u);
            let half = len.sqrt() * 0.026 * wide_by * age_width(long);
            // square to the rib low down, pointing forward at the tip
            let ahead = 0.42 + 1.05 * u * u + ahead_by;
            let lift = 0.34 - 0.30 * u - 0.5 * old * old;
            let mut dir = (across * s * ahead.cos() + along * ahead.sin() + over * lift).normalize();
            let sag = (0.55 + 0.75 * old + if dead { 1.1 } else { 0.0 }) * sag_by;
            let mut q = p;
            let shade = 0.55 + 0.45 * (t * 2.2).min(1.0) * (1.0 - 0.35 * old);
            let c = tone * tint * shade;
            let mut before: Option<[u32; 3]> = None;
            for j in 0..=f.joints {
                let v = j as f32 / f.joints as f32;
                let flat = (along - dir * along.dot(dir)).normalize_or(along);
                let mut n = flat.cross(dir).normalize_or(over);
                if n.dot(over) < 0.0 {
                    n = -n;
                }
                let w = half * if j == 0 { 0.45 } else { (1.0 - v).powf(0.75) * 1.05 };
                let tip = c * (0.9 + 0.2 * v);
                let mut row = [0; 3];
                if j == f.joints {
                    row = [put(out, q, n, tip.lerp(brown, 0.35), [0.0, 1.0], Tissue::Leaf); 3];
                } else if f.folded {
                    // it is folded along its middle, edges down
                    for (k, x) in [-1.0_f32, 0.0, 1.0].into_iter().enumerate() {
                        let edge = q + flat * w * x * 0.88 - n * w * x.abs() * 0.45;
                        let turned = n + flat * x * 0.45;
                        row[k] = put(out, edge, turned, tip * if x == 0.0 { 1.18 } else { 1.0 }, [x, v], Tissue::Leaf);
                    }
                } else {
                    let a = put(out, q - flat * w, n, tip, [-1.0, v], Tissue::Leaf);
                    let b = put(out, q + flat * w, n, tip, [1.0, v], Tissue::Leaf);
                    row = [a, a, b];
                }
                if let Some(b) = before {
                    for k in 0..2 {
                        let quad = [b[k], b[k + 1], row[k], row[k + 1]];
                        if quad[0] != quad[1] {
                            out.indices.extend([quad[0], quad[1], quad[2]]);
                        }
                        if quad[2] != quad[3] {
                            out.indices.extend([quad[1], quad[3], quad[2]]);
                        }
                    }
                }
                before = Some(row);
                q += dir * len / f.joints as f32;
                dir = (dir - Vec3::Y * sag / f.joints as f32).normalize();
            }
        }
    }
}

/// Both sides of a leaf as bands with a toothed edge, hanging from the rib.
fn ribbon(out: &mut LandMesh, at: &dyn Fn(f32) -> (Vec3, Vec3, Vec3), long: f32, old: f32, bare: f32, tone: Vec3) {
    const PARTS: usize = 6;
    for s in [-1.0_f32, 1.0] {
        let mut before: Option<[u32; 2]> = None;
        for i in 0..=PARTS {
            let u = i as f32 / PARTS as f32;
            let (p, along, across) = at(bare + (1.0 - bare) * u);
            let up = across.cross(along);
            let over = if up.y < 0.0 { -up } else { up };
            let len = leaflet_m(long, u) * if i % 2 == 0 { 0.62 } else { 0.95 };
            let hang = 0.35 + 0.55 * old;
            let edge = p + (across * s * 0.80 + along * (0.35 + 0.45 * u) - Vec3::Y * hang) * len;
            let n = (over + across * s * hang).normalize_or(over);
            let c = tone * (0.55 + 0.45 * (u * 2.2 + 0.3).min(1.0) * (1.0 - 0.35 * old));
            let row = [
                put(out, p, n, c, [0.0, 0.0], Tissue::Leaf),
                put(out, edge, n, c * 1.05, [0.0, 1.0], Tissue::Leaf),
            ];
            if let Some([a, b]) = before {
                out.indices.extend([a, b, row[0], b, row[1], row[0]]);
            }
            before = Some(row);
        }
    }
}

/// Length of a leaflet at `u` along the leafy part: short at the stalk, longest a third of the way
/// out, short at the tip.
fn leaflet_m(long: f32, u: f32) -> f32 {
    long * 0.158
        * (0.48 + 0.52 * (u * 3.6).min(1.0))
        * (1.0 - 0.72 * ((u - 0.42) / 0.58).max(0.0).powf(1.7))
}

/// A short leaf has narrower leaflets.
fn age_width(long: f32) -> f32 {
    (long / LEAF_M).sqrt()
}
