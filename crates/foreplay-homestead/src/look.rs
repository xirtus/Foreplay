// SPDX-License-Identifier: MPL-2.0
//! What each piece is made of, evaluated inside the piece.
//!
//! Building materials come from Matsynth's solids, which are functions of the point inside the
//! piece, so sawn and broken faces are right too. [`shade`] covers what they do not have:
//! plants, soil, plastic, asphalt.

use crate::mesh::{HouseMesh, Stain};
use bevy_math::{Mat3, Vec3};
use foreplay_hometown::model::Id;
use matsynth::solid::{At, Matter};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Look {
    /// Smooth trim enamel.
    #[default]
    Paint,
    /// Rolled wall paint on drywall.
    Wall,
    /// Printed paper on drywall or plaster.
    Papered,
    /// Sawn wood, colour = heartwood.
    Wood,
    /// Finished, varnished wood.
    Varnish,
    /// Old wide floorboard, nailed down.
    Floorboard,
    Osb,
    Tile,
    Stone,
    Carpet,
    Fabric,
    Leather,
    Concrete,
    Asphalt,
    Brick,
    Shingle,
    /// Split roofing slate.
    Slate,
    Siding,
    Insulation,
    Paper,
    Plastic,
    Porcelain,
    Steel,
    Brass,
    BlackMetal,
    Chrome,
    Glass,
    Mirror,
    Screen,
    Leaf,
    /// Potting soil and bark.
    Soil,
    /// Dug and composted flower bed.
    Bed,
    /// Bare ground with its layers: `local.z` is the height above the untouched surface.
    Ground,
    Lawn,
    /// Lamp shades and bulbs.
    Glow,
    Water,
}

/// Colour, roughness and bent normal at a point.
#[derive(Clone, Copy, Debug)]
pub struct Shade {
    pub color: Vec3,
    pub roughness: f32,
    pub normal: Vec3,
}

pub(crate) fn hash(x: i32, y: i32, z: i32, s: u32) -> f32 {
    let mut h = s
        ^ (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1u32 << 24) as f32
}

/// Smooth noise in 0..1.
#[must_use]
pub fn noise(p: Vec3, s: u32) -> f32 {
    let f = p.floor();
    let t = p - f;
    let u = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
    let c = |i, j, k| hash(x.wrapping_add(i), y.wrapping_add(j), z.wrapping_add(k), s);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(
        mix(
            mix(c(0, 0, 0), c(1, 0, 0), u.x),
            mix(c(0, 1, 0), c(1, 1, 0), u.x),
            u.y,
        ),
        mix(
            mix(c(0, 0, 1), c(1, 0, 1), u.x),
            mix(c(0, 1, 1), c(1, 1, 1), u.x),
            u.y,
        ),
        u.z,
    )
}

#[must_use]
pub fn fbm(p: Vec3, s: u32, octaves: u32) -> f32 {
    let (mut sum, mut a, mut q, mut all) = (0.0, 0.5, p, 0.0);
    for i in 0..octaves {
        sum += a * noise(q, s.wrapping_add(i * 101));
        all += a;
        a *= 0.5;
        q = q * 2.03 + Vec3::splat(11.7);
    }
    sum / all
}

/// Bends `n` down the slope of a height field sampled around `p`.
fn bump(n: Vec3, p: Vec3, step: f32, depth: f32, height: impl Fn(Vec3) -> f32) -> Vec3 {
    let h = height(p);
    let g = Vec3::new(
        height(p + Vec3::X * step) - h,
        height(p + Vec3::Y * step) - h,
        height(p + Vec3::Z * step) - h,
    ) / step
        * depth;
    (n - (g - n * g.dot(n))).normalize_or(n)
}

fn wood(p: Vec3, seed: u32, color: Vec3) -> (Vec3, f32) {
    // the board is cut somewhere out of a trunk; rings around a pith that lies outside it
    let r = |k: u32| hash(k as i32, 7, 3, seed);
    let wob = (fbm(Vec3::new(p.x * 1.1, p.y * 5.0, p.z * 5.0), seed, 3) - 0.5) * 0.045;
    let c = Vec3::new(0.0, 0.10 + 0.14 * r(1), 0.05 + 0.12 * r(2));
    let d = ((p.y - c.y).hypot(p.z * 1.4 - c.z) + wob + p.x * 0.006 * (r(3) - 0.5)) / 0.0075;
    let ring = d - d.floor();
    let late =
        ((ring - 0.55) / 0.4).clamp(0.0, 1.0) * (1.0 - ((ring - 0.95) / 0.05).clamp(0.0, 1.0));
    let fibre = noise(Vec3::new(p.x * 9.0, p.y * 700.0, p.z * 700.0), seed ^ 5);
    let pores = noise(Vec3::new(p.x * 45.0, p.y * 1300.0, p.z * 1300.0), seed ^ 9);
    let pore = ((pores - 0.72) * 5.0).clamp(0.0, 1.0);
    let tone = 0.80 + 0.36 * r(4);
    let warm = Vec3::new(1.0, 0.97 + 0.05 * (r(5) - 0.5), 0.92 + 0.14 * (r(6) - 0.5));
    let k = tone * (1.0 - 0.33 * late) * (0.90 + 0.18 * fibre) * (1.0 - 0.30 * pore);
    (color * warm * k, 0.3 * late + 0.25 * pore)
}

/// Evaluates a look. `p` and `n` are in the piece's own axes.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn shade(look: Look, color: Vec3, seed: u32, p: Vec3, n: Vec3) -> Shade {
    let r = |k: u32| hash(k as i32, 1, 2, seed);
    let out = |c: Vec3, rough: f32, n: Vec3| Shade {
        color: c.clamp(Vec3::splat(0.003), Vec3::splat(0.93)),
        roughness: rough.clamp(0.03, 1.0),
        normal: n,
    };
    match look {
        Look::Paint => {
            let brush = |q: Vec3| noise(Vec3::new(q.x * 6.0, q.y * 420.0, q.z * 420.0), 3);
            out(
                color,
                0.36 + 0.06 * noise(p * 14.0, 1),
                bump(n, p, 0.0008, 0.000_10, brush),
            )
        }
        Look::Wall | Look::Papered => {
            let peel = |q: Vec3| fbm(q * 380.0, 5, 2);
            let c = color * (0.985 + 0.03 * fbm(p * 1.7, 8, 2));
            out(c, 0.72, bump(n, p, 0.0008, 0.000_22, peel))
        }
        Look::Wood => {
            let (c, h) = wood(p, seed, color);
            out(
                c,
                0.72,
                bump(n, p, 0.0006, 0.000_18, |q| {
                    noise(Vec3::new(q.x * 12.0, q.y * 800.0, q.z * 800.0), seed)
                }) - n * 0.0 * h,
            )
        }
        Look::Varnish | Look::Floorboard => {
            let (c, h) = wood(p, seed, color);
            out(c, 0.27 + 0.10 * h + 0.06 * noise(p * 9.0, 4), n)
        }
        Look::Osb => {
            // flakes in random directions
            let mut best = (0.0, 0.0);
            for k in 0..4u32 {
                let a = k as f32 * 0.79 + r(9);
                let q = Vec3::new(
                    p.x * a.cos() - p.y * a.sin(),
                    p.x * a.sin() + p.y * a.cos(),
                    p.z,
                );
                let v = noise(Vec3::new(q.x * 14.0, q.y * 55.0, q.z * 30.0), k * 37);
                if v > best.0 {
                    best = (v, k as f32 / 4.0);
                }
            }
            out(
                Vec3::new(0.50, 0.33, 0.17) * (0.62 + 0.5 * best.1 + 0.25 * (best.0 - 0.6)),
                0.75,
                n,
            )
        }
        Look::Tile => {
            let cloud = fbm(p * 5.0 + Vec3::splat(r(1) * 40.0), seed, 4);
            let c = color * (0.90 + 0.10 * r(2) + 0.14 * (cloud - 0.5));
            out(
                c,
                0.20 + 0.1 * cloud,
                bump(n, p, 0.004, 0.0004, |q| noise(q * 16.0, seed)),
            )
        }
        Look::Stone => {
            let q = p + Vec3::splat(fbm(p * 2.0, 12, 3) * 0.5);
            let vein = (1.0 - (fbm(q * 3.0, 21, 4) * 2.0 - 1.0).abs() * 9.0).clamp(0.0, 1.0);
            let speck = noise(p * 420.0, 31);
            let c = color * (0.90 + 0.12 * speck) * (1.0 - 0.16 * vein);
            out(c, 0.14 + 0.05 * speck, n)
        }
        Look::Carpet => {
            let tuft = |q: Vec3| noise(q * 420.0, 6) + 0.6 * noise(q * 170.0, 7);
            let c = color * (0.60 + 0.42 * tuft(p) + 0.10 * (fbm(p * 2.4, 9, 2) - 0.5));
            out(c, 0.97, bump(n, p, 0.0015, 0.0014, tuft))
        }
        Look::Fabric => {
            // plain weave on the two axes across the normal
            let (u, v) = if n.z.abs() > 0.7 {
                (p.x, p.y)
            } else if n.y.abs() > 0.7 {
                (p.x, p.z)
            } else {
                (p.y, p.z)
            };
            let w = 1.0 / 0.0016;
            let (a, b) = (
                (u * w * std::f32::consts::PI).sin(),
                (v * w * std::f32::consts::PI).sin(),
            );
            let over = if ((u * w).floor() as i32 + (v * w).floor() as i32) & 1 == 0 {
                a.abs()
            } else {
                b.abs()
            };
            let slub = fbm(p * 60.0, seed, 2);
            let c = color * (0.70 + 0.30 * over) * (0.86 + 0.28 * slub);
            out(c, 0.92, bump(n, p, 0.02, 0.006, |q| fbm(q * 6.0, seed, 2)))
        }
        Look::Leather => {
            let grain = |q: Vec3| (noise(q * 330.0, 2) - 0.5).abs();
            out(
                color * (0.8 + 0.3 * fbm(p * 7.0, seed, 3)),
                0.42,
                bump(n, p, 0.001, 0.0008, grain),
            )
        }
        Look::Concrete => {
            let f = fbm(p * 2.2, 3, 4);
            let g = noise(p * 260.0, 5);
            out(
                color * (0.76 + 0.34 * f + 0.10 * g),
                0.88,
                bump(n, p, 0.002, 0.0009, |q| noise(q * 190.0, 5)),
            )
        }
        Look::Asphalt => {
            let g = noise(p * 120.0, 5);
            out(
                color * (0.55 + 0.9 * g * g) * (0.86 + 0.3 * fbm(p * 0.9, 2, 3)),
                0.93,
                bump(n, p, 0.003, 0.0028, |q| noise(q * 120.0, 5)),
            )
        }
        Look::Brick => {
            let c = color * (0.66 + 0.55 * r(1)) * (0.78 + 0.4 * fbm(p * 30.0, seed, 3));
            out(
                c,
                0.9,
                bump(n, p, 0.002, 0.0016, |q| fbm(q * 130.0, seed, 2)),
            )
        }
        Look::Shingle => {
            // coloured mineral grains on felt
            let g = noise(p * 700.0, seed);
            let k = 0.62 + 0.55 * r(1);
            let fleck = if g > 0.68 { 1.5 } else { 0.85 };
            out(
                color * k * fleck * (0.85 + 0.3 * noise(p * 9.0, 4)),
                0.95,
                bump(n, p, 0.001, 0.0011, |q| noise(q * 600.0, seed)),
            )
        }
        Look::Slate => {
            // cleft along its grain, every slate a little different
            let layers = |q: Vec3| {
                let w = fbm(q * 9.0, seed, 3);
                (w * 7.0).floor() * 0.10 + 0.5 * fbm(q * Vec3::new(22.0, 60.0, 22.0), seed ^ 5, 3)
            };
            let k = 0.70 + 0.55 * r(1);
            let rust = (fbm(p * 14.0, seed ^ 9, 3) - 0.60).max(0.0) * 2.2 * r(2);
            let c = (color * k * (0.86 + 0.28 * fbm(p * 26.0, seed, 3)))
                .lerp(Vec3::new(0.17, 0.085, 0.04), rust.min(0.45));
            out(c, 0.52 + 0.2 * r(3), bump(n, p, 0.002, 0.0022, layers))
        }
        Look::Siding => {
            // fibre cement: pressed cedar grain, painted
            let grain = |q: Vec3| {
                let w = fbm(Vec3::new(q.x * 0.9, q.z * 9.0, 0.3), seed, 2) * 0.05;
                noise(Vec3::new(q.x * 2.2, (q.z + w) * 230.0, 1.0), seed)
            };
            let c = color * (0.965 + 0.05 * r(1)) * (0.95 + 0.07 * fbm(p * 1.5, seed, 2));
            out(c, 0.62, bump(n, p, 0.002, 0.0005, grain))
        }
        Look::Insulation => {
            let f = fbm(p * 34.0, seed, 4);
            out(
                Vec3::new(0.80, 0.36, 0.40) * (0.55 + 0.7 * f),
                1.0,
                bump(n, p, 0.004, 0.006, |q| fbm(q * 34.0, seed, 3)),
            )
        }
        Look::Paper => out(
            color * (0.8 + 0.3 * noise(Vec3::new(p.x * 3.0, p.y * 900.0, p.z * 900.0), seed)),
            0.85,
            n,
        ),
        Look::Plastic => out(color, 0.38, n),
        Look::Porcelain => out(color, 0.09, n),
        Look::Steel => {
            let b = noise(Vec3::new(p.x * 3.0, p.y * 900.0, p.z * 900.0), 4);
            out(color * (0.92 + 0.12 * b), 0.30 + 0.12 * b, n)
        }
        Look::Brass | Look::BlackMetal | Look::Chrome => {
            let rough = match look {
                Look::Chrome => 0.07,
                Look::Brass => 0.24,
                _ => 0.42,
            };
            out(color, rough, n)
        }
        Look::Leaf => {
            let c =
                color * (0.55 + 0.9 * r(1)) * Vec3::new(0.8 + 0.5 * r(2), 1.0, 0.8 + 0.3 * r(3));
            out(c * (0.9 + 0.2 * noise(p * 90.0, seed)), 0.48, n)
        }
        Look::Soil | Look::Bed | Look::Ground => out(
            color * (0.5 + 0.9 * fbm(p * 40.0, 4, 4)),
            0.98,
            bump(n, p, 0.004, 0.004, |q| fbm(q * 60.0, 4, 3)),
        ),
        Look::Lawn => {
            let c = color * (0.65 + 0.6 * fbm(p * 1.1, 14, 3)) * (0.5 + 0.9 * noise(p * 95.0, 5));
            out(c, 0.9, bump(n, p, 0.01, 0.012, |q| noise(q * 60.0, 5)))
        }
        Look::Glass | Look::Mirror | Look::Screen | Look::Glow | Look::Water => out(color, 0.05, n),
    }
}

/// Middle, half size and axes of every piece, so that materials know where in it a point lies.
#[derive(Clone, Debug, Default)]
pub struct Frames(Vec<Frame>);

#[derive(Clone, Copy, Debug)]
struct Frame {
    middle: Vec3,
    half: Vec3,
    /// The thin direction is Y in the piece's axes: turn it to Z.
    turned: bool,
}

impl Frames {
    #[must_use]
    pub fn new(m: &HouseMesh) -> Self {
        let mut b = vec![(Vec3::MAX, Vec3::MIN); m.pieces.len()];
        for (t, p) in m.triangles.iter().zip(&m.piece_of) {
            let e = &mut b[*p as usize];
            for i in t {
                let q = m.local[*i as usize];
                *e = (e.0.min(q), e.1.max(q));
            }
        }
        Self(
            b.into_iter()
                .map(|(lo, hi)| {
                    if lo.x > hi.x {
                        return Frame {
                            middle: Vec3::ZERO,
                            half: Vec3::ONE,
                            turned: false,
                        };
                    }
                    let half = ((hi - lo) / 2.0).max(Vec3::splat(5e-4));
                    let turned = half.y < half.z;
                    let turn = |v: Vec3| if turned { Vec3::new(v.x, v.z, v.y) } else { v };
                    Frame {
                        middle: (lo + hi) / 2.0,
                        half: turn(half),
                        turned,
                    }
                })
                .collect(),
        )
    }

    /// Colour, roughness and world normal at a point of a triangle. `n` is the smooth normal
    /// there (world), `px` the width of a pixel at that distance.
    #[must_use]
    pub fn shade(&self, m: &HouseMesh, tri: usize, bary: [f32; 3], n: Vec3, px: f32) -> Shade {
        let t = m.triangles[tri].map(|i| i as usize);
        let k = m.piece_of[tri] as usize;
        let piece = &m.pieces[k];
        let local = m.local[t[0]] * bary[0] + m.local[t[1]] * bary[1] + m.local[t[2]] * bary[2];
        let basis = |v: [Vec3; 3]| {
            let x = (v[1] - v[0]).normalize_or(Vec3::X);
            let z = x
                .cross(v[2] - v[0])
                .normalize_or(x.any_orthonormal_vector());
            Mat3::from_cols(x, z.cross(x), z)
        };
        let world = basis(t.map(|i| m.positions[i]));
        let own = basis(t.map(|i| m.local[i]));
        let into = own * world.transpose();
        let nl = into * n;
        if matches!(piece.look, Look::Lawn | Look::Bed | Look::Ground) {
            let at = m.positions[t[0]] * bary[0]
                + m.positions[t[1]] * bary[1]
                + m.positions[t[2]] * bary[2];
            let deep = if piece.look == Look::Ground {
                -local.z
            } else {
                0.0
            };
            return earth(piece.look, at, n, deep, px);
        }
        let mut s = solid(
            piece.look,
            piece.color,
            piece.seed,
            local,
            nl,
            &self.0[k],
            px,
            piece.wear,
        )
        .unwrap_or_else(|| shade(piece.look, piece.color, piece.seed, local, nl));
        s.normal = (into.transpose() * s.normal).normalize_or(n);
        if piece.look == Look::Papered && n.z.abs() < 0.5 {
            let at = m.positions[t[0]] * bary[0]
                + m.positions[t[1]] * bary[1]
                + m.positions[t[2]] * bary[2];
            let along = Vec3::Z.cross(n).normalize_or(Vec3::X);
            let k = damask(at.dot(along), at.z, px);
            // the figure is printed lighter, with a trace of gilt
            let print = s.color * 1.42 + Vec3::new(0.050, 0.036, 0.012);
            s.color = s.color.lerp(print, k);
            s.roughness -= 0.20 * k;
        }
        if piece.owner.room == Id::NONE
            && piece.owner.item == Id::NONE
            && matches!(
                piece.look,
                Look::Brick
                    | Look::Siding
                    | Look::Concrete
                    | Look::Stone
                    | Look::Paint
                    | Look::Shingle
                    | Look::Slate
            )
        {
            let at = m.positions[t[0]] * bary[0]
                + m.positions[t[1]] * bary[1]
                + m.positions[t[2]] * bary[2];
            if matches!(piece.look, Look::Brick | Look::Concrete | Look::Stone) {
                for q in m.murals.iter().filter(|q| q.covers(at, n)) {
                    // thin on the high spots, gone where the wall was damp
                    let left = fbm(at * 2.3, 71, 4) * 0.6 + noise(at * 210.0, 72) * 0.4;
                    let k = ((left - q.worn * 0.75) * 5.0 + 0.5).clamp(0.0, 0.92);
                    s.color = s.color.lerp(Vec3::from(q.color), k);
                }
            }
            weather(&mut s, piece.look, at, n, &m.stains);
        }
        s
    }
}

/// The garden: Matsynth's soils, which show the right layer at any depth. Evaluated in the world,
/// so the lawns of neighbours meet without a seam.
fn earth(look: Look, p: Vec3, n: Vec3, deep: f32, px: f32) -> Shade {
    use matsynth::earth::{Earth, Here};
    // Matsynth has Y up
    let up = |v: Vec3| [v.x, v.z, -v.y];
    let (kind, cover, loose, sat) = match look {
        // a mown lawn is thin in places
        Look::Lawn => {
            let thin = ((fbm(p * 0.55, 14, 4) - 0.62) / 0.14).clamp(0.0, 1.0);
            (Earth::Loam, 1.0 - 0.45 * thin, 0.0, 0.15)
        }
        Look::Bed => (Earth::Garden, 0.0, 14.0, 0.30),
        // damper further down
        _ => (Earth::Loam, 0.0, 0.0, (0.10 + 0.35 * deep).clamp(0.0, 0.5)),
    };
    let a = matsynth::earth::look(
        kind,
        &Here {
            p: up(p),
            n: up(n),
            deep: deep.max(0.0),
            px: px.max(1e-5),
            loose,
            sat,
            cover,
            ..Here::default()
        },
    );
    let [x, y, z] = a.normal;
    Shade {
        color: Vec3::from(a.albedo).clamp(Vec3::splat(0.003), Vec3::splat(0.92)),
        roughness: a.rough.clamp(0.04, 1.0),
        normal: Vec3::new(x, -z, y).normalize_or(n),
    }
}

/// Years outdoors: mud splashed up from the ground, soot and rain marks under ledges, moss and
/// lichen where it stays damp.
fn weather(s: &mut Shade, look: Look, p: Vec3, n: Vec3, stains: &[Stain]) {
    let side = 1.0 - n.z.abs();
    let hold = if look == Look::Paint { 0.35 } else { 1.0 };
    let blotch = fbm(p * 1.3, 61, 4);
    if !matches!(look, Look::Shingle | Look::Slate) {
        // splash zone
        let reach = 0.16 + 0.55 * fbm(Vec3::new(p.x * 2.6, p.y * 2.6, 3.0), 62, 3);
        let low = (1.0 - p.z / reach).clamp(0.0, 1.0).powf(1.4) * side * hold;
        let fine = 0.55 + 0.9 * noise(p * 55.0, 63);
        s.color = s
            .color
            .lerp(Vec3::new(0.115, 0.088, 0.058), (low * 0.62 * fine).min(0.8));
        let mut run = 0.0f32;
        for q in stains {
            let along = q.b - q.a;
            let l = along.length().max(1e-4);
            let d = along / l;
            let u = (p - q.a).dot(d);
            let down = q.a.z - p.z;
            if u < -0.03
                || u > l + 0.03
                || down < 0.0
                || down > q.long
                || (p - q.a - d * u).truncate().length() > 0.16
            {
                continue;
            }
            // most water leaves at the two ends of a ledge
            let edge = (-(u.min(l - u).max(0.0)) * 9.0).exp();
            let threads = noise(Vec3::new(u * 26.0, q.a.x * 3.0 + q.a.y, p.z * 0.7), 64);
            let far = q.long * (0.35 + 0.65 * threads);
            let k = (1.0 - down / far).clamp(0.0, 1.0).powf(0.8);
            run = run.max(k * (0.30 + 0.45 * edge + 0.45 * (threads - 0.45).max(0.0)));
        }
        s.color *= 1.0 - 0.62 * run * side * hold;
        // broad change of tone, wall faces never weather evenly
        s.color *= 1.0 + (blotch - 0.5) * 0.30 * hold;
    }
    let damp = match look {
        Look::Shingle => (fbm(p * 0.75, 65, 3) - 0.52).max(0.0) * 2.4,
        Look::Slate => (fbm(p * 0.75, 65, 3) - 0.55).max(0.0) * 1.8,
        Look::Stone | Look::Concrete => (fbm(p * 2.1, 66, 3) - 0.55).max(0.0) * 2.0,
        Look::Brick => {
            ((fbm(p * 1.6, 67, 3) - 0.58).max(0.0) * 3.0) * (1.0 - p.z / 1.1).clamp(0.0, 1.0)
        }
        _ => 0.0,
    };
    let tuft = ((noise(p * 95.0, 68) + 0.6 * noise(p * 230.0, 69) - 0.75) * 3.0).clamp(0.0, 1.0);
    s.color = s
        .color
        .lerp(Vec3::new(0.105, 0.125, 0.045), (damp * tuft).min(0.75));
}

/// How much of a damask figure is printed at a place on the wall, in metres: palmettes in a
/// net of ogee stems, each row shifted by half a repeat.
fn damask(u: f32, v: f32, px: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    const W: f32 = 0.34;
    const H: f32 = 0.52;
    // to the nearest middle of a figure
    let near = |du: f32, dv: f32| {
        let (a, b) = (u / W + du, v / H + dv);
        ((a - a.round()) * W, (b - b.round()) * H)
    };
    let (a, b) = (near(0.0, 0.0), near(0.5, 0.5));
    let (x, y) = if (a.0 / W).powi(2) + (a.1 / H).powi(2) < (b.0 / W).powi(2) + (b.1 / H).powi(2) {
        a
    } else {
        b
    };
    let x = x.abs();
    let soft = (0.0012 + px).max(1e-4);
    let fill = |d: f32| (0.5 - d / soft).clamp(0.0, 1.0);
    let line = |d: f32, w: f32| fill(d.abs() - w);
    // palmette: a fan of petals over a small bulb
    let (px_, py) = (x, y + 0.040);
    let r = px_.hypot(py);
    let turn = px_.atan2(py);
    let fan = 0.060 + 0.050 * (1.0 - turn / PI).max(0.0);
    let petal = fan * (0.66 + 0.34 * (turn * 5.0).cos().abs().sqrt());
    let mut k = fill(r - petal) * (1.0 - line(r - petal * 0.78, 0.0022));
    k *= 1.0 - fill(r - 0.026) + fill(r - 0.017);
    let vein = (turn * 5.0 / PI).fract();
    k *= 1.0
        - fill((vein - 0.5).abs() * r * 0.62 - 0.0011) * f32::from(r > 0.036 && r < petal * 0.7);
    // two curls at its foot
    let (cx, cy) = (x - 0.044, y + 0.098);
    let (cr, ct) = (cx.hypot(cy), cy.atan2(cx));
    let curl = (cr - 0.0045 * (ct + PI) + 0.002).rem_euclid(0.0045 * TAU) - 0.0141;
    k = k.max(line(curl, 0.0042) * f32::from(cr < 0.036));
    // the net of stems, thick and thin, with leaves on both sides
    let t = (v / H).rem_euclid(1.0) * TAU;
    for s in [1.0f32, -1.0] {
        let stem = W * (0.25 + 0.25 * t.cos() * s);
        let at = (u / W).rem_euclid(1.0) * W;
        let d = [stem, W - stem]
            .map(|q| (at - q).abs())
            .into_iter()
            .fold(W, f32::min);
        let lean = 1.0 / (1.0 + (W * 0.25 * TAU / H * t.sin()).powi(2)).sqrt();
        let leaf = 0.0040 + 0.0105 * (t * 4.0).sin().max(0.0).powf(0.6);
        k = k.max(fill(d * lean - leaf) * (1.0 - line(d * lean - 0.0052, 0.0009)));
    }
    k * (0.03 / (0.03 + px * 0.6)).min(1.0)
}

/// The Matsynth solid of a look, if there is one.
fn solid(
    look: Look,
    color: Vec3,
    seed: u32,
    p: Vec3,
    n: Vec3,
    f: &Frame,
    px: f32,
    wear: f32,
) -> Option<Shade> {
    // colour of materials that take no tint is scaled from their usual one
    let (matter, usual) = match look {
        Look::Paint => (Matter::PaintedWood, None),
        Look::Wall | Look::Papered => (Matter::Drywall, None),
        Look::Wood => (Matter::Pine, Some(Vec3::new(0.66, 0.46, 0.25))),
        Look::Varnish => (Matter::Oak, Some(Vec3::new(0.40, 0.235, 0.11))),
        Look::Floorboard => (Matter::Floorboard, None),
        Look::Osb => (Matter::Osb, None),
        Look::Tile => (Matter::Tile, None),
        Look::Stone => (
            if color.element_sum() < 1.2 {
                Matter::Granite
            } else {
                Matter::Quartz
            },
            None,
        ),
        Look::Carpet => (Matter::Carpet, None),
        Look::Fabric => (Matter::Linen, None),
        Look::Leather => (Matter::Leather, None),
        Look::Concrete => (Matter::Concrete, Some(Vec3::new(0.42, 0.41, 0.385))),
        Look::Brick => (Matter::Brick, None),
        Look::Shingle => (Matter::Shingle, None),
        Look::Siding => (Matter::FibreCement, None),
        Look::Insulation => (Matter::Batt, None),
        Look::Porcelain => (Matter::Porcelain, None),
        Look::Steel => (Matter::BrushedSteel, Some(Vec3::splat(0.58))),
        _ => return None,
    };
    let turn = |v: Vec3| {
        if f.turned {
            Vec3::new(v.x, v.z, v.y)
        } else {
            v
        }
    };
    let (q, m) = (turn(p - f.middle), turn(n));
    // the outside of every piece is its good side
    let up = if m.z < 0.0 { -1.0 } else { 1.0 };
    let flip = Vec3::new(1.0, 1.0, up);
    let a = matsynth::solid::look(
        matter,
        &At {
            p: (q * flip).to_array(),
            n: (m * flip).to_array(),
            half: f.half.to_array(),
            seed,
            px: px.max(1e-5),
            tint: (usual.is_none() && look != Look::Floorboard).then(|| color.to_array()),
            wear: wear.min(1.0),
            ..At::default()
        },
    );
    let mut c = Vec3::from(a.albedo) * usual.map_or(Vec3::ONE, |u| color / u);
    if look == Look::Brick {
        // iron turns red clay from orange to plum in the kiln; clay full of lime stays buff
        let pale = ((color.y / color.x.max(1e-3) - 0.5) * 5.0).clamp(0.0, 0.85);
        c = c.lerp(color * (c.element_sum() / color.element_sum()), pale);
    }
    Some(Shade {
        color: c.clamp(Vec3::splat(0.003), Vec3::splat(0.92)),
        roughness: a.rough.clamp(0.04, 1.0),
        normal: turn(Vec3::from(a.normal) * flip),
    })
}
