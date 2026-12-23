// SPDX-License-Identifier: MPL-2.0
//! The street: one brick townhouse, two neighbours and the pavement, all as placed pieces.
//! Y is up, the facades stand on `z = 0` and look towards +z. Walls and roofs are laid in the
//! building tools' `(x, inwards, up)` frame and turned over.

use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_openings::{OpeningHead, WallFrame, opening_outline};
use foreplay_polyamour::brickwork::{self, Hand};
use foreplay_polyamour::building_pieces::*;
use foreplay_polyamour::building_roof::{RoofSurface, sweep_roof};
use foreplay_polyamour::building_trim::*;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

pub mod mat {
    pub const BRICK: u32 = 0;
    pub const MORTAR: u32 = 1;
    pub const SLATE: u32 = 2;
    pub const STONE: u32 = 3;
    pub const JOINERY: u32 = 4;
    pub const DOOR: u32 = 5;
    pub const GLASS: u32 = 6;
    pub const IRON: u32 = 7;
    pub const LEAD: u32 = 8;
    pub const BRASS: u32 = 9;
    pub const CLAY: u32 = 10;
    pub const PAVING: u32 = 11;
    pub const SETT: u32 = 12;
    pub const DARK: u32 = 13;
    pub const TIMBER: u32 = 15;
    pub const RUBBED: u32 = 16;
}

fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn hash(i: u32) -> u32 {
    let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    (h >> 22) ^ h
}
fn rnd(i: u32) -> f64 {
    f64::from(hash(i)) / f64::from(u32::MAX)
}

/// What a run of pieces is for, so that a film can put them up in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    Brick,
    BaseStone,
    Core,
    Plinth,
    Belt,
    Cornice,
    Bracket,
    Dentil,
    Window,
    Door,
    Sill,
    Key,
    Hood,
    GuardRail,
    Surround,
    Bell,
    Steps,
    Area,
    Railing,
    Gutter,
    Pipe,
    Slate,
    Dormer,
    Chimney,
    Pot,
}

#[derive(Default)]
pub struct Scene {
    pub protos: Vec<ScatterPrototype>,
    pub instances: Vec<ScatterInstance>,
    /// Where dirt runs down the front: x from, x to, height, strength.
    pub streaks: Vec<[f32; 4]>,
    /// From this piece on, the pieces belong to this part.
    pub marks: Vec<(usize, Part)>,
    seed: u32,
}

pub fn lod(m: &PieceMesh, min_px: f32) -> ScatterLod {
    ScatterLod {
        vertices: m.vertices.iter().map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.edge }).collect(),
        indices: m.indices.clone(),
        min_px,
    }
}

impl Scene {
    fn mark(&mut self, part: Part) {
        self.marks.push((self.instances.len(), part));
    }
    pub fn proto(&mut self, m: &PieceMesh, material: u32) -> u32 {
        self.protos.push(ScatterPrototype { lods: vec![lod(m, 0.0)], material, two_sided: false });
        (self.protos.len() - 1) as u32
    }
    /// Places a prototype turned by `yaw` and stretched along its own axes.
    pub fn put(&mut self, proto: u32, at: DVec3, yaw: f64, scale: DVec3, a: f32) {
        let (s, c) = yaw.sin_cos();
        self.seed += 1;
        let row = |x: f64, y: f64, z: f64, t: f64| [x as f32, y as f32, z as f32, t as f32];
        self.instances.push(ScatterInstance {
            m: [
                row(c * scale.x, 0.0, s * scale.z, at.x),
                row(0.0, scale.y, 0.0, at.y),
                row(-s * scale.x, 0.0, c * scale.z, at.z),
            ],
            proto,
            seed: hash(self.seed),
            a,
            sat: 0.0,
        });
    }
    pub fn once(&mut self, m: &PieceMesh, material: u32, at: DVec3, a: f32) {
        if !m.indices.is_empty() {
            let p = self.proto(m, material);
            self.put(p, at, 0.0, DVec3::ONE, a);
        }
    }
    pub fn block(&mut self, lo: DVec3, hi: DVec3, bevel: f64, material: u32, a: f32) {
        let c = (lo + hi) * 0.5;
        self.once(&soft_box(lo - c, hi - c, bevel), material, c, a);
    }
    fn parts(&mut self, parts: &TrimParts, at: &[DVec3], a: f32) {
        for (p, m) in parts {
            let id = self.proto(m, match p {
                TrimPart::Joinery => mat::JOINERY,
                TrimPart::DoorLeaf => mat::DOOR,
                TrimPart::Glass => mat::GLASS,
                TrimPart::Brass => mat::BRASS,
                TrimPart::Stone => mat::STONE,
            });
            for q in at {
                self.put(id, *q, 0.0, DVec3::ONE, a);
            }
        }
    }
    /// Takes over laid pieces; `lift` moves them up.
    pub fn pieces(&mut self, set: PieceSet, main: u32, lift: f64, a: f32) {
        let behind = if main == mat::SLATE { mat::DARK } else { mat::MORTAR };
        let set = set.y_up();
        let base = self.protos.len() as u32;
        for s in &set.shapes {
            self.protos.push(ScatterPrototype {
                lods: s.lods.iter().map(|l| lod(&l.mesh, l.min_px)).collect(),
                material: match s.tag {
                    PieceTag::RidgeCap | PieceTag::HipCap => mat::LEAD,
                    PieceTag::Voussoir if main == mat::BRICK => mat::RUBBED,
                    _ => main,
                },
                two_sided: false,
            });
        }
        for i in &set.instances {
            let mut m = i.m;
            m[1][3] += lift as f32;
            self.instances.push(ScatterInstance { m, proto: base + i.shape, seed: i.seed, a, sat: i.rand });
        }
        // in panels, so that a wall can come apart
        for m in cut_to_cells(&set.backing, v3(0.6, 0.45, 0.6)) {
            self.once(&m, behind, v3(0.0, lift, 0.0), a);
        }
    }
}

pub struct House {
    pub x0: f64,
    /// Width in header-and-stretcher modules of 337.5 mm.
    pub modules: u32,
    pub bays: Vec<f64>,
    pub door_bay: usize,
    /// Added to everything above the ground floor.
    pub up: f64,
    /// Colour set.
    pub tint: f32,
    pub seed: u64,
}

const DEPTH: f64 = 23.0 * 0.3375 + 0.215;

impl House {
    pub fn width(&self) -> f64 {
        f64::from(self.modules) * 0.3375 + 0.215
    }
}

fn railing(s: &mut Scene, bar: u32, post: u32, rail: u32, a: DVec3, b: DVec3, step_floor: Option<&dyn Fn(f64) -> f64>) {
    let len = v3(b.x - a.x, 0.0, b.z - a.z).length();
    let n = (len / 0.115).round().max(1.0);
    let yaw = -(b.z - a.z).atan2(b.x - a.x);
    let h = 1.02;
    // rails come in lengths under two metres, joined at posts
    let runs = (len / 2.0).ceil().max(1.0) as usize;
    let joints: Vec<usize> = (0..=runs).map(|k| (n * k as f64 / runs as f64).round() as usize).collect();
    for i in 0..=n as usize {
        let t = i as f64 / n;
        let p = a.lerp(b, t);
        let end = joints.contains(&i);
        let foot = step_floor.map_or(p.y, |f| f(p.z));
        // bars reach the ground under a sloping rail
        s.put(if end { post } else { bar }, v3(p.x, foot, p.z), yaw, v3(1.0, (p.y + h - foot) / h, 1.0), 0.0);
    }
    for y in [0.94, 0.12] {
        if y < 0.5 && step_floor.is_some() {
            continue;
        }
        // short lengths follow the slope
        let k = if (a.y - b.y).abs() > 0.01 { 24 } else { 1 };
        if k == 1 {
            for j in joints.windows(2) {
                let (p, q) = (j[0] as f64 / n, j[1] as f64 / n);
                s.put(rail, a.lerp(b, (p + q) * 0.5) + DVec3::Y * y, yaw, v3(len * (q - p), 1.0, 1.0), 0.0);
            }
        } else {
            let m = tube(&[a + DVec3::Y * (y + 0.02), b + DVec3::Y * (y + 0.02)], 0.02, 10);
            s.once(&m, mat::IRON, DVec3::ZERO, 0.0);
        }
    }
}

pub struct Shared {
    bar: u32,
    post: u32,
    rail: u32,
    pot: [u32; 2],
    strap: u32,
    dentil: u32,
    bracket: u32,
}

impl Shared {
    pub fn new(s: &mut Scene) -> Self {
        let spear = |r: f64, h: f64, k: f64| {
            let mut m = soft_box(v3(-r, 0.0, -r), v3(r, h - 0.02, r), 0.003);
            let head = [v2(0.0, 0.0), v2(0.013, 0.0), v2(0.017, 0.012), v2(0.009, 0.022), v2(0.011, 0.035), v2(0.021, 0.06), v2(0.014, 0.095), v2(0.0, 0.15)].map(|p| p * k);
            join(&mut m, &lathe(&head, v3(0.0, h - 0.03, 0.0), 10));
            m
        };
        let bar = spear(0.009, 1.02, 1.0);
        let mut post = soft_box(v3(-0.024, 0.0, -0.024), v3(0.024, 1.0, 0.024), 0.004);
        let urn = [v2(0.0, 0.0), v2(0.034, 0.0), v2(0.034, 0.015), v2(0.016, 0.03), v2(0.018, 0.045), v2(0.04, 0.075), v2(0.046, 0.10), v2(0.036, 0.125), v2(0.018, 0.14), v2(0.022, 0.15), v2(0.010, 0.175), v2(0.0, 0.20)];
        join(&mut post, &lathe(&urn, v3(0.0, 1.0, 0.0), 16));
        let rail = soft_box(v3(-0.5, -0.006, -0.021), v3(0.5, 0.006, 0.021), 0.002);
        let pot_a = [v2(0.0, 0.0), v2(0.16, 0.0), v2(0.165, 0.05), v2(0.135, 0.08), v2(0.12, 0.45), v2(0.125, 0.47), v2(0.15, 0.49), v2(0.15, 0.55), v2(0.125, 0.57), v2(0.12, 0.60), v2(0.10, 0.60), v2(0.095, 0.40), v2(0.0, 0.40)];
        let pot_b = [v2(0.0, 0.0), v2(0.15, 0.0), v2(0.15, 0.06), v2(0.115, 0.11), v2(0.105, 0.62), v2(0.13, 0.66), v2(0.14, 0.70), v2(0.135, 0.74), v2(0.11, 0.75), v2(0.092, 0.74), v2(0.09, 0.5), v2(0.0, 0.5)];
        let arc: Vec<DVec3> = (0..=10).map(|i| { let a = std::f64::consts::PI * (0.95 + 1.1 * f64::from(i) / 10.0); v3(0.0, 0.077 * a.sin(), 0.077 * a.cos()) }).collect();
        let mut strap = tube(&arc, 0.007, 6);
        join(&mut strap, &soft_box(v3(-0.012, -0.10, -0.092), v3(0.012, 0.02, -0.076), 0.003));
        join(&mut strap, &tube(&[v3(0.0, -0.095, -0.085), v3(0.0, -0.077, 0.0)], 0.007, 6));
        Self {
            bar: s.proto(&bar, mat::IRON),
            post: s.proto(&post, mat::IRON),
            rail: s.proto(&rail, mat::IRON),
            pot: [s.proto(&lathe(&pot_a, DVec3::ZERO, 24), mat::CLAY), s.proto(&lathe(&pot_b, DVec3::ZERO, 24), mat::CLAY)],
            strap: s.proto(&strap, mat::IRON),
            dentil: s.proto(&soft_box(v3(-0.036, 0.0, 0.0), v3(0.036, 0.095, 0.055), 0.004), mat::STONE),
            bracket: s.proto(&scroll_bracket(0.11, 0.40, 0.235), mat::STONE),
        }
    }
}

fn stack(s: &mut Scene, sh: &Shared, x: f64, z: f64, y0: f64, courses: u32, tint: f32, seed: u64) -> Result<(), PieceError> {
    let (w, d) = (2.0 * 0.3375 + 0.215, 4.0 * 0.3375 + 0.215);
    let ring = |s: &mut Scene, grow: f64, y: f64, n: u32, seed: u64| -> Result<(), PieceError> {
        let (w, d, x, yb) = (w + 2.0 * grow, d + 2.0 * grow, x - grow, -z - grow);
        let h = f64::from(n) * 0.075;
        for (k, (o, along, inward, len, own)) in [
            (v2(x, yb), DVec2::X, DVec2::Y, w, true),
            (v2(x + w, yb), DVec2::Y, -DVec2::X, d, false),
            (v2(x, yb + d), -DVec2::Y, DVec2::X, d, false),
            (v2(x + w, yb + d), -DVec2::X, -DVec2::Y, w, true),
        ]
        .into_iter()
        .enumerate()
        {
            let spec = WallCoverSpec { ends: [WallEnd::Corner { own_even: own }; 2], heads: HeadCourse::None, wobble: 1.3, ..WallCoverSpec::brick(BrickBond::Flemish) };
            let f = WallFrame { origin: o, along, inward };
            let out = [v2(0.0, 0.0), v2(len, 0.0), v2(len, h), v2(0.0, h)];
            s.pieces(lay_wall(&f, &out, &[], &spec, seed + k as u64)?, mat::BRICK, y, tint);
        }
        // the inside, and a lid of mortar
        s.block(v3(x + 0.03, y + 0.002, z + grow - d + 0.03), v3(x + w - 0.03, y + h - 0.004, z + grow - 0.03), 0.002, mat::MORTAR, tint);
        Ok(())
    };
    let h = f64::from(courses) * 0.075;
    ring(s, 0.0, y0, courses, seed)?;
    ring(s, 0.028, y0 + h - 0.6, 1, seed + 10)?;
    ring(s, 0.028, y0 + h, 1, seed + 20)?;
    ring(s, 0.056, y0 + h + 0.075, 3, seed + 30)?;
    let top = y0 + h + 0.3;
    s.mark(Part::Pot);
    s.block(v3(x - 0.09, top, z - d - 0.09), v3(x + w + 0.09, top + 0.075, z + 0.09), 0.012, mat::STONE, tint);
    for i in 0..4 {
        let k = rnd(seed as u32 + i);
        s.put(sh.pot[(i % 2) as usize], v3(x + w * 0.5, top + 0.06, z - 0.22 - 0.375 * f64::from(i)), k * 6.0, v3(1.0, 0.95 + 0.15 * k, 1.0), k as f32);
    }
    Ok(())
}

fn roof_point(r: &RoofSurface, f: usize, x: f64, h: f64) -> DVec3 {
    let (n, o) = (r.normal(f), r.points[r.faces[f].ring[0] as usize]);
    v3(x, o.y - (n.z * (h - o.z) + n.x * (x - o.x)) / n.y, h)
}

pub fn build(s: &mut Scene, sh: &Shared, c: &House) -> Result<(), Box<dyn std::error::Error>> {
    let (w, x0, t) = (c.width(), c.x0, c.tint);
    let g = 0.9; // ground floor
    let first = 4.8 + c.up;
    let second = 8.025 + c.up;
    let top = 10.725 + c.up;
    let seg = OpeningHead::Segmental { rise: 0.16 };
    let door = c.bays[c.door_bay];
    let ground: Vec<f64> = c.bays.iter().enumerate().filter(|b| b.0 != c.door_bay).map(|b| *b.1).collect();

    // ---- walls ----
    let mut holes = vec![opening_outline(door, g, 1.25, 3.0, OpeningHead::Round, 20)];
    holes.extend(ground.iter().map(|&u| opening_outline(u, 1.65, 1.1, 2.1, seg, 16)));
    holes.extend(c.bays.iter().map(|&u| opening_outline(u, first, 1.1, 2.1, OpeningHead::Flat, 2)));
    holes.extend(c.bays.iter().map(|&u| opening_outline(u, second, 1.1, 1.5, OpeningHead::Flat, 2)));
    let box_ = |len: f64, a: f64, b: f64| [v2(0.0, a), v2(len, a), v2(len, b), v2(0.0, b)];
    let sides = [
        (v2(x0, 0.0), DVec2::X, DVec2::Y, w, true),
        (v2(x0 + w, 0.0), DVec2::Y, -DVec2::X, DEPTH, false),
        (v2(x0, DEPTH), -DVec2::Y, DVec2::X, DEPTH, false),
    ];
    for (k, (origin, along, inward, len, own)) in sides.into_iter().enumerate() {
        let f = WallFrame { origin, along, inward };
        let spec = WallCoverSpec { ends: [WallEnd::Corner { own_even: own }; 2], ..WallCoverSpec::brick(BrickBond::Flemish) };
        let hand = Hand::new(0.8, 1851);
        let set = brickwork::lay(&f, &box_(len, g, top - 0.075), if k == 0 { &holes } else { &[] }, &spec, &hand, 0.09, c.seed + k as u64)?.bricks;
        s.mark(Part::Brick);
        s.pieces(set, mat::BRICK, 0.0, t);
        // stone blocks below the ground floor
        let out = 0.045;
        let f = WallFrame { origin: origin - along * out - inward * out, ..f };
        let stone = WallCoverSpec {
            cover: WallCover::Brick { bond: BrickBond::Running, length: 0.612, height: 0.292, depth: 0.14, joint: 0.008, recess: 0.012 },
            heads: HeadCourse::FlatArch,
            ends: [WallEnd::Corner { own_even: own }; 2],
            course_origin: 0.0,
            wobble: 0.5,
        };
        let base: Vec<Vec<DVec2>> = ground.iter().map(|&u| opening_outline(u + out, -1.5, 1.0, 1.2, OpeningHead::Flat, 2)).collect();
        let set = lay_wall(&f, &box_(len + 2.0 * out, -2.4, 0.8), if k == 0 { &base } else { &[] }, &stone, c.seed + 50 + k as u64)?;
        s.mark(Part::BaseStone);
        s.pieces(set, mat::STONE, 0.0, t + 0.5);
    }
    // what the walls enclose; keeps light out
    s.mark(Part::Core);
    s.block(v3(x0 + 0.12, -2.4, -DEPTH + 0.05), v3(x0 + w - 0.12, top, -0.34), 0.01, mat::DARK, 0.0);

    let round = [v3(x0, 0.0, -DEPTH), v3(x0, 0.0, 0.0), v3(x0 + w, 0.0, 0.0), v3(x0 + w, 0.0, -DEPTH)];
    // each course is laid in stones, with one turning every corner
    let band = |s: &mut Scene, p: &[DVec2], y: f64| {
        for stone in stone_paths(&round, 0.9, 0.003) {
            s.once(&sweep(p, &stone, DVec3::Y, false), mat::STONE, v3(0.0, y, 0.0), t);
        }
    };
    // plinth top, belt with drip, cornice
    s.mark(Part::Plinth);
    band(s, &[v2(-0.05, 0.0), v2(0.052, 0.0), v2(0.075, 0.012), v2(0.075, 0.05), v2(0.055, 0.062), v2(0.045, 0.08), v2(0.02, 0.098), v2(-0.05, 0.104)], 0.8);
    let belt = [v2(-0.05, 0.0), v2(0.03, 0.0), v2(0.035, 0.03), v2(0.05, 0.045), v2(0.05, 0.085), v2(0.075, 0.095), v2(0.09, 0.11), v2(0.09, 0.145), v2(0.08, 0.15), v2(-0.05, 0.165)];
    s.mark(Part::Belt);
    band(s, &belt, 4.2 + c.up);
    let (ch, cout) = (0.78, 0.33);
    let cy = top - ch;
    s.mark(Part::Cornice);
    band(s, &cornice_profile(cout, ch), cy);
    s.streaks.push([(x0 - 0.1) as f32, (x0 + w + 0.1) as f32, (4.2 + c.up) as f32, 0.5]);
    s.streaks.push([(x0 - 0.1) as f32, (x0 + w + 0.1) as f32, cy as f32, 0.6]);
    s.mark(Part::Bracket);
    let n = ((w + 0.05) / 0.62).round();
    for i in 0..=n as usize {
        let u = 0.09 + (w - 0.18) * i as f64 / n;
        s.put(sh.bracket, v3(x0 + u, cy + 0.70 * ch - 0.41, 0.022), 0.0, DVec3::ONE, t);
    }
    s.mark(Part::Dentil);
    let nd = (w / 0.128).round();
    for i in 0..nd as usize {
        s.put(sh.dentil, v3(x0 + w * (i as f64 + 0.5) / nd, cy + 0.515 * ch, 0.058), 0.0, DVec3::ONE, t);
    }
    s.mark(Part::Bracket);
    for side in [-1.0, 1.0] {
        let x = if side < 0.0 { x0 } else { x0 + w };
        for i in 0..13 {
            s.put(sh.bracket, v3(x + side * 0.022, cy + 0.70 * ch - 0.41, -0.09 - 0.62 * f64::from(i)), side * std::f64::consts::FRAC_PI_2, DVec3::ONE, t);
        }
    }

    // ---- windows and door ----
    let r = -0.1; // frames sit a brick depth behind the wall face
    let at = |xs: &[f64], y: f64| -> Vec<DVec3> { xs.iter().map(|&u| v3(x0 + u, y, 0.0)).collect() };
    s.mark(Part::Window);
    s.parts(&sash_window(1.1, 2.1, seg, [3, 2], r), &at(&ground, 1.65), t);
    s.parts(&sash_window(1.1, 2.1, OpeningHead::Flat, [3, 2], r), &at(&c.bays, first), t);
    s.parts(&sash_window(1.1, 1.5, OpeningHead::Flat, [3, 2], r), &at(&c.bays, second), t);
    s.parts(&sash_window(1.0, 1.2, OpeningHead::Flat, [3, 1], r + 0.04), &at(&ground, -1.5), t);
    s.mark(Part::Door);
    s.parts(&panel_door(1.25, 3.0, OpeningHead::Round, 2.12, r - 0.03), &[v3(x0 + door, g, 0.0)], t);
    let sill = s.proto(&window_sill(1.32, 0.11, 0.075, 0.12), mat::STONE);
    let key = s.proto(&plate(&[v2(-0.062, 0.0), v2(0.062, 0.0), v2(0.098, 0.275), v2(-0.098, 0.275)], -0.03, 0.038, 0.008), mat::STONE);
    for (y, xs, h) in [(1.65, &ground, 2.1), (first, &c.bays, 2.1), (second, &c.bays, 1.5)] {
        for &u in xs {
            s.mark(Part::Sill);
            s.put(sill, v3(x0 + u, y - 0.105, 0.0), 0.0, DVec3::ONE, t);
            s.mark(Part::Key);
            s.put(key, v3(x0 + u, y + h - 0.012, 0.0), 0.0, DVec3::ONE, t);
            s.streaks.push([(x0 + u - 0.66) as f32, (x0 + u + 0.66) as f32, (y - 0.1) as f32, 1.0]);
        }
    }
    s.mark(Part::Key);
    s.put(key, v3(x0 + door, g + 2.985, 0.0), 0.0, v3(1.25, 1.05, 1.3), t);
    // hoods over the first floor
    let hood = [v2(-0.03, 0.0), v2(0.03, 0.0), v2(0.035, 0.05), v2(0.06, 0.06), v2(0.075, 0.075), v2(0.16, 0.075), v2(0.165, 0.12), v2(0.185, 0.135), v2(0.205, 0.17), v2(0.205, 0.185), v2(-0.03, 0.225)];
    let hood = {
        let m = sweep(&hood, &[v3(-0.80, 0.0, -0.02), v3(-0.80, 0.0, 0.0), v3(0.80, 0.0, 0.0), v3(0.80, 0.0, -0.02)], DVec3::Y, false);
        s.proto(&m, mat::STONE)
    };
    let console = s.proto(&scroll_bracket(0.095, 0.34, 0.15), mat::STONE);
    for &u in &c.bays {
        let y = first + 2.1 + 0.285;
        s.mark(Part::Hood);
        s.put(hood, v3(x0 + u, y, 0.0), 0.0, DVec3::ONE, t);
        for e in [-0.74, 0.74] {
            s.put(console, v3(x0 + u + e, y - 0.265, 0.0), 0.0, DVec3::ONE, t);
        }
        s.mark(Part::GuardRail);
        // guard rail across the foot of the tall windows
        let y = first + 0.01;
        for (yy, r) in [(0.36, 0.011), (0.05, 0.009), (0.29, 0.007)] {
            s.once(&tube(&[v3(-0.56, 0.0, 0.0), v3(-0.56, 0.0, 0.05), v3(0.56, 0.0, 0.05), v3(0.56, 0.0, 0.0)], r, 8), mat::IRON, v3(x0 + u, y + yy, 0.0), 0.0);
        }
        for i in 0..11 {
            let x = -0.5 + 0.1 * f64::from(i);
            s.once(&tube(&[v3(x, 0.05, 0.05), v3(x, 0.36, 0.05)], 0.006, 6), mat::IRON, v3(x0 + u, y, 0.0), 0.0);
        }
        for i in 0..10 {
            let x = -0.45 + 0.1 * f64::from(i);
            let ring: Vec<DVec3> = (0..=12).map(|k| { let a = f64::from(k) * std::f64::consts::TAU / 12.0; v3(x + 0.03 * a.cos(), 0.325 + 0.03 * a.sin(), 0.05) }).collect();
            s.once(&tube(&ring, 0.004, 5), mat::IRON, v3(x0 + u, y, 0.0), 0.0);
        }
    }
    s.mark(Part::Surround);
    // impost stones where the door arch springs, and a stone surround up to them
    for e in [-1.0, 1.0] {
        let x = x0 + door + e * 0.71;
        s.block(v3(x - 0.095, g + 2.29, -0.05), v3(x + 0.095, g + 2.40, 0.055), 0.01, mat::STONE, t);
        s.block(v3(x - 0.09, g + 0.18, -0.09), v3(x + 0.075, g + 2.29, 0.03), 0.008, mat::STONE, t);
        s.block(v3(x - 0.09, g + 0.004, -0.05), v3(x + 0.09, g + 0.18, 0.05), 0.01, mat::STONE, t);
    }
    // bell pull and number plate
    s.mark(Part::Bell);
    s.block(v3(x0 + door + 0.86, g + 1.25, 0.0), v3(x0 + door + 0.93, g + 1.40, 0.012), 0.004, mat::BRASS, t);

    // ---- steps, area, railings ----
    let (half, front) = (0.90, 1.45);
    let step = |z: f64| -> f64 {
        let k = ((z - 0.55) / 0.3).ceil().clamp(0.0, 4.0);
        0.9 - 0.18 * k
    };
    s.mark(Part::Steps);
    for k in 0..5 {
        let z = 0.55 + 0.3 * f64::from(k);
        let y = 0.9 - 0.18 * f64::from(k);
        let ext = 0.012 * f64::from(k);
        s.block(v3(x0 + door - half - ext, y - 0.055, if k == 0 { -0.06 } else { z - 0.34 }), v3(x0 + door + half + ext, y, z + 0.02), 0.012, mat::STONE, 5.0);
        s.block(v3(x0 + door - half + 0.01 - ext, if k == 4 { -0.05 } else { y - 0.19 }, -0.06), v3(x0 + door + half - 0.01 + ext, y - 0.05, z), 0.004, mat::STONE, 5.0);
    }
    s.block(v3(x0 + door - half + 0.02, -2.4, 0.04), v3(x0 + door + half - 0.02, 0.0, front + 0.1), 0.004, mat::STONE, t);
    s.mark(Part::Area);
    s.block(v3(x0, -2.5, 0.0), v3(x0 + w, -2.4, front + 0.2), 0.004, mat::PAVING, 0.0);
    for (a, b) in [(x0, x0 + door - half - 0.03), (x0 + door + half + 0.03, x0 + w)] {
        s.mark(Part::Area);
        s.block(v3(a, -0.10, front - 0.14), v3(b, 0.075, front + 0.15), 0.014, mat::STONE, 5.0);
        s.block(v3(a, -2.4, front - 0.10), v3(b, -0.10, front + 0.15), 0.004, mat::STONE, t);
        let (inner, outer) = if a > x0 + door { (a, b - 0.05) } else { (b, a + 0.05) };
        s.mark(Part::Railing);
        railing(s, sh.bar, sh.post, sh.rail, v3(inner, 0.075, front), v3(outer, 0.075, front), None);
        s.mark(Part::Area);
        s.block(v3(outer - 0.13, -0.10, 0.0), v3(outer + 0.13, 0.075, front), 0.012, mat::STONE, 5.0);
        s.mark(Part::Railing);
        railing(s, sh.bar, sh.post, sh.rail, v3(outer, 0.075, front - 0.06), v3(outer, 0.075, 0.12), None);
    }
    s.mark(Part::Railing);
    for e in [-1.0, 1.0] {
        let x = x0 + door + e * (half - 0.05);
        railing(s, sh.bar, sh.post, sh.rail, v3(x, 0.20, 1.66), v3(x, 0.9, 0.50), Some(&step));
        railing(s, sh.bar, sh.post, sh.rail, v3(x, 0.9, 0.50), v3(x, 0.9, 0.12), None);
    }

    // ---- gutter and downpipe ----
    s.mark(Part::Gutter);
    let ge = cout + 0.075;
    let gut = [v3(x0 - ge, 0.0, -DEPTH), v3(x0 - ge, 0.0, ge), v3(x0 + w + ge, 0.0, ge), v3(x0 + w + ge, 0.0, -DEPTH)];
    for length in stone_paths(&gut, 1.8, 0.0) {
        s.once(&sweep(&gutter_profile(0.07), &length, DVec3::Y, false), mat::IRON, v3(0.0, top - 0.015, 0.0), 1.0);
    }
    let ns = ((w + 0.5) / 0.75).round();
    for i in 0..=ns as usize {
        s.put(sh.strap, v3(x0 - 0.2 + (w + 0.4) * i as f64 / ns, top - 0.015, ge), 0.0, DVec3::ONE, 1.0);
    }
    s.mark(Part::Pipe);
    let px = x0 + w - 0.22;
    let bend = |a: DVec3, b: DVec3, c: DVec3, r: f64| -> Vec<DVec3> {
        let (p, q) = (b + (a - b).normalize_or_zero() * r, b + (c - b).normalize_or_zero() * r);
        (0..=6).map(|i| { let t = f64::from(i) / 6.0; p.lerp(b, t).lerp(b.lerp(q, t), t) }).collect()
    };
    let (g0, g1, g2, g3) = (v3(px, top - 0.07, ge), v3(px, cy - 0.02, ge), v3(px, cy - 0.42, 0.125), v3(px, -2.3, 0.125));
    let mut path = vec![g0];
    path.extend(bend(g0, g1, g2, 0.09));
    path.extend(bend(g1, g2, g3, 0.09));
    // the swan neck, then a length down to each collar
    let mut y = cy - 0.62;
    path.push(v3(px, y + 0.05, 0.125));
    s.once(&tube(&path, 0.038, 16), mat::IRON, DVec3::ZERO, 1.0);
    while y > 0.3 {
        let foot = if y - 1.83 > 0.3 { y - 1.78 } else { g3.y };
        s.once(&tube(&[v3(px, y + 0.05, 0.125), v3(px, foot, 0.125)], 0.038, 16), mat::IRON, DVec3::ZERO, 1.0);
        s.once(&tube(&[v3(0.0, 0.0, 0.0), v3(0.0, 0.10, 0.0)], 0.047, 16), mat::IRON, v3(px, y, 0.125), 1.0);
        s.block(v3(px - 0.085, y + 0.03, 0.0), v3(px + 0.085, y + 0.07, 0.10), 0.006, mat::IRON, 1.0);
        y -= 1.83;
    }
    s.streaks.push([(px - 0.1) as f32, (px + 0.1) as f32, (cy - 0.5) as f32, 1.3]);

    // ---- roof ----
    let e = cout;
    let plan = vec![v2(x0 - e, -e), v2(x0 + w + e, -e), v2(x0 + w + e, DEPTH + e), v2(x0 - e, DEPTH + e)];
    let roof = sweep_roof(&[plan], &[(vec![vec![70.0; 4]], 2.5), (vec![vec![27.0; 4]], 20.0)])?;
    let front_face = (0..roof.faces.len()).find(|&f| roof.faces[f].slope_deg > 60.0 && roof.normal(f).y < -0.5).ok_or("no front slope")?;
    let mut spec = RoofCoverSpec {
        bands: vec![(4, 7, TailShape::Round), (8, 9, TailShape::Point)],
        eave_overhang: 0.05,
        thickness: 0.009,
        cap_wing: 0.10,
        slipped: 0.012,
        ..RoofCoverSpec::new(RoofCoverKind::Slate)
    };
    let dh = 0.42;
    for &u in &c.bays {
        let q = |dx: f64, h: f64| roof_point(&roof, front_face, x0 + u + dx, h);
        spec.holes.push((front_face, vec![q(-0.57, dh), q(0.57, dh), q(0.57, 2.02), q(0.0, 2.24), q(-0.57, 2.02)]));
    }
    s.mark(Part::Slate);
    s.pieces(cover_roof(&roof, &spec, c.seed + 9)?, mat::SLATE, top, t);

    // ---- dormers ----
    s.mark(Part::Dormer);
    let zf = 0.185;
    let dy = top + dh;
    s.parts(&sash_window(0.86, 1.25, OpeningHead::Flat, [2, 2], -0.05), &c.bays.iter().map(|&u| v3(x0 + u, dy + 0.075, zf)).collect::<Vec<_>>(), t);
    for &u in &c.bays {
        let o = v3(x0 + u, dy, zf);
        for e in [-1.0, 1.0] {
            let bx = |s: &mut Scene, a: [f64; 3], b: [f64; 3], bev: f64, m: u32| {
                let (p, q) = (v3(a[0] * e, a[1], a[2]), v3(b[0] * e, b[1], b[2]));
                s.block(o + p.min(q), o + p.max(q), bev, m, t);
            };
            bx(s, [0.43, 0.0, -0.2], [0.565, 1.36, 0.0], 0.008, mat::JOINERY);
            bx(s, [0.445, 0.06, -0.05], [0.55, 0.20, 0.018], 0.006, mat::JOINERY);
            bx(s, [0.465, 0.24, -0.05], [0.53, 1.22, 0.012], 0.006, mat::JOINERY);
            bx(s, [0.43, 0.0, -0.85], [0.555, 1.42, -0.18], 0.006, mat::LEAD);
        }
        s.once(&window_sill(1.24, 0.08, 0.07, 0.12), mat::JOINERY, o + v3(0.0, -0.01, 0.0), t);
        // lead apron lapped over the slates
        s.once(&sweep(&[v2(-0.06, 0.0), v2(0.02, -0.02), v2(0.118, -0.235), v2(0.124, -0.233), v2(0.045, 0.01), v2(-0.06, 0.02)], &[v3(-0.66, 0.0, 0.0), v3(0.66, 0.0, 0.0)], DVec3::Y, false), mat::LEAD, o + v3(0.0, 0.0, -0.005), t);
        s.block(o + v3(-0.565, 1.30, -0.2), o + v3(0.565, 1.45, 0.004), 0.004, mat::JOINERY, t);
        let trim = [v2(0.0, 0.0), v2(0.02, 0.0), v2(0.03, 0.02), v2(0.06, 0.03), v2(0.062, 0.05), v2(0.085, 0.075), v2(0.085, 0.085), v2(0.0, 0.09)];
        s.once(&sweep(&trim, &[v3(-0.565, 0.0, -0.3), v3(-0.565, 0.0, 0.0), v3(0.565, 0.0, 0.0), v3(0.565, 0.0, -0.3)], DVec3::Y, false), mat::JOINERY, o + v3(0.0, 1.37, 0.0), t);
        let gable = [v2(-0.60, 0.0), v2(0.60, 0.0), v2(0.0, 0.27)];
        s.once(&plate(&gable, -0.3, 0.012, 0.002), mat::JOINERY, o + v3(0.0, 1.455, 0.0), t);
        // raking cornice and the lead roof
        let raking: Vec<DVec2> = trim.iter().rev().map(|p| v2(p.y, p.x)).collect();
        s.once(&sweep(&raking, &[v3(0.67, 1.43, 0.0), v3(0.0, 1.735, 0.0), v3(-0.67, 1.43, 0.0)], DVec3::Z, false), mat::JOINERY, o, t);
        let hood = [v2(-0.70, 0.0), v2(-0.67, 0.0), v2(0.0, 0.305), v2(0.67, 0.0), v2(0.70, 0.0), v2(0.70, 0.022), v2(0.0, 0.342), v2(-0.70, 0.022)];
        s.once(&plate(&hood, -1.0, 0.095, 0.004), mat::LEAD, o + v3(0.0, 1.521, 0.0), t);
        s.once(&tube(&[v3(0.0, 1.862, -0.95), v3(0.0, 1.862, 0.10)], 0.022, 10), mat::LEAD, o, t);
    }

    // ---- chimneys ----
    s.mark(Part::Chimney);
    stack(s, sh, x0 + 0.42, -2.1, top + 1.3, 46, t, c.seed + 100)?;
    s.mark(Part::Chimney);
    stack(s, sh, x0 + w - 0.42 - 0.89, -3.1, top + 1.3, 46, t, c.seed + 200)?;
    Ok(())
}

/// Pavement, kerb, road and what stands between the houses.
pub fn ground(s: &mut Scene, gaps: &[(f64, f64)], from: f64, to: f64) -> Result<(), PieceError> {
    let slabs: Vec<u32> = (0..6)
        .map(|i| {
            let b = 0.006 + 0.004 * rnd(i + 900);
            s.proto(&soft_box(v3(-0.5, -0.08, -0.5), v3(0.5, 0.0, 0.5), b), mat::PAVING)
        })
        .collect();
    let mut k = 1000u32;
    let mut next = || { k += 1; rnd(k) };
    for row in 0..5 {
        let (z0, d) = (1.6 + 0.545 * f64::from(row), 0.545);
        let mut x = from - next();
        while x < to {
            let l = 0.5 + 0.55 * next();
            let id = slabs[(next() * 5.99) as usize];
            let y = (next() - 0.5) * 0.007;
            s.put(id, v3(x + l * 0.5, y, z0 + d * 0.5), 0.0, v3(l - 0.009, 1.0, d - 0.009), next() as f32);
            x += l;
        }
    }
    s.block(v3(from, -0.3, 1.5), v3(to, -0.022, 4.4), 0.001, mat::MORTAR, 9.0);
    let kerb = s.proto(&soft_box(v3(-0.5, -0.3, -0.075), v3(0.5, 0.0, 0.075), 0.018), mat::STONE);
    let mut x = from;
    while x < to {
        let l = 0.8 + 0.25 * next();
        s.put(kerb, v3(x + l * 0.5, 0.004 * next(), 4.41), 0.0, v3(l - 0.008, 1.0, 1.0), 6.0);
        x += l;
    }
    let setts: Vec<u32> = (0..8)
        .map(|i| {
            let j = |k: u32| (rnd(i * 7 + k) - 0.5) * 0.012;
            s.proto(&soft_box(v3(-0.095 + j(1), -0.1, -0.048 + j(2) * 0.6), v3(0.095 + j(3), 0.0, 0.048 + j(4) * 0.6), 0.013), mat::SETT)
        })
        .collect();
    let mut row = 0;
    let mut z = 4.55f64;
    while z < 13.5 {
        let mut x = from.max(-7.0) - if row % 2 == 0 { 0.1 } else { 0.0 };
        while x < to.min(15.0) {
            let camber = 0.05 * (1.0 - ((z - 9.0) / 4.6).powi(2));
            let y = -0.14 + camber + (next() - 0.5) * 0.010;
            s.put(setts[(next() * 7.99) as usize], v3(x, y, z), (next() - 0.5) * 0.05, v3(0.96 + 0.06 * next(), 1.0, 0.97 + 0.05 * next()), next() as f32);
            x += 0.205;
        }
        z += 0.108;
        row += 1;
    }
    s.block(v3(from, -0.4, 4.4), v3(to, -0.155, 30.0), 0.001, mat::MORTAR, 9.0);
    // a dark hedge at the back closes the view between the houses
    s.block(v3(from, -0.2, -14.0), v3(to, 5.2, -12.5), 0.2, mat::DARK, 0.0);
    for &(a, b) in gaps {
        // a boarded gate between brick piers, set back
        let f = WallFrame { origin: v2(a, 1.6), along: DVec2::X, inward: DVec2::Y };
        let w = b - a;
        let hole = [v2(w * 0.5 - 0.42, 0.0), v2(w * 0.5 + 0.42, 0.0), v2(w * 0.5 + 0.42, 2.1), v2(w * 0.5 - 0.42, 2.1)];
        let spec = WallCoverSpec { heads: HeadCourse::Soldier, ..WallCoverSpec::brick(BrickBond::English) };
        s.pieces(lay_wall(&f, &[v2(0.0, 0.0), v2(w, 0.0), v2(w, 2.7), v2(0.0, 2.7)], &[hole.to_vec()], &spec, 77)?, mat::BRICK, 0.0, 1.0);
        s.block(v3(a, 2.7, -1.85), v3(b, 2.78, -1.55), 0.015, mat::STONE, 5.0);
        for i in 0..7 {
            let x = a + w * 0.5 - 0.42 + 0.12 * f64::from(i);
            s.block(v3(x + 0.002, 0.03, -1.74), v3(x + 0.118, 2.08, -1.71), 0.004, mat::TIMBER, 0.0);
        }
        s.block(v3(a, -0.2, -9.0), v3(b, -0.004, 1.6), 0.004, mat::PAVING, 0.4);
    }
    Ok(())
}

impl Scene {
    /// Takes over a finished model. `material` gives each stuff its number in the shader. Nothing
    /// is drawn ruler-straight; `FLAT=1` shows the bare drawing, to compare.
    #[allow(dead_code)]
    pub fn model(&mut self, model: &foreplay_polyamour::building_model::BuildingModel, material: impl Fn(foreplay_polyamour::building_model::Stuff) -> u32) {
        let bent = if std::env::var_os("FLAT").is_some() { std::borrow::Cow::Borrowed(model) } else { model.in_the_world() };
        let model = bent.as_ref();
        let base = self.protos.len() as u32;
        for s in &model.shapes {
            self.protos.push(ScatterPrototype {
                lods: s.lods.iter().map(|l| lod(&l.mesh, l.min_px)).collect(),
                material: material(s.stuff),
                two_sided: false,
            });
        }
        for p in &model.pieces {
            self.instances.push(ScatterInstance { m: p.m, proto: base + p.shape, seed: p.seed, a: p.tint, sat: 0.0 });
        }
    }
}
