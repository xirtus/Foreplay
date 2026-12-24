// SPDX-License-Identifier: MPL-2.0
//! Flora's trees. Every dial is one of the numbers a tree grows from, so the tree changes the way
//! a real one would and does not stretch.

use super::{Stock, card, chance, mix, painted, shade, thin};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_bouquet::{Family, Grown, Habits, Lod, Matter, Part, Setting, Settings, Shelf, Skin, Vertex, grain};
use foreplay_flora::grow::{LEVELS, TreeModel, grow};
use foreplay_flora::species::{self, Form, LeafShape, Species};

struct Sort {
    of: Species,
    id: &'static str,
    name: &'static str,
    words: &'static str,
}

const SORTS: [Sort; 10] = [
    Sort { of: species::OAK, id: "oak", name: "Oak", words: "broadleaf forest park" },
    Sort { of: species::BEECH, id: "beech", name: "Beech", words: "broadleaf forest" },
    Sort { of: species::BIRCH, id: "birch", name: "Birch", words: "broadleaf white weeping" },
    Sort { of: species::MAPLE, id: "maple", name: "Maple", words: "broadleaf red autumn" },
    Sort { of: species::SPRUCE, id: "spruce", name: "Spruce", words: "conifer christmas needle" },
    Sort { of: species::PINE, id: "pine", name: "Pine", words: "conifer needle" },
    Sort { of: species::FIR, id: "fir", name: "Fir", words: "conifer needle christmas" },
    Sort { of: species::DOUGLAS, id: "douglas_fir", name: "Douglas fir", words: "conifer needle tall" },
    Sort { of: species::REDWOOD, id: "redwood", name: "Redwood", words: "conifer giant sequoia tall" },
    Sort { of: species::HAZEL, id: "hazel", name: "Hazel bush", words: "shrub hedge" },
];

const SEASONS: &[(&str, &str)] = &[("spring", "Spring"), ("summer", "Summer"), ("autumn", "Autumn"), ("winter", "Bare")];

fn settings(sp: &Species) -> Vec<Setting> {
    let tall = (sp.height.0 + sp.height.1) * 0.5;
    let mut all = vec![
        Setting::dial("height", "Height", "how tall it grows", [(tall * 0.2).max(1.0).round(), (tall * 1.7).round()], tall, "m").front(),
        Setting::dial("wide", "Width", "how wide the crown gets", [0.4, 2.0], 1.0, "×").front(),
        Setting::dial("leaves", "Leaves", "how many leaves it has", [0.1, 2.0], 1.0, "×").front(),
        Setting::colour("leaf_colour", "Leaf colour", "any colour for the leaves"),
    ];
    if !sp.evergreen {
        all.push(Setting::choice("season", "Season", "the time of the year", SEASONS, "summer").front());
    }
    all.extend([
        Setting::colour("bark_colour", "Bark colour", "any colour for the trunk"),
        Setting::dial("trunk", "Trunk", "how thick the trunk is", [0.4, 2.5], 1.0, "×"),
        Setting::dial("bare_stem", "Bare stem", "how high up the first branches are", [0.02, 0.8], sp.crown_base, "of its height"),
        Setting::dial("leaf_size", "Leaf size", "how large each leaf is", [0.4, 3.0], 1.0, "×"),
        Setting::dial("droop", "Droop", "how far the twigs hang down", [0.0, 0.6], sp.droop, ""),
    ]);
    if sp.form == Form::Broadleaf {
        all.push(Setting::dial("reach", "Up or out", "whether branches reach for the sky or spread", [-0.2, 0.5], sp.tropism, ""));
    }
    all
}

fn tuned(sp: &Species, s: &Settings, of: &[Setting]) -> Species {
    let n = |k| s.number(of, k);
    let tall = n("height");
    let wide = n("wide");
    Species {
        height: (tall * 0.92, tall * 1.08),
        crown_radius: sp.crown_radius * wide,
        crown_base: n("bare_stem"),
        leaf_density: sp.leaf_density * n("leaves").max(0.01),
        leaf_len: sp.leaf_len * n("leaf_size"),
        girth: sp.girth * n("trunk"),
        droop: n("droop"),
        tropism: if sp.form == Form::Broadleaf { n("reach") } else { sp.tropism },
        // a small tree does not need the twigs of a large one, a wide one needs more
        points: ((sp.points as f32) * (tall / ((sp.height.0 + sp.height.1) * 0.5)).clamp(0.3, 1.3) * wide.clamp(0.6, 1.5)) as usize,
        ..*sp
    }
}

pub fn put(shelf: &mut Shelf) {
    for s in SORTS {
        let sp = s.of;
        shelf.add(Stock {
            card: card(format!("tree.{}", s.id), s.name, Family::Trees, s.words),
            settings: settings(&sp),
            habits: Box::new(move |set, of| {
                let t = tuned(&sp, set, of);
                let wide = t.height.1 * t.crown_radius;
                Habits {
                    on: &[Matter::Soil, Matter::Gravel, Matter::Snow],
                    slope: [0.0, 38.0],
                    spacing: (wide * 1.35).max(1.2),
                    size: [0.7, 1.2],
                    clump: 0.35,
                    variants: 4,
                    rank: 300,
                    ..Habits::default()
                }
            }),
            grow: Box::new(move |ask, of| {
                let mut t = tuned(&sp, ask.settings, of);
                if ask.draft {
                    t.points /= 2;
                    t.leaf_density *= 0.5;
                    t.leaf_len *= 1.35;
                }
                let season = if sp.evergreen { "summer".into() } else { ask.settings.choice(of, "season") };
                let tree = grow(&t, ask.seed);
                Ok(tree_parts(&t, &tree, &season, ask.seed))
            }),
        });
    }
}

fn turn(oct: u32) -> Vec3 {
    let f = |b: u32| (f32::from(b as u16 as i16) / 32767.0).clamp(-1.0, 1.0);
    let (mut x, mut z) = (f(oct & 0xffff), f(oct >> 16));
    let y = 1.0 - x.abs() - z.abs();
    if y < 0.0 {
        (x, z) = ((1.0 - z.abs()) * x.signum(), (1.0 - x.abs()) * z.signum());
    }
    Vec3::new(x, y, z).normalize_or(Vec3::Y)
}

const fn byte(v: u32, k: u32) -> f32 {
    ((v >> (8 * k)) & 255) as f32 / 255.0
}

fn half(h: u32) -> f32 {
    let (e, m) = ((h >> 10) & 31, h & 1023);
    let v = if e == 0 { m as f32 / 16_777_216.0 } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15) };
    if h & 0x8000 == 0 { v } else { -v }
}

/// The outline of half a leaf, from the stalk to the tip: how far along, how far out.
fn outline(shape: LeafShape) -> &'static [[f32; 2]] {
    match shape {
        LeafShape::OakLobed => &[[0.10, 0.10], [0.26, 0.55], [0.34, 0.30], [0.52, 0.95], [0.60, 0.48], [0.80, 0.78], [0.86, 0.40]],
        LeafShape::Palmate => &[[0.08, 0.55], [0.22, 0.45], [0.42, 1.0], [0.48, 0.52], [0.78, 0.62], [0.74, 0.26]],
        LeafShape::Birch => &[[0.22, 0.95], [0.45, 0.72], [0.75, 0.28]],
        _ => &[[0.18, 0.62], [0.45, 1.0], [0.78, 0.62]],
    }
}

fn tree_parts(sp: &Species, t: &TreeModel, season: &str, seed: u64) -> Grown {
    let bark: Vec<Vertex> = t
        .bark
        .iter()
        .map(|b| {
            let pos = Vec3::from(b.pos);
            let ao = 0.45 + 0.55 * byte(b.wind, 0);
            let along = half(b.uv >> 16);
            // birch: white with dark lines and a dark foot
            let c = if sp.bark_pattern == 2 {
                let mark = chance((along * 9.0).abs() as u32, seed) > 0.86;
                let foot = (1.0 - pos.y / 1.2).clamp(0.0, 1.0);
                let thin = 1.0 - (byte(b.wind, 3) * 6.0).min(1.0);
                mix(shade(sp.bark, if mark { 0.35 } else { 1.0 }), [0.06, 0.045, 0.04], foot.max(thin * 0.8))
            } else {
                shade(sp.bark, 0.8 + 0.4 * chance((along * 3.0).abs() as u32, seed ^ 5))
            };
            painted(pos, turn(b.normal), shade(c, ao))
        })
        .collect();
    let mut lods: Vec<Lod> =
        (0..LEVELS).filter(|k| t.bark_counts[*k] > 0).map(|k| pruned(&bark, &t.bark_index[..t.bark_counts[k] as usize])).collect();
    if let Some(far) = lods.last().map(|l| thin(l, t.height * 0.012, false)).filter(|l| !l.indices.is_empty()) {
        lods.push(far);
    }
    let mut wood = Part::once(
        lods,
        Skin { rough: 0.9, sway: 0.03, ..Skin::new(Skin::PAINT, grain::BARK).dyed("bark_colour") },
    );
    wood.two_sided = false;
    let mut parts = vec![wood];
    if season != "winter" && !t.leaves.is_empty() {
        let lods = (0..SHARE.len()).map(|k| leaves(sp, t, season, k)).filter(|l| !l.indices.is_empty()).collect();
        let mut p = Part::once(lods, Skin { rough: 0.55, glow: 0.45, sway: 0.09, ..Skin::new(Skin::PAINT, grain::LEAF).dyed("leaf_colour") });
        p.two_sided = true;
        parts.push(p);
    }
    let mut g = Grown::of(parts, (t.trunk_radius * 2.2).max(0.35));
    g.height = t.height;
    g
}

/// Only the corners that the triangles use.
fn pruned(v: &[Vertex], index: &[u32]) -> Lod {
    let mut to = vec![u32::MAX; v.len()];
    let mut out = Lod::default();
    for &i in index {
        let t = &mut to[i as usize];
        if *t == u32::MAX {
            *t = out.vertices.len() as u32;
            out.vertices.push(v[i as usize]);
        }
        out.indices.push(*t);
    }
    out
}

/// Share of the leaves at each level; those that stay grow so that the crown stays as full.
const SHARE: [f32; 5] = [1.0, 0.3, 0.09, 0.03, 0.009];

fn leaves(sp: &Species, t: &TreeModel, season: &str, level: usize) -> Lod {
    let share = SHARE[level];
    let n = (t.leaves.len() as f32 * share).ceil() as usize;
    let grown = share.sqrt().recip();
    let base = match season {
        "spring" => sp.leaf_spring,
        "autumn" => sp.leaf_autumn,
        _ => sp.leaf_summer,
    };
    let mut out = Lod::default();
    for (i, l) in t.leaves[..n].iter().enumerate() {
        let (at, up, axis) = (Vec3::from(l.pos), turn(l.normal), turn(l.axis));
        let axis = (axis - up * axis.dot(up)).normalize_or(Vec3::X);
        let side = axis.cross(up);
        let long = l.size * if level == 0 { 1.0 } else { grown };
        let wide = long * ((l.wind >> 16) & 255) as f32 / 127.0 * 0.5;
        let ao = 0.30 + 0.70 * byte(l.rank_ao, 2);
        let tint = byte(l.rank_ao, 3);
        // autumn runs from green over yellow to red within one tree
        let c = match season {
            "autumn" => mix(mix(sp.leaf_summer, [0.50, 0.33, 0.04], (tint * 3.0).min(1.0)), base, ((tint - 0.25) * 2.0).clamp(0.0, 1.0)),
            _ => shade(mix(base, [base[0] * 1.5, base[1] * 1.15, base[2] * 0.9], tint * 0.6), 0.82 + 0.36 * chance(i as u32, 3)),
        };
        // lit as part of a round crown, so that it does not glitter
        let out_way = (at - Vec3::Y * t.height * 0.55).normalize_or(Vec3::Y);
        let normal = (up * if up.dot(out_way) < 0.0 { -0.8 } else { 0.8 } + out_way * 0.7).normalize_or(Vec3::Y);
        let first = out.vertices.len() as u32;
        let mut put = |p: Vec3, k: f32| out.vertices.push(painted(p, normal, shade(c, ao * k)));
        match sp.leaf {
            LeafShape::SpruceShoot | LeafShape::PineTuft => {
                let tuft = sp.leaf == LeafShape::PineTuft;
                let count = [if tuft { 16u32 } else { 14 }, 7, 4, 3, 2][level];
                let thick = long * [0.018, 0.04, 0.085, 0.13, 0.2][level];
                for k in 0..count {
                    let a = k as f32 * 2.399_963;
                    let f = (k as f32 + 0.5) / count as f32;
                    let round = Quat::from_axis_angle(axis, a) * side;
                    let (foot, tip) = if tuft {
                        (at + axis * long * 0.12 * f, at + (axis * (0.55 + 0.35 * f) + round * 0.52) * long)
                    } else {
                        let flat = (round + side * round.dot(side) * 0.8).normalize_or(side);
                        let foot = at + axis * long * f * 0.86;
                        (foot, foot + (axis * 0.55 + flat).normalize() * (wide * 1.05).max(long * 0.12))
                    };
                    let across = (tip - foot).cross(up).normalize_or(side) * thick;
                    put(foot - across, 0.7);
                    put(foot + across, 0.7);
                    put(tip, 1.15);
                }
                out.indices.extend(first..first + count * 3);
            }
            _ if level == 0 => {
                let line = outline(sp.leaf);
                let bend = |p: Vec2| at + axis * p.x * long + side * p.y * wide + up * (p.y.abs() * 0.22 * wide - p.x * p.x * long * 0.16);
                put(at, 0.8);
                put(bend(Vec2::new(1.0, 0.0)), 1.0);
                for s in [1.0, -1.0] {
                    for q in line {
                        put(bend(Vec2::new(q[0], q[1] * s)), 1.05);
                    }
                }
                let m = line.len() as u32;
                for s in 0..2 {
                    let at = |k: u32| first + 2 + s * m + k;
                    for k in 0..m - 1 {
                        out.indices.extend([first, at(k), at(k + 1)]);
                    }
                    out.indices.extend([first, at(m - 1), first + 1]);
                }
            }
            _ => {
                put(at, 0.85);
                put(at + axis * long * 0.45 + side * wide, 1.0);
                put(at + axis * long, 1.0);
                put(at + axis * long * 0.45 - side * wide, 1.0);
                out.indices.extend([first, first + 1, first + 2, first, first + 2, first + 3]);
            }
        }
    }
    out
}
