// SPDX-License-Identifier: MPL-2.0
//! Trees and shrubs: the forest's own growers, then the bending that sliders ask for, then real
//! leaves cut out of triangles.
use super::bark::BarkPoint;
use super::mesh::{Field, LandMesh, LandVertex, Tissue};
use super::style::{Dial, Season, Style};
use super::{LandLod, LandPlant};
use crate::grow::{self, TreeModel};
use crate::hornbeam::{HornbeamSettings, grow_hornbeam};
use crate::rng::vnoise;
use crate::species::{self, Form, LeafShape, Species};
use crate::splat::{f16_to_f32, oct_decode_cpu};
use bevy_math::{Quat, Vec3};
use std::sync::{Arc, Mutex};

/// A tree as it grew, before it is shaped, with the middle of the branch under each bark vertex.
pub(super) struct Rooted {
    pub model: TreeModel,
    pith: Vec<Vec3>,
}

#[derive(Clone, Copy, PartialEq)]
struct Asked {
    plant: LandPlant,
    seed: u64,
    young: bool,
}

/// Growing takes up to a quarter of a second, shaping a tenth of that: a slider that moves finds
/// its trees here.
static GROWN: Mutex<Vec<(Asked, Arc<Rooted>)>> = Mutex::new(Vec::new());
const KEEP: usize = 12;

/// A conifer in its first decades: branches down to the ground.
fn sapling(sp: &Species) -> Species {
    if sp.form == Form::Broadleaf {
        return species::young(sp);
    }
    Species {
        height: (sp.height.0 * 0.3, sp.height.1 * 0.3),
        crown_base: sp.crown_base * 0.25,
        crown_radius: sp.crown_radius * 1.5,
        ..*sp
    }
}

const fn middle(sp: &Species) -> f32 {
    (sp.height.0 + sp.height.1) * 0.5
}

/// The tree to shape, its recipe, and how many times larger it must become.
fn pick(style: &Style, sp: &Species) -> (Asked, Species, f32) {
    let plant = style.plant();
    let height = style.at(Dial::Height);
    // a small tree is a young one, not a grown one seen through a lens
    let young =
        height < middle(sp) * 0.5 && sp.form != Form::Shrub && plant != LandPlant::Hornbeam;
    let sp = if young { sapling(sp) } else { *sp };
    let ask = Asked {
        plant,
        seed: 0,
        young,
    };
    (ask, sp, height / middle(&sp))
}

fn rooted(ask: Asked, sp: &Species) -> Arc<Rooted> {
    let find = |all: &mut Vec<(Asked, Arc<Rooted>)>| {
        let at = all.iter().position(|(a, _)| *a == ask)?;
        let hit = all.remove(at);
        all.push(hit);
        all.last().map(|(_, r)| Arc::clone(r))
    };
    let lock = || {
        GROWN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    if let Some(r) = find(&mut lock()) {
        return r;
    }
    let new = Arc::new(if ask.plant == LandPlant::Hornbeam {
        let tree = grow_hornbeam(&HornbeamSettings::hornbeam(ask.seed))
            .expect("the built-in hornbeam recipe grows");
        Rooted {
            model: tree.model,
            pith: tree.pith,
        }
    } else {
        let (model, _, _, _, pith) = grow::grow_with_profile(sp, ask.seed, None);
        Rooted { model, pith }
    });
    let mut all = lock();
    if let Some(r) = find(&mut all) {
        return r;
    }
    if all.len() >= KEEP {
        all.remove(0);
    }
    all.push((ask, Arc::clone(&new)));
    new
}

/// Grows a tree or shrub, or finds it, and gives the forest's own model of it.
pub(super) fn model(style: &Style, sp: &Species, seed: u64) -> Arc<Rooted> {
    let (ask, sp, _) = pick(style, sp);
    rooted(Asked { seed, ..ask }, &sp)
}

pub(super) fn grow(style: &Style, sp: &Species, seed: u64, lod: LandLod) -> LandMesh {
    grow_within(style, sp, seed, lod, ROOM[lod as usize])
}

/// The same with room for about `room` vertices of leaves.
pub(super) fn grow_within(
    style: &Style,
    sp: &Species,
    seed: u64,
    lod: LandLod,
    room: usize,
) -> LandMesh {
    let tree = model(style, sp, seed);
    let m = &tree.model;
    let (_, sp, size) = pick(style, sp);
    // a bush has no trunk to stand round
    let bush = sp.form == Form::Shrub;
    let trunk = if sp.evergreen && !bush {
        trunk(&tree)
    } else {
        [Vec3::ZERO; 17]
    };
    let field = Field {
        size,
        trunk,
        spread: style.at(Dial::Spread),
        lumps: if sp.evergreen && !bush { 0.3 } else { 0.55 },
        bare: if style.plain(Dial::Bare) {
            [0.0; 2]
        } else {
            [sp.crown_base.max(0.02), style.at(Dial::Bare) / 100.0]
        },
        ..style.field(m.height, m.crown_radius, seed)
    };
    let mut out = LandMesh::default();
    let few = (room < ROOM[3]).then_some(room / 6);
    bark(&mut out, &tree, &sp, style, &field, lod, few);
    let room = super::bloom::grow(&mut out, m, style, &field, lod, room);
    leaves(&mut out, m, &sp, style, &field, lod, room);
    out
}

/// Three quarters of how far the trunk of a conifer strays from upright.
fn trunk(tree: &Rooted) -> [Vec3; 17] {
    let mut thick = [0.0_f32; 17];
    let mut out = [Vec3::ZERO; 17];
    for (v, pith) in tree.model.bark.iter().zip(&tree.pith) {
        let at = pith.y / tree.model.height * 16.0;
        let k = at.round().clamp(0.0, 16.0) as usize;
        let far = Vec3::from(v.pos).distance_squared(*pith);
        // the thickest wood at that height is the trunk
        if far > thick[k] && (at - k as f32).abs() < 0.3 {
            thick[k] = far;
            out[k] = Vec3::new(pith.x, 0.0, pith.z) * 0.75;
        }
    }
    out[0] = Vec3::ZERO;
    out
}

// ---------------------------------------------------------------- wood

/// About so many triangles for the wood of a tree far away: its largest branches with a few of
/// their corners and rings each, picked from the vertices it has.
fn sparse(tree: &Rooted, triangles: usize) -> Vec<u32> {
    let m = &tree.model;
    let at = |i: u32| Vec3::from(m.bark[i as usize].pos);
    // every branch is a run of rings, and a ring shares its middle; where the bark begins to be
    // counted again a new branch starts
    let mut branches: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut from = 0;
    for i in 1..=m.bark.len() {
        let same = i < m.bark.len()
            && tree.pith[i] == tree.pith[from]
            && m.bark[i].uv >> 16 == m.bark[from].uv >> 16;
        if same {
            continue;
        }
        if m.bark[from].uv >> 16 == 0 || branches.is_empty() {
            branches.push(Vec::new());
        }
        if let Some(b) = branches.last_mut() {
            b.push((from as u32, (i - from) as u32));
        }
        from = i;
    }
    let mut sized: Vec<(f32, f32, f32, &Vec<(u32, u32)>)> = branches
        .iter()
        .filter(|b| b.len() > 1)
        .map(|b| {
            let mids = b.iter().map(|r| tree.pith[r.0 as usize]);
            let long: f32 = mids.clone().zip(mids.skip(1)).map(|(a, b)| a.distance(b)).sum();
            let wide = at(b[0].0).distance(tree.pith[b[0].0 as usize]);
            (long * wide, long, wide, b)
        })
        .collect();
    sized.sort_by(|a, b| b.0.total_cmp(&a.0));
    let widest = sized.first().map_or(1.0, |s| s.2);
    let mut out = Vec::new();
    for (_, long, wide, rings) in sized {
        if out.len() >= triangles * 3 {
            break;
        }
        let sides = if wide > widest * 0.5 { 5 } else { 3 };
        let parts = ((long / (m.height * 0.11)).ceil() as usize).clamp(1, rings.len() - 1);
        let corner = |part: usize, side: u32| {
            let (first, len) = rings[part * (rings.len() - 1) / parts];
            // the last vertex of a ring is its first once more
            first + side % sides * (len - 1) / sides
        };
        for p in 0..parts {
            for s in 0..sides {
                let [a, b, c, d] = [corner(p, s), corner(p, s + 1), corner(p + 1, s), corner(p + 1, s + 1)];
                for t in [[a, c, b], [b, c, d]] {
                    let face = (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0]));
                    let outward = at(t[0]) - tree.pith[t[0] as usize];
                    out.extend(if face.dot(outward) < 0.0 { [t[0], t[2], t[1]] } else { t });
                }
            }
        }
    }
    out
}

fn bark(
    out: &mut LandMesh,
    tree: &Rooted,
    sp: &Species,
    style: &Style,
    field: &Field,
    lod: LandLod,
    few: Option<usize>,
) {
    let m = &tree.model;
    let thick = style.at(Dial::Trunk);
    let moss = style.at(Dial::Moss);
    let site = style.bark_site.bounded();
    // the recipe is the bark in the shade of a wood
    let natural = Vec3::from(sp.bark) * if sp.bark_pattern == 2 { 1.0 } else { 0.72 };
    let still = field.still();
    let mut new = vec![u32::MAX; m.bark.len()];
    let level = lod as usize;
    // from a tree without fine wood on that level, take what there is
    let count = m.bark_counts[level..].iter().fold(0, |a, b| a.max(*b)) as usize;
    let thin;
    // thin rods are too fine for a far level: then their largest few
    let few = few.or((count == 0).then_some(240));
    let wood = if let Some(few) = few {
        thin = sparse(tree, few);
        thin.as_slice()
    } else {
        &m.bark_index[..count]
    };
    for &i in wood {
        let at = &mut new[i as usize];
        if *at == u32::MAX {
            *at = out.vertices.len() as u32;
            let v = &m.bark[i as usize];
            let pith = tree.pith[i as usize];
            let mut off = Vec3::from(v.pos) - pith;
            let mut normal = oct_decode_cpu(v.normal);
            let mut mid = pith;
            if !still {
                let far = off.length();
                (mid, normal) = field.turn(pith, normal);
                // wood stays as round as it was
                off = field
                    .along(pith, off.normalize_or(Vec3::Y))
                    .normalize_or(Vec3::Y)
                    * far
                    * field.size;
            }
            let ao = (v.wind & 255) as f32 / 255.0;
            let phase = ((v.wind >> 16) & 255) as f32;
            let twig = v.wind >> 24 == 0;
            let [around, along] = [f16_to_f32(v.uv as u16), f16_to_f32((v.uv >> 16) as u16)];
            let mut c = match sp.bark_pattern {
                _ if twig => natural.lerp(Vec3::new(0.10, 0.062, 0.04), 0.65),
                // birch: white, with dark bands, and black cracks at the foot
                2 => {
                    let band = ((vnoise(around * 3.0 + phase, along * 5.0, 3) - 0.62) * 5.0)
                        .clamp(0.0, 0.85);
                    let foot = (1.0 - pith.y / 1.6).clamp(0.0, 1.0)
                        * vnoise(around * 9.0, along * 4.0, 5)
                        * 1.5;
                    natural.lerp(Vec3::new(0.045, 0.038, 0.034), band.max(foot.min(0.9)))
                }
                1 => natural * (0.82 + 0.36 * vnoise(around * 6.0 + phase, along * 2.0, 7)),
                _ => {
                    let ridge = vnoise(around * 26.0 + phase, along * 3.0, 9);
                    let weathered = vnoise(around * 4.0 + phase, along * 0.7, 15);
                    let grey =
                        Vec3::new(0.80, 0.95, 0.82).lerp(Vec3::new(1.20, 1.0, 0.80), weathered);
                    natural * grey * (0.35 + 1.15 * ridge * ridge.sqrt())
                }
            };
            let position = mid + off * thick;
            c = site.colour(
                c,
                BarkPoint {
                    position,
                    normal,
                    openness: ao,
                    radius_m: off.length() * thick,
                },
                field.seed,
                lod,
            );
            if moss > 0.0 {
                // from the foot up, on top of limbs and on one side
                let up = (pith.y / m.height).clamp(0.0, 1.0);
                let lies = normal.y.max(0.0) * 0.55 + (-normal.z).max(0.0) * 0.25;
                let patch = vnoise(around * 7.0 + phase, pith.y * 2.3, 13);
                let much = ((moss * 1.9 - 0.75 * up.sqrt() + lies + (patch - 0.5) * 0.9 - 0.45)
                    * 2.2)
                    .clamp(0.0, 1.0);
                c = c.lerp(
                    Vec3::new(0.085, 0.145, 0.022) * (0.6 + 0.8 * patch),
                    much * if twig { 0.4 } else { 1.0 },
                );
            }
            out.vertices.push(LandVertex {
                position: position.to_array(),
                normal: normal.to_array(),
                color: (c * (0.35 + 0.65 * ao)).to_array(),
                leaf: [0.0; 2],
                glow: 0.0,
                tissue: Tissue::Wood,
            });
        }
        out.indices.push(*at);
    }
}

// ---------------------------------------------------------------- leaves

/// A leaf of length 1 along z, half as wide as its aspect at x = 1, y up.
struct Cut {
    at: Vec<[f32; 3]>,
    tris: Vec<[u8; 3]>,
}

fn cut(shape: LeafShape, lod: LandLod) -> Cut {
    let fine = lod <= LandLod::Middle;
    if !fine && shape == LeafShape::PineTuft {
        // four bundles of needles, still a burst and not a leaf
        let bundle = |[x, y, z]: [f32; 3], [a, b]: [f32; 2]| [[-a, -b, 0.0], [a, b, 0.0], [x, y, z]];
        return Cut {
            at: [
                bundle([-0.80, 0.10, 0.62], [0.05, 0.16]),
                bundle([0.75, 0.22, 0.70], [0.05, -0.16]),
                bundle([-0.18, 0.34, 0.98], [0.17, 0.03]),
                bundle([0.26, -0.24, 0.92], [0.17, -0.03]),
            ]
            .concat(),
            tris: vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
        };
    }
    if !fine {
        // a kite; needles let some light through
        let w = match shape {
            LeafShape::SpruceShoot => 0.62,
            _ => 1.0,
        };
        return Cut {
            at: vec![
                [0.0, 0.0, 0.0],
                [-w, 0.05, 0.45],
                [w, 0.05, 0.45],
                [0.0, -0.04, 1.0],
            ],
            tris: vec![[0, 1, 2], [1, 3, 2]],
        };
    }
    // half an outline from stalk to tip, mirrored around a midrib at `core`
    let lobed = |side: &[[f32; 2]], core: f32| {
        let n = side.len() as u8;
        let mut at = vec![[0.0, 0.0, 0.0], [0.0, -0.05, 1.0], [0.0, -0.02, core]];
        for s in [-1.0, 1.0] {
            at.extend(
                side.iter()
                    .map(|[x, z]| [x * s, 0.07 * x - 0.05 * z * z, *z]),
            );
        }
        let mut tris = Vec::new();
        for s in 0..2 {
            let first = 3 + s * n;
            let ring: Vec<u8> = std::iter::once(0)
                .chain(first..first + n)
                .chain([1])
                .collect();
            for e in ring.windows(2) {
                tris.push(if s == 0 {
                    [2, e[0], e[1]]
                } else {
                    [2, e[1], e[0]]
                });
            }
        }
        Cut { at, tris }
    };
    match shape {
        LeafShape::OakLobed => lobed(
            &[
                [0.42, 0.22],
                [0.24, 0.34],
                [0.86, 0.48],
                [0.34, 0.62],
                [0.78, 0.80],
                [0.40, 0.93],
            ],
            0.5,
        ),
        LeafShape::Palmate => lobed(
            &[
                [0.62, 0.03],
                [0.36, 0.24],
                [1.0, 0.58],
                [0.34, 0.60],
                [0.30, 0.80],
            ],
            0.27,
        ),
        LeafShape::Birch => lobed(&[[0.92, 0.22], [0.72, 0.52], [0.24, 0.82]], 0.42),
        LeafShape::Hazel => lobed(&[[0.78, 0.14], [1.0, 0.52], [0.52, 0.86]], 0.5),
        LeafShape::Oval | LeafShape::FernFrond => {
            lobed(&[[0.68, 0.20], [1.0, 0.50], [0.62, 0.80]], 0.5)
        }
        LeafShape::SpruceShoot => {
            // a twig with teeth of needles down both sides
            const N: u8 = 6;
            let mut c = Cut {
                at: Vec::new(),
                tris: Vec::new(),
            };
            for i in 0..=N {
                let t = f32::from(i) / f32::from(N);
                c.at.push([0.0, -0.10 * t * t, t]);
            }
            for i in 0..N {
                let t = (f32::from(i) + 0.5) / f32::from(N);
                let wide = (1.0 - 0.62 * t) * (0.55 + 1.8 * t).min(1.0);
                for s in [-1.0, 1.0] {
                    let tip = c.at.len() as u8;
                    c.at.push([s * wide, 0.05 - 0.10 * t * t, t + 0.24 * (1.0 - 0.4 * t)]);
                    c.tris.push(if s < 0.0 {
                        [i, tip, i + 1]
                    } else {
                        [i, i + 1, tip]
                    });
                }
            }
            c
        }
        LeafShape::PineTuft => {
            // long needles that burst from the end of the twig
            let mut c = Cut {
                at: Vec::new(),
                tris: Vec::new(),
            };
            let (needles, wide) = if lod == LandLod::Near {
                (15u8, 1.0)
            } else {
                (8, 1.7)
            };
            for i in 0..needles {
                let turn = f32::from(i) * 2.399_963;
                let open = 0.25 + 0.75 * (f32::from(i) / f32::from(needles)).sqrt();
                let tip = [
                    turn.cos() * open,
                    turn.sin() * open * 0.45,
                    1.0 - 0.45 * open * open,
                ];
                let side = [-turn.sin() * 0.045 * wide, turn.cos() * 0.02 * wide];
                let b = c.at.len() as u8;
                c.at.extend([[-side[0], -side[1], 0.0], [side[0], side[1], 0.0], tip]);
                c.tris.push([b, b + 1, b + 2]);
            }
            c
        }
    }
}

/// How many vertices of leaves a level may have.
const ROOM: [usize; 4] = [640_000, 150_000, 18_000, 4_000];

/// Leaf colour for the season, as in the forest's shader.
fn tint(sp: &Species, season: Season, t: f32) -> Vec3 {
    let (spring, turn) = match season {
        Season::Spring => (1.0, 0.0),
        Season::Summer | Season::Winter => (0.0, 0.0),
        Season::EarlyAutumn => (0.0, (0.35 + (t - 0.5) * 1.1).clamp(0.0, 1.0)),
        Season::Autumn => (0.0, (0.86 + (t - 0.5) * 0.45).clamp(0.0, 1.0)),
    };
    let smooth = |a: f32, b: f32| {
        let x = ((turn - a) / (b - a)).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let summer = Vec3::from(sp.leaf_summer);
    let mut c = summer.lerp(sp.leaf_spring.into(), spring);
    if !sp.evergreen {
        let mid = summer.lerp(Vec3::new(0.32, 0.30, 0.04), 0.6);
        c = c.lerp(
            mid.lerp(sp.leaf_autumn.into(), smooth(0.3, 1.0)),
            smooth(0.0, 0.6),
        );
        c = c.lerp(Vec3::new(0.16, 0.08, 0.03), smooth(0.85, 1.0) * 0.6);
    }
    let yellow = (t - 0.5) * 0.1;
    c * (0.82 + 0.36 * t) * Vec3::new(1.0 + yellow, 1.0 + yellow * 0.5, 1.0 - yellow)
}

fn leaves(
    out: &mut LandMesh,
    m: &TreeModel,
    sp: &Species,
    style: &Style,
    field: &Field,
    lod: LandLod,
    room: usize,
) {
    // close by, half of the room is for leaves with a true outline
    // a tuft of needles is a burst of them from close by, also where it is a plain one
    let plain = if lod == LandLod::Near && sp.leaf == LeafShape::PineTuft {
        LandLod::Middle
    } else {
        LandLod::Far
    };
    let [cut, plain] = [lod, plain].map(|l| cut(sp.leaf, l));
    let season = style.season;
    let bare = season == Season::Winter && !sp.evergreen;
    let share = if sp.evergreen {
        1.0
    } else {
        match season {
            // one of its thinnest twigs for every few leaves
            Season::Winter => 0.35,
            Season::Autumn => 0.8,
            _ => 1.0,
        }
    };
    let small = if season == Season::Spring && !sp.evergreen {
        0.82
    } else {
        1.0
    };
    // A leaf does not shrink as much as its tree does: a small tree has fewer leaves instead.
    let grown = field.size.powf(if field.size < 1.0 { 0.25 } else { 0.5 });
    let small_tree = (field.size / grown).min(1.0).powf(1.2);
    let share = share * style.at(Dial::Fullness) * small_tree;
    // the forest hides the thin places of a crown behind the next tree, a tree by itself can not
    let lush = if sp.leaf_len < 0.1 { 2.8 } else { 2.2 };
    let all = m.leaves.len() as f32 * share * lush;
    let fine = room / 2 / cut.at.len();
    let shown = all.min((fine + (room - fine * cut.at.len()) / plain.at.len()) as f32);
    // fewer and larger ones cover as much
    // from far away a leaf stands for a whole twig
    let most =
        if lod == LandLod::Distant {
            9.0 * (ROOM[3] as f32 / room.max(1) as f32).sqrt().clamp(1.0, 2.0)
        } else {
            5.5
        } * style.at(Dial::Fullness).max(1.0).sqrt();
    let cover = (all / shown.max(1.0)).sqrt().min(most);
    let size = style.at(Dial::LeafSize) * small * grown * cover;
    let count = shown.round() as usize;
    // seen as one crown, a leaf takes some light by the side of the crown it is on
    let base = sp.crown_base * field.high;
    let centre = Vec3::Y * (base + field.high) * 0.5;
    let half = Vec3::new(field.wide, (field.high - base) * 0.5, field.wide);
    let still = field.still();
    let needles = sp.evergreen && sp.form != Form::Shrub;
    out.vertices.reserve(count * cut.at.len());
    out.indices.reserve(count * cut.tris.len() * 3);
    // leaves are sorted so that any first part of them is spread over the whole crown
    for (i, leaf) in m.leaves.iter().cycle().take(count).enumerate() {
        let mut foot = Vec3::from(leaf.pos);
        let [mut axis, mut normal] = [oct_decode_cpu(leaf.axis), oct_decode_cpu(leaf.normal)];
        if i >= m.leaves.len() {
            // more than it grew: another leaf, on a side shoot too thin to draw
            let round = (i / m.leaves.len()) as f32;
            let a = (leaf.rank_ao & 0xFFFF) as f32 * 0.37 + round * 2.4;
            let shoot = (axis * 0.8 + axis.cross(normal) * a.sin() + normal * a.cos() * 0.6)
                .normalize_or(axis);
            foot += shoot * leaf.size * if needles { 0.45 } else { 1.7 };
            axis = (shoot + axis * 0.5 - Vec3::Y * if needles { 0.5 } else { 0.2 })
                .normalize_or(axis);
            normal = Quat::from_axis_angle(axis, a.sin() * 0.7) * normal;
        }
        let mut at = foot;
        let mut outward = ((foot - centre) / half).normalize_or(Vec3::Y);
        if !still {
            let before = axis;
            at = field.at(foot);
            axis = field.along(foot, before).normalize_or(before);
            normal = field.turn(foot, normal).1;
            outward = field.along(foot, outward).normalize_or(outward);
        }
        normal = (normal - axis * axis.dot(normal)).normalize_or(axis.any_orthonormal_vector());
        let side = axis.cross(normal);
        // where the crown is narrow a large leaf would stick out of it
        let fits = field.size * (0.55 * foot.x.hypot(foot.z) + 0.012 * field.high);
        let long = (leaf.size * size).min(fits.max(leaf.size * size / cover));
        let wide = long * ((leaf.wind >> 16) & 255) as f32 / 254.0;
        let curl = (leaf.wind >> 24) as f32 / 255.0;
        let ao = ((leaf.rank_ao >> 16) & 255) as f32 / 255.0;
        let t = (leaf.rank_ao >> 24) as f32 / 255.0;
        let mut colour =
            tint(sp, season, t) * (0.30 + 0.70 * ao) * if sp.evergreen { 1.35 } else { 1.0 };
        if sp.evergreen && season == Season::Spring && ao > 0.45 {
            // new shoots at the ends
            colour = colour.lerp(Vec3::new(0.13, 0.24, 0.06), (ao - 0.45) * (0.3 + t));
        }
        let first = out.vertices.len() as u32;
        if bare {
            // two thin slivers across each other
            let first = out.vertices.len() as u32;
            let (long, thin) = (
                leaf.size * grown * 2.6,
                leaf.size * grown * 0.028 * cover.max(1.0),
            );
            let c = (Vec3::from(sp.bark) * 0.35).lerp(Vec3::new(0.06, 0.036, 0.026), 0.5);
            for s in [side, normal] {
                for p in [
                    at - s * thin,
                    at + s * thin,
                    at + (axis + Vec3::Y * 0.25) * long,
                ] {
                    out.vertices.push(LandVertex {
                        position: p.to_array(),
                        normal: normal.to_array(),
                        color: c.to_array(),
                        leaf: [0.0; 2],
                        glow: 0.0,
                        tissue: Tissue::Stem,
                    });
                }
            }
            out.indices.extend((0..6).map(|k| first + k));
            continue;
        }
        let cut = if i < fine { &cut } else { &plain };
        for &[x, y, z] in &cut.at {
            let p = at
                + axis * (long * z)
                + side * (wide * x)
                + normal * (long * y * (0.4 + 1.6 * curl));
            let n = (normal + side * (0.25 * x * curl)) * 0.62 + outward * 0.55;
            out.vertices.push(LandVertex {
                position: p.to_array(),
                normal: n.normalize_or(normal).to_array(),
                color: (colour * (0.92 + 0.16 * x.abs())).to_array(),
                leaf: [x, z.min(1.0)],
                glow: 0.45,
                tissue: Tissue::Leaf,
            });
        }
        out.indices
            .extend(cut.tris.iter().flatten().map(|&i| first + u32::from(i)));
    }
}
