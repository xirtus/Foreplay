// SPDX-License-Identifier: MPL-2.0
//! Everything below the trees: each plant's own grower, asked for what the sliders say.
use super::mesh::{Field, LandMesh, LandVertex, Tissue};
use super::style::{Dial, Style};
use super::{LandLod, LandPlant};
use crate::flowers::{
    FlowerLod, FlowerOrgan, FlowerRecipe, FlowerSpecies, FlowerStage, FlowerWaterSample,
    FlowerWind, grow_flower,
};
use crate::grass::{GrassLod, GrassPatch, GrassPose, GrassShape, GrassSpecies};
use crate::plant_lod::PlantSurfaceVertex;
use crate::rng::{Rng, vnoise};
use crate::understory::{UnderstoryLod, UnderstoryPlant, UnderstorySpecies, UnderstoryWind};
use crate::wave_ground::{WaveGroundLod, WaveGroundPatch, WaveGroundPose, WaveGroundSpecies};
use crate::wave_woody::{WaveWoodyLod, WaveWoodyPose, WaveWoodySpecies, bamboo_clump, grow_woody};
use bevy_math::Vec3;
use foreplay_tessera_scatter::undergrowth::{Mushrooms, fern_lod, leaf_lod, moss_lod, twig_lod};
use foreplay_tessera_scatter::{ScatterLod, ScatterVertex};
use std::f32::consts::TAU;

const GOLDEN: f32 = 2.399_963;

/// Grows a plant that has no recipe of its own as a tree.
pub(super) fn grow(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let plant = style.plant();
    if let Some(species) = plant.flower() {
        return flowers(style, species, seed, lod);
    }
    let mut mesh = if let Some(species) = plant.grass() {
        grass(style, species, seed, lod)
    } else if let Some(species) = plant.understory() {
        understory(style, species, seed, lod)
    } else {
        match plant {
            LandPlant::BlueGrama => ground(style, WaveGroundSpecies::BlueGrama, seed, lod),
            LandPlant::ResurrectionFern => {
                ground(style, WaveGroundSpecies::ResurrectionFern, seed, lod)
            }
            LandPlant::WoodFern => wood_fern(style, seed, lod),
            LandPlant::Mangrove => mangrove(seed, lod),
            LandPlant::Bamboo => bamboo(style, seed, lod),
            LandPlant::CoconutPalm => super::palm::grow(style, seed, lod),
            LandPlant::Banana => super::banana::grow(style, seed, lod),
            LandPlant::Moss => moss(style, seed, lod),
            LandPlant::Mushrooms => mushrooms(style, seed, lod),
            LandPlant::BeechLitter | LandPlant::OakLitter => litter(style, seed, lod),
            _ => twigs(style, seed, lod),
        }
    };
    shape(style, &mut mesh, seed, lod);
    mesh
}

/// What any mesh can be given: leaves larger, wider or more, then the bending.
fn shape(style: &Style, mesh: &mut LandMesh, seed: u64, _lod: LandLod) {
    let plant = style.plant();
    if matches!(plant, LandPlant::Mangrove | LandPlant::Bamboo) {
        // one cane has room for its leaves, a clump by itself looks bare
        let usual = if plant == LandPlant::Bamboo { 2.4 } else { 1.0 };
        mesh.count_leaves(style.at(Dial::Fullness) * usual);
    }
    if !style.plain(Dial::LeafSize) && plant.sort() != super::Sort::Litter {
        mesh.size_leaves(style.at(Dial::LeafSize));
    }
    if !style.plain(Dial::LeafWidth) {
        mesh.widen_leaves(style.at(Dial::LeafWidth));
    }
    let (high, wide) = size_of(plant);
    // these are asked for their height in the growing already
    let grown = plant.grass().is_some()
        || matches!(
            plant,
            LandPlant::BlueGrama
                | LandPlant::Bamboo
                | LandPlant::CoconutPalm
                | LandPlant::Banana
                | LandPlant::Mushrooms
                | LandPlant::Moss
                | LandPlant::BeechLitter
                | LandPlant::OakLitter
                | LandPlant::Twigs
        );
    let spread = matches!(plant.sort(), super::Sort::Tree | super::Sort::Fern)
        && !matches!(plant, LandPlant::Bamboo | LandPlant::CoconutPalm)
        && plant.understory().is_none();
    let field = Field {
        size: if grown {
            1.0
        } else {
            style.times(Dial::Height)
        },
        spread: if spread { style.at(Dial::Spread) } else { 1.0 },
        ..style.field(high, wide, seed)
    };
    if !field.still() {
        mesh.bend(&field);
    }
}

/// Height and width in metres at the usual values, the same for every seed so that a slider bends
/// all of them alike.
fn size_of(plant: LandPlant) -> (f32, f32) {
    match plant {
        LandPlant::Mangrove => (5.2, 2.2),
        LandPlant::Bamboo => (11.0, 1.6),
        LandPlant::CoconutPalm => (12.0, 4.5),
        LandPlant::Banana => (3.2, 1.6),
        LandPlant::WoodFern => (0.36, 0.42),
        LandPlant::SwordFern => (0.52, 0.66),
        LandPlant::LadyFern => (0.44, 0.56),
        LandPlant::HartsTongue => (0.27, 0.36),
        LandPlant::Maidenhair => (0.28, 0.34),
        LandPlant::ResurrectionFern => (0.17, 0.16),
        LandPlant::WoodSorrel => (0.12, 0.11),
        LandPlant::Ribwort => (0.16, 0.23),
        _ => (0.3, 0.2),
    }
}

fn many(usual: usize, by: f32) -> usize {
    ((usual as f32 * by).round() as usize).max(1)
}

fn grass(style: &Style, species: GrassSpecies, seed: u64, lod: LandLod) -> LandMesh {
    let patch = GrassPatch::grow_shaped(species, seed, blades(style, lod));
    let lod = match lod {
        LandLod::Near => GrassLod::Near,
        LandLod::Middle => GrassLod::Middle,
        _ => GrassLod::Far,
    };
    let pose = GrassPose {
        senescence: style.at(Dial::Age),
        ..GrassPose::default()
    };
    let m = patch.mesh_with_seed_heads(lod, pose, style.at(Dial::SeedHeads));
    let count = patch.blades().len() as u32;
    LandMesh {
        vertices: m
            .vertices
            .iter()
            .map(|v| {
                let blade = v.blade_id < count;
                LandVertex {
                    position: v.position,
                    normal: v.normal,
                    // the foot of a tuft is in its own shade
                    color: (Vec3::from(v.color)
                        * if blade {
                            0.45 + 0.55 * (v.uv[1] * 2.2).min(1.0)
                        } else {
                            1.0
                        })
                    .to_array(),
                    leaf: [v.uv[0] * 2.0 - 1.0, v.uv[1]],
                    glow: v.translucency,
                    tissue: if blade { Tissue::Leaf } else { Tissue::Stem },
                }
            })
            .collect(),
        indices: m.indices,
    }
}

fn blades(style: &Style, lod: LandLod) -> GrassShape {
    // a whole tuft; further away fewer and wider blades cover as much
    let (many, wide) = match lod {
        _ if style.plant().sort() != super::Sort::Grass => (1.0, 1.0),
        LandLod::Near => (4.5, 1.0),
        LandLod::Middle => (3.2, 1.3),
        _ => (1.6, 2.4),
    };
    GrassShape {
        count: style.at(Dial::Fullness) * many,
        length: style.times(Dial::Height),
        width: style.at(Dial::LeafWidth) * wide,
        bend: style.at(Dial::Softness),
        spread: style.at(Dial::Spread),
    }
}

fn understory(style: &Style, species: UnderstorySpecies, seed: u64, lod: LandLod) -> LandMesh {
    // wide open is flat, closed is a shuttlecock
    let upright = 1.0 / style.at(Dial::Spread).powf(0.7);
    let plant = UnderstoryPlant::grow_shaped(species, seed, style.at(Dial::Fullness), upright);
    let lod = match lod {
        LandLod::Near => UnderstoryLod::Close,
        LandLod::Middle => UnderstoryLod::Medium,
        _ => UnderstoryLod::Far,
    };
    let m = plant.mesh(lod, UnderstoryWind::default());
    LandMesh {
        vertices: m
            .vertices
            .iter()
            .map(|v| LandVertex {
                position: v.position,
                normal: v.normal,
                color: v.color,
                leaf: [v.uv[0] * 2.0 - 1.0, v.uv[1]],
                glow: v.transmission,
                tissue: if v.transmission < 0.1 {
                    Tissue::Stem
                } else {
                    Tissue::Leaf
                },
            })
            .collect(),
        indices: m.indices,
    }
}

/// Meshes that say no more of a vertex than how much light it lets through.
fn surface(
    vertices: &[PlantSurfaceVertex],
    indices: Vec<u32>,
    thin: f32,
    rest: Tissue,
) -> LandMesh {
    LandMesh {
        vertices: vertices
            .iter()
            .map(|v| LandVertex {
                position: v.position,
                normal: v.normal,
                color: v.color,
                leaf: [0.0; 2],
                glow: v.transmission,
                tissue: if v.transmission > thin {
                    Tissue::Leaf
                } else {
                    rest
                },
            })
            .collect(),
        indices,
    }
}

fn ground(style: &Style, species: WaveGroundSpecies, seed: u64, lod: LandLod) -> LandMesh {
    let shape = blades(style, lod);
    let lod = match lod {
        LandLod::Near => WaveGroundLod::Near,
        LandLod::Middle => WaveGroundLod::Middle,
        _ => WaveGroundLod::Far,
    };
    let pose = WaveGroundPose {
        hydration: 1.0 - style.at(Dial::Age),
        maturity: style.at(Dial::SeedHeads),
        ..WaveGroundPose::default()
    };
    let m = WaveGroundPatch::grow(species, seed).mesh_shaped(lod, pose, shape);
    surface(&m.vertices, m.indices, 0.195, Tissue::Stem)
}

const fn woody(lod: LandLod) -> WaveWoodyLod {
    match lod {
        LandLod::Near => WaveWoodyLod::Near,
        LandLod::Middle => WaveWoodyLod::Middle,
        _ => WaveWoodyLod::Far,
    }
}

fn mangrove(seed: u64, lod: LandLod) -> LandMesh {
    let pose = WaveWoodyPose::default();
    let m = grow_woody(WaveWoodySpecies::RedMangrove, seed, woody(lod), pose);
    surface(&m.vertices, m.indices, 0.1, Tissue::Wood)
}

fn bamboo(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let culms = style.at(Dial::Stems) as usize;
    let spread = 0.75 * style.at(Dial::Spread) * (culms as f32 / 5.0).sqrt();
    let shape = [style.times(Dial::Height), style.at(Dial::Trunk)];
    let m = bamboo_clump(seed, woody(lod), culms, spread, shape);
    surface(&m.vertices, m.indices, 0.1, Tissue::Wood)
}

// ---------------------------------------------------------------- flowers

fn flowers(style: &Style, species: FlowerSpecies, seed: u64, lod: LandLod) -> LandMesh {
    let lod = match lod {
        LandLod::Near => FlowerLod::Close,
        LandLod::Middle => FlowerLod::Mid,
        _ => FlowerLod::Far,
    };
    let size = style.times(Dial::Height);
    let tall = species.height_m() * size;
    let stems = style.at(Dial::Stems) as usize;
    let gap = (species.height_m() * 0.17).min(0.085) * size.sqrt() * style.at(Dial::Spread);
    let floats = species == FlowerSpecies::FragrantWaterLily;
    let mut out = LandMesh::default();
    for i in 0..stems {
        let mut dice = Rng::new(seed ^ 0xF10E);
        let mut recipe = FlowerRecipe::new(species, seed.wrapping_add(i as u64 * 7919));
        // not all of them are as far, nor as tall
        let mut open = style.at(Dial::Opening);
        if i > 0 {
            dice = Rng::new(recipe.seed ^ 0xF10E);
            open =
                (open + dice.range(-0.35, 0.05) * open.min(1.0 - open).max(0.12)).clamp(0.0, 1.0);
        }
        recipe.scale = size * if i > 0 { dice.range(0.72, 1.06) } else { 1.0 };
        recipe.stage = if open >= 1.0 {
            FlowerStage::Open
        } else {
            FlowerStage::Opening(open)
        };
        let plant = grow_flower(&recipe);
        let still = FlowerWind::still();
        let m = if floats {
            let deep = style.water_m.unwrap_or(0.34);
            plant.mesh_with_water(lod, still, FlowerWaterSample::flat(deep))
        } else {
            plant.mesh(lod, still)
        };
        let mut one = LandMesh {
            vertices: m
                .vertices
                .iter()
                .map(|v| LandVertex {
                    position: v.position.to_array(),
                    normal: v.normal.to_array(),
                    color: v.color,
                    leaf: [v.uv[1] * 2.0 - 1.0, v.uv[0]],
                    glow: v.transmission,
                    tissue: match v.organ {
                        FlowerOrgan::Stem => Tissue::Stem,
                        FlowerOrgan::Leaf => Tissue::Leaf,
                        FlowerOrgan::Sepal => Tissue::Sepal,
                        FlowerOrgan::Petal => Tissue::Petal,
                        FlowerOrgan::Stamen | FlowerOrgan::Center => Tissue::Heart,
                    },
                })
                .collect(),
            indices: m.indices,
        };
        if !style.plain(Dial::Fullness) {
            one.count_leaves(style.at(Dial::Fullness));
        }
        if !style.plain(Dial::LeafSize) {
            one.size_leaves(style.at(Dial::LeafSize));
        }
        if !style.plain(Dial::FlowerSize) {
            one.size_heads(style.at(Dial::FlowerSize));
        }
        let field = style.field(tall, tall * 0.5, recipe.seed);
        if !field.still() {
            one.bend(&field);
        }
        let away = gap * (i as f32).sqrt() * if floats { 5.0 } else { 1.0 };
        let turn = i as f32 * GOLDEN + dice.range(-0.4, 0.4);
        out.join(
            &one,
            0.0,
            1.0,
            Vec3::new(turn.cos(), 0.0, turn.sin()) * away,
        );
    }
    out
}

// ---------------------------------------------------------------- the forest floor

/// A piece of the forest floor's own meshes, coloured as its shader colours it.
fn floor(
    l: &ScatterLod,
    glow: f32,
    tissue: impl Fn(&ScatterVertex) -> Tissue,
    colour: impl Fn(&ScatterVertex) -> Vec3,
) -> LandMesh {
    LandMesh {
        vertices: l
            .vertices
            .iter()
            .map(|v| LandVertex {
                position: v.pos,
                normal: v.normal,
                color: colour(v).to_array(),
                leaf: [v.uv[0] * 2.0 - 1.0, v.uv[1]],
                glow,
                tissue: tissue(v),
            })
            .collect(),
        indices: l.indices.clone(),
    }
}

fn wood_fern(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let n = |usual| many(usual, style.at(Dial::Fullness)) as u32;
    let l = match lod {
        LandLod::Near => fern_lod(seed, n(9), 30, 10, 0.0),
        LandLod::Middle => fern_lod(seed, n(9), 30, 4, 0.0),
        _ => fern_lod(seed, n(9), 18, 2, 0.0),
    };
    let r = Rng::new(seed ^ 0xFE).f();
    floor(
        &l,
        0.4,
        |_| Tissue::Leaf,
        |v| {
            let rib = 1.0 - 0.35 * (1.0 - (v.uv[0] - 0.5).abs() / 0.18).clamp(0.0, 1.0);
            let c = Vec3::new(0.045, 0.115, 0.014).lerp(Vec3::new(0.130, 0.215, 0.026), v.aux);
            c * (0.8 + 0.45 * r) * rib * (0.4 + 0.6 * v.aux)
        },
    )
}

fn moss(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let mut out = LandMesh::default();
    let full = style.at(Dial::Fullness);
    let high = style.times(Dial::Height);
    let wide = 0.055 * style.at(Dial::Spread);
    // enough cushions to close the patch
    let n = many(14, full * style.at(Dial::Spread).powi(2)).min(150);
    let (shoots, leaves, thick) = match lod {
        LandLod::Near => (40, 6, 0.0011),
        LandLod::Middle => (24, 3, 0.0021),
        _ => (9, 1, 0.0052),
    };
    for i in 0..n {
        let mut r = Rng::new(seed.wrapping_add(i as u64 * 104_729));
        let far = ((i as f32 + 0.3) / n as f32).sqrt();
        let turn = i as f32 * GOLDEN + r.range(-0.3, 0.3);
        let at = Vec3::new(turn.cos(), 0.0, turn.sin()) * far * wide;
        let kind = r.f();
        let tone = (vnoise(at.x * 40.0, at.z * 40.0, seed as u32) * 1.3 - 0.1
            + (kind - 0.5) * 0.35)
            .clamp(0.0, 1.0);
        let l = moss_lod(shoots, leaves, thick * high.max(0.6), r.next_u64(), 0.0);
        let mut tuft = floor(
            &l,
            0.35,
            |_| Tissue::Leaf,
            |v| {
                let deep =
                    Vec3::new(0.012, 0.030, 0.006).lerp(Vec3::new(0.022, 0.040, 0.006), tone);
                let tip = Vec3::new(0.085, 0.170, 0.016).lerp(Vec3::new(0.215, 0.250, 0.022), tone);
                deep.lerp(tip, v.aux * v.aux) * (0.75 + 0.5 * kind)
            },
        );
        // lower at the rim, so the patch is a cushion
        let tall = high * (1.15 - 0.55 * far * far) * r.range(0.8, 1.2);
        for v in &mut tuft.vertices {
            v.position[1] *= tall;
        }
        out.join(&tuft, r.range(0.0, TAU), r.range(1.0, 1.35), at);
    }
    out
}

fn mushrooms(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let usual = Mushrooms::default();
    let size = style.times(Dial::Height);
    let family = Mushrooms {
        count: style.at(Dial::Stems) as u32,
        height: usual.height * size,
        cap: usual.cap * size * style.at(Dial::FlowerSize),
        dome: 1.5 - 1.3 * style.at(Dial::Opening),
        stalk: usual.stalk * size * style.at(Dial::Trunk),
    };
    let (sides, rings) = match lod {
        LandLod::Near => (28, 9),
        LandLod::Middle => (12, 4),
        _ => (6, 2),
    };
    let cap = |v: &ScatterVertex| v.aux >= 0.95;
    floor(
        &family.lod(seed, sides, rings, 0.0),
        0.15,
        |v| if cap(v) { Tissue::Petal } else { Tissue::Stem },
        |v| {
            if cap(v) {
                let t = ((v.aux - 1.10) / 0.75).clamp(0.0, 1.0);
                Vec3::new(0.86, 0.42, 0.09)
                    .lerp(Vec3::new(0.72, 0.14, 0.018), t * t * (3.0 - 2.0 * t))
            } else {
                Vec3::new(0.30, 0.17, 0.07).lerp(Vec3::new(0.62, 0.47, 0.27), v.aux) * 0.75
            }
        },
    )
}

fn litter(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let oak = style.plant() == LandPlant::OakLitter;
    let (long, lobes, curl) = if oak {
        (0.08, 4.0, 1.1)
    } else {
        (0.05, 0.0, 1.0)
    };
    let (nx, ny) = match (lod, oak) {
        (LandLod::Near, false) => (6, 12),
        (LandLod::Near, true) => (6, 28),
        (LandLod::Middle, false) => (4, 6),
        (LandLod::Middle, true) => (4, 16),
        _ => (2, 4),
    };
    let long = long * style.at(Dial::LeafSize);
    let n = many(if oak { 11 } else { 16 }, style.at(Dial::Fullness));
    let wide = 0.17 * style.at(Dial::Spread);
    let old = style.at(Dial::Age);
    let mut out = LandMesh::default();
    for i in 0..n {
        let mut r = Rng::new(seed.wrapping_add(i as u64 * 15_485_863));
        let size = long * r.range(0.7, 1.2);
        let bow = curl * style.at(Dial::Softness) * r.range(0.5, 1.5);
        let l = leaf_lod(size, lobes, bow, nx, ny, 0.0);
        let (kind, spots, fresh) = (r.f(), r.f() * 50.0, r.f());
        // gold, russet, then the brown of last year
        let rot = (old * 1.5 - 0.25 + (fresh - 0.5) * 0.5).clamp(0.0, 1.0);
        let smooth = |a: f32, b: f32, x: f32| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let mut body = Vec3::new(0.30, 0.095, 0.022)
            .lerp(Vec3::new(0.44, 0.235, 0.060), smooth(0.2, 0.8, kind));
        body = body.lerp(Vec3::new(0.55, 0.36, 0.05), smooth(0.35, 0.0, rot) * 0.8);
        body = body.lerp(
            Vec3::new(0.095, 0.050, 0.026),
            smooth(0.45, 1.0, rot) * 0.85,
        );
        let mut leaf = floor(
            &l,
            0.25,
            |_| Tissue::Leaf,
            |v| {
                let across = (v.uv[0] - 0.5).abs() * 2.0;
                let mid = smooth(0.10, 0.02, across);
                let spot = smooth(
                    0.62,
                    0.78,
                    vnoise(v.pos[0] * 260.0 + spots, v.pos[2] * 260.0, 3),
                );
                (body * (1.0 - 0.5 * spot) + Vec3::new(0.10, 0.06, 0.02) * mid)
                    * (0.8 + 0.4 * vnoise(v.pos[0] * 90.0, v.pos[2] * 90.0 + spots, 5))
            },
        );
        // no leaf lies quite flat, and the later ones lie on the first
        let tip = bevy_math::Quat::from_euler(
            bevy_math::EulerRot::XZY,
            r.range(-0.3, 0.3),
            r.range(-0.3, 0.3),
            0.0,
        );
        for v in &mut leaf.vertices {
            v.position = (tip * Vec3::from(v.position)).to_array();
            v.normal = (tip * Vec3::from(v.normal)).to_array();
        }
        let low = -leaf.bounds()[0].y;
        let far = r.f().sqrt() * wide;
        let turn = r.range(0.0, TAU);
        let pile = 0.0015 + 0.010 * (i as f32 / 16.0) * r.f();
        let at = Vec3::new(turn.cos() * far, low + pile, turn.sin() * far);
        out.join(&leaf, r.range(0.0, TAU), 1.0, at);
    }
    out
}

fn twigs(style: &Style, seed: u64, lod: LandLod) -> LandMesh {
    let (sides, segs) = match lod {
        LandLod::Near => (8, 18),
        LandLod::Middle => (5, 7),
        _ => (3, 3),
    };
    let long = style.times(Dial::Height);
    let thick = style.at(Dial::Trunk) * long.sqrt();
    let bent = style.at(Dial::Crooked);
    let n = many(7, style.at(Dial::Fullness));
    let wide = 0.24 * style.at(Dial::Spread);
    let one = twig_lod(sides, segs, 0.0);
    let mut out = LandMesh::default();
    for i in 0..n {
        let mut r = Rng::new(seed.wrapping_add(i as u64 * 32_452_843));
        let (stretch, fat, wave) = (
            long * r.range(0.6, 1.35),
            thick * r.range(0.6, 1.5),
            r.range(0.0, TAU),
        );
        let bark = Vec3::new(0.20, 0.135, 0.090) * r.range(0.7, 1.35);
        let mut twig = floor(
            &one,
            0.0,
            |_| Tissue::Wood,
            |v| {
                bark * (0.6 + 0.8 * vnoise(v.pos[0] * 600.0 + v.pos[1] * 600.0, v.pos[2] * 90.0, 7))
                    * (0.4 + 0.6 * v.aux)
            },
        );
        for v in &mut twig.vertices {
            let along = v.position[2] * stretch;
            let side = 0.030
                * (bent + 0.25)
                * stretch
                * ((along / stretch * 32.0 + wave).sin()
                    + 0.5 * (along / stretch * 71.0 - wave).sin());
            v.position = [
                v.position[0] * fat + side,
                v.position[1].max(0.0004) * fat,
                along,
            ];
        }
        let far = r.f().sqrt() * wide;
        let turn = r.range(0.0, TAU);
        let at = Vec3::new(turn.cos() * far, 0.003 * r.f(), turn.sin() * far);
        out.join(&twig, r.range(0.0, TAU), 1.0, at);
        // some still have a side shoot
        if r.f() < 0.55 {
            let yaw = r.range(0.0, TAU);
            out.join(&twig, yaw, r.range(0.35, 0.55), at + Vec3::Y * 0.002);
        }
    }
    out
}
