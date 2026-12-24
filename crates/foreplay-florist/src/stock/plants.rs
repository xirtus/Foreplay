// SPDX-License-Identifier: MPL-2.0
//! Flora's flowers and grasses, and the small plants of a forest floor.

use super::{Stock, card, chance, mix, painted, shade};
use bevy_math::Vec3;
use foreplay_bouquet::{Family, Grown, Habits, Lod, Matter, Part, Setting, Shelf, Skin, Turn, grain};
use foreplay_flora::flowers::{FlowerLod, FlowerOrgan, FlowerRecipe, FlowerSpecies, FlowerStage, FlowerWind, grow_flower};
use foreplay_flora::grass::{GrassLod, GrassPatch, GrassPose, GrassSpecies};
use foreplay_tessera_scatter::{ScatterPrototype, undergrowth};

pub fn put(shelf: &mut Shelf) {
    for (sp, name, words) in [
        (GrassSpecies::KentuckyBluegrass, "Meadow grass", "lawn field"),
        (GrassSpecies::RedFescue, "Fine grass", "fescue lawn hill"),
        (GrassSpecies::TuftedHairGrass, "Tall tuft grass", "hair grass wild"),
        (GrassSpecies::AmericanBeachgrass, "Beach grass", "dune sand marram"),
    ] {
        shelf.add(grass(sp, name, words));
    }
    for sp in FlowerSpecies::ALL.into_iter().chain([FlowerSpecies::CommonSunflower, FlowerSpecies::YellowLadysSlipper]) {
        shelf.add(flower(sp));
    }
    shelf.add(small("fern", "Fern", "forest shade green", 0.45, 0.55, |seed| undergrowth::fern(seed), |up, _, at| {
        shade(mix([0.035, 0.075, 0.014], [0.085, 0.17, 0.03], up), 0.8 + 0.4 * at)
    }));
    shelf.add(small("sorrel", "Wood sorrel", "clover shamrock forest", 0.05, 0.10, |_| undergrowth::sorrel(), |up, _, at| {
        shade([0.07 + 0.05 * up, 0.17 + 0.05 * up, 0.03], 0.75 + 0.5 * at)
    }));
    shelf.add(small("moss", "Moss cushion", "green soft forest", 0.02, 0.05, |_| undergrowth::moss_tuft(), |up, _, at| {
        shade(mix([0.03, 0.05, 0.008], [0.11, 0.16, 0.022], up), 0.8 + 0.4 * at)
    }));
    shelf.add(small("mushroom", "Mushrooms", "fungus toadstool forest", 0.045, 0.14, |_| undergrowth::mushrooms(), |_, aux, at| {
        if aux < 1.0 {
            shade([0.50, 0.40, 0.25], 0.8 + 0.3 * at)
        } else {
            mix([0.55, 0.30, 0.10], [0.50, 0.13, 0.025], aux - 1.0)
        }
    }));
}

fn grass(sp: GrassSpecies, name: &str, words: &str) -> Stock {
    let beach = sp == GrassSpecies::AmericanBeachgrass;
    Stock {
        card: card(format!("grass.{}", sp.slug().replace('-', "_")), name, Family::Plants, words),
        settings: vec![
            Setting::dial("height", "Height", "how tall the blades are", [0.3, 3.0], 1.0, "×").front(),
            Setting::count("tufts", "Fullness", "how many tufts grow in each clump", [1, 24], 9).front(),
            Setting::colour("colour", "Colour", "any colour for the blades"),
            Setting::dial("dry", "Dry", "from fresh green to yellow straw", [0.0, 1.0], if beach { 0.25 } else { 0.12 }, "").front(),
            Setting::dial("wide", "Clump width", "how far a clump spreads", [0.3, 2.5], 1.0, "×"),
        ],
        habits: Box::new(move |s, of| Habits {
            on: if beach { &[Matter::Sand, Matter::Soil] } else { &[Matter::Soil] },
            slope: [0.0, 48.0],
            depth: [f32::NEG_INFINITY, if beach { -0.5 } else { 0.0 }],
            spacing: 0.42 * s.number(of, "wide"),
            size: [0.7, 1.3],
            tilt: 0.7,
            clump: 0.25,
            variants: 5,
            rank: 40,
            ..Habits::default()
        }),
        grow: Box::new(move |ask, of| {
            let n = |k| ask.settings.number(of, k);
            let (tall, tufts, dry, wide) = (n("height"), n("tufts") as u32, n("dry"), n("wide"));
            let level = |k: usize| {
                // from afar fewer and wider blades hide the same ground
                let (lod, share, fat) = [
                    (GrassLod::Middle, 1.0, 1.0),
                    (GrassLod::Middle, 0.55, 1.5),
                    (GrassLod::Far, 0.8, 2.4),
                    (GrassLod::Far, 0.35, 4.5),
                ][k];
                let mut out = Lod::default();
                for i in 0..(tufts as f32 * share).ceil() as u32 {
                    let seed = ask.seed.wrapping_add(u64::from(i) * 7919);
                    let (a, r) = (chance(i, seed) * 6.283, 0.27 * wide * chance(i + 50, seed).sqrt() * f32::from(u8::from(i > 0)));
                    let at = Vec3::new(a.cos() * r, 0.0, a.sin() * r);
                    let k = tall * (0.75 + 0.5 * chance(i + 90, seed));
                    let straw = (dry + 0.35 * (chance(i + 130, seed) - 0.5) * (dry * 4.0).min(1.0)).clamp(0.0, 1.0);
                    let m = GrassPatch::grow(sp, seed).mesh(lod, GrassPose { senescence: straw, ..GrassPose::default() });
                    let first = out.vertices.len() as u32;
                    let blade = m.vertices.chunk_by(|a, b| a.blade_id == b.blade_id);
                    for b in blade {
                        // widen each blade about its own middle line
                        let rows: Vec<Vec3> = b.iter().map(|v| Vec3::from(v.position)).collect();
                        for (v, p) in b.iter().zip(&rows) {
                            let same: Vec<&Vec3> = b.iter().zip(&rows).filter(|(w, _)| w.uv[1].to_bits() == v.uv[1].to_bits()).map(|(_, q)| q).collect();
                            let mid = same.iter().copied().sum::<Vec3>() / same.len() as f32;
                            let q = mid + (*p - mid) * fat;
                            let dark = 0.4 + 0.6 * (q.y / 0.12).clamp(0.0, 1.0);
                            out.vertices.push(painted(at + q * k, Vec3::from(v.normal), shade(v.color, dark)));
                        }
                    }
                    out.indices.extend(m.indices.iter().map(|i| i + first));
                }
                out
            };
            let mut p = Part::once((0..4).map(level).collect(), Skin { rough: 0.6, glow: 0.4, sway: 0.06, ..Skin::new(Skin::PAINT, grain::LEAF).dyed("colour") });
            p.two_sided = true;
            Ok(Grown::of(vec![p], 0.03))
        }),
    }
}

const STAGES: &[(&str, &str)] = &[("bud", "Bud"), ("half", "Opening"), ("open", "Open"), ("spent", "Fading")];

fn flower(sp: FlowerSpecies) -> Stock {
    let tall = sp.height_m();
    let sea = sp == FlowerSpecies::SeaThrift;
    Stock {
        card: card(format!("flower.{}", sp.slug().replace('-', "_")), sp.name(), Family::Plants, format!("flower blossom {}", sp.scientific_name())),
        settings: vec![
            Setting::dial("height", "Height", "how tall it grows", [tall * 0.3, tall * 3.0], tall, "m").front(),
            Setting::colour("petals", "Flower colour", "any colour for the petals"),
            Setting::choice("stage", "Flower", "how far it has opened", STAGES, "open").front(),
            Setting::count("stems", "Bunch", "how many grow together", [1, 9], 1).front(),
            Setting::colour("leaves", "Leaf colour", "any colour for leaves and stems"),
        ],
        habits: Box::new(move |s, of| {
            let h = s.number(of, "height");
            Habits {
                on: if sea { &[Matter::Soil, Matter::Gravel, Matter::Rock] } else { &[Matter::Soil] },
                spacing: h * 0.55 + 0.05,
                size: [0.75, 1.2],
                tilt: 0.15,
                turn: if sp == FlowerSpecies::CommonSunflower { Turn::ToWay } else { Turn::Any },
                clump: 0.5,
                variants: 5,
                rank: 80,
                ..Habits::default()
            }
        }),
        grow: Box::new(move |ask, of| {
            let stems = ask.settings.number(of, "stems") as u32;
            let k = ask.settings.number(of, "height") / tall;
            let stage = match ask.settings.choice(of, "stage").as_str() {
                "bud" => FlowerStage::Bud,
                "half" => FlowerStage::Opening(0.5),
                "spent" => FlowerStage::Spent,
                _ => FlowerStage::Open,
            };
            let all: Vec<_> = (0..stems)
                .map(|i| {
                    let seed = ask.seed.wrapping_add(u64::from(i) * 104_729);
                    let (a, r) = (chance(i, seed) * 6.283, tall * k * 0.22 * (i as f32 / 3.0).sqrt());
                    let r = FlowerRecipe { stage, scale: k * (0.85 + 0.3 * chance(i + 9, seed)), ..FlowerRecipe::new(sp, seed) };
                    (grow_flower(&r), Vec3::new(a.cos(), 0.0, a.sin()) * tall * k * 0.22 * (i as f32 / 3.0).sqrt() * f32::from(u8::from(i > 0)), r)
                })
                .collect();
            let mut petals = Vec::new();
            let mut green = Vec::new();
            for lod in if ask.draft { &[FlowerLod::Mid, FlowerLod::Far][..] } else { &[FlowerLod::Close, FlowerLod::Mid, FlowerLod::Far] } {
                let mut two = [Lod::default(), Lod::default()];
                for (plant, at, _) in &all {
                    let m = plant.mesh(*lod, FlowerWind::still());
                    let mut to = vec![u32::MAX; m.vertices.len()];
                    for t in m.indices.chunks_exact(3) {
                        let bloom = !matches!(m.vertices[t[0] as usize].organ, FlowerOrgan::Stem | FlowerOrgan::Leaf);
                        let l = &mut two[usize::from(bloom)];
                        for &i in t {
                            let n = &mut to[i as usize];
                            if *n == u32::MAX {
                                let v = &m.vertices[i as usize];
                                *n = l.vertices.len() as u32;
                                l.vertices.push(painted(*at + v.position, v.normal, v.color));
                            }
                            l.indices.push(*n);
                        }
                    }
                }
                let [g, p] = two;
                green.push(g);
                petals.push(p);
            }
            let part = |lods: Vec<Lod>, dye| {
                let mut p = Part::once(lods, Skin { rough: 0.5, glow: 0.4, sway: 0.05, ..Skin::new(Skin::PAINT, grain::LEAF).dyed(dye) });
                p.two_sided = true;
                p
            };
            let parts = [part(green, "leaves"), part(petals, "petals")].into_iter().filter(|p| !p.lods[0].indices.is_empty()).collect();
            Ok(Grown::of(parts, 0.04 + 0.05 * tall * k))
        }),
    }
}

/// A plant of the forest floor: `tint` colours it by height, by its own channel and by place.
fn small(
    id: &str,
    name: &str,
    words: &str,
    tall: f32,
    apart: f32,
    grow: impl Fn(u64) -> ScatterPrototype + Send + Sync + 'static,
    tint: impl Fn(f32, f32, f32) -> [f32; 3] + Send + Sync + 'static,
) -> Stock {
    Stock {
        card: card(format!("plant.{id}"), name, Family::Plants, words),
        settings: vec![
            Setting::dial("height", "Height", "how tall it grows", [tall * 0.3, tall * 4.0], tall, "m").front(),
            Setting::colour("colour", "Colour", "any colour"),
        ],
        habits: Box::new(move |s, of| Habits {
            on: &[Matter::Soil, Matter::Gravel],
            slope: [0.0, 50.0],
            spacing: apart * s.number(of, "height") / tall,
            tilt: 0.6,
            clump: 0.55,
            variants: 4,
            rank: if tall > 0.2 { 120 } else { 30 },
            ..Habits::default()
        }),
        grow: Box::new(move |ask, of| {
            let proto = grow(ask.seed);
            let top = proto.lods[0].vertices.iter().map(|v| v.pos[1]).fold(0.001, f32::max);
            let k = ask.settings.number(of, "height") / top;
            let own = chance(3, ask.seed);
            let lods = proto
                .lods
                .iter()
                .map(|l| Lod {
                    vertices: l
                        .vertices
                        .iter()
                        .map(|v| {
                            let up = (v.pos[1] / top).clamp(0.0, 1.0);
                            painted(Vec3::from(v.pos) * k, v.normal.into(), tint(up, v.aux, own))
                        })
                        .collect(),
                    indices: l.indices.clone(),
                })
                .collect();
            let mut p = Part::once(lods, Skin { rough: 0.65, glow: 0.35, sway: 0.02, ..Skin::new(Skin::PAINT, grain::LEAF).dyed("colour") });
            p.two_sided = proto.two_sided;
            Ok(Grown::of(vec![p], 0.04 * k))
        }),
    }
}
