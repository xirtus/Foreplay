// SPDX-License-Identifier: MPL-2.0
//! The sea plants on Bouquet's shelf: pick one, paint it on a map, turn its sliders.
//!
//! What the tool draws is a plain painted mesh. A game that wants the plants with their own skin
//! and their own sway takes [`SeaGrown`] out of [`Grown::native`].
use crate::{Dial, Ground, MATERIALS, SeaLod, SeaMesh, SeaPlant, Style, habit, kelp, knobs};
use foreplay_bouquet::{
    Ask, Card, Draw, Family, Grown, Habits, Kind, Lod, Matter, OnLine, Part, Setting, SettingKind,
    Settings, Turn, Value, Vertex,
};
use std::sync::Arc;

/// What grew, for games that draw sea plants the way `docs/design/sea-flora.md` says.
#[derive(Clone, Debug)]
pub struct SeaGrown {
    /// How it was grown, a picked colour included. The meshes have their natural colours: for a
    /// dyed plant, or for one right at the camera, call `style.grow(seed, lod)`.
    pub style: Style,
    pub seed: u64,
    /// `Near`, `Middle` and `Far`; only `Near` while a slider is held.
    pub levels: Vec<SeaMesh>,
}

/// All sea plants, for a [`foreplay_bouquet::Shelf`].
#[must_use]
pub fn kinds() -> Vec<Arc<dyn Kind>> {
    let kind = |p| Arc::new(SeaKind::new(p)) as Arc<dyn Kind>;
    SeaPlant::ALL.into_iter().map(kind).collect()
}

const COLOUR: &str = "colour";
const MATERIAL: &str = "material";
const NATURAL: &str = "natural";

/// The keys that stand in plans for [`MATERIALS`], and the names a person sees.
const SKINS: [(&str, &str); MATERIALS.len() + 1] = [
    (NATURAL, "Its own"),
    ("leather", MATERIALS[0].1),
    ("wrinkled", MATERIALS[1].1),
    ("veined", MATERIALS[2].1),
    ("film", MATERIALS[3].1),
    ("ribbed", MATERIALS[4].1),
    ("nubbed", MATERIALS[5].1),
    ("banded", MATERIALS[6].1),
    ("chalk", MATERIALS[7].1),
];

struct SeaKind {
    plant: SeaPlant,
    card: Card,
    settings: Vec<Setting>,
}

impl SeaKind {
    fn new(plant: SeaPlant) -> Self {
        let mut settings: Vec<Setting> = knobs(plant)
            .iter()
            // the map says how deep the water is
            .filter(|k| !matches!(k.dial, Dial::Depth | Dial::Heading))
            .map(|k| {
                let ends = [k.least, k.most];
                let mut s = Setting::dial(k.dial.key(), k.label, k.hint, ends, k.usual, k.unit);
                if let SettingKind::Dial(d) = &mut s.kind {
                    d.whole = k.whole;
                }
                s.front = k.basic;
                s
            })
            .collect();
        let first = settings.iter().filter(|s| s.front).count();
        settings.insert(
            first,
            Setting::colour(COLOUR, "Colour", "give its leaves any colour you like"),
        );
        settings.push(Setting::choice(
            MATERIAL,
            "Material",
            "what its leaves are made of",
            &SKINS,
            NATURAL,
        ));
        let words = match plant {
            SeaPlant::TurtleGrass => "seagrass sea grass meadow thalassia green",
            SeaPlant::ManateeGrass => "seagrass sea grass meadow thin syringodium green",
            SeaPlant::Sargassum => "floating seaweed raft golden weed drift",
            SeaPlant::Halimeda => "seaweed algae cactus green discs reef",
            SeaPlant::Turf => "algae moss fuzz carpet reef rock",
            SeaPlant::SeaLettuce => "seaweed algae ulva green salad frilly",
            SeaPlant::PeacocksTail => "seaweed algae padina fan curl reef",
            SeaPlant::GiantKelp => "seaweed kelp forest macrocystis tall",
            SeaPlant::Oarweed => "seaweed kelp laminaria brown straps",
            SeaPlant::WalkingKelp => "seaweed kelp pterygophora brown palm",
            SeaPlant::RedSheet => "seaweed algae turkish towel wine red",
            SeaPlant::SeaComb => "seaweed algae plocamium crimson feather bush",
            SeaPlant::CoralWeed => "seaweed algae coralline pink stony twigs",
        };
        Self {
            plant,
            card: Card {
                id: format!("sea.{}", plant.slug().replace('-', "_")),
                name: plant.label().into(),
                family: Family::Sea,
                words: words.into(),
            },
            settings,
        }
    }

    fn style(&self, settings: &Settings) -> Style {
        let mut style = Style::new(self.plant);
        for s in &self.settings {
            match settings.get(s) {
                Value::Number(n) => {
                    if let Some(dial) = Dial::from_key(s.key) {
                        style.set(dial, n);
                    }
                }
                Value::Colour(c) => style.colour = c,
                Value::Choice(c) => {
                    style.material = SKINS
                        .iter()
                        .position(|(key, _)| *key == c)
                        .and_then(|i| i.checked_sub(1))
                        .map(|i| MATERIALS[i].0);
                }
                Value::Switch(_) => {}
            }
        }
        style
    }
}

impl Kind for SeaKind {
    fn card(&self) -> &Card {
        &self.card
    }

    fn settings(&self) -> &[Setting] {
        &self.settings
    }

    fn habits(&self, settings: &Settings) -> Habits {
        let h = habit(self.plant);
        let style = self.style(settings);
        // a bush that is grown larger needs more room; grass and kelp only get longer
        let room = match self.plant {
            SeaPlant::TurtleGrass
            | SeaPlant::ManateeGrass
            | SeaPlant::Turf
            | SeaPlant::GiantKelp
            | SeaPlant::Oarweed
            | SeaPlant::WalkingKelp => 1.0,
            _ => style.times(Dial::Length),
        };
        Habits {
            draws: &[Draw::Area, Draw::Line, Draw::Spot],
            on_line: OnLine::Strew,
            on: match h.ground {
                Ground::Sand => &[Matter::Sand, Matter::Soil, Matter::Gravel],
                // at home on rock, but whoever paints it on sand gets it on sand
                Ground::Rock | Ground::Surface => &[],
            },
            slope: [0.0, h.steepest_deg],
            depth: h.depth_m,
            spacing: h.spacing_m * room,
            size: h.size,
            tilt: 1.0 - h.upright,
            turn: Turn::Any,
            clump: 1.0 - h.cover,
            variants: match self.plant {
                SeaPlant::GiantKelp => 4,
                SeaPlant::Turf => 8,
                _ => 6,
            },
            rank: match self.plant {
                SeaPlant::GiantKelp => 3,
                SeaPlant::Oarweed | SeaPlant::WalkingKelp => 2,
                SeaPlant::Turf => -1,
                SeaPlant::TurtleGrass | SeaPlant::ManateeGrass => 0,
                _ => 1,
            },
            fits_water: (self.plant == SeaPlant::GiantKelp).then_some(0.5),
            floats: h.ground == Ground::Surface,
            levels: false,
        }
    }

    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let style = self.style(ask.settings);
        let mut natural = style;
        natural.colour = None;
        if let Some(deep) = ask.water_m {
            if deep < 1.0 && self.plant == SeaPlant::GiantKelp {
                return Err("Giant kelp needs at least 1 metre of water.".into());
            }
            natural.set(Dial::Depth, deep);
        }
        let lods: &[SeaLod] = if ask.draft {
            &[SeaLod::Near]
        } else {
            &[SeaLod::Near, SeaLod::Middle, SeaLod::Far]
        };
        let levels: Vec<SeaMesh> = lods.iter().map(|l| natural.grow(ask.seed, *l)).collect();
        // the leaves can be dyed, the stems stay as they are
        let parts = [true, false]
            .into_iter()
            .filter_map(|leaves| part(&levels, leaves))
            .collect();
        let mut grown = Grown::of(parts, habit(self.plant).spacing_m * 0.35);
        let mut style = natural;
        style.colour = ask.settings.colour(&self.settings, COLOUR);
        grown.native = Some(Arc::new(SeaGrown {
            style,
            seed: ask.seed,
            levels,
        }));
        Ok(grown)
    }

    fn warm_up(&self) {
        // the shapes of a kind are solved the first time it grows
        let style = Style::new(self.plant);
        drop(if self.plant == SeaPlant::GiantKelp {
            let small = kelp::KelpSpec {
                depth_m: 2.0,
                fronds: 1,
                ..kelp::KelpSpec::default()
            };
            kelp::grow(&small, 1, SeaLod::Near)
        } else {
            style.grow(1, SeaLod::Near)
        });
    }
}

/// The leaves or the stems of a plant as Bouquet draws them.
fn part(levels: &[SeaMesh], leaves: bool) -> Option<Part> {
    let mut lods: Vec<Lod> = levels.iter().map(|m| paint(m, leaves)).collect();
    if lods.first()?.indices.is_empty() {
        return None;
    }
    // where a coarse level has no stems any more, its level is empty and stays in its place
    let thin: Vec<f32> = levels[0]
        .vertices
        .iter()
        .filter(|v| crate::style::leafy(v.look[2]) == leaves)
        .map(|v| v.color[3])
        .collect();
    let high = levels[0].bounds()[1].y.max(0.0);
    let look = foreplay_bouquet::Skin::PAINT;
    let mut skin = foreplay_bouquet::Skin::new(look, 0);
    skin.rough = if leaves { 0.45 } else { 0.7 };
    skin.glow = thin.iter().sum::<f32>() / thin.len().max(1) as f32;
    skin.sway = (high * 0.12).min(0.4);
    if leaves {
        skin = skin.dyed(COLOUR);
    }
    for l in &mut lods {
        l.vertices.shrink_to_fit();
    }
    let mut part = Part::once(lods, skin);
    part.two_sided = true;
    Some(part)
}

/// One level: the triangles of the leaves or of the stems, with the colour in `uv` and `aux`.
fn paint(mesh: &SeaMesh, leaves: bool) -> Lod {
    let mut new = vec![u32::MAX; mesh.vertices.len()];
    let mut out = Lod::default();
    for t in mesh.indices.chunks_exact(3) {
        if crate::style::leafy(mesh.vertices[t[0] as usize].look[2]) != leaves {
            continue;
        }
        for &i in t {
            let at = &mut new[i as usize];
            if *at == u32::MAX {
                *at = out.vertices.len() as u32;
                let v = &mesh.vertices[i as usize];
                out.vertices.push(Vertex {
                    pos: v.position,
                    normal: v.normal,
                    uv: [v.color[0], v.color[1]],
                    aux: v.color[2],
                });
            }
            out.indices.push(*at);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Skin;
    use foreplay_bouquet::{Changes, Shelf};

    #[test]
    fn all_plants_stand_on_the_shelf_and_grow() {
        let mut shelf = Shelf::default();
        for k in kinds() {
            shelf.add_shared(k);
        }
        assert_eq!(shelf.iter().count(), SeaPlant::ALL.len());
        for kind in shelf.iter() {
            let id = &kind.card().id;
            let all = kind.settings();
            let front = all.iter().filter(|s| s.front).count();
            assert!((3..=5).contains(&front), "{id}: {front}");
            for (i, s) in all.iter().enumerate() {
                assert!(all[..i].iter().all(|o| o.key != s.key), "{id} {}", s.key);
                assert_eq!(s.fit(&s.usual()), s.usual(), "{id} {}", s.key);
            }
            let usual = Settings::default();
            let habits = kind.habits(&usual);
            let mut ask = Ask::new(&usual, 7);
            ask.water_m = habits.fits_water.map(|_| 9.0);
            let g = kind.grow(&ask).expect("it grows");
            assert!(g.reach > 0.0 && g.foot > 0.0 && !g.parts.is_empty(), "{id}");
            let native = g.native.as_ref().and_then(|n| n.downcast_ref::<SeaGrown>());
            let native = native.expect("the sea plant itself");
            for (l, mesh) in native.levels.iter().enumerate() {
                let drawn: usize = g.parts.iter().map(|p| p.lods[l].indices.len()).sum();
                assert_eq!(drawn, mesh.indices.len(), "{id} level {l}");
            }
            assert!(g.parts.iter().any(|p| p.skin.dye == COLOUR), "{id}");
            if habits.fits_water.is_some() {
                assert!(g.height < 9.4 && g.height > 8.5, "{id}: {}", g.height);
            }
            ask.draft = true;
            let quick = kind.grow(&ask).expect("it grows");
            assert_eq!(quick.parts[0].lods.len(), 1);
        }
    }

    #[test]
    fn settings_reach_the_plant() {
        let kind = SeaKind::new(SeaPlant::RedSheet);
        let mut set = Settings::default();
        let by = |key: &str| kind.settings.iter().find(|s| s.key == key).expect("a key");
        set.set(by("length"), &Value::Number(40.0));
        set.set(by(MATERIAL), &Value::Choice("film".into()));
        set.set(by(COLOUR), &Value::Colour(Some([0.0, 0.0, 1.0])));
        let g = kind.grow(&Ask::new(&set, 3)).expect("it grows");
        let small = kind
            .grow(&Ask::new(&Settings::default(), 3))
            .expect("it grows");
        assert!(g.height > small.height * 1.4);
        let native = g.native.expect("native");
        let native = native.downcast_ref::<SeaGrown>().expect("a sea plant");
        assert_eq!(native.style.material, Some(Skin::Film));
        assert_eq!(native.style.colour, Some([0.0, 0.0, 1.0]));
        // the tool dyes it: the mesh keeps its own red
        let v = &g.parts[0].lods[0].vertices[0];
        assert!(v.uv[0] > v.aux);
        assert!(kind.habits(&set).spacing > kind.habits(&Settings::default()).spacing);
        let look = by(COLOUR).changes;
        assert_eq!(look, Changes::Look);
    }
}
