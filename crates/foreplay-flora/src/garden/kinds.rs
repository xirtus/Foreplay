// SPDX-License-Identifier: MPL-2.0
//! The land plants on Bouquet's shelf: pick one, paint it on a map, turn its sliders.
//!
//! What the tool draws is a plain painted mesh. A game that wants the plants with a skin of its
//! own takes [`LandGrown`] out of [`Grown::native`].
use super::mesh::{LandMesh, Tissue};
use super::plant::{LandPlant, Sort, habit};
use super::style::{Dial, Finish, LandLod, Season, Style, knobs};
use foreplay_bouquet::{
    Ask, Card, Draw, Family, Grown, Habits, Kind, Lod, Matter, OnLine, Part, Setting, SettingKind,
    Settings, Skin, Turn, Value, Vertex,
};
use std::sync::Arc;

/// What grew, for games that draw plants their own way.
#[derive(Clone, Debug)]
pub struct LandGrown {
    /// How it was grown, picked colours included. The meshes have their natural colours: for a
    /// dyed plant call `style.grow(seed, lod)`. `style.model(seed)` is the forest's own tree.
    pub style: Style,
    pub seed: u64,
    /// Finest first; a single one while a slider is held.
    pub levels: Vec<LandMesh>,
}

/// All land plants, for a [`foreplay_bouquet::Shelf`].
#[must_use]
pub fn kinds() -> Vec<Arc<dyn Kind>> {
    let kind = |p| Arc::new(PlantKind::new(p)) as Arc<dyn Kind>;
    LandPlant::ALL.into_iter().map(kind).collect()
}

const LEAF: &str = "leaf_colour";
const FLOWER: &str = "flower_colour";
const WOOD: &str = "wood_colour";
const SEASON: &str = "season";
const FINISH: &str = "material";
const NATURAL: &str = "natural";

const SEASONS: [(&str, &str); Season::ALL.len()] = {
    let mut out = [("", ""); Season::ALL.len()];
    let mut i = 0;
    while i < out.len() {
        out[i] = (Season::ALL[i].1, Season::ALL[i].2);
        i += 1;
    }
    out
};

const FINISHES: [(&str, &str); Finish::ALL.len() + 1] = {
    let mut out = [(NATURAL, "Its own"); Finish::ALL.len() + 1];
    let mut i = 1;
    while i < out.len() {
        out[i] = (Finish::ALL[i - 1].1, Finish::ALL[i - 1].2);
        i += 1;
    }
    out
};

struct PlantKind {
    plant: LandPlant,
    card: Card,
    settings: Vec<Setting>,
}

impl PlantKind {
    fn new(plant: LandPlant) -> Self {
        let sort = plant.sort();
        let mut settings: Vec<Setting> = knobs(plant)
            .iter()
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
        let mut front = Vec::new();
        if plant.sheds() {
            let hint = "what time of the year it is";
            let mut s = Setting::choice(SEASON, "Season", hint, &SEASONS, SEASONS[1].0);
            s.front = true;
            front.push(s);
        }
        let mushrooms = plant == LandPlant::Mushrooms;
        let leafy = plant.leafy();
        let blooms = matches!(plant, LandPlant::Bougainvillea | LandPlant::Hibiscus);
        if sort == Sort::Flower || mushrooms || blooms {
            let [name, hint] = if mushrooms {
                ["Cap colour", "give the caps any colour you like"]
            } else {
                ["Flower colour", "give the petals any colour you like"]
            };
            front.push(Setting::colour(FLOWER, name, hint));
        }
        if leafy {
            let mut s = Setting::colour(LEAF, "Leaf colour", "give its leaves any colour you like");
            s.front = sort != Sort::Flower;
            front.push(s);
        }
        let woody = matches!(sort, Sort::Tree | Sort::Shrub) && plant != LandPlant::Banana;
        if woody || plant == LandPlant::Twigs {
            let name = if plant == LandPlant::Bamboo {
                "Cane colour"
            } else {
                "Bark colour"
            };
            let mut s = Setting::colour(WOOD, name, "give the wood any colour you like");
            s.front = !leafy;
            front.push(s);
        }
        let first = settings.iter().filter(|s| s.front).count();
        settings.splice(first..first, front);
        if leafy {
            let hint = "what its leaves are made of";
            settings.push(Setting::choice(
                FINISH, "Material", hint, &FINISHES, NATURAL,
            ));
        }
        let shelf = if sort == Sort::Tree { "tree" } else { "plant" };
        Self {
            plant,
            card: Card {
                id: format!("{shelf}.{}", plant.slug()),
                name: plant.label().into(),
                family: if sort == Sort::Tree {
                    Family::Trees
                } else {
                    Family::Plants
                },
                words: plant.words().into(),
            },
            settings,
        }
    }

    fn style(&self, settings: &Settings) -> Style {
        let mut style = Style::new(self.plant);
        for s in &self.settings {
            match (settings.get(s), s.key) {
                (Value::Number(n), key) => {
                    if let Some(dial) = Dial::from_key(key) {
                        style.set(dial, n);
                    }
                }
                (Value::Colour(c), LEAF) => style.leaf_colour = c,
                (Value::Colour(c), FLOWER) => style.flower_colour = c,
                (Value::Colour(c), _) => style.wood_colour = c,
                (Value::Choice(c), SEASON) => {
                    let found = Season::ALL.iter().find(|s| s.1 == c);
                    style.season = found.map_or(Season::Summer, |s| s.0);
                }
                (Value::Choice(c), _) => {
                    style.finish = Finish::ALL.iter().find(|f| f.1 == c).map(|f| f.0);
                }
                (Value::Switch(_), _) => {}
            }
        }
        style
    }
}

/// How much more ground a plant takes than usual.
fn room(style: &Style) -> f32 {
    let wide = style.at(Dial::Spread);
    match style.plant().sort() {
        // a crown grows wider with its tree
        Sort::Tree | Sort::Shrub if style.plant() == LandPlant::Bamboo => {
            let usual = Style::new(LandPlant::Bamboo).at(Dial::Stems);
            wide * (style.at(Dial::Stems) / usual).sqrt()
        }
        Sort::Tree | Sort::Shrub => style.times(Dial::Height).max(0.15) * wide,
        Sort::Flower => {
            let usual = Style::new(style.plant()).at(Dial::Stems);
            let bunch = (style.at(Dial::Stems) / usual).sqrt() * wide;
            style.times(Dial::Height).sqrt() * bunch.max(0.5)
        }
        Sort::Fern => style.times(Dial::Height) * wide,
        Sort::Low if matches!(style.plant(), LandPlant::Moss | LandPlant::Mushrooms) => wide,
        Sort::Low => style.times(Dial::Height) * wide,
        Sort::Grass | Sort::Litter => wide,
    }
}

impl Kind for PlantKind {
    fn card(&self) -> &Card {
        &self.card
    }

    fn settings(&self) -> &[Setting] {
        &self.settings
    }

    fn habits(&self, settings: &Settings) -> Habits {
        let h = habit(self.plant);
        let sort = self.plant.sort();
        Habits {
            draws: &[Draw::Area, Draw::Line, Draw::Spot],
            on_line: OnLine::Strew,
            on: match self.plant {
                LandPlant::Beachgrass => &[Matter::Sand, Matter::Soil, Matter::Gravel],
                // these hold on to bare rock too
                LandPlant::Moss
                | LandPlant::ResurrectionFern
                | LandPlant::HartsTongue
                | LandPlant::Maidenhair
                | LandPlant::SeaThrift
                | LandPlant::Mangrove
                | LandPlant::WaterLily
                | LandPlant::BeechLitter
                | LandPlant::OakLitter
                | LandPlant::Twigs => &[],
                _ => &[Matter::Soil, Matter::Sand, Matter::Gravel, Matter::Snow],
            },
            slope: [0.0, h.steepest_deg],
            depth: h.water_m,
            spacing: h.spacing_m * room(&self.style(settings)),
            size: h.size,
            levels: false,
            tilt: 1.0 - h.upright,
            turn: Turn::Any,
            clump: h.clump,
            variants: match sort {
                // a grown tree is a large mesh, and turned round it looks like another one
                Sort::Tree => 3,
                Sort::Shrub => 4,
                Sort::Fern | Sort::Flower => 6,
                Sort::Grass | Sort::Low | Sort::Litter => 8,
            },
            rank: match sort {
                Sort::Tree => 6,
                Sort::Shrub => 5,
                Sort::Fern => 3,
                Sort::Flower => 2,
                Sort::Grass => 1,
                Sort::Low => 0,
                Sort::Litter => -1,
            },
            fits_water: (self.plant == LandPlant::WaterLily).then_some(0.1),
            floats: false,
        }
    }

    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let mut style = self.style(ask.settings);
        if self.plant == LandPlant::WaterLily {
            style.water_m = ask.water_m.map(|m| m.clamp(0.05, 3.0));
        }
        let mut natural = style;
        natural.leaf_colour = None;
        natural.flower_colour = None;
        natural.wood_colour = None;
        let tree = matches!(self.plant.sort(), Sort::Tree | Sort::Shrub);
        let lods = match (tree, ask.draft) {
            (true, true) => &LandLod::ALL[1..2],
            (true, false) => &LandLod::ALL[..],
            (false, true) => &LandLod::ALL[..1],
            (false, false) => &LandLod::ALL[..3],
        };
        let levels: Vec<LandMesh> = lods.iter().map(|l| natural.grow(ask.seed, *l)).collect();
        let parts = GROUPS
            .iter()
            .filter_map(|g| part(&levels, g, &natural))
            .collect();
        let size = natural.times(Dial::Height).max(0.1);
        let mut grown = Grown::of(parts, (habit(self.plant).foot_m * size).max(0.01));
        grown.native = Some(Arc::new(LandGrown {
            style,
            seed: ask.seed,
            levels,
        }));
        Ok(grown)
    }

    fn warm_up(&self) {
        // the slowest ones find their tree when they are asked for it
        drop(Style::new(self.plant).grow(1, LandLod::Far));
    }
}

/// What is drawn as one part, and the colour setting that dyes it.
const GROUPS: [(&[Tissue], &str); 4] = [
    (&[Tissue::Leaf], LEAF),
    (&[Tissue::Petal], FLOWER),
    (&[Tissue::Wood], WOOD),
    (&[Tissue::Stem, Tissue::Sepal, Tissue::Heart], ""),
];

fn part(
    levels: &[LandMesh],
    (tissues, dye): &(&[Tissue], &'static str),
    style: &Style,
) -> Option<Part> {
    let lods: Vec<Lod> = levels.iter().map(|m| paint(m, tissues)).collect();
    // where only a coarse level has none, that level is empty and stays in its place
    if lods.iter().all(|l| l.indices.is_empty()) {
        return None;
    }
    let glow = levels[0]
        .vertices
        .iter()
        .filter(|v| tissues.contains(&v.tissue));
    let (sum, n) = glow.fold((0.0, 0), |(s, n), v| (s + v.glow, n + 1));
    let high = levels[0].bounds()[1].y.max(0.0);
    let mut skin = Skin::new(Skin::PAINT, 0).dyed(dye);
    skin.rough = style.rough(tissues[0]);
    skin.glow = sum / n.max(1) as f32;
    skin.sway = match style.plant().sort() {
        Sort::Tree | Sort::Shrub => (high * 0.012).min(0.35),
        Sort::Litter => 0.0,
        _ if matches!(style.plant(), LandPlant::Moss | LandPlant::Mushrooms) => 0.0,
        _ => (high * 0.10).min(0.12),
    };
    let mut part = Part::once(lods, skin);
    part.two_sided = tissues[0] != Tissue::Wood;
    Some(part)
}

/// One level: the triangles of these tissues, with the colour in `uv` and `aux`.
fn paint(mesh: &LandMesh, tissues: &[Tissue]) -> Lod {
    let mut new = vec![u32::MAX; mesh.vertices.len()];
    let mut out = Lod::default();
    for t in mesh.indices.chunks_exact(3) {
        if !tissues.contains(&mesh.vertices[t[0] as usize].tissue) {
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
    out.vertices.shrink_to_fit();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_bouquet::{Changes, Shelf};

    #[test]
    fn all_plants_stand_on_the_shelf_and_grow() {
        let mut shelf = Shelf::default();
        for k in kinds() {
            shelf.add_shared(k);
        }
        assert_eq!(shelf.iter().count(), LandPlant::ALL.len());
        for kind in shelf.iter() {
            let id = &kind.card().id;
            let all = kind.settings();
            let front = all.iter().filter(|s| s.front).count();
            assert!((3..=6).contains(&front), "{id}: {front}");
            for (i, s) in all.iter().enumerate() {
                assert!(all[..i].iter().all(|o| o.key != s.key), "{id} {}", s.key);
                assert_eq!(s.fit(&s.usual()), s.usual(), "{id} {}", s.key);
            }
            let usual = Settings::default();
            let mut ask = Ask::new(&usual, 7);
            ask.draft = true;
            let quick = kind.grow(&ask).expect("it grows");
            assert_eq!(quick.parts[0].lods.len(), 1);
            ask.draft = false;
            let g = kind.grow(&ask).expect("it grows");
            assert!(g.reach > 0.0 && g.foot > 0.0 && !g.parts.is_empty(), "{id}");
            let native = g
                .native
                .as_ref()
                .and_then(|n| n.downcast_ref::<LandGrown>());
            let native = native.expect("the plant itself");
            for (l, mesh) in native.levels.iter().enumerate() {
                let drawn: usize = g.parts.iter().map(|p| p.lods[l].indices.len()).sum();
                assert_eq!(drawn, mesh.indices.len(), "{id} level {l}");
            }
            // every colour a person can pick dyes something, and nothing waits for a missing one
            for s in all
                .iter()
                .filter(|s| matches!(s.kind, SettingKind::Colour { .. }))
            {
                assert!(
                    g.parts.iter().any(|p| p.skin.dye == s.key),
                    "{id} {}",
                    s.key
                );
                assert_eq!(s.changes, Changes::Look);
            }
            for p in g.parts.iter().filter(|p| !p.skin.dye.is_empty()) {
                assert!(
                    all.iter().any(|s| s.key == p.skin.dye),
                    "{id} {}",
                    p.skin.dye
                );
            }
        }
    }

    #[test]
    fn settings_reach_the_plant() {
        let kind = PlantKind::new(LandPlant::Birch);
        let mut set = Settings::default();
        let by = |key: &str| kind.settings.iter().find(|s| s.key == key).expect("a key");
        set.set(by("height"), &Value::Number(26.0));
        set.set(by(SEASON), &Value::Choice("autumn".into()));
        set.set(by(FINISH), &Value::Choice("frosted".into()));
        set.set(by(LEAF), &Value::Colour(Some([0.0, 0.0, 1.0])));
        let style = kind.style(&set);
        assert_eq!(style.get(Dial::Height), Some(26.0));
        assert_eq!(style.season, Season::Autumn);
        assert_eq!(style.finish, Some(Finish::Frosted));
        assert_eq!(style.leaf_colour, Some([0.0, 0.0, 1.0]));
        assert!(kind.habits(&set).spacing > kind.habits(&Settings::default()).spacing);
    }

    #[test]
    fn a_water_lily_reaches_the_surface() {
        let kind = PlantKind::new(LandPlant::WaterLily);
        let usual = Settings::default();
        let mut ask = Ask::new(&usual, 5);
        for deep in [0.3, 1.1] {
            ask.water_m = Some(deep);
            let high = kind.grow(&ask).expect("it grows").height;
            assert!((deep - 0.02..deep + 0.35).contains(&high), "{deep}: {high}");
        }
    }
}
