// SPDX-License-Identifier: MPL-2.0
//! The harbour set on the shelf of `foreplay_bouquet`. A level names a card and its settings; a
//! better builder behind the same card changes every place that uses it.

use crate::street::{self, StreetSpec, Thing};
use crate::lighthouse::{LighthouseSpec, lighthouse};
use crate::chapel::{self, ChapelSpec};
use crate::bridge::{CrossingSpec, crossing};
use crate::church::{ChurchSpec, church};
use crate::rampart::{Bit, RampartSpec, rampart};
use crate::sculpt::Relief;
use crate::house::{HouseSpec, Roof, Stair, Style, Trim, house};
use crate::{BuildingModel, Carrier, FountainSpec, Stuff, fountain};
use foreplay_bouquet::{Ask, Card, Draw, Family, Grown, Habits, Kind, Lod, OnLine, Part, Seat, Setting, Settings, Shelf, Skin, Turn, Vertex};
use std::sync::Arc;

/// Puts the whole set on a shelf.
pub fn stock(shelf: &mut Shelf) {
    shelf.add(FountainKind::new());
    shelf.add(HouseKind::new());
    shelf.add(ChurchKind::new());
    shelf.add(ChapelKind::new());
    shelf.add(LighthouseKind::new());
    shelf.add(BridgeKind::new());
    shelf.add(StreetKind::new());
    shelf.add(RampartKind::new());
}

/// Tints of glass: clear as a window pane, and lit from within. Other glass is dark.
pub const CLEAR: f32 = 0.9;
pub const GLOW: f32 = 0.5;
/// The panes of a street lamp.
pub const LAMP: f32 = 0.4;

/// The usual linear colour of a stuff, for tools that paint pieces plainly.
#[must_use]
pub fn plain_colour(s: Stuff, tint: f32) -> [f32; 3] {
    match s {
        Stuff::GlazedTile => {
            const GLAZE: [[f32; 3]; 4] = [[0.012, 0.055, 0.17], [0.015, 0.20, 0.31], [0.10, 0.40, 0.42], [0.70, 0.68, 0.60]];
            GLAZE[((tint * 4.0) as usize).min(3)]
        }
        Stuff::Bronze => [0.12, 0.20, 0.15],
        Stuff::Slate => [0.17, 0.225, 0.185],
        Stuff::StainedGlass => [0.03, 0.06, 0.09],
        Stuff::Lead => [0.17, 0.18, 0.19],
        Stuff::Travertine => [0.36, 0.31, 0.25],
        Stuff::Stucco if tint == chapel::BLUE => [0.03, 0.13, 0.42],
        Stuff::Stucco if tint == chapel::WHITE => [0.82, 0.82, 0.80],
        Stuff::Stucco => if tint > 0.5 { [0.70, 0.64, 0.53] } else { [0.62, 0.42, 0.24] },
        Stuff::PaintedWood => if tint < 0.25 { [0.05, 0.17, 0.12] } else if tint < 0.55 { [0.16, 0.07, 0.035] } else { [0.60, 0.57, 0.50] },
        Stuff::Glass if tint == LAMP => [1.0, 0.66, 0.30],
        Stuff::Glass if tint == GLOW => [1.0, 0.86, 0.55],
        Stuff::Verdigris => [0.17, 0.33, 0.27],
        Stuff::Granite => [0.36, 0.34, 0.31],
        Stuff::Glass => [0.03, 0.04, 0.05],
        Stuff::Terracotta => [0.42, 0.17, 0.08],
        Stuff::WroughtIron | Stuff::Dark => [0.02; 3],
        Stuff::Timber => street::wood(tint),
        Stuff::Cloth => street::cloth(tint),
        Stuff::Rope => [0.42, 0.34, 0.22],
        Stuff::Marble => [0.74, 0.73, 0.70],
        Stuff::CastIron => [0.022, 0.030, 0.026],
        Stuff::Mortar => [0.36, 0.34, 0.30],
        _ => [0.58, 0.51, 0.41],
    }
}

/// The pieces of a model as parts of a Bouquet thing.
#[must_use]
pub fn parts(model: &BuildingModel) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    // one part for each shape and colour
    let mut at = std::collections::BTreeMap::new();
    for p in &model.pieces {
        let shape = &model.shapes[p.shape as usize];
        let colour = plain_colour(shape.stuff, p.tint);
        let k = *at.entry((p.shape, colour.map(f32::to_bits))).or_insert_with(|| {
            let lods = shape
                .lods
                .iter()
                .map(|l| Lod {
                    vertices: l.mesh.vertices.iter().map(|v| Vertex { pos: v.pos, normal: v.normal, uv: [colour[0], colour[1]], aux: colour[2] }).collect(),
                    indices: l.mesh.indices.clone(),
                })
                .collect();
            let skin = if shape.stuff == Stuff::GlazedTile { Skin { rough: 0.25, ..Skin::new(Skin::PAINT, 0) } } else { Skin::new(Skin::PAINT, 0).dyed("colour") };
            out.push(Part { lods, skin, two_sided: false, seats: Vec::new() });
            out.len() - 1
        });
        out[k].seats.push(Seat { m: p.m, seed: p.seed, tint: p.tint });
    }
    out
}

struct FountainKind {
    card: Card,
    settings: Vec<Setting>,
}

impl FountainKind {
    fn new() -> Self {
        let dial = Setting::dial;
        let settings = vec![
            dial("radius", "Width", "from the middle to the edge of the basin", [1.6, 6.0], 2.55, "m").front(),
            dial("height", "Height", "how high the top bowl stands", [1.9, 7.0], 2.75, "m").front(),
            Setting::choice("carrier", "Middle", "what holds the bowls up", &[("dolphins", "Four dolphins"), ("column", "Leafy column")], "dolphins").front(),
            Setting::choice("basin", "Basin", "its shape seen from above", &[("lobed", "Four-leaf clover"), ("round", "Round")], "lobed").front(),
            Setting::count("bowls", "Bowls", "how many bowls over one another", [1, 4], 2),
            Setting::count("steps", "Steps", "steps round the basin", [0, 4], 2),
            dial("rim", "Rim", "how high the edge you can sit on is", [0.6, 1.2], 0.78, "m"),
            Setting::choice(
                "carving",
                "Carving",
                "what is carved round the basin",
                &[("waves", "Waves"), ("shells", "Shells"), ("braid", "Ribbons"), ("lobes", "Lobes"), ("flutes", "Flutes"), ("plain", "None")],
                "waves",
            ),
            dial("age", "Age", "fresh from the mason, or settled for centuries", [0.0, 1.0], 0.6, ""),
            Setting::colour("colour", "Colour", "colour of the stone"),
        ];
        let card = Card { id: "riviera.fountain".into(), name: "Carved fountain".into(), family: Family::Things, words: "water square plaza dolphin shell bowl basin stone italy harbour".into() };
        Self { card, settings }
    }
    fn spec(&self, ask: &Ask<'_>) -> FountainSpec {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let radius = of("radius");
        let column = s.choice(&self.settings, "carrier") == "column";
        let bowls = of("bowls") as u32;
        // enough room for what carries the first bowl, and between the bowls
        let least = if column { 2.4 } else { 2.1 } + 0.45 * f64::from(bowls - 1);
        FountainSpec {
            radius,
            rim: of("rim").max(0.13 * of("steps") + 0.45),
            lobes: if s.choice(&self.settings, "basin") == "round" { 0 } else { 4 },
            steps: of("steps") as u32,
            carrier: if column { Carrier::Column } else { Carrier::Dolphins },
            bowls,
            height: of("height").max(least),
            relief: match s.choice(&self.settings, "carving").as_str() {
                "shells" => Relief::Shells { pitch: 0.50 },
                "braid" => Relief::Braid { pitch: 0.52 },
                "lobes" => Relief::Lobes { pitch: 0.16 },
                "flutes" => Relief::Flutes { pitch: 0.12 },
                "plain" => Relief::Plain,
                _ => Relief::Waves { pitch: 0.38 },
            },
            stone: Stuff::Limestone,
            age: of("age"),
            seed: ask.seed,
        }
    }
}

impl Kind for FountainKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, settings: &Settings) -> Habits {
        Habits {
            draws: &[Draw::Spot],
            slope: [0.0, 12.0],
            spacing: 6.0 * settings.number(&self.settings, "radius"),
            levels: true,
            size: [1.0, 1.0],
            variants: 1,
            rank: 700,
            ..Habits::default()
        }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let f = fountain(&self.spec(ask));
        let mut grown = Grown::of(parts(&f.model), f.reach as f32);
        grown.native = Some(Arc::new(f));
        Ok(grown)
    }
}

/// Houses of the coast; `native` is a [`House`](crate::house::House).
struct HouseKind {
    card: Card,
    settings: Vec<Setting>,
}

impl HouseKind {
    fn new() -> Self {
        let dial = Setting::dial;
        let settings = vec![
            Setting::choice("style", "Style", "where on the coast it could stand", &[("hill", "Hill town"), ("harbour", "Harbour"), ("arcade", "Over arches"), ("white", "White cube")], "harbour").front(),
            dial("wide", "Width", "along the street", [3.0, 18.0], 7.0, "m").front(),
            dial("deep", "Depth", "from the street to the back", [3.0, 20.0], 8.0, "m"),
            Setting::count("floors", "Floors", "how many storeys", [1, 6], 3).front(),
            Setting::choice("roof", "Roof", "its shape", &[("any", "Surprise me"), ("hip", "Four slopes"), ("gable", "Two slopes"), ("front", "Gable to the street"), ("terrace", "Terrace")], "any").front(),
            Setting::choice("trim", "Trim", "what frames the windows", &[("any", "Surprise me"), ("bare", "Nothing"), ("band", "Painted band"), ("frame", "Carved frame"), ("hood", "Little roofs")], "any"),
            dial("sunk", "Footing", "how far its walls go down under the floor", [0.1, 12.0], 0.5, "m"),
            Setting::switch("left", "Left free", "nothing is built against its left side", true),
            Setting::switch("right", "Right free", "nothing is built against its right side", true),
            Setting::switch("back", "Back free", "nothing is built against its back", true),
            Setting::switch("annex", "Shed", "an outbuilding without a front door", false),
            Setting::choice("stair", "Outside stair", "up to a door on the first floor", &[("none", "None"), ("left", "Left"), ("right", "Right")], "none"),
            dial("street", "Street", "height of the street at the foot of that stair", [-6.0, 1.0], -0.17, "m"),
        ];
        let card = Card { id: "riviera.house".into(), name: "Coast house".into(), family: Family::Buildings, words: "building home villa shutters balcony arcade shop harbour town italy greece white".into() };
        Self { card, settings }
    }
    fn spec(&self, ask: &Ask<'_>) -> HouseSpec {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let any = |k| s.choice(&self.settings, k);
        let style = match any("style").as_str() {
            "hill" => Style::Hill,
            "arcade" => Style::Arcade,
            "white" => Style::White,
            _ => Style::Harbour,
        };
        let mut h = HouseSpec::new(style, of("wide"), of("deep"), of("floors") as u32, ask.seed);
        h.roof = match any("roof").as_str() {
            "hip" => Roof::Hip,
            "gable" => Roof::Gable,
            "front" => Roof::GableFront,
            "terrace" => Roof::Terrace,
            _ => h.roof,
        };
        h.trim = match any("trim").as_str() {
            "bare" => Trim::Bare,
            "band" => Trim::Band,
            "frame" => Trim::Frame,
            "hood" => Trim::Hood,
            _ => h.trim,
        };
        h.sunk = of("sunk");
        h.open = ["left", "right", "back"].map(|k| s.on(&self.settings, k));
        h.annex = s.on(&self.settings, "annex");
        let stair = any("stair");
        h.stair = (stair != "none" && h.floors > 1).then(|| Stair { left: stair == "left", ground: of("street") });
        h
    }
}

impl Kind for HouseKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, settings: &Settings) -> Habits {
        Habits {
            draws: &[Draw::Spot, Draw::Line, Draw::Area],
            on_line: OnLine::Row,
            slope: [0.0, 24.0],
            spacing: settings.number(&self.settings, "wide") + 1.0,
            size: [1.0, 1.0],
            turn: Turn::ToWay,
            clump: 0.0,
            variants: 4,
            rank: 800,
            levels: true,
            ..Habits::default()
        }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let spec = self.spec(ask);
        let h = house(&spec);
        let mut grown = Grown::of(parts(&h.model), (0.5 * spec.wide.hypot(spec.deep)) as f32);
        grown.native = Some(Arc::new(h));
        Ok(grown)
    }
}

/// The banded church; `native` is a [`Structure`](crate::church::Structure).
struct ChurchKind {
    card: Card,
    settings: Vec<Setting>,
}

impl ChurchKind {
    fn new() -> Self {
        let settings = vec![
            Setting::switch("tower", "Bell tower", "a tall tower with bells beside it", true).front(),
            Setting::dial("tower_h", "Tower height", "up to the tip of its tiled spire", [27.0, 44.0], 33.4, "m").front(),
            Setting::switch("dome", "Dome", "a tiled dome where the arms cross", true).front(),
            Setting::switch("bands", "Green bands", "thin courses of green stone between the pale ones", true).front(),
            Setting::count("petals", "Rose window", "how many petals it has", [6, 16], 12),
            Setting::dial("sunk", "Footing", "how far its walls go down under the ground", [0.1, 8.0], 0.8, "m"),
        ];
        let card = Card { id: "riviera.church".into(), name: "Banded church".into(), family: Family::Buildings, words: "church cathedral dome bell tower campanile rose window stone tiles italy town square".into() };
        Self { card, settings }
    }
}

impl Kind for ChurchKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 24.0], spacing: 34.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 850, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let c = church(&ChurchSpec {
            sunk: of("sunk"),
            bands: s.on(&self.settings, "bands"),
            dome: s.on(&self.settings, "dome"),
            tower: s.on(&self.settings, "tower"),
            petals: of("petals") as u32,
            tower_h: of("tower_h"),
            seed: ask.seed,
        });
        let mut grown = Grown::of(parts(&c.model), 16.0);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct ChapelKind {
    card: Card,
    settings: Vec<Setting>,
}

impl ChapelKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("style", "Style", "what it is built like", &[("stone", "Plaster, stone and tiles"), ("white", "White walls and a blue dome")], "stone").front(),
            Setting::dial("wide", "Width", "from wall to wall", [5.4, 8.0], 5.8, "m").front(),
            Setting::dial("deep", "Length", "from the door to the back wall", [7.0, 14.0], 9.2, "m").front(),
            Setting::dial("high", "Wall height", "up to the eaves", [4.7, 6.5], 4.9, "m"),
            Setting::count("bells", "Bells", "how many hang over the front", [1, 3], 2),
            Setting::dial("sunk", "Footing", "how far its walls go down under the floor", [0.1, 8.0], 3.0, "m"),
        ];
        let card = Card { id: "riviera.chapel".into(), name: "Small chapel".into(), family: Family::Buildings, words: "chapel church bells blue dome white greek island harbour italy".into() };
        Self { card, settings }
    }
}

impl Kind for ChapelKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 24.0], spacing: 14.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 820, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let c = chapel::chapel(&ChapelSpec {
            white: s.choice(&self.settings, "style") == "white",
            wide: of("wide"),
            deep: of("deep"),
            high: of("high"),
            sunk: of("sunk"),
            bells: of("bells") as u32,
            seed: ask.seed,
        });
        let mut grown = Grown::of(parts(&c.model), 7.0);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct LighthouseKind {
    card: Card,
    settings: Vec<Setting>,
}

impl LighthouseKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("shaft", "Height", "from its foot to the gallery", [7.0, 30.0], 14.0, "m").front(),
            Setting::count("bands", "Bands", "green bands side by side", [0, 5], 2).front(),
            Setting::dial("turns", "Winding", "how often a band goes round", [0.0, 4.0], 1.25, "").front(),
            Setting::dial("sunk", "Footing", "how far its foot goes down under the ground", [0.1, 8.0], 2.5, "m"),
        ];
        let card = Card { id: "riviera.lighthouse".into(), name: "Banded lighthouse".into(), family: Family::Buildings, words: "lighthouse tower lantern light sea coast harbour beacon stone".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure).
impl Kind for LighthouseKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 24.0], spacing: 30.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 840, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let c = lighthouse(&LighthouseSpec { shaft: of("shaft"), bands: of("bands") as u32, turns: of("turns"), sunk: of("sunk"), seed: ask.seed });
        let mut grown = Grown::of(parts(&c.model), 6.0);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct BridgeKind {
    card: Card,
    settings: Vec<Setting>,
}

impl BridgeKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("long", "River", "from bank to bank", [6.0, 70.0], 29.5, "m").front(),
            Setting::dial("high", "Height", "how high the road lies over the water", [1.8, 9.0], 3.0, "m").front(),
            Setting::dial("wide", "Width", "over its walls", [3.0, 13.0], 8.8, "m").front(),
            Setting::dial("approach", "Ends", "how far its walls go on over the land", [2.0, 20.0], 6.0, "m"),
            Setting::dial("sunk", "Footing", "how far its piers go down under the water", [0.5, 5.0], 2.6, "m"),
        ];
        let card = Card { id: "riviera.bridge".into(), name: "Low stone bridge".into(), family: Family::Buildings, words: "bridge river stone arches crossing road old".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure); the water is its height 0.
impl Kind for BridgeKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 24.0], spacing: 50.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 860, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let c = crossing(&CrossingSpec { long: of("long"), high: of("high"), wide: of("wide"), approach: of("approach"), sunk: of("sunk"), seed: ask.seed })?;
        let mut grown = Grown::of(parts(&c.model), 21.0);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct RampartKind {
    card: Card,
    settings: Vec<Setting>,
}

impl RampartKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("part", "Part", "which part of a town wall", &[("wall", "A bay of wall"), ("tower", "Tower"), ("gate", "Gatehouse")], "tower").front(),
            Setting::dial("high", "Height", "from the ground to the walk on top", [6.0, 24.0], 11.0, "m").front(),
            Setting::dial("long", "Length", "how long a bay of wall is", [4.0, 12.0], 7.0, "m").front(),
            Setting::count("sides", "Sides", "how many sides a tower has", [4, 16], 12).front(),
            Setting::dial("radius", "Tower size", "from its middle to its sides", [2.4, 8.0], 4.2, "m"),
            Setting::switch("roof", "Roof", "a tiled roof over an open storey", false),
            Setting::dial("drop", "Slope", "how much lower the land lies outside", [0.0, 12.0], 1.5, "m"),
            Setting::dial("sunk", "Footing", "how far its walls go down under the ground", [0.1, 8.0], 1.5, "m"),
        ];
        let card = Card { id: "riviera.rampart".into(), name: "Town wall".into(), family: Family::Buildings, words: "wall tower gate castle fort rampart battlement medieval town stone".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure).
impl Kind for RampartKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 30.0], spacing: 12.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 850, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let bit = match s.choice(&self.settings, "part").as_str() {
            "wall" => Bit::Bay,
            "gate" => Bit::Gate,
            _ => Bit::Tower,
        };
        // the arch of the gate needs room over it
        let high = if bit == Bit::Gate { of("high").max(10.5) } else { of("high") };
        let c = rampart(&RampartSpec {
            bit,
            long: of("long"),
            high,
            drop: of("drop"),
            sunk: of("sunk"),
            sides: of("sides") as u32,
            radius: of("radius"),
            roof: s.on(&self.settings, "roof"),
            seed: ask.seed,
        });
        let mut grown = Grown::of(parts(&c.model), of("radius") as f32 + 1.0);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

const THINGS: [(&str, &str); 11] = [
    ("lamp", "Street lamp"),
    ("walllamp", "Lamp on a wall"),
    ("bench", "Bench of iron and wood"),
    ("stonebench", "Stone bench"),
    ("cafe", "Café table"),
    ("shadedcafe", "Café table with a parasol"),
    ("parasol", "Beach parasol"),
    ("barrel", "Barrel"),
    ("crate", "Crate"),
    ("bollard", "Bollard"),
    ("lifebuoy", "Lifebuoy"),
];

/// Small things of the street; `native` is the plain `BuildingModel`.
struct StreetKind {
    card: Card,
    settings: Vec<Setting>,
}

impl StreetKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("thing", "Thing", "what stands here", &THINGS, "lamp").front(),
            Setting::dial("high", "Height", "how high a lamp hangs, or how tall a barrel is", [0.5, 5.0], 3.6, "m").front(),
            Setting::count("chairs", "Chairs", "how many stand round a table", [0, 6], 4),
        ];
        let card = Card { id: "riviera.street".into(), name: "Street things".into(), family: Family::Buildings, words: "lamp lantern bench cafe table chair parasol umbrella barrel crate bollard lifebuoy street square quay harbour beach".into() };
        Self { card, settings }
    }
}

impl Kind for StreetKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot, Draw::Line], slope: [0.0, 20.0], spacing: 6.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 3, rank: 300, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let name = s.choice(&self.settings, "thing");
        let thing = Thing::ALL[THINGS.iter().position(|t| t.0 == name).ok_or("no such thing")?];
        let high = f64::from(s.number(&self.settings, "high"));
        let high = match thing {
            Thing::Lamp => high.max(2.4),
            Thing::Barrel => high.min(1.4),
            _ => high,
        };
        let m = street::street(&StreetSpec { thing, high, chairs: s.number(&self.settings, "chairs") as u32, seed: ask.seed });
        let mut grown = Grown::of(parts(&m), if matches!(thing, Thing::Cafe | Thing::ShadedCafe) { 1.6 } else { 0.6 });
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fountain, church::Structure, house::House};
    use foreplay_bouquet::{SettingKind, Value};

    #[test]
    fn every_dial_can_go_to_both_ends() {
        let mut shelf = Shelf::default();
        stock(&mut shelf);
        for k in shelf.iter() {
            for high in [false, true] {
                let mut s = Settings::default();
                for x in k.settings() {
                    match &x.kind {
                        SettingKind::Dial(d) => s.set(x, &Value::Number(if high { d.highest } else { d.lowest })),
                        SettingKind::Choice { .. } if high => {
                            if x.key == "carrier" {
                                s.set(x, &Value::Choice("column".into()));
                            }
                        },
                        _ => {}
                    }
                }
                let g = k.grow(&Ask::new(&s, 5)).unwrap();
                assert!(g.foot > 0.5 && g.height > 1.0 && g.reach.is_finite());
                let native = g.native.unwrap();
                let model = native.downcast_ref::<Fountain>().map(|f| &f.model).or_else(|| native.downcast_ref::<House>().map(|h| &h.model)).or_else(|| native.downcast_ref::<Structure>().map(|c| &c.model)).or_else(|| native.downcast_ref::<BuildingModel>()).unwrap();
                assert!(model.pieces.iter().all(|p| p.m.iter().flatten().all(|x| x.is_finite())));
            }
        }
    }
}
