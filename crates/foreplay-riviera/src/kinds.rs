// SPDX-License-Identifier: MPL-2.0
//! The harbour set on the shelf of `foreplay_bouquet`. A level names a card and its settings; a
//! better builder behind the same card changes every place that uses it.

use crate::beach::{self, HutSpec, WatchSpec};
use crate::boat::{self, BoatSpec, Sort};
use crate::buoy::{Mark, buoy};
use crate::pot::{Pot, pot};
use crate::{paving, sea_door, tube};
use crate::quay::{self, Bay, Left, QuaySpec};
use crate::jetty::{BoathouseSpec, JettySpec, boathouse, jetty};
use crate::street::{self, StreetSpec, Thing};
use crate::lighthouse::{LighthouseSpec, lighthouse};
use crate::chapel::{self, ChapelSpec};
use crate::bridge::{CrossingSpec, crossing};
use crate::church::{ChurchSpec, church};
use crate::lookout::{LookoutSpec, lookout};
use crate::mill::{MillSpec, mill};
use crate::bunker::{BunkerSpec, bunker};
use crate::terrace::{TerraceSpec, path_wall, terrace};
use crate::spire::{SpireSpec, spire};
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
    shelf.add(BoatKind::new());
    shelf.add(JettyKind::new());
    shelf.add(QuayKind::new());
    shelf.add(PavingKind::new());
    shelf.add(BuoyKind::new());
    shelf.add(PotKind::new());
    shelf.add(TubeKind::new());
    shelf.add(HallKind::new());
    shelf.add(SeaDoorKind::new());
    shelf.add(BeachKind::new());
    shelf.add(BoathouseKind::new());
    shelf.add(RampartKind::new());
    shelf.add(MillKind::new());
    shelf.add(LookoutKind::new());
    shelf.add(SpireKind::new());
    shelf.add(TerraceKind::new());
    shelf.add(PathWallKind::new());
    shelf.add(BunkerKind::new());
    shelf.add(HospitalKind::new());
}

/// Tints of glass: clear as a window pane, and lit from within. Other glass is dark.
pub const CLEAR: f32 = 0.9;
pub const GLOW: f32 = 0.5;
/// Clear glass under the sea whose `uv` counts panes: a wall, a floor, and a ring or blade of it.
pub const PANE: f32 = 0.92;
pub const DECK: f32 = 0.94;
pub const EDGE: f32 = 0.96;
/// The panes of a street lamp.
pub const LAMP: f32 = 0.4;
/// The red lamp of a mast.
pub const SIGNAL: f32 = 0.2;
/// Tint of a pale blue seam of light.
pub const ICE: f32 = 0.6;
/// Steel painted red; other steel is pale grey.
pub const RED: f32 = 0.8;
/// Steel painted a deep sea green.
pub const TEAL: f32 = 0.55;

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
        Stuff::Glass if tint == ICE => [0.06, 1.5, 2.4],
        Stuff::Aluminium => if tint > 0.75 { [0.17, 0.18, 0.19] } else if tint > 0.25 { [0.065, 0.07, 0.075] } else { [0.11, 0.115, 0.125] },
        Stuff::Concrete => [0.38, 0.37, 0.35],
        Stuff::Glass if tint == SIGNAL => [1.0, 0.05, 0.03],
        Stuff::Steel if tint == RED => [0.40, 0.045, 0.028],
        Stuff::Steel if tint == TEAL => [0.035, 0.125, 0.115],
        Stuff::Steel => [0.62, 0.62, 0.59],
        Stuff::Zinc => [0.36, 0.37, 0.37],
        Stuff::Glass if tint == LAMP => [1.0, 0.66, 0.30],
        Stuff::Glass if tint == GLOW => [1.0, 0.86, 0.55],
        Stuff::Verdigris => [0.17, 0.33, 0.27],
        Stuff::Granite => [0.36, 0.34, 0.31],
        Stuff::Paving => [0.33, 0.33, 0.31],
        Stuff::Plaster => [0.70, 0.69, 0.655],
        Stuff::Glass => [0.03, 0.04, 0.05],
        Stuff::Terracotta => [0.42, 0.17, 0.08],
        Stuff::WroughtIron | Stuff::Dark => [0.02; 3],
        Stuff::PaintedSteel => crate::boat::paint(tint),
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

/// What the card `riviera.house` builds from these settings.
#[must_use]
pub fn house_spec(settings: &Settings, seed: u64) -> HouseSpec {
    HouseKind::new().spec(&Ask::new(settings, seed))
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

struct BunkerKind {
    card: Card,
    settings: Vec<Setting>,
}

impl BunkerKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("half", "Door", "from the middle of the door to its side", [1.8, 6.0], 4.8, "m").front(),
            Setting::dial("high", "Height", "of the wall", [7.0, 18.0], 12.0, "m").front(),
            Setting::dial("deep", "Depth", "how far the walls run back into the rock", [3.0, 18.0], 12.0, "m"),
            Setting::dial("court", "Forecourt", "how far the slabs reach out before the door", [0.0, 24.0], 12.4, "m").front(),
            Setting::dial("sunk", "Footing", "how far the forecourt's edge goes down under the ground", [0.1, 8.0], 1.5, "m"),
        ];
        let card = Card { id: "riviera.bunker".into(), name: "Steel door in a cliff".into(), family: Family::Buildings, words: "bunker vault blast door steel cliff mine gate lock rivets".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure).
impl Kind for BunkerKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 90.0], spacing: 60.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 832, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let c = bunker(&BunkerSpec { half: of("half"), high: of("high"), deep: of("deep"), court: of("court"), sunk: of("sunk"), seed: ask.seed });
        let mut grown = Grown::of(parts(&c.model), of("half") as f32 + 6.0);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct HospitalKind {
    card: Card,
    settings: Vec<Setting>,
}

impl HospitalKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("court", "Forecourt", "how far the slabs reach out before the door", [0.0, 16.0], 8.0, "m").front(),
            Setting::dial("sunk", "Footing", "how far its walls go down under the ground", [0.1, 8.0], 0.9, "m"),
        ];
        let card = Card { id: "riviera.hospital".into(), name: "Small hospital".into(), family: Family::Buildings, words: "hospital clinic doctor nurse ward bed operating theatre waiting room medicine sick harbour".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure); who may sit, stand and lie where is
/// `hospital::spots()`.
impl Kind for HospitalKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 6.0], spacing: 200.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 833, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let of = |k| f64::from(ask.settings.number(&self.settings, k));
        let c = crate::hospital::hospital(&crate::hospital::HospitalSpec { court: of("court"), sunk: of("sunk"), seed: ask.seed });
        let mut grown = Grown::of(parts(&c.model), 12.0);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct TerraceKind {
    card: Card,
    settings: Vec<Setting>,
}

impl TerraceKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("wide", "Width", "along the house", [3.0, 16.0], 8.4, "m").front(),
            Setting::dial("deep", "Depth", "out from the house", [2.5, 8.0], 4.6, "m").front(),
            Setting::count("pillars", "Pillars", "how many white pillars carry the vine", [2, 9], 4).front(),
            Setting::switch("lamps", "Lamps", "strings of small lamps between the pillars", true),
            Setting::dial("sunk", "Footing", "how far its walls go down from the floor", [0.1, 8.0], 1.0, "m"),
        ];
        let card = Card { id: "riviera.terrace".into(), name: "Taverna terrace".into(), family: Family::Buildings, words: "taverna pergola vine terrace pillars grill amphora pebbles greek".into() };
        Self { card, settings }
    }
}

impl Kind for TerraceKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 12.0], spacing: 12.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 2, rank: 700, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let model = terrace(&TerraceSpec { wide: of("wide"), deep: of("deep"), pillars: of("pillars") as u32, sunk: of("sunk"), lamps: s.on(&self.settings, "lamps"), seed: ask.seed });
        let mut grown = Grown::of(parts(&model), of("wide").max(of("deep")) as f32 * 0.6);
        grown.native = Some(Arc::new(model));
        Ok(grown)
    }
}

struct PathWallKind {
    card: Card,
    settings: Vec<Setting>,
}

impl PathWallKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("long", "Length", "from end to end", [0.5, 12.0], 6.0, "m").front(),
            Setting::dial("high", "Height", "over the path", [0.3, 2.0], 0.7, "m").front(),
            Setting::dial("climb", "Climb", "how much higher its far end stands", [-6.0, 6.0], 0.0, "m"),
            Setting::dial("sunk", "Footing", "how far it goes down under the path", [0.1, 8.0], 0.5, "m"),
        ];
        let card = Card { id: "riviera.pathwall".into(), name: "White path wall".into(), family: Family::Buildings, words: "wall low white plaster path parapet greek cliff".into() };
        Self { card, settings }
    }
}

impl Kind for PathWallKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 30.0], spacing: 6.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 3, rank: 600, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let of = |k| f64::from(ask.settings.number(&self.settings, k));
        let model = path_wall(of("long"), of("climb"), of("high"), of("sunk"), ask.seed);
        let mut grown = Grown::of(parts(&model), of("long") as f32 * 0.5);
        grown.native = Some(Arc::new(model));
        Ok(grown)
    }
}

struct SpireKind {
    card: Card,
    settings: Vec<Setting>,
}

impl SpireKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("high", "Height", "from its foot to the gallery", [10.0, 60.0], 34.0, "m").front(),
            Setting::dial("radius", "Width", "from its middle to the pipes at the foot", [1.2, 4.5], 2.4, "m").front(),
            Setting::count("storeys", "Storeys", "how many waists it has", [1, 7], 4).front(),
            Setting::count("dishes", "Dishes", "how many dishes hang on it", [0, 6], 3),
            Setting::dial("sunk", "Footing", "how far its plinth goes down under the ground", [0.1, 8.0], 1.5, "m"),
        ];
        let card = Card { id: "riviera.spire".into(), name: "Weather mast".into(), family: Family::Buildings, words: "mast tower steel weather radio antenna dish lattice wind".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure).
impl Kind for SpireKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 24.0], spacing: 40.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 834, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let c = spire(&SpireSpec { high: of("high"), radius: of("radius"), storeys: of("storeys") as u32, dishes: of("dishes") as u32, sunk: of("sunk"), seed: ask.seed });
        let mut grown = Grown::of(parts(&c.model), of("radius") as f32 + 1.3);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct LookoutKind {
    card: Card,
    settings: Vec<Setting>,
}

const FEET: [&str; 4] = ["foot1", "foot2", "foot3", "foot4"];

impl LookoutKind {
    fn new() -> Self {
        let mut settings = vec![Setting::dial("high", "Height", "from the ground to the deck", [5.2, 32.0], 18.2, "m").front()];
        settings.extend(FEET.iter().zip(["Foot back left", "Foot back right", "Foot front right", "Foot front left"]).map(|(k, n)| Setting::dial(k, n, "how much higher the ground lies there", [0.0, 4.0], 0.0, "m")));
        let card = Card { id: "riviera.lookout".into(), name: "Lookout tower".into(), family: Family::Buildings, words: "lookout tower fire watch wood timber cabin stairs view hill forest".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure).
impl Kind for LookoutKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 24.0], spacing: 30.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 835, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let of = |k| f64::from(ask.settings.number(&self.settings, k));
        let c = lookout(&LookoutSpec { high: of("high"), ground: FEET.map(of), seed: ask.seed });
        let mut grown = Grown::of(parts(&c.model), 5.2);
        grown.native = Some(Arc::new(c));
        Ok(grown)
    }
}

struct MillKind {
    card: Card,
    settings: Vec<Setting>,
}

impl MillKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("high", "Height", "from the ground to its cap", [5.0, 12.0], 7.2, "m").front(),
            Setting::dial("radius", "Size", "from its middle to its wall", [2.0, 4.0], 2.6, "m").front(),
            Setting::count("sails", "Sails", "how many spars turn in the wind", [6, 12], 10).front(),
            Setting::dial("reach", "Reach", "how long a spar is", [3.5, 7.0], 5.6, "m"),
            Setting::dial("set", "Under sail", "how many sails are set; the others are rolled up", [0.0, 1.0], 0.7, "").front(),
            Setting::dial("sunk", "Footing", "how far its wall goes down under the ground", [0.1, 8.0], 1.2, "m"),
        ];
        let card = Card { id: "riviera.mill".into(), name: "White windmill".into(), family: Family::Buildings, words: "windmill mill sails white greek island hill wind".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure).
impl Kind for MillKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot, Draw::Line], slope: [0.0, 24.0], spacing: 16.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 3, rank: 830, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        // the sails must not touch the ground
        let c = mill(&MillSpec { high: of("high"), radius: of("radius"), sails: of("sails") as u32, reach: of("reach").min(of("high") + 0.3), set: of("set"), sunk: of("sunk"), seed: ask.seed });
        let mut grown = Grown::of(parts(&c.model), of("radius") as f32 + 0.8);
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

const THINGS: [(&str, &str); 14] = [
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
    ("canopyframe", "Iron frame of a station roof"),
    ("hanginglamp", "Hanging lantern"),
    ("settle", "Benches back to back"),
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
        let card = Card { id: "riviera.street".into(), name: "Street things".into(), family: Family::Buildings, words: "lamp lantern bench cafe table chair parasol umbrella barrel crate bollard lifebuoy station platform canopy column street square quay harbour beach".into() };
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

const BOATS: [(&str, &str); 5] = [("rowing", "Rowing boat"), ("fishing", "Fishing boat"), ("runabout", "Wooden speedboat"), ("sloop", "Sailing boat"), ("yacht", "Old motor yacht")];

struct BoatKind {
    card: Card,
    settings: Vec<Setting>,
}

impl BoatKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("sort", "Boat", "what sort of boat", &BOATS, "fishing").front(),
            Setting::count("paint", "Paint", "which colours it is painted in", [0, 5], 0).front(),
            Setting::dial("size", "Size", "against the usual length of its sort", [0.8, 1.3], 1.0, "").front(),
        ];
        let card = Card { id: "riviera.boat".into(), name: "Boats".into(), family: Family::Buildings, words: "boat ship rowing fishing speedboat runabout sail sloop yacht harbour sea water".into() };
        Self { card, settings }
    }
}

impl Kind for BoatKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot, Draw::Line], slope: [0.0, 90.0], spacing: 12.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 3, rank: 300, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let name = s.choice(&self.settings, "sort");
        let sort = Sort::ALL[BOATS.iter().position(|b| b.0 == name).ok_or("no such boat")?];
        let size = f64::from(s.number(&self.settings, "size"));
        let m = boat::boat(&BoatSpec { sort, size, paint: s.number(&self.settings, "paint") as u32, seed: ask.seed });
        let mut grown = Grown::of(parts(&m), (sort.long() * size * 0.5) as f32);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

const BEACH: [(&str, &str); 6] = [("hut", "Surf hut"), ("watch", "Lifeguard tower"), ("rack", "Rack of surfboards"), ("board", "Surfboard in the sand"), ("lounger", "Lounger"), ("towel", "Towel")];

struct BeachKind {
    card: Card,
    settings: Vec<Setting>,
}

impl BeachKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("thing", "Thing", "what stands on the beach", &BEACH, "lounger").front(),
            Setting::dial("high", "Height", "of the tower's floor", [1.8, 4.0], 2.75, "m").front(),
            Setting::dial("drop", "Steps", "from the hut's deck down to the sand", [0.2, 2.6], 0.7, "m"),
            Setting::dial("sunk", "Footing", "how far posts go down under the middle", [0.3, 5.0], 1.2, "m"),
            Setting::dial("ramp", "Ramp", "its foot over or under the sand at the tower's middle", [-1.5, 1.5], 0.0, "m"),
            Setting::count("walls", "Walls", "which paint the hut has", [0, 9], 2),
            Setting::count("shutters", "Shutters", "which paint the hut's shutters have", [0, 9], 4),
        ];
        let card = Card { id: "riviera.beach".into(), name: "Surf beach".into(), family: Family::Buildings, words: "beach surf hut bar cafe lifeguard tower surfboard rack lounger deck chair towel sand".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure) or, for what is small, a
/// [`BuildingModel`]; the sea is towards the front, and the hut's deck is its height 0.
impl Kind for BeachKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, s: &Settings) -> Habits {
        let (spacing, variants) = match s.choice(&self.settings, "thing").as_str() {
            "hut" => (18.0, 1),
            "watch" => (60.0, 1),
            "rack" => (5.0, 2),
            _ => (2.4, 5),
        };
        Habits { draws: &[Draw::Spot, Draw::Line], slope: [0.0, 14.0], spacing, size: [1.0, 1.0], turn: Turn::ToWay, variants, rank: 280, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let house = |h: crate::church::Structure, foot: f32| {
            let mut grown = Grown::of(parts(&h.model), foot);
            grown.native = Some(Arc::new(h));
            grown
        };
        let small = |m: BuildingModel, foot: f32| {
            let mut grown = Grown::of(parts(&m), foot);
            grown.native = Some(Arc::new(m));
            grown
        };
        Ok(match s.choice(&self.settings, "thing").as_str() {
            "hut" => house(beach::hut(&HutSpec { drop: of("drop"), sunk: of("sunk"), paint: ["walls", "shutters"].map(|k| s.number(&self.settings, k) as usize), seed: ask.seed, ..HutSpec::default() }), 7.5),
            "watch" => house(beach::watchtower(&WatchSpec { high: of("high"), sunk: of("sunk"), ramp: of("ramp"), seed: ask.seed }), 2.2),
            "rack" => small(beach::rack(ask.seed), 1.6),
            "board" => small(beach::standing_board(ask.seed), 0.3),
            "lounger" => small(beach::lounger(ask.seed), 1.0),
            "towel" => small(beach::towel(ask.seed), 0.9),
            other => return Err(format!("no {other} on this beach")),
        })
    }
}

const QUAY: [(&str, &str); 6] = [("plain", "Quay"), ("steps", "Steps to the water"), ("landing", "Landing of a jetty"), ("coil", "Coil of rope"), ("line", "Mooring line"), ("net", "Heap of nets")];

struct QuayKind {
    card: Card,
    settings: Vec<Setting>,
}

impl QuayKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("part", "Part", "a stretch of the quay, or what lies on it", &QUAY, "plain").front(),
            Setting::dial("long", "Length", "of this stretch", [2.0, 12.0], 6.0, "m").front(),
            Setting::dial("inner", "Paving", "from its middle line to the kerb", [1.5, 12.0], 5.0, "m").front(),
            Setting::dial("outer", "Edge", "from its middle line to the face of the wall", [1.0, 5.0], 2.0, "m"),
            Setting::dial("high", "Height", "of the paving over the water", [0.6, 3.5], 1.7, "m"),
            Setting::dial("deep", "Depth", "of the wall's foot under the paving", [1.0, 12.0], 2.6, "m"),
            Setting::switch("start", "Start seen", "nothing stands before its start", false),
            Setting::switch("finish", "End seen", "nothing stands behind its end", false),
        ];
        let card = Card { id: "riviera.quay".into(), name: "Stone quay".into(), family: Family::Buildings, words: "quay harbour wall paving slabs steps water coping rope coil net mooring promenade".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`]; it runs along +x from the origin with the sea towards +z.
impl Kind for QuayKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot, Draw::Line], slope: [0.0, 90.0], spacing: 6.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 5, rank: 540, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let bay = |bay| {
            quay::quay(&QuaySpec { bay, long: of("long"), inner: of("inner"), outer: of("outer"), high: of("high"), deep: of("deep"), ends: ["start", "finish"].map(|k| s.on(&self.settings, k)), seed: ask.seed })
        };
        let (m, foot) = match s.choice(&self.settings, "part").as_str() {
            "plain" => (bay(Bay::Plain), of("long")),
            "steps" => (bay(Bay::Steps), of("long")),
            "landing" => (bay(Bay::Landing), of("long")),
            "coil" => (quay::left(Left::Coil, of("high"), ask.seed), 0.5),
            "line" => (quay::left(Left::Line, of("high"), ask.seed), 0.5),
            "net" => (quay::left(Left::Net, of("high"), ask.seed), 1.3),
            other => return Err(format!("no {other} on this quay")),
        };
        let mut grown = Grown::of(parts(&m), foot as f32);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

const PAVING: [(&str, &str); 4] = [("sun", "Round square with a sun"), ("lane", "Lane"), ("white", "White village's square"), ("tread", "Tread of a white lane")];

struct PavingKind {
    card: Card,
    settings: Vec<Setting>,
}

impl PavingKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("part", "Paving", "what is paved", &PAVING, "sun").front(),
            Setting::dial("radius", "Radius", "of a round square", [3.0, 24.0], 12.0, "m").front(),
            Setting::dial("inner", "Middle", "radius left free for a fountain or a tree", [0.5, 6.0], 3.0, "m"),
            Setting::dial("long", "Length", "of a lane, or of one tread", [0.3, 60.0], 10.0, "m").front(),
            Setting::dial("wide", "Width", "of a lane", [1.0, 8.0], 3.0, "m").front(),
            Setting::dial("drop", "Edge", "how far a tread's white edge goes down", [0.1, 3.0], 0.4, "m"),
        ];
        let card = Card { id: "riviera.paving".into(), name: "Paved square and lanes".into(), family: Family::Buildings, words: "paving square plaza piazza lane steps flagstones slabs whitewash village".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`]; what is walked on is its height 0.
impl Kind for PavingKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 12.0], spacing: 20.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 5, rank: 200, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let (m, foot) = match s.choice(&self.settings, "part").as_str() {
            "sun" => (paving::sun_square(of("radius"), of("inner").min(of("radius") - 1.5), ask.seed), of("radius")),
            "lane" => (paving::lane(of("long"), of("wide"), ask.seed), of("long")),
            "white" => (paving::white_square(of("radius"), ask.seed), of("radius")),
            "tread" => (paving::tread(of("long"), of("wide"), of("drop"), ask.seed), of("wide") * 0.5),
            other => return Err(format!("no {other} to pave")),
        };
        let mut grown = Grown::of(parts(&m), foot as f32);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

const MARKS: [(&str, &str); 3] = [("port", "Red can"), ("starboard", "Green cone"), ("special", "Yellow cross")];

struct BuoyKind {
    card: Card,
    settings: Vec<Setting>,
}

impl BuoyKind {
    fn new() -> Self {
        let settings = vec![Setting::choice("mark", "Mark", "which side to pass it on", &MARKS, "port").front()];
        let card = Card { id: "riviera.buoy".into(), name: "Harbour buoy".into(), family: Family::Buildings, words: "buoy sea mark navigation light channel lantern harbour water red green yellow".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`]; the water is its height 0.
impl Kind for BuoyKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 90.0], spacing: 12.0, size: [1.0, 1.0], variants: 2, rank: 420, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let mark = match ask.settings.choice(&self.settings, "mark").as_str() {
            "port" => Mark::Port,
            "starboard" => Mark::Starboard,
            "special" => Mark::Special,
            other => return Err(format!("no {other} buoy")),
        };
        let m = buoy(mark, ask.seed);
        let mut grown = Grown::of(parts(&m), 0.7);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

const POTS: [(&str, &str); 5] = [("flower", "Flowerpot"), ("belly", "Herb pot"), ("garland", "Lemon pot with garlands"), ("jar", "Oil jar"), ("trough", "Window trough")];

struct PotKind {
    card: Card,
    settings: Vec<Setting>,
}

impl PotKind {
    fn new() -> Self {
        let settings = vec![Setting::choice("shape", "Shape", "what the potter made", &POTS, "garland").front()];
        let card = Card { id: "riviera.pot".into(), name: "Clay pot".into(), family: Family::Buildings, words: "pot terracotta clay planter jar amphora oil flower herb lemon window box trough garden terrace".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`]; it stands on height 0.
impl Kind for PotKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 6.0], spacing: 0.7, size: [0.9, 1.1], variants: 4, rank: 425, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let name = ask.settings.choice(&self.settings, "shape");
        let k = Pot::NAMES.iter().position(|n| *n == name.as_str()).ok_or_else(|| format!("no {name} pot"))?;
        let m = pot(Pot::ALL[k], ask.seed);
        let mut grown = Grown::of(parts(&m), 0.35);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

const SEA_DOOR: [(&str, &str); 2] = [("house", "House over the stair"), ("passage", "Passage")];

struct SeaDoorKind {
    card: Card,
    settings: Vec<Setting>,
}

impl SeaDoorKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("part", "Part", "The house on the beach, or the way on from the foot of its stair", &SEA_DOOR, "house").front(),
            Setting::dial("long", "Length", "of the passage", [1.5, 30.0], 6.0, "m").front(),
            Setting::dial("low", "Foundation", "How far the walls go down under the floor", [0.6, 6.0], 1.8, "m"),
        ];
        let card = Card { id: "riviera.sea_door".into(), name: "Way down to the sea tunnel".into(), family: Family::Buildings, words: "entrance pavilion stair tunnel passage beach glass sea roof terrace underground".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`]: the terrace with its floor at 0 and the sea at +z, or the
/// passage along +z from 0.
impl Kind for SeaDoorKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 12.0], spacing: 24.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 505, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let of = |k| f64::from(ask.settings.number(&self.settings, k));
        let (m, wide) = match ask.settings.choice(&self.settings, "part").as_str() {
            "house" => (sea_door::sea_door(of("low"), ask.seed), 10.6),
            "passage" => (sea_door::passage(of("long"), ask.seed), 2.0),
            other => return Err(format!("no {other} at the way down")),
        };
        let mut grown = Grown::of(parts(&m), wide);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

const TUBE: [(&str, &str); 7] = [("fin", "Glass ring"), ("rib", "Arch frame"), ("bench", "Benches"), ("collar", "Collar"), ("saddle", "Cradle"), ("footing", "Footing"), ("pillar", "Pillar")];

struct TubeKind {
    card: Card,
    settings: Vec<Setting>,
}

impl TubeKind {
    fn new() -> Self {
        let settings = vec![
            Setting::choice("part", "Part", "of the glass tunnel", &TUBE, "fin").front(),
            Setting::dial("size", "Size", "1 is a glass tube of 3.4 m radius", [0.6, 1.6], 1.0, "").front(),
            Setting::dial("fine", "Detail", "2 close by, 0 far off", [0.0, 2.0], 2.0, ""),
        ];
        let card = Card { id: "riviera.tube".into(), name: "Glass tunnel steelwork".into(), family: Family::Buildings, words: "tunnel tube glass underwater sea aquarium arch rib bench collar steel cradle".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`] round the middle of the tube, which runs along z.
impl Kind for TubeKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 90.0], spacing: 5.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 1, rank: 510, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        use tube::Part as P;
        let of = |k| ask.settings.number(&self.settings, k);
        let what = match ask.settings.choice(&self.settings, "part").as_str() {
            "fin" => P::Fin,
            "rib" => P::Rib,
            "bench" => P::Bench,
            "collar" => P::Collar,
            "saddle" => P::Saddle,
            "footing" => P::Footing,
            "pillar" => P::Pillar,
            other => return Err(format!("no {other} in a tunnel")),
        };
        let m = tube::part(what, f64::from(of("size")), of("fine").round() as u32, ask.seed);
        let mut grown = Grown::of(parts(&m), 4.0 * of("size"));
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

struct HallKind {
    card: Card,
    settings: Vec<Setting>,
}

impl HallKind {
    fn new() -> Self {
        let way = |id: &'static str, name: &'static str, at: f32| Setting::dial(id, name, "where a tunnel leaves; under 0 none does", [-1.0, 360.0], at, "°");
        let settings = vec![
            Setting::choice("roof", "Roof", "", &[("dome", "Half a ball"), ("drum", "Round wall, low dome")], "dome").front(),
            Setting::dial("radius", "Radius", "of the glass", [6.5, 20.0], 15.0, "m").front(),
            way("way1", "First tunnel", 0.0).front(),
            way("way2", "Second tunnel", 180.0).front(),
            way("way3", "Third tunnel", -1.0),
            Setting::dial("fine", "Detail", "2 close by, 0 far off", [0.0, 2.0], 2.0, ""),
        ];
        let card = Card { id: "riviera.hall".into(), name: "Glass hall under the sea".into(), family: Family::Buildings, words: "dome hall glass underwater sea aquarium tunnel round observation".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`] round the middle of the floor.
impl Kind for HallKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 90.0], spacing: 40.0, size: [1.0, 1.0], variants: 1, rank: 510, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        use crate::hall::{HallSpec, Roof, hall, neck_end};
        let of = |k| ask.settings.number(&self.settings, k);
        let roof = if ask.settings.choice(&self.settings, "roof") == "drum" { Roof::Drum } else { Roof::Dome };
        let radius = f64::from(of("radius"));
        let m = hall(&HallSpec { roof, radius, ways: ["way1", "way2", "way3"].map(of).into_iter().filter(|a| *a >= 0.0).map(f64::from).collect() }, of("fine").round() as u32, ask.seed);
        let mut grown = Grown::of(parts(&m), neck_end(radius) as f32);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

struct JettyKind {
    card: Card,
    settings: Vec<Setting>,
}

impl JettyKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("long", "Length", "from the shore to its end", [6.0, 80.0], 24.0, "m").front(),
            Setting::dial("wide", "Width", "of its deck", [1.6, 5.0], 3.0, "m").front(),
            Setting::dial("head", "Wide end", "metres of its end that are wider; 0 for none", [0.0, 14.0], 0.0, "m").front(),
            Setting::dial("high", "Height", "the deck over the water", [0.6, 3.0], 1.7, "m"),
            Setting::dial("deep", "Depth", "of the water under the deck, measured from the deck", [1.0, 12.0], 4.0, "m"),
        ];
        let card = Card { id: "riviera.jetty".into(), name: "Wooden jetty".into(), family: Family::Buildings, words: "jetty pier dock landing boards piles harbour sea water ladder rope".into() };
        Self { card, settings }
    }
}

/// `native` is a [`BuildingModel`]; the deck is its height 0.
impl Kind for JettyKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot], slope: [0.0, 90.0], spacing: 14.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 2, rank: 520, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let long = of("long");
        // a wide end needs room behind it
        let head = if of("head") < 2.0 { 0.0 } else { of("head").min(long - 4.0) };
        let m = jetty(&JettySpec { long, wide: of("wide"), head, high: of("high"), deep: of("deep"), seed: ask.seed, ..JettySpec::default() });
        let mut grown = Grown::of(parts(&m), long as f32);
        grown.native = Some(Arc::new(m));
        Ok(grown)
    }
}

struct BoathouseKind {
    card: Card,
    settings: Vec<Setting>,
}

impl BoathouseKind {
    fn new() -> Self {
        let settings = vec![
            Setting::dial("wide", "Width", "of the side with the great doors", [4.0, 7.0], 4.6, "m").front(),
            Setting::dial("deep", "Length", "from the doors to the back", [5.0, 12.0], 6.6, "m").front(),
            Setting::dial("high", "Eaves", "height of its walls", [2.6, 3.6], 2.75, "m"),
            Setting::count("walls", "Walls", "which paint its boards have", [0, 9], 8).front(),
            Setting::count("doors", "Doors", "which paint its doors and shutters have", [0, 9], 1).front(),
        ];
        let card = Card { id: "riviera.boathouse".into(), name: "Boathouse".into(), family: Family::Buildings, words: "boathouse shed boards wooden fishing harbour doors hoist".into() };
        Self { card, settings }
    }
}

/// `native` is a [`Structure`](crate::church::Structure).
impl Kind for BoathouseKind {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, _: &Settings) -> Habits {
        Habits { draws: &[Draw::Spot, Draw::Line], slope: [0.0, 12.0], spacing: 10.0, size: [1.0, 1.0], turn: Turn::ToWay, variants: 2, rank: 620, levels: true, ..Habits::default() }
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        let s = ask.settings;
        let of = |k| f64::from(s.number(&self.settings, k));
        let h = boathouse(&BoathouseSpec { wide: of("wide"), deep: of("deep"), high: of("high"), paint: ["walls", "doors"].map(|k| s.number(&self.settings, k) as usize), seed: ask.seed });
        let mut grown = Grown::of(parts(&h.model), (of("deep") * 0.5 + 0.6) as f32);
        grown.native = Some(Arc::new(h));
        Ok(grown)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fountain, church::Structure, house::House};
    use foreplay_bouquet::{SettingKind, Value};

    #[test]
    fn everything_on_the_waterfront_can_be_chosen() {
        let mut shelf = Shelf::default();
        stock(&mut shelf);
        for k in shelf.iter().filter(|k| ["riviera.quay", "riviera.paving", "riviera.beach", "riviera.boat"].contains(&k.card().id.as_str())) {
            for x in k.settings() {
                let SettingKind::Choice { options, .. } = &x.kind else { continue };
                for o in *options {
                    let mut s = Settings::default();
                    s.set(x, &Value::Choice(o.0.into()));
                    let g = k.grow(&Ask::new(&s, 3)).unwrap();
                    assert!(g.foot >= 0.25 && g.reach.is_finite() && !g.parts.is_empty(), "{} {}", k.card().id, o.0);
                }
            }
        }
    }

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
                // the smallest is a path wall half a metre long
                let low = ["riviera.quay", "riviera.paving", "riviera.beach", "riviera.pot"].contains(&k.card().id.as_str());
                assert!(g.foot >= 0.25 && (low || g.height > 1.0) && g.reach.is_finite(), "{} foot {} height {} reach {}", k.card().id, g.foot, g.height, g.reach);
                let native = g.native.unwrap();
                let model = native.downcast_ref::<Fountain>().map(|f| &f.model).or_else(|| native.downcast_ref::<House>().map(|h| &h.model)).or_else(|| native.downcast_ref::<Structure>().map(|c| &c.model)).or_else(|| native.downcast_ref::<BuildingModel>()).unwrap();
                assert!(model.pieces.iter().all(|p| p.m.iter().flatten().all(|x| x.is_finite())), "{} at its {} end", k.card().id, if high { "high" } else { "low" });
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_riviera_hot_paths() {
        use crate::bake::{Care, bake_with};
        use crate::rampart::{Bit, RampartSpec, rampart};
        use crate::street::{StreetSpec, Thing, street};
        use std::hint::black_box;
        use std::time::Instant;

        fn measure(name: &str, rounds: usize, mut f: impl FnMut() -> usize) {
            black_box(f());
            let mut ms = Vec::with_capacity(rounds);
            let mut chk = 0;
            for _ in 0..rounds {
                let t0 = Instant::now();
                chk = f();
                ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            ms.sort_by(|a, b| a.total_cmp(b));
            let p50 = ms[ms.len() / 2];
            let p99 = ms[(ms.len() * 99 / 100).min(ms.len() - 1)];
            println!("BENCH {name}: min={:.2} p50={p50:.2} p99={p99:.2} ms chk={chk}", ms[0]);
        }

        let gate_spec = RampartSpec::new(Bit::Gate);
        measure("gate_build", 3, || {
            let s = rampart(black_box(&gate_spec));
            s.model.pieces.len()
        });
        let gate_m = rampart(&gate_spec).model;
        measure("gate_bake_80", 3, || {
            let b = bake_with(black_box(&gate_m), Care { reach: 2.0, rays: 80, alike: false });
            b.indices.len()
        });
        measure("gate_bake_24", 3, || {
            let b = bake_with(black_box(&gate_m), Care { reach: 2.0, rays: 24, alike: true });
            b.indices.len()
        });

        let col_spec = StreetSpec::new(Thing::CanopyFrame);
        measure("station_col_build", 5, || street(black_box(&col_spec)).pieces.len());
        let col_m = street(&col_spec);
        measure("station_col_bake_80", 3, || {
            bake_with(black_box(&col_m), Care { reach: 1.2, rays: 80, alike: false }).indices.len()
        });

        let settle_spec = StreetSpec::new(Thing::Settle);
        measure("station_settle_build", 5, || street(black_box(&settle_spec)).pieces.len());
        let settle_m = street(&settle_spec);
        measure("station_settle_bake_80", 3, || {
            bake_with(black_box(&settle_m), Care { reach: 1.2, rays: 80, alike: false }).indices.len()
        });

        let mut shelf = Shelf::default();
        stock(&mut shelf);
        for id in ["riviera.house", "riviera.church", "riviera.fountain", "riviera.hospital", "riviera.pot"] {
            let kind = shelf.iter().find(|k| k.card().id == id).unwrap();
            let s = Settings::default();
            let t0 = Instant::now();
            let g = kind.grow(&Ask::new(&s, 1)).unwrap();
            let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let native = g.native.unwrap();
            let model = native
                .downcast_ref::<Fountain>()
                .map(|f| &f.model)
                .or_else(|| native.downcast_ref::<House>().map(|h| &h.model))
                .or_else(|| native.downcast_ref::<Structure>().map(|c| &c.model))
                .or_else(|| native.downcast_ref::<BuildingModel>())
                .unwrap();
            let tris: usize = model.pieces.iter().map(|p| model.shapes[p.shape as usize].lods[0].mesh.indices.len() / 3).sum();
            let t1 = Instant::now();
            let b = bake_with(model, Care { reach: 2.0, rays: 80, alike: false });
            let bake_ms = t1.elapsed().as_secs_f64() * 1000.0;
            println!("KIND {id}: pieces={} tris={tris} build={build_ms:.2} ms bake_80={bake_ms:.2} ms baked_pts={}", model.pieces.len(), b.points.len());
        }
    }
}
