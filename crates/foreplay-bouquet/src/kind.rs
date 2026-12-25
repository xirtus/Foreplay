// SPDX-License-Identifier: MPL-2.0
//! Something that can be placed, and the shelf it is picked from.

use crate::{Ground, Matter, Setting, Settings, Shape};
use bevy_math::Vec3;
use std::any::Any;
use std::fmt;
use std::sync::Arc;

/// The tabs of the picker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Family {
    Land,
    Ways,
    Rocks,
    Trees,
    Plants,
    Sea,
    Buildings,
    Animals,
    People,
    Vehicles,
    Things,
    /// Ground that means something and shows nothing: see [`crate::area`].
    Areas,
}

impl Family {
    pub const ALL: [Self; 12] = [
        Self::Land,
        Self::Ways,
        Self::Rocks,
        Self::Trees,
        Self::Plants,
        Self::Sea,
        Self::Buildings,
        Self::Animals,
        Self::People,
        Self::Vehicles,
        Self::Things,
        Self::Areas,
    ];
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Land => "Land",
            Self::Ways => "Roads",
            Self::Rocks => "Rocks",
            Self::Trees => "Trees",
            Self::Plants => "Plants",
            Self::Sea => "Sea",
            Self::Buildings => "Buildings",
            Self::Animals => "Animals",
            Self::People => "People",
            Self::Vehicles => "Vehicles",
            Self::Things => "Things",
            Self::Areas => "Areas",
        }
    }
}

/// What the picker shows.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    /// Saved in plans, so it never changes: "rock.granite", "sea.giant_kelp".
    pub id: String,
    pub name: String,
    pub family: Family,
    /// More words to find it by, such as "boulder stone cliff".
    pub words: String,
}

/// How a kind can be drawn. The first in [`Habits::draws`] is what a new patch starts with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Draw {
    /// Painted ground, or the inside of an outline.
    Area,
    Line,
    Spot,
}

/// What a line does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnLine {
    /// Scattered over a band along the line.
    #[default]
    Strew,
    /// One after another along it, such as houses in a street.
    Row,
    /// The thing itself follows the line, such as a road or a wall. [`Kind::grow`] gets the line
    /// and answers in world space.
    Along,
}

/// Which way it faces. Things face +z.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Turn {
    #[default]
    Any,
    Downhill,
    /// Towards the line it stands along, or the nearest way.
    ToWay,
    ToWater,
}

/// Where a kind likes to stand when nobody says otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct Habits {
    pub draws: &'static [Draw],
    pub on_line: OnLine,
    /// Grounds it stands on. Empty is all but ways.
    pub on: &'static [Matter],
    /// Degrees of the ground, from and to.
    pub slope: [f32; 2],
    /// Metres of water over the ground, from and to. Negative is above the water:
    /// `[f32::NEG_INFINITY, 0.0]` is any dry land.
    pub depth: [f32; 2],
    /// Usual distance from one to the next, in metres, at size 1.
    pub spacing: f32,
    /// Smallest and largest scale.
    pub size: [f32; 2],
    /// 0 stands straight up, 1 stands square on the slope.
    pub tilt: f32,
    pub turn: Turn,
    /// 0 is evenly spread, 1 grows in tight groups.
    pub clump: f32,
    /// How many different ones to grow and share among all places. Large works need only one.
    pub variants: u32,
    /// The one with the higher rank gets the place: trees before ferns, roads before trees.
    pub rank: i32,
    /// Grown to the water at its place, in steps of so many metres of depth. [`Ask::water_m`]
    /// says how much.
    pub fits_water: Option<f32>,
    /// Lies on the water instead of on the ground, such as drifting weed or a boat.
    pub floats: bool,
    /// The ground under it is levelled to its foot, with a bank round it, as for a house.
    pub levels: bool,
}

impl Default for Habits {
    fn default() -> Self {
        Self {
            draws: &[Draw::Area, Draw::Line, Draw::Spot],
            on_line: OnLine::Strew,
            on: &[],
            slope: [0.0, 40.0],
            depth: [f32::NEG_INFINITY, 0.0],
            spacing: 2.0,
            size: [0.8, 1.25],
            tilt: 0.0,
            turn: Turn::Any,
            clump: 0.3,
            variants: 4,
            rank: 0,
            fits_water: None,
            floats: false,
            levels: false,
        }
    }
}

/// One request to grow something.
#[derive(Clone, Copy)]
pub struct Ask<'a> {
    pub settings: &'a Settings,
    /// The same seed is the same one, also while a dial moves: it changes and does not jump.
    pub seed: u64,
    /// Somebody is holding a slider: answer fast, detail can wait.
    pub draft: bool,
    /// Depth of the water it grows in, for kinds with [`Habits::fits_water`]: the shallow end of
    /// the step, so nothing that reaches for the surface sticks out of it.
    pub water_m: Option<f32>,
    /// The drawn line on the ground, for [`OnLine::Along`] and for land; one place for a spot.
    pub line: &'a [Vec3],
    /// Width of the drawn band in metres.
    pub width: f32,
    /// Everything drawn, for kinds that change the land under it: see [`Shape::edge`].
    pub shape: Option<&'a Shape>,
    pub ground: Option<&'a dyn Ground>,
}

impl<'a> Ask<'a> {
    #[must_use]
    pub fn new(settings: &'a Settings, seed: u64) -> Self {
        Self {
            settings,
            seed,
            draft: false,
            water_m: None,
            line: &[],
            width: 0.0,
            shape: None,
            ground: None,
        }
    }
}

impl fmt::Debug for Ask<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ask")
            .field("settings", self.settings)
            .field("seed", &self.seed)
            .field("draft", &self.draft)
            .field("water_m", &self.water_m)
            .field("line", &self.line.len())
            .finish_non_exhaustive()
    }
}

/// The layout of `foreplay_quarry::Vertex` and `foreplay_tessera_scatter::ScatterVertex`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// With [`Skin::PAINT`] the red and green of a linear colour, and `aux` its blue.
    /// Otherwise what the look of the skin reads.
    pub uv: [f32; 2],
    pub aux: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lod {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// How a part is coloured.
#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    /// Name of the look that reads the vertices: [`Skin::PAINT`], "rock", "reef" and so on.
    pub look: &'static str,
    /// Which one within the look, such as granite.
    pub code: u32,
    /// Replaces the natural colour and keeps its light and dark.
    pub colour: Option<[f32; 3]>,
    /// Key of the [`Setting::colour`] that dyes this part. The colour a person picks there goes
    /// into `colour` without growing anything again. Empty when nothing dyes it.
    pub dye: &'static str,
    /// 0 is wet and shiny, 1 is dry.
    pub rough: f32,
    /// Light that passes through a leaf from behind.
    pub glow: f32,
    /// How far its top moves in the wind, in metres.
    pub sway: f32,
}

impl Skin {
    /// Every vertex carries its own colour.
    pub const PAINT: &'static str = "paint";

    #[must_use]
    pub const fn new(look: &'static str, code: u32) -> Self {
        Self {
            look,
            code,
            colour: None,
            dye: "",
            rough: 0.85,
            glow: 0.0,
            sway: 0.0,
        }
    }
    /// Lets the colour setting of this key dye it.
    #[must_use]
    pub const fn dyed(mut self, key: &'static str) -> Self {
        self.dye = key;
        self
    }
}

/// What a painted part is made of, for [`Skin::code`] with [`Skin::PAINT`]: the vertices give the
/// colour, and this the fine grain that is too small for a mesh.
pub mod grain {
    pub const PLAIN: u32 = 0;
    pub const BARK: u32 = 1;
    pub const LEAF: u32 = 2;
    pub const STONE: u32 = 3;
    pub const BRICK: u32 = 4;
    pub const TILE: u32 = 5;
    pub const WOOD: u32 = 6;
    pub const METAL: u32 = 7;
    pub const GLASS: u32 = 8;
    pub const PLASTER: u32 = 9;
    pub const CLOTH: u32 = 10;
    pub const FUR: u32 = 11;
    pub const EARTH: u32 = 12;
    pub const THATCH: u32 = 13;
    pub const ASPHALT: u32 = 14;
}

/// Where one copy of a part sits within the thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seat {
    /// Rows of a 3x4 matrix, translation in column 3.
    pub m: [[f32; 4]; 3],
    pub seed: u32,
    pub tint: f32,
}

impl Default for Seat {
    fn default() -> Self {
        let m = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        Self {
            m,
            seed: 0,
            tint: 0.0,
        }
    }
}

/// A mesh that is used once or more often in a thing: a trunk, or the same brick 5,000 times.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// Finest first.
    pub lods: Vec<Lod>,
    pub skin: Skin,
    /// Leaves and blades: seen from both sides.
    pub two_sided: bool,
    pub seats: Vec<Seat>,
}

impl Part {
    /// A part that is used once, where it was grown.
    #[must_use]
    pub fn once(lods: Vec<Lod>, skin: Skin) -> Self {
        Self {
            lods,
            skin,
            two_sided: false,
            seats: vec![Seat::default()],
        }
    }
}

/// Metres to the foot of a thing along the ground, negative under it, on a grid.
#[derive(Clone, Debug, PartialEq)]
pub struct FootGrid {
    pub width: usize,
    pub depth: usize,
    pub origin_xz: [f32; 2],
    pub cell: f32,
    pub v: Vec<f32>,
}

/// Ground raised, cut or covered, on a grid in world space.
#[derive(Clone, Debug, PartialEq)]
pub struct LandChange {
    pub width: usize,
    pub depth: usize,
    pub origin_xz: [f32; 2],
    pub cell: f32,
    /// New height, and how much of it counts: 0 keeps the old ground, 1 takes the new.
    pub height: Vec<[f32; 2]>,
    /// What the ground becomes. Empty leaves it as it was.
    pub matter: Vec<Option<Matter>>,
    /// Linear colour of the ground where `matter` is set, or `None` for its natural one.
    pub colour: Option<[f32; 3]>,
}

/// What came up. Its origin is on the ground at its foot; y is up and it faces +z.
#[derive(Clone, Default)]
pub struct Grown {
    pub parts: Vec<Part>,
    /// Radius of the ground it takes, in metres. Nothing else is placed there.
    pub foot: f32,
    /// Its exact outline, when a circle is too rough.
    pub foot_grid: Option<Arc<FootGrid>>,
    /// Largest distance of any vertex from the origin.
    pub reach: f32,
    pub height: f32,
    pub land: Option<Arc<LandChange>>,
    /// The builder's own result, for games that draw or break it with its own renderer.
    pub native: Option<Arc<dyn Any + Send + Sync>>,
}

impl fmt::Debug for Grown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grown")
            .field("parts", &self.parts.len())
            .field("foot", &self.foot)
            .field("reach", &self.reach)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl Grown {
    /// Measures `reach` and `height` from the parts.
    #[must_use]
    pub fn of(parts: Vec<Part>, foot: f32) -> Self {
        let (mut reach, mut height) = (0.0f32, 0.0f32);
        for part in &parts {
            for s in &part.seats {
                for v in part.lods.first().map_or(&[][..], |l| &l.vertices) {
                    let p = Vec3::from(v.pos).extend(1.0);
                    let q = Vec3::from_array(s.m.map(|r| p.dot(r.into())));
                    reach = reach.max(q.length());
                    height = height.max(q.y);
                }
            }
        }
        Self {
            parts,
            foot,
            reach,
            height,
            ..Self::default()
        }
    }
}

/// Something that can be placed. Implement it in the crate that grows it.
pub trait Kind: Send + Sync {
    fn card(&self) -> &Card;
    /// In the order a person should meet them.
    fn settings(&self) -> &[Setting];
    /// May follow the settings: a wider house needs more room.
    fn habits(&self, settings: &Settings) -> Habits;
    /// Called once a variant, on any thread, not once a place.
    ///
    /// # Errors
    /// In words a person can act on.
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String>;
    /// Slow work that is done once, so no slider has to wait for it. The tool calls it on a
    /// thread of its own when somebody looks at the kind.
    fn warm_up(&self) {}
    /// Counts up when the same settings grow something new to look at. Old maps grow the new one
    /// in the same places, and the tool can say so.
    fn edition(&self) -> u32 {
        1
    }
}

/// The kinds a program offers.
#[derive(Clone, Default)]
pub struct Shelf {
    kinds: Vec<Arc<dyn Kind>>,
    /// Ids that are no more, and who took their place.
    heirs: Vec<(String, String)>,
}

impl fmt::Debug for Shelf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.kinds.iter().map(|k| &k.card().id))
            .finish()
    }
}

impl Shelf {
    /// Put a kind on the shelf. One with the same id is replaced.
    pub fn add(&mut self, kind: impl Kind + 'static) {
        self.add_shared(Arc::new(kind));
    }
    pub fn add_shared(&mut self, kind: Arc<dyn Kind>) {
        match self
            .kinds
            .iter_mut()
            .find(|k| k.card().id == kind.card().id)
        {
            Some(k) => *k = kind,
            None => self.kinds.push(kind),
        }
    }
    /// Lets one kind take the place of another that is taken off the shelf, on every map that
    /// was made with the old one.
    pub fn retire(&mut self, old: impl Into<String>, heir: impl Into<String>) {
        let old = old.into();
        self.kinds.retain(|k| k.card().id != old);
        self.heirs.push((old, heir.into()));
    }
    /// The kind of this id, or the one that took its place.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&Arc<dyn Kind>> {
        let mut id = id;
        for _ in 0..=self.heirs.len() {
            if let Some(k) = self.kinds.iter().find(|k| k.card().id == id) {
                return Some(k);
            }
            id = &self.heirs.iter().find(|h| h.0 == id)?.1;
        }
        None
    }
    pub fn iter(&self) -> impl Iterator<Item = &Arc<dyn Kind>> {
        self.kinds.iter()
    }
    /// The families that have something in them.
    #[must_use]
    pub fn families(&self) -> Vec<Family> {
        let has = |f: &Family| self.kinds.iter().any(|k| k.card().family == *f);
        Family::ALL.into_iter().filter(has).collect()
    }
    /// Kinds in which every typed word begins some word of the card. Names come first.
    #[must_use]
    pub fn find(&self, typed: &str) -> Vec<&Arc<dyn Kind>> {
        let typed: Vec<String> = typed.split_whitespace().map(str::to_lowercase).collect();
        let hit = |text: &str, w: &str| {
            text.to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .any(|t| t.starts_with(w))
        };
        let mut found: Vec<_> = self
            .kinds
            .iter()
            .filter_map(|k| {
                let c = k.card();
                let all = format!("{} {} {}", c.name, c.words, c.family.name());
                typed
                    .iter()
                    .all(|w| hit(&all, w))
                    .then(|| (!typed.iter().all(|w| hit(&c.name, w)), k))
            })
            .collect();
        found.sort_by_key(|f| f.0);
        found.into_iter().map(|f| f.1).collect()
    }
}
