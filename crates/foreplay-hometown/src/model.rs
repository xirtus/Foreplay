// SPDX-License-Identifier: MPL-2.0
//! The plan of a building: what a planner writes and what a click edits.
//!
//! Metres, Z up, plan coordinates in X and Y. Nothing here knows about studs or triangles:
//! [`crate::frame`] turns a plan into parts and joints.
//!
//! Ids are hashes of what a thing *is* (see [`Id::of`]), so rebuilding an unchanged room gives
//! the same ids and an edit to one room leaves all others alone.

use serde::{Deserialize, Serialize};

/// A plan point in metres.
pub type P2 = [f64; 2];

/// Stable name of a room, wall, opening, stair, roof or item.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Id(pub u64);

impl Id {
    /// "Nothing": outdoors as a wall side, no parent for an item.
    pub const NONE: Self = Self(0);

    /// Hash of the given words. Never returns [`Id::NONE`].
    #[must_use]
    pub fn of(words: &[u64]) -> Self {
        let mut h = 0x9e37_79b9_7f4a_7c15_u64;
        for &w in words {
            h = mix(h ^ mix(w.wrapping_add(0x9e37_79b9_7f4a_7c15)));
        }
        Self(h.max(1))
    }

    #[must_use]
    pub fn is_some(self) -> bool {
        self != Self::NONE
    }
}

pub(crate) fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Millimetres as a hash word.
#[must_use]
pub fn mm(x: f64) -> u64 {
    (x * 1000.0).round() as i64 as u64
}

/// What the building is for. Decides the default planner, construction and furniture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Usage {
    #[default]
    House,
    Apartments,
    Office,
    Shop,
    Hotel,
    School,
    Townhouse,
}

impl Usage {
    pub const ALL: [Self; 7] =
        [Self::House, Self::Apartments, Self::Office, Self::Shop, Self::Hotel, Self::School, Self::Townhouse];

    /// One family lives in all of it.
    #[must_use]
    pub fn is_house(self) -> bool {
        matches!(self, Self::House | Self::Townhouse)
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::House => "house",
            Self::Apartments => "apartments",
            Self::Office => "office",
            Self::Shop => "shop",
            Self::Hotel => "hotel",
            Self::School => "school",
            Self::Townhouse => "brick town house",
        }
    }
}

/// How the building stands up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Construction {
    /// Studs, joists, sheathing and rafters.
    #[default]
    TimberFrame,
    /// Steel columns and beams, concrete floors, curtain wall, metal-stud partitions.
    SteelFrame,
    /// Reinforced concrete columns, beams and floors, masonry infill.
    ConcreteFrame,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Era {
    #[default]
    Modern,
    /// 1880 to 1905: turned posts, patterned shingles, dark woodwork, open fires.
    Victorian,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Building {
    pub name: String,
    pub usage: Usage,
    pub construction: Construction,
    /// Taste of the time it was built in.
    #[serde(default)]
    pub era: Era,
    pub seed: u64,
    /// Ground floor first.
    pub storeys: Vec<Storey>,
    /// One per roofed volume: a house body and its garage have one each.
    pub roofs: Vec<Roof>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Storey {
    /// Finished floor above the ground outside.
    pub elevation: f64,
    /// Finished floor to the finished floor above (or to the roof plate).
    pub height: f64,
    /// Outlines of this storey, counter-clockwise. Storeys need not match each other.
    pub outlines: Vec<Vec<P2>>,
    pub rooms: Vec<Room>,
    pub walls: Vec<Wall>,
    /// Stairs that start on this storey and go up.
    pub stairs: Vec<Stair>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoomKind {
    #[default]
    Empty,
    Living,
    Kitchen,
    Dining,
    Bedroom,
    Bathroom,
    Closet,
    Laundry,
    Garage,
    Hall,
    StairHall,
    Office,
    OpenOffice,
    Meeting,
    Reception,
    BreakRoom,
    Toilets,
    Storage,
    Server,
    SalesFloor,
    HotelRoom,
    Classroom,
    Lift,
}

impl RoomKind {
    pub const ALL: [Self; 23] = [
        Self::Empty,
        Self::Living,
        Self::Kitchen,
        Self::Dining,
        Self::Bedroom,
        Self::Bathroom,
        Self::Closet,
        Self::Laundry,
        Self::Garage,
        Self::Hall,
        Self::StairHall,
        Self::Office,
        Self::OpenOffice,
        Self::Meeting,
        Self::Reception,
        Self::BreakRoom,
        Self::Toilets,
        Self::Storage,
        Self::Server,
        Self::SalesFloor,
        Self::HotelRoom,
        Self::Classroom,
        Self::Lift,
    ];

    /// People walk through it to reach other rooms.
    #[must_use]
    pub fn is_circulation(self) -> bool {
        matches!(self, Self::Hall | Self::StairHall)
    }

    /// Water and drains come here.
    #[must_use]
    pub fn is_wet(self) -> bool {
        matches!(
            self,
            Self::Kitchen | Self::Bathroom | Self::Laundry | Self::BreakRoom | Self::Toilets
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloorFinish {
    #[default]
    Oak,
    Carpet,
    Tile,
    Vinyl,
    Bare,
}

/// Paint and floor covering.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Finishes {
    pub floor: FloorFinish,
    /// Linear RGB of the wall paint.
    pub wall: [f32; 3],
    pub ceiling: [f32; 3],
}

impl Default for Finishes {
    fn default() -> Self {
        Self { floor: FloorFinish::Oak, wall: [0.78, 0.75, 0.69], ceiling: [0.86, 0.86, 0.84] }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Room {
    pub id: Id,
    pub kind: RoomKind,
    /// Wall centrelines around the room, counter-clockwise.
    pub outline: Vec<P2>,
    pub finishes: Finishes,
    pub items: Vec<Item>,
    /// Set by an edit: planners and furnishers leave this room as it is.
    pub locked: bool,
}

impl Room {
    #[must_use]
    pub fn area(&self) -> f64 {
        signed_area(&self.outline).abs()
    }

    /// Axis-aligned bounds of the outline: min, max.
    #[must_use]
    pub fn bounds(&self) -> (P2, P2) {
        bounds(&self.outline)
    }

    #[must_use]
    pub fn contains(&self, p: P2) -> bool {
        inside(&self.outline, p)
    }
}

/// Named stack of layers, see [`crate::assembly`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WallAssembly {
    /// 2x6 studs, insulation, OSB, housewrap, lap siding, drywall inside. 176 mm.
    TimberExterior,
    /// 2x4 studs with drywall both sides. 114 mm.
    #[default]
    TimberInterior,
    /// Metal studs with drywall both sides. 117 mm.
    MetalStud,
    /// Block and brick outside, plaster inside.
    MasonryExterior,
    /// Two leaves of brick and plaster, as houses were built before 1900. 228 mm.
    OldBrick,
    /// Glass panes in aluminium mullions.
    CurtainWall,
    /// Interior glass partition.
    GlassPartition,
    /// Lift and stair shafts.
    ConcreteCore,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Wall {
    pub id: Id,
    /// Centreline from `a` to `b`.
    pub a: P2,
    pub b: P2,
    pub assembly: WallAssembly,
    /// Room on the left of a→b and on the right; [`Id::NONE`] is outdoors.
    pub sides: [Id; 2],
    /// Carries the floor above.
    pub load_bearing: bool,
    pub openings: Vec<Opening>,
}

impl Wall {
    #[must_use]
    pub fn length(&self) -> f64 {
        (self.b[0] - self.a[0]).hypot(self.b[1] - self.a[1])
    }

    #[must_use]
    pub fn is_exterior(&self) -> bool {
        !(self.sides[0].is_some() && self.sides[1].is_some())
    }

    /// Point `along` metres from `a` on the centreline, `side` metres to the left.
    #[must_use]
    pub fn at(&self, along: f64, side: f64) -> P2 {
        let l = self.length().max(1e-9);
        let d = [(self.b[0] - self.a[0]) / l, (self.b[1] - self.a[1]) / l];
        [self.a[0] + d[0] * along - d[1] * side, self.a[1] + d[1] * along + d[0] * side]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpeningStyle {
    #[default]
    InteriorDoor,
    ExteriorDoor,
    /// Trimmed gap without a leaf.
    CasedOpening,
    SlidingGlassDoor,
    GarageDoor,
    DoubleHung,
    FixedWindow,
    ShopWindow,
    LiftDoor,
}

impl OpeningStyle {
    #[must_use]
    pub fn is_window(self) -> bool {
        matches!(self, Self::DoubleHung | Self::FixedWindow | Self::ShopWindow)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Opening {
    pub id: Id,
    pub style: OpeningStyle,
    /// Centre of the opening, metres from the wall's `a`.
    pub along: f64,
    pub width: f64,
    /// Bottom above the finished floor.
    pub sill: f64,
    pub height: f64,
    /// Hinges at the end nearer `a` (otherwise nearer `b`).
    pub hinge_at_a: bool,
    /// Room the leaf swings into; [`Id::NONE`] for outdoors or no swing.
    pub opens_into: Id,
}

/// One stair, from its storey up to the next.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Stair {
    pub id: Id,
    pub width: f64,
    /// Centreline of each flight in plan, bottom to top. Between flights is a landing.
    pub flights: Vec<Vec<P2>>,
    pub rise: f64,
    pub run: f64,
    /// Hole cut in the floor above.
    pub hole: Vec<P2>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum RoofShape {
    /// Membrane on insulation on the deck, with a parapet of this height.
    Flat { parapet: f64 },
    /// Ridge along the longer side of the outline.
    #[default]
    Gable,
    Hip,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Roof {
    pub id: Id,
    pub outline: Vec<P2>,
    /// Top of the wall plate above the ground.
    pub base: f64,
    pub shape: RoofShape,
    /// Rise over run; 0.5 is a 6:12 roof.
    pub pitch: f64,
    pub eaves: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ItemKind {
    #[default]
    Box,
    Desk,
    OfficeChair,
    Monitor,
    Keyboard,
    ComputerTower,
    Laptop,
    Bookcase,
    FilingCabinet,
    MeetingTable,
    Chair,
    Whiteboard,
    Sofa,
    Armchair,
    CoffeeTable,
    Television,
    MediaUnit,
    DiningTable,
    Bed,
    Nightstand,
    Wardrobe,
    Dresser,
    Lamp,
    BaseCabinet,
    WallCabinet,
    Sink,
    Stove,
    Fridge,
    Microwave,
    Toilet,
    Basin,
    Shower,
    Bathtub,
    ToiletStall,
    Washer,
    WaterHeater,
    ReceptionDesk,
    Plant,
    ServerRack,
    Shelving,
    CashDesk,
    Books,
    Mug,
    Plate,
    Papers,
    Rug,
    Picture,
    CeilingLight,
    WorkBench,
    Car,
    Dishwasher,
    RangeHood,
    KitchenIsland,
    Stool,
    /// Open fire in its chimney breast, with mantel; as high as the room.
    Fireplace,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub id: Id,
    pub kind: ItemKind,
    /// Centre of the underside: plan position, then height above the finished floor.
    pub position: [f64; 3],
    /// Radians, counter-clockwise. At 0 the front faces -Y and the back is at +Y.
    pub yaw: f64,
    /// Width, depth, height.
    pub size: [f64; 3],
    /// What this stands on (monitor on a desk); [`Id::NONE`] for the floor.
    pub parent: Id,
    /// Regenerates the same variant of the mesh.
    pub variant: u64,
}

impl Building {
    #[must_use]
    pub fn room(&self, id: Id) -> Option<(usize, &Room)> {
        self.storeys
            .iter()
            .enumerate()
            .find_map(|(s, st)| st.rooms.iter().find(|r| r.id == id).map(|r| (s, r)))
    }

    pub fn room_mut(&mut self, id: Id) -> Option<(usize, &mut Room)> {
        self.storeys
            .iter_mut()
            .enumerate()
            .find_map(|(s, st)| st.rooms.iter_mut().find(|r| r.id == id).map(|r| (s, r)))
    }

    #[must_use]
    pub fn room_at(&self, storey: usize, p: P2) -> Option<&Room> {
        self.storeys.get(storey)?.rooms.iter().find(|r| r.contains(p))
    }

    #[must_use]
    pub fn item_count(&self) -> usize {
        self.storeys.iter().flat_map(|s| &s.rooms).map(|r| r.items.len()).sum()
    }

    /// Plan bounds over all storeys and roofs, then the top of the highest storey.
    #[must_use]
    pub fn extent(&self) -> (P2, P2, f64) {
        let all: Vec<P2> = self
            .storeys
            .iter()
            .flat_map(|s| s.outlines.iter().flatten())
            .chain(self.roofs.iter().flat_map(|r| &r.outline))
            .copied()
            .collect();
        let (lo, hi) = bounds(&all);
        let top = self.storeys.iter().map(|s| s.elevation + s.height).fold(0.0, f64::max);
        (lo, hi, top)
    }

    /// How far the roof runs past each end of its ridge (low end, high end), counted from the
    /// outline. Negative where the end meets the wall of a higher part of the building.
    #[must_use]
    pub fn roof_ends(&self, r: &Roof) -> [f64; 2] {
        let (lo, hi) = bounds(&r.outline);
        let k = usize::from(hi[0] - lo[0] < hi[1] - lo[1]);
        let mid = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
        [(lo[k], -0.05), (hi[k], 0.05)].map(|(end, out)| {
            let mut p = mid;
            p[k] = end + out;
            let meets = self.roofs.iter().any(|o| o.id != r.id && o.base > r.base + 1.0 && inside(&o.outline, p))
                || self.storeys.iter().any(|s| {
                    s.elevation + 0.1 > r.base && s.outlines.iter().any(|o| inside(o, p))
                })
                || self.roofs.iter().any(|o| o.id < r.id && (o.base - r.base).abs() < 1.0 && inside(&o.outline, p));
            if meets { -0.09 } else { 0.07 + r.eaves * 0.6 }
        })
    }

    /// Everything a planner or an edit could get wrong, in plain words. Empty when sound.
    #[must_use]
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (s, st) in self.storeys.iter().enumerate() {
            for r in &st.rooms {
                if r.outline.len() < 3 || r.area() < 0.2 {
                    out.push(format!("storey {s}: room {:?} has no floor area", r.kind));
                }
            }
            for w in &st.walls {
                let len = w.length();
                for o in &w.openings {
                    if o.along - o.width / 2.0 < -1e-6 || o.along + o.width / 2.0 > len + 1e-6 {
                        out.push(format!("storey {s}: {:?} runs past the end of its wall", o.style));
                    }
                    if o.sill < -1e-6 || o.sill + o.height > st.height + 1e-6 {
                        out.push(format!("storey {s}: {:?} is taller than the storey", o.style));
                    }
                }
                for id in w.sides {
                    if id.is_some() && !st.rooms.iter().any(|r| r.id == id) {
                        out.push(format!("storey {s}: a wall names a room that is not there"));
                    }
                }
            }
            for r in &st.rooms {
                for i in &r.items {
                    if i.parent.is_some() && !r.items.iter().any(|j| j.id == i.parent) {
                        out.push(format!("storey {s}: {:?} stands on something missing", i.kind));
                    }
                }
            }
        }
        out
    }
}

#[must_use]
pub fn signed_area(p: &[P2]) -> f64 {
    (0..p.len())
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.0
}

#[must_use]
pub fn bounds(p: &[P2]) -> (P2, P2) {
    p.iter().fold(([f64::MAX; 2], [f64::MIN; 2]), |(lo, hi), q| {
        ([lo[0].min(q[0]), lo[1].min(q[1])], [hi[0].max(q[0]), hi[1].max(q[1])])
    })
}

/// Even-odd test.
#[must_use]
pub fn inside(p: &[P2], q: P2) -> bool {
    let mut c = false;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        if (a[1] > q[1]) != (b[1] > q[1])
            && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            c = !c;
        }
    }
    c
}

/// Counter-clockwise rectangle.
#[must_use]
pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<P2> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}
