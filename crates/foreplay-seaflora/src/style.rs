// SPDX-License-Identifier: MPL-2.0
//! What can be changed on a plant, and how far. Every plant has a list of [`Knob`]s for a panel of
//! sliders; a [`Style`] holds where they stand and grows the plant that way. With every dial at its
//! usual value the plant is the one [`crate::grow`] gives, and a seed stays the same plant while a
//! slider moves.
//!
//! ```
//! use foreplay_seaflora::{Dial, SeaLod, SeaPlant, Style};
//! let mut style = Style::new(SeaPlant::TurtleGrass);
//! style.set(Dial::Length, 70.0); // centimetres
//! style.colour = Some([0.10, 0.02, 0.06]);
//! let tuft = style.grow(7, SeaLod::Near);
//! # assert!(tuft.bounds()[1].y > 0.3);
//! ```
use crate::kelp::KelpSpec;
use crate::rng::Rng;
use crate::{SeaLod, SeaMesh, SeaPlant, Skin, cove, grass, kelp, reef, sargassum};
use bevy_math::Vec3;

/// Something that can be turned up or down. Not every plant has every one: see [`knobs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Dial {
    /// Water from the root to the surface.
    Depth,
    /// How tall the stalk under the blades is.
    Stalk,
    Length,
    Width,
    /// How many leaves, sheets, stems or ropes.
    Fullness,
    /// How close together blades sit on a rope, or how often a bush forks.
    Branching,
    /// How far it opens outward.
    Spread,
    /// 0 stands stiff, 1 is as in nature, 2 is limp as wet paper. Also how far it gives in water.
    Softness,
    /// How frilled or curled it is.
    Ruffle,
    /// How many straps a blade is torn into.
    Straps,
    /// Gas berries.
    Berries,
    /// How far the canopy reaches over the surface.
    Canopy,
    /// Which way it lies, in degrees.
    Heading,
    /// 0 is a fresh clean plant, 0.5 as in nature, 1 worn and overgrown.
    Age,
    /// Turns every colour round the wheel, in degrees.
    Hue,
    /// 0 is grey, 1 as in nature.
    Colourful,
    Brightness,
    /// How much light comes through.
    Glow,
}

impl Dial {
    pub const ALL: [Self; 18] = [
        Self::Depth,
        Self::Stalk,
        Self::Length,
        Self::Width,
        Self::Fullness,
        Self::Branching,
        Self::Spread,
        Self::Softness,
        Self::Ruffle,
        Self::Straps,
        Self::Berries,
        Self::Canopy,
        Self::Heading,
        Self::Age,
        Self::Hue,
        Self::Colourful,
        Self::Brightness,
        Self::Glow,
    ];

    /// The name to save it under. It never changes.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Depth => "depth",
            Self::Stalk => "stalk",
            Self::Length => "length",
            Self::Width => "width",
            Self::Fullness => "fullness",
            Self::Branching => "branching",
            Self::Spread => "spread",
            Self::Softness => "softness",
            Self::Ruffle => "ruffle",
            Self::Straps => "straps",
            Self::Berries => "berries",
            Self::Canopy => "canopy",
            Self::Heading => "heading",
            Self::Age => "age",
            Self::Hue => "hue",
            Self::Colourful => "colourful",
            Self::Brightness => "brightness",
            Self::Glow => "glow",
        }
    }

    /// What it does, in plain words.
    #[must_use]
    pub const fn hint(self) -> &'static str {
        match self {
            Self::Depth => "how deep the water is where it stands",
            Self::Stalk => "how tall it stands before the blades begin",
            Self::Length => "how long it gets",
            Self::Width => "how wide or thick each piece is",
            Self::Fullness => "how many pieces one plant has",
            Self::Branching => "how busy it is with side pieces",
            Self::Spread => "how far it opens outward",
            Self::Softness => "from stiff to floppy, also in moving water",
            Self::Ruffle => "how wavy the edges are",
            Self::Straps => "how many straps each blade is torn into",
            Self::Berries => "how many little gas balls it has",
            Self::Canopy => "how far it lies out over the surface",
            Self::Heading => "which way it lies on the surface",
            Self::Age => "from fresh and clean to old and overgrown",
            Self::Hue => "turns all its colours round the rainbow",
            Self::Colourful => "from grey to very colourful",
            Self::Brightness => "how light or dark it is",
            Self::Glow => "how much sun shines through the leaves",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.key() == key)
    }
}

/// One slider of one plant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    pub dial: Dial,
    /// What to write beside the slider for this plant.
    pub label: &'static str,
    /// What it does, in plain words.
    pub hint: &'static str,
    /// `cm`, `mm`, `m`, `°`, or `×` for "times as much as usual"; empty for a plain number.
    pub unit: &'static str,
    pub least: f32,
    pub most: f32,
    pub usual: f32,
    /// Only whole numbers.
    pub whole: bool,
    /// One of the three or four to show first; the others can wait behind a "more".
    pub basic: bool,
}

const fn knob(
    dial: Dial,
    label: &'static str,
    unit: &'static str,
    [least, usual, most]: [f32; 3],
) -> Knob {
    Knob {
        dial,
        label,
        hint: dial.hint(),
        unit,
        least,
        most,
        usual,
        whole: false,
        basic: false,
    }
}

const fn count(dial: Dial, label: &'static str, [least, usual, most]: [f32; 3]) -> Knob {
    Knob {
        whole: true,
        ..knob(dial, label, "", [least, usual, most])
    }
}

const SOFT: Knob = knob(Dial::Softness, "Softness", "×", [0.0, 1.0, 2.0]);
const RUFFLE: Knob = knob(Dial::Ruffle, "Ruffles", "×", [0.0, 1.0, 2.0]);
const SPREAD: Knob = knob(Dial::Spread, "Spread", "×", [0.3, 1.0, 1.8]);
const AGE: Knob = knob(Dial::Age, "Age", "", [0.0, 0.5, 1.0]);
const HUE: Knob = knob(Dial::Hue, "Hue", "°", [-180.0, 0.0, 180.0]);
const COLOURFUL: Knob = knob(Dial::Colourful, "Colour strength", "×", [0.0, 1.0, 2.0]);
const BRIGHT: Knob = knob(Dial::Brightness, "Brightness", "×", [0.3, 1.0, 2.5]);
const GLOW: Knob = knob(Dial::Glow, "Light through it", "×", [0.0, 1.0, 1.6]);

const fn wide(label: &'static str) -> Knob {
    knob(Dial::Width, label, "×", [0.4, 1.0, 2.5])
}

const fn full(label: &'static str) -> Knob {
    knob(Dial::Fullness, label, "×", [0.3, 1.0, 2.5])
}

const fn long(label: &'static str, unit: &'static str, range: [f32; 3]) -> Knob {
    knob(Dial::Length, label, unit, range)
}

/// One to show first.
const fn fun(knob: Knob) -> Knob {
    Knob {
        basic: true,
        ..knob
    }
}

/// The sliders of a plant: the most fun first ([`Knob::basic`]), then the rest of its shape,
/// colours last.
#[must_use]
pub const fn knobs(plant: SeaPlant) -> &'static [Knob] {
    match plant {
        SeaPlant::TurtleGrass => {
            const K: &[Knob] = &[
                fun(long("Leaf length", "cm", [10.0, 36.0, 110.0])),
                fun(full("Leaves")),
                fun(SOFT),
                wide("Leaf width"),
                SPREAD,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::ManateeGrass => {
            const K: &[Knob] = &[
                fun(long("Leaf length", "cm", [10.0, 38.0, 110.0])),
                fun(full("Leaves")),
                fun(SOFT),
                wide("Leaf thickness"),
                SPREAD,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::Sargassum => {
            const K: &[Knob] = &[
                fun(long("Sprig size", "cm", [20.0, 40.0, 80.0])),
                fun(knob(Dial::Fullness, "Leaves", "×", [0.3, 1.0, 2.0])),
                fun(knob(Dial::Berries, "Gas berries", "×", [0.0, 1.0, 2.0])),
                wide("Leaf size"),
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::Halimeda => {
            const K: &[Knob] = &[
                fun(long("Height", "cm", [4.0, 11.0, 22.0])),
                fun(full("Stems")),
                fun(SOFT),
                wide("Disc size"),
                knob(Dial::Branching, "Forks", "×", [0.0, 1.0, 1.6]),
                SPREAD,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::Turf => {
            const K: &[Knob] = &[
                fun(long("Thread length", "mm", [4.0, 11.0, 40.0])),
                fun(full("Threads")),
                fun(SOFT),
                wide("Thread thickness"),
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::SeaLettuce => {
            const K: &[Knob] = &[
                fun(long("Sheet length", "cm", [5.0, 15.0, 40.0])),
                fun(full("Sheets")),
                fun(SOFT),
                wide("Sheet width"),
                RUFFLE,
                SPREAD,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::PeacocksTail => {
            const K: &[Knob] = &[
                fun(long("Fan size", "mm", [25.0, 55.0, 140.0])),
                fun(full("Fans")),
                fun(SOFT),
                Knob {
                    hint: "from open fans to closed cups",
                    ..knob(Dial::Ruffle, "Curl", "×", [0.65, 1.0, 1.4])
                },
                SPREAD,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::GiantKelp => {
            const K: &[Knob] = &[
                fun(long("Blade length", "cm", [25.0, 70.0, 140.0])),
                fun(count(Dial::Fullness, "Ropes", [1.0, 11.0, 40.0])),
                fun(SOFT),
                knob(Dial::Depth, "Water depth", "m", [2.0, 12.0, 40.0]),
                knob(Dial::Canopy, "Canopy reach", "m", [0.5, 4.0, 14.0]),
                knob(Dial::Heading, "Canopy heading", "°", [-180.0, 0.0, 180.0]),
                wide("Blade width"),
                knob(Dial::Branching, "Blades on a rope", "×", [0.4, 1.0, 1.8]),
                RUFFLE,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::Oarweed => {
            const K: &[Knob] = &[
                fun(long("Blade length", "cm", [25.0, 74.0, 180.0])),
                fun(SOFT),
                fun(knob(Dial::Stalk, "Stalk height", "cm", [15.0, 57.0, 200.0])),
                wide("Blade width"),
                count(Dial::Straps, "Straps", [5.0, 7.0, 9.0]),
                RUFFLE,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::WalkingKelp => {
            const K: &[Knob] = &[
                fun(long("Strap length", "cm", [20.0, 50.0, 120.0])),
                fun(full("Straps")),
                fun(SOFT),
                fun(knob(Dial::Stalk, "Trunk height", "cm", [25.0, 90.0, 250.0])),
                wide("Strap width"),
                RUFFLE,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::RedSheet => {
            const K: &[Knob] = &[
                fun(long("Sheet length", "cm", [8.0, 20.0, 55.0])),
                fun(full("Sheets")),
                fun(SOFT),
                wide("Sheet width"),
                RUFFLE,
                SPREAD,
                AGE,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::SeaComb => {
            const K: &[Knob] = &[
                fun(long("Height", "cm", [4.0, 12.0, 35.0])),
                fun(full("Stems")),
                fun(SOFT),
                wide("Twig thickness"),
                knob(Dial::Branching, "Twig length", "×", [0.3, 1.0, 1.6]),
                SPREAD,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }

        SeaPlant::CoralWeed => {
            const K: &[Knob] = &[
                fun(long("Height", "cm", [3.0, 8.5, 20.0])),
                fun(full("Stems")),
                fun(SOFT),
                wide("Bead thickness"),
                knob(Dial::Branching, "Twigs", "×", [0.0, 1.0, 1.3]),
                SPREAD,
                HUE,
                COLOURFUL,
                BRIGHT,
                GLOW,
            ];
            K
        }
    }
}

/// The surfaces a plant's leaves can be given instead of their own, with the name to show.
pub const MATERIALS: [(Skin, &str); 8] = [
    (Skin::Leather, "Smooth leather"),
    (Skin::Wrinkled, "Wrinkled kelp"),
    (Skin::Strap, "Veined grass"),
    (Skin::Film, "Thin film"),
    (Skin::Leaf, "Leaf with a rib"),
    (Skin::Nubbed, "Rough with nubs"),
    (Skin::Banded, "Chalky bands"),
    (Skin::Chalk, "Chalk"),
];

/// Where the dials of one plant stand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    plant: SeaPlant,
    set: [f32; Dial::ALL.len()],
    /// The leaves take this linear colour and keep their own light and dark. Stems stay brown.
    pub colour: Option<[f32; 3]>,
    /// One of [`MATERIALS`] for the leaves.
    pub material: Option<Skin>,
}

impl Style {
    /// Everything at its usual value.
    #[must_use]
    pub fn new(plant: SeaPlant) -> Self {
        let mut set = [1.0; Dial::ALL.len()];
        for k in knobs(plant) {
            set[k.dial as usize] = k.usual;
        }
        Self {
            plant,
            set,
            colour: None,
            material: None,
        }
    }

    #[must_use]
    pub const fn plant(&self) -> SeaPlant {
        self.plant
    }

    #[must_use]
    pub fn knob(&self, dial: Dial) -> Option<&'static Knob> {
        knobs(self.plant).iter().find(|k| k.dial == dial)
    }

    /// Where a dial stands; `None` if this plant has no such dial.
    #[must_use]
    pub fn get(&self, dial: Dial) -> Option<f32> {
        self.knob(dial).map(|_| self.set[dial as usize])
    }

    /// Turns a dial, no further than it goes, and gives back where it stands now. `None` and no
    /// change if this plant has no such dial or `to` is not a number.
    pub fn set(&mut self, dial: Dial, to: f32) -> Option<f32> {
        let k = self.knob(dial).filter(|_| !to.is_nan())?;
        let to = to.clamp(k.least, k.most);
        self.set[dial as usize] = if k.whole { to.round() } else { to };
        Some(self.set[dial as usize])
    }

    /// The same style with its shape and age shaken by the dice, for a bed in which no two plants
    /// are alike: `much` 0 changes nothing, 1 goes anywhere a slider goes. Depth, heading and
    /// colours stay.
    #[must_use]
    pub fn varied(&self, much: f32, seed: u64) -> Self {
        let mut out = *self;
        let mut rng = Rng::new(seed ^ 0xD1A1);
        for k in knobs(self.plant) {
            let to = rng.range(k.least, k.most);
            let fixed = matches!(
                k.dial,
                Dial::Depth
                    | Dial::Heading
                    | Dial::Hue
                    | Dial::Colourful
                    | Dial::Brightness
                    | Dial::Glow
            );
            if !fixed {
                let now = self.set[k.dial as usize];
                out.set(k.dial, now + (to - now) * much.clamp(0.0, 1.0));
            }
        }
        out
    }

    /// Grows one plant this way.
    #[must_use]
    pub fn grow(&self, seed: u64, lod: SeaLod) -> SeaMesh {
        let mut mesh = match self.plant {
            SeaPlant::TurtleGrass => grass::grow(&grass::TURTLE, self, seed, lod),
            SeaPlant::ManateeGrass => grass::grow(&grass::MANATEE, self, seed, lod),
            SeaPlant::Sargassum => sargassum::grow(self, seed, lod),
            SeaPlant::Halimeda => reef::halimeda(self, seed, lod),
            SeaPlant::Turf => reef::turf(self, seed, lod),
            SeaPlant::SeaLettuce => reef::sea_lettuce(self, seed, lod),
            SeaPlant::PeacocksTail => reef::peacocks_tail(self, seed, lod),
            SeaPlant::GiantKelp => kelp::styled(&self.kelp(), self, seed, lod),
            SeaPlant::Oarweed => cove::oarweed(self, seed, lod),
            SeaPlant::WalkingKelp => cove::walking_kelp(self, seed, lod),
            SeaPlant::RedSheet => cove::red_sheet(self, seed, lod),
            SeaPlant::SeaComb => cove::sea_comb(self, seed, lod),
            SeaPlant::CoralWeed => cove::coral_weed(self, seed, lod),
        };
        self.finish(&mut mesh);
        mesh
    }

    /// The numbers [`kelp::rope_points`] asks for.
    #[must_use]
    pub fn kelp(&self) -> KelpSpec {
        let v = |d: Dial| self.set[d as usize];
        KelpSpec {
            depth_m: v(Dial::Depth),
            fronds: v(Dial::Fullness) as u32,
            canopy_m: v(Dial::Canopy),
            canopy_heading: v(Dial::Heading).to_radians(),
        }
    }

    /// A dial as "times the usual": 1 where the plant has none.
    pub(crate) fn times(&self, dial: Dial) -> f32 {
        self.knob(dial)
            .filter(|k| k.usual != 0.0)
            .map_or(1.0, |k| self.set[dial as usize] / k.usual)
    }

    /// A number of parts, turned up or down by a dial, never none.
    pub(crate) fn many(&self, usual: usize, dial: Dial) -> usize {
        ((usual as f32 * self.times(dial)).round() as usize).max(1)
    }

    /// An age of 0 to 1, made younger or older.
    pub(crate) fn aged(&self, age: f32) -> f32 {
        let d = self
            .knob(Dial::Age)
            .map_or(0.5, |_| self.set[Dial::Age as usize]);
        if d <= 0.5 {
            age * (d * 2.0)
        } else {
            age + (0.95 - age).max(0.0) * (d - 0.5) * 1.7
        }
    }

    /// Whether a dial stands at its usual place.
    pub(crate) fn plain(&self, dial: Dial) -> bool {
        self.knob(dial)
            .is_none_or(|k| k.usual == self.set[dial as usize])
    }

    /// What needs no growing: colours, material, light, and how far the water bends it.
    fn finish(&self, mesh: &mut SeaMesh) {
        let soft = self.times(Dial::Softness);
        // plants without a stalk lean by their height: a taller one must not lean further
        let tall = match self.plant {
            SeaPlant::GiantKelp
            | SeaPlant::Oarweed
            | SeaPlant::WalkingKelp
            | SeaPlant::SeaComb
            | SeaPlant::Sargassum => 1.0,
            _ => self.times(Dial::Length),
        };
        if soft != 1.0 || tall != 1.0 {
            for v in &mut mesh.vertices {
                // no plant bends much further than flat
                v.sway[1] = (v.sway[1] / tall * soft).min(v.sway[1].max(1.55));
                v.sway[3] *= soft;
            }
        }
        if let Some(skin) = self.material {
            for v in mesh.vertices.iter_mut().filter(|v| leafy(v.look[2])) {
                v.look[2] = f32::from(skin as u8) + v.look[2].fract();
            }
        }
        let plain = [Dial::Hue, Dial::Colourful, Dial::Brightness, Dial::Glow]
            .into_iter()
            .all(|d| self.plain(d));
        if plain && self.colour.is_none() {
            return;
        }
        let at = |d: Dial| self.set[d as usize];
        let (sin, cos) = at(Dial::Hue).to_radians().sin_cos();
        let body = self.plant.body();
        for v in &mut mesh.vertices {
            let [r, g, b, thin] = v.color;
            let mut c = Vec3::new(r, g, b);
            if let Some(pick) = self.colour.filter(|_| leafy(v.look[2])) {
                let share = light(c) / body;
                // crust and bleached ends are not dyed
                let pale = ((share - 3.0) / 3.0).clamp(0.0, 1.0);
                c = (Vec3::from(pick) * share).lerp(c, pale);
            }
            // round the grey axis, so that light stays about as light
            let axis = Vec3::splat(1.0 / 3.0_f32.sqrt());
            let was = light(c);
            c = c * cos + axis.cross(c) * sin + axis * (axis.dot(c) * (1.0 - cos));
            c = c.max(Vec3::ZERO);
            c *= was / light(c).max(1e-6);
            c = Vec3::splat(was) + (c - Vec3::splat(was)) * at(Dial::Colourful);
            c = (c * at(Dial::Brightness)).clamp(Vec3::ZERO, Vec3::ONE);
            v.color = c.extend((thin * at(Dial::Glow)).min(1.0)).to_array();
        }
    }
}

/// How bright a linear colour looks.
fn light(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Leaves, blades and discs, not stems and floats.
pub(crate) fn leafy(look: f32) -> bool {
    let skin = look as u8;
    skin != Skin::Stem as u8 && skin != Skin::Float as u8
}

/// What a plant grows on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ground {
    Sand,
    Rock,
    /// It floats on the sea.
    Surface,
}

/// Where a plant usually grows: what a tool that places plants starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Habit {
    pub ground: Ground,
    /// Metres from one to the next where they stand close.
    pub spacing_m: f32,
    /// How much of the ground they cover inside a patch, 0 to 1.
    pub cover: f32,
    /// Smallest and largest, times the size it is grown at. Giant kelp must stay at 1: its canopy
    /// lies on the surface.
    pub size: [f32; 2],
    /// It clings to slopes up to this many degrees; over 90 also under ledges.
    pub steepest_deg: f32,
    /// 0 stands square to the ground, 1 straight up.
    pub upright: f32,
    /// Shallowest and deepest water, in metres.
    pub depth_m: [f32; 2],
}

/// Where a plant usually grows.
#[must_use]
pub const fn habit(plant: SeaPlant) -> Habit {
    use Ground::{Rock, Sand, Surface};
    let (ground, spacing_m, cover, size, steepest_deg, upright, depth_m) = match plant {
        SeaPlant::TurtleGrass => (Sand, 0.125, 0.66, [0.7, 1.1], 25.0, 1.0, [0.5, 12.0]),
        SeaPlant::ManateeGrass => (Sand, 0.30, 0.42, [0.7, 1.1], 25.0, 1.0, [0.5, 14.0]),
        SeaPlant::Sargassum => (Surface, 0.12, 0.5, [0.8, 1.2], 90.0, 1.0, [0.5, 9000.0]),
        SeaPlant::Halimeda => (Sand, 0.5, 0.35, [0.7, 1.1], 60.0, 0.5, [0.5, 40.0]),
        SeaPlant::Turf => (Rock, 0.035, 0.9, [0.7, 1.4], 100.0, 0.1, [0.0, 40.0]),
        SeaPlant::SeaLettuce => (Rock, 0.25, 0.4, [0.45, 1.0], 70.0, 0.45, [0.0, 12.0]),
        SeaPlant::PeacocksTail => (Rock, 0.14, 0.4, [0.6, 1.1], 65.0, 0.35, [0.5, 20.0]),
        SeaPlant::GiantKelp => (Rock, 2.8, 0.7, [1.0, 1.0], 35.0, 1.0, [4.0, 30.0]),
        SeaPlant::Oarweed => (Rock, 0.45, 0.5, [0.7, 1.1], 50.0, 0.75, [1.0, 25.0]),
        SeaPlant::WalkingKelp => (Rock, 0.8, 0.4, [0.7, 1.0], 45.0, 0.8, [2.0, 35.0]),
        SeaPlant::RedSheet => (Rock, 0.28, 0.45, [0.6, 1.15], 80.0, 0.35, [1.0, 25.0]),
        SeaPlant::SeaComb => (Rock, 0.12, 0.5, [0.7, 1.3], 85.0, 0.3, [1.0, 35.0]),
        SeaPlant::CoralWeed => (Rock, 0.10, 0.5, [0.7, 1.25], 85.0, 0.25, [0.5, 30.0]),
    };
    Habit {
        ground,
        spacing_m,
        cover,
        size,
        steepest_deg,
        upright,
        depth_m,
    }
}
