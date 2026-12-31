// SPDX-License-Identifier: MPL-2.0
//! What can be changed on a land plant, and how far. Every plant has a list of [`Knob`]s for a
//! panel of sliders; a [`Style`] holds where they stand and grows the plant that way. A seed stays
//! the same plant while a slider moves.
//!
//! ```
//! use foreplay_flora::garden::{Dial, LandLod, LandPlant, Season, Style};
//! let mut style = Style::new(LandPlant::Birch);
//! style.set(Dial::Height, 14.0); // metres
//! style.set(Dial::Wind, 0.6);
//! style.season = Season::Autumn;
//! let tree = style.grow(7, LandLod::Far);
//! # assert!(tree.bounds()[1].y > 9.0);
//! ```
use super::mesh::{Field, LandMesh, LandVertex, Tissue, light};
use super::{BarkSite, LandPlant, Sort, small, tree};
use crate::grow::TreeModel;
use crate::rng::{Rng, vnoise};
use bevy_math::Vec3;
use std::sync::LazyLock;

/// Level of detail. For anything smaller than a tree `Distant` is `Far`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LandLod {
    Near,
    Middle,
    Far,
    Distant,
}

impl LandLod {
    pub const ALL: [Self; 4] = [Self::Near, Self::Middle, Self::Far, Self::Distant];
}

macro_rules! dials {
    ($($name:ident $key:literal $hint:literal,)*) => {
        /// Something that can be turned up or down. Not every plant has every one: see [`knobs`].
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum Dial { $($name,)* }

        impl Dial {
            pub const ALL: [Self; [$($key),*].len()] = [$(Self::$name),*];

            /// The name to save it under. It never changes.
            #[must_use]
            pub const fn key(self) -> &'static str {
                match self { $(Self::$name => $key,)* }
            }
            /// What it does, in plain words.
            #[must_use]
            pub const fn hint(self) -> &'static str {
                match self { $(Self::$name => $hint,)* }
            }
        }
    };
}

dials! {
    Height "height" "how tall it gets",
    Spread "spread" "how far it opens outward",
    Fullness "fullness" "how many leaves it has",
    Stems "stems" "how many come up together",
    LeafSize "leaf_size" "how large each leaf is",
    LeafWidth "leaf_width" "how wide each leaf is",
    FlowerSize "flower_size" "how large each flower is",
    Opening "opening" "from a closed bud to wide open",
    SeedHeads "seed_heads" "how far the stalks with seeds have come up",
    Trunk "thickness" "how thick the wood is",
    Bare "bare" "how high up the first branches start",
    Softness "softness" "from stiff to floppy",
    Droop "droop" "from reaching up to hanging down",
    Lean "lean" "how far it leans over",
    Wind "wind" "how much years of wind have shaped it",
    Crooked "crooked" "from straight to gnarled",
    Moss "moss" "how far moss has climbed up it",
    Age "age" "from fresh and green to old and dry",
    Hue "hue" "turns all its colours round the rainbow",
    Colourful "colourful" "from grey to very colourful",
    Brightness "brightness" "how light or dark it is",
    Glow "glow" "how much sun shines through the leaves",
}

impl Dial {
    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.key() == key)
    }
}

/// The time of the year, for plants whose leaves change: see [`LandPlant::species`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Season {
    Spring,
    #[default]
    Summer,
    EarlyAutumn,
    Autumn,
    Winter,
}

impl Season {
    /// With the key to save it under and the name to show.
    pub const ALL: [(Self, &'static str, &'static str); 5] = [
        (Self::Spring, "spring", "Spring"),
        (Self::Summer, "summer", "Summer"),
        (Self::EarlyAutumn, "early_autumn", "Leaves turning"),
        (Self::Autumn, "autumn", "Autumn"),
        (Self::Winter, "winter", "Winter, bare"),
    ];
}

/// What the leaves are made of, instead of their own surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Finish {
    Waxy,
    Velvet,
    Paper,
    Variegated,
    Spotted,
    RedEdged,
    Frosted,
}

impl Finish {
    /// With the key to save it under and the name to show.
    pub const ALL: [(Self, &'static str, &'static str); 7] = [
        (Self::Waxy, "waxy", "Waxy and shiny"),
        (Self::Velvet, "velvet", "Soft velvet"),
        (Self::Paper, "paper", "Dry paper"),
        (Self::Variegated, "variegated", "White edges"),
        (Self::Spotted, "spotted", "Pale spots"),
        (Self::RedEdged, "red_edged", "Red edges"),
        (Self::Frosted, "frosted", "Frost"),
    ];

    /// 0 is wet and shiny, 1 is dry.
    #[must_use]
    pub const fn rough(self) -> f32 {
        match self {
            Self::Waxy => 0.22,
            Self::Velvet => 1.0,
            Self::Paper => 0.95,
            Self::Frosted => 0.55,
            Self::Variegated | Self::Spotted | Self::RedEdged => 0.6,
        }
    }

    fn paint(self, v: &LandVertex, c: Vec3) -> Vec3 {
        let [across, along] = v.leaf;
        let edge = across.abs().max((along * 2.0 - 1.0).max(0.0) * 0.9);
        let p = Vec3::from(v.position);
        let bright = light(c);
        match self {
            Self::Waxy => c * 0.86,
            Self::Velvet => c.lerp(Vec3::splat(bright * 1.6), 0.35) * 1.15,
            Self::Paper => {
                let straw = Vec3::new(1.55, 1.05, 0.42) * bright;
                c.lerp(straw, 0.55) * 1.1
            }
            Self::Variegated => {
                let wave = (vnoise(p.x * 61.0 + p.y * 43.0, p.z * 61.0, 31) - 0.5) * 0.5;
                let k = ((edge + wave - 0.52) * 4.0).clamp(0.0, 1.0);
                c.lerp(Vec3::new(4.3, 4.0, 2.5) * bright, k * 0.85)
            }
            Self::Spotted => {
                let k = ((vnoise(p.x * 170.0 + p.y * 90.0, p.z * 170.0, 37) - 0.60) * 7.0)
                    .clamp(0.0, 1.0);
                c.lerp(Vec3::new(3.6, 3.5, 2.6) * bright, k * 0.8)
            }
            Self::RedEdged => {
                let k = ((edge - 0.45) * 2.4).clamp(0.0, 1.0);
                c.lerp(Vec3::new(3.1, 0.35, 0.40) * bright, k * 0.85)
            }
            Self::Frosted => {
                let k = (0.35 + 0.35 * edge + 0.3 * v.normal[1].abs()) * 0.8;
                c.lerp(Vec3::new(0.52, 0.60, 0.68), k)
            }
        }
    }
}

/// One slider of one plant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    pub dial: Dial,
    /// What to write beside the slider for this plant.
    pub label: &'static str,
    pub hint: &'static str,
    /// `m`, `cm`, `%`, `°`, or `×` for "times as much as usual"; empty for a plain number.
    pub unit: &'static str,
    pub least: f32,
    pub most: f32,
    pub usual: f32,
    /// Only whole numbers.
    pub whole: bool,
    /// One of the three or four to show first; the others can wait behind a "more".
    pub basic: bool,
}

/// The sliders of a plant: the most fun first ([`Knob::basic`]), then the rest of its shape,
/// colours last.
#[must_use]
pub fn knobs(plant: LandPlant) -> &'static [Knob] {
    static ALL: LazyLock<Vec<Vec<Knob>>> =
        LazyLock::new(|| LandPlant::ALL.into_iter().map(list).collect());
    &ALL[plant as usize]
}

fn knob(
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

fn list(plant: LandPlant) -> Vec<Knob> {
    use Dial as D;
    use LandPlant as P;
    let times = |dial, label, ends: [f32; 2]| knob(dial, label, "×", [ends[0], 1.0, ends[1]]);
    let part = |dial, label| knob(dial, label, "", [0.0, 0.0, 1.0]);
    let count = |label, ends| Knob {
        whole: true,
        ..knob(D::Stems, label, "", ends)
    };
    let hint = |k: Knob, hint| Knob { hint, ..k };
    let cm = |label, usual: f32, ends: [f32; 2]| {
        knob(
            D::Height,
            label,
            "cm",
            [usual * ends[0], usual, usual * ends[1]],
        )
    };
    let leaning = knob(D::Lean, "Lean", "°", [0.0, 0.0, 45.0]);
    let droop = knob(D::Droop, "Droop", "", [-1.0, 0.0, 1.0]);
    let age = knob(D::Age, "Dryness", "", [0.0, 0.0, 1.0]);
    // how many of the first are shown at once
    let mut first = 3;
    let mut out = match plant.sort() {
        Sort::Tree | Sort::Shrub => {
            let height = |usual: f32| {
                knob(
                    D::Height,
                    "Height",
                    "m",
                    [(usual * 0.12).max(0.5), usual, usual * 2.0],
                )
            };
            match plant {
                P::Mangrove => vec![
                    height(5.2),
                    times(D::Spread, "Width", [0.5, 1.8]),
                    times(D::Fullness, "Leaves", [0.0, 2.0]),
                    times(D::LeafSize, "Leaf size", [0.4, 2.5]),
                    droop,
                    leaning,
                    part(D::Wind, "Windswept"),
                    part(D::Crooked, "Gnarled"),
                ],
                P::CoconutPalm => vec![
                    height(12.0),
                    hint(times(D::Fullness, "Leaves", [0.2, 1.6]), "how many leaves the crown has"),
                    hint(times(D::Spread, "Crown width", [0.5, 1.5]), "how long its leaves are"),
                    times(D::LeafSize, "Leaflet size", [0.4, 2.0]),
                    times(D::Trunk, "Trunk thickness", [0.4, 2.5]),
                    droop,
                    leaning,
                    part(D::Wind, "Windswept"),
                    hint(part(D::Crooked, "Crooked"), "from straight to wavy"),
                ],
                P::Banana => vec![
                    height(3.2),
                    count("Stems", [1.0, 3.0, 9.0]),
                    hint(times(D::Fullness, "Leaves", [0.3, 1.6]), "how many leaves a stem has"),
                    times(D::LeafSize, "Leaf size", [0.4, 1.6]),
                    times(D::LeafWidth, "Leaf width", [0.4, 1.8]),
                    times(D::Spread, "Clump width", [0.4, 2.5]),
                    hint(knob(D::Age, "Torn", "", [0.0, 0.5, 1.0]), "how far the wind has torn its leaves"),
                    droop,
                    leaning,
                    part(D::Wind, "Windswept"),
                ],
                P::Bamboo => vec![
                    knob(D::Height, "Height", "m", [2.0, 11.0, 24.0]),
                    count("Canes", [1.0, 5.0, 16.0]),
                    times(D::Fullness, "Leaves", [0.0, 2.0]),
                    times(D::Spread, "Clump width", [0.4, 2.5]),
                    times(D::Trunk, "Cane thickness", [0.4, 2.5]),
                    times(D::LeafSize, "Leaf size", [0.4, 2.5]),
                    leaning,
                    part(D::Wind, "Windswept"),
                    hint(part(D::Crooked, "Crooked"), "from straight to wavy"),
                ],
                _ => {
                    let sp = plant.species().expect("a tree with a recipe");
                    let needles = sp.evergreen && sp.form == crate::species::Form::Conifer;
                    let mut v = vec![
                        height((sp.height.0 + sp.height.1) * 0.5),
                        times(D::Spread, "Crown width", [0.4, 2.0]),
                        times(
                            D::Fullness,
                            if needles { "Needles" } else { "Leaves" },
                            [0.0, 2.0],
                        ),
                        times(
                            D::LeafSize,
                            if needles {
                                "Needle size"
                            } else {
                                "Leaf size"
                            },
                            [0.4, 2.5],
                        ),
                        times(D::Trunk, "Trunk thickness", [0.4, 2.5]),
                        droop,
                        leaning,
                        part(D::Wind, "Windswept"),
                        part(D::Crooked, "Gnarled"),
                        part(D::Moss, "Moss"),
                    ];
                    if matches!(plant, P::Bougainvillea | P::Hibiscus) {
                        let much = times(D::Opening, "Bloom", [0.0, 2.0]);
                        v.insert(3, hint(much, "how many flowers are out"));
                        v.insert(4, times(D::FlowerSize, "Flower size", [0.4, 2.5]));
                    }
                    if plant.sort() == Sort::Shrub && sp.evergreen {
                        // no one sees its wood
                        v.retain(|k| !matches!(k.dial, D::Trunk | D::Moss));
                    }
                    if plant.sort() != Sort::Shrub {
                        let usual = (sp.crown_base * 100.0).max(2.0);
                        v.insert(5, knob(D::Bare, "Bare trunk", "%", [2.0, usual, 85.0]));
                    }
                    v
                }
            }
        }
        Sort::Fern => {
            let usual = match plant {
                P::WoodFern => 36.0,
                P::SwordFern => 52.0,
                P::LadyFern => 44.0,
                P::HartsTongue => 27.0,
                P::Maidenhair => 28.0,
                _ => 17.0,
            };
            let mut v = vec![cm("Height", usual, [0.3, 3.0])];
            if plant != P::ResurrectionFern {
                v.push(hint(
                    times(D::Fullness, "Fronds", [0.3, 2.5]),
                    "how many fronds it has",
                ));
            }
            v.push(times(D::Spread, "Spread", [0.5, 1.6]));
            v.push(if plant == P::HartsTongue {
                times(D::LeafWidth, "Frond width", [0.4, 2.5])
            } else {
                times(D::LeafSize, "Leaflet size", [0.4, 1.8])
            });
            v.push(droop);
            v.push(if plant == P::ResurrectionFern {
                hint(age, "it curls up when it is dry")
            } else {
                age
            });
            v
        }
        Sort::Grass => {
            let usual = match plant {
                P::RedFescue => 24.0,
                P::HairGrass => 41.0,
                P::Beachgrass => 58.0,
                P::Bluegrass => 18.0,
                _ => 12.0,
            };
            first = 4;
            vec![
                hint(cm("Length", usual, [0.25, 3.5]), "how long the blades are"),
                hint(
                    times(D::Fullness, "Blades", [0.3, 3.0]),
                    "how many blades a tuft has",
                ),
                knob(
                    D::SeedHeads,
                    "Seed heads",
                    "",
                    [0.0, if plant == P::BlueGrama { 1.0 } else { 0.5 }, 1.0],
                ),
                knob(D::Age, "Dryness", "", [0.0, 0.1, 1.0]),
                times(D::Softness, "Softness", [0.0, 1.6]),
                times(D::LeafWidth, "Blade width", [0.4, 2.5]),
                times(D::Spread, "Spread", [0.3, 2.5]),
                part(D::Wind, "Windswept"),
            ]
        }
        Sort::Low => match plant {
            P::Moss => vec![
                knob(D::Height, "Height", "cm", [0.5, 1.3, 5.0]),
                times(D::Spread, "Patch width", [0.4, 3.0]),
                hint(
                    times(D::Fullness, "Thickness", [0.3, 2.0]),
                    "from thin to thick",
                ),
                age,
            ],
            P::Mushrooms => vec![
                cm("Height", 3.4, [0.4, 8.0]),
                count("How many", [1.0, 6.0, 30.0]),
                hint(
                    times(D::FlowerSize, "Cap size", [0.4, 3.5]),
                    "how wide the caps are",
                ),
                hint(
                    knob(D::Opening, "Cap shape", "", [0.0, 0.58, 1.0]),
                    "from pointed bells to flat plates",
                ),
                times(D::Trunk, "Stalk thickness", [0.4, 4.0]),
                part(D::Crooked, "Crooked"),
                age,
            ],
            _ => vec![
                cm(
                    "Height",
                    if plant == P::WoodSorrel { 12.0 } else { 16.0 },
                    [0.3, 3.0],
                ),
                times(D::Fullness, "Leaves", [0.3, 2.5]),
                times(D::Spread, "Spread", [0.5, 1.6]),
                if plant == P::Ribwort {
                    times(D::LeafWidth, "Leaf width", [0.4, 2.5])
                } else {
                    times(D::LeafSize, "Leaf size", [0.4, 1.8])
                },
                droop,
                age,
            ],
        },
        Sort::Flower => {
            let tall = plant.flower().expect("a flower").height_m() * 100.0;
            let stems = match plant {
                P::Sunflower | P::WaterLily | P::MothOrchid => 1.0,
                P::BeardedIris | P::LadysSlipper | P::NakedLady => 2.0,
                P::DogRose
                | P::ApothecaryRose
                | P::SpiderLily
                | P::CornPoppy
                | P::WildGeranium
                | P::Daffodil => 3.0,
                P::SeaThrift => 7.0,
                _ => 4.0,
            };
            first = 4;
            let size = if plant == P::WaterLily {
                hint(
                    cm("Size", 34.0, [0.3, 4.0]),
                    "how large the pads and flowers are",
                )
            } else {
                cm("Height", tall, [0.3, 3.0])
            };
            let mut v = vec![
                size,
                count(
                    if plant == P::WaterLily {
                        "Plants"
                    } else {
                        "Stems"
                    },
                    [1.0, stems, 16.0],
                ),
                times(D::FlowerSize, "Flower size", [0.4, 2.5]),
                knob(D::Opening, "Bloom", "", [0.0, 1.0, 1.0]),
                hint(
                    times(D::Spread, "Bunch width", [0.4, 2.5]),
                    "how far apart they come up, if there is more than one",
                ),
            ];
            if plant.leafy() {
                v.push(times(D::Fullness, "Leaves", [0.0, 2.0]));
                v.push(times(
                    D::LeafSize,
                    if plant == P::WaterLily {
                        "Pad size"
                    } else {
                        "Leaf size"
                    },
                    [0.4, 2.0],
                ));
            }
            if plant != P::WaterLily {
                v.push(leaning);
                v.push(part(D::Wind, "Windswept"));
                v.push(part(D::Crooked, "Crooked"));
            }
            v.push(Knob {
                label: "Wilting",
                hint: "from fresh to faded",
                ..age
            });
            v
        }
        Sort::Litter if plant == P::Twigs => vec![
            hint(cm("Length", 14.0, [0.3, 5.0]), "how long the twigs are"),
            hint(
                times(D::Fullness, "How many", [0.3, 4.0]),
                "how many twigs lie here",
            ),
            times(D::Trunk, "Thickness", [0.4, 4.0]),
            times(D::Spread, "Patch width", [0.4, 2.5]),
            part(D::Crooked, "Crooked"),
        ],
        Sort::Litter => vec![
            hint(
                times(D::Fullness, "How many", [0.2, 5.0]),
                "how many leaves lie here",
            ),
            times(D::LeafSize, "Leaf size", [0.4, 3.0]),
            hint(
                knob(D::Age, "Age", "", [0.0, 0.55, 1.0]),
                "from fresh gold to rotten brown",
            ),
            times(D::Spread, "Patch width", [0.4, 2.5]),
            hint(
                times(D::Softness, "Curl", [0.0, 2.5]),
                "from flat to curled up",
            ),
        ],
    };
    for k in &mut out[..first] {
        k.basic = true;
    }
    out.push(knob(D::Hue, "Hue", "°", [-180.0, 0.0, 180.0]));
    out.push(times(D::Colourful, "Colour strength", [0.0, 2.0]));
    out.push(times(D::Brightness, "Brightness", [0.3, 2.5]));
    if plant != P::Twigs {
        out.push(times(D::Glow, "Light through it", [0.0, 1.6]));
    }
    out
}

/// Where the dials of one plant stand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    plant: LandPlant,
    set: [f32; Dial::ALL.len()],
    /// Only trees and shrubs follow it.
    pub season: Season,
    /// For the leaves.
    pub finish: Option<Finish>,
    /// The leaves take this linear colour and keep their own light and dark.
    pub leaf_colour: Option<[f32; 3]>,
    /// For petals, and for the caps of mushrooms.
    pub flower_colour: Option<[f32; 3]>,
    /// For bark, cane and twigs.
    pub wood_colour: Option<[f32; 3]>,
    /// Conditions at the roots, shared across every level of detail.
    pub bark_site: BarkSite,
    /// How deep the water over its foot is, for plants that reach up to the surface.
    pub water_m: Option<f32>,
}

impl Style {
    /// Everything at its usual value.
    #[must_use]
    pub fn new(plant: LandPlant) -> Self {
        let mut set = [f32::NAN; Dial::ALL.len()];
        for k in knobs(plant) {
            set[k.dial as usize] = k.usual;
        }
        Self {
            plant,
            set,
            season: Season::Summer,
            finish: None,
            leaf_colour: None,
            flower_colour: None,
            wood_colour: None,
            bark_site: BarkSite::default(),
            water_m: None,
        }
        .without_nan()
    }

    /// Dials the plant does not have stand where they change nothing.
    fn without_nan(mut self) -> Self {
        for (d, v) in Dial::ALL.into_iter().zip(&mut self.set) {
            if v.is_nan() {
                *v = match d {
                    Dial::Droop
                    | Dial::Lean
                    | Dial::Wind
                    | Dial::Crooked
                    | Dial::Moss
                    | Dial::Age
                    | Dial::Hue => 0.0,
                    _ => 1.0,
                };
            }
        }
        self
    }

    #[must_use]
    pub const fn plant(&self) -> LandPlant {
        self.plant
    }

    #[must_use]
    pub fn knob(&self, dial: Dial) -> Option<&'static Knob> {
        knobs(self.plant).iter().find(|k| k.dial == dial)
    }

    /// Where a dial stands; `None` if this plant has no such dial.
    #[must_use]
    pub fn get(&self, dial: Dial) -> Option<f32> {
        self.knob(dial).map(|_| self.at(dial))
    }

    /// Turns a dial, no further than it goes, and gives back where it stands now. `None` and no
    /// change if this plant has no such dial or `to` is not a number.
    pub fn set(&mut self, dial: Dial, to: f32) -> Option<f32> {
        let k = self.knob(dial).filter(|_| !to.is_nan())?;
        let to = to.clamp(k.least, k.most);
        self.set[dial as usize] = if k.whole { to.round() } else { to };
        Some(self.at(dial))
    }

    /// The same style with its shape shaken by the dice, for a wood in which no two plants are
    /// alike: `much` 0 changes nothing, 1 goes anywhere a slider goes. Colours stay.
    #[must_use]
    pub fn varied(&self, much: f32, seed: u64) -> Self {
        let mut out = *self;
        let mut rng = Rng::new(seed ^ 0xD1A1);
        for k in knobs(self.plant) {
            let to = rng.range(k.least, k.most);
            if !matches!(
                k.dial,
                Dial::Hue | Dial::Colourful | Dial::Brightness | Dial::Glow
            ) {
                let now = self.at(k.dial);
                out.set(k.dial, now + (to - now) * much.clamp(0.0, 1.0));
            }
        }
        out
    }

    /// Grows one plant this way.
    #[must_use]
    pub fn grow(&self, seed: u64, lod: LandLod) -> LandMesh {
        let mut mesh = match self.plant.species() {
            Some(sp) => tree::grow(self, sp, seed, lod),
            None => small::grow(self, seed, lod),
        };
        mesh.turn_wood_out();
        self.colour(&mut mesh);
        mesh
    }

    /// Grows one tree with room for about `leaf_vertices` vertices of leaves, for a game that has
    /// its own steps of detail. Fewer leaves are larger ones, so that the crown stays as full.
    /// Plants without a recipe as a tree grow as [`Self::grow`] does.
    #[must_use]
    pub fn grow_within(&self, seed: u64, lod: LandLod, leaf_vertices: usize) -> LandMesh {
        let Some(sp) = self.plant.species() else {
            return self.grow(seed, lod);
        };
        let mut mesh = tree::grow_within(self, sp, seed, lod, leaf_vertices);
        mesh.turn_wood_out();
        self.colour(&mut mesh);
        mesh
    }

    /// The forest's own model under a tree or shrub, before the sliders shape it: 90,000 leaves
    /// for an oak, for games that draw it with [`crate::render`]. `None` for other plants.
    #[must_use]
    pub fn model(&self, seed: u64) -> Option<TreeModel> {
        let sp = self.plant.species()?;
        Some(tree::model(self, sp, seed).model.clone())
    }

    /// 0 is wet and shiny, 1 is dry.
    #[must_use]
    pub fn rough(&self, tissue: Tissue) -> f32 {
        match tissue {
            Tissue::Wood => 0.92 - 0.38 * self.bark_site.bounded().wetness,
            Tissue::Leaf => self.finish.map_or(0.55, Finish::rough),
            Tissue::Petal if self.plant == LandPlant::Mushrooms => 0.35,
            _ => 0.65,
        }
    }

    pub(super) const fn at(&self, dial: Dial) -> f32 {
        self.set[dial as usize]
    }

    /// A dial as "times the usual".
    pub(super) fn times(&self, dial: Dial) -> f32 {
        self.knob(dial)
            .filter(|k| k.usual != 0.0)
            .map_or(1.0, |k| self.at(dial) / k.usual)
    }

    /// Whether a dial stands at its usual place.
    pub(super) fn plain(&self, dial: Dial) -> bool {
        self.knob(dial).is_none_or(|k| k.usual == self.at(dial))
    }

    /// The bending every plant can have.
    pub(super) fn field(&self, high: f32, wide: f32, seed: u64) -> Field {
        Field {
            droop: self.at(Dial::Droop),
            lean: self.at(Dial::Lean).to_radians(),
            wind: self.at(Dial::Wind),
            // of twigs it is the grower's own
            crooked: if self.plant == LandPlant::Twigs {
                0.0
            } else {
                self.at(Dial::Crooked)
            },
            ..Field::new(high, wide, seed)
        }
    }

    fn colour(&self, mesh: &mut LandMesh) {
        // grass and litter dry in the growing
        let dry = if matches!(self.plant.sort(), Sort::Grass | Sort::Litter)
            || self.plant == LandPlant::Banana
            || self.plant == LandPlant::ResurrectionFern
        {
            0.0
        } else {
            self.at(Dial::Age)
        };
        if let Some(finish) = self.finish {
            for v in mesh
                .vertices
                .iter_mut()
                .filter(|v| v.tissue == Tissue::Leaf)
            {
                v.color = finish.paint(v, v.color.into()).to_array();
            }
        }
        let picks = [
            (Tissue::Leaf, self.leaf_colour),
            (Tissue::Petal, self.flower_colour),
            (Tissue::Wood, self.wood_colour),
        ];
        for (tissue, pick) in picks {
            let Some(pick) = pick else { continue };
            let of = || mesh.vertices.iter().filter(|v| v.tissue == tissue);
            let sum: f32 = of().map(|v| light(v.color.into())).sum();
            let body = (sum / of().count().max(1) as f32).max(1e-4);
            for v in mesh.vertices.iter_mut().filter(|v| v.tissue == tissue) {
                let share = light(v.color.into()) / body;
                v.color = (Vec3::from(pick) * share).to_array();
            }
        }
        let plain = [Dial::Hue, Dial::Colourful, Dial::Brightness, Dial::Glow]
            .into_iter()
            .all(|d| self.plain(d));
        if plain && dry == 0.0 && self.finish.is_none() && picks.iter().all(|p| p.1.is_none()) {
            return;
        }
        let (sin, cos) = self.at(Dial::Hue).to_radians().sin_cos();
        for v in &mut mesh.vertices {
            let mut c = Vec3::from(v.color);
            if dry > 0.0 && v.tissue != Tissue::Wood {
                let p = Vec3::from(v.position);
                // tips and edges go first
                let spot = vnoise(p.x * 37.0 + p.y * 29.0, p.z * 37.0, 41);
                let k = (dry * 1.7 - 0.55 + 0.45 * v.leaf[1] * v.leaf[1] + (spot - 0.5) * 0.5)
                    .clamp(0.0, 1.0)
                    * dry.sqrt();
                let straw = match v.tissue {
                    Tissue::Petal => Vec3::new(0.26, 0.13, 0.055),
                    _ => Vec3::new(0.30, 0.175, 0.060),
                };
                c = c.lerp(
                    straw * (0.6 + 0.8 * spot) * (0.4 + light(c) * 4.0).min(1.2),
                    k,
                );
            }
            // round the grey axis, so that light stays about as light
            let axis = Vec3::splat(1.0 / 3.0_f32.sqrt());
            let was = light(c);
            c = c * cos + axis.cross(c) * sin + axis * (axis.dot(c) * (1.0 - cos));
            c = c.max(Vec3::ZERO);
            c *= was / light(c).max(1e-6);
            c = Vec3::splat(was) + (c - Vec3::splat(was)) * self.at(Dial::Colourful);
            c = (c * self.at(Dial::Brightness)).clamp(Vec3::ZERO, Vec3::ONE);
            v.color = c.to_array();
            v.glow = (v.glow * self.at(Dial::Glow)).min(1.0);
        }
    }
}
