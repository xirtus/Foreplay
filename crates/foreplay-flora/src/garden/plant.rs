// SPDX-License-Identifier: MPL-2.0
//! Every plant that grows on land, and where it likes to stand.
use crate::flowers::FlowerSpecies;
use crate::grass::GrassSpecies;
use crate::species::{self, Species};
use crate::understory::UnderstorySpecies;

/// What a plant is, for a picker and for the sliders it gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sort {
    Tree,
    Shrub,
    Fern,
    Grass,
    Flower,
    /// Small green plants, moss and mushrooms.
    Low,
    /// Leaves and twigs that lie on the ground.
    Litter,
}

macro_rules! plants {
    ($($name:ident $sort:ident $slug:literal $label:literal $words:literal,)*) => {
        /// A plant that grows on land.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum LandPlant { $($name,)* }

        impl LandPlant {
            pub const ALL: [Self; [$($slug),*].len()] = [$(Self::$name),*];

            #[must_use]
            pub const fn sort(self) -> Sort {
                match self { $(Self::$name => Sort::$sort,)* }
            }
            /// The name to save it under. It never changes.
            #[must_use]
            pub const fn slug(self) -> &'static str {
                match self { $(Self::$name => $slug,)* }
            }
            #[must_use]
            pub const fn label(self) -> &'static str {
                match self { $(Self::$name => $label,)* }
            }
            /// More words to find it by.
            #[must_use]
            pub const fn words(self) -> &'static str {
                match self { $(Self::$name => $words,)* }
            }
        }
    };
}

plants! {
    Oak Tree "oak" "Oak" "tree wood forest broadleaf acorn",
    Beech Tree "beech" "Beech" "tree wood forest broadleaf",
    Birch Tree "birch" "Birch" "tree wood forest white bark",
    Maple Tree "maple" "Maple" "tree wood forest red autumn",
    Hornbeam Tree "hornbeam" "Hornbeam" "tree wood hedge carpinus",
    Spruce Tree "spruce" "Spruce" "tree conifer pine christmas needles",
    Pine Tree "pine" "Scots pine" "tree conifer needles",
    Fir Tree "fir" "Silver fir" "tree conifer christmas needles",
    DouglasFir Tree "douglas_fir" "Douglas fir" "tree conifer tall needles",
    Redwood Tree "redwood" "Redwood" "tree conifer giant sequoia",
    Mangrove Tree "mangrove" "Red mangrove" "tree swamp coast roots tropical",
    Bamboo Tree "bamboo" "Moso bamboo" "tree cane grass asia",
    StonePine Tree "stone_pine" "Stone pine" "tree conifer umbrella parasol italy mediterranean coast needles",
    Cypress Tree "cypress" "Italian cypress" "tree conifer column tuscany mediterranean",
    Olive Tree "olive" "Olive" "tree orchard grove mediterranean silver",
    CoconutPalm Tree "coconut_palm" "Coconut palm" "tree palm beach tropical island frond",
    Hazel Shrub "hazel" "Hazel" "bush shrub hedge nut",
    Bougainvillea Shrub "bougainvillea" "Bougainvillea" "bush shrub flower pink magenta mediterranean garden wall",
    Hibiscus Shrub "hibiscus" "Hibiscus" "bush shrub flower red tropical garden",
    Mastic Shrub "mastic" "Mastic" "bush shrub evergreen mediterranean coast maquis",
    Banana Shrub "banana" "Banana plant" "tropical large leaf garden jungle",
    WoodFern Fern "wood_fern" "Wood fern" "fern frond forest green",
    SwordFern Fern "sword_fern" "Sword fern" "fern frond forest green",
    LadyFern Fern "lady_fern" "Lady fern" "fern frond lacy green",
    HartsTongue Fern "harts_tongue" "Hart's-tongue fern" "fern strap shiny green",
    Maidenhair Fern "maidenhair" "Maidenhair fern" "fern fan black stems green",
    ResurrectionFern Fern "resurrection_fern" "Resurrection fern" "fern small bark rock curls dry",
    RedFescue Grass "red_fescue" "Red fescue" "grass lawn meadow fine",
    HairGrass Grass "hair_grass" "Tufted hair grass" "grass tuft tussock meadow",
    Beachgrass Grass "beachgrass" "Beachgrass" "grass dune sand coast marram",
    Bluegrass Grass "bluegrass" "Kentucky bluegrass" "grass lawn short green",
    BlueGrama Grass "blue_grama" "Blue grama" "grass prairie dry eyebrow",
    WoodSorrel Low "wood_sorrel" "Wood sorrel" "clover shamrock forest floor",
    Ribwort Low "ribwort" "Ribwort plantain" "weed meadow rosette",
    Moss Low "moss" "Moss cushion" "moss carpet forest green soft",
    Mushrooms Low "mushrooms" "Mushrooms" "mushroom toadstool fungus orange",
    DogRose Flower "dog_rose" "Dog rose" "flower rose pink wild",
    ApothecaryRose Flower "apothecary_rose" "Apothecary rose" "flower rose red garden",
    WildGeranium Flower "wild_geranium" "Wild geranium" "flower cranesbill purple",
    MothOrchid Flower "moth_orchid" "Moth orchid" "flower orchid white tropical",
    NakedLady Flower "naked_lady" "Naked lady" "flower lily pink amaryllis",
    SpiderLily Flower "spider_lily" "Red spider lily" "flower lily red lycoris",
    OxeyeDaisy Flower "oxeye_daisy" "Oxeye daisy" "flower daisy white meadow",
    SeaThrift Flower "sea_thrift" "Sea thrift" "flower pink coast cliff",
    Bluebell Flower "bluebell" "Bluebell" "flower blue forest spring",
    BeardedIris Flower "bearded_iris" "Bearded iris" "flower iris purple garden",
    CornPoppy Flower "corn_poppy" "Corn poppy" "flower poppy red field",
    Daffodil Flower "daffodil" "Daffodil" "flower yellow spring narcissus",
    LadysSlipper Flower "ladys_slipper" "Yellow lady's slipper" "flower orchid yellow",
    Sunflower Flower "sunflower" "Sunflower" "flower yellow tall field",
    WaterLily Flower "water_lily" "Water lily" "flower pond lake pad floating white",
    BeechLitter Litter "beech_litter" "Fallen beech leaves" "leaf litter autumn forest floor",
    OakLitter Litter "oak_litter" "Fallen oak leaves" "leaf litter autumn forest floor",
    Twigs Litter "twigs" "Twigs" "sticks branches forest floor",
}

/// Hornbeam as the other trees are written down; it is grown by [`crate::hornbeam`].
const HORNBEAM: Species = Species {
    name: "hornbeam",
    height: (10.4, 10.4),
    crown_base: 0.32,
    crown_radius: 0.38,
    leaf: species::LeafShape::Birch,
    leaf_len: 0.085,
    leaf_aspect: 0.47,
    bark: [0.21, 0.20, 0.18],
    leaf_autumn: [0.50, 0.33, 0.05],
    ..species::BEECH
};

impl LandPlant {
    #[must_use]
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.slug() == slug)
    }

    /// The growth recipe of a tree or shrub that has one.
    #[must_use]
    pub fn species(self) -> Option<&'static Species> {
        Some(match self {
            Self::Oak => &species::OAK,
            Self::Beech => &species::BEECH,
            Self::Birch => &species::BIRCH,
            Self::Maple => &species::MAPLE,
            Self::Hornbeam => &HORNBEAM,
            Self::Spruce => &species::SPRUCE,
            Self::Pine => &species::PINE,
            Self::Fir => &species::FIR,
            Self::DouglasFir => &species::DOUGLAS,
            Self::Redwood => &species::REDWOOD,
            Self::StonePine => &species::STONE_PINE,
            Self::Cypress => &species::CYPRESS,
            Self::Olive => &species::OLIVE,
            Self::Hazel => &species::HAZEL,
            Self::Bougainvillea => &species::BOUGAINVILLEA,
            Self::Hibiscus => &species::HIBISCUS,
            Self::Mastic => &species::MASTIC,
            _ => return None,
        })
    }

    pub(super) const fn grass(self) -> Option<GrassSpecies> {
        Some(match self {
            Self::RedFescue => GrassSpecies::RedFescue,
            Self::HairGrass => GrassSpecies::TuftedHairGrass,
            Self::Beachgrass => GrassSpecies::AmericanBeachgrass,
            Self::Bluegrass => GrassSpecies::KentuckyBluegrass,
            _ => return None,
        })
    }

    pub(super) const fn understory(self) -> Option<UnderstorySpecies> {
        Some(match self {
            Self::SwordFern => UnderstorySpecies::SwordFern,
            Self::LadyFern => UnderstorySpecies::LadyFern,
            Self::HartsTongue => UnderstorySpecies::HartsTongue,
            Self::Maidenhair => UnderstorySpecies::Maidenhair,
            Self::WoodSorrel => UnderstorySpecies::WoodSorrel,
            Self::Ribwort => UnderstorySpecies::RibwortPlantain,
            _ => return None,
        })
    }

    pub(super) const fn flower(self) -> Option<FlowerSpecies> {
        Some(match self {
            Self::DogRose => FlowerSpecies::DogRose,
            Self::ApothecaryRose => FlowerSpecies::ApothecaryRose,
            Self::WildGeranium => FlowerSpecies::WildGeranium,
            Self::MothOrchid => FlowerSpecies::MothOrchid,
            Self::NakedLady => FlowerSpecies::NakedLady,
            Self::SpiderLily => FlowerSpecies::RedSpiderLily,
            Self::OxeyeDaisy => FlowerSpecies::OxeyeDaisy,
            Self::SeaThrift => FlowerSpecies::SeaThrift,
            Self::Bluebell => FlowerSpecies::EnglishBluebell,
            Self::BeardedIris => FlowerSpecies::BeardedIris,
            Self::CornPoppy => FlowerSpecies::CornPoppy,
            Self::Daffodil => FlowerSpecies::Daffodil,
            Self::LadysSlipper => FlowerSpecies::YellowLadysSlipper,
            Self::Sunflower => FlowerSpecies::CommonSunflower,
            Self::WaterLily => FlowerSpecies::FragrantWaterLily,
            _ => return None,
        })
    }

    /// Whether it has leaves to change. Naked ladies and spider lilies flower without any.
    #[must_use]
    pub const fn leafy(self) -> bool {
        !matches!(
            self,
            Self::Mushrooms | Self::Twigs | Self::NakedLady | Self::SpiderLily
        )
    }

    /// Its leaves turn and fall.
    #[must_use]
    pub fn sheds(self) -> bool {
        self.species().is_some_and(|s| !s.evergreen)
    }
}

/// Where a plant usually grows: what a tool that places plants starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Habit {
    /// Metres from one to the next where they stand close.
    pub spacing_m: f32,
    /// Smallest and largest, times the size it is grown at.
    pub size: [f32; 2],
    /// Steepest ground in degrees.
    pub steepest_deg: f32,
    /// 0 stands square to the ground, 1 straight up.
    pub upright: f32,
    /// 0 is evenly spread, 1 grows in tight groups.
    pub clump: f32,
    /// Water over its foot, in metres, from and to.
    pub water_m: [f32; 2],
    /// Radius of the ground that it takes for itself.
    pub foot_m: f32,
}

/// Where a plant usually grows.
#[must_use]
pub const fn habit(plant: LandPlant) -> Habit {
    use LandPlant as P;
    let dry = [f32::NEG_INFINITY, 0.0];
    // spacing, foot, steepest, clump
    let (spacing_m, foot_m, steepest_deg, clump) = match plant {
        P::Oak => (9.0, 0.9, 35.0, 0.2),
        P::Beech => (7.5, 0.8, 38.0, 0.2),
        P::Birch => (4.5, 0.4, 40.0, 0.4),
        P::Maple => (7.0, 0.7, 35.0, 0.2),
        P::Hornbeam => (5.0, 0.5, 38.0, 0.2),
        P::Spruce => (5.0, 0.6, 45.0, 0.3),
        P::Pine => (5.5, 0.6, 45.0, 0.3),
        P::Fir => (5.0, 0.6, 45.0, 0.3),
        P::DouglasFir => (7.0, 1.0, 45.0, 0.25),
        P::Redwood => (9.0, 2.0, 40.0, 0.35),
        P::Mangrove => (3.6, 0.9, 20.0, 0.3),
        P::Bamboo => (2.4, 0.8, 35.0, 0.4),
        P::StonePine => (8.0, 0.7, 40.0, 0.25),
        P::Cypress => (3.0, 0.5, 40.0, 0.3),
        P::Olive => (6.0, 0.6, 35.0, 0.1),
        P::CoconutPalm => (5.5, 0.45, 30.0, 0.45),
        P::Hazel => (3.5, 0.5, 40.0, 0.4),
        P::Bougainvillea => (2.6, 0.3, 45.0, 0.4),
        P::Hibiscus => (2.0, 0.3, 35.0, 0.3),
        P::Mastic => (2.4, 0.4, 45.0, 0.5),
        P::Banana => (2.2, 0.3, 30.0, 0.6),
        P::WoodFern | P::SwordFern | P::LadyFern => (0.9, 0.15, 55.0, 0.5),
        P::HartsTongue | P::Maidenhair => (0.5, 0.08, 65.0, 0.5),
        P::ResurrectionFern => (0.18, 0.03, 90.0, 0.4),
        P::RedFescue | P::Bluegrass | P::BlueGrama => (0.14, 0.02, 50.0, 0.1),
        P::HairGrass => (0.35, 0.05, 45.0, 0.3),
        P::Beachgrass => (0.4, 0.05, 45.0, 0.35),
        P::WoodSorrel => (0.12, 0.02, 45.0, 0.5),
        P::Ribwort => (0.4, 0.03, 40.0, 0.3),
        P::Moss => (0.11, 0.0, 85.0, 0.4),
        P::Mushrooms => (0.6, 0.03, 45.0, 0.8),
        P::DogRose | P::ApothecaryRose => (0.8, 0.1, 40.0, 0.3),
        P::Sunflower => (0.6, 0.06, 25.0, 0.0),
        P::WaterLily => (0.7, 0.05, 30.0, 0.5),
        P::BeardedIris | P::MothOrchid | P::LadysSlipper => (0.45, 0.04, 35.0, 0.5),
        P::NakedLady | P::SpiderLily | P::Daffodil => (0.35, 0.04, 35.0, 0.5),
        P::WildGeranium | P::OxeyeDaisy | P::CornPoppy => (0.35, 0.03, 40.0, 0.4),
        P::SeaThrift => (0.25, 0.03, 60.0, 0.4),
        P::Bluebell => (0.25, 0.03, 40.0, 0.4),
        P::BeechLitter | P::OakLitter => (0.28, 0.0, 40.0, 0.2),
        P::Twigs => (0.6, 0.0, 40.0, 0.2),
    };
    let (size, upright) = match plant.sort() {
        Sort::Tree => ([0.75, 1.2], 1.0),
        Sort::Shrub => ([0.7, 1.2], 0.9),
        Sort::Fern => ([0.65, 1.2], 0.5),
        Sort::Grass => ([0.7, 1.25], 0.8),
        Sort::Flower => ([0.8, 1.15], 0.9),
        Sort::Low => ([0.7, 1.3], 0.2),
        Sort::Litter => ([0.8, 1.2], 0.0),
    };
    Habit {
        spacing_m,
        size,
        steepest_deg,
        upright,
        clump,
        water_m: match plant {
            P::Mangrove => [-0.3, 1.2],
            P::WaterLily => [0.15, 1.5],
            _ => dry,
        },
        foot_m,
    }
}
