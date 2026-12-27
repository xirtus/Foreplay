//! Bony fishes. One way to build them all: a [`Plan`] holds what was measured
//! on photographs of a kind (outline, jaws, gill cover, fins, scales, eye) and
//! a rule for its colours; everything else grows from it. The skin of the
//! picture, the bones and organs under it and the body in a game come from the
//! same plan.
//!
//! One unit is the length from the snout to the root of the tail; `x` runs
//! back from the snout, `y` up and `z` to its left.

pub mod anchovy;
mod body;
#[macro_use]
mod photo;
pub mod cortez;
pub mod deep;
pub mod eel;
pub mod flat;
mod hide;
pub mod kelp;
pub mod koi;
pub mod open;
pub mod parrotfish;
pub mod rare;
pub mod reef;
pub mod trout;
pub mod tuna;
mod ways;
pub mod west;

pub use body::{Finlet, Near, Rod};
pub use hide::{Coat, Hide, Spot, Texel, flecks, grains, past, soft_noise};

use crate::coat::smooth;
use crate::garibaldi::{Line, along};
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// The jaws.
#[derive(Clone, Copy, Debug)]
pub struct Mouth {
    /// Where the lips meet, from the tip back to the corner.
    pub cleft: &'static Line,
    /// How far the lower jaw is let down, in radians.
    pub gape: f32,
    /// How thick the lips are.
    pub lip: f32,
    /// How far back of the snout the lower jaw begins; below nought it stands
    /// out before it.
    pub tip: f32,
    /// The bone of the upper jaw where it lies free on the cheek: its middle
    /// line and half its width.
    pub strap: &'static Line,
    pub strap_wide: f32,
    pub teeth: Teeth,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Teeth {
    /// Too small to see.
    None,
    /// A row of cones: how many on each side, and how long.
    Cones(u32, f32),
    /// Three-cornered blades that shut like a trap.
    Blades(u32, f32),
    /// Strong pegs in the front of the jaws, that crush.
    Pegs(u32, f32),
    /// Long thin fangs like glass, no two alike, that lean into the mouth.
    Fangs(u32, f32),
    /// Teeth grown together to a beak, this high.
    Beak(f32),
}

#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub kind: AnimalEye,
    pub at: Vec2,
    /// Radius of what is seen of it.
    pub open: f32,
    /// How far it stands out, as a share of that.
    pub bulge: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Scales {
    /// Height of one where the body is deepest, and how long it shows against
    /// that.
    pub high: f32,
    pub long: f32,
    /// How far they stand up, against their height.
    pub rise: f32,
    /// How much they lean this way and that, which makes silver ones glitter.
    pub jitter: f32,
    /// How much of all that there is on the cheeks.
    pub cheek: f32,
}

/// Where a fin stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Seat {
    /// Along the back or behind the vent, from here to there.
    Back(f32, f32),
    Belly(f32, f32),
    Tail,
    /// The pair under the belly: where it is rooted, and how far apart its
    /// tips stand.
    Pelvic(f32, f32, f32),
    /// The pair of the breast, drawn from its hinge: where that is, its
    /// height, how far it stands off, how far it hangs and how far it is
    /// turned round itself, in radians.
    Breast {
        at: Vec2,
        base: f32,
        off: f32,
        hang: f32,
        twist: f32,
    },
}

/// A fin with rays.
#[derive(Clone, Copy, Debug)]
pub struct Fin {
    pub seat: Seat,
    /// The tips of its rays as they are drawn, from the first to the last.
    pub rim: &'static Line,
    pub rays: f32,
    /// How many of them are spines, the first ones.
    pub spines: f32,
    /// How deep the skin between spines is cut.
    pub cut: f32,
    /// How far its rays bend forward, against their length.
    pub bow: f32,
    /// How it waves: height and turns.
    pub wave: Vec2,

    /// Its dye at `u` along it, `v` out to its rim, where `ray` of it is ray.
    pub dye: fn(f32, f32, f32) -> Film,
}

/// What a fin is like at a place.
#[derive(Clone, Copy, Debug)]
pub struct Film {
    pub colour: Vec3,
    /// How much light its skin lets through; above 1, the rest is the share
    /// of it that is clear as glass.
    pub clear: f32,
}

/// The small fins behind the others of a tuna or a mackerel.
#[derive(Clone, Copy, Debug)]
pub struct Finlets {
    pub above: (u32, f32, f32),
    pub below: (u32, f32, f32),
    pub high: f32,
    pub colour: Vec3,
}

/// What stands out of its skin.
#[derive(Clone, Copy, Debug)]
pub struct Dress {
    /// A sword before the upper jaw: its length and radius.
    pub bill: [f32; 2],
    pub bill_colour: Vec3,
    pub quills: Option<Quills>,
    pub flaps: &'static [Flap],
    /// How its hide hangs in folds, if it is loose: seen from the side, and
    /// from the belly 0 to the back 1, how far it stands out there and how
    /// deep in a crease that is, 0 to 1.
    pub folds: Option<fn(Vec2, f32) -> [f32; 2]>,
    /// For one that lies on its right side.
    pub flat: Option<Flat>,
    /// Whether its flanks are marked unlike each other, as in koi.
    pub unlike: bool,
    /// The free bones of the upper jaw, which swing down as the mouth opens
    /// and close it at the sides: how far back from the tip of the snout to the
    /// corner of the lips they reach on the lower jaw, and their colour.
    pub jaw: Option<(f32, Vec3)>,
    /// How deep the rays of its tail lie buried in skin near the root, 0 to 1.
    pub fleshy: f32,
    /// How far out its breast fins are a plump arm in skin, 0 to 1.
    pub arm: f32,
    /// For a mouth that stands upright and opens like a trap.
    pub trap: Option<Trap>,
    /// The rod with which it fishes.
    pub lure: Option<Lure>,
    /// The bones and lips that show in its face.
    pub skull: Option<&'static Skull>,
}

/// What stands out in the face of a fish whose skin lies tight on the bones.
#[derive(Clone, Copy, Debug)]
pub struct Skull {
    /// How thick the upper and the lower lip are.
    pub lips: [f32; 2],
    /// The blade of the upper jaw that lies over the corner of the mouth: its
    /// middle line, and half its width at each point.
    pub plate: &'static [[f32; 3]],
    /// The clear skin round the eye: how far out it reaches, in radii of the
    /// eye, and its colour.
    pub ring: (f32, Vec3),
    /// Flat spines of the cheek and the gill cover: the tip, which way it
    /// points in radians, how long and how wide it is.
    pub spines: &'static [[f32; 5]],
    /// How much is seen of the edges of gill cover and cheek, 0 to 1.
    pub edges: [f32; 2],
    /// 0: the blade is bare bone with an edge. 1: it is a roll of flesh.
    pub soft: f32,
    /// How much of the folded skin of the gills shows under their cover.
    pub rays: f32,
}

/// A flatfish: one eye has moved over to the other, and the side it lies on is
/// blind and pale.
#[derive(Clone, Copy, Debug)]
pub struct Flat {
    /// Where the eye lies that has moved.
    pub eye: Vec2,
    /// How much deeper it sits than the other, against its opening.
    pub sunk: f32,
    /// The hills of skin that carry both, the one that stayed first: their
    /// middles, their radius and how high they rise.
    pub hills: [Vec2; 2],
    pub wide: f32,
    pub rise: f32,
    /// How thick the blind side is against the other.
    pub under: f32,
    pub paint: fn(&Spot) -> Coat,
}

/// An upright mouth: its lower jaw stands before the upper one when shut, and
/// swings down in one piece.
#[derive(Clone, Copy, Debug)]
pub struct Trap {
    /// The upper edge of the shut lower jaw, from the chin back to the corner.
    pub lower: &'static Line,
    /// Its colour within.
    pub maw: Vec3,
    /// Where the mouth narrows to the throat.
    pub throat: Vec2,
}

/// A rod that stands on the snout, with a light in the bulb at its end.
#[derive(Clone, Copy, Debug)]
pub struct Lure {
    pub way: [[f32; 2]; 5],
    /// Radius of the stalk, and of the bulb.
    pub stalk: f32,
    pub bulb: f32,
}

impl Lure {
    /// Its radius from the root 0 to the tip 1.
    #[must_use]
    pub fn round(&self, t: f32) -> f32 {
        let on = smooth(0.70, 0.90, t);
        let end = (1.0 - ((t - 0.885) / 0.115).max(0.0).powi(2)).max(0.0);
        (self.stalk * (1.25 - 0.45 * t) + (self.bulb - 0.8 * self.stalk) * on) * end.sqrt()
    }

    /// Its colour at a share of its length away from the tip, where its light
    /// shines out.
    #[must_use]
    pub fn colour(far: f32) -> Vec3 {
        vec3(0.30, 0.15, 0.17)
            .lerp(vec3(0.075, 0.050, 0.080), smooth(0.32, 0.20, far))
            .lerp(vec3(0.95, 1.10, 1.25), smooth(0.075, 0.035, far))
    }
}

/// Spines all over the body, laid back while it is at ease.
#[derive(Clone, Copy, Debug)]
pub struct Quills {
    /// On each side.
    pub many: u32,
    pub long: f32,
    pub thick: f32,
    pub colour: Vec3,
}

/// A rag of skin: over the eye, on the nose. One on each side.
#[derive(Clone, Copy, Debug)]
pub struct Flap {
    pub at: [f32; 2],
    /// Back, up and out.
    pub way: [f32; 3],
    pub long: f32,
    pub thick: f32,
    pub colour: Vec3,
}

const BARE: Dress = Dress {
    bill: [0.0; 2],
    bill_colour: Vec3::ZERO,
    quills: None,
    flaps: &[],
    folds: None,
    flat: None,
    unlike: false,
    jaw: None,
    fleshy: 0.0,
    arm: 0.0,
    trap: None,
    lure: None,
    skull: None,
};

/// What lies under the skin and differs between kinds.
#[derive(Clone, Copy, Debug)]
pub struct Inside {
    /// Bones of the spine that carry ribs, and those behind.
    pub trunk: u32,
    pub tail: u32,
    /// Height of the spine; empty for where it lies in most.
    pub spine: &'static Line,
    /// Colour of the great muscle.
    pub flesh: Vec3,
    /// Half the height of the red band, and whether it lies deep at the spine
    /// as in tunas, which are warm.
    pub red: f32,
    pub warm: bool,
    /// How many blind fingers the gut has where the stomach ends.
    pub fingers: u32,
    /// How often the gut turns; 0 for one that runs straight.
    pub loops: u32,
    /// Rays that hold the skin of its throat, on each side.
    pub throat: u32,
    /// Has it a stomach at all.
    pub stomach: bool,
    /// Length of the bladder of gas.
    pub gas: f32,
    /// Where along it that is pinched in two, as in carps; nought for one
    /// that is not.
    pub waist: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub name: &'static str,
    /// From the snout to the root of the tail, in millimetres.
    pub long: f32,
    pub back: &'static Line,
    pub belly: &'static Line,
    /// Half its width.
    pub wide: &'static Line,
    /// Form of its section: 1 is an oval, less is a box, more is a lens.
    pub full: f32,
    pub mouth: Mouth,
    /// Free edge of the gill cover, from above, and the ridge before it.
    pub cover: &'static Line,
    pub ridge: &'static Line,
    /// How sharply both are drawn; they sink into thick scaled skin.
    pub crisp: f32,
    pub eye: Eye,
    /// Nostrils: place and radius.
    pub nostrils: &'static [[f32; 3]],
    /// The line along its side with which it feels the water.
    pub side: &'static Line,
    pub scales: Scales,
    /// A keel at the root of the tail: where, how long, how far out.
    pub keel: [f32; 3],
    pub fins: &'static [Fin],
    pub dress: Dress,
    pub finlets: Option<Finlets>,
    pub paint: fn(&Spot) -> Coat,
    pub inside: Inside,
    pub stroke: Stroke,
}

impl Plan {
    /// The skin of its right flank, if it is unlike the left one.
    #[must_use]
    pub fn right(&'static self) -> Option<Hide> {
        (self.dress.flat.is_some() || self.dress.unlike).then(|| Hide::under(self))
    }

    /// Height of its back at `x`, without fins.
    #[must_use]
    pub fn back_at(&self, x: f32) -> f32 {
        along(self.back, x)
    }

    #[must_use]
    pub fn belly_at(&self, x: f32) -> f32 {
        along(self.belly, x)
    }

    /// Height of the spine at `x`.
    #[must_use]
    pub fn spine(&self, x: f32) -> f32 {
        if !self.inside.spine.is_empty() {
            return along(self.inside.spine, x);
        }
        let (top, low) = (along(self.back, x), along(self.belly, x));
        // High in the trunk over the belly, in the middle of the tail.
        let t = ((x - 0.25) / 0.65).clamp(0.0, 1.0);
        low + (top - low) * (0.665 - 0.165 * t * t * (3.0 - 2.0 * t))
    }

    /// Where the spine begins.
    #[must_use]
    pub fn neck(&self) -> f32 {
        let first = self.inside.spine.first();
        first.map_or(self.cover[0][0] * 0.97, |p| p[0])
    }
}

/// Of the spiny-finned fishes, the most of all.
const PERCH: Inside = Inside {
    trunk: 10,
    tail: 15,
    spine: &[],
    flesh: vec3(0.60, 0.40, 0.34),
    red: 0.020,
    warm: false,
    fingers: 6,
    throat: 6,
    loops: 1,
    stomach: true,
    gas: 0.24,
    waist: 0.0,
};

/// Rows with its breast fins about the reef and sculls with its tail in haste.
const ROWER: Stroke = Stroke {
    fast: 1.4,
    slow: 0.20,
    rate: 3.4,
    sweep: 0.45,
    lag: 0.65,
    row: 1.0,
    turn: 3.0,
    rises: false,
};

/// Never rests.
const RUNNER: Stroke = Stroke {
    fast: 6.0,
    slow: 0.9,
    rate: 5.0,
    sweep: 0.55,
    lag: 0.65,
    row: 0.0,
    turn: 2.4,
    rises: false,
};

/// A fin with soft rays, to begin from.
const SOFT: Fin = Fin {
    seat: Seat::Tail,
    rim: &[],
    rays: 14.0,
    spines: 0.0,
    cut: 0.0,
    bow: 0.06,
    wave: vec2(0.007, 4.0),
    dye: |_, _, _| Film {
        colour: Vec3::splat(0.4),
        clear: 0.4,
    },
};

/// All of them.
pub static ALL: &[&Plan] = &[
    &trout::RAINBOW,
    &koi::KOI,
    &koi::GOLD,
    &koi::CARP,
    &parrotfish::BLUEBARRED,
    &tuna::YELLOWFIN,
    &kelp::GARIBALDI,
    &kelp::VERMILION,
    &west::SHEEPHEAD,
    &west::KELP_BASS,
    &west::LINGCOD,
    &west::KING_SALMON,
    &west::PIRANHA,
    &reef::KING,
    &reef::BARBER,
    &reef::IDOL,
    &reef::SERGEANT,
    &reef::BLUE_TANG,
    &reef::YELLOW_TANG,
    &open::ROOSTER,
    &open::DORADO,
    &open::SARDINE,
    &anchovy::NORTHERN,
    &flat::HALIBUT,
    &deep::HUMPBACK,
    &rare::GREEN_JACK,
    &rare::CABEZON,
    &rare::BALLOONFISH,
    &rare::SUNFISH,
    &rare::MARLIN,
    &eel::GREEN_MORAY,
    &eel::WOLF_EEL,
    &cortez::CORTEZ_ANGEL,
    &cortez::CORTEZ_RAINBOW,
    &cortez::LEOPARD_GROUPER,
    &cortez::BLUE_ROCKFISH,
];

/// The kind of this name.
#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}
