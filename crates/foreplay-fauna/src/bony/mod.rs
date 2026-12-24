//! Bony fishes. One way to build them all: a [`Plan`] holds what was measured
//! on photographs of a kind (outline, jaws, gill cover, fins, scales, eye) and
//! a rule for its colours; everything else grows from it. The skin of the
//! picture, the bones and organs under it and the body in a game come from the
//! same plan.
//!
//! One unit is the length from the snout to the root of the tail; `x` runs
//! back from the snout, `y` up and `z` to its left.

mod body;
mod hide;
pub mod parrotfish;
pub mod trout;
pub mod tuna;

pub use body::{Finlet, Near};
pub use hide::{Coat, Hide, Spot, Texel, flecks, soft_noise};

use crate::garibaldi::Line;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3};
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
    /// How much light its skin lets through.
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

/// What lies under the skin and differs between kinds.
#[derive(Clone, Copy, Debug)]
pub struct Inside {
    /// Bones of the spine that carry ribs, and those behind.
    pub trunk: u32,
    pub tail: u32,
    /// Height of the spine.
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
    pub finlets: Option<Finlets>,
    pub paint: fn(&Spot) -> Coat,
    pub inside: Inside,
    pub stroke: Stroke,
}

/// All of them.
pub static ALL: &[&Plan] = &[&trout::RAINBOW, &parrotfish::BLUEBARRED, &tuna::YELLOWFIN];

/// The kind of this name.
#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}
