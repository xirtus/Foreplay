//! Spiders. A [`Plan`] holds what was measured of a kind: the shell that
//! carries eight legs, eight eyes, a pair of palps and a pair of jaws with
//! fangs, and the soft hind body with its spinnerets. Over all of it grow
//! hairs, every one a strand of its own.
//!
//! In millimetres. The shell looks along `z`, with `y` up and `x` to its left.

pub mod grow;
pub mod kinds;
pub mod stand;

pub use grow::{Bit, Strand};
pub use stand::Hold;

use crate::decapod::{Link, Look};
use bevy_math::Vec3;
use foreplay_eyes::AnimalEye;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The shell of the fore body, and the hump that carries the eyes of some.
    Shell,
    Hump,
    /// The stalk between fore and hind body.
    Waist,
    Belly,
    Spinner,
    Jaw,
    Fang,
    /// Feelers beside the mouth: thigh, knee, shin, foot, after a hip.
    Palp,
    /// Hip, thigh, knee, shin, instep and foot.
    Leg,
    Claw,
}

/// A place on a spider.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub part: Part,
    /// Which leg, from the front.
    pub nth: usize,
    /// Which stretch of the limb.
    pub seg: usize,
    /// 1 on its left, -1 on its right, 0 in the middle.
    pub side: f32,
    /// In the frame of its bone.
    pub p: Vec3,
    /// Round it: 0 above, half below. Along it.
    pub u: f32,
    pub t: f32,
}

/// How hairs of one sort grow at a place.
#[derive(Clone, Copy, Debug)]
pub struct Fur {
    /// So many on a square millimetre.
    pub many: f32,
    pub long: f32,
    /// Half as thick at the root.
    pub wide: f32,
    /// 0 lies flat along the limb towards its end, 1 stands up; less than 0
    /// lies the other way.
    pub rise: f32,
    pub colour: Vec3,
}

pub const BALD: Fur = Fur {
    many: 0.0,
    long: 0.0,
    wide: 0.0,
    rise: 0.0,
    colour: Vec3::ZERO,
};

/// A leg: where its hip leaves the body on the left, hip to foot, and where
/// it treads, to the side and ahead.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    pub root: [f32; 3],
    pub links: [Link; 6],
    pub foot: [f32; 2],
}

/// One of a pair of eyes: a place near it on the left, where it looks, and
/// how large it is.
#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub at: [f32; 3],
    pub gaze: [f32; 3],
    pub size: f32,
    pub who: AnimalEye,
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub name: &'static str,
    /// Along the shell from behind: where, half its width, its height above
    /// and below its middle, and how high that is. Then how boxy it is: 1 is
    /// an oval, less a box.
    pub shell: &'static [[f32; 5]],
    pub square: f32,
    /// A hump for the eyes: its middle and its half sizes.
    pub hump: Option<[[f32; 3]; 2]>,
    /// The same for the hind body from its front, seen from the end of the
    /// waist, and where that is on the shell. How far it tilts up.
    pub belly: &'static [[f32; 5]],
    pub waist: [f32; 3],
    pub tilt: f32,
    pub eyes: [Eye; 4],
    /// A jaw on the left: its root, which way it points, its size, and the
    /// length of its fang.
    pub jaw: ([f32; 3], [f32; 3], Link, f32),
    /// A palp: its root, its stretches, and which way it holds them.
    pub palp: ([f32; 3], [Link; 5]),
    pub legs: [Leg; 4],
    /// Spinnerets on the left: where on the hind body, which way, how long
    /// and half how wide.
    pub spinners: &'static [([f32; 3], [f32; 3], [f32; 2])],
    /// How high the middle of its shell is when it stands.
    pub high: f32,
    /// How much its legs fold at the knee against the foot joints.
    pub bends: [f32; 4],
    pub paint: fn(&Spot) -> Look,
    /// Sorts of hairs, and the rule for each.
    pub coats: usize,
    pub fur: fn(&Spot, usize) -> Fur,
}

pub static ALL: &[&Plan] = &[
    &kinds::TARANTULA,
    &kinds::JUMPER,
    &kinds::ORB_WEAVER,
    &kinds::WIDOW,
];

#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}

/// Bones: shell, hind body, two jaws, two fangs, then four to each palp and
/// six to each leg, left ones first.
pub const BELLY: usize = 1;
pub const JAW: usize = 2;
pub const FANG: usize = 4;
pub const PALP: usize = 6;
pub const LEG: usize = 14;
pub const BONES: usize = 62;

/// The first bone of leg `k` from the front, on its left (0) or right (1).
#[must_use]
pub const fn leg(k: usize, side: usize) -> usize {
    LEG + 6 * (k + 4 * side)
}
