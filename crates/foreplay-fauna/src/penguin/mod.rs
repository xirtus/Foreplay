//! Penguins: birds of the sea that fly under water and walk upright. Each is a
//! [`Kind`](crate::seabird::Kind) with a [`Flipper`](crate::seabird::Flipper)
//! in place of the wing, so that beak, eyes, feet and coat grow as those of
//! the other birds of the sea do. One body stands, waddles, slides and swims:
//! only its bones turn.

mod african;
mod emperor;
mod king;
mod life;

pub use african::AFRICAN;
pub use emperor::EMPEROR;
pub use king::KING;
pub use life::{Doing, Penguin, Wish};

use crate::coat::smooth;
use crate::seabird::{Line, Shut, Spot};
use crate::webfoot::Toe;
use crate::wing::{Arm, Manner, level};
use bevy_math::Vec3;

/// Three toes in a thick web; the hind one is a stub.
static TOES: &[Toe] = &[
    Toe {
        turn: -0.36,
        long: 0.80,
        fat: 0.92,
        bones: &[0.55, 0.45],
        web: 0.86,
    },
    Toe {
        turn: -0.02,
        long: 1.0,
        fat: 1.0,
        bones: &[0.42, 0.33, 0.25],
        web: 0.80,
    },
    Toe {
        turn: 0.32,
        long: 0.92,
        fat: 0.95,
        bones: &[0.34, 0.25, 0.21, 0.20],
        web: 0.84,
    },
];

/// What a bird with wings has there; of a penguin only its size counts.
const fn shut(long: f32) -> Shut {
    Shut {
        bend: 0.0,
        long,
        top: &[[0.0, 1.0], [1.0, 1.0]],
        low: &[[0.0, 1.0], [1.0, 1.0]],
        hand: 0.0,
        arm: 0.0,
        lance: 0.0,
        small: 1.0,
    }
}

const fn arm(tips: f32) -> Arm {
    Arm {
        shoulder: Vec3::ZERO,
        front: &[[0.0, 0.0], [1.0, 0.0]],
        thick: &[[0.0, 1.0], [1.0, 1.0]],
        chord: 1.0,
        elbow: 0.3,
        wrist: 0.6,
        tips,
        size: 1.0,
    }
}

/// It never flies in the air: how its flippers row is in [`Penguin`].
const MANNER: Manner = Manner {
    speed: 2.5,
    way: &foreplay_motion::animal::air::CORMORANT,
    span: 0.8,
    tip: [0.0, 0.0],
    busy: false,
    waves: 0.0,
    bow: 0.0,
    gaze: 0.9,
};

/// How far round past that edge a feather is; no two end in one line.
fn at_edge(line: Line, s: Spot) -> f32 {
    s.r - level(line, s.q) + 0.045 * (s.own - 0.5)
}

/// A dark feather whose tip is pale, `more` so, as frost lies on the back.
fn fringe(dark: Vec3, more: f32, s: Spot) -> Vec3 {
    let tip = smooth(0.70, 0.93, s.u + 0.10 * (s.own - 0.5)) * smooth(1.0, 0.5, s.v.abs());
    let pale = (dark * 1.6 + Vec3::new(0.86, 0.94, 1.05) * more) * (0.5 + 0.9 * s.own);
    (dark * (0.72 + 0.4 * s.u)).lerp(pale, 0.8 * tip)
}
