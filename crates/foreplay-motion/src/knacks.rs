// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Ready [`Knack`]s: what common things know about being used. A new one is a
//! function like these; the numbers are sizes of the thing.
//!
//! A thing's own middle is on the floor under it and people come to its +Z
//! side, so a user who stands at `+Z` faces `-Z`.

use crate::duo::Place;
use crate::using::{Beat, Cue, Face, Hand, Item, Knack, Weight};
use bevy_math::Vec3;
use std::f32::consts::PI;

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// A drinking fountain whose spout is `spout` metres up (0.97 is usual, 0.75
/// one for children). The bowl's front edge is 0.24 m from the user's ankles;
/// water rises 0.10 m.
#[must_use]
pub fn drinking_fountain(spout: f32) -> Knack {
    let water = v(0.0, spout + 0.095, 0.36);
    // The button is on the front edge to the right, the other hand rests on
    // the rim.
    let button = Hand::On {
        at: v(-0.13, spout - 0.075, 0.235),
        faces: v(0.15, -0.6, 1.0),
        fingers: v(0.45, 1.0, 0.65),
    };
    let rim = Hand::On {
        at: v(0.19, spout - 0.015, 0.33),
        faces: v(0.0, -1.0, 0.0),
        fingers: v(-0.30, 0.0, 1.0),
    };
    let look = Face::At(water);
    let gulp = |go, stay| Beat {
        cue: Cue::Swallow,
        go,
        stay,
        face: Face::Lips(water),
        hands: [rim, button],
        ..Beat::default()
    };
    Knack {
        id: "drinking fountain".into(),
        spots: vec![Place {
            at: v(0.0, 0.0, 0.42),
            yaw: PI,
        }],
        enter: Vec3::ZERO,
        items: vec![],
        beats: vec![
            Beat {
                cue: Cue::Press,
                go: 0.8,
                stay: 0.35,
                face: look,
                bend: v(0.12, 0.0, 0.0),
                hands: [Hand::Easy, button],
                ..Beat::default()
            },
            gulp(1.4, 2.6),
            // A breath in between, still bowed.
            Beat {
                cue: Cue::Press,
                go: 0.55,
                stay: 0.7,
                face: look,
                bend: v(0.48, 0.0, 0.0),
                hands: [rim, button],
                ..Beat::default()
            },
        ],
        again: Some([1, 2]),
        solid: vec![
            [v(-0.21, spout - 0.17, 0.24), v(0.21, spout - 0.02, 0.62)],
            [v(-0.14, 0.0, 0.44), v(0.14, spout - 0.17, 0.62)],
        ],
    }
}

/// `seats` stools 0.70 m apart at a bar `top` metres high (1.07 is usual), a
/// glass in front of each.
#[must_use]
pub fn bar(top: f32, seats: usize) -> Knack {
    let seat = Weight::Seat(v(0.0, top - 0.32, -0.07));
    let ring = top - 0.32 - 0.44;
    let feet = [Some(v(0.10, ring, 0.14)), Some(v(-0.09, ring, 0.14))];
    let stands = v(-0.17, top, 0.47);
    let on_bar = |x: f32| Hand::On {
        // In line with its own shoulder, the forearm along the wood.
        at: v(x, top + 0.002, 0.43),
        faces: Vec3::NEG_Y,
        fingers: v(-0.40 * x.signum(), 0.0, 1.0),
    };
    let sit = |b: Beat| Beat {
        weight: seat,
        feet,
        ..b
    };
    let left = on_bar(0.20);
    let sip = |tip: f32, go, stay| {
        sit(Beat {
            cue: Cue::Swallow,
            go,
            stay,
            face: Face::At(v(-0.05, top + 0.42, 2.0)),
            bend: v(-0.02, 0.0, 0.0),
            hands: [left, Hand::Drink { item: 0, tip }],
            ..Beat::default()
        })
    };
    Knack {
        id: "bar".into(),
        spots: (0..seats.max(1))
            .map(|n| Place {
                at: v(
                    (n as f32 - 0.5 * (seats.max(1) - 1) as f32) * 0.70,
                    0.0,
                    0.60,
                ),
                yaw: PI,
            })
            .collect(),
        // Beside the stool: from there one hip goes over the edge.
        enter: v(0.35, 0.0, 0.02),
        items: vec![Item {
            name: "glass".into(),
            rest: Some(stands),
            grip: v(0.0, 0.062, 0.0),
            radius: 0.034,
            pinch: false,
            lips: v(0.0, 0.135, -0.034),
        }],
        beats: vec![
            sit(Beat {
                cue: Cue::None,
                go: 2.4,
                stay: 0.4,
                face: Face::At(v(0.0, top, 0.5)),
                bend: v(0.06, 0.0, 0.0),
                hands: [left, Hand::Easy],
                ..Beat::default()
            }),
            sit(Beat {
                cue: Cue::Ease,
                go: 0.9,
                stay: 3.5,
                face: Face::At(v(0.7, top + 0.45, 1.6)),
                bend: v(0.14, 0.02, 0.10),
                hands: [left, Hand::Take(0)],
                ..Beat::default()
            }),
            sip(0.75, 1.05, 1.5),
            sit(Beat {
                cue: Cue::None,
                go: 1.0,
                stay: 0.5,
                face: Face::At(v(-0.1, top, 0.6)),
                bend: v(0.10, 0.0, 0.0),
                hands: [left, Hand::Take(0)],
                ..Beat::default()
            }),
            sit(Beat {
                cue: Cue::Ease,
                go: 1.1,
                stay: 4.0,
                face: Face::At(v(-0.8, top + 0.45, 1.5)),
                bend: v(0.10, -0.03, -0.14),
                hands: [left, on_bar(-0.19)],
                ..Beat::default()
            }),
        ],
        again: Some([1, 4]),
        solid: vec![
            [v(-0.8, top - 0.05, 0.25), v(0.8, top, 0.85)],
            [v(-0.8, 0.0, 0.50), v(0.8, top - 0.05, 0.80)],
        ],
    }
}

/// A smoke beside a standing ashtray `tray` metres high (0.75 is usual). For
/// adults: who may is for the game to say.
#[must_use]
pub fn smoke_break(tray: f32) -> Knack {
    let far = Face::At(v(0.5, 1.5, 4.0));
    let slouch = Weight::Feet(v(0.03, 0.012, 0.0));
    // Elbow at the side, forearm up, the ember away from the shirt.
    let idle = Hand::Keep {
        item: 0,
        at: v(0.06, -0.26, 0.21),
        faces: v(-1.0, -0.15, -0.35),
        fingers: v(-0.25, 0.75, 0.75),
    };
    let over_tray = Hand::Carry {
        item: 0,
        at: v(-0.33, tray + 0.10, 0.36),
        tip: -0.35,
    };
    let smoke = |b: Beat| Beat {
        weight: slouch,
        ..b
    };
    let puff = Hand::Drink { item: 0, tip: 0.0 };
    Knack {
        id: "smoke break".into(),
        spots: vec![Place {
            at: v(-0.34, 0.0, 0.42),
            yaw: PI,
        }],
        enter: Vec3::ZERO,
        items: vec![
            // Lies along Z, the filter to the smoker.
            Item {
                name: "cigarette".into(),
                rest: None,
                grip: v(0.0, 0.0, -0.024),
                radius: 0.004,
                pinch: true,
                lips: v(0.0, 0.0, -0.040),
            },
            // Its flame goes to the far end of the cigarette.
            Item {
                name: "lighter".into(),
                rest: None,
                grip: v(0.0, 0.035, 0.0),
                radius: 0.013,
                pinch: false,
                lips: v(0.0, 0.085, -0.088),
            },
        ],
        beats: vec![
            smoke(Beat {
                go: 0.9,
                stay: 0.7,
                face: Face::At(v(-0.2, 0.9, 0.5)),
                hands: [Hand::Pocket, Hand::Pocket],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Light,
                go: 1.2,
                stay: 1.2,
                face: Face::At(v(0.0, 1.2, 0.5)),
                bend: v(0.10, 0.0, 0.0),
                hands: [Hand::Drink { item: 1, tip: 0.0 }, puff],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::BreatheOut,
                go: 1.2,
                stay: 1.6,
                face: far,
                hands: [Hand::Pocket, idle],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Ease,
                go: 0.6,
                stay: 3.0,
                face: far,
                bend: v(0.0, 0.03, 0.05),
                hands: [Hand::Easy, idle],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Draw,
                go: 1.15,
                stay: 1.5,
                face: far,
                hands: [Hand::Easy, puff],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::BreatheOut,
                go: 1.1,
                stay: 1.8,
                face: Face::At(v(0.6, 1.9, 3.0)),
                hands: [Hand::Easy, idle],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Tap,
                go: 0.8,
                stay: 0.5,
                face: Face::At(v(-0.33, tray, 0.40)),
                bend: v(0.08, 0.0, -0.06),
                hands: [Hand::Easy, over_tray],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::StubOut,
                go: 0.6,
                stay: 0.8,
                face: Face::At(v(-0.33, tray, 0.40)),
                bend: v(0.16, 0.0, -0.06),
                hands: [
                    Hand::Easy,
                    Hand::Carry {
                        item: 0,
                        at: v(-0.33, tray + 0.055, 0.38),
                        tip: -0.6,
                    },
                ],
                ..Beat::default()
            }),
        ],
        again: Some([3, 6]),
        solid: vec![[v(-0.45, 0.0, 0.32), v(-0.21, tray, 0.56)]],
    }
}
