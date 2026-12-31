// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Ready [`Knack`]s: what common things know about being used. A new one is a
//! function like these; the numbers are sizes of the thing.
//!
//! A thing's own middle is on the floor under it and people come to its +Z
//! side, so a user who stands at `+Z` faces `-Z`.

use crate::duo::Place;
use crate::using::{Beat, Cue, Face, Hand, Item, Knack, UseMood, Weight};
use bevy_math::Vec3;
use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::fmt;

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
        mood: UseMood::Savor,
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
                mood: UseMood::Focus,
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
                mood: UseMood::Relief,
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
        min_age: 0.0,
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
            mood: UseMood::Savor,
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
                mood: UseMood::Relief,
                go: 2.4,
                stay: 0.4,
                face: Face::At(v(0.0, top, 0.5)),
                bend: v(0.06, 0.0, 0.0),
                hands: [left, Hand::Easy],
                ..Beat::default()
            }),
            sit(Beat {
                cue: Cue::Ease,
                mood: UseMood::Relaxed,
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
                mood: UseMood::Pleased,
                go: 1.0,
                stay: 0.5,
                face: Face::At(v(-0.1, top, 0.6)),
                bend: v(0.10, 0.0, 0.0),
                hands: [left, Hand::Take(0)],
                ..Beat::default()
            }),
            sit(Beat {
                cue: Cue::Ease,
                mood: UseMood::Wry,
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
        min_age: 21.0,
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
                mood: UseMood::Focus,
                go: 0.9,
                stay: 0.7,
                face: Face::At(v(-0.2, 0.9, 0.5)),
                hands: [Hand::Pocket, Hand::Pocket],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Light,
                mood: UseMood::Focus,
                go: 1.2,
                stay: 1.2,
                face: Face::At(v(0.0, 1.2, 0.5)),
                bend: v(0.10, 0.0, 0.0),
                hands: [Hand::Drink { item: 1, tip: 0.0 }, puff],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::BreatheOut,
                mood: UseMood::Relief,
                go: 1.2,
                stay: 1.6,
                face: far,
                hands: [Hand::Pocket, idle],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Ease,
                mood: UseMood::Relaxed,
                go: 0.6,
                stay: 3.0,
                face: far,
                bend: v(0.0, 0.03, 0.05),
                hands: [Hand::Easy, idle],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Draw,
                mood: UseMood::Savor,
                go: 1.15,
                stay: 1.5,
                face: far,
                hands: [Hand::Easy, puff],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::BreatheOut,
                mood: UseMood::Relief,
                go: 1.1,
                stay: 1.8,
                face: Face::At(v(0.6, 1.9, 3.0)),
                hands: [Hand::Easy, idle],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::Tap,
                mood: UseMood::Focus,
                go: 0.8,
                stay: 0.5,
                face: Face::At(v(-0.33, tray, 0.40)),
                bend: v(0.08, 0.0, -0.06),
                hands: [Hand::Easy, over_tray],
                ..Beat::default()
            }),
            smoke(Beat {
                cue: Cue::StubOut,
                mood: UseMood::Focus,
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
        min_age: 21.0,
    }
}

/// Chairs at a café table 0.757 m high and 0.80 m wide, a cup in front of each. `chairs` are the
/// places of the chairs round the middle of the table, which may stand 0.6 to 0.8 m from it.
#[must_use]
pub fn cafe_table(chairs: Vec<Place>) -> Knack {
    let top = 0.757;
    let seat = Weight::Seat(v(0.0, 0.462, 0.0));
    let feet = [Some(v(0.12, 0.0, 0.40)), Some(v(-0.11, 0.0, 0.33))];
    let hand = |x: f32| Hand::On {
        at: v(x, top + 0.004, 0.42),
        faces: Vec3::NEG_Y,
        fingers: v(-0.45 * x.signum(), 0.0, 1.0),
    };
    let sit = |b: Beat| Beat {
        weight: seat,
        feet,
        ..b
    };
    let far = |x: f32| Face::At(v(x, 1.25, 2.6));
    Knack {
        id: "cafe table".into(),
        spots: chairs,
        // Beside the chair, clear of the table.
        enter: v(0.46, 0.0, -0.08),
        items: vec![Item {
            name: "cup".into(),
            rest: Some(v(-0.13, top, 0.47)),
            grip: v(0.0, 0.040, 0.0),
            radius: 0.036,
            pinch: false,
            lips: v(0.0, 0.078, -0.038),
        }],
        beats: vec![
            sit(Beat {
                mood: UseMood::Relief,
                go: 2.4,
                stay: 0.6,
                face: Face::At(v(0.0, top, 0.7)),
                ..Beat::default()
            }),
            sit(Beat {
                cue: Cue::Ease,
                mood: UseMood::Relaxed,
                go: 1.2,
                stay: 5.0,
                face: far(1.4),
                bend: v(0.04, 0.02, 0.10),
                hands: [hand(0.19), Hand::Easy],
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Focus,
                go: 1.1,
                stay: 0.4,
                face: Face::At(v(-0.1, top, 0.5)),
                bend: v(0.06, 0.0, 0.0),
                hands: [hand(0.19), Hand::Take(0)],
                ..Beat::default()
            }),
            sit(Beat {
                cue: Cue::Swallow,
                mood: UseMood::Savor,
                go: 1.2,
                stay: 1.6,
                face: far(-0.1),
                hands: [hand(0.19), Hand::Drink { item: 0, tip: 0.65 }],
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Pleased,
                go: 1.1,
                stay: 0.4,
                face: Face::At(v(-0.1, top, 0.5)),
                bend: v(0.06, 0.0, 0.0),
                hands: [hand(0.19), Hand::Take(0)],
                ..Beat::default()
            }),
            sit(Beat {
                cue: Cue::Ease,
                mood: UseMood::Relaxed,
                go: 1.3,
                stay: 6.0,
                face: far(-1.5),
                bend: v(0.0, -0.03, -0.12),
                ..Beat::default()
            }),
        ],
        again: Some([1, 5]),
        solid: vec![[v(-0.30, top - 0.05, 0.34), v(0.30, top - 0.003, 1.0)]],
        min_age: 0.0,
    }
}

/// A bench or a low wall `high` metres up with room for `seats`, 0.75 m apart.
#[must_use]
pub fn bench(high: f32, seats: usize) -> Knack {
    let sit = |b: Beat| Beat {
        weight: Weight::Seat(v(0.0, high, 0.0)),
        feet: [Some(v(0.17, 0.0, 0.42)), Some(v(-0.17, 0.0, 0.37))],
        cue: Cue::Ease,
        ..b
    };
    let look = |x: f32, y: f32| Face::At(v(x, y, 3.0));
    let n = seats.max(1);
    Knack {
        id: "bench".into(),
        spots: (0..n)
            .map(|k| Place {
                at: v((k as f32 - 0.5 * (n - 1) as f32) * 0.75, 0.0, 0.0),
                yaw: 0.0,
            })
            .collect(),
        enter: v(0.0, 0.0, 0.44),
        items: vec![],
        beats: vec![
            sit(Beat {
                mood: UseMood::Relief,
                go: 2.0,
                stay: 2.0,
                face: look(0.0, 1.1),
                bend: v(0.05, 0.0, 0.0),
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Relaxed,
                go: 1.5,
                stay: 6.0,
                face: look(0.9, 1.3),
                bend: v(0.04, 0.0, 0.02),
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Pleased,
                go: 1.8,
                stay: 5.0,
                face: look(0.2, 0.7),
                bend: v(0.16, 0.0, 0.0),
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Relaxed,
                go: 1.6,
                stay: 6.0,
                face: look(-0.9, 1.4),
                bend: v(0.04, 0.0, -0.02),
                ..Beat::default()
            }),
        ],
        again: Some([1, 3]),
        solid: vec![[v(-1.0, 0.0, -0.2), v(1.0, high - 0.02, 0.18)]],
        min_age: 0.0,
    }
}

/// A single chair, stool or seat `high` metres up and `depth` metres front-to-back.
#[must_use]
pub fn chair(high: f32, depth: f32) -> Knack {
    let high = if high.is_finite() {
        high.clamp(0.32, 0.62)
    } else {
        0.46
    };
    let depth = if depth.is_finite() {
        depth.clamp(0.28, 0.68)
    } else {
        0.44
    };
    let half_d = depth * 0.5;
    let feet = [
        Some(v(0.16, 0.0, (half_d + 0.20).max(0.40))),
        Some(v(-0.16, 0.0, (half_d + 0.15).max(0.35))),
    ];
    let sit = |b: Beat| Beat {
        weight: Weight::Seat(v(0.0, high, 0.0)),
        feet,
        hands: [Hand::Easy, Hand::Easy],
        cue: Cue::Ease,
        ..b
    };
    let look = |x: f32, y: f32| Face::At(v(x, y, 3.0));
    Knack {
        id: "chair".into(),
        spots: vec![Place {
            at: Vec3::ZERO,
            yaw: 0.0,
        }],
        enter: v(0.0, 0.0, (half_d + 0.26).max(0.46)),
        items: vec![],
        beats: vec![
            sit(Beat {
                mood: UseMood::Relief,
                go: 2.0,
                stay: 2.0,
                face: look(0.0, 1.15),
                bend: v(0.04, 0.0, 0.0),
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Relaxed,
                go: 1.5,
                stay: 5.5,
                face: look(0.75, 1.25),
                bend: v(0.03, 0.0, 0.02),
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Relaxed,
                go: 1.7,
                stay: 4.5,
                face: look(0.15, 0.85),
                bend: v(0.12, 0.0, 0.0),
                ..Beat::default()
            }),
            sit(Beat {
                mood: UseMood::Relaxed,
                go: 1.6,
                stay: 5.5,
                face: look(-0.75, 1.30),
                bend: v(0.03, 0.0, -0.02),
                ..Beat::default()
            }),
        ],
        again: Some([1, 3]),
        solid: vec![[v(-0.26, 0.0, -half_d), v(0.26, high - 0.02, half_d)]],
        min_age: 0.0,
    }
}

/// A bed whose blanket lies `high` metres up: somebody who is ill or hurt rests on it, looks about
/// and sleeps. The head lies to the back of the spot; its middle is the middle of the bed.
#[must_use]
pub fn bed(high: f32) -> Knack {
    let at = v(0.0, high, -0.02);
    let rests = |rise: f32, face: Face, mood: UseMood, go: f32, stay: f32| Beat {
        weight: Weight::Bed(at, rise),
        cue: Cue::Ease,
        mood,
        go,
        stay,
        face,
        ..Beat::default()
    };
    // One hand on the belly.
    let belly = |b: Beat| Beat {
        hands: [
            Hand::On {
                at: v(0.05, high + 0.235, -0.16),
                faces: v(-0.15, -1.0, 0.0),
                fingers: v(-1.0, -0.1, 0.25),
            },
            Hand::Easy,
        ],
        ..b
    };
    let up = |x: f32| Face::At(v(x, 2.6, 0.1));
    // Who stands or sits beside them.
    let beside = |x: f32| Face::At(v(x, high + 0.65, -0.1));
    let sat = |mood: UseMood, go: f32| rests(1.35, Face::At(v(0.0, 1.0, 2.6)), mood, go, 0.8);
    Knack {
        id: "bed".into(),
        spots: vec![Place {
            at: Vec3::ZERO,
            yaw: 0.0,
        }],
        enter: v(0.80, 0.0, -0.1),
        items: vec![],
        beats: vec![
            sat(UseMood::Relief, 3.6),
            belly(rests(0.0, up(0.0), UseMood::Relaxed, 2.4, 4.0)),
            belly(rests(0.0, beside(1.3), UseMood::Relaxed, 1.8, 3.2)),
            rests(0.0, up(-0.3), UseMood::Relaxed, 1.8, 4.0),
            rests(0.0, beside(-1.3), UseMood::Relaxed, 1.8, 3.2),
            sat(UseMood::Neutral, 2.2),
        ],
        again: Some([1, 4]),
        solid: vec![],
        min_age: 0.0,
    }
}

/// One of two who stand `apart` metres from each other and talk. `first` of them begins; the
/// other listens to that, then they change over. The thing's own middle is between the two.
#[must_use]
pub fn chat(apart: f32, first: bool) -> Knack {
    let eyes = Face::At(v(0.0, 1.58, apart));
    // An open hand before the chest.
    let open = |x: f32, y: f32, z: f32| Hand::On {
        at: v(x, y, z),
        faces: v(-0.35 * x.signum(), 0.80, 0.25),
        fingers: v(-0.20 * x.signum(), 0.10, 1.0),
    };
    let lean = Weight::Feet(v(0.03, 0.012, 0.0));
    let talk = |hands, go, stay| Beat {
        cue: Cue::Talk,
        mood: UseMood::Chat,
        go,
        stay,
        face: eyes,
        hands,
        ..Beat::default()
    };
    let hear = |mood, bend, stay| Beat {
        cue: Cue::Ease,
        mood,
        go: 1.0,
        stay,
        weight: lean,
        face: eyes,
        bend,
        ..Beat::default()
    };
    let says = vec![
        talk([Hand::Easy, open(-0.24, 1.08, 0.30)], 0.9, 1.5),
        talk([open(0.23, 1.05, 0.28), open(-0.25, 1.12, 0.31)], 0.8, 1.3),
        talk([open(0.26, 1.10, 0.27), Hand::Easy], 0.8, 1.2),
    ];
    // As long as what the other says, a nod in the middle of it.
    let hears = vec![
        hear(UseMood::Pleased, Vec3::ZERO, 1.4),
        hear(UseMood::Wry, v(0.06, 0.02, 0.0), 1.1),
        hear(UseMood::Pleased, v(0.0, 0.03, 0.03), 1.0),
    ];
    let (a, b) = if first { (says, hears) } else { (hears, says) };
    Knack {
        id: if first { "chat" } else { "answer" }.into(),
        spots: vec![Place {
            at: v(0.0, 0.0, if first { -0.5 } else { 0.5 } * apart),
            yaw: if first { 0.0 } else { PI },
        }],
        enter: Vec3::ZERO,
        items: vec![],
        beats: [
            vec![Beat {
                mood: UseMood::Pleased,
                go: 0.8,
                stay: 0.6,
                face: eyes,
                ..Beat::default()
            }],
            a,
            b,
        ]
        .concat(),
        again: Some([1, 6]),
        solid: vec![],
        min_age: 0.0,
    }
}

/// Normalizes a placed-object kind label (trimmed, ASCII-lowercased, separators collapsed).
fn normalize_kind(kind: &str) -> String {
    let mut out = String::with_capacity(kind.len());
    let mut last_space = true;
    for ch in kind.trim().chars() {
        let ch = if ch == '_' || ch == '-' || ch.is_whitespace() {
            ' '
        } else if ch == 'é' || ch == 'É' {
            'e'
        } else {
            ch.to_ascii_lowercase()
        };
        if ch == ' ' {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Maps a placed-object kind or alias (case-insensitive, trimmed) to its canonical knack id.
#[must_use]
pub fn canonical_kind(kind: &str) -> Option<&'static str> {
    match normalize_kind(kind).as_str() {
        "bench" | "plaza bench" | "park bench" | "stone bench" => Some("bench"),
        "chair" | "stool" | "seat" => Some("chair"),
        "bar" | "counter" => Some("bar"),
        "fountain" | "drinking fountain" => Some("drinking fountain"),
        "ashtray" | "smoke break" | "ash stand" => Some("smoke break"),
        "cafe table" | "table" => Some("cafe table"),
        "bed" => Some("bed"),
        _ => None,
    }
}

/// Whether a placed-object kind is restricted to adults (`min_age >= 21.0`).
#[must_use]
pub fn adult_only(kind: &str) -> bool {
    matches!(canonical_kind(kind), Some("bar" | "smoke break"))
}

fn positive_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { fallback }
}

fn placed_bench(size: Option<Vec3>) -> Knack {
    let Some(s) = size else {
        return bench(0.48, 2);
    };
    let sy = positive_or(s.y, 0.48);
    let high = if sy > 0.65 {
        (sy * 0.50).clamp(0.40, 0.54)
    } else {
        sy.clamp(0.40, 0.54)
    };
    let seats = if s.x.is_finite() && s.x > 0.0 {
        ((s.x / 0.72).floor() as usize).clamp(1, 6)
    } else {
        2
    };
    bench(high, seats)
}

fn placed_chair(size: Option<Vec3>) -> Knack {
    let Some(s) = size else {
        return chair(0.46, 0.44);
    };
    let sy = positive_or(s.y, 0.46);
    let high = if sy > 0.65 {
        (sy * 0.50).clamp(0.40, 0.54)
    } else {
        sy.clamp(0.40, 0.54)
    };
    let depth = positive_or(s.z, 0.44).clamp(0.32, 0.58);
    chair(high, depth)
}

fn placed_bar(size: Option<Vec3>) -> Knack {
    let Some(s) = size else {
        return bar(1.07, 3);
    };
    let top = positive_or(s.y, 1.07).clamp(0.95, 1.15);
    let seats = if s.x.is_finite() && s.x > 0.0 {
        ((s.x / 0.70).floor() as usize).clamp(1, 8)
    } else {
        3
    };
    bar(top, seats)
}

fn placed_fountain(size: Option<Vec3>) -> Knack {
    let spout = size
        .map(|s| positive_or(s.y, 0.97).clamp(0.75, 1.05))
        .unwrap_or(0.97);
    drinking_fountain(spout)
}

fn placed_smoke_break(size: Option<Vec3>) -> Knack {
    let tray = size
        .map(|s| positive_or(s.y, 0.75).clamp(0.60, 0.95))
        .unwrap_or(0.75);
    smoke_break(tray)
}

fn placed_cafe_table(size: Option<Vec3>) -> Knack {
    let depth = size.map(|s| positive_or(s.z, 0.80)).unwrap_or(0.80);
    let dist = (depth * 0.5 + 0.32).clamp(0.60, 0.80);
    cafe_table(vec![
        Place {
            at: v(0.0, 0.0, dist),
            yaw: PI,
        },
        Place {
            at: v(0.0, 0.0, -dist),
            yaw: 0.0,
        },
    ])
}

fn placed_bed(size: Option<Vec3>) -> Knack {
    let Some(s) = size else {
        return bed(0.64);
    };
    let sy = positive_or(s.y, 0.64);
    let high = if sy > 0.85 {
        (sy * 0.55).clamp(0.45, 0.72)
    } else {
        sy.clamp(0.45, 0.72)
    };
    bed(high)
}

/// Builds a parametric [`Knack`] for a placed object from its kind name (or alias) and optional
/// bounding box `size` `(width_x, height_y, depth_z)` in metres.
#[must_use]
pub fn placed(kind: &str, size: Option<Vec3>) -> Option<Knack> {
    match canonical_kind(kind)? {
        "bench" => Some(placed_bench(size)),
        "chair" => Some(placed_chair(size)),
        "bar" => Some(placed_bar(size)),
        "drinking fountain" => Some(placed_fountain(size)),
        "smoke break" => Some(placed_smoke_break(size)),
        "cafe table" => Some(placed_cafe_table(size)),
        "bed" => Some(placed_bed(size)),
        _ => None,
    }
}

type KnackBuilder = Box<dyn Fn(Option<Vec3>) -> Knack + Send + Sync>;

/// Extensible registry mapping placed-object kind names and aliases to parametric [`Knack`]
/// builders.
pub struct KnackRegistry {
    builders: BTreeMap<String, KnackBuilder>,
    aliases: BTreeMap<String, String>,
}

impl fmt::Debug for KnackRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KnackRegistry")
            .field("kinds", &self.builders.keys().collect::<Vec<_>>())
            .field("aliases", &self.aliases)
            .finish()
    }
}

impl Default for KnackRegistry {
    fn default() -> Self {
        Self::builtin()
    }
}

impl KnackRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            builders: BTreeMap::new(),
            aliases: BTreeMap::new(),
        }
    }

    /// Creates a registry pre-populated with all built-in placed-object kinds and aliases.
    #[must_use]
    pub fn builtin() -> Self {
        let mut reg = Self::new();
        reg.register("bench", placed_bench);
        reg.alias("plaza bench", "bench");
        reg.alias("park bench", "bench");
        reg.alias("stone bench", "bench");

        reg.register("chair", placed_chair);
        reg.alias("stool", "chair");
        reg.alias("seat", "chair");

        reg.register("bar", placed_bar);
        reg.alias("counter", "bar");

        reg.register("drinking fountain", placed_fountain);
        reg.alias("fountain", "drinking fountain");

        reg.register("smoke break", placed_smoke_break);
        reg.alias("ashtray", "smoke break");
        reg.alias("ash stand", "smoke break");

        reg.register("cafe table", placed_cafe_table);
        reg.alias("table", "cafe table");

        reg.register("bed", placed_bed);
        reg
    }

    /// Registers or replaces a canonical kind and its parametric builder.
    pub fn register<F>(&mut self, canonical: impl AsRef<str>, builder: F)
    where
        F: Fn(Option<Vec3>) -> Knack + Send + Sync + 'static,
    {
        let key = normalize_kind(canonical.as_ref());
        self.builders.insert(key, Box::new(builder));
    }

    /// Maps an alias name to a canonical kind name (both normalized case-insensitively).
    pub fn alias(&mut self, alias: impl AsRef<str>, canonical: impl AsRef<str>) {
        let from = normalize_kind(alias.as_ref());
        let to = normalize_kind(canonical.as_ref());
        self.aliases.insert(from, to);
    }

    /// Resolves `kind` (or alias) to its registered canonical name.
    #[must_use]
    pub fn canonical(&self, kind: &str) -> Option<&str> {
        let norm = normalize_kind(kind);
        if let Some((key, _)) = self.builders.get_key_value(&norm) {
            return Some(key.as_str());
        }
        let target = self.aliases.get(&norm)?;
        self.builders.get_key_value(target).map(|(k, _)| k.as_str())
    }

    /// Builds a [`Knack`] for `kind` with optional bounding box `size`.
    #[must_use]
    pub fn build(&self, kind: &str, size: Option<Vec3>) -> Option<Knack> {
        let canonical = self.canonical(kind)?;
        self.builders.get(canonical).map(|f| f(size))
    }

    /// Whether `kind` resolves to an adult-only knack (`min_age >= 21.0`).
    #[must_use]
    pub fn adult_only(&self, kind: &str) -> bool {
        self.build(kind, None).is_some_and(|k| k.min_age >= 21.0)
    }

    /// Number of registered canonical kinds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.builders.len()
    }

    /// Whether the registry has no registered kinds.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.builders.is_empty()
    }

    /// Iterates over registered canonical kind names.
    pub fn kinds(&self) -> impl Iterator<Item = &str> {
        self.builders.keys().map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chair_structure_and_moods() {
        let c = chair(0.46, 0.44);
        assert_eq!(c.id, "chair");
        assert_eq!(c.min_age, 0.0);
        assert_eq!(c.spots, vec![Place { at: Vec3::ZERO, yaw: 0.0 }]);
        assert_eq!(c.solid, vec![[v(-0.26, 0.0, -0.22), v(0.26, 0.44, 0.22)]]);
        assert_eq!(c.beats[0].mood, UseMood::Relief);
        for beat in &c.beats[1..] {
            assert_eq!(beat.mood, UseMood::Relaxed);
            assert_eq!(beat.hands, [Hand::Easy, Hand::Easy]);
            assert_eq!(beat.weight, Weight::Seat(v(0.0, 0.46, 0.0)));
        }
    }

    #[test]
    fn canonical_aliases_and_adult_guard() {
        let cases = [
            ("  Plaza Bench ", "bench", false),
            ("PARK_BENCH", "bench", false),
            ("stone-bench", "bench", false),
            ("Chair", "chair", false),
            ("stool", "chair", false),
            ("SEAT", "chair", false),
            ("Bar", "bar", true),
            ("counter", "bar", true),
            ("Fountain", "drinking fountain", false),
            ("drinking fountain", "drinking fountain", false),
            ("ashtray", "smoke break", true),
            ("Ash Stand", "smoke break", true),
            ("smoke break", "smoke break", true),
            ("Café Table", "cafe table", false),
            ("table", "cafe table", false),
            ("BED", "bed", false),
        ];
        for (input, want, adult) in cases {
            assert_eq!(canonical_kind(input), Some(want), "input={input}");
            assert_eq!(adult_only(input), adult, "adult_only({input})");
            let k = placed(input, None).expect("built-in placed knack");
            assert_eq!(k.id, want);
            assert_eq!(k.min_age >= 21.0, adult, "min_age for {input}");
        }
        assert_eq!(canonical_kind("lamp post"), None);
        assert!(!adult_only("lamp post"));
        assert!(placed("lamp post", None).is_none());
    }

    #[test]
    fn parametric_bench_and_table_sizing() {
        // Backed bench (s.y > 0.65) derives ~50% seat height.
        let backed = placed("plaza bench", Some(v(2.2, 0.92, 0.65))).unwrap();
        assert_eq!(backed.spots.len(), 3);
        assert_eq!(backed.beats[0].weight, Weight::Seat(v(0.0, 0.46, 0.0)));

        // Backless stone bench (s.y <= 0.65) uses s.y directly (clamped).
        let stone = placed("stone bench", Some(v(0.6, 0.45, 0.50))).unwrap();
        assert_eq!(stone.spots.len(), 1);
        assert_eq!(stone.beats[0].weight, Weight::Seat(v(0.0, 0.45, 0.0)));

        // Cafe table builds a 2-chair default layout facing the center.
        let table = placed("table", Some(v(0.80, 0.76, 0.80))).unwrap();
        assert_eq!(table.spots.len(), 2);
        assert!((table.spots[0].at.z - 0.72).abs() < 1e-4);
        assert!((table.spots[1].at.z + 0.72).abs() < 1e-4);
    }

    #[test]
    fn registry_builtin_and_custom_extension() {
        let mut reg = KnackRegistry::default();
        assert_eq!(reg.len(), 7);
        assert!(!reg.is_empty());
        assert_eq!(reg.canonical("  Ash_Stand "), Some("smoke break"));
        assert!(reg.adult_only("counter"));
        assert!(!reg.adult_only("stool"));

        reg.register("lounger", |size| {
            let depth = size.map_or(0.55, |s| s.z.clamp(0.40, 0.65));
            let mut k = chair(0.42, depth);
            k.id = "lounger".into();
            k
        });
        reg.alias("deck chair", "lounger");
        assert_eq!(reg.canonical("Deck Chair"), Some("lounger"));
        let built = reg.build("deck chair", Some(v(0.7, 0.8, 0.58))).unwrap();
        assert_eq!(built.id, "lounger");
        assert!(!reg.adult_only("deck chair"));
    }
}
