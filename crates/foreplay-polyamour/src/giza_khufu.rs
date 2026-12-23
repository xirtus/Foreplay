// SPDX-License-Identifier: MPL-2.0
//! The Great Pyramid of Khufu with everything that is known to be inside it
//! (`foreplay-polyamour::giza_khufu`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Heights and places are W. M. Flinders Petrie's survey ("The Pyramids and Temples of Gizeh",
//! 1883, chapters 6 and 7), given by him in inches and written here as inches too, so that they can
//! be checked. The courses are his list of 203 with the numbers of cheops-pyramide.ch.
//!
//! **Known:** all rooms and passages with [`Sure::Seen`]. **Scanned:** the corridor behind the
//! chevrons (Procureur and others 2023; a camera saw it that year) and the big void over the Grand
//! Gallery (Morishima and others 2017: 30 m or longer, about as wide as the gallery; whether it is
//! level or slopes is not known, so its shape here is a guess). **Guessed:** the joints inside the
//! mass, how the lining is cut where nobody has seen it, the bends of the well shaft between its
//! measured lengths, the capstone, and the portcullises, which are gone.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::join;
use crate::classical::{ClassicalError, check_size, lid, skin};
use crate::giza_pyramid::{
    Age, Block, Detail, Lane, Masonry, Mass, Room, Space, Sure, kind, raise, rect, storeys, v2,
};
use crate::landmark_set::{Landmark, built};
use bevy_math::{DMat3, DVec2, DVec3};

/// Metres in an inch.
const IN: f64 = 0.0254;
/// The passages lie this far east of the middle: 287 inches.
pub const AXIS: f64 = 287.0 * IN;

/// Thickness of every course that is left, metres.
pub const COURSES: [f64; 203] = [
    1.488, 1.247, 1.224, 1.118, 1.021, 0.965, 0.996, 0.960, 0.925, 0.914, 0.856, 0.754, 0.757,
    0.747, 0.744, 0.734, 0.711, 0.790, 0.968, 0.597, 0.605, 0.876, 0.838, 0.823, 0.820, 0.782,
    0.754, 0.742, 0.714, 0.716, 0.706, 0.668, 0.668, 0.665, 1.265, 1.044, 0.970, 0.922, 0.861,
    0.810, 0.785, 0.711, 0.846, 1.044, 0.963, 0.693, 0.904, 0.902, 0.792, 0.711, 0.676, 0.668,
    0.650, 0.653, 0.643, 0.630, 0.572, 0.726, 0.729, 0.714, 0.665, 0.620, 0.660, 0.650, 0.665,
    0.602, 0.889, 0.777, 0.823, 0.706, 0.732, 0.655, 0.643, 0.772, 0.737, 0.599, 0.648, 0.602,
    0.587, 0.612, 0.589, 0.592, 0.574, 0.706, 0.582, 0.668, 0.556, 0.587, 0.577, 0.978, 0.871,
    0.841, 0.747, 0.663, 0.650, 0.584, 0.660, 0.953, 0.973, 0.904, 0.851, 0.696, 0.744, 0.668,
    0.671, 0.635, 0.630, 0.744, 0.676, 0.589, 0.582, 0.612, 0.589, 0.584, 0.561, 0.688, 0.569,
    0.904, 0.808, 0.757, 0.739, 0.660, 0.671, 0.617, 0.630, 0.584, 0.574, 0.579, 0.561, 0.676,
    0.632, 0.589, 0.546, 0.579, 0.538, 0.602, 0.566, 0.653, 0.648, 0.551, 0.533, 0.587, 0.531,
    0.790, 0.615, 0.607, 0.561, 0.556, 0.551, 0.676, 0.620, 0.584, 0.564, 0.554, 0.521, 0.541,
    0.538, 0.549, 0.523, 0.546, 0.526, 0.605, 0.561, 0.655, 0.544, 0.655, 0.523, 0.508, 0.521,
    0.528, 0.500, 0.538, 0.528, 0.500, 0.516, 0.521, 0.516, 0.511, 0.523, 0.673, 0.627, 0.592,
    0.572, 0.564, 0.526, 0.536, 0.500, 0.531, 0.521, 0.518, 0.538, 0.511, 0.523, 0.526, 0.503,
    0.607, 0.597, 0.561, 0.549, 0.579, 0.564, 0.572, 0.544,
];

#[derive(Clone, Debug, PartialEq)]
pub struct KhufuSpec {
    /// Side of the base with its casing: 230.33 m.
    pub side: f64,
    /// To the tip: 146.6 m.
    pub height: f64,
    /// Depth of the casing at the head of a stone.
    pub casing: f64,
    pub detail: Detail,
    pub age: Age,
    /// Leaves out what is inside.
    pub solid: bool,
    /// Between these places along X every stone inside is a real one, for pictures of a cut.
    pub show: Option<[f64; 2]>,
}

impl Default for KhufuSpec {
    fn default() -> Self {
        Self {
            side: 230.33,
            height: 146.6,
            casing: 1.25,
            detail: Detail::Near,
            age: Age::New,
            solid: false,
            show: None,
        }
    }
}

impl KhufuSpec {
    #[must_use]
    pub fn today() -> Self {
        Self {
            age: Age::Today,
            ..Self::default()
        }
    }
}

/// Floor of the descending passage at a place `z`.
fn descent(z: f64) -> f64 {
    let (a, b) = descending();
    a.y + (z - a.x) * (b.y - a.y) / (b.x - a.x)
}

/// Its two ends. It meets the old casing 524.1 inches inside the north edge and 668.2 up, falls
/// 26 degrees 31 minutes and is 4143 inches long.
fn descending() -> (DVec2, DVec2) {
    let half = 115.165;
    let a = v2(524.1 * IN - half, 668.2 * IN);
    let slope = (26.0 + 31.4 / 60.0_f64).to_radians();
    (a, a + v2(slope.cos(), -slope.sin()) * 4143.0 * IN)
}

/// Level of the floor of the King's Chamber.
pub const KING: f64 = 1692.8 * IN;
/// Level of the floor of the Queen's Chamber.
pub const QUEEN: f64 = 834.4 * IN;
/// North end of the Grand Gallery; its floor there.
const GALLERY: [f64; 2] = [-1626.8 * IN, 852.6 * IN];
/// South wall of the gallery.
const GALLERY_END: f64 = 61.7 * IN;
/// Slope of its floor, 26 degrees 16 minutes 40.
const RISE: f64 = 0.493_8;

#[allow(clippy::too_many_arguments)]
pub(crate) fn lane(
    name: &'static str,
    a: DVec2,
    b: DVec2,
    x: f64,
    w: f64,
    h: f64,
    thick: [f64; 3],
    stuff: Stuff,
) -> Lane {
    Lane {
        name,
        sure: Sure::Seen,
        a,
        b,
        x,
        width: w,
        height: h,
        thick,
        stone: 1.7,
        stuff,
        kind: kind::LINING,
    }
}

pub(crate) fn rock(l: Lane) -> Lane {
    Lane {
        thick: [1.4, 1.6, 1.6],
        stone: 3.0,
        kind: kind::ROCK,
        ..l
    }
}

fn inside(m: &mut Masonry, s: &KhufuSpec) {
    let lime = Stuff::Limestone;
    let wall = [0.75, 0.9, 0.9];
    let (w, h) = (41.56 * IN, 47.24 * IN);
    // the descending passage: built above, cut in the rock below
    let (a, b) = descending();
    let into = -88.0;
    let foot = v2(into, descent(into));
    // sealed by the casing
    let mouth = v2(a.x + 1.9, descent(a.x + 1.9));
    m.lane(lane(
        "Descending passage",
        mouth,
        foot,
        AXIS,
        w,
        h,
        wall,
        lime,
    ));
    m.lane(rock(lane(
        "Descending passage in the rock",
        foot,
        b,
        AXIS,
        w,
        h,
        wall,
        lime,
    )));
    // under the ground: 348 inches level, then the unfinished room, its pit and the blind passage
    let n = b.x + 348.0 * IN;
    m.lane(rock(lane(
        "Lower passage",
        b,
        v2(n + 0.05, b.y),
        AXIS,
        0.85,
        0.93,
        wall,
        lime,
    )));
    let east = AXIS + 1.1;
    let under = |name, x: [f64; 2], y: [f64; 2], z: [f64; 2], courses, thick| Room {
        name,
        sure: Sure::Seen,
        x,
        y,
        z,
        courses,
        thick,
        stone: 3.0,
        stuff: Stuff::Limestone,
        kind: kind::ROCK,
    };
    let (low, top) = (b.y - 0.95, b.y + 2.55);
    let far = n + 329.0 * IN;
    m.room(under(
        "Subterranean chamber",
        [east - 553.7 * IN, east],
        [low, top],
        [n, far],
        2,
        [1.5, 1.5],
    ));
    m.room(under(
        "Pit",
        [east - 6.4, east - 4.4],
        [low - 1.55, low + 0.02],
        [n + 3.0, n + 5.0],
        1,
        [1.0, 1.0],
    ));
    m.lane(rock(lane(
        "Blind passage",
        v2(far - 0.05, low + 0.1),
        v2(far + 16.4, low + 0.1),
        AXIS + 0.3,
        0.75,
        0.75,
        wall,
        lime,
    )));

    // the ascending passage leaves the roof of the other at 179.9 inches and climbs to the gallery
    let start = v2(-3016.0 * IN, 179.9 * IN);
    let gallery = v2(GALLERY[0], GALLERY[1]);
    let up = (gallery - start).normalize_or_zero();
    m.lane(lane(
        "Ascending passage",
        start - up * 1.2,
        gallery + up * 0.05,
        AXIS,
        1.05,
        h,
        wall,
        lime,
    ));
    // the passage to the Queen's Chamber: level, with a step down before the room
    let step = -216.0 * IN - 2.61;
    let q0 = 858.4 * IN;
    let qn = -205.85 * 0.5 * IN;
    m.lane(lane(
        "Passage to the Queen's Chamber",
        v2(GALLERY[0], q0),
        v2(step, q0),
        AXIS,
        1.05,
        1.17,
        [0.75, 0.9, 0.7],
        lime,
    ));
    m.lane(lane(
        "Passage to the Queen's Chamber, lower end",
        v2(step, QUEEN),
        v2(qn + 0.05, QUEEN),
        AXIS,
        1.05,
        1.68,
        [0.75, 0.9, 0.7],
        lime,
    ));

    // the Queen's Chamber lies on the middle line, 226.47 by 205.85 inches, 184.47 at the walls and
    // 245.1 to the ridge
    let qx = [AXIS + 0.525 - 226.47 * IN, AXIS + 0.525];
    let qz = [qn, -qn];
    let (qy, qr) = (QUEEN + 184.47 * IN, QUEEN + 245.1 * IN);
    m.room(Room {
        name: "Queen's Chamber",
        sure: Sure::Seen,
        x: qx,
        y: [QUEEN, qy],
        z: qz,
        courses: 6,
        thick: [0.7, 1.3],
        stone: 1.6,
        stuff: lime,
        kind: kind::LINING,
    });
    m.open(
        "Queen's Chamber, roof",
        Sure::Seen,
        vec![v2(qz[0], qy), v2(qz[1], qy), v2(0.0, qr)],
        qx,
    );
    // the niche in the east wall: 184 high, 41 deep, 62 wide at the foot, four laps to 20
    for i in 0..5 {
        let half = (61.7 - 10.3 * f64::from(i)) * 0.5 * IN;
        let y = QUEEN
            + if i == 0 {
                0.0
            } else {
                (67.0 + 30.0 * f64::from(i - 1)) * IN
            };
        let t = QUEEN + (67.0 + 29.2 * f64::from(i)) * IN;
        m.carve(
            rect([0.64 - half, 0.64 + half], [y, t]),
            [qx[1] - 0.01, qx[1] + 41.0 * IN],
        );
    }
    // its two shafts, 8 inches square: level at first, then up; they stop inside
    let mid = (qx[0] + qx[1]) * 0.5;
    for (name, side, level, slope, len) in [
        (
            "Queen's Chamber, north shaft",
            -1.0,
            76.0 * IN,
            37.47_f64,
            62.0,
        ),
        ("Queen's Chamber, south shaft", 1.0, 80.0 * IN, 38.47, 63.6),
    ] {
        let y = QUEEN + 1.5;
        let k = v2(side * (-qn + level), y);
        shaft(
            m,
            name,
            v2(side * -qn, y),
            k,
            k + v2(side * slope.to_radians().cos(), slope.to_radians().sin()) * len,
            mid,
        );
    }

    grand_gallery(m);
    kings(m);

    // the well: from the west bench of the gallery down to the descending passage
    let x = AXIS - 1.05 - 0.45;
    let p = [
        v2(-40.2, 22.4),
        v2(-40.2, 13.6),
        v2(-37.4, 5.9),
        v2(-19.6, -12.6),
        v2(-16.0, -22.6),
        v2(-14.6, -26.2),
    ];
    for (i, q) in p.windows(2).enumerate() {
        let l = lane(
            "Well shaft",
            q[0],
            q[1],
            x,
            0.71,
            0.71,
            [0.5, 0.45, 0.5],
            lime,
        );
        m.lane(if i > 1 { rock(l) } else { l });
    }
    m.lane(rock(lane(
        "Well shaft, lower door",
        v2(-15.3, -26.2),
        v2(-13.9, -26.2),
        x,
        0.71,
        0.75,
        wall,
        lime,
    )));
    // the short way across, from the shaft to the descending passage
    m.open(
        "Well shaft, lower door",
        Sure::Seen,
        rect([-14.6, -13.9], [-26.2, -25.45]),
        [x, AXIS - w * 0.5],
    );
    m.room(Room {
        name: "Grotto",
        sure: Sure::Seen,
        x: [x - 1.6, x + 0.9],
        y: [4.7, 6.5],
        z: [-38.6, -36.0],
        courses: 1,
        thick: [0.0, 0.0],
        stone: 2.0,
        stuff: lime,
        kind: kind::ROCK,
    });

    // what the scans found
    let face = -95.2;
    let nfc = 20.0;
    m.open(
        "North face corridor",
        Sure::Scanned,
        rect([face + 0.84, face + 0.84 + 9.06], [nfc, nfc + 2.18]),
        [AXIS - 1.01, AXIS + 1.01],
    );
    if s.detail != Detail::Far {
        m.open(
            "Big void (shape is a guess)",
            Sure::Scanned,
            rect([-31.0, 1.0], [61.0, 68.0]),
            [AXIS - 1.0, AXIS + 1.0],
        );
    }
    if s.age == Age::Today {
        // the way in that was forced in the ninth century, or earlier: straight in, then east
        m.open(
            "Robbers' tunnel",
            Sure::Seen,
            rect([-111.0, -75.4], [6.6, 8.6]),
            [-0.75, 0.75],
        );
        m.open(
            "Robbers' tunnel, east end",
            Sure::Seen,
            rect([-77.2, -75.4], [6.6, 8.6]),
            [0.7, AXIS + 0.5],
        );
        // the old mouth lies open behind the lost casing
        // and the core round it is torn out in steps, so that both pairs of slabs stand free
        for (y0, y1, wide) in [
            (16.6, 18.4, 2.3),
            (18.4, 20.6, 4.6),
            (20.6, 22.6, 4.0),
            (22.6, 24.4, 2.9),
            (24.4, 25.8, 1.6),
        ] {
            m.carve(
                rect([-107.0, face], [y0, y1]),
                [AXIS - wide, AXIS + wide * 0.86],
            );
        }
        // the notch in the north-east edge
        m.open(
            "Notch in the north-east edge",
            Sure::Seen,
            rect([-52.0, -44.5], [80.6, 83.4]),
            [44.5, 52.0],
        );
    }
    // the roof of the corridor and the great chevrons over the entrance
    m.line_first(move |m| {
        // twelve slabs over the Queen's Chamber
        m.gable([qx[0] - 0.8, qx[1] + 0.8], qz, [qy, qr], 1.3, 1.5, 6, lime);
        // two pairs over the mouth, one lying on the other
        let up = 0.82 / 40.0_f64.to_radians().cos() + 0.002;
        for (z, y, reach, t) in [
            (face - 0.02, 19.2, 1.9, 0.82),
            (face - 0.02, 19.2 + up, 1.9, 0.82),
            (face + 0.84, nfc + 2.18, 1.01, 0.9),
        ] {
            chevrons(m, z, y, reach, t);
        }
    });
}

/// Pairs of slabs leaning on each other over the passage; their ridge runs north to south.
fn chevrons(m: &mut Masonry, z: f64, y: f64, reach: f64, deep: f64) {
    let last = if deep > 0.85 { 9.06 } else { 0.8 };
    let n = (last / 1.8_f64).ceil().max(1.0) as usize;
    let len = last / n as f64;
    for i in 0..n {
        let z0 = z + len * i as f64;
        for side in [-1.0, 1.0] {
            m.leaning(
                DVec3::new(AXIS, y, z0 + len * 0.5),
                side,
                reach,
                40.0,
                deep,
                len - 0.004,
                Stuff::Limestone,
            );
        }
    }
    let ridge = reach * 0.84 + deep / 0.766;
    m.keep(
        rect([z, z + last], [y, y + ridge]),
        [AXIS - reach - deep, AXIS + reach + deep],
    );
}

fn shaft(m: &mut Masonry, name: &'static str, a: DVec2, k: DVec2, b: DVec2, x: f64) {
    let t = [0.3, 0.35, 0.35];
    let into = (a - k).normalize_or_zero() * 0.02;
    for (p, q) in [(a + into, k), (k, b)] {
        // the floor is on the lower side whichever way it runs
        m.lane(Lane {
            stone: 2.0,
            ..lane(name, p, q, x, 0.205, 0.205, t, Stuff::Limestone)
        });
    }
}

/// The Grand Gallery: 1883.6 inches long on the slope, 339 high, two cubits between the benches,
/// four between the walls, which close in by seven laps of three inches.
fn grand_gallery(m: &mut Masonry) {
    let (z0, z1) = (GALLERY[0], GALLERY_END);
    let floor = move |z: f64| GALLERY[1] + (z - z0) * RISE;
    let band = move |z: [f64; 2], y: [f64; 2]| {
        vec![
            v2(z[0], floor(z[0]) + y[0]),
            v2(z[1], floor(z[1]) + y[0]),
            v2(z[1], floor(z[1]) + y[1]),
            v2(z[0], floor(z[0]) + y[1]),
        ]
    };
    let (lap, bench) = (3.0 * IN, 23.86 * IN);
    let wide = 82.42 * 0.5 * IN;
    let slot = 41.25 * 0.5 * IN;
    let (first, top) = (2.29, 339.2 * IN);
    // the great step at the south end, 35 inches up and 61 deep
    let step = z1 - 61.0 * IN;
    let levels: Vec<[f64; 2]> = (0..8)
        .map(|i| {
            if i == 0 {
                [bench, first]
            } else {
                [
                    first + (top - first) / 7.0 * f64::from(i - 1),
                    first + (top - first) / 7.0 * f64::from(i),
                ]
            }
        })
        .collect();
    m.open(
        "Grand Gallery",
        Sure::Seen,
        band([z0, step], [0.0, bench]),
        [AXIS - slot, AXIS + slot],
    );
    for (i, y) in levels.iter().enumerate() {
        let half = wide - lap * i as f64;
        let end = if i == 0 { step } else { z1 };
        m.open(
            "Grand Gallery",
            Sure::Seen,
            band([z0, end], *y),
            [AXIS - half, AXIS + half],
        );
    }
    m.carve(
        vec![
            v2(step, KING),
            v2(z1, KING),
            v2(z1, floor(z1) + first),
            v2(step, floor(step) + first),
        ],
        [AXIS - wide, AXIS + wide],
    );
    // 27 slots in each bench, 20 inches long and 6 wide against the wall
    for i in 0..27 {
        let z = z0 + 0.75 + (step - z0 - 1.2) / 26.6 * f64::from(i);
        for x in [
            [AXIS - wide, AXIS - wide + 0.155],
            [AXIS + wide - 0.155, AXIS + wide],
        ] {
            m.carve(
                vec![
                    v2(z, floor(z) + bench - 0.2),
                    v2(z + 0.52, floor(z + 0.52) + bench - 0.2),
                    v2(z + 0.52, floor(z + 0.52) + bench + 0.001),
                    v2(z, floor(z) + bench + 0.001),
                ],
                x,
            );
        }
    }
    m.line_first(move |m| {
        let tilt = RISE.atan();
        let out = wide + 1.1;
        let mut course = |y: [f64; 2], x: [f64; 2], from: f64, to: f64, want: f64, k: u32| {
            let n = ((to - from) / want).round().max(1.0);
            let d = (to - from) / n;
            // joints of neighbouring courses do not meet
            let off = if k % 2 == 1 { d * 0.5 } else { 0.0 };
            for i in 0..=n as usize {
                let a = (from + d * i as f64 - off).max(from);
                let b = (from + d * (i + 1) as f64 - off).min(to);
                if b - a > 0.05 {
                    m.set(Block {
                        p: band([a, b], y),
                        x,
                        tilt,
                        stuff: Stuff::Limestone,
                        kind: kind::LINING,
                        bears: true,
                        wear: 0.006,
                    });
                }
            }
        };
        course([-0.45, 0.0], [AXIS - out, AXIS + out], z0 + 3.5, z1, 1.8, 0);
        for s in [-1.0_f64, 1.0] {
            let x = |a: f64, b: f64| {
                if s < 0.0 {
                    [AXIS - b, AXIS - a]
                } else {
                    [AXIS + a, AXIS + b]
                }
            };
            course([0.0, bench], x(slot, wide), z0, step, 1.6, 0);
            course([0.0, bench], x(wide, out), z0 - 1.0, z1 + 0.9, 1.9, 1);
            for (i, y) in levels.iter().enumerate() {
                course(
                    *y,
                    x(wide - lap * i as f64, out),
                    z0 - 1.0,
                    z1 + 0.9,
                    1.9,
                    i as u32,
                );
            }
        }
        course(
            [top, top + 0.75],
            [AXIS - out, AXIS + out],
            z0 - 1.0,
            z1 + 0.9,
            1.2,
            1,
        );
        // the step is one stone
        m.set(Block {
            p: vec![
                v2(step, floor(step) - 0.02),
                v2(z1, floor(z1) - 0.02),
                v2(z1, KING),
                v2(step, KING),
            ],
            x: [AXIS - wide, AXIS + wide],
            tilt: 0.0,
            stuff: Stuff::Limestone,
            kind: kind::LINING,
            bears: true,
            wear: 0.02,
        });
        // end walls over the passages
        for (z, y) in [
            ([z0 - 1.0, z0], [GALLERY[1] - 0.45, GALLERY[1] + top + 0.4]),
            ([z1, z1 + 0.9], [KING - 0.45, floor(z1) + top + 0.6]),
        ] {
            let n = 8;
            for i in 0..n {
                let h = (y[1] - y[0]) / f64::from(n);
                m.set(Block::level(
                    DVec3::new(AXIS - wide, y[0] + h * f64::from(i), z[0]),
                    DVec3::new(AXIS + wide, y[0] + h * f64::from(i + 1), z[1]),
                    Stuff::Limestone,
                    kind::LINING,
                ));
            }
        }
    });
}

/// From the gallery to the King's Chamber, and the five low rooms over it.
fn kings(m: &mut Masonry) {
    let g = Stuff::Granite;
    let z = [330.6 * IN, 537.0 * IN];
    let x = [AXIS + 0.53 - 412.6 * IN, AXIS + 0.53];
    let low = 1.11;
    let ante = [GALLERY_END + 52.0 * IN, GALLERY_END + (52.0 + 116.3) * IN];
    m.lane(lane(
        "Passage to the antechamber",
        v2(GALLERY_END - 0.02, KING),
        v2(ante[0] + 0.01, KING),
        AXIS,
        1.05,
        low,
        [0.7, 0.9, 0.8],
        Stuff::Limestone,
    ));
    m.lane(lane(
        "Passage to the King's Chamber",
        v2(ante[1] - 0.01, KING),
        v2(z[0] + 0.02, KING),
        AXIS,
        1.05,
        low,
        [0.7, 0.9, 0.8],
        g,
    ));
    // 116.3 long, 65 wide over the wainscot, 149.35 high
    let ceiling = KING + 149.35 * IN;
    m.room(Room {
        name: "Antechamber",
        sure: Sure::Seen,
        x: [AXIS - 32.5 * IN, AXIS + 32.5 * IN],
        y: [KING, ceiling],
        z: ante,
        courses: 3,
        thick: [0.7, 1.0],
        stone: 1.5,
        stuff: g,
        kind: kind::LINING,
    });
    // 412.6 by 206.4 inches, five courses of 47.04 above the floor line
    let top = KING + 230.1 * IN;
    m.room(Room {
        name: "King's Chamber",
        sure: Sure::Seen,
        x,
        y: [KING, top],
        z,
        courses: 5,
        thick: [0.8, 1.6],
        stone: 2.0,
        stuff: g,
        kind: kind::LINING,
    });
    let mut y = top;
    let beam = 1.85;
    let names = [
        "Davison's chamber",
        "Wellington's chamber",
        "Nelson's chamber",
        "Lady Arbuthnot's chamber",
        "Campbell's chamber",
    ];
    let gaps = [0.95, 0.85, 0.95, 0.8, 0.45];
    let mut beds = Vec::new();
    for (i, (name, gap)) in names.into_iter().zip(gaps).enumerate() {
        beds.push(y);
        y += beam;
        // the third and later ones stand on limestone
        let stuff = if i < 2 { g } else { Stuff::Limestone };
        m.room(Room {
            name,
            sure: Sure::Seen,
            x,
            y: [y, y + gap],
            z,
            courses: 1,
            thick: [0.0, 1.5],
            stone: 2.0,
            stuff,
            kind: kind::LINING,
        });
        y += gap;
    }
    // the ridge is 8 ft 7 above the floor of the last
    let ridge = y - gaps[4] + 2.62;
    m.open(
        "Campbell's chamber, roof",
        Sure::Seen,
        vec![v2(z[0], y), v2(z[1], y), v2((z[0] + z[1]) * 0.5, ridge)],
        x,
    );
    // two shafts, a yard above the floor, to the outside
    let sx = x[1] - 2.5;
    for (name, side, from, level, slope) in [
        ("King's Chamber, north shaft", -1.0, z[0], 2.6, 32.6_f64),
        ("King's Chamber, south shaft", 1.0, z[1], 1.7, 45.0),
    ] {
        let y = KING + 0.95;
        let k = v2(from + side * level, y);
        let way = v2(side * slope.to_radians().cos(), slope.to_radians().sin());
        // the lining ends just inside the core, whose face stands 2.2 m behind that of the casing in
        // the middle of a side; from there the shaft is a hole between the blocks
        let real = KhufuSpec::default();
        let steep = real.side * 0.5 / real.height;
        let len = (real.side * 0.5 - steep * y - 2.8 - side * k.x) / (way.x.abs() + steep * way.y);
        let end = k + way * len;
        shaft(m, name, v2(from, y), k, end, sx);
        let across = way.perp() * side * 0.205;
        let mut hole = vec![
            end - way * 0.01,
            end + way * 4.0,
            end + way * 4.0 + across,
            end - way * 0.01 + across,
        ];
        if side < 0.0 {
            hole.reverse();
        }
        m.carve(hole, [sx - 0.1025, sx + 0.1025]);
    }
    m.line_first(move |m| {
        // nine granite beams a layer, from wall to wall
        for (k, y) in beds.iter().enumerate() {
            let n = 9;
            let w = (x[1] - x[0] + 1.2) / f64::from(n);
            for i in 0..n {
                let a = x[0] - 0.6 + w * f64::from(i);
                // their tops were left rough, so they differ
                let t = beam - 0.10 * f64::from((i * 7 + k as i32 * 3) % 4) / 3.0;
                m.set(Block {
                    wear: 0.02,
                    ..Block::level(
                        DVec3::new(a, *y, z[0] - 1.35),
                        DVec3::new(a + w, y + t, z[1] + 1.35),
                        g,
                        kind::LINING,
                    )
                });
            }
            m.keep(
                rect([z[0] - 1.35, z[1] + 1.35], [*y, y + beam]),
                [x[0] - 0.6, x[1] + 0.6],
            );
        }
        m.gable(
            [x[0] - 0.6, x[1] + 0.6],
            z,
            [y, ridge],
            1.5,
            1.6,
            11,
            Stuff::Limestone,
        );
    });
}

/// Plugs, portcullises and the coffer.
fn fittings(m: &mut Masonry, s: &KhufuSpec) {
    let start = v2(-3016.0 * IN, 179.9 * IN);
    let d = (v2(GALLERY[0], GALLERY[1]) - start).normalize_or_zero();
    let up = d.perp();
    let mut at = 0.35;
    for len in [1.57, 1.67, 1.0] {
        let q = |a: f64, h: f64| start + d * a + up * h;
        let p = vec![
            q(at, 0.004),
            q(at + len, 0.004),
            q(at + len, 1.17),
            q(at, 1.17),
        ];
        m.put(
            &Block {
                p,
                x: [AXIS - 0.515, AXIS + 0.515],
                tilt: d.to_angle(),
                stuff: Stuff::Granite,
                kind: kind::FITTING,
                bears: true,
                wear: 0.02,
            },
            false,
        );
        at += len + 0.003;
    }
    let ante = GALLERY_END + 52.0 * IN;
    // the granite leaf still hangs in its grooves; the three slabs behind it are gone
    let mut slab = |z: f64, t: f64, y: [f64; 2]| {
        m.put(
            &Block {
                bears: false,
                ..Block::level(
                    DVec3::new(AXIS - 0.82, y[0], z),
                    DVec3::new(AXIS + 0.82, y[1], z + t),
                    Stuff::Granite,
                    kind::FITTING,
                )
            },
            false,
        );
    };
    slab(ante + 0.53, 0.39, [KING + 1.1, KING + 2.35]);
    if s.age == Age::New {
        for i in 0..3 {
            slab(ante + 1.17 + 0.6 * f64::from(i), 0.5, [KING, KING + 1.25]);
        }
    }
    // the coffer: 89.62 by 38.50 by 41.31 inches outside, 78.06 by 26.81 by 34.42 inside
    m.model.tint = kind::FITTING;
    let mesh = coffer(
        DVec3::new(38.5, 41.31, 89.62) * IN,
        DVec3::new(26.81, 34.42, 78.06) * IN,
    );
    let c = m.model.shape(mesh, Stuff::Granite);
    m.model.bears = true;
    m.model.storey = m.floors.iter().filter(|f| **f <= KING).count().max(1) as u16 - 1;
    m.model.place(
        c,
        DVec3::new(
            AXIS + 0.53 - 412.6 * IN + 2.0,
            KING,
            (330.6 + 537.0) * 0.5 * IN,
        ),
        DMat3::IDENTITY,
        DVec3::ONE,
    );
}

/// A chest cut from one stone, standing on height 0, long along Z.
#[must_use]
pub fn coffer(out: DVec3, hole: DVec3) -> crate::building_pieces::PieceMesh {
    let ring = |x: f64, z: f64, y: f64| {
        vec![
            DVec3::new(x, y, z),
            DVec3::new(x, y, -z),
            DVec3::new(-x, y, -z),
            DVec3::new(-x, y, z),
        ]
    };
    let (o, h, e) = (out * 0.5, hole * 0.5, 0.012);
    let rows = [
        ring(o.x, o.z, 0.0),
        ring(o.x, o.z, out.y - e),
        ring(o.x - e, o.z - e, out.y),
        ring(h.x + e, h.z + e, out.y),
        ring(h.x, h.z, out.y - e),
        ring(h.x, h.z, out.y - hole.y),
    ];
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[5], DVec3::Y));
    m
}

/// Everything open inside, with how sure it is.
#[must_use]
pub fn khufu_spaces(s: &KhufuSpec) -> Vec<Space> {
    let mut m = Masonry::default();
    inside(&mut m, s);
    m.spaces
}

/// Lays the pyramid.
pub fn khufu(s: &KhufuSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("the side of the pyramid", s.side, 100.0, 400.0)?;
    check_size("the height of the pyramid", s.height, 60.0, 260.0)?;
    check_size("the depth of the casing", s.casing, 0.6, 3.0)?;
    let real = KhufuSpec::default();
    let mut m = Masonry::default();
    m.floors = vec![-34.0, 0.0, QUEEN, KING, KING + 20.0];
    // the rooms keep their measures, so a pyramid of another size goes without
    let inner = !s.solid
        && s.detail != Detail::Far
        && (s.side - real.side).abs() < 0.5
        && (s.height - real.height).abs() < 0.5;
    if inner {
        inside(&mut m, s);
        m.line();
        fittings(&mut m, s);
    }
    storeys(&mut m, s.side * 0.5, s.height);
    let k = s.height / real.height;
    let mut courses: Vec<f64> = COURSES.iter().map(|h| h * k).collect();
    // the lost courses are taken like the ones below them
    courses.extend([0.55 * k; 13]);
    let today = s.age == Age::Today;
    let half = s.side * 0.5;
    // a row of the lowest course is left in the middle of the north side
    let cased = move |course: usize, side: usize, u: f64| {
        !today || (course == 0 && side == 2 && (-14.0..8.0).contains(&u))
    };
    let there = |_: DVec3| true;
    let body = Mass {
        half,
        height: s.height,
        courses,
        casing: s.casing,
        hollow: 0.94 * k,
        skin: &|_| Stuff::Limestone,
        cased: &cased,
        boss: &|_, _, _| false,
        there: &there,
        left: if today { COURSES.len() } else { usize::MAX },
        rock: [5.8, 45.0],
        cap: Stuff::Limestone,
        show: s.show,
    };
    raise(&mut m, &body, s.detail, s.age);
    Ok(m.model)
}

pub const SET: &[Landmark] = &[
    Landmark {
        id: "great_pyramid",
        name: "Great Pyramid of Khufu, finished",
        place: "Giza",
        year: -2560,
        style: "Egyptian",
        build: || built(khufu(&KhufuSpec::default())),
    },
    Landmark {
        id: "great_pyramid_today",
        name: "Great Pyramid of Khufu, today",
        place: "Giza",
        year: -2560,
        style: "Egyptian",
        build: || built(khufu(&KhufuSpec::today())),
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demolish::demolishable;
    use crate::giza_pyramid::tests::in_the_way;

    #[test]
    fn it_has_the_measures_of_the_survey() {
        let m = khufu(&KhufuSpec::default()).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        assert!((hi.x - lo.x - 230.33).abs() < 0.5, "{}", hi.x - lo.x);
        assert!((hi.y - 146.6).abs() < 0.5, "{}", hi.y);
        // 203 courses reach the 138.5 m of today
        let t = khufu(&KhufuSpec::today()).unwrap();
        assert!((t.bounds().unwrap().1.y - 138.5).abs() < 0.5);
        let rooms = khufu_spaces(&KhufuSpec::default());
        let k = rooms.iter().find(|r| r.name == "King's Chamber").unwrap();
        // 10.48 by 5.24 m, floor 43 m up
        assert!(
            (k.x[1] - k.x[0] - 10.48).abs() < 0.03
                && (k.outline[1].x - k.outline[0].x - 5.24).abs() < 0.03
        );
        assert!((k.outline[0].y - 43.0).abs() < 0.05);
    }

    #[test]
    fn passages_meet() {
        let (a, b) = descending();
        // 30 m under the pavement at the end, and at the junction a yard under the other's start
        assert!((b.y + 1181.0 * IN).abs() < 0.3, "{}", b.y);
        assert!((descent(-3016.0 * IN) - 172.0 * IN).abs() < 0.3 && a.y > 16.9);
    }

    #[test]
    fn the_stones_fill_it_and_leave_the_rooms_free() {
        for s in [KhufuSpec::default(), KhufuSpec::today()] {
            let m = khufu(&s).unwrap();
            let v = crate::demolish::volumes(&m);
            let boxes = m.boxes();
            let size = |i: usize| {
                let p = &m.pieces[i].m;
                let c = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(p[r][k])));
                v[m.pieces[i].shape as usize] * c(0).cross(c(1)).dot(c(2)).abs()
            };
            let above: f64 = (0..m.pieces.len())
                .filter(|&i| boxes[i].center.y > 0.0)
                .map(size)
                .sum();
            println!("{:?}: {above:.0} cubic metres", s.age);
            if s.age == Age::New {
                // 230.33 squared by 146.6 by a third
                let whole = 230.33 * 230.33 * 146.6 / 3.0;
                assert!(
                    (0.96..1.0).contains(&(above / whole)),
                    "{above:.0} of {whole:.0}"
                );
            }
            assert_eq!(
                in_the_way(&m, &khufu_spaces(&s)),
                Vec::<String>::new(),
                "{:?}",
                s.age
            );
        }
    }

    #[test]
    fn it_can_be_demolished() {
        for s in [KhufuSpec::default(), KhufuSpec::today()] {
            let f =
                demolishable(&khufu(&s).unwrap()).unwrap_or_else(|e| panic!("{:?}: {e}", s.age));
            println!("{:?}: {} pieces, {} bearing", s.age, f.pieces, f.bearing);
        }
    }

    #[test]
    fn other_sizes_and_the_same_again() {
        for k in [0.6, 1.4] {
            let s = KhufuSpec {
                side: 230.33 * k,
                height: 146.6 * k,
                ..Default::default()
            };
            assert!(khufu(&s).unwrap().pieces.len() > 1000);
        }
        assert_eq!(
            khufu(&KhufuSpec::today()).unwrap(),
            khufu(&KhufuSpec::today()).unwrap()
        );
        assert!(
            khufu(&KhufuSpec {
                side: f64::NAN,
                ..Default::default()
            })
            .is_err()
        );
    }
}
