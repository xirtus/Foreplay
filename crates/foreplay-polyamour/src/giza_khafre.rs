// SPDX-License-Identifier: MPL-2.0
//! The pyramids of Khafre and Menkaure (`foreplay-polyamour::giza_khafre`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Rooms and passages after W. M. Flinders Petrie, "The Pyramids and Temples of Gizeh" (1883),
//! chapters 8 to 11, in inches as he gives them; sides and heights as on their Wikipedia pages.
//!
//! **Known:** sides, slopes, rooms, the granite of the lowest courses, what is left of the casing.
//! **Suggested:** two hollows behind the east face of Menkaure's pyramid, found by radar,
//! ultrasound and electrical resistance in one study (Cairo University and TU Munich, 2025); their
//! size and depth are given, their place along the face is a guess. **Guessed:** course heights
//! above the lowest, the length of a few passages that Petrie does not give, and the way the
//! sloping passages that run east to west go down, which are drawn as steps.

use crate::building_model::{BuildingModel, Stuff};
use crate::classical::{ClassicalError, check_size};
use crate::giza_khufu::{coffer, lane, rock};
use crate::giza_pyramid::{
    Age, Block, Detail, Masonry, Mass, Room, Space, Sure, courses, kind, raise, rect, storeys, v2,
};
use crate::landmark_set::{Landmark, built};
use bevy_math::{DMat3, DVec2, DVec3};

const IN: f64 = 0.0254;
const LIME: Stuff = Stuff::Limestone;
const WALL: [f64; 3] = [0.75, 0.9, 0.9];

#[derive(Clone, Debug, PartialEq)]
pub struct PyramidSpec {
    /// Side of the base with its casing.
    pub side: f64,
    pub height: f64,
    pub casing: f64,
    pub detail: Detail,
    pub age: Age,
    /// Leaves out what is inside.
    pub solid: bool,
}

impl PyramidSpec {
    /// 215.25 m wide, 143.5 m high.
    #[must_use]
    pub fn khafre() -> Self {
        Self {
            side: 215.25,
            height: 143.5,
            casing: 1.1,
            detail: Detail::Near,
            age: Age::New,
            solid: false,
        }
    }
    /// 102.2 by 104.6 m (drawn square) and 65.5 m high; casing 41 inches thick.
    #[must_use]
    pub fn menkaure() -> Self {
        Self {
            side: 104.6,
            height: 65.5,
            casing: 0.95,
            detail: Detail::Near,
            age: Age::New,
            solid: false,
        }
    }
    #[must_use]
    pub fn today(self) -> Self {
        Self {
            age: Age::Today,
            ..self
        }
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("the side of the pyramid", self.side, 40.0, 400.0)?;
        check_size("the height of the pyramid", self.height, 25.0, 260.0)?;
        check_size("the depth of the casing", self.casing, 0.5, 3.0)
    }
    fn is(&self, real: &Self) -> bool {
        !self.solid
            && self.detail != Detail::Far
            && (self.side - real.side).abs() < 0.5
            && (self.height - real.height).abs() < 0.5
    }
}

fn down(a: DVec2, degrees: f64, long: f64) -> DVec2 {
    let r = degrees.to_radians();
    a + v2(r.cos(), -r.sin()) * long
}

fn cave(name: &'static str, x: [f64; 2], y: [f64; 2], z: [f64; 2], thick: [f64; 2]) -> Room {
    Room {
        name,
        sure: Sure::Seen,
        x,
        y,
        z,
        courses: 2,
        thick,
        stone: 3.0,
        stuff: LIME,
        kind: kind::ROCK,
    }
}

/// A sloping way from east to west as short level steps: `from` and `to` are `(x, floor)`.
fn stairs(m: &mut Masonry, name: &'static str, z: [f64; 2], from: DVec2, to: DVec2, high: f64) {
    let n = ((from.y - to.y).abs() / 0.4).ceil().max(1.0) as usize;
    for i in 0..n {
        let (a, b) = (
            from.lerp(to, i as f64 / n as f64),
            from.lerp(to, (i + 1) as f64 / n as f64),
        );
        let y = (a.y + b.y) * 0.5;
        m.room(Room {
            stone: 1.5,
            ..cave(
                name,
                [a.x.min(b.x), a.x.max(b.x)],
                [y, y + high],
                z,
                [0.8, 0.8],
            )
        });
    }
}

/// Khafre's passages lie 490.3 inches east of the middle.
const KHAFRE_AXIS: f64 = 490.3 * IN;

fn khafre_inside(m: &mut Masonry, s: &PyramidSpec) {
    let x = KHAFRE_AXIS;
    let (w, h) = (41.29 * IN, 47.29 * IN);
    let half = s.side * 0.5;
    // the upper way in, 11.54 m up the north face, 25 degrees 55 down, granite
    let top = v2(-half * (1.0 - 11.54 / s.height), 11.54);
    let mouth = down(top, 25.92, 2.2);
    let bend = down(top, 25.92, 25.6);
    let foot = down(top, 25.92, 32.0);
    m.lane(lane(
        "Upper entrance passage",
        mouth,
        bend,
        x,
        w,
        h,
        WALL,
        Stuff::Granite,
    ));
    m.lane(rock(lane(
        "Upper entrance passage in the rock",
        bend,
        foot,
        x,
        w,
        h,
        WALL,
        LIME,
    )));
    // the great chamber: door 104.3 to 144.9 inches from the east wall; 557.7 by 195.85, walls
    // 206.4 high, 244.4 to the ridge
    let east = x + 124.6 * IN;
    let (cx, cz) = ([east - 557.7 * IN, east], [-97.9 * IN, 97.9 * IN]);
    let (y0, y1) = (foot.y, foot.y + 206.4 * IN);
    m.lane(rock(lane(
        "Level passage",
        foot,
        v2(cz[0] + 0.05, foot.y),
        x,
        w,
        71.06 * IN,
        WALL,
        LIME,
    )));
    m.room(cave(
        "Burial chamber of Khafre",
        cx,
        [y0, y1],
        cz,
        [1.2, 1.5],
    ));
    let ridge = foot.y + 244.4 * IN + 0.6;
    m.open(
        "Burial chamber of Khafre, roof",
        Sure::Seen,
        vec![v2(cz[0], y1), v2(cz[1], y1), v2(0.0, ridge)],
        cx,
    );
    // the lower way in: at the foot of the north face, down, level, and up again to the other
    let a = v2(-half + 1.8, -0.9);
    let b = down(a, 21.67, 34.0);
    let c = v2(b.x + 15.2, b.y);
    let d = v2(c.x + 23.0, foot.y);
    let r = |name, p, q| rock(lane(name, p, q, x, 1.05, 1.2, WALL, LIME));
    m.lane(r("Lower entrance passage", a, b));
    m.lane(r("Lower level passage", b, c));
    m.lane(r("Lower passage, way up", c, d));
    // its side room, 411.5 by 123.3 inches, west down a short slope
    let (rz, end) = ([b.x + 7.0, b.x + 7.0 + 123.3 * IN], x - 7.2);
    let mid = (rz[0] + rz[1]) * 0.5;
    stairs(
        m,
        "Way to the lower chamber",
        [mid - 0.52, mid + 0.52],
        v2(x - 0.5, b.y),
        v2(end + 0.02, b.y - 1.9),
        1.3,
    );
    m.room(cave(
        "Lower chamber",
        [end - 411.5 * IN, end],
        [b.y - 1.9, b.y + 0.7],
        rz,
        [1.0, 1.2],
    ));
    m.line_first(move |m| {
        m.gable(
            [cx[0] - 1.0, cx[1] + 1.0],
            cz,
            [y1, ridge],
            1.4,
            1.6,
            9,
            LIME,
        )
    });
}

/// Everything open inside, with how sure it is.
#[must_use]
pub fn khafre_spaces(s: &PyramidSpec) -> Vec<Space> {
    let mut m = Masonry::default();
    khafre_inside(&mut m, s);
    m.spaces
}

fn chest(m: &mut Masonry, out: DVec3, hole: DVec3, at: DVec3, storey: u16) {
    m.model.tint = kind::FITTING;
    m.model.bears = true;
    m.model.storey = storey;
    let c = m.model.shape(coffer(out * IN, hole * IN), Stuff::Granite);
    m.model.place(c, at, DMat3::IDENTITY, DVec3::ONE);
}

/// Lays Khafre's pyramid.
pub fn khafre(s: &PyramidSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let real = PyramidSpec::khafre();
    let mut m = Masonry::default();
    m.floors = vec![-20.0, 0.0];
    if s.is(&real) {
        khafre_inside(&mut m, s);
        m.line();
        let foot = down(
            v2(-s.side * 0.5 * (1.0 - 11.54 / s.height), 11.54),
            25.92,
            32.0,
        )
        .y;
        // the coffer is let into the floor at the west end; here it stands on it
        let west = KHAFRE_AXIS + (124.6 - 557.7) * IN;
        chest(
            &mut m,
            DVec3::new(41.97, 38.12, 103.68),
            DVec3::new(26.69, 29.59, 84.73),
            DVec3::new(west + (43.0 + 21.0) * IN, foot, -0.1),
            0,
        );
    }
    storeys(&mut m, s.side * 0.5, s.height);
    let k = s.height / real.height;
    let list = courses(s.height, 10, 41.52 * IN * k, 0.62 * k);
    let today = s.age == Age::Today;
    let beds: Vec<f64> = list
        .iter()
        .scan(0.0, |y, h| {
            *y += h;
            Some(*y)
        })
        .collect();
    let left = beds.iter().filter(|y| **y < 136.4 * k).count();
    // the casing has held near the top, with a ragged lower edge
    let cased = |c: usize, q: usize, u: f64| {
        let edge =
            98.0 + 3.0 * (u * 0.21 + q as f64 * 2.0).sin() + 2.0 * (u * 0.67 + q as f64).sin();
        !today || beds[c] > edge * k
    };
    let body = Mass {
        half: s.side * 0.5,
        height: s.height,
        courses: list,
        casing: s.casing,
        hollow: 0.0,
        // Petrie saw one course of granite, Vyse two
        skin: &|c| if c == 0 { Stuff::Granite } else { LIME },
        cased: &cased,
        boss: &|_, _, _| false,
        there: &|_| true,
        left: if today { left } else { usize::MAX },
        rock: [0.0, 0.0],
        cap: LIME,
        show: None,
    };
    raise(&mut m, &body, s.detail, s.age);
    Ok(m.model)
}

fn menkaure_inside(m: &mut Masonry, s: &PyramidSpec) {
    let half = s.side * 0.5;
    let g = Stuff::Granite;
    // the way in: floor 165.3 inches up, 26 degrees 2 down, granite to the rock
    let y = 165.3 * IN;
    let top = v2(-half * (1.0 - y / s.height), y);
    let (w, h) = (41.5 * IN, 47.0 * IN);
    let mouth = down(top, 26.03, 1.7);
    let bend = down(top, 26.03, 11.5);
    let foot = down(top, 26.03, 31.7);
    m.lane(lane("Entrance passage", mouth, bend, 0.0, w, h, WALL, g));
    m.lane(rock(lane(
        "Entrance passage in the rock",
        bend,
        foot,
        0.0,
        w,
        h,
        WALL,
        LIME,
    )));
    let f = foot.y;
    // the first room, its walls carved with panels: 153.8 by 124.8 inches
    let a = [foot.x, foot.x + 153.8 * IN];
    m.room(cave(
        "Panelled chamber",
        [-62.4 * IN, 62.4 * IN],
        [f, f + 2.1],
        a,
        [1.0, 1.2],
    ));
    let cz = [-76.0 * IN, 76.0 * IN];
    m.lane(rock(lane(
        "Level passage",
        v2(a[1] - 0.02, f),
        v2(cz[0] + 0.05, f),
        0.0,
        w,
        49.0 * IN,
        WALL,
        LIME,
    )));
    // the second: 559.9 by 152, 191.8 high, its door 103.7 to 145.1 from the east wall
    let east = 124.4 * IN;
    m.room(cave(
        "Upper chamber",
        [east - 559.9 * IN, east],
        [f, f + 191.8 * IN],
        cz,
        [1.2, 1.3],
    ));
    // the first plan's passage opens over the door and climbs north to a blind end
    let old = f + 117.7 * IN;
    let k = v2(cz[0] - 5.5, old);
    m.lane(rock(lane(
        "Older passage",
        v2(cz[0] + 0.02, old),
        k,
        0.0,
        0.99,
        1.29,
        WALL,
        LIME,
    )));
    m.lane(rock(lane(
        "Older passage, way up",
        k,
        k + v2(
            -(27.57_f64.to_radians().cos()),
            27.57_f64.to_radians().sin(),
        ) * 13.0,
        0.0,
        1.0,
        1.27,
        WALL,
        LIME,
    )));
    // from its floor a passage goes down to the west, to the granite chamber, 260 by 104 inches
    let start = east - 203.2 * IN;
    let low = f - 5.3;
    let gate = start - 9.4;
    stairs(
        m,
        "Passage to the burial chamber",
        [-0.45, 0.45],
        v2(start, f - 0.4),
        v2(gate - 0.02, low),
        1.75,
    );
    let gx = [gate - 104.0 * IN, gate];
    m.room(Room {
        name: "Burial chamber of Menkaure",
        sure: Sure::Seen,
        x: gx,
        y: [low, low + 105.7 * IN],
        z: [-3.6, -3.6 + 259.8 * IN],
        courses: 4,
        thick: [0.7, 0.8],
        stone: 1.8,
        stuff: g,
        kind: kind::LINING,
    });
    // six niches round a small room, north of the passage
    let (lx, lz) = (
        [gate + 1.6, gate + 1.6 + 75.5 * IN],
        [-0.45 - 208.0 * IN - 0.9, -0.45 - 0.9],
    );
    let ly = low + 0.25;
    m.room(cave(
        "Chamber of the niches",
        lx,
        [ly, ly + 79.0 * IN],
        lz,
        [0.8, 3.2],
    ));
    m.open(
        "Door to the niches",
        Sure::Seen,
        rect([lz[1] - 0.02, -0.42], [ly, ly + 1.5]),
        [lx[0] + 0.5, lx[0] + 1.41],
    );
    for (from, to) in [(10.0, 42.7), (65.1, 98.9), (120.2, 153.6), (176.0, 208.0)] {
        m.open(
            "Niche",
            Sure::Seen,
            rect([lz[1] - to * IN, lz[1] - from * IN], [ly, ly + 1.42]),
            [lx[1] - 0.01, lx[1] + 2.57],
        );
    }
    for (from, to) in [(0.0, 27.5), (48.3, 74.0)] {
        m.open(
            "Niche",
            Sure::Seen,
            rect([lz[0] - 2.57, lz[0] + 0.01], [ly, ly + 1.4]),
            [lx[1] - to * IN, lx[1] - from * IN],
        );
    }
    // the hollows of 2025: 1.5 m wide and 1 high, 1.4 m in; 0.7 by 0.9, 1.13 m in
    for (z, y, wide, high, deep) in [(-1.3, 1.9, 1.5, 1.0, 1.4), (1.6, 1.5, 0.7, 0.9, 1.13)] {
        let face = half * (1.0 - y / s.height);
        m.open(
            "Hollow behind the east face",
            Sure::Suggested,
            rect([z - wide * 0.5, z + wide * 0.5], [y, y + high]),
            [face - deep - 1.3, face - deep],
        );
    }
    if s.age == Age::Today {
        // the gash that Saladin's son had men cut into the north face in 1196
        let at = |y: f64, deep: f64| v2(-half * (1.0 - y / s.height) + deep, y);
        m.open(
            "Gash of 1196",
            Sure::Seen,
            vec![
                at(7.0, -1.0),
                at(7.0, 5.0),
                at(16.0, 7.5),
                at(26.0, 4.0),
                at(30.0, 0.8),
                at(30.0, -1.0),
            ],
            [-3.4, 2.6],
        );
    }
    m.line_first(move |m| {
        // the ceiling of the granite chamber leans together from both sides, nine slabs each
        let l = 259.8 * IN / 9.0;
        for i in 0..9 {
            for side in [-1.0, 1.0] {
                m.leaning(
                    DVec3::new(
                        (gx[0] + gx[1]) * 0.5,
                        low + 105.7 * IN,
                        -3.6 + l * (f64::from(i) + 0.5),
                    ),
                    side,
                    52.0 * IN + 0.35,
                    29.0,
                    0.6,
                    l - 0.004,
                    g,
                );
            }
        }
        // three granite slabs could be let down in the level passage
        for z in [1.62, 2.75, 3.79] {
            let z = a[1] + z;
            m.put(
                &Block {
                    bears: false,
                    ..Block::level(
                        DVec3::new(-0.5, f + 1.0, z),
                        DVec3::new(0.5, f + 1.235, z + 0.29),
                        g,
                        kind::FITTING,
                    )
                },
                false,
            );
        }
    });
}

/// Everything open inside, with how sure it is.
#[must_use]
pub fn menkaure_spaces(s: &PyramidSpec) -> Vec<Space> {
    let mut m = Masonry::default();
    menkaure_inside(&mut m, s);
    m.spaces
}

/// Lays Menkaure's pyramid.
pub fn menkaure(s: &PyramidSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let real = PyramidSpec::menkaure();
    let mut m = Masonry::default();
    m.floors = vec![-20.0, 0.0];
    if s.is(&real) {
        menkaure_inside(&mut m, s);
        m.line();
    }
    storeys(&mut m, s.side * 0.5, s.height);
    let k = s.height / real.height;
    let list = courses(s.height, 16, 1.03 * k, 0.72 * k);
    let today = s.age == Age::Today;
    let beds: Vec<f64> = list
        .iter()
        .scan(0.0, |y, h| {
            *y += h;
            Some(*y)
        })
        .collect();
    let left = beds.iter().filter(|y| **y < 61.6 * k).count();
    // granite for sixteen courses, of which up to seven are left, least in the middle of the north
    let granite = 16;
    let cased = |c: usize, q: usize, u: f64| {
        let keep = 5.0 + 2.2 * (u * 0.16 + q as f64 * 1.9).sin() + 0.8 * (u * 0.55).sin();
        !today || ((c as f64) < keep && !(q == 2 && u.abs() < 4.0 && c > 4))
    };
    let body = Mass {
        half: s.side * 0.5,
        height: s.height,
        courses: list,
        casing: s.casing,
        hollow: 0.0,
        skin: &|c| if c < granite { Stuff::Granite } else { LIME },
        cased: &cased,
        // only the stones round the way in and by the temple on the east side were dressed
        boss: &|c, q, u| {
            c < granite
                && !((q == 2 && u.abs() < 5.0 && c < 8) || (q == 1 && u.abs() < 6.0 && c < 5))
        },
        there: &|_| true,
        left: if today { left } else { usize::MAX },
        rock: [0.0, 0.0],
        cap: LIME,
        show: None,
    };
    raise(&mut m, &body, s.detail, s.age);
    Ok(m.model)
}

const fn listed(
    id: &'static str,
    name: &'static str,
    year: i32,
    build: fn() -> Result<BuildingModel, String>,
) -> Landmark {
    Landmark {
        id,
        name,
        place: "Giza",
        year,
        style: "Egyptian",
        build,
    }
}

pub const SET: &[Landmark] = &[
    listed(
        "pyramid_of_khafre",
        "Pyramid of Khafre, finished",
        -2530,
        || built(khafre(&PyramidSpec::khafre())),
    ),
    listed(
        "pyramid_of_khafre_today",
        "Pyramid of Khafre, today",
        -2530,
        || built(khafre(&PyramidSpec::khafre().today())),
    ),
    listed(
        "pyramid_of_menkaure",
        "Pyramid of Menkaure, finished",
        -2510,
        || built(menkaure(&PyramidSpec::menkaure())),
    ),
    listed(
        "pyramid_of_menkaure_today",
        "Pyramid of Menkaure, today",
        -2510,
        || built(menkaure(&PyramidSpec::menkaure().today())),
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demolish::demolishable;
    use crate::giza_pyramid::tests::in_the_way;

    fn size(m: &BuildingModel) -> DVec3 {
        let (lo, hi) = m.bounds().unwrap();
        DVec3::new(hi.x - lo.x, hi.y, hi.z - lo.z)
    }

    #[test]
    fn they_have_their_measures() {
        let k = size(&khafre(&PyramidSpec::khafre()).unwrap());
        assert!(
            (k.x - 215.25).abs() < 0.5 && (k.y - 143.5).abs() < 0.5,
            "{k}"
        );
        let k = size(&khafre(&PyramidSpec::khafre().today()).unwrap());
        assert!((k.y - 136.4).abs() < 0.8, "{k}");
        let m = size(&menkaure(&PyramidSpec::menkaure()).unwrap());
        assert!((m.x - 104.6).abs() < 0.5 && (m.y - 65.5).abs() < 0.4, "{m}");
        let m = size(&menkaure(&PyramidSpec::menkaure().today()).unwrap());
        assert!((m.y - 61.0).abs() < 0.9, "{m}");
    }

    #[test]
    fn khafre_stands_and_its_rooms_are_free() {
        for s in [PyramidSpec::khafre(), PyramidSpec::khafre().today()] {
            let m = khafre(&s).unwrap();
            let f = demolishable(&m).unwrap_or_else(|e| panic!("{:?}: {e}", s.age));
            println!(
                "Khafre {:?}: {} pieces, {} bearing",
                s.age, f.pieces, f.bearing
            );
            assert_eq!(in_the_way(&m, &khafre_spaces(&s)), Vec::<String>::new());
        }
    }

    #[test]
    fn menkaure_stands_and_its_rooms_are_free() {
        for s in [PyramidSpec::menkaure(), PyramidSpec::menkaure().today()] {
            let m = menkaure(&s).unwrap();
            let f = demolishable(&m).unwrap_or_else(|e| panic!("{:?}: {e}", s.age));
            println!(
                "Menkaure {:?}: {} pieces, {} bearing",
                s.age, f.pieces, f.bearing
            );
            assert_eq!(in_the_way(&m, &menkaure_spaces(&s)), Vec::<String>::new());
        }
    }

    #[test]
    fn other_sizes_build() {
        for k in [0.6, 1.4] {
            let s = PyramidSpec::khafre();
            assert!(
                khafre(&PyramidSpec {
                    side: s.side * k,
                    height: s.height * k,
                    ..s
                })
                .is_ok()
            );
            let s = PyramidSpec::menkaure();
            assert!(
                menkaure(&PyramidSpec {
                    side: s.side * k,
                    height: s.height * k,
                    ..s
                })
                .is_ok()
            );
        }
    }
}
