// SPDX-License-Identifier: MPL-2.0
//! The Washington Monument, laid course by course (`foreplay-polyamour::dc_washington_monument`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes (National Park Service; Historic American Buildings Survey DC-428, 1994;
//! summarised in the Wikipedia article "Washington Monument"): 555 ft 5 1/8 in from the top of the
//! foundation to the tip; a shaft of 500 ft from 55 ft 1 1/2 in square to 34 ft 5 5/8 in square;
//! a pyramidion of 55 ft whose slabs are 7 in thick in courses 4 ft 4 in high; outer courses of
//! 2 ft; walls 15 ft thick at the foot, the hollow 25 ft square there and 31 ft above the 150 ft
//! level, walls 18 in thick at the top; the first 152 ft of Cockeysville marble (1848-1854), then
//! 8 ft of Sheffield marble, then Cockeysville again from another bed (1879-1884), which is why
//! the shaft changes colour; the observation floor at the 500 ft level with four pairs of windows
//! 3 ft wide, 1 ft 6 in high and 4 ft apart; an aluminium apex 8.9 in high; 897 steps and 50
//! landings round an iron frame that carries the lift. The doorway and the stone lengths are
//! estimated from photographs.
//! Y = 0 is the top of the foundation, the doorway looks along +Z (east).

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::classical::ClassicalError;
use crate::classical_wall::{flight, merge};
use crate::us_stone::*;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::FRAC_PI_2;

const FT: f64 = 0.3048;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonumentSpec {
    /// Side of the shaft at the foot.
    pub base: f64,
    /// Side of the shaft at the top.
    pub top: f64,
    pub shaft: f64,
    pub pyramidion: f64,
    /// Height of the outer courses of the shaft.
    pub course: f64,
    /// Height of the courses of the pyramidion.
    pub slab_course: f64,
    pub slab: f64,
    /// Length of the outer stones.
    pub stone: f64,
    /// Walls at the foot and at the top of the shaft.
    pub wall_foot: f64,
    pub wall_top: f64,
    /// Inside widths of the hollow at the foot and above the first stage.
    pub hollow_foot: f64,
    pub hollow_upper: f64,
    /// Height built before work stopped in 1854; the stone changes colour here.
    pub first_stage: f64,
    /// Band of other marble laid in 1879-1880 on the old stump.
    pub band: f64,
    pub landings: u32,
    pub steps: u32,
    pub stuff: Stuff,
}

impl Default for MonumentSpec {
    fn default() -> Self {
        Self {
            base: 55.0 * FT + 1.5 * 0.0254,
            top: 34.0 * FT + 5.625 * 0.0254,
            shaft: 500.0 * FT,
            pyramidion: 55.0 * FT,
            course: 2.0 * FT,
            slab_course: 4.0 * FT + 4.0 * 0.0254,
            slab: 7.0 * 0.0254,
            stone: 1.55,
            wall_foot: 15.0 * FT,
            wall_top: 18.0 * 0.0254,
            hollow_foot: 25.0 * FT,
            hollow_upper: 31.0 * FT,
            first_stage: 152.0 * FT,
            band: 8.0 * FT,
            landings: 50,
            steps: 897,
            stuff: Stuff::Marble,
        }
    }
}

impl MonumentSpec {
    /// Height to the tip of the apex.
    pub fn height(&self) -> f64 {
        self.shaft + self.pyramidion + 8.9 * 0.0254 * self.scale()
    }
    fn scale(&self) -> f64 {
        self.shaft / (500.0 * FT)
    }
    /// Half the outside width of the shaft at a height.
    pub fn half(&self, y: f64) -> f64 {
        let t = (y / self.shaft).clamp(0.0, 1.0);
        0.5 * (self.base + (self.top - self.base) * t)
    }
    /// Half the inside width of the hollow at a height.
    pub fn hollow(&self, y: f64) -> f64 {
        let stage = self.first_stage;
        if y < stage {
            0.5 * (self.hollow_foot + (self.hollow_upper - self.hollow_foot) * (y / stage))
        } else {
            let t = ((y - stage) / (self.shaft - stage)).clamp(0.0, 1.0);
            let top = self.top - 2.0 * self.wall_top;
            0.5 * (self.hollow_upper + (top - self.hollow_upper) * t)
        }
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check("base", self.base, 3.0, 60.0)?;
        check("top", self.top, self.base * 0.3, self.base)?;
        check("shaft", self.shaft, self.base * 3.0, self.base * 15.0)?;
        check(
            "pyramidion",
            self.pyramidion,
            self.top * 0.5,
            self.top * 3.0,
        )?;
        check("course", self.course, 0.2, 1.5)?;
        check("slab_course", self.slab_course, 0.4, 3.0)?;
        check("stone", self.stone, 0.4, 5.0)?;
        check("wall_top", self.wall_top, 0.15, self.top * 0.3)?;
        check("wall_foot", self.wall_foot, self.wall_top, self.base * 0.4)?;
        check(
            "hollow_foot",
            self.hollow_foot,
            1.0,
            self.base - 2.0 * self.wall_top,
        )?;
        check("hollow_upper", self.hollow_upper, 1.0, self.top)?;
        check("first_stage", self.first_stage, 0.0, self.shaft)
    }
}

fn check(name: &'static str, v: f64, lo: f64, hi: f64) -> Result<(), ClassicalError> {
    crate::classical::check_size(name, v, lo, hi)
}

/// The four faces' openings for a course, the same on every face.
fn every(holes: Vec<[f64; 2]>, whole: Vec<[f64; 2]>) -> [CourseCuts; 4] {
    std::array::from_fn(|_| CourseCuts {
        holes: holes.clone(),
        whole: whole.clone(),
    })
}

/// Builds the monument with its stairs and lift frame.
pub fn washington_monument(s: &MonumentSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let k = s.scale();
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    m.storeys.push(Storey {
        outline: square(s.hollow(0.0)),
        holes: vec![],
        elevation: 0.0,
        height: s.shaft,
    });
    let mut shapes = StoneShapes::default();
    let outer = |y: f64| s.half(y);
    let inner = |y: f64| s.hollow(y);
    let tower = Tower {
        outer: &outer,
        inner: &inner,
        stone: s.stone,
        facing: 0.75,
        edge: 0.018,
        joint: 0.003,
        stuff: s.stuff,
        backing: Stuff::Granite,
    };

    // ---- foundation, hidden under the knoll: the old gneiss block and the 1880 slab round it
    let f = s.base * 0.5;
    blocks(
        &mut m,
        v3(-f * 1.45, -7.1 * k, -f * 1.45),
        v3(f * 1.45, -0.002, f * 1.45),
        DVec3::new(4.5, 3.6, 4.5),
        0.05,
        Stuff::Granite,
    );
    blocks(
        &mut m,
        v3(-f * 2.3, -11.2 * k, -f * 2.3),
        v3(f * 2.3, -7.1 * k - 0.002, f * 2.3),
        DVec3::new(9.0, 4.0, 9.0),
        0.05,
        Stuff::Concrete,
    );

    // ---- shaft ----
    let courses = (s.shaft / s.course).round().max(1.0) as usize;
    let c = s.shaft / courses as f64;
    let door = [1.25 * k, 4.6 * k];
    let door_courses = (door[1] / c).ceil() as usize;
    let band = [s.first_stage, s.first_stage + s.band];
    for i in 0..courses {
        let y = [c * i as f64, c * (i + 1) as f64];
        let mid = (y[0] + y[1]) * 0.5;
        m.tint = if mid < band[0] {
            0.0
        } else if mid < band[1] {
            1.0
        } else {
            0.5
        };
        let mut cuts: [CourseCuts; 4] = Default::default();
        if i < door_courses {
            cuts[0].holes.push([-door[0], door[0]]);
        } else if i == door_courses {
            cuts[0].whole.push([-door[0] - 0.9 * k, door[0] + 0.9 * k]);
        }
        tower.course(&mut m, &mut shapes, i, y, &cuts);
    }
    // bronze door leaves standing open against the reveals
    m.tint = 0.0;
    m.bears = false;
    let fd = s.half(0.0);
    for e in [-1.0, 1.0] {
        m.block(
            v3(
                e * door[0] - if e > 0.0 { 0.08 } else { 0.0 },
                0.0,
                fd - 1.4,
            ),
            v3(
                e * door[0] + if e < 0.0 { 0.08 } else { 0.0 },
                c * door_courses as f64 - 0.05,
                fd - 0.2,
            ),
            0.01,
            Stuff::Bronze,
        );
    }
    m.bears = true;

    // ---- pyramidion: thin slabs in tall courses round a hollow, windows in the second ----
    let y0 = s.shaft;
    let tip = s.shaft + s.pyramidion;
    let half = move |y: f64| s.top * 0.5 * (1.0 - (y - y0) / s.pyramidion).max(0.0);
    let lean = (s.top * 0.5 / s.pyramidion).atan();
    let slab = s.slab / lean.cos();
    let pin = move |y: f64| (half(y) - slab).max(0.0);
    let roof = Tower {
        outer: &half,
        inner: &pin,
        stone: 7.0 * FT * k,
        facing: 1.0,
        edge: 0.012,
        joint: 0.003,
        stuff: s.stuff,
        backing: s.stuff,
    };
    m.tint = 0.5;
    let first = s.slab_course - 4.0 * 0.0254 * k;
    let win_low = y0 + first;
    let win_high = win_low + 1.5 * FT * k;
    let (w0, w1) = (2.0 * FT * k, 2.0 * FT * k + 3.0 * FT * k);
    let mut rows = vec![
        ([y0, win_low], every(vec![], vec![])),
        (
            [win_low, win_high],
            every(vec![[-w1, -w0], [w0, w1]], vec![]),
        ),
        (
            [win_high, win_low + s.slab_course],
            every(vec![], vec![[-w1 - 0.3, -w0 + 0.3], [w0 - 0.3, w1 + 0.3]]),
        ),
    ];
    let cap = 0.7 * k;
    let mut y = win_low + s.slab_course;
    while half(y + s.slab_course) > cap * 0.5 {
        rows.push(([y, y + s.slab_course], every(vec![], vec![])));
        y += s.slab_course;
    }
    for (i, (yy, cuts)) in rows.iter().enumerate() {
        roof.course(&mut m, &mut shapes, i, *yy, cuts);
    }
    // capstone and aluminium apex
    let sq = |h: f64| {
        let h = h.max(0.002);
        vec![v2(-h, -h), v2(h, -h), v2(h, h), v2(-h, h)]
    };
    let apex = 8.9 * 0.0254 * k;
    let cap_top = tip - 0.06 * k;
    m.once(
        loft_stone(&sq(half(y)), &sq(half(cap_top)), y, cap_top, 0.01),
        s.stuff,
    );
    m.bears = false;
    let base = half(cap_top) + 0.004;
    m.once(
        loft_stone(&sq(base), &sq(0.002), cap_top, cap_top + apex, 0.0),
        Stuff::Aluminium,
    );
    m.bears = true;

    // ---- inside: iron frame for the lift, landings and flights against the walls ----
    m.tint = 0.0;
    let lift = 1.55 * k;
    let col = 0.12 * k;
    let posts = (s.shaft / (30.0 * FT)).ceil() as usize;
    let seg = s.shaft / posts as f64;
    for i in 0..posts {
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            m.block(
                v3(x * lift - col, seg * i as f64, z * lift - col),
                v3(x * lift + col, seg * (i + 1) as f64 - 0.002, z * lift + col),
                0.005,
                Stuff::CastIron,
            );
        }
    }
    let n = s.landings.max(1);
    let rise = s.shaft / f64::from(n);
    let per = (f64::from(s.steps) / f64::from(n)).round().max(2.0) as u32;
    let tread = (rise / f64::from(per) * 1.45).min(0.30);
    let wide = 1.05 * k;
    // the flights carry only walkers: bolted to the landings, not part of what holds the shaft up
    let mut stair = BuildingModel {
        bears: false,
        ..Default::default()
    };
    flight(
        &mut stair,
        v3(0.0, rise, 0.0),
        wide,
        rise,
        per,
        tread,
        Stuff::CastIron,
    );
    let run = tread * f64::from(per - 1);
    for i in 0..n as usize {
        let top = rise * (i + 1) as f64;
        let h = s.hollow(top) - 0.03;
        let side = (4 - i % 4) % 4;
        let yaw = side as f64 * FRAC_PI_2 + std::f64::consts::PI;
        // the landing fills the corner, the flight runs down along the next wall
        let turn = |p: DVec3| bevy_math::DMat3::from_rotation_y(side as f64 * FRAC_PI_2) * p;
        let x = h - wide * 0.5;
        let lz = h - wide;
        m.bears = true;
        let a = turn(v3(x - wide * 0.5, 0.0, lz - wide * 0.15));
        // set 3 cm into the wall, as the real landings are built in
        let b = turn(v3(h + 0.03, 0.0, h + 0.03));
        m.block(
            v3(a.x.min(b.x), top - 0.08, a.z.min(b.z)),
            v3(a.x.max(b.x), top, a.z.max(b.z)),
            0.004,
            Stuff::CastIron,
        );
        if run < 2.0 * h - 2.0 * wide {
            merge(&mut m, &stair, turn(v3(x, top - rise, lz)), yaw, 0);
        }
    }
    // observation floor
    let fh = s.hollow(y0) - 0.01;
    for (a, b) in [
        (v2(-fh, -fh), v2(fh, -lift - col - 0.02)),
        (v2(-fh, lift + col + 0.02), v2(fh, fh)),
        (v2(-fh, -lift - col), v2(-lift - col - 0.02, lift + col)),
        (v2(lift + col + 0.02, -lift - col), v2(fh, lift + col)),
    ] {
        m.block(
            v3(a.x, y0 - 0.25, a.y),
            v3(b.x, y0, b.y),
            0.01,
            Stuff::Concrete,
        );
    }
    m.storeys.push(Storey {
        outline: square(pin(y0 + 0.5)),
        holes: vec![],
        elevation: y0,
        height: 2.4,
    });
    m.storey = 0;
    seal_model(&mut m);
    Ok(m)
}

fn square(h: f64) -> Vec<DVec2> {
    vec![v2(-h, -h), v2(h, -h), v2(h, h), v2(-h, h)]
}
