// SPDX-License-Identifier: MPL-2.0
//! Dirt jumps whose gap and landing follow from the rider's speed.
//!
//! The takeoff is an arc that leaves the ground level and ends at the lip
//! angle. From there the rider flies a parabola. The landing starts where that
//! parabola comes back down, and leans the way the rider is falling.

use serde::{Deserialize, Serialize};

use super::route::RouteStation;

const GRAVITY: f32 = 9.81;
/// Slope of the back of a takeoff or landing mound.
const BACK_FACE: f32 = 1.3;

/// A request for jumps along a trail, ridden from its first pin to its last.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JumpLine {
    /// Most jumps to build. Fewer fit when the trail has few straight parts.
    pub count: u32,
    pub lip_height_m: f32,
    pub takeoff_deg: f32,
    /// Speed at the lip that lands well.
    pub speed_mps: f32,
    /// Every second jump is a gap between two mounds; the rest are tabletops.
    pub gaps: bool,
    /// Straight run kept clear before each takeoff.
    pub run_in_m: f32,
}

impl Default for JumpLine {
    fn default() -> Self {
        Self {
            count: 3,
            lip_height_m: 1.5,
            takeoff_deg: 38.0,
            speed_mps: 8.0,
            gaps: true,
            run_in_m: 7.0,
        }
    }
}

/// One jump on a trail. Distances run along the trail in metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedJump {
    pub start_m: f32,
    pub lip_m: f32,
    /// Top of the landing.
    pub knuckle_m: f32,
    pub end_m: f32,
    pub lip_height_m: f32,
    pub landing_height_m: f32,
    pub takeoff_deg: f32,
    /// Slope of the landing, against the grade of the trail.
    pub landing_deg: f32,
    pub speed_mps: f32,
    pub grade: f32,
    /// Two mounds with open ground between them instead of a tabletop.
    pub gap: bool,
}

impl PlacedJump {
    #[must_use]
    pub fn new(line: &JumpLine, start_m: f32, grade: f32, gap: bool) -> Self {
        let height = line.lip_height_m.clamp(0.3, 5.0);
        let angle = line.takeoff_deg.clamp(12.0, 60.0).to_radians();
        let speed = line.speed_mps.clamp(3.0, 20.0);
        let radius = height / (1.0 - libm::cosf(angle));
        let lip = start_m + radius * libm::sinf(angle);
        // Flight measured from the sloping trail, so its climb starts at the
        // lip angle whatever the grade is.
        let climb = libm::tanf(angle);
        let sideways = speed * libm::cosf(libm::atanf(climb + grade));
        let bend = GRAVITY / (2.0 * sideways * sideways);
        let landing_height = height * 0.92;
        let drop = height - landing_height;
        let flight = (climb + libm::sqrtf(climb * climb + 4.0 * bend * drop)) / (2.0 * bend);
        let falling = 2.0 * bend * flight - climb;
        // A little flatter than the flight, so the wheels meet it softly.
        let landing = (falling * 0.88).min(libm::tanf(40.0_f32.to_radians()));
        let knuckle = (lip + flight - 0.2).max(lip + 0.5);
        let straight = 0.6 * landing_height / landing;
        let run_out = 2.0 * 0.4 * landing_height / landing;
        Self {
            start_m,
            lip_m: lip,
            knuckle_m: knuckle,
            end_m: knuckle + straight + run_out,
            lip_height_m: height,
            landing_height_m: landing_height,
            takeoff_deg: angle.to_degrees(),
            landing_deg: libm::atanf(landing).to_degrees(),
            speed_mps: speed,
            grade,
            gap,
        }
    }

    /// Height of the jump above the trail's own grade.
    #[must_use]
    pub fn rise_m(&self, along_m: f32) -> f32 {
        if along_m <= self.start_m || along_m >= self.end_m {
            0.0
        } else if along_m <= self.lip_m {
            let radius = self.lip_height_m / (1.0 - libm::cosf(self.takeoff_deg.to_radians()));
            let x = along_m - self.start_m;
            radius - libm::sqrtf((radius * radius - x * x).max(0.0))
        } else if along_m < self.knuckle_m {
            let (behind, ahead) = (along_m - self.lip_m, self.knuckle_m - along_m);
            if self.gap {
                (self.lip_height_m - BACK_FACE * behind)
                    .max(self.landing_height_m - BACK_FACE * ahead)
                    .max(0.0)
            } else {
                let t = behind / (self.knuckle_m - self.lip_m);
                // Tables are worn a little hollow.
                self.lip_height_m + (self.landing_height_m - self.lip_height_m) * t
                    - 0.4 * t * (1.0 - t) * self.lip_height_m * 0.3
            }
        } else {
            let slope = libm::tanf(self.landing_deg.to_radians());
            let foot = 0.4 * self.landing_height_m;
            let straight = self.landing_height_m - slope * (along_m - self.knuckle_m);
            if straight >= foot {
                straight
            } else {
                let left = self.end_m - along_m;
                slope * slope / (4.0 * foot) * left * left
            }
        }
    }

    /// How much of the jump's own width and surface applies, `0..=1`.
    pub(crate) fn weight(&self, along_m: f32) -> f32 {
        super::smoothstep(self.start_m - 3.0, self.start_m, along_m)
            * (1.0 - super::smoothstep(self.end_m, self.end_m + 3.0, along_m))
    }
}

/// Find the straightest, steadiest parts of a trail, straighten them and
/// return the jumps that fit there.
pub(super) fn place_jumps(stations: &mut [RouteStation], line: &JumpLine) -> Vec<PlacedJump> {
    let last = stations.len() - 1;
    let step = stations[last].along_m / last as f32;
    let mut spots: Vec<(f32, usize, usize, PlacedJump)> = Vec::new();
    for from in 0..last {
        let start = stations[from].along_m + line.run_in_m.max(0.0);
        // The gap depends on the grade and the span on the gap; one repeat settles it.
        let mut jump = PlacedJump::new(line, start, stations[from].grade, false);
        let mut to = from;
        for _ in 0..2 {
            to = libm::ceilf((jump.end_m + 3.0) / step) as usize;
            if to > last {
                break;
            }
            let rise = stations[to].center.y - stations[from].center.y;
            let grade = rise / (stations[to].along_m - stations[from].along_m);
            jump = PlacedJump::new(line, start, grade, false);
        }
        if to > last || !(-0.2..=0.08).contains(&jump.grade) {
            continue;
        }
        let (a, b) = (stations[from].center, stations[to].center);
        let chord = (b - a).with_y(0.0);
        let across = chord.normalize_or_zero().cross(bevy_math::Vec3::Y);
        let (mut aside, mut uneven) = (0.0_f32, 0.0_f32);
        for (k, s) in stations[from..=to].iter().enumerate() {
            let t = k as f32 / (to - from) as f32;
            aside = aside.max((s.center - a).dot(across).abs());
            uneven = uneven.max((s.center.y - (a.y + (b.y - a.y) * t)).abs());
        }
        if aside > 2.0 || uneven > 1.6 || stations[from..=to].iter().any(|s| s.bridge) {
            continue;
        }
        spots.push((aside + uneven + 4.0 * jump.grade.max(0.0), from, to, jump));
    }
    spots.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut taken: Vec<(usize, usize, PlacedJump)> = Vec::new();
    for (_, from, to, jump) in spots {
        if taken.len() >= line.count as usize {
            break;
        }
        if taken.iter().all(|t| to < t.0 || from > t.1) {
            taken.push((from, to, jump));
        }
    }
    taken.sort_by_key(|t| t.0);
    taken
        .into_iter()
        .enumerate()
        .map(|(n, (from, to, mut jump))| {
            let (a, b) = (stations[from].center, stations[to].center);
            let tangent = bevy_math::Vec2::new(b.x - a.x, b.z - a.z).normalize_or_zero();
            for (k, s) in stations[from..=to].iter_mut().enumerate() {
                let level = a.lerp(b, k as f32 / (to - from) as f32);
                s.cut_m += s.center.y - level.y;
                s.center = level;
                s.tangent = tangent;
                s.grade = jump.grade;
                s.bank = 0.0;
                s.curvature = 0.0;
            }
            jump.gap = line.gaps && n % 2 == 1;
            jump
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fly a point off the lip and report where and how steeply it meets the ground.
    fn land(jump: &PlacedJump) -> (f32, f32) {
        let ground = |x: f32| jump.rise_m(x) + jump.grade * (x - jump.lip_m);
        let angle = libm::atanf(libm::tanf(jump.takeoff_deg.to_radians()) + jump.grade);
        let (vx, mut vy) = (
            jump.speed_mps * libm::cosf(angle),
            jump.speed_mps * libm::sinf(angle),
        );
        let (mut x, mut y, dt) = (jump.lip_m, jump.lip_height_m, 1.0e-3);
        loop {
            x += vx * dt;
            y += vy * dt - 0.5 * GRAVITY * dt * dt;
            vy -= GRAVITY * dt;
            if y <= ground(x) {
                let slope = (ground(x + 0.05) - ground(x)) / 0.05;
                return (x, (libm::atanf(slope) - libm::atan2f(vy, vx)).to_degrees());
            }
        }
    }

    #[test]
    fn a_rider_at_the_design_speed_lands_on_the_landing() {
        for speed in [6.0, 8.0, 10.0] {
            for grade in [-0.15, 0.0, 0.06] {
                for gap in [false, true] {
                    let line = JumpLine {
                        speed_mps: speed,
                        ..Default::default()
                    };
                    let jump = PlacedJump::new(&line, 10.0, grade, gap);
                    let (x, hit) = land(&jump);
                    assert!(x > jump.knuckle_m && x < jump.end_m, "{x} {jump:?}");
                    assert!((0.0..15.0).contains(&hit), "{hit} degrees, {jump:?}");
                }
            }
        }
    }

    #[test]
    fn the_profile_has_no_steps() {
        let jump = PlacedJump::new(&JumpLine::default(), 5.0, 0.0, true);
        let mut before = 0.0;
        for i in 0..4000 {
            let rise = jump.rise_m(i as f32 * 0.01);
            assert!((rise - before).abs() < 0.02, "step at {i}");
            before = rise;
        }
        assert_eq!(jump.rise_m(jump.end_m + 0.1), 0.0);
    }
}
