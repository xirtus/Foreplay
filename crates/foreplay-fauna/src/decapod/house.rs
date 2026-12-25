//! The empty snail shell that a hermit crab lives in. It is wound as the
//! snail wound it: one outline that grows by the same share with every turn.

use super::{Look, cloud, through};
use crate::coat::smooth;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::TAU;

/// A wound shell with a pointed top.
#[derive(Clone, Copy, Debug)]
pub struct House {
    /// From its point to its base, in millimetres.
    pub tall: f32,
    pub turns: f32,
    /// How much larger each turn is than the one before.
    pub grow: f32,
    /// Half its width against its height.
    pub wide: f32,
    /// Where its point is, seen from the crab, and on which side of the
    /// middle its door lies.
    pub point: [f32; 3],
    pub side: [f32; 3],
    /// The middle of its door on the crab.
    pub door: [f32; 3],
}

/// Middle of the tube, against the height of the shell.
const MID: Vec2 = Vec2::new(0.33, 0.86);
/// Steps of the outline: down the side, round the edge, under the base, and
/// back along the turn before.
const SIDE: f32 = 8.0;
const STEPS: f32 = 17.0;

impl House {
    /// The outline of the tube, at full size: out from the axis, and down
    /// from the point.
    fn outline(&self, v: f32) -> Vec2 {
        let (r, g) = (self.wide, self.grow);
        let mut line = [Vec3::ZERO; STEPS as usize + 1];
        for (i, at) in line.iter_mut().enumerate().take(8) {
            let w = i as f32 / 7.5;
            let h = 1.0 / g + (0.965 - 1.0 / g) * w;
            *at = vec3(r * h + 0.016 * (w * 3.0).sin().max(0.0), h, 0.0);
        }
        let k = r / 0.6;
        for (i, [x, y]) in [
            [0.604, 0.975],
            [0.606, 1.005],
            [0.585, 1.032],
            [0.500, 1.060],
            [0.380, 1.076],
            [0.250, 1.078],
            [0.130, 1.062],
            [0.070, 1.010],
            [0.060, 0.860],
            [0.6 / g, 1.0 / g],
        ]
        .into_iter()
        .enumerate()
        {
            line[8 + i] = vec3(x * k, y, 0.0);
        }
        let p = through(&line, v);
        vec2(p.x, p.y)
    }

    /// How far it is wound at the door, for a place on the outline: the door
    /// is cut aslant, so that it looks down and ahead.
    fn end(&self, at: Vec2) -> f32 {
        self.turns * TAU + 1.5 * (0.95 - at.y)
    }

    fn put(&self, at: Vec2, turn: f32) -> Vec3 {
        let up = Vec3::from(self.point).normalize();
        let out = Vec3::from(self.side).reject_from(up).normalize();
        let on = out.cross(up);
        let place = |at: Vec2, turn: f32| {
            let a = turn - self.turns * TAU;
            let s = self.tall * self.grow.powf(a / TAU);
            (out * a.cos() + on * a.sin()) * at.x * s - up * at.y * s
        };
        Vec3::from(self.door) + place(at, turn) - place(MID, self.turns * TAU)
    }

    /// Its outside: `u` from the point to the door, `v` round the tube. Gives
    /// the place, a point to its outside, and its look.
    #[must_use]
    pub fn skin(&self, u: f32, v: f32) -> (Vec3, Vec3, Look) {
        let mut at = self.outline(v);
        let turn = u * self.end(at);
        let s = self.grow.powf(turn / TAU - self.turns);
        let out = (at - MID).normalize_or(Vec2::X);
        let look = ringed(v * STEPS, turn, s);
        at += out * look.lift;
        // It closes at its point.
        at.x *= smooth(0.0, 0.035, u);
        (self.put(at, turn), self.put(at + out * 0.05, turn), look)
    }

    /// Its lip, and the pearl inside: `u` from the lip inwards.
    #[must_use]
    pub fn inside(&self, u: f32, v: f32) -> (Vec3, Vec3, Look) {
        let at = self.outline(v);
        let wall = 0.075 * smooth(0.0, 0.05, u);
        let back = 0.02 * (u / 0.05 * 3.0).min(3.0).sin() - 2.6 * (u - 0.05).max(0.0);
        let turn = self.end(at) + back;
        let inner = at.lerp(MID, wall);
        let shine = 0.5 + 0.5 * (turn * 3.0 + v * 9.0).sin();
        let mut look = Look::of(
            vec3(0.62, 0.56, 0.54).lerp(vec3(0.56, 0.62, 0.60), shine) * smooth(1.0, 0.1, u),
        );
        look.rough = 0.16;
        (self.put(inner, turn), self.put(MID, turn), look)
    }
}

/// The purple-ringed top shell: strings of beads, gold and cream with rust
/// dots, and a violet band along the edge. `v` counts the steps of the
/// outline.
fn ringed(v: f32, turn: f32, size: f32) -> Look {
    let gold = vec3(0.66, 0.270, 0.050);
    let cream = vec3(0.80, 0.600, 0.330);
    let rust = vec3(0.300, 0.040, 0.016);
    let violet = vec3(0.340, 0.030, 0.360);
    let lilac = vec3(0.640, 0.290, 0.640);
    // Strings: on the side, and finer ones below.
    let on_side = v < SIDE + 1.6;
    let string = if on_side { v * 1.05 } else { v * 2.2 };
    let nth = string.round();
    let across = (string - nth).abs() * 2.0;
    let cord = smooth(1.0, 0.25, across);
    let own = (nth * 0.618).fract();
    let beads = 46.0 * turn / TAU + own;
    let round = 0.5 + 0.5 * (beads * TAU).cos();
    let p = vec3(turn.cos() * 7.0, turn.sin() * 7.0, v * 0.8 + turn);
    let shade = cloud(p * 0.7);
    let mut c = gold.lerp(
        cream,
        (0.30 + 0.9 * shade + 0.55 * cord * round).clamp(0.0, 1.0),
    );
    // Rust on one bead of two or three.
    let step = if nth.rem_euclid(2.0) < 0.5 { 2.0 } else { 3.0 };
    let dash = ((beads / step + own).fract() - 0.5).abs() * 2.0;
    let spot = vec2(dash / 0.50, across / 0.80).length() + 0.35 * cloud(p * 3.1);
    c = c.lerp(rust, 0.92 * smooth(1.05, 0.70, spot));
    let band = smooth(6.35, 6.65, v) * smooth(10.6, 10.0, v);
    let ring = violet.lerp(lilac, 0.75 * cord * round);
    c = c.lerp(ring, band);
    // The root of the base and the oldest turns are violet too.
    c = c.lerp(ring, smooth(13.2, 14.0, v));
    c = c.lerp(vec3(0.560, 0.120, 0.420), 0.85 * smooth(0.13, 0.05, size));
    // Lines of growth, and a little wear.
    let line = cloud(vec3(turn * 34.0, v * 0.25, 3.0));
    c *= 1.0 + 0.12 * line + 0.10 * shade;
    let high = if on_side { 0.0125 } else { 0.0060 };
    let hidden = smooth(15.0, 14.2, v) * smooth(0.0, 0.35, v);
    Look {
        colour: c,
        rough: 0.24,
        lift: hidden * high * (cord * (0.45 + 0.55 * round) - 0.35) + 0.0008 * line * hidden,
        clear: 0.0,
    }
}
