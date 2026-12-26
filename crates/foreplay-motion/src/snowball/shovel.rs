// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shovelling. How they go down, push and come up is measured on somebody who
//! shows how one digs (CMU subject 79, trial 4: a spade that is not there, one
//! cycle in 2.5 s, back 78 degrees over, knees nearly straight). The shovel
//! that is really there decides where the hands are: its handle in the right
//! hand and its shaft in the left, blade on the snow.
//!
//! Guessed: the way it is swung empty. That person threw over the shoulder, out
//! of a hole; who clears a path turns and throws to the side. The turn is sized
//! so that the blade gets as fast as a load needs that flies two metres.

use super::{Act, Thrower, smooth};
use crate::skeleton::Globals;
use bevy_math::{Quat, Vec3};

/// From the edge of the blade to the bar of the handle, metres.
pub const LONG: f32 = 1.30;
/// From the handle down to the left hand, metres, as far apart as the hands of the one who was
/// measured. It slides up where the arm is too short for that.
const APART: f32 = 0.40;
/// The shaft lies across the body: the blade is that far to the left of where they face, radians.
/// So it is in the measured hands too.
pub const SIDE: f32 = 0.73;
/// When the blade is in the snow, in the measured cycle, and when it is up.
const IN: [f32; 2] = [0.27, 0.74];
pub(super) const UP: f32 = 1.10;
/// How far the blade goes forward under the snow.
const STROKE: f32 = 0.30;
/// Seconds of a throw, and when the load leaves.
pub(super) const HEAVE: f32 = 1.10;
const LEAVES: f32 = 0.47;
/// Seconds to lay a load down, and when it slides off.
pub(super) const LAY: f32 = 1.50;
const SLIDES: f32 = 0.80;
/// Seconds from where it stood in the snow into the carrying pose (a guess).
const TAKES: f32 = 0.75;

/// A shovel in somebody's hands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tool {
    /// The middle of the edge of the blade.
    pub tip: Vec3,
    /// The middle of the handle's bar.
    pub grip: Vec3,
    /// The way the hollow of the blade faces.
    pub face: Vec3,
    /// How fast the middle of the blade goes.
    pub speed: Vec3,
    /// The blade is in the snow and goes forward.
    pub cuts: bool,
    /// At this moment what was on it flies off, or slides off.
    pub lets_go: bool,
}

/// How far they are turned, from 0 (not) to 1 (all the way): first a little back.
pub(super) fn swing(t: f32) -> f32 {
    let back = -0.22 * smooth(t / 0.24) * (1.0 - smooth((t - 0.18) / 0.22));
    let on = smooth((t - 0.16) / 0.46);
    back + on * (1.0 - smooth((t - 0.66) / 0.44))
}

impl Thrower {
    /// Whether they stand ready with it.
    #[must_use]
    pub fn digs(&self) -> bool {
        matches!(self.act, Act::Dig { .. } | Act::Heave { .. } | Act::Lay { .. })
    }

    /// It is in their hands, and no longer where it stood.
    pub(super) fn has_it(&self) -> bool {
        self.shovel && self.stood.is_some_and(|s| s.1 >= 1.0)
    }

    /// Where the shovel is now. The hands follow it.
    pub(super) fn tool(&mut self, dt: f32, g: &Globals) -> Option<[(Vec3, Vec3, Vec3); 2]> {
        if !self.shovel {
            (self.tool, self.stood) = (None, None);
            return None;
        }
        let size = self.build().size;
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let one = &self.legs.one;
        let chest = g.pos[one.joints.trunk[3]];
        let turn = g.rot[one.joints.trunk[3]];
        // The way the chest faces along the ground.
        let ahead = (turn * Vec3::X).cross(Vec3::Y).normalize_or(heading * Vec3::Z);
        let left = Vec3::Y.cross(ahead);
        let by = |x: f32, y: f32, z: f32| (left * x + Vec3::Y * y + ahead * z) * size;
        // Carried: the handle at the hip, the blade low before the other foot.
        let mut grip = chest + by(-0.20, -0.16, 0.10);
        let mut tip = grip + by(0.62, -0.30, 0.75);
        let mut face = Vec3::Y - ahead * 0.15;
        let t = self.t;
        let (mut cuts, mut lets_go) = (false, false);
        let past = |at: f32| t >= at && t - dt < at;
        match self.act {
            Act::Dig { spot } => {
                let way = (spot - (chest + by(-0.05, 0.0, 0.0))).with_y(0.0).normalize_or(ahead);
                let x = smooth((t - IN[0]) / (IN[1] - IN[0]));
                let into = spot + way * (STROKE * (x - 1.0)) + Vec3::Y * (0.24 * (1.0 - smooth((t - 0.08) / 0.28)));
                let down = smooth(t / 0.28) * (1.0 - smooth((t - IN[1]) / (UP - IN[1])));
                tip = tip.lerp(into, down);
                // The hands of the one who was measured are where the handle goes, as near as the shaft lets it.
                let low = chest + by(-0.16, -0.15, 0.12);
                let steep = ((low.y - into.y) / LONG).clamp(-0.95, 0.95).asin();
                let low = into - way * (LONG * steep.cos()) + Vec3::Y * (LONG * steep.sin());
                grip = grip.lerp(low, down);
                face = Vec3::Y - way * (0.15 + 0.10 * down);
                cuts = (IN[0]..IN[1]).contains(&t);
            }
            Act::Heave { turn } => {
                // Arms go on where the back stops, and the blade tips over to the outside.
                let on = smooth((t - 0.20) / 0.30) * (1.0 - smooth((t - 0.60) / 0.45));
                let more = Quat::from_rotation_y(0.35 * turn.signum() * on);
                let to = chest + by(-0.16, -0.18, 0.10);
                grip = grip.lerp(to, on);
                tip = grip + more * (by(0.62, -0.10, 0.75));
                face = Quat::from_axis_angle((tip - grip).normalize(), -1.1 * turn.signum() * smooth((t - LEAVES + 0.10) / 0.20) * on) * face;
                lets_go = past(LEAVES);
            }
            Act::Lay { to } => {
                let there = smooth(t / SLIDES) * (1.0 - smooth((t - SLIDES - 0.12) / (LAY - SLIDES - 0.12)));
                let way = (to - chest).with_y(0.0).normalize_or(ahead);
                tip = tip.lerp(to - way * 0.10 + Vec3::Y * 0.16, there);
                face = Vec3::Y + way * (0.9 * there - 0.15);
                lets_go = past(SLIDES);
            }
            _ => {}
        }
        // From one into the other without a jump, and as stiff as wood is.
        let axis = (grip - tip).normalize_or(Vec3::Y);
        let mut now = [grip, axis, face.normalize()];
        if let (Some(was), true) = (&self.tool, self.since < dt * 1.5) {
            self.tool_left = [was.0[0] - now[0], was.0[1] - now[1], was.0[2] - now[2]];
        }
        let left_over = 1.0 - smooth(self.since / 0.30);
        for (v, l) in now.iter_mut().zip(self.tool_left) {
            *v += l * left_over;
        }
        let axis = now[1].normalize_or(Vec3::Y);
        // It stands in the snow before them until both hands are on it.
        if self.stood.is_none() {
            let shaft = (heading * Vec3::new(0.05, 0.93, -0.36)).normalize();
            let blade = self.legs.between() + heading * Vec3::new(-0.10, -0.10, 0.74) * size;
            self.stood = Some(([blade + shaft * LONG, shaft], 0.0));
            self.apart = 0.2;
            (self.tool_left, self.by_ball) = ([Vec3::ZERO; 3], [0.0; 2]);
        }
        let mut axis = axis;
        if let Some((from, gone)) = &mut self.stood && *gone < 1.0 {
            if self.by_ball == [1.0; 2] {
                *gone = (*gone + dt / TAKES).min(1.0);
            }
            let x = smooth(*gone);
            now[0] = from[0].lerp(now[0], x);
            axis = from[1].lerp(axis, x).normalize_or(Vec3::Y);
            now[2] = (heading * Vec3::Z).lerp(now[2], x);
        }
        let (grip, face) = (now[0], now[2].reject_from_normalized(axis).normalize_or(Vec3::Y));
        let tip = grip - axis * LONG;
        let blade = tip + axis * 0.2;
        let speed = self.tool.map_or(Vec3::ZERO, |w| (blade - w.1.tip - (w.1.grip - w.1.tip).normalize_or(Vec3::Y) * 0.2) / dt.max(1e-4));
        let tool = Tool { tip, grip, face, speed, cuts, lets_go };
        self.tool = Some((now, tool));
        // A bar across the shaft in the right hand, and the left from below round the wood.
        let side = axis.cross(face).normalize_or(left);
        let across = if side.dot(left) > 0.0 { side } else { -side };
        let one = &self.legs.one;
        let arm = one.joints.arms[0];
        let long = g.pos[arm[1]].distance(g.pos[arm[2]]) + g.pos[arm[2]].distance(g.pos[arm[3]]);
        let far = |apart: f32| g.pos[arm[1]].distance(grip - axis * apart) - 0.95 * long - 0.06 * size;
        let (mut near, mut wide) = (0.16, APART * size);
        if far(wide) > 0.0 {
            for _ in 0..12 {
                let mid = 0.5 * (near + wide);
                if far(mid) > 0.0 { wide = mid } else { near = mid }
            }
        }
        // It slides, and does not jump.
        self.apart += (wide - self.apart) * (1.0 - (-14.0 * dt).exp());
        let shaft = grip - axis * self.apart;
        Some([
            (shaft - face * 0.018, face, (-across - axis * 0.25).normalize()),
            (grip + face * 0.012 + axis * 0.014, (-axis - face * 0.45).normalize(), (across * 0.75 - face * 0.5).normalize()),
        ])
    }
}
