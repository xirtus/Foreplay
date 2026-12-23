//! What keeps the hood out of the cabin. Real hoods fold at a crease and stop on hooks at their
//! hinges, so that a crash shoves them up the windscreen and never through it. Hood and cabin are
//! coarse sheets here that could slip past each other, so the edge between them is told apart.

use super::{EASE, Pattern, Wreck, turn};
use bevy_math::{Mat3, Quat, Vec3};

/// How far hood metal may sink in (m), beyond where it was built.
const GAP: f32 = 0.01;
/// During the blow itself it is thin sheet that buckles: more than this it does not hold back at
/// any point (N). With a firm stop there cars that meet jump half as high.
const SHEET: f32 = 1000.0;
/// How long that is (s); then what has got in comes out.
const BLOW: f32 = 0.08;
/// Hood metal at this speed cracks the windscreen (m/s).
const SLAP: f32 = 2.0;

/// The outside of the cabin in front of the driver: the screen, and under it the bulkhead. They
/// count for the whole width of the hood, which is wider than some screens.
#[derive(Clone, Debug)]
pub(super) struct Cowl {
    /// Middle of the lower edge of the windscreen, and the way the glass faces.
    edge: Vec3,
    out: Vec3,
    /// Nodes of the hood, and how deep each was built in.
    hood: Vec<(u32, f32)>,
    body: u32,
    /// How the cabin is turned.
    turned: Quat,
}

impl Cowl {
    pub(super) fn of(p: &Pattern) -> Option<Self> {
        let screen = p.body(&["windscreen", "windscreen left"])?;
        let body = p.body(&["hood", "bonnet", "front lid"])?;
        if body == screen || body == p.core_body {
            return None;
        }
        let glass = |b: u32| &p.nodes[p.bodies[b as usize].from as usize..p.bodies[b as usize].to as usize];
        let g = glass(screen);
        let (low, high) = g.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v.y), h.max(v.y)));
        let near = |y: f32| {
            let l: Vec<Vec3> = g.iter().copied().filter(|v| (v.y - y).abs() < 0.2 * (high - low)).collect();
            l.iter().sum::<Vec3>() / l.len().max(1) as f32
        };
        let (edge, top) = (near(low).with_x(0.0), near(high).with_x(0.0));
        let out = Vec3::X.cross(top - edge).normalize_or(Vec3::Z);
        let out = if out.z < 0.0 { -out } else { out };
        let mut c = Self { edge, out, hood: vec![], body, turned: Quat::IDENTITY };
        let b = &p.bodies[body as usize];
        // a lid behind the cabin is none of this
        if b.middle.z < edge.z {
            return None;
        }
        c.hood = (b.from..b.to).map(|i| (i, c.depth(p.nodes[i as usize]).0.max(0.0) + GAP)).collect();
        Some(c)
    }

    /// How deep a point of the car as drawn is inside (less than nothing outside), and the shortest way out.
    fn depth(&self, p: Vec3) -> (f32, Vec3) {
        let ahead = self.edge.z - p.z;
        let under = (self.edge - p).dot(self.out);
        if ahead < under { (ahead, Vec3::Z) } else { (under, self.out) }
    }
}

impl Wreck {
    /// Push the hood back out of the cabin, and the cabin away from the hood.
    pub(super) fn step_cowl(&mut self) {
        let Some(mut c) = self.cowl.take() else { return };
        let p = &self.pattern;
        let mut slap: Option<(f32, Vec3)> = None;
        if !self.taken[c.body as usize] {
            let n = p.core.len() as f32;
            let sum = |of: &[Vec3]| p.core.iter().map(|i| of[*i as usize]).sum::<Vec3>() / n;
            let (now, was, new) = (sum(&self.at), sum(&self.was), sum(&p.nodes));
            let m = p.core.iter().fold(Mat3::ZERO, |m, i| {
                let (a, o) = (self.at[*i as usize] - now, p.nodes[*i as usize] - new);
                m + Mat3::from_cols(a * o.x, a * o.y, a * o.z)
            });
            let before = c.turned.inverse();
            c.turned = turn(&m, c.turned, 2);
            let back = c.turned.inverse();
            let most = if self.time < BLOW { SHEET } else { f32::MAX } * self.tick * self.tick;
            let mut given = Vec3::ZERO;
            for (i, may) in &c.hood {
                let i = *i as usize;
                let spot = new + back * (self.at[i] - now);
                let (deep, out) = c.depth(spot);
                if deep <= *may {
                    continue;
                }
                // stop it, and ease it out; never fling it
                let sinks = deep - c.depth(new + before * (self.was[i] - was)).0;
                if out == c.out && slap.is_none_or(|s| s.0 < sinks) {
                    slap = Some((sinks, spot + out * deep));
                }
                let fix = c.turned * out * (deep - may).min(sinks.max(0.0) + EASE * self.tick);
                let fix = fix.clamp_length_max(most * p.weight[i]);
                self.at[i] += fix;
                given += fix / p.weight[i];
            }
            if given != Vec3::ZERO {
                let mass: f32 = p.core.iter().map(|i| 1.0 / p.weight[*i as usize]).sum();
                for i in &p.core {
                    self.at[*i as usize] -= given / mass;
                }
            }
        }
        self.cowl = Some(c);
        // metal that comes down on the glass stars it
        if let Some((sinks, at)) = slap.filter(|s| s.0 > SLAP * self.tick) {
            self.crack(at, 0.2 + 0.05 * sinks / self.tick);
        }
    }

    /// How deep the hood is in the cabin, beyond where it was built (m).
    #[must_use]
    pub fn hood_in_cabin(&self) -> f32 {
        let Some(c) = self.cowl.as_ref().filter(|c| !self.taken[c.body as usize]) else { return 0.0 };
        let (at, q) = self.pose();
        c.hood.iter().map(|(i, may)| c.depth(q.inverse() * (self.at[*i as usize] - at)).0 - may).fold(0.0, f32::max)
    }
}
