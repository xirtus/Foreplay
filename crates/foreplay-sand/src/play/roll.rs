// SPDX-License-Identifier: MPL-2.0
//! A big ball rolled over damp sand, the snow's roller on the beach: it grows where the sand packs,
//! is set down as built sand, and a smaller one stacks on top (a sand man).
use super::{env::hidden, stage::*, tools::Reach};
use crate::render::{Mat, NodeId, Paint};
use crate::volume::Mesh;
use bevy_math::Vec3;
pub use foreplay_lattice::kit::Roller;

/// Packed damp sand, kg/m3.
pub const PACKED: f32 = 1800.0;

#[derive(Debug)]
pub struct Rolling {
    pub r: Roller,
    node: NodeId,
    seen: u32,
    /// where the last ball was set down
    pub last: Option<Vec3>,
}
impl Rolling {
    pub fn new(st: &mut Stage) -> Rolling {
        let node = hidden(st, Mesh::default(), Paint::Sand, Mat::sand(0.6, 0.0, 0.5));
        Rolling {
            r: Roller::new(PACKED),
            node,
            seen: u32::MAX,
            last: None,
        }
    }
    /// Start a ball from the sand at `p`.
    pub fn start(&mut self, st: &mut Stage, p: Vec3) {
        self.r.start(&mut st.s, p.x, p.z, 0.08);
    }
    /// Push it towards `to` (only x and z count).
    pub fn push(&mut self, st: &mut Stage, to: Vec3, dt: f32) {
        let (dx, dz) = (to.x - self.r.p.x, to.z - self.r.p.z);
        // a hand can shove it about so far in a frame
        let l = dx.hypot(dz);
        let k = if l > 0.05 { 0.05 / l } else { 1.0 };
        self.r.roll(&mut st.s, dx * k, dz * k, dt);
    }
    /// Leave it as built sand, on `top` if that is built sand to stack on; the kilograms that went in.
    pub fn set(&mut self, st: &mut Stage, top: Option<Vec3>) -> f32 {
        let kg = match top {
            Some(t) => self.r.stack(&mut st.s, t, 0.02),
            None => self.r.set(&mut st.s, 0.02),
        };
        st.c.node(self.node).visible = false;
        self.seen = u32::MAX;
        self.last = Some(self.r.p);
        kg
    }
    /// Both palms on the ball's upper back, either side of the way it goes.
    pub fn hold(&self, ahead: Vec3) -> [Reach; 2] {
        self.r
            .hands(ahead)
            .map(|(p, f, g)| Reach { p, f, g, d: 0.004 })
    }
    /// Bring the ball's shape and place into the picture.
    pub fn sync(&mut self, st: &mut Stage) {
        let n = st.c.node(self.node);
        n.visible = self.r.on;
        if !self.r.on {
            return;
        }
        let m = n.mesh;
        if self.seen != self.r.changes {
            self.seen = self.r.changes;
            st.c.refill(m, self.r.mesh_of(&st.s));
        }
        let wet = st.s.wetness(self.r.p.x, self.r.p.z);
        let n = st.c.node(self.node);
        n.mat.sand.x = wet.max(0.35);
        n.at(self.r.p, self.r.q, Vec3::ONE);
    }
    pub fn clear(&mut self, st: &mut Stage) {
        if self.r.on {
            self.r.set(&mut st.s, 0.02);
        }
        self.last = None;
        st.c.node(self.node).visible = false;
    }
}

/// The best place on the line across the beach at `x` to start a ball that will be rolled `run` metres
/// along +x: sand that packs well all the way, and no water on it.
pub fn damp_spot(st: &Stage, x: f32, run: f32) -> Option<Vec3> {
    use foreplay_lattice::ground::Ground;
    let s = &st.s;
    let score = |z: f32| {
        (0..=8)
            .map(|k| x + run * k as f32 / 8.0)
            .map(|x| s.packs(x, z) - 10.0 * s.water_depth(x, z))
            .fold(f32::MAX, f32::min)
    };
    let (z, best) = (0..120)
        .map(|k| 6.0 - k as f32 * 0.1)
        .map(|z| (z, score(z)))
        .fold((0.0, f32::MIN), |a, b| if b.1 > a.1 { b } else { a });
    (best > 0.4).then(|| Vec3::new(x, st.surf(Vec3::new(x, 0.0, z)), z))
}
