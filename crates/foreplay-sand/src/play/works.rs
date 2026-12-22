// SPDX-License-Identifier: MPL-2.0
//! Bigger works: the snow's shovel and its igloo, on the beach. The shovel moves real sand, booked like
//! everything else. The fort's blocks are drawn and keep walkers out, but they are not part of the sand:
//! waves and tools pass them by, as they do the snow's ice.
use super::{env::hidden, stage::*};
use crate::field::RHO_LOOSE;
use crate::render::{Mat, MeshId, NodeId, Paint};
use crate::volume::Mesh;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_lattice::kit::{
    Igloo, Shovel,
    shovel::{Grip, Sound as Did},
};

/// Moisture the fort's blocks are drawn with: damp, freshly cut.
const BLOCK: f32 = 0.45;

/// The big shovel and the sand on it.
#[derive(Debug)]
pub struct Digger {
    pub s: Shovel,
    /// how wet its load is
    pub wet: f32,
    node: NodeId,
    load: NodeId,
    heaps: Vec<MeshId>,
}
/// What the eyes rest on, for a tool: the place, and whether it is built sand.
pub type Rest = Option<(Vec3, bool)>;
/// Where the one with the shovel is, looks and goes.
#[derive(Clone, Copy, Debug)]
pub struct Stance {
    pub eye: Vec3,
    /// straight ahead along the ground
    pub ahead: Vec3,
    /// where the eyes look
    pub aim: Vec3,
    pub vel: Vec3,
    /// within reach to cut, and to lay down
    pub cut: Rest,
    pub lay: Rest,
}
impl Digger {
    pub fn new(st: &mut Stage) -> Digger {
        let mut s = Shovel::new(&mut st.s, RHO_LOOSE);
        let steel = Mat::stuff(-1.0, [0.33, 0.345, 0.36], [0.40, 0.27, 0.15]);
        // both number metal and wood alike
        let m = std::mem::take(&mut s.mesh);
        let node = hidden(st, m, Paint::Sheet, steel);
        let heaps = std::mem::take(&mut s.heaps)
            .into_iter()
            .map(|m| st.c.mesh(m))
            .collect();
        let load = hidden(st, Mesh::default(), Paint::Sand, Mat::sand(0.6, 0.0, 0.0));
        Digger {
            s,
            wet: 0.5,
            node,
            load,
            heaps,
        }
    }
    /// One frame with it in the hands. True if a load was laid down that would not stand.
    pub fn work(
        &mut self,
        st: &mut Stage,
        dt: f32,
        fire: bool,
        lay: bool,
        a: &Stance,
    ) -> (Grip, bool) {
        self.s.out = true;
        if self.s.kg == 0.0 && !self.s.busy() {
            // as wet as the sand it is about to cut
            self.wet = match a.cut {
                Some((_, true)) => 0.5,
                Some((p, _)) => st.s.wet_at(p.x, st.surf(p) - 0.07, p.z),
                None => self.wet,
            };
        }
        st.s.load_wet = Some(self.wet);
        let mut did = vec![];
        let g = self.s.work(
            &mut st.s,
            dt,
            fire,
            lay,
            a.eye,
            a.ahead,
            |d| if d < 2.5 { a.cut } else { a.lay },
            a.aim,
            a.vel,
            &mut did,
        );
        st.s.load_wet = None;
        let mut fell = false;
        for d in did {
            st.hear(match d {
                Did::Cut(a) => Sound::Scoop(a, self.wet),
                Did::Heave(a) => Sound::Whoosh(0.7 * a),
                Did::Lay(a) => {
                    fell = Stage::cohesion(self.wet) < 0.4;
                    Sound::Pat(a)
                }
            });
        }
        (g, fell)
    }
    /// Out of the hands; its load falls off.
    pub fn stow(&mut self, st: &mut Stage) {
        st.s.load_wet = Some(self.wet);
        self.s.stow(&mut st.s);
        st.s.load_wet = None;
    }
    pub fn sync(&mut self, st: &mut Stage) {
        let n = st.c.node(self.node);
        n.visible = self.s.out;
        n.at(self.s.p, self.s.q, Vec3::ONE);
        let n = st.c.node(self.load);
        n.visible = self.s.out && self.s.heap.is_some();
        if let Some(k) = self.s.heap {
            n.mesh = self.heaps[k];
            n.mat.sand.x = self.wet;
            n.at(self.s.load_at(), self.s.q, Vec3::ONE);
        }
    }
}

/// A round fort of sand blocks, laid one by one.
#[derive(Debug)]
pub struct Fort {
    pub g: Option<Igloo>,
    set: NodeId,
    hand: NodeId,
    /// blocks drawn in the wall, block drawn in the hand
    seen: (Option<usize>, Option<usize>),
}
impl Fort {
    pub fn new(st: &mut Stage) -> Fort {
        let mat = Mat::sand(BLOCK, 0.0, 0.4);
        Fort {
            g: None,
            set: hidden(st, Mesh::default(), Paint::Sand, mat),
            hand: hidden(st, Mesh::default(), Paint::Sand, mat),
            seen: (None, None),
        }
    }
    pub fn on(&self) -> bool {
        self.g.as_ref().is_some_and(|g| !g.done())
    }
    /// Is there room at `p`: no water, and the beach near enough level to stand on?
    pub fn fits(st: &Stage, p: Vec3) -> bool {
        let round = |r: f32| {
            (0..12).map(move |i| {
                let (s, c) = (i as f32 * std::f32::consts::TAU / 12.0).sin_cos();
                p + v(s * r, 0.0, c * r)
            })
        };
        let y = st.surf(p);
        round(2.0)
            .chain([p])
            .all(|q| st.depth(q) < 0.01 && (st.surf(q) - y).abs() < 0.45)
    }
    /// Mark it out at `p` with its door towards `door`; an older one that is finished goes.
    pub fn start(&mut self, st: &mut Stage, p: Vec3, door: Vec3) {
        self.g = Some(Igloo::new(&mut st.s, p.x, p.z, door.x.atan2(door.z)));
        self.seen = (None, None);
    }
    /// Its walls keep you out.
    pub fn push(&self, p: &mut Vec3, r: f32) {
        if let Some(g) = &self.g {
            let d = g.push(Vec2::new(p.x, p.z), r);
            (p.x, p.z) = (p.x + d.x, p.z + d.y);
        }
    }
    pub fn drop_held(&mut self) {
        if let Some(g) = &mut self.g {
            g.drop_held();
        }
    }
    pub fn clear(&mut self) {
        self.g = None;
    }
    pub fn sync(&mut self, st: &mut Stage) {
        let Some(g) = &self.g else {
            st.c.node(self.set).visible = false;
            st.c.node(self.hand).visible = false;
            return;
        };
        let n = st.c.node(self.set);
        n.visible = g.placed > 0;
        n.at(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE);
        let m = n.mesh;
        if self.seen.0 != Some(g.placed) {
            self.seen.0 = Some(g.placed);
            st.c.refill(m, &plain(g.seated_mesh()));
        }
        let n = st.c.node(self.hand);
        n.visible = g.held.is_some();
        let Some((p, q)) = g.held else { return };
        n.at(p, q, Vec3::ONE);
        let m = n.mesh;
        if self.seen.1 != Some(g.placed) {
            self.seen.1 = Some(g.placed);
            st.c.refill(m, &plain(g.held_mesh().cloned().unwrap_or_default()));
        }
    }
}
/// The snow marks a block's rounded edges for frost; the sand would read that as shade.
fn plain(mut m: Mesh) -> Mesh {
    for v in m.v.chunks_exact_mut(8) {
        v[6] = 0.0;
    }
    m
}
