//! Handfuls in flight and what they do where they land: a plop in the water, a splat on wet sand, a hole
//! in a wall.
use super::{env::Env, stage::*};
use crate::render::{Mat, NodeId, Paint};
use crate::volume::Mesh;
use bevy_math::{Quat, Vec3};
use std::f32::consts::PI;

/// A handful that has just left the hand.
#[derive(Clone, Debug)]
pub struct Loose {
    pub mesh: Mesh,
    pub r: f32,
    pub kg: f32,
    pub wet: f32,
    pub q: Quat,
}
#[derive(Debug)]
struct Flying {
    p: Vec3,
    v: Vec3,
    w: Vec3,
    q: Quat,
    r: f32,
    kg: f32,
    wet: f32,
    t: f32,
    swam: bool,
    node: NodeId,
}
#[derive(Clone, Copy, PartialEq)]
enum What {
    Ground,
    Built,
    Hard,
}
#[derive(Debug, Default)]
pub struct Balls {
    list: Vec<Flying>,
}
impl Balls {
    pub fn clear(&mut self, st: &mut Stage) {
        for b in self.list.drain(..) {
            st.c.remove(b.node, true);
        }
    }
    /// Kilograms in the air.
    pub fn kg(&self) -> f32 {
        self.list.iter().map(|b| b.kg).sum()
    }
    pub fn throw(&mut self, st: &mut Stage, p: Vec3, d: Vec3, o: Loose) {
        let node = st.c.thing(o.mesh, Paint::Sand, Mat::sand(o.wet, 0.0, 0.0));
        st.c.node(node).at(p, o.q, Vec3::ONE);
        let w = st.r3() * v(10.0, 6.0, 10.0);
        self.list.push(Flying {
            p,
            v: d,
            w,
            q: o.q,
            r: o.r,
            kg: o.kg.max(1e-4),
            wet: o.wet,
            t: 0.0,
            swam: false,
            node,
        });
    }
    pub fn step(&mut self, st: &mut Stage, env: &Env, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let mut i = self.list.len();
        while i > 0 {
            i -= 1;
            let b = &mut self.list[i];
            let (a, sp) = (b.p, b.v.length());
            b.t += dt;
            b.v.y -= 9.81 * dt;
            b.v /= 1.0 + 0.5 * 1.2 * 0.47 * PI * b.r * b.r / b.kg * sp * dt;
            let n = b.p + b.v * dt;
            if st.r() < dt * 30.0 * (1.3 - Stage::cohesion(b.wet)) {
                let k = (b.kg * 0.01).min(0.003);
                b.kg -= k;
                let (d, r) = (b.v * 0.7 + st.r3(), 0.001 + st.r() * 0.0016);
                st.grain(b.p, d, r, k, b.wet, 5.0, 0);
            }
            let len = (n - a).length().max(1e-6);
            let d = (n - a) / len;
            let mut hit = st.ray(a, d, len + b.r * 0.5).map(|h| {
                let k = if h.built { What::Built } else { What::Ground };
                (h.t, h.p, h.n, k)
            });
            if let Some((t, p, n)) = env.hit(a, n, b.r)
                && hit.is_none_or(|h| t * len < h.0)
            {
                hit = Some((t * len, p, n, What::Hard));
            }
            let wd = st.depth(n);
            if !b.swam && wd > 0.03 && n.y < st.surf(n) + wd {
                b.swam = true;
                let y = st.surf(n) + wd;
                let e = (b.kg * sp * 0.12).clamp(0.2, 1.6);
                let up = v(b.v.x * 0.12, 1.6 * e, b.v.z * 0.12);
                st.splash(v(n.x, y, n.z), up, 0.05, 1.2 * e, (60.0 * e) as u32, 6);
                st.s.sea_stir(n.x, n.z, 0.2, b.v.x * 0.4, b.v.z * 0.4, 0.8);
                st.hear(Sound::Plop(e));
                b.v *= 0.3;
            }
            if hit.is_some() || b.t > 8.0 {
                let b = self.list.swap_remove(i);
                st.c.remove(b.node, true);
                match hit {
                    Some((_, p, n, k)) => b.land(st, p, n, k),
                    None => st.spill(b.p, b.kg, b.r, 0.5, b.wet),
                }
                continue;
            }
            b.p = n;
            b.q = (b.q * xyz(b.w.x * dt, b.w.y * dt, b.w.z * dt)).normalize();
            st.c.node(b.node).at(b.p, b.q, Vec3::ONE);
        }
    }
}
impl Flying {
    fn land(&self, st: &mut Stage, p: Vec3, n: Vec3, k: What) {
        let (d, sp) = (self.v, self.v.length());
        let o = p + n * self.r * 0.7;
        let r = (d - n * d.dot(n) * 1.2) * 0.30;
        let (kg, wet) = (self.kg, self.wet);
        let loud = sat(sp / 12.0) * (kg * 3.0).clamp(0.3, 1.2);
        st.hear(Sound::Splat(loud, wet));
        match k {
            What::Ground => {
                st.s.apply_contact(&foreplay_ground::GroundContact {
                    flat: 0.4,
                    ..foreplay_ground::GroundContact::paw(
                        [p.x, p.z],
                        0.0,
                        self.r * 1.5,
                        (0.3 + sp * 0.03) * 80.0,
                    )
                });
                let stays = kg * (0.75 * sat(Stage::cohesion(wet)) - sp * 0.02).clamp(0.1, 0.7);
                let (w, yaw) = (self.r * 0.75, st.r() * 6.0);
                st.s.deposit(p.x, p.z, stays, w, w, yaw, wet, 0.7, 0.9);
                let up = r + Vec3::Y * 0.5;
                st.burst(o, up, kg - stays, self.r, 0.7 + sp * 0.10, wet, n);
            }
            What::Built => {
                let (q, big) = (
                    p - n * 0.02,
                    (0.045 + 0.010 * sp * kg.sqrt()).clamp(0.05, 0.16),
                );
                st.s.world_blast(q.x, q.y, q.z, big, d.x, d.y, d.z, n.x, n.y, n.z);
                st.burst(o, r, kg, self.r, 0.8 + sp * 0.08, wet, n);
            }
            What::Hard => st.burst(o, r, kg, self.r, 0.8 + sp * 0.12, wet, n),
        }
    }
}
