//! Sand so wet that it pours. It leaves the hand as one thin thread, stretches as it falls, necks into
//! beads the way syrup does, and every bead that lands sets as a small round lobe on the pile.
use super::{env::hidden, solids::vertex, stage::*};
use crate::render::{Mat, NodeId, Paint};
use crate::volume::Mesh;
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

const RHO: f32 = 1250.0;
const SIDES: u32 = 9;
const CAP: usize = 9000;
/// a stretch of thread is let go this often
const EVERY: f32 = 1.0 / 280.0;

/// Where a thread hangs from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Tip,
    Gap(u8),
}
#[derive(Clone, Copy, Debug)]
struct Bit {
    p: Vec3,
    v: Vec3,
    m: f32,
    age: f32,
    k: f32,
    r: f32,
}
#[derive(Debug)]
struct Thread {
    from: From,
    /// newest first
    bits: Vec<Bit>,
    at: Vec3,
    acc: f32,
    k: f32,
    w: f32,
    on: u8,
}
#[derive(Debug)]
struct Splat {
    p: Vec3,
    kg: f32,
    t: f32,
    full: f32,
}
#[derive(Debug)]
pub struct Slurry {
    threads: Vec<Thread>,
    pile: Vec<Splat>,
    mesh: Mesh,
    node: NodeId,
    off: f32,
    pub landed: f32,
}
impl Slurry {
    pub fn new(st: &mut Stage) -> Slurry {
        let node = hidden(st, Mesh::default(), Paint::Sand, Mat::sand(0.975, 0.0, 1.0));
        Slurry {
            threads: vec![],
            pile: vec![],
            mesh: Mesh::default(),
            node,
            off: 0.0,
            landed: 0.0,
        }
    }
    pub fn clear(&mut self, st: &mut Stage) {
        self.threads.clear();
        self.pile.clear();
        st.c.node(self.node).visible = false;
    }
    /// Keep a thread running from `p` for this frame: kilograms a second, leaving speed. Returns the
    /// kilograms let go.
    pub fn feed(
        &mut self,
        st: &mut Stage,
        from: From,
        p: Vec3,
        d: Vec3,
        rate: f32,
        dt: f32,
    ) -> f32 {
        let i = match self.threads.iter().position(|h| h.from == from && h.on > 0) {
            Some(i) => i,
            None => {
                self.threads.push(Thread {
                    from,
                    bits: vec![],
                    at: p,
                    acc: 0.0,
                    k: st.r() * 9.0,
                    w: st.r() * 6.0,
                    on: 0,
                });
                self.threads.len() - 1
            }
        };
        let h = &mut self.threads[i];
        h.on = 2;
        h.acc += dt;
        let (last, mut kg) = (h.at, 0.0);
        for _ in 0..(h.acc / EVERY) as u32 {
            h.acc -= EVERY;
            let back = h.acc;
            let u = sat(1.0 - back / dt.max(1e-4));
            h.w += 0.07;
            let m = rate * EVERY * (1.0 + 0.5 * h.w.sin() * (h.w * 0.37).sin());
            h.k += 0.086 + 0.034 * st.r();
            let b = Bit {
                p: last.lerp(p, u) + d * back - Vec3::Y * 4.905 * back * back,
                v: d - Vec3::Y * 9.81 * back,
                m,
                age: back,
                k: h.k,
                r: 0.0,
            };
            h.bits.insert(0, b);
            kg += m;
        }
        h.at = p;
        kg
    }
    pub fn step(&mut self, st: &mut Stage, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        self.off -= dt * 1.1;
        if self.off < -3.0 {
            self.off += 3.0;
        }
        for h in &mut self.threads {
            h.on = h.on.saturating_sub(1);
            let pile = &mut self.pile;
            h.bits.retain_mut(|n| {
                let a = n.p;
                n.age += dt;
                n.p += n.v * dt - Vec3::Y * 4.905 * dt * dt;
                n.v.y -= 9.81 * dt;
                let (d, len) = (n.p - a, a.distance(n.p));
                if len < 1e-6 {
                    return true;
                }
                if let Some(s) = st.ray(a + Vec3::Y * 0.002, d / len, len + 0.004) {
                    land(st, pile, a + d / len * s.t, n.m);
                    return false;
                }
                if n.age > 2.0 {
                    st.s.settle_kg(n.p.x, n.p.z, n.m, 1.0);
                    return false;
                }
                true
            });
        }
        self.threads.retain(|h| h.on > 0 || !h.bits.is_empty());
        // a splat gathers what lands on one spot, then sets as a lobe
        let mut i = self.pile.len();
        while i > 0 {
            i -= 1;
            let s = &mut self.pile[i];
            s.t += dt;
            if s.kg > s.full || s.t > 0.14 {
                st.s.splat(s.p.x, s.p.y + 0.012, s.p.z, s.kg);
                self.landed += s.kg;
                if st.r() < 0.5 {
                    st.hear(Sound::Drip);
                }
                self.pile.swap_remove(i);
            }
        }
        self.draw(st);
    }
    fn draw(&mut self, st: &mut Stage) {
        let m = &mut self.mesh;
        m.v.clear();
        m.i.clear();
        let o = Vec3::Y * self.off;
        for h in &mut self.threads {
            thicken(h);
            let n = &h.bits;
            for i in 0..n.len() {
                if m.v.len() / 8 + SIDES as usize + 2 > CAP {
                    break;
                }
                let (q, a, b) = (&n[i], &n[i.max(1) - 1], &n[(i + 1).min(n.len() - 1)]);
                let t = (b.p - a.p).normalize_or(-Vec3::Y);
                let x = t.cross(Vec3::X).normalize_or(Vec3::Z);
                let z = t.cross(x);
                let slope = ((b.r - a.r) / b.p.distance(a.p).max(1e-4)).clamp(-2.0, 2.0);
                let end = i + 1 == n.len() || i == 0 && h.on == 0;
                let r = if end { q.r * 0.3 } else { q.r.max(0.00005) };
                let from = (m.v.len() / 8) as u32;
                for k in 0..SIDES {
                    let (s, c) = (k as f32 / SIDES as f32 * TAU).sin_cos();
                    let d = x * c + z * s;
                    let nrm = (d - t * slope).normalize_or(d);
                    vertex(m, q.p + d * r - o, nrm, [-0.2, 1.0]);
                }
                if i > 0 && (q.r > 2e-5 || a.r > 2e-5) {
                    for k in 0..SIDES {
                        let j = (k + 1) % SIDES;
                        let (p0, p1) = (from - SIDES, from);
                        m.i.extend([p0 + k, p0 + j, p1 + k, p0 + j, p1 + j, p1 + k]);
                    }
                }
            }
        }
        let some = !m.i.is_empty();
        let node = st.c.node(self.node);
        node.visible = some;
        node.at(o, Quat::IDENTITY, Vec3::ONE);
        let id = node.mesh;
        if some {
            st.c.refill(id, m);
        }
    }
}
fn land(st: &mut Stage, pile: &mut Vec<Splat>, p: Vec3, kg: f32) {
    if st.depth(p) > 0.015 {
        st.s.settle_kg(p.x, p.z, kg, 1.0);
        return;
    }
    match pile.iter_mut().find(|s| s.p.distance_squared(p) < 1.6e-4) {
        Some(s) => s.kg += kg,
        None => {
            let full = 0.0010 + 0.0030 * st.r().powi(2);
            pile.push(Splat {
                p,
                kg,
                t: 0.0,
                full,
            });
        }
    }
}
/// Thickness from what each stretch still holds; the surface pulls the thin places thinner until they part.
fn thicken(h: &mut Thread) {
    let n = &mut h.bits;
    let last = n.len().saturating_sub(1);
    for i in 0..n.len() {
        let (a, b) = (n[i.max(1) - 1].p, n[(i + 1).min(last)].p);
        let gaps = (i > 0) as u32 + (i < last) as u32;
        let len = (a.distance(b) / gaps.max(1) as f32).max(0.0009);
        let r = (n[i].m / (RHO * PI * len)).sqrt();
        let g = ss(0.03, 0.17, n[i].age);
        let c = (n[i].k * 6.283).cos();
        let bead = 1.32 * ((c + 0.90) / 1.9).max(0.0).sqrt();
        n[i].r = r * lerp(1.0, bead, g);
    }
    for _ in 0..2 {
        let mut l = n.first().map_or(0.0, |b| b.r);
        for i in 1..last.max(1) {
            let c = n[i].r;
            if c > 0.0 {
                n[i].r = (l + 2.0 * c + n[i + 1].r) / 4.0;
            }
            l = c;
        }
    }
    if h.on > 0 {
        for (i, b) in n.iter_mut().take(5).enumerate() {
            b.r *= 1.3 - i as f32 * 0.06;
        }
    }
}
