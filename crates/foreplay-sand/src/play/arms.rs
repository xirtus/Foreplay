//! First-person arms. The left hand really digs: its capsules push the material-point sand, the palm
//! collects what it catches at the moisture it had, and that handful is pressed into the ball while both
//! are one field.
use super::{
    balls::Loose,
    env::hidden,
    glove::{self, Hand, SKIN},
    slurry::{From, Slurry},
    stage::*,
    tools::{Hold, Reach},
};
use crate::render::{Mat, MeshId, Node, NodeId, Paint};
use crate::volume::Mesh;
use bevy_math::{Quat, Vec3};
use std::f32::consts::PI;

const RHO: f32 = 1550.0;
/// the core's balls: the one held, the handful in the left palm, then eight ready shapes
const HELD: usize = 0;
const SCOOP: usize = 1;
const READY: usize = 5;
const FINE: f32 = 0.0042;
/// kilograms of the ready shapes
const MADE: f32 = 0.22;
fn radius(kg: f32) -> f32 {
    (kg / RHO / 4.19).cbrt()
}

#[derive(Clone, Copy, Debug)]
struct Pose {
    p: Vec3,
    f: Vec3,
    g: Vec3,
    d: f32,
}
impl Pose {
    const START: Pose = Pose {
        p: Vec3::new(0.0, -0.6, -0.2),
        f: Vec3::Y,
        g: Vec3::NEG_Z,
        d: 0.0,
    };
    fn set(&mut self, p: Vec3, f: Vec3, g: Vec3) {
        (self.p, self.f, self.g) = (p, f, g);
    }
    fn follow(&mut self, t: &Pose, a: f32) {
        self.p = self.p.lerp(t.p, a);
        self.f = self.f.lerp(t.f, a).normalize_or(t.f);
        self.g = self.g.lerp(t.g, a).normalize_or(t.g);
    }
}
/// The handful in the left palm.
#[derive(Clone, Copy, Debug)]
struct Lump {
    k: usize,
    a: f32,
    r: Vec3,
    wet: f32,
    squash: f32,
    met: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct Scoop {
    pub at: Vec3,
    pub n: Vec3,
    pub wall: bool,
    pub want: f32,
    pub secs: f32,
    pub pats: u32,
    pub pat_secs: f32,
    pub deep: f32,
    pub(super) t: f32,
    pub(super) kg: f32,
    pub(super) wet: f32,
    pub(super) on: bool,
    pub(super) lift: bool,
    /// which box of flowing sand it digs in
    pub(super) b: usize,
}
impl Scoop {
    pub fn new(at: Vec3, n: Vec3, want: f32) -> Scoop {
        Scoop {
            at,
            n,
            wall: false,
            want,
            secs: 0.62,
            pats: 2,
            pat_secs: 0.17,
            deep: 0.062,
            t: 0.0,
            kg: 0.0,
            wet: 0.0,
            on: false,
            lift: false,
            b: 0,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Act {
    Scoop(Scoop),
    Pat {
        t: f32,
        secs: f32,
        n: u32,
        done: u32,
    },
    Wind {
        t: f32,
    },
    Throw {
        t: f32,
        secs: f32,
        aim: Vec3,
        speed: f32,
        gone: bool,
    },
}
#[derive(Clone, Copy, PartialEq)]
enum Grip {
    Open,
    Ball,
    Lump,
}
/// What the rest of the body asks of the arms in this frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ask {
    pub moving: f32,
    pub hold: Option<Hold>,
    /// the arm comes in from the side and leaves the view free
    pub side: bool,
}
#[derive(Debug)]
pub struct Thrown {
    pub p: Vec3,
    pub aim: Vec3,
    pub speed: f32,
    pub loose: Loose,
}

#[derive(Debug)]
pub struct Arms {
    pub right: Hand,
    pub left: Hand,
    pub slurry: Slurry,
    /// where the eye is and how it is turned
    pub eye: (Vec3, Quat),
    skins: [NodeId; 2],
    sleeves: [NodeId; 2],
    ball: NodeId,
    hand: NodeId,
    ready: [MeshId; 8],
    aims: [Pose; 2],
    now: [Pose; 2],
    pub ball_p: Vec3,
    pub ball_q: Quat,
    spin: Vec3,
    off: Vec3,
    pub r: f32,
    pub kg: f32,
    pub wet: f32,
    lump: Option<Lump>,
    pub act: Option<Act>,
    pub thrown: Option<Thrown>,
    pub rate: f32,
    pub charge: f32,
    pub bob: f32,
    t: f32,
    shown: bool,
    owed: f32,
    leak: f32,
    dripping: bool,
    sheen: f32,
    side: f32,
    settled: f32,
    oozed: u32,
    touched: bool,
    tick: u32,
}
impl Arms {
    pub fn new(st: &mut Stage, hands: [MeshId; 2]) -> Arms {
        let ready = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| ready(st, k));
        let mut skin = |i: usize| {
            let mut mat = Mat::stuff(0.0, [0.60, 0.335, 0.215], [0.60, 0.335, 0.215]);
            mat.tint.z = (i * glove::BONES) as f32;
            st.c.add(Node::new(hands[i], Paint::Skin, mat))
        };
        let skins = [skin(0), skin(1)];
        let arm = glove::forearm(&mut st.s);
        let arm = st.c.mesh(arm);
        let bare = Mat::stuff(5.0, [0.6, 0.3, 0.2], [0.6, 0.3, 0.2]);
        let sleeves = [0; 2].map(|_| st.c.add(Node::new(arm, Paint::Stuff, bare)));
        let mut sand = || hidden(st, Mesh::default(), Paint::Sand, Mat::sand(0.6, 0.0, 0.0));
        let (ball, hand) = (sand(), sand());
        Arms {
            right: Hand::new(1.0),
            left: Hand::new(-1.0),
            slurry: Slurry::new(st),
            eye: (Vec3::ZERO, Quat::IDENTITY),
            skins,
            sleeves,
            ball,
            hand,
            ready,
            aims: [Pose::START; 2],
            now: [Pose::START; 2],
            ball_p: Vec3::ZERO,
            ball_q: Quat::IDENTITY,
            spin: Vec3::ZERO,
            off: Vec3::ZERO,
            r: 0.0,
            kg: 0.0,
            wet: 0.6,
            lump: None,
            act: None,
            thrown: None,
            rate: 1.0,
            charge: 0.0,
            bob: 0.0,
            t: 0.0,
            shown: true,
            owed: 0.0,
            leak: 0.0,
            dripping: false,
            sheen: 0.0,
            side: 0.0,
            settled: 0.0,
            oozed: 0,
            touched: false,
            tick: 0,
        }
    }
    /// The hands with what they hold, and the forearms, which another body may bring itself.
    pub fn show(&mut self, st: &mut Stage, on: bool, sleeves: bool) {
        self.shown = on;
        for n in self.skins {
            st.c.node(n).visible = on;
        }
        for n in self.sleeves {
            st.c.node(n).visible = on && sleeves;
        }
        st.c.node(self.ball).visible = on && self.r > 0.0;
        st.c.node(self.hand).visible = on && self.lump.is_some();
    }
    pub fn busy(&self) -> bool {
        self.act.is_some()
    }
    pub fn has(&self) -> bool {
        self.r > 0.012
    }
    /// What holds the ball together, in kPa.
    pub fn firm(&self) -> f32 {
        Stage::cohesion(self.wet)
    }
    pub fn scooping(&self) -> Option<(f32, bool)> {
        match &self.act {
            Some(Act::Scoop(s)) => Some((s.t / s.secs, s.wall)),
            _ => None,
        }
    }
    /// The middle of what the hands hold, or of the left palm.
    pub fn middle(&self) -> Vec3 {
        match self.lump {
            _ if self.has() => self.ball_p,
            Some(l) => self.lump_at(&l),
            None => self.left.palm(0.03, 0.075),
        }
    }
    pub fn drop(&mut self, st: &mut Stage) {
        self.owed = 0.0;
        st.s.ball_clear(HELD, FINE);
        st.s.ball_clear(SCOOP, 0.0036);
        (self.r, self.kg) = (0.0, 0.0);
        st.c.node(self.ball).visible = false;
        st.c.node(self.hand).visible = false;
        (self.lump, self.act) = (None, None);
    }
    /// Put a ready handful into the right hand, for a scene.
    pub fn give(&mut self, st: &mut Stage, kg: f32, wet: f32) {
        self.drop(st);
        st.s.ball_clear(HELD, 0.0052);
        let seed = st.r() * 50.0;
        st.blob(
            Vec3::ZERO,
            v(0.046, 0.040, 0.043),
            Quat::IDENTITY,
            0.4,
            0.0,
            seed,
        );
        st.s.ball_add(HELD, 0.01, kg);
        self.set_wet(st, wet);
        (self.r, self.kg) = (st.s.balls[HELD].r, st.s.balls[HELD].mass);
        self.mesh_ball(st);
    }
    /// Take the ball out of the hand: its kilograms.
    pub fn take(&mut self, st: &mut Stage) -> f32 {
        st.s.ball_take(HELD)
    }

    // ---- what they can be told to do ----
    pub fn scoop(&mut self, o: Scoop) -> bool {
        if self.act.is_some() {
            return false;
        }
        let wet = if o.wall { 0.5 } else { 0.0 };
        self.act = Some(Act::Scoop(Scoop { wet, ..o }));
        true
    }
    pub fn pat(&mut self, n: u32, secs: f32) {
        if self.act.is_none() && self.has() {
            self.act = Some(Act::Pat {
                t: 0.0,
                secs,
                n,
                done: 0,
            });
        }
    }
    pub fn windup(&mut self) {
        if self.act.is_none() && self.has() {
            self.act = Some(Act::Wind { t: 0.0 });
        }
    }
    pub fn release(&mut self, aim: Vec3, speed: f32) {
        if self.has() {
            self.act = Some(Act::Throw {
                t: 0.0,
                secs: 0.30 / self.rate,
                aim,
                speed,
                gone: false,
            });
        }
    }

    // ---- the handful and the ball ----
    fn world(&self, p: Vec3) -> Vec3 {
        self.eye.0 + self.eye.1 * p
    }
    fn local(&self, p: Vec3) -> Vec3 {
        self.eye.1.inverse() * (p - self.eye.0)
    }
    fn local_dir(&self, d: Vec3) -> Vec3 {
        self.eye.1.inverse() * d
    }
    /// The handful at its present mass, cupped in the left palm: one of eight ready shapes, grown to size.
    fn set_handful(&mut self, st: &mut Stage, kg: f32, wet: f32) {
        if kg <= 0.0004 {
            return;
        }
        let a = radius(kg);
        let fresh = self.lump.is_none();
        let k = (st.r() * 8.0) as usize % 8;
        let l = self.lump.get_or_insert(Lump {
            k,
            a: radius(MADE),
            r: Vec3::ZERO,
            wet,
            squash: 1.0,
            met: false,
        });
        l.r = v(a * 1.22, a * 1.12, a * 0.80);
        l.wet = wet;
        if fresh {
            st.s.ball_copy(SCOOP, READY + l.k);
        }
        st.s.ball_scale(SCOOP, a / l.a);
        l.a = a;
        st.s.ball_take(SCOOP);
        st.s.ball_mass(SCOOP, kg);
        let n = st.c.node(self.hand);
        n.mesh = self.ready[l.k];
        n.mat.sand.x = wet;
        n.visible = self.shown;
    }
    fn lump_at(&self, l: &Lump) -> Vec3 {
        self.left.palm(SKIN + l.r.z * 0.72, 0.078)
    }
    fn mesh_ball(&mut self, st: &mut Stage) {
        if st.s.ball_mesh(HELD, 0.0) > 0 {
            let m = st.c.node(self.ball).mesh;
            st.show_ball(HELD, m);
        }
    }
    /// The handful's own field merged into the ball's: shown only when `kg` is below 0, for good otherwise.
    fn join(&self, st: &mut Stage, l: &Lump, k: f32, kg: f32) {
        let s = l.squash;
        st.s.ball_join(HELD, SCOOP, s, 1.0 / (s * s), k, kg);
    }
    /// Say where the handful lies, as the ball sees it.
    fn join_blob(&self, st: &mut Stage, l: &Lump) -> Vec3 {
        let iq = self.ball_q.inverse();
        let p = iq * (self.lump_at(l) - self.ball_p);
        let s = l.squash;
        let r = v(l.r.x * s, l.r.y * s, l.r.z / (s * s));
        st.blob(p, r, iq * self.left.q, 0.95, 0.30, 1.0);
        p
    }
    /// The handful is part of the ball from here on.
    fn fuse(&mut self, st: &mut Stage) {
        let Some(l) = self.lump.take() else { return };
        self.join_blob(st, &l);
        let kg = st.s.ball_take(SCOOP);
        let wet = (self.wet * self.kg + l.wet * kg) / (self.kg + kg).max(1e-6);
        self.set_wet(st, wet);
        self.join(st, &l, 0.016, kg);
        st.c.node(self.hand).visible = false;
        self.kg = st.s.balls[HELD].mass;
        self.fit(st);
        self.mesh_ball(st);
        self.crumbs(st, 0.0025, 14, 0.5);
    }
    fn set_wet(&mut self, st: &mut Stage, w: f32) {
        self.wet = w;
        st.c.node(self.ball).mat.sand.x = w;
    }
    /// Dry sand runs out between the fingers; drowned sand drips and sags.
    fn drain(&mut self, st: &mut Stage, dt: f32) {
        if !self.has() || dt <= 0.0 {
            return;
        }
        let dry = 1.0 - ss(0.02, 0.07, self.wet);
        let sop = ss(0.84, 0.97, self.wet);
        let p = self.ball_p;
        self.leak += dt;
        if sop > 0.02 && !self.dripping {
            // it hangs through the gaps between the fingers and lets go in threads
            for k in 0..3u8 {
                let (t, kf) = (self.t, k as f32);
                let on =
                    0.35 + (t * (1.1 + kf * 0.37) + kf * 2.3).sin() + 0.35 * (t * 3.7 + kf).sin();
                if on < 0.05 {
                    continue;
                }
                let f = &self.right.pt;
                let i = k as usize;
                let q = if k < 2 {
                    f[i * 2 + 1][1].lerp(f[(i * 2 + 2).min(4)][1], 0.5)
                } else {
                    self.right.palm(0.012, 0.018)
                };
                let q = q.lerp(p, 0.22) - Vec3::Y * 0.012;
                let d = v((st.r() - 0.5) * 0.02, -0.10, (st.r() - 0.5) * 0.02);
                let rate = sop * 0.030 * on.min(1.0);
                let kg = self.slurry.feed(st, From::Gap(k), q, d, rate, dt);
                self.owe(st, kg);
            }
        }
        if self.leak < 0.07 {
            return;
        }
        let t = std::mem::take(&mut self.leak);
        if self.kg < 0.035 && dry < 0.1 {
            let m = st.s.ball_take(HELD);
            if m > 0.0 {
                st.s.splat(p.x, p.y, p.z, m);
            }
            self.drop(st);
            return;
        }
        if dry < 0.02 {
            return;
        }
        let kg = self.kg.min(self.kg.max(0.06) * dry * 0.55 * t);
        const N: u32 = 26;
        for _ in 0..N {
            let (a, q) = (st.r() * 6.283, self.r * (0.35 + 0.5 * st.r()));
            let at = p + v(a.cos() * q, -self.r * 0.7, a.sin() * q);
            let d = v((st.r() - 0.5) * 0.1, -0.1, (st.r() - 0.5) * 0.1);
            let r = 0.0008 + st.r() * 0.0012;
            st.grain(at, d, r, kg / N as f32, self.wet, 5.0, 0);
        }
        self.shrink(st, kg);
        if self.kg < 0.05 {
            let m = st.s.ball_take(HELD);
            if m > 0.0 {
                let d = -Vec3::Y * 0.1;
                st.burst(p, d, m, self.r, 0.15, self.wet, -Vec3::Y);
            }
            self.drop(st);
        }
    }
    fn shrink(&mut self, st: &mut Stage, kg: f32) {
        st.s.ball_mass(HELD, -kg);
        let k = ((self.kg - kg).max(1e-6) / self.kg).cbrt();
        self.kg -= kg;
        st.s.ball_scale(HELD, k);
        self.r = st.s.balls[HELD].r;
        self.mesh_ball(st);
    }
    /// Sand that has run out of the handful comes off its size a little at a time.
    fn owe(&mut self, st: &mut Stage, kg: f32) {
        self.owed += kg;
        if self.owed >= 0.006 && self.has() {
            let m = self.owed.min(self.kg * 0.5);
            self.owed -= m;
            self.shrink(st, m);
        }
    }
    fn fit(&mut self, st: &mut Stage) {
        let b = &st.s.balls[HELD];
        if b.r > b.half() * 0.52 {
            let vox = b.vox * 1.25;
            st.s.ball_vox(HELD, vox);
        }
        let c = g3(st.s.ball_recenter(HELD));
        self.off += self.ball_q * c;
        self.r = st.s.balls[HELD].r;
    }
    fn crumbs(&mut self, st: &mut Stage, kg: f32, n: u32, speed: f32) {
        if self.wet > 0.7 || st.s.balls[HELD].mass < kg * 4.0 {
            return;
        }
        st.s.ball_mass(HELD, -kg);
        for _ in 0..n {
            let d = (st.r3() - Vec3::Y * 0.1).normalize_or(Vec3::Y);
            let up = d * speed + Vec3::Y * 0.2;
            let r = 0.0008 + st.r() * 0.0022;
            let at = self.ball_p + d * self.r;
            st.grain(at, up, r, kg / n as f32, self.wet, 4.0, 0);
        }
        self.kg = (self.kg - kg).max(0.0);
    }
    /// Pressed, full sand gives up its water: it runs out between the fingers and what is left turns pale,
    /// matt and hard.
    fn wring(&mut self, st: &mut Stage) {
        if self.wet < 0.60 {
            return;
        }
        let d = (self.wet - 0.52) * 0.40;
        for _ in 0..(14.0 + d * 420.0) as u32 {
            let (s, c) = (st.r() * 6.283).sin_cos();
            let r = self.r * (0.75 + 0.3 * st.r());
            let at = self.ball_p + v(c * r, -self.r * (0.1 + 0.7 * st.r()), s * r);
            let out = v(c * 0.25 * st.r(), 0.05 - 0.25 * st.r(), s * 0.25 * st.r());
            let size = 0.0006 + 0.0014 * st.r().powi(2);
            st.grain(at, out, size, 0.0, 1.0, 3.0, 1);
        }
        st.hear(Sound::Drip);
        let w = self.wet - d;
        self.set_wet(st, w);
    }
    /// Both palms press: bumps under each go in, the rest rounds off.
    fn squeeze(&mut self, st: &mut Stage, amount: f32) {
        self.wring(st);
        let iq = self.ball_q.inverse();
        for h in [&self.left, &self.right] {
            let n = (iq * (h.palm(SKIN, 0.075) - self.ball_p)).normalize_or(Vec3::Y);
            st.s.ball_pat(HELD, n.x, n.y, n.z, amount, 0.35);
        }
        self.fit(st);
        self.mesh_ball(st);
        st.hear(Sound::Pat(0.8));
        self.crumbs(st, 0.0012, 7, 0.35);
        self.spin = st.r3() * v(6.0, 8.0, 6.0);
        self.cake_up(0.02, self.wet);
    }
    /// The last press leaves the fingers' own marks.
    fn grooves(&mut self, st: &mut Stage) {
        if !self.has() || !(0.08..=0.9).contains(&self.wet) {
            return;
        }
        let iq = self.ball_q.inverse();
        let inside = |p: Vec3| {
            let l = iq * (p - self.ball_p);
            l.normalize_or(Vec3::Y) * (l.length() - 0.0045).max(0.004)
        };
        for h in [&self.left, &self.right] {
            for (k, f) in h.pt.iter().enumerate() {
                for j in 1..3 {
                    let (a, b) = (inside(f[j]), inside(f[j + 1]));
                    if a.length().max(b.length()) <= self.r + 0.016 {
                        let r = if k == 4 { 0.0088 } else { 0.0074 };
                        st.s.ball_grip(HELD, a.x, a.y, a.z, b.x, b.y, b.z, r);
                    }
                }
            }
        }
        self.r = st.s.balls[HELD].r;
        self.mesh_ball(st);
    }
    /// Soaked sand bulges out between the fingers that carry it.
    fn ooze(&mut self, st: &mut Stage, i: u32) {
        if self.wet < 0.8 {
            return;
        }
        let f = &self.right.pt;
        let (k, j) = ((i >> 1) as usize, 1 + (i & 1) as usize);
        let (a, b) = if k < 3 {
            (f[k][j], f[k + 1][j])
        } else {
            (f[4][2], f[0][1])
        };
        let mut q = (a.lerp(b, 0.5) - self.ball_p) * if j == 1 { 0.78 } else { 0.66 };
        q.y /= 0.8;
        let r = 0.0130 + 0.006 * st.r();
        let seed = (k * 5 + j) as f32 + self.t;
        st.blob(q, v(r, r * 1.1, r), Quat::IDENTITY, 0.3, 0.0, seed);
        st.s.ball_add(HELD, 0.024, 0.0);
        self.r = st.s.balls[HELD].r;
        self.mesh_ball(st);
    }
    pub fn cake_up(&mut self, a: f32, wet: f32) {
        let a = a * (0.35 + 0.9 * ss(0.05, 0.3, wet));
        for h in [&mut self.left, &mut self.right] {
            h.cake[0] = (h.cake[0] + a).min(0.70);
        }
    }
    pub fn dirty(&mut self, cake: f32) {
        self.left.cake[0] = cake;
        self.right.cake[0] = cake;
    }
    /// How the ball sags when it is full of water.
    fn sag(&self) -> f32 {
        if self.has() {
            ss(0.80, 0.97, self.wet)
        } else {
            0.0
        }
    }

    pub fn update(&mut self, st: &mut Stage, dt: f32, o: &Ask) {
        self.t += dt;
        let u = self.t;
        let sway = v(
            (u * 1.3).sin() * 0.003 + self.bob.cos() * 0.008 * o.moving,
            (u * 1.9).sin() * 0.004 + (self.bob * 2.0).sin() * 0.010 * o.moving,
            0.0,
        );
        let mut rate = 16.0;
        let r = self.r.max(0.03);
        let full = self.has() as u32 as f32;
        let [mut t, mut k] = self.aims;
        // resting: ball on the upturned right palm, left hand loose
        t.set(
            v(0.135 - 0.01 * full, -0.150 - 0.3 * r, -0.40) + sway,
            v(-0.38, 0.90, 0.16),
            v(-0.30, 0.10, -0.95),
        );
        k.set(
            v(-0.185, -0.215, -0.37) + sway,
            v(0.55, 0.35, -0.20),
            v(0.30, 0.45, -0.84),
        );
        (t.d, k.d) = (0.0, 0.0);
        let mut curl_l = [0.30, 0.34, 0.38, 0.44, 0.22];
        let mut free_r = (!self.has()).then_some([0.35, 0.40, 0.44, 0.5, 0.25]);
        let mut grip = Grip::Open;
        (self.right.thumb, self.left.thumb) = (0.35, 0.3);
        (self.right.spread, self.left.spread) = (0.25, 0.1);
        let acting = self.act.is_some();
        match self.act.take() {
            None => {}
            Some(Act::Scoop(mut a)) => {
                a.t += dt * self.rate;
                let done = self.do_scoop(st, &mut a, [&mut t, &mut k], r, |c, q, g| {
                    if let Some(c) = c {
                        curl_l = c;
                    }
                    rate = q;
                    grip = g;
                });
                if self.act.is_none() && !done {
                    self.act = Some(Act::Scoop(a));
                }
            }
            Some(Act::Pat {
                t: at,
                secs,
                n,
                mut done,
            }) => {
                let at = at + dt * self.rate;
                let q = at / secs;
                let press = ((q.fract() * 1.5).min(1.0) * PI).sin();
                cup(&mut t, &mut k, r, press);
                grip = Grip::Ball;
                if (q + 0.62) as u32 > done {
                    done += 1;
                    if done <= n {
                        self.squeeze(st, 0.55);
                    }
                }
                if q >= n as f32 {
                    self.grooves(st);
                } else {
                    self.act = Some(Act::Pat {
                        t: at,
                        secs,
                        n,
                        done,
                    });
                }
                rate = 26.0;
            }
            Some(Act::Wind { t: at }) => {
                let c = sat((at + dt) / 0.55);
                self.charge = c;
                t.set(
                    v(0.26, -0.02 + 0.05 * c, -0.20 + 0.13 * c),
                    v(-0.35, 0.15, -0.92),
                    v(-0.25, 0.95, 0.2),
                );
                k.set(
                    v(-0.16, -0.13, -0.46),
                    v(0.2, -0.55, -0.75),
                    v(0.1, 0.8, -0.5),
                );
                rate = 17.0;
                self.act = Some(Act::Wind { t: at + dt });
            }
            Some(Act::Throw {
                t: at,
                secs,
                aim,
                speed,
                mut gone,
            }) => {
                let at = at + dt;
                let q = at / secs;
                if gone {
                    let e = ss(0.2, 1.0, q);
                    t.set(
                        v(0.135 * e, lerp(-0.27, -0.17, e), lerp(-0.50, -0.38, e)),
                        v(-0.3, lerp(-0.6, 0.5, e), -0.5),
                        v(-0.4, lerp(-0.4, 0.3, e), -0.8),
                    );
                    rate = 20.0;
                    free_r = Some([0.12, 0.10, 0.14, 0.2, 0.1]);
                } else {
                    t.set(
                        v(0.10, 0.03, -0.58),
                        v(-0.15, -0.45, -0.88),
                        v(-0.1, 0.72, -0.6),
                    );
                    rate = 38.0;
                    if at > 0.055 {
                        gone = true;
                        self.launch(st, aim, speed);
                    }
                }
                if q >= 1.0 {
                    self.charge = 0.0;
                } else {
                    self.act = Some(Act::Throw {
                        t: at,
                        secs,
                        aim,
                        speed,
                        gone,
                    });
                }
            }
        }
        if let Some(h) = &o.hold {
            for (p, h) in [(&mut t, &h.r), (&mut k, &h.l)] {
                if let Some(Reach { p: at, f, g, d }) = *h {
                    p.set(self.local(at), self.local_dir(f), self.local_dir(g));
                    p.d = d;
                }
            }
            rate = h.rate;
            if let Some(c) = h.curl {
                if h.r.is_some() {
                    free_r = Some(c);
                }
                if h.l.is_some() {
                    curl_l = c;
                }
            }
        }
        self.aims = [t, k];
        let a = ease(dt, rate);
        self.now[0].follow(&t, a);
        self.now[1].follow(&k, a);
        let dr = if self.has() && o.hold.is_none() {
            self.r * 0.93
        } else {
            t.d
        };
        let (eye, turn) = self.eye;
        for (h, c, d) in [
            (&mut self.right, &self.now[0], dr),
            (&mut self.left, &self.now[1], k.d),
        ] {
            h.place(eye + turn * c.p, turn * c.f, turn * c.g, SKIN + d);
        }
        // the ball rests in the right palm and turns between pats
        if self.has() {
            let c = self
                .right
                .palm(SKIN + self.r * (0.93 - 0.36 * self.sag()), 0.080);
            self.off *= (-dt * 6.0).exp();
            self.ball_p = c + self.off;
            if self.spin.length_squared() > 1e-4 {
                let s = self.spin * dt;
                self.ball_q = (xyz(s.x, s.y, s.z) * self.ball_q).normalize();
                self.spin *= (-dt * 9.0).exp();
            }
        }
        self.tick += 1;
        if let Some(l) = self.lump {
            let p = self.lump_at(&l);
            st.c.node(self.hand)
                .at(p, self.left.q, Vec3::splat(l.a / radius(MADE)));
            if self.has() {
                let b = self.join_blob(st, &l);
                let touch = b.length() < self.r + l.r.x * 1.25;
                if touch && !l.met {
                    if let Some(l) = &mut self.lump {
                        l.met = true;
                    }
                    st.hear(Sound::Pat(0.5));
                }
                st.c.node(self.hand).visible = !touch && self.shown;
                if touch {
                    if self.tick % 2 == 1 || !self.touched {
                        self.join(st, &l, 0.014, -1.0);
                        let m = st.c.node(self.ball).mesh;
                        st.show_ball(HELD, m);
                    }
                } else if self.touched {
                    self.mesh_ball(st);
                }
                self.touched = touch;
            }
        }
        // fingers close until they meet the sand
        let near = |i: usize, p: Vec3, q: Quat| {
            let iq = q.inverse();
            let s = &st.s;
            move |x: Vec3| {
                let l = iq * (x - p);
                s.ball_phi(i, l.x, l.y, l.z)
            }
        };
        let on_ball = near(HELD, self.ball_p, self.ball_q);
        match free_r {
            Some(c) => self.right.goal = c,
            None if self.tick.is_multiple_of(2) || acting => {
                self.right.grip(on_ball, 0.95, 0.06, 0.0015)
            }
            None => {}
        }
        match (grip, self.lump) {
            (Grip::Ball, _) if self.has() => self.left.grip(on_ball, 0.95, 0.05, 0.0015),
            (Grip::Lump, Some(l)) => {
                let f = near(SCOOP, self.lump_at(&l), self.left.q);
                self.left.grip(f, 0.9, 0.16, 0.002);
            }
            _ => self.left.goal = curl_l,
        }
        self.right.update(dt, 30.0);
        self.left.update(dt, 30.0);
        let sag = self.sag();
        {
            let n = st.c.node(self.ball);
            n.visible = self.has() && self.shown;
            let s = v(1.0 + 0.22 * sag, 1.0 - 0.36 * sag, 1.0 + 0.22 * sag);
            n.at(self.ball_p, self.ball_q, s);
        }
        if sag > 0.1 {
            self.ball_q = self.ball_q.slerp(Quat::IDENTITY, ease(dt, 6.0 * sag));
        }
        let shine = self.lump.map_or(0.0, |l| ss(0.8, 0.97, l.wet)).max(sag);
        self.sheen = shine.max(self.sheen - dt * 0.12);
        self.side = lerp(self.side, o.side as u32 as f32, ease(dt, 5.0));
        let sd = self.side;
        let elbow = v(
            lerp(0.30, 0.74, sd),
            lerp(-0.44, -0.30, sd),
            lerp(0.14, -0.30, sd),
        );
        let elbows = [self.world(elbow), self.world(v(-0.31, -0.44, 0.14))];
        let back = turn * Vec3::Z;
        for (i, h) in [&mut self.right, &mut self.left].into_iter().enumerate() {
            let e = elbows[i];
            let d = (h.pos - e).normalize_or(Vec3::Y);
            let long = ((e.distance(h.pos) - 0.02) / 0.80).max(1.0);
            let p = h.pos - d * 0.408 * long;
            st.c.node(self.sleeves[i])
                .at(p, upright(d, back), v(1.0, long, 1.0));
            h.cake[0] = (h.cake[0] - dt * 0.006).max(0.0);
            h.cake[3] = self.sheen;
            st.c.node(self.skins[i]).mat.cake = h.cake.into();
            let at = i * glove::BONES;
            st.c.bones[at..at + glove::BONES].copy_from_slice(&h.bones);
        }
        if self.has() && self.oozed < 8 && !acting && o.hold.is_none() {
            self.settled += dt;
            if self.settled > 0.25 {
                self.ooze(st, self.oozed);
                self.settled -= 0.035;
                self.oozed += 1;
                if self.oozed > 7 {
                    self.settled = 0.0;
                }
            }
        }
        self.drain(st, dt);
    }
    /// Wet slurry let run off the fingertips: one thread, a little unsteady, for as long as the hand has any.
    pub fn drip(&mut self, st: &mut Stage, dt: f32, on: bool) {
        self.dripping = on && self.has() && self.wet > 0.80;
        if self.dripping {
            let (f, t) = (&self.right.pt, self.t);
            let shake = v(
                0.0045 * (t * 5.3).sin() + 0.003 * (t * 13.1).sin(),
                0.002,
                0.0045 * (t * 4.7).cos() + 0.003 * (t * 11.3).sin(),
            );
            let q = f[1][3].lerp(f[2][3], 0.5) + shake;
            let rate = 0.046 * (1.0 + 0.35 * (t * 2.1).sin());
            let d = -Vec3::Y * 0.16;
            let kg = self.slurry.feed(st, From::Tip, q, d, rate, dt);
            self.owe(st, kg);
            if self.has() && self.kg < 0.03 {
                let m = st.s.ball_take(HELD);
                if m > 0.0 {
                    st.s.settle_kg(q.x, q.z, m, 0.98);
                }
                self.drop(st);
            }
            self.cake_up(dt * 0.05, self.wet);
        }
        self.slurry.step(st, dt);
    }
    /// Move the arms through a scoop. `say` gets the left hand's curl, how fast to follow and what to hold.
    /// Returns true when it is over.
    fn do_scoop(
        &mut self,
        st: &mut Stage,
        a: &mut Scoop,
        [t, k]: [&mut Pose; 2],
        r: f32,
        say: impl FnOnce(Option<[f32; 5]>, f32, Grip),
    ) -> bool {
        let q = a.t / a.secs;
        let up = Vec3::Y;
        let away = flat(a.at - self.eye.0).normalize_or(Vec3::NEG_Z);
        let n = if a.wall { a.n } else { up };
        let right = away.cross(up).normalize_or(Vec3::X);
        // the sweep: in at the far side, along the bottom, out towards the body
        let arc = |x: f32| {
            let w = lerp(-1.1f32, 1.25, x);
            let along = if a.wall { up } else { -away };
            a.at + along * w.sin() * 0.085 + n * (0.045 - w.cos() * (a.deep + 0.03)) - right * 0.01
        };
        if q < 0.22 {
            let u = 1.0 - q / 0.22;
            k.p = self.local(arc(0.0) + n * 0.07 * u);
            k.f = self.local_dir((-n - away * 0.75).normalize());
            k.g = self.local_dir((away - n * 1.1).normalize_or(away));
            k.d = 0.018;
            self.left.spread = 0.5 * u;
            say(Some([0.10, 0.08, 0.10, 0.14, 0.05]), 26.0, Grip::Open);
        } else if q < 0.55 {
            let x = (q - 0.22) / 0.33;
            k.p = self.local(arc(x));
            k.f =
                self.local_dir((n * lerp(-1.0, 0.85, x) + away * (0.5 * x - 1.0)).normalize_or(n));
            k.g = self.local_dir((away * 0.9 + n * lerp(-1.1, 0.75, x)).normalize_or(away));
            k.d = 0.018;
            let c = lerp(0.12, 0.34, x);
            self.left.spread = 0.05;
            if !a.on {
                a.on = true;
                let wet = st.s.wet_at(a.at.x, a.at.y - 0.04, a.at.z);
                let top = st.s.wetness(a.at.x, a.at.z);
                st.hear(Sound::Scoop(1.0, top));
                self.cake_up(if wet > 0.8 { 0.62 } else { 0.13 }, 0.6);
                if !a.wall {
                    a.b = st.s.mpm_wake(a.at.x, a.at.y, a.at.z, 0.024);
                }
            }
            self.dig(st, a, away, n);
            say(Some([c, c, c, c + 0.05, 0.15]), 42.0, Grip::Open);
        } else {
            if !a.lift {
                a.lift = true;
                if a.kg < a.want * 0.5 && !a.wall {
                    let p = a.at;
                    let w = st.s.wet_at(p.x, p.y - a.deep * 0.6, p.z);
                    let deep = a.deep + 0.023;
                    let kg = st.s.carve(p.x, p.y + 0.02, p.z, 0.07, deep, 0.08, 0.0, 0.5);
                    a.wet = (a.wet * a.kg + w * kg) / (a.kg + kg).max(1e-6);
                    a.kg += kg;
                }
                let most = a.want * 1.35;
                if a.kg > most {
                    let p = self.left.palm(SKIN + 0.03, 0.078);
                    st.burst(p, up * 0.5, a.kg - most, 0.03, 0.5, a.wet, up);
                    a.kg = most;
                }
                st.s.caps_clear();
                self.set_handful(st, a.kg, a.wet);
            }
            let x = sat((q - 0.55) / 0.45);
            let h = self.lump.map_or(0.0, |l| l.r.z * 0.72);
            if self.has() {
                cup(t, k, r, x);
                if let Some(l) = &mut self.lump {
                    l.squash = 1.0 + 0.26 * ss(0.55, 0.95, x);
                }
                let far = 1.0 - ss(0.05, 0.80, x);
                k.p = t.p
                    + v(-0.80, 0.42, 0.10).normalize() * (r * 0.93 + h + far * 0.13)
                    + up * far * 0.02;
                k.d = h;
                if x > 0.90 && self.lump.is_some() {
                    self.fuse(st);
                    st.hear(Sound::Pat(1.0));
                }
            } else {
                // first handful: roll it across into the right hand and close both over it
                let c = v(0.03, -0.125, -0.36);
                t.set(c, v(-0.55, 0.82, 0.0), v(-0.15, 0.15, -0.97));
                k.set(
                    c + v(-0.01, 0.045 + 0.05 * (1.0 - x), 0.0),
                    v(0.25, lerp(0.9, -0.92, ss(0.0, 0.75, x)), 0.1),
                    v(0.25, lerp(0.1, 0.15, x), -0.95),
                );
                k.d = if self.lump.is_some() { h } else { 0.02 };
                if x > 0.86 {
                    self.first(st);
                }
            }
            say(None, 30.0, Grip::Lump);
            if q >= 1.0 {
                if a.pats > 0 && self.has() {
                    self.pat(a.pats, a.pat_secs);
                }
                return true;
            }
        }
        false
    }
    /// The first handful becomes the ball in the right hand.
    fn first(&mut self, st: &mut Stage) {
        st.s.ball_clear(HELD, FINE);
        (self.ball_q, self.off) = (Quat::IDENTITY, Vec3::ZERO);
        let Some(l) = self.lump.take() else { return };
        self.set_wet(st, l.wet);
        st.blob(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, 0.0, 0.0, 1.0);
        let kg = st.s.ball_take(SCOOP);
        st.s.ball_join(HELD, SCOOP, 1.0, 1.0, 0.01, kg);
        st.c.node(self.hand).visible = false;
        (self.r, self.kg) = (st.s.balls[HELD].r, st.s.balls[HELD].mass);
        self.ball_p = self.right.palm(SKIN + self.r * 0.93, 0.08);
        self.fit(st);
        self.mesh_ball(st);
        (self.oozed, self.settled) = (0, 0.0);
    }
    fn dig(&mut self, st: &mut Stage, a: &mut Scoop, away: Vec3, n: Vec3) {
        st.s.caps_clear();
        self.left.colliders(&mut st.s, 0.02);
        let p = self.left.palm(0.036, 0.085);
        let d = self.left.vel.clamp_length_max(2.2);
        if a.wall {
            let seed = st.r() * 50.0;
            let r = v(0.052, 0.046, 0.052);
            st.blob(p, r, Quat::IDENTITY, 0.5, 0.0, seed);
            let kg = st.s.world_sub(0.012);
            if kg > 0.0 {
                let k = kg.min((a.want * 1.2 - a.kg).max(0.0));
                a.kg += k;
                if kg - k > 0.0 {
                    let out = v(n.x * 0.5, 0.3, n.z * 0.5);
                    st.burst(p, out, kg - k, 0.04, 0.5, 0.5, n);
                }
            }
        } else {
            let s = st.surf(p);
            if p.y < s + 0.05 {
                let yaw = away.x.atan2(away.z);
                let (d, y) = (d * 0.55 + Vec3::Y * 0.25, p.y.min(s) + 0.024);
                st.s.mpm_scoop(a.b, p.x, y, p.z, 0.064, 0.056, 0.054, yaw, d.x, d.y, d.z);
                if st.r() < 0.7 {
                    let e = st.r3();
                    let up = v(e.x, 0.8 + st.r() * 0.8, e.z) - away * 0.5;
                    st.grain(v(p.x, s + 0.02, p.z), up, 0.0014, 0.0, 0.5, 2.0, 0);
                }
            }
            let room = a.want * 1.25 - a.kg;
            if room > 0.0 {
                let (kg, wet) = st.s.mpm_take(c3(p), 0.056, room);
                if kg > 0.0 {
                    a.wet = (a.wet * a.kg + wet * kg) / (a.kg + kg);
                    a.kg += kg;
                }
            }
        }
        if a.kg > 0.012 {
            self.set_handful(st, a.kg, a.wet);
        }
    }
    fn launch(&mut self, st: &mut Stage, aim: Vec3, speed: f32) {
        if let Some(mesh) = st.ball_mesh(HELD, 0.0) {
            let kg = st.s.ball_take(HELD);
            self.thrown = Some(Thrown {
                p: self.ball_p,
                aim,
                speed,
                loose: Loose {
                    mesh,
                    r: self.r,
                    kg,
                    wet: self.wet,
                    q: self.ball_q,
                },
            });
        }
        st.hear(Sound::Whoosh((speed / 20.0).clamp(0.3, 1.0)));
        st.s.ball_clear(HELD, FINE);
        (self.r, self.kg) = (0.0, 0.0);
        st.c.node(self.ball).visible = false;
    }
}
/// Both hands round the ball, `press` from open to shut.
fn cup(t: &mut Pose, k: &mut Pose, r: f32, press: f32) {
    let c = v(0.03, -0.115 - r * 0.3, -0.36);
    let gap = 0.010 * (1.0 - press);
    t.set(
        c + Vec3::X * gap,
        v(-0.80, 0.50, -0.05),
        v(-0.10, 0.28, -0.95),
    );
    k.set(
        c + v(-gap * 1.3, gap * 0.8, 0.0),
        v(0.84, -0.38, -0.10),
        v(0.05, 0.35, -0.93),
    );
    k.d = r * 0.93 + gap;
}
fn ready(st: &mut Stage, k: usize) -> MeshId {
    let (i, a, kf) = (READY + k, radius(MADE), k as f32);
    st.s.ball_clear(i, a * 3.1 / 43.0);
    for q in 0..5 {
        let qf = q as f32;
        let (s, c) = (qf * 1.26 + kf).sin_cos();
        let (f, r) = if q > 0 {
            (1.0, 0.52 + 0.16 * (kf * 3.0 + qf * 5.0).sin())
        } else {
            (0.0, 1.0)
        };
        st.blob(
            v(c * 0.74, s * 0.66, -0.16) * a * f,
            v(1.02, 0.96, 0.74) * a * r,
            Quat::IDENTITY,
            0.30,
            0.0,
            kf * 7.31 + qf + 1.7,
        );
        st.s.ball_add(i, a * 0.30, 0.0);
    }
    let m = st.ball_mesh(i, 0.0).unwrap_or_default();
    st.c.mesh(m)
}
