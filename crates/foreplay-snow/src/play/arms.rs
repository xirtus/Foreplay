//! First-person arms. The left glove really digs: its fingers push the flowing snow, the palm keeps what
//! it catches, and that handful is pressed into the ball while both are one field.
use super::glove::{Hand, SKIN};
use super::{Event, c3, g3};
use crate::util::{clamp, lerp, smooth};
use crate::volume::{Blob, Mesh};
use crate::{Snow, v3};
use bevy_math::{EulerRot, Quat, Vec3};
use std::f32::consts::PI;

/// core ball slots: the ball in hand, the handful in the left palm, and eight ready handfuls
pub const HELD: usize = 0;
const PALM: usize = 1;
const BANK: usize = 5;
const NB: usize = 8;
const ONE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// voxels of a new ball, and of a handful in the palm
const VOX: f32 = 0.0042;
const HAND_VOX: f32 = 0.0036;

/// Where a palm should be, seen from the eye: place, facing, fingers, distance to what it holds.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub p: Vec3,
    pub f: Vec3,
    pub g: Vec3,
    pub d: f32,
}
impl Pose {
    fn new(p: [f32; 3], f: [f32; 3], g: [f32; 3], d: f32) -> Pose {
        Pose {
            p: p.into(),
            f: f.into(),
            g: g.into(),
            d,
        }
    }
    fn follow(&mut self, t: &Pose, dt: f32, rate: f32) {
        let a = 1.0 - (-dt * rate).exp();
        self.p = self.p.lerp(t.p, a);
        self.f = self.f.lerp(t.f, a).normalize_or(self.f);
        self.g = self.g.lerp(t.g, a).normalize_or(self.g);
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub p: Vec3,
    pub q: Quat,
}
impl Eye {
    fn world(&self, p: Vec3) -> Vec3 {
        self.p + self.q * p
    }
    fn local(&self, p: Vec3) -> Vec3 {
        self.q.inverse() * (p - self.p)
    }
    fn dir(&self, d: Vec3) -> Vec3 {
        self.q.inverse() * d
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Scoop {
    t: f32,
    len: f32,
    p: Vec3,
    n: Vec3,
    /// into built snow instead of the ground
    wall: bool,
    kg: f32,
    want: f32,
    pats: i32,
    dug: Option<usize>,
    lifted: bool,
}
#[derive(Clone, Copy, Debug)]
pub enum Act {
    Scoop(Scoop),
    Pat {
        t: f32,
        each: f32,
        n: i32,
        done: i32,
    },
    Wind {
        t: f32,
    },
    Throw {
        t: f32,
        speed: f32,
        gone: bool,
    },
}
#[derive(Clone, Copy, Debug)]
struct Handful {
    shape: usize,
    a: f32,
    r: Vec3,
    squash: f32,
    met: bool,
}
/// A ball that has just left the hand.
#[derive(Clone, Debug)]
pub struct Thrown {
    pub p: Vec3,
    pub q: Quat,
    pub speed: f32,
    pub r: f32,
    pub kg: f32,
    pub pack: f32,
    pub mesh: Mesh,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Moving {
    /// 0 to 1, how fast the walker goes, and the phase of the stride
    pub go: f32,
    pub stride: f32,
    /// the left palm smooths a wall here instead
    pub hold: Option<(Vec3, Vec3, Vec3)>,
    /// and the right palm rests here (both push a big ball)
    pub hold_right: Option<(Vec3, Vec3, Vec3)>,
    /// both hands close round a handle (the shovel) instead of resting flat
    pub clasp: bool,
}

#[derive(Debug)]
pub struct Arms {
    pub right: Hand,
    pub left: Hand,
    cur: [Pose; 2],
    pub ball_p: Vec3,
    pub ball_q: Quat,
    /// metres melted that the ball does not show yet
    thaw: f32,
    spin: Vec3,
    off: Vec3,
    pub r: f32,
    pub kg: f32,
    pub pack: f32,
    pub charge: f32,
    lump: Option<Handful>,
    pub act: Option<Act>,
    t: f32,
    breath: f32,
    tick: u32,
    touched: bool,
    /// the ball in hand as it looks now, and how often it changed
    pub mesh: Mesh,
    pub changes: u32,
    pub bank: Vec<Mesh>,
}
impl Arms {
    /// Radius of a 50 g handful, the size the ready shapes are made at.
    fn a0() -> f32 {
        (0.05f32 / 230.0 / 4.19).cbrt()
    }
    pub fn new(s: &mut Snow) -> Arms {
        let a = Self::a0();
        let bank = (0..NB)
            .map(|k| {
                let b = &mut s.balls[BANK + k];
                b.clear(a * 3.1 / 43.0);
                b.add(
                    &Blob {
                        c: v3(0.0, 0.0, 0.0),
                        r: v3(a * 1.22, a * 1.12, a * 0.80),
                        q: ONE,
                        rough: 0.95,
                        facets: 0.30,
                        seed: k as f32 * 7.31 + 1.7,
                    },
                    0.01,
                    0.0,
                );
                s.ball_mesh(BANK + k, None);
                s.balls[BANK + k].mesh.clone()
            })
            .collect();
        let rest = Pose::new([0.0, -0.6, -0.2], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], 0.0);
        let mut a = Arms {
            right: Hand::new(1.0),
            left: Hand::new(-1.0),
            cur: [rest; 2],
            ball_p: Vec3::ZERO,
            ball_q: Quat::IDENTITY,
            spin: Vec3::ZERO,
            off: Vec3::ZERO,
            r: 0.0,
            kg: 0.0,
            pack: 0.3,
            charge: 0.0,
            lump: None,
            act: None,
            t: 0.0,
            breath: 2.0,
            tick: 0,
            touched: false,
            thaw: 0.0,
            mesh: Mesh::default(),
            changes: 0,
            bank,
        };
        a.drop_ball(s);
        a
    }
    pub fn busy(&self) -> bool {
        self.act.is_some()
    }
    pub fn has(&self) -> bool {
        self.r > 0.012
    }
    /// The handful in the left palm while it is a piece of its own: shape, place, turn and scale.
    pub fn handful(&self) -> Option<(usize, Vec3, Quat, f32)> {
        self.lump
            .filter(|_| !self.touched)
            .map(|l| (l.shape, self.lump_pos(), self.left.q, l.a / Self::a0()))
    }
    pub fn drop_ball(&mut self, s: &mut Snow) {
        s.balls[HELD].clear(VOX);
        s.balls[PALM].clear(HAND_VOX);
        (self.r, self.kg, self.lump, self.act, self.touched) = (0.0, 0.0, None, None, false);
        self.mesh = Mesh::default();
        self.changes += 1;
    }

    /// A round ball that somebody pressed elsewhere.
    pub fn given(&mut self, s: &mut Snow, kg: f32, at: Vec3, turn: Quat) {
        self.drop_ball(s);
        let r = (kg / 380.0 / 4.19).cbrt();
        let b = &mut s.balls[HELD];
        b.clear((r * 3.1 / 43.0).max(VOX));
        b.add(&Blob { c: v3(0.0, 0.0, 0.0), r: v3(r, r, r), q: ONE, rough: 0.35, facets: 0.1, seed: r * 991.0 }, 0.01, 0.0);
        b.mass = kg;
        (self.ball_p, self.ball_q) = (at, turn);
        self.fit(s);
        s.ball_mesh(HELD, None);
        self.show_ball(s);
    }

    // ---- what the player asks for ----
    pub fn scoop(&mut self, p: Vec3, n: Vec3, wall: bool, want: f32, pats: i32) {
        if self.act.is_none() {
            self.act = Some(Act::Scoop(Scoop {
                t: 0.0,
                len: 0.56,
                p,
                n,
                wall,
                kg: 0.0,
                want,
                pats,
                dug: None,
                lifted: false,
            }));
        }
    }
    pub fn pat(&mut self, n: i32, each: f32) {
        if self.act.is_none() && self.has() {
            self.act = Some(Act::Pat {
                t: 0.0,
                each,
                n,
                done: 0,
            });
        }
    }
    pub fn wind_up(&mut self) {
        if self.act.is_none() && self.has() {
            self.act = Some(Act::Wind { t: 0.0 });
        }
    }
    pub fn release(&mut self, speed: f32) {
        if self.has() {
            self.act = Some(Act::Throw {
                t: 0.0,
                speed,
                gone: false,
            });
        }
    }

    /// The ball held still melts back by `d` metres, down to a last cold pip.
    pub fn melt(&mut self, s: &mut Snow, d: f32) {
        self.thaw += d;
        if self.thaw < 0.0004 || !self.has() || self.lump.is_some() || self.act.is_some() {
            self.thaw = self.thaw.min(0.0004);
            return;
        }
        let k = ((self.r - std::mem::take(&mut self.thaw)) / self.r).max(0.0);
        if self.r * k < 0.018 {
            return;
        }
        let b = &mut s.balls[HELD];
        b.scale(k);
        let kg = b.mass * (1.0 - k * k * k);
        b.mass -= kg;
        (self.r, self.kg) = (b.r, b.mass);
        s.drip(kg);
        s.ball_mesh(HELD, None);
        self.show_ball(s);
    }

    // ---- the ball and the handful ----
    fn set_handful(&mut self, s: &mut Snow, kg: f32) {
        if kg <= 0.0004 {
            return;
        }
        let a = (kg / 230.0 / 4.19).cbrt();
        let pick = (s.d.rng.f() * NB as f32) as usize % NB;
        let l = self.lump.get_or_insert_with(|| {
            s.ball_copy(PALM, BANK + pick);
            Handful {
                shape: pick,
                a: Self::a0(),
                r: Vec3::ZERO,
                squash: 1.0,
                met: false,
            }
        });
        s.balls[PALM].scale(a / l.a);
        s.balls[PALM].mass = kg;
        l.a = a;
        l.r = Vec3::new(a * 1.22, a * 1.12, a * 0.80);
    }
    fn lump_pos(&self) -> Vec3 {
        self.left
            .palm(SKIN + self.lump.map_or(0.03, |l| l.r.z * 0.72), 0.078)
    }
    fn show_ball(&mut self, s: &Snow) {
        self.mesh.clone_from(&s.balls[HELD].mesh);
        self.changes += 1;
    }
    /// The handful's own field merged into the ball's: only to look at, or for good with its mass.
    fn join(&mut self, s: &mut Snow, k: f32, kg: Option<f32>) {
        let Some(l) = self.lump else { return };
        let iq = self.ball_q.inverse();
        let p = iq * (self.lump_pos() - self.ball_p);
        s.ball_join(
            HELD,
            PALM,
            c3(p),
            (iq * self.left.q).to_array(),
            (l.squash, 1.0 / (l.squash * l.squash)),
            k,
            kg,
        );
    }
    fn fuse(&mut self, s: &mut Snow) {
        if self.lump.is_none() {
            return;
        }
        let kg = s.ball_take(PALM);
        self.join(s, 0.016, Some(kg));
        self.lump = None;
        self.touched = false;
        self.fit(s);
        s.ball_mesh(HELD, None);
        self.show_ball(s);
        self.crumbs(s, 0.0025, 14, 0.5);
    }
    fn fit(&mut self, s: &mut Snow) {
        let b = &mut s.balls[HELD];
        if b.r > b.half() * 0.52 {
            b.resample(b.vox * 1.25, v3(0.0, 0.0, 0.0));
        }
        let c = b.recenter();
        self.off += self.ball_q * g3(c);
        (self.r, self.kg, self.pack) = (b.r, b.mass, b.pack);
    }
    fn crumbs(&mut self, s: &mut Snow, kg: f32, n: i32, speed: f32) {
        if s.balls[HELD].mass < kg * 4.0 {
            return;
        }
        s.balls[HELD].mass -= kg;
        self.kg = s.balls[HELD].mass;
        for _ in 0..n {
            let d = Vec3::new(s.d.rng.f() - 0.5, s.d.rng.f() - 0.6, s.d.rng.f() - 0.5)
                .normalize_or(Vec3::Y);
            let r = 0.0012 + s.d.rng.f() * 0.0028;
            s.grain(
                c3(self.ball_p + d * self.r),
                c3(d * speed + Vec3::Y * 0.2),
                r,
                kg / n as f32,
                4.0,
                false,
            );
        }
    }
    /// Both palms press: bumps under each go in, the rest rounds off.
    fn squeeze(&mut self, s: &mut Snow, amount: f32) {
        let iq = self.ball_q.inverse();
        for h in [&self.left, &self.right] {
            let n = (iq * (h.palm(SKIN, 0.075) - self.ball_p)).normalize_or(Vec3::Y);
            s.balls[HELD].pat(c3(n), amount, 0.35);
        }
        self.fit(s);
        s.ball_mesh(HELD, None);
        self.show_ball(s);
        self.crumbs(s, 0.0012, 7, 0.35);
        let r = &mut s.d.rng;
        self.spin = Vec3::new(r.f() * 6.0 - 3.0, r.f() * 8.0 - 4.0, r.f() * 6.0 - 3.0);
        self.cake(0.02);
    }
    pub fn cake(&mut self, a: f32) {
        for h in [&mut self.left, &mut self.right] {
            h.cake = (h.cake + a).min(0.70);
        }
    }

    // ---- motion ----
    pub fn update(
        &mut self,
        s: &mut Snow,
        eye: &Eye,
        dt: f32,
        m: &Moving,
        out: &mut Vec<Event>,
    ) -> Option<Thrown> {
        self.t += dt;
        let u = self.t;
        let sway = Vec3::new(
            (u * 1.3).sin() * 0.003 + m.stride.cos() * 0.008 * m.go,
            (u * 1.9).sin() * 0.004 + (m.stride * 2.0).sin() * 0.010 * m.go,
            0.0,
        );
        let (r, held) = (self.r.max(0.03), self.has());
        let open = held as u32 as f32;
        // resting: ball on the upturned right palm, left hand loose
        let mut tr = Pose::new(
            [0.135 - 0.01 * open, -0.150 - 0.3 * r, -0.40],
            [-0.38, 0.90, 0.16],
            [-0.30, 0.10, -0.95],
            0.0,
        );
        let mut tl = Pose::new(
            [-0.185, -0.215, -0.37],
            [0.55, 0.35, -0.20],
            [0.30, 0.45, -0.84],
            0.0,
        );
        tr.p += sway;
        tl.p += sway;
        let mut rate = 16.0;
        let mut curl_l = [0.30, 0.34, 0.38, 0.44, 0.22];
        let mut free_r = if held {
            None
        } else {
            Some([0.35, 0.40, 0.44, 0.5, 0.25])
        };
        let mut grip_ball = false;
        let mut grip_lump = false;
        (
            self.right.thumb,
            self.left.thumb,
            self.right.spread,
            self.left.spread,
        ) = (0.35, 0.3, 0.25, 0.1);
        let mut thrown = None;
        match self.act {
            Some(Act::Scoop(mut a)) => {
                a.t += dt;
                rate = self.do_scoop(
                    s,
                    eye,
                    &mut a,
                    &mut tr,
                    &mut tl,
                    r,
                    &mut curl_l,
                    &mut grip_lump,
                    out,
                );
                // the scoop may have ended by starting to pack
                if let Some(Act::Scoop(now)) = &mut self.act {
                    *now = a;
                }
            }
            Some(Act::Pat {
                t,
                each,
                n,
                mut done,
            }) => {
                let t = t + dt;
                let k = t / each;
                (tr, tl) = Self::cup(r, ((k.fract() * 1.5).min(1.0) * PI).sin());
                grip_ball = true;
                if (k + 0.62).floor() as i32 > done {
                    done += 1;
                    if done <= n {
                        self.squeeze(s, 0.55);
                        out.push(Event::Pat(0.8));
                    }
                }
                self.act = (k < n as f32).then_some(Act::Pat { t, each, n, done });
                rate = 26.0;
            }
            Some(Act::Wind { t }) => {
                let t = t + dt;
                let c = clamp(t / 0.55, 0.0, 1.0);
                self.charge = c;
                tr = Pose::new(
                    [0.26, -0.02 + 0.05 * c, -0.20 + 0.13 * c],
                    [-0.35, 0.15, -0.92],
                    [-0.25, 0.95, 0.2],
                    0.0,
                );
                tl = Pose::new(
                    [-0.16, -0.13, -0.46],
                    [0.2, -0.55, -0.75],
                    [0.1, 0.8, -0.5],
                    0.0,
                );
                rate = 17.0;
                self.act = Some(Act::Wind { t });
            }
            Some(Act::Throw { t, speed, mut gone }) => {
                let t = t + dt;
                let k = t / 0.30;
                if gone {
                    let e = smooth(0.2, 1.0, k);
                    tr = Pose::new(
                        [
                            lerp(0.0, 0.135, e),
                            lerp(-0.27, -0.17, e),
                            lerp(-0.50, -0.38, e),
                        ],
                        [-0.3, lerp(-0.6, 0.5, e), -0.5],
                        [-0.4, lerp(-0.4, 0.3, e), -0.8],
                        0.0,
                    );
                    rate = 20.0;
                    free_r = Some([0.12, 0.10, 0.14, 0.2, 0.1]);
                } else {
                    tr = Pose::new(
                        [0.10, 0.03, -0.58],
                        [-0.15, -0.45, -0.88],
                        [-0.1, 0.72, -0.6],
                        0.0,
                    );
                    rate = 38.0;
                    if t > 0.055 {
                        gone = true;
                        thrown = Some(self.launch(s, speed));
                        out.push(Event::Throw(clamp(speed / 20.0, 0.3, 1.0)));
                    }
                }
                if k >= 1.0 {
                    self.act = None;
                    self.charge = 0.0;
                } else {
                    self.act = Some(Act::Throw { t, speed, gone });
                }
            }
            None => {}
        }
        if let Some((p, f, g)) = m.hold {
            tl = Pose {
                p: eye.local(p),
                f: eye.dir(f),
                g: eye.dir(g),
                d: 0.0,
            };
            (rate, curl_l) = (24.0, [0.10, 0.10, 0.12, 0.16, 0.1]);
        }
        if let Some((p, f, g)) = m.hold_right {
            tr = Pose {
                p: eye.local(p),
                f: eye.dir(f),
                g: eye.dir(g),
                d: 0.0,
            };
        }
        if m.clasp {
            let fist = [0.62, 0.62, 0.62, 0.62, 0.55];
            (curl_l, free_r, tl.d, tr.d) = (fist, Some(fist), 0.010, 0.006);
        }
        // palms on something that moves with the walker keep up with it, or a gap opens at every step
        let rate = if m.hold_right.is_some() { 60.0 } else { rate };
        self.cur[0].follow(&tr, dt, rate);
        self.cur[1].follow(&tl, dt, rate);
        let held = self.has();
        let grip = if held { self.r * 0.93 } else { tr.d };
        for (h, c, d) in [
            (&mut self.right, &self.cur[0], grip),
            (&mut self.left, &self.cur[1], tl.d),
        ] {
            h.place(eye.world(c.p), eye.q * c.f, eye.q * c.g, SKIN + d);
        }
        // the ball rests in the right palm and turns between pats
        if held {
            self.off *= (-dt * 6.0).exp();
            self.ball_p = self.right.palm(SKIN + self.r * 0.93, 0.080) + self.off;
            if self.spin.length_squared() > 1e-4 {
                let w = self.spin * dt;
                self.ball_q =
                    (Quat::from_euler(EulerRot::XYZ, w.x, w.y, w.z) * self.ball_q).normalize();
                self.spin *= (-dt * 9.0).exp();
            }
        }
        if let (Some(l), true) = (self.lump, held) {
            let touch = self.ball_p.distance(self.lump_pos()) < self.r + l.r.x * 1.25;
            if touch {
                if !l.met {
                    self.lump = Some(Handful { met: true, ..l });
                    out.push(Event::Pat(0.5));
                }
                self.join(s, 0.014, None);
                self.show_ball(s);
            } else if self.touched {
                s.ball_mesh(HELD, None);
                self.show_ball(s);
            }
            self.touched = touch;
        }
        // fingers close until they meet the snow
        let near = |slot: usize, p: Vec3, q: Quat| {
            let (b, iq) = (&s.balls[slot], q.inverse());
            move |w: Vec3| b.sample(c3(iq * (w - p)))
        };
        self.tick += 1;
        if let Some(c) = free_r {
            self.right.goal = c;
        } else if self.tick.is_multiple_of(2) || self.act.is_some() {
            self.right
                .grip(near(HELD, self.ball_p, self.ball_q), 0.95, 0.06, 0.0015);
        }
        if grip_ball && held {
            self.left
                .grip(near(HELD, self.ball_p, self.ball_q), 0.95, 0.05, 0.0015);
        } else if grip_lump && self.lump.is_some() {
            let (p, q) = (self.lump_pos(), self.left.q);
            self.left.grip(near(PALM, p, q), 0.9, 0.16, 0.002);
        } else {
            self.left.goal = curl_l;
        }
        for h in [&mut self.right, &mut self.left] {
            h.update(dt, 30.0);
            h.cake = (h.cake - dt * 0.006).max(0.0);
        }
        if self.t > self.breath && s.f.temp < 1.0 {
            self.breath = self.t + 3.2;
            for _ in 0..3 {
                s.grain(
                    c3(eye.world(Vec3::new(0.0, -0.09, -0.12))),
                    c3(eye.q * Vec3::new(0.0, -0.02, -0.5)),
                    0.025,
                    0.0,
                    1.0,
                    true,
                );
            }
        }
        thrown
    }
    /// Turn and place of each sleeve: from the wrist back towards an elbow below the picture.
    pub fn sleeves(&self, eye: &Eye) -> [(Vec3, Quat); 2] {
        [
            (&self.right, Vec3::new(0.30, -0.44, 0.14)),
            (&self.left, Vec3::new(-0.31, -0.44, 0.14)),
        ]
        .map(|(h, e)| {
            let d = (h.pos - eye.world(e)).normalize_or(Vec3::Y);
            let z = (eye.q * Vec3::Z)
                .reject_from_normalized(d)
                .normalize_or(Vec3::Z);
            (
                h.pos - d * 0.490,
                Quat::from_mat3(&bevy_math::Mat3::from_cols(d.cross(z), d, z)),
            )
        })
    }
    /// Both hands round the ball; `sq` 0 open to 1 pressed.
    fn cup(r: f32, sq: f32) -> (Pose, Pose) {
        let c = Vec3::new(0.03, -0.115 - r * 0.3, -0.36);
        let gap = 0.010 * (1.0 - sq);
        let mut t = Pose::new([0.0; 3], [-0.80, 0.50, -0.05], [-0.10, 0.28, -0.95], 0.0);
        let mut k = Pose::new(
            [0.0; 3],
            [0.84, -0.38, -0.10],
            [0.05, 0.35, -0.93],
            r * 0.93 + gap,
        );
        t.p = c + Vec3::X * gap;
        k.p = c + Vec3::new(-gap * 1.3, gap * 0.8, 0.0);
        (t, k)
    }
    #[allow(clippy::too_many_arguments)]
    fn do_scoop(
        &mut self,
        s: &mut Snow,
        eye: &Eye,
        a: &mut Scoop,
        tr: &mut Pose,
        tl: &mut Pose,
        r: f32,
        curl: &mut [f32; 5],
        grip_lump: &mut bool,
        out: &mut Vec<Event>,
    ) -> f32 {
        let k = a.t / a.len;
        let up = Vec3::Y;
        let away = ((a.p - eye.p) * Vec3::new(1.0, 0.0, 1.0)).normalize_or(Vec3::NEG_Z);
        let n = if a.wall { a.n } else { up };
        let right = away.cross(up).normalize_or(Vec3::X);
        // the sweep: in at the far side, along the bottom, out towards the body
        let arc = |t: f32| {
            let q = lerp(-1.1, 1.25, t);
            let along = if a.wall {
                up * (q.sin() * 0.085)
            } else {
                away * (-q.sin() * 0.085)
            };
            a.p + along + n * (0.045 - q.cos() * 0.092) - right * 0.01
        };
        if k < 0.22 {
            let p = arc(0.0) + n * (0.07 * (1.0 - k / 0.22));
            *tl = Pose {
                p: eye.local(p),
                f: eye.dir((-n - away * 0.75).normalize()),
                g: eye.dir((away - n * 1.1).normalize()),
                d: 0.018,
            };
            *curl = [0.10, 0.08, 0.10, 0.14, 0.05];
            self.left.spread = 0.5 * (1.0 - k / 0.22);
            return 26.0;
        }
        if k < 0.55 {
            let t = (k - 0.22) / 0.33;
            *tl = Pose {
                p: eye.local(arc(t)),
                f: eye.dir((n * lerp(-1.0, 0.85, t) + away * (0.5 * t - 1.0)).normalize()),
                g: eye.dir((away * 0.9 + n * lerp(-1.1, 0.75, t)).normalize()),
                d: 0.018,
            };
            let c = lerp(0.12, 0.34, t);
            *curl = [c, c, c, c + 0.05, 0.15];
            self.left.spread = 0.05;
            let first = a.dug.is_none();
            let b = *a.dug.get_or_insert_with(|| {
                out.push(Event::Scoop(1.0));
                if a.wall {
                    0
                } else {
                    s.mpm_wake(c3(a.p), 0.028)
                }
            });
            if first {
                self.cake(0.13);
            }
            self.dig(s, a, b, away, n);
            return 42.0;
        }
        if !a.lifted {
            a.lifted = true;
            if a.kg < a.want * 0.5 && !a.wall {
                a.kg +=
                    s.f.carve(a.p.x, a.p.y + 0.02, a.p.z, 0.07, 0.085, 0.08, 0.0, 0.7);
            }
            let spare = a.kg - a.want * 1.35;
            if spare > 0.0 {
                s.burst(
                    c3(self.lump_pos()),
                    v3(0.0, 0.5, 0.0),
                    spare,
                    0.03,
                    0.5,
                    200.0,
                    c3(up),
                );
                a.kg = a.want * 1.35;
            }
            self.set_handful(s, a.kg);
        }
        *grip_lump = true;
        let t = clamp((k - 0.55) / 0.45, 0.0, 1.0);
        let deep = self.lump.map_or(0.0, |l| l.r.z * 0.72);
        if self.has() {
            let (cup_r, _) = Self::cup(r, t);
            *tr = cup_r;
            let far = 1.0 - smooth(0.05, 0.80, t);
            if let Some(l) = &mut self.lump {
                l.squash = 1.0 + 0.26 * smooth(0.55, 0.95, t);
            }
            tl.p = tr.p
                + Vec3::new(-0.80, 0.42, 0.10).normalize() * (r * 0.93 + deep + far * 0.13)
                + up * (far * 0.02);
            (tl.f, tl.g, tl.d) = (
                Vec3::new(0.84, -0.38, -0.10),
                Vec3::new(0.05, 0.35, -0.93),
                deep,
            );
            if t > 0.90 && self.lump.is_some() {
                self.fuse(s);
                out.push(Event::Pat(1.0));
            }
        } else {
            // first handful: roll it across into the right hand and close both over it
            let c = Vec3::new(0.03, -0.125, -0.36);
            *tr = Pose {
                p: c,
                f: Vec3::new(-0.55, 0.82, 0.0),
                g: Vec3::new(-0.15, 0.15, -0.97),
                d: 0.0,
            };
            *tl = Pose {
                p: c + Vec3::new(-0.01, 0.045 + 0.05 * (1.0 - t), 0.0),
                f: Vec3::new(0.25, lerp(0.9, -0.92, smooth(0.0, 0.75, t)), 0.1),
                g: Vec3::new(0.25, lerp(0.1, 0.15, t), -0.95),
                d: if self.lump.is_some() { deep } else { 0.02 },
            };
            if t > 0.86 && self.lump.is_some() {
                s.balls[HELD].clear(VOX);
                (self.ball_q, self.off) = (Quat::IDENTITY, Vec3::ZERO);
                let kg = s.ball_take(PALM);
                s.ball_join(
                    HELD,
                    PALM,
                    v3(0.0, 0.0, 0.0),
                    ONE,
                    (1.0, 1.0),
                    0.01,
                    Some(kg),
                );
                self.lump = None;
                self.fit(s);
                self.ball_p = self.right.palm(SKIN + self.r * 0.93, 0.08);
                s.ball_mesh(HELD, None);
                self.show_ball(s);
            }
        }
        if k >= 1.0 {
            self.act = None;
            if a.pats > 0 {
                self.pat(a.pats, 0.17);
            }
        }
        30.0
    }
    /// One frame of the hand going through the snow.
    fn dig(&mut self, s: &mut Snow, a: &mut Scoop, bubble: usize, away: Vec3, n: Vec3) {
        self.left.colliders(s, 0.02);
        let p = self.left.palm(0.036, 0.085);
        let v = self.left.vel.clamp_length_max(2.2);
        if a.wall {
            let seed = s.d.rng.f() * 50.0;
            let kg = s.world_sub(
                &Blob {
                    c: c3(p),
                    r: v3(0.052, 0.046, 0.052),
                    q: ONE,
                    rough: 0.5,
                    facets: 0.0,
                    seed,
                },
                0.012,
            );
            let keep = kg.min((a.want * 1.2 - a.kg).max(0.0));
            a.kg += keep;
            if kg > keep {
                s.burst(
                    c3(p),
                    v3(n.x * 0.5, 0.3, n.z * 0.5),
                    kg - keep,
                    0.04,
                    0.5,
                    300.0,
                    c3(n),
                );
            }
        } else {
            let y = s.f.surf(p.x, p.z);
            if p.y < y + 0.05 && s.f.depth(p.x, p.z) > 0.02 {
                let c = v3(p.x, p.y.min(y) + 0.024, p.z);
                s.mpm_scoop(
                    bubble,
                    c,
                    v3(0.064, 0.056, 0.054),
                    away.x.atan2(away.z),
                    v3(v.x * 0.55, v.y * 0.55 + 0.25, v.z * 0.55),
                );
                if s.d.rng.f() < 0.7 {
                    let r = &mut s.d.rng;
                    let fly = v3(
                        -away.x * 0.5 + r.f() - 0.5,
                        0.8 + r.f() * 0.8,
                        -away.z * 0.5 + r.f() - 0.5,
                    );
                    s.grain(v3(p.x, y + 0.02, p.z), fly, 0.002, 0.0, 2.0, false);
                }
            }
            let room = a.want * 1.25 - a.kg;
            if room > 0.0 {
                a.kg += s.mpm_take(c3(p), 0.056, room);
            }
        }
        if a.kg > 0.003 {
            self.set_handful(s, a.kg);
        }
    }
    fn launch(&mut self, s: &mut Snow, speed: f32) -> Thrown {
        let t = Thrown {
            p: self.ball_p,
            q: self.ball_q,
            speed,
            r: self.r,
            kg: s.ball_take(HELD),
            pack: self.pack,
            mesh: std::mem::take(&mut self.mesh),
        };
        s.balls[HELD].clear(VOX);
        (self.r, self.kg) = (0.0, 0.0);
        self.changes += 1;
        t
    }
}
