// SPDX-License-Identifier: MPL-2.0
//! A shovel: aluminium scoop, ash shaft, D-grip. Left mouse cuts a load from the ground (or from what is
//! built), left again heaves it as flowing stuff; right mouse lays it down as a block. Every kilogram it
//! carries is in the load slot, so the ledger stays whole. Works on any [`Ground`]: snow or sand.
use super::c3;
use crate::ground::Ground;
use crate::util::{clamp, lerp, smooth, v3};
use crate::volume::{Blob, Mesh};
use bevy_math::{Mat3, Quat, Vec3};

/// The ball slot the load is kept in; the hands use 0, 1 and 5 to 12, the roller 2.
pub const LOAD: usize = 4;
/// Most a load of snow can hold, kg; denser stuff holds more by its density.
const MOST: f32 = 7.0;
/// Loose snow on the blade, kg/m3; the heaps are modelled for it.
const SNOW: f32 = 230.0;
/// Most anyone heaves on a shovel, kg: a full blade of sand would be four times this.
const LIFT: f32 = 12.0;
/// The heights the ready heaps are modelled at.
const HEAPS: [f32; 5] = [0.04, 0.08, 0.12, 0.17, 0.24];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Step {
    #[default]
    Idle,
    /// cutting a load from the ground at `at`, or from built snow when `wall`
    Cut {
        at: Vec3,
        wall: bool,
    },
    Heave,
    Lay {
        to: Vec3,
    },
}

/// What the shovel does with the hands this frame.
#[derive(Clone, Copy, Debug)]
pub struct Grip {
    /// right hand on the D-grip, left on the shaft: place, facing, fingers
    pub right: (Vec3, Vec3, Vec3),
    pub left: (Vec3, Vec3, Vec3),
}
/// Something the shovel did that can be heard.
#[derive(Clone, Copy, Debug)]
pub enum Sound {
    Cut(f32),
    Heave(f32),
    Lay(f32),
}

#[derive(Debug, Default)]
pub struct Shovel {
    /// loose density of what it carries, kg/m3
    pub rho: f32,
    pub out: bool,
    step: Step,
    t: f32,
    lock: bool,
    went: bool,
    /// the blade tip, and its turn (shaft along +y, blade face along +z)
    pub p: Vec3,
    pub q: Quat,
    /// what it carries, kg (also the load slot's mass)
    pub kg: f32,
    /// which ready heap to draw, and how high it sits on the blade
    pub heap: Option<usize>,
    lh: f32,
    /// the shovel and the ready heaps, in the shovel's own frame
    pub mesh: Mesh,
    pub heaps: Vec<Mesh>,
}
fn put_cyl(m: &mut Mesh, c: Vec3, axis: Quat, r0: f32, r1: f32, len: f32, n: usize, kind: f32) {
    let base = (m.v.len() / 8) as u32;
    let slope = (r0 - r1) / len;
    for j in 0..2 {
        let (y, r) = if j == 0 {
            (-len * 0.5, r0)
        } else {
            (len * 0.5, r1)
        };
        for i in 0..=n {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            let (s, co) = a.sin_cos();
            let p = c + axis * Vec3::new(co * r, y, s * r);
            let nn = (axis * Vec3::new(co, slope, s)).normalize();
            m.v.extend_from_slice(&[p.x, p.y, p.z, nn.x, nn.y, nn.z, kind, 1.0]);
        }
    }
    let w = n as u32 + 1;
    for i in 0..n as u32 {
        let (a, b, c, d) = (base + i, base + i + 1, base + w + i, base + w + i + 1);
        m.i.extend_from_slice(&[a, c, b, b, c, d]);
    }
}
/// The shovel as the browser version builds it, origin at the blade tip centre.
fn shovel_mesh() -> Mesh {
    let mut m = Mesh::default();
    // the scoop: a sheet curled up at the sides and the back, both faces
    let (nx, ny) = (16usize, 12usize);
    let at = |i: usize, j: usize| {
        let (u, w) = (
            i as f32 / nx as f32 * 2.0 - 1.0,
            j as f32 / ny as f32 * 2.0 - 1.0,
        );
        let (x, y) = (u * 0.26, w * 0.21);
        let z = 0.055 * u.abs().powf(3.2) + 0.035 * clamp((w + 0.2) / 1.2, 0.0, 1.0).powf(2.4)
            - 0.007 * (u * 9.4).cos();
        Vec3::new(x * (1.0 - 0.06 * w), y + 0.20, z)
    };
    for side in [1.0f32, -1.0] {
        let base = (m.v.len() / 8) as u32;
        for j in 0..=ny {
            for i in 0..=nx {
                let p = at(i, j);
                let dx = at((i + 1).min(nx), j) - at(i.saturating_sub(1), j);
                let dy = at(i, (j + 1).min(ny)) - at(i, j.saturating_sub(1));
                let n = dx.cross(dy).normalize() * side;
                let p = p - Vec3::Z * if side < 0.0 { 0.003 } else { 0.0 };
                m.v.extend_from_slice(&[p.x, p.y, p.z, n.x, n.y, n.z, 11.0, 1.0]);
            }
        }
        let w = nx as u32 + 1;
        for j in 0..ny as u32 {
            for i in 0..nx as u32 {
                let (a, b, c, d) = (
                    base + j * w + i,
                    base + j * w + i + 1,
                    base + (j + 1) * w + i,
                    base + (j + 1) * w + i + 1,
                );
                if side > 0.0 {
                    m.i.extend_from_slice(&[a, b, c, b, d, c]);
                } else {
                    m.i.extend_from_slice(&[a, c, b, b, c, d]);
                }
            }
        }
    }
    let up = Quat::IDENTITY;
    put_cyl(
        &mut m,
        v(0.0, 0.80, 0.032),
        up,
        0.017,
        0.0155,
        0.86,
        12,
        8.0,
    ); // ash shaft
    put_cyl(
        &mut m,
        v(0.0, 0.40, 0.030),
        up,
        0.024,
        0.021,
        0.16,
        12,
        11.0,
    ); // collar
    // the D: a half ring under a wooden bar
    let side = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    put_cyl(
        &mut m,
        v(0.0, 1.300, 0.032),
        side,
        0.013,
        0.013,
        0.10,
        10,
        8.0,
    );
    let n = 9;
    for k in 0..n {
        let (a0, a1) = (
            std::f32::consts::PI * (1.0 + k as f32 / n as f32),
            std::f32::consts::PI * (1.0 + (k + 1) as f32 / n as f32),
        );
        let (p0, p1) = (
            v(a0.cos() * 0.048, 1.255 + 0.045 + a0.sin() * 0.048, 0.032),
            v(a1.cos() * 0.048, 1.255 + 0.045 + a1.sin() * 0.048, 0.032),
        );
        let axis = Quat::from_rotation_arc(Vec3::Y, (p1 - p0).normalize());
        put_cyl(
            &mut m,
            (p0 + p1) * 0.5,
            axis,
            0.011,
            0.011,
            p0.distance(p1) + 0.004,
            8,
            11.0,
        );
    }
    m
}
fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}
fn turn_of(tip: Vec3, grip: Vec3, face: Vec3) -> Quat {
    let y = (grip - tip).normalize_or(Vec3::Y);
    let z = face.reject_from_normalized(y).normalize_or(Vec3::Z);
    Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z))
}
impl Shovel {
    /// A shovel for stuff that lies loose at `rho` kg/m3 (snow 230, sand about 1500).
    pub fn new(s: &mut impl Ground, rho: f32) -> Shovel {
        let heaps = HEAPS
            .iter()
            .enumerate()
            .map(|(i, h)| {
                s.ball_mut(LOAD).clear(0.0118);
                s.ball_mut(LOAD).add(
                    &Blob {
                        c: v3(0.0, 0.0, 0.0),
                        r: v3(0.225, 0.175, h * 0.62),
                        q: [0.0, 0.0, 0.0, 1.0],
                        rough: 0.8,
                        facets: 0.45,
                        seed: i as f32 * 11.3 + 2.9,
                    },
                    0.02,
                    0.0,
                );
                s.ball_mesh(LOAD);
                std::mem::take(&mut s.ball_mut(LOAD).mesh)
            })
            .collect();
        s.ball_mut(LOAD).clear(0.01);
        Shovel {
            rho,
            q: Quat::IDENTITY,
            mesh: shovel_mesh(),
            heaps,
            ..Default::default()
        }
    }
    /// A point in the shovel's own frame, in the world.
    pub fn at(&self, p: Vec3) -> Vec3 {
        self.p + self.q * p
    }
    /// Where the load sits.
    pub fn load_at(&self) -> Vec3 {
        self.at(v(0.0, 0.19, 0.02 + self.lh * 0.5))
    }
    fn set_load(&mut self, s: &mut impl Ground, kg: f32) {
        s.ball_mut(LOAD).mass = kg;
        self.kg = kg;
        let most = self.most();
        let shown = kg.min(most);
        if shown <= 0.02 {
            self.heap = None;
            return;
        }
        let h = clamp(shown / self.rho / (0.44 * 0.34) * 1.35, 0.03, 0.24);
        self.lh = h;
        self.heap = Some(
            HEAPS
                .iter()
                .position(|&x| x >= h)
                .unwrap_or(HEAPS.len() - 1),
        );
    }
    /// Most a load can hold, kg: the same heap whatever it is made of, up to what can be lifted.
    fn most(&self) -> f32 {
        (MOST * self.rho / SNOW).min(LIFT)
    }
    fn take(&mut self, s: &mut impl Ground) -> f32 {
        self.kg = 0.0;
        self.heap = None;
        s.ball_take(LOAD)
    }
    /// Put the shovel away; what it carried falls off.
    pub fn stow(&mut self, s: &mut impl Ground) {
        if self.kg > 0.0 {
            let p = self.at(v(0.0, 0.2, 0.05));
            let kg = self.take(s);
            s.burst(
                c3(p),
                v3(0.0, 0.3, 0.0),
                kg,
                0.12,
                0.5,
                self.rho,
                v3(0.0, 1.0, 0.0),
            );
        }
        self.out = false;
        self.step = Step::Idle;
    }
    /// One frame of work. `eye` is where the eyes are, `f` straight ahead along the ground, `look` what
    /// the eyes rest on within reach (point, built) at 2.3 m and 3.6 m, `dir` where they look, `vel` the
    /// walker's own speed. Returns where the hands hold it.
    #[allow(clippy::too_many_arguments)]
    pub fn work(
        &mut self,
        s: &mut impl Ground,
        dt: f32,
        fire: bool,
        lay: bool,
        eye: Vec3,
        f: Vec3,
        look: impl Fn(f32) -> Option<(Vec3, bool)>,
        dir: Vec3,
        vel: Vec3,
        sounds: &mut Vec<Sound>,
    ) -> Grip {
        let r = Vec3::new(-f.z, 0.0, f.x);
        let w = |x: f32, y: f32, z: f32| eye + r * x + Vec3::Y * y + f * z;
        self.t += dt;
        let mut tip = w(0.02, -0.62, 0.95);
        let mut grip = w(0.20, -0.34, -0.06);
        let mut face = Vec3::Y - f * 0.25;
        if self.step == Step::Idle && !self.lock {
            if fire {
                self.step = if self.kg < 0.4 {
                    let hit = look(2.3);
                    let p = hit.map_or(w(0.0, -1.5, 1.1), |h| h.0);
                    match hit {
                        Some((p, true)) => Step::Cut { at: p, wall: true },
                        _ => Step::Cut {
                            at: v(p.x, 0.0, p.z),
                            wall: false,
                        },
                    }
                } else {
                    Step::Heave
                };
                (self.t, self.lock, self.went) = (0.0, true, false);
            } else if lay && self.kg > 0.4 {
                self.step = look(3.6).map_or(Step::Heave, |h| Step::Lay { to: h.0 });
                (self.t, self.lock) = (0.0, true);
            }
        }
        if !fire && !lay {
            self.lock = false;
        }
        let yaw = f.x.atan2(f.z);
        match self.step {
            Step::Idle => {}
            Step::Cut { at, wall } => {
                let k = self.t / 0.62;
                let (y, g) = (s.surf(at.x, at.z), s.base(at.x, at.z));
                // heavy stuff is taken in thin slices, or one bite is more than can be lifted
                let bite = if self.most() < LIFT { 0.24 } else { 0.04 };
                let dp = (g + 0.03).max(y - bite);
                let t = smooth(0.12, 0.55, k);
                let mut q = at + f * lerp(-0.22, 0.12, t);
                q.y = lerp(y + 0.18, dp, smooth(0.0, 0.35, k));
                if wall {
                    q = at + f * lerp(-0.2, 0.16, t);
                }
                let u = smooth(0.6, 1.0, k);
                tip = q.lerp(tip, u);
                grip = w(0.16, -0.36 + 0.06 * t, 0.02).lerp(grip, u);
                face = Vec3::Y - f * 0.2;
                if k > 0.16 && k < 0.6 {
                    if !self.went {
                        self.went = true;
                        sounds.push(Sound::Cut(if y - g < 0.28 { 1.6 } else { 1.3 }));
                    }
                    let got = if wall {
                        let seed = s.rng().f() * 90.0;
                        s.dig_built(
                            &Blob {
                                c: c3(q),
                                r: v3(0.17, 0.13, 0.15),
                                q: Quat::from_rotation_y(yaw).to_array(),
                                rough: 0.25,
                                facets: 0.0,
                                seed,
                            },
                            0.03,
                        )
                    } else if self.most() >= LIFT && self.kg >= LIFT {
                        0.0 // as much as anyone can lift: leave the rest in the ground
                    } else {
                        s.carve_strip(tip.x, tip.z, yaw, 0.17, 0.10, dp, 0.015, 0.025)
                    };
                    self.keep(s, got, v(tip.x, y, tip.z), f);
                }
                if k >= 1.0 {
                    self.step = Step::Idle;
                    self.spill(s, tip);
                }
            }
            Step::Heave => {
                let k = self.t / 0.42;
                let (t, b) = (smooth(0.15, 0.6, k), 1.0 - smooth(0.65, 1.0, k));
                tip = w(-0.05, lerp(-0.62, 0.10, t * b), lerp(0.95, 1.15, t * b));
                grip = w(0.20, lerp(-0.34, -0.42, t), 0.05);
                face = Vec3::Y - f * lerp(0.25, -0.9, t * b);
                if k > 0.42 && self.kg > 0.0 {
                    self.fling(s, dir * 5.2 + Vec3::Y * 2.0 + vel, sounds);
                }
                if k >= 1.0 {
                    self.step = Step::Idle;
                }
            }
            Step::Lay { to } => {
                let k = self.t / 0.5;
                let u = smooth(0.0, 0.5, k) * (1.0 - smooth(0.7, 1.0, k));
                let target = to - f * 0.10 + Vec3::Y * 0.16;
                tip = tip.lerp(target, u);
                face = Vec3::Y + f * (u * 1.1 - 0.25);
                if k > 0.48 && self.kg > 0.0 {
                    self.lay(s, to, yaw, sounds);
                }
                if k >= 1.0 {
                    self.step = Step::Idle;
                }
            }
        }
        self.p = tip;
        self.q = turn_of(tip, grip, face);
        let ax = (grip - tip).normalize_or(Vec3::Y);
        let si = ax.cross(Vec3::Y).normalize_or(r);
        Grip {
            right: (
                self.at(v(0.0, 1.300, 0.032)),
                -ax - Vec3::Y * 0.3,
                -si * 0.9 + f * 0.4,
            ),
            left: (self.at(v(0.0, 0.62, 0.032)), Vec3::Y - ax * 0.2, si),
        }
    }
    /// What came off the ground goes on the blade, but for a little that flies up at `edge`.
    fn keep(&mut self, s: &mut impl Ground, got: f32, edge: Vec3, f: Vec3) {
        let spray = got * 0.10;
        if spray > 0.0 {
            s.burst(c3(edge), v3(f.x * 0.4, 0.9, f.z * 0.4), spray, 0.13, 0.5, self.rho - 40.0, v3(0.0, 1.0, 0.0));
        }
        self.set_load(s, self.kg + got - spray);
    }
    /// What is more than can be lifted slides off.
    fn spill(&mut self, s: &mut impl Ground, tip: Vec3) {
        let over = self.kg - self.most();
        if over > 0.0 {
            s.burst(c3(tip), v3(0.0, 0.2, 0.0), over, 0.15, 0.4, self.rho - 30.0, v3(0.0, 1.0, 0.0));
            self.set_load(s, self.most());
        }
    }
    /// The load leaves the blade at `vv`, most of it as stuff that flows, the rest as crumbs.
    fn fling(&mut self, s: &mut impl Ground, vv: Vec3, sounds: &mut Vec<Sound>) {
        let p = self.at(v(0.0, 0.2, 0.08));
        let kg = self.take(s);
        let wake = s.mpm_wake(c3(p + vv * 0.25), 0.05);
        s.mpm_ball(wake, c3(p), 0.14, kg * 0.6, c3(vv), 0.2);
        s.burst(c3(p), c3(vv), kg * 0.4, 0.13, 1.1, self.rho, v3(0.0, 1.0, 0.0));
        sounds.push(Sound::Heave(clamp(kg / self.most(), 0.3, 1.0)));
    }
    /// The load becomes a block at `to`.
    fn lay(&mut self, s: &mut impl Ground, to: Vec3, yaw: f32, sounds: &mut Vec<Sound>) {
        let kg = self.take(s);
        // an ellipsoid of 1.75 h by h by 1.25 h holds 9.16 h³: as big as its mass asks
        let h = clamp((kg / s.built_rho() / 9.16).cbrt(), 0.05, 0.22);
        let seed = s.rng().f() * 90.0;
        s.build_blob(
            &Blob {
                c: c3(to + Vec3::Y * (h * 0.55)),
                r: v3(h * 1.75, h, h * 1.25),
                q: Quat::from_rotation_y(yaw).to_array(),
                rough: 0.20,
                facets: 0.0,
                seed,
            },
            0.05,
            kg,
        );
        sounds.push(Sound::Lay(1.4));
    }
    /// Somebody else holds it, with a body of their own: the edge at `tip`, the handle at `grip`, the
    /// hollow towards `face`. While it `cuts`, what the edge meets in the ground goes on the blade.
    pub fn held(&mut self, s: &mut impl Ground, [tip, grip, face]: [Vec3; 3], cuts: bool, sounds: &mut Vec<Sound>) {
        let was = std::mem::replace(&mut self.p, tip);
        self.q = turn_of(tip, grip, face);
        let f = (tip - grip).with_y(0.0).normalize_or(Vec3::Z);
        if cuts {
            let (y, floor) = (s.surf(tip.x, tip.z), s.base(tip.x, tip.z) + 0.03);
            let full = self.most() >= LIFT && self.kg >= LIFT;
            if tip.y < y && !full && was.distance(tip) < 0.2 {
                let got = s.carve_strip(tip.x, tip.z, f.x.atan2(f.z), 0.17, 0.10, tip.y.max(floor), 0.015, 0.025);
                self.keep(s, got, v(tip.x, y, tip.z), f);
            }
            if !self.went {
                sounds.push(Sound::Cut(if y - floor < 0.25 { 1.6 } else { 1.3 }));
            }
        } else if self.went {
            self.spill(s, tip);
        }
        self.went = cuts;
        self.step = Step::Idle;
    }
    /// Whoever holds it lets the load go: it flies off at `speed`, or stays as a block at `to`.
    pub fn let_go(&mut self, s: &mut impl Ground, speed: Vec3, to: Option<Vec3>, sounds: &mut Vec<Sound>) {
        if self.kg <= 0.0 {
            return;
        }
        let f = (self.at(Vec3::NEG_Y) - self.p).with_y(0.0);
        match to {
            Some(to) => self.lay(s, to, f.x.atan2(f.z), sounds),
            None => self.fling(s, speed, sounds),
        }
    }
    /// True while a cut, heave or lay is under way.
    pub fn busy(&self) -> bool {
        self.step != Step::Idle
    }
}
