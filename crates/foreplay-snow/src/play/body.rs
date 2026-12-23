//! The figure in the parka: one skinned distance-field mesh, two-bone limbs, feet that stay where they
//! land. The feet only ever stand on snow they have really pressed down.
use super::build::turn;
use super::glove::{Skin, capsule, strongest};
use super::{Event, c3, g3};
use crate::util::{clamp, lerp, smin, smooth};
use crate::{Snow, v3, volume::Mesh};
use bevy_math::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3};

const UP: Vec3 = Vec3::Y;
const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}
// rest pose: faces +z, right side at -x
const PELVIS: Vec3 = v(0.0, 0.95, 0.0);
const CHEST: Vec3 = v(0.0, 1.18, 0.0);
const NECK: Vec3 = v(0.0, 1.47, 0.0);
const HEAD: Vec3 = v(0.0, 1.56, 0.01);
const CROWN: Vec3 = v(0.0, 1.80, 0.01);
const SHOULDER: Vec3 = v(-0.185, 1.405, 0.0);
const ELBOW: Vec3 = v(-0.300, 1.165, -0.01);
const WRIST: Vec3 = v(-0.385, 0.935, 0.02);
const HIP: Vec3 = v(-0.092, 0.93, 0.0);
const KNEE: Vec3 = v(-0.102, 0.515, 0.015);
const ANKLE: Vec3 = v(-0.108, 0.095, -0.015);
const TOE: Vec3 = v(-0.115, 0.05, 0.15);
pub const BONES: usize = 13;
fn flip(p: Vec3) -> Vec3 {
    v(-p.x, p.y, p.z)
}
/// Both ends of each bone: spine, head, right arm, left arm, right leg, left leg.
pub(super) fn segments() -> [(Vec3, Vec3); BONES] {
    let arm = [(SHOULDER, ELBOW), (ELBOW, WRIST)];
    let leg = [(HIP, KNEE), (KNEE, ANKLE), (ANKLE, TOE)];
    let m = |(a, b): (Vec3, Vec3)| (flip(a), flip(b));
    [
        (PELVIS, CHEST),
        (CHEST, NECK),
        (HEAD, CROWN),
        arm[0],
        arm[1],
        m(arm[0]),
        m(arm[1]),
        leg[0],
        leg[1],
        leg[2],
        m(leg[0]),
        m(leg[1]),
        m(leg[2]),
    ]
}
fn ell(p: Vec3, c: Vec3, r: Vec3) -> f32 {
    let k = ((p - c) / r).length();
    (k - 1.0) * r.min_element() * (0.6 + 0.4 * k)
}
/// Distance to each garment: parka 1, trousers 2, boots 3, face 5, beanie 4, goggles 7, scarf 6.
/// Where the pockets sit, back and front, on the drawn parka.
const POCKETS: (f32, f32) = (0.1, 0.165);
/// The hood folded round the neck and the two front pockets, with the pockets between `pockets`
/// (back and front, in z).
fn trim(p: Vec3, pockets: (f32, f32)) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let hood = (x.hypot(z + 0.035) - 0.098).hypot((y - 1.475) * 0.8 + (z + 0.02) * 0.35) - 0.040;
    let pocket = ((x.abs() - 0.105).abs() - 0.05)
        .max((y - 1.0).abs() - 0.055)
        .max(z - pockets.1)
        .max(pockets.0 - z);
    hood.min(pocket)
}
/// Knit cuffs where the gloves meet the sleeves, for the human body whose hands are gloved.
fn cuffs(p: Vec3) -> f32 {
    let q = v(p.x.abs(), p.y, p.z);
    let (e, w) = (flip(ELBOW), flip(WRIST));
    let a = (w - e).normalize();
    let t = (q - w).dot(a);
    let r = (q - w - a * t).length();
    ((r - 0.045).abs() - 0.009).max((t + 0.035).abs() - 0.028)
}
fn parts(p: Vec3) -> [(u8, f32); 7] {
    let (x, y, z) = (p.x, p.y, p.z);
    let q = v(x.abs(), y, z);
    let mut parka = ell(p, v(0.0, 1.25, -0.005), v(0.205, 0.27, 0.150));
    parka = smin(parka, ell(p, v(0.0, 1.0, 0.0), v(0.190, 0.20, 0.155)), 0.08);
    parka = smin(
        parka,
        capsule(q, v(0.10, 1.42, 0.0), v(0.185, 1.405, 0.0), 0.075, 0.072),
        0.05,
    )
    .max(0.845 + 0.01 * (x * 30.0).sin() - y);
    let arm = capsule(
        q,
        v(0.185, 1.405, 0.0),
        v(0.300, 1.165, -0.01),
        0.073,
        0.060,
    )
    .min(capsule(
        q,
        v(0.300, 1.165, -0.01),
        v(0.378, 0.953, 0.018),
        0.060,
        0.048,
    ));
    parka = smin(parka, arm + 0.003 * ((y + q.x) * 70.0).sin(), 0.035);
    parka = smin(parka, trim(p, POCKETS), 0.012);
    let mut trousers = ell(p, v(0.0, 0.92, -0.005), v(0.165, 0.13, 0.130));
    trousers = smin(
        trousers,
        capsule(q, v(0.092, 0.90, 0.0), v(0.102, 0.515, 0.015), 0.092, 0.070),
        0.03,
    );
    trousers = smin(
        trousers,
        capsule(q, v(0.102, 0.515, 0.015), v(0.106, 0.24, 0.0), 0.069, 0.066),
        0.02,
    ) + 0.003 * (y * 60.0 + (x * 20.0).sin()).sin();
    let mut boots = capsule(
        q,
        v(0.106, 0.27, -0.012),
        v(0.108, 0.10, -0.015),
        0.066,
        0.058,
    );
    boots = smin(
        boots,
        v(
            (q.x - 0.112) * 0.95,
            (y - 0.055) * 1.15,
            z - clamp(z, -0.03, 0.105),
        )
        .length()
            - 0.056,
        0.03,
    );
    let l = Vec2::new(
        (q.x - 0.112).abs() - 0.040 - 0.004 * (z * 20.0).sin(),
        (z - 0.037).abs() - 0.108,
    );
    boots = smin(
        boots,
        (l.max(Vec2::ZERO).length() + l.max_element().min(0.0) - 0.016)
            .max((y - 0.015).abs() - 0.015),
        0.006,
    );
    boots = boots.min(
        (((q.x - 0.106).hypot(z + 0.012) - 0.066).abs() - 0.010).max((y - 0.275).abs() - 0.02),
    );
    let mut face = ell(p, v(0.0, 1.635, 0.012), v(0.080, 0.115, 0.098));
    face = smin(
        face,
        ell(p, v(0.0, 1.625, 0.112), v(0.013, 0.020, 0.016)),
        0.02,
    );
    face = smin(
        face,
        capsule(p, v(0.0, 1.45, -0.01), v(0.0, 1.56, 0.0), 0.058, 0.058),
        0.03,
    );
    let mut hat = ell(p, v(0.0, 1.668, 0.004), v(0.100, 0.120, 0.114)).max(1.672 - y + z * 0.12);
    hat = smin(
        hat,
        (x.hypot((z - 0.004) * 0.88) - 0.094).hypot((y - 1.688 - z * 0.10) * 0.62) - 0.0165,
        0.008,
    );
    hat = hat.min(
        v(x, y - 1.808, z + 0.012).length()
            - 0.036
            - 0.004 * (x * 260.0).sin() * (y * 260.0).sin() * (z * 260.0).sin(),
    );
    let goggles = ell(p, v(0.0, 1.648, 0.016), v(0.092, 0.042, 0.106))
        .max(0.045 - z)
        .min(((x.hypot((z - 0.012) * 0.84) - 0.087).abs() - 0.003).max((y - 1.65).abs() - 0.014));
    let scarf = (x.hypot((z - 0.012) * 0.92) - 0.082 - 0.01 * (y * 50.0 + x * 9.0).sin())
        .hypot((y - 1.522 - z * 0.16) * 0.55)
        - 0.034
        - 0.004 * (x.atan2(z) * 9.0 + y * 60.0).sin();
    [
        (1, parka),
        (2, trousers),
        (3, boots),
        (5, face),
        (4, hat),
        (7, goggles),
        (6, scarf),
    ]
}
/// The figure: MHR's human body under the parka when its file is there (see `human`), with the
/// boots, beanie, goggles and scarf drawn as before; otherwise the drawn figure alone.
pub fn build(s: &mut Snow) -> (Mesh, Skin) {
    match super::human::Grig::load().and_then(|g| super::human::dress(&g, &segments())) {
        Some((mut body, mut skin)) => {
            let (kit, kit_skin) = drawn(s, &[3, 4, 6, 7], super::human::POCKETS);
            let base = (body.v.len() / 8) as u32;
            body.v.extend_from_slice(&kit.v);
            body.i.extend(kit.i.iter().map(|i| i + base));
            skin.extend(kit_skin);
            (body, skin)
        }
        None => drawn(s, &[1, 2, 3, 4, 5, 6, 7], None),
    }
}
/// The garments numbered in `keep`, meshed from their distance fields and skinned, and the parka's
/// hood and pockets alone (pockets between these z) when the parka itself comes from elsewhere.
fn drawn(s: &mut Snow, keep: &[u8], trim_at: Option<(f32, f32)>) -> (Mesh, Skin) {
    let all = |p: Vec3| {
        let mut e = parts(p);
        if let Some(at) = trim_at {
            e[0].1 = trim(p, at);
            e[6].1 = e[6].1.min(cuffs(p));
        }
        e.into_iter()
            .filter(|e| keep.contains(&e.0) || (e.0 == 1 && trim_at.is_some()))
    };
    let mut m = s.mesh_sdf(v3(-0.46, -0.01, -0.24), v3(0.46, 1.86, 0.24), 0.0115, |p| {
        all(g3(p)).fold(1.0, |d, e| e.1.min(d))
    });
    let seg = segments();
    let skin =
        m.v.chunks_exact_mut(8)
            .map(|q| {
                let p = v(q[0], q[1], q[2]);
                let id = all(p)
                    .fold((1, 9.0), |b, e| if e.1 < b.1 { e } else { b })
                    .0;
                q[6] = id as f32;
                let of: &[u8] = match id {
                    1 => &[0, 1, 3, 4, 5, 6],
                    2 => &[0, 7, 8, 10, 11],
                    3 => &[8, 9, 11, 12],
                    6 if p.y < 1.2 => &[4, 6],
                    5 | 6 => &[1, 2],
                    _ => &[2],
                };
                let w = of.iter().map(|&k| {
                    let (a, b) = seg[k as usize];
                    let other = k > 2 && a.x.signum() != p.x.signum();
                    let thigh = k == 7 || k == 10;
                    if other && !thigh {
                        return (k, 0.0);
                    }
                    let mut d = capsule(p, a, b, 0.0, 0.0);
                    if other {
                        d += p.x.abs() * 2.0;
                    }
                    d = match (id, k) {
                        (1, 0) => (d - 0.12).max(0.0) * 1.3 + (p.y - 1.14).max(0.0) * 0.9,
                        (1, 1) => (d - 0.12).max(0.0) * 1.3 + (1.16 - p.y).max(0.0) * 0.9,
                        (2, 0) => (d - 0.06).max(0.0) + (0.93 - p.y).max(0.0) * 0.8,
                        _ => (d - 0.035).max(0.0),
                    };
                    (k, (-(d / 0.030).powi(2)).exp())
                });
                strongest(w.collect())
            })
            .collect();
    (m, skin)
}
fn basis(a: Vec3, b: Vec3, pole: Vec3) -> Mat4 {
    let y = (b - a).normalize_or(UP);
    let z = pole.reject_from_normalized(y).normalize_or(Vec3::Z);
    Mat4::from_mat3(Mat3::from_cols(y.cross(z), y, z))
}
/// Elbow or knee from both ends; `c` is pulled in when it is out of reach.
fn bend(a: Vec3, c: &mut Vec3, l1: f32, l2: f32, pole: Vec3) -> Vec3 {
    let mut d = *c - a;
    let most = (l1 + l2) * 0.999;
    if d.length() > most {
        d = d.normalize() * most;
        *c = a + d;
    }
    let l = d.length().max((l1 - l2).abs() * 1.02 + 1e-4);
    let u = d.normalize_or(-UP);
    let h = (l1 * l1 - l2 * l2 + l * l) / (2.0 * l);
    a + u * h
        + pole.reject_from_normalized(u).normalize_or(Vec3::Z) * (l1 * l1 - h * h).max(0.0).sqrt()
}

#[derive(Clone, Copy, Debug)]
struct Foot {
    /// -1 right, +1 left
    s: f32,
    p: Vec3,
    yaw: f32,
    pitch: f32,
    /// 0 to 1 through the step; 1 stands
    t: f32,
    len: f32,
    from: Vec3,
}
#[derive(Debug)]
pub struct Body {
    pub pos: Vec2,
    pub yaw: f32,
    pub vel: Vec2,
    pub crouch: f32,
    pub lean: f32,
    /// height of a jump above the footprints
    pub air: f32,
    pub hip: Option<f32>,
    feet: [Foot; 2],
    last: usize,
    sway: f32,
    swing: [f32; 2],
    pub bones: [Mat4; BONES],
    rest: [Mat4; BONES],
    /// pelvis, chest, head, knees, ankles: what pushes loose snow aside
    pub joints: [Vec3; 7],
    /// right and left wrist held at a place (with the elbow's pole) instead of swinging
    pub reach: [Option<(Vec3, Vec3)>; 2],
    /// the middle of each palm, right then left
    pub hands: [Vec3; 2],
}
impl Body {
    pub fn new() -> Body {
        let rest = segments()
            .iter()
            .enumerate()
            .map(|(i, (a, b))| {
                (Mat4::from_translation(*a)
                    * basis(*a, *b, if i == 9 || i == 12 { UP } else { Vec3::Z }))
                .inverse()
            })
            .collect::<Vec<_>>();
        let foot = |s| Foot {
            s,
            p: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            t: 1.0,
            len: 0.4,
            from: Vec3::ZERO,
        };
        Body {
            pos: Vec2::ZERO,
            yaw: 0.0,
            vel: Vec2::ZERO,
            crouch: 0.0,
            lean: 0.0,
            air: 0.0,
            hip: None,
            feet: [foot(-1.0), foot(1.0)],
            last: 0,
            sway: 0.0,
            swing: [0.0; 2],
            bones: [Mat4::IDENTITY; BONES],
            rest: std::array::from_fn(|i| rest[i]),
            joints: [Vec3::ZERO; 7],
            reach: [None; 2],
            hands: [Vec3::ZERO; 2],
        }
    }
    pub fn stand_at(&mut self, s: &mut Snow, p: Vec2, yaw: f32, out: &mut Vec<Event>) {
        (self.pos, self.yaw, self.vel, self.hip) = (p, yaw, Vec2::ZERO, None);
        for i in 0..2 {
            self.feet[i] = Foot {
                p: self.home(self.feet[i].s, 0.11),
                yaw,
                t: 1.0,
                ..self.feet[i]
            };
            self.land(s, i, 45.0, out);
        }
    }
    fn home(&self, s: f32, apart: f32) -> Vec3 {
        let (sn, cs) = self.yaw.sin_cos();
        v(
            self.pos.x + s * apart * cs,
            0.0,
            self.pos.y - s * apart * sn,
        )
    }
    fn land(&mut self, s: &mut Snow, i: usize, kpa: f32, out: &mut Vec<Event>) {
        let f = self.feet[i];
        let seed = (s.d.rng.f() * 1e6) as u32;
        let r = s.stamp_foot(f.p.x, f.p.z, f.yaw, 0.31, 0.115, kpa, seed);
        self.feet[i].p.y = Self::sole(s, &f);
        out.push(Event::Step {
            sink: r.sink,
            crust: r.broke,
        });
    }
    /// The highest snow or stone under the boot along its centre line.
    fn sole(s: &Snow, f: &Foot) -> f32 {
        let (sn, cs) = f.yaw.sin_cos();
        [-0.08, 0.0, 0.09]
            .iter()
            .map(|a| s.f.surf(f.p.x + sn * a, f.p.z + cs * a))
            .fold(-9.0, f32::max)
            - 0.004
    }
    /// Both boots land hard: a jump comes down.
    pub fn stomp(&mut self, s: &mut Snow, out: &mut Vec<Event>) {
        for i in 0..2 {
            self.feet[i].p = self.home(self.feet[i].s, 0.11);
            self.land(s, i, 130.0, out);
        }
        for i in 0..8 {
            let (sn, cs) = (i as f32 / 8.0 * 6.283).sin_cos();
            let (x, z) = (self.pos.x + sn * 0.28, self.pos.y + cs * 0.28);
            let y = s.f.surf(x, z);
            let kg = s.f.carve(x, y + 0.02, z, 0.08, 0.06, 0.08, 0.0, 1.0);
            s.burst(
                v3(x, y + 0.05, z),
                v3(sn * 1.4, 1.5, cs * 1.4),
                kg,
                0.06,
                0.8,
                170.0,
                c3(UP),
            );
        }
    }
    /// Follow the walker to `to`: the gait plants, lifts and predicts by itself.
    pub fn walk(&mut self, s: &mut Snow, to: Vec2, yaw: f32, dt: f32, out: &mut Vec<Event>) {
        self.yaw += turn(yaw - self.yaw) * (dt * 9.0).min(1.0);
        self.vel = (to - self.pos) / dt;
        let step = to - self.pos;
        self.pos = to;
        if self.air > 0.0 {
            for f in &mut self.feet {
                f.p += v(step.x, 0.0, step.y);
                f.t = 1.0;
            }
            return;
        }
        let speed = self.vel.length();
        let len = clamp(0.52 - 0.07 * speed, 0.24, 0.5);
        let deep = s.f.depth(to.x, to.y);
        for i in 0..2 {
            let mut f = self.feet[i];
            if f.t >= 1.0 {
                // the snow under a planted boot can be dug away or slump
                let y = Self::sole(s, &f);
                if y < f.p.y {
                    self.feet[i].p.y = y.max(f.p.y - 2.5 * dt);
                }
                continue;
            }
            f.t = (f.t + dt / f.len).min(1.0);
            let h = self.home(f.s, 0.105);
            let to = v(
                h.x + self.vel.x * f.len * 0.62,
                0.0,
                h.z + self.vel.y * f.len * 0.62,
            );
            let (k, was) = (f.t, f.p);
            let e = k * k * (3.0 - 2.0 * k);
            (f.p.x, f.p.z) = (lerp(f.from.x, to.x, e), lerp(f.from.z, to.z, e));
            f.yaw += turn(self.yaw - f.yaw) * (dt * 14.0).min(1.0);
            let top =
                f.from.y.max(s.f.surf(f.p.x, f.p.z)) + 0.05 + 0.10 * clamp(deep / 0.5, 0.0, 1.0);
            let arc = (std::f32::consts::PI * (k * 1.05).min(1.0)).sin();
            f.p.y =
                lerp(f.from.y, s.f.surf(to.x, to.z), smooth(0.2, 1.0, k)) * (1.0 - arc) + top * arc;
            f.pitch = (k * std::f32::consts::PI * 1.6).sin() * -0.55 * clamp(speed + 0.3, 0.0, 1.0);
            // the boot drags the lip of the last print with it
            let y = f.p.y - 0.03;
            if k > 0.12 && k < 0.75 && deep > 0.12 && s.f.surf(f.p.x, f.p.z) > y + 0.01 {
                s.plough(
                    (was.x, was.z),
                    (f.p.x + 1e-4, f.p.z),
                    0.075,
                    y,
                    0.45,
                    0.32,
                    0.9,
                    dt.max(0.008),
                );
            }
            if f.t >= 1.0 {
                f.pitch = 0.0;
            }
            self.feet[i] = f;
            if f.t >= 1.0 {
                self.land(s, i, 45.0, out);
            }
        }
        if self.feet.iter().all(|f| f.t >= 1.0) {
            let off = self
                .feet
                .map(|f| ((self.home(f.s, 0.105) - f.p) * v(1.0, 0.0, 1.0)).length());
            let twist = turn(self.yaw - self.feet[0].yaw).abs();
            let (i, d) = if off[0] > off[1] {
                (0, off[0])
            } else {
                (1, off[1])
            };
            if d > lerp(0.06, 0.17, clamp(speed, 0.0, 1.0)) || twist > 0.5 {
                let i = if twist > 0.5 && d < 0.06 {
                    1 - self.last
                } else {
                    i
                };
                let f = &mut self.feet[i];
                (f.t, f.len, f.from) = (0.0, len, f.p);
                self.last = i;
            }
        }
    }
    pub fn pose(&mut self, dt: f32) {
        let (fr, fl) = (self.feet[0], self.feet[1]);
        let q = Quat::from_rotation_y(self.yaw);
        let (fwd, rt) = (q * Vec3::Z, q * -Vec3::X);
        let speed = self.vel.length();
        let ease = |r: f32| 1.0 - (-dt * r).exp();
        let planted = self
            .feet
            .iter()
            .filter(|f| f.t >= 1.0)
            .map(|f| f.p.y)
            .fold(9.0, f32::min);
        let low = if planted < 8.0 {
            planted
        } else {
            fr.p.y.min(fl.p.y)
        };
        let want = low + self.air + 0.935 - 0.045 * clamp(speed, 0.0, 1.0) - self.crouch * 0.46;
        let hip = self.hip.map_or(want, |h| h + (want - h) * ease(11.0));
        self.hip = Some(hip);
        let mid = (fr.p + fl.p) * 0.5;
        let to = if fr.t < 1.0 {
            1.0
        } else if fl.t < 1.0 {
            -1.0
        } else {
            0.0
        };
        self.sway += (to - self.sway) * ease(9.0);
        let pelvis = v(
            lerp(self.pos.x, mid.x, 0.35),
            hip,
            lerp(self.pos.y, mid.z, 0.35),
        ) + fwd * (self.lean * 0.05 - self.crouch * 0.10)
            - rt * (self.sway * 0.022);
        let qp = q * Quat::from_euler(EulerRot::YXZ, 0.0, self.lean, self.sway * 0.035);
        let qc = q * Quat::from_euler(EulerRot::YXZ, 0.0, self.lean + 0.03, -self.sway * 0.03);
        let chest = pelvis + qp * (CHEST - PELVIS);
        let (neck, head) = (chest + qc * (NECK - CHEST), chest + qc * (HEAD - CHEST));
        let crown = head + qc * (CROWN - HEAD);
        let mut set = |i: usize, a: Vec3, b: Vec3, pole: Vec3| {
            self.bones[i] = Mat4::from_translation(a) * basis(a, b, pole) * self.rest[i]
        };
        set(0, pelvis, chest, qp * Vec3::Z);
        set(1, chest, neck, qc * Vec3::Z);
        set(2, head, crown, qc * Vec3::Z);
        self.joints[..3].copy_from_slice(&[pelvis, chest, head]);
        for (k, f, i) in [(0, fr, 7), (1, fl, 10)] {
            let side = |p: Vec3| if k == 0 { p } else { flip(p) };
            let hip = pelvis + qp * (side(HIP) - PELVIS);
            let fy = Quat::from_euler(EulerRot::YXZ, f.yaw, f.pitch, 0.0);
            let sole = f.p + UP * self.air;
            let mut ankle = sole + fy * v(0.0, 0.095, -0.015);
            let knee = bend(
                hip,
                &mut ankle,
                HIP.distance(KNEE),
                KNEE.distance(ANKLE),
                v(f.yaw.sin(), 0.05, f.yaw.cos()) - rt * (f.s * 0.12),
            );
            set(i, hip, knee, fy * Vec3::Z);
            set(i + 1, knee, ankle, fy * Vec3::Z);
            set(
                i + 2,
                ankle,
                sole + fy * v(f.s * 0.007, 0.05, 0.15),
                fy * UP,
            );
            self.joints[3 + k] = knee;
            self.joints[5 + k] = ankle;
        }
        // each arm swings with the opposite foot
        for (k, f, i) in [(0, fl, 3), (1, fr, 5)] {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let shoulder = chest + qc * (if k == 0 { SHOULDER } else { flip(SHOULDER) } - CHEST);
            let ahead = clamp(
                (f.p.x - self.pos.x) * fwd.x + (f.p.z - self.pos.y) * fwd.z,
                -0.4,
                0.4,
            );
            self.swing[k] += (ahead - self.swing[k]) * ease(10.0);
            let a = self.swing[k];
            let mut wrist = shoulder
                + v(0.0, a.abs() * 0.12 - 0.475, 0.0)
                + fwd * (0.07 + a * 0.75)
                + rt * (0.06 * s);
            let mut pole = -fwd * 0.9 - UP * 0.55 + rt * (0.45 * s);
            if let Some((w, p)) = self.reach[k] {
                (wrist, pole) = (w, p);
            }
            let elbow = bend(
                shoulder,
                &mut wrist,
                SHOULDER.distance(ELBOW),
                ELBOW.distance(WRIST),
                pole,
            );
            set(i, shoulder, elbow, -pole);
            set(i + 1, elbow, wrist, -pole);
            self.hands[k] = wrist + (wrist - elbow).normalize_or(-UP) * 0.085;
        }
    }
    /// Loose snow is pushed aside by these.
    pub fn spheres(&self, s: &mut Snow) {
        let vel = v3(self.vel.x, 0.0, self.vel.y);
        for (p, r) in self
            .joints
            .iter()
            .zip([0.19, 0.21, 0.15, 0.10, 0.10, 0.09, 0.09])
        {
            s.d.spheres.push(crate::debris::Sphere {
                c: c3(*p),
                r,
                v: vel,
            });
        }
    }
}
impl Default for Body {
    fn default() -> Body {
        Body::new()
    }
}
