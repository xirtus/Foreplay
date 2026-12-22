//! A surfer: one skinned distance-field mesh, two-bone limbs worked out directly, bare feet that stay
//! where they land. Every print on the beach is one of these feet pressing the sand it stood on.
use super::{
    glove::{Hand, capsule, strongest},
    solids::*,
    stage::*,
};
use crate::render::{Mat, MeshId, Node, NodeId, Paint, scene::Skin};
use crate::{util::smin, v3, volume::Mesh};
use bevy_math::{Mat4, Vec2, Vec3};
use std::f32::consts::PI;

pub const BONES: usize = 13;
/// the middle of the sole, ahead of the ankle
const SOLE: f32 = 0.045;

// at rest, facing +z; the right side is at -x, so the left is as given
const PELVIS: Vec3 = Vec3::new(0.0, 0.95, 0.0);
const CHEST: Vec3 = Vec3::new(0.0, 1.18, 0.0);
const NECK: Vec3 = Vec3::new(0.0, 1.47, 0.0);
const HEAD: Vec3 = Vec3::new(0.0, 1.56, 0.01);
const CROWN: Vec3 = Vec3::new(0.0, 1.80, 0.01);
const SH: Vec3 = Vec3::new(0.185, 1.405, 0.0);
const EL: Vec3 = Vec3::new(0.300, 1.165, -0.01);
const WR: Vec3 = Vec3::new(0.385, 0.935, 0.02);
const HP: Vec3 = Vec3::new(0.092, 0.93, 0.0);
const KN: Vec3 = Vec3::new(0.102, 0.515, 0.015);
const AN: Vec3 = Vec3::new(0.108, 0.095, -0.015);
const TO: Vec3 = Vec3::new(0.115, 0.05, 0.15);
fn right(p: Vec3) -> Vec3 {
    v(-p.x, p.y, p.z)
}
/// pelvis, chest, head, right arm, left arm, right leg, left leg: where each bone runs from and to
pub fn segments() -> [(Vec3, Vec3); BONES] {
    [
        (PELVIS, CHEST),
        (CHEST, NECK),
        (HEAD, CROWN),
        (right(SH), right(EL)),
        (right(EL), right(WR)),
        (SH, EL),
        (EL, WR),
        (right(HP), right(KN)),
        (right(KN), right(AN)),
        (right(AN), right(TO)),
        (HP, KN),
        (KN, AN),
        (AN, TO),
    ]
}
fn ell(p: Vec3, c: [f32; 3], r: [f32; 3]) -> f32 {
    let r = Vec3::from(r);
    let k = ((p - Vec3::from(c)) / r).length();
    (k - 1.0) * r.min_element() * (0.6 + 0.4 * k)
}
fn bit(p: Vec3, a: Vec3, b: Vec3, t1: f32, r0: f32, r1: f32) -> f32 {
    capsule(p, a, a.lerp(b, t1), r0, r1)
}
/// Suit, skin, hair, straw hat and glasses, each with its material number.
fn parts(p: Vec3) -> [(u8, f32); 5] {
    let m = v(p.x.abs(), p.y, p.z);
    let suit = {
        let mut d = ell(p, [0.0, 1.29, -0.004], [0.178, 0.20, 0.112]);
        d = smin(d, ell(p, [0.0, 1.08, 0.002], [0.138, 0.17, 0.098]), 0.09);
        d = smin(d, ell(p, [0.0, 0.945, -0.008], [0.160, 0.115, 0.112]), 0.07);
        let yoke = capsule(m, v(0.06, 1.43, -0.008), v(0.180, 1.400, 0.0), 0.052, 0.056);
        d = smin(d, yoke, 0.05);
        let collar = capsule(p, v(0.0, 1.44, -0.012), v(0.0, 1.492, -0.004), 0.064, 0.060);
        d = smin(d, collar, 0.03);
        d = smin(d, bit(m, SH, EL, 0.62, 0.056, 0.047), 0.03);
        smin(d, bit(m, HP, KN, 0.60, 0.086, 0.071), 0.035)
    };
    let skin = {
        let mut d = ell(p, [0.0, 1.655, 0.008], [0.076, 0.108, 0.094]);
        d = smin(d, ell(p, [0.0, 1.590, 0.040], [0.046, 0.050, 0.050]), 0.04);
        let nose = capsule(p, v(0.0, 1.655, 0.098), v(0.0, 1.622, 0.118), 0.009, 0.0135);
        d = smin(d, nose, 0.014);
        d = smin(d, ell(m, [0.078, 1.640, 0.0], [0.012, 0.030, 0.020]), 0.008);
        let neck = capsule(p, v(0.0, 1.50, -0.008), v(0.0, 1.57, 0.0), 0.050, 0.050);
        d = smin(d, neck, 0.025);
        let belly = EL.lerp(WR, 0.35);
        let mut a = capsule(m, SH, EL, 0.046, 0.039);
        a = smin(a, capsule(m, EL, belly, 0.037, 0.040), 0.02);
        a = smin(a, capsule(m, belly, WR, 0.040, 0.0265), 0.02);
        let mut l = capsule(m, HP, KN, 0.078, 0.051);
        l = smin(
            l,
            ell(m, [0.102, 0.515, 0.030], [0.042, 0.050, 0.040]),
            0.02,
        );
        l = smin(l, capsule(m, KN, AN, 0.046, 0.034), 0.02);
        l = smin(
            l,
            ell(m, [0.104, 0.365, -0.022], [0.050, 0.115, 0.052]),
            0.03,
        );
        d.min(a).min(l.max(0.085 - p.y))
    };
    let hair = {
        let d = ell(p, [0.0, 1.672, -0.012], [0.087, 0.112, 0.100])
            .max(p.z - 0.045 + (p.y - 1.66) * 0.3);
        smin(d, tail(p), 0.03) + 0.003 * (p.x * 210.0 + p.y * 40.0).sin()
    };
    let (hat, glasses) = (hat(p), glasses(p, false));
    [(1, suit), (5, skin), (6, hair), (4, hat), (7, glasses)]
}
/// The ponytail.
fn tail(p: Vec3) -> f32 {
    capsule(
        p,
        v(0.0, 1.60, -0.085),
        v(0.006, 1.47, -0.088),
        0.032,
        0.014,
    )
}
/// The straw hat.
fn hat(p: Vec3) -> f32 {
    let r = Vec2::new(p.x, p.z - 0.004).length();
    let top = ell(p, [0.0, 1.690, 0.004], [0.099, 0.100, 0.112]).max(1.692 - p.y);
    let wave = 0.010 * (p.x.atan2(p.z) * 2.0).cos();
    let brim = (r - 0.205).max((p.y - 1.698 + r * r * 0.55 - wave).abs() - 0.0078);
    smin(top, brim, 0.010)
}
/// The sunglasses.
fn glasses(p: Vec3, front: bool) -> f32 {
    let m = v(p.x.abs(), p.y, p.z);
    let lens = ell(m, [0.034, 1.652, 0.083], [0.031, 0.024, 0.018]).max(0.082 - p.z);
    let round = Vec2::new(p.x, (p.z - 0.006) * 0.80).length();
    let frame = ((round - 0.083).abs() - 0.0035)
        .max((p.y - 1.657).abs() - 0.006)
        .max(p.z - 0.085);
    // on a head of another shape only the front of the frame is kept; the arms would float
    lens.min(if front { frame.max(-0.03 - p.z) } else { frame })
}
/// The left foot at its own finer grain, in the rest pose of its ankle.
fn foot(p: Vec3) -> f32 {
    let q = v(0.108 - p.x, p.y, p.z - SOLE); // x towards the big toe
    let cap = |a: [f32; 3], b: [f32; 3], r0, r1| capsule(q, a.into(), b.into(), r0, r1);
    let mut d = cap([0.0, 0.036, -0.092], [0.0, 0.032, -0.060], 0.030, 0.030);
    for (a, b, r0, r1, k) in [
        (
            [0.0, 0.050, -0.078],
            [0.0, 0.100, -0.066],
            0.030,
            0.032,
            0.03,
        ),
        (
            [0.0, 0.088, -0.052],
            [0.004, 0.050, 0.008],
            0.034,
            0.030,
            0.035,
        ),
        (
            [0.012, 0.042, 0.0],
            [0.018, 0.024, 0.045],
            0.029,
            0.024,
            0.025,
        ),
        (
            [-0.012, 0.030, -0.02],
            [-0.019, 0.019, 0.034],
            0.024,
            0.019,
            0.025,
        ),
        (
            [0.0, 0.10, -0.062],
            [0.0, 0.118, -0.060],
            0.0335,
            0.0335,
            0.02,
        ),
    ] {
        d = smin(d, cap(a, b, r0, r1), k);
    }
    let ankle = ell(q, [0.031, 0.098, -0.058], [0.011, 0.014, 0.013]).min(ell(
        q,
        [-0.032, 0.090, -0.064],
        [0.011, 0.013, 0.012],
    ));
    d = smin(d, ankle, 0.012);
    for (a, b, r) in [
        ([0.026, 0.017, 0.060], [0.030, 0.0145, 0.098], 0.0145f32),
        ([0.006, 0.013, 0.058], [0.006, 0.0105, 0.099], 0.0102),
        ([-0.010, 0.012, 0.054], [-0.012, 0.0100, 0.092], 0.0096),
        ([-0.024, 0.011, 0.048], [-0.027, 0.0095, 0.082], 0.0090),
        ([-0.036, 0.010, 0.038], [-0.040, 0.0090, 0.069], 0.0086),
    ] {
        d = smin(d, cap(a, b, r, r * 0.96), 0.006);
        let x = q.x - b[0];
        let nail = Vec2::new(x * 1.1, q.z - b[2] - r * 0.25).length() - r * 0.62;
        d = d.min(nail.max((q.y - b[1] - r * 0.92 + x * x * 22.0).abs() - 0.0014));
    }
    d.max(0.0015 - p.y).max(p.y - 0.150)
}
fn build(st: &mut Stage) -> (Mesh, Skin) {
    if let Some(found) = super::person::surfer(&segments()) {
        return person(st, found);
    }
    let (lo, hi) = (v3(-0.46, 0.06, -0.21), v3(0.46, 1.83, 0.22));
    let mut m = mesh_sdf(&mut st.s, lo, hi, 0.0092, |p| {
        parts(p).iter().map(|d| d.1).fold(1.0, f32::min)
    });
    let seg = segments();
    let skin =
        m.v.chunks_exact_mut(8)
            .map(|c| {
                let p = Vec3::new(c[0], c[1], c[2]);
                let id = parts(p)
                    .into_iter()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(1, |d| d.0);
                c[6] = id as f32;
                let may: &[usize] = match id {
                    1 => &[0, 1, 3, 5, 7, 10],
                    5 => &[1, 2, 3, 4, 5, 6, 7, 8, 10, 11],
                    _ => &[2],
                };
                let w = may.iter().map(|&k| {
                    let (a, b) = seg[k];
                    let thigh = k == 7 || k == 10;
                    let other = a.x.signum() != p.x.signum();
                    if k > 2 && !thigh && other {
                        return (k as u8, 0.0);
                    }
                    let mut q = capsule(p, a, b, 0.0, 0.0);
                    if thigh && other {
                        q += p.x.abs() * 2.0;
                    }
                    q = match (id, k) {
                        (5, 2) if p.y > 1.5 => 0.0,
                        (5, 1) if p.y > 1.5 => (p.y - 1.54).max(0.0) * 2.0,
                        (5, _) if p.y > 1.5 => 1.0,
                        (1, 0) => (q - 0.12).max(0.0) * 1.3 + (p.y - 1.14).max(0.0) * 0.9,
                        (1, 1) => (q - 0.12).max(0.0) * 1.3 + (1.16 - p.y).max(0.0) * 0.9,
                        _ => (q - 0.035).max(0.0),
                    };
                    (k as u8, (-(q / 0.030).powi(2)).exp())
                });
                strongest(w.collect())
            })
            .collect();
    (m, skin)
}
/// A Genny person under the drawn straw hat, ponytail and sunglasses, each moved to where this
/// person's head is.
fn person(
    st: &mut Stage,
    (mut m, mut skin, fit): (Mesh, Skin, super::person::Fitted),
) -> (Mesh, Skin) {
    // the drawn head: crown 1.784, middle -0.012 above the eyes, face 0.092 beside the nose, 0.083 wide
    let on_head = v(0.0, fit.crown - 1.784, fit.head_z + 0.012);
    let on_face = v(0.0, fit.eye_y - 1.654, fit.face_z - 0.092);
    let wide = (fit.half_width / 0.083).clamp(0.85, 1.25);
    // the hat and the tail grow round a bigger head, about the middle of the drawn one
    let big = wide.max(fit.depth / 0.200).clamp(0.9, 1.3) * 1.03;
    let mid = v(0.0, 1.672, -0.012);
    let round_head = |p: Vec3| {
        let q = p - on_head - mid;
        mid + v(q.x / big, q.y, q.z / big)
    };
    let lens = |p: Vec3| {
        let q = p - on_face;
        glasses(v(q.x / wide, q.y, q.z), true) * wide.min(1.0)
    };
    let worn = |p: Vec3| {
        let q = round_head(p);
        [
            (4u8, hat(q) * big.min(1.0)),
            (6, tail(q) * big.min(1.0)),
            (7, lens(p)),
        ]
    };
    let (lo, hi) = (v3(-0.27, 1.40, -0.27), v3(0.27, 1.90, 0.27));
    let extra = mesh_sdf(&mut st.s, lo, hi, 0.0045, |p| {
        worn(p).iter().map(|d| d.1).fold(1.0, f32::min)
    });
    let base = (m.v.len() / 8) as u32;
    for c in extra.v.chunks_exact(8) {
        let p = Vec3::new(c[0], c[1], c[2]);
        let id = worn(p)
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(4, |d| d.0);
        m.v.extend_from_slice(&[c[0], c[1], c[2], c[3], c[4], c[5], id as f32, 0.0]);
        skin.push(([2, 2, 2, 2], [1.0, 0.0, 0.0, 0.0]));
    }
    m.i.extend(extra.i.iter().map(|i| i + base));
    (m, skin)
}
/// A frame at `a` whose y runs to `b` and whose z leans towards `pole`.
fn frame(a: Vec3, b: Vec3, pole: Vec3) -> Mat4 {
    Mat4::from_rotation_translation(upright(b - a, pole), a)
}
/// The elbow or knee between `a` and `c`, which is pulled in when it is out of reach.
fn bend(a: Vec3, c: &mut Vec3, l1: f32, l2: f32, pole: Vec3) -> Vec3 {
    let u = (*c - a).normalize_or(-Vec3::Y);
    let far = (l1 + l2) * 0.999;
    let mut l = a.distance(*c);
    if l > far {
        *c = a + u * far;
        l = far;
    }
    l = l.max((l1 - l2).abs() * 1.02 + 1e-4);
    let h = (l1 * l1 - l2 * l2 + l * l) / (2.0 * l);
    let r = (l1 * l1 - h * h).max(0.0).sqrt();
    a + u * h + pole.reject_from_normalized(u).normalize_or(Vec3::Z) * r
}

#[derive(Clone, Copy, Debug)]
pub struct Foot {
    /// -1 right, +1 left
    pub s: f32,
    pub p: Vec3,
    pub yaw: f32,
    /// how far through its step; 1 when it stands
    pub t: f32,
    from: Vec3,
    to: Vec3,
    secs: f32,
    pitch: f32,
    down: bool,
    age: f32,
}
impl Foot {
    pub fn mid(&self) -> Vec3 {
        self.p + v(self.yaw.sin(), 0.0, self.yaw.cos()) * SOLE
    }
}
/// A foot has come down.
#[derive(Clone, Copy, Debug)]
pub struct Landed {
    pub at: Vec3,
    pub sink: f32,
    pub water: f32,
    pub wet: f32,
}
#[derive(Clone, Copy, Debug, Default)]
struct Joints {
    pelvis: Vec3,
    chest: Vec3,
    head: Vec3,
    shoulder: [Vec3; 2],
    knee: [Vec3; 2],
    ankle: [Vec3; 2],
}
#[derive(Debug)]
pub struct Body {
    /// right, left
    pub hands: [Hand; 2],
    /// something else has placed this hand: reach for it
    pub held: [bool; 2],
    node: NodeId,
    feet_n: [NodeId; 2],
    hands_n: [NodeId; 2],
    bones: [Mat4; BONES],
    rest: [Mat4; BONES],
    pub pos: Vec3,
    pub yaw: f32,
    pub crouch: f32,
    pub stoop: f32,
    pub look: Vec3,
    pub look_w: f32,
    pub lean: f32,
    pub vel: Vec3,
    pub hip: Option<f32>,
    pub feet: [Foot; 2],
    pub kpa: f32,
    pub air: f32,
    /// the trunk moved after the hands
    pub shift: Vec3,
    pub landed: Vec<Landed>,
    pub shown: bool,
    j: Joints,
    sway: f32,
    tick: u32,
    last: usize,
}
/// where this body's bones and those of its hands lie, after the two arms seen from inside
const AT: usize = 2 * super::glove::BONES;
const HANDS: usize = AT + BONES;
pub const ALL_BONES: usize = HANDS + 2 * super::glove::BONES;

impl Body {
    pub fn new(st: &mut Stage, hands: [MeshId; 2]) -> Body {
        let (m, skin) = build(st);
        let m = st.c.skinned(m, Some(skin));
        let mut mat = Mat::stuff(-2.0, [0.012, 0.016, 0.022], [0.95, 0.03, 0.42]);
        mat.tint.z = AT as f32;
        let node = st.c.add(Node::new(m, Paint::Skin, mat));
        let bare = |k, i: usize| {
            let mut m = Mat::stuff(k, [0.6, 0.3, 0.2], [0.6, 0.3, 0.2]);
            m.tint.z = i as f32;
            m
        };
        let hands_n = [0, 1].map(|i| {
            let m = bare(0.0, HANDS + i * super::glove::BONES);
            st.c.add(Node::new(hands[i], Paint::Skin, m))
        });
        let (lo, hi) = (v3(0.045, -0.004, -0.10), v3(0.170, 0.172, 0.175));
        let left = mesh_sdf(&mut st.s, lo, hi, 0.0034, foot);
        let feet_n = [mirrored(&left), left].map(|m| st.c.thing(m, Paint::Stuff, bare(5.0, 0)));
        let rest = segments();
        let rest = std::array::from_fn(|i| {
            let foot = i == 9 || i == 12;
            let pole = if foot { Vec3::Y } else { Vec3::Z };
            frame(rest[i].0, rest[i].1, pole).inverse()
        });
        let feet = [-1.0f32, 1.0].map(|s| Foot {
            s,
            p: v(s * 0.11, 0.0, 0.0),
            yaw: 0.0,
            t: 1.0,
            from: Vec3::ZERO,
            to: Vec3::ZERO,
            secs: 0.4,
            pitch: 0.0,
            down: true,
            age: 0.0,
        });
        Body {
            hands: [Hand::new(1.0), Hand::new(-1.0)],
            held: [false; 2],
            node,
            feet_n,
            hands_n,
            bones: [Mat4::IDENTITY; BONES],
            rest,
            pos: Vec3::ZERO,
            yaw: 0.0,
            crouch: 0.0,
            stoop: 0.0,
            look: Vec3::Z,
            look_w: 0.0,
            lean: 0.0,
            vel: Vec3::ZERO,
            hip: None,
            feet,
            kpa: 80.0,
            air: 0.0,
            shift: Vec3::ZERO,
            landed: vec![],
            shown: true,
            j: Joints::default(),
            sway: 0.0,
            tick: 0,
            last: 0,
        }
    }
    /// `inside`: seen through its own eyes, so only what hangs below them. `hands`: with its own hands.
    pub fn show(&mut self, st: &mut Stage, on: bool, inside: bool, hands: bool) {
        self.shown = on;
        let n = st.c.node(self.node);
        n.visible = on;
        n.mat.col2.w = inside as u32 as f32;
        for n in self.feet_n {
            st.c.node(n).visible = on;
        }
        for n in self.hands_n {
            st.c.node(n).visible = on && hands && !inside;
        }
    }
    /// Stand upright and still, hands free.
    pub fn ease(&mut self) {
        self.held = [false; 2];
        (self.stoop, self.crouch, self.lean, self.air) = (0.0, 0.0, 0.0, 0.0);
        (self.look_w, self.kpa) = (0.0, 80.0);
    }
    pub fn warp(&mut self, st: &mut Stage, x: f32, z: f32, yaw: f32) {
        (self.pos, self.yaw) = (v(x, 0.0, z), yaw);
        for i in 0..2 {
            let f = &mut self.feet[i];
            f.p = self.pos + v(yaw.cos(), 0.0, -yaw.sin()) * f.s * 0.11;
            (f.yaw, f.t, f.down) = (yaw, 1.0, true);
            self.land(st, i);
        }
        self.hip = None;
        self.vel = Vec3::ZERO;
    }
    pub fn land(&mut self, st: &mut Stage, i: usize) {
        let f = &mut self.feet[i];
        let at = f.mid();
        let (water, wet) = (st.depth(at), st.s.wetness(at.x, at.z));
        let seed = (st.r() * 1e6) as u32;
        let sink =
            st.s.stamp_foot(at.x, at.z, f.yaw, 0.26, -f.s, self.kpa, seed);
        f.p.y = sole(st, f);
        f.age = 0.0;
        self.landed.push(Landed {
            at,
            sink,
            water,
            wet,
        });
    }
    fn home(&self, i: usize) -> Vec3 {
        flat(self.pos) + v(self.yaw.cos(), 0.0, -self.yaw.sin()) * self.feet[i].s * 0.105
    }
    /// Walk at `d` metres a second. The gait plants, lifts and predicts by itself.
    pub fn walk(&mut self, st: &mut Stage, d: Vec3, yaw: f32, dt: f32) {
        self.yaw += wrap(yaw - self.yaw) * (dt * 9.0).min(1.0);
        self.vel = flat(d);
        self.pos += self.vel * dt;
        let sp = self.vel.length();
        let secs = (0.52 - 0.07 * sp).clamp(0.24, 0.5);
        let dep = st.depth(self.pos);
        self.tick += 1;
        for i in 0..2 {
            let home = self.home(i);
            let (tick, yaw) = (self.tick, self.yaw);
            let f = &mut self.feet[i];
            if f.t >= 1.0 {
                // the sand under a planted foot can be dug or slump away
                let y = sole(st, f);
                if y < f.p.y {
                    f.p.y = y.max(f.p.y - 2.5 * dt);
                }
                // weight on wet sand opens its pores: a pale halo while the foot stands
                f.age += dt;
                if (tick + (f.s > 0.0) as u32).is_multiple_of(3) {
                    let m = f.mid();
                    st.s.load_foot(m.x, m.z, f.yaw, 0.26, sat(0.5 + f.age * 3.0));
                }
            }
            // water runs round the shins
            let w = st.depth(f.p);
            if w > 0.015 && f.p.y < st.surf(f.p) + w {
                let (k, a) = if f.t < 1.0 { (1.6, 0.5) } else { (0.0, 0.25) };
                st.s.sea_stir(f.p.x, f.p.z, 0.10, d.x * k, d.z * k, a);
            }
            if f.t < 1.0 {
                f.t = (f.t + dt / f.secs).min(1.0);
                f.to = home + self.vel * f.secs * 0.62;
                let k = f.t;
                let e = k * k * (3.0 - 2.0 * k);
                (f.p.x, f.p.z) = (lerp(f.from.x, f.to.x, e), lerp(f.from.z, f.to.z, e));
                f.yaw += wrap(yaw - f.yaw) * (dt * 14.0).min(1.0);
                let (y0, y1) = (f.from.y, st.surf(f.to));
                let top = y0.max(st.surf(f.p)) + 0.045 + 0.22 * sat(dep / 0.4);
                let arc = (PI * (k * 1.05).min(1.0)).sin();
                f.p.y = lerp(y0, y1, ss(0.2, 1.0, k)) * (1.0 - arc) + top * arc;
                f.pitch = (k * PI * 1.6).sin() * -0.55 * sat(sp + 0.3);
                if f.t >= 1.0 {
                    (f.down, f.pitch) = (true, 0.0);
                    self.land(st, i);
                }
            }
        }
        if self.feet.iter().all(|f| f.t >= 1.0) {
            let [a, b] = [0, 1].map(|i| flat(self.home(i) - self.feet[i].p).length());
            let turn = wrap(self.yaw - self.feet[0].yaw).abs();
            let far = a.max(b);
            if far > lerp(0.06, 0.17, sat(sp)) || turn > 0.5 {
                let i = if turn > 0.5 && far < 0.06 {
                    1 - self.last
                } else {
                    (b >= a) as usize
                };
                let f = &mut self.feet[i];
                (f.t, f.secs, f.from, f.down) = (0.0, secs, f.p, false);
                self.last = i;
            }
        }
    }
    pub fn update(&mut self, st: &mut Stage, dt: f32) {
        let (s, c) = self.yaw.sin_cos();
        let (fwd, rt) = (v(s, 0.0, c), v(-c, 0.0, s));
        let sp = self.vel.length();
        let [fr, fl] = self.feet;
        let ground = match (fr.down, fl.down) {
            (true, false) => fr.p.y,
            (false, true) => fl.p.y,
            _ => fr.p.y.min(fl.p.y),
        };
        let want = ground + self.air + 0.935 - 0.045 * sat(sp) - self.crouch * 0.46;
        let hip = self.hip.map_or(want, |h| h + (want - h) * ease(dt, 11.0));
        self.hip = Some(hip);
        let mid = (fr.p + fl.p) * 0.5;
        let mut pel = v(
            lerp(self.pos.x, mid.x, 0.35),
            hip,
            lerp(self.pos.z, mid.z, 0.35),
        ) + fwd * (self.lean * 0.05 - self.stoop * 0.16 - self.crouch * 0.10)
            + self.shift;
        let sway = if fr.t < 1.0 {
            1.0
        } else if fl.t < 1.0 {
            -1.0
        } else {
            0.0
        };
        self.sway = lerp(self.sway, sway, ease(dt, 9.0));
        let sw = self.sway;
        pel -= rt * sw * 0.022;
        let pitch = self.lean + self.stoop * 0.45;
        let qp = ypr(self.yaw, pitch, sw * 0.035);
        let qc = ypr(self.yaw, pitch + self.stoop * 0.75 + 0.03, -sw * 0.03);
        let chest = pel + qp * (CHEST - PELVIS);
        let on_chest = |p: Vec3| chest + qc * (p - CHEST);
        let (neck, head) = (on_chest(NECK), on_chest(HEAD));
        let mut qh = qc;
        if self.look_w > 0.0 {
            let d = (self.look - head).normalize_or(fwd);
            let side = Vec3::Y.cross(d);
            let up = d.cross(side).normalize_or(Vec3::Y);
            qh = qh.slerp(upright(up, d), self.look_w * 0.8);
        }
        let crown = head + qh * (CROWN - HEAD);
        let rest = self.rest;
        let set = |b: &mut [Mat4; BONES], i: usize, a, e, pole| b[i] = frame(a, e, pole) * rest[i];
        let b = &mut self.bones;
        set(b, 0, pel, chest, qp * Vec3::Z);
        set(b, 1, chest, neck, qc * Vec3::Z);
        set(b, 2, head, crown, qh * Vec3::Z);
        (self.j.pelvis, self.j.chest, self.j.head) = (pel, chest, head);
        let (thigh, shin) = (HP.distance(KN), KN.distance(AN));
        for (e, f) in self.feet.iter().enumerate() {
            let side = |p: Vec3| if e == 0 { right(p) } else { p };
            let hip = pel + qp * (side(HP) - PELVIS);
            let turn = ypr(f.yaw, f.pitch, 0.0);
            let at = f.p + Vec3::Y * self.air;
            let mut an = at + turn * v(0.0, 0.095, -0.015);
            let to = at + turn * v(f.s * 0.007, 0.05, 0.15);
            let pole = v(f.yaw.sin(), 0.05, f.yaw.cos()) - rt * f.s * 0.12;
            let kn = bend(hip, &mut an, thigh, shin, pole);
            let i = 7 + e * 3;
            set(b, i, hip, kn, turn * Vec3::Z);
            set(b, i + 1, kn, an, turn * Vec3::Z);
            set(b, i + 2, an, to, turn * Vec3::Y);
            (self.j.knee[e], self.j.ankle[e]) = (kn, an);
        }
        // each arm swings with the opposite foot
        let (upper, lower) = (SH.distance(EL), EL.distance(WR));
        for e in 0..2 {
            let sx = if e == 0 { 1.0 } else { -1.0 }; // the body's right is at +rt
            let shoulder = on_chest(if e == 0 { right(SH) } else { SH });
            let h = &mut self.hands[e];
            let pole = v(-fwd.x * 0.9, -0.55, -fwd.z * 0.9) + rt * 0.45 * sx;
            let mut w = if self.held[e] {
                h.pos
            } else {
                let f = self.feet[1 - e].p - self.pos;
                let step = flat(f).dot(fwd).clamp(-0.4, 0.4);
                h.swing = lerp(h.swing, step, ease(dt, 10.0));
                let a = h.swing;
                shoulder + fwd * (0.07 + a * 0.75) + rt * 0.06 * sx
                    - Vec3::Y * (0.475 - a.abs() * 0.12)
            };
            let el = bend(shoulder, &mut w, upper, lower, pole);
            let i = 3 + e * 2;
            set(b, i, shoulder, el, -pole);
            set(b, i + 1, el, w, -pole);
            h.pos = w;
            if !self.held[e] {
                let y = (w - el).normalize_or(-Vec3::Y);
                h.q = upright(y, rt * sx + fwd * 0.35);
                h.goal = [0.3, 0.32, 0.34, 0.36, 0.2];
            }
            h.update(dt, 18.0);
            self.j.shoulder[e] = shoulder;
            let at = HANDS + e * super::glove::BONES;
            st.c.bones[at..at + super::glove::BONES].copy_from_slice(&h.bones);
        }
        st.c.bones[AT..HANDS].copy_from_slice(&self.bones);
        for (n, i) in self.feet_n.iter().zip([9, 12]) {
            st.c.node(*n).mat.model = self.bones[i];
        }
    }
    pub fn shoulders(&self) -> [Vec3; 2] {
        self.j.shoulder
    }
    /// What pushes the air, the spray and the loose sand aside.
    pub fn spheres(&self, st: &mut Stage) {
        let (j, d) = (&self.j, self.vel);
        for (q, r) in [
            (j.pelvis, 0.19),
            (j.chest, 0.21),
            (j.head, 0.15),
            (j.knee[0], 0.10),
            (j.knee[1], 0.10),
            (j.ankle[0], 0.09),
            (j.ankle[1], 0.09),
        ] {
            st.s.sphere(q.x, q.y, q.z, r, d.x, 0.0, d.z);
        }
    }
}
/// The highest thing under a foot along its middle, sand or built sand.
fn sole(st: &Stage, f: &Foot) -> f32 {
    let d = v(f.yaw.sin(), 0.0, f.yaw.cos());
    [-0.05, 0.0, 0.08]
        .map(|a| st.surf(f.p + d * a))
        .into_iter()
        .fold(-9.0, f32::max)
        - 0.002
}
