//! A sea otter on its back, for the game and for its portrait: grown as one
//! skin from round forms. In the plan its head is at x = 0.1, its tail towards
//! x = 1, its belly up, and the water stands at y = 0; metres. Shapes follow
//! measured photographs (all CC0; see the study notes).

use crate::sight::{Lids, MAMMAL, Opening};
use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::lids::{Socket, almond, rim};
use crate::shape::{both, cut, egg, join, limb, luck as chance, nets, noise, slope};
use crate::swim::spine_held;
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

/// Where the head is and how it is turned. In its own frame it looks along X,
/// its crown is at Y and its left at Z; the nose is 0.1 from the middle.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub at: Vec3,
    pub turn: Quat,
}

pub const EYE_AT: Vec3 = vec3(0.0392, 0.0172, 0.0395);
pub const BALL: f32 = 0.0092;
/// Half the length and height of its open eye, in radii of the ball.
const SLIT: Vec2 = vec2(0.70, 0.70);
const NOSE: Vec3 = vec3(0.0905, 0.0045, 0.0);
/// Where an ear stands on the head, and its tip: level with the eyes, little
/// further behind them than the nose is before them.
const EAR: [Vec3; 2] = [vec3(-0.002, 0.006, 0.062), vec3(-0.019, 0.011, 0.0950)];

/// Half the width of the bare nose at a height over its middle: a shield with
/// a blunt top, its wings low, and a point down to the lip.
fn nose(y: f32) -> f32 {
    const HALF: [[f32; 2]; 10] = [
        [-0.0265, 0.0],
        [-0.0230, 0.0070],
        [-0.0150, 0.0190],
        [-0.0070, 0.0232],
        [-0.0005, 0.0208],
        [0.0070, 0.0148],
        [0.0120, 0.0112],
        [0.0152, 0.0080],
        [0.0172, 0.0045],
        [0.0182, 0.0],
    ];
    let k = HALF.partition_point(|h| h[0] < y).clamp(1, 9);
    let ([a, u], [b, v]) = (HALF[k - 1], HALF[k]);
    u + (v - u) * ((y - a) / (b - a)).clamp(0.0, 1.0)
}

/// Distance to a nostril, from the middle of the nose.
fn nostril(n: Vec3) -> f32 {
    let inner = limb(
        n,
        vec3(0.0080, -0.0112, 0.0090),
        vec3(0.0062, -0.0092, 0.0118),
        0.0054,
        0.0046,
    );
    let slot = limb(
        n,
        vec3(0.0065, -0.0092, 0.0125),
        vec3(0.0018, -0.0045, 0.0205),
        0.0030,
        0.0014,
    );
    join(inner, slot, 0.002)
}

/// Distance to an ear, and how far out along it.
fn ear(m: Vec3) -> (f32, f32) {
    let [root, tip] = EAR;
    let way = tip - root;
    let long = way.length();
    let out = way / long;
    let front = (Vec3::X - out * out.x).normalize();
    let up = out.cross(front);
    let e = m - root;
    let (o, f, u) = (e.dot(out), e.dot(front), e.dot(up));
    let t = o / long;
    // A leaf rolled forward: widest low down, its tip a blunt point.
    let c = t.clamp(-0.4, 1.0);
    let half = 0.0118 * (1.0 - 0.72 * c.max(0.0).powf(2.2));
    let q = vec3((t - c) * long, u, f * 1.35);
    let shell = q.length() - half;
    let hollow = vec3((t - c.min(0.86)) * long, u + 0.0010, (f - 0.0062) * 1.2).length()
        - (half - 0.0028).max(0.0004);
    (cut(shell * 0.8, hollow * 0.8, 0.0014), t)
}

/// The opening between its lids, seen along its gaze from the middle of the
/// ball: 1 on the rim, less within.
#[must_use]
pub fn slit(e: Vec3) -> f32 {
    let look = Head::look();
    let side = look.cross(Vec3::Y).normalize();
    let up = side.cross(look);
    almond(
        e.dot(side) / (SLIT.x * BALL),
        (e.dot(up) - 0.0003) / (SLIT.y * BALL),
    )
}

impl Head {
    /// As it sleeps in its portrait.
    #[must_use]
    pub fn asleep() -> Self {
        Self {
            at: vec3(0.098, 0.062, 0.0),
            turn: Quat::from_rotation_y(-0.80)
                * Quat::from_rotation_z(0.17)
                * Quat::from_rotation_x(-0.10),
        }
    }
    #[must_use]
    pub fn local(&self, p: Vec3) -> Vec3 {
        self.turn.inverse() * (p - self.at)
    }
    #[must_use]
    pub fn world(&self, q: Vec3) -> Vec3 {
        self.at + self.turn * q
    }
    /// Where an eye looks, in its own frame.
    #[must_use]
    pub fn look() -> Vec3 {
        vec3(0.70, 0.16, 0.70).normalize()
    }
    /// How far below the line of the mouth, at the skin.
    fn lips(q: Vec3) -> f32 {
        let s = q.z.abs();
        q.y + 0.0315 + 0.0100 * smooth(0.0, 0.014, s) - 0.0030 * smooth(0.016, 0.034, s)
    }
    #[must_use]
    pub fn far(q: Vec3) -> f32 {
        let m = both(q);
        // Skull, with a flat brow and wide low cheeks.
        let mut d = egg(q - vec3(-0.014, 0.002, 0.0), vec3(0.070, 0.057, 0.068));
        d = join(
            d,
            egg(m - vec3(0.004, -0.026, 0.039), vec3(0.052, 0.040, 0.040)),
            0.030,
        );
        d = join(
            d,
            limb(
                q,
                vec3(0.020, 0.022, 0.0),
                vec3(0.074, 0.006, 0.0),
                0.029,
                0.0185,
            ),
            0.022,
        );
        // The pads that carry the whiskers, and the chin.
        d = join(
            d,
            egg(
                m - vec3(0.0600, -0.0180, 0.0245),
                vec3(0.0325, 0.0250, 0.0290),
            ),
            0.012,
        );
        d = join(
            d,
            egg(q - vec3(0.0480, -0.0420, 0.0), vec3(0.0290, 0.0180, 0.0310)),
            0.014,
        );
        // The groove from nose to lip, and the mouth: cut, never drawn.
        let groove = vec2(m.z, 0.0).length() - 0.0007;
        let there =
            smooth(0.070, 0.078, q.x) * smooth(-0.036, -0.030, q.y) * smooth(-0.004, -0.010, q.y);
        d = cut(d, groove.max(-d - 0.0040 * there), 0.0022);
        // Open a little under the nose; further out the lips close under fur.
        let open = 0.0008 + 0.0026 * smooth(0.0085, 0.0010, m.z);
        let gap = (Self::lips(q).abs() - open)
            .max(0.036 - q.x)
            .max(m.z - 0.012);
        d = cut(d, gap.max(-d - 0.0075), 0.0024);
        // Sockets, then lids round the ball, open in an almond.
        let e = m - EYE_AT;
        let look = Self::look();
        // The brow and cheek fall away from it: the ball stands level with them.
        d = cut(d, (e - look * 0.0265).length() - 0.0176, 0.0100);
        d = join(d, e.length() - (BALL + 0.0012), 0.0100);
        let hole = ((slit(e) - 1.0) * 0.0060).max(-e.dot(look));
        d = cut(d, hole, 0.0016);
        d = d.max(BALL + 0.0002 - e.length());
        // The nose.
        let n = m - NOSE;
        let pad = egg(n + vec3(0.0065, 0.0045, 0.0), vec3(0.0150, 0.0240, 0.0265));
        let pad = pad.max((n.z - nose(n.y)) * 0.75);
        d = join(d, pad, 0.0030);
        // A shallow furrow down its middle.
        let furrow = vec2(m.z, n.x - 0.0095).length() - 0.0010;
        d = cut(d, furrow.max(n.y + 0.004), 0.0026);
        // Nostrils: wide, round within, drawn out to the side.
        d = cut(d, nostril(n), 0.0014);
        join(d, ear(m).0, 0.005)
    }
}

/// Bones of the limbs it folds over itself: shoulder, elbow, wrist, tips.
pub const ARM: [Vec3; 4] = [
    vec3(0.225, 0.010, 0.088),
    vec3(0.352, 0.056, 0.122),
    vec3(0.306, 0.106, 0.046),
    vec3(0.277, 0.121, 0.017),
];

/// A hind leg: hip, heel, and the frame of its paddle (heel, the way it points,
/// across it), all of the left side; `side` mirrors it to the other.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    pub hip: Vec3,
    pub heel: Vec3,
    pub f: [Vec3; 3],
    pub side: Vec3,
}

/// As it sleeps in its portrait: the left leg stretched away, the right one
/// folded over the belly.
#[must_use]
pub fn leg(left: bool) -> Leg {
    if left {
        let heel = vec3(0.690, 0.076, 0.105);
        let way = vec3(0.86, 0.42, 0.12).normalize();
        let wide = vec3(-0.30, 0.76, -0.57);
        Leg {
            hip: vec3(0.615, 0.030, 0.085),
            heel,
            f: frame(heel, way, wide),
            side: Vec3::ONE,
        }
    } else {
        let heel = vec3(0.650, 0.100, -0.092);
        let way = vec3(-0.44, 0.86, 0.10).normalize();
        let wide = vec3(0.70, 0.40, 0.60);
        Leg {
            hip: vec3(0.615, 0.030, -0.085),
            heel,
            f: frame(heel, way, wide),
            side: Vec3::ONE,
        }
    }
}

/// Both stretched away, as in a game at rest.
#[must_use]
pub fn stretched() -> [Leg; 2] {
    [1.0, -1.0].map(|s| Leg {
        side: vec3(1.0, 1.0, s),
        ..leg(true)
    })
}

fn frame(heel: Vec3, way: Vec3, wide: Vec3) -> [Vec3; 3] {
    let wide = (wide - way * wide.dot(way)).normalize();
    [heel, way, wide]
}

/// Toe k of a paddle in its own flat frame: root, joint, tip. The fifth, on
/// the outside, is the longest.
#[must_use]
pub fn toe(k: usize) -> [Vec2; 3] {
    let t = k as f32 / 4.0;
    let long = 0.108 + 0.058 * t;
    let lean = -0.27 + 0.62 * t;
    let root = vec2(0.012, -0.017 + 0.036 * t);
    let d = Vec2::from_angle(lean);
    let joint = root + d * long * 0.55;
    let tip = joint + Vec2::from_angle(lean * 0.72) * long * 0.45;
    [root, joint, tip]
}

/// Distance to a paddle, and how much of it is web.
fn paddle(p: Vec3, [heel, way, wide]: [Vec3; 3]) -> (f32, f32) {
    let thin = way.cross(wide);
    let q = p - heel;
    let bend = q.dot(way);
    // Cupped a little.
    let q = vec3(
        bend,
        q.dot(wide),
        q.dot(thin) - 1.2 * (bend - 0.05).max(0.0).powi(2),
    );
    let flat = |v: Vec2| vec3(v.x, v.y, 0.0);
    let mut d = limb(
        q,
        vec3(-0.015, 0.0, 0.0),
        vec3(0.035, 0.004, 0.0),
        0.0215,
        0.0170,
    );
    let mut toes = f32::MAX;
    for k in 0..5 {
        let [a, b, c] = toe(k).map(flat);
        toes = join(toes, limb(q, a, b, 0.0100, 0.0086), 0.003);
        toes = join(toes, limb(q, b, c, 0.0086, 0.0074), 0.003);
    }
    d = join(d, toes, 0.012);
    // The web: between neighbours, its edge drawn in.
    let mut web = f32::MAX;
    for k in 0..4 {
        let ([a, b, c], [e, f, g]) = (toe(k), toe(k + 1));
        let at = vec2(q.x, q.y);
        let side = |a: Vec2, b: Vec2| (b - a).perp_dot(at - a) / (b - a).length();
        let low = side(a, b).min(side(b, c));
        let high = (-side(e, f)).min(-side(f, g));
        let across = (low / (low + high).max(1e-4)).clamp(0.0, 1.0);
        let end = c.lerp(g, across);
        let edge = at.length() - end.length() * (1.035 - 0.040 * (across * PI).sin());
        let fold = 0.0012 * (across * 19.0 + at.x * 30.0).sin();
        web = web.min((-low).max(-high).max(edge).max((q.z - fold).abs() - 0.0032));
    }
    (join(d, web * 0.8, 0.0055), smooth(0.0, 0.004, toes))
}

/// Trunk, tail and limbs, with or without forearms and paddles; the head apart.
#[must_use]
pub fn trunk(p: Vec3, legs: &[Leg; 2], ends: bool) -> f32 {
    // Where the middle runs, and how thick it is: x, height, half height,
    // half width.
    const BODY: [[f32; 4]; 9] = [
        [0.108, -0.056, 0.060, 0.066],
        [0.150, -0.062, 0.082, 0.098],
        [0.210, -0.062, 0.108, 0.128],
        [0.300, -0.058, 0.118, 0.140],
        [0.400, -0.044, 0.124, 0.146],
        [0.500, -0.026, 0.130, 0.148],
        [0.590, -0.018, 0.128, 0.140],
        [0.680, -0.022, 0.100, 0.112],
        [0.770, -0.036, 0.052, 0.058],
    ];
    let mut d = f32::MAX;
    for w in BODY.windows(2) {
        let ([a, b], long) = ([w[0], w[1]], w[1][0] - w[0][0]);
        let t = ((p.x - a[0]) / long).clamp(0.0, 1.0);
        let k = |i: usize| a[i] + (b[i] - a[i]) * t;
        let mid = vec3(a[0] + long * t, k(1), 0.0);
        d = join(d, egg(p - mid, vec3(k(3), k(2), k(3))), 0.012);
    }
    // The tail: flat, even, then a point; it lies just under the water.
    let q = (p - vec3(0.86, -0.030, 0.012)) * vec3(1.0, 1.8, 1.0);
    let tail = limb(
        q,
        vec3(-0.12, 0.0, -0.01),
        vec3(0.16, 0.0, 0.03),
        0.040,
        0.026,
    ) / 1.8;
    d = join(d, tail, 0.04);
    let m = both(p);
    d = join(d, limb(m, ARM[0], ARM[1], 0.046, 0.034), 0.030);
    if ends {
        d = join(d, limb(m, ARM[1], ARM[2], 0.034, 0.0225), 0.010);
        d = join(d, paw(m), 0.010);
    }
    for l in legs {
        let q = p * l.side;
        d = join(d, limb(q, l.hip, l.heel, 0.062, 0.025), 0.028);
        if ends {
            d = join(d, paddle(q, l.f).0, 0.010);
        }
    }
    d
}

/// A forepaw: a round mitten, its toes hardly apart.
fn paw(m: Vec3) -> f32 {
    let (a, b) = (ARM[2], ARM[3]);
    let way = (b - a).normalize();
    let mut d = limb(m, a, a + way * 0.020, 0.0225, 0.0250);
    for k in 0..5 {
        let [root, tip] = finger(k);
        d = join(d, limb(m, root, tip, 0.0092, 0.0080), 0.0042);
    }
    // One thick pad under the whole hand.
    let pad = a + way * 0.024 + palm() * 0.012;
    d = join(d, (m - pad).length() - 0.0185, 0.010);
    d
}

/// Which way its palm faces.
fn palm() -> Vec3 {
    let way = (ARM[3] - ARM[2]).normalize();
    way.cross(vec3(0.45, 0.80, 0.35)).normalize().cross(way) * -1.0
}

#[must_use]
pub fn finger(k: usize) -> [Vec3; 2] {
    let (a, b) = (ARM[2], ARM[3]);
    let way = (b - a).normalize();
    let wide = way.cross(vec3(0.45, 0.80, 0.35)).normalize();
    let t = k as f32 / 2.0 - 1.0;
    let palm = wide.cross(way).normalize();
    let root = a + way * 0.018 + wide * 0.0155 * t;
    let tip = root + (way * (0.0330 - 0.007 * t * t) + wide * 0.0095 * t - palm * 0.007) * 0.95;
    [root, tip]
}

/// How the coat is at one place.
#[derive(Clone, Copy, Debug)]
pub struct Coat {
    pub colour: Vec3,
    /// Of the skin under it.
    pub skin: Vec3,
    pub long: f32,
    pub lie: Vec3,
    /// 1 where water has drawn it into points.
    pub wet: f32,
    /// Size of a lock.
    pub lock: f32,
}

const DARK: Vec3 = vec3(0.034, 0.021, 0.0145);
const STRAW: Vec3 = vec3(0.60, 0.475, 0.325);
const BLACK: Vec3 = vec3(0.021, 0.018, 0.018);

#[must_use]
pub fn head_coat(head: &Head, p: Vec3) -> Coat {
    let q = head.local(p);
    let m = both(q);
    let blot = noise(q * 42.0) + 0.7 * noise(q * vec3(60.0, 140.0, 140.0));
    let back = smooth(0.0, -0.090, q.x + 0.35 * q.y);
    // Pale on the face, browner on the crown, dark where the water holds it.
    let mut colour = STRAW * (1.0 + 0.16 * blot);
    colour = colour.lerp(vec3(0.24, 0.165, 0.110), 0.75 * back);
    let bridge = smooth(0.020, 0.006, m.z) * smooth(0.012, 0.028, q.y) * smooth(0.03, 0.075, q.x);
    colour = colour.lerp(vec3(0.36, 0.235, 0.135), 0.45 * bridge);
    let sunk = smooth(0.045, 0.004, p.y + 0.010 * noise(p * 60.0));
    let mut colour = colour.lerp(DARK * 1.3, sunk);
    let e = m - EYE_AT;
    let near = e.length() - BALL;
    // Fur grows up to a thin dark edge.
    let ahead = smooth(-0.002, 0.002, e.dot(Head::look()));
    let rim = smooth(0.0040, 0.0024, near) * smooth(1.42, 1.20, slit(e)) * ahead;
    let n = m - NOSE;
    let ragged = 0.0007 * noise(q * 420.0);
    let pad = smooth(0.0020, 0.0002, n.z - nose(n.y) + ragged)
        * smooth(-0.0120, -0.0085, n.x + ragged)
        * smooth(-0.0270, -0.0245, n.y)
        * smooth(0.0200, 0.0170, n.y + ragged);
    let lip = smooth(0.0042, 0.0018, Head::lips(q).abs())
        * smooth(0.034, 0.042, q.x)
        * smooth(0.013, 0.008, m.z);
    let bare = rim.max(pad).max(lip);
    let short = smooth(-0.02, 0.080, q.x);
    let (shell, out) = ear(m);
    let ear = smooth(0.0050, 0.0010, shell) * smooth(0.05, 0.35, out);
    colour = colour.lerp(vec3(0.060, 0.042, 0.032), ear);
    let long =
        (0.0225 - 0.0150 * short) * (1.0 - 0.80 * ear) * (1.0 - 0.70 * smooth(0.012, 0.0, near));
    // Swept back from the nose, parted round the eyes, down on the cheeks.
    let away = (m - vec3(0.092, 0.004, 0.0)).normalize_or(Vec3::NEG_X);
    let mut lie = away + vec3(-0.75, -0.35 * smooth(0.02, 0.06, m.z), 0.0);
    lie += e.normalize_or(Vec3::X) * 0.25 * smooth(0.010, 0.001, near);
    lie = lie.lerp((EAR[1] - EAR[0]).normalize(), ear);
    if q.z < 0.0 {
        lie.z = -lie.z;
    }
    Coat {
        colour,
        skin: BLACK.lerp(vec3(0.050, 0.036, 0.030), 1.0 - bare)
            * (1.0 - 0.85 * smooth(0.0006, -0.0006, nostril(n))),
        long: long * (1.0 - bare),
        lie: head.turn * lie,
        wet: (0.80 - 0.45 * short) * (1.0 - sunk) + sunk,
        lock: 0.0100 - 0.0062 * short + 0.003 * sunk,
    }
}

#[must_use]
pub fn body_coat(p: Vec3, legs: &[Leg; 2]) -> Coat {
    let m = both(p);
    let blot = noise(p * 24.0);
    let mut c = Coat {
        colour: DARK * (1.0 + 0.30 * blot),
        skin: vec3(0.016, 0.013, 0.012),
        long: 0.021,
        lie: vec3(
            1.0,
            -0.12,
            0.45 * p.z.signum() * smooth(0.02, 0.10, p.z.abs()),
        ),
        wet: 0.93,
        lock: 0.0125,
    };
    // Throat and chest are paler.
    let chest = smooth(0.34, 0.16, p.x);
    c.colour = c.colour.lerp(vec3(0.27, 0.190, 0.125), 0.80 * chest);
    let arm = limb(m, ARM[1], ARM[2], 0.034, 0.0225);
    let upper = limb(m, ARM[0], ARM[1], 0.046, 0.034);
    let side = vec3(1.0, 1.0, if p.z < 0.0 { -1.0 } else { 1.0 });
    let on = smooth(0.012, 0.0, arm.min(paw(m)));
    let on_upper = smooth(0.010, 0.0, upper) * (1.0 - on);
    c.lie = c.lie.lerp((ARM[1] - ARM[0]).normalize() * side, on_upper);
    c.lie = c.lie.lerp((ARM[2] - ARM[1]).normalize() * side, on);
    c.long -= 0.011 * on;
    c.lock -= 0.004 * on;
    c.colour = c.colour.lerp(DARK * 1.25, on.max(on_upper));
    let hand = smooth(0.008, 0.001, paw(m))
        * smooth(
            0.010,
            0.028,
            (m - ARM[2]).dot((ARM[3] - ARM[2]).normalize()) + 0.014,
        );
    // Fur covers its back down to the claws. The palm is black leather, and
    // so are the ends of the toes.
    let way = (ARM[3] - ARM[2]).normalize();
    let mid = (m - ARM[2] - way * (m - ARM[2]).dot(way)).dot(palm());
    let ends = (0..5)
        .map(|k| smooth(0.0125, 0.0085, m.distance(finger(k)[1] + palm() * 0.002)))
        .fold(0.0, f32::max);
    let bare = (smooth(0.001, 0.007, mid) * hand).max(ends);
    c.long = (c.long + (0.0085 - c.long) * hand) * (1.0 - bare);
    c.lock = c.lock + (0.0036 - c.lock) * hand;
    c.colour = c.colour.lerp(vec3(0.090, 0.058, 0.040), 0.8 * hand);
    c.skin = c.skin.lerp(BLACK * 0.8, hand);
    for l in legs {
        let (q, f) = (p * l.side, l.f);
        let (d, web) = paddle(q, f);
        let shin = smooth(0.012, 0.0, limb(q, l.hip, l.heel, 0.062, 0.025));
        c.lie = c.lie.lerp((l.heel - l.hip).normalize() * l.side, shin);
        c.long = (c.long - 0.007 * shin).max(c.long.min(0.0040));
        let foot = smooth(0.006, 0.0, d) * smooth(-0.012, 0.016, (q - l.heel).dot(f[1]));
        c.lie = c.lie.lerp(f[1] * l.side, foot);
        c.long += (0.0036 - 0.0016 * web - c.long) * foot;
        c.lock += (0.0018 - c.lock) * foot;
        // Short and dense as velvet, it shows no wet points.
        c.wet += (0.25 - c.wet) * foot;
        c.colour = c.colour.lerp(vec3(0.040, 0.029, 0.025), foot);
        c.skin = c.skin.lerp(vec3(0.026, 0.020, 0.018), foot);
        // The pads at the tips of the toes are bare.
        for k in 0..5 {
            let tip = toe(k)[2];
            let at = f[0] + f[1] * tip.x + f[2] * tip.y;
            c.long *= 1.0 - smooth(0.0105, 0.0070, q.distance(at + f[1] * 0.004));
        }
    }
    c
}

/// Seven rows of about ten on each pad, and a few over each eye: three points
/// each in the frame of the head, and the thickness.
pub fn whiskers(mut luck: impl FnMut() -> f32, mut put: impl FnMut([Vec3; 3], f32)) {
    let far = |q: Vec3| Head::far(q);
    let mut one = |luck: &mut dyn FnMut() -> f32,
                   q: Vec3,
                   way: Vec3,
                   [long, droop, thick]: [f32; 3],
                   s: f32| {
        // Down on to the skin.
        let mut q = q;
        for _ in 0..12 {
            q -= slope(&far, q, 0.0004) * Head::far(q);
        }
        let n = slope(&far, q, 0.0006);
        let own = vec3(luck(), luck(), luck()) - 0.5;
        let way = (way + n * 0.55 + own * 0.24).normalize();
        let side = vec3(1.0, 1.0, s);
        let mid = q + way * long * 0.55;
        let end = q + way * long * 0.90 + Vec3::NEG_Y * long * droop * (0.7 + 0.6 * luck());
        let pts = [q - n * 0.001, mid, end].map(|p| p * side);
        put(pts, thick);
    };
    for s in [1.0, -1.0] {
        for row in 0..7 {
            let r = row as f32 / 6.0;
            for k in 0..10 {
                let t = k as f32 / 9.0;
                let q = vec3(
                    0.086 - 0.036 * t + 0.0015 * (row % 2) as f32,
                    -0.007 - 0.021 * r - 0.004 * t,
                    0.0125 + 0.032 * t,
                );
                let way = vec3(0.42 - 0.75 * t, 0.10 - 0.85 * r, 0.62 + 0.4 * t);
                let long = (0.018 + 0.050 * (t * (1.35 - 0.6 * t))) * (0.75 + 0.5 * luck());
                let thick = 0.000_16 + 0.000_12 * t;
                one(&mut luck, q, way, [long, 0.42, thick], s);
            }
        }
        for k in 0..4 {
            let q = EYE_AT + vec3(-0.004 + 0.003 * k as f32, 0.017, -0.004);
            let long = 0.018 + 0.010 * luck();
            one(
                &mut luck,
                q,
                vec3(0.1, 0.9, 0.35),
                [long, 0.15, 0.000_13],
                s,
            );
        }
    }
}

/// Its claws: `put` gets each as a sheet, from (u, v) to place and normal, and
/// whether it is on a paddle, and the side.
pub fn claws(legs: &[Leg; 2], mut put: impl FnMut(&dyn Fn(f32, f32) -> (Vec3, Vec3), bool, bool)) {
    let mut one = |tip: Vec3, way: Vec3, up: Vec3, size: f32, hind: bool, left: bool| {
        put(
            &|u, v| {
                let (s, k) = (u * TAU).sin_cos();
                let side = way.cross(up).normalize();
                let r = size * 0.32 * (1.0 - v * v).max(0.0).sqrt();
                let mid = tip + way * size * v - up * size * 0.35 * v * v;
                let n = (side * k * 0.8 + up * s).normalize();
                (mid + side * k * r * 0.7 + up * s * r, n)
            },
            hind,
            left,
        );
    };
    for s in [1.0, -1.0] {
        let side = vec3(1.0, 1.0, s);
        for k in 0..5 {
            let [root, tip] = finger(k);
            let way = (tip - root).normalize();
            let up = (Vec3::Y - way * way.y).normalize();
            one(
                (tip + way * 0.0045) * side,
                way * side,
                up * side,
                0.0065,
                false,
                s > 0.0,
            );
        }
        let l = legs[usize::from(s < 0.0)];
        let f = l.f;
        for k in 0..5 {
            let [_, b, c] = toe(k);
            let to = |v: Vec2| f[1] * v.x + f[2] * v.y;
            let bend = 1.2 * (c.x - 0.05).max(0.0).powi(2);
            let thin = f[1].cross(f[2]);
            one(
                (f[0] + to(c) + thin * bend + to((c - b).normalize()) * 0.004) * l.side,
                to((c - b).normalize()) * l.side,
                thin * l.side,
                0.007,
                true,
                s > 0.0,
            );
        }
    }
}

/// Where its long body bends, back from the head.
const JOINTS: [f32; 5] = [0.25, 0.42, 0.60, 0.77, 0.90];
const NECK: usize = 5;
const HEAD: usize = 6;
/// Shoulder, elbow and wrist, left and right.
const ARMS: usize = 7;
/// Hip, heel and the middle of the paddle, left and right.
const LEGS: usize = 13;

/// From the plan into the space of a game: ahead is +z, and its face looks up
/// and back over its belly.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y, JOINTS[0] - p.x)
}

/// Its head as a game has it at rest: straight.
fn straight() -> Head {
    Head {
        at: vec3(0.086, 0.068, 0.0),
        turn: Quat::from_rotation_z(0.62),
    }
}

fn bones() -> Vec<Vec3> {
    let heights = [-0.060, -0.042, -0.018, -0.036, -0.030];
    let mut all: Vec<Vec3> = JOINTS
        .iter()
        .zip(heights)
        .map(|(&x, y)| vec3(x, y, 0.0))
        .collect();
    all.extend([vec3(0.135, -0.045, 0.0), vec3(0.080, 0.020, 0.0)]);
    for s in [1.0f32, -1.0] {
        all.extend([ARM[0], ARM[1], ARM[2]].map(|p| p * vec3(1.0, 1.0, s)));
    }
    for l in stretched() {
        let mid = l.heel + l.f[1] * 0.055;
        all.extend([l.hip, l.heel, mid].map(|p| p * l.side));
    }
    all.into_iter().map(set).collect()
}

/// How far along from a to b, beyond them too.
fn along(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    (p - a).dot(b - a) / (b - a).length_squared()
}

/// Four shares of the body at most.
fn four(shares: &mut [(usize, f32)]) -> Held {
    shares.sort_by(|a, b| b.1.total_cmp(&a.1));
    let all: f32 = shares.iter().take(4).map(|s| s.1).sum();
    let mut held = ([0u8; 4], [0.0f32; 4]);
    for (k, s) in shares.iter().take(4).enumerate() {
        held.0[k] = s.0 as u8;
        held.1[k] = s.1 / all;
    }
    held
}

/// What a place of the trunk hangs on: its long body, and near them the upper
/// arms and the thighs.
fn on_trunk(p: Vec3, legs: &[Leg; 2]) -> Held {
    let m = both(p);
    let left = usize::from(p.z < 0.0);
    let (bones, weights) = spine_held(&JOINTS, p.x);
    let mut shares: Vec<(usize, f32)> = (0..4)
        .filter(|&k| weights[k] > 0.0)
        .map(|k| (usize::from(bones[k]), weights[k]))
        .collect();
    let front = smooth(0.20, 0.07, p.x);
    let t = along(m, ARM[0], ARM[1]);
    let arm = smooth(0.034, 0.004, limb(m, ARM[0], ARM[1], 0.046, 0.034)) * smooth(-0.35, 0.45, t);
    let l = legs[left];
    let q = p * l.side;
    let t = along(q, l.hip, l.heel);
    let leg = smooth(0.034, 0.004, limb(q, l.hip, l.heel, 0.062, 0.025)) * smooth(-0.55, 0.45, t);
    let rest = (1.0 - arm) * (1.0 - leg);
    for s in &mut shares {
        s.1 *= rest * (1.0 - front);
    }
    let far = smooth(0.70, 1.15, t);
    shares.extend([
        (NECK, rest * front),
        (ARMS + 3 * left, arm),
        (LEGS + 3 * left, leg * (1.0 - far)),
        (LEGS + 3 * left + 1, leg * far),
    ]);
    four(&mut shares)
}

/// The body of one for a game, in metres, floating with the water at y = 0.
/// Its fur has about `locks` locks: 60,000 for one close by, 0 for none.
#[must_use]
pub fn grow(locks: usize) -> Body {
    let (mut c, mut top) = (Clay::default(), Clay::default());
    let (head, legs) = (straight(), stretched());
    let skin = |c: &mut Clay,
                low: Vec3,
                high: Vec3,
                cell: f32,
                far: &(dyn Fn(Vec3) -> f32 + Sync),
                coat: &dyn Fn(Vec3) -> Coat,
                held: &dyn Fn(Vec3) -> Held| {
        let skin = nets(low, high, cell, far);
        let first = c.body.vertices.len() as u32;
        for (&p, &n) in skin.p.iter().zip(&skin.n) {
            let a = coat(p);
            let fur = smooth(0.0, 0.004, a.long);
            let (bones, weights) = held(p);
            c.body.vertices.push(Vertex {
                pos: set(p),
                normal: set(n + Vec3::X * JOINTS[0]),
                colour: a.skin.lerp(a.colour * 0.85, fur),
                rough: 0.36 + 0.24 * fur,
                hair: a.long,
                grain: set(a.lie + Vec3::X * JOINTS[0]).normalize_or(Vec3::NEG_Z),
                loose: 0.0,
                bones,
                weights,
            });
        }
        let faces = skin.tris.iter().flat_map(|t| t.map(|i| first + i as u32));
        c.body.indices.extend(faces);
    };
    let coat = |p: Vec3| body_coat(p, &legs);
    skin(
        &mut c,
        vec3(-0.06, -0.20, -0.20),
        vec3(1.06, 0.20, 0.20),
        0.0092,
        &|p| trunk(p, &legs, false),
        &coat,
        &|p| on_trunk(p, &legs),
    );
    let reach = 0.125;
    skin(
        &mut top,
        head.at - reach,
        head.at + reach,
        0.0030,
        &|p| Head::far(head.local(p)),
        &|p| {
            // Dry all round: it does not stay in the water in one place.
            let mut a = head_coat(&head, p.with_y(p.y.max(0.05)));
            let q = head.local(p);
            let low = smooth(0.02, -0.075, q.x + 0.4 * q.y);
            a.colour = a.colour.lerp(DARK * 1.5, 0.7 * low);
            a
        },
        &|_| four(&mut [(HEAD, 1.0)]),
    );
    for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
        let side = vec3(1.0, 1.0, s);
        let (low, high) = (vec3(0.24, 0.02, 0.0), vec3(0.40, 0.18, 0.17));
        let turned = |v: Vec3| if s > 0.0 { v } else { vec3(v.x, v.y, 0.0) };
        skin(
            &mut c,
            turned(low) - Vec3::Z * if s > 0.0 { 0.0 } else { high.z },
            turned(high),
            0.0034,
            &|p| {
                let m = p * side;
                join(limb(m, ARM[1], ARM[2], 0.034, 0.0225), paw(m), 0.010)
            },
            &coat,
            &|p| {
                let t = along(p * side, ARM[1], ARM[2]);
                let hand = smooth(0.70, 1.15, t);
                let upper = smooth(0.15, -0.30, t);
                let at = ARMS + 3 * i;
                four(&mut [
                    (at, 0.5 * upper),
                    (at + 1, (1.0 - hand) * (1.0 - 0.5 * upper)),
                    (at + 2, hand),
                ])
            },
        );
        let l = legs[i];
        let mid = (l.heel + l.f[1] * 0.075) * side;
        skin(
            &mut c,
            mid - vec3(0.13, 0.13, 0.13),
            mid + vec3(0.13, 0.13, 0.13),
            0.0030,
            &|p| paddle(p * side, l.f).0,
            &coat,
            &|p| {
                let t = smooth(0.030, 0.095, (p * side - l.heel).dot(l.f[1]));
                let at = LEGS + 3 * i;
                four(&mut [(at + 1, 1.0 - t), (at + 2, t)])
            },
        );
    }
    claws(&legs, |at, hind, left| {
        // Red brown in front, dark behind.
        let horn = if hind {
            vec3(0.045, 0.034, 0.028)
        } else {
            vec3(0.120, 0.044, 0.022)
        };
        let grid: Vec<(Vec3, Vec3)> = (0..49)
            .map(|k| {
                let p = at((k % 7) as f32 / 6.0, (k / 7) as f32 / 6.0).0;
                (set(p), horn)
            })
            .collect();
        let mid = grid.iter().map(|g| g.0).sum::<Vec3>() / 49.0;
        let bone = if hind { LEGS } else { ARMS } + 2 + if left { 0 } else { 3 };
        let out = |k: usize| (grid[k].0 - mid).normalize_or(Vec3::Y);
        c.sheet(6, 6, &grid, out, [0.30, 0.0], |_| four(&mut [(bone, 1.0)]));
    });
    let mut turn = 0.0f32;
    let mut luck = || {
        turn += 1.0;
        chance(turn * 0.37, 11.0)
    };
    whiskers(&mut luck, |line, thick| {
        // Flat blades, a little stouter than they are.
        let [a, b, e] = line.map(|q| set(head.world(q)));
        let side = (b - a).cross(vec3(0.2, 0.3, 1.0)).normalize_or(Vec3::X) * thick * 1.7;
        let grid: Vec<(Vec3, Vec3)> = (0..12)
            .map(|k| {
                let v = (k / 2) as f32 / 5.0;
                let p = a.lerp(b, v).lerp(b.lerp(e, v), v);
                let w = (1.0 - 0.88 * v) * if k % 2 == 0 { 1.0 } else { -1.0 };
                (p + side * w, vec3(0.80, 0.74, 0.64) * (0.72 + 0.28 * v))
            })
            .collect();
        c.sheet(
            1,
            5,
            &grid,
            |_| Vec3::Y,
            [0.3, 0.0],
            |_| four(&mut [(HEAD, 1.0)]),
        );
    });
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        let turn = |v: Vec3| set(head.turn * (v * side) + Vec3::X * JOINTS[0]);
        let own = |p: Vec3| {
            let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| set(a) - set(Vec3::ZERO));
            let p = p - set(Vec3::ZERO);
            vec3(p.dot(x), p.dot(y), p.dot(z))
        };
        Socket {
            who: AnimalEye::SeaOtter,
            bone: HEAD as u8,
            at: set(head.world(EYE_AT * side)),
            gaze: turn(Head::look()),
            nose: turn(Vec3::X),
            up: turn(Vec3::Y),
            radius: BALL,
            clear: 0.84,
            open: &|a| rim(SLIT, a),
            skin: &|p| Head::far(head.local(own(p))),
            dye: &|p| {
                let a = head_coat(&head, own(p));
                a.skin.lerp(a.colour * 0.7, smooth(0.0, 0.004, a.long))
            },
            reach: 0.55,
            dark: 0.26,
        }
        .fit(&mut top);
    }
    // Shorter hair, and more of it, on the head.
    let mut body = c.body.furred_in(locks * 3 / 5, 0.6);
    let top = top.body.furred_in(locks * 2 / 5, 0.55);
    let first = body.vertices.len() as u32;
    body.vertices.extend(top.vertices);
    body.locks.extend(
        top.locks
            .into_iter()
            .map(|r| r.start + first..r.end + first),
    );
    let from = body.indices.len();
    body.indices.extend(top.indices.iter().map(|i| first + i));
    body.eyes.extend(top.eyes.into_iter().map(|mut e| {
        e.indices = e.indices.start + from..e.indices.end + from;
        e
    }));
    body.rest = bones();
    body
}

/// The same with eyes that look about and shut.
#[must_use]
pub fn grow_seeing(locks: usize) -> (Body, Lids) {
    let (mut body, head) = (grow(locks), straight());
    // It goes feet first here, so that its left is on the other side.
    let left = vec3(1.0, 1.0, -1.0);
    let turn = |v: Vec3| set(head.turn * (v * left) + Vec3::X * JOINTS[0]);
    let gaze = turn(Head::look());
    let nose = turn(Vec3::X);
    let nose = (nose - gaze * nose.dot(gaze)).normalize();
    let up = gaze.cross(nose);
    let eye = Opening {
        head: HEAD,
        at: set(head.world(EYE_AT * left)),
        axes: [nose, if up.dot(turn(Vec3::Y)) < 0.0 { -up } else { up }, gaze],
        radius: BALL,
        edge: &|a| rim(SLIT, a),
        lie: 1.07,
        gives: 0.55,
        parts: MAMMAL,
        carried: 0.0,
        third: false,
    };
    let lids = Lids::put_on(&mut body, &eye);
    (body, lids)
}

/// One that lives on its back: it drifts and rides the swell, looks about,
/// rubs its face, rolls over to wet its fur, and paddles off head first.
#[derive(Clone, Debug)]
pub struct Raft {
    /// The middle of its chest, on the water.
    pub at: Vec3,
    /// Which way its head points: 0 is along +z.
    pub yaw: f32,
    pub speed: f32,
    /// How far through a roll it is, 0 to 1.
    pub roll: f32,
    /// How busy its paws are with its face, 0 to 1.
    pub rubs: f32,
    kick: f32,
    lean: Quat,
    bend: f32,
    time: f32,
    rest: Vec<Vec3>,
}

impl Raft {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            at,
            yaw,
            speed: 0.0,
            roll: 0.0,
            rubs: 0.0,
            kick: time.fract(),
            lean: Quat::IDENTITY,
            bend: 0.0,
            time,
            rest: bones(),
        }
    }

    /// On by `dt` seconds towards `place`. `water` is the height of the water
    /// at a place (x, z).
    pub fn step(&mut self, dt: f32, place: Vec3, water: impl Fn(Vec2) -> f32) {
        let was = self.time;
        self.time += dt;
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        let off = (place - self.at).with_y(0.0);
        let far = off.length();
        let near = smooth(0.25, 1.0, far);
        let miss = (off.x.atan2(off.z) - self.yaw + PI).rem_euclid(TAU) - PI;
        let quick = (miss * 0.9).clamp(-0.6, 0.6) * near;
        self.bend += (quick - self.bend) * soft(1.6);
        self.yaw += self.bend * dt;
        let want = 0.55 * near * miss.cos().max(0.1);
        self.speed += (want - self.speed) * soft(0.9);
        let (s, c) = self.yaw.sin_cos();
        self.at += vec3(s, 0.0, c) * self.speed * dt;
        self.kick = (self.kick + dt * (0.25 + 1.5 * smooth(0.05, 0.5, self.speed))).fract();
        // Now and then it rolls over, and more often it rubs its face.
        let calm = far < 0.8;
        let round = |t: f32, long: f32| (t / long).floor();
        if calm && self.roll == 0.0 && round(was, 23.0) != round(self.time, 23.0) {
            self.roll = 1e-4;
        }
        if self.roll > 0.0 {
            self.roll += dt / 3.8;
            if self.roll >= 1.0 {
                self.roll = 0.0;
            }
        }
        let busy = calm && self.roll == 0.0 && self.time.rem_euclid(23.0) > 11.0;
        self.rubs += (f32::from(u8::from(busy)) - self.rubs) * soft(1.8);
        // It rides the swell with its whole length.
        let flat = vec2(self.at.x, self.at.z);
        let (on, over) = (vec2(s, c) * 0.42, vec2(c, -s) * 0.14);
        let [a, b, l, r] = [flat + on, flat - on, flat + over, flat - over].map(&water);
        self.at.y += (0.25 * (a + b + l + r) - self.at.y) * soft(9.0);
        let up = vec3(
            -(a - b) / 0.84 * s - (l - r) / 0.28 * c,
            1.0,
            -(a - b) / 0.84 * c + (l - r) / 0.28 * s,
        );
        let want = Quat::from_rotation_arc(Vec3::Y, up.normalize());
        self.lean = self.lean.slerp(want, soft(5.0));
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let t = self.time;
        let rest = &self.rest;
        let go = smooth(0.05, 0.45, self.speed);
        // A roll starts and ends softly; it sinks a little in the middle.
        let round = self.roll * self.roll * (3.0 - 2.0 * self.roll);
        let over = (self.roll * PI).sin();
        let trunk = self.lean
            * Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_z(round * TAU + 0.05 * (t * 0.7).sin() * (1.0 - go))
            * Quat::from_rotation_x(0.03 * (t * 1.3).sin());
        let at = self.at
            + trunk * (rest[0] * vec3(0.0, 1.0, 0.0)) * (1.0 - over)
            + Vec3::Y * (0.004 * (t * 1.6).sin() - 0.075 * over);
        let mut joints = vec![(trunk, at)];
        let hang = |joints: &[(Quat, Vec3)], from: usize, bone: usize, turn: Quat| {
            let (up, start): (Quat, Vec3) = joints[from];
            (
                (up * turn).normalize(),
                start + up * (rest[bone] - rest[from]),
            )
        };
        // The long body curls for a roll and sways with each kick.
        for k in 1..JOINTS.len() {
            let late = 0.8 * k as f32;
            let tail = f32::from(u8::from(k > 2));
            let up = 0.03 * (t * 1.1 - late).sin() + 0.10 * over + 0.06 * self.rubs * (1.0 - tail);
            let side = 0.045 * go * (self.kick * TAU - late).sin()
                + 0.05 * tail * (t * 0.8 - late).sin()
                + 0.10 * self.bend;
            let turn = Quat::from_rotation_x(up) * Quat::from_rotation_y(side);
            joints.push(hang(&joints, k - 1, k, turn));
        }
        // It looks about, slowly, holding still in between.
        let glance = |rate: f32, by: f32| {
            let x = t * rate + by;
            let k = x.floor();
            let hold = |k: f32| 2.0 * chance(k, by) - 1.0;
            hold(k) + (hold(k + 1.0) - hold(k)) * smooth(0.0, 0.28, x - k)
        };
        let free = (1.0 - 0.8 * self.rubs) * (1.0 - over);
        let aside = 0.85 * glance(0.33, 2.0) * free;
        let rub = (t * 7.5).sin();
        let nod = 0.13 * glance(0.27, 7.0) * free - 0.52 * self.rubs * (1.0 + 0.08 * rub)
            + 0.22 * go
            - 0.25 * over;
        let half = Quat::from_rotation_y(0.4 * aside) * Quat::from_rotation_x(0.4 * nod);
        joints.push(hang(&joints, 0, NECK, half));
        let half = Quat::from_rotation_y(0.6 * aside)
            * Quat::from_rotation_x(0.6 * nod)
            * Quat::from_rotation_z(0.12 * glance(0.41, 4.0) * free);
        joints.push(hang(&joints, NECK, HEAD, half));
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let turn = t * 7.5 + 2.4 * i as f32;
            let lift = 0.62 * self.rubs + 0.05 * (t * 0.9 + i as f32).sin();
            let out = 0.10 * self.rubs * turn.sin();
            let k = ARMS + 3 * i;
            joints.push(hang(
                &joints,
                0,
                k,
                Quat::from_rotation_x(lift) * Quat::from_rotation_z(-s * out),
            ));
            joints.push(hang(
                &joints,
                k,
                k + 1,
                Quat::from_rotation_x(self.rubs * (0.12 + 0.14 * turn.sin())),
            ));
            joints.push(hang(
                &joints,
                k + 1,
                k + 2,
                Quat::from_rotation_x(self.rubs * 0.25 * (turn + 0.8).sin()),
            ));
        }
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            // Each paddle sweeps down and back flat, and comes up folded.
            let turn = (self.kick + 0.5 * i as f32) * TAU;
            let idle = 0.06 * (t * 0.8 + 2.0 * i as f32).sin();
            let hip = -0.20 * go + 0.34 * go * turn.sin() + idle;
            let k = LEGS + 3 * i;
            joints.push(hang(
                &joints,
                2,
                k,
                Quat::from_rotation_x(hip) * Quat::from_rotation_y(s * 0.10 * over),
            ));
            joints.push(hang(
                &joints,
                k,
                k + 1,
                Quat::from_rotation_x(-0.25 * go + 0.55 * go * (turn - 0.9).sin() + 1.5 * idle),
            ));
            joints.push(hang(
                &joints,
                k + 1,
                k + 2,
                Quat::from_rotation_x(0.40 * go * (turn - 1.7).sin() + idle),
            ));
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_paddles_to_its_place_and_rides_the_swell() {
        let water = |p: Vec2| 0.15 * (p.x * 0.8).sin() + 0.1 * (p.y * 1.1).cos();
        let place = vec3(5.0, 0.0, -7.0);
        let mut one = Raft::new(Vec3::ZERO, 0.0, 1.0);
        let (mut rolled, mut rubbed) = (false, false);
        for i in 0..60 * 120 {
            let was = one.pose().joints;
            one.step(1.0 / 60.0, place, water);
            for (a, b) in was.iter().zip(one.pose().joints) {
                assert!(b.1.is_finite() && a.1.distance(b.1) < 0.06, "it jumped");
            }
            if i > 60 {
                let high = water(vec2(one.at.x, one.at.z));
                assert!((one.at.y - high).abs() < 0.06, "off the water");
            }
            rolled |= one.roll > 0.5;
            rubbed |= one.rubs > 0.9;
        }
        assert!(one.at.with_y(0.0).distance(place) < 1.0 && rolled && rubbed);
    }

    #[test]
    fn its_body_is_whole() {
        let body = grow(0);
        let pose = Raft::new(Vec3::ZERO, 0.0, 0.0).pose();
        crate::swim::look_over(&body, &pose, 1.07);
        assert_eq!(body.eyes.len(), 2);
        let furred = grow(2000);
        assert!(furred.vertices.len() > body.vertices.len() + 10_000);
    }
}
