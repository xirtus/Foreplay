//! A hippopotamus, grown as one bare skin over its flesh. Its head is fitted to
//! the same marks on twelve photographs (iNaturalist, only looked at), solved
//! for one shape. In the head's own space the middle between the eyes is the
//! origin, ahead is +z and left +x; metres.

use crate::coat::{Skin, smooth};
use crate::flesh::{Body, Vertex, lie};
use crate::lids::Eyeball;
use crate::mould::Mould;
use crate::muscle::{columns, relief};
use crate::plan::{Flesh, Gait, Limb, Plan, bone};
use crate::shape::{cut, egg, flow, hash, join, limb, noise};
use crate::shape::{nets, slope};
use crate::wild_coat::Wild;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// The clear front of its left eye, and the ball behind it.
pub const EYE: Vec3 = vec3(0.151, 0.0, 0.0);
pub const BALL: f32 = 0.0230;
/// Out to here from the line it looks along, the ball is clear.
pub const CLEAR: f32 = 0.68 * BALL;

fn look() -> Vec3 {
    vec3(0.82, 0.15, 0.55).normalize()
}

/// Where its left eye looks. The head hangs, so to look level it turns its
/// eyes up in it.
#[must_use]
pub fn gaze() -> Vec3 {
    vec3(0.80, 0.27, 0.53).normalize()
}

/// The middle of the ball of its left eye.
#[must_use]
pub fn eye_at() -> Vec3 {
    EYE - look() * (BALL + 0.0015)
}

/// The same on both sides.
#[must_use]
pub fn both(q: Vec3) -> Vec3 {
    vec3(q.x.abs(), q.y, q.z)
}

/// A place from the middle of the ball: towards the nose, up, and out.
#[must_use]
pub fn from_eye(m: Vec3) -> Vec3 {
    let g = look();
    let up = (Vec3::Y - g * g.y).normalize();
    let fore = g.cross(up);
    let fore = fore * fore.z.signum();
    let e = m - eye_at();
    vec3(e.dot(fore), e.dot(up), e.dot(g))
}

/// A round wedge from `a` to `b` on a plane.
fn drop(p: Vec2, a: Vec2, b: Vec2, ra: f32, rb: f32) -> f32 {
    let (d, q) = (b - a, p - a);
    let long = d.length();
    let x = q.dot(d) / long;
    let y = q.perp_dot(d).abs() / long;
    let s = (rb - ra) / long;
    let t = ((x + y * s / (1.0 - s * s).sqrt()) / long).clamp(0.0, 1.0);
    (q - d * t).length() - (ra + (rb - ra) * t)
}

/// How far outside the opening between the lids a place is, seen from ahead:
/// round behind, drawn out to a drooping corner towards the nose.
#[must_use]
pub fn slit(e: Vec3) -> f32 {
    let p = vec2(e.x, e.y);
    let round = drop(
        p,
        vec2(-0.0012, -0.0012),
        vec2(0.0420, -0.0225),
        0.0205,
        0.0014,
    );
    // The heavy upper lid lies over the top of the iris.
    let over = p.y - (0.0216 - 0.40 * p.x - 9.0 * p.x * p.x);
    -join(-round, -over, 0.006)
}

/// The creases round its eye, traced on a photograph: towards the nose and up
/// from the middle of the ball. The heavy hood folds over the upper lid, the
/// pouch hangs below and behind, and a slack roll runs round that.
const HOOD: [[f32; 2]; 7] = [
    [-0.0400, -0.0040],
    [-0.0272, 0.0173],
    [-0.0040, 0.0318],
    [0.0200, 0.0316],
    [0.0380, 0.0200],
    [0.0520, 0.0010],
    [0.0590, -0.0256],
];
const POUCH: [[f32; 2]; 6] = [
    [-0.0290, 0.0060],
    [-0.0262, -0.0070],
    [-0.0160, -0.0260],
    [0.0020, -0.0400],
    [0.0240, -0.0450],
    [0.0500, -0.0380],
];
const SLACK: [[f32; 2]; 6] = [
    [-0.0420, 0.0100],
    [-0.0410, -0.0230],
    [-0.0290, -0.0480],
    [-0.0060, -0.0640],
    [0.0250, -0.0706],
    [0.0540, -0.0660],
];

/// How far a place is from a traced line, more than 0 on its left, and how far
/// along the line that is, 0..1.
fn along(line: &[[f32; 2]], p: Vec2) -> (f32, f32) {
    let mut best = (f32::MAX, 0.0);
    let last = (line.len() - 1) as f32;
    for (i, w) in line.windows(2).enumerate() {
        let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
        let (d, q) = (b - a, p - a);
        let t = (q.dot(d) / d.length_squared()).clamp(0.0, 1.0);
        let far = (q - d * t).length();
        if far < best.0.abs() {
            best = (far * d.perp_dot(q).signum(), (i as f32 + t) / last);
        }
    }
    best
}

/// A crease along a traced line: narrow, steep on its right side, running out
/// at both ends.
fn crease(line: &[[f32; 2]], p: Vec2, right: f32, left: f32) -> f32 {
    let (x, t) = along(line, p);
    let v = if x < 0.0 { -x / right } else { x / left };
    (-v * v * 0.7 - 0.7 * v).exp() * smooth(0.0, 0.12, t) * smooth(1.0, 0.88, t)
}

fn rolls(e: Vec3, s: f32) -> f32 {
    let p = vec2(e.x, e.y) + 0.0022 * vec2(noise(e * 60.0), noise(e * 60.0 + 9.0));
    let edge = (s - 0.0105) / 0.0022;
    0.0016 * (-edge * edge).exp()
        + 0.0062 * crease(&HOOD, p, 0.0030, 0.0050)
        + 0.0045 * crease(&POUCH, p, 0.0050, 0.0034)
        + 0.0040 * crease(&SLACK, p, 0.0070, 0.0042)
        + 0.0020 * crease(&SLACK, p - vec2(-0.0055, -0.0065), 0.0030, 0.0020)
        + 0.0018 * crease(&POUCH, p - vec2(-0.0035, -0.0085), 0.0030, 0.0020)
}

/// How much wider the opening is outside than at the ball.
pub(crate) fn rim(e: Vec3) -> f32 {
    let top = smooth(-0.004, 0.010, e.y + 0.25 * e.x);
    0.0022 + 0.0088 * (1.0 - top) * smooth(-0.017, 0.004, e.x)
}

/// How far a place lies on the hood over its eye, 0..1.
fn hood(e: Vec3) -> f32 {
    let (x, _) = along(&HOOD, vec2(e.x, e.y));
    smooth(-0.0006, 0.0030, x)
        * smooth(0.038, 0.022, x + 0.006 * noise(e * 70.0))
        * smooth(-0.034, 0.002, e.y + 0.25 * e.x)
}

/// The eye's surroundings: a round mound with the lids cut into it.
fn socket(d: f32, m: Vec3) -> f32 {
    let e = from_eye(m);
    let out = e.length();
    if out > 0.14 {
        return d;
    }
    let mound = egg(
        e - vec3(-0.002, 0.002, BALL - 0.0640),
        vec3(0.070, 0.062, 0.0610),
    );
    let mut d = join(d, mound, 0.040);
    // Right round the ball there is nothing but lid.
    d += (mound - d) * smooth(0.110, 0.036, out);
    let s = slit(e);
    let front = smooth(-0.01, 0.012, e.z);
    d -= 0.0050 * hood(e) * front;
    d += rolls(e, s) * front * smooth(0.0010, 0.0060, s) * smooth(0.010, 0.0, d.abs());
    // The upper lid is a thick roll over the ball.
    let lid = vec3(e.x, e.y, e.z);
    let arch = (s - 0.0062).hypot(lid.length() - BALL - 0.0036) - 0.0062;
    let top = smooth(-0.004, 0.010, e.y + 0.25 * e.x);
    d = join(d, arch.max(-e.z) + 0.004 * (1.0 - top), 0.0045);
    // The opening widens outward: the wet rim of the lower lid lies open.
    // Behind, the lids meet close to the ball.
    let hole = 0.8 * (s - rim(e) * smooth(0.0002, 0.0065, out - BALL));
    d = cut(d, hole.max(-e.z), 0.0024);
    // Pink flesh lines the lids right up to the ball, and swells in the corner.
    let bed = egg(e - vec3(0.003, -0.002, 0.0), vec3(0.036, 0.028, 0.0146));
    let meat = egg(
        e - vec3(0.0260, -0.0130, 0.0024),
        vec3(0.0190, 0.0078, 0.0078),
    );
    d = join(d, join(bed, meat, 0.012), 0.0050);
    // Their wet edge lies on the ball, with no gap anywhere.
    let lap = (out - BALL - 0.0009 - 0.0030 * smooth(0.0, 0.0045, s))
        .max(-0.0016 - s)
        .max(-e.z);
    // It runs on into the ball: a sheet that ended there would be too thin for
    // the nets.
    join(d, lap, 0.0016)
}

/// Height of the line of the mouth, and of the furrow it runs into.
const MOUTH: [[f32; 2]; 12] = [
    [0.000, -0.100],
    [0.025, -0.118],
    [0.075, -0.165],
    [0.125, -0.205],
    [0.160, -0.258],
    [0.190, -0.318],
    [0.215, -0.372],
    [0.250, -0.408],
    [0.306, -0.410],
    [0.370, -0.388],
    [0.430, -0.374],
    [0.520, -0.366],
];

fn lips(z: f32) -> f32 {
    crate::garibaldi::along(&MOUTH, z)
}

/// Distance to the line of the mouth, across it.
#[must_use]
pub fn mouth(q: Vec3) -> f32 {
    let rise = (lips(q.z + 0.008) - lips(q.z - 0.008)) / 0.016;
    // The upper lip hangs lower at the sides than in the middle.
    let hang = 0.030 * smooth(0.03, 0.15, q.x.abs()) * smooth(0.16, 0.30, q.z);
    (q.y + hang - 0.010 - lips(q.z)) / (1.0 + rise * rise).sqrt()
}

const EAR: Vec3 = vec3(0.176, 0.098, -0.217);

/// An ear, from its middle: out, up and the way it opens.
fn ear(m: Vec3) -> Vec3 {
    let up = vec3(0.34, 0.93, -0.12).normalize();
    let open = vec3(0.55, -0.05, 0.83);
    let open = (open - up * up.dot(open)).normalize();
    let side = up.cross(open);
    let e = m - EAR;
    vec3(e.dot(side), e.dot(up), e.dot(open))
}

/// Its muzzle came out a little too long and too wide beside photographs: this
/// draws it in.
fn shorter(q: Vec3) -> Vec3 {
    let slim = 1.0 + 0.11 * smooth(0.08, 0.30, q.z);
    // Not so deep below the nostrils either.
    let deep = 0.24 * (q.y + 0.18).min(0.0) * smooth(0.02, 0.26, q.z);
    vec3(q.x * slim, q.y + deep, q.z + 0.075 * (q.z - 0.12).max(0.0))
}

/// Distance to its head.
#[must_use]
pub fn head(q: Vec3) -> f32 {
    let q = shorter(q);
    let m = both(q);
    let mut d = egg(q - vec3(0.0, -0.022, -0.190), vec3(0.172, 0.118, 0.215));
    // The long bridge down to the muzzle.
    let bridge = limb(
        q * vec3(0.87, 1.0, 1.0),
        vec3(0.0, -0.050, -0.020),
        vec3(0.0, -0.215, 0.318),
        0.082,
        0.078,
    );
    d = join(d, bridge, 0.060);
    // The brows stand up over the forehead, a ridge runs from each down to the
    // nostril.
    d = join(
        d,
        egg(m - vec3(0.111, 0.020, -0.018), vec3(0.047, 0.045, 0.062)),
        0.030,
    );
    d = join(
        d,
        limb(
            m,
            vec3(0.104, -0.040, 0.040),
            vec3(0.086, -0.185, 0.365),
            0.030,
            0.030,
        ),
        0.034,
    );
    // The upper lip is two huge pads, the nostrils stand on them.
    d = join(
        d,
        egg(m - vec3(0.100, -0.302, 0.322), vec3(0.115, 0.118, 0.121)),
        0.100,
    );
    d = join(
        d,
        egg(m - vec3(0.082, -0.182, 0.352), vec3(0.050, 0.038, 0.062)),
        0.055,
    );
    // The lip runs back along the gums to the cheek.
    d = join(
        d,
        egg(m - vec3(0.090, -0.255, 0.170), vec3(0.100, 0.130, 0.170)),
        0.070,
    );
    // Between the two pads it is only a groove.
    d = join(
        d,
        egg(q - vec3(0.0, -0.290, 0.336), vec3(0.110, 0.106, 0.104)),
        0.040,
    );
    // Lower jaw: wide in front for the tusks, and heavy behind.
    let mut jaw = egg(m - vec3(0.070, -0.375, 0.300), vec3(0.104, 0.088, 0.128));
    jaw = join(
        jaw,
        limb(
            m,
            vec3(0.088, -0.402, 0.285),
            vec3(0.105, -0.372, 0.020),
            0.066,
            0.086,
        ),
        0.060,
    );
    jaw = join(
        jaw,
        egg(m - vec3(0.118, -0.385, -0.120), vec3(0.098, 0.128, 0.145)),
        0.080,
    );
    // Its jowl: the corner of the jaw with the flesh on it hangs down behind.
    jaw = join(
        jaw,
        egg(m - vec3(0.120, -0.462, -0.105), vec3(0.104, 0.142, 0.140)),
        0.058,
    );
    // The floor of the mouth and the throat between its two halves.
    let floor = egg(q - vec3(0.0, -0.375, 0.280), vec3(0.130, 0.090, 0.145)).min(egg(
        q - vec3(0.0, -0.385, -0.030),
        vec3(0.165, 0.098, 0.270),
    ));
    jaw = join(jaw, floor, 0.060);
    d = join(d, jaw, 0.030);
    // The great muscle that shuts it.
    d = join(
        d,
        egg(m - vec3(0.135, -0.250, -0.055), vec3(0.117, 0.250, 0.190)),
        0.080,
    );
    // The mouth, cut in deep in front and running out behind in a soft furrow
    // that wanders down the cheek.
    let line = mouth(q);
    let deep = 0.030 * smooth(0.13, 0.26, q.z) + 0.006;
    let gap = (line.abs() - 0.0016).max(-d - deep);
    let on = smooth(0.100, 0.200, q.z);
    d = cut(
        d,
        gap + 0.05 * (1.0 - on),
        0.010 + 0.008 * smooth(0.26, 0.14, q.z),
    );
    let x = line + 0.030 * noise(q * 9.0) + 0.008 * noise(q * 27.0);
    let x = x / if x > 0.0 { 0.030 } else { 0.016 };
    d += 0.0105 * (-x * x).exp() * smooth(0.120, 0.165, q.z) * (1.0 - on);
    d = socket(d, m);
    // A nostril: a slanted opening in a raised rim, wide open now, up and
    // ahead. The air goes down and back from it.
    let (a, b) = (vec3(0.0790, -0.186, 0.420), vec3(0.1130, -0.156, 0.392));
    let ring = limb(m, a, b, 0.0230, 0.0200);
    d = join(d, ring, 0.024);
    let out = vec3(0.10, 0.62, 0.78);
    let slot = limb(m, a + out * 0.0225, b + out * 0.0215, 0.0072, 0.0085);
    let pit = limb(
        m,
        a.lerp(b, 0.45) + out * 0.012,
        vec3(0.076, -0.226, 0.336),
        0.0105,
        0.0100,
    );
    d = cut(d, join(slot, pit, 0.006), 0.0045);
    // The groove between the two.
    d += 0.005 * smooth(0.030, 0.0, m.x) * smooth(0.34, 0.44, q.z) * smooth(-0.30, -0.22, q.y);
    // The small round ear on its stalk.
    let e = ear(m);
    if e.length() < 0.16 {
        // Drawn to a blunt point.
        let e = e * vec3(1.0 + 0.55 * smooth(0.010, 0.085, e.y), 1.0, 1.0);
        let shell = egg(e, vec3(0.047, 0.080, 0.023));
        let hollow = egg(e - vec3(0.0, 0.008, 0.0215), vec3(0.039, 0.069, 0.0235));
        let stalk = limb(
            e,
            vec3(0.0, -0.040, 0.0),
            vec3(0.0, -0.090, -0.004),
            0.0200,
            0.0330,
        );
        d = join(d, cut(join(shell, stalk, 0.016), hollow, 0.004), 0.030);
    }
    if d.abs() < 0.02 {
        let on = snout(q);
        if on > 0.0 {
            d += 0.0036 * on * smooth(0.0052, 0.0012, root(q).0);
            // Between the pits the muzzle is all bumps.
            let own = q * 78.0 + 0.35 * flow(q * 40.0);
            d += 0.0030 * on * (seams(own, 0.55) - 0.3) - 0.0020 * on * noise(q * 45.0);
        }
        // Loose wet skin is crinkled behind the pads.
        let nose = (m - vec3(0.095, -0.165, 0.405)).length();
        let loose = smooth(0.17, 0.25, q.z)
            * (1.0 - snout(q))
            * smooth(-0.10, -0.16, q.y)
            * smooth(0.040, 0.080, nose);
        if loose > 0.0 {
            let own = q * vec3(34.0, 44.0, 34.0) + 0.8 * flow(q * 17.0);
            d += 0.0026 * loose * seams(own, 0.35);
        }
        d += 0.0022 * noise(q * 21.0) + 0.0011 * noise(q * 47.0);
    }
    d
}

/// Where the bristles stand: on the lips and the front of the chin.
#[must_use]
pub fn snout(q: Vec3) -> f32 {
    smooth(0.16, 0.42, q.z) * smooth(-0.130, -0.330, q.y)
}

const PORES: f32 = 0.0150;

/// The nearest root of a bristle: how far, and where.
#[must_use]
pub fn root(q: Vec3) -> (f32, Vec3) {
    let p = q / PORES - 0.5;
    let i = p.floor();
    let mut best = (f32::MAX, q);
    for k in 0..8 {
        let c = i + vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
        let own = vec3(hash(c + 3.1), hash(c + 27.7), hash(c - 11.3));
        let at = (c + 0.2 + 0.6 * own) * PORES;
        let d = at.distance(q);
        if d < best.0 {
            best = (d, at);
        }
    }
    best
}

const HIDE: Vec3 = vec3(0.078, 0.058, 0.050);
const PINK: Vec3 = vec3(0.285, 0.145, 0.112);

/// The colour of its head, and how wet it is, 0..1.
#[must_use]
pub fn face_dye(q: Vec3) -> (Vec3, f32) {
    let q = shorter(q);
    let m = both(q);
    let blot = noise(q * 13.0) + 0.6 * noise(q * 31.0);
    let mut c = HIDE * vec3(0.94, 0.80, 0.70) * (1.0 + 0.16 * blot + 0.10 * noise(q * 90.0));
    let blush = |c: Vec3, k: f32| c.lerp(PINK, k.clamp(0.0, 1.0));
    // Pink under the jaw, along the lips, in the ears and round the eyes.
    let low = smooth(-0.36, -0.56, q.y + 0.03 * blot);
    c = blush(c, 0.60 * low);
    let lip = smooth(0.030, 0.0, mouth(q).abs() + 0.008 * blot) * smooth(-0.02, 0.05, q.z);
    c = blush(c, 0.16 * lip * smooth(0.12, 0.24, q.z));
    // Their pits are dark, the nostrils pink within.
    let on = snout(q);
    if on > 0.0 {
        c *= 1.0 - 0.45 * on * smooth(0.0050, 0.0015, root(q).0);
    }
    let nose = (m - vec3(0.080, -0.182, 0.368)).length();
    c = blush(c, 0.7 * smooth(0.034, 0.018, nose));
    let e = ear(m);
    // Ears are brown with short hair, and pink only down in the middle.
    let shell = smooth(0.105, 0.075, e.length());
    let hair = 1.0
        + 0.45 * noise(e * vec3(420.0, 90.0, 420.0))
        + 0.9 * smooth(0.034, 0.042, vec2(e.x * 1.15, 0.55 * e.y).length());
    c = c.lerp(vec3(0.125, 0.090, 0.055) * hair, 0.70 * shell);
    let within = smooth(0.0, 0.006, e.z + 0.002)
        * smooth(
            0.034,
            0.012,
            (vec2(e.x, 0.55 * (e.y + 0.004))).length() + 0.006 * blot,
        );
    let lumps = 0.80 + 0.45 * noise(e * vec3(150.0, 70.0, 150.0));
    c = c.lerp(PINK * vec3(1.05, 0.90, 0.80) * lumps, 0.90 * within);
    let e = from_eye(m);
    // The hood is dark and olive, the slack skin behind and below pinkish, and
    // the corner stained red by what runs from it.
    if e.length() < 0.13 && e.z > -0.050 {
        let near = smooth(0.13, 0.10, e.length());
        let (x, _) = along(&SLACK, vec2(e.x, e.y));
        let slack = smooth(-0.012, 0.002, x) * smooth(0.02, -0.02, e.y + 0.3 * e.x);
        c = blush(c, 0.30 * near * slack * (1.0 + 0.3 * blot));
        let own = 1.0 + 0.30 * noise(e * 330.0);
        c = c.lerp(vec3(0.066, 0.049, 0.026) * own, 0.80 * hood(e));
        let stain = (vec2(e.x - 0.058, 0.8 * (e.y + 0.040))).length() + 0.006 * blot;
        c = c.lerp(
            vec3(0.190, 0.060, 0.030),
            0.75 * smooth(0.026, 0.008, stain),
        );
    }
    // The cheeks behind the corner of the mouth, and behind the ears.
    let cheek = (m - vec3(0.20, -0.27, 0.02)).length() + 0.035 * blot;
    let back = (m - vec3(0.19, 0.0, -0.21)).length() + 0.020 * blot;
    let speck = 1.0 - 0.35 * smooth(-0.1, 0.6, noise(q * 95.0));
    c = blush(
        c,
        0.26 * speck * smooth(0.17, 0.05, cheek).max(smooth(0.11, 0.05, back)),
    );
    let mut wet = 0.16;
    if e.length() < 0.07 && e.z > -0.004 {
        let s = slit(e);
        // The creases keep the dirt.
        c *= 1.0 - 0.55 * smooth(0.0009, 0.0032, rolls(e, s)) * smooth(0.004, 0.008, s);
        let rim = smooth(0.0100, 0.0065, s + 0.0007 * noise(e * 500.0));
        c = c.lerp(vec3(0.44, 0.185, 0.140), rim);
        // Paler where it touches the ball.
        let front = smooth(0.013, 0.025, e.x);
        c = c.lerp(
            vec3(0.52, 0.30, 0.25),
            0.7 * (1.0 - front) * smooth(0.0030, 0.0006, s),
        );
        c = c.lerp(
            vec3(0.42, 0.165, 0.100),
            0.9 * front * smooth(0.006, 0.0, s),
        );
        wet += 0.65 * rim;
    }
    (c, wet)
}

/// How near a place is to the seams between small cells, 0..1.
fn seams(p: Vec3, wide: f32) -> f32 {
    let (i, f) = ((p - 0.5).floor(), p - (p - 0.5).floor());
    let (mut one, mut two) = (9.0f32, 9.0f32);
    for k in 0..8 {
        let o = vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
        let c = i + o;
        let own = vec3(hash(c), hash(c + 17.3), hash(c - 41.9));
        let d = (o + 0.15 + 0.70 * own - f).length_squared();
        if d < one {
            (one, two) = (d, one);
        } else {
            two = two.min(d);
        }
    }
    smooth(wide, 0.0, two.sqrt() - one.sqrt())
}

/// Fine relief of its bare skin, in metres: small cells in larger ones, drawn
/// out along the rolls round the eyes.
#[must_use]
pub fn grain(q: Vec3) -> f32 {
    let m = both(q);
    let e = from_eye(m);
    let near = smooth(0.085, 0.030, e.length());
    let bend = m + 0.0016 * flow(m * 95.0);
    // Drawn out up and down, as the skin hangs, smoother out on the muzzle.
    let long = vec3(1.0, 0.27, 1.20);
    let much = (1.0 - 0.6 * snout(q)) * smooth(0.055, 0.105, ear(m).length()).max(0.25);
    let mut deep = much * 0.000_74 * seams(bend * long * 185.0, 0.42)
        + much * 0.000_28 * seams(bend * vec3(1.0, 0.34, 1.1) * 74.0, 0.22)
        + 0.000_34 * seams(bend * vec3(1.0, 0.8, 0.8) * 270.0, 0.34)
        + 0.000_12 * seams(bend * 420.0, 0.34);
    // Coarsest on the cheek, where it hangs in the loosest mesh.
    deep *= 1.0 + 0.9 * smooth(-0.06, -0.16, q.y) * smooth(0.20, 0.08, q.z);
    deep *= 1.0 - 0.75 * near;
    if near > 0.0 {
        // Lines that follow the lids.
        let s = slit(e) + 0.0009 * noise(e * 260.0) + 0.0016 * noise(e * 70.0);
        let line = (noise(vec3(s * 620.0, 3.0, 7.0 * e.y.atan2(e.x)))).abs();
        deep += near * smooth(0.002, 0.007, s) * 0.000_30 * smooth(0.30, 0.0, line);
        deep += near * 0.000_07 * seams(bend * 900.0, 0.4);
    }
    -deep
}

/// The middle between its eyes on the standing animal, and how far its nose
/// hangs.
pub const BROW: Vec3 = vec3(0.0, 0.900, 1.800);
pub const HANG: f32 = 0.49;

/// From the standing animal into the space of its head.
#[must_use]
pub fn to_head(p: Vec3) -> Vec3 {
    Quat::from_rotation_x(-HANG) * (p - BROW)
}

/// And back.
#[must_use]
pub fn from_head(q: Vec3) -> Vec3 {
    BROW + Quat::from_rotation_x(HANG) * q
}

/// A point down its middle or down a leg: x, y, z, radius, and how wide it is
/// for its depth.
type Knot = [f32; 5];

/// The barrel and the neck, measured from the side on five photographs, and
/// their width on three from straight above.
const TRUNK: [Knot; 11] = [
    [0.0, 0.935, -0.980, 0.205, 1.06],
    [0.0, 0.915, -0.800, 0.380, 0.95],
    [0.0, 0.910, -0.600, 0.455, 0.95],
    [0.0, 0.897, -0.350, 0.505, 0.96],
    [0.0, 0.880, -0.050, 0.526, 0.97],
    [0.0, 0.868, 0.250, 0.502, 0.97],
    [0.0, 0.875, 0.520, 0.464, 0.95],
    [0.0, 0.875, 0.800, 0.427, 0.92],
    [0.0, 0.895, 1.060, 0.372, 0.90],
    [0.0, 0.880, 1.260, 0.338, 0.89],
    [0.0, 0.848, 1.420, 0.310, 0.88],
];

/// A leg above the foot is a twentieth of the whole length across, measured on
/// two more photographs.
const FORELEG: [Knot; 6] = [
    [0.300, 0.560, 0.700, 0.152, 0.86],
    [0.302, 0.430, 0.690, 0.124, 0.92],
    [0.300, 0.310, 0.715, 0.098, 0.98],
    [0.300, 0.230, 0.738, 0.090, 1.02],
    [0.300, 0.150, 0.750, 0.090, 1.06],
    [0.300, 0.085, 0.768, 0.102, 1.10],
];

const HINDLEG: [Knot; 6] = [
    [0.300, 0.600, -0.760, 0.240, 0.74],
    [0.305, 0.450, -0.770, 0.170, 0.84],
    [0.306, 0.340, -0.790, 0.113, 0.92],
    [0.308, 0.250, -0.835, 0.094, 0.98],
    [0.310, 0.160, -0.822, 0.090, 1.04],
    [0.310, 0.085, -0.790, 0.101, 1.10],
];

/// Its toes, seen from above: which way each points.
const TOES: [f32; 4] = [-1.10, -0.36, 0.36, 1.10];

fn toe(front: bool, k: usize) -> [Vec3; 3] {
    let at = if front { FORELEG[5] } else { HINDLEG[5] };
    let way = vec3(TOES[k].sin(), 0.0, TOES[k].cos());
    let far = if front { 1.0 } else { 0.93 };
    let at = vec3(at[0], 0.0, at[2] - 0.010);
    [
        at + way * 0.050 * far + Vec3::Y * 0.088,
        at + way * 0.108 * far + Vec3::Y * 0.046,
        at + way * 0.140 * far + Vec3::Y * 0.028,
    ]
}

impl Plan {
    /// A big bull hippopotamus: a barrel of two tons, 1.4 metres high and 3.4
    /// long. The average one has a ton and a half.
    #[must_use]
    pub fn hippo(seed: u64) -> Self {
        use bone::*;
        let front = Limb {
            blade: Some(vec3(0.200, 1.170, 0.700)),
            joints: [
                vec3(0.300, 0.780, 0.900),
                vec3(0.320, 0.520, 0.660),
                vec3(0.303, 0.235, 0.735),
                vec3(0.300, 0.095, 0.750),
                vec3(0.300, 0.0, 0.860),
            ],
        };
        let hind = Limb {
            blade: None,
            joints: [
                vec3(0.240, 0.920, -0.720),
                vec3(0.330, 0.590, -0.530),
                vec3(0.311, 0.270, -0.860),
                vec3(0.310, 0.095, -0.805),
                vec3(0.310, 0.0, -0.690),
            ],
        };
        let mid = |y: f32, z: f32| vec3(0.0, y, z);
        let h = |x: f32, y: f32, z: f32| from_head(vec3(x, y, z));
        let (bones, legs) = Self::frame(
            [
                mid(1.200, -0.500),
                mid(1.200, 0.150),
                mid(1.060, 0.850),
                mid(0.980, 1.250),
                h(0.0, -0.030, -0.340),
                h(0.0, -0.220, 0.480),
            ],
            mid(1.130, -1.020),
            [EAR - Vec3::Y * 0.045, EAR + vec3(0.018, 0.048, -0.006)].map(from_head),
            [mid(1.090, -1.150), mid(0.640, -1.275)],
            &front,
            &hind,
        );
        let mut flesh = Vec::new();
        let mut put = |bone: usize, a: Vec3, b: Vec3, r: [f32; 2], wide: f32, soft: f32| {
            flesh.push(Flesh {
                bone,
                a,
                b,
                ra: r[0],
                rb: r[1],
                wide,
                soft,
                flush: false,
            });
        };
        let p = |k: Knot| vec3(k[0], k[1], k[2]);
        let line = |knots: &[Knot], t: f32| -> Knot {
            let last = knots.len() - 1;
            let (k, t) = (t as usize, t.fract());
            let at = |j: usize| knots[j.min(last)];
            let (a, b, c, d) = (at(k.max(1) - 1), at(k), at(k + 1), at(k + 2));
            std::array::from_fn(|n| {
                let (a, b, c, d) = (a[n], b[n], c[n], d[n]);
                let bend = 2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a);
                b + 0.5 * t * (c - a + t * bend)
            })
        };
        for i in 0..(TRUNK.len() - 1) * 3 {
            let [a, b] = [i, i + 1].map(|i| line(&TRUNK, i as f32 / 3.0));
            let on = match (a[2] + b[2]) * 0.5 {
                z if z < -0.50 => PELVIS,
                z if z < 0.15 => LOIN,
                z if z < 0.85 => CHEST,
                z if z < 1.25 => NECK,
                _ => NAPE,
            };
            put(on, p(a), p(b), [a[3], b[3]], a[4], 0.030);
        }
        // The throat hangs from the jaw to the chest, as deep as the chin.
        for (bone, a, b, r) in [
            (NAPE, [0.735, 1.470], [0.715, 1.330], [0.195, 0.225]),
            (NECK, [0.715, 1.330], [0.665, 1.050], [0.225, 0.255]),
        ] {
            put(bone, mid(a[0], a[1]), mid(b[0], b[1]), r, 0.96, 0.08);
        }
        // The ridge of the back, hidden in fat but for the withers and hips.
        put(
            CHEST,
            mid(1.250, 0.850),
            mid(1.290, 0.450),
            [0.085, 0.100],
            1.6,
            0.12,
        );
        put(
            LOIN,
            mid(1.310, -0.100),
            mid(1.300, -0.560),
            [0.100, 0.095],
            1.8,
            0.12,
        );
        // Its head, roughly: what tells the skin which bone it hangs on.
        for (a, b, r, wide) in [
            (
                [0.0, -0.030, -0.260],
                [0.0, -0.030, -0.080],
                [0.115, 0.110],
                1.35,
            ),
            (
                [0.0, -0.050, -0.020],
                [0.0, -0.210, 0.340],
                [0.095, 0.090],
                1.25,
            ),
            (
                [0.0, -0.285, 0.340],
                [0.0, -0.285, 0.400],
                [0.120, 0.105],
                1.75,
            ),
            (
                [0.0, -0.420, -0.060],
                [0.0, -0.405, 0.310],
                [0.140, 0.095],
                1.55,
            ),
            (
                [0.0, -0.250, -0.060],
                [0.0, -0.240, 0.140],
                [0.200, 0.160],
                1.20,
            ),
        ] {
            put(
                HEAD,
                from_head(a.into()),
                from_head(b.into()),
                r,
                wide,
                0.050,
            );
        }
        let ear = [EAR - Vec3::Y * 0.020, EAR + vec3(0.010, 0.028, -0.004)].map(from_head);
        put(EAR_L, ear[0], ear[1], [0.024, 0.024], 1.0, 0.02);
        let over = |v: Vec3| vec3(-v.x, v.y, v.z);
        put(EAR_R, over(ear[0]), over(ear[1]), [0.024, 0.024], 1.0, 0.02);
        // The tail is flat, to scatter its dung with.
        put(
            TAIL,
            mid(1.080, -1.130),
            mid(0.880, -1.215),
            [0.058, 0.040],
            0.80,
            0.060,
        );
        put(
            TAIL,
            mid(0.880, -1.215),
            mid(0.650, -1.262),
            [0.040, 0.018],
            0.62,
            0.020,
        );
        for (i, leg) in legs.iter().enumerate() {
            let side = |v: Vec3| if i % 2 == 0 { v } else { over(v) };
            let v = |x: f32, y: f32, z: f32| side(vec3(x, y, z));
            let knots = if leg.front {
                let blade = leg.blade.unwrap_or(CHEST);
                put(
                    blade,
                    v(0.270, 1.080, 0.700),
                    v(0.330, 0.800, 0.840),
                    [0.170, 0.190],
                    0.75,
                    0.16,
                );
                put(
                    leg.upper,
                    v(0.320, 0.800, 0.830),
                    v(0.330, 0.590, 0.690),
                    [0.200, 0.175],
                    0.78,
                    0.14,
                );
                &FORELEG
            } else {
                put(
                    leg.upper,
                    v(0.260, 0.960, -0.680),
                    v(0.325, 0.640, -0.590),
                    [0.300, 0.230],
                    0.82,
                    0.14,
                );
                put(
                    leg.upper,
                    v(0.240, 0.820, -0.900),
                    v(0.300, 0.560, -0.780),
                    [0.210, 0.180],
                    0.85,
                    0.12,
                );
                &HINDLEG
            };
            for n in 0..(knots.len() - 1) * 3 {
                let t = n as f32 / 3.0;
                let [a, b] = [n, n + 1].map(|n| line(knots, n as f32 / 3.0));
                let split = if leg.front { 3.0 } else { 2.9 };
                let on = if t < split { leg.lower } else { leg.cannon };
                let soft = if n == 0 { 0.10 } else { 0.020 };
                put(on, side(p(a)), side(p(b)), [a[3], b[3]], a[4], soft);
            }
            // Four toes in one broad pad.
            for k in 0..4 {
                let [a, b, c] = toe(leg.front, k).map(side);
                put(leg.foot, a, b, [0.060, 0.043], 1.0, 0.026);
                put(leg.foot, b, c, [0.043, 0.024], 1.0, 0.012);
            }
            let at = knots[5];
            put(
                leg.foot,
                v(at[0], 0.050, at[2] - 0.060),
                v(at[0], 0.050, at[2] + 0.030),
                [0.066, 0.066],
                1.40,
                0.040,
            );
        }
        let look = gaze();
        Self {
            name: "hippopotamus",
            seed,
            bones,
            flesh,
            hollows: Vec::new(),
            legs,
            mass: 2000.0,
            hip: 0.92,
            mouth: h(0.0, -0.420, 0.420),
            eyes: [1.0, -1.0].map(|s| from_head(eye_at() * vec3(s, 1.0, 1.0))),
            eye_radius: BALL,
            sight: AnimalEye::Hippo,
            gaze: Quat::from_rotation_x(HANG) * look,
            lean: 0.10,
            ribs: 15,
            antlers: Vec::new(),
            locks: Vec::new(),
            ear: [0.9, 1.6],
            easy: [0.0, 0.04, 0.06],
            high: [-0.06, -0.05, 0.06],
            graze: [0.42, 0.30, 0.10],
            bow: 0.3,
            flag: 0.5,
            gaits: vec![
                Gait {
                    // Even at its slowest its feet go in the order of a trot,
                    // as on film (Hutchinson and Pringle 2024).
                    name: "walk",
                    from: 0.0,
                    lands: [0.46, 0.94, 0.0, 0.51],
                    duty: 0.68,
                    lift: 0.07,
                    bob: [0.008, 2.0, 0.30],
                    rock: [-0.014, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.030,
                    rush: 0.0,
                    stride: 0.88,
                    tip: 0.45,
                },
                // It never leaves the trot, however fast it goes.
                Gait {
                    name: "trot",
                    from: 0.55,
                    lands: [0.0, 0.5, 0.5, 0.0],
                    duty: 0.42,
                    lift: 0.11,
                    bob: [0.022, 2.0, 0.20],
                    rock: [-0.012, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.012,
                    rush: 0.35,
                    stride: 0.95,
                    tip: 0.50,
                },
                // Flat out its short legs reach no further, they only go
                // quicker.
                Gait {
                    name: "fast trot",
                    from: 3.6,
                    lands: [0.0, 0.5, 0.5, 0.0],
                    duty: 0.40,
                    lift: 0.12,
                    bob: [0.020, 2.0, 0.20],
                    rock: [-0.012, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.010,
                    rush: 0.8,
                    stride: 0.70,
                    tip: 0.50,
                },
            ],
            skin: Skin::wild(seed, Wild::Hippo),
            paws: None,
            whiskers: (h(0.0, -0.300, 0.440), 0.0),
        }
    }
}

/// Its skin, to ask how far a place is from it.
#[derive(Debug)]
pub struct Hide {
    flesh: Mould,
}

/// The skin of the one that stands.
#[must_use]
pub fn hide() -> &'static Hide {
    static HIDE: OnceLock<Hide> = OnceLock::new();
    HIDE.get_or_init(|| Hide::new(&Plan::hippo(0)))
}

/// Folds that hang round the neck: how far back from the ears, how deep, how
/// wide, and how far up they reach on the standing animal.
const FOLDS: [[f32; 4]; 5] = [
    [-0.440, 0.030, 0.017, 1.20],
    [-0.500, 0.005, 0.022, 0.90],
    [-0.590, 0.012, 0.034, 1.05],
    [-0.690, 0.008, 0.036, 1.10],
    [-0.790, 0.007, 0.030, 0.98],
];

impl Hide {
    fn new(plan: &Plan) -> Self {
        let body: Vec<Flesh> = plan
            .flesh
            .iter()
            .filter(|f| !(bone::HEAD..=bone::EAR_R).contains(&f.bone))
            .copied()
            .collect();
        Self {
            flesh: Mould::new(&body, 0.10),
        }
    }

    /// Distance to the skin of the standing animal.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let mut d = self.flesh.far(p);
        let q = to_head(p);
        let m = both(p);
        let on_head = q.length() < 0.95;
        if on_head {
            d = join(d, head(q), 0.070);
        }
        if d.abs() < 0.06 {
            d += folds(m);
            if on_head {
                d += cheek(q);
            }
            // Heavy flesh is never smooth.
            d += 0.0050 * noise(p * 4.5) + 0.0026 * noise(p * vec3(11.0, 11.0, 14.0));
        }
        if m.y < 0.16 {
            d = nails(d, m);
            // What stands on the ground is flat.
            d = cut(d, p.y - 0.004, 0.012);
        }
        d
    }
}

/// The furrows of its cheek, traced on a photograph: ahead and up. Two run
/// from the corner of the eye, the second on into the corner of the mouth; one
/// bounds the chewing muscle, and the jowl hangs behind the last.
const TEAR: [[f32; 2]; 4] = [
    [0.040, -0.030],
    [0.074, -0.047],
    [0.102, -0.067],
    [0.138, -0.100],
];
const FURROW: [[f32; 2]; 10] = [
    [0.038, -0.050],
    [0.071, -0.062],
    [0.105, -0.097],
    [0.127, -0.126],
    [0.152, -0.158],
    [0.180, -0.189],
    [0.188, -0.222],
    [0.176, -0.257],
    [0.180, -0.285],
    [0.196, -0.325],
];
const CHEEK: [[f32; 2]; 6] = [
    [-0.060, -0.140],
    [-0.038, -0.179],
    [-0.012, -0.216],
    [0.040, -0.285],
    [0.065, -0.373],
    [0.090, -0.440],
];
const JOWL: [[f32; 2]; 4] = [
    [-0.030, -0.330],
    [0.000, -0.377],
    [0.048, -0.436],
    [0.090, -0.460],
];

/// How deep they are at a place on its head.
fn cheek(q: Vec3) -> f32 {
    if q.x.abs() < 0.08 || q.z.abs() > 0.30 {
        return 0.0;
    }
    let p = vec2(q.z, q.y) + 0.007 * vec2(noise(q * 17.0), noise(q * 17.0 + 5.0));
    let p = p + 0.0022 * vec2(noise(q * 55.0), noise(q * 55.0 + 5.0));
    let on = smooth(0.08, 0.11, q.x.abs());
    let mut deep = 0.0034 * crease(&TEAR, p, 0.012, 0.007)
        + 0.0085 * crease(&FURROW, p, 0.018, 0.010)
        + 0.0100 * crease(&CHEEK, p, 0.034, 0.030)
        + 0.0055 * crease(&JOWL, p, 0.026, 0.020);
    // Slack skin beside a furrow lies in finer ones that follow it.
    let (x, t) = along(&FURROW, p);
    let beside = smooth(-0.075, -0.020, x) * smooth(0.0, -0.010, x) * smooth(0.0, 0.2, t);
    let own = x + 0.004 * noise(q * vec3(20.0, 12.0, 20.0));
    let part = smooth(-0.3, 0.4, noise(vec3(own * 90.0, p.y * 14.0, 3.0)));
    deep += 0.0016 * part * beside * smooth(0.0, 1.0, (own * TAU / 0.013).cos());
    // Between the muscle and the furrow the flesh stands in a long roll.
    let (a, b) = (vec2(0.022, -0.170), vec2(0.112, -0.300));
    let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
    deep -= 0.0130 * (-((p - a - (b - a) * t).length() / 0.026).powi(2)).exp();
    on * deep
}

/// How much is missing there for the folds of its skin.
fn folds(m: Vec3) -> f32 {
    let mut deep = 0.0;
    let wave = 0.018 * noise(m * 3.1) + 0.006 * noise(m * 9.0);
    if m.z > 0.75 {
        for (i, [at, d, wide, top]) in FOLDS.into_iter().enumerate() {
            // They hang down and a little ahead, each over the next.
            let x = if i == 0 {
                // The first one is traced.
                let low = (m.y - 0.86).min(0.0);
                m.z - BROW.z + 0.431 + 0.52 * low * low + 0.25 * wave
            } else {
                m.z - BROW.z - at - 0.08 * (m.y - 0.75) + wave * 1.3
                    - 0.012 * (i as f32 * 2.1 + m.y * 9.0).sin()
            };
            let v = if x > 0.0 {
                x / wide * 1.5
            } else {
                -x / wide * 0.7
            };
            let on = smooth(top, top - 0.22, m.y) * smooth(0.30, 0.40, m.y + 0.2 * m.x);
            deep += d * on * (-v * v * 1.4 - 0.5 * v).exp();
        }
    }
    let line = |x: f32, wide: f32| (-(x / wide).powi(2)).exp();
    // Behind the shoulder, before the thigh, and under the tail.
    let x = m.z - 0.905 - 0.10 * (m.y - 0.9) + wave;
    deep += 0.010 * line(x, 0.020) * smooth(0.55, 0.80, m.y) * smooth(1.30, 1.10, m.y);
    let x = m.z - 0.470 - 0.55 * (m.y - 0.62) + wave;
    deep += 0.014 * line(x, 0.026) * smooth(0.36, 0.46, m.y) * smooth(0.90, 0.64, m.y);
    let x = m.z + 0.385 + 0.75 * (m.y - 0.50) + wave;
    deep += 0.016 * line(x, 0.026) * smooth(0.32, 0.42, m.y) * smooth(0.86, 0.58, m.y);
    // Rings where the short legs bend.
    if m.y < 0.55 && m.x > 0.10 && m.z < 1.2 {
        let ring = |at: f32, d: f32, lean: f32, ahead: f32| {
            // They bend, fade and run out: none goes all the way round.
            let x = m.y - at - lean * (m.z - ahead) + 1.1 * wave;
            let part = smooth(-0.35, 0.45, noise(vec3(m.x * 9.0, at * 23.0, m.z * 9.0)));
            0.45 * d * part * line(x, 0.012)
        };
        deep += if m.z > 0.2 {
            ring(0.262, 0.009, 0.20, 0.74)
                + ring(0.222, 0.007, 0.05, 0.74)
                + ring(0.150, 0.006, -0.10, 0.75)
                + ring(0.400, 0.008, 0.35, 0.70)
                + ring(0.455, 0.007, 0.45, 0.70)
        } else {
            ring(0.290, 0.008, 0.45, -0.84)
                + ring(0.240, 0.008, 0.20, -0.84)
                + ring(0.150, 0.006, -0.10, -0.80)
                + ring(0.400, 0.008, 0.55, -0.74)
        };
    }
    deep
}

/// How near the nail of a toe a place is: less than 0 on it.
#[must_use]
pub fn nail(m: Vec3) -> f32 {
    let front = m.z > 0.0;
    let at = if front { FORELEG[5] } else { HINDLEG[5] };
    let far = if front { 1.0 } else { 0.93 };
    let mut best = f32::MAX;
    for a in TOES {
        let way = vec3(a.sin(), 0.0, a.cos());
        let side = vec3(way.z, 0.0, -way.x);
        let e = m - vec3(at[0], 0.020, at[2] - 0.010) - way * 0.158 * far;
        // A blunt flat plate that leans back up the toe, like a small hoof.
        let e = vec3(
            e.dot(side),
            e.y,
            e.dot(way) + 0.75 * e.y + 9.0 * e.dot(side).powi(2),
        );
        best = best.min(egg(e, vec3(0.034, 0.036, 0.015)));
    }
    best
}

fn nails(d: f32, m: Vec3) -> f32 {
    let n = nail(m);
    // A seam all round it.
    join(cut(d, n - 0.0012, 0.004), n, 0.0030)
}

/// Scratches left by tusks: where one starts (up, ahead), how it runs, and how
/// wide it is; below nought on its right side.
const SCARS: [[f32; 5]; 14] = [
    [1.02, 0.56, -0.13, 0.05, 0.0028],
    [1.00, 0.52, -0.10, 0.04, 0.0022],
    [0.93, 0.16, 0.05, -0.16, 0.0020],
    [0.86, -0.42, -0.12, -0.07, 0.0030],
    [0.87, -0.46, -0.09, -0.05, 0.0020],
    [1.05, -0.62, -0.06, 0.14, 0.0022],
    [0.74, -0.86, -0.10, 0.02, 0.0026],
    [0.98, 0.98, -0.09, -0.03, 0.0022],
    [0.96, 0.44, -0.14, -0.05, -0.0028],
    [0.95, 0.40, -0.10, -0.03, -0.0020],
    [0.82, -0.12, 0.04, 0.15, -0.0022],
    [0.99, -0.55, -0.11, 0.06, -0.0028],
    [0.72, -0.80, -0.10, -0.03, -0.0022],
    [1.01, 0.92, -0.08, 0.03, -0.0024],
];

/// The colour of the standing animal, and how wet it is.
#[must_use]
pub fn dye(p: Vec3) -> (Vec3, f32) {
    let q = to_head(p);
    let m = both(p);
    let blot = noise(p * 5.0) + 0.6 * noise(p * 12.0) + 0.3 * noise(p * 29.0);
    let mut c = HIDE * vec3(0.98, 0.84, 0.76) * (1.0 + 0.16 * blot + 0.08 * noise(p * 70.0));
    let blush = |c: Vec3, k: f32| c.lerp(PINK, k.clamp(0.0, 1.0));
    // Pink below, with the dark hide breaking up into specks.
    let low = smooth(0.78, 0.44, m.y + 0.09 * blot) * smooth(0.10, 0.34, m.y);
    let inside = smooth(0.30, 0.18, m.x) * smooth(0.62, 0.40, m.y);
    let speck = smooth(0.25, 0.55, noise(p * 46.0)) * (1.0 - 0.5 * low);
    c = blush(c, (0.62 * low).max(0.70 * inside) * (1.0 - 0.75 * speck));
    let deep = folds(m);
    c = blush(
        c * (1.0 - 0.25 * smooth(0.004, 0.020, deep)),
        0.10 * smooth(0.003, 0.014, deep),
    );
    // Old scars of their fights.
    for [y, z, up, along, wide] in SCARS {
        let from = vec2(y, z) + 0.006 * noise(p * 14.0);
        let way = vec2(up, along);
        let at = vec2(m.y, p.z) - from;
        let t = at.dot(way) / way.length_squared();
        if p.x * wide > 0.0 && (0.0..1.0).contains(&t) && m.x > 0.15 {
            let thin = wide.abs() * (1.0 - (2.0 * t - 1.0).powi(4)) * (1.0 + 0.4 * noise(p * 60.0));
            let off = (at - way * t).length();
            c = c.lerp(
                PINK * vec3(0.80, 0.86, 0.92),
                0.42 * smooth(thin, 0.35 * thin, off),
            );
        }
    }
    let mut wet = 0.16;
    // Mud that has dried on it in torn patches, thickest on cheek and neck.
    let torn = noise(p * 3.6 + 4.0)
        + 0.60 * noise(p * 9.5)
        + 0.50 * noise(p * 27.0)
        + 0.40 * noise(p * 83.0);
    let from = -0.04
        + 0.32 * smooth(-0.60, -1.10, p.z - BROW.z)
        + 0.55 * smooth(0.02, 0.22, q.z) * smooth(-0.70, -0.50, p.z - BROW.z);
    // Hardly any on the brow, most behind the eye.
    let from = from + 0.30 * smooth(-0.06, 0.0, q.y) * smooth(-0.22, -0.10, q.z)
        - 0.80 * smooth(0.24, 0.08, vec2(q.z + 0.14, 1.3 * (q.y + 0.13)).length());
    let mut mud = smooth(from, from + 0.045, torn) * smooth(0.45, 0.75, m.y);
    let on = smooth(-0.44, -0.30, p.z - BROW.z) * smooth(0.95, 0.80, q.length());
    if on > 0.0 {
        let (face, w) = face_dye(q);
        c = c.lerp(face * (1.0 - 0.35 * smooth(0.004, 0.012, cheek(q))), on);
        wet += (w + 0.35 * snout(q) - wet) * on;
        // Its chin and cheeks have just been in the river: dark and shining up
        // to a ragged line.
        let line = -0.13
            + 0.45 * (q.z - 0.10)
            + 0.095 * noise(q * 7.0)
            + 0.045 * noise(q * 23.0)
            + 0.018 * noise(q * 80.0);
        let dip = on * smooth(0.012, -0.012, q.y - line);
        let lip = 0.68 + 0.32 * smooth(0.06, 0.18, q.z);
        c *= Vec3::ONE - dip * lip * vec3(0.40, 0.50, 0.60);
        wet += 0.58 * dip;
        // River mud still clings to the front of its lips.
        let m = both(q);
        let tan = smooth(0.29, 0.36, q.z + 0.05 * noise(q * 11.0))
            * smooth(
                -0.185,
                -0.235,
                q.y + 0.03 * noise(q * 14.0) + 0.05 * (m.x - 0.10).max(0.0),
            )
            * smooth(0.012, 0.045, mouth(q))
            * smooth(0.0030, 0.0060, root(shorter(q)).0);
        c = c.lerp(
            vec3(0.160, 0.092, 0.037),
            on * tan * (0.62 + 0.30 * noise(q * 31.0)),
        );
        // None where it is wet, on the lids or in the ears.
        mud *= 1.0 - dip;
        mud *= 1.0 - on * smooth(0.105, 0.080, from_eye(both(shorter(q))).length());
        mud *= 1.0 - on * smooth(0.100, 0.080, ear(both(shorter(q))).length());
    }
    // It lies on the ridges and leaves the wrinkles dark.
    let thin = 0.72 + 0.60 * noise(p * vec3(210.0, 80.0, 210.0));
    c = c.lerp(
        vec3(0.345, 0.258, 0.170) * (1.0 + 0.10 * blot),
        0.80 * mud * thin.min(1.0),
    );
    wet *= 1.0 - 0.9 * mud;
    if m.y < 0.10 {
        let n = nail(m);
        c = c.lerp(vec3(0.115, 0.082, 0.062), smooth(0.0008, -0.0008, n));
    }
    (c, wet)
}

/// Fine relief of the skin of the standing animal, in metres.
#[must_use]
pub fn wrinkle(p: Vec3) -> f32 {
    let q = to_head(p);
    if q.z > -0.30 && q.length() < 0.80 {
        return grain(q);
    }
    let bend = p + 0.006 * flow(p * 28.0);
    let m = both(p);
    let leg = smooth(0.60, 0.40, m.y);
    // Cells drawn out up and down on the body, across on the legs.
    let shape = vec3(1.0, 0.30 + 1.05 * leg, 1.15 - 0.55 * leg);
    -0.000_62 * seams(bend * shape * 175.0, 0.42) - 0.000_25 * seams(bend * shape * 260.0, 0.34)
}

/// The body of one, as a game needs it.
pub(crate) fn grow(plan: &Plan, cell: f32) -> Body {
    let hide = hide();
    let mut body = Body {
        rest: plan.bones.iter().map(|b| b.head).collect(),
        ..Default::default()
    };
    // The face finer than the barrel, and the skin round the eyes finest.
    let far = |p: Vec3| hide.far(p);
    let face = |p: Vec3| to_head(p).z > -0.24 && p.z > 1.30;
    let near = |p: Vec3| {
        let e = both(to_head(p)) - eye_at();
        e.abs().max_element() < 0.075
    };
    let fine = cell * 0.55;
    let sharp = (cell * 0.22).min(0.0045);
    let mut lay = |low: Vec3, high: Vec3, cell: f32, keep: &dyn Fn(Vec3) -> bool| {
        let skin = nets(low, high, cell, &far);
        let first = body.vertices.len() as u32;
        let dressed = crate::flesh::each(skin.p.len(), |i| {
            let (p, n) = (skin.p[i], skin.n[i]);
            let (colour, wet) = dye(p);
            Vertex {
                colour,
                rough: 0.52 - 0.32 * wet,
                hair: 0.0,
                ..plan.dress(p, n)
            }
        });
        body.vertices.extend(dressed);
        for t in &skin.tris {
            if t.iter().any(|&i| keep(skin.p[i])) {
                body.indices.extend(t.map(|i| first + i as u32));
            }
        }
    };
    lay(
        vec3(-0.72, -0.04, -1.36),
        vec3(0.72, 1.52, 2.00),
        cell,
        &|p| !face(p),
    );
    lay(
        vec3(-0.40, 0.16, 1.28),
        vec3(0.40, 1.34, 2.36),
        fine,
        &|p| face(p) && !near(p),
    );
    for s in [1.0f32, -1.0] {
        let at = from_head(eye_at() * vec3(s, 1.0, 1.0));
        lay(at - 0.115, at + 0.115, sharp, &near);
    }
    tidy(&mut body);
    body.muscles = plan.muscles();
    body.under = columns(&body.muscles, &body.vertices, &body.indices);
    let raised: Vec<f32> = body.under.iter().map(|c| plan.lean * relief(c)).collect();
    body.raise(&raised);
    for s in [1.0f32, -1.0] {
        let side = vec3(s, 1.0, 1.0);
        let at = from_head(eye_at() * side);
        let way = Quat::from_rotation_x(HANG) * (gaze() * side);
        ball(&mut body, AnimalEye::Hippo, at, way, BALL);
    }
    plan.faced(&mut body, 0..0);
    body
}

/// Leave out every point that no triangle uses.
pub(crate) fn tidy(body: &mut Body) {
    // What no triangle uses is left out.
    let mut now = vec![u32::MAX; body.vertices.len()];
    let mut kept = Vec::with_capacity(body.vertices.len());
    for i in &mut body.indices {
        let k = &mut now[*i as usize];
        if *k == u32::MAX {
            *k = kept.len() as u32;
            kept.push(body.vertices[*i as usize]);
        }
        *i = *k;
    }
    body.vertices = kept;
}

/// An eyeball in the head, of its own triangles.
pub(crate) fn ball(body: &mut Body, who: AnimalEye, at: Vec3, gaze: Vec3, radius: f32) {
    let first = body.vertices.len() as u32;
    let from = body.indices.len();
    for k in 0..21 * 13 {
        let (a, b) = ((k % 21) as f32 * TAU / 20.0, (k / 21) as f32 * PI / 12.0);
        let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
        body.vertices.push(Vertex {
            pos: at + n * radius,
            normal: n,
            colour: vec3(0.040, 0.015, 0.009),
            rough: 0.05,
            hair: 0.0,
            grain: lie(Vec3::NEG_Y, n),
            loose: 0.0,
            bones: [bone::HEAD as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    for j in 0..12u32 {
        for i in 0..20u32 {
            let a = first + j * 21 + i;
            body.indices
                .extend([a, a + 1, a + 21, a + 1, a + 22, a + 21]);
        }
    }
    body.eyes.push(Eyeball {
        who: who,
        bone: bone::HEAD,
        at,
        gaze,
        up: (Vec3::Y - gaze * gaze.y).normalize(),
        radius,
        indices: from..body.indices.len(),
    });
}

/// Every bristle on its lips, chin and ears, in the space of the head: a root,
/// a bend and an end.
pub fn bristles(mut put: impl FnMut([Vec3; 3], f32)) {
    let cell = |low: Vec3, high: Vec3, step: f32, mut one: Box<dyn FnMut(Vec3) + '_>| {
        let n = ((high - low) / step).ceil().as_ivec3();
        for z in 0..n.z {
            for y in 0..n.y {
                for x in 0..n.x {
                    one(low + vec3(x as f32, y as f32, z as f32) * step);
                }
            }
        }
    };
    let mut seen = std::collections::HashSet::new();
    cell(
        vec3(-0.25, -0.52, 0.24),
        vec3(0.25, -0.12, 0.54),
        PORES * 0.5,
        Box::new(|p| {
            let (_, at) = root(p);
            let key = (at * 1e4).as_ivec3().to_array();
            if snout(at) < 0.4 || !seen.insert(key) {
                return;
            }
            let d = head(at);
            if d.abs() > 0.0065 {
                return;
            }
            let n = slope(&head, at, 0.004);
            let at = at - n * d;
            let own = vec3(hash(at * 311.0), hash(at * 173.0), hash(at * 97.0)) - 0.5;
            // Three or four stiff ones out of one pit.
            for k in 0..2 {
                let turn = own * (0.6 + 0.8 * k as f32) * if k == 0 { 1.0 } else { -1.0 };
                let way = (n + turn + vec3(0.0, -0.45, 0.10)).normalize();
                let long = 0.004 + 0.009 * hash(at * (59.0 + k as f32));
                put(
                    [
                        at - n * 0.002,
                        at + way * long * 0.6,
                        at + way * long + Vec3::NEG_Y * long * 0.2,
                    ],
                    0.000_45,
                );
            }
        }),
    );
    // A fringe round the rim of each ear, longest at the top.
    let up = vec3(0.34, 0.93, -0.12).normalize();
    let open = vec3(0.55, -0.05, 0.83);
    let open = (open - up * up.dot(open)).normalize();
    let side = up.cross(open);
    for k in 0..520 {
        let own = |o: f32| hash(vec3(k as f32 * 0.37 + o, o * 3.1, 7.7));
        let turn = (own(1.0) - 0.5) * 4.6;
        let (s, c) = turn.sin_cos();
        let way = side * s + up * c;
        let deep = 0.80 + 0.20 * own(2.0);
        let at = EAR + side * (0.040 * s * deep) + up * (0.055 * c * deep) + open * 0.002;
        let long = (0.010 + 0.024 * own(3.0)) * (0.55 + 0.45 * c.max(0.0));
        let lean = vec3(own(4.0), own(5.0), own(6.0)) - 0.5;
        let way = (way * 0.8 + open * (0.15 + 0.5 * own(7.0)) + lean * 0.7).normalize();
        let mid = at + way * long * 0.55;
        let end = at + way * long + (lean - Vec3::Y * 0.5) * long * 0.3;
        for s in [1.0f32, -1.0] {
            let m = vec3(s, 1.0, 1.0);
            put([at * m, mid * m, end * m], 0.000_26);
        }
    }
}

/// Pieces of its skull on the standing animal: two ends, their radii, and how
/// wide each is for its depth. A narrow bridge between eyes on stalks of bone
/// and a front as wide as the cheeks, which holds the tusks.
pub(crate) fn skull() -> Vec<(Vec3, Vec3, [f32; 2], f32)> {
    let mut all = Vec::new();
    let mut put = |a: Vec3, b: Vec3, r: [f32; 2], wide: f32| {
        all.push((from_head(a), from_head(b), r, wide));
    };
    let v = vec3;
    put(
        v(0.0, -0.030, -0.300),
        v(0.0, -0.018, -0.130),
        [0.060, 0.060],
        1.35,
    );
    put(
        v(-0.095, -0.030, -0.325),
        v(0.095, -0.030, -0.325),
        [0.038, 0.038],
        1.0,
    );
    put(
        v(0.0, 0.010, -0.320),
        v(0.0, 0.034, -0.200),
        [0.022, 0.016],
        0.8,
    );
    put(
        v(0.0, -0.010, -0.120),
        v(0.0, -0.052, 0.030),
        [0.052, 0.052],
        1.85,
    );
    put(
        v(0.0, -0.075, 0.030),
        v(0.0, -0.172, 0.310),
        [0.056, 0.050],
        1.05,
    );
    for s in [1.0f32, -1.0] {
        let mut on = |a: [f32; 3], b: [f32; 3], r: [f32; 2], wide: f32| {
            let side = |p: [f32; 3]| v(p[0] * s, p[1], p[2]);
            put(side(a), side(b), r, wide);
        };
        // The front of the upper jaw, flared for the tusks, and its two pegs.
        on(
            [0.030, -0.180, 0.270],
            [0.112, -0.216, 0.360],
            [0.048, 0.050],
            1.0,
        );
        on(
            [0.112, -0.216, 0.360],
            [0.040, -0.206, 0.415],
            [0.050, 0.034],
            1.0,
        );
        on(
            [0.118, -0.225, 0.375],
            [0.132, -0.290, 0.385],
            [0.026, 0.017],
            1.0,
        );
        on(
            [0.024, -0.215, 0.425],
            [0.025, -0.280, 0.448],
            [0.014, 0.011],
            1.0,
        );
        on(
            [0.062, -0.215, 0.415],
            [0.064, -0.275, 0.432],
            [0.013, 0.010],
            1.0,
        );
        // The side of the face, down to the gums.
        on(
            [0.045, -0.130, 0.040],
            [0.062, -0.205, 0.300],
            [0.046, 0.040],
            0.9,
        );
        // Cheekbone, from before the eye out and back to the ear.
        let bow = [
            [0.082, -0.100, 0.070],
            [0.150, -0.080, 0.010],
            [0.188, -0.105, -0.070],
            [0.182, -0.115, -0.160],
            [0.118, -0.080, -0.245],
        ];
        for w in bow.windows(2) {
            on(w[0], w[1], [0.024, 0.023], 0.75);
        }
        // The ring of the eye, high on the skull.
        let (c, g) = (eye_at(), look());
        let up = (Vec3::Y - g * g.y).normalize();
        let fore = up.cross(g);
        let rim = |k: usize| {
            let (y, x) = (k as f32 / 14.0 * TAU).sin_cos();
            (c + (fore * x + up * y) * 0.040 - g * 0.004).to_array()
        };
        for k in 0..14 {
            on(rim(k), rim(k + 1), [0.0095, 0.0095], 1.0);
        }
        on(
            [0.070, -0.010, -0.030],
            [0.104, 0.014, -0.036],
            [0.030, 0.020],
            1.0,
        );
        // The lower jaw: hinge, a high thin wing, a corner that hooks far
        // down for the biting muscle, a deep bar, and the wide front.
        let (hinge, corner) = ([0.128, -0.125, -0.205], [0.146, -0.440, -0.140]);
        for k in 0..=20 {
            let t = k as f32 / 20.0;
            let from = v3(hinge).lerp(v3(corner), t).to_array();
            on(
                from,
                [0.104, -0.330 - 0.050 * t, 0.010],
                [0.020, 0.024],
                0.6,
            );
        }
        on(
            [0.118, -0.110, -0.120],
            [0.106, -0.300, -0.050],
            [0.014, 0.022],
            0.6,
        );
        on(corner, [0.142, -0.455, -0.060], [0.024, 0.018], 0.6);
        on(
            [0.104, -0.372, 0.000],
            [0.086, -0.392, 0.260],
            [0.044, 0.044],
            0.62,
        );
        on(
            [0.000, -0.392, 0.285],
            [0.118, -0.388, 0.318],
            [0.046, 0.046],
            1.0,
        );
        on(
            [0.000, -0.388, 0.340],
            [0.104, -0.384, 0.345],
            [0.032, 0.036],
            1.0,
        );
        // Its tusk, bent up and back, ground sharp on the one above.
        let tusk = [
            ([0.122, -0.385, 0.325], 0.029),
            ([0.156, -0.330, 0.360], 0.027),
            ([0.176, -0.272, 0.366], 0.022),
            ([0.182, -0.222, 0.350], 0.014),
            ([0.178, -0.190, 0.328], 0.004),
        ];
        for w in tusk.windows(2) {
            on(w[0].0, w[1].0, [w[0].1, w[1].1], 1.0);
        }
        // Teeth that lie forward like spades.
        on(
            [0.021, -0.378, 0.350],
            [0.021, -0.352, 0.472],
            [0.016, 0.012],
            1.0,
        );
        on(
            [0.056, -0.378, 0.345],
            [0.057, -0.352, 0.430],
            [0.012, 0.009],
            1.0,
        );
        for k in 0..6 {
            let t = k as f32 / 5.0;
            let z = -0.010 + 0.250 * t;
            let r = 0.029 - 0.007 * t;
            let x = 0.066 + 0.006 * t;
            on(
                [x, -0.205 - 0.030 * t, z],
                [x, -0.262 - 0.026 * t, z],
                [r, r * 0.92],
                0.75,
            );
            on(
                [x + 0.012, -0.345 - 0.012 * t, z],
                [x + 0.006, -0.290 - 0.020 * t, z],
                [r, r * 0.9],
                0.7,
            );
        }
    }
    all
}

const fn v3([x, y, z]: [f32; 3]) -> Vec3 {
    vec3(x, y, z)
}

/// The bones of a foot on one side: four rays from the wrist or the heel, each
/// to its own toe, and whether they move with the foot.
pub(crate) fn rays(front: bool, side: f32) -> Vec<(bool, Vec3, Vec3, [f32; 2])> {
    let (at, top) = if front {
        (vec3(0.303, 0.235, 0.735), 0.235)
    } else {
        (vec3(0.311, 0.255, -0.852), 0.255)
    };
    let mut all = Vec::new();
    for k in 0..4 {
        let [a, b, c] = toe(front, k);
        let across = (k as f32 - 1.5) * 0.030;
        let wrist = vec3(
            at.x + across,
            top - 0.040,
            at.z + 0.004 - 0.4 * across.abs(),
        );
        let s = |v: Vec3| vec3(v.x * side, v.y, v.z);
        let outer = if k == 0 || k == 3 { 0.86 } else { 1.0 };
        all.push((false, s(wrist), s(a), [0.021 * outer, 0.020 * outer]));
        all.push((true, s(a), s(b), [0.020 * outer, 0.018 * outer]));
        all.push((true, s(b), s(c), [0.018 * outer, 0.011 * outer]));
        // The small bones of the wrist.
        all.push((
            false,
            s(wrist + Vec3::Y * 0.022),
            s(wrist + Vec3::Y * 0.024),
            [0.020; 2],
        ));
    }
    all
}

/// The Cambridge Anatomical Museum catalogue, p. 61 (skeleton 707),
/// gives C7 T15 L4 S5 Ca16. Anatomical regions cross animation joints:
/// four thoracics lie on the forward end of the loin. Every rib follows
/// its own centrum. All distances are in metres on the existing bull.
fn postcranial(plan: &Plan) -> Vec<Flesh> {
    use bone::*;
    let mut frame = Frame(Vec::new());
    // From the sacrum towards the ears, indexed from the first rib.
    const RIBS: usize = 15;
    let on_chest = RIBS - 4;
    for (id, count) in [
        (LOIN, 8),
        (CHEST, on_chest),
        (NECK, 4),
        (NAPE, 3),
        (PELVIS, 5),
    ] {
        let axis = plan.bones[id];
        let step = (axis.tail - axis.head) / count as f32;
        for i in 0..count {
            let at = axis.head + step * (i as f32 + 0.5);
            let rib = match id {
                LOIN if i >= 4 => Some(on_chest + 7 - i),
                CHEST => Some(on_chest - 1 - i),
                _ => None,
            };
            if let Some(n) = rib {
                let t = n as f32 / (RIBS - 1) as f32;
                frame.rib(id, at, t);
            }
            // Width, height and backward rake estimated from the mounted
            // skeleton at the Museum of Veterinary Anatomy, FMVZ-USP.
            let (wing, height, rake) = match id {
                NAPE if i == 2 => (0.139, 0.060, 0.0),    // atlas
                NAPE if i == 1 => (0.077, 0.126, -0.033), // axis
                NECK | NAPE => (0.093, 0.083 + 0.051 * (1.25 - at.z), -0.009),
                PELVIS => (0.119 - 0.015 * i as f32, 0.097 - 0.013 * i as f32, -0.018),
                _ => match rib {
                    Some(n) => {
                        let t = n as f32 / (RIBS - 1) as f32;
                        (0.075, 0.188 - 0.107 * t.sqrt(), 0.088 * t - 0.061)
                    }
                    None => (0.157, 0.096, 0.034),
                },
            };
            frame.vertebra(id, at, step, wing, height, rake);
        }
    }
    // Follow the two arcs of its paddle-shaped tail to the narrow tip.
    let tail = plan.on(TAIL);
    for i in 0..16 {
        let at = |s: f32| {
            let t = i as f32 + s;
            if t <= 3.0 {
                plan.bones[PELVIS].tail.lerp(tail[0].a, t / 3.0)
            } else if t <= 9.0 {
                tail[0].a.lerp(tail[0].b, (t - 3.0) / 6.0)
            } else {
                tail[1].a.lerp(tail[1].b, (t - 9.0) / 7.0)
            }
        };
        let r = 0.016 - 0.00062 * i as f32;
        frame.add(
            if i < 3 { PELVIS } else { TAIL },
            at(0.23),
            at(0.77),
            [r, r * 0.90],
            1.0,
        );
    }
    for leg in plan.legs {
        frame.limb(plan, leg);
    }
    frame.0
}

struct Frame(Vec<Flesh>);

impl Frame {
    fn add(&mut self, bone: usize, a: Vec3, b: Vec3, [ra, rb]: [f32; 2], wide: f32) {
        self.0.push(Flesh {
            bone,
            a,
            b,
            ra,
            rb,
            wide,
            soft: 0.004,
            flush: false,
        });
    }

    fn vertebra(&mut self, id: usize, at: Vec3, step: Vec3, wing: f32, height: f32, rake: f32) {
        let fused = id == bone::PELVIS;
        let r = if fused { 0.046 } else { 0.39 * step.length() };
        let end = step * if fused { 0.23 } else { 0.09 };
        self.add(id, at - end, at + end, [r, r], 1.42);
        // Laminae flank the canal and meet above it at the neural spine.
        let arch = at + Vec3::Y * (r + 0.032);
        for s in [-1.0, 1.0] {
            let root = at + vec3(0.033 * s, 0.006, 0.0);
            let facet = root + vec3(-0.005 * s, 0.033, 0.0);
            self.add(id, root, facet, [0.020, 0.018], 0.86);
            self.add(id, facet, arch, [0.018, 0.014], 1.0);
            // Adjacent facets project over the disc space on each side.
            let reach = if id == bone::NECK || id == bone::NAPE {
                0.36
            } else {
                0.26
            };
            self.add(
                id,
                facet - step * reach,
                facet + step * reach,
                [0.015, 0.017],
                1.07,
            );
            let side = at + vec3(s * wing, 0.016, 0.010);
            self.add(id, root, side, [0.019, 0.014], 1.0);
            if wing > 0.12 {
                self.add(id, side, side - step * 0.29, [0.015, 0.014], 1.0);
            }
        }
        let tip = at + vec3(0.0, height, rake);
        self.add(id, arch, tip, [0.023, 0.016], 0.55);
        self.add(id, tip, tip + step * 0.10, [0.016, 0.014], 0.75);
    }

    // The first pairs tuck under the mobile shoulder. The angle of the
    // costal arch, the ventral limit and the sternum are mount estimates.
    fn rib(&mut self, id: usize, at: Vec3, t: f32) {
        let sweep = 0.048 + 0.317 * t;
        let depth = at.y - (0.475 + 0.135 * (1.0 - t).powi(3));
        let reach = 0.170 + 0.222 * smooth(0.04, 0.66, t);
        let angle = 2.94 - 1.30 * smooth(0.48, 1.12, t);
        let base = at - vec3(0.0, depth, sweep);
        for s in [-1.0, 1.0] {
            let mut prev = at + vec3(s * 0.035, 0.002, 0.0);
            let first = self.0.len();
            let mut radius = 0.018;
            const STEPS: usize = 24;
            for j in 1..=STEPS {
                let u = j as f32 / STEPS as f32;
                let a = angle * u;
                let p = at
                    + vec3(
                        s * (0.045 * (1.0 - u) + reach * a.sin()),
                        0.019 * a.sin() - 0.5 * depth * (1.0 - a.cos()),
                        -sweep * (u + 0.18 * (PI * u).sin()),
                    );
                let r = 0.018 + 0.004 * a.sin() - 0.005 * u;
                self.add(id, prev, p, [radius, r], 0.71);
                radius = r;
                prev = p;
            }
            // Each rib is a continuous arc. Join the tapered sections
            // flush so the shaft does not swell at each sample.
            for arc in &mut self.0[first..] {
                arc.flush = true;
                arc.soft = -arc.soft;
            }
            if t <= 0.5 {
                self.add(id, prev, base, [0.013, 0.012], 1.0);
            }
        }
        if t <= 0.5 {
            let along = vec3(0., 0.013 * (1.0 - t).powi(2), 0.025);
            self.add(id, base - along, base + along, [0.023, 0.024], 1.68);
            if t == 0.0 {
                self.add(
                    id,
                    base,
                    base + vec3(0., 0.063, 0.141),
                    [0.025, 0.018],
                    1.17,
                );
            }
        }
    }

    // J. Anat. doi:10.1111/joa.70135, Table 1, extant H. amphibius
    // row only. Apply minimum shaft diameter / maximum length to
    // estimated dry lengths, keeping the walker's articular centres.
    // These intervals are not the maxima of isolated bones. See
    // figs 5–7, 10–11 (including right humerus MNHN-1917-249).
    fn limb(&mut self, plan: &Plan, leg: crate::Leg) {
        let upper = plan.bones[leg.upper];
        let lower = plan.bones[leg.lower];
        let side = upper.head.x.signum();
        let out = Vec3::X * side;
        let along = (upper.tail - upper.head).normalize();
        let front = vec3(0., along.z, -along.y).normalize();
        let (r, d) = if leg.front {
            let radius = 0.294;
            (0.5 * 0.15 * 1.29 * radius, 0.5 * 0.18 * radius)
        } else {
            let tibia = 0.358;
            (0.5 * 0.13 * 1.38 * tibia, 0.5 * 0.17 * tibia)
        };
        let a = upper.head;
        let b = upper.tail;
        let c = lower.tail;
        let neck = a + along * 0.05 + out * if leg.front { 0.011 } else { 0.048 };
        let waist = a.lerp(b, 0.56) + out * 0.023 + front * 0.026;
        let end = b - along * 0.066;
        self.add(leg.upper, a, neck, [0.052, 0.043], 1.);
        self.add(leg.upper, neck, waist, [0.050, r], 1.);
        self.add(leg.upper, waist, end, [r, 0.045], 1.);
        for s in [-1.0, 1.0] {
            let knuckle = b + out * s * 0.036 - along * 0.021;
            self.add(leg.upper, end, knuckle, [0.037, 0.041], 0.89);
        }
        let down = (c - b).normalize();
        let crest = vec3(0., down.z, -down.y).normalize();
        let thin = b.lerp(c, 0.60) + crest * 0.012;
        let breadth = if leg.front { 1.26 } else { 1.60 };
        let ankle = c - down * if leg.front { 0.042 } else { 0.058 };
        self.add(leg.lower, b + 0.052 * down, thin, [0.041, d], breadth);
        self.add(leg.lower, thin, ankle, [d, 0.041], 1.0);
        if let Some(blade) = leg.blade {
            // Broad, bowed scapula with a strong ridge descending to
            // the glenoid (MNHN-1944-199). The whole plate slides.
            let top = plan.bones[blade].head;
            // Seat the glenoid on the humeral head without running the
            // blade through its centre. Cup depths are estimated.
            let socket = a + (top - a).normalize() * 0.080;
            for s in [-1., 1.] {
                let lip = socket + out * s * 0.034 + vec3(0., -0.016, s * 0.015);
                self.add(blade, socket, lip, [0.029, 0.021], 1.);
            }
            for i in -5..=5 {
                let t = i as f32 / 5.;
                let fossa = top + vec3(side * 0.043, -0.043 * t * t + 0.020 * t, 0.157 * t);
                let bow = fossa.lerp(a, 0.47) + out * 0.050;
                self.add(blade, fossa, bow, [0.026, 0.019], 0.48);
                self.add(blade, bow, socket, [0.019, 0.031], 0.62);
            }
            let ridge = top.lerp(a, 0.42) + out * 0.114;
            self.add(blade, top + out * 0.055, ridge, [0.020, 0.023], 1.6);
            self.add(blade, ridge, socket, [0.024, 0.028], 1.29);
            // Humeral greater tubercle, deltoid crest, fused radius
            // and ulna, with the olecranon reaching behind the elbow.
            let tubercle = a + front * 0.062 + out * 0.032;
            self.add(leg.upper, neck, tubercle, [0.045, 0.040], 0.84);
            self.add(leg.upper, tubercle, waist, [0.031, 0.018], 0.69);
            let elbow = b - down * 0.083 - crest * 0.082;
            let ulna = b - crest * 0.057;
            self.add(leg.lower, elbow, ulna, [0.030, 0.023], 0.87);
            self.add(leg.lower, ulna, b + down * 0.044, [0.022, 0.026], 1.);
            self.add(leg.lower, ulna, thin - crest * 0.036, [0.025, 0.015], 1.);
            self.add(leg.lower, thin - crest * 0.036, ankle, [0.015, 0.027], 1.);
        } else {
            self.hip(a, side);
            let trochanter = neck + out * 0.032 - along * 0.064;
            self.add(leg.upper, trochanter, neck, [0.034, 0.042], 1.);
            self.add(leg.upper, end, b + front * 0.036, [0.037, 0.034], 1.23);
            let knee = b + front * 0.078;
            self.add(leg.lower, knee, knee - along * 0.046, [0.023, 0.031], 1.2);
            // Tibial tuberosity, long crest, lateral fibula and calcaneus.
            let tubercle = b + crest * 0.052 + down * 0.057;
            self.add(leg.lower, b + down * 0.045, tubercle, [0.038, 0.025], 1.0);
            self.add(leg.lower, tubercle, b.lerp(c, 0.75), [0.026, 0.012], 0.69);
            let fibula = thin + out * 0.052 - crest * 0.024;
            self.add(
                leg.lower,
                b + out * 0.062 + down * 0.042,
                fibula,
                [0.018, 0.010],
                1.0,
            );
            self.add(leg.lower, fibula, ankle + out * 0.037, [0.010, 0.016], 1.);
            self.add(
                leg.cannon,
                c - Vec3::Y * 0.026,
                c + vec3(0., 0.078, -0.043),
                [0.029, 0.025],
                0.87,
            );
        }
        // Above the four distal rays, the wrist has a proximal row.
        // The hock instead has the broad grooved trochlea of the talus
        // next to the heel (ibid., figs 12–13). Placement is estimated
        // about the rolling joint, with both lips on the distal side.
        if leg.front {
            for i in -1..=1 {
                let at = c + out * (0.031 * i as f32) - Vec3::Y * 0.008;
                self.add(
                    leg.cannon,
                    at - Vec3::Z * 0.012,
                    at + Vec3::Z * 0.009,
                    [0.018, 0.016],
                    0.94,
                );
            }
        } else {
            for s in [-1., 1.] {
                let lip = c + out * (0.019 * s - 0.012) + Vec3::Z * 0.014;
                self.add(leg.cannon, lip, lip - Vec3::Y * 0.033, [0.023, 0.022], 0.78);
            }
        }
        for (toe, start, end, span) in rays(leg.front, side) {
            self.add(
                if toe { leg.foot } else { leg.cannon },
                start,
                end,
                span,
                1.,
            );
        }
    }

    fn hip(&mut self, socket: Vec3, side: f32) {
        use bone::PELVIS;
        let point = |x, y, z| socket + vec3(x * side, y, z);
        // Fan the ilium up to the sacrum, leaving the obturator
        // foramen between the ischial and pubic rami.
        let root = point(-0.087, 0.167, 0.040);
        for i in 0..=8 {
            let t = i as f32 / 8.;
            let edge = point(0.061 - 0.248 * t, 0.210 + 0.068 * t, 0.199 - 0.213 * t);
            self.add(PELVIS, root, edge, [0.041, 0.026], 1.);
        }
        // The acetabular rim wraps the ball, open on its lateral face.
        let floor = point(-0.072, 0., 0.);
        let lip = |angle: f32| point(-0.037, 0.062 * angle.cos(), 0.062 * angle.sin());
        for i in 0..12 {
            let a = TAU * i as f32 / 12.;
            self.add(PELVIS, floor, lip(a), [0.016, 0.023], 0.91);
        }
        self.add(PELVIS, root, lip(0.), [0.056, 0.033], 0.82);
        let seat = point(-0.066, 0.044, -0.286);
        let front = point(-0.24, -0.086, 0.020);
        let back = front + vec3(0.0, 0.030, -0.196);
        let ischium = point(-0.030, 0.052, -0.131);
        self.add(PELVIS, lip(-1.2), ischium, [0.030, 0.027], 0.90);
        self.add(PELVIS, ischium, seat, [0.027, 0.036], 0.90);
        self.add(
            PELVIS,
            seat,
            seat + vec3(0.023 * side, 0.051, -0.016),
            [0.035, 0.030],
            1.,
        );
        self.add(PELVIS, lip(2.6), front, [0.024, 0.019], 1.);
        self.add(PELVIS, front, back, [0.019, 0.023], 1.);
        self.add(PELVIS, back, seat, [0.022, 0.033], 1.);
    }
}

// Casting the entire thorax together with its legs welds the ribs to the
// sliding shoulder and elbow. Keep every triangle on one rigid transform.
pub(crate) fn skeleton(plan: &Plan, cell: f32) -> Body {
    // Its bones are in metres of a grown hippo, so one of another size is cast at
    // that size first.
    let size = plan.hip / Plan::hippo(plan.seed).hip;
    if (size - 1.0).abs() > 1e-3 {
        let mut grown = plan.clone();
        grown.scale(1.0 / size);
        let mut body = skeleton(&grown, cell / size);
        body.scale(size);
        return body;
    }
    let mut bones = postcranial(plan);
    for (a, b, [ra, rb], wide) in skull() {
        bones.push(Flesh {
            bone: bone::HEAD,
            a,
            b,
            ra,
            rb,
            wide,
            soft: 0.006 * plan.hip,
            flush: false,
        });
    }
    let mut body = Body::default();
    body.rest = plan.bones.iter().map(|b| b.head).collect();
    for id in 0..body.rest.len() {
        let part: Vec<_> = bones
            .iter()
            .copied()
            .filter(|piece| piece.bone == id)
            .collect();
        if part.is_empty() {
            continue;
        }
        let mesh = crate::skeleton::cast(&part, cell, plan.hip, plan.seed, Vec::new());
        let base = body.vertices.len() as u32;
        body.vertices.extend(mesh.vertices);
        body.indices
            .extend(mesh.indices.into_iter().map(|i| i + base));
    }
    body
}

#[test]
fn a_small_hippo_has_the_same_bones() {
    let mut plan = Plan::hippo(3);
    let grown = plan.skeleton(0.03);
    plan.scale(0.3);
    let small = plan.skeleton(0.009);
    let size = |b: &Body| {
        let (low, high) = b.vertices.iter().fold((Vec3::MAX, Vec3::MIN), |a, v| (a.0.min(v.pos), a.1.max(v.pos)));
        high - low
    };
    assert!((size(&small) / 0.3).distance(size(&grown)) < 0.02);
}

#[test]
fn hippo_skeleton_keeps_ribs_and_moving_limbs_separate() {
    let plan = Plan::hippo(3);
    let bones = plan.skeleton(0.014);
    let mut seen = vec![false; plan.bones.len()];
    for face in bones.indices.chunks_exact(3) {
        let id = bones.vertices[face[0] as usize].bones[0];
        seen[id as usize] = true;
        for &i in face {
            let v = &bones.vertices[i as usize];
            assert!(v.pos.is_finite() && v.normal.is_finite());
            assert_eq!(
                v.bones[0], id,
                "a cast spans two independently moving joints"
            );
            assert_eq!(v.weights[0], 1.0);
        }
    }
    for (id, b) in plan.bones.iter().enumerate() {
        assert_eq!(bones.rest[id], b.head);
        if !matches!(id, bone::EAR_L | bone::EAR_R) {
            assert!(seen[id], "missing skeleton at joint {id}");
        }
    }
}
