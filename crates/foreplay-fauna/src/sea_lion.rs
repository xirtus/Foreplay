//! A California sea lion, for the game and for its portrait: grown as one skin
//! from round forms, its face measured on a photograph (iNaturalist, CC0). In
//! the plan it looks along +x and its left is -z; metres.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::garibaldi::along;
use crate::lids::Eyeball;
use crate::shape::{both, cut, egg, join, limb, luck as chance, nets, noise, slope};
use crate::swim::{Stroke, Swimmer};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

pub const EYE_AT: Vec3 = vec3(0.0600, 0.0060, 0.0620);
pub const BALL: f32 = 0.0250;
const EAR: [Vec3; 2] = [vec3(-0.070, -0.004, 0.0880), vec3(-0.118, -0.022, 0.1020)];

#[must_use]
pub fn look() -> Vec3 {
    vec3(0.56, 0.12, 0.82).normalize()
}

/// Height of the line of the mouth.
#[must_use]
pub fn lips(x: f32) -> f32 {
    -0.0700 - 0.0130 * smooth(0.18, 0.10, x) + 0.0060 * smooth(0.10, 0.065, x)
}

/// Distance to its head; it looks along +x, its middle a little behind the eyes.
#[must_use]
pub fn head(q: Vec3) -> f32 {
    let m = both(q);
    let mut d = egg(q - vec3(-0.028, -0.006, 0.0), vec3(0.122, 0.098, 0.094));
    d = join(
        d,
        egg(m - vec3(0.030, -0.052, 0.034), vec3(0.092, 0.060, 0.056)),
        0.045,
    );
    d = join(
        d,
        limb(
            q,
            vec3(0.050, -0.020, 0.0),
            vec3(0.150, -0.0440, 0.0),
            0.056,
            0.0335,
        ),
        0.040,
    );
    // The pads that carry the whiskers, and the narrow chin.
    d = join(
        d,
        egg(
            m - vec3(0.1440, -0.0540, 0.0200),
            vec3(0.0400, 0.0250, 0.0265),
        ),
        0.016,
    );
    d = join(
        d,
        egg(q - vec3(0.1150, -0.0870, 0.0), vec3(0.0560, 0.0170, 0.0270)),
        0.014,
    );
    // Brow over the eye.
    d = join(
        d,
        egg(m - vec3(0.046, 0.034, 0.054), vec3(0.036, 0.016, 0.022)),
        0.020,
    );
    // The mouth is cut, never drawn.
    let gap = ((q.y - lips(q.x)).abs() - 0.0009).max(0.066 - q.x);
    d = cut(d, gap.max(-d - 0.0100), 0.0040);
    let groove = (m.z - 0.0008).max(0.176 - q.x).max(q.y + 0.052);
    d = cut(d, groove.max(-d - 0.0040), 0.0030);
    // Lids round the ball, open in an almond.
    let e = m - EYE_AT;
    let look = look();
    d = join(d, e.length() - (BALL + 0.0045), 0.022);
    let side = look.cross(Vec3::Y).normalize();
    let up = side.cross(look);
    let s = e.dot(side) / 0.0220;
    let slit = vec2(s, (e.dot(up) + 0.0010 + 0.0030 * s * s) / 0.0138);
    let hole = ((slit.length() - 1.0) * 0.0135).max(-e.dot(look));
    d = cut(d, hole, 0.0040);
    d = d.max(BALL + 0.0003 - e.length());
    // Nose and its two slanted slits.
    let n = m - vec3(0.1800, -0.0400, 0.0);
    d = join(d, egg(n, vec3(0.0155, 0.0165, 0.0200)), 0.008);
    let hole = limb(
        n,
        vec3(0.0150, -0.0050, 0.0050),
        vec3(0.0075, 0.0080, 0.0150),
        0.0036,
        0.0022,
    );
    d = cut(d, hole, 0.0024);
    // The small rolled ear.
    let ear = limb(m, EAR[0], EAR[1], 0.0098, 0.0036);
    let slot = limb(
        m,
        EAR[0].lerp(EAR[1], 0.42) + vec3(0.0, -0.0058, 0.0045),
        EAR[1] + vec3(0.0, -0.0030, 0.0020),
        0.0030,
        0.0016,
    );
    join(d, cut(ear, slot, 0.0018), 0.011)
}

/// The colour of its face over the coat's `c`, `q` from the middle of the head.
#[must_use]
pub fn face_dye(q: Vec3, mut c: Vec3) -> Vec3 {
    let m = both(q);
    let muzzle = smooth(0.075, 0.15, q.x);
    c = c.lerp(vec3(0.060, 0.041, 0.027), 0.6 * muzzle);
    let ring = smooth(0.048, 0.030, (m - EYE_AT).length());
    c = c.lerp(vec3(0.013, 0.010, 0.009), ring);
    c
}

/// How bare its skin is there: round the eyes, on the nose, along the lips.
#[must_use]
pub fn bare(q: Vec3) -> f32 {
    let m = both(q);
    let e = (m - EYE_AT).length() - BALL;
    let nose = (m - vec3(0.186, -0.040, 0.0)).length();
    let mouth = (q.y - lips(q.x)).abs();
    smooth(0.0085, 0.0050, e)
        .max(smooth(0.0240, 0.0200, nose))
        .max(smooth(0.0050, 0.0025, mouth) * smooth(0.055, 0.065, q.x))
}

/// A flipper's outline and thickness at one place.
#[derive(Clone, Copy, Debug)]
pub struct Foil {
    /// The middle across it, and half its width.
    pub mid: f32,
    pub half: f32,
    /// Where it ends, in its length.
    pub end: f32,
    /// Half its thickness.
    pub thick: f32,
}

/// Of a hind or a fore flipper, `t` along it and `y` metres across, towards
/// its front edge.
#[must_use]
pub fn foil(hind: bool, t: f32, y: f32) -> Foil {
    let u = t.clamp(0.0, 1.0);
    let (mid, half, end, thick) = if hind {
        let half = 0.040 + 0.040 * smooth(0.0, 0.85, u);
        let toe = (y / half * 2.4).clamp(-2.4, 2.4);
        // Long flaps of skin past five toes, the outer ones longest.
        let lobe = 0.055 * (toe * PI).cos().abs().powf(0.6) + 0.012 * toe * toe;
        (0.0, half, 0.90 + lobe, 0.0165 - 0.0115 * u.powf(0.7))
    } else {
        let half = 0.060 + 0.022 * smooth(0.0, 0.35, u) - 0.058 * smooth(0.35, 1.02, u);
        let edge = 0.010 * (u * 21.0).sin() * smooth(0.45, 0.8, u);
        (
            -0.055 * u * u + edge * 0.3,
            half,
            1.0,
            0.0220 - 0.0165 * u.powf(0.8),
        )
    };
    let v = ((y - mid) / half).clamp(-1.0, 1.0);
    // Thick in front, thin behind; bones show through.
    let bones = (v * 2.5 * PI + 0.4).cos().max(0.0) * 0.0030 * smooth(0.02, 0.25, u);
    let foil = if hind {
        (1.0 - v * v).max(0.0).sqrt() * thick
    } else {
        thick * (0.42 + 0.58 * smooth(-0.6, 0.75, v)) * (1.0 - v.abs().powi(5)).max(0.0).sqrt()
    };
    let foil = foil + bones * (1.0 - v * v).max(0.0);
    Foil {
        mid,
        half,
        end,
        thick: foil,
    }
}

/// Long pale bristles in rows on each pad, and two over each eye.
pub fn whiskers(mut luck: impl FnMut() -> f32, mut put: impl FnMut([Vec3; 3], f32)) {
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        for row in 0..5 {
            for k in 0..7 {
                let (r, t) = (row as f32 / 4.0, k as f32 / 6.0);
                let mut q = vec3(
                    0.174 - 0.050 * t + 0.002 * (row % 2) as f32,
                    -0.046 - 0.020 * r - 0.004 * t,
                    0.024 + 0.022 * t,
                );
                for _ in 0..12 {
                    q -= slope(&head, q, 0.0006) * head(q);
                }
                let n = slope(&head, q, 0.0010);
                let own = vec3(luck(), luck(), luck()) - 0.5;
                let way = vec3(0.15 - 0.85 * t, -0.05 - 0.75 * r, 0.6) + n * 0.5 + own * 0.25;
                let way = way.normalize();
                let long = (0.030 + 0.105 * t.powf(0.8) * (1.0 - 0.35 * r)) * (0.8 + 0.4 * luck());
                let end = q + way * long * 0.92 + Vec3::NEG_Y * long * 0.32;
                let pts = [q - n * 0.001, q + way * long * 0.55, end];
                put(pts.map(|p| p * side), 0.000_40 + 0.000_30 * t);
            }
        }
    }
}

/// Its long body stretched out for swimming, back from the head: half its
/// height and half its width.
const HIGH: [[f32; 2]; 10] = [
    [-1.33, 0.034],
    [-1.25, 0.050],
    [-1.12, 0.080],
    [-0.98, 0.112],
    [-0.80, 0.146],
    [-0.62, 0.168],
    [-0.45, 0.166],
    [-0.29, 0.140],
    [-0.15, 0.114],
    [-0.03, 0.098],
];
const WIDE: [[f32; 2]; 10] = [
    [-1.33, 0.042],
    [-1.25, 0.064],
    [-1.12, 0.098],
    [-0.98, 0.130],
    [-0.80, 0.162],
    [-0.62, 0.182],
    [-0.45, 0.174],
    [-0.29, 0.140],
    [-0.15, 0.110],
    [-0.03, 0.092],
];

/// A flipper of its left side in the open water; the right one mirrors it.
#[derive(Clone, Copy, Debug)]
struct Oar {
    root: Vec3,
    /// Along it, towards its front edge, and up.
    way: Vec3,
    lead: Vec3,
    up: Vec3,
    long: f32,
    hind: bool,
}

/// Fore and hind, in a plan whose left is +z here.
fn oars() -> [Oar; 2] {
    let one = |root: Vec3, way: Vec3, up: Vec3, long: f32, hind: bool| {
        let way = way.normalize();
        let up = (up - way * up.dot(way)).normalize();
        let lead = up.cross(way);
        let lead = if lead.x + 0.2 * lead.z > 0.0 {
            lead
        } else {
            -lead
        };
        Oar {
            root,
            way,
            lead,
            up,
            long,
            hind,
        }
    };
    [
        one(
            vec3(-0.485, -0.075, 0.158),
            vec3(-0.50, -0.14, 0.85),
            Vec3::Y,
            0.440,
            false,
        ),
        one(
            vec3(-1.285, 0.0, 0.040),
            vec3(-0.97, 0.0, 0.20),
            vec3(0.0, 0.88, -0.47),
            0.330,
            true,
        ),
    ]
}

impl Oar {
    fn local(&self, m: Vec3) -> Vec3 {
        let d = m - self.root;
        vec3(d.dot(self.way), d.dot(self.lead), d.dot(self.up))
    }
    fn far(&self, m: Vec3) -> f32 {
        let q = self.local(m);
        let f = foil(self.hind, q.x / self.long, q.y);
        let thick = f.thick.max(0.0040);
        let over = (q.y - f.mid).abs() - f.half;
        let out = vec3(
            over.max(0.0),
            (q.x - self.long * f.end).max(-q.x - 0.03).max(0.0),
            (q.z.abs() - thick).max(0.0),
        );
        0.72 * if out.length() > 0.0 {
            out.length()
        } else {
            (q.z.abs() - thick).max(over)
        }
    }
    /// The arm in its sleeve of skin.
    fn sleeve(&self, m: Vec3) -> f32 {
        let from = if self.hind {
            vec3(-1.16, 0.0, 0.040)
        } else {
            vec3(-0.44, -0.045, 0.080)
        };
        let to = self.root + self.way * 0.035;
        let r = if self.hind {
            [0.055, 0.030]
        } else {
            [0.085, 0.034]
        };
        limb(m, from, to, r[0], r[1])
    }
}

/// Half its height and half its width at `x`, stretched out.
#[must_use]
pub fn trunk(x: f32) -> [f32; 2] {
    let x = x.clamp(-1.33, -0.03);
    [along(&HIGH, x), along(&WIDE, x)]
}

/// A place in a fore or hind flipper on the +z side: `t` along it, `y` from
/// its middle to its front edge.
#[must_use]
pub fn blade(hind: bool, t: f32, y: f32) -> Vec3 {
    let o = oars()[usize::from(hind)];
    let f = foil(hind, t, 0.0);
    o.root + o.way * (t * o.long) + o.lead * (f.mid + f.half * y)
}

/// Distance to the skin of the swimming one, its flippers left out.
#[must_use]
pub fn far(p: Vec3) -> f32 {
    // Round everywhere across, and closed by a cap at both ends.
    let x = p.x.clamp(-1.33, -0.03);
    let [high, wide] = trunk(x);
    let mut d = egg(p - Vec3::X * x, vec3(high.min(wide), high, wide));
    if p.length() < 0.36 {
        d = join(d, head(p), 0.060);
    }
    let m = both(p);
    d = join(
        d,
        egg(m - vec3(-0.43, -0.035, 0.085), vec3(0.150, 0.095, 0.078)),
        0.060,
    );
    let [fore, hind] = oars();
    d = join(d, fore.sleeve(m), 0.055);
    d = join(d, hind.sleeve(m), 0.030);
    // The short tail between the flippers.
    let tail = limb(
        p,
        vec3(-1.29, 0.004, 0.0),
        vec3(-1.375, 0.0, 0.0),
        0.020,
        0.008,
    );
    join(d, tail, 0.020)
}

/// Its coat in the water: dark above, warm on the throat and below.
#[must_use]
pub fn dye(p: Vec3) -> Vec3 {
    let blot = noise(p * 6.0) + 0.5 * noise(p * 15.0);
    let mut c = vec3(0.046, 0.032, 0.022) * (1.0 + 0.22 * blot);
    let low = smooth(0.02, -0.13, p.y + 0.02 * blot) * smooth(-1.2, -0.85, p.x);
    c = c.lerp(
        vec3(0.115, 0.066, 0.033),
        0.75 * low * smooth(0.02, -0.12, p.x),
    );
    let [fore, hind] = oars();
    for o in [fore, hind] {
        let q = o.local(both(p));
        let on = smooth(-0.10, 0.05, q.x) * smooth(0.12, 0.06, q.z.abs());
        c = c.lerp(vec3(0.0165, 0.0145, 0.0135), on);
    }
    if p.length() < 0.30 {
        c = face_dye(p, c);
        c = c.lerp(vec3(0.0105, 0.0095, 0.0095), bare(p));
    }
    c
}

/// Where it bends: chest, back, loins, hips, then two in the neck and the head.
const SPINE: [f32; 4] = [-0.55, -0.78, -0.98, -1.16];
const NECK: [f32; 3] = [-0.36, -0.20, -0.07];
/// Shoulder, wrist and fingers, left and right.
const FORE: usize = 7;
/// Heel and toes, left and right.
const HIND: usize = 13;

/// From the plan into the space of a game: ahead is +z, left +x. In the plan
/// its left is -z.
fn set(p: Vec3) -> Vec3 {
    vec3(-p.z, p.y, p.x - SPINE[0])
}

fn bones() -> Vec<Vec3> {
    let mut all: Vec<Vec3> = SPINE
        .iter()
        .chain(&NECK)
        .map(|&x| vec3(x, 0.0, 0.0))
        .collect();
    for (o, at) in oars()
        .iter()
        .zip([&[-0.06, 0.13, 0.27][..], &[0.0, 0.14][..]])
    {
        for s in [-1.0f32, 1.0] {
            all.extend(at.iter().map(|t| (o.root + o.way * *t) * vec3(1.0, 1.0, s)));
        }
    }
    all.into_iter().map(set).collect()
}

fn on_body(p: Vec3) -> Held {
    // A bone moves what lies beyond it, and takes over round its own joint.
    let mut held = [0.0f32; 7];
    let mut left = 1.0;
    let [a, b, h] = NECK.map(|x| smooth(-0.075, 0.075, p.x - x));
    held[6] = h;
    held[5] = b * (1.0 - h);
    held[4] = a * (1.0 - b) * (1.0 - h);
    left -= held[4] + held[5] + held[6];
    let t = [1, 2, 3].map(|k| smooth(0.10, -0.10, p.x - SPINE[k]));
    held[3] = t[2] * left;
    held[2] = t[1] * (1.0 - t[2]) * left;
    held[1] = t[0] * (1.0 - t[1]) * (1.0 - t[2]) * left;
    held[0] = (1.0 - t[0]) * (1.0 - t[1]) * (1.0 - t[2]) * left;
    let mut all: Vec<(usize, f32)> = held.into_iter().enumerate().collect();
    let m = both(p);
    let right = usize::from(p.z > 0.0);
    let [fore, hind] = oars();
    for (o, bone) in [(fore, FORE + 3 * right), (hind, HIND + 2 * right)] {
        let on = smooth(0.045, 0.0, o.sleeve(m)) * smooth(-0.11, 0.03, o.local(m).x);
        for s in &mut all {
            s.1 *= 1.0 - on;
        }
        all.push((bone, on));
    }
    four(&mut all)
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

/// The body of one for a game, in metres, swimming: sleek and wet, so without
/// locks of fur.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let turned = |v: Vec3| vec3(-v.z, v.y, v.x);
    let mut skin = |low: Vec3,
                    high: Vec3,
                    cell: f32,
                    far: &(dyn Fn(Vec3) -> f32 + Sync),
                    held: &dyn Fn(Vec3) -> Held,
                    keep: &dyn Fn(Vec3) -> bool| {
        let skin = nets(low, high, cell, far);
        let first = c.body.vertices.len() as u32;
        for (&p, &n) in skin.p.iter().zip(&skin.n) {
            let (bones, weights) = held(p);
            let nose = if p.length() < 0.3 { bare(p) } else { 0.0 };
            c.body.vertices.push(Vertex {
                pos: set(p),
                normal: turned(n),
                colour: dye(p),
                rough: 0.34 - 0.12 * nose,
                hair: 0.0,
                grain: Vec3::NEG_Z,
                loose: 0.0,
                bones,
                weights,
            });
        }
        for t in &skin.tris {
            if t.iter().any(|&i| keep(skin.p[i])) {
                c.body.indices.extend(t.map(|i| first + i as u32));
            }
        }
    };
    // Its face fine, the rest coarser; both are the same skin.
    let edge = -0.115;
    skin(
        vec3(edge - 0.012, -0.24, -0.24),
        vec3(0.26, 0.20, 0.24),
        0.0050,
        &far,
        &on_body,
        &|p| p.x > edge - 0.006,
    );
    skin(
        vec3(-1.45, -0.32, -0.40),
        vec3(0.02, 0.28, 0.40),
        0.0125,
        &far,
        &on_body,
        &|p| p.x < edge,
    );
    for (n, o) in oars().into_iter().enumerate() {
        for (i, s) in [-1.0f32, 1.0].into_iter().enumerate() {
            let side = vec3(1.0, 1.0, s);
            let a = o.root * side;
            let b = (o.root + o.way * o.long) * side;
            let bone = if n == 0 { FORE + 3 * i } else { HIND + 2 * i };
            skin(
                a.min(b) - 0.10,
                a.max(b) + 0.10,
                0.0058,
                &|p| o.far(p * side),
                &|p| {
                    let t = o.local(p * side).x;
                    if o.hind {
                        let u = smooth(0.06, 0.22, t);
                        four(&mut [(bone, 1.0 - u), (bone + 1, u)])
                    } else {
                        let (u, v) = (smooth(0.05, 0.21, t), smooth(0.19, 0.35, t));
                        four(&mut [
                            (bone, 1.0 - u),
                            (bone + 1, u * (1.0 - v)),
                            (bone + 2, u * v),
                        ])
                    }
                },
                &|_| true,
            );
        }
    }
    let mut turn = 0.0f32;
    let luck = || {
        turn += 1.0;
        chance(turn * 0.37, 17.0)
    };
    let on_head = |_: usize| ([6, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    whiskers(luck, |line, thick| {
        let [a, b, e] = line.map(set);
        let side = (b - a).cross(vec3(0.2, 0.3, 1.0)).normalize_or(Vec3::X) * thick * 1.5;
        let grid: Vec<(Vec3, Vec3)> = (0..14)
            .map(|k| {
                let v = (k / 2) as f32 / 6.0;
                let p = a.lerp(b, v).lerp(b.lerp(e, v), v);
                let w = (1.0 - 0.88 * v) * if k % 2 == 0 { 1.0 } else { -1.0 };
                (p + side * w, vec3(0.62, 0.53, 0.40) * (0.72 + 0.28 * v))
            })
            .collect();
        c.sheet(1, 6, &grid, |_| Vec3::Y, [0.3, 0.0], on_head);
    });
    for s in [-1.0f32, 1.0] {
        let side = vec3(1.0, 1.0, s);
        let at = set(EYE_AT * side);
        let from = c.body.indices.len();
        let grid: Vec<(Vec3, Vec3)> = (0..21 * 13)
            .map(|k| {
                let (a, b) = ((k % 21) as f32 * TAU / 20.0, (k / 21) as f32 * PI / 12.0);
                let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                (at + n * BALL, vec3(0.010, 0.007, 0.005))
            })
            .collect();
        let out = |k: usize| (grid[k].0 - at).normalize_or(Vec3::Y);
        c.sheet(20, 12, &grid, out, [0.05, 0.0], on_head);
        let gaze = turned(look() * side);
        c.body.eyes.push(Eyeball {
            who: AnimalEye::SeaLion,
            bone: 6,
            at,
            gaze,
            up: (Vec3::Y - gaze * gaze.y).normalize(),
            radius: BALL,
            indices: from..c.body.indices.len(),
        });
    }
    c.body.rest = bones();
    c.body
}

/// One that flies through the water: a pull with both fore flippers, a long
/// glide, tight turns with its whole body.
#[derive(Clone, Debug)]
pub struct Glider {
    pub way: Swimmer,
    /// Where in a pull its flippers are.
    pull: f32,
    /// How much it pulls, and does not just steer.
    work: f32,
    nose: f32,
    was: f32,
}

impl Glider {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        let stroke = Stroke {
            fast: 4.5,
            slow: 1.3,
            rate: 1.0,
            sweep: 0.0,
            lag: 0.0,
            row: 0.0,
            turn: 2.4,
            rises: false,
        };
        Self {
            way: Swimmer::new(stroke, bones(), at, yaw, time),
            pull: time.fract(),
            work: 1.0,
            nose: 0.0,
            was: 0.0,
        }
    }

    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        self.way.step(dt, place, hurry);
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        let go = (self.way.speed / self.way.stroke.slow).clamp(0.0, 3.0);
        self.pull = (self.pull + dt * (0.32 + 0.24 * go)).fract();
        let work = smooth(0.15, 0.7, go);
        self.work += (work - self.work) * soft(2.0);
        let bend = (self.way.tilt - self.was) / dt.max(1e-4);
        self.was = self.way.tilt;
        self.nose += (bend.clamp(-1.5, 1.5) - self.nose) * soft(4.0);
    }

    /// Lift, sweep back and twist of the left fore flipper at `phase`.
    fn oar(phase: f32) -> Vec3 {
        // Held along the body; out and up; down hard; back to the belly.
        const KEYS: [(f32, Vec3); 6] = [
            (0.00, vec3(-0.42, 0.62, 0.10)),
            (0.16, vec3(0.20, 0.10, -0.25)),
            (0.27, vec3(0.62, -0.12, -0.10)),
            (0.42, vec3(-0.20, 0.10, 0.60)),
            (0.56, vec3(-0.82, 0.60, 0.45)),
            (1.00, vec3(-0.42, 0.62, 0.10)),
        ];
        let k = KEYS.iter().rposition(|k| k.0 <= phase).unwrap_or(0).min(4);
        let ((a, from), (b, to)) = (KEYS[k], KEYS[k + 1]);
        from.lerp(to, smooth(0.0, 1.0, (phase - a) / (b - a)))
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let Swimmer {
            at,
            yaw,
            tilt,
            bend,
            time,
            ref rest,
            ..
        } = self.way;
        // The body answers each pull with a slow wave.
        let wave = |late: f32| (self.pull * TAU - late).sin();
        let trunk = Quat::from_rotation_y(yaw)
            * Quat::from_rotation_x(-tilt + 0.05 * self.work * wave(2.2))
            * Quat::from_rotation_z((-0.42 * bend).clamp(-1.1, 1.1) + 0.05 * (time * 0.7).sin());
        let at = at + Vec3::Y * 0.02 * self.work * wave(1.0);
        let mut joints = vec![(trunk, at)];
        let hang = |joints: &[(Quat, Vec3)], from: usize, bone: usize, turn: Quat| {
            let (up, start): (Quat, Vec3) = joints[from];
            (
                (up * turn).normalize(),
                start + up * (rest[bone] - rest[from]),
            )
        };
        let turn = |up: f32, side: f32| Quat::from_rotation_y(side) * Quat::from_rotation_x(up);
        for k in 1..4 {
            // Rear parts lag behind in a turn and in a dive.
            let up = 0.055 * self.work * wave(2.2 + 0.8 * k as f32) + 0.10 * self.nose;
            joints.push(hang(&joints, k - 1, k, turn(up, -0.13 * bend)));
        }
        for k in 0..3 {
            let from = if k == 0 { 0 } else { 3 + k };
            let look = 0.06 * (time * 0.9 + 0.8 * k as f32).sin();
            let up = -0.13 * self.nose - 0.025 * self.work * wave(1.2) - 0.02;
            joints.push(hang(&joints, from, 4 + k, turn(up, 0.16 * bend + look)));
        }
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let key = Self::oar(self.pull);
            // At rest they are spread and steer.
            let still = vec3(-0.08 + 0.06 * (time * 1.3).sin(), 0.12, 0.0);
            let own = still.lerp(key, self.work) + vec3(-0.12 * bend * s, 0.0, 0.10 * bend * s);
            let after = still.lerp(Self::oar((self.pull - 0.07).rem_euclid(1.0)), self.work);
            let k = FORE + 3 * i;
            let up = Quat::from_rotation_z(s * own.x)
                * Quat::from_rotation_y(s * own.y)
                * Quat::from_axis_angle(vec3(s * 0.85, -0.14, -0.50).normalize(), s * own.z);
            joints.push(hang(&joints, 0, k, up));
            // The blade bends after the arm.
            let late = (after.x - key.x * self.work - still.x * (1.0 - self.work)) * 0.55;
            for j in 1..3 {
                let bend = Quat::from_rotation_z(s * late);
                joints.push(hang(&joints, k + j - 1, k + j, bend));
            }
        }
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let k = HIND + 2 * i;
            let up = 0.10 * self.work * wave(5.0) + 0.16 * self.nose;
            let steer = -0.16 * bend + s * 0.05 * (time * 0.8).sin();
            joints.push(hang(&joints, 3, k, turn(up, steer)));
            let up = 0.12 * self.work * wave(5.8) + 0.10 * self.nose;
            joints.push(hang(&joints, k, k + 1, turn(up, 0.6 * steer)));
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
    fn it_swims_to_its_places() {
        let mut one = Glider::new(vec3(1.0, 0.0, 1.0), 2.0, 0.3);
        for place in [vec3(9.0, 1.0, 0.0), vec3(-6.0, -2.0, -8.0)] {
            let mut near = f32::MAX;
            for i in 0..60 * 40 {
                let was = one.pose().joints;
                one.step(1.0 / 60.0, place, i < 600);
                for (a, b) in was.iter().zip(one.pose().joints) {
                    assert!(b.1.is_finite() && a.1.distance(b.1) < 0.22, "it jumped");
                }
                near = near.min(one.way.at.distance(place));
            }
            assert!(near < 1.0, "{near} m from its place");
        }
    }

    #[test]
    fn its_body_is_whole() {
        let body = grow();
        crate::swim::look_over(&body, &Glider::new(Vec3::ZERO, 0.0, 0.0).pose(), 1.84);
        assert_eq!(body.eyes.len(), 2);
    }
}
