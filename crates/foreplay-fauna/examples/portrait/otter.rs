//! A sea otter asleep on its back in the kelp: grown as one skin from round
//! forms, then given its two coats of hair, wet on the body and dry on the
//! head. Shapes follow measured photographs (all CC0; see the study notes).

use super::hummingbird_inside::{self as inside, BONE, SOFT};
use super::otter_inside;
use super::trace::{Corner, Matter, Rng, Tri};
use super::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{EyeRecipe, IrisMaps};
use std::f32::consts::{PI, TAU};

const HAIR: u16 = 1;
const HIDE: u16 = 2;
const WATER: u16 = 3;
const KELP: u16 = 4;
const CLAW: u16 = 5;
pub const WHISKER: u16 = 6;
const EYE: u16 = 7;

fn hash(p: Vec3) -> f32 {
    let q = (p * vec3(0.1031, 0.1030, 0.0973)).fract_gl();
    let q = q + q.dot(vec3(q.y, q.z, q.x) + 33.33);
    ((q.x + q.y) * q.z).rem_euclid(1.0)
}

pub fn noise(p: Vec3) -> f32 {
    let (i, f) = (p.floor(), p.fract_gl());
    let w = f * f * (3.0 - 2.0 * f);
    let mut sum = 0.0;
    for k in 0..8 {
        let o = vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
        let part = o * w + (1.0 - o) * (1.0 - w);
        sum += hash(i + o) * part.x * part.y * part.z;
    }
    2.0 * sum - 1.0
}

pub fn flow(p: Vec3) -> Vec3 {
    vec3(noise(p), noise(p + 37.0), noise(p - 59.0))
}

/// Soft union of two distances.
pub fn join(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// `a` without `b`.
pub fn cut(a: f32, b: f32, k: f32) -> f32 {
    -join(-a, b, k)
}

pub fn egg(p: Vec3, r: Vec3) -> f32 {
    let (a, b) = ((p / r).length(), (p / (r * r)).length());
    if b < 1e-6 {
        return -r.min_element();
    }
    a * (a - 1.0) / b
}

/// A round limb from `a` to `b`, `ra` and `rb` thick.
pub fn limb(p: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> f32 {
    let (d, q) = (b - a, p - a);
    let t = (q.dot(d) / d.length_squared()).clamp(0.0, 1.0);
    (q - d * t).length() - (ra + (rb - ra) * t)
}

/// The same on both sides.
pub fn both(p: Vec3) -> Vec3 {
    vec3(p.x, p.y, p.z.abs())
}

/// Where the head is and how it is turned. In its own frame it looks along X,
/// its crown is at Y and its left at Z; the nose is 0.1 from the middle.
pub struct Head {
    pub at: Vec3,
    pub turn: Quat,
}

pub const EYE_AT: Vec3 = vec3(0.0378, 0.0170, 0.0418);
const BALL: f32 = 0.0098;
const NOSE: Vec3 = vec3(0.0905, 0.0045, 0.0);
const EAR: Vec3 = vec3(-0.043, -0.004, 0.0745);

impl Head {
    fn new() -> Self {
        Self {
            at: vec3(0.098, 0.062, 0.0),
            turn: Quat::from_rotation_y(-0.80)
                * Quat::from_rotation_z(0.17)
                * Quat::from_rotation_x(-0.10),
        }
    }
    fn local(&self, p: Vec3) -> Vec3 {
        self.turn.inverse() * (p - self.at)
    }
    pub fn world(&self, q: Vec3) -> Vec3 {
        self.at + self.turn * q
    }
    /// Where an eye looks, in its own frame.
    fn look() -> Vec3 {
        vec3(0.70, 0.16, 0.70).normalize()
    }
    /// How far below the line of the mouth, at the skin.
    fn lips(q: Vec3) -> f32 {
        let s = q.z.abs();
        q.y + 0.0315 + 0.0100 * smooth(0.0, 0.014, s) - 0.0030 * smooth(0.016, 0.034, s)
    }
    fn far(q: Vec3) -> f32 {
        let m = both(q);
        // Skull, with a flat brow and wide low cheeks.
        let mut d = egg(q - vec3(-0.026, 0.002, 0.0), vec3(0.078, 0.057, 0.068));
        d = join(
            d,
            egg(m - vec3(-0.002, -0.022, 0.034), vec3(0.052, 0.042, 0.039)),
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
                m - vec3(0.0600, -0.0180, 0.0225),
                vec3(0.0325, 0.0250, 0.0270),
            ),
            0.012,
        );
        d = join(
            d,
            egg(q - vec3(0.0500, -0.0430, 0.0), vec3(0.0270, 0.0155, 0.0230)),
            0.010,
        );
        // The groove from nose to lip, and the mouth: cut, never drawn.
        let groove = vec2(m.z, 0.0).length() - 0.0007;
        let there =
            smooth(0.070, 0.078, q.x) * smooth(-0.036, -0.030, q.y) * smooth(-0.004, -0.010, q.y);
        d = cut(d, groove.max(-d - 0.0040 * there), 0.0022);
        let gap = (Self::lips(q).abs() - 0.0009).max(0.036 - q.x);
        d = cut(d, gap.max(-d - 0.0075), 0.0024);
        // Sockets, then lids round the ball, open in an almond.
        let e = m - EYE_AT;
        let look = Self::look();
        d = join(d, e.length() - (BALL + 0.0022), 0.010);
        let side = look.cross(Vec3::Y).normalize();
        let up = side.cross(look);
        let slit = vec2(
            e.dot(side) / 0.0092,
            (e.dot(up) - 0.0004 + 0.0012 * (e.dot(side) / 0.009).powi(2)) / 0.0064,
        );
        let hole = ((slit.length() - 1.0) * 0.0060).max(-e.dot(look));
        d = cut(d, hole, 0.0016);
        d = d.max(BALL + 0.0002 - e.length());
        // The nose: a round diamond, widest at the nostrils.
        let n = m - NOSE;
        let wide = 0.0190 * smooth(-0.0215, -0.001, n.y) * (1.0 - 0.45 * smooth(0.002, 0.016, n.y));
        let pad = egg(n + vec3(0.0065, 0.0, 0.0), vec3(0.0150, 0.0185, 0.0205));
        let pad = pad.max((n.z - wide) * 0.8);
        d = join(d, pad, 0.0030);
        // Nostrils: commas, open to the side.
        let hole = limb(
            n,
            vec3(0.0085, -0.0020, 0.0062),
            vec3(0.0035, 0.0012, 0.0135),
            0.0031,
            0.0018,
        );
        d = cut(d, hole, 0.0016);
        // Ears: small, rolled, low.
        let e = Quat::from_rotation_y(0.35) * (m - EAR);
        let shell = egg(e, vec3(0.0075, 0.0125, 0.0115));
        let shell = cut(
            shell,
            egg(
                e - vec3(0.0050, -0.0015, 0.0035),
                vec3(0.0062, 0.0098, 0.0090),
            ),
            0.0015,
        );
        join(d, shell, 0.005)
    }
}

/// Bones of the limbs it folds over itself: shoulder, elbow, wrist, tips.
pub const ARM: [Vec3; 4] = [
    vec3(0.225, 0.010, 0.088),
    vec3(0.352, 0.056, 0.122),
    vec3(0.306, 0.106, 0.046),
    vec3(0.277, 0.121, 0.017),
];

/// Hip, heel, and the way the paddle points: its left one stretched away,
/// the right one folded over the belly.
pub fn leg(left: bool) -> ([Vec3; 2], [Vec3; 3]) {
    if left {
        let heel = vec3(0.690, 0.076, 0.105);
        let way = vec3(0.86, 0.42, 0.12).normalize();
        let wide = vec3(-0.30, 0.76, -0.57);
        ([vec3(0.615, 0.030, 0.085), heel], frame(heel, way, wide))
    } else {
        let heel = vec3(0.650, 0.100, -0.092);
        let way = vec3(-0.44, 0.86, 0.10).normalize();
        let wide = vec3(0.70, 0.40, 0.60);
        ([vec3(0.615, 0.030, -0.085), heel], frame(heel, way, wide))
    }
}

fn frame(heel: Vec3, way: Vec3, wide: Vec3) -> [Vec3; 3] {
    let wide = (wide - way * wide.dot(way)).normalize();
    [heel, way, wide]
}

/// Toe k of a paddle in its own flat frame: root, joint, tip. The fifth, on
/// the outside, is the longest.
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
        toes = join(toes, limb(q, a, b, 0.0098, 0.0082), 0.003);
        toes = join(toes, limb(q, b, c, 0.0084, 0.0066), 0.003);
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
        let edge = at.length() - end.length() * (0.955 - 0.10 * (across * PI).sin());
        let fold = 0.0012 * (across * 19.0 + at.x * 30.0).sin();
        web = web.min((-low).max(-high).max(edge).max((q.z - fold).abs() - 0.0019));
    }
    (join(d, web * 0.8, 0.0055), smooth(0.0, 0.004, toes))
}

/// Trunk, tail and limbs; the head apart.
fn trunk(p: Vec3) -> f32 {
    // Where the middle runs, and how thick it is: x, height, half height,
    // half width.
    const BODY: [[f32; 4]; 9] = [
        [0.020, -0.050, 0.062, 0.070],
        [0.110, -0.062, 0.082, 0.098],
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
    d = join(d, limb(m, ARM[1], ARM[2], 0.034, 0.0225), 0.010);
    d = join(d, paw(m), 0.010);
    for left in [true, false] {
        let ([hip, heel], f) = leg(left);
        d = join(d, limb(p, hip, heel, 0.062, 0.025), 0.028);
        d = join(d, paddle(p, f).0, 0.010);
    }
    d
}

/// A forepaw: a round mitten, its toes hardly apart.
fn paw(m: Vec3) -> f32 {
    let (a, b) = (ARM[2], ARM[3]);
    let way = (b - a).normalize();
    let mut d = limb(m, a, a + way * 0.020, 0.0215, 0.0235);
    for k in 0..5 {
        let [root, tip] = finger(k);
        d = join(d, limb(m, root, tip, 0.0078, 0.0064), 0.0024);
    }
    d
}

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

pub struct Skin {
    pub p: Vec<Vec3>,
    pub n: Vec<Vec3>,
    pub tris: Vec<[usize; 3]>,
}

/// The surface where `far` is zero, by surface nets.
pub fn nets(low: Vec3, high: Vec3, cell: f32, far: &(dyn Fn(Vec3) -> f32 + Sync)) -> Skin {
    let size = ((high - low) / cell).ceil();
    let (nx, ny, nz) = (
        size.x as usize + 1,
        size.y as usize + 1,
        size.z as usize + 1,
    );
    let mut field = vec![0.0f32; nx * ny * nz];
    // Coarse first: far from the skin nothing need be asked twice.
    std::thread::scope(|s| {
        for (part, slab) in field.chunks_mut(nx * ny * nz.div_ceil(8)).enumerate() {
            let first = part * nz.div_ceil(8);
            s.spawn(move || {
                for (i, row) in slab.chunks_mut(nx).enumerate() {
                    let (y, z) = (i % ny, first + i / ny);
                    let mut x = 0;
                    while x < nx {
                        let d = far(low + vec3(x as f32, y as f32, z as f32) * cell);
                        let skip = ((d.abs() * 0.5 / cell) as usize).clamp(1, 12).min(nx - x);
                        row[x..x + skip].fill(d);
                        x += skip;
                    }
                }
            });
        }
    });
    let id = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut skin = Skin {
        p: Vec::new(),
        n: Vec::new(),
        tris: Vec::new(),
    };
    let mut own = vec![u32::MAX; field.len()];
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let at = |k: usize| field[id(x + (k & 1), y + (k >> 1 & 1), z + (k >> 2))];
                let inside = (0..8).filter(|&k| at(k) < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut sum, mut many) = (Vec3::ZERO, 0.0);
                for a in 0..8usize {
                    for axis in [1, 2, 4] {
                        let b = a | axis;
                        if b == a || (at(a) < 0.0) == (at(b) < 0.0) {
                            continue;
                        }
                        let spot =
                            |k: usize| vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
                        sum += spot(a).lerp(spot(b), at(a) / (at(a) - at(b)));
                        many += 1.0;
                    }
                }
                own[id(x, y, z)] = skin.p.len() as u32;
                skin.p
                    .push(low + (vec3(x as f32, y as f32, z as f32) + sum / many) * cell);
            }
        }
    }
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let here = field[id(x, y, z)] < 0.0;
                let mut quad = |other: bool, ids: [usize; 4]| {
                    if here == other {
                        return;
                    }
                    let q = ids.map(|i| own[i] as usize);
                    let q = if here { q } else { [q[0], q[3], q[2], q[1]] };
                    skin.tris.push([q[0], q[1], q[2]]);
                    skin.tris.push([q[0], q[2], q[3]]);
                };
                quad(
                    field[id(x + 1, y, z)] < 0.0,
                    [
                        id(x, y - 1, z - 1),
                        id(x, y, z - 1),
                        id(x, y, z),
                        id(x, y - 1, z),
                    ],
                );
                quad(
                    field[id(x, y + 1, z)] < 0.0,
                    [
                        id(x - 1, y, z - 1),
                        id(x - 1, y, z),
                        id(x, y, z),
                        id(x, y, z - 1),
                    ],
                );
                quad(
                    field[id(x, y, z + 1)] < 0.0,
                    [
                        id(x - 1, y - 1, z),
                        id(x, y - 1, z),
                        id(x, y, z),
                        id(x - 1, y, z),
                    ],
                );
            }
        }
    }
    let e = cell * 0.6;
    skin.n = skin.p.iter().map(|&p| slope(far, p, e)).collect();
    skin
}

pub fn slope(far: &(dyn Fn(Vec3) -> f32 + Sync), p: Vec3, e: f32) -> Vec3 {
    let d = |v: Vec3| far(p + v * e) - far(p - v * e);
    vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(Vec3::Y)
}

/// How the coat is at one place.
#[derive(Clone, Copy)]
struct Coat {
    colour: Vec3,
    /// Of the skin under it.
    skin: Vec3,
    long: f32,
    lie: Vec3,
    /// 1 where water has drawn it into points.
    wet: f32,
    /// Size of a lock.
    lock: f32,
}

const DARK: Vec3 = vec3(0.034, 0.021, 0.0145);
const STRAW: Vec3 = vec3(0.43, 0.305, 0.195);
const BLACK: Vec3 = vec3(0.021, 0.018, 0.018);

fn head_coat(head: &Head, p: Vec3) -> Coat {
    let q = head.local(p);
    let m = both(q);
    let blot = noise(q * 42.0) + 0.7 * noise(q * vec3(60.0, 140.0, 140.0));
    let back = smooth(0.0, -0.090, q.x + 0.35 * q.y);
    // Pale on the face, browner on the crown, dark where the water holds it.
    let mut colour = STRAW * (1.0 + 0.16 * blot);
    colour = colour.lerp(vec3(0.17, 0.105, 0.062), 0.80 * back);
    let bridge = smooth(0.020, 0.006, m.z) * smooth(0.012, 0.028, q.y) * smooth(0.03, 0.075, q.x);
    colour = colour.lerp(vec3(0.20, 0.13, 0.082), 0.7 * bridge);
    let sunk = smooth(0.045, 0.004, p.y + 0.010 * noise(p * 60.0));
    let colour = colour.lerp(DARK * 1.3, sunk);
    let e = m - EYE_AT;
    let near = e.length() - BALL;
    let rim = smooth(0.0040, 0.0022, near);
    let n = m - NOSE;
    let wide = 0.0190 * smooth(-0.0215, -0.001, n.y) * (1.0 - 0.45 * smooth(0.002, 0.016, n.y));
    let pad = smooth(0.0022, 0.0004, n.z - wide)
        * smooth(-0.0125, -0.0085, n.x)
        * smooth(-0.0215, -0.0185, n.y)
        * smooth(0.0185, 0.0155, n.y);
    let lip = smooth(0.0042, 0.0018, Head::lips(q).abs()) * smooth(0.034, 0.042, q.x);
    let bare = rim.max(pad).max(lip);
    let short = smooth(-0.02, 0.080, q.x);
    let ear = smooth(0.018, 0.012, (m - EAR).length());
    let long =
        (0.0250 - 0.0170 * short) * (1.0 - 0.60 * ear) * (1.0 - 0.45 * smooth(0.012, 0.0, near));
    // Swept back from the nose, parted round the eyes, down on the cheeks.
    let away = (m - vec3(0.092, 0.004, 0.0)).normalize_or(Vec3::NEG_X);
    let mut lie = away + vec3(-0.75, -0.35 * smooth(0.02, 0.06, m.z), 0.0);
    lie += e.normalize_or(Vec3::X) * 0.8 * smooth(0.016, 0.002, near);
    if q.z < 0.0 {
        lie.z = -lie.z;
    }
    Coat {
        colour,
        skin: BLACK.lerp(vec3(0.050, 0.036, 0.030), 1.0 - bare),
        long: long * (1.0 - bare),
        lie: head.turn * lie,
        wet: 0.30 + 0.70 * sunk,
        lock: 0.0058 - 0.0026 * short + 0.004 * sunk,
    }
}

fn body_coat(p: Vec3) -> Coat {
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
        wet: 1.0,
        lock: 0.0125,
    };
    // Throat and chest are paler.
    let chest = smooth(0.34, 0.16, p.x);
    c.colour = c.colour.lerp(vec3(0.17, 0.112, 0.072), 0.75 * chest);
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
    c.long = c.long + (0.0026 - c.long) * hand;
    c.lock = c.lock + (0.0030 - c.lock) * hand;
    c.colour = c.colour.lerp(vec3(0.070, 0.050, 0.040), hand);
    c.skin = c.skin.lerp(vec3(0.050, 0.040, 0.038), hand);
    for left in [true, false] {
        let ([hip, heel], f) = leg(left);
        let (d, web) = paddle(p, f);
        let shin = smooth(0.012, 0.0, limb(p, hip, heel, 0.062, 0.025));
        c.lie = c.lie.lerp((heel - hip).normalize(), shin);
        c.long -= 0.007 * shin;
        let foot = smooth(0.006, 0.0, d) * smooth(-0.012, 0.016, (p - heel).dot(f[1]));
        c.lie = c.lie.lerp(f[1], foot);
        c.long += (0.0036 - 0.0016 * web - c.long) * foot;
        c.lock += (0.0030 - c.lock) * foot;
        c.colour = c.colour.lerp(vec3(0.040, 0.029, 0.025), foot);
        c.skin = c.skin.lerp(vec3(0.052, 0.043, 0.041), foot);
        // The pads at the tips of the toes are bare.
        for k in 0..5 {
            let tip = toe(k)[2];
            let at = f[0] + f[1] * tip.x + f[2] * tip.y;
            c.long *= 1.0 - smooth(0.018, 0.010, p.distance(at));
        }
    }
    c
}

pub struct Otter {
    pub tris: Vec<Tri>,
    head: Head,
    iris: IrisMaps,
    pub face: Vec3,
}

impl Otter {
    /// `coat` is 2 whole, 1 down to the muscles, 0 opened.
    pub fn new(cells: [f32; 2], hairs: [usize; 2], coat: u8, rng: &mut Rng) -> Self {
        let head = Head::new();
        let mut tris = Vec::new();
        if coat == 2 {
            let face = |p: Vec3| Head::far(head.local(p));
            let reach = 0.125;
            let grown = nets(head.at - reach, head.at + reach, cells[0], &face);
            clothe(&mut tris, &grown, hairs[0], &|p| head_coat(&head, p), rng);
            let grown = nets(
                vec3(-0.06, -0.10, -0.20),
                vec3(1.06, 0.30, 0.20),
                cells[1],
                &trunk,
            );
            clothe(&mut tris, &grown, hairs[1], &body_coat, rng);
        }
        for s in [1.0, -1.0] {
            let side = vec3(1.0, 1.0, s);
            sheet(&mut tris, EYE + u16::from(s < 0.0), 48, 32, |u, v| {
                let (a, b) = (u * TAU, v * PI);
                let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                corner(
                    head.world(EYE_AT * side + n * BALL),
                    head.turn * n,
                    Vec3::ZERO,
                )
            });
        }
        if coat == 2 {
            whiskers(&mut tris, &head, rng);
        } else {
            otter_inside::build(&mut tris, &head, coat == 0);
        }
        claws(&mut tris);
        if coat == 2 {
            sea(&mut tris, &head, rng);
        } else {
            // Lying on the water, so that all of it can be seen.
            for c in tris.iter_mut().flat_map(|t| &mut t.c) {
                c.p.y += 0.175;
            }
            let from = tris.len();
            sea(&mut tris, &head, rng);
            let mut i = 0;
            tris.retain(|t| {
                i += 1;
                i <= from || t.kind == WATER
            });
        }
        let face = head.world(vec3(0.03, -0.004, 0.0));
        Self {
            tris,
            head,
            iris: IrisMaps::grow(
                &EyeRecipe::animal(foreplay_eyes::AnimalEye::SeaOtter, 3).iris,
                1024,
                128,
            ),
            face,
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        };
        Some(match kind {
            BONE..=SOFT => {
                // Its patterns count in millimetres.
                let mm = Corner {
                    p: c.p * 1000.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = inside::look(kind, &mm);
                plain(colour, rough, gloss, n)
            }
            HAIR => Matter {
                through: c.colour * (0.32 - 0.22 * c.uv.x),
                ..plain(c.colour, 0.46 - 0.24 * c.uv.x, 0.030 + 0.022 * c.uv.x, c.n)
            },
            WHISKER => Matter {
                through: c.colour * 0.25,
                ..plain(c.colour, 0.25, 0.045, c.n)
            },
            HIDE => {
                // Bare skin is wet leather: small round grains with creases.
                let q = c.p * 1500.0;
                let near = smooth(0.0012, 0.0002, fine);
                let tilt = (flow(q) * 0.20 + flow(q * 0.31) * 0.14) * near * c.uv.x;
                let shade = 1.0 + 0.35 * noise(q * 0.8) * near;
                plain(
                    c.colour * shade,
                    0.62 - 0.30 * c.uv.x,
                    0.040,
                    (c.n + tilt).normalize(),
                )
            }
            CLAW => plain(vec3(0.045, 0.034, 0.028), 0.30, 0.045, c.n),
            WATER => {
                let deep = vec3(0.010, 0.030, 0.034);
                plain(deep, 0.02, 0.020, c.n)
            }
            KELP => {
                let grain = noise(vec3(c.uv.x * 5.0, c.uv.y * 14.0, 2.0) + c.p * 20.0);
                let colour = c.colour * (1.0 + 0.14 * grain);
                Matter {
                    through: colour * vec3(0.75, 0.50, 0.16),
                    ..plain(colour, 0.24, 0.042, c.n)
                }
            }
            _ => {
                let s = if kind == EYE { 1.0 } else { -1.0 };
                let q = self.head.local(c.p) * vec3(1.0, 1.0, s) - EYE_AT;
                let look = Head::look();
                let side = look.cross(Vec3::Y).normalize();
                let flat = vec2(q.dot(side), q.dot(side.cross(look))) / BALL;
                let rho = flat.length() / 0.80;
                let colour = if rho > 1.0 || q.dot(look) < 0.0 {
                    vec3(0.030, 0.018, 0.013)
                } else {
                    let s = self
                        .iris
                        .sample((rho - 0.2).max(0.0) / 0.8, flat.y.atan2(flat.x));
                    let lines = s.albedo / s.albedo.max_element().max(0.02);
                    vec3(0.017, 0.0075, 0.0038)
                        * (0.4 + 0.6 * lines)
                        * smooth(1.0, 0.82, rho).max(0.15)
                        * smooth(0.42, 0.52, rho).max(0.03)
                };
                plain(colour, 0.03, 0.045, c.n)
            }
        })
    }
}

/// Skin and hair over a grown form.
fn clothe(
    tris: &mut Vec<Tri>,
    skin: &Skin,
    hairs: usize,
    coat: &dyn Fn(Vec3) -> Coat,
    rng: &mut Rng,
) {
    let coats: Vec<Coat> = skin.p.iter().map(|&p| coat(p)).collect();
    let dry = |p: Vec3| p.y > -0.020;
    let mut share = Vec::new();
    for t in &skin.tris {
        let c = t.map(|i| {
            let fur = smooth(0.0, 0.004, coats[i].long);
            Corner {
                p: skin.p[i],
                n: skin.n[i],
                colour: coats[i].skin.lerp(coats[i].colour * 0.40, fur),
                uv: vec2(1.0 - fur, 0.0),
            }
        });
        if !t.iter().any(|&i| dry(skin.p[i])) {
            continue;
        }
        let area = (c[1].p - c[0].p).cross(c[2].p - c[0].p).length() * 0.5;
        let long = (coats[t[0]].long + coats[t[1]].long + coats[t[2]].long) / 3.0;
        if long > 0.0006 {
            share.push((*t, area * (0.012 / long).clamp(0.7, 2.6)));
        }
        tris.push(Tri { c, kind: HIDE });
    }
    let all: f32 = share.iter().map(|s| s.1).sum();
    let mut due = 0.0;
    for (t, a) in share {
        due += a / all * hairs as f32;
        while due >= 1.0 {
            due -= 1.0;
            let (mut u, mut v) = (rng.next(), rng.next());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let w = [1.0 - u - v, u, v];
            let mix = |f: &dyn Fn(usize) -> Vec3| -> Vec3 { (0..3).map(|j| f(t[j]) * w[j]).sum() };
            let root = mix(&|i| skin.p[i]);
            let n = mix(&|i| skin.n[i]).normalize_or(Vec3::Y);
            let sizes = mix(&|i| vec3(coats[i].long, coats[i].wet, coats[i].lock));
            let own = Coat {
                colour: mix(&|i| coats[i].colour),
                lie: mix(&|i| coats[i].lie),
                long: sizes.x,
                wet: sizes.y,
                lock: sizes.z,
                skin: Vec3::ZERO,
            };
            if own.long > 0.0006 {
                hair(tris, root, n, &own, rng);
            }
        }
    }
}

/// One hair. Water draws the hairs of a lock together into one point.
fn hair(tris: &mut Vec<Tri>, root: Vec3, n: Vec3, coat: &Coat, rng: &mut Rng) {
    let lie = coat.lie - n * coat.lie.dot(n);
    let lie = lie.normalize_or(n.any_orthonormal_vector());
    let size = coat.lock.max(0.002);
    let mut lock = (f32::MAX, Vec3::ZERO, 0.0);
    // Locks are longer than wide.
    let cell = (root / size).floor();
    for k in 0..27 {
        let c = cell + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let at = (c + vec3(hash(c), hash(c + 71.0), hash(c - 53.0))) * size;
        let d = at - root;
        let d = d - n * d.dot(n);
        let far = d.length_squared() - 0.55 * d.dot(lie).powi(2) + 0.4 * (at - root).dot(n).powi(2);
        if far < lock.0 {
            lock = (far, at, hash(c + 13.0));
        }
    }
    let to = lock.1 - root;
    let to = to - n * to.dot(n);
    let wild = flow(root * 55.0) * 0.28 + flow(lock.1 * 390.0) * (0.22 + 0.30 * coat.wet);
    let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
    let way = (lie + wild + own * (0.45 - 0.33 * coat.wet)).normalize();
    let way = (way - n * way.dot(n)).normalize_or(lie);
    let lift = 0.62 - 0.20 * coat.wet
        + 0.35 * lock.2 * coat.wet
        + 0.22 * rng.next() * (1.0 - 0.7 * coat.wet);
    let start = (way + n * lift).normalize();
    let long = coat.long * (0.80 + 0.40 * lock.2) * (0.62 + 0.38 * rng.next().sqrt());
    let pull = 0.30 + 0.62 * coat.wet;
    let down = Vec3::NEG_Y * 0.14 - n * 0.30;
    let at = |t: f32| root + (start * t + down * t * t) * long + to * pull * t.powf(0.75);
    let half = (0.000_10 + 0.000_05 * rng.next())
        * (0.75 + 45.0 * coat.long.min(0.02))
        * (0.42 + 0.58 * smooth(0.3, 0.9, coat.wet));
    let side = start.cross(n).normalize_or(Vec3::X);
    let turn = Quat::from_axis_angle(start, (rng.next() - 0.5) * PI);
    let across = turn * side;
    // A lock is round: hairs at its sides face its sides.
    let round = -to / size;
    let face =
        (n + round * (0.5 + 1.1 * coat.wet) + own * (0.55 - 0.25 * coat.wet) + turn * n * 0.3)
            .normalize_or(n);
    let shade = (0.80 + 0.40 * rng.next()) * (0.85 + 0.3 * lock.2);
    let steps = if coat.long > 0.008 { 4 } else { 3 };
    for i in 0..steps {
        let [t, e] = [i, i + 1].map(|i| i as f32 / steps as f32);
        let c = |t: f32, x: f32| Corner {
            p: at(t) + across * half * (1.0 - 0.80 * t * t) * x,
            n: face,
            colour: coat.colour * shade * (0.34 + 0.86 * t),
            uv: vec2(coat.wet, 0.0),
        };
        tris.push(Tri {
            c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)],
            kind: HAIR,
        });
        if i + 1 < steps {
            tris.push(Tri {
                c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)],
                kind: HAIR,
            });
        }
    }
}

/// A round tapering bristle through three points.
pub fn bristle(tris: &mut Vec<Tri>, [a, b, c]: [Vec3; 3], thick: f32, colour: Vec3) {
    sheet(tris, WHISKER, 6, 22, |u, v| {
        let p = a.lerp(b, v).lerp(b.lerp(c, v), v);
        let way = (b - a).lerp(c - b, v).normalize_or(Vec3::Y);
        let side = way.any_orthonormal_vector();
        let (s, k) = (u * TAU).sin_cos();
        let n = side * k + way.cross(side) * s;
        corner(
            p + n * thick * (1.0 - 0.88 * v),
            n,
            colour * (0.72 + 0.28 * v),
        )
    });
}

/// Seven rows of about ten on each pad, and a few over each eye.
fn whiskers(tris: &mut Vec<Tri>, head: &Head, rng: &mut Rng) {
    let white = vec3(0.80, 0.74, 0.64);
    let far = |q: Vec3| Head::far(q);
    let mut one = |q: Vec3, way: Vec3, long: f32, droop: f32, thick: f32, s: f32, rng: &mut Rng| {
        // Down on to the skin.
        let mut q = q;
        for _ in 0..12 {
            q -= slope(&far, q, 0.0004) * Head::far(q);
        }
        let n = slope(&far, q, 0.0006);
        let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
        let way = (way + n * 0.55 + own * 0.24).normalize();
        let side = vec3(1.0, 1.0, s);
        let mid = q + way * long * 0.55;
        let end = q + way * long * 0.90 + Vec3::NEG_Y * long * droop * (0.7 + 0.6 * rng.next());
        let pts = [q - n * 0.001, mid, end].map(|p| head.world(p * side));
        bristle(tris, pts, thick, white);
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
                let long = (0.018 + 0.050 * (t * (1.35 - 0.6 * t))) * (0.75 + 0.5 * rng.next());
                let thick = 0.000_16 + 0.000_12 * t;
                one(q, way, long, 0.42, thick, s, rng);
            }
        }
        for k in 0..4 {
            let q = EYE_AT + vec3(-0.004 + 0.003 * k as f32, 0.017, -0.004);
            let long = 0.018 + 0.010 * rng.next();
            one(q, vec3(0.1, 0.9, 0.35), long, 0.15, 0.000_13, s, rng);
        }
    }
}

fn claws(tris: &mut Vec<Tri>) {
    let mut one = |tip: Vec3, way: Vec3, up: Vec3, size: f32| {
        sheet(tris, CLAW, 10, 10, |u, v| {
            let (s, k) = (u * TAU).sin_cos();
            let side = way.cross(up).normalize();
            let r = size * 0.32 * (1.0 - v * v).max(0.0).sqrt();
            let mid = tip + way * size * v - up * size * 0.35 * v * v;
            let n = (side * k * 0.8 + up * s).normalize();
            corner(mid + side * k * r * 0.7 + up * s * r, n, Vec3::ZERO)
        });
    };
    for s in [1.0, -1.0] {
        let side = vec3(1.0, 1.0, s);
        for k in 0..5 {
            let [root, tip] = finger(k);
            let way = (tip - root).normalize();
            let up = (Vec3::Y - way * way.y).normalize();
            one((tip + way * 0.0045) * side, way * side, up * side, 0.0065);
        }
        let (_, f) = leg(s > 0.0);
        for k in 0..5 {
            let [_, b, c] = toe(k);
            let to = |v: Vec2| f[1] * v.x + f[2] * v.y;
            let bend = 1.2 * (c.x - 0.05).max(0.0).powi(2);
            let thin = f[1].cross(f[2]);
            one(
                f[0] + to(c) + thin * bend + to((c - b).normalize()) * 0.004,
                to((c - b).normalize()),
                thin,
                0.007,
            );
        }
    }
}

/// Height of the sea.
fn wave(p: Vec2) -> f32 {
    let mut y = 0.0;
    for (way, long, high) in [
        (0.35f32, 0.92f32, 0.0075f32),
        (1.05, 0.47, 0.0038),
        (-0.50, 0.33, 0.0026),
        (0.80, 0.171, 0.0012),
        (2.10, 0.113, 0.0007),
        (-1.20, 0.071, 0.0003),
    ] {
        let d = p.dot(Vec2::from_angle(way));
        let drift = 1.8 * noise(vec3(p.x / long * 0.5, way * 9.0, p.y / long * 0.5));
        y += high * (d * TAU / long + drift).sin();
    }
    // Rings leave the body as it breathes.
    let r = vec2((p.x - 0.42) * 0.42, p.y).length();
    y + 0.0016 * ((r - 0.13) * 150.0).sin() * (-(r - 0.13).max(0.0) * 7.0).exp()
}

fn sea(tris: &mut Vec<Tri>, head: &Head, rng: &mut Rng) {
    let far = |u: f32, size: f32| {
        let t = u * 2.0 - 1.0;
        t.signum() * (size * 0.05 * t.abs() + size * 0.95 * t.abs().powi(5))
    };
    sheet(tris, WATER, 1100, 1100, |u, v| {
        let p = vec2(0.42 + far(u, 26.0), far(v, 26.0));
        let e = 0.002;
        // Far waves are finer than the net.
        let n = vec3(
            wave(p - Vec2::X * e) - wave(p + Vec2::X * e),
            2.0 * e,
            wave(p - Vec2::Y * e) - wave(p + Vec2::Y * e),
        );
        corner(vec3(p.x, wave(p), p.y), n.normalize(), Vec3::ZERO)
    });
    // On what a frond rests: the water, or the otter.
    let top = |x: f32, z: f32| {
        let mut y = 0.30;
        for _ in 0..40 {
            let p = vec3(x, y, z);
            let d = trunk(p).min(Head::far(head.local(p)));
            if d < 0.013 {
                return y;
            }
            y -= (d - 0.012).max(0.0015) * 0.8;
            if y < -0.02 {
                break;
            }
        }
        -0.02
    };
    const STEP: f32 = 0.005;
    const LOW: Vec2 = vec2(-0.10, -0.26);
    let tops: Vec<f32> = (0..260 * 105)
        .map(|i| LOW + vec2((i % 260) as f32, (i / 260) as f32) * STEP)
        .map(|p| top(p.x, p.y))
        .collect();
    // A frond is stiff: it spans hollows and comes down gently.
    let tops: Vec<f32> = (0..tops.len() as i32)
        .map(|i| {
            let (x, z) = (i % 260, i / 260);
            let mut y = -0.02f32;
            for b in (z - 30).max(0)..(z + 31).min(105) {
                for a in (x - 30).max(0)..(x + 31).min(260) {
                    let away = vec2((a - x) as f32, (b - z) as f32).length() * STEP;
                    y = y.max(
                        tops[(a + 260 * b) as usize].min(0.125) - 0.75 * away - 4.0 * away * away,
                    );
                }
            }
            y
        })
        .collect();
    let rest = |x: f32, z: f32| {
        let q = (vec2(x, z) - LOW) / STEP;
        let sea = wave(vec2(x, z)) + 0.0015;
        if q.min_element() < 0.0 || q.x >= 259.0 || q.y >= 104.0 {
            return sea;
        }
        let (i, f) = (q.floor(), q - q.floor());
        let at = |a: usize, b: usize| tops[i.x as usize + a + 260 * (i.y as usize + b)];
        let row = |b: usize| at(0, b) + (at(1, b) - at(0, b)) * f.x;
        sea.max(row(0) + (row(1) - row(0)) * f.y)
    };
    for (from, to, seed) in [
        (vec2(0.63, 0.66), vec2(0.50, -0.75), 1.0f32),
        (vec2(-0.55, 0.74), vec2(0.62, 0.66), 2.0),
        (vec2(0.95, 0.52), vec2(1.45, -0.15), 3.0),
        (vec2(-0.55, -0.30), vec2(0.35, -0.55), 4.0),
    ] {
        let path = |t: f32| {
            let d = to - from;
            let bow = 0.06 * (t * 5.0 + seed * 2.0).sin() + 0.03 * (t * 13.0 + seed).sin();
            from + d * t + d.perp().normalize() * bow
        };
        let spot = |t: f32| {
            let p = path(t);
            vec3(p.x, rest(p.x, p.y), p.y)
        };
        let line: Vec<Vec3> = (0..=160).map(|i| spot(i as f32 / 160.0)).collect();
        // A stem does not follow each hollow.
        let soft: Vec<Vec3> = (0..=160usize)
            .map(|i| {
                let (a, b) = (i.saturating_sub(5), (i + 5).min(160));
                line[a..=b].iter().sum::<Vec3>() / (b - a + 1) as f32
            })
            .collect();
        let green = vec3(0.082, 0.046, 0.010);
        sheet(tris, KELP, 10, 160, |u, v| {
            let i = (v * 160.0).round() as usize;
            let way = (soft[(i + 1).min(160)] - soft[i.saturating_sub(1)]).normalize_or(Vec3::X);
            let side = way.cross(Vec3::Y).normalize_or(Vec3::X);
            let (s, k) = (u * TAU).sin_cos();
            let n = side * k + side.cross(way) * s;
            corner(soft[i] + n * 0.0036, n, green)
        });
        for k in 0..13 {
            let i = 6 + 12 * k;
            let base = soft[i];
            let way = (soft[i + 1] - soft[i - 1]).normalize_or(Vec3::X);
            let flip = if k % 2 == 0 { 1.0 } else { -1.0 };
            let out = way.cross(Vec3::Y).normalize_or(Vec3::X) * flip;
            let aim = (out + way * (0.2 + 0.9 * rng.next())).normalize();
            // The float that holds the blade up.
            let bulb = base + aim * 0.022 + Vec3::Y * 0.004;
            sheet(tris, KELP, 20, 16, |u, v| {
                let (s, c) = (u * TAU).sin_cos();
                let side = aim.cross(Vec3::Y).normalize();
                let r = 0.0085 * (v * PI).sin().max(0.0).powf(0.7) + 0.0012;
                let n = side * c + side.cross(aim) * s;
                corner(bulb + aim * (v - 0.5) * 0.036 + n * r, n, green * 1.35)
            });
            let long = 0.15 + 0.12 * rng.next();
            let (bend, turn) = (rng.next() - 0.5, rng.next() * 9.0);
            let tint = green.lerp(vec3(0.115, 0.080, 0.018), rng.next());
            let blade = |u: f32, v: f32| {
                let side = aim.cross(Vec3::Y).normalize();
                let half = 0.030 * (v * PI).sin().max(0.0).powf(0.55) * (1.0 - 0.35 * v);
                let x = u * 2.0 - 1.0;
                let p = bulb + aim * (0.018 + long * v) + side * (x * half + bend * long * v * v);
                let y = rest(p.x, p.z).max(wave(vec2(p.x, p.z)) + 0.0012);
                // Corrugated, with a frilled rim.
                let frill = 0.0045
                    * x.abs().powi(3)
                    * (v * 46.0 + turn + x + 2.5 * noise(vec3(v * 7.0, turn, x))).sin()
                    * (0.6 + 0.4 * noise(vec3(v * 5.0, 3.0, turn)));
                let ridge =
                    0.0011 * (v * long * 330.0 + 14.0 * noise(vec3(x * 2.0, v * 6.0, turn))).sin();
                vec3(
                    p.x,
                    y + 0.002 + (frill + ridge) * 0.8 + 0.004 * (1.0 - v),
                    p.z,
                )
            };
            sheet(tris, KELP, 26, 130, |u, v| {
                let e = 0.004;
                let a = blade((u + e).min(1.0), v) - blade((u - e).max(0.0), v);
                let b = blade(u, (v + e).min(1.0)) - blade(u, (v - e).max(0.0));
                let n = b.cross(a).normalize_or(Vec3::Y);
                let mut c = corner(blade(u, v), if n.y < 0.0 { -n } else { n }, tint);
                c.uv = vec2(u, v);
                c
            });
        }
    }
}
