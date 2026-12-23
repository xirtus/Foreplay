// SPDX-License-Identifier: MPL-2.0
//! Animals of the old pictures: ox, donkey and lamb, sculpted from round bars melted together.
//! Each is made in its own frame: y up from the floor, z the way it looks, x to its left, metres.

use crate::cast::stuff;
use crate::cloth::{Bar, Garment};
use crate::props::{ball, noise, rough, sheet, tube, with};
use crate::stage::Thing;
use bevy_math::{Mat3, Vec3, vec3};

const SIDES: [f32; 2] = [1.0, -1.0];

/// Melts bars into one smooth body.
#[must_use]
pub fn melted(bars: Vec<Bar>, melt: f32, mesh: f32) -> Thing {
    let s = Garment { bars, melt, mesh, ..Garment::default() }.sew();
    Thing { at: s.at, normals: s.normals, tris: s.tris, both: true, ..Thing::default() }
}

/// Where a head is and how it is turned: its own z runs from the poll to the muzzle, its y out of
/// the forehead.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Head {
    at: Vec3,
    turn: Mat3,
}

impl Head {
    /// Looking along `nose`, the forehead towards `brow`.
    fn new(at: Vec3, nose: Vec3, brow: Vec3) -> Self {
        let z = nose.normalize();
        let y = (brow - z * z.dot(brow)).normalize();
        Self { at, turn: Mat3::from_cols(y.cross(z), y, z) }
    }
    fn to(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }
    fn from(&self, p: Vec3) -> Vec3 {
        self.turn.transpose() * (p - self.at)
    }
    fn bars(&self, b: Vec<Bar>) -> Vec<Bar> {
        b.into_iter().map(|(a, r, b, s)| (self.to(a), r, self.to(b), s)).collect()
    }
    fn put(&self, t: Thing) -> Thing {
        t.moved(|p| self.to(p), |n| self.turn * n)
    }
}

fn both(b: &[Bar]) -> Vec<Bar> {
    SIDES.iter().flat_map(|s| b.iter().map(move |(a, r, b, t)| (*a * vec3(*s, 1.0, 1.0), *r, *b * vec3(*s, 1.0, 1.0), *t))).collect()
}

/// Where an eye sits: on the skin of a head, `along` it, `rise` of the way from the side to the
/// brow, sunk in by `deep`. Seen for the left side.
fn socket(t: &Thing, h: &Head, along: f32, rise: f32, deep: f32) -> Vec3 {
    let d = Vec3::new(rise.cos(), rise.sin(), 0.0);
    let far = t.at.iter().map(|p| h.from(*p)).map(|q| vec3(q.x.abs(), q.y, q.z)).filter(|q| (q.z - along).abs() < 0.010 && (vec3(q.x, q.y, 0.0) - d * d.dot(*q)).length() < 0.014).map(|q| q.dot(d)).fold(0.0, f32::max);
    d * (far - deep) + Vec3::Z * along
}

fn hump(p: Vec3, at: Vec3, r: f32) -> f32 {
    (-(p - at).length_squared() / (r * r)).exp()
}

fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// An ear: a hollow leaf from `root` along `way`, its hollow towards `open`.
fn ear(root: Vec3, way: Vec3, open: Vec3, long: f32, wide: f32) -> Thing {
    let y = way.normalize();
    let z = (open - y * y.dot(open)).normalize();
    let x = y.cross(z);
    let mut t = sheet(
        [40, 60],
        |u, v| {
            let a = (u - 0.5) * 2.0;
            // rolled together at the root, widest a third up, pointed
            let w = wide * 0.5 * (0.30 + 0.70 * step(0.0, 0.38, v)) * (1.0 - v.powf(2.6)).max(0.0).sqrt();
            let deep = w * (1.25 - 0.75 * v);
            root + y * (long * v) + x * (a * w) + z * (a * a * deep - 0.35 * deep) - z * (0.10 * long * v * v)
        },
        |_| Vec3::ONE,
    );
    let own = t.at.clone();
    t.tint = (0..own.len())
        .map(|i| {
            let (u, v) = ((i % 41) as f32 / 40.0, (i / 41) as f32 / 60.0);
            let a = (u - 0.5).abs() * 2.0;
            // dark inside, light hairs along the rim
            let hair = 0.75 + 0.5 * noise(vec3(u * 38.0, v * 7.0, long * 9.0));
            Vec3::splat((0.42 + 0.75 * a.powi(2)) * hair)
        })
        .collect();
    t
}

/// An eye with its lids, looking out along `out`.
fn eye(at: Vec3, out: Vec3, along: Vec3, r: f32) -> [Thing; 2] {
    let z = out.normalize();
    let x = (along - z * z.dot(along)).normalize();
    let y = z.cross(x);
    let mut b = ball(at, Vec3::splat(r));
    b.tint =
        b.at.iter()
            .map(|p| {
                let q = (*p - at) / r;
                // one small light on the black
                Vec3::splat(if q.distance((z + y * 0.45 - x * 0.35).normalize()) < 0.26 { 1.5 } else { 0.05 })
            })
            .collect();
    let rim = |up: f32| -> Vec<Vec3> {
        (0..=18)
            .map(|i| {
                let a = (i as f32 / 18.0 - 0.5) * 2.0;
                let h = (1.0 - a * a) * up;
                at + (x * a * 1.22 + y * h + z * (0.86 - 0.34 * a * a)).normalize() * r * (1.12 + 0.12 * a * a)
            })
            .collect()
    };
    let lids = with(tube(&rim(0.84), |_| r * 0.20, 9), tube(&rim(-0.74), |_| r * 0.13, 9));
    let n = lids.at.len();
    [b, Thing { tint: vec![Vec3::splat(0.55); n], ..lids }]
}

/// Tufts of hair: `n` of them from `from(i)` along `way(i)`.
fn tufts(n: usize, from: impl Fn(f32) -> Vec3, way: impl Fn(f32) -> Vec3, long: f32, r: f32) -> Thing {
    let mut out = Thing { both: true, ..Thing::default() };
    for i in 0..n {
        let g = |k: f32| noise(vec3(i as f32 * 3.7 + 0.5, k * 5.1, long * 31.0)) - 0.5;
        let u = (i as f32 + 0.5) / n as f32;
        let (a, d) = (from(u) + vec3(g(1.0), g(2.0), g(3.0)) * r * 3.0, way(u).normalize() + vec3(g(4.0), g(5.0), g(6.0)) * 0.7);
        let l = long * (0.8 + 0.6 * g(7.0));
        let bend = vec3(g(8.0), -0.5, g(9.0)) * l * 0.5;
        let mut t = tube(&[a, a + d * l * 0.4, a + d * l * 0.75 + bend * 0.4, a + d * l + bend], |t| r * (1.0 - 0.85 * t), 6);
        t.tint = vec![Vec3::splat(0.7 + 0.9 * (g(10.0) + 0.5)); t.at.len()];
        out = with(out, t);
    }
    out
}

fn coat(t: &mut Thing, colour: impl Fn(Vec3) -> f32, fur: f32) {
    // hair lies along the body: streaks, pressed a little into the shape
    let own = t.normals.clone();
    for (p, n) in t.at.iter_mut().zip(&own) {
        let q = *p;
        *p += *n * fur * (rough(vec3(q.x * 26.0, q.y * 26.0, q.z * 9.0), 3) - 0.5);
    }
    t.smooth();
    t.tint = t.at.iter().map(|p| Vec3::splat(colour(*p) * (0.72 + 0.5 * rough(vec3(p.x * 70.0, p.y * 45.0, p.z * 18.0), 3)))).collect();
}

/// An ox from the front half back, its head lowered. `nose` is the way its head points and
/// `poll` where the head joins the neck.
#[must_use]
pub fn ox(poll: Vec3, nose: Vec3, hide: u16, horn: u16) -> Vec<Thing> {
    let h = Head::new(poll, nose, vec3(0.0, 1.0, 0.55));
    let mut b = both(&[
        (vec3(0.055, -0.015, 0.03), 0.080, vec3(0.050, -0.02, 0.19), 0.074),
        (vec3(0.088, 0.012, 0.150), 0.034, vec3(0.084, 0.006, 0.205), 0.030),
        (vec3(0.066, -0.125, 0.06), 0.062, vec3(0.040, -0.085, 0.34), 0.040),
        (vec3(0.036, -0.022, 0.420), 0.050, vec3(0.034, -0.050, 0.445), 0.050),
        (vec3(0.022, -0.105, 0.36), 0.034, vec3(0.020, -0.098, 0.425), 0.031),
    ]);
    b.extend([(vec3(0.0, 0.0, 0.0), 0.095, vec3(0.0, 0.004, 0.20), 0.074), (vec3(0.0, 0.004, 0.20), 0.070, vec3(0.0, -0.012, 0.43), 0.054), (vec3(0.0, -0.10, 0.02), 0.095, vec3(0.0, -0.09, 0.22), 0.055)]);
    let mut head = melted(h.bars(b), 0.050, 0.0065);
    // nostrils, the line of the mouth, hollows over the eyes
    let spot = |q: Vec3| {
        let m = vec3(q.x.abs(), q.y, q.z);
        let nostril = hump(m * vec3(1.0, 1.25, 1.0), vec3(0.046, 0.002 * 1.25, 0.487), 0.017);
        let mouth = (-((q.y + 0.080 + 0.10 * (0.45 - q.z).max(0.0)) / 0.006).powi(2)).exp() * step(0.29, 0.34, q.z);
        (nostril, mouth)
    };
    for (p, n) in head.at.iter_mut().zip(&head.normals) {
        let (a, m) = spot(h.from(*p));
        *p -= *n * (0.016 * a + 0.007 * m);
    }
    head.smooth();
    coat(
        &mut head,
        |p| {
            let q = h.from(p);
            let (a, m) = spot(q);
            let muzzle = step(0.375, 0.425, q.z);
            (1.0 + 0.55 * muzzle) * (1.0 - 0.90 * a.min(1.0)) * (1.0 - 0.75 * m)
        },
        0.004,
    );
    // neck, dewlap, shoulders, back
    let y = |v: f32| vec3(0.0, v, 0.0);
    let back = vec3(0.0, 1.16, -0.62);
    let mut body =
        vec![(h.to(vec3(0.0, -0.05, -0.02)), 0.115, back, 0.21), (h.to(vec3(0.0, -0.14, 0.02)), 0.075, back - y(0.42) + Vec3::Z * 0.12, 0.17), (back - y(0.10), 0.27, vec3(0.0, 1.00, -1.7), 0.33), (back - y(0.40), 0.24, vec3(0.0, 0.85, -1.7), 0.32)];
    body.extend(both(&[(vec3(0.17, 1.02, -0.66), 0.17, vec3(0.17, 0.62, -0.58), 0.12), (vec3(0.17, 0.62, -0.58), 0.085, vec3(0.17, 0.02, -0.60), 0.050)]));
    let mut body = melted(body, 0.14, 0.014);
    let folds = body.at.iter().zip(&body.normals).map(|(p, n)| *p + *n * 0.018 * ((p.z * 34.0 + p.y * 12.0 + 3.0 * noise(*p * 5.0)).sin() * step(-0.80, -0.35, p.z) * step(1.22, 1.02, p.y))).collect();
    body.at = folds;
    body.smooth();
    coat(&mut body, |_| 1.0, 0.012);
    let seat = socket(&head, &h, 0.180, 0.56, 0.009);
    let mut out = vec![Thing { piece: hide, stuff: stuff::LEAF, ..with(head, body) }];
    for s in SIDES {
        let r = |x: f32, y: f32, z: f32| h.to(vec3(x * s, y, z));
        // horns: out, forwards, up
        let line: Vec<Vec3> = (0..=20)
            .map(|i| {
                let t = i as f32 / 20.0;
                r(0.075 + 0.165 * (t * 1.9).sin(), 0.035 + 0.05 * t + 0.25 * t * t, -0.01 - 0.07 * t * t)
            })
            .collect();
        let mut t = tube(&line, |t| 0.034 * (1.0 - t).powf(0.55) + 0.002, 16);
        t.tint = (0..t.at.len())
            .map(|i| {
                Vec3::splat({
                    let k = (i / 16) as f32 / 20.0;
                    if k > 0.82 { 0.30 } else { 0.85 + 0.25 * (k * 60.0).sin() * (1.0 - k) }
                })
            })
            .collect();
        out.push(Thing { piece: horn, stuff: stuff::METAL, ..t });
        out.push(Thing { piece: hide, stuff: stuff::LEAF, ..h.put(ear(vec3(0.115 * s, -0.005, 0.015), vec3(s, -0.22, -0.12), vec3(0.1 * s, -0.1, 1.0), 0.21, 0.115)) });
        for (i, t) in eye(seat * vec3(s, 1.0, 1.0), vec3(s, 0.62, 0.30), vec3(0.0, -0.1, 1.0), 0.027).into_iter().enumerate() {
            out.push(Thing { piece: hide, stuff: if i == 0 { stuff::METAL } else { stuff::LEAF }, ..h.put(t) });
        }
    }
    // curls between the horns
    out.push(Thing { piece: hide, stuff: stuff::HAIR, ..h.put(tufts(46, |u| vec3((u - 0.5) * 0.15, 0.080 - 0.01 * (u * 40.0).sin().abs(), 0.02), |u| vec3((u - 0.5) * 0.7, 0.5, 1.0), 0.085, 0.0075)) });
    out
}

/// A donkey, seen down to the chest.
#[must_use]
pub fn donkey(poll: Vec3, nose: Vec3, hide: u16) -> Vec<Thing> {
    let h = Head::new(poll, nose, vec3(0.0, 1.0, 0.6));
    let mut b = both(&[
        (vec3(0.040, -0.015, 0.03), 0.066, vec3(0.040, -0.012, 0.17), 0.058),
        (vec3(0.068, 0.012, 0.145), 0.030, vec3(0.066, 0.004, 0.200), 0.026),
        (vec3(0.044, -0.115, 0.09), 0.062, vec3(0.030, -0.075, 0.33), 0.036),
        (vec3(0.026, -0.022, 0.440), 0.041, vec3(0.024, -0.042, 0.468), 0.041),
        (vec3(0.016, -0.082, 0.40), 0.030, vec3(0.014, -0.080, 0.455), 0.028),
    ]);
    b.extend([(vec3(0.0, 0.0, 0.0), 0.078, vec3(0.0, 0.006, 0.18), 0.062), (vec3(0.0, 0.006, 0.18), 0.058, vec3(0.0, -0.010, 0.44), 0.043), (vec3(0.0, -0.09, 0.02), 0.080, vec3(0.0, -0.08, 0.22), 0.050)]);
    let mut head = melted(h.bars(b), 0.045, 0.006);
    let spot = |q: Vec3| {
        let m = vec3(q.x.abs(), q.y, q.z);
        (hump(m * vec3(1.0, 0.8, 1.0), vec3(0.034, 0.0, 0.497), 0.017), (-((q.y + 0.066 + 0.08 * (0.47 - q.z).max(0.0)) / 0.0055).powi(2)).exp() * step(0.36, 0.40, q.z))
    };
    for (p, n) in head.at.iter_mut().zip(&head.normals) {
        let (a, m) = spot(h.from(*p));
        *p -= *n * (0.015 * a + 0.006 * m);
    }
    head.smooth();
    coat(
        &mut head,
        |p| {
            let q = h.from(p);
            let (a, m) = spot(q);
            let ring = hump(vec3(q.x.abs(), q.y, q.z), vec3(0.083, 0.004, 0.172), 0.050);
            // white round the mouth and the eyes
            (1.05 + 0.9 * step(0.33, 0.40, q.z) + 0.8 * ring) * (1.0 - 0.90 * a.min(1.0)) * (1.0 - 0.75 * m)
        },
        0.004,
    );
    let back = vec3(0.0, 1.10, -0.60);
    let body = vec![
        (h.to(vec3(0.0, -0.04, -0.02)), 0.090, back, 0.17),
        (h.to(vec3(0.0, -0.10, 0.02)), 0.070, back - Vec3::Y * 0.28 + Vec3::Z * 0.06, 0.17),
        (back - Vec3::Y * 0.12, 0.22, vec3(0.0, 0.92, -1.5), 0.27),
        (vec3(0.13, 0.8, -0.6), 0.14, vec3(0.13, 0.02, -0.6), 0.045),
        (vec3(-0.13, 0.8, -0.6), 0.14, vec3(-0.13, 0.02, -0.6), 0.045),
    ];
    let mut body = melted(body, 0.12, 0.013);
    coat(&mut body, |p| 1.05 + 0.5 * step(0.95, 0.75, p.y), 0.010);
    let seat = socket(&head, &h, 0.170, 0.48, 0.009);
    let mut out = vec![Thing { piece: hide, stuff: stuff::LEAF, ..with(head, body) }];
    for s in SIDES {
        out.push(Thing { piece: hide, stuff: stuff::LEAF, ..h.put(ear(vec3(0.052 * s, 0.045, -0.005), vec3(0.42 * s, 1.0, -0.42), vec3(0.75 * s, 0.1, 1.0), 0.27, 0.090)) });
        for (i, t) in eye(seat * vec3(s, 1.0, 1.0), vec3(s, 0.50, 0.26), vec3(0.0, -0.1, 1.0), 0.021).into_iter().enumerate() {
            out.push(Thing { piece: hide, stuff: if i == 0 { stuff::METAL } else { stuff::LEAF }, ..h.put(t) });
        }
    }
    let nape = h.to(vec3(0.0, 0.05, -0.03));
    let mane = with(
        h.put(tufts(26, |u| vec3((u - 0.5) * 0.05, 0.068, 0.01), |u| vec3((u - 0.5) * 0.6, 0.6, 1.0), 0.075, 0.007)),
        tufts(80, |u| nape.lerp(back + vec3(0.0, 0.17, 0.05), u) + Vec3::Y * 0.03 * (u * 3.1).sin(), |_| vec3(0.0, 1.0, 0.25), 0.085, 0.008),
    );
    let n = mane.tint.iter().map(|c| *c * 0.42).collect();
    out.push(Thing { piece: hide, stuff: stuff::HAIR, tint: n, ..mane });
    out
}

/// A lamb lying down, its head up and turned by `look`.
#[must_use]
pub fn lamb(look: Vec3, wool: u16, face: u16) -> Vec<Thing> {
    let poll = vec3(0.0, 0.375, 0.235);
    let h = Head::new(poll, look, Vec3::Y);
    let mut fleece = vec![(vec3(0.0, 0.155, 0.10), 0.125, vec3(0.0, 0.150, -0.22), 0.135), (vec3(0.0, 0.19, 0.12), 0.095, h.to(vec3(0.0, -0.03, -0.045)), 0.056), (h.to(vec3(0.0, 0.010, -0.038)), 0.050, h.to(vec3(0.0, 0.030, -0.004)), 0.032)];
    fleece.extend(both(&[(vec3(0.085, 0.10, 0.10), 0.070, vec3(0.095, 0.07, 0.17), 0.045), (vec3(0.095, 0.11, -0.20), 0.095, vec3(0.12, 0.07, -0.08), 0.060)]));
    let mut fleece = melted(fleece, 0.04, 0.0050);
    // curls: little domes, each with its spiral
    let cell = 0.030;
    let curl = |p: Vec3| {
        let q = p / cell;
        let (mut best, mut at) = (9.0f32, Vec3::ZERO);
        for i in 0..27 {
            let c = q.floor() + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - Vec3::ONE;
            let c = c + vec3(noise(c * 7.3 + 0.5), noise(c * 5.9 + 9.5), noise(c * 6.7 + 4.5));
            let d = c.distance(q);
            if d < best {
                (best, at) = (d, c);
            }
        }
        let d = q - at;
        let a = d.y.atan2(d.x + d.z);
        (1.0 - best, (best * 11.0 + a).sin())
    };
    for (p, n) in fleece.at.iter_mut().zip(&fleece.normals) {
        let (dome, spiral) = curl(*p);
        *p += *n * (0.014 * dome.max(0.0).sqrt() + 0.0022 * spiral);
    }
    fleece.smooth();
    fleece.tint = fleece.at.iter().map(|p| Vec3::splat(0.80 + 0.30 * curl(*p).0.max(0.0))).collect();
    let mut b = both(&[(vec3(0.022, -0.006, 0.02), 0.034, vec3(0.020, -0.012, 0.075), 0.026), (vec3(0.010, -0.018, 0.125), 0.018, vec3(0.009, -0.022, 0.135), 0.017)]);
    b.extend([(vec3(0.0, 0.0, 0.02), 0.040, vec3(0.0, -0.010, 0.13), 0.019), (vec3(0.0, -0.035, 0.03), 0.028, vec3(0.0, -0.036, 0.115), 0.013)]);
    let mut bars = h.bars(b);
    // folded forelegs
    for s in SIDES {
        bars.extend([(vec3(0.075 * s, 0.085, 0.16), 0.030, vec3(0.070 * s, 0.035, 0.27), 0.020), (vec3(0.070 * s, 0.032, 0.27), 0.019, vec3(0.060 * s, 0.020, 0.15), 0.014)]);
    }
    let mut skin = melted(bars, 0.016, 0.0036);
    let spot = |q: Vec3| {
        let m = vec3(q.x.abs(), q.y, q.z);
        (hump(m, vec3(0.010, -0.012, 0.150), 0.0065), (-((q.y + 0.032) / 0.0022).powi(2)).exp() * step(0.10, 0.115, q.z))
    };
    skin.tint = skin
        .at
        .iter()
        .map(|p| {
            let (a, m) = spot(h.from(*p));
            Vec3::splat((0.80 + 0.25 * rough(*p * 90.0, 2)) * (1.0 - 0.85 * a) * (1.0 - 0.7 * m))
        })
        .collect();
    let mut out = vec![Thing { piece: wool, stuff: stuff::LEAF, ..fleece }, Thing { piece: face, stuff: stuff::LEAF, ..skin }];
    for s in SIDES {
        out.push(Thing { piece: face, stuff: stuff::LEAF, ..h.put(ear(vec3(0.036 * s, 0.006, 0.006), vec3(s, -0.32, -0.15), vec3(0.2 * s, -0.2, 1.0), 0.098, 0.046)) });
        for (i, t) in eye(vec3(0.0385 * s, 0.002, 0.056), vec3(s, 0.25, 0.35), vec3(0.0, -0.1, 1.0), 0.0098).into_iter().enumerate() {
            out.push(Thing { piece: face, stuff: if i == 0 { stuff::METAL } else { stuff::LEAF }, ..h.put(t) });
        }
    }
    out
}
