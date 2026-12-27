//! The face of an ape or a monkey as it moves, and the muscles under it that move it.
//!
//! The muscles are laid on the marked places of each kind's own head, a little under its skin. Which
//! ones there are follows the dissections of chimpanzee and macaque by Burrows and others (2006,
//! 2009): nearly the same as a person's. How far they pull is judged by eye from films, not measured.

use crate::layers;
use crate::slide::{self, number};
use crate::trace::{Corner, Gone, Lens, Matter, Peel, Scene, Tri};
use crate::{eye, primate, save, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::primate::body::{Body, On};
use foreplay_fauna::primate::called;
use foreplay_fauna::primate::head::Head;
use foreplay_fauna::shape::{luck, nets, noise};
use matsynth::tissue::Tissue;
use std::f32::consts::{PI, TAU};

const MM: f32 = 0.001;
const OWN: u16 = 200;
/// Wet dark red within the mouth.
const MOUTH: u16 = 251;
/// Deep in the mouth, where no light comes.
const DARK: u16 = MOUTH + 1;

/// What a face does, each from 0 to 1.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mien {
    /// The jaw goes down.
    pub open: f32,
    /// The lips are pushed out into a funnel.
    pub hoot: f32,
    /// The corners of the mouth go back.
    pub grin: f32,
    /// The upper lip goes up, off the teeth.
    pub bare: f32,
    /// The brow goes up, or down below nought.
    pub brow: f32,
    pub blink: f32,
}

fn bell(d: Vec3, r: Vec3) -> f32 {
    (-(d / r).length_squared()).exp()
}

/// The hinge of the jaw.
fn hinge(h: &Head) -> Vec3 {
    vec3(0.0, h.ear.y - 0.80 * h.ear_size.x.min(48.0 * h.scale), h.ear.z + 24.0 * h.scale)
}

/// Turned about its hinge.
fn dropped(h: &Head, p: Vec3, open: f32) -> Vec3 {
    let at = hinge(h);
    at + Quat::from_rotation_x(0.42 * open) * (p - at)
}

/// Where a place of the resting head goes. `below` tells for a place in the slit of the mouth whether
/// it belongs to the lower lip.
fn moved(h: &Head, m: &Mien, p: Vec3, below: Option<bool>) -> Vec3 {
    let k = h.scale;
    let [mid, end] = h.mouth;
    let wide = end.x;
    let x = p.x.abs();
    let s = if p.x < 0.0 { -1.0 } else { 1.0 };
    let line = h.lips(x.min(wide));
    // How far a place is behind the corner, where the two lips are one skin.
    let past = (x - 0.98 * wide).max(0.0) + (end.z - 4.0 * k - p.z).max(0.0);
    let soft = 1.0 * k + 0.75 * past;
    let low = match below {
        Some(b) if past < 1.0 * k => f32::from(b),
        _ => smooth(soft, -soft, p.y - line),
    };
    // Up along the cheek and back to the ear the jaw pulls less.
    let hold = smooth(hinge(h).z - 6.0 * k, hinge(h).z + 46.0 * k, p.z);
    let mut q = p.lerp(dropped(h, p, m.open), low * hold);
    let at = vec3(x, p.y, p.z);
    let r = 0.62 * wide + 8.0 * k;
    // The corner, and the cheek that is pushed up before it.
    let near = bell(at - end, vec3(0.75 * r, 0.65 * r, 1.0 * r));
    q += vec3(s * 9.0, 7.0, -13.0) * k * m.grin * near;
    let cheek = vec3(end.x * 1.05, 0.5 * (end.y + h.eye.y - h.ball), 0.5 * (end.z + h.eye.z));
    q += vec3(s * 3.0, 5.0, 3.5) * k * m.grin * bell(at - cheek, Vec3::splat(0.55 * r));
    // Lips thin out as they are drawn tight.
    let ring = bell(vec3(0.0, p.y - line, p.z - mid.z), vec3(1.0, 0.42 * r, 1.4 * r)) * smooth(1.25 * wide, 0.8 * wide, x);
    q.z -= 5.0 * k * m.grin * ring;
    // The upper lip rolls up over the teeth.
    let upper = 1.0 - low;
    let lift = bell(vec3(x - 0.45 * wide, p.y - line - 6.0 * k, 0.0), vec3(0.75 * wide, 26.0 * k, 1.0)) * smooth(end.z - 30.0 * k, end.z, p.z);
    q += vec3(0.0, 15.0, -2.5) * k * m.bare * lift * upper;
    let sag = bell(vec3(x - 0.4 * wide, p.y - line + 6.0 * k, 0.0), vec3(0.75 * wide, 20.0 * k, 1.0)) * smooth(end.z - 30.0 * k, end.z, p.z);
    q += vec3(0.0, -9.0, -1.0) * k * m.bare * sag * low;
    // The funnel: out, and in to the middle.
    let funnel = bell(vec3(x * 0.8, p.y - line, 0.7 * (p.z - mid.z)), vec3(0.95 * wide, 0.62 * r, 1.0 * r));
    q.z += 26.0 * k * m.hoot * funnel;
    q.x -= p.x * 0.07 * m.hoot * bell(vec3(0.0, p.y - line, 0.7 * (p.z - end.z)), vec3(1.0, 0.8 * r, 1.4 * r)) * smooth(1.9 * wide, 0.9 * wide, x);
    q.y += (low - 0.5) * -12.0 * k * m.hoot * funnel;
    q.z += 7.0 * k * m.hoot * funnel * low;
    // Brow and scalp.
    let top = h.brow[1];
    let over = smooth(top.y - 1.1 * h.ball, top.y + 0.2 * h.ball, p.y) * smooth(top.z - 120.0 * k, top.z - 20.0 * k, p.z) * smooth(top.y + 110.0 * k, top.y + 30.0 * k, p.y);
    q.y += 7.0 * k * m.brow * over;
    q.z -= 2.5 * k * m.brow * over;
    // Lids slide over the ball.
    let e = at - h.eye;
    if m.blink > 0.0 && e.length() < 2.6 * h.ball && e.z > -0.3 * h.ball {
        let slit = h.slit(at);
        let t = ((x - h.corners[0].x) / (h.corners[1].x - h.corners[0].x)).clamp(0.0, 1.0);
        let base = h.corners[0].y + (h.corners[1].y - h.corners[0].y) * t;
        let shut = base - 0.55 * h.open[1] * (PI * t).sin();
        // Only the lid itself, not the brow that juts out over it.
        let on = smooth(2.3, 1.02, slit) * smooth(1.75, 1.2, e.length() / h.ball) * m.blink;
        let was = q;
        q.y += (h.eye.y + shut - p.y) * on * if p.y > base { 1.0 } else { 0.75 };
        // It stays on the ball.
        let off = vec3(q.x.abs(), q.y, q.z) - h.eye;
        let far = off.length().max(1e-3);
        let want = (was - h.eye * vec3(s, 1.0, 1.0)).length().max(h.ball + 0.8 * k);
        let to = off / far * want;
        q = h.eye * vec3(s, 1.0, 1.0) + to * vec3(s, 1.0, 1.0);
    }
    q
}

/// One muscle: over which places it runs, half its width at both ends and in the middle, how thick it
/// is, how deep it lies, and what makes it work.
struct Slip {
    way: Vec<Vec3>,
    wide: [f32; 3],
    thick: f32,
    deep: f32,
    /// Closed to a ring.
    ring: bool,
    work: fn(&Mien) -> f32,
}

/// Under the skin by so much.
fn sunk(h: &Head, mut p: Vec3, deep: f32) -> (Vec3, Vec3) {
    let e = 2.2 * h.scale;
    let slope = |p: Vec3| vec3(h.far(p + Vec3::X * e) - h.far(p - Vec3::X * e), h.far(p + Vec3::Y * e) - h.far(p - Vec3::Y * e), h.far(p + Vec3::Z * e) - h.far(p - Vec3::Z * e)).normalize_or(Vec3::Z);
    for _ in 0..5 {
        p -= slope(p) * (h.far(p) + deep).clamp(-9.0 * h.scale, 9.0 * h.scale) * 0.85;
    }
    (p, slope(p))
}

fn slips(h: &Head) -> Vec<Slip> {
    let k = h.scale;
    let b = h.ball;
    let e = h.eye;
    let [ci, co] = h.corners;
    let [mid, end] = h.mouth;
    let arch = vec3(1.10 * co.x + 8.0 * k, e.y - 2.2 * b, e.z - 1.2 * b);
    let far_arch = arch.lerp(vec3(0.85 * h.ear.x, e.y - 1.9 * b, h.ear.z + 26.0 * k), 0.45);
    let low_lid = |x: f32| vec3(x, e.y - 2.1 * b, e.z + 0.4 * b);
    let modiolus = end + vec3(3.5 * k, 0.0, -3.0 * k);
    let above = |t: f32, up: f32| vec3(t * end.x, h.lips(t * end.x) + up * k, mid.z + (end.z - mid.z) * t * t);
    let chin = vec3(0.0, end.y - 0.36 * (end.y.abs() + 10.0 * k), 0.72 * mid.z);
    let one = |way: Vec<Vec3>, wide: [f32; 3], thick: f32, deep: f32, work: fn(&Mien) -> f32| Slip { way, wide: wide.map(|w| w * 1.55 * k), thick: thick * 1.35 * k, deep: deep * k, ring: false, work };
    let mut all = vec![
        // Forehead, up to the scalp.
        one(vec![h.brow[1] + vec3(-0.62 * h.brow[1].x, 2.0 * k, 0.0), h.brow[1] + vec3(-0.58 * h.brow[1].x, 34.0 * k, -14.0 * k), h.brow[1] + vec3(-0.50 * h.brow[1].x, 66.0 * k, -46.0 * k)], [11.0, 13.0, 9.0], 2.2, 3.4, |m| m.brow.max(0.0)),
        one(vec![h.brow[1] + vec3(0.02 * h.brow[1].x, 2.0 * k, 0.0), h.brow[1] + vec3(0.0, 34.0 * k, -16.0 * k), h.brow[1] + vec3(-0.05 * h.brow[1].x, 64.0 * k, -50.0 * k)], [11.0, 13.0, 9.0], 2.2, 3.4, |m| m.brow.max(0.0)),
        one(vec![h.brow[1] + vec3(0.52 * h.brow[1].x, -1.0 * k, -4.0 * k), h.brow[1] + vec3(0.50 * h.brow[1].x, 28.0 * k, -26.0 * k), h.brow[1] + vec3(0.40 * h.brow[1].x, 56.0 * k, -60.0 * k)], [9.0, 12.0, 8.0], 2.2, 3.4, |m| m.brow.max(0.0)),
        // Between the brows, and across under them.
        one(vec![vec3(4.0 * k, h.brow[0].y + 8.0 * k, h.brow[0].z), vec3(4.5 * k, h.brow[0].y - 10.0 * k, h.bridge[0].z + 6.0 * k), h.bridge[0].lerp(h.bridge[1], 0.35) + vec3(5.0 * k, 0.0, 6.0 * k)], [5.0, 4.2, 3.0], 1.8, 2.6, |m| (-m.brow).max(0.0)),
        one(vec![vec3(5.0 * k, h.brow[0].y - 3.0 * k, h.brow[0].z), h.brow[1].lerp(h.brow[0], 0.5) + vec3(0.0, 2.0 * k, 2.0 * k), h.brow[1] + vec3(8.0 * k, 5.0 * k, 0.0)], [3.5, 5.0, 2.5], 2.4, 5.0, |m| (-m.brow).max(0.0)),
        // Beside the nose down to its wing and the lip.
        one(vec![vec3(0.75 * ci.x, e.y - 0.5 * b, e.z + 1.0 * b), h.nose[1][0] + vec3(0.75 * h.nose[1][1].x, 0.9 * h.nose[1][1].y, 0.0), above(0.40, 14.0)], [3.0, 4.4, 3.2], 2.2, 2.6, |m| m.bare),
        // From under the eye to the lip.
        one(vec![low_lid(0.80 * e.x), low_lid(0.80 * e.x).lerp(above(0.62, 12.0), 0.5), above(0.58, 10.0)], [6.5, 6.0, 4.0], 2.6, 3.0, |m| m.bare),
        // The lesser and the greater one from the cheekbone.
        one(vec![arch + vec3(-9.0 * k, -1.0 * k, 5.0 * k), arch.lerp(above(0.86, 9.0), 0.5), above(0.82, 8.0)], [3.6, 4.0, 2.8], 2.4, 2.8, |m| 0.5 * m.grin + 0.5 * m.bare),
        one(vec![arch + vec3(2.0 * k, -5.0 * k, -5.0 * k), arch.lerp(modiolus, 0.5), modiolus], [5.4, 5.8, 3.2], 3.4, 3.0, |m| m.grin),
        // Deep, from the bone over the canine to the corner.
        one(vec![vec3(0.62 * end.x, 0.55 * (e.y - 2.0 * b) + 0.45 * end.y, e.z + 0.9 * b), vec3(0.80 * end.x, end.y + 18.0 * k, 0.5 * (end.z + mid.z)), modiolus], [5.0, 4.4, 2.6], 2.4, 6.5, |m| 0.6 * m.bare + 0.4 * m.grin),
        // Back across the cheek.
        one(vec![modiolus + vec3(0.0, -1.0 * k, 0.0), modiolus + vec3(10.0 * k, 3.0 * k, -24.0 * k), far_arch + vec3(0.0, 0.55 * (end.y - far_arch.y), -4.0 * k)], [2.6, 5.0, 6.5], 1.8, 2.6, |m| m.grin),
        // The trumpeter's, in the wall of the cheek.
        one(vec![modiolus + vec3(-1.0 * k, 6.0 * k, -4.0 * k), modiolus + vec3(5.0 * k, 9.0 * k, -28.0 * k), modiolus + vec3(8.0 * k, 12.0 * k, -50.0 * k)], [6.0, 9.0, 9.0], 2.6, 9.0, |m| 0.5 * m.hoot + 0.5 * m.grin),
        one(vec![modiolus + vec3(-1.0 * k, -6.0 * k, -4.0 * k), modiolus + vec3(5.0 * k, -7.0 * k, -28.0 * k), modiolus + vec3(8.0 * k, -4.0 * k, -50.0 * k)], [6.0, 9.0, 9.0], 2.6, 9.0, |m| 0.5 * m.hoot + 0.5 * m.grin),
        // From the corner and the lower lip down to the jaw, and the chin's own.
        one(vec![modiolus, modiolus.lerp(vec3(0.72 * end.x, chin.y - 6.0 * k, 0.55 * chin.z), 0.5) + vec3(2.0 * k, 0.0, 2.0 * k), vec3(0.72 * end.x, chin.y - 6.0 * k, 0.55 * chin.z)], [3.2, 6.0, 9.0], 2.4, 2.6, |m| 0.6 * m.open),
        one(vec![above(0.45, -9.0), above(0.50, -9.0).lerp(vec3(0.55 * end.x, chin.y, 0.8 * chin.z), 0.55), vec3(0.58 * end.x, chin.y - 2.0 * k, 0.8 * chin.z)], [6.5, 7.0, 6.0], 2.2, 4.2, |m| m.bare.max(0.5 * m.open)),
        one(vec![vec3(0.16 * end.x, end.y - 14.0 * k, mid.z - 4.0 * k), vec3(0.17 * end.x, 0.5 * (end.y - 14.0 * k + chin.y), chin.z + 6.0 * k), vec3(0.12 * end.x, chin.y - 4.0 * k, chin.z)], [4.5, 6.5, 5.5], 3.0, 4.0, |m| m.hoot),
        // To the ear.
        one(vec![h.ear + vec3(-2.0 * k, 0.25 * h.ear_size.x, 14.0 * k), h.ear + vec3(-6.0 * k, 0.5 * h.ear_size.x, 34.0 * k), h.brow[2] + vec3(6.0 * k, 12.0 * k, -26.0 * k)], [4.0, 8.0, 5.0], 1.6, 2.8, |m| m.brow.max(0.0)),
        one(vec![h.ear + vec3(-3.0 * k, 0.42 * h.ear_size.x, 0.0), h.ear + vec3(-16.0 * k, 0.9 * h.ear_size.x, 2.0 * k), h.ear + vec3(-34.0 * k, 1.35 * h.ear_size.x, 4.0 * k)], [4.0, 11.0, 13.0], 1.6, 2.8, |m| m.brow.max(0.0)),
    ];
    // Rings round the eye.
    for (i, r) in [1.45f32, 2.0, 2.6, 3.25].into_iter().enumerate() {
        let way = (0..14)
            .map(|j| {
                let a = j as f32 / 14.0 * TAU;
                let c = vec2(0.5 * (ci.x + co.x), 0.5 * (ci.y + co.y));
                let size = vec2(0.5 * (co.x - ci.x), 0.5 * (h.open[0] + h.open[1])) + (r - 1.0) * 0.52 * b;
                let x = c.x + a.cos() * size.x;
                vec3(x.max(0.35 * ci.x), c.y + a.sin() * size.y, e.z + 0.85 * b - 0.02 * (x - c.x).powi(2) / b)
            })
            .collect();
        all.push(Slip { way, wide: [0.30 * b; 3], thick: 0.15 * b, deep: (1.0 + 0.4 * i as f32) * k.max(0.45), ring: true, work: |m| m.blink });
    }
    // And round the mouth, upper and lower lip, from the middle to the corner.
    for (i, up) in [5.0f32, 11.0, 17.5].into_iter().enumerate() {
        for s in [1.0f32, -1.0] {
            let up = up * s * (0.60 + 0.40 * end.x / (63.0 * k)).min(1.4);
            let t = |t: f32| above(t, up * (1.0 - 0.75 * t.powi(3)));
            all.push(one(vec![above(-0.12, up), t(0.10), t(0.35), t(0.60), t(0.84), modiolus + vec3(0.5 * k * i as f32, 0.4 * k * up.signum(), 0.0)], [3.7, 3.9, 2.2], 2.8, 2.0 + 0.3 * i as f32, |m| m.hoot));
        }
    }
    all
}

/// A surface at rest, in millimetres of the head.
struct Sheet {
    tris: Vec<Tri>,
    /// For hair the root that it goes along with.
    roots: Vec<Vec3>,
    /// What part of a slip a face belongs to: which slip, and the middle of each corner's ring.
    rings: Vec<(usize, [Vec3; 3], [f32; 3])>,
    /// Which way out it is there; found once.
    outs: std::sync::OnceLock<Vec<[Vec3; 3]>>,
    jaw: bool,
    still: bool,
}

impl Sheet {
    fn new(tris: Vec<Tri>) -> Self {
        Self { tris, roots: vec![], rings: vec![], outs: std::sync::OnceLock::new(), jaw: false, still: false }
    }
}

fn along(way: &[Vec3], t: f32, ring: bool) -> Vec3 {
    let n = way.len();
    let get = |i: isize| if ring { way[i.rem_euclid(n as isize) as usize] } else { way[i.clamp(0, n as isize - 1) as usize] };
    let x = t * if ring { n as f32 } else { n as f32 - 1.0 };
    let i = (x.floor() as isize).min(if ring { n as isize } else { n as isize - 2 });
    let f = x - i as f32;
    let [p, q, r, s] = [get(i - 1), get(i), get(i + 1), get(i + 2)];
    ((q * 2.0) + (r - p) * f + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f + (q * 3.0 - p - r * 3.0 + s) * f * f * f) * 0.5
}

/// All slips of both sides, as one sheet each.
fn meat(h: &Head, all: &[Slip]) -> Sheet {
    let mut out = Sheet::new(vec![]);
    let made: Vec<(usize, Vec<(Vec<Corner>, Vec3, f32)>)> = std::thread::scope(|scope| {
        let hands: Vec<_> = all
            .iter()
            .enumerate()
            .map(|(i, s)| {
                scope.spawn(move || {
                    const N: usize = 44;
                    let long: f32 = (0..N).map(|j| along(&s.way, j as f32 / N as f32, s.ring).distance(along(&s.way, (j + 1) as f32 / N as f32, s.ring))).sum();
                    let rows = (0..=N)
                        .map(|j| {
                            let t = j as f32 / N as f32;
                            let at = |t: f32| along(&s.way, if s.ring { t.rem_euclid(1.0) } else { t.clamp(0.0, 1.0) }, s.ring);
                            let (p, n) = sunk(h, at(t), s.deep + 0.5 * s.thick);
                            let run = (at(t + 0.02) - at(t - 0.02)).normalize_or(Vec3::Y);
                            let across = run.cross(n).normalize_or(Vec3::X);
                            let wide = if s.ring { s.wide[0] } else if t < 0.5 { s.wide[0] + (s.wide[1] - s.wide[0]) * smooth(0.0, 0.5, t) } else { s.wide[1] + (s.wide[2] - s.wide[1]) * smooth(0.5, 1.0, t) };
                            let end = if s.ring { 1.0 } else { (1.0 - (2.0 * t - 1.0).abs().powi(10)).max(0.0).sqrt() };
                            let row: Vec<Corner> = (0..=20)
                                .map(|u| {
                                    let (sn, cs) = (u as f32 / 20.0 * TAU).sin_cos();
                                    // Flat, with round edges.
                                    let side = sn.signum() * sn.abs().powf(0.8) * wide * (0.55 + 0.45 * end);
                                    let (q, m) = sunk(h, p + across * side, s.deep + 0.5 * s.thick);
                                    let full = 0.5 * s.thick * end.max(0.12) * (0.55 + 0.45 * (1.0 - sn * sn).sqrt());
                                    Corner {
                                        p: q + m * cs * full,
                                        n: (m * cs * wide + across * sn * s.thick).normalize_or(m),
                                        colour: vec3(if s.ring { 1.0 } else { smooth(0.0, 0.10, t) * smooth(1.0, 0.93, t) * 0.45 + 0.55 }, 0.0, luck(i as f32, 3.0)),
                                        uv: vec2(side, t * long) * MM / h.scale.sqrt(),
                                    }
                                })
                                .collect();
                            (row, p, t)
                        })
                        .collect();
                    (i, rows)
                })
            })
            .collect();
        hands.into_iter().map(|h| h.join().expect("a muscle")).collect()
    });
    for (i, rows) in made {
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            for w in rows.windows(2) {
                for u in 0..20 {
                    let c = |j: usize, u: usize| {
                        let mut c = w[j].0[u];
                        c.p *= side;
                        c.n *= side;
                        c
                    };
                    let (a, b, d, e) = (c(0, u), c(0, u + 1), c(1, u), c(1, u + 1));
                    let (m, n) = (w[0].1 * side, w[1].1 * side);
                    for (t, r, f) in [([a, b, d], [m, m, n], [w[0].2, w[0].2, w[1].2]), ([b, e, d], [m, n, n], [w[0].2, w[1].2, w[1].2])] {
                        let (t, r, f) = if s < 0.0 { ([t[0], t[2], t[1]], [r[0], r[2], r[1]], [f[0], f[2], f[1]]) } else { (t, r, f) };
                        out.tris.push(Tri { c: t, kind: layers::kind(Tissue::Muscle) });
                        out.rings.push((i, r, f));
                    }
                }
            }
        }
    }
    out
}

/// The sheet with this face on, in metres.
fn posed(h: &Head, s: &Sheet, m: &Mien, all: &[Slip]) -> Vec<Tri> {
    if s.still {
        return s.tris.iter().map(small).collect();
    }
    let outs = s.outs.get_or_init(|| crate::trace::many(s.rings.len(), |k| s.rings[k].1.map(|p| sunk_way(h, p))));
    let hands = std::thread::available_parallelism().map_or(1, usize::from);
    let mut out = s.tris.clone();
    let some = out.len().div_ceil(hands).max(1);
    std::thread::scope(|scope| {
        for (part, tris) in out.chunks_mut(some).enumerate() {
            scope.spawn(move || {
                let gap = |p: Vec3| p.y - h.lips(p.x.abs());
                let mut last: Option<(Vec3, Vec3)> = None;
                for (k, t) in tris.iter_mut().enumerate() {
                    let k = part * some + k;
                    if s.jaw {
                        t.c.iter_mut().for_each(|c| {
                            c.p = dropped(h, c.p, m.open);
                            c.n = Quat::from_rotation_x(0.42 * m.open) * c.n;
                        });
                    } else if let Some(root) = s.roots.get(k) {
                        let by = match last {
                            Some((r, by)) if r == *root => by,
                            _ => moved(h, m, *root, Some(gap(*root) < 0.0)) - *root,
                        };
                        last = Some((*root, by));
                        t.c.iter_mut().for_each(|c| c.p += by);
                    } else {
                        let was = t.c.map(|c| c.p);
                        let below = gap((was[0] + was[1] + was[2]) / 3.0) < 0.0;
                        let e = 0.35 * h.scale;
                        for (i, c) in t.c.iter_mut().enumerate() {
                            let p = c.p;
                            let q = moved(h, m, p, Some(below));
                            // How the skin there turns.
                            let a = c.n.any_orthonormal_vector();
                            let b = c.n.cross(a);
                            let (da, db) = (moved(h, m, p + a * e, Some(below)) - q, moved(h, m, p + b * e, Some(below)) - q);
                            let n = da.cross(db).normalize_or(c.n);
                            c.p = q;
                            c.n = if n.dot(c.n) < -0.2 { c.n } else { n };
                            if let Some((slip, mids, f)) = s.rings.get(k) {
                                // It swells as it works, and its fibres draw it together.
                                let work = (all[*slip].work)(m);
                                let mid = moved(h, m, mids[i], Some(below));
                                let belly = if all[*slip].ring { 1.0 } else { (PI * f[i]).sin() };
                                let off = c.p - mid;
                                let out = off.dot(outs[k][i]);
                                c.p += outs[k][i] * out * 0.75 * work * belly;
                                c.p = mid + (c.p - mid) * (1.0 + 0.06 * work * belly);
                            }
                        }
                    }
                    *t = small(t);
                }
            });
        }
    });
    out
}

/// None of it lies nearer to the outside than `deep`: it would show through a closed lip.
fn within(h: &Head, mut s: Sheet, deep: f32) -> Sheet {
    let old = std::mem::take(&mut s.tris);
    s.tris = crate::trace::many(old.len(), |k| {
        let mut t = old[k];
        for c in &mut t.c {
            for _ in 0..4 {
                let out = h.far(c.p) + deep;
                if out <= 0.0 {
                    break;
                }
                c.p -= sunk_way(h, c.p) * out;
            }
        }
        t
    });
    s
}

/// Out of the head, roughly.
fn sunk_way(h: &Head, p: Vec3) -> Vec3 {
    let e = 3.0 * h.scale;
    vec3(h.far(p + Vec3::X * e) - h.far(p - Vec3::X * e), h.far(p + Vec3::Y * e) - h.far(p - Vec3::Y * e), h.far(p + Vec3::Z * e) - h.far(p - Vec3::Z * e)).normalize_or(Vec3::Z)
}

fn small(t: &Tri) -> Tri {
    let mut t = *t;
    t.c.iter_mut().for_each(|c| c.p *= MM);
    t
}

/// `FRAMES`: a line for each picture with its file, the camera and its target from between the eyes,
/// the height seen, the six numbers of a [`Mien`], and from where to where across the face, in
/// metres to its left, coat and skin are off, and the flesh.
pub fn draw(name: &str, size: (usize, usize), rays: usize) {
    let t0 = std::time::Instant::now();
    let said = |s: &str| println!("{s} {:.1} s", t0.elapsed().as_secs_f32());
    let kind = called(name).expect("a kind we have");
    let build = kind.shape.build();
    let still = (kind.stands)(&build);
    let body = Body::new(build.clone(), &still);
    let h = build.head;
    let k = h.scale;
    let skull = body.bone(0, On::Head);
    let own = |c: &Corner| Corner { p: skull.own(c.p / MM), n: skull.turn.inverse() * c.n, ..*c };
    // Its coat, but only that of head and neck.
    let mut all = Vec::new();
    let f = number("FINE", 1.0);
    primate::clothe(&mut all, &body, kind.pelt, [0.55 * f, 1.0 * f, 1.5 * f, 9.0], number("HAIRS", 900_000.0) as usize);
    let reach = 520.0 * build.size.max(0.35) + 60.0 * k;
    all.iter_mut().for_each(|t| t.c = [0, 1, 2].map(|i| own(&t.c[i])));
    all.retain(|t| t.c[0].p.length() < reach);
    let (hairs, hide): (Vec<Tri>, Vec<Tri>) = all.into_iter().partition(|t| t.kind == primate::HAIR);
    let mut hair = Sheet::new(vec![]);
    let mut last: Option<Tri> = None;
    let mut root = Vec3::ZERO;
    for mut t in hairs {
        if last.is_none_or(|l| !l.c.iter().any(|a| t.c.iter().any(|b| a.p == b.p))) {
            root = (t.c[0].p + t.c[1].p) * 0.5;
        }
        last = Some(t);
        t.kind += OWN;
        hair.tris.push(t);
        hair.roots.push(root);
    }
    let deep = |p: Vec3| {
        // The floor of the slit between the lips is no skin: there the mouth begins.
        let gap = (p.y - h.lips(p.x.abs())).abs();
        gap < 2.4 * k && p.x.abs() < 0.99 * h.mouth[1].x && h.far(p + Vec3::Z * 3.0 * k) < -0.6 * k && p.z > h.mouth[1].z - 34.0 * k
    };
    let skin = Sheet::new(
        hide.into_iter()
            .filter(|t| !t.c.iter().all(|c| deep(c.p)))
            .map(|mut t| {
                t.kind += OWN;
                t
            })
            .collect(),
    );
    said("coat");
    let all = slips(&h);
    let flesh = meat(&h, &all);
    said("muscles");
    // Under them fat and loose tissue, and the big muscles of the jaw; under all of it the bone.
    let (low, high) = (vec3(-150.0, -240.0, -270.0) * k, vec3(150.0, 205.0, 160.0) * k);
    let hollow = |p: Vec3| {
        // Open at the eyes and at the mouth.
        let m = h.local(p);
        let eye = (m - h.eye).length() - 1.25 * h.ball;
        let gap = (p.y - h.lips(m.x)).abs() - 3.0 * k;
        let mouth = gap.max(m.x - 0.97 * h.mouth[1].x).max(h.mouth[1].z - 9.0 * k - m.z);
        (-eye).max(-mouth)
    };
    let solid = |far: &(dyn Fn(Vec3) -> f32 + Sync), cell: f32, what: Tissue| {
        let s = nets(low, high, cell * k, far);
        let c = |i: usize| Corner { p: s.p[i], n: s.n[i], colour: if what == Tissue::Muscle { vec3(1.0, 0.0, 0.4) } else { Vec3::Z }, uv: vec2(s.p[i].z, s.p[i].y) * MM / k.sqrt() };
        s.tris.iter().map(|t| Tri { c: t.map(c), kind: layers::kind(what) }).collect::<Vec<_>>()
    };
    let teeth = h.teeth();
    let under = Sheet::new(solid(&|p| (h.far(p) + 10.5 * k).min(h.skull(p).min(h.jaw(p)) - 1.2 * k).max(hollow(p)).max(h.far(p) + 7.8 * k), 2.2, Tissue::Fat));
    // The same dark, for the inside of the cheeks behind a face with its skin on.
    let mut lining = solid(&|p| (h.far(p) + 6.5 * k).max(hollow(p)), 3.0, Tissue::Tongue);
    lining.iter_mut().for_each(|t| t.kind = MOUTH);
    let lining = Sheet::new(lining);
    let temple = Sheet::new(solid(&|p| h.temple(p).max(1.0 - h.skull(p)), 1.8, Tissue::Muscle));
    let chew = Sheet::new(solid(&|p| h.chew(p).max(1.0 - h.skull(p)), 1.8, Tissue::Muscle));
    let bone = Sheet { still: true, ..Sheet::new(solid(&|p| h.skull(p), 1.4, Tissue::Bone)) };
    let jaw = Sheet { jaw: true, ..Sheet::new(solid(&|p| h.jaw(p), 1.4, Tissue::Bone)) };
    let (n, _) = (teeth.len(), 0);
    let above = Sheet { still: true, ..Sheet::new(solid(&|p| h.bite(p, &teeth[..n / 2]), 0.7, Tissue::Tooth)) };
    let below = Sheet { jaw: true, ..Sheet::new(solid(&|p| h.bite(p, &teeth[n / 2..]), 0.7, Tissue::Tooth)) };
    // Gums, palate and tongue.
    let mid = h.mouth[0];
    let red = |up: f32| {
        let mut all = solid(
            &move |p: Vec3| {
                let m = h.local(p);
                let q = vec3(m.x, p.y - mid.y - up * 17.0 * k, p.z - (mid.z - 54.0 * k));
                let arch = foreplay_fauna::shape::egg(q, vec3(0.80 * h.mouth[1].x, 11.0 * k, 41.0 * k));
                arch.max(h.far(p) + 4.0 * k)
            },
            1.6,
            Tissue::Tongue,
        );
        all.iter_mut().for_each(|t| t.kind = MOUTH);
        all
    };
    let back = |wide: f32, high: f32, deep: f32, low: f32| {
        let mut all = solid(&|p: Vec3| foreplay_fauna::shape::egg(p - vec3(0.0, mid.y - 14.0 * k, mid.z - deep * k), vec3(wide * h.mouth[1].x, high * k, 22.0 * k)).max(h.far(p).min(h.far(p + Vec3::Y * low * k)) + 5.0 * k), 3.0, Tissue::Tongue);
        all.iter_mut().for_each(|t| t.kind = MOUTH);
        Sheet { still: true, ..Sheet::new(all) }
    };
    let throat = back(1.05, 74.0, 98.0, 0.0);
    // Behind whole cheeks it reaches from one to the other: no daylight comes in there.
    let cheeks = {
        let mut s = back(1.3, 120.0, 108.0, 45.0);
        s.tris.iter_mut().for_each(|t| t.kind = DARK);
        s
    };
    let palate = Sheet { still: true, ..Sheet::new(red(1.0)) };
    let floor = within(&h, Sheet { jaw: true, ..Sheet::new(red(-1.0)) }, 7.0 * h.scale);
    let mut tongue = solid(&|p: Vec3| foreplay_fauna::shape::egg(p - vec3(0.0, mid.y - 5.0 * k, mid.z - 44.0 * k), vec3(0.42 * h.mouth[1].x, 9.0 * k, 36.0 * k)), 1.4, Tissue::Tongue);
    tongue.iter_mut().for_each(|t| t.kind = layers::kind(Tissue::Tongue));
    let tongue = within(&h, Sheet { jaw: true, ..Sheet::new(tongue) }, 7.0 * h.scale);
    // Bone and teeth stay under the skin and the lips.
    let tuck = |s: &mut Sheet, deep: f32| {
        s.tris.iter_mut().flat_map(|t| &mut t.c).filter(|c| h.far(c.p) > -deep * k).for_each(|c| c.p = sunk(&h, c.p, deep * k).0);
    };
    let (mut bone, mut jaw, mut above, mut below) = (bone, jaw, above, below);
    tuck(&mut bone, 3.4);
    tuck(&mut jaw, 3.4);
    // Both rows go back as a whole until the lips close over them.
    for (row, deep) in [(&mut above, 2.0), (&mut below, 2.0)] {
        let mut by = 0.0;
        while by < 20.0 {
            let out = row.tris.iter().step_by(7).filter(|t| h.far(t.c[0].p - Vec3::Z * by * k) > -deep * k).count();
            if out * 7 * 100 < row.tris.len() {
                break;
            }
            by += 1.0;
        }
        println!("a row of teeth goes back {by} mm of a gorilla's");
        row.tris.iter_mut().flat_map(|t| &mut t.c).for_each(|c| c.p.z -= by * k);
    }
    // The neck, from the ape's whole inside.
    let rig = foreplay_fauna::primate::game::Rig::standing(kind, &still);
    let [neck_bones, neck_flesh, _] = crate::ape::within(&rig);
    let neck = |all: Vec<Tri>| {
        let tris = all
            .into_iter()
            .map(|mut t| {
                t.c = [0, 1, 2].map(|i| own(&t.c[i]));
                t
            })
            .filter(|t| t.c.iter().all(|c| c.p.length() < reach) && t.c[0].p.z < hinge(&h).z + 30.0 * k)
            .collect();
        Sheet { still: true, ..Sheet::new(tris) }
    };
    let (neck_bones, neck_flesh) = (neck(neck_bones.tris), neck(neck_flesh.tris));
    said("inside");
    println!("{} faces of hair, {} of skin, {} of face muscle", hair.tris.len(), skin.tris.len(), flesh.tris.len());

    let m = |kind: u16, c: &Corner, _: bool, fine: f32| {
        if kind == DARK {
            return Some(Matter { colour: Vec3::splat(0.008), through: Vec3::ZERO, rough: 0.9, gloss: 0.004, n: c.n, film: Vec2::ZERO });
        }
        if kind == MOUTH {
            // The light does not reach far in.
            let shade = (1.0 + 0.25 * noise(c.p / MM * 0.4 / k)) * smooth(mid.z - 100.0 * k, mid.z - 35.0 * k, c.p.z / MM).max(0.05);
            return Some(Matter { colour: vec3(0.26, 0.050, 0.045) * shade, through: Vec3::ZERO, rough: 0.16, gloss: 0.045, n: c.n, film: Vec2::ZERO });
        }
        if kind == OWN + primate::HAIR {
            return Some(Matter { colour: c.colour, through: c.colour * (0.35 + 0.20 * smooth(0.25, 0.6, c.colour.y)), rough: 0.40, gloss: 0.046, n: c.n, film: Vec2::ZERO });
        }
        if kind >= OWN {
            let s = k.sqrt();
            return Some(primate::bare(c.p / MM / s, c, fine / MM / s, 1.0 + 0.7 * smooth(0.85, 1.0, k)));
        }
        slide::matter(kind, c, fine)
    };
    let behind = crate::stride::kept(primate::forest::behind);
    let far_off = Corner { p: Vec3::Y * -50.0, n: Vec3::Y, colour: Vec3::ZERO, uv: Vec2::ZERO };
    let nothing = Tri { c: [far_off; 3], kind: MOUTH };
    let mut scene = Scene::new(vec![nothing], &m, &primate::clearing, &behind, (vec3(0.55, 0.75, 0.95), vec3(4.2, 3.9, 3.4) * 0.85, 0.12));
    let script = std::fs::read_to_string(std::env::var("FRAMES").expect("FRAMES names a file")).expect("the frames");
    for (i, l) in script.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let mut w = l.split_whitespace();
        let out = w.next().expect("a file");
        let n: Vec<f32> = w.map(|v| v.parse().expect("a number")).collect();
        if std::path::Path::new(out).exists() {
            continue;
        }
        // Small heads are looked at from nearer.
        let zoom = k.powf(0.93);
        let (eye, to) = (Vec3::from_slice(&n) * zoom, Vec3::from_slice(&n[3..]) * zoom);
        let far = eye.distance(to);
        let lens = Lens { eye, to, view: n[6] * zoom / far, open: 0.0, focus: far };
        let mien = Mien { open: n[7], hoot: n[8], grin: n[9], bare: n[10], brow: n[11], blink: n[12] };
        let slab = |a: f32, b: f32| Gone::Slab { way: Vec3::X, from: a * zoom, to: b * zoom };
        let (skin_a, skin_b, meat_a, meat_b) = (n[13], n[14], n[15], n[16]);
        // Flesh and bone are seen only where the skin is off.
        let off = Gone::Beyond { way: Vec3::X, from: skin_a * zoom, to: skin_b * zoom };
        let meat_on = if meat_b - meat_a < 1e-3 { off } else { Gone::Beyond { way: Vec3::X, from: skin_a.max(meat_b) * zoom, to: skin_b * zoom } };
        let put_as = |sheets: &[&Sheet], cut: Option<Tissue>, gone: Gone, mien: &Mien| {
            let (mut now, mut was) = (Vec::new(), Vec::new());
            for s in sheets {
                now.extend(posed(&h, s, mien, &all));
                was.extend(s.tris.iter().map(small));
            }
            let mut p = Peel::new(now, was, cut.map(layers::kind));
            p.gone = gone;
            p
        };
        // The ring round a bare eye draws together, but does not crumple over the ball.
        let half = Mien { blink: 0.35 * mien.blink, ..mien };
        let lidless = |sheets: &[&Sheet], cut: Option<Tissue>, gone: Gone| put_as(sheets, cut, gone, &half);
        let put = |sheets: &[&Sheet], cut: Option<Tissue>, gone: Gone| put_as(sheets, cut, gone, &mien);
        scene.peels = vec![
            put(&[&hair], None, slab(skin_a, skin_b)),
            put(&[&skin], None, slab(skin_a, skin_b)),
            put(&[&cheeks], None, slab(skin_a, skin_b)),
            put(&[&above, &below], None, Gone::Nothing),
            put(&[&bone, &jaw, &neck_bones], None, off),
            put(&[&palate, &floor, &tongue, &throat], None, slab(meat_a, meat_b)),
            put(&[&lining], None, slab(skin_a, skin_b)),
            lidless(&[&flesh, &neck_flesh], None, meat_on),
            put(&[&under], None, meat_on),
            put(&[&temple, &chew], None, meat_on),
        ];
        let mut eyes = Vec::new();
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            eye::set(&mut eyes, kind.sight, h.eye * side, [h.gaze() * side, Vec3::NEG_X * s], [h.ball, 0.70 * h.ball], |p| p * MM);
        }
        scene.change(vec![eyes, vec![nothing]]);
        scene.shot = i as u64;
        save(out, &scene.clean(&lens, size, rays), size.0, number("LIGHT", 1.0));
        said(out);
    }
}
