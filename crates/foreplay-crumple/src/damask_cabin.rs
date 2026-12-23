// SPDX-License-Identifier: MPL-2.0
//! The inside of `damask-v2`, drawn from photos of the original: grey leather, a hooded panel of
//! square instruments, a padded roll before the passenger, and a high console that leans up into
//! the dash.

use crate::chassis::Mid;
use crate::damask_v2::ring;
use crate::heavy::letters;
use crate::kit::{Bench, Finish, blob, boxed, ellipse, rod, turned};
use crate::works::{bead, glide};
use crate::shape::{Curve, Mesh, ease};
use crate::stitch;
use crate::tailor::{Bucket, Form, Rest, Sewn, bucket_in, grp, pedals};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

/// A flat board facing the people: `u` to their right, `v` up, `d` toward them.
#[derive(Clone, Copy)]
pub(crate) struct Board {
    pub o: Vec3,
    /// How far its top leans away from them, radians.
    pub lean: f32,
}

impl Board {
    fn q(self) -> Quat { Quat::from_rotation_x(self.lean) }
    pub fn out(self) -> Vec3 { self.q() * Vec3::NEG_Z }
    pub fn at(self, u: f32, v: f32, d: f32) -> Vec3 { self.o + self.q() * Vec3::new(-u, v, -d) }
    pub fn slab(self, [u, v, d]: [f32; 3], half: [f32; 3], r: f32) -> Mesh { boxed(Vec3::ZERO, half, r).turned(self.q()).moved(self.at(u, v, d)) }
    /// A round thing standing on it, as steps of `[out, radius]`.
    pub fn knob(self, u: f32, v: f32, steps: &[[f32; 2]]) -> Mesh { turned(self.at(u, v, 0.0), self.out(), steps, 36) }
    pub fn says(self, text: &str, [u, v]: [f32; 2], tall: f32) -> Mesh { letters(text, tall, tall * 0.15, |x, y| (self.at(u + x, v + y, 0.0), self.out())) }
    /// A mark from one place to another, `wide` across.
    pub fn dash(self, a: Vec2, z: Vec2, wide: f32) -> Mesh {
        let w = (z - a).perp().normalize_or_zero() * wide * 0.5;
        let p = [a - w, a + w, z + w, z - w].map(|p| self.at(p.x, p.y, 0.0012));
        Mesh { points: p.to_vec(), tris: vec![[0, 2, 1], [0, 3, 2]] }
    }
}

/// A scale without a rim: middle, inner and outer radius, first and last angle clockwise from
/// straight up in degrees, how many marks, which are red, where the needle stands.
struct Scale { mid: Vec2, r: [f32; 2], from: f32, to: f32, n: usize, big: usize, red: std::ops::Range<usize>, reads: f32, hand: f32 }

fn scale(on: Board, k: &Scale, white: &mut Mesh, red: &mut Mesh, hands: &mut Mesh) {
    let ray = |t: f32| { let (s, c) = (k.from + (k.to - k.from) * t).to_radians().sin_cos(); Vec2::new(s, c) };
    for i in 0..k.n {
        let d = ray(i as f32 / (k.n - 1) as f32);
        let (from, wide) = if i % k.big == 0 { (k.r[0], 0.0015) } else { (0.5 * (k.r[0] + k.r[1]), 0.0010) };
        let m = on.dash(k.mid + d * from, k.mid + d * k.r[1], wide);
        if k.red.contains(&i) { red.add(&m) } else { white.add(&m) };
    }
    let d = ray(k.reads);
    let lift = Board { o: on.at(0.0, 0.0, 0.003), lean: on.lean };
    // a needle narrowing to its point
    let w = d.perp() * 0.0014;
    let (a, z) = (k.mid - d * 0.004, k.mid + d * k.hand);
    let p = [a - w, a + w, z + w * 0.35, z - w * 0.35].map(|p| lift.at(p.x, p.y, 0.0));
    hands.add(&Mesh { points: p.to_vec(), tris: vec![[0, 2, 1], [0, 3, 2]] });
}

/// The instruments, laid out in the squares of the original panel (0.447 mm to the unit).
fn panel(b: &mut Bench, on: Board) {
    let p = |x: f32, y: f32| Vec2::new((x - 515.0) * 4.47e-4, (366.0 - y) * 4.47e-4);
    let (mut white, mut red, mut hands, mut cards) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    for [x0, y0, x1, y1] in [[45.0f32, 258.0, 157.0, 488.0], [161.0, 246.0, 277.0, 375.0], [161.0, 379.0, 277.0, 488.0], [281.0, 246.0, 512.0, 488.0], [516.0, 246.0, 746.0, 488.0], [750.0, 246.0, 867.0, 366.0], [750.0, 370.0, 867.0, 488.0], [871.0, 258.0, 985.0, 488.0]] {
        let (a, z) = (p(x0, y1), p(x1, y0));
        let m = 0.5 * (a + z);
        cards.add(&on.slab([m.x, m.y, -0.001], [0.5 * (z.x - a.x), 0.5 * (z.y - a.y), 0.0016], 0.0008));
    }
    let say = |t: &str, x: f32, y: f32, tall: f32| on.says(t, p(x, y).to_array(), tall);
    // speed: seventeen marks, a number at every other one
    let (from, to) = (-140.0f32, 122.0f32);
    let place = |mid: Vec2, r: f32, a: f32| { let (s, c) = a.to_radians().sin_cos(); mid + Vec2::new(s, c) * r };
    let mid = p(398.0, 375.0);
    scale(on, &Scale { mid, r: [0.0275, 0.0345], from, to, n: 17, big: 2, red: 10..11, reads: 0.02, hand: 0.036 }, &mut white, &mut red, &mut hands);
    for i in 0..9 {
        let q = place(mid, 0.0425, from + (to - from) * i as f32 / 8.0);
        let m = on.says(&(5 + 10 * i).to_string(), q.to_array(), 0.0064);
        if i == 5 { red.add(&m) } else { white.add(&m) };
    }
    white.add(&say("MPH", 398.0, 460.0, 0.0056));
    // revolutions
    let mid = p(630.0, 370.0);
    let (from, to) = (-122.0f32, 124.0f32);
    scale(on, &Scale { mid, r: [0.0275, 0.0345], from, to, n: 17, big: 2, red: 13..17, reads: 0.10, hand: 0.040 }, &mut white, &mut red, &mut hands);
    for i in 0..9 {
        let q = place(mid, 0.0425, from + (to - from) * i as f32 / 8.0);
        let m = on.says(&(10 * i).to_string(), q.to_array(), 0.0064);
        if i > 6 { red.add(&m) } else { white.add(&m) };
    }
    white.add(&say("RPM", 630.0, 447.0, 0.0056));
    // four small ones, each a quarter turn
    for (x, y, t, tx, side, reads) in [(230.0f32, 357.0f32, "VOLTS", 245.0f32, -1.0f32, 0.62f32), (196.0, 465.0, "TEMP", 247.0, 1.0, 0.45), (826.0, 343.0, "OIL", 781.0, 1.0, 0.18), (772.0, 437.0, "FUEL", 786.0, 1.0, 0.52)] {
        white.add(&say(t, tx, if y < 400.0 { 268.0 } else { 392.0 }, 0.0056));
        let mid = p(x, y);
        let (from, to) = if side < 0.0 { (-72.0f32, -12.0f32) } else { (18.0, 104.0) };
        let k = if x > 800.0 { Scale { mid, r: [0.024, 0.031], from: -84.0, to: -22.0, n: 5, big: 2, red: 0..0, reads, hand: 0.028 } } else { Scale { mid, r: [0.024, 0.031], from, to, n: 5, big: 2, red: if side < 0.0 { 4..5 } else { 0..1 }, reads, hand: 0.028 } };
        scale(on, &k, &mut white, &mut red, &mut hands);
    }
    // the columns of warning lamps
    for (x, y, t) in [(928.0f32, 278.0f32, "LAMBDA"), (928.0, 466.0, "BRAKE"), (101.0, 420.0, "BELT"), (101.0, 466.0, "DOOR")] {
        white.add(&say(t, x, y, 0.0040));
    }
    for y in [325.0f32, 372.0, 418.0] {
        let m = p(928.0, y);
        white.add(&on.dash(m - Vec2::X * 0.005, m + Vec2::X * 0.005, 0.0012)).add(&on.dash(m - Vec2::Y * 0.004, m + Vec2::Y * 0.004, 0.0012));
    }
    let drums = [(398.0f32, 345.0f32), (398.0, 405.0)].iter().fold(Mesh::default(), |m, (x, y)| { let q = p(*x, *y); m.with(&on.slab([q.x, q.y, 0.0], [0.0165, 0.0040, 0.0015], 0.0006)) });
    b.rides("instrument cards", cards, Finish::Dial, 0.5, "dash");
    b.rides("mileage drums", drums, Finish::Black, 0.05, "dash");
    b.rides("instrument marks", white, Finish::White, 0.02, "dash");
    b.rides("instrument red marks", red, Finish::Amber, 0.02, "dash");
    b.rides("instrument hands", hands, Finish::White, 0.02, "dash");
}

/// A tube swept along steps of `[toward the people, in from the edge]` round an outline.
pub(crate) fn hoop(on: Board, line: &[Vec2], half: Vec2, steps: &[[f32; 2]], drop: impl Fn(f32) -> f32) -> Mesh {
    let n = line.len();
    let spine = Curve::new(steps);
    Mesh::grid(steps.len() * 6, n, |s, t| {
        let p = line[(t * n as f32).round() as usize % n];
        let [d, i] = spine.at(spine.len() * s);
        on.at(p.x * (1.0 - i / half.x), p.y * (1.0 - i / half.y) - drop(d), d)
    }).weld(1e-5)
}

/// The dash before the people: a shelf under the glass, and a roll that stands out further before
/// the passenger. `s` runs from the glass over the edge and under.
fn dash_at(form: &Form, shelf: &Curve<2>, s: f32, y: f32) -> Vec3 {
    let [x, z] = shelf.at(shelf.len() * s);
    let near = ease(1.68, 1.80, x) * ease(0.095, 0.120, y);
    // the hide is gathered a little on the roll
    let fold = 0.0011 * ((y * 210.0 + 2.2 * (y * 37.0).sin()).sin() * ((y * 61.0).sin() * 0.5 + 0.5)) * ease(1.79, 1.82, x) * ease(0.655, 0.690, z);
    form.c(x + 0.050 * (y / 0.69).powi(4) - 0.070 * near + fold, y, z)
}

const SEAT: Bucket = Bucket { front: Vec3::ZERO, wide: 0.258, tall: 0.560, lean: 0.245, sewn: Sewn::Along, rest: Rest::Whole, hug: 0.062, kg: 15.0 };

/// Padding of a seat: soft side rolls in a hide of their own, a middle gathered by two rows of
/// stitches, and a wide head rest in one with the back.
fn padding(s: &Bucket) -> Mesh {
    let k = s.tall / 0.55;
    let mut line = vec![[0.010, -0.085], [0.000, -0.040], [0.022, 0.000], [0.070, 0.016], [0.200, 0.000], [0.340, -0.030], [0.440, -0.010]];
    line.extend([[0.16f32, 0.08f32], [0.40, 0.24], [0.72, 0.42], [0.92, 0.505], [1.04, 0.560], [1.18, 0.610]].map(|[a, h]| [0.455 + s.lean * a, h * k]));
    let spine = Curve::new(&line);
    let len = spine.len();
    let at = |t: f32, q: f32, behind: f32| {
        let (u, q) = (len * t, q * 2.0 - 1.0);
        let ([x0, z0], [x1, z1], [x, z]) = (spine.at((u - 0.004).max(0.0)), spine.at((u + 0.004).min(len)), spine.at(u));
        let d = Vec2::new(x1 - x0, z1 - z0).normalize_or_zero();
        let wide = s.wide * (1.0 - 0.05 * ease(0.10, 0.0, t) - 0.05 * ease(0.50, 0.85, t) - 0.34 * ease(0.80, 1.0, t).powf(1.6));
        // the seam between roll and middle curves in toward the front of the cushion
        let seam = 0.60 + 0.16 * ease(0.20, 0.02, t) - 0.05 * ease(0.66, 0.88, t);
        let body = ease(0.97, 0.88, t) * ease(0.02, 0.08, t);
        let roll = s.hug * ease(seam - 0.10, seam + 0.18, q.abs()) * body;
        let stitch = 0.017 * (1.0 - ease(0.0, 0.055, (q.abs() - seam).abs())) * body;
        let y = s.wide * q;
        // hide pulled together by the stitching
        let pull = ease(0.52, 0.10, q.abs()) * body;
        let crease = 0.0035 * pull * ((u * 118.0 + 1.7 * (y * 41.0).sin() + 1.1 * (u * 23.0).sin()).sin() * ease(0.0, 0.05, (y.abs() - 0.022).abs())).max(-0.35);
        let row = 0.0045 * (1.0 - ease(0.0, 0.012, (y.abs() - 0.024).abs())) * body;
        let edge = 0.070 * (1.0 - (1.0 - q.abs().powf(3.6)).max(0.0).sqrt());
        let p = Vec2::new(x, z) + Vec2::new(-d.y, d.x) * (roll - stitch - row + crease - 0.020 * ease(0.90, 1.0, t) - edge * (1.0 - behind) - behind * (0.070 + 0.040 * (1.0 - q.powi(4)) * ease(1.0, 0.94, t)));
        s.front + Vec3::new(wide * q, p.y, -p.x)
    };
    // the front, and the hide over the back of the back
    let back = Mesh::grid(70, 60, |s, t| { let k = 0.50 + 0.50 * s; at(k, t, 1.0) });
    let top = Mesh::grid(6, 60, |s, t| at(1.0, t, 0.0).lerp(at(1.0, t, 1.0), s));
    // the head rest: a broad pillow sitting right on the shoulders
    let [hx, hz] = [0.455 + s.lean * 1.20 + 0.040, 0.668 * k];
    let lean = Quat::from_rotation_x(0.30);
    let pillow = Mesh::grid(50, 90, |a, t| {
        let e = |v: f32, n: f32| v.signum() * v.abs().powf(n);
        let (w, (sn, cs)) = ((a - 0.5) * std::f32::consts::PI, (t * TAU).sin_cos());
        let side = w.cos().max(0.0).powf(0.42);
        s.front + Vec3::new(0.0, hz, -hx) + lean * Vec3::new(0.200 * e(w.sin(), 0.62), 0.098 * e(sn, 0.55) * side * (1.0 - 0.10 * w.sin().powi(4)), 0.056 * e(cs, 0.62) * side)
    });
    Mesh::grid(230, 110, |t, q| at(t, q, 0.0)).with(&back.flipped()).with(&top).with(&pillow)
}

/// The wheel: a thick stitched rim, a wide flat boss, one spoke to each side and one down.
fn wheel(b: &mut Bench, form: &Form) {
    let c = |x: f32, y: f32, z: f32| form.c(x, y, z);
    let on = Board { o: c(2.015, 0.385, 0.742), lean: 0.37 };
    let r = 0.190;
    let rim: Vec<Vec3> = (0..144).map(|i| { let (s, c) = (i as f32 / 144.0 * TAU).sin_cos(); on.at(r * s, r * c, 0.0) }).collect();
    b.lump("steering wheel", Mesh::sweep(&rim, &ellipse(0.0150, 0.0165, 22), true, true, |_| on.out(), |_| 1.0), Finish::Black, 1.4, "steering wheel");
    let boss = [[-0.058, 0.060], [0.058, 0.060], [0.094, 0.018], [0.090, -0.022], [0.036, -0.068], [-0.036, -0.068], [-0.090, -0.022], [-0.094, 0.018]];
    let line = ring(&boss, 0.012, 0.006);
    let half = Vec2::new(0.092, 0.064);
    let pad = hoop(on, &line, half, &[[-0.052, 0.012], [-0.040, 0.002], [-0.026, 0.000], [-0.016, 0.003], [-0.0115, 0.010], [-0.0095, 0.024]], |_| 0.0);
    let pad = pad.with(&Mesh::plate(&line.iter().map(|p| on.at(p.x * (1.0 - 0.024 / half.x), p.y * (1.0 - 0.024 / half.y), -0.0095)).collect::<Vec<_>>()));
    // spokes, dished back from the rim and flat across
    let mut arms = Mesh::default();
    for (a, w0, w1) in [(97.0f32, 0.033f32, 0.026f32), (-97.0, 0.033, 0.026), (180.0, 0.031, 0.027)] {
        let (s, k) = a.to_radians().sin_cos();
        let (d, n) = (Vec2::new(s, k), Vec2::new(k, -s));
        arms.add(&Mesh::grid(30, 26, |s, t| {
            let l = 0.050 + (r - 0.050) * s;
            let (q, w) = (t * TAU, w0 + (w1 - w0) * s + 0.010 * ease(0.86, 1.0, s));
            let e = |v: f32| v.signum() * v.abs().powf(0.45);
            let p = d * l + n * (w * e(q.cos()));
            on.at(p.x, p.y, -0.026 * (1.0 - ease(0.25, 1.0, s)) + 0.0085 * e(q.sin()))
        }));
    }
    b.inner("steering wheel spokes", arms, Finish::Black, 0.9, "steering wheel");
    b.inner("horn pad", pad, Finish::Rubber, 0.6, "steering wheel");
    let seam = |a: f32| { let (s, c) = a.sin_cos(); (on.at((r - 0.0158) * s, (r - 0.0158) * c, 0.0), Vec3::ZERO + on.at(-s, -c, 0.0) - on.o) };
    let thread: stitch::Line = (0..=240).map(|i| seam(i as f32 / 240.0 * TAU)).collect();
    b.inner("steering wheel stitches", stitch::stitches(&thread, 0.0065, 0.0006), Finish::Black, 0.02, "steering wheel");
    // the cowl round the column, a stalk to either side, and the column down to the rack
    let back = on.out() * -1.0;
    let (foot, toe) = (c(1.500, 0.370, 0.540), c(0.790, 0.270, 0.330));
    let cowl = Mesh::grid(20, 40, |s, t| {
        let (y, x) = (t * TAU).sin_cos();
        let e = |v: f32| v.signum() * v.abs().powf(0.55);
        let w = 1.0 - 0.10 * s - 0.5 * ease(0.05, 0.0, s) ;
        on.at(0.050 * e(x) * w, -0.010 + 0.040 * e(y) * w, -0.060 - 0.170 * s)
    });
    let stalk = |s: f32| rod(on.o + back * 0.095 + Vec3::X * s * 0.045, on.at(-s * 0.135, 0.004, -0.085), 0.0045).with(&Board { o: on.at(-s * 0.160, 0.006, -0.080), lean: on.lean }.slab([0.0, 0.0, 0.0], [0.030, 0.008, 0.005], 0.003));
    b.lump("steering column", rod(on.o + back * 0.045, foot, 0.022).with(&rod(foot, toe, 0.011)).with(&cowl).with(&stalk(1.0)).with(&stalk(-1.0)), Finish::Black, 5.5, "steering wheel");
}

pub(crate) fn inside(b: &mut Bench, m: &Mid) {
    let form = m.form;
    let c = |x: f32, y: f32, z: f32| form.c(x, y, z);
    b.stage = 5;
    let chair = Bucket { front: c(1.945, 0.400, 0.288), ..SEAT };
    let pad = padding(&chair);
    let mid = chair.front.x;
    let rows = stitch::rows(&pad, |p| (p.x - mid).abs() - 0.024, |p, n| n.y > -0.1 && p.y < 0.72 && p.y > 0.24, 0.0050);
    bucket_in(b, &chair, 0.192, Some(pad));
    b.rides("seat stitches ~", rows, Finish::Lining, 0.02, "seat ~");
    for x in [2.03, 2.32] {
        b.bolt("seat shell ~", "floor tub", c(x, 0.24, 0.205), 8.0);
        b.bolt("seat shell ~", "floor tub", c(x, 0.56, 0.205), 8.0);
    }
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.425 + 1.255 * s, -0.700 + 1.40 * t); c(x, y, m.carpet(x, y) + 0.010) }), Finish::Carpet, 7.0, "floor tub");
    b.rides("rear trim", Mesh::grid(30, 50, |s, t| c(2.690 + 0.040 * s, -0.66 + 1.32 * t, 0.262 + 0.530 * s)), Finish::Carpet, 3.0, "engine bulkhead");

    // carpet over the high sills, and padding along the pillars of the screen
    let step = Curve::new(&[[0.652, 0.215], [0.662, 0.320], [0.684, 0.372], [0.730, 0.386], [0.792, 0.372]]);
    b.rides("sill carpet ~", Mesh::grid(60, 24, |s, t| { let [y, z] = step.at(step.len() * t); c(1.500 + 1.120 * s, y, z) }), Finish::Carpet, 1.5, "floor tub");
    let post: Vec<Vec3> = crate::shape::path(&m.pillar.map(|p| form.tuck(c(p[0], p[1], p[2]), 0.052)), 0.02);
    b.rides("pillar lining ~", Mesh::sweep(&post, &ellipse(0.028, 0.016, 24), true, false, |_| Vec3::X, |_| 1.0), Finish::Fascia, 0.4, "screen pillar ~");
    b.rides("kick panel ~", Mesh::grid(20, 14, |s, t| c(1.470 + 0.235 * s, 0.700 + 0.014 * s, 0.300 + 0.505 * t)), Finish::Leather, 0.5, "hinge post ~");

    // shelf and roll
    let shelf = Curve::new(&[[1.500, 0.806], [1.600, 0.822], [1.700, 0.824], [1.775, 0.814], [1.818, 0.800], [1.846, 0.774], [1.854, 0.735], [1.846, 0.695], [1.820, 0.664], [1.770, 0.650], [1.690, 0.645], [1.600, 0.640]]);
    let at = |s: f32, y: f32| dash_at(&form, &shelf, s, y);
    b.sheet("dash", Mesh::grid(76, 200, |s, t| at(s, -0.690 + 1.38 * t)), Finish::Leather, 3.0, 7.0, &grp());
    // the ends turn in toward the doors' posts
    let cap = |y: f32| Mesh::grid(40, 6, |s, t| at(s, y).lerp(c(1.690, y + 0.012 * y.signum(), 0.735), t));
    b.rides("dash ends", cap(0.690).with(&cap(-0.690)), Finish::Leather, 0.5, "dash");
    let lid = Mesh::grid(24, 50, |s, t| at(0.075 + 0.310 * s, -0.590 + 0.400 * t) + Vec3::Y * 0.0045);
    let edge = crate::tailor::line(&crate::works::rim_of(&lid.clone().moved(Vec3::NEG_Y * 0.0035), 260), 0.0016, 0.0016);
    b.rides("glove box lid", lid.hem(0.002, 0.005, |_| true), Finish::Leather, 0.8, "dash");
    b.rides("glove box edge", edge, Finish::Black, 0.05, "dash");
    b.rides("glove box latch", boxed(at(0.32, -0.390) + Vec3::Y * 0.007, [0.026, 0.003, 0.013], 0.002).with(&boxed(at(0.32, -0.390) + Vec3::Y * 0.010, [0.019, 0.002, 0.008], 0.001)), Finish::Black, 0.1, "dash");
    // holes over the speakers, outlets for the screen, and a round vent at either end
    let holes = (0..9).flat_map(|i| (0..7).map(move |j| (i, j))).filter(|(i, j)| Vec2::new((*i as f32 - 4.0) / 4.6, (*j as f32 - 3.0) / 3.6).length() < 1.0).fold(Mesh::default(), |m, (i, j)| m.with(&turned(at(0.13 + 0.021 * j as f32, 0.555 + 0.0095 * i as f32) - Vec3::Y * 0.0006, Vec3::Y, &[[0.0, 0.0023], [0.0010, 0.0023], [0.0011, 0.0]], 12)));
    b.rides("speaker holes ~", holes, Finish::Black, 0.02, "dash");
    let slot = |y0: f32, y1: f32| bead(&(0..=12).map(|i| at(0.030, y0 + (y1 - y0) * i as f32 / 12.0) + Vec3::Y * 0.002).collect::<Vec<_>>(), 0.013, 0.004, false);
    b.rides("screen outlets", slot(0.14, 0.40).with(&slot(-0.10, 0.10)).with(&slot(-0.40, -0.14)), Finish::Black, 0.3, "dash");
    for (n, y, x) in [("left", 0.612f32, 1.822f32), ("right", -0.612, 1.880)] {
        let o = c(x, y, 0.722);
        let bar = c(x + 0.004, y - 0.032, 0.722);
        b.rides(&format!("face vent {n}"), turned(o, Vec3::new(-0.14 * y.signum(), 0.05, -0.98), &[[-0.030, 0.0445], [0.010, 0.0440], [0.0135, 0.0400], [0.0100, 0.0365], [-0.022, 0.0330], [-0.026, 0.0]], 48).with(&rod(bar, c(x + 0.004, y + 0.032, 0.722), 0.0022)), Finish::Black, 0.3, "dash");
    }

    // the hood over the instruments
    let on = Board { o: c(1.838, 0.385, 0.800), lean: 0.20 };
    let outline = ring(&[[-0.246, 0.074], [0.246, 0.074], [0.262, -0.030], [0.226, -0.080], [-0.226, -0.080], [-0.262, -0.030]], 0.036, 0.008);
    let half = Vec2::new(0.255, 0.077);
    let lower = |d: f32| 0.045 * ease(-0.03, -0.24, d);
    let hood = hoop(on, &outline, half, &[[-0.235, 0.010], [-0.140, 0.004], [-0.050, 0.000], [0.006, 0.000], [0.016, 0.003], [0.020, 0.009], [0.018, 0.015], [0.010, 0.0185], [-0.004, 0.0200]], lower);
    b.rides("binnacle", hood, Finish::Leather, 1.5, "dash");
    b.rides("binnacle throat", hoop(on, &outline, half, &[[-0.003, 0.0202], [-0.015, 0.0205], [-0.034, 0.0215], [-0.036, 0.040], [-0.036, 0.0765]], |_| 0.0), Finish::Black, 0.6, "dash");
    panel(b, Board { o: on.at(0.0, -0.001, -0.033), lean: 0.20 });
    b.rides("lamp switches", (0..2).fold(Mesh::default(), |m, i| m.with(&on.slab([0.190 + 0.026 * i as f32, -0.105, -0.010], [0.011, 0.014, 0.006], 0.002))), Finish::Black, 0.1, "dash");
    wheel(b, &form);
    b.bolt_once("steering column", "dash", c(1.760, 0.38, 0.645), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.440, 0.36, 0.520), 6.0);
    b.weld("dash", "scuttle upper beam", 0.17, 0.12, 5.0);
    console(b, &form);

    pedals(b, c(1.590, 0.300, 0.330), 3, 0.085, "front bulkhead");
    b.rides("hand brake", rod(c(2.300, 0.668, 0.300), c(2.090, 0.668, 0.372), 0.009).with(&rod(c(2.120, 0.668, 0.362), c(1.985, 0.668, 0.408), 0.0135)), Finish::Black, 0.8, "floor tub");
    b.lump("heater box", boxed(c(1.335, -0.12, 0.580), [0.190, 0.080, 0.070], 0.02), Finish::Black, 9.0, "heater box");
    b.bolt_once("heater box", "front bulkhead", c(1.420, 0.02, 0.580), 6.0);
    b.bolt_once("heater box", "front bulkhead", c(1.420, -0.26, 0.580), 6.0);
    b.rides("headlining", Mesh::grid(40, 30, |s, t| {
        // turned up at the sides, round the edge of the opening
        let q = 2.0 * t - 1.0;
        c(2.060 + 0.79 * s, 0.216 * q, 1.076 - 0.02 * (2.0 * s - 1.0).powi(2) + 0.030 * ease(0.90, 1.0, q.abs()))
    }), Finish::Fascia, 1.0, "roof backbone");
    b.rides("header lining", Mesh::grid(14, 50, |s, t| { let y = 0.520 * (2.0 * t - 1.0); form.top(1.965 + 0.100 * s + 0.150 * (y / 0.80).abs().powf(2.2), y, -0.050 - 0.012 * (std::f32::consts::PI * s).sin()) }), Finish::Fascia, 0.6, "screen header");
    behind(b, &form);
    let glass = Board { o: c(2.030, 0.0, 1.022), lean: 0.12 };
    b.rides("mirror", glass.slab([0.0, 0.0, 0.0], [0.112, 0.029, 0.010], 0.010).with(&rod(c(2.035, 0.0, 1.035), c(2.045, 0.0, 1.082), 0.007)), Finish::Black, 0.4, "screen header");
    b.rides("mirror face", glass.slab([0.0, 0.0, 0.0105], [0.105, 0.0235, 0.0010], 0.0008), Finish::Mirror, 0.05, "screen header");
}

/// What closes the cabin behind the seats: trim round the back of the door opening, the lining of the
/// roof there, and a carpeted shelf up to the glass, over the engine.
fn behind(b: &mut Bench, form: &Form) {
    let c = |x: f32, y: f32, z: f32| form.c(x, y, z);
    let edge = |z: f32| glide(&[[0.200, 2.510], [0.326, 2.512], [0.525, 2.692], [0.752, 2.852], [0.870, 2.884], [1.000, 2.872]], z) + 0.012;
    let trim = Mesh::grid(60, 40, |s, t| {
        let z = 0.250 + 0.765 * s;
        let (jamb, back) = (ease(0.0, 0.30, t), ((t - 0.30) / 0.70).max(0.0));
        let x = edge(z);
        form.side(x + (2.965 - x).max(0.05) * back, z, -0.018 - 0.105 * jamb - 0.012 * back.min(1.0))
    });
    b.rides("rear side trim ~", trim, Finish::Fascia, 1.2, "lock post ~");
    // padding round the post itself, which runs on up into the hoop
    let post = |z: f32| glide(&[[0.200, 2.664], [0.470, 2.668], [0.735, 2.712], [0.900, 2.812], [1.000, 2.856]], z);
    let mut line: Vec<Vec3> = (0..=50).map(|i| { let z = 0.250 + 0.745 * i as f32 / 50.0; form.side(post(z), z, -0.078) }).collect();
    // the skin has a crease at the waist, the padding has none
    for _ in 0..14 {
        for i in 1..50 { line[i] = (line[i - 1] + line[i] * 2.0 + line[i + 1]) * 0.25; }
    }
    let round = |t: f32| { let (s, k) = (t * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.62); Vec2::new(0.064 * e(k), 0.060 * e(s)) };
    let around: Vec<Vec2> = (0..36).map(|i| round(i as f32 / 36.0)).collect();
    b.rides("lock post lining ~", Mesh::sweep(&line, &around, true, false, |_| Vec3::X, |_| 1.0), Finish::Fascia, 0.8, "lock post ~");
    // and from it out to the opening
    b.rides("lock post web ~", Mesh::grid(50, 12, |s, t| {
        let z = 0.250 + 0.745 * s;
        form.side(edge(z) + (post(z) - edge(z)) * t, z, -0.060 - 0.030 * t)
    }), Finish::Fascia, 0.4, "lock post ~");
    b.rides("rear headlining", Mesh::grid(20, 60, |s, t| {
        let y = 0.560 * (2.0 * t - 1.0);
        form.top(2.835 + 0.180 * s, y, -0.082 + 0.030 * ease(0.12, 0.0, s))
    }), Finish::Fascia, 0.8, "hoop frame");
    let line = Curve::new(&[[2.728, 0.770], [2.734, 0.800], [2.760, 0.812], [2.900, 0.815], [3.060, 0.826], [3.160, 0.868], [3.420, 0.938]]);
    b.rides("parcel shelf", Mesh::grid(50, 60, |s, t| {
        let [x, z] = line.at(line.len() * s);
        let q = 2.0 * t - 1.0;
        form.tuck(c(x, 0.690 * q, z + 0.050 * ease(0.88, 1.0, q.abs())), 0.070)
    }), Finish::Carpet, 2.5, "engine bulkhead");
}

/// From the dash down between the seats: hide on the sides and round the edge, black in the middle.
fn console(b: &mut Bench, form: &Form) {
    let c = |x: f32, y: f32, z: f32| form.c(x, y, z);
    let ridge = Curve::new(&[[1.780, 0.826], [1.832, 0.822], [1.850, 0.800], [1.878, 0.710], [1.910, 0.606], [1.938, 0.545], [1.985, 0.512], [2.060, 0.500], [2.280, 0.492], [2.300, 0.500], [2.340, 0.508], [2.580, 0.508], [2.660, 0.500]]);
    let len = ridge.len();
    let place = |u: f32, y: f32, h: f32| {
        let ([x0, z0], [x1, z1], [x, z]) = (ridge.at((u - 0.012).max(0.0)), ridge.at((u + 0.012).min(len)), ridge.at(u));
        let d = Vec2::new(x1 - x0, z1 - z0).normalize_or_zero();
        c(x - d.y * h, y, z + d.x * h)
    };
    let x_at = |u: f32| ridge.at(u)[0];
    // the black part lies sunk between padded edges, as far back as the switches
    let sunk = |u: f32| ease(1.846, 1.852, x_at(u)) * ease(2.268, 2.262, x_at(u));
    let half = |u: f32| 0.121 + 0.012 * u / len;
    let skin = Mesh::grid(150, 96, |s, t| {
        let (u, q) = (len * s, t * 2.0 - 1.0);
        let a = q.abs();
        let w = half(u);
        // across the middle, over the padded edge, down the side
        let (y, h) = if a < 0.60 {
            (0.094 * a / 0.60, -0.012 * sunk(u))
        } else if a < 0.80 {
            let k = (a - 0.60) / 0.20;
            let round = (1.0 - (2.0 * k - 1.0).abs().powi(4)).max(0.0).sqrt();
            (0.094 + (w - 0.094) * k, 0.006 * round - 0.012 * sunk(u) * ease(0.10, 0.0, k) - 0.008 * ease(0.92, 1.0, k))
        } else {
            let k = (a - 0.80) / 0.20;
            (w + 0.012 * k, -0.008 - 0.225 * k)
        };
        place(u, y * q.signum(), h)
    });
    b.rides("console", skin.clone(), Finish::Leather, 5.0, "floor tub");
    let (from, to) = (0.082, 1.0);
    let end = (0..200).map(|i| len * i as f32 / 200.0).find(|u| x_at(*u) > 2.258).unwrap_or(len) * to;
    b.rides("console plate", Mesh::grid(80, 20, |s, t| place(from + (end - from) * s, 0.0935 * (2.0 * t - 1.0), -0.0095)), Finish::Black, 1.0, "floor tub");
    let row = |y: f32| -> stitch::Line { (0..=260).map(|i| { let u = 0.075 + (len - 0.10) * i as f32 / 260.0; (place(u, y, 0.0056), Vec3::Y) }).collect() };
    b.rides("console stitches ~", stitch::stitches(&row(0.1125), 0.0060, 0.0006), Finish::Lining, 0.02, "floor tub");

    // the upright part: vents, radio, five knobs
    let mid = place(0.198, 0.0, -0.0095);
    let (top, low) = (place(0.120, 0.0, 0.0), place(0.276, 0.0, 0.0));
    let on = Board { o: mid, lean: (top.z - low.z).atan2(top.y - low.y) };
    let mut stack = Mesh::default();
    for s in [-1.0f32, 1.0] {
        let u = 0.0425 * s;
        stack.add(&bead(&ring(&[[-0.039, -0.025], [0.039, -0.025], [0.039, 0.025], [-0.039, 0.025]], 0.004, 0.006).iter().map(|p| on.at(u + p.x, 0.079 + p.y, 0.002)).collect::<Vec<_>>(), 0.0022, 0.0040, true));
        for i in 0..6 {
            stack.add(&on.slab([u, 0.0615 + 0.0070 * i as f32, 0.001], [0.036, 0.0011, 0.0045], 0.0006));
        }
        for i in 0..4 {
            stack.add(&on.slab([u - 0.024 + 0.016 * i as f32, 0.079, -0.003], [0.0009, 0.023, 0.0035], 0.0005));
        }
    }
    b.rides("face vents", stack, Finish::Black, 0.5, "dash");
    b.rides("radio", on.slab([0.0, 0.022, 0.001], [0.090, 0.0265, 0.0045], 0.0015).with(&on.slab([0.0, 0.024, 0.006], [0.046, 0.018, 0.0020], 0.0012)), Finish::Dial, 1.4, "dash");
    b.rides("radio dial", on.slab([-0.006, 0.030, 0.0080], [0.029, 0.0058, 0.0006], 0.0004), Finish::Amber, 0.05, "dash");
    let keys = (0..6).fold(Mesh::default(), |m, i| m.with(&on.slab([-0.036 + 0.0144 * i as f32, 0.0115, 0.0085], [0.0058, 0.0028, 0.0016], 0.0006)));
    b.rides("radio keys", keys, Finish::Rubber, 0.05, "dash");
    let turn = |u: f32, v: f32, r: f32, point: f32| {
        let (s, k) = point.to_radians().sin_cos();
        let grip = Mesh::block(Vec3::new(r * 0.20, r * 0.94, 0.0065), 0.002).turned(Quat::from_rotation_z(point.to_radians())).turned(Quat::from_rotation_x(on.lean)).moved(on.at(u, v, 0.0125));
        (on.knob(u, v, &[[0.0, r * 1.10], [0.002, r * 1.10], [0.003, r], [0.010, r * 0.95], [0.0115, r * 0.88], [0.012, 0.0]]).with(&grip), Board { o: on.at(u, v, 0.0185), lean: on.lean }.dash(Vec2::new(s, k) * r * 0.25, Vec2::new(s, k) * r * 0.88, 0.0014))
    };
    let (mut knobs, mut marks) = (Mesh::default(), Mesh::default());
    for (u, v, r, p) in [(0.004f32, -0.030f32, 0.0175f32, 12.0f32), (-0.052, -0.066, 0.0195, 118.0), (0.054, -0.066, 0.0175, -40.0)] {
        let (k, m) = turn(u, v, r, p);
        knobs.add(&k);
        marks.add(&m);
    }
    for u in [-0.056f32, 0.058] {
        knobs.add(&on.knob(u, -0.022, &[[0.0, 0.0155], [0.006, 0.0150], [0.0075, 0.0135], [0.0060, 0.0120], [0.0060, 0.0]]));
    }
    for u in [-0.068f32, 0.068] {
        knobs.add(&on.knob(u, 0.022, &[[0.0, 0.0130], [0.008, 0.0125], [0.009, 0.0110], [0.020, 0.0105], [0.0215, 0.0090], [0.022, 0.0]]));
    }
    b.rides("heater knobs", knobs, Finish::Rubber, 0.3, "dash");
    for (i, t) in ["DEF", "HEAT", "VENT", "MAX"].iter().enumerate() {
        marks.add(&on.says(t, [-0.026, -0.016 - 0.0085 * i as f32], 0.0034));
    }
    b.rides("heater marks", marks, Finish::White, 0.02, "dash");
    let arc = |a: f32, z: f32| Mesh::grid(20, 2, |s, t| { let (sn, cs) = (a + (z - a) * s).to_radians().sin_cos(); let r = 0.0225 + 0.0032 * t; on.at(-0.052 + r * sn, -0.066 + r * cs, 0.0012) });
    b.rides("heat scale", arc(-130.0, 0.0), Finish::Red, 0.01, "dash");
    b.rides("cold scale", arc(4.0, 130.0), Finish::BlueLens, 0.01, "dash");

    // lying part: a knob, a clock, the lever, the window switches, the lid and what is let into it
    let flat = |x: f32| (0..400).map(|i| len * i as f32 / 400.0).find(|u| x_at(*u) >= x).unwrap_or(len);
    let p = |x: f32, y: f32, h: f32| place(flat(x), y, h);
    b.rides("mirror switch", turned(p(1.972, 0.050, -0.009), Vec3::new(0.0, 0.93, -0.36), &[[0.0, 0.0215], [0.004, 0.0210], [0.005, 0.0180], [0.013, 0.0170], [0.014, 0.0]], 36), Finish::Rubber, 0.1, "floor tub");
    b.rides("clock", boxed(Vec3::ZERO, [0.024, 0.004, 0.017], 0.002).turned(Quat::from_rotation_x(-0.36)).moved(p(1.972, -0.040, -0.006)), Finish::Dial, 0.1, "floor tub");
    b.rides("gear gate", boxed(p(2.115, 0.0, -0.008), [0.072, 0.0035, 0.082], 0.003), Finish::Rubber, 0.3, "floor tub");
    let (foot, top) = (p(2.120, 0.0, -0.006), p(2.105, 0.0, 0.128));
    b.rides("gear boot", Mesh::grid(60, 64, |a, t| {
        let (s, k) = (t * TAU).sin_cos();
        let e = |v: f32| v.signum() * v.abs().powf(0.55 + 0.45 * a);
        let r = 0.052 * (1.0 - a).powf(1.35) + 0.0095;
        // soft folds, twisting a little as they go up
        let fold = 0.0042 * (1.0 - a) * ((a * 24.0 + 1.3 * (t * TAU * 2.0).sin()).sin() + 0.6 * (t * TAU * 5.0 + a * 6.0).sin());
        foot.lerp(top, 0.74 * a) + Vec3::new(e(k) * (r + fold), 0.0, e(s) * (r * 1.15 + fold))
    }).flipped(), Finish::Rubber, 0.2, "floor tub");
    b.rides("gear lever", rod(foot, top, 0.0050), Finish::Chrome, 0.5, "floor tub");
    b.rides("gear knob", blob(Vec3::splat(0.0225)).moved(top + Vec3::Y * 0.017), Finish::Dial, 0.15, "floor tub");
    let mut keys = Mesh::default();
    for i in 0..5 {
        let y = -0.080 + 0.040 * i as f32;
        keys.add(&boxed(Vec3::ZERO, [0.0175, 0.006, 0.012], 0.003).turned(Quat::from_rotation_x(0.22)).moved(p(2.288, y, 0.004)));
    }
    b.rides("window switches", keys, Finish::Black, 0.2, "floor tub");
    b.rides("console lid", boxed(p(2.445, 0.0, 0.006), [0.120, 0.009, 0.130], 0.006), Finish::Leather, 1.2, "floor tub");
    let tray = p(2.400, 0.0, 0.016);
    let mut ash = boxed(tray, [0.062, 0.0025, 0.040], 0.002);
    for i in 0..6 {
        ash.add(&boxed(tray + Vec3::new(0.052 - 0.021 * i as f32, 0.003, 0.0), [0.0085, 0.0018, 0.033], 0.0012));
    }
    b.rides("ash tray", ash, Finish::Rubber, 0.4, "floor tub");
    b.rides("console pocket", boxed(p(2.625, 0.0, 0.001), [0.092, 0.004, 0.034], 0.003), Finish::Black, 0.2, "floor tub");
    // a flap of the hide's own colour closes the end by the bulkhead
    b.rides("console end", Mesh::grid(8, 20, |s, t| place(len, half(len) * (2.0 * t - 1.0), -0.225 * s)), Finish::Leather, 0.4, "floor tub");
}
