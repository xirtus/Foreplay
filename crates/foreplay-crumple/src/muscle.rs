// SPDX-License-Identifier: MPL-2.0
//! Cabins of American coupes round 1965 to 1970, drawn from photos: vinyl chairs with sewn
//! pleats and welted edges, deep round clocks, pressed spokes, and the dash of `gingham-v2`.

use crate::damask_cabin::{Board};
use crate::damask_v2::ring;
use crate::hardtop::Cut;
use crate::kit::{Bench, Finish, blob, boxed, ellipse, rod};
use crate::shape::{Curve, Mesh, ease, polygon, rounded};
use crate::tailor::{Bucket, Rest, Sewn, mild, pedals};
use crate::works::{bead, glide};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

/// A chair of two pads. Pleats lie in a panel let into each, with a welt round panel and edge.
pub(crate) struct Chair {
    /// Half its width, the length of the cushion, the height of the back and how far that leans.
    pub wide: f32,
    pub long: f32,
    pub tall: f32,
    pub lean: f32,
    /// How far the sides stand up round the person.
    pub hug: f32,
    /// Distance between seams, and whether they run from side to side.
    pub pitch: f32,
    pub across: bool,
    /// Seams cross in diamonds instead.
    pub quilt: bool,
    /// How much narrower the back is at the top, and the height over which it is so.
    pub neck: [f32; 2],
}

/// One pad: `half` its size across and along, `corner` its corners seen from above, `thick` from
/// top to bottom. Gives the pad and its welts, both lying in the plane of x and y and facing z.
fn pad(k: &Chair, half: Vec2, corner: f32, thick: f32, panel: [f32; 4], narrow: impl Fn(f32) -> f32) -> [Mesh; 2] {
    let round = 0.034f32.min(0.45 * thick);
    let (mid, size) = (Vec2::new(panel[0], panel[1]), Vec2::new(panel[2], panel[3]));
    let far = |p: Vec2| rounded(p - mid, size, 0.055);
    let high = |p: Vec2| {
        let d = far(p);
        let puff = |u: f32| 1.0 - (2.0 * (u - u.round()).abs() - 1.0).abs().powf(2.6);
        // foam swells between the seams, and is pulled flat at them
        let swell = if k.quilt { (puff((p.x + 0.72 * p.y) / k.pitch) * puff((p.x - 0.72 * p.y) / k.pitch)).powf(0.55) } else { puff(if k.across { p.y } else { p.x } / k.pitch) };
        let pleat = 0.0075 * swell * ease(0.0, -0.016, d);
        let border = -0.0075 * (1.0 - ease(0.0, 0.011, d.abs()));
        let q = p / half;
        let side = k.hug * ease(0.0, 0.085, d) * ease(0.55, 0.80, q.x.abs());
        let crown = 0.016 * (1.0 - q.y * q.y) - 0.014 * (-(q * q * 3.0).element_sum()).exp();
        let slack = 0.0010 * ((p.x * 47.0 + 2.0 * (p.y * 21.0).sin()).sin() * (p.y * 61.0 + p.x * 17.0).sin()) * ease(0.0, 0.03, d);
        pleat + border + side + crown + slack
    };
    let line = ring(&[[-half.x, -half.y], [half.x, -half.y], [half.x, half.y], [-half.x, half.y]], corner, 0.0085);
    let n = line.len();
    let shrink = |p: Vec2, by: f32| Vec2::new(p.x * (1.0 - by / half.x), p.y * (1.0 - by / half.y));
    let fit = |p: Vec2, h: f32| Vec3::new(p.x * narrow(p.y), p.y, h);
    let flat = 74;
    let rows = flat + 12 + 6;
    let skin = Mesh::grid(rows, n, |s, t| {
        let p = line[(t * n as f32).round() as usize % n];
        let i = (s * rows as f32).round() as usize;
        if i <= flat {
            let q = shrink(p, round) * (i as f32 / flat as f32);
            fit(q, high(q))
        } else if i <= flat + 12 {
            // over the edge
            let a = (i - flat) as f32 / 12.0 * std::f32::consts::FRAC_PI_2;
            let e = shrink(p, round);
            fit(shrink(p, round * (1.0 - a.sin())), high(e) - round * (1.0 - a.cos()))
        } else {
            let z = (i - flat - 12) as f32 / 6.0;
            fit(shrink(p, 0.10 * ease(0.5, 1.0, z)), high(shrink(p, round)) * (1.0 - z) - round - (thick - round) * (z * 2.0).min(1.0))
        }
    }).weld(1e-5);
    // welts: one round the edge, one round the panel
    let edge: Vec<Vec3> = line.iter().map(|p| { let e = shrink(*p, round); fit(shrink(*p, round * 0.29), high(e) - round * 0.29 + 0.0012) }).collect();
    let inner = ring(&[[mid.x - size.x, mid.y - size.y], [mid.x + size.x, mid.y - size.y], [mid.x + size.x, mid.y + size.y], [mid.x - size.x, mid.y + size.y]], 0.075, 0.008);
    let inner: Vec<Vec3> = inner.iter().map(|p| fit(*p, high(*p) + 0.0018)).collect();
    let tube = |l: &[Vec3], r: f32| Mesh::sweep(l, &ellipse(r, r, 10), true, true, |_| Vec3::Z, |_| 1.0);
    [skin, tube(&edge, 0.0034).with(&tube(&inner, 0.0024))]
}

impl Chair {
    /// Padding and welts, for the front edge of the cushion at `front`.
    pub fn sew(&self, front: Vec3) -> [Mesh; 2] {
        let w = self.wide;
        let half = Vec2::new(w, 0.5 * self.long);
        let [a, wa] = pad(self, half, 0.095, 0.125, [0.0, -0.030, w * 0.63, half.y * 0.76], |v| 1.0 - 0.05 * ease(0.0, half.y, v));
        // the cushion rises a little to the front
        let q = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let tip = Quat::from_rotation_x(-0.075);
        let lay = |m: Mesh| m.turned(q).map(|p| Vec3::new(p.x, p.y, p.z)).turned(tip.inverse()).moved(front + Vec3::new(0.0, -0.006, -half.y));
        // its front is the edge toward the dash, +z
        let turn = |m: Mesh| m.map(|p| Vec3::new(-p.x, -p.y, p.z));
        let up = Vec2::new(w, 0.5 * self.tall);
        let [neck, from] = self.neck;
        let [c, wc] = pad(self, up, 0.085, 0.105, [0.0, -0.035, w * 0.63, up.y * 0.76], |v| 1.0 - neck * ease(up.y - from, up.y, v) - 0.04 * ease(-up.y, up.y, v));
        let (sn, cs) = self.lean.sin_cos();
        // up the back, and out of it toward the dash
        let (rise, out) = (Vec3::new(0.0, cs, -sn), Vec3::new(0.0, sn, cs));
        let foot = front + Vec3::new(0.0, -0.045, -(self.long - 0.055));
        let stand = |m: Mesh| m.map(|p| {
            let v = p.y + up.y;
            foot + Vec3::X * p.x + rise * v + out * (p.z + 0.018 * (v / self.tall * std::f32::consts::PI).sin() - 0.030 * ease(0.62 * self.tall, self.tall, v).powi(2))
        });
        [lay(turn(a)).with(&stand(c)), lay(turn(wa)).with(&stand(wc))]
    }

    /// Put both front chairs into the car.
    pub fn fit(&self, b: &mut Bench, k: &Cut, at: [f32; 3], rest: Rest) {
        let front = k.coupe.form.c(at[0], at[1], at[2]);
        let [skin, welts] = self.sew(front);
        let shell = Bucket { front, wide: self.wide * 0.88, tall: self.tall.min(0.545) * 0.86 + 0.031, lean: self.lean * 0.55, sewn: Sewn::Along, rest, hug: 0.0, kg: 15.0 };
        k.chairs(b, at, &shell, Some(skin));
        b.inner("seat welts ~", welts, Finish::Leather, 0.1, "seat ~");
        // the hinge between cushion and back, under a bright cover
        let side = |s: f32| {
            let (sn, cs) = self.lean.sin_cos();
            let foot = front + Vec3::new(s * (self.wide + 0.002), -0.050, -(self.long - 0.020));
            let l = [foot, foot + Vec3::new(0.0, 0.10 * cs, -0.10 * sn - 0.010), foot + Vec3::new(-0.004 * s, 0.30 * cs, -0.30 * sn - 0.012)];
            Mesh::sweep(&crate::shape::path(&l, 0.01), &[[-0.0025, -0.017], [0.0015, -0.017], [0.0025, 0.0], [0.0015, 0.017], [-0.0025, 0.017]].map(Vec2::from), true, false, |_| Vec3::X, |t| 1.0 - 0.25 * t)
        };
        b.inner("seat hinge covers ~", side(1.0).with(&side(-1.0)), Finish::Chrome, 0.3, "seat ~");
    }
}

/// Pressed spokes from `from` to `r`: angles clockwise from straight up, degrees; half their width
/// at boss and rim; round holes, or none; how far the boss lies behind the rim.
pub(crate) fn spokes(on: Board, r: f32, from: f32, list: &[f32], wide: [f32; 2], holes: usize, sunk: f32) -> Mesh {
    let mut all = Mesh::default();
    for a in list {
        let (s, c) = a.to_radians().sin_cos();
        let (d, n) = (Vec2::new(s, c), Vec2::new(c, -s));
        let back = |l: f32| sunk * (1.0 - ease(from, r, l));
        let half = |l: f32| wide[0] + (wide[1] - wide[0]) * (l - from) / (r - from);
        // drawn flat, holes cut, then dished
        let blade = Mesh::grid(90, 16, |s, t| { let l = from + (r - from) * s; Vec3::new((2.0 * t - 1.0) * half(l), l, 0.0) });
        let blade = blade.drop(|p| -(0..holes).map(|i| {
            let l = from + (r - from) * (0.20 + 0.66 * i as f32 / (holes - 1).max(1) as f32);
            half(l) * (0.56 - 0.05 * i as f32) - Vec2::new(p.x, p.y - l).length()
        }).fold(f32::MIN, f32::max));
        all.add(&blade.map(|p| {
            let q = d * p.y + n * p.x;
            // the edges are turned back a little
            on.at(q.x, q.y, -back(p.y) - 0.005 * (p.x / half(p.y)).powi(4))
        }).thick(0.0035));
    }
    all
}

/// The ring one holds, `grip` thick.
pub(crate) fn rim(on: Board, r: f32, grip: [f32; 2]) -> Mesh {
    let l: Vec<Vec3> = (0..160).map(|i| { let (s, c) = (i as f32 / 160.0 * TAU).sin_cos(); on.at(r * s, r * c, 0.0) }).collect();
    Mesh::sweep(&l, &ellipse(grip[0], grip[1], 20), true, true, |_| on.out(), |_| 1.0)
}

/// A deep round clock: middle, radius, first and last angle, number of marks, what is written at
/// how many of them, where the needle stands.
pub(crate) struct Clock<'a> { pub at: [f32; 2], pub r: f32, pub sweep: [f32; 2], pub marks: usize, pub says: &'a [&'a str], pub reads: f32, pub name: &'a str }

/// The faces, marks, hands and rims of some clocks on a board, `deep` behind it.
pub(crate) fn clocks(b: &mut Bench, name: &str, on: Board, list: &[Clock], bezel: Finish, deep: f32, part: &str) {
    let (mut rims, mut faces, mut marks, mut hands, mut caps) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    let low = Board { o: on.at(0.0, 0.0, -deep + 0.0012), lean: on.lean };
    for k in list {
        let [u, v] = k.at;
        let mid = Vec2::new(u, v);
        rims.add(&on.knob(u, v, &[[0.0, k.r * 1.10], [0.004, k.r * 1.085], [0.0055, k.r * 1.03], [0.004, k.r * 0.985], [-deep, k.r * 0.95]]));
        faces.add(&on.knob(u, v, &[[-deep, k.r * 0.97], [-deep, 0.0]]));
        let ray = |t: f32| { let (s, c) = (k.sweep[0] + (k.sweep[1] - k.sweep[0]) * t).to_radians().sin_cos(); Vec2::new(s, c) };
        let each = (k.marks - 1) / (k.says.len().max(2) - 1);
        for i in 0..k.marks {
            let d = ray(i as f32 / (k.marks - 1) as f32);
            let big = i % each.max(1) == 0;
            marks.add(&low.dash(mid + d * k.r * if big { 0.74 } else { 0.81 }, mid + d * k.r * 0.89, k.r * if big { 0.030 } else { 0.016 }));
        }
        for (i, t) in k.says.iter().enumerate() {
            let q = mid + ray(i as f32 / (k.says.len() - 1).max(1) as f32) * k.r * 0.57;
            marks.add(&low.says(t, q.to_array(), k.r * 0.17));
        }
        marks.add(&low.says(k.name, [u, v - k.r * 0.42], k.r * 0.11));
        let d = ray(k.reads);
        let hand = Board { o: on.at(0.0, 0.0, -deep + 0.004), lean: on.lean };
        hands.add(&hand.dash(mid - d * k.r * 0.18, mid + d * k.r * 0.80, k.r * 0.040));
        caps.add(&on.knob(u, v, &[[-deep, k.r * 0.13], [-deep + 0.006, k.r * 0.12], [-deep + 0.007, 0.0]]));
    }
    b.rides(&format!("{name} rims"), rims, bezel, 0.4, part);
    b.rides(&format!("{name} faces"), faces, Finish::Dial, 0.2, part);
    b.rides(&format!("dial {name} figures"), marks, Finish::White, 0.02, part);
    b.rides(&format!("dial {name} hands"), hands, Finish::Red, 0.02, part);
    b.rides(&format!("{name} caps"), caps, Finish::Black, 0.02, part);
}

/// Knobs that stand on a dash: a collar, a stem, and a fluted head with a hollow face.
pub(crate) fn knobs(on: Board, list: &[[f32; 2]], r: f32) -> Mesh {
    list.iter().fold(Mesh::default(), |m, [u, v]| m.with(&on.knob(*u, *v, &[[0.0, r * 1.45], [0.003, r * 1.40], [0.004, r * 0.75], [0.013, r * 0.70], [0.014, r * 0.98], [0.023, r], [0.0245, r * 0.88], [0.0225, r * 0.30], [0.0225, 0.0]])))
}

/// Wheel lump, column and pedals: `on` the plane of the rim.
pub(crate) struct Helm<'a> { pub on: Board, pub r: f32, pub grip: [f32; 2], pub rim: Finish, pub arms: Mesh, pub arms_of: Finish, pub hub: Vec<(&'a str, Mesh, Finish)>, pub cowl: Finish, pub cowl_r: f32, pub stalk: f32 }

impl Helm<'_> {
    pub fn fit(self, b: &mut Bench, k: &Cut, pedal_count: usize) {
        let c = &k.coupe;
        let f = c.form;
        let y = self.on.o.x;
        b.lump("steering wheel", rim(self.on, self.r, self.grip), self.rim, 1.4, "steering wheel");
        b.inner("steering wheel spokes", self.arms, self.arms_of, 0.9, "steering wheel");
        for (n, m, finish) in self.hub {
            b.inner(n, m, finish, 0.3, "steering wheel");
        }
        let o = self.on.o;
        let back = -self.on.out();
        let foot = f.c(c.wall + 0.010, y - 0.005, o.y - (f.r(o).x - c.wall) * 0.42);
        let toe = f.c(f.axle + 0.29, c.rails - 0.085, c.floor + 0.24);
        let r = self.cowl_r;
        // the jacket swells toward the dash and is dished where the wheel turns on it
        let jacket = Mesh::grid(30, 40, |s, t| {
            let (sn, cs) = (t * TAU).sin_cos();
            let w = r * (0.80 + 0.30 * ease(0.0, 0.8, s)) * if s < 0.01 { 0.6 } else { 1.0 };
            let l = 0.062 + 0.175 * s;
            self.on.at(w * cs, w * sn - 0.012 * s, -l)
        });
        let stalk = rod(o + back * 0.095 + Vec3::X * 0.02, self.on.at(-self.stalk, 0.012, -0.070), 0.0036).with(&rod(self.on.at(-self.stalk + 0.028, 0.010, -0.0735), self.on.at(-self.stalk, 0.012, -0.070), 0.0056));
        b.lump("steering column", rod(o + back * 0.045, foot, 0.020).with(&rod(foot, toe, 0.011)).with(&jacket), self.cowl, 5.0, "steering wheel");
        b.inner("turn signal lever", stalk, Finish::Chrome, 0.2, "steering wheel");
        b.bolt_once("steering column", "bulkhead", foot, 9.0);
        b.bolt_once("steering column", "dash", o + back * 0.16, 9.0);
        pedals(b, f.c(c.wall + 0.17, y - 0.115, c.floor + 0.13), pedal_count, 0.115, "bulkhead");
    }
}

/// A flat outline standing a little out of the dash, with its frame.
pub(crate) fn plate(on: Board, line: &[Vec2], d: f32) -> Mesh { Mesh::plate(&line.iter().map(|p| on.at(p.x, p.y, d)).collect::<Vec<_>>()) }
pub(crate) fn frame(on: Board, line: &[Vec2], d: f32, r: [f32; 2]) -> Mesh { bead(&line.iter().map(|p| on.at(p.x, p.y, d)).collect::<Vec<_>>(), r[0], r[1], true) }

/// The cabin of `gingham-v2`: a padded cowl with a brow over each of two sunk panels, a strip of
/// speeds between two round clocks, and a deep three-spoke wheel.
pub(crate) fn gingham(b: &mut Bench, k: &Cut) {
    let c = |x: f32, y: f32, z: f32| k.coupe.form.c(x, y, z);
    Chair { wide: 0.262, long: 0.500, tall: 0.545, lean: 0.36, hug: 0.020, pitch: 0.040, across: false, quilt: false, neck: [0.10, 0.18] }.fit(b, k, [2.060, 0.345, 0.430], Rest::None);
    k.line_floor(b, [2.760, 0.480]);
    let half = 0.640;
    let on = Board { o: c(1.806, 0.0, 0.812), lean: 0.10 };
    let bow = |y: f32| 0.040 * (y / half).abs().powi(9);
    let bay = |mid: f32, grow: f32| {
        let (a, z, h) = (0.230 + grow, 0.214 + grow, 0.049 + grow);
        [[mid - a, h], [mid + a, h], [mid + z, -h], [mid - z, -h]]
    };
    let hollow = |p: Vec3, mid: f32| {
        let q = k.coupe.form.r(p);
        if !(0.745..0.875).contains(&q.z) { return 1.0; }
        polygon(Vec2::new(-p.x, p.y - on.o.y), &cut(&bay(mid, 0.0), 0.026), 0.026)
    };
    // the painted metal, open where the two panels are sunk
    let face = Curve::new(&[[1.600, 0.872], [1.700, 0.890], [1.780, 0.892], [1.797, 0.880], [1.800, 0.868], [1.806, 0.812], [1.812, 0.750], [1.822, 0.732], [1.826, 0.715], [1.818, 0.698], [1.790, 0.688], [1.700, 0.684]]);
    let metal = Mesh::grid(110, 210, |s, t| { let ([x, z], y) = (face.at(face.len() * s), half * (2.0 * t - 1.0)); c(x + bow(y), y, z) });
    b.sheet("dash", metal.drop(|p| hollow(p, -0.345)).drop(|p| hollow(p, 0.360)), Finish::Fascia, 1.0, 8.0, &mild());
    b.weld("dash", "scuttle box", 0.20, 0.10, 6.0);
    b.weld("dash", "hinge post ~", 0.24, 0.05, 7.0);
    // the pad: thick over the panels, drawn back between them
    let brow = |y: f32| ease(0.045, 0.125, (y - 0.008).abs()) * ease(0.655, 0.600, y.abs());
    let cowl = Mesh::grid(60, 200, |s, t| {
        let y = (half + 0.012) * (2.0 * t - 1.0);
        let k = brow(y);
        let line = [[1.545, 0.886], [1.660, 0.908], [1.760 + 0.020 * k, 0.914 + 0.012 * k], [1.812 + 0.030 * k, 0.908 + 0.012 * k], [1.826 + 0.040 * k, 0.894 + 0.006 * k], [1.824 + 0.036 * k, 0.880 - 0.004 * k], [1.804 + 0.010 * k, 0.873 - 0.002 * k], [1.794, 0.876]];
        let line = Curve::new(&line);
        let [x, z] = line.at(line.len() * s);
        c(x + bow(y), y, z)
    });
    b.rides("dash pad", cowl, Finish::FasciaDark, 2.0, "dash");
    // both panels: a bright frame, black walls, a grained black card
    let (mut frames, mut walls, mut cards) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (mid, deep) in [(-0.345f32, 0.020f32), (0.360, 0.012)] {
        let line = ring(&bay(mid, 0.0), 0.030, 0.006);
        frames.add(&frame(on, &line, 0.0015, [0.0032, 0.0032])).add(&frame(on, &ring(&bay(mid, 0.0075), 0.034, 0.006), 0.0008, [0.0012, 0.0016]));
        walls.add(&Mesh::grid(3, line.len(), |s, t| { let p = line[(t * line.len() as f32).round() as usize % line.len()]; on.at(p.x, p.y, -deep * s) }));
        cards.add(&plate(on, &line, -deep));
    }
    b.rides("panel frames", frames, Finish::Chrome, 0.4, "dash");
    b.rides("panel walls", walls, Finish::Black, 0.3, "dash");
    b.rides("panel cards", cards, Finish::Black, 0.8, "dash");
    b.rides("glove box latch", on.knob(0.330, 0.030, &[[-0.012, 0.007], [-0.006, 0.0065], [-0.005, 0.0]]), Finish::Chrome, 0.05, "dash");
    // the speeds in a row, rays under them, three little windows
    let card = Board { o: on.at(-0.345, 0.0, -0.019), lean: on.lean };
    b.rides("speed window", card.slab([0.0, 0.014, 0.0], [0.128, 0.026, 0.0012], 0.0008), Finish::Dial, 0.1, "dash");
    b.rides("speed window frame", frame(card, &ring(&[[-0.129, -0.013], [0.129, -0.013], [0.129, 0.041], [-0.129, 0.041]], 0.003, 0.02), 0.0012, [0.0008, 0.0012]), Finish::Chrome, 0.05, "dash");
    let mut figures = Mesh::default();
    let ink = Board { o: card.at(0.0, 0.0, 0.0016), lean: on.lean };
    for i in 0..=12 {
        let a = (i as f32 - 6.0) / 6.0;
        let u = 0.112 * a * (0.84 + 0.16 * a.abs());
        // tall and narrow, as if drawn by hand
        figures.add(&ink.says(&(10 * i).to_string(), [0.0, 0.0], 0.0075).map(|p| { let d = p - ink.o; ink.at(u + (-d.x) * 0.78, 0.024 + 1.9 * d.y / on.lean.cos(), 0.0) }));
        figures.add(&ink.dash(Vec2::new(u * 0.42, -0.0095), Vec2::new(u * 0.90, 0.0085), 0.0011));
    }
    b.rides("dial speed figures", figures, Finish::White, 0.02, "dash");
    b.rides("dial speed needle", Board { o: ink.at(0.0, 0.0, 0.002), lean: on.lean }.dash(Vec2::new(-0.047, -0.0095), Vec2::new(-0.103, 0.0100), 0.0022), Finish::Red, 0.01, "dash");
    let (mut boxes, mut red, mut black) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (i, u) in [-0.066f32, 0.0, 0.066].iter().enumerate() {
        boxes.add(&frame(card, &ring(&[[u - 0.0155, -0.0385], [u + 0.0155, -0.0385], [u + 0.0155, -0.0215], [u - 0.0155, -0.0215]], 0.002, 0.01), 0.0025, [0.0014, 0.0022]));
        if i == 1 { &mut black } else { &mut red }.add(&card.slab([*u, -0.030, 0.0010], [0.0145, 0.0075, 0.001], 0.0005));
    }
    b.rides("lamp window frames", boxes, Finish::Chrome, 0.05, "dash");
    b.rides("warning lamps", red, Finish::RedLens, 0.02, "dash");
    b.rides("mileage", black, Finish::Dial, 0.02, "dash");
    let round = |u: f32, says, name, reads| Clock { at: [u - 0.345, 0.002], r: 0.0350, sweep: if u < 0.0 { [-140.0, -40.0] } else { [40.0, 140.0] }, marks: 5, says, reads, name };
    clocks(b, "round clock", Board { o: on.at(0.0, 0.0, -0.004), lean: on.lean }, &[round(-0.176, &["E", "F"], "", 0.70), round(0.176, &["C", "H"], "", 0.35)], Finish::Chrome, 0.012, "dash");
    // wireless, heater, and the knobs under the panel
    b.rides("radio", on.slab([0.008, 0.012, 0.002], [0.0530, 0.0245, 0.007], 0.003), Finish::Chrome, 1.4, "dash");
    b.rides("radio face", on.slab([0.008, 0.019, 0.0085], [0.0460, 0.0110, 0.0010], 0.001), Finish::Dial, 0.1, "dash");
    b.rides("radio keys", (0..5).fold(Mesh::default(), |m, i| m.with(&on.slab([0.008 + 0.0185 * (i as f32 - 2.0), -0.0035, 0.0110], [0.0078, 0.0050, 0.0045], 0.0015))), Finish::Chrome, 0.1, "dash");
    let rad = Board { o: on.at(0.008, 0.019, 0.0100), lean: on.lean };
    b.rides("dial radio figures", ["54", "6", "7", "8", "10", "12", "16"].iter().enumerate().fold(Mesh::default(), |m, (i, t)| m.with(&rad.says(t, [-0.037 + 0.0124 * i as f32, 0.002], 0.0044))), Finish::White, 0.01, "dash");
    b.rides("dial radio pointer", rad.dash(Vec2::new(0.011, -0.009), Vec2::new(0.011, 0.009), 0.0012), Finish::Red, 0.01, "dash");
    let skirt = Board { o: c(1.813, 0.0, 0.812 - 0.078), lean: 0.16 };
    b.rides("knobs", knobs(on, &[[-0.066, 0.018], [0.082, 0.018]], 0.0088).with(&knobs(skirt, &[[-0.548, 0.004], [-0.478, 0.004], [-0.152, 0.0]], 0.0100)), Finish::Chrome, 0.3, "dash");
    b.rides("ignition lock", skirt.knob(-0.208, 0.0, &[[0.0, 0.0165], [0.006, 0.0155], [0.007, 0.0100], [0.004, 0.0085], [0.004, 0.0]]).with(&skirt.slab([-0.208, 0.0, 0.012], [0.0014, 0.0085, 0.010], 0.001)), Finish::Chrome, 0.1, "dash");
    b.rides("heater panel", skirt.slab([-0.055, -0.004, 0.0], [0.0400, 0.0170, 0.004], 0.002), Finish::Black, 0.2, "dash");
    b.rides("heater levers", [-0.077f32, -0.055, -0.033].iter().enumerate().fold(Mesh::default(), |m, (i, u)| m.with(&skirt.slab([*u, -0.008 + 0.006 * i as f32, 0.012], [0.0075, 0.0035, 0.009], 0.002))), Finish::Chrome, 0.1, "dash");
    b.rides("ash tray", skirt.slab([0.055, -0.004, 0.0005], [0.0520, 0.0175, 0.003], 0.0025), Finish::Fascia, 0.3, "dash");

    // the wheel: thin and big, three pressed spokes with holes in them, a bell under the boss
    let helm = Board { o: c(1.972, 0.345, 0.822), lean: 0.41 };
    let bell = helm.knob(0.0, 0.0, &[[-0.075, 0.047], [-0.052, 0.050], [-0.034, 0.050], [-0.030, 0.047], [-0.028, 0.040], [-0.026, 0.0385]]);
    let boss = helm.knob(0.0, 0.0, &[[-0.026, 0.0385], [-0.0225, 0.0370], [-0.0220, 0.0260], [-0.0205, 0.0245], [-0.0190, 0.0]]);
    let ring_ = helm.knob(0.0, 0.0, &[[-0.0212, 0.0262], [-0.0185, 0.0250], [-0.0190, 0.0235]]);
    let star = helm.knob(0.0, 0.0, &[[-0.0192, 0.0125], [-0.0172, 0.0115], [-0.0165, 0.0060], [-0.0160, 0.0]]);
    Helm {
        on: helm, r: 0.203, grip: [0.0092, 0.0108], rim: Finish::Fascia, arms: spokes(helm, 0.197, 0.040, &[74.0, -74.0, 180.0], [0.0225, 0.0135], 5, 0.032), arms_of: Finish::Chrome,
        hub: vec![("wheel bell", bell.with(&ring_).with(&star), Finish::Chrome), ("horn pad", boss, Finish::Dial)], cowl: Finish::Fascia, cowl_r: 0.038, stalk: 0.165,
    }.fit(b, k, 3);
    k.overhead(b);
    console(b, k, &[[1.880, 0.440], [1.930, 0.476], [2.040, 0.474], [2.250, 0.462], [2.500, 0.462], [2.680, 0.468], [2.705, 0.430]], 0.082, 2.060, Finish::Chrome);
}

/// The cabin of `paisley-v2`: one long panel of turned metal in a padded hood, full of round clocks,
/// that ends beside the middle; a plain padded side for the passenger; a small thick wheel.
pub(crate) fn paisley(b: &mut Bench, k: &Cut) {
    let c = |x: f32, y: f32, z: f32| k.coupe.form.c(x, y, z);
    Chair { wide: 0.268, long: 0.520, tall: 0.575, lean: 0.38, hug: 0.034, pitch: 0.046, across: true, quilt: false, neck: [0.16, 0.24] }.fit(b, k, [2.310, 0.365, 0.345], Rest::OnPosts);
    k.line_floor(b, [3.050, 0.440]);
    let half = 0.655;
    let hood = |y: f32| ease(-0.158, -0.118, y) * ease(0.654, 0.630, y);
    let driver = [[1.790f32, 0.830f32], [1.890, 0.855], [1.990, 0.863], [2.036, 0.858], [2.052, 0.843], [2.042, 0.830], [2.004, 0.828], [2.000, 0.750], [2.012, 0.672], [2.044, 0.669], [2.054, 0.652], [2.040, 0.618], [1.985, 0.560], [1.870, 0.530]];
    let other = [[1.790f32, 0.830f32], [1.880, 0.852], [1.955, 0.857], [1.993, 0.847], [2.005, 0.830], [2.004, 0.810], [1.997, 0.790], [1.992, 0.740], [1.998, 0.690], [2.012, 0.664], [2.018, 0.645], [2.006, 0.614], [1.965, 0.560], [1.870, 0.530]];
    b.sheet("dash", Mesh::grid(100, 200, |s, t| {
        let y = half * (2.0 * t - 1.0);
        let w = hood(y);
        let keys: Vec<[f32; 2]> = driver.iter().zip(&other).map(|(d, o)| [o[0] + (d[0] - o[0]) * w, o[1] + (d[1] - o[1]) * w]).collect();
        let line = Curve::new(&keys);
        let [x, z] = line.at(line.len() * s);
        c(x + 0.035 * (y / half).abs().powi(9), y, z)
    }), Finish::Leather, 1.2, 9.0, &mild());
    b.weld("dash", "scuttle box", 0.20, 0.10, 6.0);
    b.weld("dash", "hinge post ~", 0.24, 0.05, 7.0);
    // the panel, its frame, and what is let into it
    let on = Board { o: c(2.012, 0.0, 0.750), lean: -0.04 };
    let line = ring(&[[-0.612, 0.071], [0.106, 0.071], [0.106, -0.071], [-0.612, -0.071]], 0.028, 0.006);
    let holes = [([-0.462f32, 0.002f32], 0.0550f32), ([-0.268, 0.002], 0.0550), ([-0.150, 0.036], 0.0245), ([-0.080, 0.036], 0.0245), ([-0.010, 0.036], 0.0245), ([0.060, 0.036], 0.0245)];
    let sheet = Mesh::grid(52, 240, |s, t| Vec3::new(-0.6125 + 0.719 * t, 0.0715 - 0.143 * s, 0.0));
    let sheet = sheet.keep(|p| rounded(Vec2::new(p.x + 0.253, p.y), Vec2::new(0.359, 0.071), 0.022)).drop(|p| holes.iter().map(|(m, r)| p.truncate().distance(Vec2::from(*m)) - r * 1.02).fold(f32::MAX, f32::min));
    b.rides("instrument panel", sheet.map(|p| on.at(p.x, p.y, 0.0)), Finish::Silver, 0.9, "dash");
    b.rides("instrument frame", frame(on, &line, 0.001, [0.0030, 0.0036]), Finish::Black, 0.2, "dash");
    let mut air = Mesh::default();
    let mut dark = on.slab([-0.566, 0.0, 0.0006], [0.0330, 0.0530, 0.0012], 0.0006);
    air.add(&frame(on, &ring(&[[-0.602, 0.056], [-0.530, 0.056], [-0.530, -0.056], [-0.602, -0.056]], 0.006, 0.006), 0.003, [0.0030, 0.0050]));
    for i in 0..9 {
        air.add(&on.slab([-0.566, -0.044 + 0.011 * i as f32, 0.003], [0.0330, 0.0011, 0.0060], 0.0006));
    }
    air.add(&on.slab([-0.566, 0.0, 0.003], [0.0010, 0.050, 0.0045], 0.0006));
    // heater box under the small clocks
    dark.add(&on.slab([-0.072, -0.034, 0.001], [0.0800, 0.0200, 0.0030], 0.002));
    let levers = [(-0.115f32, -0.027f32), (-0.060, -0.041), (-0.022, -0.027)].iter().fold(Mesh::default(), |m, (u, v)| m.with(&on.slab([*u, *v, 0.010], [0.0050, 0.0042, 0.0080], 0.002)));
    let grooves = on.dash(Vec2::new(-0.145, -0.027), Vec2::new(0.0, -0.027), 0.0014).with(&on.dash(Vec2::new(-0.145, -0.041), Vec2::new(0.0, -0.041), 0.0014)).map(|p| p + on.out() * 0.0035);
    let warm = Board { o: on.at(0.0, 0.0, 0.0042), lean: on.lean };
    let words = warm.says("OFF", [-0.137, -0.0195], 0.0042).with(&warm.says("VENT", [-0.100, -0.0195], 0.0042)).with(&warm.says("HEAT", [-0.060, -0.0195], 0.0042)).with(&warm.says("DEF", [-0.018, -0.0195], 0.0042)).with(&grooves);
    b.rides("air vents", air, Finish::Black, 0.4, "dash");
    b.rides("panel blacks", dark, Finish::Dial, 0.3, "dash");
    b.rides("heater levers", levers, Finish::Chrome, 0.1, "dash");
    b.rides("dial heater words", words, Finish::White, 0.01, "dash");
    let big = |u, says, name, reads, marks| Clock { at: [u, 0.002], r: 0.0550, sweep: [-128.0, 128.0], marks, says, reads, name };
    let small = |u, says, name, reads| Clock { at: [u, 0.036], r: 0.0245, sweep: [-60.0, 60.0], marks: 5, says, reads, name };
    clocks(b, "clock", on, &[
        big(-0.462, &["0", "10", "20", "30", "40", "50", "60", "70", "80"], "RPM", 0.10, 33), big(-0.268, &["0", "20", "40", "60", "80", "100", "120", "140", "160"], "MPH", 0.0, 33),
        small(-0.150, &["E", "F"], "FUEL", 0.66), small(-0.080, &["C", "H"], "TEMP", 0.42), small(-0.010, &["0", "80"], "OIL", 0.05), small(0.060, &["8", "18"], "VOLT", 0.45),
    ], Finish::Black, 0.012, "dash");
    b.rides("knobs", knobs(on, &[[-0.365, 0.045], [-0.365, -0.012], [0.052, -0.034]], 0.0090), Finish::Rubber, 0.2, "dash");
    b.rides("knob faces", [[-0.365f32, 0.045f32], [-0.365, -0.012], [0.052, -0.034]].iter().fold(Mesh::default(), |m, [u, v]| m.with(&on.knob(*u, *v, &[[0.0230, 0.0062], [0.0250, 0.0058], [0.0252, 0.0]]))), Finish::Chrome, 0.05, "dash");
    b.rides("lamp window", on.slab([-0.365, -0.048, 0.001], [0.0090, 0.0070, 0.0020], 0.001), Finish::RedLens, 0.02, "dash");
    // the wireless hangs in the padding below
    let low = Board { o: c(2.050, 0.0, 0.636), lean: -0.36 };
    b.rides("radio", low.slab([0.0, 0.0, 0.002], [0.1000, 0.0235, 0.0060], 0.004), Finish::Black, 1.4, "dash");
    b.rides("radio frame", frame(low, &ring(&[[-0.100, 0.0235], [0.100, 0.0235], [0.100, -0.0235], [-0.100, -0.0235]], 0.006, 0.008), 0.0070, [0.0016, 0.0022]), Finish::Chrome, 0.1, "dash");
    b.rides("radio face", low.slab([0.0, 0.0060, 0.0085], [0.0560, 0.0110, 0.0010], 0.001), Finish::Dial, 0.1, "dash");
    b.rides("radio keys", (0..5).fold(Mesh::default(), |m, i| m.with(&low.slab([0.0215 * (i as f32 - 2.0), -0.0125, 0.0100], [0.0092, 0.0040, 0.0040], 0.0014))), Finish::Silver, 0.1, "dash");
    let rad = Board { o: low.at(0.0, 0.0060, 0.0100), lean: low.lean };
    b.rides("dial radio figures", ["55", "6", "7", "8", "10", "12", "14", "16"].iter().enumerate().fold(Mesh::default(), |m, (i, t)| m.with(&rad.says(t, [-0.047 + 0.0134 * i as f32, 0.002], 0.0046))), Finish::White, 0.01, "dash");
    b.rides("dial radio pointer", rad.dash(Vec2::new(0.014, -0.009), Vec2::new(0.014, 0.009), 0.0012), Finish::Red, 0.01, "dash");
    b.rides("radio knobs", knobs(low, &[[-0.080, 0.003], [0.080, 0.003]], 0.0100), Finish::Chrome, 0.2, "dash");
    // before the passenger: a grip, an outlet, the glove box with its lock
    let side = Board { o: c(2.001, -0.390, 0.750), lean: 0.0 };
    let grip: Vec<Vec3> = crate::shape::path(&[side.at(-0.150, 0.052, -0.004), side.at(-0.140, 0.052, 0.028), side.at(-0.110, 0.052, 0.036), side.at(0.110, 0.052, 0.036), side.at(0.140, 0.052, 0.028), side.at(0.150, 0.052, -0.004)], 0.006);
    b.rides("dash grip", bead(&grip, 0.0050, 0.0085, false), Finish::Chrome, 0.3, "dash");
    let lid = ring(&[[-0.185, 0.026], [0.185, 0.026], [0.185, -0.066], [-0.185, -0.066]], 0.012, 0.008);
    b.rides("glove box lid", frame(side, &lid, 0.0015, [0.0012, 0.0014]), Finish::Black, 0.3, "dash");
    b.rides("glove box lock", side.knob(0.0, 0.006, &[[-0.004, 0.0120], [0.006, 0.0110], [0.007, 0.0060], [0.0055, 0.0]]), Finish::Chrome, 0.1, "dash");

    let helm = Board { o: c(2.205, 0.365, 0.755), lean: 0.37 };
    let boss = helm.knob(0.0, 0.0, &[[-0.060, 0.044], [-0.040, 0.050], [-0.020, 0.050], [-0.012, 0.046], [-0.009, 0.038], [-0.0085, 0.030], [-0.0095, 0.028], [-0.0095, 0.0]]);
    let mark = helm.knob(0.0, 0.0, &[[-0.0095, 0.0200], [-0.0070, 0.0190], [-0.0065, 0.0150], [-0.0080, 0.0]]);
    let mut arms = spokes(helm, 0.176, 0.040, &[98.0, -98.0, 180.0], [0.0260, 0.0200], 0, 0.026);
    // a pressed rib down each
    arms.add(&spokes(Board { o: helm.at(0.0, 0.0, 0.0030), lean: helm.lean }, 0.168, 0.048, &[98.0, -98.0, 180.0], [0.0120, 0.0085], 0, 0.026));
    Helm { on: helm, r: 0.185, grip: [0.0148, 0.0152], rim: Finish::Rubber, arms, arms_of: Finish::Brushed, hub: vec![("horn pad", boss, Finish::Rubber), ("horn mark", mark, Finish::Brushed)], cowl: Finish::Black, cowl_r: 0.036, stalk: 0.165 }.fit(b, k, 3);
    k.overhead(b);
    console(b, k, &[[2.050, 0.440], [2.100, 0.482], [2.210, 0.476], [2.440, 0.448], [2.740, 0.444], [2.970, 0.452], [2.990, 0.400]], 0.092, 2.300, Finish::Chrome);
}

/// The cabin of `denim-v2`: high chairs, a wooden panel with two large clocks and four small ones
/// under a long padded shelf, a wheel with a padded wishbone and half a horn ring.
pub(crate) fn denim(b: &mut Bench, k: &Cut) {
    let c = |x: f32, y: f32, z: f32| k.coupe.form.c(x, y, z);
    Chair { wide: 0.268, long: 0.520, tall: 0.760, lean: 0.36, hug: 0.022, pitch: 0.038, across: true, quilt: false, neck: [0.30, 0.26] }.fit(b, k, [2.140, 0.370, 0.445], Rest::None);
    k.line_floor(b, [2.960, 0.500]);
    let half = 0.690;
    let bow = |y: f32| 0.038 * (y / half).abs().powi(8);
    // shelf and lip, the upright face, then a padded roll that is the glove box lid as well
    let line = Curve::new(&[[1.735, 0.915], [1.800, 0.938], [1.880, 0.950], [1.935, 0.946], [1.956, 0.932], [1.954, 0.917], [1.934, 0.908], [1.908, 0.902], [1.900, 0.880], [1.888, 0.812], [1.890, 0.796], [1.922, 0.788], [1.936, 0.768], [1.934, 0.722], [1.918, 0.690], [1.860, 0.640], [1.780, 0.600]]);
    b.sheet("dash", Mesh::grid(110, 160, |s, t| { let ([x, z], y) = (line.at(line.len() * s), half * (2.0 * t - 1.0)); c(x + bow(y), y, z) }), Finish::Black, 1.2, 9.0, &mild());
    b.weld("dash", "scuttle box", 0.20, 0.10, 6.0);
    b.weld("dash", "hinge post ~", 0.24, 0.05, 7.0);
    // the panel before the driver is taller: it covers the roll as well
    let on = Board { o: c(1.946, 0.0, 0.828), lean: 0.20 };
    let line = ring(&[[-0.640, 0.072], [-0.030, 0.072], [-0.030, -0.072], [-0.640, -0.072]], 0.014, 0.006);
    let holes = [([-0.548f32, 0.004f32], 0.0520f32), ([-0.418, 0.004], 0.0520), ([-0.318, 0.036], 0.0245), ([-0.252, 0.036], 0.0245), ([-0.186, 0.036], 0.0245), ([-0.120, 0.036], 0.0245)];
    let sheet = Mesh::grid(52, 210, |s, t| Vec3::new(-0.6405 + 0.611 * t, 0.0725 - 0.145 * s, 0.0));
    let sheet = sheet.keep(|p| rounded(Vec2::new(p.x + 0.335, p.y), Vec2::new(0.305, 0.072), 0.012)).drop(|p| holes.iter().map(|(m, r)| p.truncate().distance(Vec2::from(*m)) - r * 1.02).fold(f32::MAX, f32::min));
    b.rides("instrument panel", sheet.map(|p| on.at(p.x, p.y, 0.0)), Finish::Walnut, 0.9, "dash");
    let side = Mesh::grid(3, line.len(), |s, t| { let p = line[(t * line.len() as f32).round() as usize % line.len()]; on.at(p.x, p.y, -0.050 * s) });
    b.rides("instrument panel sides", side, Finish::Black, 0.5, "dash");
    b.rides("instrument frame", frame(on, &line, 0.001, [0.0022, 0.0030]), Finish::Chrome, 0.2, "dash");
    let big = |u, says, name, reads, marks| Clock { at: [u, 0.004], r: 0.0520, sweep: [-132.0, 132.0], marks, says, reads, name };
    let small = |u, says, name, reads| Clock { at: [u, 0.036], r: 0.0245, sweep: [-58.0, 58.0], marks: 5, says, reads, name };
    clocks(b, "clock", on, &[
        big(-0.548, &["0", "1", "2", "3", "4", "5", "6", "7", "8"], "RPM", 0.10, 33), big(-0.418, &["0", "20", "40", "60", "80", "100", "120", "140"], "MPH", 0.0, 29),
        small(-0.318, &["C", "H"], "TEMP", 0.42), small(-0.252, &["D", "C"], "ALT", 0.55), small(-0.186, &["E", "F"], "FUEL", 0.66), small(-0.120, &["L", "H"], "OIL", 0.05),
    ], Finish::Chrome, 0.012, "dash");
    // rockers in bright frames: two at the door, four under the small clocks
    let (mut frames, mut rockers, mut dots) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (u, v) in [(-0.622f32, 0.034f32), (-0.622, -0.026), (-0.318, -0.026), (-0.268, -0.026), (-0.200, -0.026), (-0.150, -0.026)] {
        frames.add(&frame(on, &ring(&[[u - 0.0125, v - 0.0210], [u + 0.0125, v - 0.0210], [u + 0.0125, v + 0.0210], [u - 0.0125, v + 0.0210]], 0.003, 0.006), 0.0025, [0.0018, 0.0030]));
        let tip = Board { o: on.at(u, v, 0.004), lean: on.lean + 0.20 };
        rockers.add(&tip.slab([0.0, 0.0, 0.0], [0.0105, 0.0185, 0.0050], 0.002));
        dots.add(&tip.slab([0.0, 0.0105, 0.0050], [0.0060, 0.0014, 0.0006], 0.0003));
    }
    b.rides("switch frames", frames, Finish::Chrome, 0.1, "dash");
    b.rides("switches", rockers, Finish::Black, 0.2, "dash");
    b.rides("dial switch marks", dots, Finish::White, 0.01, "dash");
    // middle: wireless above, heater levers below, then wood along the passenger's side
    let mid = Board { o: c(1.896, 0.0, 0.852), lean: 0.17 };
    b.rides("radio", mid.slab([0.070, 0.018, 0.010], [0.0880, 0.0235, 0.0120], 0.003), Finish::Black, 1.4, "dash");
    b.rides("radio frame", frame(mid, &ring(&[[-0.018, -0.0055], [0.158, -0.0055], [0.158, 0.0415], [-0.018, 0.0415]], 0.004, 0.008), 0.0215, [0.0016, 0.0020]), Finish::Chrome, 0.1, "dash");
    let rad = Board { o: mid.at(0.070, 0.024, 0.0230), lean: mid.lean };
    b.rides("radio face", rad.slab([0.0, 0.0, 0.0], [0.0500, 0.0105, 0.0008], 0.0006), Finish::Dial, 0.1, "dash");
    b.rides("radio keys", (0..5).fold(Mesh::default(), |m, i| m.with(&rad.slab([0.0195 * (i as f32 - 2.0), -0.0175, 0.0010], [0.0082, 0.0036, 0.0040], 0.0012))), Finish::Silver, 0.1, "dash");
    let ink = Board { o: rad.at(0.0, 0.0, 0.0012), lean: rad.lean };
    b.rides("dial radio figures", ["54", "6", "7", "8", "10", "12", "14", "16"].iter().enumerate().fold(Mesh::default(), |m, (i, t)| m.with(&ink.says(t, [-0.042 + 0.0120 * i as f32, 0.002], 0.0042))), Finish::White, 0.01, "dash");
    b.rides("dial radio pointer", ink.dash(Vec2::new(-0.012, -0.009), Vec2::new(-0.012, 0.009), 0.0011), Finish::Red, 0.01, "dash");
    b.rides("radio knobs", knobs(Board { o: mid.at(0.0, 0.0, 0.021), lean: mid.lean }, &[[-0.004, 0.020], [0.144, 0.020]], 0.0085), Finish::Chrome, 0.2, "dash");
    let strip = ring(&[[0.176, -0.026], [0.650, -0.026], [0.650, 0.040], [0.176, 0.040]], 0.006, 0.010);
    b.rides("dash veneer", Mesh::grid(6, 60, |s, t| { let u = 0.176 + 0.474 * t; mid.at(u, 0.040 - 0.066 * s, 0.007 + bow(u)) }), Finish::Walnut, 0.4, "dash");
    b.rides("dash veneer frame", bead(&strip.iter().map(|p| mid.at(p.x, p.y, 0.008 + bow(p.x))).collect::<Vec<_>>(), 0.0018, 0.0024, true), Finish::Chrome, 0.1, "dash");
    let roll = Board { o: c(1.9365, 0.0, 0.745), lean: 0.02 };
    b.rides("heater panel", roll.slab([0.066, 0.004, 0.000], [0.0860, 0.0185, 0.0050], 0.003), Finish::Black, 0.3, "dash");
    b.rides("heater keys", (0..5).fold(Mesh::default(), |m, i| m.with(&roll.slab([0.066 + 0.0290 * (i as f32 - 2.0), -0.004, 0.0070], [0.0120, 0.0075, 0.0050], 0.002))), Finish::Silver, 0.1, "dash");
    b.rides("glove box edge", bead(&ring(&[[0.180, -0.034], [0.640, -0.034], [0.640, 0.030], [0.180, 0.030]], 0.010, 0.010).iter().map(|p| roll.at(p.x, p.y, 0.0008 + bow(p.x))).collect::<Vec<_>>(), 0.0012, 0.0012, true), Finish::Black, 0.1, "dash");
    b.rides("glove box lock", roll.knob(0.410, 0.004, &[[-0.004, 0.0130], [0.006, 0.0120], [0.007, 0.0070], [0.0055, 0.0]]), Finish::Chrome, 0.1, "dash");

    // the wheel
    let helm = Board { o: c(2.080, 0.370, 0.838), lean: 0.42 };
    let r = 0.196;
    let mut arms = Mesh::default();
    for a in [68.0f32, -68.0, 180.0] {
        let (s, cs) = a.to_radians().sin_cos();
        let (d, n) = (Vec2::new(s, cs), Vec2::new(cs, -s));
        // a padded arm, broad where they meet
        arms.add(&Mesh::grid(40, 32, |s, t| {
            let l = r * 0.985 * s;
            let (q, w) = (t * TAU, 0.0240 + 0.0230 * ease(0.60, 0.0, s) - 0.004 * ease(0.8, 1.0, s));
            let e = |v: f32| v.signum() * v.abs().powf(0.50);
            let p = d * l + n * (w * e(q.cos()));
            helm.at(p.x, p.y, -0.030 * (1.0 - ease(0.20, 1.0, s)) + 0.0110 * e(q.sin()))
        }));
    }
    let horn: Vec<Vec3> = (0..=90).map(|i| { let a = (70.0 + 220.0 * i as f32 / 90.0f32).to_radians(); let (s, k) = a.sin_cos(); helm.at(0.132 * s, 0.132 * k, -0.010) }).collect();
    let badge = helm.knob(0.0, 0.0, &[[-0.020, 0.0190], [-0.0165, 0.0180], [-0.0155, 0.0150], [-0.0170, 0.0140], [-0.0170, 0.0]]);
    Helm { on: helm, r, grip: [0.0098, 0.0120], rim: Finish::Dial, arms, arms_of: Finish::Rubber, hub: vec![("horn ring", bead(&horn, 0.0038, 0.0038, false), Finish::Chrome), ("wheel badge", badge, Finish::Chrome)], cowl: Finish::Black, cowl_r: 0.040, stalk: 0.165 }.fit(b, k, 3);
    k.overhead(b);
    console(b, k, &[[1.950, 0.500], [1.990, 0.532], [2.080, 0.528], [2.300, 0.512], [2.560, 0.510], [2.780, 0.518], [2.800, 0.470]], 0.096, 2.170, Finish::Walnut);
}

/// `v` drawn in by its rounding, for [`polygon`], which grows it again.
fn cut(v: &[[f32; 2]; 4], by: f32) -> Vec<Vec2> {
    let mid = v.iter().fold(Vec2::ZERO, |a, p| a + Vec2::from(*p)) * 0.25;
    v.iter().map(|p| { let d = Vec2::from(*p) - mid; mid + Vec2::new(d.x - by * d.x.signum(), d.y - by * d.y.signum()) }).collect()
}

/// A long low box between the chairs: ribbed bright top in a frame, black sides, the lever with a
/// handle across it, and a padded lid.
pub(crate) fn console(b: &mut Bench, k: &Cut, ridge: &[[f32; 2]], wide: f32, lever: f32, bright: Finish) {
    let f = k.coupe.form;
    let line = Curve::new(ridge);
    let top = |x: f32| glide(ridge, x);
    b.rides("console", Mesh::grid(80, 48, |s, t| {
        let ([x, h], q) = (line.at(line.len() * s), t * 2.0 - 1.0);
        let a = q.abs();
        let round = ease(0.66, 0.76, a);
        f.c(x, (wide - 0.004 * (1.0 - round)) * (a / 0.70).min(1.0) * q.signum() + 0.010 * ease(0.76, 1.0, a) * q.signum(), h - 0.006 * round - 0.170 * ease(0.72, 1.0, a))
    }), Finish::Black, 4.0, "front floor");
    let (a, z) = (ridge[1][0] + 0.030, ridge[ridge.len() - 1][0] - 0.290);
    let deck = |x: f32, y: f32, h: f32| f.c(x, y, top(x) + h);
    // a wooden deck lies smooth, a metal one is fluted
    let (deep, plate, bright) = if bright == Finish::Walnut { (0.0, Finish::Walnut, Finish::Chrome) } else { (0.0009, Finish::Steel, bright) };
    let flutes = Mesh::grid(40, 121, |s, t| { let y = wide * 0.66 * (2.0 * t - 1.0); deck(a + (z - a) * s, y, 0.0022 + deep * (y * TAU / 0.0068).sin() * ease(wide * 0.66, wide * 0.60, y.abs())) });
    b.rides("console plate", flutes, plate, 0.4, "front floor");
    let edge: Vec<Vec3> = {
        let w = wide * 0.72;
        let side = |s: f32, back: bool| (0..=30).map(move |i| { let t = i as f32 / 30.0; let x = a - 0.006 + (z - a + 0.012) * if back { 1.0 - t } else { t }; (x, w * s) });
        side(1.0, false).chain(side(-1.0, true)).map(|(x, y)| deck(x, y, 0.0025)).collect()
    };
    b.rides("console frame", bead(&edge, 0.0024, 0.0034, true), bright, 0.3, "front floor");
    let foot = deck(lever, 0.0, 0.004);
    let head = foot + Vec3::new(0.0, 0.150, -0.052);
    b.rides("gear gate", boxed(foot, [0.030, 0.006, 0.070], 0.004).with(&Mesh::grid(20, 32, |a, t| { let (s, c) = (t * TAU).sin_cos(); let r = 0.027 * (1.0 - a) + 0.007; foot.lerp(head, 0.32 * a) + Vec3::new(c * r, 0.004, s * r * 1.5) + Vec3::Y * 0.002 * (a * 40.0).sin() * (1.0 - a) }).flipped()), Finish::Rubber, 0.3, "front floor");
    b.rides("gear lever", rod(foot, head, 0.0052).with(&rod(head - Vec3::X * 0.036, head + Vec3::X * 0.036, 0.0088)).with(&blob(Vec3::new(0.0092, 0.0092, 0.0092)).moved(head + Vec3::X * 0.036)).with(&blob(Vec3::splat(0.0092)).moved(head - Vec3::X * 0.036)), Finish::Chrome, 0.6, "front floor");
    let lid = z + 0.145;
    b.rides("console lid", boxed(deck(lid, 0.0, 0.010), [wide * 0.92, 0.016, 0.120], 0.012), Finish::Leather, 0.6, "front floor");
}
