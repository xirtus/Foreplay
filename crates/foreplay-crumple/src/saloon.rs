// SPDX-License-Identifier: MPL-2.0
//! Three boxes and four doors. A saloon is told by the lines it was drawn with: how high the hood,
//! the roof and the boot lid run, how the glass leans, how wide it is and how its nose and tail
//! stand. From those come its skin, the panels cut from it and the cabin; each car then adds its own
//! face, tail, wheels and works.

use crate::family::{self as fam, Body, Chair, Frame, Helm, Leaf, fold, mild, plastic, poly, smooth_min, square};
use crate::kit::{Bench, Finish, blob, boxed, ellipse, rod, turned};
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

type Line = &'static [[f32; 2]];

/// The drawing. `x` runs back from the front of the car, `z` up from the road, `y` out.
#[derive(Clone, Copy)]
pub(crate) struct Lines {
    pub axle: f32,
    pub rear: f32,
    /// Height along the middle: hood and boot lid (carried on under the cabin), and roof.
    pub deck: Line,
    pub roof: Line,
    /// How far hood and roof fall away toward their edges.
    pub crown: [f32; 2],
    /// Foot and head of the windscreen and of the rear window (x, z), and how much each curves.
    pub screen: [[f32; 2]; 2],
    pub back: [[f32; 2]; 2],
    pub bend: [f32; 2],
    /// Half its width along its length, and what height adds to it.
    pub half: Line,
    pub lean: Line,
    /// Where the nose and the tail stand at each height, and how far their corners sweep round.
    pub nose: Line,
    pub tail: Line,
    pub sweep: [f32; 2],
    /// Rounding of the shoulders, of the roof's edge, and of the corners.
    pub round: [f32; 3],

    // ---- cuts ----
    /// Hood: front edge, rear edge, half width at each, and the height its front lip comes down to.
    pub hood: [f32; 5],
    /// Boot lid: front edge, half width, and how far down the tail it reaches.
    pub lid: [f32; 3],
    pub door: Line,
    pub glass: Line,
    pub door2: Line,
    pub glass2: Line,
    /// A small fixed pane behind the rear door (or none).
    pub quarter: Line,
    /// Windscreen and rear window: half width at foot and head.
    pub panes: [[f32; 2]; 2],
    /// Wheel openings: radius, and how flat their tops are.
    pub arch: [[f32; 2]; 2],
    pub hub: f32,
    /// How far the pressed band round each wheel opening stands out.
    pub flare: f32,
    /// The crease along the shoulder: its height at the front, the middle and the tail, and how far
    /// the flank stands out under it.
    pub crease: [f32; 4],
    /// The raised middle of the hood: half its width at the front and the rear, and its height.
    pub ridge: [f32; 3],
    /// Height of the lower edge under the bumpers.
    pub skirt: f32,
    /// Half width of the roof panel, and the belt line.
    pub gutter: f32,
    pub belt: f32,
}

pub(crate) const GAP: f32 = 0.0026;

impl Lines {
    /// Behind the nose, out from the middle, up.
    pub fn r(&self, p: Vec3) -> Vec3 {
        Vec3::new(self.axle - p.z, p.x.abs(), p.y)
    }

    /// Ahead of the windscreen or behind the rear window: positive.
    fn pane(&self, q: Vec3, back: bool) -> f32 {
        let [[x0, z0], [x1, z1]] = if back { self.back } else { self.screen };
        let d = Vec2::new(x1 - x0, z1 - z0).normalize();
        let bend = self.bend[usize::from(back)] * (q.y / 0.65).powi(2) * if back { -1.0 } else { 1.0 };
        let e = Vec2::new(q.x - bend - x0, q.z - z0);
        if back { d.y * e.x - d.x * e.y } else { d.x * e.y - d.y * e.x }
    }

    pub fn skin(&self, p: Vec3) -> f32 {
        let q = self.r(p);
        let slope = |l: Line| { let s = (glide(l, q.x + 0.02) - glide(l, q.x - 0.02)) / 0.04; (1.0 + s * s).sqrt() };
        let deck = (q.z - glide(self.deck, q.x) + self.crown[0] * (q.y / 0.75).powi(2)) / slope(self.deck);
        let roof = q.z - glide(self.roof, q.x) + self.crown[1] * (q.y / 0.60).powi(2);
        let cabin = smooth_max(smooth_max(roof, self.pane(q, false), 0.060), self.pane(q, true), 0.070);
        let top = smooth_min(deck, cabin, 0.012);
        let side = q.y - glide(self.half, q.x) - glide(self.lean, q.z);
        let edge = self.round[0] + (self.round[1] - self.round[0]) * ease(self.belt, self.belt + 0.25, q.z);
        let body = smooth_max(top, side * 0.98, edge);
        let k = (q.y / 0.80).powf(3.2);
        let ends = (glide(self.nose, q.z) + self.sweep[0] * k - q.x).max(q.x - glide(self.tail, q.z) + self.sweep[1] * k);
        smooth_max(body, ends, self.round[2]) - self.relief(p)
    }

    /// What the press adds to the plain shape.
    fn relief(&self, p: Vec3) -> f32 {
        let q = self.r(p);
        let half = glide(self.half, q.x);
        let flank = ease(half - 0.16, half - 0.09, q.y);
        let [a, m, e, deep] = self.crease;
        let z = glide(&[[0.0, a], [self.axle + 0.55 * (self.rear - self.axle), m], [self.rear + 1.2, e]], q.x);
        let within = |k: f32| ease(k, k + 0.35, q.x - self.nose[4][0]) * ease(k, k + 0.35, self.tail[3][0] - q.x);
        let shoulder = deep * ease(z + 0.010, z - 0.003, q.z) * ease(z - 0.30, z - 0.03, q.z) * within(0.02);
        let band = if q.y < 0.56 { 0.0 } else { self.flare * ease(0.064, 0.046, self.wheels(p)) * ease(0.30, 0.42, q.z) };
        let [y0, y1, up] = self.ridge;
        let [x0, x1] = [self.hood[0], self.hood[1]];
        let y = y0 + (y1 - y0) * ((q.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let hood = up * ease(y + 0.014, y - 0.004, q.y) * ease(x0 + 0.01, x0 + 0.16, q.x) * ease(x1 + 0.06, x1 - 0.10, q.x) * ease(0.72, 0.78, q.z);
        flank * shoulder.max(band) + hood
    }

    pub fn wheels(&self, p: Vec3) -> f32 {
        let q = self.r(p);
        if q.y < 0.55 { return 0.1; }
        [[self.axle, self.arch[0][0], self.arch[0][1]], [self.rear, self.arch[1][0], self.arch[1][1]]].iter().map(|[x, k, flat]| {
            let d = Vec2::new((q.x - x).abs(), q.z - self.hub);
            let round = Vec2::new(d.x, d.y.max(0.0) * (1.0 + flat * (d.x / k).min(1.0).powi(2) * 0.0)).length() - k;
            if d.y > 0.0 { smooth_max(round, d.y - k * (1.0 - flat), 0.05) } else { d.x - k + 0.04 * d.y.abs() }
        }).fold(1.0, f32::min)
    }

    pub fn hood(&self, p: Vec3) -> f32 {
        let q = self.r(p);
        let [x0, x1, h0, h1, z] = self.hood;
        if q.x > x1 + 0.30 { return 1.0; }
        let half = h0 + (h1 - h0) * ((q.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        smooth_max(smooth_max(q.y - half, q.x - x1 - 0.050 * (q.y / 0.7).powi(2), 0.030), z - q.z, 0.004)
    }

    pub fn lid(&self, p: Vec3) -> f32 {
        let q = self.r(p);
        let [x0, half, z] = self.lid;
        if q.x < x0 - 0.30 { return 1.0; }
        smooth_max(smooth_max(q.y - half, x0 - 0.045 * (q.y / 0.65).powi(2) - q.x, 0.030), z - q.z, 0.030)
    }

    /// A line drawn on the flank, seen square on.
    pub fn flank(&self, p: Vec3, l: Line, round: f32) -> f32 {
        let q = self.r(p);
        if l.is_empty() || q.y < 0.40 { 1.0 } else { poly(Vec2::new(q.x, q.z), l, round) }
    }

    pub fn glazed(&self, p: Vec3, back: bool) -> f32 {
        let q = self.r(p);
        let k = usize::from(back);
        let [[x0, z0], [x1, z1]] = if back { self.back } else { self.screen };
        let t = (q.z - z0) / (z1 - z0);
        if !(-0.4..1.4).contains(&t) || if back { q.x < x1 - 0.12 } else { q.x > x1 + 0.12 } { return 1.0; }
        let _ = x0;
        let [h0, h1] = self.panes[k];
        let long = Vec2::new(x1 - x0, z1 - z0).length();
        poly(Vec2::new(q.y, t * long), &[[-0.3, 0.030], [h0, 0.036], [h1, long - 0.040], [-0.3, long - 0.032]], 0.045)
    }

    pub fn arches(&self, p: Vec3) -> f32 {
        // the lip rolled round a wheel opening
        0.0045 * ease(0.022, 0.008, self.wheels(p))
    }
}

/// What of the panels differs from car to car.
pub(crate) struct Trim {
    pub inner: Finish,
    pub casing: Finish,
    /// Bright beads round the glass and along the belt.
    pub bright: Finish,
    /// Heights of the strip along the flank at the front, the middle and the tail (0: none), and
    /// half its thickness.
    pub strip: [f32; 4],
    pub strip_: Finish,
    pub handle: Finish,
    pub handles: [[f32; 2]; 2],
    /// The mirror on the door: x, z.
    pub mirror: Option<[f32; 2]>,
    pub mirror_: Finish,
    pub winder: bool,
    /// Bars that part a small pane from the glass of a door (0: front, 1: rear): foot and head.
    pub bars: &'static [(usize, [f32; 2], [f32; 2])],
    pub kg: f32,
    /// Between the bonnet and the front bumper: the panel the lamps and the grille sit in reaches
    /// this far out, and back to this x.
    pub face: [f32; 2],
    /// How far forward of the tail the tail panel begins, and its half width.
    pub stern: [f32; 2],
}

/// Everything painted, and the glass. `face` and `stern` are what is cut out of nose and tail for
/// lamps and grille.
pub(crate) fn panels(b: &mut Bench, o: &Body, l: &Lines, t: &Trim, face: impl Fn(Vec3) -> f32, stern: impl Fn(Vec3) -> f32, press: impl Fn(Vec3) -> f32) -> Mesh {
    let (mild, soft) = (mild(), plastic());
    // ahead of the front wheels and behind the rear ones the metal ends higher than the sills do
    let skirt = |p: Vec3| { let q = l.r(p); (q.z - l.skirt).max((q.x - l.axle).min(l.rear - q.x) + 0.20) };
    let skin = o.skin(0.0100, |p| l.arches(p) + press(p)).drop(|p| l.wheels(p)).drop(skirt);
    let r = |p: Vec3| l.r(p);
    b.stage = 9;
    let [h0, h1, ..] = l.hood;
    let mid = (h0 + h1) * 0.5;
    fam::lid(b, "hood", skin.keep(|p| l.hood(p) + GAP), |p| l.hood(p), |p| { let q = r(p); ((q.y - 0.40 * ((q.x - mid) / (h1 - h0) * 2.0).abs()).abs() - 0.032).min((q.x - mid).abs() - 0.034) }, [11.0 * t.kg, 6.0 * t.kg]);
    b.stage = 8;
    let [d0, half, _] = l.lid;
    fam::lid(b, "boot lid", skin.keep(|p| l.lid(p) + GAP), |p| l.lid(p), |p| { let q = r(p); (q.y - half * 0.42).abs().min((q.x - d0 - 0.36).abs()) - 0.032 }, [9.0 * t.kg, 5.0 * t.kg]);

    let rest = skin.drop(|p| l.hood(p) - GAP).drop(|p| l.lid(p) - GAP).drop(|p| l.flank(p, l.door, 0.020) - GAP).drop(|p| l.flank(p, l.door2, 0.020) - GAP).drop(|p| l.glazed(p, false)).drop(|p| l.glazed(p, true)).drop(|p| l.flank(p, l.quarter, 0.020));
    let lead = l.door[0][0];
    let foot = l.screen[0];
    let cowl = |p: Vec3| { let q = r(p); (q.x - foot[0] - 0.060).max(q.y - l.hood[3] + 0.005).max(l.hood[1] - 0.1 - q.x) };
    let nose = |p: Vec3| { let q = r(p); (q.x - t.face[1]).max(q.y - t.face[0]) };
    let front = |p: Vec3| r(p).x - lead + 0.012 + 0.10 * ease(l.belt - 0.01, l.belt + 0.05, r(p).z);
    b.stage = 7;
    b.sheet("front wing ~", fold(rest.keep(|p| front(p) + GAP).drop(|p| nose(p) - GAP).drop(cowl).drop(&face), 0.002, 0.014), Finish::Paint, 0.9, 6.5 * t.kg, &mild);
    b.stage = 2;
    b.sheet("nose panel", fold(rest.keep(nose).drop(&face), 0.002, 0.014).both(), Finish::Paint, 0.9, 4.0 * t.kg, &mild);
    let shell = rest.drop(front).drop(cowl);
    let top = |p: Vec3| { let q = r(p); (q.y - l.gutter).max(l.belt + 0.20 - q.z) };
    b.sheet("roof", fold(shell.keep(top), 0.002, 0.012).both(), Finish::Paint, 0.8, 13.5 * t.kg, &mild);
    let (rx, bx) = (l.screen[1][0] + 0.03, l.back[1][0] - 0.03);
    b.rides("headlining", skin.keep(|p| { let q = r(p); (rx - q.x).max(q.x - bx).max(q.y - l.gutter - 0.02).max(l.belt + 0.2 - q.z) }).offset(-0.034).both(), Finish::Lining, 2.6, "roof");
    let side = shell.drop(top);
    let tail = |p: Vec3| { let q = r(p); (t.stern[0] - q.x).max(q.y - t.stern[1]) };
    b.sheet("body side ~", fold(side.drop(tail).drop(&stern), 0.002, 0.014), Finish::Paint, 0.8, 19.0 * t.kg, &mild);
    b.sheet("tail panel", fold(side.keep(tail).drop(&stern), 0.002, 0.014).both(), Finish::Paint, 0.8, 5.5 * t.kg, &mild);
    b.stage = 5;
    let screen = skin.keep(|p| l.glazed(p, false));
    fam::glaze(b, "windscreen", screen.both(), "roof", 6.0, 12.5, 0.0085, true);
    let rear = skin.keep(|p| l.glazed(p, true));
    fam::glaze(b, "rear window", rear.both(), "roof", 4.0, 8.0, 0.0080, false);
    b.weld("windscreen", "roof", 0.05, 0.045, 2.5);
    b.weld("windscreen", "screen pillar ~", 0.10, 0.06, 2.0);
    b.weld("rear window", "roof", 0.05, 0.045, 2.5);
    b.weld("rear window", "body side ~", 0.06, 0.06, 2.0);
    b.sheet("cowl louvre", skin.keep(|p| cowl(p).max(-l.hood(p) + GAP).max(-l.glazed(p, false))).offset(-0.002).both(), Finish::Paint, 1.0, 2.0, &mild);
    b.weld("cowl louvre", "scuttle box", 0.16, 0.05, 5.0);
    b.weld("cowl louvre", "front wing ~", 0.05, 0.05, 3.0);
    let slots = (0..46).fold(Mesh::default(), |g, i| { let y = 0.022 * (i as f32 - 22.5); let a = o.top(foot[0] - 0.070 + 0.035 * (y / 0.6).powi(2), y, 0.0012); let z = o.top(foot[0] - 0.026 + 0.035 * (y / 0.6).powi(2), y, 0.0012); g.with(&bead(&[a, a.lerp(z, 0.5), z], 0.0040, 0.0012, false)) });
    b.rides("cowl slots", slots, Finish::Black, 0.1, "cowl louvre");
    // bright lines round the glass
    if t.bright != Finish::Paint {
        for (n, m, on) in [("windscreen bright strip", screen.both(), "windscreen"), ("rear window bright strip", rear.both(), "rear window")] {
            b.rides(n, bead(&rim_of(&m.offset(0.0045), 240), 0.0055, 0.0035, true), t.bright, 0.5, on);
        }
    }
    if !l.quarter.is_empty() {
        let pane = skin.keep(|p| l.flank(p, l.quarter, 0.020));
        fam::glaze(b, "quarter glass ~", pane, "body side ~", 4.0, 1.5, 0.0075, false);
        b.weld("quarter glass ~", "body side ~", 0.035, 0.05, 2.0);
    }
    for (k, (n, door, glass, hinge, latch)) in [("front door", l.door, l.glass, "hinge post ~", "centre post ~"), ("rear door", l.door2, l.glass2, "centre post ~", "rear post ~")].into_iter().enumerate() {
        let leaf = skin.keep(|p| l.flank(p, door, 0.020) + GAP);
        let pane = leaf.keep(|p| l.flank(p, glass, 0.022));
        let (lo, hi) = door.iter().filter(|p| p[1] < l.belt).fold((f32::MAX, f32::MIN), |(a, z), p| (a.min(p[0]), z.max(p[0])));
        let hi = if k == 1 { hi.min(l.rear - l.arch[1][0] + 0.02) } else { hi };
        let z0 = door.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let rim = rim_of(&pane.clone().offset(0.003), 200);
        fam::door(b, o, Leaf { name: n, skin: leaf.drop(|p| l.flank(p, glass, 0.022)), glass: pane, x: [lo + 0.035, hi - 0.040], z: [z0 + 0.030, l.belt - 0.012], kg: [if k == 0 { 15.0 } else { 13.0 } * t.kg, 3.4], hinge, latch, backward: false, casing: t.casing, pane: Finish::Pane, winder: t.winder });
        if t.bright != Finish::Paint {
            b.rides(&format!("{n} bright strip ~"), bead(&rim, 0.0050, 0.0030, true), t.bright, 0.3, &format!("{n} ~"));
        }
        for (_, a, e) in t.bars.iter().filter(|b| b.0 == k) {
            let run: Vec<Vec3> = (0..=16).map(|i| { let s = i as f32 / 16.0; o.side(a[0] + (e[0] - a[0]) * s, a[1] + (e[1] - a[1]) * s, 0.0005) }).collect();
            b.rides(&format!("{n} glass bar ~"), bead(&run, 0.0095, 0.0050, false), if t.bright == Finish::Paint { Finish::Black } else { t.bright }, 0.3, &format!("{n} ~"));
        }
        let [hx, hz] = t.handles[k];
        flap(b, o, n, hx, hz, t.handle);
        // the frame of the window, lined inside
        b.rides(&format!("{n} frame lining ~"), skin.keep(|p| (l.flank(p, door, 0.020) + 0.012).max(0.010 - l.flank(p, glass, 0.022)).max(l.belt + 0.01 - r(p).z)).offset(-0.016), t.inner, 0.4, &format!("{n} ~"));
    }
    if let Some([x, z]) = t.mirror {
        let m = o.side(x, z, 0.115);
        fam::mirror(b, "front door ~", m, o.side(x - 0.06, z - 0.055, -0.004), Vec3::new(0.082, 0.056, 0.040), 0.50, t.mirror_);
    }
    let [za, zb, zc, thin] = t.strip;
    if thin > 0.0 {
        let z = |x: f32| glide(&[[0.0, za], [0.8, za + (zb - za) * 0.45], [2.0, zb], [3.4, zb + (zc - zb) * 0.35], [5.4, zc]], x);
        let (d1, e0, e1) = (max_at(l.door, z(2.0)), min_at(l.door2, z(2.0)), max_at(l.door2, z(2.0)));
        for (n, on, a, e) in [("wing strip ~", "front wing ~", glide(l.nose, za) + l.sweep[0] + 0.10, lead - 0.012), ("door strip ~", "front door ~", lead + 0.006, d1 - 0.006), ("rear door strip ~", "rear door ~", e0 + 0.006, e1 - 0.006), ("side strip ~", "body side ~", e1 + 0.006, glide(l.tail, zc) - l.sweep[1] - 0.09)] {
            // broken where a wheel opening crosses it
            let p: Vec<Vec3> = (0..=90).map(|i| { let x = a + (e - a) * i as f32 / 90.0; o.side(x, z(x), 0.0015) }).collect();
            let m = p.split(|p| l.wheels(*p) < 0.014).filter(|p| p.len() > 3).fold(Mesh::default(), |g, p| g.with(&bead(p, thin, 0.0042, false)));
            b.rides(n, m, t.strip_, 0.3, on);
        }
    }
    let _ = soft;
    skin
}

fn max_at(l: Line, z: f32) -> f32 { edge(l, z).fold(f32::MIN, f32::max) }
fn min_at(l: Line, z: f32) -> f32 { edge(l, z).fold(f32::MAX, f32::min) }

/// Where a closed line crosses a height.
fn edge(l: Line, z: f32) -> impl Iterator<Item = f32> {
    (0..l.len()).filter_map(move |i| { let (a, b) = (l[i], l[(i + 1) % l.len()]); ((a[1] < z) != (b[1] < z)).then(|| a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1])) })
}

/// A flat handle let into the door, to lift with the fingers.
fn flap(b: &mut Bench, o: &Body, n: &str, x: f32, z: f32, finish: Finish) {
    let place = |w: f32, h: f32, out: f32, k: f32| Mesh::grid(10, 26, move |s, t| { let (u, v) = (s * 2.0 - 1.0, t * 2.0 - 1.0); o.side(x + w * v, z + h * u, out + k * (1.0 - u.abs().powi(4)).max(0.0) * (1.0 - v.abs().powi(12)).max(0.0)) }).flipped();
    b.rides(&format!("{n} handle dish ~"), place(0.078, 0.020, 0.0012, 0.0), Finish::Black, 0.1, &format!("{n} ~"));
    b.rides(&format!("{n} handle ~"), place(0.070, 0.0125, 0.0030, 0.0085), finish, 0.3, &format!("{n} ~"));
    b.rides(&format!("{n} lock ~"), turned(o.side(x + 0.040, z - 0.040, 0.0), Vec3::X, &[[0.0, 0.010], [0.003, 0.009], [0.004, 0.0]], 24), Finish::Steel, 0.05, &format!("{n} ~"));
}

/// A bumper that stands off the body: `line` is half its plan from the middle outward (x, y), and
/// `cut` its cross section (ahead, up), open at the back. `strips` ride along it: name, section,
/// where on it (ahead, up) and finish.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bar(b: &mut Bench, o: &Body, end: &str, line: &[[f32; 2]], z: f32, cut: &[[f32; 2]], finish: Finish, mm: f32, kg: f32, strips: &[(&str, [f32; 2], [f32; 2], Finish)]) {
    let k = line.iter().rev().map(|p| [p[0], -p[1]]).chain(line.iter().skip(1).copied()).collect::<Vec<_>>();
    let l = path(&k.iter().map(|p| o.c(p[0], p[1], z)).collect::<Vec<_>>(), 0.020);
    let sign = if end == "front" { 1.0 } else { -1.0 };
    // each cross section stands square to the line
    let run = |q: [f32; 2]| (0..l.len()).map(|i| {
        let (a, e) = (l[i.saturating_sub(1)], l[(i + 1).min(l.len() - 1)]);
        let d = (e - a).normalize();
        let n = Vec3::new(-d.z, 0.0, d.x) * sign;
        let n = if n.z * sign < 0.0 { -n } else { n };
        // round the corners and along the flanks it is only as deep as the gap to the body
        let deep = if q[0] < 0.0 { q[0] * (1.0 - 0.82 * ease(0.45, 0.95, n.x.abs())) } else { q[0] };
        l[i] + n * deep + Vec3::Y * q[1]
    }).collect::<Vec<_>>();
    let c = Curve::new(cut);
    let rows: Vec<Vec<Vec3>> = (0..=36).map(|j| run(c.at(c.len() * j as f32 / 36.0))).collect();
    let name = format!("{end} bumper cover");
    let m = Mesh::grid(36, l.len() - 1, |s, t| rows[(s * 36.0).round() as usize][(t * (l.len() - 1) as f32).round() as usize]);
    let m = if end == "front" { m } else { m.flipped() };
    let matter = if matches!(finish, Finish::Black | Finish::Second) { plastic() } else { mild() };
    b.sheet(&name, m, finish, mm, kg, &matter);
    for (n, at, half, f) in strips {
        b.rides(&format!("{end} bumper {n}"), bead(&run(*at), half[0], half[1], false), *f, 0.6, &name);
    }
}

// ---- cabin ----

/// The dash and the chairs, as they differ.
pub(crate) struct Room {
    /// Front edge of the dash's face at its top, the height of that, and half its width.
    pub dash: [f32; 3],
    /// Half its width and how high the hood over the dials stands; where the dials are (y from the
    /// wheel, z from the top of the dash, radius).
    pub binnacle: [f32; 2],
    pub dials: &'static [[f32; 3]],
    pub wood: Option<Finish>,
    pub dash_: Finish,
    pub chair: Chair,
    pub bench: [f32; 5],
    pub wheel: [f32; 4],
    pub spokes: &'static [f32],
    pub pad: [f32; 2],
    pub ladder: bool,
    /// One seat right across, and the gear lever on the column.
    pub column: bool,
    pub clutch: bool,
    pub cloth: Finish,
}

pub(crate) fn inside(b: &mut Bench, o: &Body, l: &Lines, f: &Frame, k: &Room) {
    inside_with(b, o, l, f, k, None);
}

/// The same, with a dash, console and steering wheel of the car's own.
pub(crate) fn inside_with(b: &mut Bench, o: &Body, l: &Lines, f: &Frame, k: &Room, own: Option<&dyn Fn(&mut Bench)>) {
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    b.stage = 5;
    // the wall behind the seat, and the shelf under the rear window
    let [bx, bh, deep, tall, wide] = k.bench;
    let shelf = bh + tall + 0.010;
    let wall = bx + 0.5 * deep + 0.110;
    let inner = o.track[1] * 0.5 - o.tyre.wide * 0.5 - 0.050;
    b.sheet("rear seat wall", Mesh::grid(26, 60, |s, t| c(wall + 0.150 * s, (inner + 0.04 * s) * (t * 2.0 - 1.0), f.bed + 0.004 + (shelf - f.bed - 0.010) * s)).drop(|p| square(Vec2::new(p.x, p.y), [-0.340, f.bed + 0.12], [0.340, shelf - 0.12], 0.03)), Finish::Under, 1.0, 7.0, &mild());
    let to = l.back[0][0] + 0.060;
    b.sheet("parcel shelf", Mesh::grid(20, 60, |s, t| { let x = wall + 0.145 + (to - wall - 0.145) * s; let y = o.wall(x, shelf.min(l.belt), 0.075) * (t * 2.0 - 1.0); c(x, y, shelf + 0.012 * s) }), Finish::Carpet, 0.9, 5.0, &mild());
    b.weld("parcel shelf", "body side ~", 0.13, 0.05, 6.0);
    b.weld("parcel shelf", "rear post ~", 0.15, 0.05, 6.0);
    fam::chair(b, o, &k.chair);
    for (i, x) in f.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, k.chair.y - 0.05, f.floor + 0.05), 12.0);
    }
    if k.ladder {
        // headrests like short ladders: open between two bars
        for p in b.parts.iter_mut().filter(|p| p.name.starts_with("front headrest left") || p.name.starts_with("front headrest right")) {
            let m = p.mesh.points.iter().fold(Vec3::ZERO, |a, q| a + *q) / p.mesh.points.len() as f32;
            p.mesh = p.mesh.drop(|q| square(Vec2::new(q.x - m.x, q.y - m.y), [-0.080, -0.034], [0.080, 0.034], 0.020)).hem(0.008, 0.016, |_| true);
        }
    }
    fam::rear_bench(b, o, bx, bh, [deep, tall, wide], &[-0.30, 0.30], k.cloth);
    b.bolt("rear seat cushion", "rear floor", c(bx - 0.10, 0.360, bh), 8.0);
    b.bolt("rear seat back", "rear seat wall", c(wall + 0.04, 0.400, bh + 0.22), 8.0);
    let half = f.sill[2] - 0.062;
    let split = (f.seats[1] + 0.180).min(f.kick - 0.200);
    let pan = |x0: f32, x1: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 60, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, half * (t * 2.0 - 1.0)); c(x, y, fam::pan(f, x, y) + 0.014) });
    b.rides("front carpet", pan(f.fire + 0.075, split), Finish::Carpet, 13.0, "front floor");
    b.rides("rear carpet", pan(split + 0.012, f.kick - 0.02), Finish::Carpet, 8.0, "rear floor");
    b.rides("boot mat", Mesh::grid(40, 40, |s, t| c(wall + 0.10 + (f.end - wall - 0.13) * s, (inner - 0.03) * (t * 2.0 - 1.0), f.bed + 0.012)), Finish::Cloth, 5.0, "boot floor");
    b.rides("sill trim ~", Mesh::grid(50, 10, |s, t| c(f.sill[0] + 0.08 + (f.sill[1] - f.sill[0] - 0.20) * s, half - 0.025 + 0.085 * t, f.sill[3] + 0.074 - 0.05 * (1.0 - t).powi(4))), Finish::Steel, 0.6, "sill ~");
    let lined = |k: &[[f32; 2]], w: f32| { let l2 = Curve::new(k); Mesh::grid(30, 6, |s, t| { let [x, z] = l2.at(l2.len() * s); let (x, z) = (x + w * (t - 0.5), z); c(x, o.wall(x, z, 0.078), z) }) };
    b.rides("centre post trim ~", lined(f.centre, 0.090), Finish::Lining, 0.7, "centre post ~");
    b.rides("pillar trim ~", lined(&f.pillar[1..], 0.050), Finish::Lining, 0.4, "screen pillar ~");
    b.rides("rear pillar trim ~", Mesh::grid(20, 20, |s, t| { let z = shelf + 0.02 + (l.back[1][1] - 0.05 - shelf) * s; let x0 = l.glass2.iter().chain(l.quarter).filter(|p| p[1] > l.belt).map(|p| p[0]).fold(f32::MIN, f32::max); let e = l.back[0][0] + (l.back[1][0] - l.back[0][0]) * ((z - l.back[0][1]) / (l.back[1][1] - l.back[0][1])).clamp(0.0, 1.0) - 0.15; let x = x0 + 0.02 + (e - x0 - 0.02).max(0.02) * t; c(x, o.wall(x, z, 0.060), z) }), Finish::Lining, 0.6, "body side ~");

    let [dx, dz, _] = k.dash;
    let y0 = k.chair.y;
    match own {
        Some(own) => own(b),
        None => plain_dash(b, o, l, f, k),
    }
    fam::pedals(b, "bulkhead", c(f.fire + 0.350, y0 - 0.015, f.floor + 0.185), k.clutch);
    let hx = (f.cowl[0] + dx) * 0.5 - 0.050;
    b.lump("heater box", boxed(c(hx, -0.080, dz - 0.200), [0.240, 0.110, 0.080], 0.03).with(&turned(c(hx, -0.400, dz - 0.200), Vec3::X, &[[0.0, 0.0], [0.0, 0.078], [0.14, 0.078], [0.14, 0.0]], 36)), Finish::Black, 10.0, "heater box");
    b.bolt("heater box", "bulkhead", c(f.cowl[0] - 0.05, 0.160, dz - 0.200), 5.0);
    let hx = l.screen[1][0];
    let up = o.top(hx + 0.060, 0.0, -0.045);
    b.rides("cabin mirror", boxed(up + Vec3::new(0.0, -0.075, 0.010), [0.112, 0.028, 0.012], 0.010).with(&rod(up + Vec3::new(0.0, -0.065, 0.015), up + Vec3::new(0.0, 0.010, 0.035), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("sun visors", [-0.30f32, 0.30].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.180, 0.066, 0.009], 0.008).turned(Quat::from_rotation_x(-1.05)).moved(o.top(hx + 0.110, *y, -0.052)))), Finish::Lining, 0.8, "roof");
    let mid = (l.screen[1][0] + l.back[1][0]) * 0.5;
    b.rides("roof lamp", boxed(o.top(mid, 0.0, -0.045), [0.050, 0.010, 0.032], 0.008), Finish::LampGlass, 0.2, "roof");
    b.rides("grab handles ~", Mesh::tube(&path(&[o.top(mid + 0.32, l.gutter - 0.06, -0.045), o.top(mid + 0.35, l.gutter - 0.07, -0.085), o.top(mid + 0.47, l.gutter - 0.07, -0.085), o.top(mid + 0.50, l.gutter - 0.06, -0.045)], 0.01), 0.008, 12), Finish::Lining, 0.2, "roof");
    let p = f.centre;
    let sh = |i: usize, d: f32, back: f32| { let [x, z] = p[i]; c(x - back, o.wall(x, z, d), z) };
    fam::belt(b, "front belt ~", "centre post ~", &[sh(p.len() - 1, 0.095, 0.0) - Vec3::Y * 0.05, sh(2, 0.105, 0.0), sh(1, 0.110, 0.0), sh(0, 0.110, 0.0)]);
    fam::belt(b, "rear belt ~", "rear seat wall", &[c(wall + 0.10, 0.500, shelf - 0.02), c(bx + 0.13, 0.460, bh + 0.35), c(bx + 0.02, 0.360, bh + 0.06)]);
}

/// A shelf with a hood over two or three dials, a radio in the middle, and a wheel to match.
fn plain_dash(b: &mut Bench, o: &Body, l: &Lines, f: &Frame, k: &Room) {
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    let soft = plastic();
    let [dx, dz, dw] = k.dash;
    let y0 = k.chair.y;
    let front = l.screen[0][0] + 0.010;
    let [bw, bt] = k.binnacle;
    let prof = Curve::new(&[[front, dz - 0.010], [front + 0.10, dz + 0.004], [dx - 0.040, dz], [dx, dz - 0.018], [dx + 0.004, dz - 0.050], [dx - 0.012, dz - 0.190], [dx - 0.030, dz - 0.260], [dx - 0.110, dz - 0.330], [dx - 0.200, dz - 0.345]]);
    let hump = |y: f32, x: f32, z: f32| ease(bw + 0.035, bw - 0.015, (y - y0).abs()) * ease(dx - 0.18, dx - 0.05, x) * ease(dz - 0.13, dz - 0.05, z);
    b.sheet("dash", Mesh::grid(64, 120, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = dw * (t * 2.0 - 1.0);
        c(x + 0.030 * hump(y, x, z), y, z + bt * hump(y, x, z))
    }), k.dash_, 3.0, 13.0, &soft);
    b.weld("dash", "scuttle box", 0.17, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(dx - 0.13, dw, dz - 0.12), 8.0);
    let on = |y: f32, z: f32, d: f32| c(dx + 0.004 + d, y, z);
    b.rides("dial panel", boxed(on(y0, dz - 0.040 + bt * 0.5, 0.026), [bw - 0.020, 0.040 + bt * 0.5, 0.010], 0.008), Finish::Black, 0.9, "dash");
    fam::dials(b, "dash", on(y0, dz - 0.040 + bt * 0.5, 0.0375), Quat::IDENTITY, k.dials);
    let mid = |z: f32, d: f32| on(0.0, z, d);
    b.rides("dash middle", boxed(mid(dz - 0.120, 0.004), [0.140, 0.100, 0.012], 0.008), Finish::Black, 1.4, "dash");
    b.rides("radio", boxed(mid(dz - 0.178, 0.018), [0.092, 0.026, 0.006], 0.003), Finish::Steel, 1.6, "dash");
    b.rides("radio display", boxed(mid(dz - 0.176, 0.0246), [0.052, 0.013, 0.001], 0.0008), Finish::Dial, 0.05, "dash");
    b.rides("radio knobs", [-0.074f32, 0.074].iter().fold(Mesh::default(), |g, y| g.with(&turned(on(*y, dz - 0.178, 0.023), -Vec3::Z, &[[0.0, 0.013], [0.014, 0.012], [0.016, 0.0]], 28))), Finish::Black, 0.2, "dash");
    b.rides("heater slides", (0..3).fold(Mesh::default(), |g, i| g.with(&boxed(mid(dz - 0.108 - 0.014 * i as f32, 0.018), [0.070, 0.0018, 0.003], 0.001)).with(&boxed(on(-0.030 + 0.030 * i as f32, dz - 0.108 - 0.014 * i as f32, 0.024), [0.006, 0.006, 0.006], 0.003))), Finish::White, 0.3, "dash");
    b.rides("vents", fam::vent(on(0.068, dz - 0.062, 0.014), [0.060, 0.024], 4).with(&fam::vent(on(-0.068, dz - 0.062, 0.014), [0.060, 0.024], 4)).with(&fam::vent(on(dw - 0.070, dz - 0.075, 0.012), [0.046, 0.028], 5)).with(&fam::vent(on(0.070 - dw, dz - 0.075, 0.012), [0.046, 0.028], 5)), Finish::Black, 0.9, "dash");
    let glove = |z0: f32, z1: f32, d: f32| Mesh::grid(14, 30, move |s, t| on(-dw + 0.125 + (dw - 0.290) * t, z0 + (z1 - z0) * s, d - 0.030 * (1.0 - s).powi(2))).flipped().hem(0.003, 0.008, |_| true);
    b.rides("glove lid", glove(dz - 0.215, dz - 0.095, 0.002), k.dash_, 0.9, "dash");
    b.rides("glove latch", turned(on(-dw * 0.5 - 0.02, dz - 0.118, 0.002), -Vec3::Z, &[[0.0, 0.013], [0.008, 0.012], [0.010, 0.0]], 28), Finish::Chrome, 0.1, "dash");
    if let Some(w) = k.wood {
        let strip = |a: f32, e: f32| boxed(on((a + e) * 0.5, dz - 0.082, 0.006), [(e - a) * 0.5, 0.012, 0.004], 0.003);
        b.rides("dash strip", strip(-dw + 0.125, -0.145).with(&strip(y0 + bw - 0.01, dw - 0.120)), w, 0.4, "dash");
    }
    let hump_ = f.floor + f.tunnel[0];
    let gear = c(dx + 0.180, 0.0, hump_ + 0.02);
    let [wx, wz, wr, tilt] = k.wheel;
    let axis = Vec3::new(0.0, tilt.sin(), -tilt.cos());
    let hub = c(wx, y0, wz);
    if k.column {
        let p = hub - axis * 0.085;
        b.rides("gear lever", rod(p, p + Vec3::new(-0.150, 0.045, -0.030), 0.006).with(&boxed(p + Vec3::new(-0.160, 0.048, -0.032), [0.020, 0.010, 0.010], 0.009)), Finish::Chrome, 0.6, "dash");
    } else {
        b.rides("console", Mesh::grid(40, 26, |s, t| { let w = t * 2.0 - 1.0; c(dx - 0.040 + 0.560 * s, 0.105 * w, hump_ + 0.075 + 0.150 * ease(0.16, 0.0, s) - 0.130 * ease(0.84, 1.0, w.abs())) }), k.dash_, 2.5, "front floor");
        b.rides("gear lever", rod(gear, gear + Vec3::new(0.0, 0.215, -0.030), 0.0065).with(&blob(Vec3::new(0.021, 0.024, 0.021)).moved(gear + Vec3::new(0.0, 0.225, -0.031))), Finish::Black, 0.6, "front floor");
        b.rides("gear gaiter", turned(gear + Vec3::Y * 0.050, Vec3::Y, &[[0.0, 0.062], [0.012, 0.055], [0.020, 0.044], [0.028, 0.042], [0.036, 0.030], [0.044, 0.028], [0.052, 0.012]], 36), Finish::Rubber, 0.2, "front floor");
        let h = c(dx + 0.500, 0.045, hump_ + 0.10);
        b.rides("hand brake", Mesh::tube(&path(&[h, h + Vec3::new(0.0, 0.040, 0.100), h + Vec3::new(0.0, 0.045, 0.230)], 0.02), 0.012, 14), Finish::Black, 0.9, "front floor");
    }
    let foot = hub - axis * 0.360;
    let toe = c(f.fire + 0.060, y0 - 0.030, f.floor + 0.170);
    fam::helm(b, &Helm { mid: hub, axis, r: wr, spokes: k.spokes, pad: k.pad, foot, toe });
    b.bolt_once("steering column", "dash", (hub + foot) * 0.5, 7.0);
    b.bolt_once("steering column", "bulkhead", toe, 5.0);
}

// ---- works lying along the car ----

/// The beam an engine stands on when it lies along the car, with the lower arms hung from it.
pub(crate) fn front_beam(b: &mut Bench, o: &Body, f: &Frame, x: f32, z: f32) {
    let [_, ry, rz] = f.rail;
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    b.stage = 3;
    b.sheet("front crossmember", beam(&[c(x, -ry, rz - f.box_[1] - 0.030), c(x, -ry + 0.100, z), c(x, 0.0, z - 0.010), c(x, ry - 0.100, z), c(x, ry, rz - f.box_[1] - 0.030)], 0.050, 0.030), Finish::Black, 2.8, 14.0, &fam::hot());
    b.bolt("front crossmember", "front rail ~", c(x - 0.03, ry, rz - f.box_[1]), 72.8);
    b.bolt("front crossmember", "front rail ~", c(x + 0.03, ry, rz - f.box_[1]), 72.8);
    b.bolt("steering rack", "front crossmember", c(x, 0.240, z + 0.03), 41.6);
    b.bolt("lower arm ~", "front crossmember", c(x, ry - 0.09, z), 72.8);
    b.bolt("lower arm ~", "front rail ~", c(x + 0.20, ry, rz - f.box_[1]), 62.4);
    b.bolt_once("engine block", "front crossmember", c(x, 0.20, z + 0.06), 52.0);
    b.bolt_once("engine block", "front crossmember", c(x, -0.20, z + 0.06), 52.0);
    b.inner("engine mount ~", boxed(c(x, 0.180, z + 0.075), [0.050, 0.045, 0.035], 0.012).with(&turned(c(x, 0.200, z + 0.025), Vec3::Y, &[[0.0, 0.0], [0.0, 0.036], [0.030, 0.032], [0.034, 0.0]], 24)), Finish::Black, 1.4, "engine");
}

/// Gearbox behind an engine that lies along the car, and the shaft in two pieces to the rear axle.
pub(crate) fn driveline(b: &mut Bench, o: &Body, from: Vec3, long: f32, kg: f32, axle: Vec3) {
    b.stage = 4;
    let l = long;
    b.lump("gearbox", turned(from, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.165], [0.05, 0.165], [0.15, 0.125], [0.20, 0.098], [l * 0.70, 0.092], [l * 0.74, 0.070], [l - 0.02, 0.052], [l, 0.040], [l, 0.0]], 40).with(&boxed(from - Vec3::new(0.0, 0.070, l * 0.45), [0.085, 0.050, 0.150], 0.018)).with(&boxed(from + Vec3::new(0.0, 0.085, -l * 0.62), [0.045, 0.025, 0.075], 0.012)), Finish::Alloy, kg, "engine");
    let tail = from - Vec3::Z * (l + 0.010);
    b.inner("gearbox crossbar", beam(&[tail + Vec3::new(-0.240, -0.045, 0.130), tail + Vec3::new(0.0, -0.075, 0.130), tail + Vec3::new(0.240, -0.045, 0.130)], 0.028, 0.008), Finish::Black, 2.0, "engine");
    let mid = tail.lerp(axle, 0.48) + Vec3::Y * 0.012;
    let joint = |p: Vec3| turned(p + Vec3::Z * 0.030, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.030], [0.012, 0.044], [0.022, 0.044], [0.030, 0.030], [0.060, 0.030], [0.060, 0.0]], 24);
    b.lump("prop shaft front", rod(tail, mid + Vec3::Z * 0.030, 0.030).with(&joint(tail)).with(&turned(mid + Vec3::Z * 0.055, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.052], [0.035, 0.052], [0.035, 0.0]], 28)), Finish::Black, 6.0, "prop shaft front");
    b.lump("prop shaft rear", rod(mid - Vec3::Z * 0.030, axle, 0.030).with(&joint(mid - Vec3::Z * 0.020)).with(&joint(axle)), Finish::Black, 7.0, "prop shaft rear");
    b.bolt("prop shaft front", "rear floor", mid + Vec3::new(0.05, 0.05, 0.04), 7.0);
    b.bolt("prop shaft rear", "rear floor", mid + Vec3::new(-0.05, 0.05, -0.05), 5.0);
    b.bolt_once("gearbox", "front floor", tail + Vec3::new(0.10, 0.08, 0.130), 36.4);
    b.bolt_once("gearbox", "front floor", tail + Vec3::new(-0.10, 0.08, 0.130), 36.4);
    let _ = o;
}

/// The parts are drawn at one gauge for small cars and large: bring the lot to what the car weighs.
pub(crate) fn weigh(b: &mut Bench, kg: f32) {
    let k = kg / b.parts.iter().map(|p| p.mass).sum::<f32>();
    b.parts.iter_mut().for_each(|p| p.mass *= k);
}

/// Bolts every such car needs; places come from its frame.
pub(crate) fn joints(b: &mut Bench, o: &Body, l: &Lines, f: &Frame, k: &crate::family::Bay) {
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    fam::seams(b);
    for (x, y, reach, kn) in [
        ("nose panel", "radiator support", 0.16, 5.0), ("nose panel", "front wing ~", 0.05, 4.0), ("nose panel", "apron ~", 0.16, 5.0), ("front wing ~", "apron ~", 0.12, 3.0), ("front wing ~", "kick panel ~", 0.10, 3.0),
        ("tail panel", "tail wall", 0.14, 7.0), ("tail panel", "boot floor", 0.14, 6.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    let [tx, ty, tz] = f.tower;
    b.bolt("front wing ~", "hinge post ~", c(l.door[0][0] - 0.02, 0.8, 0.500), 6.0);
    b.bolt("front wing ~", "upper rail ~", c(tx, ty + 0.16, tz - 0.02), 6.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "scuttle box", c(l.hood[1] - 0.05, l.hood[3] * 0.72 + d, f.cowl[1]), 9.0);
        b.bolt("boot lid frame", "parcel shelf", c(l.lid[0] + 0.04, l.lid[1] * 0.70 + d, l.belt), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(f.brace[0], 0.01, f.brace[2]), 7.0);
    b.bolt_once("boot lid", "tail panel", c(glide(l.tail, l.lid[2]), 0.0, l.lid[2]), 7.0);
    let at = |p: Vec3, dx: f32, dy: f32, dz: f32| p + Vec3::new(dx, dy, dz);
    let m = k.radiator;
    for d in [k.half[1] - 0.02, -k.half[1] + 0.02] {
        b.bolt("radiator", "radiator support", at(m, k.half[0], d, 0.03), 9.0);
    }
    for (n, p) in [("battery tray", k.battery - Vec3::Y * 0.09), ("air box", k.air), ("washer tank", k.washer), ("coolant bottle", k.coolant), ("fuse box", k.fuses)] {
        let side = if p.x > 0.0 { "left" } else { "right" };
        b.bolt_once(n, &format!("apron {side}"), at(p, 0.05 * p.x.signum(), 0.0, 0.0), if n == "battery tray" { 8.0 } else { 2.5 });
    }
    b.bolt_once("battery tray", if k.battery.x > 0.0 { "front rail left" } else { "front rail right" }, k.battery - Vec3::Y * 0.10, 8.0);
    for y in [-0.08f32, 0.08] {
        b.bolt_once("brake booster", "bulkhead", at(k.booster, y, 0.0, 0.0), 9.0);
    }
    let _ = (PI, TAU, ellipse as fn(f32, f32, usize) -> Vec<Vec2>);
}

/// A bright lip round each wheel opening.
pub(crate) fn lips(b: &mut Bench, o: &Body, l: &Lines, finish: Finish) {
    for (n, x, [r, _], on) in [("front arch lip ~", l.axle, l.arch[0], "front wing ~"), ("rear arch lip ~", l.rear, l.arch[1], "body side ~")] {
        let p: Vec<Vec3> = (0..=60).map(|i| { let a = PI * (0.04 + 0.92 * i as f32 / 60.0); o.side(x - (r + 0.010) * a.cos(), l.hub + (r + 0.010) * a.sin(), 0.0050) }).collect();
        b.rides(n, bead(&p, 0.0100, 0.0040, false), finish, 0.3, on);
    }
}

/// A patch of the skin of the nose or tail between two distances out and two heights, `out` proud.
pub(crate) fn patch(o: &Body, tail: bool, y: [f32; 2], z: [f32; 2], out: f32) -> Mesh {
    let m = Mesh::grid(12, 24, move |s, t| { let (y, z) = (y[0] + (y[1] - y[0]) * t, z[0] + (z[1] - z[0]) * s); if tail { o.tail(y, z, out) } else { o.nose(y, z, out) } });
    if tail { m } else { m.flipped() }
}

/// A square lamp: fluted glass over a bright bowl with a bulb in it.
pub(crate) fn square_lamp(b: &mut Bench, o: &Body, n: &str, on: &str, y: [f32; 2], z: [f32; 2]) {
    let k = 0.004;
    b.rides(&format!("{n} bowl ~"), Mesh::grid(20, 30, |s, t| {
        let (u, v) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let deep = 0.060 * (1.0 - u * u).max(0.0).powf(0.55) * (1.0 - v * v).max(0.0).powf(0.55);
        o.nose(y[0] + (y[1] - y[0]) * t, z[0] + (z[1] - z[0]) * s, -0.012 - deep)
    }).flipped(), Finish::Mirror, 0.4, on);
    let mid = o.nose((y[0] + y[1]) * 0.5, (z[0] + z[1]) * 0.5, -0.050);
    b.rides(&format!("{n} bulb ~"), turned(mid, Vec3::Z, &[[-0.010, 0.012], [0.010, 0.011], [0.024, 0.008], [0.028, 0.0]], 24), Finish::Chrome, 0.05, on);
    b.rides(&format!("{n} glass ~"), Mesh::grid(16, 90, |s, t| {
        let y = y[0] + k + (y[1] - y[0] - 2.0 * k) * t;
        o.nose(y, z[0] + k + (z[1] - z[0] - 2.0 * k) * s, 0.0008 * (y * 480.0).sin() * ease(0.0, 0.1, t) * ease(1.0, 0.9, t))
    }).flipped().hem(0.002, 0.012, |_| true), Finish::LampGlass, 0.6, on);
    let l = [[y[0], z[0]], [y[1], z[0]], [y[1], z[1]], [y[0], z[1]]];
    let ring: Vec<Vec3> = (0..80).map(|i| { let q = i as f32 / 20.0; let (a, e) = (l[q as usize % 4], l[(q as usize + 1) % 4]); let f = q.fract(); o.nose(a[0] + (e[0] - a[0]) * f, a[1] + (e[1] - a[1]) * f, 0.001) }).collect();
    b.rides(&format!("{n} ring ~"), bead(&ring, 0.0035, 0.0040, true), Finish::Chrome, 0.2, on);
}

/// A moulded headlamp flush in its frame, by the corners of its glass (out, up; inner foot first and
/// round by the outer side): a pale bowl, glass pressed into upright flutes with a clear band above.
pub(crate) fn block_lamp(b: &mut Bench, o: &Body, n: &str, on: &str, l: [[f32; 2]; 4]) {
    let l = l.map(Vec2::from);
    let at = |s: f32, t: f32, out: f32| { let p = l[0].lerp(l[1], t).lerp(l[3].lerp(l[2], t), s); o.nose(p.x, p.y, out) };
    b.rides(&format!("{n} bowl ~"), Mesh::grid(20, 30, |s, t| {
        let (u, v) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        at(s, t, -0.006 - 0.022 * ((1.0 - u * u) * (1.0 - v * v)).max(0.0).powf(0.55))
    }).flipped(), Finish::Silver, 0.4, on);
    let wide = l[0].distance(l[1]);
    b.rides(&format!("{n} glass ~"), Mesh::grid(30, 220, |s, t| {
        let inside = ease(0.0, 0.06, t) * ease(1.0, 0.94, t) * ease(0.0, 0.08, s) * ease(0.86, 0.80, s);
        // coarse flutes low in the middle, fine ones beside them
        let mid = ease(0.30, 0.22, (t - 0.5).abs()) * ease(0.62, 0.52, s);
        let x = t * wide;
        at(s, t, 0.002 * (1.0 - (2.0 * t - 1.0).powi(8)) + inside * (0.0012 * mid * (x * 700.0).sin() + 0.0007 * (1.0 - mid) * (x * 1150.0).sin()))
    }).flipped().hem(0.003, 0.012, |_| true), Finish::LampGlass, 0.6, on);
    let line = |a: [f32; 2], e: [f32; 2]| bead(&(0..=6).map(|i| { let k = i as f32 / 6.0; at(a[0] + (e[0] - a[0]) * k, a[1] + (e[1] - a[1]) * k, -0.002) }).collect::<Vec<_>>(), 0.0005, 0.0004, false);
    let flutes = (1..30).fold(line([0.80, 0.03], [0.80, 0.97]).with(&line([0.24, 0.03], [0.24, 0.97])), |g, i| { let t = i as f32 / 30.0; g.with(&line([0.04, t], [if (0.28..0.72).contains(&t) { 0.62 } else { 0.80 }, t])) });
    b.rides(&format!("{n} flutes ~"), flutes, Finish::Steel, 0.02, on);
    let ring: Vec<Vec3> = (0..80).map(|i| { let q = i as f32 / 20.0; let f = q.fract(); let (s, t) = match i / 20 { 0 => (0.0, f), 1 => (f, 1.0), 2 => (1.0, 1.0 - f), _ => (1.0 - f, 0.0) }; at(s, t, 0.0) }).collect();
    b.rides(&format!("{n} ring ~"), bead(&ring, 0.0045, 0.0040, true), Finish::Black, 0.2, on);
}

/// The black tray behind grille and lamps, bolted to nose and radiator frame.
pub(crate) fn tray(b: &mut Bench, skin: &Mesh, face: impl Fn(Vec3) -> f32, wide: f32) {
    b.stage = 9;
    b.sheet("lamp tray", skin.keep(|p| face(p) - 0.006).map(|p| p - Vec3::new(p.x.signum() * 0.020 * ease(wide - 0.10, wide - 0.02, p.x.abs()), 0.0, 0.050)).both(), Finish::Black, 2.5, 2.2, &plastic());
    b.weld("lamp tray", "nose panel", 0.075, 0.08, 1.5);
    b.weld("lamp tray", "radiator support", 0.18, 0.10, 2.0);
}

/// A lens cut from the skin itself, with a backing: a corner lamp on `on`.
pub(crate) fn lens(b: &mut Bench, n: &str, m: &Mesh, back: Vec3, finish: Finish, on: &[(&str, f32)]) {
    b.sheet(n, m.clone().offset(0.0025).hem(0.002, 0.014, |_| true), finish, 3.0, 0.6, &plastic());
    for (on, reach) in on {
        b.weld(n, on, *reach, 0.06, 0.9);
    }
    let bare = n.trim_end_matches(" ~");
    b.rides(&format!("{bare} shell ~"), m.clone().map(|p| p + back), Finish::Steel, 0.2, n);
    b.rides(&format!("{bare} rim ~"), bead(&rim_of(&m.clone().offset(0.003), 160), 0.0035, 0.0035, true), Finish::Chrome, 0.1, n);
}

/// Two plates and their holders.
pub(crate) fn plate(b: &mut Bench, n: &str, mid: Vec3, on: &str) {
    let s = if n == "front" { 1.0 } else { -1.0 };
    b.rides(&format!("{n} plate"), boxed(mid + Vec3::Z * 0.006 * s, [0.152, 0.072, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides(&format!("{n} plate holder"), boxed(mid, [0.158, 0.078, 0.004], 0.003), Finish::Black, 0.2, on);
}

/// Lock, lamps over the plate, and an aerial on the wing.
pub(crate) fn sundries(b: &mut Bench, o: &Body, l: &Lines, lock: f32, lamps: f32, aerial: [f32; 2]) {
    b.stage = 10;
    b.rides("lid lock", turned(o.tail(0.0, lock, 0.0), -Vec3::Z, &[[0.0, 0.017], [0.005, 0.016], [0.007, 0.009], [0.005, 0.0]], 32), Finish::Chrome, 0.1, "boot lid");
    b.rides("plate lamps", [-0.100f32, 0.100].iter().fold(Mesh::default(), |g, y| g.with(&boxed(o.tail(*y, lamps, 0.008), [0.030, 0.007, 0.012], 0.004))), Finish::Chrome, 0.1, "boot lid");
    let foot = o.top(aerial[0], aerial[1], 0.0);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.020, 0.700, -0.160), 0.0020).with(&blob(Vec3::new(0.013, 0.016, 0.013)).moved(foot)), Finish::Steel, 0.2, if aerial[0] < l.door[0][0] { "front wing left" } else { "body side left" });
    b.rides("washer jets", [-0.28f32, 0.28].iter().fold(Mesh::default(), |g, y| g.with(&boxed(o.top(l.hood[1] - 0.09, *y, 0.004), [0.012, 0.006, 0.010], 0.004))), Finish::Black, 0.05, "hood");
    // two arms parked along the foot of the screen
    let [x, _] = l.screen[0];
    let on = |x: f32, y: f32, out: f32| o.top(x, y, out);
    fam::wipers(b, "cowl louvre", &[
        [on(x - 0.005, 0.440, 0.010), on(x + 0.130, 0.080, 0.022), on(x + 0.100, 0.320, 0.012), on(x + 0.160, -0.110, 0.012)],
        [on(x - 0.010, -0.130, 0.010), on(x + 0.130, -0.450, 0.022), on(x + 0.100, -0.210, 0.012), on(x + 0.200, -0.590, 0.012)],
    ]);
}
