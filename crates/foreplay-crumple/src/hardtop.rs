// SPDX-License-Identifier: MPL-2.0
//! What two-door hardtops share over their shell: panels cut from one skin, doors with their
//! glass and casings, and a cabin for four.

use crate::chassis::Coupe;
use crate::kit::{Bench, Finish, boxed, laminated, resample, rod, toughened, turned};
use crate::shape::{Curve, Mesh, ease, path};
use crate::tailor::*;
use crate::vehicle::Matter;
use crate::works::{bead, beam, bench_seat, rim_of, smooth_max};
use bevy_math::Vec3;

pub(crate) const GAP: f32 = 0.0024;
type Zone = fn(Vec3) -> f32;

/// Where each panel ends: every zone is asked with x behind the nose, distance from the middle
/// and height, and is negative inside.
pub(crate) struct Cut {
    pub coupe: Coupe,
    /// Edge of a cell of the skin.
    pub cell: f32,
    pub wide: f32,
    pub arch: Zone,
    /// The lower edge of the body.
    pub low: fn(f32) -> f32,
    pub nose: Zone,
    pub hood: Zone,
    pub scuttle: Zone,
    pub door: Zone,
    pub sill: Zone,
    pub roof: Zone,
    /// The strip between rear window and boot lid.
    pub deck: Zone,
    pub boot: Zone,
    pub tail: Zone,
    pub screen: Zone,
    pub rear: Zone,
    pub glass: Zone,
    pub quarter: Zone,
    /// The post of the little window ahead of the door glass, if there is one: foot and head, x and z.
    pub vent: Option<[[f32; 2]; 2]>,
    pub over: Finish,
    /// What the panels are made of, and how thick they are in millimetres.
    pub cloth: (fn() -> Matter, f32),
    /// Bright metal along the edges of glass and arches.
    pub bright: bool,
    /// The second pair of doors of a saloon.
    pub behind: Option<Behind>,
    /// An open bed in place of back seat and boot.
    pub bed: Option<Bed>,
}

/// The box people load: the car's own surface has to be hollow there, see [`Bed::hollow`].
#[derive(Clone, Copy)]
pub(crate) struct Bed {
    /// Its front wall and the inside of the tailgate, x.
    pub from: f32,
    pub to: f32,
    /// Half its width, at the front between the sides of the roof and farther back, and the
    /// height of its floor.
    pub half: [f32; 2],
    pub floor: f32,
    /// Outside, inside and top of the tailgate.
    pub gate: Zone,
    /// The wheels stand up into it: x of the axle and the radius of their covers.
    pub wheel: [f32; 2],
}

impl Bed {
    fn half(&self, x: f32) -> f32 {
        self.half[0] + (self.half[1] - self.half[0]) * ease(self.from + 0.12, self.from + 0.36, x)
    }

    /// Negative inside the hollow.
    pub fn hollow(&self, q: Vec3) -> f32 {
        let b = smooth_max(smooth_max(self.from - q.x, q.x - self.to, 0.02), smooth_max(q.y - self.half(q.x), self.floor - q.z, 0.030), 0.024);
        let tub = smooth_max(bevy_math::Vec2::new(q.x - self.wheel[0], q.z - 0.30).length() - self.wheel[1], 0.480 - q.y, 0.040);
        smooth_max(b, -tub, 0.030)
    }

    /// Which wall of it a point of the surface belongs to: floor, front, sides.
    fn wall(&self, q: Vec3, which: usize) -> f32 {
        let on = (self.from - 0.007 - q.x).max(q.x - self.to + 0.012).max(q.y - self.half(q.x) - 0.007).max(self.floor - 0.007 - q.z);
        let tub = (bevy_math::Vec2::new(q.x - self.wheel[0], q.z - 0.30).length() - self.wheel[1] - 0.012).max(0.468 - q.y);
        let side = (self.half(q.x) - 0.030 - q.y).min(tub);
        let front = q.x - self.from - 0.030;
        match which {
            0 => on.max(-side).max(-front),
            1 => on.max(front),
            _ => on.max(side).max(-front),
        }
    }
}

/// A rear door with a frame round its glass, and x of the post it shuts on. The front door ends
/// where this one begins, and wears a frame too.
pub(crate) struct Behind {
    pub door: Zone,
    pub glass: Zone,
    pub lock: f32,
}

const NOWHERE: Zone = |_| 1.0;

/// What is left for a car to finish by itself.
pub(crate) struct Skins {
    /// The left half of everything above the lower edge, arches cut out.
    pub all: Mesh,
    pub nose: Mesh,
    pub tail: Mesh,
}

impl Cut {
    pub fn r(&self, p: Vec3) -> Vec3 {
        self.coupe.form.r(p)
    }

    /// Does the front door carry a frame round its glass?
    fn framed(&self) -> bool {
        self.behind.is_some() || (self.door)(Vec3::new(self.coupe.post - 0.05, 0.62, self.coupe.belt + 0.2)) < 0.0
    }

    /// A line on the side, given by (x, z), `off` above the skin.
    pub fn along(&self, l: &[[f32; 2]], off: f32) -> Vec<Vec3> {
        path(&l.iter().map(|p| Vec3::new(p[0], p[1], 0.0)).collect::<Vec<_>>(), 0.010).iter().map(|p| self.coupe.form.side(p.x, p.y, off)).collect()
    }

    /// A thin plate lying on a patch of the skin.
    pub fn plate(&self, all: &Mesh, zone: impl Fn(Vec3) -> f32, proud: f32) -> Mesh {
        all.keep(|p| zone(self.r(p))).offset(proud).hem(0.0012, proud + 0.002, |p| p.x.abs() > 1e-4)
    }

    pub fn dress(&self, b: &mut Bench) -> Skins {
        let f = self.coupe.form;
        let r = |p: Vec3| f.r(p);
        let (cloth, mm) = self.cloth;
        let mild = cloth();
        let lowest = (0..50).map(|i| (self.low)(0.1 * i as f32) - 0.03).fold(0.16, f32::min);
        let all = f.half(self.cell, lowest, 1.42, self.wide).drop(|p| (self.arch)(r(p))).keep(|p| { let q = r(p); (self.low)(q.x) - q.z });
        let (door2, glass2) = self.behind.as_ref().map_or((NOWHERE, NOWHERE), |d| (d.door, d.glass));
        let glass = |q: Vec3| (self.screen)(q).min((self.rear)(q)).min((self.glass)(q)).min((self.quarter)(q)).min(glass2(q));
        let body = all.drop(|p| glass(r(p)));
        let zone = |z: Zone| body.keep(|p| z(r(p)) + GAP);
        let lids = |q: Vec3| (self.nose)(q).min((self.tail)(q)).min((self.hood)(q)).min((self.door)(q)).min(door2(q)).min((self.boot)(q)).min((self.scuttle)(q)).min((self.deck)(q)).min(self.bed.map_or(1.0, |d| (d.gate)(q).min(d.wall(q, 0)).min(d.wall(q, 1)).min(d.wall(q, 2))));
        let rest = body.drop(|p| lids(r(p)) - GAP);
        // roof and quarters are leaded together: no gap, and no fold there
        let seam = |p: Vec3| p.x.abs() > 1e-4 && (self.roof)(r(p)).abs() > 2e-3;
        let (roof, rest) = rest.cut(|p| (self.roof)(r(p)));
        let (sill, rest) = (rest.keep(|p| (self.sill)(r(p)) + GAP * 0.4), rest.drop(|p| (self.sill)(r(p)) - GAP * 0.4));
        let c = &self.coupe;
        let mid = 0.5 * (c.wall + c.post);
        b.stage = 7;
        b.sheet("front wing ~", fold(rest.keep(|p| r(p).x - mid), 0.002, 0.014), Finish::Paint, mm, 13.0 * c.kg, &mild);
        b.sheet("scuttle panel", fold(zone(self.scuttle), 0.002, 0.012).both(), Finish::Paint, mm, 4.0 * c.kg, &mild);
        b.sheet("sill panel ~", fold(sill, 0.0015, 0.010), Finish::Paint, mm, 3.0 * c.kg, &mild);
        b.stage = 5;
        b.sheet("roof", roof.clone().hem(0.002, 0.016, seam).both(), self.over, mm, 19.0 * c.kg, &mild);
        b.sheet("quarter panel ~", rest.keep(|p| mid - r(p).x).hem(0.002, 0.014, seam), Finish::Paint, mm, 24.0 * c.kg, &mild);
        let deck = zone(self.deck);
        if !deck.tris.is_empty() {
            b.sheet("deck panel", fold(deck, 0.002, 0.012).both(), Finish::Paint, mm, 4.0 * c.kg, &mild);
        }
        // under the roof: one lining from screen to rear window, down over the pillars
        let lining = roof.keep(|p| { let q = r(p); (c.belt + 0.02 - q.z).max(q.x - c.quarter[2][0] - 0.05) });
        b.rides("headlining", lining.map(|p| f.tuck(p, 0.045)).both().flipped(), Finish::Lining, 3.0, "roof");
        b.stage = 9;
        if let Some(d) = self.bed {
            self.load(b, &body, d);
            b.stage = 9;
        }
        let (lid, boot) = (zone(self.hood), zone(self.boot));
        // nothing of the frame may show through the lid
        let under = |p: Vec3| if (f.skin)(r(p)) > -0.007 { let q = f.tuck(p, 0.010); Vec3::new(p.x, q.y, q.z) } else { p };
        for (n, m, z, kg, cross) in [("hood", lid, self.hood, 20.0, 0.62f32), ("boot lid", boot, self.boot, 11.0, 0.5)] {
            if m.tris.is_empty() { continue; }
            let (x0, x1) = m.points.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(r(*p).x), b.max(r(*p).x)));
            let xm = x0 + (x1 - x0) * cross;
            let ribs = |q: Vec3| (-(z(q) + 0.080)).min(((q.y - 0.10 - 0.42 * ((q.x - xm) / (x1 - x0)).abs()).abs() - 0.032).min((q.x - xm).abs() - 0.035));
            b.sheet(&format!("{n} frame"), m.clone().offset(-0.018).keep(|p| { let q = r(p); ribs(q).max(z(q) + 0.012) }).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).map(under).both(), Finish::Paint, mm, kg * 0.45 * c.kg, &mild);
            b.sheet(n, fold(m, 0.002, 0.014).both(), Finish::Paint, mm, kg * c.kg, &mild);
        }

        self.leaf(b, &body, self.door, "", 17.0);
        if self.behind.is_some() {
            self.leaf(b, &body, door2, "rear ", 15.0);
        }
        // the panes stand in a little from the skin
        let pane = |z: Zone, inset: f32| all.keep(|p| z(r(p))).offset(-inset);
        let rub = (Finish::Rubber, 0.0055);
        glaze(b, "front door glass ~", pane(self.glass, 0.011), "front door ~", 4.0, 7.0, &toughened(), rub);
        if self.behind.is_some() {
            glaze(b, "rear door glass ~", pane(glass2, 0.011), "rear door ~", 4.0, 6.0, &toughened(), rub);
        }
        b.stage = 5;
        let quarter = pane(self.quarter, 0.011);
        if !quarter.tris.is_empty() {
            glaze(b, "quarter glass ~", quarter, "quarter panel ~", 4.0, 3.0, &toughened(), rub);
        }
        glaze(b, "windscreen", pane(self.screen, 0.004).both(), "scuttle panel", 6.0, 14.0, &laminated(), (Finish::Rubber, 0.0070));
        glaze(b, "rear window", pane(self.rear, 0.004).both(), "roof", 4.0, 9.0, &toughened(), (Finish::Rubber, 0.0070));
        let shine = if self.bright { Finish::Chrome } else { Finish::Black };
        let ring = |z: &dyn Fn(Vec3) -> f32, off: f32, both: bool| {
            let m = all.keep(|p| z(r(p)));
            let m = if both { m.both() } else { m };
            rim_of(&m.offset(off), 420)
        };
        b.rides("windscreen moulding", bead(&ring(&|q| (self.screen)(q) - 0.009, 0.001, true), 0.0075, 0.0055, true), shine, 0.6, "windscreen");
        b.rides("rear window moulding", bead(&ring(&|q| (self.rear)(q) - 0.009, 0.001, true), 0.0075, 0.0055, true), shine, 0.6, "rear window");
        if self.framed() && self.behind.is_none() {
            // such a car trims its frames and gutter itself
            return self.skins(all, &body);
        }
        if self.behind.is_some() {
            for (n, z, on) in [("window frame ~", self.glass, "front door ~"), ("rear window frame ~", glass2, "rear door ~")] {
                b.rides(n, bead(&ring(&|q| z(q) - 0.007, 0.002, false), 0.0085, 0.0045, true), shine, 0.6, on);
            }
            return self.skins(all, &body);
        }
        let side = ring(&|q| (self.glass)(q).min((self.quarter)(q)) - 0.006, 0.002, false);
        // gutter over the glass, bright strip along the belt
        let low = |p: &Vec3| p.y < c.belt + 0.045;
        for (n, on, want) in [("roof gutter ~", "roof", false), ("belt strip ~", "front door ~", true)] {
            let start = (0..side.len()).find(|&i| low(&side[i]) != want && low(&side[(i + 1) % side.len()]) == want).unwrap_or(0) + 1;
            let l: Vec<Vec3> = (0..side.len()).map(|i| side[(start + i) % side.len()]).take_while(|p| low(p) == want).collect();
            if l.len() > 3 {
                let long: f32 = l.windows(2).map(|w| w[0].distance(w[1])).sum();
                b.rides(n, bead(&resample_open(&l, (long / 0.012) as usize), 0.0055, 0.0045, false), shine, 0.4, on);
            }
        }
        if let Some([p, q]) = self.vent {
            let l: Vec<Vec3> = (0..=16).map(|i| { let t = i as f32 / 16.0; f.side(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, -0.006) }).collect();
            b.rides("vent window post ~", bead(&l, 0.007, 0.008, false), shine, 0.6, "front door ~");
        }
        self.skins(all, &body)
    }

    /// Floor, walls and tailgate of the bed.
    fn load(&self, b: &mut Bench, body: &Mesh, d: Bed) {
        let ((cloth, mm), k) = (self.cloth, self.coupe.kg);
        let mild = cloth();
        let part = |i: usize| body.keep(|p| d.wall(self.r(p), i) + GAP * 0.3);
        b.stage = 5;
        let ribbed = part(0).refine(0.012).map(|p| { let q = self.r(p); p + Vec3::Y * 0.007 * ease(-0.2, 0.35, (q.y * std::f32::consts::TAU / 0.115).cos()) * ease(d.from + 0.03, d.from + 0.07, q.x) * ease(d.to - 0.02, d.to - 0.06, q.x) });
        b.sheet("bed floor", ribbed.both(), Finish::Paint, 1.1, 24.0 * k, &mild);
        b.sheet("bed front", part(1).hem(0.002, 0.012, |p| p.x > 1e-4).both(), Finish::Paint, mm, 6.0 * k, &mild);
        b.sheet("bed side ~", part(2), Finish::Paint, mm, 9.0 * k, &mild);
        b.stage = 9;
        b.sheet("tailgate", fold(body.keep(|p| (d.gate)(self.r(p)) + GAP), 0.002, 0.012).both(), Finish::Paint, 1.0, 19.0 * k, &mild);
    }

    fn skins(&self, all: Mesh, body: &Mesh) -> Skins {
        Skins { nose: body.keep(|p| (self.nose)(self.r(p)) + GAP), tail: body.keep(|p| (self.tail)(self.r(p)) + GAP), all }
    }

    /// A door with its casing, beams and fittings. `n` is "" for the front door.
    fn leaf(&self, b: &mut Bench, body: &Mesh, door: Zone, n: &str, kg: f32) {
        let f = self.coupe.form;
        let c = &self.coupe;
        let r = |p: Vec3| f.r(p);
        let ((cloth, mm), hot) = (self.cloth, hot());
        let mild = cloth();
        let (skin, casing_of) = (if n.is_empty() { "front door ~" } else { "rear door ~" }, format!("{n}door casing ~"));
        let framed = self.framed();
        b.stage = 6;
        let leaf = body.keep(|p| door(r(p)) + GAP);
        b.sheet(skin, fold(leaf.clone(), 0.002, 0.022), Finish::Paint, mm, kg * c.kg, &mild);
        // the casing leans in to an arm rest, with a roll along the top
        let (x0, x1) = leaf.points.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(r(*p).x), b.max(r(*p).x)));
        let (rest_z, belt) = (c.floor + 0.385, c.belt);
        let pressed = |p: Vec3| {
            let q = r(p);
            let along = ease(x0 + 0.30, x0 + 0.40, q.x) * ease(x1 - 0.06, x1 - 0.16, q.x);
            let arm = 0.052 * ease(rest_z - 0.050, rest_z - 0.030, q.z) * ease(rest_z + 0.022, rest_z + 0.006, q.z) * along;
            let roll = 0.020 * ease(belt - 0.090, belt - 0.055, q.z);
            let u = (q.x - x0 - 0.12) / 0.045;
            let pleat = 0.0035 * (1.0 - (u.fract() - 0.5).abs() * 2.0).max(0.0).powf(0.4) * ease(x0 + 0.08, x0 + 0.12, q.x) * ease(x1 - 0.06, x1 - 0.10, q.x) * ease(c.floor + 0.20, c.floor + 0.23, q.z) * ease(rest_z - 0.055, rest_z - 0.075, q.z);
            p - Vec3::X * (arm + roll + pleat)
        };
        let casing = leaf.clone().offset(-0.058).keep(|p| { let q = r(p); (door(q) + 0.030).max(if framed { q.z - belt - 0.004 } else { -1.0 }) });
        b.sheet(&casing_of, casing.map(pressed).hem(0.004, 0.014, |_| true), Finish::Leather, 2.0, 4.0, &plastic());
        let at = |x: f32, z: f32, d: f32| f.side(x, z, -d);
        let zb = c.floor + 0.33;
        // bars follow the panel they stiffen
        let run = |a: f32, z: f32, h: f32, d: f32| (0..=8).map(|i| at(a + (z - a) * i as f32 / 8.0, h, d)).collect::<Vec<_>>();
        let free = |z: f32| (0..200).map(|i| x0 + 0.1 + 0.01 * i as f32).find(|x| (self.arch)(Vec3::new(*x, 0.9, z)) < 0.05).unwrap_or(f32::MAX);
        b.sheet(&format!("{n}door beam ~"), beam(&run(x0 + 0.06, (x1 - 0.05).min(free(zb)), zb, 0.047), 0.014, 0.045), Finish::Under, 1.5, 6.0, &hot);
        b.sheet(&format!("{n}window lift ~"), beam(&run(x0 + 0.30, x1 - 0.12, belt - 0.10, 0.045), 0.008, 0.016), Finish::Under, 1.5, 2.2, &hot);
        // pull, winder and lock on the casing
        let inner = |x: f32, z: f32, d: f32| f.side(x, z, -0.058 - d);
        let w = inner(x0 + 0.33, rest_z + 0.075, 0.004);
        b.rides(&format!("{n}window winder ~"), turned(w, Vec3::NEG_X, &[[0.0, 0.020], [0.012, 0.018], [0.016, 0.0]], 28).with(&rod(w - Vec3::X * 0.014, w + Vec3::new(-0.026, 0.045, 0.075), 0.0055)).with(&turned(w + Vec3::new(-0.024, 0.045, 0.075), Vec3::NEG_X, &[[0.0, 0.0], [0.0, 0.010], [0.020, 0.012], [0.026, 0.008], [0.027, 0.0]], 20)), Finish::Chrome, 0.3, &casing_of);
        let w = inner(x0 + 0.52, rest_z + 0.115, 0.004);
        b.rides(&format!("{n}inner door handle ~"), turned(w, Vec3::NEG_X, &[[0.0, 0.016], [0.012, 0.014], [0.015, 0.0]], 24).with(&beam(&[w - Vec3::X * 0.014, w + Vec3::new(-0.022, 0.004, 0.10)], 0.0035, 0.009)), Finish::Chrome, 0.2, &casing_of);
        b.rides(&format!("{n}casing strip ~"), bead(&(0..=40).map(|i| { let x = x0 + 0.10 + (x1 - x0 - 0.18) * i as f32 / 40.0; pressed(inner(x, rest_z + 0.050, 0.001)) }).collect::<Vec<_>>(), 0.002, 0.0035, false), Finish::Chrome, 0.1, &casing_of);
    }

    /// Welds, hinges and latches of the panels; nose and tail are up to the car.
    pub fn hang(&self, b: &mut Bench) {
        let c = &self.coupe;
        let f = c.form;
        let boxy = self.bed.is_some();
        for (x, y, reach, kn) in [
            ("sill panel ~", "sill ~", 0.12, 7.0), ("sill panel ~", "quarter panel ~", 0.03, 6.0), ("sill panel ~", "front wing ~", 0.03, 6.0),
            ("deck panel", "quarter panel ~", 0.24, 7.0), ("deck panel", "roof", 0.09, 6.0), ("deck panel", "parcel shelf", 0.14, 6.0),
            ("door casing ~", "front door ~", 0.08, 2.5), ("door beam ~", "front door ~", 0.09, 9.0), ("window lift ~", "front door ~", 0.08, 7.0),
        ] {
            if boxy && x == "deck panel" { continue; }
            b.weld(x, y, reach, 0.045, kn);
        }
        b.weld("front door glass ~", "window lift ~", 0.17, 0.10, 2.5);
        if let Some(d) = &self.behind {
            self.four(b, d.lock);
        }
        b.weld("windscreen", "screen pillar ~", 0.09, 0.05, 2.5);
        b.weld("rear window", if boxy { "bed front" } else { "deck panel" }, 0.13, 0.05, 2.5);
        if b.parts.iter().any(|p| p.name == "quarter glass left") {
            b.weld("quarter glass ~", "rear post ~", 0.16, 0.06, 2.5);
        }
        let lid = |b: &Bench, n: &str, last: bool| {
            let m = &b.parts.iter().find(|p| p.name == n).expect("a lid").mesh;
            m.points.iter().map(|p| f.r(*p).x).fold(if last { f32::MIN } else { f32::MAX }, if last { f32::max } else { f32::min })
        };
        let (h0, h1) = (lid(b, "hood frame", false), lid(b, "hood frame", true));
        b.bolt("hood frame", "apron ~", f.top(h1 - 0.12, 0.60, -0.030), 15.0);
        b.bolt("hood frame", "scuttle panel", f.top(h1 - 0.03, 0.56, -0.025), 12.0);
        b.bolt_once("hood frame", "radiator support", f.top(h0 + 0.06, 0.0, -0.030), 9.0);
        if let Some(d) = self.bed {
            for (x, y, reach, kn) in [
                ("bed floor", "bed side ~", 0.03, 8.0), ("bed floor", "bed front", 0.03, 8.0), ("bed front", "bed side ~", 0.03, 8.0), ("bed side ~", "quarter panel ~", 0.03, 8.0), ("bed front", "roof", 0.05, 7.0), ("bed front", "rear seat wall", 0.16, 6.0),
                ("bed floor", "rear rail ~", 0.17, 9.0), ("bed floor", "boot floor", 0.14, 5.0), ("bed floor", "lower back", 0.10, 7.0), ("bed side ~", "rear wheelhouse ~", 0.12, 7.0),
            ] {
                b.weld(x, y, reach, 0.045, kn);
            }
            for y in [0.12, 0.50] {
                b.bolt("tailgate", "bed floor", f.c(d.to + 0.005, y, d.floor + 0.012), 14.0);
            }
            b.bolt("tailgate", "quarter panel ~", f.side(d.to + 0.03, c.belt - 0.06, -0.10), 11.0);
            return;
        }
        let (t0, t1) = (lid(b, "boot lid frame", false), lid(b, "boot lid frame", true));
        b.bolt("boot lid frame", "deck panel", f.top(t0 + 0.03, 0.45, -0.025), 12.0);
        b.bolt_once("boot lid frame", "lower back", f.top(t1 - 0.05, 0.0, -0.030), 9.0);
    }

    /// The posts between and behind the doors of a saloon, and what hangs on them.
    fn four(&self, b: &mut Bench, lock: f32) {
        let c = &self.coupe;
        let f = c.form;
        let hot = hot();
        let at = |x: f32, z: f32, d: f32| f.tuck(f.c(x, 0.95, z), d);
        let post = |l: Vec<Vec3>, w: f32, d: f32| Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(bevy_math::Vec2::from), true, false, |_| Vec3::Z, |_| 1.0);
        let inside = |x: f32, z: f32| f.side(x, z, 0.0) - Vec3::X * 0.058;
        let head = f.top(c.post + 0.04, 0.45, 0.0).y;
        b.stage = 1;
        b.sheet("centre post ~", post(vec![at(c.post + 0.064, c.belt - 0.13, 0.078), inside(c.post + 0.055, c.belt + 0.10), inside(c.post + 0.045, head - 0.095)], 0.018, 0.034), Finish::Under, 1.4, 3.6 * c.kg, &hot);
        let rise = c.tyre.hub + 0.375;
        b.sheet("rear lock post ~", post(vec![at(lock - 0.045, rise + 0.02, 0.070), at(lock + 0.035, c.belt - 0.05, 0.064), at(lock + 0.055, c.belt + 0.03, 0.062)], 0.022, 0.036), Finish::Under, 1.4, 2.4 * c.kg, &hot);
        // the post the front door shuts on stands clear of the quarters here
        b.fixes.retain(|x| !matches!(x, crate::rig::Fix::Seam { a, b, .. } if a.starts_with("lock post") && b.starts_with("quarter panel")));
        for (x, y, reach, kn) in [
            ("rear door casing ~", "rear door ~", 0.08, 2.5), ("rear door beam ~", "rear door ~", 0.09, 9.0), ("rear window lift ~", "rear door ~", 0.08, 7.0),
            ("centre post ~", "lock post ~", 0.09, 11.0), ("centre post ~", "roof rail ~", 0.10, 10.0), ("rear lock post ~", "quarter panel ~", 0.09, 9.0), ("rear lock post ~", "rear wheelhouse ~", 0.14, 9.0), ("rear lock post ~", "rear post ~", 0.24, 9.0),
        ] {
            b.weld(x, y, reach, 0.045, kn);
        }
        b.weld("rear door glass ~", "rear window lift ~", 0.17, 0.10, 2.5);
        for z in [c.floor + 0.20, c.belt - 0.20] {
            b.bolt("rear door ~", "lock post ~", f.side(c.post + 0.060, z, -0.02), 20.0);
        }
        b.bolt("rear door ~", "rear lock post ~", f.side(lock - 0.020, c.belt - 0.10, -0.02), 11.0);
    }

    /// A bright bar swelling out of the skin between two heights.
    pub fn bumper(&self, all: &Mesh, z: [f32; 2], zone: impl Fn(Vec3) -> f32, out: f32, swell: f32) -> Mesh {
        let f = self.coupe.form;
        let (mid, half) = (0.5 * (z[0] + z[1]), 0.5 * (z[1] - z[0]));
        all.keep(|p| ((p.y - mid).abs() - half).max(zone(f.r(p)))).map(|p| {
            let s = (p.y - mid) / half;
            let n = f.out(p);
            p + Vec3::new(n.x, 0.0, n.z).normalize_or_zero() * (out + swell * (1.0 - s * s).max(0.0).sqrt())
        }).hem(0.006, out + 0.006, |p| p.x > 1e-4).both()
    }

    /// Bright lips round the wheel arches.
    pub fn lips(&self, b: &mut Bench, finish: Finish) {
        let f = self.coupe.form;
        for (n, x, on) in [("front arch lip ~", f.axle, "front wing ~"), ("rear arch lip ~", f.rear, "quarter panel ~")] {
            let mut l = vec![];
            for i in 0..=90 {
                let a = std::f32::consts::PI * (i as f32 / 90.0);
                let (s, k) = a.sin_cos();
                // out from the hub until the arch ends
                let (mut lo, mut hi) = (0.20f32, 0.62f32);
                for _ in 0..18 {
                    let m = 0.5 * (lo + hi);
                    let q = Vec3::new(x - k * m, 0.9, 0.30 + s * m);
                    if (self.arch)(q) < 0.0 { lo = m } else { hi = m }
                }
                let (px, pz) = (x - k * lo, 0.30 + s * lo);
                if pz > (self.low)(px) + 0.004 && lo < 0.61 { l.push(f.side(px, pz, 0.0015)) }
            }
            b.rides(n, bead(&l, 0.004, 0.005, false), finish, 0.3, on);
        }
    }
}

fn resample_open(l: &[Vec3], n: usize) -> Vec<Vec3> {
    // there and back again gives a ring; keep the way there
    let mut ring = l.to_vec();
    ring.extend(l.iter().rev().skip(1).take(l.len() - 2));
    resample(&ring, n * 2).into_iter().take(n + 1).collect()
}

/// How the cabin is furnished.
pub(crate) struct Cabin<'a> {
    /// Front edge of the front cushions: x, distance from the middle, z.
    pub seat: [f32; 3],
    pub bucket: Bucket,
    /// Front of the rear cushion and its height.
    pub back: [f32; 2],
    /// The section of the dash from its foot at the screen over the top and down to the knees.
    pub dash: &'a [[f32; 2]],
    pub dash_wide: f32,
    pub dash_finish: Finish,
    pub helm: Helm<'a>,
    pub pedals: usize,
}

impl Cut {
    pub fn furnish(&self, b: &mut Bench, k: &Cabin) {
        self.chairs(b, k.seat, &k.bucket, None);
        self.line_floor(b, k.back);
        self.facing(b, k);
        self.overhead(b);
    }

    /// The front seats; `own` is padding of the car's own.
    pub fn chairs(&self, b: &mut Bench, s: [f32; 3], k: &Bucket, own: Option<Mesh>) {
        let (f, fl) = (self.coupe.form, self.coupe.floor);
        b.stage = 5;
        bucket_in(b, &Bucket { front: f.c(s[0], s[1], s[2]), ..*k }, fl + 0.012, own);
        for x in [0.10, 0.40] {
            for y in [-0.16, 0.16] {
                b.bolt("seat shell ~", "front floor", f.c(s[0] + x, s[1] + y, fl + 0.02), 8.0);
            }
        }
    }

    /// The rear seat (its front edge and height), carpets, and the trim along the sides.
    pub fn line_floor(&self, b: &mut Bench, back: [f32; 2]) {
        let c = &self.coupe;
        let f = c.form;
        let (fl, w) = (c.floor, c.wall);
        let wide = c.rails + 0.17;
        let boxy = self.bed.is_some();
        let [bx, bz] = back;
        let tall = (c.belt - 0.02 - bz).max(0.36);
        if !boxy {
        let (cushion, rest) = bench_seat(bx + 0.25 - f.axle, bz, 0.50, tall, wide);
        b.lump("rear seat", cushion, Finish::Leather, 14.0, "rear seat");
        b.lump("rear seat back", rest, Finish::Leather, 13.0, "rear seat");
        for x in [0.10, 0.36] {
            b.bolt("rear seat", "rear floor", f.c(bx + x, 0.35, fl + 0.05), 7.0);
        }
        b.bolt("rear seat back", "rear seat wall", f.c(bx + 0.62, 0.35, bz + 0.25), 6.0);
        }
        let mat = |a: f32, z: f32| Mesh::grid(((z - a) / 0.02) as usize, 80, move |s, t| {
            let x = a + (z - a) * s;
            let y = (f.side(x.max(w + 0.05), fl + 0.05, 0.0).x - 0.120) * (2.0 * t - 1.0);
            f.c(x, y, self.coupe.floor_at(x, y) + 0.016)
        });
        b.rides("front carpet", mat(w + 0.02, c.post), Finish::Carpet, 6.0, "front floor");
        b.rides("rear carpet", mat(c.post, bx + 0.20), Finish::Carpet, 4.0, "rear floor");
        b.rides("toe board", Mesh::grid(20, 60, |s, t| {
            let y = 0.62 * (2.0 * t - 1.0);
            f.c(w + 0.030 - 0.010 * s, y, self.coupe.floor_at(w + 0.03, y) + 0.016 + 0.30 * s)
        }), Finish::Carpet, 2.0, "bulkhead");
        // side trim by the rear seat, and what covers the inside of the sills
        let side = Mesh::grid(44, 44, |s, t| {
            let from = self.behind.as_ref().map_or(c.post + 0.075, |d| d.lock - 0.10);
            let (x, z) = (from + (bx + 0.735 - from) * s, fl + 0.05 + (c.belt - fl - 0.055) * t);
            f.tuck(f.c(x, 1.02, z), 0.095)
        });
        let side = side.drop(|p| { let q = f.r(p); (self.arch)(Vec3::new(q.x, 0.9, q.z)) - 0.030 });
        if !boxy {
            b.rides("rear side trim ~", side.flipped(), Finish::Leather, 2.5, "quarter panel ~");
        }
        let kick = Mesh::grid(20, 24, |s, t| f.tuck(f.c(w + 0.02 + 0.13 * s, 1.02, fl + 0.05 + 0.42 * t), 0.150));
        b.rides("kick panel ~", kick.flipped(), Finish::Leather, 0.8, "hinge post ~");
        b.rides("sill plate ~", Mesh::grid(60, 8, |s, t| {
            let x = w + 0.16 + (c.post - w - 0.18) * s;
            let y = f.side(x, fl + 0.125, 0.0).x - 0.030;
            f.c(x, y - 0.085 * (1.0 - t), fl + 0.127 + 0.0015 * ((t * 40.0).sin()))
        }).flipped(), Finish::Steel, 0.8, "sill ~");
        if let Some(d) = &self.behind {
            b.rides("rear sill plate ~", Mesh::grid(50, 8, |s, t| {
                let x = c.post + 0.11 + (d.lock - c.post - 0.42) * s;
                let y = f.side(x, fl + 0.125, 0.0).x - 0.030;
                f.c(x, y - 0.085 * (1.0 - t), fl + 0.127 + 0.0015 * ((t * 40.0).sin()))
            }).flipped(), Finish::Steel, 0.6, "sill ~");
        }
    }

    /// Dash, wheel and pedals.
    fn facing(&self, b: &mut Bench, k: &Cabin) {
        let c = &self.coupe;
        let f = c.form;
        let (fl, w, s) = (c.floor, c.wall, k.seat);
        let line = Curve::new(k.dash);
        b.sheet("dash", Mesh::grid(76, 120, |s, t| {
            let [x, z] = line.at(line.len() * s);
            let y = (2.0 * t - 1.0) * k.dash_wide;
            f.c(x + 0.035 * (y / k.dash_wide).powi(4), y, z)
        }), k.dash_finish, 1.2, 9.0, &mild());
        b.weld("dash", "scuttle box", 0.20, 0.10, 6.0);
        b.weld("dash", "hinge post ~", 0.24, 0.05, 7.0);
        let h = &k.helm;
        let foot = f.c(w + 0.010, s[1] - 0.005, h.at.y - (f.r(h.at).x - w) * 0.42);
        helm(b, h, foot, f.c(f.axle + 0.29, c.rails - 0.085, fl + 0.24));
        b.bolt_once("steering column", "bulkhead", foot, 9.0);
        b.bolt_once("steering column", "dash", h.at - h.axis.normalize() * 0.16, 9.0);
        pedals(b, f.c(w + 0.17, s[1] - 0.115, fl + 0.13), k.pedals, 0.115, "bulkhead");
    }

    /// Mirror, visors and lamp.
    pub fn overhead(&self, b: &mut Bench) {
        let c = &self.coupe;
        let f = c.form;
        let top = c.pillar[2];
        let m = f.top(top[0] - 0.05, 0.0, -0.085);
        b.rides("mirror", boxed(m, [0.115, 0.027, 0.010], 0.010).with(&rod(m, m + Vec3::new(0.0, 0.070, -0.015), 0.006)), Finish::Chrome, 0.4, "screen header");
        b.rides("mirror face", boxed(m - Vec3::Z * 0.0102, [0.110, 0.022, 0.001], 0.001), Finish::Mirror, 0.05, "screen header");
        b.rides("sun visor ~", Mesh::grid(14, 40, |s, t| {
            let (x, y) = (top[0] + 0.030 + 0.150 * s, 0.10 + 0.42 * t);
            f.top(x, y, -0.092 - 0.006 * s)
        }).thick(0.012), Finish::Lining, 0.5, "screen header");
        let lamp = f.top(0.5 * (top[0] + c.quarter[0][0]), 0.0, -0.082);
        b.rides("roof lamp", boxed(lamp, [0.045, 0.008, 0.045], 0.006), Finish::White, 0.2, "roof");
    }

    /// The box between the front seats: its ridge as (x, z), half its width, a bright plate on
    /// top and a lever with its knob.
    pub fn console(&self, b: &mut Bench, ridge: &[[f32; 2]], wide: f32, lever: f32, knob: Finish) {
        let f = self.coupe.form;
        let line = Curve::new(ridge);
        let (a, z) = (ridge[0][0], ridge[ridge.len() - 1][0]);
        let top = |x: f32| crate::works::glide(ridge, x);
        b.rides("console", Mesh::grid(60, 40, |s, t| {
            let [x, h] = line.at(line.len() * s);
            let q = t * 2.0 - 1.0;
            f.c(x, wide * (q.abs() / 0.72).min(1.0) * q.signum(), h - 0.150 * ease(0.72, 1.0, q.abs()))
        }), Finish::Black, 4.0, "front floor");
        let (p, q) = (a + 0.09, z - 0.28);
        b.rides("console plate", Mesh::grid(40, 6, |s, t| { let x = p + (q - p) * s; f.c(x, wide * 0.66 * (2.0 * t - 1.0), top(x) + 0.003) }), Finish::Steel, 0.4, "front floor");
        stick(b, f.c(lever, 0.0, top(lever) + 0.002), 0.165, (0.021, knob), true, "front floor");
        b.rides("console lid", boxed(f.c(z - 0.14, 0.0, top(z - 0.14) + 0.004), [wide * 0.86, 0.012, 0.100], 0.010), Finish::Leather, 0.5, "front floor");
    }

    /// A door mirror on a stalk: x, z of its foot.
    pub fn mirror(&self, b: &mut Bench, x: f32, z: f32, finish: Finish, round: bool) {
        let foot = self.coupe.form.side(x, z, 0.0);
        let m = foot + Vec3::new(0.085, 0.090, -0.040);
        let shell = if round {
            turned(m - Vec3::Z * 0.002, Vec3::Z, &[[0.0, 0.055], [0.006, 0.058], [0.024, 0.050], [0.040, 0.026], [0.045, 0.0]], 48)
        } else {
            Mesh::grid(26, 48, |a, t| {
                let (s, c) = (t * std::f32::consts::TAU).sin_cos();
                let e = (s.abs().powf(3.2) + c.abs().powf(3.2)).powf(-1.0 / 3.2);
                let q = (1.0 - a).powf(0.5);
                m + Vec3::new(0.074 * c * e * q, 0.045 * s * e * q, 0.085 * a.powf(0.6))
            })
        };
        b.rides("door mirror ~", shell.with(&Mesh::tube(&path(&[foot, foot + Vec3::new(0.030, 0.050, -0.010), m + Vec3::new(-0.01, -0.02, 0.012)], 0.006), 0.010, 16)).with(&boxed(foot, [0.006, 0.014, 0.034], 0.006)), finish, 0.9, "front door ~");
        let glass = if round { turned(m, Vec3::NEG_Z, &[[0.0, 0.053], [0.003, 0.050], [0.003, 0.0]], 48) } else { boxed(m, [0.066, 0.038, 0.002], 0.002) };
        b.rides("mirror glass ~", glass, Finish::Mirror, 0.1, "front door ~");
    }

    /// A bright pull lying on the door.
    pub fn handle(&self, b: &mut Bench, x: f32, z: f32) {
        let f = self.coupe.form;
        let m = f.side(x, z, 0.0);
        b.rides("door handle ~", beam(&[m + Vec3::new(0.018, 0.004, 0.085), m + Vec3::new(0.022, 0.0, 0.0), m + Vec3::new(0.018, 0.0, -0.055)], 0.0045, 0.011).with(&boxed(f.side(x - 0.070, z, 0.008), [0.010, 0.013, 0.014], 0.005)).with(&boxed(f.side(x + 0.050, z, 0.008), [0.012, 0.015, 0.018], 0.006)).with(&turned(f.side(x + 0.045, z - 0.042, 0.0), Vec3::X, &[[0.0, 0.011], [0.004, 0.010], [0.005, 0.0]], 24)), Finish::Chrome, 0.4, "front door ~");
    }
}
