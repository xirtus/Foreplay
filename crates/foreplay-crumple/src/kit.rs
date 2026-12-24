// SPDX-License-Identifier: MPL-2.0
//! What every car here is made with: named parts, finishes, and the plain shapes of the workshop.

use crate::rig::{Fix, Item, Role};
use crate::shape::{Curve, Mesh, ease};
use crate::vehicle::{Matter, MatterKind};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// What a part is finished in; the renderer and the crash solver both read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Finish {
    Paint,
    /// The car's second colour.
    Second,
    /// A third paint, in the colour the trim gives its carpet: for what has no carpet.
    Third,
    /// Grained plastic, bare, in the car's second colour.
    Moulded,
    /// The same in the dark grey of sills and arches.
    Cladding,
    /// Painted, but out of sight and plain.
    Under,
    Chrome,
    Steel,
    Iron,
    Alloy,
    /// Silver lacquer, as on cast wheels.
    Silver,
    /// Bare stainless steel, brushed lengthways.
    Brushed,
    Copper,
    Tube,
    Glass,
    /// Tinted, and shatters rather than cracks.
    Pane,
    /// As dark as the panes behind the front doors of a family wagon.
    Smoked,
    LampGlass,
    /// Lamp glass pressed with upright ribs, as on old headlamps.
    Fluted,
    Mirror,
    Red,
    Amber,
    /// Coloured lamp covers one can see the reflector through.
    RedLens,
    AmberLens,
    /// The lens over a police lamp.
    BlueLens,
    /// Deep red tape along the sides.
    Tape,
    Tyre,
    /// The band on a whitewall tyre.
    White,
    Rubber,
    Leather,
    Carpet,
    Wood,
    /// Dark veneer under a dull varnish.
    Walnut,
    Cloth,
    /// Pale cloth under the roof.
    Lining,
    Black,
    Dial,
    /// Woven carbon under clear lacquer.
    Carbon,
    /// The hard gold-coloured coat on racing fork tubes, chains and callipers.
    Gold,
    /// Bare exhaust metal, tanned by the heat.
    Titanium,
    /// Woven cloth in the colour of the seats.
    Weave,
    /// Moulded trim in the colour of the seats: dash, door casings, steering column.
    Fascia,
    /// The darker moulding that goes with it.
    FasciaDark,
    /// Lit tubes, figures and lamps that shine by themselves, by colour.
    GlowBlue,
    GlowAmber,
    GlowRed,
    GlowGreen,
}

impl Finish {
    pub const ALL: [Self; 47] = [
        Self::Paint,
        Self::Second,
        Self::Third,
        Self::Moulded,
        Self::Cladding,
        Self::Under,
        Self::Chrome,
        Self::Steel,
        Self::Iron,
        Self::Alloy,
        Self::Silver,
        Self::Brushed,
        Self::Copper,
        Self::Tube,
        Self::Glass,
        Self::Pane,
        Self::Smoked,
        Self::LampGlass,
        Self::Fluted,
        Self::Mirror,
        Self::Red,
        Self::Amber,
        Self::RedLens,
        Self::AmberLens,
        Self::BlueLens,
        Self::Tape,
        Self::Tyre,
        Self::White,
        Self::Rubber,
        Self::Leather,
        Self::Carpet,
        Self::Wood,
        Self::Walnut,
        Self::Cloth,
        Self::Lining,
        Self::Black,
        Self::Dial,
        Self::Carbon,
        Self::Gold,
        Self::Titanium,
        Self::Weave,
        Self::Fascia,
        Self::FasciaDark,
        Self::GlowBlue,
        Self::GlowAmber,
        Self::GlowRed,
        Self::GlowGreen,
    ];
}

/// One part, in place on the car.
#[derive(Clone, Debug)]
pub struct Piece {
    pub name: String,
    pub mesh: Mesh,
    pub finish: Finish,
    /// Sheet thickness in metres; 0 for solid parts.
    pub sheet: f32,
    /// Kilograms.
    pub mass: f32,
    /// When it goes on: 0 is first.
    pub stage: u8,
    /// What it does in a crash.
    pub role: Role,
    /// A plain stand-in to do the crashing where the drawn part is too fussy.
    pub cage: Option<Mesh>,
}

/// `u` behind the front axle, `y` left of the middle, `h` above the road.
#[must_use]
pub fn at(u: f32, y: f32, h: f32) -> Vec3 {
    Vec3::new(y, h, -u)
}

pub(crate) struct Shop<'a>(pub &'a mut Vec<Piece>);

impl Shop<'_> {
    pub fn put(&mut self, name: &str, mesh: Mesh, finish: Finish, sheet: f32, mass: f32, stage: u8) {
        self.0.push(Piece { name: name.into(), mesh, finish, sheet, mass, stage, role: Role::Rides(String::new()), cage: None });
    }
    /// One for each side; `mass` is for one.
    pub fn pair(&mut self, name: &str, mesh: Mesh, finish: Finish, sheet: f32, mass: f32, stage: u8) {
        let other = mesh.mirrored();
        self.put(&format!("{name} left"), mesh, finish, sheet, mass, stage);
        self.put(&format!("{name} right"), other, finish, sheet, mass, stage);
    }
}

pub(crate) fn ellipse(a: f32, b: f32, n: usize) -> Vec<Vec2> {
    (0..n).map(|i| Vec2::from_angle(i as f32 / n as f32 * TAU) * Vec2::new(a, b)).collect()
}

/// Ends of a rod drawn in to a point.
pub(crate) fn bullet(t: f32) -> f32 {
    let e = (1.0 - (2.0 * t - 1.0).abs()) * 6.0;
    if e >= 1.0 { 1.0 } else { (1.0 - (1.0 - e).powi(2)).max(0.0004).sqrt() }
}

#[must_use]
pub fn blob(half: Vec3) -> Mesh {
    Mesh::grid(20, 32, |a, b| {
        let (s, c) = (a * PI).sin_cos();
        let (p, q) = (b * TAU).sin_cos();
        Vec3::new(s * p, c, s * q) * half
    })
}

/// A turned part standing on `from`, its axis along `dir`; the profile runs (along, radius).
#[must_use]
pub fn turned(from: Vec3, dir: Vec3, profile: &[[f32; 2]], n: usize) -> Mesh {
    let p: Vec<Vec2> = profile.iter().map(|p| Vec2::from(*p)).collect();
    Mesh::lathe(&p, n).turned(Quat::from_rotation_arc(Vec3::X, dir.normalize())).moved(from)
}

pub(crate) fn rod(a: Vec3, b: Vec3, r: f32) -> Mesh {
    Mesh::tube(&[a, b], r, 14)
}

#[must_use]
pub fn boxed(mid: Vec3, half: [f32; 3], r: f32) -> Mesh {
    Mesh::block(Vec3::from(half), r).moved(mid)
}

/// Helical spring from `a` to `b`.
pub(crate) fn coil(a: Vec3, b: Vec3, r: f32, wire: f32, turns: f32) -> Mesh {
    let d = (b - a).normalize();
    let x = d.any_orthonormal_vector();
    let y = d.cross(x);
    let n = (turns * 20.0) as usize;
    let line: Vec<Vec3> = (0..=n).map(|i| {
        let t = i as f32 / n as f32;
        let (s, c) = (t * turns * TAU).sin_cos();
        a.lerp(b, t) + (x * c + y * s) * r
    }).collect();
    let ring = ellipse(wire, wire, 8);
    Mesh::sweep(&line, &ring, true, false, |_| d, |_| 1.0)
}

pub(crate) fn resample(ring: &[Vec3], n: usize) -> Vec<Vec3> {
    let mut run = vec![0.0f32];
    for i in 0..ring.len() {
        run.push(run[i] + ring[i].distance(ring[(i + 1) % ring.len()]));
    }
    let all = run[ring.len()];
    let pts: Vec<Vec3> = (0..n).map(|k| {
        let t = all * k as f32 / n as f32;
        let i = run.partition_point(|r| *r <= t).clamp(1, ring.len()) - 1;
        ring[i].lerp(ring[(i + 1) % ring.len()], (t - run[i]) / (run[i + 1] - run[i]).max(1e-9))
    }).collect();
    // the cut leaves a fine zigzag; three rounds take it out
    let mut p = pts;
    for _ in 0..3 {
        p = (0..n).map(|i| p[i] * 0.5 + (p[(i + 1) % n] + p[(i + n - 1) % n]) * 0.25).collect();
    }
    p
}

pub(crate) fn metal(low: f32, high: f32, tears: f32) -> Matter {
    // mild sheet: hardens as it is worked, and answers harder the faster it is struck
    Matter {
        kind: MatterKind::Metal,
        density: 7850.0,
        young: 2.05e11,
        poisson: 0.3,
        yield_curve: vec![[0.0, low], [0.05, low + 0.45 * (high - low)], [0.15, low + 0.75 * (high - low)], [0.4, high], [1.5, high * 1.15]],
        fail_strain: tears,
        rate_c: 802.0,
        rate_p: 3.585,
        ..Matter::default()
    }
}

/// The size of a tyre: outer radius, width, bead, and how high its hub rides above the road.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tyre {
    pub r: f32,
    pub wide: f32,
    pub bead: f32,
    pub hub: f32,
    /// Open tread blocks for soft ground, not ribs for the road.
    pub blocks: bool,
}

impl Tyre {
    /// The outline all tyres here share, from the inner bead round the tread to the outer bead,
    /// drawn for a bead of 0.190 and an outer radius of 0.332: x, radius.
    fn outline() -> Curve<2> {
        let half = [[0.058, 0.190], [0.066, 0.196], [0.071, 0.206], [0.079, 0.232], [0.0835, 0.258], [0.082, 0.284], [0.075, 0.305], [0.066, 0.3165], [0.060, 0.3205], [0.052, 0.3245], [0.036, 0.3288], [0.018, 0.3312], [0.0, 0.332]];
        let mut k: Vec<[f32; 2]> = half.iter().map(|p| [-p[0], p[1]]).collect();
        k.extend(half.iter().rev().skip(1).copied());
        Curve::new(&k)
    }

    /// From the shared drawing to this size, with the weight of the car on it.
    fn place(self, x: f32, r: f32, turn: f32) -> Vec3 {
        let r = self.bead + (r - 0.190) * (self.r - self.bead) / 0.142;
        let (s, c) = turn.sin_cos();
        let mut p = Vec3::new(x * self.wide / 0.167, r * c, r * s);
        // flat foot, and the wall above it swells
        let foot = -self.hub;
        if p.y < foot + 0.05 {
            p.x += p.x.signum() * 0.006 * ease(foot + 0.05, foot, p.y) * ease(0.0, 0.06, p.x.abs());
        }
        p.y = p.y.max(foot);
        p
    }

    /// Ribbed cross-ply tread, standing on the road. The hub is at the origin, outside is +x.
    pub fn mesh(self) -> Mesh {
        let c = Self::outline();
        Mesh::grid(230, 900, |a, b| {
            let [x, mut r] = c.at(c.len() * a);
            // five zigzag ribs, small cuts across them, plain wall below the shoulder
            if self.blocks && r > 0.296 {
                // rows of blocks, each pushed on from the last, open at the shoulder
                let row = (x / 0.0235).round();
                let across = ((x / 0.0235 - row).abs() - 0.5).abs() * 0.0235;
                let wave = ((b * 46.0 + 0.5 * row.rem_euclid(2.0) + 0.20 * (x * 130.0).sin()).fract() - 0.5).abs() * TAU * 0.332 / 46.0;
                let mut cut = (1.0 - ease(0.0016, 0.0034, across)) * ease(0.064, 0.058, x.abs());
                cut = cut.max(1.0 - ease(0.0026, 0.0048, wave));
                cut = cut.max(0.45 * (1.0 - ease(0.0004, 0.0011, (wave - 0.0125).abs())));
                r -= cut * 0.0080 * ease(0.296, 0.304, r);
            } else if r > 0.300 {
                let zig = ((b * 96.0).fract() - 0.5).abs() * 4.0 - 1.0;
                let mut cut: f32 = 0.0;
                for g in [-0.040, -0.0135, 0.0135, 0.040f32] {
                    cut = cut.max(1.0 - ease(0.0014, 0.0026, (x - g - zig * 0.0030).abs()));
                }
                let sipe = ((b * 192.0 + 0.25 * (x * 200.0).sin()).fract() - 0.5).abs() * TAU * 0.332 / 192.0;
                cut = cut.max(0.75 * (1.0 - ease(0.0004, 0.0012, sipe)) * ease(0.002, 0.004, ((x / 0.027 + 0.5).rem_euclid(1.0) - 0.5).abs() * 0.027));
                // open shoulder blocks
                let block = ((b * 96.0).fract() - 0.5).abs() * TAU * 0.332 / 96.0;
                cut = cut.max((1.0 - ease(0.0016, 0.0032, block)) * ease(0.050, 0.056, x.abs()) * ease(0.300, 0.306, r));
                r -= cut * 0.0075;
            }
            let wall = [0.236f32, 0.279].iter().map(|g| 1.0 - ease(0.0006, 0.002, (r - g).abs())).fold(0.0, f32::max) * 0.0011;
            self.place(x + x.signum() * wall, r, b * TAU)
        })
    }

    /// The white band on the outer wall, a hair proud of the rubber.
    pub fn band(self, from: f32, to: f32) -> Mesh {
        let c = Self::outline();
        let half = c.len() * 0.5;
        // where on the outer wall the drawing has this radius
        let at = |r: f32| {
            let (mut a, mut b) = (half, half * 2.0);
            for _ in 0..30 {
                let m = (a + b) * 0.5;
                if c.at(m)[1] > r { a = m } else { b = m }
            }
            a
        };
        Mesh::grid(10, 160, |a, b| {
            let [x, r] = c.at(at(from + (to - from) * a));
            self.place(x + 0.0006 + 0.0010 * (a * PI).sin().max(0.0).sqrt(), r, b * TAU)
        })
    }
}

/// A plain fat ring that crashes in place of a finely cut tyre.
pub(crate) fn ring_for(tyre: &Mesh) -> Mesh {
    let (lo, hi) = tyre.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
    let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
    let fat = 0.062;
    Mesh::grid(36, 12, |a, b| {
        let (a, b) = (TAU * a, TAU * b);
        // rounder than a circle would be: the tread is nearly flat
        let r = half.y - fat + fat * b.cos().signum() * b.cos().abs().powf(0.7);
        mid + Vec3::new(half.x * b.sin(), r * a.cos(), r * a.sin())
    }).weld(1e-4)
}

/// Laminated: once it cracks it stays on its film, limp and bent.
pub(crate) fn laminated() -> Matter {
    Matter { kind: MatterKind::Metal, density: 2500.0, young: 7.0e10, poisson: 0.23, yield_curve: vec![[0.0, 5.5e7], [0.0015, 6.0e6], [0.4, 1.4e7]], fail_strain: 0.45, ..Matter::default() }
}

/// Glass that bursts all at once.
pub(crate) fn toughened() -> Matter {
    Matter { kind: MatterKind::Glass, density: 2500.0, young: 7.0e10, poisson: 0.23, yield_curve: vec![[0.0, 7.0e7]], ..Matter::default() }
}

/// Builds a car part by part, each with its place in a crash. A `~` in a name makes the part
/// twice: as drawn on the left, mirrored on the right.
#[derive(Debug, Default)]
pub(crate) struct Bench {
    pub parts: Vec<Piece>,
    pub fixes: Vec<Fix>,
    pub stage: u8,
}

fn sided(s: &str, left: bool) -> String {
    s.replace('~', if left { "left" } else { "right" })
}

impl Bench {
    fn add(&mut self, name: &str, mesh: Mesh, finish: Finish, mm: f32, mass: f32, role: impl Fn(bool) -> Role) {
        let sides: &[bool] = if name.contains('~') { &[true, false] } else { &[true] };
        for &left in sides {
            let mesh = if left { mesh.clone() } else { mesh.mirrored() };
            let cage = (finish == Finish::Tyre || name.ends_with(" tyre")).then(|| ring_for(&mesh));
            self.parts.push(Piece { name: sided(name, left), mesh, finish, sheet: mm * 1e-3, mass, stage: self.stage, role: role(left), cage });
        }
    }

    /// A pressing, `mm` thick.
    pub fn sheet(&mut self, name: &str, mesh: Mesh, finish: Finish, mm: f32, mass: f32, of: &Matter) {
        self.add(name, mesh, finish, mm, mass, |_| Role::Sheet(of.clone()));
    }

    /// The same, but something plainer does the crashing.
    #[allow(clippy::too_many_arguments)]
    pub fn caged(&mut self, name: &str, mesh: Mesh, cage: Mesh, finish: Finish, mm: f32, mass: f32, of: &Matter) {
        self.sheet(name, mesh, finish, mm, mass, of);
        let n = self.parts.len();
        self.parts[n - 1].cage = Some(if name.contains('~') { cage.mirrored() } else { cage.clone() });
        if name.contains('~') {
            self.parts[n - 2].cage = Some(cage);
        }
    }

    /// Part of a solid lump that others can run into.
    pub fn lump(&mut self, name: &str, mesh: Mesh, finish: Finish, mass: f32, of: &str) {
        self.add(name, mesh, finish, 0.0, mass, |l| Role::Lump(sided(of, l), true));
    }

    /// How many parts there are so far.
    pub(crate) fn count(&self) -> usize {
        self.parts.len()
    }

    /// Move every part made since there were `from` of them.
    pub(crate) fn shift(&mut self, from: usize, f: impl Fn(Vec3) -> Vec3) {
        for p in &mut self.parts[from..] {
            p.mesh = std::mem::take(&mut p.mesh).map(&f);
            p.cage = p.cage.take().map(|m| m.map(&f));
        }
    }

    /// Part of a lump that never touches anything itself.
    pub fn inner(&mut self, name: &str, mesh: Mesh, finish: Finish, mass: f32, of: &str) {
        self.add(name, mesh, finish, 0.0, mass, |l| Role::Lump(sided(of, l), false));
    }

    /// Goes wherever `on` goes.
    pub fn rides(&mut self, name: &str, mesh: Mesh, finish: Finish, mass: f32, on: &str) {
        self.add(name, mesh, finish, 0.0, mass, |l| Role::Rides(sided(on, l)));
    }

    /// Welds wherever two parts meet.
    pub fn weld(&mut self, a: &str, b: &str, reach: f32, pitch: f32, kn: f32) {
        for left in [true, false] {
            if left || a.contains('~') || b.contains('~') {
                self.fixes.push(Fix::Seam { a: sided(a, left), b: sided(b, left), reach, pitch, strength: kn * 1e3 });
            }
        }
    }

    /// One bolt, hinge or latch; on both sides when a name says so or the place is off the middle.
    pub fn bolt(&mut self, a: &str, b: &str, place: Vec3, kn: f32) {
        for left in [true, false] {
            if left || a.contains('~') || b.contains('~') || place.x.abs() > 1e-3 {
                let at = if left { place } else { Vec3::new(-place.x, place.y, place.z) };
                self.fixes.push(Fix::Pin { a: sided(a, left), b: sided(b, left), at, strength: kn * 1e3, bridge: 0.36 });
            }
        }
    }

    /// A bolt on one side only.
    pub fn bolt_once(&mut self, a: &str, b: &str, at: Vec3, kn: f32) {
        self.fixes.push(Fix::Pin { a: a.into(), b: b.into(), at, strength: kn * 1e3, bridge: 0.36 });
    }

    pub fn done(mut self) -> (Vec<Piece>, Vec<Fix>) {
        for p in &mut self.parts {
            if p.sheet > 0.0 && p.cage.is_none() {
                p.mesh = std::mem::take(&mut p.mesh).refine(0.03);
            }
        }
        let mut seen = std::collections::HashSet::new();
        for p in &self.parts {
            assert!(seen.insert(p.name.as_str()), "two parts are called {}", p.name);
            assert!(p.mesh.points.iter().all(|q| q.is_finite()), "{} has points nowhere", p.name);
        }
        (self.parts, self.fixes)
    }
}

/// How a car is painted and trimmed.
#[derive(Clone, Copy, Debug)]
pub struct Trim {
    pub paint: [f32; 3],
    /// Of a car in two colours; plain white on the others.
    pub second: [f32; 3],
    /// 0 for plain enamel, more for paint with metal in it.
    pub metal: f32,
    pub seats: [f32; 3],
    pub carpet: [f32; 3],
}

/// How a car goes; its weight and size come from the parts.
#[derive(Clone, Copy, Debug)]
pub struct Drives {
    /// Low and quick to turn, rather than soft and heavy.
    pub low: bool,
    /// Metres a second.
    pub top_speed: f32,
    /// Seconds from standing to 27 m/s.
    pub to_sixty: f32,
    pub grip: f32,
    /// Share of the pull at the front wheels.
    pub front_drive: f32,
    pub redline_rpm: f32,
    /// Drag coefficient times frontal area, m2.
    pub drag_area: f32,
    /// Spring rate at each wheel, N/m.
    pub spring: f32,
}

/// One of the cars: how it is made, and how it is finished.
#[derive(Clone, Copy, Debug)]
pub struct Car {
    pub name: &'static str,
    pub trim: Trim,
    /// What one like it weighs at the kerb, kilograms; the parts have to add up to it.
    pub weighs: f32,
    pub drives: Drives,
    /// Its parts, and what holds them together.
    pub make: fn() -> (Vec<Piece>, Vec<Fix>),
}

impl From<Piece> for Item {
    fn from(p: Piece) -> Self {
        Self { name: p.name, mesh: p.mesh, sheet: p.sheet, mass: p.mass, role: p.role, cage: p.cage }
    }
}
