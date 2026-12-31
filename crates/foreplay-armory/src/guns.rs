// SPDX-License-Identifier: MPL-2.0
//! The five guns, and the parts they share.

use crate::solid::{Way, bent, block, eased, lofted, milled, mirrored, ring, soft, turned, v2, v3};
use bevy_math::{DQuat, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gun {
    Carbine,
    Pistol,
    Shotgun,
    Marksman,
    Coil,
}

impl Gun {
    pub const ALL: [Gun; 5] = [Gun::Carbine, Gun::Pistol, Gun::Shotgun, Gun::Marksman, Gun::Coil];
}

/// Points a game needs, in the grip frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Marks {
    pub muzzle: DVec3,
    /// Middle of the sight's window, seen from behind.
    pub sight: DVec3,
    /// Where cases fly out, on the right.
    pub port: DVec3,
    /// The palm of the left hand.
    pub fore: DVec3,
}

/// What it is made of: stuff and tint, for a game to colour.
pub(crate) type Look = (Stuff, f32);
/// Blued steel.
pub(crate) const STEEL: Look = (Stuff::Steel, 0.0);
/// Steel rubbed bright: bolts, bolt carriers.
pub(crate) const BRIGHT: Look = (Stuff::Stainless, 0.0);
/// Anodised aluminium, nearly black.
const BLACK: Look = (Stuff::Aluminium, 0.0);
const GREY: Look = (Stuff::Aluminium, 0.5);
/// Moulded plastic: black, sand.
const PLASTIC: Look = (Stuff::Dark, 0.0);
const SAND: Look = (Stuff::Dark, 0.5);
const RUBBER: Look = (Stuff::Dark, 1.0);
const RED_SHELL: Look = (Stuff::PaintedSteel, 0.0);
pub(crate) const WALNUT: Look = (Stuff::Timber, 0.0);
const COPPER: Look = (Stuff::Bronze, 0.0);
const LENS: Look = (Stuff::Glass, 0.0);
/// Leather, cord and brass of the blades.
pub(crate) const LEATHER: Look = (Stuff::Cloth, 0.0);
pub(crate) const CORD: Look = (Stuff::Rope, 0.0);
pub(crate) const BRASS: Look = (Stuff::Bronze, 1.0);
/// Things that shine: red, ice blue, green.
const RED: Look = (Stuff::StainedGlass, 0.0);
const ICE: Look = (Stuff::StainedGlass, 0.5);
const GREEN: Look = (Stuff::StainedGlass, 1.0);

/// How a surface takes the light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Metal,
    /// Plastic and rubber.
    Matt,
    Lacquer,
    Wood,
    Woven,
    Glass,
    Glows,
    /// Bare iron left out in the rain.
    Rusted,
    /// Raw boards and painted ones, their grain along x (0), y (1) or z (2).
    Board(u8),
    /// Cast concrete.
    Cast,
    /// Enamel that street and weather have chipped.
    Worn,
    Painted(u8),
}

/// Colour (linear) and finish of a part.
#[must_use]
pub fn colour(stuff: Stuff, tint: f32) -> ([f32; 3], Finish) {
    match (stuff, tint) {
        (Stuff::Steel, _) => ([0.130, 0.133, 0.142], Finish::Metal),
        (Stuff::Stainless, _) => ([0.44, 0.44, 0.43], Finish::Metal),
        (Stuff::Aluminium, t) if t > 0.25 => ([0.120, 0.123, 0.130], Finish::Metal),
        (Stuff::Aluminium, _) => ([0.075, 0.076, 0.080], Finish::Metal),
        (Stuff::Dark, t) if t > 0.75 => ([0.026, 0.026, 0.027], Finish::Matt),
        (Stuff::Dark, t) if t > 0.25 => ([0.30, 0.235, 0.15], Finish::Matt),
        (Stuff::Dark, _) => ([0.042, 0.043, 0.045], Finish::Matt),
        // what lies about on the island (finds.rs)
        (Stuff::CastIron, _) => ([0.150, 0.056, 0.022], Finish::Rusted),
        (Stuff::GlazedTile, t) if t > 0.75 => ([0.060, 0.215, 0.105], Finish::Matt),
        (Stuff::GlazedTile, t) if t > 0.25 => ([0.150, 0.440, 0.500], Finish::Matt),
        (Stuff::GlazedTile, _) => ([0.105, 0.420, 0.290], Finish::Matt),
        (Stuff::Plaster, _) => ([0.66, 0.65, 0.61], Finish::Lacquer),
        (Stuff::PaintedWood, _) => ([0.56, 0.52, 0.43], Finish::Matt),
        (Stuff::Bark, t) => ([0.340, 0.235, 0.135], Finish::Board((t * 2.0) as u8)),
        (Stuff::Thatch, t) => ([0.62, 0.60, 0.55], Finish::Painted((t * 2.0) as u8)),
        (Stuff::Gilt, _) => ([1.0, 0.80, 0.52], Finish::Glows),
        (Stuff::Terracotta, t) if t > 0.75 => ([0.235, 0.360, 0.050], Finish::Lacquer),
        (Stuff::Terracotta, t) if t > 0.25 => ([0.760, 0.540, 0.045], Finish::Lacquer),
        (Stuff::Terracotta, _) => ([0.740, 0.235, 0.015], Finish::Lacquer),
        (Stuff::Leaf, t) if t > 0.75 => ([0.70, 0.67, 0.58], Finish::Woven),
        (Stuff::Leaf, t) if t > 0.25 => ([0.38, 0.045, 0.035], Finish::Woven),
        (Stuff::Leaf, _) => ([0.80, 0.115, 0.010], Finish::Woven),
        (Stuff::Timber, t) if t > 0.5 => ([0.330, 0.205, 0.100], Finish::Wood),
        (Stuff::Timber, _) => ([0.155, 0.064, 0.026], Finish::Wood),
        (Stuff::Cloth, t) if t > 0.5 => ([0.105, 0.110, 0.078], Finish::Woven),
        (Stuff::Cloth, _) => ([0.060, 0.028, 0.016], Finish::Matt),
        (Stuff::Rope, _) => ([0.115, 0.085, 0.050], Finish::Matt),
        (Stuff::Bronze, t) if t > 0.5 => ([0.50, 0.34, 0.12], Finish::Metal),
        (Stuff::Bronze, _) => ([0.58, 0.29, 0.12], Finish::Metal),
        (Stuff::WroughtIron, t) if t > 0.5 => ([0.620, 0.330, 0.020], Finish::Worn),
        (Stuff::Concrete, _) => ([0.43, 0.42, 0.395], Finish::Cast),
        (Stuff::Slate, t) => ([0.085, 0.235, 0.330], Finish::Painted((t * 2.0) as u8)),
        (Stuff::WroughtIron, _) => ([0.300, 0.026, 0.018], Finish::Worn),
        (Stuff::PaintedSteel, t) if t > 0.75 => ([0.47, 0.44, 0.375], Finish::Lacquer),
        (Stuff::PaintedSteel, t) if t > 0.25 => ([0.66, 0.135, 0.012], Finish::Lacquer),
        (Stuff::PaintedSteel, _) => ([0.36, 0.018, 0.014], Finish::Lacquer),
        (Stuff::StainedGlass, t) if t < 0.25 => ([1.0, 0.03, 0.015], Finish::Glows),
        (Stuff::StainedGlass, t) if t < 0.75 => ([0.10, 0.75, 1.0], Finish::Glows),
        (Stuff::StainedGlass, _) => ([0.10, 1.0, 0.25], Finish::Glows),
        _ => ([0.02, 0.03, 0.04], Finish::Glass),
    }
}

#[derive(Default)]
pub(crate) struct Bench {
    buckets: Vec<(Look, PieceMesh)>,
}

impl Bench {
    pub(crate) fn put(&mut self, mesh: PieceMesh, look: Look) {
        if mesh.indices.is_empty() {
            return;
        }
        let tint = if look.1 == 0.0 { 0.0 } else { look.1 };
        let key = (look.0, tint.to_bits());
        let dst = if let Some((_, m)) = self.buckets.iter_mut().find(|((s, t), _)| (*s, t.to_bits()) == key) {
            m
        } else {
            self.buckets.push(((look.0, tint), PieceMesh::default()));
            &mut self.buckets.last_mut().expect("just pushed").1
        };
        let base = dst.vertices.len() as u32;
        dst.vertices.extend_from_slice(&mesh.vertices);
        dst.indices.extend(mesh.indices.iter().map(|&i| i + base));
    }

    pub(crate) fn finish(self) -> BuildingModel {
        let mut m = BuildingModel::default();
        for ((stuff, tint), mesh) in self.buckets {
            m.tint = tint;
            m.once(mesh, stuff);
        }
        m.tint = 0.0;
        m
    }

    /// The same on both sides.
    pub(crate) fn both(&mut self, mesh: PieceMesh, look: Look) {
        self.put(mirrored(mesh.clone()), look);
        self.put(mesh, look);
    }

    /// From an outline of (z, y), `w` half its width.
    fn mill(&mut self, p: &[[f64; 2]], r: f64, w: f64, cut: f64, look: Look) {
        self.put(milled(&soft(p, r), Way::Across, -w, w, cut), look);
    }

    fn bar(&mut self, lo: [f64; 3], hi: [f64; 3], cut: f64, look: Look) {
        self.put(block(lo.into(), hi.into(), cut), look);
    }

    pub(crate) fn round(&mut self, line: &[[f64; 2]], y: f64, sides: usize, look: Look) {
        self.put(turned(line, v3(0.0, y, 0.0), DVec3::Z, sides), look);
    }

    /// A pin's head on the right side at (z, y): a disc with a dished middle.
    fn pin(&mut self, x: f64, at: [f64; 2], r: f64, look: Look) {
        let line = [[0.0, r], [0.0006, r], [0.0010, r - 0.0004], [0.0010, r * 0.55], [0.0003, r * 0.45], [0.0003, 0.0]];
        self.both(turned(&line, v3(x, at[1], at[0]), DVec3::X, 18), look);
    }

    /// A screw with a six-sided hole, its head on `at`, facing `up`.
    pub(crate) fn screw(&mut self, at: DVec3, up: DVec3, r: f64) {
        self.put(turned(&[[-0.001, r], [r * 0.55, r], [r * 0.7, r * 0.85], [r * 0.7, r * 0.52]], at, up, 16), STEEL);
        self.put(turned(&[[-0.001, r * 0.52], [r * 0.7, r * 0.52], [r * 0.15, r * 0.50], [r * 0.15, 0.0]], at, up, 6), PLASTIC);
    }

    /// Cross slots on a rail along z, its flat top at `y`.
    fn rail(&mut self, z: [f64; 2], y: f64) {
        self.bar([-0.0078, y - 0.0085, z[0]], [0.0078, y - 0.0026, z[1]], 0.0004, BLACK);
        let n = ((z[1] - z[0]) / 0.01).floor() as i32;
        let tooth = [v2(-0.0080, y - 0.0040), v2(0.0080, y - 0.0040), v2(0.0106, y - 0.0018), v2(0.0088, y), v2(-0.0088, y), v2(-0.0106, y - 0.0018)];
        for i in 0..n {
            let a = z[0] + 0.01 * f64::from(i) + 0.0022;
            self.put(milled(&tooth, Way::Along, a, a + 0.0053, 0.0004), BLACK);
        }
    }

    /// A moulded grip with finger swells and grooves, round the origin.
    fn grip(&mut self, wide: f64, low: f64, look: Look) {
        let up = crate::RAKE;
        let fwd = DVec3::X.cross(up).normalize() * if DVec3::X.cross(up).z < 0.0 { -1.0 } else { 1.0 };
        let n = 44;
        let rings: Vec<Vec<DVec3>> = (0..=n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n);
                let h = -low + (low + 0.026) * t;
                let swell = 0.0016 * (h * 260.0 + 0.6).cos();
                let waist = 1.0 - 0.10 * (-((h + 0.004) / 0.022).powi(2)).exp() + 0.10 * (-((h - 0.026) / 0.012).powi(2)).exp();
                let foot = if i == 0 { 0.90 } else { 1.0 };
                // fine grooves where the fingers lie
                let groove = if (0.12..0.74).contains(&t) && i % 2 == 0 { 0.0007 } else { 0.0 };
                let depth = 0.0235 + 0.004 * (1.0 - t) * (1.0 - t);
                let mid = up * h + fwd * (0.0015 + swell * 0.5 - 0.002 * t);
                ring(mid, DVec3::X, fwd, (wide * waist - groove) * foot, (depth * waist.max(0.97) + swell * 0.5 - groove * 0.5) * foot, 2.9, 28)
            })
            .collect();
        self.put(lofted(&rings), look);
        let foot = up * -(low + 0.0015) + fwd * 0.002;
        let cap: Vec<Vec<DVec3>> = [0.0, 0.004].iter().map(|h| ring(foot - up * *h, DVec3::X, fwd, wide * 0.99, 0.0272, 2.9, 28)).collect();
        self.put(lofted(&cap), RUBBER);
    }

    /// Trigger and its guard; the guard ends under the receiver at `y`.
    fn trigger(&mut self, y: f64, long: f64, look: Look) {
        let line = eased(&[[0.026, y - 0.001], [0.027, y - 0.020], [0.034, y - 0.031], [0.050, y - 0.034], [long - 0.012, y - 0.033], [long - 0.002, y - 0.024], [long, y + 0.001]], 6);
        self.put(bent(&line, [-0.0045, 0.0045], 0.0030), look);
        let blade = eased(&[[0.046, y + 0.004], [0.049, y - 0.006], [0.0475, y - 0.014], [0.0515, y - 0.022]], 5);
        self.put(bent(&blade, [-0.0032, 0.0032], 0.0042), STEEL);
    }

    /// A magazine: a pressed box swept along (z, y), with ribs and a foot.
    fn box_magazine(&mut self, line: &[[f64; 2]], half: [f64; 2], look: Look) {
        let way = eased(line, 14);
        let n = way.len();
        let frame = |i: usize| { let d = (way[(i + 1).min(n - 1)] - way[i.saturating_sub(1)]).normalize(); (v3(0.0, way[i].y, way[i].x), v3(0.0, -d.x, d.y)) };
        let rings: Vec<Vec<DVec3>> = (0..n).map(|i| { let (p, f) = frame(i); let rib = if i % 5 < 2 && i > 4 && i + 5 < n { 0.0009 } else { 0.0 }; ring(p, DVec3::X, f, half[0] + rib, half[1] + rib * 0.5, 7.0, 28) }).collect();
        self.put(lofted(&rings), look);
        let (p, f) = frame(n - 1);
        let d = (way[n - 1] - way[n - 2]).normalize();
        let down = v3(0.0, d.y, d.x);
        let foot: Vec<Vec<DVec3>> = [(-0.004, 1.06), (-0.003, 1.13), (0.007, 1.13), (0.0095, 1.02)].iter().map(|(h, k)| ring(p + down * *h, DVec3::X, f, half[0] * k + 0.0006, half[1] * k * 0.98, 6.0, 28)).collect();
        self.put(lofted(&foot), PLASTIC);
    }

    /// An eight-sided fore-end with long slots, round a barrel.
    fn slotted(&mut self, z: [f64; 2], y: f64, r: f64, slots: u32, look: Look) {
        let half = r * (std::f64::consts::PI / 8.0).tan();
        for side in 0..8 {
            let turn = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4 * f64::from(side));
            let mut strip = |x: [f64; 2], z: [f64; 2], cut: f64| {
                let mut m = milled(&[v2(x[0], z[0]), v2(x[1], z[0]), v2(x[1], z[1]), v2(x[0], z[1])], Way::Up, r - 0.0036, r, cut);
                for v in &mut m.vertices {
                    v.pos = (turn * DVec3::from(v.pos.map(f64::from)) + DVec3::Y * y).as_vec3().to_array();
                    v.normal = (turn * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
                }
                self.put(m, look);
            };
            // the top carries the rail
            if side == 0 || slots == 0 {
                strip([-half, half], z, 0.0005);
                continue;
            }
            let gap = 0.0036;
            strip([-half, -gap], z, 0.0005);
            strip([gap, half], z, 0.0005);
            let long = (z[1] - z[0]) / f64::from(slots);
            let bridge = 0.0055;
            for k in 0..=slots {
                let at = z[0] + long * f64::from(k);
                strip([-gap - 0.0003, gap + 0.0003], [(at - bridge).max(z[0]), (at + bridge).min(z[1])], 0.0004);
            }
        }
        for e in [z[0], z[1] - 0.004] {
            self.round(&[[e, r - 0.006], [e, r + 0.0002], [e + 0.004, r + 0.0002], [e + 0.004, r - 0.006], [e, r - 0.006]], y, 8, BLACK);
        }
    }

    /// A tube to look through, hollow, with rims; `d` and `r` along it.
    fn hollow(&mut self, line: &[[f64; 2]], wall: f64, y: f64, sides: usize, look: Look) {
        let mut all = line.to_vec();
        all.extend(line.iter().rev().map(|p| [p[0], p[1] - wall]));
        all.push(line[0]);
        self.round(&all, y, sides, look);
    }

    fn knob(&mut self, at: DVec3, up: DVec3, r: f64, h: f64) {
        self.put(turned(&[[0.0, r * 0.80], [h * 0.25, r * 0.80], [h * 0.25, r], [h * 0.92, r], [h, r * 0.90], [h, 0.0]], at, up, 28), BLACK);
        let x = up.cross(DVec3::Z).normalize_or(DVec3::X);
        for i in 0..14 {
            let q = DQuat::from_axis_angle(up, std::f64::consts::TAU * f64::from(i) / 14.0) * x;
            self.put(turned(&[[h * 0.30, r * 0.085], [h * 0.88, r * 0.085], [h * 0.88, 0.0]], at + q * r, up, 5), BLACK);
        }
    }
}

/// A shoulder stock that slides on a tube, with a window cut through it.
fn stock(b: &mut Bench, y: f64, look: Look) {
    b.round(&[[-0.250, 0.0], [-0.250, 0.0130], [-0.248, 0.0145], [-0.095, 0.0145], [-0.0935, 0.0160], [-0.0885, 0.0160], [-0.0870, 0.0150], [-0.070, 0.0150]], y, 28, BLACK);
    for i in 0..5 {
        b.bar([-0.0030, y - 0.0152, -0.120 - 0.024 * f64::from(i)], [0.0030, y - 0.0142, -0.112 - 0.024 * f64::from(i)], 0.0003, PLASTIC);
    }
    // the sleeve, the cheek, then the frame round the window
    b.mill(&[[-0.318, y + 0.022], [-0.150, y + 0.022], [-0.138, y + 0.012], [-0.138, y - 0.016], [-0.158, y - 0.022], [-0.318, y - 0.022]], 0.006, 0.0205, 0.0030, look);
    b.mill(&[[-0.318, y - 0.018], [-0.292, y - 0.018], [-0.300, y - 0.118], [-0.318, y - 0.124]], 0.005, 0.0165, 0.0030, look);
    b.mill(&[[-0.306, y - 0.112], [-0.292, y - 0.092], [-0.176, y - 0.036], [-0.160, y - 0.020], [-0.186, y - 0.020], [-0.300, y - 0.077]], 0.004, 0.0135, 0.0026, look);
    b.both(milled(&soft(&[[-0.300, y + 0.004], [-0.172, y + 0.004], [-0.160, y - 0.004], [-0.176, y - 0.012], [-0.300, y - 0.012]], 0.003), Way::Across, 0.0195, 0.0222, 0.0009), look);
    // the pad, ribbed
    for i in 0..15 {
        let h = y + 0.021 - 0.0100 * f64::from(i);
        b.bar([-0.0180, h - 0.0088, -0.3315], [0.0180, h, -0.3185], 0.0018, RUBBER);
    }
    b.bar([-0.0170, y - 0.122, -0.3215], [0.0170, y + 0.018, -0.3170], 0.0010, RUBBER);
    b.pin(0.0165, [-0.306, y - 0.092], 0.0048, STEEL);
    b.mill(&[[-0.196, y - 0.020], [-0.166, y - 0.020], [-0.170, y - 0.030], [-0.190, y - 0.032]], 0.002, 0.0060, 0.0010, PLASTIC);
}

/// A window to look through on a low mount: a bent frame, a pane's edge and a dot of light.
fn reflex(b: &mut Bench, z: f64, y: f64) {
    b.mill(&[[z - 0.030, y], [z + 0.032, y], [z + 0.032, y + 0.009], [z + 0.020, y + 0.013], [z - 0.024, y + 0.013], [z - 0.030, y + 0.008]], 0.002, 0.0150, 0.0014, BLACK);
    for x in [-1.0, 1.0] {
        b.bar([x * 0.0172 - 0.0040, y - 0.006, z - 0.018], [x * 0.0172 + 0.0040, y + 0.006, z + 0.020], 0.0012, BLACK);
        b.screw(v3(x * 0.0208, y, z + 0.010), DVec3::X * x, 0.0036);
        b.screw(v3(x * 0.0208, y, z - 0.009), DVec3::X * x, 0.0036);
    }
    // the hood round the window, open before and behind
    let mid = y + 0.030;
    let frame = |grow: f64| -> Vec<DVec2> {
        soft(&[[-0.0165 - grow, mid - 0.0175 - grow], [0.0165 + grow, mid - 0.0175 - grow], [0.0165 + grow, mid + 0.0135 + grow], [0.0115 + grow, mid + 0.0175 + grow], [-0.0115 - grow, mid + 0.0175 + grow], [-0.0165 - grow, mid + 0.0135 + grow]], 0.0025)
    };
    let hoop = |b: &mut Bench, inner: f64, outer: f64, z: [f64; 2], look: Look| {
        let (a, c) = (frame(inner), frame(outer));
        let n = a.len();
        for i in 0..n {
            let j = (i + 1) % n;
            if a[i].distance(a[j]) < 1e-5 {
                continue;
            }
            b.put(milled(&[a[i], a[j], c[j], c[i]], Way::Along, z[0], z[1], 0.0), look);
        }
    };
    hoop(b, 0.0, 0.0032, [z - 0.004, z + 0.026], BLACK);
    hoop(b, 0.0002, 0.0044, [z + 0.0235, z + 0.0275], GREY);
    hoop(b, -0.0007, 0.0006, [z + 0.012, z + 0.014], LENS);
    b.put(turned(&[[0.0, 0.0], [0.0, 0.00035], [0.0003, 0.0]], v3(0.0, mid, z + 0.013), -DVec3::Z, 10), RED);
    b.bar([-0.0060, y + 0.012, z - 0.022], [0.0060, y + 0.0150, z - 0.010], 0.0008, RUBBER);
    b.knob(v3(-0.0205, y + 0.021, z + 0.010), -DVec3::X, 0.0060, 0.0050);
}

/// The hole where cases leave, with the bolt inside, on the right wall at `x`.
fn port(b: &mut Bench, x: f64, z: [f64; 2], y: [f64; 2]) {
    let e = 0.0012;
    b.bar([-x - 0.0003, y[0], z[0]], [-x + 0.004, y[1], z[1]], 0.0, PLASTIC);
    b.put(turned(&[[z[0] + 0.001, 0.0], [z[0] + 0.001, (y[1] - y[0]) * 0.42], [z[1] - 0.011, (y[1] - y[0]) * 0.42], [z[1] - 0.010, (y[1] - y[0]) * 0.36], [z[1] - 0.002, (y[1] - y[0]) * 0.36]], v3(-x + 0.0052, (y[0] + y[1]) * 0.5, 0.0), DVec3::Z, 20), BRIGHT);
    for (lo, hi) in [([y[0] - e, z[0] - e], [y[0], z[1] + e]), ([y[1], z[0] - e], [y[1] + e, z[1] + e]), ([y[0], z[0] - e], [y[1], z[0]]), ([y[0], z[1]], [y[1], z[1] + e])] {
        b.bar([-x - 0.0013, lo[0], lo[1]], [-x + 0.001, hi[0], hi[1]], 0.0004, BLACK);
    }
}

fn carbine() -> (Bench, Marks) {
    let mut b = Bench::default();
    let bore = 0.066;
    b.grip(0.0155, 0.082, PLASTIC);
    // lower receiver with its magazine well
    b.mill(&[[-0.070, 0.050], [-0.074, 0.040], [-0.060, 0.026], [-0.034, 0.018], [0.024, 0.016], [0.030, 0.021], [0.076, 0.021], [0.083, 0.012], [0.083, -0.012], [0.146, -0.012], [0.150, -0.006], [0.150, 0.030], [0.172, 0.034], [0.172, 0.050]], 0.0035, 0.0135, 0.0016, GREY);
    b.both(milled(&soft(&[[0.081, 0.014], [0.081, -0.0135], [0.149, -0.0135], [0.153, -0.006], [0.153, 0.014], [0.147, 0.022], [0.087, 0.022]], 0.003), Way::Across, 0.0125, 0.0156, 0.0012), GREY);
    b.trigger(0.018, 0.083, BLACK);
    // upper receiver
    b.mill(&[[-0.084, 0.052], [-0.084, 0.082], [-0.076, 0.089], [0.180, 0.089], [0.183, 0.085], [0.183, 0.055], [0.176, 0.051], [-0.078, 0.051]], 0.003, 0.0145, 0.0026, GREY);
    b.rail([-0.078, 0.181], 0.0975);
    port(&mut b, 0.0146, [0.052, 0.104], [0.060, 0.077]);
    // the dust cover hangs open under it
    b.bar([-0.0190, 0.0475, 0.054], [-0.0160, 0.0590, 0.102], 0.0008, STEEL);
    b.put(turned(&[[0.050, 0.0], [0.050, 0.0014], [0.106, 0.0014], [0.106, 0.0]], v3(-0.0160, 0.0585, 0.0), DVec3::Z, 8), STEEL);
    // a brass deflector, the forward assist, the catch and the lever
    b.put(milled(&soft(&[[0.034, 0.058], [0.048, 0.058], [0.048, 0.080], [0.041, 0.078]], 0.002), Way::Across, -0.0215, -0.0140, 0.0020), GREY);
    b.put(turned(&[[-0.004, 0.0062], [0.010, 0.0062], [0.011, 0.0070], [0.015, 0.0070], [0.0165, 0.0055], [0.0165, 0.0]], v3(-0.0165, 0.071, 0.020), v3(-0.45, 0.10, -0.90), 20), STEEL);
    b.put(turned(&[[0.0, 0.0052], [0.0022, 0.0052], [0.0030, 0.0044], [0.0030, 0.0]], v3(-0.0150, 0.012, 0.092), -DVec3::X, 18), STEEL);
    b.put(milled(&soft(&[[0.070, 0.016], [0.080, 0.012], [0.080, 0.042], [0.072, 0.044]], 0.003), Way::Across, 0.0140, 0.0172, 0.0008), STEEL);
    b.pin(0.0135, [-0.008, 0.030], 0.0050, STEEL);
    b.both(milled(&soft(&[[-0.010, 0.0275], [0.014, 0.0285], [0.015, 0.0330], [-0.010, 0.0330]], 0.002), Way::Across, 0.0150, 0.0185, 0.0008), STEEL);
    for at in [[0.050, 0.032], [0.030, 0.036], [-0.058, 0.043], [0.162, 0.043]] {
        b.pin(0.0135, at, if at[1] > 0.04 { 0.0040 } else { 0.0026 }, STEEL);
    }
    // charging handle
    b.bar([-0.0065, 0.0850, -0.100], [0.0065, 0.0925, -0.060], 0.0012, BLACK);
    b.put(milled(&soft(&[[-0.0230, -0.0960], [0.0230, -0.0960], [0.0215, -0.0840], [0.0080, -0.0820], [-0.0080, -0.0820], [-0.0215, -0.0840]], 0.0025), Way::Up, 0.0850, 0.0925, 0.0012), BLACK);
    b.box_magazine(&[[0.1145, 0.002], [0.1160, -0.040], [0.1215, -0.082], [0.1320, -0.122]], [0.0112, 0.0295], SAND);
    // fore-end, barrel, gas block, brake
    b.slotted([0.186, 0.440], bore, 0.0268, 6, SAND);
    b.rail([0.186, 0.438], 0.0975);
    b.round(&[[0.17, 0.0150], [0.200, 0.0150], [0.202, 0.0105], [0.430, 0.0105], [0.432, 0.0092], [0.503, 0.0092]], bore, 24, STEEL);
    b.round(&[[0.446, 0.0092], [0.446, 0.0125], [0.4475, 0.0140], [0.4645, 0.0140], [0.466, 0.0125], [0.466, 0.0092]], bore, 24, STEEL);
    b.bar([-0.0075, 0.066, 0.447], [0.0075, 0.0850, 0.465], 0.0014, STEEL);
    b.round(&[[0.500, 0.0092], [0.500, 0.0118], [0.5010, 0.0128], [0.5120, 0.0128], [0.5130, 0.0110], [0.5140, 0.0110], [0.5150, 0.0118], [0.5160, 0.0118]], bore, 24, STEEL);
    for i in 0..6 {
        // prongs with gaps between them
        let turn = DQuat::from_rotation_z(std::f64::consts::TAU * f64::from(i) / 6.0);
        let mut m = milled(&[v2(-0.0042, 0.516), v2(0.0042, 0.516), v2(0.0042, 0.548), v2(-0.0042, 0.548)], Way::Up, 0.0056, 0.0117, 0.0010);
        for v in &mut m.vertices {
            v.pos = (turn * DVec3::from(v.pos.map(f64::from)) + DVec3::Y * bore).as_vec3().to_array();
            v.normal = (turn * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
        }
        b.put(m, STEEL);
    }
    b.hollow(&[[0.547, 0.0112], [0.5478, 0.0121], [0.5560, 0.0121], [0.5570, 0.0111]], 0.0058, bore, 24, STEEL);
    b.round(&[[0.514, 0.0052], [0.552, 0.0052], [0.552, 0.0]], bore, 14, PLASTIC);
    // fold-down sight at the front
    b.mill(&[[0.404, 0.0975], [0.434, 0.0975], [0.434, 0.103], [0.428, 0.106], [0.408, 0.106], [0.404, 0.102]], 0.0015, 0.0100, 0.0012, BLACK);
    b.bar([-0.0035, 0.1050, 0.385], [0.0035, 0.1080, 0.426], 0.0008, BLACK);
    stock(&mut b, 0.069, SAND);
    b.round(&[[-0.0835, 0.0185], [-0.0835, 0.0195], [-0.0800, 0.0195], [-0.0800, 0.0]], 0.069, 28, BLACK);
    reflex(&mut b, 0.052, 0.0985);
    // the left hand's stop
    b.mill(&[[0.392, 0.040], [0.420, 0.040], [0.415, 0.027], [0.404, 0.022]], 0.003, 0.0095, 0.0018, PLASTIC);
    (b, Marks { muzzle: v3(0.0, bore, 0.560), sight: v3(0.0, 0.1285, 0.065), port: v3(-0.022, 0.069, 0.078), fore: v3(0.0, 0.030, 0.33) })
}

fn pistol() -> (Bench, Marks) {
    let mut b = Bench::default();
    b.grip(0.0145, 0.070, PLASTIC);
    // frame with its dust cover, a beavertail over the hand
    b.mill(&[[-0.046, 0.030], [-0.036, 0.024], [-0.022, 0.021], [0.020, 0.018], [0.030, 0.027], [0.068, 0.027], [0.074, 0.022], [0.128, 0.026], [0.131, 0.030], [0.131, 0.041], [-0.034, 0.041], [-0.046, 0.036]], 0.0028, 0.0125, 0.0018, PLASTIC);
    b.trigger(0.026, 0.074, PLASTIC);
    for i in 0..3 {
        b.bar([-0.0105, 0.0215, 0.090 + 0.012 * f64::from(i)], [0.0105, 0.0265, 0.097 + 0.012 * f64::from(i)], 0.0008, PLASTIC);
    }
    // slide: flat sides, a narrower top, cuts to hold it by
    let cross = soft(&[[-0.0126, 0.0415], [0.0126, 0.0415], [0.0126, 0.0600], [0.0092, 0.0672], [-0.0092, 0.0672], [-0.0126, 0.0600]], 0.0012);
    b.put(milled(&cross, Way::Along, -0.040, 0.0420, 0.0009), GREY);
    let low = soft(&[[-0.0126, 0.0415], [0.0126, 0.0415], [0.0126, 0.0490], [-0.0118, 0.0490], [-0.0126, 0.0480]], 0.0008);
    b.put(milled(&low, Way::Along, 0.0415, 0.0745, 0.0), GREY);
    b.put(milled(&soft(&[[-0.0030, 0.0415], [0.0126, 0.0415], [0.0126, 0.0600], [0.0092, 0.0672], [-0.0030, 0.0672]], 0.0010), Way::Along, 0.0415, 0.0745, 0.0), GREY);
    b.put(milled(&cross, Way::Along, 0.0740, 0.1400, 0.0009), GREY);
    b.put(milled(&soft(&[[-0.0100, 0.0480], [0.0060, 0.0480], [0.0060, 0.0660], [-0.0080, 0.0660], [-0.0110, 0.0600]], 0.0010), Way::Along, 0.0425, 0.0735, 0.0006), BRIGHT);
    for k in 0..2 {
        for i in 0..7 {
            let z = if k == 0 { -0.034 } else { 0.104 } + 0.0050 * f64::from(i);
            let m = milled(&[v2(z, 0.0445), v2(z + 0.0026, 0.0445), v2(z + 0.0058, 0.0610), v2(z + 0.0032, 0.0610)], Way::Across, 0.0120, 0.0134, 0.0005);
            b.both(m, GREY);
        }
    }
    b.hollow(&[[0.1330, 0.0070], [0.1440, 0.0070], [0.1450, 0.0062]], 0.0024, 0.0570, 22, BRIGHT);
    b.round(&[[0.1300, 0.0046], [0.1422, 0.0046], [0.1422, 0.0]], 0.0570, 14, PLASTIC);
    b.round(&[[0.1380, 0.0042], [0.1412, 0.0042], [0.1418, 0.0036], [0.1418, 0.0]], 0.0452, 16, STEEL);
    // sights with three dots that glow
    b.mill(&[[0.1270, 0.0668], [0.1360, 0.0668], [0.1335, 0.0728], [0.1300, 0.0728]], 0.0008, 0.0016, 0.0003, STEEL);
    b.put(turned(&[[0.0, 0.0008], [0.0003, 0.0008], [0.0003, 0.0]], v3(0.0, 0.0711, 0.1290), -DVec3::Z, 10), GREEN);
    b.bar([-0.0085, 0.0668, -0.0360], [0.0085, 0.0694, -0.0270], 0.0005, STEEL);
    for x in [-1.0, 1.0] {
        b.bar([x * 0.0055 - 0.0030, 0.0690, -0.0360], [x * 0.0055 + 0.0030, 0.0728, -0.0270], 0.0004, STEEL);
        b.put(turned(&[[0.0, 0.0008], [0.0003, 0.0008], [0.0003, 0.0]], v3(x * 0.0055, 0.0711, -0.0360), -DVec3::Z, 10), GREEN);
    }
    b.put(milled(&soft(&[[0.012, 0.0330], [0.044, 0.0330], [0.046, 0.0365], [0.034, 0.0385], [0.012, 0.0370]], 0.0012), Way::Across, 0.0120, 0.0148, 0.0006), STEEL);
    b.put(turned(&[[0.0, 0.0044], [0.0018, 0.0044], [0.0024, 0.0036], [0.0024, 0.0]], v3(0.0130, 0.0205, 0.0270), DVec3::X, 16), STEEL);
    for at in [[0.050, 0.0330], [0.004, 0.0310], [0.074, 0.0345]] {
        b.pin(0.0125, at, 0.0018, STEEL);
    }
    // foot of the magazine
    let up = crate::RAKE;
    let fwd = v3(0.0, -up.z, up.y);
    let foot: Vec<Vec<DVec3>> = [(-0.0745, 1.0), (-0.0800, 1.04), (-0.0825, 0.96)].iter().map(|(h, k)| ring(up * *h + fwd * 0.004, DVec3::X, fwd, 0.0140 * k, 0.0285 * k, 4.0, 28)).collect();
    b.put(lofted(&foot), PLASTIC);
    (b, Marks { muzzle: v3(0.0, 0.057, 0.146), sight: v3(0.0, 0.0720, -0.031), port: v3(-0.013, 0.062, 0.058), fore: v3(0.020, -0.020, 0.0) })
}

/// A wooden stock with a hand grip in one piece, from the receiver to the pad.
fn walnut(b: &mut Bench, y: f64) {
    let n = 40;
    let line = eased(&[[0.020, y - 0.004], [-0.020, y - 0.022], [-0.060, y - 0.030], [-0.120, y - 0.030], [-0.210, y - 0.038], [-0.300, y - 0.046]], n / 5);
    let count = line.len();
    let rings: Vec<Vec<DVec3>> = line
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let t = i as f64 / (count - 1) as f64;
            let d = (line[(i + 1).min(count - 1)] - line[i.saturating_sub(1)]).normalize();
            let tall = 0.0215 + 0.003 * (-(t / 0.10).powi(2)).exp() - 0.0030 * (-((t - 0.24) / 0.10).powi(2)).exp() + 0.040 * ((t - 0.30) / 0.70).max(0.0).powf(1.25);
            let wide = 0.0165 - 0.0010 * (-(t / 0.10).powi(2)).exp() + 0.0050 * ((t - 0.25) / 0.75).max(0.0).powf(0.8);
            ring(v3(0.0, p.y, p.x), DVec3::X, v3(0.0, d.x.abs(), -d.y * d.x.signum()), wide, tall, 2.35, 32)
        })
        .collect();
    b.put(lofted(&rings), WALNUT);
    let end = line[count - 1];
    let pad = |z: f64, k: f64| ring(v3(0.0, end.y + 0.0005, z), DVec3::X, DVec3::Y, 0.0216 * k, 0.0615 * k, 2.6, 32);
    b.put(lofted(&[pad(-0.2985, 1.0), pad(-0.3015, 1.0)]), BRIGHT);
    b.put(lofted(&[pad(-0.3015, 1.0), pad(-0.3150, 1.0), pad(-0.3180, 0.96)]), RUBBER);
}

/// A pistol grip of wood that runs into the stock, round the origin.
fn wooden_grip(b: &mut Bench) {
    let up = crate::RAKE;
    let fwd = v3(0.0, -up.z, up.y);
    let rings: Vec<Vec<DVec3>> = (0..=30)
        .map(|i| {
            let t = f64::from(i) / 30.0;
            let h = -0.072 + 0.106 * t;
            let groove = if (0.2..0.72).contains(&t) && i % 2 == 0 { 0.0006 } else { 0.0 };
            ring(up * h - fwd * 0.012 * t * t, DVec3::X, fwd, 0.0160 + 0.002 * (1.0 - t) - groove, 0.0230 + 0.010 * t * t - groove, 2.5, 30)
        })
        .collect();
    b.put(lofted(&rings), WALNUT);
    b.put(lofted(&[ring(up * -0.0745, DVec3::X, fwd, 0.0184, 0.0236, 2.5, 30), ring(up * -0.0715, DVec3::X, fwd, 0.0184, 0.0236, 2.5, 30)]), STEEL);
}

fn shotgun() -> (Bench, Marks) {
    let mut b = Bench::default();
    let bore = 0.080;
    wooden_grip(&mut b);
    walnut(&mut b, 0.066);
    b.mill(&[[-0.012, 0.020], [-0.014, 0.060], [0.004, 0.092], [0.020, 0.097], [0.178, 0.097], [0.184, 0.092], [0.184, 0.038], [0.176, 0.024], [0.060, 0.020]], 0.004, 0.0175, 0.0036, STEEL);
    b.trigger(0.021, 0.086, STEEL);
    port(&mut b, 0.0176, [0.078, 0.146], [0.062, 0.084]);
    b.bar([-0.0125, 0.0190, 0.098], [0.0125, 0.0215, 0.172], 0.0008, PLASTIC);
    for at in [[0.030, 0.046], [0.066, 0.034], [0.164, 0.050]] {
        b.pin(0.0175, at, 0.0036, BRIGHT);
    }
    // a carrier with spare shells on the left wall
    b.bar([0.0170, 0.046, 0.052], [0.0205, 0.078, 0.160], 0.0012, PLASTIC);
    for i in 0..4 {
        let z = 0.066 + 0.0265 * f64::from(i);
        b.put(turned(&[[0.030, 0.0], [0.030, 0.0104], [0.0305, 0.0112], [0.0325, 0.0112], [0.0325, 0.0104], [0.046, 0.0104]], v3(0.0310, 0.0, z), DVec3::Y, 20), COPPER);
        b.put(turned(&[[0.046, 0.0102], [0.090, 0.0102], [0.092, 0.0090], [0.092, 0.0]], v3(0.0310, 0.0, z), DVec3::Y, 20), RED_SHELL);
        b.put(turned(&[[0.050, 0.0118], [0.074, 0.0118]], v3(0.0310, 0.0, z), DVec3::Y, 20), PLASTIC);
    }
    // barrel, its rib on posts, the tube under it
    b.hollow(&[[0.180, 0.0150], [0.200, 0.0150], [0.215, 0.0122], [0.634, 0.0112], [0.635, 0.0104]], 0.0020, bore, 28, STEEL);
    b.round(&[[0.60, 0.0090], [0.628, 0.0090], [0.628, 0.0]], bore, 16, PLASTIC);
    b.bar([-0.0040, bore + 0.0155, 0.184], [0.0040, bore + 0.0180, 0.630], 0.0005, STEEL);
    for i in 0..9 {
        let z = 0.205 + 0.050 * f64::from(i);
        b.bar([-0.0026, bore + 0.008, z], [0.0026, bore + 0.0160, z + 0.012], 0.0004, STEEL);
    }
    b.put(turned(&[[0.0, 0.0017], [0.0022, 0.0017], [0.0034, 0.0008], [0.0034, 0.0]], v3(0.0, bore + 0.018, 0.620), DVec3::Y, 14), COPPER);
    b.round(&[[0.180, 0.0125], [0.520, 0.0125], [0.521, 0.0142], [0.5225, 0.0150], [0.545, 0.0150], [0.548, 0.0130], [0.548, 0.0]], 0.050, 26, STEEL);
    b.mill(&[[0.508, 0.045], [0.508, 0.086], [0.518, 0.086], [0.518, 0.045]], 0.002, 0.0060, 0.0008, STEEL);
    // the wooden pump, turned with grooves
    let mut line = vec![[0.238, 0.0], [0.238, 0.0265], [0.241, 0.0290]];
    for i in 0..13 {
        let z = 0.258 + 0.0118 * f64::from(i);
        line.extend([[z, 0.0300], [z + 0.0022, 0.0278], [z + 0.0048, 0.0278], [z + 0.0070, 0.0300]]);
    }
    line.extend([[0.430, 0.0290], [0.434, 0.0262], [0.434, 0.0]]);
    b.round(&line, 0.054, 30, WALNUT);
    b.both(block(v3(0.0135, 0.050, 0.150), v3(0.0165, 0.057, 0.250), 0.0006), BRIGHT);
    (b, Marks { muzzle: v3(0.0, bore, 0.638), sight: v3(0.0, bore + 0.0195, 0.10), port: v3(-0.022, 0.073, 0.112), fore: v3(0.0, 0.026, 0.33) })
}

fn marksman() -> (Bench, Marks) {
    let mut b = Bench::default();
    let bore = 0.076;
    wooden_grip(&mut b);
    // the stock: wood from the butt to the fore-end
    walnut(&mut b, 0.062);
    b.put(milled(&soft(&[[-0.262, 0.056], [-0.130, 0.056], [-0.122, 0.066], [-0.132, 0.081], [-0.252, 0.081], [-0.264, 0.070]], 0.005), Way::Across, -0.0165, 0.0165, 0.0065), WALNUT);
    let fore: Vec<Vec<DVec3>> = (0..=36)
        .map(|i| {
            let t = f64::from(i) / 36.0;
            let z = -0.010 + 0.500 * t;
            let end = if t > 0.95 { 1.0 - 5.0 * (t - 0.95) } else { 1.0 - 0.28 * (1.0 - t / 0.10).max(0.0).powi(2) };
            ring(v3(0.0, 0.050 - 0.002 * t, z), DVec3::X, DVec3::Y, (0.0235 - 0.0035 * t) * end, (0.0245 - 0.0045 * t) * end, 3.0, 32)
        })
        .collect();
    b.put(lofted(&fore), WALNUT);
    b.trigger(0.026, 0.086, STEEL);
    // the action, a round bridge with a flat for the scope
    b.round(&[[-0.052, 0.0], [-0.052, 0.0100], [-0.050, 0.0120], [-0.020, 0.0120], [-0.018, 0.0165], [0.178, 0.0165], [0.180, 0.0150]], bore, 30, STEEL);
    port(&mut b, 0.0166, [0.052, 0.128], [0.072, 0.086]);
    b.rail([-0.012, 0.172], 0.1010);
    b.bar([-0.0070, 0.086, -0.010], [0.0070, 0.0935, 0.170], 0.0006, STEEL);
    // bolt handle, bent down on the right
    b.put(turned(&[[0.0, 0.0062], [0.014, 0.0048], [0.040, 0.0040]], v3(-0.010, bore, 0.012), v3(-0.86, -0.42, -0.28), 16), BRIGHT);
    b.put(turned(&[[0.036, 0.0], [0.036, 0.0052], [0.0385, 0.0080], [0.046, 0.0102], [0.053, 0.0088], [0.0565, 0.0050], [0.0570, 0.0]], v3(-0.010, bore, 0.012), v3(-0.86, -0.42, -0.28), 22), BRIGHT);
    b.box_magazine(&[[0.110, 0.030], [0.1105, 0.008], [0.1120, -0.022]], [0.0135, 0.0340], (Stuff::Steel, 0.0));
    b.bar([-0.0150, 0.0225, 0.070], [0.0150, 0.0275, 0.152], 0.0016, STEEL);
    // a heavy barrel with flutes, and its brake
    b.round(&[[0.176, 0.0160], [0.206, 0.0155], [0.250, 0.0120], [0.700, 0.0098], [0.701, 0.0092], [0.712, 0.0092]], bore, 28, STEEL);
    for i in 0..6 {
        let a = std::f64::consts::TAU * (f64::from(i) + 0.5) / 6.0;
        let (s, c) = a.sin_cos();
        b.put(turned(&[[0.300, 0.0], [0.303, 0.0020], [0.640, 0.0018], [0.643, 0.0]], v3(s * 0.0100, bore + c * 0.0100, 0.0), DVec3::Z, 6), PLASTIC);
    }
    b.hollow(&[[0.708, 0.0100], [0.709, 0.0130], [0.7225, 0.0130], [0.7235, 0.0104], [0.7295, 0.0104], [0.7305, 0.0130], [0.7385, 0.0130], [0.7395, 0.0104], [0.7455, 0.0104], [0.7465, 0.0130], [0.7560, 0.0130], [0.7570, 0.0118]], 0.0060, bore, 28, STEEL);
    b.round(&[[0.70, 0.0042], [0.7535, 0.0042], [0.7535, 0.0]], bore, 14, PLASTIC);
    // the scope: hollow, so that one can look through it
    let eye = 0.1405;
    b.hollow(&[[-0.070, 0.0205], [-0.069, 0.0215], [-0.030, 0.0215], [-0.024, 0.0190], [-0.016, 0.0150], [0.040, 0.0150], [0.041, 0.0180], [0.086, 0.0180], [0.087, 0.0150], [0.140, 0.0150], [0.172, 0.0265], [0.230, 0.0265], [0.231, 0.0255]], 0.0019, eye, 40, BLACK);
    b.hollow(&[[-0.0755, 0.0212], [-0.0745, 0.0224], [-0.0640, 0.0224], [-0.0630, 0.0212]], 0.0036, eye, 40, RUBBER);
    for i in 0..22 {
        let a = std::f64::consts::TAU * f64::from(i) / 22.0;
        b.put(turned(&[[-0.052, 0.0], [-0.052, 0.0010], [-0.036, 0.0010], [-0.036, 0.0]], v3(a.sin() * 0.0215, eye + a.cos() * 0.0215, 0.0), DVec3::Z, 5), BLACK);
    }
    b.knob(v3(0.0, eye + 0.017, 0.0635), DVec3::Y, 0.0128, 0.0160);
    b.knob(v3(-0.017, eye, 0.0635), -DVec3::X, 0.0128, 0.0150);
    b.knob(v3(0.017, eye, 0.0635), DVec3::X, 0.0112, 0.0100);
    for z in [0.012, 0.116] {
        // rings that hold it
        b.hollow(&[[z - 0.010, 0.0182], [z - 0.0092, 0.0190], [z + 0.0092, 0.0190], [z + 0.010, 0.0182]], 0.0042, eye, 32, BLACK);
        b.mill(&[[z - 0.010, 0.0990], [z + 0.010, 0.0990], [z + 0.010, eye - 0.0150], [z - 0.010, eye - 0.0150]], 0.0010, 0.0110, 0.0012, BLACK);
        for x in [-1.0, 1.0] {
            b.bar([x * 0.0195 - 0.0040, eye - 0.0060, z - 0.0085], [x * 0.0195 + 0.0040, eye + 0.0060, z + 0.0085], 0.0010, BLACK);
            for o in [-0.0045, 0.0045] {
                b.screw(v3(x * 0.0205, eye + 0.0060, z + o), DVec3::Y, 0.0022);
            }
        }
        b.put(turned(&[[-0.016, 0.0], [-0.016, 0.0050], [0.016, 0.0050], [0.018, 0.0040], [0.018, 0.0]], v3(0.0, 0.1000, z), -DVec3::X, 12), STEEL);
    }
    // cross hairs
    for (lo, hi) in [([-0.0140, -0.00010], [-0.0016, 0.00010]), ([0.0016, -0.00010], [0.0140, 0.00010]), ([-0.00010, -0.0140], [0.00010, -0.0016]), ([-0.00010, 0.0016], [0.00010, 0.0140])] {
        b.bar([lo[0], eye + lo[1], 0.0630], [hi[0], eye + hi[1], 0.0632], 0.0, PLASTIC);
    }
    b.put(turned(&[[0.0, 0.0], [0.0, 0.00022], [0.0002, 0.0]], v3(0.0, eye, 0.0628), -DVec3::Z, 8), RED);
    // folded legs under the fore-end
    b.bar([-0.0120, 0.0220, 0.436], [0.0120, 0.0320, 0.462], 0.0020, BLACK);
    for x in [-1.0, 1.0] {
        let d = v3(0.0, -0.02, -1.0);
        b.put(turned(&[[-0.004, 0.0], [-0.004, 0.0062], [0.012, 0.0062], [0.013, 0.0052], [0.100, 0.0052], [0.101, 0.0040], [0.160, 0.0040], [0.161, 0.0064], [0.176, 0.0064], [0.178, 0.0050], [0.178, 0.0]], v3(x * 0.0165, 0.0225, 0.452), d, 18), BLACK);
    }
    (b, Marks { muzzle: v3(0.0, bore, 0.760), sight: v3(0.0, eye, -0.075), port: v3(-0.022, 0.079, 0.090), fore: v3(0.0, 0.026, 0.33) })
}

fn coil() -> (Bench, Marks) {
    let mut b = Bench::default();
    let bore = 0.068;
    b.grip(0.0155, 0.082, PLASTIC);
    // a cast body, its cooling fins, and the light of its cells
    b.mill(&[[-0.086, 0.044], [-0.070, 0.024], [0.024, 0.016], [0.034, 0.022], [0.084, 0.022], [0.096, 0.004], [0.168, 0.004], [0.184, 0.028], [0.192, 0.040], [0.192, 0.094], [0.178, 0.104], [-0.050, 0.104], [-0.086, 0.090]], 0.007, 0.0195, 0.0050, GREY);
    b.trigger(0.020, 0.088, BLACK);
    for i in 0..9 {
        let z = -0.040 + 0.0135 * f64::from(i);
        b.both(milled(&soft(&[[z, 0.062], [z + 0.0070, 0.062], [z + 0.0110, 0.092], [z + 0.0040, 0.092]], 0.0010), Way::Across, 0.0185, 0.0225, 0.0008), BLACK);
    }
    b.both(milled(&soft(&[[0.096, 0.060], [0.176, 0.060], [0.180, 0.066], [0.176, 0.092], [0.096, 0.092], [0.092, 0.086]], 0.003), Way::Across, 0.0185, 0.0212, 0.0010), BLACK);
    for i in 0..4 {
        let z = 0.100 + 0.0190 * f64::from(i);
        b.both(milled(&soft(&[[z, 0.066], [z + 0.0140, 0.066], [z + 0.0140, 0.086], [z, 0.086]], 0.002), Way::Across, 0.0208, 0.0217, 0.0003), ICE);
        for k in 0..3 {
            let y = 0.0705 + 0.0050 * f64::from(k);
            b.both(block(v3(0.0212, y, z - 0.0005), v3(0.0222, y + 0.0012, z + 0.0145), 0.0002), BLACK);
        }
    }
    // the battery, a cell that slides in from below
    b.box_magazine(&[[0.132, 0.010], [0.132, -0.022], [0.132, -0.058]], [0.0165, 0.0300], BLACK);
    b.both(milled(&soft(&[[0.110, -0.040], [0.154, -0.040], [0.154, -0.034], [0.110, -0.034]], 0.002), Way::Across, 0.0165, 0.0178, 0.0003), ICE);
    // the coils: copper wound on six bobbins between four rods
    b.round(&[[0.186, 0.0092], [0.560, 0.0092]], bore, 22, PLASTIC);
    let coils = 6;
    for i in 0..coils {
        let z = 0.196 + 0.056 * f64::from(i);
        let big = 0.0225 - 0.0010 * f64::from(i);
        for e in [z, z + 0.0405] {
            b.round(&[[e, 0.0092], [e, big + 0.0020], [e + 0.0008, big + 0.0028], [e + 0.0032, big + 0.0028], [e + 0.0040, big + 0.0020], [e + 0.0040, 0.0092]], bore, 30, BLACK);
        }
        let mut line = Vec::new();
        for k in 0..13 {
            let q = z + 0.0043 + 0.0028 * f64::from(k);
            line.extend([[q, big - 0.0012], [q + 0.0014, big], [q + 0.0028, big - 0.0012]]);
        }
        b.round(&line, bore, 24, COPPER);
        b.round(&[[z + 0.0450, 0.0135], [z + 0.0462, 0.0145], [z + 0.0538, 0.0145], [z + 0.0550, 0.0135]], bore, 26, ICE);
    }
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        b.put(turned(&[[0.184, 0.0034], [0.540, 0.0034], [0.541, 0.0]], v3(x * 0.0195, bore + y * 0.0195, 0.0), DVec3::Z, 12), STEEL);
        b.put(turned(&[[0.533, 0.0], [0.533, 0.0052], [0.541, 0.0052], [0.5435, 0.0035], [0.5435, 0.0]], v3(x * 0.0195, bore + y * 0.0195, 0.0), DVec3::Z, 6), BRIGHT);
    }
    // a shell under the coils for the left hand
    let shell = soft(&[[-0.0290, 0.0660], [-0.0290, 0.0420], [-0.0180, 0.0300], [0.0180, 0.0300], [0.0290, 0.0420], [0.0290, 0.0660], [0.0262, 0.0660], [0.0262, 0.0430], [0.0168, 0.0328], [-0.0168, 0.0328], [-0.0262, 0.0430], [-0.0262, 0.0660]], 0.0012);
    b.put(milled(&shell, Way::Along, 0.198, 0.480, 0.0009), PLASTIC);
    for i in 0..15 {
        let z = 0.232 + 0.0150 * f64::from(i);
        b.both(block(v3(0.0285, 0.0450, z), v3(0.0300, 0.0610, z + 0.0070), 0.0006), RUBBER);
    }
    b.hollow(&[[0.528, 0.0205], [0.529, 0.0270], [0.531, 0.0282], [0.543, 0.0282], [0.545, 0.0262], [0.5495, 0.0262], [0.5515, 0.0282], [0.566, 0.0282], [0.572, 0.0250], [0.573, 0.0236]], 0.0062, bore, 34, GREY);
    b.hollow(&[[0.560, 0.0205], [0.5675, 0.0205], [0.5685, 0.0190]], 0.0125, bore, 30, BLACK);
    b.hollow(&[[0.566, 0.0162], [0.5702, 0.0162], [0.5708, 0.0155]], 0.0032, bore, 30, ICE);
    b.round(&[[0.55, 0.0082], [0.563, 0.0082], [0.563, 0.0]], bore, 18, PLASTIC);
    // cables from the body to the coils
    for (x, y) in [(0.0150, 0.0960), (0.0085, 0.1010)] {
        let line = eased(&[[0.186, y - 0.012], [0.206, y + 0.004], [0.232, y + 0.002], [0.250, y - 0.008]], 7);
        for w in line.windows(2) {
            let (p, q) = (v3(x, w[0].y, w[0].x), v3(x, w[1].y, w[1].x));
            let m = turned(&[[-0.0003, 0.0030], [p.distance(q) + 0.0003, 0.0030]], p, q - p, 12);
            b.both(m, RUBBER);
        }
    }
    b.rail([-0.045, 0.170], 0.1130);
    reflex(&mut b, 0.060, 0.1140);
    stock(&mut b, 0.070, PLASTIC);
    b.round(&[[-0.0900, 0.0190], [-0.0885, 0.0205], [-0.0800, 0.0205]], 0.070, 28, BLACK);
    for at in [[-0.060, 0.044], [0.006, 0.030], [0.176, 0.034]] {
        b.pin(0.0195, at, 0.0045, BRIGHT);
    }
    (b, Marks { muzzle: v3(0.0, bore, 0.576), sight: v3(0.0, 0.1440, 0.073), port: v3(-0.024, 0.077, 0.080), fore: v3(0.0, 0.028, 0.33) })
}

/// The gun, with the points a game needs. The left hand side of its mesh is the gun's left.
#[must_use]
pub fn gun(what: Gun) -> (BuildingModel, Marks) {
    let (b, marks) = match what {
        Gun::Carbine => carbine(),
        Gun::Pistol => pistol(),
        Gun::Shotgun => shotgun(),
        Gun::Marksman => marksman(),
        Gun::Coil => coil(),
    };
    (b.finish(), marks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guns_are_whole_and_fit_the_hands() {
        for what in Gun::ALL {
            let (m, marks) = gun(what);
            let t = m.triangles(0);
            assert!(m.shapes.len() <= 16, "{what:?} shapes {}", m.shapes.len());
            assert!((4_000..60_000).contains(&t), "{what:?} {t}");
            let all: Vec<(Stuff, DVec3)> = m
                .pieces
                .iter()
                .flat_map(|q| {
                    let s = &m.shapes[q.shape as usize];
                    s.lods[0].mesh.vertices.iter().map(move |v| {
                        assert!((v.normal.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 0.02, "{what:?} {v:?}");
                        (s.stuff, DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3]))))
                    })
                })
                .collect();
            let (lo, hi) = all.iter().fold((DVec3::MAX, DVec3::MIN), |(lo, hi), (_, p)| (lo.min(*p), hi.max(*p)));
            println!("{what:?} {t} triangles, {} shapes, from {lo:.3} to {hi:.3}", m.shapes.len());
            assert!(lo.is_finite() && hi.is_finite());
            assert!((hi.z - marks.muzzle.z).abs() < 0.006, "{what:?} ends at {}", hi.z);
            assert!(hi.x < 0.07 && lo.x > -0.07, "{what:?} {lo} {hi}");
            // nothing stands between the eye and what the sight points at
            for (stuff, p) in &all {
                let hair = what == Gun::Marksman && (p.z - 0.063).abs() < 0.002;
                let off = p.x.hypot(p.y - marks.sight.y);
                assert!(matches!(what, Gun::Pistol | Gun::Shotgun) || hair || *stuff == Stuff::StainedGlass || off > 0.0015, "{what:?}: {stuff:?} at {p} in the line of sight");
            }
        }
    }
}
