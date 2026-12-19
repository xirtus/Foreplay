//! The live build's reef garden: `extendReef()` inside `buildReefSteps`
//! (web stages `reef-garden` and `reef-rock`, `scripts/island/*.mjs`; Ultra
//! Water, MIT, (c) 2026 Humpalumps). Brain corals, Turbinaria scrolls, sun
//! polyps, elkhorn and whip gorgonians grow on the reef, then broken
//! limestone/basalt shelves with coralline patches, chip aprons and plate
//! and tube colonies on the settled rock. Appended to the reef's arrays and
//! returned as a separate mesh (`reef.garden`). uw4-live.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
use super::{lerp3 as mix, tint, Cap, ProfileKind, Reef, ReefMesh, TAU};
use crate::scene::js_math::{cos, exp, hypot3, pow, sign, sin, Lcg};
use crate::scene::terrain::geometry::compute_vertex_normals;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Grow {
    Brain,
    Scroll,
    Stars,
    Elk,
    Whip,
}

struct Root {
    x: f64,
    z: f64,
    radius: f64,
}

impl Reef<'_> {
    /// `rockAt(x, z)`: the uppermost triangle, outcrops included.
    fn rock_at(&mut self, x: f64, z: f64) -> f64 {
        let mut top = (self.height_at)(x, z);
        for o in 0..self.outcrops.len() {
            let c = self.outcrops[o];
            if (c.x - x).powi(2) + (c.z - z).powi(2) > 3.3 * c.radius.powi(2) {
                continue;
            }
            if let Some(h) = self.surface(o, x, z, 0.0) {
                if h > top {
                    top = h;
                }
            }
        }
        top
    }

    fn vtx(&mut self, p: [f64; 3], c: [f64; 3]) -> u32 {
        self.vertex(p[0], p[1], p[2], c, false)
    }
}

/// `extendReef()`.
pub(super) fn extend_reef(s: &mut Reef<'_>) -> ReefMesh {
    let mut roots: Vec<Root> = Vec::new();
    let first_vertex = s.positions.len() / 3;
    let first_index = s.indices.len();
    let mut r = Lcg::new(407771);
    let groups: [(f64, f64, f64, Grow); 36] = [
        (-2.89, 245.96, 0.41, Grow::Brain), (-2.33, 246.37, 0.431, Grow::Scroll), (-3.17, 245.52, 0.23, Grow::Stars),
        (-1.57, 245.24, 0.29, Grow::Stars), (-1.04, 244.67, 0.56, Grow::Brain), (-3.73, 244.19, 0.86, Grow::Whip),
        (1.16, 244.48, 0.44, Grow::Brain), (1.87, 245.135, 0.24, Grow::Scroll), (2.53, 245.81, 0.31, Grow::Stars),
        (3.77, 245.48, 0.56, Grow::Brain), (3.76, 244.07, 0.23, Grow::Stars), (3.49, 243.14, 0.66, Grow::Whip),
        (-2.16, 242.07, 0.76, Grow::Scroll), (-4.33, 242.39, 0.98, Grow::Elk), (-5.33, 242.26, 0.7, Grow::Brain),
        (0.57, 242.24, 0.71, Grow::Whip), (1.32, 241.715, 0.45, Grow::Scroll), (6.86, 246.1, 1.33, Grow::Elk),
        (-6.7, 244.16, 1.44, Grow::Whip), (-7.93, 241.2, 1.16, Grow::Scroll), (-8.61, 240.66, 0.61, Grow::Stars),
        (-4.98, 238.51, 1.22, Grow::Whip), (-3.35, 237.82, 0.95, Grow::Scroll), (-2.51, 236.94, 0.58, Grow::Brain),
        (3.36, 236.24, 0.84, Grow::Scroll), (1.79, 235.6, 1.29, Grow::Elk), (4.91, 238.2, 1.22, Grow::Brain),
        (6.45, 239.32, 1.37, Grow::Whip), (0.32, 233.7, 0.88, Grow::Brain), (-0.6, 231.18, 1.4, Grow::Elk),
        (-2.29, 229.58, 1.27, Grow::Whip), (3.35, 230.2, 1.03, Grow::Scroll), (-11.8, 238.19, 1.16, Grow::Elk),
        (11.72, 238.53, 1.45, Grow::Whip), (-10.02, 245.72, 0.89, Grow::Brain), (7.39, 234.91, 1.54, Grow::Elk),
    ];
    for (x, z, span, grow) in groups {
        let y = s.rock_at(x, z);
        let rise = match grow {
            Grow::Scroll => 1.02,
            Grow::Whip => 1.65,
            Grow::Elk => 1.39,
            _ => 0.95,
        };
        let ceiling = if x.abs() < 6.0 && z >= 243.0 { -5.01 } else { -1.1 };
        let size = span.min((ceiling - y) / rise);
        if size < 0.116 || y < -9.4 {
            continue;
        }
        let start = s.positions.len();
        let phase = r.next() * TAU;
        let close = x.abs() < 4.5 && z > 243.0;
        match grow {
            Grow::Brain => brain(s, &mut r, x, y, z, size, phase, close),
            Grow::Scroll => scroll(s, &mut r, x, y, z, size, phase, close),
            Grow::Stars => stars(s, &mut r, x, y, z, size, phase, close),
            Grow::Elk => elk(s, &mut r, x, y, z, size, phase, close),
            Grow::Whip => whip(s, &mut r, x, y, z, size, phase, close),
        }
        for k in (start..s.positions.len()).step_by(3) {
            let h = (s.positions[k + 1] - y) / size;
            let light = 0.47 + 0.53 * 1f64.min(0f64.max(h * 2.4));
            s.colors[k] *= light;
            s.colors[k + 1] *= light;
            s.colors[k + 2] *= light;
        }
        roots.push(Root { x, z, radius: size * if grow == Grow::Elk { 1.42 } else { 1.0 } });
    }
    reef_rock(s, &roots);
    let xyz: Vec<f32> = s.positions[3 * first_vertex..].iter().map(|&v| v as f32).collect();
    let local: Vec<u32> = s.indices[first_index..].iter().map(|&i| i - first_vertex as u32).collect();
    assert!(xyz.len() <= 65536 * 3 && local.iter().all(|&i| (i as usize) < xyz.len() / 3), "Invalid reef extension range");
    let normals = compute_vertex_normals(&xyz, &local, false);
    ReefMesh { positions: xyz, colors: s.colors[3 * first_vertex..].iter().map(|&v| v as f32).collect(), indices: local, normals }
}

/// `brain(x, y, z, size, phase, close)`: massive brain coral.
fn brain(s: &mut Reef<'_>, r: &mut Lcg, x: f64, y: f64, z: f64, size: f64, phase: f64, close: bool) {
    let stone = mix([0.124, 0.242, 0.217], [0.615, 0.278, 0.087], r.next());
    let wall = mix(stone, [0.94, 0.764, 0.349], 0.83);
    let n: u32 = if close { 54 } else { 26 };
    let rows = if close { 20 } else { 10 };
    let eccentric = 0.58 + 0.33 * r.next();
    let mut last = 0;
    for j in 0..rows {
        let a = -1.24 + (std::f64::consts::PI / 2.0 + 1.24) * pow(j as f64 / rows as f64, 0.78);
        let dy = sin(a);
        let span = cos(a);
        let first = (s.positions.len() / 3) as u32;
        for i in 0..n {
            let u = TAU * i as f64 / n as f64;
            let c = cos(u);
            let sn = sin(u);
            let px = span * sn;
            let pz = span * c;
            let offset = 0.41 * sin(7.0 * px - 2.0 * pz + phase) + 0.33 * sin(7.0 * pz + 4.0 * dy);
            let groove = cos((if close { 22.0 } else { 12.0 }) * px + 5.8 * dy + 3.1 * sin(6.0 * pz + phase) + 4.5 * offset);
            let ridge = 0.5 + 0.5 * groove;
            let scale = size * (0.92 + 0.104 * ridge + 0.082 * sin(4.0 * u + phase) * span + 0.05 * offset);
            let col = mix(stone, wall, ridge * ridge);
            let light = (0.56 + 0.44 * (dy + 0.32)) * (0.42 + 0.62 * ridge);
            let fold = 0.12 * px + 0.046 * cos(3.0 * u + phase) * span;
            s.vertex(x + px * scale, y + (dy * 0.58 + fold) * scale, z + pz * scale * eccentric, tint(col, light), false);
        }
        if j != 0 {
            s.join(last, first, n, false);
        }
        last = first;
    }
    let top = s.vertex(x, y + 0.544 * size, z, tint(wall, 0.89), false);
    s.join(last, top, n, true);
}

/// `scroll(x, y, z, size, phase, close)`: Turbinaria whorls.
fn scroll(s: &mut Reef<'_>, r: &mut Lcg, x: f64, y: f64, z: f64, size: f64, phase: f64, close: bool) {
    let apricot = cos(phase) > 0.15;
    let color = if apricot { mix([0.85, 0.234, 0.078], [0.72, 0.16, 0.156], r.next()) } else { mix([0.21, 0.34, 0.292], [0.517, 0.263, 0.376], r.next()) };
    let edge = mix(color, if apricot { [0.97, 0.69, 0.38] } else { [0.78, 0.679, 0.584] }, 0.44);
    let n: u32 = if close { 48 } else { 26 };
    let profile: [[f64; 3]; 11] = [
        [0.15, -0.24, 0.22], [0.29, 0.06, 0.38], [0.66, 0.21, 0.68], [0.963, 0.345, 0.89], [1.013, 0.397, 1.08], [1.03, 0.431, 1.17],
        [1.011, 0.451, 1.02], [0.949, 0.428, 0.96], [0.81, 0.355, 0.87], [0.52, 0.287, 0.66], [0.21, 0.22, 0.37],
    ];
    let tiers = if close { 3 } else { 2 };
    let sweep = 0.48 + 0.21 * sin(phase);
    let (mut px, mut pz, mut py) = (x, z, y - 0.08 * size);
    for l in 0..tiers {
        let lf = l as f64;
        let radius = size * (1.0 - 0.16 * lf);
        let rot = phase + lf * 2.23;
        let mut last = 0;
        for k in 0..profile.len() {
            let [radius_scale, v, light] = profile[k];
            let first = (s.positions.len() / 3) as u32;
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                let fold = 0.068 * sin(4.0 * a + rot) + 0.031 * sin(9.0 * a + 0.48 * lf) + 0.042 * sin(2.0 * a + phase + 0.38 * v) + 0.012 * sin(14.0 * a + rot);
                let rise = v + radius_scale * (0.141 * sin(a + phase) + fold);
                let rr = radius * radius_scale * (0.88 + 0.72 * fold + sweep * 0.69 * cos(a - rot));
                let col = if k == 5 || k == 6 { edge } else { color };
                s.vertex(px + rr * sin(a), py + radius * rise, pz + rr * 0.8 * cos(a), tint(col, light * (0.86 + 0.15 * cos(7.0 * a + rot) + 0.062 * sin(13.0 * a + 0.22 * k as f64))), false);
            }
            if k != 0 {
                s.join(last, first, n, false);
            }
            last = first;
        }
        let c = s.vertex(px, py + 0.174 * radius, pz, tint(color, 0.27), false);
        s.join(last, c, n, true);
        px += 0.34 * radius * sin(rot);
        pz += 0.27 * radius * cos(rot);
        py += 0.227 * radius;
    }
}

/// `stars(x, y, z, size, phase, close)`: sun polyps.
fn stars(s: &mut Reef<'_>, r: &mut Lcg, x: f64, y: f64, z: f64, size: f64, phase: f64, close: bool) {
    let n: u32 = if close { 8 } else { 6 };
    let count = if close { 20 } else { 12 };
    let stem = mix([0.66, 0.116, 0.034], [0.47, 0.068, 0.091], r.next());
    let yellow = mix([0.89, 0.36, 0.057], [0.977, 0.78, 0.287], r.next());
    for j in 0..count {
        let az = phase + 2.39996 * j as f64;
        let d = (j as f64 / count as f64).sqrt();
        let dx = d * sin(az);
        let dz = d * cos(az);
        let h = (0.74 - 0.34 * d * d + 0.16 * r.next()) * size;
        let rad = (0.139 + 0.095 * r.next()) * size;
        let origin = [x + 0.74 * size * dx, y - 0.15 * size, z + 0.74 * size * dz];
        let end = [x + 0.95 * size * dx, y + h, z + 0.95 * size * dz];
        let mut last = 0;
        for k in 0..4 {
            let t = [0.0, 0.69, 0.92, 1.0][k];
            let rr = [0.92, 0.81, 1.12, 0.83][k] * rad;
            let [u, v, w] = mix(origin, end, t);
            let col = if k > 1 { tint(yellow, if k == 3 { 1.14 } else { 0.89 }) } else { tint(stem, if k != 0 { 0.84 } else { 0.34 }) };
            let first = (s.positions.len() / 3) as u32;
            for i in 0..n {
                let a = TAU * i as f64 / n as f64;
                s.vertex(u + rr * sin(a), v + rr * (0.11 * cos(a + az) + 0.094 * (i % 2) as f64), w + rr * cos(a), col, false);
            }
            if k != 0 {
                s.join(last, first, n, false);
            }
            last = first;
        }
        let c = s.vertex(end[0], end[1] - 0.65 * rad, end[2], tint(stem, 0.48), false);
        s.join(last, c, n, true);
    }
}

/// `elk(x, y, z, size, phase, close)`: elkhorn beams and tines.
fn elk(s: &mut Reef<'_>, r: &mut Lcg, x: f64, y: f64, z: f64, size: f64, phase: f64, close: bool) {
    let bark = mix([0.283, 0.145, 0.081], [0.476, 0.274, 0.13], r.next());
    let tip = mix([0.858, 0.724, 0.459], [0.792, 0.619, 0.524], r.next());
    let limb = |s: &mut Reef<'_>, p: [f64; 3], q: [f64; 3], a: f64, w: f64, h: f64, young: bool| {
        let c = cos(a);
        let sn = sin(a);
        let rise = q[1] - p[1];
        let run = crate::scene::js_math::hypot2(q[0] - p[0], q[2] - p[2]);
        let inv = 1.0 / crate::scene::js_math::hypot2(rise, run);
        let mut last = 0;
        for k in 0..3 {
            let t = if k == 2 { 0.96 } else { k as f64 * 0.61 };
            let rad = [0.79, 1.0, 0.67][k];
            let [u, v, b] = mix(p, q, t);
            let first = (s.positions.len() / 3) as u32;
            for j in 0..6 {
                let az = j as f64 * TAU / 6.0;
                let side = cos(az) * w * rad;
                let up = sin(az) * h * rad;
                let stain = if young { pow(t, 3.0) } else { 0.0 };
                s.vertex(
                    u + c * side - sn * up * rise * inv,
                    v + up * run * inv,
                    b - sn * side - c * up * rise * inv,
                    tint(mix(bark, tip, stain), (0.66 + 0.29 * sin(az)) * if young { 1.05 } else { 0.62 + 0.39 * t }),
                    false,
                );
            }
            if k != 0 {
                s.join(last, first, 6, false);
            }
            last = first;
        }
        let e = s.vtx(q, if young { tip } else { bark });
        s.join(last, e, 6, true);
    };
    for i in 0..(if close { 6 } else { 4 }) {
        let a = phase + i as f64 * 2.4;
        let span = size * (0.52 + 0.46 * r.next());
        let q = [x + span * sin(a), y + size * (0.33 + 0.34 * r.next()), z + span * cos(a)];
        limb(s, [x, y - 0.13 * size, z], q, a, 0.193 * size, 0.073 * size, false);
        for k in -1i32..=1 {
            let dir = a + k as f64 * (0.47 + 0.24 * r.next());
            let length = size * (0.23 + 0.21 * r.next());
            let p = mix([x, y - 0.13 * size, z], q, 1.0 - 0.114 * (k.abs() as f64));
            let t = [p[0] + length * sin(dir), p[1] + size * (0.23 + 0.39 * r.next()), p[2] + length * cos(dir)];
            limb(s, p, t, dir, 0.084 * size, 0.046 * size, true);
        }
    }
}

/// `whip(x, y, z, size, phase, close)`: whip gorgonians.
fn whip(s: &mut Reef<'_>, r: &mut Lcg, x: f64, y: f64, z: f64, size: f64, phase: f64, close: bool) {
    let body = mix([0.29, 0.059, 0.15], [0.146, 0.083, 0.26], r.next());
    let edge = mix(body, [0.683, 0.491, 0.604], 0.68);
    for j in 0..(if close { 10 } else { 6 }) {
        let a = phase + j as f64 * 2.4;
        let reach = 0.22 + 0.49 * r.next();
        let h = (0.89 + 0.68 * r.next()) * size;
        let mut p = [x, y - 0.052 * size, z];
        let segments = if close { 6 } else { 4 };
        for k in 1..=segments {
            let t = k as f64 / segments as f64;
            let len = size * reach * t * (1.47 - 0.47 * t);
            let u = x + cos(a) * len + size * (0.136 * t * t + 0.068 * sin(6.0 * t + a) * t);
            let v = y + h * t;
            let w = z + len * sin(a) + 0.07 * size * cos(4.0 * t + a) * t;
            let q = [u, v, w];
            let radius = size * (0.044 - 0.024 * t);
            s.branch(p, q, radius + 0.004, radius, mix(body, edge, t * 0.51), mix(body, edge, t * t), 4, Cap::Tip, None, None);
            p = q;
        }
    }
}

/// `reefRock()`: broken shelves, coralline patches, chip aprons and the
/// colonies that settle on them.
fn reef_rock(s: &mut Reef<'_>, roots: &[Root]) {
    let mut rand = Lcg::new(72879);
    let unit = |v: f64| 0f64.max(1f64.min(v));
    let bell = |x: f64| exp(-x * x);
    let power = |x: f64, k: f64| sign(x) * pow(x.abs(), k);
    let occupied = |x: f64, z: f64, r: f64| roots.iter().any(|q| (x - q.x).powi(2) + (z - q.z).powi(2) < (r + q.radius).powi(2));
    let mut patches: Vec<[f64; 4]> = Vec::new();
    let start_index = s.indices.len();

    // `colonyPatch(a, b, c, r)`.
    let colony_patch = |s: &mut Reef<'_>, rand: &mut Lcg, patches: &mut Vec<[f64; 4]>, a: u32, b: u32, c: u32, r: f64| {
        let at = |s: &Reef<'_>, id: u32| -> [f64; 3] { let k = 3 * id as usize; [s.positions[k], s.positions[k + 1], s.positions[k + 2]] };
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let norm = |a: [f64; 3]| { let l = hypot3(a[0], a[1], a[2]); [a[0] / l, a[1] / l, a[2] / l] };
        let (p, q, t) = (at(s, a), at(s, b), at(s, c));
        let u = norm(sub(q, p));
        let n = norm(cross(sub(q, p), sub(t, p)));
        let v = cross(n, u);
        if n[1] < -0.24 {
            return;
        }
        let mid: [f64; 3] = std::array::from_fn(|i| (p[i] + q[i] + t[i]) / 3.0);
        if occupied(mid[0], mid[2], r) || mid[1] - (s.height_at)(mid[0], mid[2]) < 0.085 {
            return;
        }
        if patches.iter().any(|t| (mid[0] - t[0]).powi(2) + (mid[1] - t[1]).powi(2) + (mid[2] - t[2]).powi(2) < (r + t[3]).powi(2)) {
            return;
        }
        patches.push([mid[0], mid[1], mid[2], r]);
        let pigment = if rand.next() < 0.42 { [0.491, 0.131, 0.096] } else if rand.next() < 0.68 { [0.473, 0.185, 0.234] } else { [0.272, 0.335, 0.097] };
        let phase = rand.next() * 6.28;
        let point = |s: &mut Reef<'_>, x: f64, y: f64, h: f64, k: f64| -> u32 {
            let w: [f64; 3] = std::array::from_fn(|i| mid[i] + r * (u[i] * x + v[i] * y + n[i] * h));
            s.vtx(w, tint(pigment, k))
        };
        let start = (s.positions.len() / 3) as u32;
        for j in 0..6 {
            let angle = j as f64 * TAU / 6.0 + phase;
            let scale = 0.74 + 0.31 * rand.next();
            let dx = cos(angle) * scale;
            let dz = sin(angle) * scale;
            point(s, dx, dz, -0.24, 0.37);
            let h = 0.13 + 0.14 * rand.next();
            let k = 1.23 + 0.31 * rand.next();
            point(s, dx * 0.82, dz * 0.74, h, k);
        }
        let h = 0.41 * rand.next();
        let centre = point(s, 0.0, 0.0, h, 0.84);
        for j in 0..6u32 {
            let x = start + 2 * j;
            let y = start + 2 * ((j + 1) % 6);
            s.indices.extend([x, y, y + 1, x, y + 1, x + 1, x + 1, y + 1, centre]);
        }
    };

    // `shelf(x, z, yaw, half, width, height, basalt, columns, ring, portal = false)`.
    let shelf = |s: &mut Reef<'_>, rand: &mut Lcg, patches: &mut Vec<[f64; 4]>, x: f64, z: f64, yaw: f64, half: f64, width: f64, height: f64, basalt: bool, columns: u32, ring: u32, portal: bool| {
        let dx = cos(yaw);
        let dz = sin(yaw);
        let phase = TAU * rand.next();
        let base = (s.positions.len() / 3) as u32;
        let first = s.indices.len();
        let rock = if basalt { [0.151, 0.161, 0.157] } else { [0.48, 0.394, 0.286] };
        let y = (s.height_at)(x, z);
        for i in 0..=columns {
            let t = (2 * i) as f64 / columns as f64 - 1.0;
            let along = half * t;
            let u = x + dx * along;
            let w = z + dz * along;
            let floor = (s.height_at)(u, w);
            let skew = 0.44 * sin(3.0 * t + phase) + 0.23 * cos(8.0 * t - phase);
            let rim = (1.0 - 0.956 * pow(t.abs(), if basalt { 6.0 } else { 4.0 })).sqrt();
            let fissure = bell((t - 0.47) / 0.105) + 0.71 * bell((t + 0.67) / 0.071);
            let toe = floor - 0.31f64.min(height * 0.37);
            let arch = if portal { unit(((t + 0.617) * 4.1).min((0.44 - t) * 6.37)) } else { 0.0 };
            let gap = arch * (1.72 - 0.53 * t + 0.13 * cos(11.0 * t) + 0.078 * sin(26.0 * t) - 0.31 * bell((t - 0.176) / 0.077));
            let relief = 1.0 + 0.19 * skew - 0.085 * fissure + 0.039 * cos(21.0 * t + phase);
            let fault = if portal { 0.53 * bell((t + 0.62) / 0.33) - 0.31 * bell((t - 0.1) / 0.26) + 0.18 * bell((t - 0.62) / 0.23) } else { 0.0 };
            let peak = y + height * (relief + (0.18 + sin(phase) * 0.11) * t) + fault;
            let upper = toe + 0.15f64.max(peak - toe) * (0.29 + 0.71 * rim);
            let bottom = (upper - 0.17 * height).min(toe + gap);
            let scale = width * (0.91 + 0.14 * cos(5.0 * t + phase) - 0.091 * fissure) * rim;
            for j in 0..ring {
                let a = TAU * j as f64 / ring as f64;
                let v = 0.5 + 0.5 * power(sin(a), if basalt { 0.6 } else { 0.77 });
                let b = power(cos(a), if basalt { 0.59 } else { 0.68 });
                let shank = bottom + (upper - bottom) * v;
                let strike = shank + 0.17 * u + 0.08 * w;
                let fault = 0.24 * sin(2.11 * strike + phase) + 0.09 * sin(4.13 * u - 1.42 * w);
                let pocket = bell((v - 0.34 - 0.21 * skew - 0.09 * sin(6.0 * t + phase)) / 0.094);
                let crack = bell(7.9 * sin(4.53 * along + fault + 0.21 * shank));
                let grain = (rand.next() - 0.5) * 0.085;
                let flow = if basalt { 0.12 * sin(8.4 * strike + fault) } else { 0.11 * cos(11.61 * strike + 1.08 * u) };
                let polish = if portal { 0.57 } else { 1.0 };
                let lip = 1.0 + polish * (-0.19 * pocket - 0.14 * crack + flow + 0.73 * grain + 0.06 * cos(5.0 * a + phase + 8.0 * t));
                let lateral = b * scale * lip + width * (0.37 * skew + (v - 0.5) * 0.34);
                let px = u - dz * lateral;
                let pz = w + dx * lateral;
                let py = shank + height * (0.075 * lateral / width + 0.029 * sin(12.0 * t + phase));
                let open = unit(0.5 + 0.51 * sin(a));
                let depth = unit((py - floor + 0.035) / (0.35 * height + 0.06));
                let crust = unit(1.73 * (sin(6.1 * px + 5.4 * py) + 0.68 * cos(8.17 * pz - 3.1 * px) - 0.58));
                let algae = unit(0.51 + 0.59 * sin(5.91 * pz + 0.41 * px - 3.61 * py));
                let shade = (0.41 + 0.64 * open) * (0.51 + 0.49 * depth) * (1.0 - 0.38 * pocket - 0.24 * crack - 0.23 * fissure + grain);
                let tinting = [
                    rock[0] * (1.0 - 0.29 * algae) + 0.159 * crust,
                    rock[1] * (1.0 - 0.36 * crust) + 0.031 * algae,
                    rock[2] * (1.0 - 0.17 * algae) + 0.062 * crust,
                ];
                s.vertex(px, py, pz, tint(tinting, shade), true);
            }
            if i == 0 {
                continue;
            }
            for j in 0..ring {
                let k = base + (i - 1) * ring;
                let l = k + j;
                let rr = k + (j + 1) % ring;
                s.indices.extend([l, l + ring, rr, rr, l + ring, rr + ring]);
            }
        }
        for at_end in [0u32, 1] {
            let start = base + at_end * columns * ring;
            let mut centre = [0.0f64; 3];
            for j in 0..ring {
                for k in 0..3 {
                    centre[k] += s.positions[3 * (start + j) as usize + k] / ring as f64;
                }
            }
            let p = s.vertex(centre[0], centre[1], centre[2], tint(rock, 0.43), true);
            for j in 0..ring {
                let l = start + j;
                let rr = start + (j + 1) % ring;
                if at_end == 1 {
                    s.indices.extend([p, rr, l]);
                } else {
                    s.indices.extend([p, l, rr]);
                }
            }
        }
        let end = s.indices.len();
        if columns >= 20 {
            let mut i = first;
            while i < end && patches.len() < 161 {
                if rand.next() < 0.037 {
                    let (a, b, c) = (s.indices[i], s.indices[i + 1], s.indices[i + 2]);
                    let r = 0.024 + 0.067 * rand.next();
                    colony_patch(s, rand, patches, a, b, c, r);
                }
                i += 3;
            }
        }
    };
    let p = &mut patches;
    shelf(s, &mut rand, p, 3.51, 240.43, -0.065, 1.996, 0.617, 2.51, false, 58, 32, true);
    shelf(s, &mut rand, p, -1.37, 239.93, 1.76, 1.32, 0.481, 1.92, true, 37, 24, false);
    shelf(s, &mut rand, p, -1.9, 240.75, 0.84, 0.79, 0.503, 1.16, true, 21, 18, false);
    shelf(s, &mut rand, p, 4.94, 240.75, -0.61, 0.86, 0.459, 1.12, false, 22, 16, false);
    let blocks: [[f64; 7]; 8] = [
        [-1.76, 247.42, 0.38, 0.73, 0.37, 0.5, 1.0], [-3.12, 248.45, -0.69, 1.28, 0.417, 0.62, 1.0],
        [2.37, 247.96, -0.19, 1.3, 0.57, 0.71, 0.0], [3.61, 247.64, 0.63, 0.73, 0.42, 0.46, 0.0],
        [1.21, 240.26, -1.47, 0.78, 0.39, 0.87, 0.0], [-2.53, 240.6, 1.43, 1.03, 0.49, 0.87, 1.0],
        [-6.82, 246.46, 0.39, 1.32, 0.48, 1.72, 1.0], [6.81, 246.06, -0.53, 1.05, 0.65, 1.25, 0.0],
    ];
    for [x, z, angle, half, width, h, basalt] in blocks {
        if occupied(x, z, half * 0.73) {
            continue;
        }
        shelf(s, &mut rand, p, x, z, angle, half, width, h, basalt != 0.0, 21, 15, false);
    }
    for [x, z, span, basalt] in [[3.4, 241.33, 2.23, 0.0], [-1.53, 241.59, 0.96, 1.0], [2.27, 248.36, 1.02, 0.0], [-2.08, 247.81, 1.34, 1.0]] {
        for _ in 0..7 {
            let u = x + span * (rand.next() * 2.0 - 1.0);
            let w = z + rand.next() * 0.59 - 0.12;
            let r = 0.091 + 0.231 * rand.next();
            if occupied(u, w, r) || u.abs() < 0.86 || s.outcrops.iter().any(|q| (q.x - u).powi(2) + (q.z - w).powi(2) < (0.74 * q.radius + r).powi(2)) {
                continue;
            }
            let yaw = rand.next() * 2.96;
            let width = r * (0.41 + 0.37 * rand.next());
            let height = r * (0.36 + 0.46 * rand.next());
            shelf(s, &mut rand, p, u, w, yaw, r, width, height, basalt != 0.0, 10, 8, false);
        }
    }
    shelf(s, &mut rand, p, 1.94, 240.84, 0.58, 0.64, 0.51, 1.82, false, 20, 16, false);
    shelf(s, &mut rand, p, 4.94, 240.74, -0.79, 0.63, 0.37, 1.56, true, 18, 14, false);
    let stop = s.indices.len();
    // `surface(x, z)`: the upper mineral envelope of the pieces above.
    let surface = |s: &Reef<'_>, x: f64, z: f64| -> f64 {
        let mut top = f64::NEG_INFINITY;
        let (pos, col) = (&s.positions, &s.colors);
        for i in (start_index..stop).step_by(3) {
            let a = s.indices[i] as usize * 3;
            let b = s.indices[i + 1] as usize * 3;
            let c = s.indices[i + 2] as usize * 3;
            if col[a + 1] < 0.0 {
                continue;
            }
            let dx = x - pos[a];
            let dz = z - pos[a + 2];
            let bx = pos[b] - pos[a];
            let bz = pos[b + 2] - pos[a + 2];
            let cx = pos[c] - pos[a];
            let cz = pos[c + 2] - pos[a + 2];
            let d = bx * cz - bz * cx;
            if d >= -1e-8 {
                continue;
            }
            let u = (dx * cz - dz * cx) / d;
            let v = (dz * bx - dx * bz) / d;
            if u < 0.0 || v < 0.0 || u + v > 1.0 {
                continue;
            }
            top = top.max(pos[a + 1] * (1.0 - u - v) + pos[b + 1] * u + pos[c + 1] * v);
        }
        top
    };
    for [x, z, r] in [[1.97, 241.1, 0.31], [2.19, 240.8, 0.24], [3.05, 240.37, 0.18], [4.75, 240.21, 0.38], [-1.18, 240.3, 0.24], [-1.16, 239.96, 0.2]] {
        let y = surface(s, x, z);
        if !y.is_finite() || occupied(x, z, r) {
            continue;
        }
        let pigment = if x < 0.0 { [0.54, 0.25, 0.109] } else { [0.627, 0.239, 0.139] };
        s.colony(x, y + 0.03 * r, z, r, r, pigment, ProfileKind::Table, 12, 0.0);
    }
    for [x, z] in [[2.48, 240.6], [2.61, 240.55], [2.65, 240.42], [4.27, 240.31], [4.38, 240.29]] {
        let y = surface(s, x, z);
        if !y.is_finite() || occupied(x, z, 0.1) {
            continue;
        }
        let radius = 0.046 + 0.024 * rand.next();
        let height = 0.23 + 0.21 * rand.next();
        let azimuth = TAU * rand.next();
        s.colony(x, y, z, radius, height, [0.78, 0.28, 0.068], ProfileKind::Sponge, 8, azimuth);
    }
}
