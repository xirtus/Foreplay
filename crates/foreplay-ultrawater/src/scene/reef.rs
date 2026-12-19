//! Port of `src/scene/reef.js` (Ultra Water, MIT, (c) 2026 Humpalumps): the
//! fringing reef as one indexed mesh in metres. Limestone outcrops, sea fans,
//! staghorn coral, foliose plates, tube sponges, encrusting knuckles and sea
//! grass, anchored on the rendered sand. The sign of green tags living tissue;
//! negative red tags the moving grass blades.
//!
//! Positions and colours are plain JS arrays upstream (`f64` until the final
//! `Float32Array`), so they are kept as `f64` here.

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::collapsible_if, clippy::needless_range_loop)]
use super::js_math::{cos, exp, hypot2, hypot3, pow, round, sin, Lcg};
use super::terrain::geometry::compute_vertex_normals;
use std::f64::consts::PI;

/// `heightAt(x, z)` of the rendered terrain.
pub type HeightAt<'a> = &'a dyn Fn(f64, f64) -> f64;

const TAU: f64 = 2.0 * PI;

fn tint(c: [f64; 3], k: f64) -> [f64; 3] {
    [c[0] * k, c[1] * k, c[2] * k]
}
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
}

/// The reef mesh (`{ positions, indices, colors, normals }`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReefMesh {
    pub positions: Vec<f32>,
    pub indices: Vec<u32>,
    pub colors: Vec<f32>,
    pub normals: Vec<f32>,
}

const TABLE: [[f64; 3]; 9] = [
    [0.15, -0.54, 0.16], [0.27, -0.16, 0.39], [0.74, 0.008, 0.67], [0.96, 0.119, 1.03],
    [1.0, 0.18, 1.39], [0.975, 0.215, 1.68], [0.91, 0.17, 1.24], [0.68, 0.065, 1.04], [0.0, 0.0, 0.6],
];
const SPONGE: [[f64; 3]; 7] = [[0.8, -0.33, 0.26], [0.86, 0.42, 0.63], [1.0, 0.91, 0.95], [0.94, 1.0, 1.37], [0.73, 1.0, 1.1], [0.68, 0.86, 0.25], [0.0, 0.51, 0.015]];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProfileKind {
    Table,
    Sponge,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cap {
    Tip,
    Open,
    Dome,
    Cup,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Grow {
    SeaFan,
    Staghorn,
}

/// One limestone outcrop: its index and vertex ranges for `surface`.
#[derive(Clone, Copy)]
struct Outcrop {
    x: f64,
    z: f64,
    radius: f64,
    first_index: usize,
    end_index: usize,
    first_vertex: usize,
    end_vertex: usize,
}

/// A ring for `branch`'s optional `shoulder` / `turn`: `[center, radius, color]`.
type Ring = ([f64; 3], f64, [f64; 3]);

struct Reef<'a> {
    height_at: HeightAt<'a>,
    fine: bool,
    rand: Lcg,
    positions: Vec<f64>,
    colors: Vec<f64>,
    indices: Vec<u32>,
    limestone: Vec<(usize, usize)>,
    outcrops: Vec<Outcrop>,
    meadow: Vec<[f64; 3]>,
}

impl Reef<'_> {
    fn vary(&mut self, n: f64) -> f64 {
        self.rand.vary(n)
    }
    fn vertex(&mut self, x: f64, y: f64, z: f64, c: [f64; 3], mineral: bool) -> u32 {
        self.colors.extend([c[0], if mineral { c[1] } else { -c[1] }, c[2]]);
        self.positions.extend([x, y, z]);
        (self.positions.len() / 3 - 1) as u32
    }
    fn join(&mut self, a: u32, b: u32, n: u32, cap: bool) {
        for i in 0..n {
            let j = (i + 1) % n;
            if cap {
                self.indices.extend([a + i, a + j, b]);
            } else {
                self.indices.extend([a + i, a + j, b + j, a + i, b + j, b + i]);
            }
        }
    }

    /// `colony(x, y, z, radius, height, color, profile, sides, azimuth = 0)`.
    #[allow(clippy::too_many_arguments)]
    fn colony(&mut self, x: f64, y: f64, z: f64, radius: f64, height: f64, color: [f64; 3], kind: ProfileKind, sides: u32, azimuth: f64) {
        let phase = TAU * self.rand.next();
        let squash = 0.85 + self.vary(0.15);
        let relief = 0.01;
        let sponge = kind == ProfileKind::Sponge;
        let profile: &[[f64; 3]] = if sponge { &SPONGE } else { &TABLE };
        let tilt = if sponge { 0.027 } else { 0.14 };
        let lean = if sponge { 0.26 + self.vary(0.1) } else { 0.0 };
        let pleats = self.fine && kind == ProfileKind::Table && sides == 30;
        let (mut prev, mut prev_size): (Option<u32>, u32) = (None, 0);
        for &[r, h, light] in profile {
            let start = (self.positions.len() / 3) as u32;
            let cx = x + h * height * lean * sin(azimuth);
            let cz = z + h * height * lean * cos(azimuth);
            if r == 0.0 {
                self.vertex(cx, y + height * h, cz, tint(color, light), false);
                self.join(prev.unwrap(), start, prev_size, true);
                return;
            }
            let split = pleats && r > 0.27;
            let ring_size = if split { 2 * sides } else { sides };
            for i in 0..sides {
                let a = TAU * i as f64 / sides as f64;
                let lobe = 1.0 + 0.1 * sin(a * 3.0 + phase) + (if sponge { 0.025 } else { 0.09 }) * cos(a * 7.0 - phase);
                let d = radius * r * (lobe + self.vary(relief));
                let wave = tilt * sin(a + phase) + (if sponge { 0.018 } else { 0.045 }) * sin(5.0 * a + phase);
                let flute = if kind == ProfileKind::Table { sin(9.0 * a - phase) } else { 0.0 };
                let dy = r * wave + r * r * r * 0.037 * flute;
                let septum = if pleats { 0.14 * cos(13.0 * a + phase) * r } else { 0.0 };
                let mut tissue = tint(color, light * (1.0 + 0.18 * flute + septum + self.vary(0.14)));
                if r > 0.94 && light > 1.3 {
                    let edge = 0.29 + 0.14 * sin(5.0 * a + phase);
                    tissue[0] += (0.96 - tissue[0]) * edge;
                    tissue[1] += (0.78 - tissue[1]) * edge;
                    tissue[2] += (0.58 - tissue[2]) * edge;
                }
                let vy = y + height * (h + dy + r * self.vary(relief * 0.32));
                self.vertex(cx + d * sin(a), vy, cz + d * squash * cos(a), tissue, false);
                if split {
                    self.vertex(0.0, 0.0, 0.0, tissue, false);
                }
            }
            if split {
                let s = start as usize;
                let n = sides as usize;
                for i in 0..n {
                    let p = (s + 2 * i) * 3;
                    let q = (s + 2 * ((i + 1) % n)) * 3;
                    let u = (s + 2 * ((i + n - 1) % n)) * 3;
                    let v = (s + 2 * ((i + 2) % n)) * 3;
                    let angle = TAU * (i as f64 + 0.5) / sides as f64;
                    let crease = r * r * sin(17.0 * angle + phase + sin(6.0 * angle));
                    for k in 0..3 {
                        self.positions[p + 3 + k] = (9.0 * (self.positions[p + k] + self.positions[q + k]) - self.positions[u + k] - self.positions[v + k]) / 16.0;
                        self.colors[p + 3 + k] = (0.5 + 0.064 * crease) * (self.colors[p + k] + self.colors[q + k]);
                    }
                    self.positions[p + 4] += 0.024 * height * crease;
                }
            }
            match prev {
                Some(prev) if ring_size != prev_size => {
                    for i in 0..prev_size {
                        let j = (i + 1) % prev_size;
                        let mid = start + 2 * i + 1;
                        self.indices.extend([prev + i, prev + j, mid, prev + j, start + 2 * j, mid, prev + i, mid, start + 2 * i]);
                    }
                }
                Some(prev) => self.join(prev, start, ring_size, false),
                None => {}
            }
            prev = Some(start);
            prev_size = ring_size;
            if sponge && h == 1.0 {
                prev = Some((self.positions.len() / 3) as u32);
                let s = start as usize * 3;
                let pos: Vec<f64> = self.positions[s..].to_vec();
                let col: Vec<f64> = self.colors[s..].to_vec();
                self.positions.extend(pos);
                self.colors.extend(col);
            }
        }
    }

    /// `outcrop(x, y, z, radius, h, stone, sides, rows)`: returns its index in
    /// `self.outcrops` (the upstream `surface` closure).
    #[allow(clippy::too_many_arguments)]
    fn outcrop(&mut self, x: f64, y: f64, z: f64, radius: f64, h: f64, stone: [f64; 3], sides: u32, rows: u32) -> usize {
        let first_index = self.indices.len();
        let first_vertex = self.positions.len();
        let phase = TAU * self.rand.next();
        let phase2 = TAU * self.rand.next();
        let squash = 0.82 + self.vary(0.16);
        let lean = self.vary(0.24);
        let cut = 0.34 + self.vary(0.13);
        let mut last: Option<u32> = None;
        for j in 0..=rows {
            let t = j as f64 / rows as f64;
            let level = 1.0 - 1.27 * pow(1.0 - t, 1.4);
            let cap = 0f64.max(1.0 - pow(0f64.max(level), 3.0)).sqrt();
            let ring = (self.positions.len() / 3) as u32;
            if j == rows {
                let top = self.vertex(x + h * lean, y + h, z, stone, true);
                self.join(last.unwrap(), top, sides, true);
                break;
            }
            for i in 0..sides {
                let a = TAU * i as f64 / sides as f64;
                let b = a + phase + 0.23 * level;
                let lobe = 0.16 * sin(3.0 * b + phase2) + 0.097 * cos(5.0 * b) + 0.061 * sin(11.0 * b + 0.5 * cos(level * 6.0 + a));
                let groove = pow(0f64.max(cos(7.0 * b + 1.2 * sin(4.0 * a + level * 4.0))), 4.0);
                let flute = 0.059 * sin(17.0 * b + 2.8 * sin(5.0 * a + level * 6.0));
                let lip = cut - level + 0.12 * sin(4.0 * a + phase) + 0.057 * sin(9.0 * a + phase2);
                let cavity = exp(-72.0 * lip * lip) * (0.11 + 0.1 * cos(3.0 * a + phase2));
                let speck = self.vary(0.039);
                let d = radius
                    * cap
                    * (1.0 + lobe + flute - 0.115 * groove - cavity + speck + 0.063 * sin(15.0 * level + 4.0 * a + phase2) + 0.049 * cos(27.0 * level + 6.0 * a));
                let lift = 0.13 * cos(a + phase) + 0.061 * sin(5.0 * a + phase2) + 0.03 * cos(11.0 * a + phase);
                let rise = h * (level + cap * (lift + self.vary(0.012)));
                let growth = 0.5 + 0.5 * sin(4.0 * a + phase + 3.0 * level);
                let shade = (0.65 + 0.5 * level + self.vary(0.18)) * (1.0 - cavity * 2.5 - 0.28 * groove + 2.0 * speck);
                let crust = 0f64.max(sin(6.0 * b - 3.0 * level) + 0.48 * cos(9.0 * a + phase2 + 7.0 * level) - 0.42) * 0f64.max(level - 0.1);
                let c = tint(
                    [stone[0] * (1.0 - 0.44 * growth + 0.69 * crust), stone[1] * (1.0 - 0.51 * crust), stone[2] * (1.0 - 0.27 * growth + 0.42 * crust)],
                    shade,
                );
                self.vertex(x + d * sin(a) + h * lean * level, y + rise, z + squash * d * cos(a), c, true);
            }
            if let Some(last) = last {
                self.join(last, ring, sides, false);
            }
            last = Some(ring);
        }
        let end_index = self.indices.len();
        let end_vertex = self.positions.len();
        self.limestone.push((first_index, end_index));
        self.outcrops.push(Outcrop { x, z, radius, first_index, end_index, first_vertex, end_vertex });
        self.outcrops.len() - 1
    }

    /// The outcrop's `surface(px, pz, contact = 0)`: top of its highest
    /// triangle under the point, darkening the crevice around it.
    fn surface(&mut self, o: usize, px: f64, pz: f64, contact: f64) -> Option<f64> {
        let o = self.outcrops[o];
        let pos = &self.positions;
        let mut top = f64::NEG_INFINITY;
        for i in (o.first_index..o.end_index).step_by(3) {
            let a = self.indices[i] as usize * 3;
            let b = self.indices[i + 1] as usize * 3;
            let c = self.indices[i + 2] as usize * 3;
            let ax = pos[a];
            let az = pos[a + 2];
            let bx = pos[b] - ax;
            let bz = pos[b + 2] - az;
            let cx = pos[c] - ax;
            let cz = pos[c + 2] - az;
            let det = bx * cz - bz * cx;
            if det >= -1e-10 {
                continue;
            }
            let u = ((px - ax) * cz - (pz - az) * cx) / det;
            let v = (bx * (pz - az) - bz * (px - ax)) / det;
            if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                top = top.max(pos[a + 1] * (1.0 - u - v) + pos[b + 1] * u + pos[c + 1] * v);
            }
        }
        if top == f64::NEG_INFINITY {
            return None;
        }
        if contact > 0.0 {
            for i in (o.first_vertex..o.end_vertex).step_by(3) {
                let dx = self.positions[i] - px;
                let dy = self.positions[i + 1] - top;
                let dz = self.positions[i + 2] - pz;
                let d = (dx * dx + dy * dy + dz * dz) / (contact * contact);
                if d >= 1.0 {
                    continue;
                }
                let obscurance = 1.0 - 0.51 * pow(1.0 - d, 2.0);
                self.colors[i] *= obscurance;
                self.colors[i + 1] *= obscurance;
                self.colors[i + 2] *= obscurance;
            }
        }
        Some(top)
    }

    /// `branch(p, q, r, endRadius, color, tip, sides, cap = 'tip', shoulder = null, turn = null)`.
    #[allow(clippy::too_many_arguments)]
    fn branch(&mut self, p: [f64; 3], q: [f64; 3], r: f64, end_radius: f64, color: [f64; 3], tip: [f64; 3], sides: u32, cap: Cap, shoulder: Option<Ring>, turn: Option<Ring>) {
        let (x, y, z) = (q[0] - p[0], q[1] - p[1], q[2] - p[2]);
        let length = hypot3(x, y, z);
        let horizontal = hypot2(x, z);
        let ux = if horizontal != 0.0 { z / horizontal } else { 1.0 };
        let uz = if horizontal != 0.0 { -x / horizontal } else { 0.0 };
        let vx = y * uz / length;
        let vy = (z * ux - x * uz) / length;
        let vz = -y * ux / length;
        let mut last: Option<u32> = None;
        let (mut tx, mut ty, mut tz) = (x / length, y / length, z / length);
        let (mut ax, mut ay, mut az, mut bx, mut by, mut bz) = (ux, 0.0, uz, vx, vy, vz);
        let mut ring = |s: &mut Self, center: [f64; 3], radius: f64, c: [f64; 3], offset: f64, f: [f64; 9]| {
            let [tx, ty, tz, ax, ay, az, bx, by, bz] = f;
            let start = (s.positions.len() / 3) as u32;
            for i in 0..sides {
                let a = TAU * i as f64 / sides as f64;
                let u = radius * cos(a);
                let v = radius * sin(a);
                s.vertex(
                    center[0] + tx * offset + ax * u + bx * v,
                    center[1] + ty * offset + ay * u + by * v,
                    center[2] + tz * offset + az * u + bz * v,
                    c,
                    false,
                );
            }
            if let Some(last) = last {
                s.join(last, start, sides, false);
            }
            last = Some(start);
        };
        let frame = |tx: f64, ty: f64, tz: f64, ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64| [tx, ty, tz, ax, ay, az, bx, by, bz];
        ring(self, p, r, color, -r * 0.55, frame(tx, ty, tz, ax, ay, az, bx, by, bz));
        if let Some((c, rr, col)) = shoulder {
            ring(self, c, rr, col, 0.0, frame(tx, ty, tz, ax, ay, az, bx, by, bz));
        }
        if let Some((last_bend, rr, col)) = turn {
            ring(self, last_bend, rr, col, 0.0, frame(tx, ty, tz, ax, ay, az, bx, by, bz));
            let dx = q[0] - last_bend[0];
            let dy = q[1] - last_bend[1];
            let dz = q[2] - last_bend[2];
            let len = hypot3(dx, dy, dz);
            let sx = tx + dx / len;
            let sy = ty + dy / len;
            let sz = tz + dz / len;
            let k = 2.0 / (sx * sx + sy * sy + sz * sz);
            let u = k * (sx * ux + sz * uz);
            let v = k * (sx * vx + sy * vy + sz * vz);
            ax -= u * sx;
            ay -= u * sy;
            az -= u * sz;
            bx -= v * sx;
            by -= v * sy;
            bz -= v * sz;
            tx = dx / len;
            ty = dy / len;
            tz = dz / len;
        }
        let f = frame(tx, ty, tz, ax, ay, az, bx, by, bz);
        ring(self, q, end_radius, tip, 0.0, f);
        if cap == Cap::Open {
            return;
        }
        let dome = cap == Cap::Dome;
        let cup = cap == Cap::Cup;
        if dome {
            ring(self, q, 0.71 * end_radius, tip, 0.66 * end_radius, f);
        }
        let k = (if cup { -0.15 } else if dome { 0.96 } else { 0.8 }) * end_radius;
        let last = last.unwrap();
        let v = self.vertex(q[0] + tx * k, q[1] + ty * k, q[2] + tz * k, if cup { tint(color, 0.34) } else { tip }, false);
        self.join(last, v, sides, true);
    }

    fn sea_fan(&mut self, root: [f64; 3], scale: f64, detailed: bool) {
        let a = self.vary(0.48);
        let phase = TAU * self.rand.next();
        let col = if self.rand.next() < 0.55 { [0.78, 0.125, 0.24] } else { [0.52, 0.15, 0.41] };
        let rings = if detailed { 16 } else { 5 };
        let dx = cos(a);
        let dz = sin(a);
        let mut inner = vec![root];
        for j in 1..=rings {
            let jf = j as f64;
            let t = jf / rings as f64;
            let count = 2 + j * if detailed { 4 } else { 2 };
            let cm1 = (count - 1) as f64;
            let mut outer: Vec<[f64; 3]> = Vec::with_capacity(count);
            let r = scale * if detailed { 0.0058 + 0.016 * pow(1.0 - t, 1.28) } else { 0.016 + 0.015 * pow(1.0 - t, 2.0) };
            let color = tint(col, 0.29 + 1.16 * t);
            for i in 0..count {
                let fi = i as f64;
                let rib = round(5.0 * fi / cm1);
                let leader = detailed && fi == round(rib * cm1 / 5.0);
                let rim = fi < count as f64 * 0.15 || fi > count as f64 * 0.85;
                let f = (fi + self.vary(if leader || rim { 0.13 } else { 0.32 })) / cm1 - 0.5;
                let angle = (if detailed { 2.44 } else { 1.85 }) * f + 0.12 * sin(t * 6.0 + 3.0 * f) + 0.07 * sin(t * 9.0 - 5.0 * f);
                let scallop = if detailed { 0.062 * pow(t, 3.0) * cos(f * 82.0 - phase) } else { 0.0 };
                let flare = 0.94 + 0.13 * sin(f * 17.0 + phase) + 0.088 * cos(f * 31.0) + scallop;
                let d = scale * (if detailed { 1.0 } else { 0.58 }) * t * (flare + self.vary(if leader || rim { 0.012 } else { 0.027 }));
                let span = d * 1.08 * sin(angle);
                let bend = d * (0.086 * cos(4.0 * angle + t) + 0.04 * sin(9.0 * angle - 5.0 * t) + self.vary(0.016));
                let q = [root[0] + span * dx - bend * dz, root[1] + d * (0.28 + 0.9 * cos(angle)), root[2] + span * dz + bend * dx];
                let parent = (fi + self.vary(0.23)) / cm1;
                let at = round((if leader { rib / 5.0 } else { parent }) * (inner.len() - 1) as f64);
                let p = inner[at as usize];
                let tip = tint(color, 1.0 + self.vary(0.22));
                let radius = r * if leader { 1.76 - t * 0.42 } else { 1.0 + 0.22 * cos(1.7 * fi + jf * sin(0.84 * fi)) };
                self.branch(p, q, radius * 1.19, radius, color, tip, 3, Cap::Tip, None, None);
                let sprout = |s: &mut Self, turn: f64, reach: f64, curl: f64| {
                    let axis = angle * 0.74 + turn;
                    let run = reach * sin(axis);
                    let end = [q[0] + run * dx - curl * dz, q[1] + reach * cos(axis), q[2] + run * dz + curl * dx];
                    s.branch(q, end, r * 0.85, r * 0.36, tip, tint(tip, 1.35 + 0.23 * cos(axis)), 3, Cap::Tip, None, None);
                };
                if i != 0 && j > 1 && self.rand.next() < 0.64 && detailed {
                    let patch = sin(f * 24.0 + phase + t * 5.0) + 0.72 * cos(f * 47.0 - t * 11.0);
                    let prev = outer[i - 1];
                    if j > 3 && j < rings - 1 && patch > 0.22 && hypot3(prev[0] - q[0], prev[1] - q[1], prev[2] - q[2]) < scale * 0.083 {
                        let v = 0.31 + 0.18 * sin(fi * 2.4 + phase);
                        self.branch(prev, lerp3(q, p, v), r * 0.59, r * 0.48, color, tip, 3, Cap::Open, None, None);
                    } else if j > 5 && sin(fi * 2.61 - jf * 3.87 + phase) > -0.26 {
                        let side = cos(fi * 4.1 + jf + phase);
                        sprout(self, if side > 0.0 { -0.83 } else { 0.67 }, scale * (0.048 + 0.022 * side), r * patch);
                    }
                }
                if !detailed && j >= 3 {
                    let end = [q[0] + 2.5 * r * sin(fi * 5.0), q[1] + 3.2 * r, q[2] + r * cos(jf * fi)];
                    self.branch(q, end, r * 0.77, r * 0.52, tip, tint(tip, 1.47), 3, Cap::Tip, None, None);
                }
                if detailed && j > 4 && (j == rings || self.rand.next() < 0.17) {
                    let turn = self.vary(0.55);
                    let reach = scale * (0.054 + self.vary(0.029));
                    let curl = r * self.vary(1.8);
                    sprout(self, turn, reach, curl);
                    if j == rings && reach > 0.066 * scale {
                        sprout(self, if turn < 0.0 { turn + 0.84 } else { turn - 0.93 }, reach * 0.62, r * sin(fi * 3.7));
                    }
                }
                outer.push(q);
            }
            inner = outer;
        }
    }

    fn staghorn(&mut self, root: [f64; 3], scale: f64, detailed: bool) {
        let col = if self.rand.next() < 0.5 { [0.87, 0.41, 0.13] } else { [0.54, 0.28, 0.65] };
        let ivory = if col[2] < 0.5 { [0.98, 0.84, 0.65] } else { [0.92, 0.73, 0.85] };
        let arms = if detailed { 14 } else { 4 };
        let close = self.fine && detailed && root[2] > 243.0;
        let wood = |t: f64| tint([col[0], col[1] * 0.81, col[2] * 1.15], 0.52 + 0.13 * t);
        #[allow(clippy::too_many_arguments)]
        let shoot = |s: &mut Self, start: [f64; 3], dir: f64, run: f64, rise: f64, radius: f64, age: f64, twist: f64, parent: f64| {
            let end = [start[0] + run * sin(dir), start[1] + rise, start[2] + run * cos(dir)];
            let mut pigment = tint(col, 1.05 - 0.32 * age);
            pigment[1] *= 0.78 + 0.19 * cos(2.7 * dir + age * 3.0);
            pigment[2] *= 1.15 + 0.42 * sin(4.4 * dir + age * 7.0);
            let pale = 0.93 - 0.65 * age;
            let tip = [0, 1, 2].map(|i| pigment[i] + (ivory[i] - pigment[i]) * pale);
            if !detailed {
                s.branch(start, end, radius, 0.61 * radius, pigment, tip, 4, Cap::Tip, None, None);
                return;
            }
            let t = 0.50 + 0.32 * age;
            let arc = run * (t + 0.31 * (1.0 - t));
            let angle = dir + twist * (1.59 - t);
            let bend = [start[0] + arc * sin(angle), start[1] + t * rise, start[2] + arc * cos(angle)];
            let width = radius * (0.76 + 0.12 * age);
            let mut shoulder: Ring = (bend, width, tint(pigment, 1.09));
            let sides = if rise > 0.31 * scale { 6 } else if close || rise > 0.216 * scale { 5 } else { 4 };
            let dome = sides == 6 || (close && hypot2(run, rise) > 0.31);
            let neck = radius * (0.37 + 0.24 * age);
            let mut turn: Option<Ring> = None;
            if close {
                shoulder.0 = [0, 1, 2].map(|i| bend[i] + 0.27 * (start[i] - bend[i]));
                shoulder.1 += 0.27 * (radius - width);
                turn = Some(([0, 1, 2].map(|i| bend[i] + 0.38 * (end[i] - bend[i])), width + 0.38 * (neck - width), [0, 1, 2].map(|i| pigment[i] + 0.31 * (tip[i] - pigment[i]))));
            }
            s.branch(start, end, radius, neck, if close { wood(parent) } else { pigment }, tip, sides, if dome { Cap::Dome } else { Cap::Tip }, Some(shoulder), turn);
            if close && rise > 0.18 * scale {
                let turn = turn.unwrap();
                let count = 3 + (rise * 6.0).floor() as usize;
                for j in 0..count {
                    let f = (j as f64 + 0.37) / count as f64;
                    let phi = dir + 2.39996 * j as f64 + 0.79 * twist;
                    // 0 = start, 1 = shoulder, 2 = turn, 3 = end
                    let (ui, vi) = if f < 0.46 { (0, 1) } else if f < 0.77 { (1, 2) } else { (2, 3) };
                    let pt = |k: usize| match k {
                        0 => start,
                        1 => shoulder.0,
                        2 => turn.0,
                        _ => end,
                    };
                    let (u, v) = (pt(ui), pt(vi));
                    let a = if f < 0.46 { 0.14 + 0.86 * f / 0.46 } else if f < 0.77 { (f - 0.46) / 0.31 } else { (f - 0.77) / 0.23 };
                    let p = [0, 1, 2].map(|k| u[k] + a * (v[k] - u[k]));
                    let r0 = match ui {
                        0 => radius,
                        1 => shoulder.1,
                        _ => turn.1,
                    };
                    let r1 = match vi {
                        3 => neck,
                        2 => turn.1,
                        _ => shoulder.1,
                    };
                    let r = r0 + a * (r1 - r0);
                    let (x, y, z) = (v[0] - u[0], v[1] - u[1], v[2] - u[2]);
                    let len = hypot3(x, y, z);
                    let span = hypot2(x, z);
                    let ux = if span != 0.0 { z / span } else { 1.0 };
                    let uz = if span != 0.0 { -x / span } else { 0.0 };
                    let ca = cos(phi);
                    let sa = sin(phi);
                    let radial = [ca * ux + sa * (y / len) * uz, sa * span / len, ca * uz - sa * (y / len) * ux];
                    let reach = r * (1.29 + 0.12 * sin(1.47 * phi));
                    let q = [
                        p[0] + reach * radial[0] + 0.58 * r * x / len,
                        p[1] + reach * radial[1] + 0.58 * r * y / len,
                        p[2] + reach * radial[2] + 0.58 * r * z / len,
                    ];
                    let rim = [0, 1, 2].map(|k| pigment[k] + (tip[k] - pigment[k]) * (0.34 + 0.6 * f));
                    s.branch(p, q, 0.42 * r, 0.27 * r, tint(pigment, 0.68), tint(rim, 1.12), 4, Cap::Cup, None, None);
                }
            }
            if rise > scale * 0.2 && cos(dir * 2.0 + twist * 5.0) > 0.59 {
                let side = angle + if twist < 0.0 { -1.16 } else { 1.16 };
                let reach = radius * (1.8 + age);
                let base = if close { let t0 = turn.unwrap().0; [0, 1, 2].map(|i| 0.5 * (shoulder.0[i] + t0[i])) } else { bend };
                let bud = [base[0] + reach * sin(side), base[1] + rise * 0.22, base[2] + reach * cos(side)];
                s.branch(base, bud, radius * 0.65, radius * 0.38, pigment, tip, 4, Cap::Tip, None, None);
            }
        };
        for arm in 0..arms {
            let armf = arm as f64;
            let mut p = root;
            let a = armf * 2.4 + self.vary(0.28);
            let length = scale * (1.0 + self.vary(0.24));
            for j in 0..4 {
                let jf = j as f64;
                let angle = a + 0.47 * sin(jf * 1.64 + armf * 2.1) + self.vary(0.17);
                let span = length * (0.33 - jf * 0.093) * (1.0 - 0.87 * armf / arms as f64);
                let q = [p[0] + span * sin(angle), p[1] + length * (0.115 + 0.029 * jf + self.vary(0.045)), p[2] + span * cos(angle)];
                let r = scale * (0.054 - jf * 0.012);
                if j == 3 {
                    let turn = cos(armf * 3.49 + a);
                    shoot(self, p, angle + turn, scale * (0.082 + 0.055 * turn), (q[1] - p[1]) * (1.0 + 0.29 * turn), r * 1.22, 0.31 + 0.23 * sin(armf * 2.17), -0.39 * turn, jf);
                } else {
                    self.branch(p, q, r, 0.78 * r, if close { wood(jf) } else { tint(col, 0.45 + jf * 0.2) }, if close { wood(jf + 1.0) } else { col }, 5, Cap::Tip, None, None);
                }
                if j < 3 {
                    let shoots = if detailed { 3 } else { 1 };
                    for k in 0..shoots {
                        let kf = k as f64;
                        let u = 0.3 + (0.63 * kf + self.rand.next() * 0.25) / shoots as f64;
                        let b = [0, 1, 2].map(|i| p[i] + u * (q[i] - p[i]));
                        let dir = angle + kf * 2.4 + self.vary(0.58);
                        let l = scale * (0.134 + self.vary(0.071));
                        let age = 0.5 + 0.48 * cos(1.71 * dir + jf * 4.5 + armf * 1.7);
                        let twist = sin(5.0 * dir - jf * 2.6 + armf);
                        let rise = l * ((if detailed { 1.58 } else { 0.91 }) + self.vary(0.48));
                        shoot(self, b, dir, l * (1.16 + 0.48 * twist), rise, scale * (0.023 + 0.008 * age), age, 0.43 * twist, jf + u);
                    }
                }
                p = q;
            }
        }
    }

    /// `inRock(x, z)`: the point is inside an outcrop above the sand.
    fn in_rock(&mut self, x: f64, z: f64) -> bool {
        for o in 0..self.outcrops.len() {
            let c = self.outcrops[o];
            if (x - c.x) * (x - c.x) + (z - c.z) * (z - c.z) > 4.0 * c.radius * c.radius {
                continue;
            }
            if let Some(top) = self.surface(o, x, z, 0.0) {
                if top > (self.height_at)(x, z) {
                    return true;
                }
            }
        }
        false
    }

    /// `grass(x, z, height)`: six double-sided blades in a sandy gap.
    fn grass(&mut self, mut x: f64, mut z: f64, height: f64) {
        let (cx, cz) = (x, z);
        let mut j = 0;
        while self.in_rock(x, z) {
            if j == 8 {
                return;
            }
            let a = 2.4 * j as f64 + x;
            let r = 0.22 + 0.13 * j as f64;
            x = cx + r * sin(a);
            z = cz + r * cos(a);
            j += 1;
        }
        for _ in 0..6 {
            let a = TAU * self.rand.next();
            let h = height * (0.8 + self.vary(0.28));
            let dx = sin(a);
            let dz = cos(a);
            let bx = x + 0.08 * dx;
            let bz = z + 0.08 * dz;
            let by = (self.height_at)(bx, bz) - 0.025;
            if self.in_rock(bx, bz) {
                continue;
            }
            let lean = 0.33 + self.vary(0.15);
            let twist = self.vary(1.25);
            let old = pow(self.rand.next(), 3.0);
            let color = [0.17 + self.vary(0.07), 0.32 + self.vary(0.11), 0.067];
            let width = h * 0.032;
            if self.in_rock(bx - dz * width, bz + dx * width) || self.in_rock(bx + dz * width, bz - dx * width) {
                continue;
            }
            for face in [-1.0f64, 1.0] {
                let start = (self.positions.len() / 3) as u32;
                for j in 0..=5u32 {
                    let t = j as f64 / 5.0;
                    let bend = lean * t * t * h;
                    let w = face * width * (1.0 - 0.76 * pow(t, 3.0));
                    let wx = w * cos(a + t * twist);
                    let wz = w * sin(a + t * twist);
                    let mut c = tint(color, 0.18 + 0.9 * t);
                    c[0] += 0.24 * old * pow(t, 3.0);
                    c[1] *= 1.0 - 0.32 * old * pow(t, 3.0);
                    if j > 0 {
                        c[0] = -c[0];
                    }
                    let px = bx + dx * bend + 0.24 * t * h + 0.08 * h * sin(5.0 * t);
                    let pz = bz + dz * bend;
                    if j == 5 {
                        let tip = self.vertex(px, by + h, pz, c, false);
                        self.indices.extend([tip - 2, tip - 1, tip]);
                        break;
                    }
                    self.vertex(px - wx, by + t * h, pz + wz, tint(c, 1.0 + face * 0.12), false);
                    self.vertex(px + wx, by + t * h, pz - wz, tint(c, 1.0 - face * 0.12), false);
                    if j > 0 {
                        let k = start + 2 * (j - 1);
                        self.indices.extend([k, k + 1, k + 3, k, k + 3, k + 2]);
                    }
                }
            }
        }
    }
}

// uw4-live: the live build's `extendReef()` (reef garden + reef rock).
#[path = "reef_garden.rs"]
mod garden;

/// `buildReef(heightAt, { fine = true })`: the fringing reef mesh.
pub fn build_reef(height_at: HeightAt, fine: bool) -> ReefMesh {
    build_reef_for(height_at, fine, crate::build::Build::Src).0
}

/// uw4-live: `buildReef` of either build. `Live` also returns `reef.garden`
/// (built after the reef's own arrays are frozen, when `fine`).
pub fn build_reef_for(height_at: HeightAt, fine: bool, build: crate::build::Build) -> (ReefMesh, Option<ReefMesh>) {
    let mut s = Reef {
        height_at,
        fine,
        rand: Lcg::new(0xdace),
        positions: Vec::new(),
        colors: Vec::new(),
        indices: Vec::new(),
        limestone: Vec::new(),
        outcrops: Vec::new(),
        meadow: Vec::new(),
    };
    let patches = [
        (-2.5, 245.4, 1.22, Grow::SeaFan), (2.9, 244.1, 1.44, Grow::Staghorn),
        (-4.1, 239.8, 1.9, Grow::Staghorn), (4.4, 237.0, 1.78, Grow::SeaFan),
        (-1.2, 232.4, 1.5, Grow::Staghorn), (8.0, 241.8, 2.1, Grow::SeaFan),
        (-8.5, 234.8, 2.25, Grow::SeaFan), (6.8, 229.2, 2.25, Grow::Staghorn),
        (-12.2, 244.2, 1.9, Grow::Staghorn), (15.5, 236.0, 1.9, Grow::SeaFan),
        (-4.5, 224.0, 1.85, Grow::SeaFan), (2.4, 257.4, 1.5, Grow::SeaFan),
    ];
    for (x, z, scale, grow) in patches {
        let y = height_at(x, z);
        if y > -2.0 * scale - 0.5 {
            continue;
        }
        let detailed = hypot2(x, z - 250.0) < 12.0 && z < 250.0;
        let h = (if detailed { 1.13 } else { f64::INFINITY }).min(scale * (0.87 + s.vary(0.24)));
        let stone = [0.35 + s.vary(0.07), 0.29 + s.vary(0.075), 0.21 + s.vary(0.05)];
        let surface = s.outcrop(x, y, z, scale, h, stone, if detailed { 54 } else { 16 }, if detailed { 23 } else { 10 });
        // `null - x` is `-x` in JS.
        let top = s.surface(surface, x, z, scale * 0.43).unwrap_or(0.0);
        let root = [x, top - h * 0.045, z];
        match grow {
            Grow::SeaFan => s.sea_fan(root, scale * 0.93, detailed),
            Grow::Staghorn => s.staghorn(root, scale * 0.93, detailed),
        }
        let side = if x < 0.0 { 1.0 } else { -1.0 };
        let lip = if s.rand.next() < 0.5 { [0.63, 0.27, 0.10] } else { [0.23, 0.46, 0.29] };
        let plates = if detailed { 3 } else if s.rand.next() < 0.28 { 1 } else { 0 };
        for j in 0..plates {
            let jf = j as f64;
            let angle = side * (0.54 + 0.38 * jf + s.vary(0.13));
            let offset = scale * (0.68 + 0.065 * jf);
            let px = x + sin(angle) * offset;
            let pz = z + 0.8 * cos(angle) * offset;
            let r = scale * (0.39 + s.vary(0.05) - jf * 0.067);
            if let Some(py) = s.surface(surface, px, pz, r) {
                let c = tint(lip, 1.0 + s.vary(0.25));
                s.colony(px, py + r * 0.12, pz, r, r, c, ProfileKind::Table, if detailed { 30 } else { 16 }, 0.0);
            }
        }
        if detailed {
            for j in 0..12usize {
                let a = TAU * s.rand.next();
                let d = 0.15 + s.rand.next() * 0.74;
                let size = (0.09 + s.vary(0.062)) * scale;
                let px = x + d * scale * sin(a);
                let pz = z + 0.76 * d * scale * cos(a);
                let Some(py) = s.surface(surface, px, pz, size * 1.9) else { continue };
                let tissue = tint(if j % 3 != 0 { lip } else { [0.58, 0.16, 0.085] }, 1.07 + s.vary(0.39));
                let start = [px, py - size * 0.12, pz];
                let fingers = 5 + (j % 4);
                for i in 0..fingers {
                    let b = 2.4 * i as f64;
                    let r = size * (0.7 + s.vary(0.27));
                    let end = [px + cos(b) * r, py + size * 1.15 - r * 0.4, pz + sin(b) * r];
                    s.branch(start, end, size * 0.29, size * 0.16, tint(tissue, 0.43), tint(tissue, 1.17), 4, Cap::Tip, None, None);
                    let bud = [end[0] + s.vary(0.25 * size), end[1] + size * (0.36 + s.vary(0.2)), end[2] + s.vary(0.25 * size)];
                    s.branch(end, bud, size * 0.155, size * 0.13, tissue, tint(tissue, 1.83), 3, Cap::Tip, None, None);
                }
            }
        }
        for j in 0..(if detailed { 9 } else { 4 }) {
            let jf = j as f64;
            let a = jf * 2.4 + s.vary(0.6);
            let d = (1.08 + s.vary(0.25) + 0.085 * jf) * scale;
            let px = x + d * sin(a);
            let pz = z + d * cos(a);
            let py = height_at(px, pz);
            let r = scale * (0.53 + s.vary(0.13) - jf * 0.042);
            let height = r * (0.71 + s.vary(0.31));
            let close = detailed && j < 5;
            let c = tint(stone, 1.0 + s.vary(0.34));
            let top = s.outcrop(px, py, pz, r, height, c, if close { 22 } else { 9 }, if close { 11 } else { 6 });
            if j == 1 {
                let count = if detailed { 5 } else { 3 };
                let offset = TAU * s.rand.next();
                let tube = if s.rand.next() < 0.64 { [0.85, 0.31, 0.045] } else { [0.56, 0.092, 0.078] };
                for i in 0..count {
                    let a = offset + TAU * i as f64 / count as f64 + s.vary(0.16);
                    let d = r * (0.31 + s.vary(0.065));
                    let sx = px + d * sin(a);
                    let sz = pz + d * cos(a);
                    if let Some(sy) = s.surface(top, sx, sz, r * 0.29) {
                        let radius = r * (0.135 + s.vary(0.031));
                        let height = r * (0.75 + s.vary(0.27));
                        let c = tint(tube, 1.0 + s.vary(0.17));
                        s.colony(sx, sy, sz, radius, height, c, ProfileKind::Sponge, if detailed { 15 } else { 9 }, a);
                    }
                }
            }
            if j >= 4 {
                let h = 0.68 + s.vary(0.24);
                s.meadow.push([px + 0.2, pz + 0.24, h]);
            }
        }
    }
    let meadow = std::mem::take(&mut s.meadow);
    for [x, z, h] in meadow {
        s.grass(x, z, h);
    }
    for i in 0..16 {
        let side = if i % 2 == 1 { 1.0 } else { -1.0 };
        let x = side * (1.24 + s.vary(0.85));
        let z = 245.7 + s.vary(0.8);
        let h = 0.84 + s.vary(0.21);
        s.grass(x, z, h);
    }

    let mut normals: Vec<f64> = compute_vertex_normals(&s.positions, &s.indices, false).into_iter().map(f64::from).collect();
    let crease = cos(80.0 * PI / 180.0);
    let (positions, colors, indices) = (&mut s.positions, &mut s.colors, &mut s.indices);
    for &(start, end) in &s.limestone {
        for i in (start..end).step_by(3) {
            let a = 3 * indices[i] as usize;
            let b = 3 * indices[i + 1] as usize;
            let c = 3 * indices[i + 2] as usize;
            let abx = positions[b] - positions[a];
            let aby = positions[b + 1] - positions[a + 1];
            let abz = positions[b + 2] - positions[a + 2];
            let acx = positions[c] - positions[a];
            let acy = positions[c + 1] - positions[a + 1];
            let acz = positions[c + 2] - positions[a + 2];
            let nx = aby * acz - abz * acy;
            let ny = abz * acx - abx * acz;
            let nz = abx * acy - aby * acx;
            let length = (nx * nx + ny * ny + nz * nz).sqrt();
            for k in i..i + 3 {
                let v = indices[k] as usize * 3;
                if normals[v] * nx + normals[v + 1] * ny + normals[v + 2] * nz >= crease * length {
                    continue;
                }
                indices[k] = (positions.len() / 3) as u32;
                positions.extend([positions[v], positions[v + 1], positions[v + 2]]);
                colors.extend([colors[v], colors[v + 1], colors[v + 2]]);
                normals.extend([nx / length, ny / length, nz / length]);
            }
        }
    }
    let reef = ReefMesh {
        positions: s.positions.iter().map(|&v| v as f32).collect(),
        indices: s.indices.clone(),
        colors: s.colors.iter().map(|&v| v as f32).collect(),
        normals: normals.iter().map(|&v| v as f32).collect(),
    };
    let garden = (build.is_live() && fine).then(|| garden::extend_reef(&mut s));
    (reef, garden)
}
