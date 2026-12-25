// SPDX-License-Identifier: MPL-2.0
//! The kinds this crate puts on the shelf: Foreplay's builders behind one interface.

use bevy_math::Vec3;
use foreplay_bouquet::{Ask, Card, Family, Grown, Habits, Kind, Lod, Setting, Settings, Shelf, Vertex};

mod animals;
pub mod areas;
mod buildings;
mod land;
#[cfg(feature = "render")]
pub(crate) mod turf;
mod ways;

/// Everything that can be placed.
#[must_use]
pub fn shelf() -> Shelf {
    let mut s = Shelf::default();
    land::put(&mut s);
    areas::put(&mut s);
    ways::put(&mut s);
    buildings::put(&mut s);
    animals::put(&mut s);
    foreplay_quarry::kinds::stock(&mut s);
    foreplay_reef::kinds::stock(&mut s);
    foreplay_riviera::kinds::stock(&mut s);
    for k in foreplay_flora::garden::kinds().into_iter().chain(foreplay_seaflora::kinds::kinds()) {
        s.add_shared(k);
    }
    s
}

type Growing = dyn Fn(&Ask<'_>, &[Setting]) -> Result<Grown, String> + Send + Sync;
type Living = dyn Fn(&Settings, &[Setting]) -> Habits + Send + Sync;

/// A kind made of its parts.
struct Stock {
    card: Card,
    settings: Vec<Setting>,
    habits: Box<Living>,
    grow: Box<Growing>,
}

impl Kind for Stock {
    fn card(&self) -> &Card {
        &self.card
    }
    fn settings(&self) -> &[Setting] {
        &self.settings
    }
    fn habits(&self, settings: &Settings) -> Habits {
        (self.habits)(settings, &self.settings)
    }
    fn grow(&self, ask: &Ask<'_>) -> Result<Grown, String> {
        (self.grow)(ask, &self.settings)
    }
}

fn card(id: impl Into<String>, name: impl Into<String>, family: Family, words: impl Into<String>) -> Card {
    Card { id: id.into(), name: name.into(), family, words: words.into() }
}

/// A corner that carries its own linear colour.
fn painted(pos: Vec3, normal: Vec3, c: [f32; 3]) -> Vertex {
    Vertex { pos: pos.into(), normal: normal.into(), uv: [c[0], c[1]], aux: c[2] }
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

fn shade(c: [f32; 3], k: f32) -> [f32; 3] {
    c.map(|x| x * k)
}

/// Evenly spread numbers from 0 to 1 that depend on nothing but `i` and `seed`.
pub(crate) fn chance(i: u32, seed: u64) -> f32 {
    let mut h = u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 31)) >> 40) as f32 / 16_777_216.0
}

/// Puts corners that lie close together into one. `cell` is how close, in metres. With `apart`,
/// corners of different colours stay apart: a white window frame does not run into a red wall.
fn thin(l: &Lod, cell: f32, apart: bool) -> Lod {
    let mut at = std::collections::HashMap::new();
    let mut out = Lod::default();
    let mut to = Vec::with_capacity(l.vertices.len());
    let mut count: Vec<f32> = Vec::new();
    for v in &l.vertices {
        let n = Vec3::from(v.normal);
        let a = n.abs();
        let side = if a.x > a.y && a.x > a.z { 0 } else if a.y > a.z { 2 } else { 4 } + i32::from(n[a.max_position()] < 0.0);
        let q = v.pos.map(|x| (x / cell).round() as i32);
        let own = if apart { [v.uv[0], v.uv[1], v.aux].map(|c| (c * 24.0) as u8) } else { [0; 3] };
        let i = *at.entry((q, side, own)).or_insert_with(|| {
            out.vertices.push(Vertex::default());
            count.push(0.0);
            count.len() - 1
        });
        let o = &mut out.vertices[i];
        for k in 0..3 {
            o.pos[k] += v.pos[k];
            o.normal[k] += v.normal[k];
        }
        o.uv[0] += v.uv[0];
        o.uv[1] += v.uv[1];
        o.aux += v.aux;
        count[i] += 1.0;
        to.push(i as u32);
    }
    for (v, n) in out.vertices.iter_mut().zip(&count) {
        v.pos = v.pos.map(|x| x / n);
        v.uv = v.uv.map(|x| x / n);
        v.aux /= n;
        v.normal = Vec3::from(v.normal).normalize_or(Vec3::Y).into();
    }
    for t in l.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| to[i as usize]);
        if a != b && b != c && a != c {
            out.indices.extend([a, b, c]);
        }
    }
    out
}

/// The mesh and ever coarser ones, each about a quarter of the last. See [`thin`].
fn levels(finest: Lod, cell: f32, count: usize, apart: bool) -> Vec<Lod> {
    let mut out = vec![finest];
    for k in 1..count {
        let next = thin(&out[0], cell * 2.2f32.powi(k as i32 - 1), apart);
        if next.indices.is_empty() {
            break;
        }
        out.push(next);
    }
    out
}

/// A round bar from point to point, a little uneven as wood is, with closed ends.
fn bar(out: &mut Lod, line: &[(Vec3, f32)], sides: u32, seed: u64, colour: impl Fn(f32, f32) -> [f32; 3]) {
    let first = out.vertices.len() as u32;
    let n = line.len();
    for (j, (p, r)) in line.iter().enumerate() {
        let way = (line[(j + 1).min(n - 1)].0 - line[j.saturating_sub(1)].0).normalize_or(Vec3::Y);
        let (a, b) = way.any_orthonormal_pair();
        for i in 0..=sides {
            let t = (i % sides) as f32 / sides as f32;
            let out_way = a * (t * std::f32::consts::TAU).cos() + b * (t * std::f32::consts::TAU).sin();
            let k = 0.86 + 0.28 * chance(i % sides + 31 * (j as u32 / 2), seed);
            out.vertices.push(painted(*p + out_way * *r * k, out_way, colour(t, j as f32 / (n - 1) as f32)));
        }
    }
    let row = sides + 1;
    for j in 0..n as u32 - 1 {
        for i in 0..sides {
            let q = first + j * row + i;
            out.indices.extend([q, q + 1, q + row, q + 1, q + row + 1, q + row]);
        }
    }
    for (j, s) in [(0, -1.0f32), (n - 1, 1.0)] {
        let (p, _) = line[j];
        let way = (line[n - 1].0 - line[0].0).normalize_or(Vec3::Y) * s;
        let mid = out.vertices.len() as u32;
        let c = mix(colour(0.0, 0.5), [0.36, 0.27, 0.17], 0.35);
        out.vertices.push(painted(p, way, c));
        for i in 0..=sides {
            let v = out.vertices[(first + j as u32 * row + i) as usize];
            out.vertices.push(painted(v.pos.into(), way, c));
        }
        for i in 1..=sides {
            out.indices.extend(if s > 0.0 { [mid, mid + i, mid + i + 1] } else { [mid, mid + i + 1, mid + i] });
        }
    }
}
