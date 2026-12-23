// SPDX-License-Identifier: MPL-2.0
//! The ground of San Francisco from the USGS 1 m lidar survey (public domain; see
//! `data/make_ground.py`), grown by TerrainForge in the parks, and the streets the survey shows.
//!
//! Frame: x along the east-west streets of the Western Addition towards the east, z along the
//! north-south streets towards the south, y up, metres. The origin is the middle of Alamo Square.

use bevy_math::{DVec3, Vec2};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};
use foreplay_terrain::HeightField;
use foreplay_terrain::landform::{MapConfig, MapPlace};

use crate::house::Scene;
use crate::mat;

/// First sample of `ground.png` and the size of a cell.
pub const X0: f64 = -2899.0;
pub const Z0: f64 = -699.0;
pub const CELL: f64 = 2.0;
/// The right of way of a street of the Western Addition: 68.75 ft, kerb to kerb 39 ft.
pub const STREET: f64 = 68.75 * 0.3048;
pub const ROADWAY: f64 = 39.0 * 0.3048;

pub struct Ground {
    pub w: usize,
    pub h: usize,
    /// Heights of the survey, row by row along z.
    pub survey: Vec<f32>,
    /// Heights after TerrainForge, the same grid.
    pub height: Vec<f32>,
    pub albedo: Vec<[f32; 3]>,
    pub streets: Vec<Street>,
    /// Golden Gate Park's drives (data/drives.txt).
    pub drives: Vec<Drive>,
}

/// A street centre line: along z (`ns`) at `x = at` from `a` to `b`, or along x at `z = at`.
#[derive(Clone, Copy, Debug)]
pub struct Street {
    pub ns: bool,
    pub at: f64,
    pub a: f64,
    pub b: f64,
}

impl Street {
    /// Point on the street line at `t` along it.
    pub fn point(&self, t: f64) -> (f64, f64) {
        if self.ns { (self.at, t) } else { (t, self.at) }
    }
}

impl Ground {
    fn sample(&self, v: &[f32], x: f64, z: f64) -> f64 {
        let fx = ((x - X0) / CELL).clamp(0.0, (self.w - 1) as f64 - 1e-6);
        let fz = ((z - Z0) / CELL).clamp(0.0, (self.h - 1) as f64 - 1e-6);
        let (i, j) = (fx as usize, fz as usize);
        let (u, t) = (fx - i as f64, fz - j as f64);
        let g = |a: usize, b: usize| f64::from(v[b * self.w + a]);
        let top = g(i, j) + (g(i + 1, j) - g(i, j)) * u;
        let bot = g(i, j + 1) + (g(i + 1, j + 1) - g(i, j + 1)) * u;
        top + (bot - top) * t
    }
    /// Height of the drawn ground.
    pub fn at(&self, x: f64, z: f64) -> f64 {
        self.sample(&self.height, x, z)
    }
    /// Height of the surveyed ground (streets and sidewalks lie on it).
    pub fn survey_at(&self, x: f64, z: f64) -> f64 {
        self.sample(&self.survey, x, z)
    }
    pub fn extent(&self) -> (f64, f64, f64, f64) {
        (X0, X0 + CELL * (self.w - 1) as f64, Z0, Z0 + CELL * (self.h - 1) as f64)
    }
    /// Is there a street line within `d` of the point, and which.
    pub fn street_near(&self, x: f64, z: f64, d: f64) -> Option<&Street> {
        self.streets.iter().find(|s| {
            let (u, v) = if s.ns { (z, x) } else { (x, z) };
            (v - s.at).abs() <= d && u >= s.a - d && u <= s.b + d
        })
    }
}

/// A drive through the park: its centre line and half its paved width.
#[derive(Clone, Debug)]
pub struct Drive {
    pub name: String,
    pub half: f64,
    pub pts: Vec<(f64, f64)>,
}

fn read_drives(path: &str) -> Result<Vec<Drive>, Box<dyn std::error::Error>> {
    let mut out: Vec<Drive> = Vec::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f.as_slice() {
            [] => {}
            [c, ..] if c.starts_with('#') => {}
            ["drive", name, half] => out.push(Drive { name: name.to_string(), half: half.parse()?, pts: Vec::new() }),
            [x, z] => out.last_mut().ok_or("drives.txt: a point before any drive")?.pts.push((x.parse()?, z.parse()?)),
            _ => return Err(format!("drives.txt: cannot read {line:?}").into()),
        }
    }
    Ok(out)
}

/// Where TerrainForge may shape the ground: the parks. 0 = the survey as it is, 1 = grown.
pub fn wild(x: f64, z: f64) -> f64 {
    let ease = |a: f64, b: f64, v: f64| {
        let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // Golden Gate Park west of Stanyan, south of Fulton
    let park = ease(-1790.0, -1830.0, x) * ease(-95.0, -70.0, z);
    // Buena Vista Park
    let bv = {
        let (dx, dz) = ((x + 690.0) / 250.0, (z - 730.0) / 200.0);
        ease(1.0, 0.8, (dx * dx + dz * dz).sqrt())
    };
    park.max(bv) * 0.6
}

pub fn load() -> Result<Ground, Box<dyn std::error::Error>> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/san_francisco/data");
    let img = image::open(format!("{dir}/ground.png"))?.into_luma16();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let survey: Vec<f32> = img.pixels().map(|p| f32::from(p.0[0]) / 300.0 - 10.0).collect();
    let mut streets = Vec::new();
    for line in std::fs::read_to_string(format!("{dir}/streets.txt"))?.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() == 4 && (f[0] == "ns" || f[0] == "ew") {
            streets.push(Street { ns: f[0] == "ns", at: f[1].parse()?, a: f[2].parse()?, b: f[3].parse()? });
        }
    }
    // TerrainForge grows the parks: rock, gullies, trails and the colour of the ground
    let low = Vec2::new(X0 as f32, Z0 as f32);
    let mut field = HeightField::new(w as u32, h as u32, low, CELL as f32)?;
    field.data.clone_from(&survey);
    let config = MapConfig {
        seed: 1906,
        size_m: (CELL * w as f64) as f32,
        cells: w as u32,
        origin: low,
        roads: 0,
        plants: 1.0,
        ..MapConfig::new(MapPlace::Highland)
    };
    let t = std::time::Instant::now();
    let map = config.grow_on(&field)?;
    println!("ground: {w} x {h} cells of {CELL} m from the survey, grown in {:.1} s", t.elapsed().as_secs_f32());
    let grown = &map.height_field().data;
    let drives = read_drives(&format!("{dir}/drives.txt"))?;
    let mut height = survey.clone();
    for j in 0..h {
        for i in 0..w {
            let k = j * w + i;
            let (x, z) = (X0 + CELL * i as f64, Z0 + CELL * j as f64);
            let mut a = wild(x, z);
            // the drives and the Grove's dell keep the surveyed ground exactly
            if a > 0.0 {
                let gap = crate::park::drive_gap(&drives, x, z);
                a *= ((gap - 2.0) / 12.0).clamp(0.0, 1.0);
                if x > crate::park::DELL.0 - 30.0 && x < crate::park::DELL.1 + 30.0 && z > 280.0 && z < 440.0 {
                    a = 0.0;
                }
            }
            let a = a as f32;
            height[k] = survey[k] + (grown[k] - survey[k]) * a;
        }
    }
    let albedo = map.ground.albedo.iter().map(|c| [c.x, c.y, c.z]).collect();
    Ok(Ground { w, h, survey, height, albedo, streets, drives })
}

fn instance(scene: &mut Scene, proto: u32, a: f32) {
    let row = |v: [f32; 4]| v;
    scene.instances.push(ScatterInstance {
        m: [row([1.0, 0.0, 0.0, 0.0]), row([0.0, 1.0, 0.0, 0.0]), row([0.0, 0.0, 1.0, 0.0])],
        proto,
        seed: proto.wrapping_mul(2_654_435_761),
        a,
        sat: 0.0,
    });
}

/// The ground in tiles, each with coarse levels for far away. Inside the city the ground is
/// marked as lawn and yard (a = 0) or park (a = 1) for the shader.
pub fn draw(scene: &mut Scene, g: &Ground) {
    let tile = 64usize;
    let pos = |i: usize, j: usize| [(X0 + CELL * i as f64) as f32, g.height[j * g.w + i], (Z0 + CELL * j as f64) as f32];
    let normal = |i: usize, j: usize| {
        let h = |a: usize, b: usize| g.height[b.min(g.h - 1) * g.w + a.min(g.w - 1)];
        let dx = h(i + 1, j) - h(i.saturating_sub(1), j);
        let dz = h(i, j + 1) - h(i, j.saturating_sub(1));
        bevy_math::Vec3::new(-dx, 2.0 * CELL as f32 * if i == 0 || i + 1 == g.w { 0.5 } else { 1.0 }, -dz).normalize().to_array()
    };
    let mesh = |i0: usize, j0: usize, step: usize| {
        let (i1, j1) = ((i0 + tile).min(g.w - 1), (j0 + tile).min(g.h - 1));
        let (nx, nz) = ((i1 - i0) / step + 1, (j1 - j0) / step + 1);
        let mut l = ScatterLod::default();
        for b in 0..nz {
            for a in 0..nx {
                let (i, j) = ((i0 + a * step).min(i1), (j0 + b * step).min(j1));
                let c = g.albedo[j * g.w + i];
                let p = pos(i, j);
                let (x, z) = (f64::from(p[0]), f64::from(p[2]));
                let park = wild(x, z) > 0.3;
                // the Grove's floor: redwood litter and fern
                let dell = x > crate::park::DELL.0 - 10.0 && x < crate::park::DELL.1 + 10.0 && z > 312.0 && z < 410.0;
                let mark = if dell { 6.0 } else if park { 2.0 } else { 0.0 };
                l.vertices.push(ScatterVertex { pos: p, normal: normal(i, j), uv: [c[0], c[1]], aux: c[2] + mark });
            }
        }
        for b in 0..nz - 1 {
            for a in 0..nx - 1 {
                let q = [(b * nx + a) as u32, (b * nx + a + 1) as u32, ((b + 1) * nx + a + 1) as u32, ((b + 1) * nx + a) as u32];
                l.indices.extend([q[0], q[2], q[1], q[0], q[3], q[2]]);
            }
        }
        l
    };
    let mut j0 = 0;
    while j0 < g.h - 1 {
        let mut i0 = 0;
        while i0 < g.w - 1 {
            let mut fine = mesh(i0, j0, 1);
            fine.min_px = 900.0;
            let mut mid = mesh(i0, j0, 2);
            mid.min_px = 250.0;
            let coarse = mesh(i0, j0, 8);
            scene.protos.push(ScatterPrototype { lods: vec![fine, mid, coarse], material: mat::GROUND, two_sided: false });
            let p = scene.protos.len() as u32 - 1;
            instance(scene, p, 0.0);
            i0 += tile;
        }
        j0 += tile;
    }
}

/// A strip along a street, `from` to `to` across it (signed, from the centre line), `lift` above
/// the survey, in pieces of about `piece` metres. Returns the mesh in world space.
fn strip(g: &Ground, s: &Street, a: f64, b: f64, from: f64, to: f64, lift: f64, side: Option<f64>) -> ScatterLod {
    let mut l = ScatterLod::default();
    let n = ((b - a) / 2.0).ceil().max(1.0) as usize;
    // across the roadway closely enough to follow its crown, which the ground's cells also do
    let across = ((to - from).abs() / 1.5).ceil().max(2.0) as usize;
    let at = |t: f64, c: f64| {
        let (x, z) = if s.ns { (s.at + c, t) } else { (t, s.at + c) };
        (x, z)
    };
    for k in 0..=n {
        let t = a + (b - a) * k as f64 / n as f64;
        for q in 0..=across {
            let c = from + (to - from) * q as f64 / across as f64;
            let (x, z) = at(t, c);
            let y = g.survey_at(x, z) + lift;
            let up = DVec3::new(-(g.survey_at(x + 0.5, z) - g.survey_at(x - 0.5, z)), 1.0, -(g.survey_at(x, z + 0.5) - g.survey_at(x, z - 0.5))).normalize();
            l.vertices.push(ScatterVertex { pos: [x as f32, y as f32, z as f32], normal: up.as_vec3().to_array(), uv: [t as f32, c as f32], aux: 0.0 });
        }
    }
    let w = across + 1;
    for k in 0..n {
        for q in 0..across {
            let i = (k * w + q) as u32;
            let quad = [i, i + 1, i + w as u32 + 1, i + w as u32];
            l.indices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
        }
    }
    // kerb face down to the roadway
    if let Some(edge) = side {
        let base = l.vertices.len() as u32;
        let out = if s.ns { DVec3::new(-edge.signum(), 0.0, 0.0) } else { DVec3::new(0.0, 0.0, -edge.signum()) };
        for k in 0..=n {
            let t = a + (b - a) * k as f64 / n as f64;
            let (x, z) = at(t, edge);
            let y = g.survey_at(x, z);
            for dy in [lift, 0.0] {
                l.vertices.push(ScatterVertex { pos: [x as f32, (y + dy) as f32, z as f32], normal: out.as_vec3().to_array(), uv: [t as f32, dy as f32], aux: 1.0 });
            }
        }
        for k in 0..n as u32 {
            let i = base + 2 * k;
            l.indices.extend([i, i + 1, i + 3, i, i + 3, i + 2]);
        }
    }
    // keep triangles facing up (winding depends on the direction of the strip)
    for t in l.indices.chunks_exact_mut(3) {
        let p = |i: u32| DVec3::from(l.vertices[i as usize].pos.map(f64::from));
        let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        let want = DVec3::from(l.vertices[t[0] as usize].normal.map(f64::from));
        if n.dot(want) < 0.0 {
            t.swap(1, 2);
        }
    }
    l
}

/// Roadways, kerbs and sidewalks of every street, cut in pieces of a block or so.
pub fn streets(scene: &mut Scene, g: &Ground) {
    let half = ROADWAY * 0.5;
    let walk = STREET * 0.5;
    for s in &g.streets {
        // extend each end across the crossing street, so crossings are paved
        let (a, b) = (s.a - walk, s.b + walk);
        let n = ((b - a) / 110.0).ceil().max(1.0) as usize;
        for k in 0..n {
            let (u, v) = (a + (b - a) * k as f64 / n as f64, a + (b - a) * (k + 1) as f64 / n as f64);
            let road = strip(g, s, u, v, -half, half, 0.03, None);
            let mut lod = road.clone();
            lod.min_px = 0.0;
            scene.protos.push(ScatterPrototype { lods: vec![lod], material: mat::ASPHALT, two_sided: false });
            let p = scene.protos.len() as u32 - 1;
            instance(scene, p, s.at as f32);
            for side in [-1.0, 1.0] {
                // sidewalks stop short of the crossing; the crossing roadway runs through
                let (su, sv) = (u.max(s.a + walk), v.min(s.b - walk));
                if sv - su < 1.0 {
                    continue;
                }
                let m = strip(g, s, su, sv, side * half, side * walk, 0.16, Some(side * half));
                scene.protos.push(ScatterPrototype { lods: vec![m], material: mat::SIDEWALK, two_sided: false });
                let p = scene.protos.len() as u32 - 1;
                instance(scene, p, 0.0);
            }
        }
    }
}
