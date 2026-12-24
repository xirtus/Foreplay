// SPDX-License-Identifier: MPL-2.0
//! Everything the game needs of a level as plain tables, and a file to keep them in: building the
//! level and measuring its light takes minutes, reading the file a moment.

use crate::bake::{Light, Probe, cube_way};
use crate::cook::{Cooked, Corner, Group, Piece, Shape};
use crate::level::{Level, Place, Which};
use crate::walk::{Column, Ground, GroundRow};
use bevy_math::{DVec3, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::Path;

/// Raise when anything about how a level is made changes.
const VERSION: u32 = 1;
/// Sizes a mirror picture is kept in, each half the one before and blurrier.
pub const LEVELS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VolumeRow {
    /// From the world, or the car, to steps of the grid.
    pub m: [[f32; 4]; 3],
    pub count: [u32; 3],
    pub start: u32,
    pub step: f32,
    /// Steps after which the light repeats along x, from `from` on; 0 if it does not.
    pub round: f32,
    pub from: f32,
    pub pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MirrorRow {
    pub m: [[f32; 4]; 3],
    pub at: [f32; 4],
    pub lo: [f32; 4],
    pub hi: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Stretch {
    pub from: f32,
    pub volume: u32,
    pub mirror: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Pack {
    pub corners: Vec<Corner>,
    pub index: Vec<u32>,
    pub shapes: Vec<Shape>,
    pub runs: Vec<[u32; 2]>,
    pub coats: Vec<[f32; 4]>,
    pub pieces: Vec<Piece>,
    pub groups: Vec<Group>,
    pub moving: Vec<[u32; 2]>,
    pub volumes: Vec<VolumeRow>,
    pub mirrors: Vec<MirrorRow>,
    pub probes: Vec<Probe>,
    /// Mirror pictures packed for the card: all of the first size, then all of the second...
    pub cubes: Vec<u32>,
    pub side: Vec<u32>,
    /// Middles of the houses' fronts, the first unused.
    pub middles: Vec<[f32; 4]>,
    pub bore: Vec<Stretch>,
    pub grounds: Vec<GroundRow>,
    pub columns: Vec<Column>,
    pub spans: Vec<[f32; 2]>,
}

/// Rows of the way from the world into a place, in steps of `step`.
fn into_rows(p: &Place, step: DVec3) -> [[f32; 4]; 3] {
    let back = p.turn.transpose();
    let o = back * p.at;
    [0, 1, 2].map(|r| {
        let k = 1.0 / step[r];
        [(back.x_axis[r] * k) as f32, (back.y_axis[r] * k) as f32, (back.z_axis[r] * k) as f32, (-o[r] * k) as f32]
    })
}

/// Three colours with one exponent.
fn shared(c: Vec3) -> u32 {
    let c = c.clamp(Vec3::ZERO, Vec3::splat(65408.0));
    let top = c.max_element().max(1e-9);
    let mut e = (top.log2().floor() as i32).max(-16) + 16;
    let mut k = f32::exp2((e - 24) as f32);
    if (top / k + 0.5).floor() >= 512.0 {
        k *= 2.0;
        e += 1;
    }
    let q = (c / k + 0.5).floor().as_uvec3();
    q.x | q.y << 9 | q.z << 18 | (e as u32) << 27
}

/// The pictures blurred ever more, for ever rougher surfaces.
fn blur(light: &Light, count: usize) -> Vec<u32> {
    let side = light.side as usize;
    let face = |level: usize| side >> level;
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); LEVELS as usize];
    for i in 0..count {
        let mut now: Vec<Vec3> = light.mirrors[i * side * side * 6..(i + 1) * side * side * 6].iter().map(|c| Vec3::from(*c)).collect();
        for (k, out) in out.iter_mut().enumerate() {
            let n = face(k).max(1);
            if k > 0 {
                let m = face(k - 1);
                let half: Vec<Vec3> = (0..n * n * 6).map(|q| {
                    let (f, y, x) = (q / n / n, q / n % n, q % n);
                    let at = |a: usize, b: usize| now[(f * m + (2 * y + b).min(m - 1)) * m + (2 * x + a).min(m - 1)];
                    (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) * 0.25
                }).collect();
                let rough = (k as f32 / (LEVELS - 1) as f32 / 1.15).powi(2);
                // what the level before has blurred already
                let before = ((k - 1) as f32 / (LEVELS - 1) as f32 / 1.15).powi(2);
                let a = (rough.powi(4) - before.powi(4)).max(1e-6).sqrt();
                now = (0..n * n * 6).into_par_iter().map(|q| {
                    let w = cube_way(q / n / n, ((q % n) as f32 + 0.5) / n as f32, ((q / n % n) as f32 + 0.5) / n as f32);
                    let (t, b) = w.any_orthonormal_pair();
                    let mut sum = Vec3::ZERO;
                    let mut all = 0.0;
                    for j in 0..48 {
                        let (u, turn) = ((j as f32 + 0.5) / 48.0, j as f32 * 2.399_963);
                        let c = ((1.0 - u) / (1.0 + (a * a - 1.0) * u)).sqrt();
                        let s = (1.0 - c * c).max(0.0).sqrt();
                        let h = t * (s * turn.cos()) + b * (s * turn.sin()) + w * c;
                        let l = h * (2.0 * w.dot(h)) - w;
                        let k = l.dot(w);
                        if k > 0.0 {
                            sum += half[cube_point(l, n)] * k;
                            all += k;
                        }
                    }
                    sum / all.max(1e-6)
                }).collect();
            }
            out.extend(now.iter().map(|c| shared(*c)));
        }
    }
    out.concat()
}

fn cube_point(d: Vec3, n: usize) -> usize {
    let a = d.abs();
    let (f, u, v, m) = if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 { (0, -d.z, -d.y, a.x) } else { (1, d.z, -d.y, a.x) }
    } else if a.y >= a.z {
        if d.y > 0.0 { (2, d.x, d.z, a.y) } else { (3, d.x, -d.z, a.y) }
    } else if d.z > 0.0 { (4, d.x, -d.y, a.z) } else { (5, -d.x, -d.y, a.z) };
    let at = |q: f32| (((q / m * 0.5 + 0.5) * n as f32) as usize).min(n - 1);
    (f * n + at(v)) * n + at(u)
}

impl Pack {
    #[must_use]
    pub fn new(level: &Level, light: Light) -> Self {
        let c = Cooked::new(level);
        let mut p = Self { corners: c.corners, index: c.index, shapes: c.shapes, runs: c.runs, coats: c.coats, pieces: c.pieces, groups: c.groups, moving: c.moving, ..Self::default() };
        p.volumes = level.volumes.iter().enumerate().map(|(i, v)| {
            let Some(g) = level.gauges.get(v.gauge) else { return VolumeRow::default() };
            let long = crate::tunnel::UNIT * crate::tunnel::UNITS as f64;
            let turns = level.bore.iter().any(|b| usize::from(b.1) == i) && (g.size.x - long).abs() < 1.0;
            VolumeRow {
                m: into_rows(&v.at, g.step),
                count: g.count(),
                start: light.starts[v.gauge],
                step: g.step.min_element() as f32,
                round: if turns { (long / g.step.x) as f32 } else { 0.0 },
                from: if turns { (0.4 / g.step.x) as f32 } else { 0.0 },
                pad: 0.0,
            }
        }).collect();
        // a mirror picture belongs to a neighbourhood, to the car, or to the tunnel, where the
        // walls are so near and alike that its place along the line does not matter
        p.mirrors = level.mirrors.iter().map(|m| {
            let at = level.hoods.get(m.scene).map_or(Place::HOME, |h| h.at);
            let v4 = |q: DVec3| [q.x as f32, q.y as f32, q.z as f32, 0.0];
            MirrorRow { m: into_rows(&at.of(m.axes), DVec3::ONE), at: v4(m.at), lo: v4(m.lo), hi: v4(m.hi) }
        }).collect();
        p.cubes = blur(&light, level.mirrors.len());
        p.side = vec![light.side];
        p.probes = light.probes;
        p.middles = level.middles.iter().map(|q| [q.x as f32, q.y as f32, q.z as f32, 0.0]).collect();
        p.bore = level.bore.iter().map(|b| {
            // the mirror picture taken nearest to a passing train
            let scene = level.volumes.get(usize::from(b.1)).and_then(|v| level.gauges.get(v.gauge)).map_or(0, |g| g.scene);
            let far = |m: &crate::level::Mirror| m.at.with_x(0.0).distance(DVec3::new(0.0, 2.0, crate::station::TRACK)) + m.at.x.abs() * 0.05;
            let mirror = level.mirrors.iter().enumerate().filter(|m| m.1.scene == scene).min_by(|a, b| far(a.1).total_cmp(&far(b.1))).map_or(0, |m| m.0);
            Stretch { from: b.0 as f32, volume: u32::from(b.1), mirror: mirror as u32 }
        }).collect();
        for g in Ground::of(level) {
            p.grounds.push(g.row(p.columns.len() as u32, p.spans.len() as u32));
            p.columns.extend(g.columns);
            p.spans.extend(g.spans);
        }
        p
    }

    fn parts(&self) -> [&[u8]; 18] {
        use bytemuck::cast_slice as b;
        [b(&self.corners), b(&self.index), b(&self.shapes), b(&self.runs), b(&self.coats), b(&self.pieces), b(&self.groups), b(&self.moving), b(&self.volumes), b(&self.mirrors), b(&self.probes), b(&self.cubes), b(&self.side), b(&self.middles), b(&self.bore), b(&self.grounds), b(&self.columns), b(&self.spans)]
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.parts().iter().map(|p| p.len()).sum()
    }

    /// # Errors
    /// When the file cannot be written.
    pub fn save(&self, to: &Path, key: u64) -> std::io::Result<()> {
        if let Some(d) = to.parent() {
            std::fs::create_dir_all(d)?;
        }
        // under another name first, so that a stopped program leaves no half a file behind
        let part = to.with_extension("part");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&part)?);
        f.write_all(&u64::from(VERSION).to_le_bytes())?;
        f.write_all(&key.to_le_bytes())?;
        for p in self.parts() {
            f.write_all(&(p.len() as u64).to_le_bytes())?;
            f.write_all(p)?;
        }
        f.into_inner().map_err(std::io::IntoInnerError::into_error)?.sync_all()?;
        std::fs::rename(part, to)
    }

    /// Reads a file written with the same key; None if there is none or it is of another kind.
    #[must_use]
    pub fn load(from: &Path, key: u64) -> Option<Self> {
        let file = std::fs::File::open(from).ok()?;
        let mut left = file.metadata().ok()?.len();
        let mut f = std::io::BufReader::new(file);
        let mut number = |f: &mut dyn Read| -> Option<u64> {
            let mut b = [0; 8];
            f.read_exact(&mut b).ok()?;
            left = left.checked_sub(8)?;
            Some(u64::from_le_bytes(b))
        };
        if number(&mut f)? != u64::from(VERSION) || number(&mut f)? != key {
            return None;
        }
        fn part<T: Pod>(f: &mut dyn Read, bytes: u64) -> Option<Vec<T>> {
            let size = size_of::<T>();
            let bytes = usize::try_from(bytes).ok()?;
            if bytes % size != 0 {
                return None;
            }
            let mut v = Vec::new();
            v.try_reserve_exact(bytes / size).ok()?;
            v.resize(bytes / size, T::zeroed());
            f.read_exact(bytemuck::cast_slice_mut(&mut v)).ok()?;
            Some(v)
        }
        let whole = std::fs::metadata(from).ok()?.len();
        macro_rules! read {
            ($($n:ident),*) => { Some(Self { $($n: { let n = number(&mut f)?; if n > whole { return None; } part(&mut f, n)? }),* }) };
        }
        read!(corners, index, shapes, runs, coats, pieces, groups, moving, volumes, mirrors, probes, cubes, side, middles, bore, grounds, columns, spans)
    }
}

/// Raise when the light has to be measured anew.
const LIGHT: u64 = 1;

/// Where a level is kept between games.
#[must_use]
pub fn keep() -> std::path::PathBuf {
    let home = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let base = if cfg!(target_os = "macos") {
        home("HOME").map(|h| h.join("Library/Caches"))
    } else if cfg!(windows) {
        home("LOCALAPPDATA")
    } else {
        home("XDG_CACHE_HOME").or_else(|| home("HOME").map(|h| h.join(".cache")))
    };
    base.unwrap_or_else(std::env::temp_dir).join("foreplay-metro")
}

impl Light {
    fn save(&self, to: &Path) -> std::io::Result<()> {
        // the same file as for a level, with only the light in it
        Pack { probes: self.probes.clone(), side: std::iter::once(self.side).chain(self.starts.iter().copied()).collect(), index: self.mirrors.iter().map(|c| shared(Vec3::from(*c))).collect(), ..Pack::default() }.save(to, LIGHT)
    }

    fn load(from: &Path) -> Option<Self> {
        let p = Pack::load(from, LIGHT)?;
        let open = |v: u32| {
            let k = f32::exp2((v >> 27) as f32 - 24.0);
            [(v & 511) as f32 * k, (v >> 9 & 511) as f32 * k, (v >> 18 & 511) as f32 * k]
        };
        Some(Self { side: *p.side.first()?, starts: p.side[1..].to_vec(), probes: p.probes, mirrors: p.index.into_iter().map(open).collect() })
    }

    /// Whether this can be the light of that level.
    fn fits(&self, l: &Level) -> bool {
        let n: usize = l.gauges.iter().map(|g| g.count().iter().map(|n| *n as usize).product::<usize>()).sum();
        n == self.probes.len() && self.starts.len() == l.gauges.len() && self.mirrors.len() == l.mirrors.len() * (self.side * self.side * 6) as usize
    }
}

/// The level, read from the disk or made and kept there. The first time takes many minutes.
pub fn ready(which: Which, care: crate::bake::Care, mut tell: impl FnMut(&str, f32)) -> Pack {
    let name = format!("{}{}-{}-{}", if which == Which::Loop { "loop-" } else { "" }, care.rays, care.mirror, care.looks);
    let (whole, light) = (keep().join(format!("level-{name}")), keep().join(format!("light-{name}")));
    if let Some(p) = Pack::load(&whole, LIGHT) {
        return p;
    }
    tell("Building the stations and the line", 0.0);
    let level = Level::of(which);
    let measured = Light::load(&light).filter(|l| l.fits(&level)).unwrap_or_else(|| {
        let l = crate::bake::bake(&level, care, &mut tell);
        if let Err(e) = l.save(&light) {
            println!("could not keep the light: {e}");
        }
        l
    });
    tell("Working out how much detail each distance needs", 0.0);
    let p = Pack::new(&level, measured);
    if let Err(e) = p.save(&whole, LIGHT) {
        println!("could not keep the level: {e}");
    }
    p
}
