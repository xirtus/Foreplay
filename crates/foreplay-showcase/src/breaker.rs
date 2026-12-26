//! The curl of the surf beach: Swell's solved wave (`foreplay_swell`) laid over the surf set.
//!
//! The set (`foreplay_gameplay::SurfSet`) says where every crest is and where it breaks. A sea
//! kept as heights cannot hang over, so round each breaking crest the sea is let down out of sight
//! and a sheet takes its place: a cross-section from Swell's table, read at the age this part of
//! the crest has (nought where its face stands upright). At its edges the sheet lies on the sea.
//! [`Breaker`] and `breaker.wgsl` do the same sums, so boards ride the wave that is drawn.

use super::vnoise;
use crate::noise::{lerp, smoothstep};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::SurfSet;
use foreplay_swell::look::bake;
use foreplay_swell::sheet::{CREST, RUNGS, TROUGH};
use foreplay_swell::wave::Wave;

const GRAVITY: f32 = 9.81;
/// Crest over trough of the table's wave as it stands upright, in its own depths.
const STANDS: f32 = 0.61;
/// How much taller it stands than the set's rounded wave of the same place.
const PROUD: f32 = 1.12;
/// Places along the beach that the size of the breakers is kept for (4 in a `vec4f`).
pub const PLACES: usize = 96;
/// Crests that may be breaking at once.
pub const CRESTS: u32 = 3;

/// How steep the wall is to what floats on it (metres up a metre).
const STEEPEST: f32 = 1.4;

/// Drops and puffs of spray in the air.
pub const DROPS: u32 = 18_000;

/// The breaking sheet of the surf beach.
#[derive(Debug)]
pub struct Breaker {
    wave: Wave,
    /// Speed of a crest where it breaks (m/s).
    pace: f32,
    /// Height of the breaking wave (m) along the beach, from `-half_extent` to `half_extent`.
    size: [f32; PLACES],
}

/// A crest at one place along the beach.
#[derive(Clone, Copy, Debug)]
struct Section {
    age: f32,
    /// Metres of one of the table's units: up, across.
    ky: f32,
    kz: f32,
    /// How much of the sheet there is, 0 to 1.
    here: f32,
}

impl Breaker {
    pub fn new(set: &SurfSet, depth: impl Fn(Vec2) -> f32) -> Self {
        let p = &set.params;
        let along = Vec2::new(-p.dir.y, p.dir.x);
        let size = std::array::from_fn(|i| {
            let l = lerp(-p.half_extent, p.half_extent, i as f32 / (PLACES - 1) as f32);
            let s = set.break_line(l);
            // the bed there without its ripples and single stones
            let mut d = 0.0;
            for (a, b) in [(-8.0, -6.0), (-8.0, 6.0), (0.0, 0.0), (8.0, -6.0), (8.0, 6.0)] {
                d += depth(p.beach + p.dir * (s + b) + along * (l + a)).max(0.0) * 0.2;
            }
            let (ds, _, _, shoal) = set.tables();
            let shoal = shoal[((s / ds) as usize).min(shoal.len() - 1)];
            let lat = 1.0 - smoothstep(p.half_extent * 0.6, p.half_extent, l.abs());
            shoal.min(p.gamma * d * 1.05) * lat
        });
        let wave = Wave { depth: 2.4, peel: set.phase_speed(p.break_s) / p.peel_angle.tan(), ..Wave::default() };
        Self { wave, pace: set.phase_speed(p.break_s), size }
    }

    /// What `breaker.wgsl` reads: first age, last age, pace of the table; its width for its height;
    /// speed of a crest; on; two to spare; and the sizes.
    pub fn uniform(&self) -> ([[f32; 4]; 2], [[f32; 4]; PLACES / 4]) {
        let s = &self.wave.sheet;
        let on = if std::env::var("FP_CURL").is_ok_and(|v| v == "0") { 0.0 } else { 1.0 };
        ([[s.from, s.to, s.pace, self.wave.narrow / self.wave.tall], [self.pace, on, PROUD / STANDS, self.wave.tall]], std::array::from_fn(|i| std::array::from_fn(|k| self.size[i * 4 + k])))
    }

    /// `crest_at` of breaker.wgsl: how far out crest `n` is.
    fn crest_at(set: &SurfSet, n: f32, t: f32) -> f32 {
        let (ds, omega, phase, _) = set.tables();
        let want = n * std::f32::consts::TAU - omega * t;
        let i = phase.partition_point(|p| *p <= want).clamp(1, phase.len() - 1);
        (i as f32 - 1.0 + (want - phase[i - 1]) / (phase[i] - phase[i - 1]).max(1e-6)) * ds
    }

    /// `section` of breaker.wgsl.
    fn section(&self, set: &SurfSet, l: f32, n: f32, out: f32, t: f32) -> Section {
        let p = &set.params;
        let f = ((l + p.half_extent) / (2.0 * p.half_extent)).clamp(0.0, 1.0) * (PLACES - 1) as f32;
        let i = (f as usize).min(PLACES - 2);
        let high = lerp(self.size[i], self.size[i + 1], f - i as f32) * (1.0 + 0.16 * (vnoise(Vec2::new(l * 0.06, n * 3.1)) - 0.5));
        let ky = high.max(0.05) * PROUD / STANDS;
        let beat = (ky / self.wave.tall / GRAVITY).sqrt();
        let breaks = set.break_line(l) + 9.0 * (vnoise(Vec2::new(l * 0.035, n * 1.7)) - 0.5);
        let lumps = 0.20 * (l * 0.31 + 1.3 - t * 0.4).sin() + 0.13 * (l * 0.73 + 0.7 * t).sin() + 0.08 * (l * 1.63 + 2.1 - 0.9 * t).sin();
        let age = (breaks - out) / (self.pace * beat) + lumps;
        let s = &self.wave.sheet;
        let here = smoothstep(s.from + 0.2, s.from + 2.4, age) * (1.0 - smoothstep(s.to - 1.0, s.to - 0.1, age)) * smoothstep(0.45, 0.85, high);
        Section { age, ky, kz: ky * self.wave.narrow / self.wave.tall, here }
    }

    /// The water at (`s` out, `l` along) once the sheet is laid over a sea of height `sea`. Under
    /// the lip that is the floor of the tube, where a board runs. The wall behind it is taken no
    /// steeper than [`STEEPEST`], or what floats would be thrown up a metre and more in one step.
    /// With it how broken the water is there (0..1). `None` where there is no sheet.
    pub fn height(&self, set: &SurfSet, s: f32, l: f32, t: f32, sea: f32) -> Option<(f32, f32)> {
        if l.abs() > set.params.half_extent || s > set.params.break_s + 60.0 {
            return None;
        }
        let first = (set.tables().1 * t / std::f32::consts::TAU).ceil();
        for j in 0..CRESTS {
            let n = first + j as f32;
            let out = Self::crest_at(set, n, t);
            let c = self.section(set, l, n, out, t);
            let x = (out - s) / c.kz;
            let on = c.here * edges(x);
            if on <= 0.0 {
                continue;
            }
            let rise = STEEPEST * c.kz / c.ky;
            let (mut low, mut a) = (f32::MAX, self.wave.sheet.at(c.age, 0.0));
            for r in (2..TROUGH).step_by(2).chain((TROUGH..RUNGS).step_by(4)).chain([RUNGS - 1]) {
                let b = self.wave.sheet.at(c.age, r as f32);
                // the nearest point of this piece, and up from there
                let u = if (b.x - a.x).abs() > 1e-6 { ((x - a.x) / (b.x - a.x)).clamp(0.0, 1.0) } else { 0.0 };
                low = low.min(lerp(a.y, b.y, u) + rise * (lerp(a.x, b.x, u) - x).abs());
                a = b;
            }
            let broken = smoothstep(self.wave.sheet.lands - 0.4, self.wave.sheet.lands + 0.6, c.age) * smoothstep(-2.6, -1.4, x) * (1.0 - smoothstep(0.8, 2.6, x));
            return Some((lerp(sea, low * c.ky, on), broken * on));
        }
        None
    }

    /// From a point `y` high at (`s` out, `l` along) to the wave's skin: metres up to it from
    /// inside the water, or less than nothing, metres down to it, from the air (the tube too).
    /// `None` where there is no wave.
    pub fn to_skin(&self, set: &SurfSet, s: f32, l: f32, y: f32, t: f32) -> Option<f32> {
        if l.abs() > set.params.half_extent || s > set.params.break_s + 60.0 {
            return None;
        }
        let first = (set.tables().1 * t / std::f32::consts::TAU).ceil();
        for j in 0..CRESTS {
            let n = first + j as f32;
            let out = Self::crest_at(set, n, t);
            let c = self.section(set, l, n, out, t);
            let (x, y) = ((out - s) / c.kz, y / c.ky);
            if c.here * edges(x) < 0.5 {
                continue;
            }
            // under water where the skin is met an odd number of times on the way up
            let (mut met, mut near, mut under) = (0, f32::MAX, f32::MAX);
            let mut a = self.wave.sheet.at(c.age, 0.0);
            for r in 1..RUNGS {
                let b = self.wave.sheet.at(c.age, r as f32);
                if (a.x <= x) != (b.x <= x) {
                    let up = lerp(a.y, b.y, (x - a.x) / (b.x - a.x)) - y;
                    if up > 0.0 {
                        met += 1;
                        near = near.min(up);
                    } else {
                        under = under.min(-up);
                    }
                }
                a = b;
            }
            return if met % 2 == 1 { Some(near * c.ky) } else { (under < f32::MAX).then_some(-under * c.ky) };
        }
        None
    }

    /// Where the lip is coming down at time `t`: metres out and along the beach, and which way
    /// along it the curl runs (1 or -1). Biggest wave first.
    pub fn curls(&self, set: &SurfSet, t: f32) -> Vec<(f32, f32, f32)> {
        let p = &set.params;
        let first = (set.tables().1 * t / std::f32::consts::TAU).ceil();
        let mut found = Vec::new();
        for (j, way) in (0..CRESTS).flat_map(|j| [(j, 1.0), (j, -1.0)]) {
            let n = first + j as f32;
            let out = Self::crest_at(set, n, t);
            let lands = self.wave.sheet.lands;
            let at = |k: i32| p.peak + way * k as f32;
            let age = |k: i32| Some(self.section(set, at(k), n, out, t)).filter(|c| c.here > 0.9).map(|c| (c.age, c.ky));
            if let Some((k, ky)) = (0..300).find_map(|k| Some((k, age(k)?)).zip(age(k + 1)).filter(|((_, a), b)| a.0 >= lands && b.0 < lands).map(|((k, a), _)| (k, a.1))) {
                found.push((out, at(k), way, ky));
            }
        }
        found.sort_by(|a, b| b.3.total_cmp(&a.3));
        found.into_iter().map(|f| (f.0, f.1, f.2)).collect()
    }

    /// The sheet's corners (metres along the beach, rung 0..1, metres past the table's edge) and triangles.
    pub fn mesh(set: &SurfSet) -> (Vec<[f32; 3]>, Vec<u32>) {
        let top = (RUNGS - 1) as f32;
        let mut rows: Vec<[f32; 2]> = vec![[0.0, -1.0], [0.0, -0.5]];
        rows.extend((0..CREST).step_by(4).chain(CREST..TROUGH).chain((TROUGH..RUNGS).step_by(3)).map(|r| [r as f32 / top, 0.0]));
        rows.extend([[1.0, 0.0], [1.0, 0.5], [1.0, 1.0]]);
        let he = set.params.half_extent;
        let n = (he * 2.0 / 0.8) as u32;
        let corners = (0..=n).flat_map(|i| rows.iter().map(move |r| [lerp(-he, he, i as f32 / n as f32), r[0], r[1]])).collect();
        let w = rows.len() as u32;
        let index = (0..n).flat_map(|i| (0..w - 1).flat_map(move |j| { let a = i * w + j; [a, a + 1, a + w, a + w, a + 1, a + w + 1] })).collect();
        (corners, index)
    }

    /// The table, the light in and round the wave, and the water's small patterns.
    pub fn pictures(&self, device: &wgpu::Device, queue: &wgpu::Queue, dir: Vec2) -> [wgpu::TextureView; 4] {
        use wgpu::TextureFormat as F;
        // the sun in the wave's own frame: along the beach, up, to the beach
        let sun = super::super::sun_dir();
        let flat = Vec2::new(sun.x, sun.z);
        let sun = Vec3::new(flat.dot(Vec2::new(-dir.y, dir.x)), sun.y, -flat.dot(dir));
        let (table, light, patterns, slopes) = std::thread::scope(|s| {
            let v = s.spawn(|| bake::volume(&self.wave, sun));
            let p = s.spawn(bake::patterns);
            let q = s.spawn(bake::slopes);
            (bake::table(&self.wave), v.join().expect("the light in the wave"), p.join().expect("the foam"), q.join().expect("the ripples"))
        });
        let make = |label, size: [usize; 3], dimension, format, texel: u32, mips: &[&[u8]]| {
            let size = wgpu::Extent3d { width: size[0] as u32, height: size[1] as u32, depth_or_array_layers: size[2] as u32 };
            let tex = device.create_texture(&wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: mips.len() as u32, sample_count: 1, dimension, format, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
            for (k, m) in mips.iter().enumerate() {
                let (w, h) = ((size.width >> k).max(1), (size.height >> k).max(1));
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: k as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    m,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * texel), rows_per_image: Some(h) },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: size.depth_or_array_layers },
                );
            }
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let (d2, d3) = (wgpu::TextureDimension::D2, wgpu::TextureDimension::D3);
        let (n, v) = (bake::PATTERN, bake::VOLUME);
        [
            make("wave table", [table.0, table.1, 1], d2, F::Rgba16Float, 8, &[bytemuck::cast_slice(&table.2)]),
            make("light in the wave", [v[2], v[1], v[0]], d3, F::Rgba16Float, 8, &[bytemuck::cast_slice(&light)]),
            make("foam", [n, n, 1], d2, F::Rgba8Unorm, 4, &patterns.iter().map(|m| bytemuck::cast_slice(m)).collect::<Vec<_>>()),
            make("ripples", [n, n, 1], d2, F::Rg16Float, 4, &slopes.iter().map(|m| bytemuck::cast_slice(m)).collect::<Vec<_>>()),
        ]
    }
}

/// `edges` of breaker.wgsl: 1 in the middle of the sheet, 0 where it meets the sea.
fn edges(x: f32) -> f32 {
    smoothstep(-5.2, -2.6, x) * (1.0 - smoothstep(2.2, 4.0, x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_curl_carries_what_floats_on_it_smoothly() {
        let lay = crate::play::world::test_layout();
        let sea = crate::render::ocean::sea_surface(lay);
        let p = &sea.set.params;
        let side = Vec2::new(-p.dir.y, p.dir.x);
        let (mut top, mut worst, mut curls) = (0.0f32, (0.0f32, 0.0, 0.0, 0.0), 0);
        for a in 0..9 {
            for o in 0..30 {
                let (along, out) = (p.peak + a as f32 * 15.0 - 60.0, p.break_s * 0.5 + o as f32 * 2.0);
                let at = p.beach + p.dir * out + side * along;
                let mut was: Option<f32> = None;
                for k in 0..600 {
                    let t = 20.0 + k as f32 / 60.0;
                    let y = sea.height_fast(at.x, at.y, t);
                    assert!(y.is_finite());
                    top = top.max(y);
                    if let Some(w) = was {
                        if (y - w).abs() > worst.0 {
                            worst = ((y - w).abs(), along, out, t);
                        }
                    }
                    was = Some(y);
                }
            }
        }
        // in the tube there is air, in the wall behind it water, and over the lip air again
        let (out, along, way) = (0..60).find_map(|k| sea.breaker.curls(&sea.set, k as f32 * 0.5).first().map(|c| (c.0, c.1, c.2, k))).map(|c| ((c.0, c.3 as f32 * 0.5), c.1, c.2)).unwrap();
        let wet = |s: f32, y: f32| sea.breaker.to_skin(&sea.set, out.0 + s, along - way * 1.0, y, out.1).unwrap_or(0.0);
        let column: Vec<bool> = (0..60).map(|k| wet(-1.0, -0.4 + k as f32 * 0.08) > 0.0).collect();
        assert!(column[0] && !column[59], "{column:?}");
        assert!((0..40).all(|k| wet(0.2 + k as f32 * 0.05, 0.1) > 0.0), "no water in the wall");
        for k in 0..100 {
            curls += usize::from(!sea.breaker.curls(&sea.set, k as f32 * 0.5).is_empty());
        }
        eprintln!("top {top} m, largest step {worst:?}, curling {curls} %");
        assert!((1.5..4.0).contains(&top), "the wave is {top} m high");
        assert!(worst.0 < 0.35, "the sea jumps: {worst:?}");
        assert!(curls > 50, "a wave curls {curls} % of the time");
    }
}
