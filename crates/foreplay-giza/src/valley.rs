// SPDX-License-Identifier: MPL-2.0
//! The valley as it is seen: one eye, one year, one season, one hour.

use crate::green::Green;
use crate::history::{self, KHAFRE, KHUFU, MENKAURE, NOSE, QUARRIED, SPHINX};
use crate::pack::{Mark, Pack};
use crate::stars::{self, Moment};
use crate::stones::Quarry;
use crate::{CORNER, FIELD, WIDE};
use bevy_math::{Mat3, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use foreplay_sand::dunes::render::{Desert, Eye, Guest, Looks, Mood, Pass, Realm, Sky, Things};
use foreplay_sand::dunes::Blow;

/// Middle of the Sphinx.
pub const LION: Vec3 = Vec3::new(328.0, -40.0, 432.0);
/// Light of the stars and the moon beside that of the day: a camera left open for a while.
const NIGHT: f32 = 0.030;
/// The moon against the stars: a camera on a tripod sees both.
const MOON: f32 = 0.014;

type Tomb = ([f32; 3], f32, f32, f32, [f32; 2], f32);
/// Middle and height of the foot, half a side, height as planned, height left after the quarrying,
/// years of building, share of the casing that is left.
pub(crate) const TOMBS: [Tomb; 9] = [
    ([0.0, 0.0, 0.0], 115.165, 146.6, 138.5, KHUFU, 0.0),
    ([-334.41, 10.0, 353.86], 107.625, 143.5, 136.4, KHAFRE, 0.15),
    ([-574.45, 13.0, 739.19], 52.3, 65.5, 61.0, MENKAURE, 0.1),
    ([197.0, -0.8, -14.0], 23.7, 30.2, 20.0, [-2568.0, -2562.0], 0.0),
    ([197.0, -0.8, 39.0], 23.9, 30.0, 28.0, [-2565.0, -2559.0], 0.0),
    ([197.0, -0.8, 91.0], 23.1, 29.6, 28.0, [-2563.0, -2557.0], 0.0),
    ([-545.0, 11.0, 836.0], 22.0, 28.4, 27.0, [-2514.0, -2508.0], 0.0),
    ([-595.0, 11.0, 836.0], 15.6, 21.0, 20.0, [-2511.0, -2505.0], 0.0),
    ([-640.0, 11.0, 836.0], 15.6, 21.0, 20.0, [-2509.0, -2503.0], 0.0),
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Numbers {
    when: [f32; 4],
    river: [f32; 4],
    wide: [f32; 4],
    sky: [[f32; 4]; 3],
    tombs: [[[f32; 4]; 2]; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Spark {
    way: [f32; 3],
    /// Light at year 2000 against that of a star of magnitude 0.
    light: f32,
    /// Yearly motion in the frame of the year 2000.
    goes: [f32; 3],
    _pad: f32,
    color: [f32; 4],
}

pub(crate) fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How much of the casing has been carried off by a year.
fn stripped(year: f32) -> f32 {
    ((year - QUARRIED[0]) / (QUARRIED[1] - QUARRIED[0])).clamp(0.0, 1.0)
}

/// Height of a pyramid in a year.
pub(crate) fn stands(k: usize, year: f32) -> f32 {
    let (_, _, tall, left, years, _) = TOMBS[k];
    let gone = stripped(year);
    history::grown(years, year) * tall * (1.0 - gone) + left * gone
}

/// What the card holds of the statue and the stars.
#[derive(Debug)]
struct Others {
    quarry: Quarry,
    green: Green,
    statues: [(wgpu::Buffer, wgpu::Buffer, u32); 2],
    /// Which of the two stands there; none before it was cut.
    shown: Option<usize>,
    lion: [wgpu::RenderPipeline; 3],
    sparks: wgpu::Buffer,
    many: u32,
    dark: bool,
    star: wgpu::RenderPipeline,
}

impl Others {
    fn statue(&self, p: &mut wgpu::RenderPass<'_>, pipe: usize) {
        if let Some((v, i, n)) = self.shown.map(|k| &self.statues[k]) {
            p.set_pipeline(&self.lion[pipe]);
            p.set_vertex_buffer(0, v.slice(..));
            p.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
            p.draw_indexed(0..*n, 0, 0..1);
        }
    }
}

impl Guest for Others {
    fn sky(&self, p: &mut wgpu::RenderPass<'_>) {
        if self.dark {
            p.set_pipeline(&self.star);
            p.set_vertex_buffer(0, self.sparks.slice(..));
            p.draw(0..6, 0..self.many);
        }
    }
    fn scene(&self, p: &mut wgpu::RenderPass<'_>) {
        self.quarry.scene(p);
        self.statue(p, 0);
        self.green.draw(p, 0);
    }
    fn shadow(&self, p: &mut wgpu::RenderPass<'_>, dome: bool) {
        self.quarry.shadow(p, dome);
        self.statue(p, 1 + usize::from(dome));
        self.green.draw(p, 1 + usize::from(dome));
    }
}

/// When one looks. The hour is the sun's: noon is 12.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Then {
    pub year: f32,
    /// Degrees that the sun has come since the spring equinox: 90 is midsummer.
    pub season: f32,
    pub hour: f32,
}

impl Then {
    pub fn moment(&self) -> Moment {
        Moment { year: f64::from(self.year), season: f64::from(self.season).to_radians(), hour: f64::from(self.hour) }
    }
}

#[allow(missing_debug_implementations)]
pub struct Valley {
    pub desert: Desert,
    others: Others,
    numbers: wgpu::Buffer,
    now: Numbers,
    wide: Vec<[f32; 2]>,
    then: Then,
    /// The ground as it is drawn.
    surface: Vec<f32>,
    pub wind: Blow,
    pub mood: Mood,
    pub eye: Eye,
    /// Dust in the air of a day, 1 is clear.
    pub dust: f32,
    around: (Vec3, f32),
}

impl Valley {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, pack: Pack) -> Self {
        use wgpu::util::DeviceExt;
        let picture = |label, w: usize, h: usize, format, bytes: &[u8], row: usize| {
            let size = wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 };
            let t = device.create_texture(&wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[] });
            queue.write_texture(t.as_image_copy(), bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some((w * row) as u32), rows_per_image: Some(h as u32) }, size);
            t.create_view(&Default::default())
        };
        let wide = picture("wide land", WIDE.0, WIDE.0, wgpu::TextureFormat::Rg32Float, bytemuck::cast_slice(&pack.wide), 8);
        let glow = picture("milky way", GLOW.0, GLOW.1, wgpu::TextureFormat::Rgba8Unorm, &milky_way(), 4);
        let now = Numbers::zeroed();
        let numbers = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("valley"), contents: bytemuck::bytes_of(&now), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST });
        let realm = Realm {
            land: include_str!("valley.wgsl"),
            cover: include_str!("cover.wgsl"),
            first: include_str!("first.wgsl"),
            colour: include_str!("colour.wgsl"),
            level: include_str!("level.wgsl"),
            last: "",
            numbers: &numbers,
            pictures: [&wide, &glow],
        };
        let desert = Desert::in_realm(device, queue, target, samples, FIELD.0, 16, &pack.ripples, &Things::default(), Vec3::ZERO, 200.0, Some(&realm));

        let mark = wgpu::VertexBufferLayout { array_stride: size_of::<Mark>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Snorm16x4, 1 => Snorm8x4] };
        let spark = wgpu::VertexBufferLayout {
            array_stride: size_of::<Spark>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
        };
        let (lion_src, star_src) = (include_str!("statue.wgsl"), include_str!("stars.wgsl"));
        let pipe = |vs, fs, pass| desert.pipeline(device, lion_src, vs, fs, std::slice::from_ref(&mark), pass);
        let buffer = |label, bytes: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage });
        let sparks: Vec<Spark> = stars::catalogue()
            .iter()
            .map(|s| Spark { way: s.way, light: 10f32.powf(-0.4 * s.magnitude), goes: s.goes, _pad: 0.0, color: s.color().extend(0.0).to_array() })
            .collect();
        let others = Others {
            green: Green::new(device, &desert, &pack.wide),
            quarry: Quarry::new(device, &desert, &pack.stones),
            statues: [0, 1].map(|k| {
                let (v, i) = &pack.statues[k];
                (buffer("sphinx", bytemuck::cast_slice(v), wgpu::BufferUsages::VERTEX), buffer("sphinx index", bytemuck::cast_slice(i), wgpu::BufferUsages::INDEX), i.len() as u32)
            }),
            shown: None,
            lion: [pipe("vs_lion", Some("fs_lion"), Pass::Scene), pipe("vs_sun", None, Pass::Sun), pipe("vs_dome", None, Pass::Dome)],
            sparks: buffer("stars", bytemuck::cast_slice(&sparks), wgpu::BufferUsages::VERTEX),
            many: sparks.len() as u32,
            dark: false,
            star: desert.pipeline(device, star_src, "vs_star", Some("fs_star"), &[spark], Pass::Sky),
        };
        let mut v = Self {
            desert,
            others,
            numbers,
            now,
            then: Then { year: f32::NAN, season: 0.0, hour: 0.0 },
            surface: vec![0.0; FIELD.0 * FIELD.0],
            wind: crate::drift::WIND,
            mood: Mood { exposure: 0.55, haze: 0.000035, blowing: 0.25, sand: [0.60, 0.435, 0.262], ..Default::default() },
            eye: Eye { at: Vec3::new(-250.0, 40.0, 1270.0), to: Vec3::ZERO, fov: 40.0 },
            dust: 1.2,
            around: (Vec3::ZERO, 0.0),
            wide: pack.wide,
        };
        v.desert.set_field(FIELD.0, FIELD.1, CORNER, v.wind.toward);
        v.at(queue, Then { year: history::LAST, season: 320.0, hour: 9.0 });
        v
    }

    pub fn then(&self) -> Then {
        self.then
    }

    /// Goes to another time. Only what is new is worked out.
    pub fn at(&mut self, queue: &wgpu::Queue, then: Then) {
        let old = std::mem::replace(&mut self.then, then);
        let turned = then.hour != old.hour || then.season != old.season;
        if then.year != old.year {
            self.others.shown = (then.year >= SPHINX[0].midpoint(SPHINX[1])).then_some(usize::from(then.year >= NOSE));
        }
        if turned || old.year.is_nan() || (then.year - old.year).abs() > 20.0 {
            self.light(queue);
        }
        self.tell(queue);
    }

    /// The ground as it is now, from [`Drift::show`].
    pub fn arrive(&mut self, queue: &wgpu::Queue, surface: Vec<f32>, looks: &Looks) {
        self.surface = surface;
        self.desert.set_surface(queue, &self.surface);
        self.desert.set_looks(queue, looks);
        self.around.1 = 0.0;
    }

    /// Heights alone, `t` of the way from one ground to another.
    pub fn between(&mut self, queue: &wgpu::Queue, a: &[f32], b: &[f32], t: f32) {
        for ((o, a), b) in self.surface.iter_mut().zip(a).zip(b) {
            *o = a + (b - a) * t;
        }
        self.desert.set_surface(queue, &self.surface);
    }

    pub fn ground(&self) -> &[f32] {
        &self.surface
    }

    /// Another amount of dust in the air; nothing happens until it is a good step away.
    pub fn air(&mut self, queue: &wgpu::Queue, dust: f32) {
        if (dust - self.dust).abs() > 0.22 {
            self.dust = dust;
            self.light(queue);
        }
    }

    /// The way to the light that throws the shadows now.
    pub fn lamp_way(&self) -> [f32; 3] {
        self.lamp().0.toward_sun()
    }

    /// The light in the sky: the sun, or at night the full moon, which stands where the sun does not.
    /// Then how bright it is, and how dark the night, 0 to 1.
    fn lamp(&self) -> (Sky, f32, f32) {
        let s = self.then.moment().sun().as_vec3();
        let up = s.y.clamp(-1.0, 1.0).asin();
        let around = s.z.atan2(s.x);
        let night = ease(-0.07, -0.26, up);
        if up > -0.14 { (Sky { up, around, dust: self.dust }, 1.0, night) } else { (Sky { up: (-up).max(0.35), around: around + std::f32::consts::PI, dust: 0.7 }, NIGHT * MOON * night, night) }
    }

    fn light(&mut self, queue: &wgpu::Queue) {
        let (sky, bright, night) = self.lamp();
        let mut b = sky.bake();
        if bright < 1.0 {
            // the eye sees moonlight blue
            let cool = [0.72, 0.92, 1.35];
            let dim = |c: [f32; 3]| [0, 1, 2].map(|k| c[k] * bright * cool[k]);
            (b.sun_color, b.above, b.side) = (dim(b.sun_color), dim(b.above), dim(b.side));
            for p in &mut b.pixels {
                let c = dim([p[0], p[1], p[2]]);
                *p = [c[0] * 0.45, c[1] * 0.45, c[2] * 0.45, p[3]];
            }
        }
        // starlight, so that no side of anything is black
        for k in 0..3 {
            let v = NIGHT * [0.0030, 0.0038, 0.0052][k] * night;
            b.above[k] += v;
            b.side[k] += v;
        }
        self.desert.set_baked(queue, b);
        self.others.dark = night > 0.0;
        self.around.1 = 0.0;
    }

    fn tell(&mut self, queue: &wgpu::Queue) {
        let Then { year, season, .. } = self.then;
        let (river, flood) = (history::river(year), history::flood(season.to_radians()));
        let s = self.then.moment().sky().transpose();
        let row = |k: usize| {
            // columns of the transposed are the world's axes in the sky of 2000: rows wanted
            let m = s.transpose().col(k).as_vec3();
            m.extend(0.0).to_array()
        };
        let gone = stripped(year);
        let mut n = Numbers {
            when: [year, flood, history::crops(season.to_radians()), self.lamp().2 * NIGHT],
            river: [river.plain, river.low + (river.high - river.low) * flood, river.arm, self.mood.time],
            wide: [-(WIDE.0 as f32) * WIDE.1 * 0.5, -(WIDE.0 as f32) * WIDE.1 * 0.5, WIDE.0 as f32 * WIDE.1, river.bed],
            sky: [row(0), row(1), row(2)],
            tombs: Zeroable::zeroed(),
        };
        for (k, &(at, half, tall, _, _, stays)) in TOMBS.iter().enumerate() {
            // the rough stone lies a few metres behind the face that was taken off
            let less = 1.0 - (1.0 + 2.6 * gone) / half;
            n.tombs[k] = [[at[0], at[1], at[2], half * less], [tall * less, stands(k, year), QUARRIED[0].midpoint(QUARRIED[1]), 1.0 - gone * (1.0 - stays)]];
        }
        queue.write_buffer(&self.numbers, 0, bytemuck::bytes_of(&n));
        self.now = n;
    }

    /// Height of the ground that is drawn, or of the water where it stands higher.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let (u, v) = ((x - CORNER[0]) / FIELD.1 - 0.5, (z - CORNER[1]) / FIELD.1 - 0.5);
        let m = FIELD.0 as f32 - 2.0;
        if u < 0.0 || v < 0.0 || u > m || v > m {
            let (n, half) = (WIDE.0, WIDE.0 as f32 * WIDE.1 * 0.5);
            let c = |v: f32| (((v + half) / WIDE.1) as usize).min(n - 1);
            return self.wide[c(z) * n + c(x)][0].max(self.now.river[0]);
        }
        let (i, j) = (u as usize, v as usize);
        let (a, b) = (u.fract(), v.fract());
        let at = |i: usize, j: usize| self.surface[j * FIELD.0 + i];
        let h = (at(i, j) * (1.0 - a) + at(i + 1, j) * a) * (1.0 - b) + (at(i, j + 1) * (1.0 - a) + at(i + 1, j + 1) * a) * b;
        h.max(self.now.river[0]).max(self.now.river[1])
    }

    /// Where a direction of the year 2000 stands now: east, up, south.
    pub fn stands_at(&self, way: Vec3) -> Vec3 {
        (self.then.moment().sky() * way.as_dvec3()).as_vec3()
    }

    /// Where on the picture (0 to 1 from the upper left) a direction is seen, if it is.
    pub fn on_picture(&self, way: Vec3, aspect: f32) -> Option<[f32; 2]> {
        let m = self.frame();
        let q = m.transpose() * way;
        let t = (self.eye.fov.to_radians() * 0.5).tan();
        let p = [q.x / (-q.z * t * aspect), q.y / (-q.z * t)];
        (q.z < 0.0 && p[0].abs() < 1.0 && p[1].abs() < 1.0).then(|| [p[0] * 0.5 + 0.5, 0.5 - p[1] * 0.5])
    }

    /// Whether a pyramid stands between the eye and something far off that way.
    pub fn behind_stone(&self, way: Vec3) -> bool {
        TOMBS.iter().enumerate().any(|(k, &(at, half, ..))| {
            let tall = stands(k, self.then.year);
            (1..160).any(|s| {
                let p = self.eye.at + way * (s * s) as f32 * 0.08 - Vec3::from(at);
                p.y > 0.0 && p.y < tall * (1.0 - p.x.abs().max(p.z.abs()) / half)
            })
        })
    }

    /// Right, up and back of the eye.
    fn frame(&self) -> Mat3 {
        let back = (self.eye.at - self.eye.to).normalize_or(Vec3::Z);
        let right = Vec3::Y.cross(back).normalize_or(Vec3::X);
        Mat3::from_cols(right, back.cross(right), back)
    }

    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, out: &wgpu::TextureView, size: (u32, u32), samples: u32) {
        if size.0 == 0 || size.1 == 0 {
            return;
        }
        let samples = samples.max(1);
        let m = self.frame();
        let t = (self.eye.fov.to_radians() * 0.5).tan();
        let aspect = size.0 as f32 / size.1 as f32;
        // shadows go where the eye looks, as wide as what it sees there
        let gaze = (self.eye.to - self.eye.at).length();
        let reach = (gaze * 0.75).clamp(60.0, 620.0);
        let middle = self.eye.at.lerp(self.eye.to, 0.8f32.min(900.0 / gaze.max(1.0)));
        let middle = Vec3::new(middle.x, self.height(middle.x, middle.z), middle.z);
        if (middle - self.around.0).length() > reach * 0.12 || (reach - self.around.1).abs() > reach * 0.2 {
            self.around = (middle, reach);
            self.desert.follow_within(middle, reach);
        }
        let planes: [[f32; 4]; 4] = [(Vec3::X, t * aspect), (Vec3::NEG_X, t * aspect), (Vec3::Y, t), (Vec3::NEG_Y, t)].map(|(a, t)| {
            let n = (m * (a + Vec3::NEG_Z * t)).normalize();
            n.extend(-n.dot(self.eye.at)).to_array()
        });
        let pixel = 2.0 * t / size.1.saturating_mul(samples).max(1) as f32;
        self.others.quarry.choose(self.eye.at, &planes, pixel, self.then.year, self.around.0, self.around.1 * 1.5);
        self.others.green.choose(queue, self.eye.at, &planes, self.mood.time, self.then.year < 1950.0);
        self.now.river[3] = self.mood.time;
        queue.write_buffer(&self.numbers, 0, bytemuck::bytes_of(&self.now));
        let night = self.lamp().2;
        let mut mood = self.mood;
        mood.exposure *= (6.0 / NIGHT).powf(night);
        self.desert.draw_with(device, queue, enc, out, size, &self.eye, &mood, &self.others);
    }

    /// Stones and triangles in the last picture.
    pub fn count(&self) -> [u32; 2] {
        self.others.quarry.count()
    }
}

const GLOW: (usize, usize) = (1024, 512);

#[inline]
fn milky_mix(h: u32) -> f32 {
    let h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    ((h ^ (h >> 13)) & 0xffff) as f32
}

#[inline]
fn milky_noise(p: Vec3) -> f32 {
    let b = p.floor();
    let f = p - b;
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let (bx, by, bz) = (b.x as i32 as u32, b.y as i32 as u32, b.z as i32 as u32);
    let x0 = bx.wrapping_mul(0x9e37_79b1);
    let x1 = bx.wrapping_add(1).wrapping_mul(0x9e37_79b1);
    let y0 = by.wrapping_mul(0x85eb_ca77);
    let y1 = by.wrapping_add(1).wrapping_mul(0x85eb_ca77);
    let z0 = bz.wrapping_mul(0xc2b2_ae3d);
    let z1 = bz.wrapping_add(1).wrapping_mul(0xc2b2_ae3d);
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let y0z0 = y0 ^ z0;
    let y1z0 = y1 ^ z0;
    let y0z1 = y0 ^ z1;
    let y1z1 = y1 ^ z1;
    let c00 = l(milky_mix(x0 ^ y0z0), milky_mix(x1 ^ y0z0), f.x);
    let c10 = l(milky_mix(x0 ^ y1z0), milky_mix(x1 ^ y1z0), f.x);
    let c01 = l(milky_mix(x0 ^ y0z1), milky_mix(x1 ^ y0z1), f.x);
    let c11 = l(milky_mix(x0 ^ y1z1), milky_mix(x1 ^ y1z1), f.x);
    l(l(c00, c10, f.y), l(c01, c11, f.y), f.z) * (1.0 / 65535.0)
}

#[inline]
fn milky_fbm(mut p: Vec3, n: usize) -> f32 {
    let (mut s, mut a) = (0.0, 0.5);
    for _ in 0..n {
        s += a * milky_noise(p);
        a *= 0.55;
        p = p * 2.07 + Vec3::splat(3.7);
    }
    s
}

/// The band of the Milky Way over the sky of the year 2000, made by rule: a disc that swells towards
/// its middle in Sagittarius, clouds of stars, and the dust that splits it.
fn milky_way() -> Vec<u8> {
    // towards the pole of the galaxy and its middle, year 2000
    let way = |ra: f32, dec: f32| {
        let (a, d) = (ra.to_radians(), dec.to_radians());
        Vec3::new(d.cos() * a.cos(), d.cos() * a.sin(), d.sin())
    };
    let pole = way(192.859, 27.128);
    let middle = way(266.405, -28.936);
    let side = pole.cross(middle);
    let lmc = way(80.9, -69.8);
    let smc = way(13.2, -72.8);
    // cos(11 deg) and cos(6 deg): outside these cones each Cloud of Magellan is < 1e-5.
    const LMC_COS: f32 = 0.981;
    const SMC_COS: f32 = 0.993;
    // sin(44.4 deg): outside |b| > 44.4 deg the Milky Way disc+bulge contributes < 0.1/255.
    const BAND_SIN: f32 = 0.70;
    let ra_sc: Vec<(f32, f32)> = (0..GLOW.0).map(|i| ((i as f32 + 0.5) / GLOW.0 as f32 * std::f32::consts::TAU).sin_cos()).collect();
    let mut o = vec![0u8; GLOW.0 * GLOW.1 * 4];
    let fill_band = |first_row: usize, band: &mut [u8]| {
        for (off, row_bytes) in band.chunks_exact_mut(GLOW.0 * 4).enumerate() {
            let j = first_row + off;
            // the shader reads asin(z) / pi + 0.5
            let dec = ((j as f32 + 0.5) / GLOW.1 as f32 - 0.5) * std::f32::consts::PI;
            let (sd, cd) = dec.sin_cos();
            for (i, px) in row_bytes.chunks_exact_mut(4).enumerate() {
                let (sr, cr) = ra_sc[i];
                let d = Vec3::new(cd * cr, cd * sr, sd);
                let b_dot = d.dot(pole).clamp(-1.0, 1.0);
                let in_band = b_dot.abs() <= BAND_SIN;
                let lmc_dot = lmc.dot(d);
                let smc_dot = smc.dot(d);
                if !in_band && lmc_dot <= LMC_COS && smc_dot <= SMC_COS {
                    continue;
                }
                let (mut v, mut warm) = (0.0f32, 0.0f32);
                if in_band {
                    let (b, l) = (b_dot.asin().to_degrees(), d.dot(side).atan2(d.dot(middle)).to_degrees());
                    let warp = (milky_fbm(d * 6.0, 4) - 0.5) * 7.0;
                    let bw = b + warp * 0.5 + 0.8;
                    let disc = (-(bw / (5.0 + 3.5 * (-(l / 55.0).powi(2)).exp())).abs().powf(1.35)).exp()
                        * (0.30 + 0.70 * (-(l / 75.0).powi(2)).exp() + 0.22 * (-((l + 73.0) / 14.0).powi(2)).exp() + 0.20 * (-((l - 78.0) / 14.0).powi(2)).exp());
                    let bulge = (-(l / 13.0).powi(2) - ((b + 1.0) / 8.5).powi(2)).exp() * 0.85;
                    if disc + bulge >= 2e-4 {
                        let clouds = milky_fbm(d * 11.0, 6);
                        // the great rift runs from Cygnus to the middle and past it, a little north of the line
                        let run = ease(-65.0, -20.0, l) * (1.0 - ease(75.0, 105.0, l));
                        let mut dust = 0.0f32;
                        if run > 0.0 {
                            let rift = b - 1.2 - 2.6 * (l / 32.0).sin() + (milky_fbm(d * 9.0 + Vec3::splat(9.0), 5) - 0.5) * 14.0;
                            dust += (-(rift / 3.4).powi(2)).exp() * run;
                        }
                        if b.abs() < 22.0 {
                            dust += 0.55 * ease(0.50, 0.70, milky_fbm(d * 17.0 + Vec3::splat(4.0), 5)) * (-(b / 7.0).powi(2)).exp();
                        }
                        v = (disc * (0.45 + 1.15 * clouds) + bulge * (0.7 + 0.6 * clouds)) * (-1.9 * dust).exp() * 0.75;
                        warm = ((-(l / 35.0).powi(2)).exp() * 0.8 + 0.5 * dust).clamp(0.0, 1.0);
                    }
                }
                // the two Clouds of Magellan
                if lmc_dot > LMC_COS {
                    let ang = lmc_dot.clamp(-1.0, 1.0).acos().to_degrees();
                    v += 0.30 * (-(ang / 3.2).powi(2)).exp() * (0.5 + milky_fbm(d * 40.0, 3));
                }
                if smc_dot > SMC_COS {
                    let ang = smc_dot.clamp(-1.0, 1.0).acos().to_degrees();
                    v += 0.18 * (-(ang / 1.7).powi(2)).exp() * (0.5 + milky_fbm(d * 40.0, 3));
                }
                let c = Vec4::new(0.72 + 0.28 * warm, 0.80 - 0.02 * warm, 1.0 - 0.36 * warm, 1.0);
                px.copy_from_slice(&(c * v).to_array().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8));
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
        let rows_per = GLOW.1.div_ceil(workers);
        std::thread::scope(|s| {
            for (k, band) in o.chunks_mut(rows_per * GLOW.0 * 4).enumerate() {
                s.spawn(move || fill_band(k * rows_per, band));
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    fill_band(0, &mut o);
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_milky_way_is_brightest_in_its_middle() {
        let t0 = std::time::Instant::now();
        let m = milky_way();
        let dt = t0.elapsed();
        println!("milky_way: {:.2} ms", dt.as_secs_f64() * 1e3);
        let at = |ra: f32, dec: f32| u32::from(m[(((dec / 180.0 + 0.5) * 512.0) as usize * 1024 + (ra / 360.0 * 1024.0) as usize) * 4]);
        assert!(at(275.0, -29.0) > 40 && at(192.0, 27.0) < 6, "{} {}", at(275.0, -29.0), at(192.0, 27.0));
        // Clouds of Magellan are preserved
        assert!(at(80.9, -69.8) > 20, "LMC {}", at(80.9, -69.8));
        assert!(at(13.2, -72.8) > 10, "SMC {}", at(13.2, -72.8));
    }

    #[test]
    fn gpu_star_motion_matches_cpu_catalogue() {
        let cat = stars::catalogue();
        for &(idx, _) in stars::NAMED {
            let s = cat[idx];
            let light_2000 = 10f32.powf(-0.4 * s.magnitude);
            for year in [-2560.0_f32, 0.0, 2000.0, 2500.0] {
                let (cpu_dir, cpu_mag) = s.seen(f64::from(year));
                let cpu_light = 10f32.powf(-0.4 * cpu_mag);
                let p0 = Vec3::from(s.way) + Vec3::from(s.goes) * (year - 2000.0);
                let far2 = p0.length_squared().max(1e-6);
                let gpu_dir = p0 / far2.sqrt();
                let gpu_light = light_2000 / far2;
                assert!((gpu_dir - cpu_dir.as_vec3()).length() < 1e-5, "star {idx} year {year}");
                assert!((gpu_light - cpu_light).abs() <= cpu_light.abs() * 1e-4 + 1e-6, "star {idx} year {year}: {gpu_light} vs {cpu_light}");
            }
        }
    }
}
