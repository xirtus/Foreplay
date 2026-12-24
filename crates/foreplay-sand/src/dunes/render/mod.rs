// SPDX-License-Identifier: MPL-2.0
//! Draws a desert: the dunes as they move, ripples, blowing sand, a dust storm and what stands in it.
//!
//! [`Desert`] owns its textures and passes and draws into any colour target. Everything that moves
//! comes from the solvers: [`Desert::set_dunes`] and [`Desert::set_drift`] take their newest state,
//! [`Desert::blow_storm`] steps the storm on the graphics card.

mod sky;
mod storm;

use super::ripples::Ripples;
use super::{Blow, Dunes};
use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
pub use sky::{Baked, Sky};
pub use storm::{Storm, StormSpec};

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Half width of a ring of ground in cells, and how many rings.
const HALF: i32 = 128;
const RINGS: usize = 13;
const FINEST: f32 = 0.025;
const RING_ROOM: u64 = 256;

/// What the graphics card must be able to do.
pub const NEEDS: wgpu::Features = wgpu::Features::FLOAT32_FILTERABLE;

/// One corner of a tent, a rope or a person.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ThingVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// Metres on the cloth.
    pub uv: [f32; 2],
    /// Colour where the kind has none of its own, and how freely this point moves in the wind.
    pub color: [f32; 4],
    /// Kind (see [`kind`]), tint, seed, 0.
    pub kind: [f32; 4],
}

/// What a [`ThingVertex`] is made of.
pub mod kind {
    pub const CLOTH: f32 = 0.0;
    pub const ROPE: f32 = 1.0;
    pub const WOOD: f32 = 2.0;
    pub const STONE: f32 = 3.0;
    pub const BRASS: f32 = 4.0;
    pub const DARK: f32 = 5.0;
    pub const CLAY: f32 = 6.0;
    /// Uses its own colour.
    pub const PERSON: f32 = 7.0;
    /// The coat of an animal, in the colour of its corners.
    pub const FUR: f32 = 8.0;
    /// Sand that holds together: the crust of a dune, broken off.
    pub const SAND: f32 = 9.0;
}

#[derive(Clone, Debug, Default)]
pub struct Things {
    pub vertices: Vec<ThingVertex>,
    pub indices: Vec<u32>,
}

/// How the dunes look apart from their heights, ready for the card. Worked out by itself, so that it
/// can be done on another thread than the drawing.
#[derive(Clone, Debug, Default)]
pub struct Looks {
    pub state: Vec<u8>,
    pub flow: Vec<u8>,
}

impl Looks {
    /// `sun` points to the sun, see [`Baked`].
    pub fn of(d: &Dunes, sun: [f32; 3], wind: Blow) -> Self {
        Self::shaded(d, d, sun, wind)
    }

    /// The same, but the shade is that of `ground`: without the houses, say, that throw their own.
    pub fn shaded(d: &Dunes, ground: &Dunes, sun: [f32; 3], wind: Blow) -> Self {
        let n = d.side();
        // light travels away from the sun
        let shade = ground.shade((-sun[2]).atan2(-sun[0]), sun[1] / sun[0].hypot(sun[2]).max(1e-3));
        let plumes = d.plumes(wind);
        let state: Vec<[f32; 4]> = (0..n * n).map(|i| [d.air[i], d.pocket[i] - d.ground(i), d.slid[i], if d.sand[i] < 0.05 { -d.rock[i].min(4.0) } else { d.sand[i] }]).collect();
        let flow: Vec<[f32; 4]> = (0..n * n)
            .map(|i| {
                let [a, b] = d.push[i];
                [(b / a.max(0.4)).clamp(-0.9, 0.9), shade[i], plumes[i][0], plumes[i][1] - d.ground(i)]
            })
            .collect();
        let pack = |a| smaller(a, n).iter().flat_map(|a| bytemuck::cast_slice::<u16, u8>(&halves(a)).to_vec()).collect();
        Self { state: pack(state), flow: pack(flow) }
    }
}

/// A land of its own in place of dunes that repeat for ever: WGSL for the marked places of the
/// shaders, with a buffer and two pictures for it to read (bindings 17 to 19).
#[derive(Clone, Copy, Debug)]
pub struct Realm<'a> {
    /// For `land` in `look.wgsl`: `stature`, `ground`, `quick_height`, `REALM`, `dry`, `sun_past`, `night`.
    pub land: &'a str,
    /// Functions for the ground's own shader, and lines at its start, after its colour is known, where
    /// a corner of its mesh has got its height, and once it is lit (`o`).
    pub cover: &'a str,
    pub first: &'a str,
    pub colour: &'a str,
    pub level: &'a str,
    pub last: &'a str,
    pub numbers: &'a wgpu::Buffer,
    pub pictures: [&'a wgpu::TextureView; 2],
}

/// How the corners of [`Things`] lie in a buffer.
pub const THING_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout { array_stride: 64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4, 4 => Float32x4] };

/// The shader of [`Things`], for a [`Guest`] that draws more of them.
pub const THINGS: &str = include_str!("things.wgsl");

/// Puts `new` between the marks of `name`.
fn swap(src: &str, name: &str, new: &str) -> String {
    let (from, to) = (format!("//{{ {name}\n"), format!("//}} {name}\n"));
    match (src.find(&from), src.find(&to)) {
        (Some(a), Some(b)) => format!("{}{new}\n{}", &src[..a], &src[b + to.len()..]),
        _ => src.to_string(),
    }
}

/// What a pipeline of a [`Guest`] draws into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// The picture: colour (linear light) and metres from the eye in alpha; depth runs backwards.
    Scene,
    /// Added to the empty sky, before anything stands in front of it.
    Sky,
    /// The shadow map of the sun, and those of the sky (these read which one from group 1).
    Sun,
    Dome,
}

/// Something with pipelines of its own that stands in the same light. Group 0 is set already.
pub trait Guest {
    fn sky(&self, _pass: &mut wgpu::RenderPass<'_>) {}
    fn scene(&self, _pass: &mut wgpu::RenderPass<'_>) {}
    /// `dome` for the shadow maps of the sky.
    fn shadow(&self, _pass: &mut wgpu::RenderPass<'_>, _dome: bool) {}
}

struct Nobody;
impl Guest for Nobody {}

/// The eye.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub at: Vec3,
    pub to: Vec3,
    /// Upright angle of view, degrees.
    pub fov: f32,
}

/// What changes from picture to picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mood {
    pub exposure: f32,
    /// Haze of the clear air, 1/m near the ground.
    pub haze: f32,
    /// How much sand blows along the ground, 0 to 1 and more.
    pub blowing: f32,
    /// How hard cloth flaps, 0 to about 1.5.
    pub flap: f32,
    /// Sand lying on cloth, 0 to 1.
    pub dusty: f32,
    /// Seconds.
    pub time: f32,
    /// Metres the ripples and the blowing sand have gone.
    pub ripples_gone: f32,
    pub sand_gone: f32,
    /// Height of the ripples against a calm day's.
    pub ripple_height: f32,
    /// Colour of the sand (linear light): pale gold by default, `NAMIB` for old red sand.
    pub sand: [f32; 3],
}

/// A ball of dust: soft, thinning towards its edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Puff {
    pub at: Vec3,
    pub radius: f32,
    /// Thickness in the middle, 1/m.
    pub thick: f32,
    /// Any number: another ball, other billows.
    pub seed: f32,
}

/// The most balls of dust in one picture.
pub const PUFFS: usize = 96;

/// A whirlwind full of sand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twister {
    pub foot: Vec3,
    /// Of the core, metres.
    pub radius: f32,
    pub height: f32,
    /// How far its top hangs over, metres.
    pub lean: [f32; 2],
    /// 1/m.
    pub thick: f32,
}

/// Old sand, red with iron.
pub const NAMIB: [f32; 3] = [0.660, 0.262, 0.070];

impl Default for Mood {
    fn default() -> Self {
        Self { exposure: 0.5, haze: 0.00010, blowing: 0.5, flap: 0.4, dusty: 0.15, time: 0.0, ripples_gone: 0.0, sand_gone: 0.0, ripple_height: 1.0, sand: [0.600, 0.352, 0.168] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    vp: [[f32; 4]; 4],
    back: [[f32; 4]; 4],
    sun_vp: [[f32; 4]; 4],
    dome_vp: [[[f32; 4]; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    sun_c: [f32; 4],
    above: [f32; 4],
    side: [f32; 4],
    field: [f32; 4],
    drift: [f32; 4],
    wind: [f32; 4],
    storm: [[f32; 4]; 3],
    res: [f32; 4],
    ripple: [f32; 4],
    sand: [f32; 4],
}

fn half(v: f32) -> u16 {
    // rounds down and flushes the smallest numbers to 0, which is all a picture needs
    let b = v.clamp(-65000.0, 65000.0).to_bits();
    let (s, e, m) = ((b >> 16) & 0x8000, ((b >> 23) & 0xff) as i32 - 112, (b >> 13) & 0x3ff);
    if e <= 0 { s as u16 } else { (s | ((e as u32) << 10) | m) as u16 }
}

fn halves(a: &[[f32; 4]]) -> Vec<u16> {
    a.iter().flatten().map(|&v| half(v)).collect()
}

/// Every second cell's mean with its neighbours, down to one cell.
fn smaller<const K: usize>(first: Vec<[f32; K]>, n: usize) -> Vec<Vec<[f32; K]>> {
    let mut out = vec![first];
    let mut m = n;
    while m > 1 {
        let Some(a) = out.last() else { break };
        let h = m / 2;
        out.push((0..h * h).map(|i| {
            let (x, z) = (i % h * 2, i / h * 2);
            std::array::from_fn(|k| (a[z * m + x][k] + a[z * m + x + 1][k] + a[(z + 1) * m + x][k] + a[(z + 1) * m + x + 1][k]) * 0.25)
        }).collect());
        m = h;
    }
    out
}

fn upload(queue: &wgpu::Queue, t: &wgpu::Texture, level: u32, bytes: &[u8], w: u32, h: u32, per: u32) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: t, mip_level: level, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * per), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

/// Fills a square picture of half floats.
#[cfg(feature = "live")]
pub(crate) fn fill(queue: &wgpu::Queue, t: &wgpu::Texture, a: &[[f32; 4]]) {
    upload(queue, t, 0, bytemuck::cast_slice(&halves(a)), t.width(), t.height(), 8);
}

/// Fills a box of it: x from and up to, z from and up to.
#[cfg(feature = "live")]
pub(crate) fn fill_part(queue: &wgpu::Queue, t: &wgpu::Texture, [x0, x1, z0, z1]: [usize; 4], a: &[[f32; 4]]) {
    let (w, h) = ((x1 - x0) as u32, (z1 - z0) as u32);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d { x: x0 as u32, y: z0 as u32, z: 0 }, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&halves(a)),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

const CLOUDS: u64 = (3 + 2 * PUFFS as u64) * 16;

struct Targets {
    size: (u32, u32),
    scene: wgpu::TextureView,
    depth: wgpu::TextureView,
    air: wgpu::TextureView,
    air_bind: wgpu::BindGroup,
    finish_bind: wgpu::BindGroup,
}

pub struct Desert {
    samples: u32,
    globals: wgpu::Buffer,
    clouds: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    step_layout: wgpu::BindGroupLayout,
    /// Head of every shader.
    head: String,
    realm: Option<(wgpu::Buffer, [wgpu::TextureView; 2])>,
    scene_layout: wgpu::BindGroupLayout,
    finish_layout: wgpu::BindGroupLayout,
    samplers: [wgpu::Sampler; 3],
    land: wgpu::Texture,
    state: wgpu::Texture,
    flow: wgpu::Texture,
    drift: wgpu::Texture,
    views: Vec<wgpu::TextureView>,
    puff: wgpu::TextureView,
    sky: wgpu::Texture,
    sun_map: wgpu::TextureView,
    dome_map: wgpu::TextureView,
    dome_layers: Vec<wgpu::TextureView>,
    no_sun: wgpu::TextureView,
    no_dome: wgpu::TextureView,
    empty: wgpu::TextureView,
    bind: wgpu::BindGroup,
    bind_dark: wgpu::BindGroup,
    rings: wgpu::Buffer,
    ring_bind: wgpu::BindGroup,
    grid: (wgpu::Buffer, wgpu::Buffer, [std::ops::Range<u32>; 2]),
    things: Option<(wgpu::Buffer, wgpu::Buffer, u32)>,
    middle: Vec3,
    reach: f32,
    dome_done: bool,
    dome_bind: wgpu::BindGroup,
    pipes: [wgpu::RenderPipeline; 7],
    targets: Option<Targets>,
    storm: Option<Storm>,
    baked: Baked,
    field: (usize, f32, [f32; 2]),
    drift_at: [f32; 4],
    toward: f32,
    ripple_side: f32,
}

impl std::fmt::Debug for Desert {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Desert")
    }
}

fn whirl(i: u32) -> f32 {
    super::ripples::noise(i)
}

/// Smooth noise that repeats after `m` cells, for a picture `n` wide.
fn smooth(n: usize, m: usize, seed: u32) -> impl Fn(usize, usize, usize) -> f32 {
    move |x, y, z| {
        let at = |v: usize| {
            let t = v as f32 / n as f32 * m as f32;
            let f = t.fract();
            (t as usize % m, (t as usize + 1) % m, f * f * f * (f * (f * 6.0 - 15.0) + 10.0))
        };
        let ((x0, x1, a), (y0, y1, b), (z0, z1, c)) = (at(x), at(y), at(z));
        let d = |x: usize, y: usize, z: usize| whirl((x + m * (y + m * z)) as u32 ^ seed.wrapping_mul(0x9e37_79b9));
        let row = |y: usize, z: usize| d(x0, y, z) * (1.0 - a) + d(x1, y, z) * a;
        let sheet = |z: usize| row(y0, z) * (1.0 - b) + row(y1, z) * b;
        sheet(z0) * (1.0 - c) + sheet(z1) * c
    }
}

/// Round billows: how near the closest of a cloud of points is, at three sizes.
fn billows(n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n * n];
    for (m, share) in [(4usize, 0.55f32), (8, 0.30), (16, 0.15)] {
        let dot = |x: usize, y: usize, z: usize, k: u32| whirl(((x % m + m * (y % m + m * (z % m))) as u32 * 3 + k) ^ (m as u32) << 20);
        super::rows(&mut out, n * n, |z, sheet| {
            for (i, v) in sheet.iter_mut().enumerate() {
                let p = [i % n, i / n, z].map(|c| (c as f32 + 0.5) / n as f32 * m as f32);
                let c = p.map(|c| c as usize + m);
                let mut near = 9.0f32;
                for k in 0..27 {
                    let q = [c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1];
                    let d: f32 = (0..3).map(|a| (q[a] as f32 - m as f32 + dot(q[0], q[1], q[2], a as u32) - p[a]).powi(2)).sum();
                    near = near.min(d);
                }
                *v += share * (1.0 - near.sqrt()).clamp(0.0, 1.0);
            }
        });
    }
    let (lo, hi) = out.iter().fold((9.0f32, 0.0f32), |(a, b), &v| (a.min(v), b.max(v)));
    out.iter_mut().for_each(|v| *v = (*v - lo) / (hi - lo));
    out
}

impl Desert {
    /// `field` and `drift` are the sizes of the solvers' grids. `things` stand round `middle`,
    /// within `reach` metres. Draws into `target`; `samples` squared rays for each pixel.
    #[allow(clippy::too_many_lines)]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, field: usize, drift: usize, ripples: &Ripples, things: &Things, middle: Vec3, reach: f32) -> Self {
        Self::in_realm(device, queue, target, samples, field, drift, ripples, things, middle, reach, None)
    }

    /// The same on a land of its own.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn in_realm(device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, field: usize, drift: usize, ripples: &Ripples, things: &Things, middle: Vec3, reach: f32, realm: Option<&Realm<'_>>) -> Self {
        use wgpu::util::DeviceExt;
        let tex = |label: &str, w: usize, h: usize, d: u32, levels: u32, format, extra: wgpu::TextureUsages, dim| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: d },
                mip_level_count: levels,
                sample_count: 1,
                dimension: dim,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
        };
        let (d2, d3, dst, att) = (wgpu::TextureDimension::D2, wgpu::TextureDimension::D3, wgpu::TextureUsages::COPY_DST, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let levels = |n: usize| n.ilog2() + 1;
        let land = tex("dunes", field, field, 1, levels(field), wgpu::TextureFormat::R32Float, dst, d2);
        let state = tex("dunes state", field, field, 1, levels(field), HDR, dst, d2);
        let flow = tex("dunes flow", field, field, 1, levels(field), HDR, dst, d2);
        let drifts = tex("drift", drift, drift, 1, 1, HDR, dst, d2);
        // ripples with their slopes
        let n = ripples.n;
        let cell = ripples.size / n as f32;
        let h = |x: usize, z: usize| ripples.height[z % n * n + x % n];
        let tall = ripples.height.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-6);
        let first: Vec<[f32; 4]> = (0..n * n)
            .map(|i| {
                let (x, z) = (i % n, i / n);
                [h(x, z), (h(x + 1, z) - h(x + n - 1, z)) / (2.0 * cell), (h(x, z + 1) - h(x, z + n - 1)) / (2.0 * cell), (h(x, z) / tall * 1.8 - 0.35).clamp(0.0, 1.0)]
            })
            .collect();
        let ripple_t = tex("ripples", n, n, 1, levels(n), HDR, dst, d2);
        for (l, a) in smaller(first, n).iter().enumerate() {
            let w = (n >> l) as u32;
            upload(queue, &ripple_t, l as u32, bytemuck::cast_slice(&halves(a)), w, w, 8);
        }
        let n = 256;
        let kinds: Vec<Vec<f32>> = (0..4u32)
            .map(|k| {
                let parts: Vec<_> = [(8usize, 0.5f32), (16, 0.27), (32, 0.15), (64, 0.08)].iter().enumerate().map(|(i, &(m, s))| (smooth(n, m, 7 + k * 11 + i as u32), s)).collect();
                let a: Vec<f32> = (0..n * n).map(|i| parts.iter().map(|(f, s)| f(i % n, i / n, 0) * s).sum()).collect();
                // stretched to use the whole range evenly
                let mut order = a.clone();
                order.sort_by(f32::total_cmp);
                let (lo, hi) = (order[a.len() / 100], order[a.len() * 99 / 100]);
                a.iter().map(|v| (v - lo) / (hi - lo)).collect()
            })
            .collect();
        let noise_t = tex("noise", n, n, 1, levels(n), HDR, dst, d2);
        let quad: Vec<[f32; 4]> = (0..n * n).map(|i| std::array::from_fn(|k| kinds[k][i])).collect();
        for (l, a) in smaller(quad, n).iter().enumerate() {
            let w = (n >> l) as u32;
            upload(queue, &noise_t, l as u32, bytemuck::cast_slice(&halves(a)), w, w, 8);
        }
        let n = 64usize;
        let puff_t = tex("billows", n, n, n as u32, 5, wgpu::TextureFormat::R8Unorm, dst, d3);
        let mut a = billows(n);
        let mut m = n;
        for l in 0..5 {
            let bytes: Vec<u8> = a.iter().map(|v| (v * 255.0) as u8).collect();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &puff_t, mip_level: l, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(m as u32), rows_per_image: Some(m as u32) },
                wgpu::Extent3d { width: m as u32, height: m as u32, depth_or_array_layers: m as u32 },
            );
            let k = m / 2;
            a = (0..k * k * k)
                .map(|i| {
                    let (x, y, z) = (i % k * 2, i / k % k * 2, i / k / k * 2);
                    (0..8).map(|c| a[(z + c / 4) * m * m + (y + c / 2 % 2) * m + x + c % 2]).sum::<f32>() / 8.0
                })
                .collect();
            m = k;
        }
        let sky_t = tex("sky", sky::WIDE, sky::TALL, 1, 1, HDR, dst, d2);
        let sun_t = tex("sun map", 3072, 3072, 1, 1, DEPTH, att, d2);
        let dome_t = tex("dome maps", 1024, 1024, 4, 1, DEPTH, att, d2);
        let array = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let dome_layers = (0..4).map(|i| dome_t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: i, array_layer_count: Some(1), ..Default::default() })).collect();
        let no_sun = tex("no sun map", 1, 1, 1, 1, DEPTH, att, d2);
        let no_dome = tex("no dome maps", 1, 1, 4, 1, DEPTH, att, d2);
        let empty = tex("no storm", 1, 1, 1, 1, HDR, dst, d3).create_view(&Default::default());

        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: both, ty, count: None };
        let uni = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let pic = |view_dimension| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false };
        let dep = |view_dimension| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension, multisampled: false };
        let (v2, v3, va) = (wgpu::TextureViewDimension::D2, wgpu::TextureViewDimension::D3, wgpu::TextureViewDimension::D2Array);
        let mut slots = vec![entry(0, uni), entry(1, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)), entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering))];
        for b in 3..=12 {
            slots.push(entry(b, pic(if matches!(b, 9 | 11 | 12) { v3 } else { v2 })));
        }
        slots.extend([entry(16, uni), entry(13, dep(v2)), entry(14, dep(va)), entry(15, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison))]);
        if realm.is_some() {
            slots.extend([entry(17, uni), entry(18, pic(v2)), entry(19, pic(v2))]);
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("desert"), entries: &slots });
        let one = |label, e: &[wgpu::BindGroupLayoutEntry]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: e });
        let scene_layout = one("desert scene", &[entry(0, pic(v2))]);
        let finish_layout = one("desert finish", &[entry(0, pic(v2)), entry(1, pic(v2))]);
        let step_layout = one("desert ring", &[entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None })]);
        let sampler = |mode, compare, aniso| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: mode,
                address_mode_v: mode,
                address_mode_w: mode,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                compare,
                anisotropy_clamp: aniso,
                ..Default::default()
            })
        };
        let (rep, edge) = (wgpu::AddressMode::Repeat, wgpu::AddressMode::ClampToEdge);
        let samplers = [sampler(rep, None, 8), sampler(edge, None, 1), sampler(edge, Some(wgpu::CompareFunction::LessEqual), 1)];
        let uniform = |label, size| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let globals = uniform("desert", size_of::<Globals>() as u64);
        let clouds = uniform("small clouds", CLOUDS);
        let rings = uniform("desert rings", RING_ROOM * RINGS as u64);
        let dome_nr = uniform("desert dome", RING_ROOM * 4);
        for k in 0..4u32 {
            queue.write_buffer(&dome_nr, u64::from(k) * RING_ROOM, bytemuck::cast_slice(&[k, 0, 0, 0]));
        }
        let ring_of = |b: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("desert ring"),
                layout: &step_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: 0, size: std::num::NonZeroU64::new(16) }) }],
            })
        };
        let (ring_bind, dome_bind) = (ring_of(&rings), ring_of(&dome_nr));

        // the ring mesh, whole for the finest and with a hole for the others
        let side = 2 * HALF + 1;
        let verts: Vec<[f32; 2]> = (0..side * side).map(|i| [(i % side - HALF) as f32, (i / side - HALF) as f32]).collect();
        let hole = HALF / 2 - 3;
        let (mut index, mut parts) = (Vec::new(), Vec::new());
        for holed in [false, true] {
            let start = index.len() as u32;
            for z in 0..side - 1 {
                for x in 0..side - 1 {
                    let (a, b) = (x - HALF, z - HALF);
                    if holed && a >= -hole && a < hole && b >= -hole && b < hole {
                        continue;
                    }
                    let i = (z * side + x) as u32;
                    let s = side as u32;
                    index.extend([i, i + s, i + 1, i + 1, i + s, i + s + 1]);
                }
            }
            parts.push(start..index.len() as u32);
        }
        let buffer = |label, bytes: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage });
        let (vb, ib) = (wgpu::BufferUsages::VERTEX, wgpu::BufferUsages::INDEX);
        let grid = (buffer("ring", bytemuck::cast_slice(&verts), vb), buffer("ring index", bytemuck::cast_slice(&index), ib), [parts[0].clone(), parts[1].clone()]);
        let stock = (!things.indices.is_empty()).then(|| (buffer("things", bytemuck::cast_slice(&things.vertices), vb), buffer("things index", bytemuck::cast_slice(&things.indices), ib), things.indices.len() as u32));

        let (mut head, mut ground) = (include_str!("look.wgsl").to_string(), include_str!("ground.wgsl").to_string());
        if let Some(r) = realm {
            head = swap(&head, "land", r.land);
            ground = swap(&ground, "cover", r.cover).replace("//@ first", r.first).replace("//@ colour", r.colour).replace("//@ level", r.level).replace("//@ last", r.last);
        }
        let module = |label, src: &str| device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(format!("{head}\n{src}").into()) });
        let (m_ground, m_things, m_air, m_end) =
            (module("ground", &ground), module("things", THINGS), module("air", include_str!("air.wgsl")), module("finish", include_str!("finish.wgsl")));
        let grid_v = [wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x2] }];
        let thing_v = [THING_LAYOUT];
        let pipe = |m: &wgpu::ShaderModule, vs, fs: Option<&str>, format, second: Option<&wgpu::BindGroupLayout>, verts: &[wgpu::VertexBufferLayout<'_>], depth: Option<(wgpu::CompareFunction, i32)>| {
            let mut ls = vec![Some(&layout)];
            ls.extend(second.map(Some));
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(vs), bind_group_layouts: &ls, immediate_size: 0 });
            let targets = [Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })];
            let buffers: Vec<_> = verts.iter().cloned().map(Some).collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: m, entry_point: Some(vs), compilation_options: Default::default(), buffers: &buffers },
                primitive: Default::default(),
                depth_stencil: depth.map(|(c, bias)| wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(c),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState { constant: bias, slope_scale: bias as f32, clamp: 0.0 },
                }),
                multisample: Default::default(),
                fragment: fs.map(|f| wgpu::FragmentState { module: m, entry_point: Some(f), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let (near, close) = (Some((wgpu::CompareFunction::Greater, 0)), Some((wgpu::CompareFunction::Less, 1)));
        let pipes = [
            pipe(&m_ground, "vs_ground", Some("fs_ground"), HDR, Some(&step_layout), &grid_v, near),
            pipe(&m_things, "vs_things", Some("fs_things"), HDR, None, &thing_v, near),
            pipe(&m_things, "vs_sun", None, HDR, None, &thing_v, close),
            pipe(&m_things, "vs_dome", None, HDR, Some(&step_layout), &thing_v, close),
            pipe(&m_air, "vs_full", Some("fs_sky"), HDR, None, &[], None),
            pipe(&m_air, "vs_full", Some("fs_air"), HDR, Some(&scene_layout), &[], None),
            pipe(&m_end, "vs_full", Some("fs_finish"), target, Some(&finish_layout), &[], None),
        ];
        let views: Vec<_> = [&land, &state, &flow, &drifts, &ripple_t, &noise_t].iter().map(|t| t.create_view(&Default::default())).collect();
        let (puff, sky_view) = (puff_t.create_view(&Default::default()), sky_t.create_view(&Default::default()));
        let (sun_map, dome_map) = (sun_t.create_view(&Default::default()), array(&dome_t));
        let (no_sun, no_dome) = (no_sun.create_view(&Default::default()), array(&no_dome));
        let realm = realm.map(|r| (r.numbers.clone(), r.pictures.map(Clone::clone)));
        let make = |sun: &wgpu::TextureView, dome: &wgpu::TextureView| bind_all(device, &layout, [&globals, &clouds], &samplers, &views, &puff, &sky_view, [&empty, &empty], sun, dome, realm.as_ref());
        let (bind, bind_dark) = (make(&sun_map, &dome_map), make(&no_sun, &no_dome));
        let mut d = Self {
            samples,
            globals,
            clouds,
            scene_layout,
            finish_layout,
            samplers,
            land,
            state,
            flow,
            drift: drifts,
            views,
            puff,
            sky: sky_t,
            sun_map,
            dome_map,
            dome_layers,
            no_sun,
            no_dome,
            empty,
            bind,
            bind_dark,
            layout,
            step_layout,
            head,
            realm,
            rings,
            ring_bind,
            grid,
            things: stock,
            middle,
            reach,
            dome_done: false,
            dome_bind,
            pipes,
            targets: None,
            storm: None,
            baked: Sky { up: 0.6, around: 0.0, dust: 1.5 }.bake(),
            field: (field, 1.0, [0.0; 2]),
            drift_at: [0.0; 4],
            toward: 0.0,
            ripple_side: ripples.size,
        };
        d.set_sky(queue, &Sky { up: 0.6, around: 0.0, dust: 1.5 });
        d
    }

    /// The new sky; call [`Self::set_dunes`] after it, since the shade of the dunes moves too.
    pub fn set_sky(&mut self, queue: &wgpu::Queue, sky: &Sky) {
        self.baked = sky.bake();
        upload(queue, &self.sky, 0, bytemuck::cast_slice(&halves(&self.baked.pixels)), sky::WIDE as u32, sky::TALL as u32, 8);
    }

    /// A sky that is worked out already.
    pub fn set_baked(&mut self, queue: &wgpu::Queue, baked: Baked) {
        self.baked = baked;
        upload(queue, &self.sky, 0, bytemuck::cast_slice(&halves(&self.baked.pixels)), sky::WIDE as u32, sky::TALL as u32, 8);
    }

    /// Where the field lies and how the wind blows over it, for [`Self::set_surface`] and [`Self::set_looks`].
    pub fn set_field(&mut self, side: usize, cell: f32, corner: [f32; 2], toward: f32) {
        self.field = (side, cell, corner);
        self.toward = toward;
    }

    /// Heights by themselves, row by row.
    pub fn set_surface(&self, queue: &wgpu::Queue, height: &[f32]) {
        let n = self.land.width() as usize;
        assert_eq!(n * n, height.len(), "the land must keep the size the desert was made with");
        for (l, a) in smaller(height.iter().map(|&v| [v]).collect(), n).iter().enumerate() {
            let w = (n >> l) as u32;
            upload(queue, &self.land, l as u32, bytemuck::cast_slice(a), w, w, 4);
        }
    }

    /// The new state of the dunes, whose first corner lies at `corner` in the world.
    pub fn set_dunes(&mut self, queue: &wgpu::Queue, d: &Dunes, corner: [f32; 2], wind: Blow) {
        self.field = (d.side(), d.cell(), corner);
        self.toward = wind.toward;
        let looks = Looks::of(d, self.baked.sun, wind);
        self.set_heights(queue, d);
        self.set_looks(queue, &looks);
    }

    /// Only the heights, for dunes that glide from one state of the solver to the next.
    pub fn set_heights(&self, queue: &wgpu::Queue, d: &Dunes) {
        let n = d.side();
        assert_eq!(n as u32, self.land.width(), "the dunes must keep the size the desert was made with");
        let height: Vec<[f32; 1]> = (0..n * n).map(|i| [d.ground(i)]).collect();
        for (l, a) in smaller(height, n).iter().enumerate() {
            let w = (n >> l) as u32;
            upload(queue, &self.land, l as u32, bytemuck::cast_slice(a), w, w, 4);
        }
    }

    /// Everything but the heights.
    pub fn set_looks(&self, queue: &wgpu::Queue, looks: &Looks) {
        for (t, a) in [(&self.state, &looks.state), (&self.flow, &looks.flow)] {
            let (mut w, mut from) = (t.width(), 0);
            for l in 0..t.mip_level_count() {
                let to = from + (w * w * 8) as usize;
                let Some(bytes) = a.get(from..to) else { return };
                upload(queue, t, l, bytes, w, w, 8);
                (from, w) = (to, w / 2);
            }
        }
    }

    /// The same with another reach, metres.
    pub fn follow_within(&mut self, middle: Vec3, reach: f32) {
        self.reach = reach;
        self.follow(middle);
    }

    /// Moves the light and shade of the things along with someone.
    pub fn follow(&mut self, middle: Vec3) {
        self.middle = middle;
        self.dome_done = false;
    }

    /// The fine square of drifting sand round the camp: `d` holds the camp as rock and a layer of
    /// sand that was `level` metres deep before the wind began.
    pub fn set_drift(&mut self, queue: &wgpu::Queue, d: &Dunes, corner: [f32; 2], level: f32) {
        self.set_drift_part(queue, d, corner, level, [0, 0], [d.side(); 2]);
    }

    /// The same for the cells from `lo` up to `hi` alone; the rest must be there already.
    pub fn set_drift_part(&mut self, queue: &wgpu::Queue, d: &Dunes, corner: [f32; 2], level: f32, lo: [usize; 2], hi: [usize; 2]) {
        let n = d.side();
        let (w, h) = (hi[0].min(n).saturating_sub(lo[0]), hi[1].min(n).saturating_sub(lo[1]));
        if w * h == 0 {
            return;
        }
        let a: Vec<[f32; 4]> = (0..w * h)
            .map(|k| (lo[1] + k / w) * n + lo[0] + k % w)
            .map(|i| {
                let edge = |k: usize| (k.min(n - 1 - k) as f32 / (0.12 * n as f32)).min(1.0);
                let e = edge(i % n).min(edge(i / n));
                let e = e * e * (3.0 - 2.0 * e);
                [(d.sand[i] - level) * e, 1.0 + (d.air[i] - 1.0) * e, d.slid[i] * e, ((d.pocket[i] - d.ground(i)).max(0.0) * e).min(3.0)]
            })
            .collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.drift, mip_level: 0, origin: wgpu::Origin3d { x: lo[0] as u32, y: lo[1] as u32, z: 0 }, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&halves(&a)),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w as u32 * 8), rows_per_image: Some(h as u32) },
            wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
        );
        self.drift_at = [corner[0], corner[1], n as f32 * d.cell(), 1.0];
    }

    /// Takes the fine square away.
    pub fn no_drift(&mut self) {
        self.drift_at[3] = 0.0;
    }

    /// New shapes in place of the old ones.
    pub fn set_things(&mut self, device: &wgpu::Device, things: &Things) {
        use wgpu::util::DeviceExt;
        let buffer = |bytes: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("things"), contents: bytes, usage });
        self.things = (!things.indices.is_empty())
            .then(|| (buffer(bytemuck::cast_slice(&things.vertices), wgpu::BufferUsages::VERTEX), buffer(bytemuck::cast_slice(&things.indices), wgpu::BufferUsages::INDEX), things.indices.len() as u32));
        self.dome_done = false;
    }

    /// Dust in the air for the pictures to come: small balls of it, and a whirlwind. `time` turns it.
    pub fn set_clouds(&self, queue: &wgpu::Queue, puffs: &[Puff], twister: Option<&Twister>, time: f32) {
        let mut a = vec![[0.0f32; 4]; CLOUDS as usize / 16];
        a[0] = [puffs.len().min(PUFFS) as f32, time, 0.0, 0.0];
        if let Some(t) = twister {
            a[1] = [t.foot.x, t.foot.y, t.foot.z, t.radius];
            a[2] = [t.height, t.lean[0], t.lean[1], t.thick];
        }
        for (k, p) in puffs.iter().take(PUFFS).enumerate() {
            a[3 + k * 2] = [p.at.x, p.at.y, p.at.z, p.radius.max(0.01)];
            a[4 + k * 2] = [p.thick, p.seed, 0.0, 0.0];
        }
        queue.write_buffer(&self.clouds, 0, bytemuck::cast_slice(&a));
    }

    /// Starts a storm, or ends it.
    pub fn set_storm(&mut self, device: &wgpu::Device, spec: Option<StormSpec>) {
        self.storm = spec.map(|s| Storm::new(device, s, &self.land.create_view(&wgpu::TextureViewDescriptor { mip_level_count: Some(1), ..Default::default() })));
        self.rebind(device);
    }

    /// How thick its dust is, from here on: it thins out as the storm ends.
    pub fn set_storm_thick(&mut self, thick: f32) {
        if let Some(s) = &mut self.storm {
            s.spec.thick = thick;
        }
    }

    /// Lets the storm blow for `dt` seconds.
    pub fn blow_storm(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        let (n, cell, corner) = self.field;
        if let Some(s) = &mut self.storm {
            let parts = (dt / 0.5).ceil().max(1.0);
            for _ in 0..parts as usize {
                s.step(device, queue, dt / parts, corner, n as f32 * cell, self.baked.sun);
            }
        }
    }

    pub fn storm_seconds(&self) -> f32 {
        self.storm.as_ref().map_or(0.0, |s| s.clock)
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        let sky = self.sky.create_view(&Default::default());
        let dust = self.storm.as_ref().map_or([&self.empty, &self.empty], |s| [&s.air[0], &s.shine]);
        let make = |sun: &wgpu::TextureView, dome: &wgpu::TextureView| bind_all(device, &self.layout, [&self.globals, &self.clouds], &self.samplers, &self.views, &self.puff, &sky, dust, sun, dome, self.realm.as_ref());
        let (a, b) = (make(&self.sun_map, &self.dome_map), make(&self.no_sun, &self.no_dome));
        (self.bind, self.bind_dark) = (a, b);
    }

    fn resize(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let make = |label, w: u32, h: u32, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let (w, h) = (size.0 * self.samples, size.1 * self.samples);
        let (scene, depth, air) = (make("scene", w, h, HDR), make("depth", w, h, DEPTH), make("air", size.0.div_ceil(2), size.1.div_ceil(2), HDR));
        let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
        let air_bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("air"), layout: &self.scene_layout, entries: &[view(0, &scene)] });
        let finish_bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("finish"), layout: &self.finish_layout, entries: &[view(0, &scene), view(1, &air)] });
        self.targets = Some(Targets { size, scene, depth, air, air_bind, finish_bind });
    }

    /// A pipeline that shares the light of the desert: `source` is read after `look.wgsl`.
    pub fn pipeline(&self, device: &wgpu::Device, source: &str, vs: &str, fs: Option<&str>, buffers: &[wgpu::VertexBufferLayout<'_>], pass: Pass) -> wgpu::RenderPipeline {
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(vs), source: wgpu::ShaderSource::Wgsl(format!("{}\n{source}", self.head).into()) });
        let mut ls = vec![Some(&self.layout)];
        ls.extend((pass == Pass::Dome).then_some(Some(&self.step_layout)));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(vs), bind_group_layouts: &ls, immediate_size: 0 });
        let one = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let targets = [Some(wgpu::ColorTargetState { format: HDR, blend: (pass == Pass::Sky).then_some(wgpu::BlendState { color: one, alpha: one }), write_mask: wgpu::ColorWrites::ALL })];
        let buffers: Vec<_> = buffers.iter().cloned().map(Some).collect();
        let bias = i32::from(pass != Pass::Scene);
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(vs),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &m, entry_point: Some(vs), compilation_options: Default::default(), buffers: &buffers },
            primitive: Default::default(),
            depth_stencil: (pass != Pass::Sky).then(|| wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(if pass == Pass::Scene { wgpu::CompareFunction::Greater } else { wgpu::CompareFunction::Less }),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: bias, slope_scale: bias as f32, clamp: 0.0 },
            }),
            multisample: Default::default(),
            fragment: fs.map(|f| wgpu::FragmentState { module: &m, entry_point: Some(f), compilation_options: Default::default(), targets: if matches!(pass, Pass::Sun | Pass::Dome) { &[] } else { &targets } }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// Draws one picture of `size` pixels into `out`.
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, out: &wgpu::TextureView, size: (u32, u32), eye: &Eye, mood: &Mood) {
        self.draw_with(device, queue, enc, out, size, eye, mood, &Nobody);
    }

    /// The same with someone else's things in it.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_with(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, out: &wgpu::TextureView, size: (u32, u32), eye: &Eye, mood: &Mood, guest: &dyn Guest) {
        self.resize(device, size);
        let Some(t) = &self.targets else { return };
        let b = &self.baked;
        let sun = Vec3::from(b.sun);
        let half = (eye.fov.to_radians() * 0.5).tan();
        // reversed depth: 1 at the near plane, 0 at the end of the world
        let (near, aspect) = (0.05, size.0 as f32 / size.1 as f32);
        let proj = Mat4::from_cols(Vec4::new(1.0 / (half * aspect), 0.0, 0.0, 0.0), Vec4::new(0.0, 1.0 / half, 0.0, 0.0), Vec4::new(0.0, 0.0, 0.0, -1.0), Vec4::new(0.0, 0.0, near, 0.0));
        let vp = proj * rh_look(eye.at, eye.to - eye.at);
        let down = |dir: Vec3, r: f32| {
            let q = Mat4::from_cols(Vec4::new(1.0 / r, 0.0, 0.0, 0.0), Vec4::new(0.0, 1.0 / r, 0.0, 0.0), Vec4::new(0.0, 0.0, -1.0 / (4.0 * r), 0.0), Vec4::new(0.0, 0.0, 0.0, 1.0));
            q * rh_look(self.middle + dir * 2.0 * r, -dir)
        };
        let dome: [[[f32; 4]; 4]; 4] = std::array::from_fn(|k| {
            let a = k as f32 * std::f32::consts::TAU / 3.0 + 0.5;
            let dir = if k == 0 { Vec3::new(0.02, 1.0, 0.03) } else { Vec3::new(a.cos() * 0.82, 0.57, a.sin() * 0.82) };
            down(dir.normalize(), self.reach).to_cols_array_2d()
        });
        let (n, cell, corner) = self.field;
        let mut storm = [[0.0; 4]; 3];
        if let Some(s) = &self.storm {
            storm = s.place();
        }
        let c = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let g = Globals {
            vp: vp.to_cols_array_2d(),
            back: vp.inverse().to_cols_array_2d(),
            sun_vp: down(sun, self.reach).to_cols_array_2d(),
            dome_vp: dome,
            eye: [eye.at.x, eye.at.y, eye.at.z, mood.time],
            sun: c(b.sun, b.sun[1] / b.sun[0].hypot(b.sun[2]).max(1e-3)),
            sun_c: c(b.sun_color, mood.haze),
            above: c(b.above, mood.exposure),
            side: c(b.side, mood.dusty),
            field: [n as f32 * cell, cell, corner[0], corner[1]],
            drift: self.drift_at,
            wind: [self.toward.cos(), self.toward.sin(), mood.blowing, mood.ripples_gone],
            storm,
            res: [size.0 as f32, size.1 as f32, self.samples as f32, 2.0 * half / (size.1 * self.samples) as f32],
            ripple: [self.ripple_side, mood.ripple_height, mood.sand_gone, mood.flap],
            sand: c(mood.sand, 0.0),
        };
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&g));
        let high = (eye.at.y - self.middle.y).abs();
        for k in 0..RINGS {
            // from high up the finest rings are smaller than a pixel: start wider
            let cell = FINEST * (1 << k) as f32 * (1 << ((high / 12.0).max(1.0).log2() as u32).min(5)) as f32;
            let snap = |v: f32| (v / (2.0 * cell)).round() * 2.0 * cell;
            queue.write_buffer(&self.rings, k as u64 * RING_ROOM, bytemuck::cast_slice(&[snap(eye.at.x), snap(eye.at.z), cell, HALF as f32]));
        }
        let shadow = |enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, k: Option<u32>| {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                ..Default::default()
            });
            if let Some((v, i, n)) = &self.things {
                p.set_pipeline(&self.pipes[if k.is_some() { 3 } else { 2 }]);
                p.set_bind_group(0, &self.bind_dark, &[]);
                if let Some(k) = k {
                    p.set_bind_group(1, &self.dome_bind, &[k * RING_ROOM as u32]);
                }
                p.set_vertex_buffer(0, v.slice(..));
                p.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..*n, 0, 0..1);
            }
            p.set_bind_group(0, &self.bind_dark, &[]);
            if let Some(k) = k {
                p.set_bind_group(1, &self.dome_bind, &[k * RING_ROOM as u32]);
            }
            guest.shadow(&mut p, k.is_some());
        };
        shadow(enc, &self.sun_map, None);
        if !self.dome_done {
            for (k, v) in self.dome_layers.iter().enumerate() {
                shadow(enc, v, Some(k as u32));
            }
        }
        let color = |view, load| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } });
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("sky"), color_attachments: &[color(&t.scene, clear)], ..Default::default() });
            p.set_pipeline(&self.pipes[4]);
            p.set_bind_group(0, &self.bind, &[]);
            p.draw(0..3, 0..1);
            guest.sky(&mut p);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("desert"),
                color_attachments: &[color(&t.scene, wgpu::LoadOp::Load)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &t.depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                ..Default::default()
            });
            p.set_bind_group(0, &self.bind, &[]);
            guest.scene(&mut p);
            if let Some((v, i, n)) = &self.things {
                p.set_pipeline(&self.pipes[1]);
                p.set_vertex_buffer(0, v.slice(..));
                p.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..*n, 0, 0..1);
            }
            p.set_pipeline(&self.pipes[0]);
            p.set_vertex_buffer(0, self.grid.0.slice(..));
            p.set_index_buffer(self.grid.1.slice(..), wgpu::IndexFormat::Uint32);
            for k in 0..RINGS {
                p.set_bind_group(1, &self.ring_bind, &[(k as u64 * RING_ROOM) as u32]);
                p.draw_indexed(self.grid.2[usize::from(k > 0)].clone(), 0, 0..1);
            }
        }
        for (view, pipe, second) in [(&t.air, 5, &t.air_bind), (out, 6, &t.finish_bind)] {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("air and finish"), color_attachments: &[color(view, clear)], ..Default::default() });
            p.set_pipeline(&self.pipes[pipe]);
            p.set_bind_group(0, &self.bind, &[]);
            p.set_bind_group(1, second, &[]);
            p.draw(0..3, 0..1);
        }
        self.dome_done = true;
    }

    pub fn light(&self) -> &Baked {
        &self.baked
    }
}

fn rh_look(at: Vec3, to: Vec3) -> Mat4 {
    let f = to.normalize_or(Vec3::NEG_Z);
    let r = f.cross(if f.y.abs() > 0.999 { Vec3::X } else { Vec3::Y }).normalize();
    let u = r.cross(f);
    Mat4::from_cols(Vec4::new(r.x, u.x, -f.x, 0.0), Vec4::new(r.y, u.y, -f.y, 0.0), Vec4::new(r.z, u.z, -f.z, 0.0), Vec4::new(-r.dot(at), -u.dot(at), f.dot(at), 1.0))
}

fn bind_all(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    [globals, clouds]: [&wgpu::Buffer; 2],
    samplers: &[wgpu::Sampler; 3],
    views: &[wgpu::TextureView],
    puff: &wgpu::TextureView,
    sky: &wgpu::TextureView,
    dust: [&wgpu::TextureView; 2],
    sun: &wgpu::TextureView,
    dome: &wgpu::TextureView,
    realm: Option<&(wgpu::Buffer, [wgpu::TextureView; 2])>,
) -> wgpu::BindGroup {
    let sampler = |binding, s| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::Sampler(s) };
    let mut e = vec![wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }, wgpu::BindGroupEntry { binding: 16, resource: clouds.as_entire_binding() }, sampler(1, &samplers[0]), sampler(2, &samplers[1]), sampler(15, &samplers[2])];
    let all = views.iter().chain([puff, sky, dust[0], dust[1], sun, dome]);
    let view = |(binding, v)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
    e.extend((3..).zip(all).map(view));
    if let Some((numbers, pictures)) = realm {
        e.push(wgpu::BindGroupEntry { binding: 17, resource: numbers.as_entire_binding() });
        e.extend((18..).zip(pictures).map(view));
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("desert"), layout, entries: &e })
}
