//! wgpu renderer for the showcase: shadow map, HDR opaque pass (sky, terrain,
//! roads, buildings, instanced vegetation/sea life), clear glass, waterfall
//! FluidFlux falls, refractive water with Beer-Lambert absorption,
//! underwater medium with god rays, bloom, ACES grade, supersampling.
#![allow(deprecated)]

#[path = "ocean.rs"]
pub mod ocean;
#[path = "visbuf.rs"]
pub mod visbuf;
#[path = "static_clusters.rs"]
mod static_clusters;

use crate::mesh::{mat, Instance, Mesh, Vertex};
use crate::play::{DynDraw, OverlayPass, PlayFrame, TexturedDraw};
use crate::scene::Scene;
use crate::steps::{self, Step};
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use bevy_math::{Mat3, Mat4, Vec2, Vec3};
use rayon::prelude::*;
use wgpu::util::DeviceExt;

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SHADOW_SIZE: u32 = 4096;
/// The views' exposures were set for the old ACES grade; the AgX curve has a
/// brighter mid-tone, so scale them once here.
const EXPOSURE_AGX: f32 = 0.80;

/// Near plane of every view (m, reverse-Z, no far plane).
const NEAR: f32 = 0.25;

/// One camera view.
#[derive(Clone, Debug)]
pub struct View {
    pub name: String,
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub time: f32,
    /// Centre and radius of the area the shadow map covers.
    pub shadow_center: Vec3,
    pub shadow_radius: f32,
    pub exposure: f32,
}

/// Name of the view from a driver's own eyes.
pub const AT_THE_WHEEL: &str = "at the wheel";
/// The same for eyes behind a weapon.
pub const IN_HAND: &str = "in hand";

impl View {
    /// Nothing nearer than this is drawn (m). The driver's own arms are, and a
    /// weapon with the hands on it.
    fn near(&self) -> f32 {
        if self.name == AT_THE_WHEEL || self.name == IN_HAND { 0.05 } else { NEAR }
    }
}

// ============================================================================
// [alive] time of day, weather, wet surfaces, night lights, ground marks.
// Owned by the play/weather* worker. The sky / cloud / sea shading reads
// these only as parameters (common.wgsl `alive_*` functions).
// ============================================================================

/// Lamps lit per frame (nearest the camera), see [`Env::night`].
pub const ALIVE_LAMPS: usize = 24;

/// Lighting environment of a frame: the key light (sun by day, moon by
/// night), sky / ambient levels, cloud cover, wetness, rain, wind, lightning.
/// [`Env::default`] is the island's fixed 09:00 clear morning (the look the
/// static views were tuned for).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Env {
    /// Unit vector toward the key light (sun, or the moon at night).
    pub sun_dir: Vec3,
    /// Key light intensity (5.2 = clear morning sun).
    pub sun_intensity: f32,
    /// Key light colour.
    pub sun_color: Vec3,
    /// Multiplies the view exposure (eye adaptation at night / in storms).
    pub exposure: f32,
    /// Sky radiance multiplier (1 by day, ~0.005 at night).
    pub sky_scale: f32,
    /// Sky / fog / cloud tint (grey under overcast and rain).
    pub sky_tint: Vec3,
    /// Ambient (sky dome + ground bounce) multiplier.
    pub ambient: f32,
    /// Light on the cloud deck (sunlit 1 .. dark storm / night).
    pub cloud_light: f32,
    /// 0 day .. 1 night: stars, lit windows, street lamps.
    pub night: f32,
    /// Unit vector toward the moon.
    pub moon_dir: Vec3,
    /// Cloud coverage (`params.z`, 0.42 = fair weather cumulus).
    pub cloud_cover: f32,
    /// Extra coverage (`atmo.z`).
    pub cloud_boost: f32,
    /// Fog / aerial density multiplier.
    pub fog: f32,
    /// Surface wetness 0..1 (darker porous ground, glossier everything).
    pub wet: f32,
    /// Standing water on roads and paving 0..1.
    pub puddles: f32,
    /// Rain rate 0..1 (puddle ripples).
    pub rain: f32,
    /// Wind (m/s, xz) for grass, palms and rain.
    pub wind: Vec2,
    /// Lightning flash 0..1.
    pub flash: f32,
    /// Transient point lights (muzzle flashes): `[x, y, z, intensity]`,
    /// intensity 0 = off. Lit through the lamp slots, by day too.
    pub point_lights: [[f32; 4]; 2],
    /// How far a wide view is bent like a panorama (0 = straight lines everywhere): the sides
    /// are not stretched, upright lines stay upright.
    pub bend: f32,
    /// Bank of a physically mounted camera, in radians.
    pub camera_roll: f32,
}

impl Default for Env {
    fn default() -> Self {
        Self {
            sun_dir: sun_dir(),
            sun_intensity: 5.2,
            sun_color: Vec3::new(1.0, 0.93, 0.83),
            exposure: 1.0,
            sky_scale: 1.0,
            sky_tint: Vec3::ONE,
            ambient: 1.0,
            cloud_light: 1.0,
            night: 0.0,
            moon_dir: Vec3::new(-0.4, 0.5, -0.77).normalize(),
            cloud_cover: 0.42,
            cloud_boost: -0.03,
            fog: 1.0,
            wet: 0.0,
            puddles: 0.0,
            rain: 0.0,
            wind: Vec2::new(GRASS_WIND.x, GRASS_WIND.z),
            flash: 0.0,
            point_lights: [[0.0; 4]; 2],
            bend: 0.0,
            camera_roll: 0.0,
        }
    }
}

/// A mark pressed into the ground this frame (footprint, tyre rut, skid).
/// Applied to the renderer's `GroundDeformField` (foreplay-render
/// `mst_ground_system`) around the camera; marks relax and fade over time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundStamp {
    pub pos: Vec3,
    pub radius: f32,
    /// Depth pressed in (m); 0 for a pure skid mark (compaction only).
    pub depth: f32,
    pub vel: Vec2,
    /// Soft ground (wet sand, mud, snow) holds deeper, longer marks.
    pub soft: bool,
}

/// Side of the ground-mark window (m) and its recentring step.
const DEFORM_SIZE: f32 = 24.0;
const DEFORM_SNAP: f32 = 4.0;
/// Cells per side of the deform buffer (the field's own grid).
const DEFORM_RES: usize = 256;
/// Rows for the player's veins behind the ground marks (skin.wgsl `SKIN_VEINS`):
/// one buffer, because some devices allow very few.
const VEIN_ROWS: usize = 32768;
/// Rows after them for the wrinkles of each of [`WRINKLED`] people (`SKIN_CREASES`).
const CREASE_ROWS: usize = 49_152;
/// How many people in a picture can have wrinkles of their own.
pub const WRINKLED: usize = 4;

/// Light points from every emissive (`mat::EMISSIVE`) vertex cluster of the
/// static scene and the instanced props (street lamps, wall lanterns, the
/// harbour lamp posts, the lighthouse): `[x, y, z, strength]`.
fn alive_lamp_lights(scene: &Scene) -> Vec<[f32; 4]> {
    use std::collections::BTreeMap;
    let mut cells: BTreeMap<(i32, i32, i32), (Vec3, f32, f32)> = BTreeMap::new();
    let mut add = |p: Vec3, c: [f32; 4]| {
        let k = ((p.x / 2.0).floor() as i32, (p.y / 2.0).floor() as i32, (p.z / 2.0).floor() as i32);
        let e = cells.entry(k).or_insert((Vec3::ZERO, 0.0, 0.0));
        e.0 += p;
        e.1 += 1.0;
        e.2 += (c[0] + c[1] + c[2]) / 3.0;
    };
    for v in scene.content.opaque.vertices.iter().filter(|v| v.mat == mat::EMISSIVE) {
        add(Vec3::from(v.pos), v.color);
    }
    for set in &scene.content.instanced {
        let em: Vec<&Vertex> = set.mesh.vertices.iter().filter(|v| v.mat == mat::EMISSIVE).collect();
        if em.is_empty() {
            continue;
        }
        let c = em.iter().map(|v| Vec3::from(v.pos)).sum::<Vec3>() / em.len() as f32;
        let col = em.iter().map(|v| v.color).fold([0.0; 4], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], 0.0]).map(|x| x / em.len() as f32);
        for inst in &set.instances {
            add(inst.matrix().transform_point3(c), col);
        }
    }
    cells
        .values()
        .filter(|(_, n, glow)| *n > 0.0 && glow / n > 0.5)
        .map(|(sum, n, glow)| {
            let p = *sum / *n;
            // a lantern's warm pool: brighter heads light a wider circle
            [p.x, p.y, p.z, (glow / n / 4.0).clamp(0.4, 2.0)]
        })
        .collect()
}

/// The `ALIVE_LAMPS` lamps nearest the camera (biased to those in front).
fn alive_pick_lamps(all: &[[f32; 4]], eye: Vec3, fwd: Vec3, on: f32, transient: &[[f32; 4]]) -> ([[f32; 4]; ALIVE_LAMPS], usize) {
    let mut out = [[0.0; 4]; ALIVE_LAMPS];
    // transient lights (muzzle flashes) take the first slots, day or night
    let mut k = 0;
    for l in transient.iter().filter(|l| l[3] > 0.0) {
        out[k] = *l;
        k += 1;
    }
    if on <= 0.01 {
        return (out, k);
    }
    let mut v: Vec<(f32, [f32; 4])> = all
        .iter()
        .filter_map(|l| {
            let d = Vec3::new(l[0], l[1], l[2]) - eye;
            let dist = d.length();
            (dist < 140.0).then(|| (dist * if d.dot(fwd) < -8.0 { 2.5 } else { 1.0 }, *l))
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = (v.len() + k).min(ALIVE_LAMPS);
    for (o, (_, l)) in out[k..].iter_mut().zip(v.iter()) {
        *o = [l[0], l[1], l[2], l[3] * on];
    }
    (out, n)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    shadow_mat: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    screen: [f32; 4],
    params: [f32; 4],
    tunnel: [f32; 4],
    tunnel2: [f32; 4],
    dome0: [f32; 4],
    dome1: [f32; 4],
    extent: [f32; 4],
    grade: [f32; 4],
    shadow_near: [[f32; 4]; 4],
    cascade: [f32; 4],
    post: [f32; 4],
    lens: [f32; 4],
    atmo: [f32; 4],
    // ---- [alive] time of day / weather block (common.wgsl `Globals.alive*`)
    alive: [[f32; 4]; 6],
    lamps: [[f32; 4]; ALIVE_LAMPS],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
    m: [[f32; 4]; 4],
    n: [[f32; 4]; 3],
    tint: [f32; 4],
}

impl InstanceRaw {
    fn from(inst: &Instance) -> Self {
        let m = inst.matrix();
        Self::from_mat(m, inst.tint, inst.phase)
    }
    fn from_mat(m: Mat4, tint: [f32; 3], phase: f32) -> Self {
        let nm = Mat3::from_mat4(m).inverse().transpose();
        Self {
            m: m.to_cols_array_2d(),
            n: [nm.x_axis.extend(0.0).to_array(), nm.y_axis.extend(0.0).to_array(), nm.z_axis.extend(0.0).to_array()],
            tint: [tint[0], tint[1], tint[2], phase],
        }
    }
    fn identity() -> Self {
        Self::from_mat(Mat4::IDENTITY, [1.0; 3], 0.0)
    }
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    count: u32,
    /// Its fragments may be thrown away (leaves, ground cover, fading roof tiles).
    cutout: bool,
    /// It has real leaves: many layers of them, so their depth is drawn first, like cutouts.
    leaves: bool,
    /// It holds [`shade_of`] vertices, for `p_shade` alone.
    shade: bool,
}

/// What a mesh needs before it is shaded.
#[derive(Clone, Copy, PartialEq)]
enum Layers {
    Solid,
    /// Depth first, by its triangles alone.
    Leaves,
    /// Depth first, cut out by a texture.
    Cutout,
}

impl Layers {
    fn of(m: &GpuMesh) -> Self {
        if m.cutout {
            Self::Cutout
        } else if m.leaves {
            Self::Leaves
        } else {
            Self::Solid
        }
    }
}

struct DrawnGround {
    origin: Vec2,
    cell: f32,
    nx: usize,
    height: Vec<f32>,
}

impl DrawnGround {
    /// Include the actually drawn heights, including openings in the cave
    /// and tunnel cells, in the key for the submerged geometry filter.
    fn visibility_key(&self, mesh_key: u64) -> u64 {
        use crate::cave::file::hash;
        let key = hash(mesh_key, b"drawn-ground-low-v1");
        let key = hash(key, &(self.nx as u64).to_le_bytes());
        let key = hash(key, bytemuck::cast_slice(&[self.origin.x, self.origin.y, self.cell]));
        hash(key, bytemuck::cast_slice(&self.height))
    }

    /// Lowest corner of the cell at this place: the drawn triangles are never below it.
    fn low(&self, x: f32, z: f32) -> f32 {
        let q = (Vec2::new(x, z) - self.origin) / self.cell;
        let (i, j) = (q.x.floor(), q.y.floor());
        if i < 0.0 || j < 0.0 || i as usize + 1 >= self.nx || (j as usize + 2) * self.nx > self.height.len() {
            return f32::NEG_INFINITY;
        }
        let k = j as usize * self.nx + i as usize;
        self.height[k].min(self.height[k + 1]).min(self.height[k + self.nx]).min(self.height[k + self.nx + 1])
    }
}

#[derive(Clone, Copy)]
struct CullKey {
    pos: Vec3,
    rad: f32,
    jitter_sq: f32,
}

struct GpuSet {
    name: String,
    mesh: GpuMesh,
    /// Neighbours stand together: see [`GpuSet::hoods`]. Empty for static sets (`static_raw` holds them).
    instances: Vec<Instance>,
    /// Compact 20-byte per-instance cull key (`pos`, `rad`, precomputed `jitter`), aligned with `hoods`.
    cull: Vec<CullKey>,
    /// Precomputed `InstanceRaw::from(inst)` for static sets (`swim.is_empty() && float.is_none()`).
    static_raw: Vec<InstanceRaw>,
    hoods: Vec<crate::cull::Hood>,
    radius: f32,
    max_dist: f32,
    casts_shadow: bool,
    /// Drawn from this many metres on, and up to that many ([`InstancedSet::far`]).
    step: [f32; 2],
    /// Town dressing (PCG plants and props): per-view culling goes through the
    /// engine's foliage culler (`gpu_foliage_cull`, CPU parity path): frustum
    /// sphere test, distance and LOD tier. `Some(max_tier)`.
    foliage: Option<(Vec<foreplay_render::gpu_foliage_cull::GpuFoliageInstance>, usize)>,
    /// Boats and buoys ride the sea: hull half length / half beam (m).
    float: Option<Vec2>,
    /// How each instance swims, if they do ([`InstancedSet::swim`]).
    swim: Vec<crate::mesh::Swim>,
}

impl GpuSet {
    /// Puts neighbours together in the lists and precomputes static cull tables.
    fn gather(mut self) -> Self {
        let things: Vec<(Vec3, f32)> = self
            .instances
            .iter()
            .enumerate()
            .map(|(i, inst)| {
                let own = self.foliage.as_ref().map_or(0.0, |(f, _)| f[i].bounding_radius());
                (inst.pos, (self.radius * inst.scale.max_element()).max(own))
            })
            .collect();
        let (order, hoods) = crate::cull::hoods(&things);
        self.hoods = hoods;
        self.instances = crate::cull::put(&self.instances, &order);
        if let Some((f, _)) = &mut self.foliage {
            *f = crate::cull::put(f, &order);
        }
        if !self.swim.is_empty() {
            self.swim = crate::cull::put(&self.swim, &order);
        }
        self.cull = self
            .instances
            .iter()
            .map(|inst| {
                let j = instance_jitter(inst.phase);
                CullKey {
                    pos: inst.pos,
                    rad: self.radius * inst.scale.max_element(),
                    jitter_sq: j * j,
                }
            })
            .collect();
        if self.swim.is_empty() && self.float.is_none() {
            self.static_raw = self.instances.iter().map(InstanceRaw::from).collect();
            self.instances = Vec::new();
        } else {
            self.static_raw = Vec::new();
        }
        self
    }
}

/// A floating hull's pose on the rendered sea (`ocean::SeaSurface`): heave
/// from the mean of five hull points, pitch and roll from bow-stern and
/// port-starboard differences (the hull's own averaging low-passes chop).
fn float_on_sea(sea: &ocean::SeaSurface, inst: &Instance, half: Vec2, t: f32) -> Instance {
    let fwd = Vec2::new(inst.yaw.sin(), inst.yaw.cos());
    let side = Vec2::new(fwd.y, -fwd.x);
    let c = Vec2::new(inst.pos.x, inst.pos.z);
    let h = |q: Vec2| sea.height_fast(q.x, q.y, t);
    let (hc, hb, hs) = (h(c), h(c + fwd * half.x), h(c - fwd * half.x));
    let (hp, hn) = (h(c + side * half.y), h(c - side * half.y));
    let mut out = *inst;
    out.pos.y = inst.pos.y + hc * 0.4 + (hb + hs + hp + hn) * 0.15;
    out.tilt.x = inst.tilt.x - ((hb - hs) / (2.0 * half.x)).atan();
    out.tilt.y = inst.tilt.y + ((hp - hn) / (2.0 * half.y)).atan();
    out
}

/// Sizes of internal render targets kept alive at once (dynamic resolution
/// steps between a few sizes; captures use one).
const TARGET_CACHE: usize = 3;
/// Live play prepares the FluidFlux falls only within this distance (m) of the pool.
const FALLS_LIVE_RADIUS: f32 = 420.0;

/// Every per-size render target of a frame plus the bind groups that depend
/// only on them, created once per internal size (see `Renderer::targets`).
struct Targets {
    iw: u32,
    ih: u32,
    hdr: wgpu::Texture,
    depth: wgpu::Texture,
    scene_c: wgpu::Texture,
    opaque_d: wgpu::Texture,
    scene_d: wgpu::Texture,
    _hdr2: wgpu::Texture,
    _bloom: [wgpu::Texture; 2],
    v_hdr: wgpu::TextureView,
    v_hdr2: wgpu::TextureView,
    v_depth: wgpu::TextureView,
    v_scene_c: wgpu::TextureView,
    v_opaque_d: wgpu::TextureView,
    v_b1: wgpu::TextureView,
    v_b2: wgpu::TextureView,
    bg_shadowpass: wgpu::BindGroup,
    bg_shadow_near: wgpu::BindGroup,
    bg_main: wgpu::BindGroup,
    bg_ao: wgpu::BindGroup,
    bg_med: wgpu::BindGroup,
    bg_br: wgpu::BindGroup,
    bg_h: wgpu::BindGroup,
    bg_v: wgpu::BindGroup,
    bg_f: wgpu::BindGroup,
}

impl Targets {
    fn new(r: &Renderer, iw: u32, ih: u32) -> Self {
        let usage_rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let hdr = r.tex2d("hdr", iw, ih, HDR, usage_rt);
        let hdr2 = r.tex2d("hdr2", iw, ih, HDR, usage_rt);
        let depth = r.tex2d("depth", iw, ih, DEPTH, usage_rt);
        let scene_c = r.tex2d("scene copy", iw, ih, HDR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let scene_d = r.tex2d("scene depth copy", iw, ih, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT);
        let opaque_d = r.tex2d("opaque depth", iw, ih, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT);
        let (bw, bh) = ((iw / 4).max(1), (ih / 4).max(1));
        let bloom1 = r.tex2d("bloom1", bw, bh, HDR, usage_rt);
        let bloom2 = r.tex2d("bloom2", bw, bh, HDR, usage_rt);
        let v = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (v_hdr, v_hdr2, v_depth, v_scene_c, v_scene_d, v_opaque_d, v_b1, v_b2) = (v(&hdr), v(&hdr2), v(&depth), v(&scene_c), v(&scene_d), v(&opaque_d), v(&bloom1), v(&bloom2));
        let dd = &r.dummy_depth_view;
        Self {
            bg_shadowpass: r.main_bg(&r.dummy_depth_array, &v_scene_c, &v_scene_d),
            bg_shadow_near: r.main_bg_with(&r.globals_near, &r.dummy_depth_array, &v_scene_c, &v_scene_d),
            bg_main: r.main_bg(&r.shadow_view, &v_scene_c, &v_scene_d),
            bg_ao: r.post_bg(&v_hdr, &v_depth, &v_b2, &v_opaque_d),
            bg_med: r.post_bg(&v_hdr2, &v_depth, &v_b2, dd),
            bg_br: r.post_bg(&v_hdr, dd, &v_b2, dd),
            bg_h: r.post_bg(&v_b1, dd, &v_hdr2, dd),
            bg_v: r.post_bg(&v_b2, dd, &v_hdr2, dd),
            bg_f: r.post_bg(&v_hdr, &v_depth, &v_b1, dd),
            iw,
            ih,
            hdr,
            depth,
            scene_c,
            opaque_d,
            scene_d,
            _hdr2: hdr2,
            _bloom: [bloom1, bloom2],
            v_hdr,
            v_hdr2,
            v_depth,
            v_scene_c,
            v_opaque_d,
            v_b1,
            v_b2,
        }
    }
}

/// Where a play frame goes (see [`Renderer::render_play`]).
#[derive(Debug)]
pub struct PlayTarget<'a> {
    /// Colour view to grade into; must be a non-sRGB format.
    pub view: &'a wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    /// Internal resolution scale (dynamic resolution): the scene renders at
    /// `width * render_scale` and the grade upscales. 1.0 = native.
    pub render_scale: f32,
}

/// What one play frame cost.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlayStats {
    /// Internal render size.
    pub internal: (u32, u32),
    /// Dynamic draws issued.
    pub draws: u32,
    /// Vertices streamed through the per-frame buffer (new `Arc`s).
    pub streamed_vertices: u32,
    /// Vertices of which only place and normal were sent.
    pub moved_vertices: u32,
    /// Meshes uploaded to their own buffers this frame.
    pub uploads: u32,
    /// CPU time to encode and submit (ms).
    pub cpu_ms: f32,
}

#[derive(Clone, Copy)]
enum DynSrc {
    Cached(usize),
    Stream { first: u32, count: u32, base: i32 },
    /// Posed on the GPU: the bind mesh's index buffer over the skinner's vertices at `base`.
    Skinned { key: usize, base: i32 },
    /// Put together on the GPU: its place in `DynCache::moved`.
    Moved(usize),
}

struct DynItem {
    src: DynSrc,
    /// Index into `PlayFrame.textured` for imported models (None = island material draw).
    tex: Option<usize>,
    /// World-space bounds centre and radius.
    pos: Vec3,
    radius: f32,
    /// How many metres one unit of the mesh is.
    scale: f32,
    /// Its vertices may be moved this far without anybody seeing it, in metres.
    cell: f32,
}

struct DynEntry {
    /// Keeps the allocation (and so the pointer key) unique while cached.
    _weak: Weak<Mesh>,
    gpu: Option<GpuMesh>,
    last: u64,
    streak: u32,
    center: Vec3,
    radius: f32,
    /// [`crate::gpu_move::look_of`] of a streamed mesh.
    look: Option<u64>,
    /// Its triangles for the distance, when it has buffers of its own.
    far: crate::far::Far,
}

/// A mesh that is drawn in this many frames on end gets buffers of its own. People and their clothes
/// are made anew every few frames, and are not worth it.
const KEPT_FROM: u32 = 5;

impl DynEntry {
    /// One that is still somebody's stays for ~2 s unseen when it has buffers of its own. One that
    /// nobody has any more can never be drawn again: a frame's worth of clothes is 10 MB.
    fn stays(&self, frame: u64) -> bool {
        self._weak.strong_count() > 0 && self.last + if self.gpu.is_some() && self.streak >= 2 { 240 } else { 2 } > frame
    }
}

/// GPU side of `PlayFrame.draws`.
#[derive(Default)]
struct DynCache {
    frame: u64,
    meshes: HashMap<usize, DynEntry>,
    items: Vec<DynItem>,
    stream_vb: Option<(wgpu::Buffer, u64)>,
    stream_ib: Option<(wgpu::Buffer, u64)>,
    inst: Option<(wgpu::Buffer, u64)>,
    streamed_vertices: u32,
    uploads: u32,
    /// Texture bind group of each textured item (by item order), this frame.
    tex_groups: Vec<Option<Arc<wgpu::BindGroup>>>,
    /// The GPU skinner's posed vertices this frame.
    skin_vb: Option<wgpu::Buffer>,
    /// Meshes of which only places and normals were sent, and the vertices made of them.
    moved: Vec<crate::gpu_move::Moved>,
    moved_vb: Option<wgpu::Buffer>,
    /// Reused per-frame scratch buffers for `prepare_dyn` (cleared before returning).
    scratch_inst: Vec<InstanceRaw>,
    scratch_streamed: Vec<Arc<Mesh>>,
    scratch_moved: Vec<Arc<Mesh>>,
    scratch_groups: Vec<Option<Arc<wgpu::BindGroup>>>,
}

impl DynCache {
    /// How many corners `it` is drawn with where `cell` metres do not show.
    fn corners(&self, it: &DynItem, cell: f32) -> u32 {
        // `it.cell` holds for shadows too: they fall near what throws them, as small in the picture
        let cell = it.cell.max(cell) / it.scale;
        let far = |f: &crate::far::Far, whole: u32| f.step(cell).map_or(whole, |s| s.count);
        match it.src {
            DynSrc::Stream { count, .. } => count,
            DynSrc::Moved(at) => far(&self.moved[at].far, self.moved[at].count),
            DynSrc::Cached(key) | DynSrc::Skinned { key, .. } => self.meshes.get(&key).and_then(|e| Some(far(&e.far, e.gpu.as_ref()?.count))).unwrap_or(0),
        }
    }
}

/// One imported texture on the GPU (keyed by `Arc` pointer).
struct TexEntry {
    _weak: Weak<image::RgbaImage>,
    view: wgpu::TextureView,
    last: u64,
}

/// GPU copies of `TexturedDraw` textures and their bind groups.
#[derive(Default)]
struct TexCache {
    tex: HashMap<(usize, bool), TexEntry>,
    groups: HashMap<[usize; 3], (Arc<wgpu::BindGroup>, u64)>,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    globals: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    height_view: wgpu::TextureView,
    masks_view: wgpu::TextureView,
    atlas_view: wgpu::TextureView,
    rock_alb_view: wgpu::TextureView,
    rock_dat_view: wgpu::TextureView,
    ground_alb_view: wgpu::TextureView,
    ground_dat_view: wgpu::TextureView,
    wall_alb_view: wgpu::TextureView,
    wall_dat_view: wgpu::TextureView,
    sampler_repeat: wgpu::Sampler,
    /// Both cascades as a depth array (layer 0 wide, layer 1 near).
    shadow_view: wgpu::TextureView,
    /// Per-layer views: render targets, and layer 0 for the FluidFlux spray.
    shadow_layers: [wgpu::TextureView; 2],
    dummy_depth_view: wgpu::TextureView,
    dummy_depth_array: wgpu::TextureView,
    /// Globals copy whose shadow_mat is the near cascade (near shadow pass only).
    globals_near: wgpu::Buffer,
    sampler_linear: wgpu::Sampler,
    sampler_clamp: wgpu::Sampler,
    sampler_shadow: wgpu::Sampler,
    p_sky: wgpu::RenderPipeline,
    /// The sky where nothing was drawn (after everything solid).
    p_sky_last: wgpu::RenderPipeline,
    /// The ground's depth alone, before anything is shaded.
    p_terrain_depth: wgpu::RenderPipeline,
    p_terrain: wgpu::RenderPipeline,
    p_terrain_shadow: wgpu::RenderPipeline,
    p_object: wgpu::RenderPipeline,
    /// `p_object` for meshes that throw no fragment away, so that hidden ones are never shaded.
    p_object_solid: wgpu::RenderPipeline,
    /// Cutouts' depth alone, then the shading of what is seen of them.
    p_cutout_z: [wgpu::RenderPipeline; 2],
    /// Real leaves need no texture for their depth.
    p_leaf_depth: wgpu::RenderPipeline,
    p_object_shadow: wgpu::RenderPipeline,
    p_object_shadow_solid: wgpu::RenderPipeline,
    /// [`shade_of`] vertices into a shadow map.
    p_shade: wgpu::RenderPipeline,
    /// The sea only (the same reason as `p_object_solid`).
    p_sea: wgpu::RenderPipeline,
    p_water: wgpu::RenderPipeline,
    /// The curl of the surf beach (`ocean::breaker`), and its sheet: corners, triangles, how many.
    p_curl: wgpu::RenderPipeline,
    curl: (wgpu::Buffer, wgpu::Buffer, u32),
    p_curl_spray: wgpu::RenderPipeline,
    /// Ray-traced water reflections (TLAS of terrain + opaque content + roads), when supported.
    water_rt: Option<crate::water_rt::WaterRt>,
    ocean: ocean::SeaOcean,
    /// CPU mirror of the sea surface (boats, buoys).
    sea: ocean::SeaSurface,
    p_glass: wgpu::RenderPipeline,
    p_glass_under: wgpu::RenderPipeline,
    p_glass_over: wgpu::RenderPipeline,
    p_medium: wgpu::RenderPipeline,
    p_ao: wgpu::RenderPipeline,
    p_bright: wgpu::RenderPipeline,
    p_blur_h: wgpu::RenderPipeline,
    p_blur_v: wgpu::RenderPipeline,
    terrain: GpuMesh,
    terrain_geometry: [f32; 3],
    statics: Vec<GpuMesh>,
    /// Cluster bounds of `statics[0]` (town, harbour, props) for per-view
    /// frustum + normal-cone culling in the main pass.
    static_clusters: StaticClusters,
    /// Simpler shapes of `statics[0]` for the wide shadow map, when the visibility buffer made them.
    wide_statics: Option<(GpuMesh, StaticClusters)>,
    geographic_roads: Option<StaticClusters>,
    /// Nanite-style visibility-buffer path for `statics[0]` (`FP_VISBUF=1` / `--visbuf`).
    visbuf: Option<visbuf::VisbufStatic>,
    glass: GpuMesh,
    inland_water: GpuMesh,
    sets: Vec<GpuSet>,
    /// Heights of the drawn ground, for the skyline; `FP_SKYLINE=1` skips what hills hide.
    ground: DrawnGround,
    skyline: bool,
    identity_inst: wgpu::Buffer,
    tunnel: [f32; 4],
    tunnel2: [f32; 4],
    domes: [[f32; 4]; 2],
    falls_fx: Option<crate::falls_fx::FallsFx>,
    /// Tryst step 1: Iguazu draws the falls' spray in this frame (the clumps and long strands).
    /// (In a cell: the frame is encoded through a shared borrow.)
    /// Loose drops of the clear falls, made the first time they are chosen.
    clear_drops: Option<std::cell::RefCell<foreplay_tryst::falls::FallsRenderer>>,
    /// The simulated falls, likewise.
    thread_falls: Option<std::cell::RefCell<foreplay_tryst::falls::FallsRenderer>>,
    tryst_spray: Option<std::cell::RefCell<crate::tryst::TrystSpray>>,
    tryst_floor: Option<std::cell::RefCell<crate::tryst_floor::TrystFloor>>,
    /// What the player chose; the parts above are made when first chosen.
    graphics: crate::settings::GraphicsSettings,
    tryst_ground: iguazu::HeightField,
    tryst_common: String,
    /// Live play keeps the falls particles across frames, keyed by the render
    /// targets they were built for (`FP_FALLS_REBUILD=1` rebuilds every frame).
    falls_live: Option<(usize, crate::falls_fx::FallsFrame)>,
    /// Live play: what of every set is seen and casts shadows, one list after
    /// the other. Written anew each frame, larger when it is short.
    inst_buf: Option<wgpu::Buffer>,
    pool_center: Vec3,
    bg_ocean: wgpu::BindGroup,
    post_mod: wgpu::ShaderModule,
    pl_post: wgpu::PipelineLayout,
    final_pipes: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    target_cache: Vec<Arc<Targets>>,
    out_cache: Vec<(u32, u32, Arc<wgpu::Texture>, wgpu::TextureView)>,
    readback_pool: crate::show::ReadbackPool,
    sea_cache: Option<([i32; 4], GpuMesh)>,
    dyn_cache: DynCache,
    staging: crate::staging::Staging,
    /// Turns the finished frame to the newest mouse sample; `None` until a host asks.
    pub late_look: Option<crate::late_look::LateLook>,
    skinner: crate::gpu_skin::GpuSkinner,
    mover: crate::gpu_move::Mover,
    /// Far things are drawn with fewer triangles ([`crate::far`]).
    pub(crate) far: bool,
    /// GPU timestamps between passes (`FP_GPU_TIMES=1`).
    gpu_timer: Option<crate::gpu_timer::GpuTimer>,
    /// The picture handed out last had taken its mouse sample before the wait for it began.
    pub late_early: bool,
    /// That picture was already complete when the wait for it would have begun.
    pub readback_early: bool,
    /// The copy the next [`Self::render_play`] ends with, and the submission it went in.
    play_copy: Option<PlayCopy>,
    play_index: Option<wgpu::SubmissionIndex>,
    /// `FP_NUDGE=1`: an empty submission follows each frame, to see whether a driver starts
    /// the last submission only when another one comes.
    nudge: bool,
    /// `name=ms` per GPU span of the last read frame.
    pub last_gpu_times: Option<String>,
    /// Triangles submitted last live frame: main view, shadow, near shadow
    /// (instanced sets and dynamic draws; static meshes not counted).
    pub last_tris: [u64; 3],
    /// Instances drawn last live frame: main view, shadow, near shadow.
    pub last_instances: [u32; 3],
    /// Live play: the wide shadow map's centre, sun and radius when it was
    /// last drawn, and how many frames ago. It is reused (not redrawn) for up
    /// to `FP_SHADOW_EVERY` frames (default 4) while the sun and the centre
    /// barely move; the near cascade still redraws every frame.
    shadow_cache: Option<(Vec3, Vec3, f32, u32)>,
    hud: Option<crate::play::hud::HudRenderer>,
    tex_bgl: wgpu::BindGroupLayout,
    tex_cache: TexCache,
    /// 1x1 defaults: flat normal, white metal-rough (factors apply as-is).
    tex_flat_normal: wgpu::TextureView,
    tex_white: wgpu::TextureView,
    sampler_tex: wgpu::Sampler,
    p_tex: wgpu::RenderPipeline,
    p_tex_shadow: wgpu::RenderPipeline,
    p_tex_blend: wgpu::RenderPipeline,
    /// Live play steps the ocean incrementally (`SeaOcean::advance_to`).
    /// Off = every frame re-warms deterministically for `View.time` (scripted
    /// captures). Captures through `render()` are always deterministic.
    pub live_ocean: bool,
    /// Stats of the last `render_play` call.
    pub last_play_stats: PlayStats,
    /// Where the last `render_play_image` spent its time (ms): waiting for the GPU
    /// to finish the frame and the readback copy, and copying the pixels out.
    pub last_readback_ms: (f32, f32),
    /// Skip the pixel copy in `render_play_image` (still submit and wait), to test
    /// whether reading the mapped buffer is what costs the time.
    pub skip_readback_copy: bool,
    /// `render_play_image` returns the previous frame's pixels while this
    /// frame renders (one frame of latency, CPU and GPU overlap). Live hosts
    /// turn it on; captures keep it off.
    pub pipelined_readback: bool,
    /// Copy the picture out in a submission of its own (`FP_READBACK_SPLIT=1`).
    readback_split: bool,
    pending_read: Option<PendingRead>,
    /// Where the last live `encode_frame` spent its CPU time (ms): ocean + sea,
    /// culling, falls particles (0 when off or far), everything else, and the
    /// `queue.submit` of the frame; plus whether the falls ran.
    pub last_encode_ms: ([f32; 7], bool),
    /// Per-blade ground foliage (None with `GRASS_OFF`).
    grass: Option<GrassPass>,
    /// Trample spheres `(centre, radius)` bending the grass this frame
    /// (`PlayFrame::trample`; captures leave it empty).
    pub trample: Vec<(Vec3, f32)>,
    // ---- [alive]
    /// Time of day and weather of the next frame (`PlayFrame::env`; static
    /// captures keep the default 09:00 clear morning).
    pub env: Env,
    /// Ground marks to press in on the next frame (`PlayFrame::ground_stamps`).
    pub ground_stamps: Vec<GroundStamp>,
    alive_lamps: Vec<[f32; 4]>,
    caves: Vec<Arc<crate::cave::IslandCave>>,
    deform: Option<foreplay_render::mst_ground_system::GroundDeformField>,
    deform_buf: wgpu::Buffer,
    /// The veins in `deform_buf`.
    veins: Option<crate::play::skin::VeinTable>,
    /// The wrinkles in `deform_buf`, by place.
    creases: [Option<Arc<foreplay_persona::aging::CreaseTable>>; WRINKLED],
    /// Last uploaded `w.face` per wrinkle slot, for dirty-skipping unchanged uploads.
    last_face: [Option<[[f32; 4]; 4]>; WRINKLED],
    /// Reusable scratch buffer for 12 Hz ground-deform cell uploads.
    deform_cells: Vec<[f32; 4]>,
    deform_t: Option<f32>,
    deform_sent: f32,
}

/// Ground foliage: the engine's scatter system fed by the island's cover field.
struct GrassPass {
    gpu: foreplay_render::mst_ground_system::GroundFoliageScatterGpu,
    field: crate::grassfield::GrassField,
    stream: crate::grassfield::GrassStream,
    pipeline: wgpu::RenderPipeline,
    /// The blades' depth alone, then the shading of what is seen (see `p_cutout_z`).
    seen: [wgpu::RenderPipeline; 2],
    /// Resident instances per species after the last stream update.
    resident: [u32; 4],
}

/// Wind for the ground foliage gust waves (m/s, xz): a steady onshore breeze.
const GRASS_WIND: Vec3 = Vec3::new(4.6, 0.0, -3.4);

fn shader_src(part: &str, lay: &crate::layout::Layout) -> String {
    // FP_SHADER_DIR=<dir> reads the .wgsl sources at run time (shader iteration
    // without a rebuild); otherwise the built-in copies are used
    let dir = std::env::var("FP_SHADER_DIR").ok();
    let src = |name: &str, builtin: &'static str| -> String {
        dir.as_ref().and_then(|d| std::fs::read_to_string(std::path::Path::new(d).join(name)).ok()).unwrap_or_else(|| builtin.to_string())
    };
    if part == "visbuf_indexed" {
        // fixed-function visibility-buffer raster: needs `enable primitive_index;` first
        return format!("enable primitive_index;\n{}\n{}", shader_src("scene", lay), src("visbuf_indexed.wgsl", include_str!("shaders/visbuf_indexed.wgsl")));
    }
    let common = src("common.wgsl", include_str!("shaders/common.wgsl")) + &crate::cave::IslandCave::wgsl(&crate::cave::IslandCave::all(lay)) + &crate::sea_door::SeaDoor::wgsl(lay);
    // footprint of the tiered boulder cascade (its ledges shade as wet mossy rock)
    let c = &lay.cascade;
    let cas = format!(
        "const CASCADE_BOX = vec4f({:.2}, {:.2}, {:.2}, {:.2});\nconst CASCADE_Y = vec2f({:.2}, {:.2});",
        c.x_lo - 4.0,
        c.edge_z - 1.0,
        c.x_hi + 4.0,
        c.edge_z + 19.0,
        crate::layout::POOL_LEVEL + 0.3,
        crate::layout::LAKE_LEVEL - 1.0
    );
    let body = match part {
        "scene" => {
            // per-blade ground foliage: mst_ground_system bindings (groups 1, 2) and wind/trample math
            let gf = foreplay_render::mst_ground_system::ground_foliage_bindings_wgsl(1, 2);
            let motion = foreplay_render::mst_ground_system::GROUND_FOLIAGE_MOTION_WGSL;
            return format!(
                "{common}\n{cas}\n{}\n{}\n{}\n{gf}\n{motion}\n{}\n{}",
                foreplay_quarry::ROCK_LOOK_WGSL.to_owned() + foreplay_reef::REEF_LOOK_WGSL,
                foreplay_caves::CAVE_LOOK_WGSL.to_owned() + foreplay_wetness::WET_LOOK_WGSL + foreplay_causeway::ROAD_LIVE_WGSL + foreplay_soil::SOIL_LOOK_WGSL + matsynth::solid::TOOLS_WGSL + &crate::play::cloth::wgsl(),
                src("scene.wgsl", concat!(include_str!("shaders/scene.wgsl"), "\n", include_str!("shaders/skin.wgsl"))) + foreplay_persona::aging::CREASES_WGSL + foreplay_persona::finished::HAIR_WGSL + foreplay_fauna::fur::FUR_WGSL,
                src("grass.wgsl", include_str!("shaders/grass.wgsl")),
                src("visbuf.wgsl", include_str!("shaders/visbuf.wgsl"))
            );
        }
        "common" => String::new(),
        "water" => src("water.wgsl", include_str!("shaders/water.wgsl")) + "\n" + &src("breaker.wgsl", include_str!("shaders/breaker.wgsl")),
        "textured" => foreplay_rail::look::pile_wgsl() + &src("textured.wgsl", include_str!("shaders/textured.wgsl")),
        _ => format!("{}\n{}", src("post.wgsl", include_str!("shaders/post.wgsl")), src("grade.wgsl", include_str!("shaders/grade.wgsl"))),
    };
    format!("{common}\n{cas}\n{body}")
}

/// One-off meshes share a buffer up to this many vertices in a frame; beyond it each gets its own.
/// The people of a full harbour come to more than half of it.
const STREAM_VERTICES: usize = 1 << 20;

/// Writes `parts` one after the other. There are tens of megabytes of people in a frame, so the
/// shared threads copy them side by side.
const MAX_CONE_COS: f32 = -0.999_135_15; // 3.1_f32.cos()

/// Exact algebraic equivalent of
/// `dot_over_dist > (cos_half.acos() + (rad / dist).min(1.0).asin() + pad).min(3.1).cos()`
/// using precomputed `(cos_half, sin_half)` to avoid per-instance `acos`/`asin`/`cos`.
#[inline]
fn sphere_cone_cos_threshold(cos_half: f32, sin_half: f32, s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    let c = (1.0 - s * s).max(0.0).sqrt();
    let cos_sum = cos_half * c - sin_half * s;
    let sin_sum = sin_half * c + cos_half * s;
    if (sin_sum <= 0.0 && cos_sum < 0.0) || cos_sum <= MAX_CONE_COS {
        MAX_CONE_COS
    } else {
        cos_sum
    }
}

#[inline]
fn sphere_in_cone(dot: f32, dist: f32, rad: f32, cos_half: f32, sin_half: f32) -> bool {
    dist < rad * 2.0 + 2.0 || dot / dist > sphere_cone_cos_threshold(cos_half, sin_half, rad / dist)
}

/// Sqrt-free, division-free, branchless equivalent of [`sphere_in_cone`] for standard cameras (`cos_half >= 0`).
#[inline]
fn sphere_in_cone_sq(dot: f32, dist_sq: f32, rad: f32, cos_half: f32, sin_half: f32) -> bool {
    let close = rad * 2.0 + 2.0;
    if cos_half >= 0.0 {
        let lhs = dot + sin_half * rad;
        (dist_sq < close * close) | ((lhs > 0.0) & (lhs * lhs > (cos_half * cos_half) * (dist_sq - rad * rad)))
    } else {
        dist_sq < close * close || sphere_in_cone(dot, dist_sq.sqrt(), rad, cos_half, sin_half)
    }
}

#[inline]
fn pad_cone(cos_half: f32, sin_half: f32, pad_rad: f32) -> (f32, f32) {
    let (sp, cp) = pad_rad.sin_cos();
    let cos_p = cos_half * cp - sin_half * sp;
    let sin_p = sin_half * cp + cos_half * sp;
    if (sin_p <= 0.0 && cos_p < 0.0) || cos_p <= MAX_CONE_COS {
        (MAX_CONE_COS, (1.0 - MAX_CONE_COS * MAX_CONE_COS).max(0.0).sqrt())
    } else {
        (cos_p, sin_p)
    }
}

#[inline]
fn instance_jitter(phase: f32) -> f32 {
    1.0 + 0.14 * (phase * 7.0).sin()
}

#[inline]
fn face_dirty(slot: &mut Option<[[f32; 4]; 4]>, face: &[[f32; 4]; 4]) -> bool {
    if slot.as_ref().is_some_and(|prev| bytemuck::bytes_of(prev) == bytemuck::bytes_of(face)) {
        false
    } else {
        *slot = Some(*face);
        true
    }
}

struct FrameEnv {
    #[cfg(not(test))]
    hoods_on: bool,
    falls_on: bool,
    #[cfg(not(test))]
    falls_rebuild: bool,
    tryst_log: bool,
    count_log: bool,
    play_profile: bool,
    grass_stats: bool,
    debug_deform: bool,
    #[cfg(not(test))]
    shadow_every: u32,
    post_no_near: bool,
    post_no_ao: bool,
    #[cfg(not(test))]
    shade_hidden: bool,
    #[cfg(not(test))]
    cutout_z: bool,
    cluster_stats: bool,
    bench_static: Option<u32>,
}

impl FrameEnv {
    fn from_env() -> Self {
        Self {
            #[cfg(not(test))]
            hoods_on: !std::env::var("FP_HOODS").is_ok_and(|v| v == "0"),
            falls_on: std::env::var("FP_FALLS").map_or(true, |v| v != "0")
                && std::env::var_os("FALLS_DRY").is_none(),
            #[cfg(not(test))]
            falls_rebuild: std::env::var_os("FP_FALLS_REBUILD").is_some(),
            tryst_log: std::env::var_os("FP_TRYST_LOG").is_some(),
            count_log: std::env::var_os("FP_COUNT").is_some(),
            play_profile: std::env::var_os("PLAY_PROFILE").is_some(),
            grass_stats: std::env::var_os("GRASS_STATS").is_some(),
            debug_deform: std::env::var_os("FP_DEBUG_DEFORM").is_some(),
            #[cfg(not(test))]
            shadow_every: std::env::var("FP_SHADOW_EVERY")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(4)
                .max(1),
            post_no_near: std::env::var_os("POST_NO_NEAR").is_some(),
            post_no_ao: std::env::var_os("POST_NO_AO").is_some(),
            #[cfg(not(test))]
            shade_hidden: std::env::var("FP_SHADE_HIDDEN").is_ok_and(|v| v != "0"),
            #[cfg(not(test))]
            cutout_z: std::env::var("FP_CUTOUT_Z").map_or(true, |v| v != "0"),
            cluster_stats: std::env::var_os("FP_CLUSTER_STATS").is_some(),
            bench_static: std::env::var("FP_BENCH_STATIC").ok().and_then(|s| s.parse::<u32>().ok()),
        }
    }

    #[inline]
    fn hoods_on(&self) -> bool {
        #[cfg(test)]
        {
            !std::env::var("FP_HOODS").is_ok_and(|v| v == "0")
        }
        #[cfg(not(test))]
        {
            self.hoods_on
        }
    }

    #[inline]
    fn falls_rebuild(&self) -> bool {
        #[cfg(test)]
        {
            std::env::var_os("FP_FALLS_REBUILD").is_some()
        }
        #[cfg(not(test))]
        {
            self.falls_rebuild
        }
    }

    #[inline]
    fn shadow_every(&self) -> u32 {
        #[cfg(test)]
        {
            std::env::var("FP_SHADOW_EVERY")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(4)
                .max(1)
        }
        #[cfg(not(test))]
        {
            self.shadow_every
        }
    }

    #[inline]
    fn shade_hidden(&self) -> bool {
        #[cfg(test)]
        {
            std::env::var("FP_SHADE_HIDDEN").is_ok_and(|v| v != "0")
        }
        #[cfg(not(test))]
        {
            self.shade_hidden
        }
    }

    #[inline]
    fn cutout_z(&self) -> bool {
        #[cfg(test)]
        {
            std::env::var("FP_CUTOUT_Z").map_or(true, |v| v != "0")
        }
        #[cfg(not(test))]
        {
            self.cutout_z
        }
    }
}

#[inline]
fn frame_env() -> &'static FrameEnv {
    static ENV: std::sync::OnceLock<FrameEnv> = std::sync::OnceLock::new();
    ENV.get_or_init(FrameEnv::from_env)
}

fn copy_all(out: wgpu::WriteOnly<'_, [u8]>, parts: &[&[u8]]) {
    const PIECE: usize = 1 << 20;
    /// A part of the buffer that one thread writes.
    struct Here<'a>(wgpu::WriteOnly<'a, [u8]>);
    // SAFETY: plain bytes, and each part has one owner (`split_at`): it is as good as a `&mut [u8]`.
    unsafe impl Send for Here<'_> {}
    let mut rest = out;
    let mut jobs = Vec::new();
    for piece in parts.iter().flat_map(|p| p.chunks(PIECE)) {
        let (here, after) = rest.split_at(piece.len());
        jobs.push((Here(here), piece));
        rest = after;
    }
    crate::workers::each_mut(&mut jobs, |_, (here, piece)| here.0.slice(..).copy_from_slice(piece));
}

/// Hands over what was uploaded so far and waits until the GPU has it, which frees the copies
/// kept for it. Loading makes gigabytes of them, more than a driver may want to map at once.
fn settle(device: &wgpu::Device, queue: &wgpu::Queue) {
    queue.submit([]);
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
}

/// On integrated Metal, mapping the primary buffers writes directly to
/// unified memory. Other adapters retain wgpu's normal staging path.
fn can_share_geometry(backend: wgpu::Backend, kind: wgpu::DeviceType, features: wgpu::Features) -> bool {
    backend == wgpu::Backend::Metal && kind == wgpu::DeviceType::IntegratedGpu &&
        features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
}

pub(crate) fn static_upload_usage(device: &wgpu::Device) -> wgpu::BufferUsages {
    let info = device.adapter_info();
    if can_share_geometry(info.backend, info.device_type, device.features()) {
        wgpu::BufferUsages::MAP_WRITE
    } else {
        wgpu::BufferUsages::empty()
    }
}

fn upload_mesh(device: &wgpu::Device, m: &Mesh, label: &str) -> GpuMesh {
    upload_with_usage(device, m, label, wgpu::BufferUsages::empty())
}

/// Decide both material flags in one pass over the interleaved vertices.
fn material_flags(vertices: &[Vertex]) -> (bool, bool) {
    let (mut cutout, mut leaves) = (false, false);
    for v in vertices {
        cutout |= CUTOUT_MATS.contains(&v.mat);
        leaves |= v.mat == mat::LEAF;
        if cutout && leaves {
            break;
        }
    }
    (cutout, leaves)
}

fn upload_with_usage(device: &wgpu::Device, m: &Mesh, label: &str, extra: wgpu::BufferUsages) -> GpuMesh {
    let (cutout, leaves) = material_flags(&m.vertices);
    let verts: &[Vertex] = if m.vertices.is_empty() { &[Vertex { pos: [0.0; 3], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], color: [0.0; 4], mat: 0, aux: 0.0, wind: 0.0, ao: 0.0 }] } else { &m.vertices };
    let idx: &[u32] = if m.indices.is_empty() { &[0, 0, 0] } else { &m.indices };
    GpuMesh {
        vb: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(verts), usage: wgpu::BufferUsages::VERTEX | extra }),
        ib: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(idx), usage: wgpu::BufferUsages::INDEX | extra }),
        count: if m.indices.is_empty() { 0 } else { m.indices.len() as u32 },
        cutout,
        leaves,
        shade: false,
    }
}

/// What a mesh that stands still needs to cast a shadow: where its corners are and how far the
/// wind moves them, each once however many surfaces meet there. A quarter of the bytes of a
/// [`Vertex`]. None for shapes whose shadow needs more (holes in leaves, swimmers).
fn shade_of(m: &Mesh) -> Option<(Vec<[f32; 4]>, Vec<u32>)> {
    if m.indices.is_empty() || m.vertices.iter().any(|v| matches!(v.mat, mat::FOLIAGE | mat::SKIN | mat::HAIR | mat::SWIMMER | 24)) {
        return None;
    }
    let mut corners = Vec::new();
    let mut known: HashMap<[u32; 4], u32> = HashMap::with_capacity(m.vertices.len() / 2);
    let new: Vec<u32> = m
        .vertices
        .iter()
        .map(|v| {
            // in these the weight means something else (`transform` in scene.wgsl)
            let wind = if matches!(v.mat, mat::CAVE | mat::PERSON_SKIN) { 0.0 } else { v.wind.max(0.0) };
            let c = [v.pos[0], v.pos[1], v.pos[2], wind];
            *known.entry(c.map(f32::to_bits)).or_insert_with(|| {
                corners.push(c);
                corners.len() as u32 - 1
            })
        })
        .collect();
    Some((corners, m.indices.iter().map(|&i| new[i as usize]).collect()))
}

/// For a mesh that is drawn into shadow maps only.
fn upload_shade(device: &wgpu::Device, m: &Mesh, label: &str, extra: wgpu::BufferUsages) -> GpuMesh {
    let Some((corners, idx)) = shade_of(m) else { return upload_with_usage(device, m, label, extra) };
    crate::load_log::note(&format!("[render] {label}: {} vertices are {} corners for shadows", m.vertices.len(), corners.len()));
    let buf = |contents: &[u8], usage: wgpu::BufferUsages| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: usage | extra });
    GpuMesh { vb: buf(bytemuck::cast_slice(&corners), wgpu::BufferUsages::VERTEX), ib: buf(bytemuck::cast_slice(&idx), wgpu::BufferUsages::INDEX), count: idx.len() as u32, cutout: false, leaves: false, shade: true }
}

/// Materials whose shading in scene.wgsl can end in `discard` (behind `CUTOUT` there).
const CUTOUT_MATS: [u32; 4] = [mat::FOLIAGE, 24, mat::CLAY_TILE, mat::COAT];

const VERTEX_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4, 4 => Uint32, 5 => Float32, 6 => Float32, 7 => Float32
];
const INSTANCE_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    8 => Float32x4, 9 => Float32x4, 10 => Float32x4, 11 => Float32x4, 12 => Float32x4, 13 => Float32x4, 14 => Float32x4, 15 => Float32x4
];

fn vlayout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &VERTEX_ATTRS }
}
fn ilayout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<InstanceRaw>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &INSTANCE_ATTRS }
}
const TERRAIN_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];

/// Generate mips for the RGBA8 foliage atlas (box filter, alpha-preserving coverage boost).
fn atlas_mips(img: &image::RgbaImage) -> Vec<image::RgbaImage> {
    // vegetation atlas: 4 columns of square cells
    let cell0 = img.width() / 4;
    let (cols, rows) = (4u32, img.height() / cell0);
    let cell_cov = |im: &image::RgbaImage, cx: u32, cy: u32, scale: f32| {
        let c = im.width() / cols;
        let mut n = 0u32;
        for y in cy * c..(cy + 1) * c {
            for x in cx * c..(cx + 1) * c {
                if im.get_pixel(x, y)[3] as f32 * scale >= 128.0 {
                    n += 1;
                }
            }
        }
        n as f32 / (c * c) as f32
    };
    let coverage0: Vec<f32> = (0..cols * rows).map(|k| cell_cov(img, k % cols, k / cols, 1.0)).collect();
    let mut out = vec![img.clone()];
    let mut cur = img.clone();
    // stop while a cell is still 16 px, so cells never bleed into each other
    while cur.width() > 64 {
        let w = cur.width() / 2;
        let h = cur.height() / 2;
        let mut next = image::RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0f32; 4];
                let mut wsum = 0.0;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = cur.get_pixel(x * 2 + dx, y * 2 + dy);
                    let a = p[3] as f32 / 255.0;
                    let wgt = a.max(0.02);
                    for k in 0..3 {
                        acc[k] += (p[k] as f32 / 255.0).powf(2.2) * wgt;
                    }
                    acc[3] += a;
                    wsum += wgt;
                }
                let a = acc[3] / 4.0;
                next.put_pixel(
                    x,
                    y,
                    image::Rgba([
                        ((acc[0] / wsum).powf(1.0 / 2.2) * 255.0) as u8,
                        ((acc[1] / wsum).powf(1.0 / 2.2) * 255.0) as u8,
                        ((acc[2] / wsum).powf(1.0 / 2.2) * 255.0) as u8,
                        (a * 255.0) as u8,
                    ]),
                );
            }
        }
        // per cell: rescale alpha so the coverage at the 0.5 test matches the
        // top level (thin blades and needles keep their density at distance)
        let c = w / cols;
        for k in 0..cols * rows {
            let (cx, cy) = (k % cols, k / cols);
            let target = coverage0[k as usize];
            if target <= 0.0 {
                continue;
            }
            let mut scale = 1.0f32;
            for _ in 0..14 {
                let cov = cell_cov(&next, cx, cy, scale);
                if cov < target * 0.97 {
                    scale *= 1.08;
                } else if cov > target * 1.04 {
                    scale /= 1.04;
                } else {
                    break;
                }
            }
            for y in cy * c..(cy + 1) * c {
                for x in cx * c..(cx + 1) * c {
                    let p = next.get_pixel_mut(x, y);
                    p[3] = ((p[3] as f32) * scale).min(255.0) as u8;
                }
            }
        }
        out.push(next.clone());
        cur = next;
    }
    out
}

impl Renderer {
    pub fn new(scene: &Scene) -> Result<Self, String> {
        Self::new_with_graphics(scene, Default::default())
    }

    pub(crate) fn new_with_graphics(scene: &Scene, graphics: crate::settings::GraphicsSettings) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("adapter: {e:?}"))?;
        eprintln!("[render] adapter: {:?}", adapter.get_info().name);
        let (device, queue) = Self::request_device(&adapter)?;
        Self::try_with_device(device, queue, scene, graphics)
    }

    /// Open a device on `adapter` with the limits the island needs (large
    /// buffers for the vegetation sets, big texture arrays). The window app
    /// uses this with a surface-compatible adapter.
    pub fn request_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), String> {
        let info = adapter.get_info();
        eprintln!("{}", serde_json::json!({
            "schema": "foreplay.player.adapter/1", "adapter": info.name,
            "backend": format!("{:?}", info.backend), "deviceType": format!("{:?}", info.device_type),
        }));
        let mut limits = wgpu::Limits::default();
        // the sea reads the scene, the ocean and the curl's table, light and foam
        limits.max_sampled_textures_per_shader_stage = 20;
        let al = adapter.limits();
        limits.max_buffer_size = al.max_buffer_size;
        // the visibility buffer pulls the whole static mesh from one storage buffer
        limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
        if std::env::var("FP_VISBUF_DEBUG").is_ok() {
            let f = adapter.features();
            crate::load_log::note(&format!(
                "[visbuf] adapter: primitive_index {} multi_draw_indirect_count {} indirect_first_instance {}, storage buffers/stage {}, binding {} MiB",
                f.contains(wgpu::Features::PRIMITIVE_INDEX),
                f.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
                f.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
                al.max_storage_buffers_per_shader_stage,
                al.max_storage_buffer_binding_size >> 20
            ));
        }
        limits.max_storage_buffers_per_shader_stage = limits.max_storage_buffers_per_shader_stage.max(al.max_storage_buffers_per_shader_stage.min(visbuf::STORAGE_PER_STAGE));
        limits.max_texture_dimension_2d = al.max_texture_dimension_2d.min(16384);
        // the indexed visibility-buffer raster (FP_VISBUF + FP_VISBUF_INDEXED=1)
        let mut required_features = if crate::gpu_timer::GpuTimer::wanted(adapter.features()) { crate::gpu_timer::GpuTimer::FEATURES } else { wgpu::Features::empty() };
        required_features |= if visbuf::requested() && std::env::var("FP_VISBUF_INDEXED").is_ok_and(|v| v != "0") { adapter.features() & visbuf::INDEXED_FEATURES } else { wgpu::Features::empty() };
        if can_share_geometry(info.backend, info.device_type, adapter.features()) {
            required_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
        }
        // Hardware ray queries (Metal, VK_KHR_ray_query, DXR 1.1) light the water's reflections.
        let ray_query = adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) && crate::water_rt::wanted();
        if ray_query {
            limits = limits.using_acceleration_structure_values(al.clone());
            required_features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        }
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("showcase"),
            required_limits: limits,
            required_features,
            // SAFETY: wgpu gates its ray-query API behind this token; only used when the adapter
            // reports EXPERIMENTAL_RAY_QUERY, and FP_RT=0 opts out.
            experimental_features: if ray_query { unsafe { wgpu::ExperimentalFeatures::enabled() } } else { wgpu::ExperimentalFeatures::disabled() },
            // The island nearly fills 6 GB. In blocks of up to 256 MB more than 1 GB of that was
            // held and never used, and what comes last then lands in slow memory across the bus.
            memory_hints: wgpu::MemoryHints::Manual { suballocated_device_memory_block_size: 32 << 20..64 << 20 },
            ..Default::default()
        }))
        .map_err(|e| format!("device: {e:?}"))
    }

    pub fn with_device(device: wgpu::Device, queue: wgpu::Queue, scene: &Scene) -> Self {
        Self::try_with_device(device, queue, scene, Default::default()).expect("showcase renderer material resources")
    }

    pub(crate) fn try_with_device(device: wgpu::Device, queue: wgpu::Queue, scene: &Scene, graphics: crate::settings::GraphicsSettings) -> Result<Self, String> {
        let lay = &scene.layout;
        crate::load_log::note("[render] device open");
        // ---- textures
        let hdims = (lay.height.nx as u32, lay.height.nz as u32);
        let over_water = lay.over_water();
        // ground cover for the per-blade grass (and the terrain / far cards that blend with it)
        let terrain_geometry = lay.height.geometry();
        let opaque_key = static_clusters::mesh_key(&scene.content.opaque);
        let grass_field = (terrain_geometry[2] == crate::layout::CELL && std::env::var("GRASS_OFF").is_err()).then(|| crate::grassfield::GrassField::build(lay, &scene.content.opaque, &over_water));
        let height_cover: Vec<[u32; 4]> = lay.height.data.iter().enumerate().map(|(k, h)| [h.to_bits(), grass_field.as_ref().map_or(0, |f| f.cover[k]), over_water[k].to_bits(), 0]).collect();
        let height_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("height + ground cover + height over inland water"),
                size: wgpu::Extent3d { width: hdims.0, height: hdims.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&height_cover),
        );
        let mask_bytes: Vec<u8> = lay.masks.data.iter().flat_map(|m| m.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)).collect();
        let masks_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("masks"),
                size: wgpu::Extent3d { width: hdims.0, height: hdims.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &mask_bytes,
        );
        let mips = atlas_mips(&scene.atlas);
        let mut atlas_bytes = Vec::new();
        for m in &mips {
            atlas_bytes.extend_from_slice(m.as_raw());
        }
        let atlas_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("atlas"),
                size: wgpu::Extent3d { width: scene.atlas.width(), height: scene.atlas.height(), depth_or_array_layers: 1 },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::MipMajor,
            &atlas_bytes,
        );
        // photoscan rock texture arrays (albedo sRGB + normal/rough/AO), full mips
        let rock = match lay.fitted_rock.as_deref() {
            Some(dir) => crate::rocktex::build_from_fit(dir)?,
            None => crate::rocktex::build(),
        };
        let rock_array = |layers: &[image::RgbaImage], srgb: bool, label: &str| {
            let size = layers[0].width();
            let mut bytes = Vec::new();
            let mut levels = 0;
            for l in layers {
                let m = crate::rocktex::mips(l, srgb);
                levels = m.len() as u32;
                for lv in &m {
                    bytes.extend_from_slice(lv.as_raw());
                }
            }
            device.create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers.len() as u32 },
                    mip_level_count: levels,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &bytes,
            )
        };
        let rock_alb_tex = rock_array(&rock.albedo, true, "rock albedo");
        let rock_dat_tex = rock_array(&rock.data, false, "rock data");
        // land textures: painted lawn, sand, bark scan (groundtex.rs)
        let mut ground = crate::groundtex::build();
        if let Some(dir) = lay.film_materials.as_deref() {
            crate::groundtex::append_film_materials(&mut ground, dir)?;
        }
        let ground_alb_tex = rock_array(&ground.albedo, true, "ground albedo");
        let ground_dat_tex = rock_array(&ground.data, false, "ground data");
        // house walls: lime plaster, rubble and brick under it (walltex.rs)
        let wall = crate::walltex::build();
        let wall_alb_tex = rock_array(&wall.albedo, true, "wall albedo");
        let wall_dat_tex = rock_array(&wall.data, false, "wall data");
        let array_view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let sampler_repeat = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            size: wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 2 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy depth"),
            size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let sampler_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let sampler_shadow = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        crate::load_log::note("[render] textures ready");
        // ---- bind group layouts
        use wgpu::{BindGroupLayoutEntry as E, BindingType as B, ShaderStages as S};
        let tex = |binding: u32, filterable: bool| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let dtex_array = |binding: u32| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let dtex = |binding: u32| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let tex_array = |binding: u32| E {
            binding,
            visibility: S::FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let samp = |binding: u32, t: wgpu::SamplerBindingType| E { binding, visibility: S::VERTEX_FRAGMENT, ty: B::Sampler(t), count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("main bgl"),
            entries: &[
                E { binding: 0, visibility: S::VERTEX_FRAGMENT, ty: B::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                E { binding: 1, visibility: S::VERTEX_FRAGMENT, ty: B::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                tex(2, true),
                tex(3, true),
                samp(4, wgpu::SamplerBindingType::Filtering),
                dtex_array(5),
                samp(6, wgpu::SamplerBindingType::Comparison),
                tex(7, true),
                dtex(8),
                samp(9, wgpu::SamplerBindingType::Filtering),
                tex_array(10),
                tex_array(11),
                samp(12, wgpu::SamplerBindingType::Filtering),
                tex_array(13),
                tex_array(14),
                tex_array(15),
                tex_array(16),
                // [alive] GroundDeformField cells (footprints, ruts, skid marks) as a
                // storage buffer: the fragment stage is at its 16 sampled-texture limit
                E { binding: 17, visibility: S::FRAGMENT, ty: B::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post bgl"),
            entries: &[tex(0, true), dtex(1), tex(2, true), dtex(3)],
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_near = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals near cascade"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- pipelines
        let scene_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("scene"), source: wgpu::ShaderSource::Wgsl(shader_src("scene", lay).into()) });
        let water_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("water"), source: wgpu::ShaderSource::Wgsl(shader_src("water", lay).into()) });
        let post_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(shader_src("post", lay).into()) });
        let pl_main = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let sea_ocean = ocean::SeaOcean::new(&device, &queue, lay);
        let pl_water = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water"), bind_group_layouts: &[Some(&bgl), Some(&sea_ocean.bgl)], immediate_size: 0 });
        let pl_post = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl), Some(&post_bgl)], immediate_size: 0 });

        let depth_rev = |write: bool| wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(write),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let depth_shadow = wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
        };
        let prim = wgpu::PrimitiveState { cull_mode: None, ..Default::default() };
        let blend_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::OVER,
        };
        #[allow(clippy::too_many_arguments)]
        let mk_with = |constants: &[(&str, f64)],
                  label: &str,
                  layout: &wgpu::PipelineLayout,
                  module: &wgpu::ShaderModule,
                  vs: &str,
                  fs: Option<&str>,
                  buffers: &[Option<wgpu::VertexBufferLayout>],
                  format: Option<wgpu::TextureFormat>,
                  blend: Option<wgpu::BlendState>,
                  depth: Option<wgpu::DepthStencilState>| {
            let targets = [format.map(|f| wgpu::ColorTargetState { format: f, blend, write_mask: wgpu::ColorWrites::ALL })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some(vs), buffers, compilation_options: Default::default() },
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    targets: if format.is_some() { &targets } else { &[] },
                    compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
                }),
                primitive: prim,
                depth_stencil: depth,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let mk = |label: &str,
                  layout: &wgpu::PipelineLayout,
                  module: &wgpu::ShaderModule,
                  vs: &str,
                  fs: Option<&str>,
                  buffers: &[Option<wgpu::VertexBufferLayout>],
                  format: Option<wgpu::TextureFormat>,
                  blend: Option<wgpu::BlendState>,
                  depth: Option<wgpu::DepthStencilState>| mk_with(&[], label, layout, module, vs, fs, buffers, format, blend, depth);
        let tlay = wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &TERRAIN_ATTRS };
        let sky_depth = wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let p_sky = mk("sky", &pl_main, &scene_mod, "vs_fullscreen", Some("fs_sky"), &[], Some(HDR), None, Some(sky_depth.clone()));
        // reverse Z: 0 is where nothing was drawn, and where vs_fullscreen puts its triangle
        let sky_last = wgpu::DepthStencilState { depth_compare: Some(wgpu::CompareFunction::Equal), ..sky_depth };
        let p_sky_last = mk("sky last", &pl_main, &scene_mod, "vs_fullscreen", Some("fs_sky"), &[], Some(HDR), None, Some(sky_last));
        let p_terrain_depth = mk("terrain depth", &pl_main, &scene_mod, "vs_terrain", None, &[Some(tlay.clone())], None, None, Some(depth_rev(true)));
        let p_terrain = mk("terrain", &pl_main, &scene_mod, "vs_terrain", Some("fs_terrain"), &[Some(tlay.clone())], Some(HDR), None, Some(depth_rev(true)));
        let p_terrain_shadow = mk("terrain shadow", &pl_main, &scene_mod, "vs_terrain_shadow", None, &[Some(tlay)], None, None, Some(depth_shadow.clone()));
        let p_object = mk("object", &pl_main, &scene_mod, "vs_object", Some("fs_object"), &[Some(vlayout()), Some(ilayout())], Some(HDR), None, Some(depth_rev(true)));
        let p_object_solid = mk_with(&[("CUTOUT", 0.0)], "object solid", &pl_main, &scene_mod, "vs_object", Some("fs_object"), &[Some(vlayout()), Some(ilayout())], Some(HDR), None, Some(depth_rev(true)));
        // leaves and grass first draw their depth, then only what is seen is shaded
        let seen_only = wgpu::DepthStencilState { depth_compare: Some(wgpu::CompareFunction::Equal), ..depth_rev(false) };
        let p_cutout_z = {
            let buffers = [Some(vlayout()), Some(ilayout())];
            [
                mk("cutout depth", &pl_main, &scene_mod, "vs_object", Some("fs_cutout_depth"), &buffers, None, None, Some(depth_rev(true))),
                mk_with(&[("CUTOUT", 0.0)], "cutout seen", &pl_main, &scene_mod, "vs_object", Some("fs_object"), &buffers, Some(HDR), None, Some(seen_only.clone())),
            ]
        };
        let p_leaf_depth = mk("leaf depth", &pl_main, &scene_mod, "vs_object", None, &[Some(vlayout()), Some(ilayout())], None, None, Some(depth_rev(true)));
        let p_object_shadow = mk("object shadow", &pl_main, &scene_mod, "vs_object_shadow", Some("fs_object_shadow"), &[Some(vlayout()), Some(ilayout())], None, None, Some(depth_shadow.clone()));
        let p_object_shadow_solid = mk("object shadow solid", &pl_main, &scene_mod, "vs_object_shadow", None, &[Some(vlayout()), Some(ilayout())], None, None, Some(depth_shadow.clone()));
        let shade_layout = wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x4] };
        let p_shade = mk("shade", &pl_main, &scene_mod, "vs_shade", None, &[Some(shade_layout)], None, None, Some(depth_shadow.clone()));
        let curl_layout = wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] };
        let part = |dst_factor| wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor, operation: wgpu::BlendOperation::Add };
        let blend_over = wgpu::BlendState { color: part(wgpu::BlendFactor::OneMinusSrcAlpha), alpha: part(wgpu::BlendFactor::One) };
        let p_curl_spray = mk("curl spray", &pl_water, &water_mod, "vs_spray", Some("fs_spray"), &[], Some(HDR), Some(blend_over), Some(depth_rev(false)));
        let p_glass = mk("glass", &pl_main, &water_mod, "vs_glass", Some("fs_glass"), &[Some(vlayout())], Some(HDR), Some(blend_alpha), Some(depth_rev(false)));
        let p_medium = mk("medium", &pl_post, &post_mod, "vs_post", Some("fs_medium"), &[], Some(HDR), None, None);
        let p_ao = mk("gtao contact", &pl_post, &post_mod, "vs_post", Some("fs_ao"), &[], Some(HDR), None, None);
        let p_bright = mk("bright", &pl_post, &post_mod, "vs_post", Some("fs_bright"), &[], Some(HDR), None, None);
        let p_blur_h = mk("blur h", &pl_post, &post_mod, "vs_post", Some("fs_blur_h"), &[], Some(HDR), None, None);
        let p_blur_v = mk("blur v", &pl_post, &post_mod, "vs_post", Some("fs_blur_v"), &[], Some(HDR), None, None);
        let p_final = mk("final", &pl_post, &post_mod, "vs_post", Some("fs_final"), &[], Some(OUT), None, None);
        // imported textured models: group 1 = albedo, normal, metal-rough, sampler
        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("textured bgl"),
            entries: &[
                E { binding: 0, visibility: S::FRAGMENT, ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                E { binding: 1, visibility: S::FRAGMENT, ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                E { binding: 2, visibility: S::FRAGMENT, ty: B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                E { binding: 3, visibility: S::FRAGMENT, ty: B::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let tex_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("textured"), source: wgpu::ShaderSource::Wgsl(shader_src("textured", lay).into()) });
        let pl_tex = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("textured"), bind_group_layouts: &[Some(&bgl), Some(&tex_bgl)], immediate_size: 0 });
        let glass_part = |part: f64, label: &str| mk_with(&[("GLASS_PART", part)], label, &pl_main, &water_mod, "vs_glass", Some("fs_glass"), &[Some(vlayout())], Some(HDR), Some(blend_alpha), Some(depth_rev(false)));
        let p_glass_under = glass_part(1.0, "glass under the sea");
        let p_glass_over = glass_part(2.0, "glass over the sea");
        let p_tex = mk("textured", &pl_tex, &tex_mod, "vs_textured", Some("fs_textured"), &[Some(vlayout()), Some(ilayout())], Some(HDR), None, Some(depth_rev(true)));
        let p_tex_shadow = mk("textured shadow", &pl_tex, &tex_mod, "vs_textured_shadow", Some("fs_textured_shadow"), &[Some(vlayout()), Some(ilayout())], None, None, Some(depth_shadow.clone()));
        let p_tex_blend = mk("textured blend", &pl_tex, &tex_mod, "vs_textured", Some("fs_textured_blend"), &[Some(vlayout()), Some(ilayout())], Some(HDR), Some(blend_alpha), Some(depth_rev(false)));
        // per-blade ground foliage (mst_ground_system scatter, GPU cull + indirect draws)
        let grass = grass_field.and_then(|field| {
            use foreplay_render::mst_ground_system::{GroundFoliageScatterGpu, GroundFoliageSpecies as Sp, GroundFoliageVertex};
            let mut gpu = match GroundFoliageScatterGpu::with_capacity(&device, crate::grassfield::CAPACITY) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("[render] ground foliage unavailable ({e:?})");
                    return None;
                }
            };
            for (sp, m) in [(Sp::GrassPatch, crate::grassfield::grass_tuft()), (Sp::ForestFernDebris, crate::grassfield::fern()), (Sp::Wildflower, crate::grassfield::wildflower()), (Sp::PebbleCluster, crate::grassfield::pebbles())] {
                gpu.upload_species_mesh_lods(&device, &queue, sp, &m.vertices, &m.indices, m.lods);
            }
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("grass"), bind_group_layouts: &[Some(&bgl), Some(gpu.frame_bind_group_layout()), Some(gpu.species_bind_group_layout())], immediate_size: 0 });
            let pipeline = mk("grass", &pl, &scene_mod, "vs_grass", Some("fs_grass"), &[Some(GroundFoliageVertex::LAYOUT)], Some(HDR), None, Some(depth_rev(true)));
            let blades = [Some(GroundFoliageVertex::LAYOUT)];
            let seen = [
                mk("grass depth", &pl, &scene_mod, "vs_grass", None, &blades, None, None, Some(depth_rev(true))),
                mk("grass seen", &pl, &scene_mod, "vs_grass", Some("fs_grass"), &blades, Some(HDR), None, Some(seen_only.clone())),
            ];
            Some(GrassPass { gpu, field, stream: crate::grassfield::GrassStream::new(), pipeline, seen, resident: [0; 4] })
        });
        let tiny = |label: &str, px: [u8; 4]| {
            device
                .create_texture_with_data(
                    &queue,
                    &wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &px,
                )
                .create_view(&Default::default())
        };
        let tex_flat_normal = tiny("flat normal", [128, 128, 255, 255]);
        let tex_white = tiny("white", [255, 255, 255, 255]);
        let sampler_tex = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        crate::load_log::note("[render] pipelines ready");
        // ---- geometry
        let step = if terrain_geometry[2] == crate::layout::CELL { 2 } else { 1 };
        let nx = (lay.height.nx - 1) / step + 1;
        let nz = (lay.height.nz - 1) / step + 1;
        let mut tv: Vec<[f32; 3]> = Vec::with_capacity(nx * nz);
        for j in 0..nz {
            for i in 0..nx {
                let (gi, gj) = (i * step, j * step);
                let w = lay.height.world(gi, gj);
                tv.push([w.x, lay.cascade.drawn_ground(w.x, w.y, &|x, z| lay.h(x, z)), w.y]);
            }
        }
        let mut ground = DrawnGround { origin: lay.height.world(0, 0), cell: terrain_geometry[2] * step as f32, nx, height: tv.iter().map(|v| v[1]).collect() };
        let caves = crate::cave::IslandCave::all(lay);
        let door = crate::sea_door::SeaDoor::is_on(lay).then(|| crate::sea_door::SeaDoor::new(lay, 0.0));
        let mut ti: Vec<u32> = Vec::with_capacity((nx - 1) * (nz - 1) * 6);
        for j in 0..nz - 1 {
            for i in 0..nx - 1 {
                let a = (j * nx + i) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                let w = lay.height.world(i * step, j * step);
                if let Some(cave) = caves.iter().find(|c| c.cuts(w, terrain_geometry[2] * step as f32)) {
                    // a cave's mouth: redraw this square finely, without the hole
                    cave.trim(lay, w, terrain_geometry[2] * step as f32, &mut tv, &mut ti);
                    // one can see in there: this square hides nothing
                    ground.height[j * nx + i] = f32::NEG_INFINITY;
                    continue;
                }
                let size = terrain_geometry[2] * step as f32;
                if let Some(door) = door.as_ref().filter(|door| (0..=8).any(|k| (0..=8).any(|l| door.hole(w.x + size * k as f32 / 8.0, w.y + size * l as f32 / 8.0)))) {
                    // the stair down to the glass tunnel
                    crate::cave::trim(lay, w, size, 0.1, &|x, z| door.hole(x, z), &mut tv, &mut ti);
                    ground.height[j * nx + i] = f32::NEG_INFINITY;
                    continue;
                }
                ti.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        settle(&device, &queue);
        // FP_DENSIFY=<levels>: stress geometry (rock / wall triangles split 4x per level)
        let densified = std::env::var("FP_DENSIFY").ok().and_then(|s| s.parse::<u32>().ok()).filter(|&n| n > 0).map(|n| {
            let t0 = std::time::Instant::now();
            let d = visbuf::densify(&scene.content.opaque, n);
            eprintln!("[render] FP_DENSIFY={n}: static opaque {} -> {} tris ({:?})", scene.content.opaque.triangle_count(), d.triangle_count(), t0.elapsed());
            d
        });
        let opaque = densified.as_ref().unwrap_or(&scene.content.opaque);
        let geographic_roads = (terrain_geometry[2] > crate::layout::CELL && scene.roads.triangle_count() > 0)
            .then(|| StaticClusters::build(&scene.roads, static_clusters::mesh_key(&scene.roads), true, "island-bounds-roads-"));
        let mut visbuf = if visbuf::requested() {
            let indexed = device.features().contains(visbuf::INDEXED_FEATURES).then(|| device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("visbuf indexed"), source: wgpu::ShaderSource::Wgsl(shader_src("visbuf_indexed", lay).into()) }));
            visbuf::VisbufStatic::new(&device, opaque, &bgl, &scene_mod, indexed.as_ref(), HDR, DEPTH)
        } else {
            None
        };
        settle(&device, &queue);
        // the main view draws clusters; shadow maps and reflections take simpler shapes
        let simpler = visbuf.as_mut().map(|v| (std::mem::take(&mut v.coarse), std::mem::take(&mut v.rough)));
        let (plain, rough) = simpler.as_ref().map_or((opaque, opaque), |s| (&s.0, &s.1));
        // with the visibility buffer it only casts shadows
        let upload = static_upload_usage(&device);
        let shared_geometry = upload.contains(wgpu::BufferUsages::MAP_WRITE);
        let upload_statics = if visbuf.is_some() && std::env::var_os("FP_BENCH_STATIC").is_none() { upload_shade } else { upload_with_usage };
        let statics = vec![upload_statics(&device, plain, "opaque", upload), upload_with_usage(&device, &scene.roads, "roads", upload)];
        if !shared_geometry { settle(&device, &queue); }
        let plain_key = if std::ptr::eq(plain, &scene.content.opaque) { opaque_key } else { static_clusters::mesh_key(plain) };
        let rough_key = if std::ptr::eq(rough, plain) { plain_key } else { static_clusters::mesh_key(rough) };
        let static_clusters = StaticClusters::build(plain, plain_key, visbuf.is_none(), "island-bounds-main-");
        let wide_statics = simpler.as_ref().map(|s| (upload_statics(&device, &s.1, "opaque, wide shadows", upload), StaticClusters::build(&s.1, rough_key, false, "island-bounds-wide-")));
        // ray-traced water reflections when the GPU has ray queries (FP_RT=0 turns them off)
        // Build only the pipelines the adapter uses. On RT devices compile
        // them while the GPU builds the acceleration structures, then wait
        // for the uploads before allocating the next geometry batch.
        let water_pipelines = |pl: &wgpu::PipelineLayout, module: &wgpu::ShaderModule| {
            let water = mk("water", pl, module, "vs_water", Some("fs_water"), &[Some(vlayout())], Some(HDR), None, Some(depth_rev(true)));
            let curl = mk("curl", pl, module, "vs_breaker", Some("fs_breaker"), &[Some(curl_layout)], Some(HDR), None, Some(depth_rev(true)));
            let sea = mk_with(&[("INLAND", 0.0)], "sea", pl, module, "vs_water", Some("fs_water"), &[Some(vlayout())], Some(HDR), None, Some(depth_rev(true)));
            (water, curl, sea)
        };
        let (water_rt, (p_water, p_curl, p_sea)) = if crate::water_rt::supported(&device) && crate::water_rt::wanted() {
            let t0 = std::time::Instant::now();
            let visibility_key = rough_key.map(|k| ground.visibility_key(k));
            let rt = crate::water_rt::WaterRt::build_island(&device, &queue, &tv, &ti, (rough, visibility_key), &scene.roads, |x, z| ground.low(x, z));
            let src = crate::water_rt::patch_water_src(&shader_src("water", lay)).expect("water.wgsl ray-query hook");
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("water rt"), source: wgpu::ShaderSource::Wgsl(src.into()) });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("water rt"), bind_group_layouts: &[Some(&bgl), Some(&sea_ocean.bgl), Some(&rt.bgl)], immediate_size: 0 });
            let pipelines = water_pipelines(&pl, &module);
            settle(&device, &queue);
            crate::load_log::note(&format!("[render] ray-traced water: {} triangles in {:?}", rt.triangles, t0.elapsed()));
            (Some(rt), pipelines)
        } else {
            (None, water_pipelines(&pl_water, &water_mod))
        };
        drop((simpler, densified));
        let terrain = GpuMesh {
            vb: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("terrain vb"), contents: bytemuck::cast_slice(&tv), usage: wgpu::BufferUsages::VERTEX | upload }),
            ib: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("terrain ib"), contents: bytemuck::cast_slice(&ti), usage: wgpu::BufferUsages::INDEX | upload }),
            count: ti.len() as u32,
            shade: false,
            cutout: false,
            leaves: false,
        };
        drop((tv, ti));
        let glass = upload_with_usage(&device, &scene.content.glass, "glass", upload);
        let inland_water = upload_with_usage(&device, &scene.inland_water, "inland water", upload);
        let mut sets = Vec::new();
        for s in &scene.content.instanced {
            if s.instances.is_empty() || s.mesh.indices.is_empty() {
                continue;
            }
            let (lo, hi) = s.mesh.bounds();
            let radius = lo.abs().max(hi.abs()).length();
            let tris = s.mesh.triangle_count();
            let max_dist = if s.name.contains("grass") || s.name.contains("seagrass") {
                160.0
            } else if s.name.ends_with("_near") {
                // modelled detail (roof tiles) the shaders fade out by 42 m
                44.0
            } else if tris < 40 {
                250.0
            } else if s.name.contains("fish") || s.name.contains("reef") {
                600.0
            } else {
                f32::MAX
            };
            let foliage = s.name.starts_with("town_pcg_").then(|| {
                let fi = s.instances.iter().enumerate().map(|(k, i)| {
                    let mut f = foreplay_render::gpu_foliage_cull::GpuFoliageInstance::new(i.pos.to_array(), 1.0, radius * i.scale.max_element(), i.yaw, k as u32);
                    f.bounds_wind[3] = i.phase;
                    f
                }).collect();
                // small props (pots, weeds) stop at the mid tier (140 m), trees and climbers go to the far tier
                (fi, if tris < 120 { 1 } else { 2 })
            });
            let float = (s.name.starts_with("boat_") || s.name.starts_with("buoy_")).then(|| Vec2::new((hi.z - lo.z).max(0.6) * 0.4, (hi.x - lo.x).max(0.6) * 0.4));
            if !shared_geometry && sets.len() % 32 == 31 {
                settle(&device, &queue);
            }
            let end = |k: usize| s.far.get(k).map_or(f32::MAX, |f| f.0);
            for (k, (from, mesh)) in s.far.iter().map(|(d, m)| (*d, m)).enumerate() {
                if mesh.indices.is_empty() {
                    // from here on it is not seen any more
                    continue;
                }
                sets.push(GpuSet { name: s.name.clone(), mesh: upload_with_usage(&device, mesh, &s.name, upload), instances: s.instances.clone(), cull: Vec::new(), static_raw: Vec::new(), hoods: Vec::new(), radius, max_dist, casts_shadow: s.casts_shadow, step: [from, end(k + 1)], foliage: None, float: None, swim: s.swim.clone() }.gather());
            }
            sets.push(GpuSet { name: s.name.clone(), mesh: upload_with_usage(&device, &s.mesh, &s.name, upload), instances: s.instances.clone(), cull: Vec::new(), static_raw: Vec::new(), hoods: Vec::new(), radius, max_dist, casts_shadow: s.casts_shadow || !s.name.contains("grass"), step: [0.0, end(0)], foliage, float, swim: s.swim.clone() }.gather());
        }
        let identity_inst = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("identity instance"),
            contents: bytemuck::bytes_of(&InstanceRaw::identity()),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let t = &lay.tunnel;
        let d0 = t.domes.first().copied().unwrap_or(Vec3::splat(1e6));
        let d1 = t.domes.get(1).copied().unwrap_or(Vec3::splat(1e6));
        let falls_fx = match crate::falls_fx::FallsFx::new(&device, &queue, lay, HDR) {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!("[render] FluidFlux falls unavailable ({e})");
                None
            }
        };
        let tryst_ground = crate::tryst::height_field(lay, falls_fx.as_ref().map_or(&[], |fx| fx.emitters()));
        let bg_ocean = sea_ocean.bind_group(&device);
        let curl = {
            use wgpu::util::DeviceExt;
            let (corners, index) = ocean::breaker::Breaker::mesh(&ocean::sea_surface(lay).set);
            let make = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
            (make("curl", bytemuck::cast_slice(&corners), wgpu::BufferUsages::VERTEX), make("curl index", bytemuck::cast_slice(&index), wgpu::BufferUsages::INDEX), index.len() as u32)
        };
        // [alive] footprints / tyre ruts around the camera
        let deform = foreplay_render::mst_ground_system::GroundDeformField::new(&device, &queue, [-DEFORM_SIZE * 0.5, -DEFORM_SIZE * 0.5], [DEFORM_SIZE, DEFORM_SIZE]);
        let mut final_pipes = HashMap::new();
        final_pipes.insert(OUT, p_final);
        let mut renderer = Self {
            falls_fx,
            clear_drops: None,
            thread_falls: None,
            tryst_spray: None,
            tryst_floor: None,
            // GPU resources start with the grass field's own ferns. The
            // requested floor still has to be built, even for default settings.
            graphics: crate::settings::GraphicsSettings { floor: crate::settings::Floor::Simple, ..Default::default() },
            tryst_ground,
            tryst_common: shader_src("common", lay),
            falls_live: None,
            inst_buf: None,
            pool_center: lay.pool_center,
            bg_ocean,
            post_mod,
            pl_post,
            final_pipes,
            target_cache: Vec::new(),
            out_cache: Vec::new(),
            readback_pool: crate::show::ReadbackPool::new(),
            sea_cache: None,
            dyn_cache: DynCache::default(),
            staging: Default::default(),
            late_look: None,
            skinner: crate::gpu_skin::GpuSkinner::new(&device),
            mover: crate::gpu_move::Mover::new(&device),
            far: crate::far::on(),
            gpu_timer: crate::gpu_timer::GpuTimer::new(&device, &queue),
            late_early: false,
            readback_early: false,
            play_copy: None,
            play_index: None,
            nudge: std::env::var("FP_NUDGE").is_ok_and(|v| v != "0"),
            last_gpu_times: None,
            last_tris: [0; 3],
            last_instances: [0; 3],
            shadow_cache: None,
            hud: None,
            tex_bgl,
            tex_cache: TexCache::default(),
            tex_flat_normal,
            tex_white,
            sampler_tex,
            p_tex,
            p_tex_shadow,
            p_tex_blend,
            live_ocean: true,
            last_play_stats: PlayStats::default(),
            last_readback_ms: (0.0, 0.0),
            skip_readback_copy: false,
            pipelined_readback: false,
            readback_split: std::env::var("FP_READBACK_SPLIT").is_ok_and(|v| v != "0"),
            pending_read: None,
            last_encode_ms: ([0.0; 7], false),
            grass,
            trample: Vec::new(),
            env: Env::default(),
            ground_stamps: Vec::new(),
            alive_lamps: alive_lamp_lights(scene),
            caves,
            veins: None,
            creases: Default::default(),
            last_face: [None; WRINKLED],
            deform_cells: Vec::new(),
            deform_buf: device.create_buffer(&wgpu::BufferDescriptor { label: Some("alive deform cells"), size: ((DEFORM_RES * DEFORM_RES + VEIN_ROWS + WRINKLED * CREASE_ROWS) * 16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            deform: Some(deform),
            deform_t: None,
            deform_sent: f32::NEG_INFINITY,
            height_view: height_tex.create_view(&Default::default()),
            masks_view: masks_tex.create_view(&Default::default()),
            atlas_view: atlas_tex.create_view(&Default::default()),
            rock_alb_view: array_view(&rock_alb_tex),
            rock_dat_view: array_view(&rock_dat_tex),
            ground_alb_view: array_view(&ground_alb_tex),
            ground_dat_view: array_view(&ground_dat_tex),
            wall_alb_view: array_view(&wall_alb_tex),
            wall_dat_view: array_view(&wall_dat_tex),
            sampler_repeat,
            shadow_view: shadow_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
            shadow_layers: [0, 1].map(|l| {
                shadow_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: l, array_layer_count: Some(1), ..Default::default() })
            }),
            dummy_depth_view: dummy_depth.create_view(&Default::default()),
            dummy_depth_array: dummy_depth.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
            globals_near,
            sampler_linear,
            sampler_clamp,
            sampler_shadow,
            globals,
            bgl,
            post_bgl,
            p_sky,
            p_sky_last,
            p_terrain_depth,
            p_terrain,
            p_terrain_shadow,
            p_object,
            p_object_solid,
            p_cutout_z,
            p_leaf_depth,
            p_object_shadow,
            p_object_shadow_solid,
            p_shade,
            p_sea,
            p_water,
            p_curl,
            curl,
            p_curl_spray,
            water_rt,
            ocean: sea_ocean,
            sea: ocean::SeaSurface::new(lay),
            p_glass,
            p_glass_under,
            p_glass_over,
            p_medium,
            p_ao,
            p_bright,
            p_blur_h,
            p_blur_v,
            terrain,
            terrain_geometry,
            statics,
            static_clusters,
            wide_statics,
            geographic_roads,
            visbuf,
            glass,
            inland_water,
            sets,
            ground,
            skyline: std::env::var("FP_SKYLINE").is_ok_and(|v| v != "0"),
            identity_inst,
            tunnel: [t.center.x, t.center.y, t.rx, t.rz],
            tunnel2: [t.y, t.radius - 0.15, t.dome_radius - 0.3, 0.0],
            domes: [d0.extend(0.0).to_array(), d1.extend(0.0).to_array()],
            device,
            queue,
        };
        renderer.set_graphics(graphics);
        eprintln!("{}", serde_json::json!({
            "schema": "foreplay.island.graphics/1", "graphics": renderer.graphics(),
            "shared_geometry": shared_geometry, "ray_traced_water": renderer.water_rt_on(),
            "tessera": renderer.tryst_floor.is_some(), "grass": renderer.grass.is_some(),
            "neptune_falls": renderer.falls_fx.is_some() && graphics.falls.neptune(),
        }));
        Ok(renderer)
    }

    fn tex2d(&self, label: &str, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn main_bg(&self, shadow: &wgpu::TextureView, scene: &wgpu::TextureView, scene_depth: &wgpu::TextureView) -> wgpu::BindGroup {
        self.main_bg_with(&self.globals, shadow, scene, scene_depth)
    }

    /// What the picture is drawn with now.
    #[must_use]
    pub fn graphics(&self) -> crate::settings::GraphicsSettings {
        self.graphics
    }

    /// Changes the picture from the next frame on. A part chosen for the first time is made here,
    /// which takes a moment; if it can't be made, the picture stays with the part it has.
    pub fn set_graphics(&mut self, want: crate::settings::GraphicsSettings) {
        use crate::settings::{Falls, Floor};
        crate::play::wardrobe::choose(want.clothes);
        if want == self.graphics {
            return;
        }
        if !want.falls.neptune() && self.tryst_spray.is_none() {
            if let Some(fx) = &self.falls_fx {
                match crate::tryst::TrystSpray::new(&self.device, &self.queue, &self.tryst_ground, fx.emitters(), &fx.lips) {
                    Ok(t) => self.tryst_spray = Some(std::cell::RefCell::new(t)),
                    Err(e) => eprintln!("[render] Tryst falls unavailable ({e})"),
                }
            }
        }
        if let Some(t) = &self.tryst_spray {
            t.borrow_mut().choose(want.falls, want.spray);
        }
        if let Some(fx) = &mut self.falls_fx {
            // the kept particles were made for the old choice
            self.falls_live = None;
            fx.set_spray(want.spray);
            fx.set_clear(matches!(want.falls, Falls::Clear | Falls::Threads), want.falls == Falls::Threads);
            if want.falls == Falls::Threads {
                let threads = self.thread_falls.get_or_insert_with(|| std::cell::RefCell::new(crate::tryst::threads(&self.device, &self.queue, &fx.lips)));
                threads.get_mut().look.drops = crate::tryst::clear_drop_count(want.spray) / 2;
            }
            if want.falls == Falls::Clear {
                let drops = self.clear_drops.get_or_insert_with(|| std::cell::RefCell::new(crate::tryst::clear_drops(&self.device, &self.queue, &fx.lips)));
                drops.get_mut().look.drops = crate::tryst::clear_drop_count(want.spray);
            }
        }
        if want.floor == Floor::Full && self.grass.is_some() && self.tryst_floor.is_none() {
            match crate::tryst_floor::TrystFloor::new(&self.device, &self.queue, &self.bgl, &self.tryst_common) {
                Ok(f) => self.tryst_floor = Some(std::cell::RefCell::new(f)),
                Err(e) => eprintln!("[render] Tryst forest floor unavailable ({e})"),
            }
        }
        if let Some(gr) = &mut self.grass {
            let own = want.floor == Floor::Simple || self.tryst_floor.is_none();
            if gr.field.own_ferns != own {
                gr.field.own_ferns = own;
                // ferns already scattered around the eye go, or come back
                gr.stream = crate::grassfield::GrassStream::new();
            }
        }
        self.graphics = want;
    }

    fn main_bg_with(&self, globals: &wgpu::Buffer, shadow: &wgpu::TextureView, scene: &wgpu::TextureView, scene_depth: &wgpu::TextureView) -> wgpu::BindGroup {
        use wgpu::BindingResource as R;
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: R::TextureView(&self.height_view) },
                wgpu::BindGroupEntry { binding: 2, resource: R::TextureView(&self.masks_view) },
                wgpu::BindGroupEntry { binding: 3, resource: R::TextureView(&self.atlas_view) },
                wgpu::BindGroupEntry { binding: 4, resource: R::Sampler(&self.sampler_linear) },
                wgpu::BindGroupEntry { binding: 5, resource: R::TextureView(shadow) },
                wgpu::BindGroupEntry { binding: 6, resource: R::Sampler(&self.sampler_shadow) },
                wgpu::BindGroupEntry { binding: 7, resource: R::TextureView(scene) },
                wgpu::BindGroupEntry { binding: 8, resource: R::TextureView(scene_depth) },
                wgpu::BindGroupEntry { binding: 9, resource: R::Sampler(&self.sampler_clamp) },
                wgpu::BindGroupEntry { binding: 10, resource: R::TextureView(&self.rock_alb_view) },
                wgpu::BindGroupEntry { binding: 11, resource: R::TextureView(&self.rock_dat_view) },
                wgpu::BindGroupEntry { binding: 12, resource: R::Sampler(&self.sampler_repeat) },
                wgpu::BindGroupEntry { binding: 13, resource: R::TextureView(&self.ground_alb_view) },
                wgpu::BindGroupEntry { binding: 14, resource: R::TextureView(&self.ground_dat_view) },
                wgpu::BindGroupEntry { binding: 15, resource: R::TextureView(&self.wall_alb_view) },
                wgpu::BindGroupEntry { binding: 16, resource: R::TextureView(&self.wall_dat_view) },
                wgpu::BindGroupEntry { binding: 17, resource: self.deform_buf.as_entire_binding() },
            ],
        })
    }

    fn post_bg(&self, a: &wgpu::TextureView, d: &wgpu::TextureView, b: &wgpu::TextureView, d2: &wgpu::TextureView) -> wgpu::BindGroup {
        use wgpu::BindingResource as R;
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: R::TextureView(a) },
                wgpu::BindGroupEntry { binding: 1, resource: R::TextureView(d) },
                wgpu::BindGroupEntry { binding: 2, resource: R::TextureView(b) },
                wgpu::BindGroupEntry { binding: 3, resource: R::TextureView(d2) },
            ],
        })
    }

    /// The internal-resolution targets for `iw` x `ih`: reused from the cache
    /// (most recent first, at most [`TARGET_CACHE`] sizes) or created once.
    fn targets(&mut self, iw: u32, ih: u32) -> Arc<Targets> {
        if let Some(k) = self.target_cache.iter().position(|t| t.iw == iw && t.ih == ih) {
            let t = self.target_cache.remove(k);
            self.target_cache.insert(0, t.clone());
            return t;
        }
        let t = Arc::new(Targets::new(self, iw, ih));
        self.target_cache.insert(0, t.clone());
        self.target_cache.truncate(TARGET_CACHE);
        t
    }

    /// RGBA8 output texture and cached view for `render()`, cached by size.
    fn out_texture(&mut self, w: u32, h: u32) -> (Arc<wgpu::Texture>, wgpu::TextureView) {
        if let Some((_, _, t, v)) = self.out_cache.iter().find(|(ow, oh, _, _)| *ow == w && *oh == h) {
            return (t.clone(), v.clone());
        }
        let t = Arc::new(self.tex2d("out", w, h, OUT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC));
        let v = t.create_view(&Default::default());
        self.out_cache.insert(0, (w, h, t.clone(), v.clone()));
        self.out_cache.truncate(TARGET_CACHE);
        (t, v)
    }

    /// The grade pipeline writing `format` (the RGBA8 capture one is built at start).
    fn final_pipeline(&mut self, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        assert!(!format.is_srgb(), "render targets must be a non-sRGB view: the grade writes sRGB-encoded values (configure the surface with the non-sRGB view format)");
        if !self.final_pipes.contains_key(&format) {
            let p = self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("final (target format)"),
                layout: Some(&self.pl_post),
                vertex: wgpu::VertexState { module: &self.post_mod, entry_point: Some("vs_post"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &self.post_mod,
                    entry_point: Some("fs_final"),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            self.final_pipes.insert(format, p);
        }
        &self.final_pipes[&format]
    }

    /// Render a view to an RGBA8 image of `width` x `height` with `ss`x supersampling.
    pub fn render(&mut self, view: &View, width: u32, height: u32, ss: f32) -> image::RgbaImage {
        let iw = ((width as f32) * ss).round() as u32;
        let ih = ((height as f32) * ss).round() as u32;
        let (out, out_view) = self.out_texture(width, height);
        self.render_to(view, &out_view, iw, ih, width, height);
        self.readback(&out, width, height)
    }

    /// Render into an output view (OUT format, `ow` x `oh`), internal resolution `iw` x `ih`.
    /// Deterministic: the ocean is re-warmed for `view.time` and the sea grid is
    /// centred exactly under the eye.
    pub fn render_to(&mut self, view: &View, out_view: &wgpu::TextureView, iw: u32, ih: u32, ow: u32, oh: u32) {
        let _ = (ow, oh);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_frame(&mut enc, view, iw, ih, false, &[], &[], &mut [], out_view, OUT);
        self.queue.submit([enc.finish()]);
        if frame_env().cluster_stats
            && let Some(vb) = &self.visbuf
            && let Some((s, hz, tris)) = vb.report(&self.device, &self.queue)
        {
            crate::load_log::note(&format!(
                "[visbuf] {}: {} clusters drawn ({} tris) of {} tested; culled frustum {} cone {} lod {} hi-z {} (tested {}); LOD0/1/2+ {}/{}/{}",
                view.name, s.visible_draws, tris, s.total_tested, s.culled_frustum, s.culled_backface, s.culled_lod, hz.culled_hiz, hz.tested_hiz, s.lod0_drawn, s.lod1_drawn, s.lod2_plus_drawn
            ));
        }
    }

    /// Advance the live sea by `dt` seconds on its own clock (for hosts that
    /// do not tie the ocean to `View.time`; `render_play` with `live_ocean`
    /// instead follows `View.time` incrementally).
    pub fn step_ocean(&mut self, dt: f32) {
        self.ocean.step(&self.device, &self.queue, dt);
    }

    /// Whether the water is drawn with ray-query reflections (the BVH was built).
    pub fn water_rt_on(&self) -> bool {
        self.water_rt.is_some()
    }

    /// The moving meshes that have buffers of their own now, and where each was last drawn.
    #[cfg(test)]
    pub(crate) fn kept_meshes(&self) -> Vec<(Arc<Mesh>, Vec<Vec3>)> {
        let c = &self.dyn_cache;
        let at = |key: usize| c.items.iter().filter(|i| matches!(i.src, DynSrc::Cached(k) | DynSrc::Skinned { key: k, .. } if k == key)).map(|i| i.pos).collect();
        c.meshes.iter().filter(|(_, e)| e.gpu.is_some()).filter_map(|(k, e)| Some((e._weak.upgrade()?, at(*k)))).collect()
    }

    /// Whether people are sent as places and normals only ([`crate::gpu_move`]).
    #[cfg(test)]
    pub(crate) fn move_on_gpu(&mut self, on: bool) {
        self.mover.set(on);
        self.dyn_cache.meshes.clear();
    }

    /// Prepare a game's overlay passes once (call when play mode starts).
    pub fn prepare_overlays(&self, overlays: &mut [&mut dyn OverlayPass]) {
        for o in overlays.iter_mut() {
            o.prepare(&self.device, &self.queue, HDR);
        }
    }

    /// Render one play frame into `target`: the static island plus
    /// `frame.draws` (lit and shadowed like static meshes), then each overlay
    /// (after the transparent scene, before AO / medium / bloom / grade), the
    /// grade (upscaling from `target.render_scale` internal resolution) and
    /// finally the HUD (`frame.rects`, then `frame.hud` text) on top.
    ///
    /// `target.format` must be non-sRGB (the grade encodes sRGB itself).
    /// With `self.live_ocean` the sea steps incrementally from the previous
    /// frame; captures (and scripted play) leave it off for determinism.
    pub fn render_play(&mut self, frame: &PlayFrame, overlays: &mut [&mut dyn OverlayPass], target: &PlayTarget) -> PlayStats {
        let t0 = std::time::Instant::now();
        let scale = target.render_scale.clamp(0.25, 2.0);
        let iw = ((target.width as f32 * scale).round() as u32).max(16);
        let ih = ((target.height as f32 * scale).round() as u32).max(16);
        steps::at(Step::Meet);
        let sight = self.far.then(|| crate::far::Sight::new(frame.view.eye, frame.view.fov_deg, ih));
        let draws = self.prepare_dyn(&frame.draws, &frame.textured, sight);
        self.trample.clone_from(&frame.trample);
        self.env = frame.env;
        if let Some(v) = frame.veins.as_ref().filter(|v| v.len() <= VEIN_ROWS && self.veins.as_ref().is_none_or(|old| !Arc::ptr_eq(old, v))) {
            self.queue.write_buffer(&self.deform_buf, (DEFORM_RES * DEFORM_RES * 16) as u64, bytemuck::cast_slice(v));
            self.veins = Some(v.clone());
        }
        for w in frame.wrinkles.iter().filter(|w| (1..=WRINKLED).contains(&w.who) && w.table.rows().len() <= CREASE_ROWS) {
            let idx = w.who - 1;
            let at = |row: usize| ((DEFORM_RES * DEFORM_RES + VEIN_ROWS + idx * CREASE_ROWS + row) * 16) as u64;
            let held = &mut self.creases[idx];
            if held.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &w.table)) {
                self.queue.write_buffer(&self.deform_buf, at(0), bytemuck::cast_slice(w.table.rows()));
                *held = Some(w.table.clone());
                self.last_face[idx] = None;
            }
            if face_dirty(&mut self.last_face[idx], &w.face) {
                self.queue.write_buffer(&self.deform_buf, at(foreplay_persona::aging::CreaseTable::FACE.start), bytemuck::cast_slice(&w.face));
            }
        }
        self.ground_stamps.clone_from(&frame.ground_stamps);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("play frame") });
        if let Some(gt) = &self.gpu_timer {
            gt.begin(&mut enc);
        }
        self.staging.encode(&mut enc);
        if let Some(gt) = &self.gpu_timer {
            gt.mark(&mut enc, "upload");
        }
        steps::at(Step::Skin);
        self.skinner.encode(&self.device, &self.queue, &mut enc);
        self.mover.encode(&self.device, &self.queue, &mut enc);
        if let Some(gt) = &self.gpu_timer {
            gt.mark(&mut enc, "skin");
        }
        self.dyn_cache.skin_vb = self.skinner.out_buffer().cloned();
        self.dyn_cache.moved_vb = self.mover.out_buffer().cloned();
        let prep_ms = t0.elapsed().as_secs_f32() * 1000.0;
        steps::at(Step::Views);
        // late look: draw a little wider, turn the result to the newest mouse sample
        let late = self.late_look.as_mut().filter(|l| l.view.is_some()).map(|l| l.color(&self.device, target.width, target.height, target.format));
        let mut view = frame.view.clone();
        if late.is_some() {
            view.fov_deg = crate::late_look::widened(view.fov_deg);
        }
        self.encode_frame(&mut enc, &view, iw, ih, true, &frame.draws, &frame.textured, overlays, late.as_ref().unwrap_or(target.view), target.format);
        if late.is_some() {
            let depth = self.targets(iw, ih);
            if let Some(l) = &mut self.late_look {
                let shot = crate::late_look::Shot {
                    eye: view.eye,
                    target: view.target,
                    fov_deg: frame.view.fov_deg,
                    aspect: iw as f32 / ih as f32,
                    near: view.near(),
                    depth: &depth.v_depth,
                    out: target.view,
                    format: target.format,
                };
                l.encode(&self.device, &self.queue, &mut enc, &shot);
            }
        }
        steps::at(Step::Hud);
        let th = std::time::Instant::now();
        let hud = self.hud.get_or_insert_with(|| crate::play::hud::HudRenderer::new(&self.device, &self.queue));
        hud.encode(&self.device, &self.queue, &mut enc, target.view, target.format, target.width, target.height, &frame.rects, &frame.hud, &frame.marks);
        self.last_encode_ms.0[5] = prep_ms;
        self.last_encode_ms.0[6] = th.elapsed().as_secs_f32() * 1000.0;
        if let Some(gt) = &self.gpu_timer {
            gt.mark(&mut enc, "hud");
        }
        if let Some(c) = self.play_copy.take() {
            c.encode(&mut enc);
        }
        if let Some(gt) = &self.gpu_timer {
            gt.mark(&mut enc, "readback");
            gt.finish(&mut enc);
        }
        steps::at(Step::Submit);
        let ts = std::time::Instant::now();
        let index = self.queue.submit([enc.finish()]);
        self.play_index = Some(index.clone());
        self.staging.submitted();
        if let Some(gt) = &self.gpu_timer {
            gt.submitted(index);
        }
        if self.nudge {
            self.queue.submit([]);
        }
        self.last_encode_ms.0[4] = ts.elapsed().as_secs_f32() * 1000.0;
        let stats = PlayStats { internal: (iw, ih), draws, streamed_vertices: self.dyn_cache.streamed_vertices, moved_vertices: self.mover.vertices(), uploads: self.dyn_cache.uploads, cpu_ms: t0.elapsed().as_secs_f32() * 1000.0 };
        self.last_play_stats = stats;
        stats
    }

    /// Headless play frame: [`Self::render_play`] into an RGBA8 image.
    pub fn render_play_image(&mut self, frame: &PlayFrame, overlays: &mut [&mut dyn OverlayPass], width: u32, height: u32, render_scale: f32) -> image::RgbaImage {
        steps::at(Step::Target);
        let (out, view) = self.out_texture(width, height);
        let target = PlayTarget { view: &view, format: OUT, width, height, render_scale };
        // The copy to the CPU is part of the frame's own submission: as a second one it was
        // done a whole frame late on SexOS. `FP_READBACK_SPLIT=1` brings that back to compare.
        let started = if self.readback_split {
            self.render_play(frame, overlays, &target);
            self.readback_start(&out, width, height)
        } else {
            let copy = self.play_copy(&out, width, height);
            self.play_copy = Some(copy.clone());
            self.render_play(frame, overlays, &target);
            copy.start(self.play_index.take().expect("submitted"))
        };
        let ready = if self.pipelined_readback {
            // hand back the previous frame while this one renders (one frame of delay)
            match self.pending_read.replace(started) {
                Some(prev) if (prev.w, prev.h) == (width, height) => prev,
                // The first frame at this size has none before it: read it a second time and
                // leave its own copy pending. Taking that one instead would leave nothing for the
                // next frame either, and every frame would wait for itself.
                _ => self.readback_start(&out, width, height),
            }
        } else {
            self.pending_read = None;
            started
        };
        let behind = self.pipelined_readback as u32;
        self.late_early = self.late_look.as_ref().is_some_and(|l| l.taken(l.frame().wrapping_sub(behind)).is_some());
        let img = self.readback_finish(ready);
        steps::at(Step::Times);
        if let Some(gt) = &self.gpu_timer {
            if let Some(t) = gt.read(&self.device) {
                self.last_gpu_times = Some(t);
            }
        }
        img
    }

    /// [`Self::render_play`] with the picture going to `shower`. `false` when its thread is gone.
    pub(crate) fn render_play_shown(&mut self, frame: &PlayFrame, overlays: &mut [&mut dyn OverlayPass], width: u32, height: u32, render_scale: f32, shower: &crate::show::Shower) -> bool {
        steps::at(Step::Target);
        let (out, view) = self.out_texture(width, height);
        let copy = self.play_copy(&out, width, height);
        self.play_copy = Some(copy.clone());
        self.render_play(frame, overlays, &PlayTarget { view: &view, format: OUT, width, height, render_scale });
        let submitted = std::time::Instant::now();
        let read = copy.start(self.play_index.take().expect("submitted"));
        steps::at(Step::Wait);
        let late = self.late_look.as_ref().filter(|l| l.view.is_some()).map(|l| (l.records(), l.frame()));
        let given = shower.give(crate::show::Coming { buf: read.buf, mapped: read.rx.into_inner().expect("readback"), submitted, size: [width, height], stride: read.bpr, late, recycle: Some(self.readback_pool.clone()) });
        self.last_readback_ms = (submitted.elapsed().as_secs_f32() * 1000.0, 0.0);
        steps::at(Step::Times);
        if let Some(t) = self.gpu_timer.as_ref().and_then(|gt| gt.read(&self.device)) {
            self.last_gpu_times = Some(t);
        }
        given
    }

    /// Resolve this frame's dynamic draws to GPU geometry: meshes kept for [`KEPT_FROM`]
    /// consecutive frames get their own buffers (keyed by `Arc` pointer, held
    /// by a `Weak` so the address can never be reused while cached); new
    /// `Arc`s are appended to one per-frame streaming vertex/index buffer.
    /// Returns the number of draws.
    fn prepare_dyn(&mut self, draws: &[DynDraw], textured: &[TexturedDraw], sight: Option<crate::far::Sight>) -> u32 {
        let mut groups = std::mem::take(&mut self.dyn_cache.scratch_groups);
        groups.clear();
        groups.reserve(textured.len());
        for d in textured {
            groups.push(self.tex_group(d));
        }
        self.tex_cache_evict();
        let c = &mut self.dyn_cache;
        c.frame += 1;
        let frame = c.frame;
        c.items.clear();
        c.streamed_vertices = 0;
        c.uploads = 0;
        // streamed meshes are copied once, straight into the staging memory of
        // the stream buffers (no intermediate Vec)
        let mut streamed = std::mem::take(&mut c.scratch_streamed);
        streamed.clear();
        let (mut nv, mut ni) = (0usize, 0usize);
        let mut inst = std::mem::take(&mut c.scratch_inst);
        inst.clear();
        c.tex_groups.clear();
        self.skinner.begin();
        self.mover.begin();
        c.moved.clear();
        let mut moved = std::mem::take(&mut c.scratch_moved);
        moved.clear();
        // a look + bounds walk over all of a new moving mesh: several threads, once per mesh
        let looks: HashMap<usize, (Option<u64>, (Vec3, Vec3))> = {
            let on = self.mover.on();
            let new: HashMap<usize, &Arc<Mesh>> = draws
                .iter()
                .filter(|d| d.skin.is_none())
                .map(|d| &d.mesh)
                .chain(textured.iter().filter(|d| d.skin.is_none()).map(|d| &d.mesh))
                .map(|m| (Arc::as_ptr(m) as usize, m))
                .filter(|(key, m)| !m.vertices.is_empty() && c.meshes.get(key).is_none_or(|e| on && e.gpu.is_none() && e.look.is_none()))
                .collect();
            let new: Vec<_> = new.into_iter().collect();
            crate::workers::each(&new, |(key, m)| (*key, (on.then(|| crate::gpu_move::look_of(m)), m.bounds()))).into_iter().collect()
        };
        steps::at(Step::Prepare);
        let all = draws.iter().map(|d| (&d.mesh, d.model, None, d.skin.as_ref())).chain(textured.iter().enumerate().map(|(k, d)| (&d.mesh, d.model, Some(k), d.skin.as_ref())));
        // textured draws carry their wetness in the instance's spare `tint.w`
        for (mesh, model, tex, skin) in all {
            if tex.is_some_and(|k| groups[k].is_none()) {
                continue;
            }
            if mesh.indices.is_empty() || mesh.vertices.is_empty() || !model.is_finite() || model.determinant().abs() < 1e-12 {
                continue;
            }
            let key = Arc::as_ptr(mesh) as usize;
            let e = c.meshes.entry(key).or_insert_with(|| {
                let known = looks.get(&key);
                let (lo, hi) = known.map_or_else(|| mesh.bounds(), |k| k.1);
                DynEntry { _weak: Arc::downgrade(mesh), gpu: None, last: 0, streak: 0, center: (lo + hi) * 0.5, radius: (hi - lo).length() * 0.5, far: Default::default(), look: known.and_then(|k| k.0) }
            });
            if e.last + 1 == frame {
                e.streak += 1;
            } else if e.last != frame {
                e.streak = 1;
            }
            e.last = frame;
            // a whole model coming into view at once would swell the stream buffers for good
            if e.gpu.is_none() && (e.streak >= KEPT_FROM || skin.is_some() || nv + mesh.vertices.len() > STREAM_VERTICES) {
                e.gpu = Some(upload_mesh(&self.device, mesh, "dyn mesh"));
                c.uploads += 1;
            }
            let sc = model.x_axis.truncate().length().max(model.y_axis.truncate().length()).max(model.z_axis.truncate().length());
            let (pos, radius) = (model.transform_point3(e.center), e.radius * sc);
            // a texture's seams would come apart
            let cell = sight.filter(|_| tex.is_none()).map_or(0.0, |s| s.cell(pos, radius));
            if e.gpu.is_some() {
                e.far.want(&self.device, mesh, e.radius, cell / sc);
            }
            let src = if let Some(sk) = skin {
                DynSrc::Skinned { key, base: self.skinner.add(&self.device, sk) as i32 }
            } else if e.gpu.is_some() {
                DynSrc::Cached(key)
            } else if let Some(m) = e.look.and_then(|l| self.mover.add(&self.device, l, mesh, e.radius, cell / sc)) {
                moved.push(mesh.clone());
                c.moved.push(m);
                DynSrc::Moved(c.moved.len() - 1)
            } else {
                let base = nv as i32;
                let first = ni as u32;
                nv += mesh.vertices.len();
                ni += mesh.indices.len();
                streamed.push(mesh.clone());
                c.streamed_vertices += mesh.vertices.len() as u32;
                DynSrc::Stream { first, count: mesh.indices.len() as u32, base }
            };
            c.items.push(DynItem { src, tex, pos, radius, scale: sc, cell });
            c.tex_groups.push(tex.and_then(|k| groups[k].clone()));
            inst.push(InstanceRaw::from_mat(model, [1.0; 3], tex.map_or(0.0, |k| textured[k].wet.clamp(0.0, 1.0))));
        }
        c.meshes.retain(|_, e| e.stays(frame));
        steps::at(Step::Pack);
        let dev = &self.device;
        let q = &self.queue;
        let grow = |slot: &mut Option<(wgpu::Buffer, u64)>, bytes: &[u8], usage: wgpu::BufferUsages, label: &str| {
            if bytes.is_empty() {
                return;
            }
            let need = bytes.len() as u64;
            if slot.as_ref().is_none_or(|(_, cap)| *cap < need) {
                let cap = need.next_power_of_two().max(65536);
                *slot = Some((dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: cap, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
            }
            q.write_buffer(&slot.as_ref().expect("dyn buffer").0, 0, bytes);
        };
        let room = |slot: &mut Option<(wgpu::Buffer, u64)>, need: u64, usage: wgpu::BufferUsages, label: &str| {
            if slot.as_ref().is_none_or(|(_, cap)| *cap < need) {
                let cap = need.next_power_of_two().max(65536);
                *slot = Some((dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: cap, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
            }
            slot.as_ref().expect("dyn buffer").0.clone()
        };
        if nv > 0 || !moved.is_empty() {
            let (vertices, indices) = ((nv * std::mem::size_of::<Vertex>()) as u64, (ni * 4) as u64);
            let places = self.mover.pack(&moved);
            let (whole, all) = (vertices + indices, vertices + indices + places.len() as u64);
            let parts: Vec<&[u8]> = streamed.iter().map(|m| bytemuck::cast_slice(&m.vertices)).chain(streamed.iter().map(|m| bytemuck::cast_slice(&m.indices))).chain([places]).collect();
            let mut view = self.staging.open(dev, all).get_mapped_range_mut(0..all).expect("staging is mapped");
            copy_all(view.slice(..), &parts);
            drop(view);
            if nv > 0 {
                self.staging.copy(0, &room(&mut c.stream_vb, vertices, wgpu::BufferUsages::VERTEX, "dyn stream vb"), vertices);
                self.staging.copy(vertices, &room(&mut c.stream_ib, indices, wgpu::BufferUsages::INDEX, "dyn stream ib"), indices);
            }
            if all > whole {
                self.staging.copy(whole, self.mover.moved_buffer(dev), all - whole);
            }
        }
        grow(&mut c.inst, bytemuck::cast_slice(&inst), wgpu::BufferUsages::VERTEX, "dyn instances");
        let count = c.items.len() as u32;
        // Clear before storing back so Arc<Mesh> / Arc<BindGroup> references drop immediately.
        streamed.clear();
        moved.clear();
        groups.clear();
        inst.clear();
        c.scratch_streamed = streamed;
        c.scratch_moved = moved;
        c.scratch_groups = groups;
        c.scratch_inst = inst;
        count
    }

    /// The triangles of everything that moves, where `cell` metres do not show.
    fn dyn_tris(&self, cell: f32) -> u64 {
        self.dyn_cache.items.iter().map(|it| u64::from(self.dyn_cache.corners(it, cell)) / 3).sum()
    }

    #[cfg(test)]
    pub(crate) fn far_tris(&self) -> u64 {
        self.dyn_tris(0.0)
    }

    /// Draw the prepared dynamic meshes whose bounds pass `keep`. `cell`: what is smaller does not
    /// show here even close by (a shadow map's texel), in metres.
    fn draw_dyn(&self, rp: &mut wgpu::RenderPass, cell: f32, keep: impl Fn(&DynItem) -> bool) {
        let cell = if self.far { cell } else { 0.0 };
        let c = &self.dyn_cache;
        let Some((inst, _)) = &c.inst else { return };
        if c.items.is_empty() {
            return;
        }
        rp.set_vertex_buffer(1, inst.slice(..));
        let mut state = DynBindState::default();
        for (k, it) in c.items.iter().enumerate() {
            if it.tex.is_some() || !keep(it) {
                continue;
            }
            Self::draw_item(rp, c, k, it, cell, &mut state);
        }
    }

    /// Draw the prepared textured models (`blend` selects the alpha-blended
    /// or the alpha-tested ones) whose bounds pass `keep`. The pipeline must
    /// be set; group 1 is bound per item.
    fn draw_tex(&self, rp: &mut wgpu::RenderPass, textured: &[TexturedDraw], blend: Option<bool>, keep: impl Fn(&DynItem) -> bool) {
        let c = &self.dyn_cache;
        let Some((inst, _)) = &c.inst else { return };
        rp.set_vertex_buffer(1, inst.slice(..));
        let mut state = DynBindState::default();
        for (k, it) in c.items.iter().enumerate() {
            let Some(ti) = it.tex else { continue };
            if blend.is_some_and(|b| textured.get(ti).is_none_or(|d| d.blend != b)) || !keep(it) {
                continue;
            }
            let Some(bg) = &c.tex_groups[k] else { continue };
            let bg_ptr = Arc::as_ptr(bg) as usize;
            if state.bg != bg_ptr {
                rp.set_bind_group(1, bg.as_ref(), &[]);
                state.bg = bg_ptr;
            }
            Self::draw_item(rp, c, k, it, 0.0, &mut state);
        }
    }

    fn draw_item(rp: &mut wgpu::RenderPass, c: &DynCache, k: usize, it: &DynItem, cell: f32, state: &mut DynBindState) {
        // `it.cell` holds for shadows too: they fall near what throws them, as small in the picture
        let cell = it.cell.max(cell) / it.scale;
        let k = k as u32;
        let mut bind_and_draw = |vb: &wgpu::Buffer, ib: &wgpu::Buffer, range: std::ops::Range<u32>, base: i32| {
            let vb_ptr = std::ptr::from_ref(vb) as usize;
            if state.vb != vb_ptr {
                rp.set_vertex_buffer(0, vb.slice(..));
                state.vb = vb_ptr;
            }
            let ib_ptr = std::ptr::from_ref(ib) as usize;
            if state.ib != ib_ptr {
                rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                state.ib = ib_ptr;
            }
            rp.draw_indexed(range, base, k..k + 1);
        };
        match it.src {
            DynSrc::Cached(key) => {
                let Some((e, m)) = c.meshes.get(&key).and_then(|e| Some((e, e.gpu.as_ref()?))) else { return };
                let (indices, count) = e.far.step(cell).map_or((&m.ib, m.count), |s| (&s.indices, s.count));
                bind_and_draw(&m.vb, indices, 0..count, 0);
            }
            DynSrc::Skinned { key, base } => {
                let (Some(vb), Some((e, m))) = (&c.skin_vb, c.meshes.get(&key).and_then(|e| Some((e, e.gpu.as_ref()?)))) else { return };
                let (indices, count) = e.far.step(cell).map_or((&m.ib, m.count), |s| (&s.indices, s.count));
                bind_and_draw(vb, indices, 0..count, base);
            }
            DynSrc::Moved(at) => {
                let (Some(vb), Some(m)) = (&c.moved_vb, c.moved.get(at)) else { return };
                let (indices, count) = m.far.step(cell).map_or((&m.indices, m.count), |s| (&s.indices, s.count));
                bind_and_draw(vb, indices, 0..count, m.base);
            }
            DynSrc::Stream { first, count, base } => {
                let (Some((vb, _)), Some((ib, _))) = (&c.stream_vb, &c.stream_ib) else { return };
                bind_and_draw(vb, ib, first..first + count, base);
            }
        }
    }

    /// GPU view of an imported texture (uploaded once per `Arc`, full CPU mip chain).
    fn tex_view(&mut self, t: &crate::play::Texture, srgb: bool) -> usize {
        let key = Arc::as_ptr(t) as usize;
        let frame = self.dyn_cache.frame + 1;
        if let Some(e) = self.tex_cache.tex.get_mut(&(key, srgb)) {
            e.last = frame;
            return key;
        }
        let mips = tex_mips(t, srgb);
        let mut bytes = Vec::new();
        for m in &mips {
            bytes.extend_from_slice(m.as_raw());
        }
        let tex = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("model texture"),
                size: wgpu::Extent3d { width: t.width().max(1), height: t.height().max(1), depth_or_array_layers: 1 },
                mip_level_count: mips.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::MipMajor,
            &bytes,
        );
        self.tex_cache.tex.insert((key, srgb), TexEntry { _weak: Arc::downgrade(t), view: tex.create_view(&Default::default()), last: frame });
        key
    }

    /// Bind group for a textured draw's (albedo, normal, metal-rough).
    fn tex_group(&mut self, d: &TexturedDraw) -> Option<Arc<wgpu::BindGroup>> {
        if d.albedo.width() == 0 || d.albedo.height() == 0 {
            return None;
        }
        let a = self.tex_view(&d.albedo, true);
        let n = d.normal.as_ref().map(|t| self.tex_view(t, false)).unwrap_or(0);
        let m = d.metal_rough.as_ref().map(|t| self.tex_view(t, false)).unwrap_or(0);
        let frame = self.dyn_cache.frame + 1;
        if let Some((g, last)) = self.tex_cache.groups.get_mut(&[a, n, m]) {
            *last = frame;
            return Some(g.clone());
        }
        let tc = &self.tex_cache;
        let view = |k: usize, srgb: bool, dflt: &'_ wgpu::TextureView| -> wgpu::TextureView { tc.tex.get(&(k, srgb)).map(|e| e.view.clone()).unwrap_or_else(|| dflt.clone()) };
        let va = view(a, true, &self.tex_white);
        let vn = view(n, false, &self.tex_flat_normal);
        let vm = view(m, false, &self.tex_white);
        use wgpu::BindingResource as R;
        let g = Arc::new(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("textured"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: R::TextureView(&va) },
                wgpu::BindGroupEntry { binding: 1, resource: R::TextureView(&vn) },
                wgpu::BindGroupEntry { binding: 2, resource: R::TextureView(&vm) },
                wgpu::BindGroupEntry { binding: 3, resource: R::Sampler(&self.sampler_tex) },
            ],
        }));
        self.tex_cache.groups.insert([a, n, m], (g.clone(), frame));
        Some(g)
    }

    /// Drop textures and bind groups unused for ~10 s (or whose image is gone).
    fn tex_cache_evict(&mut self) {
        let frame = self.dyn_cache.frame + 1;
        let tc = &mut self.tex_cache;
        tc.groups.retain(|_, (_, last)| *last + 1200 > frame);
        tc.tex.retain(|_, e| e.last + 1200 > frame && e._weak.strong_count() > 0);
    }

    /// The live sea grid: rebuilt only when the eye leaves its snap cell
    /// (2 m near the water, coarser higher up) so walking does not re-upload
    /// the ~360k-vertex grid every frame.
    fn live_sea(&mut self, eye: Vec3) {
        let ay = eye.y.abs();
        let g = if ay < 40.0 { 2.0 } else if ay < 200.0 { 8.0 } else { 32.0 };
        let yb = (ay.max(1.0).log2() * 4.0).round() as i32;
        let key = [(eye.x / g).round() as i32, (eye.z / g).round() as i32, yb, g as i32];
        if self.sea_cache.as_ref().is_some_and(|(k, _)| *k == key) {
            return;
        }
        let c = Vec3::new(key[0] as f32 * g, 2f32.powf(yb as f32 / 4.0), key[1] as f32 * g);
        self.sea_cache = Some((key, upload_mesh(&self.device, &build_sea(c), "sea live")));
    }

    /// Encode one full frame (shadows, opaque + dynamic draws, glass, water,
    /// falls, overlays, AO, medium, bloom, grade into `out_view`) onto `enc`.
    #[allow(clippy::too_many_arguments)]
    fn encode_frame(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        view: &View,
        iw: u32,
        ih: u32,
        live: bool,
        draws: &[DynDraw],
        textured: &[TexturedDraw],
        overlays: &mut [&mut dyn OverlayPass],
        out_view: &wgpu::TextureView,
        out_format: wgpu::TextureFormat,
    ) {
        let fenv = frame_env();
        let (eye, wave_over) = self.sea.eye(view.eye, view.time);
        let view = &View { eye, target: view.target + eye - view.eye, ..view.clone() };
        let prof = live && fenv.play_profile;
        let tp = std::time::Instant::now();
        let t = self.targets(iw, ih);
        self.final_pipeline(out_format);
        if let Some(vb) = &mut self.visbuf {
            vb.prepare(&self.device, iw, ih);
        }
        // ---- water (IFFT ocean stepped to the view time: warm-up for captures,
        // incremental single-encoder step in live play)
        let sea_capture = if live && self.live_ocean {
            self.ocean.encode_advance_to(&self.device, &self.queue, enc, view.time);
            self.live_sea(view.eye);
            None
        } else {
            self.ocean.step_to(&self.device, &self.queue, view.time);
            if live {
                self.live_sea(view.eye);
                None
            } else {
                Some(upload_mesh(&self.device, &build_sea(view.eye), "sea"))
            }
        };
        let has_dyn = (!draws.is_empty() || !textured.is_empty()) && !self.dyn_cache.items.is_empty();
        let has_tex = !textured.is_empty() && has_dyn;
        let t_ocean = tp.elapsed();
        steps::at(Step::Ground);
        // ---- ground foliage: stream the tiles around the eye (all at once for captures,
        // a few per frame live) and re-upload the thinned instance lists when the eye moved
        if let Some(gr) = self.grass.as_mut() {
            let moved = gr.stream.center.is_none_or(|c| c.distance(view.eye) > 1.5);
            let made = gr.stream.update(&gr.field, view.eye, if live { 6 } else { usize::MAX });
            if moved || made > 0 || !live {
                use foreplay_render::mst_ground_system::GroundFoliageSpecies as Sp;
                for (k, sp) in [Sp::GrassPatch, Sp::ForestFernDebris, Sp::Wildflower, Sp::PebbleCluster].into_iter().enumerate() {
                    gr.resident[k] = gr.gpu.update_species_instances(&self.queue, sp, &gr.stream.gathered[k]);
                }
                if fenv.grass_stats {
                    // Pre-frustum upper bound: every resident instance drawn at its distance LOD.
                    let mut tris = 0u64;
                    for (k, sp) in [Sp::GrassPatch, Sp::ForestFernDebris, Sp::Wildflower, Sp::PebbleCluster].into_iter().enumerate() {
                        let ic = gr.gpu.species_lod_index_counts(sp);
                        for inst in &gr.stream.gathered[k] {
                            let d = Vec3::new(inst.pos_scale[0], inst.pos_scale[1], inst.pos_scale[2]).distance(view.eye);
                            let lod = crate::grassfield::GRASS_LODS.iter().position(|&r| d < r).unwrap_or(2);
                            tris += u64::from(ic[lod] / 3);
                        }
                    }
                    eprintln!("grass: tiles {} resident {:?} (grass/fern/flower/pebble) tris<= {} lod0 tris/inst {:?}",
                        made, gr.resident, tris,
                        [Sp::GrassPatch, Sp::ForestFernDebris, Sp::Wildflower, Sp::PebbleCluster].map(|s| gr.gpu.species_lod_index_counts(s).map(|c| c / 3)));
                }
            }
            let mut spheres = [[0.0f32; 4]; foreplay_render::mst_ground_system::MAX_TRAMPLE_SPHERES];
            let mut near: Vec<(Vec3, f32)> = self.trample.iter().copied().filter(|(c, r)| c.is_finite() && *r > 0.0 && c.distance(view.eye) < crate::grassfield::GRASS_FAR).collect();
            near.sort_by(|a, b| a.0.distance_squared(view.eye).total_cmp(&b.0.distance_squared(view.eye)));
            for (s, (c, r)) in spheres.iter_mut().zip(near.iter()) {
                *s = [c.x, c.y, c.z, *r];
            }
            gr.gpu.set_trample_spheres(spheres);
        }
        // [alive] ground marks: recentre on the camera, press this frame's
        // stamps, relax / dry with the weather, upload
        let alive_deform_bounds = {
            let dt = self.deform_t.map_or(0.0, |t0| (view.time - t0).clamp(0.0, 0.5));
            self.deform_t = Some(view.time);
            let wet = self.env.puddles.max(self.env.wet * 0.5);
            let stamps = std::mem::take(&mut self.ground_stamps);
            match self.deform.as_mut() {
                Some(d) => {
                    d.recenter_if_needed([view.eye.x, view.eye.z], DEFORM_SNAP);
                    let (o, sz) = (d.origin_xz(), d.size_xz());
                    for st in stamps.iter().filter(|st| st.pos.x > o[0] + 0.5 && st.pos.z > o[1] + 0.5 && st.pos.x < o[0] + sz[0] - 0.5 && st.pos.z < o[1] + sz[1] - 0.5) {
                        if st.depth > 0.0 {
                            d.stamp_footprint(st.pos.x, st.pos.z, st.radius, st.depth, st.vel.to_array(), st.soft);
                        } else {
                            // skid mark: rubber laid down, no dent (a hair of depth
                            // so the field registers compaction)
                            d.stamp_footprint(st.pos.x, st.pos.z, st.radius, 0.002, st.vel.to_array(), true);
                        }
                    }
                    if dt > 0.0 || !stamps.is_empty() {
                        d.step_recovery(dt, wet, 0.0);
                    }
                    // cell centres to the storage buffer, at most 12 times a second
                    if d.is_dirty() && (view.time - self.deform_sent).abs() > 1.0 / 12.0 {
                        self.deform_sent = view.time;
                        let (o, sz) = (d.origin_xz(), d.size_xz());
                        let n = DEFORM_RES;
                        self.deform_cells.clear();
                        self.deform_cells.reserve(n * n);
                        for j in 0..n {
                            let z = o[1] + (j as f32 + 0.5) / n as f32 * sz[1];
                            for i in 0..n {
                                let x = o[0] + (i as f32 + 0.5) / n as f32 * sz[0];
                                self.deform_cells.push(d.sample_cpu(x, z));
                            }
                        }
                        self.queue.write_buffer(&self.deform_buf, 0, bytemuck::cast_slice(&self.deform_cells));
                        d.upload_if_dirty(&self.queue);
                    }
                    if fenv.debug_deform {
                        eprintln!("[deform] t {:.2} stamps {} mass {:.4} bounds {:?} eye {:?}", view.time, stamps.len(), d.total_height_mass(), d.bounds_uniform(), view.eye);
                    }
                    d.bounds_uniform()
                }
                None => [0.0, 0.0, 0.0, 0.0],
            }
        };
        let mut falls_cache = if live { self.falls_live.take() } else { None };
        // wide shadow map: reuse last frame's while the light barely moved
        let (shadow_c, reuse_shadow) = {
            let sun = self.env.sun_dir.normalize_or(sun_dir());
            let r = view.shadow_radius;
            let every = fenv.shadow_every();
            match self.shadow_cache {
                Some((c, s, cr, age)) if live && age + 1 < every && cr == r && s.dot(sun) > 0.999_99 && c.distance(view.shadow_center) < r * 0.04 => {
                    self.shadow_cache = Some((c, s, cr, age + 1));
                    (c, true)
                }
                _ => {
                    self.shadow_cache = live.then_some((view.shadow_center, sun, r, 0));
                    (view.shadow_center, false)
                }
            }
        };
        let mut inst_kept = if live { self.inst_buf.take() } else { None };
        let this: &Self = self;
        let sea_gpu = match &sea_capture {
            Some(m) => m,
            None => &this.sea_cache.as_ref().expect("live sea").1,
        };
        let final_pipe = &this.final_pipes[&out_format];

        // ---- camera
        steps::at(Step::Frame);
        let aspect = iw as f32 / ih as f32;
        let near = view.near();
        let proj = Mat4::perspective_infinite_reverse_rh(view.fov_deg.to_radians(), aspect, near);
        let gaze = (view.target - view.eye).normalize_or(Vec3::Z);
        let roll = this.env.camera_roll.clamp(-0.32, 0.32);
        let up = bevy_math::Quat::from_axis_angle(gaze, roll) * Vec3::Y;
        let viewm = Mat4::look_at_rh(view.eye, view.target, up);
        let vp = proj * viewm;
        let frustum_vp = Mat4::perspective_rh(view.fov_deg.to_radians(), aspect, near, 60_000.0) * viewm;
        let frustum = foreplay_render::pipeline::Frustum::from_view_projection(&frustum_vp);
        let env = this.env;
        let sun = env.sun_dir.normalize_or(sun_dir());
        let r = view.shadow_radius;
        let light_view = Mat4::look_at_rh(shadow_c + sun * r * 3.0, shadow_c, Vec3::Y);
        let light_proj = Mat4::orthographic_rh(-r, r, -r, r, 0.0, r * 6.0);
        let shadow_mat = light_proj * light_view;
        // near cascade: a tight map in front of the camera (close-ups get
        // crisp contact-scale shadows; the wide map still covers the island)
        let fwd = (view.target - view.eye).normalize();
        let near_r = (r * 0.42).clamp(28.0, 150.0);
        let t_ground = if fwd.y < -0.01 { (view.eye.y - view.shadow_center.y.max(0.0)) / -fwd.y } else { f32::MAX };
        let near_center = view.eye + fwd * (near_r * 0.85).min(t_ground.max(near_r * 0.3));
        // snap to whole texels so the cascade does not swim
        let near_texel = 2.0 * near_r / SHADOW_SIZE as f32;
        let near_back = (near_r * 3.0).max(450.0);
        let near_view = Mat4::look_at_rh(near_center + sun * near_back, near_center, Vec3::Y);
        let nc = near_view.transform_point3(near_center);
        let snap = Vec3::new((nc.x / near_texel).round() * near_texel - nc.x, (nc.y / near_texel).round() * near_texel - nc.y, 0.0);
        let near_view = Mat4::from_translation(snap) * near_view;
        let near_proj = Mat4::orthographic_rh(-near_r, near_r, -near_r, near_r, 0.0, near_back + near_r * 3.0);
        let shadow_near = near_proj * near_view;
        // the near map only pays off when it is much finer than the wide one
        // and only when it lands near the ground (aerials keep the wide map)
        // in the cave its own lamps light whatever moves there, day and night
        let mut close: Vec<[f32; 4]> = env.point_lights.to_vec();
        if let Some(cave) = this.caves.iter().find(|c| c.inside(view.eye)) {
            close.extend(cave.lamp_lights(view.eye));
        }
        let (lamps, lamp_n) = alive_pick_lamps(&this.alive_lamps, view.eye, fwd, env.night.max(env.flash * 0.0), &close);
        let near_on = near_r < r * 0.75 && near_center.y - view.shadow_center.y.max(0.0) < near_r * 0.8 && this.graphics.fine_shadows && !fenv.post_no_near;
        // Tryst: the eye opens up under trees
        let woods_eye = match &this.grass {
            Some(gr) if this.graphics.bright_woods => crate::tryst_floor::eye_in_woods(&gr.field, view.eye, fwd),
            _ => 1.0,
        };
        let g = Globals {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            shadow_mat: shadow_mat.to_cols_array_2d(),
            cam_pos: view.eye.extend(view.time).to_array(),
            sun_dir: sun.extend(env.sun_intensity).to_array(),
            sun_color: env.sun_color.extend(view.exposure * EXPOSURE_AGX * env.exposure * woods_eye).to_array(),
            screen: [iw as f32, ih as f32, 1.0 / iw as f32, 1.0 / ih as f32],
            params: [near, 0.00006, env.cloud_cover, (env.wind.length() / GRASS_WIND.length()).clamp(0.3, 4.0)],
            tunnel: this.tunnel,
            tunnel2: [this.tunnel2[0], this.tunnel2[1], this.tunnel2[2], 2.0 * r / SHADOW_SIZE as f32],
            dome0: [this.domes[0][0], this.domes[0][1], this.domes[0][2], f32::from(this.terrain_geometry[2] > crate::layout::CELL)],
            dome1: [this.domes[1][0], this.domes[1][1], this.domes[1][2], wave_over],
            extent: [this.terrain_geometry[0], this.terrain_geometry[1], this.terrain_geometry[2], if this.grass.is_some() { 1.0 } else { 0.0 }],
            grade: [1.2, 1.1, 0.5, env.bend],
            shadow_near: shadow_near.to_cols_array_2d(),
            // depth bias in NDC: ~2.5 texels of the near map, wide map as before
            cascade: [near_texel, near_texel * 2.5 / (near_back + near_r * 3.0), 0.0004, if near_on { 1.0 } else { 0.0 }],
            post: if !this.graphics.corner_shade || fenv.post_no_ao { [0.0, 0.0, 0.0, 0.55] } else { [1.0, 1.0, 0.35, 0.55] },
            lens: [0.0012, 0.14, 0.006, 0.13],
            atmo: [0.00008 * env.fog, 0.000055 * env.fog, env.cloud_boost, 0.05],
            alive: [
                [env.night, env.sky_scale, env.ambient, env.flash],
                env.moon_dir.normalize_or(Vec3::Y).extend(env.wet).to_array(),
                env.sky_tint.extend(env.puddles).to_array(),
                [env.wind.x, env.wind.y, env.rain, lamp_n as f32],
                alive_deform_bounds,
                [env.cloud_light, env.night, 1.0 + env.night * 0.8, env.night * (1.0 - env.cloud_cover.clamp(0.0, 1.0)).powf(0.7)],
            ],
            lamps,
        };
        this.queue.write_buffer(&this.globals, 0, bytemuck::bytes_of(&g));
        let g_near = Globals { shadow_mat: shadow_near.to_cols_array_2d(), ..g };
        this.queue.write_buffer(&this.globals_near, 0, bytemuck::bytes_of(&g_near));

        // ---- per-view instance culling
        let cos_half = ((view.fov_deg.to_radians() * 0.5).tan() * (1.0 + aspect * aspect).sqrt()).atan().cos();
        let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
        // Pre-padded cones for neighborhood (+0.001 rad) and dynamic (+0.05 rad) culling.
        let (cos_half_hood, sin_half_hood) = pad_cone(cos_half, sin_half, 0.001);
        let (cos_half_dyn, sin_half_dyn) = pad_cone(cos_half, sin_half, 0.05);
        // by set: where the seen, the shadows and the near shadows begin in the buffer, and how many
        let mut inst_bufs: Vec<(usize, u32, u32, u32, u32)> = Vec::new();
        let mut near_bufs: Vec<(usize, u32, u32)> = Vec::new();
        let foliage_uniforms = foreplay_render::gpu_foliage_cull::GpuCullUniforms::from_frustum(&frustum, view.eye, 0, Vec3::ZERO, view.time);
        let sky_t = std::time::Instant::now();
        steps::at(Step::Skyline);
        let skyline = if this.skyline { foreplay_tryst::skyline::Skyline::look(view.eye, 2600.0, |x, z| this.ground.low(x, z)) } else { Default::default() };
        let sky_t = sky_t.elapsed();
        let hidden: [std::sync::atomic::AtomicUsize; 4] = Default::default();
        let (sets, sea) = (&this.sets, &this.sea);
        // a long lens sees the finer steps from farther away
        // `FP_HOODS=0` looks at every single thing
        let whole = !fenv.hoods_on();
        let zoom = (view.fov_deg.to_radians() * 0.5).tan() / 30.0_f32.to_radians().tan();
        steps::at(Step::Choose);
        // whether anything in the neighbourhood could be drawn at all
        let hood_counts = |s: &GpuSet, h: &crate::cull::Hood| -> bool {
            // they swim somewhere else
            if !s.swim.is_empty() {
                return true;
            }
            let d = h.mid - view.eye;
            let dist = d.length();
            let (first, last) = ((dist - h.radius).max(0.0), dist + h.radius);
            // the steps, 0.14 either way for each thing's own distance, and three times as far for shadows
            if first * zoom * 0.859 >= s.step[1] || last * zoom * 3.0 * 1.141 < s.step[0] {
                return false;
            }
            let ahead = || sphere_in_cone(d.dot(fwd), dist, h.radius, cos_half_hood, sin_half_hood);
            let seen = match &s.foliage {
                Some(_) => {
                    let u = &foliage_uniforms;
                    first <= u.camera_pos_max_dist[3].min(u.lod_distances[2]) && u.frustum_planes.iter().all(|p| p[0] * h.mid.x + p[1] * h.mid.y + p[2] * h.mid.z + p[3] >= -h.radius)
                }
                None => first < s.max_dist && ahead(),
            };
            if seen {
                return true;
            }
            if !s.casts_shadow || first >= s.max_dist {
                return false;
            }
            let wide = !reuse_shadow && Vec2::new(h.mid.x - shadow_c.x, h.mid.z - shadow_c.z).length() < r + h.radius && first < r * 2.5;
            wide || near_on && {
                let q = shadow_near.project_point3(h.mid);
                let m = 1.0 + h.radius / near_r;
                q.x.abs() < m && q.y.abs() < m && q.z < 1.0 + h.radius / near_back
            }
        };
        // Look at what is left on all cores: work items are runs of
        // instances, results come back in order.
        const CHUNK: usize = 1024;
        let mut items: Vec<(usize, usize, usize)> = Vec::new();
        for (k, s) in sets.iter().enumerate() {
            for h in s.hoods.iter().filter(|h| whole || hood_counts(s, h)) {
                match items.last_mut() {
                    Some((k0, a, b)) if *k0 == k && *b == h.a && h.b - *a <= CHUNK => *b = h.b,
                    _ => items.push((k, h.a, h.b)),
                }
            }
        }
        let cull_item = |&(k, a, b): &(usize, usize, usize)| -> [Vec<InstanceRaw>; 3] {
            let _part = steps::part();
            let s = &sets[k];
            let (mut vis, mut shadow, mut near) = (Vec::new(), Vec::new(), Vec::new());
            let mut local_hidden = [0usize; 4];
            let mesh_tris = s.mesh.count as usize / 3;
            let static_raw = s.static_raw.as_slice();
            let cull = s.cull.as_slice();
            let chunk_cap = (b - a).min(256);
            let zoom_sq = zoom * zoom;
            let inv_zoom_sq = 1.0 / zoom_sq;
            let step0_sq = (s.step[0] * s.step[0]) * inv_zoom_sq;
            let step1_sq = if s.step[1].is_finite() { (s.step[1] * s.step[1]) * inv_zoom_sq } else { f32::INFINITY };
            let shade_step0_sq = step0_sq * (1.0 / 9.0);
            let shade_step1_sq = if step1_sq.is_finite() { step1_sq * (1.0 / 9.0) } else { f32::INFINITY };
            if !static_raw.is_empty() {
                let shadow_max = s.max_dist.min(r * 2.5);
                let shadow_max_sq = shadow_max * shadow_max;
                let can_shadow = !reuse_shadow && s.casts_shadow;
                let can_near = near_on && s.casts_shadow;
                for (off, (&ck, raw)) in cull[a..b].iter().zip(&static_raw[a..b]).enumerate() {
                    let pos = ck.pos;
                    let rad = ck.rad;
                    let d = pos - view.eye;
                    let dist_sq = d.length_squared();
                    let far_sq = dist_sq * ck.jitter_sq;
                    let seen_step = (far_sq >= step0_sq) & (far_sq < step1_sq);
                    let shade_step = (far_sq >= shade_step0_sq) & (far_sq < shade_step1_sq);
                    if !(seen_step | shade_step) {
                        continue;
                    }
                    let max_d = s.max_dist + rad;
                    let max_d_sq = max_d * max_d;
                    let in_view = seen_step && match &s.foliage {
                        Some((fi, max_tier)) => foreplay_render::gpu_foliage_cull::classify_foliage_instance_cpu(&fi[a + off], &foliage_uniforms).is_some_and(|tier| tier <= *max_tier),
                        None => dist_sq < max_d_sq && sphere_in_cone_sq(d.dot(fwd), dist_sq, rad, cos_half, sin_half),
                    };
                    let in_shadow = shade_step && can_shadow && dist_sq < shadow_max_sq && {
                        let dx = pos.x - shadow_c.x;
                        let dz = pos.z - shadow_c.z;
                        let rr = r + rad;
                        dx * dx + dz * dz < rr * rr
                    };
                    let in_near = shade_step && can_near && dist_sq < max_d_sq && {
                        let q = shadow_near.project_point3(pos);
                        let m = 1.0 + rad / near_r;
                        q.x.abs() < m && q.y.abs() < m && q.z < 1.0 + rad / near_back
                    };
                    if !(in_view || in_shadow || in_near) {
                        continue;
                    }
                    let raw = *raw;
                    if in_view {
                        local_hidden[0] += 1;
                        local_hidden[1] += mesh_tris;
                        if skyline.hides(pos, rad) {
                            local_hidden[2] += 1;
                            local_hidden[3] += mesh_tris;
                        } else {
                            if vis.is_empty() {
                                vis.reserve(chunk_cap);
                            }
                            vis.push(raw);
                        }
                    }
                    if in_shadow {
                        if shadow.is_empty() {
                            shadow.reserve(chunk_cap);
                        }
                        shadow.push(raw);
                    }
                    if in_near {
                        if near.is_empty() {
                            near.reserve(chunk_cap);
                        }
                        near.push(raw);
                    }
                }
            } else {
                for ii in a..b {
                    let swum;
                    let inst = match s.swim.get(ii) {
                        Some(way) => {
                            let start = &s.instances[ii];
                            let near = view.eye.distance(Vec3::new(way.mid.x, start.pos.y, way.mid.y)) - Vec2::new(start.pos.x, start.pos.z).distance(way.mid);
                            // most are out of sight wherever they are on their round
                            if near * zoom * 0.8 > s.step[1] {
                                continue;
                            }
                            swum = way.at(start, view.time);
                            &swum
                        }
                        None => &s.instances[ii],
                    };
                    let rad = s.radius * inst.scale.max_element();
                    let d = inst.pos - view.eye;
                    let dist_sq = d.length_squared();
                    // each changes at a distance of its own, so there is no ring where they all do;
                    // a shadow needs less detail than the thing itself
                    let far_sq = dist_sq * cull[ii].jitter_sq;
                    let seen_step = far_sq >= step0_sq && far_sq < step1_sq;
                    let shade_step = far_sq >= shade_step0_sq && far_sq < shade_step1_sq;
                    if !(seen_step || shade_step) {
                        continue;
                    }
                    let max_d = s.max_dist + rad;
                    let max_d_sq = max_d * max_d;
                    let in_view = seen_step && match &s.foliage {
                        Some((fi, max_tier)) => foreplay_render::gpu_foliage_cull::classify_foliage_instance_cpu(&fi[ii], &foliage_uniforms).is_some_and(|tier| tier <= *max_tier),
                        None => dist_sq < max_d_sq && sphere_in_cone_sq(d.dot(fwd), dist_sq, rad, cos_half, sin_half),
                    };
                    let shadow_max = s.max_dist.min(r * 2.5);
                    let in_shadow = shade_step && !reuse_shadow && s.casts_shadow && dist_sq < shadow_max * shadow_max && {
                        let dx = inst.pos.x - shadow_c.x;
                        let dz = inst.pos.z - shadow_c.z;
                        let rr = r + rad;
                        dx * dx + dz * dz < rr * rr
                    };
                    let in_near = shade_step && near_on && s.casts_shadow && dist_sq < max_d_sq && {
                        let q = shadow_near.project_point3(inst.pos);
                        let m = 1.0 + rad / near_r;
                        q.x.abs() < m && q.y.abs() < m && q.z < 1.0 + rad / near_back
                    };
                    if !(in_view || in_shadow || in_near) {
                        continue;
                    }
                    let raw = match s.float {
                        Some(half) if dist_sq < 2500.0 * 2500.0 => InstanceRaw::from(&float_on_sea(sea, inst, half, view.time)),
                        _ => InstanceRaw::from(inst),
                    };
                    if in_view {
                        local_hidden[0] += 1;
                        local_hidden[1] += mesh_tris;
                        if skyline.hides(inst.pos, rad) {
                            local_hidden[2] += 1;
                            local_hidden[3] += mesh_tris;
                        } else {
                            if vis.is_empty() {
                                vis.reserve(chunk_cap);
                            }
                            vis.push(raw);
                        }
                    }
                    if in_shadow {
                        if shadow.is_empty() {
                            shadow.reserve(chunk_cap);
                        }
                        shadow.push(raw);
                    }
                    if in_near {
                        if near.is_empty() {
                            near.reserve(chunk_cap);
                        }
                        near.push(raw);
                    }
                }
            }
            for (slot, delta) in hidden.iter().zip(local_hidden) {
                if delta > 0 {
                    slot.fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
                }
            }
            [vis, shadow, near]
        };
        let culled: Vec<[Vec<InstanceRaw>; 3]> = match crate::workers::pool() {
            Some(pool) => pool.install(|| items.par_iter().map(cull_item).collect()),
            None => items.iter().map(cull_item).collect(),
        };
        steps::at(Step::Instances);
        let hidden = hidden.map(std::sync::atomic::AtomicUsize::into_inner);
        let mut at = 0u32;
        let mut parts: Vec<&[u8]> = Vec::new();
        let mut cursor = 0usize;
        for k in 0..sets.len() {
            let start = cursor;
            while cursor < items.len() && items[cursor].0 == k {
                cursor += 1;
            }
            let own = &culled[start..cursor];
            if own.is_empty() {
                continue;
            }
            let from = parts.len();
            let lists = [0, 1, 2].map(|which| {
                let first = at;
                for c in own.iter().filter(|c| !c[which].is_empty()) {
                    parts.push(bytemuck::cast_slice(&c[which]));
                    at += c[which].len() as u32;
                }
                (first, at - first)
            });
            if parts.len() == from {
                continue;
            }
            let [(a, n), (b, m), (c, l)] = lists;
            inst_bufs.push((k, a, n, b, m));
            if l > 0 {
                near_bufs.push((k, c, l));
            }
        }
        let drawn = [inst_bufs.iter().map(|b| b.2).sum(), inst_bufs.iter().map(|b| b.4).sum(), near_bufs.iter().map(|b| b.2).sum()];
        let bytes = u64::from(at) * std::mem::size_of::<InstanceRaw>() as u64;
        let inst_buf = match inst_kept.take() {
            Some(b) if b.size() >= bytes => b,
            _ => this.device.create_buffer(&wgpu::BufferDescriptor { label: Some("instances"), size: bytes.next_power_of_two().max(65536), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
        };
        if let Some(mut out) = wgpu::BufferSize::new(bytes).and_then(|n| this.queue.write_buffer_with(&inst_buf, 0, n)) {
            if bytes < (1 << 20) {
                let mut offset = 0usize;
                for &p in &parts {
                    let end = offset + p.len();
                    out.slice(offset..end).copy_from_slice(p);
                    offset = end;
                }
            } else {
                copy_all(out.slice(..), &parts);
            }
        }
        // `n` of the list, from `first` on
        let draw_set = |rp: &mut wgpu::RenderPass, k: usize, first: u32, n: u32| {
            let m = &sets[k].mesh;
            rp.set_vertex_buffer(0, m.vb.slice(..));
            rp.set_vertex_buffer(1, inst_buf.slice(u64::from(first) * std::mem::size_of::<InstanceRaw>() as u64..));
            rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..m.count, 0, 0..n);
        };

        if this.skyline && fenv.tryst_log {
            eprintln!("[skyline] {}: {} of {} things hidden, {} of {} triangles, skyline {sky_t:?}", view.name, hidden[2], hidden[0], hidden[3], hidden[1]);
        }
        let t_cull = tp.elapsed();
        let tris = {
            let set_tris = |k: usize| this.sets[k].mesh.count as u64 / 3;
            if fenv.count_log {
                for b in &inst_bufs { if b.2 + b.4 > 0 { eprintln!("[count] {} {} step {} seen {} shadow {} tris {}", view.name, this.sets[b.0].name, this.sets[b.0].step[0], b.2, b.4, set_tris(b.0)); } }
                for b in &near_bufs { eprintln!("[count] {} {} step {} near {} tris {}", view.name, this.sets[b.0].name, this.sets[b.0].step[0], b.2, set_tris(b.0)); }
            }
            let dyn_tris = |cell: f32| if this.far { this.dyn_tris(cell) } else { this.dyn_tris(0.0) };
            [
                inst_bufs.iter().map(|b| b.2 as u64 * set_tris(b.0)).sum::<u64>() + dyn_tris(0.0),
                inst_bufs.iter().map(|b| b.4 as u64 * set_tris(b.0)).sum::<u64>() + dyn_tris(r / SHADOW_SIZE as f32),
                near_bufs.iter().map(|b| b.2 as u64 * set_tris(b.0)).sum::<u64>(),
            ]
        };
        // live play skips the (per-view warmed) FluidFlux falls when they are far away
        // `FP_FALLS=0` turns them off; FALLS_DRY leaves the water out, to look at the rock behind it
        let falls_on = fenv.falls_on;
        let falls_near = falls_on && (!live || Vec2::new(view.eye.x - this.pool_center.x, view.eye.z - this.pool_center.z).length() < FALLS_LIVE_RADIUS);
        steps::at(Step::Falls);
        let falls_key = Arc::as_ptr(&t) as usize;
        let falls_rebuild = fenv.falls_rebuild();
        let new_falls = this.tryst_spray.as_ref().filter(|_| falls_near && !this.graphics.falls.neptune());
        let falls_frame = this.falls_fx.as_ref().filter(|_| falls_near && new_falls.is_none()).map(|fx| {
            let t0 = std::time::Instant::now();
            let ff = match falls_cache.take().filter(|_| live && !falls_rebuild) {
                Some((key, mut ff)) => {
                    if key != falls_key {
                        fx.resize(&mut ff, &this.device, iw, ih, &t.v_depth);
                    }
                    fx.encode_update_live(&mut ff, &this.device, &this.queue, enc, viewm, view.fov_deg, view.eye, view.time, iw, ih, near, shadow_mat);
                    ff
                }
                None => {
                    let ff = fx.prepare(&this.device, &this.queue, viewm, view.fov_deg, view.eye, view.time, iw, ih, near, &t.v_depth, (&this.shadow_layers[0], &this.sampler_shadow, shadow_mat));
                    crate::load_log::note(&format!("[render] falls fx prepare {:?}", t0.elapsed()));
                    ff
                }
            };
            (fx, ff)
        });
        steps::at(Step::Encode);
        let t_falls = tp.elapsed();
        let clear_drops = match this.graphics.falls {
            crate::settings::Falls::Clear => this.clear_drops.as_ref(),
            crate::settings::Falls::Threads => this.thread_falls.as_ref(),
            _ => None,
        }
        .filter(|_| falls_frame.is_some());
        if let Some(d) = clear_drops {
            let frame = crate::tryst::frame(viewm, proj, view.eye, view.fov_deg, iw, ih, near, &env, view.time);
            let sun = foreplay_tryst::falls::SunMap { depth: &this.shadow_layers[0], sampler: &this.sampler_shadow, matrix: shadow_mat, bias: 0.0015 };
            d.borrow_mut().prepare(&this.device, &this.queue, &frame, &t.v_depth, Some(sun), Some(&t.v_hdr));
        }
        // Tryst: one frame (Fernbank's camera, depth and light) handed to Iguazu
        {
            if let Some(mut ts) = new_falls.map(std::cell::RefCell::borrow_mut) {
                let frame = ts.frame(viewm, proj, view.eye, view.fov_deg, iw, ih, near, &env, view.time);
                let sun = foreplay_tryst::falls::SunMap { depth: &this.shadow_layers[0], sampler: &this.sampler_shadow, matrix: shadow_mat, bias: 0.0015 };
                ts.prepare(&this.device, &this.queue, &frame, &t.v_depth, sun, &t.v_hdr);
                ts.simulate(&this.device, &this.queue, enc, &frame, live);
                if !live && fenv.tryst_log {
                    this.queue.submit(Some(std::mem::replace(enc, this.device.create_command_encoder(&Default::default())).finish()));
                    eprintln!("[tryst] live drops, mist: {:?}", ts.live_counts(&this.device, &this.queue));
                }
            }
        }
        // Tryst: the forest floor, picked by Tessera from the same camera
        let full_floor = this.tryst_floor.as_ref().filter(|_| this.graphics.floor == crate::settings::Floor::Full);
        if let (Some(fl), Some(gr)) = (full_floor, &this.grass) {
            let mut fl = fl.borrow_mut();
            let frame = crate::tryst::frame(viewm, proj, view.eye, view.fov_deg, iw, ih, near, &env, view.time);
            if let Err(e) = fl.prepare(&this.device, &this.queue, enc, &gr.field, &frame, near_on.then_some(shadow_near)) {
                eprintln!("[render] Tryst floor: {e}");
            }
            if !live {
                eprintln!("[tryst] {} things on the forest floor", fl.count());
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "pre_frame");
        }

        if let Some(gr) = &this.grass {
            // Grass samples the field at each blade root, not at the eye.
            let wind = Vec3::new(env.wind.x, 0.0, env.wind.y);
            let key = (env.sun_color * (env.sun_intensity / 5.2)).to_array();
            gr.gpu.update_frame_uniforms(&this.queue, vp, view.eye, wind, view.time, sun, key, 0.3 * env.ambient, false);
            gr.gpu.encode_cull(&this.queue, enc, &frustum, view.eye, wind, view.time, crate::grassfield::GRASS_LODS);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "grass");
        }
        // ---- shadow (skipped while the cached wide map still holds)
        if !reuse_shadow {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &this.shadow_layers[0],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &t.bg_shadowpass, &[]);
            rp.set_pipeline(&this.p_terrain_shadow);
            rp.set_vertex_buffer(0, this.terrain.vb.slice(..));
            rp.set_index_buffer(this.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..this.terrain.count, 0, 0..1);
            let (wide, clusters) = this.wide_statics.as_ref().map_or((&this.statics[0], &this.static_clusters), |w| (&w.0, &w.1));
            for cutout in [false, true] {
                rp.set_pipeline(if wide.shade { &this.p_shade } else if cutout { &this.p_object_shadow } else { &this.p_object_shadow_solid });
                if wide.cutout == cutout {
                    if this.visbuf.is_some() {
                        clusters.draw(&mut rp, wide, &this.identity_inst, &shadow_mat, view.eye);
                    } else {
                        draw(&mut rp, wide, &this.identity_inst, 1);
                    }
                }
                rp.set_pipeline(if cutout { &this.p_object_shadow } else { &this.p_object_shadow_solid });
                let drawn = if this.geographic_roads.is_some() { 2 } else { 1 };
                for m in this.statics[drawn..].iter().filter(|m| m.cutout == cutout) {
                    draw(&mut rp, m, &this.identity_inst, 1);
                }
                for (k, _, _, buf, n) in &inst_bufs {
                    if *n > 0 && this.sets[*k].mesh.cutout == cutout {
                        draw_set(&mut rp, *k, *buf, *n);
                    }
                }
            }
            if has_dyn {
                let c = shadow_c;
                this.draw_dyn(&mut rp, r / SHADOW_SIZE as f32, |it| Vec2::new(it.pos.x - c.x, it.pos.z - c.z).length() < r + it.radius);
            }
            if has_tex {
                let c = shadow_c;
                rp.set_pipeline(&this.p_tex_shadow);
                this.draw_tex(&mut rp, textured, Some(false), |it| Vec2::new(it.pos.x - c.x, it.pos.z - c.z).length() < r + it.radius);
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "shadow");
        }
        // ---- near shadow cascade
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow near"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &this.shadow_layers[1],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if near_on {
                rp.set_bind_group(0, &t.bg_shadow_near, &[]);
                rp.set_pipeline(&this.p_terrain_shadow);
                rp.set_vertex_buffer(0, this.terrain.vb.slice(..));
                rp.set_index_buffer(this.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..this.terrain.count, 0, 0..1);
                for cutout in [false, true] {
                    rp.set_pipeline(if this.statics[0].shade { &this.p_shade } else if cutout { &this.p_object_shadow } else { &this.p_object_shadow_solid });
                    if this.statics[0].cutout == cutout {
                        if this.visbuf.is_some() {
                            this.static_clusters.draw(&mut rp, &this.statics[0], &this.identity_inst, &shadow_near, view.eye);
                        } else {
                            draw(&mut rp, &this.statics[0], &this.identity_inst, 1);
                        }
                    }
                    rp.set_pipeline(if cutout { &this.p_object_shadow } else { &this.p_object_shadow_solid });
                    for m in this.statics[1..].iter().filter(|m| m.cutout == cutout) {
                        draw(&mut rp, m, &this.identity_inst, 1);
                    }
                    for (k, buf, n) in near_bufs.iter().filter(|b| this.sets[b.0].mesh.cutout == cutout) {
                        draw_set(&mut rp, *k, *buf, *n);
                    }
                }
                let near_keep = |it: &DynItem| {
                    let q = shadow_near.project_point3(it.pos);
                    let m = 1.0 + it.radius / near_r;
                    q.x.abs() < m && q.y.abs() < m
                };
                if has_dyn {
                    this.draw_dyn(&mut rp, near_texel * 0.5, near_keep);
                }
                if has_tex {
                    rp.set_pipeline(&this.p_tex_shadow);
                    this.draw_tex(&mut rp, textured, Some(false), near_keep);
                }
                if let Some(fl) = full_floor {
                    fl.borrow().draw_shadow(&mut rp);
                }
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "near_shadow");
        }
        // ---- opaque
        // What is hidden is never shaded: the ground's depth first, then everything that
        // stands on it, solid things before leaves, then the ground's colour and the sky
        // where they still show. `FP_SHADE_HIDDEN=1` keeps the old way, to compare: ground and
        // sky first, and every shader with its `discard`.
        let shade_hidden = fenv.shade_hidden();
        // leaves and grass: depth first, then shade only what is seen of them (RTX 3070: 19 ms -> 2 ms);
        // `FP_CUTOUT_Z=0` shades every layer, to compare
        let cutout_z = fenv.cutout_z();
        let terrain = |rp: &mut wgpu::RenderPass| {
            rp.set_vertex_buffer(0, this.terrain.vb.slice(..));
            rp.set_index_buffer(this.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..this.terrain.count, 0, 0..1);
        };
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.v_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &t.bg_main, &[]);
            rp.set_pipeline(&this.p_terrain_depth);
            terrain(&mut rp);
        }
        let ground_and_sky = |enc: &mut wgpu::CommandEncoder| {
            let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, shade_hidden, "ground and sky");
            rp.set_bind_group(0, &t.bg_main, &[]);
            if shade_hidden {
                rp.set_pipeline(&this.p_sky);
                rp.draw(0..3, 0..1);
            }
            rp.set_pipeline(&this.p_terrain);
            terrain(&mut rp);
            if !shade_hidden {
                rp.set_pipeline(&this.p_sky_last);
                rp.draw(0..3, 0..1);
            }
        };
        if shade_hidden {
            ground_and_sky(enc);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "ground_z");
        }
        if let Some(vbs) = &this.visbuf {
            // visibility buffer: the ground's depth is the Hi-Z occluder, GPU cluster
            // cull + DAG cut, one-draw id raster, then the resolve
            vbs.encode_cull(&this.device, &this.queue, enc, &t.v_depth, vp, proj, view.eye, near, iw, ih);
            vbs.encode_raster(enc, &t.v_depth, &t.bg_main, iw, ih);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "ids");
        }
        {
            let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, !shade_hidden, "opaque");
            if let Some(vbs) = &this.visbuf {
                vbs.draw_resolve(&mut rp, &t.bg_main, iw, ih);
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&this.p_object);
                vbs.draw_forward_rest(&mut rp, &this.identity_inst);
            } else {
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&this.p_object);
                // merged static geometry: meshlet cluster culling (frustum + normal cone)
                this.static_clusters.draw(&mut rp, &this.statics[0], &this.identity_inst, &frustum_vp, view.eye);
            }
            if let Some(roads) = &this.geographic_roads {
                roads.draw(&mut rp, &this.statics[1], &this.identity_inst, &frustum_vp, view.eye);
            }
            // while timing, every part is a pass of its own
            macro_rules! timed {
                ($name:literal) => {
                    if let Some(gt) = &this.gpu_timer {
                        drop(rp);
                        gt.mark(enc, $name);
                        rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, false, "opaque things");
                        rp.set_bind_group(0, &t.bg_main, &[]);
                    }
                };
            }
            timed!("static");
            let instanced = |rp: &mut wgpu::RenderPass, wanted: Layers| {
                for m in this.statics[1..].iter().filter(|m| Layers::of(m) == wanted) {
                    draw(rp, m, &this.identity_inst, 1);
                }
                for (k, buf, n, _, _) in &inst_bufs {
                    if *n > 0 && Layers::of(&this.sets[*k].mesh) == wanted {
                        draw_set(rp, *k, *buf, *n);
                    }
                }
            };
            rp.set_pipeline(if shade_hidden { &this.p_object } else { &this.p_object_solid });
            instanced(&mut rp, Layers::Solid);
            timed!("solids");
            if cutout_z {
                let [depth, seen] = &this.p_cutout_z;
                drop(rp);
                {
                    let mut rp = depth_pass(enc, &t.v_depth, "cutout depth");
                    rp.set_bind_group(0, &t.bg_main, &[]);
                    rp.set_pipeline(&this.p_leaf_depth);
                    instanced(&mut rp, Layers::Leaves);
                    rp.set_pipeline(depth);
                    instanced(&mut rp, Layers::Cutout);
                    if let Some(gr) = &this.grass {
                        rp.set_pipeline(&gr.seen[0]);
                        gr.gpu.draw_with_host_pipeline(&mut rp, 1, 2);
                    }
                }
                if let Some(gt) = &this.gpu_timer {
                    gt.mark(enc, "cutout_z");
                }
                rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, false, "opaque things");
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(seen);
            } else {
                rp.set_pipeline(&this.p_object);
            }
            instanced(&mut rp, Layers::Leaves);
            instanced(&mut rp, Layers::Cutout);
            timed!("cutouts");
            if let Some(gr) = &this.grass {
                rp.set_pipeline(if cutout_z { &gr.seen[1] } else { &gr.pipeline });
                gr.gpu.draw_with_host_pipeline(&mut rp, 1, 2);
            }
            timed!("blades");
            rp.set_pipeline(&this.p_object);
            if let Some(fl) = full_floor {
                fl.borrow().draw(&mut rp, &t.bg_main);
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&this.p_object);
            }
            let in_view = |it: &DynItem| {
                let d = it.pos - view.eye;
                sphere_in_cone_sq(d.dot(fwd), d.length_squared(), it.radius, cos_half_dyn, sin_half_dyn)
            };
            if has_dyn {
                this.draw_dyn(&mut rp, 0.0, in_view);
            }
            if has_tex {
                rp.set_pipeline(&this.p_tex);
                this.draw_tex(&mut rp, textured, Some(false), in_view);
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "opaque");
        }
        if !shade_hidden {
            ground_and_sky(enc);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "ground");
        }
        copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
        copy_tex(enc, &t.depth, &t.scene_d, iw, ih);
        copy_tex(enc, &t.depth, &t.opaque_d, iw, ih);
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "copies");
        }
        // ---- glass, falls, mist
        // Under water the glass waits until the sea's haze is drawn: haze goes by the depth of what
        // lies behind the glass, so it would cover the reflections and leave the outlines of near
        // things standing where the pane has moved them away.
        let under = view.eye.y <= 0.2;
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transparent"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.v_hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.v_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &t.bg_main, &[]);
            if !under {
                rp.set_pipeline(&this.p_glass_under);
                draw1(&mut rp, &this.glass);
            }
            if has_tex && textured.iter().any(|d| d.blend) {
                rp.set_pipeline(&this.p_tex_blend);
                this.draw_tex(&mut rp, textured, Some(true), |_| true);
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "transparent");
        }
        copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.v_hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.v_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_bind_group(0, &t.bg_main, &[]);
            rp.set_bind_group(1, &this.bg_ocean, &[]);
            if let Some(rt) = &this.water_rt {
                rp.set_bind_group(2, &rt.bg, &[]);
            }
            rp.set_pipeline(if shade_hidden { &this.p_water } else { &this.p_sea });
            draw1(&mut rp, sea_gpu);
            // `curl_drawn` in breaker.wgsl asks the same
            let beach = this.sea.set.params.beach;
            let curl = view.eye.distance(Vec3::new(beach.x, 0.0, beach.y)) < 900.0;
            if curl {
                rp.set_pipeline(&this.p_curl);
                rp.set_vertex_buffer(0, this.curl.0.slice(..));
                rp.set_index_buffer(this.curl.1.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..this.curl.2, 0, 0..ocean::breaker::CRESTS);
            }
            rp.set_pipeline(&this.p_water);
            draw1(&mut rp, &this.inland_water);
            if curl {
                rp.set_pipeline(&this.p_curl_spray);
                rp.draw(0..6, 0..ocean::breaker::DROPS);
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "water");
        }
        if !under {
            // the tops of the domes stand before the sea: drawn earlier, the sea would cover them
            copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
            clear_glass(enc, &t, &t.v_depth, &this.p_glass_over, &this.glass);
        }
        // ---- FluidFlux falls: glassy nappe, droplet streaks, spray volume (after the
        // water so the pool surface occludes what is under it and splashes sit on top)
        if let Some((fx, ff)) = &falls_frame {
            copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
            copy_tex(enc, &t.depth, &t.scene_d, iw, ih);
            fx.encode_nappe(ff, &this.device, &this.queue, enc, &t.v_scene_c, &t.v_hdr);
            fx.encode_spray(ff, &this.device, &this.queue, enc, &t.v_hdr);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "falls");
        }
        // ---- play overlays (Gaussian causal fields, muzzle flashes): lit HDR + depth
        for o in overlays.iter_mut() {
            o.record(&this.device, &this.queue, enc, &t.v_hdr, &t.v_depth, vp, view.eye, view.time);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "overlays");
        }
        // ---- Hyper GTAO/SSGI + contact shadows: hdr -> hdr2
        fullscreen(enc, &t.v_hdr2, &this.p_ao, &t.bg_main, &t.bg_ao);
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "ao");
        }
        // Tryst's falls go in after the occlusion pass: it reads the rock behind the water, and
        // would draw that rock's creases on top of the spray
        if let Some(ts) = new_falls {
            ts.borrow().draw(enc, &t.v_hdr2, &t.v_depth);
        }
        if let Some(d) = clear_drops {
            d.borrow().draw(&mut crate::tryst::falls_pass(enc, &t.v_hdr2, &t.v_depth));
        }
        // ---- underwater medium: hdr2 -> hdr
        fullscreen(enc, &t.v_hdr, &this.p_medium, &t.bg_main, &t.bg_med);
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "medium");
        }
        if under {
            copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
            // against what stood there before the sea's surface: a dome comes up through it
            copy_tex(enc, &t.opaque_d, &t.scene_d, iw, ih);
            clear_glass(enc, &t, &t.v_opaque_d, &this.p_glass, &this.glass);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "glass");
        }
        // ---- bloom
        fullscreen(enc, &t.v_b1, &this.p_bright, &t.bg_main, &t.bg_br);
        fullscreen(enc, &t.v_b2, &this.p_blur_h, &t.bg_main, &t.bg_h);
        fullscreen(enc, &t.v_b1, &this.p_blur_v, &t.bg_main, &t.bg_v);
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "bloom");
        }
        // ---- Fernbank grade (AgX, CAS, aerial perspective, god rays, lens)
        fullscreen(enc, out_view, final_pipe, &t.bg_main, &t.bg_f);
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "grade");
        }
        let falls_keep = falls_frame.map(|(_, ff)| (falls_key, ff));
        if let Some(n) = fenv.bench_static.filter(|_| !live) {
            this.bench_statics(&t, vp, proj, &frustum_vp, view.eye, near, n);
        }
        if prof {
            eprintln!("[play] encode: ocean+sea {:?}, culling {:?}, falls {}, total {:?}", t_ocean, t_cull - t_ocean, falls_near, tp.elapsed());
        }
        self.last_tris = tris;
        if live {
            self.falls_live = falls_keep;
            self.inst_buf = Some(inst_buf);
            self.last_instances = drawn;
            let ms = |d: std::time::Duration| d.as_secs_f32() * 1000.0;
            let total = tp.elapsed();
            self.last_encode_ms = ([ms(t_ocean), ms(t_cull - t_ocean), ms(t_falls - t_cull), ms(total - t_falls), 0.0, 0.0, 0.0], falls_near);
        }
    }

    /// `FP_BENCH_STATIC=<n>`: time the static-geometry part of the opaque pass
    /// alone (sky + terrain baseline, forward cluster-culled statics, and the
    /// visibility-buffer path when built), `n` submits each, waiting on the GPU.
    #[allow(clippy::too_many_arguments)]
    fn bench_statics(&self, t: &Targets, vp: Mat4, proj: Mat4, frustum_vp: &Mat4, eye: Vec3, near: f32, n: u32) {
        let run = |mode: u32| -> f32 {
            let t0 = std::time::Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            if mode == 2
                && let Some(vbs) = &self.visbuf
            {
                {
                    let mut rp = opaque_pass(&mut enc, &t.v_hdr, &t.v_depth, true, "bench terrain");
                    self.bench_sky_terrain(&mut rp, t);
                }
                vbs.encode_cull(&self.device, &self.queue, &mut enc, &t.v_depth, vp, proj, eye, near, t.iw, t.ih);
                vbs.encode_raster(&mut enc, &t.v_depth, &t.bg_main, t.iw, t.ih);
                let mut rp = opaque_pass(&mut enc, &t.v_hdr, &t.v_depth, false, "bench resolve");
                vbs.draw_resolve(&mut rp, &t.bg_main, t.iw, t.ih);
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&self.p_object);
                vbs.draw_forward_rest(&mut rp, &self.identity_inst);
            } else {
                let mut rp = opaque_pass(&mut enc, &t.v_hdr, &t.v_depth, true, "bench forward");
                self.bench_sky_terrain(&mut rp, t);
                if mode == 1 {
                    rp.set_pipeline(&self.p_object);
                    self.static_clusters.draw(&mut rp, &self.statics[0], &self.identity_inst, frustum_vp, eye);
                }
            }
            self.queue.submit([enc.finish()]);
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            t0.elapsed().as_secs_f32() * 1000.0
        };
        // round-robin so load from other processes hits every mode alike; report the best
        let modes = if self.visbuf.is_some() { 3 } else { 2 };
        let mut best = [f32::MAX; 3];
        for _ in 0..n.max(1) {
            for (mode, b) in best.iter_mut().enumerate().take(modes) {
                *b = b.min(run(mode as u32));
            }
        }
        let (base, fwd, vis) = (best[0], best[1], if modes == 3 { best[2] } else { f32::NAN });
        eprintln!(
            "[bench] {}x{} statics {} tris: sky+terrain {:.1} ms | forward statics +{:.1} ms | visbuf statics +{:.1} ms",
            t.iw,
            t.ih,
            self.statics[0].count / 3,
            base,
            fwd - base,
            vis - base
        );
    }

    fn bench_sky_terrain(&self, rp: &mut wgpu::RenderPass, t: &Targets) {
        rp.set_bind_group(0, &t.bg_main, &[]);
        rp.set_pipeline(&self.p_sky);
        rp.draw(0..3, 0..1);
        rp.set_pipeline(&self.p_terrain);
        rp.set_vertex_buffer(0, self.terrain.vb.slice(..));
        rp.set_index_buffer(self.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
        rp.draw_indexed(0..self.terrain.count, 0, 0..1);
    }

    /// A frame is under way whose picture the next frame hands back (`pipelined_readback`).
    pub fn reads_ahead(&self) -> bool {
        self.pending_read.is_some()
    }

    fn readback(&mut self, tex: &wgpu::Texture, w: u32, h: u32) -> image::RgbaImage {
        let p = self.readback_start(tex, w, h);
        self.readback_finish(p)
    }

    /// Copy `tex` into a fresh mappable buffer and ask for the mapping.
    fn readback_start(&self, tex: &wgpu::Texture, w: u32, h: u32) -> PendingRead {
        let copy = self.play_copy(tex, w, h);
        let mut enc = self.device.create_command_encoder(&Default::default());
        copy.encode(&mut enc);
        copy.start(self.queue.submit([enc.finish()]))
    }

    fn play_copy(&self, tex: &wgpu::Texture, w: u32, h: u32) -> PlayCopy {
        let bpr = (w * 4).div_ceil(256) * 256;
        let buf = self.readback_pool.acquire(w, h, bpr).unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: (bpr * h) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        PlayCopy { tex: tex.clone(), buf, w, h, bpr }
    }

    /// Wait for a started readback (only its own submission) and copy the pixels out.
    fn readback_finish(&mut self, p: PendingRead) -> image::RgbaImage {
        let PendingRead { buf, rx, index, w, h, bpr } = p;
        steps::at(Step::Wait);
        let t_wait = std::time::Instant::now();
        let rx = rx.into_inner().expect("readback");
        // look before waiting: the picture may be long done
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.readback_early = rx.try_recv().is_ok();
        if !self.readback_early {
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None });
            let _ = rx.recv();
        }
        steps::at(Step::Copy);
        let t_copy = std::time::Instant::now();
        let slice = buf.slice(..);
        let data = slice.get_mapped_range().expect("map");
        let mut img = image::RgbaImage::new(w, h);
        if !self.skip_readback_copy {
            for y in 0..h {
                let row = &data[(y * bpr) as usize..(y * bpr + w * 4) as usize];
                img.as_mut()[(y * w * 4) as usize..((y + 1) * w * 4) as usize].copy_from_slice(row);
            }
        }
        drop(data);
        buf.unmap();
        self.readback_pool.release(w, h, bpr, buf);
        let done = std::time::Instant::now();
        self.last_readback_ms = ((t_copy - t_wait).as_secs_f32() * 1000.0, (done - t_copy).as_secs_f32() * 1000.0);
        img
    }
}

#[derive(Default)]
struct DynBindState {
    vb: usize,
    ib: usize,
    bg: usize,
}

/// A frame's copy into a buffer the CPU can read.
#[derive(Clone)]
struct PlayCopy {
    tex: wgpu::Texture,
    buf: wgpu::Buffer,
    w: u32,
    h: u32,
    bpr: u32,
}

impl PlayCopy {
    fn encode(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_texture_to_buffer(
            self.tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &self.buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.bpr), rows_per_image: Some(self.h) } },
            wgpu::Extent3d { width: self.w, height: self.h, depth_or_array_layers: 1 },
        );
    }

    /// Ask for the pixels once submission `index`, which holds the copy, is done.
    fn start(self, index: wgpu::SubmissionIndex) -> PendingRead {
        let (tx, rx) = std::sync::mpsc::channel();
        self.buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        PendingRead { buf: self.buf, rx: std::sync::Mutex::new(rx), index, w: self.w, h: self.h, bpr: self.bpr }
    }
}

/// A readback in flight (see `Renderer::pipelined_readback`).
struct PendingRead {
    buf: wgpu::Buffer,
    rx: std::sync::Mutex<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    index: wgpu::SubmissionIndex,
    w: u32,
    h: u32,
    bpr: u32,
}

pub fn sun_dir() -> Vec3 {
    // late-morning sun from the south-east-ish, ~42 deg up
    let az = 48f32.to_radians();
    let el = 38f32.to_radians();
    Vec3::new(az.sin() * el.cos(), el.sin(), az.cos() * el.cos()).normalize()
}

/// Static geometry split into the engine's meshlets (`foreplay_render::meshlet`,
/// <= 64 vertices / 124 triangles, bounding sphere + normal cone), grouped
/// into runs of consecutive meshlets (the ordered builder keeps the index
/// buffer order, so every cluster is one contiguous index range). Each view
/// culls the clusters with `cull_meshlets` and draws the surviving ranges,
/// merging neighbours into one draw.
struct StaticClusters {
    bounds: Vec<foreplay_render::meshlet::Meshlet>,
    ranges: Vec<(u32, u32)>,
    enabled: bool,
}

impl StaticClusters {
    fn draw(&self, rp: &mut wgpu::RenderPass, m: &GpuMesh, inst: &wgpu::Buffer, vp: &Mat4, eye: Vec3) {
        if !self.enabled || self.bounds.is_empty() {
            draw(rp, m, inst, 1);
            return;
        }
        let frustum = foreplay_render::pipeline::Frustum::from_view_projection(vp);
        let vis = foreplay_render::meshlet::cull_meshlets(&self.bounds, &frustum, eye);
        rp.set_vertex_buffer(0, m.vb.slice(..));
        rp.set_vertex_buffer(1, inst.slice(..));
        rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
        let mut run: Option<(u32, u32)> = None;
        let mut drawn = 0u64;
        for k in vis {
            let (f, n) = self.ranges[k];
            run = match run {
                Some((a, b)) if b == f => Some((a, f + n)),
                Some((a, b)) => {
                    rp.draw_indexed(a..b, 0, 0..1);
                    drawn += (b - a) as u64;
                    Some((f, f + n))
                }
                None => Some((f, f + n)),
            };
        }
        if let Some((a, b)) = run {
            rp.draw_indexed(a..b, 0, 0..1);
            drawn += (b - a) as u64;
        }
        if frame_env().cluster_stats {
            crate::load_log::note(&format!("[render] static clusters drawn: {} / {} tris", drawn / 3, m.count / 3));
        }
    }
}

/// `clear` is for the colour: the ground's depth is already there.
/// Draws depth alone, onto what is there.
fn depth_pass<'e>(enc: &'e mut wgpu::CommandEncoder, dv: &wgpu::TextureView, label: &'static str) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: dv,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

fn opaque_pass<'e>(enc: &'e mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, dv: &wgpu::TextureView, clear: bool, label: &'static str) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: hdr,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: dv,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

fn draw(rp: &mut wgpu::RenderPass, m: &GpuMesh, inst: &wgpu::Buffer, n: u32) {
    if m.count == 0 {
        return;
    }
    rp.set_vertex_buffer(0, m.vb.slice(..));
    rp.set_vertex_buffer(1, inst.slice(..));
    rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
    rp.draw_indexed(0..m.count, 0, 0..n);
}

fn draw1(rp: &mut wgpu::RenderPass, m: &GpuMesh) {
    if m.count == 0 {
        return;
    }
    rp.set_vertex_buffer(0, m.vb.slice(..));
    rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
    rp.draw_indexed(0..m.count, 0, 0..1);
}

/// Clear glass over the picture so far, which `scene_c` holds a copy of.
fn clear_glass(enc: &mut wgpu::CommandEncoder, t: &Targets, depth: &wgpu::TextureView, p: &wgpu::RenderPipeline, glass: &GpuMesh) {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("clear glass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &t.v_hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
        ..Default::default()
    });
    rp.set_bind_group(0, &t.bg_main, &[]);
    rp.set_pipeline(p);
    draw1(&mut rp, glass);
}

fn copy_tex(enc: &mut wgpu::CommandEncoder, a: &wgpu::Texture, b: &wgpu::Texture, w: u32, h: u32) {
    enc.copy_texture_to_texture(a.as_image_copy(), b.as_image_copy(), wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
}

fn fullscreen(enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, p: &wgpu::RenderPipeline, bg0: &wgpu::BindGroup, bg1: &wgpu::BindGroup) {
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    });
    rp.set_pipeline(p);
    rp.set_bind_group(0, bg0, &[]);
    rp.set_bind_group(1, bg1, &[]);
    rp.draw(0..3, 0..1);
}

/// Radial sea grid centred under the camera, out to the horizon. Rings are
/// spaced so cells stay roughly square (dense near the eye for the IFFT
/// displacement); `aux` carries the local cell size so the vertex shader can
/// pick a Nyquist-safe mip of the displacement cascades.
fn build_sea(eye: Vec3) -> Mesh {
    let mut m = Mesh::new();
    let seg = 640usize;
    let ang = std::f32::consts::TAU / seg as f32;
    let mut r = 0.0f32;
    let r0 = 0.25f32.max(eye.y.abs() * 0.0025);
    let c = Vec2::new(eye.x, eye.z);
    let center = m.vertices.len() as u32;
    let mk = |pos: Vec3, cell: f32| Vertex { pos: pos.to_array(), normal: [0.0, 1.0, 0.0], uv: [0.0; 2], color: [1.0; 4], mat: 100, aux: cell, wind: 0.0, ao: 1.0 };
    m.vertices.push(mk(Vec3::new(c.x, 0.0, c.y), r0));
    let mut prev: Option<u32> = None;
    while r < 40000.0 {
        // near-square cells: radial step ~2.2x the arc step, never below r0
        let dr = r0.max(r * ang * 2.2);
        r += dr;
        let base = m.vertices.len() as u32;
        let cell = dr.max(r * ang);
        for k in 0..seg {
            let a = k as f32 * ang;
            m.vertices.push(mk(Vec3::new(c.x + a.cos() * r, 0.0, c.y + a.sin() * r), cell));
        }
        for k in 0..seg as u32 {
            let k1 = (k + 1) % seg as u32;
            match prev {
                None => m.tri(center, base + k1, base + k),
                Some(p) => m.quad_idx(p + k, p + k1, base + k1, base + k),
            }
        }
        prev = Some(base);
    }
    m
}


/// Mip chain of an imported texture (2x2 box filter; sRGB albedo averaged in linear).
fn tex_mips(img: &image::RgbaImage, srgb: bool) -> Vec<image::RgbaImage> {
    let to_lin: Vec<f32> = (0..256).map(|v| if srgb { (v as f32 / 255.0).powf(2.2) } else { v as f32 / 255.0 }).collect();
    let mut out = vec![img.clone()];
    loop {
        let cur = out.last().expect("mip");
        let (w, h) = cur.dimensions();
        if w <= 1 && h <= 1 {
            break;
        }
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = image::RgbaImage::new(nw, nh);
        for y in 0..nh {
            for x in 0..nw {
                let mut acc = [0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = cur.get_pixel((x * 2 + dx).min(w - 1), (y * 2 + dy).min(h - 1));
                    for k in 0..3 {
                        acc[k] += to_lin[p[k] as usize];
                    }
                    acc[3] += p[3] as f32 / 255.0;
                }
                let enc = |v: f32| ((if srgb { (v / 4.0).powf(1.0 / 2.2) } else { v / 4.0 }) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                next.put_pixel(x, y, image::Rgba([enc(acc[0]), enc(acc[1]), enc(acc[2]), ((acc[3] / 4.0) * 255.0 + 0.5) as u8]));
            }
        }
        out.push(next);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "cooks the island caves to generate the actual scene shader, takes minutes"]
    fn spatial_wind_scene_shader_validates() {
        let src = shader_src("scene", &crate::layout::Layout::new());
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        ).validate(&module).expect("valid wind, grass and garment shaders");
    }

    fn quad(at: f32, up: Vec3, wind: f32) -> Mesh {
        let mut m = Mesh::new();
        for (x, z) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            m.vertices.push(Vertex { pos: [at + x, 0.0, z], normal: up.into(), uv: [x, z], color: [1.0; 4], mat: mat::PLASTER, aux: 0.0, wind, ao: 1.0 });
        }
        m.indices = vec![0, 1, 2, 0, 2, 3];
        m
    }

    #[test]
    fn material_flags_preserve_independent_cutouts_and_leaves() {
        assert_eq!(material_flags(&[]), (false, false));
        let mut m = quad(0., Vec3::Y, 0.);
        for a in [mat::LEAF, mat::PLASTER, mat::FOLIAGE, mat::CLAY_TILE] {
            for b in [mat::COAT, 24, mat::PLASTER, mat::LEAF] {
                m.vertices[0].mat = a;
                m.vertices[3].mat = b;
                let cutout = m.vertices.iter().any(|v| CUTOUT_MATS.contains(&v.mat));
                let leaves = m.vertices.iter().any(|v| v.mat == mat::LEAF);
                assert_eq!(material_flags(&m.vertices), (cutout, leaves));
            }
        }
    }

    #[test]
    fn shared_geometry_requires_mappable_integrated_metal() {
        use wgpu::{Backend, DeviceType, Features};
        let feature = Features::MAPPABLE_PRIMARY_BUFFERS;
        assert!(can_share_geometry(Backend::Metal, DeviceType::IntegratedGpu, feature));
        assert!(!can_share_geometry(Backend::Metal, DeviceType::IntegratedGpu, Features::empty()));
        assert!(!can_share_geometry(Backend::Metal, DeviceType::DiscreteGpu, feature));
        assert!(!can_share_geometry(Backend::Vulkan, DeviceType::IntegratedGpu, feature));
    }

    #[test]
    fn reflection_key_tracks_the_drawn_ground_and_mesh() {
        let mut ground = DrawnGround { origin: Vec2::ZERO, cell: 1., nx: 2, height: vec![1.; 4] };
        let key = ground.visibility_key(1234);
        assert_ne!(key, ground.visibility_key(1235));
        ground.height[1] = f32::NEG_INFINITY;
        assert_ne!(key, ground.visibility_key(1234));
        assert_eq!(ground.low(0.5, 0.5), f32::NEG_INFINITY);
        ground.height[1] = 1.;
        assert_eq!(key, ground.visibility_key(1234));
        ground.origin.y = 1.;
        assert_ne!(key, ground.visibility_key(1234));
    }

    #[test]
    fn shadow_corners_are_the_same_triangles() {
        // two squares side by side with an edge in common, lit differently
        let mut m = quad(0.0, Vec3::Y, 0.0);
        m.append(&quad(1.0, Vec3::X, 0.0), Mat4::IDENTITY);
        let (corners, idx) = shade_of(&m).expect("plain walls");
        assert_eq!((m.vertices.len(), corners.len(), idx.len()), (8, 6, 12));
        for (a, b) in m.indices.iter().zip(&idx) {
            assert_eq!(m.vertices[*a as usize].pos, corners[*b as usize][..3]);
        }
        // what gives way to the wind stays apart from what doesn't
        m.append(&quad(1.0, Vec3::Y, 0.5), Mat4::IDENTITY);
        assert_eq!(shade_of(&m).expect("plain").0.len(), 10);
        m.vertices[0].mat = mat::FOLIAGE;
        assert!(shade_of(&m).is_none(), "leaves have holes");
    }

    #[test]
    fn a_mesh_nobody_has_leaves_the_card_at_once() {
        let mesh = Arc::new(quad(0.0, Vec3::Y, 0.0));
        let e = DynEntry { _weak: Arc::downgrade(&mesh), gpu: None, last: 10, streak: 9, center: Vec3::ZERO, radius: 1.0, look: None, far: Default::default() };
        assert!(e.stays(11));
        assert!(!e.stays(12), "nothing of its own to keep");
        drop(mesh);
        assert!(!e.stays(11));
    }

    #[test]
    fn sphere_cone_threshold_matches_trig_reference() {
        let (sin_pad, cos_pad) = 0.001_f32.sin_cos();
        for &fov_deg in &[10.0_f32, 30.0, 60.0, 90.0, 120.0, 150.0] {
            let cos_half = ((fov_deg.to_radians() * 0.5).tan() * (1.0 + 16.0_f32 / 9.0 * 16.0 / 9.0).sqrt()).atan().cos();
            let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
            let cos_half_p = cos_half * cos_pad - sin_half * sin_pad;
            let sin_half_p = sin_half * cos_pad + cos_half * sin_pad;
            for &(ch, sh, pad) in &[(cos_half, sin_half, 0.0_f32), (cos_half_p, sin_half_p, 0.001)] {
                for i in 0..=64 {
                    let s = i as f32 / 64.0;
                    let fast = sphere_cone_cos_threshold(ch, sh, s);
                    let ref_val = (cos_half.acos() + s.asin() + pad).min(3.1).cos();
                    let err = (fast - ref_val).abs();
                    assert!(
                        err <= 1e-5,
                        "fov={fov_deg} pad={pad} s={s}: fast={fast} ref={ref_val} err={err}"
                    );
                }
            }
        }
    }

    fn test_instances(n: usize) -> Vec<Instance> {
        let mut out = Vec::with_capacity(n);
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for _ in 0..n {
            out.push(Instance {
                pos: Vec3::new((next_f() - 0.5) * 600.0, (next_f() - 0.5) * 40.0, (next_f() - 0.5) * 600.0),
                yaw: next_f() * std::f32::consts::TAU,
                scale: Vec3::new(0.6 + next_f() * 1.8, 0.6 + next_f() * 1.8, 0.6 + next_f() * 1.8),
                tilt: Vec2::new((next_f() - 0.5) * 0.4, (next_f() - 0.5) * 0.4),
                tint: [0.7 + next_f() * 0.3, 0.7 + next_f() * 0.3, 0.7 + next_f() * 0.3],
                phase: next_f() * 100.0,
            });
        }
        out
    }

    fn headless_test_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("headless wgpu adapter");
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("render unit test device"),
            ..Default::default()
        }))
        .expect("headless wgpu device")
    }

    #[test]
    fn static_raw_and_jitter_match_reference_bit_exact() {
        let instances = test_instances(2048);
        let jitter: Vec<f32> = instances.iter().map(|inst| instance_jitter(inst.phase)).collect();
        let static_raw: Vec<InstanceRaw> = instances.iter().map(InstanceRaw::from).collect();
        for (i, inst) in instances.iter().enumerate() {
            let ref_jitter = 1.0 + 0.14 * (inst.phase * 7.0).sin();
            assert_eq!(jitter[i].to_bits(), ref_jitter.to_bits(), "jitter ULP diff at {i}");
            let ref_raw = InstanceRaw::from(inst);
            assert_eq!(
                bytemuck::bytes_of(&static_raw[i]),
                bytemuck::bytes_of(&ref_raw),
                "static_raw byte diff at {i}"
            );
        }
    }

    #[test]
    fn face_dirty_skip_only_writes_on_change() {
        let mut slots: [Option<[[f32; 4]; 4]>; WRINKLED] = [None; WRINKLED];
        let base = [
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.7, 0.8],
            [-0.1, 0.0, 0.25, 0.9],
            [1.0, -0.5, 0.125, 0.0],
        ];
        for (slot_idx, slot) in slots.iter_mut().enumerate() {
            assert!(face_dirty(slot, &base), "slot {slot_idx}: initial write must run");
            assert!(!face_dirty(slot, &base), "slot {slot_idx}: identical repeat must skip");
            for r in 0..4 {
                for c in 0..4 {
                    let mut mutated = base;
                    mutated[r][c] += 1e-4;
                    assert!(face_dirty(slot, &mutated), "slot {slot_idx} [{r}][{c}]: change must trigger");
                    assert!(!face_dirty(slot, &mutated), "slot {slot_idx} [{r}][{c}]: repeat must skip");
                    assert!(face_dirty(slot, &base), "slot {slot_idx} [{r}][{c}]: revert must trigger");
                }
            }
            // Table swap clears the slot so the next face write always runs.
            *slot = None;
            assert!(face_dirty(slot, &base), "slot {slot_idx}: post-reset write must run");
        }
    }

    #[test]
    fn readback_pool_reuses_buffers_and_drops_stale_sizes() {
        let (device, _queue) = headless_test_device();
        let pool = crate::show::ReadbackPool::new();
        let make = |bpr: u32, h: u32| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool test"),
                size: u64::from(bpr * h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        assert!(pool.acquire(64, 64, 256).is_none());
        let mut fresh_allocs = 0u32;
        for _ in 0..6 {
            let buf = pool.acquire(64, 64, 256).unwrap_or_else(|| {
                fresh_allocs += 1;
                make(256, 64)
            });
            pool.release(64, 64, 256, buf);
        }
        assert_eq!(fresh_allocs, 1, "steady-state frames must allocate only 1 readback buffer");
        assert_eq!(pool.len(), 1);
        // Pool cap at 4 buffers.
        for _ in 0..6 {
            pool.release(64, 64, 256, make(256, 64));
        }
        assert_eq!(pool.len(), 4, "pool must cap at 4 buffers");
        // Mismatched size drops stale entries and returns None.
        assert!(pool.acquire(128, 64, 512).is_none());
        assert_eq!(pool.len(), 0, "stale-sized buffers must be dropped on resize");
    }

    #[test]
    fn dyn_in_view_cone_matches_trig_reference() {
        let aspect = 16.0_f32 / 9.0;
        for &fov_deg in &[10.0_f32, 30.0, 60.0, 90.0, 120.0, 150.0, 175.0] {
            let cos_half = ((fov_deg.to_radians() * 0.5).tan() * (1.0 + aspect * aspect).sqrt()).atan().cos();
            let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
            let (cos_half_dyn, sin_half_dyn) = pad_cone(cos_half, sin_half, 0.05);
            let cos_cull = (cos_half.acos() + 0.05).min(3.1);
            for i in 0..=64 {
                let s = i as f32 / 64.0;
                let fast = sphere_cone_cos_threshold(cos_half_dyn, sin_half_dyn, s);
                let ref_val = (cos_cull + s.min(1.0).asin()).min(3.1).cos();
                let err = (fast - ref_val).abs();
                assert!(
                    err <= 1e-5,
                    "fov={fov_deg} s={s}: fast={fast} ref={ref_val} err={err}"
                );
            }
            // Also verify sqrt-free sphere_in_cone_sq agrees with sphere_in_cone across angles.
            for &dist in &[1.0_f32, 5.0, 25.0, 120.0] {
                let rad = 1.5_f32;
                for k in -20..=20 {
                    let dot = dist * (k as f32 / 20.0);
                    let ref_in = sphere_in_cone(dot, dist, rad, cos_half_dyn, sin_half_dyn);
                    let sq_in = sphere_in_cone_sq(dot, dist * dist, rad, cos_half_dyn, sin_half_dyn);
                    // Only check away from floating-point boundary epsilon.
                    let boundary = (dot / dist - sphere_cone_cos_threshold(cos_half_dyn, sin_half_dyn, rad / dist)).abs();
                    if boundary > 1e-4 {
                        assert_eq!(sq_in, ref_in, "fov={fov_deg} dist={dist} dot={dot}");
                    }
                }
            }
        }
    }

    #[test]
    fn bench_static_cull_precomputed_moonshot() {
        const N: usize = 100_000;
        const RUNS: usize = 25;
        let radius = 1.5_f32;
        let raw_instances = test_instances(N);
        // Gather instances with the exact same spatial hood ordering as GpuSet::gather().
        let things: Vec<(Vec3, f32)> = raw_instances
            .iter()
            .map(|inst| (inst.pos, radius * inst.scale.max_element()))
            .collect();
        let (order, _hoods) = crate::cull::hoods(&things);
        let instances = crate::cull::put(&raw_instances, &order);
        let cull_keys: Vec<CullKey> = instances
            .iter()
            .map(|inst| {
                let j = instance_jitter(inst.phase);
                CullKey {
                    pos: inst.pos,
                    rad: radius * inst.scale.max_element(),
                    jitter_sq: j * j,
                }
            })
            .collect();
        let static_raw: Vec<InstanceRaw> = instances.iter().map(InstanceRaw::from).collect();

        let eye = Vec3::new(0.0, 2.0, 0.0);
        let fwd = Vec3::NEG_Z;
        let aspect = 16.0_f32 / 9.0;
        let fov_deg = 60.0_f32;
        let zoom = (fov_deg.to_radians() * 0.5).tan() / 30.0_f32.to_radians().tan();
        let cos_half = ((fov_deg.to_radians() * 0.5).tan() * (1.0 + aspect * aspect).sqrt()).atan().cos();
        let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
        let max_dist = 260.0_f32;
        let step = [0.0_f32, 240.0_f32];

        let run_baseline = |insts: &[Instance], out: &mut Vec<InstanceRaw>| {
            out.clear();
            for inst in insts {
                let rad = radius * inst.scale.max_element();
                let d = inst.pos - eye;
                let dist = d.length();
                let far = dist * zoom * (1.0 + 0.14 * (inst.phase * 7.0).sin());
                if !(step[0]..step[1]).contains(&far) {
                    continue;
                }
                if dist < max_dist + rad && sphere_in_cone(d.dot(fwd), dist, rad, cos_half, sin_half) {
                    out.push(InstanceRaw::from(inst));
                }
            }
        };

        let run_new = |keys: &[CullKey], sraw: &[InstanceRaw], out: &mut Vec<InstanceRaw>| {
            out.clear();
            let inv_zoom_sq = 1.0 / (zoom * zoom);
            let step0_sq = (step[0] * step[0]) * inv_zoom_sq;
            let step1_sq = (step[1] * step[1]) * inv_zoom_sq;
            for (&ck, raw) in keys.iter().zip(sraw) {
                let d = ck.pos - eye;
                let dist_sq = d.length_squared();
                let far_sq = dist_sq * ck.jitter_sq;
                let max_d = max_dist + ck.rad;
                let keep = (far_sq >= step0_sq)
                    & (far_sq < step1_sq)
                    & (dist_sq < max_d * max_d)
                    & sphere_in_cone_sq(d.dot(fwd), dist_sq, ck.rad, cos_half, sin_half);
                if keep {
                    out.push(*raw);
                }
            }
        };

        // Pre-allocate and fault output buffers so we benchmark culling + emit rather than OS mmap/munmap.
        let mut base_out = Vec::with_capacity(N);
        let mut new_out = Vec::with_capacity(N);
        run_baseline(&instances, &mut base_out);
        run_new(&cull_keys, &static_raw, &mut new_out);
        let survivors = base_out.len();
        assert!(survivors > N / 10, "expected realistic survivor count, got {survivors}");
        assert_eq!(base_out.len(), new_out.len());
        assert_eq!(
            bytemuck::cast_slice::<InstanceRaw, u8>(&base_out),
            bytemuck::cast_slice::<InstanceRaw, u8>(&new_out),
            "precomputed static cull output must be bit-exact"
        );

        // Warmup.
        for _ in 0..5 {
            run_baseline(std::hint::black_box(&instances), &mut base_out);
            std::hint::black_box(base_out.len());
            run_new(std::hint::black_box(&cull_keys), std::hint::black_box(&static_raw), &mut new_out);
            std::hint::black_box(new_out.len());
        }

        let mut base_ms = Vec::with_capacity(RUNS);
        let mut new_ms = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let t0 = std::time::Instant::now();
            run_baseline(std::hint::black_box(&instances), &mut base_out);
            std::hint::black_box(base_out.as_slice());
            base_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = std::time::Instant::now();
            run_new(std::hint::black_box(&cull_keys), std::hint::black_box(&static_raw), &mut new_out);
            std::hint::black_box(new_out.as_slice());
            new_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        base_ms.sort_by(f64::total_cmp);
        new_ms.sort_by(f64::total_cmp);
        let p = |v: &[f64], frac: f64| v[((v.len() - 1) as f64 * frac).round() as usize];
        let (b_min, b_p50, b_p99) = (base_ms[0], p(&base_ms, 0.5), p(&base_ms, 0.99));
        let (n_min, n_p50, n_p99) = (new_ms[0], p(&new_ms, 0.5), p(&new_ms, 0.99));
        let speedup = b_p50 / n_p50;
        let verdict = if speedup >= 3.0 { "PASS" } else { "KILL" };
        println!(
            "[M-1055-D2] N={N} survivors={survivors} | baseline min/p50/p99={b_min:.3}/{b_p50:.3}/{b_p99:.3} ms | new min/p50/p99={n_min:.3}/{n_p50:.3}/{n_p99:.3} ms | speedup={speedup:.2}x | {verdict}"
        );
        #[cfg(not(debug_assertions))]
        assert!(speedup >= 3.0, "Moonshot M-1055-D2 kill criterion failed: {speedup:.2}x < 3.0x");
    }

    #[test]
    fn single_encoder_and_pooled_readback_gpu_parity() {
        const W: u32 = 64;
        const H: u32 = 64;
        let bpr = (W * 4).div_ceil(256) * 256;
        let (device, queue) = headless_test_device();

        let wgsl = r#"
struct Color { rgba: vec4<f32> };
@group(0) @binding(0) var<storage, read> src: array<Color>;
@group(0) @binding(1) var<storage, read_write> dst: array<Color>;

@compute @workgroup_size(1)
fn cs_main() {
    let c = src[0].rgba;
    dst[0].rgba = vec4<f32>(c.r * 0.5 + 0.25, c.g * 0.75, c.b, 1.0);
}

@group(0) @binding(0) var<storage, read> shade: array<Color>;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(idx & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let u = pos.x / 64.0;
    let v = pos.y / 64.0;
    let base = shade[0].rgba;
    return vec4<f32>(clamp(base.r * u, 0.0, 1.0), clamp(base.g * v, 0.0, 1.0), base.b, 1.0);
}
"#;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("parity shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let cs_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("parity cs"),
            layout: None,
            module: &module,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let rs_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("parity rs"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState { format: OUT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity staging"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity src"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parity dst"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cs_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("parity cs bg"),
            layout: &cs_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dst_buf.as_entire_binding() },
            ],
        });
        let rs_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("parity rs bg"),
            layout: &rs_pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: dst_buf.as_entire_binding() }],
        });
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("parity target"),
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());

        let seed: [f32; 4] = [0.8, 0.6, 0.4, 1.0];
        let read_pixels = |p: PendingRead| -> (Vec<u8>, wgpu::Buffer) {
            let PendingRead { buf, rx, index, w, h, bpr } = p;
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None });
            rx.into_inner().expect("rx").recv().expect("recv").expect("map");
            let data = buf.slice(..).get_mapped_range().expect("range");
            let mut pixels = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                pixels.extend_from_slice(&data[(y * bpr) as usize..(y * bpr + w * 4) as usize]);
            }
            drop(data);
            buf.unmap();
            (pixels, buf)
        };

        // 1) Reference: split 2-encoder submission [enc1.finish(), enc2.finish()].
        queue.write_buffer(&staging, 0, bytemuck::cast_slice(&seed));
        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("split 1") });
        enc1.copy_buffer_to_buffer(&staging, 0, &src_buf, 0, 16);
        {
            let mut cp = enc1.begin_compute_pass(&Default::default());
            cp.set_pipeline(&cs_pipe);
            cp.set_bind_group(0, &cs_bg, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }
        let ref_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ref readback"),
            size: u64::from(bpr * H),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let ref_copy = PlayCopy { tex: tex.clone(), buf: ref_buf, w: W, h: H, bpr };
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("split 2") });
        {
            let mut rp = enc2.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("split rs"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            rp.set_pipeline(&rs_pipe);
            rp.set_bind_group(0, &rs_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        ref_copy.encode(&mut enc2);
        let ref_idx = queue.submit([enc1.finish(), enc2.finish()]);
        let (ref_pixels, _) = read_pixels(ref_copy.start(ref_idx));
        assert!(ref_pixels.iter().any(|&b| b > 0), "reference render must be non-black");

        // 2) Single CommandEncoder + pooled PlayCopy across 6 consecutive frames.
        let pool = crate::show::ReadbackPool::new();
        let mut allocs = 0u32;
        for frame in 0..6 {
            queue.write_buffer(&staging, 0, bytemuck::cast_slice(&seed));
            let buf = pool.acquire(W, H, bpr).unwrap_or_else(|| {
                allocs += 1;
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pooled readback"),
                    size: u64::from(bpr * H),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            });
            let copy = PlayCopy { tex: tex.clone(), buf, w: W, h: H, bpr };
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("single enc") });
            enc.copy_buffer_to_buffer(&staging, 0, &src_buf, 0, 16);
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&cs_pipe);
                cp.set_bind_group(0, &cs_bg, &[]);
                cp.dispatch_workgroups(1, 1, 1);
            }
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("single rs"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    ..Default::default()
                });
                rp.set_pipeline(&rs_pipe);
                rp.set_bind_group(0, &rs_bg, &[]);
                rp.draw(0..3, 0..1);
            }
            copy.encode(&mut enc);
            let idx = queue.submit([enc.finish()]);
            let (pixels, recycled) = read_pixels(copy.start(idx));
            pool.release(W, H, bpr, recycled);
            assert_eq!(pixels, ref_pixels, "frame {frame}: single-encoder RGBA pixels must match split-encoder bit-for-bit");
        }
        assert_eq!(allocs, 1, "pooled PlayCopy must allocate exactly 1 MAP_READ buffer across 6 frames");
        println!("[GPU PARITY] 6/6 frames bit-identical ({} bytes, 0 diffs), MAP_READ allocs={allocs}", ref_pixels.len());
    }
}
