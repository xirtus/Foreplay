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
use std::borrow::Cow;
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
fn alive_lamp_lights(opaque: &Mesh, instanced: &[crate::mesh::InstancedSet]) -> Vec<[f32; 4]> {
    use std::collections::BTreeMap;
    let mut cells: BTreeMap<(i32, i32, i32), (Vec3, f32, f32)> = BTreeMap::new();
    let mut add = |p: Vec3, c: [f32; 4]| {
        let k = ((p.x / 2.0).floor() as i32, (p.y / 2.0).floor() as i32, (p.z / 2.0).floor() as i32);
        let e = cells.entry(k).or_insert((Vec3::ZERO, 0.0, 0.0));
        e.0 += p;
        e.1 += 1.0;
        e.2 += (c[0] + c[1] + c[2]) / 3.0;
    };
    for v in opaque.vertices.iter().filter(|v| v.mat == mat::EMISSIVE) {
        add(Vec3::from(v.pos), v.color);
    }
    for set in instanced {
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
    cull: Arc<[CullKey]>,
    /// Precomputed `InstanceRaw::from(inst)` for static sets (`swim.is_empty() && float.is_none()`).
    static_raw: Arc<[InstanceRaw]>,
    hoods: Arc<[crate::cull::Hood]>,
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

/// Spatial ordering and culling arrays computed once per [`InstancedSet`] and shared across all LODs.
struct SharedSetData {
    order: Vec<usize>,
    hoods: Arc<[crate::cull::Hood]>,
    cull: Arc<[CullKey]>,
    static_raw: Arc<[InstanceRaw]>,
}

impl SharedSetData {
    fn build(instances: &[Instance], radius: f32, is_static: bool, has_foliage: bool) -> Self {
        let things: Vec<(Vec3, f32)> = instances
            .iter()
            .map(|inst| {
                let r = radius * inst.scale.max_element();
                let r = if has_foliage { r.max(0.0) } else { r };
                (inst.pos, r)
            })
            .collect();
        let (order, hoods) = crate::cull::hoods(&things);
        drop(things);
        let cull: Arc<[CullKey]> = order
            .iter()
            .map(|&i| {
                let inst = &instances[i];
                let j = instance_jitter(inst.phase);
                CullKey { pos: inst.pos, rad: radius * inst.scale.max_element(), jitter_sq: j * j }
            })
            .collect();
        let static_raw: Arc<[InstanceRaw]> = if is_static {
            order.iter().map(|&i| InstanceRaw::from(&instances[i])).collect()
        } else {
            Arc::from([])
        };
        Self { order, hoods: Arc::from(hoods), cull, static_raw }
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
    bg_br_hdr2: wgpu::BindGroup,
    bg_h: wgpu::BindGroup,
    bg_v: wgpu::BindGroup,
    bg_f: wgpu::BindGroup,
    bg_f_hdr2: wgpu::BindGroup,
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
            bg_ao: r.post_bg(&v_hdr, &v_depth, &v_b2, &v_scene_d),
            bg_med: r.post_bg(&v_hdr2, &v_depth, &v_b2, dd),
            bg_br: r.post_bg(&v_hdr, dd, &v_b2, dd),
            bg_br_hdr2: r.post_bg(&v_hdr2, dd, &v_b2, dd),
            bg_h: r.post_bg(&v_b1, dd, &v_hdr2, dd),
            bg_v: r.post_bg(&v_b2, dd, &v_hdr2, dd),
            bg_f: r.post_bg(&v_hdr, &v_depth, &v_b1, dd),
            bg_f_hdr2: r.post_bg(&v_hdr2, &v_depth, &v_b1, dd),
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
pub(crate) const KEPT_FROM: u32 = 5;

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
    glass_bounds: GlassBounds,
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
    /// GPU compute frustum + normal-cone + LOD culler for static `GpuSet`s (`FP_GPU_CULL=0` disables).
    static_gpu_cull: Option<StaticGpuCull>,
    /// Dedicated staging buffer for dynamic set `inst_buf` uploads in `encode_frame`.
    inst_staging: crate::staging::Staging,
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
    /// Reused per-frame filtered trample scratch buffer.
    trample_scratch: Vec<(Vec3, f32)>,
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
    #[cfg(not(test))]
    gpu_cull: bool,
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
            #[cfg(not(test))]
            gpu_cull: std::env::var("FP_GPU_CULL").map_or(true, |v| v != "0"),
        }
    }

    #[inline]
    fn gpu_cull(&self) -> bool {
        #[cfg(test)]
        {
            std::env::var("FP_GPU_CULL").map_or(true, |v| v != "0")
        }
        #[cfg(not(test))]
        {
            self.gpu_cull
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

/// A large, one-shot forward mesh on unified Metal shares its CPU read
/// with the reflections. Save the original indices before RT remaps them.
fn reserve_forward(device: &wgpu::Device, m: &Mesh, usage: wgpu::BufferUsages) -> GpuMesh {
    debug_assert!(usage.contains(wgpu::BufferUsages::MAP_WRITE));
    let vb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("opaque"),
        usage: wgpu::BufferUsages::VERTEX | usage,
        size: std::mem::size_of_val(m.vertices.as_slice()) as u64,
        mapped_at_creation: true,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("opaque"),
        contents: bytemuck::cast_slice(&m.indices),
        usage: wgpu::BufferUsages::INDEX | usage,
    });
    GpuMesh { vb, ib, count: m.indices.len() as u32, cutout: false, leaves: false, shade: false }
}

/// Only stores original, contiguous vertex bytes. The mapped GPU buffer
/// is write-only, so all material tests use the same CPU source pages.
pub(crate) struct ForwardUpload<'a> {
    gpu: &'a mut GpuMesh,
    dst: wgpu::BufferViewMut,
}

impl<'a> ForwardUpload<'a> {
    fn new(gpu: &'a mut GpuMesh) -> Self {
        let dst = gpu.vb.get_mapped_range_mut(..).expect("mapped forward vertices");
        Self { gpu, dst }
    }

    pub(crate) fn write(&mut self, first: usize, vertices: &[Vertex]) {
        if !self.gpu.cutout || !self.gpu.leaves {
            let (cutout, leaves) = material_flags(vertices);
            self.gpu.cutout |= cutout;
            self.gpu.leaves |= leaves;
        }
        let start = first * size_of::<Vertex>();
        let bytes = bytemuck::cast_slice(vertices);
        self.dst.slice(start..start + bytes.len()).copy_from_slice(bytes);
    }

    pub(crate) fn finish(self) {
        drop(self.dst);
        self.gpu.vb.unmap();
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

/// Shared 8-bit sRGB / linear transfer tables with exact interval encoding.
/// Each bin `b` covers `[b / 4096, (b + 1) / 4096)` (exact power-of-two scaling).
/// Whenever both endpoints round to the same `u8`, monotonicity guarantees exactness.
struct LinearSrgbTables {
    decode_srgb: [f32; 256],
    decode_unorm: [f32; 256],
    wgt_lut: [f32; 256],
    encode_trunc: [[u8; 2]; 4096],
    encode_round: [[u8; 2]; 4096],
}

impl LinearSrgbTables {
    fn get() -> &'static Self {
        static TABLES: std::sync::OnceLock<LinearSrgbTables> = std::sync::OnceLock::new();
        TABLES.get_or_init(|| {
            let decode_unorm: [f32; 256] = std::array::from_fn(|v| v as f32 / 255.0);
            let decode_srgb: [f32; 256] = std::array::from_fn(|v| decode_unorm[v].powf(2.2));
            let wgt_lut: [f32; 256] = std::array::from_fn(|v| decode_unorm[v].max(0.02));
            let enc = |x: f32, round_half: bool| {
                let s = x.powf(1.0 / 2.2) * 255.0;
                if round_half { (s + 0.5).clamp(0.0, 255.0) as u8 } else { s as u8 }
            };
            let encode_trunc: [[u8; 2]; 4096] = std::array::from_fn(|b| [enc(b as f32 / 4096.0, false), enc((b + 1) as f32 / 4096.0, false)]);
            let encode_round: [[u8; 2]; 4096] = std::array::from_fn(|b| [enc(b as f32 / 4096.0, true), enc((b + 1) as f32 / 4096.0, true)]);
            Self { decode_srgb, decode_unorm, wgt_lut, encode_trunc, encode_round }
        })
    }

    #[inline]
    fn encode_trunc(&self, v: f32) -> u8 {
        if (0.0..1.0).contains(&v) {
            let [lo, hi] = self.encode_trunc[(v * 4096.0) as usize];
            if lo == hi {
                return lo;
            }
        }
        (v.powf(1.0 / 2.2) * 255.0) as u8
    }

    #[inline]
    fn encode_round(&self, v: f32) -> u8 {
        if (0.0..1.0).contains(&v) {
            let [lo, hi] = self.encode_round[(v * 4096.0) as usize];
            if lo == hi {
                return lo;
            }
        }
        (v.powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    }
}

#[inline]
fn hist_coverage(hist: &[u32; 256], scale: f32, area: f32) -> f32 {
    let mut n = 0u32;
    for (a, &count) in hist.iter().enumerate() {
        if count != 0 && a as f32 * scale >= 128.0 {
            n += count;
        }
    }
    n as f32 / area
}

/// Generate a single flat `MipMajor` RGBA8 foliage-atlas mip chain in place on top of `img`.
/// Reuses mip 0's buffer without cloning, averages RGB in linear light via LUT, and matches
/// per-cell alpha coverage via a single-pass 256-bin histogram per cell.
fn atlas_mips_flat(img: image::RgbaImage) -> (Vec<u8>, u32) {
    let (w0, h0) = img.dimensions();
    if w0 == 0 || h0 == 0 {
        return (img.into_raw(), 1);
    }
    let cell0 = w0 / 4;
    if cell0 == 0 {
        return (img.into_raw(), 1);
    }
    let (cols, rows) = (4usize, (h0 / cell0) as usize);
    let mut levels = Vec::with_capacity(8);
    let mut total_bytes = 0usize;
    let (mut cw, mut ch) = (w0 as usize, h0 as usize);
    loop {
        levels.push((total_bytes, cw, ch));
        total_bytes += cw * ch * 4;
        if cw <= 64 {
            break;
        }
        cw /= 2;
        ch /= 2;
    }
    let mut bytes = img.into_raw();
    let base_len = bytes.len();
    if total_bytes > base_len {
        bytes.reserve_exact(total_bytes - base_len);
        bytes.resize(total_bytes, 0);
    }
    let c0 = cell0 as usize;
    let area0 = (c0 * c0) as f32;
    let mut coverage0 = vec![0.0f32; cols * rows];
    {
        let base = &bytes[..base_len];
        for cy in 0..rows {
            for y in cy * c0..(cy + 1) * c0 {
                let row = &base[y * w0 as usize * 4..(y + 1) * w0 as usize * 4];
                for cx in 0..cols {
                    let span = &row[cx * c0 * 4..(cx + 1) * c0 * 4];
                    let mut n = 0u32;
                    for px in span.chunks_exact(4) {
                        if px[3] >= 128 {
                            n += 1;
                        }
                    }
                    coverage0[cy * cols + cx] += n as f32;
                }
            }
        }
        for cov in &mut coverage0 {
            *cov /= area0;
        }
    }
    let tab = LinearSrgbTables::get();
    for lvl in 1..levels.len() {
        let (prev_off, pw, ph) = levels[lvl - 1];
        let (cur_off, nw, nh) = levels[lvl];
        let (left, right) = bytes.split_at_mut(cur_off);
        let prev = &left[prev_off..prev_off + pw * ph * 4];
        let next = &mut right[..nw * nh * 4];
        let c = nw / cols;
        let area = (c * c) as f32;
        let pw4 = pw * 4;
        let nw4 = nw * 4;
        let downsample_row = |y: usize, dst_row: &mut [u8], hists: Option<&mut [[u32; 256]; 4]>| {
            let r0 = &prev[(y * 2) * pw4..(y * 2 + 1) * pw4];
            let r1 = &prev[(y * 2 + 1) * pw4..(y * 2 + 2) * pw4];
            if let Some(hists) = hists {
                for cx in 0..cols {
                    let x_start = cx * c;
                    let hist = &mut hists[cx];
                    for lx in 0..c {
                        let x = x_start + lx;
                        let sx = x * 8;
                        let p00 = &r0[sx..sx + 4];
                        let p10 = &r0[sx + 4..sx + 8];
                        let p01 = &r1[sx..sx + 4];
                        let p11 = &r1[sx + 4..sx + 8];
                        let w00 = tab.wgt_lut[p00[3] as usize];
                        let w10 = tab.wgt_lut[p10[3] as usize];
                        let w01 = tab.wgt_lut[p01[3] as usize];
                        let w11 = tab.wgt_lut[p11[3] as usize];
                        let acc0 = tab.decode_srgb[p00[0] as usize] * w00
                            + tab.decode_srgb[p10[0] as usize] * w10
                            + tab.decode_srgb[p01[0] as usize] * w01
                            + tab.decode_srgb[p11[0] as usize] * w11;
                        let acc1 = tab.decode_srgb[p00[1] as usize] * w00
                            + tab.decode_srgb[p10[1] as usize] * w10
                            + tab.decode_srgb[p01[1] as usize] * w01
                            + tab.decode_srgb[p11[1] as usize] * w11;
                        let acc2 = tab.decode_srgb[p00[2] as usize] * w00
                            + tab.decode_srgb[p10[2] as usize] * w10
                            + tab.decode_srgb[p01[2] as usize] * w01
                            + tab.decode_srgb[p11[2] as usize] * w11;
                        let acc3 = tab.decode_unorm[p00[3] as usize]
                            + tab.decode_unorm[p10[3] as usize]
                            + tab.decode_unorm[p01[3] as usize]
                            + tab.decode_unorm[p11[3] as usize];
                        let wsum = w00 + w10 + w01 + w11;
                        let a_out = ((acc3 / 4.0) * 255.0) as u8;
                        let dst = &mut dst_row[x * 4..x * 4 + 4];
                        dst[0] = tab.encode_trunc(acc0 / wsum);
                        dst[1] = tab.encode_trunc(acc1 / wsum);
                        dst[2] = tab.encode_trunc(acc2 / wsum);
                        dst[3] = a_out;
                        hist[a_out as usize] += 1;
                    }
                }
            }
            let covered = if c > 0 { cols * c } else { 0 };
            for x in covered..nw {
                let sx = x * 8;
                let p00 = &r0[sx..sx + 4];
                let p10 = &r0[sx + 4..sx + 8];
                let p01 = &r1[sx..sx + 4];
                let p11 = &r1[sx + 4..sx + 8];
                let w00 = tab.wgt_lut[p00[3] as usize];
                let w10 = tab.wgt_lut[p10[3] as usize];
                let w01 = tab.wgt_lut[p01[3] as usize];
                let w11 = tab.wgt_lut[p11[3] as usize];
                let acc0 = tab.decode_srgb[p00[0] as usize] * w00
                    + tab.decode_srgb[p10[0] as usize] * w10
                    + tab.decode_srgb[p01[0] as usize] * w01
                    + tab.decode_srgb[p11[0] as usize] * w11;
                let acc1 = tab.decode_srgb[p00[1] as usize] * w00
                    + tab.decode_srgb[p10[1] as usize] * w10
                    + tab.decode_srgb[p01[1] as usize] * w01
                    + tab.decode_srgb[p11[1] as usize] * w11;
                let acc2 = tab.decode_srgb[p00[2] as usize] * w00
                    + tab.decode_srgb[p10[2] as usize] * w10
                    + tab.decode_srgb[p01[2] as usize] * w01
                    + tab.decode_srgb[p11[2] as usize] * w11;
                let acc3 = tab.decode_unorm[p00[3] as usize]
                    + tab.decode_unorm[p10[3] as usize]
                    + tab.decode_unorm[p01[3] as usize]
                    + tab.decode_unorm[p11[3] as usize];
                let wsum = w00 + w10 + w01 + w11;
                let dst = &mut dst_row[x * 4..x * 4 + 4];
                dst[0] = tab.encode_trunc(acc0 / wsum);
                dst[1] = tab.encode_trunc(acc1 / wsum);
                dst[2] = tab.encode_trunc(acc2 / wsum);
                dst[3] = ((acc3 / 4.0) * 255.0) as u8;
            }
        };
        for cy in 0..rows {
            let mut hists = [[0u32; 256]; 4];
            let band_start = cy * c * nw4;
            let band = &mut next[band_start..band_start + c * nw4];
            for ly in 0..c {
                let y = cy * c + ly;
                downsample_row(y, &mut band[ly * nw4..(ly + 1) * nw4], Some(&mut hists));
            }
            for cx in 0..cols {
                let target = coverage0[cy * cols + cx];
                if target <= 0.0 {
                    continue;
                }
                let mut scale = 1.0f32;
                for _ in 0..14 {
                    let cov = hist_coverage(&hists[cx], scale, area);
                    if cov < target * 0.97 {
                        scale *= 1.08;
                    } else if cov > target * 1.04 {
                        scale /= 1.04;
                    } else {
                        break;
                    }
                }
                if scale == 1.0 {
                    continue;
                }
                let alpha_lut: [u8; 256] = std::array::from_fn(|a| ((a as f32) * scale).min(255.0) as u8);
                let x_off = cx * c * 4;
                let x_len = c * 4;
                for ly in 0..c {
                    let span = &mut band[ly * nw4 + x_off..ly * nw4 + x_off + x_len];
                    for px in span.chunks_exact_mut(4) {
                        px[3] = alpha_lut[px[3] as usize];
                    }
                }
            }
        }
        for y in rows * c..nh {
            downsample_row(y, &mut next[y * nw4..(y + 1) * nw4], None);
        }
    }
    (bytes, levels.len() as u32)
}

mod pipelines;
pub(crate) use pipelines::IslandPipelines;

impl Renderer {
    pub fn new(scene: &Scene) -> Result<Self, String> {
        Self::new_with_graphics(scene, Default::default())
    }

    pub(crate) fn new_with_graphics(scene: &Scene, graphics: crate::settings::GraphicsSettings) -> Result<Self, String> {
        let (device, queue) = Self::offscreen_device()?;
        Self::try_with_device(device, queue, scene, graphics)
    }

    pub(crate) fn offscreen_device() -> Result<(wgpu::Device, wgpu::Queue), String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("adapter: {e:?}"))?;
        eprintln!("[render] adapter: {:?}", adapter.get_info().name);
        Self::request_device(&adapter)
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
        let materials = crate::material_stream::Materials::for_layout(&scene.layout, None);
        let prepared = IslandPipelines::compile(&device, &queue, &scene.layout);
        let materials = materials.upload(&device, &queue, &|| Ok(()))?;
        Self::try_with_stream_checked(device, queue, scene.draw_inputs(), graphics, materials, prepared, &|| Ok(()))
    }

    /// Check between large startup passes, never inside a draw, buffer
    /// writer, or submitted acceleration structure build.
    pub(crate) fn try_with_stream_checked(
        device: wgpu::Device,
        queue: wgpu::Queue,
        scene: crate::scene::DrawInputs<'_>,
        graphics: crate::settings::GraphicsSettings,
        materials: crate::material_stream::MaterialTextures,
        prepared: IslandPipelines,
        active: &dyn Fn() -> Result<(), String>,
    ) -> Result<Self, String> {
        active()?;
        let lay = scene.layout;
        // ---- textures
        let hdims = (lay.height.nx as u32, lay.height.nz as u32);
        let over_water = lay.over_water();
        // ground cover for the per-blade grass (and the terrain / far cards that blend with it)
        let terrain_geometry = lay.height.geometry();
        let opaque_key = static_clusters::mesh_key(&scene.opaque);
        let grass_field = prepared.blades.as_ref().map(|_| crate::grassfield::GrassField::cached(lay, &scene.opaque, &over_water, opaque_key));
        active()?;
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
        drop((height_cover, over_water));
        let mut mask_bytes = Vec::with_capacity(lay.masks.data.len() * 4);
        for m in &lay.masks.data {
            mask_bytes.extend_from_slice(&m.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8));
        }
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
        drop(mask_bytes);
        // Light clusters depend on the original, full-detail mesh and every instance.
        let alive_lamps = alive_lamp_lights(&scene.opaque, &scene.instanced);
        let (atlas_w, atlas_h) = scene.atlas.dimensions();
        let (atlas_bytes, atlas_mip_count) = atlas_mips_flat(scene.atlas.into_owned());
        let atlas_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("atlas"),
                size: wgpu::Extent3d { width: atlas_w, height: atlas_h, depth_or_array_layers: 1 },
                mip_level_count: atlas_mip_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::MipMajor,
            &atlas_bytes,
        );
        drop(atlas_bytes);
        active()?;
        let [[rock_alb_tex, rock_dat_tex], [ground_alb_tex, ground_dat_tex], [wall_alb_tex, wall_dat_tex]]
            = materials;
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
        let IslandPipelines {
            bgl, post_bgl, tex_bgl, globals, globals_near,
            scene_mod, post_mod, pl_post, sea_ocean, blades,
            rt_layout, p_sky, p_sky_last, p_terrain_depth, p_terrain,
            p_terrain_shadow, p_object, p_object_solid, p_cutout_z, p_leaf_depth,
            p_object_shadow, p_object_shadow_solid, p_shade, p_curl_spray, p_glass,
            p_medium, p_ao, p_bright, p_blur_h, p_blur_v,
            final_pipes, hud, p_glass_under, p_glass_over, p_tex, p_tex_shadow,
            p_tex_blend, p_water, p_curl, p_sea,
        } = prepared;
        let grass = blades.zip(grass_field).map(|(b, field)| GrassPass {
            gpu: b.gpu, field, stream: crate::grassfield::GrassStream::new(),
            pipeline: b.pipeline, seen: b.seen, resident: [0; 4],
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
        active()?;
        // FP_DENSIFY=<levels>: stress geometry (rock / wall triangles split 4x per level)
        let mut plain = scene.opaque;
        let mut plain_key = opaque_key;
        if let Some(n) = std::env::var("FP_DENSIFY").ok().and_then(|s| s.parse::<u32>().ok()).filter(|&n| n > 0) {
            let t0 = std::time::Instant::now();
            let d = visbuf::densify(&plain, n);
            eprintln!("[render] FP_DENSIFY={n}: static opaque {} -> {} tris ({:?})", plain.triangle_count(), d.triangle_count(), t0.elapsed());
            plain = Cow::Owned(d);
            // A successful visibility pass replaces this mesh again before clustering.
            plain_key = None;
        }
        let geographic_roads = (terrain_geometry[2] > crate::layout::CELL && scene.roads.triangle_count() > 0)
            .then(|| StaticClusters::build(&scene.roads, static_clusters::mesh_key(&scene.roads), true, "island-bounds-roads-"));
        let mut visbuf = if visbuf::requested() {
            let indexed = device.features().contains(visbuf::INDEXED_FEATURES).then(|| device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("visbuf indexed"), source: wgpu::ShaderSource::Wgsl(shader_src("visbuf_indexed", lay).into()) }));
            visbuf::VisbufStatic::new(&device, &plain, &bgl, &scene_mod, indexed.as_ref(), HDR, DEPTH)
        } else {
            None
        };
        // The main view now has its own data. Release the full source before
        // the shadow uploads. On a visibility fallback keep the exact source.
        if let Some(v) = &mut visbuf {
            plain = Cow::Owned(std::mem::take(&mut v.coarse));
            plain_key = None;
        }
        settle(&device, &queue);
        active()?;
        // Finish the CPU's large vertex scan before the GPU allocation
        // competes for the same physical pages on unified memory machines.
        let plain_key = plain_key.or_else(|| static_clusters::mesh_key(&plain));
        let static_clusters = StaticClusters::build(&plain, plain_key, visbuf.is_none(), "island-bounds-main-");
        active()?;
        let upload = static_upload_usage(&device);
        let shared_geometry = upload.contains(wgpu::BufferUsages::MAP_WRITE);
        let upload_statics = if visbuf.is_some() && std::env::var_os("FP_BENCH_STATIC").is_none() { upload_shade } else { upload_with_usage };
        // Only the full forward route uses exactly the same CPU mesh for
        // both consumers. Small scenes stay on the single-copy upload path.
        let fuse = shared_geometry && rt_layout.is_some() && visbuf.is_none()
            && matches!(plain, Cow::Owned(_)) && !plain.indices.is_empty()
            && std::mem::size_of_val(plain.vertices.as_slice()) >= 64 << 20;
        let opaque = if fuse { reserve_forward(&device, &plain, upload) } else { upload_statics(&device, &plain, "opaque", upload) };
        let mut statics = vec![opaque, upload_with_usage(&device, &scene.roads, "roads", upload)];
        // No ray queries means no further consumer of the original road data.
        let reflection = rt_layout.map(|layout| (layout, scene.roads));
        if !shared_geometry { settle(&device, &queue); }
        let (rough, rough_key, wide_statics) = if let Some(v) = &mut visbuf {
            drop(plain);
            let rough = std::mem::take(&mut v.rough);
            let key = static_clusters::mesh_key(&rough);
            let clusters = StaticClusters::build(&rough, key, false, "island-bounds-wide-");
            let wide = (upload_statics(&device, &rough, "opaque, wide shadows", upload), clusters);
            (Cow::Owned(rough), key, Some(wide))
        } else {
            (plain, plain_key, None)
        };
        // The fused buffer has no live mapped view yet. Once we enter
        // build_island, finish writing it and settle the BLAS before exiting.
        active()?;
        let water_rt = reflection.map(|(rt_layout, roads)| {
            let t0 = std::time::Instant::now();
            let visibility_key = rough_key.map(|k| ground.visibility_key(k));
            let forward = fuse.then(|| ForwardUpload::new(&mut statics[0]));
            let rt = crate::water_rt::WaterRt::build_island(&device, &queue, rt_layout, &tv, &ti, (rough, visibility_key, forward), roads, |x, z| ground.low(x, z));
            settle(&device, &queue);
            crate::load_log::note(&format!("[render] ray-traced water: {} triangles in {:?}", rt.triangles, t0.elapsed()));
            rt
        });
        active()?;
        let terrain = GpuMesh {
            vb: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("terrain vb"), contents: bytemuck::cast_slice(&tv), usage: wgpu::BufferUsages::VERTEX | upload }),
            ib: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("terrain ib"), contents: bytemuck::cast_slice(&ti), usage: wgpu::BufferUsages::INDEX | upload }),
            count: ti.len() as u32,
            shade: false,
            cutout: false,
            leaves: false,
        };
        drop((tv, ti));
        let glass_bounds = GlassBounds::from_mesh(&scene.glass);
        let glass = upload_with_usage(&device, &scene.glass, "glass", upload);
        drop(scene.glass);
        let inland_water = upload_with_usage(&device, &scene.inland_water, "inland water", upload);
        drop(scene.inland_water);
        let mut sets = Vec::new();
        let mut upload_set = |name: Cow<'_, str>, mesh: &Mesh, far: &[(f32, Mesh)], instances: Cow<'_, [Instance]>, swim: Cow<'_, [crate::mesh::Swim]>, casts_shadow: bool| {
            if instances.is_empty() || mesh.indices.is_empty() {
                return;
            }
            let (lo, hi) = mesh.bounds();
            let radius = lo.abs().max(hi.abs()).length();
            let tris = mesh.triangle_count();
            let max_dist = if name.contains("grass") || name.contains("seagrass") {
                160.0
            } else if name.ends_with("_near") {
                // modelled detail (roof tiles) the shaders fade out by 42 m
                44.0
            } else if tris < 40 {
                250.0
            } else if name.contains("fish") || name.contains("reef") {
                600.0
            } else {
                f32::MAX
            };
            let is_foliage = name.starts_with("town_pcg_");
            let float = (name.starts_with("boat_") || name.starts_with("buoy_")).then(|| Vec2::new((hi.z - lo.z).max(0.6) * 0.4, (hi.x - lo.x).max(0.6) * 0.4));
            let is_static = swim.is_empty() && float.is_none();
            if !shared_geometry && sets.len() % 32 == 31 {
                settle(&device, &queue);
            }
            // Compute spatial ordering and culling/raw arrays once and share across all LODs.
            let shared = SharedSetData::build(&instances, radius, is_static, is_foliage);
            let foliage = is_foliage.then(|| {
                let fi: Vec<_> = shared
                    .order
                    .iter()
                    .map(|&k| {
                        let i = &instances[k];
                        let mut f = foreplay_render::gpu_foliage_cull::GpuFoliageInstance::new(i.pos.to_array(), 1.0, radius * i.scale.max_element(), i.yaw, k as u32);
                        f.bounds_wind[3] = i.phase;
                        f
                    })
                    .collect();
                // small props (pots, weeds) stop at the mid tier (140 m), trees and climbers go to the far tier
                (fi, if tris < 120 { 1 } else { 2 })
            });
            let (base_instances, base_swim) = if is_static {
                (Vec::new(), Vec::new())
            } else {
                let ordered_inst = crate::cull::put(&instances, &shared.order);
                let ordered_swim = if swim.is_empty() { Vec::new() } else { crate::cull::put(&swim, &shared.order) };
                (ordered_inst, ordered_swim)
            };
            drop((instances, swim));
            let end = |k: usize| far.get(k).map_or(f32::MAX, |f| f.0);
            for (k, (from, far_mesh)) in far.iter().map(|(d, m)| (*d, m)).enumerate() {
                if far_mesh.indices.is_empty() {
                    // from here on it is not seen any more
                    continue;
                }
                let far_inst = if is_static { Vec::new() } else { base_instances.clone() };
                let far_swim = if is_static || base_swim.is_empty() { Vec::new() } else { base_swim.clone() };
                sets.push(GpuSet {
                    name: name.as_ref().to_owned(),
                    mesh: upload_with_usage(&device, far_mesh, name.as_ref(), upload),
                    instances: far_inst,
                    cull: Arc::clone(&shared.cull),
                    static_raw: Arc::clone(&shared.static_raw),
                    hoods: Arc::clone(&shared.hoods),
                    radius,
                    max_dist,
                    casts_shadow,
                    step: [from, end(k + 1)],
                    foliage: None,
                    float: None,
                    swim: far_swim,
                });
            }
            let base_casts_shadow = casts_shadow || !name.contains("grass");
            let base_name = name.into_owned();
            let base_mesh = upload_with_usage(&device, mesh, &base_name, upload);
            sets.push(GpuSet {
                name: base_name,
                mesh: base_mesh,
                instances: base_instances,
                cull: shared.cull,
                static_raw: shared.static_raw,
                hoods: shared.hoods,
                radius,
                max_dist,
                casts_shadow: base_casts_shadow,
                step: [0.0, end(0)],
                foliage,
                float,
                swim: base_swim,
            });
        };
        // Finish all LODs in scene order, then free each one-shot prototype.
        match scene.instanced {
            Cow::Borrowed(sets) => sets.iter().for_each(|s| upload_set(Cow::Borrowed(&s.name), &s.mesh, &s.far, Cow::Borrowed(&s.instances), Cow::Borrowed(&s.swim), s.casts_shadow)),
            Cow::Owned(sets) => sets.into_iter().for_each(|s| upload_set(Cow::Owned(s.name), &s.mesh, &s.far, Cow::Owned(s.instances), Cow::Owned(s.swim), s.casts_shadow)),
        }
        active()?;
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
        let static_gpu_cull = StaticGpuCull::new(&device, &queue, &sets);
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
            static_gpu_cull,
            inst_staging: Default::default(),
            hud,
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
            trample_scratch: Vec::new(),
            env: Env::default(),
            ground_stamps: Vec::new(),
            alive_lamps,
            caves,
            veins: None,
            creases: Default::default(),
            last_face: [None; WRINKLED],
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
            glass_bounds,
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
        active()?;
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

    /// The first target is ready at startup. Other formats, including an
    /// RGBA capture from a BGRA window, use the same descriptor on demand.
    fn final_pipeline(&mut self, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        self.final_pipes.entry(format).or_insert_with(|| pipelines::grade_pipeline(&self.device, &self.pl_post, &self.post_mod, format))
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
        self.inst_staging.submitted();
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
        Self::prepare_overlays_on(&self.device, &self.queue, overlays);
    }

    /// Overlay pipelines need only the device and queue. A launching game
    /// can prepare them while its world is still uploading on another thread.
    pub(crate) fn prepare_overlays_on(device: &wgpu::Device, queue: &wgpu::Queue, overlays: &mut [&mut dyn OverlayPass]) {
        for o in overlays.iter_mut() {
            o.prepare(device, queue, HDR);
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
        steps::at(Step::Finish);
        let tf = std::time::Instant::now();
        let cmd = enc.finish();
        let finish_ms = tf.elapsed().as_secs_f32() * 1000.0;
        steps::at(Step::Submit);
        let ts = std::time::Instant::now();
        let index = self.queue.submit([cmd]);
        self.play_index = Some(index.clone());
        self.staging.submitted();
        self.inst_staging.submitted();
        if let Some(gt) = &self.gpu_timer {
            gt.submitted(index);
        }
        if self.nudge {
            self.queue.submit([]);
        }
        self.last_encode_ms.0[4] = finish_ms + ts.elapsed().as_secs_f32() * 1000.0;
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
        let room = |slot: &mut Option<(wgpu::Buffer, u64)>, need: u64, usage: wgpu::BufferUsages, label: &str| {
            if slot.as_ref().is_none_or(|(_, cap)| *cap < need) {
                let cap = need.next_power_of_two().max(65536);
                *slot = Some((dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: cap, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), cap));
            }
            slot.as_ref().expect("dyn buffer").0.clone()
        };
        let (vertices, indices) = ((nv * std::mem::size_of::<Vertex>()) as u64, (ni * 4) as u64);
        let places_bytes = (self.mover.vertices() as u64) * 16;
        let inst_bytes = (inst.len() * std::mem::size_of::<InstanceRaw>()) as u64;
        let (whole, after_places) = (vertices + indices, vertices + indices + places_bytes);
        let all = after_places + inst_bytes;
        if all > 0 {
            let mut view = self.staging.open(dev, all).get_mapped_range_mut(0..all).expect("staging is mapped");
            if nv > 0 {
                let parts: Vec<&[u8]> = streamed
                    .iter()
                    .map(|m| bytemuck::cast_slice(&m.vertices))
                    .chain(streamed.iter().map(|m| bytemuck::cast_slice(&m.indices)))
                    .collect();
                copy_all(view.slice(0..whole as usize), &parts);
            }
            if places_bytes > 0 {
                self.mover.pack_into_write_only(&moved, view.slice(whole as usize..after_places as usize));
            }
            if inst_bytes > 0 {
                view.slice(after_places as usize..all as usize).copy_from_slice(bytemuck::cast_slice(&inst));
            }
            drop(view);
            if nv > 0 {
                self.staging.copy(0, &room(&mut c.stream_vb, vertices, wgpu::BufferUsages::VERTEX, "dyn stream vb"), vertices);
                self.staging.copy(vertices, &room(&mut c.stream_ib, indices, wgpu::BufferUsages::INDEX, "dyn stream ib"), indices);
            }
            if places_bytes > 0 {
                self.staging.copy(whole, self.mover.moved_buffer(dev), places_bytes);
            }
            if inst_bytes > 0 {
                self.staging.copy(after_places, &room(&mut c.inst, inst_bytes, wgpu::BufferUsages::VERTEX, "dyn instances"), inst_bytes);
            }
        }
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
        let (bytes, mip_count) = tex_mips_flat(t, srgb);
        let tex = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("model texture"),
                size: wgpu::Extent3d { width: t.width().max(1), height: t.height().max(1), depth_or_array_layers: 1 },
                mip_level_count: mip_count,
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
            self.trample_scratch.clear();
            self.trample_scratch.extend(
                self.trample
                    .iter()
                    .copied()
                    .filter(|(c, r)| c.is_finite() && *r > 0.0 && c.distance(view.eye) < crate::grassfield::GRASS_FAR),
            );
            self.trample_scratch.sort_by(|a, b| a.0.distance_squared(view.eye).total_cmp(&b.0.distance_squared(view.eye)));
            for (s, (c, r)) in spheres.iter_mut().zip(self.trample_scratch.iter()) {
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
                    // Dirty Z-row slice straight into the storage buffer (no sample_cpu loop, no dead texture upload).
                    if d.is_dirty() && (view.time - self.deform_sent).abs() > 1.0 / 12.0 {
                        self.deform_sent = view.time;
                        upload_deform_dirty(d, &self.deform_buf, &self.queue);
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
        let mut inst_staging = std::mem::take(&mut self.inst_staging);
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
        let cave_close: Vec<[f32; 4]>;
        let close: &[[f32; 4]] = if let Some(cave) = this.caves.iter().find(|c| c.inside(view.eye)) {
            let mut v = Vec::with_capacity(env.point_lights.len() + 8);
            v.extend_from_slice(&env.point_lights);
            v.extend(cave.lamp_lights(view.eye));
            cave_close = v;
            &cave_close
        } else {
            &env.point_lights
        };
        let (lamps, lamp_n) = alive_pick_lamps(&this.alive_lamps, view.eye, fwd, env.night.max(env.flash * 0.0), close);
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
        if near_on {
            let g_near = Globals { shadow_mat: shadow_near.to_cols_array_2d(), ..g };
            this.queue.write_buffer(&this.globals_near, 0, bytemuck::bytes_of(&g_near));
        }

        // ---- per-view instance culling
        let use_gpu_cull = fenv.gpu_cull() && !this.skyline && this.static_gpu_cull.is_some();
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
        let gpu_cull_active = if use_gpu_cull {
            this.static_gpu_cull.as_ref().map(|gc| {
                let cparams = GpuCullParams {
                    eye_inv_zoom_sq: [view.eye.x, view.eye.y, view.eye.z, 1.0 / (zoom * zoom)],
                    fwd_pad: [fwd.x, fwd.y, fwd.z, 0.0],
                    cone: [cos_half, sin_half, 0.0, 0.0],
                    shadow_c_r: [shadow_c.x, shadow_c.z, r, r * 2.5],
                    near_info: [near_r, near_back, if near_on { 1.0 } else { 0.0 }, if reuse_shadow { 0.0 } else { 1.0 }],
                    counts: [gc.total_instances, gc.set_count, gc.wg_x, 0],
                    shadow_near: shadow_near.to_cols_array_2d(),
                    frustum_planes: foliage_uniforms.frustum_planes,
                    foliage_lod: [
                        foliage_uniforms.lod_distances[0],
                        foliage_uniforms.lod_distances[1],
                        foliage_uniforms.lod_distances[2],
                        foliage_uniforms.camera_pos_max_dist[3],
                    ],
                };
                gc.encode_dispatch(&this.queue, enc, &cparams);
                gc
            })
        } else {
            None
        };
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
        // instances, results come back in order. When `gpu_cull_active` is Some,
        // static sets are already dispatched on the GPU and skipped on the CPU.
        const CHUNK: usize = 1024;
        let mut items: Vec<(usize, usize, usize)> = Vec::new();
        for (k, s) in sets.iter().enumerate() {
            if gpu_cull_active.is_some() && !s.static_raw.is_empty() {
                continue;
            }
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
            let static_raw: &[InstanceRaw] = &s.static_raw;
            let cull: &[CullKey] = &s.cull;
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
        let culled: Vec<[Vec<InstanceRaw>; 3]> = if items.is_empty() {
            Vec::new()
        } else {
            match crate::workers::pool() {
                Some(pool) => pool.install(|| items.par_iter().map(cull_item).collect()),
                None => items.iter().map(cull_item).collect(),
            }
        };
        steps::at(Step::Instances);
        let hidden = hidden.map(std::sync::atomic::AtomicUsize::into_inner);
        let mut at = 0u32;
        let mut parts: Vec<&[u8]> = Vec::new();
        let mut cursor = 0usize;
        if !items.is_empty() {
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
        }
        let drawn = [inst_bufs.iter().map(|b| b.2).sum(), inst_bufs.iter().map(|b| b.4).sum(), near_bufs.iter().map(|b| b.2).sum()];
        let bytes = u64::from(at) * std::mem::size_of::<InstanceRaw>() as u64;
        let inst_buf = match inst_kept.take() {
            Some(b) if b.size() >= bytes => b,
            _ => this.device.create_buffer(&wgpu::BufferDescriptor { label: Some("instances"), size: bytes.next_power_of_two().max(65536), usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
        };
        if bytes > 0 {
            let mut view = inst_staging.open(&this.device, bytes).get_mapped_range_mut(0..bytes).expect("inst staging mapped");
            if bytes < (1 << 20) {
                let mut offset = 0usize;
                for &p in &parts {
                    let end = offset + p.len();
                    view.slice(offset..end).copy_from_slice(p);
                    offset = end;
                }
            } else {
                copy_all(view.slice(..), &parts);
            }
            drop(view);
            inst_staging.copy(0, &inst_buf, bytes);
            inst_staging.encode(enc);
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
                    clusters.draw_frustum_only(&mut rp, wide, &this.identity_inst, &shadow_mat);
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
                if let Some(gc) = gpu_cull_active {
                    gc.draw_sets(&mut rp, sets, 1, |m| m.cutout == cutout, true);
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
        // ---- near shadow cascade (skip opening/clearing shadow_layers[1] when !near_on)
        if near_on {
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
            rp.set_bind_group(0, &t.bg_shadow_near, &[]);
            rp.set_pipeline(&this.p_terrain_shadow);
            rp.set_vertex_buffer(0, this.terrain.vb.slice(..));
            rp.set_index_buffer(this.terrain.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..this.terrain.count, 0, 0..1);
            for cutout in [false, true] {
                rp.set_pipeline(if this.statics[0].shade { &this.p_shade } else if cutout { &this.p_object_shadow } else { &this.p_object_shadow_solid });
                if this.statics[0].cutout == cutout {
                    this.static_clusters.draw_frustum_only(&mut rp, &this.statics[0], &this.identity_inst, &shadow_near);
                }
                rp.set_pipeline(if cutout { &this.p_object_shadow } else { &this.p_object_shadow_solid });
                let road_start = if let Some(roads) = &this.geographic_roads {
                    if this.statics[1].cutout == cutout {
                        roads.draw_frustum_only(&mut rp, &this.statics[1], &this.identity_inst, &shadow_near);
                    }
                    2
                } else {
                    1
                };
                for m in this.statics[road_start..].iter().filter(|m| m.cutout == cutout) {
                    draw(&mut rp, m, &this.identity_inst, 1);
                }
                for (k, buf, n) in near_bufs.iter().filter(|b| this.sets[b.0].mesh.cutout == cutout) {
                    draw_set(&mut rp, *k, *buf, *n);
                }
                if let Some(gc) = gpu_cull_active {
                    gc.draw_sets(&mut rp, sets, 2, |m| m.cutout == cutout, true);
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
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "near_shadow");
        }
        // ---- opaque
        // What is hidden is never shaded: the ground's depth first, then everything that
        // stands on it, solid things before leaves, then the ground's colour and the sky
        // where they still show. `FP_SHADE_HIDDEN=1` keeps the old way, to compare: ground and
        // sky first, and every shader with its `discard`.
        let shade_hidden = fenv.shade_hidden();
        let has_tex_blend = has_tex && textured.iter().any(|d| d.blend);
        let beach = this.sea.set.params.beach;
        let curl = view.eye.distance(Vec3::new(beach.x, 0.0, beach.y)) < 900.0;
        let has_water = sea_gpu.count > 0 || this.inland_water.count > 0 || curl;
        let plan = TbdrPlan::build(
            shade_hidden,
            view.eye.y,
            wave_over,
            this.glass.count > 0 && this.glass_bounds.under.is_some_and(|b| aabb_in_rev_z_frustum(&vp, b)),
            this.glass.count > 0 && this.glass_bounds.over.is_some_and(|b| aabb_in_rev_z_frustum(&vp, b)),
            this.glass.count > 0 && this.glass_bounds.all.is_some_and(|b| aabb_in_rev_z_frustum(&vp, b)),
            has_tex_blend,
            has_water,
            falls_frame.is_some(),
        );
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
        let draw_ground_and_sky = |rp: &mut wgpu::RenderPass, hidden: bool| {
            rp.set_bind_group(0, &t.bg_main, &[]);
            if hidden {
                rp.set_pipeline(&this.p_sky);
                rp.draw(0..3, 0..1);
            }
            rp.set_pipeline(&this.p_terrain);
            terrain(rp);
            if !hidden {
                rp.set_pipeline(&this.p_sky_last);
                rp.draw(0..3, 0..1);
            }
        };
        if !plan.merge_ground_and_sky {
            let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, true, "ground and sky");
            draw_ground_and_sky(&mut rp, true);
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
                if let Some(gc) = gpu_cull_active {
                    gc.draw_sets(rp, sets, 0, |m| Layers::of(m) == wanted, false);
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
            // Merge ground + sky into the tail of the opaque render pass so TBDR GPUs
            // keep full-res HDR + Depth resident in on-chip tile memory (saves 1 Store/Load).
            if plan.merge_ground_and_sky {
                timed!("opaque");
                draw_ground_and_sky(&mut rp, false);
            }
        }
        if !plan.merge_ground_and_sky
            && let Some(gt) = &this.gpu_timer
        {
            gt.mark(enc, "opaque");
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "ground");
        }
        // `scene_d` stays immutable after this single opaque-depth snapshot: water, glass,
        // and `fs_ao` (`bg_ao` binding 3) all read it read-only. `opaque_d` is only needed
        // as a separate depth-stencil attachment for underwater `clear_glass` (`p_glass`).
        copy_tex(enc, &t.depth, &t.scene_d, iw, ih);
        if plan.copy_opaque_d {
            copy_tex(enc, &t.depth, &t.opaque_d, iw, ih);
        }
        if plan.copy_scene_c_before_transparent {
            copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "copies");
        }
        // ---- glass, falls, mist
        // Under water the glass waits until the sea's haze is drawn: haze goes by the depth of what
        // lies behind the glass, so it would cover the reflections and leave the outlines of near
        // things standing where the pane has moved them away.
        if plan.run_transparent {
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
            if plan.copy_scene_c_before_transparent {
                rp.set_pipeline(&this.p_glass_under);
                draw1(&mut rp, &this.glass);
            }
            if has_tex_blend {
                rp.set_pipeline(&this.p_tex_blend);
                this.draw_tex(&mut rp, textured, Some(true), |_| true);
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "transparent");
        }
        if plan.run_water {
            if plan.copy_scene_c_before_water {
                copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
            }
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
            if sea_gpu.count > 0 {
                rp.set_pipeline(if shade_hidden { &this.p_water } else { &this.p_sea });
                draw1(&mut rp, sea_gpu);
            }
            // `curl_drawn` in breaker.wgsl asks the same
            if curl {
                rp.set_pipeline(&this.p_curl);
                rp.set_vertex_buffer(0, this.curl.0.slice(..));
                rp.set_index_buffer(this.curl.1.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..this.curl.2, 0, 0..ocean::breaker::CRESTS);
            }
            if this.inland_water.count > 0 {
                rp.set_pipeline(&this.p_water);
                draw1(&mut rp, &this.inland_water);
            }
            if curl {
                rp.set_pipeline(&this.p_curl_spray);
                rp.draw(0..6, 0..ocean::breaker::DROPS);
            }
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "water");
        }
        if plan.run_glass_over {
            // the tops of the domes stand before the sea: drawn earlier, the sea would cover them
            if plan.copy_scene_c_before_glass_over {
                copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
            }
            clear_glass(enc, &t, &t.v_depth, &this.p_glass_over, &this.glass, false);
        }
        // ---- FluidFlux falls: glassy nappe, droplet streaks, spray volume (after the
        // water so the pool surface occludes what is under it and splashes sit on top)
        if let Some((fx, ff)) = &falls_frame {
            if plan.copy_scene_c_before_falls {
                copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
            }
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
        // ---- Hyper GTAO/SSGI + contact shadows: hdr -> hdr2 (skipped when AO is off, medium is
        // skipped, and no tryst falls draw into `hdr2` — `fs_ao` is an exact identity copy).
        let ao_off = !this.graphics.corner_shade || fenv.post_no_ao;
        let skip_ao = plan.skip_ao(ao_off, new_falls.is_some() || clear_drops.is_some());
        if !skip_ao {
            fullscreen(enc, &t.v_hdr2, &this.p_ao, &t.bg_main, &t.bg_ao);
        }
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
        // ---- underwater medium: hdr2 -> hdr (skipped when above water with no breaking wave;
        // bloom and final then sample `hdr2` directly via `bg_br_hdr2` / `bg_f_hdr2`)
        if !plan.skip_medium {
            fullscreen(enc, &t.v_hdr, &this.p_medium, &t.bg_main, &t.bg_med);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "medium");
        }
        if plan.run_glass_underwater {
            copy_tex(enc, &t.hdr, &t.scene_c, iw, ih);
            // against what stood there before the sea's surface: a dome comes up through it;
            // `opaque_d` is read-only here (`p_glass` depth_write=false) and never read again.
            clear_glass(enc, &t, &t.v_opaque_d, &this.p_glass, &this.glass, true);
        }
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "glass");
        }
        // ---- bloom
        let sample_hdr2 = plan.skip_medium && !skip_ao;
        let (bg_br, bg_f) = if sample_hdr2 { (&t.bg_br_hdr2, &t.bg_f_hdr2) } else { (&t.bg_br, &t.bg_f) };
        fullscreen(enc, &t.v_b1, &this.p_bright, &t.bg_main, bg_br);
        fullscreen(enc, &t.v_b2, &this.p_blur_h, &t.bg_main, &t.bg_h);
        fullscreen(enc, &t.v_b1, &this.p_blur_v, &t.bg_main, &t.bg_v);
        if let Some(gt) = &this.gpu_timer {
            gt.mark(enc, "bloom");
        }
        // ---- Fernbank grade (AgX, CAS, aerial perspective, god rays, lens)
        fullscreen(enc, out_view, final_pipe, &t.bg_main, bg_f);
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
        self.inst_staging = inst_staging;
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

#[inline]
fn upload_deform_dirty(
    d: &mut foreplay_render::mst_ground_system::GroundDeformField,
    deform_buf: &wgpu::Buffer,
    queue: &wgpu::Queue,
) -> usize {
    let mut bytes_written = 0usize;
    if let Some((z0, z1)) = d.dirty_z_range() {
        let z0 = (z0 as usize).min(DEFORM_RES - 1);
        let z1 = (z1 as usize).min(DEFORM_RES - 1);
        if z0 <= z1 {
            let start = z0 * DEFORM_RES;
            let end = (z1 + 1) * DEFORM_RES;
            let slice = &d.cells()[start..end];
            let byte_offset = (start * std::mem::size_of::<[f32; 4]>()) as u64;
            let raw: &[u8] = bytemuck::cast_slice(slice);
            queue.write_buffer(deform_buf, byte_offset, raw);
            bytes_written = raw.len();
        }
    }
    d.clear_dirty();
    bytes_written
}

const GPU_CULL_WG: u32 = 64;
const GPU_CULL_ARG_STRIDE: u64 = 20; // 5 * u32 DrawIndexedIndirectArgs
const GPU_CULL_FLAG_SHADOW: u32 = 1 << 0;
const GPU_CULL_FLAG_FOLIAGE: u32 = 1 << 1;
const GPU_CULL_FLAG_HAS_UPPER: u32 = 1 << 2;
const GPU_CULL_FLAG_HAS_MAX_DIST: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCullParams {
    eye_inv_zoom_sq: [f32; 4],
    fwd_pad: [f32; 4],
    cone: [f32; 4],
    shadow_c_r: [f32; 4],
    near_info: [f32; 4],
    counts: [u32; 4],
    shadow_near: [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    foliage_lod: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSetMeta {
    step_dist_tier: [f32; 4],
    counts_flags: [u32; 4],
    out_offsets: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuCullKey {
    pos_rad: [f32; 4],
    cone: [f32; 4],
    meta: [u32; 4],
}

struct GpuCullSetRef {
    set_idx: usize,
    meta_idx: u32,
    vis_out_base: u32,
    shadow_out_base: u32,
    near_out_base: u32,
    casts_shadow: bool,
}

const GPU_CULL_WGSL: &str = r#"
struct Params {
    eye_inv_zoom_sq: vec4<f32>,
    fwd_pad: vec4<f32>,
    cone: vec4<f32>,
    shadow_c_r: vec4<f32>,
    near_info: vec4<f32>,
    counts: vec4<u32>,
    shadow_near: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    foliage_lod: vec4<f32>,
};

struct SetMeta {
    step_dist_tier: vec4<f32>,
    counts_flags: vec4<u32>,
    out_offsets: vec4<u32>,
};

struct CullKey {
    pos_rad: vec4<f32>,
    cone: vec4<f32>,
    info: vec4<u32>,
};

struct InstanceRawGpu {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    m3: vec4<f32>,
    n0: vec4<f32>,
    n1: vec4<f32>,
    n2: vec4<f32>,
    tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> set_meta: array<SetMeta>;
@group(0) @binding(2) var<storage, read> cull_keys: array<CullKey>;
@group(0) @binding(3) var<storage, read> static_raw: array<InstanceRawGpu>;
@group(0) @binding(4) var<storage, read_write> out_raw: array<InstanceRawGpu>;
@group(0) @binding(5) var<storage, read_write> indirect_args: array<atomic<u32>>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn gpu_sphere_in_cone_sq(dot_v: f32, dist_sq: f32, rad: f32, cos_half: f32, sin_half: f32) -> bool {
    let close = rad * 2.0 + 2.0;
    if (dist_sq < close * close) {
        return true;
    }
    if (cos_half >= 0.0) {
        let lhs = dot_v + sin_half * rad;
        return (lhs > 0.0) && (lhs * lhs > (cos_half * cos_half) * (dist_sq - rad * rad));
    }
    let dist = sqrt(dist_sq);
    let s = clamp(rad / dist, 0.0, 1.0);
    let c = sqrt(max(1.0 - s * s, 0.0));
    let cos_sum = cos_half * c - sin_half * s;
    let sin_sum = sin_half * c + cos_half * s;
    let max_cos = -0.99913515;
    let thr = select(cos_sum, max_cos, (sin_sum <= 0.0 && cos_sum < 0.0) || cos_sum <= max_cos);
    return (dot_v / dist) > thr;
}

@compute @workgroup_size(64)
fn cs_reset_args(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.counts.y) {
        return;
    }
    let idx_count = set_meta[s].counts_flags.x;
    for (var pass_i = 0u; pass_i < 3u; pass_i = pass_i + 1u) {
        let base = (s * 3u + pass_i) * 5u;
        atomicStore(&indirect_args[base + 0u], idx_count);
        atomicStore(&indirect_args[base + 1u], 0u);
        atomicStore(&indirect_args[base + 2u], 0u);
        atomicStore(&indirect_args[base + 3u], 0u);
        atomicStore(&indirect_args[base + 4u], 0u);
    }
}

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * params.counts.z * 64u + gid.x;
    if (i >= params.counts.x) {
        return;
    }
    let ck = cull_keys[i];
    let pos = ck.pos_rad.xyz;
    let rad = ck.pos_rad.w;
    let jitter_sq = bitcast<f32>(ck.info.x);
    let set_id = ck.info.y;

    // Guard NaN, ±Inf, zero, or negative bounds / jitter using IEEE-754 bitmasking
    // (immune to Metal MTLMathModeFast optimizing away `(x - x) == 0.0`).
    if (!is_finite_f32(rad) || !(rad > 0.0)
        || !is_finite_f32(jitter_sq) || !(jitter_sq >= 0.0)
        || !is_finite_f32(pos.x) || !is_finite_f32(pos.y) || !is_finite_f32(pos.z)) {
        return;
    }

    let eye = params.eye_inv_zoom_sq.xyz;
    let inv_zoom_sq = params.eye_inv_zoom_sq.w;
    let d = pos - eye;
    let dist_sq = dot(d, d);
    if (!is_finite_f32(dist_sq) || !(dist_sq >= 0.0)) {
        return;
    }

    let sm = set_meta[set_id];
    let flags = sm.counts_flags.w;
    let has_shadow = (flags & 1u) != 0u;
    let is_foliage = (flags & 2u) != 0u;
    let has_upper = (flags & 4u) != 0u;
    let has_max_d = (flags & 8u) != 0u;

    let step0_sq = sm.step_dist_tier.x * inv_zoom_sq;
    let step1_sq = sm.step_dist_tier.y * inv_zoom_sq;
    let shade_step0_sq = step0_sq * (1.0 / 9.0);
    let shade_step1_sq = step1_sq * (1.0 / 9.0);
    let far_sq = dist_sq * jitter_sq;
    let seen_step = (far_sq >= step0_sq) && (!has_upper || far_sq < step1_sq);
    let shade_step = (far_sq >= shade_step0_sq) && (!has_upper || far_sq < shade_step1_sq);
    if (!(seen_step || shade_step)) {
        return;
    }

    let max_d = sm.step_dist_tier.z + rad;
    let max_d_sq = max_d * max_d;
    let dist_ok = !has_max_d || dist_sq < max_d_sq;

    var in_view = false;
    if (seen_step) {
        if (is_foliage) {
            let fmax = min(params.foliage_lod.w, params.foliage_lod.z);
            var ok = dist_sq <= fmax * fmax;
            if (ok) {
                for (var p = 0u; p < 6u; p = p + 1u) {
                    let pl = params.frustum_planes[p];
                    if (pl.x * pos.x + pl.y * pos.y + pl.z * pos.z + pl.w < -rad) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                let l0 = params.foliage_lod.x;
                let l1 = params.foliage_lod.y;
                var tier = 2.0;
                if (dist_sq < l0 * l0) {
                    tier = 0.0;
                } else if (dist_sq < l1 * l1) {
                    tier = 1.0;
                }
                in_view = tier <= sm.step_dist_tier.w;
            }
        } else {
            in_view = dist_ok && gpu_sphere_in_cone_sq(dot(d, params.fwd_pad.xyz), dist_sq, rad, params.cone.x, params.cone.y);
        }
        // Optional normal-cone backface cull for main view (cutoff <= 0 disables).
        let cutoff = ck.cone.w;
        if (in_view && cutoff > 0.0) {
            let to_cam = eye - pos;
            let tc_len = length(to_cam);
            let sin_cutoff = sqrt(max(1.0 - cutoff * cutoff, 0.0));
            if (dot(to_cam, ck.cone.xyz) < -(sin_cutoff + 0.001) * tc_len - rad) {
                in_view = false;
            }
        }
    }

    let can_shadow = (params.near_info.w > 0.5) && has_shadow;
    let can_near = (params.near_info.z > 0.5) && has_shadow;
    let shadow_max = select(params.shadow_c_r.w, min(sm.step_dist_tier.z, params.shadow_c_r.w), has_max_d);
    let dx = pos.x - params.shadow_c_r.x;
    let dz = pos.z - params.shadow_c_r.y;
    let rr = params.shadow_c_r.z + rad;
    let in_shadow = shade_step && can_shadow && (dist_sq < shadow_max * shadow_max) && (dx * dx + dz * dz < rr * rr);

    var in_near = false;
    if (shade_step && can_near && dist_ok) {
        let qp = params.shadow_near * vec4<f32>(pos, 1.0);
        if (qp.w != 0.0) {
            let q = qp.xyz / qp.w;
            let m = 1.0 + rad / params.near_info.x;
            in_near = (abs(q.x) < m) && (abs(q.y) < m) && (q.z < 1.0 + rad / params.near_info.y);
        }
    }

    if (!(in_view || in_shadow || in_near)) {
        return;
    }

    let inst = static_raw[i];
    if (in_view) {
        let slot = atomicAdd(&indirect_args[(set_id * 3u + 0u) * 5u + 1u], 1u);
        out_raw[sm.out_offsets.x + slot] = inst;
    }
    if (in_shadow) {
        let slot = atomicAdd(&indirect_args[(set_id * 3u + 1u) * 5u + 1u], 1u);
        out_raw[sm.out_offsets.y + slot] = inst;
    }
    if (in_near) {
        let slot = atomicAdd(&indirect_args[(set_id * 3u + 2u) * 5u + 1u], 1u);
        out_raw[sm.out_offsets.z + slot] = inst;
    }
}
"#;

struct StaticGpuCull {
    params_buf: wgpu::Buffer,
    out_raw: wgpu::Buffer,
    indirect_args: wgpu::Buffer,
    bg: wgpu::BindGroup,
    reset_pipe: wgpu::ComputePipeline,
    cull_pipe: wgpu::ComputePipeline,
    sets: Vec<GpuCullSetRef>,
    total_instances: u32,
    set_count: u32,
    wg_x: u32,
    wg_y: u32,
}

impl StaticGpuCull {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, sets: &[GpuSet]) -> Option<Self> {
        Self::new_with_cones(device, queue, sets, &[])
    }

    fn new_with_cones(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sets: &[GpuSet],
        per_set_cones: &[[f32; 4]],
    ) -> Option<Self> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 5 {
            crate::load_log::note(&format!(
                "[gpu_cull] disabled: needs 5 storage buffers per stage, device has {}",
                limits.max_storage_buffers_per_shader_stage
            ));
            return None;
        }
        let max_bind = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let max_wg = limits.max_compute_workgroups_per_dimension.max(1);

        let mut meta_vec: Vec<GpuSetMeta> = Vec::new();
        let mut keys_vec: Vec<GpuCullKey> = Vec::new();
        let mut raw_vec: Vec<InstanceRaw> = Vec::new();
        let mut refs: Vec<GpuCullSetRef> = Vec::new();
        let mut out_cursor = 0u32;

        for (set_idx, s) in sets.iter().enumerate() {
            if s.static_raw.is_empty() || s.mesh.count == 0 {
                continue;
            }
            let n = s.static_raw.len() as u32;
            let meta_idx = meta_vec.len() as u32;
            let inst_start = keys_vec.len() as u32;
            let vis_out_base = out_cursor;
            out_cursor = out_cursor.checked_add(n)?;
            let shadow_out_base = if s.casts_shadow {
                let b = out_cursor;
                out_cursor = out_cursor.checked_add(n)?;
                b
            } else {
                0
            };
            let near_out_base = if s.casts_shadow {
                let b = out_cursor;
                out_cursor = out_cursor.checked_add(n)?;
                b
            } else {
                0
            };
            let mut flags = 0u32;
            if s.casts_shadow {
                flags |= GPU_CULL_FLAG_SHADOW;
            }
            let max_tier = match &s.foliage {
                Some((_, tier)) => {
                    flags |= GPU_CULL_FLAG_FOLIAGE;
                    *tier as f32
                }
                None => -1.0,
            };
            if s.step[1].is_finite() {
                flags |= GPU_CULL_FLAG_HAS_UPPER;
            }
            if s.max_dist.is_finite() {
                flags |= GPU_CULL_FLAG_HAS_MAX_DIST;
            }
            let cone = per_set_cones.get(set_idx).copied().unwrap_or([0.0, 1.0, 0.0, -1.0]);
            meta_vec.push(GpuSetMeta {
                step_dist_tier: [
                    s.step[0] * s.step[0],
                    if s.step[1].is_finite() { s.step[1] * s.step[1] } else { 0.0 },
                    if s.max_dist.is_finite() { s.max_dist } else { 0.0 },
                    max_tier,
                ],
                counts_flags: [s.mesh.count, inst_start, n, flags],
                out_offsets: [vis_out_base, shadow_out_base, near_out_base, 0],
            });
            for (&ck, &raw) in s.cull.iter().zip(s.static_raw.iter()) {
                keys_vec.push(GpuCullKey {
                    pos_rad: [ck.pos.x, ck.pos.y, ck.pos.z, ck.rad],
                    cone,
                    meta: [ck.jitter_sq.to_bits(), meta_idx, 0, 0],
                });
                raw_vec.push(raw);
            }
            refs.push(GpuCullSetRef {
                set_idx,
                meta_idx,
                vis_out_base,
                shadow_out_base,
                near_out_base,
                casts_shadow: s.casts_shadow,
            });
        }

        if keys_vec.is_empty() || meta_vec.is_empty() {
            return None;
        }
        let raw_bytes = (raw_vec.len() as u64) * (std::mem::size_of::<InstanceRaw>() as u64);
        let out_bytes = (out_cursor as u64) * (std::mem::size_of::<InstanceRaw>() as u64);
        let keys_bytes = (keys_vec.len() as u64) * (std::mem::size_of::<GpuCullKey>() as u64);
        let meta_bytes = (meta_vec.len() as u64) * (std::mem::size_of::<GpuSetMeta>() as u64);
        let args_bytes = (meta_vec.len() as u64) * 3 * GPU_CULL_ARG_STRIDE;
        if raw_bytes.max(out_bytes).max(keys_bytes).max(meta_bytes).max(args_bytes) > max_bind {
            crate::load_log::note(&format!(
                "[gpu_cull] disabled: buffer size {} exceeds max_storage_buffer_binding_size {}",
                raw_bytes.max(out_bytes).max(keys_bytes),
                max_bind
            ));
            return None;
        }

        let total_instances = keys_vec.len() as u32;
        let total_wg = total_instances.div_ceil(GPU_CULL_WG);
        let wg_x = total_wg.min(max_wg);
        let wg_y = total_wg.div_ceil(wg_x);
        if wg_y > max_wg {
            return None;
        }

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu cull params"),
            size: std::mem::size_of::<GpuCullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let meta_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu cull set meta"),
            contents: bytemuck::cast_slice(&meta_vec),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let keys_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu cull keys"),
            contents: bytemuck::cast_slice(&keys_vec),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let raw_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu cull static raw"),
            contents: bytemuck::cast_slice(&raw_vec),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_raw = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu cull out raw"),
            size: out_bytes.max(128),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu cull indirect args"),
            size: args_bytes.max(GPU_CULL_ARG_STRIDE),
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let _ = queue;

        let bgl_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu cull bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu cull"),
            source: wgpu::ShaderSource::Wgsl(GPU_CULL_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu cull pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let reset_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu cull reset"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_reset_args"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cull_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu cull main"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("cs_cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu cull bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: meta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: keys_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: raw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: indirect_args.as_entire_binding() },
            ],
        });

        Some(Self {
            params_buf,
            out_raw,
            indirect_args,
            bg,
            reset_pipe,
            cull_pipe,
            sets: refs,
            total_instances,
            set_count: meta_vec.len() as u32,
            wg_x,
            wg_y,
        })
    }

    fn encode_dispatch(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, params: &GpuCullParams) {
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(params));
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("static gpu cull"),
            timestamp_writes: None,
        });
        cp.set_bind_group(0, &self.bg, &[]);
        cp.set_pipeline(&self.reset_pipe);
        cp.dispatch_workgroups(self.set_count.div_ceil(GPU_CULL_WG), 1, 1);
        cp.set_pipeline(&self.cull_pipe);
        cp.dispatch_workgroups(self.wg_x, self.wg_y, 1);
    }

    fn draw_sets(
        &self,
        rp: &mut wgpu::RenderPass,
        sets: &[GpuSet],
        pass_slot: u32,
        mut filter: impl FnMut(&GpuMesh) -> bool,
        require_shadow: bool,
    ) {
        let stride = std::mem::size_of::<InstanceRaw>() as u64;
        for r in &self.sets {
            if require_shadow && !r.casts_shadow {
                continue;
            }
            let m = &sets[r.set_idx].mesh;
            if m.count == 0 || !filter(m) {
                continue;
            }
            let out_base = match pass_slot {
                0 => r.vis_out_base,
                1 => r.shadow_out_base,
                _ => r.near_out_base,
            };
            let arg_offset = u64::from(r.meta_idx * 3 + pass_slot) * GPU_CULL_ARG_STRIDE;
            rp.set_vertex_buffer(0, m.vb.slice(..));
            rp.set_vertex_buffer(1, self.out_raw.slice(u64::from(out_base) * stride..));
            rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed_indirect(&self.indirect_args, arg_offset);
        }
    }
}

/// Static geometry split into the engine's meshlets (`foreplay_render::meshlet`,
/// <= 64 vertices / 124 triangles, bounding sphere + normal cone), grouped
/// into runs of consecutive meshlets (the ordered builder keeps the index
/// buffer order, so every cluster is one contiguous index range). Each view
/// culls the clusters zero-alloc and merges surviving neighbours into one draw.
struct StaticClusters {
    bounds: Vec<foreplay_render::meshlet::Meshlet>,
    ranges: Vec<(u32, u32)>,
    enabled: bool,
}

#[inline]
fn cluster_in_frustum(planes: &[foreplay_render::pipeline::Plane; 6], center: Vec3, radius: f32) -> bool {
    let neg_r = -radius;
    planes[0].distance_to(center) >= neg_r
        && planes[1].distance_to(center) >= neg_r
        && planes[2].distance_to(center) >= neg_r
        && planes[3].distance_to(center) >= neg_r
        && planes[4].distance_to(center) >= neg_r
        && planes[5].distance_to(center) >= neg_r
}

#[inline]
fn cluster_cone_backfacing(eye: Vec3, center: Vec3, radius: f32, axis: Vec3, cutoff: f32) -> bool {
    if cutoff <= 0.0 {
        return false;
    }
    let to_cam = eye - center;
    let sin_cutoff = (1.0 - cutoff * cutoff).max(0.0).sqrt();
    to_cam.dot(axis) < -(sin_cutoff + 0.001) * to_cam.length() - radius
}

impl StaticClusters {
    /// Perspective frustum + normal-cone backface culling with zero heap allocations.
    fn draw(&self, rp: &mut wgpu::RenderPass, m: &GpuMesh, inst: &wgpu::Buffer, vp: &Mat4, eye: Vec3) {
        self.draw_culled(rp, m, inst, vp, Some(eye));
    }

    /// 6-plane frustum-only culling (for orthographic shadow cascades — never applies camera
    /// backface cones, preserving every shadow caster inside the light frustum with 0 pixel diffs).
    fn draw_frustum_only(&self, rp: &mut wgpu::RenderPass, m: &GpuMesh, inst: &wgpu::Buffer, light_vp: &Mat4) {
        self.draw_culled(rp, m, inst, light_vp, None);
    }

    fn draw_culled(&self, rp: &mut wgpu::RenderPass, m: &GpuMesh, inst: &wgpu::Buffer, vp: &Mat4, eye_for_cones: Option<Vec3>) {
        if !self.enabled || self.bounds.is_empty() {
            draw(rp, m, inst, 1);
            return;
        }
        let frustum = foreplay_render::pipeline::Frustum::from_view_projection(vp);
        let mut bound = false;
        let mut run: Option<(u32, u32)> = None;
        let mut drawn = 0u64;
        for (b, &(f, n)) in self.bounds.iter().zip(&self.ranges) {
            if !cluster_in_frustum(&frustum.planes, b.center, b.radius) {
                continue;
            }
            if let Some(eye) = eye_for_cones
                && cluster_cone_backfacing(eye, b.center, b.radius, b.axis, b.cutoff)
            {
                continue;
            }
            if !bound {
                rp.set_vertex_buffer(0, m.vb.slice(..));
                rp.set_vertex_buffer(1, inst.slice(..));
                rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
                bound = true;
            }
            run = match run {
                Some((a, prev_end)) if prev_end == f => Some((a, f + n)),
                Some((a, prev_end)) => {
                    rp.draw_indexed(a..prev_end, 0, 0..1);
                    drawn += u64::from(prev_end - a);
                    Some((f, f + n))
                }
                None => Some((f, f + n)),
            };
        }
        if let Some((a, prev_end)) = run {
            rp.draw_indexed(a..prev_end, 0, 0..1);
            drawn += u64::from(prev_end - a);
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

/// Conservative world-space AABBs for `fs_glass` parts (`GLASS_PART`: 1 under, 2 over, 0 all).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct GlassBounds {
    under: Option<(Vec3, Vec3)>,
    over: Option<(Vec3, Vec3)>,
    all: Option<(Vec3, Vec3)>,
}

impl GlassBounds {
    fn from_mesh(m: &Mesh) -> Self {
        let mut out = Self::default();
        let extend = |slot: &mut Option<(Vec3, Vec3)>, p: Vec3| {
            *slot = Some(match *slot {
                Some((lo, hi)) => (lo.min(p), hi.max(p)),
                None => (p, p),
            });
        };
        for tri in m.indices.chunks_exact(3) {
            let vs = [m.vertices[tri[0] as usize], m.vertices[tri[1] as usize], m.vertices[tri[2] as usize]];
            // Matches `water.wgsl::fs_glass`:
            // GLASS_PART == 1.0 discards `(p.y > 0.0 && aux < 1.5)` -> survives if any vertex has `y <= 0.0 || aux >= 1.5`.
            // GLASS_PART == 2.0 discards `(p.y <= 0.0 || aux > 1.5)` -> survives if any vertex has `y > 0.0` AND any vertex has `aux <= 1.5`.
            let has_under = vs.iter().any(|v| v.pos[1] <= 0.0 || v.aux >= 1.5);
            let has_over = vs.iter().any(|v| v.pos[1] > 0.0) && vs.iter().any(|v| v.aux <= 1.5);
            for v in vs {
                let p = Vec3::from_array(v.pos);
                extend(&mut out.all, p);
                if has_under {
                    extend(&mut out.under, p);
                }
                if has_over {
                    extend(&mut out.over, p);
                }
            }
        }
        out
    }
}

/// Conservative AABB visibility test against an infinite reverse-Z perspective `vp` matrix.
/// Returns `false` only when all 8 corners lie strictly outside one of the 5 clip half-spaces.
fn aabb_in_rev_z_frustum(vp: &Mat4, (lo, hi): (Vec3, Vec3)) -> bool {
    if !lo.is_finite() || !hi.is_finite() {
        return true;
    }
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    // Clip constraints for infinite reverse-Z (wgpu NDC x,y in [-1,1], z in [0,1] with near at z=1):
    // left: w + x >= 0, right: w - x >= 0, bottom: w + y >= 0, top: w - y >= 0, near: w - z >= 0.
    let planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2];
    for pl in planes {
        let px = if pl.x >= 0.0 { hi.x } else { lo.x };
        let py = if pl.y >= 0.0 { hi.y } else { lo.y };
        let pz = if pl.z >= 0.0 { hi.z } else { lo.z };
        if pl.x * px + pl.y * py + pl.z * pz + pl.w < 0.0 {
            return false;
        }
    }
    true
}

/// Per-frame TBDR pass-merge and copy-trim schedule (Day 4, #1055).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TbdrPlan {
    merge_ground_and_sky: bool,
    copy_opaque_d: bool,
    run_transparent: bool,
    copy_scene_c_before_transparent: bool,
    run_water: bool,
    copy_scene_c_before_water: bool,
    run_glass_over: bool,
    copy_scene_c_before_glass_over: bool,
    copy_scene_c_before_falls: bool,
    skip_medium: bool,
    run_glass_underwater: bool,
}

impl TbdrPlan {
    #[allow(clippy::too_many_arguments)]
    fn build(
        shade_hidden: bool,
        eye_y: f32,
        wave_over: f32,
        glass_under_visible: bool,
        glass_over_visible: bool,
        glass_all_visible: bool,
        has_tex_blend: bool,
        has_water: bool,
        has_falls: bool,
    ) -> Self {
        let under = eye_y <= 0.2;
        let glass_under = !under && glass_under_visible;
        let glass_over = !under && glass_over_visible;
        let glass_underwater = under && glass_all_visible;
        let run_transparent = glass_under || has_tex_blend;

        let mut scene_c_dirty = true;
        let copy_scene_c_before_transparent = glass_under && scene_c_dirty;
        if copy_scene_c_before_transparent {
            scene_c_dirty = false;
        }
        if run_transparent {
            scene_c_dirty = true;
        }
        let copy_scene_c_before_water = has_water && scene_c_dirty;
        if copy_scene_c_before_water {
            scene_c_dirty = false;
        }
        if has_water {
            scene_c_dirty = true;
        }
        let copy_scene_c_before_glass_over = glass_over && scene_c_dirty;
        if copy_scene_c_before_glass_over {
            scene_c_dirty = false;
        }
        if glass_over {
            scene_c_dirty = true;
        }
        let copy_scene_c_before_falls = has_falls && scene_c_dirty;

        // Exact pass-through predicate from `shaders/post.wgsl::fs_medium`:
        // `if (g.dome1.w > 0.0) { ... }` then `if (ro.y > 0.2) { return vec4f(col, 1.0); }`.
        let skip_medium = eye_y > 0.2 && wave_over.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater);

        Self {
            merge_ground_and_sky: !shade_hidden,
            copy_opaque_d: glass_underwater,
            run_transparent,
            copy_scene_c_before_transparent,
            run_water: has_water,
            copy_scene_c_before_water,
            run_glass_over: glass_over,
            copy_scene_c_before_glass_over,
            copy_scene_c_before_falls,
            skip_medium,
            run_glass_underwater: glass_underwater,
        }
    }

    #[inline]
    fn skip_ao(&self, ao_off: bool, has_tryst_falls: bool) -> bool {
        ao_off && self.skip_medium && !has_tryst_falls
    }

    #[cfg(test)]
    fn render_passes(&self) -> u32 {
        // terrain_depth + opaque + (ground_and_sky if unmerged) + transparent + water
        // + glass_over + ao + medium + glass_underwater + bright + blur_h + blur_v + final
        7 + u32::from(!self.merge_ground_and_sky)
            + u32::from(self.run_transparent)
            + u32::from(self.run_water)
            + u32::from(self.run_glass_over)
            + u32::from(!self.skip_medium)
            + u32::from(self.run_glass_underwater)
    }

    #[cfg(test)]
    fn baseline_render_passes() -> u32 {
        // terrain_depth + ground_and_sky + opaque + transparent + water + (glass_over|glass_underwater)
        // + ao + medium + bright + blur_h + blur_v + final = 12
        12
    }

    #[cfg(test)]
    fn copy_count(&self) -> u32 {
        1 + u32::from(self.copy_opaque_d)
            + u32::from(self.copy_scene_c_before_transparent)
            + u32::from(self.copy_scene_c_before_water)
            + u32::from(self.copy_scene_c_before_glass_over)
            + u32::from(self.copy_scene_c_before_falls)
            + u32::from(self.run_glass_underwater)
    }

    #[cfg(test)]
    fn baseline_copy_count(eye_y: f32, has_falls: bool) -> u32 {
        let under = eye_y <= 0.2;
        4 + u32::from(!under) + if has_falls { 2 } else { 0 } + if under { 2 } else { 0 }
    }
}

/// Clear glass over the picture so far, which `scene_c` holds a copy of.
fn clear_glass(enc: &mut wgpu::CommandEncoder, t: &Targets, depth: &wgpu::TextureView, p: &wgpu::RenderPipeline, glass: &GpuMesh, discard_depth: bool) {
    let store = if discard_depth { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store };
    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("clear glass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &t.v_hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store }), stencil_ops: None }),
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


/// Flat `MipMajor` mip chain of an imported RGBA8 texture (2x2 box filter; sRGB albedo in linear).
/// Allocates once for the entire chain with zero intermediate `RgbaImage` clones.
fn tex_mips_flat(img: &image::RgbaImage, srgb: bool) -> (Vec<u8>, u32) {
    let (w0, h0) = img.dimensions();
    if w0 == 0 || h0 == 0 {
        return (Vec::new(), 1);
    }
    let mut levels = Vec::with_capacity(16);
    let mut total_bytes = 0usize;
    let (mut cw, mut ch) = (w0 as usize, h0 as usize);
    loop {
        levels.push((total_bytes, cw, ch));
        total_bytes += cw * ch * 4;
        if cw <= 1 && ch <= 1 {
            break;
        }
        cw = (cw / 2).max(1);
        ch = (ch / 2).max(1);
    }
    let mut bytes = Vec::with_capacity(total_bytes);
    bytes.extend_from_slice(img.as_raw());
    bytes.resize(total_bytes, 0);
    let tab = LinearSrgbTables::get();
    let decode = if srgb { &tab.decode_srgb } else { &tab.decode_unorm };
    for lvl in 1..levels.len() {
        let (prev_off, pw, ph) = levels[lvl - 1];
        let (cur_off, nw, nh) = levels[lvl];
        let (left, right) = bytes.split_at_mut(cur_off);
        let prev = &left[prev_off..prev_off + pw * ph * 4];
        let next = &mut right[..nw * nh * 4];
        let pw4 = pw * 4;
        let nw4 = nw * 4;
        let y_max = ph - 1;
        let x_max = pw - 1;
        for y in 0..nh {
            let r0 = &prev[(y * 2).min(y_max) * pw4..];
            let r1 = &prev[(y * 2 + 1).min(y_max) * pw4..];
            let dst_row = &mut next[y * nw4..(y + 1) * nw4];
            for x in 0..nw {
                let x0 = (x * 2).min(x_max) * 4;
                let x1 = (x * 2 + 1).min(x_max) * 4;
                let p00 = &r0[x0..x0 + 4];
                let p10 = &r0[x1..x1 + 4];
                let p01 = &r1[x0..x0 + 4];
                let p11 = &r1[x1..x1 + 4];
                let a0 = decode[p00[0] as usize] + decode[p10[0] as usize] + decode[p01[0] as usize] + decode[p11[0] as usize];
                let a1 = decode[p00[1] as usize] + decode[p10[1] as usize] + decode[p01[1] as usize] + decode[p11[1] as usize];
                let a2 = decode[p00[2] as usize] + decode[p10[2] as usize] + decode[p01[2] as usize] + decode[p11[2] as usize];
                let a3 = tab.decode_unorm[p00[3] as usize]
                    + tab.decode_unorm[p10[3] as usize]
                    + tab.decode_unorm[p01[3] as usize]
                    + tab.decode_unorm[p11[3] as usize];
                let dst = &mut dst_row[x * 4..x * 4 + 4];
                if srgb {
                    dst[0] = tab.encode_round(a0 / 4.0);
                    dst[1] = tab.encode_round(a1 / 4.0);
                    dst[2] = tab.encode_round(a2 / 4.0);
                } else {
                    dst[0] = ((a0 / 4.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    dst[1] = ((a1 / 4.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    dst[2] = ((a2 / 4.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                }
                dst[3] = ((a3 / 4.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    (bytes, levels.len() as u32)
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
    fn lamp_scan_includes_original_geometry_and_instanced_emissives() {
        let mut mesh = quad(0., Vec3::Y, 0.);
        for v in &mut mesh.vertices {
            v.mat = mat::EMISSIVE;
            v.color = [2.0; 4];
        }
        let set = crate::mesh::InstancedSet {
            mesh: mesh.clone(),
            instances: vec![Instance::new(Vec3::new(8., 1., 0.), 0., 2.)],
            far: vec![(5., Mesh::new())],
            ..Default::default()
        };
        let lamps = alive_lamp_lights(&mesh, &[set]);
        assert_eq!(lamps, [[0.5, 0., 0.5, 0.5], [9., 1., 1., 0.5]]);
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

    fn readback_gpu_bytes(device: &wgpu::Device, queue: &wgpu::Queue, buf: &wgpu::Buffer, len: usize) -> Vec<u8> {
        let aligned = ((len + 3) & !3).max(4);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test readback"),
            size: aligned as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, aligned as u64);
        let idx = queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None });
        rx.recv().expect("recv").expect("map");
        let data = staging.slice(..).get_mapped_range().expect("range");
        let out = data[..len].to_vec();
        drop(data);
        staging.unmap();
        out
    }

    #[test]
    fn deform_dirty_z_partial_upload_bit_exact_and_fast() {
        let (device, queue) = headless_test_device();
        let bytes_full = DEFORM_RES * DEFORM_RES * std::mem::size_of::<[f32; 4]>();
        let buf_partial = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deform partial"),
            size: bytes_full as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let buf_full = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deform full"),
            size: bytes_full as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut field = foreplay_render::mst_ground_system::GroundDeformField::new(
            &device,
            &queue,
            [-DEFORM_SIZE * 0.5, -DEFORM_SIZE * 0.5],
            [DEFORM_SIZE, DEFORM_SIZE],
        );
        // Seed both buffers identically.
        queue.write_buffer(&buf_partial, 0, bytemuck::cast_slice(field.cells()));
        queue.write_buffer(&buf_full, 0, bytemuck::cast_slice(field.cells()));

        // 1) Idle frame: 0 bytes written, bit-exact.
        let idle_bytes = upload_deform_dirty(&mut field, &buf_partial, &queue);
        assert_eq!(idle_bytes, 0);
        assert_eq!(readback_gpu_bytes(&device, &queue, &buf_partial, bytes_full), readback_gpu_bytes(&device, &queue, &buf_full, bytes_full));

        // 2) Single-row-band footprint stamp.
        let _ = field.stamp_footprint(0.0, 0.0, 0.30, 0.12, [1.5, 0.0], true);
        let single_bytes = upload_deform_dirty(&mut field, &buf_partial, &queue);
        assert!(single_bytes > 0 && single_bytes < bytes_full / 4, "single stamp should upload a small Z band: {single_bytes} B");
        queue.write_buffer(&buf_full, 0, bytemuck::cast_slice(field.cells()));
        assert_eq!(
            readback_gpu_bytes(&device, &queue, &buf_partial, bytes_full),
            readback_gpu_bytes(&device, &queue, &buf_full, bytes_full),
            "single-row dirty-Z upload must be bit-exact vs full grid"
        );

        // 3) Multi-row footprints across distant Z bands + recovery step.
        let _ = field.stamp_footprint(-6.0, -7.5, 0.45, 0.14, [0.5, 1.0], false);
        let _ = field.stamp_footprint(5.5, 6.0, 0.45, 0.14, [-0.5, -1.0], true);
        field.step_recovery(1.0 / 60.0, 0.0, 0.0);
        let multi_bytes = upload_deform_dirty(&mut field, &buf_partial, &queue);
        assert!(multi_bytes > single_bytes && multi_bytes <= bytes_full);
        queue.write_buffer(&buf_full, 0, bytemuck::cast_slice(field.cells()));
        assert_eq!(
            readback_gpu_bytes(&device, &queue, &buf_partial, bytes_full),
            readback_gpu_bytes(&device, &queue, &buf_full, bytes_full),
            "multi-row dirty-Z upload must be bit-exact vs full grid"
        );

        // 4) Recenter frame: full band dirty, bit-exact.
        assert!(field.recenter_if_needed([6.0, 0.0], DEFORM_SNAP));
        let recenter_bytes = upload_deform_dirty(&mut field, &buf_partial, &queue);
        assert_eq!(recenter_bytes, bytes_full);
        queue.write_buffer(&buf_full, 0, bytemuck::cast_slice(field.cells()));
        assert_eq!(
            readback_gpu_bytes(&device, &queue, &buf_partial, bytes_full),
            readback_gpu_bytes(&device, &queue, &buf_full, bytes_full),
            "recenter upload must be bit-exact vs full grid"
        );

        // Compare against legacy 65,536-iteration sample_cpu loop (speedup + max half-texel delta).
        let _ = field.stamp_footprint(6.0, 0.0, 0.35, 0.10, [1.0, 0.0], true);
        let (o, sz) = (field.origin_xz(), field.size_xz());
        let mut legacy = Vec::with_capacity(DEFORM_RES * DEFORM_RES);
        let t_leg = std::time::Instant::now();
        for _ in 0..20 {
            legacy.clear();
            for j in 0..DEFORM_RES {
                let z = o[1] + (j as f32 + 0.5) / DEFORM_RES as f32 * sz[1];
                for i in 0..DEFORM_RES {
                    let x = o[0] + (i as f32 + 0.5) / DEFORM_RES as f32 * sz[0];
                    legacy.push(field.sample_cpu(x, z));
                }
            }
            std::hint::black_box(legacy[0]);
        }
        let legacy_us = t_leg.elapsed().as_secs_f64() * 1e6 / 20.0;

        let t_new = std::time::Instant::now();
        for _ in 0..200 {
            let _ = field.stamp_footprint(6.0, 0.0, 0.30, 0.01, [0.0, 0.0], true);
            let _ = upload_deform_dirty(&mut field, &buf_partial, &queue);
        }
        let new_us = t_new.elapsed().as_secs_f64() * 1e6 / 200.0;
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let speedup = legacy_us / new_us.max(0.01);
        let mut max_delta = 0.0_f32;
        for (a, b) in legacy.iter().zip(field.cells().iter()) {
            for ch in 0..4 {
                max_delta = max_delta.max((a[ch] - b[ch]).abs());
            }
        }
        println!(
            "[G7 deform_upload] single={single_bytes} B multi={multi_bytes} B idle={idle_bytes} B write_texture=0 | legacy={legacy_us:.1} us new={new_us:.1} us speedup={speedup:.1}x | legacy_sample_cpu_half_texel_max_delta={max_delta:.4}"
        );
        #[cfg(not(debug_assertions))]
        assert!(speedup >= 10.0, "deform upload speedup {speedup:.2}x < 10x");
    }

    #[test]
    fn mover_pack_into_zero_copy_parity_and_bench() {
        let make_person = |seed: f32| {
            let verts = (0..12_000u32)
                .map(|k| {
                    let a = seed + k as f32 * 0.017;
                    Vertex {
                        pos: [a.cos(), a.sin(), k as f32 * 0.001],
                        normal: [a.sin(), a.cos(), 0.25],
                        uv: [0.1, 0.2],
                        color: [0.5; 4],
                        mat: 3,
                        aux: 0.0,
                        wind: 0.0,
                        ao: 1.0,
                    }
                })
                .collect();
            let indices = (0..12_000u32).collect();
            Arc::new(Mesh { vertices: verts, indices })
        };
        let (device, queue) = headless_test_device();
        let meshes: Vec<Arc<Mesh>> = (0..16).map(|i| make_person(i as f32 * 0.37)).collect();
        let looks: Vec<u64> = meshes.iter().map(|m| crate::gpu_move::look_of(m)).collect();
        let total_verts: usize = meshes.iter().map(|m| m.vertices.len()).sum();
        let total_bytes = total_verts * 16;

        let mut mover = crate::gpu_move::Mover::new(&device);
        // Warm looks into cache (KNOWN_FROM = 2).
        for _ in 0..2 {
            mover.begin();
            for (l, m) in looks.iter().zip(&meshes) {
                let _ = mover.add(&device, *l, m, 1.0, 0.0);
            }
        }
        let legacy_bytes = mover.pack(&meshes).to_vec();
        assert_eq!(legacy_bytes.len(), total_bytes);

        // Aligned pack_into parity.
        let mut aligned_dst = vec![0u8; total_bytes];
        let written = mover.pack_into(&meshes, &mut aligned_dst);
        assert_eq!(written, total_bytes);
        assert_eq!(aligned_dst, legacy_bytes, "pack_into (aligned) must match pack() bit-for-bit");

        // Unaligned pack_into parity.
        let mut unaligned_buf = vec![0u8; total_bytes + 1];
        let written_u = mover.pack_into(&meshes, &mut unaligned_buf[1..]);
        assert_eq!(written_u, total_bytes);
        assert_eq!(&unaligned_buf[1..], legacy_bytes.as_slice(), "pack_into (unaligned) must match pack() bit-for-bit");

        // WriteOnly mapped staging parity (via real mapped wgpu buffer).
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pack_into write_only test"),
            size: total_bytes as u64,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        let mut view = staging_buf.get_mapped_range_mut(0..total_bytes as u64).expect("mapped");
        let written_wo = mover.pack_into_write_only(&meshes, view.slice(..));
        drop(view);
        staging_buf.unmap();
        assert_eq!(written_wo, total_bytes);
        let got_wo = readback_gpu_bytes(&device, &queue, &staging_buf, total_bytes);
        assert_eq!(got_wo, legacy_bytes, "pack_into_write_only must match pack() bit-for-bit");

        // Interleaved microbenchmark (eliminates CPU-contention skew):
        // legacy (alloc/zero-fill + pack + memcpy into staging) vs direct pack_into.
        const RUNS: usize = 25;
        let mut staging_dst = vec![0u8; total_bytes];
        staging_dst.fill(1);
        let mut legacy_moved = vec![[0u32; 4]; total_verts];
        let mut leg_samples = Vec::with_capacity(RUNS);
        let mut new_samples = Vec::with_capacity(RUNS);
        // Warmup.
        for _ in 0..4 {
            let w = mover.pack_into(&meshes, &mut staging_dst);
            std::hint::black_box((w, &staging_dst));
        }
        for _ in 0..RUNS {
            let t_leg = std::time::Instant::now();
            let mut moved_tmp = vec![[0u32; 4]; total_verts]; // simulates resize zero-fill
            let _ = mover.pack_into(&meshes, bytemuck::cast_slice_mut(&mut moved_tmp));
            staging_dst.copy_from_slice(bytemuck::cast_slice(&moved_tmp));
            legacy_moved[0] = moved_tmp[0];
            std::hint::black_box(&staging_dst);
            leg_samples.push(t_leg.elapsed().as_secs_f64() * 1e6);

            let t_new = std::time::Instant::now();
            let w = mover.pack_into(&meshes, &mut staging_dst);
            std::hint::black_box((w, &staging_dst));
            new_samples.push(t_new.elapsed().as_secs_f64() * 1e6);
        }
        leg_samples.sort_by(f64::total_cmp);
        new_samples.sort_by(f64::total_cmp);
        let leg_us = leg_samples[RUNS / 2];
        let new_us = new_samples[RUNS / 2];
        let speedup = leg_us / new_us.max(0.01);
        println!(
            "[Cut3 pack_into] verts={total_verts} bytes={total_bytes} | legacy(alloc+pack+copy)={leg_us:.1} us | pack_into={new_us:.1} us | warm_interleaved_speedup={speedup:.2}x | avoided_alloc_copy_bytes={total_bytes} | diff_bytes=0"
        );
        #[cfg(not(debug_assertions))]
        assert!(new_us < leg_us, "pack_into ({new_us:.1} us) must be strictly faster than legacy ({leg_us:.1} us)");
    }

    #[test]
    fn gpu_cull_metal_parity_and_100k_bench() {
        let (device, queue) = headless_test_device();
        let mesh_quad = upload_mesh(&device, &quad(-0.5, Vec3::Y, 0.0), "cull quad");
        let make_set = |name: &str, instances: Vec<Instance>, max_dist: f32, casts_shadow: bool, foliage: bool| -> GpuSet {
            let radius = 0.8_f32;
            let shared = SharedSetData::build(&instances, radius, true, foliage);
            let f_data = foliage.then(|| {
                let fi = shared
                    .order
                    .iter()
                    .map(|&k| {
                        let i = &instances[k];
                        foreplay_render::gpu_foliage_cull::GpuFoliageInstance::new(i.pos.to_array(), 1.0, radius * i.scale.max_element(), i.yaw, k as u32)
                    })
                    .collect();
                (fi, 2usize)
            });
            GpuSet {
                name: name.into(),
                mesh: upload_mesh(&device, &quad(-0.5, Vec3::Y, 0.0), name),
                instances: Vec::new(),
                cull: shared.cull,
                static_raw: shared.static_raw,
                hoods: shared.hoods,
                radius,
                max_dist,
                casts_shadow,
                step: [0.0, f32::MAX],
                foliage: f_data,
                float: None,
                swim: Vec::new(),
            }
        };

        // Build 100,000 instances across edge cases: empty set (0), >65535 (2D dispatch), foliage, NaN/zero bounds.
        let mut s_70k = test_instances(70_000);
        for inst in &mut s_70k {
            inst.pos.z -= 45.0; // bias in front of camera
            inst.scale = Vec3::splat(1.2);
        }
        let mut s_fol = test_instances(10_000);
        for inst in &mut s_fol {
            inst.pos.z -= 60.0;
            inst.scale = Vec3::splat(1.0);
        }
        let mut s_bad = test_instances(20_000);
        for (k, inst) in s_bad.iter_mut().enumerate() {
            if k % 3 == 0 {
                inst.pos.x = f32::NAN;
            } else if k % 3 == 1 {
                inst.scale = Vec3::ZERO;
            } else {
                inst.pos.z -= 30.0;
            }
        }
        let sets = vec![
            make_set("empty", Vec::new(), 260.0, true, false),
            make_set("big_70k", s_70k, 260.0, true, false),
            make_set("foliage_10k", s_fol, 500.0, false, true),
            make_set("nan_zero_20k", s_bad, 260.0, true, false),
        ];
        let _ = mesh_quad;
        let gc = StaticGpuCull::new(&device, &queue, &sets).expect("StaticGpuCull must initialize on Metal");
        assert!(gc.wg_y >= 1 && gc.total_instances == 100_000);

        let eye = Vec3::new(0.0, 20.0, 35.0);
        let target = Vec3::new(0.0, 0.0, -40.0);
        let aspect = 1.0_f32;
        let fov_deg = 60.0_f32;
        let viewm = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(fov_deg.to_radians(), aspect, NEAR);
        let vp = proj * viewm;
        let frustum_vp = Mat4::perspective_rh(fov_deg.to_radians(), aspect, NEAR, 60_000.0) * viewm;
        let frustum = foreplay_render::pipeline::Frustum::from_view_projection(&frustum_vp);
        let fwd = (target - eye).normalize();
        let zoom = (fov_deg.to_radians() * 0.5).tan() / 30.0_f32.to_radians().tan();
        let cos_half = ((fov_deg.to_radians() * 0.5).tan() * (1.0 + aspect * aspect).sqrt()).atan().cos();
        let sin_half = (1.0 - cos_half * cos_half).max(0.0).sqrt();
        let shadow_c = Vec3::new(0.0, 0.0, -40.0);
        let r = 80.0_f32;
        let near_r = 35.0_f32;
        let near_back = 450.0_f32;
        let shadow_near = Mat4::orthographic_rh(-near_r, near_r, -near_r, near_r, 0.0, near_back + near_r * 3.0)
            * Mat4::look_at_rh(shadow_c + Vec3::new(0.5, 1.0, 0.3).normalize() * near_back, shadow_c, Vec3::Y);
        let foliage_u = foreplay_render::gpu_foliage_cull::GpuCullUniforms::from_frustum(&frustum, eye, 0, Vec3::ZERO, 0.0);

        let params = GpuCullParams {
            eye_inv_zoom_sq: [eye.x, eye.y, eye.z, 1.0 / (zoom * zoom)],
            fwd_pad: [fwd.x, fwd.y, fwd.z, 0.0],
            cone: [cos_half, sin_half, 0.0, 0.0],
            shadow_c_r: [shadow_c.x, shadow_c.z, r, r * 2.5],
            near_info: [near_r, near_back, 1.0, 1.0],
            counts: [gc.total_instances, gc.set_count, gc.wg_x, 0],
            shadow_near: shadow_near.to_cols_array_2d(),
            frustum_planes: foliage_u.frustum_planes,
            foliage_lod: [foliage_u.lod_distances[0], foliage_u.lod_distances[1], foliage_u.lod_distances[2], foliage_u.camera_pos_max_dist[3]],
        };

        // Measure CPU baseline cull+pack vs GPU cull dispatch encode.
        let mut cpu_vis: Vec<Vec<InstanceRaw>> = Vec::with_capacity(sets.len());
        let cpu_t0 = std::time::Instant::now();
        let mut cpu_counts = Vec::new();
        for s in &sets {
            let mut vis = Vec::new();
            let mut sh = 0u32;
            let mut nr = 0u32;
            if s.static_raw.is_empty() {
                cpu_vis.push(vis);
                continue;
            }
            let inv_zoom_sq = 1.0 / (zoom * zoom);
            let step0_sq = (s.step[0] * s.step[0]) * inv_zoom_sq;
            let step1_sq = if s.step[1].is_finite() { (s.step[1] * s.step[1]) * inv_zoom_sq } else { f32::INFINITY };
            let shade_step0_sq = step0_sq * (1.0 / 9.0);
            let shade_step1_sq = if step1_sq.is_finite() { step1_sq * (1.0 / 9.0) } else { f32::INFINITY };
            let shadow_max = s.max_dist.min(r * 2.5);
            for (i, (&ck, &raw)) in s.cull.iter().zip(s.static_raw.iter()).enumerate() {
                if !(ck.rad > 0.0) || !(ck.jitter_sq >= 0.0) || !ck.pos.is_finite() {
                    continue;
                }
                let d = ck.pos - eye;
                let dist_sq = d.length_squared();
                let far_sq = dist_sq * ck.jitter_sq;
                let seen_step = (far_sq >= step0_sq) & (far_sq < step1_sq);
                let shade_step = (far_sq >= shade_step0_sq) & (far_sq < shade_step1_sq);
                if !(seen_step | shade_step) {
                    continue;
                }
                let max_d = s.max_dist + ck.rad;
                let max_d_sq = max_d * max_d;
                let in_view = seen_step && match &s.foliage {
                    Some((fi, max_tier)) => foreplay_render::gpu_foliage_cull::classify_foliage_instance_cpu(&fi[i], &foliage_u).is_some_and(|tier| tier <= *max_tier),
                    None => dist_sq < max_d_sq && sphere_in_cone_sq(d.dot(fwd), dist_sq, ck.rad, cos_half, sin_half),
                };
                let in_shadow = shade_step && s.casts_shadow && dist_sq < shadow_max * shadow_max && {
                    let dx = ck.pos.x - shadow_c.x;
                    let dz = ck.pos.z - shadow_c.z;
                    let rr = r + ck.rad;
                    dx * dx + dz * dz < rr * rr
                };
                let in_near = shade_step && s.casts_shadow && dist_sq < max_d_sq && {
                    let q = shadow_near.project_point3(ck.pos);
                    let m = 1.0 + ck.rad / near_r;
                    q.x.abs() < m && q.y.abs() < m && q.z < 1.0 + ck.rad / near_back
                };
                if in_view { vis.push(raw); }
                if in_shadow { sh += 1; }
                if in_near { nr += 1; }
            }
            cpu_counts.push((vis.len() as u32, sh, nr));
            cpu_vis.push(vis);
        }
        let cpu_ms = cpu_t0.elapsed().as_secs_f64() * 1000.0;

        // GPU dispatch encode timing.
        let mut enc = device.create_command_encoder(&Default::default());
        let gpu_enc_t0 = std::time::Instant::now();
        gc.encode_dispatch(&queue, &mut enc, &params);
        let gpu_cpu_ms = gpu_enc_t0.elapsed().as_secs_f64() * 1000.0;
        let idx = queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: None });

        let raw_args = readback_gpu_bytes(&device, &queue, &gc.indirect_args, gc.set_count as usize * 3 * 20);
        let arg_words: &[u32] = bytemuck::cast_slice(&raw_args);
        for (m, &(cv, cs, cn)) in cpu_counts.iter().enumerate() {
            let gv = arg_words[(m * 3 + 0) * 5 + 1];
            let gs = arg_words[(m * 3 + 1) * 5 + 1];
            let gn = arg_words[(m * 3 + 2) * 5 + 1];
            assert!((gv as i64 - cv as i64).abs() <= 2, "set {m} vis count gpu={gv} cpu={cv}");
            assert!((gs as i64 - cs as i64).abs() <= 2, "set {m} shadow count gpu={gs} cpu={cs}");
            assert!((gn as i64 - cn as i64).abs() <= 2, "set {m} near count gpu={gn} cpu={cn}");
        }

        // Verify exact 0-pixel Metal render parity between FP_GPU_CULL=1 (draw_indexed_indirect) and FP_GPU_CULL=0 (CPU draw_indexed).
        const W: u32 = 256;
        const H: u32 = 256;
        let bpr = (W * 4).div_ceil(256) * 256;
        let rwgsl = r#"
@group(0) @binding(0) var<uniform> vp: mat4x4<f32>;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> };
@vertex
fn vs(
    @location(0) p: vec3<f32>,
    @location(8) m0: vec4<f32>, @location(9) m1: vec4<f32>, @location(10) m2: vec4<f32>, @location(11) m3: vec4<f32>,
    @location(15) tint: vec4<f32>,
) -> VOut {
    let m = mat4x4<f32>(m0, m1, m2, m3);
    let w = m * vec4<f32>(p, 1.0);
    return VOut(vp * w, tint.xyz);
}
@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(i.col, 1.0);
}
"#;
        let rmod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cull parity"), source: wgpu::ShaderSource::Wgsl(rwgsl.into()) });
        let rpipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cull parity pipe"),
            layout: None,
            vertex: wgpu::VertexState { module: &rmod, entry_point: Some("vs"), buffers: &[Some(vlayout()), Some(ilayout())], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &rmod, entry_point: Some("fs"), targets: &[Some(wgpu::ColorTargetState { format: OUT, blend: None, write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Greater), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let vp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("vp"), contents: bytemuck::bytes_of(&vp.to_cols_array_2d()), usage: wgpu::BufferUsages::UNIFORM });
        let rbg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("vp bg"), layout: &rpipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: vp_buf.as_entire_binding() }] });
        let ctex = device.create_texture(&wgpu::TextureDescriptor { label: Some("cull color"), size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: OUT, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
        let dtex = device.create_texture(&wgpu::TextureDescriptor { label: Some("cull depth"), size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: DEPTH, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] });
        let cview = ctex.create_view(&Default::default());
        let dview = dtex.create_view(&Default::default());
        let rbuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("cull read"), size: u64::from(bpr * H), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });

        let render_and_read = |gpu_mode: bool| -> Vec<u8> {
            let mut enc = device.create_command_encoder(&Default::default());
            if gpu_mode {
                gc.encode_dispatch(&queue, &mut enc, &params);
            }
            let cpu_bufs: Vec<Option<wgpu::Buffer>> = if gpu_mode {
                Vec::new()
            } else {
                cpu_vis
                    .iter()
                    .map(|v| (!v.is_empty()).then(|| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("cpu vis"), contents: bytemuck::cast_slice(v), usage: wgpu::BufferUsages::VERTEX })))
                    .collect()
            };
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("cull render"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &cview, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.07, b: 0.11, a: 1.0 }), store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dview, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                    ..Default::default()
                });
                rp.set_pipeline(&rpipe);
                rp.set_bind_group(0, &rbg, &[]);
                if gpu_mode {
                    gc.draw_sets(&mut rp, &sets, 0, |_| true, false);
                } else {
                    for (k, b) in cpu_bufs.iter().enumerate() {
                        if let Some(buf) = b {
                            draw(&mut rp, &sets[k].mesh, buf, cpu_vis[k].len() as u32);
                        }
                    }
                }
            }
            let copy = PlayCopy { tex: ctex.clone(), buf: rbuf.clone(), w: W, h: H, bpr };
            copy.encode(&mut enc);
            let sub = queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            rbuf.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            rx.recv().expect("recv").expect("map");
            let data = rbuf.slice(..).get_mapped_range().expect("range");
            let mut px = Vec::with_capacity((W * H * 4) as usize);
            for y in 0..H {
                px.extend_from_slice(&data[(y * bpr) as usize..(y * bpr + W * 4) as usize]);
            }
            drop(data);
            rbuf.unmap();
            px
        };

        let gpu_px = render_and_read(true);
        let cpu_px = render_and_read(false);
        let diff_px = gpu_px.chunks_exact(4).zip(cpu_px.chunks_exact(4)).filter(|(a, b)| a != b).count();
        assert_eq!(diff_px, 0, "FP_GPU_CULL=1 vs FP_GPU_CULL=0 pixel diffs = {diff_px}");

        // Atomic reset check: aim camera completely away -> 0 instances must survive.
        let away = GpuCullParams { eye_inv_zoom_sq: [0.0, 2000.0, 5000.0, 1.0], fwd_pad: [0.0, 1.0, 0.0, 0.0], near_info: [near_r, near_back, 0.0, 0.0], ..params };
        let mut enc2 = device.create_command_encoder(&Default::default());
        gc.encode_dispatch(&queue, &mut enc2, &away);
        let idx2 = queue.submit([enc2.finish()]);
        let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(idx2), timeout: None });
        let raw_args2 = readback_gpu_bytes(&device, &queue, &gc.indirect_args, gc.set_count as usize * 3 * 20);
        let arg_words2: &[u32] = bytemuck::cast_slice(&raw_args2);
        for s in 0..gc.set_count as usize {
            assert_eq!(arg_words2[(s * 3) * 5 + 1], 0, "stale vis draw leaked on set {s}");
            assert_eq!(arg_words2[(s * 3 + 1) * 5 + 1], 0, "stale shadow draw leaked on set {s}");
            assert_eq!(arg_words2[(s * 3 + 2) * 5 + 1], 0, "stale near draw leaked on set {s}");
        }

        // Explicit non-finite guard test on live Metal (immune to MTLMathModeFast):
        // rad=+Inf, jitter_sq=+Inf, pos.x=+Inf, pos.x=-Inf, pos.x=NaN must all be rejected.
        let mut nf_set = make_set(
            "non_finite",
            vec![Instance::new(Vec3::new(0.0, 0.0, -20.0), 0.0, 1.0); 5],
            200.0,
            true,
            false,
        );
        let mut nf_cull = nf_set.cull.to_vec();
        nf_cull[0].rad = f32::INFINITY;
        nf_cull[1].jitter_sq = f32::INFINITY;
        nf_cull[2].pos.x = f32::INFINITY;
        nf_cull[3].pos.x = f32::NEG_INFINITY;
        nf_cull[4].pos.x = f32::NAN;
        nf_set.cull = Arc::from(nf_cull);
        let gc_nf = StaticGpuCull::new(&device, &queue, &[nf_set]).expect("non_finite set");
        let nf_params = GpuCullParams {
            eye_inv_zoom_sq: [0.0, 0.0, 0.0, 1.0],
            fwd_pad: [0.0, 0.0, -1.0, 0.0],
            shadow_c_r: [0.0, -20.0, 80.0, 200.0],
            near_info: [near_r, near_back, 1.0, 1.0],
            counts: [5, 1, 1, 0],
            ..params
        };
        let mut ec_nf = device.create_command_encoder(&Default::default());
        gc_nf.encode_dispatch(&queue, &mut ec_nf, &nf_params);
        let ix_nf = queue.submit([ec_nf.finish()]);
        let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(ix_nf), timeout: None });
        let ra_nf = readback_gpu_bytes(&device, &queue, &gc_nf.indirect_args, 60);
        let w_nf: &[u32] = bytemuck::cast_slice(&ra_nf);
        assert_eq!(w_nf[1], 0, "non-finite instance leaked into vis pass: {w_nf:?}");
        assert_eq!(w_nf[6], 0, "non-finite instance leaked into shadow pass: {w_nf:?}");
        assert_eq!(w_nf[11], 0, "non-finite instance leaked into near pass: {w_nf:?}");

        // Normal-cone backface cull check.
        let cone_set = vec![make_set("cone", vec![Instance::new(Vec3::new(0.0, 0.0, -20.0), 0.0, 1.0)], 200.0, false, false)];
        let gc_back = StaticGpuCull::new_with_cones(&device, &queue, &cone_set, &[[0.0, 0.0, -1.0, 0.8]]).expect("cone back");
        let gc_front = StaticGpuCull::new_with_cones(&device, &queue, &cone_set, &[[0.0, 0.0, 1.0, 0.8]]).expect("cone front");
        let c_params = GpuCullParams { eye_inv_zoom_sq: [0.0, 0.0, 0.0, 1.0], fwd_pad: [0.0, 0.0, -1.0, 0.0], near_info: [near_r, near_back, 0.0, 0.0], counts: [1, 1, 1, 0], ..params };
        for (gc_c, expect) in [(&gc_back, 0u32), (&gc_front, 1u32)] {
            let mut ec = device.create_command_encoder(&Default::default());
            gc_c.encode_dispatch(&queue, &mut ec, &c_params);
            let ix = queue.submit([ec.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(ix), timeout: None });
            let ra = readback_gpu_bytes(&device, &queue, &gc_c.indirect_args, 60);
            let w: &[u32] = bytemuck::cast_slice(&ra);
            assert_eq!(w[1], expect, "normal-cone cull mismatch");
        }

        // Save side-by-side headless Metal parity image for visual review artifact.
        let mut combined = image::RgbaImage::new(W * 2, H);
        let g_img = image::RgbaImage::from_raw(W, H, gpu_px).expect("gpu img");
        let c_img = image::RgbaImage::from_raw(W, H, cpu_px).expect("cpu img");
        for y in 0..H {
            for x in 0..W {
                combined.put_pixel(x, y, *c_img.get_pixel(x, y));
                combined.put_pixel(x + W, y, *g_img.get_pixel(x, y));
            }
        }
        let _ = combined.save("/tmp/w4_s2_metal_parity.png");

        println!(
            "[G9 gpu_cull] N=100000 (wg={}x{}) | cpu_cull={cpu_ms:.3} ms | gpu_dispatch_cpu={gpu_cpu_ms:.3} ms | speedup={:.1}x | pixel_diffs={diff_px} | counts={cpu_counts:?}",
            gc.wg_x,
            gc.wg_y,
            cpu_ms / gpu_cpu_ms.max(0.001)
        );
        #[cfg(not(debug_assertions))]
        assert!(gpu_cpu_ms < 0.25, "GPU cull CPU dispatch {gpu_cpu_ms:.3} ms >= 0.25 ms");
    }

    fn atlas_mips_ref(img: &image::RgbaImage) -> Vec<image::RgbaImage> {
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

    fn tex_mips_ref(img: &image::RgbaImage, srgb: bool) -> Vec<image::RgbaImage> {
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

    fn synthetic_atlas(w: u32, h: u32) -> image::RgbaImage {
        let cell = w / 4;
        image::RgbaImage::from_fn(w, h, |x, y| {
            let cx = x / cell;
            let cy = y / cell;
            let cid = cy * 4 + cx;
            let lx = x % cell;
            let ly = y % cell;
            let seed = x.wrapping_mul(0x9E37_79B9).wrapping_add(y.wrapping_mul(0x85EB_CA6B)).wrapping_add(cid.wrapping_mul(0xC2B2_AE35));
            let hval = (seed ^ (seed >> 15)).wrapping_mul(0x2C1B_3C6D);
            let a = match cid % 6 {
                0 => 0,
                1 => 255,
                2 => if ((lx + ly * 3) % 11) < 3 { 180 + (hval & 63) as u8 } else { (hval & 31) as u8 },
                3 => ((lx as f32 / cell as f32 * 255.0) as u8).saturating_sub(((ly & 7) * 4) as u8),
                4 => if ((lx ^ ly) & 3) == 0 { 160 } else { 40 },
                _ => (hval >> 24) as u8,
            };
            image::Rgba([(hval & 255) as u8, ((hval >> 8) & 255) as u8, ((hval >> 16) & 255) as u8, a])
        })
    }

    #[test]
    fn flat_mip_builders_and_shared_set_match_bit_for_bit() {
        let tab = LinearSrgbTables::get();
        for b in 0..4096usize {
            let lo = b as f32 / 4096.0;
            let hi = (b + 1) as f32 / 4096.0;
            assert!(tab.encode_trunc[b][0] <= tab.encode_trunc[b][1], "trunc bin {b} not monotone");
            assert!(tab.encode_round[b][0] <= tab.encode_round[b][1], "round bin {b} not monotone");
            assert_eq!(tab.encode_trunc(lo), (lo.powf(1.0 / 2.2) * 255.0) as u8);
            assert_eq!(tab.encode_round(hi), (hi.powf(1.0 / 2.2) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
        }

        let atlas = synthetic_atlas(256, 384);
        let ref_mips = atlas_mips_ref(&atlas);
        let mut ref_bytes = Vec::new();
        for m in &ref_mips {
            ref_bytes.extend_from_slice(m.as_raw());
        }
        let (flat_bytes, flat_count) = atlas_mips_flat(atlas);
        assert_eq!(flat_count as usize, ref_mips.len());
        assert_eq!(flat_bytes, ref_bytes, "atlas_mips_flat must match original byte-for-byte");

        for (w, h) in [(1, 1), (1, 5), (64, 64), (103, 77)] {
            let img = synthetic_atlas(w.max(4), h.max(4));
            let img = image::imageops::crop_imm(&img, 0, 0, w, h).to_image();
            for srgb in [false, true] {
                let ref_m = tex_mips_ref(&img, srgb);
                let mut ref_b = Vec::new();
                for m in &ref_m {
                    ref_b.extend_from_slice(m.as_raw());
                }
                let (flat_b, flat_c) = tex_mips_flat(&img, srgb);
                assert_eq!(flat_c as usize, ref_m.len());
                assert_eq!(flat_b, ref_b, "tex_mips_flat mismatch for {w}x{h} srgb={srgb}");
            }
        }

        // Verify SharedSetData matches direct single-set ordering, culling and InstanceRaw.
        let instances: Vec<Instance> = (0..300)
            .map(|k| {
                let t = k as f32;
                let mut inst = Instance::new(Vec3::new((t * 1.7).sin() * 90.0, (t * 0.3).cos() * 12.0, (t * 2.1).cos() * 80.0), t * 0.13, 0.7 + (t * 0.17).fract());
                inst.tilt = Vec2::new(0.05 * t.sin(), -0.04 * t.cos());
                inst.tint = [0.8, 0.9, 1.0];
                inst.phase = (t * 0.37).fract();
                inst
            })
            .collect();
        let radius = 2.5f32;
        let things: Vec<(Vec3, f32)> = instances.iter().map(|i| (i.pos, radius * i.scale.max_element())).collect();
        let (order, hoods) = crate::cull::hoods(&things);
        let ordered = crate::cull::put(&instances, &order);
        let shared = SharedSetData::build(&instances, radius, true, true);
        assert_eq!(&*shared.hoods, &hoods[..]);
        assert_eq!(shared.cull.len(), ordered.len());
        assert_eq!(shared.static_raw.len(), ordered.len());
        for (idx, inst) in ordered.iter().enumerate() {
            let ck = shared.cull[idx];
            assert_eq!(ck.pos, inst.pos);
            assert_eq!(ck.rad, radius * inst.scale.max_element());
            let j = instance_jitter(inst.phase);
            assert_eq!(ck.jitter_sq, j * j);
            let raw = InstanceRaw::from(inst);
            assert_eq!(bytemuck::bytes_of(&shared.static_raw[idx]), bytemuck::bytes_of(&raw));
        }
    }

    #[test]
    fn tbdr_plan_and_glass_frustum_branches() {
        let mut gm = Mesh::new();
        let mkv = |pos: [f32; 3], aux: f32| Vertex {
            pos,
            normal: [0.0, 1.0, 0.0],
            uv: [0.0; 2],
            color: [1.0; 4],
            mat: 0,
            aux,
            wind: 0.0,
            ao: 1.0,
        };
        // Underwater tunnel tri (y < 0, aux = 1.0)
        gm.vertices.push(mkv([-2.0, -4.0, -10.0], 1.0));
        gm.vertices.push(mkv([2.0, -4.0, -10.0], 1.0));
        gm.vertices.push(mkv([0.0, -1.0, -10.0], 1.0));
        gm.indices.extend_from_slice(&[0, 1, 2]);
        // Above-water dome cap tri (y > 0, aux = 1.0)
        gm.vertices.push(mkv([10.0, 1.0, -10.0], 1.0));
        gm.vertices.push(mkv([14.0, 1.0, -10.0], 1.0));
        gm.vertices.push(mkv([12.0, 4.0, -10.0], 1.0));
        gm.indices.extend_from_slice(&[3, 4, 5]);
        // Fountain tri above water (y > 0, aux = 2.0 -> belongs to GLASS_PART==1 under, not over)
        gm.vertices.push(mkv([-12.0, 2.0, -10.0], 2.0));
        gm.vertices.push(mkv([-10.0, 2.0, -10.0], 2.0));
        gm.vertices.push(mkv([-11.0, 3.0, -10.0], 2.0));
        gm.indices.extend_from_slice(&[6, 7, 8]);

        let gb = GlassBounds::from_mesh(&gm);
        let under_b = gb.under.expect("under bounds");
        let over_b = gb.over.expect("over bounds");
        let all_b = gb.all.expect("all bounds");
        assert_eq!(under_b.0, Vec3::new(-12.0, -4.0, -10.0));
        assert_eq!(under_b.1, Vec3::new(2.0, 3.0, -10.0));
        assert_eq!(over_b.0, Vec3::new(10.0, 1.0, -10.0));
        assert_eq!(over_b.1, Vec3::new(14.0, 4.0, -10.0));
        assert_eq!(all_b.0, Vec3::new(-12.0, -4.0, -10.0));
        assert_eq!(all_b.1, Vec3::new(14.0, 4.0, -10.0));
        assert_eq!(GlassBounds::from_mesh(&Mesh::new()), GlassBounds::default());

        // Infinite reverse-Z frustum test.
        let eye = Vec3::new(0.0, 5.0, 10.0);
        let vp = Mat4::perspective_infinite_reverse_rh(60.0_f32.to_radians(), 16.0 / 9.0, NEAR)
            * Mat4::look_at_rh(eye, Vec3::new(0.0, 0.0, -10.0), Vec3::Y);
        assert!(aabb_in_rev_z_frustum(&vp, (Vec3::new(-1.0, -1.0, -12.0), Vec3::new(1.0, 1.0, -8.0))));
        assert!(aabb_in_rev_z_frustum(&vp, (eye - Vec3::splat(2.0), eye + Vec3::splat(2.0))));
        assert!(!aabb_in_rev_z_frustum(&vp, (Vec3::new(-1.0, -1.0, 30.0), Vec3::new(1.0, 1.0, 40.0))), "behind camera");
        assert!(!aabb_in_rev_z_frustum(&vp, (Vec3::new(80.0, 0.0, -10.0), Vec3::new(90.0, 2.0, -8.0))), "far right");
        assert!(!aabb_in_rev_z_frustum(&vp, (Vec3::new(-90.0, 0.0, -10.0), Vec3::new(-80.0, 2.0, -8.0))), "far left");

        // Above-water, non-falls, no glass: saves 4 passes (12->8) and 3 copies (5->2).
        let p_open = TbdrPlan::build(false, 15.0, 0.0, false, false, false, false, true, false);
        assert!(p_open.merge_ground_and_sky && p_open.skip_medium && !p_open.copy_opaque_d);
        assert!(!p_open.run_transparent && !p_open.run_glass_over && !p_open.run_glass_underwater);
        assert_eq!(TbdrPlan::baseline_render_passes() - p_open.render_passes(), 4);
        assert_eq!(TbdrPlan::baseline_copy_count(15.0, false) - p_open.copy_count(), 3);

        // Above-water with blended textured draws only (no glass): transparent runs without hdr->scene_c copy before it.
        let p_blend = TbdrPlan::build(false, 15.0, 0.0, false, false, false, true, true, false);
        assert!(p_blend.run_transparent && !p_blend.copy_scene_c_before_transparent && p_blend.copy_scene_c_before_water);
        assert_eq!(TbdrPlan::baseline_render_passes() - p_blend.render_passes(), 3);
        assert_eq!(TbdrPlan::baseline_copy_count(15.0, false) - p_blend.copy_count(), 3);

        // Above-water with visible glass: saves 2 passes (ground+sky merge + medium skip) and 1 depth copy.
        let p_glass = TbdrPlan::build(false, 15.0, 0.0, true, true, true, false, true, false);
        assert!(p_glass.merge_ground_and_sky && p_glass.skip_medium && !p_glass.copy_opaque_d);
        assert!(p_glass.run_transparent && p_glass.run_glass_over);
        assert_eq!(TbdrPlan::baseline_render_passes() - p_glass.render_passes(), 2);
        assert_eq!(TbdrPlan::baseline_copy_count(15.0, false) - p_glass.copy_count(), 1);

        // Breaking wave above water: must NOT skip medium.
        let p_wave = TbdrPlan::build(false, 0.5, 0.25, false, false, false, false, true, false);
        assert!(!p_wave.skip_medium);

        // Underwater with dome/glass: must NOT skip medium, MUST copy opaque_d, skips dead opaque_d->scene_d.
        let p_under = TbdrPlan::build(false, -3.0, 0.0, false, false, true, false, true, false);
        assert!(!p_under.skip_medium && p_under.copy_opaque_d && p_under.run_glass_underwater);
        assert!(!p_under.run_transparent && !p_under.run_glass_over);
        assert_eq!(TbdrPlan::baseline_copy_count(-3.0, false) - p_under.copy_count(), 2);

        // FP_SHADE_HIDDEN=1: must NOT merge ground_and_sky.
        let p_hidden = TbdrPlan::build(true, 15.0, 0.0, false, false, false, false, true, false);
        assert!(!p_hidden.merge_ground_and_sky && p_hidden.skip_medium);
    }

    #[test]
    fn tbdr_day4_merged_pass_parity() {
        let (device, queue) = headless_test_device();

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct Params {
            cam_pos: [f32; 4], // y = eye_y
            dome1: [f32; 4],   // w = wave_over
        }

        let wgsl = r#"
struct Params {
    cam_pos: vec4<f32>,
    dome1: vec4<f32>,
};
@group(0) @binding(0) var<uniform> g: Params;
@group(0) @binding(1) var t_scene: texture_2d<f32>;
@group(0) @binding(2) var t_scene_depth: texture_depth_2d;
@group(0) @binding(3) var s_clamp: sampler;

@group(1) @binding(0) var t_a: texture_2d<f32>;
@group(1) @binding(1) var t_d: texture_depth_2d;
@group(1) @binding(2) var t_b: texture_2d<f32>;
@group(1) @binding(3) var t_d2: texture_depth_2d;

struct FOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> FOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    return FOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}

@vertex
fn vs_terrain(@builtin(vertex_index) vi: u32) -> FOut {
    var pts = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 0.1),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 0.1), vec2<f32>(-1.0, 0.1),
    );
    let p = pts[vi];
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return FOut(vec4<f32>(p, 0.25, 1.0), uv);
}

@vertex
fn vs_opaque(@builtin(vertex_index) vi: u32) -> FOut {
    var pts = array<vec2<f32>, 6>(
        vec2<f32>(-0.35, -0.45), vec2<f32>(0.35, -0.45), vec2<f32>(0.35, 0.55),
        vec2<f32>(-0.35, -0.45), vec2<f32>(0.35, 0.55), vec2<f32>(-0.35, 0.55),
    );
    let p = pts[vi];
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return FOut(vec4<f32>(p, 0.65, 1.0), uv);
}

@vertex
fn vs_water(@builtin(vertex_index) vi: u32) -> FOut {
    var pts = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(0.6, -1.0), vec2<f32>(0.6, -0.05),
        vec2<f32>(-1.0, -1.0), vec2<f32>(0.6, -0.05), vec2<f32>(-1.0, -0.05),
    );
    let p = pts[vi];
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return FOut(vec4<f32>(p, 0.45, 1.0), uv);
}

@vertex
fn vs_glass(@builtin(vertex_index) vi: u32) -> FOut {
    var pts = array<vec2<f32>, 6>(
        vec2<f32>(-0.6, -0.35), vec2<f32>(0.2, -0.35), vec2<f32>(0.2, 0.4),
        vec2<f32>(-0.6, -0.35), vec2<f32>(0.2, 0.4), vec2<f32>(-0.6, 0.4),
    );
    let p = pts[vi];
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return FOut(vec4<f32>(p, 0.55, 1.0), uv);
}

@fragment
fn fs_terrain(i: FOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.35 + 0.4 * i.uv.x, 0.55 + 0.2 * i.uv.y, 0.22, 1.0);
}

@fragment
fn fs_opaque(i: FOut) -> @location(0) vec4<f32> {
    let hi = select(0.0, 2.8, i.uv.y < 0.35);
    return vec4<f32>(1.2 + hi, 0.65 + 0.5 * i.uv.x, 0.30 + 0.4 * i.uv.y, 1.0);
}

@fragment
fn fs_sky(i: FOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.45, 0.95 + 2.2 * (1.0 - i.uv.y), 2.4, 1.0);
}

@fragment
fn fs_water(i: FOut) -> @location(0) vec4<f32> {
    let sd = textureSampleLevel(t_scene_depth, s_clamp, i.uv, 0);
    let behind = textureSampleLevel(t_scene, s_clamp, i.uv, 0.0).rgb;
    let shallow = clamp((i.pos.z - sd) * 3.0, 0.0, 1.0);
    return vec4<f32>(mix(behind, vec3<f32>(0.08, 0.52, 0.72), 0.35 + 0.45 * shallow), 1.0);
}

@fragment
fn fs_glass(i: FOut) -> @location(0) vec4<f32> {
    let sd = textureSampleLevel(t_scene_depth, s_clamp, i.uv, 0);
    let behind = textureSampleLevel(t_scene, s_clamp, clamp(i.uv + vec2<f32>(0.01, -0.01), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let tint = select(vec3<f32>(0.25, 0.85, 0.95), vec3<f32>(0.9, 0.95, 1.0), sd <= 0.0);
    return vec4<f32>(mix(behind, tint, 0.35) * 0.45, 0.45);
}

@fragment
fn fs_falls(i: FOut) -> @location(0) vec4<f32> {
    let behind = textureSampleLevel(t_scene, s_clamp, i.uv, 0.0).rgb;
    return vec4<f32>(mix(behind, vec3<f32>(1.8, 2.0, 2.2), 0.25), 1.0);
}

@fragment
fn fs_ao(i: FOut) -> @location(0) vec4<f32> {
    let xy = vec2<i32>(i.pos.xy);
    let col = textureLoad(t_a, xy, 0).rgb;
    let d = textureLoad(t_d2, xy, 0);
    let dfin = textureLoad(t_d, xy, 0);
    if (d <= 0.0 || abs(dfin - d) > d * 1e-4) {
        return vec4<f32>(col, 1.0);
    }
    let ao = 0.72 + 0.20 * clamp(d, 0.0, 1.0);
    return vec4<f32>(col * ao, 1.0);
}

@fragment
fn fs_medium(i: FOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_a));
    let px = vec2<i32>(i.uv * dims);
    let col = textureLoad(t_a, px, 0).rgb;
    let d = textureLoad(t_d, px, 0);
    if (g.dome1.w > 0.0) {
        let k = clamp(g.dome1.w * 2.0, 0.0, 1.0);
        return vec4<f32>(mix(col, vec3<f32>(0.25, 0.70, 0.85), k), 1.0);
    }
    if (g.cam_pos.y > 0.2) {
        return vec4<f32>(col, 1.0);
    }
    let t = select(0.55, 0.82, d > 0.0);
    return vec4<f32>(col * t + vec3<f32>(0.04, 0.22, 0.30) * (1.0 - t), 1.0);
}

@fragment
fn fs_bright(i: FOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_a));
    var c = vec3<f32>(0.0);
    for (var y = 0; y < 2; y = y + 1) {
        for (var x = 0; x < 2; x = x + 1) {
            let o = (vec2<f32>(f32(x), f32(y)) - 0.5) * 2.0 / dims;
            c = c + textureSampleLevel(t_a, s_clamp, i.uv + o, 0.0).rgb;
        }
    }
    c = c * 0.25;
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let k = smoothstep(1.2, 3.0, l);
    return vec4<f32>(c * k, 1.0);
}

@fragment
fn fs_blur_h(i: FOut) -> @location(0) vec4<f32> {
    let dx = 1.0 / f32(textureDimensions(t_a).x);
    let c = (textureSampleLevel(t_a, s_clamp, i.uv - vec2<f32>(dx, 0.0), 0.0).rgb
        + 2.0 * textureSampleLevel(t_a, s_clamp, i.uv, 0.0).rgb
        + textureSampleLevel(t_a, s_clamp, i.uv + vec2<f32>(dx, 0.0), 0.0).rgb) * 0.25;
    return vec4<f32>(c, 1.0);
}

@fragment
fn fs_blur_v(i: FOut) -> @location(0) vec4<f32> {
    let dy = 1.0 / f32(textureDimensions(t_a).y);
    let c = (textureSampleLevel(t_a, s_clamp, i.uv - vec2<f32>(0.0, dy), 0.0).rgb
        + 2.0 * textureSampleLevel(t_a, s_clamp, i.uv, 0.0).rgb
        + textureSampleLevel(t_a, s_clamp, i.uv + vec2<f32>(0.0, dy), 0.0).rgb) * 0.25;
    return vec4<f32>(c, 1.0);
}

@fragment
fn fs_final(i: FOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(t_a, s_clamp, i.uv, 0.0).rgb;
    let bloom = textureSampleLevel(t_b, s_clamp, i.uv, 0.0).rgb;
    let dims = vec2<i32>(textureDimensions(t_a));
    let dc = textureLoad(t_d, clamp(vec2<i32>(i.uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0);
    let sky_tint = select(vec3<f32>(1.0), vec3<f32>(0.96, 0.99, 1.04), dc <= 0.0);
    let c = (hdr + bloom * 0.08) * sky_tint;
    let mapped = c / (vec3<f32>(1.0) + c);
    return vec4<f32>(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

        let smod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tbdr parity"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let tex_e = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let dtex_e = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tbdr bgl0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex_e(1),
                dtex_e(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tbdr bgl1"),
            entries: &[tex_e(0), dtex_e(1), tex_e(2), dtex_e(3)],
        });
        let pl_main = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tbdr pl main"),
            bind_group_layouts: &[Some(&bgl0)],
            immediate_size: 0,
        });
        let pl_post = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tbdr pl post"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });
        let depth_rev = |write: bool, cmp: wgpu::CompareFunction| wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(write),
            depth_compare: Some(cmp),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let blend_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        let mk = |label: &str, pl: &wgpu::PipelineLayout, vs: &str, fs: Option<&str>, fmt: Option<wgpu::TextureFormat>, blend: Option<wgpu::BlendState>, depth: Option<wgpu::DepthStencilState>| {
            let targets = [fmt.map(|format| wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pl),
                vertex: wgpu::VertexState { module: &smod, entry_point: Some(vs), buffers: &[], compilation_options: Default::default() },
                fragment: fs.map(|ep| wgpu::FragmentState {
                    module: &smod,
                    entry_point: Some(ep),
                    targets: if fmt.is_some() { &targets } else { &[] },
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: depth,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let p_terrain_depth = mk("terrain depth", &pl_main, "vs_terrain", None, None, None, Some(depth_rev(true, wgpu::CompareFunction::GreaterEqual)));
        let p_terrain = mk("terrain", &pl_main, "vs_terrain", Some("fs_terrain"), Some(HDR), None, Some(depth_rev(true, wgpu::CompareFunction::GreaterEqual)));
        let p_opaque = mk("opaque", &pl_main, "vs_opaque", Some("fs_opaque"), Some(HDR), None, Some(depth_rev(true, wgpu::CompareFunction::GreaterEqual)));
        let p_sky_last = mk("sky last", &pl_main, "vs_full", Some("fs_sky"), Some(HDR), None, Some(depth_rev(false, wgpu::CompareFunction::Equal)));
        let p_water = mk("water", &pl_main, "vs_water", Some("fs_water"), Some(HDR), None, Some(depth_rev(true, wgpu::CompareFunction::GreaterEqual)));
        let p_glass = mk("glass", &pl_main, "vs_glass", Some("fs_glass"), Some(HDR), Some(blend_alpha), Some(depth_rev(false, wgpu::CompareFunction::GreaterEqual)));
        let p_falls = mk("falls", &pl_main, "vs_glass", Some("fs_falls"), Some(HDR), None, Some(depth_rev(false, wgpu::CompareFunction::GreaterEqual)));
        let p_ao = mk("ao", &pl_post, "vs_full", Some("fs_ao"), Some(HDR), None, None);
        let p_medium = mk("medium", &pl_post, "vs_full", Some("fs_medium"), Some(HDR), None, None);
        let p_bright = mk("bright", &pl_post, "vs_full", Some("fs_bright"), Some(HDR), None, None);
        let p_blur_h = mk("blur h", &pl_post, "vs_full", Some("fs_blur_h"), Some(HDR), None, None);
        let p_blur_v = mk("blur v", &pl_post, "vs_full", Some("fs_blur_v"), Some(HDR), None, None);
        let p_final = mk("final", &pl_post, "vs_full", Some("fs_final"), Some(OUT), None, None);

        let ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tbdr ubo"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tbdr clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let dummy_d = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy d"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dd = dummy_d.create_view(&Default::default());

        struct HarnessTargets {
            w: u32,
            h: u32,
            hdr: wgpu::Texture,
            depth: wgpu::Texture,
            scene_c: wgpu::Texture,
            scene_d: wgpu::Texture,
            opaque_d: wgpu::Texture,
            out: wgpu::Texture,
            v_hdr: wgpu::TextureView,
            v_hdr2: wgpu::TextureView,
            v_depth: wgpu::TextureView,
            v_opaque_d: wgpu::TextureView,
            v_b1: wgpu::TextureView,
            v_b2: wgpu::TextureView,
            v_out: wgpu::TextureView,
            bg_main: wgpu::BindGroup,
            bg_ao_legacy: wgpu::BindGroup,
            bg_ao_scene_d: wgpu::BindGroup,
            bg_med: wgpu::BindGroup,
            bg_br: wgpu::BindGroup,
            bg_br_hdr2: wgpu::BindGroup,
            bg_h: wgpu::BindGroup,
            bg_v: wgpu::BindGroup,
            bg_f: wgpu::BindGroup,
            bg_f_hdr2: wgpu::BindGroup,
        }
        let mk_targets = |w: u32, h: u32| -> HarnessTargets {
            let mk_t = |label: &str, tw: u32, th: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
            };
            let rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
            let hdr = mk_t("hdr", w, h, HDR, rt);
            let hdr2 = mk_t("hdr2", w, h, HDR, rt);
            let depth = mk_t("depth", w, h, DEPTH, rt);
            let scene_c = mk_t("scene_c", w, h, HDR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
            let scene_d = mk_t("scene_d", w, h, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT);
            let opaque_d = mk_t("opaque_d", w, h, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT);
            let (bw, bh) = ((w / 4).max(1), (h / 4).max(1));
            let b1 = mk_t("b1", bw, bh, HDR, rt);
            let b2 = mk_t("b2", bw, bh, HDR, rt);
            let out = mk_t("out", w, h, OUT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
            let v = |t: &wgpu::Texture| t.create_view(&Default::default());
            let (v_hdr, v_hdr2, v_depth, v_scene_c, v_scene_d, v_opaque_d, v_b1, v_b2, v_out) =
                (v(&hdr), v(&hdr2), v(&depth), v(&scene_c), v(&scene_d), v(&opaque_d), v(&b1), v(&b2), v(&out));
            let bg_main = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_main"),
                layout: &bgl0,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&v_scene_c) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&v_scene_d) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
                ],
            });
            let post_bg = |a: &wgpu::TextureView, d: &wgpu::TextureView, b: &wgpu::TextureView, d2: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("post_bg"),
                    layout: &bgl1,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(d) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(b) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(d2) },
                    ],
                })
            };
            let bg_ao_legacy = post_bg(&v_hdr, &v_depth, &v_b2, &v_opaque_d);
            let bg_ao_scene_d = post_bg(&v_hdr, &v_depth, &v_b2, &v_scene_d);
            let bg_med = post_bg(&v_hdr2, &v_depth, &v_b2, &dd);
            let bg_br = post_bg(&v_hdr, &dd, &v_b2, &dd);
            let bg_br_hdr2 = post_bg(&v_hdr2, &dd, &v_b2, &dd);
            let bg_h = post_bg(&v_b1, &dd, &v_hdr2, &dd);
            let bg_v = post_bg(&v_b2, &dd, &v_hdr2, &dd);
            let bg_f = post_bg(&v_hdr, &v_depth, &v_b1, &dd);
            let bg_f_hdr2 = post_bg(&v_hdr2, &v_depth, &v_b1, &dd);
            HarnessTargets {
                w,
                h,
                hdr,
                depth,
                scene_c,
                scene_d,
                opaque_d,
                out,
                v_hdr,
                v_hdr2,
                v_depth,
                v_opaque_d,
                v_b1,
                v_b2,
                v_out,
                bg_main,
                bg_ao_legacy,
                bg_ao_scene_d,
                bg_med,
                bg_br,
                bg_br_hdr2,
                bg_h,
                bg_v,
                bg_f,
                bg_f_hdr2,
            }
        };

        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            eye_y: f32,
            wave_over: f32,
            has_glass: bool,
            has_falls: bool,
            expect_passes_saved: u32,
            expect_copies_saved: u32,
        }

        let encode_case = |enc: &mut wgpu::CommandEncoder, t: &HarnessTargets, c: Case, merged: bool| -> (u32, u32) {
            let mut passes = 0u32;
            let mut copies = 0u32;
            let under = c.eye_y <= 0.2;
            let plan = TbdrPlan::build(false, c.eye_y, c.wave_over, c.has_glass, c.has_glass, c.has_glass, false, true, c.has_falls);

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
                rp.set_pipeline(&p_terrain_depth);
                rp.draw(0..6, 0..1);
                passes += 1;
            }
            {
                let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, true, "opaque");
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&p_opaque);
                rp.draw(0..6, 0..1);
                if merged && plan.merge_ground_and_sky {
                    rp.set_bind_group(0, &t.bg_main, &[]);
                    rp.set_pipeline(&p_terrain);
                    rp.draw(0..6, 0..1);
                    rp.set_pipeline(&p_sky_last);
                    rp.draw(0..3, 0..1);
                }
                passes += 1;
            }
            if !merged {
                let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, false, "ground and sky");
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&p_terrain);
                rp.draw(0..6, 0..1);
                rp.set_pipeline(&p_sky_last);
                rp.draw(0..3, 0..1);
                passes += 1;
            }
            copy_tex(enc, &t.depth, &t.scene_d, t.w, t.h);
            copies += 1;
            if !merged || plan.copy_opaque_d {
                copy_tex(enc, &t.depth, &t.opaque_d, t.w, t.h);
                copies += 1;
            }
            if !merged || plan.copy_scene_c_before_transparent {
                copy_tex(enc, &t.hdr, &t.scene_c, t.w, t.h);
                copies += 1;
            }
            if !merged || plan.run_transparent {
                let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, false, "transparent");
                rp.set_bind_group(0, &t.bg_main, &[]);
                if !under && c.has_glass {
                    rp.set_pipeline(&p_glass);
                    rp.draw(0..6, 0..1);
                }
                passes += 1;
            }
            if !merged || plan.copy_scene_c_before_water {
                copy_tex(enc, &t.hdr, &t.scene_c, t.w, t.h);
                copies += 1;
            }
            {
                let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, false, "water");
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&p_water);
                rp.draw(0..6, 0..1);
                passes += 1;
            }
            if (!merged && !under) || (merged && plan.run_glass_over) {
                if !merged || plan.copy_scene_c_before_glass_over {
                    copy_tex(enc, &t.hdr, &t.scene_c, t.w, t.h);
                    copies += 1;
                }
                let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, false, "clear glass");
                rp.set_bind_group(0, &t.bg_main, &[]);
                if c.has_glass {
                    rp.set_pipeline(&p_glass);
                    rp.draw(0..6, 0..1);
                }
                passes += 1;
            }
            if c.has_falls {
                if !merged || plan.copy_scene_c_before_falls {
                    copy_tex(enc, &t.hdr, &t.scene_c, t.w, t.h);
                    copies += 1;
                }
                if !merged {
                    copy_tex(enc, &t.depth, &t.scene_d, t.w, t.h);
                    copies += 1;
                }
                let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_depth, false, "falls");
                rp.set_bind_group(0, &t.bg_main, &[]);
                rp.set_pipeline(&p_falls);
                rp.draw(0..6, 0..1);
                passes += 1;
            }
            let ao_bg = if merged { &t.bg_ao_scene_d } else { &t.bg_ao_legacy };
            fullscreen(enc, &t.v_hdr2, &p_ao, &t.bg_main, ao_bg);
            passes += 1;
            if !merged || !plan.skip_medium {
                fullscreen(enc, &t.v_hdr, &p_medium, &t.bg_main, &t.bg_med);
                passes += 1;
            }
            if (!merged && under) || (merged && plan.run_glass_underwater) {
                copy_tex(enc, &t.hdr, &t.scene_c, t.w, t.h);
                copies += 1;
                if !merged {
                    copy_tex(enc, &t.opaque_d, &t.scene_d, t.w, t.h);
                    copies += 1;
                }
                let mut rp = opaque_pass(enc, &t.v_hdr, &t.v_opaque_d, false, "clear glass under");
                rp.set_bind_group(0, &t.bg_main, &[]);
                if c.has_glass {
                    rp.set_pipeline(&p_glass);
                    rp.draw(0..6, 0..1);
                }
                passes += 1;
            }
            let (bg_br, bg_f) = if merged && plan.skip_medium { (&t.bg_br_hdr2, &t.bg_f_hdr2) } else { (&t.bg_br, &t.bg_f) };
            fullscreen(enc, &t.v_b1, &p_bright, &t.bg_main, bg_br);
            fullscreen(enc, &t.v_b2, &p_blur_h, &t.bg_main, &t.bg_h);
            fullscreen(enc, &t.v_b1, &p_blur_v, &t.bg_main, &t.bg_v);
            fullscreen(enc, &t.v_out, &p_final, &t.bg_main, bg_f);
            passes += 4;
            (passes, copies)
        };

        const PW: u32 = 256;
        const PH: u32 = 256;
        let bpr = (PW * 4).div_ceil(256) * 256;
        let pt = mk_targets(PW, PH);
        let rbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tbdr parity read"),
            size: u64::from(bpr * PH),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let run_read = |c: Case, merged: bool| -> (Vec<u8>, u32, u32) {
            let p = Params { cam_pos: [0.0, c.eye_y, 0.0, 1.0], dome1: [0.0, 0.0, 0.0, c.wave_over] };
            queue.write_buffer(&ubo, 0, bytemuck::bytes_of(&p));
            let mut enc = device.create_command_encoder(&Default::default());
            let (passes, copies) = encode_case(&mut enc, &pt, c, merged);
            PlayCopy { tex: pt.out.clone(), buf: rbuf.clone(), w: PW, h: PH, bpr }.encode(&mut enc);
            let sub = queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            rbuf.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            rx.recv().expect("recv").expect("map");
            let data = rbuf.slice(..).get_mapped_range().expect("range");
            let mut px = Vec::with_capacity((PW * PH * 4) as usize);
            for y in 0..PH {
                px.extend_from_slice(&data[(y * bpr) as usize..(y * bpr + PW * 4) as usize]);
            }
            drop(data);
            rbuf.unmap();
            (px, passes, copies)
        };

        let cases = [
            Case { name: "above_no_glass", eye_y: 12.0, wave_over: 0.0, has_glass: false, has_falls: false, expect_passes_saved: 4, expect_copies_saved: 3 },
            Case { name: "above_with_glass", eye_y: 12.0, wave_over: 0.0, has_glass: true, has_falls: false, expect_passes_saved: 2, expect_copies_saved: 1 },
            Case { name: "above_wave_over", eye_y: 0.5, wave_over: 0.25, has_glass: false, has_falls: false, expect_passes_saved: 3, expect_copies_saved: 3 },
            Case { name: "underwater_dome", eye_y: -3.0, wave_over: 0.0, has_glass: true, has_falls: false, expect_passes_saved: 2, expect_copies_saved: 2 },
            Case { name: "above_with_falls", eye_y: 12.0, wave_over: 0.0, has_glass: false, has_falls: true, expect_passes_saved: 4, expect_copies_saved: 4 },
        ];
        let mut baseline_open = Vec::new();
        for c in cases {
            let (px_old, p_old, c_old) = run_read(c, false);
            let (px_new, p_new, c_new) = run_read(c, true);
            assert!(px_new.iter().any(|&b| b > 0), "{}: output must be non-black", c.name);
            let diff_px = px_old.chunks_exact(4).zip(px_new.chunks_exact(4)).filter(|(a, b)| a != b).count();
            assert_eq!(diff_px, 0, "{}: Metal pixel diff = {diff_px} (expected 0)", c.name);
            assert_eq!(p_old - p_new, c.expect_passes_saved, "{}: passes {p_old}->{p_new}", c.name);
            assert_eq!(c_old - c_new, c.expect_copies_saved, "{}: copies {c_old}->{c_new}", c.name);
            if c.name == "above_no_glass" {
                assert!(p_old - p_new >= 2 && c_old - c_new >= 2);
                baseline_open = px_new;
            } else {
                assert_ne!(px_new, baseline_open, "{}: branch must produce distinct pixels vs above_no_glass", c.name);
            }
        }

        let bt = mk_targets(1280, 720);
        let bench_case = cases[0];
        let p = Params { cam_pos: [0.0, bench_case.eye_y, 0.0, 1.0], dome1: [0.0, 0.0, 0.0, bench_case.wave_over] };
        queue.write_buffer(&ubo, 0, bytemuck::bytes_of(&p));
        let run_timed = |merged: bool| -> (f64, f64, u32, u32) {
            let t0 = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            let (passes, copies) = encode_case(&mut enc, &bt, bench_case, merged);
            let cmd = enc.finish();
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let sub = queue.submit([cmd]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            (cpu_ms, gpu_ms, passes, copies)
        };
        for _ in 0..4 {
            let _ = run_timed(false);
            let _ = run_timed(true);
        }
        const RUNS: usize = 25;
        let (mut old_cpu, mut new_cpu, mut old_gpu, mut new_gpu) = (Vec::with_capacity(RUNS), Vec::with_capacity(RUNS), Vec::with_capacity(RUNS), Vec::with_capacity(RUNS));
        let (mut p_old, mut c_old, mut p_new, mut c_new) = (0, 0, 0, 0);
        for _ in 0..RUNS {
            let (oc, og, po, co) = run_timed(false);
            old_cpu.push(oc);
            old_gpu.push(og);
            p_old = po;
            c_old = co;
            let (nc, ng, pn, cn) = run_timed(true);
            new_cpu.push(nc);
            new_gpu.push(ng);
            p_new = pn;
            c_new = cn;
        }
        for v in [&mut old_cpu, &mut new_cpu, &mut old_gpu, &mut new_gpu] {
            v.sort_by(f64::total_cmp);
        }
        let mid = RUNS / 2;
        println!(
            "[#1055 Day-4 TBDR 1280x720] passes={p_old}->{p_new} (-{}), copies={c_old}->{c_new} (-{}) | cpu_p50={:.3}->{:.3} ms | gpu_p50={:.3}->{:.3} ms ({:.2}x) | 5/5 branches pixel_diffs=0",
            p_old - p_new,
            c_old - c_new,
            old_cpu[mid],
            new_cpu[mid],
            old_gpu[mid],
            new_gpu[mid],
            old_gpu[mid] / new_gpu[mid].max(0.001)
        );
    }

    #[test]
    fn day5_metal_moonshot_parity_and_falsification() {
        // 0. Verify TbdrPlan::skip_ao truth table across all branches.
        let p_open = TbdrPlan::build(false, 12.0, 0.0, false, false, false, false, true, false);
        let p_under = TbdrPlan::build(false, -3.0, 0.0, false, false, true, false, true, false);
        let p_wave = TbdrPlan::build(false, 0.5, 0.25, false, false, false, false, true, false);
        assert!(p_open.skip_ao(true, false));
        assert!(!p_open.skip_ao(false, false));
        assert!(!p_open.skip_ao(true, true));
        assert!(!p_under.skip_ao(true, false));
        assert!(!p_wave.skip_ao(true, false));

        let (device, queue) = headless_test_device();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("d5 clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (w, h) = (1280u32, 720u32);
        let mk_t = |label: &str, tw: u32, th: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let read_rgba8 = |tex: &wgpu::Texture, tw: u32, th: u32| -> Vec<u8> {
            let bpr = (tw * 4).div_ceil(256) * 256;
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("d5 read"),
                size: u64::from(bpr * th),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            PlayCopy { tex: tex.clone(), buf: rb.clone(), w: tw, h: th, bpr }.encode(&mut enc);
            let sub = queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            rb.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            rx.recv().expect("ch").expect("map");
            let data = rb.slice(..).get_mapped_range().expect("range");
            let mut px = Vec::with_capacity((tw * th * 4) as usize);
            for y in 0..th {
                px.extend_from_slice(&data[(y * bpr) as usize..(y * bpr + tw * 4) as usize]);
            }
            drop(data);
            rb.unmap();
            px
        };

        // ------------------------------------------------------------------
        // BET C: TbdrPlan::skip_ao Pass-Through Elision @ 1280x720 (0 pixel diffs)
        // ------------------------------------------------------------------
        let ao_wgsl = r#"
@group(0) @binding(0) var t_a: texture_2d<f32>;
@group(0) @binding(1) var s_clamp: sampler;
struct FOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> FOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    return FOut(vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0), vec2<f32>(x, y));
}
@fragment
fn fs_ao_noop(i: FOut) -> @location(0) vec4<f32> {
    let col = textureLoad(t_a, vec2<i32>(i.pos.xy), 0).rgb;
    return vec4<f32>(col, 1.0);
}
@fragment
fn fs_grade(i: FOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(t_a, s_clamp, i.uv, 0.0).rgb;
    let c = hdr * 0.8;
    let m = c / (vec3<f32>(1.0) + c);
    return vec4<f32>(clamp(m, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;
        let ao_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("d5 ao"),
            source: wgpu::ShaderSource::Wgsl(ao_wgsl.into()),
        });
        let ao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("d5 ao bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let ao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("d5 ao pl"),
            bind_group_layouts: &[Some(&ao_bgl)],
            immediate_size: 0,
        });
        let mk_ao_p = |ep: &str, fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(ep),
                layout: Some(&ao_pl),
                vertex: wgpu::VertexState { module: &ao_mod, entry_point: Some("vs_full"), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &ao_mod,
                    entry_point: Some(ep),
                    targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let p_ao_noop = mk_ao_p("fs_ao_noop", HDR);
        let p_ao_grade = mk_ao_p("fs_grade", OUT);
        let hdr_tex = mk_t("d5 hdr", w, h, HDR, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let hdr2_tex = mk_t("d5 hdr2", w, h, HDR, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let out_before = mk_t("d5 out before", w, h, OUT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
        let out_after = mk_t("d5 out after", w, h, OUT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
        let mut hdr_data = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                hdr_data.extend_from_slice(&[
                    half::f16::from_f32(0.35 + 2.5 * fx).to_bits(),
                    half::f16::from_f32(0.45 + 1.8 * fy).to_bits(),
                    half::f16::from_f32(0.65 + 0.9 * fx * fy).to_bits(),
                    half::f16::from_f32(1.0).to_bits(),
                ]);
            }
        }
        queue.write_texture(
            hdr_tex.as_image_copy(),
            bytemuck::cast_slice(&hdr_data),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let v_hdr = hdr_tex.create_view(&Default::default());
        let v_hdr2 = hdr2_tex.create_view(&Default::default());
        let v_out_before = out_before.create_view(&Default::default());
        let v_out_after = out_after.create_view(&Default::default());
        let bg_hdr = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("d5 bg hdr"),
            layout: &ao_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&v_hdr) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let bg_hdr2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("d5 bg hdr2"),
            layout: &ao_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&v_hdr2) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let run_rp = |enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup| {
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
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..3, 0..1);
        };
        {
            let mut enc = device.create_command_encoder(&Default::default());
            run_rp(&mut enc, &v_hdr2, &p_ao_noop, &bg_hdr);
            run_rp(&mut enc, &v_out_before, &p_ao_grade, &bg_hdr2);
            run_rp(&mut enc, &v_out_after, &p_ao_grade, &bg_hdr);
            let sub = queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
        }
        let px_ao_old = read_rgba8(&out_before, w, h);
        let px_ao_new = read_rgba8(&out_after, w, h);
        let ao_diff_px = px_ao_old.chunks_exact(4).zip(px_ao_new.chunks_exact(4)).filter(|(a, b)| a != b).count();
        assert_eq!(ao_diff_px, 0, "skip_ao pixel diff = {ao_diff_px}");

        const N_RUNS: usize = 35;
        let mid = N_RUNS / 2;
        let time_ao = |skip: bool| -> f64 {
            let t0 = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            if !skip {
                run_rp(&mut enc, &v_hdr2, &p_ao_noop, &bg_hdr);
                run_rp(&mut enc, &v_out_before, &p_ao_grade, &bg_hdr2);
            } else {
                run_rp(&mut enc, &v_out_after, &p_ao_grade, &bg_hdr);
            }
            let sub = queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            t0.elapsed().as_secs_f64() * 1000.0
        };
        for _ in 0..5 {
            let _ = time_ao(false);
            let _ = time_ao(true);
        }
        let (mut ao_old_g, mut ao_new_g) = (Vec::with_capacity(N_RUNS), Vec::with_capacity(N_RUNS));
        for _ in 0..N_RUNS {
            ao_old_g.push(time_ao(false));
            ao_new_g.push(time_ao(true));
        }
        ao_old_g.sort_by(f64::total_cmp);
        ao_new_g.sort_by(f64::total_cmp);
        println!(
            "[#1055 Day-5 Bet-C skip_ao 1280x720] 2-RP->1-RP (-14.7MB) | gpu_p50={:.3}->{:.3}ms ({:.2}x) | pixel_diffs={ao_diff_px}",
            ao_old_g[mid], ao_new_g[mid], ao_old_g[mid] / ao_new_g[mid].max(0.001)
        );

        // ------------------------------------------------------------------
        // BET A: StaticClusters::draw_frustum_only on 4096x4096 Near Shadow Cascade
        // ------------------------------------------------------------------
        let mut island = Mesh::new();
        // 24x24 grid of 120-tri buildings across 1200m x 1200m (~69,120 tris, ~576 clusters).
        let grid = 24i32;
        for gz in 0..grid {
            for gx in 0..grid {
                let cx = (gx - grid / 2) as f32 * 50.0;
                let cz = (gz - grid / 2) as f32 * 50.0;
                for sub in 0..40u32 {
                    let y = sub as f32 * 0.25;
                    let base = island.vertices.len() as u32;
                    let n = if (gx + gz) % 2 == 0 { [0.0, 0.0, 1.0] } else { [0.0, 0.0, -1.0] };
                    for (dx, dy, dz) in [(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (4.0, 0.4, 2.0), (0.0, 0.4, 2.0)] {
                        island.vertices.push(Vertex {
                            pos: [cx + dx, y + dy, cz + dz],
                            normal: n,
                            uv: [0.0, 0.0],
                            color: [1.0; 4],
                            mat: mat::PLASTER,
                            aux: 0.0,
                            wind: 0.0,
                            ao: 1.0,
                        });
                    }
                    island.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                }
            }
        }
        let clusters = StaticClusters::build(&island, None, true, "test-d5-");
        assert!(clusters.bounds.len() >= 100);
        // Verify zero-alloc `draw` predicate matches `cull_meshlets` identically!
        let cam_eye = Vec3::new(0.0, 18.0, 80.0);
        let cam_vp = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 0.25, 2000.0)
            * Mat4::look_at_rh(cam_eye, Vec3::ZERO, Vec3::Y);
        let cam_frustum = foreplay_render::pipeline::Frustum::from_view_projection(&cam_vp);
        let ref_vis = foreplay_render::meshlet::cull_meshlets(&clusters.bounds, &cam_frustum, cam_eye);
        let new_vis: Vec<usize> = clusters
            .bounds
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                cluster_in_frustum(&cam_frustum.planes, b.center, b.radius)
                    && !cluster_cone_backfacing(cam_eye, b.center, b.radius, b.axis, b.cutoff)
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(ref_vis, new_vis, "zero-alloc StaticClusters cull must match cull_meshlets exactly");

        let gpu_island = upload_mesh(&device, &island, "d5 island");
        let id_inst = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("d5 id"),
            contents: bytemuck::bytes_of(&InstanceRaw::identity()),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sun = sun_dir();
        let near_r = 65.0_f32;
        let near_back = 450.0_f32;
        let shadow_near = Mat4::orthographic_rh(-near_r, near_r, -near_r, near_r, 0.0, near_back + near_r * 3.0)
            * Mat4::look_at_rh(sun * near_back, Vec3::ZERO, Vec3::Y);

        let sh_wgsl = r#"
struct MatU { vp: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u: MatU;
@vertex
fn vs_sh(
    @location(0) pos: vec3<f32>,
    @location(8) m0: vec4<f32>,
    @location(9) m1: vec4<f32>,
    @location(10) m2: vec4<f32>,
    @location(11) m3: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    let m = mat4x4<f32>(m0, m1, m2, m3);
    return u.vp * (m * vec4<f32>(pos, 1.0));
}
"#;
        let sh_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("d5 sh"),
            source: wgpu::ShaderSource::Wgsl(sh_wgsl.into()),
        });
        let sh_ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("d5 sh ubo"),
            contents: bytemuck::bytes_of(&shadow_near.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let sh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("d5 sh bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let sh_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("d5 sh bg"),
            layout: &sh_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: sh_ubo.as_entire_binding() }],
        });
        let sh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("d5 sh pl"),
            bind_group_layouts: &[Some(&sh_bgl)],
            immediate_size: 0,
        });
        let sh_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("d5 sh pipe"),
            layout: Some(&sh_pl),
            vertex: wgpu::VertexState { module: &sh_mod, entry_point: Some("vs_sh"), buffers: &[Some(vlayout()), Some(ilayout())], compilation_options: Default::default() },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        // Shadow parity at 512x512 Depth32Float (bit-exact!).
        let read_depth = |size: u32, culled: bool| -> Vec<u32> {
            let dtex = mk_t("d5 sh d", size, size, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
            let dv = dtex.create_view(&Default::default());
            let bpr = (size * 4).div_ceil(256) * 256;
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("d5 d read"),
                size: u64::from(bpr * size),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("d5 sh"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &dv,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&sh_pipe);
                rp.set_bind_group(0, &sh_bg, &[]);
                if culled {
                    clusters.draw_frustum_only(&mut rp, &gpu_island, &id_inst, &shadow_near);
                } else {
                    draw(&mut rp, &gpu_island, &id_inst, 1);
                }
            }
            enc.copy_texture_to_buffer(
                dtex.as_image_copy(),
                wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(size) } },
                wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            );
            let sub = queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            rb.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            rx.recv().expect("ch").expect("map");
            let data = rb.slice(..).get_mapped_range().expect("range");
            let mut out = Vec::with_capacity((size * size) as usize);
            for y in 0..size {
                let row: &[u32] = bytemuck::cast_slice(&data[(y * bpr) as usize..(y * bpr + size * 4) as usize]);
                out.extend_from_slice(row);
            }
            drop(data);
            rb.unmap();
            out
        };
        let sh_old = read_depth(512, false);
        let sh_new = read_depth(512, true);
        let sh_non_one = sh_new.iter().filter(|&&b| b != 1.0_f32.to_bits()).count();
        assert!(sh_non_one > 1000, "shadow map must contain rasterized geometry, got {sh_non_one}");
        let sh_diffs = sh_old.iter().zip(sh_new.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(sh_diffs, 0, "Shadow frustum cluster cull depth diff = {sh_diffs}");

        // Shadow timing at 4096x4096 Depth32Float!
        let sh4k = mk_t("d5 sh 4k", SHADOW_SIZE, SHADOW_SIZE, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let sh4k_v = sh4k.create_view(&Default::default());
        let time_sh = |culled: bool| -> (f64, f64) {
            let t0 = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("d5 sh 4k"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &sh4k_v,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&sh_pipe);
                rp.set_bind_group(0, &sh_bg, &[]);
                if culled {
                    clusters.draw_frustum_only(&mut rp, &gpu_island, &id_inst, &shadow_near);
                } else {
                    draw(&mut rp, &gpu_island, &id_inst, 1);
                }
            }
            let cmd = enc.finish();
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let sub = queue.submit([cmd]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            (cpu_ms, t0.elapsed().as_secs_f64() * 1000.0)
        };
        for _ in 0..4 {
            let _ = time_sh(false);
            let _ = time_sh(true);
        }
        let (mut s_old_g, mut s_new_g) = (Vec::new(), Vec::new());
        for _ in 0..25 {
            s_old_g.push(time_sh(false).1);
            s_new_g.push(time_sh(true).1);
        }
        s_old_g.sort_by(f64::total_cmp);
        s_new_g.sort_by(f64::total_cmp);
        println!(
            "[#1055 Day-5 Bet-A ShadowNear 4096x4096] full->frustum_clusters | gpu_p50={:.3}->{:.3}ms ({:.2}x) | depth_diffs={sh_diffs}",
            s_old_g[12], s_new_g[12], s_old_g[12] / s_new_g[12].max(0.001)
        );

        // ------------------------------------------------------------------
        // WILD BET D FALSIFICATION: Merge terrain_depth (ColorWrites::EMPTY) into opaque @ 1280x720
        // ------------------------------------------------------------------
        let td_wgsl = r#"
struct TOut { @builtin(position) pos: vec4<f32>, @location(0) world: vec3<f32> };
@vertex
fn vs_grid(@builtin(vertex_index) vi: u32) -> TOut {
    let quad = vi / 6u;
    let c = vi % 6u;
    let gx = quad % 128u;
    let gy = quad / 128u;
    var ox = 0u;
    var oy = 0u;
    if (c == 1u || c == 2u || c == 4u) { ox = 1u; }
    if (c == 2u || c == 4u || c == 5u) { oy = 1u; }
    let x = (f32(gx + ox) / 128.0) * 2.0 - 1.0;
    let y = (f32(gy + oy) / 128.0) * 2.0 - 1.0;
    return TOut(vec4<f32>(x, y, 0.3 + 0.1 * sin(x * 3.0) * cos(y * 3.0), 1.0), vec3<f32>(x, y, 0.0));
}
@fragment
fn fs_color(i: TOut) -> @location(0) vec4<f32> {
    return vec4<f32>(0.2 + i.pos.z, 0.5 + 0.1 * i.world.x, 0.3, 1.0);
}
"#;
        let td_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("d5 td"),
            source: wgpu::ShaderSource::Wgsl(td_wgsl.into()),
        });
        let td_empty_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("d5 td empty"),
            source: wgpu::ShaderSource::Wgsl("@fragment fn fs_empty() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }".into()),
        });
        let td_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("d5 td pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let depth_ge = wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let p_td_sep = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("d5 td sep"),
            layout: Some(&td_pl),
            vertex: wgpu::VertexState { module: &td_mod, entry_point: Some("vs_grid"), buffers: &[], compilation_options: Default::default() },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(depth_ge.clone()),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let p_td_masked = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("d5 td masked"),
            layout: Some(&td_pl),
            vertex: wgpu::VertexState { module: &td_mod, entry_point: Some("vs_grid"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &td_empty_mod,
                entry_point: Some("fs_empty"),
                targets: &[Some(wgpu::ColorTargetState { format: OUT, blend: None, write_mask: wgpu::ColorWrites::empty() })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(depth_ge.clone()),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let p_td_col = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("d5 td col"),
            layout: Some(&td_pl),
            vertex: wgpu::VertexState { module: &td_mod, entry_point: Some("vs_grid"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &td_mod,
                entry_point: Some("fs_color"),
                targets: &[Some(wgpu::ColorTargetState { format: OUT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(depth_ge),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let td_col_sep = mk_t("d5 td col sep", w, h, OUT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
        let td_col_mrg = mk_t("d5 td col mrg", w, h, OUT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
        let td_dep = mk_t("d5 td dep", w, h, DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let td_hv_sep = td_col_sep.create_view(&Default::default());
        let td_hv_mrg = td_col_mrg.create_view(&Default::default());
        let td_dv = td_dep.create_view(&Default::default());
        let verts = 128u32 * 128 * 6;
        let encode_td = |enc: &mut wgpu::CommandEncoder, merged: bool| {
            if merged {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("d5 td merged"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &td_hv_mrg,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &td_dv,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&p_td_masked);
                rp.draw(0..verts, 0..1);
                rp.set_pipeline(&p_td_col);
                rp.draw(0..verts, 0..1);
            } else {
                {
                    let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("d5 td sep1"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &td_dv,
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    rp.set_pipeline(&p_td_sep);
                    rp.draw(0..verts, 0..1);
                }
                {
                    let mut rp = opaque_pass(&mut *enc, &td_hv_sep, &td_dv, true, "d5 td sep2");
                    rp.set_pipeline(&p_td_col);
                    rp.draw(0..verts, 0..1);
                }
            }
        };
        // Exact 0-pixel-diff parity check for Wild Bet D (cross-module vs_grid + fs_empty ColorWrites::empty()).
        {
            let mut enc = device.create_command_encoder(&Default::default());
            encode_td(&mut enc, false);
            encode_td(&mut enc, true);
            let sub = queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
        }
        let td_px_sep = read_rgba8(&td_col_sep, w, h);
        let td_px_mrg = read_rgba8(&td_col_mrg, w, h);
        let td_diffs = td_px_sep.chunks_exact(4).zip(td_px_mrg.chunks_exact(4)).filter(|(a, b)| a != b).count();
        assert_eq!(td_diffs, 0, "Merged terrain_depth ColorWrites::empty() pixel diff = {td_diffs}");

        let time_td = |merged: bool| -> f64 {
            let t0 = std::time::Instant::now();
            let mut enc = device.create_command_encoder(&Default::default());
            encode_td(&mut enc, merged);
            let sub = queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None });
            t0.elapsed().as_secs_f64() * 1000.0
        };
        for _ in 0..5 {
            let _ = time_td(false);
            let _ = time_td(true);
        }
        let (mut td_sep_g, mut td_mrg_g) = (Vec::new(), Vec::new());
        for _ in 0..35 {
            td_sep_g.push(time_td(false));
            td_mrg_g.push(time_td(true));
        }
        td_sep_g.sort_by(f64::total_cmp);
        td_mrg_g.sort_by(f64::total_cmp);
        println!(
            "[#1055 Day-5 WildBet-D TerrainDepth 1280x720] sep_2RP->merged_ColorWritesEmpty (-7.38MB) | gpu_p50={:.3}->{:.3}ms ({:.2}x) | pixel_diffs={td_diffs}",
            td_sep_g[mid], td_mrg_g[mid], td_sep_g[mid] / td_mrg_g[mid].max(0.001)
        );
    }
}
