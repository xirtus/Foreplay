// SPDX-License-Identifier: MPL-2.0
//! Draws a building with Tessera: every part is one instance, and its material is worked out in
//! the shader from the place in the board it was cut from, so a broken edge shows the inside.
//!
//! Tessera is Y up and the building is Z up: (x, y, z) becomes (x, z, -y).

#[cfg(feature = "brickwork")]
pub mod brickwork;
pub mod debris;
#[cfg(feature = "collapse")]
pub mod disaster;
#[cfg(feature = "collapse")]
pub mod gas;
#[cfg(feature = "collapse")]
mod giant;
mod land;
mod litter;
mod shapes;

use crate::ground::Ground;
use crate::model::{Building, ItemKind, RoomKind};
use crate::assembly::Material;
use crate::parts::{Part, PartKind};
use bevy_math::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_tessera_scatter::{
    ScatterCamera, ScatterError, ScatterInstance, ScatterLight, ScatterOptions, ScatterOutput, ScatterPrototype, ScatterRenderer,
    SunShadow, camera,
};
use wgpu::util::DeviceExt;

/// The material number that tells the shader a part has a shape of its own.
const OWN: u32 = 7;
const PARTS_WGSL: &str = include_str!("../../shaders/parts.wgsl");
const LIGHT_WGSL: &str = include_str!("../../shaders/light.wgsl");
const TONE_WGSL: &str = include_str!("../../shaders/tone.wgsl");
const SCENE_WGSL: &str = include_str!("../../shaders/scene.wgsl");
/// What Tessera writes: which part, which shape and whether the face is a broken one.
const IDS_WGSL: &str = r"
struct GBufferOut { @location(0) id: vec2u, @location(1) normal: vec4f };
fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
    return GBufferOut(vec2u(s.seed + 1u, s.material | select(0u, 256u, s.aux > 0.5)), vec4f(n, s.a));
}
";
/// The land has one look; its shape and the height along a blade go in its place.
const LAND_WGSL: &str = r"
struct GBufferOut { @location(0) id: vec2u, @location(1) normal: vec4f };
fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
    return GBufferOut(vec2u(s.seed + 1u, s.material), vec4f(n, s.aux));
}
";
const GLASS_WGSL: &str = r"
struct GBufferOut { @location(0) normal: vec4f };
fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut { return GBufferOut(vec4f(n, s.a)); }
";
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const IDS: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SUN_SIZE: u32 = 4096;
const SKY_SIZE: u32 = 1024;
/// Directions the sky is looked at from.
const SKY_VIEWS: u32 = 16;
/// Bytes of a [`Look`].
const LOOK: u64 = 128;
/// Most window sills and eaves that rain runs down from.
const MAX_STREAKS: usize = 256;
const MAX_ROOMS: usize = 512;

/// Building space (Z up) to picture space (Y up).
#[must_use]
pub fn up(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, -p.y)
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Look {
    paint: [f32; 3],
    material: u32,
    half: [f32; 3],
    seed: u32,
    offset: [f32; 3],
    burn: f32,
    size: [f32; 3],
    wet: f32,
    turn: [f32; 4],
    center: [f32; 3],
    wear: f32,
    /// Where the part was when the building stood: rain and dirt stay with it.
    home: [f32; 3],
    pad: f32,
    home_turn: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Scene {
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    sun_dir: [f32; 4],
    sun: [f32; 4],
    sky: [f32; 4],
    horizon: [f32; 4],
    size: [f32; 4],
    ball: [f32; 4],
    fill: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct RoomLight {
    lo: [f32; 4],
    hi: [f32; 4],
    tint: [f32; 4],
}

/// What a part looks like besides where it is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct State {
    /// 0 untouched, 1 burnt through.
    pub burn: f32,
    /// Glow of hot parts, 0 to 1.
    pub glow: f32,
    pub wet: f32,
    /// Scuffed, chipped and dirty, 0 to 1.
    pub wear: f32,
    pub selected: bool,
    pub hidden: bool,
    /// Sides where it broke off, two bits per axis of the part: -X, +X, -Y, +Y, -Z, +Z.
    pub broken: u8,
}

/// Where the eye is, in building space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub at: Vec3,
    pub target: Vec3,
    /// Vertical field of view, degrees.
    pub fov: f32,
}

/// Time of day.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Daylight {
    /// Towards the sun, in building space.
    pub sun: Vec3,
    pub sun_colour: Vec3,
    pub sky: Vec3,
    pub horizon: Vec3,
    pub exposure: f32,
    /// How bright the lamps are.
    pub lamps: f32,
    /// Share of light lost per metre.
    pub haze: f32,
}

impl Default for Daylight {
    fn default() -> Self {
        Self {
            sun: Vec3::new(-0.69, -0.537, 0.485),
            sun_colour: Vec3::new(6.0, 4.5, 3.05),
            sky: Vec3::new(0.20, 0.38, 0.78),
            horizon: Vec3::new(0.84, 0.80, 0.76),
            exposure: 0.60,
            lamps: 1.0,
            haze: 0.0009,
        }
    }
}

/// The lit picture before it is toned, for those who draw more into it.
#[derive(Debug)]
pub struct Lit<'a> {
    pub colour: &'a wgpu::TextureView,
    pub depth: &'a wgpu::TextureView,
    /// What every pixel's surface reflects, and which way it faces (Y up).
    pub albedo: &'a wgpu::TextureView,
    pub normal: &'a wgpu::TextureView,
    pub camera: &'a ScatterCamera,
    pub sun_vp: [[f32; 4]; 4],
    pub sun_map: &'a wgpu::TextureView,
    pub day: &'a Daylight,
}

struct Targets {
    size: (u32, u32),
    samples: u32,
    albedo: wgpu::TextureView,
    normal: wgpu::TextureView,
    depth: wgpu::TextureView,
    glass: wgpu::TextureView,
    glass_depth: wgpu::TextureView,
    hdr: wgpu::TextureView,
    picture: wgpu::Texture,
    ids: wgpu::TextureView,
    face: wgpu::TextureView,
    skin_bind: wgpu::BindGroup,
    light_bind: wgpu::BindGroup,
    tone_bind: wgpu::BindGroup,
}

/// Room lamps, and how many ceiling lights feed each.
struct Lamps {
    rooms: Vec<RoomLight>,
}

/// Draws one site: buildings, ground and loose pieces.
pub struct Painter {
    solid: ScatterRenderer,
    glass: ScatterRenderer,
    /// How many shapes of their own the parts have.
    own: usize,
    /// The ground and what grows on it, for the footprint it was made for.
    land: Option<(Ground, ScatterRenderer)>,
    #[cfg(feature = "collapse")]
    giant: Option<giant::Giant>,
    looks: wgpu::Buffer,
    skin: wgpu::RenderPipeline,
    /// Part number to its place in the solid or glass list.
    place: Vec<(bool, u32)>,
    homes: Vec<Home>,
    streaks: wgpu::Buffer,
    litter_buf: wgpu::Buffer,
    /// Dust and crumbs around what has fallen, and the crumbs' own renderer.
    litter: Option<(litter::Litter, ScatterRenderer)>,
    ground: usize,
    light: wgpu::RenderPipeline,
    tone: wgpu::RenderPipeline,
    scene: wgpu::Buffer,
    tone_set: wgpu::Buffer,
    sun_vp: wgpu::Buffer,
    sky_buf: wgpu::Buffer,
    rooms_buf: wgpu::Buffer,
    sun_map: wgpu::TextureView,
    sky_layers: Vec<wgpu::TextureView>,
    sky_maps: wgpu::TextureView,
    compare: wgpu::Sampler,
    lamps: Lamps,
    ball: (Vec3, f32),
    /// Sky maps still to be drawn, and the next one when they are drawn in turns.
    stale: u32,
    turn: u32,
    targets: Option<Targets>,
}

impl std::fmt::Debug for Painter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Painter").field("solid", &self.solid).field("glass", &self.glass).finish_non_exhaustive()
    }
}

/// A building's parts, and the shapes some of them have of their own, for
/// [`Painter::set_shapes`]. A town house comes with its brickwork; should that fail, the house
/// behind it is what you get.
#[must_use]
pub fn dressed(b: &crate::model::Building) -> (crate::parts::Frame, Vec<ScatterPrototype>) {
    #[cfg(feature = "brickwork")]
    if b.usage == crate::model::Usage::Townhouse
        && let Ok(t) = brickwork::build(b, &mut brickwork::recipe::Scene::default())
    {
        return (t.frame, t.shapes);
    }
    (crate::frame::build(b, crate::frame::Detail::for_building(b)), Vec::new())
}

/// Which broken shape stands in for a part, and how the shape is turned to fit it: the
/// building-space axes of the part that the shape's X, Y and Z lie along.
fn shape_of(p: &Part, s: &State) -> (u32, [Vec3; 3]) {
    let plain = [Vec3::X, Vec3::Y, Vec3::Z];
    let burnt = s.burn > 0.55;
    let whole = if p.own > 0 { shapes::COUNT + p.own - 1 } else { p.shape as u32 };
    if s.broken == 0 && s.wear < 0.25 && !burnt || !matches!(p.shape, crate::parts::Shape::Box) {
        return (whole, plain);
    }
    let pick = p.board.seed ^ (p.center.x * 64.0) as i32 as u32;
    let h = p.half;
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| h[b].total_cmp(&h[a]));
    let [long, mid, thin] = order;
    let at = |axis: usize, positive: usize| s.broken >> (2 * axis + positive) & 1 == 1;
    if p.material == Material::Insulation {
        let (x, y) = (plain[long], plain[mid]);
        return (shapes::WOOL + pick % 2, [x, y, x.cross(y)]);
    }
    if p.material == Material::Brick && h[long] < 0.16 {
        // most bricks live through a fall with chipped corners, some snap, a few are crushed
        let x = plain[long] * if pick & 1 == 0 { 1.0 } else { -1.0 };
        let shape = match pick / 2 % 20 {
            0..=12 => shapes::BRICK + pick / 64 % 4,
            13..=17 => shapes::BAT + pick / 64 % 3,
            _ => shapes::CHUNK + pick / 64 % 3,
        };
        return (shape, [x, plain[mid], x.cross(plain[mid])]);
    }
    if h[mid] > 3.0 * h[thin] {
        // sides counted round the sheet; turn until they match one that was made
        let sides = [(long, 1), (mid, 1), (long, 0), (mid, 0)];
        let axis = |k: usize| plain[sides[k % 4].0] * if sides[k % 4].1 == 1 { 1.0 } else { -1.0 };
        for turn in 0..4 {
            let mask = (0..4).fold(0u32, |m, k| m | u32::from(burnt || at(sides[(k + turn) % 4].0, sides[(k + turn) % 4].1)) << k);
            if let Some(n) = shapes::TORN.iter().position(|&t| t == mask) {
                let (x, y) = (axis(turn), axis(turn + 1));
                return (shapes::SHEET + 2 * n as u32 + pick % 2, [x, y, x.cross(y)]);
            }
        }
        return (whole, plain);
    }
    if burnt && h[long] > 1.6 * h[mid] && p.material.burns() {
        let x = plain[long];
        return (shapes::CHAR + pick % 3, [x, plain[mid], x.cross(plain[mid])]);
    }
    if h[long] > 1.6 * h[mid] && (at(long, 0) || at(long, 1)) {
        let x = plain[long] * if at(long, 1) { 1.0 } else { -1.0 };
        let both = u32::from(at(long, 0) && at(long, 1));
        return (shapes::STICK + 2 * both + pick % 2, [x, plain[mid], x.cross(plain[mid])]);
    }
    if matches!(p.material, Material::Concrete | Material::Brick | Material::Slate) { (shapes::CHUNK + pick % 3, plain) } else { (whole, plain) }
}

fn instance(p: &Part, seed: u32, s: &State) -> ScatterInstance {
    let r = Mat3::from_quat(p.rotation);
    let (proto, axes) = shape_of(p, s);
    let k = if s.hidden { 0.0 } else { 1.0 };
    // a building axis e turns to `up(r * e)`
    let c = axes.map(|a| up(r * a) * (p.half.dot(a.abs()) * k));
    let t = up(p.center);
    let row = |i: usize| [c[0][i], c[1][i], c[2][i], t[i]];
    ScatterInstance { m: [row(0), row(1), row(2)], proto, seed, a: s.glow, sat: 0.0 }
}

/// Where a part stood, and whether rain reached it there.
#[derive(Clone, Copy, Debug, Default)]
struct Home {
    at: Vec3,
    turn: bevy_math::Quat,
    outside: bool,
}

impl Home {
    fn of(b: &Building, p: &Part) -> Self {
        let q = [f64::from(p.center.x), f64::from(p.center.y)];
        let outside = match p.kind {
            PartKind::Siding => true,
            PartKind::RoofSheet => p.material == Material::Shingle,
            PartKind::Trim | PartKind::WindowFrame | PartKind::DoorLeaf | PartKind::Masonry | PartKind::Foundation | PartKind::Mullion => {
                b.storeys.first().is_some_and(|s| !s.outlines.iter().any(|o| crate::model::inside(o, q)))
            }
            _ => false,
        };
        Self { at: p.center, turn: p.rotation, outside }
    }
}

/// Lines rain drips from: two ends in plan, height, how dirty.
fn streaks(b: &Building) -> Vec<[f32; 8]> {
    let mut out = Vec::new();
    for st in &b.storeys {
        for w in st.walls.iter().filter(|w| w.is_exterior()) {
            let side = if w.sides[0].is_some() { -1.0 } else { 1.0 } * w.assembly.thickness() * 0.5;
            for o in w.openings.iter().filter(|o| o.style.is_window()) {
                let reach = o.width * 0.5 + 0.09;
                let (p, q) = (w.at(o.along - reach, side), w.at(o.along + reach, side));
                out.push([p[0] as f32, p[1] as f32, q[0] as f32, q[1] as f32, (st.elevation + o.sill - 0.03) as f32, 1.0, 0.0, 0.0]);
            }
        }
    }
    out.truncate(MAX_STREAKS);
    out
}

fn look(p: &Part, s: &State, home: &Home) -> Look {
    let laid = matches!(p.kind, PartKind::FloorFinish | PartKind::Ceiling | PartKind::RoofSheet);
    let flags = if laid { 0x800 } else { 0 } | if s.selected { 0x400 } else { 0 } | if home.outside { 0x1000 } else { 0 };
    Look {
        paint: p.paint,
        material: p.material as u32 | flags,
        half: p.half.into(),
        seed: p.board.seed,
        offset: p.board.offset.into(),
        burn: s.burn,
        size: if p.board.size == Vec3::ZERO { p.half * 2.0 } else { p.board.size }.into(),
        wet: s.wet,
        turn: p.rotation.into(),
        center: p.center.into(),
        wear: s.wear,
        home: home.at.into(),
        pad: 0.0,
        home_turn: home.turn.into(),
    }
}

/// The two that draw parts: everything solid, and panes.
fn renderers(dev: &wgpu::Device, protos: &[ScatterPrototype]) -> Result<(ScatterRenderer, ScatterRenderer), ScatterError> {
    let options = ScatterOptions {
        output: ScatterOutput::GBuffer(&[IDS, HDR]),
        depth_format: DEPTH,
        depth_view_format: DEPTH,
        depth_views: 1 + SKY_VIEWS,
        extra_layout: None,
    };
    let solid = ScatterRenderer::with_options(dev, protos, IDS_WGSL, &options)?;
    let options = ScatterOptions { output: ScatterOutput::GBuffer(&[HDR]), depth_views: 0, ..options };
    Ok((solid, ScatterRenderer::with_options(dev, protos, GLASS_WGSL, &options)?))
}

/// A mesh made to fill the cube from -1 to 1, as a part's own shape has to; the part's `half` and
/// `center` bring it back to size. Also returns the middle and half size it had.
#[must_use]
pub fn fitted(p: &ScatterPrototype) -> (ScatterPrototype, Vec3, Vec3) {
    let points = || p.lods.iter().take(1).flat_map(|l| &l.vertices).map(|v| Vec3::from(v.pos));
    let (lo, hi) = points().fold((Vec3::MAX, Vec3::MIN), |(l, h), v| (l.min(v), h.max(v)));
    let (mid, half) = ((lo + hi) * 0.5, ((hi - lo) * 0.5).max(Vec3::splat(5e-4)));
    let mut out = ScatterPrototype { lods: p.lods.clone(), material: OWN, two_sided: p.two_sided };
    for v in out.lods.iter_mut().flat_map(|l| &mut l.vertices) {
        v.pos = ((Vec3::from(v.pos) - mid) / half).into();
        v.normal = (Vec3::from(v.normal) * half).normalize_or(Vec3::Z).into();
        // no face of it is a broken one
        v.aux = 1.0;
    }
    (out, mid, half)
}

impl Painter {
    /// Gives parts shapes of their own, see [`Part::own`]; each must fill the cube from -1 to 1,
    /// see [`fitted`]. Takes the place of those given before; call [`Self::set`] afterwards.
    ///
    /// # Errors
    /// When the graphics card has no room for them.
    pub fn set_shapes(&mut self, dev: &wgpu::Device, own: &[ScatterPrototype]) -> Result<(), ScatterError> {
        let protos: Vec<_> = shapes::prototypes().into_iter().chain(own.iter().cloned()).collect();
        (self.solid, self.glass) = renderers(dev, &protos)?;
        self.own = own.len();
        self.targets = None;
        Ok(())
    }

    /// Device limits a site of `parts` parts needs.
    #[must_use]
    pub fn limits(parts: usize) -> wgpu::Limits {
        let bytes = (parts as u64 * LOOK * 2).max(128 << 20);
        wgpu::Limits {
            max_storage_buffer_binding_size: bytes,
            max_buffer_size: bytes.max(256 << 20),
            max_bind_groups: 4,
            ..Default::default()
        }
    }

    pub fn new(dev: &wgpu::Device) -> Result<Self, ScatterError> {
        let protos = shapes::prototypes();
        let (solid, glass) = renderers(dev, &protos)?;
        let light = full_screen(dev, "hometown light", &format!("{SCENE_WGSL}\n{LIGHT_WGSL}"), &[HDR]);
        let skin = format!("{SCENE_WGSL}\n{}\n{PARTS_WGSL}", matsynth::solid::SOLID_WGSL);
        let skin = full_screen(dev, "hometown materials", &skin, &[HDR, HDR]);
        let tone = full_screen(dev, "hometown tone", TONE_WGSL, &[wgpu::TextureFormat::Rgba8Unorm]);
        let buffer = |label, size, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (uniform, storage) = (wgpu::BufferUsages::UNIFORM, wgpu::BufferUsages::STORAGE);
        let looks = buffer("hometown looks", LOOK, storage);
        let map = |size, layers| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("hometown depth map"),
                size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let sky = map(SKY_SIZE, SKY_VIEWS);
        let sky_layers = (0..SKY_VIEWS)
            .map(|i| {
                sky.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        Ok(Self {
            skin,
            looks,
            place: Vec::new(),
            homes: Vec::new(),
            litter_buf: buffer("hometown litter", (16 + 4 * litter::SIDE * litter::SIDE) as u64, storage),
            litter: None,
            streaks: buffer("hometown streaks", 16 + 32 * MAX_STREAKS as u64, storage),
            ground: 0,
            scene: buffer("hometown scene", size_of::<Scene>() as u64, uniform),
            tone_set: buffer("hometown tone", 16, uniform),
            sun_vp: buffer("hometown sun", 64, uniform),
            sky_buf: buffer("hometown sky", 80 * u64::from(SKY_VIEWS), storage),
            rooms_buf: buffer("hometown rooms", (MAX_ROOMS * size_of::<RoomLight>()) as u64, storage),
            sun_map: map(SUN_SIZE, 1).create_view(&Default::default()),
            sky_layers,
            sky_maps: sky.create_view(&Default::default()),
            compare: dev.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                compare: Some(wgpu::CompareFunction::LessEqual),
                ..Default::default()
            }),
            lamps: Lamps { rooms: Vec::new() },
            ball: (Vec3::ZERO, 30.0),
            stale: SKY_VIEWS,
            turn: 0,
            targets: None,
            solid,
            glass,
            own: 0,
            land: None,
            #[cfg(feature = "collapse")]
            giant: None,
            light,
            tone,
        })
    }

    /// Loads all parts of a building, with the ground around it.
    pub fn set(
        &mut self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        b: &Building,
        parts: &[Part],
        state: impl Fn(usize) -> State,
    ) -> Result<(), ScatterError> {
        let (lo, hi, top) = b.extent();
        let (lo, hi) = (Vec3::new(lo[0] as f32, lo[1] as f32, 0.0), Vec3::new(hi[0] as f32, hi[1] as f32, top as f32));
        self.ball = ((lo + hi) * 0.5, (hi - lo).length() * 0.5 + 6.0);
        let (mut solid, mut glass) = (Vec::new(), Vec::new());
        self.place.clear();
        self.homes.clear();
        let runs = streaks(b);
        queue.write_buffer(&self.streaks, 0, bytemuck::cast_slice(&[runs.len() as u32, 0, 0, 0]));
        queue.write_buffer(&self.streaks, 16, bytemuck::cast_slice(&runs));
        let mut looks = Vec::with_capacity(parts.len() + 8);
        for (i, p) in parts.iter().enumerate() {
            let s = state(i);
            let is_glass = p.material == Material::Glass;
            let list = if is_glass { &mut glass } else { &mut solid };
            self.place.push((is_glass, list.len() as u32));
            list.push(instance(p, i as u32, &s));
            let home = Home::of(b, p);
            looks.push(look(p, &s, &home));
            self.homes.push(home);
        }
        self.ground = looks.len();
        let ground = Ground::around(b);
        // number `self.ground` is the land itself
        looks.push(look(&Part { half: Vec3::ONE, paint: crate::parts::BARE, ..Default::default() }, &State::default(), &Home::default()));
        for p in ground.paving() {
            solid.push(instance(&p, looks.len() as u32, &State::default()));
            looks.push(look(&p, &State::default(), &Home { at: p.center, turn: p.rotation, outside: true }));
        }
        if self.land.as_ref().is_none_or(|l| l.0 != ground) {
            let options = ScatterOptions {
                output: ScatterOutput::GBuffer(&[IDS, HDR]),
                depth_format: DEPTH,
                depth_view_format: DEPTH,
                depth_views: 0,
                extra_layout: None,
            };
            let r = ScatterRenderer::with_options(dev, &land::prototypes(&ground), LAND_WGSL, &options)?;
            self.land = Some((ground, r));
        }
        if let Some((g, r)) = &mut self.land {
            r.set_instances(dev, &land::instances(g, self.ground as u32))?;
            let clean = litter::Litter::new(g);
            queue.write_buffer(&self.litter_buf, 0, &clean.bytes());
        }
        self.litter = None;
        // any board may break into any broken shape
        let mut room = vec![0; shapes::STICK as usize];
        room.resize(shapes::COUNT as usize, solid.len() as u32);
        room.resize(room.len() + self.own, 0);
        self.solid.set_instances_with_room(dev, &solid, &room)?;
        self.glass.set_instances(dev, &glass)?;
        self.looks = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hometown looks"),
            contents: bytemuck::cast_slice(&looks),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.targets = None;
        self.set_lamps(queue, b, |_, _| 1.0);
        self.stale = SKY_VIEWS;
        Ok(())
    }

    /// Lamp light of every room; `alive` is the share of its lamps that still burn.
    pub fn set_lamps(&mut self, queue: &wgpu::Queue, b: &Building, alive: impl Fn(usize, crate::model::Id) -> f32) {
        self.lamps.rooms.clear();
        for (s, st) in b.storeys.iter().enumerate() {
            for r in &st.rooms {
                let lit = r.items.iter().any(|i| matches!(i.kind, ItemKind::CeilingLight | ItemKind::Lamp));
                let k = alive(s, r.id);
                if !lit || k <= 0.0 || self.lamps.rooms.len() == MAX_ROOMS {
                    continue;
                }
                let (a, z) = r.bounds();
                let floor = st.elevation as f32;
                let ceiling = (st.elevation + st.height) as f32 - 0.05;
                // Y up: y of the building turns to -z
                // reach a little into the walls, for window frames
                let e = 0.07;
                let lo = [a[0] as f32 - e, floor - 0.03, -z[1] as f32 - e, ceiling - 0.3];
                let warm = matches!(r.kind, RoomKind::Living | RoomKind::Bedroom | RoomKind::HotelRoom | RoomKind::Dining);
                let tint = if warm { [1.0, 0.80, 0.56, 0.0] } else { [1.0, 0.94, 0.84, 0.0] };
                self.lamps.rooms.push(RoomLight { lo, hi: [z[0] as f32 + e, ceiling + 0.05, -a[1] as f32 + e, k], tint });
            }
        }
        queue.write_buffer(&self.rooms_buf, 0, bytemuck::cast_slice(&self.lamps.rooms));
    }

    /// Lamps, and the light of flames in every room; a fire puts the room's lamps out.
    #[cfg(feature = "collapse")]
    pub fn set_fire_light(&mut self, queue: &wgpu::Queue, b: &Building, fire: &crate::fire::Fire, time: f32) {
        self.set_lamps(queue, b, |_, _| 1.0);
        for (k, r) in self.lamps.rooms.iter_mut().enumerate() {
            let (lo, hi) = (Vec3::new(r.lo[0], -r.hi[2], r.lo[1]), Vec3::new(r.hi[0], -r.lo[2], r.hi[1]));
            let power: f32 = fire.flames.iter().filter(|f| f.at.cmpgt(lo).all() && f.at.cmplt(hi).all()).map(|f| f.power).sum();
            let hot = fire.room(lo, hi);
            let lamps = 1.0 - ((hot - 150.0) / 250.0).clamp(0.0, 1.0);
            let area = (hi.x - lo.x) * (hi.y - lo.y);
            let glow = (power / area / 60.0).min(3.0);
            let t = time * 9.0 + k as f32 * 2.7;
            let flicker = 0.85 + 0.1 * t.sin() + 0.08 * (t * 2.3).sin() + 0.05 * (t * 5.1).sin();
            let sum = lamps + glow * flicker;
            let mix = glow * flicker / sum.max(1e-3);
            for (c, fire) in r.tint.iter_mut().zip([1.0, 0.36, 0.07]) {
                *c += (fire - *c) * mix;
            }
            r.hi[3] = sum;
        }
        queue.write_buffer(&self.rooms_buf, 0, bytemuck::cast_slice(&self.lamps.rooms));
    }

    /// Sends the parts named in `changed`, which must be those given to [`Self::set`].
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        parts: &[Part],
        changed: impl IntoIterator<Item = u32>,
        state: impl Fn(usize) -> State,
    ) -> Result<(), ScatterError> {
        // neighbours travel together
        let mut run: Vec<ScatterInstance> = Vec::new();
        let mut from = (false, 0u32);
        for i in changed {
            let s = state(i as usize);
            let p = &parts[i as usize];
            let at = self.place[i as usize];
            if at != (from.0, from.1 + run.len() as u32) {
                self.renderer(from.0).move_instances(queue, from.1, &run)?;
                run.clear();
                from = at;
            }
            run.push(instance(p, i, &s));
            queue.write_buffer(&self.looks, u64::from(i) * LOOK, bytemuck::bytes_of(&look(p, &s, &self.homes[i as usize])));
        }
        self.renderer(from.0).move_instances(queue, from.1, &run)?;
        // a few directions of the sky each frame
        self.stale = self.stale.max(3);
        Ok(())
    }

    /// Dirties the ground around `fallen` parts and lays crumbs there. For ten thousand parts
    /// this takes 6 ms on a cloud core, and 17 ms when the crumbs are laid anew, so call it a few
    /// times a second.
    ///
    /// # Errors
    /// When the graphics card has no room for the crumbs.
    pub fn litter<'a>(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, fallen: impl Iterator<Item = &'a Part>) -> Result<(), ScatterError> {
        let Some((ground, _)) = &self.land else { return Ok(()) };
        if self.litter.is_none() {
            let options = ScatterOptions {
                output: ScatterOutput::GBuffer(&[IDS, HDR]),
                depth_format: DEPTH,
                depth_view_format: DEPTH,
                depth_views: 0,
                extra_layout: None,
            };
            let r = ScatterRenderer::with_options(dev, &litter::prototypes(), LAND_WGSL, &options)?;
            self.litter = Some((litter::Litter::new(ground), r));
        }
        let Some((l, r)) = &mut self.litter else { return Ok(()) };
        l.fall(fallen);
        if let Some(crumbs) = l.crumbs(self.ground as u32) {
            r.set_instances(dev, &crumbs)?;
            queue.write_buffer(&self.litter_buf, 0, &l.bytes());
        }
        Ok(())
    }

    /// Puts a creature in the scene; no bones takes it out.
    #[cfg(feature = "collapse")]
    pub fn set_creature(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, bones: &[crate::creature::Bone]) {
        self.giant.get_or_insert_with(|| giant::Giant::new(dev)).set(queue, bones);
    }

    /// Draws every sky direction again on the next picture instead of a few.
    pub fn refresh_sky(&mut self) {
        self.stale = SKY_VIEWS;
    }

    fn renderer(&self, glass: bool) -> &ScatterRenderer {
        if glass { &self.glass } else { &self.solid }
    }

    fn sky_dir(i: u32) -> Vec3 {
        // even over the half ball, none quite level
        let z = (i as f32 + 0.5) / SKY_VIEWS as f32;
        let a = i as f32 * 2.399_963_2 + 0.4;
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * a.cos(), z.max(0.06), r * a.sin()).normalize()
    }

    /// Draws a picture `size` pixels large, each pixel from `samples` by `samples` points.
    /// `extra` may add its own draws (dust, sparks) over the lit picture.
    pub fn draw(
        &mut self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
        samples: u32,
        eye: &Eye,
        day: &Daylight,
        extra: &mut dyn FnMut(&mut wgpu::CommandEncoder, &Lit),
    ) -> &wgpu::Texture {
        if self.targets.as_ref().is_none_or(|t| t.size != size || t.samples != samples) {
            self.targets = Some(self.make_targets(dev, size, samples));
        }
        let Some(t) = &self.targets else { unreachable!("made above") };
        let (w, h) = (size.0 * samples, size.1 * samples);
        let at = up(eye.at);
        let cam = camera::look_at(at.into(), up(eye.target).into(), eye.fov.to_radians(), w, h, 0.05, 900.0);
        let sun = up(day.sun).normalize();
        let shadow = SunShadow { center: up(self.ball.0).into(), radius: self.ball.1, reach: self.ball.1 * 1.6, softness: 0.05 };
        let sun_vp = camera::sun_ortho(&shadow, sun.into(), SUN_SIZE);
        let inv = bevy_math::Mat4::from_cols_array_2d(&cam.view_proj).inverse();
        let e = day.exposure;
        let day_sum = day.sky * 0.7 + day.sun_colour * sun.y.max(0.0) * 0.55;
        let scene = Scene {
            inv_view_proj: inv.to_cols_array_2d(),
            eye: at.extend(1.0 / cam.proj_scale).into(),
            sun_dir: sun.extend(shadow.softness / (2.0 * shadow.radius)).into(),
            sun: day.sun_colour.extend(2.0 * shadow.radius / SUN_SIZE as f32).into(),
            sky: day.sky.extend(e).into(),
            horizon: day.horizon.extend(day.haze).into(),
            size: [w as f32, h as f32, SKY_VIEWS as f32, self.lamps.rooms.len() as f32],
            ball: up(self.ball.0).extend(self.ball.1).into(),
            fill: (day_sum * Vec3::new(0.105, 0.10, 0.09)).extend(day.lamps).into(),
        };
        queue.write_buffer(&self.scene, 0, bytemuck::bytes_of(&scene));
        queue.write_buffer(&self.sun_vp, 0, bytemuck::bytes_of(&sun_vp));
        queue.write_buffer(&self.tone_set, 0, bytemuck::cast_slice(&[e, samples as f32, 0.0, 0.0]));

        let mut enc = dev.create_command_encoder(&Default::default());
        let light = ScatterLight::default();
        self.solid.encode_cull(queue, &mut enc, &cam, &light);
        self.glass.encode_cull(queue, &mut enc, &cam, &light);
        if let Some((_, l)) = &self.land {
            l.encode_cull(queue, &mut enc, &cam, &light);
        }
        if let Some((_, l)) = &self.litter {
            l.encode_cull(queue, &mut enc, &cam, &light);
        }
        let map_cam = |vp, size: u32, r: f32| ScatterCamera {
            view_proj: vp,
            position: (up(self.ball.0) + Vec3::Y * 1.0e4).into(),
            // pixels per metre of the map, as if seen from far away
            proj_scale: size as f32 / (2.0 * r) * 1.0e4,
        };
        self.solid.encode_cull_view(queue, &mut enc, 1, &map_cam(sun_vp, SUN_SIZE, shadow.radius), 0.0);
        #[cfg(feature = "collapse")]
        if let Some(g) = &self.giant {
            g.prepare(queue, false, &cam.view_proj, (w, h));
            g.prepare(queue, true, &sun_vp, (SUN_SIZE, SUN_SIZE));
        }
        depth_pass(&mut enc, &self.sun_map, |p| {
            self.solid.draw_depth(p, 1);
            #[cfg(feature = "collapse")]
            if let Some(g) = &self.giant {
                g.draw(p, true);
            }
        });
        for _ in 0..self.stale {
            let i = self.turn;
            self.turn = (self.turn + 1) % SKY_VIEWS;
            let d = Self::sky_dir(i);
            let vp = camera::sun_ortho(&shadow, d.into(), SKY_SIZE);
            let mut data = [0f32; 20];
            data[..16].copy_from_slice(bytemuck::cast_slice(&vp));
            data[16..].copy_from_slice(&[d.x, d.y, d.z, 2.0 / SKY_VIEWS as f32]);
            queue.write_buffer(&self.sky_buf, 80 * u64::from(i), bytemuck::cast_slice(&data));
            self.solid.encode_cull_view(queue, &mut enc, 2 + i, &map_cam(vp, SKY_SIZE, shadow.radius), 0.0);
            depth_pass(&mut enc, &self.sky_layers[i as usize], |p| self.solid.draw_depth(p, 2 + i));
        }
        self.stale = 0;
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hometown parts"),
                color_attachments: &[Some(clear(&t.ids)), Some(clear(&t.face))],
                depth_stencil_attachment: Some(clear_depth(&t.depth)),
                ..Default::default()
            });
            self.solid.draw(&mut pass);
            if let Some((_, l)) = &self.land {
                l.draw(&mut pass);
            }
            if let Some((_, l)) = &self.litter {
                l.draw(&mut pass);
            }
            #[cfg(feature = "collapse")]
            if let Some(g) = &self.giant {
                g.draw(&mut pass, false);
            }
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hometown glass"),
                color_attachments: &[Some(clear(&t.glass))],
                depth_stencil_attachment: Some(clear_depth(&t.glass_depth)),
                ..Default::default()
            });
            self.glass.draw(&mut pass);
        }
        screen_pass(&mut enc, &[&t.albedo, &t.normal], &self.skin, &t.skin_bind);
        screen_pass(&mut enc, &[&t.hdr], &self.light, &t.light_bind);
        extra(&mut enc, &Lit { colour: &t.hdr, depth: &t.depth, albedo: &t.albedo, normal: &t.normal, camera: &cam, sun_vp, sun_map: &self.sun_map, day });
        let out = t.picture.create_view(&Default::default());
        screen_pass(&mut enc, &[&out], &self.tone, &t.tone_bind);
        queue.submit([enc.finish()]);
        &t.picture
    }

    fn make_targets(&self, dev: &wgpu::Device, size: (u32, u32), samples: u32) -> Targets {
        let texture = |k: u32, format, usage| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("hometown target"),
                size: wgpu::Extent3d { width: size.0 * k, height: size.1 * k, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | usage,
                view_formats: &[],
            })
        };
        let none = wgpu::TextureUsages::empty();
        let view = |format| texture(samples, format, none).create_view(&Default::default());
        let (albedo, normal, glass, hdr) = (view(HDR), view(HDR), view(HDR), view(HDR));
        let (ids, face) = (view(IDS), view(HDR));
        let (depth, glass_depth) = (view(DEPTH), view(DEPTH));
        let tex = wgpu::BindingResource::TextureView;
        let skin_bind = bind(
            dev,
            &self.skin.get_bind_group_layout(0),
            &[self.scene.as_entire_binding(), self.looks.as_entire_binding(), tex(&ids), tex(&face), tex(&depth), self.streaks.as_entire_binding(), self.litter_buf.as_entire_binding()],
        );
        let light_bind = bind(
            dev,
            &self.light.get_bind_group_layout(0),
            &[
                self.scene.as_entire_binding(),
                tex(&albedo),
                tex(&normal),
                tex(&depth),
                tex(&glass),
                tex(&glass_depth),
                tex(&self.sun_map),
                tex(&self.sky_maps),
                wgpu::BindingResource::Sampler(&self.compare),
                self.sky_buf.as_entire_binding(),
                self.rooms_buf.as_entire_binding(),
                self.sun_vp.as_entire_binding(),
            ],
        );
        let tone_bind =
            bind(dev, &self.tone.get_bind_group_layout(0), &[tex(&hdr), self.tone_set.as_entire_binding()]);
        let picture = texture(1, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::COPY_SRC);
        Targets { size, samples, albedo, normal, depth, glass, glass_depth, hdr, picture, ids, face, skin_bind, light_bind, tone_bind }
    }

    /// Instances and memory, for tools.
    #[must_use]
    pub fn stats(&self) -> [foreplay_tessera_scatter::ScatterStats; 2] {
        [self.solid.stats(), self.glass.stats()]
    }
}


fn bind(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, all: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<_> =
        (0..).zip(all).map(|(binding, r)| wgpu::BindGroupEntry { binding, resource: r.clone() }).collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

fn full_screen(dev: &wgpu::Device, label: &str, wgsl: &str, formats: &[wgpu::TextureFormat]) -> wgpu::RenderPipeline {
    let targets: Vec<_> = formats.iter().map(|&f| Some(f.into())).collect();
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn clear(view: &wgpu::TextureView) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
    }
}

fn clear_depth(view: &wgpu::TextureView) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
        stencil_ops: None,
    }
}

fn depth_pass(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, f: impl FnOnce(&mut wgpu::RenderPass<'_>)) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("hometown depth map"),
        depth_stencil_attachment: Some(clear_depth(view)),
        ..Default::default()
    });
    f(&mut pass);
}

fn screen_pass(enc: &mut wgpu::CommandEncoder, out: &[&wgpu::TextureView], line: &wgpu::RenderPipeline, group: &wgpu::BindGroup) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("hometown screen"),
        color_attachments: &out.iter().map(|v| Some(clear(v))).collect::<Vec<_>>(),
        ..Default::default()
    });
    pass.set_pipeline(line);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

/// Reads an RGBA8 picture back.
#[must_use]
pub fn read_back(dev: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let row = (w * 4).next_multiple_of(256);
    let b = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &b,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        t.size(),
    );
    queue.submit([enc.finish()]);
    b.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
    let Ok(v) = b.slice(..).get_mapped_range() else { return Vec::new() };
    v.chunks(row as usize).flat_map(|r| r[..w as usize * 4].iter().copied()).collect()
}
