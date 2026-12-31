// SPDX-License-Identifier: MPL-2.0
//! The picture of a [`World`]: its land, everything on it, wild grass, water, sun and sky.
//!
//! Things are drawn by Tessera scatter in two heaps. One holds the patch that is being changed,
//! the other all the rest, so a moving slider never sends more than its own patch.

use crate::map::{Map, Soil, TILE};
use crate::stock;
use crate::world::{Planted, World, matrix};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use foreplay_bouquet::{Areas, Grown, Matter, Part, PatchId, Shape, SlotKey};
use foreplay_quarry::ROCK_LOOK_WGSL;
use foreplay_reef::REEF_LOOK_WGSL;
use foreplay_soil::SOIL_LOOK_WGSL;
use foreplay_tessera_scatter::{
    ScatterCamera, ScatterError, ScatterInstance, ScatterLight, ScatterLod, ScatterOptions, ScatterOutput,
    ScatterPrototype, ScatterRenderer, ScatterVertex, SunShadow, Sway, camera, frustum_planes, Wind,
};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// The finished picture.
pub const PICTURE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SUN_SIZE: u32 = 2048;
/// Sun near, sun far, and straight from above.
const SUNS: u32 = 3;
const CHUNK: usize = 64;
/// Cells along the edge picture of the chosen patch.
const MASK: usize = 192;
/// Cells along the picture of the areas.
const AREAS: usize = 512;

/// From where one looks.
#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub at: Vec3,
    pub target: Vec3,
    /// Height of the view in degrees.
    pub fov: f32,
}

impl Eye {
    /// The line of sight through a point of the picture, both 0 to 1 from its upper left corner.
    #[must_use]
    pub fn ray(&self, at: Vec2, aspect: f32) -> Vec3 {
        let f = (self.target - self.at).normalize_or(Vec3::NEG_Z);
        let r = f.cross(Vec3::Y).normalize_or(Vec3::X);
        let u = r.cross(f);
        let t = (self.fov.to_radians() * 0.5).tan();
        (f + r * (at.x * 2.0 - 1.0) * t * aspect + u * (1.0 - at.y * 2.0) * t).normalize()
    }
}

/// Sun and sky, linear.
#[derive(Clone, Copy, Debug)]
pub struct Daylight {
    /// Towards the sun.
    pub to_sun: Vec3,
    pub sun: Vec3,
    pub sky: Vec3,
    pub horizon: Vec3,
    /// Share of the light lost to haze in a metre.
    pub haze: f32,
    pub exposure: f32,
}

impl Daylight {
    /// The light of a clear day at an hour from 5 to 21.
    #[must_use]
    pub fn at(hour: f32) -> Self {
        let t = ((hour - 5.0) / 16.0).clamp(0.02, 0.98);
        let a = t * std::f32::consts::PI;
        let up = a.sin() * 0.92;
        let to_sun = Vec3::new(-a.cos(), up.max(0.05), 0.42).normalize();
        // low sun is redder and weaker, and leaves more to the sky
        let low = (1.0 - to_sun.y / 0.55).clamp(0.0, 1.0);
        let red = low * low;
        Self {
            to_sun,
            sun: Vec3::new(3.1, 2.8, 2.35).lerp(Vec3::new(2.9, 1.35, 0.50), red),
            sky: Vec3::new(0.24, 0.42, 0.80).lerp(Vec3::new(0.20, 0.27, 0.48), red),
            horizon: Vec3::new(0.62, 0.74, 0.88).lerp(Vec3::new(0.85, 0.55, 0.36), red),
            haze: 0.00045,
            exposure: 0.62 + 0.40 * red,
        }
    }
}

/// The ring under the pointer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Ring {
    #[default]
    None,
    Paint(Vec2, f32),
    Erase(Vec2, f32),
}

/// What is lit up.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Marks {
    pub under_pointer: Option<(PatchId, SlotKey)>,
    pub chosen: Option<(PatchId, SlotKey)>,
}

/// Everything one picture needs beside the world.
#[derive(Clone, Copy, Debug)]
pub struct Shot {
    pub size: (u32, u32),
    /// Each pixel from this many by this many points.
    pub samples: u32,
    pub eye: Eye,
    pub day: Daylight,
    pub ring: Ring,
    /// For wind and waves.
    pub seconds: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Scene {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    sun_vp: [[[f32; 4]; 4]; SUNS as usize],
    eye: [f32; 4],
    sun_dir: [f32; 4],
    sun: [f32; 4],
    sky: [f32; 4],
    horizon: [f32; 4],
    size: [f32; 4],
    map: [f32; 4],
    brush: [f32; 4],
    mask: [f32; 4],
    areas: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkinRow {
    dye: [f32; 4],
    what: [u32; 4],
    how: [f32; 4],
}

/// One heap of things on the graphics card.
struct Heap {
    draw: ScatterRenderer,
    skins: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// The shapes it holds, to see whether they are the same again.
    shapes: Vec<(usize, usize, Look)>,
    instances: Vec<ScatterInstance>,
    /// Which instances each thing is made of, in order.
    whose: Vec<((PatchId, SlotKey), Range<u32>)>,
}

/// Look table index of a skin.
type Look = u32;

fn look_of(name: &str) -> Look {
    match name {
        "rock" => 1,
        "reef" => 2,
        "turf" => 3,
        _ => 0,
    }
}

fn material() -> String {
    [include_str!("../shaders/scene.wgsl"), ROCK_LOOK_WGSL, REEF_LOOK_WGSL, include_str!("../shaders/things.wgsl")].concat()
}

/// A shape for the graphics card. Each level is used until its triangles get smaller than a pixel
/// and a half.
fn prototype(part: &Part, material: u32) -> Option<ScatterPrototype> {
    let mut last = f32::INFINITY;
    let mut lods: Vec<ScatterLod> = Vec::new();
    for l in part.lods.iter().filter(|l| l.indices.len() > 2) {
        let min_px = (1.5 * (l.indices.len() as f32 / 3.0).sqrt()).min(last * 0.7);
        last = min_px;
        lods.push(ScatterLod {
            vertices: l
                .vertices
                .iter()
                .map(|v| ScatterVertex { pos: v.pos, normal: v.normal, uv: v.uv, aux: v.aux })
                .collect(),
            indices: l.indices.clone(),
            min_px,
        });
    }
    // the last one goes on until it is a speck
    let end = lods.last_mut()?;
    end.min_px = end.min_px.min(1.3);
    Some(ScatterPrototype { lods, material, two_sided: part.two_sided })
}

/// Mean light of the painted colours, for changing them without losing light and dark.
fn mean_light(part: &Part) -> f32 {
    let Some(l) = part.lods.last().filter(|l| !l.vertices.is_empty()) else { return 1.0 };
    let sum: f32 = l.vertices.iter().map(|v| v.uv[0] * 0.2126 + v.uv[1] * 0.7152 + v.aux * 0.0722).sum();
    sum / l.vertices.len() as f32
}

fn row(part: &Part, dye: Option<[f32; 3]>) -> SkinRow {
    let s = &part.skin;
    let c = dye.or(s.colour);
    SkinRow {
        dye: c.map_or([0.0; 4], |c| [c[0], c[1], c[2], 1.0]),
        what: [look_of(s.look), s.code, 0, 0],
        how: [s.rough, s.glow, mean_light(part), 0.0],
    }
}

impl Heap {
    fn new(dev: &wgpu::Device, wgsl: &str, layout: &wgpu::BindGroupLayout, scene: &wgpu::Buffer) -> Result<Self, ScatterError> {
        let nothing = ScatterPrototype {
            lods: vec![ScatterLod { vertices: vec![ScatterVertex::default(); 3], indices: vec![0, 1, 2], min_px: 0.0 }],
            material: 0,
            two_sided: false,
        };
        let options = ScatterOptions {
            output: ScatterOutput::GBuffer(&[HDR, HDR]),
            depth_format: DEPTH,
            depth_view_format: DEPTH,
            depth_views: SUNS,
            extra_layout: Some(layout),
        };
        let draw = ScatterRenderer::with_options(dev, &[nothing], wgsl, &options)?;
        let (skins, bind) = Self::skins(dev, layout, scene, &[SkinRow::zeroed()]);
        Ok(Self { draw, skins, bind, shapes: Vec::new(), instances: Vec::new(), whose: Vec::new() })
    }

    fn skins(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, scene: &wgpu::Buffer, rows: &[SkinRow]) -> (wgpu::Buffer, wgpu::BindGroup) {
        let b = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("florist skins"),
            contents: bytemuck::cast_slice(rows),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let g = bind(dev, layout, &[b.as_entire_binding(), scene.as_entire_binding()]);
        (b, g)
    }

    fn set(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout, scene: &wgpu::Buffer, all: &[&Planted]) -> Result<(), ScatterError> {
        self.set_with_seeds(dev, queue, layout, scene, all, None)
    }

    fn set_with_seeds(
        &mut self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        scene: &wgpu::Buffer,
        all: &[&Planted],
        seeds: Option<&[u32]>,
    ) -> Result<(), ScatterError> {
        // each shape once in each colour
        let mut known: HashMap<(usize, usize, [u32; 4]), Option<u32>> = HashMap::new();
        let (mut shapes, mut parts, mut rows, mut sways) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut instances: Vec<ScatterInstance> = Vec::new();
        let mut whose: Vec<((PatchId, SlotKey), Range<u32>)> = Vec::new();
        for p in all {
            let models: Vec<Vec<Option<u32>>> = p
                .models()
                .iter()
                .map(|m| {
                    let shape = Arc::as_ptr(&m.grown) as usize;
                    m.grown
                        .parts
                        .iter()
                        .enumerate()
                        .map(|(i, part)| {
                            let dye = m.dyes.get(i).copied().flatten();
                            let tone = dye.map_or([0; 4], |c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), 1]);
                            *known.entry((shape, i, tone)).or_insert_with(|| {
                                if part.seats.is_empty() || part.lods.iter().all(|l| l.indices.len() < 3) {
                                    return None;
                                }
                                let id = parts.len() as u32;
                                shapes.push((shape, i, look_of(part.skin.look)));
                                parts.push(part);
                                rows.push(row(part, dye));
                                let k = part.skin.sway;
                                // a stem bends as an arc, so its top moves by half the bend times its height squared
                                sways.push(Sway { bend: k * 2.0 / m.grown.height.max(0.2).powi(2), shake: k * 0.12 });
                                Some(id)
                            })
                        })
                        .collect()
                })
                .collect();
            for s in p.stands() {
                if s.place.size <= 0.0 {
                    continue;
                }
                let m = &p.models()[s.model as usize];
                let base = matrix(&s.place);
                let own = (s.place.key ^ (s.place.key >> 32)) as u32;
                let from = instances.len() as u32;
                for (part, id) in m.grown.parts.iter().zip(&models[s.model as usize]) {
                    let Some(proto) = *id else { continue };
                    for seat in &part.seats {
                        let sm = Mat4::from_cols_array_2d(&[seat.m[0], seat.m[1], seat.m[2], [0.0, 0.0, 0.0, 1.0]]).transpose();
                        let r = (base * sm).transpose();
                        instances.push(ScatterInstance {
                            m: [r.x_axis.into(), r.y_axis.into(), r.z_axis.into()],
                            proto,
                            seed: seat.seed ^ own,
                            // no two quite alike
                            a: seat.tint + ((own >> 8 & 255) as f32 / 255.0 - 0.5) * 0.14,
                            sat: 0.0,
                        });
                    }
                }
                whose.push(((p.id, s.place.key), from..instances.len() as u32));
            }
        }
        if parts.is_empty() {
            instances.clear();
        } else if shapes == self.shapes {
            queue.write_buffer(&self.skins, 0, bytemuck::cast_slice(&rows));
        } else {
            let protos: Vec<_> = parts.iter().enumerate().filter_map(|(i, p)| prototype(p, i as u32)).collect();
            self.draw.set_prototypes(dev, &protos)?;
            (self.skins, self.bind) = Self::skins(dev, layout, scene, &rows);
            self.shapes = shapes;
        }
        if let Some(seeds) = seeds {
            for (inst, &seed) in instances.iter_mut().zip(seeds) {
                inst.seed = seed;
            }
        }
        self.draw.set_instances(dev, &instances)?;
        if !parts.is_empty() {
            self.draw.set_sway(queue, &sways)?;
        }
        self.instances = instances;
        whose.sort_unstable_by_key(|w| w.0);
        self.whose = whose;
        Ok(())
    }

    fn mark(&mut self, queue: &wgpu::Queue, who: (PatchId, SlotKey), mark: f32) {
        let from = self.whose.partition_point(|w| w.0 < who);
        for (_, r) in self.whose[from..].iter().take_while(|w| w.0 == who) {
            let all = &mut self.instances[r.start as usize..r.end as usize];
            all.iter_mut().for_each(|i| i.sat = mark);
            // the range is one of its own, so it is there
            let _ = self.draw.move_instances(queue, r.start, all);
        }
    }
}

struct Targets {
    size: (u32, u32),
    samples: u32,
    albedo: wgpu::TextureView,
    normal: wgpu::TextureView,
    depth: wgpu::TextureView,
    hdr: wgpu::TextureView,
    picture: wgpu::Texture,
    light: wgpu::BindGroup,
    tone: wgpu::BindGroup,
}

/// Draws worlds.
pub struct Painter {
    layout: wgpu::BindGroupLayout,
    scene: wgpu::Buffer,
    /// The patch in hand and those that follow the viewer, and the rest.
    live: Heap,
    rest: Heap,
    turf: Heap,
    turf_kinds: Vec<Arc<Grown>>,
    /// Where the grass was laid out.
    turf_at: Option<Vec2>,
    held: Vec<usize>,
    settled: Vec<usize>,
    marks: Marks,
    ground: wgpu::RenderPipeline,
    ground_depth: wgpu::RenderPipeline,
    ground_bind: Option<wgpu::BindGroup>,
    ground_depth_bind: Option<wgpu::BindGroup>,
    cells: Option<(usize, wgpu::Buffer)>,
    /// Lowest and highest point of each chunk.
    chunks: Vec<[f32; 2]>,
    map: Option<Arc<Map>>,
    views: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    mask: wgpu::Buffer,
    mask_at: [f32; 4],
    areas: wgpu::Buffer,
    areas_at: [f32; 4],
    light: wgpu::RenderPipeline,
    tone: wgpu::RenderPipeline,
    tone_set: wgpu::Buffer,
    sun_layers: Vec<wgpu::TextureView>,
    sun_maps: wgpu::TextureView,
    compare: wgpu::Sampler,
    targets: Option<Targets>,
}

impl std::fmt::Debug for Painter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Painter").field("things", &(self.live.instances.len() + self.rest.instances.len())).finish_non_exhaustive()
    }
}

fn near_radius(eye: &Eye) -> f32 {
    (eye.at.distance(eye.target) * 1.1).clamp(9.0, 90.0)
}

impl Painter {
    /// What the graphics card must be able to do; ask for as much of it as it has.
    #[must_use]
    pub fn limits() -> wgpu::Limits {
        wgpu::Limits {
            max_storage_buffer_binding_size: 2_000_000_000,
            max_buffer_size: 2_000_000_000,
            max_storage_buffers_per_shader_stage: 10,
            ..wgpu::Limits::default()
        }
    }

    /// # Errors
    /// When the graphics card cannot take the shaders or their buffers.
    pub fn new(dev: &wgpu::Device) -> Result<Self, ScatterError> {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("florist skins"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(1, wgpu::BufferBindingType::Uniform),
            ],
        });
        let buffer = |label, size, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let scene = buffer("florist scene", size_of::<Scene>() as u64, wgpu::BufferUsages::UNIFORM);
        let tone_set = buffer("florist tone", 16, wgpu::BufferUsages::UNIFORM);
        let mask = buffer("florist mask", (MASK * MASK * 4) as u64, wgpu::BufferUsages::STORAGE);
        let areas = buffer("florist areas", (AREAS * AREAS * 4) as u64, wgpu::BufferUsages::STORAGE);
        let wgsl = material();
        let heap = || Heap::new(dev, &wgsl, &layout, &scene);
        // each builds its own shaders, which takes a while, so all at once
        let (live, rest, turf) = std::thread::scope(|s| {
            let all = [(); 3].map(|()| s.spawn(heap));
            all.map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
        }).into();
        let (live, rest, turf) = (live?, rest?, turf?);

        let head = include_str!("../shaders/scene.wgsl");
        let module = |label, text: String| {
            dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(text.into()) })
        };
        let land = module("florist ground", [head, ROCK_LOOK_WGSL, SOIL_LOOK_WGSL, include_str!("../shaders/ground.wgsl")].concat());
        let ground = ground_line(dev, &land, true);
        let ground_depth = ground_line(dev, &land, false);
        let light = module("florist light", [head, include_str!("../shaders/light.wgsl")].concat());
        let light = full_screen(dev, "florist light", &light, HDR);
        let tone = module("florist tone", [head, include_str!("../shaders/tone.wgsl")].concat());
        let tone = full_screen(dev, "florist tone", &tone, PICTURE);

        let views = (0..=SUNS)
            .map(|i| {
                let b = buffer("florist view", 64, wgpu::BufferUsages::UNIFORM);
                let line = if i == 0 { &ground } else { &ground_depth };
                let g = bind(dev, &line.get_bind_group_layout(1), &[b.as_entire_binding()]);
                (b, g)
            })
            .collect();
        let sun = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("florist sun"),
            size: wgpu::Extent3d { width: SUN_SIZE, height: SUN_SIZE, depth_or_array_layers: SUNS },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sun_layers = (0..SUNS)
            .map(|i| {
                sun.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let sun_maps = sun.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let compare = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("florist sun"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        Ok(Self {
            layout,
            scene,
            live,
            rest,
            turf,
            turf_kinds: stock::turf::clumps().into_iter().map(Arc::new).collect(),
            turf_at: None,
            held: Vec::new(),
            settled: Vec::new(),
            marks: Marks::default(),
            ground,
            ground_depth,
            ground_bind: None,
            ground_depth_bind: None,
            cells: None,
            chunks: Vec::new(),
            map: None,
            views,
            mask,
            mask_at: [0.0; 4],
            areas,
            areas_at: [0.0; 4],
            light,
            tone,
            tone_set,
            sun_layers,
            sun_maps,
            compare,
            targets: None,
        })
    }

    /// Takes over a world. `in_hand` is the patch that is being changed.
    ///
    /// # Errors
    /// When the graphics card has no room for it.
    pub fn set_world(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, world: &World, in_hand: Option<PatchId>) -> Result<(), ScatterError> {
        if self.map.as_ref().is_none_or(|m| !Arc::ptr_eq(m, &world.map)) {
            self.set_ground(dev, queue, &world.map);
        }
        let (mine, others): (Vec<&Arc<Planted>>, Vec<_>) = world.planted.iter().partition(|p| Some(p.id) == in_hand || p.partly);
        let same = |all: &[&Arc<Planted>]| all.iter().map(|p| Arc::as_ptr(p) as usize).collect::<Vec<_>>();
        let (a, b) = (same(&mine), same(&others));
        if a != self.held {
            let all: Vec<&Planted> = mine.iter().map(|p| &***p).collect();
            self.live.set(dev, queue, &self.layout, &self.scene, &all)?;
        }
        if b != self.settled {
            let all: Vec<&Planted> = others.iter().map(|p| &***p).collect();
            self.rest.set(dev, queue, &self.layout, &self.scene, &all)?;
        }
        if a != self.held || b != self.settled {
            self.turf_at = None;
            (self.held, self.settled) = (a, b);
            let marks = std::mem::take(&mut self.marks);
            self.set_marks(queue, marks);
        }
        Ok(())
    }

    /// Lights things up.
    pub fn set_marks(&mut self, queue: &wgpu::Queue, marks: Marks) {
        if marks == self.marks {
            return;
        }
        let old = std::mem::replace(&mut self.marks, marks);
        for h in [&mut self.live, &mut self.rest] {
            for (who, k) in [(old.under_pointer, 0.0), (old.chosen, 0.0), (marks.under_pointer, 1.0), (marks.chosen, 2.0)] {
                if let Some(w) = who {
                    h.mark(queue, w, k);
                }
            }
        }
    }

    /// Draws the edge of a shape on the ground, or none.
    pub fn set_edge(&mut self, queue: &wgpu::Queue, shape: Option<(&Shape, f32)>) {
        let Some((s, wider, [lo, hi])) = shape.and_then(|(s, w)| Some((s, w, s.bounds()?))) else {
            self.mask_at = [0.0; 4];
            return;
        };
        if matches!(s, Shape::Spots(_)) {
            self.mask_at = [0.0; 4];
            return;
        }
        let pad = 1.5 + wider.max(0.0);
        let (lo, hi) = (lo - pad, hi + pad);
        let cell = (hi - lo).max_element() / (MASK - 1) as f32;
        // a line is made smooth only once
        let curve = s.curve(0.5);
        let own;
        let s = if let Shape::Line { width, .. } = s {
            own = Shape::Painted(vec![foreplay_bouquet::Stroke { points: curve, radius: width * 0.5, amount: 1.0, erase: false }]);
            &own
        } else {
            s
        };
        let d: Vec<f32> = (0..MASK * MASK)
            .map(|i| s.edge(lo + Vec2::new((i % MASK) as f32, (i / MASK) as f32) * cell) - wider)
            .collect();
        queue.write_buffer(&self.mask, 0, bytemuck::cast_slice(&d));
        self.mask_at = [lo.x, lo.y, cell, MASK as f32];
    }

    /// Tints the ground around a place with the areas painted there, or shows none of them.
    pub fn set_areas(&mut self, queue: &wgpu::Queue, shown: Option<(&Areas, Vec2, f32)>) {
        let Some((areas, mid, wide)) = shown.filter(|s| !s.0.all.is_empty()) else {
            self.areas_at = [0.0; 4];
            return;
        };
        let cell = wide / (AREAS - 1) as f32;
        // whole cells, so that nothing swims while one moves
        let lo = ((mid - wide * 0.5) / cell).round() * cell;
        let hi = lo + wide;
        let near: Vec<_> = areas.all.iter().filter(|a| a.bounds[0].cmplt(hi).all() && a.bounds[1].cmpgt(lo).all()).map(|a| (a, stock::areas::sign(&a.kind).1)).collect();
        let mut dots = vec![0u32; AREAS * AREAS];
        for (a, colour) in near {
            let on = |v: Vec2| ((v - lo) / cell).clamp(Vec2::ZERO, Vec2::splat((AREAS - 1) as f32));
            let (from, to) = (on(a.bounds[0]).floor().as_uvec2(), on(a.bounds[1]).ceil().as_uvec2());
            for z in from.y..=to.y {
                for x in from.x..=to.x {
                    let much = a.at(lo + Vec2::new(x as f32, z as f32) * cell);
                    if much > 0.0 {
                        // the last one that was painted is seen, and a weak one is pale
                        let q = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 255.0) as u32;
                        dots[z as usize * AREAS + x as usize] = q(colour[0]) | q(colour[1]) << 8 | q(colour[2]) << 16 | ((((0.35 + 0.65 * much) * 255.0) as u32 * u32::from(much > 0.02)) << 24);
                    }
                }
            }
        }
        queue.write_buffer(&self.areas, 0, bytemuck::cast_slice(&dots));
        self.areas_at = [lo.x, lo.y, cell, AREAS as f32];
    }

    fn set_ground(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, map: &Arc<Map>) {
        let pack = |t: &[Soil]| -> Vec<[u32; 2]> {
            t.iter()
                .map(|s| {
                    let q = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 127.0).round() as u32;
                    let matter = match s.matter {
                        Matter::Soil => 0,
                        Matter::Sand => 1,
                        Matter::Rock => 2,
                        Matter::Gravel => 3,
                        Matter::Snow => 4,
                        Matter::Way => 5,
                    };
                    let c = s.colour;
                    [s.height.to_bits(), q(c[0]) | q(c[1]) << 7 | q(c[2]) << 14 | matter << 21 | ((s.grass.clamp(0.0, 1.0) * 255.0) as u32) << 24]
                })
                .collect()
        };
        let tiles = map.tiles();
        // only what is not as it was goes to the graphics card
        let old = self.map.take().filter(|m| m.side == map.side);
        let new: Vec<bool> = tiles.iter().enumerate().map(|(i, t)| old.as_ref().is_none_or(|m| !Arc::ptr_eq(&m.tiles()[i], t))).collect();
        let bytes = TILE * TILE * size_of::<[u32; 2]>();
        if self.cells.as_ref().is_none_or(|c| c.0 != tiles.len()) {
            let b = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("florist land"),
                size: (tiles.len() * bytes) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let all = [self.scene.as_entire_binding(), b.as_entire_binding(), self.mask.as_entire_binding(), self.areas.as_entire_binding()];
            self.ground_bind = Some(bind(dev, &self.ground.get_bind_group_layout(0), &all));
            self.ground_depth_bind = Some(bind(dev, &self.ground_depth.get_bind_group_layout(0), &all[..2]));
            self.cells = Some((tiles.len(), b));
        }
        if let Some((_, b)) = &self.cells {
            for (i, t) in tiles.iter().enumerate().filter(|(i, _)| new[*i]) {
                queue.write_buffer(b, (i * bytes) as u64, bytemuck::cast_slice(&pack(t)));
            }
        }
        let (n, along) = ((map.side - 1).div_ceil(CHUNK), map.side.div_ceil(TILE));
        let before = std::mem::take(&mut self.chunks);
        self.chunks = (0..n * n)
            .map(|i| {
                let (cx, cz) = (i % n, i / n);
                // its last row and column belong to the next tiles
                let touched = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().any(|(x, z)| cx + x < along && cz + z < along && new[(cz + z) * along + cx + x]);
                if let Some(b) = before.get(i).filter(|_| !touched) {
                    return *b;
                }
                let mut b = [f32::MAX, f32::MIN];
                for z in cz * CHUNK..=((cz + 1) * CHUNK).min(map.side - 1) {
                    for x in cx * CHUNK..=((cx + 1) * CHUNK).min(map.side - 1) {
                        let h = map.soil(x, z).height;
                        b = [b[0].min(h), b[1].max(h)];
                    }
                }
                b
            })
            .collect();
        self.map = Some(map.clone());
        self.turf_at = None;
    }

    /// The land seen from a camera.
    fn draw_ground(&self, pass: &mut wgpu::RenderPass<'_>, vp: &[[f32; 4]; 4], eye: Vec3, view: usize) {
        let (line, group) = if view == 0 { (&self.ground, &self.ground_bind) } else { (&self.ground_depth, &self.ground_depth_bind) };
        let (Some(map), Some(group)) = (&self.map, group) else { return };
        pass.set_pipeline(line);
        pass.set_bind_group(0, group, &[]);
        pass.set_bind_group(1, &self.views[view].1, &[]);
        let planes = frustum_planes(vp);
        let n = (map.side - 1).div_ceil(CHUNK);
        let wide = CHUNK as f32 * map.cell;
        for (i, b) in self.chunks.iter().enumerate() {
            let (cx, cz) = (i % n, i / n);
            let at = map.origin + Vec2::new(cx as f32, cz as f32) * wide;
            let mid = Vec3::new(at.x + wide * 0.5, (b[0] + b[1]) * 0.5, at.y + wide * 0.5);
            let half = Vec3::new(wide * 0.5, (b[1] - b[0]) * 0.5 + 2.0, wide * 0.5);
            let hidden = planes.iter().any(|p| {
                let q = Vec4::from(*p);
                q.truncate().dot(mid) + q.w + q.truncate().abs().dot(half) < 0.0
            });
            if hidden {
                continue;
            }
            let away = ((eye - mid).abs() - half).max(Vec3::ZERO).length();
            // all views cut the land the same way, so that it does not shade itself
            let level = ((away / wide - 1.2).max(1.0).log2() as u32).min(4);
            let quads = CHUNK as u32 / (1 << level) + 2;
            let k = level << 20 | (cz as u32) << 10 | cx as u32;
            pass.draw(0..quads * quads * 6, k..k + 1);
        }
    }

    /// Lays wild grass around a place: thick near it, thinner and wider far away.
    fn lay_turf(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, world: &World, at: Vec2) -> Result<(), ScatterError> {
        let map = &world.map;
        let mut planted = Planted::default();
        *planted.models_mut() = self
            .turf_kinds
            .iter()
            .map(|g| crate::world::Model { grown: g.clone(), dyes: vec![None], shape: Arc::as_ptr(g) as u64 })
            .collect();
        let [a, b] = foreplay_bouquet::Ground::bounds(&**map);
        let mut tones = Vec::new();
        for (cell, from, to, wide) in [(0.27f32, 0.0f32, 22.0f32, 1.0f32), (0.55, 22.0, 60.0, 1.35), (1.3, 60.0, 140.0, 2.0)] {
            let lo = ((at - to) / cell).floor().as_ivec2();
            let hi = ((at + to) / cell).ceil().as_ivec2();
            for z in lo.y..hi.y {
                for x in lo.x..hi.x {
                    let c = |k: u32| stock::chance(k, (x as u32 as u64) << 32 ^ (z as u32 as u64) ^ (cell.to_bits() as u64) << 17);
                    let p = (Vec2::new(x as f32, z as f32) + Vec2::new(c(1), c(2))) * cell;
                    let d = p.distance(at);
                    if d < from || d >= to {
                        continue;
                    }
                    if p.x <= a[0] || p.y <= a[1] || p.x >= b[0] || p.y >= b[1] {
                        continue;
                    }
                    let s = map.soil_at(p.x, p.y);
                    if s.grass <= c(3) * 0.9 + 0.05 || world.clear(p) < 0.05 {
                        continue;
                    }
                    let h = foreplay_bouquet::Ground::height(&**map, p.x, p.y);
                    if map.water_m.is_some_and(|w| h < w + 0.3) {
                        continue;
                    }
                    // it grows in patches, tall here and short there
                    let patch = 0.75 + 0.45 * crate::map::wave(p.x * 0.35, p.y * 0.35);
                    let q = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 255.0) as u32;
                    tones.push(q(s.colour[0]) | q(s.colour[1]) << 8 | q(s.colour[2]) << 16);
                    let up = foreplay_bouquet::Ground::normal(&**map, p.x, p.y);
                    let turn = bevy_math::Quat::from_rotation_arc(Vec3::Y, Vec3::Y.lerp(up, 0.6).normalize())
                        * bevy_math::Quat::from_rotation_y(c(4) * std::f32::consts::TAU);
                    planted.stands_mut().push(crate::world::Stand {
                        model: (c(5) * self.turf_kinds.len() as f32) as u32,
                        place: foreplay_bouquet::Place {
                            key: 0,
                            pick: 0,
                            variant: 0,
                            at: Vec3::new(p.x, h - 0.01, p.y),
                            turn,
                            size: (patch * (0.7 + 0.6 * c(6))).max(0.25) * wide,
                            late: 0.0,
                            depth: 0.0,
                        },
                    });
                }
            }
        }
        self.turf.set_with_seeds(dev, queue, &self.layout, &self.scene, &[&planted], Some(&tones))
    }

    /// Draws a picture.
    ///
    /// # Errors
    /// When the graphics card has no room for the grass.
    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, world: &World, shot: &Shot) -> Result<&wgpu::Texture, ScatterError> {
        let look = (shot.eye.target - shot.eye.at).normalize_or(Vec3::NEG_Z);
        let mid = Vec2::new(shot.eye.at.x + look.x * 14.0, shot.eye.at.z + look.z * 14.0);
        if self.turf_at.is_none_or(|t| t.distance(mid) > 7.0) {
            self.lay_turf(dev, queue, world, mid)?;
            self.turf_at = Some(mid);
        }
        if self.targets.as_ref().is_none_or(|t| t.size != shot.size || t.samples != shot.samples) {
            self.targets = Some(self.make_targets(dev, shot.size, shot.samples));
        }
        let Some(t) = &self.targets else { unreachable!("made above") };
        let (w, h) = (shot.size.0 * shot.samples, shot.size.1 * shot.samples);
        let at = shot.eye.at;
        let far = (world.map.size_m() * 2.0 + 500.0).max(3.0 * at.distance(shot.eye.target));
        // from far away nothing is close to the eye, and the depth is needed further out
        let close = (at.distance(shot.eye.target) * 0.004).clamp(0.08, 4.0);
        let cam = camera::look_at(at.into(), shot.eye.target.into(), shot.eye.fov.to_radians(), w, h, close, far);
        let day = &shot.day;
        let sun = day.to_sun.normalize();
        // the near map stands on the ground in front of the eye
        let r = [near_radius(&shot.eye), near_radius(&shot.eye) * 7.0];
        let reach = shot.eye.at.distance(shot.eye.target);
        let mid = |r: f32| {
            let p = at + look * (reach * 0.9).min(r * 0.9);
            // whole steps, so that shadows stand still
            let step = r / 8.0;
            ((p / step).round() * step, r)
        };
        let shadow = |(c, r): (Vec3, f32)| SunShadow { center: c.into(), radius: r, reach: r * 1.5 + 60.0, softness: 0.05 };
        let suns = [mid(r[0]), mid(r[1]), mid(r[0])];
        let dirs = [sun, sun, Vec3::new(0.02, 1.0, 0.03).normalize()];
        let sun_vp = [0, 1, 2].map(|i| camera::sun_ortho(&shadow(suns[i]), dirs[i].into(), SUN_SIZE));
        let inv = Mat4::from_cols_array_2d(&cam.view_proj).inverse();
        let map = &world.map;
        let scene = Scene {
            view_proj: cam.view_proj,
            inv_view_proj: inv.to_cols_array_2d(),
            sun_vp,
            eye: at.extend(1.0 / cam.proj_scale).into(),
            sun_dir: sun.extend(shot.seconds).into(),
            sun: day.sun.extend(day.exposure).into(),
            sky: day.sky.extend(day.haze).into(),
            horizon: day.horizon.extend(map.water_m.unwrap_or(-1.0e6)).into(),
            size: [w as f32, h as f32, r[0] * 2.0, r[1] * 2.0],
            map: [map.origin.x, map.origin.y, map.cell, map.side as f32],
            brush: match shot.ring {
                Ring::None => [0.0; 4],
                Ring::Paint(p, r) => [p.x, p.y, r, 1.0],
                Ring::Erase(p, r) => [p.x, p.y, r, 2.0],
            },
            mask: self.mask_at,
            areas: self.areas_at,
        };
        queue.write_buffer(&self.scene, 0, bytemuck::bytes_of(&scene));
        queue.write_buffer(&self.tone_set, 0, bytemuck::cast_slice(&[day.exposure, shot.samples as f32, 0.0, 0.0]));
        queue.write_buffer(&self.views[0].0, 0, bytemuck::bytes_of(&cam.view_proj));
        for (v, vp) in self.views[1..].iter().zip(&sun_vp) {
            queue.write_buffer(&v.0, 0, bytemuck::bytes_of(vp));
        }

        let mut enc = dev.create_command_encoder(&Default::default());
        let blow = [2.6f32, 1.3];
        let wind = Wind { velocity: blow, gusts: 0.7, time: shot.seconds, drift: blow.map(|v| v * shot.seconds) };
        let map_cam = |i: usize| ScatterCamera {
            view_proj: sun_vp[i],
            position: (suns[i].0 + dirs[i] * 1.0e4).into(),
            // pixels a metre on the map, as if seen from far away
            proj_scale: SUN_SIZE as f32 / (2.0 * suns[i].1) * 1.0e4,
        };
        for h in [&mut self.live, &mut self.rest, &mut self.turf] {
            if h.instances.is_empty() {
                continue;
            }
            h.draw.set_wind(wind);
            h.draw.encode_cull(queue, &mut enc, &cam, &ScatterLight::default());
            for i in 0..SUNS {
                h.draw.encode_cull_view(queue, &mut enc, i + 1, &map_cam(i as usize), 1.0);
            }
        }
        let heaps = [&self.live, &self.rest, &self.turf];
        for (i, layer) in self.sun_layers.iter().enumerate() {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("florist sun"),
                depth_stencil_attachment: Some(clear_depth(layer)),
                ..Default::default()
            });
            self.draw_ground(&mut pass, &sun_vp[i], at, i + 1);
            for (k, h) in heaps.iter().enumerate() {
                // from far away the grass throws no shadow one could see
                if !(h.instances.is_empty() || (k == 2 && i == 1)) {
                    h.draw.draw_depth(&mut pass, i as u32 + 1);
                }
            }
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("florist things"),
                color_attachments: &[Some(clear(&t.albedo)), Some(clear(&t.normal))],
                depth_stencil_attachment: Some(clear_depth(&t.depth)),
                ..Default::default()
            });
            for h in heaps.iter().filter(|h| !h.instances.is_empty()) {
                pass.set_bind_group(3, &h.bind, &[]);
                h.draw.draw(&mut pass);
            }
            self.draw_ground(&mut pass, &cam.view_proj, at, 0);
        }
        screen_pass(&mut enc, &t.hdr, &self.light, &t.light);
        screen_pass(&mut enc, &t.picture.create_view(&Default::default()), &self.tone, &t.tone);
        queue.submit([enc.finish()]);
        Ok(&t.picture)
    }

    fn make_targets(&self, dev: &wgpu::Device, size: (u32, u32), samples: u32) -> Targets {
        let texture = |k: u32, format, usage| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("florist target"),
                size: wgpu::Extent3d { width: size.0 * k, height: size.1 * k, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | usage,
                view_formats: &[],
            })
        };
        let view = |f| texture(samples, f, wgpu::TextureUsages::empty()).create_view(&Default::default());
        let (albedo, normal, hdr, depth) = (view(HDR), view(HDR), view(HDR), view(DEPTH));
        let tex = wgpu::BindingResource::TextureView;
        let light = bind(
            dev,
            &self.light.get_bind_group_layout(0),
            &[
                self.scene.as_entire_binding(),
                tex(&albedo),
                tex(&normal),
                tex(&depth),
                tex(&self.sun_maps),
                wgpu::BindingResource::Sampler(&self.compare),
            ],
        );
        let tone = bind(dev, &self.tone.get_bind_group_layout(0), &[tex(&hdr), self.tone_set.as_entire_binding()]);
        let picture = texture(1, PICTURE, wgpu::TextureUsages::COPY_SRC);
        Targets { size, samples, albedo, normal, depth, hdr, picture, light, tone }
    }

    /// How many different patches are on the graphics card, for tests.
    #[must_use]
    pub fn patches(&self) -> usize {
        let all: HashSet<PatchId> = self.live.whose.iter().chain(&self.rest.whose).map(|w| w.0.0).collect();
        all.len()
    }
}

fn ground_line(dev: &wgpu::Device, module: &wgpu::ShaderModule, colour: bool) -> wgpu::RenderPipeline {
    let targets = [Some(HDR.into()), Some(HDR.into())];
    dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("florist ground"),
        layout: None,
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: colour.then_some(wgpu::FragmentState { module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &targets }),
        multiview_mask: None,
        cache: None,
    })
}

fn bind(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, all: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<_> = (0..).zip(all).map(|(binding, r)| wgpu::BindGroupEntry { binding, resource: r.clone() }).collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

fn full_screen(dev: &wgpu::Device, label: &str, module: &wgpu::ShaderModule, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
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

fn screen_pass(enc: &mut wgpu::CommandEncoder, out: &wgpu::TextureView, line: &wgpu::RenderPipeline, group: &wgpu::BindGroup) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("florist screen"),
        color_attachments: &[Some(clear(out))],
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

/// A graphics card, or the processor in its place, for pictures without a window.
///
/// # Errors
/// When there is none.
pub fn device() -> Result<(wgpu::Device, wgpu::Queue), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).map_err(|e| e.to_string())?;
    open(&adapter)
}

/// Opens a graphics card with room for large maps.
///
/// # Errors
/// When it refuses.
pub fn open(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), String> {
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: Painter::limits().using_resolution(adapter.limits()).or_worse_values_from(&adapter.limits()),
        ..Default::default()
    }))
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    #[test]
    fn light_wgsl_parses_and_validates_with_naga() {
        let src = [include_str!("../shaders/scene.wgsl"), include_str!("../shaders/light.wgsl")].concat();
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::default(),
        );
        validator.validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        assert!(module.entry_points.iter().any(|e| e.name == "vs"));
        assert!(module.entry_points.iter().any(|e| e.name == "fs"));
    }
}
