// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Draws the reef and the water over it, from below and from above.
//!
//! It shares the sky, the patterns, the picture's targets and the last look
//! with the wave ([`super::Look`]).

use super::{Bone, CORNER, Corner, DEPTH, Eye, GRID, HDR, HUNG, Hung, Look, Moment, PLACE, Place, Solid, bake, colour, look, pass_group};
use crate::dive::site::Site;
use crate::wave::ease;
use bevy_math::{Mat4, Quat, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use foreplay_eyes::{AnimalEye, Eye as Eyes, EyePicture};
use foreplay_ombre::picture::Shot;
use foreplay_ombre::trail::{PATCHES, SHEEN_WGSL};
use foreplay_seaflora::{SeaMesh, SeaVertex};
use wgpu::util::DeviceExt;

/// What a metre of depth takes from red, green and blue: `DOWN` in deep.wgsl.
const DOWN: Vec3 = Vec3::new(0.072, 0.036, 0.027);
const SHADE: u32 = 2048;
/// Grids round the eye, each twice as coarse as the one inside it.
const FLOORS: u32 = 6;
const TOPS: u32 = 8;
const HALF: i32 = 80;
const DUST: u32 = 9000;
const PUSHES: usize = 16;
const PIECE: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![6 => Float32x4, 7 => Float32x4, 8 => Float32x4];
const BEAST: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![6 => Float32x4, 7 => Float32x4];
const PLANT: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4];
const MOTE: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];

/// One of many of the same thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    /// What [`Look::add_piece`] gave.
    pub model: usize,
    pub at: Vec3,
    pub size: f32,
    pub turn: Quat,
    pub tint: Vec3,
}

/// Things that stand still, of one model, in one small patch of the floor. They are drawn
/// together, fewer of them from far away, so let the first ones lie all over the patch.
#[derive(Clone, Debug, Default)]
pub struct Grove {
    /// What [`Look::add_piece`] or [`Look::add_plant`] gave.
    pub model: usize,
    pub plant: bool,
    pub all: Vec<[f32; 12]>,
}

impl Grove {
    /// A thing for [`Grove::all`].
    #[must_use]
    pub fn piece(at: Vec3, size: f32, turn: Quat, tint: Vec3) -> [f32; 12] {
        [at.x, at.y, at.z, size, turn.x, turn.y, turn.z, turn.w, tint.x, tint.y, tint.z, 1.0]
    }

    /// A plant: `up` is the way the ground faces, `luck` its own beat, 0 to 1.
    #[must_use]
    pub fn plant(at: Vec3, yaw: f32, size: f32, luck: f32, light: f32, up: Vec3) -> [f32; 12] {
        [at.x, at.y, at.z, yaw, size, luck, light, 0.0, up.x, up.y, up.z, 0.0]
    }
}

/// Whose eyes the picture knows, in the order of their kinds (`dive::shape::kind::EYE` and on).
pub const EYES: [AnimalEye; 13] = [
    AnimalEye::SeaOtter,
    AnimalEye::Garibaldi,
    AnimalEye::Salmon,
    AnimalEye::LeopardShark,
    AnimalEye::WhiteShark,
    AnimalEye::BatRay,
    AnimalEye::Turtle,
    AnimalEye::Dolphin,
    AnimalEye::BlueWhale,
    AnimalEye::Cormorant,
    AnimalEye::ReefDark,
    AnimalEye::ReefGold,
    AnimalEye::Silverside,
];

/// An animal: its bones are `bones[first..]` of the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beast {
    /// What [`Look::add_beast`] gave.
    pub model: usize,
    pub first: u32,
    pub size: f32,
    pub tint: Vec3,
    pub at: Vec3,
}

/// Something small in the water.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Mote {
    pub at: [f32; 3],
    pub radius: f32,
    /// 0 a bubble, 1 a cloud of sand.
    pub kind: f32,
    pub strength: f32,
    pub luck: f32,
    /// How flat it is pressed as it rises.
    pub flat: f32,
}

/// Something that shoves the water about it: where, how wide, how fast.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Push {
    pub at: Vec3,
    pub wide: f32,
    pub vel: Vec3,
}

/// Everything about one moment under water. The diver is what [`Look::set_rider`] was given.
#[derive(Clone, Debug)]
pub struct Under<'a> {
    pub time: f32,
    pub eye: Eye,
    pub exposure: f32,
    /// What the shadows are sharpest round.
    pub focus: Vec3,
    pub lamp: Vec3,
    pub beam: Vec3,
    pub lamp_power: f32,
    pub site: &'a Site,
    pub pieces: &'a [Piece],
    pub beasts: &'a [Beast],
    pub bones: &'a [Bone],
    /// Farthest first.
    pub motes: &'a [Mote],
    /// Oil on the surface, as `Slick::raw` has it.
    pub film: [[f32; 4]; PATCHES],
    pub push: &'a [Push],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Deep {
    sun: [f32; 4],
    light: [f32; 4],
    dome: [f32; 4],
    lamp: [f32; 4],
    beam: [f32; 4],
    floor: [f32; 4],
    holes: [[f32; 4]; PUSHES],
    push: [[f32; 4]; PUSHES],
    shove: [[f32; 4]; PUSHES],
    cuts: [f32; 4],
    film: [[f32; 4]; PATCHES],
    film_at: [f32; 4],
}

/// A thing in the sizes it is drawn in: each up to so far away (m, for a thing of size 1).
struct Model {
    lods: Vec<(Solid, f32)>,
    radius: f32,
    /// A jelly, seen through.
    clear: bool,
    /// With locks of fur.
    furry: bool,
}

/// A grove on the graphics card.
struct Stood {
    model: usize,
    plant: bool,
    middle: Vec3,
    radius: f32,
    all: Vec<[f32; 12]>,
}

/// A run of instances of one mesh.
struct Run {
    dark: bool,
    model: usize,
    lod: usize,
    from: u32,
    to: u32,
}

pub(super) struct Reef {
    pub(super) blood: Option<super::blood::Blood>,
    params: wgpu::Buffer,
    group: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    floor_v: wgpu::TextureView,
    net_v: wgpu::TextureView,
    eyes_v: wgpu::TextureView,
    bones: wgpu::Buffer,
    shade: wgpu::TextureView,
    grid: wgpu::Buffer,
    whole: (wgpu::Buffer, u32),
    ring: (wgpu::Buffer, u32),
    ground: wgpu::RenderPipeline,
    ground_dark: wgpu::RenderPipeline,
    own: wgpu::RenderPipeline,
    own_dark: wgpu::RenderPipeline,
    piece: wgpu::RenderPipeline,
    piece_dark: wgpu::RenderPipeline,
    beast: wgpu::RenderPipeline,
    furry: wgpu::RenderPipeline,
    beast_dark: wgpu::RenderPipeline,
    clear: wgpu::RenderPipeline,
    plant: wgpu::RenderPipeline,
    plant_dark: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    under: wgpu::RenderPipeline,
    over: wgpu::RenderPipeline,
    shafts: wgpu::RenderPipeline,
    between: wgpu::RenderPipeline,
    dust: wgpu::RenderPipeline,
    mote: wgpu::RenderPipeline,
    /// The sun as it stands in the water.
    sun: Vec3,
    pieces: Vec<Model>,
    beasts: Vec<Model>,
    plants: Vec<Model>,
    stood: Vec<Stood>,
    targets: Option<((u32, u32), Own)>,
}

struct Own {
    solids: wgpu::BindGroup,
    behind: wgpu::BindGroup,
    shafts: wgpu::TextureView,
    shafts_group: wgpu::BindGroup,
}

impl Look {
    /// Makes ready to draw under water. `person` is what the diver's eyes are like: they come after [`EYES`].
    pub fn open_reef(&mut self, site: &Site, person: &Eyes) {
        let (device, queue) = (self.device.clone(), self.queue.clone());
        let make = |label, [w, h, d]: [u32; 3], mips, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let fill = |t: &wgpu::Texture, mip: u32, layer: u32, data: &[u8], n: u32, texel: u32| {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: t, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
                data,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * texel), rows_per_image: Some(n) },
                wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
            );
        };
        let put = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let n = site.n as u32;
        let floor_t = make("floor", [n, n, 1], 1, wgpu::TextureFormat::Rg32Float, put);
        let both: Vec<[f32; 2]> = site.height.iter().zip(&site.reef).map(|(h, r)| [*h, *r]).collect();
        fill(&floor_t, 0, 0, bytemuck::cast_slice(&both), n, 8);
        let size = bake::NET as u32;
        let net_t = make("light under waves", [size, size, bake::NETS as u32], super::full_mips(size), wgpu::TextureFormat::R16Float, put);
        for (layer, mips) in bake::nets().iter().enumerate() {
            for (k, m) in mips.iter().enumerate() {
                fill(&net_t, k as u32, layer as u32, bytemuck::cast_slice(m), size >> k, 2);
            }
        }
        // all eyes: iris and white of each, one after the other
        let size = 256u32;
        let eyes: Vec<EyePicture> = std::thread::scope(|s| {
            let mut all: Vec<_> = EYES.iter().map(|who| s.spawn(|| Eyes::animal(*who, 3).picture(size))).collect();
            all.push(s.spawn(|| person.picture(size)));
            all.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let eyes_t = make("eyes", [size, size, 2 * eyes.len() as u32], super::full_mips(size), wgpu::TextureFormat::Rgba8UnormSrgb, put);
        for (layer, mips) in eyes.iter().flat_map(|e| &e.layers).enumerate() {
            for (k, m) in mips.iter().enumerate() {
                fill(&eyes_t, k as u32, layer as u32, m, size >> k, 4);
            }
        }
        let eyes_v = eyes_t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let four = |v: &[f32; 4]| format!("vec4<f32>({:.6}, {:.6}, {:.6}, {:.6})", v[0], v[1], v[2], v[3]);
        let shapes: Vec<String> = eyes.iter().map(|e| format!("EyeShape({})", e.shape.iter().map(four).collect::<Vec<_>>().join(", "))).collect();
        let shapes = format!("const EYES = array<EyeShape, {}>({});", shapes.len(), shapes.join(",\n"));
        let shade = make("deep shade", [SHADE, SHADE, 1], 1, DEPTH, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let floor_v = floor_t.create_view(&Default::default());
        let net_v = net_t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let seen = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let tex = |filterable, dim| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: dim, multisampled: false };
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("deep"),
            entries: &[
                entry(0, seen, buffer(wgpu::BufferBindingType::Uniform)),
                entry(1, seen, tex(false, wgpu::TextureViewDimension::D2)),
                entry(2, seen, tex(true, wgpu::TextureViewDimension::D2Array)),
                entry(3, wgpu::ShaderStages::VERTEX, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
                entry(4, wgpu::ShaderStages::FRAGMENT, tex(true, wgpu::TextureViewDimension::D2Array)),
            ],
        });
        let one = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("one"), entries: &[entry(0, wgpu::ShaderStages::FRAGMENT, tex(true, wgpu::TextureViewDimension::D2))] });
        let params = device.create_buffer(&wgpu::BufferDescriptor { label: Some("deep"), size: size_of::<Deep>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bones = bone_buffer(&device, 1024);
        let group = deep_group(&device, &layout, &params, &floor_v, &net_v, &bones, &eyes_v);

        let read = |name: &str, own: &str| std::env::var("SWELL_SHADERS").ok().and_then(|d| std::fs::read_to_string(format!("{d}/{name}.wgsl")).ok()).unwrap_or_else(|| own.to_owned());
        let source = format!("{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}", read("common", include_str!("common.wgsl")), foreplay_seaflora::SWAY_WGSL, foreplay_seaflora::SKIN_WGSL, foreplay_quarry::ROCK_LOOK_WGSL, foreplay_reef::REEF_LOOK_WGSL, foreplay_fauna::skin::SKIN_WGSL, &[foreplay_eyes::EYE_WGSL, foreplay_persona::skin_near::SKIN_NEAR_WGSL, foreplay_fauna::fur::FUR_WGSL, foreplay_matsynth::solid::TOOLS_WGSL, SHEEN_WGSL, &foreplay_matsynth::pile::pile_wgsl()].join("\n"), shapes, read("deep", include_str!("deep.wgsl")));
        let m = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("deep"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let shared_layout = self.water.get_bind_group_layout(0);
        let lay = |label, groups: &[Option<&wgpu::BindGroupLayout>]| device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: groups, immediate_size: 0 });
        let full = lay("deep", &[Some(&shared_layout), Some(&self.pass_layout), Some(&layout)]);
        let dark = lay("deep dark", &[Some(&shared_layout), None, Some(&layout)]);
        let last = lay("between", &[Some(&shared_layout), Some(&self.pass_layout), Some(&layout), Some(&one)]);
        let vertex = wgpu::VertexStepMode::Vertex;
        let each = wgpu::VertexStepMode::Instance;
        let grid_b = wgpu::VertexBufferLayout { array_stride: 16, step_mode: vertex, attributes: &GRID };
        let corner_b = wgpu::VertexBufferLayout { array_stride: 40, step_mode: vertex, attributes: &CORNER };
        let hung_b = wgpu::VertexBufferLayout { array_stride: size_of::<Hung>() as u64, step_mode: vertex, attributes: &HUNG };
        let place_b = wgpu::VertexBufferLayout { array_stride: size_of::<Place>() as u64, step_mode: vertex, attributes: &PLACE };
        let piece_b = wgpu::VertexBufferLayout { array_stride: 48, step_mode: each, attributes: &PIECE };
        let beast_b = wgpu::VertexBufferLayout { array_stride: 32, step_mode: each, attributes: &BEAST };
        let plant_b = wgpu::VertexBufferLayout { array_stride: size_of::<SeaVertex>() as u64, step_mode: vertex, attributes: &PLANT };
        let mote_b = wgpu::VertexBufferLayout { array_stride: 32, step_mode: each, attributes: &MOTE };
        let pipeline = |layout: &wgpu::PipelineLayout, vs: &str, fs: Option<&str>, buffers: &[&wgpu::VertexBufferLayout<'static>], depth: Option<bool>, blend| {
            let targets = [Some(wgpu::ColorTargetState { format: HDR, blend, write_mask: wgpu::ColorWrites::ALL })];
            let buffers: Vec<_> = buffers.iter().map(|b| Some((*b).clone())).collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(layout),
                vertex: wgpu::VertexState { module: &m, entry_point: Some(vs), compilation_options: Default::default(), buffers: &buffers },
                primitive: Default::default(),
                depth_stencil: depth.map(|write| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(write), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
                multisample: Default::default(),
                fragment: fs.map(|f| wgpu::FragmentState { module: &m, entry_point: Some(f), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let soft = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        let side = 2 * HALF + 1;
        let corners: Vec<[f32; 4]> = (0..side * side).map(|k| [(k % side - HALF) as f32, (k / side - HALF) as f32, 0.0, 0.0]).collect();
        let index = |hole: i32| -> Vec<u32> {
            let mut out = Vec::new();
            for j in 0..side - 1 {
                for i in 0..side - 1 {
                    let (x, z) = (i - HALF, j - HALF);
                    if (-hole..hole).contains(&x) && (-hole..hole).contains(&z) {
                        continue;
                    }
                    let a = (j * side + i) as u32;
                    let s = side as u32;
                    out.extend([a, a + s, a + 1, a + 1, a + s, a + s + 1]);
                }
            }
            out
        };
        let upload = |data: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("deep grid"), contents: data, usage });
        let (whole, ring) = (index(0), index(HALF / 2 - 2));
        // light bends towards straight down as it goes in
        let flat = self.sun.with_y(0.0) / 1.333;
        let sun = flat.with_y((1.0 - flat.length_squared()).sqrt());
        self.reef = Some(Reef {
            blood: Some(super::blood::Blood::new(&device, &queue, crate::dive::blood::STAINS)),
            ground: pipeline(&full, "floor_vs", Some("floor_fs"), &[&grid_b], Some(true), None),
            ground_dark: pipeline(&dark, "floor_dark", None, &[&grid_b], Some(true), None),
            own: pipeline(&full, "own_vs", Some("fs"), &[&corner_b, &place_b], Some(true), None),
            own_dark: pipeline(&dark, "own_dark", None, &[&corner_b], Some(true), None),
            piece: pipeline(&full, "piece_vs", Some("fs"), &[&corner_b, &piece_b], Some(true), None),
            piece_dark: pipeline(&dark, "piece_dark", None, &[&corner_b, &piece_b], Some(true), None),
            beast: pipeline(&full, "beast_vs", Some("beast_fs"), &[&hung_b, &beast_b], Some(true), None),
            furry: pipeline(&full, "beast_vs", Some("furry_fs"), &[&hung_b, &beast_b], Some(true), None),
            beast_dark: pipeline(&dark, "beast_dark", None, &[&hung_b, &beast_b], Some(true), None),
            clear: pipeline(&full, "beast_vs", Some("jelly_fs"), &[&hung_b, &beast_b], Some(false), soft),
            plant: pipeline(&full, "plant_vs", Some("plant_fs"), &[&plant_b, &piece_b], Some(true), None),
            plant_dark: pipeline(&dark, "plant_dark", None, &[&plant_b, &piece_b], Some(true), None),
            glass: pipeline(&full, "glass_vs", Some("glass_fs"), &[&corner_b], Some(false), soft),
            under: pipeline(&full, "top_vs", Some("top_under"), &[&grid_b], Some(true), None),
            over: pipeline(&full, "top_vs", Some("top_over"), &[&grid_b], Some(true), None),
            shafts: pipeline(&full, "full", Some("shafts"), &[], None, None),
            between: pipeline(&last, "full", Some("between"), &[], None, None),
            dust: pipeline(&full, "dust_vs", Some("mote_fs"), &[], Some(false), soft),
            mote: pipeline(&full, "mote_vs", Some("mote_fs"), &[&mote_b], Some(false), soft),
            grid: upload(bytemuck::cast_slice(&corners), wgpu::BufferUsages::VERTEX),
            whole: (upload(bytemuck::cast_slice(&whole), wgpu::BufferUsages::INDEX), whole.len() as u32),
            ring: (upload(bytemuck::cast_slice(&ring), wgpu::BufferUsages::INDEX), ring.len() as u32),
            params,
            group,
            layout,
            floor_v,
            net_v,
            eyes_v,
            bones,
            shade,
            sun,
            pieces: Vec::new(),
            beasts: Vec::new(),
            plants: Vec::new(),
            stood: Vec::new(),
            targets: None,
        });
    }

    /// A thing that stands about many times over, in finer and coarser meshes: each is
    /// drawn up to so many metres away. Nothing is added before [`Look::open_reef`].
    pub fn add_piece(&mut self, lods: &[(&[Corner], &[u32], f32)]) -> usize {
        let radius = lods.iter().flat_map(|l| l.0).map(|c| Vec3::from(c.at).length()).fold(0.0, f32::max);
        let lods = lods.iter().map(|(c, i, far)| (self.upload(c, i), *far)).collect();
        self.reef.as_mut().map_or(0, |r| {
            r.pieces.push(Model { lods, radius, clear: false, furry: false });
            r.pieces.len() - 1
        })
    }

    /// The same for a plant of the sea.
    pub fn add_plant(&mut self, lods: &[(&SeaMesh, f32)]) -> usize {
        let b = |data: &[u8], usage| self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("plant"), contents: data, usage });
        let radius = lods.iter().flat_map(|l| &l.0.vertices).map(|c| Vec3::from(c.position).length()).fold(0.0, f32::max);
        let lods = lods
            .iter()
            .map(|(m, far)| (Solid { corners: b(bytemuck::cast_slice(&m.vertices), wgpu::BufferUsages::VERTEX), index: b(bytemuck::cast_slice(&m.indices), wgpu::BufferUsages::INDEX), count: m.indices.len() as u32 }, *far))
            .collect();
        self.reef.as_mut().map_or(0, |r| {
            r.plants.push(Model { lods, radius, clear: false, furry: false });
            r.plants.len() - 1
        })
    }

    /// All that stands on the floor and does not go away.
    pub fn set_groves(&mut self, groves: &[Grove]) {
        let Some(r) = &mut self.reef else { return };
        let (pieces, plants) = (&r.pieces, &r.plants);
        r.stood = groves
            .iter()
            .filter(|g| !g.all.is_empty())
            .map(|g| {
                let at = |i: &[f32; 12]| Vec3::new(i[0], i[1], i[2]);
                let middle = g.all.iter().map(at).sum::<Vec3>() / g.all.len() as f32;
                let own = if g.plant { plants } else { pieces }.get(g.model).map_or(1.0, |m| m.radius);
                let size = |i: &[f32; 12]| if g.plant { i[4] } else { i[3] };
                let radius = g.all.iter().map(|i| at(i).distance(middle) + own * size(i)).fold(0.0, f32::max);
                Stood {
                    model: g.model,
                    plant: g.plant,
                    middle,
                    radius,
                    all: g.all.clone(),
                }
            })
            .collect();
    }

    /// The same for an animal.
    pub fn add_beast(&mut self, lods: &[(&[Hung], &[u32], f32)]) -> usize {
        let b = |data: &[u8], usage| self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("beast"), contents: data, usage });
        let furry = lods.iter().any(|l| l.0.iter().any(|c| c.skin.kind > 69.0));
        let clear = lods.first().and_then(|l| l.0.first()).is_some_and(|c| (10.0..11.0).contains(&c.skin.kind));
        let radius = lods.iter().flat_map(|l| l.0).map(|c| Vec3::from(c.skin.at).length()).fold(0.0, f32::max);
        let lods = lods
            .iter()
            .map(|(c, i, far)| (Solid { corners: b(bytemuck::cast_slice(c), wgpu::BufferUsages::VERTEX), index: b(bytemuck::cast_slice(i), wgpu::BufferUsages::INDEX), count: i.len() as u32 }, *far))
            .collect();
        
        self.reef.as_mut().map_or(0, |r| {
            r.beasts.push(Model { lods, radius, clear, furry });
            r.beasts.len() - 1
        })
    }

    /// Draws one moment under water into `out`, `size` pixels large.
    pub fn draw_under(&mut self, out: &wgpu::TextureView, size: (u32, u32), m: &Under<'_>) {
        self.resize(size);
        let still = Moment { time: m.time, eye: m.eye, exposure: m.exposure, rider: m.focus, trail: &[], wake: &[], bones: &[], herds: &[], coast: 0.0 };
        let Some(mut reef) = self.reef.take() else { return };
        // the shadows cover what is near, sharpest where one looks; whole steps, so that they do not crawl
        let reach = 24.0f32;
        let sun_look = look(Vec3::ZERO, -reef.sun, Vec3::Z);
        let step = 2.0 * reach / SHADE as f32;
        let c = sun_look.transform_point3(m.focus);
        let c = Vec3::new((c.x / step).round() * step, (c.y / step).round() * step, c.z);
        let tall = 60.0;
        let shade = Mat4::from_cols(Vec4::new(1.0 / reach, 0.0, 0.0, 0.0), Vec4::new(0.0, 1.0 / reach, 0.0, 0.0), Vec4::new(0.0, 0.0, 0.5 / tall, 0.0), Vec4::new(-c.x / reach, -c.y / reach, 0.5 - c.z * 0.5 / tall, 1.0)) * sun_look;
        let vp = self.write_with(&still, size, Some(shade));
        let mut d = Deep {
            sun: reef.sun.extend(f32::from(u8::from(!m.eye.under))).to_array(),
            light: (Vec3::new(1.0, 0.93, 0.80) * 6.4).extend(m.time).to_array(),
            dome: (Vec3::new(0.62, 0.86, 1.0) * 1.55).extend(-m.eye.at.y).to_array(),
            lamp: m.lamp.extend(m.lamp_power).to_array(),
            beam: m.beam.normalize_or(Vec3::Z).extend(0.80).to_array(),
            floor: [m.site.from.x, m.site.from.y, m.site.cell, m.site.n as f32],
            holes: [[0.0; 4]; PUSHES],
            push: [[0.0; 4]; PUSHES],
            shove: [[0.0; 4]; PUSHES],
            cuts: [0.0; 4],
            film: m.film,
            film_at: [0.0; 4],
        };
        let oil: Vec<_> = m.film.iter().filter(|p| p[3] > 0.0).map(|p| (Vec3::new(p[0], 0.0, p[1]), 1.0 / p[2])).collect();
        if !oil.is_empty() {
            let middle = oil.iter().map(|p| p.0).sum::<Vec3>() / oil.len() as f32;
            let reach = oil.iter().map(|p| p.0.distance(middle) + p.1).fold(0.0, f32::max);
            d.film_at = [middle.x, middle.z, reach + 0.5, 1.0];
        }
        let stains = reef.blood.as_ref().map_or(Vec::new(), |b| b.there(m.eye.at));
        for (to, s) in d.cuts.iter_mut().zip(&stains) {
            *to = s.0;
        }
        d.cuts[3] = stains.len() as f32;
        for (to, h) in d.holes.iter_mut().zip(m.site.holes.iter().rev()) {
            *to = [h.at.x, h.at.y, h.wide, h.deep];
        }
        for (k, p) in m.push.iter().take(PUSHES).enumerate() {
            d.push[k] = p.at.extend(p.wide).to_array();
            d.shove[k] = p.vel.extend(0.0).to_array();
        }
        self.queue.write_buffer(&reef.params, 0, bytemuck::bytes_of(&d));
        if m.bones.len() as u64 * 32 > reef.bones.size() {
            reef.bones = bone_buffer(&self.device, m.bones.len().next_power_of_two());
            reef.group = deep_group(&self.device, &reef.layout, &reef.params, &reef.floor_v, &reef.net_v, &reef.bones, &reef.eyes_v);
        }
        self.queue.write_buffer(&reef.bones, 0, bytemuck::cast_slice(m.bones));
        self.under_targets(&mut reef, size);

        // who is seen, and in which size
        let sides = [vp.row(3) + vp.row(0), vp.row(3) - vp.row(0), vp.row(3) + vp.row(1), vp.row(3) - vp.row(1)].map(|p| p / p.truncate().length());
        // the size of a thing seen, and of the plainer one that throws its shadow, also from outside the picture
        let pick = |models: &[Model], model: usize, at: Vec3, size: f32| -> [Option<usize>; 2] {
            let Some(l) = models.get(model) else { return [None; 2] };
            let (far, r) = (at.distance(m.eye.at), l.radius * size);
            let Some(lod) = l.lods.iter().position(|l| far / size.max(1e-3) < l.1) else { return [None; 2] };
            let seen = far < 75.0 + r && sides.iter().all(|s| s.dot(at.extend(1.0)) > -r);
            let near = far < 26.0 + r && at.distance(m.focus) - r < reach;
            [seen.then_some(lod), near.then_some((lod + 1).min(l.lods.len() - 1))]
        };
        type Key = (bool, usize, usize, usize);
        let sorted = |all: &mut dyn Iterator<Item = (usize, usize, [Option<usize>; 2])>| -> (Vec<Key>, Vec<Run>) {
            let mut keys: Vec<Key> = all.flat_map(|(k, model, lods)| [(false, lods[0]), (true, lods[1])].into_iter().filter_map(move |(dark, lod)| Some((dark, model, lod?, k)))).collect();
            keys.sort_unstable();
            let mut runs: Vec<Run> = Vec::new();
            for (k, (dark, model, lod, _)) in keys.iter().enumerate() {
                match runs.last_mut() {
                    Some(r) if r.dark == *dark && r.model == *model && r.lod == *lod => r.to = k as u32 + 1,
                    _ => runs.push(Run { dark: *dark, model: *model, lod: *lod, from: k as u32, to: k as u32 + 1 }),
                }
            }
            (keys, runs)
        };
        let (keys, piece_runs) = sorted(&mut m.pieces.iter().enumerate().map(|(k, p)| (k, p.model, pick(&reef.pieces, p.model, p.at, p.size))));
        let piece_data: Vec<[f32; 12]> = keys
            .iter()
            .map(|(.., k)| {
                let p = &m.pieces[*k];
                [p.at.x, p.at.y, p.at.z, p.size, p.turn.x, p.turn.y, p.turn.z, p.turn.w, p.tint.x, p.tint.y, p.tint.z, 1.0]
            })
            .collect();
        let (keys, beast_runs) = sorted(&mut m.beasts.iter().enumerate().map(|(k, p)| (k, p.model, pick(&reef.beasts, p.model, p.at, p.size))));
        let beast_data: Vec<[f32; 8]> = keys
            .iter()
            .map(|(.., k)| {
                let b = &m.beasts[*k];
                [b.first as f32, b.size, 0.0, 0.0, b.tint.x, b.tint.y, b.tint.z, 1.0]
            })
            .collect();
        let fresh = |data: &[u8]| self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("many"), contents: if data.is_empty() { &[0; 48] } else { data }, usage: wgpu::BufferUsages::VERTEX });
        let (piece_b, beast_b, mote_b) = (fresh(bytemuck::cast_slice(&piece_data)), fresh(bytemuck::cast_slice(&beast_data)), fresh(bytemuck::cast_slice(m.motes)));

        // what stands: each thing in the detail its own distance asks for, its shadow one step plainer
        let mut stood: BTreeMap<(bool, bool, usize, usize), Vec<[f32; 12]>> = BTreeMap::new();
        for g in &reef.stood {
            let far = (g.middle.distance(m.eye.at) - g.radius).max(0.0);
            let near = far < 26.0 && g.middle.distance(m.focus) - g.radius < reach;
            let seen = far < 75.0 && sides.iter().all(|s| s.dot(g.middle.extend(1.0)) > -g.radius);
            let Some(model) = if g.plant { &reef.plants } else { &reef.pieces }.get(g.model) else { continue };
            if !seen && !near {
                continue;
            }
            for (k, i) in g.all.iter().enumerate() {
                let (at, size) = (Vec3::new(i[0], i[1], i[2]), if g.plant { i[4] } else { i[3] });
                let r = model.radius * size;
                let far = (at.distance(m.eye.at) - 0.8 * r).max(0.0);
                // fewer plants far away
                if g.plant && k as f32 >= g.all.len() as f32 * (1.25 - far / 34.0).clamp(0.30, 1.0) {
                    continue;
                }
                // a stone of two or three pixels is lost in the haze
                if !g.plant && r < 0.004 * far {
                    continue;
                }
                let Some(lod) = model.lods.iter().position(|l| far / size.max(1e-3) < l.1) else { continue };
                if seen && sides.iter().all(|s| s.dot(at.extend(1.0)) > -r) {
                    stood.entry((false, g.plant, g.model, lod)).or_default().push(*i);
                }
                if near && far < 26.0 && at.distance(m.focus) - r < reach {
                    stood.entry((true, g.plant, g.model, (lod + 1).min(model.lods.len() - 1))).or_default().push(*i);
                }
            }
        }
        let stood_b = fresh(bytemuck::cast_slice(&stood.values().flatten().copied().collect::<Vec<_>>()));
        let mut from = 0u32;
        // (shadow, plant), the mesh, and which of them
        let groves: Vec<((bool, bool), &Solid, std::ops::Range<u32>)> = stood
            .iter()
            .map(|((dark, plant, model, lod), all)| {
                let first = from;
                from += all.len() as u32;
                ((*dark, *plant), &if *plant { &reef.plants } else { &reef.pieces }[*model].lods[*lod].0, first..from)
            })
            .collect();
        let (Some(t), Some((_, own))) = (&self.targets, &reef.targets) else {
            self.reef = Some(reef);
            return;
        };
        if let Some(c) = &mut self.clock {
            let stood = |plant: bool, dark: bool| groves.iter().filter(|g| g.0 == (dark, plant)).map(|g| u64::from(g.1.count / 3) * g.2.len() as u64).sum::<u64>();
            let loose = |runs: &[Run], models: &[Model], dark: bool| runs.iter().filter(|r| r.dark == dark).map(|r| u64::from(models[r.model].lods[r.lod].0.count / 3 * (r.to - r.from))).sum::<u64>();
            let ground = |levels: u32| u64::from(reef.whole.1 / 3 + reef.ring.1 / 3 * (levels - 1));
            c.drawn = vec![
                ("rocks", stood(false, false)),
                ("plants", stood(true, false)),
                ("rocks' shadows", stood(false, true)),
                ("plants' shadows", stood(true, true)),
                ("finds and wreck", loose(&piece_runs, &reef.pieces, false)),
                ("animals", loose(&beast_runs, &reef.beasts, false)),
                ("animals' shadows", loose(&beast_runs, &reef.beasts, true)),
                ("diver", self.rider.as_ref().map_or(0, |r| u64::from(r.count / 3))),
                ("floor", ground(FLOORS)),
                ("surface", ground(TOPS)),
            ];
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        let depth = |view, clear: bool| {
            Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations { load: if clear { wgpu::LoadOp::Clear(0.0) } else { wgpu::LoadOp::Load }, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            })
        };
        let grids = |p: &mut wgpu::RenderPass<'_>, levels: u32| {
            p.set_vertex_buffer(0, reef.grid.slice(..));
            p.set_index_buffer(reef.whole.0.slice(..), wgpu::IndexFormat::Uint32);
            p.draw_indexed(0..reef.whole.1, 0, 0..1);
            p.set_index_buffer(reef.ring.0.slice(..), wgpu::IndexFormat::Uint32);
            p.draw_indexed(0..reef.ring.1, 0, 1..levels);
        };
        let things = |p: &mut wgpu::RenderPass<'_>, [one, many, live, green]: [&wgpu::RenderPipeline; 4], dark: bool| {
            for plant in [false, true] {
                p.set_pipeline(if plant { green } else { many });
                p.set_vertex_buffer(1, stood_b.slice(..));
                for (_, s, which) in groves.iter().filter(|g| g.0 == (dark, plant)) {
                    p.set_vertex_buffer(0, s.corners.slice(..));
                    p.set_index_buffer(s.index.slice(..), wgpu::IndexFormat::Uint32);
                    p.draw_indexed(0..s.count, 0, which.clone());
                }
            }
            if let Some(r) = &self.rider {
                p.set_pipeline(one);
                p.set_vertex_buffer(0, r.corners.slice(..));
                if let Some(b) = &self.places_b { p.set_vertex_buffer(1, b.slice(..)); }
                p.set_index_buffer(r.index.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..r.count, 0, 0..1);
            }
            for (pipe, runs, data, models) in [(many, &piece_runs, &piece_b, &reef.pieces), (live, &beast_runs, &beast_b, &reef.beasts)] {
                p.set_pipeline(pipe);
                p.set_vertex_buffer(1, data.slice(..));
                for r in runs.iter().filter(|r| r.dark == dark && !models[r.model].clear) {
                    let s = &models[r.model].lods[r.lod].0;
                    if !dark && models[r.model].furry {
                        p.set_pipeline(&reef.furry);
                    }
                    p.set_vertex_buffer(0, s.corners.slice(..));
                    p.set_index_buffer(s.index.slice(..), wgpu::IndexFormat::Uint32);
                    p.draw_indexed(0..s.count, 0, r.from..r.to);
                    if !dark && models[r.model].furry {
                        p.set_pipeline(pipe);
                    }
                }
            }
        };
        let card = (&self.device, &self.queue);
        if let Some(b) = reef.blood.as_mut().filter(|_| !stains.is_empty()) {
            let shot = Shot { view_proj: vp, eye: m.eye.at, reversed_depth: true, sun: reef.sun, sun_colour: Vec3::ONE, sky: Vec3::ONE };
            let lit = |at: Vec3| {
                // what a white board there sends back, as `lit` in deep.wgsl has it
                let y = at.y.min(0.0);
                let sun = Vec3::from_slice(&d.light) * (DOWN * y / reef.sun.y.max(0.3)).exp() * (2.1 / std::f32::consts::PI);
                let sky = Vec3::from_slice(&d.dome) * (DOWN * y * 1.15).exp() * 0.62;
                let to = at - m.lamp;
                let far = to.length().max(0.05);
                let on = m.lamp_power * ease(0.80, 0.89, (to / far).dot(m.beam.normalize_or(Vec3::Z))) * 1.1 / (0.35 + far * far) * (-0.085 * far).exp();
                (sun, sky + Vec3::new(1.0, 0.93, 0.82) * on * (3.0 / std::f32::consts::PI))
            };
            b.prepare(card, &mut enc, &shot, size, lit);
        }
        if let Some(c) = &self.clock {
            c.wait("uploads and blood", (&self.device, &self.queue), &mut enc);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("deep shade"), timestamp_writes: self.clock.as_ref().and_then(|c| c.over("deep shade")), depth_stencil_attachment: depth(&reef.shade, true), ..Default::default() });
            p.set_bind_group(0, &self.shared, &[]);
            p.set_bind_group(2, &reef.group, &[]);
            p.set_pipeline(&reef.ground_dark);
            grids(&mut p, 4);
            things(&mut p, [&reef.own_dark, &reef.piece_dark, &reef.beast_dark, &reef.plant_dark], true);
        }
        if let Some(c) = &self.clock {
            c.wait("deep shade", (&self.device, &self.queue), &mut enc);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("reef"), timestamp_writes: self.clock.as_ref().and_then(|c| c.over("reef")), color_attachments: &[colour(&t.scene, true)], depth_stencil_attachment: depth(&t.depth, true), ..Default::default() });
            p.set_bind_group(0, &self.shared, &[]);
            if !m.eye.under {
                p.set_pipeline(&self.dome);
                p.draw(0..3, 0..1);
            }
            p.set_bind_group(1, &own.solids, &[]);
            p.set_bind_group(2, &reef.group, &[]);
            things(&mut p, [&reef.own, &reef.piece, &reef.beast, &reef.plant], false);
            p.set_pipeline(&reef.ground);
            grids(&mut p, FLOORS);
            if m.eye.under {
                p.set_pipeline(&reef.under);
                grids(&mut p, TOPS);
            }
            if let Some(r) = &self.rider {
                // the glass of the mask, over the face behind it
                p.set_pipeline(&reef.glass);
                p.set_vertex_buffer(0, r.corners.slice(..));
                if let Some(b) = &self.places_b { p.set_vertex_buffer(1, b.slice(..)); }
                p.set_index_buffer(r.index.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..r.count, 0, 0..1);
            }
        }
        if let Some(c) = &self.clock {
            c.wait("reef", (&self.device, &self.queue), &mut enc);
        }
        let whole = wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 };
        enc.copy_texture_to_texture(t.depth_tex.as_image_copy(), t.depth_copy_tex.as_image_copy(), whole);
        if let Some(b) = reef.blood.as_mut().filter(|_| !m.eye.under) {
            // from above, the surface is laid over it afterwards
            for s in &stains {
                b.draw(card, &mut enc, s.1, &t.depth_copy, &t.scene);
            }
        }
        enc.copy_texture_to_texture(t.scene_tex.as_image_copy(), t.copy_tex.as_image_copy(), whole);
        if m.eye.under {
            let water = |enc: &mut wgpu::CommandEncoder, view, pipe: &wgpu::RenderPipeline, last: bool, k: u32| {
                let name = if last { "water between" } else { "shafts" };
                let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("water between"), timestamp_writes: self.clock.as_ref().and_then(|c| c.over(name)), color_attachments: &[colour(view, true)], ..Default::default() });
                p.set_bind_group(0, &self.shared, &[]);
                p.set_bind_group(1, &own.behind, &[]);
                p.set_bind_group(2, &reef.group, &[]);
                if last {
                    p.set_bind_group(3, &own.shafts_group, &[]);
                }
                p.set_pipeline(pipe);
                p.draw(0..3, k..k + 1);
            };
            water(&mut enc, &own.shafts, &reef.shafts, false, 0);
        if let Some(c) = &self.clock {
            c.wait("shafts", (&self.device, &self.queue), &mut enc);
        }
            water(&mut enc, &t.scene, &reef.between, true, 0);
            // blood lies in the water, not behind all of it: the water beyond a cloud, the cloud, the water before it
            if let Some(b) = &mut reef.blood {
                for (k, s) in stains.iter().enumerate() {
                    b.draw(card, &mut enc, s.1, &t.depth_copy, &t.scene);
                    enc.copy_texture_to_texture(t.scene_tex.as_image_copy(), t.copy_tex.as_image_copy(), whole);
                    water(&mut enc, &t.scene, &reef.between, true, k as u32 + 1);
                }
            }
        }
        if let Some(c) = &self.clock {
            c.wait("water between", (&self.device, &self.queue), &mut enc);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("small things"), timestamp_writes: self.clock.as_ref().and_then(|c| c.over("small things")), color_attachments: &[colour(&t.scene, false)], depth_stencil_attachment: depth(&t.depth, false), ..Default::default() });
            p.set_bind_group(0, &self.shared, &[]);
            p.set_bind_group(1, &own.behind, &[]);
            p.set_bind_group(2, &reef.group, &[]);
            if m.eye.under {
                p.set_pipeline(&reef.clear);
                p.set_vertex_buffer(1, beast_b.slice(..));
                for r in beast_runs.iter().filter(|r| !r.dark && reef.beasts[r.model].clear) {
                    let s = &reef.beasts[r.model].lods[r.lod].0;
                    p.set_vertex_buffer(0, s.corners.slice(..));
                    p.set_index_buffer(s.index.slice(..), wgpu::IndexFormat::Uint32);
                    p.draw_indexed(0..s.count, 0, r.from..r.to);
                }
                p.set_pipeline(&reef.dust);
                p.draw(0..6, 0..DUST);
                p.set_pipeline(&reef.mote);
                p.set_vertex_buffer(0, mote_b.slice(..));
                p.draw(0..6, 0..m.motes.len() as u32);
            } else {
                p.set_pipeline(&reef.over);
                grids(&mut p, TOPS);
            }
        }
        if let Some(c) = &self.clock {
            c.wait("small things", (&self.device, &self.queue), &mut enc);
        }
        self.last_look(&mut enc, t, out);
        if let Some(c) = &self.clock {
            c.finish(&mut enc);
        }
        if let Some(c) = &self.clock {
            c.wait("post", (&self.device, &self.queue), &mut enc);
        }
        self.queue.submit([enc.finish()]);
        self.reef = Some(reef);
    }

    fn under_targets(&self, reef: &mut Reef, size: (u32, u32)) {
        if reef.targets.as_ref().is_some_and(|t| t.0 == size) {
            return;
        }
        let Some(t) = &self.targets else { return };
        let make = |w: u32, h: u32, format, usage| {
            self.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("deep target"),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let draw = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let (blank, none) = (make(1, 1, HDR, draw), make(1, 1, DEPTH, draw));
        let shafts = make(size.0.div_ceil(2), size.1.div_ceil(2), HDR, draw);
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let shafts_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shafts"),
            layout: &reef.between.get_bind_group_layout(3),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&shafts) }],
        });
        reef.targets = Some((
            size,
            Own {
                solids: pass_group(&self.device, &self.pass_layout, [&blank, &none, &reef.shade], &self.linear),
                behind: pass_group(&self.device, &self.pass_layout, [&view(&t.copy_tex), &view(&t.depth_copy_tex), &reef.shade], &self.linear),
                shafts,
                shafts_group,
            },
        ));
    }
}

fn bone_buffer(device: &wgpu::Device, count: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some("bones"), size: count.max(1) as u64 * 32, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

fn deep_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, params: &wgpu::Buffer, floor: &wgpu::TextureView, net: &wgpu::TextureView, bones: &wgpu::Buffer, eyes: &wgpu::TextureView) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("deep"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(floor) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(net) },
            wgpu::BindGroupEntry { binding: 3, resource: bones.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(eyes) },
        ],
    })
}
