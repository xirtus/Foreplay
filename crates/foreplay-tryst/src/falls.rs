// SPDX-License-Identifier: MPL-2.0
//! Falling water: white, aerated sheets drawn into the host's own pass.
//!
//! Give [`FallsRenderer`] the lips the water leaves from ([`Lip`]: where, how fast, how much,
//! how long it falls) and it draws a few ribbons per lip along the free-fall path. The pattern
//! on them is a function of where and when the water left the lip, so it accelerates and
//! stretches with the fall; thin water tears into strands, thick water stays a curtain, and
//! neighbouring lips run together. It is lit by the [`Frame`]'s sun and sky, shaded by the
//! host's sun map when one is given, and fades where it meets the host's depth.

use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};

use wgpu::util::DeviceExt;

use crate::{FRAME_WGSL, Frame, FrameUniform};

/// WGSL of the sheets (needs [`FRAME_WGSL`] in front).
pub const FALLS_WGSL: &str = include_str!("falls.wgsl");

/// One stretch of edge that water pours over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lip {
    /// Middle of the edge, at the water surface.
    pub pos: Vec3,
    /// Velocity as the water leaves (m/s).
    pub vel: Vec3,
    /// Horizontal direction the water is thrown in.
    pub outward: Vec3,
    /// Length of the edge (m).
    pub width: f32,
    /// Water per metre of edge (m²/s): 0.1 is a trickle, 2 a torrent.
    pub flux: f32,
    /// Seconds until it lands.
    pub fall: f32,
    /// How white the water already is at the edge: 0 clear, 1 churned by a fall above.
    pub white: f32,
    /// It lands in water, so foam spreads from where it lands.
    pub into_water: bool,
}

impl Lip {
    /// Where the water is `t` seconds after leaving (no drag).
    #[must_use]
    pub fn at(&self, t: f32, gravity: f32) -> Vec3 {
        self.pos + self.vel * t - Vec3::Y * (0.5 * gravity * t * t)
    }
}

/// How the sheets look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FallsLook {
    /// Ribbons per lip: the sheet itself and the water thrown clear of it. 0 draws no sheets and
    /// no foam, only the drops.
    pub layers: u32,
    pub opacity: f32,
    /// 0 keeps thin water whole, 1 tears it into strands on the way down.
    pub breakup: f32,
    pub brightness: f32,
    /// 0 white water that keeps breaking into clumps, 1 sheets drawn out into long strands.
    pub strands: f32,
    /// Smooth, clear water that holds together like a pour from a cup: silky, drawn in at its
    /// sides, and torn only near the bottom. Drawn as one sheet, whatever `layers` says.
    pub pour: bool,
    /// The sheets are a simulation of water tearing apart ([`crate::film`]), drawn clear: threads,
    /// holes and beads instead of a pattern. Must be set when the renderer is made (the simulation
    /// takes a second or two); wants the scene behind.
    pub film: bool,
    /// Loose drops in the air over all lips together: clear balls of water torn off on the way
    /// down or thrown up where it lands. They need the scene behind (see [`FallsRenderer::prepare`]).
    pub drops: u32,
    pub gravity: f32,
    /// Metres over which a sheet fades into what is behind it.
    pub soften: f32,
}

impl FallsLook {
    fn sheets(&self) -> u32 {
        if self.pour { self.layers.min(1) } else { self.layers }
    }
}

impl Default for FallsLook {
    fn default() -> Self {
        Self { layers: 3, opacity: 0.95, breakup: 1.0, brightness: 1.0, strands: 0.0, pour: false, film: false, drops: 0, gravity: 9.81, soften: 0.35 }
    }
}

/// The host's sun map, if it has one: a depth texture, its comparison sampler ("lit" = 1), and
/// the matrix into it.
#[derive(Clone, Copy, Debug)]
pub struct SunMap<'a> {
    pub depth: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub matrix: Mat4,
    pub bias: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Params {
    shadow: [[f32; 4]; 4],
    grid: [u32; 4],
    depth: [f32; 4],
    look: [f32; 4],
    more: [f32; 4],
}

const COLUMNS: u32 = 10;
const ROWS: u32 = 36;

/// The simulated sheet with its smaller copies (an empty one when it isn't wanted).
fn torn_texture(device: &wgpu::Device, queue: &wgpu::Queue, wanted: bool) -> wgpu::TextureView {
    let (size, layers) = if wanted { (crate::film::SIZE, crate::film::Film::tear(7).layers) } else { ([1, 1], vec![vec![0], vec![0]]) };
    let mips = size[0].ilog2() + 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tryst torn film"),
        size: wgpu::Extent3d { width: size[0] as u32, height: size[1] as u32, depth_or_array_layers: layers.len() as u32 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (z, layer) in layers.into_iter().enumerate() {
        let (mut texels, mut w) = (layer, size[0]);
        for mip in 0..mips {
            let h = texels.len() / w;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: z as u32 }, aspect: wgpu::TextureAspect::All },
                &texels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w as u32), rows_per_image: None },
                wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
            );
            if mip + 1 < mips {
                let half = w / 2;
                texels = (0..half * (h / 2))
                    .map(|i| {
                        let at = (i / half * 2) * w + i % half * 2;
                        ((u16::from(texels[at]) + u16::from(texels[at + 1]) + u16::from(texels[at + w]) + u16::from(texels[at + w + 1]) + 2) / 4) as u8
                    })
                    .collect();
                w = half;
            }
        }
    }
    texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

fn raw_lip(l: &Lip) -> [f32; 12] {
    let end = l.white.clamp(0.0, 0.99) + if l.into_water { 2.0 } else { 0.0 };
    [l.pos.x, l.pos.y, l.pos.z, l.flux, l.vel.x, l.vel.y, l.vel.z, l.fall, l.outward.x, l.outward.z, l.width, end]
}

/// Lips repeated in proportion to the drops they throw: more water and a longer fall, more drops.
pub(crate) fn drop_sources(lips: &[Lip]) -> Vec<[f32; 12]> {
    const PICKS: usize = 1024;
    let weight = |l: &Lip| (l.width * l.flux.max(0.02).sqrt() * l.fall).max(1e-4);
    let total: f32 = lips.iter().map(weight).sum();
    let mut out = Vec::with_capacity(PICKS);
    let mut sum = 0.0;
    for l in lips {
        sum += weight(l) / total * PICKS as f32;
        while (out.len() as f32) + 0.5 < sum && out.len() < PICKS {
            out.push(raw_lip(l));
        }
    }
    if out.is_empty() {
        out.push([0.0; 12]);
    }
    out
}

#[derive(Debug)]
struct FallsBindCache {
    scene_depth: wgpu::TextureView,
    sun_depth: wgpu::TextureView,
    sun_sampler: wgpu::Sampler,
    behind: wgpu::TextureView,
    group: wgpu::BindGroup,
}

/// Draws [`Lip`]s as falling water.
#[derive(Debug)]
pub struct FallsRenderer {
    pipeline: wgpu::RenderPipeline,
    foam: wgpu::RenderPipeline,
    drop: wgpu::RenderPipeline,
    film: wgpu::RenderPipeline,
    torn: wgpu::TextureView,
    torn_sampler: wgpu::Sampler,
    layout: wgpu::BindGroupLayout,
    frame: wgpu::Buffer,
    params: wgpu::Buffer,
    lip_buffer: wgpu::Buffer,
    sources: wgpu::Buffer,
    no_map: wgpu::TextureView,
    no_behind: wgpu::TextureView,
    no_sampler: wgpu::Sampler,
    bind_cache: Option<FallsBindCache>,
    lips: Vec<Lip>,
    scratch_lips: Vec<Lip>,
    scratch_raw: Vec<[f32; 12]>,
    pub look: FallsLook,
}

impl FallsRenderer {
    /// `reversed` says how the host's depth runs (see [`crate::View::reversed_depth`]).
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, color: wgpu::TextureFormat, depth: wgpu::TextureFormat, reversed: bool, lips: &[Lip], look: FallsLook) -> Self {
        use wgpu::{BindingType as B, ShaderStages as S};
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tryst falls"),
            source: wgpu::ShaderSource::Wgsl(format!("{FRAME_WGSL}\n{FALLS_WGSL}").into()),
        });
        let buffer = |ty| B::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let depth_tex = B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let entries: Vec<_> = [
            (S::VERTEX_FRAGMENT, buffer(wgpu::BufferBindingType::Uniform)),
            (S::VERTEX_FRAGMENT, buffer(wgpu::BufferBindingType::Uniform)),
            (S::VERTEX, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
            (S::FRAGMENT, depth_tex),
            (S::FRAGMENT, depth_tex),
            (S::FRAGMENT, B::Sampler(wgpu::SamplerBindingType::Comparison)),
            (S::FRAGMENT, B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            (S::VERTEX, buffer(wgpu::BufferBindingType::Storage { read_only: true })),
            (S::FRAGMENT, B::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
            (S::FRAGMENT, B::Sampler(wgpu::SamplerBindingType::Filtering)),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (visibility, ty))| wgpu::BindGroupLayoutEntry { binding: i as u32, visibility, ty, count: None })
        .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tryst falls"), entries: &entries });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tryst falls"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let make = |vs, fs| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tryst falls"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs),
                targets: &[Some(wgpu::ColorTargetState { format: color, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(if reversed { wgpu::CompareFunction::Greater } else { wgpu::CompareFunction::Less }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let (pipeline, foam, drop, film) = (make("vs_falls", "fs_falls"), make("vs_foam", "fs_foam"), make("vs_drop", "fs_drop"), make("vs_falls", "fs_film"));
        let buf = |label, size: u64, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let blank = |label, format| device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let no_map = blank("tryst falls: no sun map", wgpu::TextureFormat::Depth32Float);
        let no_behind = blank("tryst falls: no scene behind", wgpu::TextureFormat::Rgba8Unorm);
        Self {
            pipeline,
            foam,
            drop,
            film,
            torn: torn_texture(device, queue, look.film),
            torn_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: 8,
                ..Default::default()
            }),
            layout,
            frame: buf("tryst falls frame", size_of::<FrameUniform>() as u64, wgpu::BufferUsages::UNIFORM),
            params: buf("tryst falls params", size_of::<Params>() as u64, wgpu::BufferUsages::UNIFORM),
            lip_buffer: buf("tryst falls lips", (lips.len().max(1) * 48) as u64, wgpu::BufferUsages::STORAGE),
            sources: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("tryst falls drop sources"), contents: bytemuck::cast_slice(&drop_sources(lips)), usage: wgpu::BufferUsages::STORAGE }),
            no_map,
            no_behind,
            no_sampler: device.create_sampler(&wgpu::SamplerDescriptor { compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default() }),
            bind_cache: None,
            lips: lips.to_vec(),
            scratch_lips: Vec::with_capacity(lips.len()),
            scratch_raw: Vec::with_capacity(lips.len()),
            look,
        }
    }

    /// Lips ordered far to near, so the sheets blend in the right order.
    #[must_use]
    pub fn far_to_near(lips: &[Lip], eye: Vec3, gravity: f32) -> Vec<Lip> {
        let mut out = lips.to_vec();
        let key = |l: &Lip| l.at(l.fall * 0.7, gravity).distance_squared(eye);
        out.sort_by(|a, b| key(b).total_cmp(&key(a)));
        out
    }

    /// Uploads this frame; `scene_depth` is the depth the pass will test against (read only).
    /// `behind` is a copy of the scene without the water, the same size as the target: with it,
    /// water that is still whole is clear and bends what is behind it.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &Frame, scene_depth: &wgpu::TextureView, sun: Option<SunMap<'_>>, behind: Option<&wgpu::TextureView>) {
        let k = &self.look;
        let [a, b] = frame.view.depth_linear();
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&frame.uniform()));
        let params = Params {
            shadow: sun.map_or(Mat4::IDENTITY, |s| s.matrix).to_cols_array_2d(),
            grid: [k.sheets().max(1), COLUMNS, ROWS, u32::from(sun.is_some())],
            depth: [a, b, k.soften.max(1e-3), sun.map_or(0.0, |s| s.bias)],
            look: [k.opacity, k.gravity, k.breakup, k.brightness],
            more: [if behind.is_some() { 1.0 } else { 0.0 }, k.strands.clamp(0.0, 1.0), if k.pour { 1.0 } else { 0.0 }, if k.film { 1.0 } else { 0.0 }],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.scratch_lips.clear();
        self.scratch_lips.extend_from_slice(&self.lips);
        let eye = frame.view.eye;
        let gravity = k.gravity;
        self.scratch_lips.sort_by(|a, b| {
            b.at(b.fall * 0.7, gravity)
                .distance_squared(eye)
                .total_cmp(&a.at(a.fall * 0.7, gravity).distance_squared(eye))
        });
        self.scratch_raw.clear();
        self.scratch_raw.extend(self.scratch_lips.iter().map(raw_lip));
        if !self.scratch_raw.is_empty() {
            queue.write_buffer(&self.lip_buffer, 0, bytemuck::cast_slice(&self.scratch_raw));
        }
        let sun_depth = sun.map_or(&self.no_map, |s| s.depth);
        let sun_sampler = sun.map_or(&self.no_sampler, |s| s.sampler);
        let behind_view = behind.unwrap_or(&self.no_behind);
        let hit = self.bind_cache.as_ref().is_some_and(|c| {
            c.scene_depth == *scene_depth
                && c.sun_depth == *sun_depth
                && c.sun_sampler == *sun_sampler
                && c.behind == *behind_view
        });
        if !hit {
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: self.frame.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.lip_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(scene_depth) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(sun_depth) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(sun_sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(behind_view) },
                wgpu::BindGroupEntry { binding: 7, resource: self.sources.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.torn) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&self.torn_sampler) },
            ];
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tryst falls"),
                layout: &self.layout,
                entries: &entries,
            });
            self.bind_cache = Some(FallsBindCache {
                scene_depth: scene_depth.clone(),
                sun_depth: sun_depth.clone(),
                sun_sampler: sun_sampler.clone(),
                behind: behind_view.clone(),
                group,
            });
        }
    }

    /// Draws into a pass with the host's colour and depth (read only) attached.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(cache) = self.bind_cache.as_ref().filter(|_| !self.lips.is_empty()) else { return };
        pass.set_bind_group(0, &cache.group, &[]);
        if self.look.sheets() > 0 {
            pass.set_pipeline(&self.foam);
            pass.draw(0..6, 0..self.lips.len() as u32);
            pass.set_pipeline(if self.look.film { &self.film } else { &self.pipeline });
            pass.draw(0..COLUMNS * ROWS * 6, 0..self.lips.len() as u32 * self.look.sheets());
        }
        if self.look.drops > 0 {
            pass.set_pipeline(&self.drop);
            pass.draw(0..6, 0..self.look.drops);
        }
    }
}
