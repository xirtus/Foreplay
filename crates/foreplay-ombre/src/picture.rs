// SPDX-License-Identifier: MPL-2.0
//! Pictures of a [`Cloud`]: every parcel becomes a smear whose thickness along the eye's way is
//! exact, however thin the skin it belongs to. Slab after slab of depth is laid over the one before,
//! with the colours of real blood and paint in eight bands of light, and sunlight that has already
//! come through the cloud.

use crate::beads::Beads;
use crate::cloud::{Cloud, STUFFS};
use crate::stuff::{BANDS, to_rgb};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Most slabs of depth.
pub const MOST_SLABS: u32 = 64;
const STRIDE: u64 = 256;

/// Camera and light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub view_proj: Mat4,
    pub eye: Vec3,
    /// The nearest depth is 1 and the farthest 0.
    pub reversed_depth: bool,
    /// Towards the sun or lamp.
    pub sun: Vec3,
    /// What a white board that faces it sends back.
    pub sun_colour: Vec3,
    /// Light from all around, the same way.
    pub sky: Vec3,
}

/// How carefully to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Care {
    /// Slabs of depth: 12 for play, 48 for films.
    pub slabs: u32,
    /// Draw at a half or a third of the size.
    pub shrink: u32,
    /// Width of the light's picture and its slabs.
    pub light: (u32, u32),
}

impl Care {
    pub const PLAY: Self = Self { slabs: 12, shrink: 2, light: (192, 12) };
    pub const FILM: Self = Self { slabs: 48, shrink: 1, light: (512, 32) };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Raw {
    clip: [[f32; 4]; 4],
    back: [[f32; 4]; 4],
    deep: [f32; 4],
    size: [f32; 4],
    many: [u32; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    sun_colour: [f32; 4],
    sky: [f32; 4],
    lit: [[f32; 4]; 4],
    lit_deep: [f32; 4],
    show: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Bands {
    swallow: [[f32; 4]; BANDS],
    scatter: [[f32; 4]; BANDS],
    to_rgb: [[f32; 4]; BANDS],
}

/// One way of looking at the parcels: from the eye or from the sun.
#[derive(Debug)]
struct View {
    raw: wgpu::Buffer,
    bins: wgpu::Buffer,
    calls: wgpu::Buffer,
    sort: [wgpu::BindGroup; 2],
    order: wgpu::Buffer,
}

#[derive(Debug)]
struct Sheets {
    size: (u32, u32),
    col: wgpu::TextureView,
    light: wgpu::TextureView,
    before: [wgpu::TextureView; 2],
    glow: [wgpu::TextureView; 2],
    lay: [wgpu::BindGroup; 2],
    /// The scene as it was before the cloud, for the drops to show upside down.
    behind: Option<(wgpu::Texture, wgpu::TextureView)>,
}

/// Cached bead render bind groups keyed by resource handles to avoid per-frame recreation.
#[derive(Debug)]
struct BeadBindCache {
    beads: wgpu::Buffer,
    behind: wgpu::TextureView,
    depth: Option<wgpu::TextureView>,
    groups: [wgpu::BindGroup; 2],
}

/// What one cloud needs to be drawn.
#[derive(Debug)]
pub struct Drawn {
    care: Care,
    eye: View,
    sun: View,
    bands: wgpu::Buffer,
    shade_view: wgpu::TextureView,
    lit: wgpu::TextureView,
    pile: wgpu::BindGroup,
    sun_group: [wgpu::BindGroup; 2],
    eye_no_depth: [wgpu::BindGroup; 2],
    eye_depth: Option<(wgpu::TextureView, [wgpu::BindGroup; 2])>,
    bead_cache: Option<BeadBindCache>,
    /// For your own things under the cloud: see [`SHADOW_WGSL`].
    pub shadow: wgpu::BindGroup,
    shadow_b: wgpu::Buffer,
    sheets: Option<Sheets>,
    /// The part of the picture that the cloud can be in: left, top, width, height, as shares.
    part: [f32; 4],
}

/// Lets your own shaders ask how the cloud colours the sunlight at a place. Put it into your module
/// with `GROUP` replaced by the number of the group you bind [`Drawn::shadow`] to, laid out as
/// [`Picture::shadow_layout`].
pub const SHADOW_WGSL: &str = concat!(
    include_str!("../shaders/colour.wgsl"),
    "
struct OmbreSun { clip: mat4x4f, deep: vec4f }
@group(GROUP) @binding(0) var<uniform> ombre_sun: OmbreSun;
@group(GROUP) @binding(1) var<uniform> ombre_bands: Bands;
@group(GROUP) @binding(2) var ombre_t: texture_3d<f32>;
@group(GROUP) @binding(3) var ombre_lin: sampler;
fn ombre_shadow(at: vec3f) -> vec3f {
    let c = ombre_sun.clip * vec4f(at, 1.0); let uv = vec2f(0.5 + 0.5 * c.x, 0.5 - 0.5 * c.y);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(1.0); }
    let n = f32(textureDimensions(ombre_t).z); let t = clamp(dot(ombre_sun.deep, vec4f(at, 1.0)), 0.0, 1.0) * n;
    let col = textureSampleLevel(ombre_t, ombre_lin, vec3f(uv, (t - 0.5) / n), 0.0) * min(t, 1.0);
    var rgb = vec3f(0.0);
    for (var b = 0; b < 8; b++) { rgb += ombre_bands.to_rgb[b].rgb * slab(dot(ombre_bands.swallow[b], col), dot(ombre_bands.scatter[b], col)).through; }
    return max(rgb, vec3f(0.0));
}
"
);

/// The programs that draw clouds; one for all of them.
#[derive(Debug)]
pub struct Picture {
    sort_layout: wgpu::BindGroupLayout,
    smear_layout: wgpu::BindGroupLayout,
    lay_layout: wgpu::BindGroupLayout,
    pile_layout: wgpu::BindGroupLayout,
    bead_layout: wgpu::BindGroupLayout,
    pub shadow_layout: wgpu::BindGroupLayout,
    count: wgpu::ComputePipeline,
    sum: wgpu::ComputePipeline,
    place: wgpu::ComputePipeline,
    pile: wgpu::ComputePipeline,
    smear: wgpu::RenderPipeline,
    shade: wgpu::RenderPipeline,
    under: wgpu::RenderPipeline,
    left: wgpu::RenderPipeline,
    glow: wgpu::RenderPipeline,
    bead: wgpu::RenderPipeline,
    which: wgpu::Buffer,
    lin: wgpu::Sampler,
    no_depth: wgpu::TextureView,
    no_light: wgpu::TextureView,
}

fn add() -> Option<wgpu::BlendState> {
    let one = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    Some(wgpu::BlendState { color: one, alpha: one })
}

fn group(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, all: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<_> = all.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("ombre"), layout, entries: &entries })
}

fn texture(dev: &wgpu::Device, label: &str, size: [u32; 3], format: wgpu::TextureFormat, more: wgpu::TextureUsages) -> wgpu::Texture {
    dev.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2].max(1) },
        mip_level_count: 1,
        sample_count: 1,
        dimension: if size[2] > 0 { wgpu::TextureDimension::D3 } else { wgpu::TextureDimension::D2 },
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | more,
        view_formats: &[],
    })
}

type Target<'a> = (&'a wgpu::TextureView, Option<u32>, bool);

fn paint<'a>(enc: &'a mut wgpu::CommandEncoder, to: &[Target<'_>]) -> wgpu::RenderPass<'a> {
    let mut all: [Option<wgpu::RenderPassColorAttachment<'_>>; 4] = [None, None, None, None];
    let count = to.len().min(all.len());
    for (slot, &(view, depth_slice, clear)) in all.iter_mut().zip(to.iter().take(count)) {
        let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load };
        *slot = Some(wgpu::RenderPassColorAttachment { view, depth_slice, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } });
    }
    enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("ombre"), color_attachments: &all[..count], depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None })
}

/// Where a box is in the picture; all of the picture if it reaches behind the eye.
fn part(vp: &Mat4, corners: &[Vec3; 8]) -> [f32; 4] {
    let (mut low, mut high) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for c in corners {
        let p = *vp * c.extend(1.0);
        if p.w <= 1e-4 {
            return [0.0, 0.0, 1.0, 1.0];
        }
        let q = Vec2::new(0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w);
        (low, high) = (low.min(q), high.max(q));
    }
    let (low, high) = (low.clamp(Vec2::ZERO, Vec2::ONE), high.clamp(Vec2::ZERO, Vec2::ONE));
    [low.x, low.y, high.x - low.x, high.y - low.y]
}

/// That part in whole pixels, with some room around it; `None` if nothing is left.
fn pixels(part: [f32; 4], size: (u32, u32)) -> Option<[u32; 4]> {
    let along = |from: f32, long: f32, n: u32| {
        let a = (from * n as f32 - 4.0).max(0.0) as u32;
        let b = (((from + long) * n as f32 + 4.0) as u32).min(n);
        (a, b.saturating_sub(a))
    };
    let ((x, w), (y, h)) = (along(part[0], part[2], size.0), along(part[1], part[3], size.1));
    (part[2] > 0.0 && part[3] > 0.0 && w > 0 && h > 0).then_some([x, y, w, h])
}

/// No light yet, and nothing hidden.
fn clear_open(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ombre"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

impl Picture {
    /// For pictures in a texture of this format, before tone mapping.
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, hdr: wgpu::TextureFormat) -> Self {
        use wgpu::ShaderStages as S;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let buf = |ty, moving| wgpu::BindingType::Buffer { ty, has_dynamic_offset: moving, min_binding_size: None };
        let uniform = buf(wgpu::BufferBindingType::Uniform, false);
        let read = buf(wgpu::BufferBindingType::Storage { read_only: true }, false);
        let write = buf(wgpu::BufferBindingType::Storage { read_only: false }, false);
        let seen = |view_dimension| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false };
        let (d2, d3) = (seen(wgpu::TextureViewDimension::D2), seen(wgpu::TextureViewDimension::D3));
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let depth = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ombre"), entries });
        let sort_layout = layout(&[entry(0, S::COMPUTE, uniform), entry(1, S::COMPUTE, read), entry(2, S::COMPUTE, read), entry(3, S::COMPUTE, write), entry(4, S::COMPUTE, write)]);
        let vf = S::VERTEX | S::FRAGMENT;
        let smear_layout = layout(&[
            entry(0, vf, read),
            entry(1, vf, read),
            entry(2, vf, buf(wgpu::BufferBindingType::Uniform, true)),
            entry(3, vf, d3),
            entry(4, vf, sampler),
            entry(5, vf, uniform),
            entry(6, vf, depth),
            // the first group again, without what only sorting writes
            entry(7, vf, uniform),
            entry(8, vf, read),
        ]);
        let f = S::FRAGMENT;
        let lay_layout = layout(&[entry(0, f, uniform), entry(1, f, d2), entry(2, f, d2), entry(3, f, d2), entry(4, f, d2), entry(5, f, sampler)]);
        let made = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HDR, view_dimension: wgpu::TextureViewDimension::D3 };
        let pile_layout = layout(&[entry(0, S::COMPUTE, d3), entry(1, S::COMPUTE, made)]);
        let bead_layout = layout(&[entry(0, vf, uniform), entry(1, vf, read), entry(2, vf, uniform), entry(3, vf, buf(wgpu::BufferBindingType::Uniform, true)), entry(4, f, d2), entry(5, f, d2), entry(6, f, depth), entry(7, f, sampler), entry(8, f, uniform)]);
        let all = vf | S::COMPUTE;
        let shadow_layout = layout(&[entry(0, all, uniform), entry(1, all, uniform), entry(2, all, d3), entry(3, all, sampler)]);

        let module = |label, code: String| dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let colour = include_str!("../shaders/colour.wgsl");
        let draw = include_str!("../shaders/draw.wgsl");
        let (sorting, smearing) = draw.split_once("// ---- smears").expect("two halves");
        let (kinds, _) = sorting.split_once("// ---- sorting").expect("two halves");
        let sort_m = module("ombre sorting", sorting.into());
        let smear_m = module("ombre smears", format!("{colour}{kinds}{smearing}"));
        let lay_m = module("ombre slabs", format!("{colour}{}", include_str!("../shaders/lay.wgsl")));
        let bead_m = module("ombre beads", format!("{colour}{kinds}{}", include_str!("../shaders/bead_draw.wgsl")));
        let under_all = wgpu::BlendState { color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::DstAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add }, alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add } };
        let pile_m = module("ombre light", include_str!("../shaders/sum.wgsl").into());
        let lines = |l: &wgpu::BindGroupLayout| dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ombre"), bind_group_layouts: &[Some(l)], immediate_size: 0 });
        let bead_l = lines(&bead_layout);
        let (sort_l, smear_l, lay_l, pile_l) = (lines(&sort_layout), lines(&smear_layout), lines(&lay_layout), lines(&pile_layout));
        let work = |entry, l, m| dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(l), module: m, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        let line = |l, m, vs, fs, targets: &[(wgpu::TextureFormat, Option<wgpu::BlendState>)]| {
            let targets: Vec<_> = targets.iter().map(|&(format, blend)| Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })).collect();
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(l),
                vertex: wgpu::VertexState { module: m, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: m, entry_point: Some(fs), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let times = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add };
        let keep = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let which = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("ombre slab numbers"), size: STRIDE * u64::from(MOST_SLABS), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut bytes = vec![0u8; (STRIDE * u64::from(MOST_SLABS)) as usize];
        for i in 0..MOST_SLABS {
            bytes[(u64::from(i) * STRIDE) as usize..][..4].copy_from_slice(&i.to_le_bytes());
        }
        queue.write_buffer(&which, 0, &bytes);
        Self {
            count: work("count", &sort_l, &sort_m),
            sum: work("sum", &sort_l, &sort_m),
            place: work("place", &sort_l, &sort_m),
            pile: work("pile", &pile_l, &pile_m),
            smear: line(&smear_l, &smear_m, "smear_vs", "smear_fs", &[(HDR, add()), (HDR, add())]),
            shade: line(&smear_l, &smear_m, "smear_vs", "shade_fs", &[(HDR, add())]),
            under: line(&lay_l, &lay_m, "full_vs", "under_fs", &[(HDR, None), (HDR, None)]),
            left: line(&lay_l, &lay_m, "full_vs", "left_fs", &[(hdr, Some(wgpu::BlendState { color: times, alpha: keep }))]),
            bead: line(&bead_l, &bead_m, "bead_vs", "bead_fs", &[(HDR, Some(under_all))]),
            glow: line(&lay_l, &lay_m, "full_vs", "glow_fs", &[(hdr, add())]),
            which,
            lin: dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() }),
            no_depth: texture(dev, "ombre no depth", [1, 1, 0], wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default()),
            no_light: texture(dev, "ombre no light", [1, 1, 1], HDR, wgpu::TextureUsages::COPY_DST).create_view(&Default::default()),
            sort_layout,
            smear_layout,
            lay_layout,
            pile_layout,
            bead_layout,
            shadow_layout,
        }
    }

    /// Room to draw this cloud in.
    #[must_use]
    pub fn drawn(&self, dev: &wgpu::Device, queue: &wgpu::Queue, cloud: &Cloud, care: Care) -> Drawn {
        let care = Care { slabs: care.slabs.clamp(1, MOST_SLABS), light: (care.light.0.max(1), care.light.1.clamp(1, MOST_SLABS)), shrink: care.shrink.max(1) };
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let store = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let buffer = |label, size: u64, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let view = |slabs: u32| {
            let raw = buffer("ombre shot", size_of::<Raw>() as u64, uniform);
            let bins = buffer("ombre bins", u64::from(slabs) * 24, store);
            let calls = buffer("ombre draws", u64::from(slabs) * 16, wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST);
            let order = buffer("ombre order", u64::from(cloud.room()) * 4, store);
            let sort = [0, 1].map(|i| {
                group(dev, &self.sort_layout, &[raw.as_entire_binding(), cloud.parcels[i].as_entire_binding(), cloud.tally.as_entire_binding(), bins.as_entire_binding(), order.as_entire_binding()])
            });
            View { raw, bins, calls, sort, order }
        };
        let (eye, sun) = (view(care.slabs), view(care.light.1));
        let mut b = Bands { swallow: [[0.0; 4]; BANDS], scatter: [[0.0; 4]; BANDS], to_rgb: to_rgb().map(|c| [c[0], c[1], c[2], 0.0]) };
        for (i, s) in cloud.stuffs().iter().enumerate() {
            if let Some(s) = s {
                for k in 0..BANDS {
                    // columns are kept in tenths of a millimetre
                    b.swallow[k][i] = s.swallow[k] * 1e-4;
                    b.scatter[k][i] = s.scatter[k] * 1e-4;
                }
            }
        }
        let bands = buffer("ombre bands", size_of::<Bands>() as u64, uniform);
        queue.write_buffer(&bands, 0, bytemuck::bytes_of(&b));
        let size = [care.light.0, care.light.0, care.light.1];
        let shade_view = texture(dev, "ombre shade", size, HDR, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let lit = texture(dev, "ombre lit", size, HDR, wgpu::TextureUsages::STORAGE_BINDING).create_view(&Default::default());
        let pile = group(dev, &self.pile_layout, &[wgpu::BindingResource::TextureView(&shade_view), wgpu::BindingResource::TextureView(&lit)]);
        let shadow_b = buffer("ombre shadow", 80, uniform);
        let shadow = group(dev, &self.shadow_layout, &[shadow_b.as_entire_binding(), bands.as_entire_binding(), wgpu::BindingResource::TextureView(&lit), wgpu::BindingResource::Sampler(&self.lin)]);
        let sun_group = [0, 1].map(|turn| self.smears(dev, cloud, turn, &sun, &bands, &self.no_light, &self.no_depth));
        let eye_no_depth = [0, 1].map(|turn| self.smears(dev, cloud, turn, &eye, &bands, &lit, &self.no_depth));
        Drawn { care, eye, sun, bands, shade_view, lit, pile, sun_group, eye_no_depth, eye_depth: None, bead_cache: None, shadow, shadow_b, sheets: None, part: [0.0, 0.0, 1.0, 1.0] }
    }

    fn smears(&self, dev: &wgpu::Device, cloud: &Cloud, turn: usize, v: &View, bands: &wgpu::Buffer, light: &wgpu::TextureView, depth: &wgpu::TextureView) -> wgpu::BindGroup {
        group(
            dev,
            &self.smear_layout,
            &[
                v.bins.as_entire_binding(),
                v.order.as_entire_binding(),
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.which, offset: 0, size: std::num::NonZeroU64::new(16) }),
                wgpu::BindingResource::TextureView(light),
                wgpu::BindingResource::Sampler(&self.lin),
                bands.as_entire_binding(),
                wgpu::BindingResource::TextureView(depth),
                v.raw.as_entire_binding(),
                cloud.parcels[turn].as_entire_binding(),
            ],
        )
    }

    fn sheets(&self, dev: &wgpu::Device, bands: &wgpu::Buffer, size: (u32, u32)) -> Sheets {
        let t = |label| texture(dev, label, [size.0, size.1, 0], HDR, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let (col, light) = (t("ombre columns"), t("ombre light of the slab"));
        let (before, glow) = ([t("ombre before"), t("ombre before 2")], [t("ombre glow"), t("ombre glow 2")]);
        let v = wgpu::BindingResource::TextureView;
        let lay = [0, 1].map(|i| group(dev, &self.lay_layout, &[bands.as_entire_binding(), v(&col), v(&light), v(&before[i]), v(&glow[i]), wgpu::BindingResource::Sampler(&self.lin)]));
        Sheets { size, col, light, before, glow, lay, behind: None }
    }

    /// Sorts the cloud and works out how much sun comes through it. Call it before drawing the
    /// scene, so that the scene can ask for the cloud's shadow.
    pub fn prepare(&self, dev: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, cloud: &Cloud, d: &mut Drawn, shot: &Shot, size: (u32, u32), depth: bool) {
        if size.0 == 0 || size.1 == 0 {
            return;
        }
        let (low, high) = cloud.edges();
        let corners: [Vec3; 8] = std::array::from_fn(|i| Vec3::new(if i & 1 > 0 { high.x } else { low.x }, if i & 2 > 0 { high.y } else { low.y }, if i & 4 > 0 { high.z } else { low.z }));
        // from the sun: a square that just holds the cloud
        let sun = shot.sun.normalize_or(Vec3::Y);
        let (a, b) = sun.any_orthonormal_pair();
        let mid = (low + high) * 0.5;
        let reach = corners.iter().map(|c| (*c - mid).dot(a).abs().max((*c - mid).dot(b).abs())).fold(1e-6, f32::max);
        let deep = corners.iter().map(|c| (*c - mid).dot(sun).abs()).fold(1e-6, f32::max);
        let row = |v: Vec3, k: f32, add: f32| (v * k).extend(add - v.dot(mid) * k);
        let lit = Mat4::from_cols(row(a, 1.0 / reach, 0.0), row(b, 1.0 / reach, 0.0), Vec4::ZERO, Vec4::W).transpose();
        let lit_deep = row(-sun, 0.5 / deep, 0.5);
        let vp = shot.view_proj;
        let mut far = vp.row(3);
        // a camera without perspective has nothing in that row: take the way it looks instead
        if far.truncate().length_squared() < 1e-12 {
            let way = (mid - shot.eye).normalize_or(Vec3::NEG_Z);
            far = way.extend(-way.dot(shot.eye));
        }
        let small = (size.0.div_ceil(d.care.shrink).max(1), size.1.div_ceil(d.care.shrink).max(1));
        d.part = part(&vp, &corners);
        let depths = corners.map(|c| far.dot(c.extend(1.0)));
        let (z0, z1) = (depths.iter().copied().fold(f32::MAX, f32::min).max(0.0), depths.iter().copied().fold(0.0, f32::max));
        let shows: [f32; STUFFS] = std::array::from_fn(|i| cloud.stuffs()[i].map_or(1.0, |s| s.shows()));
        let back = if vp.determinant().abs() > 1e-12 { vp.inverse() } else { Mat4::IDENTITY };
        let base = Raw {
            clip: vp.to_cols_array_2d(),
            back: back.to_cols_array_2d(),
            deep: far.to_array(),
            size: [small.0 as f32, small.1 as f32, z0, 1.0 / (z1 - z0).max(1e-9)],
            many: [d.care.slabs, u32::from(shot.reversed_depth) + if depth { 2 } else { 0 }, 0, 0],
            eye: shot.eye.extend(0.45).to_array(),
            sun: sun.extend(0.0).to_array(),
            sun_colour: shot.sun_colour.extend(0.0).to_array(),
            sky: shot.sky.extend(0.0).to_array(),
            lit: lit.to_cols_array_2d(),
            lit_deep: lit_deep.to_array(),
            show: shows,
        };
        queue.write_buffer(&d.eye.raw, 0, bytemuck::bytes_of(&base));
        let w = d.care.light.0 as f32;
        let from_sun = Raw { clip: base.lit, deep: base.lit_deep, size: [w, w, 0.0, 1.0], many: [d.care.light.1, 4, 0, 0], eye: shot.eye.extend(0.6).to_array(), ..base };
        queue.write_buffer(&d.sun.raw, 0, bytemuck::bytes_of(&from_sun));
        queue.write_buffer(&d.shadow_b, 0, bytemuck::cast_slice(&lit.to_cols_array()));
        queue.write_buffer(&d.shadow_b, 64, bytemuck::cast_slice(&lit_deep.to_array()));
        let turn = cloud.turnabout;
        for (v, slabs) in [(&d.sun, d.care.light.1), (&d.eye, d.care.slabs)] {
            enc.clear_buffer(&v.bins, 0, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &v.sort[turn], &[]);
                pass.set_pipeline(&self.count);
                pass.dispatch_workgroups_indirect(cloud.calls(), 0);
                pass.set_pipeline(&self.sum);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.place);
                pass.dispatch_workgroups_indirect(cloud.calls(), 0);
            }
            enc.copy_buffer_to_buffer(&v.bins, 0, &v.calls, 0, u64::from(slabs) * 16);
        }
        for k in 0..d.care.light.1 {
            let mut pass = paint(enc, &[(&d.shade_view, Some(k), true)]);
            pass.set_pipeline(&self.shade);
            pass.set_bind_group(0, &d.sun_group[turn], &[k * STRIDE as u32]);
            pass.draw_indirect(&d.sun.calls, u64::from(k) * 16);
        }
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pile);
        pass.set_bind_group(0, &d.pile, &[]);
        pass.dispatch_workgroups(d.care.light.0.div_ceil(8), d.care.light.0.div_ceil(8), 1);
        drop(pass);
        if d.sheets.as_ref().is_none_or(|s| s.size != small) {
            d.sheets = Some(self.sheets(dev, &d.bands, small));
            d.bead_cache = None;
        }
    }

    /// Lays the cloud, and drops of oil if there are any, over the scene in `hdr`. `depth` is the scene's; what stands in front hides it. The
    /// drops show the scene behind them if `hdr` may be copied from.
    pub fn draw(&self, dev: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, cloud: &Cloud, d: &mut Drawn, beads: Option<&Beads>, depth: Option<&wgpu::TextureView>, hdr: &wgpu::TextureView) {
        let Some(s) = &mut d.sheets else { return };
        // drops of oil may be anywhere
        let part = if beads.is_some() { [0.0, 0.0, 1.0, 1.0] } else { d.part };
        let whole = (hdr.texture().width(), hdr.texture().height());
        let (Some(small), Some(large)) = (pixels(part, s.size), pixels(part, whole)) else { return };
        let turn = cloud.turnabout;
        let eye = match depth {
            None => &d.eye_no_depth[turn],
            Some(dv) => {
                let stale = d.eye_depth.as_ref().is_none_or(|(cached, _)| cached != dv);
                if stale {
                    let groups = [0, 1].map(|t| self.smears(dev, cloud, t, &d.eye, &d.bands, &d.lit, dv));
                    d.eye_depth = Some((dv.clone(), groups));
                }
                &d.eye_depth.as_ref().expect("cached eye depth bind group").1[turn]
            }
        };
        drop(paint(enc, &[(&s.before[0], None, true)]));
        clear_open(enc, &s.glow[0]);
        let bead_count = beads.map(|b| {
            let scene = hdr.texture();
            let can = scene.usage().contains(wgpu::TextureUsages::COPY_SRC);
            if can {
                let size = scene.size();
                if s.behind.as_ref().is_none_or(|(t, _)| t.size() != size || t.format() != scene.format()) {
                    let tex = texture(dev, "ombre behind", [size.width, size.height, 0], scene.format(), wgpu::TextureUsages::COPY_DST);
                    let view = tex.create_view(&Default::default());
                    s.behind = Some((tex, view));
                }
                if let Some((t, _)) = &s.behind {
                    enc.copy_texture_to_texture(scene.as_image_copy(), t.as_image_copy(), size);
                }
            }
            b.tell(queue, can);
            let behind = s.behind.as_ref().map_or(&s.col, |(_, v)| v);
            let stale = d.bead_cache.as_ref().is_none_or(|c| c.beads != b.all || c.behind != *behind || c.depth.as_ref() != depth);
            if stale {
                let v = wgpu::BindingResource::TextureView;
                let groups = [0, 1].map(|i| {
                    let which = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.which, offset: 0, size: std::num::NonZeroU64::new(16) });
                    group(dev, &self.bead_layout, &[d.eye.raw.as_entire_binding(), b.all.as_entire_binding(), b.look.as_entire_binding(), which, v(&s.before[i]), v(behind), v(depth.unwrap_or(&self.no_depth)), wgpu::BindingResource::Sampler(&self.lin), d.bands.as_entire_binding()])
                });
                d.bead_cache = Some(BeadBindCache { beads: b.all.clone(), behind: behind.clone(), depth: depth.cloned(), groups });
            }
            b.most()
        });
        let bead_groups = bead_count.and_then(|many| d.bead_cache.as_ref().map(|c| (&c.groups, many)));
        let mut now = 0;
        for k in 0..d.care.slabs {
            {
                let mut pass = paint(enc, &[(&s.col, None, true), (&s.light, None, true)]);
                pass.set_pipeline(&self.smear);
                pass.set_bind_group(0, eye, &[k * STRIDE as u32]);
                pass.draw_indirect(&d.eye.calls, u64::from(k) * 16);
            }
            let mut pass = paint(enc, &[(&s.before[1 - now], None, true), (&s.glow[1 - now], None, true)]);
            pass.set_scissor_rect(small[0], small[1], small[2], small[3]);
            pass.set_pipeline(&self.under);
            pass.set_bind_group(0, &s.lay[now], &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            now = 1 - now;
            if let Some((groups, many)) = bead_groups {
                let mut pass = paint(enc, &[(&s.glow[now], None, false)]);
                pass.set_pipeline(&self.bead);
                pass.set_bind_group(0, &groups[now], &[k * STRIDE as u32]);
                pass.draw(0..6, 0..many);
            }
        }
        let mut pass = paint(enc, &[(hdr, None, false)]);
        pass.set_scissor_rect(large[0], large[1], large[2], large[3]);
        pass.set_bind_group(0, &s.lay[now], &[]);
        pass.set_pipeline(&self.left);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.glow);
        pass.draw(0..3, 0..1);
    }
}
