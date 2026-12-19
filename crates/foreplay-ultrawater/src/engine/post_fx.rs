//! Port of `src/engine/PostFX.js`: Ultra Water's fused post-processing.
//!
//! Pass A ([`PostFx::encode_compute`], one compute pass):
//!   1. underwater lens + half-res god rays + apply (when near the surface,
//!      otherwise the HDR input is read directly),
//!   2. 128x128 R2-jittered auto-exposure metering and temporal EMA adaptation,
//!   3. 6-level CoD AW 13-tap Karis-per-group downsample + 5 additive 9-tap
//!      tent upsamples (bloom).
//!
//! Pass B ([`PostFx::draw_composite`], one full-screen triangle):
//!   exposure + lens droplets and sliding streaks + bloom + Ultra Water's
//!   Rec2020 AgX look (contrast 1.12, saturation 1.3) + vignette 0.08 +
//!   IEC sRGB encode + TPDF dither, written straight to the swapchain.
//!
//! The composite applies the sRGB transfer itself, so the target must be a
//! *non*-sRGB format (`Bgra8Unorm`/`Rgba8Unorm`), as upstream (`bgra8unorm`).
//!
//! Credits (see THIRD_PARTY_NOTICES.md): the AgX tone mapping is the same
//! maths as three.js's `AgXToneMapping` chunk (MIT, (c) 2010-2026 three.js
//! authors; itself based on Filament's AgX, which follows Blender's);
//! `hash33` is "Hash without Sine" by Dave Hoskins (MIT, (c) 2014
//! David Hoskins). WGSL: `shaders/post_*.wgsl`.

#![allow(clippy::neg_cmp_op_on_partial_ord)] // NaN-rejecting comparisons, as upstream

use crate::engine::bind::{self, group, samp, view};
use crate::engine::samplers::Samplers;
use crate::water::underwater_pass::UnderwaterPass;
use wgpu::ShaderStages as S;

pub const BLOOM_LEVELS: usize = 6;

/// `PostFX.params`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostParams {
    pub exposure: f32,
    pub auto_exposure: bool,
    pub key_value: f32,
    pub adapt_up: f32,
    pub adapt_down: f32,
    pub min_exposure: f32,
    pub max_exposure: f32,
    pub bloom_strength: f32,
    pub bloom_threshold: f32,
    pub bloom_clamp: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub droplets: f32,
}

impl Default for PostParams {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            auto_exposure: true,
            key_value: 0.18,
            adapt_up: 2.5,
            adapt_down: 1.0,
            min_exposure: 0.05,
            max_exposure: 20.0,
            bloom_strength: 0.05,
            bloom_threshold: 1.5,
            bloom_clamp: 64.0,
            contrast: 1.12,
            saturation: 1.3,
            droplets: 0.0,
        }
    }
}

/// Per-source bind groups (`_getSrcGroup`).
struct SrcGroup {
    exp_bg: wgpu::BindGroup,
    bl_pre_bg: wgpu::BindGroup,
    comp_bg: wgpu::BindGroup,
}

struct Step {
    bg: wgpu::BindGroup,
    wx: u32,
    wy: u32,
}

pub struct PostFx {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub params: PostParams,
    pub swap_format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
    snap: bool,
    frame: u32,
    time: f64,
    shared_buf: wgpu::Buffer,
    sky_cube: wgpu::TextureView,
    lin_clamp: wgpu::Sampler,

    /// 16 B current log2 luminance (x) + 256 block means.
    pub exp_state_buf: wgpu::Buffer,
    exp_uni_buf: wgpu::Buffer,
    bloom_pre_buf: wgpu::Buffer,
    comp_uni_buf: wgpu::Buffer,

    uw_bgl: wgpu::BindGroupLayout,
    uw_pipe: wgpu::ComputePipeline,
    exp_bgl: wgpu::BindGroupLayout,
    meter_pipe: wgpu::ComputePipeline,
    exp_pipe: wgpu::ComputePipeline,
    bl_pre_bgl: wgpu::BindGroupLayout,
    bl_pre_pipe: wgpu::ComputePipeline,
    bl_pre_tiled_pipe: wgpu::ComputePipeline,
    use_tiled_prefilter: bool,
    bl_dn_bgl: wgpu::BindGroupLayout,
    bl_dn_pipe: wgpu::ComputePipeline,
    bl_up_bgl: wgpu::BindGroupLayout,
    bl_up_pipe: wgpu::ComputePipeline,
    comp_bgl: wgpu::BindGroupLayout,
    comp_pipe: wgpu::RenderPipeline,

    /// `uw-post-hdr`: the underwater-applied HDR image (source of metering,
    /// bloom and composite when near the surface).
    pub hdr_work: Option<wgpu::Texture>,
    pub hdr_work_view: Option<wgpu::TextureView>,
    pub bloom_down: Vec<wgpu::Texture>,
    pub bloom_up: Vec<wgpu::Texture>,
    bloom_down_views: Vec<wgpu::TextureView>,
    bloom_up_views: Vec<wgpu::TextureView>,
    bloom_down_steps: Vec<Step>,
    bloom_up_steps: Vec<Step>,
    bloom_sizes: Vec<[u32; 2]>,
    bloom_threshold: Option<f32>,
    bloom_clamp: Option<f32>,
    uw_bg: Option<wgpu::BindGroup>,
    uw_key: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::TextureView)>,
    src_cache: Vec<(wgpu::TextureView, SrcGroup)>,
    active_src: Option<usize>,
}

// Upstream: TEXTURE_BINDING | STORAGE_BINDING. COPY_SRC added so tests and
// captures can read the HDR work image and the bloom pyramid back.
const USAGE: wgpu::TextureUsages = wgpu::TextureUsages::TEXTURE_BINDING.union(wgpu::TextureUsages::STORAGE_BINDING).union(wgpu::TextureUsages::COPY_SRC);

fn tex2d(device: &wgpu::Device, label: &str, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: USAGE,
        view_formats: &[],
    })
}

impl PostFx {
    /// `new PostFX(device, sharedBuf, sky, underwater, samplers, swapFormat)`.
    /// `sky_cube` is `sky.cube` (a cube view); the underwater pass is passed to
    /// [`Self::encode_compute`] instead of being held.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, shared_buf: &wgpu::Buffer, sky_cube: &wgpu::TextureView, samplers: &Samplers, swap_format: wgpu::TextureFormat) -> Self {
        use wgpu::SamplerBindingType::Filtering;
        use wgpu::TextureViewDimension::{Cube, D2};
        let c = S::COMPUTE;
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let ud = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let exp_state_buf = buf("uw-exp-state", 16 + 256 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let exp_uni_buf = buf("uw-exp-u", 32, ud);
        let bloom_pre_buf = buf("uw-bloom-pre-u", 32, ud);
        let comp_uni_buf = buf("uw-comp-u", 64, ud);

        // 1. Underwater apply / HDR copy pipeline
        let uw_bgl = bind::layout(device, "uw-apply", &[
            bind::uniform(0, c),
            bind::sampler(1, c, Filtering),
            bind::tex(2, c, D2),
            bind::depth(3, c),
            bind::tex(4, c, D2),
            bind::tex(5, c, D2),
            bind::tex(6, c, Cube),
            bind::store_rgba16f(7),
        ]);
        let m = bind::module(device, "post-uw-apply", include_str!("../../shaders/post_uw_apply.wgsl"));
        let uw_pipe = bind::compute(device, "post-uw-apply", &bind::pipeline_layout(device, &uw_bgl), &m, "cs_uw_apply");

        // 2. Auto-exposure
        let exp_bgl = bind::layout(device, "post-exp", &[bind::uniform(0, c), bind::tex(1, c, D2), bind::sampler(2, c, Filtering), bind::storage(3, c, false)]);
        let exp_layout = bind::pipeline_layout(device, &exp_bgl);
        let m = bind::module(device, "post-auto-exposure", include_str!("../../shaders/post_auto_exposure.wgsl"));
        let meter_pipe = bind::compute(device, "post-meter", &exp_layout, &m, "cs_meter");
        let exp_pipe = bind::compute(device, "post-auto-exposure", &exp_layout, &m, "cs_auto_exposure");

        // 3. Bloom: prefilter (+ tiled variant), 5 downsamples, 5 additive tent upsamples
        let bl_pre_bgl = bind::layout(device, "post-bloom-pre", &[bind::uniform(0, c), bind::tex(1, c, D2), bind::sampler(2, c, Filtering), bind::store_rgba16f(3)]);
        let pre_layout = bind::pipeline_layout(device, &bl_pre_bgl);
        let m = bind::module(device, "post-bloom", include_str!("../../shaders/post_bloom.wgsl"));
        let bl_pre_pipe = bind::compute(device, "post-bloom-prefilter", &pre_layout, &m, "cs_bloom_prefilter");
        let bl_pre_tiled_pipe = bind::compute(device, "post-bloom-prefilter-tiled", &pre_layout, &m, "cs_bloom_prefilter_tiled");
        let bl_dn_bgl = bind::layout(device, "post-bloom-down", &[bind::uniform(0, c), bind::tex(1, c, D2), bind::sampler(2, c, Filtering), bind::store_rgba16f(3)]);
        let m = bind::module(device, "post-bloom-down", include_str!("../../shaders/post_bloom_down.wgsl"));
        let bl_dn_pipe = bind::compute(device, "post-bloom-down", &bind::pipeline_layout(device, &bl_dn_bgl), &m, "cs_bloom_down");
        let bl_up_bgl = bind::layout(device, "post-bloom-up", &[bind::uniform(0, c), bind::tex(1, c, D2), bind::tex(2, c, D2), bind::sampler(3, c, Filtering), bind::store_rgba16f(4)]);
        let m = bind::module(device, "post-bloom-up", include_str!("../../shaders/post_bloom_up.wgsl"));
        let bl_up_pipe = bind::compute(device, "post-bloom-up", &bind::pipeline_layout(device, &bl_up_bgl), &m, "cs_bloom_up");

        // 4. Composite render pipeline (display-ready sRGB straight to the swapchain)
        let f = S::FRAGMENT;
        let comp_bgl = bind::layout(device, "post-composite", &[
            bind::uniform(0, S::VERTEX | f),
            bind::tex(1, f, D2),
            bind::tex(2, f, D2),
            bind::sampler(3, f, Filtering),
            bind::storage(4, S::VERTEX, true),
        ]);
        let m = bind::module(device, "post-composite", include_str!("../../shaders/post_composite.wgsl"));
        let comp_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post-composite"),
            layout: Some(&bind::pipeline_layout(device, &comp_bgl)),
            vertex: wgpu::VertexState { module: &m, entry_point: Some("vs_post"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &m,
                entry_point: Some("fs_post"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: swap_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });

        let mut s = Self {
            device: device.clone(),
            queue: queue.clone(),
            params: PostParams::default(),
            swap_format,
            width: 0,
            height: 0,
            snap: true,
            frame: 0,
            time: 0.0,
            shared_buf: shared_buf.clone(),
            sky_cube: sky_cube.clone(),
            lin_clamp: samplers.lin_clamp.clone(),
            exp_state_buf,
            exp_uni_buf,
            bloom_pre_buf,
            comp_uni_buf,
            uw_bgl,
            uw_pipe,
            exp_bgl,
            meter_pipe,
            exp_pipe,
            bl_pre_bgl,
            bl_pre_pipe,
            bl_pre_tiled_pipe,
            use_tiled_prefilter: true,
            bl_dn_bgl,
            bl_dn_pipe,
            bl_up_bgl,
            bl_up_pipe,
            comp_bgl,
            comp_pipe,
            hdr_work: None,
            hdr_work_view: None,
            bloom_down: Vec::new(),
            bloom_up: Vec::new(),
            bloom_down_views: Vec::new(),
            bloom_up_views: Vec::new(),
            bloom_down_steps: Vec::new(),
            bloom_up_steps: Vec::new(),
            bloom_sizes: Vec::new(),
            bloom_threshold: None,
            bloom_clamp: None,
            uw_bg: None,
            uw_key: None,
            src_cache: Vec::new(),
            active_src: None,
        };
        s.set_size(64, 64);
        s
    }

    fn src_group(&mut self, src_view: &wgpu::TextureView) -> usize {
        if let Some(i) = self.src_cache.iter().position(|(v, _)| v == src_view) {
            return i;
        }
        // Upstream keeps a WeakMap; bound it here (typically 2 live sources).
        if self.src_cache.len() >= 8 {
            self.src_cache.clear();
        }
        let d = &self.device;
        let g = SrcGroup {
            exp_bg: group(d, "post-exp", &self.exp_bgl, &[self.exp_uni_buf.as_entire_binding(), view(src_view), samp(&self.lin_clamp), self.exp_state_buf.as_entire_binding()]),
            bl_pre_bg: group(d, "post-bloom-pre", &self.bl_pre_bgl, &[self.bloom_pre_buf.as_entire_binding(), view(src_view), samp(&self.lin_clamp), view(&self.bloom_down_views[0])]),
            comp_bg: group(d, "post-composite", &self.comp_bgl, &[
                self.comp_uni_buf.as_entire_binding(),
                view(src_view),
                view(&self.bloom_up_views[0]),
                samp(&self.lin_clamp),
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.exp_state_buf, offset: 0, size: wgpu::BufferSize::new(16) }),
            ]),
        };
        self.src_cache.push((src_view.clone(), g));
        self.src_cache.len() - 1
    }

    /// `reset`: snap exposure, restart the droplet clock, dry the lens.
    pub fn reset(&mut self) {
        self.snap = true;
        self.frame = 0;
        self.time = 0.0;
        self.params.droplets = 0.0;
    }

    /// `setSize`: (re)build the HDR work target and the bloom pyramid.
    pub fn set_size(&mut self, w: u32, h: u32) {
        let (w, h) = (w.max(1), h.max(1));
        if w == self.width && h == self.height && self.hdr_work.is_some() {
            return;
        }
        self.width = w;
        self.height = h;
        self.snap = true;
        self.use_tiled_prefilter = (w | h) & 1 == 0;
        self.bloom_threshold = None;
        self.bloom_down.clear();
        self.bloom_up.clear();
        self.bloom_down_steps.clear();
        self.bloom_up_steps.clear();

        let d = self.device.clone();
        let hdr = tex2d(&d, "uw-post-hdr", w, h);
        self.hdr_work_view = Some(hdr.create_view(&Default::default()));
        self.hdr_work = Some(hdr);

        let mut sizes = Vec::new();
        let (mut bw, mut bh) = (w, h);
        for i in 0..BLOOM_LEVELS {
            bw = (bw >> 1).max(1);
            bh = (bh >> 1).max(1);
            sizes.push([bw, bh]);
            self.bloom_down.push(tex2d(&d, &format!("uw-bloom-dn-{i}"), bw, bh));
            if i < BLOOM_LEVELS - 1 {
                self.bloom_up.push(tex2d(&d, &format!("uw-bloom-up-{i}"), bw, bh));
            }
        }
        self.bloom_down_views = self.bloom_down.iter().map(|t| t.create_view(&Default::default())).collect();
        self.bloom_up_views = self.bloom_up.iter().map(|t| t.create_view(&Default::default())).collect();

        let step_buf = |tx: f32, ty: f32| {
            let b = d.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-bloom-step"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            self.queue.write_buffer(&b, 0, bytemuck::cast_slice(&[tx, ty, 0.0, 0.0]));
            b
        };
        // Downsample chain: level 0 -> 1 -> 2 -> 3 -> 4 -> 5
        for i in 1..BLOOM_LEVELS {
            let [sw, sh] = sizes[i - 1];
            let [dw, dh] = sizes[i];
            let b = step_buf((1.0 / sw as f64) as f32, (1.0 / sh as f64) as f32);
            let bg = group(&d, "post-bloom-down", &self.bl_dn_bgl, &[b.as_entire_binding(), view(&self.bloom_down_views[i - 1]), samp(&self.lin_clamp), view(&self.bloom_down_views[i])]);
            self.bloom_down_steps.push(Step { bg, wx: dw.div_ceil(8), wy: dh.div_ceil(8) });
        }
        // Additive tent upsample chain: 5+4 -> U4, U4+3 -> U3, ..., U1+0 -> U0
        for i in (0..BLOOM_LEVELS - 1).rev() {
            let [cw, ch] = sizes[i + 1];
            let [dw, dh] = sizes[i];
            let b = step_buf((1.0 / cw as f64) as f32, (1.0 / ch as f64) as f32);
            let coarse = if i == BLOOM_LEVELS - 2 { &self.bloom_down_views[i + 1] } else { &self.bloom_up_views[i + 1] };
            let bg = group(&d, "post-bloom-up", &self.bl_up_bgl, &[b.as_entire_binding(), view(coarse), view(&self.bloom_down_views[i]), samp(&self.lin_clamp), view(&self.bloom_up_views[i])]);
            self.bloom_up_steps.push(Step { bg, wx: dw.div_ceil(8), wy: dh.div_ceil(8) });
        }
        self.bloom_sizes = sizes;
        self.src_cache.clear();
        let hv = self.hdr_work_view.clone().unwrap();
        self.active_src = Some(self.src_group(&hv));
        self.uw_bg = None;
        self.uw_key = None;
    }

    /// The 8 floats of `ExpUniforms` for frame `frame` (`encodeCompute`).
    pub fn exposure_uniforms(p: &PostParams, frame: u32, snap: bool, dt: f64) -> [f32; 8] {
        let key = (p.key_value as f64).max(1e-4);
        let (mn, mx) = (p.min_exposure as f64, p.max_exposure as f64);
        let lo = mn.min(mx).max(1e-4);
        let hi = mn.max(mx).max(1e-4);
        let f = frame as f64;
        [
            ((f * 0.7548776662466927) % 1.0) as f32,
            ((f * 0.5698402909980532) % 1.0) as f32,
            if snap { 1.0 } else { (1.0 - (-dt * p.adapt_up as f64).exp()) as f32 },
            if snap { 1.0 } else { (1.0 - (-dt * p.adapt_down as f64).exp()) as f32 },
            (key / hi).log2() as f32,
            (key / lo).log2() as f32,
            0.0,
            0.0,
        ]
    }

    /// `encodeCompute`: all post compute work (underwater + metering/auto
    /// exposure + bloom) in one compute pass. `ocean_disp_view` is forwarded
    /// to the underwater lens (`ocean.dispViews[ocean.parity]` upstream).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_compute(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        hdr_color_view: &wgpu::TextureView,
        resolved_depth_view: &wgpu::TextureView,
        dt: f32,
        near_surface: bool,
        full_submerged: bool,
        underwater: &mut UnderwaterPass,
        ocean_disp_view: &wgpu::TextureView,
    ) {
        let p = self.params;
        let dt = dt as f64;
        let safe_dt = if dt > 0.0 { dt.min(1.0) } else { 0.0 };
        self.frame = (self.frame + 1) & 255;
        self.time = (self.time + safe_dt) % 4096.0;

        if p.auto_exposure {
            let ef = Self::exposure_uniforms(&p, self.frame, self.snap, safe_dt);
            self.queue.write_buffer(&self.exp_uni_buf, 0, bytemuck::cast_slice(&ef));
            self.snap = false;
        } else {
            self.snap = true;
        }

        // Only the dimensions, threshold and clamp affect this persistent buffer.
        if p.bloom_strength > 0.0 && (self.bloom_threshold != Some(p.bloom_threshold) || self.bloom_clamp != Some(p.bloom_clamp)) {
            let th = p.bloom_threshold as f64;
            let knee = (th * 0.5).max(1e-4);
            let bf = [
                (1.0 / self.width as f64) as f32,
                (1.0 / self.height as f64) as f32,
                p.bloom_clamp,
                0.0,
                (th - knee) as f32,
                (2.0 * knee) as f32,
                (0.25 / knee) as f32,
                th as f32,
            ];
            self.queue.write_buffer(&self.bloom_pre_buf, 0, bytemuck::cast_slice(&bf));
            self.bloom_threshold = Some(p.bloom_threshold);
            self.bloom_clamp = Some(p.bloom_clamp);
        }

        let cf: [f32; 16] = [
            p.exposure,
            if p.auto_exposure { 1.0 } else { 0.0 },
            p.key_value,
            p.bloom_strength,
            p.min_exposure.min(p.max_exposure),
            p.min_exposure.max(p.max_exposure),
            p.contrast,
            p.saturation,
            p.droplets.clamp(0.0, 1.0),
            self.time as f32,
            (self.width as f64 / self.height.max(1) as f64) as f32,
            self.height as f32,
            self.frame as f32,
            0.0,
            0.0,
            0.0,
        ];
        self.queue.write_buffer(&self.comp_uni_buf, 0, bytemuck::cast_slice(&cf));

        let hdr_work_view = self.hdr_work_view.clone().expect("set_size");
        let active_view = if near_surface { hdr_work_view.clone() } else { hdr_color_view.clone() };
        let src = self.src_group(&active_view);
        self.active_src = Some(src);

        if near_surface {
            let key = (hdr_color_view.clone(), resolved_depth_view.clone(), underwater.shaft_view.clone());
            if self.uw_bg.is_none() || self.uw_key.as_ref() != Some(&key) {
                self.uw_bg = Some(group(&self.device, "post-uw-apply", &self.uw_bgl, &[
                    self.shared_buf.as_entire_binding(),
                    samp(&self.lin_clamp),
                    view(hdr_color_view),
                    view(resolved_depth_view),
                    view(&underwater.lens_view),
                    view(&underwater.shaft_view),
                    view(&self.sky_cube),
                    view(&hdr_work_view),
                ]));
                self.uw_key = Some(key);
            }
        }

        if !near_surface && !p.auto_exposure && !(p.bloom_strength > 0.0) {
            return;
        }

        // Reset the lens reduction in the same command stream as its two dispatches.
        if near_surface && !full_submerged {
            encoder.clear_buffer(&underwater.lens_wet, 0, None);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("uw-post"), timestamp_writes: None });
        // 1. Underwater lens + half-res god rays + apply (skipped above water)
        if near_surface {
            underwater.encode_compute(&mut pass, hdr_color_view, resolved_depth_view, true, full_submerged, ocean_disp_view);
            pass.set_pipeline(&self.uw_pipe);
            pass.set_bind_group(0, self.uw_bg.as_ref(), &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        let sg = &self.src_cache[src].1;
        // 2. The dispatch boundary makes all 256 block means visible to the
        // reduction. Both kernels share the same pipeline layout.
        if p.auto_exposure {
            pass.set_pipeline(&self.meter_pipe);
            pass.set_bind_group(0, &sg.exp_bg, &[]);
            pass.dispatch_workgroups(16, 16, 1);
            pass.set_pipeline(&self.exp_pipe);
            pass.dispatch_workgroups(1, 1, 1);
        }
        // 3. Bloom: 13-tap Karis prefilter, 5 downsamples, 5 additive tent upsamples
        if p.bloom_strength > 0.0 {
            let [s0w, s0h] = self.bloom_sizes[0];
            pass.set_pipeline(if self.use_tiled_prefilter { &self.bl_pre_tiled_pipe } else { &self.bl_pre_pipe });
            pass.set_bind_group(0, &sg.bl_pre_bg, &[]);
            pass.dispatch_workgroups(s0w.div_ceil(8), s0h.div_ceil(8), 1);
            pass.set_pipeline(&self.bl_dn_pipe);
            for st in &self.bloom_down_steps {
                pass.set_bind_group(0, &st.bg, &[]);
                pass.dispatch_workgroups(st.wx, st.wy, 1);
            }
            pass.set_pipeline(&self.bl_up_pipe);
            for st in &self.bloom_up_steps {
                pass.set_bind_group(0, &st.bg, &[]);
                pass.dispatch_workgroups(st.wx, st.wy, 1);
            }
        }
    }

    /// `drawComposite`: the AgX + droplets + bloom composite as one
    /// full-screen triangle into an open render pass whose single colour
    /// target has `swap_format`.
    pub fn draw_composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(i) = self.active_src else { return };
        pass.set_pipeline(&self.comp_pipe);
        pass.set_bind_group(0, &self.src_cache[i].1.comp_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// CPU twin of the WGSL `agxUltraWater` (three.js AgX inset/outset and
/// contrast polynomial, Rec2020 working space), for tests and tooling.
#[allow(clippy::excessive_precision)] // the exact upstream literals
pub fn agx_ultra_water(c_in: [f32; 3], contrast: f32, saturation: f32) -> [f32; 3] {
    // WGSL mat3x3f(...) takes columns.
    type M = [[f32; 3]; 3];
    const SRGB_TO_REC2020: M = [[0.6274, 0.0691, 0.0164], [0.3293, 0.9195, 0.0880], [0.0433, 0.0113, 0.8956]];
    const REC2020_TO_SRGB: M = [[1.6605, -0.1246, -0.0182], [-0.5876, 1.1329, -0.1006], [-0.0728, -0.0083, 1.1187]];
    const AGX_INSET: M = [
        [0.856627153315983, 0.137318972929847, 0.11189821299995],
        [0.0951212405381588, 0.761241990602591, 0.0767994186031903],
        [0.0482516061458583, 0.101439036467562, 0.811302368396859],
    ];
    const AGX_OUTSET: M = [
        [1.1271005818144368, -0.1413297634984383, -0.14132976349843826],
        [-0.11060664309660323, 1.157823702216272, -0.11060664309660294],
        [-0.016493938717834573, -0.016493938717834257, 1.2519364065950405],
    ];
    let mul = |m: &M, v: [f32; 3]| [0, 1, 2].map(|r| m[0][r] * v[0] + m[1][r] * v[1] + m[2][r] * v[2]);
    let mut c = mul(&AGX_INSET, mul(&SRGB_TO_REC2020, c_in.map(|v| v.max(0.0))));
    c = c.map(|v| ((v.max(1e-10).log2() + 12.47393) / 16.5).clamp(0.0, 1.0));
    c = c.map(|x| {
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    });
    c = c.map(|v| v.max(0.0).powf(contrast));
    let l = c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
    c = c.map(|v| l + saturation * (v - l));
    c = mul(&AGX_OUTSET, c);
    mul(&REC2020_TO_SRGB, c.map(|v| v.max(0.0).powf(2.2))).map(|v| v.clamp(0.0, 1.0))
}

/// IEC 61966-2-1 sRGB encode as in `fs_post`.
pub fn srgb_encode(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { c.max(1e-6).powf(1.0 / 2.4) * 1.055 - 0.055 }
}
