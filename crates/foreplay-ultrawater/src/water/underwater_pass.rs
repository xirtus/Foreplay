//! Port of `src/water/UnderwaterPass.js`: the two underwater compute
//! sub-passes that run inside PostFX's single post-process compute pass.
//! - `cs_uw_lens` (64x36): water depth just inside the near plane, for the
//!   meniscus line, plus a "lens is wet" flag.
//! - `cs_uw_shafts` (half res): 24-step raymarched god rays through the live
//!   wave caustics and the sun/floater shadow maps.
//!
//! WGSL: `shaders/uw_lens.wgsl`, `shaders/uw_shafts.wgsl` (upstream text; both
//! include `WATER_UNIFORMS_WGSL`, bound from the shared water uniform buffer).

use crate::engine::bind::{self, group, samp, view};
use crate::engine::samplers::Samplers;
use wgpu::ShaderStages as S;

pub const LENS_W: u32 = 64;
pub const LENS_H: u32 = 36;

/// `UnderwaterPass.params`; main.js packs them into `WaterShared.underParams`
/// (floats 212..215) every frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnderwaterParams {
    pub scattering: f32,
    pub shafts: f32,
    pub shaft_range: f32,
    pub meniscus: f32,
}

impl Default for UnderwaterParams {
    fn default() -> Self {
        Self { scattering: 0.03, shafts: 2.0, shaft_range: 40.0, meniscus: 0.5 }
    }
}

/// The shore textures `cs_uw_lens` reads (`shore.texture/travel/surf/rockField` upstream).
pub struct ShoreViews<'a> {
    pub texture: &'a wgpu::TextureView,
    pub travel: &'a wgpu::TextureView,
    pub surf: &'a wgpu::TextureView,
    /// 2D array.
    pub rock_field: &'a wgpu::TextureView,
}

pub struct UnderwaterPass {
    device: wgpu::Device,
    pub params: UnderwaterParams,
    /// main.js packs this into `WaterShared` float 217 (`underFlags.y`, shaft jitter).
    pub frame_mod64: u32,
    pub lens_tex: wgpu::Texture,
    pub lens_view: wgpu::TextureView,
    /// 4-byte atomic flag; PostFX clears it before the lens dispatch.
    pub lens_wet: wgpu::Buffer,
    pub shaft_tex: wgpu::Texture,
    pub shaft_view: wgpu::TextureView,
    pub shaft_w: u32,
    pub shaft_h: u32,
    lens_bgl: wgpu::BindGroupLayout,
    lens_pipe: wgpu::ComputePipeline,
    /// `lensBg[ocean.parity]`, built on first use for each displacement view.
    lens_bg: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    shaft_bgl: wgpu::BindGroupLayout,
    shaft_pipe: wgpu::ComputePipeline,
    shaft_bg: Option<wgpu::BindGroup>,
    shaft_key: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::TextureView)>,
    shared_buf: wgpu::Buffer,
    lin_rep: wgpu::Sampler,
    lin_clamp: wgpu::Sampler,
    cmp: wgpu::Sampler,
    shore: [wgpu::TextureView; 4],
    caustics_near: wgpu::TextureView,
    caustics_deep: wgpu::TextureView,
    sun_depth: wgpu::TextureView,
    float_depth: wgpu::TextureView,
}

fn shaft_texture(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("uw-shafts"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let v = t.create_view(&Default::default());
    (t, v)
}

impl UnderwaterPass {
    /// `new UnderwaterPass(device, sharedBuf, ocean, shore, caustics, shadows, samplers)`.
    /// The ocean displacement view is passed per frame to [`Self::encode_compute`]
    /// (upstream indexes `ocean.dispViews[ocean.parity]`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        shared_buf: &wgpu::Buffer,
        shore: ShoreViews<'_>,
        caustics_near: &wgpu::TextureView,
        caustics_deep: &wgpu::TextureView,
        sun_depth_view: &wgpu::TextureView,
        float_depth_view: &wgpu::TextureView,
        samplers: &Samplers,
    ) -> Self {
        use wgpu::SamplerBindingType::{Comparison, Filtering};
        use wgpu::TextureViewDimension::{D2, D2Array};
        let c = S::COMPUTE;
        let lens_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uw-lens"),
            size: wgpu::Extent3d { width: LENS_W, height: LENS_H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let lens_view = lens_tex.create_view(&Default::default());
        let lens_wet = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-lens-wet"), size: 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

        let lens_bgl = bind::layout(device, "uw-lens", &[
            bind::uniform(0, c),
            bind::sampler(1, c, Filtering),
            bind::sampler(2, c, Filtering),
            bind::tex(3, c, D2Array),
            bind::tex(4, c, D2),
            bind::tex(5, c, D2),
            bind::tex(6, c, D2),
            bind::store_rgba16f(7),
            bind::tex(8, c, D2Array),
            bind::storage(9, c, false),
        ]);
        let lm = bind::module(device, "uw-lens", include_str!("../../shaders/uw_lens.wgsl"));
        let lens_pipe = bind::compute(device, "uw-lens", &bind::pipeline_layout(device, &lens_bgl), &lm, "cs_uw_lens");

        let shaft_bgl = bind::layout(device, "uw-shafts", &[
            bind::uniform(0, c),
            bind::sampler(1, c, Filtering),
            bind::sampler(2, c, Comparison),
            bind::tex(3, c, D2),
            bind::tex(4, c, D2),
            bind::depth(5, c),
            bind::depth(6, c),
            bind::tex(7, c, D2),
            bind::depth(8, c),
            bind::store_rgba16f(9),
            bind::storage(10, c, true),
        ]);
        let sm = bind::module(device, "uw-shafts", include_str!("../../shaders/uw_shafts.wgsl"));
        let shaft_pipe = bind::compute(device, "uw-shafts", &bind::pipeline_layout(device, &shaft_bgl), &sm, "cs_uw_shafts");

        let (shaft_tex, shaft_view) = shaft_texture(device, 1, 1);
        let mut s = Self {
            device: device.clone(),
            params: UnderwaterParams::default(),
            frame_mod64: 0,
            lens_tex,
            lens_view,
            lens_wet,
            shaft_tex,
            shaft_view,
            shaft_w: 0,
            shaft_h: 0,
            lens_bgl,
            lens_pipe,
            lens_bg: Vec::new(),
            shaft_bgl,
            shaft_pipe,
            shaft_bg: None,
            shaft_key: None,
            shared_buf: shared_buf.clone(),
            lin_rep: samplers.lin_rep.clone(),
            lin_clamp: samplers.lin_clamp.clone(),
            cmp: samplers.cmp.clone(),
            shore: [shore.texture.clone(), shore.travel.clone(), shore.surf.clone(), shore.rock_field.clone()],
            caustics_near: caustics_near.clone(),
            caustics_deep: caustics_deep.clone(),
            sun_depth: sun_depth_view.clone(),
            float_depth: float_depth_view.clone(),
        };
        s.set_size(64, 64);
        s
    }

    /// `setSize`: half-resolution (rounded up) shaft target.
    pub fn set_size(&mut self, w: u32, h: u32) {
        let sw = w.div_ceil(2).max(1);
        let sh = h.div_ceil(2).max(1);
        if sw == self.shaft_w && sh == self.shaft_h {
            return;
        }
        self.shaft_w = sw;
        self.shaft_h = sh;
        (self.shaft_tex, self.shaft_view) = shaft_texture(&self.device, sw, sh);
        self.shaft_bg = None;
    }

    fn lens_group(&mut self, disp_view: &wgpu::TextureView) -> usize {
        if let Some(i) = self.lens_bg.iter().position(|(v, _)| v == disp_view) {
            return i;
        }
        if self.lens_bg.len() >= 2 {
            self.lens_bg.remove(0);
        }
        let bg = group(&self.device, "uw-lens", &self.lens_bgl, &[
            self.shared_buf.as_entire_binding(),
            samp(&self.lin_rep),
            samp(&self.lin_clamp),
            view(disp_view),
            view(&self.shore[0]),
            view(&self.shore[1]),
            view(&self.shore[2]),
            view(&self.lens_view),
            view(&self.shore[3]),
            self.lens_wet.as_entire_binding(),
        ]);
        self.lens_bg.push((disp_view.clone(), bg));
        self.lens_bg.len() - 1
    }

    /// `encodeCompute`: lens depth + half-res god rays inside the shared
    /// post-process compute pass. `ocean_disp_view` is the ocean's current
    /// displacement array (`ocean.dispViews[ocean.parity]`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_compute(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        hdr_color_view: &wgpu::TextureView,
        resolved_depth_view: &wgpu::TextureView,
        near_surface: bool,
        full_submerged: bool,
        ocean_disp_view: &wgpu::TextureView,
    ) {
        if !near_surface {
            return;
        }
        self.frame_mod64 = (self.frame_mod64 + 1) & 63;
        if !full_submerged {
            let i = self.lens_group(ocean_disp_view);
            pass.set_pipeline(&self.lens_pipe);
            pass.set_bind_group(0, &self.lens_bg[i].1, &[]);
            pass.dispatch_workgroups(LENS_W.div_ceil(8), LENS_H.div_ceil(8), 1);
        }
        if self.params.shafts > 0.0 {
            let key = (hdr_color_view.clone(), resolved_depth_view.clone(), self.shaft_view.clone());
            if self.shaft_bg.is_none() || self.shaft_key.as_ref() != Some(&key) {
                self.shaft_bg = Some(group(&self.device, "uw-shafts", &self.shaft_bgl, &[
                    self.shared_buf.as_entire_binding(),
                    samp(&self.lin_rep),
                    samp(&self.cmp),
                    view(&self.caustics_near),
                    view(&self.caustics_deep),
                    view(&self.sun_depth),
                    view(&self.float_depth),
                    view(hdr_color_view),
                    view(resolved_depth_view),
                    view(&self.shaft_view),
                    self.lens_wet.as_entire_binding(),
                ]));
                self.shaft_key = Some(key);
            }
            pass.set_pipeline(&self.shaft_pipe);
            pass.set_bind_group(0, self.shaft_bg.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(self.shaft_w.div_ceil(8), self.shaft_h.div_ceil(8), 1);
        }
    }
}
