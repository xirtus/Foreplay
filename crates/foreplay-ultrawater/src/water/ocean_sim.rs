//! Port of `src/water/OceanSim.js`: four 256² Tessendorf cascades in one
//! compute pass (spectrum init when dirty, fused evolve + radix-4 row FFT,
//! column FFT + Jacobian/turbulence/LEAN slope assembly, mip pyramids, mean
//! slope variance). The WGSL is the upstream shader text (`shaders/ocean_*.wgsl`).

use crate::gpu::mipgen::{MipGenerator, MipPlan};

pub const N: u32 = 256;
/// Cascade tile lengths in metres. The 2.1 m band feeds slope/roughness only.
pub const CASCADE_LENGTHS: [f32; 4] = [600.0, 85.0, 12.0, 2.1];
const G: f32 = 9.81;
/// Loop period of the dispersion (s); phases are quantised so the sea repeats.
pub const LOOP: f32 = 300.0;
pub const CASCADES: u32 = 4;
/// Layers 0..2 carry displacement; layer 3 is slope only.
pub const DISP_LAYERS: u32 = 3;
pub const MIP_COUNT: u32 = 9;

/// `defaultOceanParams()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OceanParams {
    pub wind_speed: f32,
    pub wind_direction: f32,
    pub fetch_km: f32,
    pub spread_blend: f32,
    pub wind_swell: f32,
    pub gamma: f32,
    pub short_waves_fade: f32,
    pub capillary_fade: f32,
    pub wave_scale: f32,
    pub swell_scale: f32,
    pub swell_wind_speed: f32,
    pub swell_direction: f32,
    pub swell_fetch_km: f32,
    pub swell_swell: f32,
    pub choppiness: f32,
    pub foam_recovery: f32,
    pub time_scale: f32,
}

impl Default for OceanParams {
    fn default() -> Self {
        Self {
            wind_speed: 9.0,
            wind_direction: 20.0,
            fetch_km: 120.0,
            spread_blend: 0.85,
            wind_swell: 0.25,
            gamma: 3.3,
            short_waves_fade: 0.04,
            capillary_fade: 0.08,
            wave_scale: 1.0,
            swell_scale: 0.7,
            swell_wind_speed: 7.0,
            swell_direction: -15.0,
            swell_fetch_km: 900.0,
            swell_swell: 1.0,
            choppiness: 0.85,
            foam_recovery: 0.7,
            time_scale: 1.0,
        }
    }
}

/// `jonswapParams`: (alpha, peak angular frequency) from wind speed and fetch.
pub fn jonswap_params(wind_speed: f32, fetch_km: f32) -> (f32, f32) {
    let fetch = fetch_km * 1000.0;
    let alpha = 0.076 * ((G * fetch) / (wind_speed * wind_speed)).powf(-0.22);
    let peak = 22.0 * ((wind_speed * fetch) / (G * G)).powf(-0.33);
    (alpha, peak)
}

/// The 28 floats of `InitUniforms` (`_writeInitUniforms`).
pub fn init_uniforms(p: &OceanParams) -> [f32; 28] {
    let (wa, wp) = jonswap_params(p.wind_speed, p.fetch_km);
    let (sa, sp) = jonswap_params(p.swell_wind_speed, p.swell_fetch_km);
    let rad = std::f32::consts::PI / 180.0;
    let tau = 2.0 * std::f32::consts::PI;
    let l = CASCADE_LENGTHS;
    [
        p.wave_scale, p.wind_direction * rad, p.spread_blend, p.wind_swell,
        p.swell_scale * p.wave_scale, p.swell_direction * rad, 1.0, p.swell_swell,
        wa, wp, p.gamma, p.short_waves_fade,
        sa, sp, p.gamma, p.short_waves_fade,
        l[0], l[1], l[2], l[3],
        (tau / l[1]) * 6.0, (tau / l[2]) * 6.0, (tau / l[3]) * 6.0, 0.0,
        p.capillary_fade, 1337.0, 0.0, 0.0,
    ]
}

pub struct OceanSim {
    pub params: OceanParams,
    pub time: f32,
    pub dirty: bool,
    parity: usize,
    needs_clear: bool,
    queue: wgpu::Queue,
    init_uniform: wgpu::Buffer,
    step_uniform: wgpu::Buffer,
    pub slope_var: wgpu::Buffer,
    pub disp_tex: [wgpu::Texture; 2],
    pub slope_tex: wgpu::Texture,
    disp_views: [wgpu::TextureView; 2],
    slope_view: wgpu::TextureView,
    disp_mips: [MipPlan; 2],
    slope_mips: MipPlan,
    init_pipe: wgpu::ComputePipeline,
    init_bg: wgpu::BindGroup,
    h_pipe: wgpu::ComputePipeline,
    h_bg: wgpu::BindGroup,
    v_pipe: wgpu::ComputePipeline,
    v_bg: [wgpu::BindGroup; 2],
    var_pipe: wgpu::ComputePipeline,
    var_bg: wgpu::BindGroup,
    clear_pipe: wgpu::ComputePipeline,
    clear_bg: [wgpu::BindGroup; 2],
}

fn buf_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None }
}
fn store_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2Array }, count: None }
}
fn pipeline(device: &wgpu::Device, label: &str, code: &str, entry: &str, bgl: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(code.into()) });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(bgl)], immediate_size: 0 })),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}
fn bind(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, res: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = res.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
}

impl OceanSim {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, mipgen: &mut MipGenerator, params: OceanParams) -> Self {
        use wgpu::BufferBindingType::{Storage, Uniform};
        let layer_bytes = (N * N * 16) as u64;
        let stor = wgpu::BufferUsages::STORAGE;
        let mk = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let h0 = mk("ocean-h0", CASCADES as u64 * layer_bytes, stor);
        let mid0 = mk("ocean-mid0", DISP_LAYERS as u64 * layer_bytes, stor);
        let mid1 = mk("ocean-mid1", CASCADES as u64 * layer_bytes, stor);
        let slope_var = mk("ocean-slope-var", 16, stor | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let init_uniform = mk("ocean-init-u", 112, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let step_uniform = mk("ocean-step-u", 32, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);

        let mk_arr = |label, layers| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: layers },
            mip_level_count: MIP_COUNT,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let disp_tex = [mk_arr("ocean-disp-0", DISP_LAYERS), mk_arr("ocean-disp-1", DISP_LAYERS)];
        let slope_tex = mk_arr("ocean-slope", CASCADES);
        let view = |t: &wgpu::Texture, layers: u32, mips: u32| t.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(layers),
            base_mip_level: 0,
            mip_level_count: Some(mips),
            ..Default::default()
        });
        let disp_views = [view(&disp_tex[0], DISP_LAYERS, MIP_COUNT), view(&disp_tex[1], DISP_LAYERS, MIP_COUNT)];
        let slope_view = view(&slope_tex, CASCADES, MIP_COUNT);
        let disp_base = [view(&disp_tex[0], DISP_LAYERS, 1), view(&disp_tex[1], DISP_LAYERS, 1)];
        let slope_base = view(&slope_tex, CASCADES, 1);
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let disp_mips = [
            mipgen.prepare_pow2(&disp_tex[0], N, N, MIP_COUNT, DISP_LAYERS, f16),
            mipgen.prepare_pow2(&disp_tex[1], N, N, MIP_COUNT, DISP_LAYERS, f16),
        ];
        let slope_mips = mipgen.prepare_pow2(&slope_tex, N, N, MIP_COUNT, CASCADES, f16);

        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries });
        let init_bgl = layout(&[buf_entry(0, Uniform), buf_entry(1, Storage { read_only: false })]);
        let init_pipe = pipeline(device, "ocean-init", include_str!("../../shaders/ocean_init.wgsl"), "cs_init_spectrum", &init_bgl);
        let init_bg = bind(device, &init_bgl, &[init_uniform.as_entire_binding(), h0.as_entire_binding()]);

        let h_bgl = layout(&[buf_entry(0, Uniform), buf_entry(1, Storage { read_only: true }), buf_entry(2, Storage { read_only: false }), buf_entry(3, Storage { read_only: false })]);
        let h_pipe = pipeline(device, "ocean-fft-h", include_str!("../../shaders/ocean_fft_h.wgsl"), "cs_fft_horizontal", &h_bgl);
        let h_bg = bind(device, &h_bgl, &[step_uniform.as_entire_binding(), h0.as_entire_binding(), mid0.as_entire_binding(), mid1.as_entire_binding()]);

        let v_bgl = layout(&[buf_entry(0, Uniform), buf_entry(1, Storage { read_only: true }), buf_entry(2, Storage { read_only: true }), tex_entry(3), store_entry(4), store_entry(5)]);
        let v_pipe = pipeline(device, "ocean-fft-v", include_str!("../../shaders/ocean_fft_v.wgsl"), "cs_fft_vertical_assemble", &v_bgl);
        let v_bg = [0usize, 1].map(|prev| bind(device, &v_bgl, &[
            step_uniform.as_entire_binding(),
            mid0.as_entire_binding(),
            mid1.as_entire_binding(),
            wgpu::BindingResource::TextureView(&disp_base[prev]),
            wgpu::BindingResource::TextureView(&disp_base[prev ^ 1]),
            wgpu::BindingResource::TextureView(&slope_base),
        ]));

        let var_bgl = layout(&[tex_entry(0), buf_entry(1, Storage { read_only: false })]);
        let var_pipe = pipeline(device, "ocean-slope-var", include_str!("../../shaders/ocean_slope_var.wgsl"), "cs_slope_var", &var_bgl);
        let var_bg = bind(device, &var_bgl, &[wgpu::BindingResource::TextureView(&slope_view), slope_var.as_entire_binding()]);

        let clr_bgl = layout(&[store_entry(0)]);
        let clear_pipe = pipeline(device, "ocean-clear-turb", include_str!("../../shaders/ocean_clear_turb.wgsl"), "cs_clear_turb", &clr_bgl);
        let clear_bg = [0usize, 1].map(|i| bind(device, &clr_bgl, &[wgpu::BindingResource::TextureView(&disp_base[i])]));

        Self {
            params, time: 0.0, dirty: true, parity: 0, needs_clear: true, queue: queue.clone(),
            init_uniform, step_uniform, slope_var, disp_tex, slope_tex, disp_views, slope_view, disp_mips, slope_mips,
            init_pipe, init_bg, h_pipe, h_bg, v_pipe, v_bg, var_pipe, var_bg, clear_pipe, clear_bg,
        }
    }

    /// Camera cut: restart the clock and clear the foam memory.
    pub fn reset(&mut self) {
        self.time = 0.0;
        self.parity = 0;
        self.needs_clear = true;
    }

    /// Displacement array of the latest frame (3 layers, 9 mips): xyz offset, w turbulence.
    pub fn current_disp_view(&self) -> &wgpu::TextureView { &self.disp_views[self.parity] }
    pub fn current_disp_texture(&self) -> &wgpu::Texture { &self.disp_tex[self.parity] }
    /// `dispViews[p]`: the displacement array view of ping-pong slot `p` (0 or 1).
    /// Consumers build one bind group per slot and pick it with [`Self::parity`].
    pub fn disp_view(&self, p: usize) -> &wgpu::TextureView { &self.disp_views[p] }
    /// `parity`: the slot holding the latest frame.
    pub fn parity(&self) -> usize { self.parity }
    /// Slope array (4 layers, 9 mips): slope xy and its squares (LEAN moments).
    pub fn slope_view(&self) -> &wgpu::TextureView { &self.slope_view }

    /// `encode`: everything for one frame into an open compute pass.
    pub fn encode(&mut self, pass: &mut wgpu::ComputePass<'_>, dt: f32) {
        if self.needs_clear {
            pass.set_pipeline(&self.clear_pipe);
            pass.set_bind_group(0, &self.clear_bg[self.parity], &[]);
            pass.dispatch_workgroups(32, 32, DISP_LAYERS);
            self.needs_clear = false;
        }
        let p = self.params;
        let sim_dt = dt * p.time_scale;
        self.time = (self.time + sim_dt) % LOOP;
        if self.dirty {
            self.queue.write_buffer(&self.init_uniform, 0, bytemuck::cast_slice(&init_uniforms(&p)));
            pass.set_pipeline(&self.init_pipe);
            pass.set_bind_group(0, &self.init_bg, &[]);
            pass.dispatch_workgroups(32, 32, CASCADES);
            self.dirty = false;
        }
        let l = CASCADE_LENGTHS;
        let step = [l[0], l[1], l[2], l[3], self.time, p.choppiness, sim_dt, p.foam_recovery];
        self.queue.write_buffer(&self.step_uniform, 0, bytemuck::cast_slice(&step));

        pass.set_pipeline(&self.h_pipe);
        pass.set_bind_group(0, &self.h_bg, &[]);
        pass.dispatch_workgroups(1, N, CASCADES);

        let prev = self.parity;
        let next = prev ^ 1;
        pass.set_pipeline(&self.v_pipe);
        pass.set_bind_group(0, &self.v_bg[prev], &[]);
        pass.dispatch_workgroups(N, 1, CASCADES);

        MipGenerator::encode(pass, &self.disp_mips[next]);
        MipGenerator::encode(pass, &self.slope_mips);
        pass.set_pipeline(&self.var_pipe);
        pass.set_bind_group(0, &self.var_bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        self.parity = next;
    }
}
