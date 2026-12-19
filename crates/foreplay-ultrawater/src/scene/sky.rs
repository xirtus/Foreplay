//! Port of `src/scene/sky.js` (`SkySystem`): Hillaire HDR sky + cumulus clouds
//! baked into a 1024² x 6 rgba16float cube (11 mips), a 32² cosine irradiance
//! cube, a 64² x 5-mip GGX prefiltered cube, the staged tour bake, and the
//! zero-overdraw background pass (reversed-Z, `depth == 0` equal test) with
//! the limb-darkened analytic sun disc.
//! The WGSL is the upstream shader text (`shaders/sky_*.wgsl`).

use std::collections::HashMap;

use super::atmosphere::{
    atmosphere_coefficients, bind, compute_pipeline, layout, sampler_entry, store_entry, tex_entry, transmittance, uniform_entry, AtmoKey,
    Atmosphere, OBSERVER_ALTITUDE,
};
use crate::gpu::mipgen::{MipGenerator, MipPlan};

pub const CUBE_SIZE: u32 = 1024;
pub const IRR_SIZE: u32 = 32;
pub const PREF_SIZE: u32 = 64;
pub const PREF_MIPS: u32 = 5;
pub const CLOUD_SIZE: u32 = 96;
/// Rows of the tour cube baked per `prepare_tour` call.
pub const BAND_ROWS: u32 = 8;
/// `log2(CUBE_SIZE)`: the roughest cube mip, written to `WaterShared.absorptionSkyLod.w`.
pub const MAX_LOD: u32 = 10;

/// `SkySystem.params` (degrees, unitless, multiplier of solar illuminance).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyParams {
    pub elevation: f32,
    pub azimuth: f32,
    pub turbidity: f32,
    pub rayleigh: f32,
    pub cloud_coverage: f32,
    pub sun_intensity: f32,
}

impl Default for SkyParams {
    fn default() -> Self {
        Self { elevation: 3.5, azimuth: 205.0, turbidity: 1.8, rayleigh: 1.0, cloud_coverage: 0.38, sun_intensity: 9.0 }
    }
}

/// The shared samplers of `main.js` (`samplers.linRep`, `.linClamp`, `.cmp`).
pub struct Samplers {
    pub lin_rep: wgpu::Sampler,
    pub lin_clamp: wgpu::Sampler,
    pub cmp: wgpu::Sampler,
}

impl Samplers {
    /// The exact descriptors `main.js` creates.
    pub fn new(device: &wgpu::Device) -> Self {
        use wgpu::{AddressMode::*, FilterMode::Linear, MipmapFilterMode};
        let lin_rep = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uw-lin-rep"),
            address_mode_u: Repeat,
            address_mode_v: Repeat,
            mag_filter: Linear,
            min_filter: Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let lin_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uw-lin-clamp"),
            address_mode_u: ClampToEdge,
            address_mode_v: ClampToEdge,
            mag_filter: Linear,
            min_filter: Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uw-cmp"),
            address_mode_u: ClampToEdge,
            address_mode_v: ClampToEdge,
            mag_filter: Linear,
            min_filter: Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        Self { lin_rep, lin_clamp, cmp }
    }
}

/// `smoothstepJs`.
pub fn smoothstep_js(x: f64, a: f64, b: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `matchesSky(next, p, elevation, azimuth, cloudCoverage)`: is the staged
/// tour bake `next` the sky these angles and the live medium would give?
pub fn matches_sky(next: Option<&SkyParams>, p: &SkyParams, elevation: f32, azimuth: f32, cloud_coverage: f32) -> bool {
    next.is_some_and(|n| {
        n.elevation == elevation
            && n.azimuth == azimuth
            && n.cloud_coverage == cloud_coverage
            && n.turbidity == p.turbidity
            && n.rayleigh == p.rayleigh
            && n.sun_intensity == p.sun_intensity
    })
}

/// What `_writeSun` derives from the parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunState {
    /// Unit vector towards the sun, y up.
    pub dir: [f64; 3],
    /// Sun radiance at the observer (transmittance x intensity x horizon fade).
    pub color: [f64; 3],
    /// The 20 floats of `AtmoUniforms` (`this._atmoF32`); index 11 is the first tour row.
    pub atmo: [f32; 20],
}

/// `_writeSun(p, sunDir, sunColor)` without the upload.
pub fn sun_state(p: &SkyParams) -> SunState {
    use std::f64::consts::PI;
    let (elevation, azimuth) = (p.elevation as f64, p.azimuth as f64);
    let phi = ((90.0 - elevation) * PI) / 180.0;
    let theta = (azimuth * PI) / 180.0;
    // Spherical coordinates (r=1, polar phi, azimuth theta): (sin(phi)*sin(theta), cos(phi), sin(phi)*cos(theta))
    let sin_phi = phi.sin();
    let dir = [sin_phi * theta.sin(), phi.cos(), sin_phi * theta.cos()];

    let c = atmosphere_coefficients(p.turbidity as f64, p.rayleigh as f64);
    let t = transmittance(&c, OBSERVER_ALTITUDE, dir[1].max(0.0));
    let fade = smoothstep_js(elevation, -2.0, 2.0);
    let sc = p.sun_intensity as f64 * fade;
    let color = [t[0] * sc, t[1] * sc, t[2] * sc];

    let f = |v: f64| v as f32;
    let atmo = [
        f(c.rayleigh[0]), f(c.rayleigh[1]), f(c.rayleigh[2]), f(PI * p.sun_intensity as f64),
        f(c.ozone[0]), f(c.ozone[1]), f(c.ozone[2]), f(dir[1]),
        f(c.mie_scattering), f(c.mie_extinction), p.cloud_coverage, 0.0,
        f(dir[0]), f(dir[1]), f(dir[2]), 0.0,
        f(color[0]), f(color[1]), f(color[2]), 0.0,
    ];
    SunState { dir, color, atmo }
}

/// `this._next`: the tour sky being staged and how many rows are done.
#[derive(Clone, Copy, Debug)]
struct TourBake {
    params: SkyParams,
    row: u32,
}

struct PrefMip {
    sz: u32,
    _buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

/// `class SkySystem`.
pub struct SkySystem {
    pub params: SkyParams,
    pub cube_size: u32,
    /// How often a staged tour sky replaced a live bake.
    pub tour_copies: u32,
    /// `maxLod` = log2(cube size).
    pub max_lod: f32,
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub atmosphere: Atmosphere,
    /// Sky cube (rgba16float, 11 mips): rgb radiance, a = cloud visibility of the sun.
    pub cube_tex: wgpu::Texture,
    /// `sky.cube`: cube view over every mip.
    pub cube: wgpu::TextureView,
    pub irr_tex: wgpu::Texture,
    /// `sky.irrCube`: cosine-convolved irradiance (32²).
    pub irr_cube: wgpu::TextureView,
    pub pref_tex: wgpu::Texture,
    /// `sky.prefCube`: GGX prefiltered radiance, mip m = roughness m/4.
    pub pref_cube: wgpu::TextureView,
    pub cloud_tex: wgpu::Texture,
    pub cloud_ready: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    atmo_buf: wgpu::Buffer,
    atmo_f32: [f32; 20],
    cube_mip_plan: MipPlan,
    irr_pipe: wgpu::ComputePipeline,
    irr_bg: wgpu::BindGroup,
    pref_pipe: wgpu::ComputePipeline,
    pref_mips: Vec<PrefMip>,
    cloud_pipe: wgpu::ComputePipeline,
    cloud_bg: wgpu::BindGroup,
    bake_pipe: wgpu::ComputePipeline,
    bake_bg: wgpu::BindGroup,
    tour_tex: Option<wgpu::Texture>,
    tour_bg: Option<wgpu::BindGroup>,
    bg_bgl: wgpu::BindGroupLayout,
    bg_mod: wgpu::ShaderModule,
    bg_bg: wgpu::BindGroup,
    bg_pipes: HashMap<u32, wgpu::RenderPipeline>,
    next: Option<TourBake>,
}

impl SkySystem {
    /// `new SkySystem(device, mipgen, sharedBuf, samplers, msaa, stageTour)`.
    /// `shared_buf` is the `WaterShared` uniform (`WATER_SHARED_BYTES`, 2128 bytes upstream).
    ///
    /// Port note: the sky, irradiance and prefilter textures also get `COPY_SRC`
    /// (upstream has none) so tests and captures can read them back.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, mipgen: &mut MipGenerator, shared_buf: &wgpu::Buffer, samplers: &Samplers, msaa: u32, stage_tour: bool) -> Self {
        use wgpu::BindingResource::{Sampler, TextureView};
        use wgpu::TextureViewDimension::{Cube, D2Array, D2, D3};
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let usage_rw = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC;

        let atmo_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-atmo-u"), size: 80, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let atmosphere = Atmosphere::new(device, &atmo_buf, &samplers.lin_clamp);

        let mip_count = MAX_LOD + 1;
        let tex = |label, size: u32, layers: u32, mips: u32, usage| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: f16,
            usage,
            view_formats: &[],
        });
        let cube_tex = tex("uw-sky-cube", CUBE_SIZE, 6, mip_count, usage_rw | if stage_tour { wgpu::TextureUsages::COPY_DST } else { wgpu::TextureUsages::empty() });
        let view = |t: &wgpu::Texture, dim, base: u32, count: u32| t.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(dim),
            base_array_layer: 0,
            array_layer_count: Some(6),
            base_mip_level: base,
            mip_level_count: Some(count),
            ..Default::default()
        });
        let cube = view(&cube_tex, Cube, 0, mip_count);
        let cube_mip0 = view(&cube_tex, D2Array, 0, 1);
        let cube_mip_plan = mipgen.prepare_pow2(&cube_tex, CUBE_SIZE, CUBE_SIZE, mip_count, 6, f16);

        // PMREM diffuse irradiance (32^2 x 6) & GGX specular prefilter (64^2 x 6, 5 mips): baked strictly on sun updates.
        let irr_tex = tex("uw-sky-irr-cube", IRR_SIZE, 6, 1, usage_rw);
        let irr_cube = view(&irr_tex, Cube, 0, 1);
        let irr_storage = view(&irr_tex, D2Array, 0, 1);
        let pref_tex = tex("uw-sky-pref-cube", PREF_SIZE, 6, PREF_MIPS, usage_rw);
        let pref_cube = view(&pref_tex, Cube, 0, PREF_MIPS);

        let irr_bgl = layout(device, "uw-sky-irr", &[tex_entry(0, Cube), sampler_entry(1), store_entry(2, f16, D2Array)]);
        let irr_pipe = compute_pipeline(device, "uw-sky-irr", include_str!("../../shaders/sky_irr_bake.wgsl"), "cs_bake_sky_irr", &irr_bgl);
        let irr_bg = bind(device, "uw-sky-irr", &irr_bgl, &[TextureView(&cube), Sampler(&samplers.lin_clamp), TextureView(&irr_storage)]);

        let pref_bgl = layout(device, "uw-sky-pref", &[uniform_entry(0), tex_entry(1, Cube), sampler_entry(2), store_entry(3, f16, D2Array)]);
        let pref_pipe = compute_pipeline(device, "uw-sky-pref", include_str!("../../shaders/sky_pref_bake.wgsl"), "cs_bake_sky_pref", &pref_bgl);
        let pref_mips = (0..PREF_MIPS)
            .map(|m| {
                let sz = (PREF_SIZE >> m).max(1);
                let rough = m as f32 / (PREF_MIPS - 1) as f32;
                let buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-sky-pref-u"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let mut bytes = [0u8; 16];
                bytes[0..4].copy_from_slice(&sz.to_le_bytes());
                bytes[8..12].copy_from_slice(&rough.to_le_bytes());
                queue.write_buffer(&buf, 0, &bytes);
                let v = view(&pref_tex, D2Array, m, 1);
                let bg = bind(device, "uw-sky-pref", &pref_bgl, &[buf.as_entire_binding(), TextureView(&cube), Sampler(&samplers.lin_clamp), TextureView(&v)]);
                PrefMip { sz, _buf: buf, bg }
            })
            .collect();

        let cloud_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uw-cloud-noise"),
            size: wgpu::Extent3d { width: CLOUD_SIZE, height: CLOUD_SIZE, depth_or_array_layers: CLOUD_SIZE },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let cloud_view = cloud_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(D3), ..Default::default() });
        let cloud_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uw-cloud-rep"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let cloud_bgl = layout(device, "uw-cloud-noise", &[store_entry(0, wgpu::TextureFormat::Rgba8Unorm, D3)]);
        let cloud_pipe = compute_pipeline(device, "uw-cloud-noise", include_str!("../../shaders/sky_cloud_noise.wgsl"), "cs_cloud_noise", &cloud_bgl);
        let cloud_bg = bind(device, "uw-cloud-noise", &cloud_bgl, &[TextureView(&cloud_view)]);

        let bake_bgl = layout(device, "uw-sky-bake", &[uniform_entry(0), tex_entry(1, D2), tex_entry(2, D2), sampler_entry(3), store_entry(4, f16, D2Array), tex_entry(5, D3), sampler_entry(6)]);
        let bake_pipe = compute_pipeline(device, "uw-sky-bake", include_str!("../../shaders/sky_cube_bake.wgsl"), "cs_bake_sky_cube", &bake_bgl);
        let bake_group = |output: &wgpu::TextureView| bind(device, "uw-sky-bake", &bake_bgl, &[
            atmo_buf.as_entire_binding(),
            TextureView(&atmosphere.trans_view),
            TextureView(&atmosphere.sky_view),
            Sampler(&samplers.lin_clamp),
            TextureView(output),
            TextureView(&cloud_view),
            Sampler(&cloud_sampler),
        ]);
        let bake_bg = bake_group(&cube_mip0);
        let (tour_tex, tour_bg) = if stage_tour {
            // A single desktop mip (48 MiB). The active cube, irradiance and
            // specular maps keep their views and bindings across every cut.
            let t = tex("uw-tour-sky", CUBE_SIZE, 6, 1, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC);
            let bg = bake_group(&view(&t, D2Array, 0, 1));
            (Some(t), Some(bg))
        } else {
            (None, None)
        };

        let bg_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uw-sky-bg"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: Cube, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let bg_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-sky-bg"), source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/sky_bg.wgsl").into()) });
        let bg_bg = bind(device, "uw-sky-bg", &bg_bgl, &[shared_buf.as_entire_binding(), TextureView(&cube), Sampler(&samplers.lin_clamp)]);

        let mut sky = Self {
            params: SkyParams::default(),
            cube_size: CUBE_SIZE,
            tour_copies: 0,
            max_lod: MAX_LOD as f32,
            sun_dir: [0.0, 1.0, 0.0],
            sun_color: [1.0, 1.0, 1.0],
            atmosphere,
            cube_tex,
            cube,
            irr_tex,
            irr_cube,
            pref_tex,
            pref_cube,
            cloud_tex,
            cloud_ready: false,
            device: device.clone(),
            queue: queue.clone(),
            atmo_buf,
            atmo_f32: [0.0; 20],
            cube_mip_plan,
            irr_pipe,
            irr_bg,
            pref_pipe,
            pref_mips,
            cloud_pipe,
            cloud_bg,
            bake_pipe,
            bake_bg,
            tour_tex,
            tour_bg,
            bg_bgl,
            bg_mod,
            bg_bg,
            bg_pipes: HashMap::new(),
            next: None,
        };
        sky.get_bg_pipeline(msaa);
        sky
    }

    /// `getBgPipeline(msaa)`: the background pipeline for an rgba16float HDR
    /// target with a depth32float reversed-Z buffer, cached per sample count.
    pub fn get_bg_pipeline(&mut self, msaa: u32) -> &wgpu::RenderPipeline {
        let (device, bgl, module) = (&self.device, &self.bg_bgl, &self.bg_mod);
        self.bg_pipes.entry(msaa).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("uw-sky-bg"),
                layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("uw-sky-bg"), bind_group_layouts: &[Some(bgl)], immediate_size: 0 })),
                vertex: wgpu::VertexState { module, entry_point: Some("vs_sky_bg"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_sky_bg"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba16Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Equal),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: msaa, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// `_writeSun(p, sunDir, sunColor)`: fills `atmo_f32`, uploads it, returns (dir, colour).
    fn write_sun(&mut self, p: &SkyParams) -> ([f32; 3], [f32; 3]) {
        let s = sun_state(p);
        self.atmo_f32 = s.atmo;
        self.queue.write_buffer(&self.atmo_buf, 0, bytemuck::cast_slice(&self.atmo_f32));
        (s.dir.map(|v| v as f32), s.color.map(|v| v as f32))
    }

    /// `_prepareTables(pass, p)`.
    fn prepare_tables(&mut self, pass: &mut wgpu::ComputePass<'_>, p: &SkyParams) {
        self.atmosphere.encode(pass, Some(AtmoKey { turbidity: p.turbidity, rayleigh: p.rayleigh, elevation: p.elevation, sun_intensity: p.sun_intensity }));
        if !self.cloud_ready && p.cloud_coverage > 0.0 {
            pass.set_pipeline(&self.cloud_pipe);
            pass.set_bind_group(0, &self.cloud_bg, &[]);
            pass.dispatch_workgroups(CLOUD_SIZE / 4, CLOUD_SIZE / 4, CLOUD_SIZE / 4);
            self.cloud_ready = true;
        }
    }

    /// `prepareTour(encoder, [elevation, azimuth, cloudCoverage = .36])`.
    /// Bakes the next `BAND_ROWS` rows of the upcoming tour shot's sky into the
    /// staging cube. Call only on tour frames without a live sky update: the
    /// atmosphere tables and their uniform are private to the baker. Scene
    /// draws read the finished maps and `WaterShared`, so lighting stays put.
    pub fn prepare_tour(&mut self, encoder: &mut wgpu::CommandEncoder, elevation: f32, azimuth: f32, cloud_coverage: Option<f32>) {
        if self.tour_tex.is_none() {
            return;
        }
        let cloud_coverage = cloud_coverage.unwrap_or(0.36);
        let mut next = match self.next {
            Some(n) if matches_sky(Some(&n.params), &self.params, elevation, azimuth, cloud_coverage) => n,
            _ => TourBake { params: SkyParams { elevation, azimuth, cloud_coverage, ..self.params }, row: 0 },
        };
        if next.row == CUBE_SIZE {
            self.next = Some(next);
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("uw-sky-tour"), timestamp_writes: None });
        if next.row == 0 {
            self.write_sun(&next.params);
            self.prepare_tables(&mut pass, &next.params);
        } else {
            self.atmo_f32[11] = next.row as f32;
            self.queue.write_buffer(&self.atmo_buf, 0, bytemuck::cast_slice(&self.atmo_f32));
        }
        pass.set_pipeline(&self.bake_pipe);
        pass.set_bind_group(0, self.tour_bg.as_ref(), &[]);
        pass.dispatch_workgroups(CUBE_SIZE / 8, BAND_ROWS / 8, 6);
        drop(pass);
        next.row += BAND_ROWS;
        self.next = Some(next);
    }

    /// `update(encoder)`: rebake the sky for `params` (or adopt a finished
    /// tour bake), then rebuild the cube mips, irradiance and prefiltered maps.
    /// With `None` it records and submits its own encoder.
    pub fn update(&mut self, encoder: Option<&mut wgpu::CommandEncoder>) {
        let p = self.params;
        let ready = self.next.is_some_and(|n| n.row == CUBE_SIZE && matches_sky(Some(&n.params), &p, p.elevation, p.azimuth, p.cloud_coverage));
        self.next = None;
        let (dir, color) = self.write_sun(&p);
        self.sun_dir = dir;
        self.sun_color = color;
        let mut own = None;
        let enc = match encoder {
            Some(e) => e,
            None => own.insert(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("uw-sky-update") })),
        };
        if ready && let Some(tour) = &self.tour_tex {
            enc.copy_texture_to_texture(tour.as_image_copy(), self.cube_tex.as_image_copy(), wgpu::Extent3d { width: CUBE_SIZE, height: CUBE_SIZE, depth_or_array_layers: 6 });
            self.tour_copies += 1;
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("uw-sky"), timestamp_writes: None });
            if !ready {
                self.prepare_tables(&mut pass, &p);
                pass.set_pipeline(&self.bake_pipe);
                pass.set_bind_group(0, &self.bake_bg, &[]);
                pass.dispatch_workgroups(CUBE_SIZE / 8, CUBE_SIZE / 8, 6);
            }
            MipGenerator::encode(&mut pass, &self.cube_mip_plan);
            pass.set_pipeline(&self.irr_pipe);
            pass.set_bind_group(0, &self.irr_bg, &[]);
            pass.dispatch_workgroups(IRR_SIZE.div_ceil(8), IRR_SIZE.div_ceil(8), 6);
            pass.set_pipeline(&self.pref_pipe);
            for pm in &self.pref_mips {
                pass.set_bind_group(0, &pm.bg, &[]);
                pass.dispatch_workgroups(pm.sz.div_ceil(8), pm.sz.div_ceil(8), 6);
            }
        }
        if let Some(e) = own {
            self.queue.submit([e.finish()]);
        }
    }

    /// `drawBackground(renderPass, msaa)`: one fullscreen triangle at the
    /// reversed-Z far plane; only pixels whose depth is still 0 pass.
    pub fn draw_background(&mut self, pass: &mut wgpu::RenderPass<'_>, msaa: u32) {
        self.get_bg_pipeline(msaa);
        pass.set_pipeline(&self.bg_pipes[&msaa]);
        pass.set_bind_group(0, &self.bg_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop, clippy::excessive_precision)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-12)
    }

    // Expected values: node, importing upstream src/scene/sky.js and calling
    // SkySystem.prototype._writeSun with a fake device that captures the
    // uploaded Float32Array: tools/rec/sky_values.mjs.
    // Params are [elevation, azimuth, cloudCoverage, turbidity, rayleigh, sunIntensity].
    #[allow(clippy::type_complexity)]
    const CASES: [([f32; 6], [f64; 3], [f64; 3]); 4] = [
        ([70.0, 150.0, 0.38, 1.8, 1.0, 9.0], [0.17101007166283433, 0.9396926207859084, -0.29619813272602386], [8.324712012309687, 7.642030125367674, 6.659184197571647]),
        ([3.5, 205.0, 0.38, 1.8, 1.0, 9.0], [-0.42182999349195266, 0.06104853953485691, -0.904617340321995], [3.3934368357898563, 1.2533846475732584, 0.20373601313664247]),
        ([-1.0, 90.0, 0.2, 3.0, 1.2, 12.0], [0.9998476951563913, -0.017452406437283477, 6.122301397540666e-17], [0.0030483449633240127, 0.00017745243223695603, 3.2145260210523963e-7]),
        ([24.0, 116.0, 0.32, 1.8, 1.0, 9.0], [0.8210892183528175, 0.4067366430758002, -0.4004719699107396], [7.52471626396534, 6.185729073415214, 4.505664290678916]),
    ];

    fn params(q: [f32; 6]) -> SkyParams {
        SkyParams { elevation: q[0], azimuth: q[1], cloud_coverage: q[2], turbidity: q[3], rayleigh: q[4], sun_intensity: q[5] }
    }

    #[test]
    fn sun_matches_js() {
        for (q, dir, color) in CASES {
            let s = sun_state(&params(q));
            for k in 0..3 {
                // Inputs pass through f32 here (1.8f32 != 1.8), hence 1e-6.
                assert!((s.dir[k] - dir[k]).abs() < 1e-6, "{q:?} dir[{k}] {} vs {}", s.dir[k], dir[k]);
                assert!(close(s.color[k], color[k], 1e-5), "{q:?} color[{k}] {} vs {}", s.color[k], color[k]);
            }
        }
    }

    #[test]
    fn atmo_uniforms_match_js() {
        // The Float32Array upstream uploads for the [-1, 90, 0.2, 3, 1.2, 12] case.
        let e: [f32; 20] = [
            0.006962399929761887, 0.01626960001885891, 0.039719998836517334, 37.69911193847656,
            0.0006500000017695129, 0.0018810000037774444, 0.00008499999967170879, -0.017452405765652657,
            0.0359640009701252, 0.03996000066399574, 0.20000000298023224, 0.0,
            0.9998477101325989, -0.017452405765652657, 6.12230120319488e-17, 0.0,
            0.0030483449809253216, 0.00017745242803357542, 3.214526032024878e-7, 0.0,
        ];
        let s = sun_state(&params(CASES[2].0));
        for k in 0..20 {
            assert!(close(s.atmo[k] as f64, e[k] as f64, 1e-5) || (s.atmo[k] - e[k]).abs() < 1e-9, "atmo[{k}] {} vs {}", s.atmo[k], e[k]);
        }
    }

    #[test]
    fn matches_sky_rules() {
        let p = SkyParams::default();
        let n = SkyParams { elevation: 24.0, azimuth: 116.0, cloud_coverage: 0.32, ..p };
        assert!(!matches_sky(None, &p, 24.0, 116.0, 0.32));
        assert!(matches_sky(Some(&n), &p, 24.0, 116.0, 0.32));
        assert!(!matches_sky(Some(&n), &p, 24.0, 116.0, 0.36));
        assert!(!matches_sky(Some(&n), &SkyParams { turbidity: 2.0, ..p }, 24.0, 116.0, 0.32));
        assert_eq!(smoothstep_js(0.0, -2.0, 2.0), 0.5);
        assert_eq!(smoothstep_js(5.0, -2.0, 2.0), 1.0);
    }
}
