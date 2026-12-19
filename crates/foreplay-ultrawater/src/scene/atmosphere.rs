//! Port of `src/scene/atmosphere.js`: Hillaire 2020 sky (UnrealEngineSkyAtmosphere)
//! as three compute LUTs (transmittance 256x64, multiple scattering 32x32,
//! sky view 192x108), rebuilt only when the sun or the medium changes.
//! The WGSL is the upstream shader text (`shaders/atmo_*.wgsl`).
//!
//! The CPU helpers run in f64 like the JS (`Math.*` on doubles) and are
//! narrowed to f32 only where the JS writes a `Float32Array`.

/// Bottom and top radius of the atmosphere (km).
pub const RB: f64 = 6360.0;
pub const RT: f64 = 6460.0;
/// `OBSERVER_ALTITUDE` (km): the camera sits 10 m above sea level.
pub const OBSERVER_ALTITUDE: f64 = 0.01;
pub const TRANS_W: u32 = 256;
pub const TRANS_H: u32 = 64;
pub const MS_RES: u32 = 32;
pub const SKY_W: u32 = 192;
pub const SKY_H: u32 = 108;

/// `atmosphereCoefficients` result (scattering per km).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coefficients {
    pub rayleigh: [f64; 3],
    pub mie_scattering: f64,
    pub mie_extinction: f64,
    pub ozone: [f64; 3],
}

/// `atmosphereCoefficients(p)`.
pub fn atmosphere_coefficients(turbidity: f64, rayleigh: f64) -> Coefficients {
    let m = turbidity * turbidity;
    Coefficients {
        rayleigh: [5.802e-3 * rayleigh, 13.558e-3 * rayleigh, 33.1e-3 * rayleigh],
        mie_scattering: 3.996e-3 * m,
        mie_extinction: 4.44e-3 * m,
        ozone: [0.65e-3, 1.881e-3, 0.085e-3],
    }
}

/// `altitudeAt(h, mu, t)`: altitude after travelling `t` km along a ray.
fn altitude_at(h: f64, mu: f64, t: f64) -> f64 {
    let q = h * (2.0 * RB + h) + t * (2.0 * (RB + h) * mu + t);
    q / ((RB * RB + q).sqrt() + RB)
}

/// `transmittance(c, h, mu)`: CPU twin of the transmittance LUT (40 quadratic steps to the top).
#[allow(clippy::needless_range_loop)] // mirrors the JS loop
pub fn transmittance(c: &Coefficients, h: f64, mu: f64) -> [f64; 3] {
    let r = RB + h;
    let d = (-r * mu + (r * r * (mu * mu - 1.0) + RT * RT).max(0.0).sqrt()).max(0.0);
    let mut od = [0.0f64; 3];
    for i in 0..40 {
        let fi = i as f64;
        let a = altitude_at(h, mu, d * ((fi + 0.5) / 40.0).powi(2)).max(0.0);
        let w = (2.0 * fi + 1.0) * d / 1600.0;
        let dr = (-a / 8.0).exp() * w;
        let dm = (-a / 1.2).exp() * w;
        let dozone = (1.0 - (a - 25.0).abs() / 15.0).max(0.0) * w;
        for k in 0..3 {
            od[k] += c.rayleigh[k] * dr + c.mie_extinction * dm + c.ozone[k] * dozone;
        }
    }
    od.map(|v| (-v).exp())
}

/// What `Atmosphere.encode` caches to skip work (`this._cached`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmoKey {
    pub turbidity: f32,
    pub rayleigh: f32,
    pub elevation: f32,
    pub sun_intensity: f32,
}

/// `class Atmosphere`.
pub struct Atmosphere {
    pub trans_tex: wgpu::Texture,
    pub ms_tex: wgpu::Texture,
    pub sky_tex: wgpu::Texture,
    pub trans_view: wgpu::TextureView,
    pub ms_view: wgpu::TextureView,
    pub sky_view: wgpu::TextureView,
    trans_pipe: wgpu::ComputePipeline,
    trans_bg: wgpu::BindGroup,
    ms_pipe: wgpu::ComputePipeline,
    ms_bg: wgpu::BindGroup,
    sky_pipe: wgpu::ComputePipeline,
    sky_bg: wgpu::BindGroup,
    cached: Option<AtmoKey>,
}

pub(crate) fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }
}
pub(crate) fn tex_entry(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false }, count: None }
}
pub(crate) fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }
}
pub(crate) fn store_entry(binding: u32, format: wgpu::TextureFormat, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: dim }, count: None }
}
pub(crate) fn compute_pipeline(device: &wgpu::Device, label: &str, code: &str, entry: &str, bgl: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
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
pub(crate) fn bind(device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, res: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = res.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}
pub(crate) fn layout(device: &wgpu::Device, label: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
}

impl Atmosphere {
    /// `new Atmosphere(device, uniformBuf, sampler)`: `uniform_buf` holds the 80-byte `AtmoUniforms`.
    pub fn new(device: &wgpu::Device, uniform_buf: &wgpu::Buffer, sampler: &wgpu::Sampler) -> Self {
        use wgpu::BindingResource::{Sampler, TextureView};
        use wgpu::TextureViewDimension::D2;
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let mk = |w, h, label| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: f16,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let trans_tex = mk(TRANS_W, TRANS_H, "uw-atmo-trans");
        let ms_tex = mk(MS_RES, MS_RES, "uw-atmo-ms");
        let sky_tex = mk(SKY_W, SKY_H, "uw-atmo-skyview");
        let trans_view = trans_tex.create_view(&Default::default());
        let ms_view = ms_tex.create_view(&Default::default());
        let sky_view = sky_tex.create_view(&Default::default());

        let t_bgl = layout(device, "uw-atmo-trans", &[uniform_entry(0), store_entry(1, f16, D2)]);
        let trans_pipe = compute_pipeline(device, "uw-atmo-trans", include_str!("../../shaders/atmo_trans.wgsl"), "cs_trans", &t_bgl);
        let trans_bg = bind(device, "uw-atmo-trans", &t_bgl, &[uniform_buf.as_entire_binding(), TextureView(&trans_view)]);

        let m_bgl = layout(device, "uw-atmo-ms", &[uniform_entry(0), tex_entry(1, D2), sampler_entry(2), store_entry(3, f16, D2)]);
        let ms_pipe = compute_pipeline(device, "uw-atmo-ms", include_str!("../../shaders/atmo_ms.wgsl"), "cs_ms", &m_bgl);
        let ms_bg = bind(device, "uw-atmo-ms", &m_bgl, &[uniform_buf.as_entire_binding(), TextureView(&trans_view), Sampler(sampler), TextureView(&ms_view)]);

        let s_bgl = layout(device, "uw-atmo-skyview", &[uniform_entry(0), tex_entry(1, D2), tex_entry(2, D2), sampler_entry(3), store_entry(4, f16, D2)]);
        let sky_pipe = compute_pipeline(device, "uw-atmo-skyview", include_str!("../../shaders/atmo_skyview.wgsl"), "cs_skyview", &s_bgl);
        let sky_bg = bind(device, "uw-atmo-skyview", &s_bgl, &[uniform_buf.as_entire_binding(), TextureView(&trans_view), TextureView(&ms_view), Sampler(sampler), TextureView(&sky_view)]);

        Self { trans_tex, ms_tex, sky_tex, trans_view, ms_view, sky_view, trans_pipe, trans_bg, ms_pipe, ms_bg, sky_pipe, sky_bg, cached: None }
    }

    /// `encode(pass, params)`. Transmittance and multiple scattering depend
    /// only on the medium; the sky view also on sun elevation and intensity.
    pub fn encode(&mut self, pass: &mut wgpu::ComputePass<'_>, params: Option<AtmoKey>) {
        let medium_changed = match (params, self.cached) {
            (Some(p), Some(prior)) => prior.turbidity != p.turbidity || prior.rayleigh != p.rayleigh,
            _ => true,
        };
        if medium_changed {
            pass.set_pipeline(&self.trans_pipe);
            pass.set_bind_group(0, &self.trans_bg, &[]);
            pass.dispatch_workgroups(TRANS_W.div_ceil(8), TRANS_H.div_ceil(8), 1);

            pass.set_pipeline(&self.ms_pipe);
            pass.set_bind_group(0, &self.ms_bg, &[]);
            pass.dispatch_workgroups(MS_RES.div_ceil(8), MS_RES.div_ceil(8), 1);
        } else if let (Some(p), Some(prior)) = (params, self.cached)
            && prior.elevation == p.elevation
            && prior.sun_intensity == p.sun_intensity
        {
            // Sky view stores relative azimuth. The cube handles clouds and bearing.
            return;
        }
        self.cached = params;

        pass.set_pipeline(&self.sky_pipe);
        pass.set_bind_group(0, &self.sky_bg, &[]);
        pass.dispatch_workgroups(SKY_W.div_ceil(8), SKY_H.div_ceil(8), 1);
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-30)
    }

    // Expected values: node, importing upstream src/scene/atmosphere.js and calling
    // atmosphereCoefficients({turbidity: 1.8, rayleigh: 1}) and transmittance(c, h, mu)
    // (tools/rec/sky_values.mjs).
    #[test]
    fn coefficients_match_js() {
        let c = atmosphere_coefficients(1.8, 1.0);
        let e = [0.005802, 0.013558, 0.0331];
        for k in 0..3 {
            assert!(close(c.rayleigh[k], e[k], 1e-12));
        }
        assert!(close(c.mie_scattering, 0.012947040000000002, 1e-12));
        assert!(close(c.mie_extinction, 0.014385600000000002, 1e-12));
        assert_eq!(c.ozone, [0.00065, 0.001881, 0.000085]);
    }

    #[test]
    fn transmittance_matches_js() {
        let c = atmosphere_coefficients(1.8, 1.0);
        let cases: [(f64, f64, [f64; 3]); 5] = [
            (0.01, 1.0, [0.9293160564709544, 0.8575013108075877, 0.7534394199247316]),
            (0.01, 0.06104853953485691, [0.37704853730998406, 0.13926496084147316, 0.022637334792960276]),
            (0.01, 0.0, [0.03632410884963938, 0.0032776028835335264, 0.00001791349901010253]),
            (2.225, 0.3, [0.8554417900943344, 0.6905731653837749, 0.509812402312634]),
            (5.0, -0.2, [7.726360906074251e-23, 1.9530848167192634e-31, 5.575804499841945e-53]),
        ];
        for (h, mu, e) in cases {
            let t = transmittance(&c, h, mu);
            for k in 0..3 {
                assert!(close(t[k], e[k], 1e-9), "h={h} mu={mu} k={k}: {} vs {}", t[k], e[k]);
            }
        }
    }
}
