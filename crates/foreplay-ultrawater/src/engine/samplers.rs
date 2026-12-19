//! The three shared samplers `src/main.js` creates once and hands to every system.

#[derive(Debug)]
pub struct Samplers {
    /// `linRep`: repeat, trilinear, 16x anisotropy.
    pub lin_rep: wgpu::Sampler,
    /// `linClamp`: clamp-to-edge, trilinear.
    pub lin_clamp: wgpu::Sampler,
    /// `cmp`: clamp-to-edge, linear, `less-equal` comparison (shadow maps).
    pub cmp: wgpu::Sampler,
}

impl Samplers {
    pub fn new(device: &wgpu::Device) -> Self {
        let lin = wgpu::FilterMode::Linear;
        let lin_rep = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uw-lin-rep"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: lin,
            min_filter: lin,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let lin_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uw-lin-clamp"),
            mag_filter: lin,
            min_filter: lin,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("uw-cmp"),
            mag_filter: lin,
            min_filter: lin,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        Self { lin_rep, lin_clamp, cmp }
    }
}
