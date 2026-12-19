//! Port of `src/water/bakeTextures.js`: one startup compute dispatch that bakes
//! four tileable, mipmapped 512² RGBA8 textures (`cs_bake_foam`, upstream WGSL
//! in `shaders/foam_bake.wgsl`):
//! - foam: R lace coverage, G billow height, BA billow gradient (0.5 + d/duv / 64)
//! - sand: RG ripple slope, B tone, A sorting
//! - strata: basalt/reef/timber relief, fractures, vesicles, growth rings
//! - shingle: cobble slope, tint, coverage

use crate::gpu::mipgen::MipGenerator;

pub const FOAM_BAKE_WGSL: &str = include_str!("../../shaders/foam_bake.wgsl");

/// Result of `bakeWaterTextures` (`foam` keeps every mip; the others are full views).
pub struct WaterTextures {
    pub foam_tex: wgpu::Texture,
    pub sand_tex: wgpu::Texture,
    pub strata_tex: wgpu::Texture,
    pub shingle_tex: wgpu::Texture,
    pub foam: wgpu::TextureView,
    pub sand: wgpu::TextureView,
    pub strata: wgpu::TextureView,
    pub shingle: wgpu::TextureView,
}

/// `bakeWaterTextures(device, mipgen, size = 512)`: records and submits the bake.
pub fn bake_water_textures(device: &wgpu::Device, queue: &wgpu::Queue, mipgen: &mut MipGenerator, size: u32) -> WaterTextures {
    let mip_level_count = size.ilog2() + 1;
    let fmt = wgpu::TextureFormat::Rgba8Unorm;
    let make = |label: &str| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            // COPY_SRC is a port addition so tests and previews can read it back.
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let texture = make("uw-foam-tex");
    let sand = make("uw-sand-tex");
    let strata = make("uw-strata-tex");
    let shingle = make("uw-shingle-tex");
    let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..4)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: fmt, view_dimension: wgpu::TextureViewDimension::D2 },
            count: None,
        })
        .collect();
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("uw-foam-bake"), entries: &entries });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("uw-foam-bake"), source: wgpu::ShaderSource::Wgsl(FOAM_BAKE_WGSL.into()) });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("uw-foam-bake"),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 })),
        module: &module,
        entry_point: Some("cs_bake_foam"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mip0 = |t: &wgpu::Texture| {
        t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_mip_level: 0, mip_level_count: Some(1), ..Default::default() })
    };
    let views = [mip0(&texture), mip0(&sand), mip0(&strata), mip0(&shingle)];
    let bg_entries: Vec<wgpu::BindGroupEntry> =
        views.iter().enumerate().map(|(i, v)| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(v) }).collect();
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("uw-foam-bake"), layout: &bgl, entries: &bg_entries });
    let plans = [&texture, &sand, &strata, &shingle].map(|t| mipgen.prepare_pow2(t, size, size, mip_level_count, 1, fmt));
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 1);
        for plan in &plans {
            MipGenerator::encode(&mut pass, plan);
        }
    }
    queue.submit([enc.finish()]);
    let full = |t: &wgpu::Texture| t.create_view(&Default::default());
    WaterTextures {
        foam: texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_mip_level: 0, mip_level_count: Some(mip_level_count), ..Default::default() }),
        sand: full(&sand),
        strata: full(&strata),
        shingle: full(&shingle),
        foam_tex: texture,
        sand_tex: sand,
        strata_tex: strata,
        shingle_tex: shingle,
    }
}
