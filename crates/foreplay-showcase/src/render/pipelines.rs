// SPDX-License-Identifier: GPL-3.0-only
//! Compile from the actual level while its static meshes are being built.
//! Shader sources depend on the cave and sea-door layout. On devices
//! with ray queries we need the binding layout here, not the finished BLAS.

use super::*;

pub(super) struct Blades {
    pub(super) gpu: foreplay_render::mst_ground_system::GroundFoliageScatterGpu,
    pub(super) pipeline: wgpu::RenderPipeline,
    pub(super) seen: [wgpu::RenderPipeline; 2],
}

pub(crate) struct IslandPipelines {
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) post_bgl: wgpu::BindGroupLayout,
    pub(super) tex_bgl: wgpu::BindGroupLayout,
    pub(super) globals: wgpu::Buffer,
    pub(super) globals_near: wgpu::Buffer,
    pub(super) scene_mod: wgpu::ShaderModule,
    pub(super) post_mod: wgpu::ShaderModule,
    pub(super) pl_post: wgpu::PipelineLayout,
    pub(super) sea_ocean: ocean::SeaOcean,
    pub(super) blades: Option<Blades>,
    pub(super) rt_layout: Option<wgpu::BindGroupLayout>,
    pub(super) p_sky: wgpu::RenderPipeline,
    pub(super) p_sky_last: wgpu::RenderPipeline,
    pub(super) p_terrain_depth: wgpu::RenderPipeline,
    pub(super) p_terrain: wgpu::RenderPipeline,
    pub(super) p_terrain_shadow: wgpu::RenderPipeline,
    pub(super) p_object: wgpu::RenderPipeline,
    pub(super) p_object_solid: wgpu::RenderPipeline,
    pub(super) p_cutout_z: [wgpu::RenderPipeline; 2],
    pub(super) p_leaf_depth: wgpu::RenderPipeline,
    pub(super) p_object_shadow: wgpu::RenderPipeline,
    pub(super) p_object_shadow_solid: wgpu::RenderPipeline,
    pub(super) p_shade: wgpu::RenderPipeline,
    pub(super) p_curl_spray: wgpu::RenderPipeline,
    pub(super) p_glass: wgpu::RenderPipeline,
    pub(super) p_medium: wgpu::RenderPipeline,
    pub(super) p_ao: wgpu::RenderPipeline,
    pub(super) p_bright: wgpu::RenderPipeline,
    pub(super) p_blur_h: wgpu::RenderPipeline,
    pub(super) p_blur_v: wgpu::RenderPipeline,
    pub(super) final_pipes: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    pub(super) hud: Option<crate::play::hud::HudRenderer>,
    pub(super) p_glass_under: wgpu::RenderPipeline,
    pub(super) p_glass_over: wgpu::RenderPipeline,
    pub(super) p_tex: wgpu::RenderPipeline,
    pub(super) p_tex_shadow: wgpu::RenderPipeline,
    pub(super) p_tex_blend: wgpu::RenderPipeline,
    pub(super) p_water: wgpu::RenderPipeline,
    pub(super) p_curl: wgpu::RenderPipeline,
    pub(super) p_sea: wgpu::RenderPipeline,
}

impl IslandPipelines {
    pub(crate) fn compile(device: &wgpu::Device, queue: &wgpu::Queue, lay: &crate::layout::Layout) -> Self {
        Self::compile_for_view(device, queue, lay, None)
    }

    /// A window knows its actual non-sRGB view format before the island
    /// cooks. Captures and callers without a surface retain the RGBA target.
    pub(crate) fn compile_for_view(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lay: &crate::layout::Layout,
        view_format: Option<wgpu::TextureFormat>,
    ) -> Self {
        crate::load_log::note("[render] device open");
        // ---- bind group layouts
        use wgpu::{BindGroupLayoutEntry as E, BindingType as B, ShaderStages as S};
        let tex = |binding: u32, filterable: bool| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let dtex_array = |binding: u32| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
            count: None,
        };
        let dtex = |binding: u32| E {
            binding,
            visibility: S::VERTEX_FRAGMENT,
            ty: B::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let tex_array = |binding: u32| E {
            binding,
            visibility: S::FRAGMENT,
            ty: B::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };
        let samp = |binding: u32, t: wgpu::SamplerBindingType| E { binding, visibility: S::VERTEX_FRAGMENT, ty: B::Sampler(t), count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("main bgl"),
            entries: &[
                E {
                    binding: 0,
                    visibility: S::VERTEX_FRAGMENT,
                    ty: B::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                E {
                    binding: 1,
                    visibility: S::VERTEX_FRAGMENT,
                    ty: B::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                tex(2, true),
                tex(3, true),
                samp(4, wgpu::SamplerBindingType::Filtering),
                dtex_array(5),
                samp(6, wgpu::SamplerBindingType::Comparison),
                tex(7, true),
                dtex(8),
                samp(9, wgpu::SamplerBindingType::Filtering),
                tex_array(10),
                tex_array(11),
                samp(12, wgpu::SamplerBindingType::Filtering),
                tex_array(13),
                tex_array(14),
                tex_array(15),
                tex_array(16),
                // [alive] GroundDeformField cells (footprints, ruts, skid marks) as a
                // storage buffer: the fragment stage is at its 16 sampled-texture limit
                E {
                    binding: 17,
                    visibility: S::FRAGMENT,
                    ty: B::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post bgl"),
            entries: &[tex(0, true), dtex(1), tex(2, true), dtex(3)],
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_near = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals near cascade"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- pipelines
        let scene_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene"),
            source: wgpu::ShaderSource::Wgsl(shader_src("scene", lay).into()),
        });
        let water_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water"),
            source: wgpu::ShaderSource::Wgsl(shader_src("water", lay).into()),
        });
        let post_mod = device
            .create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("post"), source: wgpu::ShaderSource::Wgsl(shader_src("post", lay).into()) });
        let pl_main = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let sea_ocean = ocean::SeaOcean::new(device, queue, lay);
        let pl_water = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water"),
            bind_group_layouts: &[Some(&bgl), Some(&sea_ocean.bgl)],
            immediate_size: 0,
        });
        let pl_post = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl), Some(&post_bgl)],
            immediate_size: 0,
        });

        let depth_rev = |write: bool| wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(write),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let depth_shadow = wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
        };
        let prim = wgpu::PrimitiveState { cull_mode: None, ..Default::default() };
        let blend_alpha = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };
        #[allow(clippy::too_many_arguments)]
        let mk_with = |constants: &[(&str, f64)],
                       label: &str,
                       layout: &wgpu::PipelineLayout,
                       module: &wgpu::ShaderModule,
                       vs: &str,
                       fs: Option<&str>,
                       buffers: &[Option<wgpu::VertexBufferLayout>],
                       format: Option<wgpu::TextureFormat>,
                       blend: Option<wgpu::BlendState>,
                       depth: Option<wgpu::DepthStencilState>| {
            let targets = [format.map(|f| wgpu::ColorTargetState { format: f, blend, write_mask: wgpu::ColorWrites::ALL })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some(vs), buffers, compilation_options: Default::default() },
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    targets: if format.is_some() { &targets } else { &[] },
                    compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
                }),
                primitive: prim,
                depth_stencil: depth,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let mk = |label: &str,
                  layout: &wgpu::PipelineLayout,
                  module: &wgpu::ShaderModule,
                  vs: &str,
                  fs: Option<&str>,
                  buffers: &[Option<wgpu::VertexBufferLayout>],
                  format: Option<wgpu::TextureFormat>,
                  blend: Option<wgpu::BlendState>,
                  depth: Option<wgpu::DepthStencilState>| mk_with(&[], label, layout, module, vs, fs, buffers, format, blend, depth);
        let tlay = wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &TERRAIN_ATTRS };
        let sky_depth = wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let p_sky = mk("sky", &pl_main, &scene_mod, "vs_fullscreen", Some("fs_sky"), &[], Some(HDR), None, Some(sky_depth.clone()));
        // reverse Z: 0 is where nothing was drawn, and where vs_fullscreen puts its triangle
        let sky_last = wgpu::DepthStencilState { depth_compare: Some(wgpu::CompareFunction::Equal), ..sky_depth };
        let p_sky_last = mk("sky last", &pl_main, &scene_mod, "vs_fullscreen", Some("fs_sky"), &[], Some(HDR), None, Some(sky_last));
        let p_terrain_depth = mk("terrain depth", &pl_main, &scene_mod, "vs_terrain", None, &[Some(tlay.clone())], None, None, Some(depth_rev(true)));
        let p_terrain =
            mk("terrain", &pl_main, &scene_mod, "vs_terrain", Some("fs_terrain"), &[Some(tlay.clone())], Some(HDR), None, Some(depth_rev(true)));
        let p_terrain_shadow =
            mk("terrain shadow", &pl_main, &scene_mod, "vs_terrain_shadow", None, &[Some(tlay)], None, None, Some(depth_shadow.clone()));
        let p_object = mk(
            "object",
            &pl_main,
            &scene_mod,
            "vs_object",
            Some("fs_object"),
            &[Some(vlayout()), Some(ilayout())],
            Some(HDR),
            None,
            Some(depth_rev(true)),
        );
        let p_object_solid = mk_with(
            &[("CUTOUT", 0.0)],
            "object solid",
            &pl_main,
            &scene_mod,
            "vs_object",
            Some("fs_object"),
            &[Some(vlayout()), Some(ilayout())],
            Some(HDR),
            None,
            Some(depth_rev(true)),
        );
        // leaves and grass first draw their depth, then only what is seen is shaded
        let seen_only = wgpu::DepthStencilState { depth_compare: Some(wgpu::CompareFunction::Equal), ..depth_rev(false) };
        let p_cutout_z = {
            let buffers = [Some(vlayout()), Some(ilayout())];
            [
                mk("cutout depth", &pl_main, &scene_mod, "vs_object", Some("fs_cutout_depth"), &buffers, None, None, Some(depth_rev(true))),
                mk_with(
                    &[("CUTOUT", 0.0)],
                    "cutout seen",
                    &pl_main,
                    &scene_mod,
                    "vs_object",
                    Some("fs_object"),
                    &buffers,
                    Some(HDR),
                    None,
                    Some(seen_only.clone()),
                ),
            ]
        };
        let p_leaf_depth =
            mk("leaf depth", &pl_main, &scene_mod, "vs_object", None, &[Some(vlayout()), Some(ilayout())], None, None, Some(depth_rev(true)));
        let p_object_shadow = mk(
            "object shadow",
            &pl_main,
            &scene_mod,
            "vs_object_shadow",
            Some("fs_object_shadow"),
            &[Some(vlayout()), Some(ilayout())],
            None,
            None,
            Some(depth_shadow.clone()),
        );
        let p_object_shadow_solid = mk(
            "object shadow solid",
            &pl_main,
            &scene_mod,
            "vs_object_shadow",
            None,
            &[Some(vlayout()), Some(ilayout())],
            None,
            None,
            Some(depth_shadow.clone()),
        );
        let shade_layout =
            wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x4] };
        let p_shade = mk("shade", &pl_main, &scene_mod, "vs_shade", None, &[Some(shade_layout)], None, None, Some(depth_shadow.clone()));
        let curl_layout =
            wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] };
        let part = |dst_factor| wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor, operation: wgpu::BlendOperation::Add };
        let blend_over = wgpu::BlendState { color: part(wgpu::BlendFactor::OneMinusSrcAlpha), alpha: part(wgpu::BlendFactor::One) };
        let p_curl_spray = mk("curl spray", &pl_water, &water_mod, "vs_spray", Some("fs_spray"), &[], Some(HDR), Some(blend_over), Some(depth_rev(false)));
        let p_glass =
            mk("glass", &pl_main, &water_mod, "vs_glass", Some("fs_glass"), &[Some(vlayout())], Some(HDR), Some(blend_alpha), Some(depth_rev(false)));
        let p_medium = mk("medium", &pl_post, &post_mod, "vs_post", Some("fs_medium"), &[], Some(HDR), None, None);
        let p_ao = mk("gtao contact", &pl_post, &post_mod, "vs_post", Some("fs_ao"), &[], Some(HDR), None, None);
        let p_bright = mk("bright", &pl_post, &post_mod, "vs_post", Some("fs_bright"), &[], Some(HDR), None, None);
        let p_blur_h = mk("blur h", &pl_post, &post_mod, "vs_post", Some("fs_blur_h"), &[], Some(HDR), None, None);
        let p_blur_v = mk("blur v", &pl_post, &post_mod, "vs_post", Some("fs_blur_v"), &[], Some(HDR), None, None);
        let (target, hud_format) = startup_formats(view_format, device.features());
        let final_pipes = HashMap::from([(target, grade_pipeline(device, &pl_post, &post_mod, target))]);
        let hud = hud_format.map(|format| crate::play::hud::HudRenderer::for_view(device, queue, format));
        // imported textured models: group 1 = albedo, normal, metal-rough, sampler
        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("textured bgl"),
            entries: &[
                E {
                    binding: 0,
                    visibility: S::FRAGMENT,
                    ty: B::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                E {
                    binding: 1,
                    visibility: S::FRAGMENT,
                    ty: B::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                E {
                    binding: 2,
                    visibility: S::FRAGMENT,
                    ty: B::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                E { binding: 3, visibility: S::FRAGMENT, ty: B::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let tex_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("textured"),
            source: wgpu::ShaderSource::Wgsl(shader_src("textured", lay).into()),
        });
        let pl_tex = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("textured"),
            bind_group_layouts: &[Some(&bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });
        let glass_part = |part: f64, label: &str| {
            mk_with(
                &[("GLASS_PART", part)],
                label,
                &pl_main,
                &water_mod,
                "vs_glass",
                Some("fs_glass"),
                &[Some(vlayout())],
                Some(HDR),
                Some(blend_alpha),
                Some(depth_rev(false)),
            )
        };
        let p_glass_under = glass_part(1.0, "glass under the sea");
        let p_glass_over = glass_part(2.0, "glass over the sea");
        let p_tex = mk(
            "textured",
            &pl_tex,
            &tex_mod,
            "vs_textured",
            Some("fs_textured"),
            &[Some(vlayout()), Some(ilayout())],
            Some(HDR),
            None,
            Some(depth_rev(true)),
        );
        let p_tex_shadow = mk(
            "textured shadow",
            &pl_tex,
            &tex_mod,
            "vs_textured_shadow",
            Some("fs_textured_shadow"),
            &[Some(vlayout()), Some(ilayout())],
            None,
            None,
            Some(depth_shadow.clone()),
        );
        let p_tex_blend = mk(
            "textured blend",
            &pl_tex,
            &tex_mod,
            "vs_textured",
            Some("fs_textured_blend"),
            &[Some(vlayout()), Some(ilayout())],
            Some(HDR),
            Some(blend_alpha),
            Some(depth_rev(false)),
        );
        // per-blade ground foliage (mst_ground_system scatter, GPU cull + indirect draws)
        let blades = if lay.height.geometry()[2] == crate::layout::CELL && std::env::var("GRASS_OFF").is_err() {
            (|| {
                use foreplay_render::mst_ground_system::{GroundFoliageScatterGpu, GroundFoliageSpecies as Sp, GroundFoliageVertex};
                let mut gpu = match GroundFoliageScatterGpu::with_capacity(device, crate::grassfield::CAPACITY) {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("[render] ground foliage unavailable ({e:?})");
                        return None;
                    }
                };
                for (sp, m) in [
                    (Sp::GrassPatch, crate::grassfield::grass_tuft()),
                    (Sp::ForestFernDebris, crate::grassfield::fern()),
                    (Sp::Wildflower, crate::grassfield::wildflower()),
                    (Sp::PebbleCluster, crate::grassfield::pebbles()),
                ] {
                    gpu.upload_species_mesh_lods(device, queue, sp, &m.vertices, &m.indices, m.lods);
                }
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("grass"),
                    bind_group_layouts: &[Some(&bgl), Some(gpu.frame_bind_group_layout()), Some(gpu.species_bind_group_layout())],
                    immediate_size: 0,
                });
                let pipeline = mk(
                    "grass",
                    &pl,
                    &scene_mod,
                    "vs_grass",
                    Some("fs_grass"),
                    &[Some(GroundFoliageVertex::LAYOUT)],
                    Some(HDR),
                    None,
                    Some(depth_rev(true)),
                );
                let blades = [Some(GroundFoliageVertex::LAYOUT)];
                let seen = [
                    mk("grass depth", &pl, &scene_mod, "vs_grass", None, &blades, None, None, Some(depth_rev(true))),
                    mk("grass seen", &pl, &scene_mod, "vs_grass", Some("fs_grass"), &blades, Some(HDR), None, Some(seen_only.clone())),
                ];
                Some(Blades { gpu, pipeline, seen })
            })()
        } else {
            None
        };
        let water_pipelines = |pl: &wgpu::PipelineLayout, module: &wgpu::ShaderModule| {
            let water = mk("water", pl, module, "vs_water", Some("fs_water"), &[Some(vlayout())], Some(HDR), None, Some(depth_rev(true)));
            let curl = mk("curl", pl, module, "vs_breaker", Some("fs_breaker"), &[Some(curl_layout)], Some(HDR), None, Some(depth_rev(true)));
            let sea =
                mk_with(&[("INLAND", 0.0)], "sea", pl, module, "vs_water", Some("fs_water"), &[Some(vlayout())], Some(HDR), None, Some(depth_rev(true)));
            (water, curl, sea)
        };
        let (rt_layout, (p_water, p_curl, p_sea)) = if crate::water_rt::supported(device) && crate::water_rt::wanted() {
            let rt_layout = crate::water_rt::WaterRt::binding_layout(device);
            let src = crate::water_rt::patch_water_src(&shader_src("water", lay)).expect("water.wgsl ray-query hook");
            let module =
                device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("water rt"), source: wgpu::ShaderSource::Wgsl(src.into()) });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water rt"),
                bind_group_layouts: &[Some(&bgl), Some(&sea_ocean.bgl), Some(&rt_layout)],
                immediate_size: 0,
            });
            let pipelines = water_pipelines(&pl, &module);
            (Some(rt_layout), pipelines)
        } else {
            (None, water_pipelines(&pl_water, &water_mod))
        };
        crate::load_log::note("[render] pipelines ready");
        Self {
            bgl,
            post_bgl,
            tex_bgl,
            globals,
            globals_near,
            scene_mod,
            post_mod,
            pl_post,
            sea_ocean,
            blades,
            rt_layout,
            p_sky,
            p_sky_last,
            p_terrain_depth,
            p_terrain,
            p_terrain_shadow,
            p_object,
            p_object_solid,
            p_cutout_z,
            p_leaf_depth,
            p_object_shadow,
            p_object_shadow_solid,
            p_shade,
            p_curl_spray,
            p_glass,
            p_medium,
            p_ao,
            p_bright,
            p_blur_h,
            p_blur_v,
            final_pipes,
            hud,
            p_glass_under,
            p_glass_over,
            p_tex,
            p_tex_shadow,
            p_tex_blend,
            p_water,
            p_curl,
            p_sea,
        }
    }
}

/// A frame with no HUD can still render to a target without alpha blending.
/// Leave uncommon formats to the normal lazy HUD path unless blending is guaranteed.
fn startup_formats(view: Option<wgpu::TextureFormat>, features: wgpu::Features) -> (wgpu::TextureFormat, Option<wgpu::TextureFormat>) {
    let hud = view.filter(|f| f.guaranteed_format_features(features).flags.contains(wgpu::TextureFormatFeatureFlags::BLENDABLE));
    (view.unwrap_or(OUT), hud)
}

pub(super) fn grade_pipeline(device: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    assert!(!format.is_srgb(), "render targets must be a non-sRGB view: the grade writes sRGB-encoded values (configure the surface with the non-sRGB view format)");
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if format == OUT { "final" } else { "final (target format)" }),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs_post"), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_final"),
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_only_the_selected_view_and_blendable_hud() {
        use wgpu::TextureFormat as F;
        let features = wgpu::Features::empty();
        assert_eq!(startup_formats(None, features), (F::Rgba8Unorm, None));
        for view in [F::Bgra8Unorm, F::Rgba8Unorm, F::Rgba16Float] {
            assert_eq!(startup_formats(Some(view), features), (view, Some(view)));
        }
        assert_eq!(startup_formats(Some(F::Rgba32Float), features), (F::Rgba32Float, None));
    }
}
