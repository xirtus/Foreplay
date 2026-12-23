// SPDX-License-Identifier: MPL-2.0
//! Shared Foreplay film and riding pass. The route and its GPU cullers stay resident
//! for a whole shot. Only the mounted rider and lens change every frame.
use super::{FrameCamera, Mesh, Route, Vertex};
use bevy_math::{Mat4, Vec3};
use foreplay_render::{
    PerspectiveCamera3D, WgpuRenderDevice,
    gaussian_causal_splats::CausalGaussianSplat,
    nanite_cluster_gpu::{CULL_FLAG_FRUSTUM, NaniteCullParams},
};
use wgpu::{
    self as w, BindingResource as Resource, BufferUsages as Usage, TextureFormat as Format,
    util::DeviceExt,
};

#[path = "render/forest.rs"]
mod forest;
#[path = "render/materials.rs"]
mod materials;

const HDR: Format = Format::Rgba16Float;
const DEPTH: Format = Format::Depth32Float;
const OUTPUT: Format = Format::Rgba8Unorm;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    world: [[f32; 4]; 4],
    sun: [[f32; 4]; 4],
    eye_time: [f32; 4],
    light: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    weather: [f32; 4],
}

fn bind(
    gpu: &w::Device,
    pipeline: &w::RenderPipeline,
    index: u32,
    entries: &[(u32, Resource<'_>)],
) -> w::BindGroup {
    gpu.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(index),
        entries: &entries
            .iter()
            .map(|(binding, resource)| w::BindGroupEntry {
                binding: *binding,
                resource: resource.clone(),
            })
            .collect::<Vec<_>>(),
    })
}

struct Pass {
    pipeline: w::RenderPipeline,
    globals: w::BindGroup,
}

impl Pass {
    fn start(&self, rp: &mut w::RenderPass<'_>) {
        rp.set_pipeline(&self.pipeline);
        rp.set_bind_group(0, &self.globals, &[]);
    }
}

pub struct FilmRenderer {
    gpu: w::Device,
    queue: w::Queue,
    frame: w::Buffer,
    staging: w::Buffer,
    output: w::Texture,
    scene: w::TextureView,
    msaa: Option<w::TextureView>,
    final_view: w::TextureView,
    shadow_size: u32,
    route: Route,
    depth: w::TextureView,
    sun: w::TextureView,
    shadow: Pass,
    shadow_bike: Pass,
    lit: Pass,
    lit_bike: Pass,
    particles: Pass,
    lens: Pass,
    pages: Vec<forest::Page>,
    vertices: w::Buffer,
    indices: w::Buffer,
    mist: w::Buffer,
    mist_count: u32,
    pitch: u32,
    first_frame: bool,
}

impl FilmRenderer {
    pub async fn new(
        width: u32,
        height: u32,
        mesh: &Mesh,
        route: Route,
        rider_albedo: &image::RgbaImage,
    ) -> Result<Self, String> {
        let backend = WgpuRenderDevice::new_or_fallback();
        let preview = std::env::var("THREADLINE_PREVIEW").as_deref() == Ok("1");
        Self::on_device(&backend, width, height, mesh, route, rider_albedo, preview)
    }

    pub(super) fn on_device(
        backend: &WgpuRenderDevice,
        width: u32,
        height: u32,
        mesh: &Mesh,
        route: Route,
        rider_albedo: &image::RgbaImage,
        preview: bool,
    ) -> Result<Self, String> {
        let (shadow_size, samples) = if preview { (1024, 1) } else { (1536, 4) };
        let gpu = backend.device().ok_or("no Foreplay GPU device")?.clone();
        let queue = backend.queue().ok_or("no Foreplay GPU queue")?.clone();
        let limit = gpu.limits().max_texture_dimension_2d;
        if width.min(height) == 0 || width.max(height) > limit {
            return Err("invalid render dimensions".into());
        }
        let shader = gpu.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Threadline film shader"),
            source: w::ShaderSource::Wgsl(
                concat!(
                    include_str!("render/weathered_stone.wgsl"),
                    "\n",
                    include_str!("render/film.wgsl")
                )
                .into(),
            ),
        });
        let texture = |label, format, width, height, sample_count, usage| {
            gpu.create_texture(&w::TextureDescriptor {
                label: Some(label),
                format,
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: w::TextureDimension::D2,
                usage: w::TextureUsages::RENDER_ATTACHMENT | usage,
                view_formats: &[],
            })
        };
        let sampled = w::TextureUsages::TEXTURE_BINDING;
        let output = texture(
            "film",
            OUTPUT,
            width,
            height,
            1,
            w::TextureUsages::COPY_SRC | sampled,
        );
        let scene = texture("linear scene", HDR, width, height, 1, sampled)
            .create_view(&Default::default());
        let final_view = output.create_view(&Default::default());
        let msaa = (!preview).then(|| {
            texture(
                "film MSAA",
                HDR,
                width,
                height,
                samples,
                w::TextureUsages::empty(),
            )
            .create_view(&Default::default())
        });
        let depth = texture(
            "film depth",
            DEPTH,
            width,
            height,
            samples,
            w::TextureUsages::empty(),
        )
        .create_view(&Default::default());
        let sun = texture("sunlight", DEPTH, shadow_size, shadow_size, 1, sampled)
            .create_view(&Default::default());
        let maps = materials::upload(&gpu, &queue)?;
        let linear = w::SamplerDescriptor {
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Linear,
            ..Default::default()
        };
        let scans = gpu.create_sampler(&w::SamplerDescriptor {
            address_mode_u: w::AddressMode::Repeat,
            address_mode_v: w::AddressMode::Repeat,
            anisotropy_clamp: if preview { 1 } else { 4 },
            ..linear.clone()
        });
        let compare = gpu.create_sampler(&w::SamplerDescriptor {
            compare: Some(w::CompareFunction::LessEqual),
            ..linear.clone()
        });
        let image = gpu.create_sampler(&linear);
        let buffer = |label, size, usage| {
            gpu.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | Usage::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame = buffer("camera", size_of::<Uniform>() as u64, Usage::UNIFORM);
        let pitch = (width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = buffer("readback", pitch as u64 * height as u64, Usage::MAP_READ);
        let globals = [
            (0, frame.as_entire_binding()),
            (1, Resource::TextureView(&sun)),
            (2, Resource::Sampler(&compare)),
            (3, Resource::TextureView(&maps)),
            (4, Resource::Sampler(&scans)),
        ];
        let rider = Some(w::VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: w::VertexStepMode::Vertex,
            attributes: &w::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x3,3=>Float32,4=>Float32x2],
        });
        let splats = Some(w::VertexBufferLayout {
            array_stride: size_of::<CausalGaussianSplat>() as u64,
            step_mode: w::VertexStepMode::Instance,
            attributes: &w::vertex_attr_array![0=>Float32x4,1=>Float32x4,2=>Float32x4,3=>Uint32x4],
        });
        let make = |vs: &str,
                    fs: Option<&str>,
                    buffers: &[Option<w::VertexBufferLayout<'_>>],
                    entries: &[(u32, Resource<'_>)]| {
            let post = fs == Some("develop");
            let mist = fs == Some("mist");
            let shadow = fs.is_none() || fs == Some("shadow_cutout");
            let targets = [Some(w::ColorTargetState {
                format: if post { OUTPUT } else { HDR },
                blend: mist.then_some(w::BlendState::ALPHA_BLENDING),
                write_mask: if mist {
                    w::ColorWrites::COLOR
                } else {
                    w::ColorWrites::ALL
                },
            })];
            let pipeline = gpu.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(vs),
                layout: None,
                vertex: w::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                fragment: fs.map(|name| w::FragmentState {
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    targets: if shadow { &[] } else { &targets },
                }),
                primitive: Default::default(),
                depth_stencil: (!post).then_some(w::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(!mist),
                    depth_compare: Some(w::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: if shadow {
                        w::DepthBiasState {
                            constant: 2,
                            slope_scale: 1.75,
                            clamp: 0.,
                        }
                    } else {
                        Default::default()
                    },
                }),
                multisample: w::MultisampleState {
                    count: if shadow || post { 1 } else { samples },
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            });
            let globals = bind(&gpu, &pipeline, 0, entries);
            Pass { pipeline, globals }
        };
        let shadow = make("sun_forest", Some("shadow_cutout"), &[], &globals[..1]);
        let shadow_bike = make("sun_rider", None, &[rider.clone()], &globals[..1]);
        let lit = make("forest", Some("surface"), &[], &globals);
        let atlas = materials::rider_atlas(&gpu, &queue, rider_albedo)?;
        let mut mounted = globals.to_vec();
        mounted.push((7, Resource::TextureView(&atlas)));
        let lit_bike = make("rider", Some("mounted"), &[rider], &mounted);
        let particles = make("drift", Some("mist"), &[splats], &globals[..1]);
        let lens = make(
            "screen",
            Some("develop"),
            &[],
            &[
                (0, frame.as_entire_binding()),
                (5, Resource::TextureView(&scene)),
                (6, Resource::Sampler(&image)),
            ],
        );
        let (pages, splats) = forest::upload(&gpu, mesh, &shadow.pipeline, &lit.pipeline)?;
        let mist_count = splats.len() as u32;
        let mist = if mist_count > 0 {
            gpu.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Causal water mist"),
                contents: bytemuck::cast_slice(&splats),
                usage: Usage::VERTEX,
            })
        } else {
            buffer("no mist", 64, Usage::VERTEX)
        };
        let vertices = buffer("rider vertices", 4, Usage::VERTEX);
        let indices = buffer("rider indices", 4, Usage::INDEX);
        eprintln!(
            "Threadline GPU {} | {}x{} {}xMSAA | {} triangles, {} resident pages, LOD0 Nanite frustum + indirect | {}² PCF | Poly Haven material scans | {} Gaussian mist instances | HDR contact shading + lens",
            backend.adapter_summary(),
            width,
            height,
            samples,
            mesh.indices.len() / 3,
            pages.len(),
            shadow_size,
            mist_count
        );
        Ok(Self {
            gpu,
            queue,
            frame,
            staging,
            output,
            scene,
            msaa,
            final_view,
            shadow_size,
            route,
            depth,
            sun,
            shadow,
            shadow_bike,
            lit,
            lit_bike,
            particles,
            lens,
            pages,
            vertices,
            indices,
            mist,
            mist_count,
            pitch,
            first_frame: true,
        })
    }

    /// The native player samples this target directly in its HUD pass.
    pub(super) fn final_view(&self) -> &w::TextureView {
        &self.final_view
    }

    pub(super) fn encode_frame(
        &mut self,
        camera: FrameCamera,
        moving: &Mesh,
        elapsed: f32,
    ) -> w::CommandEncoder {
        let (gpu, queue) = (&self.gpu, &self.queue);
        let (width, height) = (self.output.width(), self.output.height());
        let aspect = width as f32 / height as f32;
        let mut rig = PerspectiveCamera3D::new(camera.eye, camera.fov_y.to_degrees(), aspect);
        rig.near = 0.035;
        rig.far = 48.;
        rig.look_at(camera.target, camera.up);
        let view = rig.view_matrix();
        let proj = rig.projection_matrix();
        let shadow_size = self.shadow_size;
        // Direction, direct irradiance, fog density, sky fill, cool cast.
        let (light, weather) = match self.route {
            Route::Alder => (Vec3::new(-0.54, 0.81, 0.33), [1.14, 0.00125, 0.98, 0.04]),
            Route::Hemlock => (Vec3::new(0.58, 0.71, -0.43), [1.28, 0.00079, 0.88, 0.19]),
            Route::Ravine => (Vec3::new(0.31, 0.9, -0.21), [0.70, 0.00153, 1.10, 0.84]),
        };
        let light = light.normalize();
        let light_proj = bevy_math::proj::orthographic(-13., 13., -13., 13., 0.1, 72.);
        let center = camera.eye + (camera.target - camera.eye).normalize() * 5.;
        // Snap the light-space origin to whole texels to prevent crawling shadows.
        rig.position = Vec3::ZERO;
        rig.look_at(-light, Vec3::Y);
        let light_basis = rig.view_matrix();
        let cell = 26. / shadow_size as f32;
        let anchor = (light_basis.transform_point3(center) / cell).round() * cell;
        let light_view = Mat4::from_translation(-anchor - Vec3::Z * 43.) * light_basis;
        let uniform = Uniform {
            weather,
            world: (proj * view).to_cols_array_2d(),
            sun: (light_proj * light_view).to_cols_array_2d(),
            eye_time: camera.eye.extend(elapsed).to_array(),
            light: light.extend(aspect).to_array(),
            right: view
                .row(0)
                .truncate()
                .extend(if camera.fisheye { 1. } else { 0. })
                .to_array(),
            up: view
                .row(1)
                .truncate()
                .extend((camera.fov_y * 0.5).tan())
                .to_array(),
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&uniform));
        for (buf, bytes, usage) in [
            (
                &mut self.vertices,
                bytemuck::cast_slice(&moving.vertices),
                Usage::VERTEX,
            ),
            (
                &mut self.indices,
                bytemuck::cast_slice(&moving.indices),
                Usage::INDEX,
            ),
        ] {
            if bytes.is_empty() {
                continue;
            }
            if buf.size() < bytes.len() as u64 {
                *buf = gpu.create_buffer(&w::BufferDescriptor {
                    label: Some("mounted rider"),
                    size: bytes.len().next_power_of_two() as u64,
                    usage: usage | Usage::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(buf, 0, bytes);
        }
        let mut encoder = gpu.create_command_encoder(&Default::default());
        let mut camera_cull =
            NaniteCullParams::new(proj * view, proj, camera.eye, 0.035, width, height);
        let mut light_cull = NaniteCullParams::new(
            light_proj * light_view,
            light_proj,
            center + light * 43.,
            0.1,
            shadow_size,
            shadow_size,
        );
        camera_cull.cull_flags = CULL_FLAG_FRUSTUM;
        light_cull.cull_flags = CULL_FLAG_FRUSTUM;
        for page in &self.pages {
            page.shadow
                .culler
                .encode_cull(queue, &mut encoder, &light_cull);
            page.camera
                .culler
                .encode_cull(queue, &mut encoder, &camera_cull);
        }
        let sky = w::Color {
            r: 0.42,
            g: 0.53,
            b: 0.58,
            a: 48.,
        };
        for shadow in [true, false] {
            let color = [Some(w::RenderPassColorAttachment {
                view: self.msaa.as_ref().unwrap_or(&self.scene),
                resolve_target: self.msaa.as_ref().map(|_| &self.scene),
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(sky),
                    store: if self.msaa.is_some() {
                        w::StoreOp::Discard
                    } else {
                        w::StoreOp::Store
                    },
                },
            })];
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some(if shadow { "sun" } else { "course" }),
                color_attachments: if shadow { &[] } else { &color },
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: if shadow { &self.sun } else { &self.depth },
                    depth_ops: Some(w::Operations {
                        load: w::LoadOp::Clear(1.),
                        store: if shadow {
                            w::StoreOp::Store
                        } else {
                            w::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let (terrain, bike) = if shadow {
                (&self.shadow, &self.shadow_bike)
            } else {
                (&self.lit, &self.lit_bike)
            };
            terrain.start(&mut pass);
            for page in &self.pages {
                let draw = if shadow { &page.shadow } else { &page.camera };
                pass.set_bind_group(1, &draw.geometry, &[]);
                pass.draw_indirect(draw.culler.single_draw_indirect_buffer(), 0);
            }
            if !moving.indices.is_empty() {
                bike.start(&mut pass);
                pass.set_vertex_buffer(0, self.vertices.slice(..));
                pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint32);
                pass.draw_indexed(0..moving.indices.len() as u32, 0, 0..1);
            }
            if !shadow && self.mist_count > 0 {
                self.particles.start(&mut pass);
                pass.set_vertex_buffer(0, self.mist.slice(..));
                pass.draw(0..6, 0..self.mist_count);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("lens"),
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &self.final_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: Default::default(),
                })],
                ..Default::default()
            });
            self.lens.start(&mut pass);
            pass.draw(0..3, 0..1);
        }
        encoder
    }

    pub fn frame(
        &mut self,
        camera: FrameCamera,
        moving: &Mesh,
        elapsed: f32,
    ) -> Result<Vec<u8>, String> {
        let mut encoder = self.encode_frame(camera, moving, elapsed);
        let (gpu, queue) = (&self.gpu, &self.queue);
        let (width, height) = (self.output.width(), self.output.height());
        encoder.copy_texture_to_buffer(
            self.output.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer: &self.staging,
                layout: w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.pitch),
                    rows_per_image: None,
                },
            },
            self.output.size(),
        );
        queue.submit([encoder.finish()]);
        let slice = self.staging.slice(..);
        let (send, receive) = std::sync::mpsc::channel();
        slice.map_async(w::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        gpu.poll(w::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| e.to_string())?;
        receive
            .recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mapped = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for row in mapped.chunks_exact(self.pitch as usize) {
            pixels.extend_from_slice(&row[..width as usize * 4]);
        }
        drop(mapped);
        self.staging.unmap();
        if self.first_frame {
            for page in &self.pages {
                let stats = page
                    .camera
                    .culler
                    .stats_readback(gpu, queue)
                    .map_err(|e| e.to_string())?;
                eprintln!("Threadline first-frame camera cull {stats:?}");
            }
            self.first_frame = false;
        }
        Ok(pixels)
    }
}
