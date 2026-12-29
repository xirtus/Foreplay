// SPDX-License-Identifier: MPL-2.0
//! Native trial renderer. Both the live swapchain and the offscreen gallery
//! use the same shaded triangles, directional shadows, camera and HUD.
use crate::{showcase_coast, showcase_hud, showcase_mesh, showcase_wisp};
pub(crate) mod foliage;
pub(crate) mod harbor;
pub(crate) mod warmup;
pub(crate) mod winter;
use bevy_math::{Mat4, Vec3, proj, vec3};
use foreplay_core::scene_residency::Progress;
use foreplay_player::showcase::{Game, Session, api::LabView};
use warmup::Stage;
use wgpu::{Device, Queue, Texture, TextureFormat, TextureUsages as Usage, TextureView};

pub(crate) const DEPTH: TextureFormat = TextureFormat::Depth32Float;
pub(crate) const SAMPLES: u32 = 4;
const SHADOW_SIZE: u32 = 2048;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Vertex {
    position: [f32; 3],
    normal: [i8; 4],
    color: u32,
}
impl Vertex {
    pub(crate) fn face(out: &mut Vec<Self>, [a, b, c]: [Vec3; 3], color: u32) {
        if let Some(n) = (b - a).cross(c - a).try_normalize() {
            let normal = n.extend(0.).to_array().map(|v| (127. * v).round() as i8);
            // Paired foliage triangles share UV corners on the diagonal.
            // The normal's spare byte holds a two-bit corner, preserving
            // the 20-byte vertex stride used by the rest of the landscape.
            let uv = match color >> 24 {
                16 | 18 | 22 => [0, 1, 2],
                17 | 19 | 23 => [0, 2, 3],
                _ => [0; 3],
            };
            out.extend([a, b, c].into_iter().zip(uv).map(|(p, corner)| {
                let mut normal = normal;
                normal[3] = corner;
                Self {
                    position: p.to_array(),
                    normal,
                    color,
                }
            }));
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Camera {
    clip: [[f32; 4]; 4],
    inverse_clip: [[f32; 4]; 4],
    light_clip: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    horizon: [f32; 4],
    zenith: [f32; 4],
    ground: [f32; 4],
    course: [f32; 4],
    wet: [f32; 4],
}

pub(crate) fn look_at(eye: Vec3, focus: Vec3) -> Mat4 {
    let back = (eye - focus).normalize();
    let right = Vec3::Y.cross(back).normalize();
    let up = back.cross(right);
    Mat4::from_cols(
        right.extend(0.),
        up.extend(0.),
        back.extend(0.),
        eye.extend(1.),
    )
    .inverse()
}

fn camera(
    game: Game,
    v: &LabView,
    aspect: f32,
    seconds: f32,
    moan: bool,
    selecting: Option<f32>,
) -> Camera {
    let forward = (v.forward * vec3(1., 0., 1.)).normalize_or(Vec3::NEG_Z);
    // Angle in radians above the plane, look ahead, lift, shadow radius.
    let (pitch, lead, rise, radius, haze, zenith): (f32, _, _, f32, _, _) = match game {
        Game::Hyper => (0.48, 0.5, 0.6, 42., 1.65, [0.13, 0.38, 0.68, 0.]),
        Game::Adventure => (0.67, 0., 0.30, 24., 3.1, [0.22, 0.42, 0.62, 0.]),
        Game::Driving => (0.295, 1.45, 0.38, 45., 0.85, [0.12, 0.47, 0.74, 0.]),
        Game::Skating => (0.32, 0.1, 0.10, 36., 1.9, [0.18, 0.52, 0.74, 0.]),
        Game::Flying => (0.19, 4.0, 0.92, 80., 0.24, [0.13, 0.36, 0.67, 0.]),
    };
    let mut focus = v.focus + lead * forward + rise * Vec3::Y;
    let (mode, light_y) = match game {
        Game::Hyper => (1., 0.45),
        Game::Adventure => (1., 0.51),
        Game::Driving => (2., 0.35),
        Game::Skating => (3., 0.085),
        Game::Flying => (4., 0.185),
    };
    let (pitch, distance) = if moan {
        (pitch, v.distance)
    } else {
        match game {
            Game::Hyper => (0.19, 5.6),
            Game::Adventure => {
                focus += Vec3::X * 0.63 + Vec3::Y * 0.12;
                (0.33, 6.25)
            }
            Game::Driving => (0.252, 8.8),
            Game::Skating => (0.28, 5.7),
            Game::Flying => (0.165, 14.5),
        }
    };
    let mut back = -forward;
    let mut distance = distance;
    let mut pitch = pitch;
    if let Some(t) = selecting {
        let arc = (t * 0.34).sin() * 0.19;
        let (turn, scale) = match game {
            Game::Hyper => (0.24, 0.85),
            Game::Adventure => (0.62, 0.75),
            Game::Driving => (-0.82, 0.85),
            Game::Skating => (0.71, 0.85),
            Game::Flying => (0.88, 0.92),
        };
        back = bevy_math::Quat::from_rotation_y(turn + arc) * back;
        pitch = (pitch - 0.07).max(0.11);
        if !moan {
            distance *= scale;
        }
        focus -= forward * lead;
        if game == Game::Skating || game == Game::Adventure {
            focus += Vec3::Y * 0.32;
        }
    }
    if game == Game::Hyper {
        pitch = (pitch - v.forward.y.clamp(-1., 1.).asin()).clamp(-0.88, 1.38);
    }
    let eye = if game == Game::Hyper && v.distance < 0.1 {
        focus = v.focus + v.forward;
        v.focus
    } else {
        let ray = Vec3::Y * pitch.sin() + back * pitch.cos();
        if game == Game::Hyper {
            let mut step = 0.18;
            while step < distance {
                let p = focus + ray * step;
                if foreplay_player::showcase::village::blocked(p, 0.12)
                    || p.y <= foreplay_player::showcase::terrain::offset(game, p.x, p.z) + 0.16
                {
                    distance = (step - 0.18).max(0.2);
                    break;
                }
                step += 0.16;
            }
        }
        focus + ray * distance
    };
    let fov = 55.0f32.to_radians() / aspect.clamp(0.76, 1.);
    let shift = if selecting.is_some() { 0.335 } else { 0. };
    let clip = Mat4::from_translation(vec3(shift, 0., 0.))
        * proj::perspective(fov, aspect, 0.08, 850.)
        * look_at(eye, focus);
    let sun = if moan {
        vec3(-0.68, 0.92, -0.42)
    } else {
        vec3(-0.38, light_y, -0.86)
    }
    .normalize();
    let light_dir = look_at(sun * 180., Vec3::ZERO);
    // Move by a whole number of texels to keep the shadow grid stable.
    let center = light_dir.transform_point3(focus + forward * (0.25 * radius));
    let step = 2. * radius / SHADOW_SIZE as f32;
    let c = (center / step).round() * step;
    let light_clip = proj::orthographic(
        c.x - radius,
        c.x + radius,
        c.y - radius,
        c.y + radius,
        -c.z - 2.5 * radius,
        -c.z + 2.5 * radius,
    ) * light_dir;
    use foreplay_player::showcase::{api::Shape, terrain};
    let actor = v.items.iter().find(|i| {
        matches!(
            i.shape,
            Shape::Car | Shape::Skater | Shape::Glider | Shape::Hero
        )
    });
    let p = actor.map_or(v.focus, |a| a.position);
    let (rx, rz, lift) = match game {
        Game::Hyper => (0.66, 0.58, 0.83),
        Game::Adventure => (0.54, 0.52, 0.9),
        Game::Driving => (1.35, 2.53, 0.95),
        Game::Flying => (3.54, 2.33, 0.75),
        Game::Skating => (0.42, 0.85, 0.95),
    };
    let agl = (p.y - terrain::offset(game, p.x, p.z) - lift).max(0.);
    Camera {
        ground: p.extend(agl).to_array(),
        course: [forward.x, forward.z, rx, rz],
        wet: terrain::region(game),
        clip: clip.to_cols_array_2d(),
        inverse_clip: clip.inverse().to_cols_array_2d(),
        light_clip: light_clip.to_cols_array_2d(),
        eye: eye.extend(seconds).to_array(),
        sun: sun.extend(haze).to_array(),
        horizon: [1.0, 0.83, 0.62, if moan { 0. } else { mode }],
        zenith,
    }
}

fn texture(
    device: &Device,
    size: [u32; 2],
    format: TextureFormat,
    sample_count: u32,
    extra: Usage,
) -> Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Showcase target"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: Usage::RENDER_ATTACHMENT | extra,
        view_formats: &[],
    })
}

#[derive(Clone)]
pub(crate) struct Pass {
    pub(crate) pipeline: wgpu::RenderPipeline,
    pub(crate) bindings: wgpu::BindGroup,
}
impl Pass {
    // Querying the layout of an invalid pipeline can panic even inside an
    // error scope. Check the result before building the camera bind group.
    pub(crate) fn pipeline(
        device: &Device,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> Result<wgpu::RenderPipeline, String> {
        warmup::checked(device, || device.create_render_pipeline(desc))
    }

    fn apply(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
    }
}

struct Targets {
    size: [u32; 2],
    color: TextureView,
    depth: TextureView,
}

pub(crate) struct Frame<'a> {
    pub session: &'a Session,
    pub view: &'a LabView,
    pub paused: bool,
    pub motion: f32,
}
pub(crate) struct Graphics {
    pub(crate) muted: bool,
    pub(crate) selecting: Option<f32>,
    pub(crate) hidden: bool,
    coast: Option<showcase_coast::Landscape>,
    conditions: crate::showcase_conditions::Conditions,
    models: crate::showcase_models::Models,
    moan: bool,
    progress: Progress,
    sky: Pass,
    scene: Pass,
    sun: Pass,
    district: Pass,
    district_sun: Pass,
    shadow: TextureView,
    targets: Option<Targets>,
    params: wgpu::Buffer,
    vertices: Vec<Vertex>,
    upload: wgpu::Buffer,
    ui: egui::Context,
    hud: egui_wgpu::Renderer,
}

fn vertex_buffer(device: &Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Showcase mesh batch"),
        size,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
    })
}

impl Graphics {
    pub(crate) fn switch_style(&mut self) {
        self.moan = !self.moan;
    }

    pub(crate) fn switch_vehicle(&mut self) {
        self.models.alternate = !self.models.alternate;
    }

    pub fn new(device: &Device, queue: &Queue, format: TextureFormat) -> Result<Self, String> {
        let trace = std::env::var_os("FOREPLAY_TRACE_WARMUP").is_some();
        Self::with_progress(device, queue, format, |p| {
            if trace {
                let c = p.required;
                eprintln!(
                    "Coastal GPU • {} ready / {} pending / {} failed",
                    c.ready, c.pending, c.failed
                );
            }
        })
    }

    fn with_progress(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        report: impl FnMut(Progress),
    ) -> Result<Self, String> {
        let moan = match std::env::args()
            .skip_while(|s| s != "--style")
            .nth(1)
            .as_deref()
        {
            None | Some("golden") => false,
            Some("moan") => true,
            Some(s) => return Err(format!("Unknown style {s}. Choose golden or moan.")),
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Coastal trials"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("showcase_scene.wgsl"),
                    include_str!("showcase_district.wgsl"),
                    include_str!("showcase_horizon.wgsl"),
                    include_str!("showcase_surface.wgsl"),
                    include_str!("showcase_models/model.wgsl")
                )
                .into(),
            ),
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(e.to_string());
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shadow = texture(device, [SHADOW_SIZE; 2], DEPTH, 1, Usage::TEXTURE_BINDING)
            .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Showcase sun"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Showcase camera"),
            size: size_of::<Camera>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let surfaces = showcase_coast::materials(device, queue)?;
        let botany = crate::showcase_botany::texture(device, queue);
        let conditions = crate::showcase_conditions::Conditions::new(device);
        let surface_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Coastal trilinear surface sampling"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("Coastal GPU resources: {e}"));
        }
        let make = |vs: &str, fs: Option<&str>| -> Result<Pass, String> {
            let is_sky = vs == "vs_sky";
            let shadow_pass = vs == "vs_sun" || vs == "vs_district_sun";
            let blocks = vs.starts_with("vs_district");
            let box_layout = [Some(wgpu::VertexBufferLayout {
                array_stride: 32,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Snorm16x2,3=>Uint32],
            })];
            let mesh_layout = [Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Snorm8x4,2=>Uint32],
            })];
            let outputs = [Some(format.into())];
            let constants = [("srgb", if format.is_srgb() { 1.0 } else { 0.0 })];
            let pipeline = Pass::pipeline(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some(vs),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vs),
                        buffers: if is_sky {
                            &[]
                        } else if blocks {
                            &box_layout
                        } else {
                            &mesh_layout
                        },
                        compilation_options: Default::default(),
                    },
                    fragment: fs.map(|name| wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(name),
                        targets: if shadow_pass { &[] } else { &outputs },
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants: &constants,
                            ..Default::default()
                        },
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: if blocks { Some(wgpu::Face::Back) } else { None },
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH,
                        depth_write_enabled: Some(!is_sky),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: if shadow_pass { 1 } else { SAMPLES },
                        ..Default::default()
                    },
                    multiview_mask: None,
                    cache: None,
                },
            )?;
            let entries = [
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&surfaces[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&surfaces[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&surface_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&botany),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&conditions.view),
                },
            ];
            let sun_entries = [entries[0].clone(), entries[5].clone(), entries[6].clone()];
            let sky_entries = [entries[0].clone(), entries[5].clone(), entries[7].clone()];
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(vs),
                layout: &pipeline.get_bind_group_layout(0),
                entries: if blocks && shadow_pass {
                    &entries[..1]
                } else if shadow_pass {
                    &sun_entries
                } else if is_sky {
                    &sky_entries
                } else {
                    &entries
                },
            });
            Ok(Pass { pipeline, bindings })
        };
        let ready = warmup::Ready::prepare(
            device,
            |stage| match stage {
                Stage::Sun => make("vs_sun", Some("fs_sun")),
                Stage::District => make("vs_district", Some("fs_scene")),
                Stage::DistrictSun => make("vs_district_sun", None),
                Stage::Scene => make("vs_scene", Some("fs_scene")),
                Stage::Sky => make("vs_sky", Some("fs_sky")),
                Stage::ModelSun | Stage::Model => crate::showcase_models::Models::pass(
                    device,
                    format,
                    &shader,
                    &params,
                    &shadow,
                    &sampler,
                    stage == Stage::Model,
                ),
            },
            report,
        )?;
        let mut models = crate::showcase_models::Models::new(
            ready.pass(Stage::ModelSun),
            ready.pass(Stage::Model),
        );
        models.alternate = std::env::args().any(|s| s == "--taxi");
        let hud = warmup::checked(device, || {
            egui_wgpu::Renderer::new(device, format, Default::default())
        })?;
        let ui = egui::Context::default();
        showcase_hud::golden::fonts(&ui);
        Ok(Self {
            selecting: None,
            muted: false,
            hidden: std::env::args().any(|s| s == "--no-hud"),
            conditions,
            coast: None,
            models,
            moan,
            progress: ready.progress(),
            sky: ready.pass(Stage::Sky),
            scene: ready.pass(Stage::Scene),
            sun: ready.pass(Stage::Sun),
            district: ready.pass(Stage::District),
            district_sun: ready.pass(Stage::DistrictSun),
            shadow,
            targets: None,
            params,
            vertices: Vec::with_capacity(32768),
            upload: vertex_buffer(device, 1024 * 1024),
            ui,
            hud,
        })
    }

    // Both galleries use the live shaders, shadow map and multisample resolve.
    fn world_pass(
        &mut self,
        device: &Device,
        queue: &Queue,
        target: &Texture,
        camera: &Camera,
        with_coast: bool,
    ) -> Result<(wgpu::CommandEncoder, TextureView), String> {
        let coast = self.coast.as_ref().filter(|_| with_coast);
        let size = [target.width(), target.height()];
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(camera));
        let data = bytemuck::cast_slice(&self.vertices);
        if data.is_empty() {
            return Err("Missing showcase geometry".into());
        }
        if self.upload.size() < data.len() as u64 {
            self.upload = vertex_buffer(device, data.len().next_power_of_two() as u64);
        }
        queue.write_buffer(&self.upload, 0, data);
        if self.targets.as_ref().is_none_or(|t| t.size != size) {
            self.targets = Some(Targets {
                size,
                color: texture(device, size, target.format(), SAMPLES, Usage::empty())
                    .create_view(&Default::default()),
                depth: texture(device, size, DEPTH, SAMPLES, Usage::empty())
                    .create_view(&Default::default()),
            });
        }
        let targets = self.targets.as_ref().unwrap();
        let output = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        let depth = |view| wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Sun depth"),
                depth_stencil_attachment: Some(depth(&self.shadow)),
                ..Default::default()
            });
            self.sun.apply(&mut pass);
            if let Some(coast) = coast {
                coast.draw(&mut pass, camera.light_clip);
            }
            pass.set_vertex_buffer(0, self.upload.slice(..));
            pass.draw(0..self.vertices.len() as u32, 0..1);
            if let Some(coast) = coast.filter(|_| !self.moan) {
                if let Some(w) = &coast.waterfront {
                    self.district_sun.apply(&mut pass);
                    w.draw(&mut pass, camera.light_clip);
                }
                self.models.draw(&mut pass, false);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Coastal world"),
                depth_stencil_attachment: Some(depth(&targets.depth)),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color,
                    depth_slice: None,
                    resolve_target: Some(&output),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                ..Default::default()
            });
            self.sky.apply(&mut pass);
            pass.draw(0..3, 0..1);
            self.scene.apply(&mut pass);
            if let Some(coast) = coast {
                coast.draw(&mut pass, camera.clip);
            }
            pass.set_vertex_buffer(0, self.upload.slice(..));
            pass.draw(0..self.vertices.len() as u32, 0..1);
            if let Some(coast) = coast.filter(|_| !self.moan) {
                if let Some(w) = &coast.waterfront {
                    self.district.apply(&mut pass);
                    w.draw(&mut pass, camera.clip);
                }
                self.models.draw(&mut pass, true);
            }
        }
        Ok((encoder, output))
    }

    pub fn draw(
        &mut self,
        device: &Device,
        queue: &Queue,
        target: &Texture,
        frame: Frame<'_>,
    ) -> Result<(), String> {
        let Frame {
            session,
            view,
            paused,
            motion,
        } = frame;
        let size = [target.width(), target.height()];
        let time = session.elapsed_ticks() as f32 / 120.0 + self.selecting.unwrap_or(0.);
        let game = session.game();
        let camera = camera(
            game,
            view,
            size[0] as f32 / size[1] as f32,
            time,
            self.moan,
            self.selecting,
        );
        if self
            .coast
            .as_ref()
            .is_none_or(|c| c.game != game || c.moan != self.moan)
        {
            if !self.moan {
                self.conditions.prepare(queue, game, view);
            }
            self.coast = Some(showcase_coast::Landscape::new(
                device, game, view, self.moan,
            )?);
        }

        self.vertices.clear();
        let replacement = if self.moan {
            None
        } else {
            self.models
                .prepare(device, queue, session, &view.items, time, motion)?
        };
        for item in &view.items {
            if replacement == Some(item.shape) {
                continue;
            }
            let Some(part) = showcase_coast::detail(game, self.moan, item) else {
                continue;
            };
            if showcase_coast::is_mark(game, &part) {
                continue;
            }
            let mut face = |points, color| Vertex::face(&mut self.vertices, points, color);
            if crate::showcase_waypoints::emit(game, &part, time, &mut face) {
                continue;
            }
            if !self.moan && crate::showcase_beacons::emit(game, &part, time, &mut face) {
                continue;
            }
            if !self.moan && part.shape == foreplay_player::showcase::api::Shape::Rival {
                showcase_wisp::emit(&part, time, face);
            } else {
                showcase_mesh::emit(&part, time, motion, face);
            }
        }
        if let Some(street) = session.harbor() {
            let mounted = !self.moan && self.models.mounted_traffic();
            let mut face = |p, c| Vertex::face(&mut self.vertices, p, c);
            harbor::traffic(street, time, mounted, &mut face);
            if mounted {
                for (pose, turn) in self.models.drivers() {
                    harbor::driver(pose, turn, &mut face);
                }
            }
        }
        let (mut encoder, output) = self.world_pass(device, queue, target, &camera, true)?;
        let scale = (size[0] as f32 / 1280.)
            .min(size[1] as f32 / 720.)
            .clamp(0.5, 3.);
        let viewport = egui::vec2(size[0] as f32, size[1] as f32) / scale;
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, viewport)),
            ..Default::default()
        };
        raw.viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        let mut ui = self.ui.run_ui(raw, |ui| {
            if self.selecting.is_some() {
                showcase_hud::golden::routes(
                    ui,
                    game,
                    self.moan,
                    self.models.alternate,
                    self.muted,
                );
            } else if !self.hidden || paused {
                if self.moan {
                    showcase_hud::paint(ui, session, view, paused)
                } else {
                    showcase_hud::golden::paint(ui, session, view, paused)
                }
            }
        });
        for (id, changes) in &ui.textures_delta.set {
            for change in changes {
                self.hud.update_texture(device, queue, *id, change);
            }
        }
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point: ui.pixels_per_point,
        };
        let jobs = self.ui.tessellate(ui.shapes, ui.pixels_per_point);
        let extra = self
            .hud
            .update_buffers(device, queue, &mut encoder, &jobs, &desc);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Coastal HUD"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.hud.render(&mut pass.forget_lifetime(), &jobs, &desc);
        }
        queue.submit(extra.into_iter().chain([encoder.finish()]));
        for id in &ui.textures_delta.free {
            self.hud.free_texture(id);
        }
        ui.textures_delta.clear();
        Ok(())
    }
}

/// Capture aligned RGBA rows for an actual game replay, including the HUD.
pub(crate) fn capture(
    renderer: &mut Graphics,
    device: &Device,
    queue: &Queue,
    session: &Session,
    path: &std::path::Path,
) -> Result<(), String> {
    read_frame(renderer, device, queue, session, |pixels, w, h| {
        image::save_buffer(path, pixels, w, h, image::ColorType::Rgba8).map_err(|e| e.to_string())
    })
}

fn read_frame<T>(
    renderer: &mut Graphics,
    device: &Device,
    queue: &Queue,
    session: &Session,
    consume: impl FnOnce(&[u8], u32, u32) -> Result<T, String>,
) -> Result<T, String> {
    read_view(renderer, device, queue, session, &session.view(), consume)
}

fn read_view<T>(
    renderer: &mut Graphics,
    device: &Device,
    queue: &Queue,
    session: &Session,
    view: &LabView,
    consume: impl FnOnce(&[u8], u32, u32) -> Result<T, String>,
) -> Result<T, String> {
    let (w, h) = (1280, 720);
    let output = texture(
        device,
        [w, h],
        TextureFormat::Rgba8Unorm,
        1,
        Usage::COPY_SRC,
    );
    let motion = if session.tick() == session.game().replay_ticks() {
        0.0
    } else {
        1.0
    };
    renderer.draw(
        device,
        queue,
        &output,
        Frame {
            session,
            view,
            paused: false,
            motion,
        },
    )?;
    read_pixels(device, queue, &output, session.game().id(), consume)
}

fn read_pixels<T>(
    device: &Device,
    queue: &Queue,
    output: &Texture,
    label: &str,
    consume: impl FnOnce(&[u8], u32, u32) -> Result<T, String>,
) -> Result<T, String> {
    let (w, h) = (output.width(), output.height());
    let size = output.size();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Showcase image"),
        size: u64::from(w * h * 4),
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        output.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| e.to_string())?;
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let pixels = slice.get_mapped_range().map_err(|e| e.to_string())?;
    if pixels.chunks_exact(4).any(|p| p[3] != 255)
        || pixels.chunks_exact(4).all(|p| p == &pixels[..4])
    {
        return Err(format!("Invalid gallery frame for {label}"));
    }
    consume(&pixels, w, h)
}

/// Capture receipts go to stderr so existing gallery JSON stays readable.
/// A functioning wgpu device can be software. Keep the device type explicit.
pub(crate) fn report_adapter(gpu: &foreplay_render::WgpuRenderDevice) {
    if let Some(adapter) = gpu.adapter() {
        let info = adapter.get_info();
        let receipt = serde_json::json!({
            "schema": "foreplay.player.adapter/1",
            "adapter": info.name,
            "backend": format!("{:?}", info.backend),
            "deviceType": format!("{:?}", info.device_type),
        });
        eprintln!("{receipt}");
    }
}

/// Offscreen wall clock including CPU scene preparation, dynamic uploads and
/// GPU completion. There is no swapchain, audio callback, screenshot readback,
/// or throughput smoothed by rendering several frames in flight.
pub(crate) fn benchmark(samples: u64) -> Result<(), String> {
    use serde_json::json;
    use std::time::Instant;
    const SIZE: [u32; 2] = [1280, 720];
    if !(1..=240).contains(&samples) {
        return Err("Choose 1 to 240 frames per trial".into());
    }
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    report_adapter(&gpu);
    let device = gpu.device().ok_or("missing benchmark GPU")?;
    let queue = gpu.queue().ok_or("missing benchmark queue")?;
    let info = gpu.adapter().ok_or("missing benchmark adapter")?.get_info();
    let format = TextureFormat::Rgba8Unorm;
    let init = Instant::now();
    let mut g = Graphics::new(device, queue, format)?;
    let output = texture(device, SIZE, format, 1, Usage::empty());
    let wait = || {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())
    };
    wait()?;
    let init_ms = init.elapsed().as_secs_f64() * 1e3;
    let mut runs = Vec::new();
    for (game, start) in [
        (Game::Adventure, 84),
        (Game::Driving, 318),
        (Game::Skating, 148),
        (Game::Flying, 944),
    ] {
        let mut session = Session::new(game, true)?;
        for _ in 0..start {
            session.step(Default::default());
        }
        let mut ms = Vec::with_capacity(samples as usize);
        let mut max_dynamic = 0;
        let mut initial = 0.;
        for i in 0..samples + 6 {
            let frame = Instant::now();
            for _ in 0..2 {
                session.step(Default::default());
            }
            g.draw(
                device,
                queue,
                &output,
                Frame {
                    session: &session,
                    view: &session.view(),
                    paused: false,
                    motion: 1.,
                },
            )?;
            wait()?;
            let elapsed = frame.elapsed().as_secs_f64() * 1e3;
            if i == 0 {
                initial = elapsed;
            }
            if i >= 6 {
                ms.push(elapsed);
            }
            max_dynamic = max_dynamic.max(g.vertices.len() / 3);
        }
        ms.sort_by(f64::total_cmp);
        let median = (ms[(ms.len() - 1) / 2] + ms[ms.len() / 2]) * 0.5;
        let p95 = ms[(ms.len() * 95).div_ceil(100) - 1];
        let (scene_tris, scene_bytes) = g.coast.as_ref().unwrap().resident_mesh();
        let (actor_tris, actor_bytes) = if g.moan {
            (0, 0)
        } else {
            g.models.resident_mesh()
        };
        runs.push(json!({
            "game":game.id(),"medianMs":median,"p95Ms":p95,"firstFrameMs":initial,
            "landscapeTriangles":scene_tris,"landscapeBytes":scene_bytes,
            "activeModelTriangles":actor_tris,"activeModelMeshBytes":actor_bytes,
            "maxDynamicTriangles":max_dynamic,"maxDynamicVertexBytes":max_dynamic*3*size_of::<Vertex>(),
        }));
    }
    let report = json!({
        "schema":"foreplay.trial.bench/1","adapter":info.name,"backend":format!("{:?}",info.backend),
        "style":if g.moan{"moan"}else{"golden"},"frames":samples,"warmup":6,
        "resolution":SIZE,"msaa":SAMPLES,"shadowMap":SHADOW_SIZE,"hud":!g.hidden,
        "worldPipelinesReady":g.progress.required.ready,
        "initializationMs":init_ms,"clock":"two 120 Hz steps through synchronized offscreen GPU completion","trials":runs
    });
    println!("{report}");
    Ok(())
}
