// SPDX-License-Identifier: MPL-2.0
//! Indexed, GPU-skinned GLBs share the trial camera and sun shadow map.
use super::*;
use foreplay_player::showcase::Session;
#[path = "fleet.rs"]
mod fleet;
use crate::showcase_draw::{DEPTH, Pass, SAMPLES};
use fleet::Fleet;
use wgpu::{util::DeviceExt, *};

struct Actor {
    source: Source,
    vertex: Buffer,
    index: Buffer,
    count: u32,
    instances: Vec<Instance>,
    active: usize,
}

struct Instance {
    object: Buffer,
    sun: BindGroup,
    lit: BindGroup,
}

pub(crate) struct Models {
    sun: Pass,
    lit: Pass,
    // An entry for a missing mount avoids probing the filesystem per draw.
    cache: Vec<((Game, bool), Option<Actor>)>,
    pub(crate) alternate: bool,
    active: Option<usize>,
    fleet: Option<Fleet>,
    traffic: Option<PathBuf>,
    driving: bool,
}

fn upload(
    device: &Device,
    queue: &Queue,
    mut pixels: image::RgbaImage,
    color: bool,
) -> TextureView {
    let (width, height) = pixels.dimensions();
    let levels = width.max(height).ilog2() + 1;
    let tex = device.create_texture(&TextureDescriptor {
        label: Some("Local GLB material"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: if color {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        },
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for level in 0..levels {
        let (width, height) = pixels.dimensions();
        queue.write_texture(
            TexelCopyTextureInfo {
                mip_level: level,
                ..tex.as_image_copy()
            },
            pixels.as_raw(),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        if level + 1 < levels {
            pixels = image::imageops::thumbnail(&pixels, (width / 2).max(1), (height / 2).max(1));
        }
    }
    tex.create_view(&Default::default())
}

impl Models {
    pub(crate) fn pass(
        device: &Device,
        format: TextureFormat,
        shader: &ShaderModule,
        params: &Buffer,
        shadow: &TextureView,
        sampler: &Sampler,
        lit: bool,
    ) -> Result<Pass, String> {
        let constants = [("srgb", if format.is_srgb() { 1. } else { 0. })];
        let outputs = [Some(format.into())];
        let pipeline = Pass::pipeline(
            device,
            &RenderPipelineDescriptor {
                label: Some(if lit {
                    "Trial model"
                } else {
                    "Trial model shadow"
                }),
                layout: None,
                vertex: VertexState {
                    module: shader,
                    entry_point: Some(if lit { "vs_model" } else { "vs_model_sun" }),
                    buffers: &[Some(VertexBufferLayout {
                        array_stride: size_of::<Point>() as u64,
                        step_mode: VertexStepMode::Vertex,
                        attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Uint16x4,4=>Float32x4,5=>Float32x4,6=>Float32x2],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: lit.then_some(FragmentState {
                    module: shader,
                    entry_point: Some("fs_model"),
                    targets: &outputs,
                    compilation_options: PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                }),
                primitive: PrimitiveState::default(),
                depth_stencil: Some(DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: MultisampleState {
                    count: if lit { SAMPLES } else { 1 },
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            },
        )?;
        let entries = [
            BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::TextureView(shadow),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::Sampler(sampler),
            },
        ];
        let frame = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Trial model camera"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries[..if lit { 3 } else { 1 }],
        });
        Ok(Pass {
            pipeline,
            bindings: frame,
        })
    }

    pub(crate) fn new(sun: Pass, lit: Pass) -> Self {
        Self {
            sun,
            lit,
            cache: Vec::new(),
            active: None,
            alternate: false,
            fleet: None,
            driving: false,
            traffic: crate::local_apps::traffic(),
        }
    }

    fn load(&self, device: &Device, queue: &Queue, game: Game) -> Result<Option<Actor>, String> {
        let (actor, name) = game.model_binding(self.alternate)?;
        let path = mount_root().join(&name);
        if !path.try_exists().map_err(|e| e.to_string())? {
            if std::env::var_os("FOREPLAY_REQUIRE_TRIAL_MODELS").is_some() {
                return Err(format!("Required local model missing: {}", path.display()));
            }
            eprintln!(
                "{} • {name} unmounted, using procedural actor",
                game.title()
            );
            return Ok(None);
        }
        self.upload_actor(device, queue, game, actor, &path, 1)
            .map(Some)
    }

    fn upload_actor(
        &self,
        device: &Device,
        queue: &Queue,
        game: Game,
        actor: Shape,
        path: &Path,
        n: usize,
    ) -> Result<Actor, String> {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("Invalid model file name")?;
        let mut source = Source::load(actor, path).map_err(|e| format!("{name}: {e}"))?;
        let count = source.indices.len() as u32;
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some(&name),
                contents,
                usage,
            })
        };
        let vertex = buffer(bytemuck::cast_slice(&source.vertices), BufferUsages::VERTEX);
        let index = buffer(bytemuck::cast_slice(&source.indices), BufferUsages::INDEX);
        let material = device.create_sampler(&SamplerDescriptor {
            label: Some("Trial model material"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let defaults = [[255; 4], [128, 128, 255, 255], [255; 4]];
        let map_count = source.maps.iter().flatten().count();
        let views: [TextureView; 3] = std::array::from_fn(|i| {
            let img = source.maps[i]
                .take()
                .unwrap_or_else(|| image::RgbaImage::from_pixel(1, 1, image::Rgba(defaults[i])));
            upload(device, queue, img, i == 0)
        });
        let instances = (0..n)
            .map(|_| {
                let object = device.create_buffer(&BufferDescriptor {
                    label: Some("Trial model pose"),
                    size: size_of::<Object>() as u64,
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let entries = [
                    BindGroupEntry {
                        binding: 0,
                        resource: object.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(&material),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(&views[0]),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::TextureView(&views[1]),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::TextureView(&views[2]),
                    },
                ];
                let bind = |p: &Pass, n: usize| {
                    device.create_bind_group(&BindGroupDescriptor {
                        label: Some(&name),
                        layout: &p.pipeline.get_bind_group_layout(1),
                        entries: &entries[..n],
                    })
                };
                let sun = bind(&self.sun, 1);
                let lit = bind(&self.lit, 5);
                Instance { object, sun, lit }
            })
            .collect();
        println!(
            "{} • {name} • {} triangles, {map_count} maps, {} joints",
            game.title(),
            count / 3,
            source
                .skin
                .map_or(0, |i| source.asset.skins[i].joints.len())
        );
        // Only joints, clips and the hierarchy are needed after upload.
        source.vertices = Vec::new();
        source.indices = Vec::new();
        source.asset.meshes = Vec::new();
        Ok(Actor {
            source,
            vertex,
            index,
            count,
            instances,
            active: 1,
        })
    }

    pub(crate) fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        session: &Session,
        items: &[Item],
        time: f32,
        motion: f32,
    ) -> Result<Option<Shape>, String> {
        let game = session.game();
        self.driving = game == Game::Driving;
        self.active = None;
        if let (Some(street), Some(root)) = (session.harbor(), self.traffic.as_ref()) {
            if self.fleet.is_none() {
                self.fleet = Some(Fleet::new(self, device, queue, root)?);
            }
            let player = if self.alternate {
                None
            } else {
                Some(
                    items
                        .iter()
                        .find(|p| p.shape == Shape::Car)
                        .ok_or("Missing Caiman player")?,
                )
            };
            self.fleet
                .as_mut()
                .unwrap()
                .prepare(queue, street, player, time)?;
            if player.is_some() {
                return Ok(Some(Shape::Car));
            }
        }
        let key = (game, game == Game::Driving && self.alternate);
        let i = if let Some(i) = self.cache.iter().position(|(g, _)| *g == key) {
            i
        } else {
            let model = self.load(device, queue, game)?;
            self.cache.push((key, model));
            self.cache.len() - 1
        };
        let Some(actor) = &self.cache[i].1 else {
            return Ok(None);
        };
        let Some(item) = items.iter().find(|p| p.shape == actor.source.actor) else {
            if game == Game::Hyper {
                return Ok(None);
            } // First-person camera
            return Err("Missing controlled actor in trial scene".into());
        };
        let obj = actor.source.pose(item, time, motion)?;
        queue.write_buffer(&actor.instances[0].object, 0, bytemuck::bytes_of(&obj));
        self.active = Some(i);
        Ok(Some(item.shape))
    }

    pub(crate) fn drivers(&self) -> impl Iterator<Item = (Mat4, f32)> + '_ {
        self.fleet
            .iter()
            .flat_map(|fleet| fleet.drivers.iter().flatten().copied())
    }
    pub(crate) fn mounted_traffic(&self) -> bool {
        self.driving && self.fleet.is_some()
    }
    fn actors(&self) -> impl Iterator<Item = &Actor> {
        let primary = self.active.and_then(|i| self.cache[i].1.as_ref());
        primary.into_iter().chain(
            self.fleet
                .iter()
                .filter(|_| self.driving)
                .flat_map(|f| &f.actors),
        )
    }
    pub(crate) fn resident_mesh(&self) -> (u32, u64) {
        self.actors().fold((0, 0), |(tri, bytes), actor| {
            (
                tri + actor.count / 3 * actor.active as u32,
                bytes + actor.vertex.size() + actor.index.size(),
            )
        })
    }
    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>, lit: bool) {
        let p = if lit { &self.lit } else { &self.sun };
        for actor in self.actors() {
            pass.set_pipeline(&p.pipeline);
            pass.set_bind_group(0, &p.bindings, &[]);
            pass.set_vertex_buffer(0, actor.vertex.slice(..));
            pass.set_index_buffer(actor.index.slice(..), IndexFormat::Uint32);
            for instance in &actor.instances[..actor.active] {
                pass.set_bind_group(1, if lit { &instance.lit } else { &instance.sun }, &[]);
                pass.draw_indexed(0..actor.count, 0, 0..1);
            }
        }
    }
}
