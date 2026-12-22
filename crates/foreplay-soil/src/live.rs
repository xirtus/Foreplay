// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Draws a [`Floor`] frame by frame, on the caller's device. Tessera scatter culls the pieces and
//! picks their detail on the graphics card; the light is the still renderer's, spread over time:
//! the sun's shadow map is kept until something moves, a ring of 16 sky depth maps gets one new
//! direction a frame, and frames are blended into one another as the camera moves.
//!
//! Give the pieces as [`LiveFloor::set_floor`] (what lies still) and [`LiveFloor::set_loose`]
//! (what is held, falls or stands clear of the ground), and the floor remembers its own sky light:
//! baked when it changes, only around the change if you say where, and read back with no depth
//! map for it. The sky depth maps then draw the loose pieces alone.
use crate::clock::{self, Clock};
use crate::pieces::{DEPTH, Frame, M4, RANGE, SkyDir, clear_depth, frame, mul, ortho, sky_dir};
use crate::render::{Failure, Shot};
use crate::shapes::{Kind, Mesh};
use crate::{Floor, Piece, Shapes};
use bytemuck::{Pod, Zeroable};
use foreplay_tessera_scatter::{
    ScatterCamera, ScatterInstance, ScatterLight, ScatterLod, ScatterOptions, ScatterOutput,
    ScatterPrototype, ScatterRenderer,
};

const SUN_MAP: u32 = 4096;
const SKY_MAP: u32 = 1024;
const SKIES: u32 = 16;
/// Most frames blended while the camera stands still.
const BLEND: f32 = 96.0;
/// The maps from above, and the cells of the light memory: a side, and bytes in each (3 heights
/// of 16 directions).
const ABOVE_MAP: u32 = 2048;
const CELLS: u32 = 512;
const CELL_BYTES: u64 = 48;
/// How far off a thing still shades (m); REACH in light_memory.wgsl.
const REACH: f32 = 0.45;
const SUN_VIEW: u32 = 1;
const SKY_VIEW: u32 = 2;
const LIT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const PICTURE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const GBUFFER: [wgpu::TextureFormat; 3] = [
    wgpu::TextureFormat::Rgba16Float,
    wgpu::TextureFormat::Rgba16Float,
    wgpu::TextureFormat::Rgba8Unorm,
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Live {
    before: M4,
    jitter: [f32; 4],
    sky: [SkyDir; SKIES as usize],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct MemoryPlace {
    clip: M4,
    map: [f32; 4],
    place: [f32; 4],
}

/// The floor's memory of its sky light (shaders/light_memory.wgsl).
#[derive(Debug)]
struct Memory {
    remember: wgpu::ComputePipeline,
    cells: wgpu::Buffer,
    place: wgpu::Buffer,
    top: wgpu::TextureView,
    ground: wgpu::TextureView,
    bake: wgpu::BindGroup,
    read: wgpu::BindGroup,
    /// In use, and the cells to bake before the next frame: first (x, y), then how many.
    on: bool,
    due: Option<[u32; 4]>,
}

/// Textures of one picture size.
#[derive(Debug)]
struct Screen {
    size: (u32, u32),
    gbuffer: [wgpu::TextureView; 3],
    depth: wgpu::TextureView,
    picture: wgpu::Texture,
    lit: wgpu::BindGroup,
    /// Reads history 0 and writes 1, then the other way round.
    resolve: [wgpu::BindGroup; 2],
}

/// How a picture goes with those drawn before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Blend {
    /// It follows them: what is still in sight is blended in, wherever the camera went.
    #[default]
    Follow,
    /// A new scene: nothing of them shows.
    Cut,
    /// It is averaged with them as it stands, for film: several moments of one frame.
    Add,
}

/// A forest floor that can be drawn every frame.
#[derive(Debug)]
pub struct LiveFloor {
    scatter: ScatterRenderer,
    /// Draws part of the pieces into light maps: the floor from above, or the loose ones.
    aside: ScatterRenderer,
    memory: Memory,
    lying: Vec<Piece>,
    loose: Vec<Piece>,
    /// The shapes, then the ground, then whatever moves.
    protos: Vec<ScatterPrototype>,
    ground: u32,
    mid: [f32; 3],
    half: f32,
    lit: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    frame_buf: wgpu::Buffer,
    live_buf: wgpu::Buffer,
    eye_group: wgpu::BindGroup,
    groups: [wgpu::BindGroup; 3],
    sun_map: wgpu::TextureView,
    sun_whole: wgpu::Texture,
    /// The sun's map of what lies still; moving pieces are drawn over a copy of it.
    sun_rest: wgpu::Texture,
    rest_due: bool,
    sky_maps: wgpu::TextureView,
    sky_layers: Vec<wgpu::TextureView>,
    skies: [SkyDir; SKIES as usize],
    screen: Option<Screen>,
    /// Last frame's camera (unjittered) and sun.
    before: Option<(M4, [f32; 3])>,
    count: u32,
    stale: bool,
    blend: Blend,
    clock: Option<Clock>,
    /// Sky directions to renew before the ring is right again, and how many a change renews.
    sky_due: u32,
    sky_turn: u32,
    renew: u32,
}

/// How the pieces' material plugs into Tessera scatter.
const MATERIAL: &str = r"
// the head of piece_light's Frame: two matrices, then the eye
@group(3) @binding(0) var<uniform> soil_frame: array<vec4f, 9>;
alias GBufferOut = GOut;
fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
    // piece_look turns thin pieces to the eye itself and has to see which side is up
    let up = select(-n, n, s.front_facing || protos[s.proto].flags == 0u);
    let b = Bit(s.world_pos, up, s.uv, s.aux, s.local_pos * s.scale, vec2f(s.a, s.sat),
        vec2u(s.material, s.seed), s.scale);
    return piece_look(b, soil_frame[8].xyz);
}
";

fn prototype(kind: Kind, two_sided: bool, lods: &[Mesh]) -> ScatterPrototype {
    // smallest size on screen (pixels across) for each level of detail
    let steps: [f32; 4] = match kind {
        Kind::Ground => [0.0; 4],
        Kind::Moss => [170.0, 84.0, 2.0, 1.0],
        Kind::Clod => [140.0, 48.0, 16.0, 2.0],
        Kind::Stone => [420.0, 150.0, 40.0, 2.0],
        _ => [140.0, 48.0, 2.0, 1.0],
    };
    let last = lods.len() - 1;
    let lods = lods
        .iter()
        .enumerate()
        .map(|(i, m)| ScatterLod {
            vertices: bytemuck::cast_slice(&m.v).to_vec(),
            indices: m.i.clone(),
            min_px: if i == last { steps[3] } else { steps[i] },
        })
        .collect();
    ScatterPrototype {
        lods,
        material: kind as u32,
        two_sided,
    }
}

fn texture(
    dev: &wgpu::Device,
    label: &str,
    (width, height, layers): (u32, u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    dev.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn group(
    dev: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = entries
        .iter()
        .map(|(binding, r)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: r.clone(),
        })
        .collect();
    dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("live soil"),
        layout,
        entries: &entries,
    })
}

impl LiveFloor {
    /// Limits a device needs for a floor of `pieces` pieces, on top of the defaults.
    pub fn limits(pieces: usize) -> wgpu::Limits {
        let bytes = (pieces as u64 * 64).max(128 << 20);
        wgpu::Limits {
            max_storage_buffer_binding_size: bytes,
            max_buffer_size: bytes.max(256 << 20),
            ..Default::default()
        }
    }

    pub fn new(dev: &wgpu::Device, floor: &Floor, shapes: &Shapes) -> Result<LiveFloor, Failure> {
        let mut protos: Vec<ScatterPrototype> = shapes
            .all
            .iter()
            .map(|p| prototype(p.kind, p.two_sided, &p.lods))
            .collect();
        let ground = protos.len() as u32;
        protos.push(prototype(
            Kind::Ground,
            false,
            std::slice::from_ref(&floor.ground),
        ));
        let eye_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soil eye"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let material = format!("{}\n{MATERIAL}", crate::PIECE_LOOK_WGSL);
        let scatter = || {
            ScatterRenderer::with_options(
                dev,
                &protos,
                &material,
                &ScatterOptions {
                    output: ScatterOutput::GBuffer(&GBUFFER),
                    depth_format: DEPTH,
                    depth_view_format: DEPTH,
                    depth_views: 2,
                    extra_layout: Some(&eye_layout),
                },
            )
            .map_err(|e| Failure(e.to_string()))
        };
        let (scatter, aside) = (scatter()?, scatter()?);

        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("live soil"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    foreplay_wetness::WET_LOOK_WGSL,
                    crate::PIECE_LOOK_WGSL,
                    crate::PIECE_LIGHT_WGSL,
                    crate::LIGHT_MEMORY_WGSL,
                    crate::LIVE_WGSL,
                ]
                .join("\n")
                .into(),
            ),
        });
        let compute = |entry: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (lit, resolve) = (compute("lit"), compute("resolve"));
        let uniform = |label: &str, size: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame_buf = uniform("soil frame", size_of::<Frame>());
        let live_buf = uniform("soil live", size_of::<Live>());
        let eye_group = group(dev, &eye_layout, &[(0, frame_buf.as_entire_binding())]);
        let groups = [
            group(
                dev,
                &lit.get_bind_group_layout(0),
                &[(0, frame_buf.as_entire_binding())],
            ),
            group(
                dev,
                &resolve.get_bind_group_layout(0),
                &[(0, frame_buf.as_entire_binding())],
            ),
            group(
                dev,
                &resolve.get_bind_group_layout(1),
                &[(0, live_buf.as_entire_binding())],
            ),
        ];
        let att = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let sun = |usage| texture(dev, "sun map", (SUN_MAP, SUN_MAP, 1), DEPTH, att | usage);
        let sun_whole = sun(wgpu::TextureUsages::COPY_DST);
        let sun_rest = sun(wgpu::TextureUsages::COPY_SRC);
        let sun_map = sun_whole.create_view(&Default::default());
        let sky = texture(dev, "sky maps", (SKY_MAP, SKY_MAP, SKIES), DEPTH, att);
        let sky_layers = (0..SKIES)
            .map(|i| {
                sky.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let above = |label| {
            texture(dev, label, (ABOVE_MAP, ABOVE_MAP, 1), DEPTH, att)
                .create_view(&Default::default())
        };
        let (top, bare) = (above("floor from above"), above("ground from above"));
        let place = uniform("light memory place", size_of::<MemoryPlace>());
        let cells = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light memory"),
            size: u64::from(CELLS * CELLS) * CELL_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let remember = compute("remember");
        let memory_group = |pipe: &wgpu::ComputePipeline| {
            group(
                dev,
                &pipe.get_bind_group_layout(3),
                &[
                    (0, place.as_entire_binding()),
                    (1, cells.as_entire_binding()),
                    (2, wgpu::BindingResource::TextureView(&top)),
                    (3, wgpu::BindingResource::TextureView(&bare)),
                ],
            )
        };
        let (bake, read) = (memory_group(&remember), memory_group(&lit));
        let memory = Memory {
            remember,
            cells,
            place,
            top,
            ground: bare,
            bake,
            read,
            on: false,
            due: None,
        };
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for q in &floor.ground.v {
            for a in 0..3 {
                lo[a] = lo[a].min(q.pos[a]);
                hi[a] = hi[a].max(q.pos[a]);
            }
        }
        let mut live = LiveFloor {
            scatter,
            aside,
            memory,
            lying: Vec::new(),
            loose: Vec::new(),
            protos: Vec::new(),
            ground,
            mid: std::array::from_fn(|a| (lo[a] + hi[a]) * 0.5),
            half: (hi[0] - lo[0]).max(hi[2] - lo[2]) * 0.5 * 1.12,
            lit,
            resolve,
            frame_buf,
            live_buf,
            eye_group,
            groups,
            sun_map,
            sun_whole,
            sun_rest,
            rest_due: true,
            sky_maps: sky.create_view(&Default::default()),
            sky_layers,
            skies: [SkyDir::zeroed(); SKIES as usize],
            screen: None,
            before: None,
            count: 0,
            stale: true,
            blend: Blend::Cut,
            clock: None,
            sky_due: SKIES,
            sky_turn: 0,
            renew: 1,
        };
        live.protos = protos;
        live.set_pieces(dev, &floor.pieces)?;
        Ok(live)
    }

    /// Replace the pieces (something was dug, dropped or pulled apart); the ground mesh stays.
    /// Every piece goes into the sky depth maps, and the light memory is not used.
    pub fn set_pieces(&mut self, dev: &wgpu::Device, pieces: &[Piece]) -> Result<(), Failure> {
        self.memory.on = false;
        self.stale = true;
        self.sky_due = SKIES;
        let all = self.instances(true, &[pieces]);
        set(&mut self.scatter, dev, &all)
    }

    /// Sky directions renewed when loose pieces move: 1 is quickest and lets their soft shadow
    /// trail over 16 frames, 16 keeps it exact.
    pub fn renew_sky(&mut self, directions: u32) {
        self.renew = directions.clamp(1, SKIES);
    }

    /// Replace the ground mesh (the floor was dug) and the meshes that move or bend: hands,
    /// tools. Place mover `i` with a loose piece whose `proto` is [`Self::mover`]`(i)`. Call
    /// [`Self::set_floor`] or [`Self::set_loose`] after it.
    pub fn reshape(
        &mut self,
        dev: &wgpu::Device,
        ground: Option<&Mesh>,
        movers: &[(Kind, &Mesh)],
    ) -> Result<(), Failure> {
        let at = self.ground as usize;
        if let Some(g) = ground {
            self.protos[at] = prototype(Kind::Ground, false, std::slice::from_ref(g));
        }
        self.protos.truncate(at + 1);
        for (kind, m) in movers {
            let mut p = prototype(*kind, false, std::slice::from_ref(*m));
            p.lods[0].min_px = 0.0;
            self.protos.push(p);
        }
        for s in [&mut self.scatter, &mut self.aside] {
            s.set_prototypes(dev, &self.protos)
                .map_err(|e| Failure(e.to_string()))?;
        }
        Ok(())
    }

    /// Prototype number of mover `i` of the last [`Self::reshape`].
    pub fn mover(&self, i: usize) -> u32 {
        self.ground + 1 + i as u32
    }

    /// The pieces that lie still. Their sky light is baked before the next frame: all of it, or
    /// only `around` a change at (x, z) of radius r, when nothing further off moved.
    pub fn set_floor(
        &mut self,
        dev: &wgpu::Device,
        pieces: &[Piece],
        around: Option<(f32, f32, f32)>,
    ) -> Result<(), Failure> {
        let all = [0, 0, CELLS, CELLS];
        let part = match around {
            Some(a) if self.memory.on => self.cells_near(a),
            _ => all,
        };
        self.memory.due = Some(match self.memory.due {
            None => part,
            // two changes in one frame: the box around both
            Some(d) => {
                let (x, y) = (d[0].min(part[0]), d[1].min(part[1]));
                let (r, b) = (
                    (d[0] + d[2]).max(part[0] + part[2]),
                    (d[1] + d[3]).max(part[1] + part[3]),
                );
                [x, y, r - x, b - y]
            }
        });
        self.lying = pieces.to_vec();
        self.rest_due = true;
        self.show(dev)
    }

    /// The pieces that are held, fall, or stand clear of the ground: they shade through the sky
    /// depth maps, the only pieces drawn there.
    pub fn set_loose(&mut self, dev: &wgpu::Device, pieces: &[Piece]) -> Result<(), Failure> {
        self.loose = pieces.to_vec();
        if !self.memory.on && self.memory.due.is_none() {
            self.memory.due = Some([0, 0, CELLS, CELLS]);
        }
        self.show(dev)
    }

    fn show(&mut self, dev: &wgpu::Device) -> Result<(), Failure> {
        if !self.memory.on {
            self.memory.on = true;
            self.sky_due = SKIES;
        }
        self.stale = true;
        let loose = self.instances(false, &[&self.loose]);
        set(&mut self.aside, dev, &loose)?;
        let all = self.instances(true, &[&self.lying, &self.loose]);
        set(&mut self.scatter, dev, &all)
    }

    fn instances(&self, ground: bool, pieces: &[&[Piece]]) -> Vec<ScatterInstance> {
        let mut all = Vec::with_capacity(pieces.iter().map(|p| p.len()).sum::<usize>() + 1);
        if ground {
            all.push(ScatterInstance {
                m: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                proto: self.ground,
                ..Default::default()
            });
        }
        for p in pieces {
            all.extend_from_slice(bytemuck::cast_slice(p));
        }
        all
    }

    /// Cells whose memory a change at (x, z) of radius r can touch: first (x, y), how many.
    fn cells_near(&self, (x, z, r): (f32, f32, f32)) -> [u32; 4] {
        let cell = 2.0 * self.half / CELLS as f32;
        let far = r + REACH;
        // the map from above runs against world x and z (`ortho` looking down)
        let span = |c: f32| {
            let first = ((self.half + c - far) / cell - 1.0)
                .floor()
                .clamp(0.0, CELLS as f32);
            let end = ((self.half + c + far) / cell + 1.0)
                .ceil()
                .clamp(0.0, CELLS as f32);
            (first as u32, (end - first) as u32)
        };
        let (a, w) = span(self.mid[0] - x);
        let (b, h) = span(self.mid[2] - z);
        [a, b, w, h]
    }

    /// Bake what is due: the floor and the bare ground seen from above, then the cells.
    fn remember(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), Failure> {
        let part = self.memory.due.take();
        let clip = ortho(self.mid, [0.0, 1.0, 0.0], self.half, (0.0, 0.0));
        let at = part.unwrap_or_default();
        let place = MemoryPlace {
            clip,
            map: [
                ABOVE_MAP as f32,
                2.0 * self.half / ABOVE_MAP as f32,
                CELLS as f32,
                RANGE,
            ],
            place: [
                self.mid[1] + RANGE * 0.5,
                f32::from(u8::from(self.memory.on)),
                at[0] as f32,
                at[1] as f32,
            ],
        };
        queue.write_buffer(&self.memory.place, 0, bytemuck::bytes_of(&place));
        if !self.memory.on || part.is_none() {
            return Ok(());
        }
        // detail by the size on the map, wherever the eye is
        let from = ScatterCamera {
            view_proj: clip,
            position: [self.mid[0], self.mid[1] + RANGE * 0.5, self.mid[2]],
            proj_scale: ABOVE_MAP as f32 / (2.0 * self.half) * RANGE * 0.5,
        };
        for bare in [true, false] {
            let lying: &[Piece] = if bare { &[] } else { &self.lying };
            let seen = self.instances(true, &[lying]);
            set(&mut self.aside, dev, &seen)?;
            let map = if bare {
                &self.memory.ground
            } else {
                &self.memory.top
            };
            let mut enc = dev.create_command_encoder(&Default::default());
            light_map(
                &self.aside,
                queue,
                &mut enc,
                SKY_VIEW,
                &from,
                1.0,
                map,
                false,
                None,
            );
            queue.submit([enc.finish()]);
        }
        let loose = self.instances(false, &[&self.loose]);
        set(&mut self.aside, dev, &loose)?;
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.memory.remember);
            pass.set_bind_group(3, &self.memory.bake, &[]);
            pass.dispatch_workgroups(at[2].div_ceil(8), at[3].div_ceil(8), 1);
        }
        queue.submit([enc.finish()]);
        Ok(())
    }

    /// The baked cells, for tools and tests: 3 heights of 16 bytes each, row by row.
    pub fn memory(&self) -> &wgpu::Buffer {
        &self.memory.cells
    }

    fn screen(&self, dev: &wgpu::Device, size: (u32, u32)) -> Screen {
        let att = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let store = wgpu::TextureUsages::STORAGE_BINDING;
        let full = (size.0, size.1, 1);
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let gbuffer = GBUFFER.map(|f| view(&texture(dev, "g-buffer", full, f, att)));
        let depth = view(&texture(dev, "depth", full, DEPTH, att));
        let lit = view(&texture(dev, "lit", full, LIT, store));
        let past = [0, 1].map(|_| view(&texture(dev, "history", full, LIT, store)));
        let picture = texture(
            dev,
            "picture",
            full,
            PICTURE,
            store | wgpu::TextureUsages::COPY_SRC,
        );
        let shown = view(&picture);
        let t = wgpu::BindingResource::TextureView;
        let lit_group = group(
            dev,
            &self.lit.get_bind_group_layout(2),
            &[
                (0, t(&gbuffer[0])),
                (1, t(&gbuffer[1])),
                (2, t(&gbuffer[2])),
                (3, t(&depth)),
                (4, t(&self.sun_map)),
                (5, t(&self.sky_maps)),
                (6, t(&lit)),
            ],
        );
        let resolve = [0, 1].map(|i| {
            group(
                dev,
                &self.resolve.get_bind_group_layout(2),
                &[
                    (3, t(&depth)),
                    (7, t(&lit)),
                    (8, t(&past[i])),
                    (9, t(&past[1 - i])),
                    (10, t(&shown)),
                ],
            )
        });
        Screen {
            size,
            gbuffer,
            depth,
            picture,
            lit: lit_group,
            resolve,
        }
    }

    /// Draw one frame of `shot` (its `samples` are ignored) and submit it. The picture is
    /// RGBA8, already toned for a screen.
    ///
    /// # Panics
    /// If Tessera scatter refuses pieces it took before.
    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, shot: &Shot) -> &wgpu::Texture {
        if self.count == 0 {
            self.clock = Clock::new(dev, queue);
        }
        let size = (shot.width.max(1), shot.height.max(1));
        if self.screen.as_ref().is_none_or(|s| s.size != size) {
            self.screen = Some(self.screen(dev, size));
            self.before = None;
        }
        let shot = Shot {
            samples: 1,
            ..*shot
        };
        let mut f = frame(&shot, size, self.mid, self.half, SKIES, SUN_MAP);
        let clip = f.clip;
        let sun = [f.sun[0], f.sun[1], f.sun[2]];
        let moved_sun = self.before.is_none_or(|(_, s)| s != sun);
        let still = !self.stale && !moved_sun && self.before.is_some_and(|(c, _)| c == clip);
        // a different spot in the pixel each frame (Halton 2, 3)
        let j = [(2, size.0), (3, size.1)]
            .map(|(base, n)| (halton(self.count % 64 + 1, base) - 0.5) * 2.0 / n as f32);
        let shift = |s: f32| {
            let mut m = [[0.0; 4]; 4];
            for (i, c) in m.iter_mut().enumerate() {
                c[i] = 1.0;
            }
            m[3][0] = j[0] * s;
            m[3][1] = j[1] * s;
            m
        };
        f.clip = mul(&shift(1.0), &f.clip);
        f.back = mul(&f.back, &shift(-1.0));
        let eye = ScatterCamera {
            view_proj: f.clip,
            position: shot.eye,
            proj_scale: size.1 as f32 / (2.0 * (shot.fov.to_radians() * 0.5).tan()),
        };

        if self.stale {
            self.remember(dev, queue)
                .expect("pieces already taken once");
        }
        // light maps: the sun's when something changed, one new sky direction a frame. Their
        // detail goes by their own texels, wherever the eye is.
        let map_camera = |clip: M4, dir: [f32; 3], side: u32| {
            let far = 1000.0;
            ScatterCamera {
                view_proj: clip,
                position: std::array::from_fn(|a| self.mid[a] + dir[a] * far),
                proj_scale: far * side as f32 / (2.0 * self.half),
            }
        };
        let renew = if self.stale { self.renew } else { 1 };
        for _ in 0..renew.max(self.sky_due) {
            let turn = self.sky_turn;
            self.sky_turn = turn.wrapping_add(1);
            let i = turn % SKIES;
            let within = (turn as f32 * 0.618_034).fract() - 0.5;
            let dir = sky_dir((i as f32 + within).max(-0.4), SKIES as f32, turn as f32);
            let clip = ortho(self.mid, dir, self.half, (0.0, 0.0));
            self.skies[i as usize] = SkyDir {
                clip,
                dir: [dir[0], dir[1], dir[2], 2.0 * self.half / SKY_MAP as f32],
                map: [SKY_MAP as f32, RANGE, 0.0, 0.0],
            };
            let mut enc = dev.create_command_encoder(&Default::default());
            light_map(
                if self.memory.on {
                    &self.aside
                } else {
                    &self.scatter
                },
                queue,
                &mut enc,
                SKY_VIEW,
                &map_camera(clip, dir, SKY_MAP),
                1.0,
                &self.sky_layers[i as usize],
                false,
                self.clock.as_ref().and_then(|c| c.render(clock::SKY)),
            );
            queue.submit([enc.finish()]);
        }
        self.sky_due = 0;
        let mut enc = dev.create_command_encoder(&Default::default());
        if self.stale || moved_sun {
            let from = map_camera(f.sun_clip, sun, SUN_MAP);
            if self.memory.on {
                // what lies still is drawn once and kept; what moves goes over a copy of it
                if self.rest_due || moved_sun {
                    let took = "pieces it took before";
                    let rest = self.instances(true, &[&self.lying]);
                    set(&mut self.scatter, dev, &rest).expect(took);
                    let map = self.sun_rest.create_view(&Default::default());
                    light_map(
                        &self.scatter,
                        queue,
                        &mut enc,
                        SUN_VIEW,
                        &from,
                        1.0,
                        &map,
                        false,
                        self.clock.as_ref().and_then(|c| c.render(clock::SUN)),
                    );
                    queue.submit([enc.finish()]);
                    enc = dev.create_command_encoder(&Default::default());
                    let all = self.instances(true, &[&self.lying, &self.loose]);
                    set(&mut self.scatter, dev, &all).expect(took);
                    self.rest_due = false;
                }
                enc.copy_texture_to_texture(
                    self.sun_rest.as_image_copy(),
                    self.sun_whole.as_image_copy(),
                    self.sun_whole.size(),
                );
            }
            let (pieces, over) = if self.memory.on {
                (&self.aside, true)
            } else {
                (&self.scatter, false)
            };
            light_map(
                pieces,
                queue,
                &mut enc,
                SUN_VIEW,
                &from,
                1.0,
                &self.sun_map,
                over,
                self.clock.as_ref().and_then(|c| c.render(clock::SUN)),
            );
        }

        let live = Live {
            before: self.before.map_or(clip, |(c, _)| c),
            jitter: [
                j[0],
                j[1],
                match self.blend {
                    Blend::Cut => 2.0,
                    Blend::Add => 1.0,
                    Blend::Follow => f32::from(u8::from(still)),
                },
                BLEND,
            ],
            sky: self.skies,
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&f));
        queue.write_buffer(&self.live_buf, 0, bytemuck::bytes_of(&live));
        self.scatter
            .encode_cull(queue, &mut enc, &eye, &ScatterLight::default());
        let Some(screen) = &self.screen else {
            unreachable!("made above")
        };
        {
            let colour = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let g = &screen.gbuffer;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("soil surface"),
                timestamp_writes: self.clock.as_ref().and_then(|c| c.render(clock::SHAPES)),
                color_attachments: &[colour(&g[0]), colour(&g[1]), colour(&g[2])],
                depth_stencil_attachment: Some(clear_depth(&screen.depth)),
                ..Default::default()
            });
            pass.set_bind_group(3, &self.eye_group, &[]);
            self.scatter.draw(&mut pass);
        }
        {
            let live = group(
                dev,
                &self.lit.get_bind_group_layout(1),
                &[(0, self.live_buf.as_entire_binding())],
            );
            let step = |enc: &mut wgpu::CommandEncoder, step| {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(clock::STEPS[step]),
                    timestamp_writes: self.clock.as_ref().and_then(|c| c.compute(step)),
                })
                .forget_lifetime()
            };
            let (x, y) = (size.0.div_ceil(8), size.1.div_ceil(8));
            let mut pass = step(&mut enc, clock::LIGHT);
            pass.set_pipeline(&self.lit);
            pass.set_bind_group(0, &self.groups[0], &[]);
            pass.set_bind_group(1, &live, &[]);
            pass.set_bind_group(2, &screen.lit, &[]);
            pass.set_bind_group(3, &self.memory.read, &[]);
            pass.dispatch_workgroups(x, y, 1);
            drop(pass);
            let mut pass = step(&mut enc, clock::BLENDING);
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &self.groups[1], &[]);
            pass.set_bind_group(1, &self.groups[2], &[]);
            pass.set_bind_group(2, &screen.resolve[(self.count % 2) as usize], &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        let asked = self.clock.as_mut().and_then(|c| c.finish(&mut enc));
        queue.submit([enc.finish()]);
        if let Some(c) = &mut self.clock {
            c.collect(dev, asked);
        }
        self.before = Some((clip, sun));
        self.count = self.count.wrapping_add(1);
        self.stale = false;
        self.blend = Blend::Follow;
        &screen.picture
    }

    /// How the next picture goes with those before it; after it, [`Blend::Follow`] again.
    pub fn blend(&mut self, how: Blend) {
        self.blend = how;
    }

    /// The picture [`Self::draw`] made last, once there is one.
    pub fn picture(&self) -> Option<&wgpu::Texture> {
        self.screen.as_ref().map(|s| &s.picture)
    }

    /// What to ask a device for so that [`Self::times`] has something to say.
    pub fn features(adapter: &wgpu::Adapter) -> wgpu::Features {
        adapter.features() & wgpu::Features::TIMESTAMP_QUERY
    }

    /// Mean milliseconds a frame the graphics card spent on each step ([`clock::STEPS`]) since
    /// the last call, and over how many frames; None if it gave no sound numbers.
    pub fn times(&mut self) -> Option<([f32; clock::STEPS.len()], u32)> {
        self.clock.as_mut()?.ms()
    }

    /// Pieces and triangles drawn last frame: seen, moving in the sun's map, in one sky map. Waits
    /// for the graphics card; for tools.
    pub fn drawn(
        &self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        shapes: &Shapes,
    ) -> [(u64, u64); 3] {
        [0, SUN_VIEW, SKY_VIEW].map(|view| {
            let mut sum = (0, 0);
            let from = if view != 0 && self.memory.on {
                &self.aside
            } else {
                &self.scatter
            };
            let counts = from.read_view_lod_counts(dev, queue, view);
            for (p, lods) in shapes.all.iter().zip(&counts) {
                for (m, &n) in p.lods.iter().zip(lods) {
                    sum.0 += u64::from(n);
                    sum.1 += u64::from(n) * m.triangles() as u64;
                }
            }
            sum
        })
    }
}

fn set(
    to: &mut ScatterRenderer,
    dev: &wgpu::Device,
    pieces: &[ScatterInstance],
) -> Result<(), Failure> {
    to.set_instances(dev, pieces)
        .map_err(|e| Failure(e.to_string()))
}

#[allow(clippy::too_many_arguments)]
fn light_map(
    scatter: &ScatterRenderer,
    queue: &wgpu::Queue,
    enc: &mut wgpu::CommandEncoder,
    view: u32,
    from: &ScatterCamera,
    coarser: f32,
    map: &wgpu::TextureView,
    // draw over what the map holds
    over: bool,
    stamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
) {
    scatter.encode_cull_view(queue, enc, view, from, coarser);
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("soil light map"),
        timestamp_writes: stamps,
        depth_stencil_attachment: Some(if over {
            wgpu::RenderPassDepthStencilAttachment {
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                ..clear_depth(map)
            }
        } else {
            clear_depth(map)
        }),
        ..Default::default()
    });
    scatter.draw_depth(&mut pass, view);
}

fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}
