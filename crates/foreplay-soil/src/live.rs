// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Draws a [`Floor`] frame by frame, on the caller's device. Tessera scatter culls the pieces and
//! picks their detail on the graphics card; the light is the still renderer's, spread over time:
//! the sun's shadow map is kept until something moves, a ring of 16 sky depth maps gets one new
//! direction a frame, and frames are blended into one another as the camera moves.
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

/// A forest floor that can be drawn every frame.
#[derive(Debug)]
pub struct LiveFloor {
    scatter: ScatterRenderer,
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
    sky_maps: wgpu::TextureView,
    sky_layers: Vec<wgpu::TextureView>,
    skies: [SkyDir; SKIES as usize],
    screen: Option<Screen>,
    /// Last frame's camera (unjittered) and sun.
    before: Option<(M4, [f32; 3])>,
    count: u32,
    stale: bool,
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
        Kind::Moss => [120.0, 44.0, 2.0, 1.0],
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
        let scatter = ScatterRenderer::with_options(
            dev,
            &protos,
            &format!("{}\n{MATERIAL}", crate::PIECE_LOOK_WGSL),
            &ScatterOptions {
                output: ScatterOutput::GBuffer(&GBUFFER),
                depth_format: DEPTH,
                depth_view_format: DEPTH,
                depth_views: 2,
                extra_layout: Some(&eye_layout),
            },
        )
        .map_err(|e| Failure(e.to_string()))?;

        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("live soil"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    foreplay_wetness::WET_LOOK_WGSL,
                    crate::PIECE_LOOK_WGSL,
                    crate::PIECE_LIGHT_WGSL,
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
        let sun_map = texture(dev, "sun map", (SUN_MAP, SUN_MAP, 1), DEPTH, att)
            .create_view(&Default::default());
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
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for q in &floor.ground.v {
            for a in 0..3 {
                lo[a] = lo[a].min(q.pos[a]);
                hi[a] = hi[a].max(q.pos[a]);
            }
        }
        let mut live = LiveFloor {
            scatter,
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
            sky_maps: sky.create_view(&Default::default()),
            sky_layers,
            skies: [SkyDir::zeroed(); SKIES as usize],
            screen: None,
            before: None,
            count: 0,
            stale: true,
        };
        live.set_pieces(dev, &floor.pieces)?;
        Ok(live)
    }

    /// Replace the pieces (something was dug, dropped or pulled apart); the ground mesh stays.
    pub fn set_pieces(&mut self, dev: &wgpu::Device, pieces: &[Piece]) -> Result<(), Failure> {
        let mut all: Vec<ScatterInstance> = Vec::with_capacity(pieces.len() + 1);
        all.push(ScatterInstance {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            proto: self.ground,
            ..Default::default()
        });
        all.extend_from_slice(bytemuck::cast_slice(pieces));
        self.scatter
            .set_instances(dev, &all)
            .map_err(|e| Failure(e.to_string()))?;
        self.stale = true;
        Ok(())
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
    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, shot: &Shot) -> &wgpu::Texture {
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

        // light maps: the sun's when something changed, one new sky direction a frame
        let fresh = self.stale || self.count == 0;
        for i in if fresh {
            0..SKIES
        } else {
            self.count % SKIES..self.count % SKIES + 1
        } {
            let turn = (self.count + i) as f32;
            let within = (turn * 0.618_034).fract() - 0.5;
            let dir = sky_dir((i as f32 + within).max(-0.4), SKIES as f32, turn);
            let clip = ortho(self.mid, dir, self.half, (0.0, 0.0));
            self.skies[i as usize] = SkyDir {
                clip,
                dir: [dir[0], dir[1], dir[2], 2.0 * self.half / SKY_MAP as f32],
                map: [SKY_MAP as f32, RANGE, 0.0, 0.0],
            };
            let mut enc = dev.create_command_encoder(&Default::default());
            let from = ScatterCamera {
                view_proj: clip,
                ..eye
            };
            self.light_map(
                queue,
                &mut enc,
                SKY_VIEW,
                &from,
                2.0,
                &self.sky_layers[i as usize],
            );
            queue.submit([enc.finish()]);
        }
        let mut enc = dev.create_command_encoder(&Default::default());
        if fresh || moved_sun || !still {
            let from = ScatterCamera {
                view_proj: f.sun_clip,
                ..eye
            };
            self.light_map(queue, &mut enc, SUN_VIEW, &from, 0.5, &self.sun_map);
        }

        let live = Live {
            before: self.before.map_or(clip, |(c, _)| c),
            jitter: [j[0], j[1], f32::from(u8::from(still)), BLEND],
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
            let mut pass = enc.begin_compute_pass(&Default::default());
            let (x, y) = (size.0.div_ceil(8), size.1.div_ceil(8));
            pass.set_pipeline(&self.lit);
            pass.set_bind_group(0, &self.groups[0], &[]);
            pass.set_bind_group(1, &live, &[]);
            pass.set_bind_group(2, &screen.lit, &[]);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(&self.resolve);
            pass.set_bind_group(0, &self.groups[1], &[]);
            pass.set_bind_group(1, &self.groups[2], &[]);
            pass.set_bind_group(2, &screen.resolve[(self.count % 2) as usize], &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        queue.submit([enc.finish()]);
        self.before = Some((clip, sun));
        self.count = self.count.wrapping_add(1);
        self.stale = false;
        &screen.picture
    }

    fn light_map(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        view: u32,
        from: &ScatterCamera,
        coarser: f32,
        map: &wgpu::TextureView,
    ) {
        self.scatter
            .encode_cull_view(queue, enc, view, from, coarser);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("soil light map"),
            depth_stencil_attachment: Some(clear_depth(map)),
            ..Default::default()
        });
        self.scatter.draw_depth(&mut pass, view);
    }

    /// Pieces and triangles drawn last frame: seen, in the sun's map, in one sky map. Waits
    /// for the graphics card; for tools.
    pub fn drawn(
        &self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        shapes: &Shapes,
    ) -> [(u64, u64); 3] {
        [0, SUN_VIEW, SKY_VIEW].map(|view| {
            let mut sum = (0, 0);
            let counts = self.scatter.read_view_lod_counts(dev, queue, view);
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

fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}
