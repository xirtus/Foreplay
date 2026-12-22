// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Draws a [`Floor`] as real geometry with wgpu, headless: every moss leaf, leaf edge and clod
//! has its own outline and casts its own shadow. Sky light is gathered from many directions, one
//! depth map each, so a still picture takes seconds on a slow card; a game would spread those
//! over frames.
use crate::render::{Failure, Shot, cross, norm, read_back};
use crate::shapes::{Kind, Mesh, Vertex};
use crate::{Floor, Piece, Shapes};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub(crate) type M4 = [[f32; 4]; 4];

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Frame {
    pub(crate) clip: M4,
    pub(crate) back: M4,
    pub(crate) eye: [f32; 4],
    pub(crate) sun: [f32; 4],
    pub(crate) sun_c: [f32; 4],
    pub(crate) sky_c: [f32; 4],
    pub(crate) size: [f32; 4],
    pub(crate) sun_clip: M4,
    pub(crate) sun_map: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct SkyDir {
    pub(crate) clip: M4,
    pub(crate) dir: [f32; 4],
    pub(crate) map: [f32; 4],
}

pub(crate) const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SUN_MAP: u32 = 8192;
const SKY_MAP: u32 = 2048;
/// Depth range of the light maps (m).
pub(crate) const RANGE: f32 = 12.0;

/// One mesh in the shared buffers.
#[derive(Clone, Copy, Debug)]
struct Slot {
    first: u32,
    count: u32,
    base: i32,
}
/// A run of instances of one mesh.
#[derive(Clone, Copy, Debug)]
struct Draw {
    slot: Slot,
    from: u32,
    to: u32,
}

/// Draws floors made of pieces.
#[derive(Debug)]
pub struct PieceRenderer {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::RenderPipeline,
    sun: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    gather: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    l_frame: wgpu::BindGroupLayout,
    l_sky: wgpu::BindGroupLayout,
}

/// A floor on the graphics card.
#[derive(Debug)]
pub struct Loaded {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    /// Slots of each prototype's levels of detail.
    slots: Vec<Vec<Slot>>,
    ground: Slot,
    pieces: Vec<Piece>,
    kinds: Vec<(Kind, f32)>,
    mid: [f32; 3],
    half: f32,
}
impl Loaded {
    /// Triangles if everything were drawn at its finest.
    pub fn triangles(&self) -> u64 {
        self.ground.count as u64 / 3
            + self
                .pieces
                .iter()
                .map(|p| self.slots[p.proto as usize][0].count as u64 / 3)
                .sum::<u64>()
    }
}

pub(crate) fn mul(a: &M4, b: &M4) -> M4 {
    let mut o = [[0.0; 4]; 4];
    for (c, oc) in o.iter_mut().enumerate() {
        for (r, v) in oc.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    o
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
/// World to view: x right, y up, looking down -z.
pub(crate) fn view(eye: [f32; 3], fwd: [f32; 3]) -> (M4, [f32; 3], [f32; 3]) {
    let up0 = if fwd[1].abs() > 0.999 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let r = norm(cross(fwd, up0));
    let u = cross(r, fwd);
    let m = [
        [r[0], u[0], -fwd[0], 0.0],
        [r[1], u[1], -fwd[1], 0.0],
        [r[2], u[2], -fwd[2], 0.0],
        [-dot(r, eye), -dot(u, eye), dot(fwd, eye), 1.0],
    ];
    (m, r, u)
}
/// Orthographic map of a square of half size `half` around `mid`, seen along `-dir`.
pub(crate) fn ortho(mid: [f32; 3], dir: [f32; 3], half: f32, shift: (f32, f32)) -> M4 {
    let eye = [
        mid[0] + dir[0] * RANGE * 0.5,
        mid[1] + dir[1] * RANGE * 0.5,
        mid[2] + dir[2] * RANGE * 0.5,
    ];
    let (v, _, _) = view(eye, [-dir[0], -dir[1], -dir[2]]);
    let s = 1.0 / half;
    let p = [
        [s, 0.0, 0.0, 0.0],
        [0.0, s, 0.0, 0.0],
        [0.0, 0.0, -1.0 / RANGE, 0.0],
        [shift.0, shift.1, 0.0, 1.0],
    ];
    mul(&p, &v)
}

/// Camera, sun and canopy of a shot drawn `w` by `h`, for a patch around `mid`.
pub(crate) fn frame(
    shot: &Shot,
    (w, h): (u32, u32),
    mid: [f32; 3],
    half: f32,
    sky: u32,
    sun_map: u32,
) -> Frame {
    let fwd = norm(std::array::from_fn(|a| shot.target[a] - shot.eye[a]));
    let (v, r, u) = view(shot.eye, fwd);
    let f = 1.0 / (shot.fov.to_radians() * 0.5).tan();
    let asp = w as f32 / h as f32;
    let near = 0.02;
    // endless far plane: depth = 1 - near / distance
    let proj = [
        [f / asp, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, -1.0, -1.0],
        [0.0, 0.0, -near, 0.0],
    ];
    let clip = mul(&proj, &v);
    // its inverse, by hand: clip (x, y, d, 1) -> view ray over w = near / (1 - d)
    let unproj = [
        [asp / f, 0.0, 0.0, 0.0],
        [0.0, 1.0 / f, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0 / near],
        [0.0, 0.0, -1.0, 1.0 / near],
    ];
    let cam = [
        [r[0], r[1], r[2], 0.0],
        [u[0], u[1], u[2], 0.0],
        [-fwd[0], -fwd[1], -fwd[2], 0.0],
        [shot.eye[0], shot.eye[1], shot.eye[2], 1.0],
    ];
    let sun = norm(shot.sun);
    Frame {
        clip,
        back: mul(&cam, &unproj),
        eye: [shot.eye[0], shot.eye[1], shot.eye[2], shot.exposure],
        sun: [sun[0], sun[1], sun[2], shot.sun_strength],
        sun_c: [
            shot.sun_colour[0],
            shot.sun_colour[1],
            shot.sun_colour[2],
            shot.canopy,
        ],
        sky_c: [
            shot.sky_colour[0],
            shot.sky_colour[1],
            shot.sky_colour[2],
            sky as f32,
        ],
        size: [w as f32, h as f32, shot.samples.max(1) as f32, shot.wet],
        sun_clip: ortho(mid, sun, half, (0.0, 0.0)),
        sun_map: [
            sun_map as f32,
            2.0 * half / sun_map as f32,
            RANGE,
            0.0004 * shot.wet,
        ],
    }
}

/// Direction `s` of an even spread of `n` over the sky, nothing below 3 degrees.
pub(crate) fn sky_dir(s: f32, n: f32, turn: f32) -> [f32; 3] {
    let y = 0.05 + 0.95 * (s + 0.5) / n;
    let a = turn * 2.399_963;
    let q = (1.0 - y * y).sqrt();
    [q * a.cos(), y, q * a.sin()]
}

impl PieceRenderer {
    pub fn new() -> Result<PieceRenderer, Failure> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| Failure(format!("no graphics adapter: {e}")))?;
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("soil pieces"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| Failure(format!("no device: {e}")))?;
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pieces"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}\n{}\n{}",
                    foreplay_wetness::WET_LOOK_WGSL,
                    crate::PIECE_LOOK_WGSL,
                    crate::PIECE_LIGHT_WGSL,
                    crate::PIECES_WGSL
                )
                .into(),
            ),
        });
        let uniform = |label: &str| {
            dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::all(),
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            })
        };
        let l_frame = uniform("frame");
        let l_sky = uniform("sky direction");
        let raster = |label: &str, vs: &str, colours: bool, sky: bool| {
            let groups: Vec<Option<&wgpu::BindGroupLayout>> = if sky {
                vec![Some(&l_frame), Some(&l_sky)]
            } else {
                vec![Some(&l_frame)]
            };
            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &groups,
                ..Default::default()
            });
            let targets: Vec<Option<wgpu::ColorTargetState>> = [
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Rgba8Unorm,
            ]
            .iter()
            .map(|&f| Some(f.into()))
            .collect();
            let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32];
            let inst = wgpu::vertex_attr_array![4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Uint32x2, 8 => Float32x2];
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: size_of::<Vertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &attrs,
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: size_of::<Piece>() as u64,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &inst,
                        }),
                    ],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: colours.then(|| wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let surface = raster("surface", "vs", true, false);
        let sun = raster("sun", "vs_sun", false, false);
        let sky = raster("sky", "vs_sky", false, true);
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
        let gather = compute("gather");
        let finish = compute("finish");
        Ok(PieceRenderer {
            dev,
            queue,
            surface,
            sun,
            sky,
            gather,
            finish,
            l_frame,
            l_sky,
        })
    }

    /// Put a floor on the card.
    pub fn load(&self, floor: &Floor, shapes: &Shapes) -> Loaded {
        let mut v: Vec<Vertex> = Vec::new();
        let mut i: Vec<u32> = Vec::new();
        let mut add = |m: &Mesh| {
            let s = Slot {
                first: i.len() as u32,
                count: m.i.len() as u32,
                base: v.len() as i32,
            };
            v.extend_from_slice(&m.v);
            i.extend_from_slice(&m.i);
            s
        };
        let slots = shapes
            .all
            .iter()
            .map(|p| p.lods.iter().map(&mut add).collect())
            .collect();
        let ground = add(&floor.ground);
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for q in &floor.ground.v {
            for a in 0..3 {
                lo[a] = lo[a].min(q.pos[a]);
                hi[a] = hi[a].max(q.pos[a]);
            }
        }
        let buf = |label: &str, data: &[u8], usage| {
            self.dev
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: data,
                    usage,
                })
        };
        Loaded {
            vbuf: buf(
                "vertices",
                bytemuck::cast_slice(&v),
                wgpu::BufferUsages::VERTEX,
            ),
            ibuf: buf(
                "indices",
                bytemuck::cast_slice(&i),
                wgpu::BufferUsages::INDEX,
            ),
            slots,
            ground,
            pieces: floor.pieces.clone(),
            kinds: shapes.all.iter().map(|p| (p.kind, p.reach)).collect(),
            mid: std::array::from_fn(|a| (lo[a] + hi[a]) * 0.5),
            half: (hi[0] - lo[0]).max(hi[2] - lo[2]) * 0.5,
        }
    }

    /// Sort the pieces by mesh and level of detail for a camera; `coarser` drops levels.
    fn plan(
        &self,
        l: &Loaded,
        shot: &Shot,
        coarser: usize,
        cull: Option<&M4>,
    ) -> (Vec<Piece>, Vec<Draw>) {
        let focal =
            shot.height as f32 * shot.samples as f32 / (2.0 * (shot.fov.to_radians() * 0.5).tan());
        let levels = 4;
        let mut bins: Vec<Vec<Piece>> = vec![Vec::new(); l.slots.len() * levels];
        for p in &l.pieces {
            let (kind, reach) = l.kinds[p.proto as usize];
            let at = p.at();
            let d = [
                at[0] - shot.eye[0],
                at[1] - shot.eye[1],
                at[2] - shot.eye[2],
            ];
            let dist = dot(d, d).sqrt().max(0.02);
            let sx = (p.m[0][0].powi(2) + p.m[1][0].powi(2) + p.m[2][0].powi(2)).sqrt();
            let size = sx * reach;
            if let Some(m) = cull {
                let c: [f32; 4] = std::array::from_fn(|r| {
                    m[0][r] * at[0] + m[1][r] * at[1] + m[2][r] * at[2] + m[3][r]
                });
                let w = c[3];
                let slack = size * 4.0;
                if w < -slack || c[0].abs() > w + slack || c[1].abs() > w + slack {
                    continue;
                }
            }
            let px = size * focal / dist;
            // too small to shade anything you could see
            if coarser > 0 && px < 2.0 {
                continue;
            }
            let steps: [f32; 3] = match kind {
                Kind::Moss => [60.0, 22.0, 0.0],
                Kind::Clod => [70.0, 24.0, 8.0],
                Kind::Stone => [210.0, 75.0, 20.0],
                _ => [70.0, 24.0, 0.0],
            };
            let have = l.slots[p.proto as usize].len();
            let lod = (steps.iter().filter(|s| px < **s).count() + coarser).min(have - 1);
            let mut q = *p;
            q.proto = kind as u32;
            bins[p.proto as usize * levels + lod].push(q);
        }
        let mut all = vec![Piece {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            ..Default::default()
        }];
        let mut draws = vec![Draw {
            slot: l.ground,
            from: 0,
            to: 1,
        }];
        for (b, v) in bins.iter().enumerate() {
            if v.is_empty() {
                continue;
            }
            let from = all.len() as u32;
            all.extend_from_slice(v);
            draws.push(Draw {
                slot: l.slots[b / levels][b % levels],
                from,
                to: all.len() as u32,
            });
        }
        (all, draws)
    }

    /// Draw a loaded floor; `sky` directions of sky light (48 is smooth). RGBA8 rows.
    pub fn draw(&self, l: &Loaded, shot: &Shot, sky: u32) -> Vec<u8> {
        let k = shot.samples.max(1);
        let (w, h) = (shot.width * k, shot.height * k);
        let half = l.half * 1.12;
        let frame = frame(shot, (w, h), l.mid, half, sky, SUN_MAP);
        let uni = |bytes: &[u8]| {
            self.dev
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytes,
                    usage: wgpu::BufferUsages::UNIFORM,
                })
        };
        let group = |layout: &wgpu::BindGroupLayout, b: &wgpu::Buffer| {
            self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: b.as_entire_binding(),
                }],
            })
        };
        let fbuf = uni(bytemuck::bytes_of(&frame));
        let fg = group(&self.l_frame, &fbuf);
        let tex = |label: &str, w: u32, h: u32, format, usage| {
            self.dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let att = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let rgba16 = wgpu::TextureFormat::Rgba16Float;
        let views = [
            tex("albedo", w, h, rgba16, att),
            tex("normal", w, h, rgba16, att),
            tex("material", w, h, wgpu::TextureFormat::Rgba8Unorm, att),
            tex("depth", w, h, DEPTH, att),
        ]
        .map(|t| t.create_view(&Default::default()));
        let sun_v = tex("sun map", SUN_MAP, SUN_MAP, DEPTH, att).create_view(&Default::default());
        let sky_v = tex("sky map", SKY_MAP, SKY_MAP, DEPTH, att).create_view(&Default::default());
        let out = tex(
            "picture",
            shot.width,
            shot.height,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let out_v = out.create_view(&Default::default());
        let light = self.dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky light"),
            size: w as u64 * h as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let inst = |p: &[Piece]| {
            self.dev
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pieces"),
                    contents: bytemuck::cast_slice(p),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        };
        let (seen, seen_d) = self.plan(l, shot, 0, Some(&frame.clip));
        let (shade, shade_d) = self.plan(l, shot, 1, None);
        let (seen, shade) = (inst(&seen), inst(&shade));
        let run = |pass: &mut wgpu::RenderPass<'_>, b: &wgpu::Buffer, d: &[Draw]| {
            pass.set_vertex_buffer(0, l.vbuf.slice(..));
            pass.set_vertex_buffer(1, b.slice(..));
            pass.set_index_buffer(l.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            for d in d {
                pass.draw_indexed(
                    d.slot.first..d.slot.first + d.slot.count,
                    d.slot.base,
                    d.from..d.to,
                );
            }
        };
        let depth_only = |v: &wgpu::TextureView,
                          enc: &mut wgpu::CommandEncoder,
                          pipe: &wgpu::RenderPipeline,
                          sg: Option<&wgpu::BindGroup>,
                          b: &wgpu::Buffer,
                          d: &[Draw]| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                depth_stencil_attachment: Some(clear_depth(v)),
                ..Default::default()
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &fg, &[]);
            if let Some(g) = sg {
                pass.set_bind_group(1, g, &[]);
            }
            run(&mut pass, b, d);
        };
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let colour = |v| {
                Some(wgpu::RenderPassColorAttachment {
                    view: v,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[colour(&views[0]), colour(&views[1]), colour(&views[2])],
                depth_stencil_attachment: Some(clear_depth(&views[3])),
                ..Default::default()
            });
            pass.set_pipeline(&self.surface);
            pass.set_bind_group(0, &fg, &[]);
            run(&mut pass, &seen, &seen_d);
        }
        depth_only(&sun_v, &mut enc, &self.sun, None, &shade, &shade_d);
        self.queue.submit([enc.finish()]);

        let lit = |pipe: &wgpu::ComputePipeline, map: &wgpu::TextureView, last: bool| {
            let t = |v| wgpu::BindingResource::TextureView(v);
            let e = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let mut es = vec![
                e(0, t(&views[0])),
                e(1, t(&views[1])),
                e(2, t(&views[2])),
                e(3, t(&views[3])),
                e(4, light.as_entire_binding()),
                e(5, t(map)),
            ];
            if last {
                es.push(e(6, t(&out_v)));
            }
            self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(2),
                entries: &es,
            })
        };
        let auto_frame =
            |pipe: &wgpu::ComputePipeline| group(&pipe.get_bind_group_layout(0), &fbuf);
        let gg = lit(&self.gather, &sky_v, false);
        let gf = auto_frame(&self.gather);
        for s in 0..sky {
            let dir = sky_dir(s as f32, sky as f32, s as f32);
            // shift the map by part of a texel each time, so its grid never shows
            let j = |m: f32| ((s as f32 * m).fract() - 0.5) * 2.0 / SKY_MAP as f32;
            let sd = SkyDir {
                clip: ortho(l.mid, dir, half, (j(0.618_034), j(0.754_878))),
                dir: [dir[0], dir[1], dir[2], 2.0 * half / SKY_MAP as f32],
                map: [SKY_MAP as f32, RANGE, 0.0, 0.0],
            };
            let sb = uni(bytemuck::bytes_of(&sd));
            let mut enc = self.dev.create_command_encoder(&Default::default());
            depth_only(
                &sky_v,
                &mut enc,
                &self.sky,
                Some(&group(&self.l_sky, &sb)),
                &shade,
                &shade_d,
            );
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.gather);
                pass.set_bind_group(0, &gf, &[]);
                pass.set_bind_group(1, &group(&self.gather.get_bind_group_layout(1), &sb), &[]);
                pass.set_bind_group(2, &gg, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            self.queue.submit([enc.finish()]);
            let _ = self.dev.poll(wgpu::PollType::wait_indefinitely());
        }
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.finish);
            pass.set_bind_group(0, &auto_frame(&self.finish), &[]);
            pass.set_bind_group(2, &lit(&self.finish, &sun_v, true), &[]);
            pass.dispatch_workgroups(shot.width.div_ceil(8), shot.height.div_ceil(8), 1);
        }
        self.queue.submit([enc.finish()]);
        read_back(&self.dev, &self.queue, &out)
    }
}

pub(crate) fn clear_depth(view: &wgpu::TextureView) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(1.0),
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}
