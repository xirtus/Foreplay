//! Draws the shore with wgpu: two sun shadow maps, the solid picture, then everything wet over it, which
//! bends and mirrors what is already there, half-size spray, contact shadow, bloom, focus and the AgX curve.
//! It draws a [`Scene`] and simulates nothing.
use crate::debris::Kind;
use crate::field::RHO_LOOSE;
use crate::mpm::{LOOSE, seed};
use crate::util::V3;
use crate::{Shore, field, water};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use glam::camera::rh;
use iguazu::{Clump, Grist, GristConfig, GristEye};
use std::ops::Range;
use wgpu::util::DeviceExt;

pub mod light;
pub mod scene;
pub mod textures;
pub use light::{Hour, Light, Look};
pub use scene::{Inst, Mat, MeshId, Node, NodeId, Paint, Scene};

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const R32: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const TILE: usize = field::TILE;
const SHAPES: usize = 10;
/// spacing of the finest ground ring in metres
const CELL: f32 = 0.0125;
const FAR: f32 = 2200.0;
/// centre and half width of the wide shadow map
const WIDE: (Vec3, f32) = (Vec3::new(0.0, 1.0, 2.0), 20.0);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Globals {
    view: Mat4,
    proj: Mat4,
    vp: Mat4,
    sh_n: Mat4,
    sh_f: Mat4,
    cam: Vec4,
    sun: Vec4,
    sun_c: Vec4,
    sky_c: Vec4,
    mid_c: Vec4,
    hor_c: Vec4,
    bounce_c: Vec4,
    fog_c: Vec4,
    res: Vec4,
    sea: Vec4,
    dial: Vec4,
    swell: [Vec4; 5],
    mark: [Vec4; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Post {
    size: Vec4,
    lens: Vec4,
    grade: Vec4,
    focus: Vec4,
    mood: Vec4,
}

#[derive(Debug, Default)]
struct GpuMesh {
    v: Option<wgpu::Buffer>,
    i: Option<wgpu::Buffer>,
    skin: Option<wgpu::Buffer>,
    n: u32,
    /// bounding sphere, for leaving out what a camera cannot see
    ball: (Vec3, f32),
}
#[derive(Debug)]
struct Pool {
    buf: wgpu::Buffer,
    cap: usize,
    n: u32,
}
impl Pool {
    fn new(dev: &wgpu::Device, cap: usize, size: usize) -> Pool {
        let buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pool"),
            size: (cap * size) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Pool { buf, cap, n: 0 }
    }
    fn put<T: Pod>(&mut self, q: &wgpu::Queue, a: &[T]) {
        let n = a.len().min(self.cap);
        self.n = n as u32;
        if n > 0 {
            q.write_buffer(&self.buf, 0, cast_slice(&a[..n]));
        }
    }
}
/// Four by four blocks, each with its corner in cells.
type Blocks = Vec<(Range<u32>, Vec2)>;
#[derive(Debug)]
struct Rings {
    grid: wgpu::Buffer,
    index: wgpu::Buffer,
    /// the whole square at your feet, and the square with a hole that every ring round it uses
    full: Blocks,
    ring: Blocks,
    levels: usize,
}
/// What draws the solid picture, once for each number of samples in a pixel.
#[derive(Debug)]
struct Solid {
    terrain: wgpu::RenderPipeline,
    sand: wgpu::RenderPipeline,
    stuff: wgpu::RenderPipeline,
    sheet: wgpu::RenderPipeline,
    skin: wgpu::RenderPipeline,
    lump: wgpu::RenderPipeline,
    swarm: wgpu::RenderPipeline,
    grass: wgpu::RenderPipeline,
    gull: wgpu::RenderPipeline,
    grain: wgpu::RenderPipeline,
    drop: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    resolve: wgpu::RenderPipeline,
}
#[derive(Debug)]
struct Pipes {
    solid: [Solid; 2],
    sea: wgpu::RenderPipeline,
    mist: wgpu::RenderPipeline,
    d_static: wgpu::RenderPipeline,
    d_skin: wgpu::RenderPipeline,
    d_inst: wgpu::RenderPipeline,
    d_clump: wgpu::RenderPipeline,
    ao: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,
    fin: wgpu::RenderPipeline,
}
#[derive(Debug)]
struct Targets {
    size: (u32, u32, u32),
    color: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    solid: wgpu::TextureView,
    dist: wgpu::TextureView,
    hdr: wgpu::TextureView,
    sea_depth: wgpu::TextureView,
    mist: wgpu::TextureView,
    ao: [wgpu::TextureView; 2],
    bloom: Vec<(wgpu::TextureView, u32, u32)>,
    scene_g: wgpu::BindGroup,
    post: Vec<wgpu::BindGroup>,
    resolve: wgpu::BindGroup,
}
#[derive(Debug)]
struct Layouts {
    main: wgpu::BindGroupLayout,
    post: wgpu::BindGroupLayout,
}
const POST_STEP: u64 = 256;
const POSTS: usize = 8;

pub struct Renderer {
    pub dev: wgpu::Device,
    pub queue: wgpu::Queue,
    look: Look,
    pipes: Pipes,
    layouts: Layouts,
    mat_l: wgpu::BindGroupLayout,
    globals: [wgpu::Buffer; 3],
    global_g: [wgpu::BindGroup; 3],
    bones: wgpu::Buffer,
    height: wgpu::Texture,
    cover: wgpu::Texture,
    sea: [wgpu::Texture; 2],
    lin: wgpu::Sampler,
    cmp: wgpu::Sampler,
    shadows: [wgpu::TextureView; 2],
    blank: [wgpu::TextureView; 2],
    plain_g: wgpu::BindGroup,
    mats: wgpu::Buffer,
    mat_g: wgpu::BindGroup,
    mat_step: u32,
    mat_cap: usize,
    post_u: wgpu::Buffer,
    t: Option<Targets>,
    meshes: Vec<GpuMesh>,
    rings: Rings,
    lumps: [Vec<GpuMesh>; 3],
    lump_pools: Vec<Pool>,
    swarm_pool: Pool,
    grass_pool: Pool,
    gull_pool: Pool,
    /// loose and flowing sand, every piece as many small grains
    grist: Option<Grist>,
    clumps: Vec<Clump>,
    drops: Pool,
    mist: Pool,
    tile_at: usize,
    far_vp: Mat4,
    far_due: bool,
    hour: Hour,
    frame: u64,
    scratch: Vec<u8>,
    dealt: Vec<Vec<Inst>>,
}
impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer")
            .field("look", &self.look)
            .field("meshes", &self.meshes.len())
            .finish_non_exhaustive()
    }
}

fn tex(
    dev: &wgpu::Device,
    w: u32,
    h: u32,
    f: wgpu::TextureFormat,
    samples: u32,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format: f,
        usage,
        view_formats: &[],
    })
}
fn half(x: f32) -> u16 {
    // plain values; what is below the smallest normal half rounds to zero
    let b = x.to_bits();
    let (sign, b) = ((b >> 16 & 0x8000) as u16, b & 0x7fff_ffff);
    let e = (b >> 23) as i32 - 112;
    let m = if e <= 0 {
        0
    } else {
        (((e as u32) << 10 | (b >> 13) & 0x3ff) + (b >> 12 & 1)).min(0x7bff) as u16
    };
    sign | m
}
/// Six planes of a view-projection matrix with depth 0 to 1.
fn planes(m: &Mat4) -> [Vec4; 6] {
    let r = |i| m.row(i);
    [
        r(3) + r(0),
        r(3) - r(0),
        r(3) + r(1),
        r(3) - r(1),
        r(2),
        r(3) - r(2),
    ]
    .map(|p| p / p.truncate().length().max(1e-9))
}
fn sees(pl: &[Vec4; 6], c: Vec3, r: f32) -> bool {
    pl.iter().all(|p| p.truncate().dot(c) + p.w > -r)
}
fn box_seen(pl: &[Vec4; 6], c: Vec3, e: Vec3) -> bool {
    pl.iter()
        .all(|p| p.truncate().dot(c) + p.w > -p.truncate().abs().dot(e))
}

/// `fine`: the card can blend between full-precision numbers itself. Many cannot, Apple's among them, and
/// then the shader does it.
fn shaders(fine: bool) -> [(&'static str, String); 6] {
    let fields = if fine {
        "fn height(x: vec2f) -> f32 { return textureSampleLevel(height_t, lin_s, huv(x), 0.).r; }
fn sea_a(x: vec2f) -> vec4f { return textureSampleLevel(sea_a_t, lin_s, (suv(x) + .5) / vec2f(WNX, WNZ), 0.); }
fn sea_b(x: vec2f) -> vec4f { return textureSampleLevel(sea_b_t, lin_s, (suv(x) + .5) / vec2f(WNX, WNZ), 0.); }"
    } else {
        "fn height(x: vec2f) -> f32 { let q = clamp((x + HHALF) / HC, vec2f(0.), vec2f(HN - 1.001)); let i = vec2i(q); let f = fract(q);
    return mix(mix(textureLoad(height_t, i, 0).r, textureLoad(height_t, i + vec2i(1, 0), 0).r, f.x), mix(textureLoad(height_t, i + vec2i(0, 1), 0).r, textureLoad(height_t, i + vec2i(1, 1), 0).r, f.x), f.y); }
fn sea_a(x: vec2f) -> vec4f { let q = clamp(suv(x), vec2f(0.), vec2f(WNX, WNZ) - 1.001); let i = vec2i(q); let f = fract(q);
    return mix(mix(textureLoad(sea_a_t, i, 0), textureLoad(sea_a_t, i + vec2i(1, 0), 0), f.x), mix(textureLoad(sea_a_t, i + vec2i(0, 1), 0), textureLoad(sea_a_t, i + vec2i(1, 1), 0), f.x), f.y); }
fn sea_b(x: vec2f) -> vec4f { let q = clamp(suv(x), vec2f(0.), vec2f(WNX, WNZ) - 1.001); let i = vec2i(q); let f = fract(q);
    return mix(mix(textureLoad(sea_b_t, i, 0), textureLoad(sea_b_t, i + vec2i(1, 0), 0), f.x), mix(textureLoad(sea_b_t, i + vec2i(0, 1), 0), textureLoad(sea_b_t, i + vec2i(1, 1), 0), f.x), f.y); }"
    };
    let common = include_str!("shaders/common.wgsl").replace("//FIELDS", fields);
    let lit = |s: &str| [&common, include_str!("shaders/light.wgsl"), s].concat();
    let resolve = include_str!("shaders/resolve.wgsl");
    [
        ("shore surfaces", lit(include_str!("shaders/surface.wgsl"))),
        ("shore water", lit(include_str!("shaders/sea.wgsl"))),
        (
            "shore grains",
            [iguazu::GRIST_WGSL, &lit(include_str!("shaders/loose.wgsl"))].concat(),
        ),
        ("shore finishing", include_str!("shaders/post.wgsl").into()),
        ("shore distance", resolve.into()),
        (
            "shore distance, one sample",
            resolve.replace("texture_depth_multisampled_2d", "texture_depth_2d"),
        ),
    ]
}
fn bind(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}
fn attach(
    view: &wgpu::TextureView,
    clear: Option<wgpu::Color>,
) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
            store: wgpu::StoreOp::Store,
        },
    }
}
fn depth(
    view: &wgpu::TextureView,
    clear: f32,
    store: wgpu::StoreOp,
) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
    Some(wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(clear),
            store,
        }),
        stencil_ops: None,
    })
}
use wgpu::TextureUsages as Use;
const TARGET: Use = Use::RENDER_ATTACHMENT.union(Use::TEXTURE_BINDING);
const FILLED: Use = Use::TEXTURE_BINDING.union(Use::COPY_DST);

impl Renderer {
    /// `out`: the format of the picture that [`Renderer::render`] draws into; plain, not sRGB.
    pub fn new(
        dev: wgpu::Device,
        queue: wgpu::Queue,
        out: wgpu::TextureFormat,
        look: Look,
        shore: &mut Shore,
    ) -> Renderer {
        let fine = dev.features().contains(wgpu::Features::FLOAT32_FILTERABLE);
        let [surface, sea, loose, post, resolve4, resolve1] = shaders(fine).map(|(name, s)| {
            dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(s.into()),
            })
        });

        use wgpu::{BindingType as B, ShaderStages as St, TextureSampleType as T};
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: St::VERTEX_FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type| B::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let buffer_l = |ty, dynamic| B::Buffer {
            ty,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        };
        let uniform = |dynamic| buffer_l(wgpu::BufferBindingType::Uniform, dynamic);
        let float = T::Float { filterable: true };
        let plain = T::Float { filterable: false };
        let full = T::Float { filterable: fine };
        let smooth = B::Sampler(wgpu::SamplerBindingType::Filtering);
        let layout = |e: &[wgpu::BindGroupLayoutEntry]| {
            dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: e,
            })
        };
        let global = layout(&[
            entry(0, uniform(false)),
            entry(1, texture(full)),
            entry(2, texture(float)),
            entry(3, texture(full)),
            entry(4, texture(full)),
            entry(5, texture(float)),
            entry(6, texture(float)),
            entry(
                7,
                B::Texture {
                    sample_type: float,
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
            ),
            entry(8, smooth),
            entry(9, smooth),
            entry(
                10,
                buffer_l(wgpu::BufferBindingType::Storage { read_only: true }, false),
            ),
            entry(11, smooth),
        ]);
        let main = layout(&[
            entry(0, texture(T::Depth)),
            entry(1, texture(T::Depth)),
            entry(2, B::Sampler(wgpu::SamplerBindingType::Comparison)),
            entry(3, texture(float)),
            entry(4, texture(plain)),
        ]);
        let mat = layout(&[entry(0, uniform(true))]);
        let mut e = vec![
            entry(0, uniform(true)),
            entry(1, smooth),
            entry(2, texture(float)),
            entry(3, texture(plain)),
        ];
        e.extend((4..9).map(|i| entry(i, texture(float))));
        let layouts = Layouts {
            main,
            post: layout(&e),
        };
        let pipes = Self::pipes(
            &dev,
            [&global, &layouts.main, &mat, &layouts.post],
            [&surface, &sea, &loose, &post],
            [&resolve1, &resolve4],
            out,
        );

        let buffer = |size, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let sampler = |address, mips: u16, compare| {
            dev.create_sampler(&wgpu::SamplerDescriptor {
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: if mips > 0 {
                    wgpu::MipmapFilterMode::Linear
                } else {
                    wgpu::MipmapFilterMode::Nearest
                },
                anisotropy_clamp: mips.max(1),
                compare,
                ..Default::default()
            })
        };
        use wgpu::AddressMode::{ClampToEdge, Repeat};
        let lin = sampler(ClampToEdge, 0, None);
        let cmp = sampler(ClampToEdge, 0, Some(wgpu::CompareFunction::LessEqual));
        let (rep, vol_s) = (sampler(Repeat, 8, None), sampler(Repeat, 1, None));
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let n = field::N as u32;
        let height = tex(&dev, n, n, R32, 1, FILLED);
        let cover = tex(&dev, n, n, HDR, 1, FILLED);
        let full = wgpu::TextureFormat::Rgba32Float;
        let sea = [0; 2].map(|_| tex(&dev, water::NX as u32, water::NZ as u32, full, 1, FILLED));
        let noise = Self::pattern(&dev, &queue, textures::noise(), textures::N, false);
        let lace = Self::pattern(&dev, &queue, textures::lace(), textures::N, false);
        let bumps = Self::pattern(&dev, &queue, textures::bumps(), textures::VOL, true);
        let bones = buffer(64 * 256, wgpu::BufferUsages::STORAGE);
        let globals =
            [0; 3].map(|_| buffer(size_of::<Globals>() as u64, wgpu::BufferUsages::UNIFORM));
        use wgpu::BindingResource::{Sampler, TextureView};
        let global_g = [0, 1, 2].map(|i| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &global,
                entries: &[
                    bind(0, globals[i].as_entire_binding()),
                    bind(1, TextureView(&view(&height))),
                    bind(2, TextureView(&view(&cover))),
                    bind(3, TextureView(&view(&sea[0]))),
                    bind(4, TextureView(&view(&sea[1]))),
                    bind(5, TextureView(&view(&noise))),
                    bind(6, TextureView(&view(&lace))),
                    bind(7, TextureView(&view(&bumps))),
                    bind(8, Sampler(&lin)),
                    bind(9, Sampler(&rep)),
                    bind(10, bones.as_entire_binding()),
                    bind(11, Sampler(&vol_s)),
                ],
            })
        });
        let shadows = Self::shadow_maps(&dev, look);
        let blank = [HDR, R32].map(|f| view(&tex(&dev, 1, 1, f, 1, TARGET)));
        let plain_g = Self::main_group(&dev, &layouts, &shadows, &cmp, &blank[0], &blank[1]);
        let mat_step = (size_of::<Mat>() as u32)
            .next_multiple_of(dev.limits().min_uniform_buffer_offset_alignment);
        let mat_cap = 256;
        let (mats, mat_g) = Self::mat_buffer(&dev, &mat, mat_step, mat_cap);
        let post_u = buffer(POST_STEP * 9, wgpu::BufferUsages::UNIFORM);
        let pool = |cap, size| Pool::new(&dev, cap, size);
        let mut r = Renderer {
            lump_pools: (0..7 * SHAPES).map(|_| pool(700, 48)).collect(),
            swarm_pool: pool(400, 48),
            grass_pool: pool(9000, 32),
            gull_pool: pool(16, 32),
            grist: Self::grist(&dev, look),
            clumps: vec![],
            drops: pool(9000, 32),
            mist: pool(3000, 32),
            pipes,
            layouts,
            mat_l: mat,
            globals,
            global_g,
            bones,
            height,
            cover,
            sea,
            lin,
            cmp,
            shadows,
            blank,
            plain_g,
            mats,
            mat_g,
            mat_step,
            mat_cap,
            post_u,
            t: None,
            meshes: vec![],
            rings: Self::rings(&dev, look),
            lumps: Default::default(),
            tile_at: 0,
            far_vp: Mat4::IDENTITY,
            far_due: true,
            hour: Hour::Golden,
            frame: 0,
            scratch: vec![],
            dealt: vec![vec![]; 7 * SHAPES],
            dev,
            queue,
            look,
        };
        r.clods(shore);
        r
    }
    fn pipes(
        dev: &wgpu::Device,
        [global, main, mat, post_g]: [&wgpu::BindGroupLayout; 4],
        [surface, sea, loose, post]: [&wgpu::ShaderModule; 4],
        resolve: [&wgpu::ShaderModule; 2],
        out: wgpu::TextureFormat,
    ) -> Pipes {
        let empty = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let pl = |g: &[Option<&wgpu::BindGroupLayout>]| {
            dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: g,
                ..Default::default()
            })
        };
        let l_main = pl(&[Some(global), Some(main), Some(mat)]);
        let l_depth = pl(&[Some(global), Some(&empty), Some(mat)]);
        let l_post = pl(&[Some(post_g)]);
        let vb = |stride, step, a| {
            Some(wgpu::VertexBufferLayout {
                array_stride: stride,
                step_mode: step,
                attributes: a,
            })
        };
        use wgpu::VertexStepMode::{Instance, Vertex};
        const V: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
        const I: [wgpu::VertexAttribute; 3] =
            wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4];
        const S: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![6 => Uint8x4, 7 => Float32x4];
        const D: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4];
        const C: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
        const P: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
        // of a clump: place and spacing, and how far its grains scatter
        const K: [wgpu::VertexAttribute; 2] = [
            P[0],
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: std::mem::offset_of!(Clump, spread) as u64,
                shader_location: 1,
            },
        ];
        let v_static = [vb(32, Vertex, &V)];
        let v_skin = [vb(32, Vertex, &V), vb(20, Vertex, &S)];
        let v_inst = [vb(32, Vertex, &V), vb(48, Instance, &I)];
        let v_pair = [vb(32, Vertex, &V), vb(32, Instance, &D)];
        let v_ring = [vb(8, Vertex, &C)];
        let v_pt = [vb(32, Instance, &P)];
        let v_grist = [vb(
            iguazu::GRIST_STRIDE,
            Instance,
            &iguazu::GRIST_ATTRIBUTES,
        )];
        let v_clump = [vb(iguazu::CLUMP_STRIDE, Instance, &K)];
        struct Pd<'a> {
            l: Option<&'a wgpu::PipelineLayout>,
            m: &'a wgpu::ShaderModule,
            vs: &'a str,
            buf: &'a [Option<wgpu::VertexBufferLayout<'a>>],
            fs: Option<&'a str>,
            target: Option<(wgpu::TextureFormat, Option<wgpu::BlendState>)>,
            depth: Option<(wgpu::CompareFunction, bool)>,
            samples: u32,
            cull: bool,
        }
        let make = |d: Pd| {
            let targets = [d.target.map(|(format, blend)| wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(d.fs.unwrap_or(d.vs)),
                layout: d.l,
                vertex: wgpu::VertexState {
                    module: d.m,
                    entry_point: Some(d.vs),
                    compilation_options: Default::default(),
                    buffers: d.buf,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: d.cull.then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: d.depth.map(|(c, w)| wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(w),
                    depth_compare: Some(c),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: d.samples,
                    ..Default::default()
                },
                fragment: d.fs.map(|fs| wgpu::FragmentState {
                    module: d.m,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: if d.target.is_some() { &targets } else { &[] },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction as Cf;
        let solid = |samples: u32| {
            let draw = |m, vs, buf, fs, cull, depth| {
                make(Pd {
                    l: Some(&l_main),
                    m,
                    vs,
                    buf,
                    fs: Some(fs),
                    target: Some((HDR, None)),
                    depth: Some(depth),
                    samples,
                    cull,
                })
            };
            let on = (Cf::Greater, true);
            let of = |vs, buf, fs, cull| draw(surface, vs, buf, fs, cull, on);
            Solid {
                terrain: of("vs_terrain", &v_ring, "fs_terrain", true),
                sand: of("vs_static", &v_static, "fs_sand", true),
                stuff: of("vs_static", &v_static, "fs_mat", true),
                sheet: of("vs_static", &v_static, "fs_mat", false),
                skin: of("vs_bones", &v_skin, "fs_mat", true),
                lump: of("vs_inst", &v_inst, "fs_sand", true),
                swarm: of("vs_inst", &v_inst, "fs_mat", true),
                grass: of("vs_grass", &v_pair, "fs_grass", false),
                gull: of("vs_gull", &v_pair, "fs_mat", false),
                grain: draw(loose, "vs_grain", &v_grist, "fs_grain", false, on),
                drop: draw(loose, "vs_drop", &v_pt, "fs_drop", false, on),
                sky: draw(
                    surface,
                    "vs_sky",
                    &[],
                    "fs_sky",
                    false,
                    (Cf::GreaterEqual, false),
                ),
                resolve: make(Pd {
                    l: None,
                    m: resolve[(samples > 1) as usize],
                    vs: "vs",
                    buf: &[],
                    fs: Some("fs"),
                    target: Some((R32, None)),
                    depth: None,
                    samples: 1,
                    cull: false,
                }),
            }
        };
        let shade = |m, vs, buf| {
            make(Pd {
                l: Some(&l_depth),
                m,
                vs,
                buf,
                fs: None,
                target: None,
                depth: Some((Cf::LessEqual, true)),
                samples: 1,
                cull: false,
            })
        };
        let full = |fs, target| {
            make(Pd {
                l: Some(&l_post),
                m: post,
                vs: "vs",
                buf: &[],
                fs: Some(fs),
                target: Some((target, None)),
                depth: None,
                samples: 1,
                cull: false,
            })
        };
        let r8 = wgpu::TextureFormat::R8Unorm;
        Pipes {
            solid: [solid(1), solid(4)],
            sea: make(Pd {
                l: Some(&l_main),
                m: sea,
                vs: "vs_sea",
                buf: &v_ring,
                fs: Some("fs_sea"),
                target: Some((HDR, None)),
                depth: Some((Cf::Greater, true)),
                samples: 1,
                cull: true,
            }),
            mist: make(Pd {
                l: Some(&l_main),
                m: loose,
                vs: "vs_mist",
                buf: &v_pt,
                fs: Some("fs_mist"),
                target: Some((HDR, Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING))),
                depth: None,
                samples: 1,
                cull: false,
            }),
            d_static: shade(surface, "vs_static", &v_static),
            d_skin: shade(surface, "vs_bones", &v_skin),
            d_inst: shade(surface, "vs_inst", &v_inst),
            d_clump: shade(loose, "vs_clump", &v_clump),
            ao: full("fs_ao", r8),
            blur: full("fs_blur", r8),
            down: full("fs_down", HDR),
            copy: full("fs_copy", HDR),
            fin: full("fs_final", out),
        }
    }
    /// A pattern that repeats, with every coarser version of itself.
    fn pattern(
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        mut d: Vec<u8>,
        n: usize,
        deep: bool,
    ) -> wgpu::Texture {
        let size = |n: usize| wgpu::Extent3d {
            width: n as u32,
            height: n as u32,
            depth_or_array_layers: if deep { n as u32 } else { 1 },
        };
        let levels = n.ilog2() + 1;
        let t = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("pattern"),
            size: size(n),
            mip_level_count: levels,
            sample_count: 1,
            dimension: if deep {
                wgpu::TextureDimension::D3
            } else {
                wgpu::TextureDimension::D2
            },
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: FILLED,
            view_formats: &[],
        });
        let mut n = n;
        for mip_level in 0..levels {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &t,
                    mip_level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &d,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n as u32 * 4),
                    rows_per_image: Some(n as u32),
                },
                size(n),
            );
            d = textures::halve(&d, n, deep);
            n = (n / 2).max(1);
        }
        t
    }
    fn mat_buffer(
        dev: &wgpu::Device,
        l: &wgpu::BindGroupLayout,
        step: u32,
        cap: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let b = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("materials"),
            size: step as u64 * cap as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let g = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: l,
            entries: &[bind(
                0,
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &b,
                    offset: 0,
                    size: std::num::NonZeroU64::new(size_of::<Mat>() as u64),
                }),
            )],
        });
        (b, g)
    }
    /// Room for the small grains. Without it (a card that cannot hold them) loose sand goes undrawn.
    fn grist(dev: &wgpu::Device, look: Look) -> Option<Grist> {
        Grist::new(
            dev,
            (crate::debris::MAXG + 2 * crate::mpm::MAXP) as u32,
            look.grains,
        )
        .inspect_err(|e| eprintln!("loose sand cannot be drawn: {e}"))
        .ok()
    }
    /// All the dry sand that flows and everything that flies, as clumps to be ground into grains.
    fn gather(&mut self, shore: &Shore) {
        // the room a piece takes in a heap of loose sand
        let gap = |kg: f32| (kg / RHO_LOOSE).cbrt();
        let clump = |at: V3, v: V3, kg, wet, seed, spread| Clump {
            at: [at.x, at.y, at.z],
            spacing: gap(kg),
            velocity: [v.x, v.y, v.z],
            wet,
            seed,
            spread,
            ..Default::default()
        };
        self.clumps.clear();
        for p in shore.b.iter().flat_map(|b| &b.p) {
            if p.m.s < LOOSE {
                self.clumps.push(clump(p.x, p.v, p.kg, p.m.s, seed(p), 1.0));
            }
        }
        for g in shore.d.g.iter().filter(|g| g.kind == Kind::Sand) {
            // a piece in the air comes apart on its way
            let age = g.life0 - g.life;
            self.clumps.push(clump(
                g.x,
                g.v,
                g.kg,
                g.s,
                g.seed,
                (1.0 + 3.0 * age).min(2.5),
            ));
        }
    }
    fn shadow_maps(dev: &wgpu::Device, look: Look) -> [wgpu::TextureView; 2] {
        [0; 2].map(|_| {
            tex(dev, look.shadow, look.shadow, DEPTH, 1, TARGET).create_view(&Default::default())
        })
    }
    fn main_group(
        dev: &wgpu::Device,
        l: &Layouts,
        sh: &[wgpu::TextureView; 2],
        cmp: &wgpu::Sampler,
        scene: &wgpu::TextureView,
        dist: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        use wgpu::BindingResource::{Sampler, TextureView};
        dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &l.main,
            entries: &[
                bind(0, TextureView(&sh[0])),
                bind(1, TextureView(&sh[1])),
                bind(2, Sampler(cmp)),
                bind(3, TextureView(scene)),
                bind(4, TextureView(dist)),
            ],
        })
    }
    pub fn look(&self) -> Look {
        self.look
    }
    /// Draw finer or lighter from the next picture on. Nothing is compiled for it.
    pub fn set_look(&mut self, look: Look) {
        if look.grains != self.look.grains {
            self.grist = Self::grist(&self.dev, look);
        }
        if look.shadow != self.look.shadow {
            self.shadows = Self::shadow_maps(&self.dev, look);
            let b = &self.blank;
            self.plain_g = Self::main_group(
                &self.dev,
                &self.layouts,
                &self.shadows,
                &self.cmp,
                &b[0],
                &b[1],
            );
            self.t = None;
            self.far_due = true;
        }
        if look.grid != self.look.grid {
            self.rings = Self::rings(&self.dev, look);
        }
        self.look = look;
    }
    /// Ten clod shapes, from soft to blocky, each at three resolutions.
    fn clods(&mut self, shore: &mut Shore) {
        for (l, res) in [15, 10, 6].into_iter().enumerate() {
            for k in 0..SHAPES {
                let kd = k as f64;
                let s = |i: f64| {
                    (0.74 + 0.46 * ((kd * 12.9 + i * 78.2).sin() * 43758.5).rem_euclid(1.0)) as f32
                };
                let kf = k as f32;
                shore.lump_mesh(
                    res,
                    kf * 3.7 + 1.0,
                    if k < 4 { 0.0 } else { 0.16 + 0.03 * kf },
                    if k < 4 { 0.30 } else { 0.48 },
                    s(1.0),
                    s(2.0) * 0.92,
                    s(3.0),
                );
                let mut m = GpuMesh::default();
                m.fill(&self.dev, &self.queue, &shore.grid_mesh);
                self.lumps[l].push(m);
            }
        }
    }
    /// Nested square rings, each twice as coarse as the one inside it, reaching past the headland.
    fn rings(dev: &wgpu::Device, look: Look) -> Rings {
        let h = look.grid as i32;
        let w = 2 * h + 1;
        let v: Vec<[f32; 2]> = (0..w * w)
            .map(|k| [(k % w - h) as f32, (k / w - h) as f32])
            .collect();
        let mut index: Vec<u32> = vec![];
        let mut build = |hole: bool| {
            let mut bl: Vec<Vec<u32>> = vec![vec![]; 16];
            let inner = (h / 2 - 3) as f32;
            for j in 0..2 * h {
                for i in 0..2 * h {
                    let far = |a: i32| ((a - h) as f32 + 0.5).abs();
                    if hole && far(i).max(far(j)) < inner {
                        continue;
                    }
                    let a = (j * w + i) as u32;
                    let (b, c, d) = (a + 1, a + w as u32, a + w as u32 + 1);
                    bl[(j * 2 / h * 4 + i * 2 / h) as usize].extend(if (i + j) & 1 == 1 {
                        [a, c, b, b, c, d]
                    } else {
                        [a, c, d, a, d, b]
                    });
                }
            }
            let mut blocks = vec![];
            for (k, l) in bl.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
                let k = k as i32;
                let o = index.len() as u32;
                index.extend(l);
                blocks.push((
                    o..index.len() as u32,
                    Vec2::new((k % 4 * h / 2 - h) as f32, (k / 4 * h / 2 - h) as f32),
                ));
            }
            blocks
        };
        let (full, ring) = (build(false), build(true));
        let buf = |usage, contents: &[u8]| {
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ground ring"),
                contents,
                usage,
            })
        };
        Rings {
            grid: buf(wgpu::BufferUsages::VERTEX, cast_slice(&v)),
            index: buf(wgpu::BufferUsages::INDEX, cast_slice(&index)),
            full,
            ring,
            levels: (1500.0 / (h as f32 * CELL)).log2().ceil() as usize + 1,
        }
    }

    // ---- per frame ----
    /// Bring sand that moved to the graphics card, tile by tile.
    /// Bring all of the ground up to date at once. The window has no need of this: it draws every frame, and
    /// a little of the ground goes along with each.
    pub fn catch_up(&mut self, s: &mut Shore) {
        self.upload_some(s, usize::MAX);
    }
    fn upload_ground(&mut self, s: &mut Shore) {
        self.upload_some(s, if self.frame == 0 { usize::MAX } else { 260 });
    }
    fn upload_some(&mut self, s: &mut Shore, max: usize) {
        let nt = field::NT;
        let mut todo: Vec<usize> = (0..nt * nt)
            .map(|q| (self.tile_at + q) % (nt * nt))
            .filter(|t| s.f.dirty[*t] & 1 != 0)
            .take(max)
            .collect();
        let Some(last) = todo.last() else { return };
        self.tile_at = (last + 1) % (nt * nt);
        // neighbouring tiles of a row travel together
        todo.sort_unstable();
        let mut runs: Vec<(usize, usize)> = vec![];
        for t in todo {
            match runs.last_mut() {
                Some((a, n)) if *a + *n == t && t % nt != 0 => *n += 1,
                _ => runs.push((t, 1)),
            }
        }
        let mut rest: Vec<u8> = vec![];
        for (t, n) in runs {
            let w = n * TILE;
            self.scratch.resize(w * TILE * 4, 0);
            rest.resize(w * TILE * 8, 0);
            for q in 0..n {
                let a = s.pack_tile(t + q);
                for (k, v) in a.chunks_exact(4).enumerate() {
                    let o = (k / TILE) * w + q * TILE + k % TILE;
                    self.scratch[o * 4..o * 4 + 4].copy_from_slice(&v[0].to_ne_bytes());
                    let c = [half(v[1]), half(v[2]), half(v[3]), 0];
                    rest[o * 8..o * 8 + 8].copy_from_slice(cast_slice(&c));
                }
            }
            let at = (t % nt * TILE, t / nt * TILE);
            self.put(&self.height, at, (w, TILE), &self.scratch);
            self.put(&self.cover, at, (w, TILE), &rest);
        }
    }
    fn put(&self, t: &wgpu::Texture, at: (usize, usize), size: (usize, usize), b: &[u8]) {
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: t,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: at.0 as u32,
                    y: at.1 as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            b,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((b.len() / size.1) as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: size.0 as u32,
                height: size.1 as u32,
                depth_or_array_layers: 1,
            },
        );
    }
    /// Deal the clods out per camera: only those it can see, each as fine as its size on screen asks for.
    fn deal_lumps(&mut self, s: &Shore, c: &Scene, sun: Vec3, pl: &[Vec4; 6], pix: f32) {
        let mut out = std::mem::take(&mut self.dealt);
        out.iter_mut().for_each(Vec::clear);
        let (near_t, far_t) = (c.near.1 / 1024.0 * 0.8, WIDE.1 / 1024.0 * 0.7);
        for (k, l) in s.d.out_l.iter().enumerate() {
            for i in cast_slice::<f32, Inst>(l) {
                let p = Vec3::new(i.pr[0], i.pr[1], i.pr[2]);
                let r = i.pr[3] * 1.5;
                let size = r * pix / (p.distance(c.eye) + 1e-3);
                let l = if size > 30.0 {
                    0
                } else if size > 9.0 {
                    1
                } else {
                    2
                };
                if size > 0.35 && sees(pl, p, r) {
                    out[l * SHAPES + k].push(*i);
                }
                if r > near_t {
                    let d = p - c.near.0;
                    let t = d.dot(sun);
                    if d.length_squared() - t * t < (c.near.1 * 1.42 + r).powi(2) {
                        out[(3 + l) * SHAPES + k].push(*i);
                    }
                }
                if r > far_t {
                    out[6 * SHAPES + k].push(*i);
                }
            }
        }
        for (p, a) in self.lump_pools.iter_mut().zip(&out) {
            p.put(&self.queue, a);
        }
        self.dealt = out;
    }
    /// The sun's camera, snapped to whole texels so that shadow edges do not crawl. Its box is tight, so
    /// that the depth bias stays under a centimetre and thin walls shade their own foot.
    fn sun_cam(&self, sun: Vec3, (c, ext): (Vec3, f32)) -> Mat4 {
        let view = rh::view::look_at_mat4(c + sun * 60.0, c, Vec3::Y);
        let tx = 2.0 * ext / self.look.shadow as f32;
        let q = view.transform_point3(Vec3::ZERO);
        let snap = |a: f32| (a / tx).round() * tx - a;
        let h = 6.0 + ext * 1.6;
        rh::proj::directx::orthographic(-ext, ext, -ext, ext, 60.0 - h, 60.0 + h)
            * Mat4::from_translation(Vec3::new(snap(q.x), snap(q.y), 0.0))
            * view
    }
    fn targets(&mut self, w: u32, h: u32) {
        let samples = self.look.samples;
        if self.t.as_ref().is_some_and(|t| t.size == (w, h, samples)) {
            return;
        }
        let dev = &self.dev;
        let mk = |w, h, f, s| tex(dev, w, h, f, s, TARGET).create_view(&Default::default());
        let (w2, h2) = ((w / 2).max(1), (h / 2).max(1));
        let r8 = wgpu::TextureFormat::R8Unorm;
        let (solid, hdr, dist) = (mk(w, h, HDR, 1), mk(w, h, HDR, 1), mk(w, h, R32, 1));
        let (depth, sea_depth) = (mk(w, h, DEPTH, samples), mk(w, h, DEPTH, 1));
        let color = (samples > 1).then(|| {
            tex(dev, w, h, HDR, samples, Use::RENDER_ATTACHMENT).create_view(&Default::default())
        });
        let mist = mk(w2, h2, HDR, 1);
        let ao = [mk(w2, h2, r8, 1), mk(w2, h2, r8, 1)];
        let bloom: Vec<_> = (1..5)
            .map(|i| ((w >> i).max(2), (h >> i).max(2)))
            .map(|(w, h)| (mk(w, h, HDR, 1), w, h))
            .collect();
        let blank = &self.blank[0];
        use wgpu::BindingResource::{Sampler, TextureView};
        let post = |src: &wgpu::TextureView, x: [&wgpu::TextureView; 5]| {
            let u = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.post_u,
                offset: 0,
                size: std::num::NonZeroU64::new(size_of::<Post>() as u64),
            });
            let mut e = vec![
                bind(0, u),
                bind(1, Sampler(&self.lin)),
                bind(2, TextureView(src)),
                bind(3, TextureView(&dist)),
            ];
            e.extend(
                x.iter()
                    .enumerate()
                    .map(|(i, v)| bind(4 + i as u32, TextureView(v))),
            );
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layouts.post,
                entries: &e,
            })
        };
        let none = [blank; 5];
        // 0 copy of the solid picture, 1 contact shadow, 2 its blur, 3 to 6 bloom, 7 the finish
        let mut groups = vec![
            post(&solid, none),
            post(blank, none),
            post(&ao[0], none),
            post(&hdr, none),
        ];
        groups.extend((0..3).map(|i| post(&bloom[i].0, none)));
        groups.push(post(
            &hdr,
            [&ao[1], &bloom[1].0, &bloom[2].0, &bloom[3].0, &mist],
        ));
        let pipe = &self.pipes.solid[(samples > 1) as usize].resolve;
        let resolve = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                bind(0, TextureView(&depth)),
                bind(
                    1,
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.post_u,
                        offset: POST_STEP * POSTS as u64,
                        size: std::num::NonZeroU64::new(16),
                    }),
                ),
            ],
        });
        let scene_g = Self::main_group(dev, &self.layouts, &self.shadows, &self.cmp, &solid, &dist);
        self.t = Some(Targets {
            size: (w, h, samples),
            color,
            depth,
            solid,
            dist,
            hdr,
            sea_depth,
            mist,
            ao,
            bloom,
            scene_g,
            post: groups,
            resolve,
        });
    }
    fn sync_meshes(&mut self, c: &mut Scene) {
        self.meshes.resize_with(c.shapes.len(), GpuMesh::default);
        for (m, s) in self.meshes.iter_mut().zip(&mut c.shapes) {
            if s.fresh {
                m.fill(&self.dev, &self.queue, &s.mesh);
                if let Some(k) = &s.skin {
                    let b: Vec<u8> = k
                        .iter()
                        .flat_map(|(i, w)| i.iter().chain(cast_slice::<f32, u8>(w)).copied())
                        .collect();
                    m.skin = Some(
                        self.dev
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: None,
                                contents: &b,
                                usage: wgpu::BufferUsages::VERTEX,
                            }),
                    );
                }
            } else if let Some(i) = &m.i {
                for r in &s.patch {
                    self.queue.write_buffer(
                        i,
                        r.start as u64 * 4,
                        cast_slice(&s.mesh.i[r.clone()]),
                    );
                }
            }
            s.fresh = false;
            s.patch.clear();
        }
    }

    /// Draw one frame of `shore` into `out`. `w` by `h` are the pixels to work in; `out` may be larger.
    pub fn render(
        &mut self,
        shore: &mut Shore,
        c: &mut Scene,
        out: &wgpu::TextureView,
        w: u32,
        h: u32,
    ) {
        let (w, h) = (w.max(8), h.max(8));
        self.targets(w, h);
        self.upload_ground(shore);
        shore.sea_export();
        for (t, a) in self.sea.iter().zip([&shore.sea.out_a, &shore.sea.out_b]) {
            self.put(t, (0, 0), (water::NX, water::NZ), cast_slice(a));
        }
        self.sync_meshes(c);
        let l = c.hour.light();
        let clip = c.clip;
        let aspect = w as f32 / h as f32;
        let view = c.view().inverse();
        let proj = rh::proj::directx::perspective(c.fov, aspect, FAR, clip); // near and far swapped: most precision far away
        let vp = proj * view;
        let pix = h as f32 * 0.5 * proj.y_axis.y;
        let pl = planes(&(rh::proj::directx::perspective(c.fov, aspect, clip, FAR) * view));
        self.deal_lumps(shore, c, l.sun, &pl, pix);
        self.drops.put(&self.queue, &shore.d.out_w);
        self.mist.put(&self.queue, &shore.d.out_m);
        self.gather(shore);
        if let Some(g) = &mut self.grist {
            g.put(&self.queue, &self.clumps);
        }
        if self.frame == 0 {
            self.grass_pool.put(&self.queue, &c.grass);
            self.gull_pool.put(&self.queue, &c.gulls);
        }
        let swarm: Vec<Inst> = c.swarms.iter().flat_map(|s| s.at.iter().copied()).collect();
        self.swarm_pool.put(&self.queue, &swarm);

        let sh_n = self.sun_cam(l.sun, c.near);
        let far_now =
            self.far_due || self.hour != c.hour || self.frame.is_multiple_of(self.look.far);
        if far_now {
            self.far_vp = self.sun_cam(l.sun, WIDE);
        }
        (self.far_due, self.hour) = (false, c.hour);
        self.frame += 1;
        let v4 = |v: Vec3, w: f32| v.extend(w);
        let texel = 1.0 / self.look.shadow as f32;
        let mut u = Globals {
            view,
            proj,
            vp,
            sh_n,
            sh_f: self.far_vp,
            cam: v4(c.eye, c.time),
            sun: v4(l.sun, c.view as f32),
            sun_c: v4(l.sun_c, l.fog_density),
            sky_c: v4(l.sky, l.cloud),
            mid_c: v4(l.mid, 0.0),
            hor_c: v4(l.horizon, 0.0),
            bounce_c: v4(l.bounce, 0.0),
            fog_c: v4(l.fog, 0.0),
            res: Vec4::new(w as f32, h as f32, clip, FAR),
            sea: Vec4::new(shore.sea.level, shore.sea.height, texel, texel),
            dial: Vec4::new(pix, self.look.taps as f32, self.look.mirror as f32, 0.0),
            swell: shore.swell().map(Vec4::from),
            mark: c.mark,
        };
        self.queue.write_buffer(&self.globals[0], 0, bytes_of(&u));
        for (i, m) in [(1, sh_n), (2, self.far_vp)] {
            u.vp = m;
            self.queue.write_buffer(&self.globals[i], 0, bytes_of(&u));
        }
        if !c.bones.is_empty() {
            self.queue
                .write_buffer(&self.bones, 0, cast_slice(&c.bones));
        }
        // materials: rings, clods, gulls, swarms, then the things
        let mut mats: Vec<Mat> = vec![];
        let mut inner = Vec4::ZERO;
        for l in 0..self.rings.levels {
            let s = CELL * (1u32 << l) as f32;
            let at = |a: f32| (a / (2.0 * s)).round() * 2.0 * s;
            let half = self.look.grid as f32;
            let mut m = Mat::NONE;
            m.grid = Vec4::new(at(c.ground.x), at(c.ground.z), s, half);
            m.col = inner;
            inner = Vec4::new(m.grid.x, m.grid.y, half * s, 0.0);
            mats.push(m);
        }
        let lump0 = mats.len();
        mats.push(Mat::sand(Mat::OWN, 0.0, 0.0));
        mats.push(c.gull.map_or(Mat::NONE, |g| g.1));
        let swarm0 = mats.len();
        mats.extend(c.swarms.iter().map(|s| s.mat));
        let draw0 = mats.len();
        let draws: Vec<(&Node, u32)> = c
            .seen()
            .enumerate()
            .map(|(i, n)| (n, (draw0 + i) as u32 * self.mat_step))
            .collect();
        mats.extend(draws.iter().map(|d| d.0.mat));
        if mats.len() > self.mat_cap {
            self.mat_cap = mats.len().next_power_of_two();
            (self.mats, self.mat_g) =
                Self::mat_buffer(&self.dev, &self.mat_l, self.mat_step, self.mat_cap);
        }
        self.scratch.clear();
        self.scratch.resize(mats.len() * self.mat_step as usize, 0);
        for (b, m) in self.scratch.chunks_mut(self.mat_step as usize).zip(&mats) {
            b[..size_of::<Mat>()].copy_from_slice(bytes_of(m));
        }
        self.queue.write_buffer(&self.mats, 0, &self.scratch);

        let Some(tg) = &self.t else { return };
        let lens = Vec4::new(clip, FAR, 1.0 / proj.x_axis.x, 1.0 / proj.y_axis.y);
        let mut posts = vec![0u8; POST_STEP as usize * 9];
        for i in 0..POSTS {
            let src = if (4..7).contains(&i) {
                (tg.bloom[i - 4].1, tg.bloom[i - 4].2)
            } else {
                (w, h)
            };
            let p = Post {
                size: Vec4::new(w as f32, h as f32, src.0 as f32, src.1 as f32),
                lens,
                grade: Vec4::new(l.exposure, 0.42, 0.42, 1.06),
                focus: Vec4::new(
                    c.focus.0.max(0.05),
                    if self.look.blur { c.focus.1 } else { 0.0 },
                    c.time,
                    0.07,
                ),
                mood: Vec4::new(0.0, 0.0, (i == 3) as u32 as f32, 0.0),
            };
            let o = i * POST_STEP as usize;
            posts[o..o + size_of::<Post>()].copy_from_slice(bytes_of(&p));
        }
        let o = POST_STEP as usize * POSTS;
        posts[o..o + 16].copy_from_slice(bytes_of(&lens));
        self.queue.write_buffer(&self.post_u, 0, &posts);

        let mut enc = self.dev.create_command_encoder(&Default::default());
        let step = self.mat_step;
        if let Some(gr) = &self.grist {
            let eye = GristEye {
                view_proj: vp.to_cols_array_2d(),
                at: c.eye.to_array(),
                pixels: pix,
            };
            gr.grind(&self.queue, &mut enc, &eye, &GristConfig::default());
        }
        // ---- shadows ----
        for (k, cam) in [sh_n, self.far_vp].into_iter().enumerate() {
            if k == 1 && !far_now {
                continue;
            }
            let pl = planes(&cam);
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sun"),
                color_attachments: &[],
                depth_stencil_attachment: depth(&self.shadows[k], 1.0, wgpu::StoreOp::Store),
                ..Default::default()
            });
            p.set_bind_group(0, &self.global_g[k + 1], &[]);
            p.set_pipeline(&self.pipes.d_inst);
            p.set_bind_group(2, &self.mat_g, &[lump0 as u32 * step]);
            let sets: &[usize] = if k == 0 { &[3, 4, 5] } else { &[6] };
            for l in sets {
                self.pass_lumps(&mut p, *l);
            }
            if k == 0 {
                self.pass_swarms(&mut p, c, swarm0);
            }
            if let Some(gr) = &self.grist {
                p.set_pipeline(&self.pipes.d_clump);
                gr.draw_clumps(&mut p, 12);
            }
            for skinned in [false, true] {
                p.set_pipeline(if skinned {
                    &self.pipes.d_skin
                } else {
                    &self.pipes.d_static
                });
                for (n, m) in draws
                    .iter()
                    .filter(|(n, _)| n.cast && (n.paint == Paint::Skin) == skinned)
                {
                    self.pass_node(&mut p, n, *m, &pl);
                }
            }
        }
        // ---- what is solid ----
        let pipes = &self.pipes.solid[(self.look.samples > 1) as usize];
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("solid"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: tg.color.as_ref().unwrap_or(&tg.solid),
                    depth_slice: None,
                    resolve_target: tg.color.as_ref().map(|_| &tg.solid),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: if tg.color.is_some() {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: depth(&tg.depth, 0.0, wgpu::StoreOp::Store),
                ..Default::default()
            });
            p.set_bind_group(0, &self.global_g[0], &[]);
            p.set_bind_group(1, &self.plain_g, &[]);
            // near things first, so the ground behind them is not shaded
            for (paint, pipe) in [
                (Paint::Skin, &pipes.skin),
                (Paint::Stuff, &pipes.stuff),
                (Paint::Sheet, &pipes.sheet),
                (Paint::Sand, &pipes.sand),
            ] {
                p.set_pipeline(pipe);
                for (n, m) in draws.iter().filter(|(n, _)| n.show && n.paint == paint) {
                    self.pass_node(&mut p, n, *m, &pl);
                }
            }
            p.set_pipeline(&pipes.lump);
            p.set_bind_group(2, &self.mat_g, &[lump0 as u32 * step]);
            for l in 0..3 {
                self.pass_lumps(&mut p, l);
            }
            if let Some(gr) = &self.grist {
                p.set_pipeline(&pipes.grain);
                gr.draw(&mut p);
            }
            if self.drops.n > 0 {
                p.set_pipeline(&pipes.drop);
                p.set_vertex_buffer(0, self.drops.buf.slice(..));
                p.draw(0..6, 0..self.drops.n);
            }
            p.set_pipeline(&pipes.swarm);
            self.pass_swarms(&mut p, c, swarm0);
            self.pass_rings(&mut p, &pipes.terrain, &mats, &pl, false);
            p.set_bind_group(2, &self.mat_g, &[(lump0 as u32 + 1) * step]);
            for (id, pool, pipe) in [
                (c.blade, &self.grass_pool, &pipes.grass),
                (c.gull.map(|g| g.0), &self.gull_pool, &pipes.gull),
            ] {
                if let Some(id) = id {
                    p.set_pipeline(pipe);
                    p.set_vertex_buffer(1, pool.buf.slice(..));
                    self.meshes[id.0].draw(&mut p, 0..pool.n);
                }
            }
            p.set_pipeline(&pipes.sky);
            p.draw(0..3, 0..1);
        }
        let pass = |enc: &mut wgpu::CommandEncoder,
                    view: &wgpu::TextureView,
                    pipe: Option<&wgpu::RenderPipeline>,
                    k: usize,
                    clear: wgpu::Color| {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("finish"),
                color_attachments: &[Some(attach(view, Some(clear)))],
                ..Default::default()
            });
            if let Some(pipe) = pipe {
                p.set_pipeline(pipe);
                p.set_bind_group(0, &tg.post[k], &[k as u32 * POST_STEP as u32]);
                p.draw(0..3, 0..1);
            }
        };
        let black = wgpu::Color::BLACK;
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("distance"),
                color_attachments: &[Some(attach(&tg.dist, Some(black)))],
                ..Default::default()
            });
            p.set_pipeline(&pipes.resolve);
            p.set_bind_group(0, &tg.resolve, &[]);
            p.draw(0..3, 0..1);
        }
        // ---- what is wet, over it ----
        pass(&mut enc, &tg.hdr, Some(&self.pipes.copy), 0, black);
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("water"),
                color_attachments: &[Some(attach(&tg.hdr, None))],
                depth_stencil_attachment: depth(&tg.sea_depth, 0.0, wgpu::StoreOp::Discard),
                ..Default::default()
            });
            p.set_bind_group(0, &self.global_g[0], &[]);
            p.set_bind_group(1, &tg.scene_g, &[]);
            self.pass_rings(&mut p, &self.pipes.sea, &mats, &pl, true);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("spray"),
                color_attachments: &[Some(attach(&tg.mist, Some(wgpu::Color::TRANSPARENT)))],
                ..Default::default()
            });
            if self.look.spray && self.mist.n > 0 {
                p.set_pipeline(&self.pipes.mist);
                p.set_bind_group(0, &self.global_g[0], &[]);
                p.set_bind_group(1, &tg.scene_g, &[]);
                p.set_bind_group(2, &self.mat_g, &[0]);
                p.set_vertex_buffer(0, self.mist.buf.slice(..));
                p.draw(0..6, 0..self.mist.n);
            }
        }
        if self.look.contact {
            pass(&mut enc, &tg.ao[0], Some(&self.pipes.ao), 1, black);
            pass(&mut enc, &tg.ao[1], Some(&self.pipes.blur), 2, black);
        } else {
            pass(&mut enc, &tg.ao[1], None, 2, wgpu::Color::WHITE);
        }
        for i in 0..4 {
            pass(
                &mut enc,
                &tg.bloom[i].0,
                Some(&self.pipes.down),
                3 + i,
                black,
            );
        }
        pass(&mut enc, out, Some(&self.pipes.fin), 7, black);
        self.queue.submit([enc.finish()]);
    }
    fn pass_node(&self, p: &mut wgpu::RenderPass<'_>, n: &Node, mat: u32, pl: &[Vec4; 6]) {
        let m = &self.meshes[n.mesh.0];
        let model = &n.mat.model;
        if m.n == 0
            || n.paint != Paint::Skin
                && !sees(
                    pl,
                    model.transform_point3(m.ball.0),
                    m.ball.1
                        * model
                            .x_axis
                            .length()
                            .max(model.y_axis.length())
                            .max(model.z_axis.length()),
                )
        {
            return;
        }
        p.set_bind_group(2, &self.mat_g, &[mat]);
        if let Some(s) = m.skin.as_ref().filter(|_| n.paint == Paint::Skin) {
            p.set_vertex_buffer(1, s.slice(..));
        }
        m.draw(p, 0..1);
    }
    fn pass_lumps(&self, p: &mut wgpu::RenderPass<'_>, set: usize) {
        let lod = if set == 6 { 2 } else { set % 3 };
        for (m, pool) in self.lumps[lod]
            .iter()
            .zip(&self.lump_pools[set * SHAPES..])
            .filter(|(_, pool)| pool.n > 0)
        {
            p.set_vertex_buffer(1, pool.buf.slice(..));
            m.draw(p, 0..pool.n);
        }
    }
    fn pass_swarms(&self, p: &mut wgpu::RenderPass<'_>, c: &Scene, mat0: usize) {
        let mut o = 0;
        for (i, s) in c.swarms.iter().enumerate() {
            let e = (o + s.at.len() as u32).min(self.swarm_pool.n);
            p.set_bind_group(2, &self.mat_g, &[(mat0 + i) as u32 * self.mat_step]);
            p.set_vertex_buffer(1, self.swarm_pool.buf.slice(..));
            self.meshes[s.mesh.0].draw(p, o..e);
            o = e;
        }
    }
    fn pass_rings(
        &self,
        p: &mut wgpu::RenderPass<'_>,
        pipe: &wgpu::RenderPipeline,
        mats: &[Mat],
        pl: &[Vec4; 6],
        wet: bool,
    ) {
        p.set_pipeline(pipe);
        p.set_vertex_buffer(0, self.rings.grid.slice(..));
        p.set_index_buffer(self.rings.index.slice(..), wgpu::IndexFormat::Uint32);
        for l in 0..self.rings.levels {
            let c = mats[l].grid;
            let (s, side) = (c.z, c.w * 0.5 * c.z);
            let tall = if wet {
                6.0
            } else if s > 0.1 {
                70.0
            } else {
                5.0
            };
            p.set_bind_group(2, &self.mat_g, &[l as u32 * self.mat_step]);
            let blocks = if l == 0 {
                &self.rings.full
            } else {
                &self.rings.ring
            };
            for (ix, q) in blocks {
                let mid = Vec3::new(c.x + q.x * s + side * 0.5, 0.0, c.y + q.y * s + side * 0.5);
                let e = side * 0.5 + 2.0 * s;
                if !(wet && mid.z - e > 8.0) && box_seen(pl, mid, Vec3::new(e, tall, e)) {
                    p.draw_indexed(ix.clone(), 0, 0..1);
                }
            }
        }
    }
    /// Wait for the card and read back a picture drawn into `t` (Rgba8Unorm).
    pub fn read(&self, t: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (t.width(), t.height());
        let row = (w * 4).next_multiple_of(256);
        let b = self.dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.dev.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &b,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            t.size(),
        );
        self.queue.submit([enc.finish()]);
        b.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.wait();
        let v = b.slice(..).get_mapped_range();
        v.map_or_else(
            |_| vec![],
            |v| {
                v.chunks(row as usize)
                    .flat_map(|r| r[..w as usize * 4].iter().copied())
                    .collect()
            },
        )
    }
    pub fn wait(&self) {
        let _ = self.dev.poll(wgpu::PollType::wait_indefinitely());
    }
}
impl GpuMesh {
    /// New contents; the buffers are kept while they are large enough.
    fn fill(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, m: &crate::volume::Mesh) {
        self.n = m.i.len() as u32;
        if m.v.is_empty() || m.i.is_empty() {
            *self = GpuMesh::default();
            return;
        }
        let put = |b: &mut Option<wgpu::Buffer>, usage, d: &[u8]| {
            let n = d.len() as u64;
            if b.as_ref().is_none_or(|b| b.size() < n) {
                *b = Some(dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("shape"),
                    size: (n + n / 3).next_multiple_of(4),
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            if let Some(b) = b {
                queue.write_buffer(b, 0, d);
            }
        };
        put(&mut self.v, wgpu::BufferUsages::VERTEX, cast_slice(&m.v));
        put(&mut self.i, wgpu::BufferUsages::INDEX, cast_slice(&m.i));
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for p in m.v.chunks_exact(8) {
            let p = Vec3::new(p[0], p[1], p[2]);
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        self.ball = ((lo + hi) * 0.5, (hi - lo).length() * 0.5);
    }
    fn draw(&self, p: &mut wgpu::RenderPass<'_>, n: Range<u32>) {
        if let (Some(v), Some(i)) = (&self.v, &self.i)
            && !n.is_empty()
        {
            p.set_vertex_buffer(0, v.slice(..));
            p.set_index_buffer(i.slice(..), wgpu::IndexFormat::Uint32);
            p.draw_indexed(0..self.n, 0, n);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::shaders;
    use naga::{back::msl, front::wgsl, proc::BoundsCheckPolicies, valid};

    /// The machines this is written on have no Mac, so at least hold every shader to Apple's language.
    #[test]
    fn shaders_translate_for_a_mac() {
        for (name, s) in [true, false].into_iter().flat_map(shaders) {
            let m =
                wgsl::parse_str(&s).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&s)));
            let info =
                valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let o = msl::Options {
                lang_version: (2, 4),
                fake_missing_bindings: true,
                bounds_check_policies: BoundsCheckPolicies::default(),
                ..Default::default()
            };
            let (out, info) = msl::write_string(&m, &info, &o, &msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(out.contains("metal_stdlib"));
            for (e, r) in m.entry_points.iter().zip(info.entry_point_names) {
                assert!(r.is_ok(), "{name}, {}: {r:?}", e.name);
            }
        }
    }
}
