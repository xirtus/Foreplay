//! Draws the snow with wgpu: two sun shadow maps, HDR picture, hanging ice, half-resolution powder,
//! contact shadow, bloom and the AgX curve. It draws whatever [`Frame`] holds and simulates nothing.
use crate::{Snow, debris::SHAPES, volume::Mesh};
use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use glam::camera::rh;
use std::ops::Range;
use wgpu::util::DeviceExt;

pub mod light;
pub use light::Light;

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const TILE: usize = crate::field::TILE;

/// How finely things are drawn. Nothing here changes a form, only how well it is resolved.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// shadow map sizes, near and far, and how many times each is looked up
    pub shadow: [u32; 2],
    pub taps: u32,
    /// spacing of the ground mesh at your feet in metres, and half its width in cells
    pub ground: (f32, u32),
    pub samples: u32,
    /// height over which the foot of a loose piece blends into the snow it lies in
    pub sink: f32,
}
impl Look {
    /// What the browser version draws.
    pub const BROWSER: Look = Look {
        shadow: [2048, 3072],
        taps: 8,
        ground: (0.02, 128),
        samples: 4,
        sink: 0.0,
    };
    pub const FINE: Look = Look {
        shadow: [4096, 4096],
        taps: 16,
        ground: (0.01, 160),
        samples: 4,
        sink: 0.018,
    };
}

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
    hor_c: Vec4,
    bounce_c: Vec4,
    fog_c: Vec4,
    lamp: [Vec4; 3],
    lamp_c: [Vec4; 3],
    res: Vec4,
    ground: Vec4,
    tex: Vec4,
    flake: Vec4,
    flake_wind: Vec4,
    wake: Vec4,
    mark: Vec4,
    cab: Vec4,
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

/// What a surface is made of. `kind` is the material index of `fs_mat`: -1 takes it from the mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Mat {
    pub model: Mat4,
    pub col: Vec4,
    pub col2: Vec4,
    pub snow: Vec4,
    pub cake: Vec4,
    pub tint: Vec4,
    grid: Vec4,
    pub hit: [Vec4; 8],
}
impl Mat {
    pub fn stuff(kind: f32, col: Vec3, col2: Vec3) -> Mat {
        Mat {
            model: Mat4::IDENTITY,
            col: col.extend(kind),
            col2: col2.extend(0.0),
            ..Zeroable::zeroed()
        }
    }
    /// Snow of a density (0 powder to 1 ice) and thinness (light coming through).
    pub fn snow(dens: f32, thin: f32, relief: f32, ground: f32) -> Mat {
        Mat {
            model: Mat4::IDENTITY,
            snow: Vec4::new(dens, thin, relief, ground),
            ..Zeroable::zeroed()
        }
    }
    pub fn at(mut self, p: Vec3, q: Quat, s: f32) -> Mat {
        self.model = Mat4::from_scale_rotation_translation(Vec3::splat(s), q, p);
        self
    }
}
/// One of many: position and radius, turn, scale and tone.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Inst {
    pub pr: [f32; 4],
    pub q: [f32; 4],
    pub s: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Pt {
    a: [f32; 4],
    b: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshId(usize);
#[derive(Debug)]
struct GpuMesh {
    v: wgpu::Buffer,
    i: wgpu::Buffer,
    skin: Option<wgpu::Buffer>,
    n: u32,
    caps: [u64; 2],
    /// bounding sphere, for leaving out what a camera cannot see
    ball: (Vec3, f32),
}
/// The material program of a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Paint {
    Snow,
    Stuff,
    /// skinned, with the first bone in `Mat::tint.z`
    Skin,
    /// people, filled anew each frame by [`Renderer::folk`]
    Folk,
    /// a machine: finishes by number of `foreplay_crumple`'s workshop, its lacquers in `Mat::{col, col2, snow}`
    Machine,
    /// panes and lamp covers of one, over everything solid
    Glass,
}
#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub mesh: MeshId,
    pub paint: Paint,
    pub mat: Mat,
    /// casts a shadow
    pub cast: bool,
    /// shows in the picture
    pub show: bool,
}
/// Everything that moves, filled anew each frame.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub eye: Vec3,
    pub turn: Quat,
    pub fov: f32,
    pub time: f32,
    pub wet: f32,
    /// centre and half width of the sharp shadow map
    pub near: (Vec3, f32),
    pub draws: Vec<Draw>,
    pub splats: Vec<(MeshId, Vec<Inst>)>,
    pub bones: Vec<Mat4>,
    pub lamps: [(Vec3, f32, Vec3); 3],
    pub mark: Vec4,
    /// where no powder flies, as the cab of a machine stands there: x, z, heading, height of its roof (0: none)
    pub cab: Vec4,
    pub flake_wind: Vec3,
    pub wake: Vec4,
    /// focal distance and aperture; 0 keeps everything sharp
    pub focus: (f32, f32),
    pub hurt: f32,
}
/// A stand of things that never move, one slice of instances per tree so each camera draws only what it sees.
#[derive(Debug)]
struct Stand {
    mesh: [MeshId; 2],
    kind: usize,
    inst: wgpu::Buffer,
    base: wgpu::Buffer,
    spans: Vec<(Range<u32>, Vec3, f32)>,
    mat: Mat,
    /// index of the first of its spans whose trees are far and draw the coarse shape
    far: usize,
}
#[derive(Clone, Debug)]
pub struct StandDesc {
    pub mesh: [MeshId; 2],
    /// 0 needles, 1 bark, 2 snow
    pub kind: usize,
    pub inst: Vec<Inst>,
    pub base: Vec<[f32; 2]>,
    pub spans: Vec<Range<u32>>,
    pub far: usize,
    pub mat: Mat,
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
            label: None,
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
#[derive(Debug)]
struct Ring {
    grid: wgpu::Buffer,
    index: wgpu::Buffer,
    /// four by four blocks, each with its corner in cells
    blocks: Vec<(Range<u32>, Vec2)>,
}
#[derive(Debug)]
struct Pipes {
    terrain: Vec<wgpu::RenderPipeline>,
    snow: wgpu::RenderPipeline,
    stuff: wgpu::RenderPipeline,
    skin: wgpu::RenderPipeline,
    folk: wgpu::RenderPipeline,
    machine: wgpu::RenderPipeline,
    glass: wgpu::RenderPipeline,
    inst: wgpu::RenderPipeline,
    land: [wgpu::RenderPipeline; 3],
    sky: wgpu::RenderPipeline,
    grain: wgpu::RenderPipeline,
    flow: wgpu::RenderPipeline,
    flake: wgpu::RenderPipeline,
    mist: wgpu::RenderPipeline,
    ice: wgpu::RenderPipeline,
    d_static: wgpu::RenderPipeline,
    d_skin: wgpu::RenderPipeline,
    d_inst: wgpu::RenderPipeline,
    d_land: [wgpu::RenderPipeline; 3],
    resolve: wgpu::RenderPipeline,
    ao: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,
    fin: wgpu::RenderPipeline,
    light_glow: wgpu::ComputePipeline,
}
#[derive(Debug)]
struct Targets {
    w: u32,
    h: u32,
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    hdr: wgpu::TextureView,
    dist: wgpu::TextureView,
    behind: wgpu::TextureView,
    /// which face of the ice is the nearest one
    ice: wgpu::TextureView,
    mist: wgpu::TextureView,
    ao: [wgpu::TextureView; 2],
    bloom: Vec<(wgpu::TextureView, u32, u32)>,
    scene_g: wgpu::BindGroup,
    post: Vec<wgpu::BindGroup>,
    resolve: wgpu::BindGroup,
}

#[derive(Debug)]
pub(crate) struct FrameScratch {
    lump_buckets: Box<[Vec<Inst>; 7 * SHAPES]>,
    grains: Vec<Pt>,
    mist: Vec<Pt>,
    flow: Vec<Pt>,
    mats: Vec<Mat>,
    splats: Vec<Inst>,
    spans: Vec<(MeshId, Range<u32>)>,
    tile_todo: Vec<usize>,
    height_todo: Vec<usize>,
    tile_runs: Vec<(usize, usize)>,
    height_runs: Vec<[u32; 4]>,
}
impl FrameScratch {
    pub(crate) fn new() -> Self {
        Self {
            lump_buckets: Box::new(std::array::from_fn(|_| Vec::new())),
            grains: Vec::new(),
            mist: Vec::new(),
            flow: Vec::new(),
            mats: Vec::new(),
            splats: Vec::new(),
            spans: Vec::new(),
            tile_todo: Vec::new(),
            height_todo: Vec::new(),
            tile_runs: Vec::new(),
            height_runs: Vec::new(),
        }
    }
    /// Pack lumps into persistent per-(LOD, shape) buckets without per-frame heap allocations.
    pub(crate) fn pack_lumps(
        &mut self,
        s: &Snow,
        eye: Vec3,
        near: (Vec3, f32),
        sun: Vec3,
        shadow: [u32; 2],
        pl: &[Vec4; 6],
        pix: f32,
    ) {
        for b in self.lump_buckets.iter_mut() {
            b.clear();
        }
        let (near_t, far_t) = (
            near.1 / shadow[0] as f32 * 1.6,
            24.0 / shadow[1] as f32 * 1.4,
        );
        let near_ext = near.1 * 1.42;
        for p in &s.d.l {
            let k = p.shape as usize;
            if k >= SHAPES {
                continue;
            }
            let c = Vec3::new(p.x.x, p.x.y, p.x.z);
            let i = Inst {
                pr: [c.x, c.y, c.z, p.r],
                q: p.q,
                s: [1.0, p.plate, 1.0, p.tone],
            };
            let r = p.r * 1.5;
            let dist = c.distance(eye) + 1e-3;
            let r_pix = r * pix;
            let l = if r_pix > 30.0 * dist {
                0
            } else if r_pix > 9.0 * dist {
                1
            } else {
                2
            };
            if r_pix > 0.35 * dist && sees(pl, c, r) {
                self.lump_buckets[l * SHAPES + k].push(i);
            }
            if r > near_t {
                let d = c - near.0;
                let t = d.dot(sun);
                let lim = near_ext + r;
                if d.length_squared() - t * t < lim * lim {
                    self.lump_buckets[(3 + l) * SHAPES + k].push(i);
                }
            }
            if r > far_t {
                self.lump_buckets[6 * SHAPES + k].push(i);
            }
        }
    }
    /// Pack grains, mist puffs, and flowing MPM particles into persistent scratch buffers.
    pub(crate) fn pack_powder(&mut self, s: &Snow) {
        let mut grains = std::mem::take(&mut self.grains);
        let mut mist = std::mem::take(&mut self.mist);
        grains.clear();
        mist.clear();
        if grains.capacity() < s.d.g.len() {
            grains.reserve(s.d.g.len());
        }
        for p in &s.d.g {
            if p.mist {
                let (r, o) = p.puff();
                mist.push(Pt {
                    a: [p.x.x, p.x.y, p.x.z, r],
                    b: [p.v.x, p.v.y, p.v.z, o],
                });
            } else {
                grains.push(Pt {
                    a: [p.x.x, p.x.y, p.x.z, p.r],
                    b: [p.v.x, p.v.y, p.v.z, 1.0],
                });
            }
        }
        self.grains = grains;
        self.mist = mist;
        let mut flow = std::mem::take(&mut self.flow);
        flow.clear();
        let total_flow = s.flowing();
        if flow.capacity() < total_flow {
            flow.reserve(total_flow);
        }
        for b in &s.b {
            let r = b.dx * 0.5;
            flow.extend(b.p.iter().map(|p| Pt {
                a: [p.x.x, p.x.y, p.x.z, r],
                b: [p.v.x, p.v.y, p.v.z, p.dens],
            }));
        }
        self.flow = flow;
    }
}

pub struct Renderer {
    pub dev: wgpu::Device,
    pub queue: wgpu::Queue,
    pub look: Look,
    pub light: Light,
    /// Optional open water plane in metres. Dry scenes keep the default.
    pub water_level: Option<f32>,
    pipes: Pipes,
    layouts: Layouts,
    globals: [wgpu::Buffer; 3],
    global_g: [wgpu::BindGroup; 3],
    bones: wgpu::Buffer,
    height: wgpu::Texture,
    snow: wgpu::Texture,
    light_glow: wgpu::Texture,
    light_glow_u: wgpu::Buffer,
    light_glow_g: wgpu::BindGroup,
    lg_step: u32,
    light_ready: bool,
    last_sun: Vec3,
    lin: wgpu::Sampler,
    cmp: wgpu::Sampler,
    shadows: [wgpu::TextureView; 2],
    plain_g: wgpu::BindGroup,
    mats: wgpu::Buffer,
    mat_g: wgpu::BindGroup,
    mat_step: u32,
    post_u: wgpu::Buffer,
    t: Option<Targets>,
    meshes: Vec<Option<GpuMesh>>,
    stands: Vec<Stand>,
    ice: Vec<MeshId>,
    rings: Vec<Ring>,
    lumps: [Vec<MeshId>; 3],
    lump_pools: Vec<Pool>,
    splat_pool: Pool,
    grains: Pool,
    flow: Pool,
    mist: Pool,
    flakes: Pool,
    tile_at: usize,
    far_vp: Mat4,
    frame: u64,
    scratch: Vec<u8>,
    frame_scratch: FrameScratch,
}
impl std::fmt::Debug for Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Renderer")
            .field("look", &self.look)
            .field("meshes", &self.meshes.len())
            .finish_non_exhaustive()
    }
}
#[derive(Debug)]
struct Layouts {
    global: wgpu::BindGroupLayout,
    main: wgpu::BindGroupLayout,
    post: wgpu::BindGroupLayout,
}
const MATS: u64 = 1024;
const POST_STEP: u64 = 256;
const LIGHT_GLOW_REACH: f32 = 1.9;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LgParams {
    rect: [u32; 4], // x0, y0, width, height in texels
    grid: [f32; 4], // gn, cell, half, reach
    sun: [f32; 4],  // sun.x, sun.y, sun.z, 0
}

fn tex(
    dev: &wgpu::Device,
    w: u32,
    h: u32,
    f: wgpu::TextureFormat,
    samples: u32,
    extra: wgpu::TextureUsages,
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
        usage: extra,
        view_formats: &[],
    })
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

/// `fine`: the card can blend between heights itself. Many cannot, Apple's among them, and then the
/// shader does it.
fn shaders(fine: bool) -> [(&'static str, String); 6] {
    let common = include_str!("shaders/common.wgsl").replace(
        "//HEIGHT",
        if fine {
            "fn height(x: vec2f) -> f32 { return textureSampleLevel(height_t, lin_s, huv(x), 0.).r; }"
        } else {
            "fn height(x: vec2f) -> f32 { let q = clamp((x + g.ground.z) / g.ground.y, vec2f(0.), vec2f(g.ground.x - 1.001)); let i = vec2i(q); let f = fract(q);
                return mix(mix(textureLoad(height_t, i, 0).r, textureLoad(height_t, i + vec2i(1, 0), 0).r, f.x), mix(textureLoad(height_t, i + vec2i(0, 1), 0).r, textureLoad(height_t, i + vec2i(1, 1), 0).r, f.x), f.y); }"
        },
    );
    let light = include_str!("shaders/light.wgsl");
    let lit = |s: &str| [&common, light, s].concat();
    [
        ("snow surfaces", [&common, light, include_str!("shaders/surface.wgsl"), include_str!("shaders/machine.wgsl")].concat()),
        ("snow powder", lit(include_str!("shaders/powder.wgsl"))),
        (
            "snow shadows",
            [&common, include_str!("shaders/needle_depth.wgsl")].concat(),
        ),
        ("snow finishing", include_str!("shaders/post.wgsl").into()),
        ("snow distance", include_str!("shaders/resolve.wgsl").into()),
        ("snow light glow", include_str!("shaders/light_glow.wgsl").into()),
    ]
}

impl Renderer {
    /// `out`: the format of the picture that [`Renderer::render`] draws into; plain, not sRGB.
    pub fn new(
        dev: wgpu::Device,
        queue: wgpu::Queue,
        out: wgpu::TextureFormat,
        look: Look,
        snow: &mut Snow,
    ) -> Renderer {
        let fine = dev.features().contains(wgpu::Features::FLOAT32_FILTERABLE);
        let [surface, powder, depth, post, resolve, light_glow_mod] = shaders(fine).map(|(name, s)| {
            dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(s.into()),
            })
        });

        use wgpu::{BindingType as B, ShaderStages as St, TextureSampleType as T};
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let texture = |sample_type| B::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let uniform = |dynamic| B::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        };
        let both = St::VERTEX_FRAGMENT;
        let float = T::Float { filterable: true };
        let layout = |e: &[wgpu::BindGroupLayoutEntry]| {
            dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: e,
            })
        };
        let global = layout(&[
            entry(0, both, uniform(false)),
            entry(1, both, texture(T::Float { filterable: fine })),
            entry(2, both, texture(float)),
            entry(3, both, B::Sampler(wgpu::SamplerBindingType::Filtering)),
            entry(
                4,
                both,
                B::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(5, both, texture(float)),
        ]);
        let light_glow_l = layout(&[
            entry(
                0,
                St::COMPUTE,
                B::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(size_of::<LgParams>() as u64),
                },
            ),
            entry(1, St::COMPUTE, texture(T::Float { filterable: false })),
            entry(
                2,
                St::COMPUTE,
                B::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
            ),
        ]);
        let main = layout(&[
            entry(0, both, texture(T::Depth)),
            entry(1, both, texture(T::Depth)),
            entry(2, both, B::Sampler(wgpu::SamplerBindingType::Comparison)),
            entry(3, both, texture(float)),
            entry(4, both, texture(T::Float { filterable: false })),
        ]);
        let mat = layout(&[entry(0, both, uniform(true))]);
        let mut e = vec![
            entry(0, both, uniform(true)),
            entry(1, both, B::Sampler(wgpu::SamplerBindingType::Filtering)),
            entry(2, both, texture(float)),
            entry(3, both, texture(T::Float { filterable: false })),
        ];
        e.extend((4..9).map(|i| entry(i, both, texture(float))));
        let post_l = layout(&e);
        let layouts = Layouts {
            global,
            main,
            post: post_l,
        };
        let pl = |g: &[Option<&wgpu::BindGroupLayout>]| {
            dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: g,
                ..Default::default()
            })
        };
        let empty = layout(&[]);
        let l_main = pl(&[Some(&layouts.global), Some(&layouts.main), Some(&mat)]);
        let l_depth = pl(&[Some(&layouts.global), Some(&empty), Some(&mat)]);
        let l_post = pl(&[Some(&layouts.post)]);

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
        const L: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![6 => Float32x2];
        const C: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
        const P: [wgpu::VertexAttribute; 2] =
            wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
        let v_static = [vb(32, Vertex, &V)];
        let v_skin = [vb(32, Vertex, &V), vb(20, Vertex, &S)];
        let v_inst = [vb(32, Vertex, &V), vb(48, Instance, &I)];
        let v_land = [
            vb(32, Vertex, &V),
            vb(48, Instance, &I),
            vb(8, Instance, &L),
        ];
        let v_ring = [vb(8, Vertex, &C)];
        let v_pt = [vb(32, Instance, &P)];
        let over = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
        struct Pd<'a> {
            l: &'a wgpu::PipelineLayout,
            vm: &'a wgpu::ShaderModule,
            vs: &'a str,
            buf: &'a [Option<wgpu::VertexBufferLayout<'a>>],
            fm: &'a wgpu::ShaderModule,
            fs: Option<&'a str>,
            target: Option<(wgpu::TextureFormat, Option<wgpu::BlendState>)>,
            depth: Option<(wgpu::CompareFunction, bool, wgpu::DepthBiasState)>,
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
                layout: Some(d.l),
                vertex: wgpu::VertexState {
                    module: d.vm,
                    entry_point: Some(d.vs),
                    compilation_options: Default::default(),
                    buffers: d.buf,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: d.cull.then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: d.depth.map(|(c, w, bias)| wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(w),
                    depth_compare: Some(c),
                    stencil: Default::default(),
                    bias,
                }),
                multisample: wgpu::MultisampleState {
                    count: d.samples,
                    ..Default::default()
                },
                fragment: d.fs.map(|fs| wgpu::FragmentState {
                    module: d.fm,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: if d.target.is_some() { &targets } else { &[] },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction as Cf;
        let none = wgpu::DepthBiasState::default();
        let solid = |m: &wgpu::ShaderModule, vs, buf, fs, cull| {
            make(Pd {
                l: &l_main,
                vm: m,
                vs,
                buf,
                fm: m,
                fs: Some(fs),
                target: Some((HDR, None)),
                depth: Some((Cf::Greater, true, none)),
                samples: look.samples,
                cull,
            })
        };
        let shade = |vs, buf, fs| {
            make(Pd {
                l: &l_depth,
                vm: &depth,
                vs,
                buf,
                fm: &depth,
                fs,
                target: None,
                depth: Some((Cf::LessEqual, true, none)),
                samples: 1,
                cull: false,
            })
        };
        let full = |fs, target| {
            make(Pd {
                l: &l_post,
                vm: &post,
                vs: "vs",
                buf: &[],
                fm: &post,
                fs: Some(fs),
                target: Some((target, None)),
                depth: None,
                samples: 1,
                cull: false,
            })
        };
        let rings = Self::rings(&dev, look);
        let pipes = Pipes {
            // coarser rings give way to finer ones where they overlap
            terrain: (0..rings.len())
                .map(|l| {
                    make(Pd {
                        l: &l_main,
                        vm: &surface,
                        vs: "vs_terrain",
                        buf: &v_ring,
                        fm: &surface,
                        fs: Some("fs_terrain"),
                        target: Some((HDR, None)),
                        depth: Some((
                            Cf::Greater,
                            true,
                            wgpu::DepthBiasState {
                                constant: -(l as i32) * 2,
                                slope_scale: -(l as f32) * 0.6,
                                clamp: 0.0,
                            },
                        )),
                        samples: look.samples,
                        cull: true,
                    })
                })
                .collect(),
            snow: solid(&surface, "vs_static", &v_static, "fs_snow", true),
            stuff: solid(&surface, "vs_static", &v_static, "fs_mat", false),
            skin: solid(&surface, "vs_bones", &v_skin, "fs_mat", true),
            folk: solid(&surface, "vs_folk", &v_skin, "fs_folk", false),
            machine: solid(&surface, "vs_static", &v_static, "fs_machine", false),
            glass: make(Pd {
                l: &l_main,
                vm: &surface,
                vs: "vs_static",
                buf: &v_static,
                fm: &surface,
                fs: Some("fs_glass"),
                target: Some((HDR, over)),
                depth: Some((Cf::Greater, false, none)),
                samples: look.samples,
                cull: false,
            }),
            inst: solid(&surface, "vs_inst", &v_inst, "fs_snow", true),
            land: [
                solid(&surface, "vs_land", &v_land, "fs_needle", false),
                solid(&surface, "vs_land", &v_land, "fs_mat", true),
                solid(&surface, "vs_land", &v_land, "fs_snow", true),
            ],
            sky: make(Pd {
                l: &l_main,
                vm: &surface,
                vs: "vs_sky",
                buf: &[],
                fm: &surface,
                fs: Some("fs_sky"),
                target: Some((HDR, None)),
                depth: Some((Cf::GreaterEqual, false, none)),
                samples: look.samples,
                cull: false,
            }),
            grain: solid(&powder, "vs_grain", &v_pt, "fs_grain", false),
            flow: solid(&powder, "vs_flow", &v_pt, "fs_grain", false),
            flake: make(Pd {
                l: &l_main,
                vm: &powder,
                vs: "vs_flake",
                buf: &v_pt,
                fm: &powder,
                fs: Some("fs_flake"),
                target: Some((HDR, over)),
                depth: Some((Cf::Greater, false, none)),
                samples: look.samples,
                cull: false,
            }),
            mist: make(Pd {
                l: &l_main,
                vm: &powder,
                vs: "vs_mist",
                buf: &v_pt,
                fm: &powder,
                fs: Some("fs_mist"),
                target: Some((HDR, over)),
                depth: None,
                samples: 1,
                cull: false,
            }),
            ice: make(Pd {
                l: &l_main,
                vm: &surface,
                vs: "vs_static",
                buf: &v_static,
                fm: &surface,
                fs: Some("fs_ice"),
                target: Some((HDR, None)),
                depth: Some((Cf::Greater, true, none)),
                samples: 1,
                cull: true,
            }),
            d_static: shade("vs_static", &v_static, None),
            d_skin: shade("vs_bones", &v_skin, None),
            d_inst: shade("vs_inst", &v_inst, None),
            d_land: [
                shade("vs_land", &v_land, Some("fs_needle_depth")),
                shade("vs_land", &v_land, None),
                shade("vs_land", &v_land, None),
            ],
            resolve: dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("distance"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &resolve,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &resolve,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::TextureFormat::R32Float.into())],
                }),
                multiview_mask: None,
                cache: None,
            }),
            ao: full("fs_ao", wgpu::TextureFormat::R8Unorm),
            blur: full("fs_blur", wgpu::TextureFormat::R8Unorm),
            down: full("fs_down", HDR),
            copy: full("fs_copy", HDR),
            fin: full("fs_final", out),
            light_glow: dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("cs_light_glow"),
                layout: Some(&pl(&[Some(&light_glow_l)])),
                module: &light_glow_mod,
                entry_point: Some("cs_light_glow"),
                compilation_options: Default::default(),
                cache: None,
            }),
        };

        let buffer = |size, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let sampler = |f, compare| {
            dev.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: f,
                min_filter: f,
                compare,
                ..Default::default()
            })
        };
        let (lin, cmp) = (
            sampler(wgpu::FilterMode::Linear, None),
            sampler(wgpu::FilterMode::Linear, Some(Cf::LessEqual)),
        );
        let grid = snow.f.g;
        let sampled = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let height = tex(
            &dev,
            grid.gn as u32,
            grid.gn as u32,
            wgpu::TextureFormat::R32Float,
            1,
            sampled,
        );
        let cover = tex(&dev, grid.gn as u32, grid.gn as u32, HDR, 1, sampled);
        let light_glow = tex(
            &dev,
            grid.gn as u32,
            grid.gn as u32,
            wgpu::TextureFormat::Rgba8Unorm,
            1,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        );
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let height_v = view(&height);
        let cover_v = view(&cover);
        let light_glow_v = view(&light_glow);
        let lg_step = (size_of::<LgParams>() as u32)
            .next_multiple_of(dev.limits().min_uniform_buffer_offset_alignment);
        let light_glow_u = buffer(
            lg_step as u64 * crate::field::MAX_LG_RECTS as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let light_glow_g = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &light_glow_l,
            entries: &[
                bind(
                    0,
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &light_glow_u,
                        offset: 0,
                        size: std::num::NonZeroU64::new(size_of::<LgParams>() as u64),
                    }),
                ),
                bind(1, wgpu::BindingResource::TextureView(&height_v)),
                bind(2, wgpu::BindingResource::TextureView(&light_glow_v)),
            ],
        });
        let bones = buffer(64 * 256, wgpu::BufferUsages::STORAGE);
        let globals =
            [0; 3].map(|_| buffer(size_of::<Globals>() as u64, wgpu::BufferUsages::UNIFORM));
        let global_g = [0, 1, 2].map(|i| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layouts.global,
                entries: &[
                    bind(0, globals[i].as_entire_binding()),
                    bind(1, wgpu::BindingResource::TextureView(&height_v)),
                    bind(2, wgpu::BindingResource::TextureView(&cover_v)),
                    bind(3, wgpu::BindingResource::Sampler(&lin)),
                    bind(4, bones.as_entire_binding()),
                    bind(5, wgpu::BindingResource::TextureView(&light_glow_v)),
                ],
            })
        });
        let target = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let shadows = look
            .shadow
            .map(|n| view(&tex(&dev, n, n, DEPTH, 1, target)));
        let (blank, blank_d) = (
            view(&tex(&dev, 1, 1, HDR, 1, target)),
            view(&tex(&dev, 1, 1, wgpu::TextureFormat::R32Float, 1, target)),
        );
        let plain_g = Self::main_group(&dev, &layouts, &shadows, &cmp, &blank, &blank_d);
        let mat_step = (size_of::<Mat>() as u32)
            .next_multiple_of(dev.limits().min_uniform_buffer_offset_alignment);
        let mats = buffer(mat_step as u64 * MATS, wgpu::BufferUsages::UNIFORM);
        let mat_g = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &mat,
            entries: &[bind(
                0,
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &mats,
                    offset: 0,
                    size: std::num::NonZeroU64::new(size_of::<Mat>() as u64),
                }),
            )],
        });
        let post_u = buffer(POST_STEP * 9, wgpu::BufferUsages::UNIFORM);
        let pool = |cap, size| Pool::new(&dev, cap, size);
        let q = snow.detail;
        let mut r = Renderer {
            splat_pool: pool(512, 48),
            grains: pool(q.grains, 32),
            flow: pool(q.particles * 2, 32),
            mist: pool(6000, 32),
            flakes: pool(2600, 32),
            lump_pools: (0..7 * SHAPES).map(|_| pool(1200, 48)).collect(),
            light: Light::golden(),
            water_level: None,
            pipes,
            layouts,
            globals,
            global_g,
            bones,
            height,
            snow: cover,
            light_glow,
            light_glow_u,
            light_glow_g,
            lg_step,
            light_ready: false,
            last_sun: Vec3::ZERO,
            lin,
            cmp,
            shadows,
            plain_g,
            mats,
            mat_g,
            mat_step,
            post_u,
            t: None,
            meshes: vec![],
            stands: vec![],
            ice: vec![],
            rings,
            lumps: Default::default(),
            tile_at: 0,
            far_vp: Mat4::IDENTITY,
            frame: 0,
            scratch: vec![],
            frame_scratch: FrameScratch::new(),
            dev,
            queue,
            look,
        };
        r.shapes(snow);
        r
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
    /// Lumps from rounded crumbs to cleaved blocks, each at three resolutions, and the falling flakes.
    fn shapes(&mut self, snow: &mut Snow) {
        for (l, res) in [17, 11, 7].into_iter().enumerate() {
            for k in 0..SHAPES {
                let kf = k as f32;
                let s = |i: f32| {
                    0.72 + 0.5
                        * (((kf as f64 * 12.9 + i as f64 * 78.2).sin() * 43758.5).rem_euclid(1.0))
                            as f32
                };
                let round = k < 3;
                // the browser's blocks are lumps with a few flats; broken snow has plain faces and edges
                let cleaved = !round && self.look.sink > 0.0;
                let (facets, rough, big) = if cleaved {
                    (1.25 + 0.04 * kf, 0.16, 1.22)
                } else if round {
                    (0.15, 0.75, 1.0)
                } else {
                    (0.75 + 0.05 * kf, 0.42, 1.0)
                };
                let m = snow.lump_mesh(
                    if cleaved { res * 3 / 2 } else { res },
                    kf * 3.7 + 1.0,
                    facets,
                    rough,
                    crate::v3(s(1.0), s(2.0) * 0.92, s(3.0)) * big,
                );
                let id = self.mesh(&m);
                self.lumps[l].push(id);
            }
        }
        let mut s = 7u64;
        let mut r = || {
            s = s * 16807 % 2147483647;
            s as f32 / 2147483647.0
        };
        let a: Vec<Pt> = (0..2600)
            .map(|_| Pt {
                a: [r(), r(), r(), r()],
                b: [0.0; 4],
            })
            .collect();
        self.flakes.put(&self.queue, &a);
    }
    /// Nested square rings, each twice as coarse as the one inside it, reaching past the far hills.
    fn rings(dev: &wgpu::Device, look: Look) -> Vec<Ring> {
        let (cell, h) = (look.ground.0, look.ground.1 as i32);
        let levels = (330.0 / (h as f32 * cell)).log2().ceil() as usize;
        let build = |hole: bool| {
            let w = 2 * h + 1;
            let v: Vec<[f32; 2]> = (0..w * w)
                .map(|k| [(k % w - h) as f32, (k / w - h) as f32])
                .collect();
            let mut bl: Vec<Vec<u32>> = vec![vec![]; 16];
            let inner = (h / 2 - 3) as f32;
            for j in 0..2 * h {
                for i in 0..2 * h {
                    if hole
                        && ((i - h) as f32 + 0.5)
                            .abs()
                            .max(((j - h) as f32 + 0.5).abs())
                            < inner
                    {
                        continue;
                    }
                    let (a, b, c, d) = (
                        (j * w + i) as u32,
                        (j * w + i + 1) as u32,
                        ((j + 1) * w + i) as u32,
                        ((j + 1) * w + i + 1) as u32,
                    );
                    let ix = &mut bl[(j * 2 / h * 4 + i * 2 / h) as usize];
                    ix.extend(if (i + j) & 1 == 1 {
                        [a, c, b, b, c, d]
                    } else {
                        [a, c, d, a, d, b]
                    });
                }
            }
            let mut o = 0;
            let mut blocks = vec![];
            for (k, l) in bl.iter().enumerate() {
                if !l.is_empty() {
                    blocks.push((
                        o..o + l.len() as u32,
                        Vec2::new(
                            (k as i32 % 4 * h / 2 - h) as f32,
                            (k as i32 / 4 * h / 2 - h) as f32,
                        ),
                    ));
                }
                o += l.len() as u32;
            }
            let buf = |usage, contents: &[u8]| {
                dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ground ring"),
                    contents,
                    usage,
                })
            };
            Ring {
                grid: buf(wgpu::BufferUsages::VERTEX, cast_slice(&v)),
                index: buf(wgpu::BufferUsages::INDEX, cast_slice(&bl.concat())),
                blocks,
            }
        };
        let (full, ring) = (build(false), build(true));
        let mut out = vec![full];
        out.extend((0..levels).map(|_| Ring {
            grid: ring.grid.clone(),
            index: ring.index.clone(),
            blocks: ring.blocks.clone(),
        }));
        out
    }

    // ---- meshes ----
    pub fn mesh(&mut self, m: &Mesh) -> MeshId {
        self.skinned(&m.v, &m.i, None)
    }
    /// A mesh with four bones (`[u8; 4]`) and weights per vertex.
    pub fn skinned(
        &mut self,
        v: &[f32],
        i: &[u32],
        skin: Option<&[([u8; 4], [f32; 4])]>,
    ) -> MeshId {
        self.meshes.push(None);
        let id = MeshId(self.meshes.len() - 1);
        self.refill(id, v, i);
        if let (Some(s), Some(m)) = (skin, &mut self.meshes[id.0]) {
            let b: Vec<u8> = s
                .iter()
                .flat_map(|(i, w)| {
                    [
                        *i,
                        w[0].to_ne_bytes(),
                        w[1].to_ne_bytes(),
                        w[2].to_ne_bytes(),
                        w[3].to_ne_bytes(),
                    ]
                    .concat()
                })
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
        id
    }
    /// New contents for a mesh that is drawn as [`Paint::Folk`]: places as for [`Self::refill`], and
    /// a colour for each.
    pub fn folk(&mut self, id: MeshId, v: &[f32], i: &[u32], colours: &[[f32; 3]]) {
        self.refill(id, v, i);
        let b: Vec<[f32; 5]> = colours.iter().map(|c| [0.0, c[0], c[1], c[2], 1.0]).collect();
        let size = (b.len() * 20) as u64;
        let Some(m) = &mut self.meshes[id.0] else {
            return;
        };
        if m.skin.as_ref().is_none_or(|s| s.size() < size) {
            m.skin = Some(self.dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("folk"),
                size: size.max(20),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(s) = m.skin.as_ref().filter(|_| size > 0) {
            self.queue.write_buffer(s, 0, cast_slice(&b));
        }
    }
    /// New contents for a mesh; its buffers are kept while they are large enough.
    pub fn refill(&mut self, id: MeshId, v: &[f32], i: &[u32]) {
        let (nv, ni) = ((v.len() * 4) as u64, (i.len() * 4) as u64);
        if self.meshes[id.0]
            .as_ref()
            .is_none_or(|m| m.caps[0] < nv || m.caps[1] < ni)
        {
            let caps = [nv, ni].map(|n| (n + n / 3).next_multiple_of(4).max(64));
            let buf = |size, usage| {
                self.dev.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            self.meshes[id.0] = Some(GpuMesh {
                v: buf(caps[0], wgpu::BufferUsages::VERTEX),
                i: buf(caps[1], wgpu::BufferUsages::INDEX),
                skin: None,
                n: 0,
                caps,
                ball: (Vec3::ZERO, 0.0),
            });
        }
        let Some(m) = &mut self.meshes[id.0] else {
            return;
        };
        m.n = i.len() as u32;
        if m.n > 0 {
            self.queue.write_buffer(&m.v, 0, cast_slice(v));
            self.queue.write_buffer(&m.i, 0, cast_slice(i));
        }
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for p in v.chunks_exact(8) {
            let p = Vec3::new(p[0], p[1], p[2]);
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        m.ball = if v.is_empty() {
            (Vec3::ZERO, 0.0)
        } else {
            ((lo + hi) * 0.5, (hi - lo).length() * 0.5)
        };
    }
    pub fn stand(&mut self, d: StandDesc) -> usize {
        let buf = |c: &[u8]| {
            self.dev
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("stand"),
                    contents: c,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                })
        };
        let spans = d
            .spans
            .iter()
            .map(|s| {
                let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
                for i in &d.inst[s.start as usize..s.end as usize] {
                    let p = Vec3::new(i.pr[0], i.pr[1], i.pr[2]);
                    (lo, hi) = (lo.min(p), hi.max(p));
                }
                if hi.y - lo.y < 1.0 {
                    hi.y += 14.0; // a trunk is one instance as tall as its tree
                }
                (s.clone(), (lo + hi) * 0.5, (hi - lo).length() * 0.5 + 1.6)
            })
            .collect();
        self.stands.push(Stand {
            mesh: d.mesh,
            kind: d.kind,
            inst: buf(cast_slice(&d.inst)),
            base: buf(cast_slice(&d.base)),
            spans,
            mat: d.mat,
            far: d.far,
        });
        self.stands.len() - 1
    }
    pub fn stand_set(&self, stand: usize, i: usize, v: Inst) {
        self.queue
            .write_buffer(&self.stands[stand].inst, (i * 48) as u64, bytes_of(&v));
    }
    pub fn hang_ice(&mut self, m: MeshId) {
        self.ice.push(m);
    }

    // ---- per frame ----
    /// Bring snow that moved to the graphics card, tile by tile: what moved first, then a share of the rest.
    /// Populates `self.frame_scratch.height_runs` with horizontal tile runs `[x, y, w, h]` whose height changed (dirty level != 2).
    fn upload_ground(&mut self, s: &mut Snow) {
        let nt = s.f.g.nt;
        let gn = s.f.g.gn;
        let all = s.f.dirty.iter().filter(|d| **d != 0).count();
        let whole = all * 2 > nt * nt;
        self.frame_scratch.tile_todo.clear();
        self.frame_scratch.height_runs.clear();
        for lv in [1, 3, 2] {
            let max = if whole || lv != 2 {
                usize::MAX
            } else {
                96 * (nt / 64).pow(2)
            };
            let mut n = 0;
            for q in 0..nt * nt {
                let t = (self.tile_at + q) % (nt * nt);
                if n < max && s.f.dirty[t] == lv {
                    self.frame_scratch.tile_todo.push(t);
                    n += 1;
                }
            }
        }
        if self.frame_scratch.tile_todo.is_empty() {
            return;
        }
        self.tile_at = self.frame_scratch.tile_todo.last().map_or(0, |t| t + 1) % (nt * nt);
        self.frame_scratch.height_todo.clear();
        for &t in &self.frame_scratch.tile_todo {
            if s.f.dirty[t] != 2 {
                self.frame_scratch.height_todo.push(t);
            }
            s.f.used[t] |= (s.f.dirty[t] == 1) as u8;
            s.f.dirty[t] = 0;
        }
        // neighbouring tiles of a row travel together
        fn merge_runs(tiles: &mut [usize], nt: usize, runs: &mut Vec<(usize, usize)>) {
            tiles.sort_unstable();
            runs.clear();
            for &t in tiles.iter() {
                match runs.last_mut() {
                    Some((a, n)) if *a + *n == t && t % nt != 0 => *n += 1,
                    _ => runs.push((t, 1)),
                }
            }
        }
        merge_runs(
            &mut self.frame_scratch.height_todo,
            nt,
            &mut self.frame_scratch.tile_runs,
        );
        for &(t, n) in &self.frame_scratch.tile_runs {
            self.frame_scratch.height_runs.push([
                (t % nt * TILE) as u32,
                (t / nt * TILE) as u32,
                (n * TILE) as u32,
                TILE as u32,
            ]);
        }
        merge_runs(
            &mut self.frame_scratch.tile_todo,
            nt,
            &mut self.frame_scratch.tile_runs,
        );
        for &(t, n) in &self.frame_scratch.tile_runs {
            let (x, z, w) = (t % nt * TILE, t / nt * TILE, n * TILE);
            let put = |tx: &wgpu::Texture, b: &[u8], size: usize| {
                let origin = wgpu::Origin3d {
                    x: x as u32,
                    y: z as u32,
                    z: 0,
                };
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: tx,
                        mip_level: 0,
                        origin,
                        aspect: wgpu::TextureAspect::All,
                    },
                    b,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some((w * size) as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: w as u32,
                        height: TILE as u32,
                        depth_or_array_layers: 1,
                    },
                );
            };
            self.scratch.clear();
            for j in z..z + TILE {
                for k in j * gn + x..j * gn + x + w {
                    self.scratch
                        .extend_from_slice(&(s.f.ground[k] + s.f.h[k]).to_ne_bytes());
                }
            }
            put(&self.height, &self.scratch, 4);
            self.scratch.clear();
            for j in z..z + TILE {
                for k in j * gn + x..j * gn + x + w {
                    // water above nothing, crust below
                    let wet = s.f.wet_channel(k);
                    for v in [s.f.h[k], s.f.rho[k] * (1.0 / 917.0), s.f.loose[k], wet] {
                        self.scratch
                            .extend_from_slice(&crate::field::half(v).to_ne_bytes());
                    }
                }
            }
            put(&self.snow, &self.scratch, 8);
        }
    }
    /// Deal the lumps out per camera: only those it can see, each as fine as its size on screen asks for.
    fn deal_lumps(&mut self, s: &Snow, f: &Frame, pl: &[Vec4; 6], pix: f32) {
        self.frame_scratch.pack_lumps(
            s,
            f.eye,
            f.near,
            self.light.sun,
            self.look.shadow,
            pl,
            pix,
        );
        for (p, a) in self
            .lump_pools
            .iter_mut()
            .zip(self.frame_scratch.lump_buckets.iter())
        {
            p.put(&self.queue, a);
        }
    }
    fn deal_powder(&mut self, s: &Snow) {
        self.frame_scratch.pack_powder(s);
        self.grains.put(&self.queue, &self.frame_scratch.grains);
        self.mist.put(&self.queue, &self.frame_scratch.mist);
        self.flow.put(&self.queue, &self.frame_scratch.flow);
    }
    /// View and projection of a sun camera, snapped to whole texels so shadow edges do not crawl.
    fn sun_cam(&self, c: Vec3, ext: f32, size: u32) -> Mat4 {
        let s = self.light.sun;
        let view = rh::view::look_at_mat4(c + s * 60.0, c, Vec3::Y);
        let tx = 2.0 * ext / size as f32;
        let q = view.transform_point3(Vec3::ZERO);
        let snap = |a: f32| (a / tx).round() * tx - a;
        rh::proj::directx::orthographic(-ext, ext, -ext, ext, 1.0, 120.0)
            * Mat4::from_translation(Vec3::new(snap(q.x), snap(q.y), 0.0))
            * view
    }
    fn targets(&mut self, w: u32, h: u32) {
        if self.t.as_ref().is_some_and(|t| t.w == w && t.h == h) {
            return;
        }
        let dev = &self.dev;
        use wgpu::TextureUsages as U;
        let used = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
        let mk = |w, h, f, s| tex(dev, w, h, f, s, used).create_view(&Default::default());
        let (w2, h2) = ((w / 2).max(1), (h / 2).max(1));
        let r8 = wgpu::TextureFormat::R8Unorm;
        let (hdr, behind, dist, mist) = (
            mk(w, h, HDR, 1),
            mk(w, h, HDR, 1),
            mk(w, h, wgpu::TextureFormat::R32Float, 1),
            mk(w2, h2, HDR, 1),
        );
        let (color, depth) = (
            tex(dev, w, h, HDR, self.look.samples, U::RENDER_ATTACHMENT)
                .create_view(&Default::default()),
            mk(w, h, DEPTH, self.look.samples),
        );
        let ao = [mk(w2, h2, r8, 1), mk(w2, h2, r8, 1)];
        let bloom: Vec<_> = (0..4)
            .map(|i| ((w >> (i + 1)).max(2), (h >> (i + 1)).max(2)))
            .map(|(w, h)| (mk(w, h, HDR, 1), w, h))
            .collect();
        let blank = mk(1, 1, HDR, 1);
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
        let none = [&blank; 5];
        // 0 copy of the picture for the ice to look through, 1 contact shadow, 2 its blur, 3 to 6 bloom, 7 the finish
        let mut groups = vec![
            post(&hdr, none),
            post(&blank, none),
            post(&ao[0], none),
            post(&hdr, none),
        ];
        groups.extend((0..3).map(|i| post(&bloom[i].0, none)));
        groups.push(post(
            &hdr,
            [&ao[1], &bloom[1].0, &bloom[2].0, &bloom[3].0, &mist],
        ));
        let resolve = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipes.resolve.get_bind_group_layout(0),
            entries: &[
                bind(0, TextureView(&depth)),
                bind(
                    1,
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.post_u,
                        offset: POST_STEP * 8,
                        size: std::num::NonZeroU64::new(16),
                    }),
                ),
            ],
        });
        let scene_g =
            Self::main_group(dev, &self.layouts, &self.shadows, &self.cmp, &behind, &dist);
        self.t = Some(Targets {
            w,
            h,
            color,
            depth,
            hdr,
            dist,
            behind,
            ice: mk(w, h, DEPTH, 1),
            mist,
            ao,
            bloom,
            scene_g,
            post: groups,
            resolve,
        });
    }

    /// Draw one frame of `snow` into `out`, `w` by `h` pixels.
    pub fn render(&mut self, snow: &mut Snow, f: &Frame, out: &wgpu::TextureView, w: u32, h: u32) {
        self.targets(w, h);
        self.upload_ground(snow);
        let (zn, zf) = (0.03, 700.0);
        let aspect = w as f32 / h as f32;
        let view = Mat4::from_rotation_translation(f.turn, f.eye).inverse();
        let proj = rh::proj::directx::perspective(f.fov, aspect, zf, zn); // near and far swapped: most precision far away
        let vp = proj * view;
        let pix = h as f32 * 0.5 * proj.y_axis.y;
        let pl = planes(&(rh::proj::directx::perspective(f.fov, aspect, zn, zf) * view));
        self.deal_lumps(snow, f, &pl, pix);
        self.deal_powder(snow);
        let sh_n = self.sun_cam(f.near.0, f.near.1, self.look.shadow[0]);
        // the wide map changes slowly: every third frame is enough
        let far_now = self.frame.is_multiple_of(3);
        if far_now {
            self.far_vp = self.sun_cam(Vec3::Y, 24.0, self.look.shadow[1]);
        }
        self.frame += 1;
        let (l, g, t) = (&self.light, snow.f.g, f.time);
        let v4 = |v: Vec3, w: f32| v.extend(w);
        let mut u = Globals {
            view,
            proj,
            vp,
            sh_n,
            sh_f: self.far_vp,
            cam: v4(f.eye, t),
            sun: v4(l.sun, f.wet),
            sun_c: v4(l.sun_c, l.fog_density),
            sky_c: v4(l.sky, 0.0),
            hor_c: v4(l.horizon, 0.0),
            bounce_c: v4(l.bounce, 0.0),
            fog_c: v4(l.fog, 0.0),
            lamp: f.lamps.map(|l| v4(l.0, l.1)),
            lamp_c: f.lamps.map(|l| v4(l.2, 0.0)),
            res: Vec4::new(w as f32, h as f32, zn, zf),
            ground: Vec4::new(g.gn as f32, g.cell, g.half, snow.detail.split as f32),
            tex: Vec4::new(self.water_level.unwrap_or_default(), self.water_level.is_some() as u8 as f32, pix, self.look.taps as f32),
            flake: Vec4::ZERO,
            flake_wind: v4(f.flake_wind, 0.75),
            wake: f.wake,
            mark: f.mark,
            cab: f.cab,
        };
        self.queue.write_buffer(&self.globals[0], 0, bytes_of(&u));
        for (i, m) in [(1, sh_n), (2, self.far_vp)] {
            u.vp = m;
            self.queue.write_buffer(&self.globals[i], 0, bytes_of(&u));
        }
        if !f.bones.is_empty() {
            self.queue
                .write_buffer(&self.bones, 0, cast_slice(&f.bones));
        }
        // materials: rings, stands, lumps, splats, ice, then the draws
        self.frame_scratch.mats.clear();
        for l in 0..self.rings.len() {
            let s = self.look.ground.0 * (1 << l) as f32;
            let c = |a: f32| (a / (2.0 * s)).round() * 2.0 * s;
            self.frame_scratch.mats.push(Mat {
                grid: Vec4::new(c(f.eye.x), c(f.eye.z), s, self.look.ground.1 as f32),
                ..Zeroable::zeroed()
            });
        }
        let stand0 = self.frame_scratch.mats.len();
        self.frame_scratch
            .mats
            .extend(self.stands.iter().map(|s| s.mat));
        let lump0 = self.frame_scratch.mats.len();
        self.frame_scratch.mats.extend([
            Mat::snow(0.24, 0.30, 1.0, self.look.sink),
            Mat::snow(0.30, 0.22, 1.0, 0.0),
            Mat::snow(0.0, 0.0, 0.0, 0.0),
        ]);
        let draw0 = self.frame_scratch.mats.len();
        self.frame_scratch
            .mats
            .extend(f.draws.iter().take(MATS as usize - draw0).map(|d| d.mat));
        self.scratch.clear();
        self.scratch
            .resize(self.frame_scratch.mats.len() * self.mat_step as usize, 0);
        for (c, m) in self
            .scratch
            .chunks_mut(self.mat_step as usize)
            .zip(&self.frame_scratch.mats)
        {
            c[..size_of::<Mat>()].copy_from_slice(bytes_of(m));
        }
        self.queue.write_buffer(&self.mats, 0, &self.scratch);
        self.frame_scratch.splats.clear();
        self.frame_scratch.spans.clear();
        for (m, a) in &f.splats {
            let o = self.frame_scratch.splats.len() as u32;
            self.frame_scratch.splats.extend_from_slice(a);
            self.frame_scratch
                .spans
                .push((*m, o..self.frame_scratch.splats.len() as u32));
        }
        self.splat_pool.put(&self.queue, &self.frame_scratch.splats);

        let Some(tg) = &self.t else { return };
        let lens = Vec4::new(zn, zf, 1.0 / proj.x_axis.x, 1.0 / proj.y_axis.y);
        let mut posts = [0u8; (POST_STEP * 9) as usize];
        for i in 0..8usize {
            let src = if (4..7).contains(&i) {
                (tg.bloom[i - 4].1, tg.bloom[i - 4].2)
            } else {
                (w, h)
            };
            let p = Post {
                size: Vec4::new(w as f32, h as f32, src.0 as f32, src.1 as f32),
                lens,
                grade: Vec4::new(l.exposure, 0.45, 0.5, 1.06),
                focus: Vec4::new(f.focus.0, f.focus.1, t, 0.09),
                mood: Vec4::new(f.hurt, 0.0, (i == 3) as u32 as f32, 0.0),
            };
            let o = i * POST_STEP as usize;
            posts[o..o + size_of::<Post>()].copy_from_slice(bytes_of(&p));
        }
        let o = (POST_STEP * 8) as usize;
        posts[o..o + 16].copy_from_slice(bytes_of(&lens));
        self.queue.write_buffer(&self.post_u, 0, &posts);

        let mut enc = self.dev.create_command_encoder(&Default::default());
        // ---- precomputed dirty-rect snow light + glow ----
        let lg_rects = if !self.light_ready || (self.light.sun - self.last_sun).length_squared() > 1e-6 {
            self.light_ready = true;
            self.last_sun = self.light.sun;
            vec![crate::field::DirtyRect {
                x0: 0,
                y0: 0,
                x1: g.gn as u32,
                y1: g.gn as u32,
            }]
        } else {
            crate::field::expand_light_rects(
                &self.frame_scratch.height_runs,
                g.gn,
                g.cell,
                [self.light.sun.x, self.light.sun.y, self.light.sun.z],
                LIGHT_GLOW_REACH,
            )
        };
        if !lg_rects.is_empty() {
            self.scratch.clear();
            self.scratch
                .resize(lg_rects.len() * self.lg_step as usize, 0);
            for (k, r) in lg_rects.iter().enumerate() {
                let p = LgParams {
                    rect: [r.x0, r.y0, r.width(), r.height()],
                    grid: [g.gn as f32, g.cell, g.half, LIGHT_GLOW_REACH],
                    sun: [self.light.sun.x, self.light.sun.y, self.light.sun.z, 0.0],
                };
                let o = k * self.lg_step as usize;
                self.scratch[o..o + size_of::<LgParams>()].copy_from_slice(bytes_of(&p));
            }
            self.queue.write_buffer(&self.light_glow_u, 0, &self.scratch);
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("light_glow"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.pipes.light_glow);
            for (k, r) in lg_rects.iter().enumerate() {
                cp.set_bind_group(0, &self.light_glow_g, &[k as u32 * self.lg_step]);
                cp.dispatch_workgroups(r.width().div_ceil(8), r.height().div_ceil(8), 1);
            }
        }
        let mesh = |id: MeshId| self.meshes[id.0].as_ref().filter(|m| m.n > 0);
        let step = self.mat_step;
        // ---- shadows ----
        for (k, cam) in [sh_n, self.far_vp].into_iter().enumerate() {
            if k == 1 && !far_now {
                continue;
            }
            let pl = planes(&cam);
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sun"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadows[k],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            p.set_bind_group(0, &self.global_g[k + 1], &[]);
            self.pass_stands(&mut p, &self.pipes.d_land, stand0, &pl, true);
            p.set_pipeline(&self.pipes.d_inst);
            p.set_bind_group(2, &self.mat_g, &[lump0 as u32 * step]);
            let sets: &[usize] = if k == 0 { &[3, 4, 5] } else { &[6] };
            for l in sets {
                self.pass_lumps(&mut p, *l);
            }
            self.pass_splats(&mut p, &self.frame_scratch.spans);
            for paint in [Paint::Snow, Paint::Skin] {
                p.set_pipeline(if paint == Paint::Skin {
                    &self.pipes.d_skin
                } else {
                    &self.pipes.d_static
                });
                for (i, d) in
                    f.draws.iter().enumerate().filter(|(_, d)| {
                        d.cast && (d.paint == Paint::Skin) == (paint == Paint::Skin)
                    })
                {
                    self.pass_draw(&mut p, d, (draw0 + i) as u32 * step, &pl);
                }
            }
        }
        // ---- the picture ----
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("picture"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &tg.color,
                    depth_slice: None,
                    resolve_target: Some(&tg.hdr),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &tg.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            p.set_bind_group(0, &self.global_g[0], &[]);
            p.set_bind_group(1, &self.plain_g, &[]);
            // near things first, so the ground behind them is not shaded
            for paint in [Paint::Skin, Paint::Folk, Paint::Machine, Paint::Stuff, Paint::Snow] {
                p.set_pipeline(match paint {
                    Paint::Skin => &self.pipes.skin,
                    Paint::Folk => &self.pipes.folk,
                    Paint::Machine => &self.pipes.machine,
                    Paint::Glass => &self.pipes.glass,
                    Paint::Stuff => &self.pipes.stuff,
                    Paint::Snow => &self.pipes.snow,
                });
                for (i, d) in f
                    .draws
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| d.show && d.paint == paint)
                {
                    self.pass_draw(&mut p, d, (draw0 + i) as u32 * step, &pl);
                }
            }
            p.set_pipeline(&self.pipes.inst);
            p.set_bind_group(2, &self.mat_g, &[lump0 as u32 * step]);
            for l in 0..3 {
                self.pass_lumps(&mut p, l);
            }
            p.set_bind_group(2, &self.mat_g, &[(lump0 as u32 + 1) * step]);
            self.pass_splats(&mut p, &self.frame_scratch.spans);
            for (pool, pipe, n) in [
                (&self.grains, &self.pipes.grain, 6),
                (&self.flow, &self.pipes.flow, 42),
            ] {
                if pool.n > 0 {
                    p.set_pipeline(pipe);
                    p.set_vertex_buffer(0, pool.buf.slice(..));
                    p.draw(0..n, 0..pool.n);
                }
            }
            for (l, r) in self.rings.iter().enumerate() {
                let s = self.look.ground.0 * (1 << l) as f32;
                p.set_pipeline(&self.pipes.terrain[l]);
                p.set_bind_group(2, &self.mat_g, &[l as u32 * step]);
                p.set_vertex_buffer(0, r.grid.slice(..));
                p.set_index_buffer(r.index.slice(..), wgpu::IndexFormat::Uint32);
                let (c, side) = (
                    self.frame_scratch.mats[l].grid,
                    self.look.ground.1 as f32 * 0.5 * s,
                );
                let far = if s > 0.1 { 90.0 } else { 14.0 };
                for (ix, q) in &r.blocks {
                    let mid =
                        Vec3::new(c.x + q.x * s + side * 0.5, 0.0, c.y + q.y * s + side * 0.5);
                    if self.box_seen(
                        &pl,
                        mid,
                        Vec3::new(side * 0.5 + 2.0 * s, far, side * 0.5 + 2.0 * s),
                    ) {
                        p.draw_indexed(ix.clone(), 0, 0..1);
                    }
                }
            }
            self.pass_stands(&mut p, &self.pipes.land, stand0, &pl, false);
            p.set_bind_group(2, &self.mat_g, &[lump0 as u32 * step]);
            p.set_pipeline(&self.pipes.sky);
            p.draw(0..3, 0..1);
            p.set_pipeline(&self.pipes.glass);
            for (i, d) in f.draws.iter().enumerate().filter(|(_, d)| d.show && d.paint == Paint::Glass) {
                self.pass_draw(&mut p, d, (draw0 + i) as u32 * step, &pl);
            }
            p.set_bind_group(2, &self.mat_g, &[lump0 as u32 * step]);
            p.set_pipeline(&self.pipes.flake);
            p.set_vertex_buffer(0, self.flakes.buf.slice(..));
            p.draw(0..6, 0..self.flakes.n);
        }
        let pass = |enc: &mut wgpu::CommandEncoder,
                    view: &wgpu::TextureView,
                    pipe: &wgpu::RenderPipeline,
                    k: usize| {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("finish"),
                color_attachments: &[Some(attach(view, Some(wgpu::Color::BLACK)))],
                ..Default::default()
            });
            p.set_pipeline(pipe);
            p.set_bind_group(0, &tg.post[k], &[k as u32 * POST_STEP as u32]);
            p.draw(0..3, 0..1);
        };
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("distance"),
                color_attachments: &[Some(attach(&tg.dist, Some(wgpu::Color::BLACK)))],
                ..Default::default()
            });
            p.set_pipeline(&self.pipes.resolve);
            p.set_bind_group(0, &tg.resolve, &[]);
            p.draw(0..3, 0..1);
        }
        let mut ice: Vec<_> = self
            .ice
            .iter()
            .filter_map(|i| mesh(*i))
            .filter(|m| sees(&pl, m.ball.0, m.ball.1))
            .collect();
        // Every mesh looks through at the picture as it is before it: the loose block first, then the igloo
        // around it, so a block behind the wall is seen through the wall. The nearest face of all wins.
        ice.sort_by(|a, b| a.ball.1.total_cmp(&b.ball.1));
        for (k, m) in ice.iter().enumerate() {
            pass(&mut enc, &tg.behind, &self.pipes.copy, 0);
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ice"),
                color_attachments: &[Some(attach(&tg.hdr, None))],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &tg.ice,
                    depth_ops: Some(wgpu::Operations {
                        load: if k == 0 {
                            wgpu::LoadOp::Clear(0.0)
                        } else {
                            wgpu::LoadOp::Load
                        },
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            p.set_pipeline(&self.pipes.ice);
            p.set_bind_group(0, &self.global_g[0], &[]);
            p.set_bind_group(1, &tg.scene_g, &[]);
            p.set_bind_group(2, &self.mat_g, &[(lump0 as u32 + 2) * step]);
            p.set_vertex_buffer(0, m.v.slice(..));
            p.set_index_buffer(m.i.slice(..), wgpu::IndexFormat::Uint32);
            p.draw_indexed(0..m.n, 0, 0..1);
        }
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("powder in the air"),
                color_attachments: &[Some(attach(&tg.mist, Some(wgpu::Color::TRANSPARENT)))],
                ..Default::default()
            });
            if self.mist.n > 0 {
                p.set_pipeline(&self.pipes.mist);
                p.set_bind_group(0, &self.global_g[0], &[]);
                p.set_bind_group(1, &tg.scene_g, &[]);
                p.set_bind_group(2, &self.mat_g, &[0]);
                p.set_vertex_buffer(0, self.mist.buf.slice(..));
                p.draw(0..6, 0..self.mist.n);
            }
        }
        pass(&mut enc, &tg.ao[0], &self.pipes.ao, 1);
        pass(&mut enc, &tg.ao[1], &self.pipes.blur, 2);
        for i in 0..4 {
            pass(&mut enc, &tg.bloom[i].0, &self.pipes.down, 3 + i);
        }
        pass(&mut enc, out, &self.pipes.fin, 7);
        self.queue.submit([enc.finish()]);
    }
    fn box_seen(&self, pl: &[Vec4; 6], c: Vec3, e: Vec3) -> bool {
        pl.iter()
            .all(|p| p.truncate().dot(c) + p.w > -p.truncate().abs().dot(e))
    }
    fn pass_draw(&self, p: &mut wgpu::RenderPass<'_>, d: &Draw, mat: u32, pl: &[Vec4; 6]) {
        let Some(m) = self.meshes[d.mesh.0].as_ref().filter(|m| m.n > 0) else {
            return;
        };
        if d.paint != Paint::Skin
            && !sees(
                pl,
                d.mat.model.transform_point3(m.ball.0),
                m.ball.1 * d.mat.model.x_axis.length(),
            )
        {
            return;
        }
        p.set_bind_group(2, &self.mat_g, &[mat]);
        p.set_vertex_buffer(0, m.v.slice(..));
        if let Some(s) = m.skin.as_ref().filter(|_| matches!(d.paint, Paint::Skin | Paint::Folk)) {
            p.set_vertex_buffer(1, s.slice(..));
        }
        p.set_index_buffer(m.i.slice(..), wgpu::IndexFormat::Uint32);
        p.draw_indexed(0..m.n, 0, 0..1);
    }
    fn pass_lumps(&self, p: &mut wgpu::RenderPass<'_>, set: usize) {
        for k in 0..SHAPES {
            let pool = &self.lump_pools[set * SHAPES + k];
            let lod = if set == 6 { 2 } else { set % 3 };
            if let Some(m) = self.meshes[self.lumps[lod][k].0]
                .as_ref()
                .filter(|_| pool.n > 0)
            {
                p.set_vertex_buffer(0, m.v.slice(..));
                p.set_vertex_buffer(1, pool.buf.slice(..));
                p.set_index_buffer(m.i.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..m.n, 0, 0..pool.n);
            }
        }
    }
    fn pass_splats(&self, p: &mut wgpu::RenderPass<'_>, spans: &[(MeshId, Range<u32>)]) {
        for (id, r) in spans {
            if let Some(m) = self.meshes[id.0]
                .as_ref()
                .filter(|_| !r.is_empty() && r.end <= self.splat_pool.n)
            {
                p.set_vertex_buffer(0, m.v.slice(..));
                p.set_vertex_buffer(1, self.splat_pool.buf.slice(..));
                p.set_index_buffer(m.i.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(0..m.n, 0, r.clone());
            }
        }
    }
    fn pass_stands(
        &self,
        p: &mut wgpu::RenderPass<'_>,
        pipes: &[wgpu::RenderPipeline; 3],
        mat0: usize,
        pl: &[Vec4; 6],
        shadow: bool,
    ) {
        for (i, s) in self.stands.iter().enumerate() {
            p.set_pipeline(&pipes[s.kind]);
            p.set_bind_group(2, &self.mat_g, &[(mat0 + i) as u32 * self.mat_step]);
            p.set_vertex_buffer(1, s.inst.slice(..));
            p.set_vertex_buffer(2, s.base.slice(..));
            for (k, (r, c, rad)) in s.spans.iter().enumerate() {
                let far = k >= s.far;
                if shadow && far {
                    continue; // the far forest lies outside both maps
                }
                if let Some(m) = self.meshes[s.mesh[(far || shadow) as usize].0]
                    .as_ref()
                    .filter(|_| far || sees(pl, *c, *rad))
                {
                    p.set_vertex_buffer(0, m.v.slice(..));
                    p.set_index_buffer(m.i.slice(..), wgpu::IndexFormat::Uint32);
                    p.draw_indexed(0..m.n, 0, r.clone());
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

    #[test]
    fn render_frame_scratch_parity_and_reuse() {
        use super::*;
        use crate::{Detail, util::Rng, v3};

        let deal_lumps_b0 =
            |s: &Snow, eye: Vec3, near: (Vec3, f32), sun: Vec3, shadow: [u32; 2], pl: &[Vec4; 6], pix: f32|
             -> Vec<Vec<Inst>> {
                let mut out: Vec<Vec<Inst>> = vec![vec![]; 7 * SHAPES];
                let (near_t, far_t) = (
                    near.1 / shadow[0] as f32 * 1.6,
                    24.0 / shadow[1] as f32 * 1.4,
                );
                for p in &s.d.l {
                    let k = p.shape as usize;
                    if k >= SHAPES {
                        continue;
                    }
                    let c = Vec3::new(p.x.x, p.x.y, p.x.z);
                    let i = Inst {
                        pr: [c.x, c.y, c.z, p.r],
                        q: p.q,
                        s: [1.0, p.plate, 1.0, p.tone],
                    };
                    let r = p.r * 1.5;
                    let size = r * pix / (c.distance(eye) + 1e-3);
                    let l = if size > 30.0 {
                        0
                    } else if size > 9.0 {
                        1
                    } else {
                        2
                    };
                    if size > 0.35 && sees(pl, c, r) {
                        out[l * SHAPES + k].push(i);
                    }
                    if r > near_t {
                        let d = c - near.0;
                        let t = d.dot(sun);
                        if d.length_squared() - t * t < (near.1 * 1.42 + r).powi(2) {
                            out[(3 + l) * SHAPES + k].push(i);
                        }
                    }
                    if r > far_t {
                        out[6 * SHAPES + k].push(i);
                    }
                }
                out
            };

        let mut s = Snow::new(Detail::FINE);
        s.reset(-4.0);
        let eye = Vec3::new(0.0, 1.6, 5.0);
        let near = (Vec3::new(0.0, 0.5, 0.0), 4.0);
        let view = Mat4::from_rotation_translation(Quat::IDENTITY, eye).inverse();
        let proj = rh::proj::directx::perspective(1.0, 16.0 / 9.0, 0.03, 700.0);
        let pl = planes(&(proj * view));
        let pix = 1080.0 * 0.5 * proj.y_axis.y;
        let sun = Light::golden().sun;
        let shadow = Look::FINE.shadow;

        let mut fs = FrameScratch::new();
        // 1. Degenerate empty scene
        fs.pack_lumps(&s, eye, near, sun, shadow, &pl, pix);
        fs.pack_powder(&s);
        assert!(fs.lump_buckets.iter().all(|b| b.is_empty()));
        assert!(fs.grains.is_empty() && fs.mist.is_empty() && fs.flow.is_empty());

        // 2. Dense scene parity
        let mut rng = Rng(0x5555_aaaa);
        for k in 0..800 {
            let r = 0.006 + 0.07 * rng.f();
            s.d.lump(
                v3(rng.s() * 8.0, 0.2 + rng.f() * 3.0, rng.s() * 8.0 - 4.0),
                v3(0.0, 0.0, 0.0),
                r,
                0.05,
                0.8,
                if k % 4 == 0 { 0.45 } else { 1.0 },
            );
        }
        for k in 0..1200 {
            s.d.grain(
                v3(rng.s() * 5.0, 0.4 + rng.f(), rng.s() * 5.0),
                v3(rng.s(), rng.s(), rng.s()),
                0.004,
                0.0001,
                2.0,
                k % 5 == 0,
            );
        }
        s.b[0].dx = 0.04;
        for _ in 0..256 {
            s.b[0].p.push(crate::mpm::Particle {
                x: v3(rng.s(), 0.5 + rng.f(), rng.s()),
                v: v3(rng.s(), rng.s(), rng.s()),
                c: [0.0; 9],
                f: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                kg: 0.001,
                vol: 3e-6,
                m: 1.0,
                weak: 0.8,
                still: 0.0,
                dens: 260.0,
            });
        }
        fs.pack_lumps(&s, eye, near, sun, shadow, &pl, pix);
        fs.pack_powder(&s);
        let ref_lumps = deal_lumps_b0(&s, eye, near, sun, shadow, &pl, pix);
        for (k, (a, b)) in ref_lumps.iter().zip(fs.lump_buckets.iter()).enumerate() {
            assert_eq!(cast_slice::<Inst, u8>(a), cast_slice::<Inst, u8>(b), "bucket {k}");
        }
        assert_eq!(fs.grains.len() + fs.mist.len(), s.d.g.len());
        assert_eq!(fs.flow.len(), 256);

        // 3. Multi-frame reuse: dense -> empty -> dense must leave zero stale entries
        s.d.l.clear();
        s.d.g.clear();
        s.b[0].p.clear();
        fs.pack_lumps(&s, eye, near, sun, shadow, &pl, pix);
        fs.pack_powder(&s);
        assert!(fs.lump_buckets.iter().all(|b| b.is_empty()));
        assert!(fs.grains.is_empty() && fs.mist.is_empty() && fs.flow.is_empty());
    }

    #[test]
    #[ignore]
    fn bench_w12b_render_deal_b0() {
        use super::*;
        use crate::{Detail, util::Rng, v3};
        use std::hint::black_box;
        use std::time::Instant;

        let mut s = Snow::new(Detail::FINE);
        s.reset(-4.0);
        let mut rng = Rng(0x7777_1111);
        for k in 0..2400 {
            let r = 0.008 + 0.08 * rng.f();
            let x = v3(rng.s() * 8.0, 0.2 + rng.f() * 3.0, rng.s() * 8.0 - 4.0);
            s.d.lump(x, v3(0.0, 0.0, 0.0), r, 0.05, 0.8, if k % 4 == 0 { 0.45 } else { 1.0 });
        }
        for k in 0..6000 {
            let x = v3(rng.s() * 6.0, 0.3 + rng.f() * 2.5, rng.s() * 6.0 - 3.0);
            s.d.grain(x, v3(rng.s(), rng.s(), rng.s()), 0.004, 0.0001, 2.0, k % 6 == 0);
        }
        // Also populate 2,000 MPM flow particles so deal_powder measures grains + mist + flow
        s.b[0].dx = 0.04;
        for _ in 0..2000 {
            s.b[0].p.push(crate::mpm::Particle {
                x: v3(rng.s() * 1.5, 0.5 + rng.f(), rng.s() * 1.5),
                v: v3(rng.s(), rng.s(), rng.s()),
                c: [0.0; 9],
                f: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                kg: 0.001,
                vol: 3e-6,
                m: 1.0,
                weak: 0.8,
                still: 0.0,
                dens: 260.0,
            });
        }
        let mut f = Frame::default();
        f.eye = Vec3::new(0.0, 1.6, 5.0);
        f.turn = Quat::IDENTITY;
        f.fov = 1.0;
        f.near = (Vec3::new(0.0, 0.5, 0.0), 4.0);
        let view = Mat4::from_rotation_translation(f.turn, f.eye).inverse();
        let proj = rh::proj::directx::perspective(f.fov, 16.0 / 9.0, 0.03, 700.0);
        let pl = planes(&(proj * view));
        let pix = 1080.0 * 0.5 * proj.y_axis.y;
        let sun = Light::golden().sun;
        let shadow = Look::FINE.shadow;

        let deal_lumps_b0 = |s: &Snow, f: &Frame, pl: &[Vec4; 6], pix: f32| -> Vec<Vec<Inst>> {
            let mut out: Vec<Vec<Inst>> = vec![vec![]; 7 * SHAPES];
            let (near_t, far_t) = (
                f.near.1 / shadow[0] as f32 * 1.6,
                24.0 / shadow[1] as f32 * 1.4,
            );
            for p in &s.d.l {
                let k = p.shape as usize;
                let c = Vec3::new(p.x.x, p.x.y, p.x.z);
                let i = Inst {
                    pr: [c.x, c.y, c.z, p.r],
                    q: p.q,
                    s: [1.0, p.plate, 1.0, p.tone],
                };
                let r = p.r * 1.5;
                let size = r * pix / (c.distance(f.eye) + 1e-3);
                let l = if size > 30.0 {
                    0
                } else if size > 9.0 {
                    1
                } else {
                    2
                };
                if size > 0.35 && sees(pl, c, r) {
                    out[l * SHAPES + k].push(i);
                }
                if r > near_t {
                    let d = c - f.near.0;
                    let t = d.dot(sun);
                    if d.length_squared() - t * t < (f.near.1 * 1.42 + r).powi(2) {
                        out[(3 + l) * SHAPES + k].push(i);
                    }
                }
                if r > far_t {
                    out[6 * SHAPES + k].push(i);
                }
            }
            out
        };
        let deal_powder_b0 = |s: &Snow| -> (Vec<Pt>, Vec<Pt>, Vec<Pt>) {
            let (mut grains, mut mist) = (Vec::with_capacity(s.d.g.len()), vec![]);
            for p in &s.d.g {
                let a = |r: f32, b: f32| Pt {
                    a: [p.x.x, p.x.y, p.x.z, r],
                    b: [p.v.x, p.v.y, p.v.z, b],
                };
                if p.mist {
                    let (r, o) = p.puff();
                    mist.push(a(r, o));
                } else {
                    grains.push(a(p.r, 1.0));
                }
            }
            let mut flow = Vec::with_capacity(s.flowing());
            for b in &s.b {
                flow.extend(b.p.iter().map(|p| Pt {
                    a: [p.x.x, p.x.y, p.x.z, b.dx * 0.5],
                    b: [p.v.x, p.v.y, p.v.z, p.dens],
                }));
            }
            (grains, mist, flow)
        };

        // Warmup
        let mut fs = FrameScratch::new();
        for _ in 0..20 {
            black_box(deal_lumps_b0(black_box(&s), &f, &pl, pix));
            black_box(deal_powder_b0(black_box(&s)));
            fs.pack_lumps(black_box(&s), f.eye, f.near, sun, shadow, &pl, pix);
            fs.pack_powder(black_box(&s));
            black_box(&fs);
        }

        // Exact bit-for-bit parity check B0 vs FrameScratch
        let ref_lumps = deal_lumps_b0(&s, &f, &pl, pix);
        let (ref_g, ref_m, ref_fl) = deal_powder_b0(&s);
        fs.pack_lumps(&s, f.eye, f.near, sun, shadow, &pl, pix);
        fs.pack_powder(&s);
        for (k, (a, b)) in ref_lumps.iter().zip(fs.lump_buckets.iter()).enumerate() {
            assert_eq!(a.len(), b.len(), "lump bucket {k} len mismatch");
            assert_eq!(cast_slice::<Inst, u8>(a), cast_slice::<Inst, u8>(b), "lump bucket {k} bytes mismatch");
        }
        assert_eq!(cast_slice::<Pt, u8>(&ref_g), cast_slice::<Pt, u8>(&fs.grains));
        assert_eq!(cast_slice::<Pt, u8>(&ref_m), cast_slice::<Pt, u8>(&fs.mist));
        assert_eq!(cast_slice::<Pt, u8>(&ref_fl), cast_slice::<Pt, u8>(&fs.flow));

        let iters = 1000usize;
        let t0 = Instant::now();
        let mut cnt = 0usize;
        for _ in 0..iters {
            let out = deal_lumps_b0(black_box(&s), &f, &pl, pix);
            cnt += out.iter().map(|v| v.len()).sum::<usize>();
            black_box(out);
        }
        let us_lumps_b0 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            fs.pack_lumps(black_box(&s), f.eye, f.near, sun, shadow, &pl, pix);
            cnt += fs.lump_buckets.iter().map(|v| v.len()).sum::<usize>();
            black_box(&fs.lump_buckets);
        }
        let us_lumps_sn1 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            let (g, m, fl) = deal_powder_b0(black_box(&s));
            cnt += g.len() + m.len() + fl.len();
            black_box((g, m, fl));
        }
        let us_powder_b0 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            fs.pack_powder(black_box(&s));
            cnt += fs.grains.len() + fs.mist.len() + fs.flow.len();
            black_box((&fs.grains, &fs.mist, &fs.flow));
        }
        let us_powder_sn1 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "[RACE render] deal_lumps: B0={us_lumps_b0:.2} us -> SN1={us_lumps_sn1:.2} us ({:.2}x) | deal_powder: B0={us_powder_b0:.2} us -> SN1={us_powder_sn1:.2} us ({:.2}x) | cnt={cnt}",
            us_lumps_b0 / us_lumps_sn1,
            us_powder_b0 / us_powder_sn1
        );
    }
}
