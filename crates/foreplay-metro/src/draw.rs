// SPDX-License-Identifier: MPL-2.0
//! Draws a packed level on the graphics card. The card itself picks which pieces are in view and
//! how finely each has to be drawn; the light was measured beforehand.

use crate::cook::{Corner, Piece, FAR_HOUSE, UNDER};
use crate::pack::{LEVELS, Pack};
use crate::render::Day;
use bevy_math::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use wgpu::util::DeviceExt;

const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;
const NEAR: f32 = 0.04;
/// Runs that can be drawn at once, by kind: small, middle, big, glass.
const ROOM: [u32; 4] = [1_200_000, 500_000, 500_000, 80_000];
const JOBS: u32 = 120_000;
pub const MOVERS: usize = 256;
/// Houses farther than this are drawn as one simple shape, metres.
const HOUSE_FAR: f32 = 85.0;
const GLARE: usize = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct View {
    clip: Mat,
    right: [f32; 4],
    up: [f32; 4],
    ahead: [f32; 4],
    eye: [f32; 4],
    planes: [[f32; 4]; 5],
    sun: [f32; 4],
    sunlight: [f32; 4],
    sky: [f32; 4],
    horizon: [f32; 4],
    size: [f32; 4],
    cars: [[f32; 4]; 16],
    heads: [[f32; 4]; 4],
}
type Mat = [[f32; 4]; 4];

/// A thing that moves, such as the body of one car or one of its axles.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Mover {
    /// Rows of its place in the world.
    pub m: [[f32; 4]; 3],
    /// Light volumes round it behind and before the cut, mirror picture of what it passes.
    pub light: [u32; 4],
    /// Where the cut is on its own x, unused, brightness of its lamps.
    pub cut: [f32; 4],
}

impl Default for Mover {
    fn default() -> Self {
        Self { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], light: [0; 4], cut: [1e9, 0.0, 1.0, 0.0] }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Eye {
    pub at: Vec3,
    pub ahead: Vec3,
    pub up: Vec3,
    /// Upright, degrees.
    pub fov: f32,
}

/// What to draw in one frame.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub eye: Eye,
    pub day: Day,
    /// Whether anything over ground or under it can be seen from here.
    pub street: bool,
    pub under: bool,
    /// The movers, and which kind of thing each is ([`Pack::moving`]); the first stands still.
    pub movers: &'a [(Mover, usize)],
    pub seconds: f32,
    /// Windows and headlamps of the trains ([`crate::ride::Trains::glow`]).
    pub glow: Glow,
    /// Share by which exposure goes to where it should be; 1 at once.
    pub adapt: f32,
}

/// Light that trains throw on what they pass: of each car the middle at window height and the way
/// it points, of each train its headlamps and the way they point.
#[derive(Clone, Copy, Debug, Default)]
pub struct Glow {
    pub cars: [[f32; 4]; 16],
    pub heads: [[f32; 4]; 4],
}

/// What a frame came to.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    pub groups: u32,
    /// Runs drawn, by kind.
    pub runs: [u32; 4],
}

#[derive(Debug)]
struct Targets {
    size: (u32, u32),
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    flat: wgpu::TextureView,
    rough: wgpu::TextureView,
    shade: wgpu::TextureView,
    glare: Vec<wgpu::TextureView>,
    shade_in: wgpu::BindGroup,
    even_in: wgpu::BindGroup,
    lit: wgpu::BindGroup,
    meter: wgpu::BindGroup,
    /// Down the chain, then up it, then the end.
    chain: Vec<wgpu::BindGroup>,
}

#[derive(Debug)]
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    view: wgpu::Buffer,
    movers: wgpu::Buffer,
    jobs: wgpu::Buffer,
    args: wgpu::Buffer,
    room: wgpu::Buffer,
    pace: wgpu::Buffer,
    gain: wgpu::Buffer,
    bins: wgpu::Buffer,
    read: wgpu::Buffer,
    pick: wgpu::ComputePipeline,
    pick_in: wgpu::BindGroup,
    level_in: wgpu::BindGroup,
    deep_in: wgpu::BindGroup,
    which_in: wgpu::BindGroup,
    deep: wgpu::RenderPipeline,
    solid: wgpu::RenderPipeline,
    pane: wgpu::RenderPipeline,
    heaven: wgpu::RenderPipeline,
    close: wgpu::RenderPipeline,
    even: wgpu::RenderPipeline,
    first: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
    count: wgpu::ComputePipeline,
    settle: wgpu::ComputePipeline,
    soft: wgpu::Sampler,
    targets: Option<Targets>,
    groups: Vec<crate::cook::Group>,
    middles: Vec<Vec3>,
    moving: Vec<[u32; 2]>,
    frame: u32,
    /// Share of the full number of picture points that detail aims at; more is coarser.
    pub coarse: f32,
}

/// Numbers of the finishes for the drawing code, taken from the list itself.
fn finishes() -> String {
    use crate::works::Finish as F;
    let all = [("TILE", F::Tile), ("MOSAIC", F::Mosaic), ("GLAZED", F::Glazed), ("GROUT", F::Grout), ("CONCRETE", F::Concrete), ("PLATFORM", F::Platform), ("ENAMEL", F::Enamel), ("LACQUER", F::Lacquer), ("OLD_PAINT", F::OldPaint), ("STAINLESS", F::Stainless), ("POLISHED", F::Polished), ("RAIL_HEAD", F::RailHead), ("RAIL", F::Rail), ("BALLAST", F::Ballast), ("GRIMY", F::Grimy), ("RUST", F::Rust), ("CAST_IRON", F::CastIron), ("RUBBER", F::Rubber), ("MOULDED", F::Moulded), ("SPECKLED", F::Speckled), ("GLASS_CLEAN", F::Glass), ("GLASS_OLD", F::OldGlass), ("LAMP", F::Lamp), ("WOOD", F::Wood), ("CREOSOTE", F::Creosote), ("GRANITE", F::Granite), ("BLUESTONE", F::Bluestone), ("BRICK", F::Brick), ("BRICKWORK", F::Brickwork), ("MORTAR", F::Mortar), ("IRON_FRONT", F::IronFront), ("ASPHALT", F::Asphalt), ("PRINT", F::Print), ("PLASTER", F::Plaster), ("CLOTH", F::Cloth), ("LEAF", F::Leaf), ("BARK", F::Bark), ("EARTH", F::Earth), ("FAIENCE", F::Faience), ("MARBLE", F::Marble), ("BRASS", F::Brass), ("GILT", F::Gilt), ("VARNISH", F::Varnish), ("VARNISH_UP", F::VarnishUp), ("CANE", F::Cane), ("LEATHER", F::Leather), ("JEWEL", F::Jewel)];
    all.iter().map(|(n, f)| format!("const {n} = {}u;\n", *f as u8)).collect()
}

/// The three tables that may be larger than a card takes at once: name, type, bytes of one row,
/// first binding.
const LONG: [(&str, &str, usize, u32); 3] = [("piece", "Piece", size_of::<Piece>(), 20), ("corner", "Corner", size_of::<Corner>(), 40), ("index", "u32", 4, 60)];

/// How the long tables are cut: rows in a part, always a power of two, and parts of each.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cut([(u32, u32); 3]);

impl Cut {
    /// For tables of so many bytes on a card that takes `most` bytes in one binding.
    #[must_use]
    pub fn new(bytes: [usize; 3], most: u64) -> Self {
        Self([0, 1, 2].map(|k| {
            let one = LONG[k].2;
            let rows = usize::try_from(most).unwrap_or(usize::MAX).min(1 << 34) / one;
            let each = (1usize << rows.max(1).ilog2()).min(1 << 31);
            (each as u32, (bytes[k] / one).div_ceil(each).max(1) as u32)
        }))
    }

    /// The text that reads row `i` of long table `k`, whichever part it is in.
    fn text(&self, k: usize) -> String {
        let ((name, kind, _, first), (each, parts)) = (LONG[k], self.0[k]);
        let tables: String = (0..parts).map(|i| format!("@group(0) @binding({}) var<storage, read> {name}_{i}: array<{kind}>;\n", first + i)).collect();
        let others: String = (1..parts).map(|i| format!(" case {i}u: {{ return {name}_{i}[i & {}u]; }}", each - 1)).collect();
        let body = if parts == 1 { format!("return {name}_0[i];") } else { format!("switch i / {each}u {{{others} default: {{ return {name}_0[i & {}u]; }} }}", each - 1) };
        format!("{tables}fn {name}_at(i: u32) -> {kind} {{ {body} }}\n")
    }
}

/// The programs for the card: name and text.
#[must_use]
pub fn programs(cut: &Cut) -> [(&'static str, String); 5] {
    let common = include_str!("shaders/common.wgsl");
    [
        ("pick", format!("{common}{}{}", cut.text(0), include_str!("shaders/pick.wgsl"))),
        ("level", format!("{common}struct Corner {{ pos: vec3f, normal: u32 }}\n{}{}{}{}{}{}", cut.text(0), cut.text(1), cut.text(2), finishes(), include_str!("shaders/paint.wgsl"), include_str!("shaders/level.wgsl"))),
        ("shade", format!("{common}{}", include_str!("shaders/shade.wgsl"))),
        ("post", include_str!("shaders/post.wgsl").into()),
        ("meter", include_str!("shaders/meter.wgsl").into()),
    ]
}

/// Asks for a card that can do this.
///
/// # Errors
/// When there is none.
pub fn open(surface: Option<&wgpu::Surface<'static>>, instance: &wgpu::Instance) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Box<dyn std::error::Error>> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: surface, ..Default::default() }))?;
    let can = adapter.limits();
    let mut limits = wgpu::Limits::default().using_resolution(can.clone());
    limits.max_texture_array_layers = can.max_texture_array_layers.min(1024);
    limits.max_buffer_size = can.max_buffer_size;
    limits.max_storage_buffer_binding_size = can.max_storage_buffer_binding_size;
    limits.max_storage_buffers_per_shader_stage = can.max_storage_buffers_per_shader_stage.min(32);
    limits.max_bindings_per_bind_group = can.max_bindings_per_bind_group;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("metro"), required_features: wgpu::Features::empty(), required_limits: limits, ..Default::default() }))?;
    Ok((adapter, device, queue))
}

fn row(v: Vec3, w: f32) -> [f32; 4] {
    [v.x, v.y, v.z, w]
}

impl Renderer {
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, p: &Pack, out: wgpu::TextureFormat) -> Self {
        use wgpu::BufferUsages as U;
        let fill = |label: &str, bytes: &[u8], usage: U| {
            // in slices: a whole city at once would need as much again for the way there
            let b = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: (bytes.len() as u64).next_multiple_of(16).max(64), usage: usage | U::COPY_DST, mapped_at_creation: false });
            for (i, part) in bytes.chunks(16 << 20).enumerate() {
                queue.write_buffer(&b, (i as u64) << 24, part);
                queue.submit([]);
            }
            b
        };
        let empty = |label: &str, size: u64, usage: U| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let s = U::STORAGE;
        let long: [&[u8]; 3] = [cast_slice(&p.pieces), cast_slice(&p.corners), cast_slice(&p.index)];
        let cut = Cut::new(long.map(<[u8]>::len), device.limits().max_storage_buffer_binding_size);
        let long: [Vec<(u32, wgpu::Buffer)>; 3] = [0, 1, 2].map(|k| {
            let ((name, _, one, first), (each, parts)) = (LONG[k], cut.0[k]);
            (0..parts as usize).map(|i| {
                let from = i * each as usize * one;
                (first + i as u32, fill(name, &long[k][from.min(long[k].len())..(from + each as usize * one).min(long[k].len())], s))
            }).collect()
        });
        let shapes = fill("shapes", cast_slice(&p.shapes), s);
        let runs = fill("runs", cast_slice(&p.runs), s);
        let coats = fill("coats", cast_slice(&p.coats), s);
        let volumes = fill("volumes", cast_slice(&p.volumes), s);
        let probes = fill("probes", cast_slice(&p.probes), s);
        let mut mirrors = p.mirrors.clone();
        mirrors.resize(128, Zeroable::zeroed());
        let mirrors = fill("mirrors", cast_slice(&mirrors), U::UNIFORM);
        let view = empty("view", size_of::<View>() as u64, U::UNIFORM | U::COPY_DST);
        let movers = empty("movers", (MOVERS * size_of::<Mover>()) as u64, s | U::COPY_DST);
        let jobs = empty("jobs", u64::from(JOBS) * 16, s | U::COPY_DST);
        let seen = empty("seen", u64::from(ROOM.iter().sum::<u32>()) * 8, s);
        let args = empty("args", 64, s | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let room = empty("room", 48, U::UNIFORM | U::COPY_DST);
        let pace = empty("pace", 16, U::UNIFORM | U::COPY_DST);
        let gain = fill("gain", &[0; 16], s);
        let bins = fill("bins", &[0; 512], s);
        let read = empty("read", 64, U::MAP_READ | U::COPY_DST);
        let which: Vec<u8> = (0..4).flat_map(|k| {
            let mut b = vec![0u8; 256];
            b[..4].copy_from_slice(&ROOM[..k].iter().sum::<u32>().to_le_bytes());
            b
        }).collect();
        let which = fill("which", &which, U::UNIFORM);

        // mirror pictures
        let side = p.side.first().copied().unwrap_or(1);
        let layers = (p.mirrors.len() as u32).max(1) * 6;
        let cubes = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mirrors"),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: layers },
            mip_level_count: LEVELS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgb9e5Ufloat,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut at = 0;
        for k in 0..LEVELS {
            let n = (side >> k).max(1);
            let one = (n * n) as usize;
            for l in 0..layers {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &cubes, mip_level: k, origin: wgpu::Origin3d { x: 0, y: 0, z: l }, aspect: wgpu::TextureAspect::All },
                    cast_slice(&p.cubes[at..at + one]),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: Some(n) },
                    wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
                );
                at += one;
            }
            queue.submit([]);
        }
        let cubes = cubes.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::CubeArray), ..Default::default() });
        let soft = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default() });

        let [pick_m, level_m, shade_m, post_m, meter_m] = programs(&cut).map(|(n, t)| device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(n), source: wgpu::ShaderSource::Wgsl(t.into()) }));
        let compute = |m: &wgpu::ShaderModule, entry: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: None, module: m, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        let pick = compute(&pick_m, "pick");
        let bind = |label: &str, layout: &wgpu::BindGroupLayout, all: &[(u32, wgpu::BindingResource)]| {
            let entries: Vec<_> = all.iter().map(|(binding, r)| wgpu::BindGroupEntry { binding: *binding, resource: r.clone() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let mut parts = vec![(0, view.as_entire_binding()), (2, shapes.as_entire_binding()), (3, runs.as_entire_binding()), (4, movers.as_entire_binding()), (5, jobs.as_entire_binding()), (6, seen.as_entire_binding()), (7, args.as_entire_binding()), (8, room.as_entire_binding())];
        parts.extend(long[0].iter().map(|(k, b)| (*k, b.as_entire_binding())));
        let pick_in = bind("pick", &pick.get_bind_group_layout(0), &parts);

        let entry = |binding: u32, both: wgpu::ShaderStages, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: both, ty, count: None };
        let (vs, fs) = (wgpu::ShaderStages::VERTEX, wgpu::ShaderStages::FRAGMENT);
        let store = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let uniform = |moves: bool| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: moves, min_binding_size: None };
        let picture = |dim, multisampled, filterable| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: dim, multisampled };
        let mut entries = vec![
                entry(0, vs | fs, uniform(false)), entry(2, fs, store), entry(5, vs, store), entry(6, vs, store), entry(7, vs | fs, store), entry(8, fs, store), entry(9, fs, store),
                entry(10, fs, uniform(false)), entry(11, fs, picture(wgpu::TextureViewDimension::CubeArray, false, true)), entry(12, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
        ];
        entries.extend(long.iter().zip([vs | fs, vs, vs]).flat_map(|(t, who)| t.iter().map(move |(k, _)| entry(*k, who, store))));
        let level_l = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("level"), entries: &entries });
        let which_l = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("which"), entries: &[entry(0, vs, uniform(true))] });
        let shade_l = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("shade"), entries: &[entry(0, fs, picture(wgpu::TextureViewDimension::D2, false, false))] });
        let mut parts = vec![(0, view.as_entire_binding()), (2, coats.as_entire_binding()), (5, runs.as_entire_binding()), (6, seen.as_entire_binding()), (7, movers.as_entire_binding()), (8, volumes.as_entire_binding()), (9, probes.as_entire_binding()), (10, mirrors.as_entire_binding()), (11, wgpu::BindingResource::TextureView(&cubes)), (12, wgpu::BindingResource::Sampler(&soft))];
        parts.extend(long.iter().flatten().map(|(k, b)| (*k, b.as_entire_binding())));
        let level_in = bind("level", &level_l, &parts);
        let which_in = bind("which", &which_l, &[(0, wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &which, offset: 0, size: std::num::NonZeroU64::new(16) }))]);
        let layout = |l: &[Option<&wgpu::BindGroupLayout>]| device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: l, immediate_size: 0 });
        let (short, long) = (layout(&[Some(&level_l), Some(&which_l)]), layout(&[Some(&level_l), Some(&which_l), Some(&shade_l)]));
        let deep_in = level_in.clone();

        let pipe = |name: &str, layout: Option<&wgpu::PipelineLayout>, m: &wgpu::ShaderModule, vertex: &str, fragment: Option<&str>, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>, depth: Option<(wgpu::CompareFunction, bool)>, samples: u32, cull: bool| {
            let targets = [Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout,
                vertex: wgpu::VertexState { module: m, entry_point: Some(vertex), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { cull_mode: cull.then_some(wgpu::Face::Back), ..Default::default() },
                depth_stencil: depth.map(|(c, w)| wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(w), depth_compare: Some(c), stencil: Default::default(), bias: Default::default() }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                fragment: fragment.map(|f| wgpu::FragmentState { module: m, entry_point: Some(f), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction as C;
        let through = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let add = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        let deep = pipe("deep", Some(&short), &level_m, "corner", None, HDR, None, Some((C::Greater, true)), SAMPLES, true);
        let solid = pipe("solid", Some(&long), &level_m, "corner", Some("solid"), HDR, None, Some((C::Equal, false)), SAMPLES, true);
        let pane = pipe("pane", Some(&long), &level_m, "corner", Some("pane"), HDR, Some(through), Some((C::Greater, false)), SAMPLES, true);
        let heaven = pipe("heaven", Some(&short), &level_m, "sheet", Some("heaven"), HDR, None, Some((C::Equal, false)), SAMPLES, false);
        let half = wgpu::TextureFormat::Rg16Float;
        let close = pipe("close", None, &shade_m, "sheet", Some("close"), half, None, None, 1, false);
        let even = pipe("even", None, &shade_m, "sheet", Some("even"), wgpu::TextureFormat::R8Unorm, None, None, 1, false);
        let first = pipe("first", None, &post_m, "sheet", Some("first"), HDR, None, None, 1, false);
        let down = pipe("down", None, &post_m, "sheet", Some("down"), HDR, None, None, 1, false);
        let up = pipe("up", None, &post_m, "sheet", Some("up"), HDR, Some(add), None, 1, false);
        let finish = pipe("finish", None, &post_m, "sheet", Some("finish"), out, None, None, 1, false);
        let (count, settle) = (compute(&meter_m, "count"), compute(&meter_m, "settle"));
        Self {
            device: device.clone(), queue: queue.clone(), view, movers, jobs, args, room, pace, gain, bins, read, pick, pick_in, level_in, deep_in, which_in, deep, solid, pane, heaven, close, even, first, down, up, finish, count, settle, soft,
            targets: None,
            groups: p.groups.clone(),
            middles: p.middles.iter().map(|m| Vec3::new(m[0], m[1], m[2])).collect(),
            moving: p.moving.clone(),
            frame: 0,
            coarse: 1.0,
        }
    }

    fn size_to(&mut self, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let d = &self.device;
        let make = |label: &str, (w, h): (u32, u32), format, samples| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }).create_view(&Default::default())
        };
        let color = make("color", size, HDR, SAMPLES);
        let depth = make("depth", size, DEPTH, SAMPLES);
        let flat = make("flat", size, HDR, 1);
        let rough = make("rough", size, wgpu::TextureFormat::Rg16Float, 1);
        let shade = make("shade", size, wgpu::TextureFormat::R8Unorm, 1);
        let glare: Vec<_> = (1..=GLARE).map(|k| make("glare", (size.0 >> k, size.1 >> k), HDR, 1)).collect();
        let group = |layout: &wgpu::BindGroupLayout, all: &[(u32, wgpu::BindingResource)]| {
            let entries: Vec<_> = all.iter().map(|(binding, r)| wgpu::BindGroupEntry { binding: *binding, resource: r.clone() }).collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
        };
        use wgpu::BindingResource as R;
        let shade_in = group(&self.close.get_bind_group_layout(0), &[(0, self.view.as_entire_binding()), (1, R::TextureView(&depth))]);
        let even_in = group(&self.even.get_bind_group_layout(0), &[(0, self.view.as_entire_binding()), (2, R::TextureView(&rough))]);
        let lit = group(&self.solid.get_bind_group_layout(2), &[(0, R::TextureView(&shade))]);
        let meter = group(&self.count.get_bind_group_layout(0), &[(0, R::TextureView(&flat)), (1, self.bins.as_entire_binding())]);
        let soft = R::Sampler(&self.soft);
        let mut chain = vec![group(&self.first.get_bind_group_layout(0), &[(0, R::TextureView(&flat)), (1, soft.clone()), (3, self.gain.as_entire_binding())])];
        for g in &glare[..GLARE - 1] {
            chain.push(group(&self.down.get_bind_group_layout(0), &[(0, R::TextureView(g)), (1, soft.clone())]));
        }
        for g in glare[1..].iter().rev() {
            chain.push(group(&self.up.get_bind_group_layout(0), &[(0, R::TextureView(g)), (1, soft.clone())]));
        }
        chain.push(group(&self.finish.get_bind_group_layout(0), &[(0, R::TextureView(&flat)), (1, soft), (2, R::TextureView(&glare[0])), (3, self.gain.as_entire_binding())]));
        self.targets = Some(Targets { size, color, depth, flat, rough, shade, glare, shade_in, even_in, lit, meter, chain });
    }

    /// Draws a frame into `out`, `size` picture points across and down.
    pub fn draw(&mut self, f: &Frame, out: &wgpu::TextureView, size: (u32, u32)) -> u32 {
        self.size_to(size);
        self.frame += 1;
        let e = &f.eye;
        let ahead = e.ahead.normalize();
        let right = ahead.cross(e.up).normalize();
        let up = right.cross(ahead);
        let k = (e.fov.to_radians() * 0.5).tan();
        let wide = k * size.0 as f32 / size.1 as f32;
        // far away is 0, near is 1: keeps depth exact to the horizon
        let turn = Mat4::from_cols(Vec4::new(right.x, up.x, -ahead.x, 0.0), Vec4::new(right.y, up.y, -ahead.y, 0.0), Vec4::new(right.z, up.z, -ahead.z, 0.0), Vec4::W);
        let lens = Mat4::from_cols(Vec4::X / wide, Vec4::Y / k, Vec4::new(0.0, 0.0, 0.0, -1.0), Vec4::new(0.0, 0.0, NEAR, 0.0));
        let clip = lens * turn * Mat4::from_translation(-e.at);
        let planes = [ahead * wide + right, ahead * wide - right, ahead * k + up, ahead * k - up, ahead].map(|n| {
            let n = n.normalize();
            row(n, -n.dot(e.at))
        });
        let v = View {
            clip: clip.to_cols_array_2d(),
            right: row(right, wide),
            up: row(up, k),
            ahead: row(ahead, 0.0),
            eye: row(e.at, 2.0 * k / size.1 as f32),
            planes,
            sun: row(f.day.sun, f.day.clouds),
            sunlight: row(f.day.sunlight, if f.street { f.day.haze } else { 0.0 }),
            sky: row(f.day.sky, if f.street { 1.0 } else { 0.0 }),
            horizon: row(f.day.horizon, self.coarse),
            size: [size.0 as f32, size.1 as f32, self.frame as f32, f.seconds],
            cars: f.glow.cars,
            heads: f.glow.heads,
        };
        let q = &self.queue;
        q.write_buffer(&self.view, 0, bytes_of(&v));

        // groups in view
        let mut jobs: Vec<[u32; 4]> = Vec::with_capacity(20_000);
        for g in &self.groups {
            if if g.flags & UNDER != 0 { !f.under } else { !f.street } {
                continue;
            }
            let (c, r) = (Vec3::new(g.ball[0], g.ball[1], g.ball[2]), g.ball[3]);
            if planes.iter().any(|p| Vec3::new(p[0], p[1], p[2]).dot(c) + p[3] < -r) {
                continue;
            }
            if g.house != 0 {
                let far = self.middles[g.house as usize].distance(e.at) > HOUSE_FAR;
                if far != (g.flags & FAR_HOUSE != 0) {
                    continue;
                }
            }
            if r * 2.0 < (c.distance(e.at) - r) * v.eye[3] * 0.8 {
                continue;
            }
            jobs.push([g.first, g.count, 0, 0]);
        }
        for (i, (_, kind)) in f.movers.iter().enumerate().skip(1) {
            let [first, n] = self.moving[*kind];
            jobs.extend((0..n).step_by(64).map(|k| [first + k, (n - k).min(64), i as u32, 0]));
        }
        jobs.truncate(JOBS as usize);
        q.write_buffer(&self.jobs, 0, cast_slice(&jobs));
        let movers: Vec<Mover> = f.movers.iter().take(MOVERS).map(|m| m.0).collect();
        q.write_buffer(&self.movers, 0, cast_slice(&movers));
        let base = [0, ROOM[0], ROOM[0] + ROOM[1], ROOM[0] + ROOM[1] + ROOM[2]];
        q.write_buffer(&self.room, 0, cast_slice(&[base, ROOM, [jobs.len() as u32, 0, 0, 0]]));
        let most = [crate::cook::RUNS[0], crate::cook::RUNS[1], crate::cook::RUNS[2], crate::cook::RUNS[2]];
        q.write_buffer(&self.args, 0, cast_slice(&most.map(|n| [n * 3, 0, 0, 0u32])));
        q.write_buffer(&self.pace, 0, cast_slice(&[f.adapt, 0.0, 0.0, 0.0]));

        let Some(t) = &self.targets else { return 0 };
        let mut c = self.device.create_command_encoder(&Default::default());
        {
            let mut p = c.begin_compute_pass(&Default::default());
            p.set_pipeline(&self.pick);
            p.set_bind_group(0, &self.pick_in, &[]);
            let n = jobs.len() as u32;
            p.dispatch_workgroups(n.min(32768), n.div_ceil(32768), 1);
        }
        let depth = |load| Some(wgpu::RenderPassDepthStencilAttachment { view: &t.depth, depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }), stencil_ops: None });
        let runs = |p: &mut wgpu::RenderPass, kinds: std::ops::Range<u32>| {
            for k in kinds {
                p.set_bind_group(1, &self.which_in, &[k * 256]);
                p.draw_indirect(&self.args, u64::from(k) * 16);
            }
        };
        {
            let mut p = c.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("deep"), depth_stencil_attachment: depth(wgpu::LoadOp::Clear(0.0)), ..Default::default() });
            p.set_pipeline(&self.deep);
            p.set_bind_group(0, &self.deep_in, &[]);
            runs(&mut p, 0..3);
        }
        let sheet = |c: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, group: &wgpu::BindGroup, keep: bool| {
            let load = if keep { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::BLACK) };
            let mut p = c.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("sheet"), color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load, store: wgpu::StoreOp::Store } })], ..Default::default() });
            p.set_pipeline(pipe);
            p.set_bind_group(0, group, &[]);
            p.draw(0..3, 0..1);
        };
        sheet(&mut c, &t.rough, &self.close, &t.shade_in, false);
        sheet(&mut c, &t.shade, &self.even, &t.even_in, false);
        {
            let mut p = c.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("light"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &t.color, depth_slice: None, resolve_target: Some(&t.flat), ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard } })],
                depth_stencil_attachment: depth(wgpu::LoadOp::Load),
                ..Default::default()
            });
            p.set_bind_group(0, &self.level_in, &[]);
            p.set_bind_group(2, &t.lit, &[]);
            p.set_pipeline(&self.solid);
            runs(&mut p, 0..3);
            p.set_pipeline(&self.heaven);
            p.set_bind_group(1, &self.which_in, &[0]);
            p.draw(0..3, 0..1);
            p.set_pipeline(&self.pane);
            runs(&mut p, 3..4);
        }
        {
            let mut p = c.begin_compute_pass(&Default::default());
            p.set_pipeline(&self.count);
            p.set_bind_group(0, &t.meter, &[]);
            p.dispatch_workgroups(32, 18, 1);
            p.set_pipeline(&self.settle);
            let g = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.settle.get_bind_group_layout(0),
                entries: &[(1, &self.bins), (2, &self.gain), (3, &self.pace)].map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }),
            });
            p.set_bind_group(0, &g, &[]);
            p.dispatch_workgroups(1, 1, 1);
        }
        for k in 0..GLARE {
            sheet(&mut c, &t.glare[k], if k == 0 { &self.first } else { &self.down }, &t.chain[k], false);
        }
        for k in 0..GLARE - 1 {
            sheet(&mut c, &t.glare[GLARE - 2 - k], &self.up, &t.chain[GLARE + k], true);
        }
        sheet(&mut c, out, &self.finish, &t.chain[2 * GLARE - 1], false);
        c.copy_buffer_to_buffer(&self.args, 0, &self.read, 0, 64);
        q.submit([c.finish()]);
        jobs.len() as u32
    }

    /// Waits for the card and says what the last frame came to.
    #[must_use]
    pub fn tally(&self, groups: u32) -> Tally {
        let s = self.read.slice(..);
        s.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let mut t = Tally { groups, ..Tally::default() };
        if let Ok(b) = s.get_mapped_range() {
            let all: &[u32] = cast_slice(&b);
            (0..4).for_each(|k| t.runs[k] = all[k * 4 + 1]);
        }
        self.read.unmap();
        t
    }

    /// A picture to draw into that can be read back.
    #[must_use]
    pub fn sheet(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("picture"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Reads a picture made with [`Self::sheet`]: bytes, RGB.
    #[must_use]
    pub fn fetch(&self, t: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (t.width(), t.height());
        let line = (w * 4).next_multiple_of(256);
        let b = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &vec![0; (line * h) as usize], usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ });
        let mut c = self.device.create_command_encoder(&Default::default());
        c.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(line), rows_per_image: Some(h) } }, t.size());
        self.queue.submit([c.finish()]);
        b.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        b.slice(..).get_mapped_range().map(|m| m.chunks(line as usize).flat_map(|l| l[..(w * 4) as usize].chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]])).collect()).unwrap_or_default()
    }
}
