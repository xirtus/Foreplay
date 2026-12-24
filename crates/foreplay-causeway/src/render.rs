// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pictures of a [`Road`], headless: the surface is worked out on eight nested squares of ground
//! (the finest under the lens), Tessera scatter draws the loose stones, grass and leaves, and a
//! compute pass lights all of it together (shaders/road_light.wgsl).
use crate::land::Land;
use crate::lie::Lie;
use crate::pieces::Things;
use crate::road::{Buckets, LENGTH, REACH, Road};
use bytemuck::{Pod, Zeroable};
use foreplay_soil::render::{Failure, read_back};
use foreplay_tessera_scatter::camera::{look_at, sun_ortho};
use foreplay_tessera_scatter::{
    ScatterCamera, ScatterInstance, ScatterLight, ScatterOptions, ScatterOutput, ScatterRenderer, SunShadow,
};
use wgpu::util::DeviceExt;

const LEVELS: usize = 8;
/// Square size for looking cracks up (m), and how far off a crack still matters.
const CRACK_SQUARE: f32 = 0.05;
const CRACK_MARGIN: f32 = 0.05;
/// The maps from above look down from 24 m to 24 m below (TOP, DEEP in road_light.wgsl).
const TOP: f32 = 24.0;
const DEEP: f32 = 24.0;
const THIN_MAP: u32 = 8192;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const LIT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const GBUFFER: [wgpu::TextureFormat; 3] = [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba8Unorm];

/// The camera and the weather.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    /// Vertical field of view (degrees).
    pub fov: f32,
    pub width: u32,
    pub height: u32,
    /// Rays per pixel along each side.
    pub samples: u32,
    /// Toward the sun.
    pub sun: [f32; 3],
    pub sun_strength: f32,
    pub sun_colour: [f32; 3],
    pub sky_colour: [f32; 3],
    /// 0 clear .. 1 overcast.
    pub clouds: f32,
    pub exposure: f32,
    pub haze: f32,
    /// Width of the blur at infinity, as a share of the picture's height.
    pub blur: f32,
    /// Distance in focus (m); 0: the target's.
    pub focus: f32,
    /// How deep the shade of roadside trees is, 0..1.
    pub tree_shade: f32,
    pub wet: bool,
    /// How the road lies in the land. `eye`, `target`, pieces and dust are given in the road's
    /// own frame, heights above the road; [`Renderer::draw`] puts them in place.
    pub lie: Lie,
    /// `eye` and `target` are x and z in the world, y above the land, instead of the road's frame.
    /// Needs a road on land.
    pub abroad: bool,
    /// Texels a side of each square of ground.
    pub ground: u32,
    /// Finest texel (m).
    pub texel: f32,
    /// Height of the tallest solid thing on the road (m), up to 1: shadows are sought up to here.
    pub tallest: f32,
}

impl Default for View {
    fn default() -> View {
        View {
            eye: [0.6, 1.2, 0.0],
            target: [0.0, 0.0, 5.0],
            fov: 40.0,
            width: 1920,
            height: 1080,
            samples: 2,
            sun: [0.55, 0.52, 0.60],
            sun_strength: 4.6,
            sun_colour: [1.0, 0.90, 0.76],
            sky_colour: [0.50, 0.62, 0.80],
            clouds: 0.15,
            exposure: 0.50,
            haze: 0.0012,
            blur: 0.0,
            focus: 0.0,
            tree_shade: 0.0,
            wet: false,
            lie: Lie::FLAT,
            abroad: false,
            ground: 2048,
            texel: 0.0005,
            tallest: 0.42,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuView {
    eye: [f32; 4],
    fwd: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    sun: [f32; 4],
    sun_c: [f32; 4],
    sky_c: [f32; 4],
    size: [f32; 4],
    lens: [f32; 4],
    opts: [f32; 4],
    lie: [f32; 4],
    thin_clip: [[f32; 4]; 4],
    level: [[f32; 4]; LEVELS],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuRoad {
    size: [u32; 4],
    dims: [f32; 4],
    build: [f32; 4],
    more: [f32; 4],
}

/// A soft ball of dust.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Dust {
    pub at: [f32; 3],
    pub r: f32,
    /// Light lost in its middle (optical depth).
    pub thick: f32,
    /// Share of the sun that reaches it through the others.
    pub sunny: f32,
    pub spare: [f32; 2],
}

impl Dust {
    /// Clouds given as (place, radius, thickness), each shaded by those between it and the sun.
    #[must_use]
    pub fn lit(clouds: &[([f32; 3], f32, f32)], sun: [f32; 3]) -> Vec<Dust> {
        let l = unit(sun);
        clouds
            .iter()
            .map(|&(at, r, thick)| {
                let mut lost = 0.0;
                for &(p, q, k) in clouds {
                    let o = [0, 1, 2].map(|a| p[a] - at[a]);
                    let t = o[0] * l[0] + o[1] * l[1] + o[2] * l[2];
                    if t > 0.0 {
                        let d2 = o.iter().map(|a| a * a).sum::<f32>() - t * t;
                        lost += k * (-2.0 * d2 / (q * q)).exp();
                    }
                }
                Dust { at, r, thick, sunny: 0.25 + 0.75 * (-0.7 * lost).exp(), spare: [0.0; 2] }
            })
            .collect()
    }
}

/// [`crate::Cell`], packed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuCell {
    h: [f32; 4],
    share: [u32; 2],
}
/// [`crate::land::Plot`], packed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuPlot {
    h: [f32; 4],
    share: u32,
    /// Bare rock, which length of the tape of rides, and in 2 m the distance from the middle of the nearer wheel rut.
    bare: u32,
    /// Across, in 4 m, and along, in 256 m and then over again.
    path: u32,
    /// Half width in 2 m, wear, pressed, whose path in quarters.
    worn: u32,
}

/// How the pieces plug into Tessera scatter.
const MATERIAL: &str = r"
@group(3) @binding(0) var<uniform> road_eye: vec4f;
alias GBufferOut = GOut;
// A bank lies open to dust and rain: earth on its ledges and in patches, and duller than a clean
// boulder. `earth`: 1 where there is no rock at all.
fn banked(c: vec3f, w: vec3f, n: vec3f, earth: f32) -> vec3f {
    let soil = ss(0.55, 0.95, n.y + 0.35 * fb(w * 5.0)) * 0.75 + 0.30 * ss(0.05, 0.45, fb(w * 1.7 + 4.0));
    let dirt = vec3f(0.140, 0.104, 0.068) * (1.0 + 0.35 * fb(w * 3.0) + 0.45 * fb(w * 40.0));
    return mix(c * vec3f(0.72, 0.70, 0.68), dirt, max(clamp(soil, 0.0, 0.85), earth));
}
fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
    var o: GOut;
    let px = max(length(dpdx(s.world_pos)), length(dpdy(s.world_pos))) * 0.7 + 1e-6;
    if (s.material == 20u) {
        // a stone out of the road: its own mineral, dust in its hollows and on its shoulders
        let p = s.local_pos * s.scale;
        // flat pictures of the grain, laid on each face from its own side
        let a = abs(cross(dpdx(s.local_pos), dpdy(s.local_pos)));
        var q = p.xz;
        if (a.x > a.y && a.x > a.z) { q = p.yz; } else if (a.z > a.y) { q = p.xy; }
        var c = stone_colour(s.seed, q, px) * 1.12;
        let dust = clamp(s.a * (0.35 + 0.5 * max(n.y, 0.0)) + 0.22 * vn(p * 700.0) * keep(0.0015, px), 0.0, 0.8);
        c = mix(c, vec3f(0.262, 0.214, 0.155), dust);
        var m = bump(n, p + 3.0, 520.0, 0.26 * keep(0.002, px));
        m = bump(m, p, 1700.0, 0.22 * keep(0.0007, px));
        o.albedo = vec4f(c, 0.0);
        o.normal = vec4f(normalize(m), s.sat);
        o.mat = vec4f(0.78, 0.0, 0.0, 1.0);
        return o;
    }
    if (s.material == 21u) {
        // grass: fresh to straw, drier toward the tips
        let id = s.seed;
        let dry = clamp(s.a + (s.aux - 0.5) * 0.9 + 0.35 * s.uv.x * s.uv.x - 0.10, 0.0, 1.0);
        var c = mix(vec3f(0.050, 0.074, 0.018), vec3f(0.098, 0.112, 0.034), hs(id, 1u));
        c = mix(c, vec3f(0.300, 0.232, 0.124), ss(0.42, 0.88, dry));
        c = mix(vec3f(0.120, 0.105, 0.050), c, ss(0.0, 0.22, s.uv.x));
        c *= 0.85 + 0.30 * s.aux;
        c *= 1.0 + 0.18 * (1.0 - ss(0.0, 0.25, abs(s.uv.y)));
        o.albedo = vec4f(c, 0.55);
        o.normal = vec4f(n, s.sat * 0.5);
        o.mat = vec4f(0.50, 0.0, 0.0, 1.0);
        return o;
    }
    if (s.material == 22u) {
        let p = s.local_pos * s.scale;
        if (s.uv.x > 0.5) {
            o.albedo = vec4f(mix(vec3f(0.115, 0.115, 0.120), vec3f(0.215, 0.172, 0.122), clamp(0.42 + 0.5 * fb(p * 14.0) + 0.25 * fb(p * 70.0), 0.0, 0.85)), 0.0);
            o.normal = vec4f(n, 0.0);
            o.mat = vec4f(0.78, 0.0, 0.0, 1.0);
            return o;
        }
        let r = s.uv.y;
        let tread = ss(0.93, 0.985, r);
        let dust = clamp(s.a * (0.45 + 0.6 * fb(p * vec3f(9.0, 9.0, 9.0)) + 0.35 * ss(0.985, 0.965, r)) , 0.0, 0.85);
        var c = mix(vec3f(0.021, 0.021, 0.022), vec3f(0.225, 0.178, 0.125), dust);
        // moulded rings on the side wall
        let ring = vn(vec3f(r * 160.0, 0.0, 1.0)) * (1.0 - tread);
        var m = normalize(n + vec3f(0.0, s.local_pos.y, s.local_pos.z) * ring * 0.10);
        m = bump(m, p, 900.0, 0.15 * keep(0.001, px));
        o.albedo = vec4f(c, 0.0);
        o.normal = vec4f(normalize(m), s.sat);
        o.mat = vec4f(mix(0.80, 0.95, dust), 0.0, 0.0, 1.0);
        return o;
    }
    if (s.material == 23u) {
        // the bank a cut laid open: rock of its beds, and earth where that crumbled
        let w = s.world_pos;
        var a: RockAt;
        a.p = w;
        // rock breaks in flat faces with hard edges: shade each triangle mostly as it lies
        let flat_ = normalize(cross(dpdx(w), dpdy(w)));
        let hard_n = normalize(mix(normalize(n), flat_ * sign(dot(flat_, n)), 0.65 * s.uv.y));
        a.n = hard_n;
        a.up = vec3f(0.0, 1.0, 0.0);
        a.bed = s.uv.x;
        a.fresh = 0.12 * ss(0.0, 0.35, fb(w * 1.9 + 9.0));
        a.open = 0.82 + 0.18 * s.aux;
        a.kind = 1u;
        a.seed = 7u;
        a.px = px;
        a.height = 1.0;
        a.lichen = 0.25;
        a.soil = vec3f(0.140, 0.104, 0.068);
        let r = rock_look(a);
        let grey = dot(r.albedo, vec3f(0.35, 0.50, 0.15));
        // each bed has its own shade
        let bed = mix(vec3f(0.74, 0.70, 0.68), vec3f(1.16, 1.12, 1.04), fract(s.uv.x * 7.31));
        let c = banked(mix(mix(r.albedo, grey * vec3f(1.12, 0.99, 0.82), 0.85), vec3f(0.120, 0.103, 0.082), 0.35) * bed * 1.6, w, r.normal, 1.0 - s.uv.y);
        var m = hard_n;
        m = bump(m, w, 60.0, 0.30 * keep(0.016, px));
        m = bump(m, w, 260.0, 0.35 * keep(0.004, px));
        o.albedo = vec4f(c * (0.65 + 0.35 * s.aux), 0.0);
        o.normal = vec4f(normalize(mix(m, r.normal, s.uv.y)), s.sat);
        o.mat = vec4f(mix(0.92, r.rough, s.uv.y), 0.0, 0.0, 1.0);
        return o;
    }
    let up = select(-n, n, s.front_facing || protos[s.proto].flags == 0u);
    let b = Bit(s.world_pos, up, s.uv, s.aux, s.local_pos * s.scale, vec2f(s.a, s.sat), vec2u(s.material, s.seed), s.scale);
    o = piece_look(b, road_eye.xyz);
    if (s.material == 6u) { o.albedo = vec4f(banked(o.albedo.rgb, s.world_pos, up, 0.0), o.albedo.w); }
    return o;
}
";

/// The graphics card, ready to draw roads.
#[derive(Debug)]
pub struct Renderer {
    pub dev: wgpu::Device,
    pub queue: wgpu::Queue,
    bake: wgpu::ComputePipeline,
    raise: wgpu::ComputePipeline,
    light: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    solid: ScatterRenderer,
    thin: ScatterRenderer,
    eye_layout: wgpu::BindGroupLayout,
}

/// A road on the card.
#[derive(Debug)]
pub struct Loaded {
    road: GpuRoad,
    cells: wgpu::Buffer,
    start: wgpu::Buffer,
    list: wgpu::Buffer,
    cracks: wgpu::Buffer,
    plots: wgpu::Buffer,
    tape: wgpu::Buffer,
    land: Option<std::sync::Arc<Land>>,
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
    v.map(|a| a / l)
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn clear(view: &wgpu::TextureView) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
    Some(wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
        stencil_ops: None,
    })
}

/// All of the light pass, as one module.
#[must_use]
pub fn light_wgsl() -> String {
    [
        foreplay_wetness::WET_LOOK_WGSL,
        foreplay_soil::PIECE_LOOK_WGSL,
        crate::ROAD_STONE_WGSL,
        crate::ROAD_SURFACE_WGSL,
        crate::ROAD_LIGHT_WGSL,
        crate::ROAD_LAND_WGSL,
    ]
    .join("\n")
}

impl Loaded {
    /// From the road's frame to the world.
    fn put(&self, lie: &Lie, p: [f32; 3]) -> [f32; 3] {
        if let Some(land) = &self.land {
            return land.place(p);
        }
        let q = lie.place(p[0], p[2]);
        [q[0], q[1] + p[1], q[2]]
    }
    /// Move pieces from the road's frame into the world.
    #[must_use]
    pub fn settle(&self, lie: &Lie, all: &[ScatterInstance]) -> Vec<ScatterInstance> {
        let mut all = all.to_vec();
        for i in &mut all {
            let q = self.put(lie, [i.m[0][3], i.m[1][3], i.m[2][3]]);
            (i.m[0][3], i.m[1][3], i.m[2][3]) = (q[0], q[1], q[2]);
        }
        all
    }
}

impl Renderer {
    pub fn new(things: &Things) -> Result<Renderer, Failure> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| Failure(format!("no graphics adapter: {e}")))?;
        let most = adapter.limits();
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("causeway"),
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: most.max_storage_buffer_binding_size,
                max_buffer_size: most.max_buffer_size,
                ..wgpu::Limits::default().using_resolution(most.clone())
            },
            ..Default::default()
        }))
        .map_err(|e| Failure(format!("no device: {e}")))?;
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("road light"),
            source: wgpu::ShaderSource::Wgsl(light_wgsl().into()),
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
        let eye_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("road eye"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let material = [foreplay_soil::PIECE_LOOK_WGSL, crate::ROAD_STONE_WGSL, MATERIAL].join("\n");
        let scatter = |views: u32| {
            ScatterRenderer::with_options(
                &dev,
                &things.all,
                &material,
                &ScatterOptions {
                    output: ScatterOutput::GBuffer(&GBUFFER),
                    depth_format: DEPTH,
                    depth_view_format: DEPTH,
                    depth_views: views,
                    extra_layout: Some(&eye_layout),
                },
            )
            .map_err(|e| Failure(e.to_string()))
        };
        Ok(Renderer {
            bake: compute("bake"),
            raise: compute("raise"),
            light: compute("light"),
            finish: compute("finish"),
            solid: scatter(LEVELS as u32)?,
            thin: scatter(1)?,
            eye_layout,
            dev,
            queue,
        })
    }

    /// Put a road's field and cracks on the card.
    #[must_use]
    pub fn load(&self, road: &Road) -> Loaded {
        self.load_on(road, None)
    }
    /// The same, laid on land that was shaped for it; [`View::lie`] then counts for nothing.
    #[must_use]
    pub fn load_on(&self, road: &Road, land: Option<std::sync::Arc<Land>>) -> Loaded {
        let lines: Vec<[f32; 8]> = road
            .cracks
            .iter()
            .map(|(c, sealed)| [c.a[0], c.a[1], c.b[0], c.b[1], c.open[0], c.open[1], f32::from(u8::from(*sealed)), 0.0])
            .collect();
        let open: Vec<_> = road.cracks.iter().map(|c| c.0).collect();
        let b = Buckets::with_margin(&open, CRACK_SQUARE, CRACK_MARGIN);
        let store = |label: &str, bytes: &[u8]| {
            self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: if bytes.is_empty() { &[0; 32] } else { bytes },
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        // shares fit in a byte each
        let four = |v: [f32; 4]| u32::from_le_bytes(v.map(|a| (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
        let cells: Vec<GpuCell> = road
            .cells
            .iter()
            .map(|c| GpuCell {
                h: [c.h, c.inside, c.base, c.water],
                share: [four([c.load, c.ravel, c.dust, c.sat]), four([c.stain, c.green, c.gravel, c.print])],
            })
            .collect();
        let path = |p: &crate::land::Plot| {
            let across = (p.across / 4.0).clamp(-1.0, 1.0) * 32767.0;
            let on = (p.on / 256.0).rem_euclid(1.0) * 65535.0;
            u32::from(across.round() as i16 as u16) | u32::from(on as u16) << 16
        };
        let plots: Vec<GpuPlot> = land.iter().flat_map(|l| &l.plots).map(|p| GpuPlot { h: [p.h, p.u, p.s, p.water], share: four([p.hard, p.tone, p.green, p.loose]), bare: (p.bare.clamp(0.0, 1.0) * 255.0) as u32 | u32::from(if p.half > 0.0 { p.ride } else { 0 }) << 8 | (((p.wheel / 2.0).clamp(-1.0, 1.0) * 2047.0) as i32 as u32) << 20, path: path(p), worn: four([p.half / 2.0, p.trod, p.packed, f32::from(p.tread as u8) * 0.25]) }).collect();
        // four riders at each place: across of both tyres in 2 m; press in 4, brake, skid
        let tape: Vec<[u32; 2]> = land
            .iter()
            .flat_map(|l| &l.tape)
            .flatten()
            .map(|w| {
                let across = |v: f32| u32::from(((v / 2.0).clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16);
                [across(w.front) | across(w.rear) << 16, four([w.press / 4.0, w.brake, w.skid, 0.0])]
            })
            .collect();
        let q = &road.build;
        Loaded {
            road: GpuRoad {
                size: [road.nx as u32, road.nz as u32, b.nx as u32, b.nz as u32],
                dims: [crate::road::CELL, REACH, LENGTH, CRACK_SQUARE],
                build: [q.half, q.stone, q.texture, q.age],
                more: [q.class as u32 as f32, q.seed as f32, 0.0, 0.0],
            },
            cells: store("road cells", bytemuck::cast_slice(&cells)),
            start: store("crack start", bytemuck::cast_slice(&b.start)),
            list: store("crack list", bytemuck::cast_slice(&b.list)),
            cracks: store("cracks", bytemuck::cast_slice(&lines)),
            plots: store("plots", bytemuck::cast_slice(&plots)),
            tape: store("rides", bytemuck::cast_slice(&tape)),
            land,
        }
    }

    fn texture(&self, (w, h, layers): (u32, u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
        self.dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("road"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }
    fn group(&self, pipe: &wgpu::ComputePipeline, set: u32, entries: &[(u32, wgpu::BindingResource<'_>)]) -> wgpu::BindGroup {
        let entries: Vec<_> = entries.iter().map(|(binding, r)| wgpu::BindGroupEntry { binding: *binding, resource: r.clone() }).collect();
        self.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("road"), layout: &pipe.get_bind_group_layout(set), entries: &entries })
    }
    fn wait(&self, enc: wgpu::CommandEncoder) {
        self.queue.submit([enc.finish()]);
        let _ = self.dev.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Draw `road` with `solid` (stones, a tyre) and `thin` (grass, leaves) on it, as `v` sees it.
    /// `dust` hangs in the air. Returns RGBA8 rows.
    pub fn draw(&mut self, road: &Loaded, solid: &[ScatterInstance], thin: &[ScatterInstance], dust: &[Dust], v: &View) -> Result<Vec<u8>, Failure> {
        self.draw_placed(road, &road.settle(&v.lie, solid), &road.settle(&v.lie, thin), dust, v)
    }

    /// [`Renderer::draw`] with pieces that stand in the world already.
    pub fn draw_placed(&mut self, road: &Loaded, solid: &[ScatterInstance], thin: &[ScatterInstance], dust: &[Dust], v: &View) -> Result<Vec<u8>, Failure> {
        use wgpu::BindingResource::TextureView as Tex;
        let fail = |e: foreplay_tessera_scatter::ScatterError| Failure(e.to_string());
        let put = |p: [f32; 3]| road.put(&v.lie, p);
        let dust = &dust.iter().map(|d| Dust { at: put(d.at), ..*d }).collect::<Vec<_>>();
        let stand = |p: [f32; 3]| match &road.land {
            Some(land) if v.abroad => [p[0], land.height(p[0], p[2]) + p[1], p[2]],
            _ => put(p),
        };
        let above = v.eye[1];
        let v = &View { eye: stand(v.eye), target: stand(v.target), ..*v };
        self.solid.set_instances(&self.dev, solid).map_err(fail)?;
        self.thin.set_instances(&self.dev, thin).map_err(fail)?;
        let n = v.ground;
        let samples = v.samples.max(1);
        let (w, h) = (v.width * samples, v.height * samples);
        let (near, far) = (0.02, 400.0);
        let to = [0, 1, 2].map(|a| v.target[a] - v.eye[a]);
        let gap = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt();
        let fwd = unit(to);
        let right = unit(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        let cam = look_at(v.eye, v.target, v.fov.to_radians(), w, h, near, far);
        // the nested squares lie ahead of the camera, around the line of sight
        let flat = unit([fwd[0], 0.0, fwd[2]]);
        // where the lowest ray meets the ground
        let steep = (-fwd[1]).asin() + v.fov.to_radians() * 0.5;
        let first = if steep > 0.05 { above / steep.tan().abs().max(0.05) * f32::from(u8::from(steep < 1.5)) } else { above * 4.0 };
        let mut level = [[0.0f32; 4]; LEVELS];
        for (i, l) in level.iter_mut().enumerate() {
            let t = v.texel * (1u32 << i) as f32;
            let wide = t * n as f32;
            let ahead = first + wide * 0.44;
            let low = [0usize, 2].map(|a| (((v.eye[a] + flat[a] * ahead) - wide * 0.5) / t).floor() * t);
            *l = [low[0], low[1], t, 0.0];
        }
        let sun = unit(v.sun);
        // grass and leaves shade within this ball
        let shadow = SunShadow {
            center: [v.eye[0] + flat[0] * 6.5, v.eye[1] - above, v.eye[2] + flat[2] * 6.5],
            radius: 8.0,
            reach: 14.0,
            softness: 0.0,
        };
        let thin_clip = sun_ortho(&shadow, sun, THIN_MAP);
        let g = GpuView {
            eye: [v.eye[0], v.eye[1], v.eye[2], (v.fov.to_radians() * 0.5).tan()],
            fwd: [fwd[0], fwd[1], fwd[2], w as f32 / h as f32],
            right: [right[0], right[1], right[2], road.land.as_ref().map_or(0.0, |l| l.n as f32)],
            up: [up[0], up[1], up[2], near],
            sun: [sun[0], sun[1], sun[2], v.sun_strength],
            sun_c: [v.sun_colour[0], v.sun_colour[1], v.sun_colour[2], far],
            sky_c: [v.sky_colour[0], v.sky_colour[1], v.sky_colour[2], v.clouds],
            size: [w as f32, h as f32, samples as f32, n as f32],
            lens: [v.blur * h as f32, if v.focus > 0.0 { v.focus } else { gap }, v.exposure, v.haze],
            opts: [v.tree_shade, f32::from(u8::from(v.wet)), dust.len() as f32, v.tallest],
            lie: road.land.as_ref().map_or([v.lie.hills, v.lie.bends, v.lie.from, v.lie.verge], |l| {
                [l.from[0], l.from[1], l.cell, l.plots.iter().map(|p| p.h).fold(f32::MIN, f32::max) + 0.4]
            }),
            thin_clip,
            level,
        };
        let uniform = |bytes: &[u8]| {
            self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytes, usage: wgpu::BufferUsages::UNIFORM })
        };
        let view_buf = uniform(bytemuck::bytes_of(&g));
        let road_buf = uniform(bytemuck::bytes_of(&road.road));
        let (sb, att) = (wgpu::TextureUsages::STORAGE_BINDING, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let maps = [
            self.texture((n, n, LEVELS as u32), wgpu::TextureFormat::R32Float, sb),
            self.texture((n, n, LEVELS as u32), wgpu::TextureFormat::R32Float, sb),
            self.texture((n, n, LEVELS as u32), LIT, sb),
            self.texture((n, n, LEVELS as u32), LIT, sb),
        ];
        let layer = |t: &wgpu::Texture, i: usize| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let whole = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let plain = |t: wgpu::Texture| t.create_view(&Default::default());
        let bake0 = self.group(
            &self.bake,
            0,
            &[
                (0, view_buf.as_entire_binding()),
                (1, road_buf.as_entire_binding()),
                (2, road.cells.as_entire_binding()),
                (3, road.start.as_entire_binding()),
                (4, road.list.as_entire_binding()),
                (5, road.cracks.as_entire_binding()),
                (7, road.plots.as_entire_binding()),
                (8, road.tape.as_entire_binding()),
            ],
        );
        let raise0 = self.group(&self.raise, 0, &[(0, view_buf.as_entire_binding())]);
        for (i, l) in level.iter().enumerate() {
            let which = uniform(bytemuck::bytes_of(&[i as u32, 0, 0, 0]));
            let mut enc = self.dev.create_command_encoder(&Default::default());
            // stones seen from above
            let wide = l[2] * n as f32;
            let down = ScatterCamera {
                view_proj: [
                    [2.0 / wide, 0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0 / (TOP + DEEP), 0.0],
                    [0.0, -2.0 / wide, 0.0, 0.0],
                    [-1.0 - 2.0 * l[0] / wide, 1.0 + 2.0 * l[1] / wide, TOP / (TOP + DEEP), 1.0],
                ],
                ..cam
            };
            let stones = plain(self.texture((n, n, 1), DEPTH, att));
            self.solid.encode_cull_view(&self.queue, &mut enc, i as u32 + 1, &down, 0.0);
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("stones from above"),
                    depth_stencil_attachment: clear(&stones),
                    ..Default::default()
                });
                self.solid.draw_depth(&mut pass, i as u32 + 1);
            }
            let (h0, h1) = (layer(&maps[0], i), layer(&maps[1], i));
            let bake1 = self.group(&self.bake, 1, &[(0, which.as_entire_binding()), (1, Tex(&h0)), (2, Tex(&layer(&maps[2], i))), (3, Tex(&layer(&maps[3], i)))]);
            let raise1 = self.group(&self.raise, 1, &[(1, Tex(&h1)), (4, Tex(&stones)), (5, Tex(&h0))]);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.bake);
                pass.set_bind_group(0, &bake0, &[]);
                pass.set_bind_group(1, &bake1, &[]);
                pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 1);
                pass.set_pipeline(&self.raise);
                pass.set_bind_group(0, &raise0, &[]);
                pass.set_bind_group(1, &raise1, &[]);
                pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 1);
            }
            self.wait(enc);
        }
        // the pieces as the eye sees them, and the thin ones as the sun does
        let gb = GBUFFER.map(|f| plain(self.texture((w, h, 1), f, att)));
        let depth = plain(self.texture((w, h, 1), DEPTH, att));
        let thin_map = plain(self.texture((THIN_MAP, THIN_MAP, 1), DEPTH, att));
        let eye_buf = uniform(bytemuck::bytes_of(&g.eye));
        let eye = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("road eye"),
            layout: &self.eye_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: eye_buf.as_entire_binding() }],
        });
        let mut enc = self.dev.create_command_encoder(&Default::default());
        self.solid.encode_cull(&self.queue, &mut enc, &cam, &ScatterLight::default());
        self.thin.encode_cull(&self.queue, &mut enc, &cam, &ScatterLight::default());
        self.thin.encode_cull_view(&self.queue, &mut enc, 1, &ScatterCamera { view_proj: thin_clip, ..cam }, 0.0);
        {
            let colour = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })
            };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("road pieces"),
                color_attachments: &[colour(&gb[0]), colour(&gb[1]), colour(&gb[2])],
                depth_stencil_attachment: clear(&depth),
                ..Default::default()
            });
            pass.set_bind_group(3, &eye, &[]);
            self.solid.draw(&mut pass);
            pass.set_bind_group(3, &eye, &[]);
            self.thin.draw(&mut pass);
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("thin things from the sun"),
                depth_stencil_attachment: clear(&thin_map),
                ..Default::default()
            });
            self.thin.draw_depth(&mut pass, 1);
        }
        self.wait(enc);
        let lit = plain(self.texture((w, h, 1), LIT, sb));
        let picture = self.texture((v.width, v.height, 1), wgpu::TextureFormat::Rgba8Unorm, sb | wgpu::TextureUsages::COPY_SRC);
        let light1 = self.group(
            &self.light,
            1,
            &[
                (0, Tex(&whole(&maps[0]))),
                (1, Tex(&whole(&maps[1]))),
                (2, Tex(&whole(&maps[2]))),
                (3, Tex(&whole(&maps[3]))),
                (4, Tex(&gb[0])),
                (5, Tex(&gb[1])),
                (6, Tex(&gb[2])),
                (7, Tex(&depth)),
                (8, Tex(&thin_map)),
                (9, Tex(&lit)),
            ],
        );
        let none = [Dust::zeroed()];
        let dust_buf = self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dust"),
            contents: bytemuck::cast_slice(if dust.is_empty() { &none } else { dust }),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let light0 = self.group(&self.light, 0, &[(0, view_buf.as_entire_binding()), (6, dust_buf.as_entire_binding())]);
        let finish0 = self.group(&self.finish, 0, &[(0, view_buf.as_entire_binding())]);
        let finish1 = self.group(&self.finish, 1, &[(0, Tex(&lit)), (1, Tex(&picture.create_view(&Default::default())))]);
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.light);
            pass.set_bind_group(0, &light0, &[]);
            pass.set_bind_group(1, &light1, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            pass.set_pipeline(&self.finish);
            pass.set_bind_group(0, &finish0, &[]);
            pass.set_bind_group(1, &finish1, &[]);
            pass.dispatch_workgroups(v.width.div_ceil(8), v.height.div_ceil(8), 1);
        }
        self.wait(enc);
        Ok(read_back(&self.dev, &self.queue, &picture))
    }
}
