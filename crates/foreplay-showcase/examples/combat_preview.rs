//! Headless preview of the combat layer and the Gaussian causal fields.
//!
//! Renders the island with the regular renderer, then composites on top of it
//! (in an HDR target with a matching reverse-Z depth buffer): the combat
//! draws (hostiles, range, weapon, effects) with a small forward shader and
//! the `CausalFields` overlay pass exactly as the game records it. The
//! occluder depth is rasterized from the layout's height field and the static
//! opaque content, so splats and meshes sink behind terrain and buildings.
//!
//! `cargo run --release -p foreplay-showcase --example combat_preview -- <out_dir> [w h]`
//!
//! Debug switches: `DEBUG_NEAR=1` renders the first-person viewmodel from
//! outside (side, back, eye) instead of the range still (`DRAW_ONLY=i,j`
//! keeps only those draws); `NO_OCC=1` skips the occluder depth.

use std::path::{Path, PathBuf};

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_gameplay::AnimState;
use foreplay_showcase::layout::Layout;
use foreplay_showcase::mesh::{mat, Mesh};
use foreplay_showcase::play::causal::{CausalFields, ImpulseKind};
use foreplay_showcase::play::combat::enemies::EnemyKind;
use foreplay_showcase::play::combat::weapons::WeaponKind;
use foreplay_showcase::play::combat::{Combat, CombatEvents};
use foreplay_showcase::play::hero::InHand;
use foreplay_showcase::play::screen::Screen;
use foreplay_showcase::play::world::IslandWorld;
use foreplay_showcase::play::{OverlayPass, PlayInput};
use foreplay_showcase::render::{Renderer, View, DEPTH, HDR};
use foreplay_showcase::scene::Scene;
use foreplay_showcase::views;
use wgpu::util::DeviceExt;

const DT: f32 = 1.0 / 120.0;
const GROUNDCOVER: u32 = 24;
const NEAR: f32 = 0.25;
/// The captures' grade: `exposure * 0.8` (see `render.rs`).
fn grade(view: &View) -> f32 {
    view.exposure * 0.8
}

const SHADER: &str = r#"
struct U { vp: mat4x4<f32>, cam: vec4<f32>, sun: vec4<f32>, inv_e: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var bg: texture_2d<f32>;

struct BgOut { @builtin(position) pos: vec4<f32> };
@vertex fn vs_bg(@builtin(vertex_index) i: u32) -> BgOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return BgOut(vec4<f32>(p, 0.0, 1.0));
}
@fragment fn fs_bg(i: BgOut) -> @location(0) vec4<f32> {
    // undo the preview tone curve 1 - exp(-x) so the capture round-trips
    let y = min(textureLoad(bg, vec2<i32>(i.pos.xy), 0).rgb, vec3<f32>(0.996));
    return vec4<f32>(-log(1.0 - y) * u.inv_e.x, 1.0);
}

@vertex fn vs_occ(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return u.vp * vec4<f32>(p, 1.0);
}
@vertex fn vs_occ_inst(@location(0) p: vec3<f32>, @location(1) m0: vec4<f32>, @location(2) m1: vec4<f32>, @location(3) m2: vec4<f32>, @location(4) m3: vec4<f32>) -> @builtin(position) vec4<f32> {
    return u.vp * (mat4x4<f32>(m0, m1, m2, m3) * vec4<f32>(p, 1.0));
}

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) wp: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) col: vec4<f32>,
    @location(3) @interpolate(flat) mat: u32,
};
@vertex fn vs_mesh(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) c: vec4<f32>, @location(4) m: u32) -> VOut {
    return VOut(u.vp * vec4<f32>(p, 1.0), p, n, c, m);
}
@fragment fn fs_mesh(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    if (i.mat == 11u) { // EMISSIVE: colour is HDR radiance
        return vec4<f32>(i.col.rgb * i.col.a, i.col.a);
    }
    var n = normalize(i.n);
    if (!ff) { n = -n; }
    let v = normalize(u.cam.xyz - i.wp);
    let l = u.sun.xyz;
    let sun = vec3<f32>(1.0, 0.93, 0.83) * 5.2;
    let sky = vec3<f32>(0.36, 0.46, 0.62) * 1.6;
    let ndl = max(dot(n, l), 0.0);
    var spec_k = 0.04; var rough = 0.6;
    if (i.mat == 6u || i.mat == 20u) { spec_k = 0.55; rough = 0.35; }
    if (i.mat == 15u || i.mat == 7u) { spec_k = 0.08; rough = 0.2; }
    let h = normalize(l + v);
    let a = rough * rough;
    let nh = max(dot(n, h), 0.0);
    let d = a * a / (3.14159 * pow(nh * nh * (a * a - 1.0) + 1.0, 2.0));
    let fres = spec_k + (1.0 - spec_k) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    let alb = i.col.rgb * (1.0 - select(0.0, 0.5, spec_k > 0.3));
    let amb = sky * (0.55 + 0.45 * n.y) + vec3<f32>(0.25, 0.22, 0.18) * (0.5 - 0.5 * n.y);
    let rgb = alb * (sun * ndl + amb) / 3.14159 * 3.14159 * 0.32 + sun * ndl * d * fres * 0.25 + amb * fres * 0.15;
    return vec4<f32>(rgb * i.col.a, i.col.a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uni {
    vp: [[f32; 4]; 4],
    cam: [f32; 4],
    sun: [f32; 4],
    inv_e: [f32; 4],
}

struct Compositor {
    bgl: wgpu::BindGroupLayout,
    p_bg: wgpu::RenderPipeline,
    p_occ: wgpu::RenderPipeline,
    p_occ_inst: wgpu::RenderPipeline,
    /// Instanced props (trees, rocks, ...): positions, instance matrices, vertex count, instance count.
    occ_sets: Vec<(wgpu::Buffer, wgpu::Buffer, u32, u32)>,
    p_mesh: wgpu::RenderPipeline,
    occ_vb: wgpu::Buffer,
    occ_ib: wgpu::Buffer,
    occ_n: u32,
}

fn reverse_z(write: bool) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH,
        depth_write_enabled: Some(write),
        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
        stencil: Default::default(),
        bias: Default::default(),
    }
}

impl Compositor {
    fn new(device: &wgpu::Device, scene: &Scene) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("preview"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let target = |blend: Option<wgpu::BlendState>| [Some(wgpu::ColorTargetState { format: HDR, blend, write_mask: wgpu::ColorWrites::ALL })];
        let opaque = target(None);
        let blended = target(Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING));
        let prim = wgpu::PrimitiveState { cull_mode: None, ..Default::default() };
        let p_bg = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bg"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_bg"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_bg"), targets: &opaque, compilation_options: Default::default() }),
            primitive: prim,
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let occ_layout = wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] };
        let p_occ = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("occluders"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_occ"), buffers: &[Some(occ_layout)], compilation_options: Default::default() },
            fragment: None,
            primitive: prim,
            depth_stencil: Some(reverse_z(true)),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let inst_layout = wgpu::VertexBufferLayout { array_stride: 64, step_mode: wgpu::VertexStepMode::Instance, attributes: &wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4] };
        let p_occ_inst = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("instanced occluders"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_occ_inst"), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] }), Some(inst_layout)], compilation_options: Default::default() },
            fragment: None,
            primitive: prim,
            depth_stencil: Some(reverse_z(true)),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let mesh_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4, 4 => Uint32];
        let mesh_layout = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<foreplay_showcase::mesh::Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &mesh_attrs };
        let p_mesh = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("combat meshes"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_mesh"), buffers: &[Some(mesh_layout)], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_mesh"), targets: &blended, compilation_options: Default::default() }),
            primitive: prim,
            depth_stencil: Some(reverse_z(true)),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        // occluders: the height field (2 m cells) + all static opaque content
        let lay = &scene.layout;
        let step = 2usize;
        let nx = (lay.height.nx - 1) / step + 1;
        let nz = (lay.height.nz - 1) / step + 1;
        let mut pos: Vec<[f32; 3]> = Vec::with_capacity(nx * nz + scene.content.opaque.vertices.len());
        let mut idx: Vec<u32> = Vec::new();
        for j in 0..nz {
            for i in 0..nx {
                let p = lay.height.world(i * step, j * step);
                pos.push([p.x, lay.height.data[lay.height.idx(i * step, j * step)], p.y]);
            }
        }
        for j in 0..nz - 1 {
            for i in 0..nx - 1 {
                let a = (j * nx + i) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                idx.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        for m in [&scene.content.opaque, &scene.roads] {
            let base = pos.len() as u32;
            pos.extend(m.vertices.iter().map(|v| v.pos));
            idx.extend(m.indices.iter().map(|i| i + base));
        }
        let occ_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("occ vb"), contents: bytemuck::cast_slice(&pos), usage: wgpu::BufferUsages::VERTEX });
        let occ_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("occ ib"), contents: bytemuck::cast_slice(&idx), usage: wgpu::BufferUsages::INDEX });
        // Instanced props. Alpha-tested foliage cards are approximated by their
        // opaque core: each card triangle shrunk 40% toward its centroid.
        let mut occ_sets = Vec::new();
        for set in &scene.content.instanced {
            if set.instances.is_empty() {
                continue;
            }
            let mut tris: Vec<[f32; 3]> = Vec::new();
            for t in set.mesh.indices.chunks_exact(3) {
                let v = [t[0], t[1], t[2]].map(|i| set.mesh.vertices[i as usize]);
                match v[0].mat {
                    // procedural ground cover (scene.wgsl material 24) is billboarded in the shader
                    GROUNDCOVER => continue,
                    mat::FOLIAGE => {
                        let c = (Vec3::from(v[0].pos) + Vec3::from(v[1].pos) + Vec3::from(v[2].pos)) / 3.0;
                        tris.extend(v.iter().map(|x| (c + (Vec3::from(x.pos) - c) * 0.6).to_array()));
                    }
                    _ => tris.extend(v.iter().map(|x| x.pos)),
                }
            }
            if tris.is_empty() {
                continue;
            }
            let mats: Vec<[[f32; 4]; 4]> = set.instances.iter().map(|i| i.matrix().to_cols_array_2d()).collect();
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("occ set vb"), contents: bytemuck::cast_slice(&tris), usage: wgpu::BufferUsages::VERTEX });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("occ set inst"), contents: bytemuck::cast_slice(&mats), usage: wgpu::BufferUsages::VERTEX });
            occ_sets.push((vb, ib, tris.len() as u32, mats.len() as u32));
        }
        Self { bgl, p_bg, p_occ, p_occ_inst, occ_sets, p_mesh, occ_vb, occ_ib, occ_n: idx.len() as u32 }
    }
}

#[allow(deprecated)]
fn view_proj(view: &View, w: u32, h: u32) -> Mat4 {
    Mat4::perspective_infinite_reverse_rh(view.fov_deg.to_radians(), w as f32 / h as f32, NEAR) * Mat4::look_at_rh(view.eye, view.target, Vec3::Y)
}

fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => s * f32::INFINITY,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

fn srgb_encode(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let y = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (y * 255.0 + 0.5) as u8
}

/// One composite: `bg` (the regular capture), then combat meshes, then the causal pass.
#[allow(clippy::too_many_arguments)]
fn composite(r: &Renderer, comp: &Compositor, view: &View, bg: &image::RgbaImage, draws: &[(std::sync::Arc<Mesh>, Mat4)], fields: Option<&mut CausalFields>, t: f32, out: &Path) {
    let (device, queue) = (&r.device, &r.queue);
    let (w, h) = bg.dimensions();
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let tex = |label, format, usage| device.create_texture(&wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[] });
    let rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
    let hdr = tex("hdr", HDR, rt);
    let depth = tex("depth", DEPTH, rt);
    let bg_tex = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor { label: Some("bg"), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8UnormSrgb, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] },
        wgpu::util::TextureDataOrder::LayerMajor,
        bg.as_raw(),
    );
    let vp = view_proj(view, w, h);
    let e = grade(view);
    let uni = Uni { vp: vp.to_cols_array_2d(), cam: view.eye.extend(1.0).to_array(), sun: foreplay_showcase::render::sun_dir().extend(0.0).to_array(), inv_e: [1.0 / e, 0.0, 0.0, 0.0] };
    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&uni), usage: wgpu::BufferUsages::UNIFORM });
    let bg_view = bg_tex.create_view(&Default::default());
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &comp.bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bg_view) }],
    });
    // dynamic meshes, pre-transformed into one buffer
    let mut world = Mesh::default();
    for (m, xf) in draws {
        world.append(m, *xf);
    }
    let mvb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&world.vertices).iter().copied().chain([0u8; 64]).collect::<Vec<u8>>().as_slice(), usage: wgpu::BufferUsages::VERTEX });
    let mib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&world.indices).iter().copied().chain([0u8; 4]).collect::<Vec<u8>>().as_slice(), usage: wgpu::BufferUsages::INDEX });

    let hdr_v = hdr.create_view(&Default::default());
    let depth_v = depth.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bg"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &hdr_v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            ..Default::default()
        });
        rp.set_bind_group(0, &bind, &[]);
        rp.set_pipeline(&comp.p_bg);
        rp.draw(0..3, 0..1);
    }
    {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("occluders"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_v, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
            ..Default::default()
        });
        rp.set_bind_group(0, &bind, &[]);
        rp.set_pipeline(&comp.p_occ);
        rp.set_vertex_buffer(0, comp.occ_vb.slice(..));
        rp.set_index_buffer(comp.occ_ib.slice(..), wgpu::IndexFormat::Uint32);
        if std::env::var("NO_OCC").is_err() {
            rp.draw_indexed(0..comp.occ_n, 0, 0..1);
            rp.set_pipeline(&comp.p_occ_inst);
            for (vb, ib, nv, ni) in &comp.occ_sets {
                rp.set_vertex_buffer(0, vb.slice(..));
                rp.set_vertex_buffer(1, ib.slice(..));
                rp.draw(0..*nv, 0..*ni);
            }
        }
    }
    if !world.indices.is_empty() {
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("combat"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &hdr_v, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_v, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
            ..Default::default()
        });
        rp.set_bind_group(0, &bind, &[]);
        rp.set_pipeline(&comp.p_mesh);
        rp.set_vertex_buffer(0, mvb.slice(..));
        rp.set_index_buffer(mib.slice(..), wgpu::IndexFormat::Uint32);
        rp.draw_indexed(0..world.indices.len() as u32, 0, 0..1);
    }
    if let Some(f) = fields {
        f.prepare(device, queue, HDR);
        f.record(device, queue, &mut enc, &hdr_v, &depth_v, vp, view.eye, t);
    }
    // read back the HDR target and apply the preview curve
    let bpr = (w * 8).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (bpr * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    enc.copy_texture_to_buffer(hdr.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } }, size);
    queue.submit([enc.finish()]);
    let slice = buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let data = slice.get_mapped_range().expect("map");
    let mut img = image::RgbImage::new(w, h);
    for y in 0..h {
        let row: &[u16] = bytemuck::cast_slice(&data[(y * bpr) as usize..(y * bpr + w * 8) as usize]);
        for x in 0..w {
            let px = &row[(x * 4) as usize..(x * 4 + 3) as usize];
            let c = [0, 1, 2].map(|k| srgb_encode(1.0 - (-f16_to_f32(px[k]).max(0.0) * e).exp()));
            img.put_pixel(x, y, image::Rgb(c));
        }
    }
    drop(data);
    buf.unmap();
    img.save(out).expect("save");
    eprintln!("[preview] {}", out.display());
}

fn body(pos: Vec3, yaw: f32) -> AnimState {
    AnimState { pos, yaw, grounded: true, ..Default::default() }
}

fn flat(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z).normalize_or(Vec3::Z)
}

fn feed(fields: &mut CausalFields, ev: &CombatEvents) {
    for &(p, s, k) in &ev.causal {
        fields.impulse(p, s, k);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| "captures/combat".into()));
    let w: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1280);
    let h: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(720);
    std::fs::create_dir_all(&out_dir).expect("mkdir");
    let scene = Scene::build();
    let mut r = Renderer::new(&scene).expect("renderer");
    let comp = Compositor::new(&r.device, &scene);
    let lay: &Layout = &scene.layout;
    let world = IslandWorld::new(lay);
    let wind = Vec3::new(2.0, 0.0, 1.0);
    let t0 = std::time::Instant::now();
    let mut fields = CausalFields::new(lay);
    eprintln!("[preview] causal prewarm {:?}, {} splats", t0.elapsed(), fields.splat_count());

    // 1. falls mist: the wide falls view and a close one at the first fall's foot
    let mut shots: Vec<View> = views::all(lay).into_iter().filter(|v| v.name == "03b_falls_wide").collect();
    if let Some(f) = lay.falls.first() {
        let out = flat(Vec3::new(lay.pool_center.x - f.foot.x, 0.0, lay.pool_center.z - f.foot.z));
        let side = Vec3::new(-out.z, 0.0, out.x);
        let eye = f.foot + out * 55.0 + side * 22.0 + Vec3::Y * 9.0;
        let target = f.foot + Vec3::Y * 10.0;
        shots.push(View { name: "falls0_mist".into(), eye, target, fov_deg: 62.0, time: 12.0, shadow_center: f.foot, shadow_radius: 140.0, exposure: 0.78 });
    }
    for (k, v) in shots.iter().enumerate() {
        fields.set_camera(v.eye);
        for i in 0..60 {
            fields.step(1.0 / 60.0, 6.0 + (k * 60 + i) as f32 / 60.0, wind);
        }
        let bg = r.render(v, w, h, 1.0);
        bg.save(out_dir.join(format!("{}_bare.png", v.name))).expect("save");
        composite(&r, &comp, v, &bg, &[], Some(&mut fields), 8.0, &out_dir.join(format!("{}_causal.png", v.name)));
    }

    // 2. third person at the bunker: rifle fire on the door guards, a blast in the yard
    {
        let f = Vec3::new(lay.bunker_yaw.sin(), 0.0, lay.bunker_yaw.cos());
        let s = Vec3::new(f.z, 0.0, -f.x);
        let g = |p: Vec3| Vec3::new(p.x, lay.h(p.x, p.z), p.z);
        let me = g(lay.bunker_door + f * 18.0 + s * 3.0);
        let mut c = Combat::new(lay);
        c.weapon = WeaponKind::Rifle;
        let f2 = &mut fields;
        let aim_at = |c: &Combat| c.enemies.iter().filter(|e| e.alive() && e.kind == EnemyKind::Raider).min_by(|a, b| a.pos.distance(me).total_cmp(&b.pos.distance(me))).map(|e| e.pos + Vec3::Y * 1.2);
        let mut t = 0.0;
        let n = 120 * 3;
        for i in 0..n {
            let tgt = aim_at(&c).unwrap_or(lay.bunker_door + Vec3::Y * 2.0);
            let dir = (tgt - (me + Vec3::Y * 1.5)).normalize();
            let yaw = dir.x.atan2(dir.z);
            let cam_eye = me + Vec3::Y * 1.75 - flat(dir) * 3.2 + Vec3::new(flat(dir).z, 0.0, -flat(dir).x) * -0.7;
            let input = PlayInput { fire: i % 50 < 24 && i > 40, aim: true, ..Default::default() };
            c.revive();
            let ev = c.step_120hz(&input, &body(me, yaw), cam_eye, dir, false, &world, t);
            feed(f2, &ev);
            if i == n - 70 {
                f2.impulse(lay.bunker_door + f * 9.0 - s * 4.0, 1.0, ImpulseKind::Explosion);
            }
            f2.set_camera(cam_eye);
            if i % 2 == 0 {
                f2.step(2.0 * DT, t, wind);
            }
            for e in c.enemies.iter_mut() {
                // keep them up for the still; the kill path is covered by tests
                if e.duel.hp < 30.0 {
                    e.duel.hp = 30.0;
                }
            }
            t += DT;
        }
        let tgt = aim_at(&c).unwrap_or(lay.bunker_door);
        let dir = (tgt - (me + Vec3::Y * 1.5)).normalize();
        let fd = flat(dir);
        let right = Vec3::new(fd.z, 0.0, -fd.x) * -1.0;
        let eye = me + Vec3::Y * 2.2 - fd * 5.5 + right * 1.6;
        let view = View { name: "bunker_3p".into(), eye, target: tgt + Vec3::Y * 0.3, fov_deg: 58.0, time: 12.0, shadow_center: me, shadow_radius: 90.0, exposure: 0.78 };
        // the hero's hand socket: right hand at chest height, barrel along the aim
        let hand = Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, dir), me + Vec3::Y * 1.38 + Vec3::new(fd.z, 0.0, -fd.x) * -0.22);
        let mut draws: Vec<(std::sync::Arc<Mesh>, Mat4)> = Vec::new();
        c.set_hand(hand, true);
        if let InHand::This(mesh) = c.gun_in_hand() {
            draws.push((mesh, hand));
        }
        draws.extend(c.draws(t).into_iter().map(|d| (d.mesh, d.model)));
        let bg = r.render(&view, w, h, 1.0);
        bg.save(out_dir.join("bunker_3p_bare.png")).expect("save");
        composite(&r, &comp, &view, &bg, &draws, Some(f2), t, &out_dir.join("bunker_3p_combat.png"));
        print_display(&c, false);
    }

    // 3. first person on the range below the lookout: carbine, ADS, steel plates
    {
        let mut c = Combat::new(lay);
        let stand = c.range.stand;
        let eye = stand + Vec3::Y * 1.62;
        let plate = |c: &Combat, k: usize, t: f32| c.range.plates[k.min(c.range.plates.len() - 1)].center(t);
        let mut t = 0.0;
        let mut last = CombatEvents::default();
        let n = 120 * 3 + 7;
        for i in 0..n {
            let k = 1 + (i / 90) % 3;
            let dir = (plate(&c, k, t) - eye).normalize();
            let input = PlayInput { fire: i % 30 == 0 || i == n - 3, aim: i > 60, ..Default::default() };
            c.revive();
            last = c.step_120hz(&input, &body(stand, dir.x.atan2(dir.z)), eye, dir, true, &world, t);
            feed(&mut fields, &last);
            fields.set_camera(eye);
            fields.step(DT, t, wind);
            t += DT;
        }
        let dir = (plate(&c, 2, t) - eye).normalize();
        let view = View { name: "range_fps".into(), eye, target: eye + dir, fov_deg: 90.0 * last.fov_scale.clamp(0.5, 1.0), time: 12.0, shadow_center: stand, shadow_radius: 120.0, exposure: 0.78 };
        let draws: Vec<(std::sync::Arc<Mesh>, Mat4)> = c.draws(t).into_iter().map(|d| (d.mesh, d.model)).collect();
        if std::env::var("DEBUG_NEAR").is_ok() {
            // inspect the viewmodel assembly from outside: side and top
            let side = Vec3::new(dir.z, 0.0, -dir.x).normalize();
            let draws: Vec<_> = match std::env::var("DRAW_ONLY") {
                Ok(list) => {
                    let keep: Vec<usize> = list.split(',').filter_map(|x| x.parse().ok()).collect();
                    draws.iter().enumerate().filter(|(k, _)| keep.contains(k)).map(|(_, d)| d.clone()).collect()
                }
                Err(_) => draws.clone(),
            };
            for (name, off, fov) in [("vm_side", side * 1.2 + Vec3::Y * 0.1, 50.0), ("vm_back", -dir * 1.0 + Vec3::Y * 0.5 + side * 0.4, 50.0), ("vm_eye", -dir * 0.4, view.fov_deg)] {
                let v = View { name: name.into(), eye: eye + off + dir * 0.4, target: eye + dir * 0.4 + dir * 0.4 * (name == "vm_eye") as i32 as f32, fov_deg: fov, time: 12.0, shadow_center: stand, shadow_radius: 60.0, exposure: 0.78 };
                let bg = image::RgbaImage::from_pixel(w, h, image::Rgba([150, 170, 190, 255]));
                composite(&r, &comp, &v, &bg, &draws, None, t, &out_dir.join(format!("{name}.png")));
            }
            return;
        }
        let bg = r.render(&view, w, h, 1.0);
        bg.save(out_dir.join("range_fps_bare.png")).expect("save");
        composite(&r, &comp, &view, &bg, &draws, Some(&mut fields), t, &out_dir.join("range_fps_combat.png"));
        eprintln!("[range] plate hits {}", c.range.total_hits);
        print_display(&c, true);
    }
}

/// Every word on the player's display.
fn print_display(c: &Combat, first_person: bool) {
    let mut s = Screen::default();
    c.show(&mut s, first_person, true);
    s.words().for_each(|w| eprintln!("[hud] {w}"));
}
