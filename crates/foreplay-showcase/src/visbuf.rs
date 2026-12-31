//! Nanite-style visibility-buffer path for the island's merged static geometry
//! (default; `FP_VISBUF=0` / `--no-visbuf` for the forward path).
//!
//! Whatever static mesh the scene builds (`scene.content.opaque`: town,
//! harbour, props, cliffs) is split by material: alpha-tested cards
//! (`mat::FOLIAGE`, groundcover) stay forward; everything else goes through
//! the engine's cluster DAG (`foreplay_render::nanite_cluster_gpu`):
//!
//! 1. build: `ClusterDagBuilder` packs <=128-triangle Morton clusters and a
//!    QEM LOD hierarchy whose simplified clusters reuse the original vertices,
//!    so one vertex buffer (the island's own `mesh::Vertex`) serves every LOD;
//! 2. per view: the terrain's depth becomes a reverse-Z Hi-Z pyramid,
//!    `cs_cull_clusters` runs frustum + normal-cone + screen-space-error LOD
//!    cut + Hi-Z occlusion and compacts the survivors;
//! 3. one indirect draw rasterises the survivors into an `R32Uint` triangle-id
//!    buffer (vertex pulling, `shaders/visbuf.wgsl`);
//! 4. a full-screen resolve evaluates the forward material switch
//!    (`object_shade` in scene.wgsl) once per pixel with analytic derivatives.
//!
//! Transparent water, glass, grass, characters, cars, particles and the
//! instanced sets keep their forward passes. Shadow maps still draw the full
//! static mesh (unchanged).

#[path = "visbuf_cook.rs"]
mod cook;

use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Mat4, Vec3};
use foreplay_render::nanite_cluster_gpu as nc;
use wgpu::util::DeviceExt;
use cook::Cooked;

/// Is the visibility-buffer path on? Default yes: at today's density it
/// renders the same image (pixel diff in the commit notes) and no frame got
/// slower. `FP_VISBUF=0` / `--no-visbuf` fall back to the forward path
/// (`FP_VISBUF=1` / `--visbuf` force it on).
pub fn requested() -> bool {
    match std::env::var("FP_VISBUF") {
        Ok(v) => v != "0",
        Err(_) => !std::env::args().any(|a| a == "--no-visbuf"),
    }
}

/// Materials the resolve pass cannot shade (alpha-tested: they need `discard`
/// at raster time), so they stay in the forward pass.
fn forward_only(m: u32) -> bool {
    m == mat::FOLIAGE || m == 24
}

/// Two-sided materials (cards, cloth, glass): never cone-culled.
fn two_sided(m: u32) -> bool {
    matches!(m, mat::FOLIAGE | mat::FABRIC | mat::CLOTH | mat::GLASS_DARK | mat::GLASS_CLEAR)
}

/// What the build produced (printed, and used by the bench report).
#[derive(Clone, Debug, Default)]
pub struct BuildStats {
    pub lod0_tris: u32,
    pub forward_tris: u32,
    pub clusters: u32,
    pub lod_tris: Vec<u32>,
    pub build_ms: f32,
}

#[allow(missing_debug_implementations)]
pub struct VisbufStatic {
    /// Static vertices ([`Packed`]) as a storage buffer.
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    culler: nc::NaniteClusterCullerGpu,
    hiz: Option<nc::NaniteHiZPyramid>,
    bg_raster: wgpu::BindGroup,
    bgl_resolve: wgpu::BindGroupLayout,
    p_raster: wgpu::RenderPipeline,
    /// Fixed-function raster (`INDEXED_FEATURES`): pipeline and its cluster-list bind group.
    indexed: Option<(wgpu::RenderPipeline, wgpu::BindGroup)>,
    p_resolve: wgpu::RenderPipeline,
    /// Per-size id buffer and its resolve bind group.
    targets: Vec<(u32, u32, wgpu::Texture, wgpu::TextureView, wgpu::BindGroup)>,
    /// Alpha-tested static triangles drawn forward: vertices, indices and how many.
    pub forward: Option<(wgpu::Buffer, wgpu::Buffer, u32)>,
    pub stats: BuildStats,
    /// Screen-space error budget (px) of the DAG cut; `FP_VISBUF_LOD=0` forces LOD0.
    pub pixel_error: f32,
    pub lod: bool,
    pub hiz_on: bool,
    /// The same shapes within [`NEAR_ERROR`], for the near shadow map.
    pub coarse: Mesh,
    /// Within [`WIDE_ERROR`], for the wide shadow map and ray-traced reflections.
    pub rough: Mesh,
}

/// How far, in metres, the simpler shapes may stray from the real ones: about a texel of the
/// shadow map that draws them.
const NEAR_ERROR: f32 = 0.02;
const WIDE_ERROR: f32 = 0.10;

pub const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// Device features of the indexed id raster (`visbuf_indexed.wgsl`,
/// `FP_VISBUF_INDEXED=1`). The default raster pulls vertices in one
/// `draw_indirect`: on llvmpipe the per-draw cost of ~10^5 indirect draws
/// outweighs the vertex-cache reuse (measured slower at 15M triangles).
pub const INDEXED_FEATURES: wgpu::Features = wgpu::Features::PRIMITIVE_INDEX.union(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT).union(wgpu::Features::INDIRECT_FIRST_INSTANCE);

/// A [`Vertex`] in 40 bytes for the graphics card, 24 fewer: read by `vb_unpack` (visbuf.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Packed {
    pos: [f32; 3],
    /// Octahedral, 12 bits each, and the wind weight in the top 8.
    normal_wind: u32,
    uv: [f32; 2],
    /// Red and green as half floats.
    rg: u32,
    /// Blue as a half float, ambient occlusion in 8 bits, material in 8.
    b_ao_mat: u32,
    /// Often a height in metres, so whole.
    alpha: f32,
    aux: f32,
}

/// Attributes of [`Packed`] for `visbuf_indexed.wgsl`.
const PACKED_ATTRS: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32, 2 => Float32x2, 3 => Uint32, 4 => Uint32, 5 => Float32, 6 => Float32];

impl Packed {
    fn new(v: &Vertex) -> Self {
        let n = Vec3::from(v.normal);
        let n = n / (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-9);
        let flip = |a: f32, b: f32| (1.0 - b.abs()) * if a >= 0.0 { 1.0 } else { -1.0 };
        let (x, y) = if n.z >= 0.0 { (n.x, n.y) } else { (flip(n.x, n.y), flip(n.y, n.x)) };
        let oct = |a: f32| ((a.clamp(-1.0, 1.0) * 0.5 + 0.5) * 4094.0).round() as u32;
        let byte = |a: f32| (a.clamp(0.0, 1.0) * 255.0).round() as u32;
        let half = |a: f32| u32::from(half::f16::from_f32(a.clamp(-65000.0, 65000.0)).to_bits());
        debug_assert!(v.mat < 256, "material {} needs more than 8 bits", v.mat);
        Self {
            pos: v.pos,
            normal_wind: oct(x) | oct(y) << 12 | byte(v.wind) << 24,
            uv: v.uv,
            rg: half(v.color[0]) | half(v.color[1]) << 16,
            b_ao_mat: half(v.color[2]) | byte(v.ao) << 16 | v.mat << 24,
            alpha: v.color[3],
            // a ground level (plus 1000) seeds the look of a wall: see `wall_heights`
            aux: if v.aux > 500.0 { ((v.aux * 64.0).floor() + 0.5) / 64.0 } else { v.aux },
        }
    }
}

/// Same packed bytes as a single collect, with bounded CPU scratch.
fn stream_packed(vertices: &[Vertex], mut write: impl FnMut(&[u8])) {
    const BATCH: usize = 4096;
    let mut packed = Vec::with_capacity(BATCH);
    for part in vertices.chunks(BATCH) {
        packed.clear();
        packed.extend(part.iter().map(Packed::new));
        write(bytemuck::cast_slice(&packed));
    }
}

fn vertex_buffer(device: &wgpu::Device, vertices: &[Vertex], upload: wgpu::BufferUsages) -> wgpu::Buffer {
    let size = vertices.len() * size_of::<Packed>();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("visbuf vertices"),
        size: size as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE | upload,
        mapped_at_creation: size > 0,
    });
    if size > 0 {
        let mut dst = buffer.get_mapped_range_mut(..).expect("mapped visbuf vertices");
        let mut offset = 0;
        stream_packed(vertices, |bytes| {
            dst.slice(offset..offset + bytes.len()).copy_from_slice(bytes);
            offset += bytes.len();
        });
        debug_assert_eq!(offset, size);
        drop(dst);
        buffer.unmap();
    }
    buffer
}

/// Storage bindings are capped at 128 MiB (llvmpipe, wgpu default): the
/// vertex buffer is bound as `VB_CHUNKS` ranges of `VB_CHUNK` vertices (40 B each)
/// and the index buffer as `IX_CHUNKS` ranges of 2^25 indices (visbuf.wgsl).
const VB_CHUNK: usize = 3_276_800;
const _: () = assert!(std::mem::size_of::<Packed>() == 40 && VB_CHUNK * 40 <= 128 << 20 && (VB_CHUNK * 40).is_multiple_of(256), "visbuf.wgsl reads Packed as 10 words");
const VB_CHUNKS: usize = 8;
const IX_CHUNK_SHIFT: usize = 25;
const IX_CHUNKS: usize = 4;
/// WGSL bindings: vertex chunks 0, 4, 5, 6, 8..11; index chunks 1, 7, 12, 13.
const GEO_BINDINGS: [u32; VB_CHUNKS + IX_CHUNKS] = [0, 4, 5, 6, 8, 9, 10, 11, 1, 7, 12, 13];
/// Storage buffers one stage needs (geometry chunks + the cluster list / deform field).
pub const STORAGE_PER_STAGE: u32 = (VB_CHUNKS + IX_CHUNKS + 1) as u32;

fn chunk_binding(buf: &wgpu::Buffer, k: usize, chunk: u64) -> wgpu::BindingResource<'_> {
    let size = buf.size();
    let off = k as u64 * chunk;
    // chunks past the end bind the first 256 bytes (never read)
    let (off, len) = if off < size { (off, (size - off).min(chunk)) } else { (0, size.min(256)) };
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: buf, offset: off, size: std::num::NonZeroU64::new(len) })
}

fn geo_entries<'a>(vb: &'a wgpu::Buffer, ib: &'a wgpu::Buffer) -> Vec<wgpu::BindGroupEntry<'a>> {
    let vchunk = (std::mem::size_of::<Packed>() * VB_CHUNK) as u64;
    let ichunk = 4u64 << IX_CHUNK_SHIFT;
    let mut e: Vec<wgpu::BindGroupEntry> = (0..VB_CHUNKS).map(|k| wgpu::BindGroupEntry { binding: GEO_BINDINGS[k], resource: chunk_binding(vb, k, vchunk) }).collect();
    e.extend((0..IX_CHUNKS).map(|k| wgpu::BindGroupEntry { binding: GEO_BINDINGS[VB_CHUNKS + k], resource: chunk_binding(ib, k, ichunk) }));
    e
}

impl VisbufStatic {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        m: &Mesh,
        main_bgl: &wgpu::BindGroupLayout,
        module: &wgpu::ShaderModule,
        indexed_module: Option<&wgpu::ShaderModule>,
        hdr: wgpu::TextureFormat,
        depth: wgpu::TextureFormat,
    ) -> Option<Self> {
        let t0 = std::time::Instant::now();
        if device.limits().max_storage_buffers_per_shader_stage < STORAGE_PER_STAGE {
            crate::load_log::note(&format!("[visbuf] needs {STORAGE_PER_STAGE} storage buffers per stage, device has {}", device.limits().max_storage_buffers_per_shader_stage));
            return None;
        }
        let welded;
        let Cooked { made, forward: fwd_idx, clusters: mut gpu_clusters, indices: dag_indices, lod_tris, .. } = {
            let c = Cooked::of(m)?;
            let count = c.vertex_count();
            if count > VB_CHUNKS * VB_CHUNK {
                crate::load_log::note(&format!("[visbuf] {count} vertices with the coarser levels exceed the {} the resolve can address", VB_CHUNKS * VB_CHUNK));
                return None;
            }
            if c.indices.len() > IX_CHUNKS << IX_CHUNK_SHIFT {
                crate::load_log::note(&format!("[visbuf] {} DAG indices exceed the {} the resolve can address", c.indices.len(), IX_CHUNKS << IX_CHUNK_SHIFT));
                return None;
            }
            welded = Mesh { vertices: c.vertices(m), indices: Vec::new() };
            c
        };
        let made_count = made.len();
        drop(made);
        let m = &welded;
        // two-sided materials anywhere in a cluster (any LOD) disable its cone
        for gc in &mut gpu_clusters {
            if dag_indices[cook::range(gc)].iter().any(|&i| two_sided(m.vertices[i as usize].mat)) {
                gc.normal_cone[3] = 2.0;
            }
        }
        // whether a cut at an error of `e` metres takes this cluster
        let at = |c: &nc::GpuClusterBounds, e: f32| {
            let [own, parents] = cook::errors(c);
            own <= e && parents > e
        };
        if std::env::var("FP_VISBUF_DEBUG").is_ok() {
            // LOD0 triangles that never got a parent, per material
            let mut roots: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
            for c in gpu_clusters.iter().filter(|c| cook::level(c) == 0) {
                let r = cook::range(c);
                let e = roots.entry(m.vertices[dag_indices[r.start] as usize].mat).or_default();
                e.0 += r.len() as u64 / 3;
                if cook::errors(c)[1] > 1e20 {
                    e.1 += r.len() as u64 / 3;
                }
            }
            crate::load_log::note(&format!("[visbuf] LOD0 tris per material (total, without parent): {roots:?}"));
            for e in [0.002f32, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5] {
                let mut by: std::collections::BTreeMap<u32, u32> = Default::default();
                for c in gpu_clusters.iter().filter(|c| at(c, e)) {
                    let r = cook::range(c);
                    *by.entry(m.vertices[dag_indices[r.start] as usize].mat).or_default() += r.len() as u32 / 3;
                }
                crate::load_log::note(&format!("[visbuf] {} tris at {e} m: {by:?}", by.values().sum::<u32>()));
            }
        }
        // one cut through the DAG at a fixed error in metres: every group is taken whole at one level
        let cut = |e: f32| {
            let idx = gpu_clusters.iter().filter(|c| at(c, e)).flat_map(|c| &dag_indices[cook::range(c)]).chain(&fwd_idx);
            picked(m, idx.copied())
        };
        let (coarse, rough) = (cut(NEAR_ERROR), cut(WIDE_ERROR));
        let n = gpu_clusters.len() as u32;
        let instances = [nc::GpuClusterInstance::new(Mat4::IDENTITY, [1.0; 4], 0, n, 0, 0)];
        let descs: Vec<nc::GpuClusterDrawDesc> = (0..n).map(|k| nc::GpuClusterDrawDesc { instance_index: 0, cluster_index: k, base_vertex: 0, draw_flags: 0 }).collect();
        let culler = match nc::NaniteClusterCullerGpu::new(device, &gpu_clusters, &instances, &descs) {
            Ok(c) => c,
            Err(e) => {
                crate::load_log::note(&format!("[visbuf] culler unavailable: {e}"));
                return None;
            }
        };
        drop((gpu_clusters, descs));
        let upload = crate::render::static_upload_usage(device);
        let vb = vertex_buffer(device, &m.vertices, upload);
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("visbuf dag indices"), contents: bytemuck::cast_slice(&dag_indices),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDEX | upload,
        });
        drop(dag_indices);
        let forward = (!fwd_idx.is_empty()).then(|| {
            // drawn like any other object, so with whole vertices of its own
            let f = picked(m, fwd_idx.iter().copied());
            let buf = |label, contents: &[u8], usage: wgpu::BufferUsages| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: usage | upload });
            let vb = buf("visbuf forward vertices", bytemuck::cast_slice::<Vertex, u8>(&f.vertices), wgpu::BufferUsages::VERTEX);
            (vb, buf("visbuf forward rest", bytemuck::cast_slice(&f.indices), wgpu::BufferUsages::INDEX), f.indices.len() as u32)
        });

        let forward_tris = (fwd_idx.len() / 3) as u32;
        drop((welded, fwd_idx));
        use wgpu::{BindGroupLayoutEntry as E, BindingType as B, ShaderStages as S};
        let sto = |binding: u32, vis: S| E { binding, visibility: vis, ty: B::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let geo_bindings = |vis: S| GEO_BINDINGS.iter().map(move |&b| sto(b, vis));
        let bgl_raster = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("visbuf raster"), entries: &geo_bindings(S::VERTEX).chain([sto(2, S::VERTEX)]).collect::<Vec<_>>() });
        let tex_id = E { binding: 3, visibility: S::FRAGMENT, ty: B::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let bgl_resolve = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("visbuf resolve"), entries: &geo_bindings(S::FRAGMENT).chain([tex_id]).collect::<Vec<_>>() });
        let mut entries = geo_entries(&vb, &ib);
        entries.push(wgpu::BindGroupEntry { binding: 2, resource: culler.visible_draws_buffer().as_entire_binding() });
        let bg_raster = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("visbuf raster"), layout: &bgl_raster, entries: &entries });
        let pl = |l: &wgpu::BindGroupLayout| device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("visbuf"), bind_group_layouts: &[Some(main_bgl), None, None, Some(l)], immediate_size: 0 });
        let ds = |write: bool, cmp: wgpu::CompareFunction| wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(write), depth_compare: Some(cmp), stencil: Default::default(), bias: Default::default() };
        let pipe_with = |module: &wgpu::ShaderModule, buffers: &[Option<wgpu::VertexBufferLayout>], label: &str, layout: &wgpu::PipelineLayout, vs: &str, fs: &str, fmt: wgpu::TextureFormat, d: wgpu::DepthStencilState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module, entry_point: Some(vs), buffers, compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState { module, entry_point: Some(fs), targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: None, write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(d),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipe = |label: &str, layout: &wgpu::PipelineLayout, vs: &str, fs: &str, fmt: wgpu::TextureFormat, d: wgpu::DepthStencilState| pipe_with(module, &[], label, layout, vs, fs, fmt, d);
        let indexed = indexed_module.map(|im| {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("visbuf indexed"), entries: &[sto(2, S::FRAGMENT)] });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("visbuf indexed"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry { binding: 2, resource: culler.visible_draws_buffer().as_entire_binding() }],
            });
            let vl = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Packed>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &PACKED_ATTRS };
            let p = pipe_with(im, &[Some(vl)], "visbuf raster indexed", &pl(&bgl), "vs_visbuf_indexed", "fs_visbuf_indexed", ID_FORMAT, ds(true, wgpu::CompareFunction::GreaterEqual));
            (p, bg)
        });
        crate::load_log::note(&format!("[visbuf] id raster: {}", if indexed.is_some() { "indexed multi-draw-indirect-count + primitive_index" } else { "vertex pulling, one draw_indirect" }));
        let p_raster = pipe("visbuf raster", &pl(&bgl_raster), "vs_visbuf", "fs_visbuf", ID_FORMAT, ds(true, wgpu::CompareFunction::GreaterEqual));
        let p_resolve = pipe("visbuf resolve", &pl(&bgl_resolve), "vs_fullscreen", "fs_visbuf_resolve", hdr, ds(false, wgpu::CompareFunction::Always));

        let stats = BuildStats {
            lod0_tris: lod_tris.first().copied().unwrap_or(0),
            forward_tris,
            clusters: n,
            lod_tris,
            build_ms: t0.elapsed().as_secs_f32() * 1000.0,
        };
        crate::load_log::note(&format!(
            "[visbuf] static DAG: {} tris -> {} clusters, LOD tris {:?}, {} alpha-tested tris stay forward ({:.0} ms)",
            stats.lod0_tris, stats.clusters, stats.lod_tris, stats.forward_tris, stats.build_ms
        ));
        crate::load_log::note(&format!("[visbuf] {} vertices were made for coarser levels; near shadows {} tris, wide shadows and reflections {} tris", made_count, coarse.triangle_count(), rough.triangle_count()));
        let env_f = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f32>().ok());
        Some(Self {
            vb,
            ib,
            culler,
            hiz: None,
            bg_raster,
            bgl_resolve,
            p_raster,
            indexed,
            p_resolve,
            targets: Vec::new(),
            forward,
            stats,
            pixel_error: env_f("FP_VISBUF_PIXEL_ERROR").unwrap_or(1.0),
            lod: std::env::var("FP_VISBUF_LOD").map(|v| v != "0").unwrap_or(true),
            hiz_on: std::env::var("FP_VISBUF_HIZ").map(|v| v != "0").unwrap_or(true),
            coarse,
            rough,
        })
    }

    fn target(&mut self, device: &wgpu::Device, w: u32, h: u32) -> usize {
        if let Some(k) = self.targets.iter().position(|t| t.0 == w && t.1 == h) {
            return k;
        }
        if self.targets.len() >= 3 {
            self.targets.remove(0);
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("visbuf ids"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: ID_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let mut entries = geo_entries(&self.vb, &self.ib);
        entries.push(wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&view) });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("visbuf resolve"), layout: &self.bgl_resolve, entries: &entries });
        self.targets.push((w, h, tex, view, bg));
        self.targets.len() - 1
    }

    /// Prepare the per-size id buffer and Hi-Z pyramid (before encoding).
    pub fn prepare(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        self.target(device, w, h);
        match &mut self.hiz {
            Some(hz) => {
                if hz.resize_if_needed(device, w, h) {
                    self.culler.clear_hiz();
                }
            }
            None => self.hiz = Some(nc::NaniteHiZPyramid::new_reverse_z(device, w, h)),
        }
        if let Some(hz) = &self.hiz {
            self.culler.bind_hiz(device, hz);
        }
    }

    /// Hi-Z from the depth drawn so far (sky + terrain), then GPU cluster culling.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_cull(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, vp: Mat4, proj: Mat4, eye: Vec3, near: f32, w: u32, h: u32) {
        let mut params = nc::NaniteCullParams::new(vp, proj, eye, near, w, h);
        params.pixel_error_threshold = self.pixel_error;
        if !self.lod {
            params.cull_flags &= !nc::CULL_FLAG_LOD;
        }
        if self.indexed.is_some() {
            params.cull_flags |= nc::CULL_FLAG_FIRST_INSTANCE_SLOT;
        }
        match self.hiz.as_ref().filter(|_| self.hiz_on) {
            Some(hz) => {
                hz.encode_build(device, enc, depth);
                self.culler.encode_cull_bound_hiz(queue, enc, &params, hz, Some(nc::reverse_z_to_standard() * vp), nc::DEFAULT_HIZ_DEPTH_BIAS, false);
            }
            None => self.culler.encode_cull(queue, enc, &params),
        }
    }

    /// One indirect draw of every surviving cluster into the id buffer
    /// (depth loaded from the terrain pass and written).
    pub fn encode_raster(&self, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, main_bg: &wgpu::BindGroup, w: u32, h: u32) {
        let t = self.targets.iter().find(|t| t.0 == w && t.1 == h).expect("visbuf target prepared");
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("visbuf raster"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &t.3,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        rp.set_bind_group(0, main_bg, &[]);
        match &self.indexed {
            Some((p, bg)) => {
                rp.set_pipeline(p);
                rp.set_bind_group(3, bg, &[]);
                rp.set_vertex_buffer(0, self.vb.slice(..));
                rp.set_index_buffer(self.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.multi_draw_indexed_indirect_count(self.culler.indirect_buffer(), 0, self.culler.draw_count_buffer(), 0, self.culler.max_draw_slots());
            }
            None => {
                rp.set_pipeline(&self.p_raster);
                rp.set_bind_group(3, &self.bg_raster, &[]);
                rp.draw_indirect(self.culler.single_draw_indirect_buffer(), 0);
            }
        }
    }

    /// Full-screen material resolve into the HDR target of an open pass.
    pub fn draw_resolve(&self, rp: &mut wgpu::RenderPass, main_bg: &wgpu::BindGroup, w: u32, h: u32) {
        let t = self.targets.iter().find(|t| t.0 == w && t.1 == h).expect("visbuf target prepared");
        rp.set_pipeline(&self.p_resolve);
        rp.set_bind_group(0, main_bg, &[]);
        rp.set_bind_group(3, &t.4, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Alpha-tested static triangles (forward, with vertices of their own).
    pub fn draw_forward_rest(&self, rp: &mut wgpu::RenderPass, inst: &wgpu::Buffer) {
        if let Some((vb, ib, n)) = &self.forward {
            rp.set_vertex_buffer(0, vb.slice(..));
            rp.set_vertex_buffer(1, inst.slice(..));
            rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..*n, 0, 0..1);
        }
    }

    /// Read back the last cull's counters (`FP_CLUSTER_STATS`); blocks.
    pub fn report(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<(nc::GpuClusterCullStats, nc::GpuHiZCullStats, u64)> {
        let s = self.culler.stats_readback(device, queue).ok()?;
        let hz = self.culler.hiz_stats_readback(device, queue).unwrap_or_default();
        let draws: Vec<nc::GpuVisibleClusterDraw> = read_buffer(device, queue, self.culler.visible_draws_buffer(), s.visible_draws.min(self.culler.max_draw_slots()) as u64 * 32);
        let tris: u64 = draws.iter().map(|d| d.index_count as u64 / 3).sum();
        Some((s, hz, tris))
    }
}

/// Only these triangles, and only the vertices they use.
fn picked(m: &Mesh, idx: impl Iterator<Item = u32>) -> Mesh {
    let mut new = vec![u32::MAX; m.vertices.len()];
    let mut out = Mesh::new();
    for i in idx {
        let k = &mut new[i as usize];
        if *k == u32::MAX {
            *k = out.vertices.len() as u32;
            out.vertices.push(m.vertices[i as usize]);
        }
        out.indices.push(*k);
    }
    out
}

fn read_buffer<T: bytemuck::Pod>(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, bytes: u64) -> Vec<T> {
    if bytes == 0 {
        return Vec::new();
    }
    let st = device.create_buffer(&wgpu::BufferDescriptor { label: Some("visbuf readback"), size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &st, 0, bytes);
    queue.submit([enc.finish()]);
    let slice = st.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let out = bytemuck::cast_slice::<u8, T>(&slice.get_mapped_range().expect("map")).to_vec();
    st.unmap();
    out
}

/// Stress geometry (`FP_DENSIFY=<levels>`): split every rock, wall and
/// dressed-stone triangle of the static mesh 1:4 per level (shared edge
/// midpoints, so the mesh stays watertight) and push rock vertices out along
/// their normal by a little fractal relief, as a film-density stand-in for
/// scanned cliffs and rubble walls.
pub fn densify(m: &Mesh, levels: u32) -> Mesh {
    use std::collections::HashMap;
    let dense = |k: u32| matches!(k, mat::ROCK | mat::PLASTER | mat::STONE_BLOCK | 22 | 23);
    let mut out = m.clone();
    for _ in 0..levels {
        let mut idx = Vec::with_capacity(out.indices.len() * 2);
        let mut mids: HashMap<(u32, u32), u32> = HashMap::new();
        let mut verts = std::mem::take(&mut out.vertices);
        let mut mid = |a: u32, b: u32, verts: &mut Vec<Vertex>| -> u32 {
            let key = (a.min(b), a.max(b));
            *mids.entry(key).or_insert_with(|| {
                let (va, vb) = (verts[a as usize], verts[b as usize]);
                let l = |x: f32, y: f32| (x + y) * 0.5;
                let mut v = va;
                for k in 0..3 {
                    v.pos[k] = l(va.pos[k], vb.pos[k]);
                    v.normal[k] = l(va.normal[k], vb.normal[k]);
                }
                let n = Vec3::from(v.normal).normalize_or_zero();
                v.normal = n.to_array();
                for k in 0..2 {
                    v.uv[k] = l(va.uv[k], vb.uv[k]);
                }
                for k in 0..4 {
                    v.color[k] = l(va.color[k], vb.color[k]);
                }
                v.aux = l(va.aux, vb.aux);
                v.wind = l(va.wind, vb.wind);
                v.ao = l(va.ao, vb.ao);
                if v.mat == mat::ROCK {
                    let p = Vec3::from(v.pos);
                    let e = Vec3::from(va.pos).distance(Vec3::from(vb.pos));
                    let r = crate::noise::fbm(bevy_math::Vec2::new(p.x * 1.7 + p.y * 0.9, p.z * 1.7 - p.y * 0.6), 3, 91);
                    v.pos = (p + n * r * (e * 0.12).min(0.05)).to_array();
                }
                verts.push(v);
                (verts.len() - 1) as u32
            })
        };
        for t in out.indices.chunks_exact(3) {
            let (a, b, c) = (t[0], t[1], t[2]);
            if !dense(verts[a as usize].mat) || verts[a as usize].mat != verts[b as usize].mat || verts[a as usize].mat != verts[c as usize].mat {
                idx.extend_from_slice(t);
                continue;
            }
            let (ab, bc, ca) = (mid(a, b, &mut verts), mid(b, c, &mut verts), mid(c, a, &mut verts));
            idx.extend_from_slice(&[a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
        }
        out.vertices = verts;
        out.indices = idx;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weld(m: &Mesh) -> Mesh {
        let (kept, indices) = cook::weld(m);
        Mesh { vertices: cook::only(m, &kept), indices }
    }

    fn quad(m: &mut Mesh, mt: u32, x: f32) {
        let v = |px: f32, pz: f32| Vertex { pos: [px, 0.0, pz], normal: [0.0, 1.0, 0.0], uv: [px, pz], color: [1.0; 4], mat: mt, aux: 0.0, wind: 0.0, ao: 1.0 };
        // split vertices per triangle, like the generators emit
        for t in [[v(x, 0.0), v(x + 1.0, 0.0), v(x + 1.0, 1.0)], [v(x, 0.0), v(x + 1.0, 1.0), v(x, 1.0)]] {
            let b = m.vertices.len() as u32;
            m.vertices.extend_from_slice(&t);
            m.indices.extend_from_slice(&[b, b + 1, b + 2]);
        }
    }

    #[test]
    fn streamed_visibility_upload_matches_packed_bytes() {
        let mut mesh = Mesh::new();
        for i in 0..1400 {
            quad(&mut mesh, mat::PLASTER, i as f32);
        }
        let packed: Vec<Packed> = mesh.vertices.iter().map(Packed::new).collect();
        let mut bytes = Vec::new();
        let mut batches = 0;
        stream_packed(&mesh.vertices, |chunk| {
            batches += 1;
            bytes.extend_from_slice(chunk);
        });
        assert!(batches >= 3);
        assert_eq!(bytes.as_slice(), bytemuck::cast_slice::<Packed, u8>(&packed));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn shared_geometry_roundtrips_on_integrated_metal() {
        use crate::render::{can_share_geometry, static_upload_usage, upload_with_usage, Renderer};
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Metal adapter");
        let info = adapter.get_info();
        if !can_share_geometry(info.backend, info.device_type, adapter.features()) {
            eprintln!("Skipping shared geometry readback on {info:?}");
            return;
        }
        let (device, queue) = Renderer::request_device(&adapter).expect("showcase device");
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let upload = static_upload_usage(&device);
        assert_eq!(upload, wgpu::BufferUsages::MAP_WRITE);
        let mut mesh = Mesh::new();
        for i in 0..1400 {
            quad(&mut mesh, mat::PLASTER, i as f32);
        }
        let usage = upload | wgpu::BufferUsages::COPY_SRC;
        let gpu = upload_with_usage(&device, &mesh, "shared test mesh", usage);
        let visible = vertex_buffer(&device, &mesh.vertices, usage);
        let packed: Vec<Packed> = mesh.vertices.iter().map(Packed::new).collect();
        let check = |buffer: &wgpu::Buffer, expected: &[u8]| {
            assert!(buffer.usage().contains(usage));
            let got = read_buffer::<u8>(&device, &queue, buffer, expected.len() as u64);
            assert!(got == expected, "GPU bytes differ for {:?}", buffer.usage());
        };
        check(&gpu.vb, bytemuck::cast_slice(&mesh.vertices));
        check(&gpu.ib, bytemuck::cast_slice(&mesh.indices));
        check(&visible, bytemuck::cast_slice(&packed));
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "shared geometry validation: {error:?}");
    }

    #[test]
    fn packing_keeps_what_the_eye_sees() {
        for n in [Vec3::X, Vec3::NEG_Z, Vec3::new(0.3, -0.8, -0.5).normalize(), Vec3::new(-0.6, 0.1, 0.7).normalize()] {
            let v = Vertex { pos: [1.0, 2.0, 3.0], normal: n.to_array(), uv: [4.5, -6.0], color: [0.2, 14.0, 0.013, 45.3], mat: 36, aux: 1045.271, wind: 1.0, ao: 0.4 };
            let p = Packed::new(&v);
            let e = [p.normal_wind & 4095, p.normal_wind >> 12 & 4095].map(|k| k as f32 / 2047.0 - 1.0);
            let z = 1.0 - e[0].abs() - e[1].abs();
            let t = (-z).max(0.0);
            let back = Vec3::new(e[0] - t.copysign(e[0]), e[1] - t.copysign(e[1]), z).normalize();
            assert!(back.dot(n) > 0.99999, "{n} became {back}");
            let half = |b: u32| half::f16::from_bits((b & 0xffff) as u16).to_f32();
            for (a, b) in [(half(p.rg), 0.2), (half(p.rg >> 16), 14.0), (half(p.b_ao_mat), 0.013)] {
                assert!((a - b).abs() < 0.001 * b, "{a} {b}");
            }
            assert_eq!((p.b_ao_mat >> 24, p.b_ao_mat >> 16 & 255, p.normal_wind >> 24, p.alpha), (36, 102, 255, 45.3));
            assert!((p.aux - v.aux).abs() < 0.01 && (p.aux * 64.0).fract() == 0.5);
        }
    }

    #[test]
    fn weld_merges_identical_vertices_only() {
        let mut m = Mesh::new();
        quad(&mut m, mat::PLASTER, 0.0);
        quad(&mut m, mat::ROOF_TILE, 0.0);
        let w = weld(&m);
        assert_eq!(w.indices.len(), m.indices.len());
        // 4 corners per material: the two materials never share a vertex
        assert_eq!(w.vertices.len(), 8);
        for (a, b) in m.indices.iter().zip(&w.indices) {
            assert_eq!(bytemuck::bytes_of(&m.vertices[*a as usize]), bytemuck::bytes_of(&w.vertices[*b as usize]));
        }
    }

    #[test]
    fn densify_splits_only_dense_materials_4x_per_level() {
        let mut m = Mesh::new();
        quad(&mut m, mat::PLASTER, 0.0);
        quad(&mut m, mat::ROOF_TILE, 2.0);
        let d = densify(&weld(&m), 2);
        assert_eq!(d.triangle_count(), 2 * 16 + 2);
        // flat plaster keeps its plane and area
        let area: f32 = d.indices.chunks_exact(3).filter(|t| d.vertices[t[0] as usize].mat == mat::PLASTER).map(|t| {
            let p = |k: usize| Vec3::from(d.vertices[t[k] as usize].pos);
            assert!(t.iter().all(|&i| d.vertices[i as usize].pos[1] == 0.0));
            (p(1) - p(0)).cross(p(2) - p(0)).length() * 0.5
        }).sum();
        assert!((area - 1.0).abs() < 1e-5);
    }
}
