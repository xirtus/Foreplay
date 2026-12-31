//! Meshes that change only by moving: people's bodies and clothes, made anew every frame.
//!
//! Their triangles, colours and materials stay the same from frame to frame, and those are four
//! fifths of the bytes. The GPU keeps them once per look; per frame it gets only places and normals
//! (16 bytes a corner) and a compute pass puts whole [`Vertex`]es together in a buffer that the
//! dynamic draws read. Which meshes belong together is found by their content, so nobody who makes
//! a mesh has to say so, and one whose colours do change is sent whole as before.
//!
//! `FP_GPU_MOVE=0` sends everything whole.

use crate::far::Far;
use crate::mesh::{Mesh, Vertex};
use std::collections::HashMap;
use std::sync::Arc;

/// Sent whole until it has come this often, so that what changes all the time never gets a look.
const KNOWN_FROM: u32 = 2;
/// Frames that a look stays unseen: long enough for somebody who steps back and forth between two
/// steps of detail.
const STAYS: u64 = 60;
/// Bytes that all looks together may take. While the island loads everybody changes clothes and
/// detail, and the graphics memory is nearly full without them.
const KEPT_MOST: u64 = 160 << 20;
const WORDS: usize = std::mem::size_of::<Vertex>() / 4;
/// The words of a vertex that move: place and normal.
const MOVING: usize = 6;
const JOB_STRIDE: u64 = 256;

const SHADER: &str = r#"
struct Job { count: u32, src: u32, dst: u32, words: u32 }
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read> look: array<u32>;
@group(0) @binding(2) var<storage, read> moved: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> whole: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= job.count) { return; }
    let fixed = job.words - 6u;
    let s = i * fixed;
    let d = (job.dst + i) * job.words;
    let m = moved[job.src + i];
    let o = unpack2x16snorm(m.w);
    var n = vec3<f32>(o, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) {
        n = vec3<f32>((1.0 - abs(o.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), o >= vec2<f32>(0.0)), n.z);
    }
    n = select(normalize(n), vec3<f32>(0.0), m.w == 0x80008000u);
    whole[d] = m.x;
    whole[d + 1u] = m.y;
    whole[d + 2u] = m.z;
    whole[d + 3u] = bitcast<u32>(n.x);
    whole[d + 4u] = bitcast<u32>(n.y);
    whole[d + 5u] = bitcast<u32>(n.z);
    for (var k = 0u; k < fixed; k = k + 1u) {
        whole[d + 6u + k] = look[s + k];
    }
}
"#;

/// A number for all of `m` that does not move.
pub fn look_of(m: &Mesh) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(K).rotate_left(29);
    // several at once: one after the other they would wait for each other
    let mut h = [1u64, 2, 3, 4, 5];
    let pair = |w: &[u32]| u64::from(w[0]) | u64::from(w[1]) << 32;
    for v in bytemuck::cast_slice::<_, [u32; WORDS]>(&m.vertices) {
        for (h, w) in h.iter_mut().zip(v[MOVING..].chunks_exact(2)) {
            *h = mix(*h, pair(w));
        }
    }
    let mut eights = m.indices.chunks_exact(8);
    for w in &mut eights {
        for (h, w) in h.iter_mut().zip(w.chunks_exact(2)) {
            *h = mix(*h, pair(w));
        }
    }
    for w in eights.remainder() {
        h[0] = mix(h[0], u64::from(*w));
    }
    let all = h.into_iter().chain([m.vertices.len() as u64, m.indices.len() as u64]).fold(K, |a, w| mix(a, w ^ w >> 31));
    all ^ all >> 32
}

/// A normal in 32 bits (octahedron); the one of no length keeps none.
fn pack_normal(n: [f32; 3]) -> u32 {
    let [x, y, z] = n;
    let sum = x.abs() + y.abs() + z.abs();
    if !(sum > 1e-12 && sum.is_finite()) {
        return 0x8000_8000;
    }
    let (x, y) = (x / sum, y / sum);
    let side = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
    let (x, y) = if z < 0.0 { ((1.0 - y.abs()) * side(x), (1.0 - x.abs()) * side(y)) } else { (x, y) };
    let bits = |v: f32| u32::from((v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16);
    bits(x) | bits(y) << 16
}

/// All of `m`'s vertices that does not move.
fn still(m: &Mesh) -> Vec<[u32; WORDS - MOVING]> {
    let words = |v: &[u32; WORDS]| std::array::from_fn(|k| v[MOVING + k]);
    bytemuck::cast_slice::<_, [u32; WORDS]>(&m.vertices).iter().map(words).collect()
}

fn pack(v: &Vertex) -> [u32; 4] {
    [v.pos[0].to_bits(), v.pos[1].to_bits(), v.pos[2].to_bits(), pack_normal(v.normal)]
}

fn pack_meshes_into(meshes: &[std::sync::Arc<Mesh>], dst: &mut [u8]) -> usize {
    const PIECE: usize = 1 << 14;
    let total_verts: usize = meshes.iter().map(|m| m.vertices.len()).sum();
    let total_bytes = total_verts * 16;
    assert!(dst.len() >= total_bytes, "pack_meshes_into dst ({}) < need ({total_bytes})", dst.len());
    let mut rest = &mut dst[..total_bytes];
    if (rest.as_ptr() as usize) % 4 == 0 {
        let mut typed: &mut [[u32; 4]] = bytemuck::cast_slice_mut(rest);
        let mut pieces: Vec<(&mut [[u32; 4]], &[Vertex])> = Vec::new();
        for m in meshes {
            for from in m.vertices.chunks(PIECE) {
                let (here, after) = typed.split_at_mut(from.len());
                pieces.push((here, from));
                typed = after;
            }
        }
        crate::workers::each_mut(&mut pieces, |_, (to, from)| {
            for (t, v) in to.iter_mut().zip(*from) {
                *t = pack(v);
            }
        });
    } else {
        let mut pieces: Vec<(&mut [u8], &[Vertex])> = Vec::new();
        for m in meshes {
            for from in m.vertices.chunks(PIECE) {
                let (here, after) = rest.split_at_mut(from.len() * 16);
                pieces.push((here, from));
                rest = after;
            }
        }
        crate::workers::each_mut(&mut pieces, |_, (to, from)| {
            for (t, v) in to.chunks_exact_mut(16).zip(*from) {
                t.copy_from_slice(bytemuck::bytes_of(&pack(v)));
            }
        });
    }
    total_bytes
}

/// The size of a new buffer when one of `has` bytes does not do for `need`: too small, or so large
/// that it takes the graphics memory from others. A crowd comes and goes, so there is some room to
/// both sides.
fn size_for(has: u64, need: u64, most: u64) -> Option<u64> {
    const STEP: u64 = 1 << 20;
    let size = (need + need / 4).next_multiple_of(STEP).min(most.max(need));
    (has < need || has > (size * 2).max(8 * STEP)).then_some(size)
}

struct Look {
    /// How many frames on end it was there, and the last one.
    streak: u32,
    last: u64,
    kept: Option<Kept>,
}

impl Look {
    fn bytes(&self) -> u64 {
        self.kept.as_ref().map_or(0, |k| k.verts.size() + k.indices.size() + k.far.bytes())
    }
}

struct Kept {
    /// What does not move of each vertex, all but its first [`MOVING`] words.
    verts: wgpu::Buffer,
    indices: wgpu::Buffer,
    far: Far,
    /// For this generation of the shared buffers.
    bg: Option<(u64, wgpu::BindGroup)>,
}

struct Job {
    look: u64,
    count: u32,
    to: u32,
}

/// Where a moved mesh is: `indices` over the vertices of [`Mover::out_buffer`] from `base` on.
#[derive(Clone)]
pub(crate) struct Moved {
    pub indices: wgpu::Buffer,
    pub count: u32,
    pub base: i32,
    pub far: Far,
}

pub(crate) struct Mover {
    on: bool,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    looks: HashMap<u64, Look>,
    jobs: Vec<Job>,
    /// This frame's places and normals (lazily allocated only by legacy [`Self::pack`]).
    moved: Vec<[u32; 4]>,
    /// Total vertices queued this frame for [`Self::pack_into`] / [`Self::pack_into_write_only`].
    moved_len: usize,
    moved_buf: Option<wgpu::Buffer>,
    params: Option<wgpu::Buffer>,
    out: Option<wgpu::Buffer>,
    generation: u64,
    frame: u64,
    /// Bytes of all looks that are kept.
    kept: u64,
    /// The largest buffer a shader may see.
    most: u64,
}

impl Mover {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding: u32, ty: wgpu::BufferBindingType, dynamic: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: if dynamic { wgpu::BufferSize::new(16) } else { None } },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu move"),
            entries: &[entry(0, wgpu::BufferBindingType::Uniform, true), entry(1, storage(true), false), entry(2, storage(true), false), entry(3, storage(false), false)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gpu move"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("gpu move"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu move"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            on: std::env::var("FP_GPU_MOVE").map_or(true, |v| v != "0"),
            pipeline,
            bgl,
            looks: HashMap::new(),
            jobs: Vec::new(),
            moved: Vec::new(),
            moved_len: 0,
            moved_buf: None,
            params: None,
            out: None,
            generation: 0,
            frame: 0,
            kept: 0,
            most: u64::from(device.limits().max_storage_buffer_binding_size).min(device.limits().max_buffer_size),
        }
    }

    pub fn on(&self) -> bool {
        self.on
    }

    #[cfg(test)]
    pub fn set(&mut self, on: bool) {
        self.on = on;
    }

    /// A frame begins: last frame's jobs are forgotten, and looks that nobody has any more.
    pub fn begin(&mut self) {
        self.frame += 1;
        self.jobs.clear();
        self.moved.clear();
        self.moved_len = 0;
        let f = self.frame;
        let mut kept = 0;
        self.looks.retain(|_, l| {
            let stays = l.last + if l.kept.is_some() { STAYS } else { 1 } >= f;
            kept += if stays { l.bytes() } else { 0 };
            stays
        });
        self.kept = kept;
    }

    /// Takes `m`, whose [`look_of`] is `look`; `None` when it has to be sent whole, because the
    /// look is new or this frame's buffer is full. `radius` and `cell`: see [`Far::want`].
    pub fn add(&mut self, device: &wgpu::Device, look: u64, m: &Arc<Mesh>, radius: f32, cell: f32) -> Option<Moved> {
        if ((self.moved_len + m.vertices.len()) * WORDS * 4) as u64 > self.most {
            return None;
        }
        let frame = self.frame;
        let bytes = (m.vertices.len() * (WORDS - MOVING) * 4 + m.indices.len() * 4) as u64;
        if self.kept + bytes > KEPT_MOST && self.looks.get(&look).is_some_and(|l| l.kept.is_none() && l.streak + 1 >= KNOWN_FROM) {
            self.make_room(bytes);
        }
        let full = self.kept + bytes > KEPT_MOST;
        let l = self.looks.entry(look).or_insert(Look { streak: 0, last: 0, kept: None });
        if l.last != frame {
            l.streak = if l.last + 1 == frame { l.streak + 1 } else { 1 };
            l.last = frame;
        }
        if l.kept.is_none() {
            if l.streak < KNOWN_FROM || full {
                return None;
            }
            use wgpu::util::DeviceExt;
            let buffer = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
            l.kept = Some(Kept {
                verts: buffer("look", bytemuck::cast_slice(&still(m)), wgpu::BufferUsages::STORAGE),
                indices: buffer("look indices", bytemuck::cast_slice(&m.indices), wgpu::BufferUsages::INDEX),
                far: Far::default(),
                bg: None,
            });
            self.kept += bytes;
        }
        let to = self.moved_len;
        self.jobs.push(Job { look, count: m.vertices.len() as u32, to: to as u32 });
        // No zero-fill here; `pack_into` / `pack_into_write_only` write every slot directly.
        self.moved_len = to + m.vertices.len();
        l.kept.as_mut().map(|k| {
            k.far.want(device, m, radius, cell);
            Moved { indices: k.indices.clone(), count: m.indices.len() as u32, base: to as i32, far: k.far.clone() }
        })
    }

    /// Lets go of looks that nobody has this frame, the longest unseen first, until `bytes` more fit.
    fn make_room(&mut self, bytes: u64) {
        let mut unseen: Vec<(u64, u64)> = self.looks.iter().filter(|(_, l)| l.kept.is_some() && l.last + 1 < self.frame).map(|(k, l)| (l.last, *k)).collect();
        unseen.sort_unstable();
        for (_, k) in unseen {
            if self.kept + bytes <= KEPT_MOST {
                return;
            }
            self.kept -= self.looks.remove(&k).map_or(0, |l| l.bytes());
        }
    }

    /// The bytes to send this frame; `meshes` are those that [`Self::add`] took, in order.
    pub fn pack(&mut self, meshes: &[std::sync::Arc<Mesh>]) -> &[u8] {
        self.moved.resize(self.moved_len, [0; 4]);
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut self.moved);
        let written = pack_meshes_into(meshes, dst);
        &bytemuck::cast_slice(&self.moved)[..written]
    }

    /// Pack directly into caller-owned mapped memory `dst` without allocating or zero-filling
    /// `self.moved`. Returns the exact byte count written (`self.vertices() * 16`).
    pub fn pack_into(&mut self, meshes: &[std::sync::Arc<Mesh>], dst: &mut [u8]) -> usize {
        let need = self.moved_len * 16;
        assert!(dst.len() >= need, "pack_into dst ({}) < need ({need})", dst.len());
        pack_meshes_into(meshes, &mut dst[..need])
    }

    /// Pack directly into a wgpu `WriteOnly` mapped staging slice using an L1-resident chunk buffer,
    /// avoiding any full-frame intermediate allocation or zero-fill. Returns bytes written.
    pub fn pack_into_write_only(&mut self, meshes: &[std::sync::Arc<Mesh>], mut dst: wgpu::WriteOnly<'_, [u8]>) -> usize {
        const CHUNK: usize = 1024;
        let need = self.moved_len * 16;
        assert!(dst.len() >= need, "pack_into_write_only dst ({}) < need ({need})", dst.len());
        let mut scratch = [[0u32; 4]; CHUNK];
        let mut off = 0usize;
        for m in meshes {
            for from in m.vertices.chunks(CHUNK) {
                for (t, v) in scratch[..from.len()].iter_mut().zip(from) {
                    *t = pack(v);
                }
                let bytes: &[u8] = bytemuck::cast_slice(&scratch[..from.len()]);
                let end = off + bytes.len();
                dst.slice(off..end).copy_from_slice(bytes);
                off = end;
            }
        }
        off
    }

    fn room(device: &wgpu::Device, most: u64, slot: &mut Option<wgpu::Buffer>, need: u64, usage: wgpu::BufferUsages, label: &str) -> bool {
        let Some(size) = size_for(slot.as_ref().map_or(0, |b| b.size()), need, most) else { return false };
        *slot = Some(device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
        true
    }

    /// Where the bytes of [`Self::pack`] / [`Self::pack_into`] go before [`Self::encode`].
    pub fn moved_buffer(&mut self, device: &wgpu::Device) -> &wgpu::Buffer {
        if Self::room(device, self.most, &mut self.moved_buf, (self.moved_len * 16) as u64, wgpu::BufferUsages::STORAGE, "moved") {
            self.generation += 1;
        }
        self.moved_buf.as_ref().expect("made above")
    }

    /// How many vertices move this frame.
    pub fn vertices(&self) -> u32 {
        self.moved_len as u32
    }

    /// Whole vertices, after [`Self::encode`].
    pub fn out_buffer(&self) -> Option<&wgpu::Buffer> {
        self.out.as_ref()
    }

    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        if self.jobs.is_empty() {
            return;
        }
        let grown = Self::room(device, self.most, &mut self.params, self.jobs.len() as u64 * JOB_STRIDE, wgpu::BufferUsages::UNIFORM, "move jobs")
            | Self::room(device, self.most, &mut self.out, (self.moved_len * WORDS * 4) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX, "moved vertices");
        self.generation += u64::from(grown);
        let (Some(moved), Some(params), Some(out)) = (&self.moved_buf, &self.params, &self.out) else { return };
        let mut p = vec![0u8; self.jobs.len() * JOB_STRIDE as usize];
        for (j, p) in self.jobs.iter().zip(p.chunks_exact_mut(JOB_STRIDE as usize)) {
            p[..16].copy_from_slice(bytemuck::cast_slice(&[j.count, j.to, j.to, WORDS as u32]));
        }
        queue.write_buffer(params, 0, &p);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gpu move"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        for (k, j) in self.jobs.iter().enumerate() {
            let Some(kept) = self.looks.get_mut(&j.look).and_then(|l| l.kept.as_mut()) else { continue };
            if kept.bg.as_ref().is_none_or(|(g, _)| *g != self.generation) {
                let part = |binding, buffer: &wgpu::Buffer| (binding, buffer.clone());
                let [look, moved, out] = [part(1, &kept.verts), part(2, moved), part(3, out)];
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("gpu move"),
                    layout: &self.bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: params, offset: 0, size: wgpu::BufferSize::new(16) }) },
                        wgpu::BindGroupEntry { binding: look.0, resource: look.1.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: moved.0, resource: moved.1.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: out.0, resource: out.1.as_entire_binding() },
                    ],
                });
                kept.bg = Some((self.generation, bg));
            }
            let Some((_, bg)) = &kept.bg else { continue };
            pass.set_bind_group(0, bg, &[(k as u64 * JOB_STRIDE) as u32]);
            pass.dispatch_workgroups(j.count.div_ceil(64), 1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh() -> Mesh {
        let v = |k: u32| Vertex { pos: [k as f32, 0.0, 1.0], normal: [0.0, 1.0, 0.0], uv: [0.1, k as f32], color: [0.5; 4], mat: 3, aux: 0.0, wind: 0.0, ao: 1.0 };
        Mesh { vertices: (0..9).map(v).collect(), indices: (0..9).collect() }
    }

    #[test]
    fn buffers_grow_and_shrink_with_the_crowd() {
        const MB: u64 = 1 << 20;
        assert_eq!(size_for(0, 28 * MB, 128 * MB), Some(35 * MB));
        assert_eq!(size_for(35 * MB, 34 * MB, 128 * MB), None);
        assert_eq!(size_for(35 * MB, 15 * MB, 128 * MB), None);
        assert_eq!(size_for(100 * MB, 28 * MB, 128 * MB), Some(35 * MB));
        assert_eq!(size_for(8 * MB, 100, 128 * MB), None);
        assert_eq!(size_for(35 * MB, 127 * MB, 128 * MB), Some(128 * MB));
    }

    #[test]
    fn a_look_is_all_that_does_not_move() {
        let m = mesh();
        let mut moved = m.clone();
        for v in &mut moved.vertices {
            v.pos[1] += 2.0;
            v.normal = [1.0, 0.0, 0.0];
        }
        assert_eq!(look_of(&m), look_of(&moved));
        let changed: [fn(&mut Mesh); 6] = [
            |m| m.vertices[8].ao = 0.9,
            |m| m.vertices[0].uv[0] = 0.2,
            |m| m.vertices[4].color[3] = 0.4,
            |m| m.indices.swap(0, 1),
            |m| m.indices[8] = 7,
            |m| m.vertices.truncate(8),
        ];
        for (k, change) in changed.into_iter().enumerate() {
            let mut other = m.clone();
            change(&mut other);
            assert_ne!(look_of(&m), look_of(&other), "change {k}");
        }
    }

    #[test]
    fn the_shader_is_valid() {
        let m = wgpu::naga::front::wgsl::parse_str(SHADER).unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::empty()).validate(&m).expect("valid");
    }

    #[test]
    fn normals_come_back() {
        let back = |p: u32| {
            let s = |b: u32| f32::max(f32::from(b as u16 as i16) / 32767.0, -1.0);
            let (x, y) = (s(p), s(p >> 16));
            let z = 1.0 - x.abs() - y.abs();
            let side = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
            let (x, y) = if z < 0.0 { ((1.0 - y.abs()) * side(x), (1.0 - x.abs()) * side(y)) } else { (x, y) };
            bevy_math::Vec3::new(x, y, z).normalize()
        };
        for a in 0..60 {
            for b in 0..60 {
                let (a, b) = (a as f32 * 0.1047, b as f32 * 0.0524 - 1.57);
                let n = bevy_math::Vec3::new(a.cos() * b.cos(), b.sin(), a.sin() * b.cos());
                assert!(back(pack_normal(n.into())).distance(n) < 2e-4, "{n}");
            }
        }
        assert_eq!(pack_normal([0.0; 3]), 0x8000_8000);
    }
}
