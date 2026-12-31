// SPDX-License-Identifier: MPL-2.0
//! Many small grains drawn for each simulated clump.
//!
//! A solver can afford some ten thousand pieces of sand, soil or snow, each a centimetre or two
//! wide. Drawn one for one they look like gravel. [`Grist`] looks at how the clumps lie and puts up
//! to a thousand grains in place of each: small where the heap is open to the eye, none where other
//! clumps hide it, never smaller than a pixel can show. All of it runs on the GPU in every frame
//! from the clumps alone. A grain belongs to its clump by the clump's `seed`, so it keeps its place
//! from frame to frame and nothing has to be stored.
//!
//! The simulation does not change. The grains come out as a vertex buffer for your own shader;
//! [`GRIST_WGSL`] reads it.

use crate::{checked, storage, uniform, IguazuError};
use bytemuck::{Pod, Zeroable};

/// WGSL that reads one grain: `GristIn` (locations 0 and 1, per instance) and `grist_read`.
pub const GRIST_WGSL: &str = include_str!("../shaders/grist_draw.wgsl");
/// What to give a pipeline for the grains, one per instance.
pub const GRIST_ATTRIBUTES: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x4, 1 => Uint32x4];
/// Bytes of one grain.
pub const GRIST_STRIDE: u64 = 32;
/// Bytes of one [`Clump`].
pub const CLUMP_STRIDE: u64 = 48;

/// Grains are made sixteen at a time.
const CHUNK: u32 = 16;
/// Block width for the deterministic `M8` exclusive prefix sum over clumps.
const SCAN_WG: u32 = 256;
/// Maximum material descriptors bound to [`Grist::grind_packed_materials`].
pub const MAX_GRIST_MATERIALS: usize = 8;
/// More than this and the indirect dispatch would not be allowed.
const MOST_CHUNKS: u32 = 65_535 * 4;
/// More than this and the 64-lane `link`/`form`/`deal` compute dispatch exceeds WebGPU's 65,535 X limit.
const MOST_CLUMPS: u32 = 65_535 * 64;
/// Normal-exponent IEEE-754 float tag (`1.0 ..= 1.0000008`) so material IDs are immune to GPU FTZ flushing.
const MAT_TAG_BASE: u32 = 0x3f80_0000;

/// Crystal/mineral material descriptor matching `matsynth::grist_bridge::GRIST_CRYSTAL_DRAW_WGSL`
/// (`48` bytes). Bound directly inside [`Grist::grind_packed_materials`] to write packed crystal
/// instances in place with zero `out_grains` mirror and zero separate repack pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GristCrystalStyle {
    /// `xyz` linear albedo A, `w` wetness darkening `[0, 0.95]`.
    pub color_a: [f32; 4],
    /// `xyz` linear albedo B, `w` reserved.
    pub color_b: [f32; 4],
    /// `cleavage_planes (u8 <= 8) | angularity (u8<<8) | glint (u8<<16) | face_rough (u8<<24)`.
    pub shape_bits: u32,
    /// Deterministic per-material seed salt.
    pub seed_salt: u32,
    pub pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<GristCrystalStyle>() == 48);

impl GristCrystalStyle {
    /// Packs a finite, clamped crystal material descriptor for [`Grist::grind_packed_materials`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        color_a: [f32; 3],
        color_b: [f32; 3],
        wet_darken: f32,
        cleavage_planes: u32,
        angularity: f32,
        glint: f32,
        face_rough: f32,
        seed_salt: u32,
    ) -> Self {
        let f01 = |x: f32| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
        let q8 = |x: f32| (f01(x) * 255.0 + 0.5) as u32;
        let shape_bits = cleavage_planes.min(8)
            | (q8(angularity) << 8)
            | (q8(glint) << 16)
            | (q8(face_rough) << 24);
        Self {
            color_a: [f01(color_a[0]), f01(color_a[1]), f01(color_a[2]), f01(wet_darken).min(0.95)],
            color_b: [f01(color_b[0]), f01(color_b[1]), f01(color_b[2]), 0.0],
            shape_bits,
            seed_salt,
            pad: [0; 2],
        }
    }
}

/// One simulated piece of loose stuff. 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Clump {
    pub at: [f32; 3],
    /// How far apart such pieces lie in a heap (m): the cube root of the room one takes.
    pub spacing: f32,
    pub velocity: [f32; 3],
    /// 0 to 1, handed on to every grain.
    pub wet: f32,
    /// Must stay the same for as long as the piece exists, and differ from the others'.
    pub seed: u32,
    /// How far its grains scatter when it flies alone, in spacings.
    pub spread: f32,
    /// `pad[0]` optionally carries a `0..=7` material slot via [`Self::with_material`] (`0.0` = `0`).
    pub pad: [f32; 2],
}

impl Clump {
    /// Tags this clump with a `0..=7` material index for [`Grist::grind_packed_materials`]
    /// at zero extra bytes (backward compatible with `pad = [0.0; 2]`).
    ///
    /// Encoded with normal exponent bits (`0x3f80_0000 | id`) so GPU FTZ/DAZ modes never flush
    /// material IDs `1..=7` to `0.0`. Values `>= MAX_GRIST_MATERIALS` clamp to `7` (no wrap).
    #[inline]
    #[must_use]
    pub fn with_material(mut self, material_id: u32) -> Self {
        let clamped = material_id.min(MAX_GRIST_MATERIALS as u32 - 1);
        self.pad[0] = f32::from_bits(MAT_TAG_BASE | clamped);
        self
    }

    /// Reads the `0..=7` material index stored in `pad[0]` (`0.0` and untagged values return `0`).
    #[inline]
    #[must_use]
    pub fn material_id(&self) -> u32 {
        let bits = self.pad[0].to_bits();
        if (bits & 0x7f80_0000) == MAT_TAG_BASE {
            bits & (MAX_GRIST_MATERIALS as u32 - 1)
        } else {
            0
        }
    }
}

/// How fine to grind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GristConfig {
    /// Mean radius of a grain (m).
    pub grain: f32,
    /// Grains are never drawn smaller than this radius, in pixels: far away there are fewer of them.
    pub pixels: f32,
    /// How many times over the grains of a clump cover it. Below 2 holes show.
    pub cover: f32,
    /// Most grains for one clump; beyond that they get larger.
    pub most: u32,
}
impl Default for GristConfig {
    fn default() -> Self {
        Self { grain: 0.000_5, pixels: 0.6, cover: 2.4, most: 1024 }
    }
}

/// The eye the grains are made for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GristEye {
    /// World to clip space, columns first.
    pub view_proj: [[f32; 4]; 4],
    pub at: [f32; 3],
    /// Pixels that one metre covers at a distance of one metre.
    pub pixels: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Settings {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    grain: [f32; 4],
    count: [u32; 4],
    pack: [u32; 4],
}

/// Makes the small grains. See the [module](self).
#[derive(Debug)]
pub struct Grist {
    clumps_max: u32,
    chunks_max: u32,
    slots: u32,
    count: u32,
    /// The widest spacing among the clumps, which sets the grid they are looked up in.
    widest: f32,
    vram_bytes: u64,
    settings: wgpu::Buffer,
    materials: wgpu::Buffer,
    clumps: wgpu::Buffer,
    heads: wgpu::Buffer,
    sums: wgpu::Buffer,
    grains: wgpu::Buffer,
    dispatch: wgpu::Buffer,
    draw: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// link, form, scan_blocks, scan_roots, deal, grind
    steps: [wgpu::ComputePipeline; 6],
}

impl Grist {
    /// Room for `clumps` simulated pieces and `grains` small ones (at most four million, 32 bytes
    /// each). When more grains are wanted than there is room for, all get larger; below sixteen for
    /// each clump in the picture, some clumps are left out.
    pub fn new(device: &wgpu::Device, clumps: u32, grains: u32) -> Result<Self, IguazuError> {
        if clumps == 0 || grains < CHUNK {
            return Err(IguazuError("room for at least one clump and sixteen grains is needed".into()));
        }
        if clumps > MOST_CLUMPS {
            return Err(IguazuError(format!("{clumps} clumps exceeds the {MOST_CLUMPS} single-dispatch limit")));
        }
        let chunks_max = (grains / CHUNK).min(MOST_CHUNKS);
        let slots = (clumps * 2).next_power_of_two();
        let grain_bytes = u64::from(chunks_max * CHUNK) * GRIST_STRIDE;
        let limit = device.limits().max_storage_buffer_binding_size;
        if grain_bytes > limit {
            return Err(IguazuError(format!("{grain_bytes} bytes of grains, but this device binds at most {limit}")));
        }
        use wgpu::BufferUsages as U;
        let buf = |label: &str, size: u64, usage: U| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let n = u64::from(clumps);
        let settings_bytes = std::mem::size_of::<Settings>() as u64;
        let materials_bytes = (MAX_GRIST_MATERIALS * std::mem::size_of::<GristCrystalStyle>()) as u64;
        let clump_bytes = n * CLUMP_STRIDE;
        let heads_bytes = u64::from(slots) * 4;
        let next_bytes = n * 4;
        let forms_bytes = n * 64;
        let chunks_bytes = u64::from(chunks_max) * 8;
        let vram_bytes = settings_bytes
            + materials_bytes
            + clump_bytes
            + heads_bytes
            + next_bytes
            + forms_bytes
            + chunks_bytes
            + 40
            + grain_bytes
            + 12
            + 16;
        let settings = buf("grist_settings", settings_bytes, U::UNIFORM | U::COPY_DST);
        let materials = buf("grist_materials", materials_bytes, U::UNIFORM | U::COPY_DST);
        let clump_buf = buf("grist_clumps", clump_bytes, U::STORAGE | U::VERTEX | U::COPY_DST);
        let heads = buf("grist_heads", heads_bytes, U::STORAGE | U::COPY_DST);
        let next = buf("grist_next", next_bytes, U::STORAGE);
        let forms = buf("grist_forms", forms_bytes, U::STORAGE);
        let chunks = buf("grist_chunks", chunks_bytes, U::STORAGE);
        let sums = buf("grist_sums", 40, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let grain_buf = buf("grist_grains", grain_bytes, U::STORAGE | U::VERTEX | U::COPY_SRC);
        let dispatch = buf("grist_dispatch", 12, U::INDIRECT | U::COPY_DST);
        let draw = buf("grist_draw", 16, U::INDIRECT | U::COPY_DST);

        let cs = wgpu::ShaderStages::COMPUTE;
        let mut entries = vec![uniform(0, cs), storage(1, true, cs)];
        entries.extend((2..8).map(|b| storage(b, false, cs)));
        entries.push(uniform(8, cs));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("grist"), entries: &entries });
        let bound = [&settings, &clump_buf, &heads, &next, &forms, &chunks, &sums, &grain_buf, &materials];
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grist"),
            layout: &layout,
            entries: &(0u32..).zip(bound).map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect::<Vec<_>>(),
        });
        let steps = checked(device, "grist shader", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("grist"),
                source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/grist.wgsl").into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("grist"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            ["link", "form", "scan_blocks", "scan_roots", "deal", "grind"].map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
            })
        })?;
        Ok(Self {
            clumps_max: clumps,
            chunks_max,
            slots,
            count: 0,
            widest: 0.0,
            vram_bytes,
            settings,
            materials,
            clumps: clump_buf,
            heads,
            sums,
            grains: grain_buf,
            dispatch,
            draw,
            bind,
            steps,
        })
    }

    /// This frame's clumps, in any order. Those there is no room for are left out; returns how many
    /// were taken.
    pub fn put(&mut self, queue: &wgpu::Queue, clumps: &[Clump]) -> usize {
        let taken = &clumps[..clumps.len().min(self.clumps_max as usize)];
        self.count = taken.len() as u32;
        self.widest = taken.iter().map(|c| c.spacing).fold(0.0, f32::max);
        if !taken.is_empty() {
            queue.write_buffer(&self.clumps, 0, bytemuck::cast_slice(taken));
        }
        taken.len()
    }

    /// Records making raw simulation grains ([`GRIST_WGSL`]) for one eye using deterministic
    /// `M8` prefix-sum chunk dealing. Call once per submit before the pass that draws.
    pub fn grind(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, eye: &GristEye, cfg: &GristConfig) {
        self.grind_inner(queue, encoder, eye, cfg, None);
    }

    /// Records making **fused in-place** faceted crystal grains matching
    /// `matsynth::grist_bridge::GRIST_CRYSTAL_DRAW_WGSL` (`[0 => Float32x4, 1 => Uint32x4]`,
    /// `32 B` stride) directly inside [`Self::grains_buffer`]. Eliminates the duplicate
    /// `out_grains` mirror (`-50%` live grain VRAM at equal capacity) and separate
    /// `GRIST_CRYSTAL_PACK_WGSL` pass, while rendering up to [`MAX_GRIST_MATERIALS`] (`8`)
    /// materials in **one** `draw_indirect`. Clumps select their material via
    /// [`Clump::with_material`].
    ///
    /// Notes:
    /// - Slices longer than [`MAX_GRIST_MATERIALS`] are clamped to the first 8 entries; an empty
    ///   slice falls back to a single zeroed [`GristCrystalStyle::default`] entry.
    /// - Empty chunk tail slots carry `radius == 0.0` parked strictly behind the camera near plane
    ///   (`clip.w < 0`), so downstream CPU validators such as `GristCrystalBuffer::validate()`
    ///   should skip `radius <= 0.0` tail slots when inspecting raw GPU readbacks.
    pub fn grind_packed_materials(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        eye: &GristEye,
        cfg: &GristConfig,
        materials: &[GristCrystalStyle],
    ) {
        self.grind_inner(queue, encoder, eye, cfg, Some(materials));
    }

    fn grind_inner(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        eye: &GristEye,
        cfg: &GristConfig,
        materials: Option<&[GristCrystalStyle]>,
    ) {
        encoder.clear_buffer(&self.sums, 0, None);
        if self.count == 0 {
            encoder.clear_buffer(&self.draw, 0, None);
            return;
        }
        let (pack_mode, mat_count) = if let Some(mats) = materials {
            let mut table = [GristCrystalStyle::default(); MAX_GRIST_MATERIALS];
            let n = mats.len().min(MAX_GRIST_MATERIALS);
            if n > 0 {
                table[..n].copy_from_slice(&mats[..n]);
            }
            queue.write_buffer(&self.materials, 0, bytemuck::cast_slice(&table));
            (1u32, n.max(1) as u32)
        } else {
            (0u32, 1u32)
        };
        let scan_blocks = self.count.div_ceil(SCAN_WG);
        let settings = Settings {
            view_proj: eye.view_proj,
            eye: [eye.at[0], eye.at[1], eye.at[2], eye.pixels.max(1.0)],
            grain: [cfg.grain.max(1e-6), cfg.pixels.max(0.0), cfg.cover.max(0.1), (self.widest * 2.0).max(1e-5)],
            count: [self.count, self.slots - 1, self.chunks_max, cfg.most.div_ceil(CHUNK).max(1)],
            pack: [pack_mode, scan_blocks, mat_count, 0],
        };
        queue.write_buffer(&self.settings, 0, bytemuck::bytes_of(&settings));
        encoder.clear_buffer(&self.heads, 0, None);
        let groups = self.count.div_ceil(64);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grist"), timestamp_writes: None });
            pass.set_bind_group(0, &self.bind, &[]);
            for (step, g) in self.steps[..5].iter().zip([groups, groups, scan_blocks, 1, groups]) {
                pass.set_pipeline(step);
                pass.dispatch_workgroups(g, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.sums, 8, &self.dispatch, 0, 12);
        encoder.copy_buffer_to_buffer(&self.sums, 20, &self.draw, 0, 16);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("grist_grind"), timestamp_writes: None });
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.steps[5]);
        pass.dispatch_workgroups_indirect(&self.dispatch, 0);
    }

    /// Draws the grains, six corners each, with the pipeline and bind groups you have set. They go in
    /// as vertex buffer 0.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.count > 0 {
            pass.set_vertex_buffer(0, self.grains.slice(..));
            pass.draw_indirect(&self.draw, 0);
        }
    }

    /// Draws the clumps themselves with `corners` corners each, instances of [`Clump`] in vertex buffer
    /// 0: enough for a shadow map, at a small part of the cost.
    pub fn draw_clumps(&self, pass: &mut wgpu::RenderPass<'_>, corners: u32) {
        if self.count > 0 {
            pass.set_vertex_buffer(0, self.clumps.slice(..));
            pass.draw(0..corners, 0..self.count);
        }
    }

    /// Raw GPU buffer holding the packed output grains written by [`Self::grind`] (32 bytes each).
    /// Bind directly to downstream compute adapters (such as `matsynth::grist_bridge::GRIST_CRYSTAL_PACK_WGSL`)
    /// with zero CPU readback.
    #[must_use]
    pub fn grains_buffer(&self) -> &wgpu::Buffer {
        &self.grains
    }

    /// GPU indirect-draw arguments buffer populated by [`Self::grind`]
    /// (`[vertex_count = 6, instance_count, first_vertex = 0, first_instance = 0]`).
    #[must_use]
    pub fn draw_buffer(&self) -> &wgpu::Buffer {
        &self.draw
    }

    /// GPU atomic counters and indirect dispatch/draw summary buffer populated by [`Self::grind`]
    /// (`40` bytes; bytes `8..20` hold `grind` dispatch workgroups, bytes `20..36` hold indirect draw args).
    #[must_use]
    pub fn sums_buffer(&self) -> &wgpu::Buffer {
        &self.sums
    }

    /// Indirect compute dispatch arguments buffer populated by [`Self::grind`] (`[x, 1, 1]`).
    #[must_use]
    pub fn dispatch_buffer(&self) -> &wgpu::Buffer {
        &self.dispatch
    }

    /// Total persistent GPU VRAM bytes allocated by this `Grist` instance.
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Byte size of the output grain buffer (`chunks_max * 16 * GRIST_STRIDE`).
    #[must_use]
    pub const fn grain_buffer_bytes(&self) -> u64 {
        (self.chunks_max as u64) * (CHUNK as u64) * GRIST_STRIDE
    }

    /// The grains of the last [`Self::grind`], position and radius, then the packed rest (blocks; for
    /// tests and tools).
    #[must_use]
    pub fn read(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<([f32; 4], [u32; 4])> {
        let args = crate::read_buffer(device, queue, &self.sums, 24, 4);
        let n = args.get(..4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let bytes = crate::read_buffer(device, queue, &self.grains, 0, u64::from(n) * GRIST_STRIDE);
        bytemuck::pod_collect_to_vec::<u8, [[u32; 4]; 2]>(&bytes).into_iter().map(|[a, b]| (a.map(f32::from_bits), b)).collect()
    }
}
