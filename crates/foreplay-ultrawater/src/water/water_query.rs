//! Port of `src/water/WaterQuery.js` (Ultra Water, MIT, (c) 2026 Humpalumps)
//! and of Gelatin's `createReadbackRing` (`@gelatin/engine/compute`, MIT,
//! (c) 2026 Ian Cadle): a zero-stall GPU -> CPU water probe. Each frame the
//! host stages up to `capacity` xz points ([`WaterQuery::prepare`]); one
//! compute dispatch runs `waterAt` (the same inverse-displacement solve the
//! surface uses) inside the frame's pre-shadow compute pass, the results are
//! copied into a ring of `MAP_READ` staging buffers, mapped with
//! `map_async` after submit and harvested by [`WaterQuery::poll`] on a later
//! frame. Nothing ever waits: the host must let wgpu make progress
//! (`device.poll(PollType::Poll)` once per frame, or any later submit).
//!
//! WGSL: `shaders/water_query.wgsl` (exact upstream text).
//!
//! Per frame (main.js `renderFrame`): `poll()` -> `Floaters::ingest(result(), 1)`
//! -> ... -> `prepare(points, count, layout, elapsed)` -> in the compute pass
//! `encode_dispatch` -> after the pass `encode_copy(encoder)` -> submit ->
//! `notify_submitted()`.

use crate::engine::bind;
use crate::scene::floaters::QueryResult;
use crate::water::ocean_sim::OceanSim;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// `WATER_QUERY_WGSL`, fully composed (uniforms + shore + water functions).
pub const WATER_QUERY_WGSL: &str = include_str!("../../shaders/water_query.wgsl");

/// Views of the shore map the probe samples (`shore.texture`, `travel`, `surf`, `rockField`).
#[derive(Clone, Copy)]
pub struct ShoreViews<'a> {
    pub texture: &'a wgpu::TextureView,
    pub travel: &'a wgpu::TextureView,
    pub surf: &'a wgpu::TextureView,
    pub rock_field: &'a wgpu::TextureView,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free,
    Copied,
    Mapping,
}

struct Slot {
    buffer: wgpu::Buffer,
    state: SlotState,
    copy_size: u64,
    gpu_copy_size: u64,
    copy_frame: u64,
    /// Set by the `map_async` callback: Ok / Err.
    done: Arc<Mutex<Option<bool>>>,
}

/// One finished mapping, reported to the owner on the poll that harvests it.
#[derive(Clone, Copy, Debug)]
pub struct RingEvent {
    /// The slot's copy sequence number (`copyFrame`).
    pub frame: u64,
    /// The mapping failed.
    pub failed: bool,
    /// The snapshot was replaced (`frame >= latestFrame`).
    pub updated: bool,
}

/// Gelatin `createReadbackRing(device, byteSize, { slots, label })`.
pub struct ReadbackRing {
    slots: Vec<Slot>,
    requested: u64,
    aligned: u64,
    snapshot: Vec<u8>,
    next_slot: usize,
    encode_seq: u64,
    generation: u64,
    latest_frame: u64,
    disposed: bool,
}

impl ReadbackRing {
    pub fn new(device: &wgpu::Device, byte_size: u64, slots: usize, label: &str) -> Self {
        let aligned = byte_size.div_ceil(4) * 4;
        let slots = (0..slots.max(1))
            .map(|i| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("{label}[{i}]")),
                    size: aligned,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: SlotState::Free,
                copy_size: 0,
                gpu_copy_size: 0,
                copy_frame: 0,
                done: Arc::new(Mutex::new(None)),
            })
            .collect();
        Self { slots, requested: byte_size, aligned, snapshot: vec![0; byte_size as usize], next_slot: 0, encode_seq: 0, generation: 0, latest_frame: 0, disposed: false }
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// `pending`: slots copied or mapping.
    pub fn pending(&self) -> usize {
        self.slots.iter().filter(|s| s.state != SlotState::Free).count()
    }

    /// `encodeCopy(encoder, src, srcOffset, size)`: false when every slot is busy.
    pub fn encode_copy(&mut self, encoder: &mut wgpu::CommandEncoder, src: &wgpu::Buffer, src_offset: u64, size: u64) -> bool {
        if self.disposed {
            return false;
        }
        let req = self.requested.min(size);
        if req == 0 {
            return false;
        }
        let n = self.slots.len();
        let Some(idx) = (0..n).map(|i| (self.next_slot + i) % n).find(|&i| self.slots[i].state == SlotState::Free) else {
            return false;
        };
        let gpu = self.aligned.min(req.div_ceil(4) * 4);
        let slot = &mut self.slots[idx];
        encoder.copy_buffer_to_buffer(src, src_offset, &slot.buffer, 0, gpu);
        slot.state = SlotState::Copied;
        slot.copy_size = req;
        slot.gpu_copy_size = gpu;
        self.encode_seq += 1;
        slot.copy_frame = self.encode_seq;
        self.next_slot = (idx + 1) % n;
        true
    }

    /// `onSubmitted()`: start mapping every copied slot. Never blocks; the
    /// callbacks fire during a later `device.poll` / submit.
    pub fn on_submitted(&mut self) -> bool {
        if self.disposed {
            return false;
        }
        let mut any = false;
        for slot in &mut self.slots {
            if slot.state != SlotState::Copied {
                continue;
            }
            slot.state = SlotState::Mapping;
            *slot.done.lock().unwrap() = None;
            let done = slot.done.clone();
            slot.buffer.slice(0..slot.gpu_copy_size).map_async(wgpu::MapMode::Read, move |r| {
                *done.lock().unwrap() = Some(r.is_ok());
            });
            any = true;
        }
        any
    }

    /// Harvest finished mappings in copy order (the promise continuations of
    /// `onSubmitted` upstream): newest-or-equal copies replace the snapshot.
    pub fn harvest(&mut self) -> Vec<RingEvent> {
        let mut ready: Vec<usize> = (0..self.slots.len())
            .filter(|&i| self.slots[i].state == SlotState::Mapping && self.slots[i].done.lock().unwrap().is_some())
            .collect();
        ready.sort_by_key(|&i| self.slots[i].copy_frame);
        let mut events = vec![];
        for i in ready {
            let ok = self.slots[i].done.lock().unwrap().take().unwrap_or(false);
            let slot = &mut self.slots[i];
            let mut updated = false;
            if ok {
                if slot.copy_frame >= self.latest_frame {
                    let range = slot.buffer.slice(0..slot.gpu_copy_size).get_mapped_range().expect("mapped readback");
                    let n = (slot.copy_size as usize).min(range.len());
                    self.snapshot[..n].copy_from_slice(&range[..n]);
                    drop(range);
                    self.generation += 1;
                    self.latest_frame = slot.copy_frame;
                    updated = true;
                }
                slot.buffer.unmap();
            }
            slot.state = SlotState::Free;
            events.push(RingEvent { frame: slot.copy_frame, failed: !ok, updated });
        }
        events
    }

    /// `latest()`: (generation, frame) of the snapshot.
    pub fn latest(&self) -> (u64, u64) {
        (self.generation, self.latest_frame)
    }

    /// `latestFloat32()`.
    pub fn latest_f32(&self) -> &[f32] {
        bytemuck::cast_slice(&self.snapshot[..self.snapshot.len() / 4 * 4])
    }

    /// `dispose()`.
    pub fn dispose(&mut self) {
        self.disposed = true;
        for s in &self.slots {
            s.buffer.destroy();
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Meta {
    frame: u64,
    count: usize,
    tag: i64,
    time: f64,
}

/// `WaterQuery`.
pub struct WaterQuery {
    queue: wgpu::Queue,
    pub capacity: usize,
    meta_buf: wgpu::Buffer,
    pts_buf: wgpu::Buffer,
    pub out_buf: wgpu::Buffer,
    pub ring: ReadbackRing,
    pipeline: wgpu::ComputePipeline,
    bind_groups: [wgpu::BindGroup; 2],
    meta_u32: [u32; 4],
    pending_count: usize,
    copy_seq: u64,
    meta_by_frame: BTreeMap<u64, Meta>,
    last_gen: u64,
    queued_tag: i64,
    queued_time: f64,
    needs_submit_kick: bool,
    pub frame: u64,
    /// Lifetime counters: full ring + failed maps, and failed maps alone.
    pub missed: u64,
    pub map_failures: u64,
    pub sample_frame: Option<u64>,
    /// Rows `(height, dispX, dispZ, 1)` of the latest readback.
    pub result: Vec<f32>,
    pub result_count: usize,
    pub result_tag: i64,
    pub result_time: f64,
}

impl WaterQuery {
    /// `new WaterQuery(device, sharedBuf, ocean, shore, samplers, capacity = 512, slots = 3)`
    /// (main.js uses 6 slots on desktop, 3 on mobile).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shared: &wgpu::Buffer,
        ocean: &OceanSim,
        shore: ShoreViews<'_>,
        lin_rep: &wgpu::Sampler,
        lin_clamp: &wgpu::Sampler,
        capacity: usize,
        slots: usize,
    ) -> Self {
        use wgpu::BufferUsages as U;
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let mk = |label: &str, size: u64, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let meta_buf = mk("uw-water-query-meta", 16, U::UNIFORM | U::COPY_DST);
        let pts_buf = mk("uw-water-query-pts", capacity as u64 * 8, U::STORAGE | U::COPY_DST);
        let out_buf = mk("uw-water-query-out", capacity as u64 * 16, U::STORAGE | U::COPY_SRC);
        let ring = ReadbackRing::new(device, capacity as u64 * 16, slots, "uw-water-query");
        let c = S::COMPUTE;
        let filtering = wgpu::SamplerBindingType::Filtering;
        let bgl = bind::layout(device, "uw-water-query", &[
            bind::uniform(0, c),
            bind::uniform(1, c),
            bind::tex(2, c, D::D2Array),
            bind::tex(3, c, D::D2),
            bind::tex(4, c, D::D2),
            bind::tex(5, c, D::D2),
            bind::sampler(6, c, filtering),
            bind::sampler(7, c, filtering),
            bind::storage(8, c, true),
            bind::storage(9, c, false),
            bind::tex(10, c, D::D2Array),
        ]);
        let module = bind::module(device, "uw-water-query", crate::uw_wgsl!("water_query.wgsl")) /* uw4-live */;
        let pipeline = bind::compute(device, "uw-water-query", &bind::pipeline_layout(device, &bgl), &module, "cs_water_query");
        let bind_groups = [0usize, 1].map(|p| {
            bind::group(device, "uw-water-query", &bgl, &[
                shared.as_entire_binding(),
                meta_buf.as_entire_binding(),
                bind::view(ocean.disp_view(p)),
                bind::view(shore.texture),
                bind::view(shore.travel),
                bind::view(shore.surf),
                bind::samp(lin_rep),
                bind::samp(lin_clamp),
                pts_buf.as_entire_binding(),
                out_buf.as_entire_binding(),
                bind::view(shore.rock_field),
            ])
        });
        Self {
            queue: queue.clone(),
            capacity,
            meta_buf,
            pts_buf,
            out_buf,
            ring,
            pipeline,
            bind_groups,
            meta_u32: [0; 4],
            pending_count: 0,
            copy_seq: 0,
            meta_by_frame: BTreeMap::new(),
            last_gen: 0,
            queued_tag: -1,
            queued_time: 0.0,
            needs_submit_kick: false,
            frame: 0,
            missed: 0,
            map_failures: 0,
            sample_frame: None,
            result: vec![0.0; capacity * 4],
            result_count: 0,
            result_tag: -1,
            result_time: 0.0,
        }
    }

    /// `reset()`: forget pending metadata after a camera cut (the ring's
    /// frame counter never rewinds).
    pub fn reset(&mut self) {
        self.meta_by_frame.clear();
        self.pending_count = 0;
        self.result_count = 0;
        self.result_tag = -1;
        self.sample_frame = None;
    }

    /// `get age()`: frames since the delivered sample was staged.
    pub fn age(&self) -> Option<u64> {
        self.sample_frame.map(|s| self.frame - s)
    }

    /// The latest readback, as [`crate::scene::floaters::Floaters::ingest`] reads it.
    pub fn result(&self) -> QueryResult<'_> {
        QueryResult { result: &self.result, count: self.result_count, tag: self.result_tag, time: self.result_time }
    }

    /// `poll()`: pull the newest completed snapshot (non-blocking).
    pub fn poll(&mut self) {
        for e in self.ring.harvest() {
            // notifySubmitted's continuation: count failed maps of copies that
            // were not superseded; drop metadata of superseded / failed copies.
            if e.updated {
                continue;
            }
            let had = self.meta_by_frame.remove(&e.frame).is_some();
            if e.failed && had && e.frame >= self.ring.latest().1 {
                self.map_failures += 1;
                self.missed += 1;
            }
        }
        let (generation, frame) = self.ring.latest();
        if generation > self.last_gen {
            self.last_gen = generation;
            if let Some(meta) = self.meta_by_frame.get(&frame).copied() {
                let n4 = meta.count.min(self.capacity) * 4;
                self.result[..n4].copy_from_slice(&self.ring.latest_f32()[..n4]);
                self.result_count = meta.count;
                self.result_tag = meta.tag;
                self.result_time = meta.time;
                self.sample_frame = Some(meta.frame);
            }
            self.meta_by_frame = self.meta_by_frame.split_off(&(frame + 1));
        }
    }

    /// `prepare(xz, count, tag, time)`: stage this frame's points (xz pairs).
    pub fn prepare(&mut self, xz: &[f32], count: usize, tag: i64, time: f64) {
        self.frame += 1;
        let n = count.min(self.capacity);
        self.pending_count = n;
        self.queued_tag = tag;
        self.queued_time = time;
        if n == 0 {
            return;
        }
        if self.meta_u32[0] != n as u32 {
            self.meta_u32[0] = n as u32;
            self.queue.write_buffer(&self.meta_buf, 0, bytemuck::cast_slice(&self.meta_u32));
        }
        self.queue.write_buffer(&self.pts_buf, 0, bytemuck::cast_slice(&xz[..n * 2]));
    }

    /// `encodeDispatch(pass)`: one dispatch on the open pre-shadow compute
    /// pass, after the ocean has written this frame's displacement (`ocean_parity`).
    pub fn encode_dispatch(&self, pass: &mut wgpu::ComputePass<'_>, ocean_parity: usize) {
        if self.pending_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_groups[ocean_parity], &[]);
        pass.dispatch_workgroups(self.pending_count.div_ceil(64) as u32, 1, 1);
    }

    /// `encodeCopy(encoder)`: copy the results into a free ring slot, right
    /// after the compute pass closes.
    pub fn encode_copy(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.pending_count == 0 {
            return;
        }
        let bytes = (self.pending_count.min(self.capacity) * 16) as u64;
        if self.ring.encode_copy(encoder, &self.out_buf, 0, bytes) {
            self.copy_seq += 1;
            self.meta_by_frame.insert(self.copy_seq, Meta { frame: self.frame, count: self.pending_count, tag: self.queued_tag, time: self.queued_time });
            self.needs_submit_kick = true;
        } else {
            self.missed += 1;
        }
    }

    /// `notifySubmitted()`: start mapping after the frame's submit. Never waits.
    pub fn notify_submitted(&mut self) {
        if !self.needs_submit_kick {
            return;
        }
        self.needs_submit_kick = false;
        self.ring.on_submitted();
    }

    /// `dispose()`.
    pub fn dispose(&mut self) {
        self.reset();
        self.needs_submit_kick = false;
        self.ring.dispose();
        self.meta_buf.destroy();
        self.pts_buf.destroy();
        self.out_buf.destroy();
    }
}
