//! GPU timestamp marks for one Rays House frame.
//!
//! Off by default. When switched on with [`super::pipeline::RayPipeline::set_gpu_marks`],
//! the pipeline writes one encoder timestamp after each stage of
//! `execute_pre_tonemap`, and [`RayGpuMarks::read`] turns the marks into per-stage GPU
//! times after the frame finished. A mark measures the time since the previous mark, so a
//! mark at the start of an encoder measures the gap between submissions (idle time or work
//! submitted by someone else, such as the upscaler), not a pass.
//!
//! Needs `TIMESTAMP_QUERY` and `TIMESTAMP_QUERY_INSIDE_ENCODERS`; without them
//! [`RayGpuMarks::new`] returns `None` and nothing is written.

/// Most marks one frame can hold; extra marks are dropped and counted.
pub const RAY_GPU_MARK_SLOTS: u32 = 48;

/// One stage's GPU time.
#[derive(Clone, Debug, PartialEq)]
pub struct RayGpuStage {
    /// Name of the stage that ended at this mark.
    pub name: &'static str,
    /// GPU time since the previous mark, in milliseconds.
    pub ms: f64,
}

/// A finished frame's stages, plus the raw ticks so callers can line them up with other
/// timestamp sets written on the same queue.
#[derive(Clone, Debug, PartialEq)]
pub struct RayGpuFrameMarks {
    pub stages: Vec<RayGpuStage>,
    /// First mark to last mark.
    pub total_ms: f64,
    pub raw_ticks: Vec<u64>,
    pub ns_per_tick: f64,
    /// Marks left out because the frame wrote more than [`RAY_GPU_MARK_SLOTS`].
    pub dropped: u32,
}

/// Timestamp query set plus this frame's mark names.
#[derive(Debug)]
pub struct RayGpuMarks {
    queries: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    names: Vec<&'static str>,
    dropped: u32,
}

impl RayGpuMarks {
    /// `None` when the device can't write timestamps inside encoders.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let need =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !device.features().contains(need) {
            return None;
        }
        let bytes = u64::from(RAY_GPU_MARK_SLOTS) * 8;
        Some(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("rh_gpu_marks"),
                ty: wgpu::QueryType::Timestamp,
                count: RAY_GPU_MARK_SLOTS,
            }),
            resolve_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rh_gpu_marks_resolve"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            read_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rh_gpu_marks_read"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            names: Vec::with_capacity(RAY_GPU_MARK_SLOTS as usize),
            dropped: 0,
        })
    }

    /// Forget the previous frame's marks. Call before the frame's first mark.
    pub fn begin_frame(&mut self) {
        self.names.clear();
        self.dropped = 0;
    }

    /// Write a timestamp now; `name` is the stage that just ended.
    pub fn mark(&mut self, enc: &mut wgpu::CommandEncoder, name: &'static str) {
        let slot = self.names.len() as u32;
        if slot >= RAY_GPU_MARK_SLOTS {
            self.dropped += 1;
            return;
        }
        enc.write_timestamp(&self.queries, slot);
        self.names.push(name);
    }

    /// Number of marks written so far this frame.
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Wait for the GPU, then read this frame's marks. Blocks: diagnostics only.
    pub fn read(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<RayGpuFrameMarks> {
        let n = self.names.len() as u32;
        if n < 2 {
            return None;
        }
        let bytes = u64::from(n) * 8;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rh_gpu_marks_resolve_enc"),
        });
        enc.resolve_query_set(&self.queries, 0..n, &self.resolve_buf, 0);
        enc.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.read_buf, 0, bytes);
        queue.submit(Some(enc.finish()));
        let slice = self.read_buf.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let raw_ticks: Vec<u64> = {
            let view = slice.get_mapped_range().ok()?;
            bytemuck::cast_slice::<u8, u64>(&view).to_vec()
        };
        self.read_buf.unmap();
        let ns_per_tick = f64::from(queue.get_timestamp_period());
        let ms = |a: u64, b: u64| (b.saturating_sub(a) as f64) * ns_per_tick / 1.0e6;
        let stages = (1..raw_ticks.len())
            .map(|i| RayGpuStage {
                name: self.names[i],
                ms: ms(raw_ticks[i - 1], raw_ticks[i]),
            })
            .collect();
        let total_ms = ms(raw_ticks[0], raw_ticks[raw_ticks.len() - 1]);
        Some(RayGpuFrameMarks {
            stages,
            total_ms,
            raw_ticks,
            ns_per_tick,
            dropped: self.dropped,
        })
    }
}
