//! GPU timestamps between the passes of a play frame (`FP_GPU_TIMES=1`, needs
//! `TIMESTAMP_QUERY_INSIDE_ENCODERS`). Each [`GpuTimer::mark`] closes a span
//! named after it; [`GpuTimer::read`] returns `name=ms` for every span of the
//! last frame once the GPU has finished it.

use std::sync::Mutex;

const MAX: u32 = 64;

pub struct GpuTimer {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    marks: Mutex<Vec<&'static str>>,
    period_ns: f32,
}

impl GpuTimer {
    pub fn wanted(adapter_features: wgpu::Features) -> bool {
        std::env::var("FP_GPU_TIMES").is_ok_and(|v| v != "0") && adapter_features.contains(Self::FEATURES)
    }

    pub const FEATURES: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(Self::FEATURES) {
            return None;
        }
        let size = MAX as u64 * 8;
        Some(Self {
            qs: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("frame timestamps"), ty: wgpu::QueryType::Timestamp, count: MAX }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor { label: Some("timestamps resolve"), size, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }),
            read: device.create_buffer(&wgpu::BufferDescriptor { label: Some("timestamps read"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            marks: Mutex::new(Vec::new()),
            period_ns: queue.get_timestamp_period(),
        })
    }

    /// Start a frame's spans (the first mark of a frame opens them).
    pub fn begin(&self, enc: &mut wgpu::CommandEncoder) {
        let mut m = self.marks.lock().expect("timer marks");
        m.clear();
        enc.write_timestamp(&self.qs, 0);
        m.push("begin");
    }

    /// Close the span since the previous mark, naming it `name`.
    pub fn mark(&self, enc: &mut wgpu::CommandEncoder, name: &'static str) {
        let mut m = self.marks.lock().expect("timer marks");
        if m.is_empty() || m.len() as u32 >= MAX {
            return;
        }
        enc.write_timestamp(&self.qs, m.len() as u32);
        m.push(name);
    }

    /// Resolve the frame's timestamps into the readback buffer.
    pub fn finish(&self, enc: &mut wgpu::CommandEncoder) {
        let n = self.marks.lock().expect("timer marks").len() as u32;
        if n < 2 {
            return;
        }
        enc.resolve_query_set(&self.qs, 0..n, &self.resolve, 0);
        enc.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, n as u64 * 8);
    }

    /// After the frame's work finished: `name=ms ...` per span and the total.
    pub fn read(&self, device: &wgpu::Device) -> Option<String> {
        let marks = self.marks.lock().expect("timer marks").clone();
        if marks.len() < 2 {
            return None;
        }
        let n = marks.len() as u64;
        let slice = self.read.slice(0..n * 8);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().ok()?.ok()?;
        let ts: Vec<u64> = bytemuck::cast_slice::<u8, u64>(&slice.get_mapped_range().expect("timestamps")).to_vec();
        self.read.unmap();
        let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * self.period_ns as f64 / 1e6;
        let mut out = String::new();
        for k in 1..marks.len() {
            out.push_str(&format!("{}={:.2} ", marks[k], ms(ts[k - 1], ts[k])));
        }
        out.push_str(&format!("total={:.2}", ms(ts[0], ts[marks.len() - 1])));
        Some(out)
    }
}
