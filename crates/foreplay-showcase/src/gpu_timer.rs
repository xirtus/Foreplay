//! GPU timestamps between the passes of a play frame (`FP_GPU_TIMES=1`, needs
//! `TIMESTAMP_QUERY_INSIDE_ENCODERS`). Each [`GpuTimer::mark`] closes a span
//! named after it; [`GpuTimer::read`] returns `name=ms` for every span of the
//! previous frame (two read slots, so reading never waits on the frame in flight).

use std::sync::Mutex;

const MAX: u32 = 64;

pub struct GpuTimer {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    marks: Mutex<Vec<&'static str>>,
    slots: Mutex<[Slot; 2]>,
    seq: std::sync::atomic::AtomicU64,
    /// Number and last timestamp of the frame read before.
    before: Mutex<Option<(u64, u64)>>,
    period_ns: f32,
}

struct Slot {
    read: wgpu::Buffer,
    marks: Vec<&'static str>,
    index: Option<wgpu::SubmissionIndex>,
    seq: u64,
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
            slots: Mutex::new(std::array::from_fn(|_| Slot {
                read: device.create_buffer(&wgpu::BufferDescriptor { label: Some("timestamps read"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
                marks: Vec::new(),
                index: None,
                seq: 0,
            })),
            seq: std::sync::atomic::AtomicU64::new(0),
            before: Mutex::new(None),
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

    /// Resolve the frame's timestamps into a free read slot.
    pub fn finish(&self, enc: &mut wgpu::CommandEncoder) {
        let marks = self.marks.lock().expect("timer marks").clone();
        let n = marks.len() as u32;
        if n < 2 {
            return;
        }
        let mut slots = self.slots.lock().expect("timer slots");
        let Some(slot) = slots.iter_mut().find(|s| s.marks.is_empty()) else { return };
        enc.resolve_query_set(&self.qs, 0..n, &self.resolve, 0);
        enc.copy_buffer_to_buffer(&self.resolve, 0, &slot.read, 0, n as u64 * 8);
        slot.marks = marks;
        slot.index = None;
    }

    /// The frame just finished in `finish` was submitted as `index`.
    pub fn submitted(&self, index: wgpu::SubmissionIndex) {
        let mut slots = self.slots.lock().expect("timer slots");
        if let Some(slot) = slots.iter_mut().find(|s| !s.marks.is_empty() && s.index.is_none()) {
            slot.index = Some(index);
            slot.seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The previous frame's spans, `total=ms between=ms name=ms ...`, where `between` is what lies
    /// between the frame before and this one: uploads, the copy to the CPU, or nothing to do (read once a newer
    /// frame is submitted, so this never waits on the frame in flight).
    pub fn read(&self, device: &wgpu::Device) -> Option<String> {
        let mut slots = self.slots.lock().expect("timer slots");
        if slots.iter().filter(|s| s.index.is_some()).count() < 2 {
            return None;
        }
        let slot = slots.iter_mut().filter(|s| s.index.is_some()).min_by_key(|s| s.seq)?;
        let index = slot.index.take()?;
        let marks = std::mem::take(&mut slot.marks);
        let seq = slot.seq;
        let n = marks.len() as u64;
        let slice = slot.read.slice(0..n * 8);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None });
        rx.recv().ok()?.ok()?;
        let ts: Vec<u64> = bytemuck::cast_slice::<u8, u64>(&slice.get_mapped_range().expect("timestamps")).to_vec();
        slot.read.unmap();
        let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * self.period_ns as f64 / 1e6;
        let last = ts[marks.len() - 1];
        let mut out = format!("total={:.2} ", ms(ts[0], last));
        if let Some((_, end)) = self.before.lock().expect("timer").replace((seq, last)).filter(|b| b.0 + 1 == seq) {
            out.push_str(&format!("between={:.2} ", ms(end, ts[0])));
        }
        for k in 1..marks.len() {
            out.push_str(&format!("{}={:.2} ", marks[k], ms(ts[k - 1], ts[k])));
        }
        out.pop();
        Some(out)
    }
}
