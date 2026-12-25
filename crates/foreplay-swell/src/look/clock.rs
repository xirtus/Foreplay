//! How long each part of a picture keeps the graphics card.

use std::cell::RefCell;

const MOST: usize = 24;

/// Notes when each pass of a frame begins and ends.
pub struct Clock {
    set: wgpu::QuerySet,
    raw: wgpu::Buffer,
    read: wgpu::Buffer,
    names: RefCell<Vec<&'static str>>,
    /// What the last frame was made of, in triangles.
    pub drawn: Vec<(&'static str, u64)>,
    /// Nanoseconds a tick.
    tick: f32,
}

impl Clock {
    /// None where the card keeps no time.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let size = MOST as u64 * 16;
        let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some("clock"), size, usage, mapped_at_creation: false });
        Some(Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("clock"), ty: wgpu::QueryType::Timestamp, count: MOST as u32 * 2 }),
            raw: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            names: RefCell::default(),
            drawn: Vec::new(),
            tick: queue.get_timestamp_period(),
        })
    }

    pub(super) fn over(&self, name: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let mut names = self.names.borrow_mut();
        if names.len() == MOST {
            return None;
        }
        names.push(name);
        let k = names.len() as u32 * 2;
        Some(wgpu::RenderPassTimestampWrites { query_set: &self.set, beginning_of_pass_write_index: Some(k - 2), end_of_pass_write_index: Some(k - 1) })
    }

    pub(super) fn finish(&self, enc: &mut wgpu::CommandEncoder) {
        let n = self.names.borrow().len() as u32 * 2;
        if n > 0 {
            enc.resolve_query_set(&self.set, 0..n, &self.raw, 0);
            enc.copy_buffer_to_buffer(&self.raw, 0, &self.read, 0, u64::from(n) * 8);
        }
    }

    /// Milliseconds of each pass of the frame just drawn; waits for it. Passes may overlap.
    pub fn read(&self, device: &wgpu::Device) -> Vec<(&'static str, f32)> {
        let names = self.names.take();
        self.read.map_async(wgpu::MapMode::Read, .., |_| ());
        if names.is_empty() || device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            self.read.unmap();
            return Vec::new();
        }
        let out = self.read.get_mapped_range(..).map_or(Vec::new(), |bytes| {
            let t: &[u64] = bytemuck::cast_slice(&bytes);
            names.iter().enumerate().map(|(k, n)| (*n, t[2 * k + 1].saturating_sub(t[2 * k]) as f32 * self.tick * 1e-6)).collect()
        });
        self.read.unmap();
        out
    }
}
