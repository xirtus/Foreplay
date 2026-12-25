//! How long each part of a picture keeps the graphics card.

use std::cell::RefCell;
use std::time::Instant;

const MOST: usize = 24;

/// Notes how long each pass of a frame takes. A card that keeps time does so itself; with one that
/// does not, every pass is sent off and waited for alone, which makes the whole frame slower.
pub struct Clock {
    own: Option<Own>,
    names: RefCell<Vec<&'static str>>,
    waited: RefCell<Vec<(&'static str, f32)>>,
    /// What the last frame was made of, in triangles.
    pub drawn: Vec<(&'static str, u64)>,
}

struct Own {
    set: wgpu::QuerySet,
    raw: wgpu::Buffer,
    read: wgpu::Buffer,
    /// Nanoseconds a tick.
    tick: f32,
}

impl Clock {
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let size = MOST as u64 * 16;
        let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some("clock"), size, usage, mapped_at_creation: false });
        let own = device.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| Own {
            set: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("clock"), ty: wgpu::QueryType::Timestamp, count: MOST as u32 * 2 }),
            raw: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            tick: queue.get_timestamp_period(),
        });
        Self { own, names: RefCell::default(), waited: RefCell::default(), drawn: Vec::new() }
    }

    pub(super) fn over(&self, name: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let own = self.own.as_ref()?;
        let mut names = self.names.borrow_mut();
        if names.len() == MOST {
            return None;
        }
        names.push(name);
        let k = names.len() as u32 * 2;
        Some(wgpu::RenderPassTimestampWrites { query_set: &own.set, beginning_of_pass_write_index: Some(k - 2), end_of_pass_write_index: Some(k - 1) })
    }

    /// After a pass: sends off what was asked for so far and waits, if the card keeps no time.
    pub(super) fn wait(&self, name: &'static str, (device, queue): (&wgpu::Device, &wgpu::Queue), enc: &mut wgpu::CommandEncoder) {
        if self.own.is_some() {
            return;
        }
        let t0 = Instant::now();
        queue.submit([std::mem::replace(enc, device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default())).finish()]);
        if device.poll(wgpu::PollType::wait_indefinitely()).is_ok() {
            self.waited.borrow_mut().push((name, t0.elapsed().as_secs_f32() * 1000.0));
        }
    }

    pub(super) fn finish(&self, enc: &mut wgpu::CommandEncoder) {
        let n = self.names.borrow().len() as u32 * 2;
        if let Some(own) = self.own.as_ref().filter(|_| n > 0) {
            enc.resolve_query_set(&own.set, 0..n, &own.raw, 0);
            enc.copy_buffer_to_buffer(&own.raw, 0, &own.read, 0, u64::from(n) * 8);
        }
    }

    /// Milliseconds of each pass of the frame just drawn; waits for it. Passes may overlap.
    pub fn read(&self, device: &wgpu::Device) -> Vec<(&'static str, f32)> {
        let names = self.names.take();
        let Some(own) = self.own.as_ref().filter(|_| !names.is_empty()) else { return self.waited.take() };
        own.read.map_async(wgpu::MapMode::Read, .., |_| ());
        if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            own.read.unmap();
            return Vec::new();
        }
        let out = own.read.get_mapped_range(..).map_or(Vec::new(), |bytes| {
            let t: &[u64] = bytemuck::cast_slice(&bytes);
            names.iter().enumerate().map(|(k, n)| (*n, t[2 * k + 1].saturating_sub(t[2 * k]) as f32 * own.tick * 1e-6)).collect()
        });
        own.read.unmap();
        out
    }
}
