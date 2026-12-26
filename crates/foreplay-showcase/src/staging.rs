//! Memory in which the processor lays down what a frame streams to the GPU, used again as soon as
//! the GPU has copied it. The queue's own way takes new memory for every write, and its copies lie
//! outside of the frame's timestamps.

use std::sync::{Arc, Mutex};

/// More than two frames are never under way; one is being written.
const KEPT: usize = 3;

#[derive(Default)]
pub(crate) struct Staging {
    /// Mapped, ready to write.
    free: Arc<Mutex<Vec<wgpu::Buffer>>>,
    /// This frame's.
    used: Option<wgpu::Buffer>,
    copies: Vec<(u64, wgpu::Buffer, u64)>,
}

impl Staging {
    /// At least `size` bytes to write to, whose copies [`Self::copy`] says.
    pub fn open(&mut self, device: &wgpu::Device, size: u64) -> &wgpu::Buffer {
        self.copies.clear();
        let mut free = self.free.lock().expect("staging");
        // those that have become too small go
        free.retain(|b| b.size() >= size);
        let b = free.pop().unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame staging"),
                size: size.next_power_of_two().max(65536),
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        });
        self.used.insert(b)
    }

    /// `size` bytes from `at` of the open memory go to the start of `to`.
    pub fn copy(&mut self, at: u64, to: &wgpu::Buffer, size: u64) {
        self.copies.push((at, to.clone(), size));
    }

    /// Everything is written; `enc` copies it.
    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder) {
        let Some(from) = &self.used else { return };
        from.unmap();
        for (at, to, size) in self.copies.drain(..) {
            enc.copy_buffer_to_buffer(from, at, &to, 0, size);
        }
    }

    /// The copies were submitted: the memory comes back when they are done.
    pub fn submitted(&mut self) {
        let Some(b) = self.used.take() else { return };
        let (free, again) = (self.free.clone(), b.clone());
        b.slice(..).map_async(wgpu::MapMode::Write, move |r| {
            let mut free = free.lock().expect("staging");
            if r.is_ok() && free.len() < KEPT {
                free.push(again);
            }
        });
    }
}
