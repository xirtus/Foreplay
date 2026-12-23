// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How long the graphics card spends on each step of a live frame. Never waits: a frame whose
//! numbers have no free slot, or make no sense, is left out.
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// The steps, in the order of [`Clock::ms`].
pub const STEPS: [&str; 5] = ["shapes", "light", "blend", "sun shadows", "sky shadows"];
pub(crate) const SHAPES: usize = 0;
pub(crate) const LIGHT: usize = 1;
pub(crate) const BLENDING: usize = 2;
pub(crate) const SUN: usize = 3;
pub(crate) const SKY: usize = 4;
const N: usize = STEPS.len();
/// Resolved queries start at multiples of this.
const APART: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
const FREE: u8 = 0;
const SENT: u8 = 1;
const HERE: u8 = 2;
const LOST: u8 = 3;

#[derive(Debug)]
struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    wrote: u32,
}

#[derive(Debug)]
pub(crate) struct Clock {
    set: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    slots: Vec<Slot>,
    tick_ms: f64,
    /// Steps stamped this frame.
    wrote: Cell<u32>,
    sum: [f64; N],
    frames: u32,
}

impl Clock {
    /// None when the device was made without timestamp queries.
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue) -> Option<Clock> {
        if !dev.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soil clock"),
                size: N as u64 * APART,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Some(Clock {
            set: dev.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("soil clock"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * N as u32,
            }),
            resolved: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            slots: (0..4)
                .map(|_| Slot {
                    buffer: buffer(wgpu::BufferUsages::MAP_READ),
                    state: Arc::new(AtomicU8::new(FREE)),
                    wrote: 0,
                })
                .collect(),
            tick_ms: f64::from(queue.get_timestamp_period()) * 1e-6,
            wrote: Cell::new(0),
            sum: [0.0; N],
            frames: 0,
        })
    }

    /// Stamp a step once a frame; a second pass of the same step goes untimed.
    fn stamp(&self, step: usize) -> Option<(u32, u32)> {
        let had = self.wrote.get();
        self.wrote.set(had | 1 << step);
        (had & 1 << step == 0).then_some((2 * step as u32, 2 * step as u32 + 1))
    }
    pub fn render(&self, step: usize) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (a, b) = self.stamp(step)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(a),
            end_of_pass_write_index: Some(b),
        })
    }
    pub fn compute(&self, step: usize) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (a, b) = self.stamp(step)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(a),
            end_of_pass_write_index: Some(b),
        })
    }

    /// Before the frame's last submit. Says which slot the numbers go to.
    pub fn finish(&mut self, enc: &mut wgpu::CommandEncoder) -> Option<usize> {
        let wrote = self.wrote.replace(0);
        let free = |s: &Slot| s.state.load(Ordering::Acquire) == FREE;
        let at = self.slots.iter().position(free)?;
        for step in (0..N).filter(|s| wrote & 1 << s != 0) {
            let (q, to) = (2 * step as u32, step as u64 * APART);
            enc.resolve_query_set(&self.set, q..q + 2, &self.resolved, to);
        }
        let slot = &mut self.slots[at];
        slot.wrote = wrote;
        enc.copy_buffer_to_buffer(&self.resolved, 0, &slot.buffer, 0, N as u64 * APART);
        Some(at)
    }

    /// After it: ask for the numbers, and take in those that have come.
    pub fn collect(&mut self, dev: &wgpu::Device, asked: Option<usize>) {
        if let Some(slot) = asked.map(|i| &self.slots[i]) {
            slot.state.store(SENT, Ordering::Release);
            let state = slot.state.clone();
            slot.buffer.map_async(wgpu::MapMode::Read, .., move |r| {
                state.store(if r.is_ok() { HERE } else { LOST }, Ordering::Release);
            });
        }
        let _ = dev.poll(wgpu::PollType::Poll);
        for s in &self.slots {
            match s.state.load(Ordering::Acquire) {
                HERE => {}
                LOST => {
                    s.state.store(FREE, Ordering::Release);
                    continue;
                }
                _ => continue,
            }
            let mut took = [0.0; N];
            let mut sound = true;
            if let Ok(bytes) = s.buffer.slice(..).get_mapped_range() {
                for step in (0..N).filter(|k| s.wrote & 1 << k != 0) {
                    let at = step * APART as usize;
                    let t: [u64; 2] = bytemuck::pod_read_unaligned(&bytes[at..at + 16]);
                    let ms = t[1].saturating_sub(t[0]) as f64 * self.tick_ms;
                    // Metal now and then gives stamps out of order or none at all
                    sound &= t[0] != 0 && t[1] >= t[0] && ms < 60_000.0;
                    took[step] = ms;
                }
            } else {
                sound = false;
            }
            s.buffer.unmap();
            s.state.store(FREE, Ordering::Release);
            if sound {
                self.frames += 1;
                for (sum, t) in self.sum.iter_mut().zip(took) {
                    *sum += t;
                }
            }
        }
    }

    /// Mean milliseconds a frame of each step since the last call, and over how many frames.
    pub fn ms(&mut self) -> Option<([f32; N], u32)> {
        let n = std::mem::take(&mut self.frames);
        let sum = std::mem::take(&mut self.sum);
        (n > 0).then(|| (sum.map(|s| (s / f64::from(n)) as f32), n))
    }
}
