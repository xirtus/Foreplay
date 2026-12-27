//! Shows finished pictures on a thread of their own.
//!
//! The frame loop hands each frame over as soon as it is submitted and goes on with the next one;
//! this thread waits for the GPU and gives the picture to the host the moment it is done. So the
//! mouse that late look put into it does not age by a frame, and nobody waits. When the GPU is
//! slower than the processor, the loop waits in [`Shower::give`] until the picture before is out:
//! never more than two frames are under way.

use crate::late_look::{Records, Taken};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Maximum number of `MAP_READ` readback buffers kept in [`ReadbackPool`].
const READBACK_POOL_MAX: usize = 4;

struct PooledReadback {
    w: u32,
    h: u32,
    bpr: u32,
    buf: wgpu::Buffer,
}

/// Reusable pool of `MAP_READ | COPY_DST` readback buffers keyed by `(w, h, bpr)`.
/// Stale-sized entries are dropped on resize so old multi-MB buffers do not linger.
#[derive(Clone, Default)]
pub(crate) struct ReadbackPool {
    inner: Arc<Mutex<Vec<PooledReadback>>>,
}

impl ReadbackPool {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Pop a matching `(w, h, bpr)` buffer if available, dropping stale-sized entries.
    pub(crate) fn acquire(&self, w: u32, h: u32, bpr: u32) -> Option<wgpu::Buffer> {
        let mut pool = self.inner.lock().ok()?;
        pool.retain(|e| (e.w, e.h, e.bpr) == (w, h, bpr));
        pool.pop().map(|e| e.buf)
    }

    /// Return an unmapped readback buffer to the pool (capped at [`READBACK_POOL_MAX`]).
    pub(crate) fn release(&self, w: u32, h: u32, bpr: u32, buf: wgpu::Buffer) {
        if let Ok(mut pool) = self.inner.lock() {
            if pool.first().is_some_and(|e| (e.w, e.h, e.bpr) != (w, h, bpr)) {
                return;
            }
            if pool.len() < READBACK_POOL_MAX {
                pool.push(PooledReadback { w, h, bpr, buf });
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner.lock().map(|p| p.len()).unwrap_or(0)
    }
}

/// How often it looks whether the GPU is done. Sleeping in the driver instead would keep a lock of
/// wgpu's that others may need meanwhile.
const LOOK: Duration = Duration::from_micros(500);

/// A finished frame, still in the memory the GPU wrote it to.
#[derive(Clone, Copy, Debug)]
pub struct Picture<'a> {
    /// RGBA8, `stride` bytes a line.
    pub pixels: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    /// Counts the frames given to this thread, from 1.
    pub number: u32,
    /// The mouse sample that late look put in.
    pub taken: Option<Taken>,
}

/// A submitted frame whose picture is on its way into `buf`.
pub(crate) struct Coming {
    pub buf: wgpu::Buffer,
    pub mapped: Receiver<Result<(), wgpu::BufferAsyncError>>,
    pub submitted: Instant,
    pub size: [u32; 2],
    pub stride: u32,
    /// Where late look writes what it took, and for which frame.
    pub late: Option<(Records, u32)>,
    /// Optional pool to return `buf` to right after `unmap()`.
    pub recycle: Option<ReadbackPool>,
}

pub(crate) struct Shower {
    to: Option<SyncSender<Coming>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// How long the GPU had worked on the last picture, µs.
    gpu_us: Arc<AtomicU32>,
}

impl Shower {
    pub fn start(device: wgpu::Device, mut show: impl FnMut(Picture<'_>) + Send + 'static) -> std::io::Result<Self> {
        // No room in between: giving one waits until the one before is shown.
        let (to, from) = std::sync::mpsc::sync_channel::<Coming>(0);
        let gpu_us = Arc::new(AtomicU32::new(0));
        let told = gpu_us.clone();
        let thread = std::thread::Builder::new().name("fp-show".into()).spawn(move || {
            let mut done = None;
            for (c, number) in from.iter().zip(1..) {
                let Some(waited) = wait(&device, &c.mapped) else { continue };
                let now = Instant::now();
                told.store((busy(waited, c.submitted, done.replace(now), now).as_micros() as u32).max(1), Relaxed);
                if let Ok(pixels) = c.buf.slice(..).get_mapped_range() {
                    let taken = c.late.and_then(|(r, frame)| r.taken(frame));
                    show(Picture { pixels: &pixels, stride: c.stride as usize, width: c.size[0] as usize, height: c.size[1] as usize, number, taken });
                }
                c.buf.unmap();
                if let Some(pool) = c.recycle {
                    pool.release(c.size[0], c.size[1], c.stride, c.buf);
                }
            }
        })?;
        Ok(Self { to: Some(to), thread: Some(thread), gpu_us })
    }

    /// Hands a frame over; returns once the one before is out. `false` when the thread is gone.
    pub fn give(&self, c: Coming) -> bool {
        self.to.as_ref().is_some_and(|to| to.send(c).is_ok())
    }

    /// How long the GPU worked on the last picture that came out, ms; `None` before the first.
    pub fn gpu_ms(&self) -> Option<f32> {
        let us = self.gpu_us.load(Relaxed);
        (us > 0).then_some(us as f32 / 1000.0)
    }
}

impl Drop for Shower {
    /// After this the host's `show` is not called any more.
    fn drop(&mut self) {
        self.to = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Whether the picture was still to come at the first look; `None` when it never comes (the device
/// is lost).
fn wait(device: &wgpu::Device, mapped: &Receiver<Result<(), wgpu::BufferAsyncError>>) -> Option<bool> {
    let mut waited = false;
    loop {
        device.poll(wgpu::PollType::Poll).ok()?;
        match mapped.try_recv() {
            Ok(r) => return r.ok().map(|()| waited),
            Err(TryRecvError::Disconnected) => return None,
            Err(TryRecvError::Empty) => {
                waited = true;
                std::thread::sleep(LOOK);
            }
        }
    }
}

/// The GPU begins a frame when it has it and is done with the one before. A picture that was there at
/// the first look was finished while the host showed the one before: nobody knows when, and the GPU
/// is not what holds the frames up, so that counts as no time.
fn busy(waited: bool, submitted: Instant, before: Option<Instant>, now: Instant) -> Duration {
    if !waited {
        return Duration::ZERO;
    }
    now.saturating_duration_since(before.map_or(submitted, |b| b.max(submitted)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gpu_works_on_one_frame_at_a_time() {
        let t = Instant::now();
        let at = |ms: u64| t + Duration::from_millis(ms);
        // idle until it came
        assert_eq!(busy(true, at(30), Some(at(20)), at(46)), Duration::from_millis(16));
        // still at the one before when it came
        assert_eq!(busy(true, at(30), Some(at(40)), at(56)), Duration::from_millis(16));
        assert_eq!(busy(true, at(30), None, at(46)), Duration::from_millis(16));
        // done during 30 ms in which the host showed the one before
        assert_eq!(busy(false, at(21), Some(at(20)), at(50)), Duration::ZERO);
    }
}
