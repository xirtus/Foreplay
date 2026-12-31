// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-GPL, lock-free SPSC streaming voice channel (`#954` `G11`).
//!
//! Carries `20 ms` (`960`-sample @ `48 kHz`) mono PCM frames paired with inline
//! `0..=14` viseme events from any out-of-process or zero-GPL TTS producer
//! (e.g. `Apache-2.0` `vox-eris` `EVXC2` or `ursula speak` sidecar) straight
//! into the real-time audio mixer and face driver with:
//! - **compile-time SPSC exclusivity** via split `(VoiceStreamProducer, VoiceStreamConsumer)`
//!   handles (`Send`, `!Sync`, `!Clone`)
//! - **zero `unsafe`** (uses atomic integer slots)
//! - **zero heap allocations** after construction
//! - **O(1) wait-free atomic barge-in** via wrapping epoch cancellation (`epoch != cur_epoch`)

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::{Arc, Weak};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::island_soundscape::MAX_ACTIVE_VOICES;

/// Samples in one `20 ms` mono frame at `48 kHz`.
pub const VOICE_FRAME_SAMPLES: usize = 960;
/// Maximum inline `0..=14` viseme events carried per `20 ms` frame.
pub const MAX_FRAME_VISEMES: usize = 8;
/// Default power-of-two ring capacity (`8 × 20 ms = 160 ms` jitter buffer).
pub const DEFAULT_RING_FRAMES: usize = 8;

/// One sample-locked `0..=14` viseme marker inside a streamed `20 ms` frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamViseme {
    /// Sample offset strictly within `[0, frame_len)`.
    pub offset_samples: u16,
    /// Canonical `0..=14` Foreplay viseme ID (`0=Sil .. 14=OU`).
    pub phoneme_id: u8,
    /// Normalized amplitude in `[0.0, 1.0]`.
    pub amp: f32,
}

impl StreamViseme {
    #[inline]
    fn pack(self) -> u64 {
        let id = self.phoneme_id.min(14) as u64;
        let amp = if self.amp.is_finite() {
            (self.amp.clamp(0.0, 1.0) * 65_535.0).round() as u64
        } else {
            0
        };
        u64::from(self.offset_samples) | (id << 16) | (amp << 24)
    }

    #[inline]
    fn unpack(bits: u64) -> Self {
        let offset_samples = (bits & 0xFFFF) as u16;
        let phoneme_id = ((bits >> 16) & 0xFF).min(14) as u8;
        let amp = ((bits >> 24) & 0xFFFF) as f32 / 65_535.0;
        Self {
            offset_samples,
            phoneme_id,
            amp,
        }
    }
}

/// Default sample rate (Hz) used when a caller does not specify one explicitly.
pub const DEFAULT_VOICE_SAMPLE_RATE: u32 = 48_000;

/// Validates PCM length, viseme count, sample-offset bounds, and monotonic
/// non-decreasing viseme order for one streamed voice frame.
#[must_use]
pub fn validate_frame(pcm: &[f32], visemes: &[StreamViseme]) -> bool {
    if pcm.len() > VOICE_FRAME_SAMPLES || visemes.len() > MAX_FRAME_VISEMES {
        return false;
    }
    let n = pcm.len();
    let mut prev_offset = 0u16;
    for (i, v) in visemes.iter().enumerate() {
        if usize::from(v.offset_samples) >= n {
            return false;
        }
        if i > 0 && v.offset_samples < prev_offset {
            return false;
        }
        prev_offset = v.offset_samples;
    }
    true
}

/// Owned snapshot popped by the audio consumer (zero heap allocs).
#[derive(Clone, Debug)]
pub struct PoppedVoiceFrame {
    pub samples: [f32; VOICE_FRAME_SAMPLES],
    pub len: usize,
    pub sample_rate: u32,
    pub epoch: u64,
    pub visemes: [StreamViseme; MAX_FRAME_VISEMES],
    pub viseme_len: usize,
}

impl PoppedVoiceFrame {
    /// Sample rate (Hz) of the popped mono PCM frame.
    #[must_use]
    pub const fn frame_sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

impl Default for PoppedVoiceFrame {
    fn default() -> Self {
        Self {
            samples: [0.0; VOICE_FRAME_SAMPLES],
            len: 0,
            sample_rate: DEFAULT_VOICE_SAMPLE_RATE,
            epoch: 0,
            visemes: [StreamViseme {
                offset_samples: 0,
                phoneme_id: 0,
                amp: 0.0,
            }; MAX_FRAME_VISEMES],
            viseme_len: 0,
        }
    }
}

struct FrameSlot {
    samples: Box<[AtomicU32]>,
    len: AtomicUsize,
    sample_rate: AtomicU32,
    epoch: AtomicU64,
    visemes: [AtomicU64; MAX_FRAME_VISEMES],
    viseme_len: AtomicUsize,
}

impl FrameSlot {
    fn new() -> Self {
        let samples = (0..VOICE_FRAME_SAMPLES)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            samples,
            len: AtomicUsize::new(0),
            sample_rate: AtomicU32::new(DEFAULT_VOICE_SAMPLE_RATE),
            epoch: AtomicU64::new(0),
            visemes: std::array::from_fn(|_| AtomicU64::new(0)),
            viseme_len: AtomicUsize::new(0),
        }
    }
}

struct RingInner {
    slots: Box<[FrameSlot]>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
    epoch: AtomicU64,
    consumer_alive: AtomicBool,
}

impl RingInner {
    fn new(frames: usize) -> Self {
        let cap = frames.max(2).next_power_of_two();
        let slots = (0..cap).map(|_| FrameSlot::new()).collect::<Vec<_>>().into_boxed_slice();
        Self {
            slots,
            mask: cap - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            epoch: AtomicU64::new(1),
            consumer_alive: AtomicBool::new(true),
        }
    }

    #[inline]
    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[inline]
    fn available_read(&self) -> usize {
        // Load tail before head so wrapping_sub never observes head < tail.
        let tail = self.tail.load(Ordering::Acquire);
        let head = self.head.load(Ordering::Acquire);
        head.wrapping_sub(tail).min(self.slots.len())
    }

    #[inline]
    fn barge_in(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
    }
}

/// Weak read-only observer for background cancellation watchers (never inflates
/// `Arc::strong_count` and never touches SPSC ring indices).
#[derive(Clone)]
pub(crate) struct VoiceEpochObserver {
    inner: Weak<RingInner>,
}

impl VoiceEpochObserver {
    #[inline]
    pub(crate) fn should_cancel(&self, expected_epoch: u64) -> bool {
        match self.inner.upgrade() {
            Some(ring) => {
                ring.epoch() != expected_epoch || !ring.consumer_alive.load(Ordering::Acquire)
            }
            None => true,
        }
    }
}

/// Exclusive single-producer handle for a [`voice_stream_channel`].
/// `Send`, `!Sync`, `!Clone`: Rust's type system guarantees only one writer touches `head`.
pub struct VoiceStreamProducer {
    inner: Arc<RingInner>,
    _not_sync: PhantomData<Cell<()>>,
}

impl std::fmt::Debug for VoiceStreamProducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceStreamProducer")
            .field("capacity_frames", &self.inner.slots.len())
            .field("available_write", &self.available_write())
            .field("epoch", &self.epoch())
            .finish()
    }
}

impl VoiceStreamProducer {
    /// Capacity in `20 ms` frame slots.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.slots.len()
    }

    /// Current barge-in epoch.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.inner.epoch()
    }

    /// Free frame slots available for writing.
    #[must_use]
    pub fn available_write(&self) -> usize {
        self.inner
            .slots
            .len()
            .saturating_sub(self.inner.available_read())
    }

    /// Returns `true` when the paired [`VoiceStreamConsumer`] has been dropped.
    #[must_use]
    pub fn is_disconnected(&self) -> bool {
        !self.inner.consumer_alive.load(Ordering::Acquire) || Arc::strong_count(&self.inner) <= 1
    }

    pub(crate) fn epoch_observer(&self) -> VoiceEpochObserver {
        VoiceEpochObserver {
            inner: Arc::downgrade(&self.inner),
        }
    }

    /// Pushes one mono PCM frame (`pcm.len() <= VOICE_FRAME_SAMPLES`) at `48_000 Hz`
    /// tagged with `epoch`.
    ///
    /// Rejects (`false`) when:
    /// - `epoch != self.epoch()` (stale or unauthorized future epoch)
    /// - `pcm.len() > VOICE_FRAME_SAMPLES` (no silent truncation)
    /// - `visemes.len() > MAX_FRAME_VISEMES`
    /// - any `StreamViseme::offset_samples` is `>= pcm.len()`, unsorted, or non-empty on empty PCM
    /// - the ring is full
    pub fn push_frame(&mut self, epoch: u64, pcm: &[f32], visemes: &[StreamViseme]) -> bool {
        self.push_frame_with_rate(epoch, DEFAULT_VOICE_SAMPLE_RATE, pcm, visemes)
    }

    /// Like [`Self::push_frame`], tagging the frame with an explicit `sample_rate` (Hz).
    pub fn push_frame_with_rate(
        &mut self,
        epoch: u64,
        sample_rate: u32,
        pcm: &[f32],
        visemes: &[StreamViseme],
    ) -> bool {
        if epoch != self.inner.epoch() || sample_rate == 0 || !validate_frame(pcm, visemes) {
            return false;
        }
        let n = pcm.len();
        let head = self.inner.head.load(Ordering::Relaxed);
        let tail = self.inner.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.inner.slots.len() {
            return false;
        }
        let slot = &self.inner.slots[head & self.inner.mask];
        for (i, &s) in pcm.iter().enumerate() {
            let clean = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            slot.samples[i].store(clean.to_bits(), Ordering::Relaxed);
        }
        for (i, &v) in visemes.iter().enumerate() {
            slot.visemes[i].store(v.pack(), Ordering::Relaxed);
        }
        slot.len.store(n, Ordering::Relaxed);
        slot.sample_rate.store(sample_rate, Ordering::Relaxed);
        slot.viseme_len.store(visemes.len(), Ordering::Relaxed);
        slot.epoch.store(epoch, Ordering::Relaxed);
        self.inner.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }
}

/// Exclusive single-consumer handle for a [`voice_stream_channel`].
/// `Send`, `!Sync`, `!Clone`: Rust's type system guarantees only one reader touches `tail`.
pub struct VoiceStreamConsumer {
    inner: Arc<RingInner>,
    _not_sync: PhantomData<Cell<()>>,
}

impl Drop for VoiceStreamConsumer {
    fn drop(&mut self) {
        self.inner.consumer_alive.store(false, Ordering::Release);
    }
}

impl std::fmt::Debug for VoiceStreamConsumer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceStreamConsumer")
            .field("capacity_frames", &self.inner.slots.len())
            .field("available_read", &self.available_read())
            .field("epoch", &self.epoch())
            .finish()
    }
}

impl VoiceStreamConsumer {
    /// Capacity in `20 ms` frame slots.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.slots.len()
    }

    /// Current barge-in epoch.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.inner.epoch()
    }

    /// Queued unread frame count (may include stale pre-barge-in frames until popped).
    #[must_use]
    pub fn available_read(&self) -> usize {
        self.inner.available_read()
    }

    /// Cancels all queued frames immediately (wait-free, lock-free, O(1)).
    /// Returns the new active epoch that subsequent producer pushes must carry.
    pub fn barge_in(&mut self) -> u64 {
        self.inner.barge_in()
    }

    /// Pops the next live frame matching `self.epoch()` into `out`, silently
    /// discarding any frames invalidated by [`Self::barge_in`].
    pub fn pop_live_frame(&mut self, out: &mut PoppedVoiceFrame) -> bool {
        let cur_epoch = self.inner.epoch();
        let mut tail = self.inner.tail.load(Ordering::Relaxed);
        let head = self.inner.head.load(Ordering::Acquire);
        while tail != head {
            let slot = &self.inner.slots[tail & self.inner.mask];
            let frame_epoch = slot.epoch.load(Ordering::Relaxed);
            tail = tail.wrapping_add(1);
            if frame_epoch != cur_epoch {
                continue;
            }
            let len = slot.len.load(Ordering::Relaxed).min(VOICE_FRAME_SAMPLES);
            for (dst, src) in out.samples[..len].iter_mut().zip(&slot.samples[..len]) {
                *dst = f32::from_bits(src.load(Ordering::Relaxed));
            }
            let vlen = slot.viseme_len.load(Ordering::Relaxed).min(MAX_FRAME_VISEMES);
            for (dst, src) in out.visemes[..vlen].iter_mut().zip(&slot.visemes[..vlen]) {
                *dst = StreamViseme::unpack(src.load(Ordering::Relaxed));
            }
            out.len = len;
            let sr = slot.sample_rate.load(Ordering::Relaxed);
            out.sample_rate = if sr > 0 { sr } else { DEFAULT_VOICE_SAMPLE_RATE };
            out.epoch = frame_epoch;
            out.viseme_len = vlen;
            self.inner.tail.store(tail, Ordering::Release);
            return true;
        }
        self.inner.tail.store(tail, Ordering::Release);
        false
    }
}

/// Creates a compile-time-exclusive SPSC streaming voice channel holding `frames`
/// slots (rounded up to a power of two, minimum 2).
#[must_use]
pub fn voice_stream_channel(frames: usize) -> (VoiceStreamProducer, VoiceStreamConsumer) {
    let inner = Arc::new(RingInner::new(frames));
    (
        VoiceStreamProducer {
            inner: Arc::clone(&inner),
            _not_sync: PhantomData,
        },
        VoiceStreamConsumer {
            inner,
            _not_sync: PhantomData,
        },
    )
}

/// Pre-allocated pool of [`MAX_ACTIVE_VOICES`] exclusive SPSC streaming consumers.
/// Zero heap allocations occur during steady-state mixing or barge-in.
#[derive(Debug)]
pub struct VoiceStreamPool {
    producers: Vec<Option<VoiceStreamProducer>>,
    consumers: Vec<VoiceStreamConsumer>,
    gains: Vec<f32>,
    pans: Vec<f32>,
    scratch: PoppedVoiceFrame,
}

impl Default for VoiceStreamPool {
    fn default() -> Self {
        Self::new(DEFAULT_RING_FRAMES)
    }
}

impl VoiceStreamPool {
    /// Creates a pool of `MAX_ACTIVE_VOICES` streaming slots.
    #[must_use]
    pub fn new(frames_per_voice: usize) -> Self {
        let mut producers = Vec::with_capacity(MAX_ACTIVE_VOICES);
        let mut consumers = Vec::with_capacity(MAX_ACTIVE_VOICES);
        for _ in 0..MAX_ACTIVE_VOICES {
            let (p, c) = voice_stream_channel(frames_per_voice);
            producers.push(Some(p));
            consumers.push(c);
        }
        Self {
            producers,
            consumers,
            gains: vec![1.0_f32; MAX_ACTIVE_VOICES],
            pans: vec![0.0_f32; MAX_ACTIVE_VOICES],
            scratch: PoppedVoiceFrame::default(),
        }
    }

    /// Takes exclusive ownership of the producer handle for `slot` (`0..MAX_ACTIVE_VOICES`).
    /// Subsequent calls for the same slot return `None`, enforcing SPSC at compile/API time.
    pub fn take_producer(&mut self, slot: usize) -> Option<VoiceStreamProducer> {
        self.producers.get_mut(slot).and_then(Option::take)
    }

    /// Immediately cancels all queued frames for `slot` and returns its new epoch.
    pub fn barge_in(&mut self, slot: usize) -> Option<u64> {
        self.consumers.get_mut(slot).map(VoiceStreamConsumer::barge_in)
    }

    /// Sets linear gain (`[0.0, 2.0]`) and stereo pan (`[-1.0, 1.0]`) for `slot`.
    pub fn set_gain_pan(&mut self, slot: usize, gain: f32, pan: f32) {
        if let Some(g) = self.gains.get_mut(slot) {
            *g = if gain.is_finite() { gain.clamp(0.0, 2.0) } else { 0.0 };
        }
        if let Some(p) = self.pans.get_mut(slot) {
            *p = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
        }
    }

    /// Mixes up to one live `20 ms` stereo frame per active slot into `dst`
    /// with equal-power pan and hard `[-1.0, 1.0]` output clamp, invoking
    /// `on_viseme(slot, viseme)` for each inline viseme marker.
    /// Returns the number of active slots mixed this tick.
    pub fn mix_into_stereo(
        &mut self,
        dst: &mut [[f32; 2]; VOICE_FRAME_SAMPLES],
        mut on_viseme: impl FnMut(usize, StreamViseme),
    ) -> usize {
        dst.fill([0.0, 0.0]);
        let mut mixed = 0usize;
        for slot in 0..self.consumers.len() {
            if !self.consumers[slot].pop_live_frame(&mut self.scratch) {
                continue;
            }
            mixed += 1;
            let gain = self.gains[slot];
            let angle = (self.pans[slot] + 1.0) * (std::f32::consts::FRAC_PI_4);
            let gl = gain * angle.cos();
            let gr = gain * angle.sin();
            let len = self.scratch.len;
            for (d, &s) in dst[..len].iter_mut().zip(&self.scratch.samples[..len]) {
                d[0] += s * gl;
                d[1] += s * gr;
            }
            for &v in &self.scratch.visemes[..self.scratch.viseme_len] {
                on_viseme(slot, v);
            }
        }
        if mixed > 0 {
            for frame in dst.iter_mut() {
                frame[0] = frame[0].clamp(-1.0, 1.0);
                frame[1] = frame[1].clamp(-1.0, 1.0);
            }
        }
        mixed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spsc_channel_validates_bounds_and_sanitizes_nan() {
        let (mut prod, mut cons) = voice_stream_channel(4);
        let ep = prod.epoch();
        // Reject oversized PCM without silent truncation.
        assert!(!prod.push_frame(ep, &[0.1; VOICE_FRAME_SAMPLES + 1], &[]));
        // Reject out-of-bounds viseme offset.
        assert!(!prod.push_frame(
            ep,
            &[0.1; 16],
            &[StreamViseme { offset_samples: 16, phoneme_id: 10, amp: 0.9 }],
        ));
        assert!(!prod.push_frame(
            ep,
            &[],
            &[StreamViseme { offset_samples: 0, phoneme_id: 1, amp: 0.5 }],
        ));
        // Reject future epoch.
        assert!(!prod.push_frame(ep + 99, &[0.2; 8], &[]));
        // Reject unsorted visemes.
        assert!(!prod.push_frame(
            ep,
            &[0.1; 16],
            &[
                StreamViseme { offset_samples: 8, phoneme_id: 10, amp: 0.9 },
                StreamViseme { offset_samples: 4, phoneme_id: 11, amp: 0.9 },
            ],
        ));
        assert!(!validate_frame(
            &[0.1; 16],
            &[
                StreamViseme { offset_samples: 8, phoneme_id: 10, amp: 0.9 },
                StreamViseme { offset_samples: 4, phoneme_id: 11, amp: 0.9 },
            ],
        ));
        // Reject zero sample rate.
        assert!(!prod.push_frame_with_rate(ep, 0, &[0.1; 16], &[]));

        let mut pcm = [0.25_f32; VOICE_FRAME_SAMPLES];
        pcm[10] = f32::NAN;
        pcm[11] = 3.0;
        let vis = [
            StreamViseme { offset_samples: 0, phoneme_id: 1, amp: 0.4 },
            StreamViseme { offset_samples: 480, phoneme_id: 10, amp: 0.95 },
        ];
        assert!(prod.push_frame_with_rate(ep, 24_000, &pcm, &vis));
        assert_eq!(cons.available_read(), 1);
        assert!(!prod.is_disconnected());

        let mut out = PoppedVoiceFrame::default();
        assert!(cons.pop_live_frame(&mut out));
        assert_eq!(out.len, VOICE_FRAME_SAMPLES);
        assert_eq!(out.frame_sample_rate(), 24_000);
        assert_eq!(out.samples[0], 0.25);
        assert_eq!(out.samples[10], 0.0, "NaN sanitized to silence");
        assert_eq!(out.samples[11], 1.0, "over-unity clamped");
        assert_eq!(out.viseme_len, 2);
        assert_eq!(out.visemes[0].phoneme_id, 1);
        assert!((out.visemes[1].amp - 0.95).abs() < 1e-4);
        assert!(!cons.pop_live_frame(&mut out));
        drop(cons);
        assert!(prod.is_disconnected());
    }

    #[test]
    fn barge_in_and_ring_full_and_exclusive_pool_producer() {
        let mut pool = VoiceStreamPool::new(2);
        let mut p0 = pool.take_producer(0).expect("first take succeeds");
        assert!(pool.take_producer(0).is_none(), "second take must fail (SPSC)");
        let ep = p0.epoch();
        assert!(p0.push_frame(ep, &[0.8; 160], &[]));
        assert!(p0.push_frame(ep, &[0.7; 160], &[]));
        assert!(!p0.push_frame(ep, &[0.6; 160], &[]), "full ring rejects push");

        let new_ep = pool.barge_in(0).expect("slot 0 exists");
        assert_eq!(new_ep, ep.wrapping_add(1));
        assert!(!p0.push_frame(ep, &[0.6; 160], &[]), "stale epoch rejected");
        let mut stereo = [[0.0; 2]; VOICE_FRAME_SAMPLES];
        // Mixing drains stale frames cleanly with zero leaked audio.
        assert_eq!(pool.mix_into_stereo(&mut stereo, |_, _| {}), 0);
        let vis = [StreamViseme { offset_samples: 0, phoneme_id: 11, amp: 0.9 }];
        assert!(p0.push_frame(new_ep, &[0.5; 160], &vis));
        pool.set_gain_pan(0, 2.0, 1.0);
        assert_eq!(pool.mix_into_stereo(&mut stereo, |_, _| {}), 1);
        assert!(stereo[0][1] > 0.9 && stereo[0][1] <= 1.0);
        assert!(stereo[0][0].abs() < 1e-5, "hard-right pan silences left");
    }

    #[test]
    fn two_thread_spsc_handoff_with_mid_stream_barge_in() {
        let (mut prod, mut cons) = voice_stream_channel(4);
        let ep1 = prod.epoch();
        // Queue 2 frames on epoch 1, barge in before consumer pops them.
        assert!(prod.push_frame(ep1, &[0.9; 128], &[]));
        assert!(prod.push_frame(ep1, &[0.9; 128], &[]));
        let ep2 = cons.barge_in();

        let writer = std::thread::spawn(move || {
            assert!(!prod.push_frame(ep1, &[0.9; 128], &[]));
            let mut sent = 0usize;
            while sent < 32 {
                let vis = [StreamViseme { offset_samples: 0, phoneme_id: (sent % 15) as u8, amp: 0.5 }];
                if prod.push_frame(ep2, &[0.25; 128], &vis) {
                    sent += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        });

        let mut out = PoppedVoiceFrame::default();
        let mut got = 0usize;
        while got < 32 {
            if cons.pop_live_frame(&mut out) {
                assert_eq!(out.epoch, ep2, "no stale epoch-1 frame may leak");
                assert_eq!(out.samples[0], 0.25);
                assert_eq!(out.visemes[0].phoneme_id, (got % 15) as u8);
                got += 1;
            } else {
                std::thread::yield_now();
            }
        }
        writer.join().expect("producer thread clean exit");
    }
}
