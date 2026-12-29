// SPDX-License-Identifier: MPL-2.0
//! Zero-allocation triple-buffered frame upload staging arena (`foreplay-core::frame_upload_arena`).
//!
//! Sub-allocates CPU-side staging slices out of pre-allocated per-frame backing buffers so
//! hundreds of per-frame buffer and texture uploads collapse into a single contiguous GPU copy
//! per frame (`coalesced_flush_ranges`).
//!
//! Designed specifically for Foreplay's steady-state upload path (replacing per-write
//! `StagingBuffer::new` heap allocations across `queue_write_buffer`, `queue_write_texture`,
//! and `pool_write` call sites) with:
//!
//! - Zero `unsafe` code (`#![forbid(unsafe_code)]`) and zero external dependencies beyond `std`.
//! - Safe `&mut [u8]` slice borrowing enforced statically by the borrow checker.
//! - Zero heap allocations in `begin_frame()` and steady-state writes.
//! - Checked power-of-two alignment handling and non-panicking error reporting.
//! - 256-byte row-pitch padding with explicit zero-fill for texture row uploads.

#![forbid(unsafe_code)]

use std::fmt;

/// Default number of in-flight frame backing buffers (triple buffering).
pub const DEFAULT_FRAMES_IN_FLIGHT: usize = 3;

/// Default backing buffer capacity per frame slot (4 MiB).
pub const DEFAULT_FRAME_CAPACITY_BYTES: usize = 4 * 1024 * 1024;

/// Minimum buffer copy alignment required by WebGPU/wgpu (`COPY_BUFFER_ALIGNMENT`).
pub const WGPU_COPY_BUFFER_ALIGNMENT: usize = 4;

/// Minimum uniform buffer dynamic/bind offset alignment required by WebGPU/wgpu.
pub const WGPU_UNIFORM_ALIGNMENT: usize = 256;

/// Required `bytes_per_row` pitch alignment for buffer-to-texture copies in WebGPU/wgpu.
pub const WGPU_TEXTURE_ROW_ALIGNMENT: usize = 256;

/// Typed error returned by fallible [`FrameUploadArena`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    /// Alignment was zero or not a power of two.
    InvalidAlignment {
        /// The rejected alignment value.
        align: usize,
    },
    /// Byte size or aligned offset calculation overflowed `usize` (or `u32` texture metadata).
    Overflow,
    /// Allocation did not fit within the remaining capacity of the active frame slot.
    CapacityExceeded {
        /// Requested unaligned byte length (or padded texture byte length).
        requested: usize,
        /// Unaligned bytes remaining from the current cursor to slot capacity.
        available: usize,
        /// Total capacity of a single frame slot.
        capacity: usize,
    },
    /// Source texture slice was smaller than `row_bytes * rows`.
    InvalidTextureLayout {
        /// Length of the provided source slice in bytes.
        src_len: usize,
        /// Unpadded bytes per row.
        row_bytes: usize,
        /// Number of rows.
        rows: usize,
    },
    /// Arena was constructed with zero frame slots.
    InvalidSlotCount {
        /// The rejected slot count.
        slots: usize,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAlignment { align } => {
                write!(f, "invalid alignment {align}: must be a non-zero power of two")
            }
            Self::Overflow => f.write_str("arena offset or size arithmetic overflowed"),
            Self::CapacityExceeded {
                requested,
                available,
                capacity,
            } => write!(
                f,
                "arena capacity exceeded: requested {requested} B, available {available} B of {capacity} B"
            ),
            Self::InvalidTextureLayout {
                src_len,
                row_bytes,
                rows,
            } => write!(
                f,
                "invalid texture layout: src len {src_len} B < {row_bytes} B/row * {rows} rows"
            ),
            Self::InvalidSlotCount { slots } => {
                write!(f, "invalid frame slot count {slots}: must be at least 1")
            }
        }
    }
}

impl std::error::Error for ArenaError {}

/// Handle describing a sub-allocated byte region inside a frame slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArenaAlloc {
    /// Index of the backing frame slot (`0..frames_in_flight`).
    pub frame_slot: usize,
    /// Byte offset from the start of the frame slot's backing buffer.
    pub offset: u64,
    /// Length of the allocated region in bytes.
    pub len: usize,
}

impl ArenaAlloc {
    /// Returns the exclusive end offset, or `None` on `u64` overflow.
    #[inline]
    #[must_use]
    pub fn end_offset(&self) -> Option<u64> {
        let len_u64 = u64::try_from(self.len).ok()?;
        self.offset.checked_add(len_u64)
    }

    /// Returns `true` when the allocation has zero byte length.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Borrowed mutable slice sub-allocated directly out of the active frame slot.
#[derive(Debug)]
pub struct ArenaSlice<'a> {
    /// Index of the backing frame slot (`0..frames_in_flight`).
    pub frame_slot: usize,
    /// Byte offset from the start of the frame slot's backing buffer.
    pub offset: u64,
    /// Length of the allocated region in bytes (`bytes.len()`).
    pub len: usize,
    /// Exclusive mutable view into the active slot's backing memory.
    pub bytes: &'a mut [u8],
}

impl ArenaSlice<'_> {
    /// Returns the copyable metadata handle for this slice.
    #[inline]
    #[must_use]
    pub const fn as_alloc(&self) -> ArenaAlloc {
        ArenaAlloc {
            frame_slot: self.frame_slot,
            offset: self.offset,
            len: self.len,
        }
    }
}

/// Metadata returned by [`FrameUploadArena::write_padded_texture_rows`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PaddedTextureAlloc {
    /// Backing arena allocation covering all padded rows.
    pub alloc: ArenaAlloc,
    /// Row pitch aligned up to [`WGPU_TEXTURE_ROW_ALIGNMENT`] (256 bytes).
    pub bytes_per_row: u32,
    /// Number of image rows copied into the allocation.
    pub rows_per_image: u32,
    /// Original unpadded row width in bytes.
    pub unpadded_bytes_per_row: u32,
}

/// Diagnostic snapshot of per-frame and cumulative arena usage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaFrameStats {
    /// Currently active frame slot index.
    pub active_frame_slot: usize,
    /// Number of pre-allocated frame slots.
    pub frames_in_flight: usize,
    /// Backing buffer capacity per slot in bytes.
    pub frame_capacity_bytes: usize,
    /// Contiguous byte span written in the active frame (`0..bytes_written_this_frame`).
    pub bytes_written_this_frame: usize,
    /// Sum of requested payload byte lengths written in the active frame (excluding alignment gaps).
    pub payload_bytes_this_frame: usize,
    /// Number of sub-allocations performed in the active frame.
    pub alloc_count_this_frame: usize,
    /// Maximum contiguous `bytes_written_this_frame` observed across all frames.
    pub high_water_bytes: usize,
    /// Number of allocations rejected due to insufficient slot capacity.
    pub overflow_fallbacks: u64,
    /// Total number of [`FrameUploadArena::begin_frame`] rotations completed.
    pub total_frames: u64,
    /// Total payload bytes written across all frames.
    pub total_bytes_written: u64,
    /// Total successful sub-allocations across all frames.
    pub total_allocs: u64,
}

/// Plain-data values that can be serialized into arena bytes in little-endian layout
/// with zero `unsafe` code and zero external dependencies.
pub trait ArenaPod: Sized {
    /// Serialized byte length of one element.
    const BYTE_SIZE: usize;

    /// Default alignment requirement (must be a non-zero power of two).
    const ALIGN: usize = WGPU_COPY_BUFFER_ALIGNMENT;

    /// Encodes `self` in little-endian layout into `dst[..Self::BYTE_SIZE]`.
    fn write_le_bytes(&self, dst: &mut [u8]);
}

macro_rules! impl_arena_pod_scalar {
    ($($ty:ty => $align:expr),* $(,)?) => {
        $(
            impl ArenaPod for $ty {
                const BYTE_SIZE: usize = std::mem::size_of::<$ty>();
                const ALIGN: usize = $align;

                #[inline]
                fn write_le_bytes(&self, dst: &mut [u8]) {
                    let encoded = self.to_le_bytes();
                    dst[..Self::BYTE_SIZE].copy_from_slice(&encoded);
                }
            }
        )*
    };
}

impl_arena_pod_scalar!(
    u8 => WGPU_COPY_BUFFER_ALIGNMENT,
    i8 => WGPU_COPY_BUFFER_ALIGNMENT,
    u16 => WGPU_COPY_BUFFER_ALIGNMENT,
    i16 => WGPU_COPY_BUFFER_ALIGNMENT,
    u32 => WGPU_COPY_BUFFER_ALIGNMENT,
    i32 => WGPU_COPY_BUFFER_ALIGNMENT,
    u64 => 8,
    i64 => 8,
    f32 => WGPU_COPY_BUFFER_ALIGNMENT,
    f64 => 8,
);

impl<const N: usize> ArenaPod for [u8; N] {
    const BYTE_SIZE: usize = N;
    const ALIGN: usize = WGPU_COPY_BUFFER_ALIGNMENT;

    #[inline]
    fn write_le_bytes(&self, dst: &mut [u8]) {
        dst[..N].copy_from_slice(self);
    }
}

macro_rules! impl_arena_pod_array {
    ($elem:ty, $len:expr, $align:expr) => {
        impl ArenaPod for [$elem; $len] {
            const BYTE_SIZE: usize = std::mem::size_of::<$elem>() * $len;
            const ALIGN: usize = $align;

            #[inline]
            fn write_le_bytes(&self, dst: &mut [u8]) {
                let stride = std::mem::size_of::<$elem>();
                for (i, v) in self.iter().enumerate() {
                    let start = i * stride;
                    dst[start..start + stride].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    };
}

impl_arena_pod_array!(u32, 2, 8);
impl_arena_pod_array!(u32, 3, 16);
impl_arena_pod_array!(u32, 4, 16);
impl_arena_pod_array!(f32, 2, 8);
impl_arena_pod_array!(f32, 3, 16);
impl_arena_pod_array!(f32, 4, 16);
impl_arena_pod_array!(f32, 16, 16);

impl ArenaPod for [[f32; 4]; 4] {
    const BYTE_SIZE: usize = 64;
    const ALIGN: usize = 16;

    #[inline]
    fn write_le_bytes(&self, dst: &mut [u8]) {
        for (col_idx, col) in self.iter().enumerate() {
            col.write_le_bytes(&mut dst[col_idx * 16..(col_idx + 1) * 16]);
        }
    }
}

/// Rounds `value` up to the next multiple of `align`.
///
/// Returns `None` if `align == 0`, `align` is not a power of two, or rounding overflows `usize`.
#[inline]
#[must_use]
pub const fn align_up(value: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Rounds an unpadded texture row byte width up to [`WGPU_TEXTURE_ROW_ALIGNMENT`] (256 bytes).
#[inline]
#[must_use]
pub const fn padded_texture_row_bytes(row_bytes: usize) -> Option<usize> {
    align_up(row_bytes, WGPU_TEXTURE_ROW_ALIGNMENT)
}

/// Pre-allocated multi-buffered linear staging arena for coalesced GPU uploads.
///
/// Steady-state frame flow:
/// 1. Call [`Self::begin_frame`] to rotate to the next slot and reset the cursor (zero alloc).
/// 2. Sub-allocate writes with [`Self::alloc_slice`], [`Self::write_bytes`],
///    [`Self::write_pod`], or [`Self::write_padded_texture_rows`].
/// 3. Issue a single GPU upload using [`Self::coalesced_flush_ranges`] and
///    [`Self::active_flush_slice`].
#[derive(Debug)]
pub struct FrameUploadArena {
    slots: Vec<Vec<u8>>,
    capacity_per_frame: usize,
    active_frame_slot: usize,
    cursor: usize,
    bytes_written_this_frame: usize,
    payload_bytes_this_frame: usize,
    alloc_count_this_frame: usize,
    high_water_bytes: usize,
    overflow_fallbacks: u64,
    total_frames: u64,
    total_bytes_written: u64,
    total_allocs: u64,
}

impl Default for FrameUploadArena {
    fn default() -> Self {
        Self::new(DEFAULT_FRAME_CAPACITY_BYTES)
    }
}

impl FrameUploadArena {
    /// Creates a triple-buffered arena (`DEFAULT_FRAMES_IN_FLIGHT = 3`) with `capacity_per_frame`
    /// bytes pre-allocated for each frame slot.
    #[must_use]
    pub fn new(capacity_per_frame: usize) -> Self {
        Self::with_slots_unchecked(capacity_per_frame, DEFAULT_FRAMES_IN_FLIGHT)
    }

    /// Creates an arena with an explicit number of in-flight frame slots.
    ///
    /// Returns [`ArenaError::InvalidSlotCount`] if `frames_in_flight == 0`.
    pub fn with_slots(
        capacity_per_frame: usize,
        frames_in_flight: usize,
    ) -> Result<Self, ArenaError> {
        if frames_in_flight == 0 {
            return Err(ArenaError::InvalidSlotCount {
                slots: frames_in_flight,
            });
        }
        Ok(Self::with_slots_unchecked(
            capacity_per_frame,
            frames_in_flight,
        ))
    }

    fn with_slots_unchecked(capacity_per_frame: usize, frames_in_flight: usize) -> Self {
        let mut slots = Vec::with_capacity(frames_in_flight);
        for _ in 0..frames_in_flight {
            slots.push(vec![0u8; capacity_per_frame]);
        }
        Self {
            slots,
            capacity_per_frame,
            active_frame_slot: 0,
            cursor: 0,
            bytes_written_this_frame: 0,
            payload_bytes_this_frame: 0,
            alloc_count_this_frame: 0,
            high_water_bytes: 0,
            overflow_fallbacks: 0,
            total_frames: 0,
            total_bytes_written: 0,
            total_allocs: 0,
        }
    }

    /// Rotates to the next frame slot `(slot + 1) % slots` and resets per-frame cursors to `0`.
    ///
    /// Performs zero heap allocations and preserves prior slots' contents until wrapped.
    pub fn begin_frame(&mut self) -> usize {
        self.active_frame_slot = (self.active_frame_slot + 1) % self.slots.len();
        self.cursor = 0;
        self.bytes_written_this_frame = 0;
        self.payload_bytes_this_frame = 0;
        self.alloc_count_this_frame = 0;
        self.total_frames = self.total_frames.saturating_add(1);
        self.active_frame_slot
    }

    /// Sub-allocates a mutable slice of `len` bytes aligned to `align` in the active frame slot.
    ///
    /// Never panics on invalid alignment, integer overflow, or oversized requests.
    pub fn alloc_slice(&mut self, len: usize, align: usize) -> Result<ArenaSlice<'_>, ArenaError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(ArenaError::InvalidAlignment { align });
        }
        if len == 0 {
            self.alloc_count_this_frame = self.alloc_count_this_frame.saturating_add(1);
            self.total_allocs = self.total_allocs.saturating_add(1);
            let frame_slot = self.active_frame_slot;
            let offset = align_up(self.cursor, align)
                .filter(|&o| o <= self.capacity_per_frame)
                .unwrap_or(self.cursor);
            return Ok(ArenaSlice {
                frame_slot,
                offset: offset as u64,
                len: 0,
                bytes: &mut self.slots[frame_slot][offset..offset],
            });
        }
        let aligned_start = align_up(self.cursor, align).ok_or(ArenaError::Overflow)?;
        let end = aligned_start.checked_add(len).ok_or(ArenaError::Overflow)?;
        // Pad the coalesced upload tail to COPY_BUFFER_ALIGNMENT (4 B) so
        // `coalesced_flush_ranges()` / `active_flush_slice()` are always valid GPU copy sizes.
        let flush_end =
            align_up(end, WGPU_COPY_BUFFER_ALIGNMENT).ok_or(ArenaError::Overflow)?;
        if flush_end > self.capacity_per_frame {
            self.overflow_fallbacks = self.overflow_fallbacks.saturating_add(1);
            return Err(ArenaError::CapacityExceeded {
                requested: flush_end.saturating_sub(self.cursor),
                available: self.capacity_per_frame.saturating_sub(self.cursor),
                capacity: self.capacity_per_frame,
            });
        }

        let frame_slot = self.active_frame_slot;
        if flush_end > end {
            self.slots[frame_slot][end..flush_end].fill(0);
        }
        self.cursor = end;
        self.bytes_written_this_frame = flush_end;
        self.payload_bytes_this_frame = self.payload_bytes_this_frame.saturating_add(len);
        if self.bytes_written_this_frame > self.high_water_bytes {
            self.high_water_bytes = self.bytes_written_this_frame;
        }
        self.total_bytes_written = self.total_bytes_written.saturating_add(len as u64);
        self.alloc_count_this_frame = self.alloc_count_this_frame.saturating_add(1);
        self.total_allocs = self.total_allocs.saturating_add(1);

        let bytes = &mut self.slots[frame_slot][aligned_start..end];
        Ok(ArenaSlice {
            frame_slot,
            offset: aligned_start as u64,
            len,
            bytes,
        })
    }

    /// Copies `bytes` into the active frame slot aligned to `align`.
    ///
    /// Returns `None` on invalid alignment, overflow, or capacity exhaustion (in which case
    /// callers should fall back to a dedicated upload path; capacity exhaustion increments
    /// `overflow_fallbacks`).
    #[inline]
    #[must_use]
    pub fn write_bytes(&mut self, bytes: &[u8], align: usize) -> Option<ArenaAlloc> {
        self.try_write_bytes(bytes, align).ok()
    }

    /// Fallible variant of [`Self::write_bytes`] returning a typed [`ArenaError`].
    pub fn try_write_bytes(&mut self, bytes: &[u8], align: usize) -> Result<ArenaAlloc, ArenaError> {
        let slice = self.alloc_slice(bytes.len(), align)?;
        slice.bytes.copy_from_slice(bytes);
        Ok(slice.as_alloc())
    }

    /// Writes a plain-data value implementing [`ArenaPod`] using its default alignment.
    #[inline]
    #[must_use]
    pub fn write_pod<T: ArenaPod>(&mut self, value: &T) -> Option<ArenaAlloc> {
        self.try_write_pod(value, T::ALIGN).ok()
    }

    /// Writes a plain-data value implementing [`ArenaPod`] with an explicit alignment
    /// (for example [`WGPU_UNIFORM_ALIGNMENT`] for uniform buffers).
    pub fn try_write_pod<T: ArenaPod>(
        &mut self,
        value: &T,
        align: usize,
    ) -> Result<ArenaAlloc, ArenaError> {
        let slice = self.alloc_slice(T::BYTE_SIZE, align)?;
        value.write_le_bytes(slice.bytes);
        Ok(slice.as_alloc())
    }

    /// Copies raw tightly-packed texture rows into the active frame slot with each row padded
    /// up to [`WGPU_TEXTURE_ROW_ALIGNMENT`] (256 bytes) and trailing padding bytes explicitly zeroed.
    ///
    /// The returned start offset is aligned to [`WGPU_TEXTURE_ROW_ALIGNMENT`] so it satisfies
    /// buffer-to-texture copy requirements across standard texel formats.
    pub fn write_padded_texture_rows(
        &mut self,
        src: &[u8],
        row_bytes: usize,
        rows: usize,
    ) -> Result<PaddedTextureAlloc, ArenaError> {
        let required_src = row_bytes.checked_mul(rows).ok_or(ArenaError::Overflow)?;
        if (row_bytes == 0 && rows > 0) || src.len() < required_src {
            return Err(ArenaError::InvalidTextureLayout {
                src_len: src.len(),
                row_bytes,
                rows,
            });
        }

        let padded_row_bytes = padded_texture_row_bytes(row_bytes).ok_or(ArenaError::Overflow)?;
        let unpadded_bytes_per_row = u32::try_from(row_bytes).map_err(|_| ArenaError::Overflow)?;
        let bytes_per_row = u32::try_from(padded_row_bytes).map_err(|_| ArenaError::Overflow)?;
        let rows_per_image = u32::try_from(rows).map_err(|_| ArenaError::Overflow)?;
        let total_padded = padded_row_bytes
            .checked_mul(rows)
            .ok_or(ArenaError::Overflow)?;

        let slice = self.alloc_slice(total_padded, WGPU_TEXTURE_ROW_ALIGNMENT)?;
        if rows > 0 {
            if padded_row_bytes == row_bytes {
                slice.bytes.copy_from_slice(&src[..required_src]);
            } else {
                for r in 0..rows {
                    let src_start = r * row_bytes;
                    let dst_start = r * padded_row_bytes;
                    slice.bytes[dst_start..dst_start + row_bytes]
                        .copy_from_slice(&src[src_start..src_start + row_bytes]);
                    slice.bytes[dst_start + row_bytes..dst_start + padded_row_bytes].fill(0);
                }
            }
        }

        Ok(PaddedTextureAlloc {
            alloc: slice.as_alloc(),
            bytes_per_row,
            rows_per_image,
            unpadded_bytes_per_row,
        })
    }

    /// Returns the single contiguous flush span `(frame_slot, start_offset, byte_len)` covering
    /// every allocation written in the current frame so 100+ writes collapse into 1 GPU upload.
    #[inline]
    #[must_use]
    pub const fn coalesced_flush_ranges(&self) -> (usize, u64, usize) {
        (self.active_frame_slot, 0, self.bytes_written_this_frame)
    }

    /// Returns the contiguous slice of bytes written in the active frame for direct upload.
    #[inline]
    #[must_use]
    pub fn active_flush_slice(&self) -> &[u8] {
        &self.slots[self.active_frame_slot][..self.bytes_written_this_frame]
    }

    /// Returns a read-only view of a specific frame slot's backing buffer, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn slot_bytes(&self, slot: usize) -> Option<&[u8]> {
        self.slots.get(slot).map(Vec::as_slice)
    }

    /// Returns the active frame slot index (`0..frames_in_flight`).
    #[inline]
    #[must_use]
    pub const fn active_frame_slot(&self) -> usize {
        self.active_frame_slot
    }

    /// Returns the number of pre-allocated frame slots.
    #[inline]
    #[must_use]
    pub fn frames_in_flight(&self) -> usize {
        self.slots.len()
    }

    /// Returns the backing buffer capacity of each frame slot in bytes.
    #[inline]
    #[must_use]
    pub const fn capacity_per_frame(&self) -> usize {
        self.capacity_per_frame
    }

    /// Returns the unaligned bytes remaining in the active frame slot.
    #[inline]
    #[must_use]
    pub const fn remaining_bytes(&self) -> usize {
        self.capacity_per_frame.saturating_sub(self.cursor)
    }

    /// Returns the contiguous byte span written in the active frame (including alignment padding).
    #[inline]
    #[must_use]
    pub const fn bytes_written_this_frame(&self) -> usize {
        self.bytes_written_this_frame
    }

    /// Returns the sum of payload byte lengths written in the active frame (excluding alignment padding).
    #[inline]
    #[must_use]
    pub const fn payload_bytes_this_frame(&self) -> usize {
        self.payload_bytes_this_frame
    }

    /// Returns the number of sub-allocations completed in the active frame.
    #[inline]
    #[must_use]
    pub const fn alloc_count_this_frame(&self) -> usize {
        self.alloc_count_this_frame
    }

    /// Returns the maximum contiguous per-frame byte span observed across all frames.
    #[inline]
    #[must_use]
    pub const fn high_water_bytes(&self) -> usize {
        self.high_water_bytes
    }

    /// Returns the total number of allocations rejected because slot capacity was exceeded.
    #[inline]
    #[must_use]
    pub const fn overflow_fallbacks(&self) -> u64 {
        self.overflow_fallbacks
    }

    /// Returns a snapshot of current per-frame and cumulative statistics.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> ArenaFrameStats {
        ArenaFrameStats {
            active_frame_slot: self.active_frame_slot,
            frames_in_flight: self.slots.len(),
            frame_capacity_bytes: self.capacity_per_frame,
            bytes_written_this_frame: self.bytes_written_this_frame,
            payload_bytes_this_frame: self.payload_bytes_this_frame,
            alloc_count_this_frame: self.alloc_count_this_frame,
            high_water_bytes: self.high_water_bytes,
            overflow_fallbacks: self.overflow_fallbacks,
            total_frames: self.total_frames,
            total_bytes_written: self.total_bytes_written,
            total_allocs: self.total_allocs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn alignment_invariants_and_error_guards() {
        assert_eq!(FrameUploadArena::with_slots(1024, 0).unwrap_err(), ArenaError::InvalidSlotCount { slots: 0 });
        assert_eq!(align_up(0, 0), None);
        assert_eq!(align_up(1, 3), None);
        assert_eq!(align_up(usize::MAX, 256), None);
        assert_eq!(align_up(1, WGPU_COPY_BUFFER_ALIGNMENT), Some(4));
        assert_eq!(align_up(17, 16), Some(32));
        assert_eq!(align_up(1, WGPU_UNIFORM_ALIGNMENT), Some(256));

        let mut arena = FrameUploadArena::new(1024);

        // Invalid alignments rejected cleanly without modifying cursor or overflow counter.
        for bad_align in [0, 3, 6, 12, 100, 255] {
            assert_eq!(
                arena.try_write_bytes(&[1, 2, 3], bad_align),
                Err(ArenaError::InvalidAlignment { align: bad_align })
            );
            assert_eq!(arena.write_bytes(&[1, 2, 3], bad_align), None);
        }
        assert_eq!(arena.bytes_written_this_frame(), 0);
        assert_eq!(arena.overflow_fallbacks(), 0);

        // Valid alignments 4, 16, 256.
        let a4 = arena.try_write_bytes(&[0xAA; 3], WGPU_COPY_BUFFER_ALIGNMENT).unwrap();
        assert_eq!(a4.offset, 0);
        assert_eq!(a4.len, 3);

        // Zero-size write still validates alignment and does not disturb written bytes.
        assert_eq!(
            arena.try_write_bytes(&[], 3),
            Err(ArenaError::InvalidAlignment { align: 3 })
        );
        let z = arena.try_write_bytes(&[], 16).unwrap();
        assert_eq!(z.offset % 16, 0);
        assert!(z.is_empty());
        assert_eq!(arena.payload_bytes_this_frame(), 3);
        assert_eq!(arena.bytes_written_this_frame(), 4);
        assert_eq!(arena.coalesced_flush_ranges(), (0, 0, 4));

        let a16 = arena.try_write_bytes(&[0xBB; 5], 16).unwrap();
        assert_eq!(a16.offset, 16);
        assert_eq!(a16.end_offset(), Some(21));

        let a256 = arena.try_write_bytes(&[0xCC; 32], WGPU_UNIFORM_ALIGNMENT).unwrap();
        assert_eq!(a256.offset, 256);
        assert_eq!(a256.end_offset(), Some(288));

        // Oversized allocation rejected without panic; bumps overflow_fallbacks only.
        let before_bytes = arena.bytes_written_this_frame();
        let err = arena.try_write_bytes(&[0xDD; 2048], WGPU_COPY_BUFFER_ALIGNMENT).unwrap_err();
        assert_eq!(
            err,
            ArenaError::CapacityExceeded {
                requested: 2048,
                available: 1024 - 288,
                capacity: 1024,
            }
        );
        assert_eq!(arena.overflow_fallbacks(), 1);
        assert_eq!(arena.bytes_written_this_frame(), before_bytes);

        // Arithmetic overflow check when requesting `usize::MAX` bytes.
        let overflow_err = arena.alloc_slice(usize::MAX, 4).unwrap_err();
        assert_eq!(overflow_err, ArenaError::Overflow);
    }

    #[test]
    fn triple_buffer_rotation_isolates_prior_slots() {
        let mut arena = FrameUploadArena::new(512);
        assert_eq!(arena.frames_in_flight(), DEFAULT_FRAMES_IN_FLIGHT);
        assert_eq!(arena.active_frame_slot(), 0);

        let p0 = [0x11u8; 64];
        let p1 = [0x22u8; 96];
        let p2 = [0x33u8; 128];

        let a0 = arena.write_bytes(&p0, 4).unwrap();
        assert_eq!(a0.frame_slot, 0);
        assert_eq!(arena.high_water_bytes(), 64);

        assert_eq!(arena.begin_frame(), 1);
        assert_eq!(arena.bytes_written_this_frame(), 0);
        assert_eq!(arena.alloc_count_this_frame(), 0);
        let a1 = arena.write_bytes(&p1, 16).unwrap();
        assert_eq!(a1.frame_slot, 1);
        assert_eq!(arena.high_water_bytes(), 96);

        assert_eq!(arena.begin_frame(), 2);
        let a2 = arena.write_bytes(&p2, 256).unwrap();
        assert_eq!(a2.frame_slot, 2);
        assert_eq!(arena.high_water_bytes(), 128);

        // Prior slots must remain untouched before wrap-around.
        assert_eq!(&arena.slot_bytes(0).unwrap()[..p0.len()], &p0);
        assert_eq!(&arena.slot_bytes(1).unwrap()[..p1.len()], &p1);
        assert_eq!(&arena.slot_bytes(2).unwrap()[..p2.len()], &p2);
        assert_eq!(arena.slot_bytes(3), None);

        // Wrap back to slot 0 and overwrite without disturbing slots 1 and 2.
        assert_eq!(arena.begin_frame(), 0);
        let p0_next = [0x44u8; 32];
        let a0_next = arena.write_bytes(&p0_next, 4).unwrap();
        assert_eq!(a0_next.frame_slot, 0);
        assert_eq!(&arena.slot_bytes(0).unwrap()[..p0_next.len()], &p0_next);
        assert_eq!(&arena.slot_bytes(1).unwrap()[..p1.len()], &p1);
        assert_eq!(&arena.slot_bytes(2).unwrap()[..p2.len()], &p2);

        let stats = arena.stats();
        assert_eq!(stats.total_frames, 3);
        assert_eq!(stats.total_allocs, 4);
        assert_eq!(stats.high_water_bytes, 128);
        assert_eq!(stats.total_bytes_written, (64 + 96 + 128 + 32) as u64);
    }

    #[test]
    fn coalesced_flush_pads_and_zeroes_trailing_bytes() {
        let mut arena = FrameUploadArena::new(16);
        // Poison slot 0 so stale bytes would show up if trailing pad were uninitialized.
        let _ = arena.write_bytes(&[0xFFu8; 16], 1).unwrap();
        assert_eq!(arena.begin_frame(), 1);
        assert_eq!(arena.begin_frame(), 2);
        assert_eq!(arena.begin_frame(), 0);

        let a = arena.write_pod(&7_u8).unwrap();
        assert_eq!(a.frame_slot, 0);
        assert_eq!(a.offset, 0);
        assert_eq!(a.len, 1);
        assert_eq!(arena.payload_bytes_this_frame(), 1);
        assert_eq!(arena.coalesced_flush_ranges(), (0, 0, 4));
        assert_eq!(arena.active_flush_slice(), &[7, 0, 0, 0]);

        // Subsequent 1-byte write at align 1 stays tightly packed before the shared padded tail.
        let b = arena.write_bytes(&[9_u8], 1).unwrap();
        assert_eq!(b.offset, 1);
        assert_eq!(b.len, 1);
        assert_eq!(arena.payload_bytes_this_frame(), 2);
        assert_eq!(arena.coalesced_flush_ranges(), (0, 0, 4));
        assert_eq!(arena.active_flush_slice(), &[7, 9, 0, 0]);

        // Scalar POD writes align start to 4 B and still pad the trailing end to 4 B.
        let c = arena.write_pod(&11_u8).unwrap();
        assert_eq!(c.offset, 4);
        assert_eq!(c.len, 1);
        assert_eq!(arena.payload_bytes_this_frame(), 3);
        assert_eq!(arena.coalesced_flush_ranges(), (0, 0, 8));
        assert_eq!(arena.active_flush_slice(), &[7, 9, 0, 0, 11, 0, 0, 0]);

        // Reject writes whose aligned flush tail would exceed slot capacity.
        let mut tight = FrameUploadArena::new(5);
        assert_eq!(
            tight.try_write_bytes(&[1u8; 5], 1),
            Err(ArenaError::CapacityExceeded {
                requested: 8,
                available: 5,
                capacity: 5,
            })
        );
        assert_eq!(tight.bytes_written_this_frame(), 0);
        assert_eq!(tight.overflow_fallbacks(), 1);
    }

    #[test]
    fn write_padded_texture_rows_aligns_pitch_and_zeroes_padding() {
        let mut arena = FrameUploadArena::with_slots(4096, 2).unwrap();

        // Pollute slot 0 with non-zero bytes first, then wrap back to slot 0.
        let _ = arena.write_bytes(&[0xFFu8; 1500], 4).unwrap();
        assert_eq!(arena.begin_frame(), 1);
        assert_eq!(arena.begin_frame(), 0);

        // Unaligned prefix ensures texture allocation also aligns its start offset to 256 B.
        let _ = arena.write_bytes(&[0x7Au8; 13], 4).unwrap();

        let row_bytes = 100;
        let rows = 4;
        let mut src = Vec::with_capacity(row_bytes * rows);
        for r in 0..rows {
            for c in 0..row_bytes {
                src.push(((r * 37 + c) & 0xFF) as u8);
            }
        }

        let tex = arena.write_padded_texture_rows(&src, row_bytes, rows).unwrap();
        assert_eq!(tex.alloc.offset, WGPU_TEXTURE_ROW_ALIGNMENT as u64);
        assert_eq!(tex.unpadded_bytes_per_row, 100);
        assert_eq!(tex.bytes_per_row, 256);
        assert_eq!(tex.rows_per_image, 4);
        assert_eq!(tex.alloc.len, 256 * 4);

        let base = tex.alloc.offset as usize;
        let slot0 = arena.slot_bytes(0).unwrap();
        for r in 0..rows {
            let dst_row = base + r * 256;
            assert_eq!(&slot0[dst_row..dst_row + row_bytes], &src[r * row_bytes..(r + 1) * row_bytes]);
            assert!(
                slot0[dst_row + row_bytes..dst_row + 256].iter().all(|&b| b == 0),
                "padding bytes for row {r} were not zeroed"
            );
        }

        // Fast path: row width already aligned to 256 B.
        let exact_src = vec![0x5Au8; 512 * 2];
        let exact = arena.write_padded_texture_rows(&exact_src, 512, 2).unwrap();
        assert_eq!(exact.bytes_per_row, 512);
        assert_eq!(exact.alloc.len, 1024);

        // Zero rows allowed without panic.
        let empty = arena.write_padded_texture_rows(&[], 100, 0).unwrap();
        assert!(empty.alloc.is_empty());
        assert_eq!(empty.bytes_per_row, 256);

        // Error guards: short source and arithmetic overflow.
        assert_eq!(
            arena.write_padded_texture_rows(&[0u8; 50], 100, 1),
            Err(ArenaError::InvalidTextureLayout {
                src_len: 50,
                row_bytes: 100,
                rows: 1,
            })
        );
        assert_eq!(
            arena.write_padded_texture_rows(&[], usize::MAX, 2),
            Err(ArenaError::Overflow)
        );
    }

    #[test]
    fn coalesced_flush_ranges_collapses_many_writes() {
        let mut arena = FrameUploadArena::new(32 * 1024);
        let mut expected_spans: Vec<(ArenaAlloc, Vec<u8>)> = Vec::with_capacity(50);

        for i in 0..50usize {
            let align = match i % 3 {
                0 => WGPU_COPY_BUFFER_ALIGNMENT,
                1 => 16,
                _ => WGPU_UNIFORM_ALIGNMENT,
            };
            let len = 8 + (i * 7) % 64;
            let data: Vec<u8> = (0..len).map(|j| ((i * 13 + j) & 0xFF) as u8).collect();
            let alloc = arena.write_bytes(&data, align).unwrap();
            assert_eq!(alloc.offset as usize % align, 0);
            expected_spans.push((alloc, data));
        }

        // Also validate typed POD writes inside the same coalesced batch.
        let scalar_alloc = arena.write_pod(&0xDEAD_BEEFu32).unwrap();
        let mat_value = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [4.0, 5.0, 6.0, 1.0],
        ];
        let mat_alloc = arena.try_write_pod(&mat_value, WGPU_UNIFORM_ALIGNMENT).unwrap();
        assert_eq!(mat_alloc.offset as usize % WGPU_UNIFORM_ALIGNMENT, 0);

        let (slot, start, flush_len) = arena.coalesced_flush_ranges();
        assert_eq!(slot, arena.active_frame_slot());
        assert_eq!(start, 0);
        assert_eq!(flush_len, arena.bytes_written_this_frame());
        assert_eq!(arena.alloc_count_this_frame(), 52);
        assert!(arena.payload_bytes_this_frame() <= flush_len);

        let flush = arena.active_flush_slice();
        assert_eq!(flush.len(), flush_len);
        for (alloc, data) in &expected_spans {
            let s = alloc.offset as usize;
            assert_eq!(&flush[s..s + alloc.len], data.as_slice());
        }
        let ss = scalar_alloc.offset as usize;
        assert_eq!(&flush[ss..ss + 4], &0xDEAD_BEEFu32.to_le_bytes());
        let ms = mat_alloc.offset as usize;
        assert_eq!(&flush[ms..ms + 4], &1.0f32.to_le_bytes());
        assert_eq!(&flush[ms + 48..ms + 52], &4.0f32.to_le_bytes());
        assert_eq!(&flush[ms + 60..ms + 64], &1.0f32.to_le_bytes());
    }

    #[test]
    fn bench_arena_vs_per_write_vec_alloc() {
        const WRITES_PER_FRAME: usize = 515;
        const WRITE_SIZE: usize = 128;
        const FRAMES: usize = 500;

        let payload = [0xA5u8; WRITE_SIZE];
        let mut arena = FrameUploadArena::new(WRITES_PER_FRAME * WRITE_SIZE * 2);
        let mut arena_ns = Vec::with_capacity(FRAMES);
        let mut vec_ns = Vec::with_capacity(FRAMES);

        for _ in 0..FRAMES {
            let t0 = Instant::now();
            arena.begin_frame();
            for _ in 0..WRITES_PER_FRAME {
                let alloc = arena.write_bytes(black_box(&payload), WGPU_COPY_BUFFER_ALIGNMENT);
                black_box(alloc);
            }
            let flush = arena.coalesced_flush_ranges();
            black_box(flush);
            arena_ns.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut batch_bytes = 0usize;
            for _ in 0..WRITES_PER_FRAME {
                let mut v = Vec::with_capacity(WRITE_SIZE);
                v.extend_from_slice(black_box(&payload));
                batch_bytes = batch_bytes.wrapping_add(v.len());
                black_box(v);
            }
            black_box(batch_bytes);
            vec_ns.push(t1.elapsed().as_nanos());
        }

        assert_eq!(arena.alloc_count_this_frame(), WRITES_PER_FRAME);
        assert_eq!(arena.bytes_written_this_frame(), WRITES_PER_FRAME * WRITE_SIZE);
        assert_eq!(arena.overflow_fallbacks(), 0);

        arena_ns.sort_unstable();
        vec_ns.sort_unstable();

        let p50_idx = FRAMES / 2;
        let p99_idx = (FRAMES * 99) / 100;
        let a_min = arena_ns[0];
        let a_p50 = arena_ns[p50_idx];
        let a_p99 = arena_ns[p99_idx];
        let v_min = vec_ns[0];
        let v_p50 = vec_ns[p50_idx];
        let v_p99 = vec_ns[p99_idx];

        let speedup_p50 = v_p50 as f64 / a_p50.max(1) as f64;
        let speedup_p99 = v_p99 as f64 / a_p99.max(1) as f64;

        println!(
            "bench_arena_vs_per_write_vec_alloc ({WRITES_PER_FRAME} writes x {WRITE_SIZE} B x {FRAMES} frames): \
             arena min={a_min}ns p50={a_p50}ns p99={a_p99}ns | \
             vec min={v_min}ns p50={v_p50}ns p99={v_p99}ns | \
             speedup p50={speedup_p50:.2}x p99={speedup_p99:.2}x"
        );
    }
}
