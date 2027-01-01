// SPDX-License-Identifier: MPL-2.0
//! Minimal, non-blocking SSD-to-VRAM geometry demand-fault contract
//! (`foreplay-render::rays_house::geometry_fault_loader`).

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

use thiserror::Error;

use super::scene_contract::MeshId;

/// Non-blocking async SSD-to-VRAM geometry load request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FaultLoadRequest {
    pub region_id: u64,
    pub storage_offset: u64,
    pub byte_len: u64,
    pub epoch: u32,
    pub priority: u32,
}

/// Terminal outcome of an async SSD-to-VRAM geometry transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaultLoadOutcome {
    Completed { bytes_loaded: u64 },
    Failed { error_code: u32 },
}

/// Completion event produced by [`GeometryFaultLoader::poll_completions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FaultLoadCompletion {
    pub handle: u64,
    pub region_id: u64,
    pub epoch: u32,
    pub outcome: FaultLoadOutcome,
}

/// Immediate non-blocking error returned by [`GeometryFaultLoader::submit`].
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum FaultLoadSubmitError {
    #[error("geometry fault loader queue is saturated (backpressure)")]
    QueueFull,
    #[error("geometry fault loader rejected request (code {code})")]
    Rejected { code: u32 },
}

/// Per-frame telemetry returned by [`DemandFaultQueue::pump_into_loader`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultLoadPumpReport {
    pub submitted: usize,
    pub deduplicated: usize,
    pub completed: usize,
    pub failed: usize,
    pub backpressured: usize,
}

/// Sentinel error code recorded when a loader backend is not bound on the current host.
pub const FAULT_ERR_BACKEND_UNSUPPORTED: u32 = 0xDEAD_0003;

/// Storage transport class backing a [`GeometryFaultLoader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaultStorageBackendKind {
    /// Host OS SSD / mmap / `io_uring` / DirectStorage / Metal IO transport.
    NativeSsdMmap,
    /// SexOS Syscall-90 host-direct-storage DMA ring transport.
    SexOsSyscall90Direct,
    /// Deterministic in-memory transport for tests and offline replay.
    InMemoryDeterministic,
}

/// Static capability descriptor reported by a storage pager backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultStorageCapabilities {
    pub backend: FaultStorageBackendKind,
    pub max_queue_depth: usize,
    pub max_transfer_bytes: u64,
    pub alignment_bytes: u32,
    pub supports_zero_copy_vram_dma: bool,
}

/// Typed validation and transport error for [`NativeSsdMmapPager`] and [`SexOsSyscall90Pager`].
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum FaultStorageContractError {
    #[error("storage backend {backend:?} is unavailable: {reason}")]
    UnsupportedBackend {
        backend: FaultStorageBackendKind,
        reason: &'static str,
    },
    #[error("fault request offset {offset} is not aligned to {alignment} bytes")]
    UnalignedOffset { offset: u64, alignment: u32 },
    #[error("fault request byte_len {byte_len} exceeds backend max {max_bytes}")]
    TransferTooLarge { byte_len: u64, max_bytes: u64 },
    #[error("fault request byte_len must be > 0")]
    ZeroByteTransfer,
    #[error(transparent)]
    Submit(#[from] FaultLoadSubmitError),
}

/// Validate `request` against `caps` (non-zero length, transfer cap, and offset alignment).
pub fn validate_fault_request_against_caps(
    request: FaultLoadRequest,
    caps: FaultStorageCapabilities,
) -> Result<(), FaultStorageContractError> {
    if request.byte_len == 0 {
        return Err(FaultStorageContractError::ZeroByteTransfer);
    }
    if caps.max_transfer_bytes > 0 && request.byte_len > caps.max_transfer_bytes {
        return Err(FaultStorageContractError::TransferTooLarge {
            byte_len: request.byte_len,
            max_bytes: caps.max_transfer_bytes,
        });
    }
    let align = u64::from(caps.alignment_bytes);
    if align > 1 && (request.storage_offset % align) != 0 {
        return Err(FaultStorageContractError::UnalignedOffset {
            offset: request.storage_offset,
            alignment: caps.alignment_bytes,
        });
    }
    Ok(())
}

/// ABI descriptor for a single SexOS Syscall-90 host-direct-storage DMA page transfer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Syscall90PageDescriptor {
    pub region_id: u64,
    pub host_storage_offset: u64,
    pub byte_len: u64,
    pub vram_ring_offset: u64,
    pub epoch: u32,
    pub priority: u32,
}

impl Syscall90PageDescriptor {
    #[inline]
    #[must_use]
    pub const fn from_request(request: FaultLoadRequest, vram_ring_offset: u64) -> Self {
        Self {
            region_id: request.region_id,
            host_storage_offset: request.storage_offset,
            byte_len: request.byte_len,
            vram_ring_offset,
            epoch: request.epoch,
            priority: request.priority,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_fault_request(self) -> FaultLoadRequest {
        FaultLoadRequest {
            region_id: self.region_id,
            storage_offset: self.host_storage_offset,
            byte_len: self.byte_len,
            epoch: self.epoch,
            priority: self.priority,
        }
    }
}

/// Non-blocking contract connecting [`DemandFaultQueue`] to an async SSD-to-VRAM
/// geometry loader (e.g., DirectStorage, `io_uring`, Metal IO, or custom ring DMA).
pub trait GeometryFaultLoader {
    /// Submit one geometry load request without blocking, returning an opaque handle.
    fn submit(&mut self, request: FaultLoadRequest) -> Result<u64, FaultLoadSubmitError>;

    /// Drain already-finished async transfer completions into `out` without blocking.
    fn poll_completions(&mut self, out: &mut Vec<FaultLoadCompletion>);
}

/// Native host SSD / mmap paging contract (`io_uring`, DirectStorage, Metal IO, mmap).
pub trait NativeSsdMmapPager: GeometryFaultLoader {
    /// Report static capabilities for this native storage transport.
    fn capabilities(&self) -> FaultStorageCapabilities;

    /// Validate alignment/size against [`Self::capabilities`] and submit one non-blocking
    /// native SSD/mmap region read.
    fn submit_mmap_region(
        &mut self,
        request: FaultLoadRequest,
    ) -> Result<u64, FaultStorageContractError> {
        let caps = self.capabilities();
        validate_fault_request_against_caps(request, caps)?;
        Ok(self.submit(request)?)
    }
}

/// SexOS Syscall-90 host-direct-storage DMA paging contract.
pub trait SexOsSyscall90Pager: GeometryFaultLoader {
    /// Canonical SexOS kernel syscall number for host-direct-storage page DMA.
    const SYSCALL_NR: u32 = 90;

    /// Report static capabilities for this SexOS Syscall-90 ring transport.
    fn capabilities(&self) -> FaultStorageCapabilities;

    /// Submit one validated [`Syscall90PageDescriptor`] (including its `vram_ring_offset`)
    /// directly to the SexOS Syscall-90 DMA ring without blocking.
    fn submit_syscall90_descriptor(
        &mut self,
        descriptor: Syscall90PageDescriptor,
    ) -> Result<u64, FaultLoadSubmitError>;

    /// Validate alignment/size against [`Self::capabilities`] and submit one non-blocking
    /// Syscall-90 host-direct-storage DMA page descriptor, forwarding `vram_ring_offset` intact.
    fn submit_syscall90_dma(
        &mut self,
        descriptor: Syscall90PageDescriptor,
    ) -> Result<u64, FaultStorageContractError> {
        let caps = self.capabilities();
        let req = descriptor.as_fault_request();
        validate_fault_request_against_caps(req, caps)?;
        let align = u64::from(caps.alignment_bytes);
        if align > 1 && (descriptor.vram_ring_offset % align) != 0 {
            return Err(FaultStorageContractError::UnalignedOffset {
                offset: descriptor.vram_ring_offset,
                alignment: caps.alignment_bytes,
            });
        }
        Ok(self.submit_syscall90_descriptor(descriptor)?)
    }
}

/// Explicit unbound native SSD/mmap pager guard (never pretends to perform OS I/O).
#[derive(Clone, Copy, Debug, Default)]
pub struct UnboundNativeSsdMmapPager;

impl GeometryFaultLoader for UnboundNativeSsdMmapPager {
    fn submit(&mut self, _request: FaultLoadRequest) -> Result<u64, FaultLoadSubmitError> {
        Err(FaultLoadSubmitError::Rejected {
            code: FAULT_ERR_BACKEND_UNSUPPORTED,
        })
    }

    fn poll_completions(&mut self, _out: &mut Vec<FaultLoadCompletion>) {}
}

impl NativeSsdMmapPager for UnboundNativeSsdMmapPager {
    fn capabilities(&self) -> FaultStorageCapabilities {
        FaultStorageCapabilities {
            backend: FaultStorageBackendKind::NativeSsdMmap,
            max_queue_depth: 0,
            max_transfer_bytes: 0,
            alignment_bytes: 4096,
            supports_zero_copy_vram_dma: false,
        }
    }

    fn submit_mmap_region(
        &mut self,
        _request: FaultLoadRequest,
    ) -> Result<u64, FaultStorageContractError> {
        Err(FaultStorageContractError::UnsupportedBackend {
            backend: FaultStorageBackendKind::NativeSsdMmap,
            reason: "no native SSD/mmap storage transport is bound",
        })
    }
}

/// Explicit unbound SexOS Syscall-90 pager guard for non-SexOS hosts (never pretends to
/// invoke Syscall-90 or perform fake host I/O).
#[derive(Clone, Copy, Debug, Default)]
pub struct UnboundSexOsSyscall90Pager;

impl GeometryFaultLoader for UnboundSexOsSyscall90Pager {
    fn submit(&mut self, _request: FaultLoadRequest) -> Result<u64, FaultLoadSubmitError> {
        Err(FaultLoadSubmitError::Rejected {
            code: FAULT_ERR_BACKEND_UNSUPPORTED,
        })
    }

    fn poll_completions(&mut self, _out: &mut Vec<FaultLoadCompletion>) {}
}

impl SexOsSyscall90Pager for UnboundSexOsSyscall90Pager {
    fn capabilities(&self) -> FaultStorageCapabilities {
        FaultStorageCapabilities {
            backend: FaultStorageBackendKind::SexOsSyscall90Direct,
            max_queue_depth: 0,
            max_transfer_bytes: 0,
            alignment_bytes: 4096,
            supports_zero_copy_vram_dma: false,
        }
    }

    fn submit_syscall90_descriptor(
        &mut self,
        _descriptor: Syscall90PageDescriptor,
    ) -> Result<u64, FaultLoadSubmitError> {
        Err(FaultLoadSubmitError::Rejected {
            code: FAULT_ERR_BACKEND_UNSUPPORTED,
        })
    }

    fn submit_syscall90_dma(
        &mut self,
        _descriptor: Syscall90PageDescriptor,
    ) -> Result<u64, FaultStorageContractError> {
        Err(FaultStorageContractError::UnsupportedBackend {
            backend: FaultStorageBackendKind::SexOsSyscall90Direct,
            reason: "SexOS Syscall-90 host-direct-storage requires a SexOS userspace kernel binding",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeapItem {
    priority: u32,
    seq: u64,
    region_id: u64,
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq))
            .then_with(|| other.region_id.cmp(&self.region_id))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RegionState {
    resident: bool,
    in_flight: bool,
    stale_in_flight: bool,
    loaded_epoch: u32,
    pending_epoch: u32,
    pending_residency_version: u32,
    bytes_loaded: u64,
    active_handle: Option<u64>,
    last_error: Option<u32>,
}

/// Priority-ordered, deduplicating demand-fault queue sitting in front of a
/// [`GeometryFaultLoader`].
#[derive(Clone, Debug, Default)]
pub struct DemandFaultQueue {
    next_seq: u64,
    queued: HashMap<u64, (FaultLoadRequest, u64)>,
    heap: BinaryHeap<HeapItem>,
    pending_dups: usize,
    regions: HashMap<u64, RegionState>,
    in_flight_handles: HashMap<u64, u64>,
    resident_bytes: u64,
    completions_buf: Vec<FaultLoadCompletion>,
    deferred_buf: Vec<(FaultLoadRequest, u64)>,
}

impl DemandFaultQueue {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    #[must_use]
    pub fn queued_count(&self) -> usize {
        self.queued.len()
    }

    #[inline]
    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight_handles.len()
    }

    #[inline]
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    #[inline]
    #[must_use]
    pub fn is_resident(&self, region_id: u64) -> bool {
        self.regions.get(&region_id).is_some_and(|s| s.resident)
    }

    #[inline]
    #[must_use]
    pub fn is_in_flight(&self, region_id: u64) -> bool {
        self.regions.get(&region_id).is_some_and(|s| s.in_flight)
    }

    #[inline]
    #[must_use]
    pub fn last_error(&self, region_id: u64) -> Option<u32> {
        self.regions.get(&region_id).and_then(|s| s.last_error)
    }

    #[inline]
    #[must_use]
    pub fn bytes_loaded(&self, region_id: u64) -> Option<u64> {
        self.regions
            .get(&region_id)
            .filter(|s| s.resident)
            .map(|s| s.bytes_loaded)
    }

    /// Compact stale heap entries when `heap.len()` exceeds `max(2 * bound, 16)`.
    /// When `cap` is `None`, `bound` defaults to `self.queued.len()`.
    fn compact_heap_if_needed(&mut self, cap: Option<usize>) {
        let bound = cap.unwrap_or(self.queued.len());
        if self.heap.len() > bound.saturating_mul(2).max(16) {
            self.heap.retain(|item| {
                self.queued
                    .get(&item.region_id)
                    .is_some_and(|&(req, seq)| seq == item.seq && req.priority == item.priority)
            });
        }
    }

    fn push_heap_bounded(&mut self, item: HeapItem, cap: Option<usize>) {
        self.heap.push(item);
        self.compact_heap_if_needed(cap);
    }

    /// Enqueue a geometry fault, coalescing same-region duplicates before pump.
    /// Returns `true` if newly queued, `false` if coalesced into an existing entry.
    pub fn push_fault(&mut self, request: FaultLoadRequest) -> bool {
        if let Some((existing, seq)) = self.queued.get_mut(&request.region_id) {
            self.pending_dups = self.pending_dups.saturating_add(1);
            let raised_priority = request.priority > existing.priority;
            // Storage metadata tracks the newest epoch; an older high-priority fault
            // can only elevate scheduling priority without reverting metadata.
            if request.epoch > existing.epoch
                || (request.epoch == existing.epoch && raised_priority)
            {
                existing.epoch = request.epoch;
                existing.storage_offset = request.storage_offset;
                existing.byte_len = request.byte_len;
            }
            if raised_priority {
                existing.priority = request.priority;
                let prio = existing.priority;
                let s = *seq;
                self.push_heap_bounded(
                    HeapItem {
                        priority: prio,
                        seq: s,
                        region_id: request.region_id,
                    },
                    None,
                );
            }
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.queued.insert(request.region_id, (request, seq));
        self.heap.push(HeapItem {
            priority: request.priority,
            seq,
            region_id: request.region_id,
        });
        true
    }

    /// Invalidate `region_id`, clearing residency and marking any in-flight load stale.
    pub fn invalidate_region(&mut self, region_id: u64) -> bool {
        let mut changed = self.queued.remove(&region_id).is_some();
        if let Some(state) = self.regions.get_mut(&region_id) {
            if state.resident {
                self.resident_bytes = self.resident_bytes.saturating_sub(state.bytes_loaded);
                state.resident = false;
                state.bytes_loaded = 0;
                state.loaded_epoch = 0;
                changed = true;
            }
            if state.in_flight && !state.stale_in_flight {
                state.stale_in_flight = true;
                changed = true;
            }
        }
        changed
    }

    fn pop_next(&mut self) -> Option<(FaultLoadRequest, u64)> {
        while let Some(item) = self.heap.pop() {
            if let Some(&(req, seq)) = self.queued.get(&item.region_id)
                && seq == item.seq
                && req.priority == item.priority
            {
                return self.queued.remove(&item.region_id);
            }
        }
        None
    }

    /// Poll finished completions from `loader`, record residency and real `bytes_loaded`,
    /// then submit up to `max_requests_per_frame` deduplicated pending faults by priority.
    pub fn pump_into_loader(
        &mut self,
        loader: &mut impl GeometryFaultLoader,
        max_requests_per_frame: usize,
    ) -> FaultLoadPumpReport {
        let mut report = FaultLoadPumpReport {
            deduplicated: std::mem::take(&mut self.pending_dups),
            ..FaultLoadPumpReport::default()
        };

        self.completions_buf.clear();
        loader.poll_completions(&mut self.completions_buf);
        for i in 0..self.completions_buf.len() {
            let completion = self.completions_buf[i];
            let Some(region_id) = self.in_flight_handles.remove(&completion.handle) else {
                continue;
            };
            let Some(state) = self.regions.get_mut(&region_id) else {
                continue;
            };
            if state.active_handle != Some(completion.handle) {
                continue;
            }
            state.in_flight = false;
            state.active_handle = None;
            match completion.outcome {
                FaultLoadOutcome::Completed { bytes_loaded } => {
                    if state.stale_in_flight {
                        state.stale_in_flight = false;
                        continue;
                    }
                    if state.resident {
                        self.resident_bytes =
                            self.resident_bytes.saturating_sub(state.bytes_loaded);
                    }
                    state.resident = true;
                    state.loaded_epoch = state.pending_epoch.max(completion.epoch);
                    state.bytes_loaded = bytes_loaded;
                    state.last_error = None;
                    self.resident_bytes = self.resident_bytes.saturating_add(bytes_loaded);
                    report.completed += 1;
                }
                FaultLoadOutcome::Failed { error_code } => {
                    state.stale_in_flight = false;
                    state.last_error = Some(error_code);
                    report.failed += 1;
                }
            }
        }
        self.completions_buf.clear();

        self.deferred_buf.clear();
        while report.submitted < max_requests_per_frame {
            let Some((req, seq)) = self.pop_next() else {
                break;
            };
            let existing = self.regions.get(&req.region_id).copied();
            if let Some(s) = existing {
                if s.in_flight {
                    if s.stale_in_flight || req.epoch > s.pending_epoch {
                        self.deferred_buf.push((req, seq));
                    } else {
                        report.deduplicated += 1;
                    }
                    continue;
                }
                if s.resident && req.epoch <= s.loaded_epoch {
                    report.deduplicated += 1;
                    continue;
                }
            }
            match loader.submit(req) {
                Ok(handle) => {
                    self.in_flight_handles.insert(handle, req.region_id);
                    let entry = self.regions.entry(req.region_id).or_default();
                    entry.in_flight = true;
                    entry.stale_in_flight = false;
                    entry.pending_epoch = req.epoch;
                    entry.pending_residency_version = 0;
                    entry.active_handle = Some(handle);
                    report.submitted += 1;
                }
                Err(FaultLoadSubmitError::QueueFull) => {
                    self.queued.insert(req.region_id, (req, seq));
                    self.heap.push(HeapItem {
                        priority: req.priority,
                        seq,
                        region_id: req.region_id,
                    });
                    break;
                }
                Err(FaultLoadSubmitError::Rejected { code }) => {
                    let entry = self.regions.entry(req.region_id).or_default();
                    entry.in_flight = false;
                    entry.last_error = Some(code);
                    report.failed += 1;
                }
            }
        }
        for i in 0..self.deferred_buf.len() {
            let (req, seq) = self.deferred_buf[i];
            self.queued.insert(req.region_id, (req, seq));
            self.heap.push(HeapItem {
                priority: req.priority,
                seq,
                region_id: req.region_id,
            });
        }
        self.deferred_buf.clear();

        report.backpressured = self.queued.len();
        report
    }
}

/// Sentinel error code recorded when a streaming request specifies `byte_len == 0`.
pub const FAULT_ERR_ZERO_BYTE_REQUEST: u32 = 0xDEAD_0001;

/// Sentinel error code recorded when a single request exceeds `FaultBridgeConfig::max_bytes_per_frame`.
pub const FAULT_ERR_EXCEEDS_FRAME_BUDGET: u32 = 0xDEAD_0002;

/// Number of recent pump durations retained for rolling `p99_pump_ns` telemetry.
pub const PUMP_TIMING_WINDOW: usize = 128;

/// Bounds governing [`SceneFaultRingBridge`] scheduling, retries, and backpressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultBridgeConfig {
    /// Maximum aggregate request bytes submitted per [`SceneFaultRingBridge::pump`].
    pub max_bytes_per_frame: u64,
    /// Maximum concurrent in-flight transfers permitted inside the loader.
    pub max_in_flight: usize,
    /// Maximum retry submissions after the initial failed attempt before parking as `Failed`.
    pub max_retries: u32,
    /// Initial frame backoff after the first failure (doubled per retry, capped).
    pub base_backoff_frames: u64,
    /// Upper bound on frame backoff delay.
    pub max_backoff_frames: u64,
}

impl Default for FaultBridgeConfig {
    fn default() -> Self {
        Self {
            max_bytes_per_frame: 64 * 1024 * 1024,
            max_in_flight: 16,
            max_retries: 3,
            base_backoff_frames: 2,
            max_backoff_frames: 64,
        }
    }
}

/// Composite streaming slot key tying a geometry fault region to a Rays House
/// [`MeshId`], fault `epoch`, and `residency_version`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamingSlotKey {
    pub region_id: u64,
    pub mesh_id: MeshId,
    pub epoch: u32,
    pub residency_version: u32,
}

impl StreamingSlotKey {
    #[inline]
    #[must_use]
    pub const fn new(region_id: u64, mesh_id: MeshId, epoch: u32, residency_version: u32) -> Self {
        Self {
            region_id,
            mesh_id,
            epoch,
            residency_version,
        }
    }

    #[inline]
    #[must_use]
    pub const fn version_pair(self) -> (u32, u32) {
        (self.epoch, self.residency_version)
    }
}

/// Lifecycle state of a tracked streaming residency slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotResidencyStatus {
    /// Queued locally or waiting on retry backoff / frame budget / ring backpressure.
    Pending {
        retry_count: u32,
        next_retry_frame: u64,
    },
    /// Actively submitted to the underlying [`GeometryFaultLoader`].
    InFlight { handle: u64 },
    /// Resident in VRAM with exact `bytes_loaded`.
    Resident { bytes_loaded: u64 },
    /// Failed permanently (retry cap exhausted) or rejected as invalid (e.g. zero-byte).
    Failed { error_code: u32, retries: u32 },
}

/// Point-in-time snapshot of a region slot managed by [`SceneFaultRingBridge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSnapshot {
    pub key: StreamingSlotKey,
    pub status: SlotResidencyStatus,
}

/// Explicit, zero-silent-swallow demand-paging tile ring statistics for [`SceneFaultRingBridge`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneFaultRingStats {
    /// Residency hits (`touch_region` or `access_or_fault` on an already-resident region).
    pub hits: u64,
    /// Residency misses queued or coalesced for async paging.
    pub misses: u64,
    /// Total deterministic LRU evictions performed under the VRAM byte budget.
    pub evictions: u64,
    /// Current resident geometry bytes in VRAM.
    pub bytes_resident: u64,
    /// Cumulative geometry bytes evicted from VRAM.
    pub bytes_evicted: u64,
    /// Total drops (`stale_drops + queue_drops + invalid/oversized failures` — zero silent swallows).
    pub drops: u64,
    /// Stale or unknown completion events dropped on arrival.
    pub stale_drops: u64,
    /// Pending faults dropped or displaced due to bounded ring backpressure (`max_queued_faults`).
    pub queue_drops: u64,
    /// Current pending fault queue depth (backpressured entries awaiting submission).
    pub backpressured: usize,
    /// Current active in-flight loader transfers.
    pub in_flight: usize,
    /// Current number of resident regions.
    pub resident_regions: usize,
    /// Current queued fault count.
    pub queue_depth: usize,
}

/// Explicit outcome returned by [`SceneFaultRingBridge::access_or_fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileAccessOutcome {
    /// Region is already resident at `>= (epoch, residency_version)`; LRU timestamp updated.
    Hit { bytes_loaded: u64 },
    /// Region was not resident and a new demand fault was enqueued.
    MissQueued,
    /// Region was not resident and coalesced into an existing queued/in-flight fault.
    MissCoalesced,
    /// Bounded pending fault ring (`max_queued_faults`) was full and dropped this lower-priority fault.
    DroppedBackpressure,
    /// Request was malformed (e.g. `byte_len == 0`) or exhausted at the same version.
    RejectedInvalid,
}

/// Cumulative and rolling telemetry exposed by [`SceneFaultRingBridge`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BridgeTelemetry {
    pub bytes_loaded_total: u64,
    pub faults_serviced: u64,
    pub faults_failed: u64,
    pub stale_completions_dropped: u64,
    pub evictions_total: u64,
    pub bytes_evicted_total: u64,
    pub queue_depth: usize,
    pub in_flight: usize,
    pub resident_regions: usize,
    pub resident_bytes: u64,
    pub max_pump_ns: u64,
    pub p99_pump_ns: u64,
}

/// Per-frame delta report returned by [`SceneFaultRingBridge::pump`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BridgePumpReport {
    pub pump: FaultLoadPumpReport,
    pub bytes_submitted: u64,
    pub bytes_loaded: u64,
    pub stale_dropped: usize,
    pub retries_scheduled: usize,
    pub retries_exhausted: usize,
    pub frame_index: u64,
    pub pump_duration_ns: u64,
}

#[derive(Clone, Debug)]
struct PumpTimingRing {
    samples: [u64; PUMP_TIMING_WINDOW],
    len: usize,
    cursor: usize,
    max_ns: u64,
    cached_p99_ns: u64,
}

impl Default for PumpTimingRing {
    fn default() -> Self {
        Self {
            samples: [0; PUMP_TIMING_WINDOW],
            len: 0,
            cursor: 0,
            max_ns: 0,
            cached_p99_ns: 0,
        }
    }
}

impl PumpTimingRing {
    fn record(&mut self, duration_ns: u64) {
        self.samples[self.cursor] = duration_ns;
        self.cursor = (self.cursor + 1) % PUMP_TIMING_WINDOW;
        if self.len < PUMP_TIMING_WINDOW {
            self.len += 1;
        }
        if duration_ns > self.max_ns {
            self.max_ns = duration_ns;
        }
        // Compute nearest-rank p99 strictly on the stack (zero heap allocation).
        let mut scratch = [0u64; PUMP_TIMING_WINDOW];
        let active = &mut scratch[..self.len];
        active.copy_from_slice(&self.samples[..self.len]);
        active.sort_unstable();
        let rank = (self.len * 99).div_ceil(100).saturating_sub(1);
        self.cached_p99_ns = active[rank.min(self.len - 1)];
    }

    #[inline]
    const fn max_ns(&self) -> u64 {
        self.max_ns
    }

    #[inline]
    const fn p99_ns(&self) -> u64 {
        self.cached_p99_ns
    }
}

#[derive(Clone, Copy, Debug)]
struct SlotMeta {
    desired_key: StreamingSlotKey,
    resident_key: Option<StreamingSlotKey>,
    resident_bytes: u64,
    last_used_frame: u64,
    status: SlotResidencyStatus,
    retry_count: u32,
    next_retry_frame: u64,
    last_request: FaultLoadRequest,
    exhausted: bool,
}

#[derive(Clone, Copy, Debug)]
struct InFlightMeta {
    key: StreamingSlotKey,
    stale: bool,
}

/// Bridges [`DemandFaultQueue`] + [`GeometryFaultLoader`] into Rays House mesh and
/// instance streaming slots with bounded byte/in-flight budgets, stale-epoch/version
/// drop protection, exponential retry backoff with cap, and zero-allocation rolling
/// `p99_pump_ns` telemetry.
#[derive(Clone, Debug)]
pub struct SceneFaultRingBridge {
    config: FaultBridgeConfig,
    max_resident_bytes: Option<u64>,
    max_queued_faults: Option<usize>,
    queue: DemandFaultQueue,
    slots: HashMap<u64, SlotMeta>,
    in_flight_meta: HashMap<u64, InFlightMeta>,
    mesh_resident_counts: HashMap<MeshId, usize>,
    resident_regions: usize,
    frame_index: u64,
    bytes_loaded_total: u64,
    faults_serviced: u64,
    faults_failed: u64,
    hits: u64,
    misses: u64,
    queue_drops: u64,
    stale_completions_dropped: u64,
    evictions_total: u64,
    bytes_evicted_total: u64,
    timing: PumpTimingRing,
    completions_buf: Vec<FaultLoadCompletion>,
    deferred_buf: Vec<(FaultLoadRequest, u64)>,
    evict_candidates_buf: Vec<(u64, u64)>,
}

impl Default for SceneFaultRingBridge {
    fn default() -> Self {
        Self::new(FaultBridgeConfig::default())
    }
}

impl SceneFaultRingBridge {
    #[must_use]
    pub fn new(config: FaultBridgeConfig) -> Self {
        Self {
            config,
            max_resident_bytes: None,
            max_queued_faults: None,
            queue: DemandFaultQueue::new(),
            slots: HashMap::new(),
            in_flight_meta: HashMap::new(),
            mesh_resident_counts: HashMap::new(),
            resident_regions: 0,
            frame_index: 0,
            bytes_loaded_total: 0,
            faults_serviced: 0,
            faults_failed: 0,
            hits: 0,
            misses: 0,
            queue_drops: 0,
            stale_completions_dropped: 0,
            evictions_total: 0,
            bytes_evicted_total: 0,
            timing: PumpTimingRing::default(),
            completions_buf: Vec::new(),
            deferred_buf: Vec::new(),
            evict_candidates_buf: Vec::new(),
        }
    }

    /// Configure an explicit resident VRAM byte budget enforced deterministically by LRU eviction.
    #[must_use]
    pub const fn with_vram_budget(mut self, max_resident_bytes: u64) -> Self {
        self.max_resident_bytes = Some(max_resident_bytes);
        self
    }

    /// Configure a hard cap on pending queued faults in the tile ring. When saturated,
    /// lower-priority faults are deterministically dropped/displaced and counted in
    /// [`SceneFaultRingStats::queue_drops`] (zero silent swallows).
    #[must_use]
    pub const fn with_max_queued_faults(mut self, max_queued_faults: usize) -> Self {
        self.max_queued_faults = Some(max_queued_faults);
        self
    }

    #[inline]
    #[must_use]
    pub const fn max_resident_bytes(&self) -> Option<u64> {
        self.max_resident_bytes
    }

    #[inline]
    #[must_use]
    pub const fn max_queued_faults(&self) -> Option<usize> {
        self.max_queued_faults
    }

    #[inline]
    #[must_use]
    pub const fn config(&self) -> FaultBridgeConfig {
        self.config
    }

    #[inline]
    #[must_use]
    pub const fn frame_index(&self) -> u64 {
        self.frame_index
    }

    #[inline]
    #[must_use]
    pub const fn queue(&self) -> &DemandFaultQueue {
        &self.queue
    }

    #[inline]
    #[must_use]
    pub fn is_resident(&self, region_id: u64) -> bool {
        self.queue.is_resident(region_id)
    }

    #[inline]
    #[must_use]
    pub fn is_mesh_resident(&self, mesh_id: MeshId) -> bool {
        self.mesh_resident_counts
            .get(&mesh_id)
            .is_some_and(|&count| count > 0)
    }

    #[inline]
    #[must_use]
    pub fn resident_key(&self, region_id: u64) -> Option<StreamingSlotKey> {
        self.slots
            .get(&region_id)
            .and_then(|meta| meta.resident_key)
    }

    #[inline]
    #[must_use]
    pub fn slot_status(&self, region_id: u64) -> Option<SlotSnapshot> {
        self.slots.get(&region_id).map(|meta| SlotSnapshot {
            key: meta.desired_key,
            status: meta.status,
        })
    }

    #[inline]
    #[must_use]
    pub fn slot_status_for_key(&self, key: StreamingSlotKey) -> Option<SlotResidencyStatus> {
        let meta = self.slots.get(&key.region_id)?;
        if meta.resident_key == Some(key) {
            return Some(SlotResidencyStatus::Resident {
                bytes_loaded: meta.resident_bytes,
            });
        }
        if meta.desired_key == key {
            return Some(meta.status);
        }
        None
    }

    #[inline]
    #[must_use]
    pub const fn resident_bytes_total(&self) -> u64 {
        self.queue.resident_bytes()
    }

    /// Record that resident region `region_id` was referenced on `frame`, pinning it
    /// against LRU eviction when `frame >= min_keep_frame`.
    ///
    /// Returns `true` if `region_id` currently holds resident data, `false` otherwise.
    #[inline]
    pub fn touch_region(&mut self, region_id: u64, frame: u64) -> bool {
        let Some(slot) = self.slots.get_mut(&region_id) else {
            return false;
        };
        if slot.resident_key.is_none() {
            return false;
        }
        slot.last_used_frame = slot.last_used_frame.max(frame);
        self.hits = self.hits.saturating_add(1);
        true
    }

    /// Snapshot explicit tile-ring counters (`hits`, `misses`, `evictions`, `bytes_resident`, `drops`).
    #[must_use]
    pub fn stats(&self) -> SceneFaultRingStats {
        let queue_depth = self.queue.queued_count();
        SceneFaultRingStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions_total,
            bytes_resident: self.queue.resident_bytes(),
            bytes_evicted: self.bytes_evicted_total,
            drops: self
                .stale_completions_dropped
                .saturating_add(self.queue_drops)
                .saturating_add(self.faults_failed),
            stale_drops: self.stale_completions_dropped,
            queue_drops: self.queue_drops,
            backpressured: queue_depth,
            in_flight: self.queue.in_flight_count(),
            resident_regions: self.resident_regions,
            queue_depth,
        }
    }

    /// Check residency for `(request.region_id, mesh_id, request.epoch, residency_version)`:
    /// on hit, updates LRU `last_used_frame` and increments `hits`; on miss, records `misses`
    /// and queues the fault under bounded ring backpressure.
    pub fn access_or_fault(
        &mut self,
        mesh_id: MeshId,
        residency_version: u32,
        request: FaultLoadRequest,
        frame: u64,
    ) -> TileAccessOutcome {
        let target_ver = (request.epoch, residency_version);
        if let Some(slot) = self.slots.get_mut(&request.region_id)
            && slot
                .resident_key
                .is_some_and(|rk| rk.version_pair() >= target_ver)
        {
            slot.last_used_frame = slot.last_used_frame.max(frame);
            self.hits = self.hits.saturating_add(1);
            return TileAccessOutcome::Hit {
                bytes_loaded: slot.resident_bytes,
            };
        }
        if request.byte_len == 0 {
            let _ = self.push_slot_fault(mesh_id, residency_version, request);
            return TileAccessOutcome::RejectedInvalid;
        }
        let drops_before = self.queue_drops;
        let failed_before = self.faults_failed;
        self.misses = self.misses.saturating_add(1);
        let newly_queued = self.push_slot_fault(mesh_id, residency_version, request);
        if newly_queued {
            TileAccessOutcome::MissQueued
        } else if self.queue_drops > drops_before
            && !self.queue.queued.contains_key(&request.region_id)
        {
            TileAccessOutcome::DroppedBackpressure
        } else if self.faults_failed > failed_before
            || self
                .slots
                .get(&request.region_id)
                .is_some_and(|s| s.exhausted && s.desired_key.version_pair() == target_ver)
        {
            TileAccessOutcome::RejectedInvalid
        } else {
            TileAccessOutcome::MissCoalesced
        }
    }

    /// Enforce `max_queued_faults` before inserting a brand-new queued region.
    /// Returns `true` if space is available (possibly after deterministically displacing a
    /// strictly lower-priority queued entry), or `false` if the incoming fault is dropped.
    fn reserve_queue_slot_for_new_entry(&mut self, incoming_priority: u32) -> bool {
        let Some(cap) = self.max_queued_faults else {
            return true;
        };
        if cap == 0 {
            self.queue_drops = self.queue_drops.saturating_add(1);
            return false;
        }
        if self.queue.queued.len() < cap {
            return true;
        }
        // Deterministically find the lowest-priority queued victim (tie-break: newest seq,
        // then highest region_id) so high-priority faults displace low-priority ones cleanly.
        let victim = self
            .queue
            .queued
            .iter()
            .map(|(&rid, &(req, seq))| (req.priority, std::cmp::Reverse(seq), std::cmp::Reverse(rid), rid))
            .min();
        if let Some((victim_prio, _, _, victim_id)) = victim
            && incoming_priority > victim_prio
        {
            self.queue.queued.remove(&victim_id);
            let active_in_flight = self
                .queue
                .regions
                .get(&victim_id)
                .filter(|s| s.in_flight)
                .and_then(|s| s.active_handle);
            let in_flight = active_in_flight.is_some();
            let inflight_key = active_in_flight
                .and_then(|h| self.in_flight_meta.get(&h))
                .map(|im| im.key);
            let remove_victim_slot = if let Some(m) = self.slots.get_mut(&victim_id) {
                if in_flight {
                    if let Some(rk) = m.resident_key {
                        m.desired_key = rk;
                        m.status = SlotResidencyStatus::Resident {
                            bytes_loaded: m.resident_bytes,
                        };
                    } else if let (Some(h), Some(ik)) = (active_in_flight, inflight_key) {
                        m.desired_key = ik;
                        m.status = SlotResidencyStatus::InFlight { handle: h };
                    }
                    false
                } else if let Some(rk) = m.resident_key {
                    m.desired_key = rk;
                    m.status = SlotResidencyStatus::Resident {
                        bytes_loaded: m.resident_bytes,
                    };
                    false
                } else {
                    true
                }
            } else {
                false
            };
            if remove_victim_slot {
                self.slots.remove(&victim_id);
            }
            self.queue.compact_heap_if_needed(Some(cap));
            self.queue_drops = self.queue_drops.saturating_add(1);
            return true;
        }
        self.queue_drops = self.queue_drops.saturating_add(1);
        false
    }

    #[must_use]
    pub fn telemetry(&self) -> BridgeTelemetry {
        BridgeTelemetry {
            bytes_loaded_total: self.bytes_loaded_total,
            faults_serviced: self.faults_serviced,
            faults_failed: self.faults_failed,
            stale_completions_dropped: self.stale_completions_dropped,
            evictions_total: self.evictions_total,
            bytes_evicted_total: self.bytes_evicted_total,
            queue_depth: self.queue.queued_count(),
            in_flight: self.queue.in_flight_count(),
            resident_regions: self.resident_regions,
            resident_bytes: self.queue.resident_bytes(),
            max_pump_ns: self.timing.max_ns(),
            p99_pump_ns: self.timing.p99_ns(),
        }
    }

    /// Convenience wrapper queuing a raw [`FaultLoadRequest`] keyed by
    /// `(region_id, MeshId(region_id), epoch, 0)`.
    pub fn push_fault(&mut self, request: FaultLoadRequest) -> bool {
        self.push_slot_fault(MeshId(request.region_id), 0, request)
    }

    /// Queue a streaming fault bound to `(request.region_id, mesh_id, request.epoch, residency_version)`.
    ///
    /// Returns `true` when newly queued, `false` when coalesced, stale, already resident,
    /// permanently failed at the same version, or rejected as zero-byte.
    pub fn push_slot_fault(
        &mut self,
        mesh_id: MeshId,
        residency_version: u32,
        request: FaultLoadRequest,
    ) -> bool {
        let key = StreamingSlotKey::new(
            request.region_id,
            mesh_id,
            request.epoch,
            residency_version,
        );
        let new_ver = key.version_pair();

        // Reject malformed zero-byte requests immediately without corrupting valid residency
        // or entering a retry loop.
        if request.byte_len == 0 {
            self.faults_failed = self.faults_failed.saturating_add(1);
            let preserves_existing = self.slots.get(&request.region_id).is_some_and(|meta| {
                meta.desired_key.version_pair() > new_ver
                    || meta
                        .resident_key
                        .is_some_and(|rk| rk.version_pair() >= new_ver)
                    || matches!(meta.status, SlotResidencyStatus::InFlight { .. })
            });
            if !preserves_existing {
                self.slots.insert(
                    request.region_id,
                    SlotMeta {
                        desired_key: key,
                        resident_key: self
                            .slots
                            .get(&request.region_id)
                            .and_then(|m| m.resident_key),
                        resident_bytes: self
                            .slots
                            .get(&request.region_id)
                            .map_or(0, |m| m.resident_bytes),
                        last_used_frame: self
                            .slots
                            .get(&request.region_id)
                            .map_or(0, |m| m.last_used_frame),
                        status: SlotResidencyStatus::Failed {
                            error_code: FAULT_ERR_ZERO_BYTE_REQUEST,
                            retries: 0,
                        },
                        retry_count: 0,
                        next_retry_frame: 0,
                        last_request: request,
                        exhausted: true,
                    },
                );
                self.queue.queued.remove(&request.region_id);
            }
            return false;
        }

        // Enforce bounded ring backpressure before mutating an existing slot for a brand-new
        // queued entry (either strictly newer version OR equal-version re-queue when not
        // queued/resident/in-flight/exhausted).
        let already_queued = self.queue.queued.contains_key(&request.region_id);
        let region_in_flight = self
            .queue
            .regions
            .get(&request.region_id)
            .is_some_and(|s| s.in_flight);
        let existing_needs_new_queue_slot = !already_queued
            && self.slots.get(&request.region_id).is_some_and(|meta| {
                let desired_ver = meta.desired_key.version_pair();
                if new_ver > desired_ver {
                    true
                } else if new_ver == desired_ver {
                    !meta.resident_key.is_some_and(|rk| rk.version_pair() >= new_ver)
                        && !matches!(meta.status, SlotResidencyStatus::InFlight { .. })
                        && !region_in_flight
                        && !meta.exhausted
                } else {
                    false
                }
            });
        if existing_needs_new_queue_slot && !self.reserve_queue_slot_for_new_entry(request.priority)
        {
            return false;
        }

        if let Some(meta) = self.slots.get_mut(&request.region_id) {
            let desired_ver = meta.desired_key.version_pair();

            // Strictly older than current desired key: allow priority bump only if queued,
            // never downgrade metadata or overwrite a newer resident/in-flight/failed version.
            if new_ver < desired_ver {
                if let Some((existing, seq)) = self.queue.queued.get_mut(&request.region_id) {
                    self.queue.pending_dups = self.queue.pending_dups.saturating_add(1);
                    if request.priority > existing.priority {
                        existing.priority = request.priority;
                        let prio = existing.priority;
                        meta.last_request.priority = prio;
                        let s = *seq;
                        self.queue.push_heap_bounded(
                            HeapItem {
                                priority: prio,
                                seq: s,
                                region_id: request.region_id,
                            },
                            self.max_queued_faults,
                        );
                    }
                } else {
                    self.queue.pending_dups = self.queue.pending_dups.saturating_add(1);
                }
                return false;
            }

            // Equal `(epoch, residency_version)`: dedup against resident, in-flight, queued,
            // or permanently failed (prevents infinite busy-spinning on exhausted failures).
            // Otherwise re-queue cleanly in place without exceeding `max_queued_faults`.
            if new_ver == desired_ver {
                if self.queue.queued.contains_key(&request.region_id) {
                    let pushed = self.queue.push_fault(request);
                    if let Some(&(effective, _)) = self.queue.queued.get(&request.region_id) {
                        meta.last_request = effective;
                    }
                    return pushed;
                }
                if meta.resident_key.is_some_and(|rk| rk.version_pair() >= new_ver)
                    || matches!(meta.status, SlotResidencyStatus::InFlight { .. })
                    || region_in_flight
                    || meta.exhausted
                {
                    self.queue.pending_dups = self.queue.pending_dups.saturating_add(1);
                    return false;
                }
                meta.last_request = request;
                meta.status = SlotResidencyStatus::Pending {
                    retry_count: meta.retry_count,
                    next_retry_frame: meta.next_retry_frame,
                };
                return self.queue.push_fault(request);
            }

            // Strictly newer `(epoch, residency_version)`: supersede desired metadata and
            // mark any older in-flight transfer stale so its late completion is dropped.
            if new_ver > desired_ver {
                meta.desired_key = key;
                meta.retry_count = 0;
                meta.next_retry_frame = 0;
                meta.exhausted = false;
                meta.last_request = request;
                meta.status = SlotResidencyStatus::Pending {
                    retry_count: 0,
                    next_retry_frame: 0,
                };
                if let Some(state) = self.queue.regions.get_mut(&request.region_id)
                    && state.in_flight
                {
                    state.stale_in_flight = true;
                    if let Some(handle) = state.active_handle
                        && let Some(in_flight) = self.in_flight_meta.get_mut(&handle)
                    {
                        in_flight.stale = true;
                    }
                }
                if let Some((existing, seq)) = self.queue.queued.get_mut(&request.region_id) {
                    self.queue.pending_dups = self.queue.pending_dups.saturating_add(1);
                    let raised_priority = request.priority > existing.priority;
                    existing.epoch = request.epoch;
                    existing.storage_offset = request.storage_offset;
                    existing.byte_len = request.byte_len;
                    if raised_priority {
                        existing.priority = request.priority;
                        let prio = existing.priority;
                        let s = *seq;
                        meta.last_request.priority = prio;
                        self.queue.push_heap_bounded(
                            HeapItem {
                                priority: prio,
                                seq: s,
                                region_id: request.region_id,
                            },
                            self.max_queued_faults,
                        );
                    } else {
                        meta.last_request.priority = existing.priority;
                    }
                    return false;
                }
                return self.queue.push_fault(request);
            }
        }

        // Fresh region (or previously invalidated slot with no metadata).
        if !self.reserve_queue_slot_for_new_entry(request.priority) {
            return false;
        }
        self.slots.insert(
            request.region_id,
            SlotMeta {
                desired_key: key,
                resident_key: None,
                resident_bytes: 0,
                last_used_frame: 0,
                status: SlotResidencyStatus::Pending {
                    retry_count: 0,
                    next_retry_frame: 0,
                },
                retry_count: 0,
                next_retry_frame: 0,
                last_request: request,
                exhausted: false,
            },
        );
        self.queue.push_fault(request)
    }

    /// Invalidate `region_id`, dropping queued faults, releasing resident accounting,
    /// and marking any in-flight handle stale so its completion is dropped on arrival.
    pub fn invalidate_region(&mut self, region_id: u64) -> bool {
        let mut changed = false;
        if let Some(state) = self.queue.regions.get(&region_id) {
            if state.resident {
                self.resident_regions = self.resident_regions.saturating_sub(1);
            }
            if state.in_flight
                && let Some(handle) = state.active_handle
                && let Some(in_flight) = self.in_flight_meta.get_mut(&handle)
            {
                in_flight.stale = true;
            }
        }
        changed |= self.queue.invalidate_region(region_id);

        if let Some(meta) = self.slots.remove(&region_id) {
            if let Some(rk) = meta.resident_key {
                self.decrement_mesh_resident(rk.mesh_id);
            }
            changed = true;
        }
        changed
    }

    /// Evict least-recently-used resident regions until
    /// `self.resident_bytes_total() <= max_resident_bytes` or no eligible unpinned
    /// resident regions remain.
    ///
    /// Regions touched at `last_used_frame >= min_keep_frame` and non-resident
    /// in-flight transfers are never evicted. When an older resident copy is
    /// evicted while a newer replacement transfer is actively in flight (or queued),
    /// the replacement transfer and pending desired fault key remain intact.
    /// Tie-breaking is deterministic by `(last_used_frame, region_id)`.
    ///
    /// Appends evicted `region_id`s in eviction order to `out_evicted` and returns
    /// total bytes evicted during this call.
    pub fn evict_lru_under_budget(
        &mut self,
        max_resident_bytes: u64,
        min_keep_frame: u64,
        out_evicted: &mut Vec<u64>,
    ) -> u64 {
        if self.queue.resident_bytes() <= max_resident_bytes {
            return 0;
        }

        self.evict_candidates_buf.clear();
        for (&region_id, meta) in &self.slots {
            let Some(rk) = meta.resident_key else {
                continue;
            };
            if meta.last_used_frame >= min_keep_frame {
                continue;
            }
            let Some(state) = self.queue.regions.get(&region_id) else {
                continue;
            };
            if !state.resident {
                continue;
            }
            let same_version_in_flight = state
                .in_flight
                .then_some(state.active_handle)
                .flatten()
                .and_then(|handle| self.in_flight_meta.get(&handle))
                .is_some_and(|m| m.key.version_pair() == rk.version_pair());
            if same_version_in_flight {
                continue;
            }
            self.evict_candidates_buf
                .push((meta.last_used_frame, region_id));
        }

        self.evict_candidates_buf.sort_unstable();

        let mut evicted_bytes = 0u64;
        for i in 0..self.evict_candidates_buf.len() {
            let (_, region_id) = self.evict_candidates_buf[i];
            if self.queue.resident_bytes() <= max_resident_bytes {
                break;
            }
            let Some(rk) = self.slots.get(&region_id).and_then(|m| m.resident_key) else {
                continue;
            };
            let (region_bytes, has_in_flight) = match self.queue.regions.get_mut(&region_id) {
                Some(state) if state.resident => {
                    let bytes = state.bytes_loaded;
                    self.queue.resident_bytes = self.queue.resident_bytes.saturating_sub(bytes);
                    state.resident = false;
                    state.bytes_loaded = 0;
                    state.loaded_epoch = 0;
                    self.resident_regions = self.resident_regions.saturating_sub(1);
                    (bytes, state.in_flight)
                }
                _ => continue,
            };
            self.decrement_mesh_resident(rk.mesh_id);

            let has_queued = self.queue.queued.contains_key(&region_id);
            let remove_slot = if let Some(meta) = self.slots.get_mut(&region_id) {
                meta.resident_key = None;
                meta.resident_bytes = 0;
                meta.last_used_frame = 0;
                let has_pending_newer =
                    meta.desired_key.version_pair() > rk.version_pair() && !meta.exhausted;
                if matches!(meta.status, SlotResidencyStatus::Resident { .. }) {
                    meta.status = SlotResidencyStatus::Pending {
                        retry_count: meta.retry_count,
                        next_retry_frame: meta.next_retry_frame,
                    };
                }
                !(has_in_flight || has_queued || has_pending_newer)
            } else {
                false
            };
            if remove_slot {
                self.slots.remove(&region_id);
                self.queue.regions.remove(&region_id);
            }

            evicted_bytes = evicted_bytes.saturating_add(region_bytes);
            self.evictions_total = self.evictions_total.saturating_add(1);
            self.bytes_evicted_total = self.bytes_evicted_total.saturating_add(region_bytes);
            out_evicted.push(region_id);
        }

        evicted_bytes
    }

    /// Pump completions/submissions and enforce any configured [`Self::with_vram_budget`]
    /// via deterministic LRU eviction, appending evicted region IDs into `out_evicted`
    /// with zero steady-state heap allocations.
    pub fn pump_with_budget(
        &mut self,
        loader: &mut impl GeometryFaultLoader,
        min_keep_frame: u64,
        out_evicted: &mut Vec<u64>,
    ) -> BridgePumpReport {
        let report = self.pump(loader);
        if let Some(budget) = self.max_resident_bytes {
            let _ = self.evict_lru_under_budget(budget, min_keep_frame, out_evicted);
        }
        report
    }

    /// Poll completions, resolve stale drops and retry backoff, and submit ready faults
    /// strictly within `config.max_bytes_per_frame` and `config.max_in_flight`.
    ///
    /// Performs zero heap allocations on steady-state idle frames.
    pub fn pump(&mut self, loader: &mut impl GeometryFaultLoader) -> BridgePumpReport {
        let start = Instant::now();
        let frame_index = self.frame_index;
        let mut report = BridgePumpReport {
            frame_index,
            ..BridgePumpReport::default()
        };

        self.completions_buf.clear();
        loader.poll_completions(&mut self.completions_buf);

        // Zero-allocation fast path when both completions and queue are empty.
        if self.completions_buf.is_empty() && self.queue.queued.is_empty() {
            let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.timing.record(elapsed_ns);
            report.pump.deduplicated = std::mem::take(&mut self.queue.pending_dups);
            report.pump_duration_ns = elapsed_ns;
            self.frame_index = self.frame_index.saturating_add(1);
            return report;
        }

        report.pump.deduplicated = std::mem::take(&mut self.queue.pending_dups);

        // 1. Drain completions into reusable buffer, dropping stale epoch/version events.
        for i in 0..self.completions_buf.len() {
            let completion = self.completions_buf[i];
            let Some(region_id) = self.queue.in_flight_handles.remove(&completion.handle) else {
                self.in_flight_meta.remove(&completion.handle);
                self.stale_completions_dropped = self.stale_completions_dropped.saturating_add(1);
                report.stale_dropped += 1;
                continue;
            };
            let Some(meta_in_flight) = self.in_flight_meta.remove(&completion.handle) else {
                self.stale_completions_dropped = self.stale_completions_dropped.saturating_add(1);
                report.stale_dropped += 1;
                continue;
            };
            let Some(state) = self.queue.regions.get_mut(&region_id) else {
                self.stale_completions_dropped = self.stale_completions_dropped.saturating_add(1);
                report.stale_dropped += 1;
                continue;
            };
            if state.active_handle != Some(completion.handle) {
                self.stale_completions_dropped = self.stale_completions_dropped.saturating_add(1);
                report.stale_dropped += 1;
                continue;
            }
            state.in_flight = false;
            state.active_handle = None;
            state.pending_residency_version = 0;
            let state_stale = state.stale_in_flight;
            state.stale_in_flight = false;

            let slot_matches = self
                .slots
                .get(&region_id)
                .is_some_and(|slot| slot.desired_key == meta_in_flight.key);
            let is_stale = meta_in_flight.stale
                || state_stale
                || completion.region_id != region_id
                || completion.epoch != meta_in_flight.key.epoch
                || !slot_matches;

            if is_stale {
                self.stale_completions_dropped = self.stale_completions_dropped.saturating_add(1);
                report.stale_dropped += 1;
                continue;
            }

            match completion.outcome {
                FaultLoadOutcome::Completed { bytes_loaded } => {
                    let was_resident = state.resident;
                    if was_resident {
                        self.queue.resident_bytes =
                            self.queue.resident_bytes.saturating_sub(state.bytes_loaded);
                    } else {
                        self.resident_regions = self.resident_regions.saturating_add(1);
                    }
                    state.resident = true;
                    state.loaded_epoch = state.pending_epoch.max(completion.epoch);
                    state.bytes_loaded = bytes_loaded;
                    state.last_error = None;
                    self.queue.resident_bytes =
                        self.queue.resident_bytes.saturating_add(bytes_loaded);

                    let old_mesh = self.slots.get_mut(&region_id).and_then(|slot| {
                        let prev = slot.resident_key.map(|k| k.mesh_id);
                        slot.resident_key = Some(meta_in_flight.key);
                        slot.resident_bytes = bytes_loaded;
                        slot.last_used_frame = slot.last_used_frame.max(frame_index);
                        slot.retry_count = 0;
                        slot.next_retry_frame = 0;
                        slot.exhausted = false;
                        slot.status = SlotResidencyStatus::Resident { bytes_loaded };
                        prev
                    });
                    if let Some(prev_mesh) = old_mesh {
                        if prev_mesh != meta_in_flight.key.mesh_id {
                            self.decrement_mesh_resident(prev_mesh);
                            self.increment_mesh_resident(meta_in_flight.key.mesh_id);
                        }
                    } else {
                        self.increment_mesh_resident(meta_in_flight.key.mesh_id);
                    }

                    self.bytes_loaded_total = self.bytes_loaded_total.saturating_add(bytes_loaded);
                    self.faults_serviced = self.faults_serviced.saturating_add(1);
                    report.bytes_loaded = report.bytes_loaded.saturating_add(bytes_loaded);
                    report.pump.completed += 1;
                }
                FaultLoadOutcome::Failed { error_code } => {
                    state.last_error = Some(error_code);
                    report.pump.failed += 1;
                    self.handle_transfer_failure(region_id, error_code, frame_index, &mut report);
                }
            }
        }
        self.completions_buf.clear();

        // 2. Submit ready queued faults strictly obeying byte budget and in-flight cap.
        self.deferred_buf.clear();
        let mut bytes_submitted = 0u64;
        while self.queue.in_flight_handles.len() < self.config.max_in_flight {
            let Some((req, seq)) = self.queue.pop_next() else {
                break;
            };
            if req.byte_len == 0 {
                self.faults_failed = self.faults_failed.saturating_add(1);
                report.pump.failed += 1;
                if let Some(slot) = self.slots.get_mut(&req.region_id) {
                    slot.exhausted = true;
                    slot.status = SlotResidencyStatus::Failed {
                        error_code: FAULT_ERR_ZERO_BYTE_REQUEST,
                        retries: slot.retry_count,
                    };
                }
                continue;
            }

            let Some(&slot) = self.slots.get(&req.region_id) else {
                continue;
            };
            if slot.exhausted {
                report.pump.deduplicated += 1;
                continue;
            }
            if frame_index < slot.next_retry_frame {
                self.deferred_buf.push((req, seq));
                continue;
            }

            if let Some(s) = self.queue.regions.get(&req.region_id).copied()
                && s.in_flight
            {
                if s.stale_in_flight
                    || slot.desired_key.version_pair()
                        > (s.pending_epoch, s.pending_residency_version)
                {
                    self.deferred_buf.push((req, seq));
                } else {
                    report.pump.deduplicated += 1;
                }
                continue;
            }
            if slot
                .resident_key
                .is_some_and(|rk| rk.version_pair() >= slot.desired_key.version_pair())
            {
                report.pump.deduplicated += 1;
                continue;
            }

            if req.byte_len > self.config.max_bytes_per_frame {
                self.faults_failed = self.faults_failed.saturating_add(1);
                report.pump.failed += 1;
                if let Some(slot) = self.slots.get_mut(&req.region_id) {
                    slot.exhausted = true;
                    slot.status = SlotResidencyStatus::Failed {
                        error_code: FAULT_ERR_EXCEEDS_FRAME_BUDGET,
                        retries: slot.retry_count,
                    };
                }
                continue;
            }

            if bytes_submitted.saturating_add(req.byte_len) > self.config.max_bytes_per_frame {
                self.deferred_buf.push((req, seq));
                continue;
            }

            match loader.submit(req) {
                Ok(handle) => {
                    self.queue.in_flight_handles.insert(handle, req.region_id);
                    self.in_flight_meta.insert(
                        handle,
                        InFlightMeta {
                            key: slot.desired_key,
                            stale: false,
                        },
                    );
                    let entry = self.queue.regions.entry(req.region_id).or_default();
                    entry.in_flight = true;
                    entry.stale_in_flight = false;
                    entry.pending_epoch = req.epoch;
                    entry.pending_residency_version = slot.desired_key.residency_version;
                    entry.active_handle = Some(handle);
                    if let Some(meta) = self.slots.get_mut(&req.region_id) {
                        meta.status = SlotResidencyStatus::InFlight { handle };
                    }
                    bytes_submitted = bytes_submitted.saturating_add(req.byte_len);
                    report.bytes_submitted = bytes_submitted;
                    report.pump.submitted += 1;
                }
                Err(FaultLoadSubmitError::QueueFull) => {
                    self.queue.queued.insert(req.region_id, (req, seq));
                    self.queue.heap.push(HeapItem {
                        priority: req.priority,
                        seq,
                        region_id: req.region_id,
                    });
                    break;
                }
                Err(FaultLoadSubmitError::Rejected { code }) => {
                    let entry = self.queue.regions.entry(req.region_id).or_default();
                    entry.in_flight = false;
                    entry.pending_residency_version = 0;
                    entry.last_error = Some(code);
                    report.pump.failed += 1;
                    self.handle_transfer_failure(req.region_id, code, frame_index, &mut report);
                }
            }
        }

        for i in 0..self.deferred_buf.len() {
            let (req, seq) = self.deferred_buf[i];
            self.queue.queued.insert(req.region_id, (req, seq));
            self.queue.heap.push(HeapItem {
                priority: req.priority,
                seq,
                region_id: req.region_id,
            });
        }
        self.deferred_buf.clear();

        report.pump.backpressured = self.queue.queued.len();
        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.timing.record(elapsed_ns);
        report.pump_duration_ns = elapsed_ns;
        self.frame_index = self.frame_index.saturating_add(1);
        report
    }

    fn handle_transfer_failure(
        &mut self,
        region_id: u64,
        error_code: u32,
        frame_index: u64,
        report: &mut BridgePumpReport,
    ) {
        self.faults_failed = self.faults_failed.saturating_add(1);
        let Some((retry_count, retry_req)) = self
            .slots
            .get(&region_id)
            .map(|slot| (slot.retry_count, slot.last_request))
        else {
            return;
        };
        if retry_count < self.config.max_retries {
            let next_retry = retry_count.saturating_add(1);
            let shift = next_retry.saturating_sub(1).min(63);
            let delay = self
                .config
                .base_backoff_frames
                .saturating_mul(1u64 << shift)
                .min(self.config.max_backoff_frames);
            let next_retry_frame = frame_index.saturating_add(delay);

            // Re-queue if not already superseded by a queued entry, strictly obeying
            // `max_queued_faults` so retry scheduling can never silently overflow the ring.
            let already_queued = self.queue.queued.contains_key(&region_id);
            let can_enqueue = already_queued
                || self.reserve_queue_slot_for_new_entry(retry_req.priority);

            if let Some(slot) = self.slots.get_mut(&region_id) {
                slot.retry_count = next_retry;
                slot.next_retry_frame = next_retry_frame;
                slot.exhausted = false;
                if can_enqueue {
                    slot.status = SlotResidencyStatus::Pending {
                        retry_count: next_retry,
                        next_retry_frame,
                    };
                } else {
                    slot.status = SlotResidencyStatus::Failed {
                        error_code,
                        retries: next_retry,
                    };
                }
            }
            if can_enqueue {
                if !already_queued {
                    let seq = self.queue.next_seq;
                    self.queue.next_seq = self.queue.next_seq.wrapping_add(1);
                    self.queue.queued.insert(region_id, (retry_req, seq));
                    self.queue.heap.push(HeapItem {
                        priority: retry_req.priority,
                        seq,
                        region_id,
                    });
                }
                report.retries_scheduled += 1;
            }
        } else if let Some(slot) = self.slots.get_mut(&region_id) {
            slot.exhausted = true;
            slot.status = SlotResidencyStatus::Failed {
                error_code,
                retries: slot.retry_count,
            };
            report.retries_exhausted += 1;
        }
    }

    #[inline]
    fn increment_mesh_resident(&mut self, mesh_id: MeshId) {
        *self.mesh_resident_counts.entry(mesh_id).or_insert(0) += 1;
    }

    #[inline]
    fn decrement_mesh_resident(&mut self, mesh_id: MeshId) {
        if let Some(count) = self.mesh_resident_counts.get_mut(&mesh_id) {
            if *count <= 1 {
                self.mesh_resident_counts.remove(&mesh_id);
            } else {
                *count -= 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[derive(Default)]
    struct InMemoryAsyncFaultLoader {
        next_handle: u64,
        queue_capacity: usize,
        in_flight: VecDeque<(u64, FaultLoadRequest)>,
        ready: Vec<FaultLoadCompletion>,
        submitted: Vec<FaultLoadRequest>,
        reject_next_with: Option<u32>,
    }

    impl InMemoryAsyncFaultLoader {
        fn with_capacity(queue_capacity: usize) -> Self {
            Self {
                next_handle: 1,
                queue_capacity,
                ..Self::default()
            }
        }
        fn complete_all(&mut self, bytes_override: Option<u64>) {
            while let Some((handle, req)) = self.in_flight.pop_front() {
                let bytes_loaded = bytes_override.unwrap_or(req.byte_len);
                self.ready.push(FaultLoadCompletion {
                    handle,
                    region_id: req.region_id,
                    epoch: req.epoch,
                    outcome: FaultLoadOutcome::Completed { bytes_loaded },
                });
            }
        }
        fn fail_next(&mut self, error_code: u32) {
            if let Some((handle, req)) = self.in_flight.pop_front() {
                self.ready.push(FaultLoadCompletion {
                    handle,
                    region_id: req.region_id,
                    epoch: req.epoch,
                    outcome: FaultLoadOutcome::Failed { error_code },
                });
            }
        }
    }

    impl GeometryFaultLoader for InMemoryAsyncFaultLoader {
        fn submit(&mut self, request: FaultLoadRequest) -> Result<u64, FaultLoadSubmitError> {
            if let Some(code) = self.reject_next_with.take() {
                return Err(FaultLoadSubmitError::Rejected { code });
            }
            if self.in_flight.len() >= self.queue_capacity {
                return Err(FaultLoadSubmitError::QueueFull);
            }
            let handle = self.next_handle;
            self.next_handle += 1;
            self.submitted.push(request);
            self.in_flight.push_back((handle, request));
            Ok(handle)
        }
        fn poll_completions(&mut self, out: &mut Vec<FaultLoadCompletion>) {
            out.append(&mut self.ready);
        }
    }

    fn req(region_id: u64, epoch: u32, priority: u32) -> FaultLoadRequest {
        FaultLoadRequest {
            region_id,
            storage_offset: region_id * 4096,
            byte_len: 64 * 1024,
            epoch,
            priority,
        }
    }

    #[test]
    fn burst_dedup_completion_residency_and_zero_refault() {
        let mut queue = DemandFaultQueue::new();
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);
        for _ in 0..64 {
            let _ = queue.push_fault(req(42, 1, 20));
        }
        let r0 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(
            (
                r0.submitted,
                r0.deduplicated,
                r0.completed,
                r0.backpressured
            ),
            (1, 63, 0, 0)
        );
        assert!(!queue.is_resident(42) && queue.is_in_flight(42));

        // While in flight, a same-epoch fault does not double-submit.
        queue.push_fault(req(42, 1, 20));
        let r_mid = queue.pump_into_loader(&mut loader, 4);
        assert_eq!((r_mid.submitted, r_mid.deduplicated), (0, 1));

        // Record actual bytes_loaded reported by the loader.
        loader.complete_all(Some(49_152));
        let r1 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(r1.completed, 1);
        assert!(queue.is_resident(42) && !queue.is_in_flight(42));
        assert_eq!(
            (queue.bytes_loaded(42), queue.resident_bytes()),
            (Some(49_152), 49_152)
        );

        // Next frame: resident region triggers zero re-fault.
        queue.push_fault(req(42, 1, 20));
        let r2 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(
            (r2.submitted, r2.deduplicated, loader.submitted.len()),
            (0, 1, 1)
        );
    }

    #[test]
    fn priority_backpressure_error_retry_and_invalidation_reload() {
        let mut queue = DemandFaultQueue::new();
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(2);
        for (id, prio) in [(1, 10), (2, 50), (3, 30), (4, 20)] {
            assert!(queue.push_fault(req(id, 1, prio)));
        }
        // Highest priority drains first; loader capacity backpressures the rest.
        let r0 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!((r0.submitted, r0.backpressured), (2, 2));
        assert_eq!(
            (loader.submitted[0].region_id, loader.submitted[1].region_id),
            (2, 3)
        );

        // One completes, one fails; budget 0 still drains completions.
        loader.fail_next(0xE10);
        loader.complete_all(None);
        let r1 = queue.pump_into_loader(&mut loader, 0);
        assert_eq!(
            (r1.failed, r1.completed, queue.last_error(2)),
            (1, 1, Some(0xE10))
        );
        assert!(!queue.is_resident(2) && queue.is_resident(3));

        // Transient submission rejection records error without panic and frees the slot.
        loader.reject_next_with = Some(0xBAD);
        let r2 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(
            (
                r2.failed,
                r2.submitted,
                r2.backpressured,
                queue.last_error(4)
            ),
            (1, 1, 0, Some(0xBAD))
        );

        // Retry previously failed region 2, then invalidate and reload with real bytes_loaded.
        loader.complete_all(None);
        queue.push_fault(req(2, 2, 60));
        assert_eq!(queue.pump_into_loader(&mut loader, 2).submitted, 1);
        loader.complete_all(None);
        assert_eq!(queue.pump_into_loader(&mut loader, 2).completed, 1);
        assert!(queue.is_resident(2) && queue.last_error(2).is_none());

        let before = queue.resident_bytes();
        assert!(queue.invalidate_region(2) && !queue.is_resident(2));
        assert_eq!(queue.resident_bytes(), before - 64 * 1024);

        queue.push_fault(req(2, 2, 60));
        assert_eq!(queue.pump_into_loader(&mut loader, 2).submitted, 1);
        loader.complete_all(Some(32 * 1024));
        assert_eq!(queue.pump_into_loader(&mut loader, 2).completed, 1);
        assert_eq!(
            (queue.bytes_loaded(2), queue.resident_bytes()),
            (Some(32 * 1024), before - 32 * 1024)
        );

        // Invalidation while in flight drops the stale completion instead of marking resident.
        assert!(queue.invalidate_region(2));
        queue.push_fault(req(2, 3, 60));
        assert_eq!(queue.pump_into_loader(&mut loader, 2).submitted, 1);
        assert!(queue.invalidate_region(2));
        loader.complete_all(None);
        assert_eq!(queue.pump_into_loader(&mut loader, 2).completed, 0);
        assert!(!queue.is_resident(2) && !queue.is_in_flight(2));
    }

    #[test]
    fn coalesced_fault_metadata_tracks_newest_epoch() {
        let mut queue = DemandFaultQueue::new();
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        // (a) Equal priority: newer epoch advances epoch AND storage metadata together.
        assert!(queue.push_fault(FaultLoadRequest {
            region_id: 7,
            storage_offset: 4096,
            byte_len: 16 * 1024,
            epoch: 1,
            priority: 20,
        }));
        assert!(!queue.push_fault(FaultLoadRequest {
            region_id: 7,
            storage_offset: 8192,
            byte_len: 32 * 1024,
            epoch: 2,
            priority: 20,
        }));
        let r0 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!((r0.submitted, r0.deduplicated), (1, 1));
        assert_eq!(
            loader.submitted[0],
            FaultLoadRequest {
                region_id: 7,
                storage_offset: 8192,
                byte_len: 32 * 1024,
                epoch: 2,
                priority: 20,
            }
        );

        // (b) Older high-priority fault elevates priority without reverting epoch/metadata.
        assert!(queue.push_fault(FaultLoadRequest {
            region_id: 8,
            storage_offset: 8192,
            byte_len: 32 * 1024,
            epoch: 2,
            priority: 10,
        }));
        assert!(!queue.push_fault(FaultLoadRequest {
            region_id: 8,
            storage_offset: 4096,
            byte_len: 16 * 1024,
            epoch: 1,
            priority: 90,
        }));
        // Medium-priority rival verifies region 8 kept the elevated priority 90.
        assert!(queue.push_fault(req(9, 1, 50)));

        let r1 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!((r1.submitted, r1.deduplicated), (2, 1));
        assert_eq!(
            loader.submitted[1],
            FaultLoadRequest {
                region_id: 8,
                storage_offset: 8192,
                byte_len: 32 * 1024,
                epoch: 2,
                priority: 90,
            }
        );
        assert_eq!(loader.submitted[2].region_id, 9);
    }

    #[test]
    fn replacement_fault_preserved_while_stale_transfer_in_flight() {
        let mut queue = DemandFaultQueue::new();
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        // Submit epoch 1 for region 10, then invalidate while it is in flight.
        assert!(queue.push_fault(FaultLoadRequest {
            region_id: 10,
            storage_offset: 4096,
            byte_len: 16 * 1024,
            epoch: 1,
            priority: 50,
        }));
        assert_eq!(queue.pump_into_loader(&mut loader, 4).submitted, 1);
        assert!(queue.invalidate_region(10));

        // Queue replacement epoch 2 for region 10 plus an unrelated region 20.
        let replacement = FaultLoadRequest {
            region_id: 10,
            storage_offset: 8192,
            byte_len: 32 * 1024,
            epoch: 2,
            priority: 80,
        };
        assert!(queue.push_fault(replacement));
        assert!(queue.push_fault(req(20, 1, 40)));

        // Pumping before completion defers region 10 without dropping it or blocking region 20.
        let r_mid = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(
            (r_mid.submitted, r_mid.deduplicated, r_mid.backpressured),
            (1, 0, 1)
        );
        assert_eq!(queue.queued_count(), 1);
        assert_eq!(loader.submitted.len(), 2);
        assert_eq!(loader.submitted[1].region_id, 20);

        // Stale epoch 1 finishes (ignored); region 20 finishes; replacement epoch 2 submits.
        loader.complete_all(None);
        let r_next = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(
            (
                r_next.completed,
                r_next.submitted,
                r_next.deduplicated,
                r_next.backpressured
            ),
            (1, 1, 0, 0)
        );
        assert!(!queue.is_resident(10) && queue.is_in_flight(10));
        assert!(queue.is_resident(20));
        assert_eq!(loader.submitted[2], replacement);

        // Completing epoch 2 marks region 10 resident at epoch 2.
        loader.complete_all(None);
        let r_done = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(r_done.completed, 1);
        assert!(queue.is_resident(10) && !queue.is_in_flight(10));
        assert_eq!(queue.bytes_loaded(10), Some(32 * 1024));

        // Same epoch 2 is now resident (zero re-fault); strictly newer epoch 3 is preserved
        // across an active non-stale transfer and submitted once it completes.
        queue.push_fault(replacement);
        let r_res = queue.pump_into_loader(&mut loader, 4);
        assert_eq!((r_res.submitted, r_res.deduplicated), (0, 1));

        queue.push_fault(req(10, 3, 60));
        assert_eq!(queue.pump_into_loader(&mut loader, 4).submitted, 1);
        queue.push_fault(req(10, 4, 60));
        queue.push_fault(req(30, 1, 20));
        let r_sup = queue.pump_into_loader(&mut loader, 4);
        assert_eq!(
            (r_sup.submitted, r_sup.deduplicated, r_sup.backpressured),
            (1, 0, 1)
        );
        assert_eq!(loader.submitted.last().unwrap().region_id, 30);

        loader.complete_all(None);
        let r_ep4 = queue.pump_into_loader(&mut loader, 4);
        assert_eq!((r_ep4.completed, r_ep4.submitted), (2, 1));
        assert_eq!(loader.submitted.last().unwrap().region_id, 10);
        assert_eq!(loader.submitted.last().unwrap().epoch, 4);
    }

    fn sized_req(region_id: u64, epoch: u32, priority: u32, byte_len: u64) -> FaultLoadRequest {
        FaultLoadRequest {
            region_id,
            storage_offset: region_id * 4096,
            byte_len,
            epoch,
            priority,
        }
    }

    #[test]
    fn bridge_enforces_byte_budget_and_in_flight_cap() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 100,
            max_in_flight: 2,
            max_retries: 2,
            base_backoff_frames: 1,
            max_backoff_frames: 8,
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(16);

        // Region 1 (high prio, 80B) fits; region 2 (60B) exceeds remaining 20B so is deferred;
        // region 3 (20B) still fits in the same frame without head-of-line blocking!
        assert!(bridge.push_slot_fault(MeshId(1), 1, sized_req(1, 1, 100, 80)));
        assert!(bridge.push_slot_fault(MeshId(2), 1, sized_req(2, 1, 90, 60)));
        assert!(bridge.push_slot_fault(MeshId(3), 1, sized_req(3, 1, 50, 20)));
        assert!(bridge.push_slot_fault(MeshId(4), 1, sized_req(4, 1, 40, 10)));

        let r0 = bridge.pump(&mut loader);
        assert_eq!((r0.pump.submitted, r0.bytes_submitted), (2, 100));
        assert_eq!(r0.pump.backpressured, 2);
        assert_eq!(
            loader
                .submitted
                .iter()
                .map(|r| r.region_id)
                .collect::<Vec<_>>(),
            vec![1, 3]
        );
        assert_eq!(bridge.telemetry().in_flight, 2);
        assert_eq!(bridge.telemetry().queue_depth, 2);

        // While max_in_flight (2) is reached, next pump submits 0 even with fresh byte budget.
        let r1 = bridge.pump(&mut loader);
        assert_eq!((r1.pump.submitted, r1.bytes_submitted), (0, 0));

        // Complete both in-flight transfers -> regions 2 and 4 fit inside the 100B budget.
        loader.complete_all(None);
        let r2 = bridge.pump(&mut loader);
        assert_eq!((r2.pump.completed, r2.bytes_loaded), (2, 100));
        assert_eq!((r2.pump.submitted, r2.bytes_submitted), (2, 70));
        assert_eq!(bridge.telemetry().resident_regions, 2);
        assert_eq!(bridge.telemetry().resident_bytes, 100);
        assert!(bridge.is_mesh_resident(MeshId(1)));
        assert!(bridge.is_mesh_resident(MeshId(3)));
        assert!(!bridge.is_mesh_resident(MeshId(2)));

        loader.complete_all(None);
        let r3 = bridge.pump(&mut loader);
        assert_eq!((r3.pump.completed, r3.bytes_loaded), (2, 70));
        let tel = bridge.telemetry();
        assert_eq!(tel.bytes_loaded_total, 170);
        assert_eq!(tel.faults_serviced, 4);
        assert_eq!(tel.resident_regions, 4);
        assert_eq!(tel.resident_bytes, 170);
        assert!(bridge.is_mesh_resident(MeshId(2)));
        assert!(bridge.is_mesh_resident(MeshId(4)));
    }

    #[test]
    fn bridge_drops_stale_epoch_and_version_completions() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        // (a) Superseding epoch while in flight: old completion must NOT mark new epoch resident.
        let k_ep1 = StreamingSlotKey::new(10, MeshId(100), 1, 0);
        let k_ep2 = StreamingSlotKey::new(10, MeshId(100), 2, 0);
        assert!(bridge.push_slot_fault(MeshId(100), 0, sized_req(10, 1, 50, 64)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert!(matches!(
            bridge.slot_status_for_key(k_ep1),
            Some(SlotResidencyStatus::InFlight { .. })
        ));

        // Epoch 2 arrives while epoch 1 is still in flight (newly queued -> returns true).
        assert!(bridge.push_slot_fault(MeshId(100), 0, sized_req(10, 2, 50, 128)));
        loader.complete_all(None);
        let r_stale = bridge.pump(&mut loader);
        assert_eq!(r_stale.stale_dropped, 1);
        assert_eq!(r_stale.pump.completed, 0);
        assert!(!bridge.is_resident(10));
        assert_eq!(bridge.telemetry().stale_completions_dropped, 1);
        assert_eq!(bridge.telemetry().bytes_loaded_total, 0);
        // Epoch 2 submitted right after stale epoch 1 drained.
        assert_eq!(r_stale.pump.submitted, 1);
        assert_eq!(loader.submitted[1].epoch, 2);

        loader.complete_all(None);
        let r_ep2 = bridge.pump(&mut loader);
        assert_eq!(r_ep2.pump.completed, 1);
        assert_eq!(bridge.resident_key(10), Some(k_ep2));
        assert_eq!(
            bridge.slot_status_for_key(k_ep2),
            Some(SlotResidencyStatus::Resident { bytes_loaded: 128 })
        );

        // (b) Same epoch, higher residency_version triggers reload (newly queued -> returns true)
        // and preserves old bytes until done.
        let k_ep2_v2 = StreamingSlotKey::new(10, MeshId(100), 2, 1);
        assert!(bridge.push_slot_fault(MeshId(100), 1, sized_req(10, 2, 60, 256)));
        assert_eq!(bridge.resident_key(10), Some(k_ep2));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(None);
        let r_v2 = bridge.pump(&mut loader);
        assert_eq!(r_v2.pump.completed, 1);
        assert_eq!(bridge.resident_key(10), Some(k_ep2_v2));
        assert_eq!(bridge.telemetry().resident_regions, 1);
        assert_eq!(bridge.telemetry().resident_bytes, 256);

        // (c) Invalidation while in flight + reload with identical (epoch, residency_version)
        // must still drop the pre-invalidation handle.
        assert!(bridge.invalidate_region(10));
        assert!(!bridge.is_resident(10));
        assert!(!bridge.is_mesh_resident(MeshId(100)));
        assert_eq!(bridge.telemetry().resident_bytes, 0);

        assert!(bridge.push_slot_fault(MeshId(100), 1, sized_req(10, 2, 60, 96)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert!(bridge.invalidate_region(10));
        loader.complete_all(None);
        let r_inv = bridge.pump(&mut loader);
        assert_eq!(r_inv.stale_dropped, 1);
        assert_eq!(r_inv.pump.completed, 0);
        assert!(!bridge.is_resident(10));

        // (d) Unknown handle completion from loader is cleanly dropped and counted.
        loader.ready.push(FaultLoadCompletion {
            handle: 9999,
            region_id: 10,
            epoch: 2,
            outcome: FaultLoadOutcome::Completed { bytes_loaded: 64 },
        });
        let r_unk = bridge.pump(&mut loader);
        assert_eq!(r_unk.stale_dropped, 1);
        assert_eq!(bridge.telemetry().stale_completions_dropped, 3);
    }

    #[test]
    fn bridge_retry_backoff_cap_prevents_busy_spin() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 4,
            max_retries: 2,
            base_backoff_frames: 2,
            max_backoff_frames: 8,
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);

        assert!(bridge.push_slot_fault(MeshId(7), 0, sized_req(7, 1, 50, 64)));

        // Frame 0: initial attempt submits (total attempts = 1).
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.fail_next(0xE01);
        // Frame 1: failure #1 -> retry #1 scheduled with delay 2 => ready at frame 3.
        let r1 = bridge.pump(&mut loader);
        assert_eq!((r1.pump.failed, r1.retries_scheduled, r1.retries_exhausted), (1, 1, 0));
        assert_eq!(r1.pump.submitted, 0);

        // Frame 2: still backing off (2 < 3).
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 0);

        // Frame 3: retry #1 submits (total attempts = 2).
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.fail_next(0xE02);
        // Frame 4: failure #2 -> retry #2 scheduled with delay 4 => ready at frame 8.
        let r4 = bridge.pump(&mut loader);
        assert_eq!((r4.pump.failed, r4.retries_scheduled, r4.retries_exhausted), (1, 1, 0));

        // Frames 5..=7: still backing off.
        for _ in 5..=7 {
            assert_eq!(bridge.pump(&mut loader).pump.submitted, 0);
        }

        // Frame 8: retry #2 submits (total attempts = 3).
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.fail_next(0xE03);
        // Frame 9: failure #3 exhausts max_retries=2 -> permanently Failed!
        let r9 = bridge.pump(&mut loader);
        assert_eq!((r9.pump.failed, r9.retries_scheduled, r9.retries_exhausted), (1, 0, 1));
        assert_eq!(
            bridge.slot_status(7),
            Some(SlotSnapshot {
                key: StreamingSlotKey::new(7, MeshId(7), 1, 0),
                status: SlotResidencyStatus::Failed {
                    error_code: 0xE03,
                    retries: 2,
                },
            })
        );

        // Subsequent frames + duplicate pushes MUST NOT busy-spin.
        for _ in 0..16 {
            assert!(!bridge.push_slot_fault(MeshId(7), 0, sized_req(7, 1, 99, 64)));
            assert_eq!(bridge.pump(&mut loader).pump.submitted, 0);
        }
        assert_eq!(loader.submitted.len(), 3);
        assert_eq!(bridge.telemetry().faults_failed, 3);

        // A strictly newer epoch resets retries (newly queued -> returns true) and succeeds cleanly.
        assert!(bridge.push_slot_fault(MeshId(7), 0, sized_req(7, 2, 50, 64)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert!(bridge.is_resident(7));
    }

    #[test]
    fn bridge_rejects_zero_byte_and_handles_queue_full_backpressure() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(1);

        // Zero-byte fault fails immediately without touching the loader or entering retry loop.
        assert!(!bridge.push_slot_fault(MeshId(55), 0, sized_req(55, 1, 90, 0)));
        assert_eq!(bridge.telemetry().faults_failed, 1);
        assert_eq!(
            bridge.slot_status(55),
            Some(SlotSnapshot {
                key: StreamingSlotKey::new(55, MeshId(55), 1, 0),
                status: SlotResidencyStatus::Failed {
                    error_code: FAULT_ERR_ZERO_BYTE_REQUEST,
                    retries: 0,
                },
            })
        );
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 0);

        // Full loader ring backpressures lower-priority fault in queue order.
        assert!(bridge.push_slot_fault(MeshId(1), 0, sized_req(1, 1, 80, 64)));
        assert!(bridge.push_slot_fault(MeshId(2), 0, sized_req(2, 1, 30, 64)));
        let r0 = bridge.pump(&mut loader);
        assert_eq!((r0.pump.submitted, r0.pump.backpressured), (1, 1));
        assert_eq!(loader.submitted[0].region_id, 1);

        // Zero-byte fault for an already-resident region must NOT corrupt valid residency.
        loader.complete_all(None);
        let r1 = bridge.pump(&mut loader);
        assert_eq!((r1.pump.completed, r1.pump.submitted), (1, 1));
        assert!(bridge.is_resident(1));
        assert!(!bridge.push_slot_fault(MeshId(1), 0, sized_req(1, 1, 99, 0)));
        assert!(bridge.is_resident(1));
        assert_eq!(bridge.telemetry().faults_failed, 2);

        // Duplicate fault coalescing.
        assert!(!bridge.push_slot_fault(MeshId(1), 0, sized_req(1, 1, 10, 64)));
        assert_eq!(bridge.pump(&mut loader).pump.deduplicated, 1);
    }

    #[test]
    fn bridge_p99_timing_ring_is_monotonic_and_evicts_old_spikes() {
        let mut ring = PumpTimingRing::default();
        let mut prev_p99 = 0u64;
        for sample in 1..=PUMP_TIMING_WINDOW as u64 {
            ring.record(sample * 10);
            assert!(ring.p99_ns() >= prev_p99);
            assert!(ring.p99_ns() <= ring.max_ns());
            prev_p99 = ring.p99_ns();
        }
        assert_eq!(ring.max_ns(), (PUMP_TIMING_WINDOW as u64) * 10);
        assert_eq!(ring.p99_ns(), 1_270);

        // After a full window of quiet 5ns samples, p99 drops while lifetime max stays monotonic.
        for _ in 0..PUMP_TIMING_WINDOW {
            ring.record(5);
        }
        assert_eq!(ring.p99_ns(), 5);
        assert_eq!(ring.max_ns(), (PUMP_TIMING_WINDOW as u64) * 10);
    }

    /// Checks that warm steady-state idle pumps preserve reusable buffer capacities
    /// (zero-alloc fast path) and keep telemetry consistent.
    #[test]
    fn bridge_steady_state_idle_pump_is_zero_alloc_and_records_telemetry() {
        let mut bridge = SceneFaultRingBridge::default();
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        // Prime one completed region so steady-state idle pump runs with warm state.
        assert!(bridge.push_slot_fault(MeshId(1), 0, sized_req(1, 1, 50, 64)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);

        let completions_cap = bridge.completions_buf.capacity();
        let deferred_cap = bridge.deferred_buf.capacity();
        for _ in 0..512 {
            let r = bridge.pump(&mut loader);
            assert_eq!(
                (r.pump.submitted, r.pump.completed, r.pump.backpressured),
                (0, 0, 0)
            );
            assert_eq!(bridge.completions_buf.capacity(), completions_cap);
            assert_eq!(bridge.deferred_buf.capacity(), deferred_cap);
        }
        let tel = bridge.telemetry();
        assert_eq!(tel.queue_depth, 0);
        assert_eq!(tel.in_flight, 0);
        assert_eq!(tel.resident_regions, 1);
        assert!(tel.p99_pump_ns <= tel.max_pump_ns);
    }

    #[test]
    fn bridge_older_zero_byte_request_preserves_newer_fault() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 4,
            max_retries: 1,
            base_backoff_frames: 2,
            max_backoff_frames: 4,
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);

        // (a) Queued epoch 2 must not be clobbered by malformed epoch 1 zero-byte request.
        let valid_ep2 = sized_req(10, 2, 50, 64);
        assert!(bridge.push_slot_fault(MeshId(10), 0, valid_ep2));
        assert!(!bridge.push_slot_fault(MeshId(10), 0, sized_req(10, 1, 99, 0)));
        assert_eq!(bridge.telemetry().faults_failed, 1);
        assert_eq!(bridge.telemetry().queue_depth, 1);
        assert_eq!(
            bridge.slot_status(10),
            Some(SlotSnapshot {
                key: StreamingSlotKey::new(10, MeshId(10), 2, 0),
                status: SlotResidencyStatus::Pending {
                    retry_count: 0,
                    next_retry_frame: 0,
                },
            })
        );

        // Frame 0: epoch 2 submits cleanly.
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(loader.submitted[0], valid_ep2);

        // (b) Epoch 2 waiting on retry backoff must survive older zero-byte request.
        loader.fail_next(0xE11);
        let r1 = bridge.pump(&mut loader);
        assert_eq!((r1.pump.failed, r1.retries_scheduled), (1, 1));
        assert!(!bridge.push_slot_fault(MeshId(10), 0, sized_req(10, 1, 99, 0)));
        assert_eq!(bridge.telemetry().faults_failed, 3);
        assert_eq!(bridge.telemetry().queue_depth, 1);
        assert_eq!(
            bridge.slot_status(10),
            Some(SlotSnapshot {
                key: StreamingSlotKey::new(10, MeshId(10), 2, 0),
                status: SlotResidencyStatus::Pending {
                    retry_count: 1,
                    next_retry_frame: 3,
                },
            })
        );
        // Frame 2 still backing off; frame 3 retries epoch 2.
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 0);
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(loader.submitted[1], valid_ep2);

        // (c) Exhausted epoch 2 failure must not be replaced by older zero-byte failure.
        loader.fail_next(0xE12);
        let r4 = bridge.pump(&mut loader);
        assert_eq!((r4.pump.failed, r4.retries_exhausted), (1, 1));
        assert!(!bridge.push_slot_fault(MeshId(10), 0, sized_req(10, 1, 99, 0)));
        assert_eq!(
            bridge.slot_status(10),
            Some(SlotSnapshot {
                key: StreamingSlotKey::new(10, MeshId(10), 2, 0),
                status: SlotResidencyStatus::Failed {
                    error_code: 0xE12,
                    retries: 1,
                },
            })
        );
    }

    #[test]
    fn bridge_coalesced_same_version_retry_uses_effective_request() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 4,
            max_retries: 2,
            base_backoff_frames: 1,
            max_backoff_frames: 4,
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);

        let initial = FaultLoadRequest {
            region_id: 20,
            storage_offset: 4096,
            byte_len: 64,
            epoch: 1,
            priority: 10,
        };
        let coalesced = FaultLoadRequest {
            region_id: 20,
            storage_offset: 8192,
            byte_len: 128,
            epoch: 1,
            priority: 50,
        };
        assert!(bridge.push_slot_fault(MeshId(20), 0, initial));
        assert!(!bridge.push_slot_fault(MeshId(20), 0, coalesced));

        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(loader.submitted[0], coalesced);

        loader.fail_next(0xE20);
        assert_eq!(bridge.pump(&mut loader).retries_scheduled, 1);
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(loader.submitted[1], coalesced);

        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert_eq!(
            bridge.slot_status_for_key(StreamingSlotKey::new(20, MeshId(20), 1, 0)),
            Some(SlotResidencyStatus::Resident { bytes_loaded: 128 })
        );
    }

    #[test]
    fn bridge_superseding_version_preserves_higher_queued_priority_on_retry() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 4,
            max_retries: 2,
            base_backoff_frames: 1,
            max_backoff_frames: 4,
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);

        assert!(bridge.push_slot_fault(
            MeshId(30),
            0,
            FaultLoadRequest {
                region_id: 30,
                storage_offset: 4096,
                byte_len: 64,
                epoch: 1,
                priority: 90,
            },
        ));
        assert!(!bridge.push_slot_fault(
            MeshId(30),
            0,
            FaultLoadRequest {
                region_id: 30,
                storage_offset: 8192,
                byte_len: 128,
                epoch: 2,
                priority: 20,
            },
        ));

        let expected = FaultLoadRequest {
            region_id: 30,
            storage_offset: 8192,
            byte_len: 128,
            epoch: 2,
            priority: 90,
        };
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(loader.submitted[0], expected);

        loader.fail_next(0xE30);
        assert_eq!(bridge.pump(&mut loader).retries_scheduled, 1);
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(loader.submitted[1], expected);
    }

    #[test]
    fn bridge_oversized_request_fails_deterministically_without_starving() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 100,
            max_in_flight: 4,
            max_retries: 2,
            base_backoff_frames: 1,
            max_backoff_frames: 4,
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);

        // Oversized high-priority request fails cleanly; smaller request proceeds immediately.
        assert!(bridge.push_slot_fault(MeshId(40), 0, sized_req(40, 1, 90, 200)));
        assert!(bridge.push_slot_fault(MeshId(41), 0, sized_req(41, 1, 10, 64)));
        let r0 = bridge.pump(&mut loader);
        assert_eq!((r0.pump.failed, r0.pump.submitted, r0.pump.backpressured), (1, 1, 0));
        assert_eq!(bridge.telemetry().faults_failed, 1);
        assert_eq!(bridge.telemetry().queue_depth, 0);
        assert_eq!(
            bridge.slot_status(40),
            Some(SlotSnapshot {
                key: StreamingSlotKey::new(40, MeshId(40), 1, 0),
                status: SlotResidencyStatus::Failed {
                    error_code: FAULT_ERR_EXCEEDS_FRAME_BUDGET,
                    retries: 0,
                },
            })
        );
        assert_eq!(loader.submitted[0].region_id, 41);

        // Subsequent duplicate pushes and pumps must not retry or busy-spin.
        assert!(!bridge.push_slot_fault(MeshId(40), 0, sized_req(40, 1, 99, 200)));
        let r1 = bridge.pump(&mut loader);
        assert_eq!((r1.pump.submitted, r1.pump.failed), (0, 0));

        // Oversized newer epoch fails without corrupting an already-resident older epoch.
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert!(bridge.is_resident(41));
        assert!(bridge.push_slot_fault(MeshId(41), 0, sized_req(41, 2, 50, 200)));
        let r2 = bridge.pump(&mut loader);
        assert_eq!((r2.pump.failed, r2.pump.submitted), (1, 0));
        assert!(bridge.is_resident(41));
        assert_eq!(bridge.resident_key(41), Some(StreamingSlotKey::new(41, MeshId(41), 1, 0)));
        assert_eq!(bridge.telemetry().faults_failed, 2);
    }

    #[test]
    fn bridge_evicts_lru_deterministically_to_meet_byte_budget() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        // Load regions 10, 20, 30, 40 at 100 bytes each (total = 400 bytes).
        for id in [40u64, 20, 10, 30] {
            assert!(bridge.push_slot_fault(MeshId(id), 0, sized_req(id, 1, 50, 100)));
        }
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 4);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 4);
        assert_eq!(bridge.resident_bytes_total(), 400);

        // Non-resident touch returns false.
        assert!(!bridge.touch_region(999, 10));

        // Touch order:
        // - regions 20 & 40 tie at frame 3 (tie-break: 20 evicted before 40)
        // - region 10 touched at frame 5 (also ignores out-of-order older touch frame 1)
        // - region 30 touched at frame 7
        assert!(bridge.touch_region(20, 3));
        assert!(bridge.touch_region(40, 3));
        assert!(bridge.touch_region(10, 5));
        assert!(bridge.touch_region(10, 1));
        assert!(bridge.touch_region(30, 7));

        // Budget 150B requires evicting 3 regions (20, 40, then 10) -> 100B remaining.
        let mut evicted = Vec::new();
        let bytes_evicted = bridge.evict_lru_under_budget(150, 10, &mut evicted);
        assert_eq!(bytes_evicted, 300);
        assert_eq!(evicted, vec![20, 40, 10]);
        assert_eq!(bridge.resident_bytes_total(), 100);
        assert!(!bridge.is_resident(20) && !bridge.is_mesh_resident(MeshId(20)));
        assert!(!bridge.is_resident(40) && !bridge.is_mesh_resident(MeshId(40)));
        assert!(!bridge.is_resident(10) && !bridge.is_mesh_resident(MeshId(10)));
        assert!(bridge.is_resident(30) && bridge.is_mesh_resident(MeshId(30)));

        let tel = bridge.telemetry();
        assert_eq!(tel.evictions_total, 3);
        assert_eq!(tel.bytes_evicted_total, 300);
        assert_eq!(tel.resident_regions, 1);
        assert_eq!(tel.resident_bytes, 100);

        // Already under budget -> no-op.
        let mut none_evicted = Vec::new();
        assert_eq!(bridge.evict_lru_under_budget(150, 10, &mut none_evicted), 0);
        assert!(none_evicted.is_empty());
    }

    #[test]
    fn bridge_eviction_pins_active_frame_regions_and_skips_in_flight() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        // Load regions 1 (cold), 2 (active-frame pinned), 3 (in-flight only, not resident).
        assert!(bridge.push_slot_fault(MeshId(1), 0, sized_req(1, 1, 50, 128)));
        assert!(bridge.push_slot_fault(MeshId(2), 0, sized_req(2, 1, 50, 128)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 2);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 2);

        // Frame 2: submit region 3 (stays in-flight) and pin region 2 at frame 5.
        assert!(bridge.push_slot_fault(MeshId(3), 0, sized_req(3, 1, 50, 128)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert!(bridge.touch_region(1, 4));
        assert!(bridge.touch_region(2, 5));

        // Evict with min_keep_frame = 5 and budget = 0: only region 1 is eligible.
        let mut evicted = Vec::new();
        let bytes = bridge.evict_lru_under_budget(0, 5, &mut evicted);
        assert_eq!(bytes, 128);
        assert_eq!(evicted, vec![1]);
        assert!(!bridge.is_resident(1));
        assert!(bridge.is_resident(2));
        assert_eq!(bridge.resident_bytes_total(), 128);
        assert_eq!(bridge.telemetry().in_flight, 1);

        // Completing region 3 still works cleanly.
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert!(bridge.is_resident(3));
        assert_eq!(bridge.resident_bytes_total(), 256);
    }

    #[test]
    fn bridge_evicted_region_refaults_cleanly_without_stale_corruption() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        let k_ep1 = StreamingSlotKey::new(7, MeshId(70), 1, 0);
        assert!(bridge.push_slot_fault(MeshId(70), 0, sized_req(7, 1, 50, 100)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert_eq!(bridge.resident_key(7), Some(k_ep1));

        // Evict region 7 completely.
        let mut evicted = Vec::new();
        assert_eq!(bridge.evict_lru_under_budget(0, 100, &mut evicted), 100);
        assert_eq!(evicted, vec![7]);
        assert_eq!(bridge.resident_key(7), None);
        assert!(!bridge.is_resident(7));
        assert!(!bridge.is_mesh_resident(MeshId(70)));
        assert_eq!(bridge.slot_status(7), None);

        // Re-faulting the exact same (epoch, residency_version) succeeds cleanly.
        assert!(bridge.push_slot_fault(MeshId(70), 0, sized_req(7, 1, 50, 100)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(Some(80));
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert_eq!(bridge.resident_key(7), Some(k_ep1));
        assert_eq!(bridge.resident_bytes_total(), 80);
        assert!(bridge.is_mesh_resident(MeshId(70)));
        assert_eq!(bridge.telemetry().resident_regions, 1);
        assert_eq!(bridge.telemetry().evictions_total, 1);
        assert_eq!(bridge.telemetry().bytes_evicted_total, 100);
    }

    #[test]
    fn bridge_evicting_region_with_in_flight_replacement_preserves_replacement() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        let k_ep1 = StreamingSlotKey::new(15, MeshId(150), 1, 0);
        let k_ep2 = StreamingSlotKey::new(15, MeshId(150), 2, 0);
        assert!(bridge.push_slot_fault(MeshId(150), 0, sized_req(15, 1, 50, 128)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert_eq!(bridge.resident_key(15), Some(k_ep1));
        assert_eq!(bridge.resident_bytes_total(), 128);

        // Start newer epoch 2 replacement while epoch 1 remains resident.
        assert!(bridge.push_slot_fault(MeshId(150), 0, sized_req(15, 2, 50, 256)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(bridge.telemetry().in_flight, 1);

        // Evict old resident epoch 1 under tight budget; replacement epoch 2 stays in-flight!
        let mut evicted = Vec::new();
        assert_eq!(bridge.evict_lru_under_budget(0, 100, &mut evicted), 128);
        assert_eq!(evicted, vec![15]);
        assert!(!bridge.is_resident(15));
        assert_eq!(bridge.resident_key(15), None);
        assert!(!bridge.is_mesh_resident(MeshId(150)));
        assert_eq!(bridge.resident_bytes_total(), 0);
        assert_eq!(bridge.telemetry().in_flight, 1);
        assert!(matches!(
            bridge.slot_status_for_key(k_ep2),
            Some(SlotResidencyStatus::InFlight { .. })
        ));

        // Re-entrant eviction is a strict no-op and leaves the replacement transfer untouched.
        let mut evicted_again = Vec::new();
        assert_eq!(
            bridge.evict_lru_under_budget(0, 100, &mut evicted_again),
            0
        );
        assert!(evicted_again.is_empty());
        assert_eq!(bridge.telemetry().in_flight, 1);

        // Replacement epoch 2 completes cleanly and restores residency.
        loader.complete_all(None);
        let r_done = bridge.pump(&mut loader);
        assert_eq!((r_done.pump.completed, r_done.stale_dropped), (1, 0));
        assert_eq!(bridge.resident_key(15), Some(k_ep2));
        assert!(bridge.is_resident(15));
        assert!(bridge.is_mesh_resident(MeshId(150)));
        assert_eq!(bridge.resident_bytes_total(), 256);
        assert_eq!(bridge.telemetry().resident_regions, 1);
    }

    #[test]
    fn bridge_eviction_clears_resident_status_on_defensive_pending_newer_slot() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        let k_ep1 = StreamingSlotKey::new(21, MeshId(210), 1, 0);
        let k_ep2 = StreamingSlotKey::new(21, MeshId(210), 2, 0);
        assert!(bridge.push_slot_fault(MeshId(210), 0, sized_req(21, 1, 50, 128)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert_eq!(bridge.resident_key(21), Some(k_ep1));

        // Simulate defensive invariant case: desired key is strictly newer and unexhausted
        // with no in-flight or queued entry while status is still `Resident`.
        let slot = bridge.slots.get_mut(&21).expect("slot exists");
        slot.desired_key = k_ep2;
        slot.exhausted = false;
        slot.status = SlotResidencyStatus::Resident { bytes_loaded: 128 };

        let mut evicted = Vec::new();
        assert_eq!(bridge.evict_lru_under_budget(0, 100, &mut evicted), 128);
        assert_eq!(evicted, vec![21]);
        assert!(!bridge.is_resident(21));
        assert_eq!(bridge.resident_key(21), None);
        assert_eq!(
            bridge.slot_status_for_key(k_ep2),
            Some(SlotResidencyStatus::Pending {
                retry_count: 0,
                next_retry_frame: 0,
            })
        );
    }

    #[test]
    fn bridge_tracks_pending_residency_version_for_same_epoch_in_flight_dedup() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 8,
            ..Default::default()
        });
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(8);

        let k_v3 = StreamingSlotKey::new(19, MeshId(190), 2, 3);
        assert!(bridge.push_slot_fault(MeshId(190), 3, sized_req(19, 2, 50, 128)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert_eq!(
            bridge
                .queue
                .regions
                .get(&19)
                .map(|s| (s.pending_epoch, s.pending_residency_version)),
            Some((2, 3))
        );

        // Inject a queued duplicate for the exact in-flight `(epoch=2, residency_version=3)`:
        // pump must deduplicate it rather than deferring because `(2, 3) > (2, 0)`.
        bridge.queue.push_fault(sized_req(19, 2, 60, 128));
        let r_dup = bridge.pump(&mut loader);
        assert_eq!(r_dup.pump.deduplicated, 1);
        assert_eq!(r_dup.pump.backpressured, 0);
        assert_eq!(r_dup.pump.submitted, 0);

        loader.complete_all(None);
        let r_done = bridge.pump(&mut loader);
        assert_eq!((r_done.pump.completed, r_done.stale_dropped), (1, 0));
        assert_eq!(bridge.resident_key(19), Some(k_v3));
        assert_eq!(
            bridge
                .queue
                .regions
                .get(&19)
                .map(|s| s.pending_residency_version),
            Some(0)
        );
    }

    #[test]
    fn fault_ring_stats_hits_misses_evictions_and_bounded_backpressure() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 256,
            max_in_flight: 4,
            max_retries: 2,
            base_backoff_frames: 1,
            max_backoff_frames: 4,
        })
        .with_vram_budget(256)
        .with_max_queued_faults(2);
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);

        // Queue capacity = 2: regions 1 (prio 10) and 2 (prio 30) fill the ring.
        assert_eq!(
            bridge.access_or_fault(MeshId(1), 0, sized_req(1, 1, 10, 128), 0),
            TileAccessOutcome::MissQueued
        );
        assert_eq!(
            bridge.access_or_fault(MeshId(2), 0, sized_req(2, 1, 30, 128), 0),
            TileAccessOutcome::MissQueued
        );
        // Lower-priority region 3 (prio 5) is explicitly dropped under backpressure (no silent swallow).
        assert_eq!(
            bridge.access_or_fault(MeshId(3), 0, sized_req(3, 1, 5, 128), 0),
            TileAccessOutcome::DroppedBackpressure
        );
        // Higher-priority region 4 (prio 80) deterministically displaces lowest-priority region 1 (prio 10).
        assert_eq!(
            bridge.access_or_fault(MeshId(4), 0, sized_req(4, 1, 80, 128), 0),
            TileAccessOutcome::MissQueued
        );
        let s0 = bridge.stats();
        assert_eq!(s0.misses, 4);
        assert_eq!(s0.queue_drops, 2);
        assert_eq!(s0.drops, 2);
        assert_eq!(s0.queue_depth, 2);

        // Pump & complete regions 4 and 2 (256 B total = exact VRAM budget).
        let mut evicted = Vec::new();
        let r0 = bridge.pump_with_budget(&mut loader, 0, &mut evicted);
        assert_eq!(r0.pump.submitted, 2);
        loader.complete_all(None);
        let r1 = bridge.pump_with_budget(&mut loader, 1, &mut evicted);
        assert_eq!(r1.pump.completed, 2);
        assert!(evicted.is_empty());

        // Access hits on resident regions 2 (frame 2) and 4 (frame 5 -> newer LRU).
        assert_eq!(
            bridge.access_or_fault(MeshId(2), 0, sized_req(2, 1, 30, 128), 2),
            TileAccessOutcome::Hit { bytes_loaded: 128 }
        );
        assert_eq!(
            bridge.access_or_fault(MeshId(4), 0, sized_req(4, 1, 80, 128), 5),
            TileAccessOutcome::Hit { bytes_loaded: 128 }
        );

        // Page in region 5 (128 B): total becomes 384 B > 256 B budget, so cold region 2
        // (last_used=2 < min_keep_frame=5) is deterministically LRU-evicted.
        assert_eq!(
            bridge.access_or_fault(MeshId(5), 0, sized_req(5, 1, 60, 128), 5),
            TileAccessOutcome::MissQueued
        );
        let _ = bridge.pump_with_budget(&mut loader, 5, &mut evicted);
        loader.complete_all(None);
        let _ = bridge.pump_with_budget(&mut loader, 5, &mut evicted);
        assert_eq!(evicted, vec![2]);

        let s_final = bridge.stats();
        assert_eq!(s_final.hits, 2);
        assert_eq!(s_final.misses, 5);
        assert_eq!(s_final.evictions, 1);
        assert_eq!(s_final.bytes_resident, 256);
        assert_eq!(s_final.bytes_evicted, 128);
        assert_eq!(s_final.queue_drops, 2);
        assert_eq!(s_final.drops, 2);
    }

    #[test]
    fn fault_ring_deterministic_replay_is_bit_exact_and_zero_alloc() {
        #[derive(Clone, Copy)]
        enum ReplayOp {
            Access { rid: u64, epoch: u32, prio: u32, bytes: u64, frame: u64 },
            Pump { min_keep_frame: u64 },
            CompleteAll,
            FailNext(u32),
            Invalidate(u64),
        }

        let script = [
            ReplayOp::Access { rid: 1, epoch: 1, prio: 40, bytes: 100, frame: 0 },
            ReplayOp::Access { rid: 2, epoch: 1, prio: 90, bytes: 100, frame: 0 },
            ReplayOp::Access { rid: 3, epoch: 1, prio: 20, bytes: 100, frame: 0 },
            ReplayOp::Access { rid: 4, epoch: 1, prio: 70, bytes: 100, frame: 0 },
            ReplayOp::Pump { min_keep_frame: 0 },
            ReplayOp::FailNext(0xE99),
            ReplayOp::CompleteAll,
            ReplayOp::Pump { min_keep_frame: 1 },
            ReplayOp::Access { rid: 2, epoch: 1, prio: 90, bytes: 100, frame: 2 },
            ReplayOp::Access { rid: 5, epoch: 1, prio: 85, bytes: 100, frame: 2 },
            ReplayOp::Pump { min_keep_frame: 2 },
            ReplayOp::CompleteAll,
            ReplayOp::Pump { min_keep_frame: 2 },
            ReplayOp::Invalidate(4),
            ReplayOp::Access { rid: 6, epoch: 1, prio: 60, bytes: 100, frame: 4 },
            ReplayOp::Pump { min_keep_frame: 4 },
            ReplayOp::CompleteAll,
            ReplayOp::Pump { min_keep_frame: 4 },
        ];

        let run_replay = || {
            let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
                max_bytes_per_frame: 200,
                max_in_flight: 3,
                max_retries: 1,
                base_backoff_frames: 1,
                max_backoff_frames: 4,
            })
            .with_vram_budget(200)
            .with_max_queued_faults(3);
            let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);
            let mut outcomes = Vec::new();
            let mut evicted = Vec::new();
            for &op in &script {
                match op {
                    ReplayOp::Access { rid, epoch, prio, bytes, frame } => {
                        outcomes.push(bridge.access_or_fault(
                            MeshId(rid),
                            0,
                            sized_req(rid, epoch, prio, bytes),
                            frame,
                        ));
                    }
                    ReplayOp::Pump { min_keep_frame } => {
                        let _ = bridge.pump_with_budget(&mut loader, min_keep_frame, &mut evicted);
                    }
                    ReplayOp::CompleteAll => loader.complete_all(None),
                    ReplayOp::FailNext(code) => loader.fail_next(code),
                    ReplayOp::Invalidate(rid) => {
                        let _ = bridge.invalidate_region(rid);
                    }
                }
            }
            // Verify steady-state zero-alloc capacity stability across pump_with_budget + DemandFaultQueue.
            let comp_cap = bridge.completions_buf.capacity();
            let def_cap = bridge.deferred_buf.capacity();
            let ev_cap = bridge.evict_candidates_buf.capacity();
            let mut scratch_evicted = Vec::with_capacity(8);
            for _ in 0..64 {
                scratch_evicted.clear();
                let _ = bridge.pump_with_budget(&mut loader, 100, &mut scratch_evicted);
                assert_eq!(bridge.completions_buf.capacity(), comp_cap);
                assert_eq!(bridge.deferred_buf.capacity(), def_cap);
                assert_eq!(bridge.evict_candidates_buf.capacity(), ev_cap);
            }
            let resident: Vec<u64> = (1..=6u64).filter(|&id| bridge.is_resident(id)).collect();
            (outcomes, evicted, resident, bridge.stats())
        };

        let run_a = run_replay();
        let run_b = run_replay();
        assert_eq!(run_a, run_b, "deterministic replay must be bit-exact across runs");
        assert!(run_a.3.bytes_resident <= 200);
        assert!(run_a.3.evictions >= 1);
    }

    #[test]
    fn fault_storage_pager_traits_separate_native_mmap_and_sexos_syscall90() {
        // 1. Unbound native & SexOS pagers must explicitly report UnsupportedBackend (zero fake I/O).
        let mut unbound_native = UnboundNativeSsdMmapPager;
        assert_eq!(
            unbound_native.capabilities().backend,
            FaultStorageBackendKind::NativeSsdMmap
        );
        assert!(matches!(
            unbound_native.submit_mmap_region(sized_req(1, 1, 10, 4096)),
            Err(FaultStorageContractError::UnsupportedBackend {
                backend: FaultStorageBackendKind::NativeSsdMmap,
                ..
            })
        ));
        assert_eq!(
            unbound_native.submit(sized_req(1, 1, 10, 4096)),
            Err(FaultLoadSubmitError::Rejected {
                code: FAULT_ERR_BACKEND_UNSUPPORTED,
            })
        );

        let mut unbound_s90 = UnboundSexOsSyscall90Pager;
        assert_eq!(UnboundSexOsSyscall90Pager::SYSCALL_NR, 90);
        assert_eq!(
            unbound_s90.capabilities().backend,
            FaultStorageBackendKind::SexOsSyscall90Direct
        );
        let desc = Syscall90PageDescriptor::from_request(sized_req(2, 1, 50, 4096), 8192);
        assert!(matches!(
            unbound_s90.submit_syscall90_dma(desc),
            Err(FaultStorageContractError::UnsupportedBackend {
                backend: FaultStorageBackendKind::SexOsSyscall90Direct,
                ..
            })
        ));

        // 2. Bound test implementations verify alignment, zero-byte, and max-transfer validation.
        struct MockNativeMmap(InMemoryAsyncFaultLoader);
        impl GeometryFaultLoader for MockNativeMmap {
            fn submit(&mut self, request: FaultLoadRequest) -> Result<u64, FaultLoadSubmitError> {
                self.0.submit(request)
            }
            fn poll_completions(&mut self, out: &mut Vec<FaultLoadCompletion>) {
                self.0.poll_completions(out);
            }
        }
        impl NativeSsdMmapPager for MockNativeMmap {
            fn capabilities(&self) -> FaultStorageCapabilities {
                FaultStorageCapabilities {
                    backend: FaultStorageBackendKind::NativeSsdMmap,
                    max_queue_depth: 4,
                    max_transfer_bytes: 64 * 1024,
                    alignment_bytes: 4096,
                    supports_zero_copy_vram_dma: false,
                }
            }
        }

        struct MockSexOsS90 {
            inner: InMemoryAsyncFaultLoader,
            submitted_descriptors: Vec<Syscall90PageDescriptor>,
        }
        impl GeometryFaultLoader for MockSexOsS90 {
            fn submit(&mut self, request: FaultLoadRequest) -> Result<u64, FaultLoadSubmitError> {
                self.inner.submit(request)
            }
            fn poll_completions(&mut self, out: &mut Vec<FaultLoadCompletion>) {
                self.inner.poll_completions(out);
            }
        }
        impl SexOsSyscall90Pager for MockSexOsS90 {
            fn capabilities(&self) -> FaultStorageCapabilities {
                FaultStorageCapabilities {
                    backend: FaultStorageBackendKind::SexOsSyscall90Direct,
                    max_queue_depth: 4,
                    max_transfer_bytes: 64 * 1024,
                    alignment_bytes: 4096,
                    supports_zero_copy_vram_dma: true,
                }
            }
            fn submit_syscall90_descriptor(
                &mut self,
                descriptor: Syscall90PageDescriptor,
            ) -> Result<u64, FaultLoadSubmitError> {
                self.submitted_descriptors.push(descriptor);
                self.inner.submit(descriptor.as_fault_request())
            }
        }

        let mut native = MockNativeMmap(InMemoryAsyncFaultLoader::with_capacity(4));
        assert_eq!(
            native.submit_mmap_region(FaultLoadRequest {
                region_id: 1,
                storage_offset: 123,
                byte_len: 4096,
                epoch: 1,
                priority: 10,
            }),
            Err(FaultStorageContractError::UnalignedOffset {
                offset: 123,
                alignment: 4096,
            })
        );
        assert_eq!(
            native.submit_mmap_region(sized_req(1, 1, 10, 0)),
            Err(FaultStorageContractError::ZeroByteTransfer)
        );
        assert_eq!(
            native.submit_mmap_region(sized_req(1, 1, 10, 128 * 1024)),
            Err(FaultStorageContractError::TransferTooLarge {
                byte_len: 128 * 1024,
                max_bytes: 64 * 1024,
            })
        );
        assert_eq!(native.submit_mmap_region(sized_req(1, 1, 10, 4096)), Ok(1));

        let mut s90 = MockSexOsS90 {
            inner: InMemoryAsyncFaultLoader::with_capacity(4),
            submitted_descriptors: Vec::new(),
        };
        assert_eq!(
            s90.submit_syscall90_dma(Syscall90PageDescriptor::from_request(
                sized_req(2, 1, 50, 4096),
                512,
            )),
            Err(FaultStorageContractError::UnalignedOffset {
                offset: 512,
                alignment: 4096,
            })
        );
        let expected_desc = Syscall90PageDescriptor::from_request(sized_req(2, 1, 50, 4096), 16_384);
        assert_eq!(s90.submit_syscall90_dma(expected_desc), Ok(1));
        assert_eq!(s90.submitted_descriptors, vec![expected_desc]);
        assert_eq!(s90.submitted_descriptors[0].vram_ring_offset, 16_384);
    }

    #[test]
    fn fault_ring_backpressure_preserves_in_flight_slot_and_caps_same_version_requeue() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 4,
            max_retries: 2,
            base_backoff_frames: 2,
            max_backoff_frames: 8,
        })
        .with_max_queued_faults(1);
        let mut loader = InMemoryAsyncFaultLoader::with_capacity(4);

        // Case 1: Region 10 is actively in-flight at epoch 1, then superseded by queued epoch 2
        // (status becomes Pending while queue.regions[&10].in_flight stays true). Displacing
        // that queued epoch 2 with higher-priority region 20 must NOT remove region 10's slot
        // or orphan its in-flight handle.
        assert!(bridge.push_slot_fault(MeshId(10), 0, sized_req(10, 1, 20, 128)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        assert!(bridge.push_slot_fault(MeshId(10), 0, sized_req(10, 2, 10, 128)));
        assert_eq!(bridge.stats().queue_depth, 1);

        // Higher-priority region 20 displaces region 10's queued epoch 2.
        assert!(bridge.push_slot_fault(MeshId(20), 0, sized_req(20, 1, 90, 128)));
        assert_eq!(bridge.stats().queue_depth, 1);
        assert_eq!(bridge.stats().queue_drops, 1);
        // Region 10's slot must still exist with InFlight status for epoch 1!
        assert!(matches!(
            bridge.slot_status(10),
            Some(SlotSnapshot {
                key,
                status: SlotResidencyStatus::InFlight { .. },
            }) if key == StreamingSlotKey::new(10, MeshId(10), 1, 0)
        ));
        // Completing the stale epoch 1 handle drains cleanly without panics or leaks.
        loader.complete_all(None);
        let r_stale = bridge.pump(&mut loader);
        assert_eq!(r_stale.stale_dropped, 1);
        assert_eq!(r_stale.pump.submitted, 1); // region 20 submits cleanly
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert!(bridge.is_resident(20));

        // Case 2: Equal-version re-queue on an existing non-queued, non-resident, non-in-flight,
        // non-exhausted slot must respect `max_queued_faults == 1` (never exceed cap!).
        let k_ep1 = StreamingSlotKey::new(30, MeshId(30), 1, 0);
        let k_ep2 = StreamingSlotKey::new(30, MeshId(30), 2, 0);
        assert!(bridge.push_slot_fault(MeshId(30), 0, sized_req(30, 1, 50, 128)));
        assert_eq!(bridge.pump(&mut loader).pump.submitted, 1);
        loader.complete_all(None);
        assert_eq!(bridge.pump(&mut loader).pump.completed, 1);
        assert_eq!(bridge.resident_key(30), Some(k_ep1));

        // Create defensive non-queued, non-exhausted Pending slot at epoch 2 (same pattern as
        // eviction on a defensive pending-newer slot) while queue is already full with region 40.
        let slot30 = bridge.slots.get_mut(&30).expect("slot 30 exists");
        slot30.desired_key = k_ep2;
        slot30.resident_key = None;
        slot30.exhausted = false;
        slot30.status = SlotResidencyStatus::Pending {
            retry_count: 1,
            next_retry_frame: 100,
        };
        assert!(bridge.push_slot_fault(MeshId(40), 0, sized_req(40, 1, 80, 128)));
        assert_eq!(bridge.stats().queue_depth, 1);

        // Lower-priority equal-version re-queue for region 30 must be dropped by cap (queue stays 1).
        assert!(!bridge.push_slot_fault(MeshId(30), 0, sized_req(30, 2, 20, 128)));
        assert_eq!(bridge.stats().queue_depth, 1);
        assert_eq!(bridge.stats().queue_drops, 2);

        // Higher-priority equal-version re-queue for region 30 displaces region 40 (queue stays 1).
        assert!(bridge.push_slot_fault(MeshId(30), 0, sized_req(30, 2, 95, 128)));
        assert_eq!(bridge.stats().queue_depth, 1);
        assert_eq!(bridge.stats().queue_drops, 3);

        // Case 3: Retry re-enqueue in handle_transfer_failure must respect max_queued_faults == 1.
        let mut retry_bridge = SceneFaultRingBridge::new(FaultBridgeConfig {
            max_bytes_per_frame: 1024,
            max_in_flight: 1,
            max_retries: 2,
            base_backoff_frames: 1,
            max_backoff_frames: 4,
        })
        .with_max_queued_faults(1);
        let mut retry_loader = InMemoryAsyncFaultLoader::with_capacity(1);
        // Submit low-priority region 50 (prio 10), then saturate queue with high-priority region 51 (prio 90).
        assert!(retry_bridge.push_slot_fault(MeshId(50), 0, sized_req(50, 1, 10, 128)));
        assert_eq!(retry_bridge.pump(&mut retry_loader).pump.submitted, 1);
        assert!(retry_bridge.push_slot_fault(MeshId(51), 0, sized_req(51, 1, 90, 128)));
        assert_eq!(retry_bridge.stats().queue_depth, 1);
        // Region 50 fails while queue is full with higher-priority region 51: retry must be dropped
        // under backpressure (queue_depth stays <= 1, queue_drops increments!).
        retry_loader.fail_next(0xE50);
        let r_fail = retry_bridge.pump(&mut retry_loader);
        assert_eq!(r_fail.pump.failed, 1);
        assert_eq!(r_fail.retries_scheduled, 0);
        assert!(retry_bridge.stats().queue_depth <= 1);
        assert_eq!(retry_bridge.stats().queue_drops, 1);

        // Case 4: Repeated victim displacement under stalled loader compacts queue.heap (bounded growth).
        let mut heap_bridge = SceneFaultRingBridge::new(FaultBridgeConfig::default())
            .with_max_queued_faults(1);
        for i in 1..=200u64 {
            assert!(heap_bridge.push_slot_fault(MeshId(i), 0, sized_req(i, 1, i as u32, 64)));
        }
        assert_eq!(heap_bridge.stats().queue_depth, 1);
        assert_eq!(heap_bridge.stats().queue_drops, 199);
        assert!(
            heap_bridge.queue.heap.len() <= 17,
            "stale HeapItems must be compacted (got len={})",
            heap_bridge.queue.heap.len()
        );
    }

    #[test]
    fn fault_ring_priority_bumps_compact_stale_heap_items() {
        let mut bridge = SceneFaultRingBridge::new(FaultBridgeConfig::default())
            .with_max_queued_faults(1);

        // Seed region 7 at epoch 10, prio 1.
        assert!(bridge.push_slot_fault(MeshId(7), 0, sized_req(7, 10, 1, 64)));

        // 1. Older-version priority bumps (epoch 5 < desired epoch 10).
        for p in 2..=100u32 {
            assert!(!bridge.push_slot_fault(MeshId(7), 0, sized_req(7, 5, p, 64)));
        }
        assert_eq!(bridge.stats().queue_depth, 1);
        assert!(
            bridge.queue.heap.len() <= 16,
            "older-version priority bumps must compact queue.heap (got len={})",
            bridge.queue.heap.len()
        );

        // 2. Equal-version priority bumps (epoch 10 == desired epoch 10).
        for p in 101..=200u32 {
            assert!(!bridge.push_slot_fault(MeshId(7), 0, sized_req(7, 10, p, 64)));
        }
        assert_eq!(bridge.stats().queue_depth, 1);
        assert!(
            bridge.queue.heap.len() <= 16,
            "equal-version priority bumps must compact queue.heap (got len={})",
            bridge.queue.heap.len()
        );

        // 3. Strictly newer-version priority bumps (epoch 11..=210 > desired epoch).
        for (idx, epoch) in (11..=210u32).enumerate() {
            let p = 201 + idx as u32;
            assert!(!bridge.push_slot_fault(MeshId(7), 0, sized_req(7, epoch, p, 64)));
        }
        assert_eq!(bridge.stats().queue_depth, 1);
        assert!(
            bridge.queue.heap.len() <= 16,
            "newer-version priority bumps must compact queue.heap (got len={})",
            bridge.queue.heap.len()
        );

        let (popped, _) = bridge.queue.pop_next().expect("queued item survives compaction");
        assert_eq!(popped.region_id, 7);
        assert_eq!(popped.epoch, 210);
        assert_eq!(popped.priority, 400);
        assert!(bridge.queue.pop_next().is_none());
    }
}
