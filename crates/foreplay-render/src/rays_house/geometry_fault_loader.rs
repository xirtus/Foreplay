// SPDX-License-Identifier: MPL-2.0
//! Minimal, non-blocking SSD-to-VRAM geometry demand-fault contract
//! (`foreplay-render::rays_house::geometry_fault_loader`).

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use thiserror::Error;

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

/// Non-blocking contract connecting [`DemandFaultQueue`] to an async SSD-to-VRAM
/// geometry loader (e.g., DirectStorage, `io_uring`, Metal IO, or custom ring DMA).
pub trait GeometryFaultLoader {
    /// Submit one geometry load request without blocking, returning an opaque handle.
    fn submit(&mut self, request: FaultLoadRequest) -> Result<u64, FaultLoadSubmitError>;

    /// Drain already-finished async transfer completions into `out` without blocking.
    fn poll_completions(&mut self, out: &mut Vec<FaultLoadCompletion>);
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
                let s = *seq;
                self.heap.push(HeapItem {
                    priority: existing.priority,
                    seq: s,
                    region_id: request.region_id,
                });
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

        let mut completions = Vec::new();
        loader.poll_completions(&mut completions);
        for completion in completions {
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

        let mut deferred = Vec::new();
        while report.submitted < max_requests_per_frame {
            let Some((req, seq)) = self.pop_next() else {
                break;
            };
            let existing = self.regions.get(&req.region_id).copied();
            if let Some(s) = existing {
                if s.in_flight {
                    if s.stale_in_flight || req.epoch > s.pending_epoch {
                        deferred.push((req, seq));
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
        for (req, seq) in deferred {
            self.queued.insert(req.region_id, (req, seq));
            self.heap.push(HeapItem {
                priority: req.priority,
                seq,
                region_id: req.region_id,
            });
        }

        report.backpressured = self.queued.len();
        report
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
}
