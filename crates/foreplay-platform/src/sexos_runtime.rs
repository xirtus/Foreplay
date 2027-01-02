//! Non-POSIX SexOS runtime primitives: deterministic core pinning, `PDX_CALL_WAIT` partner
//! domain handoff, Syscall 90 GPUDirect NVMe-to-BAR1 lending, and user-mode HID polling rings.
//!
//! Every primitive provides a zero-syscall / zero-bounce SexOS fast-path when running on
//! [`HostTarget::SexOsSilkUserspace`] and a deterministic portable fallback for desktop,
//! handheld, and WebGPU hosts — with zero `unsafe` code and zero per-frame heap allocations
//! on hot paths.

use crate::{HostTarget, MAX_RING_CAPACITY};
use thiserror::Error;

fn clamp_ring_capacity(capacity: usize) -> usize {
    capacity
        .clamp(8, MAX_RING_CAPACITY)
        .checked_next_power_of_two()
        .unwrap_or(MAX_RING_CAPACITY)
}

/// SexOS GPUDirect BAR1 page granularity (64 KiB).
pub const GPUDIRECT_PAGE_BYTES: u64 = 65_536;

/// SexOS Syscall 90 number for GPUDirect `OP_LEND` / `OP_OFFER` transfers.
pub const SEXOS_SYSCALL_GPUDIRECT_LEND: u32 = 90;

/// Estimated `PDX_CALL_WAIT` direct-handoff latency on SexOS (nanoseconds).
pub const SEXOS_PDX_HANDOFF_LATENCY_NS: u64 = 100;

/// Estimated POSIX IPC round-trip latency on desktop/handheld hosts (nanoseconds).
pub const POSIX_IPC_HANDOFF_LATENCY_NS: u64 = 4_500;

// ============================================================================
// 1. Core Pinning Plan
// ============================================================================

/// Dedicated real-time engine worker role for physical core pinning.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum CoreRole {
    /// 1000 Hz input sampling and fixed-step simulation loop.
    InputAndSim1000Hz,
    /// Deterministic physics and SDF collision islands.
    PhysicsAndSdfIsland,
    /// Satin / Bobbin GPU command encoding and doorbell submission.
    SatinAndBobbinGpu,
    /// Zero-copy NIC packet ring and real-time audio DSP mixer.
    NetRingAndAudioDsp,
}

impl CoreRole {
    /// All four canonical engine worker roles in priority order.
    pub const ALL: [Self; 4] = [
        Self::InputAndSim1000Hz,
        Self::PhysicsAndSdfIsland,
        Self::SatinAndBobbinGpu,
        Self::NetRingAndAudioDsp,
    ];
}

/// Mapping of a single [`CoreRole`] onto a logical/physical CPU core.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CoreAssignment {
    /// Worker role assigned to this core.
    pub role: CoreRole,
    /// Target physical/logical CPU core index.
    pub core_id: usize,
    /// True when this core is exclusively reserved for this role (no other role shares it
    /// and the host guarantees non-preemptive scheduling).
    pub dedicated: bool,
}

/// Host-aware CPU core pinning topology for the four real-time Foreplay worker roles.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CorePinningPlan {
    /// Target host environment used to compute this plan.
    pub host: HostTarget,
    /// Number of CPU cores reported by the host (clamped to at least 1).
    pub available_cores: usize,
    /// Core assignment for each of the four [`CoreRole::ALL`] roles.
    pub assignments: [CoreAssignment; 4],
    /// Whether the OS disables timer preemption on pinned engine cores (`true` on SexOS).
    pub no_preempt: bool,
    /// Whether memory paging/swap is disabled for real-time engine pages (`true` on SexOS).
    pub swap_disabled: bool,
    /// Expected p99.9 scheduling jitter in microseconds (`2` us on SexOS).
    pub expected_p999_jitter_us: u32,
}

impl CorePinningPlan {
    /// Build a core-pinning plan tailored for `host` and `available_cores`.
    ///
    /// - On [`HostTarget::SexOsSilkUserspace`]: assigns dedicated physical cores with
    ///   `no_preempt: true`, `swap_disabled: true`, and `expected_p999_jitter_us: 2`.
    /// - On desktop/handheld/browser hosts: assigns best-effort thread affinity with
    ///   `no_preempt: false` and graceful core-sharing degradation when `available_cores < 4`.
    #[must_use]
    pub fn for_host(host: HostTarget, available_cores: usize) -> Self {
        let cores = available_cores.max(1);
        let is_sexos = host.is_sexos();

        let assignments = [0usize, 1, 2, 3].map(|idx| {
            let role = CoreRole::ALL[idx];
            let core_id = idx % cores;
            let shared_with_another_role = idx >= cores || (idx + cores) < CoreRole::ALL.len();
            CoreAssignment {
                role,
                core_id,
                dedicated: is_sexos && !shared_with_another_role,
            }
        });

        let expected_p999_jitter_us = match host {
            HostTarget::SexOsSilkUserspace => 2,
            HostTarget::WebGpuBrowser => 1_000,
            HostTarget::SteamDeck => {
                if cores >= 4 {
                    250
                } else {
                    450
                }
            }
            HostTarget::LinuxDesktop
            | HostTarget::MacOsAppleSilicon
            | HostTarget::WindowsDesktop => {
                if cores >= 4 {
                    150
                } else {
                    350
                }
            }
        };

        Self {
            host,
            available_cores: cores,
            assignments,
            no_preempt: is_sexos,
            swap_disabled: is_sexos,
            expected_p999_jitter_us,
        }
    }

    /// Look up the [`CoreAssignment`] for `role`.
    #[inline]
    #[must_use]
    pub const fn assignment_for(&self, role: CoreRole) -> CoreAssignment {
        match role {
            CoreRole::InputAndSim1000Hz => self.assignments[0],
            CoreRole::PhysicsAndSdfIsland => self.assignments[1],
            CoreRole::SatinAndBobbinGpu => self.assignments[2],
            CoreRole::NetRingAndAudioDsp => self.assignments[3],
        }
    }

    /// Look up the assigned CPU core index for `role`.
    #[inline]
    #[must_use]
    pub const fn core_for(&self, role: CoreRole) -> usize {
        self.assignment_for(role).core_id
    }

    /// True when all four roles run on distinct, non-preempted, non-swapped physical cores.
    #[inline]
    #[must_use]
    pub const fn is_fully_isolated(&self) -> bool {
        self.no_preempt && self.swap_disabled && self.available_cores >= CoreRole::ALL.len()
    }
}

// ============================================================================
// 2. PDX_CALL_WAIT Partner Handoff
// ============================================================================

/// Protection domain identifier for SexOS `PDX_CALL_WAIT` direct partner handoff.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum PdxDomain {
    /// Core Foreplay simulation and scene runtime.
    ForeplayRuntime,
    /// Polyamour 3D mesh/geometry service domain.
    Polymour3D,
    /// Moan real-time audio DSP server domain.
    MoanAudio,
    /// Silk desktop compositor and scanout domain.
    SilkCompositor,
    /// AI harness / MCP agent automation domain.
    AiHarnessAgent,
}

/// Fixed-size partner handoff message transferred over a [`PdxPartnerChannel`] with zero
/// heap allocations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PdxMessage {
    pub from: PdxDomain,
    pub to: PdxDomain,
    pub opcode: u32,
    pub cap_handle: u64,
    pub arg0: u64,
    pub arg1: u64,
}

impl Default for PdxMessage {
    fn default() -> Self {
        Self {
            from: PdxDomain::ForeplayRuntime,
            to: PdxDomain::ForeplayRuntime,
            opcode: 0,
            cap_handle: 0,
            arg0: 0,
            arg1: 0,
        }
    }
}

/// Receipt returned by [`PdxPartnerChannel::call_wait`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PdxReceipt {
    /// Monotonic sequence number of this handoff on the channel.
    pub seq: u64,
    pub from: PdxDomain,
    pub to: PdxDomain,
    pub opcode: u32,
    /// Kernel syscalls invoked (`0` for direct `PDX_CALL_WAIT` on SexOS vs `1` IPC syscall on POSIX).
    pub handoff_syscalls: u64,
    /// Estimated handoff latency in nanoseconds (`100` ns on SexOS vs `4_500` ns on POSIX).
    pub estimated_latency_ns: u64,
    /// Host target that executed the handoff.
    pub host: HostTarget,
}

/// Cumulative telemetry for a [`PdxPartnerChannel`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PdxChannelStats {
    pub calls_completed: u64,
    pub messages_received: u64,
    pub dropped_full: u64,
    pub total_handoff_syscalls: u64,
    pub total_estimated_latency_ns: u64,
}

/// Fixed-capacity pre-allocated partner handoff ring implementing zero-allocation
/// `PDX_CALL_WAIT` dispatch on SexOS and portable IPC accounting on POSIX hosts.
#[derive(Clone, Debug)]
pub struct PdxPartnerChannel {
    host: HostTarget,
    ring: Vec<PdxMessage>,
    head: usize,
    tail: usize,
    mask: usize,
    next_seq: u64,
    stats: PdxChannelStats,
}

impl PdxPartnerChannel {
    /// Create a pre-allocated partner channel with `capacity` rounded up to a power of two
    /// (clamped to `8..=MAX_RING_CAPACITY`).
    #[must_use]
    pub fn new(host: HostTarget, capacity: usize) -> Self {
        let cap = clamp_ring_capacity(capacity);
        Self {
            host,
            ring: vec![PdxMessage::default(); cap],
            head: 0,
            tail: 0,
            mask: cap - 1,
            next_seq: 1,
            stats: PdxChannelStats::default(),
        }
    }

    /// Host target backing this channel.
    #[inline]
    #[must_use]
    pub const fn host_target(&self) -> HostTarget {
        self.host
    }

    /// Maximum number of queued messages before backpressure rejects sends.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.ring.len()
    }

    /// Number of queued messages awaiting [`Self::recv`].
    #[inline]
    #[must_use]
    pub fn pending(&self) -> usize {
        self.tail.wrapping_sub(self.head)
    }

    /// Submit `msg` via `PDX_CALL_WAIT` partner handoff without heap allocation.
    ///
    /// On [`HostTarget::SexOsSilkUserspace`], records `handoff_syscalls = 0` and
    /// `estimated_latency_ns = 100`. On POSIX hosts, records `handoff_syscalls = 1` and
    /// `estimated_latency_ns = 4_500`.
    pub fn call_wait(&mut self, msg: PdxMessage) -> Result<PdxReceipt, &'static str> {
        if self.pending() >= self.ring.len() {
            self.stats.dropped_full += 1;
            return Err("pdx partner ring full");
        }

        let idx = self.tail & self.mask;
        self.ring[idx] = msg;
        self.tail = self.tail.wrapping_add(1);

        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);

        let (handoff_syscalls, estimated_latency_ns) = if self.host.is_sexos() {
            (0, SEXOS_PDX_HANDOFF_LATENCY_NS)
        } else {
            (1, POSIX_IPC_HANDOFF_LATENCY_NS)
        };

        self.stats.calls_completed += 1;
        self.stats.total_handoff_syscalls += handoff_syscalls;
        self.stats.total_estimated_latency_ns += estimated_latency_ns;

        Ok(PdxReceipt {
            seq,
            from: msg.from,
            to: msg.to,
            opcode: msg.opcode,
            handoff_syscalls,
            estimated_latency_ns,
            host: self.host,
        })
    }

    /// Receive the next pending [`PdxMessage`] without heap allocation.
    #[inline]
    pub fn recv(&mut self) -> Option<PdxMessage> {
        if self.pending() == 0 {
            return None;
        }
        let idx = self.head & self.mask;
        let msg = self.ring[idx];
        self.head = self.head.wrapping_add(1);
        self.stats.messages_received += 1;
        Some(msg)
    }

    /// Current channel telemetry.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> PdxChannelStats {
        self.stats
    }
}

// ============================================================================
// 3. Syscall 90 GPUDirect NVMe -> BAR1 VRAM Lending Transport
// ============================================================================

/// SexOS Syscall 90 GPUDirect page transfer operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectStorageOp {
    /// `OP_LEND`: temporarily lend BAR1 VRAM pages directly to the NVMe DMA engine.
    OpLend,
    /// `OP_OFFER`: permanently offer DMA-completed pages to the GPU consumer domain.
    OpOffer,
}

/// Request for a NVMe-to-BAR1 VRAM page transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DirectStorageTransferRequest {
    pub op: DirectStorageOp,
    pub nvme_lba: u64,
    pub bar1_va: u64,
    pub byte_len: u64,
}

/// Receipt returned by a [`DirectStorageLendTransport`] transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DirectStorageTransferReceipt {
    pub op: DirectStorageOp,
    pub nvme_lba: u64,
    pub bar1_va: u64,
    /// Total bytes transferred from NVMe to VRAM.
    pub transfer_bytes: u64,
    /// Bytes bounced through CPU RAM (`0` on SexOS GPUDirect vs `transfer_bytes` on POSIX).
    pub cpu_bounce_bytes: u64,
    /// SexOS syscall number (`Some(90)` on SexOS, `None` on portable POSIX fallback).
    pub syscall_number: Option<u32>,
    pub host: HostTarget,
}

/// Errors returned by [`DirectStorageLendTransport::submit_transfer`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Error)]
pub enum DirectStorageError {
    #[error("transfer byte length must be greater than zero")]
    ZeroLengthTransfer,
    #[error("BAR1 virtual address {bar1_va:#x} is not 64 KiB aligned")]
    UnalignedBar1Va { bar1_va: u64 },
    #[error("transfer length {byte_len} is not a multiple of 64 KiB")]
    UnalignedByteLen { byte_len: u64 },
    #[error("BAR1 virtual address {bar1_va:#x} is permanently quarantined as UNCERTAIN")]
    QuarantinedVa { bar1_va: u64 },
}

/// Platform transport for SexOS Syscall 90 (`OP_LEND` / `OP_OFFER`) GPUDirect NVMe → BAR1
/// VRAM transfers with permanent `UNCERTAIN` VA quarantine and portable POSIX staging fallback.
pub trait DirectStorageLendTransport {
    /// Host target backing this transport.
    fn host_target(&self) -> HostTarget;

    /// Submit an NVMe-to-BAR1 transfer.
    fn submit_transfer(
        &mut self,
        req: DirectStorageTransferRequest,
    ) -> Result<DirectStorageTransferReceipt, DirectStorageError>;

    /// Permanently quarantine `bar1_va` as `UNCERTAIN` after an unconfirmed flush/DMA fence.
    /// Quarantined virtual addresses can never be reused for subsequent transfers.
    fn quarantine_uncertain_va(&mut self, bar1_va: u64);

    /// Returns `true` if `bar1_va` has been permanently quarantined as `UNCERTAIN`.
    fn is_va_quarantined(&self, bar1_va: u64) -> bool;

    /// Total bytes transferred across the lifetime of this transport.
    fn total_transferred_bytes(&self) -> u64;

    /// Total CPU staging bounce bytes across the lifetime of this transport.
    fn total_cpu_bounce_bytes(&self) -> u64;
}

/// Deterministic host implementation of [`DirectStorageLendTransport`].
///
/// - On [`HostTarget::SexOsSilkUserspace`]: enforces 64 KiB alignment on both `bar1_va` and
///   `byte_len`, completes transfers with `0` CPU bounce bytes via Syscall 90, and permanently
///   blocks any transfer touching an `UNCERTAIN` quarantined VA.
/// - On non-SexOS hosts: models the portable POSIX read + staging-buffer upload fallback where
///   `cpu_bounce_bytes == transfer_bytes`, while still enforcing `UNCERTAIN` VA quarantine.
#[derive(Clone, Debug)]
pub struct HostDirectStorageLend {
    host: HostTarget,
    /// Permanently quarantined `UNCERTAIN` BAR1 virtual addresses from unconfirmed flushes.
    pub quarantined_vas: Vec<u64>,
    total_transferred_bytes: u64,
    total_cpu_bounce_bytes: u64,
    transfers_completed: u64,
}

impl HostDirectStorageLend {
    /// Create a new GPUDirect lend transport for `host`.
    #[must_use]
    pub const fn new(host: HostTarget) -> Self {
        Self {
            host,
            quarantined_vas: Vec::new(),
            total_transferred_bytes: 0,
            total_cpu_bounce_bytes: 0,
            transfers_completed: 0,
        }
    }

    /// Number of transfers successfully completed.
    #[inline]
    #[must_use]
    pub const fn transfers_completed(&self) -> u64 {
        self.transfers_completed
    }

    fn overlaps_quarantined_va(&self, bar1_va: u64, byte_len: u64) -> Option<u64> {
        let req_end = bar1_va.saturating_add(byte_len);
        self.quarantined_vas.iter().copied().find(|&q_va| {
            let q_end = q_va.saturating_add(GPUDIRECT_PAGE_BYTES);
            q_va == bar1_va || (bar1_va < q_end && q_va < req_end)
        })
    }
}

impl DirectStorageLendTransport for HostDirectStorageLend {
    #[inline]
    fn host_target(&self) -> HostTarget {
        self.host
    }

    fn submit_transfer(
        &mut self,
        req: DirectStorageTransferRequest,
    ) -> Result<DirectStorageTransferReceipt, DirectStorageError> {
        if req.byte_len == 0 {
            return Err(DirectStorageError::ZeroLengthTransfer);
        }

        if let Some(q_va) = self.overlaps_quarantined_va(req.bar1_va, req.byte_len) {
            return Err(DirectStorageError::QuarantinedVa { bar1_va: q_va });
        }

        let (cpu_bounce_bytes, syscall_number) = if self.host.is_sexos() {
            if !req.bar1_va.is_multiple_of(GPUDIRECT_PAGE_BYTES) {
                return Err(DirectStorageError::UnalignedBar1Va {
                    bar1_va: req.bar1_va,
                });
            }
            if !req.byte_len.is_multiple_of(GPUDIRECT_PAGE_BYTES) {
                return Err(DirectStorageError::UnalignedByteLen {
                    byte_len: req.byte_len,
                });
            }
            (0, Some(SEXOS_SYSCALL_GPUDIRECT_LEND))
        } else {
            (req.byte_len, None)
        };

        self.total_transferred_bytes = self.total_transferred_bytes.saturating_add(req.byte_len);
        self.total_cpu_bounce_bytes = self.total_cpu_bounce_bytes.saturating_add(cpu_bounce_bytes);
        self.transfers_completed += 1;

        Ok(DirectStorageTransferReceipt {
            op: req.op,
            nvme_lba: req.nvme_lba,
            bar1_va: req.bar1_va,
            transfer_bytes: req.byte_len,
            cpu_bounce_bytes,
            syscall_number,
            host: self.host,
        })
    }

    fn quarantine_uncertain_va(&mut self, bar1_va: u64) {
        if !self.quarantined_vas.contains(&bar1_va) {
            self.quarantined_vas.push(bar1_va);
        }
    }

    fn is_va_quarantined(&self, bar1_va: u64) -> bool {
        self.quarantined_vas.contains(&bar1_va)
    }

    #[inline]
    fn total_transferred_bytes(&self) -> u64 {
        self.total_transferred_bytes
    }

    #[inline]
    fn total_cpu_bounce_bytes(&self) -> u64 {
        self.total_cpu_bounce_bytes
    }
}

// ============================================================================
// 3b. Explicit SexOsRuntimeBackend & Syscall90Bridge Contract
// ============================================================================

/// Execution mode distinguishing a deterministic host-side model from a live SexOS kernel syscall
/// implementation. Prevents host models from pretending to execute real OS syscalls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SexOsExecutionMode {
    /// Deterministic pure-Rust host model for portable desktop/handheld/CI execution.
    DeterministicHostModel,
    /// Live SexOS kernel syscall / MMIO userspace implementation.
    LiveKernelSyscall,
}

/// Typed errors for [`SexOsRuntimeBackend`] and [`Syscall90Bridge`] operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Error)]
pub enum SexOsSyscallError {
    #[error("live SexOS syscall {syscall_nr} is unsupported on host target {host:?}")]
    UnsupportedOnHost { syscall_nr: u32, host: HostTarget },
    #[error("live SexOS kernel bridge is unbound; attach a kernel syscall implementation")]
    UnboundKernelBridge,
    #[error(transparent)]
    DirectStorage(#[from] DirectStorageError),
    #[error("PDX partner channel ring is full")]
    PdxRingFull,
    #[error("invalid core pinning target: {reason}")]
    InvalidCorePin { reason: &'static str },
}

/// Explicit trait contract for SexOS Syscall 90 (`OP_LEND` / `OP_OFFER`) GPUDirect transfers.
///
/// Implementations MUST declare whether they are a [`SexOsExecutionMode::DeterministicHostModel`]
/// or a [`SexOsExecutionMode::LiveKernelSyscall`], validate alignment and `UNCERTAIN` quarantine,
/// and never fabricate fake live-kernel receipts when no kernel bridge is bound.
pub trait Syscall90Bridge {
    /// Execution mode of this bridge.
    fn bridge_execution_mode(&self) -> SexOsExecutionMode;

    /// Syscall number handled by this bridge (`SEXOS_SYSCALL_GPUDIRECT_LEND` = 90).
    fn syscall_number(&self) -> u32 {
        SEXOS_SYSCALL_GPUDIRECT_LEND
    }

    /// Validate `req` and submit via Syscall 90 (or deterministic host model).
    fn validate_and_submit_syscall90(
        &mut self,
        req: DirectStorageTransferRequest,
    ) -> Result<DirectStorageTransferReceipt, SexOsSyscallError>;

    /// Permanently quarantine `bar1_va` as `UNCERTAIN`.
    fn quarantine_bar1_va(&mut self, bar1_va: u64);

    /// Whether `bar1_va` is permanently quarantined as `UNCERTAIN`.
    fn is_bar1_va_quarantined(&self, bar1_va: u64) -> bool;
}

impl Syscall90Bridge for HostDirectStorageLend {
    #[inline]
    fn bridge_execution_mode(&self) -> SexOsExecutionMode {
        SexOsExecutionMode::DeterministicHostModel
    }

    fn validate_and_submit_syscall90(
        &mut self,
        req: DirectStorageTransferRequest,
    ) -> Result<DirectStorageTransferReceipt, SexOsSyscallError> {
        self.submit_transfer(req).map_err(SexOsSyscallError::from)
    }

    fn quarantine_bar1_va(&mut self, bar1_va: u64) {
        DirectStorageLendTransport::quarantine_uncertain_va(self, bar1_va);
    }

    fn is_bar1_va_quarantined(&self, bar1_va: u64) -> bool {
        DirectStorageLendTransport::is_va_quarantined(self, bar1_va)
    }
}

/// Unified runtime backend contract separating deterministic host models from live SexOS kernel
/// syscall implementations.
pub trait SexOsRuntimeBackend {
    /// Execution mode of this runtime backend.
    fn execution_mode(&self) -> SexOsExecutionMode;

    /// Host target configured on this backend.
    fn host_target(&self) -> HostTarget;

    /// Apply a real-time worker core pinning assignment.
    fn pin_core(&mut self, assignment: CoreAssignment) -> Result<(), SexOsSyscallError>;

    /// Execute a `PDX_CALL_WAIT` partner handoff.
    fn pdx_call_wait(&mut self, msg: PdxMessage) -> Result<PdxReceipt, SexOsSyscallError>;

    /// Access the Syscall 90 GPUDirect bridge owned by this backend.
    fn syscall90_bridge(&mut self) -> &mut dyn Syscall90Bridge;

    /// Poll the latest user-mode HID sample without heap allocation.
    fn poll_hid_latest(&mut self) -> Option<HidSample>;
}

/// Deterministic pure-Rust host model implementing [`SexOsRuntimeBackend`] without invoking any
/// OS syscalls. Always reports [`SexOsExecutionMode::DeterministicHostModel`].
#[derive(Clone, Debug)]
pub struct DeterministicSexOsHostBackend {
    host: HostTarget,
    pdx: PdxPartnerChannel,
    direct_storage: HostDirectStorageLend,
    hid_ring: UsermodeHidRing,
    pinned_cores: [Option<usize>; 4],
}

impl DeterministicSexOsHostBackend {
    /// Construct a deterministic host runtime backend for `host`.
    #[must_use]
    pub fn new(host: HostTarget, pdx_capacity: usize, hid_capacity: usize) -> Self {
        Self {
            host,
            pdx: PdxPartnerChannel::new(host, pdx_capacity),
            direct_storage: HostDirectStorageLend::new(host),
            hid_ring: UsermodeHidRing::new(host, hid_capacity),
            pinned_cores: [None; 4],
        }
    }

    /// Inspect the recorded core assignment for `role`.
    #[must_use]
    pub const fn pinned_core_for(&self, role: CoreRole) -> Option<usize> {
        match role {
            CoreRole::InputAndSim1000Hz => self.pinned_cores[0],
            CoreRole::PhysicsAndSdfIsland => self.pinned_cores[1],
            CoreRole::SatinAndBobbinGpu => self.pinned_cores[2],
            CoreRole::NetRingAndAudioDsp => self.pinned_cores[3],
        }
    }

    /// Push a simulated HID sample into the deterministic host ring.
    pub fn push_hid_sample(&mut self, sample: HidSample) {
        self.hid_ring.push_sample(sample);
    }

    /// Drain the next queued PDX message from the deterministic host channel.
    pub fn recv_pdx(&mut self) -> Option<PdxMessage> {
        self.pdx.recv()
    }
}

impl SexOsRuntimeBackend for DeterministicSexOsHostBackend {
    #[inline]
    fn execution_mode(&self) -> SexOsExecutionMode {
        SexOsExecutionMode::DeterministicHostModel
    }

    #[inline]
    fn host_target(&self) -> HostTarget {
        self.host
    }

    fn pin_core(&mut self, assignment: CoreAssignment) -> Result<(), SexOsSyscallError> {
        let slot = match assignment.role {
            CoreRole::InputAndSim1000Hz => &mut self.pinned_cores[0],
            CoreRole::PhysicsAndSdfIsland => &mut self.pinned_cores[1],
            CoreRole::SatinAndBobbinGpu => &mut self.pinned_cores[2],
            CoreRole::NetRingAndAudioDsp => &mut self.pinned_cores[3],
        };
        *slot = Some(assignment.core_id);
        Ok(())
    }

    fn pdx_call_wait(&mut self, msg: PdxMessage) -> Result<PdxReceipt, SexOsSyscallError> {
        self.pdx
            .call_wait(msg)
            .map_err(|_| SexOsSyscallError::PdxRingFull)
    }

    fn syscall90_bridge(&mut self) -> &mut dyn Syscall90Bridge {
        &mut self.direct_storage
    }

    fn poll_hid_latest(&mut self) -> Option<HidSample> {
        self.hid_ring.poll_latest_zero_alloc()
    }
}

/// Non-pretending guard for [`SexOsExecutionMode::LiveKernelSyscall`] when no live SexOS kernel
/// syscall shim is bound in this build.
///
/// Validates request invariants (alignment, zero-length, `UNCERTAIN` quarantine) and explicitly
/// returns [`SexOsSyscallError::UnsupportedOnHost`] or [`SexOsSyscallError::UnboundKernelBridge`]
/// instead of fabricating fake kernel syscall receipts.
#[derive(Clone, Debug)]
pub struct UnboundLiveSexOsKernelBridge {
    host: HostTarget,
    quarantined_vas: Vec<u64>,
}

impl UnboundLiveSexOsKernelBridge {
    /// Construct an unbound live-kernel guard for `host`.
    #[must_use]
    pub const fn new(host: HostTarget) -> Self {
        Self {
            host,
            quarantined_vas: Vec::new(),
        }
    }

    fn unavailable_error(&self, syscall_nr: u32) -> SexOsSyscallError {
        if self.host.is_sexos() {
            SexOsSyscallError::UnboundKernelBridge
        } else {
            SexOsSyscallError::UnsupportedOnHost {
                syscall_nr,
                host: self.host,
            }
        }
    }
}

impl Syscall90Bridge for UnboundLiveSexOsKernelBridge {
    #[inline]
    fn bridge_execution_mode(&self) -> SexOsExecutionMode {
        SexOsExecutionMode::LiveKernelSyscall
    }

    fn validate_and_submit_syscall90(
        &mut self,
        req: DirectStorageTransferRequest,
    ) -> Result<DirectStorageTransferReceipt, SexOsSyscallError> {
        if req.byte_len == 0 {
            return Err(DirectStorageError::ZeroLengthTransfer.into());
        }
        let req_end = req.bar1_va.saturating_add(req.byte_len);
        if let Some(q_va) = self.quarantined_vas.iter().copied().find(|&q_va| {
            let q_end = q_va.saturating_add(GPUDIRECT_PAGE_BYTES);
            q_va == req.bar1_va || (req.bar1_va < q_end && q_va < req_end)
        }) {
            return Err(DirectStorageError::QuarantinedVa { bar1_va: q_va }.into());
        }
        if !req.bar1_va.is_multiple_of(GPUDIRECT_PAGE_BYTES) {
            return Err(DirectStorageError::UnalignedBar1Va {
                bar1_va: req.bar1_va,
            }
            .into());
        }
        if !req.byte_len.is_multiple_of(GPUDIRECT_PAGE_BYTES) {
            return Err(DirectStorageError::UnalignedByteLen {
                byte_len: req.byte_len,
            }
            .into());
        }
        Err(self.unavailable_error(SEXOS_SYSCALL_GPUDIRECT_LEND))
    }

    fn quarantine_bar1_va(&mut self, bar1_va: u64) {
        if !self.quarantined_vas.contains(&bar1_va) {
            self.quarantined_vas.push(bar1_va);
        }
    }

    fn is_bar1_va_quarantined(&self, bar1_va: u64) -> bool {
        self.quarantined_vas.contains(&bar1_va)
    }
}

impl SexOsRuntimeBackend for UnboundLiveSexOsKernelBridge {
    #[inline]
    fn execution_mode(&self) -> SexOsExecutionMode {
        SexOsExecutionMode::LiveKernelSyscall
    }

    #[inline]
    fn host_target(&self) -> HostTarget {
        self.host
    }

    fn pin_core(&mut self, _assignment: CoreAssignment) -> Result<(), SexOsSyscallError> {
        Err(self.unavailable_error(0))
    }

    fn pdx_call_wait(&mut self, _msg: PdxMessage) -> Result<PdxReceipt, SexOsSyscallError> {
        Err(self.unavailable_error(0))
    }

    fn syscall90_bridge(&mut self) -> &mut dyn Syscall90Bridge {
        self
    }

    fn poll_hid_latest(&mut self) -> Option<HidSample> {
        None
    }
}

// ============================================================================
// 4. User-Mode HID Polling Ring (Late-Latch Camera Injection)
// ============================================================================

/// High-frequency HID input sample written by a 1000 Hz+ mouse/gamepad producer.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct HidSample {
    pub seq: u64,
    pub timestamp_us: u64,
    pub mouse_dx: f32,
    pub mouse_dy: f32,
    pub buttons_mask: u32,
    pub move_axes: [f32; 2],
}

/// Pre-allocated power-of-two user-mode HID ring buffer for zero-allocation late-latch
/// camera injection.
///
/// On [`HostTarget::SexOsSilkUserspace`], polling reads directly from the shared user-mode
/// HID ring with `0` kernel syscalls.
#[derive(Clone, Debug)]
pub struct UsermodeHidRing {
    host: HostTarget,
    ring: Vec<HidSample>,
    head: usize,
    tail: usize,
    mask: usize,
    samples_pushed: u64,
    samples_overwritten: u64,
    polls_executed: u64,
    poll_syscalls: u64,
}

impl UsermodeHidRing {
    /// Create a pre-allocated HID ring with `capacity` rounded up to a power of two
    /// (clamped to `8..=MAX_RING_CAPACITY`).
    #[must_use]
    pub fn new(host: HostTarget, capacity: usize) -> Self {
        let cap = clamp_ring_capacity(capacity);
        Self {
            host,
            ring: vec![HidSample::default(); cap],
            head: 0,
            tail: 0,
            mask: cap - 1,
            samples_pushed: 0,
            samples_overwritten: 0,
            polls_executed: 0,
            poll_syscalls: 0,
        }
    }

    /// Host target backing this HID ring.
    #[inline]
    #[must_use]
    pub const fn host_target(&self) -> HostTarget {
        self.host
    }

    /// Power-of-two capacity of this ring.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.ring.len()
    }

    /// Number of unread samples currently buffered.
    #[inline]
    #[must_use]
    pub fn pending(&self) -> usize {
        self.tail.wrapping_sub(self.head)
    }

    /// Push a new [`HidSample`] without heap allocation.
    ///
    /// When the ring is full, overwrites the oldest unread sample so the freshest input is
    /// always retained for late-latch camera injection.
    #[inline]
    pub fn push_sample(&mut self, sample: HidSample) {
        if self.pending() >= self.ring.len() {
            self.head = self.head.wrapping_add(1);
            self.samples_overwritten += 1;
        }
        let idx = self.tail & self.mask;
        self.ring[idx] = sample;
        self.tail = self.tail.wrapping_add(1);
        self.samples_pushed += 1;
    }

    /// Drain all queued samples and return the freshest [`HidSample`] without heap allocation.
    ///
    /// Invokes `0` kernel syscalls on [`HostTarget::SexOsSilkUserspace`] and `1` poll syscall
    /// on POSIX/desktop hosts.
    #[inline]
    pub fn poll_latest_zero_alloc(&mut self) -> Option<HidSample> {
        self.polls_executed += 1;
        if !self.host.is_sexos() {
            self.poll_syscalls += 1;
        }
        if self.pending() == 0 {
            return None;
        }
        let latest_idx = self.tail.wrapping_sub(1) & self.mask;
        let latest = self.ring[latest_idx];
        self.head = self.tail;
        Some(latest)
    }

    /// Total samples pushed into the ring.
    #[inline]
    #[must_use]
    pub const fn samples_pushed(&self) -> u64 {
        self.samples_pushed
    }

    /// Total oldest samples overwritten due to ring wrap-around.
    #[inline]
    #[must_use]
    pub const fn samples_overwritten(&self) -> u64 {
        self.samples_overwritten
    }

    /// Total calls to [`Self::poll_latest_zero_alloc`].
    #[inline]
    #[must_use]
    pub const fn polls_executed(&self) -> u64 {
        self.polls_executed
    }

    /// Total kernel syscalls invoked during polling (`0` on SexOS).
    #[inline]
    #[must_use]
    pub const fn poll_syscalls(&self) -> u64 {
        self.poll_syscalls
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_pinning_sexos_vs_desktop_2_and_8_cores() {
        let sexos = CorePinningPlan::for_host(HostTarget::SexOsSilkUserspace, 8);
        assert!(sexos.no_preempt);
        assert!(sexos.swap_disabled);
        assert_eq!(sexos.expected_p999_jitter_us, 2);
        assert!(sexos.is_fully_isolated());
        for (expected_core, role) in CoreRole::ALL.into_iter().enumerate() {
            let assignment = sexos.assignment_for(role);
            assert_eq!(assignment.core_id, expected_core);
            assert!(assignment.dedicated);
        }

        let desktop_8 = CorePinningPlan::for_host(HostTarget::LinuxDesktop, 8);
        assert!(!desktop_8.no_preempt);
        assert!(!desktop_8.swap_disabled);
        assert!(!desktop_8.is_fully_isolated());
        assert_eq!(desktop_8.core_for(CoreRole::InputAndSim1000Hz), 0);
        assert_eq!(desktop_8.core_for(CoreRole::PhysicsAndSdfIsland), 1);
        assert_eq!(desktop_8.core_for(CoreRole::SatinAndBobbinGpu), 2);
        assert_eq!(desktop_8.core_for(CoreRole::NetRingAndAudioDsp), 3);
        assert!(
            !desktop_8
                .assignment_for(CoreRole::InputAndSim1000Hz)
                .dedicated
        );

        let desktop_2 = CorePinningPlan::for_host(HostTarget::MacOsAppleSilicon, 2);
        assert!(!desktop_2.no_preempt);
        assert_eq!(desktop_2.available_cores, 2);
        assert_eq!(desktop_2.core_for(CoreRole::InputAndSim1000Hz), 0);
        assert_eq!(desktop_2.core_for(CoreRole::PhysicsAndSdfIsland), 1);
        assert_eq!(desktop_2.core_for(CoreRole::SatinAndBobbinGpu), 0);
        assert_eq!(desktop_2.core_for(CoreRole::NetRingAndAudioDsp), 1);
        assert!(desktop_2.expected_p999_jitter_us > desktop_8.expected_p999_jitter_us);
    }

    #[test]
    fn pdx_partner_channel_zero_alloc_and_host_accounting() {
        let mut sexos_ch = PdxPartnerChannel::new(HostTarget::SexOsSilkUserspace, 8);
        let msg = PdxMessage {
            from: PdxDomain::ForeplayRuntime,
            to: PdxDomain::SilkCompositor,
            opcode: 0x0001_0042,
            cap_handle: 0xDEAD_BEEF,
            arg0: 1920,
            arg1: 1080,
        };
        let receipt = sexos_ch.call_wait(msg).expect("sexos handoff must succeed");
        assert_eq!(receipt.handoff_syscalls, 0);
        assert_eq!(receipt.estimated_latency_ns, 100);
        assert_eq!(sexos_ch.pending(), 1);
        assert_eq!(sexos_ch.recv(), Some(msg));
        assert_eq!(sexos_ch.pending(), 0);
        assert_eq!(sexos_ch.stats().total_handoff_syscalls, 0);
        assert_eq!(sexos_ch.stats().total_estimated_latency_ns, 100);

        let mut posix_ch = PdxPartnerChannel::new(HostTarget::LinuxDesktop, 8);
        let posix_receipt = posix_ch
            .call_wait(PdxMessage {
                from: PdxDomain::ForeplayRuntime,
                to: PdxDomain::MoanAudio,
                opcode: 7,
                cap_handle: 1,
                arg0: 48_000,
                arg1: 256,
            })
            .expect("posix handoff must succeed");
        assert_eq!(posix_receipt.handoff_syscalls, 1);
        assert_eq!(posix_receipt.estimated_latency_ns, 4_500);

        // Fill remaining 7 slots to verify fixed-capacity backpressure without heap growth.
        for i in 0..7 {
            posix_ch
                .call_wait(PdxMessage {
                    from: PdxDomain::AiHarnessAgent,
                    to: PdxDomain::Polymour3D,
                    opcode: i,
                    cap_handle: 0,
                    arg0: 0,
                    arg1: 0,
                })
                .expect("ring has free slots");
        }
        assert!(posix_ch.call_wait(msg).is_err());
        assert_eq!(posix_ch.stats().dropped_full, 1);
    }

    #[test]
    fn direct_storage_lend_alignment_zero_bounce_and_quarantine() {
        let mut sexos_lend = HostDirectStorageLend::new(HostTarget::SexOsSilkUserspace);

        // Unaligned BAR1 VA rejected on SexOS.
        let bad_va = sexos_lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpLend,
            nvme_lba: 16,
            bar1_va: 0x0010_0004,
            byte_len: GPUDIRECT_PAGE_BYTES,
        });
        assert_eq!(
            bad_va,
            Err(DirectStorageError::UnalignedBar1Va {
                bar1_va: 0x0010_0004
            })
        );

        // Unaligned byte length rejected on SexOS.
        let bad_len = sexos_lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpOffer,
            nvme_lba: 16,
            bar1_va: 0x0010_0000,
            byte_len: 4_096,
        });
        assert_eq!(
            bad_len,
            Err(DirectStorageError::UnalignedByteLen { byte_len: 4_096 })
        );

        // 64 KiB aligned transfer completes with 0 CPU bounce bytes via Syscall 90.
        let ok = sexos_lend
            .submit_transfer(DirectStorageTransferRequest {
                op: DirectStorageOp::OpLend,
                nvme_lba: 1024,
                bar1_va: 0x0020_0000,
                byte_len: GPUDIRECT_PAGE_BYTES * 4,
            })
            .expect("aligned GPUDirect transfer must succeed");
        assert_eq!(ok.transfer_bytes, GPUDIRECT_PAGE_BYTES * 4);
        assert_eq!(ok.cpu_bounce_bytes, 0);
        assert_eq!(ok.syscall_number, Some(90));
        assert_eq!(sexos_lend.total_cpu_bounce_bytes(), 0);

        // Permanent UNCERTAIN VA quarantine blocks any reuse.
        sexos_lend.quarantine_uncertain_va(0x0030_0000);
        assert!(sexos_lend.is_va_quarantined(0x0030_0000));
        assert_eq!(sexos_lend.quarantined_vas, vec![0x0030_0000]);
        let quarantined = sexos_lend.submit_transfer(DirectStorageTransferRequest {
            op: DirectStorageOp::OpLend,
            nvme_lba: 2048,
            bar1_va: 0x0030_0000,
            byte_len: GPUDIRECT_PAGE_BYTES,
        });
        assert_eq!(
            quarantined,
            Err(DirectStorageError::QuarantinedVa {
                bar1_va: 0x0030_0000
            })
        );

        // Portable POSIX fallback bounces full transfer through CPU staging RAM.
        let mut posix_lend = HostDirectStorageLend::new(HostTarget::LinuxDesktop);
        let fallback = posix_lend
            .submit_transfer(DirectStorageTransferRequest {
                op: DirectStorageOp::OpOffer,
                nvme_lba: 8,
                bar1_va: 0x0040_1234,
                byte_len: 12_288,
            })
            .expect("POSIX fallback accepts arbitrary staging sizes");
        assert_eq!(fallback.cpu_bounce_bytes, fallback.transfer_bytes);
        assert_eq!(fallback.syscall_number, None);
        assert_eq!(posix_lend.total_cpu_bounce_bytes(), 12_288);
    }

    #[test]
    fn usermode_hid_ring_drains_freshest_sample_zero_alloc() {
        let mut ring = UsermodeHidRing::new(HostTarget::SexOsSilkUserspace, 8);
        assert_eq!(ring.capacity(), 8);
        assert_eq!(ring.poll_latest_zero_alloc(), None);
        assert_eq!(ring.poll_syscalls(), 0);

        // Push 12 samples into an 8-slot ring (overwrites oldest 4 without reallocating).
        for seq in 1..=12u64 {
            ring.push_sample(HidSample {
                seq,
                timestamp_us: seq * 1_000,
                mouse_dx: seq as f32 * 0.5,
                mouse_dy: -(seq as f32) * 0.25,
                buttons_mask: if seq % 2 == 0 { 1 } else { 0 },
                move_axes: [1.0, 0.0],
            });
        }
        assert_eq!(ring.capacity(), 8);
        assert_eq!(ring.samples_overwritten(), 4);
        assert_eq!(ring.pending(), 8);

        let latest = ring
            .poll_latest_zero_alloc()
            .expect("must return freshest sample");
        assert_eq!(latest.seq, 12);
        assert_eq!(latest.timestamp_us, 12_000);
        assert!((latest.mouse_dx - 6.0).abs() < f32::EPSILON);
        assert_eq!(ring.pending(), 0);
        assert_eq!(ring.poll_syscalls(), 0);

        // Desktop host tracks poll syscall boundary.
        let mut desktop_ring = UsermodeHidRing::new(HostTarget::WindowsDesktop, 8);
        desktop_ring.push_sample(HidSample {
            seq: 1,
            timestamp_us: 1_000,
            mouse_dx: 2.0,
            mouse_dy: -1.0,
            buttons_mask: 0b10,
            move_axes: [0.0, 1.0],
        });
        assert_eq!(desktop_ring.poll_latest_zero_alloc().unwrap().seq, 1);
        assert_eq!(desktop_ring.poll_syscalls(), 1);
    }

    #[test]
    fn sexos_runtime_backend_separates_deterministic_host_model_from_unbound_live_kernel() {
        let mut host_backend =
            DeterministicSexOsHostBackend::new(HostTarget::SexOsSilkUserspace, 8, 8);
        assert_eq!(
            host_backend.execution_mode(),
            SexOsExecutionMode::DeterministicHostModel
        );
        let plan = CorePinningPlan::for_host(HostTarget::SexOsSilkUserspace, 8);
        host_backend
            .pin_core(plan.assignment_for(CoreRole::SatinAndBobbinGpu))
            .expect("host model records core pin");
        assert_eq!(
            host_backend.pinned_core_for(CoreRole::SatinAndBobbinGpu),
            Some(2)
        );
        let receipt = host_backend
            .syscall90_bridge()
            .validate_and_submit_syscall90(DirectStorageTransferRequest {
                op: DirectStorageOp::OpLend,
                nvme_lba: 64,
                bar1_va: 0x0010_0000,
                byte_len: GPUDIRECT_PAGE_BYTES,
            })
            .expect("deterministic host model completes aligned transfer");
        assert_eq!(receipt.syscall_number, Some(SEXOS_SYSCALL_GPUDIRECT_LEND));
        assert_eq!(receipt.cpu_bounce_bytes, 0);

        // Unbound live kernel bridge never pretends to execute OS syscalls.
        let mut unbound_desktop = UnboundLiveSexOsKernelBridge::new(HostTarget::LinuxDesktop);
        assert_eq!(
            unbound_desktop.execution_mode(),
            SexOsExecutionMode::LiveKernelSyscall
        );
        assert_eq!(
            unbound_desktop.validate_and_submit_syscall90(DirectStorageTransferRequest {
                op: DirectStorageOp::OpLend,
                nvme_lba: 64,
                bar1_va: 0x0010_0000,
                byte_len: GPUDIRECT_PAGE_BYTES,
            }),
            Err(SexOsSyscallError::UnsupportedOnHost {
                syscall_nr: SEXOS_SYSCALL_GPUDIRECT_LEND,
                host: HostTarget::LinuxDesktop,
            })
        );
        assert_eq!(
            unbound_desktop.pin_core(plan.assignment_for(CoreRole::InputAndSim1000Hz)),
            Err(SexOsSyscallError::UnsupportedOnHost {
                syscall_nr: 0,
                host: HostTarget::LinuxDesktop,
            })
        );

        let mut unbound_sexos =
            UnboundLiveSexOsKernelBridge::new(HostTarget::SexOsSilkUserspace);
        assert_eq!(
            unbound_sexos.bridge_execution_mode(),
            SexOsExecutionMode::LiveKernelSyscall
        );
        unbound_sexos.quarantine_bar1_va(0x0020_0000);
        assert!(unbound_sexos.is_bar1_va_quarantined(0x0020_0000));
        assert_eq!(
            unbound_sexos.validate_and_submit_syscall90(DirectStorageTransferRequest {
                op: DirectStorageOp::OpOffer,
                nvme_lba: 128,
                bar1_va: 0x0020_0000,
                byte_len: GPUDIRECT_PAGE_BYTES,
            }),
            Err(SexOsSyscallError::DirectStorage(
                DirectStorageError::QuarantinedVa {
                    bar1_va: 0x0020_0000
                }
            ))
        );
        assert_eq!(
            unbound_sexos.validate_and_submit_syscall90(DirectStorageTransferRequest {
                op: DirectStorageOp::OpOffer,
                nvme_lba: 128,
                bar1_va: 0x0030_0000,
                byte_len: GPUDIRECT_PAGE_BYTES,
            }),
            Err(SexOsSyscallError::UnboundKernelBridge)
        );
    }

    #[test]
    fn sexos_rings_guard_adversarial_capacities_against_overflow_and_oom() {
        let caps: [usize; 6] = [0, 1, 7, 65_536, 1 << 31, usize::MAX];
        for &cap in &caps {
            let pdx = PdxPartnerChannel::new(HostTarget::SexOsSilkUserspace, cap);
            assert!(pdx.capacity().is_power_of_two());
            assert!((8..=MAX_RING_CAPACITY).contains(&pdx.capacity()));

            let hid = UsermodeHidRing::new(HostTarget::SexOsSilkUserspace, cap);
            assert!(hid.capacity().is_power_of_two());
            assert!((8..=MAX_RING_CAPACITY).contains(&hid.capacity()));
        }
    }
}
