//! Unified Multi-ISA Static Recompilation Host HAL (`foreplay-porthost::static_recomp_hal`).
//!
//! Clean-room `GPL-3.0-only` host abstraction synthesizing architectural patterns from:
//! - **`ChrisColeTech/nxrs` (`MIT`):** AArch64 AOT lifting, 16-byte aligned `Cpu` ABI, O(1) indirect
//!   branch dispatch with unlifted-target discovery (`discovered.tsv`), HLE service/SVC routing,
//!   and guest-address memory protection tables.
//! - **`retro-gaming-tools/z-rust` (`MIT`):** x86_32 little-endian host HAL and deterministic
//!   recompilation boundary (`recomp_manifest`).
//! - **`N64Recomp`:** MIPS64 big-endian VR4300 register model (`$zero` hardwired to 0) and LL/SC
//!   address reservation tracking.
//! - **`XenonRecomp`:** PowerPC64 big-endian Xbox 360 register model with 128-slot VMX128 SIMD
//!   registers and CR/XER flags.
//!
//! # Safety & Determinism Guarantees
//! - **Zero `unsafe` host pointer casts:** All guest memory lives inside bounds-checked virtual
//!   pages in [`GuestPagedMemory`] with explicit `R`/`W`/`X` permissions and `W^X` enforcement.
//! - **Zero wall-clock sleep jitter:** [`HleServiceRouter`] yields deterministically to
//!   [`OracleClock`] (`60 Hz` input / `120 Hz` physics permits) instead of calling OS sleep APIs.

use crate::archive::Endian;
use crate::recomp_manifest::{OracleClock, PhysicsPermit, RecompManifestError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use thiserror::Error;

/// Default virtual page size (`4 KiB`) shared across Switch ARM64, x86_32, N64, and Xenon host maps.
pub const DEFAULT_PAGE_SIZE: u64 = 0x1000;

/// Supported guest instruction set architectures for static recompilation hosts.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum GuestIsa {
    /// 32-bit little-endian x86 (e.g., `z-rust` Win95/DOS PE/LE targets).
    X86_32,
    /// 64-bit big-endian MIPS VR4300 (`N64Recomp` Nintendo 64 targets).
    Mips64N64,
    /// 64-bit big-endian PowerPC with VMX128 (`XenonRecomp` Xbox 360 targets).
    Ppc64Xenon,
    /// 64-bit little-endian AArch64 (`nxrs` Switch ARM64 targets).
    Arm64Aarch64,
}

impl GuestIsa {
    /// Native byte order of scalar values and instructions in guest memory.
    #[must_use]
    pub const fn endianness(self) -> Endian {
        match self {
            Self::X86_32 | Self::Arm64Aarch64 => Endian::Little,
            Self::Mips64N64 | Self::Ppc64Xenon => Endian::Big,
        }
    }

    /// Guest virtual address pointer width in bits (`32` or `64`).
    #[must_use]
    pub const fn pointer_bits(self) -> u8 {
        match self {
            Self::X86_32 => 32,
            Self::Mips64N64 | Self::Ppc64Xenon | Self::Arm64Aarch64 => 64,
        }
    }

    /// Required instruction fetch alignment in bytes.
    #[must_use]
    pub const fn insn_alignment(self) -> u64 {
        match self {
            Self::X86_32 => 1,
            Self::Mips64N64 | Self::Ppc64Xenon | Self::Arm64Aarch64 => 4,
        }
    }

    /// Number of general-purpose registers exposed by this ISA.
    #[must_use]
    pub const fn gpr_count(self) -> usize {
        match self {
            Self::X86_32 => 8,
            Self::Mips64N64 | Self::Ppc64Xenon | Self::Arm64Aarch64 => 32,
        }
    }

    /// Number of 128-bit SIMD / vector / FP register slots exposed by this ISA.
    #[must_use]
    pub const fn vector_reg_count(self) -> usize {
        match self {
            Self::X86_32 => 8,
            Self::Mips64N64 | Self::Arm64Aarch64 => 32,
            Self::Ppc64Xenon => 128,
        }
    }

    /// Canonical guest hardware counter rate in Hz (`CNTFRQ_EL0` / timebase).
    #[must_use]
    pub const fn default_tick_hz(self) -> u32 {
        match self {
            Self::X86_32 => 1_000_000,
            Self::Mips64N64 => 46_875_000,
            Self::Ppc64Xenon => 50_000_000,
            Self::Arm64Aarch64 => 19_200_000,
        }
    }

    /// Human-readable ISA identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::X86_32 => "x86_32",
            Self::Mips64N64 => "mips64_n64",
            Self::Ppc64Xenon => "ppc64_xenon",
            Self::Arm64Aarch64 => "arm64_aarch64",
        }
    }
}

/// Unified guest CPU register file supporting scalar GPRs, 128-bit SIMD/NEON/VMX128 vectors,
/// architectural flags, TLS pointers, and exclusive reservation state across all four [`GuestIsa`]s.
#[derive(Clone, PartialEq, Eq)]
pub struct CpuContextRegs {
    /// Active target architecture.
    pub isa: GuestIsa,
    /// General-purpose registers (`x0..x30` on ARM64, `r0..r31` on MIPS/PPC, `eax..edi` in `0..8` on x86).
    pub gpr: [u64; 32],
    /// SIMD / NEON / VMX128 / XMM / FP vector registers (`32` on ARM64/MIPS, `128` on Xenon PPC64).
    pub vec_regs: [u128; 128],
    /// Program counter / instruction pointer.
    pub pc: u64,
    /// Stack pointer (`sp` on ARM64, `r29` mirror on MIPS, `r1` mirror on PPC, `esp` on x86).
    pub sp: u64,
    /// Link / return-address register (`x30` on ARM64, `r31` on MIPS, `LR` on PPC).
    pub lr: u64,
    /// PPC64 `CTR` or MIPS `HI` accumulator.
    pub ctr_or_hi: u64,
    /// PPC64 `XER` or MIPS `LO` accumulator.
    pub xer_or_lo: u64,
    /// Condition / status flags (`NZCV` in bits `31..28` on ARM64, `CR` on PPC64, `EFLAGS` on x86).
    pub flags: u64,
    /// Floating-point control register (`FPCR` / `MXCSR` / `FCSR`).
    pub fpcr: u32,
    /// Floating-point status register (`FPSR`).
    pub fpsr: u32,
    /// Guest-writable TLS base (`TPIDR_EL0` / `FS`/`GS` base / `r13` SDA).
    pub tpidr: u64,
    /// Read-only kernel TLS base (`TPIDRRO_EL0`).
    pub tpidrro: u64,
    /// Active exclusive reservation address (`LDXR`/`LL` monitor; `None` when cleared).
    pub excl_addr: Option<u64>,
    /// Reserved value captured at `LDXR`/`LL` for ABA/CAS verification.
    pub excl_val: u64,
}

impl fmt::Debug for CpuContextRegs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let nonzero_vecs = self.vec_regs.iter().filter(|&&v| v != 0).count();
        f.debug_struct("CpuContextRegs")
            .field("isa", &self.isa)
            .field("pc", &format_args!("{:#x}", self.pc))
            .field("sp", &format_args!("{:#x}", self.sp))
            .field("lr", &format_args!("{:#x}", self.lr))
            .field("flags", &format_args!("{:#x}", self.flags))
            .field("gpr", &self.gpr)
            .field("nonzero_vec_regs", &nonzero_vecs)
            .field("fpcr", &format_args!("{:#x}", self.fpcr))
            .field("fpsr", &format_args!("{:#x}", self.fpsr))
            .field("excl_addr", &self.excl_addr)
            .finish()
    }
}

impl Default for CpuContextRegs {
    fn default() -> Self {
        Self::new(GuestIsa::Arm64Aarch64)
    }
}

impl CpuContextRegs {
    /// Creates a zero-initialized guest register context configured for `isa`.
    #[must_use]
    pub const fn new(isa: GuestIsa) -> Self {
        Self {
            isa,
            gpr: [0; 32],
            vec_regs: [0; 128],
            pc: 0,
            sp: 0,
            lr: 0,
            ctr_or_hi: 0,
            xer_or_lo: 0,
            flags: 0,
            fpcr: 0,
            fpsr: 0,
            tpidr: 0,
            tpidrro: 0,
            excl_addr: None,
            excl_val: 0,
        }
    }

    /// Reads general-purpose register `index`, honoring hardwired-zero and 32-bit ISA rules.
    #[must_use]
    pub const fn gpr(&self, index: usize) -> u64 {
        if index >= 32 {
            return 0;
        }
        match self.isa {
            GuestIsa::Mips64N64 if index == 0 => 0,
            GuestIsa::Arm64Aarch64 if index == 31 => 0,
            GuestIsa::X86_32 => {
                if index < 8 {
                    self.gpr[index] & 0xFFFF_FFFF
                } else {
                    0
                }
            }
            _ => self.gpr[index],
        }
    }

    /// Writes general-purpose register `index`, honoring hardwired-zero and 32-bit ISA rules.
    pub fn set_gpr(&mut self, index: usize, value: u64) {
        if index >= 32 {
            return;
        }
        match self.isa {
            GuestIsa::Mips64N64 if index == 0 => {}
            GuestIsa::Arm64Aarch64 if index == 31 => {}
            GuestIsa::X86_32 => {
                if index < 8 {
                    self.gpr[index] = value & 0xFFFF_FFFF;
                    if index == 4 {
                        self.sp = self.gpr[index];
                    }
                }
            }
            GuestIsa::Mips64N64 => {
                self.gpr[index] = value;
                if index == 29 {
                    self.sp = value;
                } else if index == 31 {
                    self.lr = value;
                }
            }
            GuestIsa::Ppc64Xenon => {
                self.gpr[index] = value;
                if index == 1 {
                    self.sp = value;
                }
            }
            GuestIsa::Arm64Aarch64 => {
                self.gpr[index] = value;
                if index == 30 {
                    self.lr = value;
                }
            }
        }
    }

    /// Reads a 128-bit SIMD vector register (`V0..V31` NEON, `VR0..VR127` VMX128, `XMM0..XMM7`).
    #[must_use]
    pub const fn vec128(&self, index: usize) -> u128 {
        if index < self.isa.vector_reg_count() {
            self.vec_regs[index]
        } else {
            0
        }
    }

    /// Writes a 128-bit SIMD vector register if `index` is valid for the active ISA.
    pub fn set_vec128(&mut self, index: usize, value: u128) {
        if index < self.isa.vector_reg_count() {
            self.vec_regs[index] = value;
        }
    }

    /// Unpacks a 128-bit vector register into four `f32` lanes (`[lane0, lane1, lane2, lane3]`).
    #[must_use]
    pub fn vec_f32x4(&self, index: usize) -> [f32; 4] {
        let raw = self.vec128(index);
        [
            f32::from_bits(raw as u32),
            f32::from_bits((raw >> 32) as u32),
            f32::from_bits((raw >> 64) as u32),
            f32::from_bits((raw >> 96) as u32),
        ]
    }

    /// Packs four `f32` lanes into a 128-bit vector register.
    pub fn set_vec_f32x4(&mut self, index: usize, lanes: [f32; 4]) {
        let packed = u128::from(lanes[0].to_bits())
            | (u128::from(lanes[1].to_bits()) << 32)
            | (u128::from(lanes[2].to_bits()) << 64)
            | (u128::from(lanes[3].to_bits()) << 96);
        self.set_vec128(index, packed);
    }

    /// Updates packed `NZCV` condition flags in bits `31..28` (matching `nxrs` `Cpu::nzcv`).
    pub fn set_nzcv(&mut self, negative: bool, zero: bool, carry: bool, overflow: bool) {
        let mask = 0xF000_0000_u64;
        let bits = ((u64::from(negative)) << 31)
            | ((u64::from(zero)) << 30)
            | ((u64::from(carry)) << 29)
            | ((u64::from(overflow)) << 28);
        self.flags = (self.flags & !mask) | bits;
    }

    /// Returns `(negative, zero, carry, overflow)` from bits `31..28`.
    #[must_use]
    pub const fn nzcv(&self) -> (bool, bool, bool, bool) {
        (
            ((self.flags >> 31) & 1) != 0,
            ((self.flags >> 30) & 1) != 0,
            ((self.flags >> 29) & 1) != 0,
            ((self.flags >> 28) & 1) != 0,
        )
    }

    /// Reads an integer calling-convention argument slot (`x0..x7` ARM64, `r3..r10` PPC64, `r4..r7` MIPS64).
    #[must_use]
    pub const fn abi_arg_reg(&self, arg_index: usize) -> Option<u64> {
        match self.isa {
            GuestIsa::Arm64Aarch64 if arg_index < 8 => Some(self.gpr(arg_index)),
            GuestIsa::Ppc64Xenon if arg_index < 8 => Some(self.gpr(3 + arg_index)),
            GuestIsa::Mips64N64 if arg_index < 4 => Some(self.gpr(4 + arg_index)),
            _ => None,
        }
    }

    /// Writes the primary integer return register for the active ISA (`x0`, `r3`, `r2`, or `eax`).
    pub fn set_abi_return_u64(&mut self, value: u64) {
        match self.isa {
            GuestIsa::Arm64Aarch64 => self.set_gpr(0, value),
            GuestIsa::Ppc64Xenon => self.set_gpr(3, value),
            GuestIsa::Mips64N64 => self.set_gpr(2, value),
            GuestIsa::X86_32 => self.set_gpr(0, value),
        }
    }

    /// Begins an exclusive memory reservation (`LDXR`/`LL`/`LWARX`).
    pub fn begin_exclusive(&mut self, addr: u64, value: u64) {
        self.excl_addr = Some(addr);
        self.excl_val = value;
    }

    /// Attempts to complete an exclusive reservation (`STXR`/`SC`/`STWCX.`).
    pub fn try_commit_exclusive(&mut self, addr: u64, current_value: u64) -> bool {
        let ok = self.excl_addr == Some(addr) && self.excl_val == current_value;
        self.excl_addr = None;
        ok
    }
}

/// Guest memory access classification for fault diagnostics.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum MemoryAccessKind {
    Read,
    Write,
    Execute,
}

/// Page protection flags (`R` / `W` / `X`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct PagePermissions {
    pub read: bool,
    pub write: bool,
    pub execute: bool,
}

impl PagePermissions {
    pub const NONE: Self = Self {
        read: false,
        write: false,
        execute: false,
    };
    pub const READ: Self = Self {
        read: true,
        write: false,
        execute: false,
    };
    pub const READ_WRITE: Self = Self {
        read: true,
        write: true,
        execute: false,
    };
    pub const READ_EXECUTE: Self = Self {
        read: true,
        write: false,
        execute: true,
    };
    pub const WRITE_EXECUTE: Self = Self {
        read: false,
        write: true,
        execute: true,
    };
    pub const RWX: Self = Self {
        read: true,
        write: true,
        execute: true,
    };

    /// Returns `true` when both `write` and `execute` permissions are simultaneously enabled (`W^X` violation).
    #[must_use]
    pub const fn is_wx(self) -> bool {
        self.write && self.execute
    }

    /// Returns `true` if `access` is permitted by these flags.
    #[must_use]
    pub const fn allows(self, access: MemoryAccessKind) -> bool {
        match access {
            MemoryAccessKind::Read => self.read,
            MemoryAccessKind::Write => self.write,
            MemoryAccessKind::Execute => self.execute,
        }
    }
}

/// Policy governing `W^X` (Write XOR Execute) enforcement in [`GuestPagedMemory`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum WxPolicy {
    /// Rejects any `W+X` mapping/protection change and blocks executing writable or writing executable pages.
    #[default]
    Strict,
    /// Allows legacy self-modifying-code mappings (e.g., DOS/x86 loaders) while still checking R/W/X bits.
    Permissive,
}

/// Semantic tag attached to a virtual memory region (mirrors Switch `QueryMemory` states).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum MemoryRegionTag {
    Code,
    Data,
    Stack,
    Heap,
    Tls,
    Alias,
    Mmio,
}

/// Snapshot metadata describing a single mapped virtual page.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GuestPageInfo {
    pub page_base: u64,
    pub page_size: u64,
    pub permissions: PagePermissions,
    pub tag: MemoryRegionTag,
}

/// Checked memory fault raised by [`GuestPagedMemory`] without UB or host pointer casts.
#[derive(Clone, PartialEq, Eq, Debug, Error, Serialize, Deserialize)]
pub enum MemoryFault {
    #[error("invalid page size {0} (must be power of two >= 4096)")]
    InvalidPageSize(u64),
    #[error("zero-sized virtual memory operation at {addr:#x}")]
    ZeroSizedRange { addr: u64 },
    #[error("virtual address range overflow: addr={addr:#x}, size={size:#x}")]
    AddressRangeOverflow { addr: u64, size: u64 },
    #[error("unaligned region {addr:#x} (+{size:#x}) for page size {page_size:#x}")]
    UnalignedRegion {
        addr: u64,
        size: u64,
        page_size: u64,
    },
    #[error("page overlap at {page_base:#x}")]
    RegionOverlap { page_base: u64 },
    #[error("unmapped guest page at {addr:#x} during {access:?}")]
    UnmappedPage { addr: u64, access: MemoryAccessKind },
    #[error("permission denied at {addr:#x} during {access:?} (page perms: {permissions:?})")]
    PermissionDenied {
        addr: u64,
        access: MemoryAccessKind,
        permissions: PagePermissions,
    },
    #[error("W^X policy violation at {addr:#x} (permissions: {permissions:?})")]
    WriteExecuteViolation {
        addr: u64,
        permissions: PagePermissions,
    },
    #[error(
        "guest memory pool limit exceeded: requested={requested_bytes} bytes, limit={limit_bytes} bytes"
    )]
    MemoryLimitExceeded {
        requested_bytes: u64,
        limit_bytes: u64,
    },
}

#[derive(Clone, Debug)]
struct GuestPage {
    data: Vec<u8>,
    permissions: PagePermissions,
    tag: MemoryRegionTag,
}

/// Bounds-checked, endian-aware guest virtual page table with zero `unsafe` host pointer casts.
#[derive(Clone, Debug)]
pub struct GuestPagedMemory {
    endian: Endian,
    page_size: u64,
    wx_policy: WxPolicy,
    memory_limit_bytes: Option<u64>,
    pages: BTreeMap<u64, GuestPage>,
    fault_log: Vec<MemoryFault>,
}

impl Default for GuestPagedMemory {
    fn default() -> Self {
        Self::new(GuestIsa::Arm64Aarch64)
    }
}

impl GuestPagedMemory {
    /// Creates an empty guest virtual address space configured with `isa`'s native endianness and strict `W^X`.
    #[must_use]
    pub fn new(isa: GuestIsa) -> Self {
        Self {
            endian: isa.endianness(),
            page_size: DEFAULT_PAGE_SIZE,
            wx_policy: WxPolicy::Strict,
            memory_limit_bytes: None,
            pages: BTreeMap::new(),
            fault_log: Vec::new(),
        }
    }

    /// Creates a custom virtual page table with explicit endianness, page size, `W^X` policy, and pool cap.
    pub fn with_config(
        endian: Endian,
        page_size: u64,
        wx_policy: WxPolicy,
        memory_limit_bytes: Option<u64>,
    ) -> Result<Self, MemoryFault> {
        if page_size < DEFAULT_PAGE_SIZE || !page_size.is_power_of_two() {
            return Err(MemoryFault::InvalidPageSize(page_size));
        }
        Ok(Self {
            endian,
            page_size,
            wx_policy,
            memory_limit_bytes,
            pages: BTreeMap::new(),
            fault_log: Vec::new(),
        })
    }

    /// Active guest byte order.
    #[must_use]
    pub const fn endian(&self) -> Endian {
        self.endian
    }

    /// Virtual page size in bytes.
    #[must_use]
    pub const fn page_size(&self) -> u64 {
        self.page_size
    }

    /// Current `W^X` enforcement policy.
    #[must_use]
    pub const fn wx_policy(&self) -> WxPolicy {
        self.wx_policy
    }

    /// Total mapped guest bytes across all committed pages.
    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        (self.pages.len() as u64).saturating_mul(self.page_size)
    }

    /// Total number of mapped virtual pages.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Chronological log of memory faults observed by checked operations.
    #[must_use]
    pub fn fault_log(&self) -> &[MemoryFault] {
        &self.fault_log
    }

    /// Clears recorded memory faults.
    pub fn clear_fault_log(&mut self) {
        self.fault_log.clear();
    }

    fn record_fault(&mut self, fault: MemoryFault) -> MemoryFault {
        self.fault_log.push(fault.clone());
        fault
    }

    fn validate_page_range(&self, base_addr: u64, size: u64) -> Result<u64, MemoryFault> {
        if size == 0 {
            return Err(MemoryFault::ZeroSizedRange { addr: base_addr });
        }
        let end = base_addr
            .checked_add(size)
            .ok_or(MemoryFault::AddressRangeOverflow {
                addr: base_addr,
                size,
            })?;
        let mask = self.page_size - 1;
        if (base_addr & mask) != 0 || (size & mask) != 0 {
            return Err(MemoryFault::UnalignedRegion {
                addr: base_addr,
                size,
                page_size: self.page_size,
            });
        }
        Ok(end)
    }

    /// Maps zero-initialized virtual pages across `[base_addr, base_addr + size)`.
    pub fn map_region(
        &mut self,
        base_addr: u64,
        size: u64,
        permissions: PagePermissions,
        tag: MemoryRegionTag,
    ) -> Result<(), MemoryFault> {
        if self.wx_policy == WxPolicy::Strict && permissions.is_wx() {
            return Err(self.record_fault(MemoryFault::WriteExecuteViolation {
                addr: base_addr,
                permissions,
            }));
        }
        let end = self.validate_page_range(base_addr, size)?;

        if let Some(limit) = self.memory_limit_bytes {
            let projected = self.mapped_bytes().saturating_add(size);
            if projected > limit {
                return Err(self.record_fault(MemoryFault::MemoryLimitExceeded {
                    requested_bytes: projected,
                    limit_bytes: limit,
                }));
            }
        }

        let mut cursor = base_addr;
        while cursor < end {
            if self.pages.contains_key(&cursor) {
                return Err(self.record_fault(MemoryFault::RegionOverlap { page_base: cursor }));
            }
            cursor += self.page_size;
        }

        let page_len = self.page_size as usize;
        let mut insert_addr = base_addr;
        while insert_addr < end {
            self.pages.insert(
                insert_addr,
                GuestPage {
                    data: vec![0; page_len],
                    permissions,
                    tag,
                },
            );
            insert_addr += self.page_size;
        }
        Ok(())
    }

    /// Unmaps every page in `[base_addr, base_addr + size)`.
    pub fn unmap_region(&mut self, base_addr: u64, size: u64) -> Result<(), MemoryFault> {
        let end = self.validate_page_range(base_addr, size)?;
        let mut cursor = base_addr;
        while cursor < end {
            if !self.pages.contains_key(&cursor) {
                return Err(self.record_fault(MemoryFault::UnmappedPage {
                    addr: cursor,
                    access: MemoryAccessKind::Write,
                }));
            }
            cursor += self.page_size;
        }
        let mut remove_addr = base_addr;
        while remove_addr < end {
            self.pages.remove(&remove_addr);
            remove_addr += self.page_size;
        }
        Ok(())
    }

    /// Updates page permissions across `[base_addr, base_addr + size)`, enforcing `W^X`.
    pub fn protect_region(
        &mut self,
        base_addr: u64,
        size: u64,
        permissions: PagePermissions,
    ) -> Result<(), MemoryFault> {
        if self.wx_policy == WxPolicy::Strict && permissions.is_wx() {
            return Err(self.record_fault(MemoryFault::WriteExecuteViolation {
                addr: base_addr,
                permissions,
            }));
        }
        let end = self.validate_page_range(base_addr, size)?;
        let mut cursor = base_addr;
        while cursor < end {
            if !self.pages.contains_key(&cursor) {
                return Err(self.record_fault(MemoryFault::UnmappedPage {
                    addr: cursor,
                    access: MemoryAccessKind::Write,
                }));
            }
            cursor += self.page_size;
        }
        let mut upd_addr = base_addr;
        while upd_addr < end {
            if let Some(page) = self.pages.get_mut(&upd_addr) {
                page.permissions = permissions;
            }
            upd_addr += self.page_size;
        }
        Ok(())
    }

    /// Queries metadata for the page containing `addr`.
    #[must_use]
    pub fn query_page(&self, addr: u64) -> Option<GuestPageInfo> {
        let page_base = addr & !(self.page_size - 1);
        self.pages.get(&page_base).map(|page| GuestPageInfo {
            page_base,
            page_size: self.page_size,
            permissions: page.permissions,
            tag: page.tag,
        })
    }

    fn check_page_access(
        &self,
        page_addr: u64,
        fault_addr: u64,
        access: MemoryAccessKind,
    ) -> Result<&GuestPage, MemoryFault> {
        let page = self
            .pages
            .get(&page_addr)
            .ok_or(MemoryFault::UnmappedPage {
                addr: fault_addr,
                access,
            })?;
        if self.wx_policy == WxPolicy::Strict && page.permissions.is_wx() {
            return Err(MemoryFault::WriteExecuteViolation {
                addr: fault_addr,
                permissions: page.permissions,
            });
        }
        if !page.permissions.allows(access) {
            return Err(MemoryFault::PermissionDenied {
                addr: fault_addr,
                access,
                permissions: page.permissions,
            });
        }
        Ok(page)
    }

    /// Non-mutating read across arbitrary page boundaries without modifying the fault log.
    pub fn peek_bytes(
        &self,
        addr: u64,
        out: &mut [u8],
        access: MemoryAccessKind,
    ) -> Result<(), MemoryFault> {
        if out.is_empty() {
            return Ok(());
        }
        let size = out.len() as u64;
        addr.checked_add(size)
            .ok_or(MemoryFault::AddressRangeOverflow { addr, size })?;

        let mask = self.page_size - 1;
        let mut remaining = out;
        let mut cursor = addr;
        while !remaining.is_empty() {
            let page_base = cursor & !mask;
            let page_off = (cursor & mask) as usize;
            let page = self.check_page_access(page_base, cursor, access)?;
            let chunk = remaining.len().min(page.data.len() - page_off);
            remaining[..chunk].copy_from_slice(&page.data[page_off..page_off + chunk]);
            remaining = &mut remaining[chunk..];
            cursor += chunk as u64;
        }
        Ok(())
    }

    /// Reads `out.len()` bytes starting at `addr`, checking `Read` permission and logging faults.
    pub fn read_bytes(&mut self, addr: u64, out: &mut [u8]) -> Result<(), MemoryFault> {
        if let Err(err) = self.peek_bytes(addr, out, MemoryAccessKind::Read) {
            return Err(self.record_fault(err));
        }
        Ok(())
    }

    /// Writes `data` starting at `addr`, checking `Write` permission (never allowing writes to `W^X` pages).
    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), MemoryFault> {
        if data.is_empty() {
            return Ok(());
        }
        let size = data.len() as u64;
        if addr.checked_add(size).is_none() {
            return Err(self.record_fault(MemoryFault::AddressRangeOverflow { addr, size }));
        }

        let mask = self.page_size - 1;
        // Validate all destination pages atomically before mutating any bytes.
        {
            let mut left = data.len();
            let mut cursor = addr;
            while left > 0 {
                let page_base = cursor & !mask;
                let page_off = (cursor & mask) as usize;
                if let Err(err) = self.check_page_access(page_base, cursor, MemoryAccessKind::Write)
                {
                    return Err(self.record_fault(err));
                }
                let chunk = left.min((self.page_size as usize) - page_off);
                left -= chunk;
                cursor += chunk as u64;
            }
        }

        let mut remaining = data;
        let mut cursor = addr;
        while !remaining.is_empty() {
            let page_base = cursor & !mask;
            let page_off = (cursor & mask) as usize;
            let Some(page) = self.pages.get_mut(&page_base) else {
                return Err(self.record_fault(MemoryFault::UnmappedPage {
                    addr: cursor,
                    access: MemoryAccessKind::Write,
                }));
            };
            let chunk = remaining.len().min(page.data.len() - page_off);
            page.data[page_off..page_off + chunk].copy_from_slice(&remaining[..chunk]);
            remaining = &remaining[chunk..];
            cursor += chunk as u64;
        }
        Ok(())
    }

    /// Fetches a 32-bit instruction word at `pc`, requiring `Execute` permission and honoring endianness.
    pub fn fetch_instruction_u32(&mut self, pc: u64) -> Result<u32, MemoryFault> {
        let mut buf = [0u8; 4];
        if let Err(err) = self.peek_bytes(pc, &mut buf, MemoryAccessKind::Execute) {
            return Err(self.record_fault(err));
        }
        Ok(match self.endian {
            Endian::Little => u32::from_le_bytes(buf),
            Endian::Big => u32::from_be_bytes(buf),
        })
    }

    /// Reads an unsigned 8-bit integer from guest memory.
    pub fn read_u8(&mut self, addr: u64) -> Result<u8, MemoryFault> {
        let mut buf = [0u8; 1];
        self.read_bytes(addr, &mut buf)?;
        Ok(buf[0])
    }

    /// Reads an endian-aware unsigned 16-bit integer from guest memory.
    pub fn read_u16(&mut self, addr: u64) -> Result<u16, MemoryFault> {
        let mut buf = [0u8; 2];
        self.read_bytes(addr, &mut buf)?;
        Ok(match self.endian {
            Endian::Little => u16::from_le_bytes(buf),
            Endian::Big => u16::from_be_bytes(buf),
        })
    }

    /// Reads an endian-aware unsigned 32-bit integer from guest memory.
    pub fn read_u32(&mut self, addr: u64) -> Result<u32, MemoryFault> {
        let mut buf = [0u8; 4];
        self.read_bytes(addr, &mut buf)?;
        Ok(match self.endian {
            Endian::Little => u32::from_le_bytes(buf),
            Endian::Big => u32::from_be_bytes(buf),
        })
    }

    /// Reads an endian-aware unsigned 64-bit integer from guest memory.
    pub fn read_u64(&mut self, addr: u64) -> Result<u64, MemoryFault> {
        let mut buf = [0u8; 8];
        self.read_bytes(addr, &mut buf)?;
        Ok(match self.endian {
            Endian::Little => u64::from_le_bytes(buf),
            Endian::Big => u64::from_be_bytes(buf),
        })
    }

    /// Reads an endian-aware `f32` from guest memory.
    pub fn read_f32(&mut self, addr: u64) -> Result<f32, MemoryFault> {
        Ok(f32::from_bits(self.read_u32(addr)?))
    }

    /// Reads an endian-aware `f64` from guest memory.
    pub fn read_f64(&mut self, addr: u64) -> Result<f64, MemoryFault> {
        Ok(f64::from_bits(self.read_u64(addr)?))
    }

    /// Writes an unsigned 8-bit integer to guest memory.
    pub fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), MemoryFault> {
        self.write_bytes(addr, &[val])
    }

    /// Writes an endian-aware unsigned 16-bit integer to guest memory.
    pub fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), MemoryFault> {
        let bytes = match self.endian {
            Endian::Little => val.to_le_bytes(),
            Endian::Big => val.to_be_bytes(),
        };
        self.write_bytes(addr, &bytes)
    }

    /// Writes an endian-aware unsigned 32-bit integer to guest memory.
    pub fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), MemoryFault> {
        let bytes = match self.endian {
            Endian::Little => val.to_le_bytes(),
            Endian::Big => val.to_be_bytes(),
        };
        self.write_bytes(addr, &bytes)
    }

    /// Writes an endian-aware unsigned 64-bit integer to guest memory.
    pub fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), MemoryFault> {
        let bytes = match self.endian {
            Endian::Little => val.to_le_bytes(),
            Endian::Big => val.to_be_bytes(),
        };
        self.write_bytes(addr, &bytes)
    }

    /// Writes an endian-aware `f32` to guest memory.
    pub fn write_f32(&mut self, addr: u64, val: f32) -> Result<(), MemoryFault> {
        self.write_u32(addr, val.to_bits())
    }

    /// Writes an endian-aware `f64` to guest memory.
    pub fn write_f64(&mut self, addr: u64, val: f64) -> Result<(), MemoryFault> {
        self.write_u64(addr, val.to_bits())
    }

    /// Reads a NUL-terminated UTF-8/ASCII C string up to `max_bytes` (mirrors `nxrs::rt::guest_cstr`).
    pub fn read_cstr(&mut self, addr: u64, max_bytes: usize) -> Result<String, MemoryFault> {
        let mut bytes = Vec::with_capacity(max_bytes.min(256));
        for offset in 0..max_bytes {
            let b = self.read_u8(addr.saturating_add(offset as u64))?;
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Identifier of a statically lifted Rust function inside [`AotDispatchTable`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct LiftedFnId(pub u32);

/// Control-flow outcome returned by a lifted Rust guest function handler.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum DispatchOutcome {
    /// Function returned normally via link register / guest stack.
    Returned,
    /// Function performed a tail or indirect jump to `target_pc`.
    IndirectJump(u64),
    /// Function triggered a kernel supervisor/syscall request.
    Svc { imm: u32, return_pc: u64 },
    /// Guest requested clean process termination.
    Halted,
}

/// Function signature for statically lifted Rust guest functions.
pub type LiftedFnHandler = fn(&mut CpuContextRegs, &mut GuestPagedMemory) -> DispatchOutcome;

/// Entry inside [`AotDispatchTable`] mapping a guest virtual PC to a lifted Rust function.
#[derive(Clone)]
pub struct LiftedFnEntry {
    pub id: LiftedFnId,
    pub guest_pc: u64,
    pub symbol: String,
    pub handler: Option<LiftedFnHandler>,
    pub call_count: u64,
}

impl fmt::Debug for LiftedFnEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiftedFnEntry")
            .field("id", &self.id)
            .field("guest_pc", &format_args!("{:#x}", self.guest_pc))
            .field("symbol", &self.symbol)
            .field("has_handler", &self.handler.is_some())
            .field("call_count", &self.call_count)
            .finish()
    }
}

/// Recorded indirect-branch destination missing from AOT lifted coverage (mirrors `nxrs` `discovered.tsv`).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct UnliftedTargetRecord {
    pub guest_pc: u64,
    pub last_caller_pc: Option<u64>,
    pub hit_count: u64,
    /// Up to four instruction words sampled at `guest_pc` to fingerprint code revisions.
    pub insn_stamp: Option<[u32; 4]>,
}

/// Errors returned by [`AotDispatchTable`] resolution or invocation.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum DispatchError {
    #[error(
        "guest PC {guest_pc:#x} is misaligned (required alignment: {required_alignment} bytes)"
    )]
    MisalignedTarget {
        guest_pc: u64,
        required_alignment: u64,
    },
    #[error("duplicate lifted entry at guest PC {guest_pc:#x}")]
    DuplicateGuestPc { guest_pc: u64 },
    #[error("unlifted indirect-branch target {guest_pc:#x} (caller: {caller_pc:?})")]
    UnliftedTarget {
        guest_pc: u64,
        caller_pc: Option<u64>,
    },
    #[error("lifted entry {fn_id:?} at {guest_pc:#x} has no bound Rust handler")]
    MissingHandler { guest_pc: u64, fn_id: LiftedFnId },
}

/// Summary metrics for iterative AOT decompilation coverage.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AotCoverageReport {
    pub lifted_functions: usize,
    pub bound_handlers: usize,
    pub total_dispatches: u64,
    pub unique_unlifted_targets: usize,
    pub total_unlifted_hits: u64,
}

/// Maps guest virtual PCs (`u64`) to lifted Rust function IDs/handlers while cleanly logging
/// unlifted indirect-branch destinations for iterative static-recomp coverage expansion.
#[derive(Clone, Debug)]
pub struct AotDispatchTable {
    isa: GuestIsa,
    entries: BTreeMap<u64, LiftedFnEntry>,
    by_id: BTreeMap<LiftedFnId, u64>,
    unlifted_targets: BTreeMap<u64, UnliftedTargetRecord>,
    total_dispatches: u64,
}

impl AotDispatchTable {
    /// Creates an empty dispatch table enforcing `isa`'s instruction alignment.
    #[must_use]
    pub fn new(isa: GuestIsa) -> Self {
        Self {
            isa,
            entries: BTreeMap::new(),
            by_id: BTreeMap::new(),
            unlifted_targets: BTreeMap::new(),
            total_dispatches: 0,
        }
    }

    /// Registers a lifted Rust function ID and executable handler at `guest_pc`.
    pub fn register_lifted(
        &mut self,
        guest_pc: u64,
        id: LiftedFnId,
        symbol: impl Into<String>,
        handler: LiftedFnHandler,
    ) -> Result<(), DispatchError> {
        self.insert_entry(guest_pc, id, symbol, Some(handler))
    }

    /// Registers metadata for a lifted function ID without binding a live handler.
    pub fn register_metadata(
        &mut self,
        guest_pc: u64,
        id: LiftedFnId,
        symbol: impl Into<String>,
    ) -> Result<(), DispatchError> {
        self.insert_entry(guest_pc, id, symbol, None)
    }

    fn insert_entry(
        &mut self,
        guest_pc: u64,
        id: LiftedFnId,
        symbol: impl Into<String>,
        handler: Option<LiftedFnHandler>,
    ) -> Result<(), DispatchError> {
        let align = self.isa.insn_alignment();
        if !guest_pc.is_multiple_of(align) {
            return Err(DispatchError::MisalignedTarget {
                guest_pc,
                required_alignment: align,
            });
        }
        if self.entries.contains_key(&guest_pc) {
            return Err(DispatchError::DuplicateGuestPc { guest_pc });
        }
        self.entries.insert(
            guest_pc,
            LiftedFnEntry {
                id,
                guest_pc,
                symbol: symbol.into(),
                handler,
                call_count: 0,
            },
        );
        self.by_id.insert(id, guest_pc);
        self.unlifted_targets.remove(&guest_pc);
        Ok(())
    }

    /// Looks up a lifted entry by guest virtual PC.
    #[must_use]
    pub fn lookup(&self, guest_pc: u64) -> Option<&LiftedFnEntry> {
        self.entries.get(&guest_pc)
    }

    /// Looks up a lifted entry by [`LiftedFnId`].
    #[must_use]
    pub fn lookup_by_id(&self, id: LiftedFnId) -> Option<&LiftedFnEntry> {
        let pc = self.by_id.get(&id)?;
        self.entries.get(pc)
    }

    /// Dispatches an indirect branch / call to `target_pc`, recording any unlifted target cleanly.
    pub fn dispatch(
        &mut self,
        target_pc: u64,
        caller_pc: Option<u64>,
        regs: &mut CpuContextRegs,
        mem: &mut GuestPagedMemory,
    ) -> Result<DispatchOutcome, DispatchError> {
        let align = self.isa.insn_alignment();
        if !target_pc.is_multiple_of(align) {
            return Err(DispatchError::MisalignedTarget {
                guest_pc: target_pc,
                required_alignment: align,
            });
        }

        if let Some(entry) = self.entries.get_mut(&target_pc) {
            entry.call_count += 1;
            self.total_dispatches += 1;
            let handler = entry.handler.ok_or(DispatchError::MissingHandler {
                guest_pc: target_pc,
                fn_id: entry.id,
            })?;
            regs.pc = target_pc;
            return Ok(handler(regs, mem));
        }

        self.record_unlifted_target(target_pc, caller_pc, Some(mem));
        Err(DispatchError::UnliftedTarget {
            guest_pc: target_pc,
            caller_pc,
        })
    }

    /// Records an unlifted indirect-branch destination without panicking.
    pub fn record_unlifted_target(
        &mut self,
        guest_pc: u64,
        caller_pc: Option<u64>,
        mem: Option<&GuestPagedMemory>,
    ) {
        let insn_stamp = mem.and_then(|m| sample_insn_stamp(m, guest_pc));
        let rec = self
            .unlifted_targets
            .entry(guest_pc)
            .or_insert_with(|| UnliftedTargetRecord {
                guest_pc,
                last_caller_pc: caller_pc,
                hit_count: 0,
                insn_stamp,
            });
        rec.hit_count += 1;
        if caller_pc.is_some() {
            rec.last_caller_pc = caller_pc;
        }
        if rec.insn_stamp.is_none() {
            rec.insn_stamp = insn_stamp;
        }
    }

    /// Returns all unlifted indirect-branch targets recorded during execution, sorted by `guest_pc`.
    #[must_use]
    pub fn unlifted_targets(&self) -> Vec<&UnliftedTargetRecord> {
        self.unlifted_targets.values().collect()
    }

    /// Computes AOT coverage metrics for iterative recompilation reporting.
    #[must_use]
    pub fn coverage_report(&self) -> AotCoverageReport {
        let bound_handlers = self
            .entries
            .values()
            .filter(|e| e.handler.is_some())
            .count();
        let total_unlifted_hits = self.unlifted_targets.values().map(|r| r.hit_count).sum();
        AotCoverageReport {
            lifted_functions: self.entries.len(),
            bound_handlers,
            total_dispatches: self.total_dispatches,
            unique_unlifted_targets: self.unlifted_targets.len(),
            total_unlifted_hits,
        }
    }

    /// Exports discovered unlifted branch targets in `nxrs` `discovered.tsv` format.
    #[must_use]
    pub fn export_discovered_tsv(&self) -> String {
        let mut out = String::from("guest_pc\tcaller_pc\thit_count\tinsn_stamp\n");
        for rec in self.unlifted_targets.values() {
            let caller = rec
                .last_caller_pc
                .map_or_else(|| "-".to_string(), |c| format!("{c:#x}"));
            let stamp = rec.insn_stamp.map_or_else(
                || "-".to_string(),
                |w| format!("{:08x}:{:08x}:{:08x}:{:08x}", w[0], w[1], w[2], w[3]),
            );
            out.push_str(&format!(
                "{:#x}\t{caller}\t{}\t{stamp}\n",
                rec.guest_pc, rec.hit_count
            ));
        }
        out
    }
}

fn sample_insn_stamp(mem: &GuestPagedMemory, guest_pc: u64) -> Option<[u32; 4]> {
    let mut raw = [0u8; 16];
    mem.peek_bytes(guest_pc, &mut raw, MemoryAccessKind::Execute)
        .ok()?;
    let mut words = [0u32; 4];
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
        words[i] = match mem.endian() {
            Endian::Little => u32::from_le_bytes(arr),
            Endian::Big => u32::from_be_bytes(arr),
        };
    }
    Some(words)
}

/// Canonical Switch / Horizon-inspired SVC numbers routed by [`HleServiceRouter`].
pub mod svc_id {
    pub const MAP_MEMORY: u32 = 0x04;
    pub const UNMAP_MEMORY: u32 = 0x05;
    pub const SET_MEMORY_PERMISSION: u32 = 0x02;
    pub const QUERY_MEMORY: u32 = 0x06;
    pub const EXIT_PROCESS: u32 = 0x07;
    pub const SLEEP_THREAD: u32 = 0x0B;
    pub const GET_SYSTEM_TICK: u32 = 0x1E;
    /// Clean-room Foreplay vsync / VI retrace yield SVC (`0x7F` reserved in Horizon user SVC space).
    pub const WAIT_VSYNC: u32 = 0x7F;
}

/// Result returned when `svc_wait_vsync` yields cleanly to [`OracleClock`].
#[derive(Clone, PartialEq, Debug)]
pub struct VsyncYield {
    pub input_frame: u64,
    pub executed_physics_steps: u64,
    pub virtual_clock_ns: u64,
    pub permits: Vec<PhysicsPermit>,
}

/// Result returned when `svc_sleep` advances virtual deterministic time on [`OracleClock`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HleSleepResult {
    pub requested_ns: u64,
    pub yielded_input_frames: u64,
    pub virtual_clock_ns: u64,
}

/// Recorded HLE kernel service call for differential auditing.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum HleServiceEvent {
    Sleep {
        duration_ns: u64,
        yielded_frames: u64,
        virtual_clock_ns: u64,
    },
    MapMemory {
        addr: u64,
        size: u64,
        permissions: PagePermissions,
        tag: MemoryRegionTag,
    },
    UnmapMemory {
        addr: u64,
        size: u64,
    },
    WaitVsync {
        input_frame: u64,
        permits_stepped: usize,
        virtual_clock_ns: u64,
    },
    CustomSvc {
        svc_num: u32,
        name: String,
    },
}

/// Custom SVC handler signature registered on [`HleServiceRouter`].
pub type CustomSvcHandler =
    fn(&mut CpuContextRegs, &mut GuestPagedMemory, &mut OracleClock) -> Result<(), HleServiceError>;

#[derive(Clone)]
struct CustomSvcEntry {
    name: String,
    handler: CustomSvcHandler,
}

impl fmt::Debug for CustomSvcEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomSvcEntry")
            .field("name", &self.name)
            .finish()
    }
}

/// Errors returned by [`HleServiceRouter`].
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum HleServiceError {
    #[error("guest memory fault during HLE service call: {0}")]
    MemoryFault(#[from] MemoryFault),
    #[error("oracle clock synchronization error: {0}")]
    ClockError(#[from] RecompManifestError),
    #[error("unimplemented HLE SVC {svc_num:#04x}")]
    UnimplementedSvc { svc_num: u32 },
    #[error("unimplemented HLE named service '{name}'")]
    UnimplementedNamedService { name: String },
    #[error("invalid HLE permission bits {bits:#x}")]
    InvalidPermissionBits { bits: u64 },
}

/// `nxrs`-style High-Level Emulation (HLE) kernel service & syscall router whose blocking primitives
/// (`svc_sleep`, `svc_wait_vsync`) yield deterministically to [`OracleClock`] instead of OS sleep.
#[derive(Clone, Debug, Default)]
pub struct HleServiceRouter {
    virtual_clock_ns: u64,
    sleep_calls: u64,
    vsync_calls: u64,
    custom_svcs: BTreeMap<u32, CustomSvcEntry>,
    unimplemented_svcs: BTreeSet<u32>,
    event_log: Vec<HleServiceEvent>,
}

impl HleServiceRouter {
    /// Creates a fresh [`HleServiceRouter`] at virtual time `0 ns`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Elapsed deterministic virtual time in nanoseconds.
    #[must_use]
    pub const fn virtual_clock_ns(&self) -> u64 {
        self.virtual_clock_ns
    }

    /// Total `svc_sleep` calls processed.
    #[must_use]
    pub const fn sleep_calls(&self) -> u64 {
        self.sleep_calls
    }

    /// Total `svc_wait_vsync` calls processed.
    #[must_use]
    pub const fn vsync_calls(&self) -> u64 {
        self.vsync_calls
    }

    /// Set of unimplemented SVC numbers encountered during guest execution (mirrors `nxos::watch::gaps`).
    #[must_use]
    pub fn unimplemented_svcs(&self) -> Vec<u32> {
        self.unimplemented_svcs.iter().copied().collect()
    }

    /// Chronological HLE service trace log.
    #[must_use]
    pub fn event_log(&self) -> &[HleServiceEvent] {
        &self.event_log
    }

    /// Registers or overrides a custom SVC number with an HLE Rust handler.
    pub fn register_svc(
        &mut self,
        svc_num: u32,
        name: impl Into<String>,
        handler: CustomSvcHandler,
    ) {
        self.custom_svcs.insert(
            svc_num,
            CustomSvcEntry {
                name: name.into(),
                handler,
            },
        );
        self.unimplemented_svcs.remove(&svc_num);
    }

    /// Deterministic `svc_sleep` (`SleepThread`): yields cleanly to `clock` without OS wall-clock sleeps.
    pub fn svc_sleep(
        &mut self,
        duration_ns: u64,
        clock: &mut OracleClock,
    ) -> Result<HleSleepResult, HleServiceError> {
        self.sleep_calls += 1;
        self.virtual_clock_ns = self.virtual_clock_ns.saturating_add(duration_ns);

        let target_frame = ((u128::from(self.virtual_clock_ns) * u128::from(clock.input_hz()))
            / 1_000_000_000_u128) as u64;

        let mut yielded_frames = 0u64;
        while clock.input_frame() < target_frame {
            while clock.consume_physics_permit().is_some() {}
            clock.begin_input_frame()?;
            while clock.consume_physics_permit().is_some() {}
            yielded_frames += 1;
        }

        self.event_log.push(HleServiceEvent::Sleep {
            duration_ns,
            yielded_frames,
            virtual_clock_ns: self.virtual_clock_ns,
        });

        Ok(HleSleepResult {
            requested_ns: duration_ns,
            yielded_input_frames: yielded_frames,
            virtual_clock_ns: self.virtual_clock_ns,
        })
    }

    /// Deterministic `svc_map_memory` (`MapMemory` / `VirtualAlloc`): maps zeroed checked virtual pages.
    pub fn svc_map_memory(
        &mut self,
        mem: &mut GuestPagedMemory,
        addr: u64,
        size: u64,
        permissions: PagePermissions,
        tag: MemoryRegionTag,
    ) -> Result<(), HleServiceError> {
        mem.map_region(addr, size, permissions, tag)?;
        self.event_log.push(HleServiceEvent::MapMemory {
            addr,
            size,
            permissions,
            tag,
        });
        Ok(())
    }

    /// Deterministic `svc_unmap_memory` (`UnmapMemory`): unmaps virtual pages cleanly.
    pub fn svc_unmap_memory(
        &mut self,
        mem: &mut GuestPagedMemory,
        addr: u64,
        size: u64,
    ) -> Result<(), HleServiceError> {
        mem.unmap_region(addr, size)?;
        self.event_log
            .push(HleServiceEvent::UnmapMemory { addr, size });
        Ok(())
    }

    /// Deterministic `svc_wait_vsync` (`VIWaitForRetrace` / `nn::vi` sync): drains any remaining
    /// physics permits of the active frame or advances one canonical input frame on [`OracleClock`].
    pub fn svc_wait_vsync(
        &mut self,
        clock: &mut OracleClock,
    ) -> Result<VsyncYield, HleServiceError> {
        self.vsync_calls += 1;
        let mut permits = Vec::with_capacity(clock.permits_per_input_frame() as usize);

        if clock.pending_permits() > 0 {
            while let Some(permit) = clock.consume_physics_permit() {
                permits.push(permit);
            }
        } else {
            clock.begin_input_frame()?;
            while let Some(permit) = clock.consume_physics_permit() {
                permits.push(permit);
            }
        }

        let input_frame = clock.input_frame();
        let frame_ns =
            ((u128::from(input_frame) * 1_000_000_000_u128) / u128::from(clock.input_hz())) as u64;
        if frame_ns > self.virtual_clock_ns {
            self.virtual_clock_ns = frame_ns;
        }

        self.event_log.push(HleServiceEvent::WaitVsync {
            input_frame,
            permits_stepped: permits.len(),
            virtual_clock_ns: self.virtual_clock_ns,
        });

        Ok(VsyncYield {
            input_frame,
            executed_physics_steps: clock.executed_physics_steps(),
            virtual_clock_ns: self.virtual_clock_ns,
            permits,
        })
    }

    /// Computes deterministic guest system tick count (`CNTFRQ_EL0` / `svcGetSystemTick`).
    #[must_use]
    pub const fn system_tick(&self, isa: GuestIsa) -> u64 {
        ((self.virtual_clock_ns as u128 * isa.default_tick_hz() as u128) / 1_000_000_000_u128)
            as u64
    }

    /// Routes an integer SVC request using `regs`'s ABI argument slots and updates return registers.
    pub fn dispatch_svc(
        &mut self,
        svc_num: u32,
        regs: &mut CpuContextRegs,
        mem: &mut GuestPagedMemory,
        clock: &mut OracleClock,
    ) -> Result<(), HleServiceError> {
        if let Some(entry) = self.custom_svcs.get(&svc_num).cloned() {
            (entry.handler)(regs, mem, clock)?;
            self.event_log.push(HleServiceEvent::CustomSvc {
                svc_num,
                name: entry.name,
            });
            return Ok(());
        }

        match svc_num {
            svc_id::SLEEP_THREAD => {
                let ns = regs.abi_arg_reg(0).unwrap_or(0);
                self.svc_sleep(ns, clock)?;
                regs.set_abi_return_u64(0);
                Ok(())
            }
            svc_id::MAP_MEMORY => {
                let addr = regs.abi_arg_reg(0).unwrap_or(0);
                let size = regs.abi_arg_reg(1).unwrap_or(0);
                let perm_bits = regs.abi_arg_reg(2).unwrap_or(3);
                let perms = decode_perm_bits(perm_bits)?;
                self.svc_map_memory(mem, addr, size, perms, MemoryRegionTag::Heap)?;
                regs.set_abi_return_u64(0);
                Ok(())
            }
            svc_id::UNMAP_MEMORY => {
                let addr = regs.abi_arg_reg(0).unwrap_or(0);
                let size = regs.abi_arg_reg(1).unwrap_or(0);
                self.svc_unmap_memory(mem, addr, size)?;
                regs.set_abi_return_u64(0);
                Ok(())
            }
            svc_id::SET_MEMORY_PERMISSION => {
                let addr = regs.abi_arg_reg(0).unwrap_or(0);
                let size = regs.abi_arg_reg(1).unwrap_or(0);
                let perm_bits = regs.abi_arg_reg(2).unwrap_or(1);
                let perms = decode_perm_bits(perm_bits)?;
                mem.protect_region(addr, size, perms)?;
                regs.set_abi_return_u64(0);
                Ok(())
            }
            svc_id::GET_SYSTEM_TICK => {
                let ticks = self.system_tick(regs.isa);
                regs.set_abi_return_u64(ticks);
                Ok(())
            }
            svc_id::WAIT_VSYNC => {
                let yield_res = self.svc_wait_vsync(clock)?;
                regs.set_abi_return_u64(yield_res.input_frame);
                Ok(())
            }
            _ => {
                self.unimplemented_svcs.insert(svc_num);
                Err(HleServiceError::UnimplementedSvc { svc_num })
            }
        }
    }
}

fn decode_perm_bits(bits: u64) -> Result<PagePermissions, HleServiceError> {
    if bits > 7 {
        return Err(HleServiceError::InvalidPermissionBits { bits });
    }
    Ok(PagePermissions {
        read: (bits & 1) != 0,
        write: (bits & 2) != 0,
        execute: (bits & 4) != 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lifted_add_fn(regs: &mut CpuContextRegs, _mem: &mut GuestPagedMemory) -> DispatchOutcome {
        let a = regs.abi_arg_reg(0).unwrap_or(0);
        let b = regs.abi_arg_reg(1).unwrap_or(0);
        regs.set_abi_return_u64(a.wrapping_add(b));
        DispatchOutcome::Returned
    }

    #[test]
    fn guest_isa_and_cpu_context_regs_honor_architecture_invariants() {
        assert_eq!(GuestIsa::X86_32.endianness(), Endian::Little);
        assert_eq!(GuestIsa::Arm64Aarch64.endianness(), Endian::Little);
        assert_eq!(GuestIsa::Mips64N64.endianness(), Endian::Big);
        assert_eq!(GuestIsa::Ppc64Xenon.endianness(), Endian::Big);

        // MIPS64 hardwires $zero (r0) to 0
        let mut mips = CpuContextRegs::new(GuestIsa::Mips64N64);
        mips.set_gpr(0, 0xDEAD_BEEF);
        assert_eq!(mips.gpr(0), 0);
        mips.set_gpr(4, 123);
        assert_eq!(mips.abi_arg_reg(0), Some(123));

        // PPC64 exposes 128 VMX128 registers and f32x4 lane packing
        let mut ppc = CpuContextRegs::new(GuestIsa::Ppc64Xenon);
        ppc.set_vec_f32x4(127, [1.0, -2.5, 3.25, 4.0]);
        assert_eq!(ppc.vec_f32x4(127), [1.0, -2.5, 3.25, 4.0]);
        assert_eq!(ppc.vec128(128), 0);

        // ARM64 NZCV + exclusive monitor
        let mut arm = CpuContextRegs::new(GuestIsa::Arm64Aarch64);
        arm.set_nzcv(true, false, true, false);
        assert_eq!(arm.nzcv(), (true, false, true, false));
        arm.begin_exclusive(0x1000_0000, 42);
        assert!(!arm.try_commit_exclusive(0x1000_0000, 99));
        assert!(!arm.try_commit_exclusive(0x1000_0000, 42));
        arm.begin_exclusive(0x1000_0000, 42);
        assert!(arm.try_commit_exclusive(0x1000_0000, 42));
    }

    #[test]
    fn guest_paged_memory_enforces_endianness_permissions_and_wx() {
        let mut mem_be = GuestPagedMemory::new(GuestIsa::Ppc64Xenon);
        mem_be
            .map_region(
                0x8000_0000,
                0x2000,
                PagePermissions::READ_WRITE,
                MemoryRegionTag::Data,
            )
            .expect("map big-endian data");

        // Cross-page big-endian write & read (offset 0xFFE..0x1002)
        mem_be
            .write_u32(0x8000_0FFE, 0x1122_3344)
            .expect("cross-page BE write");
        assert_eq!(mem_be.read_u32(0x8000_0FFE).expect("BE u32"), 0x1122_3344);
        assert_eq!(mem_be.read_u8(0x8000_0FFE).expect("MSB first"), 0x11);
        assert_eq!(mem_be.read_u8(0x8000_1001).expect("LSB last"), 0x44);

        // W^X violation rejected cleanly
        let wx_err = mem_be.map_region(
            0x9000_0000,
            0x1000,
            PagePermissions::WRITE_EXECUTE,
            MemoryRegionTag::Code,
        );
        assert!(matches!(
            wx_err,
            Err(MemoryFault::WriteExecuteViolation { .. })
        ));

        // Fetching instruction from non-executable data page fails cleanly
        let exec_err = mem_be.fetch_instruction_u32(0x8000_0000);
        assert!(matches!(
            exec_err,
            Err(MemoryFault::PermissionDenied {
                access: MemoryAccessKind::Execute,
                ..
            })
        ));

        // Unmapped read logs fault without panicking
        let unmapped = mem_be.read_u64(0xDEAD_0000);
        assert!(matches!(
            unmapped,
            Err(MemoryFault::UnmappedPage {
                access: MemoryAccessKind::Read,
                ..
            })
        ));
        assert_eq!(mem_be.fault_log().len(), 3);
    }

    #[test]
    fn aot_dispatch_table_dispatches_and_records_unlifted_indirect_targets() {
        let mut mem = GuestPagedMemory::new(GuestIsa::Arm64Aarch64);
        mem.map_region(
            0x7000_0000,
            0x2000,
            PagePermissions::READ_WRITE,
            MemoryRegionTag::Code,
        )
        .expect("map code");
        mem.write_u32(0x7000_0200, 0xD503_201F).expect("nop");
        mem.write_u32(0x7000_0204, 0xD65F_03C0).expect("ret");
        mem.protect_region(0x7000_0000, 0x2000, PagePermissions::READ_EXECUTE)
            .expect("seal RX");

        let mut table = AotDispatchTable::new(GuestIsa::Arm64Aarch64);
        table
            .register_lifted(0x7000_0100, LiftedFnId(1), "game::add_score", lifted_add_fn)
            .expect("register lifted fn");

        let mut regs = CpuContextRegs::new(GuestIsa::Arm64Aarch64);
        regs.set_gpr(0, 17);
        regs.set_gpr(1, 25);

        let outcome = table
            .dispatch(0x7000_0100, Some(0x7000_0020), &mut regs, &mut mem)
            .expect("dispatch lifted");
        assert_eq!(outcome, DispatchOutcome::Returned);
        assert_eq!(regs.gpr(0), 42);

        // Indirect branch to unlifted target is recorded cleanly with instruction stamp
        let miss = table.dispatch(0x7000_0200, Some(0x7000_0110), &mut regs, &mut mem);
        assert_eq!(
            miss,
            Err(DispatchError::UnliftedTarget {
                guest_pc: 0x7000_0200,
                caller_pc: Some(0x7000_0110),
            })
        );
        let tsv = table.export_discovered_tsv();
        assert!(tsv.contains("0x70000200\t0x70000110\t1\td503201f:d65f03c0"));
        assert_eq!(table.coverage_report().unique_unlifted_targets, 1);
    }

    #[test]
    fn hle_service_router_yields_cleanly_to_oracle_clock_and_maps_memory() {
        let mut clock = OracleClock::new_60_120();
        let mut router = HleServiceRouter::new();
        let mut mem = GuestPagedMemory::new(GuestIsa::Arm64Aarch64);
        let mut regs = CpuContextRegs::new(GuestIsa::Arm64Aarch64);

        // svc_map_memory via SVC #0x04
        regs.set_gpr(0, 0x10_0000);
        regs.set_gpr(1, 0x2000);
        regs.set_gpr(2, 3); // RW
        router
            .dispatch_svc(svc_id::MAP_MEMORY, &mut regs, &mut mem, &mut clock)
            .expect("svc map memory");
        assert_eq!(mem.mapped_bytes(), 0x2000);

        // svc_wait_vsync yields deterministically to OracleClock (1 frame = 2x 120 Hz steps)
        let y1 = router.svc_wait_vsync(&mut clock).expect("vsync frame 1");
        assert_eq!(y1.input_frame, 1);
        assert_eq!(y1.executed_physics_steps, 2);
        assert_eq!(y1.permits.len(), 2);

        // svc_sleep for 2 frames (~33.334 ms) advances OracleClock without OS sleep
        let sleep_res = router.svc_sleep(33_334_000, &mut clock).expect("svc sleep");
        assert_eq!(sleep_res.yielded_input_frames, 2);
        assert_eq!(clock.input_frame(), 3);
        assert_eq!(clock.executed_physics_steps(), 6);
        assert!(router.system_tick(GuestIsa::Arm64Aarch64) > 0);
    }

    #[test]
    fn hle_tracks_unimplemented_svcs_and_x86_little_endian_memory() {
        let mut clock = OracleClock::new_60_120();
        let mut router = HleServiceRouter::new();
        let mut mem = GuestPagedMemory::new(GuestIsa::X86_32);
        let mut regs = CpuContextRegs::new(GuestIsa::X86_32);

        regs.set_gpr(0, 0x1_0000_1234);
        assert_eq!(regs.gpr(0), 0x0000_1234);

        mem.map_region(
            0x0040_0000,
            0x1000,
            PagePermissions::READ_WRITE,
            MemoryRegionTag::Data,
        )
        .expect("map x86 data");
        mem.write_u32(0x0040_0010, 0x1234_5678).expect("write LE");
        assert_eq!(mem.read_u8(0x0040_0010).expect("LSB first"), 0x78);

        // Attempted protect to W+X fails under Strict policy
        assert!(matches!(
            mem.protect_region(0x0040_0000, 0x1000, PagePermissions::RWX),
            Err(MemoryFault::WriteExecuteViolation { .. })
        ));

        // Unknown SVC logs into unimplemented_svcs without panicking
        let res = router.dispatch_svc(0x55, &mut regs, &mut mem, &mut clock);
        assert!(matches!(
            res,
            Err(HleServiceError::UnimplementedSvc { svc_num: 0x55 })
        ));
        assert_eq!(router.unimplemented_svcs(), vec![0x55]);
    }
}
