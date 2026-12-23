// SPDX-License-Identifier: MPL-2.0
//! Tessera G3k — real virtual-stream cluster **page payloads**, page table, and host residency.
//!
//! The pre-existing [`crate::nanite_virtual_stream::ResidentClusterPool`] tracked heap/VRAM slot
//! integers and an LRU chain but never moved bytes: `service_page_faults` only rewrote each
//! cluster's `resident_slot` field. This module adds the first real byte-moving slice:
//!
//! * [`ClusterPageHeader`] / [`PackedClusterPage`] — a hashed, self-describing byte payload that
//!   carries a page-local slice of a [`PackedClusterPool`] (quantized cluster headers + packed
//!   vertex words + packed index words). The hash is FNV-1a 128 over the first 32 header bytes
//!   and the body, and every header's word ranges are bounds-checked on parse.
//! * [`ClusterPageTable`] — the virtual page layout: page → canonical cluster ids, payload size,
//!   content hash, plus the inverse cluster → page map and the suggested fixed-slot VRAM budget.
//! * [`ClusterPageSource`] — the backing byte store (`MemoryClusterPageSource` for tests,
//!   [`FileClusterPageSource`] for real `std::fs` reads).
//! * [`HostPageResidency`] — the host residency manager. It owns the existing slot/LRU
//!   [`ResidentClusterPool`], a per-page state row ([`PageResidencyState`]), and the parsed bytes
//!   currently resident in each physical slot. Loading reads a page from the source, verifies its
//!   hash, copies the parsed payload into the slot, and then patches the existing
//!   [`GpuVirtualCluster::set_resident_slot`] integers. Eviction drops the slot bytes and resets
//!   the integers to `NON_RESIDENT_SLOT`. [`HostPageResidency::build_upload`] rebuilds the
//!   `PackedClusterPool` + work-item ids the visbuf renderer consumes from **only the resident
//!   slots**.
//! * [`GpuPageMissRequestPass`] — G3q GPU-originated page-miss feedback. A compute pass
//!   (`cs_page_miss_requests`) reads the hierarchy culler's selected-cluster records and its GPU
//!   selected count, maps each selected cluster to a page through the page table and tests the
//!   residency bitset ([`HostPageResidency::residency_bitset`]); it writes each missing page id
//!   once into a GPU request buffer. The host reads that list back for verification and passes
//!   it, unchanged, to [`HostPageResidency::fault_requests_for_pages`] /
//!   [`HostPageResidency::service_page_faults`] — the host never writes page ids into the
//!   request buffer.
//!
//! What this is *not*: there is no async disk thread, no persistent wgpu page-slot upload ring,
//! no GPU-side defragmentation, and no eviction on the GPU. Page servicing (payload read, hash,
//! slot fill) is synchronous host work; the actual GPU upload is the normal
//! `HardwareCompressedVisBufRenderer::new` build over the rebuilt `PackedClusterPool`.

use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::nanite_cluster_codec::{
    PackedClusterPool, QuantizedClusterHeader, UNCOMPRESSED_TRIANGLE_INDEX_BYTES,
    UNCOMPRESSED_VERTEX_BYTES,
};
use crate::nanite_compressed_visbuf::GpuCompressedClusterWorkItem;
use crate::nanite_virtual_stream::{
    GpuVirtualCluster, PageFaultRequest, ResidentClusterPool, VramPoolBudget, NON_RESIDENT_SLOT,
};

/// File/byte-format magic for a Tessera cluster page (`TSPG`).
pub const CLUSTER_PAGE_MAGIC: [u8; 4] = *b"TSPG";

/// Current cluster page format version.
pub const CLUSTER_PAGE_FORMAT_VERSION: u16 = 1;

/// Size in bytes of the fixed on-wire [`ClusterPageHeader`].
pub const CLUSTER_PAGE_HEADER_BYTES: usize = 64;

/// Number of leading header bytes covered by the content hash (magic ..= flags).
pub const CLUSTER_PAGE_HASHED_HEADER_PREFIX_BYTES: usize = 32;

const FNV1A_128_OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV1A_128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

/// Stable FNV-1a 128 content hash over `header_prefix` followed by `body`.
///
/// Used for the page content hash. This is a deterministic content fingerprint (not a
/// cryptographic MAC); the slice is a local proof, not a trust boundary.
#[must_use]
pub fn cluster_page_content_hash(header_prefix: &[u8], body: &[u8]) -> u128 {
    let mut hash = FNV1A_128_OFFSET_BASIS;
    for &byte in header_prefix.iter().chain(body.iter()) {
        hash ^= u128::from(byte);
        hash = hash.wrapping_mul(FNV1A_128_PRIME);
    }
    hash
}

/// Errors produced by cluster page packing, parsing, residency, and page-store I/O.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ClusterPageError {
    /// Buffer shorter than the fixed header.
    #[error("cluster page buffer is {found} bytes; need at least {CLUSTER_PAGE_HEADER_BYTES}")]
    HeaderTooShort {
        /// Actual buffer length.
        found: usize,
    },
    /// Not a `TSPG` page.
    #[error("cluster page magic {found:?} does not match TSPG")]
    BadMagic {
        /// Magic found in the header.
        found: [u8; 4],
    },
    /// Unknown page format version.
    #[error("unsupported cluster page version {0}")]
    UnsupportedVersion(u16),
    /// Header did not declare the expected header size.
    #[error("cluster page header carries header_bytes={0}, expected {CLUSTER_PAGE_HEADER_BYTES}")]
    BadHeaderBytes(u16),
    /// Header byte lengths disagree with the buffer.
    #[error("cluster page length is {actual} bytes, header describes {expected} bytes")]
    LengthMismatch {
        /// Length derived from header counts.
        expected: usize,
        /// Actual buffer length.
        actual: usize,
    },
    /// Stored hash does not match the body.
    #[error("cluster page content hash mismatch (stored {stored:#034x}, computed {computed:#034x})")]
    HashMismatch {
        /// Stored hash.
        stored: u128,
        /// Recomputed hash.
        computed: u128,
    },
    /// Page id disagreement.
    #[error("cluster page_id {found} does not match expected page {expected}")]
    PageIdMismatch {
        /// Expected page id.
        expected: u32,
        /// Page id found in the payload header.
        found: u32,
    },
    /// Page declares zero clusters.
    #[error("cluster page declares zero clusters")]
    EmptyPage,
    /// Unknown page id for this table.
    #[error("page id {0} is not in the page table")]
    UnknownPage(u32),
    /// Canonical cluster id outside the source pool.
    #[error("cluster id {0} is outside the source PackedClusterPool")]
    ClusterOutOfRange(u32),
    /// Same canonical cluster id used twice in one page.
    #[error("cluster id {0} appears more than once in one page")]
    DuplicateCluster(u32),
    /// Cluster header word ranges fall outside the page-local word arrays.
    #[error("cluster {cluster} payload range is outside its page words")]
    ClusterRangeOutOfBounds {
        /// Cluster index inside the page.
        cluster: usize,
    },
    /// Cluster header has an impossible packed vertex stride.
    #[error("cluster {cluster} has invalid packed stride {stride} (must be 1..=4)")]
    InvalidStride {
        /// Cluster index inside the page.
        cluster: usize,
        /// Stride in words per vertex.
        stride: u32,
    },
    /// Cluster has zero vertices or zero triangles.
    #[error("cluster {cluster} has zero vertices or zero triangles")]
    EmptyCluster {
        /// Cluster index inside the page.
        cluster: usize,
    },
    /// Page partition requested zero clusters per page.
    #[error("clusters_per_page must be > 0")]
    ZeroClustersPerPage,
    /// A page payload cannot fit in one physical slot of the configured budget.
    #[error("page payload {payload} bytes exceeds physical slot capacity {slot} bytes")]
    PayloadExceedsSlot {
        /// Page payload length in bytes.
        payload: u32,
        /// Slot capacity in bytes.
        slot: u64,
    },
    /// No evictable or free physical slot is available.
    #[error("no resident slot is available (all slots pinned or zero budget)")]
    NoResidentSlot,
    /// Backing-store I/O failure.
    #[error("page store i/o failure: {0}")]
    Io(String),
    /// Header size math overflowed `usize`.
    #[error("cluster page header size arithmetic overflowed")]
    SizeOverflow,
    /// Invalid configuration for [`GpuPageMissRequestPass`].
    #[error("invalid GPU page-miss request configuration: {0}")]
    InvalidGpuPageMissConfig(String),
}

// ============================================================================
// 1. On-wire page header and payload
// ============================================================================

/// Fixed 64-byte little-endian cluster page header.
///
/// `payload_bytes` is the total page length (header included). The content hash covers the first
/// [`CLUSTER_PAGE_HASHED_HEADER_PREFIX_BYTES`] header bytes plus the entire body after the header.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct ClusterPageHeader {
    /// `TSPG`.
    pub magic: [u8; 4],
    /// [`CLUSTER_PAGE_FORMAT_VERSION`].
    pub version: u16,
    /// [`CLUSTER_PAGE_HEADER_BYTES`].
    pub header_bytes: u16,
    /// Logical page id (also the index into the page table).
    pub page_id: u32,
    /// Number of `QuantizedClusterHeader` records in the body.
    pub cluster_count: u32,
    /// Number of `u32` packed vertex words in the body.
    pub vertex_word_count: u32,
    /// Number of `u32` packed index words in the body.
    pub index_word_count: u32,
    /// Total page length in bytes (header + body).
    pub payload_bytes: u32,
    /// Reserved flags (currently always 0).
    pub flags: u32,
    /// Low 64 bits of the FNV-1a 128 content hash.
    pub content_hash_lo: u64,
    /// High 64 bits of the FNV-1a 128 content hash.
    pub content_hash_hi: u64,
    /// Uncompressed vertex bytes this page represents (for the compression ratio).
    pub uncompressed_vertex_bytes: u64,
    /// Uncompressed index bytes this page represents (for the compression ratio).
    pub uncompressed_index_bytes: u64,
}

const _: () = assert!(core::mem::size_of::<ClusterPageHeader>() == CLUSTER_PAGE_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<ClusterPageHeader>() == 8);

impl ClusterPageHeader {
    /// Full 128-bit content hash stored in the header.
    #[inline]
    #[must_use]
    pub const fn content_hash(&self) -> u128 {
        (self.content_hash_lo as u128) | ((self.content_hash_hi as u128) << 64)
    }

    /// Total page length derived from the header counts, if it fits in `usize`.
    #[must_use]
    pub fn expected_payload_bytes(&self) -> Option<usize> {
        let headers = (self.cluster_count as usize).checked_mul(core::mem::size_of::<QuantizedClusterHeader>())?;
        let vertex_bytes = (self.vertex_word_count as usize).checked_mul(4)?;
        let index_bytes = (self.index_word_count as usize).checked_mul(4)?;
        CLUSTER_PAGE_HEADER_BYTES
            .checked_add(headers)?
            .checked_add(vertex_bytes)?
            .checked_add(index_bytes)
    }

    /// Validate magic/version/size fields against the real buffer length.
    pub fn validate(&self, actual_len: usize) -> Result<(), ClusterPageError> {
        if self.magic != CLUSTER_PAGE_MAGIC {
            return Err(ClusterPageError::BadMagic {
                found: self.magic,
            });
        }
        if self.version != CLUSTER_PAGE_FORMAT_VERSION {
            return Err(ClusterPageError::UnsupportedVersion(self.version));
        }
        if self.header_bytes as usize != CLUSTER_PAGE_HEADER_BYTES {
            return Err(ClusterPageError::BadHeaderBytes(self.header_bytes));
        }
        if self.cluster_count == 0 {
            return Err(ClusterPageError::EmptyPage);
        }
        let expected = self
            .expected_payload_bytes()
            .ok_or(ClusterPageError::SizeOverflow)?;
        if expected != actual_len {
            return Err(ClusterPageError::LengthMismatch {
                expected,
                actual: actual_len,
            });
        }
        if expected != self.payload_bytes as usize {
            return Err(ClusterPageError::LengthMismatch {
                expected,
                actual: self.payload_bytes as usize,
            });
        }
        Ok(())
    }
}

/// A validated, parsed cluster page: page-local cluster headers + packed word arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedClusterPage {
    /// Parsed and validated page header.
    pub header: ClusterPageHeader,
    /// Page-local quantized cluster headers (their word offsets index the arrays below).
    pub headers: Vec<QuantizedClusterHeader>,
    /// Page-local packed vertex words.
    pub vertex_words: Vec<u32>,
    /// Page-local packed index words.
    pub index_words: Vec<u32>,
}

impl ParsedClusterPage {
    /// Verify and parse a wire page. Checks magic, version, exact length, content hash and every
    /// cluster's word range.
    pub fn parse(bytes: &[u8]) -> Result<Self, ClusterPageError> {
        if bytes.len() < CLUSTER_PAGE_HEADER_BYTES {
            return Err(ClusterPageError::HeaderTooShort {
                found: bytes.len(),
            });
        }
        let header: ClusterPageHeader =
            bytemuck::pod_read_unaligned(&bytes[..CLUSTER_PAGE_HEADER_BYTES]);
        header.validate(bytes.len())?;
        let stored = header.content_hash();
        let computed = cluster_page_content_hash(
            &bytes[..CLUSTER_PAGE_HASHED_HEADER_PREFIX_BYTES],
            &bytes[CLUSTER_PAGE_HEADER_BYTES..],
        );
        if stored != computed {
            return Err(ClusterPageError::HashMismatch { stored, computed });
        }

        let cluster_count = header.cluster_count as usize;
        let vertex_word_count = header.vertex_word_count as usize;
        let index_word_count = header.index_word_count as usize;

        let mut offset = CLUSTER_PAGE_HEADER_BYTES;
        let mut headers = Vec::with_capacity(cluster_count);
        for _ in 0..cluster_count {
            let header_size = core::mem::size_of::<QuantizedClusterHeader>();
            let parsed: QuantizedClusterHeader =
                bytemuck::pod_read_unaligned(&bytes[offset..offset + header_size]);
            headers.push(parsed);
            offset += header_size;
        }

        let vertex_bytes = vertex_word_count * 4;
        let mut vertex_words = Vec::with_capacity(vertex_word_count);
        for chunk in bytes[offset..offset + vertex_bytes].chunks_exact(4) {
            vertex_words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        offset += vertex_bytes;

        let index_bytes = index_word_count * 4;
        let mut index_words = Vec::with_capacity(index_word_count);
        for chunk in bytes[offset..offset + index_bytes].chunks_exact(4) {
            index_words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        offset += index_bytes;
        debug_assert_eq!(offset, bytes.len());

        for (cluster, h) in headers.iter().enumerate() {
            let stride = h.vertex_stride_words();
            if stride == 0 || stride > 4 {
                return Err(ClusterPageError::InvalidStride { cluster, stride });
            }
            if h.vertex_count() == 0 || h.triangle_count() == 0 {
                return Err(ClusterPageError::EmptyCluster { cluster });
            }
            let vertex_end = h.vertex_word_offset() as usize
                + h.vertex_count() as usize * stride as usize;
            let triangle_index_bytes = h.triangle_count() as usize * 3;
            let index_end =
                h.index_word_offset() as usize + triangle_index_bytes.div_ceil(4);
            if vertex_end > vertex_word_count || index_end > index_word_count {
                return Err(ClusterPageError::ClusterRangeOutOfBounds { cluster });
            }
        }

        Ok(Self {
            header,
            headers,
            vertex_words,
            index_words,
        })
    }

    /// Number of clusters in this page.
    #[inline]
    #[must_use]
    pub fn cluster_count(&self) -> usize {
        self.headers.len()
    }

    /// Byte length of the wire page this was parsed from.
    #[inline]
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.header.payload_bytes as usize
    }
}

/// A packed, hashed cluster page payload assembled from a [`PackedClusterPool`] slice.
///
/// The bytes are: 64-byte [`ClusterPageHeader`], `cluster_count` × 64-byte
/// [`QuantizedClusterHeader`] (word offsets re-based to page-local arrays), then the page's
/// packed `u32` vertex words and packed `u32` index words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedClusterPage {
    page_id: u32,
    bytes: Vec<u8>,
}

impl PackedClusterPage {
    /// Pack `cluster_ids` from `pool` into one self-contained page-local payload.
    ///
    /// Word offsets inside the copied headers are re-based so the page is independent of its
    /// original offset in `pool`. Duplicate or out-of-range cluster ids are rejected.
    pub fn from_pool(
        pool: &PackedClusterPool,
        page_id: u32,
        cluster_ids: &[u32],
    ) -> Result<Self, ClusterPageError> {
        if cluster_ids.is_empty() {
            return Err(ClusterPageError::EmptyPage);
        }
        {
            let mut sorted = cluster_ids.to_vec();
            sorted.sort_unstable();
            if let Some(pair) = sorted.windows(2).find(|w| w[0] == w[1]) {
                return Err(ClusterPageError::DuplicateCluster(pair[0]));
            }
        }

        let header_struct_size = core::mem::size_of::<QuantizedClusterHeader>();
        let mut headers: Vec<QuantizedClusterHeader> = Vec::with_capacity(cluster_ids.len());
        let mut vertex_words: Vec<u32> = Vec::new();
        let mut index_words: Vec<u32> = Vec::new();
        let mut uncompressed_vertex_bytes = 0u64;
        let mut uncompressed_index_bytes = 0u64;

        for (page_slot, &cluster_id) in cluster_ids.iter().enumerate() {
            let source = pool
                .headers
                .get(cluster_id as usize)
                .ok_or(ClusterPageError::ClusterOutOfRange(cluster_id))?;
            let vertex_count = source.vertex_count() as usize;
            let stride = source.vertex_stride_words() as usize;
            let triangle_count = source.triangle_count() as usize;
            let vertex_start = source.vertex_word_offset() as usize;
            let index_start = source.index_word_offset() as usize;
            let vertex_len = vertex_count
                .checked_mul(stride)
                .ok_or(ClusterPageError::SizeOverflow)?;
            let index_len = (triangle_count * 3).div_ceil(4);
            let source_vertex_words = pool
                .vertex_words
                .get(vertex_start..vertex_start + vertex_len)
                .ok_or(ClusterPageError::ClusterRangeOutOfBounds {
                    cluster: page_slot,
                })?;
            let source_index_words = pool
                .index_words
                .get(index_start..index_start + index_len)
                .ok_or(ClusterPageError::ClusterRangeOutOfBounds {
                    cluster: page_slot,
                })?;

            let mut local = *source;
            local.stream_info[0] = vertex_words.len() as u32;
            local.stream_info[1] = index_words.len() as u32;
            headers.push(local);
            vertex_words.extend_from_slice(source_vertex_words);
            index_words.extend_from_slice(source_index_words);
            uncompressed_vertex_bytes +=
                vertex_count as u64 * UNCOMPRESSED_VERTEX_BYTES as u64;
            uncompressed_index_bytes +=
                triangle_count as u64 * UNCOMPRESSED_TRIANGLE_INDEX_BYTES as u64;
        }

        let body_len = headers.len() * header_struct_size
            + vertex_words.len() * 4
            + index_words.len() * 4;
        let payload_len = CLUSTER_PAGE_HEADER_BYTES
            .checked_add(body_len)
            .ok_or(ClusterPageError::SizeOverflow)?;
        let payload_u32 = u32::try_from(payload_len).map_err(|_| ClusterPageError::SizeOverflow)?;

        let mut header = ClusterPageHeader {
            magic: CLUSTER_PAGE_MAGIC,
            version: CLUSTER_PAGE_FORMAT_VERSION,
            header_bytes: CLUSTER_PAGE_HEADER_BYTES as u16,
            page_id,
            cluster_count: headers.len() as u32,
            vertex_word_count: vertex_words.len() as u32,
            index_word_count: index_words.len() as u32,
            payload_bytes: payload_u32,
            flags: 0,
            content_hash_lo: 0,
            content_hash_hi: 0,
            uncompressed_vertex_bytes,
            uncompressed_index_bytes,
        };

        let mut body: Vec<u8> = Vec::with_capacity(body_len);
        for h in &headers {
            body.extend_from_slice(bytemuck::bytes_of(h));
        }
        for word in &vertex_words {
            body.extend_from_slice(&word.to_le_bytes());
        }
        for word in &index_words {
            body.extend_from_slice(&word.to_le_bytes());
        }

        let prefix = &bytemuck::bytes_of(&header)[..CLUSTER_PAGE_HASHED_HEADER_PREFIX_BYTES];
        let hash = cluster_page_content_hash(prefix, &body);
        header.content_hash_lo = hash as u64;
        header.content_hash_hi = (hash >> 64) as u64;

        let mut bytes = Vec::with_capacity(payload_len);
        bytes.extend_from_slice(bytemuck::bytes_of(&header));
        bytes.extend_from_slice(&body);
        debug_assert_eq!(bytes.len(), payload_len);
        Ok(Self { page_id, bytes })
    }

    /// Logical page id this payload was packed for.
    #[inline]
    #[must_use]
    pub const fn page_id(&self) -> u32 {
        self.page_id
    }

    /// Raw wire bytes (header + body).
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Wire length in bytes.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the wire payload is empty (a constructed page is never empty).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Verify the payload and return its parsed header.
    pub fn verify(&self) -> Result<ClusterPageHeader, ClusterPageError> {
        Ok(ParsedClusterPage::parse(&self.bytes)?.header)
    }

    /// Verify and parse the payload.
    pub fn parse(&self) -> Result<ParsedClusterPage, ClusterPageError> {
        ParsedClusterPage::parse(&self.bytes)
    }

    /// Consume the page and return its wire bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

// ============================================================================
// 2. Page table
// ============================================================================

/// One page table row: which canonical clusters a page owns and its payload identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterPageTableEntry {
    /// Logical page id.
    pub page_id: u32,
    /// Canonical cluster ids in page order (indices into the runner's full `PackedClusterPool`).
    pub cluster_ids: Vec<u32>,
    /// Wire payload length in bytes.
    pub payload_bytes: u32,
    /// FNV-1a 128 content hash of the page.
    pub content_hash: u128,
    /// Uncompressed vertex bytes this page represents.
    pub uncompressed_vertex_bytes: u64,
    /// Uncompressed index bytes this page represents.
    pub uncompressed_index_bytes: u64,
}

/// Virtual page layout over a canonical `PackedClusterPool`.
#[derive(Clone, Debug, Default)]
pub struct ClusterPageTable {
    entries: Vec<ClusterPageTableEntry>,
    cluster_to_page: Vec<u32>,
}

impl ClusterPageTable {
    /// Partition `pool` clusters sequentially into pages of at most `clusters_per_page`.
    ///
    /// Returns the table and the packed, hashed pages (page ids are `0..page_count`).
    pub fn partition(
        pool: &PackedClusterPool,
        clusters_per_page: usize,
    ) -> Result<(Self, Vec<PackedClusterPage>), ClusterPageError> {
        if clusters_per_page == 0 {
            return Err(ClusterPageError::ZeroClustersPerPage);
        }
        let total_clusters = pool.headers.len();
        if total_clusters == 0 {
            return Err(ClusterPageError::EmptyPage);
        }

        let mut table = Self {
            entries: Vec::new(),
            cluster_to_page: vec![u32::MAX; total_clusters],
        };
        let mut pages = Vec::new();
        for (page_index, chunk) in (0..total_clusters)
            .collect::<Vec<usize>>()
            .chunks(clusters_per_page)
            .enumerate()
        {
            let page_id = page_index as u32;
            let cluster_ids: Vec<u32> = chunk.iter().map(|&c| c as u32).collect();
            let page = PackedClusterPage::from_pool(pool, page_id, &cluster_ids)?;
            let parsed_header = page.verify()?;
            for &cluster_id in &cluster_ids {
                table.cluster_to_page[cluster_id as usize] = page_id;
            }
            table.entries.push(ClusterPageTableEntry {
                page_id,
                cluster_ids,
                payload_bytes: page.len() as u32,
                content_hash: parsed_header.content_hash(),
                uncompressed_vertex_bytes: parsed_header.uncompressed_vertex_bytes,
                uncompressed_index_bytes: parsed_header.uncompressed_index_bytes,
            });
            pages.push(page);
        }
        Ok((table, pages))
    }

    /// All page rows in page-id order.
    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[ClusterPageTableEntry] {
        &self.entries
    }

    /// Number of pages in the table.
    #[inline]
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.entries.len()
    }

    /// Number of canonical clusters covered by the table.
    #[inline]
    #[must_use]
    pub fn cluster_count(&self) -> usize {
        self.cluster_to_page.len()
    }

    /// Page row for `page_id`.
    #[inline]
    #[must_use]
    pub fn entry(&self, page_id: u32) -> Option<&ClusterPageTableEntry> {
        self.entries.get(page_id as usize)
    }

    /// Page id that owns `cluster_id`.
    #[inline]
    #[must_use]
    pub fn page_of_cluster(&self, cluster_id: u32) -> Option<u32> {
        let page = *self.cluster_to_page.get(cluster_id as usize)?;
        (page != u32::MAX).then_some(page)
    }

    /// Largest page payload length in bytes.
    #[must_use]
    pub fn max_payload_bytes(&self) -> u32 {
        self.entries
            .iter()
            .map(|e| e.payload_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Sum of all page payload lengths in bytes.
    #[must_use]
    pub fn total_payload_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|e| u64::from(e.payload_bytes))
            .sum()
    }

    /// Sum of the uncompressed bytes all pages represent.
    #[must_use]
    pub fn total_uncompressed_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|e| e.uncompressed_vertex_bytes + e.uncompressed_index_bytes)
            .sum()
    }

    /// Suggested fixed-slot budget for `max_slots`: slot size = largest payload; the virtual
    /// geometry size = total payload bytes. `max_resident_slots()` is exactly `max_slots` (as long
    /// as the table is non-empty).
    #[must_use]
    pub fn vram_budget_for_slots(&self, max_slots: usize) -> VramPoolBudget {
        let page_size = u64::from(self.max_payload_bytes()).max(1);
        let total = self.total_payload_bytes().max(page_size);
        VramPoolBudget::new(
            (max_slots as u64).saturating_mul(page_size),
            page_size,
            total,
        )
    }
}

// ============================================================================
// 3. Backing page byte sources
// ============================================================================

/// A backing store that can hand back the raw bytes of one page on request.
pub trait ClusterPageSource: fmt::Debug {
    /// Read the raw wire bytes for `page_id`.
    fn read_page(&mut self, page_id: u32) -> Result<Vec<u8>, ClusterPageError>;
}

/// In-memory page source for unit tests and reference runs.
#[derive(Clone, Debug, Default)]
pub struct MemoryClusterPageSource {
    pages: Vec<Vec<u8>>,
}

impl MemoryClusterPageSource {
    /// Build a memory source from already-packed pages.
    #[must_use]
    pub fn from_pages(pages: &[PackedClusterPage]) -> Self {
        Self {
            pages: pages.iter().map(|p| p.bytes().to_vec()).collect(),
        }
    }
}

impl ClusterPageSource for MemoryClusterPageSource {
    fn read_page(&mut self, page_id: u32) -> Result<Vec<u8>, ClusterPageError> {
        self.pages
            .get(page_id as usize)
            .cloned()
            .ok_or(ClusterPageError::UnknownPage(page_id))
    }
}

/// File-backed page source: one flat file holding the page payloads back-to-back.
#[derive(Debug)]
pub struct FileClusterPageSource {
    file: File,
    offsets: Vec<u64>,
    lengths: Vec<u32>,
    reads: u64,
    bytes_read: u64,
}

impl FileClusterPageSource {
    /// Create the flat page file (one page payload directly after another) and open it for reads.
    pub fn create(
        path: &Path,
        pages: &[PackedClusterPage],
    ) -> Result<Self, ClusterPageError> {
        let mut writer = File::create(path)
            .map_err(|e| ClusterPageError::Io(format!("create {}: {e}", path.display())))?;
        let mut offsets = Vec::with_capacity(pages.len());
        let mut lengths = Vec::with_capacity(pages.len());
        let mut cursor = 0u64;
        for page in pages {
            let bytes = page.bytes();
            offsets.push(cursor);
            lengths.push(u32::try_from(bytes.len()).map_err(|_| ClusterPageError::SizeOverflow)?);
            writer
                .write_all(bytes)
                .map_err(|e| ClusterPageError::Io(format!("write {}: {e}", path.display())))?;
            cursor += bytes.len() as u64;
        }
        writer
            .flush()
            .map_err(|e| ClusterPageError::Io(format!("flush {}: {e}", path.display())))?;
        drop(writer);
        Self::open_with_lengths(path, offsets, lengths)
    }

    /// Reopen an existing flat page file from a previously recorded offset/length index.
    pub fn open_with_lengths(
        path: &Path,
        offsets: Vec<u64>,
        lengths: Vec<u32>,
    ) -> Result<Self, ClusterPageError> {
        let file = File::open(path)
            .map_err(|e| ClusterPageError::Io(format!("open {}: {e}", path.display())))?;
        Ok(Self {
            file,
            offsets,
            lengths,
            reads: 0,
            bytes_read: 0,
        })
    }

    /// Reopen an existing flat page file given only the page lengths (offsets are cumulative).
    pub fn open(path: &Path, lengths: &[u32]) -> Result<Self, ClusterPageError> {
        let mut offsets = Vec::with_capacity(lengths.len());
        let mut cursor = 0u64;
        for len in lengths {
            offsets.push(cursor);
            cursor += u64::from(*len);
        }
        Self::open_with_lengths(path, offsets, lengths.to_vec())
    }

    /// Number of `read_page` calls completed.
    #[inline]
    #[must_use]
    pub fn reads(&self) -> u64 {
        self.reads
    }

    /// Total payload bytes returned by `read_page`.
    #[inline]
    #[must_use]
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Recorded payload lengths by page id.
    #[inline]
    #[must_use]
    pub fn lengths(&self) -> &[u32] {
        &self.lengths
    }
}

impl ClusterPageSource for FileClusterPageSource {
    fn read_page(&mut self, page_id: u32) -> Result<Vec<u8>, ClusterPageError> {
        let index = page_id as usize;
        let offset = *self
            .offsets
            .get(index)
            .ok_or(ClusterPageError::UnknownPage(page_id))?;
        let length = self.lengths[index] as usize;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| ClusterPageError::Io(format!("seek page {page_id}: {e}")))?;
        let mut bytes = vec![0u8; length];
        self.file
            .read_exact(&mut bytes)
            .map_err(|e| ClusterPageError::Io(format!("read page {page_id}: {e}")))?;
        self.reads += 1;
        self.bytes_read += length as u64;
        Ok(bytes)
    }
}

// ============================================================================
// 4. Host page residency manager
// ============================================================================

/// Lifecycle of one page in the host residency table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageResidencyState {
    /// Never requested since manager creation; only the backing source holds the bytes.
    Unloaded,
    /// A fault was recorded but the page has not been loaded into a slot yet.
    Requested,
    /// Payload bytes were read, hash-verified and copied into a physical slot.
    Resident,
    /// Was resident; its slot payload was dropped and its cluster slot integers cleared.
    Evicted,
}

/// One row of the residency table (one per page).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageResidencyEntry {
    /// Current lifecycle state.
    pub state: PageResidencyState,
    /// Physical slot while resident.
    pub slot: Option<u32>,
    /// How many times the page payload was loaded from the source.
    pub load_count: u32,
    /// How many times the page's slot payload was evicted.
    pub evict_count: u32,
    /// Manager frame index of the last load/touch.
    pub last_frame: u64,
}

/// Outcome of loading one page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostPageLoadOutcome {
    /// Page id that was loaded.
    pub page_id: u32,
    /// Page was already resident; no bytes were read.
    pub already_resident: bool,
    /// Page had been evicted before this load.
    pub reloaded: bool,
    /// Physical slot now holding the page payload.
    pub slot: u32,
    /// Page evicted from the LRU tail to make room, if any.
    pub evicted_page: Option<u32>,
    /// Payload bytes read from the backing source during this load.
    pub payload_bytes_read: u64,
    /// Payload bytes dropped from the evicted page's slot.
    pub payload_bytes_evicted: u64,
}

/// Receipt for one [`HostPageResidency::service_page_faults`] call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostPageFaultReceipt {
    /// Fault requests received (before de-duplication).
    pub faults_received: usize,
    /// Distinct faulted pages.
    pub unique_fault_pages: usize,
    /// Pages transitioned into [`PageResidencyState::Requested`] by this call.
    pub pages_requested: usize,
    /// Pages newly loaded (hash-verified payload bytes copied into a slot).
    pub pages_loaded: usize,
    /// Of `pages_loaded`, pages that had been evicted before.
    pub pages_reloaded: usize,
    /// Faulted pages that were already resident (touched, no bytes read).
    pub pages_already_resident: usize,
    /// Pages evicted from the LRU tail to make room.
    pub pages_evicted: usize,
    /// Payload bytes read from the page source this call.
    pub payload_bytes_read: u64,
    /// Payload bytes dropped from evicted slots this call.
    pub payload_bytes_evicted: u64,
    /// Hash verifications performed this call.
    pub hash_checks_passed: usize,
    /// Requested pages left in `Requested` for a later call (over the per-frame budget).
    pub deferred_fault_pages: usize,
    /// Slot budget usage after the call.
    pub used_vram_bytes: u64,
    /// Hard slot budget.
    pub budget_vram_bytes: u64,
    /// Number of pages resident after the call.
    pub resident_page_count: usize,
}

/// The `PackedClusterPool` rebuilt from currently resident slots plus the id mapping.
#[derive(Clone, Debug, Default)]
pub struct ResidentClusterUpload {
    /// Upload-ready packed pool (only resident page clusters, in slot order).
    pub packed_pool: PackedClusterPool,
    /// Upload pool cluster index → canonical cluster id.
    pub pool_cluster_to_canonical: Vec<u32>,
    /// Canonical cluster id → upload pool cluster index (`NON_RESIDENT_SLOT` when absent).
    pub canonical_to_pool_cluster: Vec<u32>,
    /// Page ids whose payload bytes are in this upload (slot order).
    pub resident_pages: Vec<u32>,
    /// Sum of payload lengths of the resident pages.
    pub resident_payload_bytes: u64,
}

impl ResidentClusterUpload {
    /// Rewrite canonical work items to the upload pool indices, dropping non-resident clusters.
    ///
    /// `work_items` are the full set encoded against the canonical pool (for the Tessera bridge,
    /// `TesseraDagVisBufSelection::work_items`, whose `cluster_id` is the canonical index).
    #[must_use]
    pub fn filter_work_items(
        &self,
        work_items: &[GpuCompressedClusterWorkItem],
    ) -> Vec<GpuCompressedClusterWorkItem> {
        work_items
            .iter()
            .filter_map(|item| {
                let pool_cluster = *self.canonical_to_pool_cluster.get(item.cluster_id as usize)?;
                if pool_cluster == NON_RESIDENT_SLOT {
                    return None;
                }
                let mut remapped = *item;
                remapped.cluster_id = pool_cluster;
                Some(remapped)
            })
            .collect()
    }
}

/// Host-side page residency manager: page table + byte source + existing slot/LRU pool.
#[derive(Debug)]
pub struct HostPageResidency {
    pool: ResidentClusterPool,
    table: ClusterPageTable,
    source: Box<dyn ClusterPageSource>,
    residency: Vec<PageResidencyEntry>,
    slot_payloads: Vec<Option<ParsedClusterPage>>,
    slot_pages: Vec<Option<u32>>,
    frame_index: u64,
    total_payload_bytes_read: u64,
    total_payload_bytes_evicted: u64,
    total_pages_loaded: u64,
    total_pages_reloaded: u64,
    total_pages_evicted: u64,
    total_hash_checks_passed: u64,
}

impl HostPageResidency {
    /// Create a manager with `max_slots` fixed-size physical slots (slot size = largest page).
    pub fn new(
        table: ClusterPageTable,
        max_slots: usize,
        source: Box<dyn ClusterPageSource>,
    ) -> Result<Self, ClusterPageError> {
        let budget = table.vram_budget_for_slots(max_slots);
        Self::with_budget(table, budget, source)
    }

    /// Create a manager with an explicit slot budget. Every page payload must fit one slot.
    pub fn with_budget(
        table: ClusterPageTable,
        budget: VramPoolBudget,
        source: Box<dyn ClusterPageSource>,
    ) -> Result<Self, ClusterPageError> {
        for entry in table.entries() {
            if u64::from(entry.payload_bytes) > budget.page_size_bytes {
                return Err(ClusterPageError::PayloadExceedsSlot {
                    payload: entry.payload_bytes,
                    slot: budget.page_size_bytes,
                });
            }
        }
        let slots = budget.max_resident_slots();
        let residency = table
            .entries()
            .iter()
            .map(|_| PageResidencyEntry {
                state: PageResidencyState::Unloaded,
                slot: None,
                load_count: 0,
                evict_count: 0,
                last_frame: 0,
            })
            .collect();
        Ok(Self {
            pool: ResidentClusterPool::new(budget),
            table,
            source,
            residency,
            slot_payloads: (0..slots).map(|_| None).collect(),
            slot_pages: vec![None; slots],
            frame_index: 0,
            total_payload_bytes_read: 0,
            total_payload_bytes_evicted: 0,
            total_pages_loaded: 0,
            total_pages_reloaded: 0,
            total_pages_evicted: 0,
            total_hash_checks_passed: 0,
        })
    }

    /// Underlying slot/LRU pool (budget, eviction counters, LRU chain).
    #[inline]
    #[must_use]
    pub fn pool(&self) -> &ResidentClusterPool {
        &self.pool
    }

    /// Page table.
    #[inline]
    #[must_use]
    pub fn table(&self) -> &ClusterPageTable {
        &self.table
    }

    /// Per-page state rows in page-id order.
    #[inline]
    #[must_use]
    pub fn residency_table(&self) -> &[PageResidencyEntry] {
        &self.residency
    }

    /// Which page currently occupies each physical slot, if any.
    #[inline]
    #[must_use]
    pub fn slot_pages(&self) -> &[Option<u32>] {
        &self.slot_pages
    }

    /// Parsed payload currently stored in `slot`.
    #[inline]
    #[must_use]
    pub fn slot_payload(&self, slot: usize) -> Option<&ParsedClusterPage> {
        self.slot_payloads.get(slot).and_then(Option::as_ref)
    }

    /// Number of pages resident right now.
    #[inline]
    #[must_use]
    pub fn resident_page_count(&self) -> usize {
        self.pool.resident_page_count()
    }

    /// Sum of payload bytes of all currently resident pages (not slot capacity).
    #[must_use]
    pub fn resident_payload_bytes(&self) -> u64 {
        self.slot_payloads
            .iter()
            .flatten()
            .map(|p| u64::from(p.header.payload_bytes))
            .sum()
    }

    /// Cumulative payload bytes read from the backing source.
    #[inline]
    #[must_use]
    pub fn total_payload_bytes_read(&self) -> u64 {
        self.total_payload_bytes_read
    }

    /// Cumulative payload bytes dropped on eviction.
    #[inline]
    #[must_use]
    pub fn total_payload_bytes_evicted(&self) -> u64 {
        self.total_payload_bytes_evicted
    }

    /// Cumulative successful page loads (including reloads).
    #[inline]
    #[must_use]
    pub fn total_pages_loaded(&self) -> u64 {
        self.total_pages_loaded
    }

    /// Cumulative loads of pages that had been evicted before.
    #[inline]
    #[must_use]
    pub fn total_pages_reloaded(&self) -> u64 {
        self.total_pages_reloaded
    }

    /// Cumulative page evictions.
    #[inline]
    #[must_use]
    pub fn total_pages_evicted(&self) -> u64 {
        self.total_pages_evicted
    }

    /// Cumulative hash verifications that passed.
    #[inline]
    #[must_use]
    pub fn total_hash_checks_passed(&self) -> u64 {
        self.total_hash_checks_passed
    }

    /// Logical frame index used for LRU touches.
    #[inline]
    #[must_use]
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Advance the logical frame counter (LRU timestamps).
    pub fn begin_frame(&mut self) {
        self.frame_index = self.frame_index.saturating_add(1);
        self.pool.begin_frame();
    }

    /// Current state of one page.
    #[inline]
    #[must_use]
    pub fn page_state(&self, page_id: u32) -> Option<PageResidencyState> {
        self.residency.get(page_id as usize).map(|e| e.state)
    }

    /// Pack the current page table into the residency bitset the GPU page-miss pass tests.
    ///
    /// Bit `p` of word `p / 32` is 1 iff page `p` is [`PageResidencyState::Resident`]. `Requested`
    /// and `Evicted` pages are not resident and their bits stay 0. This is the authoritative
    /// host-side residency table projected into the one-word-per-32-pages mask uploaded to the
    /// GPU by [`GpuPageMissRequestPass::encode`].
    #[must_use]
    pub fn residency_bitset(&self) -> Vec<u32> {
        let mut bits = vec![0u32; self.residency.len().div_ceil(32)];
        for (page, row) in self.residency.iter().enumerate() {
            if row.state == PageResidencyState::Resident {
                bits[page / 32] |= 1u32 << (page % 32);
            }
        }
        bits
    }

    /// Turn GPU-reported miss page ids into [`PageFaultRequest`]s for
    /// [`Self::service_page_faults`].
    ///
    /// The page ids come from the GPU request buffer (`GpuPageMissRequestPass::readback`); this
    /// helper only fills the request's cluster id and fixed-point priority from the host page
    /// table so the existing host service path can consume it. The host **does not choose** which
    /// pages are missing: it passes through exactly the ids given. The priority is a deterministic
    /// host load policy (lower page id first) and is not a GPU visibility rank.
    pub fn fault_requests_for_pages(
        &self,
        page_ids: &[u32],
    ) -> Result<Vec<PageFaultRequest>, ClusterPageError> {
        let page_count = self.table.page_count() as u32;
        let mut out = Vec::with_capacity(page_ids.len());
        for &page_id in page_ids {
            let entry = self
                .table
                .entry(page_id)
                .ok_or(ClusterPageError::UnknownPage(page_id))?;
            let cluster_id = *entry
                .cluster_ids
                .first()
                .ok_or(ClusterPageError::UnknownPage(page_id))?;
            out.push(PageFaultRequest {
                page_id,
                cluster_id,
                fallback_cluster_id: 0,
                priority_sse_fixed: page_count
                    .saturating_sub(page_id)
                    .max(1)
                    .saturating_mul(1024),
            });
        }
        Ok(out)
    }

    /// Load one page into a slot, reading + hashing real payload bytes.
    ///
    /// `clusters` is indexed by canonical cluster id (same id space as the page table); pass an
    /// empty slice when only the visbuf upload is being driven. On LRU eviction the evicted page's
    /// payload bytes are dropped first and its cluster `resident_slot` integers are cleared.
    pub fn load_page(
        &mut self,
        page_id: u32,
        clusters: &mut [GpuVirtualCluster],
    ) -> Result<HostPageLoadOutcome, ClusterPageError> {
        let entry = self
            .table
            .entry(page_id)
            .ok_or(ClusterPageError::UnknownPage(page_id))?
            .clone();
        let row = self
            .residency
            .get(page_id as usize)
            .ok_or(ClusterPageError::UnknownPage(page_id))?;
        let row_state = row.state;
        let row_slot = row.slot;
        if row_state == PageResidencyState::Resident {
            self.pool.touch_page(page_id);
            self.residency[page_id as usize].last_frame = self.frame_index;
            return Ok(HostPageLoadOutcome {
                page_id,
                already_resident: true,
                reloaded: false,
                slot: row_slot.unwrap_or(NON_RESIDENT_SLOT),
                evicted_page: None,
                payload_bytes_read: 0,
                payload_bytes_evicted: 0,
            });
        }

        let reloaded = self.residency[page_id as usize].evict_count > 0;

        // Read + validate before mutating the slot table, so a corrupted/short payload leaves the
        // residency state and the pool exactly as they were.
        let bytes = self.source.read_page(page_id)?;
        let parsed = ParsedClusterPage::parse(&bytes)?;
        if parsed.header.page_id != page_id {
            return Err(ClusterPageError::PageIdMismatch {
                expected: page_id,
                found: parsed.header.page_id,
            });
        }
        if parsed.header.content_hash() != entry.content_hash {
            return Err(ClusterPageError::HashMismatch {
                stored: entry.content_hash,
                computed: parsed.header.content_hash(),
            });
        }
        if parsed.payload_bytes() != entry.payload_bytes as usize
            || parsed.cluster_count() != entry.cluster_ids.len()
        {
            return Err(ClusterPageError::LengthMismatch {
                expected: entry.payload_bytes as usize,
                actual: parsed.payload_bytes(),
            });
        }
        let payload_len = u64::from(parsed.header.payload_bytes);

        self.residency[page_id as usize].state = PageResidencyState::Requested;
        let Some((slot, evicted_page)) = self.pool.stream_in_page(page_id) else {
            self.residency[page_id as usize].state = row_state;
            return Err(ClusterPageError::NoResidentSlot);
        };
        let mut payload_bytes_evicted = 0u64;
        if let Some(evicted) = evicted_page {
            payload_bytes_evicted = self.release_evicted_slot(evicted, slot, clusters);
        }

        self.slot_payloads[slot as usize] = Some(parsed);
        self.slot_pages[slot as usize] = Some(page_id);

        let row = &mut self.residency[page_id as usize];
        row.state = PageResidencyState::Resident;
        row.slot = Some(slot);
        row.load_count += 1;
        row.last_frame = self.frame_index;

        self.total_payload_bytes_read += payload_len;
        self.total_pages_loaded += 1;
        if reloaded {
            self.total_pages_reloaded += 1;
        }
        self.total_hash_checks_passed += 1;

        for &cluster_id in &entry.cluster_ids {
            if let Some(cluster) = clusters.get_mut(cluster_id as usize) {
                cluster.set_resident_slot(slot);
            }
        }

        Ok(HostPageLoadOutcome {
            page_id,
            already_resident: false,
            reloaded,
            slot,
            evicted_page,
            payload_bytes_read: payload_len,
            payload_bytes_evicted,
        })
    }

    /// Service page-fault requests: de-duplicate, mark `Requested`, sort by SSE priority, load up
    /// to `max_pages_per_frame` pages with real payload bytes.
    pub fn service_page_faults(
        &mut self,
        faults: &[PageFaultRequest],
        clusters: &mut [GpuVirtualCluster],
        max_pages_per_frame: usize,
    ) -> Result<HostPageFaultReceipt, ClusterPageError> {
        let mut sorted: Vec<&PageFaultRequest> = faults.iter().collect();
        sorted.sort_unstable_by(|a, b| {
            b.priority_sse_fixed
                .cmp(&a.priority_sse_fixed)
                .then_with(|| a.page_id.cmp(&b.page_id))
                .then_with(|| a.cluster_id.cmp(&b.cluster_id))
        });

        let mut unique_pages: Vec<u32> = Vec::new();
        for req in &sorted {
            if self.table.entry(req.page_id).is_none() {
                return Err(ClusterPageError::UnknownPage(req.page_id));
            }
            if !unique_pages.contains(&req.page_id) {
                unique_pages.push(req.page_id);
            }
        }

        let mut receipt = HostPageFaultReceipt {
            faults_received: faults.len(),
            unique_fault_pages: unique_pages.len(),
            ..HostPageFaultReceipt::default()
        };

        for &page_id in &unique_pages {
            let row = &mut self.residency[page_id as usize];
            if matches!(
                row.state,
                PageResidencyState::Unloaded | PageResidencyState::Evicted
            ) {
                row.state = PageResidencyState::Requested;
                receipt.pages_requested += 1;
            }
        }

        let mut loads_this_call = 0usize;
        for &page_id in &unique_pages {
            if self.residency[page_id as usize].state == PageResidencyState::Resident {
                // Faults for already-resident pages are free touches; they do not consume the
                // per-frame load budget and never re-read bytes.
                self.pool.touch_page(page_id);
                self.residency[page_id as usize].last_frame = self.frame_index;
                receipt.pages_already_resident += 1;
                continue;
            }
            if loads_this_call >= max_pages_per_frame {
                receipt.deferred_fault_pages += 1;
                continue;
            }
            let outcome = self.load_page(page_id, clusters)?;
            loads_this_call += 1;
            receipt.pages_loaded += 1;
            if outcome.reloaded {
                receipt.pages_reloaded += 1;
            }
            receipt.hash_checks_passed += 1;
            if outcome.evicted_page.is_some() {
                receipt.pages_evicted += 1;
            }
            receipt.payload_bytes_read += outcome.payload_bytes_read;
            receipt.payload_bytes_evicted += outcome.payload_bytes_evicted;
        }

        receipt.used_vram_bytes = self.pool.used_vram_bytes();
        receipt.budget_vram_bytes = self.pool.budget().max_vram_bytes;
        receipt.resident_page_count = self.pool.resident_page_count();
        Ok(receipt)
    }

    /// Explicitly evict a resident, unpinned page (drops slot payload bytes, clears cluster ints).
    ///
    /// Returns `Ok(false)` when the page is not resident or is pinned.
    pub fn evict_page(
        &mut self,
        page_id: u32,
        clusters: &mut [GpuVirtualCluster],
    ) -> Result<bool, ClusterPageError> {
        if self.table.entry(page_id).is_none() {
            return Err(ClusterPageError::UnknownPage(page_id));
        }
        if self.residency[page_id as usize].state != PageResidencyState::Resident {
            return Ok(false);
        }
        let Some(slot) = self.residency[page_id as usize].slot else {
            return Ok(false);
        };
        if !self.pool.evict_page(page_id) {
            return Ok(false);
        }

        let mut payload_bytes = 0u64;
        if let Some(parsed) = self.slot_payloads[slot as usize].take() {
            payload_bytes = u64::from(parsed.header.payload_bytes);
        }
        self.slot_pages[slot as usize] = None;

        let row = &mut self.residency[page_id as usize];
        row.state = PageResidencyState::Evicted;
        row.slot = None;
        row.evict_count += 1;
        row.last_frame = self.frame_index;

        let cluster_ids = self
            .table
            .entry(page_id)
            .map(|entry| entry.cluster_ids.clone())
            .unwrap_or_default();
        for cluster_id in cluster_ids {
            if let Some(cluster) = clusters.get_mut(cluster_id as usize) {
                cluster.set_resident_slot(NON_RESIDENT_SLOT);
            }
        }
        self.total_payload_bytes_evicted += payload_bytes;
        self.total_pages_evicted += 1;
        Ok(true)
    }

    /// Rebuild the upload `PackedClusterPool` from only the currently resident slots.
    #[must_use]
    pub fn build_upload(&self) -> ResidentClusterUpload {
        let mut upload = ResidentClusterUpload {
            packed_pool: PackedClusterPool::new(),
            pool_cluster_to_canonical: Vec::new(),
            canonical_to_pool_cluster: vec![NON_RESIDENT_SLOT; self.table.cluster_count()],
            resident_pages: Vec::new(),
            resident_payload_bytes: 0,
        };

        for (slot_index, page_slot) in self.slot_pages.iter().enumerate() {
            let Some(page_id) = *page_slot else {
                continue;
            };
            let Some(parsed) = self.slot_payloads[slot_index].as_ref() else {
                continue;
            };
            let Some(entry) = self.table.entry(page_id) else {
                continue;
            };
            debug_assert_eq!(parsed.headers.len(), entry.cluster_ids.len());

            let vertex_base = upload.packed_pool.vertex_words.len() as u32;
            let index_base = upload.packed_pool.index_words.len() as u32;
            let header_base = upload.packed_pool.headers.len() as u32;
            upload
                .packed_pool
                .vertex_words
                .extend_from_slice(&parsed.vertex_words);
            upload
                .packed_pool
                .index_words
                .extend_from_slice(&parsed.index_words);

            for (k, header) in parsed.headers.iter().enumerate() {
                let mut rebased = *header;
                rebased.stream_info[0] = rebased.stream_info[0].wrapping_add(vertex_base);
                rebased.stream_info[1] = rebased.stream_info[1].wrapping_add(index_base);
                upload.packed_pool.headers.push(rebased);
                let canonical = entry.cluster_ids[k];
                upload.pool_cluster_to_canonical.push(canonical);
                upload.canonical_to_pool_cluster[canonical as usize] = header_base + k as u32;
            }
            upload.resident_pages.push(page_id);
            upload.resident_payload_bytes += u64::from(parsed.header.payload_bytes);
        }
        upload
    }

    /// Drop the slot payload of an evicted page and zero its cluster slot integers.
    fn release_evicted_slot(
        &mut self,
        evicted_page: u32,
        slot: u32,
        clusters: &mut [GpuVirtualCluster],
    ) -> u64 {
        let mut payload_bytes = 0u64;
        if let Some(parsed) = self.slot_payloads[slot as usize].take() {
            payload_bytes = u64::from(parsed.header.payload_bytes);
        }
        self.slot_pages[slot as usize] = None;
        if let Some(row) = self.residency.get_mut(evicted_page as usize) {
            row.state = PageResidencyState::Evicted;
            row.slot = None;
            row.evict_count += 1;
            row.last_frame = self.frame_index;
        }
        let cluster_ids = self
            .table
            .entry(evicted_page)
            .map(|entry| entry.cluster_ids.clone())
            .unwrap_or_default();
        for cluster_id in cluster_ids {
            if let Some(cluster) = clusters.get_mut(cluster_id as usize) {
                cluster.set_resident_slot(NON_RESIDENT_SLOT);
            }
        }
        self.total_payload_bytes_evicted += payload_bytes;
        self.total_pages_evicted += 1;
        payload_bytes
    }
}

// ============================================================================
// 4b. GPU page-miss request pass (G3q)
// ============================================================================

/// Workgroup size of `cs_page_miss_requests` (one invocation per selected cull record slot).
pub const GPU_PAGE_MISS_WORKGROUP_SIZE: u32 = 64;

/// Size in `u32` words of one `GpuVisibleClusterDraw` record (8 x 4 B = 32 B).
///
/// The kernel reads `visible_draws[i * GPU_VISIBLE_DRAW_WORDS + 1]` as the cluster index
/// (word 1 of [`crate::nanite_cluster_gpu::GpuVisibleClusterDraw`]).
pub const GPU_VISIBLE_DRAW_WORDS: u32 = 8;

/// `request_state[0]`: number of page ids the GPU appended (including ones dropped on overflow).
pub const GPU_PAGE_MISS_STATE_REQUEST_COUNT: usize = 0;
/// `request_state[1]`: requests dropped because the request buffer capacity was reached.
pub const GPU_PAGE_MISS_STATE_OVERFLOW: usize = 1;
/// `request_state[2]`: selected records whose `cluster_index` was outside `cluster_to_page`.
pub const GPU_PAGE_MISS_STATE_INVALID_CLUSTERS: usize = 2;
/// `request_state[3]`: selected draw records the kernel examined.
pub const GPU_PAGE_MISS_STATE_SELECTED_EXAMINED: usize = 3;
/// Number of `u32` words in the request state buffer.
pub const GPU_PAGE_MISS_STATE_WORDS: usize = 4;

/// Per-dispatch uniform block for `cs_page_miss_requests`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct GpuPageMissUniforms {
    selected_capacity: u32,
    cluster_count: u32,
    page_count: u32,
    max_requests: u32,
}

/// WGSL source of the GPU page-miss request kernel.
///
/// One invocation per `GpuVisibleClusterDraw` slot. Only records below the GPU-written
/// `cull_state[0]` selected count are examined (the count is read on the GPU, never uploaded by
/// the host). For each selected record the kernel reads the cluster index out of the draw record
/// (`visible_draws[i * 8 + 1]`), maps it to a page id through `cluster_to_page`, tests the page's
/// bit in the `residency_bits` mask and, for a non-resident page, appends the page id once to
/// `miss_pages` using an `atomicOr` seen-bitset for de-duplication. The host only clears the
/// counter and seen bitset; it never writes a page id into `miss_pages`.
pub const NANITE_GPU_PAGE_MISS_WGSL: &str = r#"
struct PageMissUniforms {
    selected_capacity: u32,
    cluster_count: u32,
    page_count: u32,
    max_requests: u32,
};

@group(0) @binding(0) var<uniform> u: PageMissUniforms;
// GpuVisibleClusterDraw array as u32 words (8 words / 32 B per record).
@group(0) @binding(1) var<storage, read> visible_draws: array<u32>;
// Hierarchy culler state buffer; word 0 is the GPU atomic selected count.
@group(0) @binding(2) var<storage, read> cull_state: array<u32>;
// cluster_index -> page id (u32::MAX = cluster is not paged).
@group(0) @binding(3) var<storage, read> cluster_to_page: array<u32>;
// One bit per page, uploaded from HostPageResidency::residency_bitset().
@group(0) @binding(4) var<storage, read> residency_bits: array<u32>;
// Output: unique missing page ids, in GPU atomic order.
@group(0) @binding(5) var<storage, read_write> miss_pages: array<u32>;
// [request_count, overflow, invalid_cluster_count, selected_examined]
@group(0) @binding(6) var<storage, read_write> request_state: array<atomic<u32>>;
// Seen-bitset so each missing page is appended exactly once (cleared by the host per dispatch).
@group(0) @binding(7) var<storage, read_write> seen_bits: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cs_page_miss_requests(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let selected = cull_state[0u];
    let examined = min(selected, u.selected_capacity);
    if (i >= examined) {
        return;
    }
    atomicAdd(&request_state[3u], 1u);

    let cluster = visible_draws[i * 8u + 1u];
    if (cluster >= u.cluster_count) {
        atomicAdd(&request_state[2u], 1u);
        return;
    }

    let page = cluster_to_page[cluster];
    if (page >= u.page_count) {
        return;
    }

    let word = page >> 5u;
    let mask = 1u << (page & 31u);
    if ((residency_bits[word] & mask) != 0u) {
        return;
    }

    let previous = atomicOr(&seen_bits[word], mask);
    if ((previous & mask) != 0u) {
        return;
    }

    let slot = atomicAdd(&request_state[0u], 1u);
    if (slot < u.max_requests) {
        miss_pages[slot] = page;
    } else {
        atomicAdd(&request_state[1u], 1u);
    }
}
"#;

/// Dispatch summary of one [`GpuPageMissRequestPass::encode`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuPageMissDispatch {
    /// Compute workgroups dispatched in X (`ceil(selected_capacity / 64)`).
    pub workgroups: u32,
    /// Selected-draw capacity the pass was built for (cull `max_selected_draws`).
    pub selected_capacity: u32,
    /// Page ids in the virtual page table (valid `page id` universe).
    pub page_count: u32,
    /// Request buffer capacity in page ids (equals `page_count`).
    pub max_requests: u32,
}

/// Verification readback of one GPU page-miss request pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuPageMissReadback {
    /// Request count the GPU atomic produced (can exceed `raw_request_pages.len()` on overflow).
    pub request_count: u32,
    /// Requests that found no request-buffer slot (must be 0 for a complete list).
    pub overflow: u32,
    /// Selected records whose cluster index was outside `cluster_to_page`.
    pub invalid_clusters: u32,
    /// Selected records the kernel examined (`min(cull_state[0], selected_capacity)`).
    pub selected_examined: u32,
    /// Raw page ids in GPU atomic write order (set-compare or sort before hashing).
    pub raw_request_pages: Vec<u32>,
}

impl GpuPageMissReadback {
    /// Deterministic ascending miss-page list (the GPU already de-duplicated page ids).
    #[must_use]
    pub fn sorted_request_pages(&self) -> Vec<u32> {
        let mut v = self.raw_request_pages.clone();
        v.sort_unstable();
        v
    }
}

/// GPU pass turning a hierarchy-cull selection into a page-miss request list.
///
/// It reads (never writes) the hierarchy culler's `GpuVisibleClusterDraw` output and its atomic
/// state word 0. Each selected `cluster_index` is mapped through `cluster_to_page`; the page's
/// bit in the residency bitset decides miss vs hit; a miss appends the page id to the GPU
/// request buffer exactly once.
///
/// Host contract: [`Self::encode`] writes **only** the residency bitset, the uniform block, and
/// clears the request counter + de-duplication bitset. The host never writes a page id into the
/// request buffer; the ids exist only in GPU memory until [`Self::readback`] copies them back
/// for verification and to feed [`HostPageResidency::service_page_faults`].
#[allow(dead_code)] // uniform/map buffers stay resident; the bind group references them
#[derive(Debug)]
pub struct GpuPageMissRequestPass {
    pipeline: wgpu::ComputePipeline,
    uniform_buffer: wgpu::Buffer,
    cluster_to_page_buffer: wgpu::Buffer,
    residency_buffer: wgpu::Buffer,
    request_state_buffer: wgpu::Buffer,
    miss_pages_buffer: wgpu::Buffer,
    seen_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    cluster_count: u32,
    page_count: u32,
    max_requests: u32,
    selected_capacity: u32,
    residency_words: u32,
    workgroups: u32,
}

impl GpuPageMissRequestPass {
    /// Build the pass against a hierarchy culler's visible-draw and state buffers.
    ///
    /// `cluster_to_page` is indexed by the culler's `cluster_index` and holds page ids
    /// (`u32::MAX` or any id `>= page_count` = cluster is not paged; skipped). Its length defines
    /// `cluster_count`. `visible_draws_buffer` must be the culler's `visible_draws_buffer()` (an
    /// array of `max_selected_draws` `GpuVisibleClusterDraw` records) and `cull_state_buffer`
    /// its `state_buffer()` (word 0 = GPU selected count).
    pub fn new(
        device: &wgpu::Device,
        cluster_to_page: &[u32],
        page_count: u32,
        max_selected_draws: u32,
        visible_draws_buffer: &wgpu::Buffer,
        cull_state_buffer: &wgpu::Buffer,
    ) -> Result<Self, ClusterPageError> {
        if cluster_to_page.is_empty() {
            return Err(ClusterPageError::InvalidGpuPageMissConfig(
                "cluster_to_page must not be empty".into(),
            ));
        }
        if page_count == 0 {
            return Err(ClusterPageError::InvalidGpuPageMissConfig(
                "page_count must be > 0".into(),
            ));
        }
        if max_selected_draws == 0 {
            return Err(ClusterPageError::InvalidGpuPageMissConfig(
                "max_selected_draws must be > 0".into(),
            ));
        }
        let cluster_count = u32::try_from(cluster_to_page.len()).map_err(|_| {
            ClusterPageError::InvalidGpuPageMissConfig("cluster_to_page length exceeds u32".into())
        })?;
        let max_requests = page_count;
        let residency_words = page_count.div_ceil(32);
        let workgroups = max_selected_draws.div_ceil(GPU_PAGE_MISS_WORKGROUP_SIZE);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nanite_gpu_page_miss_wgsl"),
            source: wgpu::ShaderSource::Wgsl(NANITE_GPU_PAGE_MISS_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nanite_gpu_page_miss_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_layout_entry(1, true),
                storage_layout_entry(2, true),
                storage_layout_entry(3, true),
                storage_layout_entry(4, true),
                storage_layout_entry(5, false),
                storage_layout_entry(6, false),
                storage_layout_entry(7, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nanite_gpu_page_miss_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_page_miss_requests"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_page_miss_requests"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_gpu_page_miss_uniforms"),
            size: size_of::<GpuPageMissUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_to_page_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("nanite_gpu_page_miss_cluster_to_page"),
            contents: bytemuck::cast_slice(cluster_to_page),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let residency_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_gpu_page_miss_residency_bits"),
            size: u64::from(residency_words) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let request_state_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_gpu_page_miss_request_state"),
            size: (GPU_PAGE_MISS_STATE_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let miss_pages_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_gpu_page_miss_requests"),
            size: u64::from(max_requests) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let seen_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_gpu_page_miss_seen_bits"),
            size: u64::from(residency_words) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nanite_gpu_page_miss_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: visible_draws_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cull_state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cluster_to_page_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: residency_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: miss_pages_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: request_state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: seen_buffer.as_entire_binding(),
                },
            ],
        });

        let pass = Self {
            pipeline,
            uniform_buffer,
            cluster_to_page_buffer,
            residency_buffer,
            request_state_buffer,
            miss_pages_buffer,
            seen_buffer,
            bind_group,
            cluster_count,
            page_count,
            max_requests,
            selected_capacity: max_selected_draws,
            residency_words,
            workgroups,
        };
        // Static input: cluster -> page map never changes for a page table.
        // (The residency bitset is uploaded per encode call.)
        Ok(pass)
    }

    /// Encode the clear + page-miss compute dispatch for this frame.
    ///
    /// `residency_bitset` must be `ceil(page_count / 32)` words, e.g.
    /// [`HostPageResidency::residency_bitset`]. Host writes this frame: the residency bitset, the
    /// uniform block and zeroes for the request counter/dedup bitset (never page ids).
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        residency_bitset: &[u32],
    ) -> Result<GpuPageMissDispatch, ClusterPageError> {
        if residency_bitset.len() != self.residency_words as usize {
            return Err(ClusterPageError::InvalidGpuPageMissConfig(format!(
                "residency bitset has {} words, expected {} for {} pages",
                residency_bitset.len(),
                self.residency_words,
                self.page_count
            )));
        }
        let uniforms = GpuPageMissUniforms {
            selected_capacity: self.selected_capacity,
            cluster_count: self.cluster_count,
            page_count: self.page_count,
            max_requests: self.max_requests,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(
            &self.residency_buffer,
            0,
            bytemuck::cast_slice(residency_bitset),
        );
        queue.write_buffer(
            &self.request_state_buffer,
            0,
            bytemuck::cast_slice(&[0u32; GPU_PAGE_MISS_STATE_WORDS]),
        );
        let zero_seen = vec![0u32; self.residency_words as usize];
        queue.write_buffer(&self.seen_buffer, 0, bytemuck::cast_slice(&zero_seen));

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nanite_gpu_page_miss_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.workgroups, 1, 1);
        drop(pass);

        Ok(GpuPageMissDispatch {
            workgroups: self.workgroups,
            selected_capacity: self.selected_capacity,
            page_count: self.page_count,
            max_requests: self.max_requests,
        })
    }

    /// Copy the GPU request state + request list back to the host (verification readback).
    ///
    /// Returns at most `max_requests` page ids (the GPU atomic count is still reported in full;
    /// a non-zero `overflow` means the list is incomplete — impossible when `max_requests ==
    /// page_count` because the seen-bitset makes every page appear at most once).
    pub fn readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<GpuPageMissReadback, ClusterPageError> {
        let state_bytes = GPU_PAGE_MISS_STATE_WORDS * 4;
        let pages_bytes = self.max_requests as usize * 4;
        let state_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_gpu_page_miss_state_readback"),
            size: state_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pages_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nanite_gpu_page_miss_requests_readback"),
            size: pages_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nanite_gpu_page_miss_readback_copy"),
        });
        enc.copy_buffer_to_buffer(
            &self.request_state_buffer,
            0,
            &state_staging,
            0,
            state_bytes as u64,
        );
        enc.copy_buffer_to_buffer(
            &self.miss_pages_buffer,
            0,
            &pages_staging,
            0,
            pages_bytes as u64,
        );
        queue.submit(Some(enc.finish()));
        let state = read_mapped_u32(device, &state_staging, state_bytes)?;
        let pages = read_mapped_u32(device, &pages_staging, pages_bytes)?;
        let request_count = state[GPU_PAGE_MISS_STATE_REQUEST_COUNT];
        let n = (request_count as usize).min(self.max_requests as usize);
        Ok(GpuPageMissReadback {
            request_count,
            overflow: state[GPU_PAGE_MISS_STATE_OVERFLOW],
            invalid_clusters: state[GPU_PAGE_MISS_STATE_INVALID_CLUSTERS],
            selected_examined: state[GPU_PAGE_MISS_STATE_SELECTED_EXAMINED],
            raw_request_pages: pages[..n].to_vec(),
        })
    }

    /// Selected-draw capacity the pass was built for.
    #[inline]
    #[must_use]
    pub const fn selected_capacity(&self) -> u32 {
        self.selected_capacity
    }

    /// Page count of the page table the pass was built for.
    #[inline]
    #[must_use]
    pub const fn page_count(&self) -> u32 {
        self.page_count
    }

    /// Request buffer capacity in page ids.
    #[inline]
    #[must_use]
    pub const fn max_requests(&self) -> u32 {
        self.max_requests
    }

    /// Request list GPU buffer (`u32` page ids in atomic write order).
    #[inline]
    #[must_use]
    pub fn request_buffer(&self) -> &wgpu::Buffer {
        &self.miss_pages_buffer
    }

    /// Request state GPU buffer (`[count, overflow, invalid, examined]`).
    #[inline]
    #[must_use]
    pub fn request_state_buffer(&self) -> &wgpu::Buffer {
        &self.request_state_buffer
    }

    /// Uniform workgroup count of the dispatch.
    #[inline]
    #[must_use]
    pub const fn workgroups(&self) -> u32 {
        self.workgroups
    }
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn read_mapped_u32(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u32>, ClusterPageError> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| ClusterPageError::Io(format!("GPU poll failed during page-miss readback: {e}")))?;
    rx.recv()
        .map_err(|_| ClusterPageError::Io("page-miss GPU readback channel closed".into()))?
        .map_err(|e| ClusterPageError::Io(format!("page-miss GPU map failed: {e}")))?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| ClusterPageError::Io(format!("page-miss GPU mapped range failed: {e}")))?;
    let mut out = Vec::with_capacity(byte_len / 4);
    for chunk in mapped[..byte_len.min(mapped.len())].chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

// ============================================================================
// 5. Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use crate::gpu_visbuf_3dgs_sr::GpuVisBufVertex;
    use crate::nanite_cluster_codec::{
        ClusterEncodeOptions, ClusterVertexProfile, decode_pool_cpu,
    };

    /// Build a deterministic pool of `cluster_count` 2-triangle clusters with distinct positions.
    fn test_pool(cluster_count: usize) -> PackedClusterPool {
        let mut pool = PackedClusterPool::new();
        for c in 0..cluster_count {
            let base = c as f32 * 2.0;
            let vertices = [
                GpuVisBufVertex::new([base, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
                GpuVisBufVertex::new([base + 1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
                GpuVisBufVertex::new([base, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
                GpuVisBufVertex::new([base + 1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            ];
            let triangles = [[0u8, 1, 2], [1, 3, 2]];
            pool.push_cluster(
                &vertices,
                &triangles,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
            )
            .expect("test cluster encode");
        }
        pool
    }

    fn page_clusters(cluster_count: usize, clusters_per_page: usize) -> Vec<GpuVirtualCluster> {
        let table = ClusterPageTable::partition(&test_pool(cluster_count), clusters_per_page)
            .expect("partition")
            .0;
        (0..cluster_count)
            .map(|cluster_id| {
                let page_id = table
                    .page_of_cluster(cluster_id as u32)
                    .expect("cluster has page");
                GpuVirtualCluster::new(
                    [0.0, 0.0, -5.0, 1.0],
                    [0.0, 0.0, -5.0, 1.0],
                    0.0,
                    1.0,
                    page_id,
                    NON_RESIDENT_SLOT,
                    2,
                    0,
                    0,
                    0,
                )
            })
            .collect()
    }

    #[test]
    fn content_hash_is_the_documented_fnv1a_128_value() {
        assert_eq!(
            cluster_page_content_hash(&[], b"tessera-g3k"),
            0xf593_be0a_52d6_2033_53f3_927c_65be_16dc
        );
        let _ = CLUSTER_PAGE_HEADER_BYTES;
    }

    #[test]
    fn cluster_page_roundtrips_and_detects_tampering() {
        let pool = test_pool(5);
        let (table, pages) = ClusterPageTable::partition(&pool, 2).expect("partition into 3 pages");
        assert_eq!(table.page_count(), 3);
        assert_eq!(pages.len(), 3);
        assert_eq!(table.cluster_count(), 5);
        assert_eq!(table.page_of_cluster(0), Some(0));
        assert_eq!(table.page_of_cluster(2), Some(1));
        assert_eq!(table.page_of_cluster(4), Some(2));
        assert_eq!(table.entry(0).unwrap().cluster_ids, vec![0, 1]);
        assert_eq!(table.entry(2).unwrap().cluster_ids, vec![4]);

        let parsed = pages[0].parse().expect("page 0 parses");
        assert_eq!(parsed.header.page_id, 0);
        assert_eq!(parsed.cluster_count(), 2);
        // Page-local word offsets start at zero regardless of the global pool offset.
        assert_eq!(parsed.headers[0].vertex_word_offset(), 0);
        assert_eq!(parsed.headers[1].vertex_word_offset(), 12);
        assert_eq!(parsed.headers[1].index_word_offset(), 2);
        assert_eq!(parsed.header.payload_bytes as usize, pages[0].len());

        // Decoding the parsed page gives the same vertices/triangles as the canonical clusters.
        let mut page_pool = PackedClusterPool::new();
        page_pool.headers = parsed.headers.clone();
        page_pool.vertex_words = parsed.vertex_words.clone();
        page_pool.index_words = parsed.index_words.clone();
        let decoded = decode_pool_cpu(&page_pool);
        let full = decode_pool_cpu(&pool);
        assert_eq!(decoded.vertices.len(), 8);
        for v in 0..8 {
            assert_eq!(decoded.vertices[v].position, full.vertices[v].position);
            assert_eq!(decoded.vertices[v].normal, full.vertices[v].normal);
            assert_eq!(decoded.vertices[v].uv, full.vertices[v].uv);
        }

        // Tamper with one body byte -> hash mismatch, with no panics.
        let mut corrupted = pages[0].bytes().to_vec();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        assert!(matches!(
            ParsedClusterPage::parse(&corrupted),
            Err(ClusterPageError::HashMismatch { .. })
        ));

        // Magic, truncation, version and page id checks.
        let mut bad_magic = pages[0].bytes().to_vec();
        bad_magic[0] = b'X';
        assert!(matches!(
            ParsedClusterPage::parse(&bad_magic),
            Err(ClusterPageError::BadMagic { .. })
        ));
        assert!(matches!(
            ParsedClusterPage::parse(&pages[0].bytes()[..20]),
            Err(ClusterPageError::HeaderTooShort { .. })
        ));
        assert!(matches!(
            ParsedClusterPage::parse(&pages[0].bytes()[..pages[0].len() - 4]),
            Err(ClusterPageError::LengthMismatch { .. })
        ));
        let mut bad_version = pages[0].bytes().to_vec();
        bad_version[4] = 9;
        assert!(matches!(
            ParsedClusterPage::parse(&bad_version),
            Err(ClusterPageError::UnsupportedVersion(9))
        ));

        // Duplicate / out-of-range cluster ids rejected at pack time.
        assert!(matches!(
            PackedClusterPage::from_pool(&pool, 0, &[0, 0]),
            Err(ClusterPageError::DuplicateCluster(0))
        ));
        assert!(matches!(
            PackedClusterPage::from_pool(&pool, 0, &[99]),
            Err(ClusterPageError::ClusterOutOfRange(99))
        ));
        assert!(matches!(
            ClusterPageTable::partition(&pool, 0),
            Err(ClusterPageError::ZeroClustersPerPage)
        ));
    }

    #[test]
    fn host_residency_loads_evicts_real_payload_bytes_and_sets_resident_slots() {
        let pool = test_pool(6);
        let (table, pages) = ClusterPageTable::partition(&pool, 2).expect("3 pages of 2 clusters");
        let mut clusters = page_clusters(6, 2);
        let payload_lens: Vec<u64> = pages.iter().map(|p| p.len() as u64).collect();

        let mut manager = HostPageResidency::new(
            table.clone(),
            2,
            Box::new(MemoryClusterPageSource::from_pages(&pages)),
        )
        .expect("manager");
        assert_eq!(manager.pool().budget().max_resident_slots(), 2);
        assert!(manager
            .residency_table()
            .iter()
            .all(|row| row.state == PageResidencyState::Unloaded));

        // Load pages 0 and 1 -> both fit; bytes read, hash checked, cluster ints set.
        let out0 = manager
            .load_page(0, &mut clusters)
            .expect("load page 0");
        assert_eq!(out0.slot, 0);
        assert_eq!(out0.payload_bytes_read, payload_lens[0]);
        assert_eq!(out0.evicted_page, None);
        let out1 = manager.load_page(1, &mut clusters).expect("load page 1");
        assert_eq!(out1.slot, 1);
        assert_eq!(out1.payload_bytes_read, payload_lens[1]);
        assert_eq!(manager.total_payload_bytes_read(), payload_lens[0] + payload_lens[1]);
        assert_eq!(manager.total_hash_checks_passed(), 2);
        assert_eq!(manager.page_state(0), Some(PageResidencyState::Resident));
        assert_eq!(manager.residency_table()[0].slot, Some(0));
        assert_eq!(manager.residency_table()[1].slot, Some(1));
        assert_eq!(clusters[0].resident_slot(), 0);
        assert_eq!(clusters[1].resident_slot(), 0);
        assert_eq!(clusters[2].resident_slot(), 1);
        assert_eq!(clusters[3].resident_slot(), 1);
        assert_eq!(clusters[4].resident_slot(), NON_RESIDENT_SLOT);
        assert!(manager.slot_payload(0).is_some());
        assert_eq!(manager.resident_payload_bytes(), payload_lens[0] + payload_lens[1]);

        // Loading page 2 evicts the LRU tail (page 0): bytes dropped, slot int cleared.
        manager.begin_frame();
        let out2 = manager.load_page(2, &mut clusters).expect("load page 2");
        assert_eq!(out2.evicted_page, Some(0));
        assert_eq!(out2.payload_bytes_evicted, payload_lens[0]);
        assert_eq!(out2.payload_bytes_read, payload_lens[2]);
        assert_eq!(out2.slot, 0);
        assert_eq!(manager.page_state(0), Some(PageResidencyState::Evicted));
        assert_eq!(manager.residency_table()[0].slot, None);
        assert_eq!(manager.residency_table()[0].evict_count, 1);
        assert_eq!(clusters[0].resident_slot(), NON_RESIDENT_SLOT);
        assert_eq!(clusters[2].resident_slot(), 1);
        assert_eq!(clusters[4].resident_slot(), 0);
        assert_eq!(manager.total_pages_evicted(), 1);
        assert_eq!(manager.total_payload_bytes_evicted(), payload_lens[0]);
        assert!(manager
            .slot_payload(0)
            .map(|p| p.header.page_id == 2)
            .unwrap_or(false));
        // bytes are gone from the evicted slot's former content: no page 0 payload is resident.
        assert_eq!(manager.resident_payload_bytes(), payload_lens[1] + payload_lens[2]);

        // A page fault for page 0 reloads its real bytes and evicts page 1.
        manager.begin_frame();
        let fault = PageFaultRequest {
            page_id: 0,
            cluster_id: 0,
            fallback_cluster_id: 1,
            priority_sse_fixed: 4096,
        };
        let receipt = manager
            .service_page_faults(&[fault], &mut clusters, 4)
            .expect("service fault");
        assert_eq!(receipt.faults_received, 1);
        assert_eq!(receipt.unique_fault_pages, 1);
        assert_eq!(receipt.pages_requested, 1);
        assert_eq!(receipt.pages_loaded, 1);
        assert_eq!(receipt.pages_reloaded, 1);
        assert_eq!(receipt.pages_evicted, 1);
        assert_eq!(receipt.payload_bytes_read, payload_lens[0]);
        assert_eq!(receipt.payload_bytes_evicted, payload_lens[1]);
        assert_eq!(receipt.hash_checks_passed, 1);
        assert_eq!(receipt.deferred_fault_pages, 0);
        assert_eq!(receipt.used_vram_bytes, manager.pool().used_vram_bytes());
        assert_eq!(manager.page_state(0), Some(PageResidencyState::Resident));
        assert_eq!(manager.page_state(1), Some(PageResidencyState::Evicted));
        assert_eq!(manager.page_state(2), Some(PageResidencyState::Resident));
        assert_eq!(manager.residency_table()[0].load_count, 2);
        // The reload of page 0 took the LRU victim slot (page 1's former slot 1); page 2 stays
        // in slot 0.
        assert_eq!(clusters[0].resident_slot(), 1);
        assert_eq!(clusters[1].resident_slot(), 1);
        assert_eq!(clusters[2].resident_slot(), NON_RESIDENT_SLOT);
        assert_eq!(clusters[4].resident_slot(), 0);
        assert!(manager.pool().used_vram_bytes() <= manager.pool().budget().max_vram_bytes);

        // Upload from the resident slots only.
        let upload = manager.build_upload();
        assert_eq!(upload.pool_cluster_to_canonical, vec![4, 5, 0, 1]);
        assert_eq!(upload.canonical_to_pool_cluster, vec![2, 3, NON_RESIDENT_SLOT, NON_RESIDENT_SLOT, 0, 1]);
        assert_eq!(upload.resident_pages, vec![2, 0]);
        assert_eq!(upload.resident_payload_bytes, payload_lens[0] + payload_lens[2]);
        assert_eq!(upload.packed_pool.headers.len(), 4);
        assert_eq!(decode_pool_cpu(&upload.packed_pool).vertices.len(), 16);
        // The rebuilt pool decodes clusters 4/5/0/1 identically to the canonical pool.
        let full = decode_pool_cpu(&pool);
        let decoded = decode_pool_cpu(&upload.packed_pool);
        for (upload_cluster, canonical) in [4usize, 5, 0, 1].iter().enumerate() {
            for v in 0..4 {
                let a = decoded.vertices[upload_cluster * 4 + v];
                let b = full.vertices[*canonical * 4 + v];
                assert_eq!(a.position, b.position);
                assert_eq!(a.normal, b.normal);
                assert_eq!(a.uv, b.uv);
            }
        }

        // Explicit eviction then reload.
        assert!(manager.evict_page(0, &mut clusters).expect("evict page 0"));
        assert_eq!(manager.page_state(0), Some(PageResidencyState::Evicted));
        assert_eq!(clusters[0].resident_slot(), NON_RESIDENT_SLOT);
        assert_eq!(manager.resident_page_count(), 1);
        assert!(!manager.evict_page(0, &mut clusters).expect("already evicted"));
        assert_eq!(manager.page_state(2), Some(PageResidencyState::Resident));
    }

    #[test]
    fn fault_service_respects_priority_dedup_frame_budget_and_requested_state() {
        let pool = test_pool(6);
        let (table, pages) = ClusterPageTable::partition(&pool, 2).expect("3 pages");
        let mut clusters = page_clusters(6, 2);
        let mut manager = HostPageResidency::new(
            table,
            3,
            Box::new(MemoryClusterPageSource::from_pages(&pages)),
        )
        .expect("manager");

        let faults = [
            PageFaultRequest {
                page_id: 2,
                cluster_id: 4,
                fallback_cluster_id: 0,
                priority_sse_fixed: 100,
            },
            PageFaultRequest {
                page_id: 0,
                cluster_id: 0,
                fallback_cluster_id: 0,
                priority_sse_fixed: 900,
            },
            PageFaultRequest {
                page_id: 0,
                cluster_id: 1,
                fallback_cluster_id: 0,
                priority_sse_fixed: 500,
            },
            PageFaultRequest {
                page_id: 1,
                cluster_id: 2,
                fallback_cluster_id: 0,
                priority_sse_fixed: 300,
            },
        ];
        let first = manager
            .service_page_faults(&faults, &mut clusters, 1)
            .expect("first service call");
        assert_eq!(first.faults_received, 4);
        assert_eq!(first.unique_fault_pages, 3);
        assert_eq!(first.pages_requested, 3);
        assert_eq!(first.pages_loaded, 1);
        assert_eq!(first.deferred_fault_pages, 2);
        assert_eq!(first.pages_evicted, 0);
        // Highest-priority page 0 loaded first.
        assert_eq!(manager.page_state(0), Some(PageResidencyState::Resident));
        assert_eq!(manager.page_state(1), Some(PageResidencyState::Requested));
        assert_eq!(manager.page_state(2), Some(PageResidencyState::Requested));

        // Serving the same faults again loads page 1 next (priority 300 > 100).
        let second = manager
            .service_page_faults(&faults, &mut clusters, 1)
            .expect("second service call");
        assert_eq!(second.pages_loaded, 1);
        assert_eq!(manager.page_state(1), Some(PageResidencyState::Resident));
        assert_eq!(manager.page_state(2), Some(PageResidencyState::Requested));
        assert_eq!(manager.residency_table()[0].load_count, 1);

        // A re-sent fault for an already-resident page is touched, not reloaded.
        let touch = manager
            .service_page_faults(&faults[1..2], &mut clusters, 1)
            .expect("touch");
        assert_eq!(touch.pages_already_resident, 1);
        assert_eq!(touch.pages_loaded, 0);
        assert_eq!(touch.payload_bytes_read, 0);
        assert_eq!(manager.residency_table()[0].load_count, 1);
    }

    #[test]
    fn all_resident_upload_reassembles_byte_identical_headers_and_words() {
        let pool = test_pool(7);
        let (table, pages) = ClusterPageTable::partition(&pool, 3).expect("3 pages");
        let mut manager = HostPageResidency::new(
            table,
            3,
            Box::new(MemoryClusterPageSource::from_pages(&pages)),
        )
        .expect("manager");
        for page_id in 0..pages.len() as u32 {
            let outcome = manager.load_page(page_id, &mut []).expect("load");
            assert!(!outcome.already_resident);
        }
        let upload = manager.build_upload();
        assert_eq!(upload.packed_pool.headers, pool.headers);
        assert_eq!(upload.packed_pool.vertex_words, pool.vertex_words);
        assert_eq!(upload.packed_pool.index_words, pool.index_words);
        assert_eq!(upload.pool_cluster_to_canonical, (0..7u32).collect::<Vec<_>>());
        assert_eq!(decode_pool_cpu(&upload.packed_pool), decode_pool_cpu(&pool));
        assert_eq!(
            manager.resident_payload_bytes(),
            manager.table().total_payload_bytes()
        );
        assert_eq!(manager.total_pages_reloaded(), 0);
    }

    #[test]
    fn work_item_filtering_drops_evicted_pages_and_remaps_cluster_ids() {
        let pool = test_pool(6);
        let (table, pages) = ClusterPageTable::partition(&pool, 2).expect("3 pages");
        let mut manager = HostPageResidency::new(
            table,
            2,
            Box::new(MemoryClusterPageSource::from_pages(&pages)),
        )
        .expect("manager");
        manager.load_page(0, &mut []).expect("load 0");
        manager.load_page(1, &mut []).expect("load 1");
        manager.begin_frame();
        manager.load_page(2, &mut []).expect("load 2 -> evict 0");
        let upload = manager.build_upload();

        let work_items: Vec<GpuCompressedClusterWorkItem> = (0..6u32)
            .map(|c| GpuCompressedClusterWorkItem::new(0, c))
            .collect();
        let filtered = upload.filter_work_items(&work_items);
        assert_eq!(
            filtered.iter().map(|w| w.cluster_id).collect::<Vec<_>>(),
            vec![2, 3, 0, 1]
        );
        // Slot 0 now holds page 2 (clusters 4,5); slot 1 holds page 1 (clusters 2,3).
        assert_eq!(upload.pool_cluster_to_canonical, vec![4, 5, 2, 3]);
        assert_eq!(
            upload.canonical_to_pool_cluster,
            vec![NON_RESIDENT_SLOT, NON_RESIDENT_SLOT, 2, 3, 0, 1]
        );
    }

    #[test]
    fn file_page_source_reads_real_payload_bytes_from_disk() {
        let pool = test_pool(5);
        let (table, pages) = ClusterPageTable::partition(&pool, 2).expect("3 pages");
        let unique = format!(
            "foreplay-tessera-page-stream-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let path = std::env::temp_dir().join(unique);

        let mut store = FileClusterPageSource::create(&path, &pages).expect("write page store");
        assert_eq!(store.reads(), 0);
        let bytes = store.read_page(1).expect("read page 1");
        assert_eq!(bytes, pages[1].bytes());
        assert_eq!(store.reads(), 1);
        assert_eq!(store.bytes_read(), pages[1].len() as u64);
        assert!(matches!(
            store.read_page(9),
            Err(ClusterPageError::UnknownPage(9))
        ));
        let on_disk_len = std::fs::metadata(&path).expect("stat page file").len();
        assert_eq!(on_disk_len, table.total_payload_bytes());
        drop(store);

        // Reopen using only lengths and read through the residency manager.
        let lengths = table
            .entries()
            .iter()
            .map(|e| e.payload_bytes)
            .collect::<Vec<_>>();
        let reopened = FileClusterPageSource::open(&path, &lengths).expect("reopen");
        let mut manager = HostPageResidency::new(table, 2, Box::new(reopened)).expect("manager");
        let outcome = manager.load_page(2, &mut []).expect("load page 2 from disk");
        assert_eq!(outcome.payload_bytes_read, pages[2].len() as u64);
        assert_eq!(manager.page_state(2), Some(PageResidencyState::Resident));

        std::fs::remove_file(&path).expect("remove temp page store");
    }

    #[test]
    fn payload_larger_than_slot_capacity_fails_closed() {
        let pool = test_pool(4);
        let (table, pages) = ClusterPageTable::partition(&pool, 2).expect("2 pages");
        let budget = VramPoolBudget::new(64, 64, 1 << 20);
        let result = HostPageResidency::with_budget(
            table,
            budget,
            Box::new(MemoryClusterPageSource::from_pages(&pages)),
        );
        assert!(matches!(
            result,
            Err(ClusterPageError::PayloadExceedsSlot { .. })
        ));
    }

    #[test]
    fn residency_bitset_tracks_page_state_transitions() {
        let pool = test_pool(4);
        let (table, pages) = ClusterPageTable::partition(&pool, 2).expect("2 pages");
        let source = MemoryClusterPageSource::from_pages(&pages);
        let mut manager =
            HostPageResidency::new(table, 2, Box::new(source)).expect("manager");
        assert_eq!(manager.residency_bitset(), vec![0u32]);
        manager.load_page(0, &mut []).expect("load page 0");
        assert_eq!(manager.residency_bitset(), vec![0b01u32]);
        manager.load_page(1, &mut []).expect("load page 1");
        assert_eq!(manager.residency_bitset(), vec![0b11u32]);
        assert!(manager.evict_page(1, &mut []).expect("evict page 1"));
        assert_eq!(manager.residency_bitset(), vec![0b01u32]);
    }

    #[test]
    fn gpu_page_miss_requests_follow_cull_selection_and_residency_bitset() {
        use crate::nanite_cluster_gpu::GpuVisibleClusterDraw;
        use wgpu::util::DeviceExt;

        let device_wrap = crate::WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else {
            return;
        };
        let queue = device_wrap.queue().expect("wgpu queue");

        // Four draw slots; the GPU cull state says three of them were selected. Record 2 repeats
        // the cluster of record 0 (same page -> the GPU must emit the page id only once).
        let draws = vec![
            GpuVisibleClusterDraw {
                instance_index: 0,
                cluster_index: 5,
                ..GpuVisibleClusterDraw::default()
            },
            GpuVisibleClusterDraw {
                instance_index: 0,
                cluster_index: 9,
                ..GpuVisibleClusterDraw::default()
            },
            GpuVisibleClusterDraw {
                instance_index: 0,
                cluster_index: 5,
                ..GpuVisibleClusterDraw::default()
            },
            GpuVisibleClusterDraw::default(),
        ];
        let draws_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("page_miss_test_draws"),
            contents: bytemuck::cast_slice(&draws),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mut state = vec![0u32; 4];
        state[0] = 3;
        let state_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("page_miss_test_state"),
            contents: bytemuck::cast_slice(&state),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let mut cluster_to_page = vec![u32::MAX; 16];
        cluster_to_page[5] = 1;
        cluster_to_page[9] = 2;
        cluster_to_page[3] = 0;
        let pass = GpuPageMissRequestPass::new(
            device,
            &cluster_to_page,
            4,
            4,
            &draws_buffer,
            &state_buffer,
        )
        .expect("page-miss pass");
        assert_eq!(pass.workgroups(), 1);
        assert_eq!(pass.page_count(), 4);

        let run = |bits: [u32; 1]| -> GpuPageMissReadback {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("page_miss_test_enc"),
            });
            pass.encode(queue, &mut enc, &bits).expect("encode miss pass");
            queue.submit(Some(enc.finish()));
            let err = pollster::block_on(scope.pop());
            assert!(err.is_none(), "wgpu validation error in page-miss pass: {err:?}");
            pass.readback(device, queue).expect("readback miss pass")
        };

        // Pages 0 and 1 resident -> selected cluster 5 (page 1) hits, cluster 9 (page 2) misses
        // once despite the duplicate selected record.
        let r = run([0b0011]);
        assert_eq!(r.request_count, 1);
        assert_eq!(r.raw_request_pages, vec![2]);
        assert_eq!(r.selected_examined, 3);
        assert_eq!(r.overflow, 0);
        assert_eq!(r.invalid_clusters, 0);
        assert_eq!(r.sorted_request_pages(), vec![2]);

        // Nothing resident -> both selected pages are requested exactly once.
        let r = run([0b0000]);
        assert_eq!(r.request_count, 2);
        assert_eq!(r.sorted_request_pages(), vec![1, 2]);
        assert_eq!(r.selected_examined, 3);

        // Everything resident -> the same selection produces no requests.
        let r = run([0b1111]);
        assert_eq!(r.request_count, 0);
        assert!(r.raw_request_pages.is_empty());
        assert_eq!(r.selected_examined, 3);

        // The GPU reads the selected count from the cull state buffer: with count=1 only the
        // first record (cluster 5 -> page 1) is examined.
        queue.write_buffer(
            &state_buffer,
            0,
            bytemuck::cast_slice(&[1u32, 0, 0, 0]),
        );
        let r = run([0b0000]);
        assert_eq!(r.selected_examined, 1);
        assert_eq!(r.sorted_request_pages(), vec![1]);
        assert_eq!(r.request_count, 1);
    }
}
