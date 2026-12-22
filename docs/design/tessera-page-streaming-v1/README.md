# Tessera G3k — first real cluster page payload + host residency + visible streaming proof (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave H **G3k** `tessera-page-streaming-v1`
**Status:** first real virtual-stream page residency step landed. There is now a hashed page
payload byte format, a virtual page table, a file-backed byte store, and a host residency
manager that moves **real payload bytes** into fixed physical slots (reading the existing
`ResidentClusterPool` LRU), evicts the payload, and rebuilds the compressed VisBuf upload pool
from only the resident slots. On a 6,016-triangle / 47-cluster LOD0 cut: the all-resident
reference covers **65,244 px (28.318 %)**; evicting the most-visible page (page 8, 4 clusters)
removes exactly **17,473 covered px** and changes those 17,473 RGBA pixels; reloading that page
through a `PageFaultRequest` restores the frame **bit-identically** (RGBA8, depth, payload and
work-item-index buffers) and the PNG is byte-identical (same SHA-256) to the reference; a
2-slot LRU run over 12 pages evicts **10 pages** after reading all **95,664 saved payload bytes**.

Authoritative numbers: [`receipt.json`](receipt.json). Proof:
[`examples/tessera_page_streaming.rs`](../../../crates/foreplay-render/examples/tessera_page_streaming.rs).

## 1. Start state (what was integer-only)

`ResidentClusterPool` in
[`nanite_virtual_stream.rs`](../../../crates/foreplay-render/src/nanite_virtual_stream.rs) owned
a hard VRAM slot budget, an O(1) intrusive LRU chain, `page_to_slot`, and
`service_page_faults`, which sorted faults and rewrote `GpuVirtualCluster::resident_slot` plus
`used_vram_bytes = occupied_slot_count * page_size`. No page had a byte representation: no
payload format, no page table, no byte store / I/O, no parsed payload per slot, and no upload
rebuild from resident bytes. The closure brief said so explicitly.

The **legacy** `ResidentClusterPool::service_page_faults` is left unchanged and is still
integer-only. This slice adds a separate, byte-moving path (`nanite_cluster_pages`) and one
extra pool primitive (`ResidentClusterPool::evict_page`) so the existing slot/LRU accounting can
be reused without changing the legacy method's behaviour.

## 2. What landed

| file | change |
|---|---|
| `crates/foreplay-render/src/nanite_cluster_pages.rs` | **new** — page payload format + hash, page table, memory/file page sources, `HostPageResidency` (per-page state table, load / fault-service / evict, payload slots, upload rebuild), 8 unit tests |
| `crates/foreplay-render/src/lib.rs` | +`pub mod nanite_cluster_pages;` |
| `crates/foreplay-render/src/nanite_virtual_stream.rs` | +`ResidentClusterPool::evict_page(page_id) -> bool` (frees slot, pushes it to `free_slots`, never evicts pinned roots) and one new unit test |
| `crates/foreplay-render/examples/tessera_page_streaming.rs` | **new** proof example |
| `docs/design/tessera-page-streaming-v1/` | this README, `receipt.json`, `cluster_pages.bin`, four PNGs |

No editor or Continuum file was touched.

### 2.1 Page payload format — `TSPG` v1

A page is a **self-contained, hashed 64-byte-header payload** carrying a page-local slice of a
`PackedClusterPool`. Wire layout (all integers little-endian):

| offset | size | field | meaning |
|---:|---:|---|---|
| 0 | 4 | `magic` | `TSPG` |
| 4 | 2 | `version` | `1` |
| 6 | 2 | `header_bytes` | `64` |
| 8 | 4 | `page_id` | logical page id = page-table index |
| 12 | 4 | `cluster_count` | `QuantizedClusterHeader` records in the body |
| 16 | 4 | `vertex_word_count` | `u32` packed vertex words in the body |
| 20 | 4 | `index_word_count` | `u32` packed index words in the body |
| 24 | 4 | `payload_bytes` | total page length (header + body) — checked against the actual buffer |
| 28 | 4 | `flags` | 0 (reserved) |
| 32 | 8 | `content_hash_lo` | FNV-1a 128, low half |
| 40 | 8 | `content_hash_hi` | FNV-1a 128, high half |
| 48 | 8 | `uncompressed_vertex_bytes` | stats for compression accounting |
| 56 | 8 | `uncompressed_index_bytes` | stats |

**Body order:** `cluster_count` × 64-byte `QuantizedClusterHeader` (word offsets re-based to the
page-local arrays, first cluster at offset 0) → `vertex_word_count` × `u32` → `index_word_count`
× `u32`.

**Hash:** FNV-1a 128 (`offset 0x6c62272e07bb014262b821756295c58d`, `prime 0x1000000000000000000013b`)
over the first 32 header bytes followed by the whole body (hash fields themselves excluded).
The unit test pins a vector: `hash([], b"tessera-g3k") == 0xf593be0a52d6203353f3927c65be16dc`.
This is a content fingerprint (not a cryptographic MAC): enough to reject corrupted/mismatched
payloads, not a security boundary.

**`ParsedClusterPage::parse` fail-closed checks:** short buffer (`HeaderTooShort`), magic,
version, `header_bytes`, length derived from the counts == `payload_bytes` == actual length,
stored hash == recomputed hash, stride ∈ `1..=4`, non-zero vertex/triangle counts, and every
cluster's vertex/index word range inside the page's word arrays. Packing rejects empty pages,
duplicate cluster ids and out-of-range cluster ids; `from_pool` re-bases each copied header's
word offsets so the page does not depend on where it came from in the pool.

The "compression" is the existing quantized `PackedClusterPool` codec (`HighPrecision16B` +
global grid snap `2^-12` in this proof), **not** an extra entropy codec. Page framing adds
12 × 64 = 768 B of page headers on top of the 94,896 B packed stream.

### 2.2 Page table — `ClusterPageTable`

`ClusterPageTable::partition(&pool, clusters_per_page)` slices canonical clusters sequentially
into pages `0..N`, returning the table and the packed hashed pages. Rows record
`cluster_ids` (canonical `PackedClusterPool` indices), `payload_bytes`, the 128-bit
`content_hash`, and the uncompressed byte counts; the inverse `cluster_to_page` map answers
"which page owns this cluster". `vram_budget_for_slots(slots)` proposes a fixed-slot budget:
slot size = largest page payload, virtual size = total payload bytes.

### 2.3 Host residency manager — `HostPageResidency`

State per page: **`Unloaded` → `Requested` → `Resident` → `Evicted`** (and back to
`Requested`). `PageResidencyEntry { state, slot, load_count, evict_count, last_frame }`.

The manager owns:

* the existing `ResidentClusterPool` (hard slot budget + O(1) intrusive LRU);
* the page table and a `ClusterPageSource` (`MemoryClusterPageSource`, or
  `FileClusterPageSource` reading a real flat file with `seek`/`read_exact`);
* `slot_payloads: Vec<Option<ParsedClusterPage>>` and `slot_pages` — the actual bytes/ranges
  resident in each physical slot;
* cumulative counters: payload bytes read, payload bytes evicted, pages loaded / reloaded /
  evicted, hash checks passed.

`load_page(page_id, &mut clusters)` is the real path:

1. resident → touch, return (`already_resident`, 0 bytes read);
2. mark `Requested`, call `pool.stream_in_page(page_id)`;
3. if the LRU tail was evicted: drop that page's `slot_payloads` entry, set its state
   `Evicted`, clear its clusters' `resident_slot` to `NON_RESIDENT_SLOT`, count the bytes
   evicted;
4. `source.read_page(page_id)` → `ParsedClusterPage::parse` (hash + range checks) → verify the
   embedded `page_id`, table hash and page length;
5. copy the parsed page into the slot's byte table, set `Resident`/slot, `load_count += 1`,
   record bytes read and hash check, and write the existing
   `GpuVirtualCluster::set_resident_slot(slot)` for every canonical cluster of the page.

`service_page_faults(faults, clusters, max_pages_per_frame)` returns a
`HostPageFaultReceipt`: sorts like the legacy pool (SSE priority desc, page id asc, cluster id
asc), de-duplicates, marks `Unloaded`/`Evicted` pages `Requested`, counts already-resident
faults as free touches (they do **not** consume the frame load budget), loads up to the budget,
counts deferred requested pages, and reports bytes read/evicted + hash checks + used/budget VRAM.
`evict_page(page_id, clusters)` is an explicit eviction (uses `ResidentClusterPool::evict_page`;
pinned roots cannot be evicted). Both update the state table and the cluster slot integers.

`build_upload() -> ResidentClusterUpload` rebuilds a **`PackedClusterPool` from only the
currently resident slots** (re-basing headers onto a concatenated word array) plus
`pool_cluster_to_canonical` / `canonical_to_pool_cluster` maps.
`ResidentClusterUpload::filter_work_items` drops canonical work items whose page is not
resident and remaps the rest to upload-pool cluster ids. That is the exact object the
`HardwareCompressedVisBufRenderer` consumes.

### 2.4 One new pool primitive

`ResidentClusterPool::evict_page(page_id) -> bool`: O(1) explicit eviction of a resident,
**unpinned** page. Detaches it from the intrusive LRU, clears `page_to_slot`, frees the slot
back into `free_slots`, bumps `total_evictions`. Returns `false` for non-resident or pinned
pages. The host manager drops the payload bytes before calling it. Covered by a new unit test.

## 3. Proof flow — `examples/tessera_page_streaming.rs`

One hardware-adapter run (the proof refuses `DeviceType::Cpu`):

1. Build the deterministic 48×64 displaced UV-sphere (6,016 tris / 3,185 verts), the validated
   `ClusterDagBuilder` DAG (114 clusters, 4 LODs), then select the **complete LOD0 leaf level**
   (47 clusters) and encode it with `TesseraDagVisBufSelection::from_dag_selection_with_options`
   (`HighPrecision16B`, `GlobalGridSnap::power_of_two(-12)`), 47 work items / 18,048 indices.
2. `ClusterPageTable::partition` → 12 pages (4 clusters each, last page 3).
   `PackedClusterPage::from_pool` emits the hashed wire payloads; `FileClusterPageSource::create`
   writes them back-to-back to `cluster_pages.bin`.
3. **All-resident reference** — render the original bridge pool/work items directly through
   `HardwareCompressedVisBufRenderer` (no page round-trip). Record digests, coverage, dispatch
   and routing, and save `reference_all_resident.png`.
4. **Cold fault load** — a fresh `HostPageResidency` with 12 slots and the file source: 12
   de-duplicated `PageFaultRequest`s served in two batches (`max_pages_per_frame = 6` then
   `12`) → the first call defers 6 pages, the second loads them and touches the 6 residents.
   Rebuild the upload from slots, assert it equals the original pool header-for-header and
   word-for-word, render: all four frame buffers must equal the reference digests.
5. **Eviction visibility** — attribute every covered reference pixel to the page owning its
   work-item cluster (via `TesseraDagVisBufSelection::source_cluster_indices`). Pick the page
   with the most owned pixels (page 8), `evict_page` it, rebuild the upload (47 → 43 work
   items), render. Require a changed digest, lower coverage and ≥1 changed RGBA pixel; save
   `frame_after_evict.png`.
6. **Reload equivalence** — issue one `PageFaultRequest` for that page with
   `max_pages_per_frame = 1`; require `pages_loaded = 1`, `pages_reloaded = 1`,
   `pages_evicted = 0`, bytes read = that page's payload length, 1 hash check. Rebuild upload
   and render; require bit-identical `rgba8`, `depth_bits`, `payloads`, `work_item_indices`
   versus the reference and save `frame_after_reload.png` (must be byte-identical PNG).
7. **Tight-budget LRU** — fresh manager, 2 slots, file source; send one `PageFaultRequest` per
   page in ascending order (`max_pages_per_frame = 1`). Require 12 loads, 10 evictions
   (`page_count - slots`), 95,664 bytes read total, 12 hash checks, final resident pages
   `[10, 11]`, `used_vram_bytes = 17,088 = budget`, 10 pages `Evicted` in the state table, and
   render the partial frame (28,578 px); save `frame_tight_budget.png`.
8. Write `receipt.json` (adapter, mesh/DAG, page table/hashes, receipts, frame digests, states,
   pixel ownership histogram, verification booleans, limitations).

## 4. Measured result

Command (`CARGO_TARGET_DIR=/tmp/foreplay-tessera-streaming-target`, release):

```sh
cargo run --release -p foreplay-render --example tessera_page_streaming -- \
  --out docs/design/tessera-page-streaming-v1
```

Adapter: **Apple M5 / Metal / IntegratedGpu** (`is_hardware_accelerated_report = true`).
Defaults: 48×64 sphere, 640×360, 4 clusters/page, `--slots 2`, 2 warm-up frames.

### 4.1 Mesh / DAG / selection (from `receipt.json`)

| quantity | value |
|---|---:|
| triangles / vertices | 6,016 / 3,185 |
| DAG clusters (LOD 0..3) | 114 = [47, 24, 22, 21] |
| DAG roots / leaves / edges | 21 / 47 / 93, `validate_cluster_dag = Ok` |
| LOD0 selection work items / indices | 47 / 18,048 = 6,016 triangles |
| codec | `HighPrecision16B`, grid step `2^-12`, 47 headers, 18,460 vertex words, 4,512 index words |
| compressed vs uncompressed | 94,896 B vs 293,712 B = **3.0951×** |

### 4.2 Page table and byte store

| quantity | value |
|---|---:|
| pages / clusters per page | **12** / 4 (last page 3) |
| total page payload | **95,664 B** (= 94,896 packed + 768 page framing) |
| page payload min / max | 6,288 / **8,544 B** (average 7,972) |
| page-table total / compression | 95,664 B vs 293,712 B uncompressed = 3.0702× |
| fixed slot size | 8,544 B (= max payload) |
| file store | `cluster_pages.bin` = 95,664 B, flat concatenation, `std::fs` seek/read_exact |

Example page rows (full 12-row table incl. hashes in `receipt.json`):

| page | clusters | payload B | content hash (hex) |
|---:|---|---:|---|
| 0 | 0–3 | 8,144 | `e6c7243fef1f8f5cb94c809af56806d4` |
| 1 | 4–7 | 8,448 | `749e38b08863dffd028987ac24229272` |
| … | | | |
| 8 | 32–35 | 7,936 | `775c90f8cfc0951370508c8c766aec26` |
| 11 | 44–46 | 6,288 | `8eb8851e045a598318cd2bf91a917648` |

### 4.3 All-resident reference

47 work items, **covered 65,244 / 230,400 px = 28.318 %**. Dispatch: clear `[3600,1,1]`,
raster `[47,1,1]`, finalize `[1,1,1]`, shade `[80,45,1]`, composite 3 verts/1 instance.
Routing: `sw_clusters 47`, `sw_triangles 6,016`, `sw_pixels_written 65,247`,
`culled_triangles 4,339`, `contested 3`, `hw_clusters 0`, `hw_queue_len 0`.
VRAM: compressed geometry 94,896 B vs 293,712 B equivalent (3.0951×), uncompressed vertex
buffer 0 B.

Frame digests (FNV-1a 64 over little-endian `u32` buffers):

| buffer | digest |
|---|---|
| `rgba8` | `0x3831a5ce0dd0d78d` |
| `depth_bits` | `0x9166cd08b86778dd` |
| `payloads` | `0x0cb173e311f2466b` |
| `work_item_indices` | `0x3e06651704c47bb2` |

### 4.4 Cold fault load (file bytes → slots → rebuilt upload)

* call A: 12 faults / 12 unique / 12 requested → **6 loaded**, 49,376 B read, 6 hashes,
  **6 deferred**, resident 6, used 51,264 / 102,528 B.
* call B: 6 loaded, 6 already resident (free touches), 46,288 B read, 6 hashes, 0 deferred,
  resident 12, used 102,528 / 102,528 B.
* rebuilt upload pool: 47 headers, 18,460 vertex words, 4,512 index words — **equal to the
  original bridge `PackedClusterPool`**; frame digest **equal** to the reference; covered 65,244.

Running total after cold load: 95,664 payload bytes read, 12 hash checks, 12 pages loaded.

### 4.5 Eviction is visible (not integer-only)

Reference-pixel ownership per page: `[0,0,0,0,0,1,2088,14559,17473,2545,14242,14336]`
(sum 65,244). The chosen page is **8** (clusters 32–35, content hash `775c…ec26`), owning
**17,473 reference px = 26.78 %** of covered pixels.

| | reference | after evict page 8 |
|---|---:|---:|
| work items | 47 | 43 |
| covered pixels | 65,244 (28.318 %) | **47,771 (20.734 %)** |
| Δ covered | — | **−17,473** |
| only-reference / only-after | — | 17,473 / 0 |
| pixels with changed RGBA | — | **17,473** |
| `rgba8` digest | `0x3831a5ce0dd0d78d` | `0xc5ba80495ca50ed3` |
| `depth_bits` digest | `0x9166cd08b86778dd` | `0x4a2e25db234593ed` |
| `payloads` digest | `0x0cb173e311f2466b` | `0xe198ffab4df88844` |
| `work_item_indices` digest | `0x3e06651704c47bb2` | `0x5874ce4e7b2efb12` |

State after evict: `Evicted`, slot `None`; resident pages 11; the rebuilt upload no longer
contains page 8 (its 4 clusters) and the 4 work items disappear. `frame_after_evict.png`
visually loses a sphere quadrant (see image SHA-256 below).

### 4.6 Reload equivalence

One fault for page 8, `max_pages_per_frame = 1`: receipt has `pages_requested 1, pages_loaded
1, pages_reloaded 1, pages_evicted 0, payload_bytes_read 7,936, hash_checks_passed 1,
resident_page_count 12`, slot **8** restored, `load_count 2`, `evict_count 1`.
The frame after reload is **bit-identical** to the all-resident reference for all four
buffers (`rgba8`, `depth_bits`, `payloads`, `work_item_indices`), covered 65,244.

Cumulative manager totals after the reload (`manager_totals_after_reload` in the receipt):
payload bytes read **103,600** (= 95,664 cold + 7,936 reload), payload bytes evicted **7,936**,
pages loaded **13**, pages reloaded **1**, pages evicted **1**, hash checks passed **13**,
resident pages **12**, used **102,528 / 102,528 B**. Release host-wall-clock facts: mesh build
19.79 ms, bridge encode 0.39 ms, reference renderer build 455.77 ms, reload fault service
0.032 ms (host only; not GPU frame time).

### 4.7 Tight-budget LRU (2 slots over 12 pages)

| quantity | value |
|---|---:|
| slots / page count | 2 / 12 |
| fault calls (one page each, ascending) | 12 |
| pages loaded / **evicted** | 12 / **10** |
| payload bytes read / hash checks | **95,664** / 12 |
| used VRAM / budget | 17,088 / 17,088 B (= 2 × 8,544) |
| final resident pages | **[10, 11]** (payload 14,816 B) |
| page states after | pages 0–9 `Evicted` (load_count 1, evict_count 1, slot none); pages 10–11 `Resident` (slot 0/1, load_count 1, evict_count 0) |
| final frame | 7 work items, covered **28,578 px (12.404 %)**, Δ −36,666 |
| manager totals | read 95,664 B, evicted **80,848 B**, loaded 12, reloaded 0, evicted 10, hash checks 12 |

`frame_tight_budget.png` shows the last two pages only.

### 4.8 Images (SHA-256)

| file | sha256 |
|---|---|
| `reference_all_resident.png` | `17fda812a0e2795e518b0ffc2abccab828b2af1b4731242726d9b577fd6cf32c` |
| `frame_after_reload.png` | `17fda812a0e2795e518b0ffc2abccab828b2af1b4731242726d9b577fd6cf32c` (identical) |
| `frame_after_evict.png` | `1f68c5c28e1b17250f65760a7c12c9e29f38d5e407d6d6df32e7115ab52fe6d4` |
| `frame_tight_budget.png` | `a2230c3ba5831a96b862c9d10b403529cea82cb05143cedb2b64179286584316` |
| `cluster_pages.bin` | `c1676e43f0f7392e896f4808a717866f4b57f5fcbd19936d638e4d5315999269` |

## 5. Tests run

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-streaming-target \
  cargo test -p foreplay-render --lib nanite_cluster_pages
#   8 passed; 0 failed
CARGO_TARGET_DIR=/tmp/foreplay-tessera-streaming-target \
  cargo test -p foreplay-render --lib resident_pool_explicit_evict
#   1 passed; 0 failed
```

`nanite_cluster_pages` tests cover: the pinned FNV-1a 128 hash vector; page pack/parse round-trip
with page-local offset re-basing and CPU decode parity; magic/version/length/hash tamper
detection; duplicate/out-of-range cluster rejection; load → LRU evict → fault reload byte/state/
slot-integer accounting; fault priority/de-dup/frame-budget/Requested-state semantics; the
all-resident upload reassembling the original headers and words byte-identically; work-item
filter/remap after eviction; real file store creation/reopen/read with on-disk length; and
payload-exceeds-slot fail-closed.

The new `nanite_virtual_stream` test checks `evict_page` frees a slot for reuse and refuses to
evict a pinned root. The pre-existing `nanite_virtual_stream` tests are unaffected (the legacy
`service_page_faults` was not changed).

## 6. What this is **not** — remaining blockers

* **No GPU page-fault feedback loop.** `PageFaultRequest`s are constructed by the host proof,
  not read back from a GPU cull pass; no GPU consumer of a fault queue exists in this slice.
* **No async I/O / upload thread, no wgpu buffer ring.** Reads are synchronous host file reads
  copied into host slot tables. The proof rebuilds a fresh `HardwareCompressedVisBufRenderer` per
  upload snapshot (one full `PackedClusterPool` upload for the resident subset), rather than
  streaming pages into persistent per-slot GPU buffers. No GPU allocator/defragmentation, no GPU
  eviction, no steady-state zero-readback frame loop.
* **Selection is the complete LOD0 leaf level** (no frustum / LOD / backface cut, fixed camera) —
  the same selection model as G3i. No mixed-LOD DAG cut; the `GpuVirtualCluster::resident_slot`
  update path is exercised by unit tests rather than by the GPU visible proof.
* **Compression is the existing quantized codec**; no extra entropy codec (zstd/lz4) and no
  network/cooked-package streaming.
* **One adapter/backend** (Apple M5 Metal). All reported timings are host wall-clock around
  setup/read calls, not steady-state GPU frame time.
* **Still open Wave H / T-01 work:** main-view integration, GPU hierarchy traversal, HW raster
  queue consumer, 1M mixed-LOD draw, steady-state streaming (miss-to-visible ≤ 2 frames),
  `docs/ports/convergence/rea/` ledger claims. This slice does not close T-05 (which asks for a
  full cooked page format → GPU request → I/O → upload → evict loop with no steady-state
  readback), nor any product/live claim.
