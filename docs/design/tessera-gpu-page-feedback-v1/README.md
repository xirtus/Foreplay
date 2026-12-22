# Tessera G3q — first GPU-originated cluster page-miss feedback loop (v1)

**Date:** 2026-12-22
**Mode:** ENGINE R&D, Track X convergence (not Track H parity)
**Board item:** Wave J **G3q** `tessera-gpu-page-feedback-v1`
**Status:** first GPU-driven page-miss request loop landed. The GPU cull's selected cluster list,
the page table and the residency bitset now decide **on the GPU** which pages are missing; a new
compute kernel writes the page-id request list; the host only reads that GPU list back to verify
it and to drive the existing `HostPageResidency` loader. On a 6,016-triangle / 114-cluster DAG the
GPU top-down cull selects 40 clusters (mixed LOD `[31, 2, 0, 7]`, 5,120 tris) spanning **11 of the
15 pages**. With a slot budget equal to that working set and only 2 pages host-preloaded, the
first frame covers **44,302 / 230,400 px** and is missing **20,942** reference pixels; the GPU
request buffer lists **9 missing pages** (`[0,1,2,3,6,7,11,12,13]`). Five frames of GPU-request →
file-read → slot-fill later the GPU request list is **empty** and the frame is **bit-identical** to
the all-resident reference (`rgba8 0x3831a5ce0dd0d78d`). The host then evicts the most-visible page
(page 5, 24,619 reference px); the next GPU request list contains **exactly `[5]`**, the frame loses
24,619 px, the payload is read from disk (`17,040 B`) and the following frame is again bit-identical
to the reference.

Authoritative numbers: [`receipt.json`](receipt.json) (`receipt.sha256` hashes every artifact).
Proof: [`examples/tessera_gpu_page_feedback.rs`](../../../crates/foreplay-render/examples/tessera_gpu_page_feedback.rs).

## 1. Start state

G3k ([`tessera-page-streaming-v1`](../tessera-page-streaming-v1/README.md)) added hashed page
payloads, a page table, a file byte store and `HostPageResidency` (load / LRU evict / reload /
upload rebuild). Its faults were **host-constructed `PageFaultRequest`s**: no GPU consumer of the
page table existed, and `nanite_cluster_pages.rs` had no wgpu code at all. The closure brief for
G3q said: "Wire GPU culler/page-miss queue to host page streaming so faults come from GPU, batch
load/reload, visible next frames."

## 2. What landed

| file | change |
|---|---|
| `crates/foreplay-render/src/nanite_cluster_pages.rs` | **+** `GpuPageMissRequestPass` (wgpu compute pass + readback), WGSL `NANITE_GPU_PAGE_MISS_WGSL` / `cs_page_miss_requests`, `GpuPageMissReadback` / `GpuPageMissDispatch`, `HostPageResidency::residency_bitset()`, `HostPageResidency::fault_requests_for_pages()`, `ClusterPageError::InvalidGpuPageMissConfig`, 2 new tests (one live GPU test) |
| `crates/foreplay-render/examples/tessera_gpu_page_feedback.rs` | **new** proof example |
| `docs/design/tessera-gpu-page-feedback-v1/` | this README, `receipt.json`, `receipt.sha256`, `cluster_pages.bin`, 5 PNGs |

No other source file was changed for this slice. `nanite_cluster_gpu.rs` and
`nanite_virtual_stream.rs` are unchanged: the miss pass **reads** the hierarchy culler's existing
`visible_draws_buffer()` + `state_buffer()` and the existing loader is reused as-is.

### 2.1 GPU page-miss kernel — `cs_page_miss_requests`

New compute pipeline (workgroup size 64) with 8 bindings:

| binding | buffer | access | meaning |
|---:|---|---|---|
| 0 | `GpuPageMissUniforms` | uniform | `selected_capacity, cluster_count, page_count, max_requests` |
| 1 | `visible_draws` | read | hierarchy culler's `GpuVisibleClusterDraw[]` (32 B each = 8 `u32`; word 1 is `cluster_index`) |
| 2 | `cull_state` | read | hierarchy culler's state buffer; **word 0 is the GPU atomic selected count** |
| 3 | `cluster_to_page` | read | host page table: `cluster_index → page id` (`u32::MAX` = not paged) |
| 4 | `residency_bits` | read | one bit per page, uploaded from `HostPageResidency::residency_bitset()` |
| 5 | `miss_pages` | read/write | **output** request list (`u32` page ids) |
| 6 | `request_state` | read/write (atomic) | `[request_count, overflow, invalid_cluster_count, selected_examined]` |
| 7 | `seen_bits` | read/write (atomic) | de-duplication bitset so each missing page is appended once |

Kernel logic (`cs_page_miss_requests`, one invocation per draw slot):

1. `selected = cull_state[0]`; return if `i >= min(selected, selected_capacity)`.
2. `cluster = visible_draws[i * 8 + 1]`; range-check against `cluster_count`.
3. `page = cluster_to_page[cluster]`; skip if `>= page_count`.
4. Test `residency_bits[page >> 5] & (1 << (page & 31))`; **return if resident**.
5. `atomicOr(&seen_bits[word], mask)`; if the bit was already set return (dedup).
6. `slot = atomicAdd(&request_state[0], 1)`; `miss_pages[slot] = page` (overflow → `request_state[1]`).

**Host contract (no fake).** Each `encode` writes only: the residency bitset, the 16-byte uniform
block, zero to the 4-word request state and zero to the seen bitset. The host **never writes a
page id** into `miss_pages` — the ids come solely from the compute kernel reading the GPU cull
output and the residency bitset. The request buffer is created zeroed and only written by shader
atomics; `HostPageResidency::fault_requests_for_pages()` only converts the read-back ids into
`PageFaultRequest`s (filling the cluster id from the page table and a deterministic host priority).

### 2.2 Residency bitset + request conversion

* `HostPageResidency::residency_bitset() -> Vec<u32>`: bit `p` of word `p/32` is 1 iff page `p` is
  `Resident`; `Requested` and `Evicted` are 0. It is the host page table projected into the mask
  the GPU tests.
* `HostPageResidency::fault_requests_for_pages(&[u32]) -> Result<Vec<PageFaultRequest>, _>`:
  turns the GPU-reported page ids into requests for the existing
  `service_page_faults` (`cluster_id` = first cluster of the page, `priority_sse_fixed =
  (page_count - page_id) * 1024`). This is a deterministic host load policy, not a GPU visibility
  rank; the page id list passed in is exactly the GPU list.

## 3. Proof flow — `examples/tessera_gpu_page_feedback.rs`

Hardware adapter required (refuses `DeviceType::Cpu`). Defaults: 48×64 displaced sphere, 640×360,
8 clusters/page, 2 initial pages, 2 loads/frame, slots = working set, 1 warm-up frame.

1. Build the DAG (114 clusters, LOD `[47,24,22,21]`, 6,016 tris) and a **static identity-indexed**
   `TesseraDagVisBufSelection` over **all** DAG clusters (pool cluster id == DAG cluster id;
   `HighPrecision16B` + global grid snap `2^-12`; 43,422 indices / 242,592 B packed vs 749,256 B
   uncompressed).
2. Partition the identity pool into 15 hashed `TSPG` pages (8 clusters each; 243,552 B total, max
   18,092 B) and write `cluster_pages.bin` (real `std::fs` source).
3. Build `NaniteClusterHierarchyCullerGpu` + `NaniteCullParams` for the camera. GPU cull reads the
   topology-only upload: 40 selected clusters, 5,120 tris, mixed LOD `[31, 2, 0, 7]`, 90 nodes
   visited, overflow 0, cull flags 7. Their pages are `[0,1,2,3,4,5,6,7,11,12,13]` (**11 pages**;
   `4,8,9,10,14` are never requested).
4. Render the **all-resident reference** from the identity pool + the GPU-selected work items:
   **65,244 / 230,400 px = 28.3177 %**, 40 work items, 0 interior holes
   (`rgba8 0x3831a5ce0dd0d78d`, `depth_bits 0x9166cd08b86778dd`, `payloads 0x5638b2e67fcc3cbe`,
   `work_item_indices 0x2bdf0eef4340532d`).
5. Create `HostPageResidency` with a **slot budget = 11 = the GPU-selected working set**, and
   host-bootstrap only 2 pages (the two selected pages owning the most reference pixels: pages 5
   and 4; used 36,184 / 199,012 B). This is the only host-chosen load.
6. Build `GpuPageMissRequestPass` over the culler's `visible_draws_buffer()` / `state_buffer()`,
   the `cluster_to_page` map and 15-page universe; dispatch = 2 workgroups × 64.
7. **Loop** (frame 0..):
   * `stream.begin_frame()`, take `residency_bitset()`;
   * one encoder: `hier.encode_cull` → `miss_pass.encode(bitset)`; submit;
   * read back the GPU cull (verification) and the GPU `miss_pages` + request state;
   * assert the GPU list equals a host *verification* derivation from the cull output; assert
     `selected_examined == cull.selected_count`;
   * build the upload from resident slots, `filter_work_items(selected)`, render (fresh
     `HardwareCompressedVisBufRenderer` per snapshot), compare to the reference (digests, covered,
     missing vs reference, interior holes);
   * **after** rendering: `fault_requests_for_pages(gpu_list)` → `service_page_faults(...,
     max_loads_per_frame=2)` (synchronous file read + FNV hash + slot fill); the loaded pages are
     visible on the **next** iteration.
8. After convergence (request list empty and frame == reference) the host evicts the page owning
   the most reference pixels (**page 5, 24,619 px**) via `stream.evict_page`. The next frame's GPU
   request list must be exactly `[5]`; reload it and require the following frame to be
   bit-identical to the reference again.
9. Negative controls on the same GPU pass: all-ones residency bitset → 0 requests; all-zero bitset
   → 11 requests, exactly the selected pages. This is the proof that the list is derived from GPU
   cluster data + the residency mask (not host-supplied page ids).
10. Write `receipt.json` (adapter, mesh/DAG, page table, GPU cull summary, every frame's raw +
    sorted GPU request list, per-frame service receipt, frame digests, before/after coverage and
    holes, images).

## 4. Measured result (release build, Apple M5 / Metal / IntegratedGpu)

Command:

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-feedback-target \
  cargo run --release -p foreplay-render --example tessera_gpu_page_feedback -- \
    --out docs/design/tessera-gpu-page-feedback-v1
```

### 4.1 GPU cull / page table / initial residency

| quantity | value |
|---|---:|
| DAG clusters / LODs | 114 / 4 (`[47,24,22,21]`) |
| GPU-selected clusters / triangles | **40** / 5,120 |
| selected by LOD | `[31, 2, 0, 7]` |
| cull nodes visited / overflow | 90 / 0 |
| pages / clusters per page | 15 / 8 |
| page payload total / max | 243,552 B / 18,092 B |
| pages owning the GPU selection (working set) | **11**: `[0,1,2,3,4,5,6,7,11,12,13]` |
| slot budget | 11 slots = 199,012 B (used 36,184 B after bootstrap) |
| host-bootstrap pages | `[5, 4]` (most reference pixels) |
| miss-pass dispatch | 2 workgroups × 64, capacity 114, request buffer 60 B |

### 4.2 Frame-by-frame GPU request list → load → visible result

`missing` = reference-covered pixels uncovered in this frame (the page-hole measure).
`holes` = G3h interior-hole count (uncovered with 4 covered neighbours).

| frame | phase | GPU request list (sorted page ids) | loaded / bytes read | work items | covered | missing | holes | == reference |
|---:|---|---|---|---:|---:|---:|---:|:---:|
| 0 | initial_load | `[0,1,2,3,6,7,11,12,13]` | 2 / 32,336 | 13 | 44,302 | 20,942 | 0 | no |
| 1 | initial_load | `[2,3,6,7,11,12,13]` | 2 / 32,336 | 20 | 44,302 | 20,942 | 0 | no |
| 2 | initial_load | `[6,7,11,12,13]` | 2 / 34,784 | 31 | 59,982 | 5,262 | 5 | no |
| 3 | initial_load | `[11,12,13]` | 2 / 35,132 | 33 | 59,982 | 5,262 | 5 | no |
| 4 | initial_load | `[13]` | 1 / 17,904 | 38 | 61,285 | 3,959 | 0 | no |
| 5 | initial_load | `[]` | 0 / 0 | 40 | **65,244** | **0** | **0** | **yes** |
| — | host evicts page 5 (24,619 ref px) | | | | | | | |
| 6 | reload_after_evict | `[5]` | 1 / 17,040 (reloaded) | 34 | 40,625 | 24,619 | 0 | no |
| 7 | reload_after_evict | `[]` | 0 / 0 | 40 | **65,244** | **0** | **0** | **yes** |

* Frames 0–5: 25 GPU-requested page ids (with repeats across frames as loads were deferred),
  9 pages loaded, **152,492 B** read, 0 LRU evictions; convergence at frame 5 (6 frames).
* Frame hashes: frame 0 `rgba8 0x0fda1733a816d25f` / `depth_bits 0xd609337b59998260`; frame 5 =
  frame 7 = reference `rgba8 0x3831a5ce0dd0d78d` / `depth_bits 0x9166cd08b86778dd` /
  `payloads 0x5638b2e67fcc3cbe` / `work_item_indices 0x2bdf0eef4340532d`.
* Frame 6 request list is exactly `[5]`, its service receipt: pages_loaded 1, pages_reloaded 1,
  payload_bytes_read 17,040, hash_checks_passed 1, resident 11, used 199,012 / 199,012 B.
* Frame 7 list empty, 40 work items, bit-identical reference frame.
* Final cumulative manager totals: bytes read **202,428**, bytes evicted 17,040, pages loaded
  **12**, reloaded **1**, evicted **1**, hash checks **12**, resident pages 11.

### 4.3 GPU-origin evidence (per frame)

* `gpu_request_count` == `len(sorted pages)`; `gpu_request_overflow = 0`;
  `gpu_request_invalid_clusters = 0`; `gpu_request_selected_examined = 40` every frame.
* `gpu_miss_matches_host_derivation = true` every frame (host *verification* of
  `cull.selected × cluster_to_page × residency_bitset`, never used to produce the request).
* Raw GPU atomic order is recorded per frame (`gpu_request_raw_list`) alongside the sorted list;
  the list digest `gpu_request_list_digest` is FNV-1a 64 over the sorted page ids
  (frame 0 `0x964df58115e1545e`, frame 5/7 = empty-list basis `0xcbf29ce484222325`).
* Negative controls: all-resident bitset → **0** GPU requests; all-zero bitset → **11** requests
  matching the selected pages exactly.

### 4.4 Images (SHA-256)

| file | sha256 |
|---|---|
| `reference_all_resident.png` | `17fda812a0e2795e518b0ffc2abccab828b2af1b4731242726d9b577fd6cf32c` |
| `frame_converged.png` | `17fda812a0e2795e518b0ffc2abccab828b2af1b4731242726d9b577fd6cf32c` (identical) |
| `frame_after_reload.png` | `17fda812a0e2795e518b0ffc2abccab828b2af1b4731242726d9b577fd6cf32c` (identical) |
| `frame_initial_subset.png` | `6f97313c5ee095c1277c10c072b0885e8c660518ad9156440807705fc1cd9eca` |
| `frame_after_evict.png` | `a12ee5715467170ebd9ad1bec100d345511de0580716651af2f2f7ca17500c57` |
| `cluster_pages.bin` | `07eac3f575a25175030bbae6c81a73d861e59f1a6f0c7a3c2a570da176836e7c` |
| `receipt.json` | `52e07ec43fc04aac2503acdbb27faee34279eb02b872d0677ba462a605204b63` |

## 5. Tests run

```sh
CARGO_TARGET_DIR=/tmp/foreplay-tessera-feedback-target \
  cargo test -p foreplay-render --lib nanite_cluster_pages
#   10 passed; 0 failed
CARGO_TARGET_DIR=/tmp/foreplay-tessera-feedback-target \
  cargo check -p foreplay-render --example tessera_gpu_page_feedback
#   OK
```

New tests:

* `gpu_page_miss_requests_follow_cull_selection_and_residency_bitset` — live wgpu test: selected
  draws buffer (`GpuVisibleClusterDraw` records, duplicate cluster), cull state word 0 = 3,
  cluster→page map 5→1, 9→2, 3→0, page_count 4. Residency bits `0b0011` → request `[2]` exactly
  once (duplicate selected record deduplicated), `selected_examined=3`; bits `0b0000` →
  `[1,2]`; bits `0b1111` → 0 requests; after writing cull state word 0 = 1 → only the first
  record examined, request `[1]`. Also checks the wgpu validation error scope is empty.
* `residency_bitset_tracks_page_state_transitions` — bitset 0 → load page 0 → `0b01` → load page 1
  → `0b11` → evict page 1 → `0b01`.

The 8 G3k page tests still pass unchanged.

## 6. What this is **not** — remaining blockers

* **GPU page-miss kernel is a standalone pass added in `nanite_cluster_pages.rs`**, reading the
  hierarchy culler's output buffers. The hierarchy culler itself is unchanged: it still culls all
  DAG nodes regardless of page residency (no residency-filtered LOD fallback / virtual DAG inside
  the cull). The residency bitset is consulted only by the miss pass.
* **The host still drives I/O synchronously**: it reads the GPU request buffer, sorts page ids,
  calls `HostPageResidency::service_page_faults`, which reads a local flat file into host slot
  tables. No async I/O worker, no persistent per-slot wgpu buffer ring, no upload thread; each
  frame builds a fresh `HardwareCompressedVisBufRenderer` over the rebuilt resident upload.
* **No GPU-side eviction / allocator / defragmentation.** Eviction is a host action (explicit
  `evict_page` here; the LRU path inside `HostPageResidency` for a smaller `--slots`).
* **Request order is GPU atomic order** (recorded raw; host sorts for determinism). Priority is a
  host policy (lower page id first), not a GPU visibility rank. No per-page miss count priority
  yet.
* **One static camera / one instance** (the GPU re-runs the same cull every frame; no camera sweep,
  no mixed-LOD sweep, no Hi-Z occlusion, no timing claim).
* **Slot budget defaults to the working set** (11 slots for 11 selected pages; 4 pages of the DAG
  are never touched) so the loop converges without thrash. A smaller `--slots` may keep evicting
  and faulting; that case is not proven here.
* **One backend/adapter** (Apple M5 Metal). All timings in the receipt are host wall-clock around
  build/readback, not steady-state GPU frame time.
* Still open: production/main-view integration, persistent GPU page slots, GPU-selected residency
  filtering inside the cull (virtual DAG), async upload, T-05 (full cooked page → GPU request →
  I/O → upload → evict steady-state loop with no readback).
