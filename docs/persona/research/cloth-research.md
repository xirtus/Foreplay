# Cloth and garment gap: research and ranked plan

**Snapshot:** 2026-12-20 22:07 CST, round-9 tree (`git rev-parse HEAD` is `91bbef3eb280`; the working tree was already dirty).
**Owner:** cloth-research (delegated). **Status:** research plan plus the G0/G1 implementation receipts (§10–§12). The implementation rounds added source, tests and artifacts; the receipts record what changed and what did not.
**Companion data:** [cloth-research-probes.json](cloth-research-probes.json) — the numbers from the passive probes run for this report, with input hashes.

**Implementation status:** G0 `garment_contact` is implemented and validated — see §10. G1 `garment_fit` (the offline rest-space fit solver) is implemented and gated — see §11. Round 12 baked the G1 field into a derivative top GLB and replayed it through the existing Player capture path — §12. Round 13 added the first offline substepped XPBD sewn-topology cloth slice (`garment_sim`) with a partial gate — §13. Round 14 closed the 16 failing frames: the full **121/121** gate now passes (§14). Round 15 wires an **opt-in Player precomputed cloth playback** path and re-passes the full gate on the Player-captured playback — §15. Round 16 makes full **gravity-on** pass the 121-frame gate with a 16-substep damping/friction profile (§16). Round 17 authors an independent synthetic shoulder clip: the static G1 gate still passes 121/121; gravity-on cloth does not (45/121 fail) — §17. Round 18 tried bounded safe-step/damping/friction tuning for that failure and did not find a full pass; boundary recorded — §18. Round 19 tested self-collision (no signal: area compression, not self-fold) and an optional triangle-area projection: synthetic fails 45→37 but it still fails and breaks the original gravity-on gate — §19. Round 20 tried lower/adaptive area stiffness: 0.5 still fails 41/121, band guards do nothing, and 1.0 breaks the original gate — no candidate — §20. Round 21 implemented optional two-sided edge strain limiting: synthetic fails 45→33 but flips/over-expansion remain; no candidate — §21. Round 22 tried strain iterations plus light area-stiffness cap: full synthetic 35 fail/35 flips, no pass — §22. “G1” in these status lines is the slice label; approach G1 in §5.4 is the unrelated GPU-XPBD approach.

This document is a plan, not a claim that the work is done. Anything marked **proposed** has not been implemented or measured. Anything marked **run** is reproduced in the companion JSON.

---

## 0. Answer first

The validated whole-surface fit is a good, narrow result: one top derivative, nine poses, 121 sampled frames, zero overlap pairs, +0.250 mm worst signed clearance, source bytes unchanged, one relocated Player tick-through. The gap to generic cloth is not "a solver". It is the absence of (a) a shared measurement/acceptance kernel, (b) any evidence outside that one derivative and its pose window, (c) any pose-space contact repair, and (d) any live cloth path connected to the authored garment data. These are separate problems and should not be solved in one step.

**Top three ideas (ranked by expected value per unit effort):**

1. **Q1 — Generalise the rest-space fit, in Rust, with a held-out gate.** The accepted field is already the cheapest working mechanism (runtime cost 0: it is baked into `POSITION`/`NORMAL`). What is missing is an in-repo solver plus a **held-out** test, not a new solver family. Add smoothness + area/strain regularisation and fit against the head and body together. This is the only approach with existing passing evidence for the actual shipped asset.
2. **Q3 — Posed-space contact repair (quasi-static, no dynamics).** Skin the garment as today, then project contact violations outward through the *posed* garment mesh, diffuse the corrections with Laplacian/ARAP iterations, strain-limit, re-check. No time stepping, no rest-fit assumption. This attacks the "other poses" gap directly and can be baked as pose-space correctives if runtime cost is an issue. It reuses the existing body BVH and the existing draw path.
3. **S1 + S2 — Sewn-topology XPBD cloth with true triangle-mesh contact.** The local Chaos data already contains the thing a sewing solver needs: 7 pattern panels, a 2D→3D weld lookup (930 shared 3D vertices on the top), and a render→sim vertex map that this report verified is exact to float32 rounding. The existing `GarmentDrapeSolver` has XPBD distance constraints and graph colouring but **only capsule collision**. Add body triangle-mesh contact, bending, friction and substepped (`small steps`) integration. This is the route to live cloth, garment retargeting and layered garments.

**Recommended next step (one slice, no Player behaviour change):** implement **G0 `garment_contact`** (shared signed contact + triangle-overlap measurement kernel and receipt struct in `foreplay-persona`, MPL-2.0) and then **G1 `garment_fit`** (a Rust offline rest-space field solver that reproduces the existing top fit and is gated on poses/clips it was *not* fitted to). Only if G1's held-out gate passes should Q3 / S1 be built on top. Section 8 has the concrete brief and the numeric gates.

**Do not start with:** a full XPBD rewrite, IPC, a GPU port, or a learned model. There is no local held-out cloth ground truth yet, and the existing rest-fit result would lose its evidence advantage. The two heuristic push-out attempts already failed in-repo (§2.6); do not re-run them without a strain constraint and a triangle-level measure.

---

## 1. The gap, decomposed

The lead's gap statement: accurate authored Creator-fitted clothes; one top derivative passes 121 samples × nine poses with zero head/body overlap and +0.25 mm signed clearance; other poses, live cloth, top material bake, independent UV and generic garment contact remain. The status and gap docs say the same at a higher level
([super-persona-status.md](../super-persona-status.md), [super-persona-gap-audit.md](../super-persona-gap-audit.md)).

| Stream | Verified today | What is missing | First useful gate |
| --- | --- | --- | --- |
| **W0 measurement** | A Blender verifier (`scripts/verify_persona_wardrobe_clearance.py`) and ad-hoc Rust contact helpers inside `body_controls_tests.rs`; numbers recorded in `port_mounts/persona-tina-whole-skin-fit/`. | One shared, deterministic Rust kernel that emits the same receipt for every new approach: signed distance samples, edge crossings, **triangle-overlap pairs**, orientation and area ratios. | Reproduce the recorded baseline numbers from the Rust kernel on the stored fixtures, byte-for-byte on its own receipt shape. |
| **W1 rest-fit generalisation** | One top derivative (`vivi_tt101`), 121 frames at 120 Hz, zero overlap pairs, +0.250 mm worst signed over nine poses / 31,808 samples each; source head/body/shorts/weights/UVs/clips/groom unchanged. | Other pose sets and clips; the shorts as a candidate; area/strain and temporal bounds; fit provenance and held-out protocol; a Rust solver. | Held-out gate: 0 overlap pairs, signed min ≥ +0.20 mm, no flips, area-ratio bounds, on poses/clips not used to fit. |
| **W2 posed-space repair** | Nothing beyond the rest-space field. | Any correction that reacts to the posed garment; localisation; temporal continuity; optional baked pose-space correctives. | On the stored 121 frame captures: 0 overlap pairs after repair, min signed ≥ +0.20 mm, correction localised and continuous frame-to-frame. |
| **W3 live cloth** | `GarmentDrapeSolver` (2D panels, seams, XPBD distance/bend, capsules, graph-coloured schedule, quantized `i16` bake cache). `PersonaClothRig` wrapper in physics. Not connected to authored garments. Secondary-motion two-way contact **experiment** only. | Triangle-mesh contact, friction, bending that matches a fabric, substepping, layer/self collision, authored-garment wiring, a render-surface clearance gate. | On the tt101 sim topology: p99 penetration < 0.5 mm, mean edge stretch error < 1 %, seams closed, no inversion, stable at 120 Hz, measured cost. |
| **W4 generic garment contact / layers** | Prepared-field transfer for all skin-sharing attachments: 0 inside, 0 edge crossings at neutral / `BuildMuscleMass=1.0` / `ProportionHeight=+5 cm`; skin-weight fallback still 4 crossings at +5 cm. | A contact-solving fallback for non-prepared paths, per-garment thickness/offset, garment-vs-garment; non-canonical bases. | Every attachment path and a +5 cm state: 0 triangle overlap pairs (not just vertices/edges); layers stay separated. |
| **W5 material bake / independent UV** | Top has three authored UV sets; source material graph blends cotton/knit/fishnet/seam; UE's glTF bake warned **100 % overlap** on its chosen UV2; an independent non-overlapping bake UV is still needed. | New non-overlapping charts, a bake done against them, a channel the runtime actually reads. Player's GLB reader currently reads only `TEXCOORD_0` (`crates/foreplay-assets/src/glb.rs:592`). | New chart overlap ratio 0; bake colour/detail consistency; source UVs and material slot bytes unchanged; renderer consumes the baked layer. |

The rest of this document is about W0–W4. W5 is summarised in §7 because it is part of the stated gap but not a cloth-solver approach.

---

## 2. Local evidence ledger

### 2.1 Shipped geometry and data

| Item | Value | Source |
| --- | --- | --- |
| `vivi_tt101` top derivative | 5,184 vertices, 6,656 triangles, **3 UV sets**, 32 weighted joints, max 8 influences, bind error ≤ 0.001674 mm | [authored-wardrobe-import.md](../authored-wardrobe-import.md) |
| `OA_ARCJ_SHORTS` (Black Denim) | 6,032 vertices, 10,648 triangles, 1 UV set, 20 weighted joints, max 8, bind error ≤ 0.000432 mm | same |
| Skin | 342-joint body skin shared by both garments; 19,455-vertex / 36,874-triangle canonical MHR starter body | [player-body-controls.md](../player-body-controls.md) |
| MHR starter / shorts | `MHR Full Body Starter.glb` body digests pinned; Studio Shorts adds 3 primitives (4,578 verts total) sharing the skin | [player-body-controls.md](../player-body-controls.md) |
| Shorts motion study | 121 poses per clip (all frames + half frames): minimum sampled shorts clearance 2.567 mm (Planted squat), 4.926 mm (Right reach) | [mhr-motion-studies.md](../mhr-motion-studies.md) |

### 2.2 The accepted whole-surface top fit

| Measure | Original Creator fit | Whole-surface fit |
| --- | ---: | ---: |
| Head+body overlap pairs per frame, 121 samples at 120 Hz | 852–856 | **0** |
| Worst signed sample over nine poses, 31,808 samples per pose | −1.77 mm | **+0.250 mm** |
| Triangle orientation | — | retained; min normal dot 0.969 |
| Area ratio | — | 0.811–1.312 |

Only top `POSITION` and `NORMAL` accessors changed (binary outside those accessors identical). Source face, body, shorts, weights, three UV sets, materials, clip, both groom payloads unchanged; a relocated Player copy ran 121 ticks. The fit is a smooth **rest-space field**, fitted on the rest pose and mid-clip with a second pass that includes both skin meshes. The source says the field was fitted at rest and mid-clip and presents the nine-pose signed table as verification; the exact fit/validation split is not recorded there (see §9). Do not yet claim any of the nine poses as strictly held out.

- [tina-upper-strap-fit.md](../tina-upper-strap-fit.md) §“Whole-surface contact fit”
- `port_mounts/persona-tina-whole-skin-fit/Native Verification.json` (`minimum_sampled_clearance_mm` 0.25036; `candidate_pairs_per_frame_range` [0,0])
- `port_mounts/persona-tina-whole-skin-fit/Winner.json`: radius 0.026 m, goal 0.7 mm, ridge 0.09, iteration 0, `max_step_offset_mm` 0.5517, prior crossings `[14,5,0,14]` → 0
- `port_mounts/persona-tina-whole-skin-fit/winner.npy` — 5,184 × 3 float64, metres (per-vertex offsets).

**Probe 3 (run, companion JSON):** the accepted offset field is not a strap patch. Its norm statistics are max 21.976 mm, mean 2.027 mm, median 1.451 mm, p90 3.453 mm, p95 4.575 mm, p99 18.240 mm; 4,595 vertices (88.6 %) move > 0.5 mm, 3,707 > 1 mm, 225 > 5 mm, 112 > 10 mm. The mean direction is +Y (0.677 mm), consistent with a mostly vertical whole-surface re-seat; the largest corrections are local. **Any new fit must report this distribution** — a fit that moves everything or only a handful is a different solution and should be visible in the receipt.

### 2.3 The prepared-field attachment path and its residuals

| State (real Studio Shorts GLB) | inside | below −0.5 mm | min clearance | median | garment-edge crossings | max move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| neutral | 0 | 0 | 4.926 mm | 6.975 mm | 0 | 0 mm |
| `BuildMuscleMass=1.0` | 0 | 0 | 5.223 mm | 7.403 mm | 0 | 16.311 mm |
| `ProportionHeight=+5 cm` | 0 | 0 | 4.731 mm | 6.978 mm | 0 | 29.635 mm |

- The "prepared field" is `evaluate_body_controls_with_attachment` — the same analytic body-control field applied to attachment rest vertices (`crates/foreplay-persona/src/body_controls.rs:1862`), not a collision solver. It is per-vertex and stateless, so batching equals evaluating separately.
- The exported skin-weight weighted-anchor fallback at +5 cm: inside 0, min clearance 4.207 mm, **4 edge crossings**, max move 29.643 mm.
- Two weight-aware candidates were already rejected by measurement: per-joint least-squares affine transfer gave **11 inside** vertices at +5 cm (min −4.003 mm); a local moving-least-squares affine over skin-compatible anchors was no better (best min 3.208 mm with 4 crossings; regularised variants fell to 0.303 mm).
- **No** seam/contact/cloth solver is in this path; the contact numbers are sampled vertex/edge measurements, not a continuous collision proof.
- [player-body-controls.md](../player-body-controls.md), §“Prepared-field attachments” and §“Contact measurement”.

### 2.4 What the authored Chaos cloth data actually contains

From [mhpkg-cloth-cpp-findings.md](../mhpkg-cloth-cpp-findings.md) (saved array dump, not a simulation):

| Cloth asset | render V / T | sim patterns | sim 2D V | sim 3D V | sim faces | sim data |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `CA_tt101` LOD0 | 5,184 / 6,656 | 7 | 4,518 | 3,474 | 6,656 | yes |
| `CA_ARCJ_SHORTS` LOD0 | 6,032 / 10,648 | 10 | 5,784 | 5,459 | 10,648 | yes |
| `CA_Casual_M_Outfit` LOD0–3 | 23,324/43,638 … | 4 per LOD | 0 | 0 | 0 | **no sim data** |

- `fabric_index == -1` for every sim pattern (no material parameters were stored).
- Sim 3D positions coincide with a subset of render positions (documented max nearest 1.19e-7 m shorts / 2.38e-7 m top); selecting `sim_positions_3d` does not change placement.
- Render influence maxima up to 12 (6 collections); top has 3 UV channels, shorts 1.
- The data dump does **not** include seam/fabric/weights/selection/morph arrays; those were not read. No simulation was run.

**Probe 1 (run, companion JSON): the stored sim topology is already a sewing topology.**

| Quantity | `CA_tt101` | `CA_ARCJ_SHORTS` |
| --- | ---: | ---: |
| sim faces | 6,656 | 10,648 |
| unique 3D edges (= stretch candidates) | 10,132 | 16,112 |
| interior 3D edges (= bend candidates) | 9,836 | 15,800 |
| boundary edges (3D) | 296 | 296 |
| non-manifold 3D edges | **0** | **16** |
| 2D→3D lookup collisions: 3D verts with 2+ 2D preimages | 930 | 291 |
| extra 2D vertices welded to those (seam pairs) | 1,044 | 325 |
| multiplicity histogram (1/2/3/4) | 2544 / 831 / 84 / 15 | 5168 / 268 / 12 / 11 |
| 2D boundary vertices that are seam vertices | 1,974 / 2,541 (77.7 %) | 598 / 890 (67.2 %) |
| median 3D edge length | 0.885 cm | 0.819 cm |
| stretch+bend constraint estimate | 19,968 | 31,912 |
| seam pairs whose 2D positions coincide (< 1e-3 cm) | 1,045 / 1,173 (89 %) | 34 / 370 (9 %) |

Implications: the `sim_vertex_3d_lookup` array is a ready-made weld/seam map (the top's seam layout is overlaid in 2D; the shorts' is not, so the lookup is the only usable source). The shorts have 16 non-manifold 3D edges that must be skipped or repaired before constraints/contact. At Vellum-like density the top is ~20k constraints and ~0.9 cm median edge length — a plausible CPU solve, not a grid/subdivision problem.

**Probe 2 (run, companion JSON): render↔sim correspondence is exact.** Every one of the 5,184 top render vertices is within **1.53e-7 m** of a sim 3D vertex; all 3,474 sim vertices are hit; 1,710 render vertices share a sim vertex (the UV/material splits). Shorts: 6,032 render → 5,459 distinct sim targets, max 7.70e-8 m, 573 shared. A position-keyed map is therefore sufficient to drive a simulation of the sim topology and write the result back to every render vertex. No extra parameterisation is needed.

### 2.5 Existing Rust surface (reuse, do not duplicate)

| Path | What it already does | What it does **not** do |
| --- | --- | --- |
| `crates/foreplay-persona/src/garment_cloth.rs` | `PatternPanel2D`, `SeamEdge`, `GarmentDrapeSolver` (XPBD distance stretch/seam/bend, per-particle margin, capsule projection), `GraphColorSchedule`, `cut_along_edge_path`, `GarmentLayerOrder`, `BakeCache`, `ParametricPatternGrader` (measurement→capsule grading) | collision is **capsules only** (`project_capsules`); no triangle-mesh contact, no friction, no self-collision, no substepped convergence; not wired to the authored top/shorts; `from_patterns` starts panels at ±0.15 m Z offsets, i.e. a *new* drape, not the authored rest shape |
| `crates/foreplay-physics/src/trimesh_convex.rs` | `TriMeshCollider3D::ray_cast`, `collide_sphere`, `closest_point_on_triangle`; AABB/SAH BVH | no signed query, no triangle-triangle overlap, no nearest-feature caching |
| `crates/foreplay-physics/src/persona_cloth.rs` | `PersonaClothRig`: solver + capsules + bake cache, `step_fixed` | same capsule-only collision; no Player wiring |
| `crates/foreplay-persona/src/secondary_motion/contact/cloth_experiment.rs` | two-way 4-vertex cage ↔ 4-vertex garment XPBD contact experiment; p50 1.92 µs for the synthetic patch; 600-step stability | test-only; not persistent, no manifold, not a cloth solver |
| `crates/foreplay-persona/src/body_controls.rs:1862` | `evaluate_body_controls_with_attachment`: analytic rest-space field for attachments | not contact-aware; cannot respond to a posed garment |
| `crates/foreplay-player/src/portable_persona/glb.rs` | `stage_with_quality` calls the prepared field before morphs/transforms/skinning; changes `deformed`; re-derives normals | a **one-time rest evaluation per load**; no per-frame body-control animation/hot update |
| `crates/foreplay-player/src/portable_persona/body_controls_tests.rs` | ray-parity `inside`, `collide_sphere` clearance, garment-edge crossing count at the +5 cm state | not shared with the persona crate; no triangle-overlap count; no shared receipt type |
| `scripts/verify_persona_wardrobe_clearance.py` | Blender verifier: welded neck classifier (92 pairs, max gap 1.446 µm), 3 non-axis-aligned parity rays, per-sample signed clearance, overlap pairs | Python/Blender tool; needs extracted frame archive; not callable from Rust tests |
| `crates/foreplay-assets/src/glb.rs:592` | `reader.read_tex_coords(0)` | the GLB reader reads only `TEXCOORD_0`; this matters for W5 |

Responsibility boundary: `foreplay-persona` already depends on `foreplay-core`; `foreplay-physics` depends on `foreplay-persona` (via `persona_cloth.rs`). Do **not** add a persona→physics dependency for the BVH. Either put the small shared kernel in `foreplay-core` (MPL-2.0) or give `foreplay-persona` its own small AABB BVH; moving generic tri-mesh primitives into core is a separate cleanup.

### 2.6 Negative local evidence (do not repeat without a new ingredient)

The two heuristic seating passes in [mhpkg-visual-board.md](../mhpkg-visual-board.md) are prior art for “just push vertices out” and they failed:

- **v1 vertex push-out only.** 11,216 raw vertices pushed to 3.5 mm; all submitted vertices clear, but **228 of 17,304 cloth triangle centroids** still inside and 924 below 3 mm (min −50.65 mm). Max displacement 81.47 mm; mean 27.63 mm among moved vertices. Vertex-only criteria overstate success.
- **v2a triangle translation.** Averaged centroid/edge deltas, re-pushed for up to 20 passes: centroids reached 0 but the cloth **exploded** — max displacement **429.83 mm**, mean 29.44 mm, spikes at armpits/waist. Rejected.
- **v2b uniform 4-way midpoint subdivision + push.** Kept as best effort, not a solution: after three levels **573,092 vertices / 1,107,456 triangles** (4× per level), 531 centroid samples still inside, 3,348 below 3 mm, 1,218 edge samples inside. Residual falls slowly while geometry grows 4× per level. “Some triangle spans appear to bridge narrow body concavities where no amount of refining a same-topology triangle loop avoids the failed chord.”
- The accepted whole-surface fit is *not* this heuristic: it is a smooth rest-space field, it keeps the topology, and it passes triangle-level pair/edge checks. Any future push-based pass needs (a) triangle overlap measurement, (b) a strain/edge-length constraint, (c) a locality cap.
- The prepared-field + weighted-anchor failures (§2.3) also bound what pure per-vertex rest-space transfer can do.

---

## 3. Design constraints that follow from the evidence

1. **Runtime cost of the accepted path is zero** because the fit is data (positions/normals in a GLB). Any mechanism that adds per-frame cost must beat that on quality or enable something static data cannot (live cloth, arbitrary clips).
2. **Rest-space offsets must transfer through the existing skinning exactly like position deltas.** The whole pipeline already proves this: positions changed, weights/UVs/indices unchanged, skinning and clips compose. Any new rest-space field should be written the same way.
3. **Measure triangles, not only vertices.** The accepted gate already samples 31,808 points per pose (vertices, edge midpoints, centroids — see `Nine Frame Signed Clearance.json`); v1/v2 show a vertex-only criterion is insufficient. The next kernel should also count triangle pairs.
4. **The head and body must be treated as one welded skin surface for sign.** The audit welds 92 neck-boundary vertex pairs with a 1.446 µm max gap. An open-mesh parity classifier is not a valid signed oracle.
5. **No self-collision or layer separation exists anywhere yet.** `GarmentLayerOrder` is draw-order/stencil metadata, not collision. Layered cloth needs thickness and a self-collision story (S8).
6. **Units/scale are cm in the Chaos dump and m in Player.** All conversions must state their basis (the probe converted ×0.01). The sim `render_positions` and `sim_positions_3d` coincide because both are in the same cm source space.
7. **Fabric parameters are absent** (`fabric_index == -1`). Any dynamic approach needs authored or inferred material constants and must report them per garment rather than pretending they are source data.
8. **Licensing boundary:** runtime crates are MPL-2.0 and must not take GPL or restricted code. Study-only: Blender code (GPL), Houdini/Marvelous docs and assets, UE Chaos Cloth source (UE licence), NvCloth/FleX (NVIDIA source licences). Usable references: MIT (`PositionBasedDynamics`, `ipc-toolkit`, `ClothDD`, `xatlas`, `GarmentCode`), Apache-2.0 (`Codim-IPC`, `Warp`, `three-drape`), subject to notices. Prefer clean-room reimplementation.

---

## 4. Quick probes run for this report (all in the companion JSON)

| Probe | What it did | Result that changes the plan |
| --- | --- | --- |
| **P1 sim topology / sewing** | Parsed the 126-block `persona-mc-tina-cloth-cpp-data.bin` via the manifest; canonical edge counts, boundary/non-manifold, lookup multiplicity, seam-pair 2D distance, constraint count estimate. | The 2D→3D lookup **is** a weld map (930 shared 3D verts, 1,044 extra 2D verts on top; 1,045/1,173 seam pairs co-located in 2D). Shorts seam layout is not co-located and has 16 non-manifold 3D edges. Top: 19,968 stretch+bend candidates, ~0.88 cm edges. |
| **P2 render↔sim map** | Brute-force nearest neighbour for all render vertices against sim 3D vertices. | Exact mapping within 1.53e-7 m (top) / 7.70e-8 m (shorts); all sim vertices used; UV splits share sim vertices (1,710 top / 573 shorts). |
| **P3 accepted offset field** | Norm statistics of `winner.npy` (5,184×3 float64). | Dense global field: 88.6 % of verts > 0.5 mm; p95 4.57 mm, p99 18.24 mm, max 21.98 mm. Report this distribution for every new fit. |
| (recomputed, not new) | Re-read `Native Verification.json` against `tina-upper-strap-fit.md`. | The 121-sample zero-overlap and 9-pose +0.250 mm numbers agree; the fit/validation split is not recorded. |

Not run for this report (proposed in §5): any new simulation, any held-out fit, any GPU measurement, any triangle-level Rust kernel. There is no Houdini/Blender cloth bake and no `.hip`/`.hiplc` in the tree (consistent with [secondary-motion-research.md](../secondary-motion-research.md)).

---

## 5. Approach catalogue

Each card has: **sources · data · outline · maturity/licence · compute/GPU · Rust fit · quick probe (go/no-go)**. “Probe” is **proposed** unless it says “run”. No approach below has been implemented for this report.

### 5.1 Quasi-static geometry (no time stepping)

#### Q1 — Validated rest-space smooth offset field (baseline, extend it)

- **Sources:** local [whole-surface fit](../tina-upper-strap-fit.md); [Pose Space Deformation (Lewis et al. 2000)](https://history.siggraph.org/learning/pose-space-deformation-a-unified-approach-to-shape-interpolation-and-skeleton-driven-deformation-by-lewis-cordner-and-fong/); [ARAP (Sorkine & Alexa 2007)](https://igl.ethz.ch/projects/ARAP/arap_web.pdf); [DrapeNet (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/De_Luigi_DrapeNet_Garment_Generation_and_Self-Supervised_Draping_CVPR_2023_paper.html) as a learned alternative, not as this baseline.
- **Data:** rest vertices/triangles of the garment; the welded head+body triangle surface; per-pose per-vertex skinning (from the GLB skin/clip); the stored 31,808-sample audit sets; `winner.npy` initial field; existing per-frame captures.
- **Outline:** solve for per-vertex offsets Δ_i in rest space. Sample contact on vertices, edge midpoints and centroids. For pose p, x_{p,i} = W_{p,i}(x_i + Δ_i) (LBS is linear in rest position). Minimise Σ hinge(violating signed distance)² over all sampled points/poses + λ_smooth‖LΔ‖² + λ_ridge‖Δ‖². Fix pinned/anchor vertices if authored. Write Δ into the `POSITION` accessor, re-derive `NORMAL` and bounds exactly as the accepted pipeline did.
- **Maturity / licence:** local, validated only on one top and nine poses. Implementation clean-room, MPL-2.0; no external code needed.
- **Compute / GPU:** offline only; no runtime cost. Fit is tiny compared with a frame (15,552 unknowns). GPU not needed; closest-point queries are the cost.
- **Rust fit:** high. A new offline `garment_fit` module/example in `foreplay-persona`; no renderer change. Requires a BVH and skinning-matrix access (both exist in some form; see §2.5).
- **Quick probe → gate:** **run**-proved baseline exists. Next (probe): fit on the two used poses only (rest, mid-clip); validate on (a) all 121 frames, (b) the nine signed poses, (c) one clip not used in the fit (e.g. Right reach / Planted squat after capturing the top with those clips). Go if: zero triangle overlap pairs at every sample; worst signed sample ≥ +0.20 mm; no flipped triangle; area ratio in [0.80, 1.35]; max offset ≤ 30 mm. Otherwise do not claim generalisation. Report the offset quantiles (P3 shape) to expose a global solution.

#### Q2 — Pose-space correctives (PSD) / pose-conditioned offset basis

- **Sources:** [Lewis et al. 2000 PSD](https://history.siggraph.org/learning/pose-space-deformation-a-unified-approach-to-shape-interpolation-and-skeleton-driven-deformation-by-lewis-cordner-and-fong/); [Blender shape keys / drivers manual](https://docs.blender.org/manual/en/latest/animation/shape_keys/index.html) (workflow precedent only).
- **Data:** per-pose residuals relative to the current fit (from the audit); joint rotations/translations; the 342-joint skin; pose feature vectors. Currently only the stored nine poses and one clip, so this is data-starved.
- **Outline:** residual field δ_i(p) = Σ_k w_k(p) d_{i,k} where w_k are RBF/kNN weights in pose space; or a compact linear map from pose features to vertex offsets. At runtime blend with LBS; at offline time fit on residual data. Freeze/anchor outside the garment; clamp magnitude.
- **Maturity / licence:** standard technique since 2000; no licence issue (own implementation).
- **Compute / GPU:** few extra blends per vertex per frame, trivial; GPU-neutral.
- **Rust fit:** high (a solver-free runtime blend). Data collection is the hard part.
- **Quick probe → gate:** leave-one-pose-out over the nine poses: train on 8, evaluate the ninth. Go if residual overlaps → 0 and min signed ≥ +0.20 mm on the held-out pose while p95 correction is ≤ 2 mm away from an oracle fit. With only 9 poses this is a smoke test, not a generalisation claim. Fail now = do not build an authored basis before Q3 data exists.

#### Q3 — Posed-space contact repair: projection + Laplacian/ARAP diffusion + strain limit (recommended #2)

- **Sources:** [ARAP](https://igl.ethz.ch/projects/ARAP/arap_web.pdf); [Incremental Potential Contact](https://ipc-sim.github.io/) (the robust limit of this family); [Blender Shrinkwrap modifier](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html) (projection workflow only); [Provot 1995](https://graphicsinterface.org/wp-content/uploads/gi1995-17.pdf) for the strain limit.
- **Data:** posed garment vertices/triangles after LBS (no topology change); posed head+body triangle BVH; the rest edge lengths; per-vertex skin matrices if you want to convert a corrected pose back to a rest-space residual; existing `TriMeshCollider3D`/new `garment_contact` queries.
- **Outline:** for each pose, (1) sign/clearance query each vertex and sample centroid/edge midpoint against the welded body; (2) push violating samples outward along the closest-point normal to the clearance goal (+small safety); accumulate per-vertex corrections; (3) diffuse corrections along garment edges with Laplacian (or ARAP local-global if quality requires) 3–10 iterations; (4) project edge lengths into [l_min, l_max] around rest; (5) re-check triangle pairs and edge crossings; repeat. Optionally treat corrections as pose-space correctives and bake.
- **Maturity / licence:** per-pose geometric repair is common in DCC (shrinkwrap) but not a production cloth solver. All algorithms are publicly described; own Rust implementation MPL-2.0.
- **Compute / GPU:** per-pose offline; ~5k vertices, ~6.7k triangles → cheap. BVH rebuild per pose; can be GPU-parallel but no need for first test.
- **Rust fit:** high; BVH + queries exist conceptually; ARAP only if Laplacian fails. Must be pure and deterministic (no HashMap iteration order in the solver).
- **Quick probe → gate:** run on the stored 121 frame capture set (frames are world-space draws, ordered head/body/top/shorts — easy to load). Before: baseline overlap pairs; after: 0 overlap pairs, min signed ≥ +0.20 mm, all orientation dots ≥ 0.90, area ratio in [0.80, 1.35]; locality: ≥ 90 % of the correction comes from vertices within 30 mm of a contact sample; temporal: no frame-to-frame correction jump above 1 mm at 120 Hz. If pass, next step is baking the per-pose delta or measuring runtime cost. Note: this is not a dynamics claim; it cannot produce motion not seen in the capture.

#### Q4 — Closest-point push-out only, and uniform subdivision (retrospective; retired)

- **Sources:** [Blender Shrinkwrap](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html); local [mhpkg-visual-board.md](../mhpkg-visual-board.md) v1/v2 measurements.
- **Data:** same as Q3.
- **Outline:** push every vertex below clearance to P_nearest + n·goal; optionally subdivide triangles 4-way and repeat.
- **Maturity / licence:** simple; local evidence shows why it is insufficient.
- **Compute / GPU:** trivial.
- **Rust fit:** trivial, but no value.
- **Quick probe → gate:** **run in-repo and failed.** v1 leaves 228/17,304 centroids inside; v2a explodes to 429.83 mm; v2b at 1.1M triangles still leaves 531 centroids inside. Gate to re-open: a triangle-level sample gate (0 inside centroids, 0 triangle overlap pairs) with max displacement ≤ 30 mm and area ratio bounds — none of the prior variants pass. **Verdict: retire** unless combined with Q3's strain/diffusion terms.

#### Q5 — Signed-distance-field (SDF) projection / VDB-style collisions

- **Sources:** [Houdini VDB Collisions for Vellum](https://www.sidefx.com/docs/houdini/vellum/vdbcollisions.html); [VDB Collider node](https://www.sidefx.com/docs/houdini/nodes/sop/vdbcollider.html); [Houdini Vellum Drape “Inflate Collisions” tip](https://www.sidefx.com/docs/houdini/vellum/paneling_draping.html); [Blender Shrinkwrap](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html).
- **Data:** body/head triangle mesh; voxel grid resolution (e.g. 2–5 mm); garment vertices; motion.
- **Outline:** voxelise the body to a signed distance field with narrow band + gradient; project garment samples to iso-value +offset with the SDF gradient; optionally VDB-like fast substepping; rebuild/refit per pose or per substep. SDF gives a smooth field that can be sampled quickly and used for friction/thickness masks.
- **Maturity / licence:** production DCC (Houdini). Algorithms public; own implementation.
- **Compute / GPU:** SDF build at 60k+ body triangles is the cost; GPU-friendly; nearest-triangle BVH can be a CPU fallback. Amortise if the body pose only changes at animation rate.
- **Rust fit:** medium (voxel grid + hashing + gradient). Useful for the dynamic solver too.
- **Quick probe → gate:** at a fixed 1080p-ish character scale compare SDF-projected vs exact closest-point on 100k random samples: max distance error < 0.05 mm; sign error 0 on the welded surface; rebuild per-frame time budget measured. Go only if per-pose build is cheaper than the BVH closest-point queries it replaces, or if it materially improves smoothness/stability.

#### Q6 — Pattern-space refit (Marvelous-style auto fitting / re-drape)

- **Sources:** [Marvelous Designer Auto Fitting manual](https://www.marvelousdesigner.com/en-sg/manuals/articles/47358335130649) (Create Fitting Suit; Auto Fitting vs Re-Target Draping, Maintain Pattern Curvature, Texture Size, Topology); [GarmentCode (MIT)](https://github.com/maria-korosteleva/GarmentCode); [Dress Anyone: Automatic Physically-Based Garment Pattern Refitting](https://dl.acm.org/doi/10.1145/3747858).
- **Data:** the stored 2D patterns (`sim_positions_2d`, per-pattern 2D face indices from the manifest offsets); sim→render mapping; body measurements; fitting-suit/landmark data (not available locally yet — would need authoring).
- **Outline:** vary a low-dimensional pattern control cage (scale/boundary/curvature) and run a drape solve (S1/S2) per candidate to fit a target body; or solve the inverse problem directly for pattern shape that reproduces target landmark distances. Preserve UV/graphic scale via options as MD does.
- **Maturity / licence:** commercial product workflow; GarmentCode MIT, Dress Anyone research paper; own implementation.
- **Compute / GPU:** offline; expensive (many drapes). GPU useful only later.
- **Rust fit:** medium (optimizer + drape solver first).
- **Quick probe → gate:** on the tt101 7-pattern data, attempt a **single uniform pattern-scale** sweep (1 parameter) evaluated by the S1 drape; expect it to fail because the accepted fit needed local offsets up to 22 mm. Go if a scale-only drape meets the 0-overlap/+0.20 mm gate on the existing nine poses. If it fails, record the negative result and stop before building an inverse pattern optimiser.

### 5.2 Sewing and dynamic cloth

#### S1 — Stitch-and-weld XPBD drape on the stored Chaos sim topology (recommended #3a)

- **Sources:** [Houdini Paneling and draping](https://www.sidefx.com/docs/houdini/vellum/paneling_draping.html) (stitch points → weld points; Vellum Drape; Weld Frame Delay; Attraction Stiffness; “weld pulls the fabric together instantly … can cause the fabric to go through the object”); [Houdini Vellum overview](https://www.sidefx.com/docs/houdini/vellum/overview.html) (XPBD); [Vellum Drape masterclass (Vimeo)](https://vimeo.com/299987046); [Blender cloth shape setting — sewing springs](https://docs.blender.org/manual/en/latest/physics/cloth/settings/shape.html); [Marvelous Designer manual](https://www.marvelousdesigner.com/en-sg/manuals/articles/47358335130649); local [garment_cloth.rs](../../../crates/foreplay-persona/src/garment_cloth.rs).
- **Data (already local):** sim 3D positions/faces, sim 2D lookup (weld map), 7 panels top / 10 shorts, render↔sim map (probe 2), body/head triangle mesh, authored skin weights. No fabric params (`fabric_index=-1`) — must author defaults.
- **Outline:** the stored 3D sim topology is already welded (2D preimages share one 3D vertex through the lookup), so the first drape can start directly from the 3D rest positions. For a from-pattern re-sew, use the 2D panels with stitch distance constraints (rest scale → 0) and then weld as Vellum does — the lookup supplies the pairs. Add structural distance constraints per 3D edge and a bending constraint per interior edge; XPBD compliance per constraint; substepped solve; collide with the body triangle mesh; pins at seams/waist for a body retarget; settle. Map particle positions back to every render vertex via the exact position map. Blender's sewing springs are the same idea (virtual springs across parts of one cloth) — workflow reference only; its GPL code is study-only.
- **Maturity / licence:** core workflow of Vellum and Marvelous (proprietary); our implementation clean-room in `foreplay-persona` (MPL-2.0).
- **Compute / GPU:** CPU first. tt101 19,968 stretch+bend constraints; at 5 substeps × 1 iteration ≈ 100k constraint projections/frame for 60 Hz. Use existing graph colour schedule for parallel/SIMD; GPU later (G1).
- **Rust fit:** medium–high. Reuse `GarmentDrapeSolver` constraint math, but add a new module for triangle contact and sim-topology input; do not change existing public behaviour.
- **Quick probe → gate:** starting from the welded rest, run to convergence (velocity below threshold) on the neutral body. Go if seam gap RMS < 0.5 mm; zero garment vertices inside the body after settle; max edge stretch ≤ 1.05× rest; p99 signed penetration ≤ 0.5 mm; settled within a fixed frame budget (e.g. 90 frames at 60 Hz); plus the render-back check on 6,656 triangles. Then try one held-out clip as moving collider and require the same penetration/stretch gates. If started from the current authored rest, also require the settlement drift from authored rest be small (report RMS and max; a large settle means the authored state is not a rest state).

#### S2 — Small-steps XPBD (substeps × 1 iteration) with triangle contact and friction

- **Sources:** [XPBD (Macklin et al. 2016)](https://mmacklin.com/xpbd.pdf); [Small Steps in Physics Simulation (Macklin et al. 2019)](https://mmacklin.com/smallsteps.pdf); [PBD (Müller et al. 2007)](https://dl.acm.org/doi/10.1016/j.jvcir.2007.01.005); [Houdini Vellum solver](https://www.sidefx.com/docs/houdini/nodes/dop/vellumsolver.html) (substeps, constraint iterations, Gauss–Seidel); [Houdini cloth simulation tips](https://www.sidefx.com/docs/houdini/vellum/clothsimulation.html) (5 substeps a good start, compression/tangent stiffness, static friction); [XPBD rigid bodies 2020](https://dl.acm.org/doi/10.1111/cgf.14105).
- **Data:** same as S1, plus a friction coefficient and contact distance (thickness).
- **Outline:** per frame, split into n substeps; predict; in each substep one XPBD iteration over constraint batches; then triangle-mesh contact (closest point; push out by thickness; Coulomb friction from tangential displacement); iterate. Compliance α = 1/k makes stiffness substep-independent. Existing `GraphColorSchedule` provides race-free batches. Contact needs its own colored/batch treatment or a serial pass.
- **Maturity / licence:** industry standard; papers public; own implementation.
- **Compute / GPU:** CPU feasible (see counts); quadratic contact query cost controlled by BVH and, if needed, a uniform grid. GPU port later.
- **Rust fit:** high; this is the main new solver work. Watch: no `unsafe`; deterministic ordering; `f32` precision at 120 Hz (use f64 for the linear algebra if it helps).
- **Quick probe → gate:** A/B one large-step XPBD (e.g. 1 step × 16 iterations) vs 5 substeps × 1 iteration on the same moving-body clip: go if small steps gives lower max edge stretch at equal or lower cost (target stretch error ≤ 1 %, p99 penetration ≤ 0.5 mm, energy settles). Stiffness sweep: vary substeps 2/5/8 — compliant stiffness must stay within 5 % for the same α. If the solver cannot hold edge stretch under 2 % at 60 Hz with the measured cost, do not promote.

#### S3 — Strain limiting, continuous collision and impact zones

- **Sources:** [Provot 1995](https://graphicsinterface.org/wp-content/uploads/gi1995-17.pdf); [Bridson, Fedkiw & Anderson 2002](https://history.siggraph.org/learning/robust-treatment-of-collisions-contact-and-friction-for-cloth-animation-by-bridson-fedkiw-and-anderson/); [Bridson, Marino & Fedkiw 2003](https://graphics.stanford.edu/papers/cloth2003/).
- **Data:** rest edge lengths; previous and current positions; triangle mesh.
- **Outline:** after integration, iteratively project any edge beyond (1+ε)·l_rest; handle rigid “impact zones” for collision response; add continuous collision detection (vertex-triangle and edge-edge) and frictional contact as in Bridson 2002.
- **Maturity / licence:** classic; public algorithms.
- **Compute / GPU:** modest per-iteration cost; CCD is the expensive part (can use BVH swept bounds / conservative advancement).
- **Rust fit:** medium. Implement strain limiting first (trivial); CCD later.
- **Quick probe → gate:** after S2's solver, measure the maximum edge stretch over 121 frames — go if ≤ 1.05 and collision inversions/edge crossings become 0 with CCD enabled, at a measured overhead. A cheap comparison: sample the stored 121 frames for missed contacts at half-frames (no CCD) vs CCD; if missed contacts are real, promote CCD.

#### S4 — Projective Dynamics (implicit local–global, ADMM)

- **Sources:** [Bouaziz et al. 2014](https://www.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.pdf); [Subspace-Preconditioned GPU Projective Dynamics with Contact for Cloth Simulation (SIGGRAPH 2023)](https://history.siggraph.org/learning/subspace-preconditioned-gpu-projective-dynamics-with-contact-for-cloth-simulation-by-li-fang-wang-lan-yang-et-al/); [DiffCloth (TOG 2022)](https://dl.acm.org/doi/10.1145/3527660); [Blender cloth source (cloth.cc, implicit.c — GPL, study only)](https://github.com/blender/blender/blob/main/source/blender/blenkernel/intern/cloth.cc).
- **Data:** mesh, mass, constraints.
- **Outline:** local projection step per constraint (distance, bending, attachment), global sparse linear solve (factorised once if topology and stiffness fixed), alternate to convergence; contact via IPC/barrier if needed.
- **Maturity / licence:** research-to-production; papers; own implementation.
- **Compute / GPU:** fixed-pattern sparse solve, Jacobi-PCG friendly. Could be faster than XPBD for stiff cloth but more complex.
- **Rust fit:** medium; needs sparse linear algebra. No obvious crate in the workspace; self-write or use a small solver.
- **Quick probe → gate:** on the tt101 sim mesh with identical constraints, compare PD and S2 at matched wall time: go only if PD yields lower constraint residual (e.g. 2× lower at equal or lower time) and stays stable at 120 Hz. If not, it is research curiosity.

#### S5 — Vertex Block Descent (VBD)

- **Sources:** [Vertex Block Descent (Chen et al. 2024)](https://doi.org/10.1145/3658179); [NVIDIA Warp VBDIntegrator docs](https://nvidia.github.io/warp/v1.6/modules/sim.html); [Newton physics (Apache-2.0)](https://github.com/newton-physics/newton); [Warp (Apache-2.0)](https://github.com/NVIDIA/warp).
- **Data:** mesh, mass, constraints, contact.
- **Outline:** implicit local per-vertex block coordinate descent (colored), global matrix-free accumulation; converges with more parallelism than Gauss–Seidel; supports cloth/soft body/rigid interaction.
- **Maturity / licence:** 2024 research; reference implementation in Warp (Apache-2.0); own Rust port possible.
- **Compute / GPU:** designed for GPU parallelism.
- **Rust fit:** research (new, needs careful numerical work).
- **Quick probe → gate:** prototype on the tt101 mesh against S2: go if at equal or lower cost it reaches a lower per-frame constraint residual and remains stable over 1,000 frames. Otherwise defer; do not make it the first solver.

#### S6 — IPC / C-IPC barrier contact (offline ground truth)

- **Sources:** [Incremental Potential Contact](https://ipc-sim.github.io/); [ipc-toolkit (MIT)](https://github.com/ipc-sim/ipc-toolkit); [Codim-IPC (Apache-2.0)](https://github.com/ipc-sim/Codim-IPC).
- **Data:** triangle/shell mesh, body colliders, friction; per-frame trajectories.
- **Outline:** intersection-free barrier potential, Newton with line search and CCD, friction; can be used offline to produce reference correctives / clearance for the stored frames.
- **Maturity / licence:** mature research; MIT toolkit, Apache C-IPC.
- **Compute / GPU:** CPU, expensive; an offline reference, not the real-time plan.
- **Rust fit:** low–medium (numerically heavy); better as an offline study tool outside runtime.
- **Quick probe → gate:** on one stored garment pose set, compare an IPC result to the accepted fit's clearance envelope; go if IPC can be run to convergence within your offline budget (set one, e.g. ≤ 1 h per 121-frame clip) and produces a reference receipt that can calibrate cheaper solvers. Do not integrate into the runtime crate.

#### S7 — Discrete shells / isometric bending

- **Sources:** [Discrete shells (Grinspun et al. 2003)](https://dl.acm.org/doi/10.5555/846276.846284); [Quadratic Bending Model for Inextensible Surfaces (Bergou et al. 2006)](http://www.cs.columbia.edu/cg/pdfs/9_QuadBend.pdf).
- **Data:** rest dihedral angles / rest shape; triangle mesh.
- **Outline:** replace the distance-based bend proxy with a hinge-angle bending energy (rest angle), optionally the quadratic isometric bending model; fits an implicit solver (S4) or XPBD-style projections.
- **Maturity / licence:** classic; public.
- **Compute / GPU:** per-face stencil, parallel-friendly.
- **Rust fit:** medium.
- **Quick probe → gate:** a cantilever/hanging strip with an authored rest curvature: compare the bend angle at the free end against the linear-elastic prediction; go if within a small tolerance and if the aesthetic fold direction changes vs the distance-bend proxy. Otherwise not worth complexity; XPBD distance bending is enough for first drape.

#### S8 — Layered garment contact: thickness, pressure, self-collision

- **Sources:** [Houdini cloth simulation: thickness, static friction, compression stiffness, tangent stiffness](https://www.sidefx.com/docs/houdini/vellum/clothsimulation.html); [Vellum Pressure constraints](https://www.sidefx.com/docs/houdini/vellum/pressure.html); local [garment_cloth.rs](../../../crates/foreplay-persona/src/garment_cloth.rs) `GarmentLayerOrder`, `VertexColliderMargin`.
- **Data:** garment indices, material layers, per-layer thickness/pressure; body/garment triangle sets.
- **Outline:** each garment gets a collision thickness; layers are solved body→inner→outer (or all together); add self-collision with spatial hashing / BVH; optional pressure to close/open. Simpler intermediate: per-layer normal offset + draw ordering, but this does not stop actual intersections.
- **Maturity / licence:** Vellum has these controls; own implementation.
- **Compute / GPU:** self-collision dominates cost; cull with uniform grid/BVH and priority.
- **Rust fit:** medium–high, after S2.
- **Quick probe → gate:** with the top and shorts both simulated (two layers), go if per-layer penetration ≤ 0.5 mm and no garment-garment triangle overlap pairs at sampled frames, no visible exploding pressure, and the rendered order matches the layer order. Until then do not claim “layers work”.

### 5.3 Data-driven and offline-compressed

#### D1 — Offline DCC bake / per-pose cache (VAT)

- **Sources:** [Vellum I/O](https://www.sidefx.com/docs/houdini/nodes/sop/vellumio.html); local `GarmentBakeCache` (quantized i16 deltas); [secondary-motion-research.md](../secondary-motion-research.md) row “authored offline cache or VAT”; [Houdini Vellum Post-Process](https://www.sidefx.com/docs/houdini/nodes/sop/vellumpostprocess.html).
- **Data:** an offline reference trajectory from an owned fixture (Vellum/Blender/own S2 solver); clip; skeleton; garment mesh.
- **Outline:** simulate offline, export per-vertex positions or deltas at fixed time steps, quantize (local cache already does i16 relative to base), play back with interpolation; handle seeking/looping; optionally blend with live bones.
- **Maturity / licence:** standard pipeline; assets must be authored/owned; Houdini output provenance needed.
- **Compute / GPU:** negligible runtime; memory cost (5k verts × 121 frames × 3 × 2 bytes ≈ 3.6 MB per garment, before compression).
- **Rust fit:** high; local `GarmentBakeCache` exists. But it is not a generalisation: it plays only the baked clip.
- **Quick probe → gate:** quantize the stored 121 frames; measure p95 position error vs float reference. Go if p95 < 1 mm and max < 3 mm at chosen quantisation, seek and loop work, and relocation keeps playback. If this fails, a live solver will not save the budget.

#### D2 — Reduced modal basis / PCA compression of cloth deformation

- **Sources:** [Bouaziz 2014](https://www.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.pdf); [Subspace-PD 2023](https://history.siggraph.org/learning/subspace-preconditioned-gpu-projective-dynamics-with-contact-for-cloth-simulation-by-li-fang-wang-lan-yang-et-al/); local [secondary-motion-research.md](../secondary-motion-research.md) row 13.
- **Data:** a cleared set of simulated or captured trajectories; pose features.
- **Outline:** SVD/PCA on offsets; keep k modes; at runtime predict coefficients from pose features (or optimise them); clamp bounds; fall back to the rest field.
- **Maturity / licence:** standard model reduction; research use in cloth.
- **Compute / GPU:** tiny runtime; cheap.
- **Rust fit:** easy to implement (small dense SVD or power iteration); needs data.
- **Quick probe → gate:** hold out one pose/clip; go if k ≤ 8 modes capture the held-out deformation to p95 ≤ 2 mm and the modes are bounded, with no contact violations. If the 9-pose/121-frame data cannot train this, do not claim it.

#### D3 — Learned cloth (graph neural / self-supervised)

- **Sources:** [HOOD (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Grigorev_HOOD_Hierarchical_Graphs_for_Generalized_Modelling_of_Clothing_Dynamics_CVPR_2023_paper.pdf); [DrapeNet (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/De_Luigi_DrapeNet_Garment_Generation_and_Self-Supervised_Draping_CVPR_2023_paper.html) (code GPL-3.0 — study only); [DiffCloth](https://dl.acm.org/doi/10.1145/3527660).
- **Data:** large cleared datasets of body/cloth motion (not present; only 9 poses + a few clips locally). Clearing and provenance would be a project in itself.
- **Outline:** learn per-vertex offsets/accelerations from body pose/contact features, with a physics prior or self-supervision; requires contact labels and generalisation tests.
- **Maturity / licence:** research; HOOD is research-use; DrapeNet code GPL; no local training data.
- **Compute / GPU:** training heavy; inference GPU or CPU small.
- **Rust fit:** low priority (no data; model runtime in Rust would be a separate project).
- **Quick probe → gate:** do not start. Re-open only with ≥ 100 owned, cleared, held-out clips and a baseline S2 solver to beat on contact metrics by ≥ 25 % at equal budget. **No-go now.**

#### D4 — Robust min–max rest fit across a pose distribution

- **Sources:** [Dress Anyone (ACM 2025)](https://dl.acm.org/doi/10.1145/3747858); [Pose Space Deformation](https://history.siggraph.org/learning/pose-space-deformation-a-unified-approach-to-shape-interpolation-and-skeleton-driven-deformation-by-lewis-cordner-and-fong/); [ARAP](https://igl.ethz.ch/projects/ARAP/arap_web.pdf); this report's Q1 field statistics.
- **Data:** a set of poses/clips (must grow beyond 9), Q1 solver, per-sample clearance.
- **Outline:** instead of an average penalty, optimise worst-case clearance over a pose set (max-min or weighted CVaR of violations) with the same smooth offset field and strain regularisation; keep out the validation clips.
- **Maturity / licence:** research; own implementation.
- **Compute / GPU:** offline; more pose samples per iteration.
- **Rust fit:** medium (reuses Q1 optimiser).
- **Quick probe → gate:** after Q1 passes, add a deep-pose set; go if the worst-case (not average) clearance improves without raising area-ratio variance, and leave-clip-out performance improves. Otherwise use the mean field.

### 5.4 GPU / performance alternatives

#### G1 — GPU graph-coloured / Jacobi XPBD (WGSL)

- **Sources:** [ClothDD (MIT)](https://github.com/colingalbraith/ClothDD); [three-drape (Apache-2.0)](https://github.com/serdarozturk/three-drape); local `GraphColorSchedule`; [Warp (Apache-2.0)](https://github.com/NVIDIA/warp); study-only [NvCloth](https://github.com/nvidiagameworks/nvcloth) (NVIDIA Source Code License — do not import).
- **Data:** constraint batches; particle buffers; body BVH/field; GPU buffer layouts in `foreplay-render`.
- **Outline:** upload positions; dispatch one pass per colour (or Jacobi with atomics); read back only render positions; contact in a second pass. The existing scheduler already colours stretch, seam and bend.
- **Maturity / licence:** known practice; no licence-safe runtime code we can copy directly; own WGSL.
- **Compute / GPU:** the only path to large crowd/character counts; overhead matters at 5k verts.
- **Rust fit:** medium; needs compute pipeline wiring and a CPU/GPU parity test.
- **Quick probe → gate:** same fixed test as the CPU solver, 600 ticks at 1/16/64 characters: p95 divergence < 1 mm, total p95 solve+upload ≥ 30 % faster than CPU at the first crossover (thresholds from the prior secondary-motion research doc). Do not port before S2 passes on CPU.

#### G2 — GPU subspace-preconditioned projective dynamics with IPC contact

- **Sources:** [Subspace-Preconditioned GPU Projective Dynamics with Contact for Cloth Simulation](https://history.siggraph.org/learning/subspace-preconditioned-gpu-projective-dynamics-with-contact-for-cloth-simulation-by-li-fang-wang-lan-yang-et-al/); [IPC](https://ipc-sim.github.io/); [Bouaziz 2014](https://www.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.pdf).
- **Data:** S4 + S6 + basis.
- **Outline:** Jacobi-PD global solve, subspace preconditioner, IPC contact guarantee; GPU.
- **Maturity / licence:** research.
- **Compute / GPU:** the high-cost, high-quality end.
- **Rust fit:** low priority; first S4 must win.
- **Quick probe → gate:** same 600-tick parity gate as G1 plus intersection-free contact on the 121-frame test. Not before S4.

### 5.5 Complement / unconventional

#### X1 — Coverage map + body shrink (hide intersections; honest fallback)

- **Sources:** [authored-wardrobe-import.md](../authored-wardrobe-import.md) (Creator coverage: cull 0.10, keep 0.90, up to 3 mm shrink; helper culled 0 of 60,816 body triangles; 3,248 hidden head triangles; no hide map for shorts); local body-control contact docs.
- **Data:** Creator coverage masks (already in the source package for the top), body triangles, body shader; body shrink parameters.
- **Outline:** do not move the garment; instead hide body triangles under the garment and/or shrink the body by up to 3 mm as the source helper does. This is what Creator's preview does for cloth/body coverage.
- **Maturity / licence:** shipped UE/Creator mechanism; data source-specific; own shader sampling.
- **Compute / GPU:** cheap (mask texture and a shader).
- **Rust fit:** medium (shader + material layer); renderer path integration.
- **Quick probe → gate:** sample body triangle fragments against the coverage mask at the captured camera: measure coverage accuracy (false visible / hidden area). Go only as a *complement*: it does not change the signed clearance gate. Do not use it to claim that cloth no longer intersects. Note direct DCC-head correspondence did not pass locally — matched-skinned surface needed.

#### X2 — Geodesic offset shell / body-offset dressing

- **Sources:** [Houdini Vellum Drape inflate-collisions tip](https://www.sidefx.com/docs/houdini/vellum/paneling_draping.html); [Blender Shrinkwrap](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html) (offset/project-mode workflow); [Vellum VDB collisions](https://www.sidefx.com/docs/houdini/vellum/vdbcollisions.html).
- **Data:** body mesh, geodesic distance solver, garment boundary.
- **Outline:** define the garment's target as a geodesic-distance offset surface of the body (with variable offset by garment region); instead of an SDF/nearest-normal offset (which can self-intersect in concavities). Then remesh the garment onto that surface.
- **Maturity / licence:** research; geodesic solvers exist in CG literature; own implementation.
- **Compute / GPU:** geodesic solve is the cost, offline per body/pose.
- **Rust fit:** medium–high; no local code.
- **Quick probe → gate:** for a tight 0.5–2 mm offset garment, check whether the geodesic-offset surface from the body has fewer self-intersections than the nearest-normal offset surface; go only if ≥ 98 % vertices land within 0.5 mm of the target offset and no new fold is created. Expect failure on loose cloth. Mark as research.

#### X3 — Adaptive remesh / cut-and-resew (retired for now)

- **Sources:** local v2 evidence above; [Houdini low-res → high-res cloth](https://www.sidefx.com/docs/houdini/vellum/lowreshighres.html) (resolution is a DCC workflow, not a fix for topology).
- **Data:** garment mesh. **Outline:** cut triangles that bridge concavities and re-triangulate; or adaptively subdivide only near contact.
- **Maturity / licence:** own; subdivision already run locally and rejected.
- **Compute / GPU:** 4× per level (573k vertices at level 3, still 531 inside centroids).
- **Rust fit:** medium.
- **Quick probe → gate:** any remesh must keep the original triangle identity/UV/skinning reproducible and pass 0 overlap pairs with ≤ 30 mm max displacement. Evidence currently says no. **Verdict: do not pursue until Q3/S2 exist.**

### 5.6 Summary matrix

Scores: impact on the stated gap × readiness of evidence. “Tier” is the recommended sequencing, not a statement that any is implemented.

| ID | Approach | Closes | Effort | Evidence readiness | Tier |
| --- | --- | --- | --- | --- | --- |
| Q1 | Rest-space smooth field + held-out gate | W1, W0 | M | **high** (already passes one top) | **0 — next** |
| Q3 | Posed-space repair (projection + diffusion + strain limit) | W2, W4 | M | medium (reuses captures) | **0 — next** |
| S1 | Stitched sim-topology drape | W3 | M–H | medium (data exists) | **1** |
| S2 | Small-steps XPBD + triangle contact/friction | W3 | H | medium | **1** |
| W0 | `garment_contact` measurement kernel (implemented, §10) | all | S | high | **0 — prerequisite** |
| Q2 | Pose-space correctives | W2 | M | low data (9 poses) | 1 |
| Q5 | SDF projection | W2/W3 | M | medium | 1 |
| S3 | Strain limit + CCD | W3 | M | medium | 1 |
| S8 | Layer/self-contact, thickness | W3/W4 | H | low | 1 |
| S7 | Discrete shell bending | W3 | M | medium | 1 (quality) |
| D1 | Offline cache/VAT | W2/W3 | S–M | high | 1 |
| Q6 | Pattern retarget | W3 | H | low (needs drape) | 2 |
| D4 | Min–max robust rest fit | W1 | M | low | 2 |
| Q4 | Push-out / subdivision only | — | S | **failed locally** | retired |
| S4 | Projective dynamics | W3 | H | low | 2 |
| S5 | Vertex Block Descent | W3 | H | low | 2 |
| S6 | IPC offline reference | W0/W3 | H | low | 2 |
| D2 | Reduced modal basis | W2 | M | low | 2 |
| D3 | Learned cloth | W3 | H | none (no data) | **no-go now** |
| G1 | GPU coloured XPBD | W3 | M–H | low | 3 |
| G2 | GPU subspace PD + IPC | W3 | H | low | 3 |
| X1 | Coverage mask + body shrink | W4 visual only | M | medium | complement |
| X2 | Geodesic offset shell | W1 | H | low | 2 |
| X3 | Adaptive remesh | W1 | M | **failed locally** | retired |

---

## 6. Ranked plan (slices, not a wish list)

### Phase 0 — measure first (do now)

**G0. `garment_contact` (new `foreplay-persona` module, MPL-2.0) — implemented, see §10.**
- Pure geometry: AABB BVH over a triangle mesh; `closest_point` (barycentric), signed query by parity with 3 deterministic non-axis-aligned rays (report per-ray disagreement), segment/triangle crossing, triangle/triangle overlap (Möller), a `GarmentContactReport` with `vertices_inside`, `min_signed_m`, `samples_inside_by_x_mm`, `edge_crossings`, `overlap_pairs`, `sample_count`.
- Tests: analytic sphere/cube closed and open surfaces; points/near-degenerate triangles; parity direction disagreement is counted not hidden; deterministic iteration order.
- Add a `classifier` input carrying the welded head+body join (92 pairs) as the audit does.
- **Gate:** the new kernel reproduces the stored baseline numbers on the real fixture (e.g. Studio Shorts neutral: inside 0, crossings 0, min 4.926 mm; top original overshoot counts 852–856 per frame / −1.77 mm worst) within the tolerance of the existing two implementations.
- **Do not** depend on `foreplay-physics` from `foreplay-persona`. Put the small BVH in core (preferred) or locally; record the choice.

**G1. `garment_fit` (Rust offline solver/example) and the first held-out gate.**
- `foreplay-persona` example (or a `garment_fit` module behind an example/test) that loads the stored rest vertices, head+body triangles, and per-pose skinning; implements Q1's penalty solve with smoothness (Laplacian/ridge) and area/edge barrier; emits the same receipt as Q1 in `Native Verification.json` plus offset quantiles (P3 shape) and area-ratio/normal-dot stats.
- Fit set: rest + mid-clip (as the source says). Validate on 121 frames + the nine signed poses (reproduce current numbers) **and** on at least one clip not used in the fit.
- **Gate (proposed, must be fixed before running):** 0 triangle overlap pairs at every sampled frame; worst signed sample ≥ +0.20 mm on the held-out clip; all triangle orientations retained (min normal dot ≥ 0.90); area ratio ∈ [0.80, 1.35]; max offset ≤ 30 mm; source bytes for all other accessors unchanged. If a held-out clip cannot be captured yet, the gate is “not passed”; do not spin the result.
- **Why this first:** it is the only mechanism with a passing receipt, it is cheap to rerun, and it will produce the data (residuals per pose) Q2/Q3 need.

### Phase 1 — posed correction and live cloth

**G2. `garment_pose_repair` prototype** — Q3: posed closest-point push + Laplacian diffusion + strain limit; an example/test over the stored 121 frame draws. Gate as in Q3. If pass: either (a) bake per-pose deltas as pose-space correctives (Q2 delivery), or (b) measure the runtime path and only then consider wiring into Player.

**G3. `tri_mesh_cloth`** — S1 + S2 on the `CA_tt101` sim topology: weld/stitch via the lookup; XPBD stretch/bend; triangle contact + friction; small-steps substeps; use the existing `GraphColorSchedule`; map back to render vertices through the exact position map. Gate as in S1/S2 (seam RMS < 0.5 mm, no inside vertices, p99 penetration ≤ 0.5 mm, stretch error ≤ 1 %, cost measured).
Then repeat on shorts (skip the 16 non-manifold edges first), then a two-layer test (S8).

### Phase 2 — generalise and harden

- Q1 field on all garments and clips; D1 bake/quantisation if offline is acceptable; Q5 SDF if BVH contact is the bottleneck; S3 CCD if half-frame sampling shows tunnelling; S7 bending if folds look wrong; Q2 pose-space correctives if the residual data show structure; G1 GPU only after CPU stability and parity.
- Q6/pattern retarget after S1/S2 produce a drape; D2 after enough trajectories; D3 only with data; S4/S5/S6/G2 are research bets, one at a time behind a measurable gate.

### Explicit non-goals for the next slice

No renderer changes, no Player per-frame hookups, no new dependency, no changes to existing public `GarmentDrapeSolver` behaviour, no source asset mutation, no new claims about pose coverage from the existing nine poses.

---

## 7. Adjacent gap: top material bake and an independent UV

This is not a cloth-solver approach, but it is in the same gap statement and should be scheduled alongside Phase 2, not forgotten.

**Facts already established.** The top has three authored UV sets. Creator's full source graph blends cotton, knit, fishnet and seam treatments across them. UE's own glTF bake completed with a **100 % overlap warning on its chosen UV2**; an independent, non-overlapping bake UV is still needed for faithful flattening. The three source UVs must stay byte-identical (the whole-surface fit promises this). Player's GLB reader reads only `TEXCOORD_0` (`crates/foreplay-assets/src/glb.rs:592`). Sources: [authored-wardrobe-import.md](../authored-wardrobe-import.md), [mhpkg-material-contract.md](../mhpkg-material-contract.md).

**Options, cheapest first.**

1. **Separate bake UV at authoring time, no source UV change.** Use [xatlas (MIT)](https://github.com/jpcy/xatlas) to segment charts and pack a new non-overlapping atlas for the top; write it as a distinct UV channel/mesh used only by the baked material; bake the material at that chart. Gate: overlap ratio 0 (chart-level, not just per triangle), texel density min/max reported, no bake seams on visible seams. Check first whether the GLB reader can expose a second channel (`read_tex_coords(0)` today) or whether the baked result uses UV0.
2. **Per-material-layer bakes.** Flatten each layer separately at lower res and blend in the shader; avoids mixing different UV parameterisations in one atlas.
3. **Rebuild the material graph from the existing source maps (no new bake)** if flattened approximations are acceptable. The material contract documents layers and parameters; it is a compiler task, not a cloth one.
4. Do **not** call a bake "independent" if it reuses an overlapping UV set. The audit should record atlas overlap, texel coverage, and source-map hashes.

**Minimal next probe (not run):** run a charting prototype on the top (xatlas MIT, or a clean-room charter) and report chart count, overlap ratio, texel density spread, and retained area. Gate: overlap ratio 0; ≥ 90 % of the top's surface area mapped at a density within ±25 %; no source UV accessor changed. A second gate compares a small bake against the source material at fixed camera samples.

---

## 8. Next implementation brief (concrete, Rust-only)

The code-level asks, in order. All in `foreplay-persona` (MPL-2.0) unless noted. Owner to file as tasks; no source edits in this research round.

### 8.1 `garment_contact` (G0; prerequisite, do first)

**File:** `crates/foreplay-persona/src/garment_contact.rs`; export from `lib.rs`. No `unsafe`.

```rust
pub struct GarmentContactSurface { /* positions, triangles, AABB BVH */ }
pub struct SignedClosest { pub distance_m: f32, pub inside: bool, pub triangle: u32,
                           pub barycentric: [f32; 3], pub normal: Vec3 }
pub struct GarmentContactReport { pub samples: usize, pub inside: usize,
    pub min_signed_m: f32, pub samples_inside_by_0p5mm: usize,
    pub edge_crossings: usize, pub triangle_overlap_pairs: usize,
    pub parity_direction_disagreements: usize }
impl GarmentContactSurface {
    pub fn new(positions: &[Vec3], triangles: &[[u32;3]]) -> Self;
    pub fn signed_closest(&self, p: Vec3) -> SignedClosest;
    pub fn segment_crossings(&self, a: Vec3, b: Vec3) -> usize;
    pub fn triangle_overlaps(&self, tri: [Vec3;3]) -> usize;
}
pub fn measure_garment(surface: &GarmentContactSurface, garment: &[Vec3],
    garment_tris: &[[u32;3]], samples: &ContactSampling) -> GarmentContactReport;
```

- Parity: 3 fixed non-axis-aligned directions; dedupe hits; count disagreements. Provide the `welded` classification input the Blender audit uses (92 neck pairs, max gap 1.446 µm) so signs on the stitched head+body surface are defined.
- Sampling enum: vertices only / vertices+centroids / vertices+centroids+edge-midpoints (31,808 samples per pose is the existing audit's density — state the formula).
- BVH: small SAH/AABB over triangles; tests for degenerate triangles, coincident points, shared edges/vertices, coplanar overlap.
- Reuse the existing Player test helpers by porting their semantics rather than calling them (they live in tests and depend on `foreplay-physics`). `foreplay-persona` must not depend on `foreplay-physics`.
- **Acceptance:** analytic closed cube/sphere sign & distance tests; open-mesh `inside` is `unknown/false` by construction; parity disagreement accounted; deterministic order. Real fixture tests (gated by asset availability) reproduce the recorded Studio Shorts numbers: neutral inside 0, crossings 0, min 4.926 mm; and the top's baseline 852–856 overlap pairs per frame / −1.77 mm worst signed sample.

### 8.2 `garment_fit` (G1; the next real solver slice)

**Inputs** (all exist or can be captured with the existing Player tooling):
- garment rest positions + triangles (from the top GLB);
- welded head+body rest and posed surfaces, per stored audit pose; the 121-frame capture archive for the clip;
- per-vertex per-pose skinning (4×3 or 4×4 affine) so a rest-space offset maps to each pose: `x_{p,i} = W_{p,i} · (x_i + Δ_i)`;
- body-control states for the prepared-field path if the fit must compose with them (it currently does not change; report both).

**Objective:** three pieces.
1. Contact: for every sampled point s at pose p (vertex, centroid, edge midpoint), signed distance g_s(x) ≥ target (start 0.7 mm as `Winner.json`; report worst over validation). Hinge-squared penalty on violations; use the closest-point normal as the gradient.
2. Regularisation: graph Laplacian/ridge smoothness on Δ (this is the “smooth field” that was accepted; keep a stated radius/scale; the accepted `Winner.json` radius is 0.026 m); add an edge-area/edge-length barrier so triangle area ratio stays in bounds and no orientation flips.
3. Optional anchor/pin weights for vertices the user wants fixed (e.g. seam lines).

Solver: L-BFGS or projected gradient over 3·N unknowns; analytic gradient; per-iteration BVH rebuild for body; recompute LBS per pose (cheap). Deterministic iteration order; f64 accumulates where needed. Emit iterations (best objective, max violation, smallest signed) and the full receipt.

**Output:** `GarmentFitResult { positions, normals, receipt }`; receipt schema should mirror `Native Verification.json` plus:
- per-pose worst signed mm, overlap pair count, edge crossing count, triangle orientation min dot, area ratio min/max, max/top-1% offset, fraction moved > 0.5 mm (P3 shape);
- fit/validation set ids (so a held-out claim is auditable);
- body/head/garment source digests and changed-accessor list.

**Gate (proposed, freeze before running):**
1. Fit only on rest + mid-clip (the accepted protocol). Validation all 121 frames + nine signed poses + one unseen clip: 0 overlap pairs, worst signed ≥ +0.20 mm, all triangles orientation-retained, area ratio ∈ [0.80, 1.35].
2. Regression: the existing accepted numbers must reproduce from the same stored inputs; otherwise the solver is not comparable.
3. No accessor changes except `POSITION`, `NORMAL`, bounds (as the accepted derivative); everything else byte-identical; a relocated Player scene runs 121 ticks.
4. Report offset quantiles; fail the gate if the solution is dominated by a single global translation or if the same field doesn't hold up on the held-out clip.

### 8.3 `garment_pose_repair` (G2; after G0/G1)

New module, reusing `GarmentContactSurface`; no dynamic state.
- `repair_pose(garment_pose: &[Vec3], garment_rest: &[Vec3], tris: &[[u32;3]], body: &GarmentContactSurface, cfg) -> PoseRepair`.
- Iterate: signed queries for samples → outward displacement to `goal + safety` → Laplacian smoothing of the displacement over garment edges (3–10 iterations, λ e.g. 0.5) → edge strain clamp (max 1.05× / min 0.95× rest) → re-query. Stop when `overlap_pairs==0 && min_signed>=gate` or iteration cap.
- Report: moved vertices, max displacement, residual overlap pairs, min signed, area ratios, fraction of correction within 30 mm of a contact, per-frame delta between consecutive repaired frames.
- **Gate:** on the stored 121 frame capture: all above pass; a temporal second-difference test (no popping) and a visual check of two frames; then decide bake vs runtime. Do not wire it into the Player before the CPU cost is measured.

### 8.4 `tri_mesh_cloth` (G3; after G2 or in parallel)

- Data loader: read `persona-mc-tina-cloth-cpp-data.bin` + manifest offsets (a small helper; tests gated on the port_mounts file); cm→m; build particles from `sim_positions_3d`, faces `sim_indices_3d`, weld groups from `sim_vertex_3d_lookup`. Verify all values match `mhpkg-cloth-cpp-findings.md` counts.
- Constraints: structural distance per unique 3D edge; bending distance across each interior edge (opposite-vertex distance is enough for the first test, later a dihedral/quadratic bend — S7). The stored 3D topology is already welded via `sim_vertex_3d_lookup`; keep that map for render duplicates and for a from-2D re-sew, but do not add duplicate seam distance constraints to an already-welded 3D state. Use compliance (XPBD).
- Collision: `GarmentContactSurface` closest-point for the body; push cloth vertices out by `thickness`; record penetration stats with triangle-level sampling. Add Coulomb friction by tangential displacement after contact (start μ=0, then 0.2).
- Integrate: 5 substeps × 1 iteration (small steps), 60 Hz target with a 120 Hz test; use `GraphColorSchedule` or build a similar colour list over the new constraints; deterministic and no `unsafe`.
- Render mapping: use the exact nearest-sim-vertex map (probe 2). For every render vertex, copy its sim vertex position; verify max nearest error < 1e-5 m after the first load.
- **Acceptance:** seam lookup gap RMS ~0 at start (already welded; verify nothing drifts); 0 inside vertices on the settled neutral body; p99 signed penetration ≤ 0.5 mm; max edge stretch ≤ 1.05× rest; no flipped triangles; settles; run 121 frames of a held-out clip with the same penetration gate; record CPU p50/p95 for 1/16 characters. Reject/iterate if the authored rest state drifts more than (say) 2 mm RMS after settling — record the number, don't hide it.

### 8.5 Test & receipt hygiene

- All new gates print/write a compact JSON receipt with source digests and the exact thresholds; mirror `port_mounts/persona-tina-whole-skin-fit/Native Verification.json` keys where possible.
- Fixture tests must skip cleanly when `port_mounts` assets are absent; do not make CI depend on them.
- Do not mutate the source assets: derivatives are new files; source accessor digests recorded.
- Performance numbers belong in the same receipt shape (p50/p95, sample count, CPU model string).

---

## 9. Open questions for the lead

1. Is the nine-pose set legitimately *validation only* (fit was rest + mid-clip), or were some of those nine also used as fit targets? The current doc says “fitted the top at rest and mid-clip … nine poses”. The next gate needs the exact split recorded.
2. Which captured clips can be used as held-out truth for the top without pulling in new source assets? The existing motion study covers shorts (Planted squat, Right reach); the top may need a fresh capture with the same tooling.
3. Should the fit include body-control states (e.g. BuildMuscleMass +5 cm) as additional poses, or stay independent of the prepared field?
4. What is the per-garment runtime budget (ms) and the target hardware for a live cloth preview? No budget exists in the current docs for garments; the secondary-motion doc's 0.30 ms close-up cage budget is for tissue.
5. For layers: is top+shorts a target pair, or just top vs body? The nearest layer tests are a different scope.
6. For W5: is the independent bake UV allowed to be a new channel/mesh, or must it be planted in `TEXCOORD_0` for the current Player reader?
7. Licence decision on reading public MIT/Apache reference code (PCI/simulation implementations) before writing clean-room Rust: repo policy says avoid importing GPL; confirm how much line-level reuse is acceptable with notices.

---

## 10. G0 implementation receipt (implemented)

**Code.** New `crates/foreplay-persona/src/garment_contact.rs` (    2139 lines, MPL-2.0, SHA-256 `cd9ba52bceee51a9fce96fad630353c259d5d900abcd2e0931f7041d90835b05`), exported from `crates/foreplay-persona/src/lib.rs` (`pub mod garment_contact` plus root re-exports). No new dependency was added: it uses only `bevy_math`, `serde`, `thiserror` and `std`. No file in `foreplay-player`, `foreplay-render` or `foreplay-physics` was touched, and `foreplay-persona` has no physics dependency. Internal geometry math is `f64` after converting the `f32` inputs.

**Public API (reusable).**

- `GarmentContactSurface::try_new` / `new`: validates inputs and builds a deterministic AABB BVH. Queries: `closest_point`, `first_ray_hit`, `parity_ray_hits`, `ray_parity_vote`, `signed_closest`, `overlapping_triangle_pairs`, `count_triangle_overlaps`, `count_garment_edge_crossings`. Accessors: `positions`, `triangles`, `triangle_count`.
- `weld_skin` (round to 1e-5 m, weld coincident vertices), `boundary_vertices` (reject non-manifold), `join_open_skins` → `JoinedSkin { classifier, report }` (`joined_neck_vertices`, `largest_pair_gap_mm`; pair by nearest, 18 µm maximum, one-to-one, closed check).
- `measure_signed_clearance(distance_surface, classifier, points, triangles, ContactSampling) -> ClearanceReport`; `measure_garment_contact(...) -> GarmentContactReport` combines clearance, head/body overlap pairs and edge crossings; `compare_shape(reference, candidate, triangles) -> ShapeReport`.
- `ContactSampling::{Vertices, VerticesAndCentroids, VerticesCentroidsAndEdgeMidpoints}` with `probe_count` and `probes`. The largest variant is the Blender audit set: 5,184 vertices + 6,656 centroids + 3 × 6,656 edge midpoints = **31,808**.
- `PARITY_RAY_SOURCE_DIRECTIONS` (the three audit directions, normalised on use), `PARITY_RAY_MAX_DISTANCE = 2.0`, `PARITY_RAY_ESCAPE_STEP = 7e-6`, `MAX_PARITY_RAY_HITS = 40`, `MAX_NECK_GAP_M = 18e-6`.
- All report structs derive `Serialize`/`Deserialize` (`ClearanceReport`, `GarmentContactReport`, `ShapeReport`, `ClosestPoint`, `SignedClosest`, `JoinedSkinReport`).

**Always-on unit tests (14, fast).** Analytic cube/tetrahedron signed clearance and 3-ray majority; closest-point Voronoi regions and barycentrics; brute-force comparison on 64 random queries; ray first-hit; edge-crossing margin definition; triangle/tri overlap cases (proper, separated, coplanar containment); welded octahedron join (accept 10 µm, reject 40 µm); weld degenerate and non-manifold errors; shape ratios/flips; JSON round-trip; probe-count/order formulas. `rustfmt` clean; zero clippy warnings from this module (the rest of the crate has pre-existing warnings).

**Fixture-gated tests (ignored by default; need extracted frame captures).**

```
# after extracting Player Draw Frames.tar.zst to /tmp/cloth_frames
FOREPLAY_PERSONA_CLOTH_FRAME_DIR=/tmp/cloth_frames cargo test -p foreplay-persona --lib garment_contact
cargo test -p foreplay-persona --release --lib garment_contact::tests::player_frame_metrics_match_recorded_blender_receipt -- --ignored --nocapture
cargo test -p foreplay-persona --release --lib garment_contact::tests::player_121_frame_overlap_receipt_matches_recorded_blender_receipt -- --ignored --nocapture
```

The frame directory is the extracted `port_mounts/persona-tina-whole-skin-fit/Player Draw Frames.tar.zst` (242 files, 726 MB in `/tmp`, not checked in). The nine-frame test defaults its expected JSON to `port_mounts/persona-tina-whole-skin-fit/Nine Frame Signed Clearance.json`; the 121-frame test defaults to `121 Frame Contact.json`.

**Measured, nine-frame signed audit (18 baseline/candidate reports, release, 21.87 s).**

- **Exact matches** in all 18 reports: `signed_samples` = 31,808; `sample_count_inside_by_0_5_mm`; `sample_count_inside_by_3_mm`; `head_overlap_pairs`; `body_overlap_pairs`; joined `classifier.joined_neck_vertices` = 92 and the neck gap; `top_shape` (`triangles`, `flipped`, `minimum_normal_dot`, `minimum_area_ratio`, `maximum_area_ratio`) to 1e-5.
- **`worst_clearance_mm`** matches to **3.27e-5 mm** maximum absolute difference (f64 vs Blender float). Recorded baseline range −1.7702678 … −1.7687404 mm; recorded candidate range +0.2503643 … +0.2545464 mm; our reproduced candidate frame 0 is +0.2545669 mm vs recorded +0.2545464 mm.
- **`direction_disagreements` (diagnostic only):** exactly equal in 14/18 reports; the four reports at frames 125 and 875 differ by exactly 1 (baseline ours 4 vs recorded 3; candidate ours 0 vs recorded 1). The test allows ±1 for this one diagnostic and prints each difference. This is the near-tangent ray-walk effect: Blender's float32 walk and an f64 walk count a different number of repeated hits while sliding along one grazing triangle, so the parity vote flips for that probe. An f32-truncating walk we tried first differed on more frames (candidate 2 vs 0 at frame 0); the f64 walk is the closer match and is kept. The signed-clearance, sampling and overlap results do not depend on this counter.
- **Edge crossings (new metric, head+body combined):** baseline **789–793**, candidate **0** at every frame. No earlier numeric source exists to compare; the margin rule is the existing Player helper's (`min(len*0.01, 1e-4)` cast over `len - 2*margin`), applied to our BVH.

**Measured, all-121-frame overlap/shape receipt (release, 7.98 s).** All 121 frames match `121 Frame Contact.json` exactly: baseline head overlap pairs 177–180, baseline body 675–677, candidate 0/0 everywhere; `top_shape` fields match to 1e-5. This validates the BVH overlap and shape code against Blender for the entire captured clip, not only the nine signed poses.

**G1 preparation probe (run).** Applying `winner.npy` offsets to the Baseline frame-0 top positions reproduces the Fitted frame-0 top positions with maximum absolute error **1.78e-7 m** and RMS 1.51e-8 m. That confirms frame 0 is the clip's rest state and `winner.npy` is exactly the rest-space offset field for that pose. **G1 was subsequently implemented (§11)**: per-pose linear skinning comes from `Character.glb`, the training split is rest (label 0) + mid-clip (label 500), and the other 119 labels are held out.

**Honest limits.** (1) The `direction_disagreements` diagnostic is numerically unstable on grazing rays; report it, do not use it as a pass/fail gate. (2) `measure_garment_contact`'s `edge_crossings` is a head+body sum; the old Player helper measured body only. (3) The classifier join is a faithful port of the audit's 1e-5 m weld key rounding and 18 µm matching, not a general mesh-welding utility. (4) The fixture tests read `/tmp` files and are `#[ignore]`; the default suite remains fast (full `foreplay-persona --lib`: 218 passed, 0 failed, 2 ignored).

---

## 11. G1 implementation receipt (implemented)

**Code.** New `crates/foreplay-persona/src/garment_fit.rs` (1,250 lines, SHA-256 `044dda370f886134677c…`) and `crates/foreplay-persona/src/garment_fit_glb.rs` (575 lines, SHA-256 `319f8f29bceefe11dacd…`), exported from `lib.rs`. `gltf` 1.4.1 was already a `foreplay-persona` dependency; no new crate was added. No Player, renderer or physics file was touched. `garment_fit` calls the shared `garment_contact` kernel for every signed query.

**Method.**

- Variables: per-vertex rest-space offset `Δ_i` (metres). For pose `p`: `x_{p,i}(Δ) = base_{p,i} + A_{p,i}·Δ_i`, where `base` is the captured Baseline posed top and `A` is the 3×3 linear part of the weighted LBS palette read from `Character.glb` (`garment_fit_glb::read_glb_linear_skinning`).
- Convergence check run: `Fitted(t) − Baseline(t) = A_t · winner` on the nine audit labels has max absolute error **3.576e-7 m**. The GLB reader resolves the node hierarchy, samples the named clip's rotation channels with slerp at `frame_index / 120` seconds, multiplies by the inverse-bind palette, and sums `Σ w·A_j`. It supports exactly the mesh/clip it is asked for and errors on unsupported buffers/interpolation/morph targets.
- Solver: deterministic fixed-point projection over **all 31,808 samples per pose** (vertices + triangle centroids + edge midpoints) for the training poses. A sample below target is pushed outward by `target − signed clearance`; the push is distributed to its defining vertices and pulled back through the local inverse skinning operator; per-pose corrections are averaged; then 2 uniform-Laplacian passes (0.5) smooth the rest field; each `|Δ_i|` is clamped to 30 mm. It repeats until clean twice or the cap.
- Tested default config: `target_clearance_m = 0.001`, `iterations = 24`, `step = 0.5`, `smoothness = 0.5`, `smooth_passes = 2`, `max_offset_m = 0.030`, sampling `VerticesCentroidsAndEdgeMidpoints`. No `winner.npy`/Fitted offset is used by the solve.
- Reproducer: accepted `winner` (Fitted0 − Baseline0) through the same `A_t` operators reproduces the captured Fitted poses to ≤ 3.576e-7 m on the nine audit labels. The solver's field is a different field: max offset 5.138 mm versus the accepted field's 21.976 mm. It reproduces the clearance gate, not the accepted vector field.

**Explicit split (single clip; no independent clip exists in the archive).**

| Set | Labels (captured rounded ms) | Frame indices (time) |
| --- | --- | --- |
| Training | `0`, `500` | 0 (t=0 s, rest) and 60 (t=0.5 s, mid-clip peak) — the accepted doc's “rest and mid-clip” |
| Held out | the other **119** labels | all indices except 0 and 60; includes `1000` (loop end ≈ rest) and the mirrored frames |

The archive is one 1-second “Persona wardrobe fit check” clip. The 121 labels map to frame index `round(label × 120 / 1000)`; time is index/120. The held-out set contains **19 duplicate top-position groups** (e.g. 125/875, 250/750) and **100 distinct top position buffers** — so this is an *interpolation* test over one clip, not independent-clip or unseen-motion evidence. The split was fixed before running and no held-out frame is a fit target. No Fitted pose data enters the solve (it is only read for this result comparison and for the reproducer check).

**Measured gate (release build, Apple M5).**

| Gate item | Required | Measured |
| --- | --- | --- |
| Training frames 0 & 500 — overlap pairs | 0 | **0 / 0** both frames (head / body) |
| Training worst signed clearance | ≥ +0.20 mm | **+0.486 mm** (frame 0), **+0.553 mm** (frame 500) |
| Held-out audit labels 125…1000 (7 labels) | ≥ +0.20 mm, 0 overlap | **worst +0.486 mm**, all pass with 0 / 0 overlaps |
| **Full held-out split, 119 frames** | same gate | **0 failures; worst signed +0.486 mm** |
| Area ratio min–max, applied per frame | 0.80–1.35 | **0.877–1.194** (rest 0.877–1.194; all frames within) |
| Orientation retained | no flip | **0 flipped, min normal dot 0.981** |
| Max offset | ≤ 30 mm | **5.138 mm** |
| Solver final state | — | 414 of 63,616 samples still below the **1.0 mm target** (max violation 0.514 mm); hinge 6.555e-6 m²; iterated 24 times — not converged under its own target, but clear of the 0.20 mm gate |

Wall time (release, two runs): solve 52.9 s on the first run; full held-out loop 142.4 s then 123.5 s; test total 208.8 s then 179.7 s (machine-load variation). The full held-out loop builds a welded head+body classifier per frame with the audit join, then measures 31,808 signed samples; that dominates runtime.

**Tuning evidence (same audit labels, both training poses).**

| target / iterations / smoothness×passes | held-out worst signed | area-ratio min..max | result |
| --- | ---: | --- | --- |
| 0.7 mm / 16 / 0.25×1 | +0.428 mm | 0.394..1.244 | fail: area distortion |
| 0.7 mm / 16 / 0.5×1 | +0.293 mm | 0.751..1.207 | fail: area ratio |
| 0.7 mm / 16 / 0.5×2 | +0.209 mm | 0.830..1.129 | pass, marginal |
| 0.7 mm / 16 / 0.7×2 | +0.148 mm | 0.885..1.111 | fail: clearance |
| 0.7 mm / 16 / 0.7×3 | +0.089–0.152 mm | 0.923..1.113 | fail: clearance |
| 0.9 mm / 24 / 0.5×2 | +0.405 mm | 0.867..1.164 | pass |
| **1.0 mm / 24 / 0.5×2 (default)** | **+0.486 mm** | **0.877..1.194** | **pass, chosen** |

The area-ratio gate is the binding constraint: aggressive projection fixes clearance but pinches triangles; smoothing fixes area but reduces clearance. The chosen setting is the tested point with margin on both sides.

**Limitations.**

1. Single clip, training at its endpoints; held-out frames are interpolated and partly mirrored. This is not evidence for an unseen clip, unseen arm range, or another body shape. To make a real hold-out claim, capture at least one independent clip (e.g. Planted squat / Right reach for the top) and rerun the same gate; the existing archive cannot.
2. Only the `vivi_tt101` top and the neutral body were fitted. The solver is geometry-generic but untested on shorts, layers, other identities.
3. The linear skinning model is exact for this rig/clip (verified to 3.576e-7 m); it is the linear part only and would not hold for dual-quaternion/rigid skinning or morph-driven garments.
4. The solver does not directly enforce the area-ratio bound; it relies on Laplacian smoothing and was tuned on the audit labels. The chosen config passes every held-out frame, but the area gate is empirical, not a guarantee.
5. No result was written to a GLB or wired to Player. This remains an offline tool.

**Repro.**

```sh
FOREPLAY_PERSONA_CLOTH_FRAME_DIR=/tmp/cloth_frames \
  cargo test -p foreplay-persona --release --lib garment_fit::tests::rest_fit_solver_training_gate_and_held_out_audit -- --ignored --nocapture
# needs the extracted 121-frame archive, plus Character.glb at the default path or FOREPLAY_PERSONA_CLOTH_GLB
cargo test -p foreplay-persona --lib garment_fit   # 6 passed, 1 ignored
cargo test -p foreplay-persona --lib                # 224 passed, 0 failed, 3 ignored
```

The G1 fixture test skips cleanly if the frame directory env var is absent or the GLB is missing.

---

## 12. Round 12: G1 derivative artifact and Player round-trip (implemented)

**Artifacts (all new, under `port_mounts/persona-tina-g1-runtime/`).**

| Artifact | Value |
| --- | --- |
| `Character.glb` — G1 derivative | 82,630,868 bytes, SHA-256 `2009010c8818d3f16d3f0a97b33805eff4ba039899a102258a8b4077061e1399` |
| baseline `Character.glb` (Wardrobe Fit Study) | `c85bda24…` (82,630,828 bytes) |
| accepted whole-surface derivative (Top Contact Study) | `b8c5cfd0…` (82,630,868 bytes) |
| `g1_offsets.bin` | 62,208 bytes = 5,184 × 3 little-endian f32, SHA-256 `5623892bd0fa676e4701efc31f41284ba87f1acc7eeed35fdcb08fe9bfab8993`; max 5.138 mm, mean 0.8486 mm, median 0.5719 mm, 2,739 vertices > 0.5 mm, 10 > 5 mm |
| `derivative_receipt.json` | baseline/offsets/derivative digests; changed accessors; byte-diff accounting |
| `roundtrip_receipt.json` | 121-frame G1 Player capture gate receipt |
| `blender_nine.json` | independent Blender audit on the nine signed labels |
| `blender_neck_signed.json`, `blender_neck_overlaps.json` | neck-clip additional-pose receipts (see below) |
| `G1 Player Draw Frames.tar.zst` | 121 captured G1 frames (241,194,377 bytes, SHA-256 `3f507c74…`) |
| `G1 Neck Clip Frames.tar.zst` | 25 baseline + 25 G1 neck-clip frames under `base/`, `g1/` (98,804,233 bytes, SHA-256 `86c75708…`) |
| `capture_intervals.rs` | the existing capture helper source; compiled unchanged |

**How the derivative was built.** `scripts/build_persona_g1_derivative.py` takes the **baseline** Wardrobe Fit Study `Character.glb` and `g1_offsets.bin` (exported from the G1 solver test with `G1_OFFSETS_OUT`) and writes the derivative in place at accessor level:

- `new_position_i = baseline_position_i + offset_i` (the capture↔GLB relation is a pure translation; the offsets are identical in both spaces).
- Normals: area-weighted sum of incident cross-product face normals, normalised; fallback to the normalised authored normal where that sum is near-zero or points against the authored normal (**2 vertices**: 697, 2062). `maximum |unit length − 1| = 7.4e-8`; 5,182 of 5,184 normals changed.
- Accessors changed: top **POSITION 112** and **NORMAL 113** only. Binary bytes changed: 83,312 inside those accessors, **0 outside**; JSON differs only in `accessors[112].min` and `.max`. (`json_other_fields_unchanged: true` in the receipt.)
- Receipts in `derivative_receipt.json` include baseline/offsets/derivative SHA-256s, byte accounting, offset quantiles and normal-fallback indices.

**Document / groom repin.** The new study's `Tina.persona.json` is the accepted study's document with `source.sha256` = the new GLB SHA and `bytes` = 82,630,868. The two copied groom sidecars had their source fingerprint at bytes 8..40 repinned from the accepted derivative digest to the new digest (same payloads otherwise); the document's `authored_groom` SHA-256 and byte counts were updated to the repinned files. Groom headers now equal the GLB digest; document SHA checks verify. `Scene.fscn`, `Persona.foreplay` copied unchanged (clip = "Persona wardrobe fit check").

**Capture path (no Player code changes).** The round-10 `capture_intervals.rs` helper was compiled with the already-built `foreplay_player`/`foreplay_ir` rlibs and run unchanged on the new study's `Scene.fscn` with 120 intervals: **121 frames**. The capture calls the same `PersonaClipPreview::kinematic_frame_at` used for the accepted audit (head, body, top, shorts draws in that order).

**Measured round-trip (all 121 captured frames, release).**

| Gate item | Required | Measured on the Player-captured G1 frames |
| --- | --- | --- |
| Frames passing the gate | 121/121 | **121/121** (0 failures) |
| Worst signed clearance | ≥ +0.20 mm | **+0.486 mm** |
| Area ratio | 0.80–1.35 | **0.877–1.194** |
| Flipped triangles / min normal dot | 0 / retained | **0 / 0.981** |
| Head / body overlap pairs | 0 | **0 / 0 total** |
| Edge crossings (Rust kernel, head+body) | — | **0** |
| Captured top vs solver skinning prediction | — | max **3.576e-7 m** (baseline + A·offset) |
| Head/body/shorts draws byte-identical (baseline vs G1) | unchanged | **363/363** draw comparisons; top changed in 121/121 |
| Round-trip validation time | — | 198.7 s |

`roundtrip_receipt.json` records the same values. This proves the G1 solver field behaves in the actual Player capture path, not only in the numeric gate: the captured top equals the predicted skinned field, and the measured contact on the captured mesh is the solver's predicted value.

**Independent Blender audit (existing `verify_persona_wardrobe_clearance.py`, nine signed labels, on the captured frames).** Worst candidate clearance **+0.486258 mm**; head/body overlap pairs 0/0; flips 0; area ratio 0.8766–1.1940; min normal dot 0.9805. These agree with the Rust kernel and `roundtrip_receipt.json` to rounding (0.486259 in Rust). The Blender run passed with `--require-clear`.

**Additional-pose / independent-clip search (negative).** The GLB contains exactly three clips:

| Clip | Animated joints | Top weight mass (vertices) | Top motion |
| --- | --- | --- | --- |
| Persona wardrobe fit check | clavicle_l, thigh_l | 122.13 (1,852); thigh_l **0** | the existing 1 s clip |
| Persona forearm check | lowerarm_l | **0** | none — top is not weighted to the forearm |
| Persona neck check | neck_01 | 5.68 (**175** vertices) | up to **1.89 mm** over 25 sampled frames |

A scan of all 10 local Tina `Character.glb` files under `persona/metahuman/` found the same three-clip set (five) or a subset of forearm+neck only (five); there is **no independent garment-stressing clip** in these files or the stored archive — the 121-frame archive is the single wardrobe-fit clip. The neck clip is the only additional pose that touches the top at all, and only near the collar (175 vertices, 1.9 mm motion) — a weak additional pose, not an independent fit test. I captured baseline and G1 with it (24 intervals → 25 frames, 0..1 s of its 1.2 s):

- Blender **overlap-only** on all 25 frames: candidate 0 head / 0 body overlap pairs, 0 flips, area ratio 0.877–1.200, min dot 0.981 — pass.
- Blender **signed** audit passed for the first five labels (0, 42, 83, 125, 167): worst +0.486258 mm, 0 flips, 0 overlaps, same area envelope. At label 208 the pre-existing audit's `welded_skin` raises `Degenerate triangle after welding skin splits` on the **head** mesh under the neck rotation (the classifier's 1e-5 weld check, not the top derivative). Signed-clearance auditing of the later neck frames is therefore not available through the existing classifier; overlap/shape coverage is complete for all 25.
- No other file in the repo or local studies provides an independent top clip; no new clip was authored.

**What remains open.** No independent-clip clearance evidence; the single-clip interpolation limitation from §11 is unchanged. Only the top and neutral body; no layers/other garments. The round-trip did not write a new pose cache or touch Player behaviour. A different clip that actually stresses shoulders/torso would be the next evidence to capture.

**Repro.**

```sh
# 1. Build the derivative (needs numpy; use Blender's Python):
#    g1_offsets.bin is written by the G1 test with G1_OFFSETS_OUT.
/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13 scripts/build_persona_g1_derivative.py \
  "…/MC Tina - Persona Wardrobe Fit Study/Character.glb" g1_offsets.bin g1_top_derivative.glb derivative_receipt.json
# 2. Capture is the unchanged helper, compiled with the recorded rlibs:
./capture_intervals port_mounts/persona-tina-g1-runtime/Scene.fscn /tmp/g1_frames 120
# 3. Validate:
FOREPLAY_PERSONA_CLOTH_FRAME_DIR=/tmp/cloth_frames G1_CAPTURE_DIR=/tmp/g1_frames \
  G1_OFFSETS_BIN=port_mounts/persona-tina-g1-runtime/g1_offsets.bin \
  cargo test -p foreplay-persona --release --lib garment_fit::tests::g1_derivative_player_capture_round_trip -- --ignored --nocapture
```

---

## 13. Round 13: first live-cloth slice (`garment_sim`, offline; partial gate)

**Code.** New `crates/foreplay-persona/src/garment_sim.rs` (1,430 lines at the Round-13 receipt; the Round-14 file was 1,663 lines — after the Round-15 export hooks/test 1,822 lines, SHA-256 `66b9d269…`; after the Round-17 test-helper edit it is 1,837 lines, SHA-256 `316e157b…` — see §15/§17) exported as `pub mod garment_sim` from `lib.rs`. It is offline only: no Player, renderer or runtime update loop calls it. The `ClothSimConfig` struct is the explicit toggle. No G1 (`garment_fit`/`garment_fit_glb`) code was changed. Artifacts: `port_mounts/persona-tina-g13-cloth-sim/g13_clip_full_receipt.json`, `g13_clip_sampled_receipt.json`, `g13_tuning_summary.json`.

**What the slice implements.**

- **Stored topology loader.** Reads the `CA_tt101` LOD0 collection from `persona-mc-tina-cloth-cpp-manifest.json` + `persona-mc-tina-cloth-cpp-data.bin` (manifest-driven block offsets): **3,474 sim vertices, 6,656 sim faces, 10,132 unique edges, 296 boundary edges, 9,836 interior edges, 9,836 opposite-vertex bend pairs, 5,184 render vertices**.
- **Weld / render map.** Chaos `render_indices` agree with this GLB top's faces (same face sets; triangle order differs) and all three TEXCOORD channels are exactly equal per index. The render→sim map is the nearest-sim-vertex map; all 3,474 sim vertices are hit, max Chaos render→sim distance 1.53e-7 m. Sim rest = mean of the G1 render rest over each weld group. G1's render rest has per-seam duplicate splits (mean 0.59 mm, max 4.81 mm); collapsing them loses shape (min area ratio 0.723), so the simulator keeps fixed `seam_residual = render_rest − sim_rest[map]` and adds it back in `render_positions()`. **With that residual the rest state is exactly the G1 render mesh**: measured worst clearance +0.483 mm, 0/0 overlap pairs, area ratio 0.877–1.194, min normal dot 0.981, stretch 1.0.
- **Constraints.** Structural distance per sim edge (stiff, or XPBD compliance) and an opposite-vertex distance bend per interior edge. XPBD-style projection; optional gravity, velocity damping, speed clamp, per-frame timestep. Defaults: `dt = 1/120 s`, `substeps = 4`, `iterations_per_substep = 1`, gravity `[0, −9.81, 0]`, clearance 0.7 mm, friction 0.30, bend compliance 2e-6, damping 0.01.
- **Contact.** Every sim vertex is queried with the shared `GarmentContactSurface::signed_closest` (the same unwelded head+body distance surface + welded classifier the audit uses). A violating vertex is pushed to the clearance target in the G1 direction convention; a `friction` fraction of its tangential displacement within the substep is removed. Optional `sample_polish_iterations` notes exist for triangle centroids/edge midpoints (default 0).
- **Not implemented:** self-collision and layers, stitch springs from the 2D patterns (the stored 3D state is already welded), pin anchors, wind, dihedral bend, CCD, render integration, Player wiring, fabric calibration.

**Measured gate (release, 121-frame wardrobe-fit clip, baseline head/body colliders).**

Best gate config: gravity **off** (contact-driven only), 8 substeps × 2 iterations, clearance 1.2 mm, friction 0.30, damping 0.01, bend comp 2e-6, stretch compliance 0.

| Frame set | Result |
| --- | --- |
| G1 field alone (static reference) | 121/121 pass: worst +0.486 mm (from §12) |
| Sim 0–500 ms (61 labels) | **all pass** — first failure is label 533 |
| Sim 7 sampled checkpoints (every 20th label) | **7/7 pass** (worst +0.287 mm, ratio 0.847–1.195, dot 0.625, 0 flips, 0/0 pairs) |
| **Sim full 121-frame gate** | **105/121 pass; 16 consecutive failures labels 533–658** |

Full-run numbers: worst signed **−0.456 mm**; head overlap pairs **0**, body overlap pairs **33**; flipped **0**; area ratio **0.841–1.195**; min normal dot **0.482**; max edge stretch **1.0322×**; **91,486** contact responses; **346.3 s** wall, single process (121 frames simulated + 121 full 31,808-sample measurements). Failure labels: 533, 542, 550, 558, 567, 575, 583, 592, 600, 608, 617, 625, 633, 642, 650, 658. The 7-checkpoint sample did **not** reveal them — the full per-frame measurement is the reported gate.

**Tuning (same clip; values from `g13_tuning_summary.json`).**

| profile | sampled result | full/partial |
| --- | --- | --- |
| 4×1, clearance 0.7 mm, gravity off | 5/7 checkpoints pass; worst −0.663 mm, 9 body pairs, stretch 1.0103 | not made full |
| 4×1, clearance 1.0 mm | 5/7; worst −0.369 mm, 4 body pairs | not made full |
| 4×1, clearance 1.2 mm | 6/7; worst −0.103 mm, 2 body pairs | not made full |
| 8×2, clearance 1.2 mm | 7/7 checkpoints; worst +0.287 mm | 105/121 full |
| 8×2, clearance 1.5 mm | first 79 frames: 19 fail, rest flips at label 0 | rejected |
| 8×2, clearance 1.2 mm + 1 sample polish/0.25 mm | first 79 frames: 15 fail, same window unresolved | rejected |
| 8×2, clearance 1.2 mm + 1 sample polish at 1.2 mm | overlaps cleared but area ratio collapsed to ~0.48 | rejected |

Gravity-on was not gated. After 5 static steps at 9.81 m/s² the slice is already unstable: worst −1.846 mm, 9/207 overlap pairs, ratio 0.505–1.326, 12 flips, stretch 1.2812. With gravity −2 m/s² and friction 1.0 it is near the gate at 5 steps (worst +0.027 mm, 0/0 pairs, ratio 0.865–1.197, stretch 1.044) — still below the 0.20 mm clearance gate. So the reported partial pass is a **contact-driven, zero-gravity** config, not a gravity-validated drape.

**What is simulated vs static.** Simulated: 3,474 sim vertex positions (10,132 stretch + 9,836 bend constraints, 4-8 substeps, per-vertex triangle-mesh contact with friction, 91,486 contact responses) over 121 frames. Static: the Baseline head/body colliders (they are the kinematically driven inputs, not simulated), the G1 rest shape and its fixed seam residual, and the reference gate numbers. No new independent motion clip was authored; the input is still the same 121-frame wardrobe-fit clip, so this round adds a live solver but not new independent clip evidence.

**Honest limits.** No full gate pass (16 frames fail). Main contact loop is vertex-only; sub-vertex samples (centroids/midpoints) are what the full gate catches. No self-collision/layers, pins, CCD, or fabric parameters; the seam detail is kept as a fixed residual rather than re-sewn. Runtime 346.3 s for 121 frames is a research slice, not a frame-cost claim. Not Chaos parity.

**Repro (release; ~6 min, measured here at 346.3 s).**

```sh
FOREPLAY_PERSONA_CLOTH_FRAME_DIR=/tmp/cloth_frames \
  G13_MEASURE_EVERY=1 G13_CLEARANCE_MM=1.2 G13_SUBSTEPS=8 G13_ITERS=2 \
  cargo test -p foreplay-persona --release --lib \
  garment_sim::tests::garment_sim_tina_clip_probe -- --ignored --nocapture
```

`cargo test -p foreplay-persona --lib garment_sim` also runs the 5 always-on unit tests (topology edge/bend counts, rest stationary, gravity stretch/bend, closed-box contact push, determinism). The two fixture probes are `#[ignore]`.

---

## 14. Round 14: seam-detail closure — 121/121 live-cloth gate pass

**Result.** With the same 8-substep × 2-iteration, clearance 1.2 mm, gravity-off, friction 0.30 profile and **seam-residual scale 0.55**, the full 121-frame, 31,808-sample gate passes: **121/121 frames**, worst signed **+0.289 mm**, area ratio **0.8102–1.1946**, min normal dot **0.4778**, **0 flips**, **0 head / 0 body overlap pairs**, max edge stretch **1.0322×**, 91,486 contact responses, 362.3 s (release). Frame 0 after its first step: worst +0.952 mm, ratio 0.818–1.194, dot 0.622, stretch 1.0205, 306 contact responses, 0/0 pairs. Receipt: `port_mounts/persona-tina-g13-cloth-sim/g13_r14_clip_full_receipt.json`; code SHA-256 `c3cd289a9e1537c5c3e902e1eb710320b4284a32950c96fe00a1a5e7a6654bf1` (1,663 lines).

**Diagnosis of the 16 failures.** In every failing frame (533–658 ms) there was exactly **one violating rendered vertex** and nothing else: centroid minimum stayed 0.73–0.78 mm (never below 0.20), midpoint minimum 0.27–0.49 mm, and the welded (sim) vertex minimum was **1.200 mm** on all frames. The culprit is the same vertex every time: rendered vertex **2895**, which shares sim vertex **1710** with rendered vertex 1473 (seam group size 2). The G1 seam residual is a symmetric pair, ±1.719 mm. After the sim the welded sim vertex is at 1.2 mm, but the inward duplicate's retained residual pulls it to −0.456 mm. So the main vertex contact solve was already working; the failure was entirely the fixed seam detail used by the sim→render mapping. (Diagnostic added to the clip probe: per-class minimum sign + worst-vertex residual/sim/group/degree.)

**Attempts (all measured, no hidden fallback):**

| attempt | result |
| --- | --- |
| targeted render-vertex polish, 2 passes to 0.25 mm | clearance fixed (worst 0.250 mm, 0/0 pairs) but local triangle area collapsed to **0.520** → 14 fails; rejected |
| clearance 1.3 mm | worse: 18 fails, including early frames at 67/75/83; rejected |
| clearance 1.5 mm | rest flips (Round 13); rejected |
| sub-vertex sample polish at 1.2 mm | area 0.48; rejected (Round 13) |
| **seam-residual scale 0.55** | **121/121 pass**, worst +0.289 mm, ratio 0.810–1.195, dot 0.478, 0 flips, 0/0 pairs |

**What the fix is (honest classification).** The sim positions, constraints and contact solve are unchanged. The change is in the sim→render mapping: the fixed G1 seam residual is scaled by 0.55 (both mirrored seam duplicates symmetric; 1.719 mm → 0.945 mm). The threshold is narrow: at the worst frame the inner duplicate is 1.2 mm − 1.649 mm·s, so s must be ≤0.606 for the +0.20 mm gate; 0.55 leaves +0.289 mm. This is a **representation-level band-aid for the residual-induced penetration**, not a new contact solver improvement and not a fallback to G1 offsets. It also reduces the accepted seam detail (rest area ratio falls from 0.877 to ~0.818), but the gate still passes and the original G1 artifact/receipts are untouched. G1 code (`garment_fit`, `garment_fit_glb`) was not modified; G1's 121-frame and nine-frame gates remain as recorded in §11–§12.

**Independent clip / motion fixture.** None added. The Round-12 scan found all 10 local Tina Character.glb files contain only the same three clips (or forearm+neck subset); no independent garment-stressing clip exists. The only other pose, `Persona neck check`, touches 175 top vertices (≤1.89 mm) and had a pre-existing head-weld degeneracy beyond 167 ms. Authoring a new clip was judged not realistic in this round; the 121-frame evidence is still the same wardrobe-fit clip (not independent motion evidence).

**Repro.**

```sh
FOREPLAY_PERSONA_CLOTH_FRAME_DIR=/tmp/cloth_frames \
  G13_MEASURE_EVERY=1 G13_CLEARANCE_MM=1.2 G13_SUBSTEPS=8 G13_ITERS=2 \
  G13_SEAM_SCALE=0.55 \
  cargo test -p foreplay-persona --release --lib \
  garment_sim::tests::garment_sim_tina_clip_probe -- --ignored --nocapture
```

The optional `G13_STATE_OUT`/`G13_STATE_IN` + `G13_START_INDEX` hooks are test-only bounded-replay helpers: a snapshot after index 63 (525 ms) reproduces the failure window without replaying 0–525 ms. They are not used by the production path. `G13_DIAG=1` prints the per-sample-class diagnostic.

---

## 15. Round 15: opt-in Player cloth playback — 121/121 Player-capture gate pass

**Files after Round 15.** `garment_sim.rs` was 1,822 lines, SHA-256 `66b9d2694120ecae5fa5540cdb7baa9d2bf60ea40d2fa62dfd87ed9c204e0e9e` (after Round-17 test-helper edit: 1,837 lines, SHA-256 `316e157bd39d95c45bed082403b3b8cbf938171f85313d90d8b5c27ee8b00a85`).

**What changed (Player).** `foreplay-player` now has a small opt-in precomputed-playback path:

- New `crates/foreplay-player/src/portable_persona/cloth_playback.rs` (206 lines, SHA-256 `4481884e…`) parses an `FPCLOTH1` sidecar, linearly interpolates its world-space offset field, and applies it to one validated draw (`HardwareDrawItem3D`) through the node transform.
- `portable_persona.rs` has an optional `cloth_playback` field on `PersonaInstance`. `load_instance` reads a scene-node property **`persona_cloth_playback = "g1_cloth_playback.fpcloth"`** (scene-relative) and validates the header's draw index, source pair and vertex count against the staged character; `draws()` calls `ClothPlayback::apply` after skinning/deform and before the model matrix is attached.
- **No property → default path unchanged.** The original `Scene.fscn` still captures 121/121 frames bit-identical to the pre-change G1 capture after this Player change. New `Scene-cloth-playback.fscn` is the only scene that opts in (adds one property line).

**Sidecar.** `g1_cloth_playback.fpcloth`, 7,527,200 bytes, SHA-256 `18fc184d…`: header `FPCLOTH1`, frames 121, vertices 5184, **draw index 8**, source `(1188, 0)`, fps 120. Data: 121 × 5184 × 3 f32 world/capture-space displacement offsets relative to the static G1 capture top. Max offset 6.271 mm, mean 0.852 mm, all 121 frames non-zero. These offsets were exported by the Round-14 passing sim run (seam scale 0.55) with the `G13_PLAYBACK_OUT` hook; no new solve.

**Player capture verification (release code, debug-build capture helper).** The unchanged `capture_intervals.rs` was recompiled against the new Player lib and run on `Scene-cloth-playback.fscn` at 120 intervals: **121 frames in 33.5 s**. Measured:

- captured top = static G1 capture top + exported offset within **1.19e-7 m** max; top differs from static in 121/121;
- non-top draws equal static in **363/363** (head/body/shorts unchanged); topology unchanged;
- full 31,808-sample gate measured on these **Player playback capture** frames: **121/121 pass**, worst **+0.28914 mm**, area ratio **0.81025–1.19461**, min dot **0.47776**, 0 flips, 0/0 overlap pairs (138.6 s for the 121-frame measurement);
- default `Scene.fscn` capture (no property) = pre-change G1 capture for 121/121 frames (byte-equal via the helper's positions+indices; exact draw compares).

This proves the opt-in Player path: offline simulated offsets → FPCLOTH1 → `PersonaClipPreview::kinematic_frame_at` → same capture helper → full gate. **What is simulated vs playback:** the 3,474-vertex XPBD stretch+bend/contact field was solved offline (Round 14, 91,486 contact responses, 362.3 s); the Player path only reads 7.5 MB of precomputed per-frame offsets and interpolates them (no runtime contact solver, constraints or collision). This is a precomputed playback/derivative, not live simulation in Player. No Chaos-parity claim; only this top and clip are covered.

**Tests.** Two always-on unit tests in `cloth_playback.rs` (FPCLOTH1 parse + interpolation, malformed rejection). New ignored fixture test `garment_sim::tests::garment_sim_player_playback_capture_gate` measures the Player playback capture with `measure_garment_contact` (receipt `g15_playback_capture_gate_receipt.json`). Existing player tests unaffected; `cargo test -p foreplay-player --lib cloth_playback` passes (2). `cargo test -p foreplay-persona --lib` = 250 passed, 7 ignored.

**Artifacts (port_mounts/persona-tina-g1-runtime/).** `g1_cloth_playback.fpcloth`, `Scene-cloth-playback.fscn`, `g15_playback_capture_gate_receipt.json`, `g15_player_playback_receipt.json`, `G15 Playback Capture Frames.tar.zst` (241,199,166 bytes, SHA-256 `3b9b4173…`). Original `Scene.fscn`, `Tina.persona.json`, `Character.glb` unchanged.

**Repro.**

```sh
# 1. capture with the opt-in scene (helper compiled against current foreplay-player)
capture_intervals port_mounts/persona-tina-g1-runtime/Scene-cloth-playback.fscn /tmp/g15_playback_frames 120
# 2. measure the capture
FOREPLAY_PERSONA_CLOTH_FRAME_DIR=/tmp/cloth_frames \
  G15_PLAYBACK_CAPTURE_DIR=/tmp/g15_playback_frames \
  cargo test -p foreplay-persona --release --lib \
  garment_sim::tests::garment_sim_player_playback_capture_gate -- --ignored --nocapture
```

**Limits.** Playback is a fixed 121-frame 120 fps field for this one clip/top; it does not generalize to new motion; no claim of runtime sim or of independent-clip evidence. Normals remain the G1 derivative normals (positions-only playback). If the clip time is outside 0..1 s the field clamps; interpolation is linear between sampled frames.

---

## 16. Round 16: gravity-on stability — 121/121 gravity-on gate pass

**Result.** With **gravity −9.81 m/s², 16 substeps × 2 iterations, clearance 1.2 mm, friction 1.0, damping 0.5, seam-residual scale 0.55**, the full 121-frame, 31,808-sample gate passes: **121/121**, worst signed **+0.302 mm**, area ratio **0.808–1.196**, min normal dot **0.0946**, **0 flips**, **0 head / 0 body overlap pairs**, max edge stretch **1.0847×**, **1,322,034 contact responses**, **417.5 s** release. Receipt: `port_mounts/persona-tina-g13-cloth-sim/g16_gravity_on_receipt.json`; boundary table: `g16_gravity_boundary.json`. No code change was needed (the config/env hooks already existed); the gravity-off 121/121 gate config is unchanged and still passes.

**Boundary / before-after (all: seam residual scale 0.55, clearance 1.2 mm, same clip).**

| full-gravity profile | measured | outcome |
| --- | --- | --- |
| 8×2, damping .01, friction .3 (baseline gravity-off profile + gravity) | through index 10: worst −.208 mm, ratio .403–1.201, 154 flips, 40 body pairs, stretch 1.1298 | **first fail label 25**; 8/11 fail |
| 16×2, damping .01, friction .3 | through index 10: worst −.068 mm, ratio .784–1.194, 32 flips, 3 body pairs, stretch 1.0502 | still fails (label 25) |
| 8×2, damping .5, friction 1.0 | through index 40: worst +.253 mm, ratio .643–1.197, 0 flips/pairs, stretch 1.1684 | first fail **label 158** (area ratio .7979); 22/41 fail |
| 8×2, damping .8, friction 1.0 | through index 40: worst +.377 mm, ratio .646–1.197, 0 flips/pairs, stretch 1.1209 | first fail **label 192** (area .7953); 18/41 fail |
| 16×2, damping .5, friction 1.0 | through index 40: worst +.431 mm, ratio .810–1.196, 0 flips/pairs, stretch 1.0691 | 0/41 fail → **full 121 pass** |

**Classification.** The fix is a **safe-step + friction/damping configuration change**: doubling substeps to 16 and setting friction 1.0 / damping 0.5. No contact-geometry or constitutive change. It is a robustness improvement under this clip, not a physical validation: friction 1.0 (full tangential sticking) and 0.5 per-frame damping are strong and the motion is visibly over-damped; it should be treated as a safe configuration point, not a calibrated fabric model. Higher damping alone only delays the area-ratio collapse; extra substeps are what carry it past 333 ms to the full clip.

**Not attempted this round:** self-collision / layer handling, and a synthetic independent pose clip (none exists; see §14). No Player default change; the Round-15 opt-in playback path and its gate are unaffected. No Chaos claim.

---

## 17. Round 17: synthetic shoulder clip — independent motion fixture

**The fixture.** New folder `port_mounts/persona-tina-g17-synthetic-clip/` contains both a baseline and a G1-derivative GLB with one added animation, authored here from the skeleton only:

- Animation **`Persona synthetic shoulder torso check`**, 1.0 s, 17 keys (linearly interpolated).
- Channel: `clavicle_l` rotation (node 13). `q(t) = q_rest · axis_angle_z(16° · sin(π t))`, using only that node's rest quaternion. No external/reference motion is read.
- `scripts/build_persona_shoulder_torso_clip.py` appends the animation accessors/bufferViews, rebuilds the GLB, and is included for reproducibility (defaults clavicle 16°, spine 0°).
- `Character-baseline.glb` (`88801b0c…`, 82,631,608 B), `Character-g1.glb` (`5c90090b…`, 82,631,648 B); documents `Tina-baseline.persona.json`, `Tina-g1.persona.json`; scenes `Scene-baseline.fscn`, `Scene-g1.fscn` (clip = synthetic clip). Original wardrobe-clip GLBs/scenes/receipts were not modified, so the previously recorded gates remain valid.

**Motion actually stresses the top.** Baseline Player capture (existing capture helper, 120 intervals): max top displacement **15.08 mm** at 500 ms, vs 7.56 mm for the wardrobe clip. Every frame differs; the peak is the shoulder swing.

**First attempt rejected.** clavicle_l 24° + spine_03 8° moved the top 65.96 mm but broke the pre-existing 1e-5 m welded head/body classifier on many frames (`DegenerateWeldTriangle` at triangle 755/24684), so it was not usable for the contact audit. Shoulder-only 16°/spine 0° avoids that: all 121 frames classify and both captures succeed.

**Validation on the synthetic clip** (same kernels as §10–§16):

| test | result |
| --- | --- |
| Static G1 derivative, all 121 frames, full 31,808-sample gate | **121/121 pass** — worst **+0.486 mm**, ratio **0.877–1.194**, min dot 0.981, 0 flips, 0/0 pairs; top changed 121/121, non-top same 363/363; 142.8 s |
| Gravity-on cloth (same profile as §16: −9.81, 16×2, clearance 1.2, friction 1.0, damping 0.5, seam .55) | **45/121 fail**, labels 317–683; worst **+0.295 mm**, ratio **0.628–1.355**, min dot 0.023, 0 flips, 0/0 pairs, max edge stretch **1.1977**, 1,430,071 contact responses, 568.7 s |

So the accepted static fit is robust to this independent shoulder motion, but the Round-16 gravity-on configuration does **not** generalize to it: clearance and overlaps remain clean, while area ratio and orientation drift (>1.35 ratio and dot near 0) failing from 317 ms. No gravity-on re-tuning was attempted in this round.

**Round-17 code.** Only the `garment_sim.rs` test helpers changed (fallible collider builder so a degenerate weld is reported, not panicked). File is 1,837 lines, SHA-256 `316e157bd39d95c45bed082403b3b8cbf938171f85313d90d8b5c27ee8b00a85`.

**Artifacts.** `g17_synthetic_clip_receipt.json`, `g17_static_gate_receipt.json` (transcribed from the gate console), `g17_gravity_on_receipt.json` (G13_RECEIPT_OUT). No self-collision/layer work this round; no Player code/default change. No Chaos claim.

---

## 18. Round 18: synthetic-clip gravity-on boundary — no bounded profile closes it

**Goal.** Close the Round-17 synthetic shoulder-clip gravity-on failure (45/121 fail, first label 317, ratio .628–1.355, dot .023, 0 flips/pairs) by tuning only safe-step/damping/friction.

**Method.** A state was saved at index 30 (label 250, before the first failure) from the Round-17 profile (16×2, damping .5, friction 1.0, seam .55, clearance 1.2, gravity −9.81). Variants resumed at index 31 and were measured through index 40 (labels 258–333), a ~34 s window (16×2). This was exploratory only: a changed friction from this inherited state is not the same trajectory as a from-the-start run, as the full run below proves.

**Boundary from the index-30 state (labels 258–333):**

| change from R17 profile | result | worst mm | ratio | dot | flips | stretch |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| R17 profile reference (full run) | 45/121 fail, from label 317 | .295 | .628–1.355 | .023 | 0 | 1.1977 |
| damping .8 / .9 | 3 / 3 | .303 / .319 | .747–1.303 | .178 | 0 | 1.1495 |
| 24 substeps | 2 (325,333) | .304 | .782–1.312 | .178 | 0 | 1.1496 |
| 16×4 iterations | 3 | .303 | .745–1.301 | .177 | 0 | 1.1495 |
| friction .3 / .4 / .5 | 1 / 3 / 1 | .287/.289/.303 | .826–1.284 / .841–1.283 / .834–1.283 | −.067/−.694/−.472 | 6/6/2 | 1.035/1.033/1.037 |
| friction .6 / .7 | 0 / 0 | .303 | .829–1.283 / .833–1.283 | .403 / .221 | 0 | 1.040 / 1.043 |

**Full run from the start at friction 0.6: FAIL, and worse.** 110/121 fail, first label **92**, last 1000; worst **−0.103 mm**, ratio **.469–1.344**, min dot **−.999**, **882 flips**, head 0 / body 14 overlap pairs, stretch 1.0577, 2,235,674 contacts, 482.7 s. Only 11/121 pass. So the snapshot-window success at friction .6 does not generalize—changing friction changes the whole trajectory (it fails from label 92, before the original failure point).

**Conclusion.** No bounded safe-step/damping/friction profile was found that passes the full gravity-on synthetic-clip gate from the start. The failure remains 45/121 at the Round-17 profile; higher damping and extra iterations do nothing, 24 substeps helps only slightly, low friction trades area failure for flips, and mid friction looked good only on an inherited sub-horizon state. No code or defaults changed this round, so the original-clip 121/121 gates and the static G1 results are unchanged (not rerun). Self-collision/layer work was not attempted (tuning took the round). No Chaos claim.

**Artifacts.** `port_mounts/persona-tina-g17-synthetic-clip/g18_gravity_boundary.json`, `g18_synth_gravity_fric06_receipt.json`.

---

## 19. Round 19: self-collision analysis + optional triangle-area projection (partial, rejected)

**Failing geometry, not self-contact.** At the Round-17 failure state (index 38 / label 317, reconstructed with the true G1 weld-group rest), only 1 of 6,656 sim triangles has area ratio below 0.8 — the worst is triangle 6469, ratio **0.7595**, centroid (-0.082, 1.396, -0.058) at the left shoulder. Max sim edge stretch is 1.1366 and max vertex displacement 13.42 mm. A vertex-to-non-incident-triangle proximity sweep shows **no increase in self-proximity** at the failing state: rest min 2.07e-6 m, count <0.5 mm 2,152; state 38 min 6.29e-6 m, count <0.5 mm 2,002 (counts <1 mm 2,931→2,905). **A self-contact broadphase is not the useful lever for this failure and was not implemented**; the failure is shoulder area compression, not self-fold.

**Instead: optional PBD triangle-area projection.** Added off-by-default `ClothSimConfig.area_stiffness` (0.0) and `area_iterations` (1). Each constraint iteration accumulates the area gradient `∂A/∂p = ½ (b−c)×n̂` etc. (Jacobi, all three vertices), correction `−stiffness·(A−A_rest)/Σ|∇A|² · ∇A`. Probe env `G19_AREA_STIFFNESS` / `G19_AREA_ITERS`; unit test `area_stiffness_restores_compressed_quad_area`. Default is unchanged (off).

**Measured (synthetic gravity-on, same R17 profile: 16×2, damping .5, friction 1.0, clearance 1.2, seam .55, −9.81):**

| run | result |
| --- | --- |
| no area projection (R17) | **45/121 fail**, first label 317, worst .295, ratio .628–1.355, dot .023, 0 flips/pairs, stretch 1.1977 |
| snapshot 31→40, stiffness .25 / .5 / 1.0 | 2 / 1 / **0** fails; at 1.0 ratio .807–1.279, dot .180, 0 flips |
| snapshot 31→40, stiffness 1.0 with 2 / 4 / 8 sweeps | 10 / 10 / 10 fails; flips 119 / 2,894 / 3,320 — blows up, not viable |
| **full from start, stiffness 1.0, 1 sweep** | **37/121 fail**, first label 350 (last 650); worst **.29575**, ratio **.738–1.340**, dot .0631, 0 flips, 0/0 pairs, stretch 1.2009, 1,424,595 contacts, 567.0 s |
| **original clip, same area 1.0** | **19/121 fail**, first 833; 50 flips, dot **−.237**, ratio .808–1.303, worst .3016, stretch 1.1354, 542.5 s |

So area projection gives a real but insufficient synthetic gain (45→37 fails, first fail 317→350, worst ratio .628→.738) **and breaks the original gravity-on 121/121 gate**. It is rejected; `area_stiffness` stays default 0 and no default Player/engine behaviour changed. The original-clip gate and static G1 were not otherwise touched; no new default path or receipts for a passing area profile exist. No Chaos claim.

**Artifacts.** `port_mounts/persona-tina-g17-synthetic-clip/g19_area_projection_boundary.json`, `g19_area_projection_synthetic_receipt.json`, `g19_area_projection_original_receipt.json`. Code: `garment_sim.rs` now 1,947 lines, SHA-256 `6dee4f21…`.

---

## 20. Round 20: lower/adaptive area stiffness — no candidate

**Lower stiffness, full gate.** With the Round-17 gravity-on profile and the Round-19 area projection (1 sweep) at **area_stiffness 0.5**, the full synthetic gate is still **41/121 fail** (first 333, last 667), worst 0.29517 mm, ratio 0.6866–1.3373, dot 0.0261, 0 flips, 0/0 pairs, stretch 1.19928, 1,409,201 contacts, 725.8 s. That is less gain than stiffness 1.0 (37 fails, first 350, ratio .738–1.340) and still no pass. Snapshot 31→40 lower-stiffness order was .25→2 fails, .5→1, 1.0→0, so lowering does not help. (Stiffness 1.0 already breaks the original gate: 19 fails, 50 flips — §19.)

**Adaptive band guard (new knob).** Added `ClothSimConfig.area_guard_min` (default **0.0** = old Round-19 full projection): if >0, only triangles below `guard × rest area` are lifted toward the guard. Env `G20_AREA_GUARD`. From the same state30 snapshot, 31→40: guard .82 and .90 at 1 sweep each still fail the same 3 labels (317/325/333, ratio .748–1.303, dot .178); the same with 2 sweeps still 3 fails. No benefit over no area. So this adaptive form does not fix the compression without the full 1.0 projection, and the full projection breaks the original gate.

**Boundary summary.** Triangle-area projection cannot close the synthetic gate in any tested setting: .25/.5/1.0 window gains and .5/1.0 full runs remain failing; guards .82/.90 do nothing; multiple sweeps blow up (Round 19: 2/4/8 sweeps → 10/10/10 fails, flips up to 3,320). All defaults stay off/unchanged (`area_stiffness 0.0`, `area_iterations 1`, `area_guard_min 0.0`); original gates and static G1 intact only because the new path is opt-in. No Player default changes. No Chaos claim.

**Artifacts.** `port_mounts/persona-tina-g17-synthetic-clip/g20_area_stiffness_boundary.json`, `g20_synth_area05_receipt.json`. `garment_sim.rs` 1,965 lines, SHA-256 `9a0f5c34…`.

---

## 21. Round 21: edge strain limiting — different structural direction, still no candidate

**New bounded solver pass (off by default).** `ClothSimConfig.strain_limit_min_ratio` / `strain_limit_max_ratio` (0 = off), `strain_limit_iterations` (1), applied after contacts each constraint iteration: for every edge, if its length is outside `[min·rest, max·rest]`, push both endpoints apart/together (Gauss-Seidel, deterministic edge order). New report field `strain_limit_responses`. Env `G21_STRAIN_MIN/MAX/ITERS`; unit test `strain_limit_clamps_compressed_quad_edges`. Defaults all off/unchanged.

**Window (state30 snapshot, 31→40):** min .85 → 3 fails; min .90 → 3 fails (both similar to baseline); **min .95 → 0 fails** (ratio .845–1.306, dot .178, stretch 1.1211). Tight upper bounds .95/1.10, .95/1.15 and .93/1.15 also pass the window.

**Full synthetic gravity-on gate:**

| profile | result |
| --- | --- |
| baseline (no strain limit, R17) | 45/121 fail, first 317, ratio .628–1.355, dot .023, 0 flips, stretch 1.1977 |
| **strain min .95 / max 1.2** | **33/121 fail**, first 367, last 633; worst .29574, ratio **.816–1.357**, dot −.0197, **33 flips**, 0/0 pairs, stretch 1.1732, 1,452,098 contacts, 686.5 s |
| **strain min .95 / max 1.1** | **33/121 fail**, first 367, last 633; worst .29574, ratio **.816–1.359**, dot −.0213, **36 flips**, 0/0 pairs, stretch 1.1001, 1,450,516 contacts, 634.8 s |

So strain limiting is a real structural gain for the minimum area (0.628→0.816, failures 45→33) but introduces 33–36 flipped triangles and still exceeds the maximum area bound (1.357–1.359 vs 1.35). Not a pass.

**Original gate with strain limiting:** not run — the synthetic candidate already fails and defaults stay off. Original 121/121 gates and static G1 remain as recorded. Defaults unchanged (no Player defaults). No self-collision (not useful per §19). No Chaos claim.

**Artifacts.** `port_mounts/persona-tina-g17-synthetic-clip/g21_strain_limit_boundary.json`, `g21_strain_limit_synthetic_95_120_receipt.json`, `g21_strain_limit_synthetic_95_110_receipt.json`. `garment_sim.rs` 2,067 lines, SHA-256 `c688a5aeeb7ff00626340180c7bfccf29cab2528d60d31b24a11b763e0aa73d1`.

---

## 22. Round 22: strain limiter ordering/iterations + light area cap — still no pass

**Window (state30, 31→40) all pass:** strain .95/1.2 with `strain_limit_iterations=2` → 0 fails, ratio .845–1.306, dot .178, stretch 1.1214; strain .95/1.2 + area_stiffness .25 → 0 fails, ratio .848–1.291, dot .179, stretch 1.1163; same with area .5 → 0 fails, ratio .849–1.277. Light area cap tightens the window.

**Full synthetic gate, strain .95/1.2 (1 sweep) + area_stiffness .25 (1 sweep) — the one full candidate this round:** **35/121 fail**, first **358**, last 642; worst **.29461 mm**, ratio **.8161–1.3436**, dot **−.0369**, **35 flips**, 0/0 pairs, stretch 1.1588, 1,406,460 contacts, 790.8 s. It does bring max area under 1.35 (1.357→1.344) and window ratio tighter, but flips rise (33→35) and frames fail from 358 (strain-only 367). Not a pass, not better than strain-only 33 fails. No further full sweeps.

**Static / user-facing sanity.** At clip t=0 (static rest) the G1 gate is clean: worst +0.486 mm, ratio .877–1.194, dot .981, 0 flips, 0/0 overlap pairs — no top-inside signal. No true user-facing gait clip was available/tested; only the static frame.

**Boundary.** Strain alone = 33 fail/33 flips at 367; + light area = 35 fail/35 flips at 358; strain iterations 2 was window-clean but not full-run. No candidate preserving the original gate; original gate with candidate not run (defaults off). Defaults unchanged (`strain_limit_*` 0/0/1, `area_stiffness` 0). No Player default changes; no Chaos claim.

**Artifacts.** `port_mounts/persona-tina-g17-synthetic-clip/g22_strain_area_boundary.json`, `g22_strain_area025_receipt.json`. `garment_sim.rs` 2,067 lines, SHA-256 `c688a5aeeb7ff00626340180c7bfccf29cab2528d60d31b24a11b763e0aa73d1`.

---

## 23. References (links used above)

**Local evidence**
- [tina-upper-strap-fit.md](../tina-upper-strap-fit.md) · [player-body-controls.md](../player-body-controls.md) · [mhpkg-cloth-cpp-findings.md](../mhpkg-cloth-cpp-findings.md) · [mhpkg-visual-board.md](../mhpkg-visual-board.md) · [authored-wardrobe-import.md](../authored-wardrobe-import.md) · [super-persona-status.md](../super-persona-status.md) · [super-persona-gap-audit.md](../super-persona-gap-audit.md) · [mhr-motion-studies.md](../mhr-motion-studies.md) · [mhr-studio-shorts.md](../mhr-studio-shorts.md) · [secondary-motion-research.md](../secondary-motion-research.md) · [secondary-motion-cloth-patch.md](../secondary-motion-cloth-patch.md)
- Code: [`garment_cloth.rs`](../../../crates/foreplay-persona/src/garment_cloth.rs) · [`body_controls.rs`](../../../crates/foreplay-persona/src/body_controls.rs) · [`trimesh_convex.rs`](../../../crates/foreplay-physics/src/trimesh_convex.rs) · [`persona_cloth.rs`](../../../crates/foreplay-physics/src/persona_cloth.rs) · [`portable_persona/glb.rs`](../../../crates/foreplay-player/src/portable_persona/glb.rs)
- Data: `port_mounts/persona-tina-whole-skin-fit/` (`Winner.json`, `winner.npy`, `Native Verification.json`, `Nine Frame Signed Clearance.json`, `121 Frame Contact.json`, `Player Draw Frames.tar.zst`); `port_mounts/persona-mc-tina-cloth-cpp-{manifest.json,data.bin}`; [probe receipt](cloth-research-probes.json).

**Vendor docs (study only)**
- Houdini Vellum: [overview](https://www.sidefx.com/docs/houdini/vellum/overview.html) · [paneling and draping](https://www.sidefx.com/docs/houdini/vellum/paneling_draping.html) · [cloth simulation](https://www.sidefx.com/docs/houdini/vellum/clothsimulation.html) · [Vellum Solver](https://www.sidefx.com/docs/houdini/nodes/dop/vellumsolver.html) · [Vellum Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html) · [Vellum attributes](https://www.sidefx.com/docs/houdini/vellum/vellumattributes.html) · [Vellum Attach Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumattachconstraints.html) · [VDB collisions](https://www.sidefx.com/docs/houdini/vellum/vdbcollisions.html) · [Vellum Drape](https://www.sidefx.com/docs/houdini/nodes/sop/vellumdrape.html) · [Vellum I/O](https://www.sidefx.com/docs/houdini/nodes/sop/vellumio.html) · [Pressure](https://www.sidefx.com/docs/houdini/vellum/pressure.html) · [low/high res cloth](https://www.sidefx.com/docs/houdini/vellum/lowreshighres.html)
- Blender: [cloth shape setting (sewing springs)](https://docs.blender.org/manual/en/latest/physics/cloth/settings/shape.html) · [cloth collisions](https://docs.blender.org/manual/en/latest/physics/cloth/settings/collisions.html) · [Cloth manual index](https://docs.blender.org/manual/en/latest/physics/cloth/index.html) · [Shrinkwrap](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/shrinkwrap.html) · [Surface Deform](https://docs.blender.org/manual/en/latest/modeling/modifiers/deform/surface_deform.html) · [source cloth.cc (GPL)](https://github.com/blender/blender/blob/main/source/blender/blenkernel/intern/cloth.cc) · [implicit.c](https://projects.blender.org/blender/blender/src/commit/69e6894b15271884623ea6f56ead06db83acbe99/source/blender/blenkernel/intern/implicit.c)
- Marvelous Designer: [Manual — Auto Fitting / Re-Target Draping](https://www.marvelousdesigner.com/en-sg/manuals/articles/47358335130649) · [Manuals](https://www.marvelousdesigner.com/en-sg/manuals)

**Papers**
- XPBD ([PDF](https://mmacklin.com/xpbd.pdf), DOI 10.1145/2994258.2994272) · [Small Steps](https://mmacklin.com/smallsteps.pdf) (DOI 10.1145/3309486.3340247) · [PBD 2007](https://dl.acm.org/doi/10.1016/j.jvcir.2007.01.005) · [Detailed Rigid Body XPBD 2020](https://dl.acm.org/doi/10.1111/cgf.14105)
- [Projective Dynamics (Bouaziz et al. 2014)](https://www.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.pdf) · [Subspace-Preconditioned GPU PD with Contact](https://history.siggraph.org/learning/subspace-preconditioned-gpu-projective-dynamics-with-contact-for-cloth-simulation-by-li-fang-wang-lan-yang-et-al/) · [Vertex Block Descent](https://doi.org/10.1145/3658179) · [IPC](https://ipc-sim.github.io/) · [DiffCloth](https://dl.acm.org/doi/10.1145/3527660)
- [Provot 1995 strain limiting](https://graphicsinterface.org/wp-content/uploads/gi1995-17.pdf) · [Bridson, Fedkiw & Anderson 2002](https://history.siggraph.org/learning/robust-treatment-of-collisions-contact-and-friction-for-cloth-animation-by-bridson-fedkiw-and-anderson/) · [Bridson, Marino & Fedkiw 2003](https://graphics.stanford.edu/papers/cloth2003/) · [Discrete shells](https://dl.acm.org/doi/10.5555/846276.846284) · [Quadratic bending](http://www.cs.columbia.edu/cg/pdfs/9_QuadBend.pdf)
- [Pose Space Deformation](https://history.siggraph.org/learning/pose-space-deformation-a-unified-approach-to-shape-interpolation-and-skeleton-driven-deformation-by-lewis-cordner-and-fong/) · [ARAP](https://igl.ethz.ch/projects/ARAP/arap_web.pdf) · [DrapeNet](https://openaccess.thecvf.com/content/CVPR2023/html/De_Luigi_DrapeNet_Garment_Generation_and_Self-Supervised_Draping_CVPR_2023_paper.html) · [HOOD](https://openaccess.thecvf.com/content/CVPR2023/papers/Grigorev_HOOD_Hierarchical_Graphs_for_Generalized_Modelling_of_Clothing_Dynamics_CVPR_2023_paper.pdf) · [Dress Anyone](https://dl.acm.org/doi/10.1145/3747858)

**Code / licences**
- MIT: [PositionBasedDynamics](https://github.com/InteractiveComputerGraphics/PositionBasedDynamics) · [ipc-toolkit](https://github.com/ipc-sim/ipc-toolkit) · [ClothDD](https://github.com/colingalbraith/ClothDD) · [GarmentCode](https://github.com/maria-korosteleva/GarmentCode) · [xatlas](https://github.com/jpcy/xatlas)
- Apache-2.0: [Codim-IPC](https://github.com/ipc-sim/Codim-IPC) · [three-drape](https://github.com/serdarozturk/three-drape) · [NVIDIA Warp](https://github.com/NVIDIA/warp) · [Newton](https://github.com/newton-physics/newton)
- Restricted/study only: [NvCloth](https://github.com/nvidiagameworks/nvcloth) (NVIDIA Source Code License) · [NVIDIA FleX](https://developer.nvidia.com/flex) (NVIDIA Source Code License) · [DrapeNet](https://github.com/liren2515/DrapeNet) (GPL-3.0) · Blender (GPL) · Houdini/Marvelous/Chaos Cloth (commercial / UE licence).
