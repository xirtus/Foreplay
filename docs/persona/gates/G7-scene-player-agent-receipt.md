# G7 — Scene / Player / Agent — round 57 criterion/source clarification receipt

- **Spec:** [super-persona.md §5 G7](../super-persona.md#g7--scene--player--agent).
- **Attempted:** 2026-12-22T08:20:13Z; recorded 08:27:00Z.
- **Result:** **G7 still FAIL — 3 PASS / 1 FAIL** (gate unchanged). G7-1 PASS, G7-3 PASS, G7-4 PASS; G7-2 FAIL. No candidate; no G8. G6 remains FAIL 2/4.
- **Snapshot:** HEAD `e0fb57b28b0dea11de1fcb02228cccce613817a3`, clean-tree digest `2f0008cec7b46332b3892327c3649aabccdb5844f965ea9311397962cb1348e0` at 08:22:57Z (5,395 files / 941,463,964 B). Three unrelated dirty files excluded. Prior: [round 56](G7-scene-player-agent-receipt-round56.md).
- **G7-2 criteria:** [G7-2-acceptance-criteria.md](G7-2-acceptance-criteria.md).

## G7-1 / G7-3 / G7-4 — PASS (retained)

- G7-1: full Studio placement→save/reopen→delete+undo→Player reload lifecycle proof.
- G7-3: UDP loopback SuperPersona OSC using shared selection token and same
  CAS/facade; stale/wrong-token rejects; Studio-visible undo proof.
- G7-4: provider capability grant/revoke before transport + fresh-process
  mid-job restart reconciliation/no duplicate cost/no token logging.

## G7-2 — FAIL (criterion clarified; actual-distance evidence still absent)

**Ruling:** a predeclared, distance-scaled no-visible-gap comparison **can
suffice**, and **shared non-groom draws are allowed**. G7-2 says transitions
must *preserve* identity, skin, groom and cloth with no visible gap; it does
**not** require a separate alternate body/cloth mesh or impostor billboard.
At least one genuine tier-differentiated delta must exist — the measured
authored-groom budget ladder (68,005→34,002→17,001→0 curves; segments
6,094,372→3,047,218→1,523,620→0) satisfies that. Shared body/skin/cloth/tissue
draws must be reported as invariant, not counted as LOD reduction.

**Required evidence (full contract in [G7-2-acceptance-criteria.md](G7-2-acceptance-criteria.md)):**

1. generic published-revision Player path and actual distance thresholds
   (`<6 / <18 / <45 / ≥45 m`), tier assignment at both sides of boundaries;
2. per-tier actual delta (groom budget/segments/bytes) plus invariant proof
   for shared body/skin/cloth/tissue draws and revision/controls/cloth state;
3. a **machine-readable tolerance contract committed before capture**: actual
   shipping resolution/FOV/camera, same-frame adjacent-tier comparisons at
   actual tier distances and boundary distances, numeric per-tier thresholds
   for full-character silhouette IoU/symmetric difference, uncovered gap/hole
   pixels, non-LOD color delta and boundary-crossing pop;
4. **GPU** no-visible-gap receipts (CPU SoftwareFallback fills clear colour and
   does not rasterize Persona; headless defaults HeroLod0 — report only);
5. not acceptable: current fixed 512² close-view only, hair-mask IoU
   .904/.818/0 vs hero with **no declared tolerance**, no actual-distance
   comparison, no boundary-pop test.

Suggested contract defaults (proposal, not a spec number): silhouette IoU ≥.99
vs previous tier at nearest utility distance; no connected uncovered hole
>2×2 px at shipping viewport and total hole area ≤.05% character mask; no
>8/255 channel change outside hair/LOD region; no boundary-crossing
cluster >2×2 px. Thresholds must be predeclared and applied symmetrically.

**Smallest remaining:** produce the predeclared actual-distance GPU capture
and metric receipt above; do not block on body/cloth alternate meshes or an
impostor proxy unless the distance evidence shows a visible hole that requires
one.

## Limits

Round56 is criterion clarification only: no new captures, no suite rerun.
Current statuses remain from the round54 evidence review. No G7 candidate; no G8.
Digest: [G7-scene-player-agent-r56-tree-digest.txt](logs/G7-scene-player-agent-r56-tree-digest.txt).


## Round 57 — authoritative “shipping resolution/FOV/camera” source

- **Window size:** `crates/foreplay-player/src/main.rs:874–887` — mounted scene
  profile default **1280×720** (Oxide/trial 1280×720, temple 1152×648, generic
  fallback 800×600); `WindowEvent::Resized` at 1202–1208 passes actual surface
  size to the presenter. Record actual rendered pixel width×height. 1920×1080
  may be a declared fixed target capture, but it is **not** a code default.
- **Camera/FOV:** `crates/foreplay-player/src/runtime.rs:1040–1066`
  (`unified_scene_input(width,height)`) uses actual width/height aspect and
  starts from `PerspectiveCamera3D(position (0,5,10), fov_y 60°, aspect)`.
  If the active scene has a `Camera3D` node, it uses that node's
  `position`/`target`/`fov` (default 60°, clamped 15–120°). Record the actual
  scene Camera3D values. Tier distance is camera position after look-at to the
  instance placement origin. No Camera3D → documented default.
- **Not authoritative:** `--persona-source` Studio preview is
  `PREVIEW_SIZE=512` (`source_intake.rs:49`), angles Studio [18,4] / Front
  [0,0] / Profile [90,0], own bounds-based render camera (2494–2510). Round56's
  `512×6/d` normalization has no projection metadata and is not a Player
  receipt.

**Pre-review of round56 proposed tolerance:** hair-mask IoU≥.98 + symdiff≤1% is
**not a qualifying contract** — labelled post-measurement and NOT owner
accepted, not committed-before-capture, no camera/FOV metadata, and it
effectively forbids groom LOD (fails .904019/.912888/0). Keep as sanity check
only. No new contract/capture delivered round57; G7-2 remains FAIL.
