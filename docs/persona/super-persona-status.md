# Super Persona status

**Snapshot:** 2026-12-21 **13:48 CST**, round-35 status refresh (after the
round-34 G3 re-audit, the f666e05 Studio DNA v2.8 preview follow-up, and the
round-35 Studio opt-in preview change). [super-persona.md](super-persona.md) is
the target specification; [super-persona-gap-audit.md](super-persona-gap-audit.md)
is the gap register. Counts are reported evidence; this docs-only refresh did
not re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0, G1 and G2 are candidate PASS, unsigned. G3 round-34 re-audit is still
FAIL — 3 PASS / 1 FAIL: G3-1 PASS, G3-2 PASS, G3-4 PASS, G3-3 FAIL (partial:
new opt-in Player consumer exists, default runtime still legacy).** No signed
G3 candidate; **no G4 claim**. **G3 remains 3/4.**

**The blockers are now:**
1. **G3-1's body oracle gap is closed** (PASS): a full body LOD0
   skinned-position comparison exists — 30,455 vertices, 91,365 floats, max
   abs error **4.76837158203125e-7 m**, 42,884 differing floats, tolerance
   ≤1.0e-6 m. Explicit non-envelope caveat: deterministic body raw input gives
   evaluator joint max diff 0.013106346130371094 and skinned position max
   0.09169268608093262 m vs oracle (upstream RBF FMA contraction; 3.05e-5
   joint with upstream RBF). That is not claimed as face-envelope parity.
2. **G3-3 is the only failing bullet in the round34 audit; round35
   uncommitted work now addresses its default-path gap.** The round34 receipt
   had opt-in only: `from_pack` set `dna_v28: None`. Round35 current tree adds
   optional `pack.dna_v28` and `from_pack` now delegates to `try_from_pack`,
   auto-attaching with `attach_dna_v28` when a payload is present and using
   legacy when absent. Invalid embedded DNA returns Err from `try_from_pack`
   (from_pack panics) — no silent legacy fallback. This is uncommitted and
   not re-audited; **G3 remains 3/4** until the audit.

**Round-34 follow-up f666e05:** bounded production Studio library module
`crates/foreplay-editor/src/dna_v28_preview.rs` loads official MC Tina DNA 2.8
face → `DnaV28Character` evaluate + skin → LOD0 layout mesh → existing Persona
offscreen wgpu render. **4 tests passed** (`foreplay-editor --lib dna_v28_preview`;
235 filtered). Not a full G3-3 close: no default-runtime wiring, LOD0/Clay
preview only.

**Round-35 current working tree (uncommitted):**
- `persona_studio.rs` adds an opt-in `super_persona_dna_v28_preview` checkbox
  (default false; existing MHR body-controls/macro preview unchanged) plus one
  Studio preview test.
- `foreplay-assets/src/persona_pack.rs` adds an optional canonical DNA 2.8
  payload: **FPPERS01 v3** (`PERSONA_PACK_VERSION=3`, reader accepts v2..v3),
  `PersonaCookedPack.dna_v28: Option<Vec<u8>>` (serde default), 64 MiB cap,
  `cook_persona_pack_from_dna_v28` and `with_dna_v28`; v2 packs still read
  with `dna_v28=None`.
- **Player auto-attach is now wired in the uncommitted round35 tree:**
  `PersonaResidentSlot::from_pack` delegates to new `try_from_pack`; when
  `pack.dna_v28` is Some it calls `attach_dna_v28` (canonical
  DnaV28Rig::evaluate_for_tier initial eval); when None it uses legacy
  `pack.rig_solver.evaluate_into`. No silent legacy fallback on invalid DNA
  (`try_from_pack` Err; `from_pack` panics with message). `from_fernbank_or_
  synthetic` calls from_pack, so it auto-attaches when its packs carry DNA;
  current synthetic/most packs still have `dna_v28=None`. Explicit
  `from_pack_with_dna_v28` remains. **Uncommitted; round-35 focused tests:
  `foreplay-player --lib persona_runtime` 9 passed; `foreplay-assets --lib
  persona_pack` 5 passed; not audited; G3 remains 3/4.**

G2 stays candidate PASS 4/4, signed:false; all 25 commands remain covered
(CLI 28, harness 30 tools, Studio 25/25). No signed gate; no G4–G8 receipt; no
parity or release-clearance claim.

## G3 round-34 receipt

[G3-rig-receipt.md](gates/G3-rig-receipt.md) / [JSON](gates/G3-rig-receipt.json):
**G3 still FAIL — 3 PASS / 1 FAIL.** Attempted 2026-12-21T17:15:03Z; recorded
18:04:00Z. Snapshot `5cf1dc58…` at 17:58:44Z (4,207 files / 0 missing /
766,218,398 B); HEAD `e4114fd` plus dirty tree (includes Player opt-in
DnaV28 route, 17:32Z). No signed candidate; no G4 claim. Prior receipt:
[round33](gates/G3-rig-receipt-round33.md).

### G3-1 — PASS (body oracle gap closed)

Face PASS unchanged: LOD0 33,845 vertices /9 meshes; neutral/blink/jaw-open
4.76837158203125e-7 m; smile5.9604644775390625e-7 m (the recorded
4.77e-7–5.96e-7 m envelope).

New body comparison PASS: same OpenRigLogic oracle binary on
`SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` (preview basis, dump) versus
`skin_dna_v28` neutral dump in f32 preview basis:

| measure | value |
| --- | ---: |
| LOD0 meshes | 1 |
| vertices | 30,455 |
| floats compared | 91,365 |
| max abs error | **4.76837158203125e-7 m** |
| differing floats | 42,884 |
| tolerance | ≤1.0e-6 m |
| oracle preview hash | `0x83ab9bfcc51277fa` |
| Rust preview hash | `0x40e08708e5b43881` |

The oracle's blink/smile/jaw-open presets produce the same body input, so this
is one neutral body full-mesh comparison, not four body expressions. Body
evaluator stats remain pass (3,078 joints, nonzero1232, named29/39, RBF
prefix<5e-5). Explicit non-envelope caveat above; not claimed face-envelope
parity.

### G3-2 — PASS (unchanged)

`DnaV28Character::evaluate/skin` equals direct calls; dirty ECS equals direct
`evaluation_to_persona_output`; clean sentinel untouched; failed tier
evaluation keeps old output and dirty flag. 36 `dna_v28` library tests.

### G3-3 — FAIL (partial; opt-in Player consumer now exists)

New opt-in Player path (round34, source17:32Z):
`PersonaResidentSlot.dna_v28: Option<DnaV28Rig>` (line98),
`from_pack_with_dna_v28`(131), `attach_dna_v28`(149),
`PersonaPlayerManager::attach_dna_v28`(208); `update_resident`244–258 uses
`DnaV28Rig::evaluate_for_tier` with `Some(rig)` and legacy
`pack.rig_solver.evaluate_into` with `None`. `player-dna-v28-runtime.md`
reports 8 Player persona_runtime tests passed (3 new parity tests; not re-run
by this audit).

**Why the round34 receipt still says FAIL:** at that audit snapshot
`from_pack` / `from_fernbank_or_synthetic` set `dna_v28: None` and
`PersonaCookedPack` stored only `source_dna_sha256`. Round35 uncommitted code
now carries optional `pack.dna_v28` (FPPERS01 v3) and `from_pack` delegates to
`try_from_pack`, auto-attaching it when present. Packs without DNA still take
legacy. **Not re-audited; G3 remains 3/4.** Remaining validation: record tests
and re-audit the default auto-attach path (including a pack-carried-DNA
consumer test). At the
round34 audit snapshot there were no `DnaV28` refs in foreplay-render/src,
foreplay-editor/src or foreplay-core/src. Legacy remains labelled and tested
(`rig_eval` 6 tests). Passing components unchanged: six Euler orders,
blend-shape copy, ML explicit limitation.

### G3-4 — PASS (unchanged)

Round33 `g3_native_mhr_lod1_starter` test passes with real starter: neutral
1.091e-6 m, pose4.773e-6 m, three morph checks, 18,439→19,455 vertices /36,874
tris/126 joints, raw+receipt SHA pinned and reopened position/index digests
identical; `pose_correctives=false`. Legacy 263→808 labelled and tested.

**G3 round-34 verification additions:** body oracle comparison and tiny
`skin_dna_v28 --pose deterministic` support. No full all-targets run; worktree
dirty/unfrozen. Evidence:
[G3-r34-body-oracle-compare.txt](gates/logs/G3-r34-body-oracle-compare.txt),
[G3-r34-inventory.txt](gates/logs/G3-r34-inventory.txt).

## Round-34 Studio follow-up f666e05

[g3-3-dna-v28-preview-consumer.md](research/g3-3-dna-v28-preview-consumer.md):
commit **f666e05** ("Studio DnaV28 preview consumer passes") adds
`foreplay-editor/src/dna_v28_preview.rs` — a bounded production module (not an
example) that loads official MC Tina DNA 2.8, calls `DnaV28Character`
evaluate+skin, assembles the LOD0 layout mesh and renders via the existing
Persona offscreen wgpu path (Clay). Face LOD0:33,845 positions/9 meshes/263
raw controls/7,830 joint outputs; body LOD0:30,455 positions/176 raw
controls/3,078 joint outputs; direct v2.8 evaluator parity deltas 0; legacy
`PersonaRigOutput` projection shape 808 PSD/870 joint deltas/0 blendshape
weights. **`cargo test -p foreplay-editor --lib dna_v28_preview` → 4 passed,
0 failed (235 filtered)**. Without the fixture the same 4 tests print a skip
and pass.

Limits: **bounded preview only, not a full G3-3 close** — no default-runtime
wiring, LOD0 only, Clay untextured only; legacy `DnaReader` cannot parse MC
Tina 2.8/2.5 streams (`LayerOutOfBounds`), so no same-character legacy-v2.8
parity metric from these fixtures. The doc's pre-Player-opt-in wording is
superseded by the round34 G3-3 note above.

## Round-35 current working tree changes (uncommitted)

### Studio opt-in DNA preview checkbox

`crates/foreplay-editor/src/persona_studio.rs` now adds the interactive
opt-in checkbox state `super_persona_dna_v28_preview: bool` (default false,
never persisted), `DnaV28PreviewUi`, `set_super_persona_dna_v28_preview()`,
`draw_dna_v28_preview()`, and a headless test
`studio_dna_v28_preview_is_opt_in_and_renders_via_checkbox_path`. Enabling
locates the official MC Tina face DNA 2.8 fixture, evaluates/skins neutral
raw=0 at LOD0, checks 9 meshes/33,845 positions, renders RGBA via the existing
Persona wgpu path, and shows LOD/positions/tris/controls/joint/PSD/movement
readout. Disabled default leaves the existing MHR body-controls/macro preview
unchanged. **Round-35 headless test result (own run, current tree):**
`cargo test -p foreplay-editor --lib studio_dna_v28_preview_is_opt_in -- --nocapture`
→ 1 passed, 0 failed (8.88 s); the four `dna_v28_preview` module tests also
pass (combined filter → **5 passed**, 235 filtered); wider
`cargo test -p foreplay-editor --lib super_persona` → **41 passed**, 0 failed.
Uncommitted, not audited. This is an editor opt-in preview, not default
Player main-runtime wiring, so G3 remains 3/4.

### Pack DNA 2.8 carrier

Uncommitted `crates/foreplay-assets/src/persona_pack.rs` adds an optional
canonical DNA 2.8 payload to `PersonaCookedPack`: **FPPERS01 v3**
(`PERSONA_PACK_VERSION=3`, oldest accepted v2), `dna_v28: Option<Vec<u8>>`
with serde default, 64 MiB read cap, `cook_persona_pack_from_dna_v28(name,
dna_bytes)` (validates via DnaV28Document::parse and embeds the stream), and
`with_dna_v28`. v2 packs read with `dna_v28=None`; legacy `rig_solver` stays
in the struct. **Uncommitted `persona_runtime.rs` now auto-attaches
`pack.dna_v28` from `from_pack` via `try_from_pack`** (Some → attach and
initial canonical evaluation; None → legacy; invalid embedded DNA → Err in
try_from_pack/from_pack panic, no silent fallback). This addresses the round34
audited default-path gap in the current tree but is uncommitted, has no
recorded round35 test result, and is not audited; **G3 remains 3/4**.

## Evidence and test counts (reported round 35)

| Check | Result | Scope |
| --- | ---: | --- |
| G3 round34 | **3 PASS / 1 FAIL** | G3-1,G3-2,G3-4 PASS; G3-3 FAIL |
| round34 G3-1 body max abs error | **4.76837158203125e-7 m** | 30,455 vertices, neutral body LOD0 |
| round34 `foreplay-persona --lib dna_v28` | **36 passed** | G3-2 unchanged |
| round34 `foreplay-player --lib persona_runtime` | 8 passed (doc; not audit re-run) | opt-in v2.8 route, 3 new parity tests |
| f666e05 `foreplay-editor --lib dna_v28_preview` | **4 passed, 0 failed** | 235 filtered; fixture-backed |
| round35 Studio DnaV28 opt-in preview | **5 passed, 0 failed** (`--lib dna_v28_preview` filter) | 4 module + 1 Studio checkbox-path test; wider `--lib super_persona` **41 passed** |
| G2 round32 candidate payload | **4/4 candidate PASS, signed:false** | snapshot232bcd89…; focused56, Studio41, harness20 |
| G2 exposure | CLI28 / harness30 tools / Studio25/25 | all 25 commands |
| last full super-persona all-targets | **83 passed, 0 failed, 1 ignored** | round25; no full run round32+ |
| round34 G3 other tests | dna_v28 36, rig_eval 6, mhr_static_parity2, mhpkg_mc_tina_reference1, native starter1, identity3, static_document_cli1 | no full all-targets |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run round34. G0 snapshot counts remain persona all-targets
274/0/7 (library252/7), super62/1, assets86, licence-boundary1, Python
rights18.

## Gate state

- **G0/G1:** candidate PASS, unsigned (`17eeb21f…`, `803d2ed1…`).
- **G2:** candidate PASS 4/4, signed:false (round32, `232bcd89…`).
- **G3:** **FAIL — 3 PASS / 1 FAIL** (round34, `5cf1dc58…`): G3-1 PASS,
  G3-2 PASS, G3-4 PASS, G3-3 FAIL partial. No signed candidate.
- **G4–G8:** no receipt. No G4 claim.

## Top remaining gates / latest priorities

1. **Close G3-3 then re-audit G3:** round35 uncommitted pack now carries
   optional `dna_v28` and Player `from_pack` auto-attaches it via
   `try_from_pack`; record tests and re-audit this default-path behavior (with
   a pack-carried-DNA consumer test). Preserve G3-1/G3-2/G3-4 and existing
   opt-in route. Only after G3 passes, move to G4–G8.
2. **G0/G1/G2 candidate PASS await owner signatures.** G2 4/4 candidate,
   signed:false; all25 commands exposed CLI28/harness30/Studio25.
3. **Validate round-35 uncommitted changes:** Studio opt-in preview
   checkbox/test, pack optional `dna_v28` (FPPERS01 v3), and Player
   `from_pack` auto-attach via `try_from_pack`. Record tests and audit; G3
   remains3/4 pending re-audit.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
5. **Cloth generality / MHR–ANSUR / hair / face:** cloth round22 best35/121
   fail/35flips, no adopted solver; macro preview rest-only/no correctives;
   ANSUR A3 fails; H06 opt-in; LOD1 Studio-only; iris opt-in/procedural; no
   authored maps/parity.
6. **Release:** no G3–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Round33 G3 material says G3-1 partial/body oracle unrecorded; the round34
  receipt now records G3-1 PASS and the body oracle comparison. G3-3's earlier
  "no opt-in Player consumer" wording is superseded by the round34 opt-in
  Player route; default runtime still legacy.
- Round34 f666e05 follow-up doc says Player still calls legacy in all cases;
  that is superseded by the round34 opt-in Player route. Round34 statements
  that PersonaCookedPack only stores source_dna_sha256 are superseded by the
  uncommitted round35 optional dna_v28 pack field. Interactive Studio checkbox
  comes later in round35 (uncommitted).
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md) etc stale program-integration wording;
  [player-body-controls.md](player-body-controls.md) old limits; see prior
  snapshot notes.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
