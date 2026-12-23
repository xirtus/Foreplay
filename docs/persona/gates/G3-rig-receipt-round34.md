# G3 — Rig / evaluate / skin — round 34 audit receipt

- **Spec:** [super-persona.md §5 G3](../super-persona.md#g3--rig--evaluate--skin).
- **Attempted:** 2026-12-21T17:15:03Z; recorded 18:04:00Z.
- **Result:** **G3 still FAIL — 3 PASS / 1 FAIL.** **G3-1 PASS** (body oracle gap now
  closed with numbers), **G3-2 PASS**, **G3-4 PASS**, **G3-3 FAIL (partial:
  new opt-in Player consumer exists, default runtime still legacy)**.
  No candidate. Prior receipt: [round 33](G3-rig-receipt-round33.md).
- **Snapshot:** `5cf1dc58a9ba455f2e082cc190010cb45dd1cbf0eb7ea9fe1c221afaf2d9e879`
  at 17:58:44Z (4,207 files / 0 missing / 766,218,398 B); HEAD `e4114fd` plus dirty
  tree (includes Player opt-in DnaV28 route, 17:32Z).
- **Receipt:** [G3-rig-receipt.json](G3-rig-receipt.json).

## G3-1 — PASS (body oracle gap closed)

**Face (unchanged PASS):** LOD0 33,845 vertices / 9 meshes. Direct oracle dump vs
Rust skin after f32 preview: neutral/blink/jaw-open **4.76837158203125e-7 m**,
smile **5.9604644775390625e-7 m** — the recorded 4.77e-7–5.96e-7 m envelope.

**Body (new comparison, PASS):** ran the same OpenRigLogic oracle binary on
`SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` (preview basis, dump) and compared
against `skin_dna_v28` neutral position dump in f32 preview basis:

| measure | value |
| --- | ---: |
| LOD0 meshes | 1 |
| vertices | 30,455 |
| floats compared | 91,365 |
| max abs error | **4.76837158203125e-7 m** |
| differing floats | 42,884 |
| tolerance used | ≤1.0e-6 m (checked-in face sample tolerance) |
| oracle preview hash | `0x83ab9bfcc51277fa` |
| Rust preview hash | `0x40e08708e5b43881` (float rounding) |

The oracle's blink/smile/jaw-open presets produce the **same** body input (body
raw controls don't match those face name suffixes), so this is one neutral body
full-mesh comparison, not four body expressions. Body evaluator oracle stats
remain pass: 3,078 joints, nonzero 1232, named 29/39, RBF prefix <5e-5.

**Explicit non-envelope caveat:** deterministic body raw input gives evaluator
joint max diff 0.013106346130371094 and skinned position max
0.09169268608093262 m vs oracle. This is the documented upstream RBF FMA
contraction (3.05e-5 joint when upstream RBF is fed), outside the recorded
neutral face envelope. It is not claimed as face-envelope parity.
Evidence: [G3-r34-body-oracle-compare.txt](logs/G3-r34-body-oracle-compare.txt).

## G3-2 — PASS

Unchanged: `DnaV28Character::evaluate/skin` equals direct calls; dirty ECS output
equals direct `evaluation_to_persona_output`; clean sentinel untouched; failed
tier evaluation keeps old output and dirty flag. 36 `dna_v28` library tests.

## G3-3 — FAIL (partial; opt-in Player consumer now exists)

**New opt-in Player path (round 34, source 17:32Z):**
`foreplay-player/src/persona_runtime.rs` now has
`PersonaResidentSlot.dna_v28: Option<DnaV28Rig>` (line 98),
`from_pack_with_dna_v28` (131), `attach_dna_v28` (149),
`PersonaPlayerManager::attach_dna_v28` (208), and `update_resident` lines 244–258:
with `Some(rig)` -> `DnaV28Rig::evaluate_for_tier`; with `None` -> legacy
`pack.rig_solver.evaluate_into`. This is the **smallest production-consumer
path**: attach DNA bytes to a slot, then normal `update_resident` uses v2.8.
Docs: [player-dna-v28-runtime.md](../player-dna-v28-runtime.md) reports 8 Player
persona_runtime tests passed (3 new parity tests; not re-run by this audit due
cargo lock). No `DnaV28` refs in `foreplay-render/src`, `foreplay-editor/src`,
`foreplay-core/src`.

**Why still FAIL:** `from_pack` / `from_fernbank_or_synthetic` still set
`dna_v28: None`; `PersonaCookedPack` stores only `source_dna_sha256`, no DNA
payload; caller must attach. Default main path remains the legacy 263→808 PSD
solver. **Remaining gap:** carry the v2.8 DNA payload in the cooked pack or
auto-attach from source so default registered slots use `dna_v28: Some`; add a
default-path consumer test. Legacy remains labelled and tested separately
(`rig_eval` 6 tests).

Passing components unchanged: four six-Euler-order tests and blend-shape copy
test pass; ML explicit limitation (`ML layers are not evaluated` when controls
>0) and refs have `ml_controls == 0`.

## G3-4 — PASS (unchanged)

New round-33 `g3_native_mhr_lod1_starter` test passes with real starter: neutral
1.091e-6 m, pose 4.773e-6 m, three morph checks, 18,439→19,455 vertices / 36,874
tris / 126 joints, raw+receipt SHA pinned and reopened position/index digests
identical; `pose_correctives=false`. Legacy 263→808 labelled and tested.
Log [G3-r33-native-mhr-lod1-starter-…1705Z.log](logs/G3-r33-native-mhr-lod1-starter-20261221T1705Z.log).

## Round-34 verification additions

```sh
/tmp/persona_dna_v28_skin_probe port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna \
    preview /tmp/g3-r34-oracle-body
target/debug/examples/skin_dna_v28 port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna \
    --lod 0 --pose neutral --write-positions-bin /tmp/g3-r34-rust-body/body_neutral.bin
# f32 preview comparison -> max abs 4.76837158203125e-7 m
```

Also added tiny `--pose deterministic` support to
[`skin_dna_v28.rs`](../../../crates/foreplay-persona/examples/skin_dna_v28.rs)
for the deterministic-body comparison. Log:
[G3-r34-body-oracle-compare.txt](logs/G3-r34-body-oracle-compare.txt); inventory
[G3-r34-inventory.txt](logs/G3-r34-inventory.txt); digest
[G3-r34-tree-digest.txt](logs/G3-r34-tree-digest.txt). No full all-targets run.
