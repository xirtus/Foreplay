# G3 evidence — native MHR LOD1 starter (round 33)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Gate context:** [super-persona.md](../super-persona.md) §G3 · [mhr-native-starter.md](../mhr-native-starter.md)
**Status:** evidence gathering only. **No main-gate result was changed or signed.**

**Artifacts**

- Evidence receipt: [g3-mhr-lod1-starter-evidence.json](g3-mhr-lod1-starter-evidence.json)
- New evidence test: [`crates/super-persona/tests/g3_native_mhr_lod1_starter.rs`](../../../crates/super-persona/tests/g3_native_mhr_lod1_starter.rs)
- Starter cook: [`scripts/cook_persona_mhr_starter.py`](../../../scripts/cook_persona_mhr_starter.py)
- Existing starter digest test in
  [`crates/foreplay-persona/src/body_controls_base.rs`](../../../crates/foreplay-persona/src/body_controls_base.rs)

---

## 1. Re-run: native MHR LOD1 starter cook (neutral / pose / expression)

Downloaded the official MHR v1.2.2 `assets.zip` to `/tmp/mhr33/` and verified the
pinned hash:

```sh
shasum -a 256 /tmp/mhr33/assets.zip
# e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94
```

Re-ran the existing Blender starter cook (Blender 5.2.0 LTS) into a fresh
directory:

```sh
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \
  --python-exit-code 1 --python scripts/cook_persona_mhr_starter.py -- \
  /tmp/mhr33/assets.zip /tmp/mhr33/next-cook
```

Exit code **0**, wall **17.679 s**. The cook re-imports the exported GLB and
checks neutral, a forearm-flex apex, and three expression/identity morphs.
Output receipt:

| quantity | result |
| --- | ---: |
| `source_vertices` | 18,439 |
| `export_vertices_after_uv_split` | 19,455 |
| `triangles` | 36,874 |
| `joints` | 126 |
| body / head / hand controls | 20 / 20 / 5 |
| `expression_controls` | 72 |
| `neutral_max_error_metres` | 1.091351123250206e-6 |
| `pose_max_error_metres` | 4.772560714627616e-6 |
| `pose_vertex_max_displacement_metres` | 0.5180603241810637 |
| `Body - MHR body 01` morph displacement | 0.03277501060380816 m |
| `Face - Blink left` | 0.009633375081306149 m |
| `Face - Jaw drop` | 0.03970611900132875 m |
| `pose_correctives` | **false** |

`pose` is the existing Forearm flex FK clip (`l_lowarm`/`l_wrist`, apex frame
25). These are the same values as the previously recorded local receipt.

## 2. Reopen / digest check

The fresh cook is **byte-identical** to the existing local starter:

| file | SHA-256 | bytes |
| --- | --- | ---: |
| `MHR Full Body Starter.glb` (fresh = local) | `e20b0c2301121889e4773b84468a8ecc8b8d718636a78e0e65c6295c1aab8708` | 9,157,360 |
| `receipt.json` (fresh = local) | `47bb063a611bad085f7c75fa1cef0fd76b7f95317139a2fac9baff3315caceac` | 780 |

`cargo test -q -p super-persona --test g3_native_mhr_lod1_starter` (new test,
1 passed) pins the receipt numbers and verifies:
`BodyControlBaseMesh::load` + a fresh `from_glb_bytes` reopen both give the
canonical 19,455-vertex / 36,874-triangle mesh with

- POSITION digest `c3a8ed7dae194804a3384fd59c900895658c0ab0f405b57934ff2137e5259640`
- indices digest `b061ad310a82895683b6991a441f8a6231d407c50123cf300290ac4fb1589293`

The pre-existing `body_controls_base::tests::the_documented_starter_matches_its_canonical_digests_when_present`
test also passes (1 passed, 263 filtered out).

## 3. Fixture comparisons / tests run

| check | command (env MHR paths where needed) | result |
| --- | --- | --- |
| new G3 starter evidence | `cargo test -q -p super-persona --test g3_native_mhr_lod1_starter -- --nocapture` | 1 passed |
| canonical starter digest | `cargo test -q -p foreplay-persona --lib body_controls_base::tests::the_documented_starter_matches_its_canonical_digests_when_present -- --exact --nocapture` | 1 passed, 263 filtered |
| 69-case Humanoit macro → MHR static parity | `FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz cargo test -q -p foreplay-persona --test mhr_static_parity` | 2 passed; direct worst **7.010e-7 m**, state→mapping **7.010e-7 m**, gate 5e-4 m |
| identity parity probe | `... cargo test -q -p foreplay-persona --test mhr_identity_parity_probe` | 3 passed |
| round-22 document macro CLI | `... cargo test -q -p super-persona --test mhr_static_document_cli` | 1 passed (18,439 verts /127 joints /36,874 tris; 6.195e-7 m sample parity) |
| Humanoit macro document eval | `... cargo test -q -p super-persona --test character_document_humanoit_macro` | 3 passed |
| study receipts/counts | `cargo test -q -p super-persona --test metahuman_examples persona_study_receipts_and_authored_outputs_match_the_suite -- --exact --nocapture` | 1 passed |
| legacy 263→808 face-pose path | `cargo test -q -p super-persona --test character_document_face_pose` | 2 passed (separately labelled path) |

The mhr_static parity test in this debug run reported: `SKIP mhr_static timing
gate in debug build (run --release)`; the 69-case correctness gate passed. The
release timing was not re-run this round.

## 4. Gaps for gate-baseline audit

1. **Blender cook is not a cargo test.** Re-running it needs Blender 5.2.0 LTS
   and the 198,943,157-byte official `assets.zip`; this round did that
   successfully. The output is in `/tmp/mhr33/next-cook` and was byte-identical
   to the local starter.
2. **Expression coverage is three morph checks**, `Body - MHR body 01`,
   `Face - Blink left`, `Face - Jaw drop` — not all 72 expression controls.
3. **Pose coverage is one forearm-flex apex** under ordinary GLB LBS; the
   receipt explicitly has `pose_correctives: false`, and the cook does not
   exercise the full native MHR parameter transform.
4. **Reopen digest is GLB-level** (file SHA-256 + reloaded mesh
   position/index digests). No base-starter `CharacterDocument` exists, so
   there is no editable/canonical `CharacterDocument` digest roundtrip for
   this starter. If G3's "reopens with identical digest" specifically means a
   document save/open digest, that piece is still missing.
5. G3 also covers MC Tina LOD0/ECS-native parity, which is outside this
   round's scope. No G3 gate result was edited, signed or claimed.
