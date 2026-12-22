# Round 41 — G5-1/G5-2 bounded G5 groom evidence (partial; not a pass)

**Status: G5-1 partial → all three source-groom full-follower full-body
renders now DONE (Round 42, clay diagnostic path); G5-2 still FAIL.** No G5
candidate / no signed gate. Counts authenticated; Studio full-body captured
for MessyWavy at 68,005 curves; all three source grooms rendered at their full
follower counts in a full-body clay assembly (Round 42 update below). This is
a clay diagnostic assembly, not a finished-material/parity claim. No false
count.

## G5-1 — what completed

### Per-strand counts / guide flags / groups authenticated
New checked script `scripts/verify_g5_groom_full_counts.py` reads the Round-8
UE C++ probe dump (`persona-mc-tina-groom-cpp-strand-meta.bin`,
`…-strand-vertices.bin`, `…-strand-manifest.json`) and recomputes from the
records: vertex_count sum, guide_flag count, per-group counts. It also checks
manifest byte sizes and the two SHA-256 digests.

| groom | strands | guides | vertices | guide vertices | groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hair_M_UpdoDutchBraid | 112,791 | 1,087 | 5,702,644 | 54,911 | 2 |
| Hair_L_HighPonytail | 101,071 | 1,578 | 2,657,543 | 34,991 | 2 |
| G_Hair_F_Ponytail_MessyWavy_01 | 68,005 | 715 | 3,115,191 | 9,279 | 1 |
| **total** | **281,867** | **3,380** | **11,475,378** | **99,181** | |

All checks pass (group counts per groom match manifest; sha256 of meta
`e31de655…` and vertices `5fce6f92…` match manifest). Receipt:
`port_mounts/persona-tina-g5-1-g5-2/g5_groom_count_authentication.json`
(sha256 a5b7e7c5…).

### Assembled full-body capture — MessyWavy at full 68,005 curves
`port_mounts/persona-tina-g5-1-g5-2/studio-wavy-fullbody-front.png`
(512×512, 118,643 B, sha256 `299024bb…`): Studio `--persona-source
Wardrobe Fit Study/Tina.persona.json … front` (no `head` framing → full
assembled character: body, outfit, face, eyes, teeth, authored groom).
Log `studio-wavy-fullbody-front.log`:
`Authored groom · 68005 rendered curves · 68005 packed · 68005 pinned roots` ·
`Authored groom segments · 6094372 packed segments · 585059712 bytes ·
805306368 capacity bytes`. This is a full-follower (not guide-only) assembled
capture for one groom.

### Not done — all three full-follower assembled renders
- No `.pgbind`/`.pgdraw` authored groom packet exists for `UpdoDutchBraid` or
  `HighPonytail` (only MessyWavy has one; the bun studies' 24,576-curve packets
  are original preset styles, not the source grooms) → the Studio assembled
  `--persona-source` path cannot render those two.
- Extending the source-groom clay diagnostic: added
  `load_groom_full_strands` + a G5 block to
  `crates/foreplay-render/examples/persona_mc_tina_clay.rs` to build ALL
  records (guide+follower) for each of the three source grooms from the
  authenticated dump (widths/colours/root normals; Updo/High no seat shift,
  MessyWavy MESSY_WAVY_SEAT_M) and render a per-groom full-body clay assembly.
  It compiles (build=0). The example run was stopped after 158 log lines while
  still in its early legacy sections (log at `port_mounts/persona-tina-g5-1-g5-2/clay.log`,
  started 18:25Z); **no `g5-full-*.png` was written**. This remains open.
- Right-scalp see-through: not re-checked/closes; the guide-only board
  observation stands and no new all-three capture exists to resolve it.

## G5-2 — what the groom packet persists (still FAIL)

One authored groom packet (MessyWavy `.pgbind`+`.pgdraw`) is persisted and
re-opened through the character document: `CharacterGroomReceipt` pins the
binding/curves SHA-256 and bytes plus source SHA-256; serde round-trip and
`SuperPersonaProgram::open/save` + undo reopen are covered by existing
`crates/super-persona/tests/character_document_groom.rs` tests
(`validated_groom_receipt_pins_bytes_source_and_survives_serde`,
`program_groom_commands_are_revisioned_validated_and_survive_undo_redo_reopen`).
The `.pgdraw` stores per-strand **tint** (authored colour), widths and curve
geometry inside the exact hash-pinned bytes; verified decode reads
`curve_count/root_count` from them.

But the packet has **no cards, no strand-LOD and no physics fields**:
`AuthoredGroom` = attachment + curves (source_id, corners, offsets, widths,
tint); `CharacterDocument` has no groom LOD/card/physics data. The Round-24
`--hair-look subdiv` compact tier is a transient render option only (not
persisted). `StrandToCardBaker` exists as a separate library, not attached to
this document packet. Therefore no persist/reopen evidence exists for those
three, and **G5-2 remains FAIL** — recommend reporting the exact absent
fields rather than claiming a reopen.

## Artifacts
`port_mounts/persona-tina-g5-1-g5-2/`: `g5_groom_count_authentication.json`,
`studio-wavy-fullbody-front.png` + `.log`, `clay.log` (partial run),
`clay.time.txt`.


---

## Round 42 update — all three source grooms at full follower counts, full-body

`persona_mc_tina_clay` now builds **all guide+follower records** for each
source groom from the C++ dump (`load_groom_full_strands`: vertex_count sum,
guide_flag and groups verified while building; widths, vertex mean tint,
root_normal=normalize(P1-P0); Updo/High source seat, MessyWavy MESSY_WAVY_SEAT_M)
and renders a full-body clay assembly per groom.

**Bound test result:** at the Studio default 2 subdivisions the Updo buffer
capacity rounded to 1,610,612,736 B → wgpu validation:
`Buffer binding 1 range 1610612736 exceeds max_*_buffer_binding_size limit
1073741824` (`persona_hero_strand_bg`). Fixed by using the Round-24 compact
tier (subdivisions=1) for the G5 full-body calls only
(`render_full_body_scene_subdivided(..., 1)`; other callers unchanged → 2).
With subdiv=1 all three draws succeeded.

| order | groom | full strands | guides | vertices | PNG (640×960) | sha256 | render |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| left | Hair_M_UpdoDutchBraid | 112,791 | 1,087 | 5,702,644 | `g5-full-updo-dutch-braid-fullbody.png` (232,032 B) | e25d0e7b… | 6.92 s |
| middle | Hair_L_HighPonytail | 101,071 | 1,578 | 2,657,543 | `g5-full-high-ponytail-fullbody.png` (241,289 B) | 076e9505… | 3.10 s |
| right | G_Hair_F_Ponytail_MessyWavy_01 | 68,005 | 715 | 3,115,191 | `g5-full-messy-fullbody.png` (244,869 B) | f62aa138… | 5.07 s |

Board `port_mounts/persona-tina-g5-1-g5-2/clay/g5-full-three-groom-fullbody-board.png`
(1920×960, 715,282 B, sha256 0c9afc1e…) left→right UpdoDutchBraid |
HighPonytail | MessyWavy, same full-body camera/lights. Log lines 239–246 of
`clay-r42b.log`; full example run exit 0 (the G5 block itself took ~15 s for
three renders after building the strands).

**Visual (fixed front clay view, `g5-heads-board.png` crop):** all three show
full-follower hair covering the crown and hairline; the previous guide-only
right-scalp see-through / sparse look is filled in (full follower counts). No
formal hole-metric was run; one front view only — not a no-hole validation
claim. This is the clay diagnostic full-body assembly (clay face, flat cloth
colours), not G6 assembled material appearance.

**Coverage proxy:** vs the same-camera no-hair `clay/mc-tina-full-body-clothed.png`, pixels changed >8/255: Updo 3,515 / 614,400 (0.57 %), High 7,492 (1.22 %), MessyWavy 7,650 (1.25 %). Not a hair mask; thin strands at full-body scale.

**Docs updates:** this file; `research/hair-research.md` Round-41 entry is
superseded by this Round-42 completion. G5-2 negative facts below remain
unchanged (no cards/LOD/physics persist in the packet).
