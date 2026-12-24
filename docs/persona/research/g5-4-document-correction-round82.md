# G5-4 — ContactCorrectionReceipt persisted in GroomReceipt and applied by source-intake preview (round 82)

**Status: opt-in contact-correction receipt is now a persisted CharacterDocument /
GroomReceipt field and is loaded/applied by the source-intake preview before
render, with save→reopen→preview proof. Still a normal-sign geometry proxy;
G5-4 remains NOT PASS (not owner-accepted).**

## Schema / validation
`GroomReceipt` (super-persona/src/character/groom.rs) gained optional
`contact_correction: Option<ContactCorrectionReceipt>` (`#[serde(default,
skip_serializing_if = "Option::is_none")]`; old documents without it reopen as
`None`). New `GroomReceipt::contact_correction()`,
`GroomReceipt::with_contact_correction(Option<…>)`; `validate()` calls
`ContactCorrectionReceipt::validate()` (schema tag + finite offsets/margin).
`ContactCorrectionReceipt::from_json_str` now validates too.

## Source-intake / preview path (opt-in)
`inspect_with_hair` reads `document.authored_groom().contact_correction()` and
passes it through `open_editable_glb_with_groom` → `inspect_glb_geometry`.
There:
- hair: `apply_to_sampled_strands(&mut strands, authored_groom.curve_count())`
  maps receipt 1000-sample strand indices to the rendered budget via
  `strand * curve_count / 1000` + the `index*curve_count/rendered_count` rule;
  only present curves are touched (budget 0 = none).
- cloth: receipt global top+shorts vertex offsets applied to the two Tina
  cloth meshes (11,216 vertices) via `apply_to_cloth_vec3`.
- logs: `G5-4 contact correction · persisted receipt round 80 · 124 hair point
  offsets · 1000 root offsets · 459 cloth offsets (opt-in; authored asset
  unchanged)`; `... applied 459 cloth vertex offsets across 2 cloth meshes
  (11216 vertices)`; `... applied 124 hair point offsets + 1000 root offsets
  to 68005 rendered strands (budget 68005, receipt sampled-1000 basis)`.

## Save → reopen → preview test (passed)
`persona_studio::source_intake::tests::round82_contact_correction_receipt_roundtrips_and_preview_logs_apply`
(62.14 s, 1 passed): open round-49 Tina document, attach receipt through
`with_contact_correction`, `with_revised_authored_groom` → revision 1, serialize
to `port_mounts/persona-g6-1-matrix-round49/Tina.round82-contact.persona.json`
(264,874 B; contact_correction has 124/1000/459 entries), `CharacterDocument::open`
reopens it and `contact_correction()` equals the receipt; then real
`inspect_with_hair(..., Studio, focus_head=false, Cards, Some(68005), ...)` succeeds
and its report details contain the three apply log lines above.

## Remaining blockers
- This wires the Editor source-intake preview (`foreplay-editor --persona-source`);
  the live `foreplay-player` runtime path does not read the field yet.
- G5-4 re-audit: the persisted+applied path gives strong evidence for the
  round-77/80 geometry-proxy contract, but it is still nearest-normal-sign,
  not watertight parity; no combined hair+cloth pair intersection; no
  full-budget 68,005-strand LOD re-run through the persisted preview path was
  attempted (round-81 LOD was representative 1000/500/250/0 in-memory).
- Authored GLB/groom bytes are unchanged; the correction is an opt-in document
  field, not a rewrite of the mesh/groom assets.
