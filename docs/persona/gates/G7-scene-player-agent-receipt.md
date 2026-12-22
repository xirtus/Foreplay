# G7 — Scene / Player / Agent — round 50 audit receipt

- **Spec:** [super-persona.md §5 G7](../super-persona.md#g7--scene--player--agent).
- **Attempted:** 2026-12-22T06:09:06Z; recorded 06:16:00Z.
- **Result:** **FAIL — 0 PASS / 4 FAIL (partial evidence only).** No candidate; no G8.
- **Snapshot:** HEAD `8b65c857c294e9ea2be1001855bb0bfecca27b2c`,
  clean-tree digest
  `c8d9daccf3566e2ed071d48751caca84480f3e54941bd09a6d349e91d31bb817`
  at 06:11:41Z (5,226 files / 932,481,991 B). Four unrelated dirty files excluded.
- **Receipt:** [G7-scene-player-agent-receipt.json](G7-scene-player-agent-receipt.json).
- Note: G6 remains FAIL 2/4 (round49), so G7 cannot become a pass claim.

## G7-1 — FAIL (placement command builder only, no lifecycle roundtrip)

`SuperPersonaSession::scene_placement_command` builds
`EditorCommand::InsertNode` with `persona_document="Hero.persona.json"` and
`persona_document_revision=0`, refuses no-document/out-of-folder cases, and
does not mutate the scene/session. Its checked-in test only builds/validates
the command. No evidence the command is applied to a scene, nor
save/reopen, delete+undo and Player reload preserve exact character digest,
selected LOD and state.

**Smallest gap:** apply the placement command in a scene roundtrip test:
save/reopen, delete+undo, Player reload preserve exact digest/LOD/state.

## G7-2 — FAIL (generic revision loader exists; no LOD-tier transition/fallback proof)

`foreplay-player/src/portable_persona.rs` has a generic file-backed,
revision-pinned `PortablePersonaScene::load`: reads `persona_document` and
integer `persona_document_revision`; `CharacterDocument::read_scene_source_with_groom`
checks exact revision (missing revision errors with current revision). No
Fernbank-specific/synthetic loader path in that module. But no Hero/Near/
Crowd/Impostor LOD tier implementation/test was found in portable_persona
(only tissue-quality selector; no `PersonaLodTier`), no identity/skin/groom/
cloth preservation/no-visible-gap evidence, no explicit headless/CPU fallback
report.

**Smallest gap:** implement/test the four LOD transitions through the generic
loader preserving identity/skin/groom/cloth with no gap, and report headless
CPU fallback explicitly.

## G7-3 — FAIL (MCP partial; no OSC or job-status/publish-release tools)

MCP exists: 30 `super_persona_*` tools covering all 25 current
`SuperPersonaCommand` variants, with `expected_revision` and stale-revision
rejection tests; undo is exposed. But no OSC implementation/surface was found
anywhere in `foreplay-harness/src` or docs. No persistent selected-character/
revision session state found. No job-status tool (only
`super_persona_begin_provider_job_submission`) and no publish-release/export-
gate tool; docs explicitly list these as not provided.

**Smallest gap:** add OSC targeting the selected character/revision, a
job-status tool and publish-release/export-gate surface; prove stale conflict
and Studio-visible undo on that same selection.

## G7-4 — FAIL (provider job guards partial; no capability revocation)

Partial provider evidence: approved request required/approval mismatch
rejected; persisted ledger blocks duplicate submit after ambiguous transport
(`UnresolvedDuplicate`) and permits explicit recovery; ledger JSON asserts no
`fixture-front-token` nor `token=fixture`. But no capability grant/revoke
model was found (no revoke/capability references in provider_http,
provider_jobs, super_persona_mcp), so “revoking a capability stops future
work” is unimplemented/untested. No end-to-end fresh-process mid-job restart
reconciliation test found; no full per-network-path approval proof.

**Smallest gap:** add explicit provider capability grant/revoke enforced
before transport + revocation-halts-work test, and a fresh-process mid-job
restart reconciliation test proving no duplicate cost and no token logging.

## Limits

No suites rerun; this is checked-in code/docs/tests review at HEAD 8b65c857.
Round49 G6-1 partial 3×4 matrix leaves G6 2 PASS / 2 FAIL. No G7/G8 candidate.
Digest: [G7-scene-player-agent-r50-tree-digest.txt](logs/G7-scene-player-agent-r50-tree-digest.txt).
