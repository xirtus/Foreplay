# G7 — Scene / Player / Agent — round 51 re-audit receipt

- **Spec:** [super-persona.md §5 G7](../super-persona.md#g7--scene--player--agent).
- **Attempted:** 2026-12-22T07:04:07Z; recorded 07:08:00Z.
- **Result:** **G7 still FAIL — 2 PASS / 2 FAIL.** G7-1 PASS, G7-4 PASS; G7-2 FAIL, G7-3 FAIL. No candidate; no G8. G6 remains FAIL 2/4.
- **Snapshot:** HEAD `51e9c35bc0d2df892ea4b32f1cfb9912bbd65a16`
  ("Round 51: G7-1 lifecycle proof, LOD tier state, MCP selection/status tools, capability revoke"),
  clean-tree digest
  `f0307805c6bcab379a48d0527b7e5abbfdf2e9c84be341a3480514799a481d51`
  at 07:04:58Z (5,266 files / 934,263,864 B). Prior: [round 50](G7-scene-player-agent-receipt-round50.md).

## G7-1 — PASS (full lifecycle roundtrip)

Round51 adds placement-time `selected_lod()`/`set_selected_lod` and
`persona_lod_tier` on `EditorCommand::InsertNode`
(HeroLod0/NearLod1/CrowdLod2/ImpostorLod3). The checked-in
`g7_scene_placement_reload_delete_undo_and_player_reload_preserve_character`
test (report: 1 passed) publishes a control override → revision 1; places via
`ForeplayEditorApp::execute_command`; saves/reopens scene; fresh app deletes
with `EditorCommand::RemoveNode` and undoes (exact saved scene text restored);
resolves the exact document digest/revision 1/controls and NearLod1; then
`PortablePersonaScene::load` stages revision 1, the controls/body controls and
`lod_tier=NearLod1`; invalid tier rejected. **No G7-1 gap.**

## G7-2 — FAIL (distance tier selection only; no actual LOD draw/groom/impostor assets)

Round51 adds `PersonaLodTier` state and `PortablePersonaScene::update_lod_tiers`
distance thresholds `<6 m HeroLod0`, `<18 m NearLod1`, `<45 m CrowdLod2`, else
ImpostorLod3. The boundary test confirms revision/controls/skin-clip counts/
body-controls/groom metadata/cloth playback/draw sources unchanged. CPU/
headless fallback is now explicitly reported: `SoftwareFallback` fills a
clear-colour frame and does **not** rasterize Persona; headless ticks default
HeroLod0.

**Still FAIL:** the author report states all four tiers are handed the same
single-resolution draws and same groom/cloth playback; no alternate LOD mesh,
groom LOD budget, impostor proxy/cull, cost drop or GPU visual no-gap proof.
The groom-bearing fixture has no authored groom (`None`). Tier change is state
selection, not a real LOD transition.

**Smallest gap:** implement authored alternate LOD draw sets/groom budgets/
impostor proxy and prove identity/skin/groom/cloth preservation with no visible
gap on a real GPU path.

## G7-3 — FAIL (MCP 35-tool/selection surface added; no SuperPersona OSC)

Round51 adds MCP `provider_job_status`, `export_gate_status` (read-only
publish-readiness), and `select_character`/`get_selection`/`clear_selection`
(35 tools total), with persisted selection snapshot, fresh-session reload and
stale-revision rejection. Prior MCP stale-conflict/undo coverage remains.

**Still FAIL:** docs say the legacy sandbox OSC transport is separate and this
`super_persona_*` surface implements no OSC endpoint and doesn't share its
token/selection state. Selection is explicitly a snapshot, not an open-program
cache (mutating tools still take an explicit path). No publish-release/file
export flow (export gate is read-only), and no dedicated proof that an agent
edit is visible+undoable in Studio under the selection.

**Smallest gap:** add SuperPersona OSC sharing target/revision selection, make
selection actually target subsequent mutating calls (or prove that intent), and
add the publish-release surface/Studio-visible undo proof if required.

## G7-4 — PASS (provider capability revocation + fresh-process restart proof)

Round51 adds a persisted job-scoped `ProviderCapabilityLedger` with
`grant_capability`/`revoke_capability`. Submit/recover/poll/download/Nano
Banana cached-recover call `require_capability` before transport. Revocation
survives reopen, returns `CapabilityRevoked` with zero loopback connections;
`approve` after revoke does not bypass; lost sidecar gives
`CapabilityNotGranted`.

Tests (report: provider_http 14 passed): grant on Draft still
`InvalidTransition`; loopback submit only after approval; revoke→reopen→poll
blocked; re-grant resumes; fresh-child mid-job restart test blocks a duplicate
`UnresolvedDuplicate` before any second network call, allows only one in-flight
intent, recovers exact task `task-a`, and ledger/capability files contain no
`fixture-key`/prompt token. All clauses covered (approval before network,
reconcile before resubmit, no duplicate cost, no token logging, revocation
stops future work). Loopback only, no paid network.

## Limits

Round51 evidence is checked-in reports/tests at HEAD `51e9c35b`; this audit did
not itself rerun suites. G6 remains FAIL 2/4; no G7 candidate; no G8.
Digest: [G7-scene-player-agent-r51-tree-digest.txt](logs/G7-scene-player-agent-r51-tree-digest.txt).
