# G7 — Scene / Player / Agent — round 54 re-audit receipt

- **Spec:** [super-persona.md §5 G7](../super-persona.md#g7--scene--player--agent).
- **Attempted:** 2026-12-22T07:53:03Z; recorded 07:56:00Z.
- **Result:** **G7 still FAIL — 3 PASS / 1 FAIL.** G7-1 PASS, G7-3 PASS, G7-4 PASS; G7-2 FAIL. No candidate; no G8. G6 remains FAIL 2/4.
- **Snapshot:** HEAD `ba41d4a705935ae52545fa5bd69e5771629fc665`
  ("Round 54: SuperPersona OSC endpoint; G7-2 actual tier captures/cost and parity"),
  clean-tree digest
  `1931d606f2903d59027645c8d29a81b452b89ef72b6476cb45fbacb1b0e9d7e2`
  at 07:53:35Z (5,378 files / 939,574,099 B). Prior: [round 53](G7-scene-player-agent-receipt-round53.md).

## G7-1 — PASS (unchanged)

Round51 lifecycle proof: placement via real `ForeplayEditorApp::execute_command`,
scene save/reopen, RemoveNode+undo exact restore, exact document digest/
revision 1/control state, NearLod1 preserved through Player load.

## G7-2 — FAIL (groom-only LOD; silhouette gap + no body/skin/cloth/impostor LOD)

Round52 groom budget ladder: Hero full → Near 1/2 → Crowd 1/4 → Impostor 0.
Round54 actual Studio-preview captures (same revision0): budgets
68,005 / 34,002 / 17,001 / 0; segments
6,094,372 / 3,047,218 / 1,523,620 / 0; bytes
585,059,712 / 292,532,928 / 146,267,520 / 0. Outside Hero hair mask pixels
change at most 4 levels (Near/Crowd) and 2 at Impostor (>10 = 0).

**Still FAIL:** hair mask IoU vs Hero is **0.904 / 0.818 / 0** — Near/Crowd
lose 3,396 / 6,443 hair px, Impostor loses all hair; no predeclared no-visible-
gap tolerance or perceptual acceptance. Body/skin/cloth/tissue draw sets
remain shared across all four tiers; no alternate LOD meshes, cloth LOD,
impostor billboard/proxy/cull. No GPU no-visible-gap parity for a full LOD
transition.

**Smallest gap:** add real alternate body/skin/cloth LOD draw sets or an
impostor proxy and establish GPU no-visible-gap acceptance/tolerance across all
four tiers.

## G7-3 — PASS (OSC endpoint + shared selection/CAS; Studio-visible undo carries)

Round54 `super_persona_osc.rs`: UDP **loopback** endpoint (one typed OSC
message/datagram, bundles rejected) bound to the shared `SuperPersonaMcp`
selection token (`sp1-<hash128>`) and same open/apply/save CAS path. Routes
`/super_persona/<token>/set_title` and `/undo` with typed expected_revision;
wrong/old token and stale revision reject before dispatch with bytes unchanged;
no selection is a clear error. UDP loopback test: select rev1 → real OSC
set_title rev1→2 → selected default-target show rev2 → stale rev0 rejected
unchanged → reselect rev2 new token rejects old → OSC undo rev2→3 restores
title.

Round53 Studio-visible undo proof: MCP edit via persisted selection →
Studio stale, Reload from disk rebuilds ledger → undo commits rev3 and
restores title; fresh open sees rev3. MCP 36 tools cover all 25 command
families, selection default target, provider-job/export-gate status and real
staged export package. Gate wording does not require every command through OSC;
this two-route OSC bridge explicitly targets the selected character/revision.
Limitations: OSC exposes only set_title/undo; no release approval/notice
consent layer (not required by G7-3).

## G7-4 — PASS (unchanged)

Round51 provider capability grant/revoke enforced before transport, persisted
across reopen with zero connections; fresh-process mid-job restart blocks
duplicate pending cost, logs no token/prompt; 14 provider_http tests reported
passed.

## Limits

Round54 evidence is checked-in docs/tests at HEAD `ba41d4a7`; this audit did
not rerun suites. Report cites the UDP loopback OSC test and four-tier
captures. G6 remains FAIL 2/4; no G7 candidate; no G8.
Digest: [G7-scene-player-agent-r54-tree-digest.txt](logs/G7-scene-player-agent-r54-tree-digest.txt).
