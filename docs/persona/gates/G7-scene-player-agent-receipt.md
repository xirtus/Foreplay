# G7 — Scene / Player / Agent — round 53 re-audit receipt

- **Spec:** [super-persona.md §5 G7](../super-persona.md#g7--scene--player--agent).
- **Attempted:** 2026-12-22T07:40:56Z; recorded 07:44:00Z.
- **Result:** **G7 still FAIL — 2 PASS / 2 FAIL.** G7-1 PASS, G7-4 PASS; G7-2 FAIL, G7-3 FAIL. No candidate; no G8. G6 remains FAIL 2/4.
- **Snapshot:** HEAD `ad21f078e0e450b6ce8acaae1780d3ab9c9a7dac` (includes round52 `b0890030`),
  clean-tree digest
  `38a028a9c41c34b0268aff6c79b60a8fe9bedf4c59c91ddebe4e4fb13731966c`
  at 07:41:59Z (5,309 files / 937,495,549 B). Four unrelated dirty files
  excluded. Prior: [round 51](G7-scene-player-agent-receipt-round51.md).

## G7-1 — PASS (unchanged)

Round51 lifecycle proof still applies: placement via real
`ForeplayEditorApp::execute_command`, scene save/reopen, fresh app
RemoveNode+undo restores exact saved scene text, exact CharacterDocument
digest/revision 1/control state/NearLod1 preserved through
`PortablePersonaScene::load`; invalid tier rejected.

## G7-2 — FAIL (real groom LOD budget added; body/skin/cloth/impostor LOD still absent)

Round52 adds real per-tier authored-groom budget: `update_lod_tiers` calls
`PortableGroom::set_lod_tier`; **Hero full → Near 1/2 → Crowd 1/4 → Impostor
0**. The 16-curve fixture measured segments 16→8→4→0→16 (restore), caches
invalidated and even sampling used. Tier distance selection, state
preservation and explicit CPU/SoftwareFallback report from round51 remain.

**Still FAIL:** body/skin GLB draws, cloth playback and tissue draws are shared
across all tiers; no alternate LOD meshes, cloth LOD, impostor billboard/proxy
or cull. **No GPU screenshot/no-visible-gap parity was measured** — only
even-curve sampling plus unchanged non-groom geometry. No skin/groom material
change proof across tiers. Groom only is a cost ladder; full LOD transition
requirement is not met.

**Smallest gap:** add real body/skin/cloth LOD draw sets or impostor proxy and
measure GPU no-visible-gap parity across all four tiers.

## G7-3 — FAIL (MCP default-target + export package now real; no SuperPersona OSC)

Round52 MCP surface is **36 tools**: `path` is optional on all path-taking
tools and defaults to the persisted selected snapshot's project path (explicit
path overrides); `super_persona_export_revision_package` calls the real staged
core exporter; selected default-target/export roundtrip and stale
`expected_revision` tests are cited. All 25 command variants plus job/export
gate status are covered.

**Still FAIL:** no SuperPersona OSC endpoint — docs explicitly state the legacy
editor sandbox OSC transport is separate and does not share selected-person
token state. A higher-level release approval/notice-consent workflow is also
not present; selection remains a snapshot that does not auto-update.

**Smallest gap:** add SuperPersona OSC targeting the shared selected
character/revision and verify stale-conflict/undo flow; add release approval
surface if part of claim.

## G7-4 — PASS (unchanged)

Round51 provider capability grant/revoke enforced before transport, survives
reopen with zero connections; fresh-process mid-job restart blocks duplicate
cost and logs no token/prompt; 14 provider_http tests reported passed.

## Limits

Round53 evidence is checked-in docs/tests at HEAD `ad21f078` (includes round52
`b0890030`); no G7 suites rerun by this audit. Report cites portable_persona
28 passed and harness selection/export test. G6 remains FAIL 2/4; no G7
candidate; no G8.
Digest: [G7-scene-player-agent-r53-tree-digest.txt](logs/G7-scene-player-agent-r53-tree-digest.txt).

**Round 54 note (uncommitted, not re-audited):** `docs/persona/research/g7-2-lod-tier-preview-round54.md`
adds 4-tier (groom-budget) captures via the Studio preview: Hero 68,005 →
Near 34,002 → Crowd 17,001 → Impostor 0; segments 6,094,372 → 3,047,218 →
1,523,620 → 0 (50/25/0 %). Pixel parity: mask IoU vs Hero 0.904/0.818/0 and
outside-hero-hair pixel changes max 4 levels (>10: 0). Hair silhouette changes
measurably; no alternate body/skin/cloth/impostor LOD; G7-2 remains FAIL.
