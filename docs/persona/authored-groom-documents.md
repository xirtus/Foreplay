# Authored grooms in Persona Studio

A Persona character document can pin an authored LOD0 groom alongside its source GLB. The root binding and curve files live under the document folder. The document records their relative paths, sizes, and SHA-256 digests. Character history export carries both sidecars, and earlier revisions keep the same groom when controls change. Existing documents can open without either sidecar.

Round 26 adds an explicit revisioned attach/clear path for an existing document snapshot: `CharacterDocument::validated_authored_groom(document_file, binding, curves)` verifies the exact sidecar bytes, `AuthoredGroom` decoding and source GLB hash and returns a public `CharacterGroomReceipt` (which also pins `source_sha256`/`source_bytes`; legacy receipts open without them). `with_revised_authored_groom` plus the program commands `SetCharacterAuthoredGroom` / `ClearCharacterAuthoredGroom` persist it through the editable snapshot, undo/redo and digest. The command updates the project's embedded document only — it does not publish a `.persona.json`, copy sidecars or edit the groom packet. See [super-persona-g2-2-round26.md](super-persona-g2-2-round26.md).

Use a `.pgbind` from the authored scalp transfer and a `.pgdraw` prepared from the same source groom. The draw file is the `strands.bin` output of [`prepare_persona_bound_groom_render.py`](../../scripts/prepare_persona_bound_groom_render.py). Copy these alongside the exact GLB in a local working folder. Use the following workflow for a MetaHuman-derived study.

```sh
cargo run --offline -p super-persona --example attach_authored_groom -- \
  "$study/Character.persona.json" "$study/Character.glb" \
  "$study/groom/Style.pgbind" "$study/groom/Style.pgdraw"

cargo run --offline -p foreplay-editor --bin foreplay-editor -- \
  --persona-source "$study/Character.persona.json" "$study/Review.png" studio head
```

In Persona Studio, open the `.persona.json` through **Open character source**. The Studio source preview keeps the embedded GLB materials and samples every curve from the authenticated packet for the Hero Strand pass (68,005 for Tina by default since Round 13; the old 20,000 cap is still selectable with `--strand-budget 20000`). The full packet stays attached to the document. The loader retains strand thickness and color, and anchors each selected curve to the current skinned and morphed triangle of the authored `head_lod0_mesh` primitive. Root transfers and full-density reference renders were verified independently. [Tina source comparison](metahuman-deepseek-adoption.md)

MC Tina’s local MessyWavy study retained 68,005 certified roots and source curves. The ordinary Foreplay Editor `--persona-source` entry point rendered her front view on Apple M5 Metal. At the same camera and material settings, 21,920 of 262,144 pixels differed by more than two RGB levels from the source GLB without the groom. A separate profile capture verified the groom-aware framing. The real study’s revision-zero sidecars reopened after moving its exported folder. A one-byte edit in the relocated draw file was refused.

## Show authored strands in Player

Player reads the same revision-pinned document and sidecars. It uses the
authored LOD0 head primitive's current morphed and skinned positions to place
roots and transform curves into the scene. Stable poses reuse the packed
strands. The unified hardware renderer tests both strand passes against the
opaque scene depth and draws strands before transparent geometry and tone
mapping. Older documents can still open without groom sidecars. Declared
grooms require their exact source, binding, and curve bytes.

A relocated Tina scene displayed real MessyWavy curves in the shared Metal
pipeline reached through Player's portable draw code. Each sampled frame
used 8,000 curves and 358,464 packed segments and issued two strand draws.
(Round 13: the Player default is now all 68,005 curves with the shared
`AuthoredGroomLook::ROUND12`; `FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY=1`
restores 8,000 curves + the old Player look. See
[tina-hair-round13.md](tina-hair-round13.md).)
In a 512² camera comparison against the same scene with the groom removed,
20,252 neutral and 22,676 posed pixels differed by more than two RGB
levels. Anchor 0 moved 7.092 mm in the neck pose and returned to its
initial position at 1.2 s. The world-space GPU input agreed with an
independent barycentric reconstruction within 0.000004 mm. Studio rendered
20,000 sampled curves from the same packet and
changed 30,917 pixels against Studio's own camera baseline. Both views
validated all 68,005 source roots. The two comparisons keep the camera
fixed within each renderer. A one-byte change to the relocated curve file
was refused before draw submission.

The normal `PlayerRuntime` viewport issued both strand draws without a
CPU frame readback. A separate verifier capture of that GPU texture found
22,690 pixels changed against its groom-free pose. The standard Player
binary completed one headless tick on the relocated project and rejected
both missing and changed curve sidecars. Its visible window returned
`Surface occluded` under this desktop session.

The study includes a short authored neck clip and front captures. Its
debug Metal capture is a correctness check. The measured per-pose CPU
preparation and blocking capture were approximately 1.49 s and 1.90 s on
this run. Full interactive performance, groom simulation, LOD transitions,
and the Foreplay world viewport remain independent gates.

- [Local portable Player project](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Player Strand Study/Persona.foreplay>)
- [Studio and Player comparison](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Player Strand Study/Studio and Player Groom Comparison.png>)
- [Native Player viewport pose](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Player Strand Study/PlayerRuntime Captures/Player Viewport - Neck pose.png>)
- [Strand and root verification receipt](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Player Strand Study/Source Pinned Strand Receipt.json>)

Commercial character copies and captures stay local.

Use the capture example to check the normal Player runtime and the GPU
viewport on a relocated local study.

```sh
cargo run --offline -p foreplay-player --example persona_authored_groom_capture --   "$study/Scene.fscn" "$study/No Groom.fscn" "$fresh_output"
```
