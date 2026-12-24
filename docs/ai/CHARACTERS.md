# Characters, rigs and asset intake

Copy this reality check before trusting a GLB roster. The loader is real and
returns the parsed data; it does not prove the asset is ready for gameplay.

```rust
let bytes = std::fs::read("assets/characters/approved_character.glb")?;
let asset = foreplay_assets::load_glb_or_gltf_bytes(&bytes)?;
assert!(!asset.skins.is_empty(), "a character needs a skin, not a static prop");
println!(
    "{} meshes, {} skins, {} clips",
    asset.meshes.len(),
    asset.skins.len(),
    asset.animations.len()
);
```

That is `foreplay_assets::glb::load_glb_or_gltf_bytes` (see
[the loader](../../crates/foreplay-assets/src/glb.rs)). Check the actual skin,
clips, material slots, bounds, scale and facing direction for the rig you are
importing. Meshy files vary.

## Use this

- **Persona** when you need a controllable, high-quality body, identity, face,
  hair, garment, skin optics or parametric variation. Start at
  [foreplay-persona](../../crates/foreplay-persona/src/lib.rs) and
  [super-persona](../../crates/super-persona/src/lib.rs); read
  [the Persona guide set](../persona/) before authoring or editing.
- **Meshy rosters** when you need many approvably licensed, already-rigged
  characters now and Persona coverage is not enough. You have hundreds of
  rigged Meshy GLBs in local projects; using them is the preferred breadth
  path, not a fallback to primitive bodies. Select from the existing roster
  first and record the exact source file, hash, licence/provenance and
  compatibility result.
- **The existing player/rig binding** for animation in the target game. The
  current player has several rig-specific paths; do not assume they are one
  reusable runtime. [The 2026-12-21 audit](../design/oxide-rig-locomotion-audit.md)
  documents private paths, missing clips and the seams that still need
  extracting.

Do not use a cylinder, capsule or static mannequin in place of a real
character once an approved character asset is available. Do not silently
replace a Hyper, Fernbank or Persona asset with a different roster to make a
test pass.

## Meshy workflow

1. Find an existing approved roster entry before generating another asset.
   Current project asset locations are local and often git-ignored; copy the
   approved file into the game's canonical `assets/` tree (with its provenance)
   rather than hard-coding a `/Users/...` path in source.
2. Use the local GLB path first. Provider generation is an optional workflow
   through the Super Persona wizard/job ledger; it requires explicit approval
   because it can spend credits. Do not read `MESHY_API_KEY` in runtime code.
3. Load the bytes with the loader above, then run the asset's real player
   binding. A valid parse is not evidence that feet touch the ground, hands
   hold a weapon or clips retarget to this skeleton.
4. Record source, authoring tool, licence, hash, tested rig path and the one
   verification command in the project's provenance file. Never commit
   credentials or assume provider output is redistributable.

Relevant provider/authoring docs:
[offline wizard](../persona/offline-wizard.md),
[super persona](../persona/super-persona.md),
[Fernbank asset register](../ports/fernbank/assets.md) and
[character document](../persona/character-document.md).

## Verify

```sh
cargo test --locked -p foreplay-assets --lib glb
```

For a real character also run the player path that draws and animates it.
Report a missing shared animation seam as an ENGINE R&D gap; do not clone a
private player runtime into a new game as a “tiny fix”.
