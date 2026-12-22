# Play a portable Persona scene

Export a portable scene from Foreplay Editor. Its folder contains the scene, the project file, and the character documents and GLBs needed by the scene's Persona nodes. Move the containing folder with its contents.

In Worldcraft, choose **Scene files → Export scene with characters** and enter a new folder. Reopen its `Scene.fscn` from the same panel. **Import Character** also attaches a published .persona.json from an existing scene's directory tree.

```sh
foreplay-editor --persona-export-portable /path/to/current.fscn /path/to/new-folder
foreplay-player --scene /path/to/new-folder/Persona.foreplay --windowed
foreplay-player --scene /path/to/new-folder/Scene.fscn --headless --ticks 1
```

Player reads `persona_document` relative to the scene file, resolves the integer `persona_document_revision`, then applies the optional `persona_live_controls` map as per-instance values. It reports invalid references, missing revisions, changed sources, and controls the character cannot drive. The project file resolves the same scene as the direct command.

The ordinary native Player uses the GLB's triangle surface, skin weights, named point morphs, and primary-UV albedo, normal, and roughness textures. Height and waist adjustments use the same placement conventions as Persona's live preview. It approximates alpha coverage at triangle centers for hair cards and other cutout surfaces. Secondary UVs, full transparent blending, and cloth and groom simulation need separate runtime adapters.

## Play CharacterDocument body controls

When the pinned `CharacterDocument` carries `body_controls`, Player evaluates
them against the documented MHR Full Body Starter base and applies the
resulting rest positions before morphs, skinning and clips. See
[Play CharacterDocument body controls](player-body-controls.md) for the
supported base, revision behavior and limits.

## Play a source clip

On a Persona scene node, set `persona_clip` to the exact name of an animation embedded in the pinned GLB. For example, the native MHR starter has a clip named **Forearm flex**.

```ini
persona_clip = "Forearm flex"
persona_clip_loop = false
```

Player uses the rest pose when the scene omits `persona_clip`. Clip looping is on by default. Set it to false to hold the final pose. Native playback samples LINEAR and STEP translation, rotation, and scale channels against scene simulation time, applies the source skinning hierarchy, and retains the document's named morph values. Scene loading reports absent or ambiguous clip names, cubic-spline channels, and animated morph-weight tracks. Native playback does not yet retarget clips across skeletons or animate facial curves.

A pinned source can also carry breast and glute region weights for fixed-step follow-through during clip playback. [Author a secondary motion profile](secondary-motion.md)

The relocation test moves a scene directory after publishing a newer document revision, renders the older pinned morph geometry, and verifies the source bytes and instance height. It also rejects a revision that does not exist.

```sh
cargo test --offline -p foreplay-player --lib portable_persona
```

## Play a pinned strand groom

When a character document carries an authored groom, Player validates the
original GLB and both source-pinned sidecars, then draws sampled curves in
its hardware HDR renderer. This works with source clips and committed
morphs through the same animated scalp skin. Leave the groom files under the
character document's directory when moving a scene. [Authored groom workflow](authored-groom-documents.md)
