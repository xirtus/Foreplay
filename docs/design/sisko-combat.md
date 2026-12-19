# Sisko Combat

Sisko Combat is the working name for Foreplay's GPL-3.0-only tactical combat
project. It starts on the procedural Fernbank harbor and uses the shared
avatar, first- and third-person perspectives, and Foreplay's MPL-2.0
`tactical-weapons` runtime provider.

## Repository ownership

| Repository | What agents should find there |
| --- | --- |
| [Sisko](https://github.com/xirtus/sisko) | Canonical home for the GPL game, its playable project, tuning, scenes, assets and combat routes. Start with the local template below while the repository is empty. |
| [Foreplay](https://github.com/xirtus/Foreplay) | Reusable Rust interfaces, runner, avatar and skating systems. The weapons entry is `foreplay_fps::tactical_weapons`. |
| [Oxide](https://github.com/xirtus/oxide) | The shared survival, inventory, crafting and persistence implementation. |
| [Neptune](https://github.com/xirtus/neptune) | The water solver and associated water-rendering implementation. |

For an agent-generated game, start with the closest runnable project and pin
the source revisions it uses. Add capabilities through ordinary Cargo
dependencies and local Rust modules. Keep game-owned settings and scenes in
the new project. Use the catalog and system map to point agents at the real
code and verify what the project selected.

An agent brief can be as short as “Start from the Foreplay Sisko Combat
starter. Use Foreplay for the avatar and tactical weapons, Oxide for
inventory and survival, and Neptune for water. Pin the revisions you use
and verify the generated project by building it and running its play script.”

```sh
cargo run --locked -p foreplay-kit --bin fpkit -- new "Sisko Combat" --template sisko-combat
cd games/sisko-combat
cargo run --release
cargo run --release -- --system-map
```

Use `V` to switch perspective. The generated game prints its declared systems,
scene, and launch settings from the build. The same provider can be composed
into another Foreplay game with its own avatar, inventory, arenas and tuning.

## Asset and brand policy

Use project-owned or redistributable assets, names, UI, typography and audio in
Sisko Combat, Fernbank and Oxide. Public docs describe a third-party reference
as a **studied template**. Keep precise source names, file mappings and
required attributions in source-provenance or license records. The separate
local reference viewer uses its own archive and verification path.

Only release packages whose resolved content and metadata pass the brand and
provenance checks. Audit player-facing strings, window titles, menus, labels,
export metadata, and baked art such as signs, fonts and overlays. Record which
asset packs were actually mounted during the verification. GPL source licensing
does not grant rights to a reference title or its assets.

## Compatibility

Existing project plugin selections are normalized on read for catalog lookup,
system maps, and project comparisons. Fresh projects use `tactical-weapons`.
The neutral Rust entry point is `foreplay_fps::tactical_weapons`. Historical
identifiers continue to identify original reference data and older imports.
