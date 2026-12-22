# Credits

Swash's own code, shaders, sounds and icons are under the [MIT License](LICENSE). The sound is synthesised live; there are no recorded samples. This file lists what comes from elsewhere.

## Assets in `public/assets`

### Stones, shells and driftwood (`public/assets/rocks`)

Built by `tools/assets/build.mjs` from 3D scans by [Poly Haven](https://polyhaven.com), released under [CC0](https://polyhaven.com/license). The scans are reshaped, worn, re-textured and baked in Blender, so the shipped models differ from the originals.

| Scan | Used for |
|---|---|
| [namaqualand_boulder_03](https://polyhaven.com/a/namaqualand_boulder_03), [_04](https://polyhaven.com/a/namaqualand_boulder_04), [_05](https://polyhaven.com/a/namaqualand_boulder_05), [_06](https://polyhaven.com/a/namaqualand_boulder_06), [namaqualand_boulders_01](https://polyhaven.com/a/namaqualand_boulders_01) | boulders, a cobble |
| [namaqualand_rocks_01](https://polyhaven.com/a/namaqualand_rocks_01), [namaqualand_stones_01](https://polyhaven.com/a/namaqualand_stones_01) | stones and cobbles |
| [moon_rock_02](https://polyhaven.com/a/moon_rock_02), [_03](https://polyhaven.com/a/moon_rock_03), [_05](https://polyhaven.com/a/moon_rock_05), [rock_07](https://polyhaven.com/a/rock_07), [rock_09](https://polyhaven.com/a/rock_09) | boulders, stones and a cobble |
| [lambis_shell](https://polyhaven.com/a/lambis_shell) | the spider conch shell |
| [dead_quiver_trunk](https://polyhaven.com/a/dead_quiver_trunk), [dead_tree_trunk_02](https://polyhaven.com/a/dead_tree_trunk_02), [dry_branches_medium_01](https://polyhaven.com/a/dry_branches_medium_01) | driftwood and a branch |

The pebbles, the scallop, cockle and snail shells and the shared detail texture (`detail.ktx2`) are procedural, made by the pipeline itself.

### Plants (`public/assets/flora`, `src/world/flora/manifest.json`)

Built by `tools/assets/flora.mjs`.

- Palms, tamanu, sea hibiscus, sea grape, screw pine and beach morning glory are grown, with their leaf and bark maps, by [TreeGen Studio](https://github.com/samg-coder/ProcThreeTree) (MIT, Copyright (c) 2026 SamG-Coder and contributors).
- The fern is the Poly Haven scan [fern_02](https://polyhaven.com/a/fern_02) (CC0).

## Libraries

Runtime:

- [three.js](https://threejs.org) (MIT)
- [Rapier](https://rapier.rs) via `@dimforge/rapier3d-compat` (Apache-2.0)

Build and tooling only (not shipped): Vite, TypeScript, Playwright, glTF Transform, meshoptimizer, sharp, ktx-parse and Blender, each under its own licence.

## Science

The simulation follows published methods; the design notes in [docs/notes](docs/notes) cite their sources where they are used.
