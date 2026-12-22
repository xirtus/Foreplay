# `vibegameengine/mesh-2-hair` — evaluation and usage guide (candidate tooling)

**Snapshot:** `vibegameengine/mesh-2-hair` at `main` commit
`859bd84d0c3ff48b245b6588d618671441c2efc8` (2026-12-15),
https://github.com/vibegameengine/mesh-2-hair — **MIT License**,
Copyright (c) 2026 VibeGameEngine.

**Status:** evaluated, **not adopted / not vendored / nothing installed**.
This is a candidate DCC-side authoring tool, not an engine dependency.

## Verdict: is it useful to Foreplay?

**Yes, as an offline authoring/reference tool for hair-bearing Fernbank
characters; no, as a runtime crate or direct dependency.**

What it does well and where it maps in Foreplay:

| Piece | Usefulness | Foreplay destination |
| :--- | :--- | :--- |
| Single-mesh `.glb` → 5-zone strand grooms (`head_hair`, `mustache`, `beard`, `stubble`, `eyebrows`) | High for authoring; exactly the missing "sculpted/AI bust → strand curves" step | Fernbank Track F asset pipeline, future hair-bearing characters (not F-01 wooden mannequin, which has no hair) |
| Chroma-key despill + scalp dome / facial dermis reconstruction | High as an algorithm reference; specifically handles Tripo/Meshy/Rodin busts with hair baked into the skin | Reference for any Fernbank character conversion tool; not needed in the runtime crate |
| Macro-lock decomposition + biometric facial-hair follicle model | High as a clean, readable reference | Port ideas (not JS) into a Rust/TS authoring script only if we need procedural hair |
| Export: `.json` curves v3, `.obj` polylines, `.glb` mesh | Directly consumable by Foreplay today (GLB importer exists in `foreplay-assets::glb`; OBJ/JSON are trivial to ingest) | Preferred outputs when authoring Fernbank hair assets |
| Export: binary Ogawa `.abc` groom for UE5/MetaHuman | Useful if we adopt Alembic; **Foreplay has no Alembic/groom importer today** (no `.abc` / `groom_group_id` reader found in `crates/`) | Needs a new importer before this path matters |
| WebGPU TSL hair shader (Kajiya-Kay + Marschner TT) and 60 Hz FTL-XPBD hair physics | Reference only; Foreplay already has Marschner/Deep Opacity in `foreplay-render` (`lumen_vsm_hair_volumes.rs`) and no strand physics | Cite as reference; do not import Three.js/TSL into runtime crates |
| Interactive Blender-style curve sculpting in the browser | Useful for manual clean-up during asset authoring | Keep in the external tool, not in the engine |

**Licensing:** MIT — compatible with both MPL-2.0 runtime crates and the
GPL-3.0-only Fernbank/editor tooling, provided the copyright/license notice is
retained if any code is copied. No GPL contamination risk.

**Hard constraints / gotchas (verified against the repo, not assumed):**

- It is **TypeScript + Three.js `>=0.183` + WebGPU/TSL + React 19**. It is
  **not published to npm** (`npm view @vibegameengine/plugin-mesh2hair` returns
  404); `packages/plugin-mesh2hair/package.json` points `main`/`exports` at raw
  `./src/index.ts`. Consume it by cloning the repo or vendoring the two
  workspace packages; there is no `npm install @vibegameengine/...` path.
- The root workspace is `private: true`, uses `bun.lock`, TypeScript 7 preview
  and Vite 8; expect a modern Node/Bun toolchain. Browser WebGPU is required
  for the studio viewport and shader; the README advertises a headless
  TypeScript API, but Node-only execution was **not verified** here — treat a
  browser/Vite or Bun harness as the safe default until proven.
- **Input contract is strict:** the `.glb` bust must be authored with skin and
  clothing chroma-keyed green while hair keeps its native texture. It is not a
  general "any character bust" converter; it will not produce sensible zones
  from a normally textured head.
- Repo tests exist (`packages/plugin-mesh2hair/tests/*.test.ts`, comment says
  `bun test` from workspace root) but no test script is wired in
  `package.json`. Do not report a pipeline run as verified until we run the
  repo's own tests and inspect the exported files ourselves.
- Everything above is the upstream README's claim; we have only read the
  repository source/README, not executed the pipeline in this workspace.

## How to use it

### 1. Run the studio UI (authoring)

```bash
git clone https://github.com/vibegameengine/mesh-2-hair.git
cd mesh-2-hair
npm install            # or: bun install
npm run dev            # http://localhost:3000
npm run lint           # tsc --noEmit
npm run build
```

Example chroma-keyed busts are in `example/` (`Tripo-raw-head-hair-beard.glb`,
`gitl hair.glb`).

Workflow in the UI:

1. Drop a chroma-keyed `.glb` bust. The pipeline normalizes to ~1.8 m, welds
   topology, despills green spill and opens the scalp/upper-lip dermis.
2. `Tab` — refine the 5 semantic zones (`head_hair`, `mustache`, `beard`,
   `stubble`, `eyebrows`) and growth roots (`G / R / S`); paint with a
   symmetric 3D brush. Keep follicles out of the mouth.
3. Generate strands (macro-locks or flow-field), then sculpt with Blender
   shortcuts (`L`-drag orbit, `1/3/7/9` views, `5` ortho/persp, `F`/`Home`
   frame, `[`/`]` brush size, `Alt` invert, `Ctrl+Z` / `Ctrl+Shift+Z` undo/redo).
   Brushes: Comb, Cut, Delete, Smooth, Pinch, Grow/Shrink, Puff.
4. Step 4: pick the export group filter (`All Hair`, `Scalp Only`,
   `Facial Only`, `Custom`) and optional UE5 scale/offset transform, test
   physics, then export.

### 2. Headless programmatic conversion

```ts
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  convertMeshToHair,
  createDefaultGroomExportTransform,
  createGroomExportFilter,
  createStylizedHairMaterial,
  serializeStrandCloudToAlembicBytes,
} from '@vibegameengine/plugin-mesh2hair';

const gltf = await new GLTFLoader().loadAsync('/character_chromakey.glb');

// Chroma-key despill -> 5 zones -> macro-locks + facial hair -> geometry
const result = convertMeshToHair(gltf.scene, {
  segmentation: { chromaSpillSuppression: 0.92 },
  trace: { strandCount: 16000 },
  geometry: { geometryType: 'vLocks' }, // 'ribbons' | 'vLocks' | 'strands' | 'tubes'
});

// Optional Three.js preview (requires WebGPU/Three.js renderer)
const hairMaterial = createStylizedHairMaterial();
scene.add(new THREE.Mesh(result.mannequinGeometry, new THREE.MeshStandardMaterial()));
scene.add(new THREE.Mesh(result.hairGeometry, hairMaterial));

// UE5 Z-up cm Alembic, filtered to scalp only
const abcBytes: Uint8Array = serializeStrandCloudToAlembicBytes(result.strands, {
  coordinateSpace: 'ue5MetaHumanCentimeters',
  volume: result.volume,
  sourceName: 'HeroCharacter',
  allowedGroups: createGroomExportFilter('scalpOnly'),
  exportTransform: createDefaultGroomExportTransform(),
});
```

For Foreplay ingestion, prefer the simpler serializers from the same package
(`serializeStrandCloudToJSON`, `serializeStrandCloudToBlenderOBJ`,
`buildBlenderMetaHumanPythonScript`, `serializeStrandCloudToAlembicBytes`) or
the `.glb` geometry builder. Relevant source files:

- `packages/plugin-mesh2hair/src/mesh2hair/Mesh2HairPipeline.ts` — 6-stage
  orchestrator and caching; individual stages exported from
  `src/mesh2hair/stages/`.
- `packages/plugin-mesh2hair/src/mesh2hair/serializers.ts` — JSON v3 / OBJ /
  Blender `.py` bundle, export filters.
- `packages/plugin-mesh2hair/src/mesh2hair/alembicExporter.ts` — zero-dependency
  binary Ogawa v1 writer plus `inspectAlembicGroomArchive` self-check.
- `packages/plugin-mesh2hair/src/mesh2hair/groomExportContract.ts` — shared
  render-strand/guide selection and unit/coordinate transforms.
- `packages/plugin-mesh2hair/src/mesh2hair/stages/6_hairShaderMaterial.ts` —
  WebGPU TSL anisotropic hair shader.
- `packages/plugin-mesh2hair/src/mesh2hair/physics/ChaosHairSimulator.ts` —
  FTL-XPBD guide simulator.

### 3. Suggested Foreplay adoption path (if/when needed)

1. **Do not add it to `Cargo.toml` or runtime crates.** Keep it as an external
   authoring tool (or a separate `tools/` checkout) and commit only our scripts,
   docs, and non-binary outputs.
2. For a future hair-bearing Fernbank character, run the studio on the
   chroma-keyed bust, export `curves.json`/`.obj` or `.glb`, and record source
   identity, tool commit (`859bd84…`), export settings, SHA-256 and verifier
   command in [assets.md](assets.md).
3. If we need Alembic/UE5 groom import for Track H parity, that is a separate
   `foreplay-assets` importer task; this tool can generate test fixtures for it.
4. For renderer work, use only the algorithm descriptions in this report as
   reference; keep `foreplay-render`'s Rust/WGSL hair implementation as the
   single source of truth.

## Quick verification checklist before relying on it

- [ ] `npm run lint` (or `bun run lint`) passes on the chosen commit.
- [ ] Repo tests (`bun test` per test header) pass, or failures are understood.
- [ ] A sample chroma-keyed GLB produces all expected zones and exports open in
      the target consumer (Three.js/Blender; not engine `.abc` until importer
      exists).
- [ ] Export group filter and coordinate transform are confirmed on the output
      (check `exportedGroupIds`, `exportTransform`, bounding box in cm).
- [ ] License notice retained in any vendored copy.
