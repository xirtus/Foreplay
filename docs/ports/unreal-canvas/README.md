# REA clone program — Unreal Canvas AI map & content builder → Foreplay

**Status (2026-12-15):** Direction and first-pass plan. No REA run on Unreal
Canvas has been performed yet; everything below is the target.

## What Unreal Canvas is (public Epic documentation)

Epic's **Unreal Canvas** (experimental, Unreal Engine 5.9) is a shared
workspace where humans and AI agents create and refine content using Unreal
Engine and connected tools: images, videos, 3D models, Gaussian splats and
audio, starting from a prompt, reference media or a scene in a project. Work
is organised as canvases, frames, cards, decks, subcanvases, tool graphs and
agents, and every step is visible/traceable with approvals. The editor bridge
can send viewport captures, render passes, live viewport streams (colour,
depth, normal, object-mask), selected assets and spatial annotations; Canvas
tools can import meshes/images/splats, place assets in a level, import rigged
files and register editor tools through Unreal MCP. Optional local models
(SAM 2.1 segmentation, Depth Anything 3 depth estimation) ship as components.
(Epic notes Canvas is unrelated to the older Canvas asset / UMG Canvas Panel.)

Reference: [Unreal Canvas Overview — Epic Developer Community](https://dev.epicgames.com/documentation/unreal-engine/unreal-canvas-overview-in-unreal-engine)

## Goal for Foreplay

**REA (reverse-engineer-anything)** the Unreal Canvas plugin/client/server
workflow into a clean specification, then build Foreplay's own native
Rust/egui/WebGPU **AI map and content-building workspace** (working name
**Foreplay Canvas**). It should let humans and agents create/refine content
cards, images, meshes, video, splats and audio; author reusable graphs/tools;
chat/agent workflows; capture viewport/render passes; mark spatial
annotations; generate, import and place assets into Foreplay worlds; and
expose editor tools over MCP. This is the clean-room path to AI-driven map
building inside our own engine — not a wrapper around Unreal.

Rules: REA is used for observations/specification only; never copy Epic
code/assets; implement original Rust. This fits Track X (Convergence), the
schema-first/behavior-driven rule, and existing Foreplay crates.

## First-pass REA target list (verify against installed UE 5.9 artifacts)

- **Plugin/process boundaries:** Unreal Canvas Bridge, Spatial Annotations,
  Graph, Unreal MCP; local server startup/versioning, client/server protocol,
  web/native client surfaces, editor-tab connection.
- **Canvas object model:** root canvas/subcanvas, frames, cards, decks,
  component cards, references (captured vs source-linked), card/content
  types, process/provenance retention, version-as-card semantics, notes and
  annotations.
- **Tools and graphs:** toolshelf categories (image/video/mesh/splat/audio),
  batch mode and output routing, graph node/pin/type schema, nested graphs,
  script nodes, Toolbox/reusable tools, caching and run/re-run semantics,
  approvals and traceability.
- **Editor interaction:** viewport captures and render-pass inputs, live
  viewport channels (colour/depth/normal/object-mask), selected assets,
  spatial annotation prompts/groups/overlays/masks, cutout actors,
  import-to-content-browser and place-in-level operations, sequence renders
  and retained scene state.
- **Models/providers:** model connectors and user API keys, provider/model
  inputs/outputs/options, local ONNX model packaging (SAM 2.1, Depth Anything
  3), download/consent/telemetry, cost/batch safeguards.
- **Unreal MCP and editor tools:** registered tool list/schemas, console
  operations, Python support, permissions/approvals, project setting scopes,
  import roots and file locations.
- **Persistence and storage:** canvas storage, project/per-user settings,
  generated asset roots, sequence-render/scene-state paths, cleanup/disk
  growth.

Extract evidence IDs/provenance (REA) and write a `SPEC.md` here before
writing implementation code.

## Proposed Foreplay mapping

| Area | Candidate Foreplay home |
| :--- | :--- |
| Canvas workspace UI (canvases, cards, decks, graphs, agents) | `foreplay-editor` (egui/egui_dock workspace or module) |
| Typed Canvas/Card/Deck/Graph/Annotation schemas + persistence | `foreplay-ir` (+ `foreplay-editor` project state) |
| Agent tool surface, approvals, transactions | `foreplay-harness` MCP server + `foreplay-atlas::diegetic_mcp_director` + `foreplay-editor` `EditorCommand` batches |
| Model/provider adapters and local-model hooks | `foreplay-ai` + tooling/agent crate, external sidecars where needed; keep credentials out of the runtime |
| Viewport captures/passes, image/mesh/splat/audio import, previews | `foreplay-render` + `foreplay-assets` + `foreplay-editor` viewport |
| Map/world building and asset placement | `foreplay-core` PCG/world modules, `foreplay-ir`, `foreplay-editor` `EditorCommand`, `foreplay-export` |
| Packaging / GPL-side tooling | `foreplay-porthost`/`foreplay-export`/`foreplay-harness` as appropriate |

## Proposed milestones

- **M0 — REA spec:** installed UE 5.9 artifacts + public docs → clean-room
  `SPEC.md` with evidence; no implementation.
- **M1 — Native Canvas workspace:** canvases, cards, notes, reference
  import/media, prompt cards, tool/agent invocation surface, typed IR
  persistence, MCP-exposed tools and approval/transaction receipts.
- **M2 — Scene-aware Canvas:** viewport/render-pass capture, live channel
  snapshots, spatial annotations/overlays, graph/tool authoring and batch
  runs.
- **M3 — Map/content creation:** generation connectors, asset import and
  placement into Foreplay worlds via `EditorCommand`, local-model adapters,
  decks/batch routing and provenance.
- **M4 — PCG integration:** connect Canvas outputs to Foreplay's procedural
  terrain/biome/building/tree systems and world building; production polish.

## Open questions / risks

- Access to installed Unreal Canvas plugins/server/client for REA (Windows
  UE 5.9 host); scope of what can be learned from public docs vs artifacts.
- Provider/API costs, local model hardware requirements, and licences for
  models and generated outputs.
- How much "map building" should be Foreplay-native procedural (PCG) versus
  UE-Canvas-style placement; our engine can go beyond placement.
- Keep the clean-room boundary: observations/spec only, no copied code or
  proprietary assets.
