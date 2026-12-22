# Worldcraft · What earns a button?

[Open the interaction study](workbench.html) · [Desktop](bench-hero.jpg) · [Compact](bench-800.jpg) · [Agent](bench-agent.jpg) · [Sequence](bench-sequence.jpg)

A builder selects the hero, changes a jump, asks the drone to follow, tests the encounter and fixes a missing patrol target. The most important design constraint is preserving **what is selected, what will change, and which world is running** across that entire sequence.

Use the Rooftop dropdown in this study to load ten example states. That menu is for review. In production it holds scenes, save, recent projects, world settings, build and export. The prototype uses a static image, two object hit regions, local values, a single recognized follow request and simulated transport. Painting illustrates a blocked operation. The path, graph, assets, timeline and quest examples show layout and limited interactions. No real engine simulation, asset editing or MCP calls occur.

## Decisions grounded in the existing editor

| Current behavior | Product decision |
|---|---|
| [Seven modes](../../crates/foreplay-editor/src/worldcraft/state.rs) mix pointer actions, asset editors and agent tools. The [rail and top bar](../../crates/foreplay-editor/src/worldcraft/hud_chrome.rs) also lead to export and platform settings. | Keep pointer actions at left. Put the active tool’s settings above the canvas. Open documents from the asset or component they edit. Use the project menu for shipping. |
| The [viewport](../../crates/foreplay-editor/src/tabs/viewport_3d.rs) includes its own viewing controls and Q/W/E/R checks. The [shell](../../crates/foreplay-editor/src/worldcraft/mod.rs) has separate shortcuts. | Split viewport drawing from chrome. Give the focused surface first refusal on input. An inspector or chat field must consume typing before the viewport sees it. |
| [Inspector](../../crates/foreplay-editor/src/worldcraft/inspector_card.rs) already has Quick, Pro and Wiring with signals and groups. | Rename to Essentials, Details and Links. Offer the same values through all routes. Pin favorites per component type. Do not require guessing whether a task is advanced. |
| [Editor selection](../../crates/foreplay-editor/src/lib.rs) uses a single optional node. | Add ordered selection with an active member, component path, layer and instance scope. Keep temporary reference picks separate from selection. Multi-edit requires this work first. |
| The [spatial overlay](../../crates/foreplay-editor/src/worldcraft/diegetic_overlay.rs) projects right-click onto y = 0. | Resolve object, component, face, depth, surface normal and active layer. For sky or no hit offer a ray or explicit work plane. Never guess a roof position. |
| The [agent](../../crates/foreplay-editor/src/worldcraft/spatial_agent.rs) runs recipes before acceptance and counts undo steps. | Validate a typed proposal against a revision on a clone. Apply once through [EditorCommand::Batch](../../crates/foreplay-ir/src/lib.rs). Discard drops only the draft. An intervening edit requires a fresh preview. |

## Layout contract

Keep Gemini's rooftop silhouette. The main difference is that the panels have predictable responsibilities. Epic likewise separates [level editing](https://dev.epicgames.com/documentation/unreal-engine/level-editor-in-unreal-engine) from [viewport controls](https://dev.epicgames.com/documentation/en-us/unreal-engine/viewport-toolbar). The following dimensions are proposed logical pixels.

| Region | Always reachable | Changes with context |
|---|---|---|
| Top left, 44 high | Project and scene, dirty dot, tree, search | Active scene, save conflict, prefab breadcrumb. Search by action, object or asset. |
| Top center, 44 high | Undo, redo, tool name, Play and dropdown | Move shows frame, pivot and distance snap. Rotate shows degrees. Scale shows uniform lock and ratio. Brush shows radius, strength and falloff. Play replaces these with pause, step, eject and stop. |
| Top right | Perspective, view options, inspector, clean view | Lit, unlit, wireframe, collision, navigation, lighting cost, camera speed, bookmarks, quad view, device preview. Show only active exceptions beside the menu. |
| Left, 46 wide | Select Q, Move W, Rotate E, Scale R, Paint B, Path P, Link L, Add | Secondary tools on hold or disclosure arrow. A brush never becomes a path because the pointer crossed a road. |
| Scene, 207 wide | Searchable hierarchy, selected row, expand parent | Nested instances, components, layers, visibility and locks. Distinguish hidden in editor, disabled in game and unloaded. |
| Right, 276 default | Name, type, scope, Essentials, Details, Links | Property search, units, reset, overrides, add component, open source, pin inspector. A pinned inspector always shows its target. |
| Bottom, 42 high | Assets, Graph, Sequencer, Diagnostics, Agent | One drawer at a time. Dock, expand or detach. Keep last filter, scroll and selected document. Agent opens a small independent bubble. |

**Remove duplicate destinations.** Add begins placement using Assets in place mode. Assets alone browses and opens source documents. Graph opens the current behavior. A material opens its shader graph from its swatch. Audio opens from an emitter or track. Script opens from an event or component. Atlas and port comparison live in Studio. No permanent FPS, device selector, sun slider or audio mixer unless pinned.

**Control grammar.** Icons are 16–18 px inside 32–36 px desktop targets. Use at least 44 px for touch. Tooltips give name, shortcut and effect. Use one action per icon. A chevron means more choices. A dot means modified. A lock names its owner on focus. Blue indicates active, green starts, red stops, amber marks a problem. Pair every color with text or shape. Numeric drag, keyboard entry and reset use one property binding. Commit a drag as one undo entry. Escape reverts the draft. Ignore blank mixed fields. Include precision, range and units in the property schema.

**Space budget.** Below 1200 px hide secondary readouts. At 1000 collapse the tree to an overlay. At 770 switch to one side sheet. When a drawer opens, shorten inspectors before shrinking the viewport. Keep the selected subject in the unobscured region using a reversible viewport offset. On controller, focus moves between rail, canvas, inspector and tray. A confirms, B backs out, shoulders cycle overlaps. Every drag needs an endpoint or numeric alternative. Test at 150% scale, long translations and high contrast before committing dimensions.

## Workflows and hard cases

These are proposed acceptance cases for the engine. The HTML covers a subset.

| Situation | First action and visible result | Boundary or recovery |
|---|---|---|
| Empty scene | Add opens primitives, lights, camera, character and imported assets. Place shows a ghost. | No surface offers a labeled grid plane or distance. Escape removes ghost. |
| Select through glass | Click nearest eligible hit. Cycle lists names and depths. | Locked hits remain inspectable. Filter translucent and hidden surfaces explicitly. |
| Child in prefab | Enter isolates the instance. Breadcrumb identifies child and root. | Default to a local override. Editing source previews affected instance count. |
| Move furniture as a group | Shift-select, shared pivot, gizmo delta preserves offsets. | Typed shared position is an absolute replacement. Distinguish this from offset and label both. [Epic multi-selection](https://dev.epicgames.com/documentation/unreal-engine/selecting-actors-in-unreal-engine). |
| Mix locked and editable nodes | Show counts and disable group mutation. | Offer Exclude locked. No silent partial edits. Deleted selection resolves to the nearest surviving parent. |
| Transform a rotated child | Label parent, local or world frame and pivot. | Nonuniform parent scale can introduce shear. Preview decomposition error and reject lossy conversion. |
| Snap modular wall | Choose grid, vertex, socket or surface. Highlight the actual target. | Show which constraint won. Temporary bypass restores prior settings on release. |
| Sculpt and model | Select mesh, open Geometry, choose vertex, edge or face, then extrude, bevel, boolean or sculpt. | Preview shared-mesh edits, offer unique copy and Accept or Cancel. [Epic modeling workflow](https://dev.epicgames.com/documentation/unreal-engine/modeling-mode-in-unreal-engine). |
| Paint terrain or foliage | Brush target chooses height, weight, scatter or mask. Show slope, density, seed and footprint. | Tile unloaded or layer locked blocks stroke. One stroke is one undo. |
| Road, camera rail or patrol | Path places knots. Drag tangents. Assign road, camera or patrol consumer separately. | Show disconnected endpoints, invalid grades and first unreachable segment. A closed loop needs explicit closure. |
| Materials and VFX | Pick a face or emitter. Show material slot, instance controls and Open source. | Missing texture shows fallback and relink. Compile failures keep the last valid preview. |
| Locomotion | Hero → Essentials exposes speed, jump and gravity. Movement profile adds acceleration, braking, slope, step height, air control and capsule. | Show derived jump speed when gravity changes. Separate controller physics from animation, blend space, IK and retargeting. If root motion owns speed, show the source clip. |
| NPC, inventory and RPG | Character → Dialogue & quests opens event, condition, action and fallback. Link picks an actor or item without changing the source. | Test absent item, duplicate reward, abandoned quest and missing speaker. Show authority and persistence for shared state. |
| Drone follows hero | Choose drone → Link → Hero → Follow. Show direction, distance, affected component and live line. | Reject incompatible target types and circular ownership. Keep source selected after failed pick. |
| Missing patrol target | Diagnostics goes to Scout → Links and highlights the missing field. | Offer rebind, remove or load layer. A temporarily unloaded target is distinct from a deleted target. |
| Camera and sequence | Pilot camera, frame shot, key the transform and scrub tracks. | Restore prior camera when exiting. Show which track owns an animated property. Key, mute or override explicitly. |
| Audio and dialogue | Select emitter for range, attenuation and audition. Open mixer from route. | Separate editor solo from runtime mute. Missing bus offers reroute. |
| 2D and HUD | Open UI document with anchors, alignment, safe areas, controller focus order and resolution presets. | Prevent gameplay input during widget editing. Preview text expansion, ultrawide and handheld. |
| Large world | Scene → Layers exposes loaded cells, editor visibility and runtime rules. | Keep unloaded references addressable. Show dependency cost before loading. [Epic data layers](https://dev.epicgames.com/documentation/unreal-engine/world-partition-data-layers-in-unreal-engine). |
| Asset rename or delete | Assets → References lists consumers and replacements. | Block unresolved required dependencies or offer repair. [Epic reference viewer](https://dev.epicgames.com/documentation/en-us/unreal-engine/reference-viewer-in-unreal-engine). |
| Play vs simulate | Play possesses. Simulate retains editor camera. Pause enables step. Eject switches input owner. G hides chrome only. | Stop restores authoring scene. Promote only explicitly selected runtime changes after a diff. [Epic in-editor testing](https://dev.epicgames.com/documentation/unreal-engine/ineditor-testing-play-and-simulate-in-unreal-engine). |
| Network and performance | Play dropdown chooses client count and role. Diagnostics opens frame time, logs, replication, GPU and device budget. | Mark which client owns input. A local visual change cannot imply server authority. Label estimated vs measured data. |
| AI request | Right-click menu → Ask, or bubble → pick named chips. Show action, scope, affected count and preview. | Clarify ambiguous targets. Revalidate stale proposals. Offline retains manual Link. Ignore late results after cancel. |
| Save, export or crash | Project menu exposes changed documents, target presets and build checks. | On external modification offer compare, reload or save copy. Recovery never silently overwrites the source. |

## Build order and verification

1. Unify focus routing and tool state in the shell. Test text input, camera drag versus right-click, modal focus, Escape priority and undo during a drag. Preserve Tab for Studio only when the viewport owns focus.
2. Add target-aware picking, ordered selection, instance scope and lock validation. Test editor commands for mixed axes, rollback and redo before adding more inspectors.
3. Implement one complete movement profile and one follow relationship. Manual Link, graph and agent must emit the same typed command and show identical results after save and reload.
4. Connect the preview to actual runtime outcomes. Record inputs and verify collision, arrival, quest state and stop/restore. Test controller and keyboard workflows on the same scene.
5. Expand specialist documents behind this contract. Keep unavailable actions disabled with an explanation. Each enabled action needs a target, execution path, visible outcome and recovery.

Run `node docs/design/workbench.check.cjs` with Playwright and Chromium installed. Set `CAPTURE=1` to refresh screenshots. This checks browser interactions and selected bounds only. Rust integration, playability and user performance still require separate tests.
