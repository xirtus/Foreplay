# Cavewright: a player-first procedural cave tool

**Status:** design proposal. Working name only.

The tool should produce a **legible journey through rock**, not rock tunnels with gameplay added afterwards. A designer describes where the player starts, what they should notice, the choices they face and how the route changes height. The tool builds the minimum space needed for that journey, grows the cave around it, and proves that the player can actually get through.

The primary document is the **journey**: a sequence of anchors, choices and beats. Geometry, materials and lights are consequences of it. If those are the first thing the designer edits, the tool has the wrong centre.

## The rules for the builder

These are requirements, not style suggestions.

1. **No rock generator before layout works.** The first usable release authors anchors, routes, beats and gameplay metrics. Surface Nets and decoration come later and may not override the reserved player space.
2. **The game's movement profile is the source of truth.** Take capsule dimensions, eye height, step height, slope limits, jump rise and distance, drop limits and crouch clearance from the same character controller the player uses. Do not maintain a second table of heroic guesses. Give every jump a demand class (`safe`, `tight`, `precise`) and show the margin against the profile.
3. **Clearance and sightlines are part of the contract.** Geometry generated later must stay outside reserved walk, jump, camera and reveal volumes. Decoration that can collide obeys the same exclusion. A narrow passage is a deliberate authored pinch, not a side effect of noise.
4. **Prove play, don't infer it from a navmesh.** A route is green only after the real controller, or a headless runner using the same movement code, traverses it. A proof records the plan digest, movement-profile digest and generator version. Changing any of them invalidates it.
5. **Colour describes function in blockout, not a substitute for form.** Have one semantic role set for walking space, cover, climbs, hazards, objectives and secrets, with a separate shipping-material mapping. The neutral-material view must still lead the player. No painted arrows or HUD-only hints.
6. **The agent gets the same controls as the designer.** Manual edits, graph edits and agent proposals all become typed, revision-checked commands through `EditorCommand`. An agent never edits generated mesh or the world behind the plan's back.

## What the designer works with

Three linked views, with the journey view as the home:

- **Journey strip.** Entry, reveals, traversal beats, encounter spaces, rests, optional branches and exit as ordered cards. Each card names its purpose, optionality, intensity, rough time band and exit condition. Curves for tension and curiosity summarise the sequence; they do not invent story.
- **Plan and section.** A top-down route map plus an elevation section. It shows the route skeleton, anchor positions and headings, clear-width bands, jump spans, beat footprints, locked features and the current camera/focus direction. A first-person view is available, but the plan view remains the reliable authoring surface.
- **Test from here.** Starts at an anchor or beat using the real player. On a failed gap, freeze the attempt and show the take, the intended landing, measured rise and span, and the margin available under the selected profile.

The Inspector edits one selected thing: a beat's role and demands, an edge's width class and jump demand, a landmark's reveal vantage, or a lighting intent zone. Each range shows metres and the equivalent in player heights or body widths. Every commit is one undo step. Re-solving a selection previews affected chunks and their diff before applying it.

The useful controls are deliberately small: **Add anchor**, **Add beat**, **Connect**, **Set route**, **Lock**, **Solve**, **Reseed this region**, **Check**, **Play from here**. A generated proposal is discarded, never applied, if the scene revision or target generations changed while it was computed.

## The plan the tool compiles

`CavePlan` is a versioned document in `foreplay-ir`, not a bag of generated nodes:

| Part | What it records |
| --- | --- |
| **Profile binding** | Character/movement profile ID and digest, plus camera and target visual-readability preset. |
| **Anchors** | Stable ID, position, facing, role (entry, landmark, vantage, reward, exit, and so on), approach direction. Anchors are the designer's fixed intent. |
| **Beats** | Kind (reveal, travel, traversal, encounter, rest, story, secret/reward), footprint, entry and exit gates, demand class, optionality, entry cue and intended exit state. Game-specific content attaches through sockets and typed references. |
| **Route edges** | From/to anchors or beats, critical or optional, intended loop/shortcut, required abilities, preferred width and jump metrics, and an optional reveal-from anchor and visibility window. |
| **Protected space** | Walk-clear, camera-clear, sightline and reveal volumes derived from the route, body profile and beat footprints. Locked authored volumes live beside them with their owner. |
| **Intent** | Semantic role for surfaces and props; light-intent zones (focal anchor, dark/quiet zones, contrast or fog goal); dressing permissions per role. |
| **Provenance** | Seed, generator version, chunk ownership, manual overrides, derived-cache IDs and proof digests. Save the plan, seed and overrides; the mesh is rebuildable output. |

Derived values show their provenance: *“2.7 m gap, safe for this profile, 0.9 m spare at the landing”* is useful; a green tick without those numbers is not.

## How a cave is made

1. **Check the journey before making ground.** Resolve the route graph. Check that the start, critical beats and exit connect; that optional branches rejoin or terminate deliberately; that each demand is possible with the bound profile; and that the time band is plausible from route lengths and beat footprints. A failure names the edge, anchor and the missing ability or distance.
2. **Build the route skeleton.** Solve the 3D centre paths and beat spaces. Sweep the character envelope, with an author-set safety margin, along each route. Use the width class to make a primary route generous, a pinch deliberate and an encounter volume large enough for its stated participants and camera. Reserve the resulting clear volumes and sightline/reveal cones before any rock exists.
3. **Grow rock around the skeleton, not through it.** The clearance field has priority over geology. Use the form rules to make a funnel: at a decision point the main opening aligns with the main path and the landmark; the side opening can be narrower, more oblique or visually framed by a different silhouette. Reserve hiding volumes where a secret must not be seen yet. Extract the visual shell with the existing `sdf_caves` Surface Nets path. Collision comes from the gameplay envelope and supporting shell, with a lower-detail collision mesh allowed where it still meets the clearance contract.
4. **Place evidence for the intended journey.** Apply affordance rules after the shell and only outside protected space: a climb shows usable ledge geometry, cover sits inside an encounter footprint without blocking its lanes, landmarks get a silhouette readable from their named reveal anchors, and lights sit where a turn or focal point needs them. Keep scatter procedural but subordinate to role, slope, moisture and clearance rules.
5. **Light and soften the view.** Lighting is authored as intent on beats and anchors and compiled to ordinary scene lights plus existing volumetric fog. Warm pools can make a landmark or resting place inviting; dark stretches give the next reveal contrast. Looking from the actual player eye path, test whether the route's next step and the focal landmark read under the target condition. Compare the real rendered frame, not an abstract light map. Fog adds depth but may not erase the landmark silhouette or walkable floor.
6. **Prove and report.** Run the controller on every critical route edge and every claimed optional route. Sample the declared reveal windows and junctions from eye height. Check that generated collision and collidable dressing did not enter clear volumes. Report what was proven, what was only estimated and what remains unverified.

These stages may run incrementally, but their priority is fixed: **protected player space > intended sightline/reveal > locked authored feature > geological shape > decorative detail.**

## Turning guidance into checks

- **Funnel at a choice:** from the approach position, compare each opening's angular width, alignment with the main route, visible landmark and relative luminance. Main-route dominance is a target stored on the junction, not a universal rule the solver imposes. Side routes get an authored distinction, such as a low framed opening, a change in silhouette or a cooler pool of light. The check reports the measures; a person still judges whether it reads as invitation rather than a second main road.
- **Leading lines:** wall edges, floor channels, ledges and light pools must point toward the next landmark or opening from the declared vantage. Place them in the shell/dressing pass; show their sightline on the Flow overlay. Do not fake the result with floating arrows.
- **Pacing:** flag adjacent high-intensity beats without a rest, a landmark revealed before the player can reach or act on it, a long route segment with no change of task, and optional secrets that cannot be noticed from their parent route. Warnings are configurable per game; the tool does not prescribe one ideal rhythm.
- **Verticality:** the section view carries elevation along the route. A drop must have a declared return or be one-way by design. After regeneration, report any new traversable connection the route graph did not declare; that may be an accidental bypass, not a bonus.
- **Visual semantics:** preview with neutral materials, gameplay-role colours and final mapped materials. A fork should still read in neutral form. Colour-blind and high-contrast previews use shape/light checks, not hue alone.

## Where it belongs in Foreplay

Keep the runtime contract and compiler in MPL runtime modules, and the authoring surface in the editor layer:

- `foreplay-ir`: `CavePlan`, IDs, digest rules and the typed commands that change a plan. Plan-to-scene application is a labelled `EditorCommand::Batch`; generated nodes have stable, ownership-tracked IDs.
- `foreplay-core`: route/clearance solving and occupancy queries, using `sdf_caves` for shell extraction and existing PCG primitives for rule-based scatter. This stays usable headlessly.
- `foreplay-editor`: the Journey, Plan/Section and Test views. Start this inside the World Forge/Worldcraft tool area rather than adding another unrelated mode. Picking, selection and focus follow the existing Worldcraft interaction contract.
- `foreplay-sim`: the route runner, controller proofs, sample captures and evidence records. A profile change or world revision makes its previous proofs stale.
- `foreplay-player` and `foreplay-render`: the real play preview and real-frame visibility captures. A separate toy camera or simplified collision path is not acceptable proof.
- `foreplay-harness` and `foreplay-verifier`: headless create/solve/inspect/test through the same commands, property tests for determinism, locked-region stability, clearance non-intrusion and stale-proposal rejection.

Build with the engine's licence boundary intact: no GPL editor/tooling dependency enters a runtime crate. Do not add a second scene graph, movement profile or material-role registry.

## Build order

### 1. Layout first

Ship `CavePlan` v1, journey-strip authoring, plan/section overlays, movement-profile binding, route preflight and undo/reopen.

**Pass when** a designer can lay out an entry, a landmark reveal, a fork, an optional reward and an exit; change a jump span until the bound profile rejects it; see exactly which edge fails; undo that change; and reopen the project with the same plan. No procedural rock is required.

### 2. Clearance becomes a cave

Add skeleton solving, protected-space fields, a deterministic constrained SDF shell around them, chunk ownership, locked regions and local re-solve.

**Pass when** the same plan and seed rebuild to the same digest; all critical edges and the optional route pass the real-controller runner; no collider enters protected space; a lock survives re-solve; and regenerating one area leaves unrelated chunks and their proof unchanged. Include a failed solve and show the geometry or metric that caused it.

### 3. Guidance and light earn their place

Add role-based blockout materials, funnel/sightline checks, landmark framing, light-intent zones, fog intent and real-render captures from eye height. Begin with one restrained cave style; do not make a style pack the foundation.

**Pass when** a fresh route reader can identify the main way at the first fork in the neutral-material view and describe the cue they used. Record the hit rate rather than claiming “readable”; an initial target is four of five first-time testers within five seconds without HUD markers. The same junction's side route should be noticed as optional, not mistaken for the only way forward.

### 4. Pacing, encounters and a repeatable workflow

Add encounter/rest/story sockets, beat-time and intensity summaries, “Play from here”, headless commands, a starter cave template, diagnostics that link back to the failing beat or edge, and a compact reported proof digest on the plan.

**Pass when** the sample journey survives edit → regenerate → play → diagnose → fix → revisit, both in the editor and through the harness; the harness and manual UI produce the same plan and proof; and the test template demonstrates reveal, main/side choice, a traversal change, a rest and a reward without being a showcase of every feature.

## Deliberately out of scope for v1

- Random tunnel aesthetics or a noise-slider collection as the primary interface.
- Automatically populating combat, story or rewards. The tool owns spaces, sockets, affordances and checks; game systems decide what happens there.
- Moving platforms, destructible geometry, vehicles and multiple player profiles. Start with one bound profile; add another only when the proof and clearance model already support it.
- Procedural dialogue, quests or “fun” scores. Tension and curiosity are review curves, not measured player emotion.
- Guaranteeing that every generated route is interesting. The tool should make intent visible, testable and cheap to revise; playtesting remains necessary.

## First task to give the builder

Implement milestone 1 only. Put `CavePlan` in `foreplay-ir`, bind it to an existing movement profile, add the three linked authoring views to the World Forge/Worldcraft area, and validate layout and route demands through typed commands. Use a small hand-built sample cave. Do not write the rock generator yet. Report the failing-edge experience, save/reopen, undo and the actual commands a headless caller uses.

