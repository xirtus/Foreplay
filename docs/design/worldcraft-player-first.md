# Worldcraft · Build by playing

[Open the Ridge Pass study](worldcraft.html) · [Preview](ridge-pass.png)

**The first five minutes should produce a rule the player can explain, play, and change.** Start with a courier outside a closed gate. Let the player discover the lever, connect it, and walk through. Later they can turn this tiny encounter into a quest or copy it to another gate.

The HTML study demonstrates a subset with local state, two scripted chat intents and simple animation. It has no engine, model, microphone, or MCP connection. The following is a design proposal.

## Keep the hands predictable

Gemini’s Worldcraft UI report gives us Add, Assign, brushes and Ask. Its Pro Symbolic HUD and manual parity audit give experienced creators five zones and a route to specialist tools. Keep that layout available via Tab. Start first-time players with the scene, Try, a small Add strip and Ask. Show Undo after an edit. Reveal only the current selection’s tools. Keep a pinned brush active across selections until dismissed.

| Player habit | Foreplay interaction |
|---|---|
| [Minecraft pick block](https://edusupport.minecraft.net/hc/en-us/articles/360047116832-Minecraft-keyboard-and-mouse-controls) | Sample a placed object into a stable quick slot. Offer **Look**, **Behavior** or **Both**. Show external references that need rebinding before stamping. |
| [The Sims build controls](https://help.ea.com/en/articles/the-sims/the-sims-4/make-objects-bigger/) | Grab the thing at the scale you mean. Select a chair, step up to the room, then move the furnished room with its internal rules intact. |
| [Cities road tools and info views](https://www.paradoxinteractive.com/games/cities-skylines-ii/features/road-tools) | Draw a path, then show who can follow it. Mark the first unreachable segment on the path. Fade the overlay when the tool closes. |

Use a stable action order. A character gets **Move · Feel · Talk · Link · More**. Ground gets **Place · Shape · Paint · Path · More**. Hover only highlights. Click selects, hold opens the same choices radially, Escape backs out one step. A controller uses focus, confirm, back and shoulder cycling. Every hold or drag has a tap equivalent. Offer text labels, high contrast, reduced motion and a searchable tool list. Suppress editor shortcuts while composing. Never move a button under the pointer.

## Make behavior visible

- **Movement.** Hold Try, run and jump once. Freeze at the missed ledge. Show the actual take as a ghost and the intended landing as a handle. Drag the handle to preview a change in jump impulse with gravity fixed. Mark impossible targets. Replay identical input before keeping. Ask whether this affects the character or a shared preset. Keep acceleration, braking, turn radius, slope limits, climb, swim and camera under Feel. Open blend spaces, foot IK, retargeting and per-bone masks in Locomotion Studio with the same selection and playhead. Distinguish controller changes from animation changes.
- **RPG.** Pin the keeper, brass pass and gate. Choose “When I finish talking to Keeper, give me Pass once.” Add “When I use Gate, require Pass. Otherwise point me to Keeper.” Show a sentence with editable nouns, event, condition, success and fallback. Test without the pass, with it, and after a second conversation. Clicking a failed condition highlights the missing item and its source. Dialogue, inventory, objectives, factions, schedules, abilities and rewards use the same event and condition controls. Expand branches into a graph on demand.
- **World and presentation.** Drag a patrol along the same path used to build a road. Pick the sky for time and weather. Pick a sound for its audible radius. Record a camera move by walking it. Pin an onscreen HUD element to a value by picking the character and its stamina. Keep numeric fields, timelines, source and performance probes one level deeper.

## Ask while pointing

Tap Ask or use push-to-talk. Say “When I pull **this** [lever], open **that** [gate].” Each pick inserts a removable, named chip. Focus it to frame the object. When objects overlap, cycle through candidates. Let the player finish speaking before resolving missing slots. If two gates qualify, highlight both and ask which one. No silent guesses. Show the same editable sentence for manual links and agent proposals.

Use a small bubble beside the selection, clamped away from the target. Collapse it to the proposal while testing. Keep conversation history in a drawer. Make microphone use explicit, show the transcript, and send only selected context by default. A local menu must complete the same interaction with no agent connected.

[Epic’s Unreal Canvas](https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-canvas-in-unreal-engine) already supports scene annotations, reusable workflows and bringing generated content back into the level. [UE 5.9 Assistant and MCP](https://www.unrealengine.com/news/unreal-engine-5-9-is-now-available) also offer gameplay testing and links into edited graphs. Foreplay’s opportunity is to make a **playable comparison** the result of every proposal. Keep a small strip of takes tied to a place, starting state and recorded inputs. Choosing one replays the outcome. Open a larger reference board only when comparing many alternatives.

## Implementation order

1. **Protect the scene.** In [spatial_agent.rs](../../crates/foreplay-editor/src/worldcraft/spatial_agent.rs) recipes execute immediately, unmatched prompts spawn a generic cluster and cancellation undoes a count of history entries. An intervening manual edit could be undone. Replace this path with a draft on a cloned scene. Unsupported requests ask for clarification. Cancel discards the clone. Keep checks the scene revision and target generations, then calls the editor’s command dispatcher once with a labeled [EditorCommand::Batch](../../crates/foreplay-ir/src/lib.rs). On conflict, refresh the proposal. Test invalid subcommands, concurrent edits, undo and redo.
2. **One real rule.** Extend [viewport picking](../../crates/foreplay-editor/src/worldcraft/diegetic_overlay.rs) beyond ground projection to resolve node, surface hit and depth. Use typed event and action compatibility. Implement and test lever activation and gate collision in the player. Verify the courier can actually pass. A drawn wire alone cannot establish that. Limit [Atlas suggestions](../../crates/foreplay-atlas/src/diegetic_mcp_director.rs) to working actions.
3. **Share the operation.** Give manual UI and the [harness](../../crates/foreplay-harness/src/lib.rs) the same inspect, propose and test operations. Return target IDs, revision, affected nodes and test results. Keep final approval in the editor. Store rules in foreplay-ir. Show the same rule in the sentence, graph and source views. Add speech as another input after text works.
4. **Expand by playtest.** Add the missed jump, then the keeper quest. Test with first-time builders on mouse and controller. Proposed targets are four of five connecting the gate unaided within a minute, all five recovering from a wrong link, and zero lost manual edits. Compare against today’s seven-mode rail. Record time to first successful play, wrong selections and whether players can explain the rule. These are targets, not measured results.

Local references include the [UE editor study](../ports/ue59-editor-app-and-rea-binary/01_rea_editor_toolkit_study.md), [RPG audit](../ports/moores-rpg/01_feature_audit.md), [Worldcraft shell](../../crates/foreplay-editor/src/worldcraft/mod.rs) and [Locomotion Studio](../../crates/foreplay-editor/src/locomotion_studio.rs).
