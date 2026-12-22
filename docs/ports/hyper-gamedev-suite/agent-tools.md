# Hyper agent tools

Use the read-only harness to inspect the [implementation scorecard](parity.json), validate the two original IR scenes, or replay a local gameplay check. The scorecard and two IR scenes are embedded at compile time. The optional mounted checks require the project archive. Rebuild after changing a fixture or the scorecard. None of these tools accepts a file path, script or user-supplied scene.

## CLI

```sh
cargo build --release --offline --locked -p foreplay-harness
target/release/foreplay-harness hyper scorecard
target/release/foreplay-harness hyper scorecard 93
target/release/foreplay-harness hyper inspect last_beacon
target/release/foreplay-harness hyper inspect combat_arena
target/release/foreplay-harness hyper smoke
target/release/foreplay-harness project capabilities
target/release/foreplay-harness project context last_beacon 2:1 3:1 --details --links
target/release/foreplay-harness project run-context relay 300
```

* **Scorecard** checks IDs 1–93 for completeness and uniqueness, then checks status totals against the rows. A query for one ID narrows the rows. Top-level totals still refer to the complete project. A source index entry alone cannot demonstrate runtime parity.
* **Inspect** parses the selected [campaign](../../../templates/hyper-rpg/last_beacon.fscn) or [arena](../../../templates/hyper-rpg/combat_arena.fscn), checks one root, parent chains, signal endpoints, positions and key groups, then hydrates the scene. The result exposes node identities and groups, selected authored tuning, active generic hydration systems and an initial checksum. Generic hydration does not execute campaign objectives.
* **Smoke** exercises the authored arena ability and the [local two-client race](session.md). The full Last Beacon campaign also runs through the player verifier. The first integrated run completed at tick 5,965, checked 9,600 frames and finished with 240 XP and 42 gold. Its trace hash was `4fbc0f23a3d7c9e6` and its final state hash was `d76f510b518ae584`. The arena replay checks the target and mana before use, after use and after cooldown recovery. The initial run changed mana from 80 to 60 to 40 and target health from 2,100 to 2,062 to 2,024. An immediate second request was refused without changing either combatant. The ability became available again after 60 simulation ticks. These checks cover headless gameplay only.

**Capabilities** reports the [local room provider](session.md#local-room-provider) and its limits, even when the private mount is absent. Querying it never opens a socket or inspects live players.

## Selection and bounded runs

**Context** returns a read-only selection in JSON and Markdown. Pass up to 64 distinct generation-qualified IDs or omit them for IR order. The default preview includes eight actors and the maximum is 16. Each row names its top-level actor, the next actor in the preview, and safe resource basenames. A reference does not establish that the resource is installed. Optional details include positions and a fixed set of numeric or boolean fields. Optional links include up to four incoming or outgoing signal connections per actor by default, with a maximum of eight. Truncation is explicit. A stale ID or invalid parent chain rejects the selection. The full workspace server can also preview its current IR via `scene: "active"`.

**Run context** opens a fresh local campaign under `port_mounts/port-archives/hyper-gamedev-suite`. It drives a short approach using ordinary controls. Specify 1–600 ticks at 120 Hz. Each result includes measured before and after state, the displacement in metres, the approached actor, and membership changes within three metres and among responding actors. A shorter run may finish before reaching the exhibit. No campaign is saved. The server does no mounting or simulation during discovery or selection.

| Exhibit | Example ticks | Observable result |
|---|---:|---|
| `relay` | 300 | Pressure control changes sun pitch |
| `hints` | 300 | Input hint becomes active |
| `bubbles` | 200 | Interaction opens the information board |
| `residents` | 180 | Nearby resident responds to the player |

**Source boundary.** The [typed helpers](../../../crates/foreplay-player/src/hyper/workbench.rs) adapt the array changes, looped index and actor attachment queries of `BML_Generic` (493) and `BFL_Generic` (520), and the separate value channels and numeric rounding of `BFL_GenericValue` (521). IR parentage models attachment. These selected operations leave other Generic functions unverified. The [selection bridge](../../../crates/foreplay-harness/src/hyper/context.rs) follows `FSelectionCaptureOptions`, `AddActorDataToContext`, `AddAssetDataToContext`, `AddBlueprintNodesToContext` and `AppendSelectionMarkdown` from `HyperAIStudioLite/Private/Framework/HyperAIStudioFramework.h/.cpp`. It uses IR signals for links. The four campaign checks are native Foreplay extensions. No Blueprint pin interpreter, editor clipboard, model provider, external configuration or script execution is involved. These measurements do not establish independent equivalence of rows 83 and 93.

## Stdio

Launch `target/release/foreplay-harness hyper mcp-stdio` for the restricted interface. The existing `mcp-stdio` command also exposes the six tools alongside its broader workspace APIs. Use the restricted process for a read-only client.

Each line is a separate JSON-RPC message. Initialization notifications produce no output. Tool results expose JSON through `structuredContent`. The text block mirrors that JSON except for selection previews, where it contains the Markdown. Invalid tool arguments return error code `-32602`. A failed gameplay check returns a tool result with `isError` set.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"local-audit","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"hyper.scorecard","arguments":{"id":93}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"hyper.inspect","arguments":{"scene":"last_beacon"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"hyper.smoke","arguments":{}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"project.context","arguments":{"scene":"last_beacon","nodes":["2:1"],"details":true,"links":true}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"project.run_context","arguments":{"exhibit":"hints","ticks":300}}}
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"project.capabilities","arguments":{}}}
```

## Verification

```sh
cargo test --release --offline --locked -p foreplay-harness --lib hyper::
# With the local archive
cargo test --release --offline --locked -p foreplay-harness --lib -- hyper::context --include-ignored
cargo test --release --offline --locked -p foreplay-player --lib -- hyper::workbench --include-ignored
cargo test --release --offline --locked -p foreplay-harness --test hyper_stdio
```

[Unit tests](../../../crates/foreplay-harness/src/hyper.rs) check both RPC dispatch paths and preserve the current workspace. The [process test](../../../crates/foreplay-harness/tests/hyper_stdio.rs) launches the executable with actual pipes, checks notification silence and denial of a workspace export, and compares the replies to fresh CLI executions. This is the measured scope of scorecard row 93. Visual authoring, external AI services and automated scene mutation are outside this tool surface.
