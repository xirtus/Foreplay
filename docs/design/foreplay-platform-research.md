# Research plan for modular execution and a premium default world

## Choose a typed execution plan

The independent research pass proposed assembling a typed schedule from
the project's module selection, generating the mechanic map from that same
composition, and using a seeded playable sandbox as the integration fixture.
Gemini's strongest additions are reversible settings migrations, logical
module boundaries within cohesive Rust crates, and selective fusion of
identical work across systems.

Combine those ideas in one experiment. Authors write readable Rust modules
and use typed profiles and scene bindings. The runner resolves those
declarations into a schedule and resource binding plan when opening a project.
That plan identifies the phase of each system, the state it owns, the outputs
it publishes, and the exact versions of provider data. The game map exposes
that plan to tools. A runtime receipt shows the part that executed. The same
composition can validate a game-owned module or a compatible mod.

This is the part worth building that resembles a compiler. It compiles a
description of a project's wiring and execution constraints. Rust remains
the language for gameplay implementations. Start with the existing
`WaterProvider`, `WaterWorld`, `WorldQuery` and Bevy ECS schedules. Validate
declared access and dependency order when composing the project, then
validate again when applying a mod or choosing a device-dependent profile.

## Strongest first experiment

1. Add a revision-tagged, typed water query batch for a fixed simulation tick.
   Have two real consumers in one route request the same samples, such as a
   boat's water contacts and the wake/audio response for those contacts.
   Measure duplicate query calls before introducing reuse. Share work only
   for identical provider revision, tick, inputs, coordinates, and precision.
   Keep mutable solver stages, feedback edges, and CPU/GPU authority boundaries
   explicit. Use resident GPU resources where the rendering path already does.
2. Switch between the analytic water and Neptune in a staged session. Exercise
   one real water-settings schema upgrade and keep provider-only values
   recoverable on reversal. Check that moving v1 → v2 → v1 restores the
   original values and that a representable v2 edit survives going back.
   Record migration decisions by field. Keep stable human-facing capability
   IDs with versioned schema identity and exact provider revision.
3. Run the whole slice through one reproducible sandbox route with a dry
   tunnel, road crossing, a launch or dock, and recovery onto dry land.
   Pin input, content revision, seed, camera, quality settings and hardware.
   The build map must identify the providers and consumers. Capture resolver,
   activation, behavior, and performance receipts from ordinary project
   launch. Demonstrate a presentation-only swap and a separate simulation swap.

Compare the composed path to a direct path doing the same work. Use at least
three warmed captures, publish the variance, and use a provisional 5% p95
frame-time overhead limit for CPU and GPU measured separately. Require the
same authoritative digest on a presentation change and repeatable runs per
simulation provider. Fail if a rejected migration changes the source files
or running world, or if a declaration appears as active without an execution
receipt. Require zero steady-state GPU readbacks and avoid new recurring
buffer allocations in the tested optical path. These are proposed gates for
the experiment.

The headless gameplay proof and embedded sandbox map exist on the
`codex/project-capabilities` branch. Use `ExperienceSwitch::commit` for the
staging pattern. The newer Studio/render checkout also has the resident
Rays House backend and allocation checks in the unified pipeline. Use the
render seams when bringing the project resolver across the two development
lines. Keep the portable route runnable in a clean checkout.

After that gate, give humans and agents a before-and-after playback of an
actual project upgrade. Make each proposed change produce a system-map
diff, a migration report, two render captures, and a named behavior replay.
An engine improvement can then be proposed for a family's worth of games
with the same evidence format. Use the existing `ModOverlayResourceSource`
and typed visual graph compilation paths for the first mod comparison.
Include one data or graph extension and one restricted gameplay extension
through the same project resolver.

## Rank the remaining research

| Direction | Decision | First proof or reason to defer |
| --- | --- | --- |
| Logical module boundaries and schedule validation | Adopt in the pilot | Resolve two modules, detect an unsatisfied dependency or a conflicting state owner, and report the source of the conflict. Measure clean and incremental build times before splitting crates or adopting patching tools. |
| Bidirectional migrations | Adopt in the pilot | Test one real tune upgrade with exact round trips where representable, preserved original values for unsupported fields, and an actionable failure. Cambria provides a precedent for translating across schema versions. |
| Equality saturation and shader linking | Explore after one real duplicated computation | Start with explicit reuse of exact immutable samples. Consider an e-graph when multiple legal execution rewrites and a cost model exist. Late binding of shader resources has its own GPU contract and verification. |
| Copy-on-write rollback | Benchmark after logical snapshots | Compare the current rollback path with portable dirty-chunk snapshots. Attribute changes by logical state owner. An OS-backed prototype belongs in `foreplay-platform` and earns follow-up if it halves p95 restore time across an eight-tick rollback on supported targets with identical digests and a portable fallback. |
| Late-stage warp | Run as an optional presentation experiment | The existing `late_frame_warp` GPU helper reads pixels back. Test a resident presentation path and measure input-to-display response plus error on translation, revealed surfaces, transparent water, and HUD. Keep the base rendering cadence and simulation work visible in the results. |
| Differentiable or distilled coupling | Explore as offline tuning first | Fit water or locomotion settings against an existing replay. Compare with a simple search and evaluate on withheld scenes and extremes. Keep the reference solver as the gameplay baseline. |
| Native Rust function hot-patching | Explore after restart and restore | Measure edit-to-play latency and state recovery through normal rebuilds first. Treat in-process patching as a development experiment gated by code and state layout compatibility. |

For optimizer background, see the [egglog research paper](https://arxiv.org/abs/2304.04332).
For versioned translation, see [Project Cambria](https://www.inkandswitch.com/cambria/).
Use the [platform plan](foreplay-game-platform.md) for default sandbox and mod
release gates.
