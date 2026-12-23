# REA study card: Pose-space correctives (register T20)

**Reference (public manuals, read 2026-12-22):**
<https://www.sidefx.com/docs/houdini/nodes/sop/kinefx--jointdeform.html>,
<https://www.sidefx.com/docs/houdini/character/kinefx/overview.html>
**Implementation:** `crates/foreplay-polyamour/src/pose_corrective.rs` (`CorrectiveRig`, `CorrectiveSpec`)
**Provenance:** clean-room. We read only the public manual pages, which are summarised below in our own words. The tests use a procedural tube and do not use any external asset.

## What the Houdini tool does (our summary)

Joint Deform skins a captured mesh to an animated skeleton. Linear skinning is the fast default, but it loses volume when a joint bends or twists. Dual-quaternion skinning keeps more volume, and a per-point attribute can blend the two methods. The pose-space correctives used in KineFX rigs add a sculpted shape that turns on as a driver joint rotates. This fixes what skinning alone cannot.

## What Polymour does differently (real-time angle)

- **Fixed, documented order:** LBS first, then correctives, then normals. Deltas are stored in bind space and carried by each vertex's blended skin matrix. `bind_targets_from_posed_sculpt` converts a sculpt made on the posed mesh into a bind-space target, so artists can sculpt in pose.
- **Two pose readers.** The first is a signed hinge angle, read from the twist part of a swing–twist decomposition about the hinge axis, with linear or smoothstep falloff between sorted keys. The second is an interpolating Gaussian RBF over swing plus weighted twist. Both are exact at their keys.
- **One shared evaluator.** Deltas are stored as Persona's quantised sparse bases (`PersonaMorphSpace`), and the summed delta comes from Persona's `sample`. That is the same evaluator the character stack uses, so it is not duplicated here. Storage costs about 10 bytes per moved vertex and is reported by `delta_storage_bytes`.
- **Inspectable and safe.** `weights()` returns the driver value and each key's weight. A missing driver returns zero weights with `missing_driver: true`, and the mesh falls back to plain LBS.

## Acceptance tests (`pose_corrective::tests`)

| Gate | Test |
|---|---|
| Elbow at 90° and 135° reproduces the sculpted target within 1e-4 | `hinge_corrective_hits_targets_and_is_smooth_between` |
| 112.5° gives weights 0.5 / 0.5; held-out 60/112.5/125° collapse less than LBS | same |
| Sweep 0→150° in 1° steps has no jump (max vertex step < 3 cm) | same |
| Compact storage is smaller than dense; normals are finite after correction | same |
| Missing driver: output equals LBS | `missing_driver_falls_back_to_lbs` |
| RBF reader is exact at its keys and deterministic | `rbf_reader_is_exact_at_keys_and_deterministic` |

## Not yet done

- No GPU skinning path and no LOD transfer of deltas. The register gate "correctives survive LOD" is still open.
- No SOP node wiring. There is no dual-quaternion skinning baseline to compare against.
- `PersonaMorphSpace::sample` allocates on every call. A non-allocating accumulate API in Persona, owned by the Persona thread, would remove that cost.
