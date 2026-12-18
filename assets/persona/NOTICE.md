# Persona body shape data

`mhr_lod1_body20.pssp` (built locally by `scripts/persona/fetch_mhr.sh`, not committed)
holds the mean body, the first 20 body identity components, triangles and UVs of
MHR (Momentum Human Rig) by Meta Platforms, Inc., converted to Persona's own file
layout. MHR is licensed under the Apache License 2.0:
https://github.com/facebookresearch/MHR (LICENSE). Changes: unit conversion to
metres, components 20+ (head, hands, expressions) dropped, a per-vertex region tag (torso, thigh, upper arm, arm) added from the skin weights.

When a build ships this file, ship this notice and the Apache-2.0 licence text with it.
All code that reads and evaluates it (crates/foreplay-persona/src/shape_space.rs) is
Foreplay's own, MPL-2.0. MetaHuman and other closed models are visual references only
and are never fitted to or read.

`mhr_lod0_body20.pssp` is the same for MHR's finest mesh (lod0). `*.psrig` files
hold MHR's skeleton (joint names, parents, rest positions from its offsets and
pre-rotations) and per-vertex skin weights, converted by
`scripts/persona/mhr_to_psrig.py`. Persona adds its own toe joints and its own
anatomy (crates/foreplay-persona/src/anatomy/, MPL-2.0): no anatomy atlas data
(e.g. BodyParts3D) is used; bone, muscle, tendon and fat placement is written
from standard anatomy proportions. Humanoit (MIT) was studied for approach only;
none of its code or data is copied.
