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

## Detail mesh

`makehuman_detail.psdm` (built locally by `scripts/persona/fetch_mhr.sh`, not committed)
is MakeHuman's base mesh (`makehuman/data/3dobjs/base.obj`, body group), released
by its copyright holders as CC0 in 2020 (github.com/makehumancommunity/makehuman),
wrapped onto the MHR mean body with a binding computed by
`scripts/persona/makehuman_detail.py`.
