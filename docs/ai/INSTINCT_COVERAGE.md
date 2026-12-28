# Instinct motion coverage

Run from the repository root with a source tree followed by any number of local
Rehearsal pack directories. Each directory contains a manifest and a move table.

```sh
python3 scripts/instinct_coverage.py "$HOME/Projects" /path/to/pack > /tmp/coverage.md
```

The first table is discovery only. It searches GLB animation names and FBX/BVH
filenames for overlapping movement words. Counts include repeated builds,
different rigs and possible false matches such as “island” for “land”. A zero
can mean an unnamed take. Review candidate clips visually and check their
rights before using them. The scanner never imports animation keys into training.
It skips symlinks and .git, target and node_modules directories.

## Reading the pack tables

[Rehearsal pack export](../../crates/foreplay-rehearsal/src/pack.rs) writes a
local `splits.json` next to the manifest. Keep this sidecar private. It includes
relative paths, folder indices and move names, even for excluded clips.
It adds nothing to the distributed pack. The script checks its version, pack
checksum and split counts before reporting per-move membership.

* `train` and `holdout` describe assigned clips after selection and humanoid
  deduplication. Holdout means an unseen clip. Small sets can still have related
  takes on both sides. Check the family and universal group in the sidecar.
* `pair_split` means one universal family was partitioned by sample. Legacy
  manifest totals include this group on both sides. Treat it as weak evidence
  for generalization. Rows describe group assignment, not individual samples.
* `duplicate`, `excluded`, `skipped` and `study` describe unused source rows.
  Study-only rights always take precedence.
* Humanoid assignment is for the body model. Extra channels draw from the
  same partition when available. The ledger cannot establish channel coverage
  or the training history of a separately supplied face network.
* Old packs without the ledger show `unknown` and `study`. Never extrapolate
  membership from a name, an aggregate frame count, or another pack's split.

The ledger applies to the pack and Studio export path. External trainers and
the standalone folder command do not create it. Verify using
`cargo test --locked -p foreplay-rehearsal --lib pack::tests` and
`python3 scripts/test_instinct_coverage.py`.

## Reproduce the procedural temporal pilot

```sh
cargo test --locked --config 'profile.test.package.foreplay-rehearsal.opt-level=2' \
  -p foreplay-rehearsal --lib procedural_temporal_pilot -- --ignored --nocapture
```

The [pilot](../../crates/foreplay-rehearsal/src/temporal_pilot.rs) trains
six small networks from scratch using only Foreplay's procedural moves.
For each of seeds 17, 23 and 41, the two networks start with identical
weights and sample the same anchor poses. One also learns changes between
neighboring poses within each take. Both have 48 hidden units and receive
600 optimizer steps. The temporal network does extra work per step.

The pilot trains on two generated takes per family and holds out one whole
take with different parameters. It checks all 22 joint rotations and their
changes over each frame interval after mirrored pose inference, before IK.
Each result array contains mean angular errors in degrees in this order.

1. Pose, independent samples
2. Pose, temporal supervision
3. Change per frame, independent samples
4. Change per frame, temporal supervision

The comparison gives each family and each seed equal weight. The test can
complete with `accepted=false`. Promotion requires lower average change
error for every seed, over 1% overall improvement in change error, at most
1% worse overall pose error, and no family over 5% worse on either metric.
For a passing pilot only, setting `FOREPLAY_PILOT_DIR` to an existing local
directory saves seed 17 to a new `procedural-temporal-v1.bin` and refuses to
overwrite an existing file. The pilot measures interpolation on procedural
locomotion. It cannot validate naturalness on a captured performance, crowd
quality or replacement of the full body network.

## Transfer to unseen swimming strokes

The second pilot compares the original seed-17 locomotion model, Apex v6 and
two networks fitted from scratch, one with eight swim strokes added. The two
existing local FPINST01 networks are read for scoring only. Use a directory
containing `procedural-temporal-v1.bin` and `instinct.bin` (Apex).

```sh
FOREPLAY_PILOT_DIR="$PWD/assets-local" cargo test --locked \
  --config 'profile.test.package.foreplay-motion.opt-level=2' \
  --config 'profile.test.package.foreplay-rehearsal.opt-level=2' \
  -p foreplay-rehearsal --lib swim_transfer_pilot -- --ignored --nocapture
```

The line beginning `swim_pilot ` contains JSON. Its `split` array records each
ID, partition, frame count and frame rate. The three land variants use the
original [family_set recipes](../../crates/foreplay-rehearsal/src/temporal_pilot.rs).
A and B train the network, C tests it. Water IDs encode the stroke, ease and
breathing side. Each spans one loop at zero climb. Only the training partition
supplies gradients. It includes both original and mirrored poses. Crawl,
Dolphin and Frog stay out for all variants, phases and mirrors. The holdout
scores one full loop of each at ease 0 and breathing side −1.

The mixed network uses two hidden layers of width 96 and 1,800 optimizer steps.
The land-only control matches those settings, the seed and the land recipes.
Use that control to assess training on additional motions. The original v1
model differs in both width and training budget. The metrics array
gives raw angular errors before correction and contact deviations in mm after
half-strength advice. The position arrays are hands, feet and head, in order.
`unchanged_frames` counts frames where every joint remains within 0.01 mm of
the original plan, which may include solver fallback. The experiment never
uses absolute head stillness as a target.

Optional `FOREPLAY_SWIM_EXPORT_DIR` allows an exclusive write of
`procedural-swim-v2.bin` for a qualifying offline candidate only. It must
improve both mean angular errors in water versus v1, keep both land errors
within 5% of v1 and keep all tested contact deviations within 12.1 mm.
A pass alone does not qualify a model for a runtime default.

## Terra, Powder and Aqua specialists

```sh
export FOREPLAY_ADVISER_DIR="$(mktemp -d)"
cargo test --locked \
  --config 'profile.test.package.foreplay-motion.opt-level=2' \
  --config 'profile.test.package.foreplay-rehearsal.opt-level=2' \
  -p foreplay-rehearsal --lib train_adviser_bank -- --ignored --nocapture
cargo test --locked \
  --config 'profile.test.package.foreplay-motion.opt-level=2' \
  --config 'profile.test.package.foreplay-rehearsal.opt-level=2' \
  -p foreplay-rehearsal --lib compare_aqua_to_mixed -- --ignored --nocapture
```

The [training pilot](../../crates/foreplay-rehearsal/src/adviser_pilot.rs)
uses only procedural movement. Its three files never replace Apex. The
`bank_manifest`, `bank_score` and `bank_bridge` output lines contain JSON.
The manifests travel in the network source fields. Each role shares four
transition examples per neighboring role, made from the training takes.
Terra uses the land families above. Aqua uses the eight training strokes.
Powder uses a 120 Hz Wader with a 1.75 m build, two turn directions, and
4, 12, 24, 40 and 56 cm of compressible snow. Test depths are 18 and 34 cm.
Holdouts never supply optimizer samples.

Aqua also uses 112 kick drills. Each of 16 swimming takes supplies its
upper body to seven other kicks at the same ease. The drill copies both
complete leg chains relative to the hips with a deterministic phase offset.
It loops the kick at the original frequency. Back, arms, hands, head and
pelvis keep their source timing. The drill IDs record both sources and the
offset in frames. Only the original takes supply the eight handoffs.
These drills target accidental correlations between a kick and an arm pull.
They do not model the hydrodynamic feasibility of a new stroke.

Aqua trains for 3,600 updates. Terra and Powder retain 1,800. All three
use seed 17 and the same two 96-wide hidden layers. The comparison
regenerates the mixed v2 recipe from the original 28 training takes at
1,800 and 3,600 updates. To reuse the original frozen 1,800-step model,
set `FOREPLAY_MIXED_MODEL` to a file matching the recorded FNV-1a checksum
`43ac8287e6c42abb`. The primary test uses Crawl, Dolphin and Frog with
ease 0 and side −1. Mean pose and inter-frame rotation change must both
improve against both baselines. Contact residuals must stay within 12.1 mm
without an unchanged frame. The `water_compare` lines report aggregate
errors. The `water_details` line records per-take metrics and checksums.
A secondary test uses ease 0.5 and side +1 on those same families. Several
stroke plans vary little with those controls, so the secondary results
remain separate from the primary mean.

Load `AdviserBank::load(dir)` once and keep one `AdviserRoute::default()`
per actor. Advance `route.step([land, powder, water], dt_s)` on the simulation
clock. Pass its result to `bank.advise(&sk, &body, 0.5, weights, &mut globals)`.
Already smoothed inputs can bypass the route. The bank blends predicted
turns before one contact solve. A 90 ms response smooths abrupt changes.

For water handoffs, keep one `AdviserHistory::default()` per actor. Call
`history.advise(&bank, &sk, &body, 0.5, weights, pose_dt_s, &mut globals)`
instead of also applying stateless advice. Supply elapsed time between
evaluated poses. The crossing samples at 30 Hz while its route runs at
120 Hz. Reset history after a teleport or a rig change. During a water
blend it filters only the difference between plan and advice over 50 ms.
A second contact pass reestablishes the moving targets. A residual over
12 mm discards the filtered candidate. Pure endpoints and dry handoffs
keep the stateless bank’s result exactly.

### Local comparison on the three excluded stroke families

| Body model | Updates | Pose ° | Rotation change °/frame |
|---|---:|---:|---:|
| Frozen mixed v2 | 1,800 | 10.541 | 1.768 |
| Mixed v2 with the same budget as Aqua | 3,600 | 11.099 | 2.018 |
| Aqua v3 with kick drills | 3,600 | 8.828 | 1.485 |

Aqua improved both raw measures on each of the three held-out strokes.
Most of the pose gain came from Frog (11.812° to 7.047°). Crawl improved
only slightly (13.342° to 13.254°). The highest Aqua hand, foot and head
residuals were 4.922, 0.171 and 0.736 mm. The second cadence set gave
8.786° and 1.462°/frame for Aqua. The model file checksum (FNV-1a) was
`e097dceb01c92c19`. Repeating training reproduced all three adviser files.

Each synthetic handoff lasts 48 frames. The requested surface switches
halfway through. Each probe tracks the largest frame-to-frame rotation
change error relative to the plan, averaged across 22 world-space joints.
The variant starts eight frames later and uses ease 0.5 and side +1 in water.

| Mean peak error | Hard switch | Route alone | Route and history |
|---|---:|---:|---:|
| Original snow to water | 2.582° | 2.235° | 1.116° |
| Variant snow to water | 2.014° | 0.922° | 0.858° |
| All 18 original handoffs | 2.515° | 1.871° | 1.332° |
| All 18 variants | 2.795° | 1.964° | 1.908° |

The original snow to water mean improved over the previous bank’s 1.526°.
Two original probes worsened against the new route alone. Snow to Dolphin
rose from 0.671° to 0.742° and running to Dolphin from 0.714° to 0.833°.
Largest contact errors were 4.787 mm for the originals and 9.726 mm for the
variants. The training test prints `bank_bridge` and `variant_bridge`
records and checks the means per direction and the pure endpoints. The
procedural results do not establish agreement with recorded human swimming.
