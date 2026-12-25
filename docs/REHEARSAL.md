# Rehearsal: learn from a folder of animations

Rehearsal is how [Instinct](LEARNED_ANIMATION.md) gets its Muscle Memory.

One command. Give it a folder; it reads every move in it, puts each one on our skeleton, measures
it, shows what our own moves lack, and trains the network that fills in a natural body.

```
cargo run --release -p foreplay-rehearsal -- FOLDER [OUT] [--minutes 2] [--size 128] [--against OLD] [--study]
```

## Shareable Instinct Packs (`.fipack` / `FPACK02` Multi-Bus Isolation)

To train across multiple folders and export a verified, shareable `.fipack` bundle (`FPACK02`
multi-bus container with metadata JSON + FNV-1a 64-bit checksum — **never** raw animation clips
or third-party keyframes):

Every rig class lives on its own strictly isolated OSC/MIDI-style bus with **zero shared weights**
and checked runtime routing (`RigClass`, `namespace`, `schema_hash`, `InstinctBus`):

- `/rig/biped/core` (`FPINST01`): fixed 18→22 humanoid Instinct network.
- `/rig/biped/anatomy` (`FPINST02`): pelvic, chest, and soft-tissue extra bones on a biped.
- `/rig/biped/aux` (`FPINST02`): fingers, jaw, eyes, hair, cloth, and non-anatomy extra bones on a biped.
- `/rig/quadruped` (`FPINST02`): horses, dogs, wolves, deer, and 4-legged skeletons.
- `/rig/arachnid` (`FPINST02`): 8-legged spiders and similar rigs.
- `/rig/avian` (`FPINST02`): birds and winged creatures.
- `/rig/custom/<slug>` (`FPINST02`): any other articulated skeleton topology.

Mixed folders (humans + horses + spiders in one batch) are strictly partitioned by
`(RigClass, namespace, schema_hash)` during scanning, training, packing, and runtime routing.
Calling `RigInstinct::apply_checked` or `InstinctBus::apply_checked` with a mismatched `RigClass`
returns `Err(RigError::ClassMismatch { .. })` with **zero bone mutation**.

`InstinctPack::from_bytes` and `rehearse inspect` remain 100% backwards-compatible with legacy
`FPACK01` packs.

```
cargo run --release -p foreplay-rehearsal -- pack \
  --name "My Pack" \
  [--author "Your Name"] \
  [--description "What it covers"] \
  [--version 1.0.0] \
  [--license open|private] \
  --out /path/outside/any/git/repo \
  [--minutes 2] [--size 128] [--against OLD] \
  [--rig auto|humanoid|universal] \
  [--aux-bones bone1,bone2] \
  [--tips tip1,tip2] \
  [--include PAT] [--exclude PAT] \
  FOLDER [FOLDER2 ...]
```

- `--rig auto` (default): fits humanoid rigs (and automatically trains `aux` for any animated extra
  bones); falls back to universal rig auto-discovery when no humanoid clips are found.
- `--rig humanoid`: humanoid + extra `aux` bones only.
- `--rig universal`: auto-discovers `(root, tips, channels, scale)` for any articulated skeleton.
- `--aux-bones CSV`: force-include specific extra bones on humanoid rigs even if subtle/near-static.
- `--tips CSV`: override auto-discovered leaf end-effector tips for universal rigs.

This writes `<slug>.fipack`, `instinct.bin`, `report.html`, `moves.tsv`, and `manifest.json` to
`--out` (still refusing any path inside a git repository). A pack is marked `shareable: true` only
when `--license open` **and** every trained source clip is marked `open` in its folder's
`rights.txt`; mixing in private clips automatically marks `shareable: false` and prints a warning.

Inspect and verify any `.fipack` (`FPACK01` or `FPACK02`):

```
cargo run --release -p foreplay-rehearsal -- inspect /path/to/pack.fipack
```

## Instinct Studio (desktop GUI)

Build and launch the one-stop desktop trainer and `.fipack` inspector (gated behind the `app`
feature so headless CLI builds stay minimal):

```
cargo run --release -p foreplay-rehearsal --features app --bin instinct-studio
```

1. **Load Folders** (drag-and-drop, path input, or OS picker), apply include/exclude filters, and
   inspect discovered clips with skeleton fit status, duration, and rights badges.
2. **Pack Settings**: set name, author, description, license, hidden width (`128`/`256`), training
   minutes, and output directory (defaults to `~/InstinctPacks/<slug>`).
3. **Train & Export `.fipack`** with live progress bar and cancel button, or switch to the
   **Inspect `.fipack`** tab to check packs shared by others.

`OUT` (default `../rehearsal`) gets:

| File | What it is |
|---|---|
| `report.html` | Every move as a drawing with its timing, speed and lean, and a table of what our own moves do not cover yet, worst first. Start here. |
| `moves.tsv` | The same numbers for a script. |
| `instinct.bin` | The trained network, for `foreplay_motion::instinct::Instinct`. |

`--study` measures and does not train. `--size` is the width of the network's two layers: 128 for a
few hundred moves, 256 for thousands. `--against old/instinct.bin` tests an earlier network on the
same moves, so you see whether the new one is better.

## What it reads

- GLB, and glTF with its `.bin` beside it
- FBX, binary and plain text, from version 7 on
- BVH
- Unreal `.uasset` animations as an editor project keeps them (checked with 4.27, 5.0 and 5.3 to
  5.5). Nothing has to be exported and Unreal is not needed. Files packaged for a
  game hold no such keys and are refused.
- `.fpclip` with its `.fpclip.fp` beside it: clips mounted for the engine (`port_mounts/port-archives`).
  Leave out the ones whose `manifest.json` calls them additive.

One folder may mix all of these, and any skeletons: Unreal, Mixamo, Motifect, Blender rigs and most
others are told apart by bone names and by which way the bones run. If a file has no rest pose, the
way its bones turn is worked out from the moves. Creatures and moves that only add to another move
are left out; the report says what was skipped and why.

Packs hold many copies of one move, under other names and on other skeletons. The best copy of each
trains, the others do not, also when they are mirrored. So no move is tested that was learned.

## What may go where

`OUT` must lie outside any git repository, and the tool refuses otherwise. A folder can say what is
allowed with a `rights.txt`:

```
private                 # the whole folder: train, the result stays with us
open     our-own/       # made by us or under an open licence: may be given away
study    bought/pack-x  # its licence rules out training: measure only
```

Without one, files made by Mixamo are measured only (Adobe's additional Mixamo terms, section 1,
rule out training on them) and everything else trains a private file. `instinct.bin` lists what it
learned from and says on its first line whether it may be published.

## For an agent doing the next batch

1. Read the pack's licence and write `rights.txt`.
2. Run the command. Look at the drawings: a person should look like a person in every one.
3. Take the folder with the lowest "poses we already come near". Read its timing, speeds and leans
   from `moves.tsv`.
4. Write the move with our own code in `foreplay-motion`: plan hips, hands, feet and head, let
   `Instinct::fill` find the rest, and let `comfort::Body` keep it easy on the joints. Copy no keys.
5. Run it again. `measure::Ours` lists the poses we own; add the new move there, and the gap closes
   in the table.

## Four-legged animals

`cargo run --release -p foreplay-rehearsal -- FOLDER OUT --swings` measures how weapons are swung: speed of
tip and hand, wind-up, turn of hips and chest, steps, elbow and the time to the next blow, for each kind of
weapon it finds in the file names, with our own cuts below. `EACH_SWING=1` lists every single blow.

`cargo run --release -p foreplay-rehearsal -- FOLDER --animals` reads every four-legged move in the folder and
prints how the animal goes, in the terms of `foreplay-fauna`'s `Gait`: when each foot lands, how long it stands, how
high it lifts, and how body, back, neck and head ride. Then it learns one small rule: how much of a leg's lean and
shortening the bone inside the body takes. The folder needs one idle to measure from. It writes no file.

From a horse's walk, trot, canter and gallop: the upper bone takes 0.54 of the lean and 0.70 of the shortening in
front, 0.46 and 0.43 behind, and that explains all four gaits to 2 to 3 degrees. `Walker` in `foreplay-fauna` moves
every animal by it. It knows the joint names of Auto-Rig Pro and of 3ds Max's Biped; add another skeleton in
`Beast::of`. It also prints how each leg bone leans as the foot lands and in the middle of its stance, which is what
papers on filmed animals give.

`cargo run --release -p foreplay-rehearsal -- FOLDER --swimmers` measures whatever swims: beats a second, up and down
or from side to side, and for each joint from snout to tail how far it swings (in body lengths) and how much later than
the tail tip (in parts of a beat). Hold that against a measured animal before you believe a clip.

An Unreal creature needs its skeleton (`..._Skeleton.uasset`) in the folder of its moves or in one beside it.

## How well it works

3,972 moves on 26 kinds of skeleton, read and fitted in about 10 seconds, joints within 5.0 cm on
average (bodies differ in build). 2,262 are left without copies. After seven minutes of training on
1,933 of them with `--size 256`, tested on the 329 others and told only where hips, hands, feet and
head are:

| Average distance from the real move | standing easy, then reaching | trained on 273 moves | trained on 1,933 |
|---|---|---|---|
| elbows | 11.5 cm | 6.6 cm | 4.6 cm |
| knees | 6.3 cm | 4.3 cm | 3.3 cm |
| shoulders | 14.8 cm | 5.4 cm | 3.6 cm |

Not there yet: fingers, two people in one move, tools in the hand, and timing (the network
knows poses, not when they happen).
