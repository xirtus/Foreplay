# Rehearsal: learn from a folder of animations

Rehearsal is how [Instinct](LEARNED_ANIMATION.md) gets its Muscle Memory.

One command. Give it a folder; it reads every move in it, puts each one on our skeleton, measures
it, shows what our own moves lack, and trains the network that fills in a natural body.

```
cargo run --release -p foreplay-rehearsal -- FOLDER [OUT] [--minutes 2] [--study]
```

`OUT` (default `../rehearsal`) gets:

| File | What it is |
|---|---|
| `report.html` | Every move as a drawing with its timing, speed and lean, and a table of what our own moves do not cover yet, worst first. Start here. |
| `moves.tsv` | The same numbers for a script. |
| `instinct.bin` | The trained network, for `foreplay_motion::instinct::Instinct`. |

`--study` measures and does not train.

## What it reads

GLB, glTF with its `.bin` beside it, and BVH, with any mix of skeletons in one folder: Unreal,
Mixamo, Motifect, Blender rigs and most others are told apart by bone names. If a file has no rest
pose, the way its bones turn is worked out from the moves. FBX: export or convert to GLB first.
Creatures are left out; the report says what was skipped and why.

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

## How well it works

First run, 414 moves on seven kinds of skeleton: read and fitted in about 3 seconds, joints within
4.1 cm on average (bodies differ in build). After half a minute of training on 273 moves, tested on
49 others and told only where hips, hands, feet and head are:

| Average distance from the real move | standing easy, then reaching | with instinct |
|---|---|---|
| elbows | 13.5 cm | 4.5 cm |
| knees | 4.2 cm | 1.5 cm |
| shoulders | 18.5 cm | 3.6 cm |

Not there yet: FBX, fingers, two people in one move, tools in the hand, and timing (the network
knows poses, not when they happen).
