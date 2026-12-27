# From motion recordings to Instinct's data

These scripts made `reach.bin`, `breaking.bin` and the measurements behind the limps in
`crates/foreplay-motion`. Run again on the same takes they give both files byte for byte.
They need Python with numpy, scipy and Pillow.

## The takes

CMU motion capture (mocap.cs.cmu.edu, free for any use; created with funding from NSF EIA-0196217)
as bare skeletons: `huggingface.co/datasets/codepawl/cmu-mocap-glb`, folder `skeleton/`. Put them here:

    takes/reach/      144_15 144_16 144_22 to 144_25 144_28 144_29
    takes/breaking/   85_04 85_05 85_08 85_10 85_12 85_14 89_04 90_28
    takes/limps/      77_19 77_20 77_22 77_23 77_24, and 91_ and 105_ with 02 16 24 25 36

Files keep their number in front (`85_04-fancyfootwork.glb`). `TAKES` names another folder than
`takes`, `OUT` the folder the `.bin` files go to (here if it is not set).

## What does what

| Script | Does |
|---|---|
| `read_glb.py` | reads a take at 60 pictures a second, works out every joint |
| `own_skeleton.py` | carries a take over to our own 28 joints |
| `reach_cut.py`, then `reach_pack.py` | cuts out the single reaches, writes `reach.bin` |
| `overview.py` | one row of stick figures a take, to choose the good parts |
| `floor_first.py`, `contacts.py` | which of 16 body parts lie on the floor |
| `breaking_pack.py` | writes `breaking.bin`; `CUT` holds the seconds that are kept |
| `nothing_down.py` | checks the times when nothing touches the floor |
| `feet_angle.py` | how the feet are turned while they stand |
| `limps.py` | stance, steps, knees and lean of each leg, for walks with a limp |
| `cheetah_points.py`, `cheetah_run.py` | a running cheetah's back and tail from the marks of six cameras (AcinoSet; no licence stated, so only measured, never shown or shared) |
| `shake.py FILM` | finds seconds in which a film shakes or stops |
| `fireflies.py OUT IN...` | takes single bright dots out of rendered pictures |

## Learned the hard way

- The floor of the breakdancing takes drifts 10 to 25 cm between hands and feet. Judge every body
  part for itself, and by physics: who falls slower than 6 m/s2 is being carried by something.
- CMU's standing people have their ankles about 6 cm too far back. `reach.rs` takes that out (`BACK`).
- Joints of a recording never lie where real skin does: `foreplay_people::lands` puts palms, head and
  back on the floor afterwards.
- Motion from bought packs never comes in here, nor what was trained on it.
