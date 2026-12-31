# Fernbank's speed: how it is measured and what was learned

For whoever works on Fernbank's frame time next, on Linux or as a SexOS program on the RTX 3070. The state of the work itself is in its handover issue.

## How a frame runs
1. The game's thread does its steps (`ticks_ms`, 120 a second) and then puts the scene together (`scene_ms`: everybody's pose, clothes, skin).
2. The thread `fp-draw` records the picture before that one (`encode_ms`) while the game goes on (`FP_SIDE_BY_SIDE=0`: one after the other).
3. The graphics card draws it; the thread `fp-show` shows it, turned to the newest mouse position (`FP_LATE_LOOK=0`: off).

So the frame takes as long as the slowest of three: steps + scene, encode, graphics card.

## x17 results (RTX 3070, SexOS, full screen, quiet stretches)
| engine | plaza | harbour | what was new |
|---|---|---|---|
| PR 774 | 36 to 40 ms | 65 to 72 ms | out of memory fixed |
| PR 868 | 33 | 45 to 47 | shown from its own thread, recorded beside the game, people's places only |
| PR 926 | 31 | 34 | ball players pose beside the game |

In the harbour with PR 926: steps 10, scene 22 (nearly all of it the player), encode 26, graphics card 33. The card's largest parts were `opaque` (people, clothes, things that move) 7 to 8 ms, `static` 7, ground 2.5, leaves 2.4, two shadow maps 1.8 each.

## Switches to compare with
`FP_FAR=0` far things drawn whole, `FP_WHOLE=1` cars and clothes whole, `FP_POSE_ASIDE=0` (player, townspeople, ball players, raiders), `FP_CROWD=n` townspeople (8 without it), `FP_GPU_MOVE=0`, `FP_CUTOUT_Z=0`, `FP_SHADE_HIDDEN=1`, `FP_HOODS=0`, `FP_CULL_THREADS=n`, `FP_RT=0`, `FP_SEWN=0`. `FP_GPU_TIMES=1` prints the card's time for each pass.

## Lessons
- Time the game's steps and scene on Linux first: `scripts/fernbank_timing.py`. Linux with software Vulkan says nothing about pixel cost.
- Do one long run of a new version first. It makes what is missing in the cache folder (animals, clothes, clusters), and stutters while it does.
- Look at the memory held on the card first (`[fpkit.vram] held=`). Above about 6 GB the driver quietly takes ordinary memory, and everything made last gets slow.
- Repeat a surprising result before believing it. One 14 % loss was noise.
- Nothing inside a frame may use rayon's shared pool: a frame that asks it waits for whatever loading runs there. Use `workers::pool()`.
- `Away<T>` (workers.rs) is for work that may come a picture late: the last pose goes along meanwhile. What is in the hand belongs to the same pose, or it floats.
- Whatever looks at an `Away<T>` directly waits until the work on it is done: a harmless `p.body.keeps_on` or `p.body.seen_from(d)` in every picture cost the harbour 28 ms (Linux, story people). Ask `here()` and go on without it.
- Never sleep until a helper thread is free. The animals need 1 ms, yet cost 9 to 18 ms a picture: they were handed over whole, and the game slept while the helpers posed people. `workers::each`, `each_mut`, `both` and `fill` begin on the caller's own thread now, helpers join when they are free, and nobody waits for one that has not begun.
- Look for work on what nobody sees: traffic that crashed half a kilometre away took 60 to 100 ms a picture, its metal bent in full detail. Print who takes more than 5 ms, and how far away it is.
- Fewer triangles from afar: leaves and hair must stay whole, or trees and heads get thin.
- A crate that Fernbank uses keeps winit, gilrs and cpal out of `target_os = "hermit"`, or the SexOS build stops.
- A test that draws the whole island needs 13 to 15 GB: 330x180, `FP_SEWN=0`, few frames, nothing beside it.
