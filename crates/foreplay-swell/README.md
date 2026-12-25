# Swell

A breaking wave worked out from the equations of water, and a surf game that rides it.

```
cargo run --release -p foreplay-swell --features app --bin swell
```

The game opens with the pilot riding. Press an arrow key to take over.

| Key | Does |
| --- | --- |
| Up / Down (W / S) | climb or drop down the face; spin in the air |
| Right / Left (D / A) | go faster, or slow down into the tube |
| Shift | crouch low |
| Space | launch off the lip; at the surface, take the next wave at once |
| E | grab the board in the air |
| C | next view: follow, the surfer's eyes, drone, boat |
| P, R, M, H, F, Esc | watch the pilot, restart, sound, help, full screen, quit |

A ride starts on the belly: the surfer paddles, the slope of the wave takes the board, and they get up by themselves (Space gets them up sooner).

After a wipeout the wave holds you under. Hold Up to swim to the surface; the surfer gets their breath back, crawls to the board, climbs on, and paddles for the next wave.

G takes you down to the reef, and G brings you back.

A gamepad works too: left stick, A to launch, triggers to crouch and grab, Y for the view.
`--surfer NAME` puts somebody else of Persona's cast on the board.

Pictures without a window: `swell --shots DIR --view follow,eyes,drone,boat --time 30 --play 1.3 --size 1920x1080`.
`--strip 3` saves the last three seconds five times a second, for checking movement.

## The reef

`swell --dive` starts under water.

| Key | Does |
| --- | --- |
| W A S D and the mouse (or arrows) | swim where you look |
| Space / Ctrl | up / down |
| Shift | swim hard, with both fins together |
| Z / X | roll over |
| Right mouse, left mouse | harpoon gun up, shoot; R reels in the line |
| E | dig, take, open |
| Q | push a shark away |
| L, C, T | lamp, view, what the sharks think |

Gamepad: left stick swims, right stick looks, A and B up and down, left trigger aims, right trigger shoots (or swims hard),
left bumper reels, right bumper fends off, X digs, up on the cross is the lamp.

Gold, coins and old things lie in the sand. The detector ticks faster near metal. Three pieces of a chart show where the captain's chest is.
Blood brings sharks: from your wounds and from fish on your spear. Turtles, rays, dolphins, jellies and whales are protected. The dolphins are curious and playful, each in its own way, and now and then one leaps out of the water, sometimes with a friend right behind it.

Pictures: `swell --shots DIR --dive --view game,m-side,a-turtle,s-wreck,d-reef --time 6 [--at X,Y,Z] [--aim X,Y,Z] [--hud]`.
The kelp cove: add `--at 92,-6,56 --aim 0.4,0.05,-1`, or `--view d-kelp,a-otter,a-salmon`.
How and why: [docs/design/swell-underwater.md](../../docs/design/swell-underwater.md).

## How it is made

| File | What |
| --- | --- |
| `tank.rs` | a wave tank: ideal water with a free skin over a reef, solved with boundary elements until the lip lands |
| `sheet.rs` | that wave as a table over age and place along the skin; after the landing the tube closes and rolls on as broken water |
| `wave.rs` | the table laid along a reef, each section a little older than the next, so it peels |
| `look/` | the picture (wgpu): light through the water, foam, spray, sky, tones |
| `coast.rs` | the bay, grown once with TerrainForge, with boulders and sea stacks broken by RockForge |
| `ride.rs` | the board: forces from the water that really flows up that face |
| `surfer.rs` | a cast person on Genny's body, moved by the skate rider's springs, and the board under them; off the board they swim Instinct's strokes, and `foreplay_motion::surf` gets them onto it and up |
| `body.rs` | strength and breath, by Oxide's vitals: pumping, turns and launches tire, the wave takes the breath |
| `pod.rs` | Fauna's bottlenose dolphins, in the wall of the wave and leaping in front of it |
| `flock.rs` | Fauna's seabirds round the wave: a pelican line, terns, gulls, a frigatebird, sitters |
| `sound.rs` (game) | the sea out of filtered noise |
| `dive/` | the reef as a place (`site`), what stands on it (`garden`), the diver (`swim`, `figure`), animals (`life`), sharks (`shark`), harpoon, wreck, finds, and all of it together (`world`) |
| `look/deep.rs`, `deep.wgsl` | the picture under water |

The solved wave ships as `assets/hollow.swell`. To solve it again: `cargo run --release -p foreplay-swell --example bake_wave`.
The bay: `--example bake_coast`, its rocks: `--example bake_rocks`. The reef: `--example bake_reef`, `--example bake_stones -- FILE [corals|cold]`. The board without pictures: `--example try_ride 0.3 60`.

Why it is done this way, and what was weighed against it: [docs/design/swell-waves.md](../../docs/design/swell-waves.md).
