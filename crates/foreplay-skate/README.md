# foreplay-skate

A skate park grown from a seed, a body that rides it, and a pilot with a plan.
The physics is `foreplay_physics::skate_v2` (plugin `skate`); no motion clips are used.

| Part | What it does |
| --- | --- |
| `Park::grow(&ParkSpec)` | A poured bowl with a wandering outline and deep and shallow ends, a funbox with banks, a down rail, a ledge and a manual pad. `ParkSpec::big` adds deeper, steeper bowls and a gap between two kickers. `environment()` hands the whole thing to the rig as one height function (`SkateField`) plus grind edges, so bowls, banks and decks ride the same way. |
| `Rider` | Follows a `SkateRigV2` step by step and gives a whole-body pose: 13 springs for hips, trunk and arms, feet solved onto the deck (or the ground while pushing), hands onto the board for grabs, a gaze that finds the landing first. Whatever the rig does at once (locking onto a rail, a landing, a revert) the body takes up in a curve. |
| `SkaterBody` | Puts that pose on a person from `foreplay-people`. |
| `Pilot` | Rides a list of `Move`s (ride, pop, grind, air, manual, stop) by giving the rig the same `SkateInput` a player gives. |
| `skateboard()` | Deck with kicks and concave, trucks, wheels. |

Loose clothes are `foreplay_people::loose::LooseGarment`: a T-shirt, trousers or
shoes cut from the person's own skin that lag, swing and fold.

## The film

```sh
F="cargo run --release -p foreplay-skate --example skate_film --"
$F plan OUT                     # ride every shot, print what happened and the hardest jerks
$F park OUT 1 2 3               # parks from above
$F sheet OUT line 0.2 384 1     # contact sheet: every 0.2 s, 384 px, quick world
$F still OUT 1280 treflip 2.4   # one finished frame
$F feet OUT 1280 treflip 3.8 4.2  # the same moments close on the feet
$F film OUT 1280 [SHOT..]       # numbered frames; goes on where it stopped
```

Cameras: a fisheye near the ground, long lenses that pan, one that follows
behind (`View::Chase`) and one strapped to the skater's head (`View::Eyes`).
A jerk above about 500 m/s² is a pop to fix; the current shots stay under it.

It runs on the CPU, no graphics card needed: about 5 s a frame at 1280×720 on four cores.

## Timing

Measured by eye from film of people skating, then set by hand: a crouch of about 0.30 s, the
board caught 0.40 s after the pop, wheels down at 0.5 s, half a second to
stand back up. The back foot catches a touch before the front.

## Not done yet

- The player on the island still rides with `play/skate.rs`'s own pose; `Rider`
  takes the same rig and can replace it.
- Bails end the ride; the hand-off to the ragdoll is not wired to this body.
- Fingers stay relaxed; a grab closes the hand's reach, not each finger.
