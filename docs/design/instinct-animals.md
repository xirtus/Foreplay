# Instinct for animals

Instinct moves people from physics and purpose, not clips. Animals now come in
by the same door, `foreplay_motion::animal`: say where to be and whether to
hurry (`Ask`), and the animal answers with how each bone is turned
(`Animal::joints`). Eris, or a player, decides what; Instinct decides how.

## Kinds stay apart

Only the door is shared. Each way of getting about is a module of its own, the
numbers of a kind are constants of its own, and its state lives in the animal.
Nothing is learned or blended across kinds, so a shark cannot change how a deer
walks. A kind moves over only when somebody gives it its constants; until then
it runs its old code, bit for bit.

A made-up creature is a new kind, mixed on purpose from the constants of
others. The originals are not touched by it.

## Who uses it

| Animal | Moves by |
| --- | --- |
| People, surfers, divers, riders | Instinct (their own modules) |
| Bottlenose dolphin, orca, sperm whale, blue whale and calf | `animal::water` |
| Great white shark, leopard shark | `animal::water` |
| Bony fish (all of `bony::ALL`), salmon, garibaldi | `animal::water`, a way for each kind |
| Bat ray, turtle, sea lion, otter, jellyfish, crabs | their own code in Fauna |
| Four-legged animals | `foreplay_fauna::gait` |
| Birds and insects | `foreplay_fauna::wing` and their own code |

Next, one kind at a time: birds, then four legs, then the ray, the turtle and the sea lion.

## Swimming (`animal::water`)

The speed is earned. A beat pushes by its rate and swing, the water holds back,
and the rest is acceleration. So a sprint has to look like one: the animal
beats faster and throws more of its back into each stroke until the speed has
caught up, then the swing falls back to about a fifth of its length.

| | Measured | Here |
| --- | --- | --- |
| Dolphin, swing of the tail | 0.20 lengths | 0.20 |
| Dolphin, beats at 2 lengths/s | 2.3 Hz | 2.3 Hz |
| Dolphin sprint, gain in 0.7 s | 3.7 m/s | 3.1 m/s |
| Dolphin sprint, beats | 3.7 Hz | 4.5 Hz |
| Dolphin sprint, gain on the way down and up | 8.3 and -0.4 m/s² | 7.9 and 1.1 m/s² |
| Dolphin sprint, bend to belly and to back | 52° and 30° | 47° and 33° |
| White shark, cruising beat | 0.4 Hz | 0.42 Hz |
| White shark, fastest beat | 2.5 Hz | 2.6 Hz |
| Blue whale, cruising beat | 0.18 Hz | 0.18 Hz |
| Trout of 25 cm at 2 lengths/s | 3.5 Hz, swing 0.16 | 3.5 Hz, 0.15 |
| Yellowfin tuna of 53 cm at 1 m/s | 3.2 Hz, swing 0.17 to 0.20 | 3.0 Hz, 0.17 |
| Eel of 21 cm at 1.4 lengths/s | 3.1 Hz, swing 0.14 | 3.1 Hz, 0.14 |
| Sunfish of 1.2 m at 0.6 m/s | 0.3 to 0.6 Hz | 0.45 Hz |
| Surfperch of 28 cm at 1 length/s | 1.6 fin strokes/s, tail still | 1.6, tail still |
| Bird wrasse of 15 cm at 0.22 m/s | 2.9 fin strokes/s, tail still | 2.9, tail still |

The sprint was measured on a Pacific white-sided dolphin of 2.1 m, ours is a
bottlenose. The papers are named at the top of `water.rs`. Guesses:
most of the sperm whale, the white shark's midline in a sprint, how
far a startled turn whips round.

Dolphins kick and glide below their cruising speed, brake with their flippers,
bank into turns, and stop beating in the air (`Swimmer::aloft`). A larger one
beats more slowly (`Swimmer::size`).

## Bony fish

Which kind has which way is a list in `foreplay_fauna::bony` (`ways.rs`).

| Way | Kinds | How |
| --- | --- | --- |
| `TROUT`, `SALMON` | trout, king salmon, sockeye | a wave from the head on, most of it behind |
| `SARDINE` | sardine | quick small beats, and a glide |
| `JACK` | roosterfish, dorado, green jack | stiff in front, all from the middle back |
| `TUNA`, `MARLIN` | yellowfin, striped marlin | a spindle with a wing for a tail |
| `EEL` | green moray, wolf eel | more than one and a half waves |
| `ROWER` | angelfish, butterflyfish, damsels | breast fins row; the tail is for haste |
| `WRASSE` | parrotfish, sheephead, rainbow wrasse, tangs | breast fins beat like wings |
| `BASS` | rockfish, kelp bass, grouper, lingcod, cabezon, piranha | rows left and right by turns, then swims |
| `PUFFER` | balloonfish | a stiff ball that fans itself along |
| `SUNFISH` | ocean sunfish | back and belly fins go to one side together |

A rower holds its tail still up to a speed of its own (`Oars::most`), then lays
its fins on and swims. A small fish beats faster than a large one of its kind,
as was measured on trout, and gets off the mark faster (`Way::quick`).

Guesses: the change of gait of the bass, how far the sunfish swings, all of the
balloonfish's tail, how stiff a marlin is, that tangs fly like wrasses, the
sardine's glide. The sunfish's fins have no bones of their own, so its rump
carries them. A kind that is not on the list gets its way from its `Stroke`.

## Moving a kind over

1. Find how it moves, measured, and write a `Way` with its sources. Mark guesses.
2. In its `swimmer()`: `.by(&water::REEF_SHARK, metres, &JOINTS)`.
3. Test it against the measured numbers, as `water/tests.rs` does.
4. Look at a strip of frames, from the side for whales, from above for fish.
5. Show that the others still move as before: the same steps, the same joints.
