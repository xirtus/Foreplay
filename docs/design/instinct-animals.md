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
| Bony fish, salmon, garibaldi | `foreplay_fauna::swim`, the older wave |
| Bat ray, turtle, sea lion, otter, jellyfish, crabs | their own code in Fauna |
| Four-legged animals | `foreplay_fauna::gait` |
| Birds and insects | `foreplay_fauna::wing` and their own code |

Next, one kind at a time: the other fish, then birds, then four legs.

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

The sprint was measured on a Pacific white-sided dolphin of 2.1 m, ours is a
bottlenose. The papers are named at the top of `water.rs`. Guesses:
most of the sperm whale, the white shark's midline in a sprint, how
far a startled turn whips round.

Dolphins kick and glide below their cruising speed, brake with their flippers,
bank into turns, and stop beating in the air (`Swimmer::aloft`). A larger one
beats more slowly (`Swimmer::size`).

## Moving a kind over

1. Find how it moves, measured, and write a `Way` with its sources. Mark guesses.
2. In its `swimmer()`: `.by(&water::REEF_SHARK, metres, &JOINTS)`.
3. Test it against the measured numbers, as `water/tests.rs` does.
4. Look at a strip of frames, from the side for whales, from above for fish.
5. Show that the others still move as before: the same steps, the same joints.
