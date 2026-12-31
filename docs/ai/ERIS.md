# Working on Eris

Eris (`crates/foreplay-eris`) is the AI for every game: people, animals, vehicles and enemies that
live by themselves. Its README says what it does. This page is for whoever picks the work up.

## What it is for
- One system for every game, not a town simulator. Needs, money, love, work and danger drive
  everybody, and one thing leads to the next. It works offline.
- **Reasons instead of dice.** Where something has a cause, the cause decides. What is left to
  chance has a word on why.
- **No guessing about nature.** Use measured numbers and name the source; a guess says GUESS.
  What is measured so far: [eris-facts.md](../design/eris-facts.md).
- Shortcuts and caps are welcome where nobody can see the difference: full detail near the
  player, the same rules in one step far away.

## Rules in the code
- The simulation never reads old events to decide something. Such state lives in `World`.
- A packed person stays under 1,000 bytes (`tests/pack.rs`): a million people in a gigabyte.
- New `Species` go at the end of the list, because folded worlds count by place in it.
- Nobody under 18 is mauled, beaten up or part of a love story, and love scenes end at kissing.
- `Rules::lost_limbs` stays off until Andreas decides.
- A change that shifts the dice can move a count in another test. Look at several seeds before
  you call it broken, and before you change its limits.

## Where things are
| What | Where |
|---|---|
| What people do about the player, and what the police know of them | `living/encounter.rs`, their words in `living/lines.rs`, `--example street` |
| Injuries, healing, care | `living/wounds.rs`, `ways.rs`, `law.rs` |
| Hunts second by second | `living/chase.rs`, `animal.rs` (`try_kill`) |
| Hippos and crocodiles at the water | `living/shore.rs` |
| The sea, Monterey Bay | `living/sea.rs`, `web.rs` (`MONTEREY`) |
| Who lives together, and what they eat | `living/web.rs` |
| Bodies that walk and fight for the simulation | `living/body.rs` |
| The town of Fernbank Island | `foreplay-showcase/src/play/lives.rs`, `crowd.rs`, `brawl.rs` |
| Bruises, cuts, plaster on the skin | `foreplay-showcase/src/play/marks.rs`, `skin.rs` |
| Open wounds: a cut hand, a bitten arm. Nobody under 18 is ever shown with one (`marks::fit_for`, always covered; keep its test) | `foreplay-showcase/src/play/gash.rs`, on `foreplay-rive` |
| Sparing a hurt leg, arm or rib | `foreplay-motion/src/reflex.rs` (`Aches`) |

A game calls `World::run_over(id, speed, by)` when a car hits somebody, `World::accident(id, Blow)`
for anything else, `World::can_stand(id)` says whether they get up, `World::ails(id)` says
what is wrong with them in words, and `World::embody` hands a person to a body.

## Tests
- `cargo test --release -p foreplay-eris` takes about 4 minutes. `--test hunts`, `--test sea`,
  `--test wounds` with `-- --nocapture` print the tables to compare with the measured numbers.
- `cargo test --release -p foreplay-showcase --lib -- --test-threads=2` takes about 50 minutes on
  4 cores. More threads, or a build beside it, run out of 15 GB. `the_player_joins_friends`
  fails now and then on `master` too.

## Pictures
- The running town: `scripts/town_pictures.sh`.
- A film of one day: `scripts/town_film.py` (first with `trial`). Wounds on real people: `scripts/wound_pictures.sh`; only the shape of a wound, in seconds: `scripts/gash_preview.sh`.
- Skin with injuries: `cargo run --release -p foreplay-showcase --example skin_stills -- OUT
  "name:who=Kenji,hurt=BlackEye/2+SplitBrow/2/treated,tall=0.3"` with `FP_NEAR=45 FP_RT=0
  FP_VISBUF=0`. The number is the days since it happened. For an arm:
  `tall=0.55,at=ulna.L,elbow=60,yaw=30`.
- A sling (`Injury::in_a_sling`, `play/slings.rs`) or a limp on a finished person, path traced:
  example `stumble_stills`, last argument `sling=1`, `knee=0.85`, `foot=0.85` or `hip=0.85`.
- Look at every picture before you show it. Use our finished people, never a stand-in.

## Next
0. The film of one day in town: `town_film.py OUT trial` was looked at on 27 December and the
   camera that stands still works. The whole film (672 pictures) is what is left. After 19 h faces
   are black away from the lamps, so the evening is filmed at 18.6 h and at a table at 21 h.
1. A clip of each limp side by side: in still pictures they look like careful walking.
2. Open wounds on legs and back (cloth has to tear and soak first), then crutches. Do not write a
   second system for torn skin: [breaking-skin.md](../design/breaking-skin.md).
3. Somebody whom a car hit lies there until nobody looks (`Crowd::downs`). An ambulance that is
   seen to come, police and a grudge against the player who drove off are missing.
4. Lasting injuries for animals: today they only lose health.
5. Lions kill too seldom by day: 3 of 100, measured 15.
6. Orcas take a few too many whale calves and elephant seals. White sharks take no sea lions,
   because those feed over deep water only.
7. More people in the hospital and in town: a nurse, visitors, friends. Then the showcase.

## Footing and route memory

[Spatial Instinct](SPATIAL_INSTINCT.md) connects local perception, slip
history and track following to embodied walkers. The sparse memory lives
outside packed Person records and does not consume the town's random stream.
