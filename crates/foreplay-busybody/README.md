# Busybody (working name)

A world of people, wild animals and traffic that lives by itself, day and night, and tells what happened.

```sh
cargo run --release -p foreplay-busybody --bin busybody -- --days 90 --stories 6
cargo run --release -p foreplay-busybody --bin busybody -- --days 3 --log --quiet
cargo run --release -p foreplay-busybody --bin busybody -- --days 60 --who "Rosa" --quiet
scripts/busybody_page.sh        # the live map, into target/busybody-page
```

A piece of one run (`--seed 2`):

```text
Day  1 Mon 09:57  Noor Okoro was seen stealing food at Corner Grocery by Felix Lamb.
Day  3 Wed 18:18  Officer Bea Tanaka arrested Noor Okoro at 68 Elm Street: 2 days in jail.
Day  4 Thu 15:00  Noor Okoro was fired from the paper mill for not turning up.
Day 12 Fri 09:09  Noor Okoro asked for work at 8 places, and there was none.
Day 19 Fri 10:00  Rosa Fenn lent Noor Okoro $80.
Day 31 Wed 22:20  Rosa Fenn and Noor Okoro fell out at 44 Mercy Street over money that was owed.
Day 34 Sat 22:18  Rosa Fenn went for Noor Okoro at 44 Mercy Street.
```

No line of that is written in advance. Each comes from somebody's needs, purse, temper and memory.

## In a game

```rust
use foreplay_busybody::World;

let mut world = World::small(7);            // or World::empty(your_land, seed) and found(town)
world.rules.pace = 24.0;                    // a day of the game lasts one hour
world.watch(Some((player, 300.0)));         // cars are really driven this close to the player
world.frame(24.0 * dt);                     // game seconds
for id in world.near(player, 300.0) {
    let at = world.position(id);            // and world.beings[id].act, world.thinking(id)
}
```

- **Your own map:** fill a `Land` with `road` and `place`, call `finish`, then `World::empty`.
- **Your own cars (Miss Daisy):** `Car::controls` gives pedals and wheel in the shape of `foreplay_physics::vehicle::VehicleInput`; give the real movement back with `Street::put`.
- **The player in the road:** set `street.player`. Drivers stop, honk, lose patience and go round.
- **What happened:** `world.tell()`, `world.life_of(id)`, `world.book.stories(n)`, `world.book.back(event)`.

## How it works

**Nobody is asked anything until they have something to decide.** A being has one alarm, at the end of what it is doing. In between, needs grow by arithmetic. That is why it is cheap. Measured on the cloud container (one core) with `--example scale`, a step of one game minute:

| Beings | Mean | Slowest |
|---|---|---|
| 219 | 0.003 ms | 0.2 ms |
| 2,162 | 0.03 ms | 1.5 ms |
| 13,271 | 0.35 ms | 15 ms |

At `pace` 24 a game minute is 2.5 seconds of play, so spread the step over frames with `frame`.

**People** (`mind.rs`) weigh every way to meet every need: how pressing it is, what it costs, and what kind of person this is. When a way is shut the next question opens: hungry, nothing at home, no money, no job, so ask for work. The chain is kept and can be read. A boss refuses for want of a post, a skill, a clean record or any liking. Mills lose orders and lay people off; a shop that goes under waits for somebody with savings and nerve. Money is never made or lost, only moved.

**The law** (`law.rs`): theft, burglary, robbery, fights, witnesses, cases, police who look, find or give up, jail, and people who stop to help or do not.

**Animals** (`animal.rs`): deer, rabbits, raccoons, coyotes, a puma, hawks, owls and crows, each with its own hours, all at one waterhole. Prey remembers where it was frightened and stays away for a while. Hunters go where prey must come. Raccoons know when the diner shuts.

**Drivers** (`street.rs`) are people with somewhere to go. Near the player they follow, stop at lights, give way, get distracted, react late when tired or drunk, honk and go round. No crash is scripted there. Out of sight a drive is one alarm with a small risk that grows with drink, tiredness, dark and temper (`Rules::mishaps` scales it).

**The chronicle** (`story.rs`): every event names the event that caused it. A story is a chain walked back from its end, picked by weight, variety and how many people it touched.

## Limits

- The town is a small economy tuned by hand. How it goes depends on the seed: some towns do well, some have a hard year.
- Families, children, ageing and sleeping in cars are not in yet. Nobody talks; they only like, dislike, tell and lend.
- Watched cars crash into each other and into animals. Running off the road alone happens only out of sight.
- Towns do not trade people or animals with each other yet, except by the weekly bus.
- The wild numbers are chosen for a lively small map, not for biology.

## What was studied

Ideas only. No code or data from any of these is here.

- Dwarf Fortress: Tarn Adams, "Characterization and Emergent Narrative in Dwarf Fortress". Every trait must be tied to something it does; changes keep their causes; hide the numbers.
- Athena AI (Iuliu Balean): utility choice, as already rewritten in `foreplay-ai`.
- Driving: the Intelligent Driver Model (Treiber, Hennecke, Helbing, 2000), as in `foreplay_core::gpu_traffic_tiers`.
- Traffic in open world games, from public reports only: witnesses report crimes, drivers quarrel after a bump, robbed shops shut. Rockstar's patent US 11,071,916 B2 covers building a coarse graph from the detailed road graph and finding paths on it. This crate does not do that: each destination keeps a table of the next road from every junction of the plain road graph.
- Animals at water: night and dusk peaks of leopard, hyena and wild dog, and prey avoiding hunters in time at waterholes (PeerJ 15253 and related work).
