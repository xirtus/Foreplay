# Eris

Foreplay's AI, for every game and everybody in it: characters, enemies, animals and drivers. Use one layer or all of them.

| Layer | What it does | Where |
|---|---|---|
| Decisions | what to do next, and why | `brain` (in `foreplay-ai`) |
| Characters | notice, search, fight in turns, hide, flee, follow, call for help, use things | `cast` |
| Drives | levels that run down, relief, and finding out by oneself what helps | `drives`, `cradle` |
| Inner life | memories, hearsay that can be wrong, strain, habits | `inner` |
| Play | curiosity about anything new, games with friends and toys, boredom | `play` |
| Living world | needs, money, jobs, friends, crime, police, wildlife, seasons, traffic, stories | `living` |

Plain Rust with no renderer, no wall clock and no global chance, so the same seed gives the same lives on a server, in a browser and in a replay.

## Characters in any game

```rust
use foreplay_eris::cast::{Cast, Character, Open, Role};

let mut cast = Cast::new();
cast.enemies(1, 2);                                     // side 1 fights side 2
let guard = cast.add(Character::new(Role::Fighter, 1, post).facing(ahead).round(points));
let hero = cast.add(Character::new(Role::Player, 2, start));

cast.get_mut(hero).at = player_position;                // every frame
cast.step(dt, &Open);                                   // or your own `Ground`: walls, paths, cover, light
let order = cast.order(guard);                          // where to go, what to face, what to do
let why = cast.why(guard);                              // which facts spoke for it
```

An order is only what somebody wants. To carry it out with the player's own body,
hand `Order::go` to `foreplay_gameplay::Pilot`: it finds a way that runs, vaults,
climbs, leaps and swims, and steers an `Avatar` along it. Give the body's stamina
back to the character and Eris counts what every move costs: a tired fighter goes
round, hangs back, and does not roll. `Cast::thought` puts what somebody is doing
and why into one line. The raiders of the showcase are made this way
(`crates/foreplay-showcase/src/play/combat/enemies.rs`; press T in the game to read
their minds).

## Using what is around

```rust
const THIRST: u8 = 0;                                   // your needs, in your order
const REST: u8 = 1;
let fountain = cast.things.add(
    Thing::new("drinking fountain", at).gives(THIRST, 0.8).seconds(9.0).spots(vec![in_front]),
);
cast.things.add(Thing::new("bar", bar).gives(THIRST, 0.4).gives(REST, 0.5).from_age(21.0).at_hour(21.0, 4.0));
let who = cast.add(Character::new(Role::Bystander, 0, start).living(Life::new(34.0, vec![0.9, 0.1])));
// Deed::Use(fountain): `go` leads to the spot, and is None once they are there.
```

Every thing lays invisible Gaussian splats (`foreplay_ai::pulls`): bells over
place, need and hour. A pull is their height for one person, here and now. Splats
add up, so a bench beside a fountain draws more than either alone; they can be
negative, or painted on the ground (`Field::paint`): "not here". What went well or
badly (`Cast::used`) stays as taste, and becomes a habit. Among near equals chance
decides, so a crowd spreads. Spots are kept, ages are kept, and danger comes first.
Use the name of a knack as the action and `foreplay_motion::using` performs it.
Characters without a `Life` are exactly as they were.

## Curious and playful

`play::Spirit` says how curious, playful and bold somebody is, from 0 to 1. Dolphins have much of
all three, children nearly as much, a deer has little, and a grown person keeps some.
`Spirit::one` makes each a bit different.

```rust
use foreplay_eris::play::{Play, Sight, Sort, Spirit};

let dog = cast.add(Character::new(Role::Bystander, 0, yard).playing(Play::new(Spirit::DOG.one(7), 0.9, 7)));
cast.toys.push(Sight::new(Cast::TOYS, Sort::Toy, ball, 0.1));   // the game moves the toys
let wish = cast.wish(dog);                                      // where to go, what to look at, a push for the ball
```

They come to look at what is new, go round it, look closely, push toys about, chase each other
and let themselves be chased. What they know gets dull, and is worth a look again after some
minutes. What looks back or moves stays interesting for longer. Shy ones look from farther
away until they know a thing. Danger, a fight or a need always comes first. Swimmers leap when they are
playful or fast, where the game gives `Around::roof`; it says `Play::done` when the leap is over. A game with bodies of its own can
use `Play::step` without a cast: the dolphins of the reef in `foreplay-swell` do.

## The first life

`cradle::Cradle` is an empty place with things in it. A being wakes knowing one thing: it is running down. It has to try what lies around, remember what helped and find more in time. What each look does is drawn anew for every seed, and no being reads it. Over 40 seeds a being with memory lives about five times as long as the same being without (`tests/first_life.rs`). Two or more also learn by watching each other.

## A living town

```sh
cargo run --release -p foreplay-eris --bin eris -- --days 90 --stories 6
cargo run --release -p foreplay-eris --bin eris -- --days 3 --log --quiet
cargo run --release -p foreplay-eris --bin eris -- --days 60 --who "Rosa" --quiet
scripts/eris_page.sh        # the live map, and the first life, into target/eris-pages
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

## The accident hunter

`hunt` lives through many towns and picks the strangest chains that nobody wrote: at least four areas of life, joined by links that hardly ever happen. It also lists the areas that never touch, which is where a new rule would do the most, and the kinds of event that come from nowhere. Nothing should happen without a because.

```sh
cargo run --release -p foreplay-eris --bin accidents -- --towns 24 --days 120 --seen seen.txt
```

With `--seen`, a chain through the same areas in the same order is shown only once. A new kind of event needs an area in `Area::of`; a test names the ones without.

## What a place still shows

`clues` turns the chronicle into things a game can put into the world: a boarded window, blood, skid marks, flowers where somebody died, a mattress on the sidewalk, bins an animal turned over. Nothing is stored, and `Clue::fresh` says how far each has faded.

```rust
use foreplay_eris::clues;

for clue in clues::all(&world) {
    let seen = clues::look(&clue);                               // only what an eye can see
    let answer = clues::ask(&world, neighbor, world.player, clue.event);
    let said = clues::tell(&world, answer, clue.event);          // "Rosa says it was Milo. I was not there."
    let next = clues::lead(&world, neighbor, clue.place);        // whom they would send you to
}
```

People answer from what they saw or were told, so they can be wrong, and whoever did it admits it only to somebody they trust. `--example detective` walks through towns and counts how often asking around leads to the right person.

## The player in the street

Walk up to anybody and greet, insult, calm or threaten them, show a gun, hold up a till, take a car, or walk behind somebody for too long. What they do comes from their nature, what they remember and what they were told, and it goes on into their day. A robbed clerk may quit, and twelve days later knows your face.

```rust
use foreplay_eris::living::{encounter::Guise, player::Do};

world.player_enters(place);
world.choose(Do::Insult(who));                          // also Greet, Calm, Threaten, Gun, HoldUp, TakeCar, GiveUp
world.trails(who, metres_behind, dt);                   // for a player who walks by themselves
world.wears(Guise { mask: true, clothes: 3, ..world.guise() });
for r in world.take_reactions() {                       // who, does, because, and the words for a voice
    println!("{}: {}", world.name(r.who), r.says);
}
```

The police know what somebody told them and nothing else (`World::sought`): a face, clothes, a car, and where that was. They look there first, then round about. An officer says stop before they arrest; whoever goes on is running, and the officer saw which way.

What a town does (`--example street`, 12 towns of about 80, people awake at 10 in the morning):

| The player | What people do |
|---|---|
| threatens them | warn 36 %, tell the police 33 %, run 22 %, fight 9 %, shoot 1 % |
| takes out a gun | freeze 40 %, tell the police 35 %, run 22 %, warn 2 %, are police and say stop 1 % |
| holds up the till with a gun | hand it over and press the button 41 %, hand it over 37 %, run 8 %, shoot 7 % |

Robbing a till and then sitting in the park for two days, 60 times each: 52 are caught with a bare face, 40 with a mask and the same jacket, 3 with a mask and another jacket.

**When the game moves the bodies** (the hill town of the showcase, `play/crowd/street.rs`), it says who saw what, and Eris says what they do about it:

```rust
world.stages_player();                                  // blows, shots and arrests are the game's to show
world.sees_gun(who);                                    // they have it in view; puts_gun_away() when it is gone
world.player_threatens(who);                            // it points at them
world.player_greets(who);
world.player_strikes(who, blow);                        // hit or shot by the player; what it did, for who saw it
```

**Voices:** `--example sentences` prints every sentence people say to the player, for a voice to read. Lines that name somebody ("You held up Dot's Diner.") are not among them and stay words on the screen. The showcase gives each passer-by a voice that suits them from the folder in `FP_VOICES`.

A game with bodies does the chase itself: `would_arrest` and `officer_sees` when an officer has the player in view, then `officer_catches` or `player_got_away`. In Fernbank an officer runs a little slower than a sprint, gives up twelve seconds after losing sight, and whoever is arrested is let out the next morning.

Not there yet: the shares are guesses about people and not measured, and an officer who chases never shoots first.

## In a game

```rust
use foreplay_eris::living::World;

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
- **Somebody with a body of their own** (a walker you draw and move): `world.embody(id)`. Eris says where to with
  `world.walks_to(id)`, and the life waits until you call `world.there(id)`. Sitting down, talking
  and going in at a door are then the body's business. `rules.outdoors = 1.0` makes people eat and
  sit outside more, where the player can see them.
- **A fight you show yourself**: when two with bodies come to blows outside their homes, `world.brawls()` says who, where and
  over what, and both wait. Say how it ended with `world.fought(won, lost, hurts)`, or `parted(id)`; the wounds, the grudge, the
  witnesses, the police and the way to the clinic follow. `world.attacks(a, b)` starts one.
- **What happened:** `world.tell()`, `world.life_of(id)`, `world.book.stories(n)`, `world.book.back(event)`.

### Fernbank Island: a town you can watch

`foreplay-showcase`, `play/lives.rs` (plugin `town-lives`): about 80 people live in 58 real houses of the hill
town. Eight of them have a body. They find their way round houses, walls and pots (`play/footpaths.rs`), leave by their own front door, walk to work, sit down at a
café table with a coffee, talk with somebody they know, meet whom they love, and go home to sleep.
A day takes an hour. The town is ready in a third of a second. The test `a_day_in_the_hill_town` lives a whole day
with the pots, lamps and trees of the island in the way and prints what everybody did and why:

```
 7.24 h  Kenji: hungry: eating out at the Lemon Tree
 7.61 h  Tunde: wants a change: sitting outside in the plaza
11.82 h  Leander: on duty: on patrol at the bar on the plaza
18.14 h  Leander: in love: out with Luz Adeyemi at the bar on the plaza
```

Not there yet: rooms (whoever is inside a house is not drawn), and bodies for the other 72.

```
cargo test --release -p foreplay-showcase --lib a_day_in_the_hill_town -- --nocapture
FP_WATCH_LIFE="cafe table,2.8,35;chat,2.9,75" suprasurfer_island --play --spawn bar --time 08:30
```

## How it works

**Nobody is asked anything until they have something to decide.** A being has one alarm, at the end of what it is doing. In between, needs grow by arithmetic. That is why it is cheap. Measured on the cloud container (one core) with `--example scale`, a step of one game minute:

| Beings | Mean | Slowest |
|---|---|---|
| 231 | 0.006 ms | 0.3 ms |
| 2,245 | 0.06 ms | 3 ms |
| 13,523 | 0.8 ms | 23 ms |

At `pace` 24 a game minute is 2.5 seconds of play, so spread the step over frames with `frame`.

**People** (`mind.rs`, weights in `minds.rs`) weigh every way to meet every need: how pressing it is, what it costs, and what kind of person this is. When a way is shut the next question opens: hungry, nothing at home, no money, no job, so ask for work. The chain is kept and can be read. A boss refuses for want of a post, a skill, a clean record or any liking. Mills lose orders and lay people off; a shop that goes under waits for somebody with savings and nerve. Money is never made or lost, only moved.

**The law** (`law.rs`): theft, burglary, robbery, fights, witnesses, cases, police who look, find or give up, jail, and people who stop to help or do not.

**Animals** (`animal.rs`): deer, rabbits, raccoons, coyotes, a puma, hawks, owls and crows, each with its own hours, all at one waterhole. Prey remembers where it was frightened and stays away for a while. Hunters go where prey must come. Raccoons know when the diner shuts.

**How cats hunt** (`stalk.rs`): `World` settles who gets whom. Where somebody watches, a `Hunt` plays it out: tell it how far the prey is and whether it looks up, and do what it says: walk up, creep, wait, rush or give up. Puma, lynx and bobcat, from field studies; what is a guess says so. `Kill` goes on from the catch: where the cat bites (the throat of big prey, the nape of small), how long its prey fights, how long it is still held, and when the cat eats.

**What they carry inside** (`inner.rs`): events are remembered by how they felt, and color the mood. Whoever stands by knows what somebody did, tells it, and sometimes blames the wrong one, which is logged. What did somebody good at this hour and place becomes a habit, and friends copy it.

**Drivers** (`street.rs`) are people with somewhere to go. Near the player they follow, stop at lights, give way, get distracted, react late when tired or drunk, honk and go round. Out of sight a drive is one alarm with a small risk that grows with drink, tiredness, dark and temper (`Rules::mishaps` scales it).

**Why they drive like that** (`driving.rs`): `world.driving_reasons(id)` says it. Late and afraid for the job, they rush and follow closely. Hating the job, they crawl and stare out of the window. Upset, hungry, hurt, drunk or sleepy, they look away more. No accident is scripted: looking away makes it likelier, everybody stares at a wreck, and the next one drives into it. The one exception is wanted: somebody broke, dishonest and bold enough waits until the driver behind looks away, brakes hard, and takes the insurance money. Insurers sometimes tell the police.

**The chronicle** (`story.rs`): every event names the event that caused it. A story is a chain walked back from its end, picked by weight, variety and how many people it touched.

## The market

`living::market` keeps a store of food for each town:

- Farm hands fill it, most in spring and summer. Anglers sell what the kitchen does not need. Homes, diners and the soup line eat from it.
- The price follows how many days of food are left, against what the season should have. So food is dear at the end of winter and cheap in summer.
- When it is dear enough, traders bring some. `Market::open_road = false` cuts a town off, and it goes hungry.
- Posts nobody takes pay more each week; crowded trades pay less.
- When food gets dear it is an event. Whoever goes hungry then has it as a cause.

`cargo run --release -p foreplay-eris --example market` prints a few years of it.

## Nature as an economy

`living::nature` counts small life by place and lets everybody else live on it:

- Grass grows with the season. Mice live on grass. Owls live on mice, so an owl starves where the mice are gone.
- Fish breed in the water, and salmon come up in the first days of autumn. The ones nobody caught spawn, and their young are the run of the next autumn. Bears come for it, and sleep through the winter.
- Too much fishing empties a water. Whoever finds it empty first is remembered as the cause when a plane brings young fish in spring (`What::FishedOut`, `What::Restocked`).
- Animals choose a den that is near, was never dangerous, and is not too far from the shared water.
- Animals that meet do something that lasts: herds and packs greet and hunt better together, hunters stand their ground over water and meat, and the loser remembers who won.
- A kind can die out in a country. It comes back only if some wander in from outside.

A year is 48 days (`nature::YEAR`). `cargo run --release -p foreplay-eris --example nature` prints how the numbers move.

## Limits

- Mice and fish are numbers of a place, not beings. A game that shows them draws as many as `Place::small` says.
- Seasons change growth, salmon and bears. Snow, floods, storms and fires are not in yet.

- Townspeople are told what food is. Drives and learning come to the town next.
- Only food has a store. Rent, cars, drinks and the mill's orders keep fixed prices.
- `cast` has no bodies, animation or damage: the game keeps those. The sandbox game's enemies do not use it yet.
- The town is a small economy tuned by hand. How it goes depends on the seed: some towns do well, some have a hard year.
- Families, children, ageing and sleeping in cars are not in yet. People gossip, but nothing of what they say is written out.
- Watched cars crash into each other and into animals. Running off the road alone happens only out of sight.
- Towns do not trade people or animals with each other yet, except by the weekly bus.
- The wild numbers are chosen for a lively small map, not for biology.

## What was studied

Ideas only. No code or data from any of these is here.

- Dwarf Fortress: Tarn Adams, "Characterization and Emergent Narrative in Dwarf Fortress". Every trait must be tied to something it does; changes keep their causes; hide the numbers.
- Athena AI (Iuliu Balean): utility choice, as already rewritten in `foreplay-ai`.
- Psi theory (Dietrich Dörner), as described in public: urges that grow with the gap. OpenCog's OpenPsi builds on it; its code (Affero GPL) was not opened.
- Keramati and Gutkin, "Homeostatic reinforcement learning", eLife 2014: reward is the drop in need.
- Damn Beavers (Andreas Xirtus, MIT): memory, rumors, knowledge and stress. The Rust is new.
- Driving: the Intelligent Driver Model (Treiber, Hennecke, Helbing, 2000), as in `foreplay_core::gpu_traffic_tiers`.
- Traffic in open world games, from public reports only: witnesses report crimes, drivers quarrel after a bump, robbed shops shut. Rockstar's patent US 11,071,916 B2 covers building a coarse graph from the detailed road graph and finding paths on it. This crate does not do that: each destination keeps a table of the next road from every junction of the plain road graph.
- Animals at water: night and dusk peaks of leopard, hyena and wild dog, and prey avoiding hunters in time at waterholes (PeerJ 15253 and related work).

## Love and family

`living::love`. Nobody is written for anybody:

- **Who for whom.** Everybody has something about them and something they look for, and `World::chemistry(a, b)` is not the same the other way round. It only comes to anything when the two happen to meet, and keep meeting. Both are grown up, of an age, and not family.
- **What comes of it.** Falling in love, a yes or a no, dates at an hour when both are free, being stood up, a first kiss, moving in, a wedding, or a break. A no takes weeks to get over, and longer the second time.
- **Arguing** has a reason, and the event keeps it: money, drink, somebody else, jail, a missed date, who does the work at home, or only a short temper. Kind people make up sooner.
- **Children** (`World::kids`) live at home and cost money. They are not beings of the world, so nothing that happens in a town can happen to them. At eighteen they become people, with something of each parent.
- **Goodbyes.** A funeral that friends and family go to, grief, and what was left goes to the partner or the children. Children who lose both parents are taken in.

`World::closeness(id)` tells a game who is close to somebody right now, and how: holding hands, dancing, kissing, cuddling, asleep side by side, arguing, or standing together at a funeral. That is all there is to show.

```sh
cargo run --release -p foreplay-eris --example love -- 7 192    # seed, days
```

### Trust, promises and strain

`living::trust`. Trust is not liking: somebody can love a person they do not
rely on.

- **Promises.** Friends agree to meet, and borrowed money comes with a day to
  pay it back. A kept word builds trust slowly, a broken one takes most of it
  away, and why it was broken counts: jail is one thing, forgetting another.
- **Jealousy.** Some make eyes at others though somebody waits at home. The one
  at home sees it, or a friend tells them, now and then with the wrong name in
  the story. How bad it gets hangs on how jealous they are and how much they
  trust.
- **Being asked too often.** Pestering somebody after a no makes them tired of
  it. Saying sorry helps the liking sooner than the trust.
- **Strain.** Hunger, debts and bad memories add up until somebody breaks: one
  smashes things or starts a fight, one cries, one wants to see nobody for days.
  Friends notice and listen.
- **What is never forgotten.** Six memories at most stay for life and pull on
  the mood for good. The first burglary, a lost home, a rescue or a birth can
  change somebody's nature: more afraid, harder, kinder. Back at the place, or
  face to face with who did it, it all comes back.

### Everyday ways

`living::ways`.

- **Keeping clean.** People wash and need the toilet. Whoever cannot wash is
  avoided.
- **Drink and cards.** Some get hooked, sooner when life is hard. It costs them
  money and quarrels at home, until something shakes them and they swear to
  stop. Many start again, some come free of it.
- **Hunts** (`living::chase`). No dice decide a kill. The hunter creeps up on the slowest of
  the herd it can see: the old, the young, the hungry and the once injured. Then both run,
  second by second, with their own speed, breath and distance, and big prey can tear itself
  loose and hurt the hunter. Out of breath and losing ground, a hunter gives up. Cheetahs run
  about 110 m, hyenas more than a kilometre. Speeds are measured ones (Garland 1983,
  Wilson 2013), and how long each keeps them up is a guess fitted to measured chases.
- **Habits, and what breaks them.** Hunters have their hours, and an empty stomach brings them
  out in the wrong ones. Prides and packs that are not full lie in the shade by the water,
  so a waterhole is dangerous by day too. Between 8 and 16, lions make about 3 of 100 kills
  here, hyenas 10 and cheetahs 54; measured in the wild: 15, 16 and 70 (Droege 2017).
- **The water's edge** (`living::shore`). A hippo attacks who comes too near, and a calf, an old
  wound, a full pool or a meeting on land at night make that distance longer. Crocodiles
  take who comes near when they are hungry. Most people come away with a fright and
  remember the place and the hour. The distances are guesses.
- **The sea** (`living::sea`, `web::MONTEREY`). Monterey Bay with its months: grey whale
  calves pass from March to May, humpbacks stay from March to November, big sharks come in
  autumn. Seals are safe on the rocks and not on the way to their food. Orcas pick what is
  worth most: 39 of 100 kills are sea lions, 33 whale calves, 16 elephant seals and 12
  dolphins (counted in the bay: 48, 22, 7 and 11). When orcas come, white sharks leave the
  bay, and a humpback that hears a hunt may come between.
- **Injuries** (`living::wounds`). The blow decides what gives: how it came, where it
  landed and how hard. Bare fists mostly bruise; people who trained, cars, ski slopes
  and machines break bones, each in its own way. Every injury has a name, a place, a
  side and a healing time from medical records. Shoulders and fingers go out of joint
  and stay out until somebody puts them back. People choose: some go to the clinic,
  some do not, out of pride, for money, for a shift or because of the police, and what
  nobody looked after heals badly. A lost arm needs `Rules::lost_limbs`. A game calls
  `World::accident` when something hits somebody, and `World::ails` says what is wrong
  with them in words.
- **Parties.** Whoever has something to celebrate asks friends over. Guests meet
  each other, and somebody who was not asked hears about it.
- **Company.** A friend comes along with the player for a few hours
  (`Do::Along`, `World::with_player`) if they like and trust them.

### What people hold dear, and what they belong to

`living::circles`.

- **Values.** Everybody cares more or less for family, money, the law, faith, work
  and freedom. Children take after their parents, friends grow alike, and what
  happens to people moves it. Too far apart, they quarrel over it.
- **Clubs and faiths.** Friends start clubs that meet once a week. Two faiths,
  both made up, meet on Sundays, ease people's minds and give to the poorest.
- **Guilds.** Unhappy workers join up, ask for a raise, and strike if they get none.
- **Gangs.** Dishonest friends make shops pay to be left alone. Whoever will not
  pay loses the windows.
- **Secrets.** Culprits confide in somebody they trust, who may keep it, tell it,
  sell it, or go to the police. Some officers take bribes.
- **The town.** One feast in every season, and once a year a vote for mayor.
  What the mayor cares for changes how strict the police are and where the
  town's money goes.

The player can join (`Do::Join`), vote (`Do::Vote`) and stand (`Do::Run`).

The player has the same: `Do::PayBack`, `Do::Sorry`, `Do::Listen`, `Do::Invite`, and
`Act::Meet` when somebody waits.

```
cargo run --release -p foreplay-eris --example trust -- 7 60    # seed, days
```

## What waits along the way

`living::stuff`.

One table of thirteen materials (liquor, glass, blood, oil, coolant, leftovers, bait,
a lost purse and so on) says how wet, sticky, sharp, smelly, poisonous, filling or
valuable each is. A few laws ask nothing else:

- Touching passes it on, licking swallows it, and body size sets the dose.
- Wet floors make people slip and glass cuts, more so when they are old, drunk or in the dark.
- Noses follow smell. Bears and raccoons come for what people leave out.
- Whoever finds a purse gives it back or keeps it.
- It dries or rots, or somebody mops it up, and then the floor is wet.

So a couple's quarrel can end in a crash, the coolant on the road in a dead cat two
streets away, and that in a grudge. No rule says so. Cats and dogs live with people
(`Being::owner`) and are cared for, mourned and passed on.

A new material is one entry in `Stuff::matter`. `World::lying` holds what is on the
ground, for a game to draw.

Quarrels, drunk nights and illness now come from something as well: bad days, hunger,
whoever was ill nearby, or the winter.

## Dangerous places, and living off the land

`living::danger`.

- People learn to fear a place as animals do: from what happened to them, what they
  saw and what they were told. They keep the hour with it: where it happened in the
  afternoon they come in the morning instead (4 towns for 10 days: 42 % fewer hours in
  the parks from 15 to 18 o'clock, 22 % fewer at all other hours). Who does not know
  the hour is afraid of the dark. It fades over weeks.
- Animals also learn the hours: a deer that was hunted at dusk drinks at another time, and
  when the hunters come at dawn instead it learns that too (`Being::bad_hours`, eight small
  numbers for each water). Pumas and people with guns teach it alike. Shot at every dusk, deer
  drink at that hour a third less often than deer that do not learn. We also tried
  a small learned network for this; the eight numbers did better.
- Whoever is afraid goes round (`Land::route_round`), takes the car, or has a friend
  walk along. Nobody goes for fun to where they are afraid.
- Robbers wait where many pass at night and nobody caught them before. A gang makes
  people pay to get past its corner. The police walk where the most happened
  (`World::streets`).
- In the woods and meadows there are berries and mushrooms from spring to the first
  frost, for people and bears alike. Some mushrooms are the wrong ones.
- Some people hunt deer in autumn, or at any time when they have nothing to eat. What
  they leave feeds others, and what was near stays away for days.

## Good streets, bad streets, and a whole city

`living::moving`, `living::city`, `living::fold`.

- What happens in a street gives it a name (`World::rough`) that lasts for weeks.
  Rents follow the name. Those who are afraid and can pay move away, those who are
  short move to where it is cheap.
- A `City` is any number of quarters, each a `World` of its own with its own shops,
  school, police and gossip. Families move between them, for safety, work, a lower
  rent or something better, and take their children, savings and skills along.
- Quarters near the player live with the clock (`City::watch`, `City::open`). The
  others are folded into bytes (`World::fold`) and live a day at a time, side by side
  on all cores, never more than two days behind.
- Measured: 1.2 million people in 4,000 quarters need about 75 seconds of a 4-core
  machine for a game day (an hour of play). A quarter that has lived for five months
  takes some 670 bytes a person, history and streets included.
- Not yet: working or shopping in another quarter than one's own.

```
cargo run --release -p foreplay-eris --example city -- 16 60 60
```

### On a map of your own

`living::plan`. A game with its own map lists its junctions, roads, buildings and
wild places in a `Plan`. `Plan::cut(150)` makes neighborhoods of about 150 homes of
it, and `City::on(seed, &cuts)` lets people live there.

- Each neighborhood keeps to one district and takes that district's prices. Hamlets
  join the nearest one. Houses with flats get a home on every floor.
- Every neighborhood needs food, work, a clinic, the police and somewhere to sit in the
  evening. Where the map has none, a house in the middle becomes one, or a house on the
  edge for a workshop. `Cut::places` says which building each place is in, so the game
  can hang out the right sign.
- Roads keep their bends and every place keeps its position. Buildings on a path or on
  a road that leads nowhere go by the nearest real road.

The shared island (`foreplay-isla`) comes ready with the feature `isla`:
`City::on(seed, &isla::plan().cut(150))`. About 25,000 people move into its 4,374
buildings, in 98 neighborhoods. A game day takes 2.5 seconds of a 4-core machine.

```
cargo run --release -p foreplay-eris --features isla --example isla_life -- 30
```

To show them, call `City::watch` with where the player is, `City::frame` with the game time of
every picture, and `City::seen(centre, radius)`: whoever is out of doors there, with where they
are, the way they look, where they come from and where they are going. A game draws bodies and
cars for those and for nobody else. The window of the `isla` example does it
(`examples/isla/life.rs` of `foreplay-tessera-scatter`).

## A million people

`living::pack`.

- `World::pack` writes one being into a few hundred bytes and `World::unpack` brings
  it back. A share takes one byte, and only what is unusual about somebody is
  written at all.
- With `Rules::keeps` set to some days, the book lets go of small events older than
  that. What matters for good stays, and so does what somebody still remembers.
  Nobody behaves differently for it. Events keep their numbers, and a forgotten one
  reads as `What::Nothing`.
- `tests/pack.rs` fails when a person and their share of the history take more than
  1,000 bytes after 300 days. A new feature is written down only for those it
  happens to.
- Every decision has its own dice (`World::own_dice`), so one small change alters
  what follows from it and nothing else.

A running `World` still holds everybody unpacked.

## Buildings, rents and owners

`living::estate`. Every home and shop has an `Estate`: an owner, a rent, a price, and often a loan. Money is in real dollars.

- **Owners** are the people who live there, landlords in town, the town itself, or somebody rich and far away.
- **What a room is worth** hangs on where it is: near the shops, near the college, how full the town is. Empty rooms get cheaper. When nothing is free landlords ask for more, and a cold one asks for more than a kind one.
- **Mortgages.** People with a little saved buy with a loan. Miss four weeks and the bank takes the house.
- **Shops** pay rent too. In a village that is some 600 dollars a week; the same shop in the middle of a big city costs many times that. One that cannot pay for four weeks goes out of business, and everybody who worked there knows why. It stands empty and gets cheaper until somebody with savings and nerve tries again.
- **Students** live round the college, three to a house, and pay room by room. When they finish they look for work.
- Where there is no work, those with nothing to stay for take the bus out of town.

```sh
cargo run --release -p foreplay-eris --example estate -- 7 240    # seed, days
```

## The player is one more person

`living::player`. `World::join` puts a person in town who has the same purse, landlord, bosses, police and hearts as everybody else. Only the deciding is left to the game:

```rust
let me = world.join(0, "Robin Vale", 27);
world.player_enters(place);                 // the game's own body has walked in here
for what in world.choices() {               // everything possible here and now
    menu.add(world.choice_says(what), what);
}
world.choose(picked);
if let Some(q) = world.asked { /* somebody waits for an answer: `Do::Answer` */ }
```

Rent a room, ask for work, buy a house or a shop with a loan, open a shop that went under, fish, steal, rob, break in, get caught. Talk to anybody; ask any grown person out who might say yes or no by the same rules as between two others, and they may ask first. Nobody is set aside for the player. Miss the date, the shift or the rent and it goes as it would for anybody.

## Many spaces in one building

`living::spaces`. `Land::house` stacks places at one address, floor by floor: each keeps its own use, rent, owner and people. The demo town has one with a hotel, an office, a lab, three studios and flats.

- **Offices and labs** give work and live off customers all over the country.
- **Hotels** take people on holiday, most in summer, people on business, most midweek, and couples for an evening. `World::guests(hotel)` says how many are there tonight.
- **Studios** go to people with an idea that will not leave them alone, often after a broken heart or a lost job: a museum of lost buttons, songs for owls. They pay the rent, work on it after hours, and finish it or give up. Now and then people come from far away for it.

## Who eats whom

`living::web` holds the food web of a kind of country in the numbers of real life: who belongs there,
how many live on 100 square kilometres, what one eats in a day and of what, how fast it grows back,
and who cleans up the dead. `FOREST` is the North American forest, each number with its source or the
word "guess".

```rust
use foreplay_eris::living::{World, web::FOREST};

let world = World::inhabit(land, &FOREST, 16.0, seed);  // your map, and its size in square kilometres
FOREST.eaters(Species::Deer);                           // the hungriest for it first
FOREST.ledger();                                        // what is asked of each kind, and what it gives
```

To add a country: new kinds at the end of `Species` and `Species::ALL`, a `Nature { .., ..Nature::PLAIN }`
row each with `start: 0`, and a `static` web beside `FOREST`. `tests/web.rs` shows what it must pass.
