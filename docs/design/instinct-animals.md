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
| Manta, bat ray, stingray, green turtle, sea lion | `animal::fins`, a stroke for each kind |
| Octopus | `animal::arms` |
| Market squid, Humboldt squid, Kraken | `animal::jets` |
| Sardines, as a school | `animal::flock` says where, `animal::water` how |
| Otter, jellyfish, crabs | their own code in Fauna |
| Deer, horse, bear, raccoon, mouse, hare, squirrel, elk, wolf, coyote, fox, lynx, camel, hippo, big cats, hyena, crocodile, alligator, cattle, buffaloes and wildebeest, gazelle, pigs | `animal::land`, a way for each kind |
| Gull, pelican, cormorant, tern, frigatebird, eagle, vulture, condor, crow, owl, flamingo, macaw, toucan | `animal::air`, a way for each kind |
| Ostrich, emperor, king and African penguin | `animal::steps` on their feet; penguins under water by `air::Diver` |
| Hummingbird, insects, snakes, spiders | their own code in Fauna |

Next, one kind at a time: crocodile and alligator.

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
| Orca at sea, 1.4 m/s | 0.43 Hz | 0.43 Hz |
| Sperm whale at 1.6 m/s | 0.20 Hz | 0.20 Hz |
| Humpback at 2.6 m/s | 0.25 Hz, swing 2.6 m | 0.25 Hz, 2.5 m |
| Whale shark, cruising | 0.13 to 0.15 Hz | 0.14 Hz |
| Great hammerhead, lies on its side | 50° to 75°, up to 0.9 of the time | 62°, 0.9 |
| Trout of 25 cm at 2 lengths/s | 3.5 Hz, swing 0.16 | 3.5 Hz, 0.15 |
| Yellowfin tuna of 53 cm at 1 m/s | 3.2 Hz, swing 0.17 to 0.20 | 3.0 Hz, 0.17 |
| Eel of 21 cm at 1.4 lengths/s | 3.1 Hz, swing 0.14 | 3.1 Hz, 0.14 |
| Sunfish of 1.2 m at 0.6 m/s | 0.3 to 0.6 Hz | 0.45 Hz |
| Surfperch of 28 cm at 1 length/s | 1.6 fin strokes/s, tail still | 1.6, tail still |
| Bird wrasse of 15 cm at 0.22 m/s | 2.9 fin strokes/s, tail still | 2.9, tail still |

The sprint was measured on a Pacific white-sided dolphin of 2.1 m, ours is a
bottlenose. The papers are named at the top of `water.rs`. Guesses:
a sperm whale in haste, the whale shark's midline, how long a hammerhead stays on one side, the white shark's midline in a sprint, how
far a startled turn whips round.

Dolphins kick and glide below their cruising speed, brake with their flippers,
bank into turns, and stop beating in the air (`Swimmer::aloft`). A larger one
beats more slowly (`Swimmer::size`).

### A dolphin at its ease

Measured with Rushes in a film of a bottlenose that swam past a reef, two kicks,
with how far it was turned away from the camera taken out (`Way::loose`). An
earlier tracing by hand had not done that, and moved the trunk twice as far:

| | Filmed | Here |
| --- | --- | --- |
| One kick | 1.65 s | 1.7 s |
| Chest, up and down | 10° and 12° | 12° and 10° |
| Body bends, to its belly and to its back | 42° and 25° | 43° and 23° |
| Tail off the line of the chest, down and up | 0.32 and 0.18 lengths | 0.30 and 0.17 |
| Tail hangs slack right after the kick (by hand) | 0.17 lengths | 0.15 |
| Trunk rises and sinks, from top to bottom | 0.06 lengths | 0.06 |
| Glide after it | about 3.5 s | two thirds of the time |

The whole body goes along with the kick: the chest dips as the tail comes up,
the back arches in one round curve, the trunk rises and sinks. It never swims
along a string: it wanders to both sides and up and down on its way, and lolls.
The arch is all behind the chest, so the nose keeps its line. The test
`a_kick_is_the_one_on_film` holds these numbers.
The flukes are thrown on in line with the peduncle, up as well as down, as the
film shows. After a sprint a dolphin stops kicking and lets its speed run out;
it brakes only where it has to stop.
The orca does the same as often as it was tagged at sea; how it kicks is a guess.

### Play

Eris picks what a dolphin would like (`foreplay_eris::play`), the swimmer does it:

| `Swimmer` | What |
| --- | --- |
| `lean` | over to its left, in radians, in its own time |
| `play(Move::Roll { left, turns })` | round its long axis, and on |
| `play(Move::Nudge)` | a push of the beak, the head up at its end |
| `play(Move::Nod)`, `play(Move::Tilt { left })` | the head twice up and down; to one side |
| `hang = Some(up)` | brakes and hangs in the water with its nose so far up |
| `playing()` | what runs now; `play` says no while one runs |

In a leap the game moves it and sets `aloft`, `tilt` along the path and the real
`speed`. The body lies along that path by itself (`Beat::flies`): straight as it
leaves, round over the top, in snout first with the flukes following, as wild
dolphins did on film.

## Four legs (`animal::land`)

A `Way` says how long a stride is, how long a foot stands, how far the back
bends into a turn and how far the body tips at a start or a stop. It counts in
hip heights and in `sqrt(g * hip)`, so it holds at any size. The order of the
feet stays in Fauna (`Gait`), and so does the reach of the legs (`Walker`).

| | Measured | Here |
| --- | --- | --- |
| Dog of 28 kg, stride at 0.8, 2, 3.2 and 7 m/s | 0.73, 1.08, 1.44, 2.57 m | within 5 cm |
| Dog, part of a stride a foot stands | 0.70, 0.51, 0.41, 0.24 | within 0.03 |
| Dog, time a leg swings, at any speed | 0.27 s | 0.23 to 0.31 s |
| Horse, strides a second at 4.4, 9 and 17 m/s | 1.48, 2.02, 2.41 | within 9 % |
| Horse, a foot stands at 9 and 17 m/s | 0.28, 0.20 | within 0.03 |
| Hippo, strides a second when a foot stands 0.65 and 0.42 | 1.2, 2.2 | 1.2, 2.1 |
| Crocodile and alligator at their fastest, a foot stands | 0.42, 0.49 | 0.42, 0.49 |
| Lion, tiger, cougar, lynx, cheetah at a walk, stride in hip heights | 1.64 to 1.80 | within 10 % |
| The same, a foot stands | 0.65 to 0.68 | within 0.06 |
| Elephant, stride at any speed | 2.0 u^0.35 hip heights | within 7 % |
| Elephant, a foot stands | 0.53 - 0.32 log u | within 0.02 |
| Mouse to horse, strides at an easy trot | 3.35 M^-0.13 a second | within 15 % |

Before this a stride was up to a quarter too long, so a run looked like slow
motion, and a foot stood equally long at every speed of a gait.

Into a turn the head looks first, then the trunk bends, and each foot lands
where the body will be along the curve. At a start the weight goes back on the
haunches, at a stop onto the front legs, while the head stays level.

Sources: Maes and others 2008 (dogs), Bullimore and Burn 2006 and Witte and
others 2006 (horses), Day and Jayne 2007 (cats), Hutchinson and others 2006
(elephants; no animal here goes by it yet), Hutchinson and Pringle 2024 (hippos,
which trot even when they walk), Hutchinson and others 2019 (crocodiles and
alligators), Heglund and Taylor 1988 (mouse to horse; hare
and squirrel by the same rule). Guesses: how
far each back bends and tips, and all of the deer beyond the rule for its size;
how much longer than a dog's a cat's strides are beyond a walk; the bear's longer stance;
the slow walk of the crocodile and the alligator. Their fast strides are a third
shorter than measured, because the legs of the model reach no farther.

A new animal: write it a `Way` here and name it in Fauna's `ways.rs`. Until then
it goes by the `duty` and `stride` of its `Gait`, as before. Look at it with
`--example fauna_stills -- OUT.png wolf turn 8 top` (also `start`, `stop`, `spin`).

## Wings, rims and flippers under water (`animal::fins`)

Three kinds of stroke: `Wing` (manta, bat ray), a `Rim` that waves from front
to rear (stingray), and an `Oar` (turtle, sea lion). Each stroke throws the
body on and lifts it a little; between strokes it slows and sinks (`Ride`).

| | Measured | Here |
| --- | --- | --- |
| Manta, beats a second at 1 body length/s | 0.41 | 0.41 |
| Manta, way down of the wing | 0.43 of a beat | 0.43 |
| River stingray, waves a second at 1.5 and 2.5 lengths/s | 2.5, 3.8 | within 12 % |
| Stingray, rim from top to bottom | 0.13 of its width | 0.15 of its length |
| Green turtle, one beat | 4.2 s | by its speed, 0.2 a second when grown |
| Green turtle, twist of the flipper down and up | 72°, -28° | within 6° |
| Sea lion, pulls a second on the way up from a dive | 0.42 | 0.42 |

The papers are at the top of `fins.rs`. Guesses: the bat ray's beat, which
nobody has counted (it lies between cownose ray and manta), how often each
kind glides, and the path of the sea lion's flipper, from pictures.

A new ray: give its `batray::Kind` a `goes`, `Goes::Wings(&fins::…)` or
`Goes::Rim(&fins::…, rows)` with nine places along its rim. The test
`nothing_jerks` in Fauna sends one round corners, in a hurry and to a halt.

## Wings (`animal::air`)

A `Way` says how often a bird beats and by how much its beats differ, which
`Film` its joints follow, and how hard each beat shakes its trunk. At its
hardest (`strain`: slow flight, a climb, a landing, a gust that lets it sink) it
beats faster and wider. `Flight` in Fauna's `wing.rs` decides when it beats and
where it goes, and draws the wing in to fall or sit.

A `Film` is one beat of a real bird: how far arm and hand point up and back and
how far the wrist is from the shoulder, and how far their front edges turn up,
each as a mean and two or three waves.

The wing shows as one curve. Skin holds its front edge straight from the
shoulder to the wrist however the elbow bends, the feathers behind it slide over
each other, and from the elbow to the middle of the hand they share the bend of
the wrist between them. A `Limb` hands on whole turns, never angles about three
axes: a gull's wrist comes near a right angle, where those jump.

| Film | From | Used for |
| --- | --- | --- |
| Pelican | a Dalmatian pelican in slow motion, two beats of both wings measured with Rushes, the turn of the front edges from how broad they look in 10 pictures | brown pelican |
| Gull | Liu and others 2004 | gull, tern, frigatebird, crow, owl, macaw, toucan |
| Crane | Liu and others 2004 | condor, eagle, vulture |
| Goose | Liu and others 2004 | cormorant, flamingo |

| | Beats a second | Tips, top to bottom |
| --- | --- | --- |
| Western gull | 3.05 | 42° |
| Brown pelican | 3.01 | 61° |
| Double-crested cormorant | 5.03 | 54° |
| Elegant tern | 3.77 | 47° |
| Magnificent frigatebird | 2.24 | 37° |
| Golden eagle | 2.9 | 52° |
| Turkey vulture | 2.99 | 55° |
| Condor | 2.7 | 48° |
| American crow | 4.8 | 46° |

The papers, and what was measured on which bird, are at the top of `air.rs`.
Beats are measured or follow from the rules there. The way of the tips is the
film's, made wider or narrower for the span as `reach` says. Guesses: that a bird
nobody traced moves its joints as its film does, that three of the films bend
the elbow and turn the front edges as the pelican does, how far an elbow is from
straight at its longest, how far the fingertips bend, and how a glider holds its
wings.

A glide is never still (`Way::floats`). Both arms, both hands and the whole bird
go to and fro all the time, each at a pace of its own, on top of what gusts do:

| Gliding pelican | Filmed, one standard deviation | Here |
| --- | --- | --- |
| Arms up and down | 1.1° and 1.7°, about every 0.5 s | 1.4°, 0.5 s |
| Hands against the arms | 0.9° and 1.8°, every 0.4 to 0.5 s | 1.5°, 0.45 s |
| Leans to both sides | 1.7°, every 0.7 s | 1.7°, 0.7 s |
| Trunk up and down | 0.8 % of the span, every 0.7 s | 0.8 % |
| Wings drawn in as the glide goes on | up to a tenth of the span | the same |
| Height over the water, gliding and beating | 0.33 m and 0.52 m (Hainsworth 1988) | 0.2 m more as it beats |

The first four are from two glides of a young white pelican with a camera on its
bill, at life speed (it beats 3 times a second there). Out of a glide the wings
go down at once and all the way; the last beat ends where the wings pass level
on the way up (`Way::starts`, `Way::ends`). Guesses: that other birds do it as
much, how often the wings draw in, how the nose goes, how alike both wings are,
and how long a burst of beats and a glide last.

A new bird: write it a `Way` (`air::beats` gives the beats from weight, span and
wing area), and give it to its `Manner` with its span and where its wingtips are
(`tip`). The tests in `wing.rs` hold the real wingtips to it. A traced beat of
its own is best: add a `Film`. [Rushes](../RUSHES.md) makes one from a video,
with the error of every number.

## Wind (`animal::wind`)

`Wind` is the air at a place and a time: the mean wind by height, and gusts as
strong and as long as aircraft are tested with (Dryden, MIL-F-8785C). It keeps
no state, so a flock meets each gust one bird after the other. Whoever lets
birds fly sets `Flight::wind`, with the same `time` for all; it is calm
otherwise.

- A bird holds its way through the air: its nose points into a wind from the
  side, and it is slow over the ground against the wind.
- `Buffet`: a gust lifts the wings about the shoulders first, then they turn
  their front edges down and let half of it go, as a barn owl's (Cheney and
  others 2020). What is left heaves and rolls the trunk; the bird steers back.
- Gliding gulls and terns bend their elbows more the harder it blows (Harvey and
  others 2019).

Guesses: that all birds answer a gust as an owl does, larger ones slower, and
how fast they steer back.

## Flocks and schools (`animal::flock`)

`Flock` only says who goes where: `wish(k)` is a direction and a speed, and
`air` or `water` moves the body. `tell(k, at, here)` says where the body got to.
Nobody leads. Each one heeds the few nearest to it; a `Haunt` turns back only
those who cross its edge, and the rest follow them.

| Measured | There | Here |
| --- | --- | --- |
| Starlings, each heeds | 6 to 7 nearest | 7 |
| Starlings, to the nearest one | 0.68 to 1.51 m | 1.06 m |
| Starlings, how much all go one way | 0.96, from 0.84 to 0.995 | 0.997 |
| Starlings, a turn runs through them at | 20 to 40 m/s | 24 m/s |
| Starlings, thick to wide to long | 1 to 2.8 to 5.6 | 1 to 2.0 to 3.3 |
| Fish, to the nearest one | 1.5 to 2 lengths, hardly under 1 | 1.9, never under 1 |
| Anchovies, a fright runs through them at | 7.45 m/s, give or take 3.5 | 5.7 m/s |

Not there yet: our flock is less flat than a real one, and steadier. Fish were
not seen to copy each other's direction (Katz); ours still do a little, because
without it a school falls apart. That, how hard they push apart and what they
do in fright are guesses.

The surf game's sardines swim by it (`School::drives` in `dive/life.rs`).
`in_a_v` and `late` place geese or ibis in a V and time their beats.

Sources: Ballerini and others 2008 (two papers), Cavagna and others 2010,
Attanasi and others 2014 (starlings), Katz and others 2011 (shiners), Gerlotto
and others 2006 (anchovies), Portugal and others 2014 (ibis).

## Sitting, howling, washing (`animal::sit`)

`Walker::sit(true)` sets a dog, wolf, fox or cat down on its haunches, `sit(false)` gets
it up; other kinds answer `false`. The hind feet come up under it in two steps each, the
rump goes down until its flesh is on the ground, the heels lie flat and the forefeet stay.
`Walker::washes(true)` lets a sitting cat lick a forepaw and wipe its face with it.
`Head::Howl` puts the muzzle to the sky, sitting or standing. A wolf from
`Plan::with_jaws()` opens its mouth and shuts its eyes as it howls; foxes, coyotes and
dogs have no lower jaw that opens yet, so theirs stays shut.

| | Measured | Ours |
| --- | --- | --- |
| Back from the withers to the loin, cat and fox | 25 to 27° up | 23 to 49°, by kind |
| Hind toes behind the front ones, in shoulder heights | 0.13 to 0.23 | 0.11 to 0.20 |
| Licks a second | 1.4 ± 0.6 | 1.4 |
| One howl, wolves of the Mackenzie valley | 4.14 s | 4.14 s |

The angles are our own, from two photographs, so they are few. The seconds of sitting
down, the number of licks and wipes, and the breath between two howls are guesses.
Sources are at the top of `sit.rs`. Look at it with
`fauna_stills OUT.png wolf sit 8`, `cat wash 8 front` or `wolf howl`.

## Curling up to sleep

`Walker::curl_up(true)` beside `Walker::rest(true)` makes a dog, wolf, fox or one of the
smaller cats round once it lies; `Walker::asleep()` puts it down that way. It uncurls by
itself before it gets up. Lions and tigers answer false: they sleep stretched out. A cat
from `Plan::with_jaws()` shuts its eyes, also while it washes, and so does a dog, a wolf or
a fox from `Plan::with_lids()`. Look: `fauna_stills OUT fox curl 1 front`.

The shape is by eye, after photographs of sleeping foxes and cats on iNaturalist
(observations 99270068, 108198141, 19806750 and 231311759; looked at, not kept): the nose at
the hind feet, the rump rolled on to the outer hip, the feet inside, the tail round the
front. The body's own flesh decides how far it sinks. Guesses: 1.8 s to curl up for a hip
0.62 m high, and how far each part of the back bends.

A tail now comes up behind an animal as it lies down, and lies on the ground. Before, a
fox's went up to half its height through the ground, and a puma's jumped as it got up.

## Eyes, lids and brows (`Plan::with_lids`)

An animal from `Plan::with_lids()` (cats: from `Plan::with_jaws()`) has eyeballs that turn
in their sockets, lids that shut over them and a brow, and `Walker` moves them by itself:
it blinks, it looks about and into a bend before its head does, its upper lid goes up and
down with the ball, a frightened one opens its eyes wide and blinks less, and the ball sinks
a little behind shut lids. `Walker::holds_eyes` sets all that by hand, for a scene;
`Walker::glance` tells how it stands. Kinds stay apart: how often each blinks, and what is
measured and what is guessed, stands at the head of `gait/eyes.rs`.

- Dogs lift the inner brow, which bunches over the inner corner of the eye and takes the
  lid along. Wolves and their kin hardly can; horses can. Cats, cattle, deer and the rest do
  not: we found no source for such a muscle in them.
- The eyes of horses, cattle, deer, camels and giraffes roll as the head goes down, up to 50
  degrees each, so that their long pupils stay level (Banks and others 2015,
  10.1126/sciadv.1500391, saw it in goats, deer, horses and sheep).
- The lids meet all along the slit at once: each part of a lid goes as far as the two are
  apart there. One bone would drag the skin through the ball on so long a turn, so the
  upper lid has a second that goes half as far.
- The lids of elephants and hippos lie in the shape of the head itself and are far longer
  than the ball is wide. `slits.rs` measures them there; they slide over the ball more than
  they roll, and the flesh in the corners sinks in with it. That they blink like horses is a
  guess: we found nobody who counted.
- Apes and monkeys have no `Walker` yet. `primate::game::Rig::poses(&stance, &glance)` sets
  their eyes, lids and brows, and a `Blinker::ape(name, seed)` stepped with the world gives
  that glance: each kind blinks as often and as long as Tada and others counted in 2013
  (10.1371/journal.pone.0066018), and looks elsewhere with as many of its blinks.
- Their faces: step a `Mien::new(mien::apes::face(name)?, seed)` with a `Mood`, then
  `rig.faces(&stance, &mouth::looks(&mien, glance), &mouth::Mouth::of(&mien))`. Which faces they
  make when is `mien/apes.rs`, with its sources; how far lips and jaw go is by eye. A macaque
  smacks its lips with `utter(Some(apes::LIP_SMACK))` and `loud` up and down five times a second.
- Crocodiles and alligators shut the eye from below, draw it in, and have a third lid that
  sweeps over the ball from the lower front (`Glance::third`). They have no brow. A blink comes
  every few minutes. The sources are in `gait/eyes.rs`. The third lid is dull here; a real one
  lets some light through.
- Seals, elephant seals, sea lion, sea otter, manatee, dolphins, orca, sperm whale, whales and
  turtle: `grow_seeing` in place of `grow` gives the body and its `Lids`. Step a `Blinker` for
  the kind (`seal`, `sea_lion`, `otter`, `manatee`, `whale`, `turtle`) and hand its `Glance` to
  `Lids::glances` with every pose. `Sleep::Half` is their sleep with one eye open. A manatee
  blinks with its third lid, and a turtle has one too. The eyes of dolphins and whales look each
  its own way, and the lids go along. How often any of them blinks is a guess: we found no count.

Seen close, an eye wants a fine skin (a cell of 4 mm or less on a puma); a coarser one opens
gaps above the shut lid.

Look: `EYES="0 0 0 0 0 0;1.08 1.08 0 0 0 0;0 0 0.2 0.1 0 0;0 0 0 0 1 0" fauna_stills OUT.png
labrador stand 4 eye 0 skin 0.0045` (left and right shut, looking left and up, brow, fright, third lid). For an ape: `game chimpanzee eye 0 20000 0.6`.

## What it feels, in its face (`Walker::feels`)

`Walker::feels(Some(Mood::of(Feeling::Threat, 0.8)))` puts a feeling into the face of a wolf,
a dog, a cat or a horse from `Plan::with_jaws().with_lids()`; `None` lets it go again. `Walker::utters(Some(mien::GROWL),
loud)` shapes the mouth for a call, told every step with how loud the sound is at that moment.
Which muscles a feeling draws, how often and how fast, is `mien.rs`, with its sources at its
head. `gait/faces.rs` turns that into ears, lids, brows, lips and jaw. What the animal does
goes first: jaws that hold something do not open for a feeling.

- The lips have three bones a side (`muzzle.rs`): the upper lip goes up over the fangs with
  wrinkles beside the nose, the corner back or forward, the lower lip down. That these move
  is from the coding systems for dogs and wolves; how far, is by eye.
- Not shown yet: the tongue, licking, panting and sniffing.
- Lips move only in wolves so far, jaws in wolves and cats; ears, lids and brows in all four.
  Other kinds have no such face yet, and `feels` says so. An animal that was never told a feeling moves as before.
- Look: `MOOD="calm;threat;fright;sleepy;play;growl 0.5" fauna_stills OUT wolf stand 6 head`.

## Stretching

`Walker::stretch()` lets a dog or a cat of any size stretch once where it stands: it steps
out with its forefeet and bows, yawning if it has a jaw that opens, then goes forward over
them with its hind legs out behind, and steps up again. It breaks off when it is to go
somewhere. Look: `fauna_stills OUT fox stretch 8`.

Both poses are by eye after photographs of red foxes on iNaturalist (131290881, 253168235;
looked at, not kept). A stretch lasts 5 to 10 s, with the mouth open for 2 or 3 s, in the
only animals we found timed, lambs before birth (Fraser 1989,
<https://baillement.com/dossier/pandicule_fraser.html>); ours takes 6.4 s at every size. The
seconds of each part are guesses.

## Lying down and getting up (`animal::rest`)

`Walker::rest(true)` lays a four-legged animal down, `rest(false)` gets it up.
Each kind has a `Lies`: how far its front and hind end are down at which second.
Fauna picks it in `ways.rs`. A bigger one takes longer, by the root of its size,
and one that is afraid or wants to run is up about three times as fast.

| Kind | Down | Up | From |
| --- | --- | --- | --- |
| Cattle | knees, then hind end, 5.6 s | hind end first, 8.3 s with 4 s on the knees | measured on dairy cows in stalls |
| Pig | knees, shoulder, hind end, 18.7 s | sits, then stands, 9.8 s | measured on sows |
| Dogs, cats, bears | both ends, 1.3 s | front end first, 1.14 s | time from greyhounds, order from Nickel |
| Horse, zebra | knees first, 3.4 s | legs out ahead, sits, throws its head, 3.0 s | order described, seconds guessed |
| Deer, elk, camel | as cattle | as cattle, without the wait | order known, seconds guessed |
| Hippopotamus | as a pig | as a pig | guessed |

Sources and all guesses are at the top of `rest.rs`. Look at it with
`fauna_stills OUT.png horse rise 8`.

## Grazing (`animal::graze`)

`Head::Graze` crops: a bite, a pluck to tear it off, the next tuft beside it, and
after some bites a step on. Then `Walker::moves_on()` is true: give it a slow
`speed` until it is not. `Head::Ground` still only holds the lips down, to drink.

| Measured | There | Here |
| --- | --- | --- |
| Cattle, bites a minute | 47 to 69 | 62 |
| Horses, bites a minute | 39.5 | 39.5 |
| Cows leave a spot after one, two, three bites | 20, 19, 15 % | 20, 16, 13 % |
| Mares leave after one bite | 24 % | 24 % |
| Moves to the next spot that are one step | 89 % | 89 % |

Deer graze as cattle do, which is a guess, as are the pluck and how far the head
goes aside. Sheep and goats bite three to four times as fast as cattle (Mulvenna
and others 2018) and need a `Grazes` of their own when they come.

## Stalking and pouncing (`animal::pounce`)

Cats and the fox creep up low and leap on what they hunt. When to do it is
decided elsewhere (Eris, or the game); this is only how.

- `Intent::low(1.0)`: creep, or crouch and wait when the speed is 0.
- `Walker::spring()`: how far it can leap at the speed it has now, in metres.
- `Walker::leap(to)`: gather, push off, fly, land with the forefeet on `to`, and
  go on. It says no when that is too far, or when it lies or is in the air.
- `Walker::leaping()`: how far through the leap it is, 0 to 1, or none.
- `Walker::strikes()`: the forefeet are down on the target.

Measured: creeping, the hips go from 0.70 to 0.50 of the length of the legs at the
same speed, and a forefoot lands 0.30 of a stride after the hind foot on its side
(Bishop and others 2008, doi 10.1371/journal.pone.0003808). A cat leaves the ground
at up to 4.1 m/s (Harris and Steudel 2002, as quoted by others) after a push of some
0.15 s (Zajac and others 1981). A fox leaves it at 40 degrees, give or take 6
(Henry, Red Fox: The Catlike Canine), and rises 0.5 to 0.6 m (PMC11087747).

Guessed: how the push grows with size, how a run flattens the leap, how low a cat
can crouch when it stands still, how it gathers itself, how much speed a landing
takes. Nobody seems to have measured the leap of a big cat at its prey.

The feet find back into their stride after a leap like something with weight
(`Late` in fauna `gait.rs`). The same goes when an animal sets off or stops:
before, a foot in the air could snap to its new place there.

Look: `fauna_stills OUT.png puma creep|wait|pounce|leap 8`.

### Taking hold and bringing down (`Walker::hold`, `Walker::grabbed`)

A cat does not land on its prey: it hooks its forepaws into it, bites, and
hangs on with its hind feet on the ground. The game says where; the walker moves
the body so that it can be.

```rust
// Every step, `a` hunts `b`:
let paws = [b.on(Part::Shoulder, near), b.on(Part::Withers, -near)]; // left, right
if a.reaches_in(paws).is_some_and(|s| s < 0.6) { a.leap_on(paws); }
if a.leaping().is_some() || a.holds() {
    a.hold(paws, b.on(Part::Nape, near));
    a.beside(b.trunk_of()); // its body stays out of the other
}
a.step(dt, &want, ground);
if a.holds() && !had { b.grabbed(a.at, a_mass * speed / (a_mass + b_mass)); }
if a.holds() { b.held_from(a.at); }
```

- `Walker::on(part, side)` is a place on the skin, wherever the animal goes or falls.
- `held_from`, told every step, says where the hunter hangs now: a leap can carry it over the
  back. One that will fall swings round to that side and goes down there, with its back to
  the hunter. `beside` keeps the two trunks out of each other; what falls or swings round
  shoves the hunter aside, and its hind feet step along.
- `grabbed` (one that holds on) and `struck` (a blow) say whether it falls. It falls when
  the push carries its body further than it can put a foot: `v * sqrt(height / g)`.
  So a puma pulls down a deer, and an elk stays on its feet and drags the puma along.
- Down, `upper()` says which side is up. Go for the throat from there. `fights(1.0 .. 0.0)`
  is how hard it still kicks.
- One that is grabbed fights: it tears its neck away from the side the teeth are on, whips
  its head about, kinks it back at the face of the one that bites, wrings its spine, bolts
  and whirls round with the hunter on its back. `grabbed` tells at
  once whether it will fall, but its feet hold it for a while first (a deer 1.1 s, a hare
  not at all): wait for `fallen()` before you take the throat. Down, it throws its head up,
  arches its back and pushes itself round, in bouts, as hard as `fights` says. One that
  stays up fights only as long as you call `fights` at least every half second.
- `Walker::feeds(at)`: eat there, gnawing, and now and then pulling up and back.
- Say `hold` every step. Not told for 0.1 s, it lets go and stands.

Measured: the gallop's bend of the back, about 32 degrees from end to end, after a cheetah
at 10 to 15 m/s (AcinoSet, Joska and others 2021, six cameras; four strides of one
run, solved again from their marks). Guessed: how far a step to
catch itself reaches, how the legs give, the kicks, how far behind its paws a cat hangs,
and the whole struggle: how long it keeps its feet, how fast and how far neck and trunk
twist. No measurement of it was found; collars on pumas only show that the wrestling with
a grown deer takes minutes (Wang and others, Movement Ecology 2015).

Nobody gets up again after a fall yet.

### Toes and claws (`Plan::with_toes`)

`Plan::puma(1).with_toes()` has paws that bend, for an animal seen close by (cats and
dogs; hoofed animals and those on their soles stay as they are). It goes together with
`with_jaws`, either one first; grow the body from the same plan. Nothing has to be
told: the toes stay flat while the heel of the paw comes up, hang in the air, stretch
before they land, and spread and close on what a cat holds, with the claws of its
forepaws out. Drawn in, the claws lie inside the toes.

Measured: X-rays of walking cats (Caliebe and others 1991, [10.1111/j.1460-9568.1991.tb00807.x](https://doi.org/10.1111/j.1460-9568.1991.tb00807.x))
have the knuckles at 240 degrees at touch-down and 300 at the end of the stance. Ours go
from about 244 to 277 in front and from 225 to 290 behind. Guessed: how far the toes
stay flat, how far they hang, spread and close, and the size of the claws.

Look: `fauna_stills OUT.png puma walk 16 paw` (`hindpaw`), and `puma hunt 1 paw 3 deer 3.1 3.1`.

### Jaws, tearing, dragging (`Plan::with_jaws`, `Walker::tears`, `Walker::drags`)

`Plan::puma(1).with_jaws()` is the same cat with a lower jaw that opens (all our cats
and both wolves; others stay as they are). Shut, its face is where it was, vertex for vertex. Grow the body
from that plan and give the same plan to the `Walker`: it opens its jaws before it hits, shuts them on what
it holds and chews by itself. `opens(radians)`, told every step, is for a roar or a yawn.

```rust
// At a carcass: haul, shake the head, chew, take hold again.
a.tears(place, way);
if let Some(pull) = a.pulls() {   // the skin or meat between its teeth
    flap.follow(pull.at, pull.hard);
    if flap.torn() { a.gives(); } // its head flies back, and it chews
}
// Off with it, once it is down: first `hold` the nape, then every step
a.drags(b.on(Part::Nape, up));
a.step(dt, &want, ground);        // where to: `want`, no faster than the load lets it
b.dragged(b.on(Part::Nape, up), a.bite_at(), a.trunk_of());
b.step(dt, &Intent::STAND, ground);
```

- Nobody says `gives`: the piece comes off by itself after about three seconds.
- Big prey slides along beside the legs of the cat, its back to them, its neck lifted.
  Prey of less than a third of the cat's weight is lifted off the ground.

The cats' skull and teeth are the ones the faces were solved with. The wolves' teeth were
measured on a scanned wolf's skull (037_C_WOLF, CC0) that is laid into the head by eye and
nose tip; their gums, their tongue and how far the lips draw back are by eye. A wolf from
`with_jaws()` has the lids of `with_lids()` as well. Under the painted lips of our foxes,
coyotes and dogs there is too little chin yet to hold teeth. Guessed: how wide they gape (1.0
radians at the strike, 0.42 around a neck), how hard and how often they pull and shake,
and the pace of a cat that drags. Chewing goes at 2.1 strokes a second for a puma, between
the bounds that Virot and others (Scientific Reports 2017) give for a mammal of 60 kg.

As the jaws open the face goes with them: the corners of the mouth bend into a round
curve, the cheeks spread, the whisker pads are drawn up and the eyes squint; one that
roars or yawns tips its head back. How far each part goes is judged by eye from
photographs of open mouths.

Look: `fauna_stills OUT.png lion gape 1 head`, and `puma hunt 4 side 3 deer 9 13 drag`
(or `tear`).

Look: `fauna_stills OUT.png puma hunt 12 side 3 deer 2.5 9`.

## Soft arms (`animal::arms`)

`Octopus` has eight arms (or as many as it is built with) that point anywhere at
every place along them, and grow longer and thinner. Ask it for a place: it
crawls there, swims when the place is up in the water, and jets when it must
hurry. `reach(k, place)` sends one arm out to hold on to something. `arm(k)`
gives turn, start and thickness of each joint; -Y is where the suckers are.

| Measured | There | Here |
| --- | --- | --- |
| Crawls | 0.62 body lengths a second | within 15 % |
| Arms on the ground | 3, give or take 1, no rhythm | 2 to 4 on average |
| Front pair on the ground | less than the others | less than 0.8 of the others |
| A reach of 30 cm, the bend at its fastest | 5 to 50 cm/s, late in the reach | 50 cm/s, at 0.7 of the time |
| The arm grows in a reach | 0.57, give or take 0.41 | as far as it must, up to 0.98 |
| Swims, jets | 1.27, 1.73 body lengths a second | within 15 % |
| A stroke, and how long the arms close | 1.32 s, 0.44 s | the same |
| Squid tentacles | out in 20 to 40 ms at about 2 m/s | 30 ms, `strike` |

Where the foot is along an arm, how the loose end curls, and that a bigger one
is slower by the root of its size are guesses.

Sources: Levy and others 2015, Katija and others 2025, Huffard 2006 (crawling,
swimming, jetting), Gutfreund and others 1996 and 1998, Hanassy and others 2015
(reaching), Kazakidi and others 2015 (swimming), Kier and Van Leeuwen 1997 (squid).

**On a body.** `foreplay_fauna::octopus::GIANT` grows a giant Pacific octopus;
`body.moves(at, yaw, own)` gives its `arms::Octopus`, `step` moves that on, and
`body.now(&live)` gives every joint, breathing included. It breathes 10 times a
minute (measured: 8 to 12 at rest), in within 0.30 of a breath (measured: less
than a third), and a jet empties its sack through the siphon. It sits with its
middle 0.26 of an arm over the ground (from photographs) and crawls at 0.20 (a
guess). Neighbouring arms bow out of each other's way, so the web between them
never pinches. Look: `portrait OUT.png octopus-crawl | octopus-swim |
octopus-jet`, `STEPS` says how long it has been on its way.

## Fins and jets (`animal::jets`)

`Squid` is told a way to go in m/s: `go(dt, way, face, hurry)`. Slowly it goes
either end first and turns its arms to what it looks at; fast it goes tail first,
fins wrapped about the mantle; `hurry` jets away. `strike()` opens the arms and
shoots the two tentacles. `rates()` says how fast one of its length can be, and
all goes by the length of the mantle, as squids are measured.

| Measured | There | Here |
| --- | --- | --- |
| Tilt of the mantle, arms and siphon (7 to 9 cm) | 23.3, 46.5 and 56.9 degrees at rest, less with speed | the same |
| Tail first only, above | 9.0 to 15.3 cm/s | by its length |
| Jets | 1.6 to 2.2 a second at 7 to 9 cm, breathes 0.33 at 80 cm | within 8 % |
| Faster after a jet than before the next | some half as fast again | 1.4 to 2.8 times |
| Keeps up, jets away (12 cm) | 0.4 m/s, 1.4 m/s | the same |
| The mantle in a hard jet | from 32 to 19 mm, 30 at rest | the same shares |
| Turns (7 cm) | 55 to 81 degrees a second | the same |
| Tentacles | out in 20 to 40 ms | 30 ms at 15 cm |

Guesses: how the arms drift when it waits, how they open before a strike, that a
strike is slower by the root of the size, and everything about an animal of more
than a metre, so all of the Kraken.

Sources: Bartol and others 2001 and 2022, O'Dor 1988, Gilly and others 2012,
Flaspohler and others 2019 (all in `jets.rs`), Kier and Van Leeuwen 1997.

**On a body.** `squid::Hold::of(&live)` is how `Squid::posture` holds it. Look:
`portrait OUT.png marketsquid-hover | -swim | -cruise | -dash | -turn | -strike`,
also with `humboldtsquid` and `kraken`; `STEPS` counts tenths of a jet.

## Two feet (`animal::steps`)

Strides and how long a foot stands follow one rule for all birds from quail to
ostrich (Bishop and others 2018), by weight and height of the hips.

| | Measured | Here |
| --- | --- | --- |
| King penguin at 0.39 m/s, strides a second | 1.27 | within 0.08 |
| King penguin, rocks from side to side | 7° to 9° | 8.5° |
| Ostrich, most strides a second at up to 11 m/s | 1.95 | 2.2 |
| Emperor, king: beats a second under water, m/s | 1.47 at 2.2, 1.55 at 2.1 | the same |

Guesses: that emperor and African penguins walk like the king, and that a foot
stays behind no further than 1.35 hip heights.

## Going on with faces, lids and jaws

* Look at lids with a skin of 0.0032 to 0.0045 m. A coarser one opens false holes.
* Lids move by how far apart they stand at that very spot, or the corners fold in. One bone for a turn
  of 60 degrees cuts through the ball: use a second one that goes half the way. Nothing else may take
  weight away from the lids.
* `Walker` drops the plan's flesh, so measure flesh in `Walker::new`.
* A bone lifted off the ground by its exact slope snaps when it hangs steeply. Blend its slope with how
  far the animal is down (`laid` in `gait/curls.rs`).
* Whoever changes a head runs `--test animals -- lids_meet the_skeleton_lies`. GitHub doesn't run them.
* Foxes, coyotes and dogs have no jaw that opens: under the painted lips the chin is too thin and set
  back for teeth. The unfinished try is the branch `claude/unfinished-fox-coyote-jaws`. Go on once
  their heads are built round a skull.
* To measure movement in a video: crate `foreplay-rushes`, [RUSHES.md](../RUSHES.md).

## Nothing shakes

`nobody_shakes` in `foreplay-swell` steps the whole reef and fails when an
animal goes to and fro from picture to picture, at 60 or 24 a second. Two
things did that. Far animals were stepped every second or fourth time, so they
stopped and went: thin out what they decide, never how they move. And rocks
pushed them out at once: ease the push.

A game that steps its animals more seldom than it draws them has to draw them
between their last two steps, or they stand and hop: `Between` in
`foreplay-swell/src/between.rs`. Ease a turn, a nose or a brake in two stages:
one stage starts at full speed, and at the end of a tail that is a jerk. A sign,
an integer or "the nearest one" must never reach a bone directly. The tests
`nobody_jerks` hold every bone of every animal in the surf game to that.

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
| `ANGLERFISH` | humpback anglerfish | rows a while on its breast fins, drifts a while with them held out |
| `HALIBUT` | California halibut | lies on its side, so its tail beats up and down |
| `SUNFISH` | ocean sunfish | back and belly fins go to one side together |

### The halibut and the anglerfish

`Way::lies` rolls a kind to its left all its life: a quarter turn is a flatfish.
Its wave then goes up and down in the world, it turns about the world's upright
and climbs with the bend it swims with. A game asks nothing else of it.
`Oars::drifts` gives a rower its spells of rowing and of drifting.

`Way::soft` is for a body of loose flesh, now the anglerfish's. `Beat::flesh`
says how far its jaw is let down, how full its throat is, how far its gill
covers stand out, how its flesh swings after a roll, how its fins bend and where
its lure points. In Fauna these are ten more bones (`swim::soft`), only for a
mouth that opens like a trap (`Dress::trap`); every other fish keeps its eight.

| What | Measured | Ours |
| --- | --- | --- |
| Plaice of 22 cm, beats at 25 and 54 cm/s | 3.5 and 4.7 Hz | 3.5 and 4.7 Hz |
| Plaice above the ground, swing of the tail | 0.11 to 0.12 lengths | 0.115 |
| Plaice, one wave, nose up | 0.74 lengths, 4° | 0.74, 4° |
| Bastard halibut of 54 to 64 cm in the sea, gliding | 27 to 34 cm/s | 30 cm/s, its easy pace |
| Anglerfish, one roll from side to side as it rows | 0.95 s | 0.93 s |
| Anglerfish, speed | 0.24 lengths/s | 0.24 |
| Anglerfish, a spell of rowing and of drifting | 26 and 11 s | 26 and 10 s |
| Anglerfish, from breath to breath | 8 to 13 s, mean 9.6 | the same |
| Anglerfish, tail while it drifts | curled; once the body in an L | to either side, up to 72° |
| Anglerfish, mouth at its widest | 47° past shut, from a photograph | 47° |

Plaice: Webb 2002, [doi](https://doi.org/10.1242/jeb.205.14.2125). Bastard
halibut: Takagi and others 2010. Anglerfish: the roll is a relative's of the same
genus, the spells a dreamer's, the breath a male's of a third family, all from
[doi](https://doi.org/10.1016/j.dsr.2026.104779); the speed is a dreamer's, Luck
and Pietsch 2008, [doi](https://doi.org/10.1643/CE-07-075).

Guesses: how far the front of a flatfish swings, that it glides between kicks on
the level (it was seen to glide as it sinks), and its sprint; how far the
anglerfish rolls and sweeps its fins and tail, how far a breath opens its mouth
and swells its throat and gills, how often it gapes, how loose its flesh is, what
it does with its lure, and all of its haste. Not there
yet: a flatfish that walks on its fin rays or lies buried in sand, a fin hem with
a wave of its own, an anglerfish on its back.

A rower holds its tail still up to a speed of its own (`Oars::most`), then lays
its fins on and swims. A small fish beats faster than a large one of its kind,
as was measured on trout, and gets off the mark faster (`Way::quick`).

Guesses: the change of gait of the bass, how far the sunfish swings, all of the
balloonfish's tail, how stiff a marlin is, that tangs fly like wrasses, the
sardine's glide. The sunfish's fins have no bones of their own, so its rump
carries them. A kind that is not on the list gets its way from its `Stroke`.

## Artists' clips as teachers

Clips we own were measured with `rehearse FOLDER --swimmers` and `--animals`
(`docs/REHEARSAL.md`) before anything was taken from them. Nearly all of them
are timed for a game, not after an animal: whales, dolphins and sharks of one
pack all beat at 0.30 Hz and swing their tails 0.4 to 0.8 lengths, against 0.2
in nature; seven kinds of land animal walk at one second a stride, whatever
their size. So rates, swings and stances come from papers, never from a clip.
A clip may teach what no paper has: a pose, a manner, getting up and lying
down. Measure it first.

## Moving a kind over

1. Find how it moves, measured, and write a `Way` with its sources. Mark guesses.
2. In its `swimmer()`: `.by(&water::REEF_SHARK, metres, &JOINTS)`.
3. Test it against the measured numbers, as `water/tests.rs` does.
4. Look at a strip of frames, from the side for whales, from above for fish.
5. Show that the others still move as before: the same steps, the same joints.
