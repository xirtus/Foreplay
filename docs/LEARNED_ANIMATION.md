# Instinct, our procedural animation system

Its home is [xirtus/instinct](https://github.com/xirtus/instinct); until the code moves there it is
the crate `foreplay-motion`, plugin `learned-motion`. It has two halves:

* **Body Language**: how a body moves and shows its state, within what its joints find easy. Today:
  gait, stance, breathing at rest, fighting, swimming, stumbling and the sense of strain
  (`own`, `combat`, `swim`, `runout`, `comfort`). Planned: tiredness, fear and mood in every move.
* **Muscle Memory**: what it has learned from many moves. Today: how spine, shoulders, elbows and
  knees go with hands, feet and head (`instinct`, trained by [Rehearsal](REHEARSAL.md)). Planned:
  how muscles flex with the work, and timing.


Goal: characters that walk, turn, start, stop and react like people, learned
from the motion we have, running live in Foreplay on every body Genny makes.

## Historical baseline before Rehearsal

* `foreplay-core`: two-bone and FABRIK IK, a `PoseSearchDatabase`, the Bollo
  inertializer, phase-synced blend spaces, stride / orientation warping,
  slope foot planting, a Fourier crowd gait, an LQR balance controller.
  The showcase hero (`play/hero/motion.rs`) uses the inertializer, phase sync
  and foot planting on baked clips, and `foreplay-player` uses the
  procedural clip crafter. Nothing calls the pose search.
* `foreplay-people::Motion`: hand-tuned idle / walk / run curves on Genny's
  skeleton. No turns, starts or stops; the game slides and rotates the body.
* Rehearsal now trains pose completion from external clips. See [Rehearsal](REHEARSAL.md) for measurement, training and holdout rules.

## What others do (December 2026)

| Who | What | Limits |
|---|---|---|
| Unreal 5.7 | Motion Matching (Pose Search) + Choosers, Game Animation Sample (500+ clips, plus a new set of 400 in 5.7), Mover, foot placement rig node | Search over a hand-captured database; quality = size of the capture; Epic's clips are Unreal-only |
| Houdini 21 | KineFX, APEX rigs, Autorig Builder, motion mixer, animation catalog, muscles | Offline rigging and editing; its feature page lists no motion matching or learned locomotion |
| Research | Learned Motion Matching (Ubisoft 2020), DeepPhase phase manifolds (2022), physics tracking (DeepMimic, AMP/ASE, PHC, MaskedMimic), text-to-motion diffusion (NVIDIA Kimodo 2026) | Each solves one part; most datasets are research-only |

We found no single product that has all of these: motion chosen from data, a
small learned model, physical weight, any body shape and an open licence.
That combination is the aim.

## Design (stages)

1. **Motion matching on our own database** (done, crate `foreplay-motion`).
   Every frame of every clip becomes a feature row (feet, hips velocity, the
   next second of path and heading), plus mirrored copies. The game's wish
   becomes a predicted path through critically damped springs. Every 0.1 s
   the matcher jumps to the frame that best fits path and feet; jumps are
   hidden by inertialization (offsets that decay, no cross-fade), planted
   feet are pinned by two-bone IK. The game can
   gate clips by gait, so a walk is never served by a slow jog.
   This stage picks and blends examples; it has no neural network yet.
2. **Learned and compact**: train small networks (decompressor, stepper,
   projector, as in Learned Motion Matching) plus a phase manifold so poses
   between clips are invented rather than copied; a few hundred KB per
   character, CPU only. Trainer written in Rust.
3. **Any body** (first part done): drive Genny's skeleton, then correct per body
   (leg length, hip width, mass from Genny's tissue) with IK and stride
   warping, so a tall heavy person and a small light one move differently
   from the same model.
4. **Weight and reaction**: the active ragdoll (`KoopmanLqrBalance`) tracks the
   kinematic pose, so slopes, pushes, carrying and stumbles come from physics.
5. **Style and our own data**: style vectors (tired, confident, cautious,
   sexy, old), learned from data we may train on, plus motion that our own
   tools generate. Train on what our Rust produces.

## Data rules

* Never commit third-party motion files to a repo. Examples take a folder
  path; pack files stay on the owner's machine.
* Train only on data whose licence allows it: our own motion, packs bought
  for any engine whose licence does not forbid AI use, open data such as
  100STYLE (CC BY 4.0) and CMU (free for any use). Unreal-only content
  (Epic's samples) is study material: measure it, never train on it.

## Try it

```
cargo run --release -p foreplay-motion --example clip_study -- BVH_DIR > study.tsv
cargo run --release -p foreplay-motion --example walk_turn_stop -- BVH_DIR OUT_DIR
cargo run --release -p foreplay-motion --example walk_turn_stop -- own OUT_DIR
```

`clip_study` prints speed, cadence, stride, contact share, the source's own
foot skate, hip bob and sway, turn rate and arm swing for each clip.
`walk_turn_stop` runs the same wish script through the looping-clip baseline
and the matcher, writes side-by-side frames and `metrics.json`.

## Stage 1: what the numbers mean, and what is missing

`skate` is the horizontal slide of a foot the source clip marks as planted,
`pop` the 99th percentile change of joint speed, `lag` the distance between
the body and where the game's springs put it. The baseline has zero lag by
construction: the game drags the body, which is why its feet slide.

The baseline is a looping-clip controller built on the same clips and
skeleton. It stands in for how `foreplay-people` moves today; it is not that
code.

### Grown clips (`grow.rs`)

Recorded sets rarely hold every start and turn, and a matcher can only pick
what is there. `Gait::grow` makes them from one steady gait: it plans a new
path, sets footprints where that path needs them, moves each foot from print
to print with the recorded swing, leans the body into the turn, lets the head
lead, and joins body and feet with leg IK. A short run is first looped from
its best stride. One walk and one run give 66 clips (starts in nine
directions, turns up to 180 degrees on either foot, bends, stops, slow and
fast), 132 with mirrors. Grown clips belong to the clip they grew from: same
licence, never committed.

Grown starts, stops and turns carry a small extra cost in the search
(`Database::prefer_steady`): the first second of a stop looks just like a
steady walk, and without the cost a long walk keeps slipping into one.

### Our own motion (`own.rs`)

`own::database(&Style)` needs no motion files: a stand, a walk and a run
written as footsteps (heel strike, flat, roll over the ball, swing), hips
riding over them, spine, arms and head answering, then grown into starts,
stops and turns. `Style` sets pace, bounce, hip sway, arm swing, lean and more;
default, relaxed, confident and tired are ready made. A library builds in
under 0.1 s and is shared by any number of people. The numbers are hand-set,
not fitted to anyone's clips, so this motion is free to ship.

Side steps and backing up (`own::strafe`, clips named `*strafe*`) come every
45 degrees at walking and running speeds, with starts and stops of their own
(`own::strafe_burst`). The chest keeps the heading while the hips turn half
way towards the travel, so knees and feet never point more than 45 degrees off
it; backward steps land toe first. `Matcher::follow` uses them when the body
goes some other way than it faces without turning towards it, and only then
searches them, so people who just walk pay nothing extra.

Turning on the spot (`own::turn`, clips `spin_*`) is stepping round, at rates
from 1.2 to 5.5 rad/s, chest ahead of the hips. `Matcher::follow` looks a little
ahead along the turn, so a quick look round is caught up with in about a third
of a second and a slow one takes small steps.

### In a game

```rust
let library = MotionLibrary::own(&Style::confident()); // once, on a worker
let mut mover = Mover::new(&library, &person, pos, yaw).unwrap();
// every frame, after the game moved the person:
mover.follow(pos, yaw, velocity, dt);
let skin = person.pose(&mover.pose(ground_height))?;
```

The island's passers-by (`foreplay-showcase`, plugin `persona-people`) use it.

The player does too (plugin `learned-motion`, `Hero::use_learned_motion`):
`play/hero/learned.rs` puts the motion on the 30-joint hero rig for standing,
turning on the spot, walking, running and sprinting in any direction; climbing,
swimming, boards and weapons keep their own poses on top or instead. Feet follow slopes and
steps.

Jumps (`play/hero/jump.rs`) push off the foot that stood last, carry the other
knee, and reach for the ground when it is about 0.3 s away; standing jumps use
both feet and the arms. Running on starts with the foot that came down. The
knees give by how hard the landing was, over feet that stay where they are.

Imported bodies take the pose through their usual retarget; `Grounding` then
puts the ball of each foot where the motion has it (`GroundIn::feet`), since
other leg proportions alone make planted feet slide (27 cm/s on the Meshy hero,
5 with it).

With plugin `persona-people` the player is a Genny person
(`play/hero/person.rs`, `Hero::use_person`, who it is: `people::PLAYER`). The
hero rig is built to the person's height, legs, arms and shoulders and keeps
doing every move, on foot or not; `BodyDriver::copy` hands its pose over
without a floor, so it holds on slopes, in the water and in the air. The balls
of the feet land where the rig's do, and so do the wrists while the hands hold
something. Eyes, brows, lashes and hair (`play/people.rs`) ride on the skull.

When a planted foot can no longer reach its print (a hard turn, a stop from a
sprint), it takes a quick step to the new one instead of dragging. Between two
frames of the 30 Hz motion the ball of the foot is put on the line between
them (blending joint angles alone leaves it a few millimetres off, a flutter
at 60 Hz), and legs ease into full reach instead of snapping straight.

### Any body (`body.rs`)

`BodyDriver` puts the pose on another skeleton each frame. `GENNY` maps it to
`foreplay-anatomy`, so every `foreplay-people` person can be driven: joint
turns are copied from T-pose to T-pose, vertebrae share the bend, ankles go
exactly to the motion's pinned feet, and soles stay on the floor. A trailing
foot that stands too far back comes up on its ball before the hips drop. Scale the
database by `leg_ratio` first, so strides fit the person. Genny people's toes
now bend at the ball of the foot, so heels can lift.

### Fighting (`combat.rs`)

No clips. `combat::Move::new(blow, arms, target, left_leads, feet)` writes one move for the
enemy who is there and the feet as they stand: jab, cross, hook, uppercut, overhand, knee,
front, round and side kick, cuts at any angle, thrusts, blocks, slips, ducks, dodges and being
hit from any side. `Move::at` gives the pose at any moment, `Move::place` how far the body has
gone, `Move::beat` ties it to a game's wind-up, active and recovery frames.

- The blow is tried and corrected until the fist, foot or edge lands on the target.
- Power runs from the hips to the chest to the hand; feet step or turn on the ball, and stand
  otherwise. The body travels as far as its feet carry it, instead of being pushed.
- A sword is aimed, then the arm is solved for it: edge along the cut, second hand on the grip
  of a great sword, wrist and forearm inside their range.

In the showcase `play/combat/fight.rs` picks the blow and the target and keeps time with the
melee rules (hit-stop included); `play/hero/fight.rs` puts it on the hero. All 8 `Arms` variants
are wired end to end: `Fists`, `Blade`, `Great`, `Dual` (paired 0.75 m blades with off-hand
cross-slashes, twin thrusts and crossed-blade guard), `Staff` (quarterstaff with spaced 0.22 m two-hand grip), `Spear` (1.00 m tip reach, wide 0.22 m
two-hand grip and deep lunging thrusts),
`Dagger` (0.30 m close-quarters blade with snappy arcs), and `Hatchet` (0.50 m head-heavy axe with
high wind-ups and heavy chops). `Blow::Hurt` scales recoil, spine/head whip, guard-break flail,
hip drop and stagger step across three impact height zones (head snap, gut fold, low-leg buckle)
and `power` (`0..1`).

Weapons also chain: `Move::after(&last, t, blow, target, turn, feet)` starts the next cut from
where the last one left body, blade(s) and feet, so nothing goes back to the guard in between.
`Blow::Spin` goes once round on the front foot and `Blow::Leap` comes down on someone further away.
In the showcase the light chain flows, the second heavy blow is the spin, and two-handed weapons'
first heavy one is the leap when the target is far. Stills:
`--example instinct_shots -- OUT cuts|sword|dual|staff|spear|dagger|hatchet|hurt 2000 near`.
How they compare with recorded weapon work: `--swings`, see [REHEARSAL.md](REHEARSAL.md).

| checked over 1,206 variants and 336 pairs of cuts | |
|---|---|
| lands within | 15 cm at worst, most cuts 2 cm, punches 7 cm |
| standing foot slides | under 3 cm/s |
| hand or foot peak speed | punches from 9 m/s, round kick from 12, blades from 15 |

Enemies are Persona people with the same moves (`play/combat/people.rs`). Limbs are planned over
the whole move inside what joints allow (`limbs.rs`), so hips and shoulders never spin round.

Missing: throws, ground fighting and shields.

### Holding things (`foreplay_people::grip`)

`Hands::take` puts any handle in one or both hands. The hand is measured from the drawn skin, the
handle is laid on the palm, and every finger joint and the thumb bend until the skin touches. A
tool only lists its handles (`Handle::stick`, `facing`, `sliding`) and where it is (`Place::InHand`
follows the hand, `Place::At` pulls the hands to it). Checked on three people for handles 22 to
60 mm thick: fingers within 1 mm. In the showcase the sword, great sword, rifle and pistol use it.

Where an arm is too short for its grip, the shoulder comes along (`BodyDriver::stretch`), by 20
degrees of the collarbone at the most; that limit is a guess.

### Two people together (`duo.rs`, `foreplay_people::together`)

Wave, handshake, hug, hold hands, talk and argue, without clips. `Partner::new`
measures a person's shoulders, arms, palms and the skin of trunk and head;
`Duo::new(kind, builds, seed)` fits the move to the two; `Duo::at(seconds, ..)`
gives both bodies and `Partner::pose` puts them on the people. Hands go to a
place on the other's skin, not to a joint angle, so any two people fit. Either
can leave early (`Duo::leave`), and `join_hands` joins the hands of two who
walk.

Fitting a hug takes 0.04 to 0.2 s: make it on a worker thread as two people
walk up to each other. The rest is quick. On real people the palms lie on the
other's back or hand to within about 2 cm (3 cm at worst in our test). Still
missing: chests and clothes do not give way, and nobody's face changes yet.

```
cargo run --release -p foreplay-showcase --example together_stills -- OUT_DIR hug Dorian Alma 1.4
```

### Using things (`using.rs`, `knacks.rs`, `foreplay_people::using`)

A thing carries a `Knack`: where to stand, and beat by beat where hips, feet, palms, lips and eyes
go. These are places on the thing, never joint angles, so one knack fits every body and a new thing
is a page of numbers, not an animation. `knacks` has a drinking fountain, a bar with stools and a
glass, a smoke break (adults only: who may is for the game to say), a café table with any number of
chairs, a bench, and two who stand and talk by turns (`chat`, with moving lips).

`Using::new(knack, able, seed)` works out, for this body, the easiest way to do every beat: how far
the back and the knees bow until the lips are at the water, how far to lean in for the glass, which
way round it the hand goes, where the elbow is, and how far a hand goes round an edge. It takes a
few milliseconds. Arms hang free while they do it: a pose costs more the closer an upper arm
comes to the ribs than people hold it, most of all while drinking (Tomita et al. 2023,
doi 10.7717/peerj.16571), so elbows go out and shoulders stay down. A hand tilts on
a glass as real ones do, which lets the elbow hang below the shoulder. The test `arms_are_at_ease`
checks every beat of every knack on small and tall people; `One::splay` and `One::shrug` measure it. `at(seconds, ..)` gives the body, the fingers, what is held, where the items are
and a `Cue` (water runs, a swallow, smoke) for faces, sound, effects and needs. `stay` says for how
long, `leave` ends it after the round they are in, `hurry` at once: the glass goes down, then they
get up. `Knack::enter` is where they stand before and after, beside a stool and not in it.

On real people use `foreplay_people::User`: lips, palms and the place between two fingers are
measured from their own skin, and the fingers close round the glass.

```
cargo run --release -p foreplay-motion --example using_study -- OUT.ppm bar 6 4,8.8 -60 zoom 1.2
cargo run --release -p foreplay-showcase --example using_stills -- OUT.ppm bar Leander 8.8
cargo test -p foreplay-motion --lib worst -- --ignored --nocapture   # what is still strained
```

The first draws quick stills for whoever writes a knack, the second photographs one of the cast. It
sews clothes from the closet and lets them move all the way through what they do; hair hangs with
`HairFall`, however the head is held.

**In the game** (`foreplay-showcase`, `play/stands.rs`): a bar with stools, a drinking fountain and an
ashtray stand round the town plaza. Passers-by get thirsty, tired and lonely; Eris sends them to what
helps when they are near enough, one to a spot, nobody under 21 to the bar or the ashtray, and they
walk on afterwards. The player uses the same things: **E** walks up and begins, moving or E again
stops. A new thing is a knack, a model in `play/things.rs` and one `put(..)` line in
`Stands::in_town`. The picture tools photograph the same models. To look: `suprasurfer_island --play
--spawn bar` (or `fountain`, `smoke`, `court`). The people of the hill town have homes, jobs and
friends too, and come out to the cafés and the benches (`play/lives.rs`, see the Eris README).

### Basketball (`ball.rs`, `hoops.rs`, `foreplay_people::playing`)

`ball::Ball` is a real ball: it bounces as high as the rules ask, spins, rolls, and comes off the
board and the ring of a `Hoop`. `hoops::Hooper` plays with it, without clips. Say what is wanted
(`Want::Dribble(hand)`, `Shoot`, `Hold`, `Get`) and step it with the ball; it pushes the ball down so
that it comes back to where the hand will be, takes it in both hands, rises and shoots on the arc
that goes in, as well as `skill` allows, and picks up a ball that rolled away. Legs may come from
`Mover`: the hands and the ball go with the hips as they really move, and the ball keeps clear of
trunk, thighs, head and forearms.

On real people use `foreplay_people::playing::Player`: their own palms are on the ball and each
finger bends until it lies on it. `Practice` is somebody alone on a court, for tests and for
passers-by: spot after spot, a few dribbles, a shot, the rebound.

**In the game** (`foreplay-showcase`, `play/court.rs`): a basket and one ball stand in town where half
a court fits. Passers-by who feel like playing are sent there by Eris, one at a time, and shoot hoops
for about a minute (`Baller` with `Practice`). The player presses **E** beside the ball: walking
dribbles, standing holds it, **fire** turns to the ring and shoots, E lets the ball go. To look:
`suprasurfer_island --play --spawn court`.

```
cargo test --release -p foreplay-people --lib playing -- --nocapture
cargo run --release -p foreplay-showcase --example hoops_stills -- OUT.ppm Zuri 4.2 400 500 12
```

### Making music (`music/`, `foreplay_people::Musician`)

`music::Musician` plays the piano, a classical guitar or the drums from notes, and nothing but notes:
a `Score` comes from a MIDI file (`Score::from_midi`), or from code (`tunes` has three, and a waltz for all
three players). Every note is
given to a finger, string and fret, or stick before the piece starts, by looking for the easiest way
through all of it, as somebody who practises does. Then the hands go where that asks at that very
moment, so what is seen is what is heard. The same `Score` goes to whatever makes the sound
(`Score::to_midi`), and `Score::clock` is the `beat::Beat` that dancers follow.

* **Piano**: fingering from what spans are comfortable, thumbs under, held keys, both pedals. Black
  keys stand up, and white ones are narrow between them.
* **Guitar**: string, fret and finger for every note, barre chords, the thumb behind the neck; the
  other hand plucks with thumb and three fingers.
* **Drums**: which stick strikes what, bounces and backswings as high as the next stroke is loud, feet
  on hat and kick, a hat that opens, cymbals that tip.

The arm is asked how it can really turn the hand, and the wrist is moved until the fingertips are
there all the same. Tests hold the tips to 6 mm on piano and drums and 12 mm on the guitar, for
players of 1.58 to 1.88 m, and speeds to what arms do. `Musician::at(t)` answers for any moment, in any
order.

`foreplay_people::Musician::hears` checks the *skin*: which keys a hand really pushes down, which string
is stopped behind which fret, whether anything damps a string that should ring, and how far the
plucking finger is from its string. Its test plays whole pieces and allows no missed note on the piano
and next to no wrong one on the guitar. `music_stills` with `--heard` prints the same for anybody.
Being near the note with the fingertip bone is not enough: a fingertip is as wide as two strings, and
leans on the next one.

On real people use `foreplay_people::Musician`: it measures their own joints and fingertips. `face`
goes with the music. The instruments are in `foreplay-showcase` (`play/instruments.rs`): keys, pedals,
strings, sticks and cymbals move as `Played` says.

**In the game** (`foreplay-showcase`, `play/band.rs`): piano, guitar and drums play `tunes::plaza_waltz`
on the town plaza, with a free floor in front of them. The `Trio` is the one source: the hands follow
its notes, the recordings in `assets/band` were made from the same notes (`IslandSoundscape::set_band`
plays each from its own instrument), and its beat goes to the dancers through `Stands::music`. To look:
`suprasurfer_island --play --spawn band`. Film-quality instruments become light enough for a game with
`play/jointed.rs`, which keeps what moves.

```
cargo test --release -p foreplay-motion --lib music -- --nocapture
cargo test --release -p foreplay-people --lib musician -- --nocapture
cargo run --release -p foreplay-showcase --example music_stills -- OUT.rgb Signe piano 5.6 1 640 480 12 112 0.92 0.52 0.35 2.0 -0.05 0.32
ffmpeg -f rawvideo -pix_fmt rgb24 -s 640x480 -i OUT.rgb OUT.png
```

### Soccer (`soccer.rs`, `strides.rs`)

`strides::Legs` plans footsteps: every step has a place and a moment before the foot leaves the
ground, so a foot can be asked to pass through a ball on its way (`Act`) and still come down where
the next step needs it. `soccer::Footballer` runs on them. Say what is wanted (`Want::Run`,
`Dribble`, `Take`, `Pass`, `Shoot`) and step it with the ball (`Ball::of(Make::SOCCER, ..)`) and the
goals. The ball is only ever moved by the foot that meets it, the ground, the posts and the net;
inside, instep, outside and toe are chosen by which is easiest. `Kickabout` is a few friends with one
ball and a goal or two.

The hard shot and the pass follow real players: six shots and one pass from CMU's motion capture
(subjects 10 and 11, free for any use), as the way of the ankle from the hips (`SHOT`, `PASS`). The
foot leaves the ground a third of a second before the ball and never stops on the way, the hips
stay open, the body leans back, and the shoulders stay behind when the leg goes through. The test
`a_shot_goes_like_a_real_one` measures all of that on ours and compares it with the real ones.

### Hacky sack (`footbag.rs`)

`footbag::Hacker` sees where the bag will come down and which kick reaches it there: inside, outside,
toes or knee. It can stall it on the toes, pick it up and toss it in. `Circle` keeps one bag going
among friends, better the better they are, and somebody picks it up when it falls.

### Ice skating and hockey (`ice.rs`, `hockey.rs`)

A blade glides only along itself; feet leave the ice to be set down elsewhere, or scrape sideways in a
stop. Strides, crossovers in curves and hockey stops follow from the velocity that is wished for.
`hockey::Skater` plays on them with a stick in both hands: `Want::Skate`, `Take`, `Carry` (taps the
puck to and fro), `Pass`, `Shoot` and `Slap`. The puck (`Make::PUCK`) slides, and moves only when
blade, boards, posts or net touch it. `Shinny` is a small game on a pond (`Rink`).

On real people use `foreplay_people::playing::Athlete` for all three: `pose` follows the body,
`pose_on_ice` also closes the fingers round the stick (`Stick::frame` and `Edge::frame` say where the
stick and the steel under the boots are). Boots are `closet::SKATES`; the models of balls, sticks,
steel, goals and ice are in `foreplay-showcase`, `play/sports.rs`.

The stride is measured from film of a real player at 7 to 8 m/s: a stride of about a second, hips
only 0.6 leg lengths over the ankles, knees at about 90 degrees, a push 0.6 to the side and 0.55
behind, and the boot folded up level on its way home. Without the puck a racer holds the stick in
one hand and pumps the other arm. `a_race_goes_like_a_real_one` and `who_races_pumps_an_arm` keep it
there. How deep they sit at slower speeds is a guess between that and standing.

**A goalie** (`goalie::Goalie`) stands in the net, turns and slides with the puck, drops into the
butterfly and gets up again, and holds what lands in the catching glove. The puck only stops where a
`Gear` is: two pads, glove, blocker, stick and body are blocks at the places where one sees them.
How deep, how wide and how fast the drop is comes from goalies measured on the ice (Sports 2022,
10:96), and so does how often shots from 10 m are stopped. Guesses that are left: how fast hands and
feet can go, 0.18 s to react, and how much the puck bounces off each piece.

**Two teams** are a `hockey::Match`: skaters with places to play from, passes, body contact, pucks
taken away, a goalie each, a score and a face-off after a goal. `Match::join` and `led` let somebody
with keys play along. Where they stand and when they pass is our own choice, not measured.
`play/hockey_kit.rs` in the showcase has what they wear: our Harbour Foxes and Fernbank Herons with
helmets, gloves, pads and mask; the jersey, pants and socks are sewn (`closet::HOCKEY_WEAR`, with
`number=17` for the back).

**Roller skates** are the same system on other `Runners`: `Skater::on(Runners::Inline)` for roller
hockey, and `ice::Glider` for whoever skates without a stick, on `Blades`, `Inline` or `Quads`.
Wheels do not scrape sideways, so they stop with one foot dragging behind the other (a T-stop).
Speed, width and stopping distance are held to those of about 700 skaters filmed on trails (Pernia,
Florida Department of Transportation). `play/sports.rs::under` is what goes under the boot.

Shots and hard turns are held to captured players: `a_wrist_shot_goes_like_a_real_one` compares the
slant of the stick after the puck left, `a_hard_turn_leans_like_a_real_one` the lean. Towards the
stick the trunk goes along, away from it the legs do the leaning.

```rust
use foreplay_motion::{ball::{Ball, Make}, duo::Build, hockey::{Icing, Skater, Want}};
let mut me = Skater::new(Build::plain(1.8), Vec3::ZERO, 0.0, 0.9, 1);
let mut puck = Ball::of(Make::PUCK, Vec3::new(0.0, Make::PUCK_HIGH, 2.0));
let mut now = Icing::default();
let want = if me.has() { Want::Shoot(Vec3::new(0.5, 0.8, 12.0)) } else { Want::Take };
me.step(1.0 / 60.0, want, &mut puck, true, &[], &mut now); // now.body, now.stick, now.edges
```

```
cargo test --release -p foreplay-motion --lib hockey -- --nocapture   # also soccer, footbag, ice
cargo run --release -p foreplay-motion --example play_sheet -- shinny 10 > frames.txt
cargo run --release -p foreplay-showcase --example sports_stills -- OUT.ppm wrist 2.4 400 500 12
```

**In the game** (`foreplay-showcase`, `play/pitch.rs`; only Fernbank Island has the places): friends
play soccer and roller hockey, and two teams of three with a goalie each play ice hockey, on the
meadow by the skate park (`grounds.rs` levels the land, `rink.rs` is the ice with its boards);
hacky sack is on the harbour. They play by themselves for whoever is near.
The player presses **E** beside them to join and again to stop: walking runs or skates with the ball,
**fire** passes to whom one looks at, or shoots when one looks at a goal, **aim** and fire is a slap
shot, and aim alone catches the footbag on the toes. On the ice the player wears the kit of the Harbour Foxes, number 10. Play is
reckoned in a flat field of its own (`grounds::Field`) that lies on the ground; `Kickabout::join`,
`Circle::join`, `Shinny::join` and `Match::join` with `led` are all that another game needs. To look:
`suprasurfer_island --play --spawn soccer` (or `hacky`, `hockey`, `roller`).

### Dancing (`beat.rs`, `dance.rs`)

`dance::Dance` lets two people dance together to music, without clips: `Style::Waltz`, `VienneseWaltz`,
`Foxtrot`, `Quickstep`, `Tango`, `Rumba`, `ChaCha`, `Jive` and `Salsa`. What a dance is, is a small table of
figures (`figures.rs`): on which beat which foot goes where, how far the couple turns, when they rise
and sink, how they hold each other. Everything else follows from the two bodies: how close they
stand, how high the hand on the back lies, which way every elbow goes.

```rust
let music = Beat::new(87.0, 3);                       // beats a minute, beats in a bar
let mut dance = Dance::new(Style::Waltz, builds, Floor::room(9.0, 7.0), music, 7);
dance.at(seconds_into_the_music, &mut now);           // a `Together`, as for two people talking
dance.leave(t);                                       // a bow at the end of the figure, and they part
```

`beat::Beat` is the clock: which beat of which bar a moment is, and when a beat comes. Every step
lands on its count of it, so give it the tempo of the piece that plays (`Beat::starting` when the
first beat comes later). Anything else that follows music uses the same clock.

They go round the room against the clock and turn off before the walls. Steps are planned a few
beats ahead: a foot looks for a place clear of the partner's feet, and swings round a standing leg
instead of through it. Tests hold them to it: feet land within 8 mm of their count and stay there,
hands stay where they hold, no joint past its range, nobody inside the other, no jumps, for couples
of many heights and builds.

Salsa was measured on a real couple: subjects 60 and 61 of the
[Carnegie Mellon motion capture database](http://mocap.cs.cmu.edu), which may be used for anything.
Its steps, turns, distances, the tilt of his and her hips and the bend of the free knee are medians
over 15 takes (about 320 half bars), and a test keeps the dance to them. The files say 120 frames a
second, but these takes only fit salsa music at 60. The data itself is not in this repository. The
other dances follow the dance books, not measurements.

On real people use `foreplay_people::Partner`, one for each. Not there yet: feet and shins still
brush for a moment now and then (up to 1 part in 20 of the time for feet, 1 in 10 for shins), and in
the snapped steps of the tango a knee can get ahead of a sewn trouser leg.

```
cargo test --release -p foreplay-motion --lib dance
cargo run --release -p foreplay-motion --example dance_study -- OUT.ppm tango 3 4 8,8.5,9 30
cargo run --release -p foreplay-showcase --example dance_stills -- OUT.ppm waltz Cyrus Signe 8
```

### Joints that never break (`joints.rs`)

Whatever asks for a pose (a clip, a foot lock, a slope, a skateboard), `BodyDriver` keeps the
ankles and toes of every person it drives inside human limits, as its last step. The limits
are soft: free over the everyday range, then stiffer up to 46° up, 52° down, 33° to the side
and 38° round. Past them the foot tips about its ball: the heel comes up, the toes stay flat
and the foot does not slide. Knees fold no further than flesh lets them.

`joints::limit(joint, left, turn)` gives the same for any pose: rotation in, rotation out, for
neck, shoulder, elbow, wrist, hip, knee, ankle and toes. `BodyDriver::ankles` and
`Mover::ankles` say how far the ankles are bent, and `Ankle::is_human` checks it in tests.

Arms and legs run through the same limits before feet and held hands are placed
(`joints::hold_arm`, `hold_leg`): the further a joint is pushed the wrong way, the less it
follows, and a hand turned too far takes its forearm along.

Skin follows with dual quaternions (`foreplay_anatomy::skinning`), so a high kick or a bent elbow
no longer folds the way plain blending does.

Worst ankle bend over 14 s of standing, walking, turning, running, sprinting and stopping, on
eight people and styles (`cargo test -p foreplay-people --test people -- --nocapture`):

| | up | down | sideways | round | planted slide |
|---|---|---|---|---|---|
| before | 86° | 78° | 105° | 108° | 2.1 to 3.2 cm/s |
| with the limits | 45° | 50° | 33° | 38° | 2.2 to 3.3 cm/s |

### A body with a sense of pain (`comfort.rs`)

Every joint has a `Rule`: where it rests, how far it goes at ease, how far it goes at all, how
stiff it is, and how a neighbour opens it up (an arm raised to the side turns further). Inside its
ease a joint costs nothing. Past it, the cost climbs faster the further it goes, so a limb is held
back softly and never hits a wall.

`Body::reach` shares one reach over a whole chain. When a hand is pulled behind the back, the
collarbone, chest and hips turn a little each until no joint hurts more than it must; a high kick
tilts the hips and leans the chest away. An easy pose is not touched at all. The answer depends
only on the pose it is given, so nothing jumps from frame to frame.

The rules are data and `Body::new` takes any skeleton: `Body::human` is ours, a camel or a robot
arm brings its own table. `BodyDriver` uses it for every person; `Body::pain` says how strained a
joint is. To see it, the arm or leg alone on the left and the whole body on the right:
`cargo run --release -p foreplay-showcase --example comfort_pull -- OUT_DIR behind|low|kick`.

### Nobody goes as far as everybody (`supple.rs`)

A round kick turns the thigh inwards by 46 to 48 degrees while it winds up. Of men that takes one in
eight or so, of women more than half: the mean is 38 and 52 degrees. `Supple` holds what was measured
of hips and knees for men and women and for the years, and `more` says how far somebody is from the
mean of such people. `BodyDriver::set_supple` gives a body the range of its person;
`foreplay_people::mover::supple` draws it from the recipe, so the same person always has the same.
Ankles, back and arms still go equally far for all.

`Body::past(g, joint)` says how far a joint is past its end (rad), 0 for every movement of one's own.
Only an outside force gets there; what it does to the joint is for the game (Eris: strain, sprain,
dislocation, break).

### Instinct (`instinct.rs`)

A small network that is told where hips, hands, feet and head are and answers with the spine,
collar bones, elbows and knees that go with them. `Instinct::fill` does both steps: ask it, then
bring hands and feet exactly to their places. It is trained from a folder of animations by
`foreplay-rehearsal`, see [REHEARSAL.md](REHEARSAL.md).

In play, `Instinct::advise` gives our own punches, blade moves and swimming strokes half of what
it says; hands, feet and hips stay where the move planned them. Great swords do without: two
hands on one grip leave the arms no choice. No trained file ships. The game looks for one in
`assets-local/instinct.bin`, or where `FOREPLAY_INSTINCT` says, and moves as before without it.

### Running it out (`runout.rs`)

When whatever carried a person stops (a board at a curb, a jump off a cart, a shove), hand the
pose and the speed to `runout::Runout::new(&skeleton, &globals, velocity)`, call `step(dt, &ground)`
and draw `pose()`. The body turns to where it is going, puts one foot after the other under
itself, steps up over edges, brakes, and ends standing with both feet down. No clips; any
floor height function works. Skateboarders use it when the board hits something
(`skate_film still OUT 1280 pad-hit SECONDS..`).

### Real ground, and not minding it (`reflex.rs`)

A walker has two grounds: the one they believe in and the one that is there. `Reflex` stands
between the matcher and the body and walks on the first.

* Somebody who looks (`Wits::attention` near 1) sees an edge once, lifts both feet over it and puts
  each down whole on one side.
* Somebody who doesn't swings the foot as if the ground went on. If the toe then really runs into
  something, that is a trip (`Kind::Caught`), or a scuff when it was low (`Kind::Scuffed`); if there
  is nothing under the foot, a missed step (`Kind::Dropped`). No clip is played and nothing is
  rolled for in the open: the same person with the same steps misses the same kerb.
* `Runout::trip` saves them from the pose, speed and moment they are in. Caught early in the swing
  the foot is lifted over; caught late it goes down and the other one makes the long step, as people
  do (Eng, Winter and Patla 1994). The trunk tips like a pole until the legs answer a tenth of a
  second later, the arms fly up, the eyes go down to it. Then the matcher goes on in stride.
* `Wits::tired` lifts feet less and makes the save later and weaker.
* `Reflex::startle()` is there in the one frame it happens. Body, face and voice answer the same
  one: `Reflex::feels()` for the fright, `Heart::caught(s.strength, s.toward(..))` for the look back.

In a game:

```rust
let wits = Wits { attention: 0.7, tired: 0.0 };
if let Some(s) = mover.follow_on(pos, yaw, velocity, dt, wits, &|p| world.ground_below(p.into())) {
    person.caught(s.strength, s.toward(pos.into(), yaw, velocity.into(), 1.6));
}
let pose = mover.pose(0.0); // in the world already
```

The player and the passers-by of the showcase walk like this. The player minds their feet less in a
talk, looking elsewhere (the camera points another way than they run), at a run or upset, and never trips in a fight (`Animator::wits`); the
shares are guesses. It moves the body only: the avatar goes on where the player steers it, unless they
fall (next part). Ground more than 0.45 m higher right at the feet counts as a wall (`within_reach`). See it:
`cargo run --release -p foreplay-showcase --example stumble_stills -- OUT Zuri kerb -0.2 1.2 0.1 480 600 40`.

### On crutches (`crutches.rs`)

A leg that takes no weight: both crutches are set down together, the good foot swings through between
them, the other hangs with its knee bent. `Mover::on_crutches(&person, Some(Side::Left), radius)` gives
them to somebody who stands and says how long a crutch must be to fit; `None` takes them away. Walk
them by `follow_on` as always, at about `crutches::PACE` (0.6 m/s). `Mover::crutches()` says for each
side where the palm holds, how the crutch is turned, where its tip is and whether that stands on the
ground. The hands close round the grips by themselves.

* Everything that stands stays where it is. Forearm and crutch are one stiff piece from the elbow to
  the tip, so where shoulder and tip are says how far the elbow bends.
* At 0.73 m/s it comes out as measured: a round of 1.74 s, the good foot on the ground for 73 % of it,
  the crutches for 55 %. Sources and guesses are at the top of the file.
* It goes over kerbs, turns on the spot and stops on three points. Nobody trips on crutches yet, and
  stairs are taken like kerbs.

### Falling, and getting up again (`fall.rs`)

With `Reflex::may_fall` a trip can end on the ground. How often follows the study of older people tripped on
purpose (Pavol and others 2002): the faster they walk and the straighter down the caught foot goes, the likelier.
That somebody fresh has to be a good deal faster is a guess.

Hands go out after 0.12 s, elbows give as measured in released falls, knees and hands stay where they meet the
real ground, also over a kerb or on a slope, and the body is solved between them. Getting up is timed on a
recording (CMU motion capture 140_01, free for any use; the data was obtained from mocap.cs.cmu.edu, created
with funding from NSF EIA-0196217).

* A game that allows it must wait: while `Reflex::lies()` (or `Mover::lies()`) gives a place and a heading, hold
  the person there with no speed. `BodyDriver::copy` puts hands and knees where they belong; `fall::Lying` does
  that and the way there and back.
* On the island: the player (`Hero::lies`) when careless or worn out, and passers-by, who get weaker from 45 to 80 (a guess).
* See it: `stumble_stills OUT Zuri kerb 0 4.8 0.3 420 380 6 90 0.8 0.5 4.2 0 1 1.7 calm falls t-shirt`.

### Mood in the walk

`mood::Carriage` puts what somebody feels into how they carry themselves; `Reflex::mood` (or
`Mover::carries_mood`) takes the seven feelings and does it frame by frame. Calm changes nothing,
and the legs are never touched. `mood::Bearing::of(&feels).pace` is for whoever sets the walking speed.

| at full strength | walking speed | wrists travel | head forward | elbows |
|---|---|---|---|---|
| sad (measured) | 0.82 x | 0.74 x | +5.1° | |
| happy (measured) | 1.12 x | 1.27 x | -1.3° | |
| angry (guess) | 1.15 x | 1.2 x | +1.7° | +15° |
| afraid (guess) | 1 x | 0.7 x | +2.9° | +20° |

Sad and happy are from Michalak et al. 2009 (Psychosomatic Medicine 71:580): patients with
depression against others, and half the difference between a happy and a sad mood in the same people.
For anger and fear only the direction is measured (Roether et al. 2009). Their finding that the
head bobs less and the shoulders sway more in a sad walk is not built yet. In the showcase the
player follows Eris, and passers-by are in good spirits or down by how well their needs are met
(`Stands::mood`). See it: `stumble_stills OUT Zuri kerb -1 1 0.1 480 600 40 90 0.85 0.52 4.2 1 0 1.35 sad`.

### Which movement, and when

`choice::Chooser` knows which kind of movement a body is in (walk, swim, use, play, dance, fight, fall)
and when it goes over to another. What somebody wants comes from Eris or the player. What the body is
in for comes first: off their feet, afloat, in danger. The rest is manners: a figure is danced to its
end and a glass put back, up to a limit per kind (guesses, `Move::manners`). Kinds are never mixed.
It answers `Stay`, `Finish` or `Begin(kind)`; the kind's own part does the rest.

In the showcase the passers-by go by it (`play/crowd.rs`): the bar, the ball, and dancing. Set
`Stands::music` (a free floor and its radius, `beat::Beat` in game time, `dance::Style`) and two who want
company come and dance on the next bar; clear it and they finish, bow and part. The band on
the plaza sets it while it plays. The player still changes kind by the game's own modes.

### Something new (`invent.rs`, `reach.rs`)

`invent` answers two questions about a situation nobody recorded.

*What to do.* A situation is a few numbers, and every response (duck, catch, turn away) has soft
bells in that space that say how much it is called for. `Reacts` lets the responses compete for the
parts of the body they need. Those that want the same part push each other out, and what is going on
stays until something pulls 1.35 times as hard; those that do not get in each other's way go on
together. How fast a response comes up (a quarter of a second) and how much people differ in taste
(12 %) are our own choice.

*How to do it.* A `Family` holds takes of one kind of movement, each with the situation it was done
in, and makes a new one by [kriging](https://doi.org/10.1145/1073204.1073313): the nearest takes
count most, and time is mixed piece by piece so that the moment of touch stays the moment of touch.

`reach` is the first family: 60 reaches of one person who stood still, with either hand, from 0.3 to
1.7 m high (CMU motion capture, subject 144, takes 22 to 25; mocap.cs.cmu.edu, funded by NSF
EIA-0196217). Each left out and made anew from the others:

| | made against real | two real ones for places less than 5 cm apart |
|---|---|---|
| hand, before it is corrected | 1.7 cm (half), 4.8 cm (nine of ten) | |
| turn of a joint | 7.3 degrees (half) | 9.4 degrees (half of 8 pairs) |

The hand is then brought to the very place by back and arm together. Things nearer than about 0.6 m
were not recorded: there the elbow bends more than a person may do it. Nobody in the takes crouches
for a thing less than 1.47 arms' lengths from the shoulder, so neither does one who reaches so.

From one thing straight to the next (`Reach::enter`, then every picture through `Flow`), five in a
row between 0.3 and 1.6 m high: the weight stays over the feet at every moment, and chest and head
change their speed by at most 1.9 rad/s from one picture to the next (a skater doing tricks: 1.7).
`Flow` turns hips, back and neck over to the next thing no faster than the fastest of the 60.

### Going on with this

`cargo run --release -p foreplay-showcase --example reach_stills` photographs a finished person of the
cast touching one thing after another. Lessons from building `flow`, `invent` and `reach`:

* Offsets of joints are composed as rotations, never added as vectors. Added, large ones make arms jump.
* Measure the change of speed of every joint from one picture to the next, over the whole movement.
  A look at stills finds none of these faults. Head and chest: 2 rad/s at most, arms 6.
* Two poses that both stand don't blend into one that stands. The balance is kept after the blend.
* Nobody does a thing twice alike. Without some looseness (0.05) in the kriging the blend follows
  every whim of the takes, and the hand misses by 25 cm.
* Nobody in the 60 takes crouched for anything nearer than 1.47 arm lengths from the shoulder. Outside
  what was recorded the blend invents such things, so they are told by a rule.
* Both feet keep one stance over all takes, or they slide by 3 cm from plan to plan.
* A CMU take is a skeleton in a T that faces +Z with all turns zero, so its turns carry over directly.

Not in this repository, on purpose: motion bought in packs and the file `instinct.bin` that Rehearsal
trained on it. Without that file `instinct` runs on what the code knows by itself. To train a new one,
see [Rehearsal](REHEARSAL.md).

### Measured on a Genny person

Same 19 s wish script, same 28 recorded clips (with mirrors), slide measured
at the person's ankles:

| | looping clips | matcher, recorded clips | matcher + grown clips |
|---|---|---|---|
| planted-foot slide, cm/s | 33.8 | 13.9 | 5.2 |
| planted frames that slide over 1 cm | 27 % | 12 % | 5 % |
| mean lag behind the wish, cm | 0 (by construction) | 20 | 15 |

Search takes about 0.4 ms (18,132 rows, brute force) every third frame; a
tree or the learned stage 2 is needed before crowds use it.

Missing: slopes and stairs for the passers-by, motion that differs by mass and age.

## Talking (`speech.rs`)

`speech::Talk` moves lips and jaw the way filmed people do. `say` takes sounds
with their times (`spell` makes them from English text), `hear` takes a recorded
voice in any language and returns one `FaceMuscleState` per frame.

It was fitted to [AI-SPEAK](https://zenodo.org/records/20310208) (CC BY 4.0):
five people, 808 Serbian sentences, 76 minutes at 60 frames a second. Only the
weights are here (`speech.bin`, 103 kB). From sounds it is a linear model that
sees 0.3 s each way, so a sound is coloured by its neighbours. From a voice it is
a small network over the loudness in 24 bands of pitch.

Each person was left out once and predicted by a model fitted to the others
(jaw, funnel, pucker, lips closed, smile, upper lip, lower lip, stretch):

| | correlation with the film | average error |
|---|---|---|
| hand-written mouth shapes (before) | 0.38 | 0.138 |
| from sounds | 0.67 | 0.083 |
| from the voice alone | 0.57 | 0.093 |

Lips always meet on m, b and p when the sounds are given; that is a rule on top,
because an average of many mouths never quite closes. From a voice alone they
sometimes stay a little open. `spell` uses simple spelling rules, good for lips and not for a voice.

Try it: `persona_face_sweep OUT --pssp FILE --cast "Sky v3" --hear voice.wav`,
or `--say "Maybe tomorrow" --seconds 1.2`.

### The tongue

Learned from two French speakers with sensors glued to the tongue
([PB2007](https://zenodo.org/records/6390598), [BY2014](https://zenodo.org/records/154083),
CC BY-SA 4.0): how high its tip is, from lying on the jaw to touching the ridge
behind the upper teeth, and how far forward it lies. The first is
`tongue_up`, the second `tongue_out` below 0 (drawn back, as in *oo*).

| | tip height | forward |
|---|---|---|
| from sounds, sentences left out (one speaker) | 0.85 | 0.87 |
| from the voice of the other speaker | 0.62 to 0.63 | 0.45 to 0.56 |

`th` and `r` were not in the recordings and are set by hand. The back of the
tongue (*k*, *g*) is not moved.

### Feelings while talking (`feeling.rs`)

`feeling::Mood { feeling, strength, person }.colour(&talk, fps)` adds calm, happy,
sad, angry, afraid, disgusted or surprised to a talking face and says how the
head is held and moves. Measured on 1,440 clips of 24 actors against the same
actor speaking without feeling
([RAVDESS tracking](https://zenodo.org/records/3255102)). With one actor left
out, the averages of the others name that actor's feeling right in 69 of 100
cases (guessing: 14), and are 0.36 off on the tracker's scale of 0 to 5, where no
feeling is 0.45 off. That is for plain averages. What ships differs in three
ways, chosen by eye: clips that those averages take for another feeling are left
out, what the tracker mixes into a smile (lip raiser, dimple, lids) is taken out,
and strengths are scaled so that rare strong moments reach 0.85. Actors differ a lot; `person` picks one of their ways.
These are feelings as acted, which are larger than felt ones: 0.5 is the
everyday strength. Try it: add `--feel happy --strength 0.5`.

### Faces that follow what is felt (`feeling::Heart`)

`Heart::step(&feels, &talk, dt)` gives the face and the head's turn for this
moment, silent or talking. `feels` is seven numbers from 0 to 1: happy, sad, angry,
afraid, disgusted, surprised, pain. A face takes a feeling on in under half a second and
lets go of it over one or two; with several at once the strongest has most of the
face. The muscles are the ones of `Mood`; what a silent face adds (pressed lips in
anger, a dropped jaw at a start) and the timing are guesses, marked in the code.

A silent head holds still. Each feeling has a way to hold it (`HOLDS`: sadness hangs
it, fear draws back); the head goes there once, without swinging past, and stays. A
start or a blow throws it for a moment (`JOLTS`). Only talking moves it by itself.

Eris says what is felt, and nothing in it decides by the answer:

- `Cast::feels(who)`: a start when an enemy turns up or a blow lands, then anger
  or fear by nerve and wounds, fear while fleeing, relief when the enemy falls.
- `World::feels(id)`: what just happened to them (`What::stirs`), gone after an
  hour of the town's time or so, over how life has been lately. `City::seen`
  hands it out with each person near the player.

In a game: `person.feels = cast.feels(who)` on `play::people::GamePerson`, and its
`live` shows it. The showcase does so for the raiders and the player. To look at it:
`fist_fight OUT Zuri Viggo 8.6 1280` (two people with minds of their own) or
`fist_fight OUT Zuri Viggo 8.6 1280` (two people, each with a mind of their own) or
`raider_stills OUT feels 0 312 24`, then `persona_face_sweep OUT --cast Selene
--feels OUT/feels.txt --idle 0.041667`.

## Playing in the snow (`wade.rs`, `snowball.rs`)

`wade::Wader` walks somebody through snow of any depth, from a packed path to over the
knees. The snow decides: the game gives a function that says how high a boot stands with
so much weight on it (`foreplay_snow::cover::Column::under`), a foot comes down on top and
sinks until the snow holds, and the next one is pulled up out of its own hole before it goes
ahead. `Wading::treads` says where the boots are, for tracks and what they throw up.

`snowball::Thrower` is the same person with `order(Scoop | Throw(spot) | Duck | Hide | Rise |
Push | Lift | Set(spot))`
and `struck(velocity, at)`. The hands go to where the snow really is, and the ball leaves the
hand with the hand's own speed, at the moment the hand moves the way the ball must fly.

`Push` rolls the big ball in `big`. Each palm sticks to one spot of the ball and goes round with it
(`turns` and `twist` say how the ball lies and turns, `skins` how far its bumpy snow is from the
middle); before the arm runs out it lets go and reaches back while the other holds on. First they step
to where the arms reach. The ball moves only while a palm is on it, no faster than the hands keep up,
and `pushes()` says where its middle is by then. `Playing::rolls` lets the fingers lie round it
(`Athlete::pose_round`). `Lift` and `Set` pick such a ball (or, with `block`, a block) up, carry it
before the belly and put it down. `palms` lays both hands where a game wants them.

One movement grows into the next. The body goes through `flow::Flow` (`Flow::body`) before the hands are
put where they belong, and the arms after it (`Flow::arms`), so every joint keeps its speed over a join
and a hand that lets go moves on from where it is. Who is told what comes next while still bent stays
bent: `Order::Lift` while they push takes them straight from rolling the ball to lifting it, and the next
take starts where their back already is. The eyes go to the next thing before the body does. The back
comes up at 111 degrees a second at most, the fastest in the CMU takes below. The snowman test
(`the_walker_builds_a_snowman_by_hand`) holds how much a joint's turning may change from one
picture to the next: 5 radians a second for the head, 9 for the arms.

Waist, back and neck are never held quite still (`give::Give`, after `Flow::body` and before the
hands): what is above a joint is heavy, stays behind when it is pushed along and swings back. The hips
tip by about 5 degrees to each side in every stride, as in eleven CMU walks (03, 07, 35, 36, 113, 143) on
flat and uneven ground, over things and with a load, and the chest leans over the foot that stands. That
it is so in deep snow too is taken over from the uneven ground. A joint near the end
of its range gives less. How stiff the springs are is set so that the head and chest nod and tip as much as in
those walks.

With `shovel` set they take a shovel that stands in the snow before them. `Dig(depth)` cuts,
`Heave(turn)` throws to the side and `Lay(spot)` puts a load down. `Playing::shovel` says where the
blade is, how fast it goes and when the load leaves; the snow or sand does the rest
(`foreplay_lattice::kit::shovel::Shovel::held`). On firm ground the hips go lower and the back
rounds until the hands really reach the snow.

The clearing of `foreplay-snow` uses all of it: `foreplay_snow::play::folk::Cast` is how a
program hands finished people to it, and `snowfight` in `foreplay-showcase` does, with Signe,
Kenji, Imani and Mateo in sewn snow clothes (`play/snow_cast.rs`):
`cargo run --release -p foreplay-showcase --features snowfield --bin snowfight -- --fight normal`.
The igloo is built by hand too (`foreplay_snow::play::mason`): in through the doorway, each block
lifted off the floor, carried and set from inside, the keystone overhead, then out, ducking under the
lintel, for the arch before the door. The palms go to the skin of each block (`Thrower::ends`). `Set` reaches from the floor to overhead, and `stoops` makes
somebody duck as they walk. Their igloo is roomier than the one that is built through the player's own
eyes (`igloo::Size::TALL`, 1.85 m inside), where the hands are still the clearing's gloves.

| What | From where |
| --- | --- |
| Speed by depth | Pandolf, Haisman and Goldman 1976: terrain factor 1.30 + 0.082 for each cm of depth (2.5 at 15 cm, 4.1 at 35 cm) |
| Longer steps in time, more bend in hip and knee | walking in loose sand, Journal of Experimental Biology, jeb246787 |
| Shorter, flatter steps where it is slippery | Cham and Redfern 2002 |
| Trunk and head while digging, how long one cut takes, how far apart the hands are (0.40 m) and that the shaft lies across the body (blade 42 degrees to the left) | CMU motion capture, subject 79, take 4 (a spade dug without a spade) |
| Trunk, head and arms while throwing, ducking, crouching and lifting | CMU motion capture, subjects 141, 139 and 111 (mocap.cs.cmu.edu, funded by NSF EIA-0196217) |

Guessed, because nobody seems to have measured it: how the arms balance in deep snow, how high a leg is lifted before somebody rather pushes
through (0.42 m), how fast somebody turns in deep snow, how a ball is turned and squeezed between
the palms, how much the fingers add to the wrist's speed (1.15), how somebody starts who is hit, how far the palms ride up a rolled ball (0.30 to 1.20
radians, 0.60 to 2.00 on one at the shins) and how quickly one goes back (0.34 s), that somebody who
rolls a ball first heaps up one of 17 cm radius, how far somebody bends over it and how much slower
they turn then, how long setting down takes (1.35 s), how high a load is carried, and with a
shovel: how the back turns to throw to the side and how it is taken out of the snow. For the igloo:
that the next block lies ready, cut from the floor, and how low somebody ducks. For the joins: how heavy
the snow of a ball is (400 kg in a cubic metre), how high a block is, how tight a back is held for a throw or with a shovel, that who bends over gives less, and how much of the balance the hips do (`SWAYS`).

Clothes for it are "snow pants" (hems hooked to the boots) and "ski jacket". To look at it:
`cargo run --release -p foreplay-showcase --example snowplay_stills -- OUT.ppm wade 5 480 270 3`,
or `fight`, `roll`, `stack`, `build`; with 0 rays it prints what happens when.

## At the controls of a machine (`cab.rs`)

A machine says where its seat, pads, wheel and stick are (`cab::Controls`) and, moment by moment, where it is and
what it is told (`cab::Ride`); `cab::Driver` moves any body for it. The seat swings on its spring 1.3 times a second,
short people have it further ahead, the trunk stays behind what pushes it and holds against tilt, waist and neck give
(`give::Give`), and the head stays nearly level. The hands are placed on what they hold after all that, so they stay
on it over every bump (test `hands_stay_on_wheel_and_stick_and_feet_on_the_pads`, three body heights). The body comes
out in the machine's own axes: work out cloth and hair there too, or they are left behind when it drives off.
`foreplay_people::playing::Athlete::pose_at_controls` closes the fingers. First used by the snowcat of
`foreplay-snow`. Guesses: how fast trunk and hands follow, how long the looks are, and how far the wheel turns.

## Swimming

`foreplay_motion::swim` makes front crawl, breaststroke, swimming under water,
treading water and a flutter kick from paths of the hands and feet; no clips.
(On a surfboard: `Stroke::Paddle`, `surf::climb_on` out of the water onto the deck, and `surf::pop_up`
from lying to any standing pose, with the hands and feet held to the deck.)
`Swimmer::at(stroke, phase, climb, &mut moment)` gives any moment, `metres` and
`seconds` how far and how long one loop goes. Its tests hold every joint inside
the easy range of `comfort`, let no joint jump, and check that a crawler
breathes above the water. In the showcase `play/hero/swimming.rs` picks the
stroke by speed and fades between them. Look at it with
`cargo run --release -p foreplay-showcase --example swim_stills -- OUT_DIR 2.6`
(or `1.4`, `still`, `dive`).
