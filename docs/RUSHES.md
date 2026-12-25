# Rushes: from a video of an animal to its measured motion

You film a bird or a dolphin. Rushes turns the film into the joints of one beat, says how sure each number is,
and writes them the way Instinct reads them. You click a few points in a few pictures; it does the rest.

## The window

```
cargo run --release -p foreplay-rushes --features app -- pelican.mp4
```

It needs `ffmpeg` (`brew install ffmpeg`). The first time it fetches its point tracker, 210 MB.

1. Choose the stretch: go to where the beating begins, press **here** at *From*, then the same at *to*.
   Take at least one and a half beats, better three. The camera should see the animal the whole time.
2. Click the points in the list, one after the other. Skip with Space what does not show. **Left and right are the
   bird's own**, so on a bird that comes at you its left wing is on the right.
3. Press Enter to go to the next picture that helps most, and click again. About seven pictures for each beat are
   enough; bill, eye and tail once a beat.
4. Press **Follow**. It takes about a second a picture. Hollow rings are what it followed, as wide as the error.
   Where one is off, click the right place and press Follow again: it only looks again at what it has not seen.
5. **Open the report**: your film with the lines on it, each joint over the beat with its error, what was held to be
   so without being measured, what the film does not say, and which pictures to mark next.

Marks are saved beside the film as `NAME.rushes.json`, the report in the folder `NAME.rushes`. Nothing leaves the
computer. **Films, marks and reports of other people's clips are for study: never put them in a repository.** The numbers may go in.

## Without a window

```
rushes look FILM sheet.png             # small pictures of all of it, and where shots change
rushes frame FILM 120 f.png 400 200 900   # picture 120, enlarged, with a grid in film pixels to read marks from
rushes run marks.json OUT              # everything; a second run with the same marks takes seconds
```

A marks file: `kind` is `bird` or `swimmer`, pictures count from 0, places are pixels of the film. `slower` is how
many times slower than life the film plays; leave it out when nobody knows.

```json
{ "film": "pelican.mp4", "animal": "brown pelican", "kind": "bird", "from": 184, "to": 330,
  "marks": { "184": { "bill": [324, 190], "eye": [345, 143], "left shoulder": [381, 155] } } }
```

Points of a bird: bill, eye, left and right shoulder, wrist and tip, tail. Points of a swimmer: snout, eye, chest, back,
stock (the thin part), tail. These help and may be left out: loin (halfway from back fin to stock), fin tip, fin foot, belly
(across the body from the fin foot). Mark the middle of the body as the outline shows it, not a spot on its side.
**How to film.** A bird best from its front corner or its back corner, about 45° off, three beats or more, all of both wings
in the picture, from far away with zoom, not from close by. Straight at the camera or straight from the side is the worst: then nobody can
see how far the wings are turned, and the errors get wide. Film a dolphin or whale from the side, a fish or shark from above, or the beat does not show.

`OUT` gets `report.html` (one file, film included), `seen.mp4`, `motion.json` and, for a bird, `film.rs`: a
`foreplay_motion::animal::air::Film` with everything but the span, which a film does not show.

## How it works, and what it takes for granted

* **Following.** Between two marks each point is followed from both sides by a neural point tracker
  (BootsTAPIR, by Google DeepMind, Apache 2.0, code and weights), written anew in Rust (`tapir.rs`). It gives the same
  places as the original to a thousandth of a pixel (median).
* **The error is measured on your film.** A point that arrives at the next mark a few pixels off is put right, and
  keeps those pixels as its error on the way. Nothing is assumed about how good the tracker is.
* **Depth from one camera.** Both wings do nearly the same, and they show from two sides: a second view for free. Bones
  keep their length. The whole stretch is solved at once, and every joint gets its error from the errors of the points.
* **What else could be true.** The bird is turned on purpose by 10, 20 and 30° and solved again. Where that meets the points as
  well, the difference goes into the errors, and the report says so.
* **Taken for granted:** both wings beat alike, the line from wrist to wingtip does not change its length, the camera is far away.
  A camera on the bird breaks the last one. The report shows by how much the points miss the worked-out body; more than about 3% of
  the span says that something taken for granted is not true.
* **A swimmer at a slant.** One that comes closer and turns while it kicks is put back into a true side view: the pieces between
  the points keep their length while the body bends, so pieces that point along and pieces that point across tell how large it
  is and how far it is turned away. Where the film does not say that clearly, a straight view is taken, and the doubt goes into the errors.
  Each piece's angle over the beat is reported beside the swings: an angle does not care how the camera moves up and down.
* **Not to be had this way:** the elbow (feathers cover it), the twist of the hand, metres, and beats a second when the
  film was slowed down.

Tests: a made-up bird seen at a slant, with noise, a shoulder that never shows and a wingtip that gets lost, comes back within 2° (root
mean square) in every joint, and nine of ten values lie within twice their stated error. A made-up swimmer gives back its
wave, also when it comes closer and turns from 52° away to a side view meanwhile (every angle within 2.5°).
