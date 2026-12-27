# People who talk and sing

Somebody in a game says a line: you hear it from where they stand, and their
mouth, eyes, brows and head go with it. Sound and face get the same time from the
game, so they can't drift apart.

## A line

Two files in one folder:

| File | What it is |
|---|---|
| `hello.wav` or `hello.ogg` | the recording |
| `hello.csv` | when each sound begins and ends, `sound,start_s,end_s`, with ARPAbet names |

Call the list `hello.sung.csv` when the line is sung. [Ursula](https://github.com/xirtus/ursula) writes both files:

```sh
ursula sing FLOW.bin VOCODER.bin laura "show me the way" "62,64,65,67" way.wav --sounds way.sung.csv
```

Any other voice will do, as long as you have the times. The engine doesn't link
Ursula: it is GPL, and these crates are MPL.

## On the island

```sh
FP_VOICES=my-lines cargo run --release        # E beside a passer-by: they stop, turn to you and say the next line
```

For films, `FP_SAY=3,way` has walker 3 say that line as soon as they have a body,
and `FP_WATCH_LIFE=3,0.8,20,1.55` watches their face. With `FP_SAY=any,way` whoever is about says it (`any,way,1.5`: not before 1.5 s),
and `FP_WATCH_LIFE=talking,0.8,20,1.55` watches whoever is talking.

## In your own game

```rust
let line = SpokenLine::read(&csv, Delivery::Said, person_seed)?;
voice.say(Utterance { line: line.into(), sound: recording }, When::Now, clock);

// every tick
voice.step(clock);
if let Some((sound, t)) = voice.sound(clock) {
    mix.set_voice(id, sound, mouth, t);   // IslandSoundscape, foreplay-audio
}
// every picture; `lag` is how long sound waits before the device plays it
let felt = voice.face(clock - lag);       // muscles and turn of the head
```

`When::Next` waits for its turn, `When::IfQuiet` only speaks if they say nothing.
`NpcVoice` is a Bevy component.

## Not there yet

- No recordings come with the engine. Ursula sings; it can't talk yet.
- The townsfolk with quests (`rpg`) wear older models without a face that moves, so
  only the passers-by talk.
- How far a voice carries (as recorded up to 1.5 m, gone at 45 m) is a guess.
