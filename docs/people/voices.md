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
    mix.set_voice_with_effort(id, sound, mouth, t, VoiceEffort::Conversational); // IslandSoundscape, foreplay-audio
}
// every picture; `lag` is how long sound waits before the device plays it
let felt = voice.face(clock - lag);       // muscles and turn of the head
let viseme = voice.viseme(clock - lag);   // (0..=14 phoneme_id, energy) for PersonaSpeechAudioBridge
```

`VoiceEffort::{Whisper, Conversational, Shouting, Sung}` sets the near full-gain
and silent cut-off distances (`[0.5, 8.0]`, `[1.5, 45.0]`, `[3.0, 90.0]`,
`[2.5, 80.0]` m); `set_voice` defaults to `Conversational`. At most
`MAX_ACTIVE_VOICES` (`16`) active speakers render simultaneously — when full,
the farthest active voice fades out only if a closer newcomer arrives.
`SpokenLine::clip_spans_for_window(start_s, end_s, &mut out)` emits
boundary-clipped `0..=14` `VisemeSpan` entries without per-chunk allocation
for streaming speech (`20 ms` chunks).

`When::Next` waits for its turn, `When::IfQuiet` only speaks if they say nothing.
`NpcVoice` is a Bevy component.

## Not there yet

- No recordings come with the engine yet (pure-Rust speech synthesis lives on an unmerged Ursula branch awaiting listening review; zero-GPL `vox-eris` `EVXC2` sidecars also work).
- The townsfolk with quests (`rpg`) wear older models without a face that moves, so only the passers-by talk.
- `VoiceEffort` distance bounds are calibrated defaults; `NpcVoice::viseme` emits a binary `0.0`/`1.0` energy proxy rather than a live waveform RMS envelope.
