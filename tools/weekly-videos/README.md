# Weekly videos

Cuts films about the engine from its own footage. A script lists the shots in beats of the song, so every cut
lands on the music.

| File | What it does |
| --- | --- |
| `forge` | Rust. Brick titles that a wrecking ball takes down (rapier3d), cuts where one shot flies apart into the next, curved walls of moving pictures. Its own small ray tracer, so it needs no graphics card. |
| `episode.py` | The editor: shots, slow moves over stills, captions, crash sounds made from formulas, final mix. |
| `wipe.py` | Before and after, with a line that crosses the picture. |
| `fonts` | Lato and Geist Mono, SIL Open Font License. |

Needs Rust, Python 3 with numpy and Pillow, and ffmpeg with libass.

```sh
(cd forge && cargo build --release)
forge/target/release/forge title --font fonts/lato-900.ttf --top "TWO" --main WORDS -o title.mp4
forge/target/release/forge morph a.mp4@2 b.mp4@0 --secs 1 --way swirl -o cut.mp4
forge/target/release/forge wall --rows 5 --secs 10 a.png b.mp4@3 c.jpg -o wall.mp4
python3 episode.py example.json --library FOOTAGE --draft
```

A full-size title takes about ten seconds a frame on four cores. Finished parts are kept in `work/` and made
again only when their line in the script changes.
