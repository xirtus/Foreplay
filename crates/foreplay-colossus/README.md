# foreplay-colossus

Giants for city-sized scenes, made by code: no scans, no clips, no textures.

| Part | What it does |
| --- | --- |
| `flesh`, `mesh` | A body as bones, muscles and bellies that melt into each other, sculpted to triangles that follow up to four joints. |
| `Undertow` | A deep-sea animal, about 200 m from snout to tail, shoulders 36 m up. `Undertow::grow(0.35)` shows folds and scutes (776,000 triangles, 4 s on four cores). |
| `Walk` | A walk for its size, from how elephants move: speed about a third of √(g × hip height), feet that stay where they land. `footfalls` tells when and where the ground takes a blow; `Mood` opens the jaw and turns the head. |
| `Yard` (feature `yard`) | 318 shipping containers in stacks, real sizes and weights, pushed by the giant's limbs. About 0.2 ms a step on one core. |
| `Live` (feature `live`) | Draws giant, yard, wet quay and sea: sun shadows, mirrored puddles, haze, film curve; dust under the feet, fire breath and burning containers from `foreplay-flame`. Needs only WebGPU's default limits. |

```sh
cargo run --release -p foreplay-colossus --example colossus -- --view undertow --out giant.png
cargo run --release -p foreplay-colossus --features live --example live -- 24 live.png 1280x720
BREATH=5 cargo run --release -p foreplay-colossus --features live --example live -- 23 fire.png 1280x720 head
scripts/colossus_page.sh OUT      # the browser page
```

Chrome reads shaders more strictly than wgpu's own compiler, so open the page in Chrome after every
shader change.

Not there yet: spray, containers that dent, ground that breaks under the feet.
