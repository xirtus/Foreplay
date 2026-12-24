# Coastal Trials

Run from the Foreplay workspace.

```sh
cargo run --release -p foreplay-player -- --showcase adventure
cargo run --release -p foreplay-player -- --showcase fly --replay
cargo run --release -p foreplay-player -- --verify-gameplay
```

**Play** with `adventure`, `drive`, `skate` or `fly`. Press **1–4** to start a fresh manual trial. **P** pauses or resumes, **R** restarts manually and **Esc** quits. Held movement carries through retries and game switches. If the window loses focus during manual play, press **P** to resume.

**Watch** with `--replay` or press **T** to replay from the start. Replay ignores previously held keys. Press a fresh movement or action key for that game to take over mid-run.

## 1 · Ember Garden

Move with **WASD**. **F** casts Bloom within 6.5 m for 15 mana. **Space** pulses within 2.3 m and restores 10 mana per hit. Hold **Shift** to block, or raise it just before impact to deflect. Release guard to attack.

Defeat both wisps. Press **G** beside each dropped seed, then **G** at the moonwell to reach level 2 and earn 120 XP, 32 gold and the Dawn charm.

## 2 · Windward Circuit

**W/S** accelerate or reverse, **A/D** steer, **Space** brakes and **Shift** applies the handbrake. Pass the barrier on the right. Steer left for the second gold gate, then right for the third. Stop inside the green box with all four wheels grounded.

## 3 · Tidepark

Hold **W**, tap **Space** over the mint arrows, then tap **F** halfway down the orange rail to kickflip out. **A/D** carve or balance and **S** slides. An early **Shift** grab can spoil the landing.

Bank a grind and flip, score 1,000 points and cross 50 m within 30 seconds. The replay deliberately bails after banking 1,710. Skip the grab to earn another 250.

## 4 · Sky Gates

Hold **W** for thrust and **E** to climb. **A/D** bank. Release **E** to level out. Fly through three gold rings, descending with **Q** toward the lower third ring. Release **Q** near 3 m above the strip. Land level below 3.5 m/s descent and hold **Space** to stop on the runway.

## Verification

`--verify-gameplay` compares replay and manual-controller state hashes at 120 Hz using identical inputs. It checks camera, geometry, HUD and objectives, and rejects idle play. Separate player tests complete all four trials with synthetic keyboard events at 60 frames per second. They do not measure physical keyboard latency. Add `--gallery ./trial-gallery` with a new directory name to save two GPU frames per trial and `results.json`.

## Golden and Moan

Press **M** to switch visual styles during play. Golden draws detailed coastal landscapes and Moan keeps the original low-poly art. Both use the same collision faces, checkpoints and controls. Both also support the fifth trial, **The Last Beacon**.

```sh
cargo run --release -p foreplay-player -- --showcase fly --style golden --replay
cargo run --release -p foreplay-player -- --showcase skate --style moan --replay
cargo run --release -p foreplay-player -- --verify-gameplay --style golden --gallery ./golden-views
cargo run --release -p foreplay-player -- --verify-gameplay --style moan --gallery ./moan-views
cargo run --release -p foreplay-player -- --benchmark-showcase --style golden --frames 40
cargo test --release -p foreplay-player --bin foreplay-player -- showcase_grove:: showcase_biome:: showcase_botany:: showcase_draw::foliage::
```

Choose fresh directories for captures. Compare the two `results.json` files for simulation parity. The benchmark covers the original four trials at 1280 × 720. It measures two 120 Hz ticks, frame preparation and completed GPU work after six warm-up frames per course. Screenshot readback, PNG encoding, audio and window presentation are excluded.

Golden uses [Electric Dreams placement research](../docs/ports/electric-dreams-env/biome.md) for its terrain sampler and habitat masks. The new course-specific maritime pines and firs spread along the wind with open branch silhouettes. The low-detail form drops secondary twigs. Tidepark projects plant roots onto each rock shelf. Additional herbs and windbreaks use deterministic elevation, slope and pavement exclusions. Turf normals blend across shared corners. These effects change lighting and silhouette without modifying the simulated surface.

The renderer packs static Golden triangles into spatial tiles when the trial loads. A tile encloses every vertex and the wind excursion. The camera and shadow views independently reject outside tiles and merge adjacent visible ranges. The extra foliage uses the existing material array and 20-byte vertex layout. The courses do not require any external Unreal project.
