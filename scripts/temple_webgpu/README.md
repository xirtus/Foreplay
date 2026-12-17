# Coastal Temple in a WebGPU browser

The player and capture runner use the same compute pipeline. Both load a local capture directory exported by Foreplay. Python 3.10+ and a WebGPU-enabled Chromium browser suffice. No Python or Node packages are needed.

Export the scene from the repository root. This example exports a 640 × 360 game. Omitting the size selects the 256 × 144 benchmark viewport.

```sh
cargo run --locked --release -p foreplay-verifier --example temple -- export CAPTURE 640x360
```

## Interactive player

From the repository root, replace `CAPTURE` with the native export directory.

```sh
python3 scripts/temple_webgpu/run.py CAPTURE --serve
```

For a portable copy, use `python3 scripts/temple_webgpu/run.py CAPTURE --html island.html` and open the file directly in Chromium. The HTML embeds the compressed scene, route, kernels, and player code. Its file size is separate from the GPU workgroup storage budget.

The interactive player selects the full profile on a capable adapter. Append `?profile=16` to the HTML file URL to exercise the two-pass path on the same GPU. The same `?profile=16` suffix works on the printed loopback URL. The browser verification capture independently requests each device budget.

To check the 640 × 360 standalone export on a 32 KiB-capable hardware adapter, run `node scripts/temple_webgpu/test_live.cjs island.html` with a local Playwright installation. The optional `CHROME_BIN` variable selects an executable. The smoke test runs the default and forced split modes, rejects fallback adapters, and checks the canvas, movement, pause, replay, orbit, sound toggle and narrow-screen pointer controls. It launches a muted test browser and does not measure audible playback.

For the server option, open the printed loopback URL in your browser. The server stops with Ctrl+C. It serves only the player and the listed capture inputs. It does not modify the export in this mode.

- **Walk** starts at the pier. Hold **W, A, S, D** or the touch arrows to move north, west, south or east. When two directions are held, the most recent takes priority.
- **Replay** follows the recorded route. **R** restarts the replay. Drag **Path** to scrub and pause. Press a movement key or choose Walk to resume the manual position.
- **Space** pauses or resumes. **← →** and the **Orbit** slider rotate the camera.
- **Sound off** enables low-volume stereo surf and wood or stone footfalls. The player starts silent. The browser synthesizes these sounds from bank 5 resonator coefficients. The verifier separately checks the shader's mono output.

With `walk.bin`, the player uses the exported collision boxes and stride at 120 fixed ticks per second. It blocks unsupported steps and walls. Replay interpolates the captured camera, character, drive, and impact values. Older captures without collision data support replay only. Browser frame time includes GPU readback and display.

To compare all eight gameplay state fields at every tick against the Rust fixture, run the following on an export containing `walk.expected`. This optional test uses Node with no installed packages.

```sh
node scripts/temple_webgpu/test_player.mjs CAPTURE
```

## Verification capture

```sh
python3 scripts/temple_webgpu/run.py CAPTURE --require-32
```

The runner uses a temporary headless browser profile. Pass `--browser /path/to/chromium` or set `CHROME_BIN` to select a binary. The default search includes Playwright's macOS Chromium cache, Chrome and Brave under Applications, and Chromium binaries on PATH.

A separate 16 KiB WebGPU device runs the geometry and shading passes. If the adapter permits 32 KiB, a second device runs the full kernel. Omit `--require-32` to allow a baseline-only adapter. If both reference files are present, another 16 KiB device renders the higher-precision material and lighting variant. The 16 KiB path uses a transient 48-byte hit record per pixel outside workgroup storage.

Inputs are little-endian. The runner requires `manifest.json` with `width`, `height`, `frameCount`, `workgroups` and `scratchBytes`, a 32,768-byte `banks.bin`, 32-byte frame records in `frames.bin`, and `geometry.wgsl`, `shade.wgsl` and `full.wgsl`. Optional reference files are `reference.wgsl` and `reference.bin`.

The exported `tileSize` is 16. Each 16 × 16 workgroup stages its banks once and processes one pixel per lane. Older 64-lane exports process the same tile in four quadrants. The host rounds each dispatch dimension up to whole tiles. Captures predating `tileSize` keep their original 8 × 8 pixel grid and kernels. Re-export for new timings.

For a combined Metal, Vulkan and WebGPU sweep, build the release example with `--features vulkan-portability` and run `python3 scripts/verify_temple.py NEW_DIRECTORY --size 640x360`. Choose a fresh directory per run. Use `256x144` for the standard sweep and `257x145` to exercise both partial edges. Compare medians at matching resolutions on the same device and timing source. All profiles use identical tile coverage and Hermitian wave pairing. The full-precision reference measures the effect of packing the same scene. CEI counts scene and transient allocations, not measured memory traffic. Record the speedup over older captures separately.

Each dispatch uses the exported `temple` entry point. Every frame is copied from GPU storage into a mapped readback buffer. The runner writes the following to the export directory.

- `webgpu16.rgba`, `webgpu32.rgba`, `webgpuRef.rgba` contain consecutive RGBA8 frames in row-major order.
- Matching `.f32` files contain 256 mono samples per frame at 48 kHz.
- `webgpu.json` records executed profiles, device limits, browser and adapter identifiers, and input/output SHA-256 hashes. Only use files listed in the current successful report. Reuse of the directory can leave files from earlier profiles.

A compilation error, device validation failure, missing readback, nonfinite audio sample or timeout fails the command. Check `adapter.isFallbackAdapter` when reporting hardware results. The native comparison tool evaluates fidelity against independently captured frames.

The capture command invalidates any previous verification. It compares the first frame against both a warm-up and a final repeat, byte for byte including audio. A successful run sets `repeatIdentical` in `webgpu.json`. The reported median submit-to-map duration uses the browser clock and includes readback. Browser GPU timestamps are unavailable in this report. Run the native verification command again after collecting all three backends.

Run input validation tests without a GPU using `python3 -B scripts/temple_webgpu/test_run.py`.

When the export includes `probe.bin`, each compressed profile substitutes one scene bank at a time on the GPU. The report records changed four-byte pixels and PCM samples under `measurements[profile].bankProbes`. Banks 0–4 must change the image, and bank 5 must change the audio. These extra dispatches are excluded from timings. The final byte comparison checks that restoring the banks restores the original image and audio. The player does not load or embed probe data.

When `walk.wgsl`, `walk.bin`, and `walk.expected` are present, the verifier also runs the independent 1,000-tick locomotion and collision trace. It dispatches `walk_main` once on a separate 16 KiB device, writes `webgpu.walk`, then compares every one of the 32,000 bytes with the expected trace. Only a match sets `verifiedWalkTicks` to 1,000. This check covers the movement subsystem. It does not simulate the entire game. The interactive player includes the collision data in `walk.bin`. It excludes the walk shader, expected values, reference buffers and bank probes.
