# Persona on SexOS

The native probe opens a Silk window through the SexOS SDK and applies a height edit with Persona's production body controls. Its 12-point synthetic body uses the same measurement registry and geometry evaluator as Persona Studio. It runs without a network grant and needs no character export or project files. On the host numerical oracle, the untouched output matches the fixture exactly. A 5 cm height edit moves eight points by up to 50.000 mm.

## Build and run

Use `scripts/build-persona-sexos-probe.py` with a local SexOS SDK checkout and an unused output directory. The SDK chooses the Rust toolchain, builds its Hermit standard-library overlay, and supplies `sex-egui` 0.37. The build consumes its cached Rust dependencies offline. Add `--host` to run the numerical oracle without the Silk window.

```sh
python3 -B scripts/build-persona-sexos-probe.py "$sexos_sdk" "$scratch/native"
python3 -B scripts/build-persona-sexos-probe.py "$sexos_sdk" "$scratch/host" --host
```

The verified build produced a stripped x86-64 static PIE, SHA-256 `441a64c99f42e953edc9264ad8662a7042812542f77f73fd34a0e1ee8cf0a6ff`. Register the target ELF as `persona-probe` in a disposable guest program store and launch it with `run persona-probe`. In its window, Up applies a 5 cm edit, Down returns it to neutral, and the Close command retires the window. The probe also provides visible buttons for the edit and reset. [Probe source](../../scripts/verify-persona-sexos.rs)

The mesh check accepts the local `MHR Full Body Starter - Studio Shorts.glb`. The build copies its neutral positions, normals, triangle indices, and material colors into a compact read-only viewport resource. This mode draws the real starter and shorts in the Silk probe without using the desktop GPU stack. Right Arrow switches between front and profile. The host numerical oracle found 24,033 vertices and 39,550 triangles. The same +5 cm edit moved 17,861 vertices by up to 50.000 mm. [Starter and attribution](mhr-native-starter.md)

```sh
python3 -B scripts/build-persona-sexos-probe.py "$sexos_sdk" "$scratch/mesh-native" \
  --starter "$studio_shorts_glb"
python3 -B scripts/verify-persona-sexos-guest.py "$sexos_release_source" \
  "$scratch/mesh-native/target/x86_64-sex-std/release/persona-silk-probe" \
  "$sexos_release_iso" "$scratch/mesh-guest" --mesh
```

The guest runner uses a newly created sparse NVMe image and disables the virtual network. Pass the SexOS source snapshot that built the ISO so the runner can validate the process grant and exact Silk surface against the release's app catalog.

```sh
python3 -B scripts/verify-persona-sexos-guest.py "$sexos_release_source" \
  "$scratch/native/target/x86_64-sex-std/release/persona-silk-probe" \
  "$sexos_release_iso" "$scratch/guest"
```

## Offline native window and keyboard receipt

The probe passed in QEMU 11.0.2 using the checksum-verified 2026-12-20 SexOS release ISO and app catalog from commit `d405f916ba5ef5e5ae01d099e3613363ab7dd44d`. Silk registered and focused surface 359 for task 42, and the first egui frame painted 882 triangles. A guest Up key changed the window title to `Persona +5 cm` and moved eight fixture points by up to 50.000 mm. Down restored the neutral state with zero moved points. F11 closed the window after three frames. The proof exercised the production evaluator through the native SexOS keyboard path. [Machine receipt](../../port_mounts/persona-sexos-proof/offline-guest-replay/receipt.json) · [Edited guest window](../../port_mounts/persona-sexos-proof/offline-guest-replay/edited.png)

The real-mesh run used the same release with no virtual network. The admitted x86-64 Hermit ELF drew the clothed MHR starter in a 1,264×730 Silk window. It reported 40,702 drawn triangles for the neutral viewport and UI, including all 39,550 fixture triangles. Up produced the same 17,861 moved vertices and 50.000 mm maximum as the host test and raised the composited head silhouette by eight pixels. Down returned the viewport pixels to the exact neutral image. Right Arrow switched the displayed mesh to profile, and F11 closed the window. Frame paint times were 415 ms for the maximized front, 370 ms for the edit, 232 ms for reset, and 164 ms for profile in emulation. [Front, edited and profile captures](../../port_mounts/persona-sexos-proof/offline-mhr-viewport/Studio%20Front%20Edit%20and%20Profile.png) · [Machine receipt](../../port_mounts/persona-sexos-proof/offline-mhr-viewport/receipt.json)

The source Studio Shorts GLB has SHA-256 `3eb3091ea826b854e23472f46090ce0dae3785d882cd47c2e1ba4674bf4bf63d`. An independent check matched each baked vertex attribute and triangle index to that asset. The ELF has SHA-256 `346f6f5a9883960d6e6db37c97b8db8011cc765d2fa918f6d506245031e3086e`. The local evidence folder includes the MHR license.

## Portable character cold reopen

With `--portable`, the probe uses Foreplay’s project and scene parser and SuperPersona’s production character document APIs. The offline release grants the store-launched app its own `/data/persona-probe` folder. The native verifier saves a +5 cm height change to a copied project, verifies its history, moves the folder, checks missing-GLB rejection and recovery, and closes the window. A fresh guest boot on the same NVMe image opens the moved revision and displays the character again.

```sh
python3 -B scripts/build-persona-sexos-probe.py "$sexos_sdk" "$scratch/portable-native" \
  --starter "$studio_shorts_glb" --portable
python3 -B scripts/verify-persona-sexos-guest.py "$sexos_release_source" \
  "$scratch/portable-native/target/x86_64-sex-std/release/persona-silk-probe" \
  "$sexos_release_iso" "$scratch/portable-guest" --portable
```

The reopened scene pinned revision 2 and preserved the relative `assets/Starter.glb`, the original forearm clip, and separate 0.25 document and 0.625 instance blink values. A read-only extraction found all three physical document revisions and source bytes identical to the seed and the original licensed fixture. The macOS Editor re-exported the extracted project and rendered revision 2. The Silk probe draws the saved body state and preserves the facial and animation settings for consumers of the project. [Native receipt](../../port_mounts/persona-sexos-proof/offline-portable-character/Guest%20final%20receipt.json) · [Silk cold reopen](../../port_mounts/persona-sexos-proof/offline-portable-character/Silk%20cold%20reopen.png)

## Physical host inventory

On 2026-12-21 UTC, the live Tether target responded in Full Control with its kill switch clear and no active development lease. SexDisplay, Silk and SexInput were running. The native `silk windows` command returned code zero and reported two windows. `/bin` contained Fernbank and had no Persona executable. `a11y_tree` returned `not_yet_wired`. The check inspected the target in place without uploading, replacing, updating, or restarting anything. [Tether receipt](../../port_mounts/persona-sexos-proof/tether-read-only.json)

## Studio integration boundary

Foreplay Editor uses `eframe` with egui 0.36 and GPU-backed Persona rendering. The current native SexOS SDK uses `sex-egui` 0.37 and a CPU rasterizer for the egui window. The Editor currently selects `winit` 0.30.13 through both `eframe` and `foreplay-platform`. Its target dispatch rejects the Hermit target used by SexOS. Full Studio needs a compatible window renderer and native Persona viewport, plus lifecycle, project editing, and Player reopening checks on SexOS.

The desktop command transport binds TCP and UDP to localhost using `std::net`. The SexOS standard-library adapter discards the requested bind IP and routes through its network-grant service by port, where TCP also requires a fixed port. A native offline control endpoint needs scoped XIPC and its own permission and wakeup tests. The probe starts no socket. [Desktop transport](../../crates/foreplay-platform/src/local_control.rs)
