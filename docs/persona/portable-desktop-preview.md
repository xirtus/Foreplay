# Persona Studio portable desktop preview

Linux and Windows previews use the native Foreplay Editor binary under the Persona Studio name. The archive contains the MHR character, its license and attribution, and a checksum manifest. Extract the whole archive and launch `Persona-Studio` on Linux or `Persona-Studio.exe` on Windows. The launcher opens the Persona workspace and starts the local MCP and OSC bridge. It finds its starter next to the executable under `Resources/PersonaStarter`, regardless of the current directory.

The Linux `.tar.gz` and Windows `.zip` layouts accept x86_64 and aarch64 builds. Build the executable for the intended desktop and graphics environment before packaging. The existing [macOS bundle and disk image](release-evidence.md) have their own packaging path.

## Build and verify

Use Python 3.11 or later for packaging. For the starter paths, use the original `MHR Full Body Starter.glb` and `LICENSE-MHR.txt` from the [MHR starter cook](mhr-native-starter.md). The packager checks both files against the pinned MHR-only preview asset from the local build. The archive includes no cast library or workstation path. [Upstream MHR v1.2.2](https://github.com/facebookresearch/MHR/releases/tag/v1.2.2)

On the target Linux workstation, build the engine using the desktop prerequisites from the [Linux release workflow](../../.github/workflows/release.yml). Change `--arch` and the archive name for aarch64.

```sh
cargo build --release -p foreplay-editor --bin foreplay-editor
python3 scripts/package-persona-portable.py build target/release/foreplay-editor \
    Persona-Studio-linux-x86_64.tar.gz --arch x86_64 \
    --starter "$starter" --starter-license "$starter_license"
python3 scripts/package-persona-portable.py verify Persona-Studio-linux-x86_64.tar.gz --edit-installed
```

On the target Windows workstation, use the Windows Rust toolchain and run the equivalents below in PowerShell. Change `--arch` and the archive name for aarch64.

```powershell
cargo build --release --locked -p foreplay-editor -p foreplay-player --bin foreplay-editor --bin foreplay-player
py -3 scripts/package-persona-portable.py build target/release/foreplay-editor.exe `
    Persona-Studio-windows-x86_64.zip --arch x86_64 `
    --starter $starter --starter-license $starter_license
py -3 scripts/package-persona-portable.py verify Persona-Studio-windows-x86_64.zip `
    --roundtrip-installed --player target/release/foreplay-player.exe
py -3 scripts/package-persona-portable.py verify Persona-Studio-windows-x86_64.zip `
    --take-installed --player target/release/foreplay-player.exe
```

The default `verify` command checks archive layout, paths, architecture, checksums and license in a relocated copy without starting the application. `--boot-installed` also launches that copy without flags or local Persona configuration and verifies the selected character over MCP. `--edit-installed` adds MCP preview and discard, then tests an OSC blink preview and reads back its MCP commit. `--roundtrip-installed` also exports the committed scene, moves it, reopens it, and checks missing-file detection and recovery on the copied GLB. Pass `--player` with a target-native Foreplay Player to run the moved project after the installed Editor exits. These runtime checks require the matching native desktop and a functioning graphics environment.

```sh
python3 scripts/package-persona-portable.py verify Persona-Studio-linux-aarch64.tar.gz \
    --roundtrip-installed --player target/debug/foreplay-player
```

`--take-installed` uses the same installed launcher to record an OSC edit into a two-channel take on the bundled starter. It moves the exported scene and checks the preserved take and source bytes. Supply a target-native Player with `--player` to test playback and rejection of a changed take. This check needs a launcher with the three control-take MCP tools.

To connect a local MCP client, pass `--persona-mcp 17471` to the packaged executable. The launcher listens on local TCP 17471 and local OSC UDP 17470 by default. A development build can start the workspace directly with `foreplay-editor --persona-studio` and an explicit `FOREPLAY_PERSONA_CHARACTER` when working outside the package.

## Acceptance status

On macOS arm64, four small target-native ELF and PE fixtures passed archive layout and relocation checks with the real MHR asset. The fixture archives establish archive structure for both archive types and both advertised architectures. The launcher’s Rust tests also passed for executable naming and relocated resource discovery.

The full Editor built from the same launcher source started on macOS from a relocated flat `Persona-Studio` folder with zero launch arguments. The bundled starter opened with one skin, one clip and 119 controls. The live check discarded a 0.5 MCP blink preview and committed a 0.25 OSC blink preview through MCP. A fresh copy of the existing macOS bundle layout passed strict local code-signature verification and exposed the same six MCP tools.

The locally packaged Debian 13 arm64 build passed `--edit-installed` and `--roundtrip-installed --player` under Xvfb with Mesa Vulkan on a loopback-only network. The moved edit retained blink 0.25 after restoring the exact missing GLB. Player loaded its one control, skin, and clip and completed three ticks.

The optimized Debian 13 x86_64 build passed the same portable round trip and an additional `--take-installed --player` run in a no-network container. On a minimal Debian X11 image, install the X11 runtime libraries alongside Mesa and Xvfb. The tested additions were `libxcursor1`, `libxi6`, `libxrandr2`, `libxinerama1`, and `libxkbcommon-x11-0`. Windows builds still need native desktop receipts. Public distribution and signing remain separate release work. [Native release evidence](release-evidence.md)
