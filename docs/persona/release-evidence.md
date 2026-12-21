# Persona release evidence

The macOS preview packaging command builds a locally signed application. It can embed a starter GLB and its license with `--embed-starter --starter-license`. The latest arm64 Persona Studio preview includes the MHR starter with original fitted shorts. It can open its starter without a workstation path. The optional local cast library remains external.

Use `--studio` to open a dedicated **Persona Studio** window with the starter already placed on an empty scene. The workspace saves preferences under its own bundle identifier. The live inspector puts search, apply and discard above the controls. The character library decodes assets in the background. The MCP bridge waits for the same preparation before placing a library character.

**Frame person** brings the viewport back to the selected character. The hardware viewport preserves the canvas aspect ratio and uses up to 1,120×720 pixels when a Persona is selected. A Metal diagnostic captured the rigged Lean Athletic Woman at 1,120×700 and verified that character pixels disappear when the addition is undone.

In the shaded workspace, clicking a Persona uses the figure's rendered triangles to choose the nearest person. A regression test places two overlapping character bounds and verifies that the front figure's empty box cannot intercept a click on the visible figure. Persona Studio opens with world origin axes hidden. The View menu exposes the axes separately from its orientation gizmo.

The integration preview built on macOS arm64 and passed the clean-copy signature, embedded starter and CLI checks. On a later launch, the same packaged binary returned 17 library entries, placed the Lean Athletic Woman asset and committed gaze down at 0.25 through MCP and 0.75 through OSC. Live catalog and cold placement requests had timed out on the earlier run. The GUI automation service could inspect the Persona window and subsequently lost access to it during the undo and scene-file sequence.

## Verify a preview bundle

```sh
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Sandbox Preview.app"
```

The verifier copies the bundle to a fresh temporary directory, checks its strict code signature, runs its own MCP executable, and checks protocol negotiation and the declared tools. It verifies external starter and library paths when configured, checks the embedded starter and license when present, and exercises the bundled Polymour command. The latest macOS arm64 build passed the clean-copy check and its running editor returned a 17-entry library.

Use the following additional check with the corresponding preview running and live control enabled. It reads the library from the existing editor over loopback and leaves the scene alone.

```sh
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Sandbox Preview.app" --live-catalog
```

The live check requires the bundle's configured TCP port to be open. A successful static bundle check covers launching the packaged command-line bridge from the temporary install. A GUI acceptance run is still required. It should place two local characters, preview and undo an edit, export the scene with pinned character documents, move the export, and reopen the relocated file in the editor and Player.

Pass `--disk-image` to the packager for a read-only drag-install image. The verifier checks the disk image checksum, mounts it read-only, and copies the signed application to a clean temporary installation. `--boot-installed` starts that copy, using its packaged workspace settings and fresh local ports, and verifies the initial rigged selection. The macOS arm64 Persona Studio Workshop Preview disk image opened the embedded Starter with one skin, three animation clips and 119 controls. It used no external character paths. `--edit-installed` previewed and discarded a change through MCP, then previewed left blink through OSC and committed it through MCP. The persisted control readback was 0.25.

```sh
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Studio Workshop Preview.dmg" --boot-installed
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Studio Workshop Preview.dmg" --edit-installed
```

The native import, undo, save and reopen buttons passed pointer-driven Editor tests. The installed Workshop build also passed the clean offline edit check. A continuous interaction in the actual packaged window remains open because macOS automation lost pointer access during the run.

Use `--recover-installed` with a preview that exposes `persona_check_character_files`. It uses the packaged executable to export a one-character project, relocates that export, then launches it from the fresh installation. The verifier commits a blink, temporarily moves the exported GLB, checks that Persona reports it missing, restores the file, and verifies the same selected rig and committed value. The test operates on the temporary project copy.

```sh
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Studio Preview.dmg" --recover-installed
```

The arm64 Persona Studio Revision Preview disk image passed this recovery check. It detected the missing GLB and restored the rig, three clips, 119 controls, committed blink of 0.25 and exact source digest without restarting the app.

Use `--cast-installed` with a library containing two different rigged GLBs. The second should expose `face/gaze_down`. This check places both characters, applies face and body values, commits an OSC preview, undoes the last commit and moves the exported scene before reopening it. You can also reopen the same relocated file in a native Foreplay Player executable.

```sh
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Studio Cast Preview.app" \
    --cast-installed --player /path/to/foreplay-player
```

The arm64 Persona Studio Cast Preview passed this check with Bodybuilder Woman and Lean Athletic Woman. After undo and relocation, Lean's gaze down was 0.25 and waist was 0.125. Player reopened all three pinned people, including the embedded starter. The exported GLBs for both imported characters matched their source digests.

The arm64 Persona Studio Character Preview uses the user's original Petite 01 GLB as its local startup reference. A fresh signed install opened Petite with three skins and two body controls. The same cast verification passed again, and Player reopened all three figures with exact pins. Petite's original export contains no authored face morphs or animation clips. The preview's local reference stays outside the package.

The newer signed Persona Studio Live Preview passed a macOS pointer run with both cast additions, selection from the rendered figure, gaze adjustment, undo and portable export. The moved scene kept Bodybuilder Woman's gaze down at 0.48 and preserved all three source digests. A separate launch of the signed Editor reopened the moved scene and verified all three files. Native Player loaded the scene and ran three ticks. [Native pointer and take receipt](../trajectories/notes/2026-12-21T00-01-36Z_persona_packaged_pointer_and_recorded_take.md)

### Recorded take round trip

`--take-installed` accepts a rigged GLB with independent left and right blink controls. The verifier starts a signed install from a portable copy, opens a two-frame take, seeks to its second authored frame, and records an OSC blink edit through MCP. It moves the export and checks the recorded value, the untouched channel, and the original character and take. With `--player`, it also runs the exported project and checks that Player rejects a modified take file.

```sh
python3 -B scripts/verify-persona-preview.py "/path/to/Persona Studio Live Preview.app" \
  --take-installed "/path/to/MHR Full Body Starter.glb" \
  --player target/debug/foreplay-player
```

The same installed Editor exported the offline wizard study as a two-person scene. Both neutral and fitted figures point to one copied rigged source, with the training shorts and scalp crop attached. After relocation, Player ran 95 ticks with the same forearm clip on both figures. Revision 0 retained its neutral controls and revision 1 kept exactly the five measured face controls.

A fresh install opened the fitted revision and committed `face/mhr_head_01` at 0.25. Undo restored the published 0.5182319. Player reopened the moved undo export and ran 95 ticks with all five face controls, one skin and the original clip. The copied GLB retained the exact source digest and its embedded training shorts and scalp crop.

The rebuilt native Player also opened a moved MC Tina scene with two skins and two source clips. It refused to launch while the pinned MessyWavy binding was missing and while the curve file contained a same-size byte change. Restoring the original files let it launch again. These checks cover groom portability and file integrity. Persona Studio supplies the strand preview.

## Integration Wave macOS preview

The refreshed arm64 disk image embeds the clothed MHR starter and its license. It includes the local Polymour CLI and reads the two verified cast entries from their existing library directory. Its fresh mounted copy passed strict signature verification and exposed all 13 Persona MCP tools. The recovery run discarded an MCP blink preview at 0.5, committed an OSC preview at 0.25, and recovered the exported GLB with the same SHA-256 and committed value after relocation. The cast run placed Bodybuilder Woman and Lean Athletic Woman, undid the last gaze edit, and reopened the moved scene with gaze down 0.25 and waist 0.125 preserved. Native Player loaded all three rigs with their original clips. [Local signed disk image](</Users/xmacbookm5/Projects/persona/preview/Persona Studio Integration Wave/Persona Studio Integration Wave Preview.dmg>) · [Recovery receipt](</Users/xmacbookm5/Projects/persona/preview/Persona Studio Integration Wave/Verification-recovery.json>) · [Cast receipt](</Users/xmacbookm5/Projects/persona/preview/Persona Studio Integration Wave/Verification-cast.json>)

## Linux arm64 preview

The Debian 13 arm64 archive booted from a fresh relocated install under Xvfb and Mesa Vulkan llvmpipe in a loopback-only namespace. The bundled starter reported one skin, one clip and 119 controls. The packaged MCP endpoint returned ten tools, discarded a 0.5 blink preview and read back a 0.25 blink applied through OSC. The installed Editor exported the edit, reopened it from a moved directory and detected a missing GLB before accepting the restored file. The native Player loader read back blink at 0.25 and the Linux Player ran the relocated scene. The archive digest is `ea5d10d966303b2a61605fbd8444474fdff5d14ba3d28a5efd52b39a93202847`.

## Linux x86_64 preview

The optimized Debian 13 x86_64 Editor and Player built on native x86_64 hardware. The packaged Editor ran under Xvfb and Mesa in a no-network Podman container. A fresh installed copy exposed 13 MCP tools, discarded a 0.5 blink preview, committed an OSC preview at 0.25, and reopened its moved project after detecting and recovering a missing GLB. Player reopened the relocated revision with the same source digest, one skin and one clip.

A second installed run recorded an OSC edit into a two-channel take, reopened the moved project and preserved the original take. Native Player ran five ticks and rejected a modified take file. The archive SHA-256 is `95ca893ab642ee4069da601928ed2f6ad4a32f6b7d0d3e02e9b39180ec7c5fd3`. Both executables reference glibc symbols through `GLIBC_2.39`. The test container installed the X11 cursor and input runtime libraries alongside Xvfb and Mesa. Hardware Vulkan and public distribution are separate checks.

## Platform verification

| Target | Verified workflow | Remaining release evidence |
| --- | --- | --- |
| macOS arm64 | Local signed bundle and disk image. Fresh install, MCP and OSC edits, undo, moved scene, missing-file recovery, and native Player load. | Continuous packaged-window pointer workflow, an installer from the distribution channel, and production-profile performance. |
| Debian 13 arm64 | Native Editor and Player in a VZ guest with Xvfb and Mesa Vulkan. Clean portable startup, offline edit, export, relocation, file recovery, and Player playback. | A production-profile package and captures on a hardware Vulkan device. |
| Debian 13 x86_64 | Optimized native package. Fresh offline launch, MCP and OSC, moved project, missing GLB recovery, recorded take and Player playback with tamper detection. | Hardware Vulkan performance and distribution-channel install. |
| Windows x86_64 and arm64 | Archive layout, executable header checks, and relocation using format fixtures. | Native desktop packages and the installed Editor and Player round trip. |
| SexOS Silk | The physical target responded through Tether. A native Silk viewport probe on an offline release guest drew all 39,550 triangles of the clothed MHR fixture. Keyboard height editing moved 17,861 vertices, reset matched the neutral viewport pixel-for-pixel, and profile and close input passed. | Full Studio viewport, a scoped XIPC control bridge, Editor and Player reopening, and physical installation. |

## Open release gates

| Surface | Evidence and remaining work |
| --- | --- |
| macOS distribution | The local arm64 preview has a bundled starter, strict code-signing and startup verification, and a live catalog check. The install, publish and save/reopen flows still need one continuous GUI receipt, migration coverage and a verified distribution channel. |
| Other platforms | Debian arm64 and x86_64 passed native offline install, editing, relocation and Player reopening. Windows still needs an installed round-trip receipt. The configured `x17r1` endpoint timed out during the release check. The native SexOS probe verified the shaded MHR fixture, edits and views on a no-network QEMU guest running the December 20 release. The physical host still needs an installation, and a scoped XIPC adapter is required for local agent control. [Portable desktop previews](portable-desktop-preview.md) · [SexOS window and input verification](sexos-native-probe.md) |
| Houdini | The local test runs a mocked Houdini parameter sampler and real loopback OSC capture. An installed Houdini session is needed for the host approval gate and the same take should reopen in Persona. |
| Unreal | The macOS UE 5.9 host and Blender are installed. Finish source-vs-import pose, shading and attachment captures for Tina and a second official source. The availability of the host does not attest to renderer parity. |
| Providers | Offline wizard and local HTTP receipt flows passed for Meshy, Tripo and Nano Banana. Live qualification requires target credentials and an approved job that declares the file and expected cost for each provider. |
