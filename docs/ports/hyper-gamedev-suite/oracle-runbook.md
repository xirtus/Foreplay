# Windows original-runtime oracle runbook

**Status (2026-12-15):** Planned. No reference run has been captured yet.

The oracle is the unmodified `GDS_Core` project running in UE 5.8 on the
Windows x64 host (X17, RTX 3070). It produces independent evidence for
**Track H — the source-faithful Hyper port** only. Fernbank's remade assets
(Track F) are not compared here; see [the Fernbank plan](../fernbank/README.md).

## What the oracle is for

The Rust port already passes its own source-reader, mounted and walk gates.
Those checks prove the port is source-backed; they do not prove it behaves or
looks like the running original. The oracle supplies that missing evidence:

| Target | What to capture | Why it matters |
| :--- | :--- | :--- |
| Gameplay semantics | Scenario outcomes: XP, inventory, quest journal, flags, timings | Resolves runtime ambiguities that asset graphs cannot answer (shared-quest reward ownership/reconnect, timer cadence, Sprinkler authoring, guest quest paths) |
| Visual reference | Stills at named maps/camera moments | Turns "does not look like Hyper yet" into concrete diffs; the port uses its own wgpu renderer, not Unreal's pipeline |
| Animation/locomotion | Same-time frames for walk, run, swim, jump, land, slide, roll | Current tests check data and finite poses, not Unreal playback timing/blending |
| Position/time | Optional position trace at named checkpoints | Feeds `scripts/compare_hyper_reference.py` |

It does not add features, port renderer capability, or define Fernbank's art
target. Use it as a measuring instrument, not a renderer upgrade.

## Host and software

- Windows 10/11 x64, RTX 3070 laptop (plenty for 1080p reference captures).
- **UE 5.8** installed from Epic Games Launcher. The supplied Win64 plugin
  manifests report editor build ID `55116800`; the preflight requires the
  installed editor's `Engine\Binaries\Win64\UnrealEditor.modules` BuildId to
  match. Do not use UE 5.9 or upgrade the project.
- An unmodified copy of the Fab project (`GDS_Core.uproject` + `Content` +
  `Plugins` + `Config`, about 13 GB). Keep the Fab library copy untouched; the
  editor writes `Saved/`, `Intermediate/` and derived content into the copy.
- Python 3 (the preflight and comparator use only the standard library).
- Disk space for the UE install, the 13 GB project copy and evidence (allow
  tens of GB free).

## Phase O1 — Setup (once)

1. Install UE 5.8 in Epic Games Launcher.
2. Copy the supplied project to a working folder, e.g.
   `C:\Oracle\GDS_Core\GDS_Core.uproject`. Never point the editor at the Fab
   library folder.
3. Put the runbook and scripts on the Windows host: at minimum
   `scripts/check_hyper_reference.py`, `scripts/compare_hyper_reference.py`
   and `docs/ports/hyper-gamedev-suite/`. A clone/copy of the repository is
   simplest.
4. Run the preflight (PowerShell/cmd):

   ```bat
   py -3 scripts\check_hyper_reference.py ^
     --project C:\Oracle\GDS_Core\GDS_Core.uproject ^
     --engine "C:\Program Files\Epic Games\UE_5.8" ^
     --target Win64
   ```

   The result must contain `"preflight_passed": true`. If it fails only on the
   editor build ID, stop and record the observed BuildId: do not force the
   project open with a mismatched editor. Report it back so the Mac side can
   decide between an exact editor build or rebuilding the plugin modules from
   source in the oracle copy (which would make the run a modified variant).
5. Record run metadata before playing (see the manifest below).

## Phase O2 — Capture

### First pass: the four handoff scenarios

Follow the scenario table in [original-reference.md](original-reference.md):
shared quests, leveling, station crafting and Sprinkler. Start every scenario
from a fresh profile and the authored arrival. Capture what the table asks
for, plus a short notes file with event order and approximate wall-clock
times. A human can play these while recording; an agent can automate later.

### Visual reference stills

Capture stills at named exhibits/maps for the systems where the port is
visually furthest away (start with LI_Locomotion, the character showcase,
LI_Levels, the production exhibit and LI_Quests). For each still record:
map/exhibit name, player or camera location if known, facing, resolution,
graphics settings, and whether it ran in PIE or a standalone/packaged build.
Use the same resolution and settings across a set.

### Rules

- Capture from the **unmodified** project copy. Do not change content,
  plugins, engine settings or game code. If instrumentation is required,
  make it in a separate copy and record exactly what changed.
- Fresh profile per scenario. Do not carry saves/XP/inventory between
  scenarios.
- Keep raw evidence untouched: screenshots, video, `Saved/Logs`, any position
  traces, and notes.
- Screenshots via the Windows Snipping Tool or UE console commands; video via
  OBS or Game Bar. A packaged Development build from the same project
  revision is acceptable if recorded.
- Do not aim for pixel equality with the Rust renderer. Compare scenes,
  positions, timing and gameplay outcomes; treat visual differences as
  look-dev targets.

### Optional position trace

If an adapter is available, record each stop as:

```json
{"frame":"…","tick":120,"map":9446,"position_cm":[0,0,0]}
```

under schema `foreplay.unreal_position_trace/1`, with `engine_version` and
`ticks_per_second: 120`. The position comparator reports map identity, sample
time and world position only. Without it, the first pass can still deliver
gameplay outcomes and visual stills.

## Evidence pack

Write one folder per run, for example `C:\Oracle\Evidence\2026-12-15-O1\`:

```text
manifest.json
notes.md
screenshots\...
video\...            (optional)
logs\
traces\              (optional)
```

`manifest.json` must include: run id, date, Windows host/GPU, UE version and
editor BuildId, Fab library entry/version, project copy path, scenario names,
map/exhibit list, capture method (PIE/standalone/packaged), resolution,
graphics settings, what was modified (normally "none"), and whether each
scenario used a fresh profile.

Copy the pack to the Mac into the git-ignored mount
`port_mounts/oracle-runs/<run-id>/` and add a row to
[oracle-evidence.md](oracle-evidence.md) with the run id, metadata, artifact
list, manifest SHA-256 and which parity rows it is intended to support. Do not
commit screenshots, video, logs or project files to git.

## Consuming the evidence on the Mac

1. Generate the native gallery/input tape for the same exhibits (existing
   commands in [original-reference.md](original-reference.md)):

   ```sh
   foreplay-player --fernbank --loadout --record-inputs --gallery /tmp/fernbank-reference
   ```

   (After the Track H/F profile separation, use `--hyper` for Track H.)
2. Position comparison where a trace exists:

   ```sh
   python3 scripts/compare_hyper_reference.py \
     --native /tmp/fernbank-reference/results.json \
     --original port_mounts/oracle-runs/<run-id>/traces/positions.json \
     --frame <name> [--frame <name> ...] \
     --position-tolerance-m 0.05 --tick-tolerance 1
   ```

   Choose tolerances before capturing. A passing position comparison never
   proves gameplay or visual parity by itself.
3. Visuals: pair stills by map/camera and use the verifier's visual A/B
   metrics (SSIM/FLIP) or side-by-side review. Record the diff, not just a
   pass/fail impression.
4. Behaviour: compare the recorded outcomes (XP, items, journals, timings)
   with the native gallery/state. Write the comparison result into the
   [oracle evidence register](oracle-evidence.md).
5. Only promote a row in [parity.json](parity.json) when its independent
   scenario evidence exists. Leave rows without evidence `partial`. Run the
   scorecard verify step after edits.

## Agent split (recommended)

- **Windows agent (Codex/Gemini):** owns O1 and O2 — install/verify UE 5.8,
  copy the project, run the preflight, launch the editor, capture scenarios
  and stills, write the manifest/notes and package the evidence folder. It
  needs interactive desktop access (launching the editor/game, screenshots),
  filesystem access to `C:\Oracle`, Python and PowerShell. Give it this
  runbook and the handoff table; tell it to be evidence-only and never edit
  the project.
- **Mac agent:** owns consumption — generate native galleries, run the
  comparators, update the evidence register and `parity.json`, and file
  follow-up port tasks. It should not count anything until the evidence pack
  is in `port_mounts/oracle-runs/`.
- Sharing: copy the repository (or at least this doc + the two scripts) to
  Windows; copy the evidence folder back to the Mac. Do not move the Rust
  workspace to Windows for this; building the player there is unnecessary for
  the oracle pass.

Interactive gameplay capture may need the user's hands for the first session;
automation/adapters can come after a documented manual run works.

## Priority order

1. **O1** — preflight passes, one evidence pack with the four handoff
   scenarios and the first visual still set.
2. **O2** — broader `playback.json` scenario captures and optional position
   traces.
3. **O3** — consume on Mac, promote only evidenced rows, and open concrete
   port/look-dev tasks from the deltas.
