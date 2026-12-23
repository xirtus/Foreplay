# 2026-12-20T23-58-36Z_sisko_combat_reticle_and_accuracy

- **Timestamp:** `2026-12-20T23:58:36Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-gameplay-combat`
- **Verifier:** `PASS` via `git diff --cached --check; cargo test --offline --locked -p foreplay-showcase --lib play::combat --quiet` (repaired=True)

## Task
Fix Sisko Combat's shooting feel using a comparison with the local Lyra reference and review whether the Unreal reference projects can be retired.

## Context
Foreplay's GPL showcase hosts the Sisko Combat starter, with the Voyager-derived controller and the pinned MPL sisko-core solver. Worktree branch codex/sisko-accuracy at 5a62cc8.

## Trajectory
### Turn 1
**Action:**
```
Read sisko/README.md and Foreplay codex/project-capabilities:docs/design/sisko-combat.md; inspect crates/foreplay-showcase/src/play/combat.rs and combat/weapons.rs.
```
**Observation:**
```
Sisko is the reusable combat system. The playable Foreplay starter omitted crouch when computing HUD spread and took the shoulder reticle opacity to zero at full ADS.
```

### Turn 2
**Action:**
```
Inspect local Lyra Source/LyraGame/Weapons/{LyraRangedWeaponInstance,LyraGameplayAbility_RangedWeapon,LyraWeaponStateComponent}.cpp; read seven selected rows from the retained properties.jsonl.gz; python3 -B scripts/ue_city_code_index.py --key lyra-starter-game --verify.
```
**Observation:**
```
Native source interpolates movement accuracy contributions. The rifle Blueprint records a 150 ms bloom cooldown delay and the ADS camera records a 220 ms blend. The verified index covered 887 text files and 205,952 lines. The retained port receipt lists 8,690 package tables and zero raw asset bytes.
```

### Turn 3
**Action:**
```
du -sh on the local LyraStarterGame, HyperGameDevSuiteCoreGDS2 and HyperMultiplayerSurvivalT directories; inspect docs/ports/hyper-gamedev-suite/{parity.json,oracle-evidence.md} and docs/ports/fernbank/oxide-mst-coverage.md.
```
**Observation:**
```
Directories measured 3.8 GiB, 18 GiB and 28 GiB respectively. Hyper has 93 partial parity rows. The MST native integration has open exhibit and live workflow checks. The original project directories were left in place.
```

### Turn 4
**Action:**
```
python3 -B scripts/ue_mst_extract_world_all.py --verify; python3 -B scripts/ue_mst_extract_audio_ui.py --archive port_mounts/port-archives/hyper-mst --verify; python3 -B scripts/ue_mst_extract_actors.py --archive port_mounts/port-archives/hyper-mst --all-rigs --all-anims --verify.
```
**Observation:**
```
All three offline verifiers passed. The archive has 34 verified maps, 1,554 clips, 1,180 curves, 612 sound waves, 1,024 UI textures and 226 widget Blueprints.
```

### Turn 5
**Action:**
```
Patch crates/foreplay-showcase/src/play/combat.rs and add docs/ports/lyra-starter-game/sisko-weapon-feel.md.
```
**Observation:**
```
The combat host shares stance between simulation and HUD, widens spread immediately, and limits recovery to five multiplier units per second. The shoulder reticle remains visible at full ADS. Two regressions exercise the 120 Hz gameplay entry point.
```

### Turn 6
**Action:**
```
cargo test --offline --locked -p foreplay-showcase --lib play::combat; git diff --cached --check; git commit -m 'Keep Sisko reticle aligned with weapon spread'.
```
**Observation:**
```
29 passed, 0 failed. Whitespace check passed. Commit 5a62cc8 on codex/sisko-accuracy after amending the study wording. The focused suite passed again after the amend.
```

### Turn 7
**Action:**
```
CARGO_TARGET_DIR=/private/tmp/sisko-accuracy-smoke.JaKnMD/kit-target cargo run --offline --locked -p foreplay-kit --bin fpkit -- new 'Sisko Combat' --template sisko-combat --dir /private/tmp/sisko-accuracy-smoke.JaKnMD/game.
```
**Observation:**
```
Generated Sisko Combat with the ten declared template plugins.
```

### Turn 8
**Action:**
```
From the generated game directory, CARGO_TARGET_DIR=/Users/xmacbookm5/.codex/worktrees/sisko-accuracy/fp-engine/target FP_SUPRASURFER_ASSETS=/private/tmp/sisko-accuracy-smoke.JaKnMD/absent cargo --config profile.dev.opt-level=0 --config 'profile.dev.package."*".opt-level=0' run --offline --manifest-path Cargo.toml -- --play-script ../accuracy.json --capture ../captures --width 640 --height 360.
```
**Observation:**
```
The run exited 0 and wrote six screenshots. Five exercised first-person movement, recovery, firing and reload. The final camera toggle selected free camera instead of shoulder view.
```

### Turn 9
**Action:**
```
Verify six 640x360 PNG streams with Python stdlib struct and zlib after the optional Pillow import failed; inspect firing.png and shoulder-aim.png.
```
**Observation:**
```
All PNG checksums passed. The first-person frame showed a shot and reduced ammo. The last frame had the FREE CAMERA HUD, identifying the extra toggle in the script.
```

### Turn 10
**Action:**
```
FP_SUPRASURFER_ASSETS=/private/tmp/sisko-accuracy-smoke.JaKnMD/absent FP_VISBUF=0 FP_RT=0 GRASS_OFF=1 /Users/xmacbookm5/.codex/worktrees/sisko-accuracy/fp-engine/target/debug/sisko-combat --play-script ../shoulder.json --capture ../shoulder-captures --width 640 --height 360
```
**Observation:**
```
The corrected replay exited 0 and wrote shoulder-aim.png and shoulder-fired.png at 640×360. Inspected both images. The reticle was visible at full shoulder aim and loaded ammo dropped from 30 to 29 after firing.
```

## Verifier Notes
29 combat tests passed, including both regressions, with 0 failures. The staged whitespace check passed. The viewport check was repaired by leaving the camera in its initial third-person view.
