# 2026-12-21T01-42-01Z_sisko_oxide_melee_research

- **Timestamp:** `2026-12-21T01:42:01Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-combat-research`
- **Verifier:** `PASS` via `target/debug/deps/foreplay_showcase-fba3f04522d5bad2 play::combat::melee::tests --quiet; cargo test --offline --locked -p sisko-core --test combat --quiet; Python plan structure and local links; git diff --cached --check` (repaired=False)

## Task
Study original fast first- and third-person hand-to-hand, blade, rhythm, traversal, and magic game design. Establish the feature boundary between Sisko and Oxide and evaluate the owned animation intake path.

## Context
Sisko Combat baseline 008b273; standalone sisko-core 8a31ead; local Foreplay Oxide host work in progress at 91bbef3; standalone Oxide d2a367d. Runtime source inspected read-only. Research document committed to codex/sisko-megawave at ffa7225.

## Trajectory
### Turn 1
**Action:**
```
Read standalone project READMEs, foreplay-abilities MoveFrameSpec and DuelState, Sisko combat/melee.rs, and Oxide abilities.rs and LAN combat source.
```
**Observation:**
```
Sisko has fixed melee phases, buffering, dodge/guard and posture. resolve_swing takes an unused WorldQuery and checks reach/cone. The local Oxide LAN melee path checks terrain and placed structures and already spends stamina on host. The Oxide host files inspected are untracked work in progress.
```

### Turn 2
**Action:**
```
Read Oxide Arsenal projectile resolution and standalone Oxide AbilityBar cast cost and phase code.
```
**Observation:**
```
The local Oxide host has a separate projectile stepper plus world/target queries. Oxide owns equipped item and persistent resource authority. Its standalone ability phases already support windup, channeling, active and recovery.
```

### Turn 3
**Action:**
```
Browse developer and publisher mechanics references for Sifu, Chivalry 2, Ghost of Tsushima, Devil May Cry 5, Demon Slayer, Warframe, Hi-Fi Rush, and Dishonored 2; verify official Fab licensing, account-aware library access, and Unreal retargeting.
```
**Observation:**
```
Mapped each observed design to an original gameplay experiment. Epic documents its library workflow, compatible-tool rights for the Standard license, Reference-Only access and legacy license handling.
```

### Turn 4
**Action:**
```
Read the existing port_mounts/port-archives/hyper-mst/motion/manifest.json and check each indexed clip payload path; screen clip names by unarmed, blade, evade, cast and impact.
```
**Observation:**
```
1554 of 1554 payload paths exist. Filename candidates include 128 unarmed, 57 blade, two explicit dodge/roll, and eight hit reactions. All three cast/magic name matches were idle or emote names. Rights and in-game quality were not assessed by the metadata screen.
```

### Turn 5
**Action:**
```
target/debug/deps/foreplay_showcase-fba3f04522d5bad2 play::combat::melee::tests --quiet; cargo test --offline --locked -p sisko-core --test combat --quiet
```
**Observation:**
```
Seven existing Sisko Foreplay melee tests and two standalone combat tests passed. No additional combat implementation was added in the research commit.
```

### Turn 6
**Action:**
```
Write docs/design/sisko-oxide-melee.md; check the twelve ordered experiment rows and local source targets with Python; git diff --cached --check; git commit -m 'Plan shared melee combat for Sisko and Oxide'.
```
**Observation:**
```
12 ordered experiments, four valid local source links and 14 external source links. Staged diff check passed. Commit ffa7225; isolated branch worktree clean.
```

## Verifier Notes
Verifies existing test baselines and the research deliverable. The shared runtime, proposed gates, imported production assets and Oxide integration remain proposed.
