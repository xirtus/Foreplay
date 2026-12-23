# 2026-12-20T03-59-57Z_kotor_drive_extraction_and_4x4_plan

- **Timestamp:** `2026-12-20T03:59:57Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-causeway-driving-architecture`
- **Verifier:** `PASS` via `git diff --check -- docs/design/causeway-modular-vehicle-plan.md docs/design/kotor-drive-plan.md` (repaired=False)

## Task
Add a standalone repository name and extraction to the driving plan, including Causeway support, suspension, drifting, Gaussian Causal Fields and X-Tricky-inspired 4x4 mud and rock crawling. The user will create the repository.

## Context
Foreplay engine, standalone Causeway, native Fernbank K10 review and the local X-Tricky reference checkout. Documentation work only.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use a clear simulator name distinct from the Kotor coastal map and preserve the established support and water owners.
**Action:**
```
Inspect docs/design/causeway-modular-vehicle-plan.md, docs/design/kotor-driving.md, foreplay-gameplay/src/vehicle and foreplay-physics/src/vehicle.rs, the native K10 README and local X-Tricky NEWDRIVINGSTACK.md, crawler controller/drivetrain and Bone Collector mud reference.
```
**Observation:**
```
Foreplay exposes shared vehicle and RaycastVehicle runtime paths. Kotor is documented as a driving showcase. Kotor Drive with the repository slug kotor-drive was chosen. X-Tricky has relevant crawler, terrain-response and low/high range assets and fixtures.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Record the source behavior and an existing fixture discrepancy before making it a portable regression.
**Action:**
```
Run node scripts/mud-crawl-check.mjs and node scripts/rock-support-check.mjs in /Users/xmacbookm5/Projects/j3games/xtricky.
```
**Observation:**
```
Mud crawl passed all three submerged-stone cases. Rock support passed exact support and mixed-footprint checks then exited 1 at line 36 on the winter composition check, actual mud 0 versus expected undefined. This checkout was left as read and tested.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** The roadmap carries forward previous paved and suspension work and gives off-road stages concrete native evidence gates.
**Action:**
```
Add docs/design/kotor-drive-plan.md and cross-link from docs/design/causeway-modular-vehicle-plan.md. Define extraction, Causeway/Neptune ownership, field-driven tire and terrain state, differential and transfer cases, bench tests, off-road loop and matched native captures.
```
**Observation:**
```
The handoff includes paved handling, K10/Mark III baselines, X-Tricky crawler behavior, soil compaction, water, recovery and persistence. No repository or runtime was created.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Verify the new handoff and preserve the explicit naming and references.
**Action:**
```
Run the Python documentation verifier for both plans and git diff --check -- docs/design/causeway-modular-vehicle-plan.md docs/design/kotor-drive-plan.md.
```
**Observation:**
```
11 and 8 local links passed. Naming, ownership, off-road acceptance and plan cross-link passed. git diff --check exited 0.
```

## Verifier Notes
Plan-only gate. Semantic and link checks also passed. The existing X-Tricky winter composition failure is documented independently.
