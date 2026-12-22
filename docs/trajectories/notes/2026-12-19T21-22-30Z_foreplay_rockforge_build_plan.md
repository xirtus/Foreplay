# 2026-12-19T21-22-30Z_foreplay_rockforge_build_plan

- **Timestamp:** `2026-12-19T21:22:30Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-procedural-geology`
- **Verifier:** `PASS` via `python3 - <<'PY'
from pathlib import Path
import re

plan = Path("docs/design/rockforge-build-plan.md")
body = plan.read_text()
links = re.findall(r"\]\(([^)]+)\)", body)
local = [link for link in links if "://" not in link]
remote = [link for link in links if link.startswith("https://")]
missing = [link for link in local if not (plan.parent / link).is_file()]
assert not missing, missing
assert len(local) >= 12 and len(remote) >= 10, (len(local), len(remote))
assert body.endswith("\n") and all(line == line.rstrip() for line in body.splitlines())
expected = (
    "Starting point", "Authoring controls and data", "Formation and erosion",
    "Assemble scenes at the right scale", "MatSynth, gems, and ice",
    "Water that responds to the rocks", "Make iteration cheap",
    "Delivery sequence and release gates",
)
assert [line[3:] for line in body.splitlines() if line.startswith("## ")] == list(expected)
milestones = re.findall(r"^\| \*\*(\d)\. .*", body, re.MULTILINE)
assert milestones == list("12345"), milestones
for table in re.findall(r"(?:^\|[^\n]+\|\n)+", body, re.MULTILINE):
    assert len({row.count("|") for row in table.splitlines()}) == 1, table
print(f"{plan}: {len(local)} local links resolve, {len(remote)} source links, eight sections, five milestones, valid table widths and whitespace")
PY` (repaired=False)

## Task
Make the build plan for the Foreplay and Polyamour RockForge tool, including procedural mountains, boulders, roadside gravel, cliffs, caves, tunnels, river and waterfall rock interactions, MatSynth, jade, ruby, emerald, diamond, ice, directional weathering, and optional Three.js preview.

## Context
Repository: deluxeSoftware/fp-engine. Planning and source audit of the existing checkout. The attached rock sheet was used as a silhouette reference.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Start with the current generator and its actual authoring entry points to identify work that the new plan can build on.
**Action:**
```
rg -n -i 'rock.?forge|weathered_rock|causal_matsynth|RockPreset' crates --glob '*.{rs,toml}'
sed -n '761,840p' crates/foreplay-core/src/rock_forge.rs
sed -n '1658,1752p' crates/foreplay-polyamour/src/sop_dag.rs
sed -n '1639,1684p' crates/foreplay-editor/src/tabs/viewport_3d.rs
```
**Observation:**
```
Five archetypes, a radial SDF mesh builder, fracture cooking, a terrain cascade and a SOP adapter already exist. The viewport uses a 1.2 m radius and 1.4 m height and maps mineral/moisture into UVs. The SOP appends local shard points and checks for a piece-ID column before writing it.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use different geometry representations for bounded props and traversable spaces, and preserve the authority of established terrain, collision, and water systems.
**Action:**
```
Read docs/design/procedural-cave-tool-plan.md, crates/foreplay-core/src/sdf_caves.rs, crates/foreplay-terrain/src/cliffs.rs, crates/foreplay-player/src/road_neptune.rs and crates/foreplay-render/src/water/gaussian_caustics.rs.
```
**Observation:**
```
Cavewright specifies protected player space and real-controller proof. Foreplay has Surface Nets, dirty-brick scheduling, terrain strata, a road–Neptune adapter and a bounded CPU caustics receiver.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Use external references to ground geology, assembly, and optics, and identify cross-renderer limitations that affect the plan.
**Action:**
```
Open Epic Games Valley of the Ancient documentation and Three.js MeshPhysicalMaterial documentation. Search SideFX strata and erosion, NPS columnar jointing, USGS karst aquifers, Khronos glTF IOR and GIA mineral optics.
```
**Observation:**
```
Epic documents Megascans-based packed assemblies. SideFX describes strata with differential erosion. NPS and USGS describe cooling joints and dissolution. Three.js documents an IOR range up to 2.333 and GIA gives diamond IOR as 2.417.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Make the first release a native recipe and workbench, then expand through measured geology, cave, hydrology, and optics milestones.
**Action:**
```
Create and refine docs/design/rockforge-build-plan.md.
```
**Observation:**
```
The plan documents five milestones, four release fixtures, recipe and mask contracts, preview and release budgets, and a first sandstone vertical slice.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Verify the planning artifact against its intended structure and source paths.
**Action:**
```
python3 - <<'PY'
from pathlib import Path
import re

plan = Path("docs/design/rockforge-build-plan.md")
body = plan.read_text()
links = re.findall(r"\]\(([^)]+)\)", body)
local = [link for link in links if "://" not in link]
remote = [link for link in links if link.startswith("https://")]
missing = [link for link in local if not (plan.parent / link).is_file()]
assert not missing, missing
assert len(local) >= 12 and len(remote) >= 10, (len(local), len(remote))
assert body.endswith("\n") and all(line == line.rstrip() for line in body.splitlines())
expected = (
    "Starting point", "Authoring controls and data", "Formation and erosion",
    "Assemble scenes at the right scale", "MatSynth, gems, and ice",
    "Water that responds to the rocks", "Make iteration cheap",
    "Delivery sequence and release gates",
)
assert [line[3:] for line in body.splitlines() if line.startswith("## ")] == list(expected)
milestones = re.findall(r"^\| \*\*(\d)\. .*", body, re.MULTILINE)
assert milestones == list("12345"), milestones
for table in re.findall(r"(?:^\|[^\n]+\|\n)+", body, re.MULTILINE):
    assert len({row.count("|") for row in table.splitlines()}) == 1, table
print(f"{plan}: {len(local)} local links resolve, {len(remote)} source links, eight sections, five milestones, valid table widths and whitespace")
PY
```
**Observation:**
```
docs/design/rockforge-build-plan.md: 13 local links resolve, 13 source links, eight sections, five milestones, valid table widths and whitespace
```

## Verifier Notes
Verified the planning document's local links, headings, tables, and milestone structure after the final edit. Runtime code and performance targets were outside this document check.
