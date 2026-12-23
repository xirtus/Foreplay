# 2026-12-19T21-06-34Z_electric_dreams_asset_budget

- **Timestamp:** `2026-12-19T21:06:34Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-environment-assets`
- **Verifier:** `PASS` via `python3 -B - <<'PY'
from pathlib import Path

def material_mib(edge, count):
    mip_bytes = sum(16 * max(1, (edge >> level) // 4) ** 2 for level in range(edge.bit_length()))
    return round(count * 3 * mip_bytes / 2**20)

bands = {
    'guided route': ([(8, 1024), (1, 2048)], [(12, 1024), (2, 2048)], (16, 60, 16, 10), (24, 100, 28, 18)),
    'walkable ravine': ([(16, 1024), (2, 2048)], [(24, 1024), (4, 2048)], (24, 96, 24, 10), (48, 256, 80, 40)),
}
expected = {'guided route': (150, 250), 'walkable ravine': (250, 584)}
for name, (low_maps, high_maps, low_other, high_other) in bands.items():
    low = sum(material_mib(edge, count) for count, edge in low_maps) + sum(low_other)
    high = sum(material_mib(edge, count) for count, edge in high_maps) + sum(high_other)
    assert (low, high) == expected[name]
    print(f'{name}: {low}–{high} MiB')
materials = material_mib(1024, 20) + material_mib(2048, 3)
assert materials == 128
example = materials + 36 + 180 + 52 + 24
assert example == 420
print(f'Example walkable ravine: {example} MiB')
world_low = sum((120, 48, 500, 300, 32))
world_high = sum((220, 100, 1050, 550, 100))
assert (world_low, world_high) == (1000, 2020)
print(f'World budget: {world_low}–{world_high} MiB')
assert Path('templates/electric-dreams-pcg/electric_dreams_forest_ravine.fscn').is_file()
assert 'foreplay_matsynth::flora_layers' in Path('crates/foreplay-player/src/oxide_mst_view/threadline_art.rs').read_text()
PY` (repaired=False)

## Task
so how small could we make our version of electric dreams in our rust engine looking practically the same with matsynth

## Context
Foreplay fp-engine, native ravine template, Oxide Matsynth material bake, Electric Dreams archive audit. Estimates cover cooked or generated scene content on disk and exclude the engine executable.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** The estimated budgets use shared material and mesh libraries. A guided route, a walkable ravine, and a large forest require different amounts of authored geometry and placements.
**Action:**
```
Read docs/ports/electric-dreams-env/biome.md and inspect the Oxide Matsynth adapter and export streamer references.
```
**Observation:**
```
The reference archive holds 24,372,561 bytes of compressed elevation samples and 137,619,491 bytes of compressed editor instance measurements. Oxide uses 1024-square Matsynth Flora bakes. These observations provide context for the storage allowances.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The close-range estimates combine explicit compressed material sizes with allowances for geometry, foliage atlases, terrain and placement, and audio. The larger forest band depends on continued reuse of the same libraries across streamed regions.
**Action:**
```
python3 -B - <<'PY'
from pathlib import Path

def material_mib(edge, count):
    mip_bytes = sum(16 * max(1, (edge >> level) // 4) ** 2 for level in range(edge.bit_length()))
    return round(count * 3 * mip_bytes / 2**20)

bands = {
    'guided route': ([(8, 1024), (1, 2048)], [(12, 1024), (2, 2048)], (16, 60, 16, 10), (24, 100, 28, 18)),
    'walkable ravine': ([(16, 1024), (2, 2048)], [(24, 1024), (4, 2048)], (24, 96, 24, 10), (48, 256, 80, 40)),
}
expected = {'guided route': (150, 250), 'walkable ravine': (250, 584)}
for name, (low_maps, high_maps, low_other, high_other) in bands.items():
    low = sum(material_mib(edge, count) for count, edge in low_maps) + sum(low_other)
    high = sum(material_mib(edge, count) for count, edge in high_maps) + sum(high_other)
    assert (low, high) == expected[name]
    print(f'{name}: {low}–{high} MiB')
materials = material_mib(1024, 20) + material_mib(2048, 3)
assert materials == 128
example = materials + 36 + 180 + 52 + 24
assert example == 420
print(f'Example walkable ravine: {example} MiB')
world_low = sum((120, 48, 500, 300, 32))
world_high = sum((220, 100, 1050, 550, 100))
assert (world_low, world_high) == (1000, 2020)
print(f'World budget: {world_low}–{world_high} MiB')
assert Path('templates/electric-dreams-pcg/electric_dreams_forest_ravine.fscn').is_file()
assert 'foreplay_matsynth::flora_layers' in Path('crates/foreplay-player/src/oxide_mst_view/threadline_art.rs').read_text()
PY
```
**Observation:**
```
guided route: 150–250 MiB
walkable ravine: 250–584 MiB
Example walkable ravine: 420 MiB
World budget: 1000–2020 MiB
```

## Verifier Notes
Verified arithmetic and local entry points. No asset pack was cooked and visual fidelity has not been measured.
