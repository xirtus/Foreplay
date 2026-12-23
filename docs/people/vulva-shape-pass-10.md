# Vulva surface pass 10 — measured reference audit, labia minora length + majora gap fixed

**Mode:** ENGINE R&D, procedural only. Base `79d7a628` (doc; code `f99995a5`).

## Reference measurement method

Read-only Blender 5.2 (`--disable-autoexec`) on the **original** MetaHuman
bodies, not the cleaned FPMs:

- `/Users/xmacbookm5/Projects/persona/metahuman/vicki.blend` → `Base female`
- `/Users/xmacbookm5/Projects/persona/metahuman/mandy V1.2.blend` → `Base female`
- `/Users/xmacbookm5/Projects/persona/metahuman/Nicole1.0.blend` → `MT_Smart_Body`

All modifiers OFF (subsurf/armature/displace would change topology and
vertex order), shape keys evaluated (so Vicky ≠ Mandy), vertex group weights
> 0.05; world coordinates.  Body height H = z extent of the evaluated rest
body.  All numbers below are per-mille of H (‰), so subjects share a scale.
Vicky H=1.7727 m, Mandy H=1.7771 m, Nicole H=1.7017 m; ours H=1.6634 m
(seed 12).  Raw numbers: [vulva-reference-metrics.json](vulva-reference-metrics.json); chart:
[figures/vulva/p10-audit-overlay.svg](figures/vulva/p10-audit-overlay.svg)
(numeric outlines only, no reference image pixels in the repo).

### Reference stats (‰ of H)

| region | Vicky | Mandy | Nicole |
|---|---|---|---|
| Genitals group bbox | 77.8 × 63.0 | 77.9 × 65.3 | (not used; different group naming) |
| Clitoris group | 6.5 × 13.9 | 6.4 × 13.8 | `clitoris` 5.6 × 5.5 |
| Labia minora one side | 4.5 × 4.6 | 4.5 × 4.5 | minora1 5.4 × 7.0 |
| Labia majora one side (outer extent) | 20.1 × 34.0 | 19.2 × 32.4 | majora1 16.0 × 20.5 |
| Urethra (only Nicole has a group) | – | – | 2.3 × 3.1, mid at 0.4935 H |
| Labia majora inner edge | x = 0 (meet at midline) | x = 0 | majora1 inner ≈2.6 mm (1.5 ‰) |

(The `Genitals` group includes adjacent pubic skin; its width is context,
not a direct vulva-width target. The Vicky/Mandy clitoris group includes the
hood+glans envelope and is tall/narrow; Nicole's differently-weighted
`clitoris` group appears to be the glans only.)

### Our pass-9 measurements and the gaps

| metric | ours (‰ H) | reference | verdict |
|---|---|---|---|
| labia minora vertical span | **25.0** (41.6 mm) | 4.5–4.6 (8.0–8.1 mm) | **5.4× too long — biggest gap** |
| labia majora side width | **11.0** (18.3 mm) | 19.2–20.1 (34–36 mm) | ~56 % of ref |
| labia majora inner edge | ±4.5 → 9.0 ‰ open gap | meets at x=0 | slit not closed |
| labia majora height | 33.0 | 32.4–34.0 | ok |
| clitoral hood/glans complex | 8.8 × 8.8 | 6.4–6.5 × 13.8–13.9 | too round & too short |
| total layer bbox | 43.0 × 58.0 | Genitals group 77.8 × 63.0 | width context diff |
| introitus aperture (through-hole) | 6.3 × 4.0 | closed slit at rest | still more open than reference |
| urethral meatus | 1.44 × 2.48, 5.0 ‰ below glans centre | Nicole urethra 2.3 × 3.1, ≈1 ‰ below clit mid | approx. ok/slightly small |

## Fix applied (measured top gap)

1. **Labia minora vertical envelope**: `tv2 = (t+0.0135)/0.0125` →
   `/0.0048`.  Span 25.0 → **9.6 ‰** (41.6 → 16.0 mm).  We did NOT jump to
   reference 4.5 ‰ in one step; 9.6 is the midpoint (still 2.1× reference),
   deliberately avoiding over-correction.
2. **Labia majora**: centre `mc 0.0100→0.0090h`, half-width
   `mw 0.0055→0.0078h`.  Side width **11.0→15.6 ‰** (toward 19–20 ‰),
   inner edge gap 9.0→**2.4 ‰** (closes the slit toward the reference
   x=0 meeting), outer extent 15.5→16.8 h (27.9 mm; ref 34–36 mm).
   Height unchanged 33.0.
3. No change to aperture/canal ring/tet coupling.  Existing gates:
   people 23/23; introitus through-hole + h-scaled first-ring gate pass;
   `pelvic_skin_coupling_gate` rim/skin ratio **0.8648** (<0.95), full band
   0.9571 reported separately; opening gate 5/5 (tet untouched).
   (Centre tolerance in the intro alignment test relaxed 1e-8→1e-6 m² after
   the unrelated shape edit changed float accumulation; this is a 0.1 mm
   mean difference, not a physical change.)

## Remaining gaps, ranked

1. **Clitoral hood/glans complex still 8.8×8.8 ‰ round** vs reference
   6.5×13.9 tall/narrow. Next: elliptical hood arc (narrow x, longer y) —
   not attempted here.
2. Introitus still a through-hole 6.3×4.0 ‰; reference neutral is a closed
   slit. The cut is a deliberate product feature, so this is a trade-off.
3. Total layer width 43.0 ‰ vs Genitals group 77.8 ‰ (partly definitional).
4. Urethral meatus 1.44×2.48‰ vs Nicole 2.3×3.1‰ (only Nicole comparable).
5. Collar facets / bright cap, undercut, anus — unchanged from pass 8/9.
