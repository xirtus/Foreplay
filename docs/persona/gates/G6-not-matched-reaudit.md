# G6-4 — line-by-line re-audit of the `mhpkg-visual-board.md` not-matched list

**Scope:** the “Not matched / not claimed” block in
[mhpkg-visual-board.md](../mhpkg-visual-board.md) lines 1241–1265 (all lines
introduced in commit `1ef2b16ea`, 2026-12-21 06:56 CST). Every claim is
classified below as either **CLOSED** (superseded by later evidence) or
**ACCEPTED LIMITATION** (explicitly carried; not waived for other gates).
No line is unclassified. This closes only the G6-4 bookkeeping requirement,
**not** G6 (G6-1/G6-2/G6-3 remain FAIL) or G4-4/G5.

| ID | Old lines | Old claim | Disposition | Current evidence |
| --- | ---: | --- | --- | --- |
| NM-01 | 1243–44 | neutral geometry/library and all-9 diagnostic are raw DNA bind-pose geometry | **CLOSED** (superseded) | G3 now PASS: DnaV28 evaluator/skin is the main Player path; [G3 receipt](G3-rig-receipt.md). Old board remains a historical diagnostic, not a final G6 board. |
| NM-02 | 1244–45 | posed board adds evaluator/LBS but is clay only | **ACCEPTED LIMITATION** | It is a geometry/pose diagnostic; material/SRFM/eye evidence is separately incomplete (G4-4 FAIL, [G4 receipt](G4-look-receipt.md)). No final material claim from this board. |
| NM-03 | 1245–47 | textured board adds head albedo/normal only; head SRMF constant placeholder | **ACCEPTED LIMITATION** | G4-2 channel data pass, but G4-4 remains FAIL; no final per-texel head SRMF/normal/Scatter receipt. |
| NM-04 | 1247–48 | teeth/eyes clay, no iris/sclera/teeth textures | **ACCEPTED LIMITATION** (partly moved) | Teeth `T_Gray_Teeth_D` atlas verified (jaw diff 8,872 px), v38-cal eye-band gates pass; no authored Iris006 map, procedural iris fallback remains — G4-4 FAIL. |
| NM-05 | 1248 | no body | **CLOSED** | Full-body assemblies now exist (mhpkg-visual-board §Neutral full-character assembly onward; G5-1 PASS full-follower full-body boards, [G5 receipt](G5-groom-cloth-receipt.md)). |
| NM-06 | 1248–49 | no corneal/eye optics or dental occlusion | **ACCEPTED LIMITATION** | Authored eye optics attempt exists but G4-4 FAIL; dental occlusion not implemented/claimed. |
| NM-07 | 1249–50 | groom board only 3,380 guides, no follower strands | **CLOSED** | G5-1 PASS: all three full-follower grooms (281,867 strands / 11,475,378 vertices) rendered in full-body clay; full boards + counts [G5 receipt](G5-groom-cloth-receipt.md). |
| NM-08 | 1250 | no cards, physics, textures | **ACCEPTED LIMITATION** | G5-2 FAIL: persisted GroomRenderConfig cards/physics are placeholders; no actual card geometry/atlas, physics state or textures. |
| NM-09 | 1250 | no authored color | **CLOSED** | Round-8 source `Vertex::Color` → per-strand mean linear tint; width/colour/geometry persist in packet/reopen (G5 receipt, round43 G5-2 report). |
| NM-10 | 1250–51 | explicit MessyWavy heuristic root shift | **ACCEPTED LIMITATION** | Documented measured seat `MESSY_WAVY_SEAT_M` for MessyWavy; not claimed as authored root. |
| NM-11 | 1251–52 | library tiles are Persona’s own face/eye/teeth geometry in the clay view | **ACCEPTED LIMITATION** | Provenance/diagnostic note, not an identity-parity claim (board “Matched” text). |
| NM-12 | 1253–55 | all-parts diagnostic darkens eyes from overlapping opaque geometry; primary tile uses four-group subset | **ACCEPTED LIMITATION** | Diagnostic-specific limitation; later `is_eye` pass exists but no final G6 board; do not treat as final. |
| NM-13 | 1256–58 | no `.mhpkg` direct-render claim; DCC export required; board proves decoded DNA LOD0 only | **ACCEPTED LIMITATION** | No direct archive renderer claimed; G6 uses imported/decoded character path. Scope limitation remains explicit. |
| NM-14 | 1259–63 | visible head-shape differences; library bust vs MC Tina head-and-shoulders shell | **ACCEPTED LIMITATION** | Different framing/geometry provenance; not a pixel/identity-equivalence gate and no such equality is claimed. |
| NM-15 | 1264–65 | missing optional grooms/appearance not represented or inferred | **ACCEPTED LIMITATION** | No source content; not inferred or claimed. |

**Reading:** all 15 rows are classified — 4 CLOSED, 11 explicit ACCEPTED
LIMITATION. “Accepted limitation” here means carried in the G6 record, not
that the underlying G4/G5 gate failures are waived: G4-4 and G5-2/G5-3/G5-4
remain FAIL, and G6-1/G6-2/G6-3 remain FAIL. No G6 final claim.

**Root cause of G6-4 failure (round 45):** the not-matched block was written
in commit `1ef2b16ea` (2026-12-21 06:56 CST) before G3/G4/G5 evidence
existed; it was never re-audited. This table is that re-audit. Old counts of
resolved/remaining items should not be read as a G6 pass.
