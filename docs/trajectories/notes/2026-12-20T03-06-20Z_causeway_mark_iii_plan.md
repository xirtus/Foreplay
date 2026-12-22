# 2026-12-20T03-06-20Z_causeway_mark_iii_plan

- **Timestamp:** `2026-12-20T03:06:20Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-vehicle-design`
- **Verifier:** `PASS` via `python3 - (Markdown verifier heredoc checking local links, anchors, whitespace, five Decimal conversions, four repository pins and capture requirements)` (repaired=False)

## Task
Prepare and review a plan and Astra 6.3 handoff before calling the agent. Study the 1969 Mark III and modular Blender workflows, make it the proposed successor to the Habana, and define wet/dry Causeway and vehicle damage verification.

## Context
Foreplay engine and native Causeway Fernbank showcase. This was a planning pass. The user requested review before agent activation.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Ford documents identify the exact body and establish the hardpoints that photo fitting can rely on.
**Action:**
```
Open Ford 1969 sales brochure, Wixom assembly account, Bring a Trailer lot 146893, Ford shop manual catalog and Ford April 1969 Shop Tips. Scan local pages with pdftoppm -f 14 -l 14 and pdftoppm -f 30 -l 30.
```
**Observation:**
```
First curl returned HTTP 406. A Python urllib GET with a browser user agent downloaded both PDFs. pdftotext was unavailable, so both relevant pages were rendered and visually inspected. Ford's Mark III column reads 117.2 in wheelbase, 216.1 in length, 79.4 in width, 52.9 in loaded height, 62.0 in front and rear tread, and 8.55 x 15 tires. Shop Tips page 30 shows an original chassis drawing for the Sure-Track system. Wixom documents the separate frame.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The external projects supply authoring and verification examples. Foreplay already supplies the initial integration contracts.
**Action:**
```
Query the GitHub repository, default-branch commit and recursive tree endpoints for blender-vehicles, Fastback-GT, BlenderCLI and CarsGenerator. Read the stable showcase driving-physics.md and search for step_120hz_causal, CausalFootprintSampling, WorldQuery and CoachworkCrushRig.
```
**Observation:**
```
Pinned revisions 7298506, d1ed1ae, 516734b and fb6504d. GitHub reports GPL-3.0 for the first, third and fourth repositories and no detected license for Fastback-GT. The shared vehicle contains Gaussian footprint sampling and the current showcase uses RaycastVehicle. WorldQuery::ground_below returns height. The plan specifies support-aware adapter tests before runtime cutover.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** The blockout review establishes vehicle fidelity before detailed mesh work. A shared car with separate factory-reference and Causeway presets allows comparison without conflating assumptions.
**Action:**
```
Add docs/design/causeway-modular-vehicle-plan.md and docs/design/causeway-astra63-vehicle-brief.md. Add the measured geometry baseline, source audit, parts contract, staged integration and wet/dry capture matrix.
```
**Observation:**
```
Both Markdown deliverables are present and cross-link. The brief includes four fixed source revisions and explicit modeling, native runtime, damage and capture gates. Agent activation and new vehicle implementation remain pending user review.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Document checks verify the actual deliverable and leave runtime acceptance to the future implementation.
**Action:**
```
Run python3 - with the documentation verifier heredoc. Check Markdown local links and anchors, whitespace, five inch-to-mm Decimal conversions, four pinned GitHub tree URLs and the required test matrix entries.
```
**Observation:**
```
Both files passed local link, anchor and whitespace checks. Five dimensions, four repository pins and required capture cases passed. No runtime tests were run in this planning pass.
```

## Verifier Notes
Observed exit code 0 after the final edits to both Markdown files. The earlier source-download and PDF inspection fallback was independent of this verifier.
