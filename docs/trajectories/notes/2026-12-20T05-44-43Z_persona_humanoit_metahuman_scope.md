# 2026-12-20T05-44-43Z_persona_humanoit_metahuman_scope

- **Timestamp:** `2026-12-20T05:44:43Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-persona-architecture`
- **Verifier:** `PASS` via `Verify pinned checkout and installed Companion body/head/rig/DNA/map groups; cross-check Humanoit fitter, groom library, package split, official OpenRigLogic scope, and Tina look report.` (repaired=False)

## Task
Determine what Humanoit Editor and Companion already cover for Persona, and what MetaHuman still contributes.

## Context
Compared official Humanoit and Epic documentation with the local Humanoit checkout and installed Companion package and the MC Tina report.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Distinguish public authoring implementation, the locally prepared source-dependent rig data, and optional asset inputs.
**Action:**
```
Read Humanoit docs/companion.md, docs/packages.md and LICENSES.md and check src/conform, src/hair-studio, src/automation and Companion converters in the local checkout.
```
**Observation:**
```
Checkout 29ef3b4. The installed character-5.9 package has groups body, dna, head, maps, rig, sources. Humanoit authors editable fits, grooming, optics, teeth, wardrobe and operations. The main character package prepares pinned Epic inputs. License notices identify code, three Soft Porcelain maps, and separately covered asset data.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Identify the remaining reasons to use the original MetaHuman ecosystem once the authoring tools are understood.
**Action:**
```
Read docs/persona/mhpkg-mc-tina.md, the Persona Humanoit workflow inventory and Epic's OpenRigLogic ecosystem compatibility notes.
```
**Observation:**
```
Shipped Tina data can independently validate rig animation and material/look parity. OpenRigLogic supports imported character DNA while the normal DCC export omits hair and clothing. The appropriate boundary is Humanoit as the authoring reference, Tina and Unreal as validation, and Persona/Tripo assets as the native workflow.
```

## Verifier Notes
Read-only architecture comparison. No implementation or assets changed.
