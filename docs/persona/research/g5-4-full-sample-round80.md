# G5-4 — full 1000-strand sample + eyes/teeth/cartilage surfaces (round 80)

**Status: same frozen contract passes after the same 0.25 mm fit, with the
restored 1000-strand sample and all Head primitives included. Still a
normal-sign geometry proxy, not G5-4 pass.**

Changes vs round 79: `strands_at_pose(..., 1000)` (restored; 44,838 control
points vs 4,515) and contact surface adds Head primitives 1–6 (teeth,
eyeLeft, eyeRight, cartilage, eyeEdge, eyeshell) in addition to head skin +
body. Surface triangle count grew (printed by test; head 7 primitives).
Test `cargo test -p foreplay-editor --lib hair_contact_probe` → **3 passed, 0
failed** (273 filtered, 139.83 s).

## Every state, before → after (same thresholds, margin 0.25 mm)

| state | points | deep>0.5mm | worst mm | root max mm | cloth deep | cloth worst mm | after: deep / worst / root / cloth deep / cloth worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| rest | 44,838 | 66 (0.147 %) | −5.2817 | 0.3045 | 134 | −1.7240 | 0 / +0.1917 / 0.0001 / 0 / +0.2485 |
| pose9 | 44,838 | 66 (0.147 %) | −5.2823 | 0.3045 | 134 | −1.7240 | 0 / +0.1917 / 0.0001 / 0 / +0.2485 |
| neck clip | 44,838 | 66 (0.147 %) | −5.2816 | 0.2909 | 135 | −1.7240 | 0 / +0.1916 / 0.0001 / 0 / +0.2485 |

Root normal flips 11/1000 (sign-proxy error indicator). Fit cost rest:
hair 124 points pushed (0.277 %), max push 5.5317 mm; cloth 459 vertices
(4.092 %), max push 1.9740 mm. Pose9 max hair push 5.5323 mm, neck 5.5316 mm.
After fit all values remain ≥ +0.19 mm clearance; no hair point is inside
by >0.5 mm and root anchors snap to 0.0001 mm.

The deeper worst values come from the added teeth/eyes/cartilage geometry and
the restored 1000-curve sample, not from a threshold change. The predeclared
contract is identical to round 77.

## Not done
- No persisted/applied correction receipt yet (remains in-memory).
- No LOD-tier or posed-LOD contact check.
- No parity/watertight classification; no combined hair+cloth pair; surface
  still excludes other non-Head meshes.
- G5-4 remains FAIL.

## Persisted correction receipt (round 80)

`docs/persona/research/g5-4-contact-correction-receipt-round80.json`
(212,710 B, sha256 `10401870…`) is written by the rest-correction test:
`margin_mm: 0.25`, **124 hair point offsets**, **1,000 root offsets**
(including 1 zero), **459 cloth vertex offsets** — per-point `offset_m`
vectors. The test reloads the JSON and asserts the three counts match the
in-memory fit (124/1000/459). This is a persisted receipt and reload check
only; `runtime` does not yet consume it, and the authored GLB/groom assets are
unchanged. Receipt offsets are relative to the 1000-uniform-sample/asset
order, so consumption must use the same index ordering.
