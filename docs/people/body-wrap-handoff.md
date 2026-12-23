# Body/wrap handoff — current state (2026-12-23 integration lane, late)

- Gate: `scripts/people/genny_body_gate.sh` → `docs/people/body-wrap-gate.{json,md}`.
  Six-reference, 7-view 2 mm silhouette IoU + exact both-direction surface distance,
  before/after (unwrapped → wrapped), JSON+MD, `--self-test`, clear missing-input errors.
- **Current wrapped presets (8-pass, keep_head + keep_hands, fit from scratch on the
  sculpted body) FAIL the full silhouette 0/6**: means 0.98503–0.99069, mins 0.97934–0.98906.
  Body-only (cut below 0.88×stature) 5/6 pass; Nicole min 0.98818. No pass is called green.
- Surface after wrap: symmetric mean 1.473–4.100 mm; worst tail Jason ref→ours p95 29.1 mm;
  Vicky/Mandy ~16.3–16.5 mm. High IoU does not hide these.
- Face: wrapped face-shape gate fails 5/6 (85.33–95.76 %); without the wrap 98.86–99.34 %.
  keep_head's whole-head move/grow is the suspect. The recorded 99.21–99.43 % is
  unreproducible at its own commit (bisect e1776f3d, Vicky RMS 1.224 vs 0.862 mm).
  Absolute facial height +1.75…+8.5 mm (wrap on).
- Wrap post-rebuild panic fixed, and the introitus is retained after the wrap:
  `add_rest_offsets` carries the pubic landmark by the mean anchor wrap displacement
  (pose-coupling 51efdd44), and female() re-registers y_pubis when the aperture ellipse
  falls outside the (raised-y_bot) sampled window. pelvic_verts Vicky 19679, Mandy
  19667, Nicole 19655, men 1876 (was 19481 = 121x161 with no hole for Vicky/Mandy).
  Rebuild falls back to the previous layer only if even the shifted build fails;
  body_wrap_check flags an empty (0-vertex) layer.
- New blocker: crotch resurfacing (corrected genital targets 10–79 mm inside current body).
- Details & exact commands: body-wrap-baseline.md, body-wrap-gate.md/json.
