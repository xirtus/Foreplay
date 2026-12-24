# Lane-3 flank-fade cleanup (2026-12-24)

Base: codex/genny-vulva-gemini-complete @ 28ebe2a4 (all gates green, visual NO-GO).

Root cause of horizontal lower-wing dark bars (per vulva-lower-bars lane): the
Lane-3 `glans_flank` deltoid, not the bottom `vv` window. The field:
  0.0032h * smoothstep(0.0015,0.0065,ax) * (1-smoothstep(0.0090,0.0160,ax))
          * t-window
saturates laterally and creates a ~9.1mm horizontal trough.

Tried: narrow both ramp and fade (0.0015..0.0044 ramp, 0.0055..0.0060 fade) —
fail row-max + minora (too narrow). Sweep:
  0.0090..0.0120 fade -> 22/22 mesh pass
  0.0065..0.0100 fade -> FAIL clit row max
  0.0090..0.0140 fade -> 22/22 mesh pass
Chosen: keep ramp, shorten outer fade to 0.0090..0.0120.

Kept result: vulva_mesh_measure 22/22, depth3, people30, pose2, perineum8,
occlusion3, seam1, crotch4. Visual: front bar shorter / lighter; surrounding
plate and faceted hood remain -> still NO-GO.
