# Vulva surface pass 13 — final review, taper trial rejected, accepted-state gallery

**Mode:** ENGINE R&D, procedural only. Base `2602736d` (pass 12, merged).
**No code change committed:** the pass-13 taper trial was reverted; accepted
code state remains `2602736d`.

## Visual/shape review vs the measured reference envelope

Reference Vicky/Mandy (pass-10 audit): clitoral complex 6.5×13.9‰ H,
labia minora side 4.5×4.6‰, majora side ~19.7×33‰.

Accepted-state numeric gates:
- constant-envelope target gate: **6.8×13.66‰** (stays within ±0.8‰ of ref);
- independent built-mesh relief gate: **3.2×12.7‰** (5.36×21.1 mm, aspect 4.0;
  the high-relief core remaining after top softening);
- minora **5.6‰** (2×0.0028 h), majora **15.6‰** side / 2.4‰ inner gap;
- introitus 6.3×4.0‰ through-hole; coupling rim/skin 0.8641 (<0.95).

## Taper trial (failed, reverted)

Goal: let the two lateral arcs taper into thin hood legs without changing
the envelope. Tried a band-width taper
`side_taper = 1 − 0.45·smoothstep(0.55, 1.45, |hang_angle|)`
(1 at the top, 0.55 at the sides) and raised `CLIT_HOOD_RX_H` .0027→.00295
to keep the constant width at 6.8‰ (height unchanged 13.66‰).

Result: **no visible silhouette change** in the zoom crop — the raised
lateral "wings" are the support extent itself, not band thickness. Reverted
the taper + rx change; no code kept from pass 13.

## Accepted state (2602736d) — gallery

Natural-scale / study renders are `docs/people/figures/vulva/p12-*.png`
(the accepted pass-12 output).  Pass 13 did not produce a new accepted
render set.

- [neutral close-up](figures/vulva/p12-neutral-closeup.png)
- [open close-up](figures/vulva/p12-open-closeup.png)
- [neutral under](figures/vulva/p12-neutral-under.png)
- [open three-quarter](figures/vulva/p12-open-three_quarter.png)
- [measured-reference per-mille overlay](figures/vulva/p10-audit-overlay.svg)

### Accepted top-level state

| item | accepted value |
|---|---|
| introitus aperture | 6.3×4.0‰ real cut, first ring = tet ring (h-scaled) |
| rim / skin coupling | 0.8641 (<0.95), full band 0.9570 |
| clitoral envelope | 6.8×13.66‰ (target 6.5×13.9) |
| independent clit relief core | 3.2×12.7‰ aspect 4.0 |
| labia minora span | 5.6‰ (ref 4.5) |
| labia majora side/gap | 15.6‰ / 2.4‰ (ref 19.7, meet) |
| test suite | people 25/25, coupling pass, opening 5/5, anatomy 4/4 |

### Known unresolved (not structural in this pass)

1. The tall elliptical hood still reads as two raised lateral arcs at extreme
   zoom — the exact feature named "wings"; NOT fixed by top-amplitude or
   lateral-band taper trials.
2. Introitus is an open 6.3×4.0‰ through-hole (deliberate feature) whereas
   the reference neutral state is a closed slit.
3. Collar facets / bright cap (pass-8 tint diagnostics: part of throat
   lining, still not isolated).
4. Undercut (pass-9 cat-ear attempt reverted) and anus (pass-7 rejected,
   paused) remain absent.
5. No independent built-mesh minora measurement (minora merge with majora
   in the residual map); the 5.6‰ value is from the dimensional constant gate.

Per lead: stop structural changes here and hold this as the pass-12/13
accepted state for review. Body/face untouched; no anus/undercut.
