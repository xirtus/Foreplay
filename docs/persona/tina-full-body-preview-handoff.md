# Tina full-body preview handoff

The reported image decodes pixel-for-pixel to the saved Round 8 `mc-tina-full-body-textured-board.png`. That board compares raw head and body textures over a diagnostic assembly. Its standalone cloth surfaces use the groom coordinate conversion, which turns the garments sideways. The hair curves have no verified scalp binding in that board. The mixed clay and textured panels exercise map selection and use clay eye surfaces. They're useful for isolating import inputs and omit the assembled character's fit and appearance.

Round 9 corrects the outfit coordinate basis and UV0 selection in the diagnostic renderer. Its garment-material study writes `mc-tina-outfit-material-diagnostic-board.png` and `mc-tina-outfit-material-diagnostic.png` so it leaves the original textured comparison intact. The garment diagnostic still uses the standalone cloth pattern input.

## Assembled preview

Use the local **MC Tina - Persona Wardrobe Fit Study** and open its pinned `Tina.persona.json` in the native renderer. This route uses the Creator-exported head and body with shared binds, two authored eye bakes, the Vivi and ARCJ evaluated garments, and the source scalp binding for MessyWavy. Keep the source document, GLB and groom sidecars together.

```sh
target/debug/foreplay-editor --persona-source "$study/Tina.persona.json" "$output/Authored - Front.png" front
target/debug/foreplay-editor --persona-source "$study/Tina.persona.json" "$output/Authored - Profile.png" profile
```

Compare both views for the neck seam, iris appearance, scalp coverage and garment silhouette. This source has official eye base colors and authored skin albedo. Neck alignment and groom binding have separate rig and pose receipts. The selected shorts passed the earlier 3 mm clearance check. The evaluated top still has localized body penetration and needs a separate fit gate across rest and the wardrobe clip. Keep that work in a derivative project so the authored export stays available for comparison.

Fresh native front and profile captures reproduced the archived assembled renders byte-for-byte. Both use four meshes, two skins and three animation clips. The groom document validates 68,005 pinned roots and the source preview draws 20,000 curves. The neckline, hairline and both shorts legs read continuously in the new views. The baseline showed stippled fabric and bright irises. The independent material check matched the decoded denim color, normal and roughness maps and the cotton normal to their embedded wardrobe images. [Native material audit](../trajectories/notes/2026-12-21T01-50-42Z_persona_tina_textured_board_audit.md)

## Upper strap fit study

The local **MC Tina - Persona Upper Strap Fit Study** is a self-contained sibling of the authored wardrobe project. Open its `Tina.persona.json` for a shaded Studio capture or `Persona.foreplay` for the wardrobe fit clip. The derivative modifies only the top's positions and normals. The native body and shorts were byte-identical at rest, in the fit pose and on return. The top retained orientation for all 6,656 triangles.

| Player measurement | Authored rest | Fitted rest | Authored fit pose | Fitted fit pose |
| --- | ---: | ---: | ---: | ---: |
| Deepest top triangle centroid | −36.03 mm | −6.42 mm | −35.95 mm | −6.87 mm |
| Top centroids deeper than 3 mm | 148 | 30 | 149 | 31 |
| Body/top triangle overlap pairs | 675 | 669 | 675 | 666 |

The remaining overlaps and signed depths leave the 3 mm fit gate open. The sibling includes before-and-after clearance receipts, native Player captures, and shaded Studio views in `Studio - Full Front and Profile.png`. [Upper strap fit notes](tina-upper-strap-fit.md)

The newer **MC Tina - Persona Top Contact Study** uses the joined head and body for clearance classification and measures triangle intersections against the unmodified native surfaces. Its top cleared all 121 frame samples at 120 Hz in the wardrobe clip. The nine signed checks measured at least 0.25 mm of clearance. The earlier numbers above are body-only nearest-normal estimates for the previous study. [Whole-surface contact fit](tina-upper-strap-fit.md#whole-surface-contact-fit)

## Opaque material filtering

The native source renderer now generates material mip levels on the GPU for opaque base color, normal and packed material data. Color is averaged in linear light, and the sampled normal is normalized by the existing material shader. Odd dimensions retain their edge texels. Alpha-tested and blended surfaces retain their existing coverage path.

Matched Metal captures use the same pinned strap-study revision, geometry and camera in both builds. The luma measurements are mean absolute four-neighbor Laplacian in fixed interior fabric regions, in 8-bit units. The local **MC Tina - Persona Material Filtering Study** has both captures and the exact sampling boxes in `Verification.json`.

| Region | Before | Filtered |
| --- | ---: | ---: |
| Front, top | 12.26 | 0.98 |
| Front, shorts | 53.47 | 4.31 |
| Profile, top | 6.91 | 3.18 |
| Profile, shorts | 51.08 | 5.45 |

The filter resolves the speckle in those regions at full-body distance. The top still needs wardrobe-specific material response and testing in other poses. The eye highlight remains visibly bright.

[SuperPersona assembly handoff on Foreplay #4](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7898931419) · [Measured fabric follow-up](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7899213891)
