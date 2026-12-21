# Tina’s full-body diagnostic and upper-strap fit

The earlier DeepSeek comparison used the `persona_mc_tina_clay` renderer example. The local 2×2 followers board has SHA-256 `aed9bee55661ab495902219b925c184cf1f038ee66b7417cf140fa2beef565d1`. Its lower-left tile is pixel-identical to the standalone textured guide render. Its lower-right tile is pixel-identical to the standalone textured render with 68,005 strands. Both use separate raw face and body meshes and static cloth collection overlays. The isolated top and shorts renders show complete garments. The body hides areas where the raw cloth crosses it. The historical groom applied a 138.2 mm downward shift and synthetic widths. Round 8 removed that shift and used the source strand attributes. Those comparisons still use the standalone garment arrays. [Board provenance](../../port_mounts/persona-tina-top-repair/Legacy%20Board%20Pixel%20Provenance.json) · [Renderer example](../../crates/foreplay-render/examples/persona_mc_tina_clay.rs)

The authored wardrobe study uses Tina's official DCC head and body with Creator-resized, skinned garments and a bound groom. Its profiler found the deepest selected-top intersections at both upper-back strap roots, around 80 mm to either side of center, 1.415 m high, and 83 mm behind the scene origin. The original depth readings reproduced byte-for-byte when the existing Player capture and Blender profiler were rerun. [Wardrobe import](authored-wardrobe-import.md)

The local upper-strap study applies a smooth symmetric offset to the existing `vivi_tt101` top. The largest offset is 21.976 mm, and 317 of 5,184 points move by more than 0.5 mm. Only the top’s positions, derived normals, and position bounds changed. Its indices, three UV channels, skin weights, animation tracks, and materials remain byte-identical. The head, body, shorts, and groom payloads also remain byte-identical. The groom headers were repinned to the new GLB digest.

| Native measurement | Original rest | Adjusted rest | Original at 0.5 s | Adjusted at 0.5 s |
| --- | ---: | ---: | ---: | ---: |
| Deepest top vertex | −31.67 mm | −7.84 mm | −36.74 mm | −9.26 mm |
| Deepest top triangle centroid | −36.03 mm | −6.42 mm | −35.95 mm | −6.87 mm |
| Centroids deeper than 3 mm | 148 | 30 | 149 | 31 |
| Edge midpoints deeper than 3 mm | 443 | 76 | 444 | 77 |
| Body/top triangle overlap pairs | 675 | 669 | 675 | 666 |

All 6,656 top triangles retained their orientation, with a minimum rest-to-adjusted normal dot of 0.969 and area ratios from 0.921 to 1.313. Native body and shorts draw meshes matched across both projects at every sampled time. The adjusted top returned to neutral within 0.000030 mm at the end of the clip. Both the local derivative and its relocated copy completed a headless tick in Player. The wardrobe-only front and profile captures use fixed cameras and the native Metal draw path.

The adjustment reduces depth substantially and leaves some intersections at rest and in the clip. A source-matched coverage transfer or further validated drape work remains open.

- [Open the local Persona document](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Upper Strap Fit Study/Tina.persona.json>)
- [Open the local Player project](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Upper Strap Fit Study/Persona.foreplay>)
- [Native adjusted profile](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Upper Strap Fit Study/Player Rest - Profile.png>) and [original profile](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Upper Strap Fit Study/Original Player Rest - Profile.png>)
- [Native clearance receipt](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Upper Strap Fit Study/Player Clearance Receipt.json>) and [triangle checks](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Upper Strap Fit Study/Native Shape Receipt.json>)

## Whole-surface contact fit

The body-only estimate above used nearest normals on an open neck boundary. The complete audit uses the native draw meshes from both head and body. It welds their coincident UV splits and pairs 92 neck-boundary vertices in the interior classifier. The largest pairing gap over the nine signed checks was 0.001446 mm. It measures surface distances and triangle overlaps on the original, unwelded triangles.

A smooth rest-space field fitted the top at rest and mid-clip. A second pass included both skin meshes. The source and derivative keep the same skin weights, triangle indices, three UV sets, materials and pose clip. The face, body, shorts and both bound groom payloads match their original data. Only the top’s vertex positions, derived normals and position bounds changed.

| Native Player verification | Original Creator fit | Whole-surface fit |
| --- | ---: | ---: |
| Head and body overlap pairs per frame, 121 samples at 120 Hz | 852–856 | 0 |
| Worst signed sample across nine poses, 31,808 samples per pose | −1.77 mm | +0.25 mm |

All 6,656 top triangles retained orientation at every sampled pose. The minimum normal dot against the original posed triangles is 0.969, and area ratios range from 0.811 to 1.312. The full source project opened and played 121 ticks after relocation. The pinned Studio render shows the filtered outfit and original eyes and hair. Other poses, cloth dynamics, and faithful baking of the top’s material layers remain open.

The [Player capture source and receipts](../../port_mounts/persona-tina-whole-skin-fit/) record world-space mesh draws in the order head, body, top and shorts. Extract `Player Draw Frames.tar.zst` into a new folder to recover the SHA-verified `Baseline` and `Fitted` captures. Compare them with Blender and require clearance on the candidate.

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_wardrobe_clearance.py -- \
  Baseline Fitted NEW_CONTACT_RECEIPT.json --overlaps-only --require-clear
```

For the signed test, omit `--overlaps-only` and pass `--frame` for each of the nine times in milliseconds. [Persona project](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Top Contact Study/Tina.persona.json>) · [Studio views](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Top Contact Study/Studio - Front and Profile.png>)
