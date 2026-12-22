# Skin map provenance for the local Persona cast

The three characters still use their original Tripo UV layouts. Their currently bound color, normal and roughness image blobs match the corresponding earlier material exports exactly. A fresh scratch replay of the historical cook also reproduced all nine encoded images byte for byte. The local Petite 01 donor provides a 4096 × 2048 color atlas, packed roughness atlas and normal atlas. These are baked **Character surface** material images, at GLB textures 8, 7 and 9. The historical cook cropped a 96 × 96 donor region for fine detail. The entire source and cast GLBs remain untouched by this audit.

| Character | What the current skin contains | What the earlier masks prove |
| --- | --- | --- |
| Lean Athletic Woman | Original Tripo base color with a small repeated Petite detail contribution, fitted eye paint, donor roughness blended into the original green channel, and donor detail added to the existing normal map. | 8,614,326 guarded color and normal texels per map and 2,149,244 guarded roughness texels match their original RGB exactly. The painted eye cores cover 3,376 color texels. |
| Bodybuilder Woman | The same type of Tripo base color and Petite microdetail blend, with the character's own historical guard and eye apertures. | 11,325,931 guarded color and normal texels per map and 2,829,075 guarded roughness texels match their original RGB exactly. The painted eye cores cover 1,031 color texels. |
| Pregnant Woman | Petite color sampled through the fitted geometry and baked back onto the original Tripo UVs. The cook applies the Petite detail patch and eye paint. It replaces the original baked grid normal and roughness with a generated neutral normal basis plus donor detail and donor-derived roughness. The result uses three 2048 × 2048 maps. | The 1,149,605 guard pixels per map mark atlas coverage. The 521 color texels in the painted eye cores are an aperture mask. There is no check that preserves original face or outfit pixels in this bake. |

The Lean and Bodybuilder guard polygons project coarse body bounds into atlas space. They exclude protected triangles and unused atlas texels, then feather the allowed region. Their counts include unused space and cannot establish that every garment boundary is correct. Eyes have aperture masks and separate grafted gaze geometry. The body material has no independent face, brow, lip, hairline, nail or garment segmentation. The current two clothed casts retain the photographed face colors apart from small donor detail and the eye work. Pregnant Woman's face geometry is retained, while the spatially transferred albedo also replaces original facial color.

## Exact local donor inputs

- Petite 01 provides the three baked material maps used by the earlier cook. The receipt records the embedded image hashes and their bindings so that a matching filename alone is insufficient.
- The installed Humanoit Soft Porcelain package provides separate 2048 × 2048 color, grayscale and normal tiles. Their installed SHA-256 values match the three pinned content records. Humanoit's tile shader projects these over an undeformed surface and gates the effect by the model's own skin features. [Package content pins](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/services/pack-files.json#L236-L250) · [Tile shader](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/skin/library.js)
- Companion also has the source-topology `epic.skin` and `epic.ao` buffers. Humanoit reads `epic.skin` as two optical attributes per welded source vertex. Its own skin feature gate and makeup masks are evaluated against its own character coordinates. The current Tripo atlases have no equivalent semantic map supplied by those files. [Skin attribute and feature gate](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/skin/material.js#L12-L24) · [Makeup masks](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/portrait/paint-skin.js)

## Protected texture test

The read-only audit uses the genuine installed Porcelain color texture on a crop of the Lean model's current albedo. It derives a conservative mask from 57 exposed forearm triangles, excludes all atlas overlap with other triangles, intersects the historical protections and erodes the result by 12 pixels. A small donor detail term changes 32,369 of the 72,226 permitted pixels by at most six RGB levels. All 16,704,990 protected pixels match the current map exactly. The result is a local PNG crop and mask. The audit verifies the source and cast file digests after the test.

For a full-body layer, first rasterize reviewed UV masks for exposed body skin, garments and facial features onto each target. Make any ambiguous overlap protected. Keep the base color and the original detail under the mask as independent layers. The existing fitted correspondence can supply a per-region Petite color candidate under only the confirmed skin mask. Match its low-frequency tone to each character before adding donor detail. Apply roughness to the green channel and compose normals in the receiving tangent frame. Compare the protected pixels at original map resolutions and use front, profile and close-up sign-off before publishing a separate material revision.

```sh
uv run --offline --with numpy --with pillow python scripts/audit-persona-cast-skin.py \
  "$persona_root" "$historical_masks" "$companion_library" "$new_audit_dir"
```

The historical masks directory contains `lean/texture-guard.npz`, `builder/texture-guard.npz` and `pregnant/texture-guard.npz` from the original local cook. The Persona root supplies the original Tripo GLBs, the earlier material derivatives and the current catalog variants. The Companion library directory supplies its installed digest-addressed tiles. Keep the receipt and crops alongside the local source evidence.
