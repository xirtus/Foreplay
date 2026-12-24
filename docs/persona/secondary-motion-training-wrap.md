# Loose training wrap contact fixture

The loose training wrap has its own lofted shell, flared hem, waistband, UVs and materials. Its cooker starts with the bare MHR v1.2.2 LOD 1 character and appends 798 garment vertices and 1,456 triangles. The original body binary prefix stays byte-identical. The fitted studio shorts are a separate garment and are absent from the wrap cooker input. Keep the MHR license with local derivatives. [MHR starter](mhr-native-starter.md) · [Wrap cooker](../../scripts/cook_persona_mhr_training_wrap.py)

The rear contact patch uses 71 cloth particles, 108 triangles, 32 pinned boundary particles, six material aliases and 55 skin probes. The neutral probe gaps span 16.047–33.531 mm. The held-out compression take uses a 20 mm authored depth and 32 mm spread. Its largest actual neutral-space morph displacement is 19.504 mm. It moves 39 cloth vertices and leaves the pinned vertices unchanged.

## Held-out Right reach

The uncompressed whole-wrap Blender check sampled 121 poses and 912 imported garment vertices per pose, including duplicated material-boundary vertices. The minimum signed garment-to-body gap was 0.273 mm. The separately measured rear patch had a minimum gap of 16.047 mm across 2,904 source skin samples.

Foreplay then played the right reach clip and compression take together for 360 ticks. It checked the rendered skin against the actual garment triangles in the contact patch.

| Measurement | Auto | Spring |
| --- | --- | --- |
| Minimum sampled rendered gap | 7.872 mm | 5.617 mm |
| First-percentile sampled rendered gap | 7.873 mm | 5.669 mm |
| Sampled rendered overlap, p99 and maximum | 0 mm | 0 mm |
| Active contact ticks | 89 | 0 |
| Maximum material alias error | 0 mm | 0 mm |
| Maximum pinned particle error | 0 mm | — |
| Cage rollbacks | 0 | — |

The auto tier measured a peak normal impulse of 13.0 µN·s and had zero active contacts in the final frame. In the final Apple M5 run, its advance p95 was 1.048 ms and draw preparation p95 was 9.626 ms. This fixture qualifies the original wrap on Right reach and on the stated local compression. In Planted squat its rigid pelvis-driven upper shell and waistband crossed the body. The whole-wrap test measured 43.524 mm worst overlap and 111 of 121 poses with overlap above 0.5 mm. The separate squat-fitted variant below addresses this motion.

## Reproduce

Set `MHR_SOURCE` to the bare `MHR Full Body Starter.glb` and `OUTPUT` to a fresh directory. Use local binaries for `persona-sculpt`, `super-persona`, and `persona_garment_benchmark`.

```sh
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_mhr_training_wrap.py -- \
  "$MHR_SOURCE" "$OUTPUT/MHR Training Wrap.glb"
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_mhr_reciprocal_garment.py -- \
  "$OUTPUT/MHR Training Wrap.glb" "$OUTPUT/MHR Loose Wrap Profile.json" \
  --sample-pinned-skin --garment-node 'Original loose training wrap' \
  --follow-rate 68 --stretch-compliance 0.040
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_mhr_reciprocal_fit.py -- \
  "$OUTPUT/MHR Training Wrap.glb" "$OUTPUT/MHR Loose Wrap Profile.json" \
  --clip 'Right reach' --whole-garment
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_mhr_garment_compression.py -- \
  "$OUTPUT/MHR Training Wrap.glb" "$OUTPUT/MHR Loose Wrap Profile.json" \
  "$OUTPUT/MHR Wrap Squeeze Source.glb" "$OUTPUT/Wrap Compression Take.json" \
  --depth-mm 20 --spread-mm 32
persona-sculpt tissue-attach "$OUTPUT/MHR Wrap Squeeze Source.glb" \
  "$OUTPUT/MHR Loose Wrap Profile.json" "$OUTPUT/MHR Reciprocal Training Wrap.glb"
super-persona create-character "$OUTPUT/MHR Training Wrap.persona.json" \
  "$OUTPUT/MHR Reciprocal Training Wrap.glb" persona 'Original loose training wrap'
```

Create `Wrap Right reach.fscn` beside the assets using the SHA-256 of `Wrap Compression Take.json`. The fixture take used `f6cfa683c2da9857a5d4fd497ac57f1a7827fa949e6e4d396199193bbcde46c0`.

```ini
[foreplay_scene name="Loose training wrap · Right reach" format=1]

[node id="1:1" name="MHR clothed character" type="MeshInstance3D" groups=["persona"]]
persona_document = "MHR Training Wrap.persona.json"
persona_document_revision = 0
persona_tissue_quality = "auto"
persona_clip = "Right reach"
persona_clip_loop = false
persona_take = "Wrap Compression Take.json"
persona_take_sha256 = "f6cfa683c2da9857a5d4fd497ac57f1a7827fa949e6e4d396199193bbcde46c0"
persona_take_loop = false
position = Vec3(0.0, 0.84, 0.0)
scale = Vec3(1.7, 1.7, 1.7)
```

```sh
persona_garment_benchmark "$OUTPUT/Wrap Right reach.fscn" 360
```

## Squat-fitted variant

The posed body sweep showed that the waistband, which originally followed only the pelvis, accounted for the worst interference. Widening the lower shell alone left the 43.524 mm worst overlap unchanged. Moving the rigid waistband to the lower spine and grading the shell skin weights to the pelvis reduced the worst overlap to 5.766 mm before geometry correction.

The fitter then sampled the actual skinned body over 121 Planted squat poses and expanded 262 original garment points by at most 9.996 mm. It used the squat alone to fit the shape. The subsequent Blender test sampled 121 poses each for Planted squat and the held-out Right reach, with whole-outfit minimum gaps of 3.636 mm and 3.799 mm respectively and zero penetrating vertex samples in either clip. [Squat fit cooker](../../scripts/cook_persona_mhr_wrap_squat_fit.py)

The separately pinned fitted wrap used the same 20 mm compression take on Planted squat for 360 Player ticks. The auto tier had 185 active contact ticks, a peak normal impulse of 0.545 mN·s, and a minimum sampled rendered gap of 7.833 mm at the rear patch. The spring tier reached 0.623 mm of overlap there. The auto tier recorded zero sampled overlap, pin drift, seam error or rollbacks, with zero contacts remaining at the final frame. The whole-garment figures cover clip playback before the pressure take. The runtime figures cover the compressed rear patch.

```sh
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_mhr_wrap_squat_fit.py -- \
  "$OUTPUT/MHR Training Wrap.glb" "$OUTPUT/MHR Squat Fit Wrap.glb" --verify
```

Use `MHR Squat Fit Wrap.glb` as the shared input to the same contact-profile and compression cookers. Attach the cooked profile to a distinct GLB and pin the new source in its own character document. Set `persona_clip` to `Planted squat` for the compressed native comparison.
