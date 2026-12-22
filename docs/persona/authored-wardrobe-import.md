# Authored MetaHuman wardrobe in Persona

The local MC Tina study uses the exact Creator-evaluated runtime geometry for
her saved `vivi_tt101` top and `OA_ARCJ_SHORTS` in Black Denim. Creator's
preview assembler runs the resize Dataflow against Tina's own body and
returns new, transient outfit assets. The standalone cloth collections in
the package describe the original garment patterns. The two sources retain
matching render topology and UVs. All 17,304 ordered triangle index triples
match between the standalone collections and the evaluated outfit. UVs
match within 0.000000001.

The portable derivative appends two skinned nodes to the earlier Tina
lacrimal and strand-groom study. Both use the same 342-joint body skin.
Every original geometry buffer, accessor, material, joint, skin, facial
target, and source animation remains byte-for-byte. The new GLB digest
updates the two groom headers while preserving their full payloads. The
scene adds a one-second shoulder and thigh motion so Player can exercise
both garment attachments.

| Authored garment | Vertices | Triangles | UV sets | Weighted joints | Max influences | Max bind-position error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vivi_tt101` | 5,184 | 6,656 | 3 | 32 | 8 | 0.001674 mm |
| `OA_ARCJ_SHORTS` | 6,032 | 10,648 | 1 | 20 | 8 | 0.000432 mm |

The capture's reference skeleton matches all 342 named DCC body joints
within 0.002633 mm under the measured basis conversion. Cloth positions are
in centimeters. The assembled outfit basis maps `(x, y, z)` to
`(-x, z, y) * 0.01` meters in this fixture. The extracted source UV
coordinate data come from the same finished outfit as the weights; no
nearest-joint transfer or new garment sculpt enters the study.

The shorts' connected UV0 pins reference `BaseColor_Black_Denim`,
`Shorts_Normal`, and `Shorts_Roughness`. All three source PNGs are embedded
at their original 4096² dimensions. The top preview uses the manufacturer's
`Color1` and cotton normal map. Its full source graph blends cotton, knit,
fishnet, and seam treatments across three UV sets. Unreal's own glTF bake
completed with a 100% overlap warning on its chosen UV2. An independent,
non-overlapping bake UV is still needed for faithful flattening.

## Open the study

Open `Tina.persona.json` from the local study directory in Persona. To play
the bounded native cloth skinning comparison, open its portable project.

```sh
foreplay-player --scene '/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Persona.foreplay' --windowed
```

The matched front/profile captures sample rest and the same pose at 0.5 s.
Player's own draw path moves top vertices up to 7.56 mm and shorts vertices
up to 28.64 mm in scene units. Both settle back to the initial vertex
positions within 0.00005 mm at 1.0 s. The neutral, posed and recovered
series includes signed closest-body distance at each garment vertex,
triangle centroid, and edge midpoint. Shorts have zero samples deeper than
3 mm at all three times. The raw top has 148 rest and 149 posed centroids
deeper than 3 mm. The file records raw fit and uses the same body geometry
in Studio and Player.

Creator supplies head and body coverage textures for the top with cull
0.10, keep 0.90, and up to 3 mm of shrink. Its body triangle helper culls
zero of 60,816 triangles on Tina's generated preview body. The maximum
body shrink computed by the source helper is 1.493 mm. The raw top has
signed body-surface samples down to −36.03 mm at rest. The unprocessed
body and top remain visible in the study wherever these surfaces cross.
Creator supplies no hide map for the shorts.

The source helper produced 3,248 hidden triangles across all sections of
the preview head. Direct correspondence to the DCC head skin's garment
coverage did not pass. The body's 32,334 source vertices match the DCC body
within 0.00221 mm, while the two triangulations share only two position-keyed
triangles at 0.1 mm quantization. A derived coverage transfer needs a
matched skin surface or verified UV correspondence. Live Chaos simulation
and garment parameter editing are outside this baked, skinned replay.

- [Local Persona document](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Tina.persona.json>)
- [Native Player pose](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Player Fit Pose - Front.png>)
- [Wardrobe and bind receipt](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Wardrobe Receipt.json>)
- [Player clearance receipt](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Player Clearance Receipt.json>)
- [Creator coverage receipt](</Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study/Source Coverage Receipt.json>)

## Reproduce the local conversion

Build and run the [Creator wardrobe probe](../../scripts/ue_persona_wardrobe_probe_src/README.md).
Use the capture with the [GLB adapter](../../scripts/attach_persona_dcc_wardrobe.py),
the pinned source GLB with its existing groom sidecars, and a local JSON
material recipe. The recipe supplies `name`, `source`, `sizes`, and
optionally `color`, `base_color`, `normal`, `roughness`, and
`roughness_map` for each item in `slots`. Image paths are recipe-relative.

```sh
python3 scripts/attach_persona_dcc_wardrobe.py SOURCE.glb creator-wardrobe.tsv materials.json NEW_DIR
```

The original study and a repeated adapter run produced identical GLB, groom
sidecars, and receipt bytes. Foreplay Player opened the portable scene and
completed one headless tick. Persona Studio opened the resulting document
through its regular source intake and rendered 20,000 authentic groom
curves, with all 68,005 strand roots validated against the source.
