# Persona character reference study

## Four editable characters

The four local Fab packages are unencrypted ZIP archives with stored members. Each has an editable UE 5.8 `MetaHumanCharacter`, a manifest, and a file list. The file lists and archive paths agree, and the sum of `.uasset` bytes equals the declared payload size for each package.

| Archive | UAssets | Payload bytes | Embedded 4K RGBA PNGs in the editable asset¹ | REA evidence |
| --- | ---: | ---: | ---: | --- |
| `halloween.mhpkg` | 1 | 443,820,531 | 4 | `ev_0196a50c295dc84d7c5f33172769dc4637858fdefcc58ed952f3403c908bf906` |
| `mc_tina.mhpkg` | 280 | 1,534,848,356 | 4 | `ev_c17ec9f5f6d6f5cd23de47685355316fb762dce8700fd1c65f6fa57f0c23bf98` |
| `mhc_nr.mhpkg` | 3 | 466,986,392 | 5 | `ev_85402afc5c7bdafb33aaa53bb23edf8d8c348b3c6c6246bd05aba44e47d187e6` |
| `skotukeda6.mhpkg` | 1 | 466,122,383 | 5 | `ev_450696db5d4aaa75ef0f0659e9b342997ec1bc1ae13ff571898845a15c3d936c` |

¹ Lower bound from complete PNG streams with verified chunk CRCs. Their material roles and other internal image encodings remain unresolved.

UE import and export records identified 98 texture assets, 95 material-related assets including function libraries and one subsurface profile, 10 skeletal meshes, six skeletons, six physics assets, three grooms, three groom bindings, three Chaos outfits, and three cloth assets in MC Tina. The pure-Rust UAsset summary parser in `foreplay-persona::mhpkg` now resolves all 280 members by root exported class; see the [MC Tina package anatomy](mhpkg-mc-tina.md) for the 22-class table and the exact DNA stream offsets. MHC_NR has two separate `Texture2D` assets, `Base4K` and `Normal4K`. MC Tina also carries separate pore-region and flow masks, directional pore normals, and skin material functions. These are evidence of layered material authoring. Persona's pore baker generates its own texture data.

### Unreal preview measurements

All four opened and registered for editing with the installed Unreal Editor 5.9 plugin in a temporary project. This preview test staged only the four editable character members. The local install logged missing optional wardrobe references and missing texture-synthesis data. The tests used NullRHI to measure the live skeletal mesh components.

| Character | Face LOD0 render vertices | Face LOD7 render vertices | Body LOD0 render vertices | Body LOD3 render vertices |
| --- | ---: | ---: | ---: | ---: |
| Halloween | 34,657 | 243 | 32,334 | 1,239 |
| skotukeda | 34,659 | 239 | 32,334 | 1,239 |
| MHC_NR | 34,659 | 243 | 32,334 | 1,239 |
| MC Tina | 34,657 | 243 | 32,334 | 1,239 |

The live meshes have eight face LODs and four body LODs despite their manifests declaring zero included LODs. The face has nine sections at LOD0 and four at LOD7. Render-vertex counts include attribute splits, so they are a separate measure from DNA position counts.

The package thumbnails offer clay and textured views of several identities. Their 256 × 256 resolution supports review of silhouettes and presentation. In the existing Persona portrait reviewed alongside them, the hairline and brows are heavily segmented and the bright eyes have conspicuous contrast. The preview code uses one imported character as the basis for multiple appearances, applies procedural facial motion to the head surface, and renders the eyes through a separate pass. Independent neutral faces, attachments driven by the same rig, and calibrated eye and groom look development are the most direct visual targets.

## OpenRigLogic measurements

Each editable character member includes two DNA-like prefixes whose following bytes differ from the standalone indexed stream layout. In MC Tina, two separate `DNA` class `.uasset` members contain valid big-endian, indexed DNA 2.8 streams. The signature is three bytes and the next two big-endian integers encode generation and version. An apparent `DNA\0` followed by two little-endian values is ambiguous at the byte level.

| Member basename | DNA byte offset | Indexed length | LODs | LOD0 positions | Joints | Raw controls | PSD entries | Animated maps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SKM_Face_DNA.uasset` | 2,136 | 11,046,526 | 8 | 33,845 | 870 | 263 | 545 | 82 |
| `SKM_NewMetaHumanCharacter_BodyMesh_DNA.uasset` | 2,238 | 4,563,067 | 4 | 30,455 | 342 | 176 | 0 | 0 |

These two members are nested under an outfit's dependencies. Their measurements apply to those rigs. The face rig has zero blendshape channels and still produces substantial pose-dependent changes. With OpenRigLogic 13.5.2, activating one raw control at a time yields these counts of output components that change by more than `1e-6` from neutral.

| Face control | LOD0 joint components | LOD7 joint components | Animated maps at LOD0 / LOD7 |
| --- | ---: | ---: | ---: |
| Jaw open | 3,120 | 89 | 2 / 0 |
| Left blink | 577 | 29 | 4 / 0 |
| Left mouth corner pull | 2,155 | 55 | 10 / 0 |

A believable expression spans facial deformation, eyes or teeth where applicable, and dynamic color or normal response. Which channels are active and how many survive a LOD transition should come from asset data. The previous `.mhpkg` checklist in `rea_ingest` relies on path names, signature matches, and fixed buffer-size assumptions. Use it only as a package estimate. The class-backed `foreplay-persona::mhpkg` inspector is the authoritative route; it reads ZIP64 central directories, UAsset import/export summaries, and the complete OpenRigLogic DNA layer table.

The upstream reader and solver were built at commit `994deb4aca3bd455729b4719b3e2ec91d0b83401`. These tools are MIT-licensed. Reusable asset permissions are specific to each input. The [OpenRigLogic license and scope](https://github.com/EpicGames/OpenRigLogic/issues/1), [Epic's DNA documentation](https://dev.epicgames.com/documentation/metahuman/metahuman-dna-rig-definition-and-rig-operation), and [Humanoit asset notices](https://github.com/azakhary/humanoit/blob/main/LICENSES.md) describe the relevant components.

## Persona implementation

- `PersonaMorphSpace` builds quantized controls from same-topology artist sculpts. Vertex masks keep regions such as eye rims or neck seams anchored. The resulting neutral positions are the input to expression and pose evaluation. The blend engine needs a library of original neutral faces and sculpts to demonstrate character diversity.
- `SkinPoreProfile` uses a seeded, oriented relief field to author matching tangent normals, roughness, and cavity. An optional region mask attenuates pore depth, and a supplied base SRMF map keeps the existing specular and flush data. The demo produces two 4K linear RGBA maps that use the existing Persona material texture slots.
- The [Rust DNA inspector](../../crates/foreplay-persona/src/dna_interchange.rs) validates the interchange layer table. The [OpenRigLogic reference driver](../../scripts/persona_riglogic_oracle.cpp) uses Epic's reader and measures evaluated output.

```sh
cargo test --locked -p foreplay-persona --all-targets
cargo run --locked -p foreplay-persona --example bake_skin_pores -- port_mounts/persona-pore-proof
cargo run --locked -p foreplay-persona --example inspect_dna -- /path/to/face.dna /path/to/body.dna
```

For a DCC export, pass the standalone files directly to both tools. For the audited MC Tina members, the table gives their byte ranges. In a local OpenRigLogic checkout, build the offline driver against the generated static library.

```sh
cmake -S "$OPENRIGLOGIC_SRC" -B "$OPENRIGLOGIC_BUILD" -DRL_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$OPENRIGLOGIC_BUILD" --target riglogic4
c++ -std=c++17 -O2 -I "$OPENRIGLOGIC_SRC/include" scripts/persona_riglogic_oracle.cpp \
  "$OPENRIGLOGIC_BUILD/libriglogic413_5_2.a" -o "$OPENRIGLOGIC_BUILD/persona_riglogic_oracle"
"$OPENRIGLOGIC_BUILD/persona_riglogic_oracle" /path/to/face.dna \
  CTRL_expressions.jawOpen CTRL_expressions.eyeBlinkL CTRL_expressions.mouthCornerPullL
```

## Character quality validation

Build one owned neutral topology with independent head and body identity controls, then fit eyelids, teeth, brows, scalp, and neck seam to its neutral and posed states. Author broad color variation and localized roughness, fine creasing, freckles, and pore flow as distinct layers. Meta's [Apache-2.0 Momentum Human Rig](https://github.com/facebookresearch/MHR) is a candidate base for body experiments. Humanoit's source can inform the workflow and its asset notices identify what can be redistributed.

Evaluate three or more independent identities in fixed-camera clay and shaded renders. Match focal length, test neutral, blink, smile and jaw open, and record eyelid contact, lip seal, neck seam error, LOD transition behavior, and frame cost. Add raking-light close-ups to review skin and groom behavior. The current receipts establish working asset probes and an original material swatch. Matched character renders, authored sculpt data, and measurements of visual or performance parity remain open.
