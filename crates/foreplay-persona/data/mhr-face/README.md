# MHR bust basis

`bust.pfb` contains a cropped LOD0 neutral bust, triangle indices, eight neutral shape directions, and seven expression directions derived from the [Momentum Human Rig v1.2.2 release](https://github.com/facebookresearch/MHR/releases/tag/v1.2.2), `assets/lod0.fbx`. Copyright Meta Platforms, Inc. and affiliates. The adapted basis retains the [Apache 2.0 license](LICENSE-MHR.txt) supplied in the release archive.

Foreplay's changes crop the body to the portrait bust, rotate the data into its Y-up frame, remove unused shape directions, and quantize displacements in 2 µm increments. Dario, Ellis, and Malik are separate Rust identity recipes in `src/face_library.rs`. Their look development lives in `foreplay-render/src/persona_portrait.rs`.

| Input | SHA-256 |
| --- | --- |
| Upstream `lod0.fbx` | `f741aff3c3d00f45faececc17e9fb25ea13dd7fce32cb869326a78b48a2e9320` |
| Cooked `bust.pfb` | `ede2fb0db0173fd532727f45350af9e6e88d539620f2d5f81f8e61d8291469df` |

```sh
blender -b --python scripts/cook_persona_face_basis.py -- /path/to/lod0.fbx /path/to/new-bust.pfb
```
