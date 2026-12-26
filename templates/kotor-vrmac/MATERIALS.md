# Kotor fitted natural rock

Kotor can load a local offline bake from `assets-local/kotor/materials/`, or
from the `materials/` directory beneath `FP_KOTOR_ASSETS`. The mount replaces
natural rock only, including fractured boulders and exposed landscape. The
ashlar, wall-foot weathering, paving and vegetation keep their existing
material paths. Use `FP_KOTOR_NATIVE_ROCK=1` for a matched baseline capture.
A missing optional directory uses the native scan. An incomplete pack reports
the failing map at startup.

## Reproduce the bake

The generator is [Matsynth, MPL-2.0](https://github.com/xirtus/Matsynth),
at revision `1bdd8d0be5843beee5f122fab9f919f7ecbfc50f`. The fitted preset is
`rock_face` at 1024², seed 7. Its scan reference is
[Rock Face 04 from Poly Haven, CC0](https://polyhaven.com/a/rock_face_04).
From the pinned Matsynth checkout, with `KOTOR_WORKTREE` set to the Foreplay
worktree path, run:

```sh
cargo run --locked --release --bin matsynth -- gen --mats rock_face --size 1024 --seed 7 \
  --out "$KOTOR_WORKTREE/assets-local/kotor/materials"
```

The renderer reads `rock_face_04_{diff,nor_gl,rough}_1k.png`. Albedo is sRGB.
The existing array sampler gets linear normal X/Y, roughness and derived AO.
The shared triplanar shader samples the layer over 3.2 m base, 11 m broad and
0.9 m detail tiles. The displacement PNG is available as a bake reference.

The same seed rendered under the Matsynth A/B light measured 2.07 dB brightness
spectrum distance, 2.35 dB slope spectrum distance and 2.5° mean normal tilt
difference against the reference. Both had mean roughness 0.95. To reproduce,
use the CC0 reference maps named `rock_face_04_{diff,nor_gl,rough}_1k.jpg`.

```sh
cargo run --locked --release --bin matsynth -- ab --mats rock_face --size 1024 --seed 7 \
  --refs "$POLY_HAVEN_REFERENCE_MAPS" --out "$KOTOR_MATERIAL_COMPARISON"
```

## Fit targets for the next material pass

| Surface | Poly Haven reference |
| --- | --- |
| Shaded moss on stone and damp joints | [Mossy Rock](https://polyhaven.com/a/mossy_rock), [Mossy Stone Wall](https://polyhaven.com/a/mossy_stone_wall) |
| Pale retaining stone and façades | [Old Stone Wall 02](https://polyhaven.com/a/old_stone_wall_02) for rubble, [Sandstone Blocks 04](https://polyhaven.com/a/sandstone_blocks_04) for existing dressed ashlar |
| Uneven driveway and gutter stone | [Cobblestone 01](https://polyhaven.com/a/cobblestone_01) |
| Asphalt and localized repaired patches | [Clean Asphalt](https://polyhaven.com/a/clean_asphalt), [Road Damaged](https://polyhaven.com/a/road_damaged) |

Fit the structural optical channels against the scans. Place moss and wet
asphalt films from slope, exposure, and the shared gutter field.

## Second film surface study

The film stage reads local 1K CC0 PBR maps from
`assets-local/kotor/film-materials`, or from that directory below
`FP_KOTOR_ASSETS`. Layer 4 uses [Asphalt 01](https://polyhaven.com/a/asphalt_01)
over 2.1 m. Layer 5 uses [Road Damaged Clean](https://polyhaven.com/a/road_damaged_clean)
over 2.2 m for irregular repair areas. Layer 6 uses
[Mossy Stone Wall](https://polyhaven.com/a/mossy_stone_wall) over 2 m to
shape the wall-foot colonies alongside the existing dressed stone. All
three use the `diff`, `nor_gl` and `rough` channels. The film water mask is
sampled from the cooked gutter depth. Dry and wet mesh positions are
identical. These extra photo materials are the visual fitting references for
this film. The fitted natural-rock Matsynth pack is still used.

The maps are available at
`https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{asset}/{asset}_{channel}_1k.jpg`.
