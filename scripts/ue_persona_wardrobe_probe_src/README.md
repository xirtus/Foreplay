# Creator wardrobe probe for MC Tina

The commandlet loads the existing local `/Game/Tina/MC_Tina.MC_Tina` asset
and builds its Preview collection through Unreal's public MetaHuman
Character Editor subsystem. It reads the two generated Chaos outfits with
the public ChaosClothAsset interfaces, then writes LOD0 render positions,
normals, UVs, indices, all bone influences, world bind joint positions by
name, material overrides, and references to the active hide maps. It
leaves the Unreal packages and wardrobe choices in their saved state.

Prepare a fresh scratch Unreal project with the same asset paths as the
local Tina project. Place `Wardrobe.uproject` at the root,
`WardrobeEditor.Target.cs` in `Source`, and the other project source files in
`Source/WardrobeProbe`. A read-only content link works for this commandlet.
The same installed Unreal 5.9 Mac build prerequisites as the cloth
collection probe apply. [Cloth probe build instructions](../ue_persona_cloth_cpp_probe_src/README.md)

Run the compiled commandlet with the scratch project and a fresh output path.

```sh
UnrealEditor-Cmd /scratch/project/Wardrobe.uproject \
  -run=WardrobeProbe -WardrobeOutput=/scratch/creator-wardrobe.tsv \
  -NullRHI -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput
```

Pass `-MaskOutput=/scratch/creator-coverage` to also capture the Creator
triangle helper decisions and shrink weights on its generated head and body.
This writes `creator-coverage.head.tsv` and `creator-coverage.body.tsv`.

Check for two transient outfit assets and complete vertex and face counts.
The available named bindings belong to the fitted outfit's skeleton.
The official graph can omit material paths on the transient render
patterns, so the adapter requires a matching local material recipe keyed
by the checked source collection sizes. Keep that recipe, the licensed
source maps, and the resulting GLB local.

See the validation receipt and native scene in the [wardrobe study](../../docs/persona/authored-wardrobe-import.md).
