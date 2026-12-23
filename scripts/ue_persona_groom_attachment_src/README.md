# Unreal groom attachment export for Persona

The editor-only `PersonaGroomAttachment` commandlet reads a skeletal groom binding through Unreal's own loader. It exports one groom group at LOD0. The optional character argument builds a transient UV-transfer binding to that MetaHuman Character's generated face mesh. The commandlet writes a single binary file and does not save Unreal assets.

Stage the module files in `Source/PersonaGroomAttachment` and the target in `Source/` of a local project named `PersonaGroom`. Enable MetaHuman Character and Hair Strands and add the `PersonaGroomAttachment` editor module to the project. Build `PersonaGroomEditor` with the installed UE 5.9 toolchain. The commands below use the MC Tina sample project's mounted Fab assets.

```sh
binding=/Game/Fab/Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00/GB_Hair_F_Ponytail_MessyWavy_01.GB_Hair_F_Ponytail_MessyWavy_01
UnrealEditor-Cmd PersonaGroom.uproject -run=PersonaGroomAttachment \
  "-Binding=$binding" -Out=/tmp/tina-groom-source.bin -unattended -NullRHI -nop4
UnrealEditor-Cmd PersonaGroom.uproject -run=PersonaGroomAttachment \
  "-Binding=$binding" -Character=/Game/Tina/MC_Tina.MC_Tina \
  -Out=/tmp/tina-groom-authored.bin -unattended -NullRHI -nop4
```

The raw little-endian `PGROOT01` layout contains eight magic bytes and the render and guide groups, in that order. Each group starts with the root and unique-triangle counts as two `u32` values. The triangle rows contain a packed Unreal section/triangle index and three target vertex rows. Each corner row is a target vertex index, three target mesh position floats in centimeters, and two UV floats. Next come three bind-space position triples per triangle. Each root row contains its original source strand index, a group-local triangle index, the two packed half-float barycentric components, the original root in UE centimeters, and its three-component rest offset.

The verifier compares every root to the source strand bundle, decodes the rest attachment, and checks for complete position and UV correspondence to the authored DCC face. A source-pinned native `PGBIND01` sidecar uses GLB-local triangle indices, normalized barycentrics, and rest offsets in meters. It requires the same authored GLB bytes when reopened.

```sh
python3 -B scripts/verify_persona_groom_attachment.py /tmp/tina-groom-source.bin
python3 -B scripts/verify_persona_groom_attachment.py /tmp/tina-groom-authored.bin \
  --gltf path/to/tina-authored.glb \
  --native-binding /tmp/tina-persona-groom.bin --out /tmp/tina-persona-groom.json
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_groom_attachment_pose.py -- \
  path/to/tina-authored.glb /tmp/tina-head-pose
cargo run --offline -p foreplay-persona --example verify_authored_groom -- \
  path/to/tina-authored.glb /tmp/tina-persona-groom.bin /tmp/tina-head-pose
```
