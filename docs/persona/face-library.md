# Persona face library

In **Persona Studio → Face**, select **Dario**, **Ellis**, or **Malik**, then choose **Neutral**, **Blink**, **Smile**, or **Jaw open**. Identity changes use the session command journal and support undo and redo. The panel renders the selected geometry and expression asynchronously in Foreplay.

The shared 26,129-vertex bust uses Meta's Apache-licensed MHR topology and authored expression shapes. Each original identity combines independently weighted neutral shape directions with regional changes to the jaw, cheekbones, bridge, chin, and cranium. Pose deltas apply after identity selection. The revised look uses balanced athletic shoulders, a relaxed neutral gaze, and distinct fitted crew necks. Rust projects masked skin color from an original synthetic casting sheet and generates pores, fabric, grooms, brows, lashes, and the eye look. [Basis provenance](../../crates/foreplay-persona/data/mhr-face/README.md) · [Surface reference provenance](../../crates/foreplay-render/data/persona/README.md)

## Matched reference capture

The clay comparison uses a fixed 35° field of view, camera, light rig, and material for all 16 panels. Columns are neutral, blink, smile, and jaw open. Rows are the joint-only MetaHuman face in MC Tina's outfit dependencies, then Dario, Ellis, and Malik. A fixed translation aligns the reference to the library's portrait frame across all poses. The reference is posed by Epic's OpenRigLogic 13.5.2 and exported with linear blend skinning for this capture. Results are a geometry comparison in Foreplay, with reference face, eyes, and teeth. Package thumbnails for Halloween and the other characters informed visual review. [Package reference study](halloween-reference.md)

The shaded board captures the original library in the same frame. It uses its own skin, eyes, teeth, and grooms. The comparison does not measure the shipped appearance of any game or Unreal's rendering of the reference wardrobe and materials.

### Review

The first shaded pass positioned the eye globes in front of the eyelids and gave all three faces similar hair flow. The revised portrait seats the globes inside the socket, grows lashes from the animated eyelid, and gives each identity different scalp flow and length. The first dental pass moved teeth on generic jaw coordinates. The revised crowns follow regions of each posed face and sit farther behind the lips in neutral. Softer portrait lighting and less hair sheen made the eye and hair contours easier to read.

The clay poses show distinct neutral silhouettes and a readable blink, smile, and jaw open. The reference still has rounder eyelid contact, a deeper open-mouth silhouette, separable oral surfaces, and better upper and lower dental articulation. The revised shaded portraits use less saturated lighting, real corneal shading in the engine, photo-guided skin color, and three groom flows. Finer eyelid, mouth, and groom anatomy remain the largest visible gaps. The current library and comparison renders cover head and shoulders.

## Reproduce

Compile with the same OpenRigLogic checkout used by the archive study. The exporter accepts a local joint-only face DNA, such as the validated MC Tina dependency. Keep its output local to the reference study.

```sh
c++ -std=c++20 -Wall -Wextra -Werror -O2 -I "$OPENRIGLOGIC_SRC/include" \
  scripts/persona_riglogic_mesh.cpp "$OPENRIGLOGIC_BUILD/libriglogic413_5_2.a" \
  -o "$OPENRIGLOGIC_BUILD/persona_riglogic_mesh"
"$OPENRIGLOGIC_BUILD/persona_riglogic_mesh" /path/to/face.dna /path/to/new-reference-poses
cargo run --locked -p foreplay-render --example persona_face_board -- \
  port_mounts/new-persona-face-board /path/to/new-reference-poses
cargo test --locked -p foreplay-persona --all-targets
cargo test --locked -p foreplay-editor --test persona_face_studio
```
