# MHR studio shorts

The clothed MHR starter wears original studio shorts with a separate waistband, fabric and hems. The cooker leaves the original GLB body mesh, rig, materials, animation and binary payload intact. It adds a separate mesh on the same skin. Each garment vertex follows the skin weights and MHR shape deltas of its anchor on the body.

Cook and verify against the [MHR full-body starter](mhr-native-starter.md). Keep the source's `LICENSE-MHR.txt` with the derivative.

```sh
python3 scripts/cook_persona_mhr_studio_shorts.py "MHR Full Body Starter.glb" "MHR Full Body Starter - Studio Shorts.glb"
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_mhr_studio_shorts.py -- \
  "MHR Full Body Starter.glb" "MHR Full Body Starter - Studio Shorts.glb"
```

The fit uses a 7 mm normal offset and clips the source triangles into fitted panels at the waistband and hems. It assigns up to four normalized skin influences per vertex and carries all 117 named MHR shape directions. The derivative reopened in Persona with two meshes, one skin and the original forearm-flex clip. Front and profile renders preserve the body silhouette outside the fitted shorts.

The Blender verifier found no garment vertices below the body surface at rest, at the forearm clip peak, at 0.25 radians of thigh flex, or at a weight of 0.8 on body direction 01. Minimum sampled clearance was 3.63 mm. The garment moved up to 65.54 mm at the thigh pose and returned within 0.000041 mm. These checks cover the starter and sampled poses. Cloth drape, layered garments, and fit across the full population and pose range remain separate gates.
