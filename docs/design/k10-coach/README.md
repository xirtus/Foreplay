# K10 | body, wheels and cabin

[Matched before and after](comparison.jpg) · [Front](front.png) · [Rear](rear.png) · [Wheel](wheel.png) · [Full left lock](lock.png) · [Cockpit](cockpit.png) · [Radio and glovebox](radio.png) · [Open cab](open_cab.png)

[Editable scene](K10.blend) · [Runtime GLB](K10.glb) · [Geometry script](build.py) · [Sweep results](clearance.csv)

This original art pass starts from the [previous K10 scene](../k10-polish/K10.blend) and its [1985 K10703 dimensions](../k10-review/README.md). The two-tone finish, raised ride height, four 35-inch wheel centers, suspension points and hood, tailgate and door pivots are retained. The 17-inch wheel styling, sidewall lettering, Silverado trim and cabin details are game art choices. Exact trim, tire carcass behavior and fabrication clearances have no factory certification.

## Changes

- The roll at the top of the fenders continues toward the hood. The front quarter, cab, doors and bed have pressed shoulders, raised lips, wheelhouse aprons, seals, roof rails and the dark break below the belt trim. The new bed floor ends at the inner faces of the wheel tubs.
- The tire uses a radial section with rounded shoulders and raised lettering. Forty center lug groups and 76 shoulder blocks wrap each tire. Machined rim lips, six fasteners, contrasting wheel vent recesses and locking cap controls replace the earlier flat face. The vent recesses approximate depth with mesh and material layers.
- Six single surfaces export standard, two-sided glTF BLEND glazing at 0.20 alpha. The satellite controls, rear-view mirror, pleated upholstery, rotary radio controls, dial graduations, heater scale, padded glovebox and latch are physical meshes. The Blender studio adds area lights and procedural microtexture. Player lighting and alpha rendering depend on the native shader.
- The release roots are SideMirrorLeft and SideMirrorRight beneath Door_L and Door_R, plus HubcapFL, HubcapFR, HubcapRL and HubcapRR at the outboard centers. Each cap contains its wheel's .cap.001 and .wheel_cap* children. The plain .cap remains the upper shock. Each corner has 183 moving leaf meshes. All 1,591 source node names survive.

## Checks and limits

The final asset contains 2,015 nodes, 599,964 triangles and 50 materials. Reducing repeated tread bevels and ring subdivisions brought the first 731,936-triangle iteration down to this count. This is a near-camera asset. Frame-time cost and distant LOD remain open. The two K10 launchers both default to the shared sibling file `causeway-fernbank-showcase/assets/causeway-coast/K10.glb`. Existing paved and mud replay media predate this revision. The archived [earlier GLB](../k10-polish/K10.glb) remains available for reproducing those captures.

The sweep tests triangle overlap between the tires, tread, sidewalls and lettering and 615 body meshes including the bed, wheel tubs and fenders. The 7 paired suspension inputs are taken from [the original sweep](../k10-review/sweep.csv). Each front wheel is tested at center, outer lock (26.294°), and inner lock (34.774°) from the 30° rack command. Both rear wheels remain straight. The initial full-width hidden floor crossed the tires at +140/−140 mm. Cutting around the tubs cleared all 56 cases. The lock studio image poses the wheels at neutral spring height. These tests sample a single tire rotation phase and discrete poses. They do not establish continuous swept clearance, steering linkage closure or crash response.

## Reproduce

From this directory with Blender 5.2 and Python with Pillow installed, run the following. Blender is invoked locally through its CLI. The generator reads the previous editable scene and stages output here.

```sh
blender=/Applications/Blender.app/Contents/MacOS/Blender
"$blender" -b --factory-startup -t 6 --python-exit-code 1 -P build.py -- --phase assets
python3 verify.py
"$blender" -b --factory-startup -t 3 --python-exit-code 1 -P clearance.py
"$blender" -b --factory-startup -t 6 --python-exit-code 1 -P build.py -- --phase before --shots wheel,radio,front --size 1360 --engine eevee
"$blender" -b --factory-startup -t 6 --python-exit-code 1 -P build.py -- --phase render --size 1360 --engine eevee
"$blender" -b --factory-startup -t 6 --python-exit-code 1 -P build.py -- --phase render --size 1360 --engine eevee --shots lock
python3 compare.py
```

The installed GLB SHA-256 is `cc698c13d7945ec4e6337e15955cbc08fccf6761f38afd059958be0cf351e45f`.
