# 1969 Mark III articulated asset

[Review gallery](index.html) · [Editable Blender scene](MarkIII.blend) · [Staged GLB](MarkIII.glb)

This pass carries the measured wheelbase, track and original chassis into a separately mounted exterior and enclosed cockpit. The formed deck and rear contour flow together across the spare-wheel impression. Open the deck to inspect the cargo floor, wheelhouse liners, carpet and binding, trunk gutter, inner reinforcement, hinge carriers, spare, jack and latch. The cabin has a restrained safety-glass finish, fitted headliner, a push-button radio, separate climate controls and a recessed glovebox with a hinge and a movable face. The turbine covers, side mirrors, hood and bumpers remain independent components.

The deck opening is a 61° studio inspection pose. The floor, mechanism and labels are original modeled components with provisional dimensions. The dual mirror treatment is an asset choice to provide symmetric damage coverage. The source has the higher-detail curves and material nodes. The GLB reduces mesh and trim tessellation during export and uses standard glTF BLEND for the four windows. Native rendering, hinge collision and debris behavior require running vehicle tests. [Ford 1969 brochure](https://www.mustangtek.com/Library/PDF/1969Lincoln.pdf#page=14) · [Donor photos and spare equipment](https://bringatrailer.com/listing/1969-lincoln-continental-mark-iii-6/) · [Trunk reference](https://www.vanderbrinkauctions.com/lot-item/105r/) · [Measured baseline](../mark-iii-review/README.md) · [Earlier studio pass](../mark-iii-polish/README.md)

## Mount and axis contract

The portable GLB is in metres, with **+X right, +Y up and −Z forward**. Use composed node transforms from the MarkIII root. The front hubs sit at Z 0 and the rear hubs at Z 2.97688. Their X offsets are ±0.7874 and their Y heights are 0.340. The wheel, hubcap, trunk and hood pivots use the native X axis. The door hinge axes follow native Y.

| Group | Binding |
| --- | --- |
| WheelFrontL, WheelFrontR, WheelRearL, WheelRearR | Grounded wheels and steel wheel bodies |
| HubcapFL, HubcapFR, HubcapRL, HubcapRR | Child of the respective wheel, with an origin on the axle |
| Door_L, Door_R, SideMirrorLeft, SideMirrorRight | Left and right doors and nested mirror assemblies |
| Hood, Trunk, BumperFront, BumperRear | Distinct closure and bumper ancestors |
| Glovebox, SteeringWheel | Independently editable interior mounts |

The cargo tub, spare and threshold belong to the body. The trunk lid, waterfall, reinforcement, latch and plate travel together. Studio renders show the posed state separately from the neutral export.

## Rebuild and verify

From the Foreplay checkout, use Blender 5.2 with the prior studio scene present at its existing path.

```sh
/Applications/Blender.app/Contents/MacOS/Blender --factory-startup -b -t 5 --python-exit-code 1 -P docs/design/mark-iii-closures/build.py -- --phase build
python3 docs/design/mark-iii-closures/verify.py
/Applications/Blender.app/Contents/MacOS/Blender --factory-startup -b -t 5 --python-exit-code 1 -P docs/design/mark-iii-closures/build.py -- --phase render --width 1220 --samples 18 --views exterior cabin trunk
```

The Python check composes glTF transforms, verifies the mounts and their ancestry, confirms tire ground contact, checks independent deck and cargo ownership, validates all window alpha factors and reports export complexity. The staged GLB contains 140,889 triangles across 1,545 named nodes and 27 materials, down from 601,566 triangles in the first unoptimized export. Reopening the editable scene confirmed that the trunk lid rises and returns while the tub and spare stay fixed, and that the glovebox face moves on its own pivot.
