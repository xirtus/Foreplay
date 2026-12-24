# 1985 Chevrolet K10 visual refinement

This original Blender asset builds on the approved K10703 regular-cab, short Fleetside lifted study. The aqua and almond finish is a custom styling choice. The coachwork has separate pressed front fenders, doors, cab corners and bed quarters, a crowned hood and roof, fitted glass and gaskets, layered quad lamps, ribbed bed and tailgate, and brushed trim. It retains the reviewed stance and existing mechanical parts and adds moving wheel details. [K10 measurement and suspension study](../k10-review/README.md)

The cabin models a vinyl and fabric bench, carpet and mats, door cards and manual cranks, steering wheel and latch controls, six inset instruments, radio and HVAC, primary and transfer-case shifters, and three pedals. The door, hood and tailgate assembly roots are independently poseable. Glass has its own meshes and a translucent PBR material. The visible trim and instruments are authored interpretations.

## Review

- [Front and side](front.png) · [Rear and bed](rear.png) · [Side proportions](profile.png)
- [Driver's instruments and controls](cockpit.png) · [Open cab and bench](open_cab.png)
- [Matched studio comparisons](comparison.html) · [Earlier front blockout](before_front.png) · [Earlier cockpit blockout](before_cockpit.png)
- [Editable Blender source](K10.blend) · [Foreplay staging GLB](K10.glb)

The Blender and GLB payloads use metres with the origin on the ground beneath the front axle. In Blender, +X is rearward, +Y points toward the passenger and +Z is up. The exported glTF is +X rearward, +Y up and +Z toward the driver, with separate `FL.tyre`, `FR.tyre`, `RL.tyre` and `RR.tyre` nodes and the original names of the suspension meshes. New moving wheel meshes carry the matching `.wheel_` prefix. All optics have editable material factors. The studio's procedural texture bump is a Blender appearance pass. The GLB carries the authored base color, metallic, roughness, clearcoat and alpha factors.

## Rebuild and review scope

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b -t 8 --python-exit-code 1 -P docs/design/k10-polish/build.py -- --phase assets
python3 docs/design/k10-polish/verify.py
/Applications/Blender.app/Contents/MacOS/Blender -b -t 5 --python-exit-code 1 -P docs/design/k10-polish/build.py -- --phase render --size 1320 --engine eevee
/Applications/Blender.app/Contents/MacOS/Blender -b -t 5 --python-exit-code 1 -P docs/design/k10-polish/build.py -- --phase before --size 1320 --engine eevee
```

The GLB contains 490,004 triangles across 1,591 named nodes and 43 materials. This is the near-camera asset. A lower-detail runtime variant and batching profile are open. The model uses original geometry and materials. Exact donor enclosure dimensions, gauge markings and trim details are still provisional. The export validator checks glTF node identities, wheel translation and coordinate conventions, closure hierarchy, triangle count and glazing. Full tire-to-fender mesh clearance, road lighting, shader parity and damage response require native vehicle verification. [Chevrolet 1985 truck information kit](https://news.chevrolet.com/content/dam/company/no_search/heritage-archive-docs/vehicle-information-kits/chevrolet-trucks/1985-Chevrolet-Truck.pdf) · [Manual-shift 1985 K10 detail photos](https://bringatrailer.com/listing/1985-chevrolet-k10-pickup-16/) · [Two-tone 1985 K10 detail photos](https://bringatrailer.com/listing/1985-chevrolet-k10-pickup-17/)
