# 1969 Mark III surface and cockpit pass

[Matched front, rear and driver comparison](index.html) · [Passenger-side cabin view](entry.png) · [Editable Blender scene](mark-iii.blend) · [Measured blockout and reference ledger](../mark-iii-review/README.md)

The exterior uses the approved wheel and body envelope with separate closure surfaces. A swept fender and quarter-section function shapes the side reflections and wheel arches. The formed hood and deck are distinct skins. A smooth embossing raises the spare-wheel impression into the rear deck. There are individual grille fins, concealed headlamp doors, bumper shapes, fluted vertical lamps, glass, rubbers, chrome surrounds and period-inspired turbine wheel covers. The road tires use rounded cross sections with sidewall emboss, whitewall and separate grooves. The scene keeps the frame, suspension and driveline from the measured blockout.

The cabin has a shaped padded fascia and a walnut veneer layer, four individually modeled dials, a wood-rim wheel with column controls, brake and accelerator, a center radio and vent panel, pleated seat surfaces and door fittings. AgX and a neutral softbox rig provide reflections for shape review. The trim combination is a dark blue period-inspired interpretation with procedural textures and original geometry. Donor imagery is used as a visual reference. [Ford 1969 brochure and dimensions](https://www.mustangtek.com/Library/PDF/1969Lincoln.pdf#page=14) · [Donor 146893 with exterior and cabin photos](https://bringatrailer.com/listing/1969-lincoln-continental-mark-iii-6/) · [Second 1969 cabin reference](https://www.thewestcoastclassics.com/1969-lincoln-continental-mark-iii-2-door-hardtop-c-1830.htm)

The photograph-based panel radii and period trims are authoring choices. The earlier ledger records the uncertainty in real hardpoints and closure attachments. The wheel assemblies, door outer skins and liners, hood, deck and steering have named pivots for inspection. This pass models the visible surfaces and cabin. The internal body panels, window lift, opening gaps under articulation, GLB export, LODs, game control calls and native driving remain separate validation work.

## Rebuild and review

Run from the repository root with Blender 5.2. The source Blender blockout should be present in its original location.

```sh
/Applications/Blender.app/Contents/MacOS/Blender --factory-startup -b -t 5 --python-exit-code 1 -P docs/design/mark-iii-polish/build.py -- --width 1440 --samples 24 --views front rear driver entry
```

The command rebuilds the scene, checks the wheelbase, tracks, closure and wheel pivots and matches four cameras to the measured scene. The polygon envelope is 5482.5 × 2027.76 × 1343.66 mm before bevel and surface thickness, excluding mirrors and door handle projections. It differs from the brochure by roughly −6 mm in length and +11 mm in width, and retains the 2976.88 mm wheelbase and 1574.80 mm track at both axles. The front and rear use the original orthographic scale and framing. The driver uses the original eye point, lens and camera orientation. Lighting and materials changed in the comparison. All three original clay previews remain in the first review.

The saved scene reopened in Blender 5.2. Rotating each door, hood and deck pivot moved its skin and returning the pivot to zero restored the assembled vertex position. That test establishes editability at the designed pivot. It leaves articulation range, seal closure and interference measurement to the assembly pass.
