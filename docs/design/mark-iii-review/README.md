# 1969 Continental Mark III • first review

[Body dimensions](envelope.jpg) · [Body lifted off frame](assembly.jpg) · [Suspension and motion](support.jpg) · [Underneath](under.png) · [Driver](driver.png) · [Blender source](study.blend) · [Two calibration proposals](calibration.csv)

Review the silhouette, cabin position and suspension topology before finishing surfaces. The loaded stance fixes Ford’s published roof height. No sprung load has been simulated. The separate frame is visible under the lifted coachwork. The underside view removes the coachwork entirely. The driver view hides the glass at an assumed eye point (1770, −405, 1155) mm with a 17 mm lens. Gauges, wheel, engine, gearbox and closures are package volumes. The grille rises to 927 mm and the deck impression spans 616 mm in diameter. Both shapes are estimates.

## Dimensions and uncertainties

All authoring coordinates use mm relative to ground under the front axle centre. X increases rearward, Y toward the passenger, Z up. Blender stores metres. [Ford 1969 brochure, PDF p. 14](https://www.mustangtek.com/Library/PDF/1969Lincoln.pdf#page=14) gives the Mark III column. The separate sedan and coupé equipment list below that table cannot establish the donor axle. Conversion uses 25.4 mm/in. Decimal places reflect conversion precision. The source rounds to 0.1 in.

| Feature | Ford in | Model mm | Difference mm |
|---|---:|---:|---:|
| Length | 216.1 | 5488.94 | 0.00 |
| Width | 79.4 | 2016.76 | 0.00 |
| Height loaded | 52.9 | 1343.66 | 0.00 |
| Wheelbase | 117.2 | 2976.88 | 0.00 |
| Front and rear tracks | 62.0 | 1574.80 | 0.00 |

Mesh vertex extrema before bevel and tyre object origins are checked directly. [Side view at 600 px](https://bringatrailer.com/wp-content/uploads/2024/05/1969_lincoln_continental-mark-iii_8u1a0021-57575.jpg?w=600) places near hub centres around (148,259) and (453,253), or 9.76 mm/px in that projection. The image slopes about 1.1° and shows perspective. The nose near x=18 suggests 1269 mm of overhang, the tail near 590 suggests 1337 mm. The combined projection overshoots Ford’s length by roughly 95 mm. Constraining the length gives 1240 front and 1272.06 rear, with about ±100 mm redistribution plausible. The 1920 px profile camera covers 6150 mm, or 3.2031 mm/px. Three-quarter views use orthographic cameras for inspection. Perspective camera fits, image residual overlays and actual panel surveys remain open.

| Inferred package | X start → finish mm | Span mm | Working uncertainty |
|---|---|---:|---|
| Hood | −1160 → 815 | 1975 | ±120 mm |
| Both doors | 815 → 2150 | 1335 | ±120 mm |
| Exposed deck aft of sail | 3070 → 4170 | 1100 | ±150 mm |
| Front and rear centres | 0 and 2976.88 | Z 340 | ±25 mm vertical |

The deck mesh extends under the backlight to X 2150. Actual lid edges, hinges, aperture geometry and latch points are unknown. The twelve isolators are illustrative. Rails, pickup positions and crossmembers carry a working search range of at least ±100 mm per coordinate. Ranges are authoring allowances, without statistical confidence. Ground contact is a static cylinder tangent. The brochure specifies 8.55 × 15. Mounted radius, loaded deformation, steering clearance and wheel offset require measurement.

## Suspension review

[1969 Ford Car Shop Manual, vol. 1](https://www.scribd.com/document/897048852/PDF-Ford-1969-Car-Shop-Manual-Volume-One-Chassis-PDF-Compress), suspension description around Figs. 1–4, front lower arm strut procedure and rear Fig. 33 establish the arrangement through the indexed excerpts. [Ford Shop Tips, April 1969, PDF p. 30](https://www.forelpublishing.com/demo/Demo10057.pdf#page=30) shows the frame kick-up and rear housing in a Sure-Track brake illustration. This drawing gives no pickup dimensions or evidence of the donor having that option.

[Link endpoints](links.csv) are estimated in the same axes. Only centre spacing and track derive from Ford. Orange marks the arm and strut paths, blue the steering, stabilizer and transverse locator, yellow the coils.

* **Front.** The short upper arm pivots on its shaft. The lower arm swings from the crossmember, with a forward strut controlling longitudinal displacement. Ball joints carry the spindle. Steering links turn the spindle and the stabilizer resists differential movement. The coil bears on the lower arm, inboard of the hub. [Right front sweep](front_travel.csv) holds both projected arm lengths and the rigid upright. A 50 mm rise gives 27.32 mm seat rise, an average motion ratio of 0.546 and −0.32° camber change. A 50 mm drop gives −28.33 mm seat movement and −0.64° camber change. Confirm that curve against a real upright. The planar solve omits caster, strut compliance, steering, bump steer and the anti-roll load path.
* **Rear.** Two handed lower arms locate the axle fore and aft. A single upper arm reacts axle torque and governs pinion pitch together with the lowers. The track bar swings from the left rail to the upper bracket on the housing. This arc permits passive side shift. Coils load the housing directly. Dampers control motion. [Six spatial poses](rear_travel.csv) solve three translations and three rotations against four fixed link lengths and two hub heights. The 1574.8 mm three-dimensional hub spacing stays fixed. Equal +50 mm bump gives −0.34 mm lateral shift and −2.40° housing pitch. Left +50 and right −50 give −10.00 mm shift and −3.64° roll. Pitch is a change from the assumed datum. Absolute pinion angle remains unknown.
* Numerical closure below 0.000001 mm tests the equations. It cannot establish actual link positions, interference, ball joint travel, bushing stiffness, bump stops or damping. Brackets, pivots and links can intersect at this stage. Obtain ride-height measurements, frame datum sheets, steering sweeps and spring seats before freezing hardpoints.

## Reference board and rights

[Bring a Trailer lot 146893](https://bringatrailer.com/listing/1969-lincoln-continental-mark-iii-6/) is the single donor. The listing identifies a 460 V8, C6 three-speed automatic, rear drive, code O 3.00 Traction-Lok, power front discs and rear drums. The 1980s dark blue repaint, 235/70 Dunlop tyres and damaged left rear cover are donor observations. Candidate finish is dark blue with the photographed dark roof and 1B dark blue nylon/vinyl. Confirm roof material and finish code before paint.

| Donor image IDs in listing | Read from photograph |
|---|---|
| 8u1a0009-57150, 8U1A0046-19502, 8u1a0021-57575 | Grille projection, hidden lamp bays, arch and roof proportions |
| 8u1a9906-57488, 8U1A0032-19534 | Spare impression and vertical tail ends |
| img_0839-57715 | Identification plate |
| 8U1A9708-19559, 8U1A9710-68179, 8U1A9867-68633 | Instrument cluster, front seating, rear access and sill |
| 8U1A0071-19597, 8U1A0064-67935 | Engine bay and air cleaner |
| 8U1A0128-68022 | Floor, tunnel, exhaust paths and rails |

The complete [shop manual](https://www.themotorbookstore.com/1968-1969-lincoln-continental-mark-iii-shop-manual.html) and [parts and technical data](https://www.faxonautoliterature.com/1969-Lincoln-Mercury-CD-Repair-Shop-Manual-Parts-Book-and-68-69-Mark-III) remain unavailable. No dimensioned frame drawing or clear donor hinge and deck mechanism views were recovered. Baker’s PDF fetch failed locally. The prestige brochure, RM comparison and Wixom account were not used for measurements. No secondary model geometry was used.

### Pinned workflow audit

* [blender-vehicles 7298506](https://github.com/mcfletch/blender-vehicles/tree/729850699941bc641c798d1437df8554d34609e1) • GPL-3.0 reported. The build-car skill and car-modeller/car-reviewer briefs separate wheelbase calibration from picture review. vehicles/axles.py, contours.py, checks.py and tests/test_clearances.py distinguish axle construction, image edge distances and head/undercarriage checks. This study uses hub calibration and multiple inspection angles. Clearance gates are pending.
* [Fastback-GT d1ed1ae](https://github.com/SamG-Coder/Fastback-GT/tree/d1ed1aef4f849298746247cb89dc960c5d4c199e) • no detected repository licence. src/framing.js adjusts view offsets with camera changes. tools/export.py reduces shader networks. tools/pack.mjs filters axle children during joins and reads back six pivots, triangles and materials. Keep moving parts separate. No GLB cook in this review.
* [BlenderCLI 516734b](https://github.com/SamG-Coder/BlenderCLI/tree/516734bf359df9c585364862588faa529272064c) • GPL-3.0 repository notice in brief, inspected checks carry GPL-2.0-or-later. checks/test_assembly.py exercises clearance and persistence. test_guided_surfaces.py checks calibrated views, test_fairness.py distinguishes curvature from variation. Use common section guides, then test independent views. Stock Blender reproduced this study.
* [CarsGenerator fb6504d](https://github.com/MarionLeHerisson/CarsGenerator/tree/fb6504dc5ec013f6a3503bc9c30c6eb55a8e48c2) • GPL-3.0 reported. CarsGeneratorAddOn.py passes operator parameters into voiture and derives wheel locations from shared inputs. This blockout shares track, axle and height inputs.

Original script, geometry and renders. All external imagery, drawings and repository files remain with their respective owners. None are embedded or redistributed. This review grants no rights to third-party marks or photographs.

## Calibration and rebuild

[Calibration CSV](calibration.csv) holds two untested starting proposals. Both use identical geometry. Factory-reference uses a mild limited-slip proxy. Drift increases power locking and permits a smoother rear slide. Transfer is added to the slower side and subtracted from the faster side, capped by the indicated fraction of absolute input torque. Use zero transfer at equal speeds. Optional correction stays disabled for baseline testing. Hold settings across wet and dry runs, with the support card supplying surface effects. All handling coefficients are design choices. Mass, corner split, CG, inertia, rates and actual clutch breakaway await measurement. There is no handling validation yet.

Run in this directory with Blender 5.2 and Pillow on macOS.

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b -t 6 --python-exit-code 1 -P build.py
python3 sheets.py
```

The saved scene is assembled. Render the exploded camera with collections 06–08 translated upward 1.65 m, or rerun the script for all eight camera states. The live sibling bundle at `../causeway-fernbank-showcase/Launch Causeway Showcase.command` relative to the repository root still launches `bin/causeway_showcase --causeway-showcase`. No native import, Causeway scale shot, runtime edit or Habana replacement was performed.
