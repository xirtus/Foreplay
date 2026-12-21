# Causeway paved material support

This control fixture compares three paved surfaces using identical flat terrain, route width, grade, lighting and seed. Each case is a separate saved Foreplay scene with one authored corridor. The native player reopens the scene before sampling its Rapier collider and rendering the matching low road-height view.

| Case | Named support checks |
| --- | --- |
| Asphalt | Measure the isolated settlement against both unaffected flanks on the same centerline. |
| Cobble | Compare two successive sett crowns with the adjacent beds. Alternate rows put the crown on opposite sampled offsets. |
| Concrete | Measure two depressed transverse joints against the adjacent slab crowns. |

The trace records two longitudinal sections, the centerline and a second line offset by 119 mm. Its residual column removes the analytic crown on this flat control tile. The run rejects unexpected collider ownership, collider-to-cook error above 1 mm, and a missing or too-small material-specific feature. The rendered PNGs let reviewers compare surface relief from the same camera. This control excludes realistic terrain, Flora habitat, vehicle driving, highway markings and lane design. Its evidence concerns material-scale geometry in the native authored-road path.

```sh
cargo run --offline --locked -p foreplay-player --example causeway_paved_materials -- /tmp/causeway-paved-materials
```

The output contains three FSCNs, their Metal road-height captures, the combined profiles CSV and a short verification receipt.
