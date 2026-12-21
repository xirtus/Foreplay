# Causeway highway and freeway interchanges

The driving fixture exercises a diamond interchange with an east–west divided
mainline, a north–south overpass, and a pair of ramps in each direction. The
highway variant has two through lanes per direction. The freeway variant has
three. The two variants keep their own lane intervals and median widths. The
mainline extends 1,300 m and the collector extends 400 m.

## Geometry and travel

- Keep a continuous through path on each carriageway. Give each ramp its own
  stable support identity and an explicit directed connection to a through
  lane. Carry the acceleration lane through the merge taper and carry the
  deceleration lane to the exit gore.
- Use shared height and crossfall at the taper ties. The support geometry must
  cover the swept vehicle path during the lane change. Reject conflicting
  owners where two unrelated roads meet at the same height.
- Separate the overpass deck and the mainline below it. A query from the upper
  level should reach the deck. The same horizontal point queried from under
  the span should reach the mainline. Bridge structure and silhouette should
  follow the deck and its abutments.
- Generate striping in measured road space. Keep edge lines, lane separators
  and gore paint within the accepted support strip as its width changes.
  Seat the verge, safety rails and signs against the same survey. Preserve
  clearance in the road, the merge and the exit.

Causeway evaluates lane widths and ramp offsets in station coordinates. The
acceleration and deceleration tapers use a clamped quintic envelope
`6t⁵ − 15t⁴ + 10t³`, which has zero first and second derivatives at each end.
The mainline profile applies a 2.2% crossfall, and the crossing has its own
vertical alignment with eased approaches and a 6.5 m nominal deck height.
The exact indexed triangles are used for the mesh and the collision shape.
An independent spatially indexed, barycentric query resolves the highest
triangle below a given Y coordinate.

## Paved shoulder and verge

The finished lane grades into a compacted shelf outside the edge stripe.
The paved shelf carries a milled strip with a nominal 17 mm depth on a
0.75 m pitch. The shoulder geometry uses a finer station interval than the
through lanes. A short pavement lip steps down to looser, off-camber shoulder
material. The rumble and lip fade near the ramp joints and gore so those
crossings keep their continuous support.

MatSynth blends asphalt and loose gravel using the cooked shoulder weights
and separate visual scales for aggregate and broad wear. The roadside grade
adds swales, low banks and relief outside the cooked pavement, clearing the
travel surfaces. Flora, scanned rocks and sparse litter follow that grade.
The downhill ramp guardrails follow the edge of the accepted road mesh.
The litter mesh and UV maps reuse the existing Planecrash 2 copy of Poly
Haven's Trashbag scan. [Rainline asset provenance](../../crates/foreplay-player/src/bin/rainline/data/PROVENANCE.md)

## Preview from the agent harness

Call `foreplay/road_plan_interchange` with a family, metric XYZ origin and
heading. This previews the two carriageways, four ramps, overpass, directed
lane connections, seven route plans and the metre-valued shoulder profile.
Include `probes_m` to query both levels, and set `include_route_knots` to get
the speed and support at every route knot. This tool is read-only.

```json
{
  "spec": {"family": "freeway", "origin_m": [0, 0, 0], "heading_rad": 0},
  "probes_m": [[0, 3, 12], [0, 16, 12]]
}
```

## Acceptance in Foreplay

Run scripted steering, throttle and brake inputs through the normal vehicle
solver. Check freeway and divided-highway passes independently. Record loaded
wheel contacts and selected supports across the entry, mainline, exit and
crossing. Measure the mainline speed separately from the ramp speed so a short
high-speed burst cannot pass an entire route. Repeat the same run and compare
the traces. Also drive the overpass to prove both vertically separated levels.
In each family, run the 601 from the paved lane onto the shoulder and back.
Measure outside-wheel elevation relative to the road crown to confirm the
milled profile under a loaded wheel.

Render the accepted road and the actual replay poses in the Rainline
environment. Review a road-height merge, an exit and a wide view of the
interchange. The adjacent Oxide dirt image establishes the standard for
roadside integration, granular material and visibly shaped ground.

Rainline grades its cut and fill from the nearest at-grade support. Inside
the bridge opening the ground follows the lower mainline, and outside the
opening it ties into the upper collector approaches. The asphalt finish uses
MatSynth aggregate and normal maps with gravel blended at the shoulder.
Rock and vegetation placement uses the finished terrain and clears the
traveled pavement.

## RockForge collector tunnel

The northbound collector continues into the hillside. The Rainline fixture
carves that local terrain with a RockForge tunnel recipe aligned to the
existing collector pavement. RockForge owns the walls and roof. Causeway owns
the road through the bore, including its grade and wheel-contact triangles.
The 601 crosses gates at the south approach, below the roof and out in the
daylight at the north exit. A separate clearance check uses the rendered rock
triangles to measure room over the traveled pavement. The review collector
ends just beyond that northern mouth.

```bash
cargo run --locked -p foreplay-player --bin rainline -- \
  --capture-interchange /tmp/rainline-interchange-review both
```

The command writes native PNGs, per-route receipts and fixed-step input and
wheel-contact CSVs. It uses Rainline's mounted woodland assets and the RainGame
601 GLB mount. Set `FP_FERNBANK_601_GLB` to select a local 601 GLB. The
[road tool review](foreplay-road-tool-review.html#interchange-drive) contains
the selected captures and run statistics.

The diamond template supports fixed ramp movements in both directions. A
general lane graph with arbitrary interchange forms, authored junction control
and live traffic interactions is a separate capability.
