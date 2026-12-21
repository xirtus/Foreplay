# Causeway collision arena

The optional Fernbank collision arena pairs the lifted Chevrolet K10 and the 1969 Mark III on a dedicated inland asphalt apron. The native replay settles both vehicles on the graded surface before launching the pair. It records the per-vehicle number of seated wheels, the peak impulse, the corresponding point and normal, chassis crush zones and named parts that detach. The matched camera views show the vehicles before contact, near the impact and after parts separate.

- [Open the arena](</Users/xmacbookm5/Projects/deluxeSoftware/causeway-fernbank-showcase/Launch Causeway Collision Arena.command>) and drive the K10 with W/S and A/D. Use Ctrl for braking, O for the driver door, Y for fresh tire tread, and M to reset both vehicles.
- The deterministic replay uses staged initial speeds for separate front, side, tail and quarter impacts. Start it from the native bundle with `'./Launch Causeway Collision Arena.command' --crash-review captures/collision-arena-earned --720p`.
- [Impact receipts](</Users/xmacbookm5/Projects/deluxeSoftware/causeway-fernbank-showcase/captures/collision-arena-earned/impact-receipt.json>) · [Initial capture gallery](</Users/xmacbookm5/Projects/deluxeSoftware/causeway-fernbank-showcase/captures/collision-arena-grounded-final/index.html>)

## Replay results

| Replay | Peak normal impulse | Selected releases |
| --- | ---: | --- |
| Offset frontal | 57.7 kN·s | Both hoods, front bumpers and right-front wheels. Doors stayed attached. |
| Right-side strike | 33.8 kN·s | Mark III right mirror. Door stayed attached. |
| Lincoln rear | 47.4 kN·s | Mark III trunk lid, rear bumper and left-rear wheel |
| K10 right-front quarter | 29.9 kN·s | K10 right-front hubcap with all four truck wheels still attached |

Both rigs reported four seated wheels at launch in every replay. The peak contact impulse changed combined horizontal momentum by less than 0.01 N·s in all four measurements.

## Integration

The contact adapter solves the oriented body shapes at the native fixed timestep. It applies opposing impulses to the two independent Foreplay rigid rigs and uses their mass and angular inertia at the sampled contact. The same contact drives the shared zone deformation and Gaussian trim mount damage. The commissioned assets supply named groups for the hood, trunk or tailgate, doors, bumpers, mirrors, hubcaps and wheels. Attached surface geometry deforms when the damage revision changes. A released panel keeps its mesh shape at release and advances through the shared debris body on the apron.

The arena uses a single representative contact per overlapping pair, with an oriented chassis support box and road-height queries. The body solve uses rigid contact with a localized deformation pass. Debris receives terrain contacts. The native glass pass covers separately named panes. Pane fracture records state and removes shattered panes.

This launcher is separate from the normal Causeway tour and the K10 mud route. It installs its own binary and uses the same bundled K10 and Mark III GLBs as the receipts.

## Dents, hinge retention, and vehicle condition

The hood, trunk and doors accumulate latch damage independently of their skin deformation. An unlatched panel can rotate around its authored hinge. An open door has its own derived contact proxy. Closing speed, angle, stop hits and high-speed airflow affect hinge loads. On separation, a closure inherits the velocity of its mounting point and hinge motion. A sufficiently severe direct impact can bypass progressive fatigue.

The Mark III dent review applies a 10.5 m/s rear strike. The settled trunk mesh shows 0.217 m maximum vertex displacement with zero detached parts. The matched camera is attached to the Mark III inspection pose. Start it with `'./Launch Causeway Collision Arena.command' --dent-review captures/mark-iii-dent --720p`.

The condition review uses the severe offset collision, then steps the damaged rigs under control. Loaded sliding metal emits sparks, engine damage produces smoke and fire, and the engine loses power through the burn before emitting one game fireball. The captured K10 moved on three grounded tires and its engine stopped driving the truck after 6.5 seconds of simulated fire. Start it with `'./Launch Causeway Collision Arena.command' --condition-review captures/vehicle-condition --720p`.

Tread loss is tracked per tire using loaded rolling distance and tire scrub work. The K10's driven contact path also supplies longitudinal slip. Wear changes the existing traction budget, with a larger grip penalty in pooled water. Tire condition is session-local and exposed as tread depth. The accelerated bald-tire check applies a known work input for verification. The wet grip curve and fire timer are gameplay coefficients.

## Rollover, glazing, and lamp fixtures

The rollover contact proxies sample the authored roof mesh. Roof impulses drive bounded local plastic deformation and measured window-frame motion. The inspection camera matches the two upright views. The intermediate capture shows the body during the rollover. Every replay records first contact, the strongest dent center, local and far-side displacement, glazing condition, and released closures. The angled-load reference is the [IIHS roof strength protocol](https://www.iihs.org/ratings/about-our-tests/roof-strength). The dynamic game fixture and its coefficients serve visual and gameplay verification.

The laminated windshield gains a crack pattern and stays in its opening. Side and rear glazing can shed small, ballistic fragments when the frame racks or takes a direct hit. A lamp loses emission when its lens breaks. Additional load can make its housing swing on a lead or release as a debris body. Lamp states and tempered-window fragment counts are recorded with the bumper and closure releases. [Automotive glazing reference](https://www.pilkington.com/en-us/united-states-and-canada/knowledge-hub-selection/architectural-and-technical-glass-knowledge-hub/learn-about-glass-technology/glass-processing/automotive-glass-shaping-and-strengthening)

The body shader increases roughness and adds local abrasion using the deformation mask in asset coordinates. The burnout example uses K10 rear-wheel torque and the front brake lock to apply slip work to a Gaussian rubber footprint. Its receipt records speed while locked, peak rear slip, rubber cells, and tread loss. Rubber persists in the scene simulation. Smoke is built from depth-tested Gaussian billboards.

Run the fixtures from the showcase bundle with `'./Launch Causeway Collision Arena.command' --rollover-review captures/rollover-roof --720p`, `'./Launch Causeway Collision Arena.command' --crash-review captures/collision-lamps --720p`, or `'./Launch Causeway Collision Arena.command' --burnout-review captures/gaussian-burnout --720p`.

## Freeway divider contact

The normal driving path sweeps an oriented chassis proxy against the concrete median. The convex colliders and the visible concrete use the same cooked profile corners. Wheel rays still resolve tire support from the road. On impact the solver advances to contact, then applies normal impulse, tangential friction and angular response at the contact point.

The fixture starts the K10 at 24 m/s from either lane and verifies that it stays on its original side after contact. The physics unit test also sweeps a chassis six metres in one step across a narrow divider and verifies clearance above the solid. Replay both approaches with `'./Launch Causeway K10.command' --divider-review captures/divider-contact --720p` from the showcase bundle.
