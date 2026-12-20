# Fernbank's default Chevrolet K10

`K10.glb` is the original K10703 export used by the Foreplay Causeway Coast
native vehicle study. The authored model includes the two-tone body,
cockpit, wheels and separately named axle, shock, spring and shaft meshes.
It uses metres with its ground origin below the front axle. The sandbox
loads this asset from its source checkout and presents the vehicle's live
wheel and suspension poses. A missing or invalid stock asset is a launch
error for projects that pick vehicles.

The source export was `assets/causeway-coast/K10.glb` in the Causeway Coast
showcase. Its SHA-256 is
`cc698c13d7945ec4e6337e15955cbc08fccf6761f38afd059958be0cf351e45f`.
The suspension hardpoints and solver in `foreplay-gameplay::vehicle::k10`
mirror the MPL K10 study in `fernbank_island/k10.rs`. The sandbox
supplies the tire contacts, vehicle input, drivetrain and chassis step.

For a native check, generate a sandbox and run `cargo run --release -- --spawn crawl`.
Enter with **F** and use **Ctrl** at rest to exercise the 4H and 4L ranges.
