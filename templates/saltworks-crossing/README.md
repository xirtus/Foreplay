# Saltworks Crossing

A courier crosses a low mooring beam, a sorting table and a raised lookout. The [scene](saltworks.fscn) provides all dimensions in metres and a finish marker. The [headless player test](../../crates/foreplay-player/tests/voyager_traversal.rs) loads it through `HydratedGameSession`, mounts the hydrated collision bounds in Rapier and asks the traversal planner for every crossing. This is a physics fixture with no dependency on the source game or its assets.

```sh
cargo test --release --offline --locked -j2 -p foreplay-player --test voyager_traversal -- --nocapture
```

The clean run uses three half-second moves at 120 Hz. The challenge runner promotes the two authored movable boxes to velocity-controlled kinematic bodies. It lowers the pontoon or hoist during an active move, rejects the unsafe step, restores the session and body snapshot, synchronizes the world and compares every subsequent foot position and final body state against an independent parse. A separate deletion test rejects a genuinely missing landing. That case does not claim that the pose snapshot can recreate deleted colliders. A final test narrows the beam in IR to check the lateral grip requirement.

The ordinary scene loader sees stationary scenery. The challenge schedule and control inputs live in the test. No keyboard mode is registered by this fixture.
