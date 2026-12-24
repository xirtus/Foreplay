# Sisko combat

The reusable combat kernel is `sisko-core` v0.1.0 (MPL-2.0, tag commit
`8a31ead46aae55685357b1c3754d027ca76272cf`). Apply its returned events through
the game's single health/equipment authority; do not copy its solver.

```rust
use sisko_core::Vec3;
use sisko_core::ballistics::{BallisticSolver, Projectile};

let solver = BallisticSolver::default();
let mut shot = Projectile::new(1, 7, Vec3::ZERO, Vec3::Z, 850.0, 34.0, 100.0);
let targets = &mut [];
let events = solver.step_projectile(1, &mut shot, 1.0 / 120.0, &[], targets);
for event in events {
    println!("{event:?}");
}
```

This is the actual public API in the upstream
[`ballistics` module](https://github.com/xirtus/sisko/blob/v0.1.0/crates/sisko-core/src/ballistics.rs).

## Important availability fact

`foreplay-swell` uses `sisko-core` for its harpoon (`src/dive/harpoon.rs`), so the
kernel is in the Cargo graph. **The shared Foreplay adapter is not there yet**:
adding it is ENGINE R&D. In GAME mode, use the combat path already
wired into the game. Existing `foreplay-fps` combat and `foreplay-abilities`
are still the code a game compiles against today; do not paste the snippet
above into a crate that does not declare `sisko-core`.

## Ownership

- **Sisko** owns projectile motion, material thickness/penetration/ricochet,
  target hit zones, hit feedback and the rewind hit history. Supply world
  geometry proxies and target snapshots; apply returned hits exactly once to
  the host's health authority. If Oxide owns health, use it as that authority
  rather than keeping a second health number.
- **Foreplay FPS / avatar** owns aim, camera, weapon controls, animation, recoil
  and the feel contract. Do not turn a visual recoil offset into the projectile
  direction; pass the authoritative aim through the existing fire command.
- **Oxide** owns owned equipment, ammo, inventory and persistence. A fire
  command should take the equipped item/ammo from Oxide and only then ask
  Sisko to advance the shot.
- **Gameplay/ECS** owns applying damage and effects once. A `BallisticEvent`
  must not be replayed after a retry or sent twice over the network.

## Rules

- One projectile solver. Do not keep both the old `foreplay-fps` ballistics
  path and Sisko live for the same shot. When integrating, make the adapter
  and parity tests in ENGINE R&D, then remove the old authoritative path.
- Advance at the host's fixed tick (the existing vehicle/avatar rigs use
  120 Hz; a game can choose another declared tick). Never advance a projectile
  from a render frame.
- Targets are snapshots with stable entity ids. A hit event is a proposal for
  the health authority, not permission to mutate arbitrary entities.
- No hit, damage or armour tuning constants in UI code. Use typed tuning where
  the existing system provides it.

## Verify

In an **ENGINE R&D** checkout that declares Sisko:

```sh
cargo test --locked -p sisko-core
```

The upstream release also provides a small GPL demo (`cargo run -p sisko-demo`).
The combat design record is not in this checkout. Here, run the relevant
existing `foreplay-fps`/gameplay tests for the path you actually touched.
