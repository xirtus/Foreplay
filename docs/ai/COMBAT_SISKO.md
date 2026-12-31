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

## Availability & Foreplay adapter

**`sisko-core` v0.1.0 (`MPL-2.0`) is pinned in `crates/foreplay-fps/Cargo.toml`**
at commit `8a31ead46aae55685357b1c3754d027ca76272cf` (tag `v0.1.0`). Do **not**
import `sisko-demo` (GPL-3.0-only) into any MPL-2.0 runtime crate.

Games and engine runtime crates should integrate through the single-authority
adapter in [`crates/foreplay-fps/src/sisko_bridge.rs`](../../crates/foreplay-fps/src/sisko_bridge.rs)
(`foreplay_fps::sisko_bridge`):

```rust
use bevy_math::Vec3;
use foreplay_fps::sisko_bridge::{
    SiskoBallisticWorld, SiskoFireRequest, SiskoHitDeliveryGate, SiskoHitZone,
    SiskoSurfaceMaterial, SiskoTargetSnapshot, SiskoWeaponBallisticProfile,
};

let mut world = SiskoBallisticWorld::new();
world
    .spawn_projectile(SiskoFireRequest {
        owner_id: 1,
        origin: Vec3::new(0.0, 1.6, 0.0),
        direction: Vec3::Z,
        profile: SiskoWeaponBallisticProfile::pulse_amp(),
    })
    .expect("valid fire request");

let targets = [SiskoTargetSnapshot {
    entity_id: 77,
    center: Vec3::new(0.0, 1.6, 5.0),
    radius: 0.35,
    hit_zone: SiskoHitZone::Head,
    surface: SiskoSurfaceMaterial::Flesh,
    current_health: 100.0,
}];
let mut gate = SiskoHitDeliveryGate::new();
let report = world.step_fixed_120hz(&[], &targets);
for proposal in &report.hit_proposals {
    if gate.try_claim(proposal) {
        // Apply `proposal.proposed_damage` once to your single health authority.
        println!(
            "apply {} damage to entity {}",
            proposal.proposed_damage, proposal.target_id
        );
    }
}
```

Legacy `foreplay_fps::ballistics` still compiles for callers not yet migrated;
do **not** run both `foreplay_fps::ballistics` and `foreplay_fps::sisko_bridge`
for the same shot.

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

Run the `foreplay-fps` Sisko bridge suite (warnings denied) and verify the
dependency pin + MPL-2.0 runtime boundary:

```sh
RUSTFLAGS="-D warnings" cargo test -p foreplay-fps --lib sisko_bridge
cargo tree -p foreplay-fps -i sisko-core
```

The upstream release also provides a standalone GPL demo (`cargo run -p sisko-demo`
in the upstream `sisko` repo); never depend on `sisko-demo` from Foreplay runtime crates.
