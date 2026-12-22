# Foreplay CitySample Mass-Vehicles & Traffic Lane Controller (`Tier 0` Scaffold)

A deterministic, **`MPL-2.0`** vehicle physics and autonomous city-traffic template built atop **`foreplay-physics::vehicle`** (`RaycastVehicle`, `TransmissionGearbox`, and `TrafficVehicleFollower`).

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown vehicle powertrain and IDM traffic lane specs only — zero `.uasset`, `.umap`, or heavy media binaries are copied into Git.

---

## 1. Architecture Overview

| Subsystem | Crate (`MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **4-Wheel Raycast Chassis** | `foreplay-physics::vehicle::RaycastVehicle` | Spring-damper suspension, Ackermann steering geometry, Pacejka-lite lateral grip with handbrake drift, and bit-exact rollback snapshots |
| **Multi-Gear Powertrain** | `foreplay-physics::vehicle::TransmissionGearbox` | Multi-gear ratios + final drive, automatic upshift/downshift RPM hysteresis + cooldown, normalized torque curve, quadratic aero drag, and speed-squared downforce |
| **Mass Traffic Lane Follower** | `foreplay-physics::vehicle::TrafficVehicleFollower` | Intelligent Driver Model (IDM) headway spacing and emergency braking so city traffic stops smoothly behind queued vehicles |

---

## 2. Quickstart Verification

```bash
cargo test -p foreplay-physics && cargo clippy -p foreplay-physics --all-targets -- -D warnings
```
