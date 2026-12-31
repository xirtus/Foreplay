// SPDX-License-Identifier: MPL-2.0
//! A bounded pool of mass-bearing tire clumps with deterministic settling.

use crate::rainline::{Mesh, Vertex, snow_impact};
use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};

const MAX_CLUMPS: usize = 128;
const MIN_EMISSION_KG: f64 = 0.003;
const STEP: f32 = 1.0 / 120.0;

#[derive(Clone, Debug, PartialEq)]
struct Clump {
    id: u32,
    position: [f32; 3],
    velocity: [f32; 3],
    mass_kg: f64,
    density_kg_m3: f32,
    material: [f32; 3],
    tumble_rad: f32,
    bounces: u8,
    settled: bool,
    cap_land_pending: bool,
}

impl Clump {
    fn radius_m(&self) -> f32 {
        (self.mass_kg as f32 * (0.75 / std::f32::consts::PI) / self.density_kg_m3).cbrt()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ClumpSave {
    #[serde(with = "clump_rows")]
    clumps: Vec<Clump>,
    emitted_kg: f64,
    returned_kg: f64,
    fines_kg: f64,
    serial: u32,
    settled_events: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    cap_deposited_kg: f64,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

mod clump_rows {
    use super::{Clump, MAX_CLUMPS};
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};
    use std::fmt::Write;

    const WORDS: usize = 15;
    const WIDTH: usize = 8 * WORDS;

    pub(super) fn serialize<S: Serializer>(
        packets: &[Clump],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        // Hex rows keep finite float bits exact and the 8 MiB player slot
        // bounded even when both terrain journals and all packets are full.
        let mut rows = String::with_capacity(packets.len() * WIDTH);
        for packet in packets {
            let bits = packet.mass_kg.to_bits();
            let fields = [packet.id]
                .into_iter()
                .chain(packet.position.map(f32::to_bits))
                .chain(packet.velocity.map(f32::to_bits))
                .chain([
                    bits as u32,
                    (bits >> 32) as u32,
                    packet.density_kg_m3.to_bits(),
                ])
                .chain(packet.material.map(f32::to_bits))
                .chain([
                    packet.tumble_rad.to_bits(),
                    u32::from(packet.bounces)
                        | (u32::from(packet.settled) << 8)
                        | (u32::from(packet.cap_land_pending) << 9),
                ]);
            for value in fields {
                write!(rows, "{value:08x}").expect("formatting a String cannot fail");
            }
        }
        serializer.serialize_str(&rows)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Clump>, D::Error> {
        let rows = String::deserialize(deserializer)?;
        if rows.len() > MAX_CLUMPS * WIDTH || !rows.len().is_multiple_of(WIDTH) || !rows.is_ascii()
        {
            return Err(D::Error::custom(
                "invalid packed Rainline snow clump row length",
            ));
        }
        (0..rows.len() / WIDTH)
            .map(|index| {
                let start = index * WIDTH;
                let mut fields = [0_u32; WORDS];
                for (word, field) in fields.iter_mut().enumerate() {
                    let offset = start + word * 8;
                    *field = u32::from_str_radix(&rows[offset..offset + 8], 16)
                        .map_err(D::Error::custom)?;
                }
                let [
                    id,
                    px,
                    py,
                    pz,
                    vx,
                    vy,
                    vz,
                    lo,
                    hi,
                    density,
                    r,
                    g,
                    b,
                    tumble,
                    flags,
                ] = fields;
                if flags & !0x303 != 0 {
                    return Err(D::Error::custom("invalid packed Rainline snow clump flags"));
                }
                Ok(Clump {
                    id,
                    position: [px, py, pz].map(f32::from_bits),
                    velocity: [vx, vy, vz].map(f32::from_bits),
                    mass_kg: f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)),
                    density_kg_m3: f32::from_bits(density),
                    material: [r, g, b].map(f32::from_bits),
                    tumble_rad: f32::from_bits(tumble),
                    bounces: (flags & 3) as u8,
                    settled: flags & 0x100 != 0,
                    cap_land_pending: flags & 0x200 != 0,
                })
            })
            .collect()
    }
}

#[derive(Debug, Default)]
pub(super) struct SnowClumps {
    state: ClumpSave,
    revision: u64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct SnowClumpReceipt {
    pub airborne: usize,
    pub settled: usize,
    pub airborne_kg: f64,
    pub settled_kg: f64,
    /// Fractions below the precision of the destination terrain cell.
    pub fines_kg: f64,
    pub emitted_kg: f64,
    pub returned_kg: f64,
    pub residual_kg: f64,
    pub emitted_clumps: u32,
    pub settled_events: u32,
    pub cap_deposited_kg: f64,
}

pub(super) struct TireThrow {
    pub position: Vec3,
    pub direction: Vec2,
    pub speed_mps: f32,
    pub half_width_m: f32,
    pub requested_kg: f64,
    pub density_kg_m3: f32,
    /// Packed fraction, liquid fraction, visible dirt concentration.
    pub material: [f32; 3],
}

impl SnowClumps {
    pub(super) fn restore(state: ClumpSave) -> Result<Self, String> {
        let finite_nonnegative = |value: f64| value.is_finite() && value >= 0.0;
        if state.clumps.len() > MAX_CLUMPS
            || !finite_nonnegative(state.emitted_kg)
            || !finite_nonnegative(state.returned_kg)
            || !finite_nonnegative(state.fines_kg)
            || !finite_nonnegative(state.cap_deposited_kg)
            || state.cap_deposited_kg > state.returned_kg
            || state.settled_events > state.serial
            || state.clumps.windows(2).any(|pair| pair[0].id >= pair[1].id)
            || state.clumps.iter().any(|clump| {
                clump.id == 0
                    || clump.id > state.serial
                    || !clump.mass_kg.is_finite()
                    || !(0.0..=0.14).contains(&clump.mass_kg)
                    || clump.mass_kg == 0.0
                    || !(80.0..=900.0).contains(&clump.density_kg_m3)
                    || !Vec3::from_array(clump.position).is_finite()
                    || !Vec3::from_array(clump.velocity).is_finite()
                    || clump
                        .material
                        .iter()
                        .any(|value| !(0.0..=1.0).contains(value))
                    || !clump.tumble_rad.is_finite()
                    || clump.bounces > 2
            })
        {
            return Err("invalid Rainline snow clump checkpoint".into());
        }
        let result = Self { state, revision: 0 };
        let receipt = result.receipt();
        if receipt.residual_kg.abs() > 1.0e-8 * receipt.emitted_kg.max(1.0) {
            return Err("Rainline snow clump checkpoint does not balance".into());
        }
        Ok(result)
    }

    pub(super) fn checkpoint(&self) -> ClumpSave {
        self.state.clone()
    }

    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn receipt(&self) -> SnowClumpReceipt {
        let mut airborne = 0;
        let mut airborne_kg = 0.0;
        let mut settled_kg = 0.0;
        for clump in &self.state.clumps {
            if clump.settled {
                settled_kg += clump.mass_kg;
            } else {
                airborne += 1;
                airborne_kg += clump.mass_kg;
            }
        }
        SnowClumpReceipt {
            airborne,
            settled: self.state.clumps.len() - airborne,
            airborne_kg,
            settled_kg,
            fines_kg: self.state.fines_kg,
            emitted_kg: self.state.emitted_kg,
            returned_kg: self.state.returned_kg,
            residual_kg: self.state.emitted_kg
                - (airborne_kg + settled_kg + self.state.returned_kg + self.state.fines_kg),
            emitted_clumps: self.state.serial,
            settled_events: self.state.settled_events,
            cap_deposited_kg: self.state.cap_deposited_kg,
        }
    }

    pub(super) fn throw_from_tire(
        &mut self,
        throw: TireThrow,
        mut move_solid: impl FnMut(SolidTransfer) -> f64,
    ) {
        if throw.requested_kg < MIN_EMISSION_KG || self.state.serial > u32::MAX - 3 {
            return;
        }
        // When full, fold a settled coarse piece into the terrain column
        // before admitting another piece. Airborne pieces retain ownership.
        if self.state.clumps.len() == MAX_CLUMPS {
            let candidate = self
                .state
                .clumps
                .iter_mut()
                .enumerate()
                .find_map(|(index, clump)| {
                    if !clump.settled {
                        return None;
                    }
                    let offered = clump.mass_kg + self.state.fines_kg;
                    let accepted = move_solid(SolidTransfer::Deposit {
                        position: Vec3::from_array(clump.position).xz(),
                        kg: offered,
                        density_kg_m3: clump.density_kg_m3,
                    });
                    if accepted == 0.0 {
                        return None;
                    }
                    self.state.returned_kg += accepted;
                    let remainder = offered - accepted;
                    if remainder > 0.00010 {
                        // A nearly full terrain cell may accept only part of a
                        // clump. Keep the balance visible and try a different one.
                        self.state.fines_kg = 0.0;
                        clump.mass_kg = remainder;
                        self.revision += 1;
                        return None;
                    }
                    Some((index, remainder))
                });
            let Some((index, remainder)) = candidate else {
                return;
            };
            self.state.fines_kg = remainder;
            self.state.clumps.remove(index);
            self.revision += 1;
        }
        let direction = throw.direction.normalize_or_zero();
        let across = Vec2::new(-direction.y, direction.x);
        let speed = throw.speed_mps.clamp(0.20, 7.0);
        let count = if throw.material[0] > 0.55 || throw.requested_kg < 0.025 {
            1
        } else {
            3
        };
        let slots = MAX_CLUMPS - self.state.clumps.len();
        let count = count.min(slots);
        let mass = move_solid(SolidTransfer::Detach {
            position: throw.position.xz(),
            kg: throw.requested_kg.min(0.14),
        });
        if mass <= 0.0 {
            return;
        }
        self.state.emitted_kg += mass;
        for index in 0..count {
            self.state.serial += 1;
            let id = self.state.serial;
            let weight = if count == 3 {
                [0.54, 0.29, 0.17][index]
            } else {
                1.0 / count as f64
            };
            let side = if id % 2 == 0 { -1.0 } else { 1.0 };
            let lateral = across * side;
            let wetness = throw.material[1];
            let variation = random(id) - 0.5;
            let offset = lateral * (0.68 + variation * 0.33) * throw.half_width_m;
            let tangent = direction * (0.29 + speed * (0.37 + variation * 0.11))
                + lateral * (0.35 + speed * (0.31 + variation * 0.12));
            let vertical = (0.43 + speed * (0.42 + variation * 0.20)) * (1.0 - 0.32 * wetness);
            let mut clump = Clump {
                id,
                position: (throw.position + offset.extend(0.0).xzy()).to_array(),
                velocity: [tangent.x, vertical, tangent.y],
                mass_kg: mass * weight,
                density_kg_m3: throw.density_kg_m3.clamp(80.0, 900.0),
                material: throw.material,
                tumble_rad: random(id.wrapping_add(13)) * std::f32::consts::TAU,
                bounces: 0,
                settled: false,
                cap_land_pending: false,
            };
            clump.position[1] += 0.008 + clump.radius_m();
            self.state.clumps.push(clump);
        }
        self.revision += 1;
    }

    /// Make a detached crown patch a deterministic cluster of cohesive clumps.
    /// The caller relinquishes the whole patch only if this accepts its mass.
    pub(super) fn shed_cap(&mut self, position: Vec3, velocity: Vec3, kg: f64) -> f64 {
        let slots = MAX_CLUMPS - self.state.clumps.len();
        if !position.is_finite()
            || !velocity.is_finite()
            || !kg.is_finite()
            || kg < MIN_EMISSION_KG
            || kg > slots as f64 * 0.135
            || self.state.serial > u32::MAX - MAX_CLUMPS as u32
        {
            return 0.0;
        }
        let count = ((kg / 0.115).ceil() as usize).max(5).min(slots);
        self.state.emitted_kg += kg;
        let velocity = velocity.clamp_length_max(3.2);
        for index in 0..count {
            self.state.serial += 1;
            let id = self.state.serial;
            let angle = index as f32 * 2.3999631 + random(id) * 0.62;
            let (sin, cos) = angle.sin_cos();
            let outward = Vec3::new(cos, 0.0, sin);
            let radial = 0.035 + 0.13 * random(id.wrapping_add(31));
            let scatter = outward * (0.16 + random(id.wrapping_add(53)) * 0.46);
            let material = [0.49 + 0.28 * random(id.wrapping_add(7)), 0.12, 0.03];
            self.state.clumps.push(Clump {
                id,
                position: (position + outward * radial - Vec3::Y * (0.04 + radial * 0.4))
                    .to_array(),
                velocity: (velocity * 0.72 + scatter - Vec3::Y * (0.10 + random(id) * 0.31))
                    .to_array(),
                mass_kg: kg / count as f64,
                density_kg_m3: 232.0 + 81.0 * random(id.wrapping_add(11)),
                material,
                tumble_rad: random(id.wrapping_add(13)) * std::f32::consts::TAU,
                bounces: 0,
                settled: false,
                cap_land_pending: true,
            });
        }
        self.revision += 1;
        kg
    }

    /// Return the packed fraction at impact, retaining the exposed crumb.
    /// Each clump pays at most once, including through a cold reopen.
    pub(super) fn deposit_cap_landings(
        &mut self,
        mut deposit: impl FnMut(Vec2, f64, f32) -> f64,
    ) -> bool {
        let mut changed = false;
        for clump in self
            .state
            .clumps
            .iter_mut()
            .filter(|p| p.settled && p.cap_land_pending)
        {
            clump.cap_land_pending = false;
            let point = Vec3::from_array(clump.position).xz();
            let offered = clump.mass_kg * 0.64;
            let accepted = deposit(point, offered, clump.density_kg_m3);
            if accepted.is_finite() && accepted > 0.0 && accepted <= offered {
                let old_radius = clump.radius_m();
                clump.mass_kg -= accepted;
                clump.position[1] += (clump.radius_m() - old_radius) * 0.40;
                self.state.returned_kg += accepted;
                self.state.cap_deposited_kg += accepted;
                changed = true;
            }
        }
        self.revision += u64::from(changed);
        changed
    }

    pub(super) fn step(&mut self, ground: impl Fn(Vec2) -> f32) {
        let mut changed = false;
        for clump in self.state.clumps.iter_mut().filter(|clump| !clump.settled) {
            changed = true;
            let mut velocity = Vec3::from_array(clump.velocity);
            let mut position = Vec3::from_array(clump.position);
            velocity.y -= 9.81 * STEP;
            velocity *= if clump.material[1] > 0.3 {
                0.996
            } else {
                0.990
            };
            position += velocity * STEP;
            clump.tumble_rad += velocity.length() * (0.55 / clump.radius_m().max(0.028)) * STEP;
            let support = ground(position.xz());
            let floor = support + clump.radius_m() * 0.59;
            if position.y <= floor && velocity.y <= 0.0 {
                position.y = floor;
                if velocity.y < -0.8 && clump.bounces < 2 {
                    let bounce = 0.28 - 0.14 * clump.material[1];
                    velocity *= Vec3::new(0.44, -bounce, 0.44);
                    clump.bounces += 1;
                } else {
                    position.y = support + clump.radius_m() * 0.40;
                    velocity = Vec3::ZERO;
                    clump.tumble_rad = random(clump.id) * std::f32::consts::TAU;
                    clump.settled = true;
                    self.state.settled_events += 1;
                }
            }
            clump.position = position.to_array();
            clump.velocity = velocity.to_array();
        }
        self.revision += u64::from(changed);
    }

    pub(super) fn mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        for clump in &self.state.clumps {
            append_clump(&mut mesh, clump);
        }
        mesh
    }
}

#[cfg(test)]
pub(super) fn storage_budget_fixture() -> ClumpSave {
    let clumps = (1..=MAX_CLUMPS as u32)
        .map(|id| Clump {
            id,
            position: [34.123456, 1.9251626, 42.347168],
            velocity: [0.0; 3],
            mass_kg: 0.0625,
            density_kg_m3: 310.23556,
            material: [0.128946, 0.3124795, 0.7124562],
            tumble_rad: 3.0456119,
            bounces: 2,
            settled: true,
            cap_land_pending: false,
        })
        .collect();
    ClumpSave {
        clumps,
        emitted_kg: MAX_CLUMPS as f64 * 0.0625,
        serial: MAX_CLUMPS as u32,
        settled_events: MAX_CLUMPS as u32,
        ..Default::default()
    }
}

pub(super) enum SolidTransfer {
    Detach {
        position: Vec2,
        kg: f64,
    },
    Deposit {
        position: Vec2,
        kg: f64,
        density_kg_m3: f32,
    },
}

fn random(seed: u32) -> f32 {
    let mut hash = seed.wrapping_mul(0x9e37_79b9);
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x85eb_ca6b);
    hash ^= hash >> 13;
    (hash >> 8) as f32 / 16_777_215.0
}

fn append_clump(mesh: &mut Mesh, clump: &Clump) {
    const SIDES: u32 = 9;
    const RINGS: u32 = 4;
    let base = mesh.vertices.len() as u32;
    let position = Vec3::from_array(clump.position);
    let radius = clump.radius_m();
    let id = clump.id;
    let yaw = random(id.wrapping_add(11)) * std::f32::consts::TAU;
    let rotation = Quat::from_rotation_y(yaw)
        * if clump.settled {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_x(clump.tumble_rad)
        };
    let stretch = Vec3::new(
        1.06 + random(id) * 0.36,
        0.76 - 0.28 * clump.material[0] + 0.14 * random(id.wrapping_add(18)),
        0.84 + random(id.wrapping_add(4)) * 0.32,
    );
    let lobes = [
        Vec3::new(0.88, 0.40, 0.24),
        Vec3::new(-0.65, -0.26, 0.71),
        Vec3::new(-0.22, 0.71, -0.67),
    ];
    let offsets = [
        0.18 + 0.25 * random(id.wrapping_add(81)),
        0.19 + 0.21 * random(id.wrapping_add(20)),
        0.10 + 0.25 * random(id.wrapping_add(47)),
    ];
    let mut emit = |n: Vec3| {
        // Overlapping low-frequency lobes retain packed grains as groups.
        // Different amplitudes yield folds and shallow negative curvature
        // along the neck between grains instead of roughened ellipsoid faces.
        let mut extent = 0.82;
        let mut derivative = Vec3::ZERO;
        for (axis, weight) in lobes.iter().zip(offsets) {
            let projection = n.dot(*axis).max(0.0);
            let power = projection * projection * projection;
            extent += weight * power;
            derivative += *axis * (3.0 * projection * projection * weight);
        }
        let p = position + rotation * (n * stretch * radius * extent);
        let tangent_gradient = derivative - n * n.dot(derivative);
        let normal = rotation * ((n * extent - tangent_gradient) / stretch).normalize_or_zero();
        mesh.vertices.push(
            Vertex::new(p, normal, clump.material, snow_impact::SURFACE)
                .with_uv(n.x * 3.1 + n.y * 0.71, n.z * 3.1 + n.y * 0.63),
        );
    };
    emit(Vec3::Y);
    for row in 0..RINGS {
        let polar = std::f32::consts::PI * (row + 1) as f32 / (RINGS + 1) as f32;
        let (sin, cos) = polar.sin_cos();
        for segment in 0..SIDES {
            let angle =
                std::f32::consts::TAU * (segment as f32 + (row % 2) as f32 * 0.40) / SIDES as f32;
            let (a, b) = angle.sin_cos();
            emit(Vec3::new(b * sin, cos, a * sin));
        }
    }
    emit(Vec3::NEG_Y);
    let bottom = base + 1 + RINGS * SIDES;
    for segment in 0..SIDES {
        let next = (segment + 1) % SIDES;
        mesh.indices
            .extend_from_slice(&[base, base + 1 + next, base + 1 + segment]);
        for row in 0..RINGS - 1 {
            let upper = base + 1 + row * SIDES;
            let lower = upper + SIDES;
            mesh.indices.extend_from_slice(&[
                upper + segment,
                upper + next,
                lower + segment,
                upper + next,
                lower + next,
                lower + segment,
            ]);
        }
        let last = base + 1 + (RINGS - 1) * SIDES;
        mesh.indices
            .extend_from_slice(&[bottom, last + segment, last + next]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crown_snow_round_trip_and_landing_transfer_are_conservative() {
        let mut snow = SnowClumps::default();
        assert_eq!(
            snow.shed_cap(Vec3::Y * 2.7, Vec3::new(0.45, -0.1, 0.15), 0.85),
            0.85
        );
        let first = snow.receipt();
        assert!(first.airborne >= 5);
        assert!(first.airborne_kg > 0.84);
        for _ in 0..31 {
            snow.step(|_| 0.0);
        }
        let serialized = serde_json::to_vec(&snow.checkpoint()).unwrap();
        let mut reopened =
            SnowClumps::restore(serde_json::from_slice(&serialized).unwrap()).unwrap();
        for _ in 0..300 {
            for particles in [&mut snow, &mut reopened] {
                particles.step(|_| 0.0);
                particles.deposit_cap_landings(|_, mass, _| mass);
            }
        }
        assert_eq!(snow.checkpoint(), reopened.checkpoint());
        let settled = snow.receipt();
        assert_eq!(settled.airborne, 0);
        assert!(settled.cap_deposited_kg > 0.5);
        assert!(settled.settled_kg > 0.28);
        assert!(settled.residual_kg.abs() < 1.0e-9);
        assert!(!snow.deposit_cap_landings(|_, _, _| panic!("already deposited")));
    }

    #[test]
    fn snow_clumps_cold_resume_is_exact_and_pool_writes_conserve_mass() {
        let emit = |clumps: &mut SnowClumps| {
            clumps.throw_from_tire(
                TireThrow {
                    position: Vec3::ZERO,
                    direction: Vec2::X,
                    speed_mps: 2.0,
                    half_width_m: 0.1,
                    requested_kg: 0.09,
                    density_kg_m3: 270.0,
                    material: [0.2, 0.14, 0.08],
                },
                |operation| match operation {
                    SolidTransfer::Detach { kg, .. } | SolidTransfer::Deposit { kg, .. } => kg,
                },
            );
        };
        let mut active = SnowClumps::default();
        emit(&mut active);
        for _ in 0..20 {
            active.step(|_| 0.0);
        }
        assert_eq!(active.receipt().airborne, 3);
        let bytes = serde_json::to_vec(&active.checkpoint()).unwrap();
        let mut reopened = SnowClumps::restore(serde_json::from_slice(&bytes).unwrap()).unwrap();
        for _ in 0..250 {
            active.step(|_| 0.0);
            reopened.step(|_| 0.0);
        }
        assert_eq!(active.checkpoint(), reopened.checkpoint());
        assert_eq!(active.receipt().settled, 3);
        let mesh = active.mesh();
        mesh.validate().unwrap();
        assert!(mesh.indices.chunks_exact(3).all(|tri| {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[i as usize]);
            let raw = (Vec3::from_array(b.position) - Vec3::from_array(a.position))
                .cross(Vec3::from_array(c.position) - Vec3::from_array(a.position));
            raw.dot(Vec3::from_array(a.normal)) > 0.0
        }));
        for _ in 0..180 {
            emit(&mut active);
            for _ in 0..8 {
                active.step(|_| 0.0);
            }
        }
        let state = active.receipt();
        assert!(state.returned_kg > 0.0 && state.airborne + state.settled <= MAX_CLUMPS);
        assert!(state.residual_kg.abs() < 1.0e-9);
    }
}
