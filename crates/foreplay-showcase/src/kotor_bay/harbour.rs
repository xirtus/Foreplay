//! The SupraSurfer yacht on Foreplay's pontoon solver and the Neptune bay.
use super::geo::{at, xz};
use super::islands::{LANDINGS, Landing};
use crate::kotor_assets;
use crate::play::causal::CausalFields;
use crate::play::models::import::{self, Opts};
use crate::play::{PlayInput, TexturedDraw};
use std::sync::Arc;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::{SIM_DT, WorldQuery};
use foreplay_physics::fluid_buoyancy::{
    BuoyancyConfig, FluidDomainKind, FluidSample, FluidSurfaceSampler, RigidBuoyancyState,
    step_pontoon_buoyancy,
};

const DONOR: &str = "boats/yacht.glb";
const HALF_LEN: f32 = 4.2;
const HALF_BEAM: f32 = 1.16;

struct Water<'a>(&'a (dyn WorldQuery + Sync));

impl std::fmt::Debug for Water<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Kotor Neptune water")
    }
}

impl FluidSurfaceSampler for Water<'_> {
    fn sample_fluid(&self, p: Vec3, t: f32) -> FluidSample {
        self.0.water(p.x, p.z, t).map_or(
            FluidSample {
                surface_height: -16.0,
                ..Default::default()
            },
            |w| FluidSample {
                surface_height: w.height,
                normal: w.normal,
                flow_velocity: Vec3::new(w.flow.x, 0.0, w.flow.y),
                foam_density: w.breaking,
                domain: FluidDomainKind::Ocean,
            },
        )
    }
}

struct Yacht {
    body: RigidBuoyancyState,
    mooring: Option<usize>,
    yaw: f32,
    foam_since: f32,
}

impl Yacht {
    fn berth(index: usize) -> Self {
        let berth = LANDINGS[index];
        let away = berth.moor - berth.beach;
        let forward = Vec2::new(away.y, -away.x);
        let yaw = forward.x.atan2(forward.y);
        let body = RigidBuoyancyState {
            position: at(berth.moor, 0.04),
            rotation: Quat::from_rotation_y(yaw),
            mass: 1_140.0,
            inertia_diag: Vec3::new(1_920.0, 1_370.0, 840.0),
            ..Default::default()
        };
        Self {
            body,
            mooring: Some(index),
            yaw,
            foam_since: 0.0,
        }
    }

    fn step(
        &mut self,
        cfg: &BuoyancyConfig,
        input: Vec2,
        world: &(dyn WorldQuery + Sync),
        t: f32,
        causal: &mut CausalFields,
    ) {
        let speed = self.speed();
        if self.mooring.is_some() && input.y.abs() < 0.10 {
            let p = self.body.position;
            if let Some(w) = world.water(p.x, p.z, t) {
                self.body.position.y = w.height + 0.04;
            }
            return;
        }
        self.mooring = None;
        let throttle = input.y.clamp(-0.62, 1.0);
        let steer = input.x.clamp(-1.0, 1.0);
        let turn = (0.36 + speed * 0.21 + throttle.abs() * 0.48).min(1.28);
        self.yaw -= steer * turn * (if throttle < -0.08 { -1.0 } else { 1.0 }) * SIM_DT;
        let fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        let side = Vec3::new(fwd.z, 0.0, -fwd.x);
        let prev = self.body.position;
        self.body.linear_velocity += fwd * (throttle * 9.3 * SIM_DT);
        let f = self.body.linear_velocity.dot(fwd) * (-0.41 * SIM_DT).exp();
        let side_v = self.body.linear_velocity.dot(side) * (-4.0 * SIM_DT).exp();
        let lateral = fwd * f.clamp(-3.3, 13.8) + side * side_v;
        self.body.linear_velocity.x = lateral.x;
        self.body.linear_velocity.z = lateral.z;
        let sample = Water(world).sample_fluid(self.body.position, t);
        let pitch = (-sample.normal.dot(fwd) + throttle * 0.045).clamp(-0.19, 0.19);
        let bank = (sample.normal.dot(side) - steer * speed.min(10.0) * 0.016).clamp(-0.24, 0.24);
        let attitude = Quat::from_euler(bevy_math::EulerRot::YXZ, self.yaw, pitch, bank);
        self.body.rotation = self.body.rotation.slerp(attitude, (8.0 * SIM_DT).min(1.0));
        self.body.angular_velocity *= 0.84;
        let _ = step_pontoon_buoyancy(cfg, &mut self.body, &Water(world), t, SIM_DT);

        if !can_float(world, self.body.position, fwd, t) {
            self.body.position.x = prev.x;
            self.body.position.z = prev.z;
            self.body.linear_velocity.x *= -0.13;
            self.body.linear_velocity.z *= -0.13;
        }
        self.body.position.y = self
            .body
            .position
            .y
            .clamp(sample.surface_height - 0.62, sample.surface_height + 0.48);
        if speed > 1.0 && t - self.foam_since > (0.19 - speed * 0.010).max(0.068) {
            let stern = self.body.position - fwd * (HALF_LEN + 0.18);
            let waterline = world
                .water(stern.x, stern.z, t)
                .map_or(sample.surface_height, |w| w.height);
            causal.boat_wake(Vec3::new(stern.x, waterline + 0.04, stern.z), fwd, speed);
            self.foam_since = t;
        }
    }

    fn speed(&self) -> f32 {
        xz(self.body.linear_velocity).length()
    }

    fn matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.body.rotation, self.body.position)
    }
}

fn can_float(world: &dyn WorldQuery, p: Vec3, fwd: Vec3, t: f32) -> bool {
    let side = Vec3::new(fwd.z, 0.0, -fwd.x);
    [
        Vec3::ZERO,
        fwd * (HALF_LEN - 0.25),
        -fwd * (HALF_LEN - 0.25),
        side * HALF_BEAM,
        -side * HALF_BEAM,
    ]
    .into_iter()
    .all(|offset| {
        let sample = p + offset;
        world
            .water(sample.x, sample.z, t)
            .is_some_and(|w| w.height - world.height(sample.x, sample.z) > 0.46)
            && !world.blocked_span(sample, 0.28, 1.35)
    })
}

pub(super) struct Harbour {
    boats: [Yacht; 2],
    asset: Vec<TexturedDraw>,
    buoyancy: BuoyancyConfig,
    active: Option<usize>,
}

impl Harbour {
    /// The engine's own motor yacht, for when the local model is not there.
    fn own_yacht() -> Vec<TexturedDraw> {
        let mut mesh = crate::riviera::ready_with("boat.yacht", &[("paint", 0.0), ("seed", 0.0)])
            .solid
            .clone();
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for v in &mut mesh.vertices {
            lo = lo.min(v.pos.into());
            hi = hi.max(v.pos.into());
            // a textured part keeps its metal and roughness here
            (v.aux, v.wind) = (0.0, 0.4);
        }
        let span = hi - lo;
        let offset = Vec3::new((lo.x + hi.x) * 0.5, lo.y + span.y * 0.16, (lo.z + hi.z) * 0.5);
        vec![TexturedDraw {
            mesh: Arc::new(mesh),
            model: Mat4::from_scale(Vec3::splat(2.0 * HALF_LEN / span.z)) * Mat4::from_translation(-offset),
            albedo: Arc::new(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]))),
            normal: None,
            metal_rough: None,
            blend: false,
            wet: 0.20,
            skin: None,
        }]
    }

    pub fn load() -> Result<Self, String> {
        let asset = if kotor_assets::mounted() { Self::mounted_yacht()? } else { Self::own_yacht() };
        let mut buoyancy = BuoyancyConfig::boat_5_pontoon();
        for p in &mut buoyancy.pontoons {
            p.offset = Vec3::new(p.offset.z * 1.03, p.offset.y - 0.75, p.offset.x * 1.28);
            p.radius *= 0.84;
        }
        buoyancy.center_of_mass = Vec3::new(0.0, -0.36, -0.27);
        buoyancy.drag_axes = Vec3::new(0.68, 1.0, 0.17);
        buoyancy.reference_mass = 1_140.0;
        Ok(Self {
            boats: [Yacht::berth(0), Yacht::berth(3)],
            asset,
            buoyancy,
            active: None,
        })
    }

    fn mounted_yacht() -> Result<Vec<TexturedDraw>, String> {
        let path = kotor_assets::asset_root().join(DONOR);
        let model = import::load(
            &path,
            Opts {
                max_tex: 2048,
                textures: true,
            },
        )
        .map_err(|e| {
            format!(
                "Mount the original SupraSurfer {} at {}: {e}",
                DONOR,
                path.display()
            )
        })?;
        let (lo, hi) = model.bounds();
        let span = hi - lo;
        if !span.is_finite() || span.min_element() < 0.001 || model.triangle_count() < 1_000 {
            return Err("SupraSurfer yacht is missing detailed, valid hull geometry".into());
        }

        let mut rotation = if span.x > span.z {
            Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2)
        } else {
            Quat::IDENTITY
        };
        let center = (lo + hi) * 0.5;
        let max_len = span.x.max(span.z);
        let mut tip = [Vec2::new(f32::INFINITY, f32::NEG_INFINITY); 2];
        for p in &model.parts {
            for v in &p.mesh.vertices {
                let q = rotation * (Vec3::from(v.pos) - center);
                if q.z.abs() > max_len * 0.415 && q.y < span.y * 0.10 {
                    let i = usize::from(q.z > 0.0);
                    tip[i].x = tip[i].x.min(q.x);
                    tip[i].y = tip[i].y.max(q.x);
                }
            }
        }
        let width = |r: Vec2| if r.is_finite() { r.y - r.x } else { 0.0 };
        if width(tip[0]) + max_len * 0.015 < width(tip[1]) {
            rotation = Quat::from_rotation_y(std::f32::consts::PI) * rotation;
        }
        let scale = 2.0 * HALF_LEN / max_len;
        let offset = Vec3::new(center.x, lo.y + span.y * 0.16, center.z);
        let fit = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            rotation,
            rotation * -offset * scale,
        );
        let asset = model
            .parts
            .iter()
            .map(|p| {
                let m = &model.materials[p.material];
                TexturedDraw {
                    mesh: p.mesh.clone(),
                    model: fit,
                    albedo: m.albedo.clone(),
                    normal: m.normal.clone(),
                    metal_rough: m.metal_rough.clone(),
                    blend: m.blend,
                    wet: 0.20,
                    skin: None,
                }
            })
            .collect();
        eprintln!(
            "[kotor-bay] original SupraSurfer yacht: {} triangles, {:.2} m fitted width ({:?} source span)",
            model.triangle_count(),
            span.x.min(span.z) * scale,
            span
        );
        Ok(asset)
    }

    pub fn is_aboard(&self) -> bool {
        self.active.is_some()
    }

    pub fn near_boarding(&self, feet: Vec3) -> Option<usize> {
        self.boats
            .iter()
            .enumerate()
            .filter_map(|(i, yacht)| {
                let berth = LANDINGS[yacht.mooring?];
                let distance = xz(feet).distance_squared(berth.beach);
                (distance <= 2.75_f32.powi(2) && (feet.y - berth.datum).abs() < 1.75)
                    .then_some((i, distance))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(index, _)| index)
    }

    pub fn board(&mut self, feet: Vec3) -> bool {
        self.active = self.near_boarding(feet);
        self.is_aboard()
    }

    fn arrival(&self) -> Option<usize> {
        let active = self.active?;
        let yacht = &self.boats[active];
        (yacht.speed() < 2.4).then_some(())?;
        LANDINGS
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                !self
                    .boats
                    .iter()
                    .enumerate()
                    .any(|(i, other)| i != active && other.mooring == Some(*index))
            })
            .map(|(index, berth)| (index, xz(yacht.body.position).distance_squared(berth.moor)))
            .filter(|(_, d)| *d < 12.2_f32.powi(2))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(index, _)| index)
    }

    pub fn leave(&mut self, world: &dyn WorldQuery) -> Option<(Vec3, f32)> {
        let index = self.arrival()?;
        let active = self.active?;
        let berth = LANDINGS[index];
        let feet = at(berth.beach, world.height(berth.beach.x, berth.beach.y));
        if world.blocked_span(feet, 0.30, 1.8) || feet.y < 0.5 {
            return None;
        }
        self.boats[active] = Yacht::berth(index);
        self.active = None;
        let land = berth.beach - berth.moor;
        Some((feet, land.x.atan2(land.y)))
    }

    pub fn step(
        &mut self,
        input: &PlayInput,
        water: &(dyn WorldQuery + Sync),
        t: f32,
        causal: &mut CausalFields,
    ) {
        for (i, boat) in self.boats.iter_mut().enumerate() {
            let pilot = if Some(i) == self.active {
                input.mv
            } else {
                Vec2::ZERO
            };
            boat.step(&self.buoyancy, pilot, water, t, causal);
        }
    }

    pub fn camera_anchor(&self) -> Option<(Vec3, Quat, f32)> {
        let yacht = &self.boats[self.active?];
        Some((yacht.body.position, yacht.body.rotation, yacht.speed()))
    }

    pub fn draws(&self, eye: Vec3, textured: &mut Vec<TexturedDraw>) {
        for boat in &self.boats {
            if eye.distance_squared(boat.body.position) > 1_900.0_f32.powi(2) {
                continue;
            }
            textured.extend(self.asset.iter().map(|part| TexturedDraw {
                model: boat.matrix() * part.model,
                ..part.clone()
            }));
        }
    }

    pub fn caption(&self) -> Option<String> {
        let yacht = &self.boats[self.active?];
        if let Some(index) = self.arrival() {
            return Some(format!(
                "{}   F tie up and step ashore",
                LANDINGS[index].label
            ));
        }
        let p = xz(yacht.body.position);
        let nearest = LANDINGS
            .iter()
            .filter(|berth| {
                !self.boats.iter().any(|boat| {
                    boat.mooring
                        .is_some_and(|i| LANDINGS[i].beach == berth.beach)
                })
            })
            .min_by(|a, b| {
                p.distance_squared(a.moor)
                    .total_cmp(&p.distance_squared(b.moor))
            })?;
        let direction = nearest.moor - p;
        let relative = (direction.x.atan2(direction.y) - yacht.yaw + std::f32::consts::PI)
            .rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        let turn = if relative.abs() < 0.22 {
            "ahead"
        } else if relative > 0.0 {
            "port"
        } else {
            "starboard"
        };
        Some(format!(
            "{:.1} kn   {} {:.0} m {}   ease off near quay",
            yacht.speed() * 1.94384,
            nearest.label,
            direction.length(),
            turn
        ))
    }

    pub fn verify_route(
        &mut self,
        water: &(dyn WorldQuery + Sync),
        causal: &mut CausalFields,
    ) -> Result<[f32; 3], String> {
        for berth in LANDINGS {
            let feet = at(berth.beach, water.height(berth.beach.x, berth.beach.y));
            if feet.y < 0.5 || water.blocked_span(feet, 0.30, 1.75) {
                return Err(format!(
                    "{} has no clear dry gangway ({feet:?})",
                    berth.label
                ));
            }
            if water.water(berth.moor.x, berth.moor.y, 0.0).is_none() {
                return Err(format!(
                    "{} has no Neptune water at its yacht berth",
                    berth.label
                ));
            }
        }
        let mut travelled = [0.0; 3];
        let mut time = 0.0;
        for (leg, (from, to)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
            if !self.board(at(LANDINGS[from].beach, LANDINGS[from].datum)) {
                return Err(format!("Could not board at {}", LANDINGS[from].label));
            }
            let i = self.active.expect("boarded boat");
            let origin = self.boats[i].body.position;
            let mut arrived = None;
            for _ in 0..15_600 {
                let boat = &self.boats[i];
                let delta = LANDINGS[to].moor - xz(boat.body.position);
                let angle = delta.x.atan2(delta.y);
                let err = (angle - boat.yaw + std::f32::consts::PI)
                    .rem_euclid(std::f32::consts::TAU)
                    - std::f32::consts::PI;
                let forward = Vec3::new(boat.yaw.sin(), 0.0, boat.yaw.cos());
                let current = boat.body.linear_velocity.dot(forward);
                let speed = (delta.length() * 0.115).min(11.0) * err.cos().max(0.2);
                let throttle = ((speed - current) * 0.39 + speed * 0.042).clamp(-0.52, 1.0);
                let command = PlayInput {
                    mv: Vec2::new((-err * 1.32).clamp(-1.0, 1.0), throttle),
                    ..Default::default()
                };
                self.step(&command, water, time, causal);
                time += SIM_DT;
                if self.arrival() == Some(to) {
                    arrived = Some(self.boats[i].body.position);
                    break;
                }
            }
            let Some(end) = arrived else {
                let end = self.boats[i].body.position;
                return Err(format!(
                    "Yacht did not reach {} from {}, ended at {end:?}",
                    LANDINGS[to].label, LANDINGS[from].label
                ));
            };
            let Some((feet, _)) = self.leave(water) else {
                return Err(format!(
                    "Yacht reached {} but the gangway would not clear",
                    LANDINGS[to].label
                ));
            };
            if xz(feet).distance(LANDINGS[to].beach) > 0.02 {
                return Err(format!(
                    "Yacht berth returned the player to the wrong island near {feet:?}"
                ));
            }
            travelled[leg] = xz(end - origin).length();
        }
        Ok(travelled)
    }

    pub fn landing_spawn(index: usize) -> (Vec3, f32) {
        let Landing {
            beach, moor, datum, ..
        } = LANDINGS[index];
        let out = moor - beach;
        (at(beach, datum), out.x.atan2(out.y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_gameplay::neptune_water::{NeptuneWater, OceanCascade6};
    use foreplay_gameplay::testworld::TestWorld;

    #[test]
    fn crossing_floats_steers_and_keeps_hull_in_water() {
        let bed = TestWorld::with_ground(|_, _| -8.0);
        let sea = OceanCascade6::flat(0.0);
        let water = NeptuneWater::new(&bed, &sea);
        let mut yaw_start = Yacht::berth(0);
        let p = yaw_start.body.position;
        let mut splats = CausalFields::bare(0.0);
        let cfg = BuoyancyConfig::boat_5_pontoon();
        for i in 0..360 {
            yaw_start.step(
                &cfg,
                Vec2::new(0.38, 0.80),
                &water,
                i as f32 * SIM_DT,
                &mut splats,
            );
        }
        assert!(xz(yaw_start.body.position).distance(xz(p)) > 8.0);
        assert!(yaw_start.body.position.y.abs() < 0.65);
        assert!((yaw_start.yaw - Yacht::berth(0).yaw).abs() > 0.35);
        assert!(splats.splat_count() > 4);
    }
}
