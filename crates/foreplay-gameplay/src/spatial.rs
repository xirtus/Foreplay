// SPDX-License-Identifier: MPL-2.0
//! Body-relative prediction over existing supports. Read-only: neither a step
//! of WorldField nor a source of locomotion, collision or buoyancy.
use crate::WorldQuery;
use bevy_math::{Quat, Vec3};
use foreplay_core::causal_field::{GaussianKernel3, ResponseEnv, ResponsePalette, WorldField};

#[derive(Debug, Clone, Copy)]
pub struct Observer {
    pub base: Vec3,
    pub velocity: Vec3,
    pub facing: Vec3,
    pub height: f32,
    pub hands: [Vec3; 2],
    pub feet: [Vec3; 2],
}
#[derive(Debug, Clone, Copy, Default)]
pub struct Probe {
    pub at: Vec3,
    pub known: f32,
    pub grip: f32,
    pub sink: f32,
    pub snow: f32,
    pub immersion: f32,
    pub wet: f32,
    pub track: f32,
    pub temperature: f32,
    pub current: [f32; 2],
}
#[derive(Debug, Clone, Copy)]
pub struct Forecast {
    pub feet: [Probe; 2],
    pub path: [Probe; 5],
    pub duck: f32,
    pub blocked: bool,
    pub climb: f32,
    pub crowd: f32,
    pub reach: [f32; 2],
    pub hazard: f32,
    pub confidence: f32,
}
impl Forecast {
    /// Anticipate powder, but only blend into swimming on actual immersion.
    pub fn mix(&self, height: f32) -> [f32; 3] {
        let h = height.clamp(0.5, 3.);
        let sub = ((self.path[0].immersion / h - 0.34) / 0.38).clamp(0., 1.);
        let aqua = sub * sub * (3. - 2. * sub);
        let deep = (self.path[0].snow * 0.72 + self.path[1].snow * 0.28) / (0.17 * h);
        let powder = deep.clamp(0., 1.) * (1. - aqua);
        [(1. - aqua - powder).max(0.), powder, aqua]
    }
}
/// Surface owner supplies actual loose cover above support in metres.
/// Positions of props and neighbours must have passed game visibility tests.
pub struct Perception<'a, W: ?Sized> {
    pub world: &'a W,
    pub field: &'a WorldField,
    pub palette: &'a ResponsePalette,
    pub env: &'a ResponseEnv,
    pub cover: &'a dyn Fn(Vec3) -> f32,
}
impl<W: WorldQuery + ?Sized> Perception<'_, W> {
    fn probe(&self, center: Vec3, yaw: Quat, sigma: Vec3, t: f32) -> Probe {
        let at = center.with_y(self.world.ground_below(center));
        let mut out = Probe {
            at,
            ..Default::default()
        };
        let Some(kernel) = GaussianKernel3::new(at, sigma, yaw) else {
            return out;
        };
        let mut total = 0.;
        for x in [-1., 0., 1.] {
            for z in [-1., 0., 1.] {
                let sample = at + yaw * (sigma * Vec3::new(x, 0., z));
                let p = sample.with_y(self.world.ground_below(sample.with_y(center.y)));
                let Some(k) = kernel.weight_within_three_sigma(p) else {
                    continue;
                };
                let k = k as f32;
                total += k;
                out.snow += k * (self.cover)(p).max(0.);
                if let Some(c) = self.field.get_cell(self.field.world_to_cell(p)) {
                    let e = self
                        .palette
                        .get(c.response_palette_id())
                        .evaluate(c, self.env);
                    out.grip += k * e.friction_mu;
                    out.wet += k * e.wetness;
                    out.track += k * c.rut_depth_m().max(0.);
                    out.sink += k * e.sinkage_m;
                    out.temperature += k * c.temperature_c();
                    out.known += k;
                }
            }
        }
        if out.known > 0. {
            out.grip /= out.known;
            out.wet /= out.known;
            out.sink /= out.known;
            out.temperature /= out.known;
            out.track /= out.known;
        }
        if total > 0. {
            out.known /= total;
            out.snow /= total;
        }
        if let Some(w) = self.world.water_at(at, t) {
            out.immersion = (w.height - at.y).max(0.);
            if out.immersion > 0. {
                out.current = w.flow.to_array();
            }
        }
        out
    }
    pub fn predict(
        &self,
        o: Observer,
        t: f32,
        holds: &[Vec3],
        others: &[Vec3],
    ) -> Option<Forecast> {
        if !o.base.is_finite()
            || !o.velocity.is_finite()
            || !o.facing.is_finite()
            || !(0.5..=3.).contains(&o.height)
            || !t.is_finite()
            || o.hands.iter().chain(o.feet.iter()).any(|v| !v.is_finite())
        {
            return None;
        }
        let velocity = o.velocity.with_y(0.);
        let dir = velocity
            .try_normalize()
            .or_else(|| o.facing.with_y(0.).try_normalize())
            .unwrap_or(Vec3::Z);
        let yaw = Quat::from_rotation_y(dir.x.atan2(dir.z));
        let scale = o.height / 1.75;
        let length = (0.28 * scale + velocity.length() * 1.15).min(6.);
        let feet = o
            .feet
            .map(|p| self.probe(p, yaw, Vec3::new(0.055, 0.10, 0.12) * scale, t));
        let path = std::array::from_fn(|i| {
            let d = i as f32 * length * 0.25;
            self.probe(
                o.base + dir * d,
                yaw,
                Vec3::new(0.14 * scale, 0.22 * scale, 0.12 * scale + d * 0.15),
                t,
            )
        });
        let mut f = Forecast {
            feet,
            path,
            duck: 0.,
            blocked: false,
            climb: 0.,
            crowd: 0.,
            reach: [0.; 2],
            hazard: 0.,
            confidence: 0.,
        };
        let mut sum = 0.;
        for (i, p) in path.iter().enumerate() {
            let d = i as f32 * 0.25;
            let w = 1. - d * 0.55;
            sum += w;
            f.confidence += w * p.known;
            f.hazard = f
                .hazard
                .max(w * p.known * ((0.55 - p.grip) / 0.45).clamp(0., 1.));
            if i > 0 {
                f.climb = f.climb.max(p.at.y - path[i - 1].at.y);
            }
            let radius = 0.18 * scale;
            let blocked = |height| self.world.blocked_span(p.at, radius, height);
            if blocked(o.height) {
                if blocked(o.height * 0.74) {
                    f.blocked = true;
                    break;
                }
                f.duck = f.duck.max((1.45 - d).min(1.));
            }
        }
        f.confidence /= sum;
        let hips = o.base + Vec3::Y * o.height * 0.54;
        let space = GaussianKernel3::new(
            hips + dir * length * 0.28,
            Vec3::new(0.46 * scale, 0.55 * scale, 0.48 * scale + length * 0.22),
            yaw,
        )?;
        for &p in others {
            f.crowd = f
                .crowd
                .max(space.weight_within_three_sigma(p).unwrap_or_default() as f32);
        }
        for (i, hand) in o.hands.iter().enumerate() {
            let palm = GaussianKernel3::new(*hand, Vec3::splat(0.19 * scale), yaw)?;
            for &hold in holds {
                if hold.distance(hips) < 0.65 * o.height {
                    f.reach[i] = f.reach[i]
                        .max(palm.weight_within_three_sigma(hold).unwrap_or_default() as f32);
                }
            }
        }
        Some(f)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::{ResponseCardId, WorldFieldCell32};
    #[test]
    fn dry_approach_and_no_phantom_support() {
        let world = crate::testworld::TestWorld::flat();
        let mut field = WorldField::new(0.25);
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let o = Observer {
            base: Vec3::ZERO,
            height: 1.75,
            velocity: Vec3::Z,
            facing: Vec3::Z,
            hands: [Vec3::Y; 2],
            feet: [Vec3::ZERO; 2],
        };
        let see = |field: &WorldField, o: Observer| {
            Perception {
                world: &world,
                field,
                palette: &palette,
                env: &env,
                cover: &|v| if v.z > 0.27 { 0.35 } else { 0. },
            }
            .predict(o, 0., &[Vec3::Y], &[Vec3::Y + Vec3::Z * 0.4])
            .unwrap()
        };
        let f = see(&field, o);
        assert_eq!(f.confidence, 0.);
        assert_eq!(f.hazard, 0.);
        assert!(f.crowd > 0.9 && f.reach[0] > 0.95);
        assert!(f.mix(o.height)[1] > 0.05);
        assert_eq!(f.mix(o.height)[2], 0.);
        for i in -5..9 {
            for j in -9..9 {
                field.set_cell(
                    field.world_to_cell(Vec3::new(i as f32 * 0.25, 0., j as f32 * 0.25)),
                    WorldFieldCell32::with_card(ResponseCardId::DryTimber, 1.),
                );
            }
        }
        let f = see(
            &field,
            Observer {
                velocity: Vec3::NEG_Z,
                ..o
            },
        );
        assert!(f.confidence > 0.98);
        assert_eq!(f.mix(o.height), [1., 0., 0.]);
    }
}

/// A visible patch supplied by collision or nav geometry, in metres.
/// Half extents are measured along and across the walkable top.
#[derive(Clone, Copy, Debug)]
pub struct Opportunity {
    pub point: Vec3,
    pub half_extent: [f32; 2],
    pub normal: Vec3,
    pub overhead: f32,
    pub grippable: bool,
}
/// Graded options for an Eris planner. The game must confirm clearance and
/// load-bearing support when committing to the motion.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Affordances {
    pub stand: f32,
    pub sit: f32,
    pub vault: f32,
    pub climb: f32,
    pub grasp: [f32; 2],
    pub warmth: f32,
    pub avoid_heat: f32,
}
impl Observer {
    /// Body proportions and preferred temperatures here are gameplay tuning.
    pub fn assess(self, patch: Opportunity, probe: Probe) -> Option<Affordances> {
        if !self.base.is_finite()
            || !patch.point.is_finite()
            || !(0.5..=3.).contains(&self.height)
            || patch.half_extent.iter().any(|x| !x.is_finite() || *x < 0.)
            || !patch.overhead.is_finite()
            || patch.overhead < 0.
        {
            return None;
        }
        let h = self.height;
        let up = patch.normal.try_normalize()?.y;
        let y = (patch.point.y - self.base.y) / h;
        let horizontal = (patch.point - self.base).with_y(0.).length() / h;
        let span = patch.half_extent[0].min(patch.half_extent[1]) / h;
        let ramp = |x: f32| x.clamp(0., 1.);
        let flat = ramp((up - 0.72) / 0.25);
        let available = ramp((0.84 - horizontal) / 0.55);
        let confident = ramp(probe.known);
        let heat = ramp((probe.temperature - 44.) / 20.) * confident;
        let secure = confident * ramp(probe.grip / 0.45) * (1. - heat);
        let top = flat * secure * available;
        let grip = if patch.grippable {
            available * secure
        } else {
            0.
        };
        let mut grasp = [0.; 2];
        for (j, hand) in self.hands.into_iter().enumerate() {
            let reach = GaussianKernel3::new(hand, Vec3::splat(0.145 * h), Quat::IDENTITY)?;
            grasp[j] = grip
                * reach
                    .weight_within_three_sigma(patch.point)
                    .unwrap_or_default() as f32;
        }
        let seated = ramp(1. - ((y - 0.26) / 0.11).abs()) * ramp((span - 0.06) / 0.07);
        Some(Affordances {
            stand: top
                * ramp((span - 0.04) / 0.05)
                * ramp((patch.overhead / h - 0.90) / 0.12)
                * ramp((0.31 - y.abs()) / 0.12),
            sit: top * seated * ramp((patch.overhead / h - 0.52) / 0.1),
            vault: grip
                * ramp((0.53 - y) / 0.13)
                * ramp((y - 0.12) / 0.1)
                * ramp((0.22 - span) / 0.13),
            climb: grip * ramp((y - 0.24) / 0.18) * ramp((1.12 - y) / 0.2),
            grasp,
            warmth: confident * available * ramp((probe.temperature - 17.) / 17.) * (1. - heat),
            avoid_heat: heat * available,
        })
    }
}
#[cfg(test)]
mod affordance_tests {
    use super::*;
    #[test]
    fn the_same_ledge_is_a_seat_or_a_climb_and_heat_changes_both() {
        let observer = Observer {
            feet: [Vec3::ZERO; 2],
            height: 1.8,
            base: Vec3::ZERO,
            facing: Vec3::Z,
            velocity: Vec3::ZERO,
            hands: [Vec3::Y * 0.5, Vec3::Y],
        };
        let ledge = Opportunity {
            point: Vec3::Y * 0.47,
            half_extent: [0.34; 2],
            normal: Vec3::Y,
            grippable: true,
            overhead: 2.,
        };
        let site = Probe {
            grip: 0.6,
            known: 1.,
            temperature: 29.,
            ..Default::default()
        };
        let high = observer.assess(ledge, site).unwrap();
        let low = Observer {
            height: 1.0,
            ..observer
        }
        .assess(ledge, site)
        .unwrap();
        assert!(high.sit > 0.9 && low.sit == 0. && low.climb > high.climb);
        assert!(high.grasp[0] > high.grasp[1]);
        let hot = observer
            .assess(
                ledge,
                Probe {
                    temperature: 91.,
                    ..site
                },
            )
            .unwrap();
        assert!(hot.avoid_heat > 0.95 && hot.sit == 0. && hot.grasp == [0.; 2]);
        assert_eq!(
            observer.assess(ledge, Probe::default()).unwrap(),
            Affordances::default()
        );
    }
}
