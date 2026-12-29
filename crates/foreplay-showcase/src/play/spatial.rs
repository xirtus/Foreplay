// SPDX-License-Identifier: GPL-3.0-only
//! Translate support forecasts to Eris intent and Instinct pose control.
//! The player owns locomotion input. Only NPCs accept steering corrections.
use bevy_math::Vec3;
use foreplay_eris::{
    footing::{Evidence, Footing, Intent, Place},
    living::{World, life::Id},
};
use foreplay_gameplay::spatial::Forecast;
use foreplay_motion::wade::Approach;

#[derive(Clone, Copy, Debug)]
pub enum Driver {
    Player,
    Eris,
}
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub intent: Intent,
    pub velocity: Vec3,
    pub approach: Approach,
    pub focus: Option<Vec3>,
    pub target: [f32; 3],
}
pub fn place(support: u64, p: Vec3) -> Place {
    Place(support, p.floor().as_ivec3().to_array())
}
pub struct Crossing<'a> {
    pub world: &'a World,
    pub memory: &'a Footing,
    pub second: u64,
    pub support: u64,
}
impl Crossing<'_> {
    pub fn plan(
        &self,
        id: Id,
        driver: Driver,
        forecast: &Forecast,
        velocity: Vec3,
        load_kg: [f32; 2],
        height: f32,
        track: Option<Vec3>,
    ) -> Option<Plan> {
        let here = forecast.path[0];
        let ahead = forecast.path[1];
        let tracks = track.map_or(0., |p| (1. - p.distance(ahead.at) / 0.8).clamp(0., 1.));
        let target = forecast.mix(height);
        let bearing = 1. - target[2];
        let evidence = Evidence {
            confidence: forecast.confidence,
            hazard: forecast.hazard * bearing,
            tracks: tracks * bearing,
            crowd: forecast.crowd,
        };
        let intent = self.memory.decide(
            self.world,
            id,
            place(self.support, ahead.at),
            self.second,
            evidence,
        )?;
        let mut wish = velocity;
        if matches!(driver, Driver::Eris) {
            if let Some(p) = track {
                let along = velocity.with_y(0.).normalize_or_zero();
                let delta = (p - ahead.at).with_y(0.);
                wish +=
                    (delta - along * along.dot(delta)).clamp_length_max(0.4) * intent.follow * 2.;
            }
            wish *= intent.pace;
            if forecast.blocked || forecast.climb > height * 0.29 {
                wish = Vec3::ZERO;
            }
        }
        let approach = Approach {
            grip: 1. - intent.caution,
            depth_m: ahead.snow.max(here.snow) * 0.72,
            load_kg,
            duck: forecast.duck,
        };
        let focus = if forecast.duck > 0. {
            Some(forecast.path[3].at + Vec3::Y * height * 0.82)
        } else if intent.caution > 0.28 {
            Some(forecast.path[3].at)
        } else {
            track.filter(|_| intent.follow > 0.32)
        };
        Some(Plan {
            intent,
            velocity: wish,
            approach,
            focus,
            target,
        })
    }
}

/// Town walkers use their existing surface query. A causal overlay, when
/// mounted, answers the same query. Their hand-authored routes remain intact.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct TownStep {
    previous: Option<Place>,
    next: f32,
    factor: f32,
}
impl TownStep {
    pub(super) fn fall(&mut self, w: &World, mem: &mut Footing, id: Id, p: Vec3) {
        mem.learn(id, place(0, p), w.now as u64, true);
        self.previous = None;
        self.next = 0.;
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pace(
        &mut self,
        terrain: &dyn foreplay_gameplay::WorldQuery,
        w: &World,
        mem: &mut Footing,
        id: Id,
        p: Vec3,
        dir: bevy_math::Vec2,
        now: f32,
    ) -> f32 {
        use foreplay_gameplay::{ContactKind, ContactPatch};
        if now < self.next {
            return self.factor;
        }
        self.next = now + 0.1;
        let here = place(0, p);
        if let Some(old) = self.previous.replace(here) {
            if old != here && old.1.iter().zip(here.1).all(|(a, b)| a.abs_diff(b) <= 1) {
                mem.learn(id, old, w.now as u64, false);
            }
        }
        let mut at = p + Vec3::new(dir.x, 0., dir.y) * 0.65;
        at.y = terrain.ground_below(at);
        let contact = ContactPatch {
            center: at,
            normal: Vec3::Y,
            area_m2: 0.04,
            load_n: 730.,
            velocity: Vec3::new(dir.x, 0., dir.y),
            kind: ContactKind::Foot,
        };
        let r = terrain.surface_response(&contact, now);
        let risk = ((0.45 - r.mu_static_long) / 0.4).clamp(0., 1.);
        let sense = Evidence {
            confidence: 1.,
            hazard: risk,
            ..Default::default()
        };
        let intent = mem.decide(w, id, place(0, at), w.now as u64, sense);
        // Existing mood, injury and route code own baseline speed and stops.
        self.factor = intent
            .filter(|v| {
                matches!(v.reason, foreplay_eris::footing::Reason::RememberedSlip) || risk > 0.0
            })
            .map_or(1., |v| v.pace.clamp(0.45, 1.));
        self.factor
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_gameplay::{spatial::Probe, testworld::TestWorld};
    #[test]
    fn a_remembered_fall_affects_only_the_walker_and_only_on_land() {
        let town = World::small(7);
        let id = (0..town.beings.len() as u32)
            .find(|&id| town.is_person(id) && town.can_stand(id))
            .unwrap();
        let mut m = Footing::default();
        let mut stride = TownStep::default();
        let p = Vec3::new(0.1, 0., 0.1);
        stride.fall(&town, &mut m, id, p);
        assert!(
            stride.pace(
                &TestWorld::flat(),
                &town,
                &mut m,
                id,
                p,
                bevy_math::Vec2::Y,
                1.
            ) < 0.8
        );
        let mut f = Forecast {
            feet: [Probe::default(); 2],
            path: [Probe::default(); 5],
            duck: 0.,
            blocked: false,
            climb: 0.,
            crowd: 0.,
            reach: [0.; 2],
            hazard: 1.,
            confidence: 1.,
        };
        let crossing = Crossing {
            world: &town,
            memory: &m,
            second: town.now as u64,
            support: 1,
        };
        let plan = |d, f: &Forecast| {
            crossing
                .plan(id, d, f, Vec3::Z, [0.; 2], 1.75, None)
                .unwrap()
        };
        assert_eq!(plan(Driver::Player, &f).velocity, Vec3::Z);
        let cautious = plan(Driver::Eris, &f);
        f.path[0].immersion = 2.;
        assert!(plan(Driver::Eris, &f).intent.caution < cautious.intent.caution);
        f.blocked = true;
        assert_eq!(plan(Driver::Eris, &f).velocity, Vec3::ZERO);
    }
}
