//! Oxide survival vitals driving the hero's body.
//!
//! [`OxideBody`] owns the hero's `oxide_mst::vitals::PlayerVitals` (health,
//! stamina, food, hydration, energy, oxygen, status effects) and steps the
//! [`Avatar`] through it, so one meter is the truth for every system:
//! - Oxide runs sprint drain and regen (15/s, MST numbers); the rig spends
//!   only its action costs (jump 10, slide, climb, wall boost, hang), which
//!   Oxide charges through `spend_stamina` (so they also cost food and water).
//! - Hard landings use Oxide's fall damage (`compute_fall_damage`, above
//!   13 m/s) instead of the rig's own; damage dealt to `avatar.health` by
//!   anything else (combat) between steps is applied to the vitals.
//! - Diving marks the vitals submerged (wet, oxygen), Oxide's speed
//!   multiplier (cold, encumbered, starving) scales the stick.

use crate::avatar::{Avatar, AvatarEvent, AvatarInput};
use crate::{AvatarMode, WorldQuery};
pub use oxide_mst::vitals::{compute_fall_damage, HitBone, PlayerVitals};
pub use oxide_mst::MstRegistry;

/// The hero's body with Oxide survival vitals.
#[derive(Debug)]
pub struct OxideBody {
    pub vitals: PlayerVitals,
    pub registry: MstRegistry,
    /// Apply MST fall damage on hard landings (off when the game has its own
    /// landing damage path, e.g. one that also throws a ragdoll).
    pub fall_damage: bool,
}

impl OxideBody {
    /// Default MST vitals with the built-in catalogs (status effects).
    pub fn new() -> Result<Self, oxide_mst::MstError> {
        Ok(Self { vitals: PlayerVitals::default(), registry: MstRegistry::builtin()?, fall_damage: true })
    }

    /// 0..1 meters for a HUD: (health, stamina, food, hydration, energy).
    #[must_use]
    pub fn meters(&self) -> [f32; 5] {
        let v = &self.vitals;
        let f = |a: f32, b: f32| (a / b.max(1e-3)).clamp(0.0, 1.0);
        [f(v.health, v.max_health), f(v.stamina, v.max_stamina), f(v.food, v.max_food), f(v.hydration, v.max_hydration), f(v.energy, v.max_energy)]
    }

    #[must_use]
    pub fn dead(&self) -> bool {
        self.vitals.dead
    }

    /// Drink (fresh water) or eat: add to hydration / food.
    pub fn drink(&mut self, amount: f32) {
        self.vitals.hydration = (self.vitals.hydration + amount).min(self.vitals.max_hydration);
    }

    pub fn eat(&mut self, amount: f32) {
        self.vitals.food = (self.vitals.food + amount).min(self.vitals.max_food);
    }

    /// Step the avatar one 120 Hz tick through the vitals.
    pub fn step(&mut self, avatar: &mut Avatar, input: &AvatarInput, world: &dyn WorldQuery, t: f32) {
        let dt = crate::SIM_DT;
        let v = &mut self.vitals;
        // damage dealt to the body since the last step (combat, explosions)
        let outside = v.health - avatar.health;
        if outside > 1e-3 {
            v.apply_damage(outside, HitBone::Torso);
        }
        avatar.stamina_external = true;
        let max = v.max_stamina.max(1.0);
        avatar.stamina = (v.stamina / max).clamp(0.0, 1.0);
        avatar.health = v.health;
        let s0 = avatar.stamina;

        let mut inp = *input;
        inp.mv *= v.move_speed_multiplier.clamp(0.0, 1.5);
        if v.dead || v.downed {
            inp = AvatarInput { aim_pitch: input.aim_pitch, ..AvatarInput::default() };
        }
        avatar.step_120hz(&inp, world, t);

        // action costs the rig spent (jump, slide, climb...)
        let spent = (s0 - avatar.stamina).max(0.0) * max;
        if spent > 0.0 {
            let _ = v.spend_stamina(spent.min(v.stamina));
        }
        // landings: Oxide's fall damage replaces the rig's own
        for e in avatar.events().iter().filter(|_| self.fall_damage) {
            if let AvatarEvent::HardLanding { speed } | AvatarEvent::Crashed { speed } = *e {
                v.apply_damage(compute_fall_damage(speed), HitBone::Torso);
            }
        }
        v.sprinting = avatar.mode == AvatarMode::Sprint || (avatar.mode == AvatarMode::Swim && inp.sprint);
        v.submerged = avatar.mode == AvatarMode::Dive;
        v.tick(dt, &self.registry);
        avatar.stamina = (v.stamina / max).clamp(0.0, 1.0);
        avatar.health = v.health;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testworld::TestWorld;
    use bevy_math::{Vec2, Vec3};

    fn run(b: &mut OxideBody, a: &mut Avatar, w: &TestWorld, secs: f32, t: &mut f32, inp: AvatarInput) {
        for _ in 0..(secs * 120.0).round() as usize {
            b.step(a, &inp, w, *t);
            *t += crate::SIM_DT;
        }
    }

    #[test]
    fn sprinting_drains_oxide_stamina_food_and_water_then_it_regens() {
        let w = TestWorld::flat();
        let mut b = OxideBody::new().expect("registry");
        let mut a = Avatar::new(Vec3::ZERO, 0.0);
        let mut t = 0.0;
        let food0 = b.vitals.food;
        run(&mut b, &mut a, &w, 4.0, &mut t, AvatarInput { mv: Vec2::Y, sprint: true, ..Default::default() });
        assert!(b.vitals.stamina < b.vitals.max_stamina - 40.0, "15/s sprint drain: {}", b.vitals.stamina);
        assert!((a.stamina - b.vitals.stamina / b.vitals.max_stamina).abs() < 1e-4, "one meter");
        assert!(b.vitals.food < food0, "sprinting costs food");
        let s = b.vitals.stamina;
        run(&mut b, &mut a, &w, 3.0, &mut t, AvatarInput::default());
        assert!(b.vitals.stamina > s + 5.0, "regens at rest {} -> {}", s, b.vitals.stamina);
    }

    #[test]
    fn a_jump_costs_oxides_ten_and_a_hard_fall_hurts_by_mst_rules() {
        let w = TestWorld::flat();
        let mut b = OxideBody::new().expect("registry");
        let mut a = Avatar::new(Vec3::ZERO, 0.0);
        let mut t = 0.0;
        run(&mut b, &mut a, &w, 0.3, &mut t, AvatarInput::default());
        let s = b.vitals.stamina;
        b.step(&mut a, &AvatarInput { jump: true, ..Default::default() }, &w, t);
        assert!((s - b.vitals.stamina - 10.0).abs() < 0.6, "jump cost {}", s - b.vitals.stamina);
        // 12 m drop at 19 m/s² lands at ~21 m/s
        let mut a = Avatar::new(Vec3::new(0.0, 12.0, 0.0), 0.0);
        a.mode = AvatarMode::Air;
        a.grounded = false;
        // MST: (21.4 - 13) * 1.7 = 14 damage, the shield soaks its share first
        let h = b.vitals.health + b.vitals.shield;
        run(&mut b, &mut a, &w, 1.6, &mut t, AvatarInput::default());
        let lost = h - b.vitals.health - b.vitals.shield;
        assert!(lost > 10.0 && lost < 18.0, "MST fall damage {lost}");
        assert!((a.health - b.vitals.health).abs() < 1e-3);
    }
}
