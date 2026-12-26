//! Oxide survival layer for the island (plugins `oxide-mst` / `hyper-survival`).
//!
//! One set of vitals, Oxide's `PlayerVitals`, is the truth for the hero:
//! - the locomotion rig is stepped through [`OxideBody`] (sprint drain,
//!   regen, action costs, food and water, wet, status effects);
//! - combat keeps its own duel state for blocking and posture, but its HP and
//!   stamina pool are mirrored from the vitals every tick, and anything that
//!   hurt the player in combat (or a fall, or a car) is charged to the vitals;
//! - kneel (crouch) in water to drink; hunger and thirst drain over time and
//!   starving / dehydration hurt by MST rules.

use super::combat::Combat;
use foreplay_gameplay::avatar::{Avatar, AvatarInput};
use foreplay_gameplay::oxide_body::{HitBone, OxideBody};
use foreplay_gameplay::{AvatarMode, WorldQuery};
use bevy_math::Vec3;

/// Hydration per second while kneeling in water.
const DRINK_RATE: f32 = 12.0;

#[derive(Debug)]
pub struct Survival {
    pub body: OxideBody,
    /// Combat HP / stamina as we last wrote them (to see what combat spent).
    hp: f64,
    st: f64,
    pub drinking: bool,
}

impl Survival {
    /// `None` if the Oxide catalogs fail to load (the game then runs without it).
    #[must_use]
    pub fn new(combat: &Combat) -> Option<Self> {
        let mut body = OxideBody::new().map_err(|e| eprintln!("[survival] Oxide registry: {e}")).ok()?;
        // the island has its own landing damage (with ragdoll); it reaches us through combat HP
        body.fall_damage = false;
        Some(Self { body, hp: combat.player.hp, st: combat.stamina.current, drinking: false })
    }

    /// Step the hero one tick with Oxide vitals in charge.
    pub fn step(&mut self, avatar: &mut Avatar, combat: &mut Combat, input: &AvatarInput, world: &dyn WorldQuery, t: f32) {
        let v = &mut self.body.vitals;
        // what combat / falls / cars did to the player since our last write
        let hp = combat.player.hp;
        if hp < self.hp - 1e-6 {
            v.apply_damage((self.hp - hp) as f32, HitBone::Torso);
        } else if hp > self.hp + 1e-6 {
            // revived or healed by the game
            v.health = (hp as f32).min(v.max_health);
            v.dead = false;
            v.downed = false;
        }
        let st = combat.stamina.current;
        if st < self.st - 1e-6 && combat.stamina.max > 0.0 {
            let spent = ((self.st - st) / combat.stamina.max) as f32 * v.max_stamina;
            let _ = v.spend_stamina(spent.min(v.stamina));
        }
        avatar.health = v.health;
        // kneel in water to drink
        self.drinking = avatar.mode == AvatarMode::Crouch && world.water_at(avatar.pos + Vec3::Y * 0.25, t).is_some();
        if self.drinking {
            self.body.drink(DRINK_RATE * foreplay_gameplay::SIM_DT);
        }
        self.body.step(avatar, input, world, t);
        let v = &self.body.vitals;
        combat.player.hp = f64::from(v.health);
        combat.stamina.current = f64::from(v.stamina / v.max_stamina.max(1.0)) * combat.stamina.max;
        self.hp = combat.player.hp;
        self.st = combat.stamina.current;
    }

    /// Eat a share of a full stomach.
    pub fn eat(&mut self, share: f32) {
        self.body.eat(share * self.body.vitals.max_food);
    }

    /// Food, water and rest, 0..1.
    #[must_use]
    pub fn needs(&self) -> [f32; 3] {
        let [_, _, food, water, energy] = self.body.meters();
        [food, water, energy]
    }

    /// What to say about them right now.
    #[must_use]
    pub fn word(&self) -> Option<&'static str> {
        let [food, water, _] = self.needs();
        if self.drinking {
            Some("Drinking")
        } else if water < 0.2 {
            Some("Thirsty: crouch in fresh water to drink")
        } else if food < 0.15 {
            Some("Hungry: eat something from your pack")
        } else {
            None
        }
    }
}
