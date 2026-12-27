//! What waits at the water's edge: hippos that defend it, crocodiles that hunt from it.
//!
//! A hippo wants nobody's meat. It attacks who comes too near, and how near is too near has
//! reasons: a calf beside it, an old wound, a crowded pool, somebody between it and the water at
//! night when it is out on the grass. A crocodile is hungry or it is not. Both are as dangerous
//! by day: 7 of 9 people bitten by hippos near Bujumbura met them by day, most in the water or
//! at its edge, and most were bitten in the leg (PMC7416829).
//!
//! Deaths: 55 of 100 attacked by a hippo and 79 by a crocodile in Mozambique (Dunham 2010), 49
//! by a crocodile in South Africa (Pooley 2019). The distances are GUESSES.
use crate::living::land::{PlaceId, PlaceKind};
use crate::living::life::*;
use crate::living::story::What;
use crate::living::world::World;
use crate::living::wounds::{Blow, How, Site};

/// People come within so many metres of what they have not seen, at most, anywhere in that ring.
const PASSES: f32 = 80.0;

impl World {
    /// How near a hippo lets anybody come, metres.
    pub fn too_near(&self, hippo: Id) -> f32 {
        let b = &self.beings[hippo as usize];
        let crowd = self.land.places[b.at as usize]
            .here
            .iter()
            .filter(|&&o| self.beings[o as usize].soul == Soul::Animal(Species::Hippo))
            .count();
        let calf = hippo.is_multiple_of(2) && b.bred > 0 && self.now < b.bred + 8 * DAY;
        let on_land = self.kind(b.at) != PlaceKind::Waterhole;
        3.0 + if calf { 7.0 } else { 0.0 }
            + 6.0 * (1.0 - b.health)
            + 0.4 * crowd.min(8) as f32
            + if on_land { 5.0 } else { 0.0 }
    }

    /// `person` is where `beast` is. True when it took care of the meeting.
    pub(crate) fn at_the_edge(&mut self, beast: Id, person: Id, here: PlaceId) -> bool {
        let s = self.species(beast);
        let wet = self.kind(here) == PlaceKind::Waterhole;
        let (reach, hits) = match s {
            Species::Hippo => (self.too_near(beast), (0.35, 1.5)),
            // It takes people as it takes anything that stands in the water.
            Species::Crocodile | Species::Alligator if wet => {
                let hungry = self.beings[beast as usize].hunger;
                let big = if s == Species::Crocodile { 1.0 } else { 0.25 };
                (8.0 * big * (hungry - 0.5).max(0.0), (0.3, 1.5))
            }
            _ => return false,
        };
        // Whoever knows the place keeps away from the edge, and children are kept away from it.
        let b = &self.beings[person as usize];
        let knows = self
            .fear_of(person, here)
            .max(self.expects_harm(person, here, self.now));
        let wades: f32 = match b.act {
            Act::Fish => 0.6,
            _ => 1.0,
        };
        let away = PASSES * wades * self.rng.unit().sqrt() + 30.0 * knows;
        let grown = self.who(person).age >= 18;
        if away > 3.0 * reach.max(4.0) {
            return true;
        }
        self.learns_hour(person, here, self.now, 0.7);
        if away > reach || !grown {
            // It opens its mouth, or only its eyes are above the water, and they see it in time.
            self.note(What::Scared, person, Some(beast), Some(here), 0, 0);
            self.frighten(person, here, 0.5);
        } else {
            let e = self.note(What::Mauled, beast, Some(person), Some(here), 0, 0);
            let blow = Blow {
                how: How::Teeth,
                spot: self.rng.chance(0.7).then_some(Site::Thigh),
                hard: self.rng.range(hits.0, hits.1),
            };
            self.struck(person, blow, Some(beast), e);
            self.frighten(person, here, 1.0);
            if self.beings[person as usize].alive {
                let around: Vec<Id> = self.land.places[here as usize]
                    .here
                    .iter()
                    .copied()
                    .filter(|&o| o != person && self.is_person(o))
                    .collect();
                self.somebody_helps(person, &around, here, e);
            }
        }
        if self.beings[person as usize].alive && self.beings[person as usize].trip.is_none() {
            self.leave(person);
        }
        true
    }

    /// A hippo and another animal at the water: whoever comes too near is chased off, lions too.
    /// Crocodiles share the pool with them, and mostly both leave it at that.
    pub(crate) fn clears_the_water(&mut self, hippo: Id, other: Id, here: PlaceId) {
        if self.species(other) == Species::Crocodile {
            return;
        }
        let away = PASSES * self.rng.unit().sqrt();
        if away > self.too_near(hippo) || self.beings[other as usize].trip.is_some() {
            return;
        }
        let small = self.species(other).nature().mass < 400.0;
        let e = self.note(What::StoodGround, hippo, Some(other), Some(here), 0, 0);
        if small && away < 0.15 * self.too_near(hippo) {
            let by = self.rng.range(0.2, 1.2);
            self.weakens(other, by, Some(hippo), e);
        }
        if self.beings[other as usize].alive {
            self.frighten(other, here, 0.4);
            self.flee(other, here);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A town with hippos and crocodiles in its water: how often, when, and how it ends.
    #[test]
    fn the_water_is_dangerous_by_day() {
        let (mut bitten, mut died, mut by_day, mut warned, mut legs) = (0, 0, 0, 0, 0);
        for seed in 1..=6 {
            let mut w = World::small(seed);
            let water: Vec<PlaceId> = w.land.in_town(0, PlaceKind::Waterhole).collect();
            for (k, &at) in water.iter().cycle().take(8).enumerate() {
                let s = [
                    Species::Hippo,
                    Species::Hippo,
                    Species::Hippo,
                    Species::Crocodile,
                ][k % 4];
                w.animal(s, 0, at);
            }
            w.advance(48 * DAY);
            for e in &w.book.events {
                let Some(o) = e.other else { continue };
                let wet = |i: Id| {
                    matches!(
                        w.beings[i as usize].soul,
                        Soul::Animal(Species::Hippo | Species::Crocodile)
                    )
                };
                match e.what {
                    What::Mauled if wet(e.who) => {
                        assert!(w.who(o).age >= 18);
                        bitten += 1;
                        by_day += u32::from((6.0..18.0).contains(&hour(e.when)));
                        died += u32::from(!w.beings[o as usize].alive);
                        legs += u32::from(
                            w.who(o)
                                .injuries
                                .iter()
                                .any(|i| i.what == crate::living::wounds::Wound::TornLeg),
                        );
                    }
                    What::Scared if wet(o) => warned += 1,
                    _ => {}
                }
            }
        }
        println!(
            "6 towns, a year: {bitten} bitten, {died} died, {by_day} by day, {legs} legs; {warned} came away with a fright"
        );
        assert!(bitten > 3 && warned > 2 * bitten);
        assert!(by_day * 2 > bitten);
    }
}
