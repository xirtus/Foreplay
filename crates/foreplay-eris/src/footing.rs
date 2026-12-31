// SPDX-License-Identifier: MPL-2.0
//! Spatial knowledge for embodied walkers. Save alongside the level's Eris
//! world. No event replay, random draws, or extra bytes in a packed Person.
//! GUESS: metre cells, two-day half-life and response gains are gameplay tuning.
use crate::living::{World, life::Id};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct Recall {
    risk: f32,
    confidence: f32,
    second: u64,
}
impl Recall {
    fn at(self, second: u64) -> Self {
        let decay = (-((second.saturating_sub(self.second)) as f32) / 172800.).exp2();
        Self {
            confidence: self.confidence * decay,
            second,
            ..self
        }
    }
}
/// Key by stable support and world metre, including height for stacked paths.
#[derive(Debug, Clone, Copy, Ord, PartialOrd, Eq, PartialEq, Serialize, Deserialize)]
pub struct Place(pub u64, pub [i32; 3]);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Footing(BTreeMap<Id, BTreeMap<Place, Recall>>);
#[derive(Debug, Clone, Copy, Default)]
pub struct Evidence {
    pub confidence: f32,
    pub hazard: f32,
    pub tracks: f32,
    pub crowd: f32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    CannotStand,
    Yield,
    RememberedSlip,
    Slippery,
    FollowTracks,
    Familiar,
    Explore,
}
#[derive(Debug, Clone, Copy)]
pub struct Intent {
    pub pace: f32,
    pub caution: f32,
    pub familiarity: f32,
    pub follow: f32,
    pub reason: Reason,
}
impl Footing {
    pub fn save(&self) -> Result<Vec<u8>, postcard::Error> {
        postcard::to_allocvec(self)
    }
    pub fn load(bytes: &[u8]) -> Result<Self, postcard::Error> {
        let (mem, rest): (Self, _) = postcard::take_from_bytes(bytes)?;
        if !rest.is_empty()
            || mem.0.values().any(|places| {
                places.len() > 32
                    || places.values().any(|r| {
                        !(0.0..=1.0).contains(&r.risk) || !(0.0..=1.0).contains(&r.confidence)
                    })
            })
        {
            return Err(postcard::Error::DeserializeBadEncoding);
        }
        Ok(mem)
    }

    /// One confirmed landing or slip, never a forecast. Use monotonic game seconds.
    pub fn learn(&mut self, id: Id, place: Place, second: u64, slipped: bool) {
        let map = self.0.entry(id).or_default();
        if map.len() >= 32 && !map.contains_key(&place) {
            let key = *map.iter().min_by_key(|(_, r)| r.second).unwrap().0;
            map.remove(&key);
        }
        let r = map.entry(place).or_default();
        if second < r.second {
            return;
        }
        *r = r.at(second);
        r.risk = if slipped { 1. } else { r.risk * 0.55 };
        r.confidence = if slipped {
            1.
        } else {
            r.confidence + 0.28 * (1. - r.confidence)
        };
    }
    pub fn forget(&mut self, id: Id) {
        self.0.remove(&id);
    }
    /// The caller supplies only perceived evidence. Memory never confers visibility.
    pub fn decide(
        &self,
        w: &World,
        id: Id,
        place: Place,
        second: u64,
        e: Evidence,
    ) -> Option<Intent> {
        if !w.beings.get(id as usize)?.alive || !w.is_person(id) {
            return None;
        }
        let r = self
            .0
            .get(&id)
            .and_then(|a| a.get(&place))
            .copied()
            .unwrap_or_default()
            .at(second);
        let feels = w.feels(id);
        let unit = |x: f32| if x.is_finite() { x.clamp(0., 1.) } else { 0. };
        let known = r.confidence;
        let danger = known * r.risk;
        let sensed = unit(e.hazard) * unit(e.confidence);
        let risk = unit(
            sensed.max(danger * 0.9)
                + 0.12 * (1. - known) * (1. - unit(e.confidence))
                + 0.25 * feels.afraid
                + 0.35 * feels.pain,
        );
        let crowd = unit(e.crowd);
        let follow = unit(e.tracks) * (1. - risk) * (1. - crowd);
        let reason = if !w.can_stand(id) {
            Reason::CannotStand
        } else if crowd > 0.55 {
            Reason::Yield
        } else if danger > 0.34 {
            Reason::RememberedSlip
        } else if sensed > 0.3 {
            Reason::Slippery
        } else if follow > 0.1 {
            Reason::FollowTracks
        } else if known > 0.25 {
            Reason::Familiar
        } else {
            Reason::Explore
        };
        let pace = if reason == Reason::CannotStand {
            0.
        } else {
            (1. - 0.48 * risk - 0.65 * crowd + 0.05 * known * (1. - risk)).clamp(0.1, 1.05)
        };
        Some(Intent {
            pace,
            caution: risk,
            familiarity: known,
            follow,
            reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_fall_is_personal_specific_and_fades() {
        let w = World::small(7);
        let people: Vec<_> = (0..w.beings.len() as Id)
            .filter(|&i| w.is_person(i) && w.can_stand(i))
            .take(2)
            .collect();
        let mut m = Footing::default();
        let p = Place(1, [0; 3]);
        let check = |m: &Footing, i, t| m.decide(&w, i, p, t, Evidence::default()).unwrap();
        m.learn(people[0], p, 50, true);
        let slow = check(&m, people[0], 51);
        assert_eq!(slow.reason, Reason::RememberedSlip);
        assert!(slow.pace < check(&m, people[1], 51).pace);
        assert!(slow.pace < check(&m, people[0], 864000).pace);
        let b = m.save().unwrap();
        let mut m = Footing::load(&b).unwrap();
        assert!(Footing::load(&b[..b.len() - 1]).is_err());
        assert_eq!(slow.pace, check(&m, people[0], 51).pace);
        for t in 52..60 {
            m.learn(people[0], p, t, false);
        }
        assert!(slow.pace < check(&m, people[0], 61).pace);
        for i in 0..100 {
            m.learn(people[0], Place(2, [i; 3]), 100 + i as u64, false);
        }
        assert_eq!(m.0[&people[0]].len(), 32);
        assert_eq!(check(&m, people[0], 201).reason, Reason::Explore);
    }
}
