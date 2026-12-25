//! Breeds: named sets of dials, and how two of them mix.
//!
//! A dial is named `part.what` ("ear.hang") and runs from -1 to 1; 0 is the
//! animal as it was fitted, and so is a dial nobody set. What cannot be had by
//! halves, such as a pattern, is picked and not blended. Nothing here knows
//! what animal it is for: a dog's dials are in `dog.rs`.

use crate::plan::dice;
use std::collections::BTreeMap;

/// One breed, as it is written down.
#[derive(Clone, Copy, Debug)]
pub struct Breed {
    pub name: &'static str,
    pub dials: &'static [(&'static str, f32)],
    pub picks: &'static [(&'static str, &'static str)],
}

/// The dials of one animal: a breed, a cross, or what somebody turned by hand.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dials {
    turned: BTreeMap<String, f32>,
    picked: BTreeMap<String, String>,
}

impl From<&Breed> for Dials {
    fn from(b: &Breed) -> Self {
        let mut all = Self::default();
        for &(name, v) in b.dials {
            all.turn(name, v);
        }
        for &(name, v) in b.picks {
            all.pick(name, v);
        }
        all
    }
}

impl Dials {
    /// How far this dial is turned: 0 is as fitted.
    pub fn get(&self, name: &str) -> f32 {
        self.turned.get(name).copied().unwrap_or(0.0)
    }

    pub fn turn(&mut self, name: &str, to: f32) -> &mut Self {
        self.turned.insert(name.into(), to.clamp(-1.0, 1.0));
        self
    }

    /// Which pattern was picked under this name.
    pub fn picked(&self, name: &str) -> Option<&str> {
        self.picked.get(name).map(String::as_str)
    }

    pub fn pick(&mut self, name: &str, what: &str) -> &mut Self {
        self.picked.insert(name.into(), what.into());
        self
    }

    /// A cross. Each parent has its share; `parts` says where the shares are
    /// others, by the part a dial's name begins with: the ears of one and the
    /// coat of the other. A pattern comes whole from one parent, by the seed.
    pub fn mix(parents: &[(&Dials, f32)], parts: &[(&str, &[f32])], seed: u64) -> Self {
        let share = |name: &str, i: usize| {
            let part = name.split('.').next().unwrap_or(name);
            let own = parts.iter().find(|p| p.0 == part);
            let s = own.map_or(parents[i].1, |p| p.1.get(i).copied().unwrap_or(0.0));
            s.max(0.0)
        };
        let whole = |name: &str| (0..parents.len()).map(|i| share(name, i)).sum::<f32>();
        let mut all = Self::default();
        for name in parents.iter().flat_map(|p| p.0.turned.keys()) {
            let sum: f32 = (0..parents.len())
                .map(|i| parents[i].0.get(name) * share(name, i))
                .sum();
            all.turn(name, sum / whole(name).max(1e-6));
        }
        for name in parents.iter().flat_map(|p| p.0.picked.keys()) {
            let key = name
                .bytes()
                .fold(7u64, |k, b| k * 31 % 1_000_003 + u64::from(b));
            let mut left = dice(seed, key) * whole(name);
            for (i, p) in parents.iter().enumerate() {
                left -= share(name, i);
                if left <= 0.0 {
                    // A parent without the pattern hands on that it has none.
                    if let Some(what) = p.0.picked(name) {
                        all.pick(name, what);
                    }
                    break;
                }
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Breed = Breed {
        name: "a",
        dials: &[("ear.hang", 1.0), ("leg.long", -1.0)],
        picks: &[("coat.pattern", "saddle")],
    };
    const B: Breed = Breed {
        name: "b",
        dials: &[("ear.hang", -1.0)],
        picks: &[],
    };

    #[test]
    fn a_cross_lies_between_its_parents() {
        let (a, b) = (Dials::from(&A), Dials::from(&B));
        assert_eq!(a.get("tail.curl"), 0.0);
        let half = Dials::mix(&[(&a, 0.5), (&b, 0.5)], &[], 1);
        assert_eq!((half.get("ear.hang"), half.get("leg.long")), (0.0, -0.5));
        let ears = Dials::mix(&[(&a, 0.5), (&b, 0.5)], &[("ear", &[1.0, 0.0])], 1);
        assert_eq!((ears.get("ear.hang"), ears.get("leg.long")), (1.0, -0.5));
        assert_eq!(Dials::mix(&[(&a, 1.0), (&b, 0.0)], &[], 5), a);
    }

    #[test]
    fn a_pattern_comes_whole_from_one_parent() {
        let (a, b) = (Dials::from(&A), Dials::from(&B));
        let with = (0..200)
            .filter(|&s| {
                let c = Dials::mix(&[(&a, 0.5), (&b, 0.5)], &[], s);
                c.picked("coat.pattern") == Some("saddle")
            })
            .count();
        assert!((70..130).contains(&with), "{with} of 200");
    }
}
