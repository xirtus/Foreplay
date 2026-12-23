//! Drives, and finding out what relieves them.
//!
//! A being has levels that run down by themselves ([`Drives`]). The further a
//! level sinks, the harder it pulls, and *relief*, the drop of the whole pull,
//! is the only reward there is. Nobody tells a being what is good for it:
//! [`Lore`] is what it has found out, by trying, by watching others or by being
//! told, about every kind of thing it met.
//!
//! The pull that grows with the gap follows Dietrich Dörner's Psi theory, and
//! relief as reward follows Keramati and Gutkin (eLife, 2014). The code is ours.

/// Levels from 0 (gone) to 1 (full) that run down.
#[derive(Clone, Debug, PartialEq)]
pub struct Drives<const N: usize> {
    pub level: [f32; N],
    /// How fast each has been felt to sink lately, per second. It is learned,
    /// not known.
    pub sinks: [f32; N],
}

impl<const N: usize> Default for Drives<N> {
    fn default() -> Self {
        Self {
            level: [1.0; N],
            sinks: [0.0; N],
        }
    }
}

impl<const N: usize> Drives<N> {
    /// How hard one level pulls: hardly at all when nearly full, very hard near
    /// the end.
    pub fn pull(level: f32) -> f32 {
        let gap = (1.0 - level).clamp(0.0, 1.0);
        gap * gap + (0.25 - level.max(0.0)).max(0.0) * 4.0
    }

    /// All pulls together.
    pub fn pressure(&self) -> f32 {
        self.level.iter().map(|&l| Self::pull(l)).sum()
    }

    /// Lets `seconds` pass, at these rates per second, and takes notice.
    pub fn live(&mut self, rates: [f32; N], seconds: f32) {
        let notice = (seconds / 6.0).min(1.0);
        for ((l, s), r) in self.level.iter_mut().zip(&mut self.sinks).zip(rates) {
            *l = (*l - r * seconds).clamp(0.0, 1.0);
            *s += (r - *s) * notice;
        }
    }

    pub fn change(&mut self, by: [f32; N]) {
        for (l, b) in self.level.iter_mut().zip(by) {
            *l = (*l + b).clamp(0.0, 1.0);
        }
    }

    /// Seconds it believes it has left if nothing changes.
    pub fn left(&self) -> f32 {
        self.level
            .iter()
            .zip(&self.sinks)
            .map(|(l, s)| if *s > 1e-6 { l / s } else { f32::INFINITY })
            .fold(f32::INFINITY, f32::min)
    }

    /// How much better it would feel after `wait` seconds and then `change`,
    /// compared with waiting alone.
    pub fn relief(&self, wait: f32, change: [f32; N]) -> f32 {
        let mut then = self.clone();
        for (l, s) in then.level.iter_mut().zip(&self.sinks) {
            *l = (*l - s * wait).max(0.0);
        }
        let before = then.pressure();
        then.change(change);
        before - then.pressure()
    }

    /// How ready it is to try something unknown, from 0 to 1. A being with time
    /// is a little curious. One that is running out dares nearly anything.
    pub fn daring(&self) -> f32 {
        (0.15 + 0.6 * self.pressure()).min(1.0)
    }
}

/// What a being believes one kind of thing does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Belief<const N: usize> {
    pub kind: u32,
    /// The change of each level that it expects.
    pub change: [f32; N],
    /// How much stands behind it. Own trials count 1, others less.
    pub weight: f32,
}

impl<const N: usize> Belief<N> {
    /// How sure it is, from 0 to 1.
    pub fn sure(&self) -> f32 {
        self.weight / (self.weight + 0.6)
    }
}

/// All that a being has found out about kinds of things.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lore<const N: usize> {
    pub known: Vec<Belief<N>>,
}

impl<const N: usize> Lore<N> {
    pub fn of(&self, kind: u32) -> Option<&Belief<N>> {
        self.known.iter().find(|b| b.kind == kind)
    }

    /// Something of this kind did this. `trust` is 1 for what it felt itself
    /// and less for what it saw or was told. Old lessons can be unlearned.
    pub fn learn(&mut self, kind: u32, change: [f32; N], trust: f32) {
        let Some(b) = self.known.iter_mut().find(|b| b.kind == kind) else {
            self.known.push(Belief {
                kind,
                change,
                weight: trust,
            });
            return;
        };
        b.weight = (b.weight + trust).min(6.0);
        for (c, new) in b.change.iter_mut().zip(change) {
            *c += (new - *c) * (trust / b.weight).min(1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_meal_is_worth_more_to_the_hungry() {
        let meal = [0.3, 0.0];
        let full = Drives {
            level: [0.9, 1.0],
            sinks: [0.0; 2],
        };
        let empty = Drives {
            level: [0.1, 1.0],
            sinks: [0.0; 2],
        };
        assert!(empty.relief(0.0, meal) > 5.0 * full.relief(0.0, meal));
        assert!(empty.daring() > full.daring());
    }

    #[test]
    fn it_notices_how_long_it_has_left() {
        let mut d = Drives::<1>::default();
        assert_eq!(d.left(), f32::INFINITY);
        for _ in 0..200 {
            d.live([0.01], 0.25);
        }
        assert!((d.left() - 50.0).abs() < 1.0, "{}", d.left());
    }

    #[test]
    fn a_wrong_story_gives_way_to_own_experience() {
        let mut l = Lore::<1>::default();
        l.learn(4, [0.5], 0.3);
        for _ in 0..3 {
            l.learn(4, [-0.2], 1.0);
        }
        assert!(l.of(4).unwrap().change[0] < 0.0);
    }
}
