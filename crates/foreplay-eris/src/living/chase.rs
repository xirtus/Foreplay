//! One hunt, second by second: who starts from where, who is faster, whose breath runs out.
//!
//! Nobody rolls for a kill here. The hunter creeps up to some distance, the prey sees it and
//! runs, and from then on speed, breath, health and distance decide. Two animals of the same
//! kind are never the same: age, hunger and old injuries make one of a herd the slowest, and
//! that is the one hunters go for.
//!
//! Top speeds are from Garland 1983 (The relation between maximal running speed and body mass
//! in terrestrial mammals), except the cheetah's, which is its fastest in the wild (Wilson
//! 2013: 25.9 m/s); O marks a guess. How fast they reach it and how long they hold it are
//! GUESSES set so that the chases get as long as measured ones: cheetahs 139 m in the middle
//! (PMC4820543), spotted hyenas a few kilometres, lions a short rush.
use super::life::{Id, Species};
use std::sync::OnceLock;

/// How somebody runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Legs {
    /// Metres per second, and how hard they start, metres per second squared.
    pub top: f32,
    pub start: f32,
    /// Seconds at full speed until out of breath, and the share of it they can keep up after.
    pub burst: f32,
    pub lasts: f32,
}

const fn legs(kmh: f32, start: f32, burst: f32, lasts: f32) -> Legs {
    Legs {
        top: kmh / 3.6,
        start,
        burst,
        lasts,
    }
}

impl Legs {
    pub fn of(s: Species) -> Self {
        use Species::*;
        match s {
            Lion => legs(59.0, 9.5, 9.0, 0.35),
            Leopard => legs(60.0, 9.5, 7.0, 0.30),
            Cheetah => legs(93.0, 10.0, 11.0, 0.28),
            Puma => legs(64.0, 9.5, 7.0, 0.30),   // O
            Lynx => legs(60.0, 9.0, 8.0, 0.30),   // O
            Bobcat => legs(48.0, 9.0, 8.0, 0.30), // O
            Cat => legs(46.0, 9.0, 7.0, 0.30),    // O
            Hyena => legs(65.0, 5.5, 45.0, 0.62),
            Wolf => legs(64.0, 6.0, 40.0, 0.60),
            Coyote => legs(65.0, 7.0, 25.0, 0.55),
            Fox => legs(60.0, 7.5, 15.0, 0.50),
            Dog => legs(55.0, 6.5, 20.0, 0.50),
            Bear => legs(48.0, 5.0, 20.0, 0.45),
            Raccoon => legs(24.0, 4.0, 10.0, 0.45),
            Zebra => legs(70.0, 4.8, 40.0, 0.52),
            Wildebeest => legs(80.0, 5.0, 40.0, 0.50),
            Gazelle => legs(81.0, 5.0, 35.0, 0.50),
            Buffalo => legs(57.0, 3.6, 40.0, 0.50),
            Giraffe => legs(60.0, 3.0, 40.0, 0.50),
            Elephant => legs(35.0, 2.0, 40.0, 0.45),
            Hippo => legs(25.0, 3.0, 15.0, 0.35),
            // Swimmers, all of them guesses.
            SeaLion => legs(38.0, 7.0, 25.0, 0.45),      // O
            HarborSeal => legs(30.0, 6.0, 20.0, 0.40),   // O
            ElephantSeal => legs(24.0, 3.0, 20.0, 0.40), // O
            SeaOtter => legs(9.0, 3.0, 20.0, 0.50),      // O
            GreyWhale => legs(16.0, 0.8, 40.0, 0.50),    // O
            Dolphin => legs(48.0, 7.0, 40.0, 0.60),      // O
            WhiteShark => legs(50.0, 8.0, 5.0, 0.20),    // O
            Orca => legs(54.0, 4.0, 60.0, 0.65),         // O
            Humpback => legs(27.0, 0.8, 20.0, 0.40),     // O
            Deer => legs(64.0, 6.0, 25.0, 0.50),
            Elk => legs(72.0, 5.0, 35.0, 0.52),
            Bison => legs(56.0, 3.8, 40.0, 0.52),
            Boar => legs(48.0, 5.0, 18.0, 0.42), // O
            Rabbit => legs(48.0, 8.0, 12.0, 0.45),
            Squirrel => legs(27.0, 8.0, 6.0, 0.40),
            // A rush out of the water, and that is all: O.
            Alligator | Crocodile => legs(40.0, 14.0, 1.6, 0.10),
            // They stoop on what they take: O.
            Hawk | Owl | Eagle | Vulture | Griffon | Crow => legs(110.0, 9.0, 12.0, 0.40),
        }
    }

    /// The same legs in a body that is not at its best: 1 is well, fed and grown.
    #[must_use]
    pub fn at(self, fit: f32) -> Self {
        let f = fit.clamp(0.2, 1.1);
        Self {
            top: self.top * f,
            start: self.start * f,
            // The weak run out of breath sooner than they get slow.
            burst: self.burst * f * f,
            lasts: self.lasts * (0.5 + 0.5 * f),
        }
    }
}

/// How good the body is that this one was born with, 1 in the middle: GUESS, two in three lie
/// within 5 in 100.
pub fn born(id: Id) -> f32 {
    let h = u64::from(id).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let part = |k: u32| ((h >> k) & 0xffff) as f32 / 65_535.0;
    1.0 + 0.1 * (part(16) + part(32) + part(48) - 1.5)
}

/// How far they have to run, metres, to a hole, a tree or a thicket where nobody follows: GUESS.
pub fn safe(s: Species) -> f32 {
    use Species::*;
    match s {
        Squirrel => 14.0,
        Rabbit => 45.0,
        Raccoon | Cat | Bobcat => 50.0,
        Fox | Coyote => 160.0,
        _ => f32::INFINITY,
    }
}

/// How it went.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub caught: bool,
    /// What the hunter ran, metres, and how long, seconds.
    pub metres: f32,
    pub seconds: f32,
}

/// How far off a hunt can begin at all, metres.
const FAR: f32 = 400.0;
/// Seconds until the prey knows what is happening and is on its way: GUESS.
const WAKES: f32 = 0.35;
/// Closer than this it is caught, metres.
const REACH: f32 = 1.2;
/// Out of breath and losing ground this long, a hunter gives up, seconds: GUESS.
const GIVES_UP: f32 = 1.5;

/// The hunter breaks cover `away` metres from the prey.
pub fn run(hunter: Legs, prey: Legs, away: f32, safe: f32) -> Run {
    const DT: f32 = 0.125;
    let mut gap = away;
    let (mut speed, mut breath) = ([0.0f32; 2], [1.0f32; 2]);
    let (mut metres, mut t, mut losing) = (0.0, 0.0, 0.0);
    while gap > REACH {
        let was = gap;
        for (k, l) in [hunter, prey].iter().enumerate() {
            if k == 1 && t < WAKES {
                continue;
            }
            let can = l.top * (l.lasts + (1.0 - l.lasts) * (breath[k] * 4.0).min(1.0));
            speed[k] += (l.start * (1.0 - speed[k] / l.top).max(0.0) * DT).min(can - speed[k]);
            let over = (speed[k] / l.top - l.lasts).max(0.0) / (1.0 - l.lasts);
            breath[k] = (breath[k] - over * DT / l.burst).max(0.0);
        }
        gap += (speed[1] - speed[0]) * DT;
        metres += speed[0] * DT;
        t += DT;
        losing = if gap >= was { losing + DT } else { 0.0 };
        if (losing > GIVES_UP && breath[0] < 0.05)
            || losing > hunter.burst
            || metres + gap - away > safe
            || t > 600.0
        {
            return Run {
                caught: false,
                metres,
                seconds: t,
            };
        }
    }
    Run {
        caught: true,
        metres,
        seconds: t,
    }
}

/// From how far at most this hunter still gets this prey, metres.
pub fn reaches(hunter: Legs, prey: Legs, safe: f32) -> f32 {
    let (mut near, mut far) = (REACH, FAR);
    if !run(hunter, prey, near + 0.1, safe).caught {
        return near;
    }
    if run(hunter, prey, far, safe).caught {
        return far;
    }
    for _ in 0..11 {
        let mid = 0.5 * (near + far);
        if run(hunter, prey, mid, safe).caught {
            near = mid;
        } else {
            far = mid;
        }
    }
    near
}

/// Fitness of the prey against the hunter's: from this up in so many steps.
const LEAST: f32 = 0.5;
const STEPS: usize = 24;
const MOST: f32 = 1.3;

/// One hunter and one prey, worked out once.
#[derive(Clone, Copy, Debug)]
pub struct Match {
    /// From how far the hunter gets one as fit as [`LEAST`] and so on against itself.
    from: [f32; STEPS + 1],
    /// How near it comes unseen on a middling day is spread evenly from 0 to here, metres.
    pub creeps: f32,
    /// How often one that is caught cannot tear itself loose again: 1 for prey that is only
    /// quick, less for what is strong.
    pub holds: f32,
}

/// Nobody breaks cover farther off than this, metres: GUESS.
const BREAKS: f32 = 90.0;

impl Match {
    /// `works`: how often a good try works out in the wild. That is what `creeps` is set by,
    /// for a hunter that picks the slowest of `herd`.
    fn new(hunter: Species, prey: Species, works: f32, herd: usize) -> Self {
        let (h, p) = (Legs::of(hunter), Legs::of(prey));
        let step = (MOST - LEAST) / STEPS as f32;
        let mut m = Self {
            from: std::array::from_fn(|k| reaches(h, p.at(LEAST + step * k as f32), safe(prey))),
            creeps: 0.0,
            holds: 1.0,
        };
        // Four hundred herds of a middling year.
        let mut next = 0;
        let mut one = || {
            next += 1;
            // Some are hungry, some have been ill.
            let ill = if next % 7 == 0 { 0.84 } else { 1.0 };
            born(next) * ill * (1.0 - 0.015 * (next % 6) as f32)
        };
        let gets: Vec<f32> = (0..400)
            .map(|k| {
                let slowest = (0..herd.clamp(1, SEEN)).map(|_| one()).fold(9.0, f32::min);
                let ground = 1.0 + GROUND * (2.0 * (k * 37 % 100) as f32 / 99.0 - 1.0);
                m.gets(slowest / one() * ground)
            })
            .collect();
        let mean = |creeps: f32| {
            gets.iter().map(|g| (g / creeps).min(1.0)).sum::<f32>() / gets.len() as f32
        };
        let most = mean(BREAKS);
        if most > works {
            // They get to it more often than they kill it: it fights.
            (m.creeps, m.holds) = (BREAKS, works / most);
            return m;
        }
        let (mut low, mut high) = (0.0, BREAKS);
        for _ in 0..30 {
            let mid = 0.5 * (low + high);
            if mean(mid) > works {
                low = mid;
            } else {
                high = mid;
            }
        }
        m.creeps = 0.5 * (low + high);
        m
    }

    /// From how far the hunter gets a prey this fit against itself, metres.
    pub fn gets(&self, fit: f32) -> f32 {
        let x = ((fit - LEAST) / (MOST - LEAST)).clamp(0.0, 1.0) * STEPS as f32;
        let k = (x as usize).min(STEPS - 1);
        self.from[k] + (self.from[k + 1] - self.from[k]) * (x - k as f32)
    }

    /// The two of them, or nothing if the one does not hunt the other.
    pub fn of(hunter: Species, prey: Species) -> Option<&'static Self> {
        const N: usize = Species::ALL.len();
        static ALL: [[OnceLock<Match>; N]; N] = [const { [const { OnceLock::new() }; N] }; N];
        let works = hunter.nature().prey.iter().find(|x| x.0 == prey)?.1;
        let herd = prey.nature().herd;
        Some(
            ALL[hunter as usize][prey as usize]
                .get_or_init(|| Self::new(hunter, prey, works, herd)),
        )
    }
}

/// The ground favours one or the other by up to this share of their speed: a hollow, mud, a turn
/// that comes at the right moment. GUESS.
pub const GROUND: f32 = 0.12;

/// So many of a herd a hunter looks over before it picks one.
pub const SEEN: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chases_are_as_long_as_measured_ones() {
        use Species::*;
        for (h, p) in [
            (Cheetah, Gazelle),
            (Lion, Zebra),
            (Lion, Wildebeest),
            (Lion, Buffalo),
            (Leopard, Gazelle),
            (Hyena, Wildebeest),
            (Hyena, Zebra),
            (Wolf, Elk),
            (Wolf, Deer),
            (Puma, Deer),
            (Fox, Rabbit),
            (Coyote, Rabbit),
            (Lynx, Rabbit),
            (Crocodile, Zebra),
        ] {
            let l = |s| Legs::of(s);
            let far = reaches(l(h), l(p), safe(p));
            let half = run(l(h), l(p), far * 0.6, safe(p));
            let weak = reaches(l(h), l(p).at(0.8), safe(p));
            println!(
                "{h:?} after {p:?}: gets it from {far:.0} m; from {:.0} m it runs {:.0} m in {:.0} s; one at 80 %: from {weak:.0} m",
                far * 0.6,
                half.metres,
                half.seconds
            );
        }
    }

    #[test]
    fn hunts_work_out_as_often_as_in_the_wild() {
        for h in Species::ALL {
            for &(p, works) in h.nature().prey {
                let m = Match::of(h, p).unwrap();
                println!(
                    "{h:?} after {p:?}: {:.0} of 100, creeps from 0 to {:.0} m, holds {:.2}; gets a fit one from {:.0} m, one at 80 % from {:.0} m",
                    works * 100.0,
                    m.creeps,
                    m.holds,
                    m.gets(1.0),
                    m.gets(0.8)
                );
                assert!(m.creeps > REACH && m.gets(0.7) >= m.gets(1.0));
            }
        }
    }
}
