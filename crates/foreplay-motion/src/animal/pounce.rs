//! How a cat or a fox creeps up low and leaps on what it hunts.
//!
//! Measured:
//! - Walking low, a cat carries its hips at 0.50 of the length of its legs,
//!   walking tall at 0.70, at the same speed; a forefoot then lands 0.30 of a
//!   stride after the hind foot of its side, not 0.16, so that its steps are
//!   even in time (Bishop and others 2008, 10.1371/journal.pone.0003808).
//! - Cats leave the ground at up to 4.1 m/s (18 of them, Harris and Steudel 2002,
//!   10.1242/jeb.205.24.3877; the number as quoted by others), after a push
//!   of some 0.15 s (Zajac and others 1981, cats jumping as high as they can).
//! - A fox leaps on mice at 40 degrees, give or take 6 (Henry, Red Fox: The Catlike
//!   Canine), and rises 0.5 to 0.6 m (foxes diving into snow, 2024, PMC11087747). At 40 degrees
//!   that is 5.1 m/s; [`Springs::of`] gives a fox 4.9.
//! - Forefeet land first (Henry; and every filmed cat).
//!
//! Guessed: that the push grows with the size of the leg to the power 0.4, how a
//! run flattens the leap and weakens the push, how much lower one can crouch when it stands still,
//! how far it gathers itself first, and how much of its speed a landing takes.

/// How far the hips of one that creeps go down, against their height.
pub const CREEPS: f32 = 1.0 - 0.50 / 0.70;
/// And of one that stays where it is and waits.
pub const WAITS: f32 = 0.45;
/// A forefoot lands this much of a stride after the hind foot on its side.
pub const EVEN: f32 = 0.30;
/// The tangent of 40 degrees: how steep it leaps from standing.
const STEEP: f32 = 0.839;
/// How much speed a landing leaves it.
pub const KEEPS: f32 = 0.55;
const G: f32 = 9.81;

/// What one kind can do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Springs {
    /// How fast a push of its legs makes it (m/s).
    pub push: f32,
    /// How long that push takes (s).
    pub takes: f32,
}

/// A leap: how fast it leaves the ground, along it and up, and its time in the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flight {
    pub along: f32,
    pub up: f32,
    pub time: f32,
}

impl Springs {
    /// Of a cat or a fox with hips `hip` metres high. A house cat's are at 0.24.
    #[must_use]
    pub fn of(hip: f32) -> Self {
        Self { push: 4.1 * (hip / 0.24).powf(0.4), takes: 0.15 * (hip / 0.24).sqrt() }
    }

    /// The easiest leap over `far` metres and up by `high` from a run at `speed`.
    /// Whether it can do it is another matter, see [`Springs::can`].
    #[must_use]
    pub fn flight(&self, far: f32, high: f32, speed: f32) -> Flight {
        // It speeds up along the ground more easily than it lifts itself, just so
        // that from standing it leaves at 40 degrees.
        let costs = |along: f32| {
            let t = far / along;
            (STEEP * (along - speed)).powi(2) + (high / t + 0.5 * G * t).powi(2)
        };
        let (mut a, mut b) = (0.2f32.max(0.5 * speed), speed + 2.0 * self.push + 1.0);
        for _ in 0..40 {
            let (p, q) = (a + (b - a) * 0.382, a + (b - a) * 0.618);
            if costs(p) < costs(q) { b = q } else { a = p }
        }
        let along = 0.5 * (a + b);
        let time = far / along;
        Flight { along, up: high / time + 0.5 * G * time, time }
    }

    /// Whether its legs are up to that leap. In a run they have less time on the
    /// ground to push.
    #[must_use]
    pub fn can(&self, flight: Flight, speed: f32) -> bool {
        let much = self.push / 1.0f32.hypot(speed / (2.0 * self.push));
        (flight.along - speed).hypot(flight.up) <= much * 1.001
    }

    /// How far its body flies at most, on the level.
    #[must_use]
    pub fn reach(&self, speed: f32) -> f32 {
        let (mut a, mut b) = (0.0, 40.0);
        for _ in 0..24 {
            let far = 0.5 * (a + b);
            if self.can(self.flight(far, 0.0, speed), speed) { a = far } else { b = far }
        }
        a
    }
}

impl Flight {
    /// How far and how high it is after `t` seconds.
    #[must_use]
    pub fn at(&self, t: f32) -> (f32, f32) {
        (self.along * t, self.up * t - 0.5 * G * t * t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fox_leaps_on_mice_as_measured() {
        let fox = Springs::of(0.38);
        let far = fox.reach(0.0);
        let leap = fox.flight(far, 0.0, 0.0);
        let steep = leap.up.atan2(leap.along).to_degrees();
        assert!((34.0..46.0).contains(&steep), "{steep} degrees");
        let top = leap.up * leap.up / (2.0 * G);
        assert!((0.45..0.65).contains(&top), "{top} m high");
    }

    #[test]
    fn a_leap_ends_where_it_was_meant_to() {
        let s = Springs::of(0.75);
        for (far, high, speed) in [(1.0, 0.0, 0.0), (4.0, 0.5, 3.0), (7.0, -0.6, 9.0)] {
            let f = s.flight(far, high, speed);
            let (x, y) = f.at(f.time);
            assert!((x - far).abs() < 1e-3 && (y - high).abs() < 1e-3, "{x} {y}");
        }
        // It flies further from a run, and never past what a cat has done:
        // a snow leopard 11.7 m over a ditch.
        let [still, runs] = [0.0, 10.0].map(|v| s.reach(v));
        assert!((3.0..6.0).contains(&still) && runs > 1.5 * still && runs < 12.0, "{still} {runs}");
        assert!(!s.can(s.flight(1.2 * still, 0.0, 0.0), 0.0));
    }
}
