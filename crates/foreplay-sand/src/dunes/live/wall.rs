// SPDX-License-Identifier: MPL-2.0
//! Dunes that a storm throws up in the way and that do not stay: a ridge with one gap in it. The gap
//! wanders and sinks shut, the ridge stands a while and then runs out flat. Its flanks lie as steep as
//! sand can, so nobody climbs it while it stands: whoever climbs, slides back.

/// Seconds the ridge takes to rise, the gap to close, until it gives way, and to run out.
pub const RISES: f32 = 4.0;
pub const SHUTS: f32 = 26.0;
pub const STANDS: f32 = 40.0;
pub const FALLS: f32 = 12.0;
/// Slope of its flanks.
const FLANK: f32 = 0.60;
/// Slope of the sides of the gap: far too steep to stay, sand keeps pouring down them into it.
const SIDES: f32 = 1.5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wall {
    pub mid: [f32; 2],
    /// The way through it, radians from +X towards +Z.
    pub through: f32,
    /// From end to end and how high, metres.
    pub long: f32,
    pub tall: f32,
    /// Where the gap begins along the ridge, metres from the middle, how fast it wanders, m/s, and its
    /// width at the foot, metres.
    pub gap: f32,
    pub wander: f32,
    pub wide: f32,
    /// When it began to rise, on the clock of the game.
    pub born: f32,
}

fn soft(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Wall {
    pub fn numbers(&self) -> [f32; 9] {
        [self.mid[0], self.mid[1], self.through, self.long, self.tall, self.gap, self.wander, self.wide, self.born]
    }

    pub fn read(n: &[f32]) -> Option<Self> {
        let [x, z, through, long, tall, gap, wander, wide, born] = *n.first_chunk::<9>()?;
        Some(Self { mid: [x, z], through, long, tall, gap, wander, wide, born })
    }

    /// Where the gap is along the ridge, and how wide its foot still is (below 0: shut).
    pub fn gap_at(&self, clock: f32) -> (f32, f32) {
        let t = (clock - self.born).max(0.0);
        // it goes one way, slows, and comes some of the way back
        let gone = self.wander * 9.0 * (t.min(SHUTS + 6.0) / 9.0).sin().abs();
        let shut = ((t - RISES) / (SHUTS - RISES)).clamp(0.0, 1.4);
        (self.gap + gone, self.wide * (1.0 - shut) - 2.0 * self.tall / SIDES * (shut - 1.0).max(0.0) * 1.25)
    }

    pub fn gone(&self, clock: f32) -> bool {
        clock - self.born > STANDS + FALLS
    }

    /// Along the ridge and through it, metres from the middle, on a field that repeats every `period`.
    pub fn place(&self, p: [f32; 2], period: f32) -> [f32; 2] {
        let d = [0, 1].map(|k| (p[k] - self.mid[k] + period * 0.5).rem_euclid(period) - period * 0.5);
        let (s, c) = self.through.sin_cos();
        [d[1] * c - d[0] * s, d[0] * c + d[1] * s]
    }

    /// Where a place along the ridge is on the field.
    pub fn at(&self, along: f32) -> [f32; 2] {
        let (s, c) = self.through.sin_cos();
        let bend = self.bend(along);
        [self.mid[0] - s * along + c * bend, self.mid[1] + c * along + s * bend]
    }

    /// It is not laid with a ruler: the line of the ridge swings, and its ends come round.
    fn bend(&self, along: f32) -> f32 {
        let seed = self.born * 0.37;
        2.2 * (along * 0.071 + seed).sin() + 1.1 * (along * 0.19 + seed * 2.3).sin() - 0.006 * along * along
    }

    /// Sand it lays on the ground at a point, metres.
    pub fn height(&self, p: [f32; 2], period: f32, clock: f32) -> f32 {
        let [along, through] = self.place(p, period);
        if along.abs() > self.long * 0.5 + 2.0 {
            return 0.0;
        }
        let t = clock - self.born;
        let down = soft((t - STANDS) / FALLS);
        let up = soft(t / RISES) * (1.0 - down);
        let (gap, wide) = self.gap_at(clock);
        let seed = self.born * 0.37;
        let crest = self.tall * (1.0 + 0.12 * (along * 0.23 + seed).sin() + 0.07 * (along * 0.61 - seed).sin());
        // as high as crest, gap and end allow, every flank at the angle where sand comes to rest
        let top = crest.min(SIDES * ((along - gap).abs() - wide * 0.5)).min(FLANK * (self.long * 0.5 - along.abs()));
        // what gives way runs out wide and flat
        let flank = FLANK * (1.0 - 0.75 * down);
        (top * up - flank * (through - self.bend(along)).abs()).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wall() -> Wall {
        Wall { mid: [1000.0, 300.0], through: 0.7, long: 90.0, tall: 6.0, gap: -8.0, wander: 0.8, wide: 8.0, born: 20.0 }
    }

    #[test]
    fn it_rises_lets_one_through_shuts_and_goes() {
        let w = wall();
        let on = |along: f32, t: f32| {
            let p = w.at(along);
            w.height([p[0] - 1024.0, p[1]], 1024.0, 20.0 + t)
        };
        assert!(on(20.0, 0.1) < 0.1 && on(20.0, 6.0) > 4.5);
        for t in [5.0, 12.0, 20.0] {
            let (g, wide) = w.gap_at(20.0 + t);
            assert!(wide > 1.0 && on(g, t) == 0.0, "{t}: {wide}");
        }
        assert!(on(w.gap_at(20.0 + 38.0).0, 38.0) > 3.0, "shut");
        assert!(w.gone(73.0) && (-40..40).all(|k| on(k as f32, STANDS + FALLS) < 1e-3));
        assert_eq!(Wall::read(&w.numbers()), Some(w));
    }

    #[test]
    fn only_the_sides_of_the_gap_are_steeper_than_sand_lies() {
        let w = wall();
        for k in 0..4000 {
            let p = [960.0 + (k % 63) as f32 * 1.3, 260.0 + (k / 63) as f32 * 1.3];
            let h = |x: f32, z: f32| w.height([p[0] + x, p[1] + z], 1024.0, 38.0);
            let s = ((h(1.0, 0.0) - h(-1.0, 0.0)) / 2.0).hypot((h(0.0, 1.0) - h(0.0, -1.0)) / 2.0);
            let [along, _] = w.place(p, 1024.0);
            // at its ends the ridge bends round while it comes down: there the sand slides for a moment
            let most = if (along - w.gap_at(38.0).0).abs() < 14.0 { 2.2 } else if along.abs() > 32.0 { 1.15 } else { 0.95 };
            assert!(s < most, "{s} at {p:?}, {along} along");
        }
    }
}
