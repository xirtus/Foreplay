// SPDX-License-Identifier: MPL-2.0
//! Sand seas with no flat ground in them: a mountain of sand with arms, dunes on its flanks and
//! dunes between those, all shaped by winds that take turns.

use super::{Blow, Dunes};

/// What a sand sea starts from. The wind makes the rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sea {
    /// Side of the square in metres; it repeats without a seam.
    pub size: f32,
    /// Sand on the whole of it, metres. The dunes grow about this high.
    pub depth: f32,
    /// Sand under the lowest hollows, metres.
    pub spare: f32,
    /// Height of the great dune above the sand round it, and the reach of its foot, metres.
    pub great: [f32; 2],
    /// Share of the year in which the wind comes from two other sides. 0 gives crescents and long
    /// ridges, 0.6 star dunes with winding arms.
    pub turning: f32,
    pub seed: u32,
}

impl Default for Sea {
    fn default() -> Self {
        Self { size: 1024.0, depth: 13.0, spare: 7.0, great: [85.0, 300.0], turning: 0.6, seed: 5 }
    }
}

impl Sea {
    /// The wind in the `k`-th part of the years: mostly along +X, with seasons from both sides.
    pub fn season(&self, k: usize) -> Blow {
        let year = (k % 40) as f32 / 40.0;
        let sway = 0.42 * (k as f32 * 0.31).sin();
        let toward = if year < 1.0 - self.turning {
            0.0
        } else if year < 1.0 - self.turning * 0.5 {
            2.15
        } else {
            -2.0
        };
        Blow { toward: toward + sway, speed: 0.45 }
    }

    /// Where the great dune stands, metres from the corner.
    pub fn great_at(&self) -> [f32; 2] {
        [self.size * 0.5; 2]
    }

    /// Lets the winds build it, on a grid of 256 cells at first and `finer` times twice as many after.
    pub fn grow(&self, finer: u32) -> Dunes {
        let n = 256;
        let mut d = Dunes::new(n, self.size / n as f32);
        // deep enough that the wind never gets down to the floor
        d.sand.fill(self.depth + self.spare);
        d.lumps(self.depth * 0.55, 150.0, self.seed);
        d.lumps(self.depth * 0.45, 80.0, self.seed + 1);
        d.lumps(self.depth * 0.18, 34.0, self.seed + 2);
        let ([high, reach], [cx, cz]) = (self.great, self.great_at());
        for (i, s) in d.sand.iter_mut().enumerate() {
            let at = |k: usize| (k as f32 + 0.5) * self.size / n as f32;
            let (x, z) = (at(i % n) - cx, at(i / n) - cz);
            // three arms, one behind the lee of each wind
            let arms = 0.5 + 0.5 * (3.0 * z.atan2(x) + 0.6).cos();
            let r = (x * x + z * z).sqrt() / (reach * (0.72 + 0.40 * arms));
            *s += high * (1.0 - r).max(0.0).powf(1.25);
        }
        self.years(&mut d, 0, 120);
        for (k, (steps, tall, wide)) in (0..finer).zip([(80, 7.0, 34.0), (45, 2.6, 19.0), (12, 0.0, 9.0)]) {
            d = d.finer();
            // small dunes start on the big ones
            d.lumps(tall, wide, self.seed + 3 + k);
            self.years(&mut d, 7 * k as usize, steps);
        }
        d
    }

    fn years(&self, d: &mut Dunes, from: usize, steps: usize) {
        for k in from..from + steps {
            let w = self.season(k);
            d.blow(w, d.longest_step(w));
        }
    }
}
