//! Living skin, as squids, octopuses and many fishes have it: clear cells of
//! dye that lie one layer over the other, above plates that mirror and white
//! flesh. Light goes down through the cells and comes back up through them, so
//! they darken what lies below; they are not spots painted on it.
//!
//! A cell is a bag of dye with muscles all round it. Drawn wide it is large,
//! thin and pale, at rest it is small, thick and dark: its dye stays the same.
//! At most it grows to fifteen times its area (Williams and others 2019,
//! Dynamic pigmentary and structural coloration within cephalopod chromatophore
//! organs), with 18 to 30 muscles on its edge. The plates below mirror a
//! narrow band of colours, shorter ones the more aslant they are seen (Mathger
//! and others 2009, Mechanisms and behavioural functions of structural
//! coloration in cephalopods).

use crate::coat::smooth;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::TAU;

/// Which cells they are: a squid has nerves of their own for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Gold,
    Red,
    Dark,
}

/// How the muscles pull on the cells at a moment.
#[derive(Clone, Copy, Debug)]
pub struct Mood {
    /// How wide the golden, red and dark ones are drawn: 0 shut, 1 wide.
    pub open: [f32; 3],
    /// Dark clouds that roll along the body, and from one to the next in
    /// millimetres of skin.
    pub cloud: f32,
    pub apart: f32,
    /// How strongly each cell beats in a time of its own.
    pub flicker: f32,
    /// In seconds.
    pub time: f32,
}

impl Mood {
    /// All cells drawn alike.
    #[must_use]
    pub const fn even(open: f32) -> Self {
        Self {
            open: [open; 3],
            cloud: 0.0,
            apart: 80.0,
            flicker: 0.0,
            time: 0.0,
        }
    }

    /// Gone pale, as a squid is that has just been frightened.
    pub const PALE: Self = Self::even(0.0);

    /// Flushed: the red and dark ones wide open.
    pub const FLUSH: Self = Self {
        open: [0.9, 1.0, 0.75],
        ..Self::even(0.0)
    };

    /// The mood in which `skin` over flesh of the colour `flesh` comes nearest
    /// to the ground behind it.
    #[must_use]
    pub fn like(skin: &Skin, flesh: Vec3, ground: Vec3) -> Self {
        let tried = (0..125).map(|i| {
            let mut m = Self::even(0.0);
            m.open = [i % 5, i / 5 % 5, i / 25].map(|k| k as f32 / 4.0);
            let miss = (flesh * skin.mean(&m) - ground).length_squared();
            (miss, m)
        });
        tried
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(Self::PALE, |t| t.1)
    }

    /// From this mood to another.
    #[must_use]
    pub fn towards(&self, to: &Self, far: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * far;
        Self {
            open: [0, 1, 2].map(|k| mix(self.open[k], to.open[k])),
            cloud: mix(self.cloud, to.cloud),
            apart: mix(self.apart, to.apart),
            flicker: mix(self.flicker, to.flicker),
            time: mix(self.time, to.time),
        }
    }

    /// How wide the cell `c` of that kind is drawn at `q`.
    fn wide(&self, kind: Kind, c: Vec3, q: Vec3) -> f32 {
        let open = self.open[kind as usize];
        // Clouds roll from head to tail with a ragged front.
        let front = 0.5 * (q.x * 0.09).sin() + 0.4 * (q.z * 0.13 + 1.0).sin();
        let wave = smooth(
            0.0,
            0.9,
            (q.y / self.apart * TAU - 4.5 * self.time + front).sin(),
        );
        let dark = if kind == Kind::Gold { 0.4 } else { 1.0 };
        let own_time = self.time * (6.0 + 5.0 * own(c, 29.0)) + own(c, 83.0) * TAU;
        // Shut or wide open they are nearly alike, between that each has its own way.
        let spread = 0.35 + 1.6 * open * (1.0 - open);
        (open
            + spread * (own(c, 77.0) - 0.5)
            + self.cloud * dark * wave
            + 0.45 * self.flicker * own_time.sin())
        .clamp(0.0, 1.0)
    }
}

/// What lies at a place in the skin.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    /// How many of its cells there are.
    pub many: f32,
    /// Golden cells go to orange at 1; dark ones to purple at -1.
    pub warm: f32,
}

/// One layer of cells of dye.
#[derive(Clone, Copy, Debug)]
pub struct Cells {
    pub kind: Kind,
    /// How far they are apart, in millimetres.
    pub apart: f32,
    /// How much of red, green and blue they hold back where they lie half
    /// open.
    pub dye: Vec3,
    /// The same for the cell that is least like it; the rest lie between.
    pub other: Vec3,
    /// Half their width at rest and drawn wide, against how far they are
    /// apart.
    pub half: [f32; 2],
    /// How unlike in size they are: 0 all alike, 1 from nothing to twice as
    /// wide.
    pub uneven: f32,
    /// How far they are from round.
    pub ragged: f32,
    /// Which of the places hold one, from and to a share of all. Layers whose
    /// cells are `apart` alike lie on the same places, so shares that do not
    /// meet keep them from lying over each other.
    pub share: [f32; 2],
    /// How blurred they are by the skin above them, against how far they are
    /// apart.
    pub deep: f32,
}

/// The plates under them.
#[derive(Clone, Copy, Debug)]
pub struct Plates {
    /// Size of a patch of them and of one plate, in millimetres.
    pub size: [f32; 2],
    /// The colours they mirror, in nanometres, from patch to patch.
    pub peak: [f32; 2],
    /// How strongly, and how many of the plates lie open.
    pub shine: f32,
    pub open: f32,
    /// How much of the light the whole layer throws back as silver does.
    pub silver: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Skin {
    pub cells: &'static [Cells],
    pub plates: Plates,
}

/// What a skin does with light at one place.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// How much of each colour goes through the dye.
    pub through: Vec3,
    /// The colour the plates mirror, in nanometres, and how strongly; or how
    /// far the silver turns blue aslant, and less than 0 how much there is.
    pub film: Vec2,
    /// How far a plate leans from the skin.
    pub lean: Vec3,
}

fn own(c: Vec3, k: f32) -> f32 {
    ((c.dot(vec3(127.1, 311.7, 74.7)) + k).rem_euclid(TAU).sin() * 43_758.547).rem_euclid(1.0)
}

/// The places near `p` in a skin that faces `n`, each with its own number: the
/// way from `p` to it along the skin.
fn near(p: Vec3, n: Vec3, shake: f32) -> impl Iterator<Item = (Vec3, Vec3)> {
    let i = p.floor();
    (0..27).filter_map(move |k: i32| {
        let c = i + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let off = c + 0.5 + shake * (vec3(own(c, 3.7), own(c, 41.3), own(c, 97.1)) - 0.5) - p;
        let deep = off.dot(n);
        (deep.abs() < 0.5).then_some((c, off - n * deep))
    })
}

impl Cells {
    /// How much of each colour goes through this layer. `free` is how far off
    /// the nearest dark cell is: golden ones fill the room between those and
    /// end short of them.
    fn through(&self, q: Vec3, n: Vec3, mood: &Mood, here: Place, free: &mut f32) -> Vec3 {
        let Place { mut many, warm } = here;
        if self.kind == Kind::Gold {
            many *= 1.0 + 0.6 * warm.min(0.0) + 0.3 * warm.max(0.0);
        }
        let p = q / self.apart + self.apart * 17.0;
        let x = Vec3::Y.cross(n).normalize_or(Vec3::X);
        let y = n.cross(x);
        let (mut held, mut dye) = (0.0f32, self.dye);
        let (dark, gold) = (self.kind == Kind::Dark, self.kind == Kind::Gold);
        for (c, off) in near(p, n, 0.55) {
            let [from, to] = self.share;
            let which = own(c, 5.3);
            if which < from || which > from + (to - from) * many.min(1.2) {
                continue;
            }
            let (far, a) = (off.length(), off.dot(y).atan2(off.dot(x)));
            // Each is drawn as wide as its own muscles pull.
            let wide = mood.wide(self.kind, c, q);
            let size = 1.0 + self.uneven * (2.0 * own(c, 67.0) - 1.0);
            let r = size * (self.half[0] + (self.half[1] - self.half[0]) * wide);
            let turn = own(c, 13.0) * TAU;
            let edge = r
                * (1.0
                    + self.ragged
                        * (0.55 * (2.0 * a + turn).sin()
                            + 0.45 * (3.0 * a + 2.3 * turn).sin()
                            + 0.22 * (5.0 * a + 3.1 * turn).sin()));
            if dark && self.deep == 0.0 {
                *free = free.min((far - edge) * self.apart);
            }
            if far > edge + 0.30 + self.deep {
                continue;
            }
            // The same dye in a wider bag is thinner.
            let half = 0.5 * (self.half[0] + self.half[1]);
            let thick = (size * half / r).powf(1.4).clamp(0.62, 2.2);
            let soft = 0.030 + self.deep;
            let mut bag = smooth(edge + soft, edge - soft, far) * (0.88 + 0.12 * far / r);
            if gold {
                bag *= smooth(0.03, 0.09, *free / self.apart);
            }
            // Light spreads in the flesh below, so it is darker round a cell.
            let halo = 0.13 * smooth(edge + 0.26, edge - 0.05, far);
            let here = bag.max(halo) * thick;
            if here > held {
                (held, dye) = (here, self.dye.lerp(self.other, own(c, 61.0).powi(2)));
                if gold {
                    dye.y *= 1.0 + 1.3 * warm.max(0.0);
                } else {
                    dye *= Vec3::ONE.lerp(vec3(0.36, 1.0, 0.52), (-warm).clamp(0.0, 1.0));
                }
            }
        }
        (dye * -held).exp()
    }
}

impl Skin {
    /// How much of each colour goes through all cells, over a piece of skin.
    #[must_use]
    pub fn mean(&self, mood: &Mood) -> Vec3 {
        let step = self.cells.iter().fold(f32::MAX, |a, c| a.min(c.apart)) * 0.37;
        let here = Place {
            many: 1.0,
            warm: 0.0,
        };
        let one = |i: i32| {
            let q = vec3((i % 24) as f32, (i / 24) as f32 * 1.1, 0.3) * step;
            self.seen(q, Vec3::Z, mood, here).through
        };
        (0..24 * 24).map(one).sum::<Vec3>() / (24.0 * 24.0)
    }

    /// `q` in millimetres on the skin at rest, facing `n`.
    #[must_use]
    pub fn seen(&self, q: Vec3, n: Vec3, mood: &Mood, here: Place) -> Seen {
        let mut through = Vec3::ONE;
        if here.many > 0.0 {
            let mut free = f32::MAX;
            for c in self.cells {
                through *= c.through(q, n, mood, here, &mut free);
            }
        }
        let g = &self.plates;
        let pick = |size: f32, s: f32| {
            near(q / size + s, n, 0.9)
                .min_by(|a, b| a.1.length_squared().total_cmp(&b.1.length_squared()))
                .map_or((0.0, 0.0, Vec3::ZERO), |(c, off)| {
                    let lean = vec3(own(c, 21.0), own(c, 57.0), own(c, 88.0)) - 0.5;
                    (off.length(), own(c, 9.0), lean)
                })
        };
        let (far, patch, _) = pick(g.size[0], 3.0);
        let (_, one, lean) = pick(g.size[1], 31.0);
        let there = smooth(0.62, 0.35, far + 0.35 * (patch - 0.5));
        let open = one < g.open && there > 0.0;
        Seen {
            through,
            // Dye above dims both on the way in and out. Where no plate lies
            // open the layer is silver, and a little blue aslant.
            film: if open {
                vec2(
                    g.peak[0]
                        + (g.peak[1] - g.peak[0]) * (0.75 * patch + 0.25 * (one * 7.0).fract()),
                    g.shine * there * through.y,
                )
            } else {
                vec2(0.30, -g.silver * through.y)
            },
            lean: if open {
                0.55 * lean * there
            } else {
                Vec3::ZERO
            },
        }
    }
}

/// From the darkest layer to the golden, which need to know where those are.
///
/// The market squid of California: near black and maroon cells, golden ones
/// between them, and red ones deep in the skin that open when it flushes.
pub static OPAL: Skin = Skin {
    cells: &[
        Cells {
            kind: Kind::Red,
            apart: 1.40,
            dye: Vec3::new(0.16, 1.30, 1.45),
            other: Vec3::new(0.34, 1.60, 1.50),
            half: [0.08, 0.66],
            uneven: 0.30,
            ragged: 0.18,
            share: [0.0, 0.85],
            deep: 0.14,
        },
        Cells {
            kind: Kind::Dark,
            apart: 0.92,
            dye: Vec3::new(5.20, 5.60, 4.60),
            other: Vec3::new(2.60, 5.20, 4.20),
            half: [0.17, 0.56],
            uneven: 0.28,
            ragged: 0.10,
            share: [0.0, 0.46],
            deep: 0.0,
        },
        Cells {
            kind: Kind::Red,
            apart: 0.92,
            dye: Vec3::new(1.70, 4.00, 3.40),
            other: Vec3::new(0.60, 2.60, 3.60),
            half: [0.12, 0.38],
            uneven: 0.45,
            ragged: 0.12,
            share: [0.46, 0.51],
            deep: 0.0,
        },
        Cells {
            kind: Kind::Gold,
            apart: 0.92,
            dye: Vec3::new(0.0, 0.52, 4.80),
            other: Vec3::new(0.0, 1.30, 4.60),
            half: [0.20, 0.62],
            uneven: 0.45,
            ragged: 0.24,
            share: [0.51, 0.90],
            deep: 0.0,
        },
    ],
    plates: Plates {
        size: [3.2, 0.16],
        peak: [450.0, 650.0],
        shine: 0.34,
        open: 0.10,
        silver: 0.85,
    },
};

/// The Humboldt squid: small cells of brick and wine, so close that they join.
pub static WINE: Skin = Skin {
    cells: &[
        Cells {
            kind: Kind::Dark,
            apart: 1.45,
            dye: Vec3::new(1.05, 1.35, 1.10),
            other: Vec3::new(1.60, 1.80, 1.40),
            half: [0.14, 0.46],
            uneven: 0.0,
            ragged: 0.18,
            share: [0.0, 0.92],
            deep: 0.0,
        },
        Cells {
            kind: Kind::Gold,
            apart: 1.90,
            dye: Vec3::new(0.45, 0.85, 1.05),
            other: Vec3::new(0.20, 0.70, 1.20),
            half: [0.20, 0.56],
            uneven: 0.0,
            ragged: 0.25,
            share: [0.0, 0.95],
            deep: 0.06,
        },
    ],
    plates: Plates {
        size: [6.0, 0.30],
        peak: [560.0, 660.0],
        shine: 0.05,
        open: 0.08,
        silver: 0.18,
    },
};

/// The giant octopus: a fine net of brown and brick, orange between.
pub static BRICK: Skin = Skin {
    cells: &[
        Cells {
            kind: Kind::Dark,
            apart: 0.70,
            dye: Vec3::new(0.75, 1.20, 1.00),
            other: Vec3::new(0.25, 0.95, 1.00),
            half: [0.12, 0.44],
            uneven: 0.0,
            ragged: 0.16,
            share: [0.0, 0.88],
            deep: 0.0,
        },
        Cells {
            kind: Kind::Gold,
            apart: 0.95,
            dye: Vec3::new(0.02, 0.32, 0.80),
            other: Vec3::new(0.05, 0.70, 1.00),
            half: [0.16, 0.56],
            uneven: 0.0,
            ragged: 0.30,
            share: [0.0, 0.90],
            deep: 0.10,
        },
    ],
    plates: Plates {
        size: [7.0, 0.35],
        peak: [470.0, 560.0],
        shine: 0.03,
        open: 0.08,
        silver: 0.05,
    },
};

/// The Kraken, made up: cells as large as coins, for a hide that is seen from
/// afar.
pub static ABYSS: Skin = Skin {
    cells: &[
        Cells {
            kind: Kind::Dark,
            apart: 36.0,
            dye: Vec3::new(1.30, 1.40, 1.10),
            other: Vec3::new(0.50, 1.30, 1.10),
            half: [0.12, 0.42],
            uneven: 0.0,
            ragged: 0.18,
            share: [0.0, 0.80],
            deep: 0.0,
        },
        Cells {
            kind: Kind::Gold,
            apart: 58.0,
            dye: Vec3::new(0.10, 0.80, 0.80),
            other: Vec3::new(0.40, 1.10, 0.90),
            half: [0.18, 0.54],
            uneven: 0.0,
            ragged: 0.30,
            share: [0.0, 0.85],
            deep: 0.10,
        },
    ],
    plates: Plates {
        size: [260.0, 12.0],
        peak: [440.0, 540.0],
        shine: 0.16,
        open: 0.10,
        silver: 0.12,
    },
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells drawn wide darken a squid, and no light comes from nowhere.
    #[test]
    fn it_darkens_as_the_cells_grow() {
        for skin in [&OPAL, &WINE, &BRICK, &ABYSS] {
            let [pale, half, dark] = [0.0, 0.5, 1.0].map(|g| skin.mean(&Mood::even(g)).y);
            assert!(pale > half && half > dark, "{pale} {half} {dark}");
            assert!(pale < 1.0 && dark > 0.0);
        }
    }

    /// Flushed it is redder than pale, and over dark ground it goes darker
    /// than over sand.
    #[test]
    fn it_flushes_and_hides() {
        let red = |m: &Mood| {
            let c = OPAL.mean(m);
            c.x / c.y
        };
        assert!(red(&Mood::FLUSH) > 1.5 * red(&Mood::PALE));
        let flesh = Vec3::splat(0.5);
        let on = |ground: Vec3| {
            let m = Mood::like(&OPAL, flesh, ground);
            (flesh * OPAL.mean(&m), m)
        };
        let (rock, _) = on(vec3(0.05, 0.05, 0.04));
        let (sand, _) = on(vec3(0.42, 0.38, 0.28));
        assert!(rock.y < 0.75 * sand.y, "{rock} {sand}");
    }

    /// A cloud darkens the skin where it is and moves on.
    #[test]
    fn clouds_roll() {
        let here = Place {
            many: 1.0,
            warm: 0.0,
        };
        let dark = |y: f32, time: f32| {
            let m = Mood {
                cloud: 1.0,
                time,
                ..Mood::even(0.1)
            };
            (0..400)
                .map(|i| {
                    let q = vec3((i % 20) as f32 * 0.31, y + (i / 20) as f32 * 0.33, 0.0);
                    OPAL.seen(q, Vec3::Z, &m, here).through.y
                })
                .sum::<f32>()
        };
        let when: Vec<f32> = (0..14).map(|t| dark(0.0, t as f32 * 0.1)).collect();
        let (low, high) = when
            .iter()
            .fold((f32::MAX, 0.0f32), |a, w| (a.0.min(*w), a.1.max(*w)));
        assert!(low < 0.8 * high, "{when:?}");
    }
}
