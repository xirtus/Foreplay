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

/// One layer of cells of dye.
#[derive(Clone, Copy, Debug)]
pub struct Cells {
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
    /// How much of each colour goes through this layer. `grow` is how wide the
    /// cells are drawn, 0 to 1.
    fn through(&self, q: Vec3, n: Vec3, grow: f32, many: f32) -> Vec3 {
        let p = q / self.apart + self.apart * 17.0;
        let x = Vec3::Y.cross(n).normalize_or(Vec3::X);
        let y = n.cross(x);
        let (mut held, mut dye) = (0.0f32, self.dye);
        for (c, off) in near(p, n, 0.55) {
            let [from, to] = self.share;
            let which = own(c, 5.3);
            if which < from || which > from + (to - from) * many.min(1.2) {
                continue;
            }
            let (far, a) = (off.length(), off.dot(y).atan2(off.dot(x)));
            // Each is drawn as wide as its own muscles pull.
            let wide = (grow + 0.75 * (own(c, 77.0) - 0.5)).clamp(0.0, 1.0);
            let r = self.half[0] + (self.half[1] - self.half[0]) * wide;
            let turn = own(c, 13.0) * TAU;
            let edge = r
                * (1.0
                    + self.ragged
                        * (0.55 * (2.0 * a + turn).sin()
                            + 0.45 * (3.0 * a + 2.3 * turn).sin()
                            + 0.22 * (5.0 * a + 3.1 * turn).sin()));
            if far > edge + 0.30 + self.deep {
                continue;
            }
            // The same dye in a wider bag is thinner.
            let half = 0.5 * (self.half[0] + self.half[1]);
            let thick = (half / r).powf(0.9).clamp(0.80, 2.2);
            let soft = 0.030 + self.deep;
            let bag = smooth(edge + soft, edge - soft, far) * (0.88 + 0.12 * far / r);
            // Light spreads in the flesh below, so it is darker round a cell.
            let halo = 0.13 * smooth(edge + 0.26, edge - 0.05, far);
            let here = bag.max(halo) * thick;
            if here > held {
                (held, dye) = (here, self.dye.lerp(self.other, own(c, 61.0).powi(2)));
            }
        }
        (dye * -held).exp()
    }
}

impl Skin {
    /// `q` in millimetres on the skin at rest, facing `n`. `grow` says how wide
    /// the cells are drawn, 0 pale to 1 dark, and `many` how many there are.
    #[must_use]
    pub fn seen(&self, q: Vec3, n: Vec3, grow: f32, many: f32) -> Seen {
        let mut through = Vec3::ONE;
        if many > 0.0 {
            for c in self.cells {
                through *= c.through(q, n, grow, many);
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

/// The market squid of California: near black and maroon cells, golden ones
/// between them, and grey ones deep in the skin.
pub static OPAL: Skin = Skin {
    cells: &[
        Cells {
            apart: 1.05,
            dye: Vec3::new(0.0, 0.40, 4.20),
            other: Vec3::new(0.0, 1.30, 4.60),
            half: [0.16, 0.50],
            ragged: 0.22,
            share: [0.40, 0.82],
            deep: 0.0,
        },
        Cells {
            apart: 2.3,
            dye: Vec3::new(0.42, 0.40, 0.30),
            other: Vec3::new(0.70, 0.62, 0.42),
            half: [0.10, 0.24],
            ragged: 0.15,
            share: [0.0, 0.25],
            deep: 0.16,
        },
        Cells {
            apart: 1.05,
            dye: Vec3::new(1.70, 4.00, 3.40),
            other: Vec3::new(0.60, 2.60, 3.60),
            half: [0.12, 0.38],
            ragged: 0.12,
            share: [0.82, 0.90],
            deep: 0.0,
        },
        Cells {
            apart: 1.05,
            dye: Vec3::new(4.10, 4.50, 3.60),
            other: Vec3::new(2.90, 4.40, 3.40),
            half: [0.09, 0.47],
            ragged: 0.09,
            share: [0.0, 0.40],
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
            apart: 1.90,
            dye: Vec3::new(0.45, 0.85, 1.05),
            other: Vec3::new(0.20, 0.70, 1.20),
            half: [0.20, 0.56],
            ragged: 0.25,
            share: [0.0, 0.95],
            deep: 0.06,
        },
        Cells {
            apart: 1.45,
            dye: Vec3::new(1.05, 1.35, 1.10),
            other: Vec3::new(1.60, 1.80, 1.40),
            half: [0.14, 0.46],
            ragged: 0.18,
            share: [0.0, 0.92],
            deep: 0.0,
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
            apart: 0.95,
            dye: Vec3::new(0.02, 0.32, 0.80),
            other: Vec3::new(0.05, 0.70, 1.00),
            half: [0.16, 0.56],
            ragged: 0.30,
            share: [0.0, 0.90],
            deep: 0.10,
        },
        Cells {
            apart: 0.70,
            dye: Vec3::new(0.75, 1.20, 1.00),
            other: Vec3::new(0.25, 0.95, 1.00),
            half: [0.12, 0.44],
            ragged: 0.16,
            share: [0.0, 0.88],
            deep: 0.0,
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
            apart: 58.0,
            dye: Vec3::new(0.10, 0.80, 0.80),
            other: Vec3::new(0.40, 1.10, 0.90),
            half: [0.18, 0.54],
            ragged: 0.30,
            share: [0.0, 0.85],
            deep: 0.10,
        },
        Cells {
            apart: 36.0,
            dye: Vec3::new(1.30, 1.40, 1.10),
            other: Vec3::new(0.50, 1.30, 1.10),
            half: [0.12, 0.42],
            ragged: 0.18,
            share: [0.0, 0.80],
            deep: 0.0,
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

    fn mean(skin: &Skin, grow: f32) -> f32 {
        let n = Vec3::Z;
        (0..4000)
            .map(|i| {
                let q = vec3((i % 80) as f32 * 0.37, (i / 80) as f32 * 0.41, 0.2);
                skin.seen(q, n, grow, 1.0).through.y
            })
            .sum::<f32>()
            / 4000.0
    }

    /// Cells drawn wide darken a squid, and no light comes from nowhere.
    #[test]
    fn it_darkens_as_the_cells_grow() {
        for skin in [&OPAL, &WINE, &BRICK] {
            let [pale, half, dark] = [0.0, 0.5, 1.0].map(|g| mean(skin, g));
            assert!(pale > half && half > dark, "{pale} {half} {dark}");
            assert!(pale < 1.0 && dark > 0.0);
        }
    }
}
