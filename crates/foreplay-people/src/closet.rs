// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The closet: ready garments as plain numbers, and outfits put together from
//! them. Every one is a [`Design`], a [`Fabric`], a Matsynth cloth by name,
//! dyes, and a list of what is sewn on. Change any number and it is another garment.

use crate::wardrobe::Dressed;
use bevy_math::{Vec2, Vec3};
use foreplay_drape::trim::{Lay, Piece, Stuff, normals, strap};
use foreplay_drape::{Arms, Design, Elastic, Fabric, Line, Lower, Top};

/// What is sewn on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Trim {
    /// Ribbed band round the neck, this high.
    Neckband(f32),
    /// Stand, fall, point: metres.
    Collar(f32, f32, f32),
    /// Turned back fronts of a jacket: how wide, and with a notch or without.
    Lapels(f32),
    Hood(f32),
    /// Doubled strip down the front with buttons this far apart.
    Buttons(f32),
    Zip,
    /// Size, and how high its top is over the waist.
    ChestPocket(f32, f32),
    /// Pocket for both hands of a sweatshirt.
    Muff,
    /// Patch pockets low on the front of a jacket.
    SidePockets,
    /// Five pockets, fly, yoke and gold stitching.
    Jeans,
    /// Slanted pockets, a sharp crease and a clean waistband.
    Dress,
    Belt([f32; 3]),
    /// Dungaree straps with metal clips, this wide.
    Braces(f32),
    /// Thin straps from the edge in front over the shoulders.
    Spaghetti(f32),
}

/// Drawings over the threads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Print {
    Plain,
    /// Hibiscus and palm leaves: ground, flower, leaf.
    Aloha([[f32; 3]; 3]),
    /// Stripes along the cloth: width, colour, how many times their own width apart.
    Stripes(f32, [f32; 3], f32),
    /// Two-way checks.
    Check(f32, [f32; 3]),
}

#[derive(Clone, Copy, Debug)]
pub struct Garment {
    pub name: &'static str,
    pub design: Design,
    pub fabric: Fabric,
    /// A cloth of `matsynth::cloth::CLOTHS`.
    pub cloth: &'static str,
    /// Warp (or yarn, or pile) and weft, linear.
    pub dye: [[f32; 3]; 2],
    pub print: Print,
    pub trims: &'static [Trim],
    /// 0 for the sofa, 1 for a night out.
    pub dressy: f32,
}

const fn round(wide: f32, front: f32) -> Top {
    Top::Neck { line: Line::Round, wide, front, back: 0.018 }
}
const fn sleeve(long: f32, wide: f32) -> Arms {
    Arms::Sleeve { long, wide }
}
const fn hem(to: f32, flare: f32) -> Lower {
    Lower::Hem { to, flare }
}
const fn legs(to: f32, close: f32, ease: f32, flare: f32) -> Lower {
    Lower::Legs { to, close, ease, flare }
}
const NONE: Elastic = Elastic { waist: 0.0, hem: 0.0, cuff: 0.0, neck: 0.0, deep: 0.0 };
const RIBBED: Elastic = Elastic { waist: 0.0, hem: 0.80, cuff: 0.72, neck: 0.0, deep: 0.055 };
const E: f32 = 0.012;

const fn top(neck: Top, arms: Arms, fit: f32, ease: f32, lower: Lower) -> Design {
    Design { top: neck, arms, fit, ease, lower, elastic: NONE, open: 0.0, edge: E }
}
const fn bottom(rise: f32, fit: f32, ease: f32, lower: Lower) -> Design {
    Design { top: Top::Waist { rise }, arms: Arms::Strap(0.0), fit, ease, lower, elastic: NONE, open: 0.0, edge: E }
}
const fn same(c: [f32; 3]) -> [[f32; 3]; 2] {
    [c, c]
}
const WHITE: [f32; 3] = [0.70, 0.69, 0.66];
const BLACK: [f32; 3] = [0.012, 0.012, 0.014];
const NAVY: [f32; 3] = [0.016, 0.024, 0.055];
const CHARCOAL: [f32; 3] = [0.040, 0.042, 0.047];
const INDIGO: [[f32; 3]; 2] = [[0.030, 0.055, 0.125], [0.58, 0.57, 0.53]];

const fn made(name: &'static str, design: Design, fabric: Fabric, cloth: &'static str, dye: [[f32; 3]; 2], trims: &'static [Trim], dressy: f32) -> Garment {
    Garment { name, design, fabric, cloth, dye, print: Print::Plain, trims, dressy }
}
const VEE: Top = Top::Neck { line: Line::Vee, wide: 0.085, front: 0.165, back: 0.016 };
const SHIRT_NECK: Top = Top::Neck { line: Line::Round, wide: 0.076, front: 0.075, back: 0.012 };

pub const CLOSET: [Garment; 38] = [
    // tops
    made("t-shirt", top(round(0.090, 0.092), sleeve(0.35, 0.06), 0.25, 0.12, hem(0.90, 0.0)), Fabric::JERSEY, "jersey", same(WHITE), &[Trim::Neckband(0.018)], 0.1),
    made("boxy t-shirt", top(round(0.092, 0.080), sleeve(0.45, 0.13), 0.0, 0.26, hem(0.95, 0.0)), Fabric::JERSEY, "jersey", same([0.16, 0.115, 0.075]), &[Trim::Neckband(0.024)], 0.3),
    made("baby tee", top(round(0.095, 0.085), sleeve(0.24, 0.015), 0.9, -0.02, hem(0.12, 0.0)), Fabric::JERSEY, "jersey", same([0.60, 0.22, 0.27]), &[Trim::Neckband(0.012)], 0.4),
    made("tank top", top(round(0.100, 0.150), Arms::Strap(0.035), 0.8, -0.03, hem(0.75, 0.0)), Fabric::JERSEY, "rib knit", same(WHITE), &[], 0.2),
    made("tube top", top(Top::Tube { high: 0.045 }, Arms::Strap(0.0), 1.0, -0.08, hem(0.05, 0.0)), Fabric::STRETCH, "velour", [[0.24, 0.012, 0.055], [0.12, 0.006, 0.028]], &[], 0.6),
    made("camisole", top(Top::Neck { line: Line::Heart, wide: 0.105, front: 0.165, back: 0.13 }, Arms::Strap(0.012), 0.7, 0.05, hem(0.75, 0.08)), Fabric::SATIN, "silk satin", same([0.58, 0.44, 0.34]), &[], 0.7),
    made("blouse", top(VEE, sleeve(1.0, 0.16), 0.35, 0.18, hem(0.85, 0.05)), Fabric { ..Fabric::SATIN }, "silk", [[0.50, 0.42, 0.33], [0.56, 0.48, 0.38]], &[Trim::Collar(0.022, 0.040, 0.012), Trim::Buttons(0.075)], 0.6),
    made("dress shirt", top(SHIRT_NECK, sleeve(1.0, 0.06), 0.45, 0.14, hem(1.0, 0.0)), Fabric::POPLIN, "linen", [[0.68, 0.70, 0.74], [0.68, 0.70, 0.74]], &[Trim::Collar(0.030, 0.044, 0.030), Trim::Buttons(0.085), Trim::ChestPocket(0.11, 0.20)], 0.6),
    Garment { print: Print::Aloha([[0.022, 0.085, 0.120], [0.62, 0.075, 0.060], [0.10, 0.26, 0.10]]), ..made("hawaiian shirt", top(Top::Neck { line: Line::Vee, wide: 0.084, front: 0.135, back: 0.014 }, sleeve(0.50, 0.12), 0.0, 0.22, hem(0.95, 0.02)), Fabric::RAYON, "rayon", same([0.022, 0.085, 0.120]), &[Trim::Collar(0.012, 0.058, 0.026), Trim::Buttons(0.090), Trim::ChestPocket(0.12, 0.19)], 0.4) },
    Garment { print: Print::Stripes(0.011, NAVY, 2.4), ..made("sailor top", top(Top::Neck { line: Line::Round, wide: 0.125, front: 0.055, back: 0.030 }, sleeve(0.80, 0.05), 0.5, 0.05, hem(0.80, 0.0)), Fabric::JERSEY, "jersey", same(WHITE), &[], 0.4) },
    made("sweatshirt", Design { elastic: RIBBED, ..top(round(0.092, 0.085), sleeve(0.98, 0.13), 0.0, 0.24, hem(0.80, 0.0)) }, Fabric::FLEECE, "jersey", same([0.24, 0.245, 0.25]), &[Trim::Neckband(0.026)], 0.1),
    made("fisherman sweater", Design { elastic: RIBBED, ..top(round(0.090, 0.075), sleeve(0.98, 0.12), 0.1, 0.20, hem(0.85, 0.0)) }, Fabric::KNIT, "cable knit", same([0.60, 0.52, 0.38]), &[Trim::Neckband(0.030)], 0.4),
    made("nordic sweater", Design { elastic: RIBBED, ..top(round(0.090, 0.075), sleeve(0.98, 0.12), 0.1, 0.18, hem(0.85, 0.0)) }, Fabric::KNIT, "fair isle", [[0.050, 0.070, 0.105], [0.62, 0.55, 0.42]], &[Trim::Neckband(0.030)], 0.4),
    made("loose sweater", Design { elastic: Elastic { hem: 0.9, cuff: 0.8, deep: 0.04, ..NONE }, ..top(Top::Neck { line: Line::Round, wide: 0.150, front: 0.100, back: 0.05 }, sleeve(1.0, 0.20), 0.0, 0.32, hem(1.1, 0.0)) }, Fabric::KNIT, "loose knit", same([0.50, 0.25, 0.22]), &[], 0.5),
    // hoodies and jackets
    made("hoodie", Design { elastic: RIBBED, ..top(round(0.096, 0.095), sleeve(1.0, 0.14), 0.0, 0.26, hem(0.85, 0.0)) }, Fabric::FLEECE, "jersey", same([0.055, 0.095, 0.075]), &[Trim::Hood(0.20), Trim::Muff], 0.1),
    made("big hoodie", Design { elastic: RIBBED, ..top(round(0.100, 0.095), sleeve(1.02, 0.24), 0.0, 0.46, hem(1.15, 0.0)) }, Fabric::FLEECE, "jersey", same([0.30, 0.235, 0.165]), &[Trim::Hood(0.23), Trim::Muff], 0.3),
    made("zip hoodie", Design { elastic: RIBBED, ..top(round(0.096, 0.110), sleeve(1.0, 0.13), 0.05, 0.24, hem(0.85, 0.0)) }, Fabric::FLEECE, "jersey", same(CHARCOAL), &[Trim::Hood(0.20), Trim::Zip, Trim::Muff], 0.2),
    made("denim jacket", Design { elastic: Elastic { hem: 0.93, cuff: 0.9, deep: 0.04, ..NONE }, ..top(SHIRT_NECK, sleeve(1.0, 0.10), 0.2, 0.22, hem(0.55, 0.0)) }, Fabric::DENIM, "denim", INDIGO, &[Trim::Collar(0.026, 0.058, 0.022), Trim::Buttons(0.080), Trim::ChestPocket(0.12, 0.17)], 0.4),
    made("leather jacket", Design { open: 0.10, elastic: NONE, ..top(Top::Neck { line: Line::Vee, wide: 0.084, front: 0.17, back: 0.012 }, sleeve(1.0, 0.09), 0.4, 0.18, hem(0.45, 0.0)) }, Fabric::LEATHER, "hide", same([0.016, 0.014, 0.013]), &[Trim::Lapels(0.075), Trim::Collar(0.024, 0.048, 0.010)], 0.7),
    made("suit jacket", Design { open: 0.014, ..top(Top::Neck { line: Line::Vee, wide: 0.082, front: 0.33, back: 0.010 }, sleeve(0.98, 0.07), 0.55, 0.20, hem(1.12, 0.06)) }, Fabric::SUITING, "wool twill", [NAVY, [0.024, 0.034, 0.070]], &[Trim::Lapels(0.082), Trim::Collar(0.026, 0.040, 0.004), Trim::SidePockets], 0.9),
    // trousers, shorts, skirts
    made("jeans", bottom(0.0, 0.8, 0.03, legs(3.0, 0.55, 0.06, 0.0)), Fabric::DENIM, "denim", INDIGO, &[Trim::Jeans], 0.2),
    made("ripped jeans", bottom(-0.01, 0.9, 0.01, legs(3.0, 0.85, 0.035, 0.0)), Fabric::DENIM, "ripped denim", [[0.115, 0.175, 0.29], [0.60, 0.60, 0.57]], &[Trim::Jeans], 0.4),
    made("cords", bottom(0.0, 0.6, 0.05, legs(3.0, 0.25, 0.10, 0.04)), Fabric::CORDUROY, "corduroy", [[0.22, 0.095, 0.030], [0.10, 0.045, 0.016]], &[Trim::Jeans], 0.3),
    made("dress pants", bottom(0.01, 0.6, 0.06, legs(3.05, 0.45, 0.10, 0.0)), Fabric::SUITING, "wool twill", [NAVY, [0.024, 0.034, 0.070]], &[Trim::Dress], 0.8),
    made("capris", bottom(0.02, 0.85, 0.03, legs(2.55, 0.75, 0.05, 0.0)), Fabric::TWILL, "canvas", same([0.52, 0.44, 0.31]), &[Trim::Dress], 0.4),
    made("sweatpants", Design { elastic: Elastic { waist: 0.86, hem: 0.62, deep: 0.05, ..NONE }, ..bottom(0.0, 0.2, 0.10, legs(2.98, 0.35, 0.14, 0.02)) }, Fabric::FLEECE, "jersey", same([0.24, 0.245, 0.25]), &[], 0.0),
    made("shorts", bottom(0.0, 0.5, 0.05, legs(1.75, 0.1, 0.13, 0.03)), Fabric::TWILL, "canvas", same([0.36, 0.28, 0.17]), &[Trim::Dress], 0.2),
    made("denim shorts", bottom(0.0, 0.85, 0.02, legs(1.32, 0.3, 0.07, 0.02)), Fabric::DENIM, "denim", INDIGO, &[Trim::Jeans], 0.4),
    made("board shorts", bottom(-0.02, 0.5, 0.05, legs(1.75, 0.1, 0.14, 0.04)), Fabric::POPLIN, "rayon", same([0.020, 0.16, 0.19]), &[], 0.2),
    made("mini skirt", bottom(0.02, 0.9, 0.02, hem(1.35, 0.10)), Fabric::DENIM, "denim", INDIGO, &[Trim::Jeans], 0.5),
    made("skater skirt", bottom(0.03, 0.9, 0.02, hem(1.55, 1.30)), Fabric::WOOL, "wool twill", [[0.17, 0.018, 0.022], [0.13, 0.014, 0.018]], &[], 0.5),
    made("long skirt", bottom(0.03, 0.8, 0.03, hem(2.85, 1.10)), Fabric::RAYON, "rayon", same([0.13, 0.055, 0.020]), &[], 0.5),
    // whole pieces
    made("slip dress", top(Top::Neck { line: Line::Vee, wide: 0.100, front: 0.185, back: 0.17 }, Arms::Strap(0.010), 0.75, 0.05, hem(2.45, 0.42)), Fabric::SATIN, "silk satin", same([0.012, 0.10, 0.075]), &[], 0.9),
    made("sun dress", top(Top::Neck { line: Line::Square, wide: 0.105, front: 0.140, back: 0.11 }, Arms::Strap(0.030), 0.85, 0.03, hem(1.65, 1.10)), Fabric::LINEN, "linen", same([0.62, 0.34, 0.055]), &[], 0.5),
    made("assuit dress", top(Top::Neck { line: Line::Round, wide: 0.105, front: 0.150, back: 0.16 }, Arms::Strap(0.020), 0.85, 0.02, hem(1.42, 0.10)), Fabric::ASSUIT, "assuit club", same(BLACK), &[], 1.0),
    made("sweater dress", Design { elastic: Elastic { cuff: 0.8, deep: 0.05, ..NONE }, ..top(round(0.088, 0.060), sleeve(1.0, 0.04), 0.75, 0.05, hem(1.60, 0.0)) }, Fabric::KNIT, "wool knit", same([0.18, 0.055, 0.050]), &[Trim::Neckband(0.050)], 0.6),
    Garment { print: Print::Aloha([[0.60, 0.50, 0.36], [0.55, 0.10, 0.085], [0.15, 0.24, 0.12]]), ..made("romper", Design { elastic: Elastic { waist: 0.80, ..NONE }, ..top(Top::Neck { line: Line::Vee, wide: 0.105, front: 0.165, back: 0.10 }, Arms::Strap(0.026), 0.6, 0.08, legs(1.36, 0.1, 0.12, 0.10)) }, Fabric::RAYON, "rayon", same([0.60, 0.50, 0.36]), &[], 0.5) },
    made("overalls", top(Top::Bib { wide: 0.125, high: 0.215, back: 0.13 }, Arms::Strap(0.0), 0.35, 0.10, legs(3.0, 0.2, 0.12, 0.03)), Fabric::DENIM, "denim", INDIGO, &[Trim::Braces(0.034), Trim::ChestPocket(0.15, 0.17), Trim::Jeans], 0.3),
];

/// A garment by name.
#[must_use]
pub fn garment(name: &str) -> Option<&'static Garment> {
    CLOSET.iter().find(|g| g.name == name)
}

/// Things that go together, inner first.
pub const OUTFITS: [(&str, &[&str]); 18] = [
    ("everyday", &["jeans", "t-shirt"]),
    ("hawaii", &["shorts", "hawaiian shirt"]),
    ("office", &["dress shirt", "dress pants"]),
    ("suit", &["dress pants", "dress shirt", "suit jacket"]),
    ("sofa", &["sweatpants", "sweatshirt"]),
    ("street", &["ripped jeans", "big hoodie"]),
    ("gym", &["sweatpants", "zip hoodie"]),
    ("winter", &["cords", "fisherman sweater"]),
    ("cabin", &["jeans", "nordic sweater"]),
    ("denim", &["cords", "t-shirt", "denim jacket"]),
    ("skater", &["skater skirt", "baby tee"]),
    ("summer", &["sun dress"]),
    ("evening", &["slip dress"]),
    ("club", &["assuit dress"]),
    ("garden", &["t-shirt", "overalls"]),
    ("holiday", &["romper"]),
    ("sailor", &["capris", "sailor top"]),
    ("night out", &["mini skirt", "tube top"]),
];

impl Garment {
    /// Everything sewn on, laid on the garment as worn: number `which` of `d`.
    #[must_use]
    pub fn finish(&self, d: &Dressed, which: usize) -> Vec<Piece> {
        let w = &d.worn[which];
        let at = &d.cloth.at[w.point..w.point + w.sewn.at.len()];
        let lay = Lay::new(at, &w.sewn);
        let m = d.measures();
        let top_of = w.sewn.flat.iter().zip(&w.sewn.back).filter(|(_, b)| !**b).flat_map(|(q, _)| q).filter(|p| p.x.abs() < 0.015);
        let (low, high) = top_of.fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)));
        let mut out = Vec::new();
        let rect = |c: Vec2, w: f32, h: f32| [c + Vec2::new(-w, -h), c + Vec2::new(w, -h), c + Vec2::new(w, h), c + Vec2::new(-w, h)];
        // a pocket with a pointed foot, its top at `y`
        let pocket = |x: f32, y: f32, w: f32| vec![Vec2::new(x - w * 0.5, y), Vec2::new(x - w * 0.47, y - w * 0.95), Vec2::new(x, y - w * 1.18), Vec2::new(x + w * 0.47, y - w * 0.95), Vec2::new(x + w * 0.5, y)];
        let thick = self.fabric.thick;
        for t in self.trims {
            match *t {
                Trim::Neckband(h) => out.extend(lay.neckband(h, thick.max(0.0014))),
                Trim::Collar(stand, fall, point) => out.extend(lay.collar(stand, fall, point)),
                Trim::Hood(size) => out.extend(lay.hood(size)),
                Trim::Zip => out.extend(lay.zip(high - 0.004, low + 0.004)),
                Trim::Buttons(gap) => {
                    out.extend(lay.patch(&rect(Vec2::new(0.0, (low + high) * 0.5), 0.016, (high - low) * 0.5 - 0.002), false, thick * 1.3, 0.0, 0.006, Stuff::Cloth));
                    let mut y = high - 0.014;
                    while y > low + 0.05 {
                        out.extend(lay.button(Vec2::new(0.0, y), false, 0.0057, thick * 1.3 + 0.0006, if self.cloth == "denim" { Stuff::Metal } else { Stuff::Button }));
                        y -= gap;
                    }
                }
                Trim::ChestPocket(size, up) => {
                    let middle = matches!(self.design.top, Top::Bib { .. });
                    let x = if middle { 0.0 } else { 0.092 };
                    out.extend(lay.patch(&pocket(x, m.waist + up, size), false, thick, 0.0, 0.007, Stuff::Cloth));
                    if self.cloth == "denim" && !middle {
                        out.extend(lay.patch(&pocket(-x, m.waist + up, size), false, thick, 0.0, 0.007, Stuff::Cloth));
                    }
                }
                Trim::Muff => {
                    let y = low + 0.060;
                    out.extend(lay.patch(&[Vec2::new(-0.175, y), Vec2::new(0.175, y), Vec2::new(0.175, y + 0.075), Vec2::new(0.105, y + 0.205), Vec2::new(-0.105, y + 0.205), Vec2::new(-0.175, y + 0.075)], false, thick, 0.006, 0.010, Stuff::Cloth));
                }
                Trim::SidePockets => {
                    for x in [-0.125f32, 0.125] {
                        out.extend(lay.patch(&rect(Vec2::new(x, m.waist - 0.085), 0.072, 0.026), false, thick, 0.0, 0.007, Stuff::Cloth));
                    }
                    for y in [m.waist + 0.005, m.waist - 0.095] {
                        out.extend(lay.button(Vec2::new(self.design.open * 0.5 + 0.018, y), false, 0.0095, thick * 0.4, Stuff::Button));
                    }
                }
                Trim::Lapels(wide) => {
                    let gap = self.design.open * 0.5;
                    let Top::Neck { wide: neck, .. } = self.design.top else { continue };
                    let top = w.sewn.flat.iter().flatten().filter(|p| (p.x.abs() - neck).abs() < 0.02).map(|p| p.y).fold(f32::MIN, f32::max);
                    let Top::Neck { front, .. } = self.design.top else { continue };
                    let dip = top - front;
                    let edge = |t: f32| Vec2::new(gap.max(neck * t + 0.10 * neck * t * (1.0 - t) * 4.0) + 0.001, dip + front * t - 0.03 * front * t * (1.0 - t) * 4.0);
                    for side in [-1.0f32, 1.0] {
                        let mut p: Vec<Vec2> = (0..=10).map(|k| edge(0.80 * k as f32 / 10.0)).collect();
                        let up = p[10];
                        // the notch, the tip, and a belly down to the button
                        p.push(up + Vec2::new(wide * 0.48, -0.022));
                        p.push(up + Vec2::new(wide * 1.00, -0.014));
                        p.push(up + Vec2::new(wide * 0.92, -0.050));
                        for k in 1..9 {
                            let t = k as f32 / 9.0;
                            p.push((up + Vec2::new(wide * 0.92, -0.050)).lerp(edge(0.0), t) + Vec2::new(wide * 0.26 * (t * (1.0 - t) * 4.0), 0.0));
                        }
                        let p: Vec<Vec2> = p.into_iter().map(|q| Vec2::new(q.x * side, q.y)).collect();
                        out.extend(lay.patch(&p, false, thick * 1.5, 0.003, 0.006, Stuff::Cloth));
                    }
                }
                Trim::Jeans => {
                    let hip = m.joints[2].y;
                    if !matches!(self.design.top, Top::Bib { .. }) {
                        out.extend(lay.button(Vec2::new(0.0, high - 0.017), false, 0.0085, thick * 0.5, Stuff::Metal));
                    }
                    for x in [-0.085f32, 0.085] {
                        out.extend(lay.patch(&pocket(x, hip + 0.055, 0.135), true, thick, 0.0, 0.007, Stuff::Cloth));
                        for (x, back) in [(x * 1.05, false), (x * 1.3, true)] {
                            if matches!(self.design.top, Top::Waist { .. }) {
                                let y = w.sewn.flat.iter().flatten().map(|p| p.y).fold(f32::MIN, f32::max);
                                out.extend(lay.patch(&rect(Vec2::new(x, y - 0.024), 0.0055, 0.024), back, thick * 1.4, 0.002, 0.004, Stuff::Cloth));
                            }
                        }
                    }
                }
                Trim::Dress => out.extend(lay.button(Vec2::new(0.0, high - 0.016), false, 0.0075, thick * 0.4, Stuff::Button)),
                Trim::Belt(_) => {}
                Trim::Braces(wide) => {
                    let Top::Bib { wide: bib, high: up, back } = self.design.top else { continue };
                    let skin = d.skin();
                    let faces = &d.body_tris();
                    let n = normals(skin, faces);
                    for side in [-1.0f32, 1.0] {
                        let a = lay.spot(Vec2::new(side * (bib - wide * 0.7), m.waist + up - 0.022), false);
                        let b = lay.spot(Vec2::new(-side * bib * 0.20, m.waist + back - 0.015), true);
                        let (Some((a, an)), Some((b, bn))) = (a, b) else { continue };
                        let over = Vec3::new(side * 0.092, m.joints[0].y + 0.055, m.joints[0].z);
                        out.push(strap(skin, &n, a + an * 0.003, &[over], b + bn * 0.003, wide, 0.0045));
                        out.extend(lay.button(Vec2::new(side * (bib - wide * 0.7), m.waist + up - 0.026), false, 0.0095, 0.0055, Stuff::Metal));
                    }
                }
                Trim::Spaghetti(_) => {}
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_outfit_names_garments_that_exist() {
        for (name, all) in OUTFITS {
            for g in all {
                assert!(garment(g).is_some(), "{name}: {g}");
            }
        }
    }
}
