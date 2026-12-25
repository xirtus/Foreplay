// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The looks people wear, and who wears them.

use super::{Base, Cheeks, Eyes, Hairs, Lips, Makeup, Paint};
use bevy_math::Vec3;

/// Who a style is usually on. Anybody can be given any of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Who {
    Women,
    Men,
}

/// A look with a name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Style {
    pub name: &'static str,
    /// What it is, for a tool.
    pub about: &'static str,
    pub who: Who,
    base: Base,
    cheeks: Cheeks,
    eyes: Eyes,
    hairs: Hairs,
    lips: Lips,
    mark: f32,
    /// How far lips and blush are picked to match the skin: 1 a nude shade.
    nude: f32,
}

/// Linear colour from the three bytes of a colour picker.
const fn c(hex: u32) -> [f32; 3] {
    const fn one(b: u32) -> f32 {
        let x = b as f32 / 255.0;
        x * x * (0.8 + 0.2 * x)
    }
    [one(hex >> 16 & 255), one(hex >> 8 & 255), one(hex & 255)]
}

const fn p(hex: u32, amount: f32) -> Paint {
    Paint::new(c(hex), amount)
}

const BLACK: Vec3 = Vec3::new(0.006, 0.005, 0.005);
const BROWN: Vec3 = Vec3::new(0.030, 0.014, 0.008);
const NO: Paint = Paint::new([0.0; 3], 0.0);

const BASE: Base = Base { cover: 0.0, lighter: 0.0, matte: 0.0, conceal: 0.0, contour: 0.0, highlight: 0.0, bronze: 0.0 };
const EYES: Eyes = Eyes {
    lid: NO, crease: NO, outer: NO, under: NO, light: 0.0, up: 0.0, shimmer: 0.0, glitter: 0.0,
    liner: NO, thick: 0.0, wing: 0.0, wing_up: 0.55, smudge: 0.0, lower: 0.0, fold_line: 0.0,
};
const HAIRS: Hairs = Hairs {
    mascara: 0.0, lash_colour: BLACK, false_lashes: 0.0, brow: 0.0, brow_thicker: 0.0, brow_arch: 0.0, brow_colour: None,
};
const LIPS: Lips = Lips { paint: NO, liner: NO, gloss: 0.0, blur: 0.0, over: 0.0 };
const STYLE: Style = Style {
    name: "", about: "", who: Who::Women, base: BASE, eyes: EYES, hairs: HAIRS, lips: LIPS, mark: 0.0, nude: 0.0,
    cheeks: Cheeks { paint: NO, high: 0.0 },
};

const fn cheeks(hex: u32, amount: f32, high: f32) -> Cheeks {
    Cheeks { paint: p(hex, amount), high }
}

/// Every style, women's first, from least to most.
pub static STYLES: [Style; 20] = [
    Style {
        name: "Barely there",
        about: "Concealer, a little brown mascara, balm. Most people would say she wears none.",
        base: Base { cover: 0.22, conceal: 0.7, matte: -0.15, ..BASE },
        cheeks: cheeks(0xD98A80, 0.16, 0.2),
        hairs: Hairs { mascara: 0.45, lash_colour: BROWN, brow: 0.15, ..HAIRS },
        lips: Lips { paint: p(0xBF6E68, 0.30), gloss: 0.35, ..LIPS },
        nude: 0.8,
        ..STYLE
    },
    Style {
        name: "Everyday",
        about: "Ten minutes before work: light base, blush, mascara, a rose lip.",
        base: Base { cover: 0.45, conceal: 0.7, matte: 0.2, ..BASE },
        cheeks: cheeks(0xC9645F, 0.26, 0.45),
        eyes: Eyes { lid: p(0xC79C86, 0.25), crease: p(0x9A6E5A, 0.25), liner: p(0x3A2519, 0.75), thick: 0.55, smudge: 0.25, up: 0.1, ..EYES },
        hairs: Hairs { mascara: 0.9, brow: 0.3, ..HAIRS },
        lips: Lips { paint: p(0xB05C5C, 0.60), gloss: 0.1, ..LIPS },
        nude: 0.6,
        ..STYLE
    },
    Style {
        name: "Office",
        about: "Matte and even, taupe lids, a thin neat line, muted rose lips. Meant to last and not to be noticed.",
        base: Base { cover: 0.68, conceal: 0.8, matte: 0.65, contour: 0.18, ..BASE },
        cheeks: cheeks(0xBE7068, 0.27, 0.6),
        eyes: Eyes {
            lid: p(0xB08E7C, 0.45), crease: p(0x7E5E4E, 0.42), outer: p(0x5F443A, 0.32), light: 0.3, up: 0.2,
            liner: p(0x1E1512, 0.9), thick: 0.7, wing: 2.4, wing_up: 0.45, ..EYES
        },
        hairs: Hairs { mascara: 1.0, brow: 0.5, ..HAIRS },
        lips: Lips { paint: p(0xA2524F, 0.80), liner: p(0x8E4643, 0.4), gloss: -0.25, ..LIPS },
        nude: 0.45,
        ..STYLE
    },
    Style {
        name: "Dewy",
        about: "Glass skin: sheer wet-looking base, peach high on the cheek, lip tint only in the middle.",
        base: Base { cover: 0.52, lighter: 0.10, conceal: 0.8, matte: -0.95, highlight: 0.55, ..BASE },
        cheeks: cheeks(0xE88B78, 0.34, 0.15),
        eyes: Eyes {
            lid: p(0xE0AE98, 0.38), under: p(0xD79A88, 0.25), light: 0.65, shimmer: 0.45, up: 0.05,
            liner: p(0x3B241B, 0.8), thick: 0.5, wing: 2.8, wing_up: 0.2, smudge: 0.1, ..EYES
        },
        hairs: Hairs { mascara: 0.75, brow: 0.35, brow_arch: -0.10, brow_thicker: 0.08, ..HAIRS },
        lips: Lips { paint: p(0xC8323C, 0.85), gloss: 0.75, blur: 0.85, ..LIPS },
        nude: 0.15,
        ..STYLE
    },
    Style {
        name: "Sun kissed",
        about: "Bronzer over bare skin, cream blush across the nose, gloss. For the beach and the garden.",
        base: Base { cover: 0.18, conceal: 0.4, matte: -0.4, bronze: 0.60, highlight: 0.5, ..BASE },
        cheeks: cheeks(0xD0674E, 0.32, 0.3),
        eyes: Eyes { lid: p(0xC58A5A, 0.40), shimmer: 0.6, light: 0.3, up: 0.1, ..EYES },
        hairs: Hairs { mascara: 0.7, lash_colour: BROWN, brow: 0.2, ..HAIRS },
        lips: Lips { paint: p(0xC4705C, 0.45), gloss: 0.9, ..LIPS },
        nude: 0.6,
        ..STYLE
    },
    Style {
        name: "Classic red",
        about: "Clean skin, a thin black line, and red lips doing all the work.",
        base: Base { cover: 0.72, conceal: 0.9, matte: 0.35, contour: 0.12, ..BASE },
        cheeks: cheeks(0xCB7C74, 0.17, 0.6),
        eyes: Eyes {
            lid: p(0xD3B09C, 0.35), crease: p(0x9A7564, 0.22), light: 0.35, up: 0.1,
            liner: p(0x0D0B0B, 1.0), thick: 0.9, wing: 7.5, wing_up: 0.66, ..EYES
        },
        hairs: Hairs { mascara: 1.2, brow: 0.55, ..HAIRS },
        lips: Lips { paint: p(0x8E0B16, 0.93), liner: p(0x6E0912, 0.5), gloss: -0.1, over: 0.15, ..LIPS },
        nude: 0.0,
        ..STYLE
    },
    Style {
        name: "Soft glam",
        about: "The evening out: full cover, sculpted cheeks, bronze pearl lids, false lashes, lined nude lips.",
        base: Base { cover: 0.92, conceal: 1.0, matte: 0.35, contour: 0.55, highlight: 0.9, bronze: 0.12, ..BASE },
        cheeks: cheeks(0xC9705F, 0.32, 0.85),
        eyes: Eyes {
            lid: p(0xB87B4C, 0.72), crease: p(0x7A4630, 0.60), outer: p(0x3E2219, 0.62), under: p(0x7A4B36, 0.40), light: 0.8, up: 0.35, shimmer: 0.85,
            liner: p(0x0E0A09, 1.0), thick: 1.2, wing: 7.0, wing_up: 0.7, smudge: 0.06, ..EYES
        },
        hairs: Hairs { mascara: 1.3, false_lashes: 0.8, brow: 0.75, brow_thicker: 0.06, brow_arch: 0.05, ..HAIRS },
        lips: Lips { paint: p(0xA8645C, 0.88), liner: p(0x7E4234, 0.7), gloss: 0.45, over: 0.6, ..LIPS },
        nude: 0.7,
        ..STYLE
    },
    Style {
        name: "Smoky",
        about: "Charcoal smudged all round the eye, pale quiet lips.",
        base: Base { cover: 0.78, conceal: 1.0, matte: 0.35, contour: 0.35, highlight: 0.3, ..BASE },
        cheeks: cheeks(0xB56F63, 0.18, 0.9),
        eyes: Eyes {
            lid: p(0x2B2729, 0.88), crease: p(0x4A403F, 0.70), outer: p(0x1B1718, 0.80), under: p(0x2E2827, 0.68), light: 0.3, up: 0.42, shimmer: 0.22,
            liner: p(0x080707, 1.0), thick: 1.3, wing: 2.5, wing_up: 0.6, smudge: 0.55, lower: 0.9, ..EYES
        },
        hairs: Hairs { mascara: 1.5, false_lashes: 0.4, brow: 0.6, ..HAIRS },
        lips: Lips { paint: p(0xB57A6C, 0.75), gloss: 0.15, ..LIPS },
        nude: 0.75,
        ..STYLE
    },
    Style {
        name: "Pin-up",
        about: "Rockabilly: thick flicked liner, arched brows, scarlet lips, a beauty mark.",
        base: Base { cover: 0.88, lighter: 0.08, conceal: 1.0, matte: 0.6, contour: 0.1, ..BASE },
        cheeks: cheeks(0xD9707A, 0.32, 0.3),
        eyes: Eyes {
            lid: p(0xE2C3B0, 0.60), crease: p(0x9C6F5E, 0.38), light: 0.6, up: 0.15,
            liner: p(0x060505, 1.0), thick: 1.8, wing: 9.0, wing_up: 0.72, ..EYES
        },
        hairs: Hairs { mascara: 1.3, false_lashes: 0.55, brow: 0.85, brow_arch: 0.16, brow_thicker: -0.08, brow_colour: Some(BROWN), ..HAIRS },
        lips: Lips { paint: p(0x9C0D19, 0.95), liner: p(0x780915, 0.6), gloss: 0.15, over: 0.4, ..LIPS },
        mark: 1.0,
        ..STYLE
    },
    Style {
        name: "Sixties",
        about: "Pale lid, a line drawn in the fold, doll lashes above and below, hardly any lip.",
        base: Base { cover: 0.85, lighter: 0.10, conceal: 1.0, matte: 0.55, ..BASE },
        cheeks: cheeks(0xE09A8E, 0.18, 0.1),
        eyes: Eyes {
            lid: p(0xDDE3EA, 0.80), light: 0.6, up: 0.0,
            liner: p(0x070606, 1.0), thick: 1.9, wing: 7.0, wing_up: 0.42, lower: 0.55, fold_line: 0.95, ..EYES
        },
        hairs: Hairs { mascara: 1.9, false_lashes: 1.0, brow: 0.4, brow_thicker: -0.12, ..HAIRS },
        lips: Lips { paint: p(0xC98C80, 0.70), gloss: 0.25, ..LIPS },
        nude: 0.4,
        ..STYLE
    },
    Style {
        name: "Disco",
        about: "Electric blue to violet up to the brow, blush to the temples, fuchsia gloss.",
        base: Base { cover: 0.82, conceal: 0.9, matte: 0.1, highlight: 0.7, ..BASE },
        cheeks: cheeks(0xB0345E, 0.34, 1.0),
        eyes: Eyes {
            lid: p(0x1F4FB8, 0.78), crease: p(0x7A35A8, 0.55), outer: p(0x4A1F86, 0.55), under: p(0x2A86A8, 0.40), light: 0.6, up: 0.62, shimmer: 0.8, glitter: 0.25,
            liner: p(0x0A0A18, 0.95), thick: 1.0, wing: 3.0, wing_up: 0.6, ..EYES
        },
        hairs: Hairs { mascara: 1.5, brow: 0.45, ..HAIRS },
        lips: Lips { paint: p(0xB00C60, 0.88), liner: p(0xA20C5C, 0.5), gloss: 0.9, ..LIPS },
        ..STYLE
    },
    Style {
        name: "Goth",
        about: "Skin a shade too pale, black from lash to fold, thin high brows, lips like dried cherries.",
        base: Base { cover: 0.95, lighter: 0.42, conceal: 1.0, matte: 0.85, contour: 0.45, ..BASE },
        eyes: Eyes {
            lid: p(0x0F0B0E, 0.93), crease: p(0x4B1226, 0.72), outer: p(0x0D090B, 0.92), under: p(0x3A0E1C, 0.70), up: 0.38,
            liner: p(0x040303, 1.0), thick: 2.0, wing: 11.0, wing_up: 0.62, lower: 1.0, smudge: 0.05, ..EYES
        },
        hairs: Hairs { mascara: 1.7, brow: 1.0, brow_thicker: -0.38, brow_arch: 0.16, brow_colour: Some(BLACK), ..HAIRS },
        lips: Lips { paint: p(0x2C0610, 0.97), liner: p(0x0C0305, 0.8), gloss: -0.7, ..LIPS },
        ..STYLE
    },
    Style {
        name: "Grunge",
        about: "Yesterday's kohl, no base, a berry stain bitten into the lips.",
        base: Base { conceal: 0.15, ..BASE },
        eyes: Eyes {
            lid: p(0x4A3630, 0.52), under: p(0x3A2A26, 0.55), crease: p(0x6A4A3E, 0.35), up: 0.12,
            liner: p(0x100C0B, 0.92), thick: 1.2, wing: 0.0, smudge: 0.85, lower: 1.0, ..EYES
        },
        hairs: Hairs { mascara: 1.0, ..HAIRS },
        lips: Lips { paint: p(0x5E1D24, 0.72), gloss: -0.5, blur: 0.35, ..LIPS },
        nude: 0.1,
        ..STYLE
    },
    Style {
        name: "Kohl",
        about: "The eye ringed in kohl and drawn long, bare skin, deep brick lips.",
        base: Base { cover: 0.42, conceal: 0.8, matte: 0.1, ..BASE },
        cheeks: cheeks(0xA9543F, 0.18, 0.6),
        eyes: Eyes {
            lid: p(0x8A5A3C, 0.35), crease: p(0x6E4430, 0.35), up: 0.15,
            liner: p(0x050404, 1.0), thick: 1.6, wing: 8.0, wing_up: 0.36, smudge: 0.12, lower: 1.0, ..EYES
        },
        hairs: Hairs { mascara: 1.2, brow: 0.6, ..HAIRS },
        lips: Lips { paint: p(0x8A2A26, 0.82), liner: p(0x5E1B18, 0.4), gloss: -0.1, ..LIPS },
        nude: 0.15,
        ..STYLE
    },
    Style {
        name: "Bride",
        about: "Built to be photographed and cried on: luminous base, rose-gold lids, soft pink lips.",
        base: Base { cover: 0.88, conceal: 1.0, matte: 0.1, contour: 0.28, highlight: 0.8, ..BASE },
        cheeks: cheeks(0xDB8080, 0.32, 0.5),
        eyes: Eyes {
            lid: p(0xD79C8C, 0.62), crease: p(0x9A6658, 0.42), outer: p(0x6E4740, 0.40), under: p(0xA9786C, 0.22), light: 0.9, up: 0.25, shimmer: 0.7,
            liner: p(0x1C1210, 0.95), thick: 0.95, wing: 4.0, wing_up: 0.55, ..EYES
        },
        hairs: Hairs { mascara: 1.2, false_lashes: 0.55, brow: 0.55, ..HAIRS },
        lips: Lips { paint: p(0xC26A70, 0.85), liner: p(0xA04F55, 0.5), gloss: 0.3, over: 0.2, ..LIPS },
        nude: 0.35,
        ..STYLE
    },
    Style {
        name: "Same as always",
        about: "What she learned at twenty and never changed: face powder, a touch of blue, rouge, coral lipstick.",
        base: Base { cover: 0.55, lighter: 0.06, matte: 0.85, ..BASE },
        cheeks: cheeks(0xD0656A, 0.40, 0.1),
        eyes: Eyes { lid: p(0x6E93B8, 0.62), up: 0.28, ..EYES },
        hairs: Hairs { mascara: 0.6, brow: 0.8, brow_thicker: -0.22, brow_arch: 0.08, brow_colour: Some(Vec3::new(0.09, 0.055, 0.038)), ..HAIRS },
        lips: Lips { paint: p(0xCF4A40, 0.90), gloss: 0.05, ..LIPS },
        ..STYLE
    },
    Style {
        name: "Glitter",
        about: "For a stage front or a festival field: neon pink lids under loose glitter, wet lips.",
        base: Base { cover: 0.6, conceal: 0.7, matte: -0.3, highlight: 1.0, ..BASE },
        cheeks: cheeks(0xD8507E, 0.32, 0.9),
        eyes: Eyes {
            lid: p(0xF0389A, 0.80), crease: p(0xFF7A3C, 0.60), outer: p(0xC0189A, 0.55), light: 0.9, up: 0.5, shimmer: 0.9, glitter: 1.0,
            liner: p(0x19D8C8, 0.95), thick: 1.2, wing: 9.5, wing_up: 0.68, ..EYES
        },
        hairs: Hairs { mascara: 1.3, false_lashes: 0.4, brow: 0.3, ..HAIRS },
        lips: Lips { paint: p(0xE0668E, 0.60), gloss: 1.0, ..LIPS },
        ..STYLE
    },
    Style {
        name: "Tidied",
        about: "A man's concealer and a little powder. He would rather you did not notice.",
        who: Who::Men,
        base: Base { cover: 0.30, conceal: 0.7, matte: 0.45, ..BASE },
        hairs: Hairs { brow: 0.12, ..HAIRS },
        nude: 1.0,
        ..STYLE
    },
    Style {
        name: "Rock kohl",
        about: "Black pencil rubbed into the lashes, and nothing else.",
        who: Who::Men,
        eyes: Eyes { under: p(0x2E2422, 0.45), lid: p(0x3A2E2B, 0.35), liner: p(0x080606, 0.95), thick: 1.1, smudge: 0.65, lower: 1.0, up: 0.05, ..EYES },
        hairs: Hairs { mascara: 0.4, ..HAIRS },
        ..STYLE
    },
    Style {
        name: "Stage",
        about: "Read from the last row: warm full base, hard contour, drawn brows, lined eyes.",
        who: Who::Men,
        base: Base { cover: 0.88, conceal: 1.0, matte: 0.6, contour: 0.7, bronze: 0.25, ..BASE },
        cheeks: cheeks(0xB8604C, 0.22, 0.9),
        eyes: Eyes { crease: p(0x6A4433, 0.45), light: 0.4, up: 0.2, liner: p(0x15100E, 0.95), thick: 0.9, wing: 1.0, wing_up: 0.4, lower: 0.5, smudge: 0.15, ..EYES },
        hairs: Hairs { mascara: 0.8, brow: 0.8, ..HAIRS },
        lips: Lips { paint: p(0xA85E54, 0.5), ..LIPS },
        nude: 0.7,
        ..STYLE
    },
];

impl Style {
    /// The style with this name.
    #[must_use]
    pub fn named(name: &str) -> Option<&'static Self> {
        STYLES.iter().find(|s| s.name.eq_ignore_ascii_case(name))
    }

    /// The style in the shades somebody with this much melanin (0 .. 1) buys:
    /// blush and nude lips go by the skin, a red stays red.
    #[must_use]
    pub fn on(&'static self, melanin: f32) -> Makeup {
        // How dark this skin is against the fair skin the shades are given for.
        let depth = 1.0 - 0.78 * melanin.clamp(0.0, 1.0).powf(0.8) + 0.12;
        let suit = |q: Paint, by: f32| {
            let k = depth.min(1.0).powf(by);
            // Deeper shades keep their colour rather than going grey.
            Paint { colour: q.colour * Vec3::new(k.powf(0.7), k * k.powf(0.15), k * k.powf(0.1)), ..q }
        };
        let mut cheeks = self.cheeks;
        cheeks.paint = suit(cheeks.paint, 0.55);
        let mut lips = self.lips;
        lips.paint = suit(lips.paint, 0.15 + 1.5 * self.nude);
        lips.liner = suit(lips.liner, 0.15 + 1.7 * self.nude);
        let mut eyes = self.eyes;
        eyes.crease = suit(eyes.crease, 0.45);
        // Pale skin tolerates a thicker powder than deep skin, where it shows as grey.
        let mut base = self.base;
        base.lighter *= 1.0 - 0.45 * melanin.clamp(0.0, 1.0);
        Makeup { style: Some(self), base, cheeks, eyes, hairs: self.hairs, lips, mark: self.mark, ..Makeup::default() }
    }
}
