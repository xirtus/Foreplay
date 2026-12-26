//! The coat of a house cat: a mackerel tabby. Places on the head are on the
//! lion's face, onto which [`crate::mask`] carries them.

use crate::cat_coat::Cat;
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::bone;
use crate::strokes::{Stroke, Strokes};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

/// Traced from one silver tabby, in its own millimetres.
#[rustfmt::skip]
static STREAKS: [Stroke; 21] = [
    (1.7, &[[7.2, -48.7, 67.2], [7.1, -42.4, 64.1], [8.1, -36.5, 60.0], [10.1, -33.1, 57.0]]),
    (1.1, &[[3.8, -50.6, 68.0], [3.3, -42.1, 64.2], [2.6, -35.4, 59.4], [1.0, -31.1, 56.3]]),
    (2.0, &[[1.3, -44.8, 65.9], [0.1, -38.8, 61.9], [0.5, -32.5, 57.3]]),
    (1.6, &[[5.5, -31.4, 56.5], [9.9, -30.8, 55.2], [12.3, -28.1, 51.6], [14.4, -25.9, 46.7], [14.3, -23.4, 42.2]]),
    (1.1, &[[3.6, -29.9, 55.6], [3.3, -25.4, 53.1], [4.5, -21.3, 50.3], [5.7, -18.3, 46.5]]),
    (0.8, &[[1.1, -32.2, 57.0], [1.8, -27.4, 54.1], [1.0, -22.3, 51.6]]),
    (2.2, &[[16.4, -31.3, 52.1], [21.0, -31.2, 49.3], [26.6, -30.6, 45.5]]),
    (1.3, &[[17.7, -28.7, 48.4], [19.9, -26.4, 44.5]]),
    (0.9, &[[15.5, -29.6, 50.9], [16.9, -26.8, 46.4]]),
    (1.2, &[[15.7, -49.5, 65.8], [12.7, -45.5, 64.9], [9.4, -42.9, 64.1]]),
    (1.9, &[[30.3, -30.0, 35.2], [35.8, -33.3, 30.7], [40.7, -38.0, 25.4], [41.7, -49.9, 14.9]]),
    (1.3, &[[37.8, -37.5, 35.2], [42.3, -43.8, 30.9]]),
    (1.8, &[[33.0, -30.5, 29.3], [32.3, -29.1, 25.0], [26.8, -25.4, 21.5], [20.4, -21.6, 20.1], [15.4, -15.2, 20.4]]),
    (1.8, &[[24.4, -24.8, 25.6], [19.6, -21.5, 23.4], [14.6, -16.2, 26.6], [12.0, -13.4, 31.8]]),
    (1.6, &[[13.6, -12.5, 23.3], [16.9, -15.9, 16.7], [19.9, -17.4, 12.3]]),
    (2.0, &[[37.3, -38.1, 12.6], [33.0, -30.8, 14.9], [27.9, -26.2, 16.4]]),
    (1.3, &[[35.8, -43.9, 3.8], [33.0, -41.6, -0.4]]),
    (0.8, &[[14.3, -7.9, 13.9], [17.4, -11.2, 12.3], [20.2, -16.7, 10.8]]),
    (0.9, &[[11.7, -4.6, 10.6], [16.2, -7.2, 10.1], [20.3, -17.9, 3.8]]),
    (0.6, &[[10.7, -4.3, 6.5], [14.1, -5.9, 5.6], [16.9, -18.1, -1.5]]),
    (0.8, &[[9.9, -7.0, 25.1], [8.5, -5.4, 20.7], [4.8, -2.4, 18.2]]),
];

/// The white between them, of the same cat.
#[rustfmt::skip]
static PALE: [Stroke; 12] = [
    (1.6, &[[7.4, -28.7, 54.5], [8.8, -24.3, 50.6], [9.8, -21.2, 45.7], [10.0, -17.8, 40.4]]),
    (1.6, &[[7.1, -29.0, 54.8], [8.9, -24.0, 50.3], [10.3, -21.4, 45.0]]),
    (1.3, &[[10.8, -18.9, 40.3], [10.0, -13.5, 36.6], [10.1, -10.0, 32.0], [9.5, -7.2, 28.0]]),
    (1.3, &[[9.7, -17.2, 40.4], [8.4, -12.0, 36.9], [8.6, -8.4, 32.2]]),
    (1.3, &[[26.7, -29.4, 43.7], [22.3, -26.7, 43.4], [17.2, -24.6, 42.6], [12.7, -21.8, 41.0]]),
    (1.2, &[[27.9, -28.4, 34.8], [25.8, -26.7, 31.1], [22.8, -24.9, 29.2]]),
    (1.1, &[[22.4, -24.0, 26.4], [17.9, -20.9, 26.0], [14.6, -15.9, 26.2]]),
    (0.8, &[[6.5, -47.8, 66.9], [5.9, -40.1, 62.8], [5.5, -34.4, 58.7], [3.5, -27.4, 54.1]]),
    (0.7, &[[2.2, -45.2, 66.1], [3.1, -39.1, 62.1], [2.3, -33.1, 57.7]]),
    (0.8, &[[16.8, -30.7, 51.3], [18.4, -28.4, 47.8], [19.0, -26.1, 44.4]]),
    (1.6, &[[38.6, -34.9, 22.1], [36.1, -32.4, 19.5], [32.7, -29.7, 17.5]]),
    (1.3, &[[35.4, -39.0, 8.2], [31.8, -32.5, 9.6], [26.5, -26.4, 10.5]]),
];

static WHITES: Strokes = Strokes::new(&PALE, vec3(0.0, -30.0, 20.0));
static STROKES: Strokes = Strokes::new(&STREAKS, vec3(0.0, -30.0, 20.0));

/// What is drawn on the coat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Marks {
    Mackerel,
    Plain,
    /// Red patches in the dark coat.
    Patches,
    /// Dark only at the face, the ears, the feet and the tail.
    Points,
}

/// The coat of one house cat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fur {
    /// The hair between the stripes, pale at the root and banded.
    pub ground: Vec3,
    /// The stripes.
    pub dark: Vec3,
    /// The pads, the chin and what is pale round the eyes.
    pub white: Vec3,
    pub leather: Vec3,
    pub marks: Marks,
    /// How much of it is white: 0 none, 1 nearly all.
    pub bare: f32,
    /// Length of the hair against that of the shorthair.
    pub long: f32,
}

pub(crate) const BROWN: Fur = Fur {
    ground: vec3(0.330, 0.268, 0.195),
    dark: vec3(0.022, 0.017, 0.013),
    white: vec3(0.690, 0.620, 0.520),
    leather: vec3(0.260, 0.110, 0.080),
    marks: Marks::Mackerel,
    bare: 0.0,
    long: 1.0,
};

pub(crate) const SILVER: Fur = Fur {
    ground: vec3(0.360, 0.350, 0.340),
    dark: vec3(0.016, 0.015, 0.016),
    white: vec3(0.780, 0.755, 0.715),
    leather: vec3(0.190, 0.085, 0.072),
    ..BROWN
};

pub(crate) const RED: Fur = Fur {
    ground: vec3(0.560, 0.300, 0.125),
    dark: vec3(0.340, 0.125, 0.034),
    white: vec3(0.760, 0.680, 0.570),
    leather: vec3(0.440, 0.205, 0.160),
    ..BROWN
};

pub(crate) const CREAM: Fur = Fur {
    ground: vec3(0.640, 0.490, 0.330),
    dark: vec3(0.500, 0.320, 0.175),
    ..RED
};

pub(crate) const BLACK: Fur = Fur {
    ground: vec3(0.021, 0.018, 0.017),
    dark: vec3(0.021, 0.018, 0.017),
    white: vec3(0.780, 0.750, 0.710),
    leather: vec3(0.030, 0.022, 0.020),
    ..BROWN
};

pub(crate) const BLUE: Fur = Fur {
    ground: vec3(0.125, 0.132, 0.150),
    dark: vec3(0.105, 0.112, 0.130),
    white: vec3(0.720, 0.710, 0.700),
    leather: vec3(0.075, 0.066, 0.070),
    ..BROWN
};

pub(crate) const SEAL: Fur = Fur {
    ground: vec3(0.640, 0.530, 0.400),
    dark: vec3(0.036, 0.022, 0.016),
    white: vec3(0.700, 0.610, 0.490),
    leather: vec3(0.040, 0.026, 0.022),
    ..BROWN
};

impl Fur {
    /// Whether what is pale round the eyes and at the mouth shows.
    fn pale(&self) -> f32 {
        if self.marks == Marks::Mackerel { 1.0 } else { 0.0 }
    }

    /// Red patches with torn edges, at `q` in heights of the shoulder.
    fn patch(&self, c: &mut Vec3, q: Vec3, w: f32, seed: u64) {
        if self.marks == Marks::Patches {
            let red = noise(q * 7.0 + 3.0, seed + 31) + 0.5 * noise(q * 15.0, seed + 32) + 0.10 * w;
            blend(c, RED.ground * (0.85 + 0.3 * w), smooth(0.02, 0.10, red) * 0.96);
        }
    }

    /// White from below: feet first, then the belly and the chest.
    fn snow(&self, c: &mut Vec3, p: &Place, seed: u64) {
        if self.bare > 0.0 {
            let edge = 0.10 * noise(p.q * 6.0, seed + 41) + 0.05 * noise(p.q * 17.0, seed + 42) + 0.008 * p.w;
            let front = 0.50 * smooth(0.16, 0.36, p.q.z) * smooth(0.13, 0.02, p.q.x.abs());
            let high = 0.06 + 0.72 * self.bare + front * smooth(0.06, 0.20, self.bare);
            // Of the tail only the tip, or all of it on one that is nearly white.
            if crate::cats::in_tail(p.on) {
                let tip = smooth(-0.80, -0.86, p.q.z + 0.5 * edge) * smooth(0.10, 0.20, self.bare);
                blend(c, self.white, tip.max(smooth(0.80, 0.95, self.bare)) * 0.98);
                return;
            }
            blend(c, self.white, smooth(0.012, -0.012, p.q.y - high - edge) * 0.98);
        }
    }
}

impl Skin {
    /// The colour of the back of its ears.
    pub(crate) fn house_ear(&self) -> Vec3 {
        let fur = self.fur.unwrap_or(BROWN);
        match fur.marks {
            Marks::Mackerel => fur.ground * 0.62,
            Marks::Points => fur.dark,
            _ => fur.ground,
        }
    }

    pub(crate) fn house_head(&self, p: &Place, own: Vec3) -> Spot {
        let fur = self.fur.unwrap_or(BROWN);
        let Fur { ground, dark, white, leather, .. } = fur;
        let (pale, black) = (fur.pale(), crate::cat_coat::BLACK);
        let m = mask::as_lion(mask::HOUSE, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let nose = match self.lion_nose(p, m, leather, 0.30) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let some = noise(m / 14.0, self.seed + 2);
        let ragged = p.w * 2.0 + some * 3.0;
        // Every hair is banded.
        let grit = noise(own / 0.7, self.seed + 4);
        let tuft = self.tufts(m, 5.0, 17.0, 21);
        let mut c = ground * (1.0 + 0.4 * p.mottle + 0.80 * grit + 0.35 * tuft);
        // Salt and pepper from the brows to the ears and down the cheeks.
        let pepper = noise(vec3(own.x / 0.8, (own.y + own.z) / 1.7, own.z / 1.7), self.seed + 5) + 0.6 * grit;
        let where_banded = pale * smooth(30.0, 48.0, own.z).max(smooth(26.0, 34.0, own.x));
        blend(&mut c, dark * 1.6, where_banded * smooth(0.05, 0.42, pepper) * 0.72);
        blend(&mut c, ground.lerp(white, 0.75), where_banded * smooth(-0.05, -0.42, pepper) * 0.60);
        // Darker down the bridge and on the forehead.
        let bridge = smooth(34.0, 14.0, m.x + 1.5 * ragged) * smooth(52.0, 66.0, m.z);
        blend(&mut c, dark * 4.0, pale * bridge * (0.62 + 0.55 * grit + 0.30 * smooth(110.0, 70.0, m.z)));
        // Close, grey velvet over the leather.
        let velvet = smooth(26.0, 14.0, m.x + ragged) * smooth(48.0, 52.0, m.z) * smooth(84.0, 66.0, m.z);
        blend(&mut c, ground * 0.80, velvet * 0.7);

        // White under the eye, between the stripes and over the eye.
        blend(&mut c, white, crate::lion_coat::under_eye(own, mask::HOUSE, 0.44, 0.012 * ragged) * 0.92 * pale);

        // White pads, chin and throat.
        let pads = smooth(-90.0, -60.0, m.y) * smooth(50.0, 24.0, m.z + 0.30 * m.x + 2.2 * ragged) * smooth(76.0, 46.0, m.x + 2.2 * ragged);
        blend(&mut c, white, pale * pads * (0.92 - 0.4 * tuft.max(0.0)));
        let puff = near(vec3(own.x.abs(), own.y, own.z), &[[5.0, -3.5, 13.0], [11.0, -6.0, 11.0], [16.0, -10.0, 8.0]]);
        blend(&mut c, white, smooth(8.0, 5.0, puff + 0.8 * p.w) * 0.92 * pale);
        let chin = smooth(14.0, 0.0, m.x - 56.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, white, pale * chin.max(smooth(-14.0, -30.0, m.z + ragged) * smooth(-260.0, -200.0, m.y) * smooth(64.0, 46.0, m.x) * 0.6));

        let wobble = 0.2 * p.w + 0.35 * noise(own / 2.4, self.seed + 11) + 0.45 * grit;
        // Clean only on a silver one.
        let clean = if fur.ground.x - fur.ground.z < 0.05 { 1.0 } else { 0.45 };
        blend(&mut c, ground.lerp(white, clean), smooth(-0.6, 0.3, WHITES.inside(own, 1.3 * wobble)) * 0.92 * pale);
        let torn = (0.92 + 0.6 * tuft).clamp(0.45, 0.97);
        blend(&mut c, dark, smooth(-0.30, 0.15, STROKES.inside(own, wobble) - 0.20 * smooth(46.0, 56.0, own.z)) * torn * pale);
        fur.patch(&mut c, p.q, p.w, self.seed);
        if fur.marks == Marks::Points {
            // Darkest at the nose, running out round the eyes.
            let far = vec3(own.x, 0.6 * (own.y + 10.0), own.z - 18.0).length();
            blend(&mut c, dark, smooth(48.0, 26.0, far + 2.0 * p.w + 3.0 * some) * 0.95);
        }
        if fur.bare > 0.12 {
            // A blaze that opens over the mouth.
            let half = 2.0 + 14.0 * fur.bare + smooth(40.0, 8.0, own.z) * (10.0 + 40.0 * fur.bare) + 2.5 * some;
            let high = smooth(24.0 + 50.0 * fur.bare, 12.0 + 50.0 * fur.bare, own.z);
            let far = smooth(-52.0 - 30.0 * fur.bare, -36.0 - 30.0 * fur.bare, own.y + 4.0 * some).max(smooth(0.0, -10.0, own.z));
            blend(&mut c, white, smooth(1.5, -1.5, own.x - half * high + 1.2 * p.w) * high * far * 0.97);
        }
        c *= 1.0 - 0.40 * crate::lion_coat::chin_fold(m, 48.0);

        let mut hair = 1.7 + 12.0 * smooth(-110.0, -260.0, m.y) + chin * 2.0;
        hair *= 1.0 - 0.55 * smooth(46.0, 28.0, m.z) * smooth(44.0, 58.0, m.x) * smooth(-150.0, -120.0, m.y);
        let [lips, groove, under] = crate::lion_coat::mouth(Cat::House, m, p.w, nose, 33.0);
        let under = under * smooth(-4.0, -1.0, nose + 0.6 * p.w);
        blend(&mut c, black * 0.5, lips);
        blend(&mut c, black * 0.7, under * 0.85);
        blend(&mut c, black * 0.6, groove);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips).max(under).max(0.9 * groove);
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 0.36 * fur.long.powf(0.4),
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }

    pub(crate) fn house_at(&self, p: &Place) -> Spot {
        let fur = self.fur.unwrap_or(BROWN);
        let Fur { ground, dark, white, .. } = fur;
        let pale = fur.pale();
        let mut c = ground * (1.0 + 0.8 * p.mottle);
        // Its outer hair is 25 millimetres long in summer and 30 in winter, over
        // wool half as long (Ryder 1976); the shoulder stands 360 high here.
        // On the legs it shortens step by step: that is read off photographs.
        let mut hair = 0.076;
        let q = p.q;
        let y = q.y + p.w * 0.012;
        // A thin stripe every step of `x`, broken in places.
        let stripe = |x: f32, wide: f32, key: f32| {
            let off = (x - x.round()).abs();
            let own = noise(vec3(x.round() * 3.7, key, 0.5), self.seed + 9);
            let w = (wide * (1.0 + 0.7 * own)).max(0.0);
            smooth(w + 0.06, w - 0.06, off) * smooth(0.02, 0.08, w)
        };
        if crate::cats::in_tail(p.on) {
            let run = q.z + 0.9 * q.y;
            hair = 0.060 - 0.022 * smooth(-0.55, -0.80, run);
            blend(&mut c, dark, stripe(run / 0.082, 0.33, 0.0).max(smooth(-0.70, -0.76, run)) * 0.9 * pale);
        } else {
            let limb = p.on >= bone::LEGS;
            if limb {
                hair = 0.010 + 0.022 * smooth(0.08, 0.30, q.y) + 0.044 * smooth(0.36, 0.56, q.y);
                blend(&mut c, white * 0.8, smooth(0.2, 0.8, p.inside) * 0.5 * pale);
                let up = q.y / 0.064 + 0.9 * noise(q * vec3(9.0, 6.0, 9.0), self.seed + 6);
                blend(&mut c, dark, stripe(up, 0.29, q.x * 8.0) * smooth(0.60, 0.48, q.y) * smooth(0.07, 0.11, q.y) * (0.88 + 0.4 * noise(q * 11.0, self.seed + 16)).clamp(0.55, 0.96) * pale);
            } else {
                blend(&mut c, white * 0.75, smooth(0.450, 0.395, y) * 0.6 * pale);
            }
            // Upright on the flank, black along the spine.
            let wave = 0.030 * noise(vec3(q.z * 8.0, q.y * 7.0, 0.3), self.seed + 2) + 0.18 * (q.y - 0.55);
            // They are thin on the flank, broken into bars and grizzled, and broad
            // and black only from the thighs down.
            let wide = 0.17 + 0.17 * noise(vec3(q.z * 16.0, q.y * 15.0, q.x.abs() * 9.0), self.seed + 3);
            let grizzled = (0.92 + 0.5 * p.mottle + 0.25 * noise(q * 90.0, self.seed + 13)).clamp(0.60, 0.97);
            let thigh = smooth(-0.24, -0.36, q.z) * smooth(0.60, 0.42, q.y);
            // Each is broken by itself into bars and spots, but not on the thighs.
            let run = (q.z + wave) / 0.054;
            let torn = noise(vec3(run.round() * 5.3, q.y * 17.0, 1.7), self.seed + 14) + 0.10 * p.w;
            let kept = smooth(-0.44, -0.16, torn).max(thigh);
            blend(&mut c, dark, stripe(run, wide, q.y * 6.0) * kept * smooth(0.42, 0.50, q.y) * (grizzled + (0.88 - grizzled) * thigh) * pale);
            // The throat is pale.
            hair *= 1.0 - 0.25 * smooth(0.26, 0.38, q.z) * p.under.clamp(0.0, 1.0);
            blend(&mut c, white * 0.75, smooth(0.1, 0.7, p.under) * smooth(0.30, 0.50, q.z) * 0.55 * pale);
            // Broken collars across the chest and the throat.
            let front = smooth(0.0, 0.45, p.under) * smooth(0.12, 0.24, q.z) * smooth(0.80, 0.70, q.y);
            let sag = q.y + 0.35 * q.x.abs() + 0.020 * noise(q * 14.0, self.seed + 17);
            blend(&mut c, dark, stripe(sag / 0.075, 0.18, 2.0) * front * 0.7 * (0.72 + 0.6 * p.mottle).clamp(0.3, 0.88) * pale);
            let spine = smooth(0.020, 0.008, q.x.abs() + 0.004 * p.w) * smooth(0.60, 0.66, q.y);
            blend(&mut c, dark, spine * smooth(0.40, 0.20, q.z) * 0.7 * pale);
        }
        if fur.marks == Marks::Points {
            let feet = if p.on >= bone::LEGS { smooth(0.40, 0.14, q.y + 0.03 * p.w) } else { 0.0 };
            blend(&mut c, dark, if crate::cats::in_tail(p.on) { 0.95 } else { 0.92 * feet + 0.10 * p.top.max(0.0) });
        }
        fur.patch(&mut c, q, p.w, self.seed);
        fur.snow(&mut c, p, self.seed);
        // Long on the tail, the breeches, the belly and the throat first.
        let more = fur.long - 1.0;
        let shag = if crate::cats::in_tail(p.on) { 0.95 } else if p.on >= bone::LEGS { 0.9 * smooth(0.20, 0.42, q.y) } else if more > 0.0 { 0.22 + 0.55 * smooth(0.72, 0.50, q.y) + 0.35 * smooth(0.10, 0.26, q.z) } else { 0.8 };
        hair *= 1.0 + more * shag;
        Spot { colour: c, hair, rough: 0.64 }
    }
}
