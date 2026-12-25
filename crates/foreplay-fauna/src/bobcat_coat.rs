//! The head of a bobcat. Places are on the lion's face, onto which
//! [`crate::mask`] carries them, and hair lengths in its own millimetres.

use crate::cat_coat::{BLACK, WHITE};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::bone;
use crate::strokes::{Stroke, Strokes};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

#[rustfmt::skip]
static STREAKS: [Stroke; 14] = [
    (0.8, &[[1.6, -29.2, 69.2], [2.2, -43.7, 79.4], [1.2, -59.8, 86.1]]),
    (0.8, &[[4.9, -27.7, 67.7], [5.4, -39.9, 76.5], [6.9, -54.6, 85.3]]),
    (0.8, &[[11.2, -28.5, 63.9], [12.1, -37.9, 73.4], [13.8, -49.8, 82.3]]),
    (1.2, &[[37.2, -40.2, 50.6], [43.6, -45.3, 50.8], [50.7, -55.5, 51.3]]),
    (1.4, &[[39.6, -38.1, 40.9], [46.7, -41.7, 39.5], [54.9, -45.2, 34.7]]),
    (1.4, &[[32.9, -31.7, 34.5], [42.9, -35.3, 32.3], [53.7, -39.3, 25.7]]),
    (1.2, &[[25.7, -25.9, 28.0], [35.5, -29.7, 25.9], [49.1, -36.4, 17.7]]),
    (1.4, &[[15.3, -4.7, 22.1], [14.4, -5.1, 30.3], [16.1, -10.8, 37.6]]),
    (2.2, &[[57.6, -47.7, 33.8], [60.6, -46.7, 25.1], [58.2, -56.0, 11.0]]),
    (2.2, &[[49.9, -42.1, 5.6], [52.5, -52.6, -5.0], [48.7, -56.7, -14.6]]),
    (1.5, &[[18.4, -6.6, 17.8], [26.1, -19.7, 15.9], [31.3, -26.4, 15.7]]),
    (1.7, &[[19.3, -5.1, 12.3], [28.0, -15.6, 10.1], [34.0, -27.5, 7.5]]),
    (1.0, &[[18.4, -4.1, 6.4], [26.4, -11.3, 4.0]]),
    (1.4, &[[14.0, -2.9, 0.8], [22.1, -8.2, 1.5], [26.2, -21.2, 0.5]]),
];

static STROKES: Strokes = Strokes::new(&STREAKS, vec3(0.0, -36.0, 22.0));

impl Skin {
    pub(crate) fn bobcat_head(&self, p: &Place, own: Vec3) -> Spot {
        let m = mask::as_lion(mask::BOBCAT, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let nose = match self.lion_nose(p, m, vec3(0.360, 0.165, 0.105), 0.15) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let some = noise(m / 14.0, self.seed + 2);
        let ragged = p.w * 2.0 + some * 3.0;
        // Every hair is banded, so the coat looks grizzled from close by, in
        // tufts that run with it.
        let grit = noise(own / 0.9, self.seed + 4);
        let tuft = self.tufts(m, 5.0, 17.0, 21);
        let clump = self.tufts(m, 12.0, 34.0, 22);
        let umber = vec3(0.110, 0.072, 0.042);
        let base = vec3(0.315, 0.250, 0.185).lerp(vec3(0.300, 0.262, 0.215), self.tint);
        let white = WHITE * 1.18;
        let mut c = base * (1.0 + 0.4 * p.mottle + 0.35 * grit + 0.45 * tuft);
        blend(&mut c, umber, smooth(-0.10, 0.34, tuft + 0.45 * clump) * 0.80);
        blend(&mut c, vec3(0.590, 0.480, 0.340), smooth(-0.12, -0.50, tuft + 0.3 * clump) * 0.60);
        // The ruff stands out behind the cheeks.
        let ruff = smooth(78.0, 108.0, m.x + 0.12 * (-150.0 - m.y).max(0.0) + ragged) * smooth(125.0, 85.0, m.z);
        let mut hair = 3.0 + 6.0 * smooth(-90.0, -240.0, m.y) + 5.5 * ruff;
        blend(&mut c, vec3(0.600, 0.480, 0.320), ruff * (0.62 - 0.9 * tuft - 0.5 * clump).clamp(0.05, 0.9));
        // Rows of black tufts from the brow to the crown, plain rusty brown
        // down the bridge.
        let brow = smooth(78.0, 48.0, m.x + ragged) * smooth(122.0, 146.0, m.z + ragged);
        let row = noise(vec3(m.x / 7.0, (m.z - 0.5 * m.y) / 34.0, 3.0), self.seed + 24);
        blend(&mut c, BLACK * 2.0, brow * smooth(-0.22, 0.06, row + 0.5 * tuft) * 0.94 * (0.55 + 0.45 * smooth(60.0, 30.0, m.x)));
        // Cream and black in turns over the cheeks.
        let cheek = smooth(52.0, 72.0, m.x + ragged) * smooth(118.0, 98.0, m.z + ragged) * smooth(-60.0, -90.0, m.y);
        blend(&mut c, white * 0.85, cheek * smooth(-0.02, -0.32, clump + 0.5 * tuft) * 0.80);
        blend(&mut c, BLACK * 2.2, cheek * smooth(0.08, 0.36, clump + 0.6 * tuft) * (0.80 - 0.5 * ruff));
        let bridge = smooth(40.0, 12.0, m.x + 2.0 * ragged) * smooth(-128.0, -96.0, m.y + 6.0 * some) * smooth(46.0, 60.0, m.z);
        blend(&mut c, vec3(0.330, 0.215, 0.115) * (1.0 + 0.4 * grit), bridge * 0.85);

        // White round the inner corner and over the eye, and under it.
        let over = near(m, &[[38.0, -104.0, 124.0], [44.0, -114.0, 144.0], [56.0, -128.0, 164.0], [70.0, -142.0, 178.0]]);
        blend(&mut c, white, smooth(9.0, 4.5, over + 0.6 * ragged) * 0.92);
        let under = near(m, &[[46.0, -110.0, 106.0], [60.0, -124.0, 109.0], [76.0, -140.0, 119.0], [92.0, -156.0, 133.0]]);
        blend(&mut c, white, smooth(15.0, 9.0, under + 0.6 * ragged) * 0.94);
        blend(&mut c, white, crate::lion_coat::under_eye(own, mask::BOBCAT, 0.44, 0.012 * ragged) * 0.94);

        // White pads with black streaks, and the streaks of the face.
        let pads = smooth(-90.0, -60.0, m.y) * smooth(50.0, 24.0, m.z + 0.30 * m.x + 2.2 * ragged) * smooth(76.0, 42.0, m.x + 2.2 * ragged);
        blend(&mut c, white, pads * (0.92 - 0.6 * tuft.max(0.0)));
        let wobble = 0.5 * p.w + 0.9 * noise(own / 3.4, self.seed + 11) + 0.4 * grit;
        let torn = (0.80 + 0.9 * tuft).clamp(0.15, 0.95).max(0.72 * pads);
        blend(&mut c, BLACK * 1.8, smooth(-0.4, 0.5, STROKES.inside(own, wobble - 0.5 + 1.6 * pads)) * torn);
        let tear = near(vec3(m.x, 0.0, m.z), &[[44.0, 0.0, 114.0], [40.0, 0.0, 101.0], [40.0, 0.0, 86.0]]);
        blend(&mut c, BLACK * 1.6, smooth(8.0, 2.5, tear + 0.6 * ragged) * smooth(-135.0, -120.0, m.y) * smooth(78.0, 100.0, m.z) * 0.92);

        // White below, a dark lip line and the groove from the nose.
        let chin = smooth(14.0, 0.0, m.x - 56.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, white, chin.max(smooth(-14.0, -30.0, m.z + ragged) * smooth(-260.0, -200.0, m.y) * smooth(84.0, 60.0, m.x) * 0.8));
        hair += chin * 5.0 * smooth(-22.0, -48.0, m.z);
        let hung = crate::lion_coat::droop(crate::cat_coat::Cat::Bobcat, m.x);
        // Black down to the floor of the slit as well.
        let line = [[0.0, 12.0, -5.0], [26.0, 9.0, -8.5], [46.0, -6.0, -15.0], [62.0, -40.0, -21.5], [59.0, -80.0, -28.0]];
        let at = m + Vec3::Z * hung;
        let deep = near(at + Vec3::Y * 6.0, &line).min(near(at + Vec3::Y * 11.0, &line) + 1.0);
        let lips = near(at, &line).min(deep + 9.0 * smooth(44.0, 50.0, m.x)) + 9.0 * smooth(33.0, 40.0, m.x);
        let lips = smooth(5.2, 3.0, lips + 0.5 * p.w + 0.08 * (m.x - 48.0).max(0.0));
        blend(&mut c, BLACK * 1.2, lips);
        hair *= 1.0 - 0.8 * smooth(0.55, 1.0, lips);
        blend(&mut c, BLACK * 1.8, smooth(-1.6, -0.2, nose) * 0.90);
        let groove = smooth(6.4, 4.2, m.x + 0.4 * p.w.abs() + 0.10 * (16.0 - m.z).max(0.0)) * smooth(-6.0, -3.0, m.z) * smooth(34.0, 28.0, m.z) * smooth(-22.0, -12.0, m.y);
        blend(&mut c, BLACK, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 0.62,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}
