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
static STREAKS: [Stroke; 36] = [
    (1.1, &[[2.9, -67.4, 92.7], [4.8, -55.8, 86.6]]),
    (0.9, &[[6.2, -78.3, 94.1], [6.5, -61.5, 89.9], [6.2, -49.1, 82.0]]),
    (1.1, &[[8.7, -46.2, 79.9], [3.7, -44.0, 78.7]]),
    (1.3, &[[4.5, -46.0, 80.0], [5.0, -37.3, 74.6], [5.4, -29.7, 69.5]]),
    (0.9, &[[2.9, -47.0, 80.7], [1.5, -34.4, 72.8], [1.2, -28.5, 69.0]]),
    (0.9, &[[14.6, -49.3, 80.8], [10.0, -46.1, 79.6]]),
    (0.9, &[[18.1, -64.4, 89.2], [9.6, -68.0, 92.3]]),
    (0.9, &[[6.4, -64.9, 91.5], [4.9, -56.5, 87.0]]),
    (1.1, &[[25.6, -47.8, 73.8], [21.2, -47.1, 76.1]]),
    (1.3, &[[30.9, -48.0, 69.8], [24.5, -43.6, 70.8]]),
    (1.1, &[[25.8, -40.3, 66.9], [20.9, -36.9, 65.4], [17.0, -33.4, 62.7]]),
    (0.9, &[[12.5, -27.2, 60.6], [9.3, -17.6, 55.1]]),
    (2.5, &[[45.9, -71.0, 72.4], [35.8, -60.1, 75.1]]),
    (1.5, &[[40.2, -82.5, 82.0], [29.9, -62.0, 81.9]]),
    (1.7, &[[53.3, -68.4, 54.6], [43.0, -48.6, 58.6], [36.8, -42.0, 56.3]]),
    (1.9, &[[54.8, -63.3, 44.8], [49.7, -54.2, 50.1]]),
    (2.1, &[[47.8, -49.2, 46.9], [39.6, -40.5, 44.1]]),
    (0.9, &[[49.7, -47.8, 39.9], [44.3, -40.6, 37.0]]),
    (1.5, &[[55.6, -60.2, 30.9], [53.6, -71.0, 20.4]]),
    (0.9, &[[37.7, -35.5, 35.4], [29.5, -30.7, 34.0]]),
    (1.7, &[[38.2, -34.1, 30.2], [31.3, -31.0, 32.4]]),
    (1.1, &[[28.0, -28.4, 28.9], [24.7, -26.6, 30.8]]),
    (1.6, &[[48.6, -42.4, 29.1], [41.4, -36.2, 30.4], [33.3, -30.8, 26.1]]),
    (2.1, &[[49.7, -43.8, 27.0], [49.8, -49.6, 17.7], [47.7, -56.8, 7.5]]),
    (1.3, &[[31.6, -29.8, 22.5], [26.5, -27.1, 25.4], [21.0, -20.9, 29.3]]),
    (2.3, &[[16.3, -27.6, 47.4], [14.6, -12.6, 43.3], [11.8, -6.1, 40.3]]),
    (1.2, &[[14.8, -10.4, 40.0], [14.0, -4.9, 31.7], [12.2, -1.8, 23.8]]),
    (1.1, &[[30.8, -29.1, 17.4], [25.4, -23.0, 17.2], [20.6, -10.6, 19.0]]),
    (1.7, &[[30.2, -27.9, 12.9], [25.0, -11.7, 12.0], [16.9, -4.1, 15.5]]),
    (0.9, &[[39.1, -35.0, 19.6], [34.9, -32.0, 19.0]]),
    (1.1, &[[26.8, -11.7, 7.9], [20.6, -5.1, 8.5], [14.1, -0.8, 8.1]]),
    (1.3, &[[27.6, -21.2, 2.8], [22.5, -12.6, -1.0]]),
    (0.9, &[[18.0, -3.4, 6.8], [14.0, -1.1, 5.3]]),
    (2.3, &[[47.3, -57.1, 6.2], [44.8, -57.6, -1.0], [40.8, -54.3, -7.9]]),
    (2.6, &[[42.4, -54.9, -4.6], [35.5, -45.4, -11.1]]),
    (0.7, &[[11.3, -1.3, 28.0], [11.6, -1.4, 25.2]]),
];

static STROKES: Strokes = Strokes::new(&STREAKS, vec3(0.0, -36.0, 22.0));

impl Skin {
    pub(crate) fn bobcat_head(&self, p: &Place, own: Vec3) -> Spot {
        let m = mask::as_lion(mask::BOBCAT, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        // Its leather is broad and deep for so small a face.
        let broad = vec3(m.x / 1.12, m.y, 42.0 + (m.z - 42.0) / 1.42);
        let nose = match self.lion_nose(p, broad, vec3(0.205, 0.078, 0.044), 0.15) {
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
        let umber = vec3(0.058, 0.043, 0.032);
        let base = vec3(0.180, 0.143, 0.110).lerp(vec3(0.200, 0.176, 0.150), self.tint);
        let white = WHITE * 1.18;
        let mut c = base * (1.0 + 0.4 * p.mottle + 0.35 * grit + 0.45 * tuft);
        blend(&mut c, umber, smooth(-0.16, 0.26, tuft + 0.45 * clump) * 0.80);
        blend(&mut c, vec3(0.430, 0.360, 0.280), smooth(-0.12, -0.50, tuft + 0.3 * clump) * 0.60);
        // The ruff stands out behind the cheeks.
        let ruff = smooth(78.0, 108.0, m.x + 0.12 * (-150.0 - m.y).max(0.0) + ragged) * smooth(125.0, 85.0, m.z);
        let mut hair = 3.0 + 6.0 * smooth(-90.0, -240.0, m.y) + 2.5 * ruff;
        blend(&mut c, vec3(0.430, 0.355, 0.265), ruff * (0.45 - 0.9 * tuft - 0.5 * clump).clamp(0.05, 0.9));
        // Rows of black tufts from the brow to the crown, plain rusty brown
        // down the bridge.
        let brow = smooth(78.0, 48.0, m.x + ragged) * smooth(122.0, 146.0, m.z + ragged);
        let row = noise(vec3(m.x / 5.0, (m.z - 0.5 * m.y) / 30.0, 3.0), self.seed + 24);
        blend(&mut c, BLACK * 2.0, brow * smooth(-0.22, 0.06, row + 0.5 * tuft) * 0.50 * (0.55 + 0.45 * smooth(60.0, 30.0, m.x)));
        // Cream and black in turns over the cheeks.
        let cheek = smooth(52.0, 72.0, m.x + ragged) * smooth(118.0, 98.0, m.z + ragged) * smooth(-60.0, -90.0, m.y);
        blend(&mut c, white * 0.72, cheek * smooth(-0.02, -0.32, clump + 0.5 * tuft) * 0.80);
        blend(&mut c, BLACK * 2.2, cheek * smooth(0.08, 0.36, clump + 0.6 * tuft) * (0.55 - 0.35 * ruff));
        let bridge = smooth(40.0, 12.0, m.x + 2.0 * ragged) * smooth(-128.0, -96.0, m.y + 6.0 * some) * smooth(46.0, 60.0, m.z);
        blend(&mut c, vec3(0.165, 0.112, 0.074) * (1.0 + 0.6 * grit), bridge * 0.85);

        // White round the inner corner and over the eye, and under it.
        let over = near(m, &[[38.0, -104.0, 124.0], [44.0, -114.0, 144.0]]);
        blend(&mut c, white, smooth(9.0, 4.5, over + 0.6 * ragged) * 0.92);
        let under = near(m, &[[46.0, -110.0, 106.0], [60.0, -124.0, 109.0], [74.0, -138.0, 117.0]]);
        blend(&mut c, white, smooth(15.0, 9.0, under + 0.6 * ragged) * 0.94);
        blend(&mut c, white, crate::lion_coat::under_eye(own, mask::BOBCAT, 0.44, 0.012 * ragged) * 0.94);

        // White pads with black streaks, and the streaks of the face.
        let pads = smooth(-90.0, -60.0, m.y) * smooth(50.0, 24.0, m.z + 0.30 * m.x + 2.2 * ragged) * smooth(76.0, 42.0, m.x + 2.2 * ragged);
        blend(&mut c, white, pads * (0.92 - 0.6 * tuft.max(0.0)));
        let wobble = 0.5 * p.w + 0.9 * noise(own / 3.4, self.seed + 11) + 0.4 * grit;
        let torn = (0.90 + 0.9 * tuft).clamp(0.35, 0.97).max(0.72 * pads);
        blend(&mut c, BLACK * 1.8, smooth(-0.4, 0.5, STROKES.inside(own, wobble - 0.5 + 1.6 * pads)) * torn);
        let tear = near(vec3(m.x, 0.0, m.z), &[[44.0, 0.0, 114.0], [40.0, 0.0, 101.0], [40.0, 0.0, 86.0]]);
        blend(&mut c, BLACK * 1.6, smooth(8.0, 2.5, tear + 0.6 * ragged) * smooth(-135.0, -120.0, m.y) * smooth(78.0, 100.0, m.z) * 0.92);

        // White below, a dark lip line and the groove from the nose.
        let chin = smooth(14.0, 0.0, m.x - 56.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, white, chin.max(smooth(-14.0, -30.0, m.z + ragged) * smooth(-260.0, -200.0, m.y) * smooth(64.0, 46.0, m.x) * 0.8));
        blend(&mut c, vec3(0.330, 0.270, 0.215), chin * smooth(18.0, 40.0, m.x + 2.0 * ragged) * (0.55 + 0.6 * tuft).clamp(0.1, 0.8));
        blend(&mut c, BLACK * 2.0, crate::lion_coat::chin_dust(crate::cat_coat::Cat::Bobcat, m, p.w) * 0.9);
        c *= 1.0 - 0.45 * crate::lion_coat::chin_fold(m, 48.0);
        hair += chin * 5.0 * smooth(-22.0, -48.0, m.z);
        // Short beside the pads, or the black ends of it cross like scribble.
        hair *= 1.0 - 0.55 * smooth(46.0, 28.0, m.z) * smooth(44.0, 58.0, m.x) * smooth(-150.0, -120.0, m.y);
        let [lips, groove, under] = crate::lion_coat::mouth(crate::cat_coat::Cat::Bobcat, m, p.w, nose, 33.0);
        blend(&mut c, BLACK * 0.4, lips);
        blend(&mut c, BLACK * 0.5, under);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips).max(under);
        blend(&mut c, BLACK * 0.5, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 0.62,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}
