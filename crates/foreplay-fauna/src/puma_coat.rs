//! The head of a mountain lion. Places are on the lion's face, onto which
//! [`crate::mask`] carries them, and hair lengths in its own millimetres.

use crate::cat_coat::{BLACK, WHITE};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::bone;
use crate::strokes::{Tone, tones};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

/// The creases of the forehead and the brow, the folds under the eye and
/// before the cheek, dark patches and pale ridges.
#[rustfmt::skip]
static TONES: [Tone; 34] = [
    (1.8, 0.90, &[[0.0, -133.2, 132.8], [0.0, -114.5, 125.9], [3.3, -108.7, 122.9]]),
    (3.4, 0.45, &[[3.3, -109.6, 123.4], [3.2, -100.3, 118.1]]),
    (1.6, 0.80, &[[0.0, -90.7, 113.0], [0.0, -78.6, 107.3], [0.0, -65.0, 101.2], [0.0, -54.1, 93.7]]),
    (3.1, 0.45, &[[24.5, -82.4, 103.4], [25.2, -76.2, 94.9], [25.0, -71.7, 86.2]]),
    (1.3, 0.92, &[[24.5, -73.8, 91.7], [24.5, -71.4, 86.9]]),
    (2.9, 0.42, &[[30.6, -90.3, 105.8], [40.9, -90.9, 98.8], [46.5, -91.2, 88.7], [50.8, -96.5, 81.3]]),
    (6.5, 0.36, &[[42.9, -125.7, 116.7], [52.5, -127.7, 107.7], [60.3, -134.6, 101.3]]),
    (1.2, 0.55, &[[49.6, -94.2, 68.6], [42.1, -86.0, 63.0], [36.6, -78.3, 57.6]]),
    (2.2, 0.42, &[[55.2, -99.8, 67.9], [57.0, -93.6, 53.9], [53.2, -85.5, 38.8], [42.9, -71.6, 25.6]]),
    (2.1, 0.36, &[[18.7, -59.9, 85.7], [13.7, -42.1, 79.3], [13.0, -27.7, 70.9]]),
    (2.9, 0.80, &[[22.2, -56.1, 71.5], [21.3, -36.2, 65.9]]),
    (1.6, 0.50, &[[21.4, -37.2, 66.1], [22.1, -27.5, 56.4], [24.4, -24.6, 44.5]]),
    (0.7, 0.80, &[[0.0, -14.5, 63.5], [6.9, -13.2, 61.8]]),
    (0.7, 0.65, &[[11.6, -8.9, 55.5], [15.1, -10.1, 53.1]]),
    (0.5, 0.55, &[[11.5, 2.1, 41.9], [0.0, 6.6, 39.5]]),
    (5.2, 0.80, &[[36.5, -51.1, 25.9], [37.4, -38.2, 17.7], [35.9, -24.1, 7.6]]),
    (3.4, -0.70, &[[7.9, -87.0, 111.2], [9.5, -77.0, 106.6], [11.1, -69.3, 101.9]]),
    (2.6, -0.55, &[[14.2, -83.0, 108.8], [15.4, -75.9, 104.5], [16.7, -70.3, 99.2]]),
    (2.1, -0.60, &[[8.6, -66.5, 101.1], [10.3, -59.8, 96.0], [12.2, -56.1, 91.5]]),
    (3.9, -0.18, &[[17.1, -119.5, 126.8], [12.4, -104.0, 119.6]]),
    (2.9, -0.75, &[[29.7, -86.1, 103.2], [38.6, -86.5, 96.9], [45.0, -89.2, 88.8]]),
    (1.8, -0.60, &[[30.6, -82.2, 98.5], [38.5, -83.4, 92.2], [43.4, -87.0, 86.3]]),
    (2.3, -0.75, &[[23.9, -69.3, 83.7], [19.0, -52.7, 78.8], [16.5, -35.9, 73.2], [15.4, -24.8, 66.8]]),
    (2.6, -0.90, &[[51.2, -97.0, 74.4], [42.3, -87.1, 67.3], [30.5, -71.8, 60.2], [24.7, -44.2, 60.2]]),
    (5.7, -0.45, &[[48.3, -83.5, 50.6], [41.6, -73.5, 39.3]]),
    (3.4, 0.42, &[[20.0, -8.3, 37.7], [13.1, 1.6, 39.4]]),
    (3.9, 0.36, &[[22.3, -30.2, 58.2], [24.8, -26.9, 44.9], [27.0, -24.9, 35.1]]),
    (1.0, 0.75, &[[3.2, 1.5, 0.3], [0.0, -0.3, -7.6]]),
    (1.3, 0.55, &[[41.0, -84.7, 77.8], [45.6, -90.4, 75.2], [49.5, -94.6, 71.0]]),
    (1.0, 0.60, &[[45.7, -85.6, 57.0], [39.0, -75.9, 51.8], [32.6, -65.7, 49.7]]),
    (1.6, 0.45, &[[29.7, -62.9, 53.7], [27.7, -46.5, 46.8], [27.0, -32.2, 40.4]]),
    (1.0, 0.55, &[[12.6, -77.1, 106.2], [14.8, -69.3, 100.0], [14.3, -61.6, 94.5]]),
    (1.2, 0.50, &[[20.5, -90.9, 110.9], [26.5, -90.2, 108.0], [31.4, -94.1, 107.7]]),
    (1.6, 0.45, &[[33.7, -77.6, 78.9], [38.8, -83.7, 69.0], [36.3, -80.8, 62.5]]),
];

impl Skin {
    pub(crate) fn puma_head(&self, p: &Place, own: Vec3) -> Spot {
        let m = mask::as_lion(mask::PUMA, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let nose = match self.lion_nose(p, m, vec3(0.215, 0.082, 0.054), 0.15) {
            // Black where it runs down to the lip.
            Ok(mut nose) if p.on == bone::HEAD => {
                blend(&mut nose.colour, BLACK, smooth(34.0, 26.0, m.z + p.w) * 0.92);
                return nose;
            }
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let fine = noise(m / 5.0, self.seed + 1);
        let some = noise(m / 14.0, self.seed + 2);
        let ragged = p.w * 2.0 + some * 3.0;
        let tawny = vec3(0.315, 0.238, 0.168).lerp(vec3(0.262, 0.222, 0.184), self.tint);
        let white = WHITE * 1.18;
        // Grizzled: grey and umber tufts among the tawny ones.
        let tuft = self.tufts(m, 3.2, 11.0, 21);
        let clump = self.tufts(m, 9.0, 26.0, 22);
        let mut c = tawny * (0.90 + 0.5 * p.mottle + 0.95 * tuft);
        blend(&mut c, vec3(0.350, 0.290, 0.235), smooth(-0.10, 0.65, clump + 0.4 * tuft) * 0.45);
        let ruff = smooth(82.0, 106.0, m.x + ragged) * smooth(150.0, 105.0, m.z) * smooth(-20.0, 45.0, m.z);
        let mut hair = 3.2 + 6.0 * smooth(-90.0, -240.0, m.y) + 14.0 * ruff;

        // Darker over the temples and the forehead, where grey hair stands
        // between brown, and in the hollow under the cheek.
        let above = smooth(128.0, 168.0, m.z + 0.25 * m.x + 2.0 * ragged);
        blend(&mut c, vec3(0.128, 0.094, 0.070) * (1.0 + 0.9 * tuft.max(0.0)), above * (0.62 - 0.55 * tuft + 0.35 * clump).clamp(0.10, 0.88));
        let hollow = smooth(30.0, -14.0, m.z - 0.30 * (m.x - 60.0) + 2.0 * ragged) * smooth(52.0, 74.0, m.x) * smooth(-70.0, -100.0, m.y);
        blend(&mut c, vec3(0.150, 0.105, 0.075), hollow * 0.60);
        // Grey round the eye, inside the shadow where the cheek's hair begins.
        let flat = vec3(m.x, 0.0, m.z);
        let front = smooth(-190.0, -165.0, m.y);
        let round = near(flat, &[[76.0, 0.0, 104.0], [68.0, 0.0, 74.0]]);
        blend(&mut c, vec3(0.270, 0.222, 0.190) * (1.0 + 0.8 * tuft), front * smooth(26.0, 10.0, round + 1.5 * ragged) * 0.60);
        let edge = near(flat, &[[99.0, 0.0, 138.0], [101.0, 0.0, 104.0], [91.0, 0.0, 72.0], [73.0, 0.0, 42.0]]);
        blend(&mut c, vec3(0.105, 0.072, 0.052), front * smooth(10.0, 1.0, edge + 1.2 * ragged) * (0.75 - 0.5 * tuft).clamp(0.2, 0.90));

        // Browner over the crown, greyer down the bridge.
        blend(&mut c, vec3(0.150, 0.092, 0.056), smooth(180.0, 212.0, m.z + 2.0 * ragged) * 0.85);
        let bridge = smooth(46.0, 30.0, m.x + ragged) * smooth(-150.0, -110.0, m.y) * smooth(44.0, 60.0, m.z);
        blend(&mut c, vec3(0.262, 0.182, 0.122) * (1.0 + 0.3 * fine), bridge * (0.50 + 0.25 * some + 0.35 * tuft).clamp(0.1, 0.9));
        // Pale over the eyes and white under them.
        let over = near(m, &[[46.0, -120.0, 152.0], [62.0, -132.0, 160.0], [84.0, -150.0, 154.0]]);
        blend(&mut c, white * 0.92, smooth(24.0, 6.0, over + 1.3 * ragged) * (0.24 + 0.45 * tuft).clamp(0.05, 0.60));
        let under = near(m, &[[45.0, -108.0, 108.0], [60.0, -124.0, 110.0], [76.0, -140.0, 119.0], [92.0, -156.0, 132.0]]);
        blend(&mut c, white, smooth(12.0, 4.0, under + 0.9 * ragged) * 0.75);
        let tear = near(vec3(m.x, 0.0, m.z), &[[44.0, 0.0, 114.0], [42.0, 0.0, 103.0], [43.0, 0.0, 92.0]]);
        blend(&mut c, BLACK * 1.8, smooth(6.0, 1.5, tear + 0.6 * ragged) * smooth(-135.0, -120.0, m.y) * smooth(84.0, 104.0, m.z) * 0.85);
        // A white place under the inner corner of the eye, and rust beside the
        // bridge below it.
        let rust = near(m, &[[46.0, -90.0, 82.0], [44.0, -66.0, 62.0], [46.0, -44.0, 48.0]]);
        blend(&mut c, vec3(0.265, 0.130, 0.062), smooth(17.0, 4.0, rust + 1.4 * ragged) * (0.62 + 0.4 * tuft).clamp(0.2, 0.85));
        let spot = near(m, &[[50.0, -106.0, 98.0], [58.0, -112.0, 86.0]]);
        blend(&mut c, white, smooth(20.0, 2.0, spot + 2.0 * ragged) * (0.55 + 0.5 * tuft).clamp(0.1, 0.80));
        // Cream down the cheeks.
        let cheek = smooth(62.0, 92.0, m.x + 1.5 * ragged) * smooth(112.0, 70.0, m.z);
        blend(&mut c, vec3(0.500, 0.390, 0.285), cheek * (0.55 + 0.5 * tuft).clamp(0.1, 0.9));

        // White pads, with the black patch round them where the whiskers end.
        let pads = smooth(-84.0, -58.0, m.y) * smooth(62.0, 30.0, m.z + 0.34 * m.x + 2.6 * ragged) * smooth(72.0, 42.0, m.x + 2.2 * ragged);
        blend(&mut c, white, pads * (0.90 - 0.5 * tuft.max(0.0)));
        // Grey above, white only where they hang over the mouth.
        blend(&mut c, vec3(0.300, 0.215, 0.145), pads * smooth(8.0, 26.0, m.z + 0.5 * m.x - 20.0 + 3.0 * ragged) * (0.62 + 0.5 * tuft).clamp(0.2, 0.9));
        let patch = near(vec3(own.x.abs(), 0.0, own.z), &[[33.0, 0.0, 35.0], [37.0, 0.0, 26.0], [38.0, 0.0, 12.0], [34.0, 0.0, 3.0]]);
        blend(&mut c, BLACK * 2.6, smooth(8.0, 2.0, patch + 0.7 * ragged) * smooth(-66.0, -52.0, own.y) * (0.80 + 0.25 * fine).clamp(0.4, 0.95));
        let row = (m.z - 17.0) / 9.0;
        let step = (m.x - 0.55 * m.y) / 13.0 + 0.5 * row.round();
        let dot = ((row - row.round()) * 1.25).hypot(0.75 * (step - step.round()));
        blend(&mut c, BLACK * 2.6, smooth(0.24, 0.10, dot) * pads * smooth(30.0, 40.0, m.x) * smooth(2.4, 1.7, row.abs()) * 0.45);

        // Everything that lies on it once, not quite the same on both sides.
        let side = p.q.x.signum() * smooth(3.0, 16.0, own.x);
        let slant = mask::before(mask::PUMA, own) + side * 1.4 * vec3(0.0, noise(own / 17.0, self.seed + 13), noise(own / 17.0, self.seed + 14));
        let [dark, light] = tones(&TONES, vec3(0.0, -96.0, 38.0), slant, 0.8 * p.w + 1.1 * noise(own / 3.0, self.seed + 12));
        blend(&mut c, vec3(0.610, 0.520, 0.430), 0.65 * light * (0.80 + 0.7 * tuft).clamp(0.2, 1.0));
        let ink = vec3(0.150, 0.100, 0.066).lerp(vec3(0.026, 0.020, 0.017), smooth(0.45, 0.85, dark));
        blend(&mut c, ink, 0.95 * dark * (0.95 + 0.5 * tuft).clamp(0.4, 1.0));

        // White below, a dark lip line and the groove from the nose.
        let chin = smooth(14.0, 0.0, m.x - 46.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, white * 0.88, chin.max(smooth(-14.0, -30.0, m.z + ragged) * smooth(-260.0, -200.0, m.y) * smooth(52.0, 30.0, m.x) * 0.7));
        blend(&mut c, vec3(0.400, 0.330, 0.300), chin * smooth(16.0, 36.0, m.x + 2.0 * ragged) * (0.55 + 0.6 * tuft).clamp(0.1, 0.8));
        blend(&mut c, BLACK * 2.5, crate::lion_coat::chin_dust(crate::cat_coat::Cat::Puma, m, p.w) * 0.8);
        c *= 1.0 - 0.16 * crate::lion_coat::chin_fold(m, 46.0);
        hair += chin * 5.0 * smooth(-22.0, -48.0, m.z);
        let [lips, groove, under] = crate::lion_coat::mouth(crate::cat_coat::Cat::Puma, m, p.w, nose, 52.0);
        // The line is lost in the hair to both sides, and the rim is thin.
        let lips = lips * (1.0 - 0.45 * smooth(6.0, 24.0, m.x + 3.0 * p.w));
        let under = under * smooth(-4.5, -1.5, nose + 0.6 * p.w);
        hair += 1.5 * smooth(20.0, 8.0, m.z) * smooth(-14.0, -4.0, m.z) * smooth(8.0, 18.0, m.x) * smooth(-60.0, -40.0, m.y);
        blend(&mut c, BLACK * 0.4, lips);
        blend(&mut c, BLACK * 0.5, under);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips).max(under);
        blend(&mut c, BLACK * 0.5, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 1.0,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}
