//! The head of a mountain lion. Places are on the lion's face, onto which
//! [`crate::mask`] carries them, and hair lengths in its own millimetres.

use crate::cat_coat::{BLACK, WHITE};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::bone;
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

impl Skin {
    pub(crate) fn puma_head(&self, p: &Place, own: Vec3) -> Spot {
        let m = mask::as_lion(mask::PUMA, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let nose = match self.lion_nose(p, m, vec3(0.250, 0.098, 0.070), 0.15) {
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
        let tawny = vec3(0.332, 0.276, 0.224).lerp(vec3(0.316, 0.272, 0.230), self.tint);
        let white = WHITE * 1.18;
        // Grizzled: grey and umber tufts among the tawny ones.
        let tuft = self.tufts(m, 3.2, 11.0, 21);
        let clump = self.tufts(m, 9.0, 26.0, 22);
        let mut c = tawny * (1.0 + 0.4 * p.mottle + 0.30 * tuft);
        blend(&mut c, vec3(0.300, 0.265, 0.235), smooth(-0.25, 0.55, clump + 0.4 * tuft) * 0.60);
        let ruff = smooth(82.0, 106.0, m.x + ragged) * smooth(150.0, 105.0, m.z);
        let mut hair = 3.2 + 6.0 * smooth(-90.0, -240.0, m.y) + 14.0 * ruff;

        // Browner over the crown, greyer down the bridge.
        blend(&mut c, vec3(0.260, 0.165, 0.095), smooth(180.0, 235.0, m.z + 2.0 * ragged) * 0.55);
        let bridge = smooth(46.0, 30.0, m.x + ragged) * smooth(-150.0, -110.0, m.y) * smooth(44.0, 60.0, m.z);
        blend(&mut c, vec3(0.270, 0.200, 0.140) * (1.0 + 0.3 * fine), bridge * (0.50 + 0.25 * some + 0.35 * tuft).clamp(0.1, 0.9));
        // One dark line up the forehead, and a short one over each eye.
        let line = smooth(8.0, 2.5, m.x + 0.8 * ragged.abs() + 5.0 * noise(vec3(4.0, 1.0, m.z / 13.0), self.seed + 23).max(0.0)) * smooth(150.0, 172.0, m.z + 2.0 * ragged);
        blend(&mut c, BLACK * 2.6, line * (0.55 + 0.5 * some).clamp(0.2, 0.85));
        let short = near(vec3(m.x, 0.0, m.z), &[[37.0, 0.0, 150.0], [33.0, 0.0, 180.0]]);
        blend(&mut c, vec3(0.110, 0.075, 0.050), smooth(13.0, 3.0, short + 1.4 * ragged) * smooth(-190.0, -165.0, m.y) * (0.62 + 0.5 * tuft).clamp(0.2, 0.9));

        // The ridges of the forehead are pale, frosted in tufts.
        let ridge = near(m, &[[16.0, -138.0, 190.0], [22.0, -156.0, 204.0], [30.0, -170.0, 210.0]]);
        blend(&mut c, vec3(0.520, 0.440, 0.360), smooth(20.0, 5.0, ridge + 1.6 * ragged) * (0.55 + 0.8 * tuft + 0.4 * clump).clamp(0.0, 0.85));
        // The dark crease between the ridges, in two broken strokes.
        let wave = 1.6 * noise(vec3(3.0, m.y / 16.0, m.z / 16.0), self.seed + 8);
        let crease = near(vec3((m.x + wave).abs(), m.y, m.z), &[[0.0, -104.0, 167.0], [0.0, -140.0, 193.0]])
            .min(near(vec3((m.x - wave).abs(), m.y, m.z), &[[0.0, -172.0, 212.0], [0.0, -196.0, 224.0]]) - 1.0);
        blend(&mut c, vec3(0.060, 0.044, 0.034), smooth(5.0, 0.8, crease + 0.9 * ragged) * (0.62 + 0.5 * tuft).clamp(0.1, 0.85));
        // A short dark stroke at the inner end of each brow.
        let stroke = near(m, &[[43.0, -128.0, 168.0], [38.0, -140.0, 182.0]]);
        blend(&mut c, vec3(0.085, 0.062, 0.045), smooth(6.5, 1.5, stroke + 1.1 * ragged) * (0.55 + 0.5 * tuft).clamp(0.0, 0.8));
        // Pale over the eyes and white under them.
        let over = near(m, &[[46.0, -120.0, 152.0], [62.0, -132.0, 160.0], [84.0, -150.0, 154.0]]);
        blend(&mut c, white * 0.92, smooth(24.0, 6.0, over + 1.3 * ragged) * (0.42 + 0.45 * tuft).clamp(0.1, 0.80));
        let under = near(m, &[[45.0, -108.0, 108.0], [60.0, -124.0, 110.0], [76.0, -140.0, 119.0], [92.0, -156.0, 132.0]]);
        blend(&mut c, white, smooth(12.0, 4.0, under + 0.9 * ragged) * 0.75);
        let tear = near(vec3(m.x, 0.0, m.z), &[[44.0, 0.0, 114.0], [42.0, 0.0, 103.0], [43.0, 0.0, 92.0]]);
        blend(&mut c, BLACK * 1.8, smooth(6.0, 1.5, tear + 0.6 * ragged) * smooth(-135.0, -120.0, m.y) * smooth(84.0, 104.0, m.z) * 0.85);
        // Cream down the cheeks.
        let cheek = smooth(62.0, 92.0, m.x + 1.5 * ragged) * smooth(112.0, 70.0, m.z);
        blend(&mut c, vec3(0.620, 0.480, 0.350), cheek * (0.72 + 0.3 * tuft));

        // White pads, with the black patch round them where the whiskers end.
        let pads = smooth(-84.0, -58.0, m.y) * smooth(62.0, 30.0, m.z + 0.34 * m.x + 2.6 * ragged) * smooth(72.0, 42.0, m.x + 2.2 * ragged);
        blend(&mut c, white, pads * (0.90 - 0.5 * tuft.max(0.0)));
        let patch = near(m, &[[38.0, -18.0, 52.0], [60.0, -32.0, 40.0], [74.0, -44.0, 18.0], [74.0, -58.0, -6.0]]);
        blend(&mut c, BLACK * 2.6, smooth(16.0, 5.0, patch + 1.3 * ragged) * (0.80 + 0.25 * fine).clamp(0.4, 0.95));
        let row = (m.z - 17.0) / 9.0;
        let step = (m.x - 0.55 * m.y) / 13.0 + 0.5 * row.round();
        let dot = ((row - row.round()) * 1.25).hypot(0.75 * (step - step.round()));
        blend(&mut c, BLACK * 2.6, smooth(0.24, 0.10, dot) * pads * smooth(30.0, 40.0, m.x) * smooth(2.4, 1.7, row.abs()) * 0.45);

        // White below, a dark lip line and the groove from the nose.
        let chin = smooth(14.0, 0.0, m.x - 46.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, white, chin.max(smooth(-14.0, -30.0, m.z + ragged) * smooth(-260.0, -200.0, m.y) * smooth(52.0, 30.0, m.x) * 0.7));
        hair += chin * 5.0 * smooth(-22.0, -48.0, m.z);
        let [lips, groove, under] = crate::lion_coat::mouth(crate::cat_coat::Cat::Puma, m, p.w, nose, 52.0);
        blend(&mut c, BLACK, lips);
        blend(&mut c, BLACK * 1.4, under);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips).max(under);
        blend(&mut c, BLACK, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 1.0,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}
