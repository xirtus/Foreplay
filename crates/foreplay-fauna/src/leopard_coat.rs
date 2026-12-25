//! The head of a leopard, painted where photographs have it. Places are on the
//! lion's face, onto which [`crate::mask`] carries them; the spots keep the
//! size they have on the leopard.

use crate::cat_coat::{BLACK, WHITE, cell};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::bone;
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

impl Skin {
    pub(crate) fn leopard_head(&self, p: &Place, own: Vec3) -> Spot {
        let m = mask::as_lion(mask::LEOPARD, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let nose = match self.lion_nose(p, m, vec3(0.150, 0.088, 0.070), 0.85) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let fine = noise(own / 3.4, self.seed + 1);
        let some = noise(own / 10.0, self.seed + 2);
        let ragged = p.w * 1.6 + some * 2.0;
        let buff = vec3(0.570, 0.375, 0.195).lerp(vec3(0.480, 0.330, 0.180), self.tint);
        let pale = vec3(0.640, 0.540, 0.400);
        let mut c = buff * (1.0 + 0.4 * p.mottle + 0.10 * fine);
        let mut hair = 3.0 + 6.0 * smooth(-90.0, -260.0, m.y);

        // Paler down the cheeks and at the temples.
        let cheek = smooth(52.0, 78.0, m.x + ragged) * smooth(120.0, 70.0, m.z);
        blend(&mut c, pale, cheek * 0.85);
        // A plain bridge, rusty between the eyes and grey brown over the nose.
        let bridge = smooth(42.0, 30.0, m.x + ragged) * smooth(-122.0, -100.0, m.y + 5.0 * some) * smooth(50.0, 62.0, m.z);
        let ash = smooth(-90.0, -55.0, m.y + 3.0 * some);
        let plain = vec3(0.370, 0.235, 0.125).lerp(vec3(0.215, 0.160, 0.112), ash);
        blend(&mut c, plain * (1.0 + 0.30 * fine), bridge * 0.85);

        // Pale over the eye.
        let brow = near(m, &[[52.0, -124.0, 158.0], [70.0, -138.0, 160.0]]);
        blend(&mut c, WHITE, smooth(13.0, 3.0, brow + 1.6 * ragged) * 0.62);

        // Spots: small and close on the forehead, larger down the cheeks, and
        // none on the bridge, the pads or round the eyes.
        let eyes = near(m, &[[46.0, -112.0, 122.0], [62.0, -132.0, 136.0], [84.0, -156.0, 140.0]]);
        let pad = near(m, &[[30.0, 4.0, 8.0], [60.0, -20.0, 10.0], [70.0, -50.0, 0.0]]);
        let free = smooth(20.0, 25.0, eyes) * smooth(24.0, 31.0, pad) * (1.0 - smooth(0.2, 0.7, bridge)) * smooth(10.0, 16.0, brow);
        let size = 7.0 + 2.6 * smooth(150.0, 60.0, m.z) + 5.0 * smooth(-190.0, -300.0, m.y);
        // Drawn out along the lines that run back from the nose.
        let bent = own + 3.0 * vec3(noise(own / 9.0, self.seed + 21), noise(own / 9.0, self.seed + 22), noise(own / 9.0, self.seed + 23));
        let long = vec3(bent.x, bent.y * 0.72, bent.z);
        let (d, _, mark) = cell(long, size, self.seed + 3);
        let spot = smooth(0.46, 0.40, d + 0.16 * (mark - 0.5) + 0.06 * p.w);
        blend(&mut c, BLACK * 1.3, spot * free * 0.96);

        // The upright stroke at the inner end of the brow.
        let stroke = near(m, &[[43.0, -122.0, 150.0], [45.0, -130.0, 172.0], [41.0, -138.0, 184.0]]);
        blend(&mut c, BLACK * 1.3, smooth(4.6, 1.8, stroke + 1.3 * ragged) * 0.92);
        // White under the eye, and a thin black line under that.
        let under = near(m, &[[47.0, -110.0, 109.0], [61.0, -124.0, 112.5], [76.0, -140.0, 121.0], [90.0, -156.0, 132.0]]);
        blend(&mut c, WHITE, smooth(12.0, 7.0, under + 0.5 * ragged) * 0.92);
        let line = near(m, &[[53.0, -112.0, 98.0], [70.0, -128.0, 104.0], [86.0, -146.0, 116.0]]);
        blend(&mut c, BLACK * 1.6, smooth(3.4, 1.2, line + 0.7 * ragged) * smooth(-0.35, 0.05, some + 0.4 * fine) * 0.85);
        // The dark line from the corner of the eye down beside the nose.
        let tear = near(vec3(m.x, 0.0, m.z), &[[42.0, 0.0, 116.0], [37.5, 0.0, 100.0], [38.5, 0.0, 84.0], [42.0, 0.0, 66.0]]);
        blend(&mut c, BLACK * 1.6, smooth(5.5 + 6.0 * smooth(80.0, 110.0, m.z), 2.5, tear + 0.7 * ragged) * smooth(58.0, 80.0, m.z) * smooth(-135.0, -120.0, m.y) * 0.94);

        // White pads with rows of black strokes that rise to the cheek.
        let pads = smooth(-80.0, -55.0, m.y) * smooth(50.0, 34.0, m.z);
        blend(&mut c, WHITE * 1.05, pads * smooth(44.0, 26.0, m.z + 0.30 * m.x + ragged) * 0.92);
        let row = (m.z - 13.0 - 0.28 * (m.x - 40.0)) / 10.5 + 0.10 * some;
        let step = (m.x - 0.55 * m.y) / 13.0 + 0.5 * row.round();
        let dash = ((row - row.round()) * 1.15).hypot(0.40 * (step - step.round()));
        let rows = smooth(20.0, 27.0, m.x) * smooth(92.0, 78.0, m.x - 0.25 * m.y) * smooth(2.4, 1.7, row.abs());
        blend(&mut c, BLACK * 1.3, smooth(0.30, 0.20, dash + 0.05 * p.w) * rows * smooth(-86.0, -62.0, m.y) * 0.95);

        // White below, with black at the corner of the mouth.
        let chin = smooth(14.0, 0.0, m.x - 44.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, WHITE * 1.12, chin.max(smooth(-14.0, -30.0, m.z + ragged) * 0.8));
        let dust = smooth(24.0, 6.0, m.x) * smooth(-34.0, -12.0, m.z) * chin;
        blend(&mut c, BLACK * 2.0, dust * smooth(-0.1, 0.5, fine) * 0.60);
        let corner = near(m, &[[58.0, -52.0, -22.0], [64.0, -78.0, -27.0], [70.0, -100.0, -28.0]]);
        blend(&mut c, BLACK * 1.2, smooth(8.0, 2.0, corner + 1.5 * ragged) * 0.85);
        hair += chin * (2.0 + 7.0 * smooth(-20.0, -44.0, m.z));

        let lips = near(m, &[[0.0, 12.0, -5.0], [26.0, 9.0, -8.5], [46.0, -6.0, -15.0], [62.0, -40.0, -21.5], [59.0, -80.0, -28.0]]);
        let lips = smooth(2.8, 1.2, lips + 0.3 * p.w + 0.08 * (m.x - 48.0).max(0.0));
        blend(&mut c, BLACK, lips * 0.96);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips);
        blend(&mut c, BLACK * 1.8, smooth(-1.6, -0.2, nose) * 0.90);
        let groove = smooth(4.6, 2.2, m.x + 0.4 * p.w.abs() + 0.10 * (16.0 - m.z).max(0.0)) * smooth(-6.0, -3.0, m.z) * smooth(24.0, 18.0, m.z) * smooth(-10.0, 0.0, m.y);
        blend(&mut c, BLACK, groove * 0.96);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 0.95,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}
