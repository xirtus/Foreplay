//! The head of a tiger. Its stripes are strokes on the skin, in its own
//! millimetres; everything else is on the lion's face, as for the leopard.

use crate::cat_coat::{BLACK, WHITE};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::bone;
use crate::strokes::{Stroke, Strokes};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

#[rustfmt::skip]
static STRIPES: [Stroke; 55] = [
    // Forehead, round the eye, cheek and pads.
    (1.5, &[[44.5, -199.6, 209.0], [29.2, -197.6, 211.8], [5.0, -190.7, 211.9], [0.8, -189.3, 211.5]]),
    (2.4, &[[51.1, -189.5, 202.7], [40.3, -186.7, 205.5], [30.1, -184.0, 206.8], [13.1, -181.8, 207.9]]),
    (3.1, &[[54.9, -166.6, 185.4], [42.9, -166.5, 192.6], [30.3, -169.0, 198.7], [16.3, -169.3, 201.0], [2.3, -168.5, 201.0]]),
    (4.8, &[[8.2, -167.1, 200.1], [2.4, -165.5, 199.2], [1.1, -162.8, 197.4]]),
    (2.4, &[[0.5, -168.6, 201.1], [0.6, -153.5, 191.1], [0.7, -130.9, 176.5], [0.3, -103.6, 158.6]]),
    (3.3, &[[49.0, -151.3, 177.3], [41.8, -151.6, 181.8], [28.3, -150.5, 186.5], [10.2, -152.7, 190.5]]),
    (2.4, &[[49.5, -135.3, 161.5], [41.3, -137.2, 168.6], [31.9, -137.3, 174.6], [18.8, -134.1, 177.5], [7.1, -135.8, 179.5]]),
    (1.7, &[[3.9, -129.4, 175.6], [14.0, -121.1, 170.1], [24.7, -118.0, 161.6]]),
    (3.3, &[[24.0, -118.3, 162.6], [29.7, -116.0, 152.8], [30.6, -104.2, 139.1]]),
    (1.1, &[[2.0, -117.5, 167.9], [10.3, -104.1, 158.1], [17.6, -97.9, 150.5], [20.9, -92.3, 143.0]]),
    (0.9, &[[0.0, -108.6, 162.2], [7.1, -97.8, 153.8], [11.0, -91.0, 147.4]]),
    (4.4, &[[64.0, -183.5, 190.9], [74.1, -172.6, 172.4], [80.5, -156.2, 156.6], [86.1, -147.9, 140.3], [84.4, -144.2, 127.4]]),
    (3.3, &[[86.1, -145.7, 127.6], [85.9, -143.4, 117.6], [79.7, -137.1, 110.0]]),
    (4.1, &[[89.4, -143.5, 109.9], [79.7, -137.1, 110.0], [68.4, -128.8, 103.8]]),
    (3.1, &[[95.6, -171.0, 150.4], [105.3, -180.0, 139.8], [109.8, -183.7, 133.1]]),
    (5.2, &[[112.6, -184.8, 127.7], [120.8, -171.7, 99.2], [125.5, -157.0, 68.4]]),
    (3.0, &[[124.2, -155.7, 71.6], [124.7, -155.8, 59.5], [118.6, -149.9, 48.8]]),
    (5.0, &[[98.2, -162.7, 135.2], [102.7, -159.9, 117.8], [108.1, -152.1, 97.9], [108.9, -141.7, 81.2], [104.3, -132.6, 64.1]]),
    (6.7, &[[105.7, -134.4, 68.0], [92.3, -123.1, 59.0], [77.1, -110.8, 50.4]]),
    (4.8, &[[104.5, -133.5, 68.8], [104.3, -133.6, 47.6], [111.5, -149.5, 31.3], [111.8, -162.4, 12.7]]),
    (2.4, &[[84.8, -117.6, 56.4], [82.5, -113.5, 39.4], [76.2, -95.1, 30.0]]),
    (3.3, &[[86.6, -117.8, 32.4], [83.0, -110.8, 23.4], [77.8, -91.2, 21.0]]),
    (3.5, &[[95.0, -136.9, 91.5], [83.6, -127.9, 88.3], [77.0, -118.4, 77.9]]),
    (3.1, &[[82.5, -126.6, 87.2], [75.5, -115.9, 74.0], [62.7, -108.7, 79.3]]),
    (2.2, &[[71.6, -130.1, 103.0], [67.9, -122.6, 93.3]]),
    (1.5, &[[71.2, -118.8, 85.1], [61.1, -112.9, 87.9]]),
    (3.5, &[[73.5, -110.7, 61.0], [68.9, -109.8, 68.9], [58.2, -100.4, 72.0]]),
    (3.7, &[[60.0, -83.7, 51.8], [71.6, -97.1, 40.6], [66.6, -70.0, 34.0]]),
    (1.1, &[[46.5, -73.7, 85.2], [55.7, -94.3, 69.0], [62.9, -91.8, 51.2]]),
    (0.9, &[[51.8, -92.6, 80.3], [61.8, -100.2, 61.9]]),
    (3.1, &[[64.1, -33.9, 27.2], [59.0, -46.4, 40.2]]),
    (2.6, &[[58.9, -27.1, 28.8], [46.6, -11.2, 25.7], [35.9, 1.3, 19.8]]),
    (3.7, &[[66.9, -31.4, 15.6], [53.4, -10.5, 11.8], [30.3, 6.1, 10.5]]),
    (2.6, &[[62.7, -34.1, 3.4], [49.3, -10.7, 1.4], [36.6, -1.0, -0.7], [14.7, 9.7, 7.2]]),
    (3.7, &[[61.1, -46.8, -0.2], [53.8, -27.2, -5.4], [41.4, -7.2, -4.6]]),
    (1.7, &[[55.4, -33.9, 36.9], [50.9, -28.3, 37.6]]),
    (1.3, &[[36.2, -20.4, 60.7], [35.5, -14.7, 49.4]]),
    (4.8, &[[96.1, -136.8, 9.1], [84.5, -117.6, 5.2], [75.6, -93.6, 4.0]]),
    (5.0, &[[63.7, -138.8, 156.1], [60.0, -131.6, 149.8], [55.7, -126.2, 143.5]]),
    (3.3, &[[59.1, -138.0, 158.8], [59.8, -130.5, 148.1]]),
    (1.5, &[[52.6, -125.1, 144.5], [47.2, -121.7, 141.7]]),
    (3.7, &[[56.8, -20.9, 1.1], [45.9, -13.0, -5.8], [39.1, -10.6, -13.2]]),
    (4.4, &[[42.0, -13.5, -12.2], [38.9, -22.8, -24.7], [39.6, -55.9, -39.7]]),
    (1.3, &[[26.4, 6.9, 4.7], [16.0, 9.7, 7.2]]),
    // Over the crown, behind the cheeks and down to the jaw.
    (3.0, &[[6.0, -224.0, 233.0], [30.0, -217.0, 228.0], [66.0, -205.0, 203.0]]),
    (3.2, &[[4.0, -250.0, 230.0], [32.0, -242.0, 226.0], [70.0, -226.0, 200.0]]),
    (3.0, &[[5.0, -276.0, 216.0], [36.0, -268.0, 214.0], [76.0, -248.0, 192.0]]),
    // The long one from the front of the ear down to the jaw, off a side photograph.
    (6.0, &[[103.0, -194.0, 172.0], [120.0, -210.0, 118.0], [128.0, -214.0, 60.0], [119.0, -196.0, 8.0]]),
    (7.0, &[[112.0, -246.0, 150.0], [132.0, -258.0, 100.0], [134.0, -246.0, 40.0], [122.0, -220.0, -10.0]]),
    (4.6, &[[116.0, -186.0, 18.0], [106.0, -172.0, -16.0], [86.0, -160.0, -36.0]]),
    (4.0, &[[104.0, -214.0, -10.0], [92.0, -204.0, -40.0], [66.0, -190.0, -60.0]]),
    (3.4, &[[119.0, -178.0, 54.0], [113.0, -169.0, 22.0], [99.0, -151.0, -4.0]]),
    (3.0, &[[108.0, -151.0, 8.0], [97.0, -139.0, -14.0], [80.0, -119.0, -27.0]]),
    (2.4, &[[97.0, -129.0, 14.0], [87.0, -113.0, 0.0], [75.0, -93.0, -8.0]]),
    (2.5, &[[113.0, -161.0, 26.0], [108.0, -159.0, 9.0], [93.0, -136.0, -8.0]]),
];

static STROKES: Strokes = Strokes::new(&STRIPES, vec3(0.0, -143.0, 54.0));

impl Skin {
    pub(crate) fn tiger_head(&self, p: &Place, own: Vec3) -> Spot {
        let m = mask::as_lion(mask::TIGER, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let leather = if self.pale { vec3(0.390, 0.200, 0.170) } else { vec3(0.300, 0.080, 0.052) };
        let nose = match self.lion_nose(p, m, leather, 0.10) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let fine = noise(own / 4.8, self.seed + 1);
        let some = noise(own / 13.0, self.seed + 2);
        let ragged = p.w * 2.0 + some * 3.0;
        let (orange, ink) = if self.pale {
            (vec3(0.660, 0.595, 0.505).lerp(vec3(0.600, 0.520, 0.425), self.tint), vec3(0.060, 0.039, 0.028))
        } else {
            (vec3(0.590, 0.262, 0.074).lerp(vec3(0.480, 0.270, 0.120), self.tint), BLACK * 1.3)
        };
        let white = WHITE * 1.18;
        let mut c = orange * (1.0 + 0.4 * p.mottle + 0.12 * fine + 0.30 * self.tufts(m, 3.2, 12.0, 21));
        let edge = m.x / 110.0 + 0.10 * smooth(-150.0, -230.0, m.y);
        let ruff = smooth(0.86, 1.10, edge + 0.04 * some) * smooth(190.0, 130.0, m.z) * smooth(-120.0, -170.0, m.y);
        let mut hair = 3.4 + 7.0 * smooth(-90.0, -210.0, m.y) + (24.0 + 34.0 * smooth(110.0, 40.0, m.z)) * ruff;

        // Rust brown down the bridge, greyer over the nose.
        let bridge = smooth(48.0, 34.0, m.x + ragged) * smooth(-150.0, -120.0, m.y) * smooth(50.0, 64.0, m.z);
        let ash = smooth(-80.0, -30.0, m.y + 4.0 * some);
        let rust = if self.pale { vec3(0.560, 0.490, 0.415) } else { vec3(0.370, 0.165, 0.055).lerp(vec3(0.255, 0.150, 0.085), ash) };
        blend(&mut c, rust * (1.0 + 0.35 * fine), bridge * 0.50);

        // White over the eyes, up to the brow, and in a band under them.
        let brow = near(m, &[[40.0, -112.0, 140.0], [47.0, -126.0, 160.0], [58.0, -140.0, 184.0], [76.0, -154.0, 186.0]]);
        blend(&mut c, white, smooth(18.0, 11.0, brow + 1.2 * ragged) * 0.94);
        let over = near(m, &[[48.0, -120.0, 148.0], [66.0, -132.0, 154.0], [86.0, -152.0, 148.0]]);
        blend(&mut c, white, smooth(10.0, 5.0, over + 0.5 * ragged) * 0.94);
        let under = near(m, &[[47.0, -114.0, 116.0], [60.0, -128.0, 120.0], [76.0, -144.0, 128.0], [90.0, -160.0, 139.0]]);
        blend(&mut c, white, smooth(7.5, 4.5, under + 0.5 * ragged) * 0.94);

        // White cheeks, from behind the eye down to the jaw.
        let cheek = smooth(80.0, 96.0, m.x + 1.3 * ragged) * smooth(122.0, 92.0, m.z);
        let cheek = cheek.max(smooth(70.0, 84.0, m.x + ragged) * smooth(52.0, 36.0, m.z));
        blend(&mut c, white, cheek * (0.90 - 0.45 * smooth(1.05, 1.25, edge) * smooth(20.0, 60.0, m.z)));

        // White pads, orange above; their rows are among the stripes.
        let pads = smooth(-90.0, -60.0, m.y);
        blend(&mut c, white, pads * smooth(56.0, 38.0, m.z + 0.35 * m.x + ragged) * 0.95);

        // The stripes.
        let wobble = 1.0 * p.w + 1.7 * noise(own / 8.0, self.seed + 11) + 1.0 * noise(own / 3.0, self.seed + 12);
        // No two sides of a face are alike.
        let side = p.q.x.signum() * smooth(4.0, 22.0, own.x);
        // The middle line wanders too.
        let across = own.x * p.q.x.signum() + 2.6 * noise(vec3(3.0, own.y / 21.0, own.z / 21.0), self.seed + 15) * smooth(120.0, 145.0, own.z);
        let then = mask::before(mask::TIGER, own);
        let slant = vec3(across.abs(), then.y, then.z) + side * 2.6 * vec3(0.0, noise(own / 26.0, self.seed + 13), noise(own / 26.0, self.seed + 14));
        let stripe = smooth(-0.8, 0.9, STROKES.inside(slant, wobble - 1.6 * pads * smooth(56.0, 38.0, m.z))) * smooth(-2.0, 2.0, own.y + 400.0) * 0.96;
        blend(&mut c, ink, stripe);
        let tear = near(vec3(m.x, 0.0, m.z), &[[43.0, 0.0, 114.0], [40.0, 0.0, 102.0], [41.0, 0.0, 88.0]]);
        blend(&mut c, BLACK * 1.6, smooth(7.0, 2.0, tear + 0.6 * ragged) * smooth(90.0, 108.0, m.z) * 0.50);

        // White below, black at the corner of the mouth.
        let chin = smooth(12.0, 0.0, m.x - 47.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, white, chin.max(smooth(-14.0, -30.0, m.z + ragged) * smooth(-260.0, -200.0, m.y) * (0.8 - 0.35 * smooth(44.0, 54.0, m.x)) * (1.0 - stripe)));
        // The cheek behind the corner of the mouth and along the jaw is white too.
        blend(&mut c, white, smooth(34.0, 12.0, m.z + ragged) * smooth(-58.0, -78.0, m.y) * smooth(-330.0, -270.0, m.y) * (1.0 - stripe) * 0.92);
        let corner = near(vec3(own.x, 0.0, own.z), &[[37.0, 0.0, -6.0], [43.0, 0.0, -13.0]]) + 9.0 * smooth(-80.0, -96.0, own.y);
        blend(&mut c, BLACK * 1.2, smooth(5.5, 3.0, corner + 0.9 * ragged) * 0.92);
        blend(&mut c, BLACK * 1.5, crate::lion_coat::chin_dust(crate::cat_coat::Cat::Tiger, m, p.w) * 0.40);
        c *= 1.0 - 0.40 * crate::lion_coat::chin_fold(m, 47.0);
        hair += chin * (3.0 + 11.0 * smooth(-22.0, -48.0, m.z));

        let [lips, groove, under] = crate::lion_coat::mouth(crate::cat_coat::Cat::Tiger, m, p.w, nose, 52.0);
        blend(&mut c, BLACK * 0.4, lips);
        blend(&mut c, BLACK * 0.5, under);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips).max(under);
        blend(&mut c, BLACK * 0.5, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 1.38,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Plan;
    use crate::flesh::field;

    /// A white tiger is any other tiger without the yellow and red pigment.
    #[test]
    fn a_white_tiger_differs_in_colour_alone() {
        let (tiger, white) = (Plan::tiger(3), Plan::white_tiger(3));
        let mut warm = [0.0_f32; 2];
        for i in 0..400_u16 {
            let at = tiger.eyes[0] * (0.7 + 0.002 * f32::from(i));
            assert_eq!(field(&tiger.flesh, at), field(&white.flesh, at), "their bodies are the same");
        }
        for v in &tiger.grow(0.03).vertices {
            for (warm, plan) in warm.iter_mut().zip([&tiger, &white]) {
                let c = plan.skin.at(v.pos, v.normal, usize::from(v.bones[0]), &plan.bones).colour;
                *warm = warm.max(c.x - c.z);
            }
        }
        assert!(warm[0] > 0.35 && warm[1] < 0.25, "orange {} and cream {}", warm[0], warm[1]);
    }
}
