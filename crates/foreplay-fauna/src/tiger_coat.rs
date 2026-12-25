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
static STRIPES: [Stroke; 36] = [
    // Forehead, temples and round the eye.
    (2.9, &[[50.0, -205.0, 202.0], [25.0, -204.0, 207.0], [4.0, -205.0, 208.0]]),
    (2.6, &[[54.0, -168.0, 182.0], [40.0, -175.0, 195.0], [18.0, -179.0, 202.0], [3.0, -172.0, 199.0]]),
    (3.5, &[[48.0, -156.0, 178.0], [32.0, -154.0, 185.0], [9.0, -157.0, 191.0]]),
    (2.2, &[[47.0, -138.0, 164.0], [35.0, -139.0, 173.0], [20.0, -138.0, 178.0], [7.0, -138.0, 179.0]]),
    (2.1, &[[1.0, -161.0, 193.0], [7.0, -135.0, 177.0], [19.0, -122.0, 168.0], [29.0, -119.0, 157.0]]),
    (3.0, &[[25.0, -119.0, 162.0], [30.0, -118.0, 154.0], [32.0, -110.0, 142.0]]),
    (1.3, &[[2.0, -140.0, 180.0], [10.0, -118.0, 167.0], [16.0, -107.0, 158.0]]),
    (1.0, &[[2.0, -128.0, 174.0], [7.0, -111.0, 163.0], [10.0, -99.0, 154.0]]),
    (2.1, &[[2.0, -197.0, 208.0], [0.0, -152.0, 188.0], [2.0, -117.0, 167.0]]),
    (5.1, &[[66.0, -134.0, 143.0], [59.0, -133.0, 152.0], [49.0, -123.0, 142.0]]),
    (3.8, &[[67.0, -192.0, 187.0], [76.0, -169.0, 161.0], [86.0, -152.0, 141.0]]),
    (3.5, &[[86.0, -152.0, 141.0], [86.0, -147.0, 122.0], [84.0, -140.0, 106.0]]),
    (3.5, &[[86.0, -142.0, 108.0], [78.0, -137.0, 111.0], [69.0, -131.0, 108.0]]),
    (4.8, &[[96.0, -169.0, 131.0], [106.0, -165.0, 106.0], [107.0, -146.0, 85.0], [99.0, -131.0, 67.0]]),
    (3.0, &[[95.0, -184.0, 148.0], [103.0, -194.0, 138.0], [110.0, -209.0, 130.0]]),
    (5.6, &[[114.0, -214.0, 120.0], [121.0, -194.0, 92.0], [122.0, -159.0, 68.0]]),
    (3.5, &[[94.0, -136.0, 89.0], [85.0, -130.0, 88.0], [75.0, -116.0, 74.0]]),
    (1.6, &[[84.0, -137.0, 100.0], [73.0, -129.0, 99.0], [65.0, -121.0, 93.0]]),
    (1.3, &[[73.0, -123.0, 90.0], [67.0, -118.0, 88.0], [61.0, -108.0, 80.0]]),
    (1.3, &[[72.0, -117.0, 81.0], [66.0, -111.0, 77.0], [63.0, -107.0, 73.0]]),
    // Over the crown, behind the cheeks and down to the jaw.
    (3.0, &[[6.0, -224.0, 233.0], [30.0, -217.0, 228.0], [66.0, -205.0, 203.0]]),
    (3.2, &[[4.0, -250.0, 230.0], [32.0, -242.0, 226.0], [70.0, -226.0, 200.0]]),
    (3.0, &[[5.0, -276.0, 216.0], [36.0, -268.0, 214.0], [76.0, -248.0, 192.0]]),
    (5.4, &[[112.0, -246.0, 150.0], [132.0, -258.0, 100.0], [134.0, -246.0, 40.0], [122.0, -220.0, -10.0]]),
    (4.6, &[[116.0, -186.0, 18.0], [106.0, -172.0, -16.0], [86.0, -160.0, -36.0]]),
    (4.0, &[[104.0, -214.0, -10.0], [92.0, -204.0, -40.0], [66.0, -190.0, -60.0]]),
    (5.4, &[[73.0, -113.0, 68.0], [87.0, -120.0, 58.0], [102.0, -133.0, 58.0]]),
    (3.3, &[[89.0, -122.0, 56.0], [89.0, -121.0, 46.0]]),
    (4.3, &[[106.0, -137.0, 65.0], [92.0, -124.0, 60.0], [74.0, -112.0, 63.0]]),
    (2.9, &[[99.0, -131.0, 49.0], [94.0, -130.0, 29.0], [80.0, -103.0, 15.0]]),
    (2.2, &[[75.0, -112.0, 54.0], [79.0, -112.0, 42.0], [73.0, -93.0, 33.0]]),
    (1.6, &[[92.0, -124.0, 44.0], [84.0, -116.0, 31.0]]),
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
        let nose = match self.lion_nose(p, m, vec3(0.360, 0.130, 0.090), 0.10) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let fine = noise(own / 4.8, self.seed + 1);
        let some = noise(own / 13.0, self.seed + 2);
        let ragged = p.w * 2.0 + some * 3.0;
        let orange = vec3(0.540, 0.225, 0.062).lerp(vec3(0.480, 0.270, 0.120), self.tint);
        let white = WHITE * 1.18;
        let mut c = orange * (1.0 + 0.4 * p.mottle + 0.12 * fine + 0.30 * self.tufts(m, 3.2, 12.0, 21));
        let edge = m.x / 110.0 + 0.10 * smooth(-150.0, -230.0, m.y);
        let ruff = smooth(0.86, 1.10, edge + 0.04 * some) * smooth(190.0, 130.0, m.z) * smooth(-120.0, -170.0, m.y);
        let mut hair = 3.4 + 7.0 * smooth(-90.0, -210.0, m.y) + 8.0 * ruff;

        // Rust brown down the bridge, greyer over the nose.
        let bridge = smooth(48.0, 34.0, m.x + ragged) * smooth(-150.0, -120.0, m.y) * smooth(50.0, 64.0, m.z);
        let ash = smooth(-80.0, -30.0, m.y + 4.0 * some);
        let rust = vec3(0.370, 0.165, 0.055).lerp(vec3(0.255, 0.150, 0.085), ash);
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

        // White pads with dark rows, an orange streak between them.
        let pads = smooth(-90.0, -60.0, m.y);
        blend(&mut c, white, pads * smooth(56.0, 38.0, m.z + 0.35 * m.x + ragged) * 0.95);
        let row = (m.z - 17.0 - 0.18 * (m.x - 40.0)) / 9.6 + 0.10 * some;
        let step = (m.x - 0.55 * m.y) / 13.0 + 0.5 * row.round();
        let dash = ((row - row.round()) * 1.2).hypot(0.46 * (step - step.round()));
        let rows = smooth(22.0, 30.0, m.x) * smooth(90.0, 74.0, m.x - 0.25 * m.y) * smooth(2.4, 1.7, row.abs());
        blend(&mut c, BLACK * 1.3, smooth(0.27, 0.17, dash + 0.05 * p.w) * rows * pads * 0.92);

        // The stripes.
        let wobble = 1.0 * p.w + 1.7 * noise(own / 8.0, self.seed + 11) + 1.0 * noise(own / 3.0, self.seed + 12);
        blend(&mut c, BLACK * 1.3, smooth(-0.8, 0.9, STROKES.inside(own, wobble)) * smooth(-2.0, 2.0, own.y + 400.0) * 0.96);
        let tear = near(vec3(m.x, 0.0, m.z), &[[43.0, 0.0, 114.0], [40.0, 0.0, 102.0], [41.0, 0.0, 88.0]]);
        blend(&mut c, BLACK * 1.6, smooth(7.0, 2.0, tear + 0.6 * ragged) * smooth(82.0, 104.0, m.z) * 0.85);

        // White below, black at the corner of the mouth.
        let chin = smooth(12.0, 0.0, m.x - 58.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, white, chin.max(smooth(-14.0, -30.0, m.z + ragged) * smooth(-260.0, -200.0, m.y) * 0.8));
        let corner = near(m, &[[60.0, -56.0, -24.0], [66.0, -80.0, -28.0]]);
        blend(&mut c, BLACK * 1.2, smooth(10.0, 5.0, corner + 1.5 * ragged) * 0.92);
        hair += chin * (3.0 + 11.0 * smooth(-22.0, -48.0, m.z));

        let hung = crate::lion_coat::droop(crate::cat_coat::Cat::Tiger, m.x);
        // Black down to the floor of the slit as well.
        let line = [[0.0, 12.0, -5.0], [26.0, 9.0, -8.5], [46.0, -6.0, -15.0], [62.0, -40.0, -21.5], [59.0, -80.0, -28.0]];
        let at = m + Vec3::Z * hung;
        let deep = near(at + Vec3::Y * 6.0, &line).min(near(at + Vec3::Y * 11.0, &line) + 1.0);
        let lips = near(at, &line).min(deep + 9.0 * smooth(44.0, 50.0, m.x)) + 9.0 * smooth(52.0, 58.0, m.x);
        let lips = smooth(5.2, 3.0, lips + 0.5 * p.w + 0.08 * (m.x - 48.0).max(0.0));
        blend(&mut c, BLACK, lips);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips);
        blend(&mut c, BLACK * 1.8, smooth(-1.6, -0.2, nose) * 0.90);
        let groove = smooth(6.4, 4.2, m.x + 0.4 * p.w.abs() + 0.10 * (16.0 - m.z).max(0.0)) * smooth(-6.0, -3.0, m.z) * smooth(34.0, 28.0, m.z) * smooth(-22.0, -12.0, m.y);
        blend(&mut c, BLACK, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 1.38,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}
