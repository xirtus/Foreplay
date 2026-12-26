//! The coat of a Canada lynx. Places on the head are on the lion's face, onto
//! which [`crate::mask`] carries them, strokes and hair lengths in its own
//! millimetres; every mark was traced from photographs.

use crate::cat_coat::{BLACK, Cat, WHITE};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::bone;
use crate::strokes::{Stroke, Strokes};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

#[rustfmt::skip]
static STREAKS: [Stroke; 18] = [
    (0.6, &[[17.4, -5.3, 16.9], [29.1, -16.1, 13.5], [38.1, -33.4, 11.4]]),
    (0.7, &[[15.6, -1.5, 12.9], [23.7, -4.6, 10.4], [34.4, -24.7, 7.5]]),
    (0.7, &[[12.5, 0.1, 8.8], [20.5, -2.9, 6.3], [31.1, -21.2, 4.2]]),
    (0.6, &[[13.0, 0.0, 5.0], [21.0, -5.0, 2.5], [29.0, -20.0, 0.5]]),
    (1.0, &[[41.1, -44.0, 50.3], [46.1, -49.1, 43.5], [50.7, -54.4, 33.4], [50.1, -58.2, 17.1]]),
    (1.0, &[[51.4, -55.6, 27.3], [49.4, -59.5, 7.4], [47.0, -62.0, -14.0], [44.0, -62.0, -28.0]]),
    (1.1, &[[40.8, -36.5, 25.6], [47.0, -44.2, 20.2], [46.6, -48.0, 5.6], [43.0, -49.9, -9.0]]),
    (0.7, &[[45.1, -40.8, 29.0], [49.1, -49.0, 21.5], [48.6, -52.8, 8.8]]),
    (0.9, &[[32.3, -25.8, 15.5], [26.6, -14.7, 17.2], [17.9, -4.3, 16.0]]),
    (0.8, &[[31.7, -20.0, 11.5], [20.6, -4.8, 13.4]]),
    (0.9, &[[30.4, -18.8, 5.4], [23.0, -4.1, 9.2]]),
    (0.6, &[[27.1, -23.2, 20.0], [21.9, -14.6, 21.2]]),
    (0.5, &[[25.0, -41.0, 75.0], [31.2, -38.6, 65.2], [39.1, -43.2, 60.3]]),
    (0.5, &[[15.3, -17.0, 44.0], [15.5, -14.1, 39.8], [14.2, -9.2, 35.2]]),
    (0.7, &[[25.0, -41.0, 75.0], [31.2, -38.6, 65.2], [39.1, -43.2, 60.3]]),
    (0.6, &[[13.3, -29.7, 70.9], [11.5, -24.1, 62.5]]),
    (0.6, &[[5.5, -32.4, 76.7], [4.4, -24.5, 67.1]]),
    (0.7, &[[9.4, -30.9, 75.4], [8.4, -26.5, 68.3], [7.7, -21.7, 59.7]]),
];

static STROKES: Strokes = Strokes::new(&STREAKS, vec3(0.0, -36.0, 22.0));

impl Skin {
    /// Hairs banded dark and silver: grizzled grey, with brown under it.
    fn frost(&self, tuft: f32, grit: f32) -> Vec3 {
        let brown = vec3(0.196, 0.177, 0.157).lerp(vec3(0.218, 0.206, 0.190), self.tint);
        let mut c = brown * 0.86 * (1.0 + 0.45 * grit + 0.35 * tuft);
        blend(&mut c, vec3(0.052, 0.042, 0.035), smooth(0.0, 0.42, tuft) * 0.50);
        blend(&mut c, vec3(0.560, 0.520, 0.470), smooth(-0.02, -0.42, tuft + 0.3 * grit) * 0.80);
        c
    }

    pub(crate) fn lynx_head(&self, p: &Place, own: Vec3) -> Spot {
        let (deep, own) = mask::over(mask::LYNX, vec3(own.x.max(0.0), own.y, own.z));
        let m = mask::as_lion(mask::LYNX, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let broad = vec3(m.x * 1.20, m.y, 42.0 + (m.z - 42.0) / 1.25);
        let nose = match self.lion_nose(p, broad, vec3(0.122, 0.070, 0.064), 0.52) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let some = noise(m / 14.0, self.seed + 2);
        let ragged = p.w * 2.0 + some * 3.0;
        let grit = noise(own / 0.9, self.seed + 4);
        let tuft = self.tufts(m, 1.7, 8.0, 21) * 0.6;
        let clump = self.tufts(m, 9.0, 26.0, 22);
        let white = WHITE * 1.18;
        let mut c = self.frost(tuft + 0.15 * clump, grit);
        // Darker over the forehead and up to the crown, in short dark tufts.
        let brow = smooth(74.0, 40.0, m.x + ragged) * smooth(118.0, 150.0, m.z + ragged);
        let row = noise(vec3(m.x / 3.8, (m.z - 0.5 * m.y) / 15.0, 3.0), self.seed + 24);
        blend(&mut c, BLACK * 2.4, brow * smooth(-0.05, 0.22, row + 0.8 * tuft) * (0.34 + 0.66 * smooth(140.0, 180.0, m.z)));
        blend(&mut c, vec3(0.150, 0.115, 0.085) * (1.0 + 0.5 * grit), brow * 0.30);
        // Warm brown down the bridge to the nose.
        let bridge = smooth(38.0, 14.0, m.x + 2.0 * ragged) * smooth(-92.0, -56.0, m.y + 6.0 * some) * smooth(46.0, 60.0, m.z);
        blend(&mut c, vec3(0.235, 0.160, 0.102) * (1.0 + 0.5 * grit), bridge * 0.32);
        // The cheeks are paler than the rest.
        let cheek = smooth(46.0, 66.0, m.x + ragged) * smooth(112.0, 92.0, m.z + ragged) * smooth(-46.0, -74.0, m.y);
        blend(&mut c, vec3(0.470, 0.430, 0.385) * (1.0 + 0.3 * grit), cheek * smooth(0.46, -0.10, tuft) * 0.95);

        // White round the inner corner and over it, and a white line under the eye.
        let over = near(m, &[[36.0, -102.0, 118.0], [42.0, -110.0, 138.0]]);
        blend(&mut c, white, smooth(6.0, 1.5, over + 0.9 * ragged) * 0.30);
        blend(&mut c, white * 1.15, crate::lion_coat::under_eye(own, mask::LYNX, 0.50, 0.060 * ragged) * (0.80 * smooth(14.0, 21.0, own.x + ragged)));
        // It runs on as a thin line over the upper lid.
        let lid = near(vec3(own.x, 0.0, own.z), &[[15.5, 0.0, 49.0], [17.5, 0.0, 55.0], [22.0, 0.0, 58.0], [28.0, 0.0, 58.5]]);
        blend(&mut c, white, smooth(2.0, 0.6, lid + 0.35 * ragged + 0.10 * (own.x - 18.0).max(0.0)) * smooth(-62.0, -50.0, own.y) * 0.70);
        let below = near(m, &[[45.0, -108.0, 103.0], [54.0, -118.0, 104.0]]);
        blend(&mut c, white, smooth(9.0, 2.0, below + 0.9 * ragged) * 0.35);

        // Pale pads with rows of dark dashes, and the lines of the face.
        let pads = smooth(-90.0, -60.0, m.y) * smooth(46.0, 20.0, m.z + 0.30 * m.x + 2.2 * ragged) * smooth(76.0, 42.0, m.x + 2.2 * ragged);
        let pads = pads.max(smooth(27.0, 19.0, own.z + 0.2 * own.x + 0.8 * ragged) * smooth(40.0, 31.0, own.x + ragged) * smooth(-36.0, -26.0, own.y));
        blend(&mut c, vec3(0.430, 0.380, 0.320) * (1.0 + 0.3 * grit), pads * (0.66 - 0.5 * tuft.max(0.0)));
        let wobble = 0.4 * p.w + 0.5 * noise(own / 3.4, self.seed + 11) + 0.3 * grit;
        let torn = (0.90 + 0.6 * tuft).clamp(0.45, 0.95).max(0.72 * pads);
        blend(&mut c, BLACK * 2.2, smooth(-0.4, 0.6, STROKES.inside(own, wobble)) * torn);
        let tear = near(vec3(m.x, 0.0, m.z), &[[43.0, 0.0, 112.0], [40.0, 0.0, 98.0]]);
        blend(&mut c, BLACK * 1.8, smooth(6.0, 2.0, tear + 0.6 * ragged) * smooth(-135.0, -120.0, m.y) * 0.40);

        // White under the mouth and on both sides of the throat, where the ruff
        // hangs in two points with a black outer edge.
        let chin = smooth(14.0, 0.0, m.x - 56.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x) * smooth(17.0, 3.0, own.x + 3.0 * ragged);
        // Cream under the lip, white grey where it hangs before the throat.
        blend(&mut c, vec3(0.620, 0.575, 0.515).lerp(vec3(0.560, 0.535, 0.505), smooth(-14.0, -30.0, m.z + 4.0 * ragged)), chin * 0.90);
        // To both sides it goes over into the white grey of the tufts.
        let beside = smooth(-1.0, -7.0, own.z) * smooth(-96.0, -70.0, own.y) * smooth(3.0, 14.0, own.x + 3.0 * ragged);
        blend(&mut c, vec3(0.600, 0.570, 0.535) * (1.0 + 0.3 * grit), beside * 0.80);
        // Its own millimetres: the ruff hangs where a lion has mane.
        let o = vec3(own.x.max(0.0), own.y, own.z) + vec3(0.0, 0.0, ragged);
        let jaw = smooth(9.0, -8.0, o.z + 0.12 * (o.x - 30.0)) * smooth(-24.0, -40.0, o.y) * smooth(-122.0, -100.0, o.y);
        // Pure white hangs under the chin; the cheek behind it is grizzled.
        let pale = jaw * (0.62 + 0.38 * smooth(40.0, 24.0, o.x + 2.0 * ragged) * smooth(-80.0, -60.0, o.y));
        blend(&mut c, white * 0.96, pale * (1.0 - 0.4 * tuft.max(0.0)));
        // Brown under the middle of the mouth.
        let lip = smooth(-11.0, -3.0, o.z + 1.2 * ragged) * smooth(3.0, 0.0, o.z) * smooth(17.0, 5.0, o.x + 1.6 * ragged) * smooth(-40.0, -26.0, o.y);
        blend(&mut c, vec3(0.120, 0.070, 0.044) * (1.0 + 0.5 * grit), lip * 0.50);
        
        // Short on the face, long in the ruff.
        let ruff = smooth(0.0, 1.0, smooth(102.0, 130.0, m.x + 0.12 * (-150.0 - m.y).max(0.0) + ragged) * smooth(125.0, 80.0, m.z) + jaw * smooth(-120.0, -170.0, m.y));
        // Down the cheek it lengthens slowly: a sudden step would show as an edge.
        let side = smooth(78.0, 124.0, m.x + ragged) * smooth(130.0, 90.0, m.z) * smooth(-95.0, -150.0, m.y);
        let mut hair = 3.2 + 6.5 * smooth(-90.0, -240.0, m.y) + 10.0 * side + 28.0 * ruff;
        hair += (8.0 + 7.0 * smooth(-24.0, -40.0, m.z) * (0.6 + 0.8 * ragged)) * smooth(-6.0, -34.0, m.z) * smooth(-70.0, -46.0, m.y) * smooth(17.0, 3.0, own.x + 2.0 * ragged);
        hair *= 1.0 - 0.5 * smooth(46.0, 28.0, m.z) * smooth(44.0, 58.0, m.x) * smooth(-110.0, -90.0, m.y);
        // What the bare cheeks lack to those on photographs is hair.
        // The cheeks themselves are short-haired; behind them the ruff begins.
        hair += deep * (0.25 + 1.25 * smooth(42.0, 56.0, own.x));
        // Between the ears it stands up: from the front the outline of the fur
        // is 57 millimetres over the eyes, that of the bare head 43.
        hair += 13.0 * smooth(68.0, 88.0, own.z) * smooth(52.0, 38.0, own.x);
        let [lips, groove, under] = crate::lion_coat::mouth(Cat::Lynx, m, p.w, nose, 21.0);
        // The line fades towards its ends.
        blend(&mut c, BLACK * 0.8, lips * (0.08 + 0.92 * smooth(15.0, 4.0, own.x)));
        blend(&mut c, BLACK * 0.7, under);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips).max(under);
        blend(&mut c, BLACK * 0.8, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * vec3(0.90, 0.85, 0.79) * (1.0 - 0.4 * crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 * 1.3,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }

    /// The ruff on a coat: hair that hangs from behind the cheeks down to a
    /// point on either side of the throat, with no flesh under it, and a dark
    /// streak in it that ends in the black point. Its length is that on
    /// photographs from the front, less the bare head.
    pub(crate) fn lynx_ruff(m: Vec3, ragged: f32, spot: &mut Spot) {
        const ROOT: [[f32; 3]; 5] = [[44.0, -98.0, 74.0], [54.0, -92.0, 44.0], [54.0, -80.0, 8.0], [50.0, -72.0, -14.0], [38.0, -50.0, -24.0]];
        const DARK: [[f32; 3]; 5] = [[62.0, -88.0, 48.0], [60.0, -84.0, 24.0], [52.0, -74.0, 4.0], [43.0, -58.0, -12.0], [35.0, -47.0, -24.0]];
        const BIB: [[f32; 3]; 4] = [[22.0, -21.0, -9.0], [19.0, -20.0, -17.0], [24.0, -34.0, -20.0], [24.0, -48.0, -26.0]];
        let m = mask::over(mask::LYNX, m).1;
        let mm = 0.001 / crate::lynx::SIZE;
        // The throat behind it is close-haired, or it would drown the ruff.
        let throat = smooth(-8.0, -26.0, m.z) * smooth(-150.0, -110.0, m.z) * smooth(-96.0, -70.0, m.y) * smooth(38.0, 26.0, m.x);
        spot.hair += (spot.hair.min(30.0 * mm) - spot.hair) * throat;
        let long = 56.0 - 4.0 * smooth(40.0, -20.0, m.z);
        // Behind the ears it goes over into the nape.
        let nape = 34.0 * smooth(-84.0, -112.0, m.y);
        let sides = 52.0 * smooth(-66.0, -96.0, m.y) * smooth(40.0, 10.0, m.z);
        spot.hair = spot.hair.max((long * smooth(28.0, 6.0, near(m, &ROOT))).max(nape * smooth(-10.0, 30.0, m.z)).max(sides) * mm);
        let wide = 9.0 + 2.0 * smooth(30.0, -10.0, m.z);
        let dark = smooth(wide + 4.0, wide - 3.0, near(m, &DARK) + 3.0 * ragged) * (0.78 + 0.22 * smooth(26.0, -8.0, m.z)) * smooth(25.0, 32.0, m.x + 1.5 * ragged);
        // Inside each dark point hangs a white tuft, from under the jaw.
        let bib = smooth(17.0, 8.0, near(m, &BIB) + 3.0 * ragged) * smooth(3.0, 15.0, m.x + 3.0 * ragged);
        spot.hair = spot.hair.max(46.0 * mm * smooth(0.1, 0.9, bib) * (0.30 + 0.70 * smooth(-17.0, -28.0, m.y)));
        blend(&mut spot.colour, vec3(0.660, 0.635, 0.600), bib * 0.95);
        // Between the tufts the throat is grey.
        let grey = smooth(-16.0, -26.0, m.z) * smooth(-110.0, -80.0, m.y) * smooth(18.0, 8.0, m.x + 3.0 * ragged);
        blend(&mut spot.colour, vec3(0.450, 0.420, 0.390), grey * (1.0 - bib) * 0.7);
        blend(&mut spot.colour, BLACK * 1.4, dark);
        // The dark streak lies on top of the grey beside it.
        spot.hair = spot.hair.max(58.0 * mm * smooth(0.4, 0.9, dark) * smooth(10.0, -8.0, m.z));
    }

    /// Down from the cheeks the hair falls, and below them it runs together
    /// into the two points.
    pub(crate) fn lynx_way(m: Vec3, way: Vec3) -> Vec3 {
        let way = way.normalize_or(Vec3::NEG_Y);
        // Beside the face it hangs, a little outward.
        let side = smooth(36.0, 50.0, m.x) * smooth(100.0, 60.0, m.z) * smooth(-30.0, -56.0, m.y) * smooth(-160.0, -120.0, m.y);
        let way = way.lerp(vec3(0.78, -0.30, -0.68), side);
        // On the crown it stands, leaning back.
        let top = smooth(66.0, 88.0, m.z) * smooth(52.0, 38.0, m.x);
        let way = way.lerp(vec3(0.0, -0.62, 0.78), 0.7 * top);
        let point = vec3(22.0 + 10.0 * smooth(27.0, 37.0, m.x), -34.0, -74.0);
        let low = smooth(-10.0, -26.0, m.y) * smooth(24.0, -6.0, m.z) * smooth(-150.0, -110.0, m.y) * smooth(4.0, 14.0, m.x) * smooth(56.0, 46.0, m.x);
        way.lerp((point - m).normalize_or(Vec3::NEG_Z), low)
    }

    /// Grizzled grey over brown, buff legs with faint spots, a pale belly, and
    /// a tail whose tip is black all round.
    pub(crate) fn lynx_at(&self, p: &Place) -> Spot {
        let q = p.q;
        let y = q.y + p.w * 0.012;
        let grit = noise(q / 0.0016, self.seed + 4);
        let tuft = 0.16 * noise(vec3(q.x, q.y, 0.35 * q.z) * 170.0, self.seed + 3) + 0.10 * noise(q * 23.0, self.seed + 6);
        let mut c = self.frost(tuft, grit) * (1.0 + 0.25 * p.mottle);
        let limb = p.on >= bone::LEGS;
        let buff = vec3(0.410, 0.292, 0.190);
        let white = vec3(0.560, 0.500, 0.425);
        // Guard hairs measure 50 to 55 mm on the back and 60 to 70 on the belly
        // (Adorjan and Kolenosky, in Alaska Fur ID); those of the neck and the
        // legs are the outline of photographs less the bare body.
        let mm = 0.001 / crate::lynx::SIZE;
        let mut hair = if p.on == bone::NECK || p.on == bone::NAPE { 50.0 + 22.0 * smooth(0.2, -0.7, p.under) } else { 52.0 - 26.0 * smooth(0.190, 0.250, q.z) * smooth(0.36, 0.42, q.y) } * mm;
        if crate::cats::in_tail(p.on) {
            // Black from the middle to the end.
            blend(&mut c, buff, 0.5);
            blend(&mut c, BLACK * 1.3, smooth(0.462, 0.442, y));
            return Spot { colour: c, hair: 34.0 * mm, rough: 0.66 };
        }
        // Buff over the rump.
        blend(&mut c, buff, 0.22 * smooth(-0.250, -0.315, q.z + 0.3 * p.w * 0.05));
        // Darker along the back.
        let dark = c * 0.62;
        blend(&mut c, dark, smooth(0.50, 0.58, y) * 0.55);
        if limb {
            // The top of the thigh and the shoulder lie in the coat of the trunk.
            blend(&mut c, buff, 0.16 * smooth(0.40, 0.22, y));
            blend(&mut c, white, smooth(0.10, 0.70, p.inside) * smooth(0.06, 0.12, q.y) * smooth(0.42, 0.34, y) * 0.55);
            let spot = noise(q * vec3(46.0, 58.0, 46.0), self.seed + 9);
            blend(&mut c, BLACK * 2.4, smooth(0.20, 0.44, spot + 0.15 * tuft) * 0.34);
            hair = (30.0 + 20.0 * smooth(0.16, 0.42, q.y) - 3.0 * smooth(0.10, 0.06, q.y)) * mm;
            // The leg runs into the paw without a cuff (photographs from the side
            // and the front): its hair gets shorter all the way down, and the
            // paw's is not much shorter than that.
            hair -= mm * (9.0 * smooth(0.300, 0.120, q.y) + 7.0 * smooth(0.080, 0.036, q.y) - 2.0 * smooth(0.028, 0.014, q.y));
            // Closer behind the forearm down to the bone behind the wrist: else
            // it hangs over that bone and ends in a step.
            let behind = smooth(136.0, 112.0, q.z / mm) * smooth(0.0, 40.0, q.z / mm);
            hair -= 11.0 * mm * behind * smooth(240.0, 125.0, q.y / mm) * smooth(40.0, 75.0, q.y / mm);
            // Short over the front of the hock, or it would hang there like a cuff.
            hair -= 15.0 * mm * smooth(0.135, 0.165, q.y) * smooth(0.300, 0.215, q.y) * smooth(-0.305, -0.275, q.z) * smooth(0.0, -0.05, q.z);
            // Long behind the knee and down to the hock.
            hair += 12.0 * mm * smooth(0.165, 0.215, q.y) * smooth(0.36, 0.28, q.y) * smooth(-0.19, -0.23, q.z);
        } else {
            blend(&mut c, white, smooth(0.345, 0.295, y) * 0.85);
            blend(&mut c, white, smooth(0.20, 0.80, p.under) * smooth(0.10, 0.20, q.z) * 0.45);
            hair += 13.0 * mm * smooth(0.40, 0.34, q.y);
        }
        Spot { colour: c * vec3(0.88, 0.83, 0.77), hair, rough: 0.66 }
    }
}
