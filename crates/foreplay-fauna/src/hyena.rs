//! The spotted hyena: high withers on a neck as thick as its head, a back that
//! falls away to low hips, round ears, and the jaw muscles that crack bones.
//!
//! The head is solved from the same marks on six photographs
//! (`tools/marks/hyena.json`; iNaturalist, only looked at). How long the head is
//! beside the body, 262 mm from nose to crown, follows the skull: a female's is
//! 26 cm long (USNM 164506, CT scan at
//! https://digimorph.geo.utexas.edu/specimens/Crocuta_crocuta/female/), and a
//! big one's 28 to 29 fills this head.

use crate::cat_coat::cell;
use crate::coat::{Skin, Spot, noise, smooth};
use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Bone, Lock, Plan, bone::*, dice};
use crate::wild_coat::{BARE, Place, Wild, blend};
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// Millimetres of the solved head: out, ahead, up.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00128,
    tip: [8.0, 31.0],
    nose: [0.660, 0.712],
    lean: 0.15,
    rows: &[
    // The brain case, and the crest the jaw muscles are tied to.
    (Mid(HEAD), [0.0, -182.0, 86.0], [0.0, -140.0, 92.0], 38.0, 37.0, 1.25, 26.0),
    (Mid(HEAD), [0.0, -190.0, 110.0], [0.0, -138.0, 109.0], 22.0, 23.0, 1.50, 22.0),
    // A broad domed forehead that runs into the bridge almost without a stop.
    (Mid(HEAD), [0.0, -138.0, 95.0], [0.0, -92.0, 76.0], 35.0, 28.0, 1.45, 24.0),
    (Side(HEAD), [22.0, -77.0, 67.0], [46.0, -95.0, 74.0], 10.0, 11.0, 1.00, 18.0),
    (Mid(HEAD), [0.0, -78.0, 66.5], [0.0, -20.0, 33.0], 25.0, 15.5, 1.32, 14.0),
    // The muzzle: short, blunt and as deep as it is broad.
    (Mid(HEAD), [0.0, -78.0, 44.0], [0.0, -28.0, 22.0], 28.0, 20.0, 1.10, 14.0),
    (Side(HEAD), [12.0, -24.0, 15.0], [17.0, -52.0, 23.0], 14.0, 15.5, 1.00, 10.0),
    (Side(HEAD), [17.0, -50.0, 22.5], [27.0, -92.0, 36.0], 15.5, 18.0, 1.00, 10.0),
    // The upper lips hang out over the teeth, as broad as the nose.
    (Mid(HEAD), [0.0, -25.0, 11.0], [0.0, -11.0, 13.5], 8.5, 7.5, 1.90, 6.0),
    (Side(HEAD), [18.0, -31.0, 13.0], [25.0, -60.0, 21.5], 8.5, 10.0, 1.00, 7.0),
    // From the muzzle back to the cheek without a step.
    (Side(HEAD), [21.0, -46.0, 32.0], [41.0, -92.0, 50.0], 12.0, 19.0, 1.00, 20.0),
    // Lower jaw: a strong chin, the body, the angle.
    (Mid(HEAD), [0.0, -36.0, -8.0], [0.0, -82.0, -2.0], 13.5, 17.0, 1.30, 6.0),
    (Side(HEAD), [13.0, -39.0, -4.5], [19.0, -72.0, 1.0], 9.5, 12.0, 1.00, 6.0),
    (Side(HEAD), [14.0, -72.0, 2.0], [38.0, -130.0, 30.0], 14.0, 23.0, 1.00, 18.0),
    // Cheekbones, the muscle that shuts the jaw, and the temples.
    (Side(HEAD), [40.0, -75.0, 44.0], [53.0, -122.0, 58.0], 14.0, 19.0, 1.00, 22.0),
    (Side(HEAD), [39.0, -120.0, 36.0], [38.0, -158.0, 46.0], 24.0, 26.0, 1.00, 22.0),
    (Side(HEAD), [36.0, -136.0, 86.0], [30.0, -178.0, 83.0], 27.0, 24.0, 1.00, 24.0),
    (Side(HEAD), [32.0, -182.0, 54.0], [32.0, -222.0, 42.0], 28.0, 31.0, 1.00, 26.0),
    // Root of the ear, and the throat.
    (Side(HEAD), [36.0, -188.0, 86.0], [42.0, -194.0, 92.0], 15.0, 9.0, 1.00, 22.0),
    (Mid(HEAD), [0.0, -98.0, 10.0], [0.0, -175.0, 30.0], 16.0, 28.0, 1.10, 22.0),
    // A big nose, round over each nostril.
    (Side(HEAD), [11.0, -14.0, 27.0], [11.5, -4.0, 26.5], 13.5, 12.5, 1.00, 5.0),
    (Mid(HEAD), [0.0, -16.0, 31.0], [0.0, -4.0, 30.0], 13.0, 10.5, 1.75, 8.0),
    (Mid(HEAD), [0.0, -18.0, 20.0], [0.0, -8.0, 20.0], 10.0, 8.5, 1.75, 6.0),
    // The wings that curl round them from the outside.
    (Side(HEAD), [20.5, -10.0, 31.0], [20.5, -6.0, 22.5], 4.0, 4.3, 1.00, 2.0),
    (Side(HEAD), [20.5, -6.0, 22.5], [13.0, -1.5, 14.5], 4.3, 4.3, 1.00, 2.5),
    ],
};

/// Metres, from a photograph of one that stands on short grass.
#[rustfmt::skip]
const FLESH: &[Row] = &[
    // A deep keg of a chest, its belly hardly tucked, on small hips.
    (Mid(CHEST), [0.000, 0.600, 0.268], [0.000, 0.580, 0.200], 0.103, 0.154, 0.71, 0.030),
    (Mid(CHEST), [0.000, 0.580, 0.200], [0.000, 0.562, 0.030], 0.154, 0.153, 0.75, 0.018),
    (Mid(LOIN), [0.000, 0.562, 0.030], [0.000, 0.550, -0.170], 0.153, 0.138, 0.79, 0.018),
    (Mid(PELVIS), [0.000, 0.550, -0.170], [0.000, 0.558, -0.320], 0.141, 0.109, 0.83, 0.018),
    (Mid(PELVIS), [0.000, 0.558, -0.320], [0.000, 0.560, -0.410], 0.109, 0.074, 0.90, 0.018),
    (Mid(PELVIS), [0.000, 0.480, -0.120], [0.000, 0.460, -0.280], 0.064, 0.060, 1.20, 0.042),
    // The withers, and the back that falls from them.
    (Mid(CHEST), [0.000, 0.730, 0.230], [0.000, 0.700, 0.020], 0.067, 0.064, 0.89, 0.042),
    (Mid(LOIN), [0.000, 0.700, 0.020], [0.000, 0.630, -0.290], 0.064, 0.057, 1.10, 0.030),
    // The bone of the tail; a brush hangs on it.
    (Mid(TAIL), [0.0, 0.612, -0.415], [0.0, 0.470, -0.485], 0.030, 0.022, 1.00, 0.05),
    (Mid(TAIL), [0.0, 0.470, -0.485], [0.0, 0.330, -0.505], 0.022, 0.010, 1.00, 0.004),
    // The neck, thick to the back of the skull.
    (Mid(CHEST), [0.000, 0.648, 0.240], [0.000, 0.700, 0.350], 0.133, 0.092, 0.75, 0.036),
    (Mid(NECK), [0.000, 0.700, 0.350], [0.000, 0.728, 0.410], 0.095, 0.076, 0.75, 0.024),
    (Mid(NAPE), [0.000, 0.728, 0.410], [0.000, 0.714, 0.462], 0.079, 0.069, 0.90, 0.018),
    (Mid(NAPE), [0.000, 0.690, 0.510], [0.000, 0.672, 0.420], 0.048, 0.061, 1.10, 0.030),
    // Long strong forelegs under a heavy shoulder.
    (Fore(0), [0.056, 0.720, 0.180], [0.084, 0.590, 0.275], 0.072, 0.070, 0.57, 0.055),
    (Fore(0), [0.074, 0.630, 0.150], [0.090, 0.480, 0.195], 0.070, 0.058, 0.61, 0.050),
    (Fore(1), [0.084, 0.570, 0.262], [0.090, 0.440, 0.200], 0.060, 0.047, 0.72, 0.054),
    (Fore(2), [0.090, 0.450, 0.195], [0.084, 0.310, 0.215], 0.046, 0.033, 0.84, 0.030),
    (Fore(2), [0.084, 0.310, 0.215], [0.080, 0.175, 0.232], 0.033, 0.026, 0.90, 0.004),
    (Fore(3), [0.080, 0.175, 0.232], [0.078, 0.050, 0.255], 0.030, 0.027, 1.00, 0.006),
    // Hind legs that stay bent.
    (Hind(1), [0.052, 0.560, -0.335], [0.074, 0.435, -0.290], 0.092, 0.062, 0.57, 0.055),
    (Hind(1), [0.060, 0.500, -0.385], [0.080, 0.385, -0.360], 0.067, 0.051, 0.61, 0.033),
    (Hind(1), [0.046, 0.510, -0.190], [0.070, 0.420, -0.262], 0.039, 0.038, 0.59, 0.055),
    (Hind(2), [0.082, 0.405, -0.292], [0.084, 0.290, -0.388], 0.053, 0.036, 0.70, 0.042),
    (Hind(2), [0.084, 0.290, -0.388], [0.082, 0.195, -0.462], 0.036, 0.025, 0.84, 0.003),
    (Hind(2), [0.085, 0.325, -0.432], [0.082, 0.205, -0.490], 0.015, 0.013, 0.80, 0.028),
    (Hind(3), [0.082, 0.202, -0.482], [0.080, 0.112, -0.452], 0.026, 0.024, 0.90, 0.02),
    (Hind(3), [0.082, 0.195, -0.464], [0.080, 0.048, -0.425], 0.028, 0.025, 1.00, 0.006),
];

/// Locks of the brush on its tail; those of the mane come after them.
const BRUSH: u64 = 520;
const MANE: u64 = 1300;

/// How far down the mane a lock stands: 0 between the ears, 1 behind the withers.
pub(crate) fn mane(id: u64) -> Option<f32> {
    (id >= BRUSH).then(|| (id - BRUSH) as f32 / MANE as f32)
}

fn hair(seed: u64) -> Vec<Lock> {
    let own = |k: u64| dice(seed + 17, k);
    let mut all = Vec::new();
    for i in 0..BRUSH {
        let (a, t) = (own(i) * std::f32::consts::TAU, own(1000 + i));
        all.push(Lock {
            bone: TAIL,
            root: vec3(
                a.cos() * 0.012,
                0.500 - 0.170 * t,
                -0.474 - 0.030 * t + a.sin() * 0.010,
            ),
            way: vec3(a.cos() * 0.40, -1.0, a.sin() * 0.40 - 0.10),
            long: 0.08 + 0.10 * own(2000 + i),
            wide: 0.004,
        });
    }
    // Height and place of the ridge it grows on.
    let crown = SKULL.at([0.0, -196.0, 134.0]);
    let ridge = [
        [crown[1], crown[2]],
        [0.838, 0.455],
        [0.822, 0.380],
        [0.805, 0.300],
        [0.790, 0.210],
        [0.768, 0.100],
    ];
    for i in 0..MANE {
        let u = i as f32 / MANE as f32;
        let t = u * (ridge.len() - 1) as f32;
        let (k, f) = (t as usize, t.fract());
        let at = |n: usize| ridge[k][n] + (ridge[k + 1][n] - ridge[k][n]) * f;
        let x = own(4000 + i) - 0.5;
        let bone = match at(1) {
            z if z > 0.490 => HEAD,
            z if z > 0.425 => NAPE,
            z if z > 0.330 => NECK,
            _ => CHEST,
        };
        all.push(Lock {
            bone,
            root: vec3(x * 0.050, at(0) - 0.012 - 0.35 * (x * 0.050).abs(), at(1)),
            way: vec3(0.55 * x + 0.7 * (own(6000 + i) - 0.5), 0.62, -0.80),
            long: (0.080 + 0.070 * (1.0 - (2.0 * u - 1.0).powi(2))) * (0.6 + 0.7 * own(8000 + i))
                * (0.24 + 0.76 * (u / 0.22).min(1.0)),
            wide: 0.0032,
        });
    }
    all
}

impl Plan {
    /// A grown spotted hyena.
    pub fn hyena(seed: u64) -> Self {
        let wolf = crate::wolf::sheet(false);
        let mut plan = Self::pawed(
            seed,
            Sheet {
                name: "spotted hyena",
                coat: Wild::Hyena,
                sight: AnimalEye::Hyena,
                spine: [
                    [0.0, 0.640, -0.270],
                    [0.0, 0.705, 0.010],
                    [0.0, 0.725, 0.300],
                    [0.0, 0.760, 0.390],
                    [0.0, 0.772, 0.480],
                    [0.0, SKULL.nose[0], SKULL.nose[1]],
                ],
                rump: [0.0, 0.600, -0.410],
                ear: [
                    SKULL.at([63.0, -168.0, 90.0]),
                    SKULL.at([75.0, -184.0, 172.0]),
                ],
                ear_cup: [0.70, 0.30],
                tail: [[0.0, 0.612, -0.415], [0.0, 0.330, -0.505]],
                fore: [
                    [0.044, 0.785, 0.150],
                    [0.084, 0.580, 0.300],
                    [0.092, 0.430, 0.180],
                    [0.080, 0.175, 0.232],
                    [0.078, 0.044, 0.258],
                    [0.078, 0.0, 0.335],
                ],
                hind: [
                    [0.062, 0.575, -0.360],
                    [0.090, 0.395, -0.255],
                    [0.082, 0.195, -0.470],
                    [0.080, 0.042, -0.420],
                    [0.080, 0.0, -0.345],
                ],
                paws: [
                    Paw {
                        toes: 4,
                        wide: 0.096,
                        toe: 0.0145,
                        claw: 0.020,
                    },
                    Paw {
                        toes: 4,
                        wide: 0.082,
                        toe: 0.0130,
                        claw: 0.018,
                    },
                ],
                flesh: FLESH,
                head: SKULL.head(),
                mouth: SKULL.at([0.0, -24.0, 4.0]),
                nostril: (SKULL.at([12.4, 5.0, 23.0]), 0.0061),
                lips: (
                    [SKULL.at([0.0, -30.0, 5.0]), SKULL.at([0.0, -84.0, 22.0])],
                    0.0020,
                ),
                eye: SKULL.at([36.5, -80.0, 68.5]),
                eye_radius: 0.0150,
                gaze: [0.60, 0.04, 0.80],
                // Its short neck reaches the ground only when the forelegs bend.
                bow: 5.0,
                mass: 60.0,
                ribs: 15,
                whiskers: (SKULL.at([0.0, -38.0, 22.0]), 0.060),
                size: 1.0,
                ..wolf
            },
        );
        plan.locks = hair(seed);
        // The mane stands on the ridge of the neck and the back.
        for i in BRUSH as usize..plan.locks.len() {
            let mut root = plan.locks[i].root;
            root.y += 0.06;
            for _ in 0..60 {
                let far = plan.outside(root);
                if far < 0.0 {
                    break;
                }
                root.y -= (0.7 * far).max(0.002);
            }
            plan.locks[i].root.y = root.y - 0.008;
        }
        plan
    }
}

impl Skin {
    /// Sandy grey with brown spots that end at the knee; a black muzzle, a pale
    /// fleck over each eye, rust on the crown.
    pub(crate) fn hyena_at(&self, p: &Place, bones: &[Bone]) -> Spot {
        let m = SKULL.mm(p.q);
        let m = vec3(m.x.abs(), m.y, m.z);
        let bare = Self::hyena_nose(p, m);
        if p.on == HEAD && bare > 0.0 {
            let mut nose = Self::leather(p);
            nose.rough = 0.36;
            nose.colour = vec3(0.026, 0.026, 0.030) * (1.0 + p.mottle);
            return nose;
        }
        let sand = vec3(0.300, 0.222, 0.138).lerp(vec3(0.270, 0.190, 0.108), self.tint);
        let pale = vec3(0.440, 0.374, 0.288);
        let soot = vec3(0.030, 0.027, 0.028);
        let brown = vec3(0.060, 0.038, 0.026);
        let grey = vec3(0.282, 0.264, 0.240);
        // The neck is as grey as the head, and pale at the throat.
        let neck = smooth(0.24, 0.42, p.q.z);
        let mut c = sand.lerp(grey, 0.12 * neck) * (1.0 + p.mottle);
        let mut hair = 0.032;
        let (y, z) = (p.q.y, p.q.z);
        if p.on == HEAD {
            let w = 5.0 * p.w + 2.0 * noise(p.q * 160.0, self.seed + 4);
            c = grey * (1.0 + p.mottle);
            // Grizzled brow, warmer to the crown.
            let up = smooth(-90.0, -150.0, m.z + w) * smooth(70.0, 105.0, m.y + w);
            blend(
                &mut c,
                vec3(0.262, 0.165, 0.098),
                0.62 * up * smooth(84.0, 40.0, m.x),
            );
            // Paler cheeks and the side of the neck.
            blend(
                &mut c,
                vec3(0.330, 0.283, 0.222),
                0.70 * smooth(-95.0, -150.0, m.z + w) * smooth(60.0, 20.0, m.y),
            );
            // Tan at the sides.
            blend(&mut c, vec3(0.215, 0.155, 0.105), 0.72 * smooth(32.0, 58.0, m.x + w));
            // Into the coat of the neck without an edge.
            c = c.lerp(sand.lerp(grey, 0.12 * neck) * (1.0 + p.mottle), smooth(-150.0, -225.0, m.z + w));
            // The dark mask: all of the muzzle, up between the eyes and round them.
            let front = smooth(
                -104.0,
                -42.0,
                m.z - 0.10 * (m.x - 26.0).max(0.0) - 0.16 * (m.y - 40.0) + 0.55 * (16.0 - m.y).max(0.0) + 2.0 * w,
            );
            let eye = m.distance(vec3(39.0, 70.0, -78.0));
            let ring = smooth(31.0, 15.0, eye + 0.5 * w);
            blend(
                &mut c,
                vec3(0.125, 0.112, 0.104)
                    .lerp(vec3(0.052, 0.049, 0.050), smooth(-84.0, -30.0, m.z))
                    .lerp(vec3(0.026, 0.025, 0.027), smooth(-34.0, -12.0, m.z)) * (1.0 + 2.0 * p.mottle),
                0.92 * front.max(0.80 * ring),
            );
            // It runs on as a soft streak up the middle of the forehead.
            let streak = smooth(16.0, 3.0, m.x + 0.8 * w) * smooth(-165.0, -110.0, m.z + w);
            blend(
                &mut c,
                vec3(0.055, 0.045, 0.040),
                0.28 * streak * smooth(70.0, 84.0, m.y),
            );
            // A pale fleck over the inner half of the brow.
            let fleck = vec2((m.x - 42.0) / 24.0, (m.y - 92.0) / 8.0).length();
            blend(
                &mut c,
                vec3(0.290, 0.250, 0.205),
                0.30 * smooth(1.2, 0.4, fleck + 0.06 * w),
            );
            // Fine folds of loose skin fan out over the forehead.
            let way = 0.62 * m.x + 0.34 * (m.y - 0.4 * m.z) + 3.0 * noise(p.q * 40.0, self.seed + 12) + 0.6 * noise(p.q * 130.0, self.seed + 13);
            let folds = smooth(0.55, 0.95, way.sin()) * smooth(34.0, 20.0, m.x + w);
            c *= 1.0 - 0.72 * folds * smooth(-88.0, -104.0, m.z) * smooth(-172.0, -150.0, m.z) * smooth(80.0, 95.0, m.y);
            // A fold runs from the cheek down to the corner of the mouth, pale
            // outside and dark in its bed.
            let fold = m.x - 45.0 + 16.0 * smooth(24.0, -2.0, m.y) + 0.6 * w;
            let runs = smooth(-116.0, -100.0, m.z) * smooth(-34.0, -50.0, m.z) * smooth(62.0, 48.0, m.y) * smooth(-8.0, 2.0, m.y);
            blend(&mut c, vec3(0.330, 0.295, 0.250), 0.34 * runs * smooth(-3.0, 3.0, fold) * smooth(11.0, 4.0, fold));
            c *= 1.0 - 0.25 * runs * smooth(4.0, 0.4, (fold + 1.6).abs());
            let salt = noise(p.q * vec3(300.0, 300.0, 170.0), self.seed + 11);
            c *= 1.0 + 0.45 * salt * (1.0 - front);
            hair =
                0.0040 + 0.021 * smooth(-66.0, -190.0, m.z) + 0.009 * smooth(-105.0, -145.0, m.z) * smooth(84.0, 112.0, m.y);
            hair *= 0.50 + 0.50 * smooth(14.0, 34.0, eye);
            hair *= 0.35 + 0.65 * smooth(0.0, -5.0, bare);
            // Short round the root of the ear, which stands clear of it.
            hair *= 0.30 + 0.70 * smooth(26.0, 58.0, m.distance(vec3(66.0, 92.0, -180.0)));
            // The lips are black.
            let lip = (m.y - 5.0 + 0.31 * (m.z + 30.0)).abs();
            blend(
                &mut c,
                BARE * 0.8,
                0.9 * smooth(5.0, 2.0, lip) * smooth(-76.0, -64.0, m.z),
            );
            // The groove from the nose down to the lip.
            blend(
                &mut c,
                BARE * 0.4,
                0.9 * smooth(1.3, 0.3, m.x) * smooth(-26.0, -18.0, m.z) * smooth(20.0, 12.0, m.y),
            );
            return Spot {
                colour: c,
                hair,
                rough: 0.72,
            };
        }
        let limb = p.on >= LEGS;
        // The crown runs on over the poll without an edge.
        let crown = if limb {
            0.0
        } else {
            smooth(-262.0, -205.0, m.z) * smooth(40.0, 80.0, m.y)
        };
        blend(
            &mut c,
            vec3(0.165, 0.120, 0.082) * (1.0 + p.mottle),
            0.90 * crown,
        );
        // Longer and shaggy on the neck.
        if !limb {
            hair += 0.016 * smooth(0.16, 0.36, z);
        }
        hair -= 0.004 * crown;
        if !limb {
            hair *= 0.40 + 0.60 * smooth(26.0, 58.0, m.distance(vec3(66.0, 92.0, -180.0)));
        }
        blend(
            &mut c,
            pale,
            (0.45 + 0.30 * neck) * smooth(-0.20, 0.45, p.under) * f32::from(u8::from(!limb)),
        );
        // Rust along the back.
        blend(
            &mut c,
            vec3(0.300, 0.175, 0.090),
            0.45 * smooth(0.60, 0.72, y) * smooth(0.55, 0.95, p.top) * f32::from(u8::from(!limb)),
        );
        // Spots, each with its own outline, in loose rows; none on the throat.
        let bent = p.q
            + 0.016
                * vec3(
                    noise(p.q * 22.0, 5),
                    noise(p.q * 22.0, 6),
                    noise(p.q * 22.0, 7),
                );
        let (far, _, own) = cell(
            vec3(bent.x.abs(), bent.y * 0.86, bent.z + 1e-6),
            0.045,
            self.seed + 3,
        );
        let size = 0.31 + 0.20 * own;
        let on = smooth(0.36, 0.27, z) * (0.35 + 0.65 * smooth(0.16, 0.42, y));
        let edge =
            0.10 * noise(p.q * 70.0, self.seed + 8) + 0.07 * noise(p.q * 190.0, self.seed + 9);
        blend(
            &mut c,
            brown * (0.7 + 0.9 * own),
            (0.66 + 0.24 * own) * smooth(size + 0.09, size - 0.16, far + edge)
                * smooth(0.10, 0.45, on + 0.3 * (own - 0.5)),
        );
        if limb {
            // Grey brown below, dark on the feet.
            blend(
                &mut c,
                vec3(0.200, 0.150, 0.105) * (1.0 + p.mottle),
                0.70 * smooth(0.34, 0.16, y),
            );
            blend(
                &mut c,
                vec3(0.065, 0.047, 0.036),
                0.75 * smooth(0.12, 0.03, y),
            );
            hair = 0.009 + 0.010 * smooth(0.22, 0.50, y);
        }
        if p.on == TAIL {
            blend(&mut c, soot, smooth(0.35, 0.70, self.tail_way(p, bones)));
            hair = 0.024;
        }
        Spot {
            colour: c,
            hair,
            rough: 0.66,
        }
    }

    /// More than nothing on the bare skin of the nose, in millimetres.
    fn hyena_nose(p: &Place, m: Vec3) -> f32 {
        let half = 13.0 + 12.0 * smooth(8.0, 22.0, m.y);
        // Two round lobes, with a dip where the bridge runs in between them.
        let top = 42.0 - 0.055 * (m.x - 10.0).powi(2);
        (half - m.x - 0.5 * p.w)
            .min(m.z + 8.0 + 9.0 * smooth(16.0, 28.0, m.y) + 7.0 * smooth(30.0, 40.0, m.y) + 1.0 * p.w)
            .min(m.y - 9.5 + 1.2 * p.w)
            .min(top - m.y + 0.9 * p.w)
    }

    /// The black brush, and the mane that is rust at the neck and browner behind.
    pub(crate) fn hyena_lock(&self, tail: bool, id: u64) -> Spot {
        let own = dice(self.seed + 22, id);
        let colour = if tail {
            vec3(0.024, 0.019, 0.016) * (0.7 + 1.6 * own)
        } else {
            let u = mane(id).unwrap_or(0.0);
            vec3(0.262, 0.178, 0.105)
                .lerp(vec3(0.165, 0.112, 0.070), smooth(0.2, 0.9, u))
                .lerp(vec3(0.060, 0.038, 0.026), 0.75 * own * own)
        };
        Spot {
            colour,
            hair: 0.02,
            rough: 0.55,
        }
    }
}
