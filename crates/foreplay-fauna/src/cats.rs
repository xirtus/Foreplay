//! The cats: one body and one head, drawn from measurements, and each cat a
//! set of them. The parts are always the same and in the same order, so that
//! two cats can be mixed by going part of the way from one to the other.
//!
//! Faces are points marked on photographs of each kind (six to eight of them,
//! from the front and from the side) and solved for one shape in millimetres.

use crate::cat_coat::Cat;
use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Bone, Flesh, Gait, Plan, bone, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// Places on a face over its fur, in millimetres: out from the middle, ahead
/// of the front teeth and up from the line of the teeth.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Face {
    pub tip: [f32; 3],
    /// Top and bottom of the bare nose, and its outer corner.
    pub nose: [[f32; 3]; 2],
    pub wing: [f32; 3],
    pub iris: [f32; 3],
    /// The corner of the eye at the nose, and the outer one.
    pub slit: [[f32; 3]; 2],
    pub lip: [f32; 3],
    pub corner: [f32; 3],
    pub chin: [f32; 3],
    /// Where the forehead turns up from the bridge, and the top of the head.
    pub brow: [f32; 3],
    pub crown: [f32; 3],
    /// Where the pads of the whiskers and the cheeks reach furthest out.
    pub pad: [f32; 3],
    pub cheek: [f32; 3],
    /// Lowest and furthest back of the jaw.
    pub jaw: [f32; 3],
    /// Middle of the root of the ear, and its tip.
    pub ear: [[f32; 3]; 2],
    /// Width of the ear in ear lengths, and how far round it closes.
    pub cup: [f32; 2],
    /// How far the coat stands off on the cheeks.
    pub fur: f32,
    /// Radius of the eyeball.
    pub ball: f32,
}

impl Face {
    /// The flesh under those places.
    fn rows(&self) -> Vec<Row> {
        let [_, back, top] = self.crown;
        let [_, brow, high] = self.brow;
        let [eye, deep, level] = self.iris;
        let [cheek, side, mid] = self.cheek;
        let [pad, pads, low] = self.pad;
        let [jaw, gone, floor] = self.jaw;
        let [_, front, over] = self.nose[0];
        let f = self.fur;
        let k = eye / 37.0;
        // Radius of the brain case, and what the forehead has under its top.
        let case = 0.50 * (top - f * 0.5 - floor * 0.4);
        let fore = 26.0 * k;
        vec![
            // The brain case under the temple muscles, and the forehead.
            (Mid(HEAD), [0.0, back - 12.0 * k, top - 0.5 * f - case], [0.0, 0.55 * back + 0.45 * brow, top - 0.4 * f - case * 0.98], case, case * 0.96, 0.98, 20.0 * k),
            (Mid(HEAD), [0.0, 0.5 * (back + brow), top - 4.0 * k - fore], [0.0, brow - 14.0 * k, high + 3.0 * k - fore * 0.8], fore, fore * 0.8, 1.55, 20.0 * k),
            // Brows, well behind the front of the eye.
            (Side(HEAD), [0.66 * eye, deep - 11.0 * k, level + 17.0 * k], [1.30 * eye, deep - 40.0 * k, level + 15.0 * k], 9.0 * k, 12.0 * k, 1.0, 14.0 * k),
            // The bridge, flat on top and a little arched, and the short deep
            // muzzle under it.
            (Mid(HEAD), [0.0, brow - 4.0 * k, high - 19.0 * k], [0.0, 0.5 * (deep + front) - 12.0 * k, 0.5 * (level + over) + 1.0 * k], 18.0 * k, 16.0 * k, 1.08, 12.0 * k),
            (Mid(HEAD), [0.0, 0.5 * (deep + front) - 12.0 * k, 0.5 * (level + over) + 1.0 * k], [0.0, front - 13.0 * k, over - 14.0 * k], 16.0 * k, 15.0 * k, 1.20, 10.0 * k),
            (Mid(HEAD), [0.0, deep - 14.0 * k, 0.42 * level], [0.0, front - 21.0 * k, 0.5 * over + 4.0 * k], 28.0 * k, 16.0 * k, 1.30, 10.0 * k),
            // The pads the whiskers grow from.
            (Side(HEAD), [0.40 * pad, self.lip[1] - 14.5 * k, low + 3.0 * k], [pad - 17.5 * k, pads, low + 1.0 * k], 16.0 * k, 17.5 * k, 1.0, 3.0 * k),
            (Side(HEAD), [pad - 16.5 * k, pads, low + 1.0 * k], [pad - 14.0 * k, pads - 32.0 * k, low + 7.0 * k], 16.5 * k, 19.0 * k, 1.0, 14.0 * k),
            // A firm chin, and the lower jaw to its angle.
            (Mid(HEAD), [0.0, self.chin[1] + 8.0 * k, self.chin[2] + 13.0 * k], [0.0, self.chin[1] - 42.0 * k, self.chin[2] + 18.0 * k], 11.0 * k, 17.0 * k, 1.60, 3.0 * k),
            (Side(HEAD), [0.36 * jaw, self.chin[1] - 26.0 * k, self.chin[2] + 20.0 * k], [jaw - 24.0 * k, gone, floor + 24.0 * k], 16.0 * k, 24.0 * k - 0.3 * f, 1.0, 20.0 * k),
            // Cheekbones from under the eye to the ear, and the muscle below.
            (Side(HEAD), [1.02 * eye, deep - 14.0 * k, 0.50 * level], [cheek - 24.0 * k, side + 12.0 * k, mid + 10.0 * k], 15.0 * k, 23.0 * k - 0.5 * f, 1.0, 20.0 * k),
            (Side(HEAD), [cheek - 24.0 * k, side + 12.0 * k, mid + 10.0 * k], [cheek - 28.0 * k, back + 8.0 * k, mid + 20.0 * k], 23.0 * k - 0.5 * f, 27.0 * k - 0.5 * f, 1.0, 20.0 * k),
            (Side(HEAD), [cheek - 38.0 * k, side, mid - 14.0 * k], [jaw - 24.0 * k, gone - 18.0 * k, floor + 30.0 * k], 30.0 * k - 0.6 * f, 28.0 * k - 0.6 * f, 1.0, 24.0 * k),
            // Between the pads and the jaw muscle.
            (Side(HEAD), [0.85 * eye, deep, 0.30 * level], [cheek - 41.0 * k, side + 22.0 * k, 0.34 * mid], 21.0 * k, 26.0 * k, 1.0, 18.0 * k),
            // The bare nose, broader than it is high.
            (Mid(HEAD), [0.0, front - 10.0 * k, over - 11.0 * k], [0.0, self.tip[1] - 9.0 * k, self.tip[2] - 3.5 * k], 11.0 * k, 9.5 * k, 2.0, 6.0 * k),
            (Mid(HEAD), [0.0, front - 10.0 * k, over - 19.0 * k], [0.0, self.nose[1][1] - 7.0 * k, self.nose[1][2] + 7.0 * k], 9.0 * k, 7.0 * k, 1.1, 5.0 * k),
        ]
    }
}

/// The body of a cat, in metres as it is drawn: about 70 cm at the shoulder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Build {
    /// Length of the legs, of the trunk, how deep and how wide it is, against
    /// those of a mountain lion.
    pub leg: f32,
    pub long: f32,
    pub deep: f32,
    pub wide: f32,
    /// Thickness of the neck, of the legs, and breadth of the paws.
    pub neck: f32,
    pub limb: f32,
    pub paw: f32,
    /// How much higher it stands behind.
    pub rump: f32,
    /// Where the nose is carried, up and ahead, and how far it points down.
    pub nose: [f32; 2],
    pub lean: f32,
    /// How much slack skin hangs at the belly.
    pub slack: f32,
    /// Length of the tail and its radius at the root.
    pub tail: [f32; 2],
}

pub(crate) const PUMA: Face = Face {
    tip: [0.0, 14.0, 26.0],
    nose: [[0.0, 3.0, 32.0], [0.0, 5.0, 11.0]],
    wing: [19.0, 0.0, 28.0],
    iris: [37.0, -78.0, 71.0],
    slit: [[24.0, -61.0, 63.0], [51.0, -92.0, 76.0]],
    lip: [0.0, 5.0, 2.0],
    corner: [29.0, -52.0, -9.0],
    chin: [0.0, -20.0, -29.0],
    brow: [0.0, -92.0, 103.0],
    crown: [0.0, -168.0, 130.0],
    pad: [43.0, -30.0, 8.0],
    cheek: [77.0, -138.0, 50.0],
    jaw: [52.0, -122.0, -22.0],
    ear: [[53.0, -186.0, 102.0], [87.0, -200.0, 178.0]],
    cup: [0.36, 2.35],
    fur: 8.0,
    ball: 15.0,
};

const PUMA_BUILD: Build = Build {
    leg: 1.0,
    long: 1.0,
    deep: 1.0,
    wide: 1.0,
    neck: 1.0,
    limb: 1.0,
    paw: 1.0,
    rump: 0.0,
    nose: [0.690, 0.745],
    lean: 0.08,
    slack: 1.0,
    tail: [0.78, 0.034],
};

/// Flesh of the trunk and the legs.
#[rustfmt::skip]
const FLESH: &[Row] = &[
    (Mid(CHEST), [0.0, 0.510, 0.290], [0.0, 0.512, 0.030], 0.142, 0.150, 0.76, 0.08),
    (Mid(CHEST), [0.0, 0.632, 0.230], [0.0, 0.632, 0.000], 0.056, 0.056, 0.95, 0.09),
    (Mid(CHEST), [0.0, 0.505, 0.370], [0.0, 0.450, 0.210], 0.098, 0.090, 0.95, 0.10),
    (Mid(LOIN), [0.0, 0.512, 0.030], [0.0, 0.565, -0.250], 0.150, 0.116, 0.82, 0.05),
    (Mid(LOIN), [0.0, 0.630, 0.000], [0.0, 0.658, -0.250], 0.056, 0.064, 1.15, 0.08),
    (Mid(PELVIS), [0.0, 0.565, -0.250], [0.0, 0.575, -0.395], 0.118, 0.104, 0.98, 0.05),
    (Mid(PELVIS), [0.0, 0.640, -0.250], [0.0, 0.605, -0.415], 0.082, 0.070, 1.15, 0.08),
    // The muscles of the shoulder and the thigh, over the blade and the hip.
    (Fore(0), [0.050, 0.645, 0.165], [0.082, 0.500, 0.300], 0.058, 0.070, 0.62, 0.08),
    (Fore(0), [0.070, 0.545, 0.150], [0.092, 0.415, 0.225], 0.066, 0.058, 0.68, 0.07),
    (Fore(1), [0.085, 0.490, 0.310], [0.093, 0.385, 0.250], 0.060, 0.054, 0.84, 0.07),
    (Fore(2), [0.093, 0.395, 0.245], [0.090, 0.270, 0.280], 0.053, 0.044, 0.92, 0.06),
    (Fore(2), [0.090, 0.270, 0.280], [0.086, 0.140, 0.300], 0.043, 0.036, 1.00, 0.01),
    (Fore(3), [0.086, 0.140, 0.300], [0.084, 0.052, 0.322], 0.037, 0.034, 1.12, 0.01),
    (Hind(1), [0.066, 0.585, -0.310], [0.096, 0.420, -0.250], 0.112, 0.080, 0.70, 0.08),
    (Hind(1), [0.070, 0.540, -0.395], [0.094, 0.390, -0.345], 0.086, 0.062, 0.76, 0.09),
    (Hind(2), [0.098, 0.405, -0.255], [0.092, 0.300, -0.385], 0.064, 0.044, 0.86, 0.07),
    (Hind(2), [0.092, 0.300, -0.385], [0.088, 0.205, -0.468], 0.042, 0.034, 0.92, 0.01),
    (Hind(3), [0.088, 0.212, -0.484], [0.086, 0.125, -0.440], 0.031, 0.030, 0.95, 0.02),
    (Hind(3), [0.088, 0.205, -0.464], [0.086, 0.052, -0.402], 0.034, 0.033, 1.10, 0.01),
];

/// Lowest place of the trunk that legs may grow longer under.
const ELBOW: f32 = 0.385;

impl Build {
    /// Where a place on the mountain lion is on this cat.
    fn at(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let y = if y < ELBOW { y * self.leg } else { ELBOW * self.leg + (y - ELBOW) * self.deep };
        let behind = (0.5 - z * 1.6).clamp(0.0, 1.0);
        [x * self.wide, y * (1.0 + self.rump * behind), z * self.long]
    }

    fn rows(&self) -> Vec<Row> {
        let one = |&(on, a, b, ra, rb, wide, soft): &Row| {
            let (thick, wide) = match on {
                Mid(_) | Side(_) => (self.deep, wide * self.wide / self.deep),
                Fore(0) | Hind(1) => (0.5 * (self.deep + self.limb), wide),
                Fore(_) | Hind(_) => (self.limb, wide),
            };
            (on, self.at(a), self.at(b), ra * thick, rb * thick, wide, soft)
        };
        FLESH.iter().map(one).collect()
    }

    /// The middle of the tail from its root to its tip: down behind the legs,
    /// then up again at the end.
    fn tail(&self) -> [Vec3; 7] {
        let root = Vec3::from_array(self.at([0.0, 0.622, -0.440]));
        // Which way each sixth of it goes, in radians below the level.
        let ways = [0.55f32, 1.05, 1.22, 1.05, 0.55, 0.05];
        let mut all = [root; 7];
        for (i, way) in ways.into_iter().enumerate() {
            all[i + 1] = all[i] + vec3(0.0, -way.sin(), -way.cos()) * self.tail[0] / 6.0;
        }
        all
    }
}

/// What else tells one cat from another.
struct Kind {
    name: &'static str,
    who: Cat,
    sight: AnimalEye,
    face: Face,
    build: Build,
    /// Metres at the shoulder over what it is drawn at.
    size: f32,
    /// Kilograms at that size.
    mass: f32,
    /// How clearly its muscles show.
    lean: f32,
}

impl Plan {
    /// A mountain lion, the cat that hunts deer.
    pub fn puma(seed: u64) -> Self {
        Self::cat(
            seed,
            &Kind {
                name: "mountain lion",
                who: Cat::Puma,
                sight: AnimalEye::Puma,
                face: PUMA,
                build: PUMA_BUILD,
                size: 1.0,
                mass: 62.0,
                lean: 0.34,
            },
        )
    }

    fn cat(seed: u64, c: &Kind) -> Self {
        let (f, b) = (&c.face, &c.build);
        // The face in millimetres, carried by an animal drawn at one size.
        let skull = Skull { rows: &[], big: 0.001 / c.size, tip: [f.tip[1], f.tip[2]], nose: b.nose, lean: b.lean };
        let mm = 0.001 / c.size;
        let poll = skull.at([0.0, f.crown[1] - 14.0, 0.55 * f.crown[2]]);
        let chest = b.at([0.0, 0.590, 0.300]);
        let nape = |t: f32, up: f32| [0.0, chest[1] + (poll[1] - chest[1]) * t + up, chest[2] + (poll[2] - chest[2]) * t];
        let mid = nape(0.52, 0.004);
        let mut flesh = b.rows();
        for (on, p, q, ra, rb, wide, soft) in [
            (Mid(CHEST), b.at([0.0, 0.555, 0.250]), nape(0.30, -0.024), 0.122, 0.106, 0.78, 0.08),
            (Mid(NECK), nape(0.28, -0.024), nape(0.62, -0.026), 0.104, 0.090, 0.78, 0.06),
            (Mid(NAPE), nape(0.62, -0.026), nape(0.98, -0.010), 0.090, 0.076, 0.84, 0.05),
        ] {
            flesh.push((on, p, q, ra * b.neck, rb * b.neck, wide, soft));
        }
        // Loose skin under the belly.
        let sag = 0.052 * b.slack * b.deep;
        flesh.push((Mid(LOIN), b.at([0.0, 0.418, -0.020]), b.at([0.0, 0.452, -0.190]), sag, sag * 0.7, 1.0, 0.09));
        let set = |&(on, p, q, ra, rb, wide, soft): &Row| (on, skull.at(p), skull.at(q), ra * mm, rb * mm, wide, soft * mm);
        flesh.extend(f.rows().iter().map(set));
        let tail = b.tail();
        let gaze = [0.40, 0.05, 0.91];
        let far = 1.6 * f.ball;
        let eye = [f.iris[0] - gaze[0] * far, f.iris[1] - gaze[2] * far, f.iris[2] - gaze[1] * far];
        let mut plan = Self::pawed(
            seed,
            Sheet {
                name: c.name,
                coat: Wild::Cat(c.who),
                sight: c.sight,
                spine: [b.at([0.0, 0.655, -0.250]), b.at([0.0, 0.624, 0.010]), chest, mid, poll, skull.at(f.tip)],
                rump: b.at([0.0, 0.615, -0.425]),
                ear: f.ear.map(|p| skull.at(p)),
                ear_cup: f.cup,
                tail: [tail[0].into(), tail[1].into()],
                fore: [
                    b.at([0.044, 0.672, 0.150]),
                    b.at([0.084, 0.495, 0.335]),
                    b.at([0.095, 0.372, 0.235]),
                    b.at([0.086, 0.140, 0.300]),
                    b.at([0.084, 0.046, 0.326]),
                    b.at([0.084, 0.0, 0.416]),
                ],
                hind: [
                    b.at([0.064, 0.590, -0.365]),
                    b.at([0.100, 0.408, -0.225]),
                    b.at([0.088, 0.205, -0.474]),
                    b.at([0.086, 0.044, -0.398]),
                    b.at([0.086, 0.0, -0.312]),
                ],
                sole: false,
                paws: [
                    Paw { toes: 4, wide: 0.104 * b.paw, toe: 0.0170 * b.paw, claw: 0.0 },
                    Paw { toes: 4, wide: 0.092 * b.paw, toe: 0.0158 * b.paw, claw: 0.0 },
                ],
                flesh: &[],
                head: flesh,
                mouth: skull.at([0.0, f.lip[1] - 14.0, f.lip[2] - 6.0]),
                nostril: (skull.at([0.66 * f.wing[0], f.wing[1] + 4.0, 0.45 * f.wing[2] + 0.55 * f.nose[1][2]]), 0.14 * f.wing[0] * mm),
                lips: (
                    [skull.at([0.0, f.lip[1] - 14.0, f.lip[2] - 4.0]), skull.at([0.0, f.corner[1], f.corner[2] + 1.0])],
                    0.0014 / c.size * f.iris[0] / 37.0,
                ),
                eye: skull.at(eye),
                eye_radius: f.ball * mm,
                gaze,
                mass: c.mass / c.size.powi(3),
                lean: c.lean,
                ribs: 13,
                whiskers: (skull.at([0.0, f.pad[1] + 8.0, f.pad[2]]), 3.0 * f.pad[0] * mm),
                easy: [0.16, 0.06, -0.12],
                graze: [1.10, 0.60, -0.70],
                bow: 3.2,
                flag: 0.35,
                gaits: gaits(),
                size: c.size,
            },
        );
        plan.long_tail(&tail, b.tail[1]);
        plan
    }

    /// The bones and flesh of a tail that bends in more than one place. The
    /// first bone is [`bone::TAIL`]; the others come after the legs.
    fn long_tail(&mut self, line: &[Vec3], root: f32) {
        let k = self.skin.size;
        let mut on = TAIL;
        let n = line.len() - 1;
        for (i, w) in line.windows(2).enumerate() {
            let [a, b] = [w[0] * k, w[1] * k];
            if i > 0 {
                self.bones.push(Bone { parent: Some(on), head: a, tail: b });
                on = self.bones.len() - 1;
            }
            let r = |t: f32| root * k * (1.0 - 0.36 * t / n as f32);
            self.flesh.push(Flesh { bone: on, a, b, ra: r(i as f32), rb: r(i as f32 + 1.0), wide: 1.0, soft: 0.02 * k });
        }
    }

    /// The bones of a long tail after the first.
    pub(crate) fn tail_bones(&self) -> std::ops::Range<usize> {
        self.legs[3].foot + 1..self.bones.len()
    }
}

/// How a big cat goes: a long loose walk, a short trot, and leaps in which the
/// back does half of the work.
fn gaits() -> Vec<Gait> {
    let walk = Gait {
        name: "walk",
        from: 0.0,
        lands: [0.20, 0.70, 0.0, 0.5],
        duty: 0.66,
        lift: 0.08,
        bob: [0.007, 2.0, 0.32],
        rock: [-0.010, 2.0, 0.05],
        arch: [0.0, 0.0],
        sway: 0.034,
        rush: 0.0,
        stride: 1.06,
        tip: 0.9,
    };
    vec![
        walk,
        Gait {
            name: "trot",
            from: 0.55,
            lands: [0.5, 1.0, 0.0, 0.5],
            duty: 0.45,
            lift: 0.12,
            bob: [0.018, 2.0, 0.21],
            rock: [0.0, 2.0, 0.0],
            sway: 0.0,
            rush: 0.05,
            stride: 1.0,
            ..walk
        },
        Gait {
            name: "bound",
            from: 1.9,
            lands: [0.46, 0.56, 0.08, 0.0],
            duty: 0.23,
            lift: 0.20,
            bob: [0.045, 1.0, 0.34],
            rock: [0.080, 1.0, 0.10],
            arch: [0.42, 0.93],
            sway: 0.0,
            rush: 0.8,
            stride: 1.0,
            ..walk
        },
    ]
}

/// Whether a bone is one of a tail, for the coat.
pub(crate) fn in_tail(on: usize) -> bool {
    on == bone::TAIL || on > bone::LEGS + 17
}
