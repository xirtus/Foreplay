//! The North American elk: a bull in autumn, with his mane and six points a
//! side, and the cow without either.
//!
//! The legs are a white-tailed deer's at one and a half times the size. The
//! head is solved from sixteen photographs of living bulls
//! (`tools/marks/elk.json`), the trunk read off six side views.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::fox_coat::{along, stroke};
use crate::muscle::surface;
use crate::paws::{On, Row, Skull};
use crate::plan::{Flesh, Plan, bone, bone::*, dice, mirror};
use crate::wild_coat::{Place, Wild, blend};
use On::{Mid, Side};
use bevy_math::{Vec3, vec3};

const MM: f32 = 0.001;

/// Places in millimetres: out from the middle, ahead of the front teeth, up.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: MM,
    tip: [31.0, 51.0],
    nose: [1.460, 1.410],
    lean: 0.45,
    rows: &[
    // The braincase and the broad forehead between the eyes.
    (Mid(HEAD), [0.0, -375.0, 134.0], [0.0, -300.0, 133.0], 70.0, 66.0, 1.10, 30.0),
    (Mid(HEAD), [0.0, -322.0, 138.0], [0.0, -215.0, 103.0], 64.0, 50.0, 1.30, 30.0),
    // The long straight bridge.
    (Mid(HEAD), [0.0, -215.0, 103.0], [0.0, -70.0, 63.0], 50.0, 38.0, 0.98, 26.0),
    (Mid(HEAD), [0.0, -90.0, 48.0], [0.0, -5.0, 46.0], 46.0, 36.0, 1.16, 24.0),
    // Lips, wider than the bridge over them.
    (Side(HEAD), [27.0, -6.0, 37.0], [33.0, -70.0, 26.0], 27.0, 31.0, 1.0, 16.0),
    // The lower lip: a broad pale cushion that shows under the upper one.
    (Mid(HEAD), [0.0, -19.0, -7.0], [0.0, -82.0, -7.0], 17.0, 27.0, 2.0, 13.0),
    // The jaw, deep at the back where the cheek teeth grind.
    (Mid(HEAD), [0.0, -78.0, -4.0], [0.0, -225.0, -2.0], 27.0, 46.0, 1.00, 24.0),
    (Side(HEAD), [22.0, -150.0, 18.0], [46.0, -292.0, 12.0], 38.0, 62.0, 1.0, 34.0),
    (Side(HEAD), [26.0, -120.0, 44.0], [50.0, -262.0, 58.0], 35.0, 50.0, 1.0, 30.0),
    // The orbit stands out from the skull like a bracket.
    (Side(HEAD), [72.0, -232.0, 127.0], [89.0, -292.0, 141.0], 15.0, 24.0, 1.0, 22.0),
    (Side(HEAD), [57.0, -190.0, 78.0], [84.0, -302.0, 88.0], 23.0, 30.0, 1.0, 24.0),
    // The roots of ears and antlers.
    (Side(HEAD), [78.0, -385.0, 138.0], [102.0, -398.0, 150.0], 36.0, 31.0, 1.0, 20.0),
    (Side(HEAD), [64.0, -346.0, 180.0], [79.0, -364.0, 212.0], 27.0, 27.0, 1.0, 18.0),
    // The fur of the throat.
    (Mid(HEAD), [0.0, -262.0, -8.0], [0.0, -360.0, 22.0], 62.0, 78.0, 1.05, 34.0),
    // The broad nose.
    (Mid(HEAD), [0.0, 6.0, 64.0], [0.0, 10.0, 48.0], 21.0, 19.0, 1.75, 12.0),
    ],
};

/// The middle of the pupil on the skull, for the coat round the eye.
pub(crate) const PUPIL: Vec3 = Vec3::new(112.0, 114.0, -262.0);

/// Bone, from, to (up and ahead), the radius at both ends, width over depth,
/// softness; metres.
type Trunk = (usize, [f32; 2], [f32; 2], f32, f32, f32, f32);

#[rustfmt::skip]
const TRUNK: &[Trunk] = &[
    // A deep chest under high withers, and a level back.
    (CHEST, [1.020, 0.420], [1.000, 0.080], 0.265, 0.295, 0.80, 0.08),
    (CHEST, [1.290, 0.420], [1.275, 0.050], 0.135, 0.130, 0.74, 0.11),
    (CHEST, [1.350, 0.380], [1.325, 0.140], 0.105, 0.100, 0.70, 0.11),
    (CHEST, [1.020, 0.540], [0.860, 0.280], 0.150, 0.120, 0.85, 0.10),
    (LOIN, [1.015, 0.080], [1.060, -0.360], 0.278, 0.245, 0.86, 0.08),
    (LOIN, [1.288, 0.050], [1.284, -0.420], 0.135, 0.125, 0.95, 0.11),
    (PELVIS, [1.100, -0.340], [1.165, -0.660], 0.235, 0.190, 0.92, 0.10),
    (PELVIS, [1.232, -0.450], [1.200, -0.775], 0.122, 0.100, 1.05, 0.10),
    (TAIL, [1.300, -0.860], [1.180, -0.925], 0.042, 0.020, 1.20, 0.04),
];

/// The neck of a bull; a cow's is slimmer and has no mane under it.
#[rustfmt::skip]
const NECKS: &[Trunk] = &[
    (CHEST, [1.215, 0.330], [1.235, 0.610], 0.255, 0.250, 0.66, 0.13),
    (NECK, [1.235, 0.610], [1.435, 0.850], 0.250, 0.190, 0.70, 0.10),
    (NAPE, [1.435, 0.850], [1.620, 0.990], 0.190, 0.135, 0.78, 0.08),
];

#[rustfmt::skip]
const MANE: &[Trunk] = &[
    (CHEST, [1.060, 0.560], [1.110, 0.730], 0.160, 0.145, 0.85, 0.09),
    (NECK, [1.110, 0.730], [1.330, 0.950], 0.145, 0.125, 0.85, 0.07),
];

/// A smooth line through `p`, `n` steps to a piece, with its thickness.
pub(crate) fn curve(p: &[([f32; 3], f32)], n: usize) -> Vec<(Vec3, f32)> {
    let at = |i: isize| {
        let (a, r) = p[i.clamp(0, p.len() as isize - 1) as usize];
        (Vec3::from_array(a), r)
    };
    let mut line = Vec::new();
    for i in 0..p.len() as isize - 1 {
        let [a, b, c, d] = [-1, 0, 1, 2].map(|k| at(i + k));
        for k in 0..n {
            let t = k as f32 / n as f32;
            let q = 0.5
                * (2.0 * b.0
                    + (c.0 - a.0) * t
                    + (2.0 * a.0 - 5.0 * b.0 + 4.0 * c.0 - d.0) * t * t
                    + (3.0 * (b.0 - c.0) + d.0 - a.0) * t * t * t);
            line.push((q, b.1 + (c.1 - b.1) * t));
        }
    }
    line.push(at(p.len() as isize - 1));
    line
}

/// Points out, up and ahead of the root, with the radius of the beam there.
type Beam = [([f32; 3], f32)];
/// Where on the beam a tine begins, where it goes from there, its radius.
type Tine = (f32, [[f32; 3]; 3], f32);

/// A grown bull elk's: brow and bez tine over the face, trez halfway, the long
/// royal, and a fork at the end.
#[rustfmt::skip]
const BEAM: &Beam = &[
    ([-0.010, -0.034, 0.006], 0.026), ([-0.004, -0.010, 0.004], 0.027), ([-0.001, -0.003, 0.004], 0.041), ([0.003, 0.004, 0.003], 0.032), ([0.026, 0.050, -0.006], 0.029), ([0.105, 0.165, -0.085], 0.027),
    ([0.250, 0.300, -0.215], 0.025), ([0.420, 0.440, -0.335], 0.023), ([0.485, 0.665, -0.400], 0.020),
    ([0.480, 0.880, -0.440], 0.013), ([0.430, 1.050, -0.500], 0.004),
];
#[rustfmt::skip]
const TINES: &[Tine] = &[
    (4.00, [[0.085, 0.020, 0.125], [0.160, 0.070, 0.250], [0.180, 0.200, 0.330]], 0.018),
    (4.55, [[0.095, 0.010, 0.120], [0.165, 0.060, 0.235], [0.185, 0.190, 0.300]], 0.017),
    (6.10, [[0.055, 0.050, 0.110], [0.070, 0.150, 0.185], [0.045, 0.280, 0.200]], 0.015),
    (7.60, [[0.060, 0.090, 0.095], [0.075, 0.240, 0.150], [0.030, 0.430, 0.140]], 0.017),
    (8.70, [[0.035, 0.080, 0.070], [0.030, 0.180, 0.100], [0.000, 0.290, 0.090]], 0.013),
];

/// A red stag's, at an elk's size: 876 mm along the beam and 131 mm round it
/// above the bez tine are the means of 99 red deer (zenodo.org/records/18848660).
/// Seen from the front it leaves the head sideways and turns up like a lyre,
/// about one and a half times as wide as high, as on three stags photographed
/// from ahead (iNaturalist 64532082, 242951625 and 321792336, CC BY). How far
/// it leans back is read by eye. A crown of three points ends it, where an elk
/// has a fork.
#[rustfmt::skip]
const STAG_BEAM: &Beam = &[
    ([-0.010, -0.034, 0.006], 0.026), ([-0.004, -0.010, 0.004], 0.027), ([-0.001, -0.003, 0.004], 0.041), ([0.003, 0.004, 0.003], 0.032), ([0.045, 0.038, -0.010], 0.028), ([0.200, 0.100, -0.085], 0.026),
    ([0.365, 0.215, -0.165], 0.024), ([0.470, 0.400, -0.200], 0.022), ([0.490, 0.590, -0.185], 0.021),
    ([0.455, 0.725, -0.155], 0.013), ([0.390, 0.835, -0.130], 0.004),
];
#[rustfmt::skip]
const STAG_TINES: &[Tine] = &[
    (4.00, [[0.060, 0.000, 0.115], [0.105, 0.040, 0.235], [0.110, 0.165, 0.310]], 0.017),
    (4.65, [[0.060, 0.010, 0.080], [0.105, 0.055, 0.150], [0.115, 0.145, 0.185]], 0.013),
    (6.20, [[0.015, 0.045, 0.105], [0.015, 0.120, 0.180], [-0.010, 0.245, 0.205]], 0.015),
    (7.95, [[-0.015, 0.080, 0.075], [-0.035, 0.170, 0.120], [-0.075, 0.270, 0.120]], 0.015),
    (8.15, [[0.010, 0.075, -0.070], [0.010, 0.165, -0.125], [-0.015, 0.265, -0.135]], 0.014),
];

fn antlers(seed: u64, beam: &Beam, tines: &[Tine]) -> Vec<Vec<(Vec3, f32)>> {
    let root = Vec3::from_array(SKULL.at([81.0, -366.0, 212.0]));
    let mut all = Vec::new();
    for side in 0..2 {
        // No two sides are the same.
        let own = |k: u64| dice(seed + 300 + side, k) - 0.5;
        let turn = |p: Vec3| {
            let p = root + p * (1.0 + 0.08 * own(0)) + vec3(own(1), own(2), own(3)) * 0.10 * p.y;
            if side == 0 { p } else { mirror(p) }
        };
        let beam = curve(beam, 8);
        all.push(beam.iter().map(|&(p, r)| (turn(p), 1.12 * r)).collect());
        for (k, &(from, to, r)) in tines.iter().enumerate() {
            let i = (from * 8.0) as usize;
            let a = beam[i].0;
            let long = 1.0 + 0.24 * own(10 + k as u64);
            // A tine flares out where it leaves the beam.
            let out = |k: f32| (a + Vec3::from_array(to[0]) * long * k).to_array();
            let mut line = vec![
                (out(0.0), 0.88 * beam[i].1),
                (out(0.20), (1.70 * r).min(0.95 * beam[i].1)),
                (out(0.42), 1.22 * r),
            ];
            for (j, p) in to.iter().enumerate() {
                let q = a + Vec3::from_array(*p) * long;
                line.push((q.to_array(), r * [0.92, 0.72, 0.18][j]));
            }
            all.push(
                curve(&line, 6)
                    .into_iter()
                    .map(|(p, r)| (turn(p), 1.18 * r))
                    .collect(),
            );
        }
    }
    all
}

impl Plan {
    /// A bull elk in autumn: a metre and a half at the shoulder, with mane and
    /// antlers.
    pub fn elk(seed: u64) -> Self {
        Self::wapiti(seed, true)
    }

    /// The cow: smaller, slim in the neck, without antlers.
    pub fn elk_cow(seed: u64) -> Self {
        Self::wapiti(seed, false)
    }

    /// The European red stag, close kin of the elk and drawn on him: 1.17 m at
    /// the shoulder, with a crown on his antlers, longer hair under the throat
    /// and a plain red brown coat.
    pub fn stag(seed: u64) -> Self {
        let mut plan = Self::wapiti(seed, true);
        plan.name = "red stag";
        plan.antlers = antlers(seed, STAG_BEAM, STAG_TINES);
        plan.skin.wild = Some(Wild::Stag);
        let big = 0.95 + 0.10 * dice(seed, 3);
        for (p, r) in plan.antlers.iter_mut().flatten() {
            (*p, *r) = (*p * big, *r * big);
        }
        plan.scale(0.78);
        plan
    }

    fn wapiti(seed: u64, bull: bool) -> Self {
        let v = Vec3::from_array;
        let mut plan = Self::doe_in_her_coat(seed);
        plan.scale(1.5 / plan.skin.size);
        plan.name = if bull { "bull elk" } else { "cow elk" };
        for f in plan.flesh.iter_mut().filter(|f| f.bone >= LEGS) {
            // Heavier in the leg than a deer, most of all in thigh and forearm.
            // The croup stays level with the back.
            let stout = |y: f32| 1.26 + 0.12 * smooth(0.45, 0.80, y) - 0.20 * smooth(0.98, 1.18, y);
            let ham = |p: Vec3| {
                1.0 + 0.22
                    * smooth(-0.30, -0.45, p.z)
                    * smooth(0.42, 0.62, p.y)
                    * smooth(1.05, 0.90, p.y)
            };
            f.ra *= stout(f.a.y) * ham(f.a);
            f.rb *= stout(f.b.y) * ham(f.b);
        }
        plan.flesh.retain(|f| f.bone >= LEGS);

        let poll = v(SKULL.at([0.0, -395.0, 130.0]));
        let nose = v(SKULL.at([0.0, 31.0, 51.0]));
        let mid = |y: f32, z: f32| vec3(0.0, y, z);
        let line = [
            mid(1.355, -0.450),
            mid(1.355, 0.030),
            mid(1.230, 0.600),
            mid(1.440, 0.840),
            poll,
            nose,
        ];
        let ear = [[96.0, -398.0, 146.0], [278.0, -430.0, 222.0]].map(|p| v(SKULL.at(p)));
        let mut set =
            |id: usize, a: Vec3, b: Vec3| (plan.bones[id].head, plan.bones[id].tail) = (a, b);
        set(PELVIS, line[0], mid(1.340, -0.830));
        set(LOIN, line[0], line[1]);
        set(CHEST, line[1], line[2]);
        set(NECK, line[2], line[3]);
        set(NAPE, line[3], line[4]);
        set(HEAD, line[4], line[5]);
        set(EAR_L, ear[0], ear[1]);
        set(EAR_R, mirror(ear[0]), mirror(ear[1]));
        set(TAIL, mid(1.330, -0.850), mid(1.180, -0.925));

        let slim = if bull { 1.0 } else { 0.76 };
        let necks = NECKS
            .iter()
            .map(|&(id, a, b, ra, rb, w, s)| (id, a, b, ra * slim, rb * slim, w, s));
        let mane = MANE.iter().copied().filter(|_| bull);
        for (bone, a, b, ra, rb, wide, soft) in TRUNK.iter().copied().chain(necks).chain(mane) {
            let (a, b) = (mid(a[0], a[1]), mid(b[0], b[1]));
            plan.flesh.push(Flesh {
                bone,
                a,
                b,
                ra,
                rb,
                wide,
                soft,
                flush: false,
            });
        }
        // Only a bull has the stumps on which antlers grow.
        let rows: Vec<Row> = SKULL.rows.iter().copied().filter(|r| bull || r.2[2] < 200.0).collect();
        for (on, a, b, ra, rb, wide, soft) in SKULL.place(&rows) {
            let both = matches!(on, Side(_));
            for side in 0..=usize::from(both) {
                let at = |p| if side == 0 { v(p) } else { mirror(v(p)) };
                plan.flesh.push(Flesh {
                    bone: HEAD,
                    a: at(a),
                    b: at(b),
                    ra,
                    rb,
                    wide,
                    soft,
                    flush: false,
                });
            }
        }
        let skull: Vec<Flesh> = plan
            .flesh
            .iter()
            .filter(|f| f.bone == bone::HEAD)
            .copied()
            .collect();
        plan.hollows.clear();
        plan.carve(
            &skull,
            &SKULL,
            [[21.0, 23.0, 49.0], [33.0, 10.0, 58.0], [41.0, -4.0, 73.0]],
            [-20.0, -85.0, 7.0],
            1.0,
        );

        plan.sight = foreplay_eyes::AnimalEye::Elk;
        plan.gaze = vec3(0.78, 0.04, 0.62);
        plan.eye_radius = 19.0 * MM;
        let out = plan.gaze.normalize();
        let eye =
            surface(&skull, v(SKULL.at([85.0, -262.0, 113.0])), out) - out * 0.52 * plan.eye_radius;
        plan.eyes = [eye, mirror(eye)];
        plan.sockets();
        plan.antlers = if bull { antlers(seed, BEAM, TINES) } else { Vec::new() };
        plan.mouth = v(SKULL.at([0.0, -30.0, -28.0]));
        // A cow of 240 kg: she is drawn at the bull's size, and scaled below.
        plan.mass = 330.0;
        plan.ear = [0.225, 2.55];
        plan.flag = 0.6;
        plan.graze = [1.52, 0.80, -1.25];
        // A short neck on long legs: it spreads the forelegs and leans down.
        plan.bow = 1.8;
        plan.skin = Skin::wild(seed, Wild::Elk { bull });
        plan.undress(0.024);
        plan.flush();
        plan.scale(if bull { 1.0 } else { 0.90 } * (0.95 + 0.10 * dice(seed, 3)));
        plan
    }

    /// Nostrils like commas, and the long line of the mouth: where that
    /// begins, how far back it runs, and its height. `k` is one for an elk.
    pub(crate) fn carve(
        &mut self,
        flesh: &[Flesh],
        skull: &Skull,
        nostril: [[f32; 3]; 3],
        [from, back, high]: [f32; 3],
        k: f32,
    ) {
        let on = |p| Vec3::from_array(skull.at(p));
        let mut cut = |a: Vec3, b: Vec3, r: f32| {
            for side in 0..2 {
                let [a, b] = [a, b].map(|p| if side == 0 { p } else { mirror(p) });
                self.hollows.push(Flesh {
                    bone: HEAD,
                    a,
                    b,
                    ra: r * k,
                    rb: r * k * 0.7,
                    wide: 1.0,
                    soft: 0.6 * r * k,
                    flush: false,
                });
            }
        };
        let nostril = nostril.map(on);
        cut(nostril[0], nostril[1], 9.0 * MM);
        cut(nostril[1], nostril[2], 6.0 * MM);
        let lip: Vec<Vec3> = (0..=16)
            .map(|i| {
                let t = i as f32 / 16.0;
                let from = on([0.0, from + back * t * t, high - 3.0 * k * t]);
                let a = 1.5 * (1.8 * t).min(1.0);
                surface(flesh, from, vec3(a.sin(), -0.30 * a.cos(), a.cos()))
            })
            .collect();
        for w in lip.windows(2) {
            cut(w[0], w[1], 2.4 * MM);
        }
    }
}

impl Skin {
    /// Straw on the trunk, dark brown on mane, head, legs and belly, and the
    /// pale rump that gave it the name wapiti.
    pub(crate) fn elk_at(&self, p: &Place, n: Vec3, bull: bool) -> Spot {
        let q = p.q;
        let straw = vec3(0.335, 0.232, 0.140).lerp(vec3(0.390, 0.285, 0.180), self.tint);
        let brown = vec3(0.066, 0.036, 0.021);
        let black = vec3(0.020, 0.016, 0.014);
        let cream = vec3(0.560, 0.430, 0.275);
        let w = p.w * 0.05;
        // Hair parts in short strokes.
        let stroke = noise(q * vec3(38.0, 30.0, 11.0), self.seed + 3);
        let mut c = straw * (1.0 + p.mottle + 0.14 * stroke);
        let mut hair = 0.020;
        if p.on == bone::HEAD {
            let m = SKULL.mm(q);
            let m = vec3(m.x.abs(), m.y, m.z);
            let pad = Self::elk_pad(m);
            if pad > 0.0 {
                return Spot {
                    colour: black * 0.45 * (1.0 + 2.0 * p.mottle),
                    hair: 0.0,
                    rough: 0.36,
                };
            }
            hair = 0.0045 + 0.004 * smooth(-60.0, -230.0, m.z);
            hair += 0.050
                * smooth(-235.0, -330.0, m.z)
                * smooth(40.0, -40.0, m.y)
                * if bull { 1.0 } else { 0.35 };
            // Short before the eye, or it could not see ahead.
            hair *= 1.0 - 0.70 * smooth(58.0, 26.0, (m - PUPIL - vec3(0.0, 0.0, 14.0)).length());
            // Curls between the antlers.
            let curls = smooth(150.0, 180.0, m.y + 60.0 * w - 0.16 * m.x + 7.0 * stroke)
                * smooth(-205.0, -262.0, m.z);
            hair += if bull { 0.022 } else { 0.008 } * curls;
            c = self.elk_face(p, m, stroke, curls * if bull { 1.0 } else { 0.6 });
            hair *= smooth(0.0, -5.0, pad).max(0.3);
            blend(&mut c, black, smooth(-1.8, 0.0, pad) * 0.8);
        } else if p.on == bone::TAIL {
            c = cream;
            hair = 0.040;
        } else if p.on >= bone::LEGS {
            if q.y < 0.060 + w * 0.10 {
                return Spot {
                    colour: black * 1.3 * (1.0 + p.mottle),
                    hair: 0.0,
                    rough: 0.40,
                };
            }
            // Dark from the elbow and the stifle down.
            let line = if q.z > 0.0 { 0.93 } else { 0.90 };
            let low = smooth(line + 0.13, line - 0.10, q.y + 0.7 * w);
            blend(&mut c, brown * 0.72 * (1.0 + p.mottle), low * 0.96);
            hair = 0.018 - 0.011 * smooth(0.80, 0.50, q.y);
            // Paler down the front of the shank.
            blend(
                &mut c,
                vec3(0.110, 0.066, 0.040),
                smooth(0.2, 0.8, n.z) * smooth(0.60, 0.45, q.y) * 0.30,
            );
            let rump = smooth(-0.80, -0.86, q.z + w) * smooth(0.98, 1.10, q.y);
            blend(&mut c, cream, rump);
        } else {
            // A dark line along the belly.
            let under = smooth(0.35, 0.95, -n.y + 3.0 * w) * smooth(0.96, 0.84, q.y);
            blend(&mut c, brown * 0.9, under * 0.92);
            hair += 0.018 * under;
            // The rump, edged with brown.
            let far = vec3(q.x * 1.25, (q.y - 1.23) * 0.80, (q.z + 0.93) * 0.9).length() + 0.8 * w;
            blend(
                &mut c,
                brown * 1.6,
                smooth(0.320, 0.275, far) * smooth(0.02, 0.20, q.x.abs()) * 0.50,
            );
            blend(&mut c, cream, smooth(0.275, 0.240, far));
            // The mane: it ends in a ragged line before the shoulder.
            let edge = q.z - 0.34 * (q.y - 1.18) + 3.0 * w + 0.07 * stroke;
            let from = if bull { 0.520 } else { 0.68 };
            let mane = smooth(from - 0.20, from + 0.16, edge + 0.12 * stroke);
            let deep = if bull { brown * 0.85 } else { brown * 1.5 };
            // Browner along the nape than under the throat.
            let nape = smooth(0.1, 0.7, n.y - 0.3 * n.z);
            blend(
                &mut c,
                deep.lerp(vec3(0.125, 0.066, 0.033), 0.50 * nape)
                    * (1.0 + 1.5 * p.mottle + 0.25 * stroke),
                mane * 0.95,
            );
            let long = if bull {
                0.066 + 0.064 * smooth(0.2, -0.7, n.y)
            } else {
                0.022
            };
            hair += (long - 0.030 * nape) * smooth(from - 0.02, from + 0.22, edge);
        }
        Spot {
            colour: c,
            hair,
            rough: 0.68,
        }
    }

    /// The elk's pattern in a stag's colours: red brown on the trunk, darker
    /// legs and mane, a small rump of dull orange, a grey brown face.
    pub(crate) fn stag_at(&self, p: &Place, n: Vec3) -> Spot {
        let mut s = self.elk_at(p, n, true);
        if s.hair <= 0.0 {
            return s;
        }
        let light = s.colour.dot(vec3(0.3, 0.6, 0.1));
        let red = vec3(0.215, 0.122, 0.070).lerp(vec3(0.180, 0.112, 0.073), self.tint);
        // Rutting, his mane is thicker than an elk's and hangs from the whole neck.
        s.hair += 0.55 * (s.hair - 0.030).max(0.0);
        // The mane is hardly darker than the back; belly and legs are.
        let mane = smooth(0.62, 0.92, p.q.y) * smooth(0.10, 0.30, p.q.z);
        let dark = vec3(0.080, 0.049, 0.034).lerp(vec3(0.165, 0.104, 0.068), mane);
        if p.on == bone::HEAD {
            let plain = vec3(0.170, 0.112, 0.076) * (0.55 + 1.9 * light);
            blend(&mut s.colour, plain, 0.62);
            return s;
        }
        let c = dark.lerp(red, smooth(0.035, 0.230, light)) * (0.75 + light);
        s.colour = c.lerp(vec3(0.400, 0.250, 0.130), 0.8 * smooth(0.36, 0.44, light));
        s
    }

    /// Inside the wet leather of the nose: two horns over the nostrils, a waist
    /// between them, and a broad foot on the lip.
    fn elk_pad(m: Vec3) -> f32 {
        let half = along(
            &[
                [78.0, 26.0],
                [70.0, 36.0],
                [62.0, 29.0],
                [52.0, 20.0],
                [44.0, 27.0],
                [36.0, 26.0],
                [26.0, 17.0],
                [16.0, 8.0],
            ],
            m.y,
        );
        let top = 70.0 + 9.0 * smooth(6.0, 26.0, m.x) - m.y;
        (half - m.x).min(top).min(m.y - 15.0).min(m.z + 14.0)
    }

    /// A grey mask with cream over the eyes and down the cheeks, dark hollows
    /// before them, and a pale muzzle. The places were read off a photograph
    /// through the camera it was taken with.
    fn elk_face(&self, p: &Place, m: Vec3, strands: f32, curls: f32) -> Vec3 {
        let torn = noise(p.q * vec3(60.0, 60.0, 26.0), self.seed + 31);
        let fine = noise(p.q * vec3(300.0, 300.0, 190.0), self.seed + 33);
        let cream = vec3(0.560, 0.460, 0.330);
        let tan = vec3(0.250, 0.170, 0.105);
        let dark = vec3(0.034, 0.027, 0.024);
        // Tan on the sides, mauve grey along the bridge, tan again on the brow.
        let mut c = tan * (1.0 + p.mottle);
        let bridge = smooth(74.0, 44.0, m.x + 6.0 * torn) * smooth(30.0, 60.0, m.y + 0.10 * m.z);
        blend(&mut c, vec3(0.235, 0.200, 0.186), bridge);
        let brow = 0.8 * smooth(-165.0, -205.0, m.z) * smooth(128.0, 150.0, m.y);
        blend(&mut c, vec3(0.310, 0.245, 0.195), brow * 0.8);
        c *= 1.0 + 0.16 * fine;
        // Dark hollows before the brows, run together in a ragged V.
        let hollow = stroke(
            m,
            &[
                [80.0, 148.0, -244.0, 7.0],
                [70.0, 138.0, -214.0, 15.0],
                [55.0, 128.0, -193.0, 18.0],
                [40.0, 121.0, -158.0, 15.0],
                [27.0, 115.0, -118.0, 9.0],
            ],
        );
        blend(
            &mut c,
            dark,
            smooth(2.1, 0.2, hollow + 0.75 * torn + 0.30 * fine) * 0.90,
        );
        // Cream: a ridge over the eye, round in front of it, and down the cheek.
        let ridge = stroke(
            m,
            &[
                [106.0, 146.0, -330.0, 15.0],
                [110.0, 143.0, -288.0, 13.0],
                [96.0, 141.0, -250.0, 9.0],
                [88.0, 128.0, -225.0, 7.0],
            ],
        );
        blend(&mut c, cream, smooth(1.5, 0.6, ridge + 0.3 * torn) * 0.92);
        let cheek = stroke(
            m,
            &[
                [104.0, 88.0, -248.0, 10.0],
                [88.0, 82.0, -194.0, 15.0],
                [82.0, 58.0, -172.0, 12.0],
            ],
        );
        blend(&mut c, cream, smooth(1.6, 0.5, cheek + 0.3 * torn) * 0.86);
        // The slit of the tear gland.
        let tear = stroke(m, &[[96.0, 109.0, -236.0, 5.5], [80.0, 98.0, -188.0, 3.5]]);
        blend(
            &mut c,
            vec3(0.022, 0.014, 0.011),
            smooth(1.5, 0.6, tear) * 0.95,
        );
        // Round the eye itself it is brown.
        let eye = (m - PUPIL).length();
        blend(
            &mut c,
            vec3(0.120, 0.062, 0.038),
            smooth(31.0, 22.0, eye) * 0.75,
        );
        // A pale band across the muzzle, and a dark spot over the nose.
        let band = smooth(-66.0, -44.0, m.z) * smooth(52.0, 74.0, m.y + 0.25 * m.x);
        blend(&mut c, vec3(0.500, 0.415, 0.360), band * 0.88);
        let side = smooth(-74.0, -50.0, m.z) * (1.0 - smooth(58.0, 76.0, m.y));
        blend(&mut c, vec3(0.300, 0.185, 0.120), side * 0.85);
        let spot = vec3(m.x / 19.0, (m.y - 82.0) / 13.0, (m.z - 10.0) / 22.0).length();
        blend(&mut c, dark, smooth(1.25, 0.55, spot + 0.15 * torn) * 0.90);
        // Folds of loose skin where the muzzle begins.
        let bow = m.z - 0.55 * (m.x - 20.0).max(0.0);
        let fold = (0.5 + 0.5 * ((bow + 5.0 * torn) * 0.42).sin()).powi(2);
        let at = smooth(-112.0, -92.0, bow)
            * smooth(-50.0, -64.0, bow)
            * smooth(12.0, 36.0, m.x)
            * smooth(82.0, 70.0, m.x)
            * smooth(38.0, 62.0, m.y);
        blend(&mut c, vec3(0.038, 0.026, 0.020), fold * at * 0.90);
        // Rust round the nostrils, white in their lower corners.
        let rust = stroke(
            m,
            &[
                [44.0, 72.0, -4.0, 7.0],
                [46.0, 52.0, 4.0, 11.0],
                [40.0, 34.0, 12.0, 7.0],
            ],
        );
        blend(
            &mut c,
            vec3(0.150, 0.062, 0.030),
            smooth(1.5, 0.5, rust + 0.3 * torn) * 0.85,
        );
        let pale = vec3((m.x - 34.0) / 8.0, (m.y - 44.0) / 5.0, (m.z - 16.0) / 14.0).length();
        blend(
            &mut c,
            vec3(0.600, 0.530, 0.440),
            smooth(1.3, 0.6, pale) * 0.85,
        );
        // Under the mouth: white on either side, dusky in the middle.
        let low = smooth(4.0, -1.0, m.y + 3.0 * torn) * smooth(-74.0, -34.0, m.z + 10.0 * torn);
        let middle = smooth(24.0, 10.0, m.x + 5.0 * torn) * smooth(-2.0, -12.0, m.y);
        blend(
            &mut c,
            vec3(0.740, 0.680, 0.580).lerp(vec3(0.070, 0.048, 0.034), middle * 0.9),
            low * 0.95,
        );
        // Down the throat it goes over into the mane.
        let throat = smooth(28.0, -20.0, m.y) * smooth(-140.0, -230.0, m.z);
        blend(&mut c, vec3(0.055, 0.031, 0.019), throat * 0.85);
        // The curls: dark, rust and straw in whole locks.
        let lock = noise(p.q * vec3(34.0, 24.0, 24.0), self.seed + 35) + 0.35 * strands;
        let curl = vec3(0.036, 0.022, 0.016)
            .lerp(vec3(0.200, 0.092, 0.038), smooth(-0.25, 0.20, lock))
            .lerp(vec3(0.480, 0.340, 0.205), smooth(0.20, 0.60, lock));
        blend(&mut c, curl, curls * 0.94);
        c
    }

    pub(crate) fn elk_ear(&self, across: f32, up: f32, inside: bool) -> Spot {
        let rim = smooth(0.80, 0.97, across.abs()).max(smooth(0.86, 0.98, up));
        let mut c = if inside {
            vec3(0.400, 0.290, 0.190).lerp(
                vec3(0.130, 0.078, 0.052),
                smooth(0.60, 0.05, across.abs()) * 0.70,
            )
        } else {
            vec3(0.175, 0.098, 0.050)
        };
        blend(&mut c, vec3(0.050, 0.030, 0.020), rim * 0.70);
        let hair = if inside {
            0.012 + 0.022 * smooth(0.25, 0.75, across.abs()) * (1.0 - 0.6 * up)
        } else {
            0.009
        };
        Spot {
            colour: c,
            hair: hair * self.size,
            rough: 0.68,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Means of 99 red deer (zenodo.org/records/18848660): 876 mm long, 131 mm
    /// round above the bez tine. The spread is that of three photographed ones.
    #[test]
    fn a_stag_carries_antlers_of_real_length_and_spread() {
        let n = 16;
        let mut mean = [0.0; 3];
        for seed in 0..n {
            let plan = Plan::stag(seed);
            // From the burr on: before it, it is still in the skin.
            let beam = &plan.antlers[0][16..];
            let long: f32 = beam.windows(2).map(|w| w[0].0.distance(w[1].0)).sum();
            let round = beam[28].1 * std::f32::consts::TAU;
            let out = beam.iter().map(|p| p.0.x.abs()).fold(0.0, f32::max) * 2.0;
            let high = beam.last().unwrap().0.y - beam[0].0.y;
            for (sum, x) in mean.iter_mut().zip([long, round, out / high]) {
                *sum += x / n as f32;
            }
        }
        println!("{mean:?}");
        assert!((mean[0] - 0.876).abs() < 0.05, "{} m long", mean[0]);
        assert!((mean[1] - 0.131).abs() < 0.010, "{} m round", mean[1]);
        assert!((1.2..1.7).contains(&mean[2]), "{} times as wide as high", mean[2]);
    }
}
