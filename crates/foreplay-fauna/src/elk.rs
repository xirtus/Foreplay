//! The North American elk: a bull in autumn, with his mane and six points a
//! side, and the cow without either.
//!
//! The legs are a white-tailed deer's at one and a half times the size. The
//! head is solved from sixteen photographs of living bulls
//! (`tools/marks/elk.json`), the trunk read off six side views.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::muscle::surface;
use crate::paws::{On, Skull};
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
    (Mid(HEAD), [0.0, -375.0, 143.0], [0.0, -300.0, 138.0], 72.0, 66.0, 1.02, 30.0),
    (Mid(HEAD), [0.0, -322.0, 138.0], [0.0, -215.0, 103.0], 64.0, 50.0, 1.30, 30.0),
    // The long straight bridge.
    (Mid(HEAD), [0.0, -215.0, 103.0], [0.0, -70.0, 63.0], 50.0, 38.0, 0.98, 26.0),
    (Mid(HEAD), [0.0, -90.0, 48.0], [0.0, -5.0, 46.0], 46.0, 36.0, 1.16, 24.0),
    // Lips, wider than the bridge over them.
    (Side(HEAD), [20.0, -8.0, 33.0], [29.0, -70.0, 22.0], 23.0, 30.0, 1.0, 16.0),
    (Mid(HEAD), [0.0, -33.0, -3.0], [0.0, -78.0, -3.0], 17.0, 26.0, 1.40, 14.0),
    // The jaw, deep at the back where the cheek teeth grind.
    (Mid(HEAD), [0.0, -78.0, -4.0], [0.0, -225.0, -2.0], 27.0, 46.0, 1.00, 24.0),
    (Side(HEAD), [22.0, -150.0, 18.0], [46.0, -292.0, 12.0], 38.0, 62.0, 1.0, 34.0),
    (Side(HEAD), [26.0, -120.0, 44.0], [50.0, -262.0, 58.0], 35.0, 50.0, 1.0, 30.0),
    // The orbit stands out from the skull like a bracket.
    (Side(HEAD), [66.0, -232.0, 129.0], [82.0, -292.0, 142.0], 15.0, 24.0, 1.0, 22.0),
    (Side(HEAD), [54.0, -190.0, 78.0], [80.0, -302.0, 88.0], 23.0, 30.0, 1.0, 24.0),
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
pub(crate) const PUPIL: Vec3 = Vec3::new(106.0, 118.0, -262.0);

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

/// The antlers of a grown bull: brow and bez tine over the face, trez halfway,
/// the long royal, and a fork at the end.
fn antlers(seed: u64) -> Vec<Vec<(Vec3, f32)>> {
    #[rustfmt::skip]
    const BEAM: &[([f32; 3], f32)] = &[
        ([-0.010, -0.034, 0.006], 0.026), ([-0.004, -0.010, 0.004], 0.027), ([-0.001, -0.003, 0.004], 0.041), ([0.003, 0.004, 0.003], 0.032), ([0.036, 0.040, 0.000], 0.029), ([0.155, 0.128, -0.080], 0.027),
        ([0.305, 0.248, -0.215], 0.025), ([0.420, 0.440, -0.335], 0.023), ([0.485, 0.665, -0.400], 0.020),
        ([0.480, 0.880, -0.440], 0.013), ([0.430, 1.050, -0.500], 0.004),
    ];
    // Where on the beam each begins, then where it goes from there.
    #[rustfmt::skip]
    const TINES: &[(f32, [[f32; 3]; 3], f32)] = &[
        (4.00, [[0.070, -0.010, 0.145], [0.135, 0.020, 0.270], [0.150, 0.140, 0.355]], 0.018),
        (4.55, [[0.095, 0.010, 0.120], [0.165, 0.060, 0.235], [0.185, 0.190, 0.300]], 0.017),
        (6.10, [[0.055, 0.050, 0.110], [0.070, 0.150, 0.185], [0.045, 0.280, 0.200]], 0.015),
        (7.60, [[0.060, 0.090, 0.095], [0.075, 0.240, 0.150], [0.030, 0.430, 0.140]], 0.017),
        (8.70, [[0.035, 0.080, 0.070], [0.030, 0.180, 0.100], [0.000, 0.290, 0.090]], 0.013),
    ];
    let root = Vec3::from_array(SKULL.at([81.0, -366.0, 212.0]));
    let mut all = Vec::new();
    for side in 0..2 {
        // No two sides are the same.
        let own = |k: u64| dice(seed + 300 + side, k) - 0.5;
        let turn = |p: Vec3| {
            let p = root + p * (1.0 + 0.08 * own(0)) + vec3(own(1), own(2), own(3)) * 0.10 * p.y;
            if side == 0 { p } else { mirror(p) }
        };
        let beam = curve(BEAM, 8);
        all.push(beam.iter().map(|&(p, r)| (turn(p), 1.12 * r)).collect());
        for (k, &(from, to, r)) in TINES.iter().enumerate() {
            let i = (from * 8.0) as usize;
            let a = beam[i].0;
            let long = 1.0 + 0.24 * own(10 + k as u64);
            // A tine flares out where it leaves the beam.
            let near = a + Vec3::from_array(to[0]) * long * 0.22;
            let mut line = vec![(a.to_array(), 1.45 * r), (near.to_array(), 1.12 * r)];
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

    fn wapiti(seed: u64, bull: bool) -> Self {
        let v = Vec3::from_array;
        let mut plan = Self::deer(seed);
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
            });
        }
        for (on, a, b, ra, rb, wide, soft) in SKULL.head() {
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
            [[24.0, 22.0, 58.0], [33.0, 4.0, 60.0], [44.0, -12.0, 68.0]],
            [-20.0, -85.0, 7.0],
            1.0,
        );

        plan.sight = foreplay_eyes::AnimalEye::Elk;
        plan.gaze = vec3(0.78, 0.04, 0.62);
        plan.eye_radius = 19.0 * MM;
        let out = plan.gaze.normalize();
        let eye =
            surface(&skull, v(SKULL.at([78.0, -262.0, 117.0])), out) - out * 0.52 * plan.eye_radius;
        plan.eyes = [eye, mirror(eye)];
        plan.sockets();
        plan.antlers = if bull { antlers(seed) } else { Vec::new() };
        plan.mouth = v(SKULL.at([0.0, -30.0, -28.0]));
        plan.mass = if bull { 330.0 } else { 240.0 };
        plan.ear = [0.225, 2.55];
        plan.flag = 0.6;
        plan.graze = [1.52, 0.80, -1.25];
        // A short neck on long legs: it spreads the forelegs and leans down.
        plan.bow = 1.8;
        plan.skin = Skin::wild(seed, Wild::Elk { bull });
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
            let pad = m.z > -9.0 + 0.25 * (m.x - 20.0).max(0.0) - 0.35 * (m.y - 58.0).max(0.0)
                && m.y > 24.0
                && m.y < 88.0 - 0.4 * m.x
                && m.x < 47.0;
            if pad {
                return Spot {
                    colour: black * (1.0 + 2.0 * p.mottle),
                    hair: 0.0,
                    rough: 0.74,
                };
            }
            hair = 0.006 + 0.004 * smooth(-60.0, -230.0, m.z);
            hair += 0.050
                * smooth(-215.0, -320.0, m.z)
                * smooth(40.0, -40.0, m.y)
                * if bull { 1.0 } else { 0.35 };
            // Short before the eye, or it could not see ahead.
            hair *= 1.0 - 0.70 * smooth(58.0, 26.0, (m - PUPIL - vec3(0.0, 0.0, 14.0)).length());
            // Curls between the antlers.
            hair += 0.018 * smooth(-270.0, -340.0, m.z) * smooth(140.0, 190.0, m.y);
            c = vec3(0.066, 0.043, 0.031) * (1.0 + p.mottle + 0.12 * stroke);
            // Dusky grey down the bridge, and dark lips.
            let bridge = smooth(66.0, 34.0, m.x) * smooth(50.0, 80.0, m.y + 0.32 * m.z);
            blend(
                &mut c,
                vec3(0.046, 0.034, 0.029),
                bridge * smooth(-300.0, -230.0, m.z) * 0.75,
            );
            blend(&mut c, brown * 0.75, smooth(-70.0, -25.0, m.z) * 0.70);
            // Tan round the eye, darkest where the tears run.
            let d = m - PUPIL;
            let far = vec3(d.x * 0.5, d.y, d.z).length();
            blend(
                &mut c,
                vec3(0.160, 0.096, 0.055),
                smooth(62.0, 34.0, far + 160.0 * w) * 0.62,
            );
            let tear = smooth(6.5, 2.5, (d.y + 0.62 * d.z.max(0.0) + 6.0).abs())
                * smooth(20.0, 30.0, d.z)
                * smooth(74.0, 58.0, d.z);
            blend(&mut c, black, tear * 0.90);
            // The pale chin.
            let chin = smooth(2.0, -10.0, m.y) * smooth(-105.0, -70.0, m.z);
            blend(&mut c, vec3(0.210, 0.145, 0.095), chin * 0.75);
            blend(
                &mut c,
                brown * 0.8,
                smooth(30.0, -30.0, m.y) * smooth(-150.0, -240.0, m.z) * 0.70,
            );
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
            let deep = if bull { brown * 0.56 } else { brown * 1.5 };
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
