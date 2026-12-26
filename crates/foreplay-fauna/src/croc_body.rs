//! The crocodile and the alligator as animals that walk: their bones, flesh,
//! muscles, organs and gaits, laid inside the skin of [`crate::croc`].
//!
//! Their tail is a third of their weight and half of their length, and swims
//! and walks with them, so it has five bones of its own.

use crate::coat::{Skin, smooth};
use crate::croc::{self, BALL, Croc, Hide, Spot, Stance, both};
use crate::flesh::{Body, Vertex};
use crate::muscle::{Job, Line, On, columns, relief};
use crate::plan::{Bone, Flesh, Gait, Limb, Plan, bone};
use crate::shape::{cut, egg, join, nets};
use crate::wild_coat::Wild;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::TAU;
use std::sync::OnceLock;

/// Where one bone of the spine ends and the next begins, back from the snout
/// in lengths of the head: skull, nape, neck, chest, loin, pelvis.
const SPINE: [f32; 6] = [0.98, 1.25, 1.50, 2.35, 3.05, 3.62];
/// The joints of the tail behind them.
const TAIL_JOINTS: [f32; 6] = [3.62, 4.25, 4.95, 5.65, 6.40, 7.10];
/// The first bone of the tail that is not [`bone::TAIL`].
const REST: usize = 27;

const NAMES: [&str; 2] = ["Nile crocodile", "American alligator"];

/// Which of the two a plan is of.
pub(crate) fn who(plan: &Plan) -> Option<Croc> {
    match plan.sight {
        AnimalEye::Crocodile => Some(Croc::Crocodile),
        AnimalEye::Alligator => Some(Croc::Alligator),
        _ => None,
    }
}

/// The skin of the one that stands high on its legs.
pub(crate) fn hide(who: Croc) -> &'static Hide {
    static BOTH: [OnceLock<Hide>; 2] = [OnceLock::new(), OnceLock::new()];
    BOTH[usize::from(who == Croc::Alligator)].get_or_init(|| Hide::new(who, Stance::High))
}

impl Plan {
    /// A grown Nile crocodile, 3.7 metres long.
    #[must_use]
    pub fn crocodile(seed: u64) -> Self {
        Self::croc(seed, Croc::Crocodile)
    }

    /// A grown American alligator, 3.1 metres long.
    #[must_use]
    pub fn alligator(seed: u64) -> Self {
        Self::croc(seed, Croc::Alligator)
    }

    fn croc(seed: u64, who: Croc) -> Self {
        use bone::*;
        let hide = hide(who);
        let h = who.long();
        // The spine runs under the back, by the depth of the armour and its
        // own blades.
        let spine = |s: f32| {
            let (_, top, low) = hide.girth(s);
            hide.place(Spot {
                s,
                x: 0.0,
                y: top - 0.24 * (top - low),
            })
        };
        let tail = |s: f32| {
            let (_, top, low) = hide.girth(s);
            // It comes down from the back to the middle.
            let y = 0.52 + 0.24 * smooth(4.95, 3.62, s);
            hide.place(Spot {
                s,
                x: 0.0,
                y: low + y * (top - low),
            })
        };
        let limb = |k: usize| hide.joints(k).map(|p| p * h);
        let front = limb(0);
        let blade = front[0] + vec3(-0.075, 0.170, -0.060) * h;
        let q = |x: f32, y: f32, z: f32| hide.from_head(vec3(x, y, z));
        let ear = who.eye_at() + vec3(0.012, -0.022, -0.080);
        let [poll, nape, neck, back, loin, rump] = SPINE;
        let (mut bones, mut legs) = Self::frame(
            [
                spine(loin),
                spine(back),
                spine(neck),
                spine(nape),
                q(0.0, -0.075, -poll),
                q(0.0, -0.105, -0.020),
            ],
            spine(rump),
            [ear, ear - Vec3::Z * 0.050].map(|p| hide.from_head(p)),
            [tail(TAIL_JOINTS[0]), tail(TAIL_JOINTS[1])],
            &Limb {
                blade: Some(blade),
                joints: front,
            },
            &Limb {
                blade: None,
                joints: limb(2),
            },
        );
        for leg in &mut legs {
            leg.sole = true;
        }
        debug_assert_eq!(bones.len(), REST);
        for k in 1..TAIL_JOINTS.len() - 1 {
            bones.push(Bone {
                parent: Some(if k == 1 { bone::TAIL } else { REST + k - 2 }),
                head: tail(TAIL_JOINTS[k]),
                tail: tail(TAIL_JOINTS[k + 1]),
            });
        }

        let mut flesh = Vec::new();
        let mut put = |bone: usize, a: Vec3, b: Vec3, r: [f32; 2], wide: f32, soft: f32| {
            flesh.push(Flesh {
                bone,
                a,
                b,
                ra: r[0],
                rb: r[1],
                wide,
                soft: soft * h,
                flush: false,
            });
        };
        // Neck, trunk and tail, ring by ring.
        let ring = |s: f32| {
            let (w, top, low) = hide.girth(s);
            let r = 0.5 * (top - low);
            (
                hide.place(Spot {
                    s,
                    x: 0.0,
                    y: low + r,
                }),
                r * h,
                w / r,
            )
        };
        let owner = |s: f32| match s {
            s if s < nape => NAPE,
            s if s < neck => NECK,
            s if s < back => CHEST,
            s if s < loin => LOIN,
            s if s < rump => PELVIS,
            s => match TAIL_JOINTS[1..5].iter().filter(|j| s > **j).count() {
                0 => bone::TAIL,
                k => REST + k - 1,
            },
        };
        let mut s = 1.0;
        while s < croc::TAIL - 0.10 {
            let to = s + if s < 3.6 { 0.14 } else { 0.175 };
            let ((a, ra, wa), (b, rb, wb)) = (ring(s), ring(to.min(croc::TAIL)));
            put(owner(0.5 * (s + to)), a, b, [ra, rb], 0.5 * (wa + wb), 0.02);
            s = to;
        }
        // Its head, roughly: what tells the skin which bone it hangs on.
        for (a, b, r, wide) in [
            (-1.00, -0.70, [0.165, 0.162], 1.60),
            (-0.70, -0.40, [0.152, 0.106], 1.52),
            (
                -0.40,
                -0.06,
                [0.092, 0.072],
                if who == Croc::Alligator { 2.2 } else { 1.45 },
            ),
        ] {
            let at = |z: f32| q(0.0, -0.114 + 0.02 * smooth(-0.3, -0.8, z), z);
            put(HEAD, at(a), at(b), r.map(|r| r * h), wide, 0.03);
        }
        for side in [1.0, -1.0] {
            // With the ridge of bone that runs ahead of it.
            let eye = who.eye_at();
            let [at, ahead] = [eye, eye + vec3(-0.030, -0.020, 0.095)]
                .map(|p| hide.from_head(p * vec3(side, 1.0, 1.0)));
            put(HEAD, at, ahead, [0.060 * h, 0.050 * h], 1.0, 0.02);
        }
        let knob = [-0.05, 0.15].map(|z| hide.from_head(who.nose() - Vec3::Z * z));
        put(HEAD, knob[0], knob[1], [0.066 * h; 2], 1.0, 0.02);
        // The flat roof of the skull.
        put(
            HEAD,
            q(0.0, 0.050, -0.94),
            q(0.0, 0.055, -0.74),
            [0.060 * h; 2],
            2.0,
            0.02,
        );
        put(
            HEAD,
            q(0.0, 0.055, -0.74),
            q(0.0, 0.020, -0.56),
            [0.065 * h, 0.050 * h],
            1.6,
            0.02,
        );
        for (i, leg) in legs.iter().enumerate() {
            let on = [leg.upper, leg.lower, leg.cannon, leg.foot];
            for (part, f) in hide.limb(i) {
                put(on[part], f.a, f.b, [f.ra, f.rb], f.wide, 0.03);
            }
            if let Some(id) = leg.blade {
                let b = bones[id];
                put(id, b.head, b.tail, [0.060 * h, 0.100 * h], 0.7, 0.05);
            }
        }
        let gator = who == Croc::Alligator;
        let walk = Gait {
            // Up on its legs, the belly off the ground, a foot at a time.
            name: "high walk",
            from: 0.0,
            lands: [0.42, 0.92, 0.0, 0.5],
            duty: 0.70,
            lift: 0.10,
            bob: [0.020, 2.0, 0.30],
            rock: [-0.012, 2.0, 0.05],
            arch: [0.0, 0.0],
            sway: 0.110,
            rush: 0.0,
            stride: 0.92,
            tip: 0.35,
        };
        let trot = Gait {
            name: "trot",
            from: 0.42,
            lands: [0.5, 0.0, 0.0, 0.5],
            duty: 0.52,
            lift: 0.13,
            bob: [0.030, 2.0, 0.20],
            sway: 0.130,
            rush: 0.1,
            stride: 0.78,
            tip: 0.45,
            ..walk
        };
        // A Nile crocodile in a hurry bounds, both hind feet and then both
        // front feet; no alligator was ever seen to.
        let last = if gator {
            Gait {
                name: "fast trot",
                from: 1.6,
                duty: 0.44,
                stride: 0.66,
                rush: 0.15,
                ..trot
            }
        } else {
            Gait {
                name: "gallop",
                from: 1.6,
                lands: [0.50, 0.58, 0.0, 0.08],
                duty: 0.40,
                lift: 0.16,
                bob: [0.060, 1.0, 0.25],
                rock: [0.045, 1.0, 0.10],
                arch: [0.12, 0.45],
                sway: 0.020,
                rush: 0.1,
                stride: 0.72,
                ..trot
            }
        };
        Self {
            name: NAMES[usize::from(gator)],
            seed,
            bones,
            flesh,
            hollows: Vec::new(),
            legs,
            // An alligator of 3.07 m weighs 89 kg (5052 of the Everglades,
            // https://doi.org/10.1038/s41598-024-56798-5).
            mass: if gator { 89.0 } else { 190.0 },
            hip: 0.560 * h,
            mouth: q(0.0, -0.150, -0.050),
            eyes: [1.0, -1.0].map(|s| hide.from_head(who.eye_at() * vec3(s, 1.0, 1.0))),
            eye_radius: BALL * who.eyed() * h,
            sight: who.sight(),
            gaze: who.gaze(),
            lean: 0.06,
            ribs: 12,
            antlers: Vec::new(),
            locks: Vec::new(),
            ear: [0.3, 1.0],
            easy: [0.05, 0.03, 0.02],
            high: [-0.06, -0.05, 0.06],
            graze: [0.42, 0.30, 0.02],
            bow: 0.25,
            flag: 0.0,
            gaits: vec![walk, trot, last],
            skin: Skin::wild(seed, Wild::Croc(who)),
            paws: None,
            whiskers: (q(0.0, -0.10, 0.0), 0.0),
        }
    }
}

/// The skin: the trunk in one net, the head in a finer one, and the lids in
/// the finest.
pub(crate) fn grow(plan: &Plan, who: Croc, cell: f32) -> Body {
    let hide = hide(who);
    let h = who.long();
    let mut body = Body {
        rest: plan.bones.iter().map(|b| b.head).collect(),
        ..Default::default()
    };
    let far = |p: Vec3| hide.far(p);
    let face = |p: Vec3| hide.to_head(p).z > -1.02;
    let round = 0.085 * h;
    let near = |p: Vec3| (both(hide.to_head(p)) - who.eye_at()).length() * h < round;
    let mut lay = |low: Vec3, high: Vec3, cell: f32, keep: &dyn Fn(Vec3) -> bool| {
        let skin = nets(low, high, cell, &far);
        let first = body.vertices.len() as u32;
        let dressed = crate::flesh::each(skin.p.len(), |i| {
            let (p, n) = (skin.p[i], skin.n[i]);
            let (colour, wet) = hide.dye(p);
            Vertex {
                colour,
                rough: 0.70 - 0.42 * wet,
                hair: 0.0,
                ..plan.dress(p, n)
            }
        });
        body.vertices.extend(dressed);
        for t in &skin.tris {
            if t.iter().any(|&i| keep(skin.p[i])) {
                body.indices.extend(t.map(|i| first + i as u32));
            }
        }
    };
    let tip = hide.from_head(Vec3::ZERO).z;
    lay(
        vec3(-0.62 * h, -0.03, tip - 7.35 * h),
        vec3(0.62 * h, 1.00 * h, tip - 0.90 * h),
        cell,
        &|p| !face(p),
    );
    let middle = hide.from_head(vec3(0.0, 0.0, -0.5));
    lay(
        middle - vec3(0.39, 0.30, 0.62) * h,
        middle + vec3(0.39, 0.27, 0.56) * h,
        cell * 0.55,
        &|p| face(p) && !near(p),
    );
    for s in [1.0f32, -1.0] {
        let at = hide.from_head(who.eye_at() * vec3(s, 1.0, 1.0));
        lay(
            at - round * 1.2,
            at + round * 1.2,
            (cell * 0.22).min(0.0030),
            &near,
        );
    }
    crate::hippo::tidy(&mut body);
    body.muscles = plan.muscles();
    body.under = columns(&body.muscles, &body.vertices, &body.indices);
    let raised: Vec<f32> = body.under.iter().map(|c| plan.lean * relief(c)).collect();
    body.raise(&raised);
    teeth(hide, &mut body, 1.0);
    for s in [1.0f32, -1.0] {
        let side = vec3(s, 1.0, 1.0);
        let at = hide.from_head(who.eye_at() * side);
        crate::hippo::ball(
            &mut body,
            who.sight(),
            at,
            who.gaze() * side,
            BALL * who.eyed() * h,
        );
    }
    plan.faced(&mut body, 0..0);
    body
}

/// The teeth that show, each a cone that bends inward.
fn teeth(hide: &Hide, body: &mut Body, root: f32) {
    for (from, end, thick) in hide.who.teeth() {
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            let (a, b) = (hide.from_head(from * side), hide.from_head(end * side));
            let a = a + (a - b) * (root - 1.0);
            let r = thick * hide.who.long();
            let way = (b - a).normalize();
            let (x, y) = way.any_orthonormal_pair();
            let first = body.vertices.len() as u32;
            for k in 0..4u32 {
                let v = k as f32 / 3.0;
                for i in 0..6u32 {
                    let (sin, cos) = (i as f32 * TAU / 6.0).sin_cos();
                    let out = x * cos + y * sin;
                    let wide = r * (1.0 - v).powf(0.62).max(0.04);
                    body.vertices.push(Vertex {
                        pos: a.lerp(b, v) + out * wide,
                        normal: (out + way * 0.25).normalize(),
                        colour: if hide.who == Croc::Crocodile {
                            vec3(0.24, 0.105, 0.032).lerp(vec3(0.54, 0.37, 0.17), v)
                        } else {
                            vec3(0.50, 0.38, 0.22).lerp(vec3(0.72, 0.66, 0.52), v)
                        },
                        rough: 0.28,
                        hair: 0.0,
                        grain: way,
                        loose: 0.0,
                        bones: [bone::HEAD as u8, 0, 0, 0],
                        weights: [1.0, 0.0, 0.0, 0.0],
                    });
                    if k < 3 {
                        let j = (i + 1) % 6;
                        let [p, q] = [i, j].map(|i| first + k * 6 + i);
                        body.indices.extend([p, q, p + 6, q, q + 6, p + 6]);
                    }
                }
            }
        }
    }
}

/// How far a place is from the bone of the skull, in the space of the head.
/// There is little on it but skin, so it has the shape of the head, with its
/// windows: the nose, the eyes, two in the flat roof behind them, one on the
/// cheek and one through the lower jaw.
fn skull(who: Croc, q: Vec3) -> f32 {
    let m = both(q);
    let skin = who.head(q);
    let mut d = skin + 0.011;
    if d > 0.03 {
        return d;
    }
    // Hollow: nose, mouth and brain.
    d = d.max(-(skin + 0.034));
    let knob = who.nose();
    d = join(
        d,
        egg(m - knob + Vec3::Y * 0.020, vec3(0.036, 0.036, 0.036)),
        0.014,
    );
    let mut open = |hole: f32| d = d.max(-hole);
    let eye = who.eye_at();
    open(egg(m - eye - who.gaze() * 0.012, vec3(0.035, 0.034, 0.041)));
    open(egg(
        m - vec3(0.048, eye.y + 0.02, eye.z - 0.135),
        vec3(0.021, 0.055, 0.032),
    ));
    open(egg(
        m - vec3(eye.x + 0.075, eye.y - 0.050, eye.z - 0.105),
        vec3(0.060, 0.022, 0.042),
    ));
    open(egg(
        m - vec3(0.0, knob.y + 0.006, knob.z),
        vec3(0.028, 0.026, 0.028),
    ));
    let (lip, low) = who.jaw(0.80);
    open(egg(
        m - vec3(0.17, 0.5 * (lip + low) + 0.004, -0.80),
        vec3(0.070, 0.016, 0.048),
    ));
    // The rim the eye sits in stands up out of the roof.
    let out = m - eye + who.gaze() * 0.006;
    let deep = out.dot(who.gaze());
    let ring = vec2((out - who.gaze() * deep).length() - 0.0375, deep * 0.55).length() - 0.0065;
    // Never through the lids.
    d = join(d, ring.max(skin + 0.004), 0.010).max(skin + 0.002);
    // Between the jaws.
    let (lip, _) = who.jaw(-q.z);
    d = d.max(0.0055 - (q.y - lip).abs());
    // The joints of the jaw reach back past the skull, and the lower jaw past
    // them.
    let end =
        0.885 + 0.075 * smooth(0.05, 0.14, m.x) + 0.035 * smooth(lip + 0.004, lip - 0.004, q.y);
    cut(d, end + q.z, 0.010)
}

/// What a pair of cones cannot say of its skeleton: the skull, with its teeth.
pub(crate) fn bare(who: Croc, body: &mut Body, cell: f32) {
    let hide = hide(who);
    let h = who.long();
    let cell = (cell / h).clamp(0.0035, 0.008);
    let bone = nets(
        vec3(-0.30, -0.30, -1.02),
        vec3(0.30, 0.17, 0.03),
        cell,
        &|q: Vec3| skull(who, q),
    );
    let first = body.vertices.len() as u32;
    for (p, n) in bone.p.iter().zip(&bone.n) {
        let old = 0.5 + 0.5 * crate::shape::noise(*p * 24.0);
        // Pitted all over, as the bone of no other animal.
        let pit = smooth(0.16, 0.02, 0.5 - croc::cells(*p * 46.0).0);
        body.vertices.push(Vertex {
            pos: hide.from_head(*p),
            normal: *n,
            colour: vec3(0.68, 0.61, 0.47).lerp(vec3(0.50, 0.40, 0.26), 0.55 * old + 0.3 * pit),
            rough: 0.58,
            hair: 0.0,
            grain: Vec3::Y,
            loose: 0.0,
            bones: [bone::HEAD as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        });
    }
    for t in &bone.tris {
        body.indices.extend(t.map(|i| first + i as u32));
    }
    teeth(hide, body, 1.5);
}

/// Vertebrae of the tail, blades above and below them, and the ribs that lie
/// loose in the belly: bone, from, to, radii and width.
pub(crate) fn loose_bones(plan: &Plan, who: Croc) -> Vec<(usize, Vec3, Vec3, [f32; 2], f32)> {
    let hide = hide(who);
    let h = who.long();
    let mut all = Vec::new();
    let ids = [bone::TAIL, REST, REST + 1, REST + 2, REST + 3];
    for (k, id) in ids.into_iter().enumerate() {
        let Bone { head, tail, .. } = plan.bones[id];
        for i in 0..7 {
            let at = |t: f32| head.lerp(tail, (i as f32 + t) / 7.0);
            let s = TAIL_JOINTS[k] + (TAIL_JOINTS[k + 1] - TAIL_JOINTS[k]) * (i as f32 + 0.5) / 7.0;
            let (wide, top, low) = hide.girth(s);
            let tall = (top - low) * h;
            let r = 0.10 * tall + 0.0015;
            all.push((id, at(0.10), at(0.90), [r, r * 0.92], 1.0));
            let mid = at(0.45);
            let back = (tail - head).normalize() * 0.10 * tall;
            for (y, thick) in [(0.33, 0.034), (-0.31, 0.028)] {
                let end = mid + Vec3::Y * y * tall + back;
                all.push((id, mid, end, [thick * tall + 0.001, thick * tall], 0.7));
            }
            // Wings, on the first third of it.
            if s < 5.0 {
                for side in [-1.0f32, 1.0] {
                    let end = mid + vec3(side * 0.55 * wide * h, 0.0, 0.0) + back;
                    all.push((id, mid, end, [0.030 * tall, 0.018 * tall], 1.0));
                }
            }
        }
    }
    for i in 0..8 {
        let s = 2.10 + 0.115 * i as f32;
        let (wide, top, low) = hide.girth(s);
        let id = if s < SPINE[3] {
            bone::CHEST
        } else {
            bone::LOIN
        };
        let at = |x: f32, y: f32, s: f32| {
            hide.place(Spot {
                s,
                x,
                y: low + (top - low) * y,
            })
        };
        for side in [-1.0f32, 1.0] {
            let line = [
                at(0.0, 0.085, s),
                at(side * 0.34 * wide, 0.10, s + 0.045),
                at(side * 0.66 * wide, 0.17, s + 0.075),
            ];
            for w in line.windows(2) {
                all.push((id, w[0], w[1], [0.0075 * h, 0.0060 * h], 1.0));
            }
        }
    }
    all
}

/// Its tongue, thin and wide.
pub(crate) fn tongue(who: Croc) -> [Flesh; 2] {
    let hide = hide(who);
    let h = who.long();
    let at = |s: f32| {
        let (lip, low) = who.jaw(s);
        hide.from_head(vec3(0.0, low + 0.62 * (lip - low), -s))
    };
    let part = |a: f32, b: f32, ra: f32, rb: f32| Flesh {
        bone: bone::HEAD,
        a: at(a),
        b: at(b),
        ra: ra * h,
        rb: rb * h,
        wide: 2.6,
        soft: 0.010 * h,
        flush: false,
    };
    [
        part(0.74, 0.50, 0.024, 0.021),
        part(0.50, 0.26, 0.021, 0.012),
    ]
}

/// The bones of a hand or foot: whether it is a toe, from, to and radii.
pub(crate) fn rays(who: Croc, leg: usize) -> Vec<(bool, Vec3, Vec3, [f32; 2])> {
    let hide = hide(who);
    let j = hide.joints(leg).map(|p| p * who.long());
    let mut all = Vec::new();
    for &(k, [a, b, c], r) in hide.toes() {
        if k == leg {
            all.push((false, j[2].lerp(j[3], 0.35), a, [r * 0.42, r * 0.46]));
            all.push((true, a, b, [r * 0.46, r * 0.40]));
            all.push((true, b, c, [r * 0.42, r * 0.26]));
        }
    }
    all
}

/// How far each leg bone lies out, ahead, and how high its far end is in hip
/// heights, when the animal lies on its belly.
pub(crate) fn sprawl(front: bool) -> [(f32, f32, f32); 4] {
    if front {
        [
            (0.82, -0.57, 0.30),
            (0.58, 0.81, 0.095),
            (0.70, 0.72, 0.060),
            (0.62, 0.78, 0.022),
        ]
    } else {
        [
            (0.80, 0.60, 0.36),
            (0.10, -1.0, 0.100),
            (0.74, 0.67, 0.065),
            (0.66, 0.75, 0.022),
        ]
    }
}

/// Where the middle of the tail may not go lower than, bone by bone: half its
/// height at the far end.
pub(crate) fn drags(plan: &Plan) -> Vec<(usize, f32)> {
    let Some(who) = who(plan) else {
        return Vec::new();
    };
    let hide = hide(who);
    let size = plan.skin.size;
    [bone::TAIL, REST, REST + 1, REST + 2, REST + 3]
        .into_iter()
        .zip(&TAIL_JOINTS[1..])
        .map(|(id, &s)| {
            let (_, top, low) = hide.girth(s);
            (id, 0.52 * (top - low) * who.long() * size)
        })
        .collect()
}

use Job::{Back, Hold, Neck, Swing};
use On::{Blade, Cannon, Foot, Lower, Trunk, Upper};
use bone::{CHEST, HEAD, LOIN, NAPE, NECK, PELVIS};

/// Its own muscles, which are not those of a mammal: a jaw shut by the great
/// pterygoid muscle that swells behind its corner, no lips to move, and legs
/// pulled back by the tail (names after Romer 1923, Gatesy 1997, Meers 2003).
#[rustfmt::skip]
pub(crate) const MUSCLES: &[Line] = &[
    ("serratus ventralis", Hold, true, 0.050, 2.6, &[(Blade, 0.10, [1.0, 0.0, 0.0]), (Trunk(CHEST), 0.60, [1.0, -0.3, 0.0]), (Trunk(CHEST), 0.35, [1.0, -0.7, 0.0])]),
    ("levator scapulae", Neck, true, 0.050, 1.8, &[(Trunk(NAPE), 0.70, [1.0, 0.1, 0.0]), (Trunk(NECK), 0.40, [1.0, 0.1, 0.0]), (Blade, 0.20, [1.0, 0.0, 0.5])]),
    ("trapezius", Hold, true, 0.034, 3.0, &[(Trunk(CHEST), 0.80, [0.4, 1.0, 0.0]), (Blade, 0.35, [1.0, 0.2, 0.0])]),
    ("deltoid of the blade", Swing, true, 0.075, 1.5, &[(Blade, 0.25, [1.0, 0.0, -0.1]), (Upper, 0.35, [1.0, 0.2, 0.2])]),
    ("deltoid of the collar", Swing, true, 0.060, 1.4, &[(Blade, 0.95, [0.7, 0.0, 1.0]), (Upper, 0.45, [0.8, 0.0, 0.8])]),
    ("latissimus dorsi", Hold, true, 0.050, 3.4, &[(Trunk(CHEST), 0.20, [1.0, 0.7, 0.0]), (Trunk(CHEST), 0.55, [1.0, 0.3, 0.0]), (Upper, 0.30, [0.7, 0.4, -1.0])]),
    ("pectoralis", Hold, true, 0.090, 2.2, &[(Trunk(CHEST), 0.40, [0.3, -1.0, 0.0]), (Trunk(CHEST), 0.80, [0.6, -1.0, 0.0]), (Upper, 0.40, [0.2, -0.6, 0.8])]),
    ("triceps, long head", Hold, true, 0.080, 1.3, &[(Blade, 0.75, [0.8, 0.0, -1.0]), (Upper, 0.50, [0.7, 0.3, -1.0]), (Lower, 0.02, [0.2, 0.2, -1.0])]),
    ("triceps, short head", Hold, true, 0.066, 1.2, &[(Upper, 0.20, [1.0, 0.4, -0.2]), (Upper, 0.65, [1.0, 0.2, -0.5]), (Lower, 0.04, [0.6, 0.1, -1.0])]),
    ("supracoracoideus", Swing, true, 0.056, 1.5, &[(Trunk(CHEST), 0.92, [0.7, -0.7, 0.0]), (Upper, 0.35, [0.2, 0.2, 1.0])]),
    ("biceps brachii", Swing, true, 0.050, 1.0, &[(Blade, 0.98, [0.3, -0.2, 1.0]), (Upper, 0.55, [0.2, -0.3, 1.0]), (Lower, 0.16, [0.1, 0.0, 1.0])]),
    ("humeroradialis", Swing, true, 0.046, 1.0, &[(Upper, 0.25, [0.9, 0.2, 0.7]), (Upper, 0.75, [0.7, 0.0, 1.0]), (Lower, 0.20, [0.5, 0.0, 1.0])]),
    ("extensor carpi radialis", Swing, true, 0.042, 1.1, &[(Upper, 0.90, [0.9, 0.0, 0.7]), (Lower, 0.40, [0.6, 0.0, 1.0]), (Cannon, 0.10, [0.0, 0.6, 0.8])]),
    ("extensor carpi ulnaris", Swing, true, 0.036, 1.1, &[(Upper, 0.95, [1.0, 0.0, -0.4]), (Lower, 0.45, [1.0, 0.0, -0.3]), (Cannon, 0.10, [1.0, 0.4, 0.0])]),
    ("flexor carpi ulnaris", Hold, true, 0.042, 1.1, &[(Upper, 0.97, [-0.4, 0.0, -1.0]), (Lower, 0.40, [-0.2, 0.0, -1.0]), (Cannon, 0.05, [0.0, 0.0, -1.0])]),
    ("flexor of the fingers", Hold, true, 0.038, 1.2, &[(Upper, 0.97, [-1.0, 0.0, -0.3]), (Lower, 0.40, [-1.0, 0.0, -0.2]), (Cannon, 0.30, [0.0, -1.0, 0.0]), (Foot, 0.20, [0.0, -1.0, 0.0])]),
    // Neck, jaws and trunk.
    ("spinocapitis", Neck, true, 0.090, 1.5, &[(Trunk(CHEST), 0.85, [0.4, 1.0, 0.0]), (Trunk(NECK), 0.50, [0.6, 1.0, 0.0]), (Trunk(NAPE), 0.92, [0.7, 1.0, 0.0])]),
    ("longissimus of the neck", Neck, true, 0.070, 1.5, &[(Trunk(CHEST), 0.90, [1.0, 0.4, 0.0]), (Trunk(NECK), 0.45, [1.0, 0.4, 0.0]), (Trunk(NAPE), 0.92, [1.0, 0.4, 0.0])]),
    ("sternomastoid", Neck, true, 0.056, 1.5, &[(Trunk(CHEST), 0.98, [0.6, -1.0, 0.0]), (Trunk(NECK), 0.40, [0.8, -0.8, 0.0]), (Trunk(NAPE), 0.90, [1.0, -0.5, 0.0])]),
    ("pterygoideus ventralis", Neck, true, 0.120, 1.3, &[(Trunk(HEAD), 0.02, [1.0, -0.5, 0.0]), (Trunk(HEAD), 0.16, [1.0, -0.9, 0.0]), (Trunk(HEAD), 0.32, [0.7, -1.0, 0.0])]),
    ("adductor of the jaw", Neck, true, 0.050, 1.4, &[(Trunk(HEAD), 0.10, [1.0, 0.5, 0.0]), (Trunk(HEAD), 0.28, [1.0, -0.3, 0.0])]),
    ("depressor of the jaw", Neck, true, 0.036, 1.4, &[(Trunk(HEAD), 0.0, [0.8, 0.8, 0.0]), (Trunk(HEAD), 0.02, [1.0, -0.2, 0.0])]),
    ("throat muscle", Neck, true, 0.026, 4.0, &[(Trunk(HEAD), 0.70, [0.3, -1.0, 0.0]), (Trunk(HEAD), 0.20, [0.4, -1.0, 0.0])]),
    ("longissimus dorsi", Back, false, 0.110, 1.7, &[(Trunk(PELVIS), 0.40, [0.55, 1.0, 0.0]), (Trunk(LOIN), 0.50, [0.55, 1.0, 0.0]), (Trunk(CHEST), 0.60, [0.5, 1.0, 0.0])]),
    ("iliocostalis", Back, false, 0.095, 2.9, &[(Trunk(PELVIS), 0.10, [1.0, 0.7, 0.0]), (Trunk(LOIN), 0.50, [1.0, 0.55, 0.0]), (Trunk(CHEST), 0.55, [1.0, 0.55, 0.0])]),
    ("external oblique", Back, false, 0.070, 4.6, &[(Trunk(CHEST), 0.35, [1.0, -0.4, 0.0]), (Trunk(LOIN), 0.50, [1.0, -0.4, 0.0]), (Trunk(LOIN), 0.05, [1.0, -0.4, 0.0])]),
    ("rectus abdominis", Back, false, 0.046, 3.6, &[(Trunk(CHEST), 0.30, [0.4, -1.0, 0.0]), (Trunk(LOIN), 0.50, [0.4, -1.0, 0.0]), (Trunk(PELVIS), 0.15, [0.4, -1.0, 0.0])]),
    // The tail, and the thigh that hangs on it.
    ("caudofemoralis longus", Hold, false, 0.130, 1.2, &[(Trunk(REST), 0.40, [1.0, -0.4, 0.0]), (Trunk(bone::TAIL), 0.45, [1.0, -0.4, 0.0]), (Upper, 0.25, [0.1, -0.3, -1.0])]),
    ("longissimus of the tail", Back, false, 0.100, 1.3, &[(Trunk(PELVIS), 0.60, [0.6, 1.0, 0.0]), (Trunk(bone::TAIL), 0.60, [0.7, 1.0, 0.0]), (Trunk(REST), 0.80, [0.7, 1.0, 0.0]), (Trunk(REST + 1), 0.90, [0.8, 1.0, 0.0])]),
    ("ilio-ischio-caudalis", Back, false, 0.070, 2.0, &[(Trunk(PELVIS), 0.90, [1.0, -0.5, 0.0]), (Trunk(bone::TAIL), 0.80, [1.0, -0.7, 0.0]), (Trunk(REST), 0.90, [1.0, -0.8, 0.0]), (Trunk(REST + 1), 0.90, [1.0, -0.8, 0.0])]),
    ("iliotibialis", Hold, false, 0.090, 1.6, &[(Trunk(PELVIS), 0.20, [1.0, 0.6, 0.0]), (Upper, 0.50, [0.6, 0.8, 0.6]), (Lower, 0.05, [0.5, 0.4, 1.0])]),
    ("iliofibularis", Hold, false, 0.055, 1.2, &[(Trunk(PELVIS), 0.55, [1.0, 0.4, 0.0]), (Upper, 0.55, [0.8, 0.6, -0.8]), (Lower, 0.22, [1.0, 0.0, -0.3])]),
    ("ambiens", Swing, false, 0.050, 1.3, &[(Trunk(PELVIS), 0.05, [0.8, -0.5, 0.0]), (Upper, 0.55, [-0.1, -0.2, 1.0]), (Lower, 0.06, [0.0, 0.2, 1.0])]),
    ("femorotibialis", Hold, false, 0.075, 1.3, &[(Upper, 0.15, [0.6, 0.4, 0.8]), (Upper, 0.65, [0.6, 0.3, 0.9]), (Lower, 0.06, [0.3, 0.2, 1.0])]),
    ("puboischiofemoralis", Swing, false, 0.070, 1.6, &[(Trunk(PELVIS), 0.10, [0.6, -1.0, 0.0]), (Upper, 0.35, [-0.2, -0.8, 0.5])]),
    ("flexor of the shin", Hold, false, 0.066, 1.4, &[(Trunk(PELVIS), 0.90, [0.9, -0.3, 0.0]), (Upper, 0.60, [0.1, -0.5, -1.0]), (Lower, 0.20, [-0.4, 0.0, -1.0])]),
    ("gastrocnemius", Hold, false, 0.064, 1.2, &[(Upper, 0.90, [0.5, -0.2, -1.0]), (Lower, 0.40, [0.3, 0.0, -1.0]), (Cannon, 0.02, [0.0, 0.0, -1.0])]),
    ("tibialis anterior", Swing, false, 0.050, 1.1, &[(Lower, 0.06, [0.2, 0.0, 1.0]), (Lower, 0.45, [0.2, 0.0, 1.0]), (Cannon, 0.20, [0.0, 1.0, 0.3])]),
    ("peroneus", Swing, false, 0.044, 1.1, &[(Lower, 0.10, [1.0, 0.0, 0.2]), (Lower, 0.55, [1.0, 0.0, 0.1]), (Cannon, 0.15, [1.0, 0.4, 0.0])]),
    ("flexor of the toes", Hold, false, 0.044, 1.2, &[(Lower, 0.10, [-0.7, 0.0, -0.8]), (Lower, 0.60, [-0.6, 0.0, -0.8]), (Cannon, 0.35, [0.0, -1.0, 0.0]), (Foot, 0.15, [0.0, -1.0, 0.0])]),
];
