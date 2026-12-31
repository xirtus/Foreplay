//! Farm animals and their wild kin with paired toes: a sheet of
//! measurements that becomes a [`Plan`]. The head is drawn on its skull, in the
//! skull's own millimetres, measured on photographs (`tools/marks`).

use crate::coat::Skin;
use crate::horse::curve;
use crate::muscle::surface;
use crate::paws::{On, Row, Skull};
use crate::plan::{Flesh, Gait, Limb, Lock, Plan, bone, dice, mirror};
use crate::stock_coat::Coat;
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// Two digits side by side under one leg, in metres.
#[derive(Clone, Copy)]
pub(crate) struct Hoof {
    /// Radius of one claw where it stands.
    pub half: f32,
    /// From the heel to the toe, and how high the horn is in front.
    pub long: f32,
    pub high: f32,
    /// How far the two stand apart, middle to middle.
    pub apart: f32,
    /// The dewclaws behind: how high, how far back, and their radius.
    pub dew: [f32; 3],
}

/// What the front of the face is.
pub(crate) enum Muzzle {
    /// A broad wet mirror with a nostril like a comma on each side. The comma
    /// runs through these places, with these radii, and on into the head.
    Mirror([([f32; 3], f32); 4]),
    /// A round disc for digging, with two holes. The left one and its radius.
    Disc([f32; 3], f32),
}

pub(crate) struct Sheet {
    pub name: &'static str,
    pub sight: AnimalEye,
    pub coat: Coat,
    pub skull: Skull,
    /// Loin, back, neck, nape.
    pub spine: [[f32; 3]; 4],
    pub rump: [f32; 3],
    pub tail: [[f32; 3]; 2],
    /// Top of the shoulder blade, then shoulder, elbow, knee, fetlock, toe.
    pub fore: [[f32; 3]; 6],
    /// Hip, stifle, hock, fetlock, toe.
    pub hind: [[f32; 3]; 5],
    pub flesh: Vec<Row>,
    /// The legs from the elbow and the stifle down: x, y, z, radius, width.
    pub lines: [Vec<[f32; 5]>; 2],
    /// Where along those lines the knee or hock is, and the fetlock.
    pub joints: [[f32; 2]; 2],
    pub hooves: [Hoof; 2],
    // From here on in millimetres of the skull.
    pub poll: [f32; 3],
    pub nose: [f32; 3],
    /// Root and tip of the ear.
    pub ear: [[f32; 3]; 2],
    pub muzzle: Muzzle,
    /// Inside the head behind the front of the lips, and at their corner; how
    /// deep the line between them is; how full the lips are above and below.
    pub lips: ([[f32; 3]; 2], [f32; 3]),
    /// Inside the head, straight behind the eye.
    pub eye: [f32; 3],
    pub mouth: [f32; 3],
    pub whiskers: ([f32; 3], f32),
    /// Horns, as points and radii on the left.
    pub horn: Vec<([f32; 3], f32)>,
    pub ear_cup: [f32; 2],
    pub eye_radius: f32,
    /// How much of the ball lies inside the skin.
    pub deep: f32,
    pub gaze: [f32; 3],
    pub mass: f32,
    pub lean: f32,
    pub ribs: u8,
    pub locks: Vec<Lock>,
    pub easy: [f32; 3],
    pub high: [f32; 3],
    pub graze: [f32; 3],
    pub bow: f32,
    pub flag: f32,
    pub gaits: Vec<Gait>,
    pub size: f32,
}

/// The four ways a heavy animal on hooves goes, for its own legs.
pub(crate) fn gaits(lift: f32, stride: f32) -> Vec<Gait> {
    let walk = Gait {
        name: "walk",
        from: 0.0,
        lands: [0.25, 0.75, 0.0, 0.5],
        duty: 0.66,
        lift: 0.065 * lift,
        bob: [0.007, 2.0, 0.32],
        rock: [-0.016, 2.0, 0.05],
        arch: [0.0, 0.0],
        sway: 0.026,
        rush: 0.0,
        stride,
        tip: 0.8,
    };
    vec![
        walk,
        Gait {
            name: "trot",
            from: 0.50,
            lands: [0.5, 1.0, 0.0, 0.5],
            duty: 0.43,
            lift: 0.12 * lift,
            bob: [0.022, 2.0, 0.21],
            rock: [0.0, 2.0, 0.0],
            sway: 0.0,
            ..walk
        },
        Gait {
            name: "canter",
            from: 1.9,
            lands: [0.56, 0.32, 0.26, 0.0],
            duty: 0.33,
            lift: 0.14 * lift,
            bob: [0.032, 1.0, 0.42],
            rock: [0.085, 1.0, 0.10],
            arch: [0.06, 0.95],
            sway: 0.0,
            rush: 0.25,
            ..walk
        },
        Gait {
            name: "gallop",
            from: 3.6,
            lands: [0.52, 0.40, 0.12, 0.0],
            duty: 0.23,
            lift: 0.17 * lift,
            bob: [0.030, 1.0, 0.34],
            rock: [0.070, 1.0, 0.10],
            arch: [0.09, 0.93],
            sway: 0.0,
            rush: 1.0,
            ..walk
        },
    ]
}

impl Plan {
    pub(crate) fn cloven(seed: u64, s: Sheet) -> Self {
        let v = Vec3::from_array;
        let at = |p: [f32; 3]| v(s.skull.at([p[0], p[1], p[2]]));
        let k = s.skull.big;
        let [top, a, b, c, d, e] = s.fore.map(v);
        let [loin, back, neck, nape] = s.spine.map(v);
        let (bones, legs) = Self::frame(
            [loin, back, neck, nape, at(s.poll), at(s.nose)],
            v(s.rump),
            s.ear.map(at),
            s.tail.map(v),
            &Limb {
                blade: Some(top),
                joints: [a, b, c, d, e],
            },
            &Limb {
                blade: None,
                joints: s.hind.map(v),
            },
        );
        let mut flesh = Vec::new();
        let (mut trunk, mut pits) = (usize::MAX, Vec::new());
        for (n, &(on, a, b, ra, rb, wide, soft)) in
            s.flesh.iter().chain(&s.skull.head()).enumerate()
        {
            if n == s.flesh.len() {
                trunk = flesh.len();
            }
            for side in 0..if matches!(on, On::Mid(_)) { 1 } else { 2 } {
                let limb = |first: usize, k: usize| {
                    let l = &legs[first + side];
                    [l.blade.unwrap_or(l.upper), l.upper, l.lower, l.cannon][k]
                };
                let bone = match on {
                    On::Mid(id) | On::Side(id) => id,
                    On::Fore(k) => limb(0, k),
                    On::Hind(k) => limb(2, k),
                };
                let at = |p| if side == 0 { v(p) } else { mirror(v(p)) };
                // A row of less than no softness is a hollow.
                let part = if soft < 0.0 { &mut pits } else { &mut flesh };
                part.push(Flesh {
                    bone,
                    a: at(a),
                    b: at(b),
                    ra,
                    rb,
                    wide,
                    soft: soft.abs(),
                    flush: false,
                });
            }
        }
        // Trunk, neck and back are one each, however many rows they take.
        let mut i = 0;
        let trunk = trunk.min(flesh.len());
        while i < trunk {
            let mut end = i + 1;
            while end < trunk
                && flesh[end].a == flesh[end - 1].b
                && flesh[end].a.x == 0.0
                && flesh[end].bone != bone::HEAD
            {
                end += 1;
            }
            let soft = flesh[i..end].iter().map(|f| f.soft).sum::<f32>() / (end - i) as f32;
            for (k, f) in flesh[i..end].iter_mut().enumerate() {
                f.soft = if k == 0 { soft } else { -soft };
            }
            i = end;
        }
        for (i, leg) in legs.iter().enumerate() {
            let hind = usize::from(i >= 2);
            let side = |p: Vec3| if i % 2 == 0 { p } else { mirror(p) };
            let [hock, fetlock] = s.joints[hind];
            for (n, (a, b, t)) in curve(&s.lines[hind]).enumerate() {
                // Body flows into leg: no hem where one ends.
                let fade = |t: f32| 0.05 * 0.45f32.powf(2.4 * t);
                let soft = fade(t);
                // Inside the body it adds nothing yet, or a hem would show there.
                let more = |t: f32| 0.4 * fade(t) * crate::coat::smooth(-0.3, 1.0, t);
                let bone = if t < hock {
                    leg.lower
                } else if t < fetlock {
                    leg.cannon
                } else {
                    leg.foot
                };
                flesh.push(Flesh {
                    bone,
                    a: side(vec3(a[0], a[1], a[2])),
                    b: side(vec3(b[0], b[1], b[2])),
                    ra: a[3] + more(t),
                    rb: b[3] + more(t + 0.25),
                    wide: a[4],
                    // One leg, not a row of rings.
                    soft: if n == 0 { soft } else { -soft },
                    flush: false,
                });
            }
            let toe = if hind == 0 { e } else { v(s.hind[4]) };
            let digits = if s.coat.kind == crate::stock_coat::Kind::Llama {
                crate::llama::digits(toe, s.hooves[hind])
            } else {
                s.hooves[hind].flesh(toe)
            };
            for f in digits {
                flesh.push(Flesh {
                    bone: leg.foot,
                    a: side(f.a),
                    b: side(f.b),
                    ..f
                });
            }
        }

        let on_head = |flesh: &[Flesh]| -> Vec<Flesh> {
            let mut f = flesh.to_vec();
            f.retain(|f| f.bone == bone::HEAD);
            f
        };
        let head = |a: Vec3, b: Vec3, ra: f32, rb: f32, soft: f32| Flesh {
            bone: bone::HEAD,
            a,
            b,
            ra: ra * k,
            rb: rb * k,
            wide: 1.0,
            soft: soft * k,
            flush: false,
        };
        let skull = on_head(&flesh);
        let gaze = v(s.gaze).normalize();
        let eye = surface(&skull, at(s.eye), gaze) - gaze * s.deep * s.eye_radius;
        // Ahead and up along the teeth.
        let ahead = (at([0.0, 1.0, 0.0]) - at([0.0; 3])) / k;
        let rise = (at([0.0, 0.0, 1.0]) - at([0.0; 3])) / k;

        let mut hollows = Vec::new();
        for m in [1.0f32, -1.0] {
            let side = |p: Vec3| if m > 0.0 { p } else { mirror(p) };
            match &s.muzzle {
                Muzzle::Mirror(comma) => {
                    let way = (Vec3::X * 0.8 + ahead * 0.75 + rise * 0.1).normalize();
                    let rim = comma.map(|(p, r)| (surface(&skull, at(p), way), r));
                    for w in rim.windows(2) {
                        hollows.push(head(side(w[0].0), side(w[1].0), w[0].1, w[1].1, 4.0));
                    }
                    // The way in, from the widest place.
                    let (p, r) = rim[1];
                    let deep = p - ahead * 46.0 * k - Vec3::X * 14.0 * k;
                    hollows.push(head(side(p), side(deep), r * 0.95, r * 0.7, 4.0));
                }
                Muzzle::Disc(p, r) => {
                    let p = surface(&skull, at(*p), ahead);
                    let deep = p - ahead * 5.0 * r * k;
                    let out = p + ahead * r * 0.6 * k;
                    hollows.push(head(side(out), side(deep), r * 1.05, r * 0.8, 0.35 * r));
                }
            }
        }
        // The lips: a rolled edge above and below, then the line between.
        let ([front, corner], [cut, above, below]) = s.lips;
        let line = |skull: &[Flesh], inside: f32| -> Vec<Vec3> {
            (-16..=16)
                .map(|i| {
                    let a = i as f32 / 16.0;
                    let from = at(front).lerp(at(corner), a.abs().powf(1.7)) * vec3(0.0, 1.0, 1.0);
                    let round = (a * 3.2).clamp(-1.52, 1.52);
                    let way = Vec3::X * round.sin() + ahead * round.cos();
                    surface(skull, from, way) - way * inside * k
                })
                .collect()
        };
        for (inside, up, r) in [
            (0.70 * above, 0.95 * above, above),
            (0.72 * below, -below, below),
        ] {
            if r <= 0.0 {
                continue;
            }
            let edge = line(&skull, inside);
            for (i, w) in edge.windows(2).enumerate() {
                let thin = |i: usize| r * (1.0 - 0.45 * (i as f32 / 16.0 - 1.0).abs().powi(3));
                let up = rise * up * k;
                flesh.push(head(w[0] + up, w[1] + up, thin(i), thin(i + 1), 9.0));
            }
        }
        let skull = on_head(&flesh);
        let mut lip = line(&skull, 0.0);
        for _ in 0..3 {
            let was = lip.clone();
            for i in 1..was.len() - 1 {
                lip[i] = (was[i - 1] + was[i] * 2.0 + was[i + 1]) * 0.25;
            }
        }
        for (i, w) in lip.windows(2).enumerate() {
            let r = |i: usize| cut * (1.0 - 0.45 * (i as f32 / 16.0 - 1.0).abs().powi(4));
            hollows.push(head(w[0], w[1], r(i), r(i + 1), 2.5));
        }
        hollows.append(&mut pits);
        // Flat soles: all below the ground is cut away.
        let deep = 6.0;
        hollows.push(Flesh {
            bone: legs[0].foot,
            a: vec3(0.0, -deep, -1.5),
            b: vec3(0.0, -deep, 1.5),
            ra: deep,
            rb: deep,
            wide: 1.0,
            soft: 0.004,
            flush: false,
        });

        let horn: Vec<[f32; 5]> = s
            .horn
            .iter()
            .map(|&([x, z, y], r)| [x, z, y, r, 0.0])
            .collect();
        let horn: Vec<(Vec3, f32)> = if horn.is_empty() {
            Vec::new()
        } else {
            let end = horn[horn.len() - 1];
            let smooth = curve(&horn).map(|(a, ..)| a).chain([end]);
            smooth
                .map(|[x, z, y, r, _]| (at([x, z, y]), r.max(1.0) * k))
                .collect()
        };
        let antlers = if horn.is_empty() {
            Vec::new()
        } else {
            let other = horn.iter().map(|&(p, r)| (mirror(p), r)).collect();
            vec![horn, other]
        };
        let mut plan = Self {
            name: s.name,
            seed,
            bones,
            flesh,
            hollows,
            legs,
            mass: s.mass,
            hip: s.hind[0][1],
            mouth: at(s.mouth),
            eyes: [eye, mirror(eye)],
            eye_radius: s.eye_radius,
            sight: s.sight,
            gaze,
            lean: s.lean,
            ribs: s.ribs,
            antlers,
            locks: s.locks,
            ear: s.ear_cup,
            easy: s.easy,
            high: s.high,
            graze: s.graze,
            bow: s.bow,
            flag: s.flag,
            gaits: s.gaits,
            skin: Skin::stock(seed, s.coat),
            paws: None,
            whiskers: (at(s.whiskers.0), s.whiskers.1),
        };
        plan.sockets();
        plan.flush();
        plan.run_on();
        plan.scale(s.size * (0.97 + 0.06 * dice(seed, 3)));
        plan
    }
}

impl Hoof {
    /// Both claws and the dewclaws of a left foot whose toe is here.
    fn flesh(&self, toe: Vec3) -> Vec<Flesh> {
        let mut all = Vec::new();
        let mut put = |a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32, soft: f32| {
            all.push(Flesh {
                bone: 0,
                a,
                b,
                ra,
                rb,
                wide,
                soft,
                flush: false,
            });
        };
        let Self {
            half: r,
            long,
            high,
            apart,
            dew,
        } = *self;
        for m in [-1.0f32, 1.0] {
            let p = |x: f32, y: f32, back: f32| toe + vec3(m * x, y, -back);
            let x = 0.5 * apart;
            // Front wall down to the toe, then the sole back to the heel.
            put(
                p(x * 0.86, high, long * 0.52),
                p(x * 0.93, r * 0.62, r * 0.95),
                r * 0.94,
                r * 0.92,
                0.92,
                0.004,
            );
            put(
                p(x * 0.93, r * 0.62, r * 0.95),
                p(x, r * 0.72, long - r),
                r * 0.92,
                r,
                0.98,
                0.004,
            );
            put(
                p(x * 0.86, high, long * 0.52),
                p(x, r * 0.85, long - r),
                r * 0.94,
                r * 0.98,
                1.0,
                0.006,
            );
            let [up, back, d] = dew;
            put(
                p(x * 1.02, up, back),
                p(x * 1.08, up - d * 1.3, back + d * 0.6),
                d * 1.1,
                d * 0.62,
                1.0,
                0.006,
            );
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use crate::flesh::field;
    use crate::{Breed, Plan, bone};
    use bevy_math::vec3;

    /// How high the back is every two centimetres, from the withers to the
    /// tail, in millimetres.
    fn back(plan: &Plan) -> Vec<f32> {
        let from = plan.bones[bone::TAIL].head.z + 0.10;
        let to = plan.bones[bone::CHEST].tail.z - 0.10;
        (0..=((to - from) / 0.02) as usize)
            .map(|i| {
                let z = from + 0.02 * i as f32;
                let (mut low, mut high) = (0.9 * plan.hip, 2.4);
                for _ in 0..24 {
                    let y = 0.5 * (low + high);
                    if field(&plan.flesh, vec3(0.0, y, z)) < 0.0 {
                        low = y;
                    } else {
                        high = y;
                    }
                }
                low * 1000.0
            })
            .collect()
    }

    #[test]
    fn a_back_does_not_run_in_waves() {
        // The withers of a bull and the hump of a bison are lumps by right.
        for (plan, most) in [
            (Plan::cow(1), 25.0),
            (Plan::bull(1, Breed::Holstein), 45.0),
            (Plan::pig(1), 14.0),
            (Plan::boar(1), 25.0),
            (Plan::bison(1), 38.0),
            (Plan::buffalo(1), 27.0),
        ] {
            let line = back(&plan);
            // How much the back bends over sixteen centimetres, and how fast that
            // changes: an even back bends slowly, a lumpy one to and fro.
            let bend = |i: usize| line[i - 4] + line[i + 4] - 2.0 * line[i];
            let worst = (9..line.len() - 15)
                .map(|i| (bend(i + 6) - bend(i)).abs())
                .fold(0.0, f32::max);
            assert!(
                worst < most,
                "{} has a lump in its back: {worst} mm",
                plan.name
            );
        }
    }
}
