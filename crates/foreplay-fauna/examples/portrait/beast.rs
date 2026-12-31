//! A furred animal of the game as it grew, walking, in metres: every hair of
//! its coat a strand of its own with a dark root, a pale band and a dark tip.
//! It goes along +z through fresh snow.

use crate::eye;
use crate::macaw::noise;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};

use foreplay_fauna::{Body, Head, Intent, Plan, Pose, Soft, Walker, Wild, bone};
use std::f32::consts::{PI, TAU};

pub const HIDE: u16 = 0;
pub const HAIR: u16 = 1;
pub const SNOW: u16 = 2;
const BLADE: u16 = 3;
const SOIL: u16 = 4;
/// An ear: light comes through it.
const THIN: u16 = 9;
/// Left and right.
pub const TRUNK: u16 = 5;

/// Skin so thin that the sun comes through.
const EAR: u16 = 8;
pub const EARTH: u16 = 6;
pub const GRASS: u16 = 7;

/// How deep the snow lies.
const DEEP: f32 = 0.030;

fn hash(p: Vec3) -> f32 {
    crate::macaw::hash(p.x + 0.137 * p.z, p.y + 7.31 * p.z)
}

/// Smooth noise in space, a vector of it.
fn flow(p: Vec3) -> Vec3 {
    let one = |k: f32| {
        noise(vec2(p.x + 0.61 * p.y + k, p.z - 0.47 * p.y + 1.7 * k)) * 0.6
            + noise(vec2(
                p.y * 0.9 - 0.4 * p.x + 3.1 * k,
                p.z * 0.7 + p.x * 0.5 - k,
            )) * 0.6
    };
    vec3(one(1.0), one(13.0), one(29.0))
}

pub fn ground(p: Vec2) -> f32 {
    0.045 * noise(p * 0.55) + 0.016 * noise(p * 1.7 + 3.0)
}

/// Whether it lives on a meadow and not in the winter wood.
pub fn grazes(name: &str) -> bool {
    matches!(name, "cow" | "bull" | "calf" | "pig" | "boar" | "bison" | "buffalo" | "wildebeest" | "gazelle" | "giraffe" | "bighorn ram" | "llama")
}

/// Whose coat grows in two layers, underfur and guard hairs, each hair at its
/// measured length on a body built bare: see [`pelt`]. An animal joins once
/// the flesh of its plan is that of a shorn one, and no more its fur's.
fn layered(name: &str) -> bool {
    matches!(name, "brown bear" | "polar bear" | "house mouse" | "brown rat" | "lynx" | "bobcat" | "house cat" | "leopard" | "tiger" | "bull elk" | "cow elk" | "red stag")
}

/// The colour of one hair where the whole coat has this one.
fn shallow(plan: &Plan, colour: Vec3) -> Vec3 {
    let shy = if deer(plan.name) {
        0.70
    } else if plan.name == "riding horse" {
        0.90
    } else {
        return colour;
    };
    let most = colour.max_element().max(1e-4);
    (colour / most).powf(shy) * most
}

/// Whose coat is of coarse hairs that lie along the body one over another, so
/// that only their ends are seen: see [`laid`].
fn deer(name: &str) -> bool {
    name.starts_with("white-tailed")
}

pub struct Beast {
    pub tris: Vec<Tri>,
    pub head: Vec3,
    pub body: Vec3,
    /// The middle of its left front paw.
    pub paw: Vec3,
    /// The left eye.
    pub eye: Vec3,
    /// Where its nose points.
    pub ahead: Vec3,
    /// How the head is turned and where it begins, from the plan to here.
    pub posed: (Quat, Vec3),
    /// Whether light shines through long pale hair.
    pub mane: bool,
    /// Whether its nose is wet and coarsely cobbled.
    pub wet: bool,
    /// Whether its nose is seen from close by.
    pub cobbled: bool,
    /// Bare skin with pores and fine wrinkles shows between thin hair.
    pub rind: bool,
}

/// How thick its hairs are beside those of a wolf.
fn fine_of(plan: &Plan) -> f32 {
    match plan.name {
        "snowshoe hare" => 0.26,
        "red squirrel" => 0.15,
        "house mouse" => 0.11,
        "brown rat" => 0.13,
        "coyote" => 0.86,
        "dog" if plan.skin.lean => 0.62,
        "house cat" => 0.62,
        "red fox" => 0.56,
        "cartoon fox" => 0.66,
        _ => 1.0,
    }
}

impl Beast {
    pub fn new(plan: &Plan, cell: f32, hairs: usize, near: f32, time: f32, (summer, still): (bool, bool), rng: &mut Rng) -> Self {
        let grown = {
            let mut p = plan.clone();
            // Without a number only the lower legs grow, and the head on which
            // the eyes lie.
            let low = 0.42 * plan.hip;
            p.flesh.retain(|f| if near.is_nan() { f.bone == bone::HEAD || f.a.y.min(f.b.y) < low && plan.legs.iter().any(|l| [l.lower, l.cannon, l.foot].contains(&f.bone)) } else { f.a.z.min(f.b.z) > near });
            p.grow_traced(cell)
        };
        let mut walker = Walker::new(plan, vec3(0.0, ground(Vec2::ZERO), 0.0), 0.0);
        // `TURN=yaw,nod`: it stands, with its head turned so, to be laid over a
        // photograph (see `tools/README.md`); two more numbers lean its left and
        // its right ear, round the way it looks, and a fifth is how much of the
        // turn the neck takes.
        let turn: Option<Vec<f32>> = std::env::var("TURN")
            .ok()
            .map(|t| t.split(',').map(|v| v.parse().expect("TURN is two to five numbers")).collect());
        let stands = still || turn.is_some() || matches!(plan.name, "snowshoe hare" | "red squirrel" | "house mouse" | "brown rat");
        let want = Intent::go(if stands { 0.0 } else { 1.05 });
        // A wolf looks where it goes.
        let want = if plan.is_dog() || plan.name == "dog" {
            want.head(Head::Up)
        } else {
            want
        };
        let mut prints: Vec<Vec3> = Vec::new();
        // Fat that swings remembers the last second or two.
        let mut soft = (!plan.soft_parts().is_empty()).then(|| Soft::new(plan, &grown));
        let steps = (time * 120.0) as usize;
        for k in 0..steps {
            walker.step(1.0 / 120.0, &want, ground);
            if let Some(s) = soft.as_mut().filter(|_| k + 180 > steps && k + 1 < steps) {
                s.posed(&grown, &walker.pose(), walker.standing(), 1.0 / 120.0);
            }
            for (p, on) in walker.hooves().into_iter().zip(walker.standing()) {
                if on && prints.iter().all(|q| q.distance(p) > 0.03) {
                    prints.push(p);
                }
            }
        }
        let farm = grazes(plan.name);
        // GAPE=0.8 opens its jaws, if it has any that open.
        if let Some(gape) = std::env::var("GAPE").ok().and_then(|g| g.parse().ok()) {
            for _ in 0..200 {
                walker.opens(gape);
                walker.step(0.005, &Intent::STAND, |_| 0.0);
            }
        }
        let mut pose = walker.pose();
        if let Some(t) = &turn {
            let neck = t.get(4).copied().unwrap_or(0.65);
            // Cattle nod in the plane they look along, however far they turn.
            let cattle = farm && !matches!(plan.name, "pig" | "boar");
            let turned = |share: f32| Quat::from_rotation_y(t[0] * share) * Quat::from_rotation_x(t[1] * share);
            let mut sum = 0.0;
            for (first, share) in [(bone::NECK, 0.54 * neck), (bone::NAPE, 0.46 * neck), (bone::HEAD, 1.0 - neck)] {
                let by = if cattle {
                    turned(sum + share) * turned(sum).inverse()
                } else {
                    turned(share)
                };
                sum += share;
                let about = pose.joints[first].1;
                let (on, rest) = pose.joints.split_at_mut(bone::EAR_R + 1);
                let jaw = plan.jaw().map(|j| &mut rest[j - bone::EAR_R - 1]);
                for joint in on[first..].iter_mut().chain(jaw) {
                    *joint = (by * joint.0, by * (joint.1 - about) + about);
                }
            }
            let skull = plan.bones[bone::HEAD];
            let along = (skull.tail - skull.head).normalize();
            // Cattle look out over their nose, which hangs.
            let looks = if cattle { Quat::from_rotation_x(0.38) * along.cross(Vec3::X) } else { along };
            let ahead = pose.joints[bone::HEAD].0 * looks;
            for (id, lean) in [bone::EAR_L, bone::EAR_R].into_iter().zip(t.iter().skip(2)) {
                pose.joints[id].0 = Quat::from_axis_angle(ahead, *lean) * pose.joints[id].0;
            }
            // An ear that listens behind is turned on its own root.
            for (id, twist) in [bone::EAR_L, bone::EAR_R].into_iter().zip(t.iter().skip(5)) {
                let ear = plan.bones[id];
                let axis = pose.joints[id].0 * (ear.tail - ear.head).normalize();
                pose.joints[id].0 = Quat::from_axis_angle(axis, *twist) * pose.joints[id].0;
            }
            // And one that listens in front is swung towards the face.
            for (id, swing) in [bone::EAR_L, bone::EAR_R].into_iter().zip(t.iter().skip(7)) {
                let ear = plan.bones[id];
                let axis = pose.joints[id].0 * (ear.tail - ear.head).normalize();
                let about = axis.cross(ahead).normalize_or(Vec3::Y);
                pose.joints[id].0 = Quat::from_axis_angle(about, *swing) * pose.joints[id].0;
            }
        }
        // `FEET=7,0,-1,-6`: degrees each leg swings back from its hip, to stand
        // as the one on the photograph.
        if let Ok(feet) = std::env::var("FEET") {
            for (leg, by) in plan.legs.iter().zip(feet.split(',')) {
                let by: f32 = by.parse().expect("FEET is four angles");
                let by = Quat::from_rotation_x(by.to_radians());
                let about = pose.joints[leg.upper].1;
                for id in [leg.upper, leg.lower, leg.cannon, leg.foot] {
                    let joint = &mut pose.joints[id];
                    *joint = (by * joint.0, by * (joint.1 - about) + about);
                }
            }
        }
        // One laid over a photograph stands still.
        let (posed, tips) = match soft.filter(|_| turn.is_none() && std::env::var("FEET").is_err()) {
            Some(mut s) => (s.posed(&grown, &pose, walker.standing(), 1.0 / 120.0), s.tips(&grown)),
            None => (grown.posed(&pose), Vec::new()),
        };
        let (mut tris, eye) = Self::covered(plan, &grown, &pose, (&posed, &tips), (hairs, near.is_nan(), 1.0), rng);
        let ahead = pose.joints[bone::HEAD].0 * (plan.bones[bone::HEAD].tail - plan.bones[bone::HEAD].head);
        let (turn, start) = pose.joints[bone::HEAD];
        let nose = plan.bones[bone::HEAD].tail - plan.bones[bone::HEAD].head;
        let head = start + turn * nose * 0.45;
        let body = pose.joints[bone::LOIN].1;
        let paw = {
            let on = |i: &usize| usize::from(grown.vertices[*i].bones[0]) == plan.legs[0].foot;
            let all: Vec<Vec3> = (0..posed.len()).filter(on).map(|i| posed[i].0).collect();
            all.iter().sum::<Vec3>() / all.len().max(1) as f32
        };
        let fine = fine_of(plan);
        if farm && !savanna(plan.name) {
            let from = if near > -5.0 { 700_000 } else { 1_600_000 };
            meadow(&mut tris, body, &walker.hooves(), from, rng);
        } else if savanna(plan.name) {
            plain(&mut tris, body, rng);
        } else {
            // It carries a hare on its broad feet.
            let short = plan.name == "dog" && plan.hip < 0.35;
            let deep = if fine < 0.5 || still || short { 0.15 } else { fine };
            if summer {
                crate::floor::lay(&mut tris, body, ground, rng);
            } else {
                snow(&mut tris, body, &prints, deep);
            }
            woods(&mut tris, body, rng);
        }
        Self {
            tris,
            head,
            body,
            paw,
            eye,
            ahead: ahead.normalize(),
            mane: plan.has_mask() || plan.name == "polar bear",
            wet: (plan.name.ends_with("elk") || plan.name == "red stag"),
            cobbled: plan.name == "male grey wolf",
            rind: plan.name == "pig",
            posed: (turn, start - turn * plan.bones[bone::HEAD].head),
        }
    }

    /// Nothing of it but how it looks: see [`Beast::matter`].
    pub fn shell(plan: &Plan) -> Self {
        Self {
            tris: Vec::new(),
            head: Vec3::ZERO,
            body: Vec3::ZERO,
            paw: Vec3::ZERO,
            eye: Vec3::ZERO,
            ahead: Vec3::Z,
            mane: plan.has_mask() || plan.name == "polar bear",
            wet: false,
            cobbled: false,
            rind: false,
            posed: (Quat::IDENTITY, Vec3::ZERO),
        }
    }

    /// Its skin in this pose with every hair of its coat and its eyes, and
    /// where the left eye is.
    pub fn coated(plan: &Plan, grown: &Body, pose: &Pose, hairs: usize, rng: &mut Rng) -> (Vec<Tri>, Vec3) {
        Self::covered(plan, grown, pose, (&grown.posed(pose), &[]), (hairs, false, 1.0), rng)
    }

    /// The same seen from further off: fewer hairs, each `thick` times as wide.
    pub fn coated_afar(plan: &Plan, grown: &Body, pose: &Pose, (hairs, thick): (usize, f32), rng: &mut Rng) -> Vec<Tri> {
        Self::covered(plan, grown, pose, (&grown.posed(pose), &[]), (hairs, false, thick), rng).0
    }

    /// The same, where its skin has been moved to these places and the ends of
    /// its long hair by so much more, if they are given; `bald` leaves
    /// the head without hair.
    fn covered(plan: &Plan, grown: &Body, pose: &Pose, (posed, tips): (&[(Vec3, Vec3, Vec3)], &[Vec3]), (hairs, bald, thick): (usize, bool, f32), rng: &mut Rng) -> (Vec<Tri>, Vec3) {
        let farm = grazes(plan.name);
        let sparse = plan.skin.sparse();
        let shade = if sparse {
            0.0
        } else if plan.name == "dog" {
            0.30
        } else if plan.name == "riding horse" {
            0.40
        } else {
            0.72
        };
        let solved = plan.has_mask();
        let (mut tris, mut bits) = (Vec::new(), Vec::new());
        let balls: Vec<_> = grown.eyes.iter().map(|e| e.indices.clone()).collect();
        for (k, t) in grown.indices.chunks(3).enumerate() {
            let c = [t[0], t[1], t[2]].map(|i| {
                let v = &grown.vertices[i as usize];
                Corner {
                    p: posed[i as usize].0,
                    n: posed[i as usize].1,
                    colour: shallow(plan, v.colour)
                        * (1.0
                            - if !solved {
                                shade
                            } else if (bone::EAR_L..=bone::EAR_R).contains(&usize::from(v.bones[0])) {
                                0.20
                            } else if layered(plan.name) && usize::from(v.bones[0]) == bone::HEAD {
                                0.35
                            } else {
                                // White hair is never dark to the skin.
                                shade * (1.0 - 0.65 * smooth(0.35, 0.60, v.colour.min_element()))
                            } * smooth(0.003, 0.016, v.hair)),
                    uv: vec2(v.rough, v.hair),
                }
            });
            let ball = balls.iter().any(|b| b.contains(&(3 * k)));
            // The leather of a nose is painted finer than the skin is.
            let v = [t[0], t[1], t[2]].map(|i| &grown.vertices[i as usize]);
            if !ball
                && v.iter().all(|v| usize::from(v.bones[0]) == bone::HEAD && v.loose == 0.0)
                // Whiskers have a colour of their own.
                && !v.iter().all(|v| v.hair == 0.0 && v.rough == 0.5)
                && v.iter().any(|v| plan.painted(v.pos, v.normal).is_some_and(|s| s.1 < 0.002 || s.2 > 0.70))
            {
                finer(&mut bits, plan, v, c);
            }
            let ear = [bone::EAR_L, bone::EAR_R].contains(&(grown.vertices[t[0] as usize].bones[0] as usize));
            // Ours take the place of the plain dark balls.
            tris.push(Tri {
                c: if ball { [c[0]; 3] } else { c },
                kind: if farm && ear {
                    THIN
                } else if ear && !plan.is_dog() {
                    EAR
                } else {
                    HIDE
                },
            });
        }
        // After all the others: hairs know their triangle by its number.
        tris.append(&mut bits);
        let ahead = plan.bones[bone::HEAD].tail - plan.bones[bone::HEAD].head;
        let ahead = pose.joints[bone::HEAD].0 * ahead;
        for e in &grown.eyes {
            let (at, turn) = e.posed(&grown.rest, &pose);
            let (long, open) = (e.radius, 0.80 * e.radius);
            eye::set(
                &mut tris,
                e.who,
                at,
                [turn * Vec3::Z, ahead],
                [long, open],
                |p| p,
            );
        }
        // The hair of a hare is a third as thick as a wolf's.
        let fine = fine_of(plan);
        let male = plan.drawn_lids();
        let lion = plan.name == "lion";
        let small = matches!(plan.name, "coyote" | "red fox" | "cartoon fox");
        // How much a place belongs to the whisker pads of a mouse: thin tousled
        // fur over rosy skin, which grows away from their middle.
        let pad = |p: Vec3| {
            if !matches!(plan.name, "house mouse" | "brown rat") {
                return (0.0, 0.0, Vec3::ZERO);
            }
            let (root, long) = plan.whiskers;
            let from = p - (root - Vec3::Z * 0.075 * long);
            let from = vec3(0.0, from.y, from.z);
            (smooth(0.25 * long, 0.13 * long, from.length()), smooth(0.20 * long, 0.05 * long, from.length()), pose.joints[bone::HEAD].0 * from.normalize_or(Vec3::Z))
        };
        // Brows, lids and lips that move are on bones of their own.
        let on_head = |i: usize| {
            let on = usize::from(grown.vertices[i].bones[0]);
            on == bone::HEAD || on >= bone::LEGS && plan.bones[on].parent == Some(bone::HEAD)
        };
        let area = |t: &Tri| (t.c[1].p - t.c[0].p).cross(t.c[2].p - t.c[0].p).length() * 0.5;
        let skin: Vec<(usize, f32)> = grown
            .indices
            .chunks(3)
            .enumerate()
            .filter(|(_, t)| {
                let furry = |i: &u32| grown.vertices[*i as usize].hair > 0.001 * fine;
                if bald && usize::from(grown.vertices[t[0] as usize].bones[0]) == bone::HEAD {
                    return false;
                }
                // On a painted face every hair is asked by itself.
                let v = &grown.vertices[t[0] as usize];
                if solved && usize::from(v.bones[0]) == bone::HEAD && plan.painted(v.pos, v.normal).is_some() { t.iter().any(furry) } else { t.iter().all(furry) }
            })
            .map(|(k, t)| {
                let long = t.iter().map(|&i| grown.vertices[i as usize].hair).fold(0.0, f32::max);
                // A tail that is all hair needs more of it.
                let tail = usize::from(grown.vertices[t[0] as usize].bones[0]) == bone::TAIL;
                let more = if plume_of(plan) && tail { 7.0 } else if tail && plan.skin.lean { 2.4 } else { 1.0 };
                // The fur round the eyes of a male wolf is seen from close by.
                let eye = plan.eyes.map(|e| e.distance(grown.vertices[t[0] as usize].pos));
                let near = smooth(0.060, 0.035, eye[0].min(eye[1]));
                let more = if male { more * (1.0 + 1.6 * near) } else { more };
                // The short fur of a lion's face, seen from close by.
                let head = (0..3).all(|j| usize::from(grown.vertices[t[j] as usize].bones[0]) == bone::HEAD);
                let more = if solved && head && (long < 0.020 || !lion) { 4.0 } else if lion && long > 0.05 && head && grown.vertices[t[0] as usize].normal.y > 0.3 { 5.0 } else if lion && long > 0.05 || solved && matches!(usize::from(grown.vertices[t[0] as usize].bones[0]), bone::NECK | bone::NAPE) { 2.0 } else { more };
                // The black tufts on the ears of a bobcat are dense.
                let v = &grown.vertices[t[0] as usize];
                let tuft = plan.name == "bobcat" && (bone::EAR_L..=bone::EAR_R).contains(&usize::from(v.bones[0])) && v.colour.max_element() < 0.08 && long > 0.016;
                let more = if tuft { 90.0 } else { more };
                let more = if head { more * (1.0 + 0.4 * pad(v.pos).0) } else { more };
                // A pig's legs and belly are nearly bare: skin with a hair here and there.
                let more = if sparse && !head {
                    let low = smooth(0.42, 0.26, v.pos.y);
                    more * 0.46 * (1.0 - 0.60 * low)
                } else {
                    more
                };
                (k, area(&tris[k]) * (0.016 / long).clamp(0.45, 4.5) * more)
            })
            .collect();
        let all: f32 = skin.iter().map(|s| s.1).sum();
        let mut due = 0.0;
        // The dark hairs of a cat, a zebra or an ox are dark to the root, and so is
        // the mane of an elk; a wolf's coat is banded.
        // A dog's are of one colour.
        let grey = if plan.name == "dog" {
            -1.0
        } else if farm || matches!(plan.skin.wild, Some(Wild::Cat(_))) || matches!(plan.name, "zebra" | "spotted hyena") {
            0.0
        } else if (plan.name.ends_with("elk") || plan.name == "red stag") {
            0.04
        } else if plan.name == "red fox" {
            0.10
        } else {
            0.34
        };
        // How far one hair is from the next in colour: little on a fox, whose
        // fine fur is all of one glow.
        let soft = if plan.name == "red fox" { 0.35 } else { 1.0 };
        // The hair before this one: its first triangle, its root, how far its end
        // swings, and its length.
        let mut last: Option<(usize, Vec3, Vec3, f32)> = None;
        for (k, a) in skin {
            due += a / all * hairs as f32 * if sparse { 0.110 } else { 1.0 };
            while due >= 1.0 {
                due -= 1.0;
                swung(&mut tris, last.take());
                let (mut u, mut v) = (rng.next(), rng.next());
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let ids = [0, 1, 2].map(|j| grown.indices[3 * k + j] as usize);
                let w = [1.0 - u - v, u, v];
                let mix =
                    |f: &dyn Fn(usize) -> Vec3| -> Vec3 { (0..3).map(|j| f(ids[j]) * w[j]).sum() };
                let root = mix(&|i| posed[i].0);
                let n = mix(&|i| posed[i].1).normalize_or(Vec3::Y);
                let lie = mix(&|i| posed[i].2);
                // In a crease the skin has turned further than its normals: there
                // the hair stands on the skin as it is, or it would grow inwards.
                let c = &tris[k].c;
                let flat = (c[1].p - c[0].p).cross(c[2].p - c[0].p).normalize_or(n);
                // Which side of it is out is known from the animal at rest: in a
                // deep fold the normals themselves may have turned inwards.
                let r = ids.map(|i| &grown.vertices[i]);
                let out = (r[1].pos - r[0].pos).cross(r[2].pos - r[0].pos).dot(r[0].normal + r[1].normal + r[2].normal) >= 0.0;
                let flat = if out { flat } else { -flat };
                let n = n
                    .lerp(flat, smooth(0.96, 0.80, flat.dot(n)))
                    .normalize_or(n);
                let lie = (lie - n * lie.dot(n)).normalize_or(lie);
                // On the crown of a coyote and a fox it stands half up.
                let lie = if small && on_head(ids[0]) {
                    let long = grown.vertices[ids[0]].hair;
                    let up = smooth(0.30, 0.75, n.y) * smooth(0.006 * fine, 0.012 * fine, long);
                    (lie + n * 0.7 * up).normalize_or(lie)
                } else {
                    lie
                };
                let colour = mix(&|i| grown.vertices[i].colour);
                let long = (0..3)
                    .map(|j| grown.vertices[ids[j]].hair * w[j])
                    .sum::<f32>();
                // Every hair of a painted face has the colour of its own place.
                let on_skin = on_head(ids[0]) && !balls.iter().any(|b| b.contains(&(3 * k)));
                let (colour, long) = match on_skin.then(|| plan.painted(mix(&|i| grown.vertices[i].pos), mix(&|i| grown.vertices[i].normal))) {
                    Some(Some((c, l, _))) => (c, l),
                    _ => (colour, long),
                };
                let (rosy, bare, out) = if on_skin { pad(mix(&|i| grown.vertices[i].pos)) } else { (0.0, 0.0, Vec3::ZERO) };
                // Thinnest in the middle, where the whiskers stand.
                if rosy > 0.0 && rng.next() < 0.60 * bare {
                    continue;
                }
                // Skin shows its own colour there, the hair keeps that of the fur.
                let fur = if rng.next() < 0.62 { vec3(0.330, 0.255, 0.175) } else { vec3(0.085, 0.060, 0.048) };
                let colour = if rosy > 0.0 { colour.lerp(fur, (0.90 - 0.35 * rng.next()) * rosy) } else { colour };
                let lie = if rosy > 0.0 {
                    let stray = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
                    let way = lie.lerp(out * (1.0 - 0.45 * bare) + stray * 1.9, 0.85 * rosy);
                    (way - n * (way.dot(n) - 0.35 * rosy)).normalize_or(lie)
                } else {
                    lie
                };
                if long < 0.001 * fine {
                    continue;
                }
                // Pale tips among the russet, hair by hair.
                let colour = if plan.name == "red fox" && on_skin && rng.next() < 0.26 * plan.frosted(mix(&|i| grown.vertices[i].pos)) {
                    colour.lerp(vec3(0.86, 0.60, 0.40), 0.75)
                } else {
                    colour
                };
                // None of a fox's hangs across its eye.
                let long = if plan.name == "red fox" && on_skin {
                    let at = mix(&|i| grown.vertices[i].pos);
                    let off = plan.eyes.iter().map(|e| e.distance(at)).fold(1.0, f32::min);
                    if off < 1.12 * plan.eye_radius {
                        continue;
                    }
                    long.min(0.0010 + 0.36 * (off - 1.12 * plan.eye_radius))
                } else {
                    long
                };
                // Nor does that of its throat grow up through its cheek.
                if plan.name == "red fox" && !on_skin {
                    let at = mix(&|i| grown.vertices[i].pos);
                    if plan.eyes.iter().any(|e| e.distance(at) < 5.2 * plan.eye_radius) {
                        continue;
                    }
                }
                // Locks are laid as it stands, where the skin of the nape stretches too.
                // Those on a pig are pale at the end.
                let colour = if sparse {
                    colour.lerp(vec3(0.90, 0.840, 0.835), 0.70 * smooth(0.36, 0.66, colour.max_element()))
                } else {
                    colour
                };
                // Single long bristles stand along its neck, back and rump, and
                // show against the light.
                let (long, lie) = if sparse && !on_skin && n.y > 0.55 && rng.next() < 0.07 * smooth(0.55, 0.85, n.y) {
                    (0.028 + 0.024 * rng.next(), (lie + n * (0.35 + 0.6 * rng.next())).normalize_or(lie))
                } else {
                    (long, lie)
                };
                // Colours are as measured on the whole coat. Hairs hand light on to
                // each other, which deepens them: so one alone is less deep.
                let colour = if deer(plan.name) {
                    let pick = rng.next();
                    plan.skin.one_hair(colour, mix(&|i| grown.vertices[i].pos), usize::from(grown.vertices[ids[0]].bones[0]), pick)
                } else {
                    colour
                };
                let colour = shallow(plan, colour);
                if !tips.is_empty() && long > 0.025 {
                    last = Some((tris.len(), root, mix(&|i| tips[i]), long));
                }
                let mixed = if plan.is_dog() { 1.0 } else { 0.0 };
                let plume = plume_of(plan)
                    && usize::from(grown.vertices[ids[0]].bones[0]) == bone::TAIL
                    && long > 0.012;
                let on = usize::from(grown.vertices[ids[0]].bones[0]);
                let bear = matches!(plan.name, "brown bear" | "polar bear");
                if layered(plan.name) && long > if bear { 0.005 } else if on == bone::HEAD && matches!(plan.name, "lynx" | "bobcat") { 0.002 } else if matches!(plan.name, "leopard" | "tiger") { 0.0105 } else { 0.013 * fine } {
                    let fall = if bear {
                        // A bear's is long enough to fall under its own weight.
                        // On crown and cheeks it stands out, and closes the step to
                        // the ruff behind.
                        let rim = if on == bone::HEAD { smooth(0.030, 0.060, long) } else { 0.0 };
                        Fall { stand: 0.62 + 0.95 * rim, salt: 1.0, hang: smooth(0.030, 0.075, long) * (1.0 - 0.65 * rim), tufted: false, sleek: 0.0 }
                    } else if !matches!(plan.name, "lynx" | "bobcat" | "house cat" | "leopard" | "tiger") {
                        // A ruff hangs; it does not bristle.
                        let stand = if matches!(on, bone::HEAD | bone::NAPE | bone::NECK) { 0.55 } else { STAND };
                        // A rat's lies sleek along its body.
                        let (stand, sleek) = if plan.name == "brown rat" { (0.60 * stand, 0.45) } else { (stand, 0.0) };
                        Fall { stand, salt: 1.0, hang: 0.0, tufted: false, sleek }
                    } else {
                        // Close on the face, in small locks; a ruff hangs and does not bristle.
                        let (stand, salt) = match on {
                            bone::HEAD => {
                                let deep = smooth(0.008, 0.022, long);
                                (0.26 + deep * (0.74 - 0.62 * smooth(0.024, 0.045, long)), 0.10 + 0.30 * deep)
                            }
                            bone::NAPE | bone::NECK => (0.55, 0.8),
                            // Dense and soft: its tufts hardly part.
                            _ => (STAND, 0.25),
                        };
                        if matches!(plan.name, "house cat" | "leopard" | "tiger") {
                            // Smooth on a shorthair, looser the longer it grows.
                            let sleek = smooth(0.060, 0.032, long);
                            // Hairs of a tabby's ground are banded and end black; one
                            // colour all along is what a plain coat has.
                            let banded = smooth(1.15, 1.35, colour.x / colour.z.max(0.01)) * smooth(3.2, 2.4, colour.x / colour.z.max(0.01)) * smooth(0.46, 0.38, colour.x);
                            // The short coat of a big cat lies on its muscles, and shows them.
                            let close = if matches!(plan.name, "tiger" | "leopard") && on != bone::HEAD { 0.34 + 0.51 * smooth(0.018, 0.034, long) } else { 0.85 };
                            Fall { stand: stand.min(close) + 0.15 * (1.0 - sleek), salt: if plan.name == "house cat" { 0.10 + 0.32 * banded } else { 0.05 }, hang: 0.35 * (1.0 - sleek), tufted: true, sleek }
                        } else {
                            Fall { stand, salt, hang: 0.0, tufted: true, sleek: 0.0 }
                        }
                    };
                    // Its wool is painted dark; that of a short bright coat hardly shows.
                    let colour = if matches!(plan.name, "leopard" | "tiger") { colour * 1.18 } else { colour };
                    pelt(&mut tris, (root, n, lie), (long, fall), colour, (fine, thick), rng);
                    continue;
                }
                if (deer(plan.name) || plan.name == "riding horse") && !(bone::EAR_L..=bone::EAR_R).contains(&on) && on != bone::TAIL && !(on == bone::HEAD && deer(plan.name)) {
                    let banded = if deer(plan.name) { Some(plan.skin.winter) } else { None };
                    let loose = if matches!(on, bone::NECK | bone::NAPE) {
                        0.60
                    } else if deer(plan.name) {
                        // Down the flank and behind the shoulder it parts here and there.
                        0.25 + (0.45 + 0.30 * smooth(1.0, 0.6, plan.skin.winter) * smooth(0.0, 0.4, plan.skin.winter)) * smooth(-0.15, 0.45, flow(root * 3.3).z)
                    } else {
                        0.25
                    };
                    // Where the skin rises before it, as on a neck that runs up on the
                    // shoulder, hair is lifted by it and does not grow through.
                    let [a, b, c] = ids.map(|i| posed[i]);
                    let (e, f) = (b.0 - a.0, c.0 - a.0);
                    let (ee, ff, ef, el, fl) = (e.dot(e), f.dot(f), e.dot(f), e.dot(lie), f.dot(lie));
                    let det = (ee * ff - ef * ef).max(1e-16);
                    let (u, v) = ((el * ff - fl * ef) / det, (fl * ee - el * ef) / det);
                    // By 8 mm at most, or long hair would bristle.
                    let rise = (-((b.1 - a.1) * u + (c.1 - a.1) * v).dot(lie)).clamp(0.0, 90.0).min(0.016 / (long * long));
                    laid(&mut tris, (root, n, lie), long, colour, (banded, loose, thick, rise), rng);
                    continue;
                }
                // What makes a lean wolf's tail thick is hair that stands off a thin one.
                let bush = if on == bone::TAIL && plan.skin.lean { 1.0 } else { 0.0 };
                hair(&mut tris, (root, n, lie), long, (colour, mixed), (fine * thick, plume, grey, if plan.name == "male grey wolf" { 2.0 } else if male || plan.name == "raccoon" { 1.0 } else if solved || bear { 0.32 } else { 0.0 }), (plan.name == "boar", plan.name == "bison", soft, if matches!(plan.name, "cow" | "bull" | "boar" | "buffalo") { 0.6 } else if plan.name == "bison" { 0.3 } else if plan.name == "pig" { 1.0 } else { 0.0 }, if !lion { 0.0 } else if on == bone::HEAD { 1.0 } else { 0.55 }, bush, if plan.skin.lean { 1.0 } else { 0.0 }), rng);
            }
        }
        swung(&mut tris, last);
        let e = &grown.eyes[0];
        (tris, e.posed(&grown.rest, pose).0)
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let (colour, through, rough, gloss, n) = match kind {
            // Light goes on through the pale hair of a dog.
            HAIR if c.uv.x > 0.0 => (c.colour * 0.72, c.colour * 0.62, 0.45, 0.022, c.n),
            HAIR => (c.colour, c.colour * if self.mane { 0.60 } else { 0.35 }, 0.45, 0.022, c.n),
            BLADE => (c.colour, c.colour * vec3(0.75, 0.85, 0.35), 0.42, 0.030, c.n),
            SOIL => {
                let p = vec2(c.p.x, c.p.z);
                let c0 = vec3(0.075, 0.056, 0.036).lerp(vec3(0.050, 0.075, 0.020), smooth(-0.3, 0.4, noise(p * 5.0)));
                // Far off only the grass is seen.
                let sward = vec3(0.080, 0.150, 0.024) * (1.0 + 0.35 * noise(p * 0.9) + 0.25 * noise(p * vec2(4.0, 1.5)));
                let c0 = c0.lerp(sward, smooth(0.004, 0.012, fine));
                let g = vec3(noise(p * 160.0), 0.0, noise(p * 160.0 + 9.0)) * 0.3;
                (c0 * (1.0 + 0.4 * noise(p * 60.0)), Vec3::ZERO, 0.9, 0.02, (c.n + g).normalize())
            }
            THIN => (
                c.colour,
                vec3(0.44, 0.310, 0.280) * smooth(0.02, 0.30, c.colour.max_element()),
                c.uv.x.max(0.4),
                0.03,
                c.n,
            ),
            HIDE | EAR => {
                // Nose leather is cobbled.
                let bare = smooth(0.003, 0.0, c.uv.y);
                let p = vec2(c.p.x + 0.3 * c.p.z, c.p.y - 0.2 * c.p.z) * if self.wet { 430.0 } else { 1100.0 };
                let plate = if self.wet { 0.42 } else if self.cobbled { 0.17 } else { 0.07 } * bare * smooth(0.000_7, 0.000_2, fine);
                let g = vec3(noise(p), noise(p + 9.0), noise(p + 21.0)) * plate;
                // Pores, a net of fine wrinkles that runs up and down, and
                // blood, scurf and dust in small patches.
                let (g, tint) = if self.rind {
                    let q = vec2(c.p.z + 0.4 * c.p.x, c.p.y - 0.3 * c.p.x);
                    let near = smooth(0.0022, 0.0004, fine);
                    let e = 0.000_9;
                    let slope = vec2(net_at(q, e, 0.0) - net_at(q, -e, 0.0), net_at(q, 0.0, e) - net_at(q, 0.0, -e));
                    let pores = vec3(noise(p * 0.55), noise(p * 0.55 + 9.0), noise(p * 0.55 + 21.0)) * 0.12;
                    let g = g + (vec3(0.4 * slope.x, slope.y, slope.x) * 0.16 + pores) * near;
                    let patch = 0.07 * noise(q * 38.0) + 0.06 * noise(q * 140.0 + 5.0) - 0.05 * net_at(q, 0.0, 0.0) * near;
                    (g, vec3(1.0 + 0.8 * patch, 1.0 + 1.35 * patch, 1.0 + 1.35 * patch))
                } else {
                    (g, Vec3::ONE)
                };
                (
                    c.colour * tint,
                    if kind == EAR { c.colour * vec3(0.60, 0.42, 0.34) } else { Vec3::ZERO },
                    c.uv.x.max(0.25) + 0.10 * bare,
                    // Lids are matt beside the wet leather of the nose.
                    if self.cobbled { 0.030 * bare + 0.040 * (1.0 - bare) } else { 0.040 } - 0.030 * smooth(0.5, 0.75, c.uv.x) - 0.010 * smooth(0.80, 0.95, c.uv.x),
                    (c.n + g).normalize(),
                )
            }
            SNOW => {
                let p = vec2(c.p.x, c.p.z);
                let near = smooth(0.006, 0.0006, fine);
                let grain = vec3(noise(p * 700.0), 0.0, noise(p * 700.0 + 40.0)) * 0.30 * near;
                let clod = vec3(noise(p * 95.0), 0.0, noise(p * 95.0 + 17.0)) * 0.10;
                // Here and there a crystal that throws the sun.
                let cell = (p * 900.0).floor();
                let spark = crate::macaw::hash(cell.x, cell.y) > 0.985 && near > 0.0;
                let rough = if spark { 0.16 } else { 0.8 };
                let c0 = vec3(0.80, 0.84, 0.90);
                (
                    c0,
                    c0 * 0.16,
                    rough,
                    if spark { 0.25 } else { 0.03 },
                    (c.n + grain + clod).normalize(),
                )
            }
            EARTH => {
                let p = vec2(c.p.x, c.p.z);
                let near = smooth(0.006, 0.0006, fine);
                let grain = vec3(noise(p * 420.0), 0.0, noise(p * 420.0 + 40.0)) * 0.45 * near;
                let clod = vec3(noise(p * 60.0), 0.0, noise(p * 60.0 + 17.0)) * 0.22;
                let dust = vec3(0.260, 0.170, 0.100).lerp(vec3(0.360, 0.260, 0.165), smooth(-0.6, 0.7, noise(p * 3.1) + 0.6 * noise(p * 23.0)));
                (dust, Vec3::ZERO, 0.92, 0.012, (c.n + grain + clod).normalize())
            }
            GRASS => (c.colour, c.colour * 0.45, 0.55, 0.02, c.n),
            TRUNK => {
                let p = c.uv;
                let crack = noise(p * vec2(1.0, 0.25)) + 0.5 * noise(p * vec2(2.3, 0.6));
                let bark = vec3(0.085, 0.060, 0.045)
                    .lerp(vec3(0.19, 0.155, 0.125), smooth(-0.5, 0.8, crack));
                (bark, Vec3::ZERO, 0.85, 0.02, c.n)
            }
            _ => return crate::floor::matter(kind, c),
        };
        Some(Matter {
            colour,
            through,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        })
    }
}

/// A piece of skin in sixty-four, each painted by itself, a hair's breadth
/// over the one it lies on.
fn finer(tris: &mut Vec<Tri>, plan: &Plan, v: [&foreplay_fauna::Vertex; 3], c: [Corner; 3]) {
    const N: usize = 8;
    let at = |i: usize, j: usize| {
        let (a, b) = (i as f32 / N as f32, j as f32 / N as f32);
        let w = [1.0 - a - b, a, b];
        let mix = |f: &dyn Fn(usize) -> Vec3| -> Vec3 { (0..3).map(|k| f(k) * w[k]).sum() };
        let n = mix(&|k| c[k].n).normalize_or(Vec3::Y);
        let (colour, hair, rough) = plan.painted(mix(&|k| v[k].pos), mix(&|k| v[k].normal)).unwrap_or((Vec3::ZERO, 0.01, 0.9));
        Corner {
            p: mix(&|k| c[k].p) + n * 0.000_12,
            n,
            // Between short hairs it is dark, or its edge would shine.
            colour: colour * (1.0 - 0.90 * smooth(0.000_3, 0.002, hair)),
            uv: vec2(rough, hair),
        }
    };
    for i in 0..N {
        for j in 0..N - i {
            tris.push(Tri { c: [at(i, j), at(i + 1, j), at(i, j + 1)], kind: HIDE });
            if i + j + 1 < N {
                tris.push(Tri { c: [at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], kind: HIDE });
            }
        }
    }
}

/// Whose tail is a plume of long banded hair.
fn plume_of(plan: &Plan) -> bool {
    plan.name == "red squirrel"
}

/// How black the tip of a ticked hair is.
fn rng_tip(own: f32) -> f32 {
    if own < 0.02 { 0.95 } else { 0.10 }
}

/// How deep the fine wrinkles of bare skin are here.
fn net_at(q: Vec2, x: f32, y: f32) -> f32 {
    let q = q + vec2(x, y);
    let net = |s: f32, k: f32| 1.0 - (noise(q * vec2(s, 0.38 * s) + k).abs() * 2.6).min(1.0);
    net(190.0, 0.0) + 0.6 * net(90.0, 7.0)
}

/// Bends the hair drawn last as it swings: little at its root, most at its end.
fn swung(tris: &mut [Tri], hair: Option<(usize, Vec3, Vec3, f32)>) {
    let Some((first, root, off, long)) = hair else { return };
    for c in tris[first..].iter_mut().flat_map(|t| &mut t.c) {
        c.p += off * (c.p.distance(root) / long).min(1.2).powi(2);
    }
}

/// One hair of the coat. Hairs keep to locks; most are soft and fine, some
/// are the long guard hairs that carry the dark tips.
fn hair(
    tris: &mut Vec<Tri>,
    (root, n, lie): (Vec3, Vec3, Vec3),
    long: f32,
    (colour, mixed): (Vec3, f32),
    (fine, plume, grey, own_shade): (f32, bool, f32, f32),
    (bristly, woolly, soft, lived, shaggy, bush, wool): (bool, bool, f32, f32, f32, f32, f32),
    rng: &mut Rng,
) {
    let q = root;
    // The fur of a male wolf stands in narrow tufts, dark between them.
    let (tufts, own_shade) = (own_shade > 1.5, own_shade.min(1.0));
    let thick = smooth(0.008, 0.040, long);
    let broad = if wool > 0.0 { 0.050 } else { f32::MAX };
    let size = if tufts { 0.0022 + 0.11 * long.min(broad) + 0.36 * (long.min(broad) - 0.016).max(0.0) } else { 0.004 + if shaggy > 0.0 { 0.33 } else { 0.38 } * long };
    let mut lock = (f32::MAX, Vec3::ZERO, 0.0);
    let cell = (q / size).floor();
    for k in 0..27 {
        let c = cell + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let at = (c + vec3(hash(c), hash(c + 71.0), hash(c - 53.0))) * size;
        let d = at.distance_squared(q);
        if d < lock.0 {
            lock = (d, at, hash(c + 13.0));
        }
    }
    let guard = rng.next() < 0.45;
    let long =
        long * if guard {
            0.95 + 0.45 * rng.next()
        } else {
            0.55 + 0.35 * rng.next()
        } * (0.82 + 0.36 * lock.2);
    // The mane of a lion stands off, in locks that wave.
    let mane = if woolly { 0.85 * smooth(0.020, 0.060, long) } else if own_shade > 0.0 && own_shade < 1.0 { smooth(0.030, 0.070, long) } else { 0.0 };
    // A lion's hangs down by its weight, each lock on its own.
    let hung = if shaggy > 0.0 { mane } else { 0.0 };
    // But on top of his head it stands up, before its ends fall back.
    let up = shaggy * hung * smooth(0.35, 0.80, n.y);
    let hung = hung - up;
    let down = (Vec3::NEG_Y - n * -n.y).normalize_or(lie);
    let lie = lie.lerp(down, 0.36 * hung).normalize_or(lie);
    let to = lock.1 - q;
    let to = to - n * to.dot(n);
    let swirl = flow(q * 7.0) * 0.22 + flow(q * 3.7) * 0.34 * mane + flow(lock.1 * 61.0) * (0.34 * thick + 0.08 * mane + 0.50 * hung + 0.30 * up);
    // The bristles of a boar are straight, thick and each its own shade.
    let swirl = if bristly { swirl * 0.45 } else { swirl };
    // A living coat is not combed: it turns, parts and is rubbed the wrong way.
    let swirl = swirl + (flow(q * 5.3) * 0.34 + flow(q * 17.0) * 0.30 + flow(lock.1 * 90.0) * 0.24) * lived;
    let way = (lie + swirl - n * swirl.dot(n)).normalize_or(lie);
    let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
    // The hair of a squirrel's tail stands off to all sides.
    let stand = if plume { 0.45 + 0.50 * rng.next() } else { 0.16 + 0.26 * thick + 0.18 * rng.next() + mane * (0.12 + 0.30 * lock.2) + up * (0.55 + 0.45 * lock.2) } + if bush > 0.0 { 0.06 + 0.30 * rng.next() } else { 0.0 };
    // Dense wool under a winter coat fills it and holds the long hairs up: they
    // stand off the skin first and lie down over it with their ends.
    let deep = wool * smooth(0.012, 0.035, long);
    let stand = stand + deep * (if guard { 0.62 } else { 0.85 } + 0.55 * smooth(0.075, 0.125, long));
    // The hairs of a tuft lie as one, each tuft in its own way.
    let (way, stray) = if tufts {
        // Long ones lie by their weight, close to one another.
        let own = flow(lock.1 * 190.0) * (0.42 + 0.50 * thick) * (1.0 - 0.55 * wool * smooth(0.014, 0.050, long));
        ((way + own - n * own.dot(n)).normalize_or(way), 0.40)
    } else {
        (way, 1.0)
    };
    let start = (way + n * stand + own * stray * (0.12 + 0.12 * thick) * (1.0 - 0.85 * mane)).normalize();
    let droop = Vec3::NEG_Y * (0.20 * thick + 0.12 * mane + 0.34 * hung) - n * (0.16 + 0.20 * deep);
    let wave = flow(lock.1 * 37.0) * if tufts { 0.09 * thick } else { 0.15 * mane + 0.20 * hung + 0.10 * up } * long;
    let turns = (5.0 + 3.0 * lock.2) * (1.0 + 0.75 * hung);
    // Short fur on a cat's face is close: it does not part between locks.
    let part = if own_shade > 0.0 && own_shade < 1.0 { 0.06 } else if tufts { 0.72 } else { 0.3 };
    let together = if fine < 1.0 { 1.0 - 0.60 * deep } else { 1.0 };
    let at =
        |t: f32| root + (start * t + droop * t * t) * long + to * (0.75 + 0.20 * mane) * together * t * (part + (1.0 - part) * thick) + wave * ((turns * t + 6.0 * lock.2).sin() - (6.0 * lock.2).sin()) * t;
    let half = if own_shade > 0.0 && own_shade < 1.0 && long < 0.012 { 0.65 } else { 1.0 } * if guard { 0.000_21 } else { 0.000_15 } * if plume { 1.7 * fine } else if bristly { 1.6 * fine } else { fine * (1.0 + 0.3 * mane) } * (0.8 + 0.4 * rng.next());
    let side = start.cross(n).normalize_or(Vec3::X);
    let face = (side.cross(start) * 0.5 + n + own * stray * (0.35 + 0.45 * thick)).normalize_or(n);
    let shade = (0.84 + 0.32 * rng.next()) * (0.88 + 0.24 * lock.2);
    // Neighbours differ, lock by lock and patch by patch, and dust lies in it.
    let shade = shade * (1.0 + lived * (0.30 * (lock.2 - 0.5) + 0.10 * flow(q * 11.0).x + 0.08 * flow(q * 37.0).y));
    // Dark between the locks of a mane.
    let shade = shade * (1.0 - (0.36 + 0.34 * hung) * mane * smooth(0.22, 0.60, lock.0.sqrt() / size));
    // Over wool the partings of a tuft are shallow, and its locks less apart.
    // A coyote's and a fox's coat is even: its locks hardly show.
    let apart = 1.0 - if fine < 1.0 { 0.85 } else { 0.50 } * deep;
    let shade = if tufts { shade * (1.0 - 0.14 * deep) * (1.0 + apart * (0.64 * lock.2 - 0.30)) * (1.0 - apart * (0.34 + 0.30 * smooth(0.004, 0.009, long)) * smooth(0.22, 0.60, lock.0.sqrt() / size)) } else { shade };
    // Pale hairs stand among the dark ones, and grey ones among the pale.
    let stray = rng.next();
    let other = if colour.max_element() > 0.30 {
        vec3(0.150, 0.138, 0.124)
    } else {
        vec3(0.50, 0.47, 0.42)
    };
    // White fur is clean on a coyote and a fox.
    let clean = if own_shade >= 1.0 && fine < 1.0 {
        1.0 - 0.80 * smooth(0.30, 0.55, colour.min_element())
    } else {
        1.0
    };
    // Black stays black.
    let mixed = clean * mixed * smooth(0.02, 0.09, colour.max_element());
    let colour = colour.lerp(other, soft * mixed * 0.55 * smooth(0.72, 1.0, stray));
    // On a male wolf no hair is like the next, on the short face too, and
    // whole locks of the mane are darker.
    let (colour, shade) = if own_shade > 0.0 {
        let salt = soft * own_shade * if tufts { 0.42 } else { 1.0 } * (1.0 - 0.75 * mane) * if own_shade < 1.0 { 0.78 + 0.22 * thick } else { 1.0 } * smooth(0.02, 0.09, colour.max_element()) * (1.0 - 0.5 * smooth(0.45, 0.65, colour.min_element()));
        let one = rng.next();
        let c = colour * (1.0 - 0.80 * clean * salt * smooth(0.36, 0.16, one));
        let c = (c * (1.0 + 0.85 * salt * smooth(0.70, 0.92, one))).min(Vec3::splat(if own_shade < 1.0 { 0.80 } else { 0.66 }));
        (c, shade * (1.0 + if tufts { 0.45 } else { 0.90 } * soft * own_shade * thick * (lock.2 - if tufts { 0.45 } else { 0.62 })))
    } else {
        (colour, shade)
    };
    let shade = if bristly {
        shade * if rng.next() < 0.45 { 0.30 } else { 1.0 + 0.9 * rng.next() }
    } else {
        shade
    };
    // Dark places of the coat are pale hairs with black tips.
    let light = colour.max_element();
    let dark = smooth(0.30, 0.05, light);
    // But on a male wolf what is black stays so to the root.
    let deep = if own_shade > 0.0 { smooth(0.020, 0.090, light) } else { 1.0 };
    let band = colour.lerp(vec3(0.44, 0.375, 0.295), grey.max(0.0) * dark * thick * deep);
    let ink = if guard && rng.next() < 0.25 + 0.75 * dark {
        0.95 * dark.max((0.35 + 0.45 * mixed) * thick)
    } else {
        0.15 * dark
    };
    let ink = if grey < 0.0 { 0.0 } else if grey < 0.1 { 0.45 * ink } else { ink };
    let ends = 0.42 + 0.25 * rng.next();
    let ticked = fine < 0.5;
    let (tip, bright) = (rng_tip(own.x), 0.5 + own.y);
    let paint = |t: f32| {
        if plume {
            // Rust, then a broad black band, then a tip like straw.
            let end = 0.78 + 0.10 * own.x;
            let c = colour * (0.55 + 0.75 * smooth(0.0, 0.30, t));
            let c = c.lerp(vec3(0.018, 0.013, 0.012), 0.92 * smooth(0.44, 0.54, t + 0.12 * own.y));
            return c.lerp(vec3(0.500, 0.335, 0.170), 0.90 * smooth(end, end + 0.07, t)) * shade;
        }
        if ticked {
            // Agouti: slate at the root, a pale band, and a black tip on
            // nearly every second hair. White hair has none of it.
            let white = smooth(0.42, 0.62, colour.min_element());
            let k = (1.0 - white) * smooth(0.002, 0.007, long);
            let slate = colour.lerp(vec3(0.075, 0.064, 0.056), 0.75 * k);
            let pale = colour * (1.0 + 0.75 * k * bright);
            let c = slate.lerp(pale, smooth(0.30, 0.62, t));
            let ink = k * tip * smooth(0.70, 0.86, t);
            return c.lerp(vec3(0.016, 0.013, 0.012), ink) * shade;
        }
        let root = if grey < 0.0 { 0.74 } else { 0.42 + 0.28 * mane };
        let c = band * (root + (1.10 - root) * smooth(0.05, 0.55, t));
        c.lerp(
            vec3(0.014, 0.012, 0.012),
            ink * smooth(ends, ends + 0.22, t),
        ) * shade
    };
    let steps = if plume || mane > 0.5 { 9 } else if tufts && long > 0.02 { 7 } else if long > 0.014 { 5 } else { 3 };
    // Pale hair lies flat, or half of it would show its shaded side.
    let turn = if grey < 0.0 || tufts { 0.35 } else { 1.0 };
    let turn = Quat::from_axis_angle(start, (rng.next() - 0.5) * PI * turn);
    let across = turn * side;
    for i in 0..steps {
        let [t, e] = [i, i + 1].map(|i| i as f32 / steps as f32);
        let c = |t: f32, x: f32| Corner {
            p: at(t) + across * half * (1.0 - 0.85 * t * t) * x,
            n: face,
            colour: paint(t),
            uv: vec2(if grey < 0.0 { 1.0 } else { 0.0 }, 0.0),
        };
        tris.push(Tri {
            c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)],
            kind: HAIR,
        });
        if i + 1 < steps {
            tris.push(Tri {
                c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)],
                kind: HAIR,
            });
        }
    }
}

/// One hair of a coat that lies close, as on deer and horses. Little of it is
/// seen but the last centimetre. On a deer (`banded`, how far it is winter) that
/// is a tan band and a dark tip, on a horse one colour. `loose` is how far the
/// hairs keep to locks, as they do down a deer's neck, and `rise` how much the
/// skin bends up before it, one over the radius.
fn laid(tris: &mut Vec<Tri>, (root, n, lie): (Vec3, Vec3, Vec3), long: f32, colour: Vec3, (banded, loose, thick, rise): (Option<f32>, f32, f32, f32), rng: &mut Rng) {
    let flat = |v: Vec3| v - n * v.dot(n);
    let deep = smooth(0.012, 0.045, long);
    // Locks as wide as a finger, by the end of the hair and not by its root.
    let size = 0.0035 + 0.16 * long;
    // They are longer than wide, along the body.
    let slim = vec3(1.0, 1.0, 0.45);
    let q = (root + lie * 0.8 * long) * slim;
    let cell = (q / size).floor();
    let mut lock = (f32::MAX, Vec3::ZERO, 0.0);
    for k in 0..27 {
        let c = cell + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let at = (c + vec3(hash(c), hash(c + 71.0), hash(c - 53.0))) * size;
        let d = at.distance_squared(q);
        if d < lock.0 {
            lock = (d, at, hash(c + 13.0));
        }
    }
    let own = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
    let long = long * (0.80 + 0.24 * rng.next() + 0.08 * loose * lock.2);
    // Here and there it is rubbed out of its way, and lifts.
    let rubbed = flow(root * 4.3) * 0.16 + flow(root * 13.0) * 0.13 + flow(lock.1 * 80.0) * 0.26 * loose;
    let lift = smooth(0.25, 0.75, flow(root * 6.1 + 4.0).y);
    let way = (lie + flat(rubbed)).normalize_or(lie);
    // Short hair, on the legs, is laid flatter.
    let flatly = 0.45 + 0.55 * deep;
    let start = (way + n * flatly * (0.20 + 0.12 * lift + 0.10 * rng.next()) + own * flatly * (0.16 + 0.10 * lift)).normalize();
    let droop = Vec3::NEG_Y * 0.07 * deep - n * 0.10;
    let close = flat((lock.1 - q) / slim) * (0.10 + 0.34 * loose);
    let side = start.cross(n).normalize_or(Vec3::X);
    let phase = 6.0 * rng.next();
    // A deer's is crinkled like a drawn wire.
    let crinkle = if banded.is_some() { 0.000_35 * deep } else { 0.0 };
    let at = |t: f32| root + (start * t + droop * t * t) * long + close * t * t + n * 0.5 * rise * (t * long).powi(2) + side * crinkle * ((24.0 * t + phase).sin() - phase.sin());
    let half = if banded.is_some() { 0.000_10 + 0.000_05 * deep } else { 0.000_085 } * thick * (0.8 + 0.4 * rng.next());
    let face = (side.cross(start) * 0.5 + n + own * 0.5).normalize_or(n);
    let shade = (0.86 + 0.28 * rng.next()) * (1.0 + (0.10 + 0.16 * loose) * (lock.2 - 0.5)) * (1.0 + 0.10 * flow(root * 9.0).x);
    // Dark where two locks part.
    let shade = shade * (1.0 - 0.30 * loose * smooth(0.35, 0.65, lock.0.sqrt() / size));
    let white = smooth(0.34, 0.52, colour.min_element());
    let winter = banded.map_or(0.0, |w| if w >= 1.0 { 1.0 } else { smooth(0.016, 0.040, long) });
    // Lengths from the end, in metres.
    let (tip, band) = (0.001_2 + 0.002_2 * rng.next(), 0.005 + 0.004 * rng.next());
    let inked = rng.next() < 0.35 + 0.40 * winter;
    let paint = |t: f32| {
        let left = (1.0 - t) * long;
        if banded.is_none() {
            return colour * (0.86 + 0.26 * smooth(0.1, 0.6, t)) * shade;
        }
        let root = colour * (0.55 + 0.25 * smooth(0.0, 0.5, t)) * (1.0 - 0.18 * winter);
        let pale = colour * vec3(1.42, 1.40, 1.32) * (1.0 + 0.12 * winter);
        let c = root.lerp(pale, smooth(tip + band + 0.004, tip + band, left));
        let ink = if inked { (0.62 + 0.26 * winter) * (1.0 - white) } else { 0.0 };
        let c = c.lerp(vec3(0.030, 0.022, 0.017), ink * smooth(tip + 0.000_6, tip - 0.000_4, left));
        c.lerp(colour, white) * shade
    };
    // Cut finest at the end, where its bands are.
    let cuts: &[f32] = if banded.is_some() { &[0.0, 0.40, 0.70, 0.84, 0.92, 0.965, 1.0] } else { &[0.0, 0.35, 0.70, 1.0] };
    let across = Quat::from_axis_angle(start, (rng.next() - 0.5) * PI * 0.5) * side;
    for (i, w) in cuts.windows(2).enumerate() {
        let (t, e) = (w[0], w[1]);
        let c = |t: f32, x: f32| Corner {
            p: at(t) + across * half * (1.0 - 0.80 * t.powi(6)) * x,
            n: face,
            colour: paint(t),
            uv: Vec2::ZERO,
        };
        tris.push(Tri { c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)], kind: HAIR });
        if i + 2 < cuts.len() {
            tris.push(Tri { c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)], kind: HAIR });
        }
    }
}

/// How a layered coat falls: how steeply it stands, how many of its guard hairs
/// end black, and how far its weight pulls it down, 0 to 1, so that it hangs in
/// long tapering tresses. A tufted one lies in small tufts, one over another.
#[derive(Clone, Copy)]
struct Fall {
    stand: f32,
    salt: f32,
    hang: f32,
    tufted: bool,
    /// How smoothly it is laid, 0 to 1: every hair along its neighbours.
    sleek: f32,
}

/// One hair of a coat in two layers: a crimped underfur as long as two thirds
/// of the coat, and through it fewer, stiffer guard hairs, pale before their
/// black tips. Both gather in locks which close towards their ends, and part
/// where the skin bends.
fn pelt(tris: &mut Vec<Tri>, (root, n, lie): (Vec3, Vec3, Vec3), (long, fall): (f32, Fall), colour: Vec3, (fine, thick): (f32, f32), rng: &mut Rng) {
    let Fall { stand, salt, hang, tufted, sleek } = fall;
    // Broad clumps, and the narrow locks they fall into.
    let nearest = |size: f32, seed: f32| {
        let cell = (root / size).floor();
        let mut best = (f32::MAX, Vec3::ZERO, 0.0);
        for k in 0..27 {
            let c = cell + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
            let at = (c + vec3(hash(c + seed), hash(c + 71.0 + seed), hash(c - 53.0 - seed))) * size;
            let d = at.distance_squared(root);
            if d < best.0 {
                best = (d, at, hash(c + 13.0 + seed));
            }
        }
        (best.0.sqrt() / size, best.1, best.2)
    };
    let (broad, narrow) = if tufted { (0.21 * long + 0.002, 0.09 * long + 0.0012) } else { ((0.42 - 0.16 * hang) * long + 0.002 * fine, 0.12 * long + 0.0015 * fine) };
    let clump = nearest(broad, 0.0);
    let lock = nearest(narrow, 31.0);
    let flat = |v: Vec3| v - n * v.dot(n);
    // On a smooth coat only the ends of the guard hairs are seen, side by side,
    // and so its stripes keep their edges.
    let guard = rng.next() < 0.36 + 0.30 * sleek;
    let uneven = 1.0 - 0.6 * sleek;
    let long = long * (1.0 + uneven * (0.20 * clump.2 + 0.12 * lock.2 - 0.14)) * if guard { 0.95 + 0.22 * uneven * (rng.next() - 0.5) } else { 0.50 - 0.08 * sleek + 0.22 * uneven * rng.next() };
    let own = (vec3(rng.next(), rng.next(), rng.next()) - 0.5) * (1.0 - 0.55 * sleek);
    // Short hair lies closer and more alike.
    let free = if tufted { smooth(0.004, 0.020, long) } else { 1.0 };
    let lean = flow(clump.1 * 53.0) * if tufted { 0.34 } else { 0.17 + 0.12 * hang } + flow(lock.1 * 190.0) * 0.20 + flow(root * 5.0) * 0.22;
    let lean = lean * (1.0 - 0.65 * sleek);
    let way = (lie + flat(lean) * (0.55 + 0.45 * free) + flat(Vec3::NEG_Y) * 0.75 * hang).normalize_or(lie);
    let stand = stand + (0.35 + 0.65 * free) * (1.0 - 0.60 * sleek) * (if tufted { 0.25 + 0.40 * salt } else { 0.30 } * (clump.2 - 0.5) + 0.25 * (rng.next() - 0.5) + if guard { 0.0 } else { 0.25 });
    let start = (way + n * stand + own * (0.4 + 0.6 * free) * if guard { 0.16 } else { 0.42 }).normalize();
    let droop = Vec3::NEG_Y * (0.16 + 0.34 * hang) - n * if guard { 0.34 } else { 0.18 } + way * 0.16;
    let (gather, pinch) = if tufted { (0.18 + 0.32 * salt.max(1.0 - free), 0.20) } else { (0.12 + 0.50 * hang, 0.45) };
    let close = flat(clump.1 - root) * gather + flat(lock.1 - root) * pinch;
    // The underfur is crimped.
    let side = start.cross(n).normalize_or(Vec3::X);
    let turns = 9.0 + 5.0 * lock.2;
    let phase = 6.0 * rng.next();
    let crimp = if guard { 0.0 } else { 0.022 * long };
    let at = |t: f32| root + (start * t + droop * t * t) * long + close * t * t.sqrt() + side * crimp * ((turns * t + phase).sin() - phase.sin());
    let half = if guard { 0.000_17 } else { 0.000_12 } * fine * thick * (0.8 + 0.4 * rng.next());
    let face = (side.cross(start) * 0.5 + n + own * 0.7).normalize_or(n);
    let shade = (1.0 + (0.12 + 0.20 * free) * (rng.next() - 0.5)) * (0.86 + 0.28 * lock.2) * if tufted { 1.0 + 0.24 * (0.3 + 0.7 * salt) * (clump.2 - 0.5) } else { 0.94 + 0.12 * clump.2 };
    // Tufts lie over one another like shingles: dark under the edge of each.
    let edge = if tufted { smooth(0.30, 0.62, clump.0) } else { 0.0 };
    // A hair on a white place is white to its end.
    let white = smooth(0.34, 0.52, colour.min_element());
    let black = smooth(0.09, 0.03, colour.max_element());
    // The ends of a clump are silver or black together.
    let inky = smooth(0.25, 0.85, 0.6 * clump.2 + 0.4 * lock.2);
    let ink = if rng.next() < salt * (0.18 + 0.60 * inky) { 0.92 * (1.0 - white) * (1.0 - hang) } else { 0.0 };
    // A bear is frosted only where its coat is pale, hump and shoulders.
    let where_pale = 1.0 + hang * (smooth(0.09, 0.20, colour.max_element()) - 1.0);
    let frost = (1.0 - white) * (1.0 - black) * (1.0 - 0.75 * inky * (1.0 - hang)) * (0.35 + 0.65 * rng.next()) * where_pale;
    let ends = 0.76 + 0.12 * rng.next() + 0.24 * hang;
    // Dark in the partings between tresses.
    let shade = shade * (1.0 - 0.28 * hang * (1.0 - 0.8 * white) * smooth(0.25, 0.60, clump.0));
    let paint = |t: f32| {
        // The clear hairs of a polar bear are as pale at the root.
        let root = if tufted { 0.42 } else { 0.42 + 0.40 * white };
        let wool = colour * (root + (0.90 - root) * smooth(0.05, 0.75, t)) * (1.0 + 0.35 * (1.0 - salt)) * (1.0 - 0.38 * edge * (0.3 + 0.7 * salt) * (1.0 - white));
        if !guard {
            return wool * shade;
        }
        let band = smooth(0.42, 0.56, t) * smooth(ends + 0.06, ends - 0.04, t);
        let c = wool.lerp(vec3(0.520, 0.470, 0.405), 0.80 * frost * band * (1.0 - 0.6 * edge));
        c.lerp(vec3(0.016, 0.013, 0.012), ink * smooth(ends - 0.03, ends + 0.08, t)) * shade
    };
    let steps = if guard { 6 } else { 5 };
    let across = Quat::from_axis_angle(start, (rng.next() - 0.5) * PI) * side;
    for i in 0..steps {
        let [t, e] = [i, i + 1].map(|i| i as f32 / steps as f32);
        let c = |t: f32, x: f32| Corner {
            p: at(t) + across * half * (1.0 - 0.85 * t * t) * x,
            n: face,
            colour: paint(t),
            uv: Vec2::ZERO,
        };
        tris.push(Tri {
            c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)],
            kind: HAIR,
        });
        if i + 1 < steps {
            tris.push(Tri {
                c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)],
                kind: HAIR,
            });
        }
    }
}

/// How far a deep coat stands off its skin, beside how far it lies along it.
const STAND: f32 = 1.15;

/// Snow, fine near the feet, pressed down where they stood.
fn snow(tris: &mut Vec<Tri>, body: Vec3, prints: &[Vec3], deep: f32) {
    let top = |p: Vec2| {
        let mut y = ground(p) + DEEP * deep + 0.0035 * noise(p * 9.0) + 0.0012 * noise(p * 31.0);
        for at in prints.iter().filter(|_| deep > 0.5) {
            let d = p - vec2(at.x, at.z);
            if d.length_squared() > 0.03 {
                continue;
            }
            // A pad and four toes; the edge is broken.
            let d = d + vec2(noise(p * 60.0), noise(p * 60.0 + 7.0)) * 0.006;
            let pad = ((d - vec2(0.0, -0.028)) / vec2(0.046, 0.042)).length();
            let toe = |x: f32, z: f32| ((d - vec2(x, z)) / vec2(0.020, 0.030)).length();
            let r = pad
                .min(toe(0.017, 0.036))
                .min(toe(-0.017, 0.036))
                .min(toe(0.041, 0.014))
                .min(toe(-0.041, 0.014));
            y += (ground(p) - 0.004 - y) * smooth(1.35, 0.95, r);
            y += 0.006 * smooth(1.2, 1.5, r) * smooth(2.3, 1.6, r);
        }
        y
    };
    let mid = vec2(body.x, body.z);
    let far = |t: f32| (2.0 * t - 1.0).signum() * (2.0 * t - 1.0).abs().powf(2.1) * 30.0;
    let fine = if std::env::var_os("DRAFT").is_some() { 500 } else { 1500 };
    sheet(tris, SNOW, fine, fine, |u, v| {
        let p = mid + vec2(far(u), far(v));
        let e = 0.0025 + 0.004 * (p - mid).length();
        let lean = vec2(
            top(p + Vec2::X * e) - top(p - Vec2::X * e),
            top(p + Vec2::Y * e) - top(p - Vec2::Y * e),
        ) / (2.0 * e);
        corner(
            vec3(p.x, top(p), p.y),
            vec3(-lean.x, 1.0, -lean.y).normalize(),
            Vec3::ZERO,
        )
    });
}

/// A pasture: uneven ground, grass that was grazed in tufts, clover between.
fn meadow(tris: &mut Vec<Tri>, body: Vec3, feet: &[Vec3], blades: usize, rng: &mut Rng) {
    let mid = vec2(body.x, body.z);
    let far = |t: f32| (2.0 * t - 1.0).signum() * (2.0 * t - 1.0).abs().powf(2.1) * 60.0;
    let soil = |p: Vec2| ground(p) + 0.004 * noise(p * 14.0);
    sheet(tris, SOIL, 700, 700, |u, v| {
        let p = mid + vec2(far(u), far(v));
        let e = 0.01;
        let lean = vec2(
            soil(p + Vec2::X * e) - soil(p - Vec2::X * e),
            soil(p + Vec2::Y * e) - soil(p - Vec2::Y * e),
        ) / (2.0 * e);
        corner(
            vec3(p.x, soil(p), p.y),
            vec3(-lean.x, 1.0, -lean.y).normalize(),
            Vec3::ZERO,
        )
    });
    for _ in 0..blades {
        // Closer near the animal, thinner and wider far off.
        let (a, r) = (rng.next() * TAU, rng.next().powf(0.72));
        let away = 19.0 * r;
        let p = mid + vec2(a.cos(), a.sin()) * away;
        let tuft = smooth(-0.55, 0.55, noise(p * 1.9 + 5.0) + 0.5 * noise(p * 6.5));
        let near = feet
            .iter()
            .map(|f| vec2(f.x, f.z + 0.02).distance(p))
            .fold(9.0, f32::min);
        if near < 0.075 {
            continue;
        }
        let far = 1.0 + 0.10 * away;
        let long = (0.035 + 0.085 * tuft) * (0.6 + 0.8 * rng.next()) * smooth(0.02, 0.18, near).max(0.45);
        let b = rng.next() * TAU;
        let way = vec3(b.cos(), 0.0, b.sin());
        let bend = 0.25 + 0.75 * rng.next();
        let side = vec3(-way.z, 0.0, way.x) * 0.0017 * (0.7 + 0.7 * rng.next()) * far;
        let root = vec3(p.x, soil(p) - 0.004, p.y);
        let dry = rng.next();
        let green = vec3(0.075, 0.165, 0.022)
            .lerp(vec3(0.150, 0.230, 0.040), rng.next())
            .lerp(vec3(0.42, 0.34, 0.16), if dry < 0.07 { 0.85 } else { 0.0 });
        let at = |t: f32| root + (Vec3::Y * (t - 0.30 * bend * t * t) + way * bend * 0.62 * t * t) * long;
        let n = (Vec3::Y * 0.7 + way * 0.5 * (rng.next() - 0.5) + side.normalize() * (rng.next() - 0.5)).normalize();
        for i in 0..3 {
            let [t, e] = [i, i + 1].map(|i| i as f32 / 3.0);
            let c = |t: f32, x: f32| Corner {
                p: at(t) + side * x * (1.0 - t * t),
                n,
                colour: green * (0.45 + 0.65 * t),
                uv: Vec2::ZERO,
            };
            tris.push(Tri {
                c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)],
                kind: BLADE,
            });
            if i < 2 {
                tris.push(Tri {
                    c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)],
                    kind: BLADE,
                });
            }
        }
    }
}

/// Who lives in the dry grass, not in the snow.
pub fn savanna(name: &str) -> bool {
    matches!(name, "lion" | "lioness" | "leopard" | "zebra" | "boar" | "buffalo" | "spotted hyena" | "wildebeest" | "gazelle" | "giraffe" | "bighorn ram" | "llama")
}

/// Bare trodden earth, and dry grass in tufts: short where the animal goes,
/// higher all round it.
pub fn plain(tris: &mut Vec<Tri>, body: Vec3, rng: &mut Rng) {
    let draft = std::env::var_os("DRAFT").is_some();
    let top = |p: Vec2| ground(p) + 0.006 * noise(p * 7.0) + 0.0022 * noise(p * 41.0);
    let mid = vec2(body.x, body.z);
    let far = |t: f32| (2.0 * t - 1.0).signum() * (2.0 * t - 1.0).abs().powf(2.1) * 40.0;
    let fine = if draft { 400 } else { 1200 };
    sheet(tris, EARTH, fine, fine, |u, v| {
        let p = mid + vec2(far(u), far(v));
        let e = 0.003 + 0.004 * (p - mid).length();
        let lean = vec2(top(p + Vec2::X * e) - top(p - Vec2::X * e), top(p + Vec2::Y * e) - top(p - Vec2::Y * e)) / (2.0 * e);
        corner(vec3(p.x, top(p), p.y), vec3(-lean.x, 1.0, -lean.y).normalize(), Vec3::ZERO)
    });
    let tufts = if draft { 9_000 } else { 26_000 };
    for _ in 0..tufts {
        // Thinner with the distance, so that it looks as thick everywhere.
        let (r, a) = (0.15 + 30.0 * rng.next().powf(1.7), rng.next() * TAU);
        let p = mid + vec2(a.cos(), a.sin()) * r;
        // The camera stands at +x, ahead of it: nothing tall in between.
        let open = smooth(-0.9, -2.2, p.x - mid.x);
        let path = smooth(1.0, 0.35, (p.x - mid.x).abs());
        if rng.next() < 0.55 * path || noise(p * 0.8) + 0.5 * noise(p * 2.3) < -0.15 {
            continue;
        }
        let tall = (0.06 + 0.05 * rng.next()) * (1.0 - 0.5 * path) + 0.42 * open * (0.6 + 0.6 * rng.next());
        let straw = vec3(0.50, 0.37, 0.185).lerp(vec3(0.36, 0.285, 0.130), rng.next()) * (0.75 + 0.4 * rng.next());
        let wide = 0.0011 + 0.00022 * r;
        for _ in 0..(12.0 + 14.0 * rng.next()) as usize {
            let (turn, lean) = (rng.next() * TAU, 0.10 + 0.55 * rng.next());
            let out = vec3(turn.cos(), 0.0, turn.sin());
            let foot = p + vec2(out.x, out.z) * rng.next() * (0.02 + 0.10 * tall);
            let root = vec3(foot.x, top(foot) - 0.004, foot.y);
            let long = tall * (0.55 + 0.6 * rng.next());
            let at = |t: f32| root + (Vec3::Y * (1.0 - 0.35 * lean * t) + out * lean * t) * long * t;
            let side = vec3(-out.z, 0.0, out.x);
            let n = (Vec3::Y * 0.7 + out * 0.4 + side * (rng.next() - 0.5)).normalize();
            let own = 0.85 + 0.3 * rng.next();
            for i in 0..3 {
                let [t, e] = [i, i + 1].map(|i| i as f32 / 3.0);
                let c = |t: f32, x: f32| Corner {
                    p: at(t) + side * wide * (1.0 - 0.9 * t) * x,
                    n,
                    colour: straw * own * (0.45 + 0.65 * t),
                    uv: Vec2::ZERO,
                };
                tris.push(Tri { c: [c(t, -1.0), c(t, 1.0), c(e, -1.0)], kind: GRASS });
                tris.push(Tri { c: [c(t, 1.0), c(e, 1.0), c(e, -1.0)], kind: GRASS });
            }
        }
    }
}

/// Trunks of a winter wood, behind the animal.
pub fn woods(tris: &mut Vec<Tri>, body: Vec3, rng: &mut Rng) {
    for _ in 0..if std::env::var_os("DRAFT").is_some() { 12 } else { 70 } {
        let p = vec2(
            body.x - 5.0 - 17.0 * rng.next(),
            body.z + (rng.next() - 0.5) * 34.0,
        );
        let r = 0.09 + 0.16 * rng.next();
        let tilt = vec2(rng.next() - 0.5, rng.next() - 0.5) * 0.05;
        let own = rng.next() * 40.0;
        let at = |u: f32, v: f32| {
            let (y, a) = (v * 13.0 - 0.3, u * TAU);
            let r = r * (1.0 + 0.5 * (-y * 3.0).exp().min(1.0) - 0.03 * y);
            vec3(
                p.x + tilt.x * y + a.cos() * r,
                y,
                p.y + tilt.y * y + a.sin() * r,
            )
        };
        sheet(tris, TRUNK, 24, 60, |u, v| {
            let n = bent(at, u, v);
            let out = at(u, v) - at(u + 0.5, v);
            let mut c = corner(at(u, v), if n.dot(out) < 0.0 { -n } else { n }, Vec3::ZERO);
            c.uv = vec2(u * 24.0 + own, v * 60.0);
            c
        });
        // Bare lower branches.
        for _ in 0..16 {
            let y = 0.8 + 6.0 * rng.next();
            let a = rng.next() * TAU;
            let from = vec3(p.x + tilt.x * y, y, p.y + tilt.y * y);
            let way = vec3(a.cos(), 0.1 - 0.5 * rng.next(), a.sin()) * (0.5 + 1.3 * rng.next());
            crate::macaw::tube(
                tris,
                TRUNK,
                &[from, from + way * 0.5, from + way - Vec3::Y * 0.12],
                |t| 0.013 * (1.1 - t),
                5,
                8,
            );
        }
    }
}
