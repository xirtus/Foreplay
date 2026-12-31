//! The bat's wing as a hand: bones for its long fingers, skin that hangs between
//! them, and the way it folds.
//!
//! The skin between two bones follows both, each the more the nearer it is. So it
//! draws together as the fingers close, as the living skin does, which is elastic.

use super::furred::{BAT, FINGERS, WRIST, finger, sail, wing_y};
use super::{REST, line, loft};
use crate::coat::smooth;
use crate::gait::{Effort, Pose};
use crate::flesh::{Body, Vertex};
use crate::plan::{Bone, Leg, Plan, bone};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};

/// The first finger bone: left hand, then right, each finger two.
const FIRST: usize = REST + 4;

const fn at(right: bool, finger: usize, part: usize) -> usize {
    FIRST + 8 * right as usize + 2 * finger + part
}

fn up(p: Vec2) -> Vec3 {
    vec3(p.x, wing_y(p), p.y)
}

const MIRROR: Vec3 = vec3(-1.0, 1.0, 1.0);

pub(super) fn fingers(bones: &mut Vec<Bone>, legs: &[Leg]) {
    debug_assert_eq!(bones.len(), FIRST);
    for (side, leg) in legs[..2].iter().enumerate() {
        let put = |p: Vec2| BAT.put(up(p)) * if side == 0 { Vec3::ONE } else { MIRROR };
        for f in &FINGERS {
            let knuckle = bones.len();
            bones.push(Bone { parent: Some(leg.lower), head: put(f[0]), tail: put(f[1]) });
            bones.push(Bone { parent: Some(knuckle), head: put(f[1]), tail: put(f[2]) });
        }
    }
}

/// What a place on the wing's sheet hangs on, its bones by how much.
fn hangs(p: Vec2, plan: &Plan, right: bool) -> Vec<(usize, f32)> {
    // Behind how many of the fingers it lies, from the first to the little one.
    let behind = |f: &[Vec2; 3]| {
        let (_, t) = line(f, p);
        let e = if t < 1.0 { f[1] - f[0] } else { f[2] - f[1] };
        let from = if t < 1.0 { f[0] } else { f[1] };
        (p - from).perp_dot(e) > 0.0
    };
    let of = |k: usize, w: f32| {
        let (_, t) = line(&FINGERS[k], p);
        let tip = smooth(0.90, 1.10, t);
        [(at(right, k, 0), w * (1.0 - tip)), (at(right, k, 1), w * tip)]
    };
    let gap = |k: usize| (line(&FINGERS[k], p).0 - 2.0).max(0.0);
    let far = p.y > WRIST.y || p.x > WRIST.x && !behind(&FINGERS[3]) && p.distance(WRIST) > 1.0 && behind(&FINGERS[0]);
    if far && !behind(&FINGERS[3]) {
        let k = (0..4).filter(|&k| behind(&FINGERS[k])).count();
        if k == 0 {
            return of(0, 1.0).to_vec();
        }
        let (a, b) = (gap(k - 1), gap(k));
        let t = a / (a + b).max(1e-3);
        return [of(k - 1, 1.0 - t), of(k, t)].concat();
    }
    let j = BAT.joints.map(|l| l.map(|j| vec2(j[0], j[2])));
    let [front, hind] = [&plan.legs[usize::from(right)], &plan.legs[2 + usize::from(right)]];
    // Between the legs it hangs on them and on the tail.
    if (p - vec2(400.0, 12.0)).perp_dot(vec2(0.82, 0.575)) > 0.0 {
        let tail = BAT.tail.expect("a bat has one");
        let k = tail[1..5].iter().filter(|x| p.x > **x).count();
        let on = |k: usize| if k == 0 { bone::TAIL } else { REST + k - 1 };
        let next = smooth(0.5, 1.0, (p.x - tail[k]) / (tail[k + 1] - tail[k])) * f32::from(k < 4);
        let (leg, t) = line(&[j[1][0], j[1][1], j[1][2]], p);
        let [a, b] = [p.y, leg].map(|far| ((far - 2.0).max(0.0) + 1.0).recip());
        let bent = smooth(0.55, 0.95, t);
        return vec![(on(k), a * (1.0 - next)), (on((k + 1).min(4)), a * next), (hind.upper, b * (1.0 - bent)), (hind.lower, b * bent)];
    }
    // Three things hold it: the arm, the little finger, and the body with the leg.
    let elbow = [j[0][0], j[0][1], j[0][2]];
    let (arm, t) = line(&elbow, p);
    let (e, from) = if t < 1.0 { (elbow[1] - elbow[0], elbow[0]) } else { (elbow[2] - elbow[1], elbow[1]) };
    let near = |far: f32, thick: f32| ((far - thick).max(0.0) + 1.0).recip();
    let (w, bent) = (near(arm, 5.0), smooth(0.55, 0.95, t));
    let mut all = vec![(front.upper, w * (1.0 - bent)), (front.lower, w * bent)];
    // Before the arm the little finger is no neighbour.
    if (p - from).perp_dot(e) > 0.0 {
        all.extend(of(3, near(line(&FINGERS[3], p).0, 2.0)));
    } else {
        // There both halves of the arm look at it.
        let [a, b] = [0, 1].map(|k| near(line(&elbow[k..k + 2], p).0, 5.0));
        all = vec![(front.upper, w * a / (a + b)), (front.lower, w * b / (a + b))];
    }
    let s = BAT.spine;
    let trunk = near(line(&[vec2(s[2], 0.0), vec2(s[5], 0.0)], p).0, 36.0);
    let (leg, t) = line(&[j[1][0], j[1][1], j[1][2]], p);
    let (leg, bent) = (near(leg, 4.0) * smooth(0.0, 0.5, t), smooth(0.55, 0.95, t));
    let back = smooth(310.0, 390.0, p.x);
    all.extend([(bone::CHEST, trunk * (1.0 - back)), (bone::PELVIS, trunk * back), (hind.upper, leg * (1.0 - bent)), (hind.lower, leg * bent)]);
    all
}

/// Hangs a piece of skin on the arm, the fingers, the body and the leg.
pub(super) fn hang(plan: &Plan, v: Vertex) -> Vertex {
    let q = BAT.back(v.pos);
    let m = vec3(q.x, q.y, q.z.abs());
    let p = vec2(m.x, m.z);
    let part = smooth(1.0, 7.0, loft(BAT.rings, m).0) * smooth(228.0, 246.0, m.x + (m.z - 60.0).max(0.0));
    // The thumb keeps to its own, and so does the foot.
    let foot = line(&[vec2(490.0, 73.0), vec2(524.0, 84.0)], p).0;
    let part = part * smooth(5.0, 11.0, foot);
    if part <= 0.0 || (finger(m).1 - 9.0).abs() < 0.1 && finger(m).0 < 0.8 {
        return v;
    }
    let right = v.pos.x < 0.0;
    let mut hung = hangs(p, plan, right);
    let total: f32 = hung.iter().map(|h| h.1).sum();
    hung.iter_mut().for_each(|h| h.1 *= part / total.max(1e-9));
    for (b, w) in v.bones.into_iter().zip(v.weights) {
        let (b, w) = (usize::from(b), w * (1.0 - part));
        match hung.iter_mut().find(|h| h.0 == b) {
            Some(h) => h.1 += w,
            None => hung.push((b, w)),
        }
    }
    hung.sort_by(|a, b| b.1.total_cmp(&a.1));
    // Four bones at most, and the fifth fades out before it goes.
    let fifth = hung.get(4).map_or(0.0, |h| h.1);
    hung.resize(4, (0, 0.0));
    let total: f32 = hung.iter().map(|h| (h.1 - fifth).max(0.0)).sum();
    Vertex {
        bones: [0, 1, 2, 3].map(|i| hung[i].0 as u8),
        weights: [0, 1, 2, 3].map(|i| (hung[i].1 - fifth).max(0.0) / total.max(1e-9)),
        ..v
    }
}

/// The skin of both wings and between the legs, and the fingers in it, as one thin
/// sheet with two sides. A net fine enough for it would be far too large.
pub(super) fn sheet(plan: &Plan, body: &mut Body, cell: f32) {
    let step = (cell / BAT.scale).min(4.0);
    let (from, wide) = (190.0, 500.0);
    let [rows, cols] = [((560.0 - from) / step).ceil() as i32, (wide / step).ceil() as i32];
    let place = |i: i32, k: i32| vec2(from + step * i as f32, step * k as f32);
    let edge = |p: Vec2| {
        // A finger along the edge sticks out of it by its own thickness.
        let m = up(vec2(p.x, p.y.abs()));
        let (f, which) = finger(m);
        sail(vec2(p.x, p.y.abs())).min(if which > 8.0 { f32::MAX } else { f + 0.4 })
    };
    let gaps: Vec<f32> = crate::flesh::each(((rows + 1) * (2 * cols + 1)) as usize, |n| {
        let (i, k) = (n as i32 / (2 * cols + 1), n as i32 % (2 * cols + 1) - cols);
        // No corner lies just on the edge, or the triangles there have no size.
        let d = edge(place(i, k));
        if d.abs() < 0.05 * step { -0.05 * step } else { d }
    });
    let id = |i: i32, k: i32| (i * (2 * cols + 1) + k + cols) as usize;
    let mut points: Vec<Vec2> = Vec::new();
    let mut known = std::collections::HashMap::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    let mut rim: Vec<[usize; 2]> = Vec::new();
    for i in 0..rows {
        for k in -cols..cols {
            let q = [(i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)];
            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                let mut ring = Vec::new();
                let mut cuts = Vec::new();
                for n in 0..3 {
                    let [a, b] = [t[n], t[(n + 1) % 3]];
                    let (ia, ib) = (id(a.0, a.1), id(b.0, b.1));
                    let (da, db) = (gaps[ia], gaps[ib]);
                    let mut get = |key: (usize, usize), p: Vec2| {
                        *known.entry(key).or_insert_with(|| {
                            points.push(p);
                            points.len() - 1
                        })
                    };
                    let [pa, pb] = [a, b].map(|c| place(c.0, c.1));
                    if da < 0.0 {
                        ring.push(get((ia, ia), pa));
                    }
                    if (da < 0.0) != (db < 0.0) {
                        let new = get((ia.min(ib), ia.max(ib)), pa + (pb - pa) * (da / (da - db)));
                        ring.push(new);
                        // Going out here, coming in there.
                        if da < 0.0 { cuts.insert(0, new) } else { cuts.push(new) }
                    }
                }
                for n in 2..ring.len() {
                    tris.push([ring[0], ring[n - 1], ring[n]]);
                }
                if let [a, b] = cuts[..] {
                    rim.push([a, b]);
                }
            }
        }
    }
    let first = body.vertices.len() as u32;
    let many = points.len();
    let dressed = crate::flesh::each(2 * many, |n| {
        let (p, over) = (points[n / 2], n % 2 == 0);
        let side = if p.y < 0.0 { -1.0 } else { 1.0 };
        let q = vec2(p.x, p.y.abs());
        // Half as thick as the finger is there, and else a quarter of a millimetre.
        let tall = |q: Vec2| {
            let (f, which) = finger(up(q));
            let bone = if which > 8.0 { 0.0 } else { (-f).max(0.0) };
            wing_y(q) + if over { -0.6 - 1.2 * bone.sqrt() } else { 0.6 + 1.2 * bone.sqrt() }
        };
        let m = vec3(q.x, tall(q), q.y);
        let slope = vec2(tall(q + vec2(0.5, 0.0)) - tall(q - vec2(0.5, 0.0)), tall(q + vec2(0.0, 0.5)) - tall(q - vec2(0.0, 0.5)));
        // In metres up is minus the photograph's down.
        let normal = vec3(slope.y * side, 1.0, slope.x * BAT.way).normalize() * if over { 1.0 } else { -1.0 };
        let at = BAT.put(vec3(m.x, m.y, m.z * side));
        let dye = BAT.dye(at);
        hang(plan, Vertex { colour: dye.colour, rough: 0.66 - 0.46 * dye.wet, hair: dye.fur, ..plan.dress(at, normal) })
    });
    body.vertices.extend(dressed);
    let on = |n: usize, under: usize| first + (2 * n + under) as u32;
    for t in tris {
        // The photograph looks left, so its turn is the other way round here.
        body.indices.extend([on(t[0], 0), on(t[2], 0), on(t[1], 0), on(t[0], 1), on(t[1], 1), on(t[2], 1)]);
    }
    for [a, b] in rim {
        body.indices.extend([on(a, 0), on(b, 0), on(a, 1), on(a, 1), on(b, 0), on(b, 1)]);
    }
}

/// Where the bones of one wing point when it is folded, in points of the
/// photograph: along the bat to its tail, down, and out.
const ARM: Vec3 = vec3(0.92, 0.26, 0.28);
const FOREARM: Vec3 = vec3(-0.96, 0.06, 0.22);
const HAND: [Vec3; 4] = [vec3(0.98, 0.00, -0.10), vec3(0.98, 0.02, -0.15), vec3(0.98, 0.04, -0.19), vec3(0.97, 0.06, -0.23)];

/// The bat with its wings folded that much, 0 spread and 1 shut, as it rests:
/// the wrists beside its head, the elbows at its hips and the fingers back along
/// the forearms. The places are read off photographs of resting ones.
#[must_use]
pub fn folded(plan: &Plan, much: f32) -> Pose {
    let much = much.clamp(0.0, 1.0);
    let mut turn = vec![Quat::IDENTITY; plan.bones.len()];
    let world = |v: Vec3, s: f32| {
        let w = BAT.put(v) - BAT.put(Vec3::ZERO);
        (w * vec3(s, 1.0, 1.0)).normalize()
    };
    let frame = |way: Vec3, over: Vec3| {
        let side = way.cross(over).normalize();
        Quat::from_mat3(&Mat3::from_cols(way, side.cross(way), side))
    };
    for (i, leg) in plan.legs.iter().enumerate() {
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        if !leg.front {
            // The feet back and near the tail.
            turn[leg.upper] = Quat::from_rotation_y(s * 0.45 * much);
            continue;
        }
        let rest = world(vec3(0.0, -1.0, -0.105), s);
        // Shut, its back looks up and out.
        let shut = world(vec3(0.0, -0.75, 0.65), s);
        let to = |b: usize, way: Vec3| {
            let b = &plan.bones[b];
            frame(world(way, s), shut) * frame((b.tail - b.head).normalize(), rest).inverse()
        };
        let (arm, fore) = (to(leg.upper, ARM), to(leg.lower, FOREARM));
        turn[leg.upper] = Quat::IDENTITY.slerp(arm, much);
        turn[leg.lower] = Quat::IDENTITY.slerp(arm.inverse() * fore, much);
        let hand = fore.inverse() * to(leg.cannon, HAND[1]);
        turn[leg.cannon] = Quat::IDENTITY.slerp(hand, much);
        for (k, way) in HAND.iter().enumerate() {
            let (a, b) = (at(i == 1, k, 0), at(i == 1, k, 1));
            turn[a] = Quat::IDENTITY.slerp(fore.inverse() * to(a, *way), much);
            // The end of the longest tucks in under the hand; the others lie straight.
            let bend = [0.12, 2.70, 0.20, 0.06][k];
            let [u, v] = [a, b].map(|b| (plan.bones[b].tail - plan.bones[b].head).normalize());
            let had = u.angle_between(v);
            turn[b] = Quat::from_axis_angle(rest, s * (bend - had) * smooth(0.45, 1.0, much));
        }
    }
    turn[bone::TAIL] = Quat::from_rotation_x(-0.20 * much);
    turn[REST + 1] = Quat::from_rotation_x(-0.25 * much);
    let mut joints: Vec<(Quat, Vec3)> = Vec::with_capacity(plan.bones.len());
    for (i, b) in plan.bones.iter().enumerate() {
        joints.push(match b.parent {
            Some(p) => {
                let (q, at) = joints[p];
                (q * turn[i], at + q * (b.head - plan.bones[p].head))
            }
            None => (turn[i], b.head),
        });
    }
    Pose { joints, stream: Vec3::ZERO, effort: Effort::default() }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spread 33 cm from tip to tip, shut no wider than twice its body, with whole
    /// skin: no edge is torn long on the way.
    #[test]
    fn the_sheet_looks_out() {
        let plan = Plan::bat(1);
        let mut body = Body::default();
        sheet(&plan, &mut body, 0.0016);
        let mut wrong = 0;
        for t in body.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| &body.vertices[i as usize]);
            let n = (b.pos - a.pos).cross(c.pos - a.pos);
            let flat = n.y.abs() > 0.5 * n.length();
            wrong += usize::from(flat && n.dot(a.normal) < 0.0);
        }
        assert!(wrong * 100 < body.indices.len() / 3, "{wrong} of {} look in", body.indices.len() / 3);
    }

    #[test]
    fn a_bat_folds_its_wings() {
        let plan = Plan::bat(1);
        let body = plan.grow(0.0016);
        for v in &body.vertices {
            assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3, "weights at {}", v.pos);
        }
        let wide = |much: f32| {
            let skin = body.posed(&folded(&plan, much));
            let (mut out, mut worst) = (0.0f32, (0.0, Vec3::ZERO));
            for t in body.indices.chunks(3) {
                for (a, b) in [(t[0], t[1]), (t[1], t[2])] {
                    let [a, b] = [a as usize, b as usize];
                    let long = skin[a].0.distance(skin[b].0);
                    if long > worst.0 {
                        worst = (long, BAT.back(body.vertices[a].pos));
                    }
                }
            }
            for v in &skin {
                out = out.max(v.0.x.abs());
            }
            assert!(worst.0 < 0.012, "at {much} an edge is {} m long, from {}", worst.0, worst.1);
            2.0 * out
        };
        let all = [0.0, 0.25, 0.5, 0.75, 1.0].map(wide);
        assert!((0.30..0.38).contains(&all[0]), "{all:?}");
        assert!(all[4] < 0.080, "{all:?}");
    }
}
