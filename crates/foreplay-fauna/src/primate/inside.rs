//! Where the joints of an ape lie, under the names the scan of a person's
//! inside gives them, and the long bones of its feet, which are no person's.

use super::body::{Body, Frame, On, mirror};
use crate::coat::smooth;
use crate::shape::{egg, join, limb};
use bevy_math::{Vec3, vec3};
use std::collections::HashMap;

const MM: f32 = 0.001;
const SIDES: [&str; 2] = ["l", "r"];

/// The joints in metres, and across each elbow towards its inner side.
#[must_use]
pub fn joints(body: &Body) -> (HashMap<String, Vec3>, [Vec3; 2]) {
    let b = &body.build;
    let mut all = HashMap::new();
    let real = |side: usize, p: Vec3| if side == 0 { p } else { mirror(p) } * MM;
    let mut elbows = [Vec3::X; 2];
    let head = body.bone(0, On::Head);
    let nape = head.put(vec3(0.0, b.nape.y, b.nape.z)) * MM;
    let mut eyes = Vec3::ZERO;
    for (side, name) in SIDES.into_iter().enumerate() {
        let mut put = |n: &str, p: Vec3| all.insert(format!("{name}_{n}"), real(side, p));
        let at = |on: On| body.bone(side, on);
        let chest = at(On::Chest);
        put("shoulder", chest.put(b.shoulder));
        put("clavicle", chest.put(b.shoulder + vec3(-0.88 * b.shoulder.x, 0.02 * b.shoulder.y, 0.16 * b.shoulder.y)));
        put("elbow", at(On::Fore).at);
        put("wrist", at(On::Hand).at);
        put("hip", at(On::Pelvis).put(b.hip));
        put("knee", at(On::Shin).at);
        put("ankle", at(On::Foot).at);
        put("eye", at(On::Head).put(b.head.eye));
        let foot = body.rays[side][1];
        put("ball", (foot[1].joints[0] + foot[2].joints[0]) * 0.5);
        put("toe", (foot[1].joints[3] + foot[2].joints[3]) * 0.5);
        for (i, ray) in body.rays[side][0].iter().enumerate() {
            let names = if i == 0 { ["0", "1", "2", "tip"] } else { ["1", "2", "3", "tip"] };
            for (n, p) in names.into_iter().zip(ray.joints) {
                put(&format!("finger{i}_{n}"), p);
            }
        }
        // The hinge of the elbow: across the arm, away from where it bends.
        let (a, e, w) = (chest.put(b.shoulder), at(On::Fore).at, at(On::Hand).at);
        let hinge = (e - a).cross(w - e).normalize_or(Vec3::X);
        elbows[side] = real(side, if hinge.x > 0.0 { -hinge } else { hinge }) / MM;
        eyes += real(side, at(On::Head).put(b.head.eye)) * 0.5;
    }
    // The neck ends where the skull begins; the scan looks for that place
    // below a crown.
    all.insert("nape".into(), vec3(eyes.x, eyes.y, nape.z));
    all.insert("crown".into(), eyes + Vec3::Y * ((eyes.y - nape.y) / 0.42).max(0.01));
    (all, elbows)
}

/// Distance to the skin round one segment of the scan, in metres.
#[must_use]
pub fn skin(body: &Body, segment: &str, p: Vec3) -> f32 {
    let q = p / MM;
    let far = match segment.split_once('_') {
        Some((side, part)) => {
            let on = match part {
                "arm" => On::Upper,
                "ulna" | "radius" => On::Fore,
                "thigh" => On::Thigh,
                "shin" => On::Shin,
                "foot" | "toes" => On::Foot,
                _ => On::Hand,
            };
            body.part_far(Some(usize::from(side == "r")), &[on], q)
        }
        None if segment == "torso" => body.part_far(None, &[On::Pelvis, On::Chest], q),
        None => body.part_far(None, &[On::Chest, On::Head], q),
    };
    far * MM
}

/// The muscle of the nape, from the crest and the back of the skull to the
/// shoulder blades: a sheet under the skin that thins out all round.
#[derive(Clone, Copy, Debug)]
pub struct Nape {
    top: Vec3,
    way: Vec3,
    long: f32,
    back: Vec3,
    size: f32,
}

impl Nape {
    #[must_use]
    pub fn new(body: &Body) -> Self {
        let (b, chest) = (&body.build, body.bone(0, On::Chest));
        let top = body.bone(0, On::Head).put(b.nape);
        let root = chest.put(vec3(0.0, 0.86 * b.shoulder.y, -0.08 * b.shoulder.y));
        let way = (root - top).normalize_or(Vec3::NEG_Y);
        let back = chest.turn * Vec3::NEG_Z;
        Self { top, way, long: root.distance(top), back: (back - way * back.dot(way)).normalize_or(Vec3::Y), size: b.size }
    }

    /// The box it lies in.
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let ends = [self.top - self.way * 0.5 * self.long, self.top + self.way * 1.7 * self.long];
        let more = Vec3::splat(260.0 * self.size);
        (ends[0].min(ends[1]) - more, ends[0].max(ends[1]) + more)
    }

    #[must_use]
    pub fn far(&self, body: &Body, p: Vec3) -> f32 {
        let k = self.size;
        let head = body.build.head;
        let q = body.face(Vec3::ZERO);
        let q = body.bone(0, On::Head).turn.inverse() * (p - q);
        let along = (p - self.top).dot(self.way) / self.long;
        let off = p - self.top - self.way * along * self.long;
        let round = off.dot(self.back) / off.length().max(1.0);
        // It dives under the others towards the breast, the back and the face.
        let deep = 11.0 + 95.0 * smooth(1.0, 1.65, along) + 95.0 * smooth(0.15, -0.35, round) + 95.0 * smooth(-125.0, -85.0, q.z / head.scale);
        // A sheet, not the whole neck.
        let skin = body.far(p) + deep * k;
        let sheet = skin.max(-(skin + 42.0 * k));
        sheet.max(1.0 - head.skull(q))
    }

    /// Counts the bundles of fibres, which run from the skull to the back.
    #[must_use]
    pub fn grain(&self, p: Vec3) -> f32 {
        let along = (p - self.top).dot(self.way);
        let off = p - self.top - self.way * along;
        let side = self.way.cross(self.back);
        40.0 + 9.0 * off.dot(side).atan2(off.dot(self.back)) + 0.004 * along / self.size
    }
}

/// One bone of the foot: a shaft with a head at each end.
fn shaft(p: Vec3, a: Vec3, b: Vec3, r: f32) -> f32 {
    let long = a.distance(b);
    let (c, d) = (a.lerp(b, r / long), b.lerp(a, r / long));
    let mut far = limb(p, c, d, 0.58 * r, 0.52 * r);
    far = join(far, (p - c).length() - r, 0.9 * r);
    join(far, (p - d).length() - 0.86 * r, 0.8 * r)
}

/// The five rays of one foot, millimetres, `p` mirrored for the right one.
/// The great toe stands off like a thumb.
#[must_use]
pub fn foot_bones(body: &Body, side: usize, p: Vec3) -> f32 {
    let f: Frame = body.bone(side, On::Foot);
    let heel = body.build.heel;
    let mut far = f32::MAX;
    for (i, ray) in body.rays[side][1].iter().enumerate() {
        let r = 0.52 * ray.thick[0];
        let x = (i as f32 - 1.6) * -0.55 * ray.thick[0];
        let from = f.put(vec3(if i == 0 { 1.5 * -x.abs() } else { x }, -0.42 * heel, 0.34 * heel));
        far = far.min(shaft(p, from, ray.joints[0], r));
        for (k, w) in ray.joints.windows(2).enumerate() {
            far = far.min(shaft(p, w[0].lerp(w[1], 0.04), w[1].lerp(w[0], 0.04), r * [0.86, 0.74, 0.66][k]));
        }
    }
    // Heel, talus and the small bones before them.
    let q = f.own(p);
    let hind = join(egg(q - vec3(0.0, -0.45 * heel, -0.55 * heel), vec3(0.24, 0.27, 0.52) * heel), egg(q - vec3(0.0, -0.12 * heel, 0.02 * heel), vec3(0.27, 0.22, 0.36) * heel), 0.1 * heel);
    let mid = egg(q - vec3(0.0, -0.36 * heel, 0.30 * heel), vec3(0.40, 0.17, 0.22) * heel);
    far.min(hind).min(mid)
}

#[cfg(test)]
mod tests {
    use super::super::ALL;
    use super::*;
    use crate::shape::nets;

    #[test]
    fn every_skull_lies_under_its_skin() {
        for kind in ALL {
            let build = kind.shape.build();
            let body = Body::new(build.clone(), &(kind.stands)(&build));
            let k = build.head.scale;
            let s = nets(vec3(-140.0, -240.0, -270.0) * k, vec3(140.0, 205.0, 160.0) * k, 5.0 * k, &|p| build.head.skull(p).min(build.head.jaw(p)));
            assert!(s.p.len() > 2000, "{}", kind.name);
            let out: Vec<Vec3> = s.p.iter().filter(|&&p| body.far(body.face(p)) > k).map(|&p| p / k).collect();
            assert!(out.len() * 50 < s.p.len(), "{}: {} of {} poke out, as at {:?}", kind.name, out.len(), s.p.len(), out.iter().step_by(1 + out.len() / 9).map(|p| p.round()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn the_scan_goes_into_every_kind() {
        use foreplay_people::inner_body::{Beast, BodyScan, Tissue};
        let scan = BodyScan::builtin();
        for kind in ALL {
            let build = kind.shape.build();
            let body = Body::new(build.clone(), &(kind.stands)(&build));
            let (joints, elbows) = joints(&body);
            let round = |s: &str, p: Vec3| skin(&body, s, p);
            let whole = |p: Vec3| body.far(p / MM) * MM;
            let fit = scan.carried(&Beast { joints, elbows, skin: &round, whole: &whole, hips: 1.4 }).expect("every joint is there");
            let mut worst = 0.0f32;
            for (i, part) in scan.parts.iter().enumerate() {
                if part.tissue == Tissue::Muscle && !scan.in_head(&fit, i) {
                    worst = fit.positions[i].iter().step_by(23).map(|&p| whole(p)).fold(worst, f32::max);
                }
            }
            assert!(worst < 0.012, "{}: a muscle stands {worst} m out of the skin", kind.name);
        }
    }
}
