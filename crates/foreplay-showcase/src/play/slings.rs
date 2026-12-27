//! An arm in a sling: a pouch of cloth under the forearm, and a strap that runs from the hand
//! over the sound shoulder and down the back to the elbow.
//!
//! The pouch is pulled tight round whatever is in it, sleeve and all. The strap is a rubber band
//! that lies on the clothes: each step it gets shorter, and then every point of it that is
//! inside the body comes out again. Nothing says where it has to run, so it finds its way along
//! the neck of anybody.
use super::DynDraw;
use super::people::{GamePerson, Laid};
use crate::mesh::{Mesh, Vertex, mat};
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_anatomy::pose::{Affine, affine_point, bone_index};
use foreplay_drape::trim::normals;
use foreplay_people::Person;
use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

/// Blue clinic cloth, and the grey webbing of the strap. Linear.
const CLOTH: Vec3 = Vec3::new(0.030, 0.105, 0.290);
const HEM: Vec3 = Vec3::new(0.016, 0.055, 0.160);
const WEBBING: Vec3 = Vec3::new(0.42, 0.45, 0.50);

/// How the pouch is cut: rows along the forearm, points from one upper edge under the arm to the
/// other.
const ROWS: usize = 44;
const ROUND: usize = 25;
/// The upper edges, `rad` above the middle of the arm.
const EDGE: f32 = 0.95;
/// Beyond the elbow, and how much of the hand lies in it, metres.
const BEHIND: f32 = 0.055;
const HAND: f32 = 0.085;
/// Cloth off what is in it, and strap off what it lies on, metres.
const OFF: f32 = 0.006;
/// Half the width of the strap.
const HALF: f32 = 0.014;
/// How far a point of the strap is pulled out of line before it slides, metres. GUESS.
const GRIP: f32 = 0.0004;
/// Points of the strap.
const LINKS: usize = 44;

/// The sling of one person, for the arm that it was made for.
#[derive(Clone, Debug)]
pub struct Sling {
    pub left: bool,
    /// The bones of elbow, wrist, chest and the root of the middle finger, with each joint at rest.
    joints: [(usize, [f32; 3]); 4],
    /// Points of the skin from above the elbow to the fingers.
    arm: Vec<u32>,
    /// The trunk, up to the chin: its points, and triangles that number those.
    trunk: Vec<u32>,
    tris: Vec<[u32; 3]>,
    /// How wide the shoulders are, half.
    broad: f32,
    /// Where the strap lay last, seen from the chest; empty before the first time.
    strap: Vec<Vec3>,
    /// Which points of it lay on the body then.
    lies: Vec<bool>,
}

/// Points to lie on, each with the way out.
type Hull = Vec<(Vec3, Vec3)>;

fn soft(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rigid(m: &Affine) -> Mat4 {
    let row = |r: [f32; 4]| bevy_math::Vec4::from(r);
    Mat4::from_cols(row(m[0]), row(m[1]), row(m[2]), bevy_math::Vec4::W).transpose()
}

impl Sling {
    /// `None` for a body without arms or chest.
    pub fn new(person: &Person, left: bool) -> Option<Self> {
        let a = &person.anatomy;
        let side = if left { "L" } else { "R" };
        let bone = |n: &str| {
            let i = bone_index(a, n)?;
            let h = a.bones()[i].head;
            Some((i, [h[0], h[1], h[2]]))
        };
        let joints = [bone(&format!("ulna.{side}"))?, bone(&format!("carpal_proximal.{side}"))?, bone("sternum_manubrium")?, bone(&format!("finger_proximal_3.{side}"))?];
        let shoulder = bone(&format!("humerus.{side}"))?.1;
        let (skull, hip) = (bone("skull")?.1, bone(&format!("femur.{side}"))?.1);
        // At rest the arms point sideways; left is +x.
        let s = if left { 1.0 } else { -1.0 };
        let elbow = joints[0].1[0] * s;
        let rest = &person.body.rest_positions;
        let arm = (0..rest.len() as u32).filter(|i| rest[*i as usize][0] * s > elbow - 0.03).collect();
        let broad = shoulder[0].abs();
        let on = |p: &[f32; 3]| p[0].abs() < broad + 0.005 && (hip[1] + 0.05..skull[1] + 0.01).contains(&p[1]);
        let mut ids = vec![u32::MAX; rest.len()];
        let mut trunk = Vec::new();
        let mut tris = Vec::new();
        for t in person.triangles().iter().filter(|t| t.iter().all(|i| on(&rest[*i as usize]))) {
            tris.push(t.map(|i| {
                let id = &mut ids[i as usize];
                if *id == u32::MAX {
                    *id = trunk.len() as u32;
                    trunk.push(i);
                }
                *id
            }));
        }
        Some(Self { left, joints, arm, trunk, tris, broad, strap: Vec::new(), lies: vec![false; LINKS] })
    }

    /// The sling round this body as it lies now, with what is worn: points and ways out.
    pub fn draw(&mut self, laid: &Laid, worn: &[(Vec<Vec3>, Vec<Vec3>)], model: Mat4) -> DynDraw {
        let [elbow, wrist, _, finger] = self.joints.map(|(i, at)| Vec3::from(affine_point(&laid.mats[i], at)));
        let chest = rigid(&laid.mats[self.joints[2].0]);
        let from_chest = chest.inverse();
        let long = elbow.distance(wrist);
        let along = (wrist - elbow) / long.max(1e-4);
        let up = chest.transform_vector3(Vec3::Y);
        let up = (up - along * up.dot(along)).normalize_or(Vec3::Y);
        // Away from the belly.
        let mut out = along.cross(up);
        if out.dot(chest.transform_vector3(Vec3::Z)) < 0.0 {
            out = -out;
        }

        // Everything in the pouch, as (along, out, up) from the elbow, and with the wrist straight:
        // the cloth goes with the hand, however that is bent.
        let from_elbow = |p: Vec3| {
            let p = p - elbow;
            Vec3::new(p.dot(along), p.dot(out), p.dot(up))
        };
        let f = from_elbow(finger);
        let bends = Vec2::new(f.y, f.z) / (f.x - long).max(0.05);
        let middle = |x: f32| bends * (x - long).max(0.0);
        let seen = |p: Vec3| {
            let p = from_elbow(p);
            let by = middle(p.x);
            Vec3::new(p.x, p.y - by.x, p.z - by.y)
        };
        let (first, last) = (-BEHIND, long + HAND);
        let inside = |p: &Vec3| (first - 0.02..last + 0.02).contains(&p.x) && p.y.hypot(p.z) < 0.085;
        // The upper arm goes up out of the pouch, and is none of its business.
        let mut held: Vec<Vec3> = self.arm.iter().map(|i| seen(laid.skin[*i as usize].into())).filter(|p| inside(p) && p.z < 0.06).collect();
        let bare = held.len();
        let far = |held: &[Vec3], x: f32, way: Vec3| held.iter().filter(|p| (p.x - x).abs() < 0.016).map(|p| p.dot(way)).fold(0.0f32, f32::max);
        let sleeves: Vec<Vec3> = worn
            .iter()
            .flat_map(|(at, _)| at.iter().map(|p| seen(*p)))
            .filter(|p| inside(p) && p.z < 0.06)
            .filter(|p| {
                let way = Vec3::new(0.0, p.y, p.z).normalize_or(Vec3::Y);
                // Not the shirt on the belly behind it.
                p.dot(way) < far(&held[..bare], p.x, way) + 0.022
            })
            .collect();
        held.extend(sleeves);

        let angle = |j: usize| -(PI + EDGE) + (PI + 2.0 * EDGE) * j as f32 / (ROUND - 1) as f32;
        let mut wide = [[0.0f32; ROUND]; ROWS];
        let place = |k: usize| first + (last - first) * k as f32 / (ROWS - 1) as f32;
        for (k, row) in wide.iter_mut().enumerate() {
            for (j, r) in row.iter_mut().enumerate() {
                let (s, c) = angle(j).sin_cos();
                *r = far(&held, place(k).clamp(-0.02, long + 0.05), Vec3::new(0.0, c, s)).max(0.018);
            }
        }
        // Tight cloth runs straight from one high spot to the next, and never sharply round one.
        for step in 0..14 {
            let old = wide;
            for k in 0..ROWS {
                for j in 0..ROUND {
                    let near = (old[k.saturating_sub(1)][j] + old[(k + 1).min(ROWS - 1)][j]) * 0.5;
                    let beside = (old[k][j.saturating_sub(1)] + old[k][(j + 1).min(ROUND - 1)]) * 0.5;
                    wide[k][j] = if step < 8 { old[k][j].max(near).max(beside) } else { (2.0 * old[k][j] + near + beside) * 0.25 };
                }
            }
        }

        let mut m = Mesh { vertices: Vec::new(), indices: Vec::new() };
        let mut at = Vec::with_capacity(ROWS * ROUND);
        let mut colours = Vec::with_capacity(ROWS * ROUND);
        for (k, row) in wide.iter().enumerate() {
            let x = place(k);
            // Behind the elbow both sides are sewn together.
            let shut = soft(-0.012, first, x);
            for (j, r) in row.iter().enumerate() {
                // Its corner is turned in.
                let (s, c) = (-FRAC_PI_2 + (angle(j) + FRAC_PI_2) * (1.0 - 0.35 * shut)).sin_cos();
                let edge = (j.min(ROUND - 1 - j) as f32 / 3.0).min(1.0);
                // It hangs from the strap at the hand and from the seam at the elbow, so folds
                // run down and in from both, and are gone at the bottom. GUESS: 3 mm deep.
                let high = (angle(j) + FRAC_PI_2).abs() / (FRAC_PI_2 + EDGE);
                let slant = x + 0.05 * high * if x > 0.5 * long { 1.0 } else { -1.0 };
                let fold = 0.003 * high * high * (slant * 105.0 + 1.9 * (slant * 37.0).sin()).sin() * soft(0.0, 0.05, (x - 0.5 * long).abs());
                let r = r + OFF + fold;
                let by = middle(x);
                at.push(elbow + along * x + out * (by.x + c * r * (1.0 - 0.88 * shut)) + up * (by.y + s * r + 0.012 * shut));
                colours.push(HEM.lerp(CLOTH, soft(0.0, 0.6, edge)));
            }
        }
        let mut tris = Vec::new();
        for k in 0..ROWS - 1 {
            for j in 0..ROUND - 1 {
                let [a, b] = [k * ROUND + j, (k + 1) * ROUND + j].map(|i| i as u32);
                tris.extend([[a, a + 1, b], [a + 1, b + 1, b]]);
            }
        }
        add(&mut m, &at, &colours, &tris, |k| {
            let x = (at[k] - elbow).dot(along);
            let by = middle(x);
            at[k] - (elbow + along * x + out * by.x + up * by.y)
        });

        // From the outer edge at the hand to the seam behind the elbow.
        let row = |x: f32| ((x - first) / (last - first) * (ROWS - 1) as f32) as usize;
        let ends = [at[row(long + 0.01) * ROUND + ROUND - 1], at[row(-0.03) * ROUND]];
        let skin: Vec<Vec3> = self.trunk.iter().map(|i| laid.skin[*i as usize].into()).collect();
        let ways = normals(&skin, &self.tris);
        let bare: Hull = skin.into_iter().zip(ways).collect();
        // Only the shirt on the trunk: not sleeves, nor trousers.
        let near = |p: Vec3| {
            let p = from_chest.transform_point3(p) - Vec3::from(self.joints[2].1);
            p.x.abs() < self.broad + 0.02 && p.y > -0.45 && p.y < 0.20
        };
        let dressed: Hull = worn.iter().flat_map(|(at, out)| at.iter().copied().zip(out.iter().copied())).filter(|(p, _)| near(*p)).collect();
        let (path, ways) = self.pull(ends, &chest, [&bare, &dressed]);
        let n = path.len();
        let (mut at, mut tris) = (Vec::with_capacity(2 * n), Vec::new());
        for i in 0..n {
            let way = (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec3::Y);
            let across = way.cross(ways[i]).normalize_or(Vec3::X) * HALF;
            at.extend([path[i] - across, path[i] + across]);
            if i > 0 {
                let a = 2 * i as u32 - 2;
                tris.extend([[a, a + 1, a + 2], [a + 1, a + 3, a + 2]]);
            }
        }
        add(&mut m, &at, &vec![WEBBING; 2 * n], &tris, |k| ways[k / 2]);
        DynDraw { skin: None, mesh: Arc::new(m), model }
    }

    /// The strap between its `ends`, with the way out of the body at each point.
    fn pull(&mut self, ends: [Vec3; 2], chest: &Mat4, hulls: [&Hull; 2]) -> (Vec<Vec3>, Vec<Vec3>) {
        let mut steps = 4;
        if self.strap.len() != LINKS {
            // Well clear of everybody, over the sound shoulder.
            let s = if self.left { -1.0 } else { 1.0 };
            let c = Vec3::from(self.joints[2].1);
            let b = self.broad;
            let over = [ends[0], chest.transform_point3(c + Vec3::new(0.45 * b * s, -0.02, 0.12)), chest.transform_point3(c + Vec3::new(0.55 * b * s, 0.14, -0.04)), chest.transform_point3(c + Vec3::new(0.35 * b * s, 0.0, -0.24)), ends[1]];
            let back = chest.inverse();
            self.strap = (0..LINKS)
                .map(|i| {
                    let t = i as f32 / (LINKS - 1) as f32 * 4.0;
                    let k = (t as usize).min(3);
                    back.transform_point3(over[k].lerp(over[k + 1], t - k as f32))
                })
                .collect();
            steps = 600;
        }
        let mut p: Vec<Vec3> = self.strap.iter().map(|p| chest.transform_point3(*p)).collect();
        let mut ways = vec![Vec3::ZERO; LINKS];
        (p[0], p[LINKS - 1]) = (ends[0], ends[1]);
        for step in 0..steps {
            // The long way there takes a few points of the body, the last of it all of them.
            let some = if step + 60 < steps { 6 } else { 1 };
            for i in 1..LINKS - 1 {
                let pull = ((p[i - 1] + p[i + 1]) * 0.5 - p[i]) * 0.8;
                // Where it lies on cloth it only slides when it is pulled hard enough.
                let grip = if some == 1 && self.lies[i] { GRIP } else { 0.0 };
                p[i] += pull * (1.0 - grip / pull.length().max(grip).max(1e-9));
            }
            self.lies.fill(false);
            for i in 1..LINKS - 1 {
                for hull in hulls {
                    let near = hull.iter().step_by(some).map(|h| (h.0.distance_squared(p[i]), h)).min_by(|a, b| a.0.total_cmp(&b.0));
                    let Some((_, (q, way))) = near else { continue };
                    let deep = OFF - (p[i] - *q).dot(*way);
                    // Whatever is this deep is the far side of something thin.
                    if (0.0..0.09).contains(&deep) {
                        p[i] += *way * deep;
                    }
                    self.lies[i] |= deep > -0.002;
                    if deep > -0.03 {
                        ways[i] = *way;
                    }
                }
            }
        }
        let back = chest.inverse();
        self.strap = p.iter().map(|p| back.transform_point3(*p)).collect();
        // Where it hangs free it turns from one side to the other little by little.
        let known: Vec<usize> = (0..LINKS).filter(|i| ways[*i] != Vec3::ZERO).collect();
        for i in 0..LINKS {
            let next = known.iter().copied().find(|k| *k >= i);
            let last = known.iter().copied().rev().find(|k| *k <= i);
            ways[i] = match (last, next) {
                (Some(a), Some(b)) if a < b => ways[a].lerp(ways[b], (i - a) as f32 / (b - a) as f32),
                (Some(a), _) | (None, Some(a)) => ways[a],
                _ => chest.transform_vector3(Vec3::Z),
            };
        }
        for _ in 0..3 {
            let old = ways.clone();
            for i in 1..LINKS - 1 {
                ways[i] = (old[i - 1] + old[i] * 2.0 + old[i + 1]).normalize_or(old[i]);
            }
        }
        (p, ways)
    }
}

/// Adds a piece to `m`; `out` says roughly where its outside is.
fn add(m: &mut Mesh, at: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], out: impl Fn(usize) -> Vec3) {
    let from = m.vertices.len() as u32;
    let n = normals(at, tris);
    m.vertices.extend(at.iter().enumerate().map(|(i, p)| {
        let n = if n[i].dot(out(i)) < 0.0 { -n[i] } else { n[i] };
        let c = colours[i];
        Vertex { pos: (*p).into(), normal: n.into(), uv: [0.0; 2], color: [c.x, c.y, c.z, 1.0], mat: mat::FABRIC, aux: 0.0, wind: 0.0, ao: 1.0 }
    }));
    m.indices.extend(tris.iter().flatten().map(|i| i + from));
}

impl GamePerson {
    /// Their arm hangs in a sling, `Some(true)` for the left, or in none.
    pub fn slung(&mut self, arm: Option<bool>) {
        if self.sling.as_ref().map(|s| s.left) != arm {
            self.sling = arm.and_then(|left| Sling::new(&self.person, left));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_people::{PersonRecipe, PoseSpec};

    /// With the forearm before the belly, as somebody in a sling holds it.
    fn laid(person: &Person, left: bool) -> Laid {
        let mut pose = foreplay_people::Motion::Idle.pose(&person.anatomy, 0.0);
        let s = if left { foreplay_people::Side::Left } else { foreplay_people::Side::Right };
        for b in ["ulna", "radius"] {
            pose.rotate_side(b, s, [0.0, 1.0, 0.0], -85.0);
        }
        let pose: PoseSpec = pose;
        let mats = person.bone_matrices(&pose).expect("pose");
        Laid { skin: person.skin(&mats), mats, ..Laid::default() }
    }

    #[test]
    fn the_strap_lies_on_everybody_and_stays_there() {
        for (who, left) in [(PersonRecipe::man(3, 1.86, 96.0), true), (PersonRecipe::woman(5, 1.62, 55.0), false)] {
            let person = Person::new(&who).expect("a person");
            let body = laid(&person, left);
            let mut sling = Sling::new(&person, left).expect("an arm");
            sling.draw(&body, &[], Mat4::IDENTITY);
            let first = sling.strap.clone();
            for _ in 0..30 {
                sling.draw(&body, &[], Mat4::IDENTITY);
            }
            let moved = first.iter().zip(&sling.strap).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max);
            let top = sling.strap.iter().copied().max_by(|a, b| a.y.total_cmp(&b.y)).unwrap();
            let longest = sling.strap.windows(2).map(|w| w[0].distance(w[1])).fold(0.0, f32::max);
            let c = Vec3::from(sling.joints[2].1);
            println!("{left}: top {:.3} beside the middle and {:.3} over the breastbone, moved {moved:.4} m, longest link {longest:.3}", top.x, top.y - c.y);
            assert!(moved < 0.012, "at rest it lies still");
            assert!(top.y > c.y + 0.02, "it hangs from the shoulder");
            assert!((top.x > 0.0) != left && top.x.abs() < sling.broad, "over the sound one");
            assert!(longest < 0.09);
        }
    }
}
