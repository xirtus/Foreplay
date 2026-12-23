// SPDX-License-Identifier: MPL-2.0
//! The figure of Liberty: one of our Genny people, posed, robed and scaled up in copper
//! (`foreplay-polyamour::nyc_liberty_figure`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The body is a `foreplay-people` woman in the statue's pose: weight on the left leg, the right
//! foot set back with the heel lifted, the right arm raised with the torch, the left forearm
//! holding the tablet against the side. Over her hangs a gown that falls from the bust and hips
//! to the ground in deep folds, with a cloak drawn from the left shoulder across to the right
//! hip. Head, neck and arms are the person's own skin. Everything is cut into copper plates
//! about as large as the 300 sheets of the real statue, so the skin can come apart plate by plate.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::classical::skin;
use bevy_math::{DVec2, DVec3};
use foreplay_people::PoseSpec;
use foreplay_people::{Person, PersonRecipe};
use std::collections::HashMap;
use std::f64::consts::TAU;

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// What the figure is made of and how it stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FigureSpec {
    /// Heel to the top of the head.
    pub height: f64,
    /// Which of our people stands for her.
    pub seed: u64,
    /// Size of a copper plate.
    pub plate: f64,
    /// Depth of the folds of the gown against the figure's height.
    pub folds: f64,
}

impl Default for FigureSpec {
    fn default() -> Self {
        Self {
            height: 111.0 * 0.3048 + 0.0254,
            seed: 1886,
            plate: 2.1,
            folds: 1.0,
        }
    }
}

/// The posed figure, still as plain meshes, before it is cut into plates.
#[derive(Clone, Debug, Default)]
pub struct Figure {
    /// Gown and cloak.
    pub robe: PieceMesh,
    /// Head, neck, arms and hands, and the toes that show under the hem.
    pub body: PieceMesh,
    /// Where the torch is held: the middle of the right hand in plan, the top of the fist in height.
    pub fist: DVec3,
    /// Left hand, where the tablet rests.
    pub left_hand: DVec3,
    /// Centre of the head and its radius.
    pub head: (DVec3, f64),
    /// Brow height on the head, where the crown sits.
    pub brow: f64,
    /// Plan position of the middle of the body at the hips.
    pub axis: DVec2,
    /// Radius of the head at the brow.
    pub crown: f64,
    /// Which way she looks (unit, level).
    pub facing: DVec3,
}

/// The statue's pose on a `foreplay-people` skeleton.
pub fn liberty_pose() -> PoseSpec {
    use foreplay_people::Side::{Left, Right};
    let mut p = PoseSpec::rest();
    // right arm raised high, a little forward and out
    p.rotate_side("humerus", Right, Z, 82.0);
    p.rotate_side("humerus", Right, Y, -14.0);
    for b in ["ulna", "radius"] {
        p.rotate_side(b, Right, Y, -12.0);
    }
    // left arm down at the side, forearm forward and up to hold the tablet
    p.rotate_side("humerus", Left, Z, -80.0);
    p.rotate_side("humerus", Left, X, -12.0);
    for b in ["ulna", "radius"] {
        p.rotate_side(b, Left, Y, -84.0);
    }
    // right foot set back, knee bent, heel lifted
    p.rotate_side("femur", Right, X, 13.0);
    p.rotate_side("tibia", Right, X, 26.0);
    p.rotate_side("talus", Right, X, -20.0);
    p.rotate_side("femur", Left, X, -3.0);
    p.rotate("lumbar_1", Z, -2.5);
    // a closed grip round the torch, the left fingers curled under the tablet
    foreplay_people::motion::curl_hand(&mut p, Right, 1.0);
    foreplay_people::motion::curl_hand(&mut p, Left, 0.45);
    p
}

fn hash(i: i64, j: i64) -> f64 {
    let mut h = (i as u32).wrapping_mul(0x8da6_b343) ^ (j as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    f64::from(h & 0xff_ffff) / 16_777_215.0
}
fn noise1(x: f64, seed: i64) -> f64 {
    let i = x.floor();
    let t = x - i;
    let s = t * t * (3.0 - 2.0 * t);
    hash(i as i64, seed) * (1.0 - s) + hash(i as i64 + 1, seed) * s
}

/// Poses the person, robes her and scales her to `s.height`. Errors if the person cannot be built.
pub fn liberty_figure(s: &FigureSpec) -> Result<Figure, String> {
    robed_figure(s, &liberty_pose())
}

/// One of our women in any `pose`, in a gown and cloak like Liberty's. The left arm, or a lowered
/// right one, hangs outside the cloth.
pub fn robed_figure(s: &FigureSpec, pose: &PoseSpec) -> Result<Figure, String> {
    let mut person = Person::new(&PersonRecipe {
        body_fat: 0.24,
        ..PersonRecipe::woman(s.seed, 1.70, 62.0)
    })
    .map_err(|e| format!("{e:?}"))?;
    // Carved, not alive: no trace of a smile.
    person.set_face(&foreplay_people::FaceMuscles::default());
    let rest = person.rest_skin();
    let posed = person.pose(pose).map_err(|e| format!("{e:?}"))?;
    let mesh = person.mesh(&posed);
    let p3 = |v: [f32; 3]| DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));

    // ---- what each vertex is, read off the T-pose ----
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in &rest {
        lo = lo.min(p3(*v));
        hi = hi.max(p3(*v));
    }
    let tall = hi.y - lo.y;
    let neck_y = lo.y + tall * 0.835;
    let arm_x = tall * 0.115;
    #[derive(Clone, Copy, PartialEq)]
    enum Part {
        Head,
        ArmL,
        ArmR,
        Torso,
    }
    let part = |r: DVec3| {
        if r.x > arm_x {
            Part::ArmL
        } else if r.x < -arm_x {
            Part::ArmR
        } else if r.y > neck_y {
            Part::Head
        } else {
            Part::Torso
        }
    };
    let parts: Vec<Part> = rest.iter().map(|r| part(p3(*r))).collect();
    // ground, scale, facing
    let (mut plo, mut phi) = (DVec3::MAX, DVec3::MIN);
    for (v, k) in posed.iter().zip(&parts) {
        if *k != Part::ArmR {
            plo = plo.min(p3(*v));
            phi = phi.max(p3(*v));
        }
    }
    let k = s.height / (phi.y - plo.y);
    let foot = plo.y;
    let at = |v: [f32; 3]| (p3(v) - DVec3::Y * foot) * k;
    let posed_s: Vec<DVec3> = posed.iter().map(|v| at(*v)).collect();
    let h = s.height;

    // ---- body parts that show: head, neck, arms ----
    let mut body = PieceMesh::default();
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let show = |i: usize| {
        let src = mesh.source[i] as usize;
        let pt = parts[src];
        let y = posed_s[src].y;
        pt != Part::Torso || y > h * 0.826
    };
    for t in mesh.indices.chunks_exact(3) {
        if t.iter().all(|&i| show(i as usize)) {
            for &i in t {
                let id = *remap.entry(i).or_insert_with(|| {
                    body.vertices.push(PieceVertex {
                        pos: at(mesh.positions[i as usize]).as_vec3().to_array(),
                        normal: mesh.normals[i as usize],
                        uv: mesh.uvs[i as usize],
                        edge: 0.0,
                    });
                    (body.vertices.len() - 1) as u32
                });
                body.indices.push(id);
            }
        }
    }

    // ---- landmarks ----
    let mut fist = DVec3::new(0.0, f64::MIN, 0.0);
    let mut lhand = DVec3::ZERO;
    let mut lmin = f64::MAX;
    let (mut hlo, mut hhi) = (DVec3::MAX, DVec3::MIN);
    for (v, pt) in posed_s.iter().zip(&parts) {
        match pt {
            Part::ArmR if v.y > fist.y => fist = *v,
            Part::ArmL => {}
            Part::Head => {
                hlo = hlo.min(*v);
                hhi = hhi.max(*v);
            }
            _ => {}
        }
    }
    // the hand is the far end of the left arm in the T-pose
    for (i, r) in rest.iter().enumerate() {
        if -f64::from(r[0]) < lmin {
            lmin = -f64::from(r[0]);
            lhand = posed_s[i];
        }
    }
    // the handle goes through the middle of the closed hand, not past its knuckles
    let (mut grip, mut gn) = (DVec3::ZERO, 0.0);
    for (i, r) in rest.iter().enumerate() {
        if f64::from(r[0]) < -tall * 0.37 {
            grip += posed_s[i];
            gn += 1.0;
        }
    }
    if gn > 0.0 {
        let g = grip / gn;
        fist = DVec3::new(g.x, fist.y, g.z);
    }
    let head_c = (hlo + hhi) * 0.5;
    let head_r = (hhi - hlo).max_element() * 0.5;
    // she faces the way the toes of the standing foot point: the side the torso bulges to
    // the people of foreplay-people face +Z
    let facing = DVec3::Z;
    let brow = hlo.y + (hhi.y - hlo.y) * 0.74;
    let (mut cr, mut cn) = (0.0, 0.0);
    for (v, pt) in posed_s.iter().zip(&parts) {
        if *pt == Part::Head && (v.y - brow).abs() < h * 0.008 {
            cr += DVec2::new(v.x - head_c.x, v.z - head_c.z).length();
            cn += 1.0;
        }
    }
    let crown_r = if cn > 0.0 {
        cr / cn
    } else {
        (hhi - hlo).x * 0.5
    };

    // ---- the gown: a sheet round the torso and legs, hung from the bust and hips ----
    let mut ax = DVec2::ZERO;
    let mut n: f64 = 0.0;
    for (v, pt) in posed_s.iter().zip(&parts) {
        if *pt == Part::Torso && v.y > h * 0.45 && v.y < h * 0.6 {
            ax += DVec2::new(v.x, v.z);
            n += 1.0;
        }
    }
    let ax = ax / n.max(1.0);
    let (na, nr) = (192usize, 168usize);
    let top = h * 0.826;
    let dy = top / (nr - 1) as f64;
    let mut env = vec![vec![0.0f64; na]; nr];
    let bin = |p: DVec3| {
        let d = DVec2::new(p.x, p.z) - ax;
        let a = d.x.atan2(d.y).rem_euclid(TAU);
        (((a / TAU) * na as f64) as usize % na, d.length())
    };
    for (v, pt) in posed_s.iter().zip(&parts) {
        // the torso, and the left arm down to the elbow, are under the cloth
        let under = *pt == Part::Torso;
        if !under || v.y > top || v.y < 0.0 {
            continue;
        }
        let row = ((v.y / dy).round() as usize).min(nr - 1);
        let (a, r) = bin(*v);
        for dr in row.saturating_sub(1)..=(row + 1).min(nr - 1) {
            for da in [na - 1, 0, 1] {
                let c = &mut env[dr][(a + da) % na];
                *c = c.max(r);
            }
        }
    }
    // fill bins nothing fell in from their neighbours round the ring
    for row in &mut env {
        for _ in 0..8 {
            let prev = row.clone();
            for i in 0..na {
                if row[i] == 0.0 {
                    row[i] = prev[(i + na - 1) % na].max(prev[(i + 1) % na]) * 0.98;
                }
            }
        }
    }
    let ease = 0.012 * h;
    let mut r = env.clone();
    for i in (0..nr - 1).rev() {
        for a in 0..na {
            // cloth falls almost straight from what holds it up
            let hang = r[i + 1][a] - 0.035 * dy;
            r[i][a] = (env[i][a] + ease).max(hang);
        }
    }
    // smooth round each row so the cloth does not follow every bump
    for row in &mut r {
        for _ in 0..6 {
            let prev = row.clone();
            for i in 0..na {
                row[i] = 0.25 * prev[(i + na - 1) % na] + 0.5 * prev[i] + 0.25 * prev[(i + 1) % na];
            }
        }
    }
    // folds: deep below the knee, gone at the bust; a few that wander; the hem flares to the ground
    let fold = |a: f64, y: f64| {
        let t = (1.0 - y / (h * 0.62)).clamp(0.0, 1.0);
        let depth = 0.018 * h * s.folds * t.powf(0.8);
        let wander = noise1(y / h * 4.0, 3) * 1.6;
        let mut f = 0.0;
        for (kf, w, sd) in [(9.0, 1.0, 1), (14.0, 0.55, 2), (23.0, 0.25, 4)] {
            let ph = noise1(a * kf / TAU * 0.5, sd) * 3.0 + wander;
            f += w * (a * kf + ph).sin().abs().powf(0.7);
        }
        depth * (f / 1.8 - 0.4)
    };
    let face_a = facing.x.atan2(facing.z).rem_euclid(TAU);
    let mut rows: Vec<Vec<DVec3>> = Vec::with_capacity(nr);
    for i in 0..nr {
        let y = dy * i as f64;
        let flare = 1.0 + 0.10 * (1.0 - y / (h * 0.06)).clamp(0.0, 1.0).powi(2);
        let mut ring = Vec::with_capacity(na);
        for a in 0..na {
            let ang = (a as f64 + 0.5) / na as f64 * TAU;
            // the cloak: a second layer from the left shoulder across to the right hip
            let side = (ang - face_a).sin();
            let band = y - (h * 0.50 + h * 0.11 * side);
            let cloak = if band > 0.0 {
                0.010 * h * (band / (h * 0.02)).min(1.0)
            } else {
                0.0
            };
            let cf = if cloak > 0.0 {
                0.004 * h * ((band * 9.0 / h + ang * 3.0) * TAU).sin()
            } else {
                0.0
            };
            let rad = r[i][a] * flare + fold(ang, y) + cloak + cf;
            ring.push(DVec3::new(
                ax.x + ang.sin() * rad,
                y,
                ax.y + ang.cos() * rad,
            ));
        }
        rows.push(ring);
    }
    // the yoke: from the shoulder line in to the neckline round the base of the neck
    let neck = DVec2::new(head_c.x, head_c.z);
    let last = rows[nr - 1].clone();
    for (j, (lift, keep)) in [(0.004, 0.55), (0.007, 0.25), (0.008, 0.0)]
        .iter()
        .enumerate()
    {
        let collar = 0.036 * h + 0.002 * h * j as f64;
        let ring = last
            .iter()
            .map(|p| {
                let d = DVec2::new(p.x, p.z) - neck;
                let to = neck + d.normalize_or_zero() * collar;
                let q = to + (DVec2::new(p.x, p.z) - to) * *keep;
                DVec3::new(q.x, top + lift * h, q.y)
            })
            .collect();
        rows.push(ring);
    }
    let robe = skin(&rows, true);
    Ok(Figure {
        robe,
        body,
        fist,
        left_hand: lhand,
        head: (head_c, head_r),
        brow,
        crown: crown_r,
        axis: ax,
        facing,
    })
}

/// Cuts a mesh into plates of about `size` and adds each as a piece.
pub fn plates(
    m: &mut BuildingModel,
    mesh: &PieceMesh,
    size: f64,
    thick: f64,
    stuff: Stuff,
) -> usize {
    let mut groups: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for t in mesh.indices.chunks_exact(3) {
        let c = t.iter().fold(DVec3::ZERO, |s, &i| {
            s + DVec3::from(mesh.vertices[i as usize].pos.map(f64::from))
        }) / 3.0;
        let key = (c / size).floor().as_i64vec3().to_array();
        groups.entry(key).or_default().extend_from_slice(t);
    }
    let mut keys: Vec<_> = groups.keys().copied().collect();
    keys.sort_unstable();
    let n = keys.len();
    for key in keys {
        let idx = &groups[&key];
        let mut map: HashMap<u32, u32> = HashMap::new();
        let mut p = PieceMesh::default();
        for &i in idx {
            let j = *map.entry(i).or_insert_with(|| {
                p.vertices.push(mesh.vertices[i as usize]);
                (p.vertices.len() - 1) as u32
            });
            p.indices.push(j);
        }
        m.once(crate::us_stone::solidify(&p, thick), stuff);
    }
    n
}

#[cfg(test)]
mod probe {
    #[test]
    #[ignore]
    fn where_things_are() {
        let person =
            foreplay_people::Person::new(&foreplay_people::PersonRecipe::woman(1886, 1.70, 62.0))
                .unwrap();
        let rest = person.rest_skin();
        let posed = person.pose(&super::liberty_pose()).unwrap();
        let top = rest
            .iter()
            .cloned()
            .fold([0.0f32; 3], |a, b| if b[1] > a[1] { b } else { a });
        let nose = rest
            .iter()
            .filter(|v| v[1] > 1.5)
            .cloned()
            .fold([0.0f32, 0.0, -9.0], |a, b| if b[2] > a[2] { b } else { a });
        let back = rest
            .iter()
            .filter(|v| v[1] > 1.5)
            .cloned()
            .fold([0.0f32, 0.0, 9.0], |a, b| if b[2] < a[2] { b } else { a });
        let lx = rest
            .iter()
            .enumerate()
            .max_by(|a, b| a.1[0].total_cmp(&b.1[0]))
            .unwrap();
        let rx = rest
            .iter()
            .enumerate()
            .min_by(|a, b| a.1[0].total_cmp(&b.1[0]))
            .unwrap();
        println!("top {top:?} nose {nose:?} back {back:?}");
        println!("rest +x tip {:?} posed {:?}", lx.1, posed[lx.0]);
        println!("rest -x tip {:?} posed {:?}", rx.1, posed[rx.0]);
        let toe = rest
            .iter()
            .enumerate()
            .filter(|(_, v)| v[1] < 0.1)
            .max_by(|a, b| a.1[2].total_cmp(&b.1[2]))
            .unwrap();
        println!("toe {:?} posed {:?}", toe.1, posed[toe.0]);
    }
}
