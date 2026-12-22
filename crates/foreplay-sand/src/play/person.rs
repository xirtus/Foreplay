//! The surfer is a Genny person: a real scan body from `foreplay-people` (Meta's MHR basis on Genny's
//! anatomy skeleton), fitted onto the walker's thirteen bones and dressed in a shorty wetsuit.
//!
//! How it fits: the person's arms are first lowered to the walker's rest pose with Genny's own
//! skinning, so nothing is bent far by the carry below. Every Genny bone then belongs to one walker
//! bone. Each walker bone's frame on the posed person is carried onto the walker's rest frame,
//! stretched along the bone to the walker's length, and a vertex moves by its own Genny weights over
//! those carries. So the body takes the walker's rest pose and proportions and skins with its bones.
//! The hands and feet are cut at the wrists and ankles: the walker has finer ones of its own that
//! grip, take sand and print the beach.
use super::glove::strongest;
use crate::render::scene::Skin;
use crate::volume::Mesh;
use bevy_math::{Mat3, Mat4, Vec3};
use foreplay_people::{Hair, Outfit, Person, PersonRecipe, PoseSpec, Region};

/// Garments, as `body::parts` numbers them. Skin whose last number is over a half is the suit.
pub const SKIN: u8 = 5;
pub const HAIR: u8 = 6;

/// Who the surfer is: a sporty woman of 1.74 m. `FOREPLAY_SAND_PERSON` picks another seed; 0 brings
/// back the drawn figure.
pub fn recipe() -> Option<PersonRecipe> {
    let seed = match std::env::var("FOREPLAY_SAND_PERSON") {
        Ok(s) => s.trim().parse::<u64>().ok()?,
        Err(_) => 11,
    };
    if seed == 0 {
        return None;
    }
    let mut r = PersonRecipe::woman(seed, 1.74, 60.0);
    r.muscle = 0.65;
    r.body_fat = 0.22;
    r.skin_tone = 0.42;
    Some(r)
}

/// Genny bone stems for each walker bone's two ends, as (stem, end): `true` reads the bone's tail.
const ENDS: [((&str, bool), (&str, bool)); 13] = [
    (("root", false), ("thoracic_12", false)),
    (("thoracic_12", false), ("cervical_7", false)),
    (("cervical_2", false), ("skull", true)),
    (("humerus.R", false), ("humerus.R", true)),
    (("radius.R", false), ("radius.R", true)),
    (("humerus.L", false), ("humerus.L", true)),
    (("radius.L", false), ("radius.L", true)),
    (("femur.R", false), ("femur.R", true)),
    (("tibia.R", false), ("talus.R", false)),
    (("talus.R", false), ("metatarsal_2.R", true)),
    (("femur.L", false), ("femur.L", true)),
    (("tibia.L", false), ("talus.L", false)),
    (("talus.L", false), ("metatarsal_2.L", true)),
];
/// The Genny bone that starts each walker bone's share; bones below inherit their parent's.
const STARTS: [(&str, u8); 18] = [
    ("root", 0),
    ("thoracic_12", 1),
    ("cervical_2", 2),
    ("skull", 2),
    ("humerus.R", 3),
    ("ulna.R", 4),
    ("radius.R", 4),
    ("humerus.L", 5),
    ("ulna.L", 6),
    ("radius.L", 6),
    ("femur.R", 7),
    ("tibia.R", 8),
    ("fibula.R", 8),
    ("talus.R", 9),
    ("femur.L", 10),
    ("tibia.L", 11),
    ("fibula.L", 11),
    ("talus.L", 12),
];
/// Where the walker's own hands and feet take over.
const CUTS: [&str; 4] = [
    "carpal_proximal.R",
    "carpal_proximal.L",
    "talus.R",
    "talus.L",
];

fn frame(a: Vec3, b: Vec3, pole: Vec3) -> Mat3 {
    let y = (b - a).normalize_or(Vec3::Y);
    let z = pole.reject_from_normalized(y).normalize_or(Vec3::Z);
    Mat3::from_cols(y.cross(z), y, z)
}

/// What came out of a fit, besides the mesh: where the face and crown ended up.
#[derive(Clone, Copy, Debug)]
pub struct Fitted {
    pub crown: f32,
    /// the front of the face beside the nose at eye height (x 0.034)
    pub face_z: f32,
    pub eye_y: f32,
    /// halfway between the back and the front of the head above the eyes
    pub head_z: f32,
    /// half the head's width at eye height
    pub half_width: f32,
    /// the head from back to front above the eyes
    pub depth: f32,
}

/// The person on the walker's rest bones `seg`, dressed by region. Vertices are laid out as the
/// sand meshes are: position, normal, garment, how far inside the suit (0.5 the hem).
pub fn dress(p: &Person, seg: &[(Vec3, Vec3); 13]) -> Option<(Mesh, Skin, Fitted)> {
    let a = &p.anatomy;
    let bones = a.bones();
    let name = |i: usize| a.bone_name(i).unwrap_or("");
    let find = |n: &str| (0..bones.len()).find(|&i| name(i) == n);
    // the walker's rest pose has the arms hanging 23 degrees out from the sides
    let (sh, wr) = (seg[5].0, seg[6].1);
    let down = 90.0 - ((wr.x - sh.x).atan2(sh.y - wr.y)).to_degrees();
    let mut pose = PoseSpec::rest();
    pose.rotate("humerus.L", [0.0, 0.0, 1.0], -down);
    pose.rotate("humerus.R", [0.0, 0.0, 1.0], down);
    let mats = p.bone_matrices(&pose).ok()?;
    let rest = p.skin(&mats);
    let at = |i: usize, tail: bool| {
        let h = if tail { bones[i].tail } else { bones[i].head };
        Vec3::from(foreplay_anatomy::pose::affine_point(
            &mats[i],
            [h[0], h[1], h[2]],
        ))
    };
    // which walker bone each Genny bone belongs to, and whether it is cut away
    let mut owner = vec![u8::MAX; bones.len()];
    let mut cut = vec![false; bones.len()];
    for (n, k) in STARTS {
        owner[find(n)?] = k;
    }
    let cuts: Vec<usize> = CUTS.iter().map(|n| find(n)).collect::<Option<_>>()?;
    for &c in &cuts {
        cut[c] = true;
    }
    // parents may come after children: settle by walking up
    fn settle(
        i: usize,
        b: &[foreplay_anatomy::soa::Bone],
        owner: &mut [u8],
        cut: &mut [bool],
        done: &mut [bool],
    ) {
        if done[i] {
            return;
        }
        done[i] = true;
        let parent = b[i].parent as usize;
        if parent < b.len() && parent != i {
            settle(parent, b, owner, cut, done);
            if owner[i] == u8::MAX {
                owner[i] = owner[parent];
            }
            cut[i] |= cut[parent];
        } else if owner[i] == u8::MAX {
            owner[i] = 0;
        }
    }
    let mut done = vec![false; bones.len()];
    for i in 0..bones.len() {
        settle(i, bones, &mut owner, &mut cut, &mut done);
    }
    // each walker bone's carry from the posed person onto the walker's rest
    let mut carry = [Mat4::IDENTITY; 13];
    let ends = ENDS
        .iter()
        .map(|((na, ta), (nb, tb))| Some((at(find(na)?, *ta), at(find(nb)?, *tb))))
        .collect::<Option<Vec<_>>>()?;
    // the head is scaled whole, by how much taller the walker stands than the person
    // (hip to neck and hip to ankle), so it keeps the person's adult proportions
    let tall = |k: usize| seg[k].0.distance(seg[k].1) / ends[k].0.distance(ends[k].1).max(1e-4);
    let up = |k: usize| ends[k].0.distance(ends[k].1);
    let grow = (tall(0) * up(0) + tall(1) * up(1) + tall(7) * up(7) + tall(8) * up(8))
        / (up(0) + up(1) + up(7) + up(8));
    for (k, &(ma, mb)) in ends.iter().enumerate() {
        let (wa, wb) = seg[k];
        let pole = if k == 9 || k == 12 { Vec3::Y } else { Vec3::Z };
        // limbs and trunk take the walker's lengths
        let scale = if k == 2 {
            Vec3::splat(grow)
        } else {
            Vec3::new(1.0, tall(k).clamp(0.8, 1.25), 1.0)
        };
        let to = Mat4::from_translation(wa)
            * Mat4::from_mat3(frame(wa, wb, pole))
            * Mat4::from_scale(scale);
        let from = Mat4::from_translation(ma) * Mat4::from_mat3(frame(ma, mb, pole));
        carry[k] = to * from.inverse();
    }
    let nv = rest.len();
    let mut pos = Vec::with_capacity(nv);
    let mut skin: Skin = Vec::with_capacity(nv);
    let mut hidden = vec![false; nv];
    let mut main = vec![0u8; nv];
    for (k, q) in rest.iter().enumerate() {
        let q = Vec3::from(*q);
        let (js, ws) = (p.body.bones[k], p.body.weights[k]);
        let mut w = [0f32; 13];
        let mut gone = 0.0;
        for (j, x) in js.iter().zip(ws) {
            let j = *j as usize;
            w[owner[j] as usize] += x;
            if cut[j] {
                gone += x;
            }
        }
        hidden[k] = gone > 0.5;
        let s: f32 = w.iter().sum::<f32>().max(1e-6);
        let mut o = Vec3::ZERO;
        for (b, x) in w.iter().enumerate() {
            if *x > 0.0 {
                o += carry[b].transform_point3(q) * (x / s);
            }
        }
        pos.push(o);
        let sk = strongest((0..13u8).map(|b| (b, w[b as usize])).collect());
        main[k] = sk.0[0];
        skin.push(sk);
    }
    // the shins narrow into the walker's own ankles, which overlap them from 0.15 m down
    for k in 0..nv {
        if matches!(main[k], 8 | 11) && pos[k].y < 0.17 {
            let (a, e) = seg[main[k] as usize];
            let t = ((pos[k] - a).dot(e - a) / (e - a).length_squared()).clamp(0.0, 1.0);
            let c = a.lerp(e, t);
            let f = 0.80 + 0.20 * ((pos[k].y - 0.10) / 0.07).clamp(0.0, 1.0);
            pos[k] = c + (pos[k] - c) * f;
        }
    }
    // a shorty wetsuit: the trunk, the upper arms to above the elbow, the thighs to above the
    // knee. Each vertex carries how far inside the suit it is (metres, negative outside), so the
    // hem is drawn where that crosses zero, straight across the triangles, not along their edges.
    let regions = p.regions();
    let along = |k: usize, b: usize| {
        let (a, e) = seg[b];
        (pos[k] - a).dot(e - a) / (e - a).length()
    };
    let neck = seg[1].1;
    let inside = |k: usize| -> f32 {
        let q = pos[k];
        let len = |b: usize| seg[b].0.distance(seg[b].1);
        match main[k] {
            0 => 1.0,
            1 => {
                let r = q.x.hypot(q.z - neck.z);
                neck.y - 0.045 + 1.3 * (r - 0.065).max(0.0) - q.y
            }
            b @ (3 | 5) => 0.55 * len(b as usize) - along(k, b as usize),
            b @ (7 | 10) => 0.42 * len(b as usize) - along(k, b as usize),
            _ => -1.0,
        }
    };
    let ids: Vec<u8> = (0..nv)
        .map(|k| match regions.get(k) {
            Some(Region::Hair) => HAIR,
            _ => SKIN,
        })
        .collect();
    let hem: Vec<f32> = (0..nv)
        .map(|k| match ids[k] {
            HAIR => 0.0,
            _ => (0.5 + inside(k) / 0.04).clamp(0.0, 1.0),
        })
        .collect();
    let tris = p.triangles();
    let normals = |pos: &[Vec3]| {
        let mut n = vec![Vec3::ZERO; nv];
        for t in tris {
            let [a, b, c] = t.map(|i| pos[i as usize]);
            let f = (b - a).cross(c - a);
            for i in t {
                n[*i as usize] += f;
            }
        }
        n.iter()
            .map(|v| v.normalize_or(Vec3::Y))
            .collect::<Vec<_>>()
    };
    // neoprene is a few millimetres thick
    let n0 = normals(&pos);
    for k in 0..nv {
        pos[k] += n0[k] * 0.003 * ((hem[k] - 0.3) / 0.4).clamp(0.0, 1.0);
    }
    let n1 = normals(&pos);
    let mut m = Mesh::default();
    for k in 0..nv {
        let (q, n) = (pos[k], n1[k]);
        m.v.extend_from_slice(&[q.x, q.y, q.z, n.x, n.y, n.z, ids[k] as f32, hem[k]]);
    }
    for t in tris {
        if t.iter().any(|&i| hidden[i as usize]) {
            continue;
        }
        m.i.extend_from_slice(t);
    }
    // where the head ended up, for the hat and the glasses
    let head: Vec<Vec3> = (0..nv).filter(|&k| main[k] == 2).map(|k| pos[k]).collect();
    let crown = head.iter().map(|q| q.y).fold(f32::MIN, f32::max);
    let eye_y = crown - 0.130;
    let face_z = head
        .iter()
        .filter(|q| (q.x.abs() - 0.034).abs() < 0.008 && (q.y - eye_y).abs() < 0.010)
        .map(|q| q.z)
        .fold(f32::MIN, f32::max);
    let top: Vec<&Vec3> = head.iter().filter(|q| q.y > eye_y).collect();
    let (zl, zh) = top
        .iter()
        .fold((9f32, -9f32), |a, q| (a.0.min(q.z), a.1.max(q.z)));
    let half_width = head
        .iter()
        .filter(|q| (q.y - eye_y).abs() < 0.012)
        .map(|q| q.x.abs())
        .fold(0.0, f32::max);
    let fit = Fitted {
        head_z: (zl + zh) * 0.5,
        depth: zh - zl,
        half_width,
        crown,
        face_z: if face_z > 0.0 { face_z } else { 0.092 },
        eye_y,
    };
    Some((m, skin, fit))
}

/// Builds the surfer, or `None` to keep the drawn one.
pub fn surfer(seg: &[(Vec3, Vec3); 13]) -> Option<(Mesh, Skin, Fitted)> {
    let mut p = Person::new(&recipe()?).ok()?;
    let mut o = Outfit::random(7, 0.0);
    o.hair = Hair::Short;
    p.set_outfit(o);
    dress(&p, seg)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_person_fits_the_walker() {
        let seg = super::super::body::segments();
        let (m, skin, fit) = super::surfer(&seg).expect("a person");
        assert_eq!(m.v.len() / 8, skin.len());
        let ys: Vec<f32> = m.v.chunks(8).map(|v| v[1]).collect();
        let (lo, hi) = ys
            .iter()
            .fold((9f32, -9f32), |a, y| (a.0.min(*y), a.1.max(*y)));
        eprintln!(
            "{} verts {} tris, y {lo:.3}..{hi:.3}, {fit:?}",
            ys.len(),
            m.i.len() / 3
        );
        assert!(hi > 1.65 && hi < 1.9 && lo < 0.2, "{lo} {hi}");
    }

    /// Adults stand about 7.5 heads tall (crown to chin), the surfer too.
    #[test]
    fn the_surfer_has_an_adult_head() {
        let seg = super::super::body::segments();
        let (m, _, fit) = super::surfer(&seg).expect("a person");
        let base = &foreplay_people::basis::Basis::builtin().base;
        let at = [0.0, 1.52, 0.137];
        let d2 = |p: &[f32; 3]| -> f32 { p.iter().zip(&at).map(|(a, b)| (a - b).powi(2)).sum() };
        let chin = (0..base.len())
            .min_by(|&a, &b| d2(&base[a]).total_cmp(&d2(&base[b])))
            .unwrap();
        let low = m.v.chunks(8).map(|v| v[1]).fold(f32::MAX, f32::min);
        let chin_y = m.v[chin * 8 + 1];
        let heads = (fit.crown - low) / (fit.crown - chin_y);
        eprintln!(
            "crown {:.3} chin {chin_y:.3} floor {low:.3}: {heads:.2} heads tall",
            fit.crown
        );
        assert!((7.0..8.0).contains(&heads), "{heads} heads tall");
    }
}
