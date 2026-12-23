// SPDX-License-Identifier: MPL-2.0
//! The seated statue in the Lincoln Memorial (`foreplay-polyamour::dc_lincoln_statue`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes (National Park Service, "Lincoln Memorial Building Statistics"): the statue is
//! 19 ft high and 19 ft wide, of 28 blocks of white Georgia marble, on a plinth 1 ft 7 in high and
//! a pedestal 10 ft high; floor to the top of the head 30 ft 7 in. The figure sits upright in a
//! wide chair, the forearms along its arms, the left hand closed, the right hand open; the left
//! foot is forward. The chair's front corners are bundles of rods (fasces) and a flag is thrown
//! over its back.
//!
//! The figure is our own: a `foreplay-people` man posed seated, with a smooth coat and trousers
//! grown over the body, hair and a chin beard. It is not a scan or a copy of any model of the
//! statue. It is cut into blocks about as large as the 28 of the real statue.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::lathe;
use crate::classical::skin;
use crate::nyc_liberty_figure::plates;
use bevy_math::{DVec2, DVec3};
use foreplay_people::PoseSpec;
use foreplay_people::motion::curl_hand;
use foreplay_people::{Person, PersonRecipe};
use std::collections::HashSet;
use std::f64::consts::TAU;

const FT: f64 = 0.3048;
const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeatedSpec {
    /// Top of the plinth to the top of the head.
    pub height: f64,
    /// Width of the chair over its arms.
    pub chair: f64,
    /// The plinth the chair stands on: width, height, depth.
    pub plinth: DVec3,
    /// Seed of the person the figure is grown from.
    pub seed: u64,
    pub stuff: Stuff,
}

impl Default for SeatedSpec {
    fn default() -> Self {
        Self {
            height: 19.0 * FT,
            chair: 15.5 * FT,
            plinth: DVec3::new(15.8 * FT, 19.0 * 0.0254, 16.8 * FT),
            seed: 1865,
            stuff: Stuff::Marble,
        }
    }
}

/// Seated upright, forearms along the chair's arms, left foot forward, left hand closed.
pub fn seated_pose() -> PoseSpec {
    use foreplay_people::Side::{Left, Right};
    let mut p = PoseSpec::rest();
    // (femur, tibia): the left foot forward, the right drawn back
    for (s, f, t) in [(Left, -82.0f32, 70.0f32), (Right, -86.0, 98.0)] {
        p.rotate_side("femur", s, X, f);
        p.rotate_side("tibia", s, X, t);
        p.rotate_side("talus", s, X, -(f + t));
    }
    p.rotate_side("femur", Left, Y, 8.0);
    p.rotate_side("femur", Right, Y, 4.0);
    for s in [Left, Right] {
        p.rotate_side("humerus", s, Z, -72.0);
        for b in ["ulna", "radius"] {
            p.rotate_side(b, s, Y, -78.0);
        }
    }
    curl_hand(&mut p, Left, 0.9);
    curl_hand(&mut p, Right, 0.25);
    p.rotate("cervical_5", X, 6.0);
    p
}

fn normals(m: &mut PieceMesh) {
    let mut n = vec![DVec3::ZERO; m.vertices.len()];
    let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    for t in m.indices.chunks_exact(3) {
        let f = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        for &i in t {
            n[i as usize] += f;
        }
    }
    for (v, n) in m.vertices.iter_mut().zip(n) {
        v.normal = n.normalize_or_zero().as_vec3().to_array();
    }
}

/// The figure alone, soles at `y = 0`, facing +Z. Also returns where the chair must hold it:
/// (seat height, seat back z, forearm underside, forearm half spread, hand front z, thigh half spread, thigh top, knee front z).
fn figure(s: &SeatedSpec) -> Result<(PieceMesh, [f64; 8]), String> {
    let person = Person::new(&PersonRecipe::man(s.seed, 1.93, 82.0)).map_err(|e| format!("{e:?}"))?;
    let rest = person.rest_skin();
    let posed = person.pose(&seated_pose()).map_err(|e| format!("{e:?}"))?;
    let mesh = person.mesh(&posed);
    let p3 = |v: [f32; 3]| DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in &rest {
        lo = lo.min(p3(*v));
        hi = hi.max(p3(*v));
    }
    let tall = hi.y - lo.y;
    let (mut plo, mut phi) = (DVec3::MAX, DVec3::MIN);
    for v in &posed {
        plo = plo.min(p3(*v));
        phi = phi.max(p3(*v));
    }
    let k = s.height / (phi.y - plo.y);
    let at = |v: [f32; 3]| (p3(v) - DVec3::Y * plo.y) * k;
    let rel = |r: DVec3| (r.y - lo.y) / tall;

    // what each vertex of the mesh is
    let n = mesh.positions.len();
    let src = |i: usize| mesh.source[i] as usize;
    let hand = |r: DVec3| r.x.abs() > tall * 0.37;
    let head = |r: DVec3| rel(r) > 0.86 && r.x.abs() < tall * 0.08;
    let mut pos: Vec<DVec3> = (0..n).map(|i| at(mesh.positions[i])).collect();
    let nrm: Vec<DVec3> = (0..n).map(|i| p3(mesh.normals[i])).collect();
    let mut cloth = vec![false; n];
    for i in 0..n {
        let r = p3(rest[src(i)]);
        if head(r) {
            let y = rel(r);
            let ss = |a: f64, b: f64, x: f64| {
                let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            // 0 at the back of the head, 1 at the face
            let fz = ss(0.45, 0.75, (r.z - lo.z) / (hi.z - lo.z));
            // a chin beard along the jaw, no moustache
            let beard = 0.011 * fz * ss(0.858, 0.868, y) * (1.0 - ss(0.884, 0.898, y));
            // hair over the crown, lower at the back and over the ears
            let hair = 0.011 * (fz * ss(0.935, 0.962, y) + (1.0 - fz) * ss(0.895, 0.93, y));
            pos[i] += nrm[i] * (beard + hair) * tall * k;
        } else if !hand(r) {
            cloth[i] = true;
            // a coat over the body, trousers on the legs
            let coat = if rel(r) > 0.45 { 0.016 } else { 0.011 };
            pos[i] += nrm[i] * coat * tall * k;
        }
    }
    // smooth the clothed body so cloth, not muscle, shows
    let mut nb: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    for t in mesh.indices.chunks_exact(3) {
        for e in 0..3 {
            nb[t[e] as usize].insert(t[(e + 1) % 3]);
            nb[t[e] as usize].insert(t[(e + 2) % 3]);
        }
    }
    let nb: Vec<Vec<u32>> = nb.into_iter().map(|s| { let mut v: Vec<u32> = s.into_iter().collect(); v.sort_unstable(); v }).collect();
    for _ in 0..6 {
        let prev = pos.clone();
        for i in 0..n {
            if cloth[i] && !nb[i].is_empty() {
                let c = nb[i].iter().map(|&j| prev[j as usize]).sum::<DVec3>() / nb[i].len() as f64;
                pos[i] = prev[i] * 0.45 + c * 0.55;
            }
        }
    }
    let mut out = PieceMesh::default();
    for i in 0..n {
        out.vertices.push(PieceVertex {
            pos: pos[i].as_vec3().to_array(),
            normal: mesh.normals[i],
            uv: mesh.uvs[i],
            edge: 0.0,
        });
    }
    out.indices = mesh.indices.clone();
    normals(&mut out);

    // where the chair holds him
    let mut seat = f64::MAX;
    let mut back = f64::MAX;
    let mut arm = f64::MAX;
    let mut front = f64::MIN;
    let mut fx: f64 = 0.0;
    let mut fn_: f64 = 0.0;
    let mut thigh = (0.0f64, f64::MIN, f64::MIN);
    for (i, r) in rest.iter().enumerate() {
        let (r, p) = (p3(*r), at(posed[i]));
        let y = rel(r);
        if (0.44..0.53).contains(&y) && r.x.abs() < tall * 0.12 {
            seat = seat.min(p.y);
            back = back.min(p.z);
        }
        // the forearm from elbow to wrist
        let ax = r.x.abs() / tall;
        if (0.22..0.34).contains(&ax) {
            arm = arm.min(p.y);
            fx += p.x.abs();
            fn_ += 1.0;
        }
        if hand(r) {
            front = front.max(p.z);
        }
        if (0.36..0.47).contains(&y) && r.x.abs() < tall * 0.12 {
            thigh = (thigh.0.max(p.x.abs()), thigh.1.max(p.y), thigh.2.max(p.z));
        }
    }
    Ok((out, [seat, back, arm, fx / fn_.max(1.0), front, thigh.0, thigh.1, thigh.2]))
}

/// A bundle of `rods` rods round a core, `h` high, tied with two bands.
fn fasces(m: &mut BuildingModel, at: DVec3, r: f64, h: f64, stuff: Stuff) {
    let rods = 14;
    let rr = r * 0.2;
    let rod = lathe(&[DVec2::new(0.0, 0.0), DVec2::new(rr, 0.0), DVec2::new(rr, h - rr), DVec2::new(rr * 0.6, h), DVec2::new(0.0, h)], DVec3::ZERO, 10);
    let shape = m.shape(rod, stuff);
    for i in 0..rods {
        let a = i as f64 / rods as f64 * TAU;
        m.stand(shape, at + DVec3::new(a.sin(), 0.0, a.cos()) * (r - rr), a);
    }
    m.block(at - DVec3::new(r - 2.0 * rr, 0.0, r - 2.0 * rr), at + DVec3::new(r - 2.0 * rr, h, r - 2.0 * rr), 0.01, stuff);
    let band = lathe(&[DVec2::new(0.0, 0.0), DVec2::new(r + rr * 0.3, 0.0), DVec2::new(r + rr * 0.4, r * 0.15), DVec2::new(r + rr * 0.3, r * 0.3), DVec2::new(0.0, r * 0.3)], DVec3::ZERO, 24);
    let band = m.shape(band, stuff);
    for f in [0.18, 0.78] {
        m.stand(band, at + DVec3::Y * (h * f), 0.0);
    }
}

/// The statue, chair and plinth: plinth's foot at `y = 0`, facing +Z.
pub fn seated_statue(s: &SeatedSpec) -> Result<BuildingModel, String> {
    if !(s.height > 1.0 && s.chair > s.height * 0.4 && s.plinth.x >= s.chair && s.plinth.y > 0.05) {
        return Err(format!("seated statue: sizes out of range: {s:?}"));
    }
    let mut m = BuildingModel::default();
    let st = s.stuff;
    let (fig, [seat, back, arm, fx, front, tx, ty, tz]) = figure(s)?;
    let top = s.plinth.y;
    let pd = s.plinth.z;
    // the chair is set so the plinth's middle is under the seat's middle
    let seat_front = back + (front - back) * 0.62;
    let mid = (back + seat_front) * 0.5;
    let shift = DVec3::new(0.0, top, -mid);
    m.block(DVec3::new(-s.plinth.x * 0.5, 0.0, -pd * 0.5), DVec3::new(s.plinth.x * 0.5, top, pd * 0.5), 0.02, st);

    // the arms are as wide as the chair allows, centred under the forearms
    let aw = 0.16 * s.height;
    let inner = fx - aw * 0.42;
    let cw = inner + aw;
    let back_z = back - 0.08 * s.height;
    // seat
    m.block(DVec3::new(-cw, top, back_z - mid), DVec3::new(cw, top + seat - 0.01, seat_front - mid), 0.03, st);
    let arm_front = front - mid - 0.02 * s.height;
    for side in [-1.0, 1.0] {
        let (x0, x1) = (side * inner, side * cw);
        m.block(DVec3::new(x0.min(x1), top, back_z - mid), DVec3::new(x0.max(x1), top + arm - 0.06 * s.height, arm_front), 0.04, st);
        // the rounded rest under the forearm
        m.block(DVec3::new(x0.min(x1) - 0.01 * s.height, top + arm - 0.065 * s.height, back_z - mid), DVec3::new(x0.max(x1) + 0.01 * s.height, top + arm - 0.004, arm_front + 0.02 * s.height), 0.025 * s.height, st);
        // fasces carved on the front of each arm
        let r = aw * 0.36;
        fasces(&mut m, DVec3::new(side * (inner + aw * 0.5), top, arm_front + r * 0.35), r, arm - 0.07 * s.height, st);
    }
    // the skirts of the frock coat, fallen open over the seat beside each thigh
    let coat = 0.035 * s.height;
    for side in [-1.0, 1.0] {
        let (x0, x1) = (side * (tx + 0.008 * s.height - coat), side * (tx + 0.008 * s.height));
        m.block(
            DVec3::new(x0.min(x1), top + seat - 0.005, back - mid),
            DVec3::new(x0.max(x1), top + ty - 0.02 * s.height, tz - mid - 0.10 * s.height),
            0.4 * coat,
            st,
        );
    }
    // back: a tall slab to the shoulder blades
    let bh = 0.80 * s.height;
    let bt = 0.10 * s.height;
    m.block(DVec3::new(-cw, top, back_z - mid - bt), DVec3::new(cw, top + bh, back_z - mid), 0.04, st);

    // the flag thrown over the back: over the top, down behind and out over both sides
    let mut rows = Vec::new();
    let th = 0.012 * s.height;
    let cols = 64;
    let path: Vec<(f64, f64)> = (0..=24)
        .map(|i| {
            let t = i as f64 / 24.0;
            // from just over the front lip, over the top, down the back to the seat
            if t < 0.15 {
                let u = t / 0.15;
                (bh - 0.05 * s.height * (1.0 - u), back_z - mid + 0.02 * s.height * (1.0 - u))
            } else {
                let u = (t - 0.15) / 0.85;
                (bh + 0.02 * s.height - u * (bh * 0.72), back_z - mid - bt - 0.02 * s.height - u * 0.05 * s.height)
            }
        })
        .collect();
    let fw = cw + 0.04 * s.height;
    for (i, (y, z)) in path.iter().enumerate() {
        let t = i as f64 / (path.len() - 1) as f64;
        let mut ring = Vec::with_capacity(cols * 2);
        let fold = |x: f64| 0.025 * s.height * t * ((x / fw * 7.0 + t * 2.0) * TAU * 0.5).sin();
        for c in 0..cols {
            let x = -fw + 2.0 * fw * c as f64 / (cols - 1) as f64;
            // the corners droop over the chair's sides
            let droop = (x.abs() / fw).powi(6) * 0.08 * s.height * (1.0 - t);
            ring.push(DVec3::new(x, top + y - droop + th * 0.5, *z - fold(x)));
        }
        for c in (0..cols).rev() {
            let x = -fw + 2.0 * fw * c as f64 / (cols - 1) as f64;
            let droop = (x.abs() / fw).powi(6) * 0.08 * s.height * (1.0 - t);
            ring.push(DVec3::new(x, top + y - droop - th * 0.5, *z - fold(x) + th));
        }
        rows.push(ring);
    }
    m.once(skin(&rows, true), Stuff::Marble);

    // the figure, cut into blocks like the 28 of the statue
    let mut f = fig;
    for v in &mut f.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) + shift).as_vec3().to_array();
    }
    plates(&mut m, &f, s.height * 0.34, st);
    Ok(m)
}
