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
    clothed(s.seed, &seated_pose(), s.height)
}

/// Standing in a long coat, weight on the right leg, the left hand holding a rolled paper at the
/// waist: the stance of a standing portrait statue.
pub fn standing_pose() -> PoseSpec {
    use foreplay_people::Side::{Left, Right};
    let mut p = PoseSpec::rest();
    for s in [Left, Right] {
        p.rotate_side("humerus", s, Z, -76.0);
    }
    p.rotate_side("humerus", Left, X, -10.0);
    for b in ["ulna", "radius"] {
        p.rotate_side(b, Left, Y, -70.0);
        p.rotate_side(b, Right, Y, -12.0);
    }
    curl_hand(&mut p, Left, 0.8);
    curl_hand(&mut p, Right, 0.35);
    p.rotate_side("femur", Left, X, -6.0);
    p.rotate_side("tibia", Left, X, 9.0);
    p.rotate_side("talus", Left, X, -3.0);
    p.rotate_side("femur", Left, Z, -3.0);
    p.rotate("lumbar_1", Z, 1.5);
    p.rotate("cervical_5", X, 3.0);
    p
}

/// A standing figure `height` from sole to crown in a coat that falls to mid-shin, soles at
/// `y = 0`, facing +Z.
pub fn standing_figure(seed: u64, height: f64) -> Result<PieceMesh, String> {
    let (mut body, _) = clothed(seed, &standing_pose(), height)?;
    // the coat's skirts: a sheet hung round the hips, falling a little wider to mid-shin
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for v in &body.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let h = hi.y - lo.y;
    let (y0, y1) = (0.20 * h, 0.52 * h);
    let (na, nr) = (96usize, 40usize);
    let mut ax = DVec2::ZERO;
    let mut n = 0.0;
    for v in &body.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        if (p.y - 0.38 * h).abs() < 0.02 * h {
            ax += DVec2::new(p.x, p.z);
            n += 1.0;
        }
    }
    let ax = ax / f64::max(n, 1.0);
    let mut env = vec![vec![0.0f64; na]; nr];
    for v in &body.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        if p.y < y0 - 0.02 * h || p.y > y1 + 0.02 * h {
            continue;
        }
        let d = DVec2::new(p.x, p.z) - ax;
        // the hands and forearms are outside the coat
        if d.length() > 0.105 * h {
            continue;
        }
        let a = (d.x.atan2(d.y).rem_euclid(TAU) / TAU * na as f64) as usize % na;
        let row = (((p.y - y0) / (y1 - y0)) * (nr - 1) as f64).round().clamp(0.0, (nr - 1) as f64) as usize;
        for dr in row.saturating_sub(2)..=(row + 2).min(nr - 1) {
            for da in [na - 1, 0, 1] {
                let c = &mut env[dr][(a + da) % na];
                *c = c.max(d.length());
            }
        }
    }
    let mut r = env.clone();
    for i in (0..nr - 1).rev() {
        for a in 0..na {
            let hang = r[i + 1][a] - 0.002 * h;
            r[i][a] = (env[i][a] + 0.012 * h).max(hang).max(0.06 * h);
        }
    }
    for row in &mut r {
        for _ in 0..8 {
            let prev = row.clone();
            for i in 0..na {
                row[i] = 0.25 * prev[(i + na - 1) % na] + 0.5 * prev[i] + 0.25 * prev[(i + 1) % na];
            }
        }
    }
    let rows: Vec<Vec<DVec3>> = (0..nr)
        .map(|i| {
            let y = y0 + (y1 - y0) * i as f64 / (nr - 1) as f64;
            let t = 1.0 - i as f64 / (nr - 1) as f64;
            // the coat hangs open in front, wider towards the hem
            let gap = 0.08 + 0.30 * t;
            (0..=na)
                .map(|a| {
                    let ang = gap + (TAU - 2.0 * gap) * a as f64 / na as f64;
                    let ai = ((ang / TAU * na as f64) as usize).min(na - 1);
                    let fold = 0.006 * h * t * ((ang * 11.0 + y * 3.0).sin() + 0.5 * (ang * 17.0).sin());
                    let rad = r[i][ai] * (1.0 + 0.08 * t) + fold;
                    DVec3::new(ax.x + ang.sin() * rad, y, ax.y + ang.cos() * rad)
                })
                .collect()
        })
        .collect();
    // the lining: the same sheet a little inside, facing in
    let lining: Vec<Vec<DVec3>> = rows
        .iter()
        .map(|row| row.iter().rev().map(|p| { let c = DVec3::new(ax.x, p.y, ax.y); c + (*p - c) * 0.97 }).collect())
        .collect();
    for coat in [skin(&rows, false), skin(&lining, false)] {
        let base = body.vertices.len() as u32;
        body.vertices.extend(coat.vertices);
        body.indices.extend(coat.indices.iter().map(|i| i + base));
    }
    Ok(body)
}

/// One of our people in `pose`, clothed in smooth cloth with hair and a beard, scaled to `height`
/// from sole to crown, soles at `y = 0`. Also returns where a chair must hold a seated figure.
fn clothed(seed: u64, pose: &PoseSpec, height: f64) -> Result<(PieceMesh, [f64; 8]), String> {
    // one of our finished Genny people, with his own face; `seed` is kept for callers
    let _ = seed;
    let who = foreplay_persona::face_cast::cast_member("Dorian").ok_or("no Genny person Dorian")?;
    let mut person = foreplay_persona::face_cast::cast_person(who).map_err(|e| format!("{e:?}"))?;
    // Carved, not alive: no trace of a smile.
    person.set_face(&foreplay_people::FaceMuscles::default());
    let rest = person.rest_skin();
    let posed = person.pose(pose).map_err(|e| format!("{e:?}"))?;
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
    let k = height / (phi.y - plo.y);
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
    // eyes, teeth, lashes and brows are meshes of their own away from the skin: they keep still,
    // or pushed out with the skin they would stab through the beard and hair
    let skin_v: Vec<bool> = (0..n).map(|i| at(mesh.positions[i]).distance(at(posed[src(i)])) < 0.003 * k).collect();
    let (mut hc, mut hn) = (DVec3::ZERO, 0.0f64);
    for i in 0..n {
        if skin_v[i] && head(p3(rest[src(i)])) {
            hc += pos[i];
            hn += 1.0;
        }
    }
    let hc = hc / hn.max(1.0);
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
            // a chin beard along the jaw from ear to ear, below the lower lip, no moustache: the
            // jaw line rises from the chin to the ears
            let top = 0.889 + 0.026 * (1.0 - ss(0.55, 0.95, (r.z - lo.z) / (hi.z - lo.z)));
            let d0 = (pos[i] - hc).normalize_or_zero();
            // carved locks: shallow grooves running down the beard and back over the head
            let locks = 0.82 + 0.18 * (d0.x.atan2(d0.z) * 34.0).sin();
            let beard = 0.015 * locks * ss(0.3, 0.6, fz) * ss(0.858, 0.863, y) * (1.0 - ss(top - 0.006, top, y));
            // hair over the crown, brushed back, above the ears
            let hair = 0.012 * locks * ss(0.915, 0.93, y) * (1.0 - 0.5 * ss(0.75, 1.0, fz) * (1.0 - ss(0.955, 0.975, y)));
            // pushed out from the middle of the head, a smooth direction, so lips and ears don't fold
            let dir = (pos[i] - hc).normalize_or_zero();
            // the inside of the mouth and the eye sockets face inwards: they stay put
            if skin_v[i] && beard + hair > 0.0 && nrm[i].dot(dir) > 0.25 {
                pos[i] += dir * (beard + hair) * tall * k;
            }
        } else if !hand(r) {
            cloth[i] = true;
            // a coat over the body, trousers on the legs
            let coat = if rel(r) > 0.45 { 0.016 } else { 0.011 };
            // the sleeve ends in a cuff close round the wrist
            let cuff = 1.0 - ((r.x.abs() / tall - 0.335) / 0.03).clamp(0.0, 1.0);
            // and the trousers close round the shoes
            let shoe = ((rel(r) - 0.04) / 0.03).clamp(0.0, 1.0);
            pos[i] += nrm[i] * coat * cuff * shoe * tall * k;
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
    // the body is several meshes whose seams share places: move every copy of a place together so
    // no crack opens along a seam
    let mut seams: std::collections::HashMap<[i64; 3], Vec<usize>> = std::collections::HashMap::new();
    for i in 0..n {
        let q = p3(mesh.positions[i]) * 2.0e4;
        seams.entry([q.x.round() as i64, q.y.round() as i64, q.z.round() as i64]).or_default().push(i);
    }
    for group in seams.values().filter(|g| g.len() > 1) {
        let c = group.iter().map(|&i| pos[i]).sum::<DVec3>() / group.len() as f64;
        for &i in group {
            pos[i] = c;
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
    close_holes(&mut out);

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

/// Lids every open loop of `m` (where a hand or a shoe joins a sleeve) with a fan seen from both
/// sides, so light never shows through the joint.
fn close_holes(m: &mut PieceMesh) {
    let mut count = std::collections::HashMap::new();
    for t in m.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *count.entry((a.min(b), a.max(b))).or_insert(0u32) += 1;
        }
    }
    let mut next = std::collections::HashMap::new();
    for t in m.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if count[&(a.min(b), a.max(b))] == 1 {
                next.insert(b, a);
            }
        }
    }
    let mut seen = HashSet::new();
    let starts: Vec<u32> = { let mut v: Vec<u32> = next.keys().copied().collect(); v.sort_unstable(); v };
    for s in starts {
        if seen.contains(&s) {
            continue;
        }
        let mut ring = vec![s];
        seen.insert(s);
        let mut at = s;
        while let Some(&n) = next.get(&at) {
            if n == s || !seen.insert(n) || ring.len() > 4096 {
                break;
            }
            ring.push(n);
            at = n;
        }
        if ring.len() < 3 {
            continue;
        }
        // only a loop that closes on itself and lies nearly flat (a cuff, a shoe) gets a lid: a fan
        // over a curved opening (eyes, mouth, the edge of the face) stands out as fins
        if next.get(ring.last().unwrap()) != Some(&s) {
            continue;
        }
        let pts: Vec<DVec3> = ring.iter().map(|&i| DVec3::from(m.vertices[i as usize].pos.map(f64::from))).collect();
        let c = pts.iter().sum::<DVec3>() / pts.len() as f64;
        let mut nrm = DVec3::ZERO;
        for w in 0..pts.len() {
            nrm += (pts[w] - c).cross(pts[(w + 1) % pts.len()] - c);
        }
        let nrm = nrm.normalize_or_zero();
        let radius = pts.iter().map(|p| p.distance(c)).sum::<f64>() / pts.len() as f64;
        if pts.iter().any(|p| (*p - c).dot(nrm).abs() > 0.3 * radius) {
            continue;
        }
        let ci = m.vertices.len() as u32;
        m.vertices.push(PieceVertex { pos: c.as_vec3().to_array(), normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0], edge: 0.0 });
        for w in 0..ring.len() {
            let (a, b) = (ring[w], ring[(w + 1) % ring.len()]);
            m.indices.extend([a, b, ci, b, a, ci]);
        }
    }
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
    // thin shells: a thick one turns inside out through fingers, ears and lips and shows as slivers
    plates(&mut m, &f, s.height * 0.34, s.height * 0.006, st);
    Ok(m)
}

