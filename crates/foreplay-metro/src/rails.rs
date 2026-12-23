// SPDX-License-Identifier: MPL-2.0
//! The track, its third rail, and the trucks under a car. Rails, ties, stone, wheels and springs
//! come from `foreplay-rail`; what only an underground line has is made here.

use crate::station::{INVERT, TRACK};
use crate::works::{Coat, Finish as F, Works, coat, extrude, luck};
use bevy_math::{Affine3A, DMat3, DVec2, DVec3, Mat3, Vec2, Vec3};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_rail::alignment::Alignment;
use foreplay_rail::bogie::{Centre, WheelSpec, axlebox, brake_block, coil_spring, wheelset};
use foreplay_rail::look::{self, of};
use foreplay_rail::model::{Mesh, Model, boxed, corner_normals, plate_x, rect, rod, shift, turned};
use foreplay_rail::track::{Ballast, Detail, TrackSpec, bay, bays, rails};

/// Between the middles of a car's two trucks.
pub const TRUCK_CENTRES: f64 = 13.59;
/// Between the axles of a truck.
pub const WHEELBASE: f32 = 2.083;
/// Third rail from the middle of the track, and its top above the running rails.
pub const THIRD_RAIL: DVec2 = DVec2::new(1.378, 0.089);

/// The railway kit has z ahead and x to the left; here x is ahead.
pub(crate) fn ahead() -> DMat3 {
    DMat3::from_rotation_y(std::f64::consts::FRAC_PI_2)
}

/// A mesh from the railway or vehicle kit, smooth over bends flatter than `crease` degrees.
#[must_use]
pub fn mesh_of(m: &Mesh, crease: f32) -> PieceMesh {
    let normals = corner_normals(m, crease);
    let mut out = PieceMesh::default();
    for (t, n) in m.tris.iter().zip(&normals) {
        for k in 0..3 {
            out.indices.push(out.vertices.len() as u32);
            out.vertices.push(PieceVertex { pos: m.points[t[k] as usize].to_array(), normal: n[k].to_array(), uv: [0.0; 2], edge: 0.3 });
        }
    }
    out
}

fn coat_of(f: look::Finish) -> Coat {
    let c = Vec3::from(f.tint);
    let finish = if f == of::RAIL {
        F::Rail
    } else if f == of::SLEEPER {
        F::Creosote
    } else if f == of::BALLAST {
        F::Ballast
    } else if f == of::TYRE || f == of::STEEL {
        F::Rail
    } else if f == of::RUSTY {
        F::Rust
    } else {
        F::Grimy
    };
    Coat { finish, color: if finish == F::Ballast { c * 0.42 } else { c } }
}

/// Places every piece of a railway model.
fn lay(w: &mut Works, m: &Model, at: DVec3, turn: DMat3) {
    let ids: Vec<u32> = m.shapes.iter().map(|s| w.shape(mesh_of(&s.mesh, 38.0), coat_of(s.finish).finish)).collect();
    for p in &m.placed {
        put(w, ids[p.shape as usize], coat_of(m.shapes[p.shape as usize].finish), p.at, at, turn);
    }
}

fn put(w: &mut Works, shape: u32, c: Coat, own: Affine3A, at: DVec3, turn: DMat3) {
    let a = Mat3::from(own.matrix3).as_dmat3();
    w.put(shape, c, at + turn * Vec3::from(own.translation).as_dvec3(), turn * a);
}

/// How the line is laid: the shared subway track, its stone reaching down to our tunnel floor.
#[must_use]
pub fn spec() -> TrackSpec {
    let mut t = TrackSpec::subway();
    let top = t.sleeper_top() - 0.03;
    t.ballast = Some(Ballast { half_top: 1.42, sunk: 0.03, deep: top - INVERT as f32, slope: 1.1, stone: 0.045 });
    t
}

/// One bay's stone as five meshes of different shades, and everything else in it.
fn stones_together(m: &Model) -> (Vec<PieceMesh>, Vec<(u32, Affine3A)>) {
    let normals: Vec<PieceMesh> = m.shapes.iter().map(|s| if s.finish == of::BALLAST { mesh_of(&s.mesh, 30.0) } else { PieceMesh::default() }).collect();
    let (mut piles, mut rest) = (vec![PieceMesh::default(); 5], vec![]);
    for (i, p) in m.placed.iter().enumerate() {
        let stone = &normals[p.shape as usize];
        if stone.indices.is_empty() {
            rest.push((p.shape, p.at));
            continue;
        }
        let pile = &mut piles[(luck(i as u32, p.seed) * 4.999) as usize];
        let base = pile.vertices.len() as u32;
        pile.indices.extend(stone.indices.iter().map(|k| k + base));
        pile.vertices.extend(stone.vertices.iter().map(|q| PieceVertex {
            pos: p.at.transform_point3(q.pos.into()).to_array(),
            normal: p.at.transform_vector3(q.normal.into()).normalize_or(Vec3::Y).to_array(),
            ..*q
        }));
    }
    (piles, rest)
}

/// One track from x = `from` to `to` with its middle on z = 0; the third rail on the side `third`
/// (+1 or -1) of it.
#[must_use]
pub fn track(from: f64, to: f64, third: f64) -> Works {
    let back = -(from as f32) + 2.0;
    let line = Alignment::straight(back, to as f32 + 2.0);
    // the line starts behind x = 0
    let mut w = track_along(&line, from as f32 + back, to as f32 + back);
    third_rail(&mut w, from, to, third);
    w
}

/// Stone, ties and rails between two places on a line, without the third rail.
#[must_use]
pub fn track_along(line: &Alignment, a: f32, b: f32) -> Works {
    let mut w = Works::default();
    let t = spec();
    let turn = ahead();
    let kinds: Vec<_> = (0..7).map(|k| {
        let m = bay(&t, k, Detail::Near);
        let (piles, rest) = stones_together(&m);
        let ids: Vec<u32> = m.shapes.iter().map(|s| if s.finish == of::BALLAST { u32::MAX } else { w.shape(mesh_of(&s.mesh, 38.0), coat_of(s.finish).finish) }).collect();
        let piles: Vec<u32> = piles.into_iter().filter(|p| !p.indices.is_empty()).map(|p| w.shape(p, F::Ballast)).collect();
        (m, ids, piles, rest)
    }).collect();
    for (kind, place) in bays(&t, line, a, b, 7) {
        let (m, ids, piles, rest) = &kinds[kind as usize];
        for (s, at) in rest {
            put(&mut w, ids[*s as usize], coat_of(m.shapes[*s as usize].finish), place * *at, DVec3::ZERO, turn);
        }
        for (k, p) in piles.iter().enumerate() {
            let g = [0.060, 0.082, 0.105, 0.135, 0.175][k % 5];
            put(&mut w, *p, coat(F::Ballast, g, g * 0.93, g * 0.84), place, DVec3::ZERO, turn);
        }
    }
    lay(&mut w, &rails(&t, line, a, b), DVec3::ZERO, turn);
    w
}

/// A length of third rail with its plank, for lines that bend; its middle at x = 0.
#[must_use]
pub fn third_rail_unit(long: f64, side: f64) -> Works {
    let mut w = Works::default();
    third_rail(&mut w, -long * 0.5, long * 0.5, side);
    w
}

/// The rail that brings the current: on insulators beside the track, under a plank.
fn third_rail(w: &mut Works, from: f64, to: f64, side: f64) {
    let (z, top) = (THIRD_RAIL.x * side, THIRD_RAIL.y);
    let mut o: Vec<DVec2> = spec().rail.outline().iter().map(|p| DVec2::new(z + f64::from(p.x) * 1.15, top + f64::from(p.y) * 0.92)).collect();
    o.push(o[0]);
    let (long, gap) = (11.89, if to - from < 11.0 { 0.0 } else { 0.012 });
    let n = ((to - from) / long).ceil() as usize;
    for i in 0..n {
        let (a, b) = (from + i as f64 * long, (from + (i + 1) as f64 * long).min(to));
        let shape = w.shape(extrude(&o, 0.0, b - a - gap), F::Rail);
        w.put(shape, coat(F::Rail, 0.10, 0.052, 0.030), DVec3::new(a, 0.0, 0.0), DMat3::IDENTITY);
    }
    let pot = {
        let p: Vec<[f32; 2]> = vec![[0.0, 0.0], [0.0, 0.075], [0.03, 0.085], [0.045, 0.062], [0.065, 0.082], [0.082, 0.060], [0.105, 0.070], [0.125, 0.045], [0.125, 0.0]];
        w.shape(mesh_of(&turned(Vec3::ZERO, Vec3::Y, &p, 24), 30.0), F::Enamel)
    };
    let foot = top - 0.146 * 0.92;
    let iron = coat(F::Rust, 0.085, 0.05, 0.032);
    let sleeper = f64::from(spec().sleeper_top());
    let mut x = (from / 0.61 - 0.01).ceil() * 0.61 + 0.305;
    let mut k = 0u32;
    while x < to {
        // an insulator on every fifth tie, a bracket for the plank beside it
        w.put(pot, coat(F::Enamel, 0.26, 0.15, 0.08), DVec3::new(x, foot - 0.125, z), DMat3::IDENTITY);
        w.block(DVec3::new(x - 0.10, sleeper - 0.02, z - 0.11), DVec3::new(x + 0.10, foot - 0.12, z + 0.11), 0.006, iron);
        let out = z + 0.155 * side;
        w.block(DVec3::new(x + 0.13, sleeper - 0.03, out - 0.012), DVec3::new(x + 0.19, top + 0.125, out + 0.012), 0.003, iron);
        w.block(DVec3::new(x + 0.13, top + 0.112, (z - 0.02 * side).min(out)), DVec3::new(x + 0.19, top + 0.128, (z - 0.02 * side).max(out)), 0.003, iron);
        x += 0.61 * 5.0;
        k += 1;
    }
    // planks end to end over it
    let mut x = from;
    while x < to - 0.05 {
        let b = (x + 3.05).min(to);
        let q = luck(k, 3) as f32;
        let (z0, z1) = (z - 0.10 * side, z + 0.17 * side);
        w.block_turned(DVec3::new((x + b) * 0.5, top + 0.147, (z0 + z1) * 0.5), DVec3::new(b - x - 0.01, 0.038, (z1 - z0).abs()), 0.005, coat(F::Creosote, 0.20 + 0.10 * q, 0.15 + 0.08 * q, 0.09 + 0.05 * q), DMat3::from_rotation_x((luck(k, 4) - 0.5) * 0.03));
        x = b;
        k += 1;
    }
}

/// Both tracks of the line, from x = `from` to `to`, third rails along the middle columns.
#[must_use]
pub fn both_tracks(from: f64, to: f64) -> Works {
    let mut w = Works::default();
    w.append(&track(from, to, -1.0), DVec3::new(0.0, 0.0, TRACK), 0.0);
    w.append(&track(-to, -from, -1.0), DVec3::new(0.0, 0.0, -TRACK), std::f64::consts::PI);
    w
}

/// Truck with its motors, in the railway kit's axes; the middle at the origin, y = 0 top of rail.
#[must_use]
pub fn truck_model() -> Model {
    let mut m = Model::default();
    let p = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
    let half = WHEELBASE * 0.5;
    let wheel = WheelSpec { radius: 0.432, width: 0.140, flange: 0.027, tyre: 0.075, hub: 0.12, centre: Centre::Plate, axle: 0.076, journal: 0.23, paint: of::FRAME };
    let side = wheel.outer() + 0.125;
    for z in [-half, half] {
        m.within(shift(0.0, wheel.radius, z), |m| {
            wheelset(m, &wheel);
            m.pair("axlebox", axlebox(side), of::FRAME);
        });
        let inward = -z.signum();
        m.within(shift(0.0, wheel.radius, z), |m| m.pair("brake shoe", brake_block(wheel.radius, wheel.mid(), inward, 0.20), of::RUSTY));
        // motor and gear case hung between the wheels
        m.within(shift(0.0, wheel.radius + 0.01, z + inward * 0.44), |m| {
            m.put("motor", turned(p(-0.30, 0.0, 0.0), Vec3::X, &[[0.0, 0.0], [0.0, 0.17], [0.03, 0.225], [0.10, 0.235], [0.12, 0.222], [0.50, 0.222], [0.52, 0.235], [0.60, 0.235], [0.64, 0.18], [0.66, 0.0]], 40), of::FRAME);
        });
        m.within(shift(0.44, wheel.radius, z + inward * 0.16), |m| m.put("gear case", plate_x(&foreplay_rail::model::link(Vec2::ZERO, 0.27, Vec2::new(inward * 0.27, 0.0), 0.17, 0.30), &[], -0.05, 0.05, 0.01), of::FRAME));
    }
    // cast side frames: a deep beam arched over the axleboxes, with openings for the springs
    let o: Vec<Vec2> = [
        (-1.46, 0.50), (-1.30, 0.42), (-1.245, 0.42), (-1.215, 0.60), (-0.87, 0.60), (-0.84, 0.30), (-0.58, 0.245), (-0.30, 0.17), (0.30, 0.17), (0.58, 0.245), (0.84, 0.30), (0.87, 0.60), (1.215, 0.60), (1.245, 0.42),
        (1.30, 0.42), (1.46, 0.50), (1.46, 0.60), (1.30, 0.70), (0.80, 0.745), (0.42, 0.70), (-0.42, 0.70), (-0.80, 0.745), (-1.30, 0.70), (-1.46, 0.60),
    ].map(|(z, y)| Vec2::new(z, y)).to_vec();
    let o = foreplay_rail::model::filleted(&o, 0.035);
    let hole = rect(Vec2::new(-0.27, 0.27), Vec2::new(0.27, 0.61), 0.05);
    let small = |a: f32| rect(Vec2::new(a - 0.10, 0.40), Vec2::new(a + 0.10, 0.60), 0.05);
    m.pair("side frame", plate_x(&o, &[hole, small(-0.55), small(0.55)], side - 0.055, side + 0.055, 0.010), of::FRAME);
    m.pair("frame flange", plate_x(&o.iter().map(|q| Vec2::new(q.x * 0.995, 0.715 + (q.y - 0.715) * 0.12)).collect::<Vec<_>>(), &[], side - 0.095, side + 0.095, 0.006), of::FRAME);
    for z in [-0.14, 0.14] {
        m.within(shift(side, 0.285, z), |m| m.put("spring", coil_spring(0.31, 0.088, 0.018, 5.0), of::FRAME));
        m.within(shift(-side, 0.285, z), |m| m.put("spring", coil_spring(0.31, 0.088, 0.018, 5.0), of::FRAME));
    }
    m.put("bolster", boxed(p(-side - 0.08, 0.60, -0.20), p(side + 0.08, 0.80, 0.20), 0.02), of::FRAME);
    m.put("centre plate", turned(p(0.0, 0.80, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, 0.22], [0.10, 0.20], [0.17, 0.20], [0.17, 0.0]], 40), of::FRAME);
    for z in [-0.30, 0.30] {
        m.put("transom", boxed(p(-side, 0.42, z - 0.045), p(side, 0.60, z + 0.045), 0.01), of::FRAME);
    }
    // a timber beam between the axleboxes carries the shoe that slides on the third rail
    m.pair("shoe beam", boxed(p(side + 0.075, 0.27, -0.72), p(side + 0.155, 0.40, 0.72), 0.008), of::SLEEPER);
    let reach = THIRD_RAIL.x as f32;
    let top = THIRD_RAIL.y as f32;
    m.pair("shoe bracket", boxed(p(side + 0.15, 0.22, -0.11), p(side + 0.19, 0.42, 0.11), 0.006), of::FRAME);
    m.pair("shoe", boxed(p(reach - 0.115, top + 0.002, -0.13), p(reach + 0.065, top + 0.024, 0.13), 0.008), of::STEEL);
    for z in [-0.08, 0.08] {
        m.pair("shoe arm", rod(p(side + 0.17, 0.25, z), p(reach - 0.10, top + 0.02, z), 0.016), of::FRAME);
    }
    m.pair("shoe lead", foreplay_rail::model::pipe(&[p(side + 0.17, 0.36, 0.05), p(side + 0.24, 0.30, 0.16), p(side + 0.10, 0.55, 0.40), p(side - 0.10, 0.80, 0.42)], 0.06, 0.014), of::BLACK);
    m
}

/// Radius of a wheel.
pub const WHEEL: f64 = 0.432;

/// A truck in our axes, its middle at the origin on the rails: what does not turn, and one axle
/// with its wheels, its middle at the origin. Axles stand at half [`WHEELBASE`], [`WHEEL`] up.
#[must_use]
pub fn truck_parts() -> [Works; 2] {
    let m = truck_model();
    let mut out = [Works::default(), Works::default()];
    let half = WHEELBASE * 0.5;
    for p in &m.placed {
        let s = &m.shapes[p.shape as usize];
        let turning = matches!(s.name.as_str(), "tyre" | "wheel" | "axle");
        let mut at = p.at;
        if turning {
            if at.translation.z < 0.0 {
                continue;
            }
            at = Affine3A::from_translation(-Vec3::new(0.0, WHEEL as f32, half)) * at;
        }
        let w = &mut out[usize::from(turning)];
        let c = coat_of(s.finish);
        let shape = w.shape(mesh_of(&s.mesh, 38.0), c.finish);
        put(w, shape, c, at, DVec3::ZERO, ahead());
    }
    out.iter_mut().for_each(Works::tidy);
    out
}

/// The two trucks of a car, `rolled` metres along: wheels turn by it.
pub(crate) fn trucks(w: &mut Works, rolled: f64) {
    let [frame, axle] = truck_parts();
    let spin = DMat3::from_rotation_z(-(rolled / WHEEL) % std::f64::consts::TAU);
    let mids = [-TRUCK_CENTRES * 0.5, TRUCK_CENTRES * 0.5];
    w.set(&frame, mids.map(|x| (DVec3::new(x, 0.0, 0.0), DMat3::IDENTITY)));
    let half = f64::from(WHEELBASE) * 0.5;
    w.set(&axle, mids.iter().flat_map(|x| [-half, half].map(|a| (DVec3::new(x + a, WHEEL, 0.0), spin))));
}
