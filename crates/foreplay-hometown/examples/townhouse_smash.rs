// SPDX-License-Identifier: MPL-2.0
//! Brings down the brick town house of the Tessera example, every brick a piece of its own, and
//! writes where each piece is in every frame.
//!
//! `cargo run --release -p foreplay-hometown --features render,collapse --example townhouse_smash --
//!  [--out DIR] [--seconds S] [--fps N] [--every N] [--size WxH]`
//!
//! `townhouse_film --ending smash --smash DIR` draws what this writes.

#[path = "../../foreplay-tessera-scatter/examples/townhouse/house.rs"]
mod house;

use bevy_math::{Mat3, Quat, Vec3};
use foreplay_hometown::assembly::Material;
use foreplay_hometown::frame::{self, Detail};
use foreplay_hometown::furnish;
use foreplay_hometown::ground::Ground;
use foreplay_hometown::layout::{Brief, plan, rewall};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::{BARE, Board, GROUND, Frame, Part, PartKind};
use foreplay_hometown::render::debris::Debris;
use foreplay_hometown::render::{Daylight, Eye, Painter, State, read_back};
use foreplay_hometown::wreck::{Event, Limb, Wreck};
use house::{House, Scene, Shared, mat};
use std::io::Write;
use std::path::PathBuf;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// Ground floor, storey height, and the first course under the roof, metres.
const FLOOR: f64 = 0.9;
const STOREY: f64 = 3.275;
const DEPTH: f64 = 23.0 * 0.3375 + 0.215;
/// Half a brick wall with plaster.
const HALF: f64 = 0.1138;

/// Y up to Z up.
fn down(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}
fn up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// A piece of the outside: its place in the example's list, and as a part.
struct Outside {
    parts: Vec<Part>,
    /// Number in the example's list of each part.
    from: Vec<usize>,
    /// Pieces that are one mesh around the whole house and only vanish.
    whole: Vec<usize>,
}

fn outside(s: &Scene) -> Outside {
    let bounds: Vec<(Vec3, Vec3)> = s
        .protos
        .iter()
        .map(|p| p.lods[0].vertices.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), v| (l.min(v.pos.into()), h.max(v.pos.into()))))
        .collect();
    let mut o = Outside { parts: Vec::new(), from: Vec::new(), whole: Vec::new() };
    for (k, i) in s.instances.iter().enumerate() {
        let col = |c: usize| Vec3::new(i.m[0][c], i.m[1][c], i.m[2][c]);
        let (lo, hi) = bounds[i.proto as usize];
        let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        let scale = Vec3::new(col(0).length(), col(1).length(), col(2).length());
        let mut axes = Mat3::from_cols(down(col(0) / scale.x), down(col(1) / scale.y), down(col(2) / scale.z));
        if axes.determinant() < 0.0 {
            axes.z_axis = -axes.z_axis;
        }
        let center = down(col(0) * mid.x + col(1) * mid.y + col(2) * mid.z + col(3));
        // boards and mortar panels are sheets without thickness
        let half = (half * scale).max(Vec3::splat(0.006));
        let m = s.protos[i.proto as usize].material;
        let mut dims = half.to_array();
        dims.sort_by(f32::total_cmp);
        // the block that keeps light out, the cores of the chimneys and the floor of the front area
        if matches!(m, mat::DARK | mat::MORTAR | mat::PAVING) && dims[2] > 1.4 && dims[1] > 0.6 {
            o.whole.push(k);
            continue;
        }
        let (material, paint) = match m {
            mat::BRICK | mat::RUBBED => (Material::Brick, BARE),
            mat::SLATE => (Material::Brick, [0.06, 0.068, 0.08]),
            // thin panels: they crumble when they are hit, as mortar does
            mat::MORTAR => (Material::Drywall, [0.36, 0.33, 0.28]),
            mat::STONE | mat::PAVING | mat::SETT => (Material::Concrete, [0.42, 0.38, 0.31]),
            mat::JOINERY => (Material::Timber, [0.56, 0.545, 0.50]),
            mat::DOOR => (Material::Timber, [0.006, 0.017, 0.040]),
            mat::TIMBER => (Material::Timber, BARE),
            // boards under the slates
            mat::DARK => (Material::Osb, BARE),
            mat::GLASS => (Material::Glass, BARE),
            mat::CLAY => (Material::Ceramic, [0.33, 0.18, 0.10]),
            _ => (Material::Steel, [0.03, 0.03, 0.033]),
        };
        o.from.push(k);
        o.parts.push(Part {
            kind: PartKind::Facing,
            material,
            center,
            rotation: Quat::from_mat3(&axes).normalize(),
            half,
            board: Board { size: half * 2.0, offset: Vec3::ZERO, seed: i.seed },
            paint,
            ..Default::default()
        });
    }
    o
}

/// The rooms, floors and walls behind the bricks, in the example's place.
fn inside(h: &House) -> Building {
    let w = h.width() - 2.0 * HALF;
    let d = DEPTH - 2.0 * HALF;
    let brief = Brief { width: w, depth: d, storeys: 3, storey_height: STOREY, furnished: false, seed: 4, ..Brief::new(Usage::House) };
    let mut b = plan(&brief);
    b.roofs.clear();
    // front rooms part between the last two windows
    let split = (h.bays[1] + h.bays[2]) * 0.5 - HALF;
    for (s, st) in b.storeys.iter_mut().enumerate() {
        st.elevation = FLOOR + s as f64 * STOREY;
        let front: Vec<f64> = st.rooms.iter().filter(|r| r.bounds().0[1] < 0.01).map(|r| r.bounds().1[0]).filter(|x| *x < w - 0.1).collect();
        for r in &mut st.rooms {
            if r.bounds().0[1] < 0.01 {
                for p in &mut r.outline {
                    if front.iter().any(|x| (x - p[0]).abs() < 1e-6) {
                        p[0] = split;
                    }
                }
            }
        }
    }
    for s in 0..3 {
        rewall(&mut b, s);
        for w in b.storeys[s].walls.iter_mut().filter(|w| w.is_exterior()) {
            w.assembly = WallAssembly::OldBrick;
            let along_x = (w.a[1] - w.b[1]).abs() < 1e-6;
            if !along_x {
                w.openings.clear();
            } else if w.a[1] < 0.01 {
                w.openings.clear();
                let (lo, hi) = (w.a[0].min(w.b[0]), w.a[0].max(w.b[0]));
                for (k, &bay) in h.bays.iter().enumerate() {
                    let x = bay - HALF;
                    if x < lo || x > hi {
                        continue;
                    }
                    let door = s == 0 && k == h.door_bay;
                    let (sill, width, height) = match s {
                        0 if door => (0.0, 1.25, 3.0),
                        0 => (0.75, 1.1, 2.1),
                        1 => (4.8 - FLOOR - STOREY, 1.1, 2.1),
                        _ => (8.025 - FLOOR - 2.0 * STOREY, 1.1, 1.5),
                    };
                    w.openings.push(Opening {
                        id: Id::of(&[w.id.0, k as u64]),
                        style: if door { OpeningStyle::ExteriorDoor } else { OpeningStyle::DoubleHung },
                        along: if w.a[0] < w.b[0] { x - w.a[0] } else { w.a[0] - x },
                        width,
                        sill,
                        height,
                        ..Default::default()
                    });
                }
            }
        }
        furnish::furnish_storey(&mut b, s);
    }
    b
}

/// The mansard's timbers and boards, floor of the loft, chimney flues and cellar walls.
fn carcass(h: &House, out: &mut Vec<Part>) -> Res<()> {
    use bevy_math::{DVec2, DVec3};
    let w = h.width();
    let mut n = 0u32;
    let mut add = |kind: PartKind, material: Material, center: Vec3, rotation: Quat, half: Vec3| {
        n += 1;
        let seed = Id::of(&[0x9a7, u64::from(n)]).0 as u32;
        out.push(Part { kind, material, center, rotation, half, board: Board { size: half * 2.0, offset: Vec3::ZERO, seed }, paint: BARE, ..Default::default() });
    };
    let v = |x: f64, y: f64, z: f64| Vec3::new(x as f32, y as f32, z as f32);
    let boxed = |lo: [f64; 3], hi: [f64; 3]| (v((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0), v((hi[0] - lo[0]) / 2.0, (hi[1] - lo[1]) / 2.0, (hi[2] - lo[2]) / 2.0));
    let top = 10.725;
    // cellar walls up to the ground floor
    for (lo, hi) in [([0.0, 0.05], [w, 0.33]), ([0.0, DEPTH - 0.33], [w, DEPTH - 0.02]), ([0.05, 0.33], [0.33, DEPTH - 0.33]), ([w - 0.33, 0.33], [w - 0.05, DEPTH - 0.33]), ([0.33, 3.4], [w - 0.33, 3.6]), ([0.33, 4.7], [w - 0.33, 4.9])] {
        let along = usize::from(hi[1] - lo[1] > hi[0] - lo[0]);
        let k = ((hi[along] - lo[along]) / 1.2_f64).round().max(1.0);
        for i in 0..k as usize {
            let (mut a, mut b) = (lo, hi);
            a[along] = lo[along] + (hi[along] - lo[along]) * i as f64 / k;
            b[along] = lo[along] + (hi[along] - lo[along]) * (i + 1) as f64 / k;
            let (c, half) = boxed([a[0], a[1], -2.4], [b[0], b[1], FLOOR - 0.27]);
            add(PartKind::Foundation, Material::Concrete, c, Quat::IDENTITY, half);
        }
    }
    // joists of the loft reach out under the eaves; boards on them
    let joists = (w / 0.45).round();
    for i in 0..=joists as usize {
        let x = 0.03 + (w - 0.06) * i as f64 / joists;
        for k in 0..6 {
            let (a, z) = (-0.28, DEPTH + 0.28);
            let (p, q) = (a + (z - a) * f64::from(k) / 6.0, a + (z - a) * f64::from(k + 1) / 6.0);
            let (c, half) = boxed([x - 0.025, p, top - 0.02], [x + 0.025, q, top + 0.18]);
            add(PartKind::Joist, Material::Timber, c, Quat::IDENTITY, half);
        }
    }
    for i in 0..(w / 0.9).ceil() as usize {
        for k in 0..(DEPTH / 0.6).ceil() as usize {
            let lo = [i as f64 * 0.9, k as f64 * 0.6 + 0.02, top + 0.18];
            let (c, half) = boxed(lo, [(lo[0] + 0.9).min(w), (lo[1] + 0.598).min(DEPTH), top + 0.202]);
            add(PartKind::Deck, Material::Oak, c, Quat::IDENTITY, half);
        }
    }
    // the two slopes on every side
    let e = 0.33;
    let ring = vec![DVec2::new(-e, -e), DVec2::new(w + e, -e), DVec2::new(w + e, DEPTH + e), DVec2::new(-e, DEPTH + e)];
    let roof = foreplay_polyamour::building_roof::sweep_roof(&[ring], &[(vec![vec![70.0; 4]], 2.5), (vec![vec![27.0; 4]], 20.0)])?;
    for f in 0..roof.faces.len() {
        let normal = roof.normal(f);
        if normal.z < 0.05 {
            continue;
        }
        let pts: Vec<DVec3> = roof.faces[f].ring.iter().map(|&i| roof.points[i as usize]).collect();
        let along = DVec3::Z.cross(normal).normalize();
        let slope = normal.cross(along);
        let flat: Vec<P2> = pts.iter().map(|p| { let d = *p - pts[0]; [d.dot(along), d.dot(slope)] }).collect();
        let (lo, hi) = bounds(&flat);
        let turn = Quat::from_mat3(&Mat3::from_cols(along.as_vec3(), slope.as_vec3(), normal.as_vec3())).normalize();
        let at = |u: f64, s: f64, d: f64| (pts[0] + along * u + slope * s + normal * d + DVec3::Z * top).as_vec3();
        let steep = roof.faces[f].slope_deg > 60.0;
        let front = steep && normal.y < -0.5;
        let hole = |p: DVec3| front && p.z > 0.38 && p.z < 1.95 && h.bays.iter().any(|b| (p.x - b).abs() < 0.50);
        let (nu, ns) = (((hi[0] - lo[0]) / 0.45).ceil(), ((hi[1] - lo[1]) / 0.40).ceil());
        let (du, ds) = ((hi[0] - lo[0]) / nu, (hi[1] - lo[1]) / ns);
        for i in 0..nu as usize {
            for k in 0..ns as usize {
                let (u, s) = (lo[0] + (i as f64 + 0.5) * du, lo[1] + (k as f64 + 0.5) * ds);
                let p = pts[0] + along * u + slope * s;
                if inside_of(&flat, [u, s]) && !hole(p) {
                    add(PartKind::RoofSheet, Material::Oak, at(u, s, -0.052), turn, v(du / 2.0, ds / 2.0 - 0.001, 0.011));
                }
            }
            // a rafter under every line of boards
            let u = lo[0] + (i as f64 + 0.5) * du;
            let nr = ((hi[1] - lo[1]) / 0.8).ceil();
            let dr = (hi[1] - lo[1]) / nr;
            for k in 0..nr as usize {
                let s = lo[1] + (k as f64 + 0.5) * dr;
                let p = pts[0] + along * u + slope * s;
                if inside_of(&flat, [u, s]) && !hole(p) {
                    add(PartKind::Rafter, Material::Timber, at(u, s, -0.121), turn, v(0.025, dr / 2.0, 0.058));
                }
            }
        }
        // purlins across the rafters, at the foot, the middle and the top
        for s in [lo[1] + 0.15, (lo[1] + hi[1]) * 0.5, hi[1] - 0.12] {
            for i in 0..(nu as usize).div_ceil(2) {
                let u = lo[0] + (i as f64 * 2.0 + 1.0) * du;
                if inside_of(&flat, [u, s]) && !hole(pts[0] + along * u + slope * s) {
                    add(PartKind::Beam, Material::Timber, at(u, s, -0.229), turn, v(du, 0.05, 0.05));
                }
            }
        }
    }
    // a frame of posts and rails behind each dormer, standing on the loft floor
    for &u in &h.bays {
        for e in [-0.50, 0.50] {
            for (lo, hi) in [([-0.12, 0.2], [-0.03, 0.9]), ([-0.12, 0.9], [-0.03, 1.72]), ([-0.03, 1.62], [0.45, 1.72])] {
                let (c, half) = boxed([u + e - 0.03, lo[0], top + lo[1]], [u + e + 0.03, hi[0], top + hi[1]]);
                add(PartKind::Stud, Material::Timber, c, Quat::IDENTITY, half);
            }
        }
        for y in [-0.12, 0.40] {
            let (c, half) = boxed([u - 0.53, y, top + 1.72], [u + 0.53, y + 0.09, top + 1.80]);
            add(PartKind::Beam, Material::Timber, c, Quat::IDENTITY, half);
        }
        let (c, half) = boxed([u - 0.60, -0.12, top + 1.80], [u + 0.60, 0.72, top + 1.82]);
        add(PartKind::RoofSheet, Material::Oak, c, Quat::IDENTITY, half);
    }
    // flues inside the chimneys, down to the loft floor
    for (x, y) in [(0.42, 2.1), (w - 0.42 - 0.89, 3.1)] {
        let (cw, cd) = (0.89, 4.0 * 0.3375 + 0.215);
        let z1 = top + 1.3 + 46.0 * 0.075 + 0.28;
        let k = 12;
        for i in 0..k {
            let (a, b) = (top + 0.2 + (z1 - top - 0.2) * f64::from(i) / f64::from(k), top + 0.2 + (z1 - top - 0.2) * f64::from(i + 1) / f64::from(k));
            let (x0, x1, y0, y1, t) = (x + 0.11, x + cw - 0.11, y + 0.11, y + cd - 0.11, 0.1);
            for (lo, hi) in [([x0, y0], [x1, y0 + t]), ([x0, y1 - t], [x1, y1]), ([x0, y0 + t], [x0 + t, y1 - t]), ([x1 - t, y0 + t], [x1, y1 - t])] {
                let (c, half) = boxed([lo[0], lo[1], a], [hi[0], hi[1], b]);
                add(PartKind::Masonry, Material::Brick, c, Quat::IDENTITY, half);
            }
        }
    }
    Ok(())
}

fn inside_of(p: &[P2], q: P2) -> bool {
    foreplay_hometown::model::inside(p, q)
}

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The street of the film: pavement, kerbs, a cambered road, and the pits that the houses and
/// their front areas stand in. Same shape as `townhouse_film/stage.rs`.
fn street(x: f32, y: f32) -> f32 {
    let z = -y;
    let off = (x - 3.65).abs();
    let lie = -0.026 * (x - 3.65) + ease(10.0, 22.0, off) * 0.35 * (x * 0.21 + 0.8).sin();
    let plot = |a: f32, b: f32| x > a - 0.16 && x < b + 0.16 && z > -8.3 && z < 1.63;
    if plot(0.0, 7.3025) || plot(-7.34, -1.05) || plot(8.3525, 14.6425) {
        return lie * f32::from(!plot(0.0, 7.3025)) - 2.43;
    }
    if (4.49..10.55).contains(&z) {
        return lie - 0.14 + 0.05 * (1.0 - ((z - 7.5) / 3.1).powi(2));
    }
    lie + ease(10.7, 16.0, z) * 0.45 + (-9.0 - z).max(0.0) * 0.055
}

const TURN: f32 = 1.85;
/// It is drawn back first: the share of a turn before the first swing.
const LEAD: f32 = 0.12;
/// When the last swing goes through the front, and how fast what is left gives way upwards from there.
const LAST: f32 = (2.0 + 0.33 + LEAD) * TURN;
const GIVE: f32 = 28.0;

/// Where the ball hangs, and where it is at `t`: three swings from the street. It moves along the
/// front only while it is outside.
fn ball(t: f32) -> (Vec3, Vec3) {
    let hits = [Vec3::new(2.2, 0.0, 6.6), Vec3::new(5.4, 0.0, 8.8), Vec3::new(3.4, 0.0, 3.0)];
    // comes out of the street, is through the front wall at a third of a turn
    let turns = t / TURN - LEAD;
    let k = (turns as usize).min(hits.len() - 1);
    let phase = turns - k as f32;
    // afterwards the crane lifts it out of the way
    let next = *hits.get(k + 1).unwrap_or(&Vec3::new(3.4, 0.0, 15.0));
    let along = ((phase - 0.72) / 0.28).clamp(0.0, 1.0);
    let aim = hits[k].lerp(next, along * along * (3.0 - 2.0 * along));
    // and it swings out
    let y = -2.6 - 6.6 * (std::f32::consts::TAU * phase).cos() * (-0.6 * (phase - 0.8).max(0.0)).exp();
    let hook = Vec3::new(aim.x, -2.6, 26.0);
    let len = hook.z - aim.z;
    let z = hook.z - (len * len - (y - hook.y).powi(2)).sqrt();
    (hook, Vec3::new(aim.x, y, z))
}

fn main() -> Res<()> {
    let (mut out, mut seconds, mut fps, mut every, mut size) = (PathBuf::from("townhouse_smash"), 6.0f32, 24u32, 0usize, (1280u32, 960u32));
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        match k.as_str() {
            "--out" => out = v.into(),
            "--seconds" => seconds = v.parse()?,
            "--fps" => fps = v.parse()?,
            "--every" => every = v.parse()?,
            "--size" => {
                let (w, h) = v.split_once('x').ok_or("WxH")?;
                size = (w.parse()?, h.parse()?);
            }
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    std::fs::create_dir_all(&out)?;
    let mut s = Scene::default();
    let shared = Shared::new(&mut s);
    let h = House { x0: 0.0, modules: 21, bays: vec![1.32, 3.65, 5.98], door_bay: 1, up: 0.0, tint: 0.0, seed: 11 };
    house::build(&mut s, &shared, &h)?;
    let shell = outside(&s);

    let b = inside(&h);
    for p in b.problems() {
        println!("plan: {p}");
    }
    let mut f: Frame = frame::pieces(&b, Detail::FINE);
    let front: Vec<Id> = b.storeys.iter().flat_map(|s| &s.walls).filter(|w| w.is_exterior() && w.a[1].max(w.b[1]) < DEPTH - 0.5 || w.is_exterior() && (w.a[1] - w.b[1]).abs() > 0.1).map(|w| w.id).collect();
    let shift = Vec3::new(HALF as f32, HALF as f32, 0.0);
    for p in &mut f.parts {
        p.center += shift;
    }
    // the kit brings its own bricks, windows and door; hometown's foundation was for a wooden house
    let (w, d) = (h.width() as f32, DEPTH as f32);
    f.parts.retain(|p| {
        let own = front.contains(&p.owner.wall);
        let edge = p.center.y.min(p.center.x).min(w - p.center.x);
        let leaf = own && p.kind == PartKind::Masonry && edge < 0.1025;
        let window = own && matches!(p.kind, PartKind::WindowFrame | PartKind::Glass | PartKind::DoorLeaf) || own && p.kind == PartKind::Trim && edge < 0.1;
        !(leaf || window || p.kind == PartKind::Foundation || p.center.y > d + 0.05)
    });
    carcass(&h, &mut f.parts)?;
    f.join(-2.3);
    f.prune();
    let inner = f.parts.len();
    f.face(&shell.parts, 0.32);
    // what stands further out, such as the dormers' windows, hangs on the nearest timber or wall
    let (parts, joints) = (&f.parts, &mut f.joints);
    for j in joints.iter_mut().filter(|j| j.b == GROUND && j.a as usize >= inner && j.at.z > 0.4) {
        let c = parts[j.a as usize].center;
        let near = (0..inner).filter(|&i| parts[i].kind.is_structure() || matches!(parts[i].kind, PartKind::Masonry | PartKind::RoofSheet)).map(|i| {
            let q = &parts[i];
            let at = q.center + q.rotation * (q.rotation.inverse() * (c - q.center)).clamp(-q.half, q.half);
            (i, at, at.distance(c))
        });
        if let Some((i, at, _)) = near.min_by(|a, b| a.2.total_cmp(&b.2)) {
            (j.b, j.at, j.normal) = (i as u32, at, (at - c).normalize_or(Vec3::NEG_Z));
        }
    }
    let adrift = f.joints.iter().filter(|j| j.b == GROUND && j.a as usize >= inner && j.at.z > 0.4).count();
    println!("{adrift} pieces hang on nothing");
    for &i in &shell.whole {
        println!("left whole: {:?}", s.marks[s.marks.partition_point(|m| m.0 <= i) - 1].1);
    }
    println!("{} parts inside, {} pieces outside, {} left whole, {} joints, {:.0} t", inner, shell.parts.len(), shell.whole.len(), f.joints.len(), f.mass() / 1000.0);

    let ground = Ground { shape: Some(street), ..Ground::around(&b) };
    let mut wreck = Wreck::new(f, ground, 1.0 / 120.0);
    // the neighbours
    for (a, b) in [(-7.34, -1.05), (8.3525, 14.6425)] {
        wreck.add_block(Vec3::new((a + b) * 0.5, 4.0, 5.5), Vec3::new((b - a) * 0.5, 4.0, 8.0));
    }
    println!("{} joints made stronger to stand", wreck.reinforced);
    let rest = wreck.parts.clone();
    let r = 0.75f32;
    let (_, at) = ball(0.0);
    wreck.add_limb(Limb { a: at, b: at + Vec3::Z * 0.02, radius: r });

    // the dust flies on the graphics card; the pictures to check with show every piece as its box
    let mut eyes = None;
    {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: Painter::limits(rest.len()).using_resolution(adapter.limits()), ..Default::default() }))?;
        let mut painter = Painter::new(&dev)?;
        painter.set(&dev, &queue, &b, &wreck.parts, |_| State::default())?;
        let debris = Debris::new(&dev, &queue, &ground)?;
        eyes = Some((dev, queue, painter, debris));
    }
    let row = |m: [Vec3; 4]| -> [f32; 12] { [m[0].x, m[1].x, m[2].x, m[3].x, m[0].y, m[1].y, m[2].y, m[3].y, m[0].z, m[1].z, m[2].z, m[3].z] };
    let mut pieces = std::io::BufWriter::new(std::fs::File::create(out.join("pieces.bin"))?);
    let mut boxes = std::io::BufWriter::new(std::fs::File::create(out.join("inside.bin"))?);
    let mut dust = std::io::BufWriter::new(std::fs::File::create(out.join("dust.bin"))?);
    let mut heard = std::io::BufWriter::new(std::fs::File::create(out.join("events.bin"))?);
    let mut part_of = vec![None; s.instances.len()];
    for (k, &i) in shell.from.iter().enumerate() {
        part_of[i] = Some(inner + k);
    }
    let mut strikes = Vec::new();
    let frames = (seconds * fps as f32) as usize;
    let mut done = 0u32;
    let clock = std::time::Instant::now();
    for n in 0..frames {
        let until = (n as f32 * 120.0 / fps as f32).round() as u32;
        while done < until {
            let (_, at) = ball((done + 1) as f32 / 120.0);
            wreck.move_limb(0, at, at + Vec3::Z * 0.02);
            // nothing comes to rest for good on a house that is coming down
            if done % 30 == 0 {
                wreck.stir(Vec3::new(-20.0, -20.0, 0.8), Vec3::new(30.0, 20.0, 40.0));
            }
            // the last blow takes the legs from under it: walls that stand on nothing give way storey by storey
            let top = 0.8 + (done as f32 / 120.0 - LAST - 0.10) * GIVE;
            if top > 0.8 && top < 20.0 && done % 6 == 0 {
                for i in 0..inner as u32 {
                    let z = rest[i as usize].center.z;
                    if z > 0.6 && z < top && wreck.stands(i) {
                        wreck.weaken(i, 0.02);
                    }
                }
            }
            wreck.step(Vec3::ZERO);
            done += 1;
            for e in &wreck.events {
                let (kind, at, v, much, material) = match *e {
                    Event::Crack { at, material, area } => (0.0, at, Vec3::ZERO, area, material),
                    Event::Shatter { part, velocity } => (1.0, wreck.parts[part as usize].center, velocity, wreck.parts[part as usize].volume(), Material::Glass),
                    Event::Crumble { part, velocity } => (2.0, wreck.parts[part as usize].center, velocity, wreck.parts[part as usize].volume(), wreck.parts[part as usize].material),
                    Event::Ash { .. } => continue,
                    Event::Impact { at, material, force } => (3.0, at, Vec3::ZERO, force, material),
                };
                let sort = match material {
                    Material::Brick => 1.0,
                    Material::Drywall | Material::CeilingTile | Material::Concrete => 2.0,
                    Material::Timber | Material::Oak | Material::Osb | Material::Laminate => 3.0,
                    Material::Glass => 4.0,
                    _ => 0.0,
                };
                let (at, v) = (up(at), up(v));
                heard.write_all(bytemuck::cast_slice(&[done as f32 / 120.0, kind, at.x, at.y, at.z, v.x, v.y, v.z, much, sort]))?;
            }
            if let Some((dev, queue, _, debris)) = &mut eyes {
                debris.hear(&wreck.events, &wreck.parts);
                debris.step(dev, queue, 1.0 / 120.0);
            }
        }
        let moved = |i: usize, col: [Vec3; 4]| -> [f32; 12] {
            if wreck.gone[i] {
                return [0.0; 12];
            }
            let q = wreck.parts[i].rotation * rest[i].rotation.inverse();
            let t = wreck.parts[i].center - q * rest[i].center;
            row([up(q * col[0]), up(q * col[1]), up(q * col[2]), up(q * col[3] + t)])
        };
        for (k, i) in s.instances.iter().enumerate() {
            let col = [0, 1, 2, 3].map(|c| down(Vec3::new(i.m[0][c], i.m[1][c], i.m[2][c])));
            let m = part_of[k].map_or_else(|| row(col.map(up)), |p| moved(p, col));
            pieces.write_all(bytemuck::cast_slice(&m))?;
        }
        for (i, p) in rest[..inner].iter().enumerate() {
            let a = Mat3::from_quat(p.rotation);
            let m = moved(i, [a.x_axis * p.half.x * 2.0, a.y_axis * p.half.y * 2.0, a.z_axis * p.half.z * 2.0, p.center]);
            boxes.write_all(bytemuck::cast_slice(&m))?;
        }
        if let Some((dev, queue, _, debris)) = &eyes {
            let puffs = debris.dust(dev, queue);
            dust.write_all(&(puffs.len() as u32).to_le_bytes())?;
            for p in puffs {
                let (at, [r, g, b]) = (up(p.at), p.colour);
                dust.write_all(&p.id.to_le_bytes())?;
                dust.write_all(bytemuck::cast_slice(&[at.x, at.y, at.z, p.radius, p.density, r, g, b]))?;
            }
        }
        let (hook, at) = ball(done as f32 / 120.0);
        strikes.push([up(hook).to_array(), up(at).to_array()]);
        if n % 12 == 0 {
            println!("frame {n}: {:?}, {:.0} s", wreck.tally, clock.elapsed().as_secs_f32());
        }
        if let Some((dev, queue, painter, debris)) = &mut eyes
            && every > 0
            && n % every == 0
        {
            let changed = wreck.take_changed();
            painter.update(queue, &wreck.parts, changed, |i| State { hidden: wreck.gone[i], broken: wreck.broken[i], wear: if i < inner { wreck.wear(i) } else { 0.4 * wreck.wear(i) }, ..Default::default() })?;
            let eye = Eye { at: Vec3::new(-2.5, -19.0, 5.0), target: Vec3::new(3.7, 0.0, 6.6), fov: 50.0 };
            let t = painter.draw(dev, queue, size, 1, &eye, &Daylight::default(), &mut |enc, lit| debris.draw(dev, queue, enc, lit)).clone();
            let px = read_back(dev, queue, &t);
            let img = image::RgbaImage::from_raw(size.0, size.1, px).ok_or("size")?;
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(out.join(format!("check-{n:03}.png")))?;
        }
    }
    let list: Vec<_> = rest[..inner]
        .iter()
        .map(|p| serde_json::json!({ "size": (p.half * 2.0).to_array(), "material": format!("{:?}", p.material), "kind": format!("{:?}", p.kind), "paint": if p.paint[0] < 0.0 { None } else { Some(p.paint) } }))
        .collect();
    let note = serde_json::json!({
        "frames": frames, "fps": fps, "pieces": s.instances.len(), "inside": inner,
        "layout": "for each frame, for each piece: 12 little-endian f32, rows of a 3x4 matrix, metres, Y up; all zero = shattered",
        "dust": "dust.bin, for each frame: u32 count, then per puff u32 id and 8 f32: centre x y z (Y up), radius, density 0 to 1, linear r g b",
        "events": "events.bin, 10 f32 each: second, kind (0 joint gone, 1 pane shattered, 2 crushed, 3 blow), place, speed, how much (m2, m3, m3, N), stuff (1 brick, 2 plaster and stone, 3 wood, 4 glass)",
        "inside_box": "matrices of inside.bin place a cube from -0.5 to 0.5",
        "whole": shell.whole, "ball_radius": r, "hook_and_ball": strikes, "inside_parts": list,
    });
    std::fs::write(out.join("smash.json"), serde_json::to_vec(&note)?)?;
    println!("{frames} frames in {:.0} s", clock.elapsed().as_secs_f32());
    Ok(())
}
