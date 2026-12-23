// SPDX-License-Identifier: MPL-2.0
//! The brick town house as it really looks: Polymour lays every brick, slate, stone and sash,
//! and each becomes a part that hangs on the house behind it and can fall by itself.
//!
//! The recipe for the outside is the Tessera example's, so both always show the same house.

use super::fitted;
use crate::assembly::Material;
use crate::frame::{self, Detail};
use crate::model::*;
use crate::parts::{BARE, Board, Frame, Owner, Part, PartKind};
use crate::townhouse::{DEPTH, FLOOR, HALF, front_of};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_polyamour::building_roof::sweep_roof;
use foreplay_tessera_scatter::ScatterPrototype;
use recipe::{House, Scene, Shared, mat};

/// The recipe of the outside, Y up, its front left corner in the origin.
#[path = "../../../foreplay-tessera-scatter/examples/townhouse/house.rs"]
#[allow(dead_code, missing_docs, missing_debug_implementations, clippy::all, clippy::pedantic)]
pub mod recipe;

/// A town house with its outside.
#[derive(Debug)]
pub struct Townhouse {
    pub frame: Frame,
    /// What [`Part::own`] counts through, for [`super::Painter::set_shapes`].
    pub shapes: Vec<ScatterPrototype>,
    /// Parts before this one are the house behind the bricks.
    pub inner: usize,
    /// Number in the recipe's list of each part from `inner` on.
    pub from: Vec<usize>,
    /// Pieces of the recipe without a part: sheets round the whole house, never seen while it
    /// stands.
    pub whole: Vec<usize>,
}

/// From the recipe's corner to the building's: walls are planned by their middles.
pub const SHIFT: Vec3 = Vec3::new(-HALF as f32, -HALF as f32, 0.0);

/// The recipe's settings for a planned town house.
#[must_use]
pub fn house_of(b: &Building) -> House {
    let f = front_of(b);
    House { x0: 0.0, modules: f.modules, bays: f.bays, door_bay: f.door, up: 0.0, tint: 0.0, seed: 7 + b.seed }
}

/// Lays the outside of a building planned as [`Usage::Townhouse`] on its frame.
///
/// # Errors
/// When a wall or roof cannot be laid.
pub fn build(b: &Building, s: &mut Scene) -> Result<Townhouse, Box<dyn std::error::Error>> {
    let h = house_of(b);
    let shared = Shared::new(s);
    recipe::build(s, &shared, &h)?;
    let mut shell = outside(s);
    let mut f = frame::pieces(b, Detail::FINE);
    let (w, d) = (h.width(), DEPTH);
    let front: std::collections::HashSet<Id> = b
        .storeys
        .iter()
        .flat_map(|s| &s.walls)
        .filter(|w| w.is_exterior() && (w.a[1].max(w.b[1]) < d - 0.5 || (w.a[1] - w.b[1]).abs() > 0.1))
        .map(|w| w.id)
        .collect();
    // the recipe brings its own bricks, windows and door; the frame's foundation is for a wooden house
    f.parts.retain(|p| {
        let c = p.center - SHIFT;
        let own = front.contains(&p.owner.wall);
        let edge = c.y.min(c.x).min(w as f32 - c.x);
        let leaf = own && p.kind == PartKind::Masonry && edge < 0.1025;
        let window = own && (matches!(p.kind, PartKind::WindowFrame | PartKind::Glass | PartKind::DoorLeaf) || p.kind == PartKind::Trim && edge < 0.1);
        !(leaf || window || p.kind == PartKind::Foundation || c.y > d as f32 + 0.05)
    });
    let mut loft = Vec::new();
    carcass(&h, &mut loft)?;
    for p in loft.iter_mut().chain(&mut shell.parts) {
        p.center += SHIFT;
    }
    f.parts.extend(loft);
    f.join(-2.3);
    f.prune();
    let inner = f.parts.len();
    f.face(&shell.parts, 0.32);
    Ok(Townhouse { frame: f, shapes: shell.shapes, inner, from: shell.from, whole: shell.whole })
}

/// Y up to Z up.
fn down(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

/// A piece of the outside: its place in the example's list, and as a part.
struct Outside {
    parts: Vec<Part>,
    /// The bricks, stones, sashes and slates as they really look.
    shapes: Vec<ScatterPrototype>,
    /// Number in the example's list of each part.
    from: Vec<usize>,
    /// Pieces that are one mesh around the whole house and only vanish.
    whole: Vec<usize>,
}

fn outside(s: &Scene) -> Outside {
    let fit: Vec<_> = s.protos.iter().map(fitted).collect();
    let mut o = Outside { parts: Vec::new(), shapes: fit.iter().map(|f| f.0.clone()).collect(), from: Vec::new(), whole: Vec::new() };
    for (k, i) in s.instances.iter().enumerate() {
        let col = |c: usize| Vec3::new(i.m[0][c], i.m[1][c], i.m[2][c]);
        let (_, mid, half) = fit[i.proto as usize];
        let scale = Vec3::new(col(0).length(), col(1).length(), col(2).length());
        let mut axes = Mat3::from_cols(down(col(0) / scale.x), down(col(1) / scale.y), down(col(2) / scale.z));
        // a mirrored piece keeps its box but not its own shape
        let mirrored = axes.determinant() < 0.0;
        if mirrored {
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
            mat::SLATE => (Material::Slate, BARE),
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
            own: if mirrored { 0 } else { i.proto + 1 },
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

/// The mansard's timbers and boards, floor of the loft, chimney flues and cellar walls.
fn carcass(h: &House, out: &mut Vec<Part>) -> Result<(), Box<dyn std::error::Error>> {
    use bevy_math::{DVec2, DVec3};
    let w = h.width();
    let mut n = 0u32;
    let mut add = |kind: PartKind, material: Material, center: Vec3, rotation: Quat, half: Vec3| {
        n += 1;
        let seed = Id::of(&[0x9a7, u64::from(n)]).0 as u32;
        out.push(Part { kind, material, center, rotation, half, board: Board { size: half * 2.0, offset: Vec3::ZERO, seed }, paint: BARE, owner: Owner { storey: 2, ..Default::default() }, ..Default::default() });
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
    let roof = sweep_roof(&[ring], &[(vec![vec![70.0; 4]], 2.5), (vec![vec![27.0; 4]], 20.0)])?;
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
                if hole(p) {
                    continue;
                }
                // sawn off at the hips
                let fits = |x: &f64| [-0.49, 0.49].iter().all(|e| crate::model::inside(&flat, [*x, s + e * ds]));
                let (a, b) = (0..=16).map(|k| u + (f64::from(k) / 16.0 - 0.5) * du * 0.998).filter(fits).fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(x), b.max(x)));
                if b - a > 0.04 {
                    add(PartKind::RoofSheet, Material::Oak, at((a + b) * 0.5, s, -0.052), turn, v((b - a) / 2.0, ds / 2.0 - 0.001, 0.011));
                }
            }
            // a rafter under every line of boards
            let u = lo[0] + (i as f64 + 0.5) * du;
            let nr = ((hi[1] - lo[1]) / 0.8).ceil();
            let dr = (hi[1] - lo[1]) / nr;
            for k in 0..nr as usize {
                let s = lo[1] + (k as f64 + 0.5) * dr;
                let p = pts[0] + along * u + slope * s;
                let fits = [(-0.04, -0.49), (0.04, -0.49), (-0.04, 0.49), (0.04, 0.49)].iter().all(|(x, e)| crate::model::inside(&flat, [u + x, s + e * dr]));
                if fits && !hole(p) {
                    add(PartKind::Rafter, Material::Timber, at(u, s, -0.121), turn, v(0.025, dr / 2.0, 0.058));
                }
            }
        }
        // purlins across the rafters, at the foot, the middle and the top
        for s in [lo[1] + 0.15, (lo[1] + hi[1]) * 0.5, hi[1] - 0.12] {
            for i in 0..(nu as usize).div_ceil(2) {
                let u = lo[0] + (i as f64 * 2.0 + 1.0) * du;
                if [-0.95, 0.95].iter().all(|e| crate::model::inside(&flat, [u + e * du, s])) && !hole(pts[0] + along * u + slope * s) {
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
