//! World pickups: where the quest items lie on the island and their small
//! procedural meshes (island materials), drawn as `DynDraw`s with a gentle
//! bob and spin so they read from a distance.

use super::content::Cond;
use super::npc::Places;
use crate::layout::Layout;
use crate::mesh::{mat, Mesh, Paint};
use crate::play::hero::look::lin;
use crate::play::hero::props;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

#[derive(Clone, Debug)]
pub struct Pickup {
    pub item: &'static str,
    pub pos: Vec3,
    pub yaw: f32,
    /// Shown (and collectable) only while this holds.
    pub when: Option<Cond>,
    /// Lies on the seabed: collected within a larger 3D radius while diving.
    pub underwater: bool,
    /// Bobs and spins (small items) or rests (boards, cans, poles).
    pub hover: bool,
    pub taken: bool,
}

fn pk(item: &'static str, pos: Vec3, when: Option<Cond>, hover: bool) -> Pickup {
    Pickup { item, pos, yaw: pos.x * 0.37 + pos.z * 0.11, when, underwater: false, hover, taken: false }
}

/// Place every pickup on the island.
pub fn place(lay: &Layout, places: &Places, deck: impl Fn(Vec2) -> Option<f32>) -> Vec<Pickup> {
    let ground = |p: Vec2| -> Vec3 {
        let g = lay.h(p.x, p.y);
        let y = deck(p).map_or(g, |d| d.max(g));
        Vec3::new(p.x, y, p.y)
    };
    let mut out = Vec::new();
    // sea glass along the surf beach tideline: step landward until dry
    let (beach, sea) = places.beach();
    let side = Vec2::new(-sea.y, sea.x);
    for (k, off) in [-18.0f32, -7.0, 6.0, 17.0].into_iter().enumerate() {
        let mut p = beach + side * off + sea * 5.0;
        for _ in 0..60 {
            if lay.h(p.x, p.y) > 0.2 {
                break;
            }
            p -= sea * 0.5;
        }
        p -= sea * (0.5 + k as f32 * 0.4);
        out.push(pk("sea_glass", ground(p) + Vec3::Y * 0.05, None, true));
    }
    // copper wire spools by the net sheds (landward side of the boardwalk)
    let bay = places.bay();
    for t in [0.22f32, 0.47, 0.71] {
        let b = places.boardwalk_at(t);
        let p = b + (b - bay).normalize_or(Vec2::Y) * 1.6;
        out.push(pk("copper_wire", ground(p), None, false));
    }
    // fuel can at the sea end of the longest pier
    if let Some(&(a, b)) = lay.harbor.piers.iter().max_by(|x, y| (x.1 - x.0).length().total_cmp(&(y.1 - y.0).length())) {
        let p = a.lerp(b, 0.93);
        out.push(pk("fuel_can", Vec3::new(p.x, p.y.max(lay.h(p.x, p.z)) + 0.02, p.z), Some(Cond::Active("engine_trouble")), false));
    }
    // scrap steel in front of the old bunker
    let fwd = Vec2::new(lay.bunker_yaw.sin(), lay.bunker_yaw.cos());
    let bside = Vec2::new(-fwd.y, fwd.x);
    let door = Vec2::new(lay.bunker_door.x, lay.bunker_door.z);
    for (f, s) in [(5.0f32, -3.0f32), (8.0, 2.5), (11.0, -0.5)] {
        out.push(pk("scrap_steel", ground(door + fwd * f + bside * s), Some(Cond::Active("roll_cage")), false));
    }
    // Kyra's wind ribbons on the ridge around the lookout
    let look = Vec2::new(lay.lookout.x, lay.lookout.z);
    let out_dir = (look - places.plaza()).normalize_or(Vec2::Y);
    let base_a = out_dir.y.atan2(out_dir.x);
    for (k, (da, r)) in [(1.9f32, 34.0f32), (-2.0, 42.0), (2.9, 55.0)].into_iter().enumerate() {
        let mut p = look + Vec2::from_angle(base_a + da) * r;
        // walk uphill a little so each ribbon sits on a crest
        for _ in 0..10 {
            let e = 1.5;
            let gx = lay.h(p.x + e, p.y) - lay.h(p.x - e, p.y);
            let gz = lay.h(p.x, p.y + e) - lay.h(p.x, p.y - e);
            let g = Vec2::new(gx, gz);
            if g.length() < 0.05 {
                break;
            }
            p += g.normalize() * 1.0;
        }
        let _ = k;
        out.push(pk("wind_ribbon", ground(p), Some(Cond::Active("first_flight")), false));
    }
    // dive watch and the heirloom board on the seabed beside the tunnel spur
    let mut bed: Vec<Vec3> = Vec::new();
    for w in lay.tunnel.spur.windows(2) {
        let p = Vec2::new(w[0].x, w[0].z);
        let dir = Vec2::new(w[1].x - w[0].x, w[1].z - w[0].z).normalize_or(Vec2::X);
        let q = p + Vec2::new(-dir.y, dir.x) * (lay.tunnel.radius + 2.5);
        let h = lay.h(q.x, q.y);
        if (-14.0..-2.5).contains(&h) {
            bed.push(Vec3::new(q.x, h, q.y));
        }
    }
    if bed.is_empty() {
        let c = lay.tunnel.center;
        let to_island = (places.plaza() - c).normalize_or(Vec2::X);
        let a = to_island.y.atan2(to_island.x);
        for da in [0.0f32, 0.25] {
            let q = lay.tunnel.point(a + da);
            let q2 = Vec2::new(q.x, q.z) + to_island * (lay.tunnel.radius + 3.0);
            bed.push(Vec3::new(q2.x, lay.h(q2.x, q2.y), q2.y));
        }
    }
    let watch_at = bed[bed.len() / 3];
    let board_at = bed[(bed.len() * 2 / 3).min(bed.len() - 1)];
    let mut w = pk("dive_watch", watch_at + Vec3::Y * 0.25, Some(Cond::Active("lost_watch")), true);
    w.underwater = true;
    out.push(w);
    let mut b = pk("old_longboard", board_at + Vec3::Y * 0.12, Some(Cond::Active("heirloom")), false);
    b.underwater = true;
    out.push(b);
    out
}

fn blob(m: &mut Mesh, c: Vec3, r: Vec3, paint: &Paint, seg: u32) {
    let base = m.vertices.len() as u32;
    let rings = seg / 2;
    for i in 0..=rings {
        let v = i as f32 / rings as f32 * std::f32::consts::PI;
        for j in 0..=seg {
            let u = j as f32 / seg as f32 * TAU;
            let n = Vec3::new(v.sin() * u.cos(), v.cos(), v.sin() * u.sin());
            // faceted pebble: a little low-frequency wobble
            let wob = 1.0 + 0.08 * (3.0 * u + 2.0 * v).sin();
            let p = c + n * r * wob;
            m.vertex(p, (n / r).normalize(), Vec2::new(u, v), paint);
        }
    }
    let w = seg + 1;
    for i in 0..rings {
        for j in 0..seg {
            let a = base + i * w + j;
            m.tri(a, a + 1, a + w);
            m.tri(a + 1, a + w + 1, a + w);
        }
    }
}

/// Mesh for an item lying in the world (origin at its resting point).
pub fn mesh_for(item: &str) -> Mesh {
    let mut m = Mesh::new();
    let at = |p: Vec3| Mat4::from_translation(p);
    match item {
        "sea_glass" => {
            let pal = [0x3fae8c, 0x5fb8c8, 0x2e7f5a];
            for (k, (o, s)) in [(Vec3::new(0.0, 0.025, 0.0), 0.034f32), (Vec3::new(0.05, 0.018, 0.03), 0.024), (Vec3::new(-0.04, 0.016, 0.035), 0.02)].into_iter().enumerate() {
                let p = Paint::new(mat::GLOSS_PAINT, lin(pal[k]).to_array());
                blob(&mut m, o, Vec3::new(s * 1.2, s * 0.55, s), &p, 10);
            }
        }
        "copper_wire" => {
            let wood = Paint::new(mat::WOOD_PLANK, lin(0x8a6a44).to_array());
            let cu = Paint::new(mat::COPPER, lin(0xd07a45).to_array());
            let r = Mat4::from_rotation_translation(Quat::from_rotation_z(FRAC_PI_2), Vec3::new(0.14, 0.17, 0.0));
            m.cylinder(r, 0.17, 0.17, 0.03, 20, true, &wood);
            m.cylinder(r * at(Vec3::new(0.0, 0.25, 0.0)), 0.17, 0.17, 0.03, 20, true, &wood);
            m.cylinder(r * at(Vec3::new(0.0, 0.03, 0.0)), 0.12, 0.12, 0.22, 20, false, &cu);
            // loose coil end
            let rr = Mat4::from_rotation_translation(Quat::from_rotation_x(FRAC_PI_2) * Quat::from_rotation_z(0.4), Vec3::new(0.02, 0.012, 0.1));
            m.cylinder(rr, 0.006, 0.006, 0.35, 6, false, &cu);
        }
        "spark_plug" => {
            let cer = Paint::new(mat::GLOSS_PAINT, [0.85, 0.85, 0.82]);
            let met = Paint::new(mat::METAL, [0.6, 0.6, 0.62]);
            m.cylinder(at(Vec3::ZERO), 0.009, 0.009, 0.03, 10, true, &met);
            m.cylinder(at(Vec3::Y * 0.03), 0.012, 0.012, 0.012, 6, true, &met);
            m.cylinder(at(Vec3::Y * 0.042), 0.008, 0.006, 0.04, 10, true, &cer);
        }
        "fuel_can" => {
            let red = Paint::new(mat::GLOSS_PAINT, lin(0xb3261e).to_array());
            let blk = Paint::new(mat::METAL, lin(0x222222).to_array());
            m.cuboid(at(Vec3::new(0.0, 0.17, 0.0)), Vec3::new(0.09, 0.17, 0.16), &red);
            m.cuboid(at(Vec3::new(0.0, 0.35, -0.05)), Vec3::new(0.02, 0.012, 0.09), &red);
            let r = Mat4::from_rotation_translation(Quat::from_rotation_x(-0.6), Vec3::new(0.0, 0.33, 0.11));
            m.cylinder(r, 0.022, 0.018, 0.07, 10, true, &blk);
        }
        "scrap_steel" => {
            let st = Paint::new(mat::METAL, lin(0x6a5a4e).to_array()).aux(0.6);
            for (k, (yaw, off)) in [(0.3f32, -0.12f32), (1.2, 0.0), (2.4, 0.1)].into_iter().enumerate() {
                let r = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw) * Quat::from_rotation_z(FRAC_PI_2), Vec3::new(0.45, 0.03 + k as f32 * 0.045, off));
                m.cylinder(r, 0.025, 0.025, 0.9, 8, true, &st);
            }
            m.cuboid(at(Vec3::new(0.05, 0.02, 0.25)), Vec3::new(0.2, 0.012, 0.12), &st);
        }
        "wind_ribbon" => {
            let pole = Paint::new(mat::WOOD_PAINT, lin(0xe8e2d0).to_array());
            let rib = Paint::new(mat::FABRIC, lin(0xff6a1a).to_array());
            m.cylinder(at(Vec3::ZERO), 0.03, 0.022, 1.7, 8, true, &pole);
            // streamer: a wavy strip leaving the pole top, rebuilt flutter by model transform
            let n = 14;
            let mut prev: Option<(u32, u32)> = None;
            for i in 0..=n {
                let s = i as f32 / n as f32;
                let x = s * 0.9;
                let y = 1.66 - s * 0.18 + 0.05 * (s * 9.0).sin();
                let z = 0.06 * (s * 7.0).sin();
                let nrm = Vec3::new(0.0, 0.0, 1.0);
                let a = m.vertex(Vec3::new(x, y + 0.05 * (1.0 - s * 0.5), z), nrm, Vec2::new(s, 0.0), &rib);
                let b = m.vertex(Vec3::new(x, y - 0.05 * (1.0 - s * 0.5), z), nrm, Vec2::new(s, 1.0), &rib);
                if let Some((pa, pb)) = prev {
                    m.tri(pa, a, pb);
                    m.tri(a, b, pb);
                    m.tri(pa, pb, a);
                    m.tri(a, pb, b);
                }
                prev = Some((a, b));
            }
        }
        "dive_watch" => {
            let steel = Paint::new(mat::METAL, [0.75, 0.75, 0.78]);
            let dial = Paint::new(mat::EMISSIVE, [1.2, 0.9, 0.35]);
            let strap = Paint::new(mat::FABRIC, lin(0x1a1a1a).to_array());
            m.cylinder(at(Vec3::ZERO), 0.03, 0.03, 0.014, 18, true, &steel);
            m.cylinder(at(Vec3::Y * 0.014), 0.024, 0.024, 0.002, 18, true, &dial);
            m.cuboid(at(Vec3::new(0.0, 0.004, 0.07)), Vec3::new(0.011, 0.003, 0.045), &strap);
            m.cuboid(at(Vec3::new(0.0, 0.004, -0.06)), Vec3::new(0.011, 0.003, 0.035), &strap);
        }
        "old_longboard" => {
            let b = props::surfboard(2);
            // weathered: grey the cypress and sink it slightly into the sand
            let mut b2 = b.clone();
            for v in &mut b2.vertices {
                let c = Vec3::from_slice(&v.color[..3]);
                let g = c.dot(Vec3::new(0.3, 0.55, 0.15));
                let w = c.lerp(Vec3::splat(g * 1.1), 0.65);
                v.color = [w.x, w.y, w.z, v.color[3]];
            }
            m.append(&b2, Mat4::from_rotation_translation(Quat::from_rotation_z(0.25) * Quat::from_rotation_x(0.05), Vec3::ZERO));
        }
        _ => {
            let p = Paint::new(mat::GLOSS_PAINT, [0.8, 0.7, 0.2]);
            blob(&mut m, Vec3::Y * 0.05, Vec3::splat(0.05), &p, 10);
        }
    }
    m
}

/// Model matrix for a pickup at time `t` (bob + spin for small items).
pub fn model(p: &Pickup, t: f32) -> Mat4 {
    if p.hover {
        let bob = 0.05 + 0.04 * (t * 2.1 + p.yaw).sin();
        Mat4::from_rotation_translation(Quat::from_rotation_y(p.yaw + t * 0.9), p.pos + Vec3::Y * bob)
    } else if p.item == "wind_ribbon" {
        Mat4::from_rotation_translation(Quat::from_rotation_y(p.yaw + 0.25 * (t * 1.7 + p.yaw).sin()), p.pos)
    } else {
        Mat4::from_rotation_translation(Quat::from_rotation_y(p.yaw), p.pos)
    }
}
