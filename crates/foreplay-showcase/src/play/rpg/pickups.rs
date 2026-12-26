//! World pickups: where the quest items lie on the island and their small
//! procedural meshes (island materials), drawn as `DynDraw`s with a gentle
//! bob and spin so they read from a distance.

use super::content::Cond;
use super::npc::Places;
use crate::layout::Layout;
use crate::mesh::Mesh;
use crate::play::combat::guns::lit;
use crate::play::hero::props;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_armory::finds::{find, Find};

/// FP_WATCH_FIND=n,metres[;n,metres…]: pictures of pickup n from so far, each for half a second in
/// turn. All of them lie there then, wanted or not.
pub static WATCHED: std::sync::LazyLock<Vec<(usize, f32)>> = std::sync::LazyLock::new(|| {
    let v = std::env::var("FP_WATCH_FIND").unwrap_or_default();
    v.split(';').filter_map(|b| b.split_once(',')).filter_map(|(n, far)| Some((n.parse().ok()?, far.parse().ok()?))).collect()
});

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
        let p = a.lerp(b, 0.96);
        out.push(pk("fuel_can", Vec3::new(p.x, p.y.max(lay.h(p.x, p.z)) + 0.005, p.z), Some(Cond::Active("engine_trouble")), false));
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

/// Mesh for an item lying in the world (origin at its resting point).
pub fn mesh_for(item: &str) -> Mesh {
    let what = match item {
        "copper_wire" => Find::Reel,
        "spark_plug" => Find::SparkPlug,
        "fuel_can" => Find::Jerrycan,
        "scrap_steel" => Find::Scrap,
        "wind_ribbon" => Find::Ribbon,
        "dive_watch" => Find::Watch,
        "old_longboard" => return old_board(),
        _ => Find::SeaGlass,
    };
    lit(find(what, 11, 0))
}

/// The heirloom: weathered grey, sunk a little into the sand.
fn old_board() -> Mesh {
    let mut b = props::surfboard(2);
    for v in &mut b.vertices {
        let c = Vec3::from_slice(&v.color[..3]);
        let g = c.dot(Vec3::new(0.3, 0.55, 0.15));
        let w = c.lerp(Vec3::splat(g * 1.1), 0.65);
        v.color = [w.x, w.y, w.z, v.color[3]];
    }
    let mut m = Mesh::new();
    m.append(&b, Mat4::from_rotation_translation(Quat::from_rotation_z(0.25) * Quat::from_rotation_x(0.05), Vec3::ZERO));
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
