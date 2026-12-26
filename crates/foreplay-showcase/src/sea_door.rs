//! The way down to the glass tunnel: a house over a stair on the beach (role `tunnel.door`), and a
//! passage under the sand (role `tunnel.passage`) that ends in the wall where the tunnel's spur
//! begins. One answer to where all of it is, for the ground, the drawing and the walking.

use crate::layout::Layout;
use crate::mesh::Mesh;
use crate::noise::{lerp, smoothstep};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use foreplay_riviera::sea_door::{DOWN, FOOT, HALF, HEAD, WAY};

/// Middle of the terrace, east of the river mouth.
pub const AT: Vec2 = Vec2::new(36.0, 366.0);
/// Height of the terrace's floor over the sea.
const FLOOR: f32 = 3.35;
/// How far its walls go down.
const LOW: f32 = 1.9;
/// Ring angle of the tunnel's spur junction.
pub const HUB_T: f32 = 1.62;
/// Fall of the passage's first part, and how long that is.
const STEEP: (f32, f32) = (0.18, 25.0);
/// How deep the room is between the tunnel and the passage.
pub const GALLERY: f32 = 5.0;
/// Half the width to walk on.
pub const HALF_WAY: f32 = WAY as f32 - 0.2;

#[derive(Clone, Copy, Debug)]
pub struct SeaDoor {
    /// Towards the sea.
    pub ahead: Vec2,
    side: Vec2,
    /// Floor of the passage from the stair to the wall of the tunnel: way, height.
    pub floor: [(Vec2, f32); 3],
    inner: f32,
}

impl SeaDoor {
    /// `inner`: how far behind the spur's end the passage stops.
    pub fn new(lay: &Layout, inner: f32) -> Self {
        let (hub, spur) = Self::spur(lay);
        let ahead = (hub - AT).normalize_or(Vec2::X);
        let end = spur - ahead * inner;
        let foot = AT + ahead * FOOT as f32;
        let y = FLOOR - DOWN as f32;
        let bend = foot + ahead * STEEP.1;
        let tunnel = lay.tunnel.y - 2.2 * lay.tunnel.radius / 3.4;
        Self { ahead, side: Vec2::new(ahead.y, -ahead.x), inner, floor: [(foot, y), (bend, y - STEEP.0 * STEEP.1), (end, tunnel)] }
    }

    /// Where the spur starts and where it ends.
    pub fn spur(lay: &Layout) -> (Vec2, Vec2) {
        let of = |p: Option<&Vec3>| p.map_or(AT, |p| Vec2::new(p.x, p.z));
        (of(lay.tunnel.spur.first()), of(lay.tunnel.spur.last()))
    }

    /// The spur ends where the sea bed rises over its lower half.
    fn find_spur(lay: &Layout) -> (Vec2, Vec2) {
        let hub = lay.tunnel.point(HUB_T);
        let hub = Vec2::new(hub.x, hub.z);
        let dir = (AT - hub).normalize();
        let mut s = 20.0;
        while s < 400.0 {
            let q = hub + dir * s;
            if lay.h(q.x, q.y) >= lay.tunnel.y + 2.3 {
                break;
            }
            s += 0.5;
        }
        (hub, hub + dir * s)
    }

    /// From the terrace's own measures (x across, z to the sea) to the island's.
    pub fn at(&self, x: f32, z: f32) -> Vec2 {
        AT + self.side * x + self.ahead * z
    }

    fn own(&self, p: Vec2) -> Vec2 {
        Vec2::new((p - AT).dot(self.side), (p - AT).dot(self.ahead))
    }

    /// Places that cover the terrace, 2 m round each, where nothing grows.
    pub fn floor_spots(&self) -> impl Iterator<Item = Vec2> + '_ {
        (0..35).map(|k| self.at((k % 7) as f32 * 2.9 - 8.7, (k / 7) as f32 * 3.2 - 7.0))
    }

    /// A map whose tunnel has no spur has no such rooms.
    pub fn is_on(lay: &Layout) -> bool {
        !lay.tunnel.spur.is_empty()
    }

    /// The rooms below the sea for the shaders: `way_exit`, how far a ray from `o` stays in them
    /// and the spur, and `way_in`, whether a place lies in the stair or the passage.
    pub fn wgsl(lay: &Layout) -> String {
        if !Self::is_on(lay) {
            return "fn way_exit(ro: vec3f, rd: vec3f, start: f32) -> f32 { return start; }\nfn way_in(p: vec3f) -> bool { return false; }\n".to_owned();
        }
        let door = Self::new(lay, 0.0);
        let (hub, spur) = Self::spur(lay);
        let far = |p: Vec2| (p - AT).dot(door.ahead);
        let deck = door.floor[2].1;
        // from, to, half width, foot, top over the floor; floor at `from` and at `to`
        let rooms = [
            ([HEAD as f32, FOOT as f32, WAY as f32 + 0.3, -0.5, 4.8], [FLOOR, FLOOR - DOWN as f32]),
            ([FOOT as f32, far(door.floor[1].0), WAY as f32 + 0.3, -0.3, 2.9], [door.floor[0].1, door.floor[1].1]),
            ([far(door.floor[1].0), far(door.floor[2].0), WAY as f32 + 0.3, -0.3, 2.9], [door.floor[1].1, deck]),
            ([far(spur) - 5.2, far(spur) + 0.2, 2.8, -0.3, 5.0], [deck, deck]),
            ([far(spur), far(hub), 3.35, -1.3, 5.7], [deck, deck]),
            // the round hall, as a box
            ([far(hub) - 6.6, far(hub) + 6.6, 6.6, -1.3, 7.6], [deck, deck]),
        ];
        let room = |([a, b, hw, low, top], [ya, yb]): ([f32; 5], [f32; 2]), t: &str| {
            let fall = (yb - ya) / (b - a);
            format!("way_room(o, d, {t}, vec4f({a:.3}, {b:.3}, {hw:.3}, {fall:.5}), vec2f({:.3}, {:.3}))", ya + low - fall * a, ya + top - fall * a)
        };
        let step: String = rooms.iter().map(|r| format!("        t = {};\n", room(*r, "t"))).collect();
        let inside: Vec<String> = rooms[..4].iter().map(|r| format!("{} > 0.0", room(*r, "0.0"))).collect();
        format!(
            "fn way_own(p: vec3f) -> vec3f {{ let q = p.xz - vec2f({:.3}, {:.3}); return vec3f(dot(q, vec2f({:.5}, {:.5})), p.y, dot(q, vec2f({:.5}, {:.5}))); }}
// where the ray leaves this room, when it is in it at `t`
fn way_room(o: vec3f, d: vec3f, t: f32, at: vec4f, up: vec2f) -> f32 {{
    let p = vec3f(o.x, o.y - at.w * o.z, o.z);
    let v = vec3f(d.x, d.y - at.w * d.z, d.z);
    let lo = vec3f(-at.z, up.x, at.x);
    let hi = vec3f(at.z, up.y, at.y);
    let q = p + v * (t + 0.01);
    if (any(q < lo) || any(q > hi)) {{ return t; }}
    let e = (select(lo, hi, v > vec3f(0.0)) - p) / select(v, vec3f(1e-6), abs(v) < vec3f(1e-6));
    return max(t, min(min(select(e.x, 1e6, abs(v.x) < 1e-6), select(e.y, 1e6, abs(v.y) < 1e-6)), select(e.z, 1e6, abs(v.z) < 1e-6)));
}}
fn way_exit(ro: vec3f, rd: vec3f, start: f32) -> f32 {{
    let o = way_own(ro);
    let d = way_own(ro + rd) - o;
    var t = start;
    for (var k = 0; k < 5; k++) {{
        let was = t;
{step}        if (t == was) {{ break; }}
    }}
    return t;
}}
fn way_in(p: vec3f) -> bool {{
    let o = way_own(p);
    let d = vec3f(0.0, 1.0, 0.0);
    return {};
}}
",
            AT.x, AT.y, door.side.x, door.side.y, door.ahead.x, door.ahead.y, inside.join(" || ")
        )
    }

    pub fn terrace(&self) -> f32 {
        FLOOR
    }

    /// Height of the stair's foot.
    pub fn stair(&self) -> [(Vec2, f32); 2] {
        [self.floor[0], (self.at(0.0, HEAD as f32), FLOOR)]
    }

    /// The ground is open here, over the stair and the room at the tunnel, which has its own roof.
    pub fn hole(&self, x: f32, z: f32) -> bool {
        let p = self.own(Vec2::new(x, z));
        let spur = (self.floor[2].0 - AT).dot(self.ahead) + self.inner;
        if p.x.abs() < 2.95 && p.y < spur - 0.4 && p.y > spur - GALLERY - 0.35 {
            return true;
        }
        p.x.abs() < WAY as f32 + 0.2 && p.y > HEAD as f32 && p.y < FOOT as f32 + 0.25
    }

    /// The sea bed lies open round the tunnel's spur; the ground lies under the terrace and meets
    /// its walls and its steps.
    pub fn form(lay: &mut Layout) {
        let (hub, spur) = Self::find_spur(lay);
        lay.tunnel.spur = (0..=20).map(|k| hub.lerp(spur, k as f32 / 20.0)).map(|p| Vec3::new(p.x, lay.tunnel.y, p.y)).collect();
        let along = (spur - hub).normalize();
        let bed = lay.tunnel.y - lay.tunnel.radius - 0.6;
        let end = hub.distance(spur);
        // a cutting in the sand, steep at the wall where the tunnel goes in
        lay.edit(hub.min(spur) - Vec2::splat(20.0), hub.max(spur) + Vec2::splat(20.0), |old, p| {
            let s = (p - hub).dot(along);
            let d = (p - hub).perp_dot(along).abs();
            let wind = 1.2 * (s * 0.21).sin() + 0.8 * (s * 0.083 + 1.0).sin();
            let k = (1.0 - smoothstep(4.6, 15.0 + wind, d)) * smoothstep(-14.0, 0.0, s) * (1.0 - smoothstep(end + 1.8, end + 3.4, s));
            lerp(old, old.min(bed), k)
        });
        // nor does it reach into the glass of the ring
        let t = lay.tunnel.clone();
        let far = Vec2::new(t.rx, t.rz) + Vec2::splat(20.0);
        lay.edit(t.center - far, t.center + far, |old, p| {
            let q = (p - t.center) / Vec2::new(t.rx, t.rz);
            let l = q.length().max(0.1);
            let d = (l - 1.0).abs() * l / (q / Vec2::new(t.rx, t.rz)).length().max(1e-6);
            let dome = t.domes.iter().map(|c| p.distance(Vec2::new(c.x, c.z)) - t.dome_radius).fold(f32::MAX, f32::min);
            let wind = 1.0 * (p.x * 0.17).sin() + 0.8 * (p.y * 0.13 + 1.0).sin();
            let k = (1.0 - smoothstep(4.4, 13.0 + wind, d)) * smoothstep(1.0, 9.0, dome);
            lerp(old, old.min(bed), k)
        });
        let door = Self::new(lay, 0.0);
        let half = Vec2::new(HALF[0] as f32, HALF[1] as f32);
        let far = Vec2::splat(half.length() + 9.0);
        lay.edit(AT - far, AT + far, |old, p| {
            let q = door.own(p);
            let out = (q.abs() - half).max(Vec2::ZERO).length();
            // sand blown against the walls to the sea, and none over the steps to the land
            let back = smoothstep(2.0, -half.y, q.y);
            let y = old.clamp(FLOOR - LOW + 0.2, lerp(FLOOR - 0.6, FLOOR - 0.52, back));
            lerp(y, old, smoothstep(0.8, 8.0, out))
        });
    }

    pub fn draw(&self, solid: &mut Mesh) {
        let yaw = self.ahead.x.atan2(self.ahead.y);
        crate::riviera::place_with(solid, &mut Mesh::new(), "tunnel.door", &[("low", LOW)], Vec3::new(AT.x, FLOOR, AT.y), yaw);
        for w in self.floor.windows(2) {
            let ((a, ya), (b, yb)) = (w[0], w[1]);
            let n = (a.distance(b) / 6.0).round().max(1.0);
            let long = a.distance(b) / n;
            let part = crate::riviera::ready_with("tunnel.passage", &[("long", long)]);
            for k in 0..n as i32 {
                let t = k as f32 / n;
                let (p, y) = (a.lerp(b, t), lerp(ya, yb, t));
                // it goes down, but its frames and walls stay upright
                let ahead = Vec4::new(self.ahead.x, (yb - ya) / a.distance(b), self.ahead.y, 0.0);
                let xf = Mat4::from_cols(Vec4::new(self.side.x, 0.0, self.side.y, 0.0), Vec4::Y, ahead, Vec4::new(p.x, y, p.y, 1.0));
                solid.append(&part.solid, xf);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_passage_lies_under_the_sand() {
        for lay in [Layout::new(), crate::wild::layout(1)] {
            let d = SeaDoor::new(&lay, 5.0);
            let foot = d.at(0.0, HALF[1] as f32);
            let mut least = f32::MAX;
            for w in d.floor.windows(2) {
                for k in 0..=60 {
                    let t = k as f32 / 60.0;
                    let (p, y) = (w[0].0.lerp(w[1].0, t), lerp(w[0].1, w[1].1, t));
                    if (p - foot).dot(d.ahead) < 0.0 {
                        continue;
                    }
                    for x in [-1.8, 0.0, 1.8] {
                        let q = p + d.side * x;
                        least = least.min(lay.h(q.x, q.y) - (y + 2.79));
                    }
                }
            }
            assert!(least > 0.1, "only {least} m of sand over it");
            for (x, z) in [(-8.0, -6.0), (8.0, -6.0), (0.0, -6.0), (8.0, 6.0), (-8.0, 6.0), (0.0, 6.0)] {
                let q = d.at(x, z);
                let h = lay.h(q.x, q.y);
                assert!((FLOOR - LOW..FLOOR - 0.15).contains(&h), "ground {h} under the terrace at {x} {z}");
            }
        }
    }
}
