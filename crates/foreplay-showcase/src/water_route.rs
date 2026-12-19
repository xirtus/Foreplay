//! Fernbank's watercraft route through the plunge pool, river and offshore cave.

use crate::layout::Layout;
use crate::mesh::{Mesh, Paint, mat};
use crate::noise::{lerp, smoothstep};
use bevy_math::{Vec2, Vec3};

const CAVE_FLOOR: f32 = -3.0;
// Axial position, centre offset, wet opening half-width and crown height.
const CAVE_SECTIONS: [(f32, f32, f32, f32); 7] = [
    (-16.0, -1.7, 4.5, 4.8),
    (-12.0, -1.2, 5.0, 5.2),
    (-6.0, -0.2, 5.8, 5.8),
    (0.0, 1.1, 6.2, 6.5),
    (5.0, 1.9, 5.5, 5.7),
    (11.0, 1.2, 5.1, 5.1),
    (17.0, 0.0, 5.6, 5.6),
];

pub(crate) fn xz(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

fn yaw(dir: Vec2) -> f32 {
    dir.x.atan2(dir.y)
}

/// Ready-to-ride position below the falls, facing the river outlet.
pub fn ride_start(lay: &Layout) -> (Vec3, f32) {
    let dir = xz(lay.river[0] - lay.pool_center).normalize();
    let start = lay.pool_center + Vec3::new(dir.x, 0.0, dir.y) * (lay.pool_radius * 0.35);
    (start, yaw(dir))
}

/// Repeatable starts for the plunge pool, lower river and sea cave.
pub fn ride_start_at(lay: &Layout, name: &str) -> Option<(Vec3, f32)> {
    match name {
        "triton" => Some(ride_start(lay)),
        "triton-river" => {
            let i = lay
                .ford
                .as_ref()
                .and_then(|ford| {
                    lay.river.iter().position(|&p| {
                        let local = ford.local(xz(p));
                        local.y > ford.reach + 15.0
                    })
                })
                .unwrap_or(lay.river.len() / 2);
            let (dir, _) = river_station(lay, i);
            Some((lay.river[i], yaw(dir)))
        }
        "triton-cave" => {
            let cave = cave(lay);
            let start = cave.world(0.0, 0.0, CAVE_SECTIONS.last()?.0 + 14.0);
            Some((start, yaw(-cave.seaward())))
        }
        _ => None,
    }
}

/// Direction and centreline speed at a river vertex, shared between the
/// triangulated water ribbon and the gameplay water query. Central differences
/// make both speed and direction continuous across the bends.
pub(crate) fn river_station(lay: &Layout, i: usize) -> (Vec2, f32) {
    let a = lay.river[i.saturating_sub(1)];
    let b = lay.river[(i + 1).min(lay.river.len() - 1)];
    let horizontal = xz(b - a);
    let grade = ((a.y - b.y) / horizontal.length().max(0.001)).max(0.0);
    (
        horizontal.normalize_or_zero(),
        (0.9 + 140.0 * grade).min(3.2),
    )
}

pub(crate) fn river_velocity(
    lay: &Layout,
    q: Vec2,
    dir: Vec2,
    speed: f32,
    bank_ratio: f32,
) -> Vec2 {
    let speed = speed * (1.0 - bank_ratio.min(1.0).powi(2) * 0.70);
    let Some(ford) = &lay.ford else {
        return dir * speed;
    };
    let local = ford.local(q);
    let along = 1.0 - smoothstep(ford.reach, ford.reach + 8.0, local.y.abs());
    let across = 1.0 - smoothstep(ford.river_half, ford.river_half + 2.0, local.x.abs());
    dir * lerp(speed, speed.min(1.3), along * across)
}

#[derive(Debug, Clone, Copy)]
pub struct SeaCave {
    centre: Vec3,
    seaward: Vec2,
    across: Vec2,
}

/// Offshore passage east of the river mouth. Its shell casts shadows and is
/// included in the existing static scene ray-tracing geometry.
pub fn cave(lay: &Layout) -> SeaCave {
    let mouth = *lay.river.last().expect("Fernbank river has a mouth");
    let out = xz(mouth - lay.river[lay.river.len() - 6]).normalize();
    let east = Vec2::new(out.y, -out.x);
    let pos = xz(mouth) + out * 27.0 + east * 50.0;
    let seaward = (out + east * 0.33).normalize();
    SeaCave {
        centre: Vec3::new(pos.x, 0.0, pos.y),
        seaward,
        across: Vec2::new(seaward.y, -seaward.x),
    }
}

impl SeaCave {
    pub fn centre(self) -> Vec3 {
        self.centre
    }

    pub fn seaward(self) -> Vec2 {
        self.seaward
    }

    fn world(self, side: f32, y: f32, along: f32) -> Vec3 {
        let q = xz(self.centre) + self.across * side + self.seaward * along;
        Vec3::new(q.x, y, q.y)
    }

    pub(crate) fn bed(self, q: Vec2, old: f32) -> f32 {
        let rel = q - xz(self.centre);
        let side = self.across.dot(rel).abs();
        let along = self.seaward.dot(rel).abs();
        let cut = (1.0 - smoothstep(8.0, 14.0, side)) * (1.0 - smoothstep(20.0, 34.0, along));
        lerp(old, old.min(CAVE_FLOOR), cut)
    }

    /// Footprint and vertical span of each side wall and roof section.
    /// The wall prisms use the actual lower shell profile at the waterline.
    pub(crate) fn colliders(self) -> impl Iterator<Item = ([Vec2; 4], f32, f32)> {
        CAVE_SECTIONS.windows(2).flat_map(move |pair| {
            let (a, ca, wa, ha) = pair[0];
            let (b, cb, wb, hb) = pair[1];
            let p = |x, z| xz(self.world(x, 0.0, z));
            let (la, ra) = (ca - wa, ca + wa);
            let (lb, rb) = (cb - wb, cb + wb);
            let (oa, ob) = (cave_wall_width(a), cave_wall_width(b));
            let crown = ha.max(hb);
            [
                (
                    [p(la - oa, a), p(la, a), p(lb, b), p(lb - ob, b)],
                    CAVE_FLOOR - 1.0,
                    crown * 0.69,
                ),
                (
                    [p(ra, a), p(ra + oa, a), p(rb + ob, b), p(rb, b)],
                    CAVE_FLOOR - 1.0,
                    crown * 0.69,
                ),
                (
                    [p(la - oa, a), p(ra + oa, a), p(rb + ob, b), p(lb - ob, b)],
                    ha.min(hb) * 0.69,
                    crown + 4.0,
                ),
            ]
        })
    }

    pub(crate) fn mesh(self) -> Mesh {
        let mut mesh = Mesh::new();
        let outer = Paint::new(mat::ROCK, [0.50, 0.54, 0.51]);
        let inner = Paint::new(mat::ROCK, [0.58, 0.62, 0.59]).ao(0.66);
        let shell = CAVE_SECTIONS.map(|(z, c, w, h)| {
            let shell_width = cave_wall_width(z);
            // Asymmetric, faceted limestone vault. The lower three metres
            // remain wide enough for watercraft and a chase camera.
            let inside = [
                (-w, CAVE_FLOOR - 1.0),
                (-w, 0.75),
                (-w * 0.83, h * 0.69),
                (-w * 0.38, h * 0.96),
                (w * 0.20, h),
                (w * 0.72, h * 0.82),
                (w, 0.8),
                (w, CAVE_FLOOR - 1.0),
            ];
            let outside = [
                (-w - shell_width, CAVE_FLOOR - 1.0),
                (-w - shell_width, 0.3),
                (-w - shell_width * 0.8, h * 0.75),
                (-w * 0.70, h + 2.3),
                (w * 0.05, h + 3.8),
                (w * 0.78, h + 2.6),
                (w + shell_width, 1.0),
                (w + shell_width, CAVE_FLOOR - 1.0),
            ];
            let ring = |profile: [(f32, f32); 8]| profile.map(|(x, y)| self.world(c + x, y, z));
            (ring(inside), ring(outside))
        });
        for pair in shell.windows(2) {
            let [(i0, o0), (i1, o1)] = pair else {
                unreachable!("paired cave sections")
            };
            for i in 0..7 {
                let j = i + 1;
                mesh.quad_metric([o0[j], o0[i], o1[i], o1[j]], &outer);
                mesh.quad_metric([i0[i], i0[j], i1[j], i1[i]], &inner);
            }
        }
        // Eroded portal faces recede unevenly between the wet rim and the
        // headland above. Keep the inner rim on the collision envelope.
        let axial = Vec3::new(self.seaward.x, 0.0, self.seaward.y);
        let relief = [0.52, -0.31, 0.18, 0.81, -0.15, 0.48, -0.38, 0.17];
        let stained = Paint::new(mat::ROCK, [0.38, 0.43, 0.41]).ao(0.76);
        for (index, facing) in [(0, -1.0), (shell.len() - 1, 1.0)] {
            let (rim, exterior) = shell[index];
            let ledge = std::array::from_fn::<_, 8, _>(|i| {
                rim[i].lerp(exterior[i], 0.38 + relief[i] * 0.19) + axial * facing * relief[i]
            });
            for i in 0..7 {
                let j = i + 1;
                let mut face = [rim[i], rim[j], ledge[j], ledge[i]];
                let mut brow = [ledge[i], ledge[j], exterior[j], exterior[i]];
                if facing < 0.0 {
                    face.reverse();
                    brow.reverse();
                }
                mesh.quad_metric(face, &stained);
                mesh.quad_metric(brow, &outer);
            }
        }
        mesh
    }
}

fn cave_wall_width(along: f32) -> f32 {
    3.8 + 1.4 * (along * 0.16).cos()
}
