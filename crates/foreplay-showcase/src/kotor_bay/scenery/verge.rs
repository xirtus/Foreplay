//! Close waterfront shoulder, drains, and retaining courses.
use super::{BayWorld, Edge, Solid, Track, at, xz};
use crate::kotor_bay::geo::project_segment;
use crate::mesh::{Mesh, Paint, Rng, mat, wall_paint};
use crate::townlife::{Anchor, Kind};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::WorldQuery;

const SETBACK: f32 = 0.62;
const COPING: Paint = Paint::new(mat::DRESSED_STONE, [0.54, 0.53, 0.46]);
const GRATE: Paint = Paint::new(mat::IRON, [0.12, 0.11, 0.095]);

pub(super) fn append(
    world: &mut BayWorld,
    m: &mut Mesh,
    life: &mut Vec<Anchor>,
    edge: Edge,
    center: Vec2,
    trace: &[Vec2],
) -> bool {
    let mid = xz((edge.a + edge.b) * 0.5);
    if edge.kind != Track::Asphalt
        || edge.bridge
        || edge.tunnel
        || edge.a.y.max(edge.b.y) > 22.0
        || mid.distance_squared(center) > 370.0 * 370.0
        || !trace
            .windows(2)
            .any(|p| mid.distance_squared(project_segment(mid, p[0], p[1]).0) < 0.64)
    {
        return false;
    }
    let along = (xz(edge.b) - xz(edge.a)).normalize_or(Vec2::Y);
    let across = Vec2::new(along.y, -along.x);
    let len = xz(edge.a).distance(xz(edge.b));
    let salt = u64::from(edge.a.x.to_bits()) << 32 | u64::from(edge.a.z.to_bits());
    let mut rng = Rng::new(salt);
    let count = (len / 0.94).ceil() as usize;
    for side in [-1.0_f32, 1.0] {
        let outward = across * side;
        for i in 0..count {
            let t = i as f32 / count as f32;
            let u = (i + 1) as f32 / count as f32;
            let rim = |s| {
                let offset = edge.width(s) * side;
                at(
                    xz(edge.a.lerp(edge.b, s)) + across * offset,
                    edge.grade(s, offset),
                ) + Vec3::Y * 0.017
            };
            let [a, b] = [rim(t), rim(u)];
            let roughness = |p: Vec3| {
                let s = p.x * 0.87 - p.z * 1.31;
                (s.sin() * 0.076 + (s * 0.44).cos() * 0.10).clamp(-0.16, 0.16)
            };
            let gutter = |p: Vec3| p + at(outward * (0.225 + roughness(p) * 0.29), -0.035);
            let grade = |p: Vec3| {
                let q = xz(p) + outward * (SETBACK + roughness(p));
                at(q, world.bare_height(q).clamp(p.y - 0.09, p.y + 0.27) + 0.04)
            };
            let [ga, gb] = [gutter(a), gutter(b)];
            let [oa, ob] = [grade(a), grade(b)];
            let rock_color = [rng.range(0.58, 0.75), 0.61, 0.51];
            let stone = wall_paint(
                Paint::new(mat::KOTOR_LIMESTONE, rock_color),
                ga.y.min(gb.y),
                oa.y.max(ob.y),
            );
            ribbon(m, [a, b], [ga, gb], side, stone.ao(0.79));
            ribbon(m, [ga, gb], [oa, ob], side, stone.ao(rng.range(0.70, 0.93)));

            let p = (oa + ob) * 0.5;
            let raw = world.bare_height(xz(p) + outward * 0.78);
            let terrain_lift = raw - (a.y + b.y) * 0.5;
            let cut = terrain_lift > 0.37;
            let revetment = terrain_lift < -0.72 && raw < 1.1;
            let yard = [2.2_f32, 4.0, 6.4].into_iter().any(|distance| {
                let q = xz(p) + outward * distance;
                world.blocked(at(q, world.bare_height(q) + 0.29), 0.32)
            });
            // Preserve the intervening access wherever another mapped way
            // meets the lane. A yard wall is otherwise a physical setback.
            let station = edge.station((t + u) * 0.5);
            let yard_wall = yard && (station * 0.043).sin() > -0.54;
            let solid_site = xz(p) + outward * 0.17;
            let road_access = world.near_edges(solid_site).any(|other| {
                let (distance, t, _) = other.hit(solid_site);
                // Leave room for a join to a driveway, a walkway, or a bend.
                distance < other.width(t) + 0.17
            });
            if (cut || revetment || yard_wall)
                && !road_access
                && !world.blocked(at(solid_site, p.y), 0.18)
            {
                let height = if cut {
                    (terrain_lift * 0.81 + 0.13).clamp(0.49, 1.52)
                } else if yard_wall {
                    0.74 + roughness(p).abs() * 0.61
                } else {
                    0.55 + roughness(p).abs() * 0.47
                };
                let thickness = if cut { 0.28 } else { 0.36 };
                let inset = at(outward, 0.0);
                let [lo, hi] = [oa - Vec3::Y * 0.09, ob - Vec3::Y * 0.09];
                retaining(m, [lo, hi], along, outward, height, thickness, &mut rng);
                world.add_solid(Solid {
                    pts: vec![
                        xz(lo),
                        xz(hi),
                        xz(hi + inset * thickness),
                        xz(lo + inset * thickness),
                    ],
                    bottom: lo.y.min(hi.y) - 0.13,
                    top: lo.y.max(hi.y) + height - 0.04,
                });
                if rng.f() < 0.20 {
                    life.push(Anchor::new(
                        if cut && rng.f() < 0.27 {
                            Kind::Ivy
                        } else {
                            Kind::WallWeeds
                        },
                        p - inset * 0.031 + Vec3::Y * if cut { 0.11 } else { 0.035 },
                        -inset,
                        Vec3::new(0.32, 0.46, 0.28),
                        rng.next_u64(),
                    ));
                }
            }
            if i == count / 2 && side > 0.0 && (station as u32).is_multiple_of(11) {
                drain(m, (ga + gb) * 0.5, along, outward);
            } else if rng.f() < 0.21 {
                let q = (ga + gb) * 0.5 + at(outward * rng.range(0.015, 0.12), 0.014);
                let leaf_size = rng.range(0.065, 0.141);
                let tilt = along.lerp(outward, rng.range(0.05, 0.92));
                crate::vegetation::litter_card(
                    m,
                    q,
                    Vec3::Y,
                    at(tilt, 0.0),
                    Vec2::new(leaf_size, leaf_size * rng.range(0.52, 0.84)),
                    [0.62, 0.56, 0.41],
                );
            }
        }
    }
    true
}

fn ribbon(m: &mut Mesh, inside: [Vec3; 2], outside: [Vec3; 2], side: f32, paint: Paint) {
    let [a, b] = inside;
    let [c, d] = outside;
    let [p, q, r, s] = if side > 0.0 {
        [a, b, d, c]
    } else {
        [c, d, b, a]
    };
    m.quad_metric([p, q, r, s], &paint);
}

fn retaining(
    m: &mut Mesh,
    [a, b]: [Vec3; 2],
    along: Vec2,
    outward: Vec2,
    height: f32,
    thickness: f32,
    rng: &mut Rng,
) {
    let length = xz(a).distance(xz(b));
    let courses = ((height - 0.09) / 0.29).ceil().max(2.0) as usize;
    let step = (height - 0.09) / courses as f32;
    // Back of the wall bridges the terrain even where the 30 m surface
    // model fails to resolve the fill between individual terrace courses.
    let depth = at(outward * thickness, 0.0);
    let lot = [a, b, b + depth, a + depth];
    let cap = [a, b, b + depth, a + depth].map(|p| p + Vec3::Y * height);
    let moss = wall_paint(
        Paint::new(mat::KOTOR_LIMESTONE, [0.63, 0.61, 0.54]),
        a.y.min(b.y),
        a.y.max(b.y) + height,
    );
    let normals = [-outward, along, outward, -along];
    for (i, normal) in normals.into_iter().enumerate() {
        let j = (i + 1) % 4;
        facing(m, [lot[i], lot[j], cap[j], cap[i]], at(normal, 0.0), moss);
    }
    let corner_y = |t: f32| (b.y - a.y).mul_add(t, a.y);
    let side = at(outward, 0.0);
    for course in 0..courses {
        let n = if course % 2 == 0 || length < 0.48 {
            1
        } else {
            2
        };
        let h = course as f32 * step;
        let seam = rng.range(0.40, 0.62);
        for block in 0..n {
            let u = if block == 0 { 0.0 } else { seam };
            let v = if block + 1 == n { 1.0 } else { seam };
            let l = length * (v - u);
            if l < 0.055 {
                continue;
            }
            let p = a.lerp(b, u);
            let q = a.lerp(b, v);
            let rise = rng.range(-0.015, 0.015);
            let batter = side * (h * 0.073 - 0.032 - rng.range(0.006, 0.029));
            let bevel = (l * 0.11).clamp(0.015, 0.045);
            let ridge = at(along * bevel, 0.0);
            let low = [p, q].map(|p| p + Vec3::Y * (h + 0.018 + rise));
            let high = [p, q].map(|p| p + Vec3::Y * (h + step - 0.022 + rise));
            let dull = rng.range(0.84, 1.13);
            let stone = wall_paint(
                Paint::new(
                    mat::KOTOR_LIMESTONE,
                    [0.72 * dull, 0.69 * dull, 0.61 * dull],
                ),
                corner_y((u + v) * 0.5),
                corner_y((u + v) * 0.5) + height,
            );
            let [pa, pb] = [low[0] + ridge + batter, low[1] - ridge + batter];
            let [qa, qb] = [high[0] + ridge + batter, high[1] - ridge + batter];
            facing(m, [pa, pb, qb, qa], -side, stone);
            facing(
                m,
                [low[0], pa, qa, high[0]],
                -at(along, 0.0),
                stone.ao(0.66),
            );
            facing(m, [pb, low[1], high[1], qb], at(along, 0.0), stone.ao(0.66));
            facing(m, [qa, qb, high[1], high[0]], Vec3::Y, stone.ao(0.92));
        }
    }
    let [p, q, r, s] = cap;
    let up = (q - p).cross(r - p).y;
    m.quad_metric(if up > 0.0 { [p, q, r, s] } else { [s, r, q, p] }, &COPING);
}

fn facing(m: &mut Mesh, mut p: [Vec3; 4], normal: Vec3, paint: Paint) {
    if (p[1] - p[0]).cross(p[2] - p[0]).dot(normal) < 0.0 {
        p.reverse();
    }
    m.quad_metric(p, &paint);
}

fn drain(m: &mut Mesh, p: Vec3, along: Vec2, across: Vec2) {
    let arm = at(along, 0.0);
    let wing = at(across, 0.0);
    let p = p + Vec3::Y * 0.023;
    let face = |l, r, a, b| {
        [
            p + arm * l + wing * a,
            p + arm * r + wing * a,
            p + arm * r + wing * b,
            p + arm * l + wing * b,
        ]
    };
    let add = |m: &mut Mesh, mut q: [Vec3; 4], paint: Paint| {
        if (q[1] - q[0]).cross(q[2] - q[0]).y < 0.0 {
            q.reverse();
        }
        m.quad_metric(q, &paint);
    };
    add(
        m,
        face(-0.23, 0.23, -0.12, 0.125),
        Paint::new(mat::CONCRETE, [0.055, 0.05, 0.038]),
    );
    for i in 0..8 {
        let x = i as f32 * 0.057 - 0.205;
        let q = face(x, x + 0.017, -0.106, 0.107).map(|p| p + Vec3::Y * 0.007);
        add(m, q, GRATE);
    }
    for x in [-0.12, 0.107] {
        let q = face(-0.23, 0.23, x, x + 0.017).map(|p| p + Vec3::Y * 0.009);
        add(m, q, GRATE);
    }
}
