mod architecture;
mod verge;

use super::geo::{Building, Geography, at, bounds, point_inside, xz};
use super::interiors::{InteriorKind, InteriorPortal};
use super::world::{BayWorld, Edge, Solid, Track};
use crate::layout::Layout;
use crate::mesh::{Content, Instance, InstancedSet, Mesh, Paint, Rng, mat, wall_paint};
use crate::scene::Scene;
use crate::townlife::{Anchor, Kind};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::WorldQuery;
use std::collections::HashSet;

pub(super) fn build(
    geo: &Geography,
    world: &mut BayWorld,
    mut layout: Layout,
) -> (Scene, Vec<InteriorPortal>) {
    let assets = crate::kotor_assets::asset_root();
    layout.film_materials = Some(assets.join("film-materials"));
    let bay_fit = assets.join("bay-materials");
    layout.fitted_rock = Some(if bay_fit.is_dir() {
        bay_fit
    } else {
        assets.join("materials")
    });
    layout.harbor.bay_center = Vec3::ZERO;
    layout.surf_beach = Vec3::new(-35_000.0, 0.0, -35_000.0);
    layout.tunnel.center = Vec2::splat(35_000.0);
    layout.cascade.edge_z = -35_000.0;
    layout.cave.foot = Vec2::splat(-35_000.0);

    let mut content = Content::default();
    let mut roads = Mesh::new();
    let mut life = Vec::new();
    let mut detailed_roofs = Vec::new();
    let mut portals = Vec::new();
    let mut used = HashSet::new();
    let old_town = geo.project(42.42471, 18.77135);
    let markov_north = geo.project(42.46578, 18.73065);
    let hero_streets = [
        geo.project(42.4642, 18.7344),
        markov_north,
        geo.project(42.4489, 18.7528),
        geo.project(42.4863, 18.6989),
        geo.project(42.4562, 18.7669),
    ];
    let markov_trace: Vec<_> = geo
        .roads
        .iter()
        .find(|way| way.id == 197886345)
        .into_iter()
        .flat_map(|way| way.pts.iter().copied())
        .map(Vec2::from_array)
        .filter(|p| p.distance(hero_streets[0]) < 378.0)
        .collect();
    let poi_tags = ["mall", "hotel", "bar", "pub", "restaurant", "cafe"];
    for (index, building) in geo.buildings.iter().enumerate() {
        let mut pts: Vec<_> = building.pts.iter().copied().map(Vec2::from_array).collect();
        if pts.first() == pts.last() {
            pts.pop();
        }
        pts.dedup();
        if pts.len() < 3 {
            continue;
        }
        if area(&pts) < 0.0 {
            pts.reverse();
        }
        let (min, max) = bounds(&pts);
        let center = (min + max) * 0.5;
        let nearby = world.road_near(center, false);
        let kind = building.kind.as_str();
        let church = matches!(kind, "church" | "cathedral" | "chapel" | "monastery");
        let mapped_poi = geo.pois.iter().find(|poi| {
            poi_tags.contains(&poi.kind.as_str())
                && !used.contains(&poi.id)
                && Vec2::from_array(poi.pt).distance(center) <= (max - min).length() * 0.6
                && point_inside(Vec2::from_array(poi.pt), &pts)
        });
        let name = building
            .name
            .as_deref()
            .or_else(|| mapped_poi.map(|p| p.name.as_str()));
        let mall = mapped_poi.is_some_and(|p| p.kind == "mall") || building.id == 167167782;
        let home = matches!(kind, "house" | "residential" | "apartments" | "yes");
        let frontage = entry(&pts, world);
        let interior = if mall {
            Some(InteriorKind::Mall)
        } else if kind == "hotel" || mapped_poi.is_some_and(|p| p.kind == "hotel") {
            Some(InteriorKind::Hotel)
        } else if mapped_poi
            .is_some_and(|p| matches!(p.kind.as_str(), "restaurant" | "cafe" | "pub" | "bar"))
        {
            Some(InteriorKind::Bar)
        } else if home
            && (max - min).min_element() > 5.0
            && (max - min).max_element() < 32.0
            && building.id % 11 == 0
        {
            Some(InteriorKind::Home)
        } else {
            None
        };
        let portal = interior
            .zip(frontage)
            .filter(|(kind, (_, distance, _, _))| {
                (*distance < 13.0 || *kind == InteriorKind::Mall)
                    && (*kind != InteriorKind::Home || portals.len() < 120)
            });
        let coastal_detail = !mall
            && !church
            && kind != "industrial"
            && kind != "construction"
            && (nearby.is_some_and(|(_, distance, _)| distance < 32.0)
                && hero_streets.iter().any(|p| p.distance(center) < 194.0)
                || center.distance(old_town) < 120.0);
        let mut heights = Rng::new(building.id);
        let regional_floors = if church || mall {
            3.0
        } else if center.distance(old_town) < 380.0 {
            4.0
        } else if coastal_detail {
            *heights.pick(&[1.0, 2.0, 2.0, 2.0, 3.0, 3.0])
        } else {
            2.0
        };
        let floors = building
            .levels
            .unwrap_or(regional_floors)
            .round()
            .clamp(1.0, 11.0) as usize;
        let bottom = pts
            .iter()
            .map(|p| world.height(p.x, p.y))
            .fold(f32::INFINITY, f32::min)
            - 0.33;
        let base = portal
            .map_or_else(
                || world.height(center.x, center.y).max(0.7),
                |(_, (_, _, p, _))| world.height(p.x, p.y),
            )
            .max(0.55);
        let top = base
            + building
                .height
                .unwrap_or_else(|| {
                    floors as f32
                        * if coastal_detail {
                            heights.range(2.65, 3.25)
                        } else {
                            2.9
                        }
                })
                .clamp(2.6, 44.0);
        let front_edge = frontage.map(|(edge, _, _, _)| edge);
        let detail = church
            || mall
            || portal.is_some()
            || (nearby.is_some_and(|(_, distance, _)| distance < 20.0)
                && (index % 3 == 0 || hero_streets.iter().any(|p| p.distance(center) < 320.0)))
            || center.distance(old_town) < 475.0;
        if coastal_detail {
            let entrance_grade = frontage.map(|(_, _, p, _)| world.height(p.x, p.y));
            architecture::build(
                &mut content.opaque,
                &mut life,
                &mut detailed_roofs,
                architecture::BuildingShell {
                    id: building.id,
                    pts: &pts,
                    base,
                    bottom,
                    top,
                    floors,
                    front: front_edge,
                    entrance_grade,
                    detailed_tiles: (center.distance(hero_streets[0]) < 113.0
                        || center.distance(markov_north) < 72.0)
                        && nearby.is_some_and(|(_, distance, _)| distance < 22.0),
                },
            );
        } else {
            facade(
                &mut content.opaque,
                building,
                &pts,
                bottom,
                top,
                floors,
                detail,
                church,
                mall,
                front_edge,
            );
        }
        if let Some((kind, (_, _, p, out))) = portal {
            if let Some(poi) = mapped_poi {
                used.insert(poi.id.clone());
            }
            let threshold = at(p, world.height(p.x, p.y));
            let display = name.filter(|s| !s.trim().is_empty()).unwrap_or(match kind {
                InteriorKind::Home => "Stone house",
                InteriorKind::Bar => "Waterfront café",
                InteriorKind::Hotel => "Guesthouse",
                InteriorKind::Mall => "Shopping Centre Kamelija",
            });
            portals.push(InteriorPortal {
                source_id: building.id,
                name: display.into(),
                kind,
                threshold,
                facing: out.x.atan2(out.y),
            });
            if !mall {
                life.push(Anchor::new(
                    Kind::Doorstep,
                    threshold + at(Vec2::new(out.y, -out.x) * 0.95, 0.0),
                    at(out, 0.0),
                    Vec3::ONE,
                    building.id,
                ));
            }
        }
        world.add_solid(Solid { pts, bottom, top });
    }
    append_walls(geo, world, &mut content.opaque);
    let edge_count = world.edges.len();
    append_shore(geo, world, &mut content.opaque);
    for i in 0..edge_count {
        let edge = world.edges[i];
        append_track(&mut roads, edge);
        if !verge::append(
            world,
            &mut content.opaque,
            &mut life,
            edge,
            hero_streets[0],
            &markov_trace,
        ) {
            append_verge(world, &mut content.opaque, edge);
        }
    }
    portals.retain(|portal| !world.blocked(portal.threshold, 0.33));
    content
        .instanced
        .extend(crate::townlife::populate(&life, &mut content.opaque));
    content
        .instanced
        .extend(crate::rooftile::tile_sets(&detailed_roofs));
    content.instanced.extend(plant(geo, world));
    content.instanced.extend(moor(geo, world));
    let atlas = crate::vegetation::foliage_atlas();
    (
        Scene {
            layout,
            content,
            roads,
            inland_water: Mesh::new(),
            atlas,
        },
        portals,
    )
}

fn area(pts: &[Vec2]) -> f32 {
    let origin = pts[0];
    pts.iter()
        .copied()
        .zip(pts.iter().copied().cycle().skip(1))
        .map(|(a, b)| (a - origin).perp_dot(b - origin))
        .sum::<f32>()
        * 0.5
}

fn entry(pts: &[Vec2], world: &BayWorld) -> Option<(usize, f32, Vec2, Vec2)> {
    pts.iter()
        .copied()
        .zip(pts.iter().copied().cycle().skip(1))
        .enumerate()
        .filter_map(|(i, (a, b))| {
            let dir = (b - a).normalize_or_zero();
            if a.distance_squared(b) < 4.0 {
                return None;
            }
            let out = Vec2::new(dir.y, -dir.x);
            let p = a.lerp(b, 0.5) + out * 0.92;
            let (edge, distance, t) = world.road_near(p, false)?;
            if (xz(edge.a.lerp(edge.b, t)) - p).dot(out) < -0.6 {
                return None;
            }
            (!point_inside(p, pts) && !world.blocked(at(p, world.height(p.x, p.y)), 0.37))
                .then_some((i, distance, p, out))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

fn face(mesh: &mut Mesh, p: [Vec3; 4], paint: Paint) {
    mesh.quad_metric(p, &paint);
}

fn vertical(mesh: &mut Mesh, a: Vec2, b: Vec2, low: f32, high: f32, paint: Paint) {
    face(
        mesh,
        [at(b, low), at(a, low), at(a, high), at(b, high)],
        paint,
    );
}

#[allow(clippy::too_many_arguments)]
fn facade(
    mesh: &mut Mesh,
    building: &Building,
    pts: &[Vec2],
    bottom: f32,
    top: f32,
    floors: usize,
    detail: bool,
    church: bool,
    mall: bool,
    front: Option<usize>,
) {
    let mut rng = Rng::new(building.id);
    let tint = rng.range(0.75, 1.08);
    let stone = wall_paint(
        Paint::new(mat::ASHLAR, [0.89 * tint, 0.87 * tint, 0.79 * tint]),
        bottom + 0.33,
        top,
    );
    let concrete = Paint::new(mat::CONCRETE, [0.53, 0.55, 0.56]);
    let trim = Paint::new(mat::DRESSED_STONE, [0.92, 0.88, 0.79]);
    let glass = Paint::new(
        mat::GLASS_DARK,
        if mall {
            [0.37, 0.49, 0.56]
        } else {
            [0.18, 0.22, 0.24]
        },
    );
    let shutter = Paint::new(
        mat::LOUVRE,
        if building.id % 3 == 0 {
            [0.12, 0.22, 0.20]
        } else {
            [0.29, 0.34, 0.28]
        },
    );
    let wall = if mall { concrete } else { stone };
    for (idx, (a, b)) in pts
        .iter()
        .copied()
        .zip(pts.iter().copied().cycle().skip(1))
        .enumerate()
    {
        let n = if detail {
            ((a.distance(b) / if church { 4.0 } else { 3.2 }).floor() as usize).clamp(1, 18)
        } else {
            1
        };
        let out = Vec2::new(b.y - a.y, a.x - b.x).normalize_or_zero();
        vertical(mesh, a, b, bottom, top, wall);
        if !detail || a.distance(b) < 1.75 {
            continue;
        }
        let floor_h = ((top - bottom) / floors as f32).min(4.6);
        for floor in 0..floors {
            let base = top - (floors - floor) as f32 * floor_h;
            for k in 0..n {
                if floor == 0 && (Some(idx) == front || mall) && k == n / 2 {
                    let mid = a.lerp(b, 0.5);
                    let d = (b - a).normalize();
                    let w = if mall { 1.85 } else { 0.52 };
                    let door = if mall {
                        glass
                    } else {
                        Paint::new(mat::WOOD_PLANK, [0.31, 0.22, 0.15])
                    };
                    vertical(
                        mesh,
                        mid - d * w + out * 0.044,
                        mid + d * w + out * 0.044,
                        base + 0.12,
                        (base + 2.27).min(top - 0.1),
                        door,
                    );
                    vertical(
                        mesh,
                        mid - d * (w + 0.11) + out * 0.028,
                        mid + d * (w + 0.11) + out * 0.028,
                        base + 0.05,
                        (base + 2.40).min(top),
                        trim,
                    );
                    continue;
                }
                let t = (k as f32 + 0.5) / n as f32;
                let mid = a.lerp(b, t);
                let d = (b - a).normalize();
                let w = if mall {
                    0.95
                } else if church {
                    0.33
                } else {
                    0.39
                };
                let low = base + floor_h * 0.31;
                let high = base + floor_h * 0.80;
                let add = |mesh: &mut Mesh, low: f32, high: f32, out_m: f32, half: f32, paint| {
                    vertical(
                        mesh,
                        mid - d * half + out * out_m,
                        mid + d * half + out * out_m,
                        low,
                        high,
                        paint,
                    );
                };
                add(mesh, low - 0.10, high + 0.12, 0.022, w + 0.12, trim);
                add(mesh, low, high, 0.041, w, glass);
                let ledge = [mid - d * (w + 0.13), mid + d * (w + 0.13)];
                face(
                    mesh,
                    [
                        at(ledge[0], low),
                        at(ledge[1], low),
                        at(ledge[1] + out * 0.18, low),
                        at(ledge[0] + out * 0.18, low),
                    ],
                    trim,
                );
                if !mall && !church {
                    for side in [-1.0, 1.0] {
                        let pivot = mid + d * w * side + out * 0.06;
                        let end = pivot + d * 0.24 * side + out * 0.08;
                        let [p, q] = if side > 0.0 {
                            [pivot, end]
                        } else {
                            [end, pivot]
                        };
                        vertical(mesh, p, q, low, high, shutter);
                    }
                }
            }
        }
        vertical(mesh, a + out * 0.03, b + out * 0.03, top - 0.22, top, trim);
    }
    roof(mesh, pts, top, tint, mall, church);
}

fn roof(mesh: &mut Mesh, pts: &[Vec2], y: f32, tint: f32, flat: bool, church: bool) {
    let roof = if flat {
        Paint::new(mat::CONCRETE, [0.64, 0.65, 0.63])
    } else {
        Paint::new(mat::ROOF_TILE, [0.86 * tint, 0.64 * tint, 0.52 * tint])
    };
    let mut remaining: Vec<_> = (0..pts.len()).collect();
    let center = pts.iter().copied().sum::<Vec2>() / pts.len() as f32;
    let convex = (0..pts.len()).all(|i| {
        (pts[i] - pts[(i + pts.len() - 1) % pts.len()]).perp_dot(pts[(i + 1) % pts.len()] - pts[i])
            >= -0.01
    });
    if !flat && convex {
        let (min, max) = bounds(pts);
        let rise = ((max - min).min_element() * if church { 0.34 } else { 0.20 }).clamp(0.45, 4.2);
        for (a, b) in pts.iter().copied().zip(pts.iter().copied().cycle().skip(1)) {
            triangle(mesh, [at(b, y), at(a, y), at(center, y + rise)], roof);
        }
        return;
    }
    while remaining.len() >= 3 {
        let cut = (0..remaining.len()).find_map(|i| {
            let prev = (i + remaining.len() - 1) % remaining.len();
            let next = (i + 1) % remaining.len();
            let [a, b, c] = [
                pts[remaining[prev]],
                pts[remaining[i]],
                pts[remaining[next]],
            ];
            if (b - a).perp_dot(c - b) <= 0.001
                || remaining.iter().enumerate().any(|(j, k)| {
                    j != prev && j != i && j != next && point_inside(pts[*k], &[a, b, c])
                })
            {
                return None;
            }
            Some((i, [at(c, y), at(b, y), at(a, y)]))
        });
        let Some((i, tri)) = cut else { break };
        triangle(mesh, tri, roof);
        remaining.remove(i);
    }
}

fn triangle(mesh: &mut Mesh, p: [Vec3; 3], paint: Paint) {
    let normal = (p[1] - p[0]).cross(p[2] - p[0]);
    let long = (p[1] - p[0]).normalize_or(Vec3::X);
    let slope = normal.normalize_or(Vec3::Y).cross(long);
    let [a, b, c] = p.map(|q| {
        let delta = q - p[0];
        mesh.vertex(
            q,
            normal,
            Vec2::new(delta.dot(long), delta.dot(slope)),
            &paint,
        )
    });
    mesh.tri(a, b, c);
}

fn append_track(mesh: &mut Mesh, edge: Edge) {
    let direction = (xz(edge.b) - xz(edge.a)).normalize_or(Vec2::Y);
    let across = Vec2::new(direction.y, -direction.x);
    let point = |t, u| {
        let offset = edge.width(t) * u;
        let p = xz(edge.a.lerp(edge.b, t)) + across * offset;
        at(p, edge.grade(t, offset) + 0.012)
    };
    let asphalt = matches!(edge.kind, Track::Lane | Track::Asphalt);
    if asphalt {
        let fractions = [-1.0, -0.76, 0.0, 0.76, 1.0];
        let mut profile = [[0_u32; 5]; 2];
        for (end, row) in profile.iter_mut().enumerate() {
            let t = end as f32;
            for (i, u) in fractions.into_iter().enumerate() {
                let slope = ((edge.b.y - edge.a.y) / xz(edge.b).distance(xz(edge.a)).max(0.01))
                    .clamp(-3.0, 3.0);
                let n = Vec3::Y - at(direction, 0.0) * slope + at(across, 0.0) * (0.04 * u);
                let wear = (0.18 + 0.61_f32 * u.abs()).min(1.0);
                let paint = Paint::new(mat::KOTOR_ASPHALT, [wear, 0.98, 0.94]).aux(u.abs().powi(8));
                row[i] = mesh.vertex(
                    point(t, u),
                    n,
                    Vec2::new(edge.width(t) * u, edge.station(t)),
                    &paint,
                );
            }
        }
        for i in 0..4 {
            mesh.quad_idx(
                profile[0][i],
                profile[1][i],
                profile[1][i + 1],
                profile[0][i + 1],
            );
        }
        if edge.tunnel {
            let lining = Paint::new(mat::CONCRETE, [0.38, 0.40, 0.40]);
            let mut last: Option<[Vec3; 2]> = None;
            for i in 0..=8 {
                let angle = std::f32::consts::PI * i as f32 / 8.0;
                let q =
                    |t: f32| point(t, angle.cos() * 1.04) + Vec3::Y * (0.14 + angle.sin() * 4.65);
                let next = [q(0.0), q(1.0)];
                if let Some([a, b]) = last {
                    face(mesh, [a, b, next[1], next[0]], lining);
                }
                last = Some(next);
            }
        }
    } else {
        let paint = match edge.kind {
            Track::Steps | Track::Paving => Paint::new(mat::COBBLE, [0.73, 0.70, 0.62]),
            Track::Pier => Paint::new(mat::WOOD_PLANK, [0.62, 0.56, 0.47]),
            _ => Paint::new(mat::ROCK, [0.72, 0.67, 0.52]),
        };
        face(
            mesh,
            [
                point(0.0, -1.0),
                point(1.0, -1.0),
                point(1.0, 1.0),
                point(0.0, 1.0),
            ],
            paint,
        );
        if edge.kind == Track::Steps && (edge.a.y - edge.b.y).abs() > 0.20 {
            let n = ((edge.a.y - edge.b.y).abs() / 0.14).ceil() as usize;
            let nose = Paint::new(mat::DRESSED_STONE, [0.75, 0.73, 0.66]);
            for i in 0..n {
                let t = i as f32 / n as f32;
                let [a, b] = [point(t, -1.07), point(t, 1.07)];
                face(
                    mesh,
                    [
                        a - Vec3::Y * 0.12,
                        b - Vec3::Y * 0.12,
                        b + Vec3::Y * 0.06,
                        a + Vec3::Y * 0.06,
                    ],
                    nose,
                );
            }
        }
    }
    if edge.bridge || edge.kind == Track::Pier {
        let trim = Paint::new(mat::DRESSED_STONE, [0.77, 0.74, 0.66]);
        for side in [-1.0, 1.0] {
            let [a, b] = [point(0.0, side), point(1.0, side)];
            face(
                mesh,
                [
                    a - Vec3::Y * 1.7,
                    b - Vec3::Y * 1.7,
                    b + Vec3::Y * 0.25,
                    a + Vec3::Y * 0.25,
                ],
                trim,
            );
        }
    }
}

fn append_verge(world: &BayWorld, mesh: &mut Mesh, edge: Edge) {
    if edge.kind != Track::Lane || edge.bridge || edge.tunnel || edge.a.y.max(edge.b.y) > 34.0 {
        return;
    }
    let fwd = (xz(edge.b) - xz(edge.a)).normalize_or(Vec2::Y);
    let across = Vec2::new(fwd.y, -fwd.x);
    let stone = Paint::new(mat::KOTOR_LIMESTONE, [0.66, 0.64, 0.55]).aux(0.64);
    let gravel = Paint::new(mat::ROCK, [0.52, 0.49, 0.42]);
    for side in [-1.0, 1.0] {
        let side_point = |t: f32| {
            let offset = edge.width(t) * side;
            let p = xz(edge.a.lerp(edge.b, t)) + across * offset;
            at(p, edge.grade(t, offset) + 0.012)
        };
        let rim = [side_point(0.0), side_point(1.0)];
        let ragged = |p: Vec3| {
            let wave = 0.55 + 0.22 * (p.x * 0.34 + p.z * 0.62).sin();
            let q = xz(p) + across * side * wave;
            at(q, world.bare_height(q).max(p.y - 0.23) + 0.025)
        };
        let outside = rim.map(ragged);
        let faces = if side < 0.0 {
            [outside[0], outside[1], rim[1], rim[0]]
        } else {
            [rim[0], rim[1], outside[1], outside[0]]
        };
        face(mesh, faces, gravel);
        let tall = (outside[0].y - rim[0].y).max(outside[1].y - rim[1].y);
        if tall > 0.20 {
            let cap = [
                at(xz(rim[0]), rim[0].y + 0.17),
                at(xz(rim[1]), rim[1].y + 0.17),
            ];
            face(mesh, [rim[0], rim[1], cap[1], cap[0]], stone);
            face(mesh, [rim[1], rim[0], cap[0], cap[1]], stone);
        }
    }
}

fn append_walls(geo: &Geography, world: &mut BayWorld, mesh: &mut Mesh) {
    for wall in &geo.walls {
        let prominent = matches!(
            wall.kind.as_str(),
            "fortification" | "city_wall" | "castle_wall"
        );
        for pair in wall.pts.windows(2) {
            let [a, b] = pair else { continue };
            let (a, b) = (Vec2::from_array(*a), Vec2::from_array(*b));
            let length = a.distance(b);
            if length < 0.15 {
                continue;
            }
            let sections = (length / 5.5).ceil() as usize;
            let dir = (b - a) / length;
            let side = Vec2::new(dir.y, -dir.x) * if prominent { 0.64 } else { 0.24 };
            for section in 0..sections {
                let lo = a.lerp(b, section as f32 / sections as f32);
                let hi = a.lerp(b, (section + 1) as f32 / sections as f32);
                let mid = (lo + hi) * 0.5;
                let bottom = world.bare_height(lo).min(world.bare_height(hi)).max(0.1) - 0.3;
                let ground = world.bare_height(mid).max(0.2);
                let h = if prominent {
                    if ground < 15.0 { 5.3 } else { 2.1 }
                } else {
                    0.95
                };
                if world
                    .road_near(mid, false)
                    .is_some_and(|(e, d, t)| d < e.width(t) * 0.65)
                {
                    continue;
                }
                let top = ground + h;
                let tint = wall_paint(
                    Paint::new(mat::KOTOR_LIMESTONE, [0.82, 0.79, 0.70]),
                    ground,
                    top,
                );
                vertical(mesh, lo + side, hi + side, bottom, top, tint);
                vertical(mesh, hi - side, lo - side, bottom, top, tint);
                let pts = vec![lo + side, lo - side, hi - side, hi + side];
                let cap = Paint::new(mat::DRESSED_STONE, [0.76, 0.73, 0.66]);
                face(
                    mesh,
                    [
                        at(hi + side, top),
                        at(hi - side, top),
                        at(lo - side, top),
                        at(lo + side, top),
                    ],
                    cap,
                );
                world.add_solid(Solid { pts, bottom, top });
            }
        }
    }
}

fn append_shore(geo: &Geography, world: &BayWorld, mesh: &mut Mesh) {
    for line in &geo.shoreline {
        for pair in line.windows(2) {
            let (a, b) = (Vec2::from_array(pair[0]), Vec2::from_array(pair[1]));
            let direction = (b - a).normalize_or_zero();
            let land = Vec2::new(direction.y, -direction.x);
            let pieces = (a.distance(b) / 12.0).ceil() as usize;
            for i in 0..pieces {
                let lo = a.lerp(b, i as f32 / pieces as f32);
                let hi = a.lerp(b, (i + 1) as f32 / pieces as f32);
                let mid = (lo + hi) * 0.5;
                let dock = world
                    .road_near(mid, false)
                    .is_some_and(|(e, d, _)| !e.bridge && d < 13.0);
                let edge_h = if dock { 0.76 } else { 0.20 };
                let inner = if dock { 3.4 } else { 4.8 };
                let h = |p: Vec2| world.bare_height(p).max(edge_h + 0.04);
                let paint = if dock {
                    wall_paint(
                        Paint::new(mat::KOTOR_LIMESTONE, [0.69, 0.66, 0.58]),
                        0.05,
                        edge_h,
                    )
                } else {
                    Paint::new(mat::ROCK, [0.68, 0.66, 0.57])
                };
                vertical(mesh, lo, hi, -1.6, edge_h, paint);
                face(
                    mesh,
                    [
                        at(hi, edge_h),
                        at(lo, edge_h),
                        at(lo + land * inner, h(lo + land * inner)),
                        at(hi + land * inner, h(hi + land * inner)),
                    ],
                    paint,
                );
            }
        }
    }
}

fn plant(geo: &Geography, world: &BayWorld) -> Vec<InstancedSet> {
    let mut sets = crate::vegetation::bay_plant_prototypes();
    let (spall, spall_far) = crate::trees::split(crate::rocks::limestone(3));
    sets.push(InstancedSet {
        name: "bay-limestone-spall".into(),
        mesh: spall,
        far: spall_far,
        ..InstancedSet::default()
    });
    let mut rng = Rng::new(2_559_027);
    let bounds = geo.bounds;
    for z in (bounds[1] as i32..bounds[3] as i32).step_by(24) {
        for x in (bounds[0] as i32..bounds[2] as i32).step_by(24) {
            let p = Vec2::new(
                x as f32 + rng.range(0.0, 24.0),
                z as f32 + rng.range(0.0, 24.0),
            );
            let h = world.bare_height(p);
            if !(2.1..760.0).contains(&h) {
                continue;
            }
            let slope = (world.bare_height(p + Vec2::new(3.0, 2.0)) - h).abs();
            let road_distance = world.road_near(p, false).map(|(e, d, t)| d - e.width(t));
            if road_distance.is_some_and(|d| d < 1.5) || world.blocked(at(p, h), 1.7) {
                continue;
            }
            let chance = rng.range(0.0, 1.0);
            if chance > (0.16 - slope * 0.028).max(0.024) {
                continue;
            }
            let variant = if slope > 2.3 {
                4
            } else if road_distance.is_some() && h < 46.0 {
                if chance < 0.02 { 1 } else { 2 }
            } else if chance < 0.09 {
                0
            } else {
                3
            };
            let scale = if variant == 4 {
                rng.range(0.95, 2.7)
            } else {
                rng.range(0.65, 1.45)
            };
            sets[variant].instances.push(Instance::new(
                at(p, h - 0.03),
                rng.range(0.0, 6.28),
                scale,
            ));
        }
    }
    sets
}

fn moor(geo: &Geography, world: &BayWorld) -> Vec<InstancedSet> {
    let mut sets = crate::marine::bay_boat_prototypes();
    let mut occupied: Vec<Vec2> = Vec::new();
    for pier in &geo.piers {
        let Some((&a, &b)) = pier.pts.first().zip(pier.pts.last()) else {
            continue;
        };
        let a = Vec2::from_array(a);
        let b = Vec2::from_array(b);
        let length = a.distance(b);
        if !(9.0..90.0).contains(&length) {
            continue;
        }
        let along = (b - a) / length;
        let normal = Vec2::new(along.y, -along.x);
        for side in [-1.0, 1.0] {
            let p = a.lerp(b, 0.64) + normal * side * 4.5;
            if world.bare_height(p) > -1.4 || occupied.iter().any(|q| p.distance(*q) < 10.0) {
                continue;
            }
            let variant = (occupied.len() + pier.id as usize) % 3;
            let angle = (along.x * side).atan2(along.y * side);
            sets[variant]
                .instances
                .push(Instance::new(at(p, 0.0), angle, 1.0));
            occupied.push(p);
        }
    }
    for (lat, lon) in [(42.4248, 18.7671), (42.4371, 18.6917)] {
        let p = geo.project(lat, lon);
        if world.bare_height(p) < -3.0 {
            sets[3].instances.push(Instance::new(at(p, 0.0), 1.28, 1.0));
        }
    }
    sets
}
