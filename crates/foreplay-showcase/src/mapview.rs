//! CPU top-down preview of the layout (fast iteration without the GPU).

use crate::layout::{EXT_X, EXT_Z, Layout, RoadKind};
use crate::play::{game, world::IslandWorld};
use crate::scene::Scene;
use bevy_math::{Vec2, Vec3};
use foreplay_core::rollback::DeterministicStateHasher;
use foreplay_gameplay::{Surface, WorldQuery};
use serde::Serialize;
use std::path::Path;

const PROJECT_MAP_SCALE: f32 = 0.75;
const PLAYER_COLOR: [u8; 3] = [255, 246, 160];

fn pixel(point: Vec3, px: f32) -> [i32; 2] {
    [
        ((point.x + EXT_X) * px) as i32,
        ((point.z + EXT_Z) * px) as i32,
    ]
}

/// Shaded relief map, `px` pixels per metre (e.g. 0.75).
pub fn render_map(lay: &Layout, px: f32) -> image::RgbImage {
    render_layout(lay, px, None, None)
}

fn render_layout(
    lay: &Layout,
    px: f32,
    active_world: Option<&IslandWorld<'_>>,
    player_position: Option<Vec3>,
) -> image::RgbImage {
    let w = (2.0 * EXT_X * px) as u32;
    let h = (2.0 * EXT_Z * px) as u32;
    let mut img = image::RgbImage::new(w, h);
    let sun = Vec3::new(-0.5, 0.7, -0.4).normalize();
    for y in 0..h {
        for x in 0..w {
            let wx = x as f32 / px - EXT_X;
            let wz = y as f32 / px - EXT_Z;
            let hgt = lay.h(wx, wz);
            let n = lay.normal(wx, wz);
            let m = lay.masks(wx, wz);
            let shade = n.dot(sun).max(0.0) * 0.8 + 0.3;
            let mut c = if hgt < 0.0 {
                let d = (-hgt / 40.0).min(1.0);
                [0.25 - 0.2 * d, 0.75 - 0.5 * d, 0.8 - 0.3 * d]
            } else if hgt < 1.8 && lay.coast(wx, wz) < 0.05 {
                [0.9, 0.85, 0.65]
            } else if n.y < 0.6 {
                [0.35, 0.33, 0.32]
            } else {
                let f = m.forest;
                [0.35 - 0.2 * f, 0.6 - 0.25 * f, 0.25 - 0.1 * f]
            };
            if hgt < 0.0 {
                // nothing
            } else {
                for k in 0..3 {
                    c[k] *= shade;
                }
            }
            let mix = |c: &mut [f32; 3], t: [f32; 3], a: f32| {
                for k in 0..3 {
                    c[k] = c[k] * (1.0 - a) + t[k] * a;
                }
            };
            mix(&mut c, [0.15, 0.15, 0.16], m.road);
            mix(&mut c, [0.75, 0.68, 0.58], m.paved);
            mix(&mut c, [0.6, 0.48, 0.32], m.dirt);
            if let Some(world) = active_world
                && (world.road_top(wx, wz).is_some()
                    || lay.causeway.as_ref().is_some_and(|support| {
                        support
                            .crossing_at(Vec2::new(wx, wz), hgt, f32::INFINITY)
                            .is_some()
                    }))
            {
                match world.surface(wx, wz) {
                    Surface::Asphalt => c = [0.15, 0.15, 0.16],
                    Surface::Cobble => c = [0.75, 0.68, 0.58],
                    _ => {}
                }
            }
            img.put_pixel(
                x,
                y,
                image::Rgb(c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)),
            );
        }
    }
    // overlay features
    let mut dot = |p: Vec3, col: [u8; 3], r: i32| {
        let [cx, cy] = pixel(p, px);
        for dy in -r..=r {
            for dx in -r..=r {
                let (xx, yy) = (cx + dx, cy + dy);
                if xx >= 0 && yy >= 0 && (xx as u32) < w && (yy as u32) < h {
                    img.put_pixel(xx as u32, yy as u32, image::Rgb(col));
                }
            }
        }
    };
    for r in &lay.roads {
        if r.kind == RoadKind::Asphalt || r.kind == RoadKind::Lane {
            for p in &r.pts {
                dot(*p, [255, 255, 255], 0);
            }
        }
    }
    for k in 0..720 {
        dot(
            lay.tunnel.point(k as f32 / 720.0 * std::f32::consts::TAU),
            [120, 220, 255],
            1,
        );
    }
    for p in &lay.tunnel.spur {
        dot(*p, [120, 220, 255], 1);
    }
    for d in &lay.tunnel.domes {
        dot(*d, [200, 255, 255], 6);
    }
    for p in &lay.river {
        dot(*p, [60, 140, 220], 2);
    }
    for f in &lay.falls {
        dot(f.lip, [255, 255, 255], 3);
    }
    for p in &lay.town.wall {
        dot(*p, [200, 190, 170], 1);
    }
    dot(lay.town.church, [200, 60, 40], 5);
    for p in &lay.harbor.boardwalk {
        dot(*p, [150, 100, 50], 1);
    }
    for (a, b) in &lay.harbor.piers {
        for k in 0..20 {
            dot(a.lerp(*b, k as f32 / 19.0), [150, 100, 50], 1);
        }
    }
    dot(lay.bunker_door, [255, 120, 0], 4);
    dot(lay.lookout, [255, 0, 255], 4);
    dot(lay.spire, [255, 255, 0], 4);
    dot(lay.surf_beach, [255, 80, 80], 4);
    for (b, _, _) in &lay.bridges {
        dot(*b, [255, 0, 0], 3);
    }
    if let Some(position) = player_position {
        dot(position, [26, 35, 45], 4);
        dot(position, PLAYER_COLOR, 2);
    }
    img
}

#[derive(Serialize)]
struct Marker {
    id: String,
    position_xyz_m: [f32; 3],
    pixel_xy: [i32; 2],
}

impl Marker {
    fn new(id: impl Into<String>, position: Vec3) -> Self {
        Self {
            id: id.into(),
            position_xyz_m: position.to_array(),
            pixel_xy: pixel(position, PROJECT_MAP_SCALE),
        }
    }
}

#[derive(Serialize)]
struct MapReceipt {
    format_version: u32,
    level: &'static str,
    size_px: [u32; 2],
    origin_xz_m: [f32; 2],
    pixels_per_metre: f32,
    road_provider: &'static str,
    road_mesh_revision: String,
    road_triangles: usize,
    causeway_bridge_deck_triangles: usize,
    causeway_bridge_approach_triangles: usize,
    landmarks: Vec<Marker>,
    routes: Vec<Route>,
    named_spawns: Vec<Marker>,
    player_start: Option<Marker>,
}

#[derive(Serialize)]
struct Route {
    id: String,
    closed: bool,
    centreline_xyz_m: Vec<[f32; 3]>,
}

fn project_map(scene: &Scene, player_position: Option<Vec3>) -> (image::RgbImage, MapReceipt) {
    let lay = &scene.layout;
    let active_roads = lay.causeway.is_some();
    let world = active_roads.then(|| IslandWorld::new(lay));
    let map = render_layout(lay, PROJECT_MAP_SCALE, world.as_ref(), player_position);

    let mut road_revision = DeterministicStateHasher::new();
    for vertex in &scene.roads.vertices {
        for coordinate in vertex.pos {
            road_revision.write_f64(f64::from(coordinate));
        }
        road_revision.write_u64(u64::from(vertex.mat));
    }
    for &index in &scene.roads.indices {
        road_revision.write_u64(u64::from(index));
    }

    let mut landmarks = [
        ("town-plaza", lay.town.plaza),
        ("church", lay.town.church),
        ("harbor-plaza", lay.harbor.plaza),
        ("lookout", lay.lookout),
        ("bunker-door", lay.bunker_door),
        ("spire", lay.spire),
        ("surf-beach", lay.surf_beach),
        ("lake", lay.lake_center),
        ("plunge-pool", lay.pool_center),
    ]
    .into_iter()
    .map(|(id, position)| Marker::new(id, position))
    .collect::<Vec<_>>();
    for (index, fall) in lay.falls.iter().enumerate() {
        landmarks.push(Marker::new(format!("falls-{index}"), fall.lip));
    }
    for (index, &(mut position, _, _)) in lay.bridges.iter().enumerate() {
        if let Some((height, _)) = lay.causeway.as_ref().and_then(|support| {
            support.crossing_at(
                Vec2::new(position.x, position.z),
                lay.h(position.x, position.z),
                f32::INFINITY,
            )
        }) {
            position.y = height;
        }
        landmarks.push(Marker::new(format!("bridge-{index}"), position));
    }
    for (index, &position) in lay.tunnel.domes.iter().enumerate() {
        landmarks.push(Marker::new(format!("tunnel-dome-{index}"), position));
    }
    if let Some(ford) = &lay.ford {
        landmarks.push(Marker::new("ford", ford.centre));
    }

    let route_points = |points: &[Vec3]| points.iter().map(|point| point.to_array()).collect();
    let mut routes = lay
        .roads
        .iter()
        .enumerate()
        .map(|(index, road)| Route {
            id: if road.kind == RoadKind::Asphalt {
                "ring-road".into()
            } else {
                format!("road-{index}")
            },
            closed: road.closed,
            centreline_xyz_m: route_points(&road.pts),
        })
        .collect::<Vec<_>>();
    for (id, points) in [
        ("river", lay.river.as_slice()),
        ("harbor-boardwalk", lay.harbor.boardwalk.as_slice()),
        ("tunnel-spur", lay.tunnel.spur.as_slice()),
        ("rock-crawl", lay.crawl_trail.as_slice()),
    ] {
        routes.push(Route {
            id: id.into(),
            closed: false,
            centreline_xyz_m: route_points(points),
        });
    }
    if let Some(ford) = &lay.ford {
        routes.push(Route {
            id: "ford".into(),
            closed: false,
            centreline_xyz_m: route_points(&ford.track),
        });
    }

    let (_, bridge_deck_triangles, bridge_approach_triangles) = lay
        .causeway
        .as_ref()
        .map_or((0, 0, 0), |support| support.triangle_counts());
    let receipt = MapReceipt {
        format_version: 1,
        level: "fernbank-island",
        size_px: [map.width(), map.height()],
        origin_xz_m: [-EXT_X, -EXT_Z],
        pixels_per_metre: PROJECT_MAP_SCALE,
        road_provider: if active_roads {
            "causeway"
        } else {
            "legacy-road-ribbons"
        },
        road_mesh_revision: format!("{:016x}", road_revision.finish()),
        road_triangles: scene.roads.triangle_count(),
        causeway_bridge_deck_triangles: bridge_deck_triangles,
        causeway_bridge_approach_triangles: bridge_approach_triangles,
        landmarks,
        routes,
        named_spawns: game::SPAWNS
            .iter()
            .filter_map(|id| game::spawn_point(lay, id).map(|(p, _)| Marker::new(*id, p)))
            .collect(),
        player_start: player_position.map(|p| Marker::new("player-start", p)),
    };
    (map, receipt)
}

/// Export the scene's relief PNG and a neighboring `<file>.png.json` map receipt.
pub(crate) fn export_project_map(
    scene: &Scene,
    path: &Path,
    player_position: Option<Vec3>,
) -> Result<(), String> {
    if path
        .extension()
        .is_none_or(|ext| !ext.eq_ignore_ascii_case("png"))
    {
        return Err(format!(
            "map output must be a .png path: {}",
            path.display()
        ));
    }
    let mut receipt_path = path.as_os_str().to_os_string();
    receipt_path.push(".json");
    let receipt_path = std::path::PathBuf::from(receipt_path);

    let (map, receipt) = project_map(scene, player_position);
    let metadata = serde_json::to_vec(&receipt).map_err(|error| error.to_string())?;
    map.save_with_format(path, image::ImageFormat::Png)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    std::fs::write(&receipt_path, metadata)
        .map_err(|error| format!("{}: {error}", receipt_path.display()))?;
    eprintln!(
        "[map] wrote {} and {}",
        path.display(),
        receipt_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::SceneSystems;

    #[test]
    fn project_map_matches_live_landmarks_and_causeway_route() {
        let scene = Scene::build_with(SceneSystems {
            causeway: true,
            ..Default::default()
        });
        let lay = &scene.layout;
        let player = game::spawn_point(lay, "harbor").unwrap().0;
        let (map, receipt) = project_map(&scene, Some(player));
        assert_eq!(receipt.road_provider, "causeway");
        assert_eq!(receipt.road_triangles, scene.roads.triangle_count());
        assert_eq!(
            receipt.causeway_bridge_deck_triangles,
            lay.bridges.len() * 2
        );

        let color_at = |[x, y]: [i32; 2]| map.get_pixel(x as u32, y as u32).0;
        let marker = receipt.player_start.unwrap();
        assert_eq!(marker.position_xyz_m, player.to_array());
        assert_eq!(color_at(marker.pixel_xy), PLAYER_COLOR);
        let church = receipt
            .landmarks
            .iter()
            .find(|marker| marker.id == "church")
            .unwrap();
        assert_eq!(church.position_xyz_m, lay.town.church.to_array());
        assert_eq!(color_at(church.pixel_xy), [200, 60, 40]);
        let bridge = receipt
            .landmarks
            .iter()
            .find(|marker| marker.id == "bridge-0")
            .unwrap();
        assert_eq!(color_at(bridge.pixel_xy), [255, 0, 0]);
        let fall = receipt
            .landmarks
            .iter()
            .find(|marker| marker.id == "falls-0")
            .unwrap();
        assert_eq!(fall.position_xyz_m, lay.falls[0].lip.to_array());
        assert_eq!(color_at(fall.pixel_xy), [255, 255, 255]);

        let route = receipt
            .routes
            .iter()
            .find(|route| route.id == "ring-road")
            .unwrap();
        let world = IslandWorld::new(lay);
        let bridge_center = lay.bridges[0].0;
        let start = bridge_center + Vec3::Y;
        let bridge_height = world.ground_below(start);
        assert!(bridge_height > lay.h(start.x, start.z) + 1.0);
        assert_eq!(bridge.position_xyz_m, [start.x, bridge_height, start.z]);
        let ring = lay
            .roads
            .iter()
            .find(|road| road.kind == RoadKind::Asphalt)
            .unwrap();
        assert_eq!(route.centreline_xyz_m.len(), ring.pts.len());
        assert!(route.closed);
        let supported = route
            .centreline_xyz_m
            .iter()
            .zip(&ring.pts)
            .filter(|(saved, point)| {
                assert_eq!(**saved, point.to_array());
                world.road_top(point.x, point.z).is_some()
                    && color_at(pixel(**point, PROJECT_MAP_SCALE)) == [255, 255, 255]
            })
            .count();
        assert!(supported > route.centreline_xyz_m.len() / 2);
        // Compare lane shading with the preview that paints uncooked terrain masks.
        let legacy = render_map(lay, PROJECT_MAP_SCALE);
        assert!(map.enumerate_pixels().any(|(x, y, color)| {
            let wx = x as f32 / PROJECT_MAP_SCALE - EXT_X;
            let wz = y as f32 / PROJECT_MAP_SCALE - EXT_Z;
            *color == image::Rgb([38, 38, 40])
                && *color != *legacy.get_pixel(x, y)
                && world.road_top(wx, wz).is_some()
                && world.surface(wx, wz) == Surface::Asphalt
        }));
    }
}
