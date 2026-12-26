//! Native Kotor encounter art. The close visual street shares its station and
//! cross-section samples with the wheel queries. The background is authored
//! look development pending a georeferenced Vrmac terrain import.

use crate::kotor_street::{ENCOUNTER_STATION, KotorStreet, POCKET_STATION, SECOND_POCKET_STATION};
use crate::layout::Layout;
use crate::mesh::{Instance, InstancedSet, Mesh, Paint, Rng, mat, wall_paint};
use crate::noise::{fbm, ridged, smoothstep};
use crate::scene::Scene;
use crate::town::{DistrictLot, HouseVariant, build_district};
use crate::townlife::{Anchor, Kind};
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::WorldQuery;

const TERRAIN_SAMPLE_STEP: usize = 8;
const VERGE_REACH: f32 = 3.6;
const TERRAIN_UNDERLAY: f32 = 0.34;

pub fn build(street: &KotorStreet) -> Scene {
    build_scene(street, false)
}

pub(crate) fn build_film(street: &KotorStreet) -> Scene {
    build_scene(street, true)
}

fn build_scene(street: &KotorStreet, film: bool) -> Scene {
    let lots = waterfront_lots(street);
    let mut layout = build_layout(street, &lots);
    if film {
        layout.film_materials = Some(crate::kotor_assets::asset_root().join("film-materials"));
    }
    if std::env::var("FP_KOTOR_NATIVE_ROCK").as_deref() != Ok("1") {
        layout.fitted_rock = Some(crate::kotor_assets::asset_root().join("materials"));
    }
    let harbor = street.point(ENCOUNTER_STATION, 35.0);
    layout.harbor.bay_center = harbor;
    layout.surf_beach = Vec3::new(-4_000.0, 0.0, -4_000.0);
    layout.surf_dir = Vec2::X;
    layout.cascade.edge_z = -5_000.0;
    layout.cave.foot = Vec2::splat(-5_000.0);

    let lanes = [(
        (0..=90)
            .map(|i| xz(street.point(street.length() * i as f32 / 90.0, 0.0)))
            .collect(),
        2.1,
    )];
    let mut district = build_district(&layout, &lots, &lanes);
    road_furniture(
        street,
        &mut district.content.opaque,
        &mut district.life,
        film,
    );
    district.content.instanced.extend(crate::townlife::populate(
        &district.life,
        &mut district.content.opaque,
    ));
    district.content.instanced.extend(roadside_stones(street));
    append_bay_skyline(street, &mut district.content.opaque);

    Scene {
        layout,
        content: district.content,
        roads: road_ribbon(street, film),
        inland_water: Mesh::new(),
        atlas: crate::vegetation::foliage_atlas(),
    }
}

fn xz(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

fn build_layout(street: &KotorStreet, lots: &[DistrictLot]) -> Layout {
    let pads: Vec<_> = lots.iter().map(|lot| LotPad::new(street, lot)).collect();
    let mut layout = Layout::blank();
    let mut samples = Vec::new();
    let (nx, nz) = (layout.height.nx, layout.height.nz);
    let cols = (nx - 1).div_ceil(TERRAIN_SAMPLE_STEP) + 1;
    let rows = (nz - 1).div_ceil(TERRAIN_SAMPLE_STEP) + 1;
    samples.reserve(cols * rows);
    for j in 0..rows {
        for i in 0..cols {
            let world = layout.height.world(
                (i * TERRAIN_SAMPLE_STEP).min(nx - 1),
                (j * TERRAIN_SAMPLE_STEP).min(nz - 1),
            );
            samples.push(hillside_and_bed(street, world));
        }
    }
    let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for k in 0..=45 {
        let p = xz(street.point(street.length() * k as f32 / 45.0, 0.0));
        lo = lo.min(p);
        hi = hi.max(p);
    }
    lo -= Vec2::splat(30.0);
    hi += Vec2::splat(30.0);
    for j in 0..nz {
        for i in 0..nx {
            let world = layout.height.world(i, j);
            let k = layout.height.idx(i, j);
            let my = j as f32 / TERRAIN_SAMPLE_STEP as f32;
            let mx = i as f32 / TERRAIN_SAMPLE_STEP as f32;
            let ix = (mx as usize).min(cols - 2);
            let iz = (my as usize).min(rows - 2);
            let tx = mx - ix as f32;
            let tz = my - iz as f32;
            let bilinear = |field: fn(TerrainSample) -> f32| {
                let a = field(samples[iz * cols + ix]);
                let b = field(samples[iz * cols + ix + 1]);
                let c = field(samples[(iz + 1) * cols + ix]);
                let d = field(samples[(iz + 1) * cols + ix + 1]);
                let low = a + (b - a) * tx;
                let high = c + (d - c) * tx;
                low + (high - low) * tz
            };
            let (height, road, dirt, forest, clear) =
                if world.cmpge(lo).all() && world.cmple(hi).all() {
                    let mut sample = hillside_and_bed(street, world);
                    for pad in &pads {
                        pad.cut(world, &mut sample);
                    }
                    (
                        sample.height,
                        sample.road,
                        sample.dirt,
                        sample.forest,
                        sample.clear,
                    )
                } else {
                    (
                        bilinear(|a| a.height),
                        0.0,
                        0.0,
                        bilinear(|a| a.forest),
                        0.0,
                    )
                };
            layout.height.data[k] = height;
            layout.masks.data[k] = [road, 0.0, dirt, forest];
            layout.clear.data[k] = clear;
        }
    }
    layout
}

struct LotPad {
    center: Vec2,
    street_facing: Vec2,
    half: Vec2,
    level: f32,
}

impl LotPad {
    fn new(street: &KotorStreet, lot: &DistrictLot) -> Self {
        let front = lot.c + lot.fwd * (lot.d * 0.5);
        Self {
            center: lot.c,
            street_facing: lot.fwd,
            half: Vec2::new(lot.w, lot.d) * 0.5,
            level: street.height(front.x, front.y) - 0.04,
        }
    }

    fn cut(&self, world: Vec2, terrain: &mut TerrainSample) {
        let delta = world - self.center;
        let side = self.street_facing.perp_dot(delta).abs() - self.half.x;
        let front = self.street_facing.dot(delta);
        let back = -front - self.half.y;
        if side > 1.65 || front > self.half.y + 0.35 || back > 1.65 {
            return;
        }
        // Cut the terrace under the whole footprint, then meet the hillside
        // beyond the foundation. Do not let a coarse bank bury street windows.
        let rear_and_sides = 1.0 - smoothstep(0.2, 1.65, side.max(back));
        let front_margin = 1.0 - smoothstep(0.0, 0.35, front - self.half.y);
        let blend = rear_and_sides * front_margin;
        terrain.height += (self.level - terrain.height) * blend;
        terrain.clear = terrain.clear.max(blend);
    }
}

#[derive(Clone, Copy)]
struct TerrainSample {
    height: f32,
    road: f32,
    dirt: f32,
    forest: f32,
    clear: f32,
}

fn hillside_and_bed(street: &KotorStreet, world: Vec2) -> TerrainSample {
    let (station, offset) = street.locate(world.x, world.y);
    let (uphill, sea) = street.edges(station);
    let beyond = (uphill - offset).max(offset - sea);
    let lane_or_verge = beyond < VERGE_REACH;
    let grade = street.point(station, 0.0).y;
    let mut height = if offset > sea + 20.0 {
        -2.0 - (offset - sea - 20.0) * 0.115
    } else if offset < uphill - 17.0 {
        let d = uphill - offset;
        let climb = d - 17.0;
        let hillside = climb * (0.40 + 0.36 * smoothstep(15.0, 155.0, climb));
        let noise = fbm(world * 0.035, 4, 0x4b444) * (climb * 0.075).min(18.0);
        grade + 6.5 + hillside + noise
    } else {
        street.height(world.x, world.y)
    };
    // The visibility grid is rendered at two-metre spacing. The sampled ribbon
    // and verges replace that coarse surface inside the thin road corridor.
    height -= TERRAIN_UNDERLAY * (1.0 - smoothstep(VERGE_REACH - 0.8, VERGE_REACH + 0.2, beyond));
    let forest = if offset < uphill - 4.0 {
        smoothstep(4.0, 18.0, uphill - offset)
    } else {
        0.0
    };
    TerrainSample {
        height,
        road: f32::from(beyond <= 0.0),
        dirt: f32::from(lane_or_verge && beyond > 0.0),
        forest,
        clear: f32::from(lane_or_verge),
    }
}

fn road_ribbon(street: &KotorStreet, film: bool) -> Mesh {
    let mut road = Mesh::new();
    let mut previous: Option<Vec<u32>> = None;
    let rows = (street.length() / 0.38).ceil() as usize;
    let paint = Paint::new(mat::ASPHALT, [1.0; 3]).aux(1.0);
    for row in 0..=rows {
        let station = street.length() * row as f32 / rows as f32;
        let (left, right) = street.edges(station);
        let original = [
            left,
            left + 0.17,
            left * 0.70,
            left * 0.35,
            0.0,
            right * 0.35,
            right * 0.70,
            right - 0.17,
            right,
        ];
        // Put vertices on the shared gutter center and shoulder transitions.
        let film_profile = [
            left,
            left + 0.08,
            left + 0.17,
            left * 0.70,
            left * 0.35,
            0.0,
            right * 0.35,
            right * 0.70,
            right - 0.31,
            right - 0.19,
            right - 0.08,
            right,
        ];
        let profile: &[f32] = if film { &film_profile } else { &original };
        let current: Vec<u32> = profile
            .iter()
            .map(|&offset| {
                let point = street.point(station, offset) + Vec3::Y * 0.014;
                let normal = street.normal(point.x, point.z);
                // The shared narrow-road material leaves the centre line unpainted.
                // Keep its edge stripes outside this road's asphalt domain.
                if film {
                    let edge = (offset - left).min(right - offset);
                    let verge = 1.0 - smoothstep(0.018, 0.32, edge);
                    let water = street.field_at(station, offset).water_depth;
                    let film_paint = Paint::new(mat::KOTOR_ASPHALT, [verge, 1.0, 1.0])
                        .aux((water / 0.005).clamp(0.0, 1.0));
                    road.vertex(point, normal, Vec2::new(offset, station), &film_paint)
                } else {
                    let uv = Vec2::new(offset.clamp(-2.65, 2.65), station);
                    road.vertex(point, normal, uv, &paint)
                }
            })
            .collect();
        if let Some(before) = previous {
            for (i, pair) in current.windows(2).enumerate() {
                upward_indices(&mut road, [before[i], pair[0], pair[1], before[i + 1]]);
            }
        }
        previous = Some(current);
    }
    road
}

fn upward_indices(mesh: &mut Mesh, mut indices: [u32; 4]) {
    if !points_face_up(indices.map(|i| Vec3::from_array(mesh.vertices[i as usize].pos))) {
        indices.reverse();
    }
    mesh.quad_idx(indices[0], indices[1], indices[2], indices[3]);
}

fn points_face_up(points: [Vec3; 4]) -> bool {
    (points[1] - points[0]).cross(points[2] - points[0]).y >= 0.0
}

fn upward_metric_quad(mesh: &mut Mesh, mut points: [Vec3; 4], paint: &Paint) {
    if !points_face_up(points) {
        points.reverse();
    }
    mesh.quad(points, points.map(xz), paint);
}

fn waterfront_lots(street: &KotorStreet) -> Vec<DistrictLot> {
    // A small, hand-spaced frontage, aligned to the local trace. Each lot uses
    // the existing district house kit, including shutters, doors, opening
    // trim, stone foundations, chimneys and individually modelled roof tiles.
    let placements = [
        (12.0, 7.6, 8.0, 2, HouseVariant::Harbour),
        (32.0, 9.0, 8.6, 3, HouseVariant::Town),
        (47.0, 10.0, 7.7, 2, HouseVariant::Arcade),
        (69.0, 11.0, 8.0, 2, HouseVariant::Harbour),
        (128.0, 9.0, 10.0, 2, HouseVariant::Town),
        (149.0, 7.8, 7.0, 2, HouseVariant::Harbour),
        (169.0, 8.6, 7.0, 2, HouseVariant::Town),
        (198.0, 8.6, 8.7, 2, HouseVariant::Town),
        (ENCOUNTER_STATION + 1.0, 8.8, 8.2, 2, HouseVariant::Town),
        (ENCOUNTER_STATION + 14.0, 8.0, 7.5, 3, HouseVariant::Harbour),
        (245.0, 8.0, 8.0, 2, HouseVariant::Town),
        (278.0, 8.5, 7.6, 2, HouseVariant::Arcade),
        (294.0, 10.0, 8.9, 2, HouseVariant::Town),
        (324.0, 8.2, 7.3, 2, HouseVariant::Harbour),
        (394.0, 8.4, 7.8, 2, HouseVariant::Town),
        (411.0, 9.0, 9.0, 3, HouseVariant::Harbour),
        (432.0, 10.1, 8.6, 2, HouseVariant::Town),
    ];
    placements
        .iter()
        .enumerate()
        .map(|(i, &(station, w, d, floors, var))| {
            let (uphill, _) = street.edges(station);
            let setback = if (station - ENCOUNTER_STATION).abs() < 2.0 {
                0.34
            } else {
                1.05
            };
            let c = xz(street.point(station, uphill - setback - d * 0.5));
            let fwd = (xz(street.point(station, 1.0)) - xz(street.point(station, 0.0)))
                .normalize_or(Vec2::X);
            DistrictLot {
                c,
                fwd,
                w,
                d,
                floors,
                seed: 0x4b30 + i as u64 * 71,
                var,
            }
        })
        .collect()
}

fn road_furniture(street: &KotorStreet, mesh: &mut Mesh, anchors: &mut Vec<Anchor>, film: bool) {
    let mut rng = Rng::new(0x6a4d_1913);
    let sections = (street.length() / 0.94).ceil() as usize;
    let gutter = Paint::new(mat::DRESSED_STONE, [0.68, 0.67, 0.60]);
    let gravel = Paint::new(mat::COBBLE, [0.46, 0.44, 0.36]);
    for i in 0..sections {
        let a = street.length() * i as f32 / sections as f32;
        let b = street.length() * (i + 1) as f32 / sections as f32;
        let mid = (a + b) * 0.5;
        let (ua, sa) = street.edges(a);
        let (ub, sb) = street.edges(b);
        let (u, s) = street.edges(mid);
        // Thin continuous strips carry the shared road into the sampled terrain
        // and show its ditch lips, retaining courses and bay-side coping.
        paved_edge(street, mesh, a, b, sa, sb, 0.31, &gutter);
        paved_edge(street, mesh, a, b, ua, ub, -0.38, &gravel);
        let bay_height = 0.90 + 0.033 * (mid * 0.083).sin();
        masonry_section(
            street,
            mesh,
            a,
            b,
            [sa, sb],
            0.34,
            bay_height,
            -0.88,
            [0.78, 0.75, 0.68],
            film,
            &mut rng,
        );
        let at_pocket = [SECOND_POCKET_STATION, POCKET_STATION]
            .iter()
            .any(|p| (p - mid).abs() < 6.5);
        if at_pocket {
            let paving = Paint::new(mat::COBBLE, [0.72, 0.67, 0.59]);
            paved_edge(street, mesh, a, b, ua + 0.83, ub + 0.83, -0.83, &paving);
        }
        let corner = 1.0 - smoothstep(2.7, 8.0, (mid - ENCOUNTER_STATION).abs());
        let height = 0.87 + 0.24 * (mid * 0.041).sin() + 1.78 * corner;
        masonry_section(
            street,
            mesh,
            a,
            b,
            [ua, ub],
            -0.45,
            height,
            -0.30,
            [0.74, 0.72, 0.64],
            film,
            &mut rng,
        );
        if !at_pocket && rng.f() < 0.32 {
            let anchor = street.point(mid, u - 0.19);
            let out = (street.point(mid, 0.0) - anchor)
                .with_y(0.0)
                .normalize_or(Vec3::X);
            anchors.push(Anchor::new(
                Kind::WallWeeds,
                anchor,
                out,
                Vec3::splat(0.34 + 0.26 * rng.f()),
                i as u64 + 350,
            ));
        }
        if i % 31 == 0 && !at_pocket {
            let anchor = street.point(mid, u - 0.9);
            let out = (street.point(mid, 0.0) - anchor)
                .with_y(0.0)
                .normalize_or(Vec3::X);
            anchors.push(Anchor::new(
                Kind::Ivy,
                anchor + Vec3::Y * 0.7,
                out,
                Vec3::new(0.58, 0.60, 0.45),
                i as u64 + 72,
            ));
        }
        if i % 37 == 3 && (34.0..416.0).contains(&mid) {
            let pos = street.point(mid, s - 0.24);
            let along = (street.point(b, s) - street.point(a, s))
                .with_y(0.0)
                .normalize_or(Vec3::Z);
            grate(mesh, pos, along);
        }
        if !at_pocket && rng.f() < 0.21 {
            let offset = if rng.f() < 0.63 { u + 0.09 } else { s - 0.09 };
            let p = street.point(mid, offset) + Vec3::Y * 0.019;
            let yaw = rng.range(0.0, std::f32::consts::TAU);
            let size = rng.range(0.11, 0.21);
            crate::vegetation::litter_card(
                mesh,
                p,
                street.normal(p.x, p.z),
                Vec3::new(yaw.cos(), 0.0, yaw.sin()),
                Vec2::new(size, size * 0.8),
                [0.72, 0.65, 0.53],
            );
        }
    }
}

fn paved_edge(
    street: &KotorStreet,
    mesh: &mut Mesh,
    a: f32,
    b: f32,
    oa: f32,
    ob: f32,
    reach: f32,
    paint: &Paint,
) {
    let p0 = street.point(a, oa) + Vec3::Y * 0.016;
    let p1 = street.point(b, ob) + Vec3::Y * 0.016;
    let q0 = street.point(a, oa + reach) + Vec3::Y * 0.025;
    let q1 = street.point(b, ob + reach) + Vec3::Y * 0.025;
    upward_metric_quad(mesh, [p0, p1, q1, q0], paint);
}

fn masonry_section(
    street: &KotorStreet,
    mesh: &mut Mesh,
    a: f32,
    b: f32,
    offsets: [f32; 2],
    depth: f32,
    height: f32,
    foot: f32,
    tint: [f32; 3],
    film: bool,
    rng: &mut Rng,
) {
    let p0 = street.point(a, offsets[0]);
    let p1 = street.point(b, offsets[1]);
    let q0 = street.point(a, offsets[0] + depth);
    let q1 = street.point(b, offsets[1] + depth);
    let sidewalk_y = p0.y.min(p1.y);
    let coping_wear = if film { 0.040 * (a * 8.41).sin() } else { 0.0 };
    let upper = p0.y.max(p1.y) + height + coping_wear;
    let bottom = sidewalk_y + foot;
    let material = if film {
        mat::KOTOR_LIMESTONE
    } else {
        mat::ASHLAR
    };
    let face_paint = wall_paint(Paint::new(material, tint), sidewalk_y, upper);
    let top_paint = Paint::new(mat::DRESSED_STONE, tint.map(|v| v * 1.035));
    let toward = |p: Vec3, y: f32| p.with_y(y);
    let (t0, t1, t2, t3) = (
        toward(p0, upper),
        toward(p1, upper),
        toward(q1, upper),
        toward(q0, upper),
    );
    let (g0, g1, g2, g3) = (
        toward(p0, bottom),
        toward(p1, bottom),
        toward(q1, bottom),
        toward(q0, bottom),
    );
    let uvs = |points: [Vec3; 4]| points.map(|p| Vec2::new(a + xz(p - p0).length(), p.y - bottom));
    let flipped = !points_face_up([t0, t1, t2, t3]);
    let oriented = |mut points: [Vec3; 4]| {
        if flipped {
            points.reverse();
        }
        points
    };
    let front = oriented([g0, g1, t1, t0]);
    let back = oriented([g2, g3, t3, t2]);
    mesh.quad(front, uvs(front), &face_paint);
    mesh.quad(back, uvs(back), &face_paint);
    // Chamfered coping gives the wall a modelled lip visible from the cabin.
    let cut = rng.range(0.022, 0.062);
    let lip0 = t0.lerp(t3, cut / depth.abs()) + Vec3::Y * cut;
    let lip1 = t1.lerp(t2, cut / depth.abs()) + Vec3::Y * cut;
    let lip2 = t2.lerp(t1, cut / depth.abs()) + Vec3::Y * cut;
    let lip3 = t3.lerp(t0, cut / depth.abs()) + Vec3::Y * cut;
    let top = oriented([lip0, lip1, lip2, lip3]);
    mesh.quad(top, top.map(xz), &top_paint);
    mesh.quad_metric(oriented([t0, t1, lip1, lip0]), &top_paint);
    mesh.quad_metric(oriented([lip3, lip2, t2, t3]), &top_paint);
    mesh.quad_metric(oriented([g3, g0, t0, t3]), &face_paint);
    mesh.quad_metric(oriented([g1, g2, t2, t1]), &face_paint);
}

fn grate(mesh: &mut Mesh, origin: Vec3, along: Vec3) {
    let outward = Vec3::Y.cross(along);
    let p = |s: f32, o: f32, h: f32| origin + along * s + outward * o + Vec3::Y * h;
    let dark = Paint::new(mat::IRON, [0.015, 0.013, 0.010]);
    let iron = Paint::new(mat::IRON, [0.13, 0.11, 0.087]);
    upward_metric_quad(
        mesh,
        [
            p(-0.15, 0.05, 0.026),
            p(0.15, 0.05, 0.026),
            p(0.15, 0.20, 0.026),
            p(-0.15, 0.20, 0.026),
        ],
        &dark,
    );
    for i in 0..8 {
        let s = -0.146 + i as f32 * 0.037;
        upward_metric_quad(
            mesh,
            [
                p(s, 0.05, 0.032),
                p(s + 0.012, 0.05, 0.032),
                p(s + 0.012, 0.20, 0.032),
                p(s, 0.20, 0.032),
            ],
            &iron,
        );
    }
}

fn roadside_stones(street: &KotorStreet) -> Vec<InstancedSet> {
    let mut rng = Rng::new(0x6a4d_3122);
    let mut groups = vec![Vec::new(); 4];
    for i in 0..360 {
        let s = street.length() * rng.f();
        let (left, right) = street.edges(s);
        let shoulder = if rng.f() < 0.74 {
            left - rng.range(0.025, 0.20)
        } else {
            right + rng.range(0.025, 0.19)
        };
        let mut instance = Instance::new(
            street.point(s, shoulder),
            rng.range(-3.14, 3.14),
            rng.range(0.018, 0.061),
        );
        instance.scale.y *= 0.58;
        instance.tint = [0.82, 0.80, 0.72];
        groups[i % 4].push(instance);
    }
    for (i, s) in [86.0, 91.0, 102.0, 118.0, 302.0, 315.0, 336.0, 357.0, 363.0]
        .into_iter()
        .enumerate()
    {
        let offset = street.edges(s).0 - rng.range(1.9, 3.7);
        let mut instance = Instance::new(
            street.point(s, offset),
            rng.range(-3.14, 3.14),
            rng.range(0.42, 1.17),
        );
        instance.tint = [0.92, 0.89, 0.81];
        groups[(i + 2) % 4].push(instance);
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(i, instances)| {
            let (mesh, far) = crate::trees::split(crate::rocks::limestone(i));
            InstancedSet {
                name: format!("kotor_limestone_{i}"),
                mesh,
                far,
                instances,
                casts_shadow: true,
                ..InstancedSet::default()
            }
        })
        .collect()
}

fn append_bay_skyline(street: &KotorStreet, mesh: &mut Mesh) {
    // The distant shore is a sculpted look-development backdrop. It will be
    // swapped for the surveyed regional terrain once its datum is reconciled.
    const NX: usize = 42;
    const NZ: usize = 99;
    let pale = Paint::new(mat::ROCK, [0.78, 0.77, 0.69]).aux(0.32);
    let start = mesh.vertices.len() as u32;
    let onshore = street.point(ENCOUNTER_STATION, 0.0);
    let offshore = street.point(ENCOUNTER_STATION, 10.0);
    let sea_side = (offshore.x - onshore.x).signum();
    for j in 0..NZ {
        let z = -1_800.0 + j as f32 * 36.0;
        let far_headland = 645.0 * smoothstep(660.0, 1_625.0, z);
        let coast = 1_160.0 - far_headland
            + 140.0 * (z * 0.0015).sin()
            + 104.0 * fbm(Vec2::new(z * 0.0025, 0.31), 3, 37);
        for i in 0..NX {
            let inland = i as f32 * 34.0;
            let q = Vec2::new(coast + inland, z);
            let ridge = 0.58 + 0.42 * ridged(Vec2::new(q.x * 0.0021, q.y * 0.0040), 4, 22);
            let swell =
                smoothstep(35.0, 640.0, inland) * (1.0 - 0.45 * smoothstep(710.0, 1360.0, inland));
            let eroded_gullies = fbm(q * 0.0106, 4, 230) * 62.0 * swell;
            let y = -2.0 + 755.0 * ridge * swell + eroded_gullies;
            mesh.vertex(Vec3::new(q.x * sea_side, y, q.y), Vec3::Y, q, &pale);
        }
    }
    for j in 0..NZ - 1 {
        for i in 0..NX - 1 {
            let a = start + (j * NX + i) as u32;
            upward_indices(mesh, [a, a + NX as u32, a + NX as u32 + 1, a + 1]);
        }
    }
    // Keep the kit's hard masonry edges. Recompute normals only on the ridge.
    let start_index = mesh.indices.len() - (NX - 1) * (NZ - 1) * 6;
    let mut normals = vec![Vec3::ZERO; NX * NZ];
    for tri in mesh.indices[start_index..].chunks_exact(3) {
        let verts =
            [tri[0], tri[1], tri[2]].map(|n| Vec3::from_array(mesh.vertices[n as usize].pos));
        let face = (verts[1] - verts[0]).cross(verts[2] - verts[0]);
        for &n in tri {
            normals[(n - start) as usize] += face;
        }
    }
    for (vertex, n) in mesh.vertices[start as usize..].iter_mut().zip(normals) {
        vertex.normal = n.normalize_or(Vec3::Y).to_array();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asphalt_ribbon_reproduces_contact_geometry() {
        let street = KotorStreet::default();
        let mesh = road_ribbon(&street, false);
        assert!(mesh.triangle_count() > 10_000);
        for vertex in mesh.vertices {
            let p = Vec3::from_array(vertex.pos);
            assert!(
                (p.y - street.height(p.x, p.z) - 0.014).abs() < 0.018,
                "{p:?}"
            );
            assert!(vertex.normal[1] > 0.90);
        }
    }

    #[test]
    fn film_gutter_coating_tracks_the_cooked_height_and_wetness() {
        let wet = KotorStreet::default();
        let dry = KotorStreet::with_wetness(0.0);
        let wet_mesh = road_ribbon(&wet, true);
        let dry_mesh = road_ribbon(&dry, true);
        assert_eq!(wet_mesh.indices, dry_mesh.indices);
        let mut reflected_gutter = 0;
        for (a, b) in wet_mesh.vertices.iter().zip(&dry_mesh.vertices) {
            assert_eq!(a.pos, b.pos);
            assert_eq!(a.mat, mat::KOTOR_ASPHALT);
            let p = Vec3::from_array(a.pos);
            assert!((p.y - wet.height(p.x, p.z) - 0.014).abs() < 0.018);
            assert_eq!(b.aux, 0.0);
            if a.aux > 0.3 {
                reflected_gutter += 1;
                let (station, offset) = wet.locate(p.x, p.z);
                assert!((offset - (wet.edges(station).1 - 0.19)).abs() < 0.23);
            }
        }
        assert!(reflected_gutter > 100);
    }

    #[test]
    fn retaining_faces_point_into_the_lane_on_both_sides() {
        let street = KotorStreet::default();
        let a = ENCOUNTER_STATION;
        let b = a + 0.8;
        let mut rng = Rng::new(1);
        for side in [0, 1] {
            let mut mesh = Mesh::new();
            let edges_a = street.edges(a);
            let edges_b = street.edges(b);
            let (offsets, depth) = if side == 0 {
                ([edges_a.0, edges_b.0], -0.45)
            } else {
                ([edges_a.1, edges_b.1], 0.34)
            };
            masonry_section(
                &street, &mut mesh, a, b, offsets, depth, 0.8, -1.0, [0.8; 3], false, &mut rng,
            );
            let center = street.point(a, 0.0);
            let expected = (center - street.point(a, offsets[0]))
                .with_y(0.0)
                .normalize();
            let normal = Vec3::from_array(mesh.vertices[0].normal);
            assert!(normal.dot(expected) > 0.95);
            let coping = Vec3::from_array(mesh.vertices[8].normal);
            assert!(coping.y > 0.9);
        }
    }
}
