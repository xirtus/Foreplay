// SPDX-License-Identifier: MPL-2.0
//! Terrain relief and sparse roadside details from exact Causeway support edges.

use super::{CookedInterchange, GALVANIZED, SupportId, Terrain, noise, smooth};
use crate::rainline::{Mesh, flora, scans};
use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use foreplay_terrain::roads::interchange::InterchangeSurface;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

pub(super) const LITTER_SURFACE: u32 = 37;
type Layer = (image::RgbaImage, image::RgbaImage);

pub(super) fn litter_asset() -> Result<(Mesh, Layer), String> {
    scans::single_surface_scan(
        "Poly Haven Trashbag",
        include_bytes!("../data/trashbag_1k.glb"),
        LITTER_SURFACE,
    )
}

#[derive(Default)]
pub(super) struct ShoulderStats {
    stone_clusters: usize,
    weeds: usize,
    litter_items: usize,
    rail_m: f32,
}

impl fmt::Display for ShoulderStats {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            out,
            "shoulder_stone_clusters={} shoulder_weeds={} shoulder_litter_items={} downhill_ramp_guardrail_m={:.1}",
            self.stone_clusters, self.weeds, self.litter_items, self.rail_m
        )
    }
}

pub(super) fn relief(point: Vec2, distance_m: f32, road_y: f32, natural_y: f32) -> f32 {
    if !(2.3..24.0).contains(&distance_m) || (point.x.abs() < 24.0 && point.y.abs() > 85.0) {
        return 0.0;
    }
    let edge = smooth(2.3, 5.4, distance_m) * (1.0 - smooth(15.0, 24.0, distance_m));
    let coarse = noise(point * Vec2::new(0.057, 0.077));
    let sediment = noise(point * Vec2::new(0.29, 0.24));
    let grade = ((natural_y - road_y) * 0.24).clamp(-1.0, 1.0);
    let cut_face = (0.40 + 0.49 * grade.abs()) * (2.0 * coarse - 1.0);
    let swale_width = 1.45 + 1.35 * coarse;
    let swale_station = 4.1 + 3.0 * coarse;
    let swale = ((distance_m - swale_station) / swale_width).powi(2);
    let drainage = -0.31 * (-swale).exp() * smooth(0.30, 0.73, sediment);
    edge * (cut_face + 0.18 * (2.0 * sediment - 1.0) + drainage)
}

#[derive(Clone, Copy)]
struct Edge {
    a: Vec3,
    b: Vec3,
    outward: Vec2,
}

fn outer_edges(surface: &InterchangeSurface) -> Vec<Edge> {
    let mut topology = BTreeMap::<(u32, u32), Option<u32>>::new();
    for triangle in surface.indices.chunks_exact(3) {
        let (a, b, c) = (triangle[0], triangle[1], triangle[2]);
        for (start, end, inside) in [(a, b, c), (b, c, a), (c, a, b)] {
            if surface.pavement_weights[start as usize] > 0.05
                || surface.pavement_weights[end as usize] > 0.05
            {
                continue;
            }
            let key = (start.min(end), start.max(end));
            topology
                .entry(key)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(inside));
        }
    }
    topology
        .into_iter()
        .filter_map(|((a, b), neighbor)| {
            let inside = surface.vertices[neighbor? as usize];
            let a = surface.vertices[a as usize];
            let b = surface.vertices[b as usize];
            let midpoint = a.midpoint(b);
            let span = b.xz() - a.xz();
            if !(0.018..3.8).contains(&span.length())
                || (surface.id == SupportId::Overpass
                    && (midpoint.z.abs() < 46.0 || midpoint.z.abs() > 88.0))
            {
                return None;
            }
            let mut outward = span.normalize().perp();
            if (inside.xz() - midpoint.xz()).dot(outward) > 0.0 {
                outward = -outward;
            }
            if matches!(surface.id, SupportId::Eastbound | SupportId::Westbound)
                && midpoint.z * outward.y <= 0.0
            {
                return None;
            }
            Some(Edge { a, b, outward })
        })
        .collect()
}

pub(super) fn dress(
    cooked: &CookedInterchange,
    terrain: &Terrain,
    woodland: &scans::Woodland,
    litter: &Mesh,
    output: &mut Mesh,
) -> ShoulderStats {
    let mut rng = SeedTreeRng::from_seed(0xa841_71fb_b514_110a);
    let mut stats = ShoulderStats::default();
    let rock_widths: Vec<_> = woodland
        .rocks
        .iter()
        .map(|rock| {
            rock.vertices
                .iter()
                .map(|v| Vec3::from_array(v.position).xz().length())
                .fold(0.0, f32::max)
                .max(0.035)
                * 2.0
        })
        .collect();
    let nearby_support = |p: Vec2, y: f32| cooked.sample_below(p, y + 0.45);
    let planting_floor = |p: Vec2, y: f32| -> Option<Vec3> {
        // Pavement ownership includes its gravel shoulder, so keep loose
        // objects outside every adjacent strip, including overlapping gores.
        if nearby_support(p, y).is_some() || terrain.distance(p) < 0.45 {
            return None;
        }
        let ground = terrain.signed_height(p);
        let root = Vec3::new(p.x, ground, p.y);
        ((ground - y).abs() <= 1.9).then_some(root)
    };
    let mut occupied = BTreeSet::new();
    for surface in &cooked.surfaces {
        let is_ramp = matches!(
            surface.id,
            SupportId::EastExit | SupportId::WestExit | SupportId::EastEntry | SupportId::WestEntry
        );
        let mut rail_run = Vec::<Vec3>::new();
        let mut station_phase = 0.57;
        for edge in outer_edges(surface) {
            // Place at metric stations because the wheel solver may refine
            // the outside lip from one metre to a sub-decimetre strip.
            let span = edge.a.xz().distance(edge.b.xz());
            station_phase += span;
            let spacing = 1.10;
            if station_phase < spacing {
                continue;
            }
            let t = (1.0 - (station_phase - spacing) / span).clamp(0.0, 1.0);
            station_phase = station_phase.rem_euclid(spacing);
            let midpoint = edge.a.lerp(edge.b, t);
            let rough = noise(midpoint.xz() * Vec2::new(0.15, 0.21) + Vec2::splat(13.0));
            let cross = noise(midpoint.xz() * 0.51);
            for candidate in 0..2 {
                if rng.next_f32() > 0.22 + rough * 0.59 {
                    continue;
                }
                let angle = Quat::from_rotation_y(rng.range_f32(0.0, std::f32::consts::TAU));
                let p = midpoint.xz() + edge.outward * rng.range_f32(0.78, 3.85);
                let Some(root) = planting_floor(p, midpoint.y) else {
                    continue;
                };
                let key = (p * 0.91).floor().as_ivec2();
                if !occupied.insert((key.x, key.y)) {
                    continue;
                }
                if rough > 0.52 && cross > 0.33 && candidate == 0 {
                    let variant = rng.next_u32() as usize % woodland.rocks.len();
                    let rock = &woodland.rocks[variant];
                    let radius = rock_widths[variant];
                    for _ in 0..3 {
                        let offset =
                            Vec2::new(rng.range_f32(-0.35, 0.35), rng.range_f32(-0.35, 0.35));
                        let Some(stone_root) = planting_floor(p + offset, midpoint.y) else {
                            continue;
                        };
                        let diameter = rng.range_f32(0.037, 0.23);
                        let scale = diameter / radius;
                        scans::place(
                            output,
                            rock,
                            stone_root - Vec3::Y * diameter * 0.10,
                            angle,
                            Vec3::new(scale * 1.22, scale * 0.75, scale),
                            Vec3::new(0.89, 0.87, 0.79),
                        );
                    }
                    stats.stone_clusters += 1;
                } else if cross > 0.32 {
                    let size = rng.range_f32(0.08, 0.27);
                    flora::verge_sedges(output, root, size, rng.next_u64());
                    if rough > 0.68 && candidate == 1 {
                        let bank = &woodland.herbs[rng.next_u32() as usize % woodland.herbs.len()];
                        scans::place(
                            output,
                            bank,
                            root,
                            angle,
                            Vec3::splat(size * 1.8),
                            Vec3::new(0.85, 0.96, 0.76),
                        );
                    }
                    stats.weeds += 1;
                }
                if stats.litter_items < 8 && rough > 0.57 && rng.next_f32() < 0.006 {
                    let tucked = p + edge.outward * rng.range_f32(0.46, 1.14);
                    if let Some(root) = planting_floor(tucked, midpoint.y) {
                        scans::place(
                            output,
                            litter,
                            root + Vec3::Y * 0.025,
                            angle * Quat::from_rotation_z(rng.range_f32(-0.27, 0.27)),
                            Vec3::new(0.74, 0.28, 0.66),
                            Vec3::new(0.96, 0.94, 0.89),
                        );
                        stats.litter_items += 1;
                    }
                }
            }

            if is_ramp {
                let position = midpoint.xz() + edge.outward * 0.13;
                let downslope = terrain.signed_height(position + edge.outward * 5.1);
                let exits_clear =
                    nearby_support(position + edge.outward * 0.72, midpoint.y).is_none();
                // A barrier belongs on a sustained fallaway or raised fill,
                // clear of both the motorway merge and collector junction.
                let protected = midpoint.x.abs() > 24.0
                    && midpoint.x.abs() < 242.0
                    && midpoint.y - downslope > 0.73
                    && exits_clear;
                let continuous = rail_run
                    .last()
                    .is_none_or(|last| last.xz().distance(position) < 2.1);
                if !protected || !continuous {
                    stats.rail_m += flush_rail(&mut rail_run, output);
                }
                if protected {
                    rail_run.push(Vec3::new(position.x, midpoint.y, position.y));
                }
            }
        }
        stats.rail_m += flush_rail(&mut rail_run, output);
    }
    stats
}

fn flush_rail(points: &mut Vec<Vec3>, mesh: &mut Mesh) -> f32 {
    let mut distance = 0.0;
    if points.len() >= 9 {
        for point in points.iter().step_by(4) {
            GALVANIZED.beam(
                mesh,
                *point - Vec3::Y * 0.19,
                *point + Vec3::Y * 0.71,
                0.13,
                0.14,
            );
        }
        for segment in points.windows(2) {
            let a = segment[0] + Vec3::Y * 0.64;
            let b = segment[1] + Vec3::Y * 0.64;
            GALVANIZED.beam(mesh, a, b, 0.18, 0.28);
            GALVANIZED.beam(mesh, a - Vec3::Y * 0.075, b - Vec3::Y * 0.075, 0.23, 0.05);
            distance += a.distance(b);
        }
    }
    points.clear();
    distance
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_terrain::roads::{interchange::InterchangeSpec, road_family::RoadFamily};

    #[test]
    fn highway_shoulders_keep_continuous_outer_edges_and_reuse_the_existing_litter_scan() {
        let cooked = CookedInterchange::cook(InterchangeSpec {
            family: RoadFamily::Freeway,
            origin_m: Vec3::ZERO,
            heading_rad: 0.0,
        })
        .unwrap();
        let main = cooked
            .surfaces
            .iter()
            .find(|surface| surface.id == SupportId::Eastbound)
            .unwrap();
        let edges = outer_edges(main);
        let span: f32 = edges
            .iter()
            .map(|edge| edge.a.xz().distance(edge.b.xz()))
            .sum();
        assert!(span > 1200.0, "outer edge spans only {span} metres");
        assert!(edges.iter().all(|edge| edge.outward.y < -0.15));
        assert_eq!(relief(Vec2::new(4.0, 202.0), 7.0, 0.0, 17.0), 0.0);

        let (mesh, (albedo, normal)) = litter_asset().unwrap();
        assert_eq!(mesh.indices.len() / 3, 4482);
        assert_eq!(albedo.dimensions(), (1024, 1024));
        assert_eq!(normal.dimensions(), (1024, 1024));
    }
}
