// SPDX-License-Identifier: MPL-2.0
//! Draw the committed contact field on the native Rainline soil and water passes.

use super::drive;
use crate::rainline::{
    Mesh, Vertex, View, World,
    foot_surface::{self, FootZone},
    graphics, interchange, mud_trail,
};
use bevy_math::{Mat4, Vec2, Vec3, Vec3Swizzles};
use foreplay_terrain::contact_trail::{ContactTrail, TrailMaterial};
use serde::Serialize;
use std::{error::Error, path::Path};

mod refinement;
pub(crate) use refinement::RefinementReceipt;

const SOIL: u32 = 60;
const SEDIMENT_WATER: u32 = 61;
const FOOT_SAND: u32 = 68;
const FOOT_SNOW: u32 = 69;
const FOOT_MUD: u32 = 70;
const OUTER_SPACING_M: f32 = 0.035;
const NEAR_SPACING_M: f32 = 0.02;
const NEAR_HALF_M: f32 = 2.0;
const MIN_WATER_M: f32 = 0.001;
const TIME_S: f32 = 3.2;

/// The terrain patch updated by the native player as tires or drainage change it.
pub(crate) struct LiveProjection {
    soil: Projection,
    feet: Vec<FootPatch>,
}

impl LiveProjection {
    pub(crate) fn new() -> Result<Self, String> {
        let [min, max] = mud_trail::bounds();
        let bounds = Rect { min, max };
        let near = Rect {
            min: Vec2::new(24.0, 24.0),
            max: Vec2::new(32.0, 39.0),
        };
        let soil = Projection::with_spacing(bounds, near, 0.125, 0.050)?;
        let feet = foot_surface::zones()?
            .iter()
            .map(|zone| FootPatch::cook(*zone, &soil))
            .collect();
        Ok(Self { soil, feet })
    }

    pub(crate) fn clip_world(&self, world: &mut World) {
        clear_patch(&mut world.solid, self.soil.bounds, &[SOIL]);
    }

    pub(crate) fn meshes(&self, trail: &ContactTrail) -> (Mesh, Mesh) {
        self.soil.meshes(trail)
    }

    pub(crate) fn winter_meshes(
        &self,
        trail: &ContactTrail,
        window: Option<crate::rainline::seasonal_play::SnowContactWindow>,
    ) -> (Mesh, Mesh, Option<RefinementReceipt>) {
        let (mut ground, water) = self.meshes(trail);
        let receipt = window.and_then(|window| {
            refinement::refine(
                &mut ground,
                self.soil
                    .axes
                    .each_ref()
                    .map(|axis| axis.positions.as_slice()),
                Rect {
                    min: window.min,
                    max: window.max(),
                },
                |rect| window.overlaps(rect.min, rect.max),
            )
        });
        (ground, water, receipt)
    }

    pub(crate) fn meshes_with_feet(
        &self,
        tires: &ContactTrail,
        feet: &ContactTrail,
    ) -> (Mesh, Mesh) {
        self.meshes_with_foot_patches(tires, feet, true, true)
    }

    pub(crate) fn meshes_with_foot_patches(
        &self,
        tires: &ContactTrail,
        feet: &ContactTrail,
        legacy_snow: bool,
        warm_patches: bool,
    ) -> (Mesh, Mesh) {
        let (mut ground, mut water) = self.meshes(tires);
        let visible = |patch: &&FootPatch| {
            if patch.zone.material == TrailMaterial::Snow {
                legacy_snow
            } else {
                warm_patches
            }
        };
        for patch in self.feet.iter().filter(visible) {
            clear_patch_with_sides(&mut ground, patch.bounds, patch.sides(), &[SOIL]);
            clear_patch_with_sides(&mut water, patch.bounds, patch.sides(), &[SEDIMENT_WATER]);
        }
        for patch in self.feet.iter().filter(visible) {
            let (detail, puddles) = patch.meshes(tires, feet);
            ground.append(detail);
            water.append(puddles);
        }
        (ground, water)
    }
}

pub(super) struct Stage<'a> {
    pub name: &'static str,
    pub trail: &'a ContactTrail,
}

#[derive(Serialize)]
pub(super) struct CaptureReceipt {
    adapter: String,
    backend: String,
    vehicle: String,
    bounds_xz_m: [[f32; 2]; 2],
    resolution_px: [u32; 2],
    grid_spacing_m: [f32; 2],
    near_grid_spacing_m: [f32; 2],
    near_bounds_xz_m: [[f32; 2]; 2],
    comparison_camera: CameraReceipt,
    hero_camera: CameraReceipt,
    frames: Vec<FrameReceipt>,
}

#[derive(Serialize)]
struct CameraReceipt {
    eye_m: [f32; 3],
    target_m: [f32; 3],
    fov_deg: f32,
    time_s: f32,
}

impl From<View> for CameraReceipt {
    fn from(view: View) -> Self {
        Self {
            eye_m: view.eye.to_array(),
            target_m: view.target.to_array(),
            fov_deg: view.fov,
            time_s: TIME_S,
        }
    }
}

#[derive(Serialize)]
struct FrameReceipt {
    file: String,
    ground_triangles: usize,
    water_triangles: usize,
}

#[derive(Clone, Copy)]
struct Rect {
    min: Vec2,
    max: Vec2,
}

impl Rect {
    fn around(focus: Vec2) -> Self {
        let [site_min, site_max] = mud_trail::bounds();
        let half = Vec2::new(6.5, 8.5);
        let center = focus.clamp(site_min + half, site_max - half);
        Self {
            min: center - half,
            max: center + half,
        }
    }

    fn sides(self) -> [(Vec2, f32); 4] {
        [
            (Vec2::X, self.min.x),
            (Vec2::NEG_X, -self.max.x),
            (Vec2::Y, self.min.y),
            (Vec2::NEG_Y, -self.max.y),
        ]
    }

    fn border_weight(self, point: Vec2) -> f32 {
        let distance = (point - self.min).min(self.max - point).min_element();
        let t = (distance / 0.55).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

struct Projection {
    bounds: Rect,
    near: Rect,
    axes: [Axis; 2],
    base: Vec<Vertex>,
    indices: Vec<u32>,
}

struct Axis {
    positions: Vec<f32>,
    near_step_m: f32,
    max_step_m: f32,
}

impl Axis {
    fn cook(
        [min, near_min, near_max, max]: [f32; 4],
        outer_spacing: f32,
        near_spacing: f32,
    ) -> Self {
        let mut axis = Self {
            positions: vec![min],
            near_step_m: 0.0,
            max_step_m: 0.0,
        };
        for (start, end, requested, near) in [
            (min, near_min, outer_spacing, false),
            (near_min, near_max, near_spacing, true),
            (near_max, max, outer_spacing, false),
        ] {
            if start == end {
                continue;
            }
            let cells = ((end - start) / requested).ceil() as usize;
            let spacing = (end - start) / cells as f32;
            axis.positions
                .extend((1..cells).map(|i| start + i as f32 * spacing));
            axis.positions.push(end);
            axis.max_step_m = axis.max_step_m.max(spacing);
            if near {
                axis.near_step_m = spacing;
            }
        }
        axis
    }
}

impl Projection {
    fn cook(bounds: Rect, focus: Vec2) -> Result<Self, String> {
        let near = Rect {
            min: (focus - Vec2::splat(NEAR_HALF_M)).clamp(bounds.min, bounds.max),
            max: (focus + Vec2::splat(NEAR_HALF_M)).clamp(bounds.min, bounds.max),
        };
        Self::with_spacing(bounds, near, OUTER_SPACING_M, NEAR_SPACING_M)
    }

    fn with_spacing(
        bounds: Rect,
        near: Rect,
        outer_spacing: f32,
        near_spacing: f32,
    ) -> Result<Self, String> {
        let axes = std::array::from_fn(|i| {
            Axis::cook(
                [bounds.min[i], near.min[i], near.max[i], bounds.max[i]],
                outer_spacing,
                near_spacing,
            )
        });
        let [width, rows] = axes.each_ref().map(|axis| axis.positions.len());
        let mut base = Vec::with_capacity(width * rows);
        let mut indices = Vec::with_capacity((width - 1) * (rows - 1) * 6);
        for (row, &z) in axes[1].positions.iter().enumerate() {
            for (column, &x) in axes[0].positions.iter().enumerate() {
                let p = Vec2::new(x, z);
                let mut vertex = mud_trail::contact_trail_vertex(p).ok_or_else(|| {
                    format!("contact-trail projection left the timber-terrace support at {p:?}")
                })?;
                vertex.position[1] +=
                    (drive::base_height(p) - vertex.position[1]) * bounds.border_weight(p);
                base.push(vertex);
                if row + 1 < rows && column + 1 < width {
                    let a = (row * width + column) as u32;
                    let c = a + width as u32;
                    indices.extend([a, c, a + 1, a + 1, c, c + 1]);
                }
            }
        }
        let position_axes = axes.each_ref().map(|axis| axis.positions.as_slice());
        for row in 1..rows - 1 {
            for column in 1..width - 1 {
                update_normal(&mut base, position_axes, column, row);
            }
        }
        Ok(Self {
            bounds,
            near,
            axes,
            base,
            indices,
        })
    }

    fn meshes(&self, trail: &ContactTrail) -> (Mesh, Mesh) {
        let [x, z] = self.axes.each_ref().map(|axis| axis.positions.as_slice());
        let [width, rows] = [x.len(), z.len()];
        let mut ground = Mesh {
            vertices: self.base.clone(),
            indices: self.indices.clone(),
        };
        let mut cells = trail.cells(drive::SUPPORT_ID);
        let Some((first, _)) = cells.next() else {
            return (ground, Mesh::default());
        };
        let first = Vec2::from_array(first);
        let [min, max] = cells.fold([first, first], |[min, max], (position, _)| {
            let p = Vec2::from_array(position);
            [min.min(p), max.max(p)]
        });
        // Bilinear reconstruction reaches one cell beyond the outermost center.
        let margin = Vec2::splat(2.0 * trail.config().cell_size_m);
        let [min, max] = [min - margin, max + margin];
        let columns = x.partition_point(|p| *p < min.x)..x.partition_point(|p| *p <= max.x);
        let scan_rows = z.partition_point(|p| *p < min.y)..z.partition_point(|p| *p <= max.y);
        let mut depths = vec![0.0; self.base.len()];
        for row in scan_rows.clone() {
            for column in columns.clone() {
                let index = row * width + column;
                let vertex = &mut ground.vertices[index];
                let xz = Vec3::from_array(vertex.position).xz();
                let sample = trail.sample(drive::SUPPORT_ID, xz.to_array());
                let weight = self.bounds.border_weight(xz);
                let water = sample.water_depth_m * weight;
                vertex.position[1] += sample.height_delta_m() * weight;
                vertex.color[0] = vertex.color[0].max((water * 40.0).clamp(0.0, 1.0));
                vertex.color[1] = vertex.color[1].max(sample.compaction * weight);
                let scouring = sample.shear.max(sample.pigment);
                let exposed_clay = (sample.depth_m / 0.035).clamp(0.0, 1.0) * 0.44;
                vertex.hinge[1] = scouring.max(exposed_clay) * weight;
                depths[index] = water;
            }
        }
        for row in scan_rows.start.saturating_sub(1).max(1)..(scan_rows.end + 1).min(rows - 1) {
            for column in columns.start.saturating_sub(1).max(1)..(columns.end + 1).min(width - 1) {
                update_normal(&mut ground.vertices, [x, z], column, row);
            }
        }
        let mut water = Mesh::default();
        for tri in self.indices.chunks_exact(3) {
            let sample = |i: u32| {
                let i = i as usize;
                let v = ground.vertices[i];
                let depth = depths[i];
                let surface = Vec3::from_array(v.position) + Vec3::Y * (depth + 0.0012);
                Vertex::new(
                    surface,
                    Vec3::Y,
                    [0.45 + 0.42 * v.hinge[1], 0.0, 0.0],
                    SEDIMENT_WATER,
                )
                .with_uv(depth, 0.14 * v.hinge[1])
            };
            if tri.iter().any(|&i| depths[i as usize] >= MIN_WATER_M) {
                let triangle = [sample(tri[0]), sample(tri[1]), sample(tri[2])];
                push_polygon(&mut water, &clip(&triangle, |v| v.uv[0] - MIN_WATER_M));
            }
        }
        (ground, water)
    }

    fn sample(&self, p: Vec2) -> Vertex {
        let [x, z] = self.axes.each_ref().map(|axis| axis.positions.as_slice());
        let cell = |coordinates: &[f32], p: f32| {
            let hi = coordinates
                .partition_point(|v| *v <= p)
                .clamp(1, coordinates.len() - 1);
            let value = ((p - coordinates[hi - 1]) / (coordinates[hi] - coordinates[hi - 1]))
                .clamp(0.0, 1.0);
            (hi - 1, value)
        };
        let (column, u) = cell(x, p.x);
        let (row, v) = cell(z, p.y);
        let i = row * x.len() + column;
        let [a, b, c, d] = [i, i + 1, i + x.len(), i + x.len() + 1].map(|i| self.base[i]);
        let adjacent = mix_vertex(b, c, if u + v > 0.0 { v / (u + v) } else { 0.0 });
        if u + v <= 1.0 {
            mix_vertex(a, adjacent, u + v)
        } else {
            mix_vertex(
                d,
                mix_vertex(c, b, (1.0 - v) / (2.0 - u - v).max(1.0e-7)),
                2.0 - u - v,
            )
        }
    }
}

struct FootPatch {
    zone: FootZone,
    bounds: Rect,
    along: Axis,
    across: Axis,
    base: Mesh,
}

impl FootPatch {
    fn cook(zone: FootZone, soil: &Projection) -> Self {
        let along = Axis::cook([0.0, 0.0, zone.length_m, zone.length_m], 0.03, 0.015);
        let across = Axis::cook(
            [-zone.half_width_m, -0.55, 0.55, zone.half_width_m],
            0.026,
            0.014,
        );
        let width = across.positions.len();
        let rows = along.positions.len();
        let mut base = Mesh::default();
        base.vertices.reserve(width * rows);
        base.indices.reserve((width - 1) * (rows - 1) * 6);
        let mut bounds = Rect {
            min: Vec2::splat(f32::INFINITY),
            max: Vec2::splat(f32::NEG_INFINITY),
        };
        for (row, &distance) in along.positions.iter().enumerate() {
            for (column, &lateral) in across.positions.iter().enumerate() {
                let p = zone.point(distance, lateral);
                let mut vertex = soil.sample(p);
                let height = drive::base_height(p) + zone.thickness_m();
                let blend = zone.edge_weight(p);
                vertex.position = [
                    p.x,
                    vertex.position[1] + blend * (height - vertex.position[1]),
                    p.y,
                ];
                vertex.surface = match zone.material {
                    TrailMaterial::Mud => FOOT_MUD,
                    TrailMaterial::Sand => FOOT_SAND,
                    TrailMaterial::Snow => FOOT_SNOW,
                };
                if vertex.surface != FOOT_MUD {
                    vertex.hinge[2] = blend;
                }
                bounds.min = bounds.min.min(p);
                bounds.max = bounds.max.max(p);
                base.vertices.push(vertex);
                if row + 1 < rows && column + 1 < width {
                    let a = (row * width + column) as u32;
                    let c = a + width as u32;
                    base.indices.extend([a, a + 1, c, a + 1, c + 1, c]);
                }
            }
        }
        let mut patch = Self {
            zone,
            bounds,
            along,
            across,
            base,
        };
        Self::normals(
            patch.zone,
            &patch.along,
            &patch.across,
            &mut patch.base.vertices,
        );
        patch
    }

    fn sides(&self) -> [(Vec2, f32); 4] {
        let f = self.zone.forward;
        let s = f.perp();
        [
            (f, self.zone.start.dot(f)),
            (-f, -self.zone.start.dot(f) - self.zone.length_m),
            (s, self.zone.start.dot(s) - self.zone.half_width_m),
            (-s, -self.zone.start.dot(s) - self.zone.half_width_m),
        ]
    }

    fn meshes(&self, tires: &ContactTrail, feet: &ContactTrail) -> (Mesh, Mesh) {
        let mut ground = Mesh {
            vertices: self.base.vertices.clone(),
            indices: self.base.indices.clone(),
        };
        let foot_extent = trail_extent(feet, self.zone.support_id);
        let tire_extent = trail_extent(tires, drive::SUPPORT_ID);
        if foot_extent.is_none() && tire_extent.is_none() {
            return (ground, Mesh::default());
        }
        let cut_scale_m = match self.zone.material {
            TrailMaterial::Snow => 0.026,
            TrailMaterial::Sand => 0.009,
            TrailMaterial::Mud => 0.0075,
        };
        let mut depths = Vec::with_capacity(ground.vertices.len());
        for vertex in &mut ground.vertices {
            let p = Vec3::from_array(vertex.position).xz();
            let inside = |region: Rect| p.cmpge(region.min).all() && p.cmple(region.max).all();
            let foot = if foot_extent.is_some_and(inside) {
                feet.sample(self.zone.support_id, p.to_array())
            } else {
                Default::default()
            };
            let tire = if tire_extent.is_some_and(inside) {
                tires.sample(drive::SUPPORT_ID, p.to_array())
            } else {
                Default::default()
            };
            let feather = self.zone.edge_weight(p);
            vertex.position[1] += tire.height_delta_m() + foot.height_delta_m() * feather;
            let water = tire.water_depth_m.max(foot.water_depth_m * feather);
            vertex.color[0] = vertex.color[0].max((water * 28.0).clamp(0.0, 1.0));
            vertex.color[1] = vertex.color[1].max(tire.compaction.max(foot.compaction * feather));
            let pressure =
                (foot.depth_m / cut_scale_m).clamp(0.0, 1.0) * (0.76 + 0.24 * foot.compaction);
            let unscoured = 1.0 - (foot.shear / 0.12).clamp(0.0, 1.0);
            let boot_scour = (foot.pigment + foot.shear * 0.48).max(pressure * unscoured) * feather;
            let tire_scour = tire
                .shear
                .max(tire.pigment)
                .max((tire.depth_m / 0.035).min(1.0) * 0.44);
            vertex.hinge[1] = boot_scour.max(tire_scour);
            depths.push(water);
        }
        Self::normals(self.zone, &self.along, &self.across, &mut ground.vertices);
        let mut water = Mesh::default();
        for tri in ground.indices.chunks_exact(3) {
            let tri = [tri[0], tri[1], tri[2]].map(|i| i as usize);
            if tri.iter().all(|&i| depths[i] < MIN_WATER_M) {
                continue;
            }
            let wet = tri.map(|i| {
                let vertex = ground.vertices[i];
                let depth = depths[i];
                Vertex::new(
                    Vec3::from_array(vertex.position) + Vec3::Y * (depth + 0.0012),
                    Vec3::Y,
                    [0.52, 0.0, 0.0],
                    SEDIMENT_WATER,
                )
                .with_uv(depth, vertex.hinge[1] * 0.13)
            });
            push_polygon(&mut water, &clip(&wet, |v| v.uv[0] - MIN_WATER_M));
        }
        (ground, water)
    }

    fn normals(zone: FootZone, along: &Axis, across: &Axis, vertices: &mut [Vertex]) {
        let width = across.positions.len();
        for row in 1..along.positions.len() - 1 {
            let dz = along.positions[row + 1] - along.positions[row - 1];
            for column in 1..width - 1 {
                let dx = across.positions[column + 1] - across.positions[column - 1];
                let i = row * width + column;
                let rise_x = (vertices[i + 1].position[1] - vertices[i - 1].position[1]) / dx;
                let rise_z =
                    (vertices[i + width].position[1] - vertices[i - width].position[1]) / dz;
                let gradient = zone.forward * rise_z + zone.forward.perp() * rise_x;
                vertices[i].normal = Vec3::new(-gradient.x, 1.0, -gradient.y)
                    .normalize()
                    .to_array();
            }
        }
    }
}

fn trail_extent(trail: &ContactTrail, support_id: u64) -> Option<Rect> {
    let mut cells = trail.cells(support_id);
    let p = Vec2::from_array(cells.next()?.0);
    let bounds = cells.fold(Rect { min: p, max: p }, |mut bounds, (p, _)| {
        let p = Vec2::from_array(p);
        bounds.min = bounds.min.min(p);
        bounds.max = bounds.max.max(p);
        bounds
    });
    let margin = Vec2::splat(2.0 * trail.config().cell_size_m);
    Some(Rect {
        min: bounds.min - margin,
        max: bounds.max + margin,
    })
}

fn update_normal(vertices: &mut [Vertex], [x, z]: [&[f32]; 2], column: usize, row: usize) {
    let width = x.len();
    let i = row * width + column;
    let h = |index: usize| vertices[index].position[1];
    let slope = |axis: &[f32], at: usize, previous, next| {
        let left = axis[at] - axis[at - 1];
        let right = axis[at + 1] - axis[at];
        let before = (h(i) - h(previous)) / left;
        let after = (h(next) - h(i)) / right;
        (before * right + after * left) / (left + right)
    };
    let across = slope(x, column, i - 1, i + 1);
    let along = slope(z, row, i - width, i + width);
    vertices[i].normal = Vec3::new(-across, 1.0, -along).normalize().to_array();
}

fn mix_vertex(a: Vertex, b: Vertex, t: f32) -> Vertex {
    let mix3 =
        |x: [f32; 3], y: [f32; 3]| Vec3::from_array(x).lerp(Vec3::from_array(y), t).to_array();
    let mut out = a;
    out.position = mix3(a.position, b.position);
    out.normal = mix3(a.normal, b.normal);
    out.color = mix3(a.color, b.color);
    out.hinge = mix3(a.hinge, b.hinge);
    out.uv = Vec2::from_array(a.uv)
        .lerp(Vec2::from_array(b.uv), t)
        .to_array();
    if a.surface == SOIL {
        let unpack =
            |bits: u32| [bits & 1023, (bits >> 10) & 1023, (bits >> 20) & 1023].map(|n| n as f32);
        let [r, g, b] = mix3(unpack(a.hinge_axis), unpack(b.hinge_axis)).map(|n| n.round() as u32);
        out.hinge_axis = r | (g << 10) | (b << 20);
    }
    out
}

fn clip(polygon: &[Vertex], signed_distance: impl Fn(Vertex) -> f32) -> Vec<Vertex> {
    let Some(&last) = polygon.last() else {
        return Vec::new();
    };
    let mut result = Vec::with_capacity(polygon.len() + 1);
    let mut prev = last;
    let mut prev_distance = signed_distance(prev);
    for &vertex in polygon {
        let distance = signed_distance(vertex);
        if (prev_distance < 0.0 && distance > 0.0) || (prev_distance > 0.0 && distance < 0.0) {
            result.push(mix_vertex(
                prev,
                vertex,
                prev_distance / (prev_distance - distance),
            ));
        }
        if distance >= 0.0 {
            result.push(vertex);
        }
        prev = vertex;
        prev_distance = distance;
    }
    result
}

fn push_polygon(mesh: &mut Mesh, polygon: &[Vertex]) {
    if polygon.len() < 3 {
        return;
    }
    let start = mesh.vertices.len() as u32;
    mesh.vertices.extend(polygon);
    for i in 1..polygon.len() as u32 - 1 {
        mesh.indices.extend([start, start + i, start + i + 1]);
    }
}

fn clear_patch(mesh: &mut Mesh, bounds: Rect, surfaces: &[u32]) {
    clear_patch_with_sides(mesh, bounds, bounds.sides(), surfaces);
}

fn clear_patch_with_sides(
    mesh: &mut Mesh,
    bounds: Rect,
    sides: [(Vec2, f32); 4],
    surfaces: &[u32],
) {
    if mesh.indices.is_empty() {
        return;
    }
    let old = std::mem::take(&mut mesh.indices);
    let mut exterior = Mesh::default();
    mesh.indices.reserve(old.len());
    for tri in old.chunks_exact(3) {
        let triangle = [tri[0], tri[1], tri[2]].map(|i| mesh.vertices[i as usize]);
        let [a, b, c] = triangle.map(|v| Vec3::from_array(v.position).xz());
        if !surfaces.contains(&triangle[0].surface)
            || !a.min(b).min(c).cmple(bounds.max).all()
            || !a.max(b).max(c).cmpge(bounds.min).all()
            || sides.iter().any(|&(inward, offset)| {
                a.dot(inward).max(b.dot(inward)).max(c.dot(inward)) < offset
            })
        {
            mesh.indices.extend(tri);
            continue;
        }
        let mut polygon = triangle.to_vec();
        for (inward, offset) in sides {
            let distance = |v: Vertex| Vec3::from_array(v.position).xz().dot(inward) - offset;
            push_polygon(&mut exterior, &clip(&polygon, |v| -distance(v)));
            polygon = clip(&polygon, distance);
            if polygon.len() < 3 {
                break;
            }
        }
    }
    mesh.append(exterior);
}

pub(super) fn capture(
    output: &Path,
    stages: &[Stage<'_>],
    focus: Vec2,
    forward: Vec2,
    hero_model: Mat4,
) -> Result<CaptureReceipt, Box<dyn Error>> {
    let Some(hero_stage) = stages.iter().find(|stage| stage.name == "fresh-ruts") else {
        return Err(
            "contact-trail capture has no fresh-ruts stage for the recorded 601 pose".into(),
        );
    };
    if !focus.is_finite()
        || !forward.is_finite()
        || stages.iter().any(|stage| {
            stage.name.is_empty()
                || !stage
                    .name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'-')
        })
    {
        return Err("invalid contact-trail capture site or frame name".into());
    }
    let bounds = Rect::around(focus);
    let projection = Projection::cook(bounds, focus)?;
    let mut world = World::build()?;
    clear_patch(&mut world.solid, bounds, &[SOIL]);
    if let Some((mesh, _)) = &mut world.mud {
        clear_patch(mesh, bounds, &[61, 62]);
    }
    let [width, height] = [1440, 900];
    let mut graphics = graphics::Graphics::offscreen(&world, width, height)?;
    let forward = forward.normalize_or(Vec2::Y);
    let direction = Vec3::new(forward.x, 0.0, forward.y);
    let side = direction.cross(Vec3::Y);
    let y = drive::base_height(focus);
    let origin = Vec3::new(focus.x, y, focus.y);
    let comparison_eye = origin - direction * 5.3 + side * 2.6;
    let comparison = View {
        eye: comparison_eye.with_y(drive::base_height(comparison_eye.xz()) + 2.45),
        target: origin + direction * 1.2 + Vec3::Y * 0.05,
        fov: 47.0,
    };
    std::fs::create_dir_all(output)?;
    let mut frames = Vec::with_capacity(stages.len() + 1);
    let mut hero_meshes = None;
    for stage in stages {
        let (ground, water) = projection.meshes(stage.trail);
        ground.validate()?;
        if !water.indices.is_empty() {
            water.validate()?;
        }
        graphics.set_contact_trail(&ground, &water);
        let file = format!("{}.png", stage.name);
        graphics
            .capture(comparison, TIME_S)?
            .save(output.join(&file))?;
        frames.push(FrameReceipt {
            file,
            ground_triangles: ground.indices.len() / 3,
            water_triangles: water.indices.len() / 3,
        });
        if stage.name == hero_stage.name {
            hero_meshes = Some((ground, water));
        }
    }
    let (hero_ground, hero_water) = hero_meshes.ok_or("missing 601 surface projection")?;
    graphics.set_contact_trail(&hero_ground, &hero_water);
    let (vehicle, vehicle_path) = interchange::vehicle()?;
    graphics.set_interchange_vehicle(&interchange::model_at(&vehicle, hero_model));
    let car = hero_model.transform_point3(Vec3::ZERO);
    let camera_direction = hero_model
        .transform_vector3(Vec3::NEG_Z)
        .with_y(0.0)
        .normalize_or(direction);
    let causeway_side = camera_direction.cross(Vec3::Y);
    let hero_view = View {
        eye: car - camera_direction * 4.8 + causeway_side * 3.1 + Vec3::Y * 2.0,
        target: car + camera_direction * 2.6 + Vec3::Y * 0.22,
        fov: 48.0,
    };
    let hero_file = format!("{}-601.png", hero_stage.name);
    graphics
        .capture(hero_view, TIME_S)?
        .save(output.join(&hero_file))?;
    frames.push(FrameReceipt {
        file: hero_file,
        ground_triangles: hero_ground.indices.len() / 3,
        water_triangles: hero_water.indices.len() / 3,
    });
    let adapter = graphics.adapter();
    Ok(CaptureReceipt {
        adapter: adapter.name.clone(),
        backend: format!("{:?}", adapter.backend),
        vehicle: vehicle_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        bounds_xz_m: [bounds.min.to_array(), bounds.max.to_array()],
        resolution_px: [width, height],
        grid_spacing_m: projection.axes.each_ref().map(|axis| axis.max_step_m),
        near_grid_spacing_m: projection.axes.each_ref().map(|axis| axis.near_step_m),
        near_bounds_xz_m: [
            projection.near.min.to_array(),
            projection.near.max.to_array(),
        ],
        comparison_camera: comparison.into(),
        hero_camera: hero_view.into(),
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fine_projection_axis_preserves_perimeter_and_shares_transition_vertices() {
        let axis = Axis::cook([21.5, 25.3, 29.3, 34.5], OUTER_SPACING_M, NEAR_SPACING_M);
        assert_eq!(axis.positions.first().copied(), Some(21.5));
        assert_eq!(axis.positions.last().copied(), Some(34.5));
        assert_eq!(axis.positions.iter().filter(|&&p| p == 25.3).count(), 1);
        assert_eq!(axis.positions.iter().filter(|&&p| p == 29.3).count(), 1);
        for pair in axis.positions.windows(2) {
            let near = pair[0] >= 25.3 && pair[1] <= 29.3;
            let budget = if near {
                NEAR_SPACING_M
            } else {
                OUTER_SPACING_M
            };
            let spacing = pair[1] - pair[0];
            assert!(spacing > 0.0 && spacing <= budget + 0.000004);
        }
    }

    #[test]
    fn replacement_patch_preserves_boundary_area_without_covering_the_interior() {
        let vertex = |x, z| Vertex::new(Vec3::new(x, x * 0.25, z), Vec3::Y, [0.5; 3], SOIL);
        let mut ground = Mesh {
            vertices: vec![
                vertex(0.0, 0.0),
                vertex(2.0, 0.0),
                vertex(0.0, 2.0),
                vertex(2.0, 2.0),
            ],
            indices: vec![0, 2, 1, 1, 2, 3],
        };
        clear_patch(
            &mut ground,
            Rect {
                min: Vec2::splat(0.5),
                max: Vec2::splat(1.5),
            },
            &[SOIL],
        );
        ground.validate().unwrap();
        let area = ground.indices.chunks_exact(3).fold(0.0, |area, tri| {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| {
                let p = Vec3::from_array(ground.vertices[i as usize].position);
                assert!((p.y - p.x * 0.25).abs() < 0.00001);
                p.xz()
            });
            let midpoint = (a + b + c) / 3.0;
            assert!(
                !(midpoint.cmpgt(Vec2::splat(0.5)).all() && midpoint.cmplt(Vec2::splat(1.5)).all())
            );
            area + (b - a).perp_dot(c - a).abs() * 0.5
        });
        assert!((area - 3.0).abs() < 0.00001);
    }
}
