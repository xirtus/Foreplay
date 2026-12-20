// SPDX-License-Identifier: MPL-2.0
//! Seeded deposits and angular breakdown on committed RockForge cave triangles.

use bevy_math::{Mat4, Quat, Vec3, Vec3Swizzles};
use foreplay_core::{rock_forge::RockBedding, seed_tree_pcg::splitmix64};
use foreplay_ir::rock_recipe::{RockFormation, RockOutput, RockRecipe, RockSilhouette};
use foreplay_render::{
    HardwareDrawItem3D, HardwareVertex3D,
    rays_house::causal_matsynth::rock_material::{
        LiveRockMaterial, RockMaterial, RockMaterialMasks,
    },
};
use foreplay_terrain::roads::authored::RoadPatchMesh;
use rapier3d::parry::{
    math::Vector,
    query::{Ray, RayCast},
    shape::TriMesh,
};

use super::rock_scene::cook_rock_preview_draw;

const MAX_STONES: usize = 350;
const MAX_STATIONS: usize = 64;

/// Counts of accepted, surface-sampled rocks and connected ledges in the live draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaveDressingStats {
    pub portal: usize,
    /// Connected runs at the entrance and exit of the main passage.
    pub portal_ledges: [usize; 2],
    pub walls: usize,
    pub ceiling: usize,
    pub floor: usize,
}

impl CaveDressingStats {
    fn total(self) -> usize {
        self.portal + self.walls + self.ceiling + self.floor
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.portal += other.portal;
        for (runs, more_runs) in self.portal_ledges.iter_mut().zip(other.portal_ledges) {
            *runs += more_runs;
        }
        self.walls += other.walls;
        self.ceiling += other.ceiling;
        self.floor += other.floor;
    }
}

#[derive(Clone, Copy)]
enum SurfaceKind {
    Portal,
    Wall,
    Ceiling,
    Floor,
}

#[derive(Clone, Copy)]
struct Contact {
    position: Vec3,
    normal: Vec3,
}

pub(super) struct CaveContactSurface(Vec<TriMesh>);

impl CaveContactSurface {
    pub(super) fn new(meshes: &[RoadPatchMesh]) -> Result<Self, String> {
        let surfaces = meshes
            .iter()
            .map(|mesh| {
                TriMesh::new(
                    mesh.positions_m
                        .iter()
                        .map(|&v| Vector::from_array(v))
                        .collect(),
                    mesh.triangle_indices
                        .chunks_exact(3)
                        .map(|v| [v[0], v[1], v[2]])
                        .collect(),
                )
                .map_err(|error| format!("cannot index cave dressing support: {error:?}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self(surfaces))
    }

    fn probe(&self, start: Vec3, direction: Vec3, range: f32) -> Option<Contact> {
        let direction = direction.normalize_or_zero();
        let ray = Ray::new(
            Vector::from_array(start.to_array()),
            Vector::from_array(direction.to_array()),
        );
        let intersection = self
            .0
            .iter()
            .filter_map(|mesh| mesh.cast_local_ray_and_get_normal(&ray, range, false))
            .filter(|hit| hit.time_of_impact > 0.014)
            .min_by(|a, b| a.time_of_impact.total_cmp(&b.time_of_impact))?;
        let mut normal = Vec3::from_array(intersection.normal.to_array()).normalize_or_zero();
        if normal.dot(direction) > 0.0 {
            normal = -normal;
        }
        (normal.dot(-direction) > 0.16).then_some(Contact {
            position: start + direction * intersection.time_of_impact,
            normal,
        })
    }
}

struct Stamp {
    draw: HardwareDrawItem3D,
    center: Vec3,
    extent: Vec3,
}

struct Builder<'a> {
    surface: &'a CaveContactSurface,
    recipe: &'a RockRecipe,
    density: f32,
    stamps: [Stamp; 3],
    material: RockMaterial,
    bedding: RockBedding,
    seed: u64,
    occupied: Vec<Vec3>,
    draw: HardwareDrawItem3D,
    stats: CaveDressingStats,
}

pub(super) fn build(
    surface: &CaveContactSurface,
    recipe: &RockRecipe,
) -> Result<(HardwareDrawItem3D, LiveRockMaterial, CaveDressingStats), String> {
    let material = RockMaterial::from_recipe(recipe);
    let baked = material.live();
    let mut builder = Builder {
        surface,
        recipe,
        density: recipe.structure.embedded_dressing.unwrap_or_default(),
        stamps: [
            stamp(recipe, RockSilhouette::Natural, 0)?,
            stamp(recipe, RockSilhouette::JointBlock, 1)?,
            stamp(recipe, RockSilhouette::JointBlock, 2)?,
        ],
        material,
        bedding: RockBedding::from_recipe(recipe),
        seed: recipe.shape_seed.unwrap_or(recipe.seed),
        occupied: Vec::new(),
        draw: HardwareDrawItem3D {
            vertices: Vec::new(),
            indices: Vec::new(),
            model_matrix: Mat4::IDENTITY,
            albedo_color: [1.0; 4],
            roughness: material.roughness,
            metallic: 0.0,
            emission: [0.0; 3],
            skin_palette_index: None,
            cast_shadows: true,
        },
        stats: CaveDressingStats::default(),
    };

    builder.dress_portals();
    if builder.density > 0.0 {
        builder.dress_interior();
    }
    Ok((builder.draw, baked, builder.stats))
}

fn stamp(recipe: &RockRecipe, silhouette: RockSilhouette, index: u64) -> Result<Stamp, String> {
    let mut piece =
        RockRecipe::preset(recipe.formation, 1.0, 0.75, splitmix64(recipe.seed ^ index));
    piece.output = RockOutput::SingleStone;
    piece.silhouette = silhouette;
    piece.subdivisions = if matches!(silhouette, RockSilhouette::Natural) {
        2
    } else {
        4
    };
    let (draw, _) = cook_rock_preview_draw(&piece)?;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for vertex in &draw.vertices {
        let p = Vec3::from_array(vertex.position);
        min = min.min(p);
        max = max.max(p);
    }
    Ok(Stamp {
        draw,
        center: (min + max) * 0.5,
        extent: (max - min).max(Vec3::splat(0.01)),
    })
}

impl Builder<'_> {
    fn random(&mut self) -> f32 {
        self.seed = splitmix64(self.seed);
        ((self.seed >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    fn dress_portals(&mut self) {
        let Some(main) = self.recipe.passages.first() else {
            return;
        };
        let points = &main.waypoints_m;
        let endpoints = [
            (points[0], points[1]),
            (points[points.len() - 1], points[points.len() - 2]),
        ];
        for (endpoint, (tip, inner)) in endpoints.into_iter().enumerate() {
            let tip = Vec3::from_array(tip);
            let inward = horizontal(Vec3::from_array(inner) - tip);
            let side = Vec3::Y.cross(inward);
            let ledge_scale = self.recipe.structure.portal_ledge_m.unwrap_or_default();
            for sign in [-1.0, 1.0] {
                let portal_limit = self.stats.portal + 25;
                if ledge_scale > 0.0 {
                    let runs = self.dress_portal_ledge(
                        tip,
                        inward,
                        side * sign,
                        main.half_width_m,
                        ledge_scale,
                    );
                    self.stats.portal_ledges[endpoint] += runs;
                }
                if self.density <= 0.0 {
                    continue;
                }
                for row in 0..10 {
                    let height = 0.24 + row as f32 * 0.29 + (self.random() - 0.5) * 0.17;
                    let offset = sign * (main.half_width_m + 0.17 + self.random() * 1.13);
                    let start = tip - inward * 1.25 + side * offset + Vec3::Y * height;
                    let span = (0.35 + self.random() * 0.58) * (1.0 - row as f32 * 0.051);
                    if ledge_scale > 0.0 {
                        // Keep upper blocks sparse and angular. The continuities below
                        // are supplied by the ledges and their broken ends.
                        if row % 3 != 1 && self.stats.portal + 4 < portal_limit {
                            self.cluster(start, inward, 4.4, span * 0.73, SurfaceKind::Portal);
                        }
                    } else {
                        self.cluster(start, inward, 4.4, span, SurfaceKind::Portal);
                    }
                }
                for step in 0..12 {
                    let distance = -1.72 + step as f32 * 0.31 + self.random() * 0.24;
                    let lateral = sign * (main.half_width_m + 0.12 + self.random() * 1.40);
                    let start = tip + inward * distance + side * lateral + Vec3::Y * 2.75;
                    let span = 0.16 + self.random().powf(1.4) * 0.45;
                    self.cluster(start, Vec3::NEG_Y, 3.45, span, SurfaceKind::Floor);
                }
            }
        }
    }

    fn dress_portal_ledge(
        &mut self,
        tip: Vec3,
        inward: Vec3,
        flank: Vec3,
        half_width: f32,
        scale: f32,
    ) -> usize {
        // Both bands start high against the face and feather downhill and
        // sideways. A cross-section always has independent host contacts at
        // its root and toe. Gaps split a shelf, so it cannot span an opening.
        let mut runs = 0;
        for band in [0.0, 1.0] {
            let chip_limit = self.stats.portal + 8;
            let mut previous: Option<[Vec3; 4]> = None;
            let mut connected = false;
            for step in 0..10 {
                let t = step as f32 / 9.0;
                let fracture = (self.random() - 0.5) * 0.20;
                let setback = 0.03 + band * 0.59 + t * 1.39 + fracture;
                let lateral = half_width + 0.27 + t * 1.82 + band * 0.19;
                let root = tip - inward * setback + flank * lateral;
                let envelope = (t * 5.6 + 0.25).min(1.0) * (1.0 - t * 0.94);
                let width = scale * (0.34 + 0.79 * envelope) * (1.0 + fracture);
                let toe = root - inward * width;
                let section = self.portal_section(root, toe, inward, width, envelope, fracture);
                let pair = previous
                    .zip(section)
                    .filter(|(a, b)| a[0].distance(b[0]).max(a[3].distance(b[3])) < 0.92);
                if let Some((a, b)) = pair {
                    if !connected {
                        self.ledge_face(a, -flank, 1);
                        runs += 1;
                    }
                    for edge in 0..3 {
                        self.ledge_face(
                            [a[edge], b[edge], b[edge + 1], a[edge + 1]],
                            -inward,
                            edge,
                        );
                    }
                } else if connected && let Some(end) = previous {
                    self.ledge_face(end, flank, 1);
                }
                connected = pair.is_some();
                if connected && let Some([_, _, _, toe]) = section {
                    // Chips shrink toward the road-facing end and fan out into
                    // the scree below the parent bed.
                    for chip in 0..2 {
                        if self.stats.portal >= chip_limit {
                            break;
                        }
                        let size =
                            width * (0.46 - chip as f32 * 0.12) * (0.75 + self.random() * 0.65);
                        let target = toe - inward * (chip as f32 * 0.16 + self.random() * 0.15)
                            + flank * ((self.random() - 0.46) * 0.46);
                        if let Some(hit) =
                            self.surface
                                .probe(target + Vec3::Y * 0.8, Vec3::NEG_Y, 1.60)
                            && valid_contact(hit, SurfaceKind::Floor)
                        {
                            self.embed(hit, size, size * 0.70, SurfaceKind::Portal);
                        }
                    }
                }
                previous = section;
            }
            if connected && let Some(end) = previous {
                self.ledge_face(end, flank, 1);
            }
        }
        runs
    }

    fn portal_section(
        &self,
        root: Vec3,
        toe: Vec3,
        inward: Vec3,
        width: f32,
        envelope: f32,
        fracture: f32,
    ) -> Option<[Vec3; 4]> {
        let contact = |point| self.surface.probe(point + Vec3::Y * 6.0, Vec3::NEG_Y, 8.0);
        let root = contact(root)?;
        let toe = contact(toe)?;
        if root.position.y - toe.position.y > 1.30
            || !self.clear_of_tread(toe.position, width, width, SurfaceKind::Portal)
        {
            return None;
        }
        let (crest_height, lip_drop) = match self.recipe.formation {
            RockFormation::ColumnarBasalt => (0.41, 0.60),
            RockFormation::LayeredSandstone => (0.20, 0.38),
            _ => (0.32, 0.51),
        };
        let crest = root.position.lerp(toe.position, 0.71)
            + Vec3::Y * width * (crest_height + envelope * 0.49 + fracture);
        Some([
            root.position - Vec3::Y * 0.075,
            crest,
            crest - inward * width * 0.19 - Vec3::Y * width * lip_drop,
            toe.position - Vec3::Y * 0.065,
        ])
    }

    fn ledge_face(&mut self, corners: [Vec3; 4], out: Vec3, edge: usize) {
        let facing = if edge == 0 { Vec3::Y } else { out };
        let [a, b, c, d] = corners;
        let scale = a.distance(b).min(a.distance(d));
        let chip = (a.x * 21.8 + a.z * 14.3 + a.y * 3.6).sin();
        // Chip the middle of each facet independently. The shared profile
        // edges stay exact, including where the rock dives back into the cliff.
        let middle = a.lerp(b, 0.5 + chip * 0.16).lerp(d.lerp(c, 0.47), 0.53)
            + facing * scale * (0.13 + chip * 0.20);
        for (a, b) in [(a, b), (b, c), (c, d), (d, a)] {
            let c = middle;
            let cross = (b - a).cross(c - a);
            if cross.length_squared() < 1e-10 {
                continue;
            }
            let (normal, vertices) = if cross.dot(facing) < 0.0 {
                (-cross.normalize(), [a, c, b])
            } else {
                (cross.normalize(), [a, b, c])
            };
            let start = self.draw.vertices.len() as u32;
            for position in vertices {
                let strata = self.bedding.sample(position);
                let exposure = [0.93, 0.67, 0.45][edge];
                let masks = RockMaterialMasks {
                    mineral: strata,
                    strata,
                    deposition: if edge == 2 { 0.30 } else { 0.075 },
                    crevice_ao: exposure,
                    fracture_age: 0.38,
                    moisture: (1.0 - exposure) * 0.43,
                    erosion: 0.18,
                    coatings: [0.0; 3],
                };
                let surface = self.material.sample(position, masks);
                self.draw.vertices.push(HardwareVertex3D {
                    position: position.to_array(),
                    normal: normal.to_array(),
                    uv: [position.x, position.z],
                    color: Vec3::from_array(surface.albedo).extend(1.0).to_array(),
                    joints: masks.packed(),
                    weights: position.extend(exposure).to_array(),
                });
            }
            self.draw.indices.extend(start..start + 3);
        }
    }

    fn dress_interior(&mut self) {
        let mut stations = 0;
        for passage in &self.recipe.passages {
            for pair in passage.waypoints_m.windows(2) {
                let a = Vec3::from_array(pair[0]);
                let b = Vec3::from_array(pair[1]);
                let along = horizontal(b - a);
                let side = Vec3::Y.cross(along);
                let count = ((b.xz() - a.xz()).length() / 0.64).ceil().clamp(1.0, 18.0) as usize;
                for index in 0..count {
                    if stations >= MAX_STATIONS || self.stats.total() >= MAX_STONES {
                        return;
                    }
                    stations += 1;
                    let t = (index as f32 + 0.27 + self.random() * 0.46) / count as f32;
                    let point = a.lerp(b, t);
                    let fracture = if matches!(self.recipe.formation, RockFormation::ColumnarBasalt)
                    {
                        1.18
                    } else {
                        0.87
                    };
                    for sign in [-1.0, 1.0] {
                        let out = side * sign;
                        let overhang = self.random();
                        let height = 0.32 + overhang * (passage.headroom_m - 0.35);
                        let span = (0.18 + self.random() * 0.48) * fracture;
                        let probability = 0.40 + self.density * 0.48;
                        if self.random() < probability {
                            self.cluster(
                                point + Vec3::Y * height,
                                out,
                                passage.half_width_m + 1.4,
                                span,
                                SurfaceKind::Wall,
                            );
                        }
                        let margin = passage.half_width_m * (0.62 + self.random() * 0.44);
                        let floor_span = 0.11 + self.random() * 0.17;
                        self.cluster(
                            point + out * margin + Vec3::Y * 0.63,
                            Vec3::NEG_Y,
                            0.92,
                            floor_span,
                            SurfaceKind::Floor,
                        );
                    }
                    if matches!(self.recipe.formation, RockFormation::ColumnarBasalt)
                        || self.random() < 0.53
                    {
                        let drift = (self.random() - 0.5) * passage.half_width_m * 0.87;
                        let grit = 0.13 + self.random() * 0.070;
                        self.cluster(
                            point + side * drift + Vec3::Y * 0.51,
                            Vec3::NEG_Y,
                            0.76,
                            grit,
                            SurfaceKind::Floor,
                        );
                    }
                    if self.random() < 0.72 * self.density {
                        let drift = (self.random() - 0.5) * passage.half_width_m * 1.45;
                        let span = (0.17 + self.random() * 0.37) * fracture;
                        self.cluster(
                            point + side * drift + Vec3::Y * 1.34,
                            Vec3::Y,
                            passage.headroom_m + passage.vault_rise_m + 0.50,
                            span,
                            SurfaceKind::Ceiling,
                        );
                    }
                }
            }
        }
    }

    fn cluster(&mut self, start: Vec3, direction: Vec3, range: f32, width: f32, kind: SurfaceKind) {
        let Some(contact) = self.surface.probe(start, direction, range) else {
            return;
        };
        if !valid_contact(contact, kind) {
            return;
        }
        let depth = width * 0.86;
        self.embed(contact, width, depth, kind);
        let tangent = fall_line(contact.normal);
        let along = contact.normal.cross(tangent);

        // Satellites of descending size overlap the parent footprint. Each
        // gets its own ray, so a ledge or corner cannot leave pieces hanging.
        let satellites = match kind {
            SurfaceKind::Portal => 4,
            SurfaceKind::Wall => 2,
            SurfaceKind::Ceiling | SurfaceKind::Floor => 1,
        };
        for index in 0..satellites {
            let angle = self.random() * std::f32::consts::TAU;
            let distance = width * (0.33 + self.random() * 0.36);
            let target =
                contact.position + (tangent * angle.cos() + along * angle.sin()) * distance;
            let offset = target + contact.normal * 0.33;
            let Some(side) = self.surface.probe(offset, -contact.normal, 0.76) else {
                continue;
            };
            if side.normal.dot(contact.normal) > 0.37 && valid_contact(side, kind) {
                let chip = width * (0.42 + self.random() * 0.30) * 0.79_f32.powi(index);
                self.embed(side, chip, chip * 0.92, kind);
            }
        }
    }

    fn embed(&mut self, contact: Contact, width: f32, depth: f32, kind: SurfaceKind) {
        let width = width.max(0.055);
        let depth = match kind {
            SurfaceKind::Floor => depth.min(0.19),
            SurfaceKind::Ceiling => depth.min(0.41),
            _ => depth,
        };
        let full = match kind {
            SurfaceKind::Portal => self.stats.portal >= 112,
            SurfaceKind::Wall => self.stats.walls >= 94,
            SurfaceKind::Ceiling => self.stats.ceiling >= 46,
            SurfaceKind::Floor => self.stats.floor >= 98,
        };
        if full
            || self.stats.total() >= MAX_STONES
            || !self.clear_of_tread(contact.position, width, depth, kind)
            || self
                .occupied
                .iter()
                .any(|p| p.distance_squared(contact.position) < (width * 0.23).max(0.062).powi(2))
        {
            return;
        }

        let angle = self.random() * std::f32::consts::TAU;
        let height_scale = 0.62 + self.random() * 0.71;
        let fracture = matches!(self.recipe.formation, RockFormation::ColumnarBasalt);
        let template = if width < 0.20 {
            0
        } else if fracture && !matches!(kind, SurfaceKind::Floor) {
            1 + usize::from(self.random() > 0.51)
        } else {
            (self.random() * 3.0) as usize
        };
        let stamp = &self.stamps[template.min(2)];
        let orientation =
            Quat::from_rotation_arc(Vec3::Y, contact.normal) * Quat::from_rotation_y(angle);
        let scale = Vec3::new(width, depth, width * height_scale) / stamp.extent;
        let mut root_profile = [0.0; 4];
        let mut supported = 0;
        for (corner, [x, z]) in [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]
            .into_iter()
            .enumerate()
        {
            let offset =
                orientation * Vec3::new(x * width * 0.34, 0.0, z * width * height_scale * 0.34);
            let base = contact.position + offset;
            if let Some(root) =
                self.surface
                    .probe(base + contact.normal * 0.29, -contact.normal, 0.63)
                && root.normal.dot(contact.normal) >= 0.48
            {
                let displacement = (root.position - base).dot(contact.normal);
                if displacement.abs() <= (width * 0.26).max(0.09) {
                    root_profile[corner] = displacement;
                    supported += 1;
                }
            }
        }
        if supported < 2 && width > 0.31 {
            return;
        }
        let embed = match kind {
            SurfaceKind::Portal => 0.35,
            SurfaceKind::Wall => 0.31,
            SurfaceKind::Ceiling => 0.34,
            SurfaceKind::Floor => 0.23,
        };
        let origin = contact.position - contact.normal * depth * embed;
        let start = self.draw.vertices.len() as u32;
        for vertex in &stamp.draw.vertices {
            let relative = Vec3::from_array(vertex.position) - stamp.center;
            let anchor = (relative / stamp.extent + Vec3::splat(0.5)).clamp(Vec3::ZERO, Vec3::ONE);
            let low = root_profile[0] + (root_profile[1] - root_profile[0]) * anchor.x;
            let high = root_profile[2] + (root_profile[3] - root_profile[2]) * anchor.x;
            let contact_offset = (low + (high - low) * anchor.z) * (1.0 - anchor.y * 0.72);
            let position =
                origin + orientation * (relative * scale) + contact.normal * contact_offset;
            let normal = (orientation * (Vec3::from_array(vertex.normal) / scale))
                .normalize_or(contact.normal);
            let exposure = (relative.y / stamp.extent.y + 0.35).clamp(0.0, 1.0);
            let strata = self.bedding.sample(position);
            let masks = RockMaterialMasks {
                mineral: strata,
                strata,
                deposition: (1.0 - exposure) * 0.38 + contact.normal.y.max(0.0) * 0.11,
                crevice_ao: 0.56 + 0.44 * exposure,
                fracture_age: 0.44,
                moisture: if fracture { 0.22 } else { 0.10 },
                erosion: 0.2,
                coatings: [0.0; 3],
            };
            let surface = self.material.sample(position, masks);
            let tone = 0.71 + exposure * 0.30;
            self.draw.vertices.push(HardwareVertex3D {
                position: position.to_array(),
                normal: normal.to_array(),
                uv: [position.x, position.z],
                color: (Vec3::from_array(surface.albedo) * tone)
                    .extend(1.0)
                    .to_array(),
                joints: masks.packed(),
                weights: position.extend(0.37 + exposure * 0.59).to_array(),
            });
        }
        self.draw
            .indices
            .extend(stamp.draw.indices.iter().map(|&index| start + index));
        self.occupied.push(contact.position);
        match kind {
            SurfaceKind::Portal => self.stats.portal += 1,
            SurfaceKind::Wall => self.stats.walls += 1,
            SurfaceKind::Ceiling => self.stats.ceiling += 1,
            SurfaceKind::Floor => self.stats.floor += 1,
        }
    }

    fn clear_of_tread(&self, position: Vec3, width: f32, depth: f32, kind: SurfaceKind) -> bool {
        if matches!(kind, SurfaceKind::Floor) && depth < 0.14 {
            return true;
        }
        self.recipe
            .passages
            .iter()
            .enumerate()
            .all(|(path, passage)| {
                passage
                    .waypoints_m
                    .windows(2)
                    .enumerate()
                    .all(|(segment, pair)| {
                        let [a, b] = [pair[0], pair[1]].map(Vec3::from_array);
                        let line = (b - a).xz();
                        let length = line.length().max(0.001);
                        let extend_start = if path == 0 && segment == 0 {
                            -2.4 / length
                        } else {
                            0.0
                        };
                        let extend_end = if path == 0 && segment + 2 == passage.waypoints_m.len() {
                            2.4 / length
                        } else {
                            0.0
                        };
                        let t = ((position.xz() - a.xz()).dot(line) / length.powi(2))
                            .clamp(extend_start, 1.0 + extend_end);
                        let center = a.lerp(b, t);
                        let near = position.xz().distance(center.xz()) < 0.48 + width * 0.55;
                        !near || position.y - depth * 0.36 > center.y + 1.81
                    })
            })
    }
}

fn horizontal(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z).normalize_or(Vec3::X)
}

fn fall_line(normal: Vec3) -> Vec3 {
    (Vec3::Y - normal * normal.y).normalize_or(Vec3::X)
}

fn valid_contact(contact: Contact, kind: SurfaceKind) -> bool {
    match kind {
        SurfaceKind::Portal => contact.normal.y > -0.30,
        SurfaceKind::Wall => contact.normal.y.abs() < 0.76,
        SurfaceKind::Ceiling => contact.normal.y < -0.40,
        SurfaceKind::Floor => contact.normal.y > 0.44,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::rock_recipe::RockPassageSpec;

    #[test]
    fn rockforge_breakdown_straddles_its_sampled_wall() {
        let mesh = RoadPatchMesh {
            positions_m: vec![
                [0.0, -1.0, -4.0],
                [0.0, 4.0, -4.0],
                [0.0, 4.0, 4.0],
                [0.0, -1.0, 4.0],
            ],
            triangle_indices: vec![0, 1, 2, 0, 2, 3],
        };
        let support = CaveContactSurface::new(&[mesh]).unwrap();
        let mut recipe = RockRecipe::preset(RockFormation::ColumnarBasalt, 5.0, 3.0, 83);
        recipe.output = RockOutput::Cave;
        recipe.structure.embedded_dressing = Some(1.0);
        recipe.passages.push(RockPassageSpec {
            waypoints_m: vec![[-1.12, 0.0, -2.1], [-1.12, 0.0, 2.1]],
            half_width_m: 0.92,
            headroom_m: 1.94,
            vault_rise_m: 0.25,
            flat_floor_allowance_m: 0.10,
        });
        let (draw, _, stats) = build(&support, &recipe).unwrap();
        let (replay, _, replay_stats) = build(&support, &recipe).unwrap();
        assert!(stats.walls > 6);
        assert_eq!(stats.ceiling + stats.floor, 0);
        assert_eq!(stats, replay_stats);
        assert_eq!(draw.indices, replay.indices);
        assert!(
            draw.vertices
                .iter()
                .zip(&replay.vertices)
                .all(|(a, b)| a.position == b.position)
        );
        assert!(draw.indices.chunks_exact(3).any(|triangle| {
            let x = [triangle[0], triangle[1], triangle[2]]
                .map(|i| draw.vertices[i as usize].position[0]);
            x.into_iter().any(|v| v < -0.002) && x.into_iter().any(|v| v > 0.002)
        }));
    }
}
