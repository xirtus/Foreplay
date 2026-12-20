// SPDX-License-Identifier: MPL-2.0
//! Seeded outcrop forms assembled from beds, joint-bounded blocks and worn clasts.

use foreplay_ir::rock_recipe::{RockRecipe, RockSilhouette};

use super::{recipe::project_silhouette_part, *};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartBody {
    Bed,
    Shard,
    Block,
    Cobble,
}

#[derive(Clone, Copy)]
pub(super) struct SilhouettePart {
    id: usize,
    offset: Vec3,
    pub(super) half_extent: Vec3,
    pub(super) frame: Quat,
    body: PartBody,
    lean: Vec2,
    joint_phase: f32,
    joint_spacing: f32,
}

impl SilhouettePart {
    pub(super) fn projection_ray(self, unit_ray: Vec3) -> Vec3 {
        (self.frame * (unit_ray * self.half_extent)).normalize()
    }

    pub(super) fn projection_lookup(self, point: Vec3) -> Vec3 {
        (self.frame.conjugate() * point) / self.half_extent
    }

    pub(super) fn roundness(self) -> f32 {
        match self.body {
            PartBody::Bed => 0.12,
            PartBody::Shard => 0.07,
            PartBody::Block => 0.11,
            PartBody::Cobble => 0.80,
        }
    }

    pub(super) fn bedding_relief_scale(self) -> f32 {
        if self.body == PartBody::Shard {
            0.12
        } else {
            1.0
        }
    }

    pub(super) fn base_distance(self, p: Vec3, ellipsoid: f32, roundness: f32) -> f32 {
        let radii = self.half_extent;
        let q = p / radii;
        let elevation = q.y.clamp(-1.0, 1.0);
        let section = q.xz() - self.lean * elevation;
        let span = radii.x.min(radii.z);
        let cap = p.y.abs() - radii.y;

        let primary = match self.body {
            PartBody::Bed => {
                let edge = (section.length() - (1.0 - 0.10 * elevation)) * span;
                edge.max(cap)
            }
            PartBody::Shard => {
                let taper = 1.0 - 0.45 * ramp(-0.60, 1.0, elevation);
                let joint_bound = (section.abs().max_element() - taper) * span;
                joint_bound.max(cap)
            }
            PartBody::Block => {
                let joint_bound = (section.abs().max_element() - (1.0 - 0.10 * elevation)) * span;
                joint_bound.max(cap)
            }
            PartBody::Cobble => {
                let squashed_len = (section.length_squared() + q.y.powi(4)).sqrt();
                let uneven_profile = 1.0 - 0.10 * q.x.clamp(-1.0, 1.0) * q.y.abs().min(1.0);
                return mix(
                    (squashed_len - uneven_profile) * span,
                    ellipsoid,
                    0.55 * roundness,
                );
            }
        };
        mix(primary, ellipsoid, roundness)
    }

    /// Shallow, local cuts along two joint directions. The discontinuous patches preserve
    /// large faces and supply secondary cracks without moving every surface vertex.
    pub(super) fn joint_groove(self, p: Vec3) -> (f32, f32) {
        let q = p / self.half_extent;
        let vertical = if self.body == PartBody::Bed {
            0.18
        } else {
            0.06
        };
        let seam = |axis: f32, termination: f32, phase: f32| {
            let plane = axis / self.joint_spacing + phase;
            let position = (plane - plane.round()).abs();
            let patch = ramp(0.10, 0.65, termination) * (1.0 - ramp(0.72, 1.25, termination));
            (1.0 - ramp(0.025, 0.11, position)) * patch
        };
        let a = seam(
            q.x + q.z * 0.24 + q.y * vertical,
            (q.z + q.y * 0.42).abs(),
            self.joint_phase,
        );
        let b = seam(
            q.z - q.x * 0.22,
            (q.x - q.y * 0.31).abs(),
            self.joint_phase + 0.38,
        );
        let strength = a.max(b * 0.72);
        let scale = self.half_extent.min_element();
        let depth = if self.body == PartBody::Cobble {
            0.012
        } else {
            0.082
        };
        (scale * depth * strength, strength)
    }
}

struct OutcropLayout {
    radius: f32,
    height: f32,
    bedding_tilt: Quat,
    joint_yaw_rad: f32,
    joint_spacing: f32,
    rng: SeedTreeRng,
    parts: Vec<SilhouettePart>,
}

impl OutcropLayout {
    fn new(recipe: &RockRecipe) -> Self {
        let strike = (recipe.bedding_strike_deg + 90.0).to_radians();
        let dip = recipe.bedding_dip_deg.clamp(-30.0, 30.0).to_radians();
        let cap_normal = Vec3::new(
            dip.sin() * strike.cos(),
            dip.cos(),
            dip.sin() * strike.sin(),
        );
        Self {
            radius: recipe.diameter_m * 0.5,
            height: recipe.height_m,
            bedding_tilt: Quat::from_rotation_arc(Vec3::Y, cap_normal),
            joint_yaw_rad: recipe.structure.joint_azimuth_deg.to_radians(),
            joint_spacing: 3.2 / f32::from(recipe.fracture_count.unwrap_or(5)).sqrt(),
            rng: SeedTreeRng::from_seed(splitmix64(
                recipe.shape_seed.unwrap_or(recipe.seed) ^ 0x4f55_5443_524f_50,
            )),
            parts: Vec::new(),
        }
    }

    fn add(&mut self, body: PartBody, offset: Vec3, extent: Vec3, yaw: f32) {
        let tilt = if body == PartBody::Bed {
            self.bedding_tilt
        } else {
            Quat::IDENTITY
        };
        let twist = yaw + self.joint_yaw_rad + self.rng.range_f32(-0.075, 0.075);
        self.parts.push(SilhouettePart {
            id: self.parts.len(),
            offset: offset * Vec3::new(self.radius, self.height, self.radius),
            half_extent: (extent * Vec3::new(self.radius, self.height, self.radius))
                .max(Vec3::new(0.010, 0.005, 0.010)),
            frame: tilt * Quat::from_rotation_y(twist),
            body,
            lean: Vec2::new(
                self.rng.range_f32(-0.15, 0.15),
                self.rng.range_f32(-0.13, 0.13),
            ),
            joint_phase: self.rng.next_f32(),
            joint_spacing: self.joint_spacing,
        });
    }

    fn leaning_shard(&mut self, offset: Vec3, extent: Vec3, yaw: f32, rake: f32) {
        self.add(PartBody::Shard, offset, extent, yaw);
        let part = self.parts.last_mut().expect("a shard was just added");
        part.frame = Quat::from_rotation_z(rake.to_radians()) * part.frame;
    }

    fn talus_outcrop(&mut self) {
        self.leaning_shard(
            Vec3::new(0.04, -0.03, 0.01),
            Vec3::new(0.31, 0.53, 0.39),
            0.19,
            -11.0,
        );
        for (x, rise, width, rake) in [
            (-0.57, 0.43, 0.32, -31.0),
            (-0.35, 0.65, 0.30, -26.0),
            (0.33, 0.72, 0.28, 19.0),
            (0.54, 0.46, 0.31, 24.0),
        ] {
            let z = self.rng.range_f32(-0.18, 0.12);
            self.leaning_shard(
                Vec3::new(x, -0.48 + rise * 0.46, z),
                Vec3::new(width, rise * 0.50, 0.39),
                x * 0.53,
                rake,
            );
        }
        for x in [-0.77, -0.43, -0.08, 0.25, 0.65] {
            let height = self.rng.range_f32(0.14, 0.25);
            let z = self.rng.range_f32(0.29, 0.48);
            self.add(
                PartBody::Block,
                Vec3::new(x, -0.48 + height * 0.42, z),
                Vec3::new(0.22, height * 0.57, 0.24),
                x * 0.72,
            );
        }
    }

    fn block_wall(&mut self) {
        let row_count = 3 + usize::from(self.rng.next_u64() % 3 == 0);
        let course_height = 1.0 / row_count as f32;
        for row in 0..row_count {
            let count = 3 + (row % 2);
            let width = 1.92 / count as f32;
            for column in 0..count {
                let x = -0.96 + width * (column as f32 + 0.5);
                let y = -0.5 + course_height * (row as f32 + 0.5);
                let setback = self.rng.range_f32(-0.12, 0.08) - row as f32 * 0.055;
                let head = self.rng.range_f32(0.94, 1.08);
                let yaw = self.rng.range_f32(-0.16, 0.16);
                self.add(
                    PartBody::Block,
                    Vec3::new(x, y, setback),
                    Vec3::new(width * 0.515, course_height * 0.54 * head, 0.34),
                    yaw,
                );
            }
        }
    }

    fn raked_slabs(&mut self) {
        for (x, y, z, span) in [
            (-0.25, -0.13, -0.26, 0.62),
            (0.0, -0.02, -0.05, 0.70),
            (0.09, -0.19, 0.22, 0.53),
            (0.30, -0.29, 0.46, 0.30),
        ] {
            let rake = self.rng.range_f32(-65.0, -52.0);
            self.leaning_shard(Vec3::new(x, y, z), Vec3::new(0.15, span, 0.34), -0.12, rake);
        }
    }

    fn shard_cluster(&mut self) {
        for (x, z, rise, rake) in [
            (-0.54, 0.02, 0.64, 21.0),
            (-0.27, -0.21, 0.83, 7.0),
            (-0.01, -0.04, 1.02, -9.0),
            (0.37, -0.22, 0.82, -19.0),
            (0.19, 0.38, 0.51, -23.0),
            (-0.37, 0.31, 0.38, 18.0),
        ] {
            let width = self.rng.range_f32(0.22, 0.36);
            self.leaning_shard(
                Vec3::new(x, -0.50 + rise * 0.48, z),
                Vec3::new(width, rise * 0.51, 0.27),
                x * 0.57,
                rake,
            );
        }
    }

    fn rock_window(&mut self) {
        for side in [-1.0, 1.0] {
            self.leaning_shard(
                Vec3::new(side * 0.50, -0.09, side * 0.02),
                Vec3::new(0.38, 0.45, 0.44),
                side * 0.05,
                side * 9.0,
            );
            self.add(
                PartBody::Block,
                Vec3::new(side * 0.60, -0.35, 0.03),
                Vec3::new(0.36, 0.16, 0.49),
                side * 0.1,
            );
        }
        self.add(
            PartBody::Bed,
            Vec3::new(0.01, 0.34, 0.0),
            Vec3::new(0.69, 0.10, 0.45),
            0.08,
        );
        self.add(
            PartBody::Bed,
            Vec3::new(-0.08, 0.44, -0.04),
            Vec3::new(0.55, 0.075, 0.34),
            -0.08,
        );
    }

    fn beds(&mut self, arch: bool) {
        let stack_seed = self.rng.next_u64();
        let bed_count = 4 + usize::try_from(stack_seed % 2).expect("one bit fits in usize");
        if arch {
            // Two jointed abutments share the same beds and converge toward the span.
            let yaw = self.rng.range_f32(-0.14, 0.14);
            for (side, z) in [(-1.0, -0.06), (1.0, 0.06)] {
                let depth = self.rng.range_f32(0.42, 0.55);
                for i in 0..bed_count {
                    let layer = i as f32 / bed_count as f32;
                    let x = side * mix(0.77, 0.54, layer);
                    let y = -0.42 + layer * 0.64;
                    self.add(
                        PartBody::Bed,
                        Vec3::new(x, y, z),
                        Vec3::new(
                            mix(0.32, 0.26, layer),
                            0.34 / bed_count as f32 + 0.04,
                            depth,
                        ),
                        yaw,
                    );
                }
            }
            // The wider resistant beds span across the converging supports.
            self.add(
                PartBody::Bed,
                Vec3::new(0.03, 0.244, -0.07),
                Vec3::new(0.69, 0.126, 0.43),
                yaw,
            );
            self.add(
                PartBody::Bed,
                Vec3::new(-0.01, 0.394, 0.02),
                Vec3::new(0.76, 0.118, 0.36),
                yaw + 0.14,
            );
            return;
        }

        // Thickness and resistance vary by bed. More exposed upper plates have retreated
        // from the outer edge of the outcrop while the thick units support the stack.
        let mut thicknesses = [0.0; 5];
        for thickness in &mut thicknesses[..bed_count] {
            *thickness = self.rng.range_f32(0.77, 1.30);
        }
        let total: f32 = thicknesses[..bed_count].iter().sum();
        let mut floor = -0.5;
        let yaw = self.rng.range_f32(-0.50, 0.50);
        for (index, thickness) in thicknesses[..bed_count].iter().enumerate() {
            let height = thickness / total;
            let rank = index as f32 / (bed_count - 1) as f32;
            let competent = mix(0.93, 1.12, (*thickness - 0.77) / 0.53);
            let width = mix(0.97, 0.65, rank) * competent * self.rng.range_f32(0.92, 1.05);
            let drift = self.rng.range_f32(-0.15, 0.15);
            let z = self.rng.range_f32(-0.14, 0.14);
            self.add(
                PartBody::Bed,
                Vec3::new(drift, floor + 0.5 * height, z),
                Vec3::new(width, height * 0.58, width * (0.73 + z)),
                yaw + drift,
            );
            floor += height;
        }
    }
}

pub(super) fn silhouette_parts(recipe: &RockRecipe) -> Vec<SilhouettePart> {
    use PartBody as Body;
    use RockSilhouette as Shape;

    let mut layout = OutcropLayout::new(recipe);
    match recipe.silhouette {
        Shape::LayeredStack => layout.beds(false),
        Shape::LayeredArch => layout.beds(true),
        Shape::TalusOutcrop => layout.talus_outcrop(),
        Shape::BlockWall => layout.block_wall(),
        Shape::RakedSlabs => layout.raked_slabs(),
        Shape::ShardCluster => layout.shard_cluster(),
        Shape::RockWindow => layout.rock_window(),
        Shape::UprightShard => {
            let yaw = layout.rng.range_f32(-0.62, 0.62);
            layout.add(
                Body::Shard,
                Vec3::new(-0.11, 0.0, -0.05),
                Vec3::new(0.66, 0.50, 0.51),
                yaw,
            );
            layout.add(
                Body::Shard,
                Vec3::new(0.42, -0.15, 0.23),
                Vec3::new(0.39, 0.35, 0.36),
                yaw - 0.19,
            );
        }
        Shape::JointBlock => {
            let yaw = layout.rng.range_f32(-0.35, 0.35);
            let depth = layout.rng.range_f32(0.66, 0.93);
            layout.add(Body::Block, Vec3::ZERO, Vec3::new(1.0, 0.50, depth), yaw);
        }
        Shape::FlatCobble => {
            let yaw = layout.rng.range_f32(-0.75, 0.75);
            let depth = layout.rng.range_f32(0.56, 0.77);
            layout.add(Body::Cobble, Vec3::ZERO, Vec3::new(1.0, 0.50, depth), yaw);
        }
        Shape::CliffKit => {
            let yaw = layout.rng.range_f32(-0.25, 0.25);
            for i in 0..3 {
                let x = (i as f32 - 1.0) * 0.62;
                let peak = layout.rng.range_f32(0.72, 1.04);
                let depth = layout.rng.range_f32(0.38, 0.54);
                layout.add(
                    Body::Block,
                    Vec3::new(x, (peak - 1.0) * 0.5, -0.07 * i as f32),
                    Vec3::new(0.42, peak * 0.5, depth),
                    yaw,
                );
            }
            for i in 0..3 {
                let x = (i as f32 - 1.0) * 0.56;
                let z = layout.rng.range_f32(0.34, 0.53);
                let height = layout.rng.range_f32(0.16, 0.35);
                layout.add(
                    Body::Block,
                    Vec3::new(x, (height - 1.0) * 0.5, z),
                    Vec3::new(0.23, height * 0.5, 0.25),
                    yaw + x * 0.13,
                );
            }
        }
        Shape::Natural => {}
    }
    layout.parts
}

pub(super) fn cook_silhouette(recipe: &RockRecipe) -> Result<Vec<FracturedRockPiece>, RockError> {
    let grid = RockForgeGenerator::projection_grid(recipe.subdivisions);
    let seed = recipe.shape_seed.unwrap_or(recipe.seed);
    silhouette_parts(recipe)
        .into_iter()
        .map(|part| {
            let mut member = recipe.clone();
            member.diameter_m = part.half_extent.x * 2.0;
            member.height_m = part.half_extent.y * 2.0;
            member.shape_seed = Some(splitmix64(
                seed ^ (part.id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            ));
            member.geology_origin_m =
                (Vec3::from_array(recipe.geology_origin_m) + part.offset).to_array();
            for layer in &mut member.weathering {
                if let Some([bottom, top]) = &mut layer.height_range_m {
                    *bottom -= part.offset.y;
                    *top -= part.offset.y;
                }
            }
            let mesh = project_silhouette_part(&member, part, &grid)?;
            Ok(FracturedRockPiece {
                cell_index: part.id,
                world_offset: part.offset,
                mesh,
            })
        })
        .collect()
}
