//! Seed-bearing culms grown on the same wind and contact field as the blades.

use std::f32::consts::TAU;

use bevy_math::Vec3;

use super::{
    BladeLoads, GOLDEN_ANGLE, GrassBlade, GrassLod, GrassMesh, GrassPatch, GrassPose, GrassSpecies,
    GrassVertex, SpeciesProfile,
};

const CULM_STEPS: usize = 24;

struct Panicle {
    count: usize,
    height_m: f32,
    head_m: f32,
    spread_m: f32,
    grain_m: f32,
    grain: Vec3,
}

impl Panicle {
    fn of(species: GrassSpecies) -> Self {
        match species {
            GrassSpecies::RedFescue => Self {
                count: 3,
                height_m: 0.48,
                head_m: 0.125,
                spread_m: 0.031,
                grain_m: 0.0064,
                grain: Vec3::new(0.29, 0.165, 0.065),
            },
            GrassSpecies::TuftedHairGrass => Self {
                count: 5,
                height_m: 0.76,
                head_m: 0.21,
                spread_m: 0.108,
                grain_m: 0.0031,
                grain: Vec3::new(0.34, 0.256, 0.114),
            },
            GrassSpecies::AmericanBeachgrass => Self {
                count: 4,
                height_m: 0.95,
                head_m: 0.19,
                spread_m: 0.0085,
                grain_m: 0.009,
                grain: Vec3::new(0.44, 0.308, 0.119),
            },
            GrassSpecies::KentuckyBluegrass => Self {
                count: 3,
                height_m: 0.36,
                head_m: 0.085,
                spread_m: 0.041,
                grain_m: 0.0038,
                grain: Vec3::new(0.176, 0.207, 0.069),
            },
        }
    }
}

pub(super) fn append(
    mesh: &mut GrassMesh,
    patch: &GrassPatch,
    lod: GrassLod,
    pose: GrassPose,
    maturity: f32,
) {
    let mut seed_head = Panicle::of(patch.species);
    seed_head.height_m *= patch.tall;
    seed_head.head_m *= patch.tall;
    let (stalk_stride, tier_stride, shoots) = match lod {
        GrassLod::Near => (2, 1, seed_head.count),
        GrassLod::Middle => (4, 2, seed_head.count.div_ceil(2)),
        GrassLod::Far => (8, 4, 1),
    };
    let mut profile = patch.species.profile();
    // The culm is stiffer than a lamina even after the panicle has caught the wind.
    profile.compliance *= 0.51;
    for source in &patch.blades[..shoots] {
        let mut culm = source.clone();
        let culm_id = patch.blades.len() as u32 + culm.id;
        culm.emergence *= 0.22;
        culm.arch = 0.16 + source.arch * 0.13;
        let root = pose.origin_m + culm.root_m;
        let loads = BladeLoads::new(root, &culm, profile, pose);
        let height = seed_head.height_m * (0.82 + 0.29 * source.variation) * maturity;
        let head_length = seed_head.head_m * maturity;
        let head_start = 1.0 - head_length / height;
        let mut stem = [root; CULM_STEPS + 1];
        let stem_color = profile
            .green
            .lerp(seed_head.grain, 0.38 + 0.49 * pose.senescence);
        let grain_color = profile
            .green
            .lerp(seed_head.grain, 0.62 + 0.38 * pose.senescence);
        let mut emitter = CulmEmitter {
            mesh,
            id: culm_id,
            stem_color,
            grain_color,
        };
        for step in 1..=CULM_STEPS {
            let t = (step as f32 - 0.5) / CULM_STEPS as f32;
            stem[step] = stem[step - 1] + loads.tangent(&culm, t) * (height / CULM_STEPS as f32);
        }
        for step in (stalk_stride..=CULM_STEPS).step_by(stalk_stride) {
            let t = step as f32 / CULM_STEPS as f32;
            let radius = (0.0015 - 0.00095 * t) * maturity;
            emitter.rod(stem[step - stalk_stride], stem[step], radius, radius * 0.88);
        }
        let packed = patch.species == GrassSpecies::AmericanBeachgrass;
        let tiers = if packed { 16 } else { 8 };
        let grains_per_tier = if lod == GrassLod::Near { 3 } else { 2 };
        for tier in (0..tiers).step_by(tier_stride) {
            let u = (tier as f32 + 0.35) / tiers as f32;
            let t = head_start + (1.0 - head_start) * u;
            let location = t * CULM_STEPS as f32;
            let sample = location.floor() as usize;
            let center = stem[sample].lerp(stem[sample + 1], location.fract());
            let up = loads.tangent(&culm, t);
            let side = up.any_orthonormal_vector();
            let front = up.cross(side);
            let width = match patch.species {
                GrassSpecies::AmericanBeachgrass => (4.0 * u * (1.0 - u)).powf(0.44),
                GrassSpecies::KentuckyBluegrass => (1.0 - u).powf(0.68),
                _ => (1.0 - u).sqrt() * (0.70 + 0.30 * (u * 8.5).sin().abs()),
            };
            let rank_angle = source.phase + tier as f32 * GOLDEN_ANGLE;
            let spread = seed_head.spread_m * width * maturity;
            for grain in 0..grains_per_tier {
                let angle = rank_angle + grain as f32 * TAU / 3.0;
                let (sine, cosine) = angle.sin_cos();
                let radial = side * cosine + front * sine;
                let extension = spread * (0.77 + 0.23 * (angle * 2.3).sin().abs());
                let branch_end = center + radial * extension + up * (extension * 0.47);
                let direction = (up + radial * if packed { 0.21 } else { 0.6 }).normalize();
                let kernel_length = seed_head.grain_m * maturity * (0.84 + 0.22 * cosine.abs());
                if packed {
                    emitter.rod(center, branch_end, 0.00058 * maturity, 0.00025 * maturity);
                } else {
                    let split = center.lerp(branch_end, 0.58) - up * (extension * 0.10);
                    emitter.rod(center, split, 0.00036 * maturity, 0.00027 * maturity);
                    emitter.rod(split, branch_end, 0.00027 * maturity, 0.00018 * maturity);
                    if lod == GrassLod::Near {
                        let lateral = up.cross(radial) * (0.18 * extension);
                        let branchlet = split.lerp(branch_end, 0.52) + lateral;
                        emitter.rod(split, branchlet, 0.00023 * maturity, 0.00016 * maturity);
                        emitter.grain(branchlet, direction, kernel_length * 0.85);
                    }
                }
                emitter.grain(branch_end, direction, kernel_length);
            }
        }
    }
}

/// A grama spike carries a single row of spikelets below its curved horizontal rachis.
pub(super) fn append_blue_grama(
    mesh: &mut GrassMesh,
    blades: &[GrassBlade],
    mut profile: SpeciesProfile,
    lod: GrassLod,
    pose: GrassPose,
    maturity: f32,
    tall: f32,
) {
    let (shoots, step_by, spike_stride) = match lod {
        GrassLod::Near => (5, 2, 1),
        GrassLod::Middle => (3, 4, 2),
        GrassLod::Far => (1, 8, 4),
    };
    profile.compliance *= 0.64;
    for source in &blades[..shoots] {
        let mut culm = source.clone();
        culm.emergence *= 0.19;
        culm.arch = 0.12 + source.arch * 0.09;
        let root = pose.origin_m + culm.root_m;
        let loads = BladeLoads::new(root, &culm, profile, pose);
        let length = tall * maturity * (0.245 + 0.178 * source.variation);
        let stem_color = profile
            .green
            .lerp(Vec3::new(0.31, 0.225, 0.083), 0.72 * pose.senescence);
        let grain_color =
            Vec3::new(0.208, 0.140, 0.063).lerp(Vec3::new(0.41, 0.285, 0.130), pose.senescence);
        let mut emitter = CulmEmitter {
            mesh,
            id: blades.len() as u32 + culm.id,
            stem_color,
            grain_color,
        };
        let mut center = root;
        let mut lower = root;
        for step in 1..=CULM_STEPS {
            let t = (step as f32 - 0.5) / CULM_STEPS as f32;
            center += loads.tangent(&culm, t) * (length / CULM_STEPS as f32);
            if step % step_by == 0 {
                let radius = (0.00083 - 0.00046 * t) * maturity;
                emitter.rod(lower, center, radius, radius * 0.88);
                lower = center;
            }
        }
        let axis = loads.tangent(&culm, 1.0);
        let plane = axis
            .cross(culm.direction)
            .normalize_or(axis.any_orthonormal_vector());
        let lateral = plane.cross(axis);
        let head_m = tall * maturity * (0.032 + 0.022 * source.variation);
        // A broad eyebrow curve, with the flowering units aligned on one side.
        let shape = |s: f32| {
            center + head_m * (lateral * (s - 0.17) + axis * (0.36 * s - 0.58 * s * s + 0.02))
        };
        let spikelets = 16;
        emitter.rod(center, shape(0.17), 0.00041 * maturity, 0.00036 * maturity);
        for i in (0..spikelets).step_by(spike_stride) {
            let u = i as f32 / spikelets as f32;
            let next = (i + spike_stride) as f32 / spikelets as f32;
            let start = shape(u);
            let radius = (0.00061 - 0.00029 * u) * maturity;
            emitter.rod(start, shape(next), radius, radius * 0.84);
            let hang = (-axis + lateral * 0.31 + plane * (0.16 * (u * 31.0).sin())).normalize();
            let grain_length = maturity * (0.0038 + 0.0034 * (u * std::f32::consts::PI).sin());
            emitter.grain(start, hang, grain_length);
            if lod == GrassLod::Near {
                let bristle = start + hang * grain_length * 0.68;
                emitter.rod(
                    bristle,
                    bristle + (hang + lateral * 0.36) * 0.0024 * maturity,
                    0.00014 * maturity,
                    0.00006 * maturity,
                );
            }
        }
    }
}

struct CulmEmitter<'a> {
    mesh: &'a mut GrassMesh,
    id: u32,
    stem_color: Vec3,
    grain_color: Vec3,
}

impl CulmEmitter<'_> {
    fn vertex(&mut self, center: Vec3, normal: Vec3, color: Vec3, u: f32, v: f32) {
        self.mesh.vertices.push(GrassVertex {
            position: center.to_array(),
            normal: normal.to_array(),
            color: color.to_array(),
            uv: [u, v],
            translucency: 0.19,
            blade_id: self.id,
        });
    }

    fn rod(&mut self, start: Vec3, end: Vec3, start_radius: f32, end_radius: f32) {
        let axis = (end - start).normalize_or(Vec3::Y);
        let side = axis.any_orthonormal_vector();
        let across = axis.cross(side);
        let base = self.mesh.vertices.len() as u32;
        for (v, position, radius) in [(0.0, start, start_radius), (1.0, end, end_radius)] {
            for (index, radial) in [side, across, -side, -across].into_iter().enumerate() {
                self.vertex(
                    position + radial * radius,
                    radial,
                    self.stem_color,
                    index as f32 * 0.25,
                    v,
                );
            }
        }
        for i in 0..4 {
            let a = base + i;
            let b = base + (i + 1) % 4;
            self.mesh.indices.extend([a, b, a + 4, b, b + 4, a + 4]);
        }
    }

    fn grain(&mut self, start: Vec3, axis: Vec3, length: f32) {
        let side = axis.any_orthonormal_vector();
        let across = axis.cross(side);
        let base = self.mesh.vertices.len() as u32;
        self.vertex(start, -axis, self.grain_color * 0.78, 0.5, 0.0);
        for (index, radial) in [side, across, -side, -across].into_iter().enumerate() {
            let position = start + axis * (length * 0.46) + radial * (length * 0.18);
            self.vertex(
                position,
                radial,
                self.grain_color,
                index as f32 * 0.25,
                0.46,
            );
        }
        self.vertex(
            start + axis * length,
            axis,
            self.grain_color * 1.15,
            0.5,
            1.0,
        );
        for i in 0..4 {
            let a = base + 1 + i;
            let b = base + 1 + (i + 1) % 4;
            self.mesh.indices.extend([base, b, a, a, b, base + 5]);
        }
    }
}
