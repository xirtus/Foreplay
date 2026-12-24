//! Metric grass tufts with nested LOD, folded blades and rooted deformation.
//!
//! A tuft is a deterministic seed and species recipe. Generate its mesh at the desired
//! age and field pose, or use the same tuft at several levels of detail without reseeding.

use std::f32::consts::TAU;

use bevy_math::{Quat, Vec3};

use crate::{grow::carry_normal, rng::Rng};

mod inflorescence;

const ARC_STEPS: usize = 24;
const GOLDEN_ANGLE: f32 = 2.399_963_1;

/// Species profiles model the shape of a single basal clump or patch of tillers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GrassSpecies {
    RedFescue,
    TuftedHairGrass,
    AmericanBeachgrass,
    KentuckyBluegrass,
}

impl GrassSpecies {
    pub const ALL: [Self; 4] = [
        Self::RedFescue,
        Self::TuftedHairGrass,
        Self::AmericanBeachgrass,
        Self::KentuckyBluegrass,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::RedFescue => "Red fescue",
            Self::TuftedHairGrass => "Tufted hair grass",
            Self::AmericanBeachgrass => "American beachgrass",
            Self::KentuckyBluegrass => "Kentucky bluegrass",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::RedFescue => "red-fescue",
            Self::TuftedHairGrass => "tufted-hair-grass",
            Self::AmericanBeachgrass => "american-beachgrass",
            Self::KentuckyBluegrass => "kentucky-bluegrass",
        }
    }

    fn profile(self) -> SpeciesProfile {
        match self {
            Self::RedFescue => SpeciesProfile {
                count: 22,
                spread_m: 0.055,
                length_m: 0.24,
                width_m: 0.0017,
                emergence_rad: 0.37,
                arch_rad: 1.62,
                fold: 0.55,
                twist: 0.34,
                compliance: 1.18,
                green: Vec3::new(0.106, 0.185, 0.033),
            },
            Self::TuftedHairGrass => SpeciesProfile {
                count: 30,
                spread_m: 0.078,
                length_m: 0.41,
                width_m: 0.0027,
                emergence_rad: 0.45,
                arch_rad: 1.83,
                fold: 0.41,
                twist: 0.46,
                compliance: 1.03,
                green: Vec3::new(0.112, 0.205, 0.040),
            },
            Self::AmericanBeachgrass => SpeciesProfile {
                count: 18,
                spread_m: 0.103,
                length_m: 0.58,
                width_m: 0.0058,
                emergence_rad: 0.17,
                arch_rad: 1.04,
                fold: 0.78,
                twist: 0.31,
                compliance: 0.76,
                green: Vec3::new(0.171, 0.232, 0.097),
            },
            Self::KentuckyBluegrass => SpeciesProfile {
                count: 24,
                spread_m: 0.094,
                length_m: 0.18,
                width_m: 0.0034,
                emergence_rad: 0.51,
                arch_rad: 1.37,
                fold: 0.27,
                twist: 0.26,
                compliance: 1.13,
                green: Vec3::new(0.074, 0.177, 0.047),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrassLod {
    Near,
    Middle,
    Far,
}

impl GrassLod {
    const fn stride(self) -> usize {
        match self {
            Self::Near => 2,
            Self::Middle => 4,
            Self::Far => 8,
        }
    }

    const fn cross_section(self) -> &'static [f32] {
        match self {
            Self::Near => &[-1.0, -0.5, 0.0, 0.5, 1.0],
            Self::Middle | Self::Far => &[-1.0, 0.0, 1.0],
        }
    }

    fn blade_count(self, full_count: usize) -> usize {
        match self {
            Self::Near => full_count,
            Self::Middle => (full_count * 2).div_ceil(5),
            Self::Far => full_count.div_ceil(6),
        }
    }
}

/// Localized trample impulse with exponential recovery. `age_s` is time since contact.
#[derive(Debug, Clone, Copy)]
pub struct GrassTouch {
    pub center_m: Vec3,
    pub radius_m: f32,
    /// Normalized force in [0, 1].
    pub strength: f32,
    pub age_s: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GrassPose {
    /// World-space position of the tuft on the ground.
    pub origin_m: Vec3,
    pub time_s: f32,
    pub wind_mps: Vec3,
    pub touch: Option<GrassTouch>,
    /// The dry fraction, from live green at 0 to standing straw at 1.
    pub senescence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrassVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Linear RGB albedo.
    pub color: [f32; 3],
    pub uv: [f32; 2],
    pub translucency: f32,
    /// Stable within the tuft. A lower LOD keeps a prefix of these identities.
    pub blade_id: u32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GrassMesh {
    pub vertices: Vec<GrassVertex>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct GrassBlade {
    pub id: u32,
    pub root_m: Vec3,
    pub length_m: f32,
    pub width_m: f32,
    direction: Vec3,
    emergence: f32,
    arch: f32,
    twist: f32,
    fold: f32,
    phase: f32,
    variation: f32,
}

/// Times as much as the species usually has: all 1 is the species itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrassShape {
    /// Blades in a tuft.
    pub count: f32,
    /// Blades and seed stalks.
    pub length: f32,
    pub width: f32,
    /// How far a blade bows over.
    pub bend: f32,
    /// How far the tuft opens at its foot.
    pub spread: f32,
}

impl Default for GrassShape {
    fn default() -> Self {
        Self { count: 1.0, length: 1.0, width: 1.0, bend: 1.0, spread: 1.0 }
    }
}

#[derive(Debug, Clone)]
pub struct GrassPatch {
    species: GrassSpecies,
    /// How long it is for its species.
    tall: f32,
    blades: Vec<GrassBlade>,
}

#[derive(Clone, Copy)]
struct SpeciesProfile {
    count: usize,
    spread_m: f32,
    length_m: f32,
    width_m: f32,
    emergence_rad: f32,
    arch_rad: f32,
    fold: f32,
    twist: f32,
    compliance: f32,
    green: Vec3,
}

impl SpeciesProfile {
    fn shaped(self, by: GrassShape) -> Self {
        Self {
            // the seed stalks stand on the first five
            count: ((self.count as f32 * by.count).round() as usize).max(5),
            length_m: self.length_m * by.length,
            width_m: self.width_m * by.width,
            arch_rad: self.arch_rad * by.bend,
            emergence_rad: self.emergence_rad * (0.4 + 0.6 * by.spread),
            spread_m: self.spread_m * by.spread,
            ..self
        }
    }
}

fn basal_blades(profile: SpeciesProfile, seed: u64) -> Vec<GrassBlade> {
    let mut rng = Rng::new(seed);
    let rotation = rng.range(0.0, TAU);
    (0..profile.count)
        .map(|index| {
            // Irrational steps keep prefixes spread around the clump, including at far LOD.
            let angle = rotation + index as f32 * GOLDEN_ANGLE + rng.range(-0.19, 0.19);
            let (sine, cosine) = angle.sin_cos();
            let direction = Vec3::new(cosine, 0.0, sine);
            let radius = (index as f32 * 0.618_034 + 0.31).fract().sqrt();
            let root_m = direction * profile.spread_m * radius;
            let (sine, cosine) = rng.range(-0.56, 0.56).sin_cos();
            let direction = direction * cosine + direction.cross(Vec3::Y) * sine;
            let shape = rng.gauss().clamp(-1.4, 1.4);
            GrassBlade {
                id: index as u32,
                root_m,
                length_m: profile.length_m * (1.0 + shape * 0.24 - radius * 0.19),
                width_m: profile.width_m * (1.0 + rng.gauss().clamp(-1.5, 1.5) * 0.20),
                direction,
                emergence: profile.emergence_rad * (0.61 + radius * 0.57 + shape * 0.16),
                arch: profile.arch_rad * (0.84 + radius * 0.25 + rng.range(-0.18, 0.18)),
                twist: profile.twist * rng.range(-1.4, 1.4),
                fold: profile.fold * rng.range(0.81, 1.19),
                phase: rng.range(0.0, TAU),
                variation: rng.f(),
            }
        })
        .collect()
}

impl GrassPatch {
    pub fn grow(species: GrassSpecies, seed: u64) -> Self {
        Self::grow_shaped(species, seed, GrassShape::default())
    }

    /// A tuft that is fuller, longer or limper than usual. A seed stays the same tuft: more blades
    /// come beside the ones that are there.
    pub fn grow_shaped(species: GrassSpecies, seed: u64, shape: GrassShape) -> Self {
        Self {
            species,
            tall: shape.length,
            blades: basal_blades(species.profile().shaped(shape), seed),
        }
    }

    pub fn species(&self) -> GrassSpecies {
        self.species
    }

    pub fn blades(&self) -> &[GrassBlade] {
        &self.blades
    }

    /// Generate an indexed surface in world-space metres. The material should be double-sided.
    pub fn mesh(&self, lod: GrassLod, pose: GrassPose) -> GrassMesh {
        leafy_mesh(
            &self.blades,
            self.species.profile(),
            lod,
            pose.sanitized(),
            |t| self.width_at(t),
        )
    }

    /// Include reproductive culms for a flowering or seeding tuft.
    ///
    /// Maturity in [0, 1] scales the culms from emergence to species height. Use
    /// `GrassPose::senescence` independently for the green-to-straw material change.
    pub fn mesh_with_seed_heads(&self, lod: GrassLod, pose: GrassPose, maturity: f32) -> GrassMesh {
        let pose = pose.sanitized();
        let mut mesh = self.mesh(lod, pose);
        if maturity.is_finite() && maturity > 0.025 {
            inflorescence::append(&mut mesh, self, lod, pose, maturity.min(1.0));
        }
        mesh
    }

    fn width_at(&self, t: f32) -> f32 {
        let sheath = 0.62 + 0.38 * (t / 0.21).clamp(0.0, 1.0);
        let taper = match self.species {
            GrassSpecies::RedFescue => (1.0 - t).powf(0.68),
            GrassSpecies::TuftedHairGrass => (1.0 - t.powf(1.3)).powf(0.63),
            GrassSpecies::AmericanBeachgrass => (1.0 - t.powi(2)).powf(0.58),
            // Poa holds its width late and cups closed at the boat-shaped tip.
            GrassSpecies::KentuckyBluegrass => (1.0 - t.powi(7)).sqrt(),
        };
        sheath * taper
    }
}

/// Wave A keeps this recipe on its own catalog without changing the gallery's stable enum.
pub(crate) fn blue_grama_mesh(
    seed: u64,
    lod: GrassLod,
    pose: GrassPose,
    maturity: f32,
    shape: GrassShape,
) -> GrassMesh {
    let profile = SpeciesProfile {
        count: 17,
        spread_m: 0.062,
        length_m: 0.124,
        width_m: 0.0023,
        emergence_rad: 0.50,
        arch_rad: 1.53,
        fold: 0.45,
        twist: 0.29,
        compliance: 1.01,
        green: Vec3::new(0.123, 0.225, 0.072),
    }
    .shaped(shape);
    let blades = basal_blades(profile, seed);
    let pose = pose.sanitized();
    let mut mesh = leafy_mesh(&blades, profile, lod, pose, |t| {
        (0.62 + 0.38 * (t / 0.21).clamp(0.0, 1.0)) * (1.0 - t).powf(0.59)
    });
    if maturity.is_finite() && maturity > 0.025 {
        inflorescence::append_blue_grama(&mut mesh, &blades, profile, lod, pose, maturity.min(1.0), shape.length);
    }
    mesh
}

fn leafy_mesh(
    blades: &[GrassBlade],
    profile: SpeciesProfile,
    lod: GrassLod,
    pose: GrassPose,
    width_at: impl Fn(f32) -> f32 + Copy,
) -> GrassMesh {
    let count = lod.blade_count(blades.len());
    let rings = ARC_STEPS / lod.stride();
    let columns = lod.cross_section().len();
    let mut mesh = GrassMesh {
        vertices: Vec::with_capacity(count * (rings * columns + 1)),
        indices: Vec::with_capacity(count * (2 * rings - 1) * (columns - 1) * 3),
    };
    for blade in &blades[..count] {
        emit_blade(&mut mesh, blade, profile, lod, pose, width_at);
    }
    mesh
}

fn emit_blade(
    mesh: &mut GrassMesh,
    blade: &GrassBlade,
    profile: SpeciesProfile,
    lod: GrassLod,
    pose: GrassPose,
    width_at: impl Fn(f32) -> f32,
) {
    let base = mesh.vertices.len() as u32;
    let root = pose.origin_m + blade.root_m;
    let cross_section = lod.cross_section();
    let columns = cross_section.len() as u32;
    let loads = BladeLoads::new(root, blade, profile, pose);
    let mut tangent = loads.tangent(blade, 0.0);
    let mut width_axis = blade.direction.cross(Vec3::Y);
    let mut center = root;
    let ds = blade.length_m / ARC_STEPS as f32;
    let dry = (pose.senescence * 1.33 + blade.variation * 0.24 - 0.18).clamp(0.0, 1.0);
    let green = profile.green * (0.80 + blade.variation * 0.37);
    let straw = Vec3::new(0.38, 0.253, 0.086) * (0.78 + blade.variation * 0.35);
    let base_color = green.lerp(straw, dry);

    for step in 0..=ARC_STEPS {
        let t = step as f32 / ARC_STEPS as f32;
        if step > 0 {
            let previous_midpoint = (step as f32 - 0.5) / ARC_STEPS as f32;
            center += loads.tangent(blade, previous_midpoint) * ds;
            let new_tangent = loads.tangent(blade, t);
            width_axis = carry_normal(tangent, new_tangent, width_axis);
            tangent = new_tangent;
        }
        if step % lod.stride() != 0 {
            continue;
        }
        let side = Quat::from_axis_angle(tangent, blade.twist * t * t) * width_axis;
        let normal = side.cross(tangent);
        let chlorophyll = (t * 6.0).clamp(0.0, 1.0);
        let sheath = Vec3::new(0.136, 0.104, 0.045).lerp(base_color * 0.60, 0.58);
        let color = sheath
            .lerp(base_color, chlorophyll)
            .lerp(straw, dry * t * 0.23);
        let translucency = (0.34 + 0.42 * t) * (1.0 - 0.47 * dry);
        if step == ARC_STEPS {
            let tip = mesh.vertices.len() as u32;
            mesh.vertices.push(GrassVertex {
                position: center.to_array(),
                normal: normal.to_array(),
                color: color.to_array(),
                uv: [0.5, 1.0],
                translucency,
                blade_id: blade.id,
            });
            for column in 0..columns - 1 {
                let lower = tip - columns + column;
                mesh.indices.extend([lower, lower + 1, tip]);
            }
            continue;
        }

        let half_width = blade.width_m * 0.5 * width_at(t);
        let fold = blade.fold * (0.40 + 0.60 * t) * (0.83 + 0.17 * t.cos());
        for &across in cross_section {
            // A smooth central rib feeds into a curved blade margin; no hard edge at the crease.
            let fold_height = (across.powi(2) + 0.025).sqrt() - 0.025_f32.sqrt();
            let fold_slope = across / (across.powi(2) + 0.025).sqrt();
            let length_ribs = 0.97 + 0.03 * (across * 9.5 + blade.phase).cos();
            let midrib = (1.0 - across.abs()).powi(5) * 0.11;
            mesh.vertices.push(GrassVertex {
                position: (center + half_width * (side * across + normal * fold * fold_height))
                    .to_array(),
                normal: (side + normal * fold * fold_slope)
                    .cross(tangent)
                    .normalize_or_zero()
                    .to_array(),
                color: (color * (length_ribs + midrib)).to_array(),
                uv: [(across + 1.0) * 0.5, t],
                translucency,
                blade_id: blade.id,
            });
        }
        if step > 0 {
            let upper = base + (step / lod.stride()) as u32 * columns;
            for column in 0..columns - 1 {
                let a = upper - columns + column;
                let b = upper + column;
                mesh.indices.extend([a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }
}

impl GrassPose {
    fn sanitized(self) -> Self {
        Self {
            origin_m: if self.origin_m.is_finite() {
                self.origin_m
            } else {
                Vec3::ZERO
            },
            time_s: if self.time_s.is_finite() {
                self.time_s
            } else {
                0.0
            },
            wind_mps: if self.wind_mps.is_finite() {
                self.wind_mps
            } else {
                Vec3::ZERO
            },
            senescence: if self.senescence.is_finite() {
                self.senescence.clamp(0.0, 1.0)
            } else {
                0.0
            },
            ..self
        }
    }
}

struct BladeLoads {
    bend: Vec3,
    flutter: Vec3,
    phase: f32,
}

impl BladeLoads {
    fn new(root: Vec3, blade: &GrassBlade, profile: SpeciesProfile, pose: GrassPose) -> Self {
        let wind = Vec3::new(pose.wind_mps.x, 0.0, pose.wind_mps.z).clamp_length_max(34.0);
        let direction = wind.normalize_or_zero();
        let time = pose.time_s;
        let travel = root.dot(direction) * 4.8;
        let gust =
            0.74 + 0.21 * (time * 2.4 - travel).sin() + 0.05 * (time * 6.1 - travel * 1.7).sin();
        let pressure = 1.0 - (-wind.length() / 6.2).exp();
        let wind_bend = direction * pressure * gust * profile.compliance * 1.35;
        let contact = pose
            .touch
            .filter(|touch| {
                touch.center_m.is_finite()
                    && touch.radius_m.is_finite()
                    && touch.radius_m > 0.0
                    && touch.strength.is_finite()
                    && touch.age_s.is_finite()
            })
            .map_or(Vec3::ZERO, |touch| {
                let relative = root - touch.center_m;
                let radial = Vec3::new(relative.x, 0.0, relative.z);
                let u = (1.0 - radial.length() / touch.radius_m).clamp(0.0, 1.0);
                let falloff = u * u * (3.0 - 2.0 * u);
                let recovery = (-touch.age_s.max(0.0) / 0.57).exp();
                radial.normalize_or(blade.direction)
                    * falloff
                    * recovery
                    * touch.strength.clamp(0.0, 1.0)
                    * 2.9
            });
        Self {
            bend: wind_bend + contact,
            flutter: blade.direction.cross(Vec3::Y) * pressure * 0.13 * profile.compliance,
            phase: blade.phase + time * 11.7 - travel,
        }
    }

    fn tangent(&self, blade: &GrassBlade, t: f32) -> Vec3 {
        let (sine, cosine) = (blade.emergence + blade.arch * t.powf(1.36)).sin_cos();
        // Arc integration uses this unit tangent so an impulse bends without stretching the blade.
        let rest = Vec3::Y * cosine + blade.direction * sine;
        let tangent = rest + t * t * (self.bend + self.flutter * (self.phase + t * 4.2).sin());
        tangent.normalize_or(rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_blades_are_finite_and_wound_with_their_surface() {
        for species in GrassSpecies::ALL {
            let patch = GrassPatch::grow(species, 5);
            for lod in [GrassLod::Near, GrassLod::Middle, GrassLod::Far] {
                let mesh = patch.mesh(lod, GrassPose::default());
                assert_eq!(mesh.indices.len() % 3, 0);
                for triangle in mesh.indices.chunks_exact(3) {
                    let a = mesh.vertices[triangle[0] as usize];
                    let b = mesh.vertices[triangle[1] as usize];
                    let c = mesh.vertices[triangle[2] as usize];
                    assert_eq!(a.blade_id, b.blade_id);
                    assert_eq!(a.blade_id, c.blade_id);
                    let (pa, pb, pc) = (
                        Vec3::from(a.position),
                        Vec3::from(b.position),
                        Vec3::from(c.position),
                    );
                    let face = (pb - pa).cross(pc - pa);
                    let normal = Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal);
                    assert!(face.length_squared() > 0.0);
                    assert!(face.dot(normal) > 0.0);
                }
                for vertex in &mesh.vertices {
                    assert!(Vec3::from(vertex.position).is_finite());
                    assert!((Vec3::from(vertex.normal).length() - 1.0).abs() < 0.00001);
                    assert!((0.0..=1.0).contains(&vertex.translucency));
                }
            }
        }
    }

    #[test]
    fn nested_lods_retain_shared_vertices_and_live_pose() {
        let patch = GrassPatch::grow(GrassSpecies::TuftedHairGrass, 4);
        let pose = GrassPose {
            origin_m: Vec3::new(3.0, 0.5, 2.0),
            time_s: 2.0,
            wind_mps: Vec3::X * 5.0,
            ..GrassPose::default()
        };
        let near = patch.mesh(GrassLod::Near, pose);
        let middle = patch.mesh(GrassLod::Middle, pose);
        let far = patch.mesh(GrassLod::Far, pose);
        assert_eq!(
            near,
            GrassPatch::grow(GrassSpecies::TuftedHairGrass, 4).mesh(GrassLod::Near, pose)
        );
        assert!(near.vertices.len() > middle.vertices.len());
        assert!(middle.vertices.len() > far.vertices.len());
        for vertex in &middle.vertices {
            assert!(near.vertices.iter().any(|other| other == vertex));
        }
        for vertex in &far.vertices {
            assert!(middle.vertices.iter().any(|other| other == vertex));
        }
    }

    #[test]
    fn mature_panicles_have_connected_finite_parts_and_reduce_with_lod() {
        for species in GrassSpecies::ALL {
            let patch = GrassPatch::grow(species, 13);
            let pose = GrassPose {
                wind_mps: Vec3::X * 6.0,
                time_s: 0.7,
                ..GrassPose::default()
            };
            let leafy = patch.mesh(GrassLod::Near, pose);
            assert_eq!(patch.mesh_with_seed_heads(GrassLod::Near, pose, 0.0), leafy);
            let near = patch.mesh_with_seed_heads(GrassLod::Near, pose, 1.0);
            let far = patch.mesh_with_seed_heads(GrassLod::Far, pose, 1.0);
            let far_leafy = patch.mesh(GrassLod::Far, pose);
            assert!(
                near.vertices.len() - leafy.vertices.len()
                    > far.vertices.len() - far_leafy.vertices.len()
            );
            assert!(
                near.vertices[leafy.vertices.len()..]
                    .iter()
                    .any(|v| v.position[1] > 0.24)
            );
            for triangle in near.indices[leafy.indices.len()..].chunks_exact(3) {
                let a = near.vertices[triangle[0] as usize];
                let b = near.vertices[triangle[1] as usize];
                let c = near.vertices[triangle[2] as usize];
                assert_eq!(a.blade_id, b.blade_id);
                assert_eq!(a.blade_id, c.blade_id);
                let face = (Vec3::from(b.position) - Vec3::from(a.position))
                    .cross(Vec3::from(c.position) - Vec3::from(a.position));
                let normal = Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal);
                assert!(face.is_finite() && face.dot(normal) > 0.0);
            }
        }
    }

    #[test]
    fn wind_and_contact_hold_roots_and_allow_recovery() {
        let patch = GrassPatch::grow(GrassSpecies::RedFescue, 11);
        let rest = patch.mesh(GrassLod::Near, GrassPose::default());
        let mut pose = GrassPose {
            wind_mps: Vec3::X * 7.0,
            ..GrassPose::default()
        };
        let windy = patch.mesh(GrassLod::Near, pose);
        let center = |vertex: &&GrassVertex| vertex.uv == [0.5, 1.0];
        let rest_tip = Vec3::from(rest.vertices.iter().find(center).unwrap().position);
        let wind_tip = Vec3::from(windy.vertices.iter().find(center).unwrap().position);
        assert!(wind_tip.distance(rest_tip) > 0.01);
        for (a, b) in rest
            .vertices
            .iter()
            .zip(&windy.vertices)
            .filter(|(a, _)| a.uv[1] == 0.0)
        {
            assert_eq!(a.position, b.position);
        }
        pose.wind_mps = Vec3::ZERO;
        pose.touch = Some(GrassTouch {
            center_m: Vec3::ZERO,
            radius_m: 0.2,
            strength: 1.0,
            age_s: 0.0,
        });
        let touched = patch.mesh(GrassLod::Near, pose);
        let touched_tip = Vec3::from(touched.vertices.iter().find(center).unwrap().position);
        assert!(touched_tip.distance(rest_tip) > 0.01);
        pose.touch.as_mut().unwrap().age_s = 10.0;
        let recovered = patch.mesh(GrassLod::Near, pose);
        let recovered_tip = Vec3::from(recovered.vertices.iter().find(center).unwrap().position);
        assert!(recovered_tip.distance(rest_tip) < 0.00001);
    }
}
