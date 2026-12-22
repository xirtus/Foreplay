//! Low-frequency scalp coverage beneath the imported volumetric groom.

use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_assets::glb::GlbAlphaMode;
use foreplay_render::persona_hair_gpu::GroomGuideRowGpu;

use super::PreviewMesh;

/// Fit a feathered hairline to the source head. The azimuth breaks distinguish
/// the high forehead, the temples, the opening around the ears and the nape.
struct ScalpField {
    eyes: Vec3,
    center: Vec3,
    scale: f32,
    radii: Vec3,
}

impl ScalpField {
    fn fit(
        positions: &[Vec3],
        inverse_turn: Mat4,
        (eye_min, eye_max): (Vec3, Vec3),
    ) -> Option<Self> {
        let eyes = (eye_min + eye_max) * 0.5;
        let scale = eye_max.x - eye_min.x;
        if !eyes.is_finite() || !scale.is_finite() || scale <= 0.001 {
            return None;
        }
        let (lo, hi) = positions
            .iter()
            .map(|&point| inverse_turn.transform_point3(point))
            .filter(|p| p.y > eyes.y + scale * 0.34 && (p.x - eyes.x).abs() < 1.26 * scale)
            .fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(lo, hi), p| (lo.min(p), hi.max(p)),
            );
        let radii = (hi - lo) * 0.5;
        if !radii.is_finite() || radii.x < scale * 0.25 || radii.z < scale * 0.25 {
            return None;
        }
        Some(Self {
            eyes,
            center: (lo + hi) * 0.5,
            scale,
            radii,
        })
    }

    fn coverage(&self, p: Vec3) -> f32 {
        let x = (p.x - self.center.x) / self.radii.x;
        let z = (p.z - self.center.z) / self.radii.z;
        let h = (p.y - self.eyes.y) / self.scale;
        let azimuth = x.abs().atan2(z).to_degrees();
        let outline = [
            (0.0, 0.66),
            (32.0, 0.69),
            (53.0, 0.56),
            (72.0, 0.29),
            (96.0, 0.17),
            (121.0, 0.04),
            (156.0, -0.15),
            (180.0, -0.20),
        ];
        let band = outline
            .windows(2)
            .find(|pair| azimuth <= pair[1].0)
            .unwrap_or(&outline[6..]);
        let fraction = ((azimuth - band[0].0) / (band[1].0 - band[0].0)).clamp(0.0, 1.0);
        let line = band[0].1 + fraction * (band[1].1 - band[0].1);
        let grain = (36.0 * x - 16.0 * z).sin() * (11.0 * z + 5.0 * h).cos();
        let along_hairline = smooth(line - 0.023, line + 0.108, h + 0.011 * grain);
        // Upper ear tips are outside the skull's measured cross-section. Fade
        // the undercoat there before color can reach the skin around the ear.
        let ear = smooth(0.87, 1.08, x.abs()) * (1.0 - smooth(0.16, 0.47, h));
        along_hairline * (1.0 - ear) * (0.96 + 0.04 * grain)
    }
}

fn smooth(low: f32, high: f32, value: f32) -> f32 {
    let x = ((value - low) / (high - low)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Feather the authored hair backing across the temple, where sparse ribbons
/// otherwise reveal skin through the side of the lock. This mask lives on the
/// hair surface and can extend beyond the painted scalp edge.
pub(super) fn temple_backing(p: Vec3, eye: Vec3, u: f32) -> f32 {
    let local = p - eye;
    let across = smooth(0.050, 0.077, local.x.abs()) * (1.0 - smooth(0.114, 0.146, local.x.abs()));
    let elevation = smooth(-0.047, -0.019, local.y) * (1.0 - smooth(0.073, 0.104, local.y));
    let depth = smooth(-0.114, -0.079, local.z) * (1.0 - smooth(0.020, 0.046, local.z));
    let length = smooth(0.07, 0.23, u) * (1.0 - smooth(0.76, 0.94, u));
    0.90 * across * elevation * depth * length
}

/// Apply an ash root tone through the preview's existing linear vertex color
/// channel. The pigment shares the body mesh's skinning and surface depth.
pub(super) fn paint(mesh: &mut PreviewMesh, inverse_turn: Mat4, eye_bounds: (Vec3, Vec3)) -> usize {
    let Some(field) = ScalpField::fit(&mesh.positions, inverse_turn, eye_bounds) else {
        return 0;
    };
    mesh.colors.resize(mesh.positions.len(), [1.0; 4]);
    let pigment = Vec3::new(0.22, 0.31, 0.38);
    let mut painted = 0;
    for (&point, color) in mesh.positions.iter().zip(&mut mesh.colors) {
        let coverage = field.coverage(inverse_turn.transform_point3(point));
        if coverage > 0.001 {
            let gain = Vec3::ONE.lerp(pigment, coverage);
            color[0] *= gain.x;
            color[1] *= gain.y;
            color[2] *= gain.z;
            painted += 1;
        }
    }
    painted
}

struct ShellVertex {
    position: Vec3,
    normal: Vec3,
    tangent: [f32; 4],
    color: [f32; 4],
}

/// A depth-writing core and a feathered fringe share the source scalp shape.
/// The shell reaches partway into the guide envelope to represent the low
/// frequency density of the hair beneath the rendered fibers.
pub(super) fn dense_interior(
    mesh: &PreviewMesh,
    inverse_turn: Mat4,
    eye_bounds: (Vec3, Vec3),
    rows: &[GroomGuideRowGpu],
) -> Vec<PreviewMesh> {
    let Some(field) = ScalpField::fit(&mesh.positions, inverse_turn, eye_bounds) else {
        return Vec::new();
    };
    let center = field.center.with_y(field.eyes.y + field.scale * 0.14);
    let recenter = inverse_turn.inverse();
    let guide_volume: Vec<_> = rows
        .iter()
        .filter_map(|row| {
            let p = inverse_turn.transform_point3(Vec3::from_array([
                row.center_coverage[0],
                row.center_coverage[1],
                row.center_coverage[2],
            ]));
            if p.y < field.eyes.y - field.scale * 0.32 || row.center_coverage[3] < 0.14 {
                return None;
            }
            let q = p - center;
            Some((q.normalize_or(Vec3::Y), q.length()))
        })
        .collect();
    let opacity: Vec<_> = mesh
        .positions
        .iter()
        .map(|&p| field.coverage(inverse_turn.transform_point3(p)))
        .collect();
    let mut remap = vec![u32::MAX; mesh.positions.len()];
    let mut vertices = Vec::new();
    let mut opaque = Vec::new();
    let mut feather = Vec::new();
    for triangle in mesh.indices.chunks_exact(3) {
        if triangle.iter().all(|&v| opacity[v as usize] <= 0.015) {
            continue;
        }
        let indices: [u32; 3] = std::array::from_fn(|i| {
            let index = triangle[i] as usize;
            if remap[index] != u32::MAX {
                return remap[index];
            }
            let rest = inverse_turn.transform_point3(mesh.positions[index]);
            let outward = (rest - center).normalize_or(Vec3::Y);
            let skin_radius = rest.distance(center);
            let clearance = guide_volume
                .iter()
                .fold(0.0_f32, |clearance, &(axis, radius)| {
                    let cosine = axis.dot(outward);
                    let overlap = smooth(0.965, 0.994, cosine);
                    clearance.max((radius * cosine - skin_radius) * overlap)
                });
            let shell_opacity =
                smooth(0.03, 0.90, opacity[index]) * smooth(0.001, 0.016, clearance);
            let depth =
                (clearance * 0.44).min(field.scale * 0.19) * smooth(0.04, 0.72, opacity[index]);
            let normal = inverse_turn
                .transform_vector3(mesh.normals[index])
                .normalize_or(outward);
            let side = (rest.x - field.eyes.x) / field.scale;
            let sweep = Vec3::new((side * 3.0).tanh() * 0.68, -1.0, -0.38);
            let tangent = sweep
                .cross(normal)
                .normalize_or(normal.any_orthonormal_vector());
            let part = 1.0 - smooth(0.02, 0.49, side.abs());
            let fleck = (44.0 * side + 77.0 * (rest.z - center.z)).sin();
            let tone = 1.0 - 0.48 * part + 0.035 * fleck;
            let tint = Vec3::new(0.32, 0.305, 0.276) * tone;
            remap[index] = vertices.len() as u32;
            vertices.push(ShellVertex {
                position: recenter.transform_point3(rest + depth * outward),
                normal: recenter.transform_vector3(normal),
                tangent: recenter.transform_vector3(tangent).extend(1.0).to_array(),
                color: tint.extend(shell_opacity).to_array(),
            });
            remap[index]
        });
        if indices
            .iter()
            .all(|&i| vertices[i as usize].color[3] > 0.94)
        {
            opaque.extend(indices);
        } else if indices
            .iter()
            .any(|&i| vertices[i as usize].color[3] > 0.01)
        {
            feather.extend(indices);
        }
    }
    [
        (opaque, GlbAlphaMode::Opaque),
        (feather, GlbAlphaMode::Blend),
    ]
    .into_iter()
    .filter(|(indices, _)| !indices.is_empty())
    .map(|(indices, alpha)| PreviewMesh {
        positions: vertices.iter().map(|v| v.position).collect(),
        normals: vertices.iter().map(|v| v.normal).collect(),
        tangents: vertices.iter().map(|v| v.tangent).collect(),
        colors: vertices.iter().map(|v| v.color).collect(),
        uvs: vec![Vec2::ZERO; vertices.len()],
        indices,
        hair: true,
        material: None,
        alpha_override: Some(alpha),
        scene_morphs: Vec::new(),
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_the_crown_and_temple_without_painting_the_face_or_ear() {
        let field = ScalpField {
            eyes: Vec3::new(0.0, 1.584, 0.109),
            center: Vec3::new(0.0, 1.65, 0.04),
            scale: 0.085,
            radii: Vec3::new(0.074, 0.044, 0.092),
        };
        assert!(field.coverage(Vec3::new(0.0, 1.68, 0.062)) > 0.91);
        assert!(field.coverage(Vec3::new(0.064, 1.632, 0.064)) > 0.91);
        assert_eq!(field.coverage(Vec3::new(0.026, 1.618, 0.127)), 0.0);
        assert!(field.coverage(Vec3::new(0.087, 1.602, 0.048)) < 0.06);
        let feather = field.coverage(Vec3::new(0.0, 1.644, 0.121));
        assert!((0.10..0.90).contains(&feather));
    }

    #[test]
    fn temple_backing_is_local_and_feathers_the_lock_ends() {
        let eye = Vec3::new(0.0, 1.584, 0.109);
        let temple = eye + Vec3::new(0.090, 0.018, -0.040);
        assert!(temple_backing(temple, eye, 0.5) > 0.85);
        assert_eq!(temple_backing(temple, eye, 0.0), 0.0);
        assert_eq!(temple_backing(temple, eye, 1.0), 0.0);
        assert_eq!(temple_backing(temple - Vec3::Y * 0.10, eye, 0.5), 0.0);
        assert_eq!(temple_backing(temple - Vec3::X * 0.08, eye, 0.5), 0.0);
    }
}
