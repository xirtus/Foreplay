//! M-028 specialization for a fixed planar surface and static directional lights.
//! Produces ordinary WGSL independently of Bobbin's simulated sm_86 binary cache.

use crate::{DirectionalLightDescriptor, console_magic::tmem::TerrainParams};
use bevy_math::Vec3;

/// Cook a Lambertian two-albedo terrain shader with Reinhard tone mapping.
/// Light directions point from the source toward the surface. Supply linear
/// RGB albedos, linear exposure and any preintegrated ambient irradiance.
/// Invalid or nonfinite inputs return `None`. Recook if any argument changes.
///
/// Dispatch `shade_terrain` with ceil(point count / 64) workgroups. Bind
/// `TerrainBasis`, `array<vec2f>` texel positions, then writable `array<vec4f>`
/// linear RGBA at group 0 bindings 0..=2. No intermediate mask buffer is needed.
#[must_use]
pub fn cook_planar_terrain(
    params: TerrainParams,
    albedos: [Vec3; 2],
    normal: Vec3,
    ambient: Vec3,
    exposure: f32,
    lights: &[DirectionalLightDescriptor],
) -> Option<String> {
    let TerrainParams {
        scale0,
        modulation,
        center,
        bias,
    } = params;
    let valid_rgb = |c: Vec3| c.is_finite() && c.min_element() >= 0.0;
    if ![scale0, modulation, center, bias, exposure]
        .into_iter()
        .all(f32::is_finite)
        || exposure < 0.0
        || !valid_rgb(ambient)
        || !albedos
            .iter()
            .all(|&c| valid_rgb(c) && c.max_element() <= 1.0)
    {
        return None;
    }
    let n = normal.try_normalize()?;
    let mut irradiance = ambient;
    for light in lights {
        let rgb = Vec3::from_array(light.color);
        if !valid_rgb(rgb) || !light.energy.is_finite() || light.energy < 0.0 {
            return None;
        }
        let incoming = -Vec3::from_array(light.direction).try_normalize()?;
        irradiance += rgb * (light.energy * n.dot(incoming).max(0.0));
    }
    let gain = irradiance * (exposure * std::f32::consts::FRAC_1_PI);
    if !gain.is_finite() {
        return None;
    }
    // Lambertian lighting is linear in albedo. Fold it into both endpoints
    // before blending, and keep the nonlinear tone map after the blend.
    let [low, high] = albedos.map(|color| {
        let [r, g, b] = (color * gain).to_array();
        format!("vec3f({r:?}f, {g:?}f, {b:?}f)")
    });
    let common = include_str!("../console_magic/terrain.wgsl");
    Some(format!(
        r#"{common}
@group(0) @binding(2) var<storage, read_write> colors: array<vec4f>;
const MATERIAL = vec4f({scale0:?}f, {modulation:?}f, {center:?}f, {bias:?}f);

@compute @workgroup_size(64)
fn shade_terrain(@builtin(local_invocation_index) lane: u32, @builtin(global_invocation_id) id: vec3u) {{
    stage_terrain(lane);
    if (id.x >= arrayLength(&points) || id.x >= arrayLength(&colors)) {{ return; }}
    let mask = terrain_mask(points[id.x], MATERIAL);
    let hdr = mix({low}, {high}, mask);
    colors[id.x] = vec4f(hdr / (vec3f(1.0) + hdr), 1.0);
}}
"#
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::console_magic::tmem::TerrainBasis;
    use bevy_math::Vec2;

    const PARAMS: TerrainParams = TerrainParams {
        scale0: 0.875,
        modulation: -0.45,
        center: 0.375,
        bias: 0.2,
    };

    #[test]
    fn static_lighting_rejects_invalid_inputs_and_folds_backlights() {
        let cook = |n, lights: &[DirectionalLightDescriptor]| {
            cook_planar_terrain(
                PARAMS,
                [Vec3::ZERO, Vec3::ONE],
                n,
                Vec3::splat(1e-7),
                1.0,
                lights,
            )
        };
        let mut light = DirectionalLightDescriptor::default();
        let ambient = cook(Vec3::NEG_Y, &[]).unwrap();
        assert_eq!(cook(Vec3::NEG_Y, &[light]).unwrap(), ambient);
        assert_ne!(cook(Vec3::Y, &[light]).unwrap(), ambient);
        assert!(!ambient.contains("var<uniform>"));
        assert!(cook(Vec3::ZERO, &[]).is_none());
        light.energy = f32::NAN;
        assert!(cook(Vec3::Y, &[light]).is_none());
        #[cfg(not(target_arch = "wasm32"))]
        {
            use wgpu::naga::{
                front::wgsl,
                valid::{Capabilities, ValidationFlags, Validator},
            };
            let module = wgsl::parse_str(&ambient).unwrap();
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap();
        }
    }

    #[test]
    fn fused_terrain_matches_unfused_cpu_across_partial_group() {
        let lights = [
            DirectionalLightDescriptor {
                direction: [3.0, -4.0, 0.0],
                color: [1.0, 0.5, 0.0],
                energy: 2.0,
            },
            DirectionalLightDescriptor {
                direction: [0.0, -1.0, 0.0],
                color: [0.0, 0.0, 1.0],
                energy: 5.0,
            },
        ];
        let albedos = [Vec3::new(0.1, 0.3, 0.9), Vec3::new(0.9, 0.8, 0.5)];
        let source =
            cook_planar_terrain(PARAMS, albedos, Vec3::Y, Vec3::splat(0.1), 2.0, &lights).unwrap();
        let fields = TerrainBasis::pack(
            &std::array::from_fn(|i| (i * 19) as u8),
            &std::array::from_fn(|i| (i * 97) as u8),
        );
        let points: [[f32; 2]; 71] = std::array::from_fn(|i| [i as f32 * 0.25, -0.4 * i as f32]);
        let Some(data) = crate::material_test::dispatch(
            &source,
            "shade_terrain",
            bytemuck::bytes_of(&fields),
            bytemuck::cast_slice(&points),
            None,
            points.len(),
            4,
        ) else {
            return;
        };
        for (point, gpu) in points.into_iter().zip(data.chunks_exact(4)) {
            let mask = fields.mask(Vec2::from_array(point), PARAMS);
            let diffuse = albedos[0].lerp(albedos[1], mask) / std::f32::consts::PI;
            let hdr = diffuse * Vec3::new(1.7, 0.9, 5.1) * 2.0;
            let cpu = hdr / (Vec3::ONE + hdr);
            assert!(
                cpu.abs_diff_eq(Vec3::from_slice(gpu), 5e-5),
                "{point:?}: {cpu:?} vs {gpu:?}"
            );
            assert_eq!(gpu[3], 1.0);
        }
    }
}
