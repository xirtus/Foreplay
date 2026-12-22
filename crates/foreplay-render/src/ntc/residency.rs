//! Z-4 partial residency benchmark. A terrain mask drives the wear coordinate
//! of six KAN materials in one compute pass. This checks two workgroup arrays,
//! excluding private temporaries, storage buffers and driver overhead.

/// Two 32×32 u8 fields + six packed degree-four 6→8→13 networks.
pub const WORKGROUP_BYTES: u32 = 2048 + 6 * 1520;
const _: () = assert!(WORKGROUP_BYTES <= 16 * 1024);

/// Dispatch ceil(point count / 64) groups of `terrain_kan`.
/// Storage bindings are a TerrainBasis, vec2f points, 6 × 380 packed KAN
/// words and the same writable samples as KAN_DECODE_WGSL, with the mask
/// in normal.w. Fixed benchmark settings use the point as both texel and UV,
/// LOD 0, height scale 1, and material slot (sample index modulo 6).
pub const TERRAIN_KAN_WGSL: &str = concat!(
    include_str!("../console_magic/terrain.wgsl"),
    include_str!("kan_common.wgsl"),
    r#"
@group(0) @binding(2) var<storage, read> networks: array<u32>;
@group(0) @binding(3) var<storage, read_write> samples: array<Sample>;

@compute @workgroup_size(64)
fn terrain_kan(@builtin(local_invocation_index) lane: u32, @builtin(global_invocation_id) id: vec3u) {
    let count = stage_kan(lane);
    stage_terrain(lane);
    let n = id.x;
    if (n >= arrayLength(&points) || n >= arrayLength(&samples)) { return; }
    if (count != SLOTS) {
        samples[n] = Sample();
        return;
    }
    let mask = terrain_mask(points[n], vec4f(1.25, 0.75, 0.4, 0.3));
    let point = vec4f(points[n], 0.0, 2.0 * mask - 1.0);
    var result = sample_kan(point, Selection(n % SLOTS, 1.0));
    result.normal.w = mask;
    samples[n] = result;
}
"#
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::console_magic::tmem::{TerrainBasis, TerrainParams};
    use bevy_math::Vec2;
    use foreplay_core::console_symbolic_math::ChebyshevKanMaterial;

    #[test]
    fn combined_terrain_wear_matches_all_six_cpu_materials() {
        let networks: [_; 6] = std::array::from_fn(|slot| {
            let mut hidden = [[[0.0; 5]; 6]; 8];
            let mut output = [[[0.0; 5]; 8]; 13];
            // Couple wear to both periodic axes via a nonlinear output edge.
            hidden[0][0][1] = 0.125;
            hidden[0][3][2] = 0.125;
            hidden[0][5][1] = 0.25;
            hidden[7][1][1] = 0.25;
            for (i, row) in output.iter_mut().enumerate() {
                row[0][2] = (i + 1) as f32 / 16.0;
                row[7][0] = slot as f32 * 0.125;
                row[7][4] = 0.0625;
            }
            ChebyshevKanMaterial::from_layers(&hidden, &output).unwrap()
        });
        let words: Vec<_> = networks.iter().flat_map(|m| m.packed_words()).collect();
        let basis = TerrainBasis::pack(
            &std::array::from_fn(|i| (i * 13 + i / 32) as u8),
            &std::array::from_fn(|i| (i * 53 + i / 4) as u8),
        );
        let params = TerrainParams {
            scale0: 1.25,
            modulation: 0.75,
            center: 0.4,
            bias: 0.3,
        };
        let points: [[f32; 2]; 133] = std::array::from_fn(|i| {
            let t = (i as f32 - 64.0) / 16.0;
            [t, -0.875 * t]
        });
        let Some(data) = crate::material_test::dispatch(
            TERRAIN_KAN_WGSL,
            "terrain_kan",
            bytemuck::bytes_of(&basis),
            bytemuck::cast_slice(&points),
            Some((bytemuck::cast_slice(&words), wgpu::BufferUsages::STORAGE)),
            points.len(),
            14 * 4,
        ) else {
            return;
        };
        for (i, sample) in data.chunks_exact(14 * 4).enumerate() {
            let [u, v] = points[i];
            let mask = basis.mask(Vec2::new(u, v), params);
            let cpu = networks[i % 6].sample(u, v, 0.0, 2.0 * mask - 1.0);
            let expected = cpu
                .0
                .into_iter()
                .map(|v| v.extend(0.0))
                .chain([cpu.surface_normal(1.0).extend(mask)]);
            for (channel, (gpu, value)) in sample.chunks_exact(4).zip(expected).enumerate() {
                assert!(
                    bevy_math::Vec4::from_slice(gpu).abs_diff_eq(value, 5e-5),
                    "point {i} channel {channel}: {gpu:?} vs {value:?}"
                );
            }
        }
    }
}
