//! TMEM-Zero M-029 terrain combiner with M-032 three-tap filtering (MPL-2.0).
//! Mirrors the equations in docs/ports/04_console_magic_and_symbolic_math_moonshots.md.
//! Coordinates are in texels, with integer positions at texel centers.

use bevy_math::{Vec2, Vec2Swizzles};
use bytemuck::{Pod, Zeroable};

/// Dispatch ceil(point count / 64) workgroups. Group 0 bindings are the packed
/// basis (storage), texel coordinates (storage array of vec2f), parameters
/// (uniform) and one output mask per point (writable storage array of f32).
pub const TERRAIN_WGSL: &str = concat!(
    include_str!("terrain.wgsl"),
    r#"
@group(0) @binding(2) var<uniform> params: vec4f;
@group(0) @binding(3) var<storage, read_write> masks: array<f32>;

@compute @workgroup_size(64)
fn terrain(@builtin(local_invocation_index) lane: u32, @builtin(global_invocation_id) id: vec3u) {
    stage_terrain(lane);
    if (id.x >= arrayLength(&points) || id.x >= arrayLength(&masks)) { return; }
    masks[id.x] = terrain_mask(points[id.x], params);
}
"#
);

/// Two row-major 32×32 intensity fields, four texels per word, low byte first.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct TerrainBasis {
    words: [u32; 512],
}

const _: () = assert!(size_of::<TerrainBasis>() == 2048);

/// Both combiner cycles share the same two fields. Only the final mask saturates.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct TerrainParams {
    pub scale0: f32,
    pub modulation: f32,
    pub center: f32,
    pub bias: f32,
}

impl TerrainBasis {
    pub fn pack(first: &[u8; 1024], second: &[u8; 1024]) -> Self {
        let mut basis = Self::zeroed();
        for (word, chunk) in basis
            .words
            .iter_mut()
            .zip(first.chunks_exact(4).chain(second.chunks_exact(4)))
        {
            *word = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        basis
    }

    fn sample(&self, field: usize, point: Vec2) -> f32 {
        let cell = point.floor();
        let f = point - cell;
        let x = (cell.x as i32 & 31) as usize;
        let y = (cell.y as i32 & 31) as usize;
        let fetch = |dx: usize, dy: usize| {
            let index = field * 1024 + ((y + dy) & 31) * 32 + ((x + dx) & 31);
            ((self.words[index / 4] >> (8 * (index % 4))) & 255) as f32 / 255.0
        };
        let upper = f.x + f.y > 1.0;
        let corner = usize::from(upper);
        let weights = if upper { Vec2::ONE - f.yx() } else { f };
        let base = fetch(corner, corner);
        base + weights.x * (fetch(1, 0) - base) + weights.y * (fetch(0, 1) - base)
    }

    /// Evaluate one point. Keep coordinates camera-relative for subtexel precision.
    /// Nonfinite results and transformed coordinates beyond ±1e9 texels return zero.
    pub fn mask(&self, point: Vec2, params: TerrainParams) -> f32 {
        use std::f32::consts::{FRAC_PI_2, SQRT_2};
        let u = params.scale0 * point;
        let v = 1.618_034 * Vec2::new(0.6 * point.x - 0.8 * point.y, 0.8 * point.x + 0.6 * point.y);
        if !(u.abs().max_element() <= 1e9
            && v.abs().max_element() <= 1e9
            && u.is_finite()
            && v.is_finite())
        {
            return 0.0;
        }
        let x = (self.sample(0, u) - self.sample(1, v)) * params.modulation
            + self.sample(0, u * SQRT_2);
        let y = (x - params.center) * self.sample(1, v * FRAC_PI_2) + params.bias;
        if y.is_finite() {
            y.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMS: TerrainParams = TerrainParams {
        scale0: 1.25,
        modulation: 0.75,
        center: 0.4,
        bias: 0.3,
    };

    #[test]
    fn triangle_weights_wrap_across_both_edges() {
        let mut grid = [0; 1024];
        // Cell (-1,-1) crosses both seams. Distinct corners expose swapped weights.
        grid[31 * 32] = 80;
        grid[31] = 160;
        grid[0] = 200;
        let basis = TerrainBasis::pack(&[255; 1024], &grid);
        for (x, y, expected) in [
            (0.25, 0.5, 100.0),
            (0.5, 0.5, 120.0),
            (0.875, 0.5, 135.0),
            (1.0, 1.0, 200.0),
        ] {
            for origin in [-1.0, 31.0] {
                let p = Vec2::new(x, y) + Vec2::splat(origin);
                assert!((basis.sample(1, p) * 255.0 - expected).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn only_final_combiner_cycle_saturates() {
        let basis = TerrainBasis::pack(&[255; 1024], &[85; 1024]);
        // X = (1 - 1/3) * 0.75 + 1 = 1.5.
        let expected = (1.5 - 0.4) / 3.0 + 0.3;
        assert!((basis.mask(Vec2::ZERO, PARAMS) - expected).abs() < 1e-6);
        for bias in [-2.0, 2.0] {
            let mask = basis.mask(Vec2::ZERO, TerrainParams { bias, ..PARAMS });
            assert_eq!(mask, bias.clamp(0.0, 1.0));
        }
        for x in [f32::MAX, f32::NAN, f32::INFINITY] {
            assert_eq!(basis.mask(Vec2::new(x, 1.0), PARAMS), 0.0);
        }
    }

    #[test]
    fn rotated_field_breaks_the_first_basis_period() {
        let basis = TerrainBasis::pack(&[128; 1024], &std::array::from_fn(|i| (i % 32 * 8) as u8));
        let params = TerrainParams {
            scale0: 1.0,
            ..PARAMS
        };
        let a = basis.mask(Vec2::ZERO, params);
        let b = basis.mask(Vec2::new(32.0, 0.0), params);
        assert!((a - b).abs() > 0.05, "a={a} b={b}");
    }

    #[test]
    fn terrain_compute_matches_cpu_across_partial_workgroup() {
        let basis = TerrainBasis::pack(
            &std::array::from_fn(|i| (i * 37 + i / 32) as u8),
            &std::array::from_fn(|i| (i * 73 + i / 8) as u8),
        );
        let points: [[f32; 2]; 129] = std::array::from_fn(|i| {
            let x = i as f32 - 64.0;
            [x * 0.53125, x * -0.875]
        });
        let Some(data) = crate::material_test::dispatch(
            TERRAIN_WGSL,
            "terrain",
            bytemuck::bytes_of(&basis),
            bytemuck::cast_slice(&points),
            Some((bytemuck::bytes_of(&PARAMS), wgpu::BufferUsages::UNIFORM)),
            points.len(),
            1,
        ) else {
            return;
        };
        for (point, &gpu) in points.iter().zip(&data) {
            let cpu = basis.mask(Vec2::from_array(*point), PARAMS);
            assert!((gpu - cpu).abs() < 5e-5, "{point:?}: GPU {gpu}, CPU {cpu}");
        }
    }
}
