use super::KAN_DECODE_WGSL;
use foreplay_core::console_symbolic_math::ChebyshevKanMaterial;

#[test]
fn six_packed_networks_match_cpu_channels_gradients_and_normals() {
    // Exercise every edge, including coefficients split across 32-bit words.
    let mut seed = 0x4411_dc31_u32;
    let mut edge = |_| {
        std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) * (0.06 / i32::MAX as f32)
        })
    };
    let networks: [_; 6] = std::array::from_fn(|_| {
        let hidden = std::array::from_fn(|_| std::array::from_fn(&mut edge));
        let output = std::array::from_fn(|_| std::array::from_fn(&mut edge));
        ChebyshevKanMaterial::from_layers(&hidden, &output).unwrap()
    });
    let words: Vec<_> = networks.iter().flat_map(|m| m.packed_words()).collect();
    assert_eq!(size_of_val(words.as_slice()), 9120);

    const COUNT: usize = 131;
    let points: [[f32; 4]; COUNT] = std::array::from_fn(|i| {
        let t = (i as f32 - 64.0) / 32.0;
        [t, -t * 1.75, t * 0.75, 0.25 - t]
    });
    let selections: [[u32; 2]; COUNT] = std::array::from_fn(|i| {
        let slot = if i == COUNT - 1 { 6 } else { i % 6 };
        [slot as u32, (i as f32 / 32.0).to_bits()]
    });
    let Some(values) = crate::material_test::dispatch(
        KAN_DECODE_WGSL,
        "kan_decode",
        bytemuck::cast_slice(&words),
        bytemuck::cast_slice(&points),
        Some((
            bytemuck::cast_slice(&selections),
            wgpu::BufferUsages::STORAGE,
        )),
        COUNT,
        14 * 4,
    ) else {
        return;
    };
    for (i, sample) in values.chunks_exact(14 * 4).enumerate() {
        let [slot, scale] = selections[i];
        let Some(network) = networks.get(slot as usize) else {
            assert!(sample.iter().all(|&v| v == 0.0));
            continue;
        };
        let [u, v, lod, wear] = points[i];
        let cpu = network.sample(u, v, lod, wear);
        let normal = cpu.surface_normal(f32::from_bits(scale));
        for (channel, expected) in cpu.0.into_iter().chain([normal]).enumerate() {
            let gpu = &sample[channel * 4..][..4];
            for (actual, target) in gpu.iter().zip(expected.extend(0.0).to_array()) {
                assert!(
                    (actual - target).abs() < 5e-5,
                    "sample {i} channel {channel}: {gpu:?} vs {expected:?}"
                );
            }
        }
    }
}
