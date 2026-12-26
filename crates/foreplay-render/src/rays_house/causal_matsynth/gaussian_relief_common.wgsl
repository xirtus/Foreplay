// SPDX-License-Identifier: MPL-2.0

struct ReliefLobe {
    center_amplitude_pad: vec4<f32>,
    covariance_pad: vec4<f32>,
}

struct ReliefTile {
    size_height_pad: vec4<f32>,  // size_m, base height, lower and upper height bound
    lobe_count_pad: vec4<u32>,  // lobe count, active tile ID, gradient bound in UV bits, padding
    lobes: array<ReliefLobe, 64>,
}

// Returns signed height and its UV derivatives.
fn eval_gaussian_relief_lobe(lobe: ReliefLobe, uv: vec2<f32>, f: vec3<f32>) -> vec3<f32> {
    let c = lobe.covariance_pad.xyz;
    let determinant = max(c.x * c.z - c.y * c.y, 0.0);
    let combined = c + f;
    // Expand the determinant to retain the small relief term under wide anisotropic footprints
    // and protect narrow crease-split lobes from degenerate f32 cancellation.
    let footprint_det = max(f.x * f.z - f.y * f.y, 0.0);
    let combined_det = max(
        determinant + footprint_det + (c.x * f.z + c.z * f.x - 2.0 * c.y * f.y),
        1e-18,
    );
    let delta = uv - lobe.center_amplitude_pad.xy;
    let q = vec2<f32>(
        combined.z * delta.x - combined.y * delta.y,
        combined.x * delta.y - combined.y * delta.x,
    ) / combined_det;
    let amplitude = lobe.center_amplitude_pad.z * sqrt(determinant / combined_det);
    let height = amplitude * exp(-0.5 * max(dot(delta, q), 0.0));
    return vec3<f32>(height, -q * height);
}
