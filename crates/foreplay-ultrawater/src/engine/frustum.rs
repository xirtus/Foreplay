//! Port of `src/engine/frustum.js`: WebGPU Reversed-Z [1, 0] 6-plane frustum
//! extraction and AABB culling.

/// `extractFrustumPlanesRZ`: 6 planes (ax + by + cz + d >= 0 inside) from a
/// column-major Reversed-Z view-projection. Order: left, right, bottom, top, far, near.
pub fn extract_frustum_planes_rz(vp: &[f32; 16]) -> [f32; 24] {
    let mut o = [0.0f32; 24];
    for k in 0..4 {
        let (r0, r1, r2, r3) = (vp[k * 4], vp[k * 4 + 1], vp[k * 4 + 2], vp[k * 4 + 3]);
        o[k] = r3 + r0; // left
        o[4 + k] = r3 - r0; // right
        o[8 + k] = r3 + r1; // bottom
        o[12 + k] = r3 - r1; // top
        o[16 + k] = r2; // far (z >= 0)
        o[20 + k] = r3 - r2; // near (z <= w)
    }
    o
}

/// `aabbInFrustum`: true iff the AABB intersects or lies inside all 6 planes
/// (bounds as JS numbers).
pub fn aabb_in_frustum_f64(planes: &[f32; 24], min: [f64; 3], max: [f64; 3]) -> bool {
    planes.chunks_exact(4).all(|p| {
        let (a, b, c, d) = (p[0] as f64, p[1] as f64, p[2] as f64, p[3] as f64);
        let px = if a >= 0.0 { max[0] } else { min[0] };
        let py = if b >= 0.0 { max[1] } else { min[1] };
        let pz = if c >= 0.0 { max[2] } else { min[2] };
        a * px + b * py + c * pz + d >= 0.0
    })
}

/// `aabbInFrustum` for bounds read from a `Float32Array`.
#[allow(clippy::too_many_arguments)]
pub fn aabb_in_frustum(planes: &[f32; 24], min_x: f32, min_y: f32, min_z: f32, max_x: f32, max_y: f32, max_z: f32) -> bool {
    aabb_in_frustum_f64(planes, [min_x as f64, min_y as f64, min_z as f64], [max_x as f64, max_y as f64, max_z as f64])
}

/// `distSqPointToAabbXZ`: squared horizontal distance from (x, z) to an XZ box.
pub fn dist_sq_point_to_aabb_xz(x: f32, z: f32, min_x: f32, min_z: f32, max_x: f32, max_z: f32) -> f32 {
    let dx = if x < min_x { min_x - x } else if x > max_x { x - max_x } else { 0.0 };
    let dz = if z < min_z { min_z - z } else if z > max_z { z - max_z } else { 0.0 };
    dx * dx + dz * dz
}
