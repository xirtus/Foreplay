//! The subset of Gelatin's `mat4` (`@gelatin/engine/core`, `src/core/math.mjs`,
//! MIT, (c) 2026 Ian Cadle) that Ultra Water uses, plus the camera state of
//! `OrbitCameraController.getCameraState()`. Column-major like the JS, with the
//! WebGPU reversed-Z conventions of the island: depth 1 at the near plane, 0 at
//! the far plane, depth compare `greater-equal`, clear depth 0.
//! This is the single copy; `water::camera_math` re-exports it.
//!
//! JS does its arithmetic in f64 and stores into `Float32Array`s; these
//! functions do the same (f64 inside, f32 out) so results match bit for bit.

pub type Mat4 = [f32; 16];

/// `mat4.identity`.
pub fn identity() -> Mat4 {
    let mut o = [0.0; 16];
    o[0] = 1.0;
    o[5] = 1.0;
    o[10] = 1.0;
    o[15] = 1.0;
    o
}

/// `mat4.multiply(a, b)`: `a * b`.
pub fn multiply(a: &Mat4, b: &Mat4) -> Mat4 {
    let a = a.map(f64::from);
    let b = b.map(f64::from);
    let mut o = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            let (b0, b1, b2, b3) = (b[c * 4], b[c * 4 + 1], b[c * 4 + 2], b[c * 4 + 3]);
            o[c * 4 + r] = (b0 * a[r] + b1 * a[4 + r] + b2 * a[8 + r] + b3 * a[12 + r]) as f32;
        }
    }
    o
}

/// `mat4.invert`: singular input (relative to the size of its terms) gives identity.
pub fn invert(m: &Mat4) -> Mat4 {
    let m = m.map(f64::from);
    let (a00, a01, a02, a03) = (m[0], m[1], m[2], m[3]);
    let (a10, a11, a12, a13) = (m[4], m[5], m[6], m[7]);
    let (a20, a21, a22, a23) = (m[8], m[9], m[10], m[11]);
    let (a30, a31, a32, a33) = (m[12], m[13], m[14], m[15]);
    let b00 = a00 * a11 - a01 * a10;
    let b01 = a00 * a12 - a02 * a10;
    let b02 = a00 * a13 - a03 * a10;
    let b03 = a01 * a12 - a02 * a11;
    let b04 = a01 * a13 - a03 * a11;
    let b05 = a02 * a13 - a03 * a12;
    let b06 = a20 * a31 - a21 * a30;
    let b07 = a20 * a32 - a22 * a30;
    let b08 = a20 * a33 - a23 * a30;
    let b09 = a21 * a32 - a22 * a31;
    let b10 = a21 * a33 - a23 * a31;
    let b11 = a22 * a33 - a23 * a32;
    let t = [b00 * b11, b01 * b10, b02 * b09, b03 * b08, b04 * b07, b05 * b06];
    let det = t[0] - t[1] + t[2] + t[3] - t[4] + t[5];
    let term_max = t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if !det.is_finite() || det == 0.0 || (term_max > 0.0 && det.abs() < term_max * 1e-13) {
        return identity();
    }
    let d = 1.0 / det;
    [
        (a11 * b11 - a12 * b10 + a13 * b09) * d,
        (a02 * b10 - a01 * b11 - a03 * b09) * d,
        (a31 * b05 - a32 * b04 + a33 * b03) * d,
        (a22 * b04 - a21 * b05 - a23 * b03) * d,
        (a12 * b08 - a10 * b11 - a13 * b07) * d,
        (a00 * b11 - a02 * b08 + a03 * b07) * d,
        (a32 * b02 - a30 * b05 - a33 * b01) * d,
        (a20 * b05 - a22 * b02 + a23 * b01) * d,
        (a10 * b10 - a11 * b08 + a13 * b06) * d,
        (a01 * b08 - a00 * b10 - a03 * b06) * d,
        (a30 * b04 - a31 * b02 + a33 * b00) * d,
        (a21 * b02 - a20 * b04 - a23 * b00) * d,
        (a11 * b07 - a10 * b09 - a12 * b06) * d,
        (a00 * b09 - a01 * b07 + a02 * b06) * d,
        (a31 * b01 - a30 * b03 - a32 * b00) * d,
        (a20 * b03 - a21 * b01 + a22 * b00) * d,
    ]
    .map(|v| v as f32)
}

/// `mat4.perspectiveReversedZ` (depth 1 at near, 0 at far; `far = inf` for infinite).
pub fn perspective_reversed_z(fov_y: f64, aspect: f64, near: f64, far: f64) -> Mat4 {
    let f = 1.0 / (fov_y * 0.5).tan();
    let mut o = [0.0f32; 16];
    o[0] = (f / aspect) as f32;
    o[5] = f as f32;
    o[11] = -1.0;
    if far.is_finite() {
        o[10] = (near / (far - near)) as f32;
        o[14] = ((far * near) / (far - near)) as f32;
    } else {
        o[10] = 0.0;
        o[14] = near as f32;
    }
    o
}

/// `mat4.ortho01`: WebGPU orthographic with 0..1 depth.
pub fn ortho01(left: f64, right: f64, bottom: f64, top: f64, near: f64, far: f64) -> Mat4 {
    let lr = 1.0 / (left - right);
    let bt = 1.0 / (bottom - top);
    let nf = 1.0 / (near - far);
    let mut o = [0.0f32; 16];
    o[0] = (-2.0 * lr) as f32;
    o[5] = (-2.0 * bt) as f32;
    o[10] = nf as f32;
    o[12] = ((left + right) * lr) as f32;
    o[13] = ((top + bottom) * bt) as f32;
    o[14] = (near * nf) as f32;
    o[15] = 1.0;
    o
}

/// `mat4.lookAt`: right-handed view matrix.
pub fn look_at(eye: [f64; 3], target: [f64; 3], up: [f64; 3]) -> Mat4 {
    let (mut zx, mut zy, mut zz) = (eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]);
    let mut len = (zx * zx + zy * zy + zz * zz).sqrt();
    if len < 1e-8 {
        zz = 1.0;
        len = 1.0;
    }
    zx /= len;
    zy /= len;
    zz /= len;
    let (mut xx, mut xy, mut xz) = (up[1] * zz - up[2] * zy, up[2] * zx - up[0] * zz, up[0] * zy - up[1] * zx);
    len = (xx * xx + xy * xy + xz * xz).sqrt();
    if len < 1e-8 {
        (xx, xy, xz) = (1.0, 0.0, 0.0);
    } else {
        xx /= len;
        xy /= len;
        xz /= len;
    }
    let yx = zy * xz - zz * xy;
    let yy = zz * xx - zx * xz;
    let yz = zx * xy - zy * xx;
    [
        xx, yx, zx, 0.0,
        xy, yy, zy, 0.0,
        xz, yz, zz, 0.0,
        -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
        -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
        -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
        1.0,
    ]
    .map(|v| v as f32)
}

/// `mat4.transformPoint`.
pub fn transform_point(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    let m = m.map(f64::from);
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// The perspective subset of `OrbitCameraController.getCameraState()` that
/// `packSharedUniforms(cam)` and `OceanSurface.draw` read.
#[derive(Clone, Debug)]
pub struct CameraState {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    /// Unit vector from eye to target.
    pub forward: [f64; 3],
    pub fov_y: f64,
    pub aspect: f64,
    pub near: f64,
    pub far: f64,
    pub view: Mat4,
    pub proj_reversed_z: Mat4,
    pub view_proj_reversed_z: Mat4,
}

impl CameraState {
    /// Ultra Water's camera: fovY 50 deg, near 0.12, far 80000 (main.js `OrbitCameraController`).
    pub const FOV_Y: f64 = 50.0 * std::f64::consts::PI / 180.0;
    pub const NEAR: f64 = 0.12;
    pub const FAR: f64 = 80000.0;

    /// `getCameraState` for an eye/target pose (no roll, no principal offset).
    /// The orbit controller stores the pose as yaw/pitch/distance and recomputes
    /// the eye; that round trip only matters past `MAX_PITCH` (pi/2 - 1e-4).
    pub fn look_at(eye: [f64; 3], target: [f64; 3], fov_y: f64, aspect: f64, near: f64, far: f64) -> Self {
        let up = [0.0, 1.0, 0.0];
        let (dx, dy, dz) = (target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]);
        let l = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
        let forward = [dx / l, dy / l, dz / l];
        let view = look_at(eye, target, up);
        let proj_reversed_z = perspective_reversed_z(fov_y, aspect, near, far);
        let view_proj_reversed_z = multiply(&proj_reversed_z, &view);
        Self { eye, target, up, forward, fov_y, aspect, near, far, view, proj_reversed_z, view_proj_reversed_z }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_z_maps_near_to_one_and_far_to_zero() {
        let p = perspective_reversed_z(CameraState::FOV_Y, 16.0 / 9.0, 0.12, 80000.0);
        let depth = |z: f64| {
            let p = p.map(f64::from);
            let cz = p[10] * -z + p[14];
            let cw = p[11] * -z;
            cz / cw
        };
        assert!((depth(0.12) - 1.0).abs() < 1e-6);
        assert!(depth(80000.0).abs() < 1e-6);
    }

    #[test]
    fn invert_round_trips() {
        let v = look_at([3.0, 4.0, 5.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        let i = multiply(&v, &invert(&v));
        for (k, x) in i.iter().enumerate() {
            let e = if k % 5 == 0 { 1.0 } else { 0.0 };
            assert!((x - e).abs() < 1e-5, "{k}: {x}");
        }
    }
}
