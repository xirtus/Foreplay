// SPDX-License-Identifier: MPL-2.0
// D2Q9 Lattice Boltzmann porous-canopy wind solver (BGK + Darcy-Forchheimer drag).
// Mirrors crates/foreplay-flora/src/wind_lbm.rs bit-for-formula.

struct WindLbmParams {
    grid_n: u32,
    cell_m: f32,
    tau: f32,
    ambient_vx: f32,
    ambient_vz: f32,
    dt: f32,
    drag_scale: f32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: WindLbmParams;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(3) var<storage, read> drag_field: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vel_wake: array<vec4<f32>>;

const LBM_MAX_U: f32 = 0.25;
const LBM_MAX_WIND_MPS: f32 = 25.0;
const MPS_TO_LBM: f32 = LBM_MAX_U / LBM_MAX_WIND_MPS;
const LBM_TO_MPS: f32 = LBM_MAX_WIND_MPS / LBM_MAX_U;
const INFLOW_SPONGE_ALPHA: f32 = 0.30;

fn clamp_lattice_vel(u: vec2<f32>) -> vec2<f32> {
    let spd_sq = dot(u, u);
    if (spd_sq > LBM_MAX_U * LBM_MAX_U) {
        return u * (LBM_MAX_U / sqrt(spd_sq));
    }
    return u;
}

@compute @workgroup_size(8, 8, 1)
fn cs_lbm_collide_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_n;
    if (n == 0u || n > 4096u || gid.x >= n || gid.y >= n) {
        return;
    }
    let cells = n * n;
    let f_len = cells * 9u;
    if (arrayLength(&drag_field) < cells || arrayLength(&out_vel_wake) < cells || arrayLength(&f_in) < f_len || arrayLength(&f_out) < f_len) {
        return;
    }

    let x = gid.x;
    let z = gid.y;
    let idx = z * n + x;
    let base = idx * 9u;
    let n_i = i32(n);

    var cx = array<i32, 9>(0, 1, -1, 0, 0, 1, -1, 1, -1);
    var cz = array<i32, 9>(0, 0, 0, 1, -1, 1, 1, -1, -1);
    var w = array<f32, 9>(
        4.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 9.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
        1.0 / 36.0,
    );

    var fi: array<f32, 9>;
    var rho: f32 = 0.0;
    var mx: f32 = 0.0;
    var mz: f32 = 0.0;
    for (var i: u32 = 0u; i < 9u; i = i + 1u) {
        let v = f_in[base + i];
        fi[i] = v;
        rho = rho + v;
        mx = mx + v * f32(cx[i]);
        mz = mz + v * f32(cz[i]);
    }

    var inv_rho: f32 = 0.0;
    if (rho > 1e-6) {
        inv_rho = 1.0 / rho;
    }
    var u = clamp_lattice_vel(vec2<f32>(mx * inv_rho, mz * inv_rho));

    // Semi-implicit Darcy-Forchheimer porous canopy drag sink: -drag * |u| * u.
    let drag_val = drag_field[idx];
    let dt_clamped = clamp(params.dt, 0.0, 2.0);
    let d_eff = max(drag_val * params.drag_scale * dt_clamped, 0.0);
    let spd = length(u);
    if (d_eff > 0.0 && spd > 1e-7) {
        u = u / (1.0 + d_eff * spd);
    }

    // Mass-conserving open-inflow sponge collar on the 2-cell upwind border.
    let u_amb = clamp_lattice_vel(vec2<f32>(params.ambient_vx, params.ambient_vz) * MPS_TO_LBM);
    let amb_mag = length(u_amb);
    if (amb_mag > 1e-6) {
        let dir = u_amb / amb_mag;
        let is_upwind_edge =
            (x < 2u && dir.x > 0.25) ||
            (x + 2u >= n && dir.x < -0.25) ||
            (z < 2u && dir.y > 0.25) ||
            (z + 2u >= n && dir.y < -0.25);
        if (is_upwind_edge) {
            u = u + (u_amb - u) * INFLOW_SPONGE_ALPHA;
        }
    }

    u = clamp_lattice_vel(u);
    let out_spd = length(u);
    out_vel_wake[idx] = vec4<f32>(u.x * LBM_TO_MPS, u.y * LBM_TO_MPS, out_spd * LBM_TO_MPS, drag_val);

    let inv_tau = 1.0 / max(params.tau, 0.55);
    let u2 = dot(u, u);
    for (var i: u32 = 0u; i < 9u; i = i + 1u) {
        let cu = f32(cx[i]) * u.x + f32(cz[i]) * u.y;
        let f_eq = w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
        let f_post = fi[i] - (fi[i] - f_eq) * inv_tau;
        let nx = u32((i32(x) + cx[i] + n_i) % n_i);
        let nz = u32((i32(z) + cz[i] + n_i) % n_i);
        f_out[(nz * n + nx) * 9u + i] = f_post;
    }
}
