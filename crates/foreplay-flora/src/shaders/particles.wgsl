// SPDX-License-Identifier: MPL-2.0
// GPU compute advection for seasonal flora particles (leaves, pollen, wildfire embers).
// Math matches `src/particles.rs` (`step_particles_cpu`) verbatim.

struct FloraParticle48 {
    pos_age: vec4<f32>,
    vel_kind: vec4<f32>,
    rot_color: vec4<f32>,
}

struct FloraParticleParams {
    // xy = grid origin XZ, z = cell size (m), w = grid dimension N as f32
    grid_origin_cell: vec4<f32>,
    // xy = ambient wind XZ (m/s), z = dt (s), w = time (s)
    wind_dt_time: vec4<f32>,
    // x = season_phase, y = wind_mps, z = burn_severity, w = ground_y
    season_burn: vec4<f32>,
    // x = particle_count, y = seed, z = pad0, w = pad1
    counts: vec4<u32>,
}

@group(0) @binding(0) var<uniform> params: FloraParticleParams;
@group(0) @binding(1) var<storage, read> wind_wake: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> particles: array<FloraParticle48>;
@group(0) @binding(3) var<storage, read_write> settled_count: atomic<u32>;

fn sample_wind_wake(pos: vec3<f32>) -> vec3<f32> {
    let ambient = vec3<f32>(params.wind_dt_time.x, 0.0, params.wind_dt_time.y);
    let origin_x = params.grid_origin_cell.x;
    let origin_z = params.grid_origin_cell.y;
    let cell_m = params.grid_origin_cell.z;
    let n_f = params.grid_origin_cell.w;
    if (!(n_f >= 2.0 && n_f <= 4096.0 && cell_m > 1e-5)) {
        return ambient;
    }
    let n = u32(n_f);
    let total = n * n;
    if (arrayLength(&wind_wake) < total) {
        return ambient;
    }
    let gx = (pos.x - origin_x) / cell_m - 0.5;
    let gz = (pos.z - origin_z) / cell_m - 0.5;
    let max_coord = n_f - 1.0;
    if (!(gx >= 0.0 && gz >= 0.0 && gx <= max_coord && gz <= max_coord)) {
        return ambient;
    }
    let x0 = min(u32(floor(gx)), n - 2u);
    let z0 = min(u32(floor(gz)), n - 2u);
    let fx = clamp(gx - f32(x0), 0.0, 1.0);
    let fz = clamp(gz - f32(z0), 0.0, 1.0);
    let i00 = z0 * n + x0;
    let i10 = i00 + 1u;
    let i01 = i00 + n;
    let i11 = i01 + 1u;
    // Matches `wind_lbm.wgsl` packing: [ux, uz, speed, drag].
    let c00 = vec3<f32>(wind_wake[i00].x, 0.0, wind_wake[i00].y);
    let c10 = vec3<f32>(wind_wake[i10].x, 0.0, wind_wake[i10].y);
    let c01 = vec3<f32>(wind_wake[i01].x, 0.0, wind_wake[i01].y);
    let c11 = vec3<f32>(wind_wake[i11].x, 0.0, wind_wake[i11].y);
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fz);
}

@compute @workgroup_size(64, 1, 1)
fn cs_step_flora_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let dt = clamp(params.wind_dt_time.z, 0.0, 1.0);
    let count = min(params.counts.x, arrayLength(&particles));
    if (idx >= count || !(dt > 0.0)) {
        return;
    }

    let time = params.wind_dt_time.w;
    let burn = clamp(params.season_burn.z, 0.0, 1.0);
    let ground_y = params.season_burn.w;
    let seed_term = f32(params.counts.y & 0x0FFFu) * 0.01732;
    let phase = f32(idx) * 1.618034 + seed_term;

    var p = particles[idx];
    var pos = p.pos_age.xyz;
    var age = p.pos_age.w;
    var vel = p.vel_kind.xyz;
    let kind = p.vel_kind.w;
    var spin = p.rot_color.x;

    if (kind < 0.5) {
        // Leaf: already settled leaves stay resting on the ground without double-counting.
        if (pos.y <= ground_y + 1e-4 && vel.y <= 0.0) {
            pos.y = ground_y;
            vel = vec3<f32>(0.0, 0.0, 0.0);
            age = age + dt;
        } else {
            let wind = sample_wind_wake(pos);
            let flutter_phase = (time + age) * 3.1 + phase;
            let accel = vec3<f32>(
                sin(flutter_phase) * 1.15,
                -1.65 + sin(flutter_phase * 2.0) * 0.35,
                cos(flutter_phase) * 1.15,
            );
            let drag = 1.8;
            let drag_k = exp(-drag * dt);
            let inv_drag = (1.0 - drag_k) / drag;
            vel = (vel - wind) * drag_k + wind + accel * inv_drag;
            spin = spin + (2.4 + 1.8 * cos(flutter_phase)) * dt;
            pos = pos + vel * dt;
            if (pos.y <= ground_y) {
                pos.y = ground_y;
                vel = vec3<f32>(0.0, 0.0, 0.0);
                atomicAdd(&settled_count, 1u);
            }
            age = age + dt;
        }
    } else if (kind < 1.5) {
        // Pollen: buoyant low-settling drift strongly coupled to wind.
        let wind = sample_wind_wake(pos);
        let drift_phase = (time + age) * 1.7 + phase;
        let accel = vec3<f32>(
            sin(drift_phase) * 0.45,
            -0.14 + sin(drift_phase * 1.37) * 0.28,
            cos(drift_phase * 0.91) * 0.45,
        );
        let drag = 3.2;
        let drag_k = exp(-drag * dt);
        let inv_drag = (1.0 - drag_k) / drag;
        vel = (vel - wind) * drag_k + wind + accel * inv_drag;
        spin = spin + 0.9 * dt;
        pos = pos + vel * dt;
        if (pos.y < ground_y) {
            pos.y = ground_y;
            if (vel.y < 0.0) {
                vel.y = 0.0;
            }
        }
        age = age + dt;
    } else {
        // Ember: rising buoyancy scaled by burn severity with turbulent swirl.
        let wind = sample_wind_wake(pos);
        let swirl_phase = (time + age) * 4.8 + phase;
        let buoyancy = 2.2 + 2.8 * burn;
        let accel = vec3<f32>(
            sin(swirl_phase) * 1.9,
            buoyancy - 0.65,
            cos(swirl_phase * 1.13) * 1.9,
        );
        let drag = 2.1;
        let drag_k = exp(-drag * dt);
        let inv_drag = (1.0 - drag_k) / drag;
        vel = (vel - wind) * drag_k + wind + accel * inv_drag;
        spin = spin + 6.5 * dt;
        pos = pos + vel * dt;
        if (pos.y < ground_y) {
            pos.y = ground_y;
            vel.y = abs(vel.y) * 0.25;
        }
        age = age + dt;
    }

    p.pos_age = vec4<f32>(pos, age);
    p.vel_kind = vec4<f32>(vel, kind);
    p.rot_color = vec4<f32>(spin, p.rot_color.yzw);
    particles[idx] = p;
}
