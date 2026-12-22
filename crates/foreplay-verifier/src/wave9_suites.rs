//! Track E Wave 9: Adversarial Verifier Proptest & Fuzz Suites (`src/wave9_suites.rs`).
//!
//! 7 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 68 -> 75 suites):
//! 1. `prop_fluidflux_river_and_obstacles_conserve_non_negative_depth` (`foreplay-render::water`)
//! 2. `prop_parkour_climb_grapple_swim_invariants` (`foreplay-physics::parkour_climb`)
//! 3. `prop_aerial_flight_and_tracked_tank_finite_dynamics` (`foreplay-physics::aerial_armor`)
//! 4. `prop_polymesh_plane_slicer_watertight_volume_conservation` (`foreplay-polyamour::mesh_slicer`)
//! 5. `prop_bullet_time_immunity_and_replicated_grab_tokens` (`foreplay-physics::grab_and_time`)
//! 6. `prop_weapon_attachments_cascade_detach_and_rail_clearance` (`foreplay-fps::attachments`)
//! 7. `prop_factory_brownout_and_spatial_grid_item_conservation` (`foreplay-rpg::{factory_waves, spatial_grid}`)

use std::collections::BTreeMap;

use bevy_math::{Vec2, Vec3};
use foreplay_fps::attachments::{
    AttachmentError, AttachmentInventory, AttachmentPart, AttachmentSlotKind, RailOccupancy,
    RailZone, WeaponBuild,
};
use foreplay_ir::NodeId;
use foreplay_physics::aerial_armor::{
    AerialFlightController, FlightEnvironment, FlightFeelSpec, FlightInput, FlightMode,
    TankFeelSpec, TankInput, TrackedTankDynamics,
};
use foreplay_physics::grab_and_time::{
    GrabError, GrabHandleFeelSpec, ServerGrabArbiter, TimeDilationController, TimeDilationFeelSpec,
    TimeEntityConfig,
};
use foreplay_physics::parkour_climb::{
    GrappleFeelSpec, GrappleInput, GrapplePendulumSolver, GrappleState, SwimController,
    SwimFeelSpec, SwimInput, WaterVolume,
};
use foreplay_physics::{Collider3D, PhysicsBody3D};
use foreplay_polyamour::mesh_slicer::{
    SliceOptions, SlicePlane, compute_signed_volume, is_watertight_manifold,
    slice_polymesh_by_plane,
};
use foreplay_polyamour::primitives::primitive_cube;
use foreplay_render::water::{FluxObstacleMask, RiverSplineEmitter, ShallowWaterGrid};
use foreplay_rpg::factory_waves::{FactoryNetwork, GeneratorKind, MachineNode};
use foreplay_rpg::spatial_grid::{SpatialGridError, SpatialGridInventory, SpatialItemSpec};

use crate::VerificationReceipt;

// ============================================================================
// Suite 69 (Wave 9.1): FluidFlux RiverSplineEmitter & FluxObstacleMask
// ============================================================================

/// Validates that [`RiverSplineEmitter`] combined with [`FluxObstacleMask`] and
/// [`ShallowWaterGrid::step`] never produces negative water depth or NaN surface elevations.
#[allow(clippy::too_many_arguments)]
pub fn check_fluidflux_river_and_obstacles_conserve_non_negative_depth(
    grid_dim: usize,
    cell_size: f32,
    initial_depth: f32,
    channel_width: f32,
    flow_speed: f32,
    target_depth: f32,
    obstacle_center_norm: [f32; 2],
    obstacle_radius: f32,
    obstacle_height: f32,
    obstacle_vel: [f32; 2],
    full_wall: bool,
    dt: f32,
) -> Result<(), String> {
    let dim = grid_dim.clamp(6, 20);
    let cs = cell_size.clamp(0.25, 2.0);
    let mut grid = ShallowWaterGrid::new(dim, dim, cs, Vec2::ZERO, initial_depth.clamp(0.0, 2.0));

    // Gentle sloped bed without non-finite elevations.
    for z in 0..grid.height {
        for x in 0..grid.width {
            grid.set_bed_height(x, z, (grid.width - x) as f32 * 0.03);
        }
    }

    let extent = dim as f32 * cs;
    let waypoints = vec![
        Vec3::new(0.1 * extent, 1.0, 0.5 * extent),
        Vec3::new(0.5 * extent, 0.5, 0.4 * extent),
        Vec3::new(0.9 * extent, 0.0, 0.6 * extent),
    ];
    let mut river = RiverSplineEmitter::new(
        waypoints,
        channel_width.clamp(0.5, extent),
        flow_speed.clamp(-12.0, 12.0),
    );
    river.target_depth = target_depth.clamp(0.0, 3.0);

    let mut mask = FluxObstacleMask::new(grid.width, grid.height);
    let obs_center = Vec2::new(
        obstacle_center_norm[0].clamp(0.1, 0.9) * extent,
        obstacle_center_norm[1].clamp(0.1, 0.9) * extent,
    );
    let obs_v = Vec2::new(
        obstacle_vel[0].clamp(-8.0, 8.0),
        obstacle_vel[1].clamp(-8.0, 8.0),
    );
    let obs_h = obstacle_height.clamp(-2.0, 5.0);
    mask.rasterize_cylinder_world(
        &grid,
        obs_center,
        obstacle_radius.clamp(0.2, extent * 0.3),
        obs_h,
        obs_v,
        full_wall,
    );
    mask.rasterize_box_world(
        &grid,
        Vec2::new(0.35 * extent, 0.55 * extent),
        Vec2::splat(cs * 0.8),
        obs_h,
        -obs_v * 0.5,
        !full_wall,
    );

    // First test closed conservation with obstacles only (no emitter inflow/outflow).
    let mut closed_grid = grid.clone();
    closed_grid.set_obstacle_mask(Some(mask.clone()));
    let closed_initial_vol = closed_grid.total_volume();
    let step_dt = dt.clamp(0.005, 0.05);
    for step_idx in 0..8 {
        closed_grid.step(step_dt);
        for &d in &closed_grid.water_depth {
            if !d.is_finite() || d < 0.0 {
                return Err(format!(
                    "closed obstacle step {step_idx} produced invalid water_depth {d}"
                ));
            }
        }
    }
    let closed_final_vol = closed_grid.total_volume();
    if !closed_final_vol.is_finite()
        || (closed_final_vol - closed_initial_vol).abs() > 1e-2 * closed_initial_vol.max(1.0)
    {
        return Err(format!(
            "closed obstacle water volume drifted: initial={closed_initial_vol}, final={closed_final_vol}"
        ));
    }

    // Now test RiverSplineEmitter + FluxObstacleMask together.
    grid.set_obstacle_mask(Some(mask));
    for step_idx in 0..12 {
        let delta_vol = river.apply(&mut grid, step_dt);
        if !delta_vol.is_finite() {
            return Err(format!(
                "RiverSplineEmitter::apply emitted non-finite delta_vol at step {step_idx}"
            ));
        }
        grid.step(step_dt);

        for z in 0..grid.height {
            for x in 0..grid.width {
                let i = z * grid.width + x;
                let d = grid.water_depth[i];
                if !d.is_finite() || d < 0.0 {
                    return Err(format!(
                        "river+obstacle step {step_idx} cell ({x},{z}) invalid depth: {d}"
                    ));
                }
                let elev = grid.surface_elevation(x, z);
                if !elev.is_finite() {
                    return Err(format!(
                        "river+obstacle step {step_idx} cell ({x},{z}) non-finite surface_elevation: {elev}"
                    ));
                }
                let fx = grid.flux_x[i];
                let fz = grid.flux_z[i];
                let foam = grid.foam[i];
                if !fx.is_finite() || !fz.is_finite() || !foam.is_finite() {
                    return Err(format!(
                        "river+obstacle step {step_idx} cell ({x},{z}) non-finite flux/foam"
                    ));
                }
            }
        }
    }

    Ok(())
}

pub fn verify_fluidflux_river_and_obstacles_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..20usize {
        cases_executed += 1;
        let res = check_fluidflux_river_and_obstacles_conserve_non_negative_depth(
            8 + (i % 7),
            0.5 + (i % 4) as f32 * 0.25,
            (i % 5) as f32 * 0.2,
            2.0 + (i % 4) as f32,
            -4.0 + (i % 9) as f32 * 1.2,
            0.6 + (i % 3) as f32 * 0.3,
            [0.3 + (i % 5) as f32 * 0.1, 0.4 + (i % 4) as f32 * 0.1],
            0.6 + (i % 3) as f32 * 0.4,
            0.4 + (i % 4) as f32 * 0.5,
            [(i as f32 - 10.0) * 0.3, ((i % 5) as f32 - 2.0) * 0.4],
            i % 2 == 0,
            0.016 + (i % 3) as f32 * 0.01,
        );
        if res.is_err() {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave9_fluidflux_river_and_obstacles_non_negative_depth".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 70 (Wave 9.2): Parkour GrapplePendulumSolver & SwimController
// ============================================================================

/// Validates that [`GrapplePendulumSolver`] enforces `rope_length <= max_rope_length` and
/// taut rope bounds, and that [`SwimController`] always clamps `oxygen` in `[0.0, max_oxygen]`.
pub fn check_parkour_climb_grapple_swim_invariants(
    max_rope_length: f32,
    initial_dist_ratio: f32,
    grapple_inputs: &[([f32; 3], f32)],
    max_oxygen: f32,
    swim_start_y: f32,
    swim_inputs: &[(f32, f32, f32, f32, f32, bool)],
    dt: f32,
) -> Result<(), String> {
    let step_dt = dt.clamp(0.005, 0.05);

    // 1. GrapplePendulumSolver rope length invariants
    let mut gfeel = GrappleFeelSpec::default();
    gfeel.max_rope_length = max_rope_length.clamp(5.0, 60.0);
    gfeel.min_rope_length = gfeel.min_rope_length.min(gfeel.max_rope_length * 0.5);

    let anchor = Vec3::new(0.0, 30.0, 0.0);
    let dist = (gfeel.max_rope_length * initial_dist_ratio.clamp(0.2, 0.95))
        .max(gfeel.min_rope_length + 0.5);
    let mut grapple = GrapplePendulumSolver::new(anchor + Vec3::new(dist, 0.0, 0.0), gfeel);

    // Out-of-range anchor must be rejected.
    if grapple.attach(anchor + Vec3::new(gfeel.max_rope_length * 3.0, 0.0, 0.0)) {
        return Err("GrapplePendulumSolver attached beyond max_rope_length".into());
    }
    if !grapple.attach(anchor) {
        return Err("GrapplePendulumSolver failed to attach within max_rope_length".into());
    }

    let gravity = Vec3::new(0.0, -9.81, 0.0);
    for (step_idx, &(pump_raw, reel_raw)) in grapple_inputs.iter().enumerate() {
        let input = GrappleInput {
            swing_pump_dir: Vec3::new(pump_raw[0], pump_raw[1], pump_raw[2]),
            reel_input: reel_raw,
            detach_requested: false,
        };
        grapple.step(step_dt, &input, gravity);
        if !grapple.position.is_finite() || !grapple.velocity.is_finite() {
            return Err(format!(
                "GrapplePendulumSolver non-finite state at step {step_idx}"
            ));
        }
        if let GrappleState::Swinging {
            anchor: a,
            rope_length,
            current_distance,
            tension,
        } = grapple.state
        {
            if !rope_length.is_finite()
                || !current_distance.is_finite()
                || !tension.is_finite()
                || rope_length > gfeel.max_rope_length + 1e-4
                || rope_length < gfeel.min_rope_length - 1e-4
            {
                return Err(format!(
                    "Grapple rope_length {rope_length} out of [{}, {}]",
                    gfeel.min_rope_length, gfeel.max_rope_length
                ));
            }
            let measured_dist = (a - grapple.position).length();
            if measured_dist > rope_length + 1e-3 || measured_dist > gfeel.max_rope_length + 1e-3 {
                return Err(format!(
                    "Grapple taut rope exceeded: dist={measured_dist}, rope_len={rope_length}, max={}",
                    gfeel.max_rope_length
                ));
            }
        }
    }

    // 2. SwimController oxygen clamping in [0.0, max_oxygen]
    let sfeel = SwimFeelSpec {
        max_oxygen: max_oxygen.clamp(2.0, 80.0),
        oxygen_drain_per_s: 3.0,
        oxygen_regen_per_s: 8.0,
        ..SwimFeelSpec::default()
    };
    let water = WaterVolume {
        surface_y: 0.0,
        floor_y: -25.0,
        ..WaterVolume::default()
    };
    let mut swim = SwimController::new(Vec3::new(0.0, swim_start_y.clamp(-20.0, 5.0), 0.0), sfeel);

    for (step_idx, &(fwd, right, vert, yaw, pitch, sprint)) in swim_inputs.iter().enumerate() {
        let input = SwimInput {
            move_forward: fwd,
            move_right: right,
            vertical_input: vert,
            yaw_rad: yaw,
            pitch_rad: pitch,
            sprint,
        };
        let out = swim.step(step_dt, &water, &input, -9.81);
        if !out.oxygen.is_finite()
            || out.oxygen < 0.0
            || out.oxygen > swim.feel.max_oxygen + 1e-5
            || (swim.oxygen - out.oxygen).abs() > 1e-6
        {
            return Err(format!(
                "SwimController oxygen {} out of [0, {}] at step {step_idx}",
                out.oxygen, swim.feel.max_oxygen
            ));
        }
        if !out.submersion_ratio.is_finite()
            || !(0.0..=1.0).contains(&out.submersion_ratio)
            || !out.hypoxia_damage.is_finite()
            || out.hypoxia_damage < 0.0
            || !swim.position.is_finite()
            || !swim.velocity.is_finite()
        {
            return Err(format!(
                "SwimController invalid kinematics/telemetry at step {step_idx}"
            ));
        }
    }

    Ok(())
}

pub fn verify_parkour_climb_grapple_swim_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let g_inputs: Vec<([f32; 3], f32)> = (0..25)
            .map(|k| {
                let f = (k + i) as f32;
                (
                    [f.sin() * 2.0, (f * 0.5).cos(), (f * 0.3).sin()],
                    ((k % 5) as f32 - 2.0) * 0.75,
                )
            })
            .collect();
        let s_inputs: Vec<(f32, f32, f32, f32, f32, bool)> = (0..35)
            .map(|k| {
                let dive = if k < 20 { -1.0 } else { 1.0 };
                (
                    1.0,
                    ((k % 3) as f32 - 1.0) * 0.5,
                    dive,
                    (k + i) as f32 * 0.2,
                    dive * 0.8,
                    k % 2 == 0,
                )
            })
            .collect();
        if check_parkour_climb_grapple_swim_invariants(
            12.0 + (i % 10) as f32 * 3.0,
            0.3 + (i % 6) as f32 * 0.1,
            &g_inputs,
            5.0 + (i % 8) as f32 * 2.5,
            -3.0 + (i % 5) as f32,
            &s_inputs,
            0.03,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave9_parkour_climb_grapple_swim_invariants".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 71 (Wave 9.3): AerialFlightController & TrackedTankDynamics
// ============================================================================

/// Tuple `(throttle, steer, direct_tracks, desired_world_aim_dir, fire_cannon)` for tank dynamics checks.
pub type TankInputSample = (f32, f32, Option<[f32; 2]>, [f32; 3], bool);

/// Validates that [`AerialFlightController`] and [`TrackedTankDynamics`] always produce finite
/// velocities, positions, and unit orientations across arbitrary stick, throttle, and aim inputs.
pub fn check_aerial_flight_and_tracked_tank_finite_dynamics(
    flight_inputs: &[(f32, f32, f32, f32, f32, f32, bool)],
    wind: [f32; 3],
    tank_inputs: &[TankInputSample],
    dt: f32,
) -> Result<(), String> {
    let step_dt = dt.clamp(0.002, 0.05);
    let env = FlightEnvironment {
        wind_velocity: Vec3::new(
            wind[0].clamp(-40.0, 40.0),
            wind[1].clamp(-20.0, 20.0),
            wind[2].clamp(-40.0, 40.0),
        ),
        ..FlightEnvironment::default()
    };

    for (mode, feel) in [
        (FlightMode::HeroicHover, FlightFeelSpec::heroic_superhero()),
        (FlightMode::FixedWing, FlightFeelSpec::modern_rpg_jet()),
    ] {
        let mut flyer = AerialFlightController::new(Vec3::new(0.0, 300.0, 0.0), mode, feel);
        if mode == FlightMode::FixedWing {
            flyer.linear_velocity = Vec3::new(0.0, 0.0, -120.0);
        }

        for (step_idx, &(thr, strafe, vert, pitch, roll, yaw, ab)) in
            flight_inputs.iter().enumerate()
        {
            let input = FlightInput {
                throttle: thr,
                strafe,
                vertical_thrust: vert,
                pitch,
                roll,
                yaw,
                afterburner: ab,
            };
            let tel = flyer.step(step_dt, &input, &env);
            if !flyer.position.is_finite()
                || !flyer.linear_velocity.is_finite()
                || !flyer.rotation.is_finite()
                || (flyer.rotation.length() - 1.0).abs() > 1e-3
                || !flyer.boost_energy.is_finite()
                || flyer.boost_energy < 0.0
                || flyer.boost_energy > 100.0 + 1e-5
            {
                return Err(format!(
                    "AerialFlightController ({mode:?}) invalid state at step {step_idx}"
                ));
            }
            if !tel.airspeed_mps.is_finite()
                || !tel.mach_number.is_finite()
                || !tel.aoa_deg.is_finite()
                || !tel.lift_coeff.is_finite()
                || !tel.drag_coeff.is_finite()
                || !tel.bank_angle_deg.is_finite()
            {
                return Err(format!(
                    "AerialFlightController ({mode:?}) non-finite telemetry at step {step_idx}"
                ));
            }
        }
    }

    let mut tank = TrackedTankDynamics::new(Vec3::new(0.0, 1.15, 0.0), TankFeelSpec::default());
    for (step_idx, &(throttle, steer, direct_tracks, aim, fire)) in tank_inputs.iter().enumerate() {
        let input = TankInput {
            throttle,
            steer,
            direct_tracks,
            desired_world_aim_dir: Vec3::new(aim[0], aim[1], aim[2]),
            fire_cannon: fire,
        };
        let out = tank.step(step_dt, &input, None);
        let hull_rot = tank.hull_rotation();
        if !tank.position.is_finite()
            || !tank.linear_velocity.is_finite()
            || !tank.hull_yaw_rad.is_finite()
            || !tank.hull_yaw_rate.is_finite()
            || !tank.turret_yaw_rad.is_finite()
            || !tank.barrel_pitch_rad.is_finite()
            || !tank.suspension_pitch_rad.is_finite()
            || !tank.suspension_roll_rad.is_finite()
            || !hull_rot.is_finite()
            || (hull_rot.length() - 1.0).abs() > 1e-3
            || !out.barrel_world_dir.is_finite()
            || !out.left_track_drive.is_finite()
            || !out.right_track_drive.is_finite()
        {
            return Err(format!(
                "TrackedTankDynamics invalid state at step {step_idx}"
            ));
        }
    }

    Ok(())
}

pub fn verify_aerial_flight_and_tracked_tank_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..20usize {
        cases_executed += 1;
        let f_inputs: Vec<(f32, f32, f32, f32, f32, f32, bool)> = (0..30)
            .map(|k| {
                let s = ((k + i) as f32) * 0.4;
                (
                    s.sin() * 1.5,
                    s.cos() * 1.5,
                    (s * 0.5).sin(),
                    (s * 0.7).cos() * 2.0,
                    s.sin() * 2.0,
                    (s * 0.3).cos() * 2.0,
                    k % 3 == 0,
                )
            })
            .collect();
        let t_inputs: Vec<TankInputSample> = (0..30)
            .map(|k| {
                let s = ((k + i) as f32) * 0.35;
                let direct = if k % 4 == 0 {
                    Some([s.sin() * 2.0, -s.cos() * 2.0])
                } else {
                    None
                };
                let aim = if k % 7 == 0 {
                    [0.0, 0.0, 0.0]
                } else {
                    [s.cos(), (s * 0.3).sin() * 0.5, s.sin()]
                };
                (s.sin() * 1.5, s.cos() * 1.5, direct, aim, k % 5 == 0)
            })
            .collect();

        if check_aerial_flight_and_tracked_tank_finite_dynamics(
            &f_inputs,
            [(i as f32 - 10.0) * 2.0, 1.5, -3.0],
            &t_inputs,
            0.016,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave9_aerial_flight_and_tracked_tank_finite_dynamics".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 72 (Wave 9.4): PolyMesh Plane Slicer Watertight Volume Conservation
// ============================================================================

/// Validates that slicing a centered cube across an intersecting plane yields two watertight
/// manifold meshes whose summed volume matches the original cube within `1e-2`.
pub fn check_polymesh_plane_slicer_watertight_volume_conservation(
    cube_size: f32,
    origin_frac: [f32; 3],
    azimuth_rad: f32,
    normal_y: f32,
) -> Result<(), String> {
    let size = cube_size.clamp(0.5, 6.0);
    let cube = primitive_cube(size);
    let orig_vol = compute_signed_volume(&cube).abs();

    // Keep plane origin well inside [-0.25*size, +0.25*size]^3 so every unit normal strictly
    // bisects the centered cube [-0.5*size, +0.5*size]^3 into two non-empty halves.
    let origin = Vec3::new(
        origin_frac[0].clamp(-0.25, 0.25) * size,
        origin_frac[1].clamp(-0.25, 0.25) * size,
        origin_frac[2].clamp(-0.25, 0.25) * size,
    );
    let ny = normal_y.clamp(-0.99, 0.99);
    let horiz = (1.0 - ny * ny).max(0.0).sqrt();
    let normal = Vec3::new(horiz * azimuth_rad.cos(), ny, horiz * azimuth_rad.sin());
    let plane = SlicePlane::new(origin, normal);

    let res = slice_polymesh_by_plane(&cube, plane, &SliceOptions::default());
    if !res.is_sliced() {
        return Err(format!(
            "intersecting plane {plane:?} on cube(size={size}) failed to split into two halves"
        ));
    }

    let above = res.above.as_ref().ok_or("missing above mesh")?;
    let below = res.below.as_ref().ok_or("missing below mesh")?;

    if !is_watertight_manifold(above) {
        return Err("sliced above half is not a watertight manifold".into());
    }
    if !is_watertight_manifold(below) {
        return Err("sliced below half is not a watertight manifold".into());
    }

    let vol_a = compute_signed_volume(above);
    let vol_b = compute_signed_volume(below);
    if !vol_a.is_finite() || !vol_b.is_finite() || vol_a <= 0.0 || vol_b <= 0.0 {
        return Err(format!(
            "invalid signed half volumes: above={vol_a}, below={vol_b}"
        ));
    }

    let sum_vol = vol_a + vol_b;
    let diff = (sum_vol - orig_vol).abs();
    if diff > 1e-2 {
        return Err(format!(
            "volume conservation violated: orig={orig_vol}, sum={sum_vol}, diff={diff}"
        ));
    }

    Ok(())
}

pub fn verify_polymesh_plane_slicer_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..30usize {
        cases_executed += 1;
        let f = i as f32;
        let res = check_polymesh_plane_slicer_watertight_volume_conservation(
            1.0 + (i % 5) as f32 * 0.75,
            [
                ((i % 5) as f32 - 2.0) * 0.1,
                (((i * 3) % 5) as f32 - 2.0) * 0.1,
                (((i * 7) % 5) as f32 - 2.0) * 0.1,
            ],
            f * 0.41,
            -0.85 + (i % 9) as f32 * 0.2,
        );
        if res.is_err() {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave9_polymesh_plane_slicer_watertight_volume_conservation".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 73 (Wave 9.5): Matrix Bullet-Time Immunity & ServerGrabArbiter Tokens
// ============================================================================

/// Validates that hero-immune `dt >= world_dt` during bullet-time slow-mo (including inside
/// [`TimeBubble`] domes) and that [`ServerGrabArbiter`] issues strictly monotonic ownership tokens.
pub fn check_bullet_time_immunity_and_replicated_grab_tokens(
    bullet_time_scale: f32,
    hero_immunity: f32,
    bubble_scale: f32,
    raw_dts: &[f32],
    query_pos: [f32; 3],
    grab_ops: &[(usize, u64, bool)],
) -> Result<(), String> {
    // 1. TimeDilationController hero immunity invariant
    let feel = TimeDilationFeelSpec {
        bullet_time_scale: bullet_time_scale.clamp(0.01, 0.95),
        default_player_immunity: hero_immunity.clamp(0.0, 1.0),
        ..TimeDilationFeelSpec::default()
    };
    let mut ctrl = TimeDilationController::new(feel);
    if !ctrl.set_bullet_time_active(true) {
        return Err("TimeDilationController failed to activate at full focus".into());
    }
    ctrl.spawn_bubble(
        Vec3::ZERO,
        15.0,
        bubble_scale.clamp(0.01, 0.9),
        0.2,
        Some(5.0),
        None,
    );

    let pos = Vec3::new(
        query_pos[0].clamp(-20.0, 20.0),
        query_pos[1].clamp(-20.0, 20.0),
        query_pos[2].clamp(-20.0, 20.0),
    );

    for (step_idx, &raw) in raw_dts.iter().enumerate() {
        let dt = raw.clamp(0.001, 0.05);
        let summary = ctrl.step(dt);
        if !summary.global_time_scale.is_finite()
            || !summary.focus_meter.is_finite()
            || summary.focus_meter < 0.0
            || summary.focus_meter > ctrl.feel.max_focus_meter + 1e-5
        {
            return Err(format!(
                "TimeDilationController invalid summary at step {step_idx}"
            ));
        }

        let hero_dt = ctrl.compute_player_dt(dt, pos);
        let world_dt = ctrl.compute_world_dt(dt, pos);
        if !hero_dt.is_finite() || !world_dt.is_finite() {
            return Err("TimeDilationController emitted non-finite dt".into());
        }
        if hero_dt + 1e-6 < world_dt {
            return Err(format!(
                "hero_dt ({hero_dt}) < world_dt ({world_dt}) during slow-mo at step {step_idx}"
            ));
        }

        // With positive immunity and active dilation (< 1.0), hero_dt must strictly exceed world_dt.
        let strict_hero = ctrl.compute_entity_dt(dt, pos, &TimeEntityConfig::player(0.8));
        if summary.global_time_scale < 0.99 && strict_hero <= world_dt {
            return Err(format!(
                "strict hero_dt ({strict_hero}) did not exceed world_dt ({world_dt}) at scale {}",
                summary.global_time_scale
            ));
        }
    }

    // 2. ServerGrabArbiter strictly monotonic token sequence
    let grab_feel = GrabHandleFeelSpec::default();
    let mut arbiter = ServerGrabArbiter::new();
    let bodies: Vec<PhysicsBody3D> = (1..=4u32)
        .map(|i| {
            let mut b = PhysicsBody3D::new(
                NodeId::new(i, 1).expect("valid NodeId"),
                Vec3::new(0.0, 0.0, -1.5),
                Collider3D::Sphere { radius: 0.4 },
            );
            b.mass = 5.0;
            b
        })
        .collect();

    let mut last_seq = 0u64;
    let mut held_tokens: BTreeMap<NodeId, _> = BTreeMap::new();

    for &(body_idx_raw, client_raw, do_release) in grab_ops {
        arbiter.advance_tick();
        let body = &bodies[body_idx_raw % bodies.len()];
        let client_id = (client_raw % 3) + 1;

        if do_release {
            if let Some(tok) = held_tokens.remove(&body.id) {
                arbiter
                    .release(&tok)
                    .map_err(|e| format!("failed to release held token: {e}"))?;
                if !matches!(
                    arbiter.validate_token(&tok),
                    Err(GrabError::StaleToken { .. })
                ) {
                    return Err("released grab token still validated cleanly".into());
                }
            }
            continue;
        }

        match arbiter.try_acquire(body, client_id, Vec3::ZERO, &grab_feel) {
            Ok(tok) => {
                if tok.server_sequence <= last_seq {
                    return Err(format!(
                        "ServerGrabArbiter sequence not strictly monotonic: prev={last_seq}, got={}",
                        tok.server_sequence
                    ));
                }
                last_seq = tok.server_sequence;
                arbiter
                    .validate_token(&tok)
                    .map_err(|e| format!("newly issued grab token failed validation: {e}"))?;
                held_tokens.insert(body.id, tok);
            }
            Err(GrabError::AlreadyOwnedByOther { owner_client_id }) => {
                let current = arbiter
                    .owner_of(body.id)
                    .ok_or("missing owner on conflict")?;
                if current.owner_client_id != owner_client_id {
                    return Err("owner_of mismatch on AlreadyOwnedByOther".into());
                }
            }
            Err(e) => return Err(format!("unexpected grab error: {e}")),
        }
    }

    Ok(())
}

pub fn verify_bullet_time_and_grab_tokens_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let ops: Vec<(usize, u64, bool)> = (0..24)
            .map(|k| ((k + i) % 4, ((k * 3 + i) % 3) as u64, k % 5 == 4))
            .collect();
        let res = check_bullet_time_immunity_and_replicated_grab_tokens(
            0.05 + (i % 5) as f32 * 0.1,
            (i % 6) as f32 * 0.2,
            0.05 + (i % 4) as f32 * 0.1,
            &[0.016; 16],
            [(i as f32 - 12.0) * 0.8, 0.0, 2.0],
            &ops,
        );
        if res.is_err() {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave9_bullet_time_immunity_and_replicated_grab_tokens".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 74 (Wave 9.6): Weapon Attachments Cascade Detach & Rail Clearance
// ============================================================================

/// Validates that unequipping `Handguard` never leaves orphan `Underbarrel`/`TacticalRail`
/// attachments equipped, and overlapping mm rail spans always return `Err(AttachmentError::RailCollision)`.
pub fn check_weapon_attachments_cascade_detach_and_rail_clearance(
    span_a: (i32, i32),
    span_b: (i32, i32),
    zone_idx: u8,
) -> Result<(), String> {
    let mut build = WeaponBuild::default();
    let mut inventory = AttachmentInventory::new();

    // 1. Dependent child slots must be locked before Handguard is mounted.
    let underbarrel_grip = AttachmentPart::new(
        "afg_grip",
        "Angled Foregrip",
        AttachmentSlotKind::Underbarrel,
    )
    .with_rail_occupancy(RailOccupancy::span(RailZone::BottomHandguardRail, 20, 110));

    let tac_laser = AttachmentPart::new("peq15", "PEQ-15 Laser", AttachmentSlotKind::TacticalRail)
        .with_rail_occupancy(RailOccupancy::span(RailZone::LeftHandguardRail, 30, 100));

    if !matches!(
        build.equip(underbarrel_grip.clone()),
        Err(AttachmentError::SlotLocked {
            slot: AttachmentSlotKind::Underbarrel,
            required_parent: AttachmentSlotKind::Handguard
        })
    ) {
        return Err("Underbarrel equipped without Handguard".into());
    }
    if !matches!(
        build.equip(tac_laser.clone()),
        Err(AttachmentError::SlotLocked {
            slot: AttachmentSlotKind::TacticalRail,
            required_parent: AttachmentSlotKind::Handguard
        })
    ) {
        return Err("TacticalRail equipped without Handguard".into());
    }

    // Mount Handguard, Underbarrel, and TacticalRail, then unequip Handguard via inventory.
    let handguard =
        AttachmentPart::new("mlok_hg", "M-LOK Handguard", AttachmentSlotKind::Handguard);
    inventory.insert(handguard);
    inventory.insert(underbarrel_grip);
    inventory.insert(tac_laser);

    build
        .equip_from_inventory("mlok_hg", &mut inventory)
        .map_err(|e| format!("failed to equip handguard: {e}"))?;
    build
        .equip_from_inventory("afg_grip", &mut inventory)
        .map_err(|e| format!("failed to equip underbarrel: {e}"))?;
    build
        .equip_from_inventory("peq15", &mut inventory)
        .map_err(|e| format!("failed to equip tactical rail: {e}"))?;

    let detached = build.unequip_to_inventory(AttachmentSlotKind::Handguard, &mut inventory);
    if detached.len() != 3 {
        return Err(format!(
            "expected 3 cascade-detached parts on Handguard removal, got {}",
            detached.len()
        ));
    }
    if build.equipped(AttachmentSlotKind::Handguard).is_some()
        || build.equipped(AttachmentSlotKind::Underbarrel).is_some()
        || build.equipped(AttachmentSlotKind::TacticalRail).is_some()
    {
        return Err("unequipping Handguard left orphan Underbarrel/TacticalRail equipped".into());
    }
    if inventory.total_items() != 3 {
        return Err("unequip_to_inventory failed to conserve all 3 parts".into());
    }

    // 2. Rail clearance interval overlap vs disjoint verification across arbitrary mm spans.
    let zones = [
        RailZone::TopReceiverRail,
        RailZone::TopHandguardRail,
        RailZone::BottomHandguardRail,
        RailZone::LeftHandguardRail,
        RailZone::RightHandguardRail,
    ];
    let zone = zones[zone_idx as usize % zones.len()];

    let (a0, a1) = if span_a.0 <= span_a.1 {
        (span_a.0, span_a.1.max(span_a.0 + 1))
    } else {
        (span_a.1, span_a.0.max(span_a.1 + 1))
    };
    let (b0, b1) = if span_b.0 <= span_b.1 {
        (span_b.0, span_b.1.max(span_b.0 + 1))
    } else {
        (span_b.1, span_b.0.max(span_b.1 + 1))
    };

    let part_a = AttachmentPart::new("optic_a", "Optic A", AttachmentSlotKind::Optic)
        .with_rail_occupancy(RailOccupancy::span(zone, a0, a1));
    let part_b = AttachmentPart::new("barrel_b", "Rail Mount B", AttachmentSlotKind::Barrel)
        .with_rail_occupancy(RailOccupancy::span(zone, b0, b1));

    build
        .equip(part_a)
        .map_err(|e| format!("failed to equip base rail part_a: {e}"))?;
    let snapshot_before = build.clone();

    let overlaps = a0 < b1 && b0 < a1;
    let res = build.equip(part_b);
    if overlaps {
        if !matches!(res, Err(AttachmentError::RailCollision { .. })) {
            return Err(format!(
                "overlapping rail spans [{a0},{a1}) and [{b0},{b1}) on {zone:?} did not return RailCollision: {res:?}"
            ));
        }
        if build != snapshot_before {
            return Err("failed RailCollision equip mutated WeaponBuild".into());
        }
    } else if res.is_err() {
        return Err(format!(
            "disjoint rail spans [{a0},{a1}) and [{b0},{b1}) on {zone:?} unexpectedly failed: {res:?}"
        ));
    }

    Ok(())
}

pub fn verify_weapon_attachments_cascade_and_rail_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    let spans = [
        ((0, 100), (50, 150)),
        ((0, 100), (100, 200)),
        ((40, 80), (60, 70)),
        ((10, 30), (40, 60)),
        ((0, 50), (49, 90)),
    ];
    for (idx, &(sa, sb)) in spans.iter().enumerate() {
        for z in 0..5u8 {
            cases_executed += 1;
            if check_weapon_attachments_cascade_detach_and_rail_clearance(sa, sb, z + idx as u8)
                .is_err()
            {
                invariants_held = false;
            }
        }
    }
    VerificationReceipt {
        suite_name: "wave9_weapon_attachments_cascade_detach_and_rail_clearance".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 75 (Wave 9.7): Factory Brownout Ratio & SpatialGridInventory Conservation
// ============================================================================

/// Validates that [`FactoryNetwork`] power `satisfaction_ratio` stays in `[0.0, 1.0]` across
/// arbitrary generator/demand mixes and that [`SpatialGridInventory`] split, merge, and failed
/// transfers conserve exact total item quantity.
pub fn check_factory_brownout_and_spatial_grid_item_conservation(
    gen_mws: &[f64],
    draw_mws: &[f64],
    initial_qty: u32,
    split_counts: &[u32],
    dst_dims: (u16, u16),
) -> Result<(), String> {
    // 1. FactoryNetwork satisfaction_ratio bounds & brownout flag
    let mut factory = FactoryNetwork::new();
    for (idx, &raw_gen) in gen_mws.iter().enumerate() {
        let mut generator = MachineNode::generator(
            format!("gen_{idx}"),
            GeneratorKind::CoalGenerator,
            raw_gen.clamp(0.0, 500.0),
        );
        if idx % 2 == 1 {
            generator = generator.with_fuel("coal", 3.0);
            generator.input_buffer.insert("coal".into(), 2);
        }
        factory
            .add_machine(generator)
            .map_err(|e| format!("failed to add generator: {e}"))?;
    }
    for (idx, &raw_draw) in draw_mws.iter().enumerate() {
        let mut miner = MachineNode::miner(
            format!("miner_{idx}"),
            "iron_ore",
            1.0,
            raw_draw.clamp(0.0, 500.0),
            32,
        );
        if idx % 4 == 3 {
            miner.enabled = false;
        }
        factory
            .add_machine(miner)
            .map_err(|e| format!("failed to add miner: {e}"))?;
    }

    for tick_idx in 0..8 {
        let report = factory.tick();
        if !report.satisfaction_ratio.is_finite()
            || report.satisfaction_ratio < 0.0
            || report.satisfaction_ratio > 1.0
        {
            return Err(format!(
                "FactoryNetwork satisfaction_ratio {} out of [0, 1] at tick {tick_idx}",
                report.satisfaction_ratio
            ));
        }
        if !report.total_generation_mw.is_finite()
            || !report.total_demand_mw.is_finite()
            || report.total_generation_mw < 0.0
            || report.total_demand_mw < 0.0
        {
            return Err("FactoryNetwork emitted invalid generation/demand MW".into());
        }
        if report.total_demand_mw > 1e-9
            && report.total_generation_mw + 1e-9 < report.total_demand_mw
            && (!report.is_brownout || report.satisfaction_ratio >= 1.0)
        {
            return Err("FactoryNetwork failed to signal brownout under power deficit".into());
        }
    }

    // 2. SpatialGridInventory exact item conservation across split, merge, and failed transfer
    let mut src = SpatialGridInventory::new(8, 6);
    let mut dst = SpatialGridInventory::new(dst_dims.0.clamp(1, 5), dst_dims.1.clamp(1, 5));

    let spec = SpatialItemSpec::new("ammo_556", 2, 1)
        .with_max_stack(100)
        .with_rotatable(true);
    let qty = initial_qty.clamp(10, 100);
    let root_id = src
        .auto_place(&spec, qty)
        .map_err(|e| format!("failed to place initial stack: {e}"))?;

    // Pre-fill part of dst with blocking 1x1 tokens so transfers may succeed or fail with GridFull.
    let blocker = SpatialItemSpec::new("rock", 1, 1);
    let _ = dst.auto_place(&blocker, 1);

    let expected_total = qty;
    let check_conserved = |s: &SpatialGridInventory,
                           d: &SpatialGridInventory,
                           phase: &str|
     -> Result<(), String> {
        let got = s.total_quantity_of("ammo_556") + d.total_quantity_of("ammo_556");
        if got != expected_total {
            return Err(format!(
                "item conservation violated during {phase}: expected {expected_total}, got {got}"
            ));
        }
        Ok(())
    };

    let mut stack_ids = vec![root_id];
    for (idx, &raw_split) in split_counts.iter().enumerate() {
        let target_id = stack_ids[idx % stack_ids.len()];
        let split_amt = raw_split.clamp(1, 50);
        match src.split_stack(target_id, split_amt) {
            Ok(new_id) => stack_ids.push(new_id),
            Err(
                SpatialGridError::InvalidSplitCount { .. }
                | SpatialGridError::GridFull { .. }
                | SpatialGridError::ItemNotFound(_),
            ) => {}
            Err(e) => return Err(format!("unexpected split_stack error: {e}")),
        }
        check_conserved(&src, &dst, "split_stack")?;
    }

    // Attempt transfers into dst (some will fail cleanly with GridFull when dst is tight).
    let ids_snapshot: Vec<u64> = src.items().map(|it| it.instance_id).collect();
    for id in ids_snapshot {
        match src.transfer_to_container(&mut dst, id) {
            Ok(_) | Err(SpatialGridError::GridFull { .. }) => {}
            Err(e) => return Err(format!("unexpected transfer_to_container error: {e}")),
        }
        check_conserved(&src, &dst, "transfer_to_container")?;
    }

    // Attempt atomic transfer_all_to_container (rolls back cleanly if dst runs out of space).
    match src.transfer_all_to_container(&mut dst) {
        Ok(_) | Err(SpatialGridError::GridFull { .. }) => {}
        Err(e) => return Err(format!("unexpected transfer_all_to_container error: {e}")),
    }
    check_conserved(&src, &dst, "transfer_all_to_container")?;

    // Merge remaining stacks inside src & dst back together.
    let src_ammo: Vec<u64> = src
        .items()
        .filter(|it| it.item_id == "ammo_556")
        .map(|it| it.instance_id)
        .collect();
    if src_ammo.len() >= 2 {
        let primary = src_ammo[0];
        for &other in &src_ammo[1..] {
            match src.merge_stacks(other, primary) {
                Ok(_) | Err(SpatialGridError::MergeStackFull { .. }) => {}
                Err(e) => return Err(format!("unexpected src merge_stacks error: {e}")),
            }
            check_conserved(&src, &dst, "src merge_stacks")?;
        }
    }
    let dst_ammo: Vec<u64> = dst
        .items()
        .filter(|it| it.item_id == "ammo_556")
        .map(|it| it.instance_id)
        .collect();
    if dst_ammo.len() >= 2 {
        let primary = dst_ammo[0];
        for &other in &dst_ammo[1..] {
            match dst.merge_stacks(other, primary) {
                Ok(_) | Err(SpatialGridError::MergeStackFull { .. }) => {}
                Err(e) => return Err(format!("unexpected dst merge_stacks error: {e}")),
            }
            check_conserved(&src, &dst, "dst merge_stacks")?;
        }
    }

    Ok(())
}

pub fn verify_factory_brownout_and_spatial_grid_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let gens = vec![10.0 * (i % 5) as f64, 25.0];
        let draws = vec![15.0, 20.0 + (i % 6) as f64 * 10.0, 5.0];
        let splits = vec![3, 7, 11, 5, 2];
        let dst_dims = ((1 + (i % 3)) as u16, (1 + (i % 4)) as u16);
        if check_factory_brownout_and_spatial_grid_item_conservation(
            &gens,
            &draws,
            25 + (i as u32) * 3,
            &splits,
            dst_dims,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave9_factory_brownout_and_spatial_grid_item_conservation".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 9)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// Wave 9.1: FluidFlux RiverSplineEmitter + FluxObstacleMask non-negative depth & finite height.
        #[test]
        fn prop_fluidflux_river_and_obstacles_conserve_non_negative_depth(
            grid_dim in 6usize..=16,
            cell_size in 0.4f32..1.5,
            initial_depth in 0.0f32..1.5,
            channel_width in 1.0f32..8.0,
            flow_speed in -8.0f32..8.0,
            target_depth in 0.1f32..2.0,
            obs_cx in 0.15f32..0.85,
            obs_cz in 0.15f32..0.85,
            obs_radius in 0.3f32..2.5,
            obs_height in -1.0f32..4.0,
            obs_vx in -5.0f32..5.0,
            obs_vz in -5.0f32..5.0,
            full_wall in any::<bool>(),
            dt in 0.005f32..0.04,
        ) {
            let res = check_fluidflux_river_and_obstacles_conserve_non_negative_depth(
                grid_dim,
                cell_size,
                initial_depth,
                channel_width,
                flow_speed,
                target_depth,
                [obs_cx, obs_cz],
                obs_radius,
                obs_height,
                [obs_vx, obs_vz],
                full_wall,
                dt,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 9.2: Parkour GrapplePendulumSolver rope length bounds & SwimController oxygen clamping.
        #[test]
        fn prop_parkour_climb_grapple_swim_invariants(
            max_rope_length in 6.0f32..50.0,
            initial_dist_ratio in 0.25f32..0.95,
            grapple_inputs in prop::collection::vec(
                ([-5.0f32..5.0, -5.0f32..5.0, -5.0f32..5.0], -1.5f32..1.5),
                4..=24,
            ),
            max_oxygen in 3.0f32..60.0,
            swim_start_y in -12.0f32..2.0,
            swim_inputs in prop::collection::vec(
                (
                    -1.5f32..1.5,
                    -1.5f32..1.5,
                    -1.5f32..1.5,
                    -std::f32::consts::PI..std::f32::consts::PI,
                    -2.0f32..2.0,
                    any::<bool>(),
                ),
                4..=32,
            ),
            dt in 0.008f32..0.04,
        ) {
            let res = check_parkour_climb_grapple_swim_invariants(
                max_rope_length,
                initial_dist_ratio,
                &grapple_inputs,
                max_oxygen,
                swim_start_y,
                &swim_inputs,
                dt,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 9.3: AerialFlightController & TrackedTankDynamics finite velocities and orientations.
        #[test]
        fn prop_aerial_flight_and_tracked_tank_finite_dynamics(
            flight_inputs in prop::collection::vec(
                (
                    -2.0f32..2.0,
                    -2.0f32..2.0,
                    -2.0f32..2.0,
                    -2.0f32..2.0,
                    -2.0f32..2.0,
                    -2.0f32..2.0,
                    any::<bool>(),
                ),
                4..=24,
            ),
            wind in [-25.0f32..25.0, -10.0f32..10.0, -25.0f32..25.0],
            tank_inputs in prop::collection::vec(
                (
                    -2.0f32..2.0,
                    -2.0f32..2.0,
                    prop::option::of([-2.0f32..2.0, -2.0f32..2.0]),
                    [-5.0f32..5.0, -3.0f32..3.0, -5.0f32..5.0],
                    any::<bool>(),
                ),
                4..=24,
            ),
            dt in 0.004f32..0.04,
        ) {
            let res = check_aerial_flight_and_tracked_tank_finite_dynamics(
                &flight_inputs,
                wind,
                &tank_inputs,
                dt,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 9.4: PolyMesh plane slicer watertight manifold halves and volume conservation within 1e-2.
        #[test]
        fn prop_polymesh_plane_slicer_watertight_volume_conservation(
            cube_size in 0.5f32..5.0,
            ox in -0.25f32..0.25,
            oy in -0.25f32..0.25,
            oz in -0.25f32..0.25,
            azimuth in 0.0f32..std::f32::consts::TAU,
            normal_y in -0.98f32..0.98,
        ) {
            let res = check_polymesh_plane_slicer_watertight_volume_conservation(
                cube_size,
                [ox, oy, oz],
                azimuth,
                normal_y,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 9.5: Matrix bullet-time hero immunity dt >= world_dt and strictly monotonic grab tokens.
        #[test]
        fn prop_bullet_time_immunity_and_replicated_grab_tokens(
            bullet_time_scale in 0.01f32..0.9,
            hero_immunity in 0.0f32..1.0,
            bubble_scale in 0.01f32..0.9,
            raw_dts in prop::collection::vec(0.004f32..0.04, 4..=16),
            query_pos in [-15.0f32..15.0, -15.0f32..15.0, -15.0f32..15.0],
            grab_ops in prop::collection::vec((0usize..4, 0u64..3, any::<bool>()), 4..=24),
        ) {
            let res = check_bullet_time_immunity_and_replicated_grab_tokens(
                bullet_time_scale,
                hero_immunity,
                bubble_scale,
                &raw_dts,
                query_pos,
                &grab_ops,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 9.6: Weapon attachments Handguard cascade detach and overlapping mm rail collision errors.
        #[test]
        fn prop_weapon_attachments_cascade_detach_and_rail_clearance(
            a_start in 0i32..250,
            a_len in 1i32..120,
            b_start in 0i32..250,
            b_len in 1i32..120,
            zone_idx in 0u8..5,
        ) {
            let res = check_weapon_attachments_cascade_detach_and_rail_clearance(
                (a_start, a_start + a_len),
                (b_start, b_start + b_len),
                zone_idx,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 9.7: Factory brownout satisfaction_ratio in [0, 1] and SpatialGridInventory conservation.
        #[test]
        fn prop_factory_brownout_and_spatial_grid_item_conservation(
            gen_mws in prop::collection::vec(0.0f64..150.0, 0..=4),
            draw_mws in prop::collection::vec(0.0f64..150.0, 0..=5),
            initial_qty in 10u32..=100,
            split_counts in prop::collection::vec(1u32..=40, 1..=10),
            dst_cols in 1u16..=4,
            dst_rows in 1u16..=4,
        ) {
            let res = check_factory_brownout_and_spatial_grid_item_conservation(
                &gen_mws,
                &draw_mws,
                initial_qty,
                &split_counts,
                (dst_cols, dst_rows),
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
