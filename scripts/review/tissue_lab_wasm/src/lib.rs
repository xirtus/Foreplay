// SPDX-License-Identifier: MPL-2.0
//! WebAssembly bridge for the Persona tissue jiggle lab.
//!
//! The browser lab drives two production Persona kernels directly:
//!
//! * the regional spring solver (`secondary_motion/solver.rs`), and
//! * the tetrahedral close-up tissue solver, including its implicit
//!   Neo-Hookean material (`secondary_motion/tetrahedral.rs`, `elastic.rs`).
//!
//! The bridge only copies buffers across the WebAssembly boundary. It does not
//! change either kernel. Every number the lab displays therefore comes from
//! the same code the native Player runs.
//!
//! ABI notes:
//! * All pointers are WebAssembly linear-memory offsets returned by
//!   `lab_reserve` (input) or the `*_ptr` getters (output). They stay valid
//!   until the next call that grows the buffer.
//! * Status codes: `0` initialized, `1` advanced, `2` inversion rollback,
//!   `3` displacement rollback, negative values are errors; read the error
//!   text with `lab_error_ptr` / `lab_error_len`.

use bevy_math::Vec3;
use std::cell::RefCell;

#[allow(dead_code)]
#[path = "../../../../crates/foreplay-persona/src/secondary_motion/solver.rs"]
mod spring;
#[allow(dead_code)]
#[path = "../../../../crates/foreplay-persona/src/secondary_motion/tetrahedral.rs"]
mod tetrahedral;

use tetrahedral::{
    TetrahedralElasticMaterial, TetrahedralTissueConfig, TetrahedralTissueState,
    TetrahedralTissueStep,
};

// --------------------------------------------------------------- shared ----

thread_local! {
    static ARENA: RefCell<Vec<u8>> = RefCell::new(Vec::new());
    static LAST_ERROR: RefCell<Vec<u8>> = RefCell::new(Vec::new());
}

/// Resize the shared input arena and return its WebAssembly offset.
#[unsafe(no_mangle)]
pub extern "C" fn lab_reserve(bytes: usize) -> *mut u8 {
    ARENA.with_borrow_mut(|arena| {
        arena.resize(bytes, 0);
        arena.as_mut_ptr()
    })
}

fn set_error(message: impl AsRef<str>) {
    LAST_ERROR.with_borrow_mut(|error| {
        error.clear();
        error.extend_from_slice(message.as_ref().as_bytes());
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn lab_error_ptr() -> *const u8 {
    LAST_ERROR.with_borrow(|error| error.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn lab_error_len() -> usize {
    LAST_ERROR.with_borrow(|error| error.len())
}

// --------------------------------------------------------------- spring ----

const REGIONS: usize = 4;

#[derive(Default)]
struct SpringLab {
    states: [spring::SecondaryMotionState; REGIONS],
    offsets: [Vec3; REGIONS],
}

thread_local! {
    static SPRINGS: RefCell<SpringLab> = RefCell::new(SpringLab::default());
}

#[unsafe(no_mangle)]
pub extern "C" fn spring_reset() {
    SPRINGS.with_borrow_mut(|lab| *lab = SpringLab::default());
}

/// Advance one region by one fixed tick. Returns `0`, or `-1` for a bad region.
///
/// The parameters are exactly the production `SecondaryMotionState::step`
/// arguments: anchor position, tick duration, per-axis frequencies and damping
/// ratios, and the radial displacement limit.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn spring_step(
    region: u32,
    x: f32,
    y: f32,
    z: f32,
    dt: f32,
    fx: f32,
    fy: f32,
    fz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    max_offset: f32,
) -> i32 {
    let index = region as usize;
    if index >= REGIONS {
        return -1;
    }
    SPRINGS.with_borrow_mut(|lab| {
        lab.offsets[index] = lab.states[index].step(
            Vec3::new(x, y, z),
            dt,
            [fx, fy, fz],
            [dx, dy, dz],
            max_offset,
        );
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn spring_offset(region: u32, axis: u32) -> f32 {
    let index = region as usize;
    if index >= REGIONS || axis >= 3 {
        return 0.0;
    }
    SPRINGS.with_borrow(|lab| lab.offsets[index].to_array()[axis as usize])
}

/// Sag-calibrated natural frequency from the production solver helper:
/// sqrt(g / sag) / 2π clamped to 0.1..=30 Hz. `0` means invalid / no sag.
#[unsafe(no_mangle)]
pub extern "C" fn sag_frequency_hz(sag_m: f32) -> f32 {
    spring::sag_frequency_hz(sag_m).unwrap_or(0.0)
}

// ----------------------------------------------------------- tetrahedral ----


struct TetLab {
    rest: Vec<Vec3>,
    tetrahedra: Vec<[usize; 4]>,
    pins: Vec<usize>,
    targets: Vec<Vec3>,
    state: Option<TetrahedralTissueState>,
    rest_volume: f64,
    /// Local-frame contact planes set through `tet_set_planes`. Each plane
    /// keeps dynamic tissue on its negative side (`dot(p - point, normal) <= 0`).
    planes: Vec<ContactPlane>,
    /// Extra sphere pads set through `tet_set_spheres` (grip pads, etc.).
    spheres: Vec<(Vec3, f32)>,
}

/// One local-frame half-space contact: a point on the plane and its outward
/// unit normal in the cage frame used by `tet_step` / `tet_step_targets`.
#[derive(Clone, Copy)]
struct ContactPlane {
    point: Vec3,
    normal: Vec3,
}

const MAX_CONTACT_PLANES: usize = 16;

thread_local! {
    static TET: RefCell<Option<TetLab>> = RefCell::new(None);
    static POSITIONS_OUT: RefCell<Vec<f32>> = RefCell::new(Vec::new());
    static METRICS_OUT: RefCell<[f32; 8]> = RefCell::new([0.0; 8]);
}

fn signed_tet_volume([a, b, c, d]: [Vec3; 4]) -> f64 {
    (b - a)
        .as_dvec3()
        .dot((c - a).as_dvec3().cross((d - a).as_dvec3()))
        / 6.0
}

/// Copy a rest cage, its positively oriented tetrahedra and its hard pins from
/// the shared input arena. The input points at three `f32`s per point and the
/// tetrahedra at four `u32` indices each. Returns `0` or a negative error.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn tet_load(
    point_count: u32,
    tetrahedron_count: u32,
    pin_count: u32,
    points: *const f32,
    tetrahedra: *const u32,
    pins: *const u32,
) -> i32 {
    let (point_count, tetrahedron_count, pin_count) =
        (point_count as usize, tetrahedron_count as usize, pin_count as usize);
    if point_count == 0
        || point_count > 2_048
        || tetrahedron_count == 0
        || tetrahedron_count > 4_096
        || pin_count == 0
        || pin_count >= point_count
    {
        set_error("tet_load: point, tetrahedron or pin count is out of range");
        return -1;
    }
    // SAFETY: the caller hands us pointers into the arena it just filled.
    let (point_slice, tet_slice, pin_slice) = unsafe {
        (
            std::slice::from_raw_parts(points, point_count * 3),
            std::slice::from_raw_parts(tetrahedra, tetrahedron_count * 4),
            std::slice::from_raw_parts(pins, pin_count),
        )
    };
    let rest: Vec<Vec3> = point_slice
        .chunks_exact(3)
        .map(|p| Vec3::new(p[0], p[1], p[2]))
        .collect();
    if rest.iter().any(|point| !point.is_finite()) {
        set_error("tet_load: non-finite rest point");
        return -2;
    }
    let tetrahedra: Vec<[usize; 4]> = tet_slice
        .chunks_exact(4)
        .map(|tet| {
            [
                tet[0] as usize,
                tet[1] as usize,
                tet[2] as usize,
                tet[3] as usize,
            ]
        })
        .collect();
    if tetrahedra.iter().flatten().any(|&index| index >= point_count) {
        set_error("tet_load: tetrahedron index out of range");
        return -3;
    }
    let pins: Vec<usize> = pin_slice.iter().map(|&pin| pin as usize).collect();
    if pins.iter().any(|&pin| pin >= point_count) {
        set_error("tet_load: pin index out of range");
        return -4;
    }
    let rest_volume: f64 = tetrahedra
        .iter()
        .map(|tet| signed_tet_volume(tet.map(|index| rest[index])))
        .sum();
    if !(rest_volume.is_finite() && rest_volume > 0.0) {
        set_error("tet_load: rest cage has no positive volume");
        return -5;
    }
    let targets = rest.clone();
    TET.with_borrow_mut(|lab| {
        *lab = Some(TetLab {
            rest,
            tetrahedra,
            pins,
            targets,
            state: None,
            rest_volume,
            planes: Vec::new(),
            spheres: Vec::new(),
        });
    });
    0
}

/// Build the production tetrahedral tissue state for the loaded cage.
///
/// `elastic` selects the implicit Neo-Hookean material (`1`) instead of the
/// legacy XPBD edge/volume constraints (`0`). Returns `0` or a negative error.
#[allow(clippy::too_many_arguments)]
fn tet_create_impl(
    substeps: u32,
    iterations: u32,
    shear_pa: f32,
    bulk_pa: f32,
    damping_per_second: f32,
    density_kg_m3: f32,
    max_displacement_m: f32,
    elastic: u32,
    edge_compliance: f32,
    volume_compliance: f32,
    contact_local_volume_compliance: f32,
    volume_pressure_pa: f32,
    viscoelastic_equilibrium_fraction: f32,
    viscoelastic_relaxation_s: f32,
) -> i32 {
    if !(1..=8).contains(&substeps) || !(1..=24).contains(&iterations) {
        set_error("tet_create: substeps must be 1..=8 and iterations 1..=24");
        return -1;
    }
    let elastic_material = (elastic != 0).then_some(TetrahedralElasticMaterial {
        shear_pa,
        bulk_pa,
        volume_pressure_pa,
        viscoelastic_relaxation_s,
        viscoelastic_equilibrium_fraction,
    });
    let config = TetrahedralTissueConfig {
        density_kg_m3,
        edge_compliance,
        volume_compliance,
        contact_local_volume_compliance,
        damping_per_second,
        max_displacement_m,
        substeps: substeps as u8,
        iterations: iterations as u8,
        elastic_material,
    };
    if let Err(message) = config.validate() {
        set_error(message);
        return -2;
    }
    TET.with_borrow_mut(|lab| {
        let Some(lab) = lab.as_mut() else {
            set_error("tet_create: call tet_load first");
            return -3;
        };
        match TetrahedralTissueState::new(
            &lab.rest,
            &lab.tetrahedra,
            &lab.pins,
            config,
        ) {
            Ok(state) => {
                lab.state = Some(state);
                0
            }
            Err(message) => {
                set_error(message);
                -4
            }
        }
    })
}

/// Build the production tetrahedral tissue state for the loaded cage.
///
/// The original ABI: `volume_pressure_pa` is zero, so the canonical block
/// benchmark drives exactly the material it always drove.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn tet_create(
    substeps: u32,
    iterations: u32,
    shear_pa: f32,
    bulk_pa: f32,
    damping_per_second: f32,
    density_kg_m3: f32,
    max_displacement_m: f32,
    elastic: u32,
    edge_compliance: f32,
    volume_compliance: f32,
    contact_local_volume_compliance: f32,
) -> i32 {
    tet_create_impl(
        substeps,
        iterations,
        shear_pa,
        bulk_pa,
        damping_per_second,
        density_kg_m3,
        max_displacement_m,
        elastic,
        edge_compliance,
        volume_compliance,
        contact_local_volume_compliance,
        0.0,
        0.35,
        0.0,
    )
}

/// Same as [`tet_create`] plus an opt-in whole-cage internal pressure in
/// pascals and an opt-in generalized Maxwell branch (`relaxation_s = 0`
/// disables it). Zero pressure and no relaxation reproduce the default
/// material exactly; both terms only exist on the implicit path.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn tet_create_ex(
    substeps: u32,
    iterations: u32,
    shear_pa: f32,
    bulk_pa: f32,
    damping_per_second: f32,
    density_kg_m3: f32,
    max_displacement_m: f32,
    elastic: u32,
    edge_compliance: f32,
    volume_compliance: f32,
    contact_local_volume_compliance: f32,
    volume_pressure_pa: f32,
    viscoelastic_equilibrium_fraction: f32,
    viscoelastic_relaxation_s: f32,
) -> i32 {
    tet_create_impl(
        substeps,
        iterations,
        shear_pa,
        bulk_pa,
        damping_per_second,
        density_kg_m3,
        max_displacement_m,
        elastic,
        edge_compliance,
        volume_compliance,
        contact_local_volume_compliance,
        volume_pressure_pa,
        viscoelastic_equilibrium_fraction,
        viscoelastic_relaxation_s,
    )
}

/// Shared per-point projection for the lab's plate and pinch-sphere colliders.
/// `planes` are the local-frame half-space contacts set by `tet_set_planes`;
/// the block path never sets any, so its contact math is unchanged.
fn project_contact(
    mut point: Vec3,
    plate_x: f32,
    plate_previous_x: f32,
    fraction: f32,
    plate_active: u32,
    sphere: Vec3,
    sphere_radius: f32,
    sphere_active: u32,
    spheres: &[(Vec3, f32)],
    planes: &[ContactPlane],
) -> Vec3 {
    const CONTACT_SLOP_M: f32 = 1.0e-6;
    if plate_active != 0 {
        let x = plate_previous_x + (plate_x - plate_previous_x) * fraction;
        if point.x > x {
            point.x = x - CONTACT_SLOP_M;
        }
    }
    if sphere_active != 0 && sphere_radius > 0.0 {
        let offset = point - sphere;
        let distance_sq = offset.length_squared();
        if distance_sq < sphere_radius * sphere_radius {
            let distance = distance_sq.sqrt();
            point = if distance > 1.0e-9 {
                sphere + offset * (sphere_radius / distance)
            } else {
                sphere + Vec3::new(sphere_radius, 0.0, 0.0)
            };
        }
    }
    for &(center, radius) in spheres {
        if radius <= 0.0 {
            continue;
        }
        let offset = point - center;
        let distance_sq = offset.length_squared();
        if distance_sq < radius * radius {
            let distance = distance_sq.sqrt();
            point = if distance > 1.0e-9 {
                center + offset * (radius / distance)
            } else {
                center + Vec3::new(radius, 0.0, 0.0)
            };
        }
    }
    for plane in planes {
        let signed = (point - plane.point).dot(plane.normal);
        if signed > 0.0 {
            point -= plane.normal * (signed + CONTACT_SLOP_M);
        }
    }
    point
}

/// Set extra sphere contact pads (a two-sided grip, finger clusters, ...) used
/// by every subsequent `tet_step` / `tet_step_targets` until the next
/// `tet_set_spheres` or `tet_load`.
///
/// `spheres` points at `count` records of four `f32` values: centre (x, y, z)
/// and radius. `count == 0` clears the list. Radii must be finite and
/// non-negative (zero radius is ignored). These are the same kind of sphere
/// projection as the single lab pinch sphere, just more than one.
///
/// Returns `0`, or a negative error.
#[unsafe(no_mangle)]
pub extern "C" fn tet_set_spheres(spheres: *const f32, count: u32) -> i32 {
    let count = count as usize;
    if count > MAX_CONTACT_PLANES {
        set_error("tet_set_spheres: too many spheres");
        return -1;
    }
    TET.with_borrow_mut(|lab| {
        let Some(lab) = lab.as_mut() else {
            set_error("tet_set_spheres: call tet_load first");
            return -2;
        };
        if count == 0 {
            lab.spheres.clear();
            return 0;
        }
        if spheres.is_null() {
            set_error("tet_set_spheres: null sphere pointer");
            return -3;
        }
        // SAFETY: the caller hands us `count * 4` f32 values in the arena.
        let slice = unsafe { std::slice::from_raw_parts(spheres, count * 4) };
        if slice.iter().any(|value| !value.is_finite()) {
            set_error("tet_set_spheres: non-finite sphere");
            return -4;
        }
        let mut parsed = Vec::with_capacity(count);
        for record in slice.chunks_exact(4) {
            let radius = record[3];
            if radius < 0.0 {
                set_error("tet_set_spheres: negative radius");
                return -5;
            }
            parsed.push((Vec3::new(record[0], record[1], record[2]), radius));
        }
        lab.spheres = parsed;
        0
    })
}

/// Set the local-frame contact planes used by every subsequent `tet_step` and
/// `tet_step_targets` call until the next `tet_set_planes` or `tet_load`.
///
/// `planes` points at `count` records of six `f32` values: the plane point
/// (x, y, z) followed by its outward normal (x, y, z). The normal is
/// normalized here; a zero normal is rejected. Dynamic tissue is kept on the
/// negative side of each plane, projected one micrometre inside — the same
/// slop as the block plate. Passing `count == 0` (with any pointer) clears all
/// planes. This is a geometry-only extension of the lab's contact projection:
/// block callers that never call it are bit-for-bit unchanged.
///
/// Returns `0`, or a negative error.
#[unsafe(no_mangle)]
pub extern "C" fn tet_set_planes(planes: *const f32, count: u32) -> i32 {
    let count = count as usize;
    if count > MAX_CONTACT_PLANES {
        set_error("tet_set_planes: too many planes");
        return -1;
    }
    TET.with_borrow_mut(|lab| {
        let Some(lab) = lab.as_mut() else {
            set_error("tet_set_planes: call tet_load first");
            return -2;
        };
        if count == 0 {
            lab.planes.clear();
            return 0;
        }
        if planes.is_null() {
            set_error("tet_set_planes: null plane pointer");
            return -3;
        }
        // SAFETY: the caller hands us `count * 6` f32 values in the arena.
        let slice = unsafe { std::slice::from_raw_parts(planes, count * 6) };
        if slice.iter().any(|value| !value.is_finite()) {
            set_error("tet_set_planes: non-finite plane");
            return -4;
        }
        let mut parsed = Vec::with_capacity(count);
        for record in slice.chunks_exact(6) {
            let point = Vec3::new(record[0], record[1], record[2]);
            let raw_normal = Vec3::new(record[3], record[4], record[5]);
            let length = raw_normal.length();
            if !(length > 1.0e-9) {
                set_error("tet_set_planes: zero-length normal");
                return -5;
            }
            parsed.push(ContactPlane {
                point,
                normal: raw_normal / length,
            });
        }
        lab.planes = parsed;
        0
    })
}

fn step_result(result: Result<TetrahedralTissueStep, String>) -> i32 {
    match result {
        Ok(TetrahedralTissueStep::Initialized) => 0,
        Ok(TetrahedralTissueStep::Advanced) => 1,
        Ok(TetrahedralTissueStep::InversionRollback) => 2,
        Ok(TetrahedralTissueStep::DisplacementRollback) => 3,
        Err(message) => {
            set_error(message);
            -3
        }
    }
}

/// Advance the loaded tetrahedral cage by one fixed tick.
///
/// Every target is `rest + (0, anchor_y, anchor_z)` in the cage/identity frame.
/// With `plate_active != 0`, points are kept at `x <= plate_x` using the same
/// swept garment-plane projection as the matched native comparison: the plane
/// is interpolated between `plate_previous_x` and `plate_x` over the substeps,
/// and the projection lands one micrometre inside the plate.
///
/// With `sphere_active != 0`, points are kept outside the sphere at
/// `(sphere_x, sphere_y, sphere_z)` with `sphere_radius`. The lab uses this as
/// a pinch finger pressed into the tissue; it is a point projection against the
/// same kind of capsule/sphere contact the production `BodyCapsule` collider
/// represents (a capsule whose endpoints coincide).
///
/// Returns `0` initialized, `1` advanced, `2` inversion rollback,
/// `3` displacement rollback, or a negative error.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn tet_step(
    dt: f32,
    anchor_y: f32,
    anchor_z: f32,
    plate_x: f32,
    plate_previous_x: f32,
    plate_active: u32,
    sphere_x: f32,
    sphere_y: f32,
    sphere_z: f32,
    sphere_radius: f32,
    sphere_active: u32,
) -> i32 {
    let sphere = Vec3::new(sphere_x, sphere_y, sphere_z);
    let sphere_radius = sphere_radius.max(0.0);
    TET.with_borrow_mut(|lab| {
        let Some(lab) = lab.as_mut() else {
            set_error("tet_step: call tet_load and tet_create first");
            return -1;
        };
        let Some(state) = lab.state.as_mut() else {
            set_error("tet_step: call tet_create first");
            return -2;
        };
        for (target, &rest) in lab.targets.iter_mut().zip(&lab.rest) {
            *target = Vec3::new(rest.x, rest.y + anchor_y, rest.z + anchor_z);
        }
        let result = state.step_with_contact(&lab.targets, dt, |_, _, proposed, fraction| {
            project_contact(
                proposed,
                plate_x,
                plate_previous_x,
                fraction,
                plate_active,
                sphere,
                sphere_radius,
                sphere_active,
                &lab.spheres,
                &lab.planes,
            )
        });
        step_result(result)
    })
}

/// Advance the loaded tetrahedral cage with an explicit per-point target array
/// (`nx3` f32, interleaved x/y/z) instead of the global anchor translation.
///
/// The Tina body views use this for their localized bounce/sway drivers: the
/// body context stays still and only the free surface points of each breast or
/// glute cage receive an oscillating target offset. Contacts work exactly as in
/// `tet_step`.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn tet_step_targets(
    dt: f32,
    targets: *const f32,
    plate_x: f32,
    plate_previous_x: f32,
    plate_active: u32,
    sphere_x: f32,
    sphere_y: f32,
    sphere_z: f32,
    sphere_radius: f32,
    sphere_active: u32,
) -> i32 {
    let sphere = Vec3::new(sphere_x, sphere_y, sphere_z);
    let sphere_radius = sphere_radius.max(0.0);
    TET.with_borrow_mut(|lab| {
        let Some(lab) = lab.as_mut() else {
            set_error("tet_step_targets: call tet_load and tet_create first");
            return -1;
        };
        let Some(state) = lab.state.as_mut() else {
            set_error("tet_step_targets: call tet_create first");
            return -2;
        };
        if targets.is_null() {
            set_error("tet_step_targets: null target pointer");
            return -4;
        }
        let count = lab.rest.len();
        // SAFETY: the caller owns the arena that holds `count * 3` f32 values
        // for the duration of this call.
        let slice = unsafe { std::slice::from_raw_parts(targets, count * 3) };
        if slice.iter().any(|value| !value.is_finite()) {
            set_error("tet_step_targets: non-finite target");
            return -4;
        }
        for (index, target) in lab.targets.iter_mut().enumerate() {
            *target = Vec3::new(
                slice[index * 3],
                slice[index * 3 + 1],
                slice[index * 3 + 2],
            );
        }
        let result = state.step_with_contact(&lab.targets, dt, |_, _, proposed, fraction| {
            project_contact(
                proposed,
                plate_x,
                plate_previous_x,
                fraction,
                plate_active,
                sphere,
                sphere_radius,
                sphere_active,
                &lab.spheres,
                &lab.planes,
            )
        });
        step_result(result)
    })
}

/// Lab-only localized external impulse: add `(ax, ay, az) * weights[i]` metres
/// per second to each particle velocity before the next solver step.
///
/// This is the localized external excitation the Tina body views use to make
/// one breast or glute cage jiggle while the body context stays fixed. It is a
/// driver boundary: the production constitutive math, rest shape, targets and
/// contacts are untouched. The solver's own inertial prediction and damping
/// consume the velocity change. Pinned particles are ignored by the solver
/// (`inv_mass == 0`).
///
/// `weights` points at `point_count` `f32` values in `0..=1`. Returns `0`, or
/// a negative error.
#[unsafe(no_mangle)]
pub extern "C" fn tet_impulse(
    ax: f32,
    ay: f32,
    az: f32,
    weights: *const f32,
) -> i32 {
    if weights.is_null() {
        set_error("tet_impulse: null weights pointer");
        return -4;
    }
    TET.with_borrow_mut(|lab| {
        let Some(lab) = lab.as_mut() else {
            set_error("tet_impulse: call tet_load and tet_create first");
            return -1;
        };
        let Some(state) = lab.state.as_mut() else {
            set_error("tet_impulse: call tet_create first");
            return -2;
        };
        let count = lab.rest.len();
        // SAFETY: the caller owns `count` f32 values for the duration of this call.
        let weights = unsafe { std::slice::from_raw_parts(weights, count) };
        if weights
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            set_error("tet_impulse: weight out of range");
            return -4;
        }
        if !(ax.is_finite() && ay.is_finite() && az.is_finite()) {
            set_error("tet_impulse: non-finite impulse");
            return -4;
        }
        let increment: Vec<Vec3> = weights
            .iter()
            .map(|&weight| Vec3::new(ax * weight, ay * weight, az * weight))
            .collect();
        state.add_velocity_increment(&increment);
        0
    })
}

/// Copy the current cage positions into `POSITIONS_OUT` and return its offset.
/// The caller reads `point_count * 3` `f32` values, interleaved x, y, z.
#[unsafe(no_mangle)]
pub extern "C" fn tet_positions_ptr() -> *const f32 {
    POSITIONS_OUT.with_borrow_mut(|out| {
        out.clear();
        TET.with_borrow(|lab| {
            if let Some(lab) = lab.as_ref() {
                for point in lab
                    .state
                    .as_ref()
                    .map(TetrahedralTissueState::positions)
                    .unwrap_or(&lab.rest)
                {
                    out.extend_from_slice(&point.to_array());
                }
            }
        });
        out.as_ptr()
    })
}

/// Metrics recomputed from the live cage positions, as eight `f32` values:
///
/// 0. worst relative tetrahedron volume error against rest,
/// 1. minimum signed tetrahedron volume ratio,
/// 2. maximum distance from a position to its skinned target (metres),
/// 3. inversion rollback count,
/// 4. displacement rollback count,
/// 5. whole-cage volume ratio against rest volume,
/// 6. reserved (0),
/// 7. reserved (0).
#[unsafe(no_mangle)]
pub extern "C" fn tet_metrics_ptr() -> *const f32 {
    let mut values = [0.0_f32; 8];
    TET.with_borrow(|lab| {
        let Some(lab) = lab.as_ref() else {
            return;
        };
        let Some(state) = lab.state.as_ref() else {
            return;
        };
        let metrics = state.metrics();
        values[0] = metrics.max_relative_volume_error;
        values[1] = metrics.min_volume_ratio;
        values[2] = metrics.max_displacement_m;
        values[3] = metrics.inversion_rollbacks as f32;
        values[4] = metrics.displacement_rollbacks as f32;
        let mut total = 0.0_f64;
        for tet in &lab.tetrahedra {
            total += signed_tet_volume(tet.map(|index| state.positions()[index]));
        }
        values[5] = if lab.rest_volume > 0.0 {
            (total / lab.rest_volume) as f32
        } else {
            0.0
        };
    });
    METRICS_OUT.with_borrow_mut(|out| {
        *out = values;
        out.as_ptr()
    })
}
