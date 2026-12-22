// SPDX-License-Identifier: GPL-3.0-only
//! §5.4 contact suite. This exercises the CPU XPBD predictor and the opt-in
//! IPC filter on Bank 4's cape anchors and leg motion. It does not claim that
//! keeper() in geometry.wgsl runs IPC or that its procedural hem stays clear.
//!
//! Run with `cargo test --offline --locked --release -p foreplay-verifier
//! --test temple_clearance -- --nocapture`.
//!
//! Each leg is a separate 1,000-step run at 120 Hz. The 70 faces interpolate
//! linearly from the accepted state to the next. The two capsule endpoints
//! follow the rendered stride at full drive, with linear interpolation within
//! each tick. Each face must have a strictly positive separating-plane bound
//! across the full tick after subtracting the 136 mm capsule radius and 15 mm
//! cloth thickness. The independent distance oracle samples five times per
//! accepted tick. Its free prediction checks at start, midpoint and end detect
//! real contact pressure, not a count of all mathematically possible impacts.
//!
//! A successful result covers one frictionless limb at a time in the local
//! hero frame. The conservative filter can reject safe nonlinear motion or
//! conflicting constraints. A rejected step fails this stress test. Bending,
//! self-collision, energy conservation and general IPC convergence are not
//! certified. Only the split barrier subproblem is checked for stationarity.
//! Allocation tracking covers the pre-sized filter, excluding the XPBD
//! predictor and verification code.
use bevy_math::{DVec3, Vec3};
use foreplay_physics::{
    CapeGridConfig, XpbdClothMesh, XpbdClothParticle,
    ipc::{IpcBarrier, IpcError, IpcWorkspace, LimbSweep},
};
use foreplay_render::{temple_dispatch::TEMPLE_SEED, temple_gpu::pack_banks};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

const DT: f32 = 1. / 120.;
const BARRIER: IpcBarrier = IpcBarrier {
    activation: 0.008,
    stiffness: 128.,
};

thread_local! {static ALLOCS: Cell<Option<usize>> = const { Cell::new(None) };}
struct Counter;
// SAFETY: Forward all operations to the same allocator with original
// arguments. This thread-local Cell has a const, nonallocating initializer.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|n| n.set(n.get().map(|k| k.saturating_add(1))));
        // SAFETY: The caller supplies the allocator contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: All blocks originate at System with this layout.
        unsafe { System.dealloc(p, layout) }
    }
}
#[global_allocator]
static COUNTER: Counter = Counter;

// Independent finite-feature distance oracle. Evaluate closest Euclidean
// points, not the solver's projected supporting-plane clearances.
fn point_edge(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let d = b - a;
    let t = if d.length_squared() > 0. {
        ((p - a).dot(d) / d.length_squared()).clamp(0., 1.)
    } else {
        0.
    };
    p.distance(a + t * d)
}

fn distance(tri: [DVec3; 3], [a, b]: [DVec3; 2]) -> f64 {
    let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
    let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
    let mut best = f64::INFINITY;
    let axis = b - a;
    if n.length_squared() > 0. {
        let inside = |p: DVec3| {
            edges
                .iter()
                .all(|&(u, v)| n.dot((v - u).cross(p - u)) >= 0.)
        };
        let side = |p: DVec3| n.dot(p - tri[0]);
        if side(a) * side(b) < 0. && inside(a - axis * (side(a) / n.dot(axis))) {
            return 0.;
        }
        for p in [a, b] {
            if inside(p) {
                best = best.min(side(p).abs() / n.length());
            }
        }
    }
    for (u, v) in edges {
        best = best
            .min(point_edge(a, u, v))
            .min(point_edge(b, u, v))
            .min(point_edge(u, a, b));
        let e = v - u;
        let cross = axis.cross(e);
        let denom = cross.length_squared();
        if denom > 0. {
            let t = (u - a).cross(e).dot(cross) / denom;
            let s = (u - a).cross(axis).dot(cross) / denom;
            if (0.0..=1.).contains(&t) && (0.0..=1.).contains(&s) {
                best = best.min((a + axis * t).distance(u + e * s));
            }
        }
    }
    best
}

fn gaps(
    mesh: &XpbdClothMesh,
    proposal: &[XpbdClothParticle],
    limb: LimbSweep,
    steps: usize,
) -> f64 {
    let mut min = f64::INFINITY;
    for k in 0..=steps {
        let t = k as f64 / steps as f64;
        let lerp = |a: Vec3, b: Vec3| a.as_dvec3().lerp(b.as_dvec3(), t);
        let axis = [0, 1].map(|i| lerp(limb.start[i], limb.end[i]));
        for tri in &mesh.triangles {
            let corners = tri.map(|i| lerp(mesh.particles[i].position, proposal[i].position));
            min = min.min(distance(corners, axis));
        }
    }
    min - f64::from(limb.radius) - f64::from(mesh.collision_thickness)
}

fn joints() -> [Vec3; 60] {
    let banks = pack_banks(TEMPLE_SEED);
    std::array::from_fn(|i| {
        let k = 5632 + 3 * i;
        let signed = |word: u32| (word as i16) as f32 / 16384.;
        Vec3::new(
            signed(banks[k + 1] >> 16),
            signed(banks[k + 2]),
            signed(banks[k + 2] >> 16),
        )
    })
}

fn cape(joints: &[Vec3; 60]) -> XpbdClothMesh {
    let mut mesh = XpbdClothMesh::new_cape_grid(
        Vec3::ZERO,
        CapeGridConfig {
            cols: 8,
            rows: 6,
            particle_mass_kg: 0.02,
            ..Default::default()
        },
    );
    // The tapered garment is planar apart from Q14 rounding. Refit the
    // grid's metric and tethers after installing the authored bind pose.
    for (i, p) in mesh.particles.iter_mut().enumerate() {
        *p = XpbdClothParticle::new(joints[12 + i], 0.02, i < 8);
    }
    for edge in &mut mesh.distance_constraints {
        edge.rest_length = mesh.particles[edge.a]
            .position
            .distance(mesh.particles[edge.b].position);
    }
    mesh.rebuild_geodesic_lra_tethers(1.02);
    mesh
}

// Matches keeper's full-drive leg centers (hip to shin), in the bobbing
// hero frame. The limb is a capsule proxy using the rendered z half-depth.
fn leg(joints: &[Vec3; 60], side: usize, t: f32) -> [Vec3; 2] {
    let sign = [-1., 1.][side];
    let (s, c) = (8.4 * t).sin_cos();
    [6 + side, 8 + side].map(|i| {
        let amount = ((i - 6) / 2 + 1) as f32 / 3.;
        joints[i] + Vec3::new(0., (c * sign).max(0.) * 0.11, 0.31 * sign * s * amount)
    })
}

#[test]
fn bank_four_wind_and_stride() {
    let joints = joints();
    for side in 0..2 {
        let mut mesh = cape(&joints);
        let mut workspace = IpcWorkspace::new(&mesh);
        let mut proposal = mesh.clone();
        let mut before = mesh.clone();
        let mut min = f64::INFINITY;
        let mut certified = f64::INFINITY;
        let mut unsafe_proposals = 0;
        let mut inside_limb = 0;
        let mut solves = 0;
        let mut clipped = 0;
        for tick in 0..1000 {
            let t = tick as f32 * DT;
            let limb = LimbSweep {
                start: leg(&joints, side, t),
                end: leg(&joints, side, (tick + 1) as f32 * DT),
                radius: 0.136,
            };
            before.particles.copy_from_slice(&mesh.particles);
            proposal.particles.copy_from_slice(&mesh.particles);
            // Gusts and abrupt reversals load the leading leg. The XPBD
            // solver alone is deliberately run without discrete colliders.
            if tick % 100 == 0 {
                for p in &mut proposal.particles[8..] {
                    p.velocity.z -= 3.5;
                }
            }
            proposal.step(
                DT,
                1,
                Vec3::NEG_Y * 9.81,
                Vec3::new(1.7 * (t * 7.).cos(), 0., -8.),
            );
            let free = gaps(&mesh, &proposal.particles, limb, 2);
            if free < 0. {
                unsafe_proposals += 1;
            }
            if free < -f64::from(mesh.collision_thickness) {
                inside_limb += 1;
            }
            ALLOCS.set(Some(0));
            let result = workspace.advance(&mut mesh, &proposal.particles, limb, BARRIER, DT);
            let allocated = ALLOCS.replace(None);
            assert_eq!(allocated, Some(0));
            let r = result.unwrap_or_else(|e| panic!("side {side} tick {tick}: {e:?}"));
            solves += r.barrier_solves;
            clipped += r.clipped_steps;
            let measured = gaps(&before, &mesh.particles, limb, 4);
            assert!(
                r.swept_clearance > 0. && measured + 1e-11 >= r.swept_clearance,
                "leg {side} tick {tick}: sampled gap {measured:e} m, bound {:e} m",
                r.swept_clearance
            );
            certified = certified.min(r.swept_clearance);
            min = min.min(measured);
        }
        eprintln!(
            "leg {side}: unsafe proposals {unsafe_proposals} ({inside_limb} inside bare limb), solves {solves}, clipped {clipped}, minimum measured {min:e} m, certified {certified:e} m"
        );
        assert!(inside_limb > 0 && solves > 0 && clipped > 0);
    }
}

// A single free face allows a closed-form symmetry check. None of its
// three corners passes near the capsule. A vertex-only test would miss it.
fn free_face(z: f32) -> XpbdClothMesh {
    let particles = [
        Vec3::new(-1., -1., z),
        Vec3::new(1., -1., z),
        Vec3::new(0., 1., z),
    ]
    .map(|x| XpbdClothParticle::new(x, 0.02, false));
    XpbdClothMesh {
        particles: particles.to_vec(),
        triangles: vec![[0, 1, 2]],
        collision_thickness: 0.015,
        ..Default::default()
    }
}
fn still_limb() -> LimbSweep {
    let endpoints = [Vec3::new(0., -0.16, 0.), Vec3::new(0., 0.16, 0.)];
    LimbSweep {
        start: endpoints,
        end: endpoints,
        radius: 0.125,
    }
}

#[test]
fn through_face_tunneling_with_clear_endpoints() {
    for sign in [-1., 1.] {
        for distance in [0.18, 1.0, 10.] {
            let limb = still_limb();
            let mut mesh = free_face(sign * distance);
            let before = mesh.clone();
            let mut free = mesh.clone();
            free.aero.air_density = 0.;
            free.aero.damping = 0.;
            free.colliders
                .push(foreplay_physics::ClothBodyCollider::Capsule {
                    a: limb.start[0],
                    b: limb.start[1],
                    radius: limb.radius,
                    friction: 0.25,
                });
            for p in &mut free.particles {
                p.velocity.z = -2. * sign * distance / DT;
            }
            free.step(DT, 1, Vec3::ZERO, Vec3::ZERO);
            assert!(gaps(&mesh, &free.particles, limb, 1) > 0.);
            assert!(gaps(&mesh, &free.particles, limb, 2) < -0.13);
            let mut solver = IpcWorkspace::new(&mesh);
            let result = solver
                .advance(&mut mesh, &free.particles, limb, BARRIER, DT)
                .unwrap();
            assert_eq!(result.clipped_steps, 3);
            assert!(result.swept_clearance > 0.);
            assert!(gaps(&before, &mesh.particles, limb, 128) > 0.);
            assert!(mesh.particles.iter().all(|p| p.position.z * sign > 0.14));
        }
    }
}

#[test]
fn converges_to_the_barrier_minimum() {
    let limb = still_limb();
    let mut previous = 0.;
    for stiffness in [1., 16., 128., 1024.] {
        let mut mesh = free_face(0.155);
        let proposal = free_face(0.142);
        let mut solver = IpcWorkspace::new(&mesh);
        let settings = IpcBarrier {
            stiffness,
            ..BARRIER
        };
        let r = solver
            .advance(&mut mesh, &proposal.particles, limb, settings, DT)
            .unwrap();
        assert_eq!(r.clipped_steps, 0);
        assert_eq!(r.barrier_solves, 3);
        // Differentiate the *energy* numerically instead of reusing the
        // engine's analytic gradient. The normal bound is inactive here.
        let p = mesh.particles[0];
        let surface = f64::from(limb.radius) + f64::from(mesh.collision_thickness);
        let target = f64::from(proposal.particles[0].position.z) - surface;
        let d = f64::from(p.position.z) - surface;
        let h = f64::from(settings.activation);
        let w = f64::from(p.inv_mass) * f64::from(stiffness) * f64::from(DT).powi(2);
        let energy = |s: f64| 0.5 * (s - target).powi(2) - w * (s - h).powi(2) * (s / h).ln();
        let e = 1e-7;
        assert!(((energy(d + e) - energy(d - e)) / (2. * e)).abs() < 2e-7);
        assert!(energy(d) < energy(target) && d > target && d < h && d > previous);
        previous = d;
    }
}

#[test]
fn reject_unfeasible_or_invalid_steps_without_partial_state() {
    let limb = still_limb();
    let mut mesh = free_face(0.22);
    let mut workspace = IpcWorkspace::new(&mesh);
    let mut proposal = free_face(-0.25);
    // Even after an earlier corner was corrected, a trapped pin forces
    // rejection of the entire step, including velocity and history.
    mesh.particles[2].inv_mass = 0.;
    proposal.particles[2] = mesh.particles[2];
    let snapshot = mesh.particles.clone();
    let sweeping = LimbSweep {
        end: limb.end.map(|p| p + Vec3::Z * 0.4),
        ..limb
    };
    assert_eq!(
        workspace.advance(&mut mesh, &proposal.particles, sweeping, BARRIER, DT),
        Err(IpcError::BlockedPin)
    );
    assert_eq!(mesh.particles, snapshot);
    proposal.particles[2].position.z = f32::NAN;
    assert_eq!(
        workspace.advance(&mut mesh, &proposal.particles, limb, BARRIER, DT),
        Err(IpcError::InvalidInput)
    );
    assert_eq!(mesh.particles, snapshot);
    let mut overlapping = free_face(0.01);
    let original = overlapping.particles.clone();
    assert_eq!(
        workspace.advance(&mut overlapping, &original, limb, BARRIER, DT),
        Err(IpcError::NoInitialSeparation)
    );
    assert_eq!(overlapping.particles, original);
    let mut far = free_face(1.);
    let old = far.particles.clone();
    let large = free_face(8.);
    assert_eq!(
        workspace.advance(&mut far, &large.particles, limb, BARRIER, f32::from_bits(1)),
        Err(IpcError::UncertifiedStep)
    );
    assert_eq!(far.particles, old);
    // A retry on the same workspace cannot retain failed predictions.
    workspace
        .advance(&mut far, &old, limb, BARRIER, DT)
        .unwrap();
    assert_eq!(far.particles, old);
}
