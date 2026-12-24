// SPDX-License-Identifier: MPL-2.0
//! Frictionless IPC contact filter for one moving capsule and an XPBD garment.
//!
//! Uses the scalar log barrier and feasible step bound in M-072
//! (docs/ports/04_console_magic_and_symbolic_math_moonshots.md), following
//! Li et al., Incremental Potential Contact, SIGGRAPH 2020. This is a local
//! splitting method, not a coupled Newton solver. One conservative support
//! plane per triangle certifies the swept interval. No cloth self-contact,
//! inversion prevention, friction, or curved motion between samples.
//!
//! The caller supplies a separate proposal, e.g. the particles of a copy
//! advanced with XpbdClothMesh::step. The accepted state stays unchanged
//! on failure. Retry with a shorter step and a matching capsule interval.

use crate::{XpbdClothMesh, XpbdClothParticle};
use bevy_math::{DVec3, Vec3};

/// Endpoints are linearly interpolated independently. Coincident endpoints
/// give a sphere. The capsule radius excludes the mesh collision thickness.
#[derive(Clone, Copy, Debug)]
pub struct LimbSweep {
    pub start: [Vec3; 2],
    pub end: [Vec3; 2],
    pub radius: f32,
}

/// Barrier activation distance in metres and stiffness in N/m.
#[derive(Clone, Copy, Debug)]
pub struct IpcBarrier {
    pub activation: f32,
    pub stiffness: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpcError {
    InvalidInput,
    /// Initial contact or no strictly separating plane for a face.
    NoInitialSeparation,
    /// A kinematic pin would violate a supporting plane.
    BlockedPin,
    /// Rejected the rounded candidate, including overflow or conflicting contacts.
    UncertifiedStep,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactReport {
    /// Lower bound in metres after subtracting both radius and cloth thickness.
    pub swept_clearance: f64,
    /// Number of constrained face corners, including near contacts.
    pub barrier_solves: usize,
    /// Number whose unrestricted motion would reach the supporting plane.
    pub clipped_steps: usize,
}

// The local coordinate limit keeps the roundoff of f64 support calculations
// well below this guard. Always recheck after rounding destinations to f32.
const GUARD: f64 = 1e-7;
fn local(p: Vec3) -> bool {
    p.is_finite() && p.abs().max_element() <= 10_000.
}

#[derive(Clone, Copy, Default, Debug)]
struct Plane {
    normal: DVec3,
    start: f64,
    end: f64,
}

fn support(n: DVec3, [a, b]: [DVec3; 2], r: f64) -> f64 {
    n.dot(a).max(n.dot(b)) + r
}

// The shortest vector to a segment/triangle pair can join a vertex to
// an edge, two vertices, two edges, or an endpoint to a face interior.
// Candidate axes need no closest-feature tolerances: every candidate is
// scored by the *minimum* separation over all three corners and both ends.
fn separator(p: [DVec3; 3], limb: LimbSweep, radius: f64) -> Result<Plane, IpcError> {
    let ab = limb.start.map(|p| p.as_dvec3());
    let axis = ab[1] - ab[0];
    let mut best = GUARD;
    let mut plane = Plane::default();
    let mut consider = |v: DVec3| {
        if let Some(n) = v.try_normalize() {
            let start = support(n, ab, radius);
            let gap = n.dot(p[0]).min(n.dot(p[1])).min(n.dot(p[2])) - start;
            if gap > best {
                best = gap;
                plane.normal = n;
                plane.start = start;
            }
        }
    };
    let face = (p[1] - p[0]).cross(p[2] - p[0]);
    consider(face);
    consider(-face);
    for i in 0..3 {
        let edge = p[(i + 1) % 3] - p[i];
        let cross = edge.cross(axis);
        consider(cross);
        consider(-cross);
        let d = p[i] - ab[0];
        consider(axis.cross(d.cross(axis)));
        for end in ab {
            let d = p[i] - end;
            consider(d);
            consider(edge.cross(d.cross(edge)));
        }
    }
    if plane.normal == DVec3::ZERO {
        return Err(IpcError::NoInitialSeparation);
    }
    plane.end = support(plane.normal, limb.end.map(|p| p.as_dvec3()), radius);
    Ok(plane)
}

impl IpcBarrier {
    // Minimize (d-target)^2/2 + weight * b(d), with the M-072 potential
    // b(d)=-(d-h)^2 ln(d/h) below h, zero above. Its derivative is monotone.
    // The lower bound limits worldline closure to a fraction of the initial
    // gap near impact, even for a target completely through the capsule.
    fn proximal(self, initial: f64, target: f64, weight: f64) -> f64 {
        let h = f64::from(self.activation);
        let mut lo = (initial * 0.05).min(h * 0.01).max(2. * GUARD);
        let mut hi = h;
        for _ in 0..40 {
            let d = 0.5 * (lo + hi);
            let x = d - h;
            let derivative = -2. * x * (d / h).ln() - x * x / d;
            if d - target + weight * derivative < 0. {
                lo = d;
            } else {
                hi = d;
            }
        }
        hi
    }
}

/// Allocate once per topology. The filter itself never allocates.
#[derive(Debug)]
pub struct IpcWorkspace {
    planes: Vec<Plane>,
    next: Vec<DVec3>,
}

impl IpcWorkspace {
    pub fn new(mesh: &XpbdClothMesh) -> Self {
        Self {
            planes: vec![Plane::default(); mesh.triangles.len()],
            next: vec![DVec3::ZERO; mesh.particles.len()],
        }
    }

    /// Apply an ordered split of the barrier potentials and commit only
    /// when every swept triangle is certified. Supply proposed **positions**
    /// in the same order as the mesh. Pins must stay fixed. Uses local
    /// coordinates within ±10 km, a positive dt and activation > 1 µm.
    /// Only vertices belonging to a triangle are covered by the certificate.
    pub fn advance(
        &mut self,
        mesh: &mut XpbdClothMesh,
        proposal: &[XpbdClothParticle],
        limb: LimbSweep,
        barrier: IpcBarrier,
        dt: f32,
    ) -> Result<ContactReport, IpcError> {
        let old = &mesh.particles;
        let skin = mesh.collision_thickness;
        if mesh.triangles.is_empty()
            || mesh.triangles.len() != self.planes.len()
            || old.len() != self.next.len()
            || proposal.len() != old.len()
            || !limb.start.into_iter().chain(limb.end).all(local)
            || ![limb.radius, barrier.stiffness, dt]
                .into_iter()
                .all(|x| x.is_finite() && x > 0.)
            || !barrier.activation.is_finite()
            || barrier.activation <= 1e-6
            || !skin.is_finite()
            || skin < 0.
        {
            return Err(IpcError::InvalidInput);
        }
        for ((p, q), dest) in old.iter().zip(proposal).zip(&mut self.next) {
            if !local(p.position)
                || !local(q.position)
                || !p.inv_mass.is_finite()
                || p.inv_mass < 0.
                || (p.is_pinned() && p.position != q.position)
            {
                return Err(IpcError::InvalidInput);
            }
            *dest = q.position.as_dvec3();
        }
        let radius = f64::from(limb.radius) + f64::from(skin);
        for (&tri, plane) in mesh.triangles.iter().zip(&mut self.planes) {
            if tri.iter().any(|&i| i >= old.len()) {
                return Err(IpcError::InvalidInput);
            }
            *plane = separator(tri.map(|i| old[i].position.as_dvec3()), limb, radius)?;
        }
        let mut report = ContactReport {
            swept_clearance: f64::INFINITY,
            barrier_solves: 0,
            clipped_steps: 0,
        };
        let scale = f64::from(dt).powi(2) * f64::from(barrier.stiffness);
        for (&tri, plane) in mesh.triangles.iter().zip(&self.planes) {
            for i in tri {
                let n = plane.normal;
                let target = n.dot(self.next[i]) - plane.end;
                if target >= f64::from(barrier.activation) {
                    continue;
                }
                if old[i].is_pinned() {
                    if target <= GUARD {
                        return Err(IpcError::BlockedPin);
                    }
                    continue;
                }
                let initial = n.dot(old[i].position.as_dvec3()) - plane.start;
                let d = barrier.proximal(initial, target, scale * f64::from(old[i].inv_mass));
                self.next[i] += (d - target) * n;
                report.barrier_solves += 1;
                report.clipped_steps += usize::from(target <= 0.);
            }
        }

        // A later face may upset an earlier constraint. Check all of them
        // again using the exact f32 positions that the engine will store.
        // For a fixed n each corner-minus-endpoint projection is affine in
        // time. Its endpoint minimum bounds the interval. Convex combinations
        // extend that bound to each point on the triangle and capsule axis.
        for (p, q) in old.iter().zip(&self.next) {
            let x = q.as_vec3();
            if !local(x) || !((x - p.position) / dt).is_finite() {
                return Err(IpcError::UncertifiedStep);
            }
        }
        for (&tri, plane) in mesh.triangles.iter().zip(&self.planes) {
            for i in tri {
                let a = plane.normal.dot(old[i].position.as_dvec3()) - plane.start;
                let b = plane.normal.dot(self.next[i].as_vec3().as_dvec3()) - plane.end;
                report.swept_clearance = report.swept_clearance.min(a.min(b));
            }
        }
        if report.swept_clearance <= GUARD {
            return Err(IpcError::UncertifiedStep);
        }
        for (p, q) in mesh.particles.iter_mut().zip(&self.next) {
            p.prev_position = p.position;
            p.position = q.as_vec3();
            p.predicted_position = p.position;
            p.velocity = (p.position - p.prev_position) / dt;
        }
        Ok(report)
    }
}
