//! Procedural meshes for combat: firearms (rifle, pistol, shotgun), the blade,
//! hostile drones and raiders, range plates, muzzle flashes and casings.
//!
//! Weapon local frame (the "grip frame" every weapon is authored in and the
//! frame `weapon_socket_draw` expects from the hand): origin at the centre of
//! the firing hand's grip, +Z along the barrel, +Y up, +X to the right.

use crate::mesh::{mat, Mesh, Paint};
use bevy_math::{Mat4, Quat, Vec2, Vec3};

pub const GUNMETAL: [f32; 3] = [0.055, 0.058, 0.064];
pub const POLYMER: [f32; 3] = [0.035, 0.036, 0.038];
pub const TAN: [f32; 3] = [0.34, 0.27, 0.18];
pub const WALNUT: [f32; 3] = [0.30, 0.15, 0.07];
pub const BRASS: [f32; 3] = [0.72, 0.52, 0.20];
pub const STEEL: [f32; 3] = [0.55, 0.57, 0.60];

fn metal(c: [f32; 3]) -> Paint {
    Paint::new(mat::METAL, c)
}
fn poly(c: [f32; 3]) -> Paint {
    Paint::new(mat::GLOSS_PAINT, c)
}

/// Box from centre + half extents, rotated by `rot`.
fn bx(m: &mut Mesh, c: Vec3, half: Vec3, rot: Quat, p: &Paint) {
    m.cuboid(Mat4::from_rotation_translation(rot, c), half, p);
}
fn bxa(m: &mut Mesh, c: Vec3, half: Vec3, p: &Paint) {
    bx(m, c, half, Quat::IDENTITY, p);
}
/// Cylinder from `a` to `b`.
fn cyl(m: &mut Mesh, a: Vec3, b: Vec3, r0: f32, r1: f32, segs: u32, p: &Paint) {
    let d = b - a;
    let len = d.length();
    if len < 1e-5 {
        return;
    }
    let rot = Quat::from_rotation_arc(Vec3::Y, d / len);
    m.cylinder(Mat4::from_rotation_translation(rot, a), r0, r1, len, segs, true, p);
}

/// Static description of a firearm mesh: where the muzzle, sights, ejection
/// port and support hand sit in the grip frame.
#[derive(Clone, Copy, Debug)]
pub struct GunGeometry {
    pub muzzle: Vec3,
    /// Point on the sight line (rear sight / holo window centre).
    pub sight: Vec3,
    pub eject_port: Vec3,
    pub support_grip: Vec3,
}

pub fn rifle() -> (Mesh, GunGeometry) {
    let mut m = Mesh::new();
    let gm = metal(GUNMETAL);
    let pl = poly(POLYMER);
    let tan = poly(TAN);
    let tilt = |deg: f32| Quat::from_rotation_x(deg.to_radians());
    // pistol grip, raked back 18 deg
    bx(&mut m, Vec3::new(0.0, -0.035, -0.01), Vec3::new(0.016, 0.055, 0.022), tilt(-18.0), &pl);
    // lower + upper receiver
    bxa(&mut m, Vec3::new(0.0, 0.035, 0.06), Vec3::new(0.022, 0.026, 0.12), &gm);
    bxa(&mut m, Vec3::new(0.0, 0.078, 0.05), Vec3::new(0.021, 0.02, 0.135), &gm);
    // trigger guard + trigger
    bxa(&mut m, Vec3::new(0.0, -0.002, 0.05), Vec3::new(0.006, 0.003, 0.035), &gm);
    bx(&mut m, Vec3::new(0.0, 0.012, 0.05), Vec3::new(0.003, 0.012, 0.003), tilt(15.0), &gm);
    // magazine, curved (three angled segments)
    for (i, (y, z, a)) in [(-0.02, 0.115, 6.0), (-0.07, 0.122, 12.0), (-0.115, 0.135, 20.0)].iter().enumerate() {
        let w = 0.014 - i as f32 * 0.0005;
        bx(&mut m, Vec3::new(0.0, *y, *z), Vec3::new(w, 0.026, 0.03), tilt(-*a), &tan);
    }
    // handguard (octagonal), barrel, gas block, flash hider
    cyl(&mut m, Vec3::new(0.0, 0.07, 0.185), Vec3::new(0.0, 0.07, 0.48), 0.028, 0.028, 8, &tan);
    cyl(&mut m, Vec3::new(0.0, 0.07, 0.48), Vec3::new(0.0, 0.07, 0.62), 0.0095, 0.0095, 10, &gm);
    cyl(&mut m, Vec3::new(0.0, 0.07, 0.62), Vec3::new(0.0, 0.07, 0.675), 0.013, 0.012, 8, &gm);
    // top rail with teeth
    bxa(&mut m, Vec3::new(0.0, 0.103, 0.22), Vec3::new(0.011, 0.005, 0.26), &gm);
    for i in 0..22 {
        bxa(&mut m, Vec3::new(0.0, 0.11, -0.02 + i as f32 * 0.022), Vec3::new(0.0115, 0.003, 0.004), &gm);
    }
    // charging handle + ejection port cover
    bxa(&mut m, Vec3::new(0.0, 0.095, -0.075), Vec3::new(0.018, 0.006, 0.012), &gm);
    bxa(&mut m, Vec3::new(0.022, 0.08, 0.06), Vec3::new(0.002, 0.009, 0.03), &pl);
    // buffer tube + adjustable stock
    cyl(&mut m, Vec3::new(0.0, 0.07, -0.08), Vec3::new(0.0, 0.07, -0.25), 0.015, 0.015, 10, &gm);
    bxa(&mut m, Vec3::new(0.0, 0.06, -0.24), Vec3::new(0.02, 0.045, 0.06), &pl);
    bx(&mut m, Vec3::new(0.0, 0.035, -0.3), Vec3::new(0.021, 0.06, 0.012), tilt(-4.0), &pl);
    // holographic sight: base, hood, window and a red dot
    bxa(&mut m, Vec3::new(0.0, 0.118, 0.06), Vec3::new(0.017, 0.008, 0.04), &pl);
    for x in [-0.018f32, 0.018] {
        bxa(&mut m, Vec3::new(x, 0.15, 0.065), Vec3::new(0.0025, 0.026, 0.035), &pl);
    }
    bxa(&mut m, Vec3::new(0.0, 0.178, 0.065), Vec3::new(0.02, 0.0025, 0.035), &pl);
    m.quad(
        [Vec3::new(-0.0005, 0.1505, 0.09), Vec3::new(0.0005, 0.1505, 0.09), Vec3::new(0.0005, 0.1515, 0.09), Vec3::new(-0.0005, 0.1515, 0.09)],
        [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y],
        &Paint::new(mat::EMISSIVE, [40.0, 1.2, 0.6]),
    );
    // front sight post (folded) + vertical fore grip
    bxa(&mut m, Vec3::new(0.0, 0.115, 0.45), Vec3::new(0.008, 0.01, 0.008), &gm);
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.36), Vec3::new(0.014, 0.045, 0.016), &pl);
    let g = GunGeometry { muzzle: Vec3::new(0.0, 0.07, 0.68), sight: Vec3::new(0.0, 0.151, 0.065), eject_port: Vec3::new(0.025, 0.08, 0.06), support_grip: Vec3::new(0.0, 0.0, 0.36) };
    (m, g)
}

pub fn pistol() -> (Mesh, GunGeometry) {
    let mut m = Mesh::new();
    let gm = metal(GUNMETAL);
    let pl = poly(POLYMER);
    let tilt = |deg: f32| Quat::from_rotation_x(deg.to_radians());
    // grip with stippling ridges
    bx(&mut m, Vec3::new(0.0, -0.02, -0.005), Vec3::new(0.015, 0.055, 0.024), tilt(-14.0), &pl);
    for i in 0..5 {
        bx(&mut m, Vec3::new(0.0, -0.05 + i as f32 * 0.016, 0.018 - i as f32 * 0.004), Vec3::new(0.0155, 0.003, 0.004), tilt(-14.0), &pl);
    }
    // frame + dust cover + trigger guard
    bxa(&mut m, Vec3::new(0.0, 0.035, 0.055), Vec3::new(0.014, 0.014, 0.075), &pl);
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.055), Vec3::new(0.005, 0.003, 0.03), &pl);
    // slide with serrations, barrel crown
    bxa(&mut m, Vec3::new(0.0, 0.062, 0.06), Vec3::new(0.0135, 0.0145, 0.095), &gm);
    for i in 0..6 {
        bxa(&mut m, Vec3::new(0.0, 0.062, -0.022 + i as f32 * 0.006), Vec3::new(0.014, 0.012, 0.0012), &gm);
    }
    cyl(&mut m, Vec3::new(0.0, 0.058, 0.15), Vec3::new(0.0, 0.058, 0.157), 0.006, 0.006, 10, &metal([0.02, 0.02, 0.02]));
    // sights with tritium dots
    bxa(&mut m, Vec3::new(0.0, 0.081, 0.145), Vec3::new(0.0025, 0.005, 0.004), &gm);
    for x in [-0.006f32, 0.006] {
        bxa(&mut m, Vec3::new(x, 0.081, -0.025), Vec3::new(0.0025, 0.005, 0.004), &gm);
    }
    bxa(&mut m, Vec3::new(0.0, 0.0855, 0.141), Vec3::new(0.0012, 0.0012, 0.0005), &Paint::new(mat::EMISSIVE, [0.6, 6.0, 1.0]));
    let g = GunGeometry { muzzle: Vec3::new(0.0, 0.058, 0.16), sight: Vec3::new(0.0, 0.084, -0.025), eject_port: Vec3::new(0.015, 0.068, 0.07), support_grip: Vec3::new(-0.02, -0.02, 0.0) };
    (m, g)
}

pub fn shotgun() -> (Mesh, GunGeometry) {
    let mut m = Mesh::new();
    let gm = metal(GUNMETAL);
    let wood = Paint::new(mat::WOOD_PAINT, WALNUT);
    let tilt = |deg: f32| Quat::from_rotation_x(deg.to_radians());
    bxa(&mut m, Vec3::new(0.0, 0.05, 0.06), Vec3::new(0.022, 0.035, 0.12), &gm);
    // wrist + stock with drop
    bx(&mut m, Vec3::new(0.0, 0.0, -0.04), Vec3::new(0.017, 0.035, 0.05), tilt(-25.0), &wood);
    bx(&mut m, Vec3::new(0.0, 0.0, -0.22), Vec3::new(0.02, 0.05, 0.15), tilt(-6.0), &wood);
    bx(&mut m, Vec3::new(0.0, -0.005, -0.37), Vec3::new(0.022, 0.065, 0.012), tilt(-6.0), &poly(POLYMER));
    // barrel over magazine tube
    cyl(&mut m, Vec3::new(0.0, 0.07, 0.18), Vec3::new(0.0, 0.07, 0.72), 0.0125, 0.0125, 12, &gm);
    cyl(&mut m, Vec3::new(0.0, 0.035, 0.18), Vec3::new(0.0, 0.035, 0.64), 0.012, 0.012, 10, &gm);
    // pump forend with grooves
    cyl(&mut m, Vec3::new(0.0, 0.035, 0.3), Vec3::new(0.0, 0.035, 0.48), 0.026, 0.026, 10, &wood);
    for i in 0..6 {
        let z = 0.32 + i as f32 * 0.028;
        cyl(&mut m, Vec3::new(0.0, 0.035, z), Vec3::new(0.0, 0.035, z + 0.006), 0.0275, 0.0275, 10, &wood);
    }
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.06), Vec3::new(0.005, 0.003, 0.035), &gm);
    bxa(&mut m, Vec3::new(0.0, 0.088, 0.7), Vec3::new(0.002, 0.004, 0.002), &Paint::new(mat::EMISSIVE, [4.0, 3.2, 0.6]));
    bxa(&mut m, Vec3::new(0.0, 0.088, 0.1), Vec3::new(0.01, 0.003, 0.04), &gm);
    let g = GunGeometry { muzzle: Vec3::new(0.0, 0.07, 0.73), sight: Vec3::new(0.0, 0.09, 0.1), eject_port: Vec3::new(0.024, 0.055, 0.08), support_grip: Vec3::new(0.0, 0.035, 0.39) };
    (m, g)
}

/// Straight single-edged blade; the edge faces +Y, the tip is along +Z.
pub fn blade() -> Mesh {
    let mut m = Mesh::new();
    let wrap = Paint::new(mat::FABRIC, [0.08, 0.06, 0.05]);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.1), Vec3::new(0.0, 0.0, 0.1), 0.017, 0.016, 10, &wrap);
    for i in 0..6 {
        let z = -0.09 + i as f32 * 0.034;
        cyl(&mut m, Vec3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, z + 0.008), 0.0185, 0.0185, 10, &wrap);
    }
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.13), Vec3::new(0.0, 0.0, -0.1), 0.022, 0.018, 10, &metal(BRASS));
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.11), Vec3::new(0.016, 0.05, 0.008), &metal(GUNMETAL));
    lens_blade(&mut m, 0.12, 0.78, 1.0);
    m.recompute_normals();
    m
}

/// A great sword for both hands: long grip, wide guard, broad blade.
/// Same frame as [`blade`], the right hand at the origin.
pub fn great_sword() -> Mesh {
    let mut m = Mesh::new();
    let wrap = Paint::new(mat::FABRIC, [0.16, 0.03, 0.04]);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.26), Vec3::new(0.0, 0.0, 0.08), 0.017, 0.016, 12, &wrap);
    for i in 0..11 {
        let z = -0.25 + i as f32 * 0.03;
        cyl(&mut m, Vec3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, z + 0.007), 0.0185, 0.0185, 12, &wrap);
    }
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.31), Vec3::new(0.0, 0.0, -0.26), 0.028, 0.02, 14, &metal(BRASS));
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.09), Vec3::new(0.013, 0.125, 0.011), &metal(GUNMETAL));
    lens_blade(&mut m, 0.10, 1.12, 1.55);
    m.recompute_normals();
    m
}

/// Shorter paired blade (0.75 m total reach from grip).
pub fn dual_blade() -> Mesh {
    let mut m = Mesh::new();
    let wrap = Paint::new(mat::FABRIC, [0.07, 0.08, 0.11]);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.09), Vec3::new(0.0, 0.0, 0.09), 0.017, 0.016, 10, &wrap);
    for i in 0..5 {
        let z = -0.08 + i as f32 * 0.034;
        cyl(&mut m, Vec3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, z + 0.007), 0.0185, 0.0185, 10, &wrap);
    }
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.115), Vec3::new(0.0, 0.0, -0.09), 0.021, 0.017, 10, &metal(BRASS));
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.095), Vec3::new(0.013, 0.042, 0.007), &metal(GUNMETAL));
    lens_blade(&mut m, 0.10, 0.65, 0.90);
    m.recompute_normals();
    m
}

/// Hardwood quarterstaff (1.75 m total; right grip at 0.0, left grip at -0.22, tip +0.80).
pub fn staff() -> Mesh {
    let mut m = Mesh::new();
    let wood = Paint::new(mat::WOOD_PAINT, WALNUT);
    let wrap = Paint::new(mat::FABRIC, [0.12, 0.08, 0.06]);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.95), Vec3::new(0.0, 0.0, 0.80), 0.017, 0.017, 12, &wood);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.08), Vec3::new(0.0, 0.0, 0.08), 0.0182, 0.0182, 12, &wrap);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.30), Vec3::new(0.0, 0.0, -0.14), 0.0182, 0.0182, 12, &wrap);
    cyl(&mut m, Vec3::new(0.0, 0.0, 0.74), Vec3::new(0.0, 0.0, 0.81), 0.020, 0.018, 12, &metal(BRASS));
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.96), Vec3::new(0.0, 0.0, -0.89), 0.018, 0.020, 12, &metal(BRASS));
    m.recompute_normals();
    m
}

/// Spear (1.95 m total; right grip at 0.0, left grip at -0.22, steel tip at +1.00).
pub fn spear() -> Mesh {
    let mut m = Mesh::new();
    let wood = Paint::new(mat::WOOD_PAINT, [0.28, 0.17, 0.09]);
    let wrap = Paint::new(mat::FABRIC, [0.10, 0.07, 0.06]);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.95), Vec3::new(0.0, 0.0, 0.68), 0.0165, 0.0165, 12, &wood);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.08), Vec3::new(0.0, 0.0, 0.08), 0.018, 0.018, 12, &wrap);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.30), Vec3::new(0.0, 0.0, -0.14), 0.018, 0.018, 12, &wrap);
    cyl(&mut m, Vec3::new(0.0, 0.0, 0.66), Vec3::new(0.0, 0.0, 0.74), 0.021, 0.016, 12, &metal(GUNMETAL));
    lens_blade(&mut m, 0.73, 0.28, 1.15);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.99), Vec3::new(0.0, 0.0, -0.93), 0.008, 0.018, 10, &metal(GUNMETAL));
    m.recompute_normals();
    m
}

/// Short close-quarters dagger (0.30 m front reach).
pub fn dagger() -> Mesh {
    let mut m = Mesh::new();
    let wrap = Paint::new(mat::FABRIC, [0.09, 0.06, 0.05]);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.08), Vec3::new(0.0, 0.0, 0.07), 0.0165, 0.016, 10, &wrap);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.10), Vec3::new(0.0, 0.0, -0.08), 0.020, 0.017, 10, &metal(BRASS));
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.078), Vec3::new(0.011, 0.036, 0.006), &metal(GUNMETAL));
    lens_blade(&mut m, 0.082, 0.22, 0.72);
    m.recompute_normals();
    m
}

/// One-handed hatchet (0.50 m haft; edge along +Y).
pub fn hatchet() -> Mesh {
    let mut m = Mesh::new();
    let wood = Paint::new(mat::WOOD_PAINT, WALNUT);
    let steel = metal(STEEL);
    let dark = metal(GUNMETAL);
    cyl(&mut m, Vec3::new(0.0, 0.0, -0.12), Vec3::new(0.0, 0.0, 0.50), 0.0175, 0.016, 10, &wood);
    bxa(&mut m, Vec3::new(0.0, -0.005, 0.43), Vec3::new(0.021, 0.028, 0.042), &dark);
    bxa(&mut m, Vec3::new(0.0, 0.055, 0.43), Vec3::new(0.010, 0.048, 0.050), &steel);
    bxa(&mut m, Vec3::new(0.0, 0.095, 0.43), Vec3::new(0.003, 0.012, 0.062), &steel);
    m.recompute_normals();
    m
}

/// A lens cross-section tapering to a clipped tip, along +Z with its edge +Y.
fn lens_blade(m: &mut Mesh, from: f32, len: f32, wide: f32) {
    let n = 12;
    let base = m.vertices.len() as u32;
    let paint = metal(STEEL);
    for i in 0..=n {
        let f = i as f32 / n as f32;
        let z = from + f * len;
        let width = wide * if f < 0.85 { 0.022 - f * 0.004 } else { 0.0186 * (1.0 - (f - 0.85) / 0.15) };
        let back = (-0.016 + f * 0.004) * wide;
        let edge = (width).max(0.0005);
        let th = 0.0035 * (1.0 - f * 0.6);
        // spine (back, -Y), flats (+-X), edge (+Y)
        let ring = [Vec3::new(0.0, back - 0.0, z), Vec3::new(th, (back + edge) * 0.35, z), Vec3::new(0.0, edge, z), Vec3::new(-th, (back + edge) * 0.35, z)];
        for p in ring {
            let nrm = Vec3::new(p.x * 40.0, p.y.signum() * 0.3, 0.0).normalize_or_zero();
            m.vertex(p, nrm, Vec2::new(p.y, z), &paint);
        }
    }
    for i in 0..n as u32 {
        let a = base + i * 4;
        let b = a + 4;
        for k in 0..4u32 {
            let k1 = (k + 1) % 4;
            m.quad_idx(a + k, a + k1, b + k1, b + k);
        }
    }
}

/// Hostile quad-rotor drone (~1.1 m across). Rotors are separate so they spin.
pub fn drone_body() -> Mesh {
    let mut m = Mesh::new();
    let shell = Paint::new(mat::GLOSS_PAINT, [0.62, 0.63, 0.6]);
    let dark = metal(GUNMETAL);
    let stripe = Paint::new(mat::GLOSS_PAINT, [0.85, 0.32, 0.05]);
    // fuselage pod
    cyl(&mut m, Vec3::new(0.0, -0.09, 0.0), Vec3::new(0.0, 0.11, 0.0), 0.2, 0.15, 14, &shell);
    cyl(&mut m, Vec3::new(0.0, 0.11, 0.0), Vec3::new(0.0, 0.15, 0.0), 0.15, 0.08, 14, &shell);
    cyl(&mut m, Vec3::new(0.0, -0.09, 0.0), Vec3::new(0.0, -0.13, 0.0), 0.2, 0.12, 14, &dark);
    bxa(&mut m, Vec3::new(0.0, 0.03, 0.0), Vec3::new(0.205, 0.02, 0.205), &stripe);
    // sensor eye (vulnerable core) + gun pod
    cyl(&mut m, Vec3::new(0.0, -0.02, 0.15), Vec3::new(0.0, -0.02, 0.22), 0.06, 0.05, 12, &dark);
    bxa(&mut m, Vec3::new(0.0, -0.02, 0.221), Vec3::new(0.03, 0.03, 0.002), &Paint::new(mat::EMISSIVE, [9.0, 0.5, 0.2]));
    cyl(&mut m, Vec3::new(0.0, -0.16, 0.0), Vec3::new(0.0, -0.16, 0.32), 0.022, 0.018, 8, &dark);
    bxa(&mut m, Vec3::new(0.0, -0.14, 0.03), Vec3::new(0.04, 0.03, 0.06), &dark);
    // arms + motor nacelles + landing skids
    for k in 0..4 {
        let a = std::f32::consts::FRAC_PI_4 + k as f32 * std::f32::consts::FRAC_PI_2;
        let dir = Vec3::new(a.sin(), 0.0, a.cos());
        cyl(&mut m, dir * 0.15 + Vec3::Y * 0.02, dir * 0.52 + Vec3::Y * 0.04, 0.025, 0.02, 8, &dark);
        cyl(&mut m, dir * 0.52 + Vec3::Y * -0.02, dir * 0.52 + Vec3::Y * 0.09, 0.045, 0.04, 10, &shell);
        cyl(&mut m, dir * 0.52 + Vec3::Y * -0.02, dir * 0.52 + Vec3::Y * -0.2, 0.01, 0.01, 6, &dark);
        // rotor guard ring
        for s in 0..16 {
            let t0 = s as f32 / 16.0 * std::f32::consts::TAU;
            let t1 = (s + 1) as f32 / 16.0 * std::f32::consts::TAU;
            let c = dir * 0.52 + Vec3::Y * 0.1;
            cyl(&mut m, c + Vec3::new(t0.cos(), 0.0, t0.sin()) * 0.3, c + Vec3::new(t1.cos(), 0.0, t1.sin()) * 0.3, 0.008, 0.008, 5, &dark);
        }
    }
    m
}

/// Two-blade rotor (spun about +Y by the drone animation).
pub fn rotor() -> Mesh {
    let mut m = Mesh::new();
    let blade = Paint::new(mat::GLOSS_PAINT, [0.05, 0.05, 0.055]);
    for s in [-1.0f32, 1.0] {
        bx(&mut m, Vec3::new(0.14 * s, 0.0, 0.0), Vec3::new(0.13, 0.003, 0.022), Quat::from_rotation_x(0.18 * s), &blade);
    }
    cyl(&mut m, Vec3::new(0.0, -0.01, 0.0), Vec3::new(0.0, 0.02, 0.0), 0.02, 0.012, 8, &metal(STEEL));
    m
}

/// Raider body parts, each authored around its own joint so the AI animation
/// can swing them. Returned in order: pelvis+torso, head, upper arm, forearm,
/// thigh, shin.
#[derive(Debug)]
pub struct RaiderParts {
    pub torso: Mesh,
    pub head: Mesh,
    pub upper_arm: Mesh,
    pub forearm: Mesh,
    pub thigh: Mesh,
    pub shin: Mesh,
}

pub fn raider_parts() -> RaiderParts {
    let cloth = Paint::new(mat::FABRIC, [0.16, 0.17, 0.12]);
    let armor = Paint::new(mat::GLOSS_PAINT, [0.11, 0.12, 0.1]);
    let skin = Paint::new(mat::SKIN, [0.45, 0.32, 0.25]);
    let boot = Paint::new(mat::GLOSS_PAINT, [0.05, 0.045, 0.04]);
    let red = Paint::new(mat::FABRIC, [0.45, 0.06, 0.04]);
    let mut torso = Mesh::new();
    // pelvis (origin at hip centre), chest above
    bxa(&mut torso, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.16, 0.09, 0.1), &cloth);
    cyl(&mut torso, Vec3::new(0.0, 0.05, 0.0), Vec3::new(0.0, 0.5, 0.0), 0.15, 0.19, 10, &cloth);
    bxa(&mut torso, Vec3::new(0.0, 0.34, 0.03), Vec3::new(0.19, 0.17, 0.13), &armor);
    for i in 0..3 {
        bxa(&mut torso, Vec3::new(-0.09 + i as f32 * 0.09, 0.24, 0.17), Vec3::new(0.035, 0.05, 0.025), &cloth);
    }
    bxa(&mut torso, Vec3::new(0.0, 0.47, -0.02), Vec3::new(0.22, 0.04, 0.12), &armor);
    cyl(&mut torso, Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 0.58, 0.0), 0.06, 0.055, 8, &skin);
    bxa(&mut torso, Vec3::new(0.0, 0.3, -0.16), Vec3::new(0.14, 0.18, 0.06), &cloth); // pack
    let mut head = Mesh::new();
    // origin at neck top
    cyl(&mut head, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.22, 0.0), 0.1, 0.095, 12, &skin);
    // helmet + red scarf mask + visor
    cyl(&mut head, Vec3::new(0.0, 0.12, -0.005), Vec3::new(0.0, 0.25, -0.005), 0.12, 0.07, 12, &armor);
    cyl(&mut head, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.1, 0.0), 0.105, 0.102, 12, &red);
    bxa(&mut head, Vec3::new(0.0, 0.135, 0.095), Vec3::new(0.075, 0.022, 0.012), &Paint::new(mat::GLASS_DARK, [0.1, 0.1, 0.1]));
    let mut upper_arm = Mesh::new();
    cyl(&mut upper_arm, Vec3::ZERO, Vec3::new(0.0, -0.3, 0.0), 0.055, 0.045, 8, &cloth);
    bxa(&mut upper_arm, Vec3::new(0.0, -0.03, 0.0), Vec3::new(0.07, 0.06, 0.07), &armor);
    let mut forearm = Mesh::new();
    cyl(&mut forearm, Vec3::ZERO, Vec3::new(0.0, -0.26, 0.0), 0.045, 0.038, 8, &cloth);
    cyl(&mut forearm, Vec3::new(0.0, -0.26, 0.0), Vec3::new(0.0, -0.34, 0.0), 0.04, 0.035, 8, &boot);
    let mut thigh = Mesh::new();
    cyl(&mut thigh, Vec3::ZERO, Vec3::new(0.0, -0.43, 0.0), 0.08, 0.06, 8, &cloth);
    bxa(&mut thigh, Vec3::new(0.0, -0.2, 0.06), Vec3::new(0.05, 0.06, 0.02), &cloth);
    let mut shin = Mesh::new();
    cyl(&mut shin, Vec3::ZERO, Vec3::new(0.0, -0.36, 0.0), 0.058, 0.05, 8, &cloth);
    bxa(&mut shin, Vec3::new(0.0, -0.4, 0.04), Vec3::new(0.055, 0.045, 0.12), &boot);
    RaiderParts { torso, head, upper_arm, forearm, thigh, shin }
}

/// Steel range plate on a post: plate centre at local (0, 1.4, 0), hinge
/// along +X at the top of the post.
pub fn range_post() -> Mesh {
    let mut m = Mesh::new();
    let wood = Paint::new(mat::WOOD_PLANK, [0.5, 0.42, 0.32]);
    bxa(&mut m, Vec3::new(0.0, 0.5, -0.06), Vec3::new(0.05, 0.5, 0.05), &wood);
    bxa(&mut m, Vec3::new(0.0, 1.0, -0.06), Vec3::new(0.32, 0.03, 0.04), &wood);
    // sand bags at the foot
    for i in 0..3 {
        bxa(&mut m, Vec3::new(-0.3 + i as f32 * 0.3, 0.08, 0.1), Vec3::new(0.15, 0.08, 0.1), &Paint::new(mat::FABRIC, [0.55, 0.48, 0.33]));
    }
    m
}

/// The swinging plate, hinge at local origin, plate hanging below (-Y).
pub fn range_plate() -> Mesh {
    let mut m = Mesh::new();
    let steel = Paint::new(mat::GLOSS_PAINT, [0.85, 0.85, 0.82]);
    let ring = Paint::new(mat::GLOSS_PAINT, [0.75, 0.08, 0.05]);
    cyl(&mut m, Vec3::new(0.0, -0.4, -0.012), Vec3::new(0.0, -0.4, 0.012), 0.3, 0.3, 24, &steel);
    cyl(&mut m, Vec3::new(0.0, -0.4, 0.012), Vec3::new(0.0, -0.4, 0.016), 0.1, 0.1, 18, &ring);
    for s in [-1.0f32, 1.0] {
        cyl(&mut m, Vec3::new(0.18 * s, 0.0, 0.0), Vec3::new(0.18 * s, -0.16, 0.0), 0.008, 0.008, 6, &metal(GUNMETAL));
    }
    m
}

/// Three crossed star quads; flash points along +Z from the origin.
pub fn muzzle_flash(seed: u32) -> Mesh {
    let mut m = Mesh::new();
    let core = Paint::new(mat::EMISSIVE, [60.0, 34.0, 12.0]);
    let petal = Paint::new(mat::EMISSIVE, [24.0, 11.0, 3.0]);
    let mut r = seed.wrapping_mul(2_654_435_761);
    let mut rnd = || {
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        (r & 0xffff) as f32 / 65535.0
    };
    // forward cone of petals
    let len = 0.16 + rnd() * 0.08;
    for k in 0..3 {
        let a = k as f32 * std::f32::consts::PI / 3.0 + rnd() * 0.3;
        let side = Vec3::new(a.cos(), a.sin(), 0.0);
        let w = 0.035 + rnd() * 0.015;
        m.quad([-side * w, side * w, side * w * 0.3 + Vec3::Z * len, -side * w * 0.3 + Vec3::Z * len], [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y], &petal);
    }
    // side star
    for k in 0..5 {
        let a = k as f32 * std::f32::consts::TAU / 5.0 + rnd();
        let dir = Vec3::new(a.cos(), a.sin(), 0.25).normalize();
        let n = dir.cross(Vec3::Z).normalize_or_zero() * 0.012;
        let tip = dir * (0.06 + rnd() * 0.05);
        m.quad([-n, n, tip + n * 0.2, tip - n * 0.2], [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y], &core);
    }
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.012), Vec3::splat(0.018), &core);
    m
}

/// A spent case (5.56-ish), long axis along +Z.
pub fn casing(shotshell: bool) -> Mesh {
    let mut m = Mesh::new();
    if shotshell {
        cyl(&mut m, Vec3::new(0.0, 0.0, -0.03), Vec3::new(0.0, 0.0, 0.035), 0.0105, 0.0105, 8, &Paint::new(mat::GLOSS_PAINT, [0.6, 0.05, 0.03]));
        cyl(&mut m, Vec3::new(0.0, 0.0, -0.035), Vec3::new(0.0, 0.0, -0.02), 0.011, 0.011, 8, &metal(BRASS));
    } else {
        cyl(&mut m, Vec3::new(0.0, 0.0, -0.022), Vec3::new(0.0, 0.0, 0.014), 0.0048, 0.0048, 6, &metal(BRASS));
        cyl(&mut m, Vec3::new(0.0, 0.0, 0.014), Vec3::new(0.0, 0.0, 0.022), 0.0048, 0.003, 6, &metal(BRASS));
    }
    m
}

/// Unit-length bright streak along +Z (scaled per tracer).
pub fn tracer() -> Mesh {
    let mut m = Mesh::new();
    let p = Paint::new(mat::EMISSIVE, [30.0, 18.0, 6.0]);
    for k in 0..3 {
        let a = k as f32 * std::f32::consts::PI / 3.0;
        let s = Vec3::new(a.cos(), a.sin(), 0.0) * 0.5;
        m.quad([-s, s, s + Vec3::Z, -s + Vec3::Z], [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y], &p);
    }
    m
}

/// Bullet hole, unit radius in the XY plane: a dark `core`, a jagged `rim`
/// of exposed material (chalky plaster, pale wood, bright metal scuff),
/// `jag` scales how torn the rim is.
pub fn decal_rgb(rim: [f32; 3], core: [f32; 3], jag: f32) -> Mesh {
    let mut m = Mesh::new();
    let segs = 10;
    let c = m.vertex(Vec3::ZERO, Vec3::Z, Vec2::ZERO, &Paint::new(mat::CONCRETE, core));
    let rim_paint = Paint::new(mat::CONCRETE, rim);
    let ring: Vec<u32> = (0..segs)
        .map(|i| {
            let a = i as f32 / segs as f32 * std::f32::consts::TAU;
            let r = if i % 2 == 0 { 1.0 } else { 1.0 - 0.3 * jag };
            m.vertex(Vec3::new(a.cos() * r, a.sin() * r, 0.0), Vec3::Z, Vec2::ZERO, &rim_paint)
        })
        .collect();
    for i in 0..segs {
        m.tri(c, ring[i], ring[(i + 1) % segs]);
    }
    m
}

/// Small emissive chip (sparks) or dull chip (dirt / wood clods), unit size.
pub fn chip(emissive: bool, rgb: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    let p = if emissive { Paint::new(mat::EMISSIVE, rgb) } else { Paint::new(mat::ROCK, rgb) };
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.5), Vec3::new(0.5, 0.5, 0.5), &p);
    m
}

/// First-person forearm sleeve + glove: from local origin along +Z, length 1.
pub fn fp_forearm() -> Mesh {
    let mut m = Mesh::new();
    let sleeve = Paint::new(mat::FABRIC, [0.12, 0.13, 0.1]);
    cyl(&mut m, Vec3::ZERO, Vec3::new(0.0, 0.0, 0.85), 0.045, 0.036, 10, &sleeve);
    cyl(&mut m, Vec3::new(0.0, 0.0, 0.7), Vec3::new(0.0, 0.0, 0.85), 0.047, 0.047, 10, &sleeve);
    m
}

pub fn fp_glove() -> Mesh {
    let mut m = Mesh::new();
    let glove = Paint::new(mat::GLOSS_PAINT, [0.04, 0.04, 0.035]);
    bxa(&mut m, Vec3::new(0.0, 0.0, 0.04), Vec3::new(0.038, 0.02, 0.05), &glove);
    for i in 0..4 {
        let x = -0.027 + i as f32 * 0.018;
        bx(&mut m, Vec3::new(x, -0.02, 0.1), Vec3::new(0.008, 0.008, 0.03), Quat::from_rotation_x(0.9), &glove);
    }
    bx(&mut m, Vec3::new(0.04, -0.01, 0.06), Vec3::new(0.009, 0.009, 0.03), Quat::from_rotation_y(-0.5), &glove);
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meshes_are_well_formed() {
        let (r, g) = rifle();
        let (p, _) = pistol();
        let (s, _) = shotgun();
        for m in [&r, &p, &s, &blade(), &drone_body(), &rotor(), &range_plate(), &muzzle_flash(3), &tracer()] {
            assert!(!m.indices.is_empty());
            assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
            assert!(m.vertices.iter().all(|v| v.pos.iter().all(|c| c.is_finite()) && v.normal.iter().all(|c| c.is_finite())));
        }
        let (lo, hi) = r.bounds();
        assert!(hi.z - lo.z > 0.85 && hi.z - lo.z < 1.1, "rifle length {}", hi.z - lo.z);
        assert!(g.muzzle.z > hi.z - 0.02);
    }
}
