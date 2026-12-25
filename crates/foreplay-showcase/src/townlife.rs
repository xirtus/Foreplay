//! Town life and nature: the plants, pots and small props that make the hill
//! town read as a lived-in Mediterranean town (bougainvillea over the walls,
//! ivy, geraniums on the sills, herbs and agaves in pots on the steps, lemon
//! and olive trees, weeds in the joints at the wall foot, AC units, laundry).
//!
//! Placement is PCG: the house builder (`town.rs`) emits typed scatter
//! anchors at the places where these things grow or get put (sills, door
//! steps, balconies, wall feet, corners, terraces, courtyards). The anchors
//! become `foreplay_core` PCG points and are expanded by the engine's
//! hierarchical assembly kitbasher (`expand_nanite_assemblies`, nested
//! sub-assemblies with per-part spawn probability and yaw / scale jitter).
//! Every expanded part is bucketed by its draw group id, and each bucket is
//! one instanced prototype set, so ~10k pieces of dressing cost a few dozen
//! instanced draws.

use crate::mesh::{mat, Instance, InstancedSet, Mesh, Paint, Rng};
use crate::vegetation::{bark, card, cell, leaf_tint, shrub, tube, tuft, Crown};
use bevy_math::{EulerRot, Mat4, Quat, Vec2, Vec3};
use foreplay_core::{expand_nanite_assemblies, AssemblyExpansionConfig, AssemblyScatterPlacement, AssemblyTransform, NaniteAssemblyCatalog, NaniteAssemblyPart, NaniteAssemblyPrefab, PcgPoint};
use std::f32::consts::{PI, TAU};

/// Kinds of scatter anchor the house builder emits. Local frame of an anchor:
/// origin on the surface it belongs to, +Z away from the wall (outward),
/// +Y up. `size` scales the assembly (window width for window boxes, height
/// for climbers, 1 otherwise).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    WindowBox,
    Doorstep,
    Balcony,
    Bougainvillea,
    Ivy,
    WallWeeds,
    AcUnit,
    Terrace,
    Courtyard,
    BigPot,
    /// Bougainvillea canopy over pergola rafters (size = rafter area x, -, z).
    PergolaTop,
    /// Grapevine canopy over pergola rafters: lobed leaves and hanging bunches.
    VineTop,
}

impl Kind {
    fn id(self) -> &'static str {
        match self {
            Kind::WindowBox => "window_box",
            Kind::Doorstep => "doorstep_pots",
            Kind::Balcony => "balcony_pots",
            Kind::Bougainvillea => "bougainvillea",
            Kind::Ivy => "ivy",
            Kind::WallWeeds => "wall_weeds",
            Kind::AcUnit => "ac_unit",
            Kind::Terrace => "terrace_garden",
            Kind::Courtyard => "courtyard_tree",
            Kind::BigPot => "big_pot",
            Kind::PergolaTop => "pergola_canopy",
            Kind::VineTop => "vine_canopy",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub kind: Kind,
    pub pos: Vec3,
    /// Yaw of the anchor's +Z (outward) axis: +Z maps to (sin yaw, 0, cos yaw).
    pub yaw: f32,
    pub size: Vec3,
    pub seed: u64,
}

impl Anchor {
    pub fn new(kind: Kind, pos: Vec3, out: Vec3, size: Vec3, seed: u64) -> Self {
        Self { kind, pos, yaw: out.x.atan2(out.z), size, seed }
    }
}

// ---------------------------------------------------------------------------
// Prototype meshes (draw groups)
// ---------------------------------------------------------------------------

/// Draw-group ids (`meshlet_group_id`) = index into [`PROTOS`].
mod g {
    pub const POT_SMALL: u32 = 0;
    pub const POT_LARGE: u32 = 1;
    pub const GERANIUM: u32 = 2;
    pub const HERB: u32 = 3;
    pub const AGAVE: u32 = 4;
    pub const WINDOW_BOX: u32 = 5;
    pub const BOX_FLOWERS: u32 = 6;
    pub const BOUGAIN_DRAPE: u32 = 7;
    pub const IVY_MAT: u32 = 8;
    pub const WEEDS: u32 = 9;
    pub const GRASS_TUFT: u32 = 10;
    pub const AC_UNIT: u32 = 11;
    pub const LEMON: u32 = 12;
    pub const OLIVE: u32 = 13;
    pub const TRAILING: u32 = 14;
    pub const SUCCULENT: u32 = 15;
    pub const CANOPY: u32 = 16;
    pub const VINE: u32 = 17;
}

const PROTOS: [&str; 18] = [
    "pot_small", "pot_large", "geranium", "herb", "agave", "window_box", "box_flowers", "bougainvillea", "ivy", "wall_weeds", "grass_tuft", "ac_unit", "lemon_tree", "olive_tree", "trailing_geranium", "succulent", "pergola_canopy", "vine_canopy",
];

fn p(m: u32, rgb: [f32; 3]) -> Paint {
    Paint::new(m, rgb)
}

/// Terracotta pot: tapered body, rolled rim, soil. Origin at the foot.
fn pot(r_foot: f32, r_top: f32, h: f32) -> Mesh {
    let mut m = Mesh::new();
    let clay = p(mat::TERRACOTTA, [0.78, 0.40, 0.24]).ao(0.85);
    m.cylinder(Mat4::IDENTITY, r_foot, r_top, h, 10, false, &clay);
    m.cylinder(Mat4::from_translation(Vec3::Y * (h - 0.05 * h.max(0.4))), r_top + 0.012, r_top + 0.02, 0.06 * h.max(0.4) + 0.02, 10, false, &clay.ao(1.0));
    let soil = p(mat::CONCRETE, [0.20, 0.15, 0.11]).ao(0.5);
    m.cylinder(Mat4::from_translation(Vec3::Y * (h * 0.9)), r_top - 0.01, r_top - 0.01, 0.01, 10, true, &soil);
    m
}

/// Window box: a 1 m long terracotta trough (scaled along X to the window).
fn window_box() -> Mesh {
    let mut m = Mesh::new();
    let clay = p(mat::TERRACOTTA, [0.74, 0.38, 0.22]);
    m.cuboid(Mat4::from_translation(Vec3::new(0.0, 0.09, 0.11)), Vec3::new(0.5, 0.09, 0.1), &clay.ao(0.9));
    m.cuboid(Mat4::from_translation(Vec3::new(0.0, 0.175, 0.11)), Vec3::new(0.51, 0.015, 0.11), &clay);
    m
}

/// A row of geranium / petunia cards along a 1 m box, spilling over the front.
fn box_flowers(seed: u64) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    let crown = Crown { c: Vec3::new(0.0, 0.25, 0.12), r: Vec3::new(0.6, 0.22, 0.2) };
    for k in 0..9 {
        let x = -0.45 + 0.9 * (k as f32 + rng.f()) / 9.0;
        let c = Vec3::new(x, rng.range(0.22, 0.34), rng.range(0.08, 0.2));
        let facing = Vec3::new(rng.range(-0.5, 0.5), rng.range(0.1, 0.6), 1.0).normalize();
        let id = [cell::HIBISCUS, cell::BROADLEAF_B, cell::BOUGAINVILLEA][(k + seed as usize) % 3];
        card(&mut m, c, facing, Vec3::Y, rng.range(0.26, 0.36), rng.range(0.26, 0.34), id, leaf_tint(&mut rng, 0.12), (0.2, 0.6), Some(&crown));
    }
    // trailing stems over the front edge
    for _ in 0..4 {
        let x = rng.range(-0.45, 0.45);
        let c = Vec3::new(x, rng.range(0.02, 0.12), 0.23);
        card(&mut m, c, Vec3::Z, Vec3::new(rng.range(-0.3, 0.3), 1.0, 0.0), 0.22, 0.34, cell::HIBISCUS, leaf_tint(&mut rng, 0.1), (0.5, 0.2), None);
    }
    m
}

fn geranium(seed: u64) -> Mesh {
    let mut m = shrub(seed, 0.2, 0.32, cell::HIBISCUS, 9);
    for v in &mut m.vertices {
        if v.mat == mat::FOLIAGE {
            v.color = [v.color[0] * 1.05, v.color[1] * 0.95, v.color[2] * 0.95, 1.0];
        }
    }
    m
}

fn trailing(seed: u64) -> Mesh {
    // trailing geranium / petunia that spills over a balcony slab or pot edge
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    for k in 0..6 {
        let a = k as f32 / 6.0 * TAU + rng.f();
        let c = Vec3::new(a.cos() * 0.15, rng.range(-0.15, 0.12), a.sin() * 0.15 + 0.05);
        card(&mut m, c, Vec3::new(a.cos(), 0.2, a.sin() + 0.6).normalize(), Vec3::Y, 0.3, 0.42, cell::HIBISCUS, leaf_tint(&mut rng, 0.12), (0.3, 0.7), None);
    }
    m
}

/// Agave: a rosette of thick, pointed blue-green leaves (real geometry).
fn agave(seed: u64, leaves: usize, len: f32) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    for k in 0..leaves {
        let ring = (k as f32 / leaves as f32).sqrt();
        let az = k as f32 * 2.399_963 + rng.range(-0.15, 0.15);
        let el = 1.35 - ring * 0.95 + rng.range(-0.1, 0.1);
        let l = len * (0.55 + 0.45 * ring) * rng.range(0.85, 1.1);
        let w = l * 0.16;
        let d = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos());
        let side = Vec3::new(-az.sin(), 0.0, az.cos());
        let up = side.cross(d).normalize();
        let col = [0.30 + rng.range(-0.03, 0.03), 0.42 + rng.range(-0.04, 0.03), 0.34 + rng.range(-0.03, 0.04)];
        let pa = p(mat::FABRIC, col).ao(0.6 + 0.4 * ring);
        // three-row leaf: base, belly, tip; a keel gives it thickness
        let segs = [(0.0, 1.0, 0.0), (0.45, 1.0, 0.012), (1.0, 0.0, 0.0)];
        let mut prev: Option<[u32; 3]> = None;
        for (t, wf, droop) in segs {
            let c = d * l * t - Vec3::Y * droop * l * 4.0 * t * t;
            let a = m.vertex(c - side * w * wf * 0.5, up, Vec2::new(0.0, t * l), &pa);
            let b = m.vertex(c + up * w * 0.18 * wf, up, Vec2::new(0.5, t * l), &pa.ao(pa.ao * 1.05));
            let e = m.vertex(c + side * w * wf * 0.5, up, Vec2::new(1.0, t * l), &pa);
            if let Some([pa0, pb0, pe0]) = prev {
                m.quad_idx(pa0, pb0, b, a);
                m.quad_idx(pb0, pe0, e, b);
            }
            prev = Some([a, b, e]);
        }
    }
    m.recompute_normals();
    m
}

/// Echeveria-like succulent rosette for steps and wall tops.
fn succulent(seed: u64) -> Mesh {
    let mut m = agave(seed, 14, 0.12);
    for v in &mut m.vertices {
        v.color = [0.42, 0.52, 0.42, 1.0];
    }
    m
}

/// Bougainvillea trained up a wall: a twisted woody trunk from the foot, a
/// canopy mat hugging the wall at the top that spills over and hangs down in
/// tresses. Unit height (scaled by the anchor's size.y), +Z off the wall.
fn bougain_drape(seed: u64) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    // trunk and two leaders
    let wood = [0.33, 0.27, 0.2];
    let pts: Vec<Vec3> = (0..6).map(|i| {
        let t = i as f32 / 5.0;
        Vec3::new(0.025 * (t * 7.0).sin(), t * 0.55, 0.03 + 0.01 * (t * 5.0).cos())
    }).collect();
    tube(&mut m, &pts, &[0.014, 0.012, 0.011, 0.01, 0.009, 0.008], 6, wood, bark::OLIVE, &[0.0; 6], &[0.5, 0.6, 0.7, 0.7, 0.7, 0.7], 0.3, seed as u32);
    for s in [-1.0f32, 1.0] {
        let lp: Vec<Vec3> = (0..5).map(|i| {
            let t = i as f32 / 4.0;
            Vec3::new(s * t * 0.3, 0.5 + t * 0.45, 0.03)
        }).collect();
        tube(&mut m, &lp, &[0.008, 0.007, 0.006, 0.005, 0.004], 5, wood, bark::OLIVE, &[0.0, 0.05, 0.1, 0.15, 0.2], &[0.7; 5], 0.2, seed as u32 + 3);
    }
    // canopy mat on the wall: the top 45 % of the height, ~0.9 units wide
    // (uniform scale = the climber's height; z is metres / height too)
    let crown = Crown { c: Vec3::new(0.0, 0.8, 0.08), r: Vec3::new(0.55, 0.3, 0.12) };
    for _ in 0..34 {
        let x = rng.range(-0.46, 0.46);
        let y = rng.range(0.6, 1.02) - 0.4 * (x * x);
        let z = rng.range(0.02, 0.12);
        let c = Vec3::new(x, y, z);
        let facing = (Vec3::new(rng.range(-0.4, 0.4), rng.range(-0.1, 0.5), 1.0)).normalize();
        let sz = rng.range(0.16, 0.26);
        card(&mut m, c, facing, Vec3::Y, sz, sz, cell::BOUGAINVILLEA, leaf_tint(&mut rng, 0.1), (0.3, 0.8), Some(&crown));
    }
    // hanging tresses
    for _ in 0..9 {
        let x = rng.range(-0.45, 0.45);
        let top = rng.range(0.62, 0.8);
        let len = rng.range(0.15, 0.3);
        let c = Vec3::new(x, top - len * 0.5, rng.range(0.05, 0.12));
        card(&mut m, c, Vec3::new(rng.range(-0.3, 0.3), 0.0, 1.0).normalize(), Vec3::Y, rng.range(0.12, 0.16), len, cell::BOUGAINVILLEA, leaf_tint(&mut rng, 0.1), (0.4, 0.9), None);
    }
    m
}

/// Climbing ivy mat flat on the wall: unit height, ragged top, wider at the foot.
fn ivy_mat(seed: u64) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    for _ in 0..26 {
        let y = rng.f().powf(0.8);
        let half_w = 0.55 * (1.0 - 0.6 * y) + 0.1;
        let x = rng.range(-half_w, half_w);
        let c = Vec3::new(x, y * 0.95 + 0.05, 0.03 + rng.range(0.0, 0.07));
        let facing = Vec3::new(rng.range(-0.25, 0.25), rng.range(-0.1, 0.25), 1.0).normalize();
        let sz = rng.range(0.28, 0.42) * (1.0 - 0.3 * y);
        card(&mut m, c, facing, Vec3::new(rng.range(-0.4, 0.4), 1.0, 0.0), sz, sz, cell::IVY, leaf_tint(&mut rng, 0.12), (0.0, 0.15), None);
    }
    // a few stems at the foot
    let wood = [0.28, 0.24, 0.2];
    for k in 0..3 {
        let x0 = (k as f32 - 1.0) * 0.12;
        let pts = [Vec3::new(x0, 0.0, 0.03), Vec3::new(x0 * 1.5, 0.12, 0.03), Vec3::new(x0 * 2.0 + rng.range(-0.1, 0.1), 0.3, 0.03)];
        tube(&mut m, &pts, &[0.012, 0.008, 0.005], 4, wood, bark::SMOOTH, &[0.0; 3], &[0.5, 0.6, 0.7], 0.0, 1);
    }
    m
}

/// Air-conditioning outdoor unit on wall brackets with a condensate pipe.
fn ac_unit() -> Mesh {
    let mut m = Mesh::new();
    let body = p(mat::GLOSS_PAINT, [0.70, 0.70, 0.67]);
    let dark = p(mat::METAL, [0.10, 0.10, 0.10]);
    let iron = p(mat::IRON, [0.05, 0.05, 0.05]);
    m.cuboid(Mat4::from_translation(Vec3::new(0.0, 0.28, 0.2)), Vec3::new(0.40, 0.27, 0.14), &body.ao(0.8));
    // fan grille
    let grille = Mat4::from_translation(Vec3::new(-0.08, 0.28, 0.342)) * Mat4::from_rotation_x(PI * 0.5);
    m.cylinder(grille, 0.2, 0.2, 0.004, 18, true, &dark);
    for k in 0..4 {
        let y = 0.12 + k as f32 * 0.11;
        m.cuboid(Mat4::from_translation(Vec3::new(-0.08, y, 0.348)), Vec3::new(0.19, 0.006, 0.004), &body.ao(0.9));
    }
    // vents on the right
    for k in 0..7 {
        m.cuboid(Mat4::from_translation(Vec3::new(0.27, 0.1 + k as f32 * 0.06, 0.342)), Vec3::new(0.09, 0.008, 0.004), &dark);
    }
    // brackets
    for x in [-0.3f32, 0.3] {
        m.cuboid(Mat4::from_translation(Vec3::new(x, 0.0, 0.2)), Vec3::new(0.02, 0.02, 0.2), &iron);
        let diag = Mat4::from_translation(Vec3::new(x, -0.14, 0.11)) * Mat4::from_rotation_x(-0.95);
        m.cuboid(diag, Vec3::new(0.015, 0.015, 0.17), &iron);
    }
    // refrigerant / condensate pipes down the wall
    let pipe = p(mat::GLOSS_PAINT, [0.82, 0.82, 0.8]);
    m.cylinder(Mat4::from_translation(Vec3::new(0.36, -1.6, 0.05)), 0.018, 0.018, 1.75, 6, false, &pipe);
    m.cylinder(Mat4::from_translation(Vec3::new(0.32, -1.1, 0.05)), 0.012, 0.012, 1.25, 6, false, &pipe);
    m
}

/// Flowering canopy lying on pergola rafters: unit square, tresses at the edges.
fn pergola_canopy(seed: u64) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    let crown = Crown { c: Vec3::new(0.0, 0.0, 0.0), r: Vec3::new(0.6, 0.2, 0.6) };
    for _ in 0..22 {
        let c = Vec3::new(rng.range(-0.5, 0.5), rng.range(0.0, 0.12), rng.range(-0.5, 0.5));
        let facing = Vec3::new(rng.range(-0.4, 0.4), 1.0, rng.range(-0.4, 0.4)).normalize();
        card(&mut m, c, facing, Vec3::new(rng.range(-1.0, 1.0), 0.0, 1.0), 0.42, 0.42, cell::BOUGAINVILLEA, leaf_tint(&mut rng, 0.1), (0.4, 0.8), Some(&crown));
    }
    for _ in 0..8 {
        let e: f32 = if rng.f() < 0.5 { -0.5 } else { 0.5 };
        let along = rng.range(-0.5, 0.5);
        let (x, z, f) = if rng.f() < 0.5 { (e, along, Vec3::X * e.signum()) } else { (along, e, Vec3::Z * e.signum()) };
        let len = rng.range(0.25, 0.5);
        card(&mut m, Vec3::new(x, -len * 0.5, z), f, Vec3::Y, 0.25, len, cell::BOUGAINVILLEA, leaf_tint(&mut rng, 0.1), (0.5, 0.9), None);
    }
    m
}

/// Grapevine over a pergola (1 x 1 m tile, origin at rafter top): a mat of
/// lobed leaves, a few trailing tendrils and hanging bunches of grapes.
fn vine_canopy(seed: u64) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    let crown = Crown { c: Vec3::new(0.0, 0.0, 0.0), r: Vec3::new(0.6, 0.18, 0.6) };
    for _ in 0..30 {
        let c = Vec3::new(rng.range(-0.55, 0.55), rng.range(-0.02, 0.12), rng.range(-0.55, 0.55));
        let facing = Vec3::new(rng.range(-0.5, 0.5), 1.0, rng.range(-0.5, 0.5)).normalize();
        card(&mut m, c, facing, Vec3::new(rng.range(-1.0, 1.0), 0.0, 1.0), 0.3, 0.3, cell::IVY, leaf_tint(&mut rng, 0.12), (0.4, 0.8), Some(&crown));
    }
    for _ in 0..6 {
        let c = Vec3::new(rng.range(-0.5, 0.5), -0.12, rng.range(-0.5, 0.5));
        let f = Vec3::new(rng.range(-1.0, 1.0), 0.0, rng.range(-1.0, 1.0)).normalize_or(Vec3::X);
        card(&mut m, c, f, Vec3::Y, 0.22, 0.26, cell::IVY, leaf_tint(&mut rng, 0.12), (0.5, 0.9), None);
    }
    // bunches: tapered clusters of berries
    let grape = p(mat::GLOSS_PAINT, [0.20, 0.06, 0.16]);
    for _ in 0..3 {
        let top = Vec3::new(rng.range(-0.4, 0.4), -0.04, rng.range(-0.4, 0.4));
        for k in 0..14 {
            let t = k as f32 / 14.0;
            let r = 0.045 * (1.0 - t * 0.7);
            let a = k as f32 * 2.4;
            let q = top + Vec3::new(a.cos() * r, -0.02 - t * 0.17, a.sin() * r);
            m.cuboid(Mat4::from_translation(q), Vec3::splat(0.014), &grape);
        }
    }
    m
}

/// Potted citrus: short trunk, dense rounded crown of glossy leaf cards, fruit.
fn lemon_tree(seed: u64) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    let wood = [0.36, 0.31, 0.25];
    let pts = [Vec3::ZERO, Vec3::new(0.03, 0.4, 0.0), Vec3::new(-0.02, 0.8, 0.02), Vec3::new(0.0, 1.05, 0.0)];
    tube(&mut m, &pts, &[0.05, 0.04, 0.035, 0.03], 6, wood, bark::SMOOTH, &[0.0, 0.0, 0.05, 0.1], &[0.5, 0.6, 0.6, 0.6], 0.1, seed as u32);
    let crown = Crown { c: Vec3::new(0.0, 1.45, 0.0), r: Vec3::new(0.62, 0.55, 0.62) };
    for k in 0..34 {
        let y = 1.0 - 2.0 * (k as f32 + 0.5) / 34.0;
        let rr = (1.0 - y * y).sqrt();
        let a = k as f32 * 2.399_963;
        let unit = Vec3::new(rr * a.cos(), y, rr * a.sin());
        let c = crown.c + unit * crown.r * rng.range(0.6, 0.95);
        let facing = (unit + Vec3::new(rng.range(-0.3, 0.3), 0.2, rng.range(-0.3, 0.3))).normalize();
        card(&mut m, c, facing, (unit * 0.5 + Vec3::Y).normalize(), 0.5, 0.5, cell::BROADLEAF_B, leaf_tint(&mut rng, 0.1), (0.3, 0.7), Some(&crown));
    }
    let fruit = p(mat::GLOSS_PAINT, [0.85, 0.66, 0.06]);
    for _ in 0..16 {
        let d = Vec3::new(rng.range(-1.0, 1.0), rng.range(-0.7, 0.6), rng.range(-1.0, 1.0)).normalize();
        let q = crown.c + d * crown.r * rng.range(0.85, 1.02);
        m.cuboid(Mat4::from_scale_rotation_translation(Vec3::new(0.04, 0.055, 0.04), Quat::from_rotation_y(rng.f() * TAU), q), Vec3::ONE, &fruit);
    }
    m
}

fn proto_mesh(k: u32) -> (Mesh, bool) {
    match k {
        g::POT_SMALL => (pot(0.1, 0.15, 0.24), true),
        g::POT_LARGE => (pot(0.2, 0.3, 0.5), true),
        g::GERANIUM => (geranium(7101), true),
        g::HERB => (tuft(7102, 4, 0.3, 0.32, 0.1, cell::WEEDS, 0.5), false),
        g::AGAVE => (agave(7103, 22, 0.55), true),
        g::WINDOW_BOX => (window_box(), true),
        g::BOX_FLOWERS => (box_flowers(7104), true),
        g::BOUGAIN_DRAPE => (bougain_drape(7105), true),
        g::IVY_MAT => (ivy_mat(7106), true),
        g::WEEDS => (tuft(7107, 3, 0.22, 0.2, 0.25, cell::WEEDS, 0.45), false),
        g::GRASS_TUFT => (tuft(7108, 3, 0.18, 0.26, 0.3, cell::GRASS, 0.45), false),
        g::AC_UNIT => (ac_unit(), true),
        g::LEMON => (lemon_tree(7109), true),
        // grown in steps: see `populate`
        g::OLIVE => (Mesh::new(), true),
        g::TRAILING => (trailing(7111), true),
        g::CANOPY => (pergola_canopy(7113), true),
        g::VINE => (vine_canopy(7114), true),
        _ => (succulent(7112), true),
    }
}

// ---------------------------------------------------------------------------
// Assemblies (PCG kitbash prefabs)
// ---------------------------------------------------------------------------

fn tr(x: f32, y: f32, z: f32, yaw: f32, s: f32) -> AssemblyTransform {
    AssemblyTransform::from_trs(Vec3::new(x, y, z), Quat::from_rotation_y(yaw), Vec3::splat(s))
}

fn leaf(name: &str, group: u32, t: AssemblyTransform, lod: f32, prob: f32, jyaw: f32, js: [f32; 2]) -> NaniteAssemblyPart {
    let mut p = NaniteAssemblyPart::leaf(name, group, 0, t, lod);
    p.spawn_probability = prob;
    p.jitter_yaw_rad = jyaw;
    p.jitter_scale_range = js;
    p
}

fn sub(name: &str, id: &str, t: AssemblyTransform, prob: f32, jyaw: f32) -> NaniteAssemblyPart {
    let mut p = NaniteAssemblyPart::sub_assembly(name, id, t);
    p.spawn_probability = prob;
    p.jitter_yaw_rad = jyaw;
    p
}

fn prefab(id: &str, lod: f32, parts: Vec<NaniteAssemblyPart>) -> NaniteAssemblyPrefab {
    NaniteAssemblyPrefab { assembly_id: id.into(), default_lod_max_distance: lod, parts }
}

/// The town's dressing catalog: potted plants as reusable sub-assemblies,
/// composed into door steps, balconies, terraces; climbers; props.
pub fn catalog() -> NaniteAssemblyCatalog {
    let mut c = NaniteAssemblyCatalog::new();
    let j = [0.85, 1.15];
    // potted plants (origin at the pot foot)
    c.register(prefab("pot_geranium", 90.0, vec![leaf("pot", g::POT_SMALL, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j), leaf("plant", g::GERANIUM, tr(0.0, 0.2, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_herb", 70.0, vec![leaf("pot", g::POT_SMALL, tr(0.0, 0.0, 0.0, 0.0, 0.9), 0.0, 1.0, PI, j), leaf("plant", g::HERB, tr(0.0, 0.19, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_agave", 110.0, vec![leaf("pot", g::POT_LARGE, tr(0.0, 0.0, 0.0, 0.0, 0.75), 0.0, 1.0, PI, j), leaf("plant", g::AGAVE, tr(0.0, 0.33, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_trailing", 80.0, vec![leaf("pot", g::POT_SMALL, tr(0.0, 0.0, 0.0, 0.0, 1.1), 0.0, 1.0, PI, j), leaf("plant", g::TRAILING, tr(0.0, 0.26, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_succulent", 50.0, vec![leaf("pot", g::POT_SMALL, tr(0.0, 0.0, 0.0, 0.0, 0.7), 0.0, 1.0, PI, j), leaf("plant", g::SUCCULENT, tr(0.0, 0.15, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_lemon", 220.0, vec![leaf("pot", g::POT_LARGE, tr(0.0, 0.0, 0.0, 0.0, 1.25), 0.0, 1.0, PI, [0.95, 1.05]), leaf("tree", g::LEMON, tr(0.0, 0.58, 0.0, 0.0, 0.8), 0.0, 1.0, PI, [0.85, 1.1])]));
    // window box: trough scaled to the window by the anchor, flowers in it
    c.register(prefab("window_box", 90.0, vec![leaf("box", g::WINDOW_BOX, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, 0.0, [1.0, 1.0]), leaf("flowers", g::BOX_FLOWERS, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, 0.0, [0.95, 1.08])]));
    // door step: a cluster of pots on both sides of the door (x = +-1 at the jambs)
    c.register(prefab(
        "doorstep_pots",
        100.0,
        vec![
            sub("l1", "pot_geranium", tr(-0.95, 0.0, 0.25, 0.0, 1.0), 0.85, PI),
            sub("l2", "pot_agave", tr(-1.35, 0.0, 0.35, 0.0, 1.0), 0.45, PI),
            sub("l3", "pot_herb", tr(-0.75, 0.0, 0.5, 0.0, 1.0), 0.5, PI),
            sub("r1", "pot_trailing", tr(0.95, 0.0, 0.25, 0.0, 1.0), 0.6, PI),
            sub("r2", "pot_lemon", tr(1.4, 0.0, 0.45, 0.0, 1.0), 0.3, PI),
            sub("r3", "pot_succulent", tr(0.72, 0.0, 0.45, 0.0, 1.0), 0.5, PI),
        ],
    ));
    c.register(prefab(
        "balcony_pots",
        90.0,
        vec![
            sub("a", "pot_geranium", tr(-0.6, 0.0, 0.5, 0.0, 1.0), 0.9, PI),
            sub("b", "pot_trailing", tr(0.55, 0.0, 0.55, 0.0, 1.0), 0.7, PI),
            sub("c", "pot_herb", tr(0.0, 0.0, 0.35, 0.0, 1.0), 0.4, PI),
        ],
    ));
    c.register(prefab(
        "terrace_garden",
        160.0,
        vec![
            sub("lemon", "pot_lemon", tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.6, PI),
            sub("ag", "pot_agave", tr(1.1, 0.0, 0.3, 0.0, 1.0), 0.7, PI),
            sub("ger", "pot_geranium", tr(-0.9, 0.0, 0.4, 0.0, 1.0), 0.8, PI),
            sub("suc", "pot_succulent", tr(0.5, 0.0, -0.8, 0.0, 1.0), 0.6, PI),
        ],
    ));
    c.register(prefab("bougainvillea", 220.0, vec![leaf("drape", g::BOUGAIN_DRAPE, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, 0.0, [0.9, 1.1])]));
    c.register(prefab("ivy", 160.0, vec![leaf("mat", g::IVY_MAT, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, 0.0, [0.9, 1.1])]));
    c.register(prefab(
        "wall_weeds",
        45.0,
        vec![
            leaf("w", g::WEEDS, tr(0.0, 0.0, 0.06, 0.0, 1.0), 0.0, 0.8, PI, [0.6, 1.2]),
            leaf("g", g::GRASS_TUFT, tr(0.3, 0.0, 0.05, 0.0, 1.0), 0.0, 0.6, PI, [0.6, 1.1]),
            leaf("s", g::SUCCULENT, tr(-0.25, 0.0, 0.08, 0.0, 0.6), 0.0, 0.12, PI, [0.7, 1.2]),
        ],
    ));
    c.register(prefab("ac_unit", 120.0, vec![leaf("ac", g::AC_UNIT, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, 0.0, [1.0, 1.0])]));
    c.register(prefab(
        "courtyard_tree",
        260.0,
        vec![
            leaf("olive", g::OLIVE, tr(0.0, 0.0, 0.0, 0.0, 0.55), 0.0, 1.0, PI, [0.85, 1.15]),
            leaf("w1", g::GRASS_TUFT, tr(0.5, 0.0, 0.2, 0.0, 1.0), 0.0, 0.7, PI, j),
            leaf("w2", g::WEEDS, tr(-0.4, 0.0, -0.3, 0.0, 1.0), 0.0, 0.7, PI, j),
            sub("pot", "pot_agave", tr(1.3, 0.0, 0.6, 0.0, 1.0), 0.4, PI),
        ],
    ));
    c.register(prefab("pergola_canopy", 200.0, vec![leaf("c", g::CANOPY, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, 0.0, [1.0, 1.0])]));
    c.register(prefab("vine_canopy", 200.0, vec![leaf("c", g::VINE, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, 0.0, [1.0, 1.0])]));
    c.register(prefab("big_pot", 220.0, vec![sub("t", "pot_lemon", tr(0.0, 0.0, 0.0, 0.0, 1.0), 1.0, PI)]));
    c
}

/// Expand the anchors through the PCG assembly kitbasher into instanced sets
/// (one per draw group).
pub fn populate(anchors: &[Anchor], opaque: &mut Mesh) -> Vec<InstancedSet> {
    let cat = catalog();
    let placements: Vec<AssemblyScatterPlacement> = anchors
        .iter()
        .filter(|a| a.kind != Kind::Ivy)
        .map(|a| {
            let pt = PcgPoint { position: a.pos, rotation_yaw: a.yaw, scale: a.size, bounds_radius: a.size.max_element(), density: 1.0, steepness: 0.0, biome_tag: "town".into(), seed: a.seed, channels: Default::default() };
            AssemblyScatterPlacement::from_pcg_point(pt, a.kind.id())
        })
        .collect();
    let batch = expand_nanite_assemblies(&placements, &cat, &AssemblyExpansionConfig { max_total_instances: 60_000, ..Default::default() });
    let mut sets = Vec::new();
    for (gid, bucket) in &batch.buckets {
        let (mut mesh, shadow) = proto_mesh(*gid);
        let mut far = Vec::new();
        if *gid == g::OLIVE {
            (mesh, far) = crate::trees::split(crate::trees::grow_one("town_olive"));
        }
        let mut rng = Rng::new(0x70_11fe ^ *gid as u64);
        let instances: Vec<Instance> = bucket
            .instances
            .iter()
            .map(|e| {
                let w = e.world_transform;
                let (yaw, tx, tz) = w.rotation.to_euler(EulerRot::YXZ);
                let k = 1.0 + rng.range(-0.08, 0.08);
                Instance { pos: w.translation, yaw, scale: w.scale, tilt: Vec2::new(tx, tz), tint: [k * (1.0 + rng.range(-0.04, 0.04)), k, k * (1.0 + rng.range(-0.04, 0.04))], phase: rng.f() }
            })
            .collect();
        sets.push(InstancedSet { name: format!("town_pcg_{}", PROTOS[*gid as usize]), mesh, instances, casts_shadow: shadow, far });
    }
    // ivy grows as real stems on the wall with 3D leaf instances
    let ivy: Vec<&Anchor> = anchors.iter().filter(|a| a.kind == Kind::Ivy).collect();
    if !ivy.is_empty() {
        let mut leaves: [Vec<Instance>; 2] = [Vec::new(), Vec::new()];
        for a in ivy {
            grow_ivy(a, opaque, &mut leaves);
        }
        for (k, inst) in leaves.into_iter().enumerate() {
            if !inst.is_empty() {
                sets.push(InstancedSet { name: format!("town_pcg_ivy_leaf_{k}"), mesh: ivy_leaf(k), instances: inst, casts_shadow: true, far: Vec::new() });
            }
        }
    }
    sets
}

/// One ivy leaf, unit size (scaled ~0.05 - 0.12 m by the instance): a short
/// petiole from the stem (origin) out along +Z, then a blade cupped and
/// folded along the midrib, tip toward +Y, mapped onto the atlas ivy leaf.
fn ivy_leaf(variant: usize) -> Mesh {
    let mut m = Mesh::new();
    let (cup, fold, lift) = if variant == 0 { (0.16, 0.22, 0.32) } else { (0.08, 0.12, 0.42) };
    let n = 4usize;
    let base = m.vertices.len() as u32;
    let tint = if variant == 0 { [1.0, 1.0, 1.0] } else { [1.08, 1.12, 0.95] };
    for j in 0..n {
        for i in 0..n {
            let bx = i as f32 / (n - 1) as f32 - 0.5;
            let by = j as f32 / (n - 1) as f32 - 0.5;
            // the joint (atlas uv 0.5, 0.6) sits at local (0, 0, lift)
            let z = lift - cup * (bx * bx + by * by) * 2.0 - fold * bx.abs() + 0.06 * by;
            let p = Vec3::new(bx, by + 0.1, z);
            let nn = Vec3::new(fold * bx.signum() * 0.8 + cup * bx * 2.0, cup * by * 2.0 - 0.06, 1.0).normalize();
            let pa = Paint::new(mat::FOLIAGE, tint).aux(crate::vegetation::cell::IVY as f32).ao(0.85 + 0.15 * (by + 0.5)).wind(0.15);
            m.vertex(p, nn, Vec2::new(bx + 0.5, 0.5 - by), &pa);
        }
    }
    for j in 0..n as u32 - 1 {
        for i in 0..n as u32 - 1 {
            let a = base + j * n as u32 + i;
            m.quad_idx(a, a + 1, a + 1 + n as u32, a + n as u32);
        }
    }
    // petiole
    let pts = [Vec3::ZERO, Vec3::new(0.0, -0.02, lift * 0.55), Vec3::new(0.0, 0.0, lift)];
    tube(&mut m, &pts, &[0.022, 0.018, 0.015], 3, [0.30, 0.34, 0.16], bark::SMOOTH, &[0.0, 0.08, 0.15], &[0.7, 0.8, 0.85], 0.0, 1);
    m
}

/// Grow one ivy plant up a wall from its anchor: a few rooted leaders that
/// wander upward over the wall surface and branch sideways, woody and thick
/// at the foot, thin and leafy at the tips. Stems go into `stems` (world
/// space), leaves are instances that face out of the wall with random roll.
fn grow_ivy(a: &Anchor, stems: &mut Mesh, leaves: &mut [Vec<Instance>; 2]) {
    let mut rng = Rng::new(a.seed ^ 0x1_7EAF);
    let height = a.size.y.max(1.0);
    let half = a.size.x.max(0.4);
    let out = Vec3::new(a.yaw.sin(), 0.0, a.yaw.cos());
    let side = Vec3::Y.cross(out).normalize_or(Vec3::X);
    let to_w = |p: Vec2, z: f32| a.pos + side * p.x + Vec3::Y * p.y + out * z;
    // stems: (points, depth)
    struct Stem {
        pts: Vec<Vec2>,
        depth: u32,
    }
    let mut todo: Vec<(Vec2, f32, f32, u32)> = Vec::new(); // start, angle (0 = up, + = toward +x), length, depth
    let roots = 2 + (rng.next_u64() % 3) as usize;
    for k in 0..roots {
        let x = (k as f32 - (roots - 1) as f32 * 0.5) * 0.12 + rng.range(-0.05, 0.05);
        todo.push((Vec2::new(x, 0.0), rng.range(-0.35, 0.35), height * rng.range(0.7, 1.05), 0));
    }
    let mut done: Vec<Stem> = Vec::new();
    let step = 0.11;
    while let Some((p0, mut ang, len, depth)) = todo.pop() {
        if done.len() > 60 {
            break;
        }
        let mut pts = vec![p0];
        let mut p = p0;
        let mut l = 0.0;
        while l < len {
            ang += rng.range(-0.28, 0.28);
            // phototropism: drift back toward up, more strongly on leaders
            ang *= if depth == 0 { 0.9 } else { 0.97 };
            let w = 0.25 + half * (p.y / (height * 0.55)).min(1.0);
            if p.x.abs() > w {
                ang -= p.x.signum() * 0.35;
            }
            let d = Vec2::new(ang.sin(), ang.cos().max(-0.2));
            p += d * step;
            if p.y > height || p.y < 0.0 {
                break;
            }
            pts.push(p);
            l += step;
            // branch sideways
            if depth < 3 && rng.f() < 0.09 - depth as f32 * 0.02 && p.y > 0.3 {
                let s = if rng.f() < 0.5 { -1.0 } else { 1.0 };
                todo.push((p, ang + s * rng.range(0.6, 1.3), (len - l).min(height * 0.6) * rng.range(0.35, 0.8), depth + 1));
            }
        }
        if pts.len() >= 2 {
            done.push(Stem { pts, depth });
        }
    }
    for st in &done {
        let n = st.pts.len();
        let r0 = match st.depth {
            0 => 0.013,
            1 => 0.007,
            _ => 0.0045,
        };
        let radii: Vec<f32> = (0..n).map(|i| r0 * (1.0 - 0.75 * i as f32 / n as f32) + 0.0015).collect();
        let w: Vec<Vec3> = st.pts.iter().zip(&radii).map(|(p, r)| to_w(*p, 0.008 + r)).collect();
        let ao: Vec<f32> = st.pts.iter().map(|p| 0.55 + 0.35 * (p.y / height).min(1.0)).collect();
        // the tube takes every other growth step (leaves still follow every step)
        let keep: Vec<usize> = (0..n).filter(|i| i % 2 == 0 || *i == n - 1).collect();
        let pick = |v: &[f32]| keep.iter().map(|i| v[*i]).collect::<Vec<f32>>();
        let wk: Vec<Vec3> = keep.iter().map(|i| w[*i]).collect();
        tube(stems, &wk, &pick(&radii), 3, [0.36, 0.30, 0.24], bark::SMOOTH, &vec![0.0; keep.len()], &pick(&ao), 0.15, a.seed as u32);
        // leaves along the stem, alternate sides, bigger and denser low down
        let mut acc = rng.range(0.0, 0.05);
        let mut alt = 1.0f32;
        for i in 1..n {
            let seg = st.pts[i] - st.pts[i - 1];
            let sl = seg.length();
            let dir = seg / sl.max(1e-5);
            let mut t = acc;
            while t < sl {
                let p = st.pts[i - 1] + dir * t;
                let age = 1.0 - (p.y / height).min(1.0);
                let perp = Vec2::new(-dir.y, dir.x) * alt * 0.018;
                alt = -alt;
                let q = to_w(p + perp, 0.012);
                let sc = rng.range(0.075, 0.115) + 0.05 * age * rng.f();
                // facing out of the wall, a little toward the sky, random roll
                let mut inst = Instance::new(q, a.yaw + rng.range(-0.35, 0.35), sc);
                inst.tilt = Vec2::new(rng.range(-0.55, 0.25), rng.range(-1.2, 1.2) + if rng.f() < 0.25 { std::f32::consts::PI * 0.8 } else { 0.0 });
                let k = 0.82 + 0.3 * rng.f() - 0.12 * age;
                inst.tint = [k * rng.range(0.95, 1.08), k, k * rng.range(0.9, 1.05)];
                inst.phase = rng.f();
                leaves[(rng.next_u64() % 2) as usize].push(inst);
                t += rng.range(0.055, 0.1) * (0.8 + 0.4 * (1.0 - age));
            }
            acc = t - sl;
        }
    }
}

/// A laundry line strung between two walls across a lane: a sagging cord
/// with clothes pegged on it (opaque static geometry; clothes sway in wind).
pub fn laundry_line(m: &mut Mesh, a: Vec3, b: Vec3, seed: u64) {
    let mut rng = Rng::new(seed);
    let len = a.distance(b);
    let sag = 0.06 * len + 0.08;
    let n = 12;
    let along = (b - a).normalize_or_zero();
    let side = along.cross(Vec3::Y).normalize_or(Vec3::X);
    let pt = |t: f32| a + (b - a) * t - Vec3::Y * sag * 4.0 * t * (1.0 - t);
    let cord = p(mat::FABRIC, [0.32, 0.31, 0.29]);
    for i in 0..n {
        let (p0, p1) = (pt(i as f32 / n as f32), pt((i + 1) as f32 / n as f32));
        let up = Vec3::Y * 0.009;
        let s = side * 0.009;
        m.quad([p0 - up, p1 - up, p1 + up, p0 + up], [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y], &cord);
        m.quad([p0 - s, p1 - s, p1 + s, p0 + s], [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y], &cord);
    }
    // wall hooks
    let iron = p(mat::IRON, [0.05, 0.05, 0.05]);
    for e in [a, b] {
        m.cuboid(Mat4::from_translation(e), Vec3::splat(0.025), &iron);
    }
    let dyes: [[f32; 3]; 9] = [[0.92, 0.92, 0.9], [0.9, 0.9, 0.88], [0.2, 0.3, 0.55], [0.75, 0.2, 0.18], [0.95, 0.85, 0.4], [0.35, 0.55, 0.4], [0.85, 0.55, 0.6], [0.3, 0.3, 0.32], [0.55, 0.7, 0.85]];
    let mut t = rng.range(0.06, 0.15);
    while t < 0.9 {
        // garment outline in (along, down) metres, hung from the cord at t
        let kind = rng.next_u64() % 4;
        let (w, shapes): (f32, Vec<Vec<[f32; 2]>>) = match kind {
            0 => {
                // towel / sheet
                let w = rng.range(0.45, 0.9);
                let h = rng.range(0.5, 1.0);
                (w, vec![vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h * rng.range(0.95, 1.05)]]])
            }
            1 => {
                // T-shirt: body + sleeves
                let w = rng.range(0.42, 0.55);
                let h = rng.range(0.55, 0.7);
                let sl = 0.16;
                (w, vec![
                    vec![[sl * 0.6, 0.0], [w - sl * 0.6, 0.0], [w - sl * 0.6, h], [sl * 0.6, h]],
                    vec![[sl * 0.6, 0.0], [sl * 0.6, 0.22], [0.0, 0.26], [0.0, 0.08]],
                    vec![[w - sl * 0.6, 0.0], [w, 0.08], [w, 0.26], [w - sl * 0.6, 0.22]],
                ])
            }
            2 => {
                // trousers: waistband and two legs
                let w = rng.range(0.38, 0.46);
                let h = rng.range(0.8, 1.0);
                let g = 0.04;
                (w, vec![
                    vec![[0.0, 0.0], [w, 0.0], [w, 0.28], [0.0, 0.28]],
                    vec![[0.0, 0.28], [0.5 * w - g, 0.28], [0.5 * w - g * 0.5, h], [0.02, h]],
                    vec![[0.5 * w + g, 0.28], [w, 0.28], [w - 0.02, h], [0.5 * w + g * 0.5, h]],
                ])
            }
            _ => {
                // small items: socks / pillow case
                let w = rng.range(0.14, 0.4);
                let h = rng.range(0.25, 0.45);
                (w, vec![vec![[0.0, 0.0], [w, 0.0], [w * 0.9, h], [w * 0.1, h]]])
            }
        };
        let t1 = (t + w / len).min(0.96);
        let (p0, p1) = (pt(t), pt(t1));
        let along_c = (p1 - p0).normalize_or(along);
        let c = *rng.pick(&dyes);
        let cloth = p(mat::FABRIC, c);
        let flare = side * rng.range(-0.05, 0.05);
        let to_world = |q: [f32; 2]| {
            let k = q[1] / 1.0;
            p0 + along_c * q[0] - Vec3::Y * q[1] + flare * k
        };
        for poly in shapes {
            let base = m.vertices.len() as u32;
            for q in &poly {
                let mut pp = cloth;
                pp.wind = (q[1] * 0.5).min(0.4);
                pp.ao = 1.0 - 0.15 * q[1];
                m.vertex(to_world(*q), side, Vec2::new(q[0], q[1]), &pp);
            }
            for i in 1..poly.len() as u32 - 1 {
                m.tri(base, base + i, base + i + 1);
            }
        }
        // pegs
        for x in [0.03, w - 0.03] {
            m.cuboid(Mat4::from_translation(p0 + along_c * x), Vec3::new(0.008, 0.03, 0.008), &p(mat::WOOD_PLANK, [0.7, 0.6, 0.45]));
        }
        t = t1 + rng.range(0.01, 0.12) / len.max(1.0) * 4.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assemblies_expand_into_instanced_sets() {
        let mut anchors = Vec::new();
        for (i, k) in [Kind::WindowBox, Kind::Doorstep, Kind::Balcony, Kind::Bougainvillea, Kind::Ivy, Kind::WallWeeds, Kind::AcUnit, Kind::Terrace, Kind::Courtyard, Kind::BigPot, Kind::PergolaTop, Kind::VineTop].into_iter().enumerate() {
            for j in 0..20 {
                anchors.push(Anchor::new(k, Vec3::new(i as f32 * 10.0, 50.0, j as f32 * 5.0), Vec3::Z, Vec3::ONE, (i * 100 + j) as u64));
            }
        }
        let sets = populate(&anchors, &mut Mesh::new());
        let total: usize = sets.iter().map(|s| s.instances.len()).sum();
        assert!(sets.len() >= 12, "draw groups {}", sets.len());
        assert!(total > 300, "instances {total}");
        for s in &sets {
            assert!(!s.mesh.indices.is_empty(), "{} has geometry", s.name);
            for i in &s.instances {
                assert!(i.pos.is_finite() && i.scale.min_element() > 0.0);
            }
        }
        // deterministic
        let again = populate(&anchors, &mut Mesh::new());
        assert_eq!(again.iter().map(|s| s.instances.len()).sum::<usize>(), total);
    }

    #[test]
    fn yaw_round_trips_through_the_assembly_transform() {
        let a = Anchor::new(Kind::AcUnit, Vec3::new(1.0, 2.0, 3.0), Vec3::new(1.0, 0.0, 0.0), Vec3::ONE, 9);
        let sets = populate(&[a], &mut Mesh::new());
        let i = sets[0].instances[0];
        let fwd = i.matrix().transform_vector3(Vec3::Z);
        assert!((fwd - Vec3::X).length() < 1e-3, "{fwd:?}");
    }
}
