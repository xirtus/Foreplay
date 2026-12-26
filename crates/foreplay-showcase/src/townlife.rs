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
use crate::play::combat::guns::lit;
use crate::town_plants;
use crate::trees::{Steps, grow_one, split};
use crate::vegetation::{bark, tube};
use bevy_math::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3};
use foreplay_core::{expand_nanite_assemblies, AssemblyExpansionConfig, AssemblyScatterPlacement, AssemblyTransform, NaniteAssemblyCatalog, NaniteAssemblyPart, NaniteAssemblyPrefab, PcgPoint};
use foreplay_armory::finds::{Find, find};
use foreplay_armory::laundry::{PEGGED, Wash, cord, hook, peg, wash};
use foreplay_riviera::pot::{made, open, Pot};
use std::f32::consts::PI;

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
    /// A washing line; `size` goes from one end to the other.
    Laundry,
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
            Kind::Laundry => "laundry",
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
    pub const WEEDS: u32 = 9;
    pub const GRASS_TUFT: u32 = 10;
    pub const AC_UNIT: u32 = 11;
    pub const LEMON: u32 = 12;
    pub const OLIVE: u32 = 13;
    pub const TRAILING: u32 = 14;
    pub const SUCCULENT: u32 = 15;
    pub const CANOPY: u32 = 16;
    pub const VINE: u32 = 17;
    pub const POT_BELLY: u32 = 18;
    pub const JAR: u32 = 19;
}

const PROTOS: [&str; 20] = [
    "pot_small", "pot_large", "geranium", "herb", "agave", "window_box", "box_flowers", "bougainvillea", "ivy", "wall_weeds", "grass_tuft", "ac_unit", "lemon_tree", "olive_tree", "trailing_geranium", "succulent", "pergola_canopy", "vine_canopy", "pot_belly", "oil_jar",
];

fn p(m: u32, rgb: [f32; 3]) -> Paint {
    Paint::new(m, rgb)
}

/// A clay pot of the riviera set with its earth, foot at the origin, finer from near.
fn pot(what: Pot, seed: u64) -> Steps {
    let clay = p(mat::TERRACOTTA, [0.78, 0.40, 0.24]);
    let soil = p(mat::CONCRETE, [0.115, 0.080, 0.055]);
    // the jar is empty and dark inside
    let soil = if what == Pot::Jar { p(mat::CONCRETE, [0.02, 0.017, 0.015]) } else { soil };
    let far = if matches!(what, Pot::Garland | Pot::Jar) { [0.0, 11.0, 45.0] } else { [0.0, 6.0, 26.0] };
    far.into_iter()
        .enumerate()
        .map(|(step, from)| {
            let (body, earth) = made(what, step, seed);
            let mut m = Mesh::new();
            for (part, paint, dark) in [(body, clay, 1.0), (earth, soil, 0.8)] {
                let first = m.vertices.len() as u32;
                for v in &part.vertices {
                    m.vertex(v.pos.into(), v.normal.into(), v.uv.into(), &paint.ao(dark * open(what, v.pos, v.normal)));
                }
                m.indices.extend(part.indices.iter().map(|i| i + first));
            }
            (from, m)
        })
        .collect()
}

/// The outer half of an air conditioner on its brackets.
fn ac_unit() -> Steps {
    let at = [0.0, 9.0, 34.0].into_iter().enumerate();
    at.map(|(step, from)| (from, lit(find(Find::Cooler, 7125, step)))).collect()
}

/// The meshes of a draw group from near to far, and whether it throws a shadow.
fn proto_steps(k: u32) -> (Steps, bool) {
    match k {
        g::POT_SMALL => (pot(Pot::Flower, 7120), true),
        g::POT_LARGE => (pot(Pot::Garland, 7121), true),
        g::GERANIUM => (town_plants::geranium(7101), true),
        g::HERB => (town_plants::herb(7102), false),
        g::AGAVE => (town_plants::agave(7103), true),
        g::WINDOW_BOX => (pot(Pot::Trough, 7122), true),
        g::BOX_FLOWERS => (town_plants::box_flowers(7104), true),
        g::BOUGAIN_DRAPE => (town_plants::bougain_drape(7105), true),
        g::WEEDS => (grow_one("town_weeds"), false),
        g::GRASS_TUFT => (grow_one("town_grass"), false),
        g::AC_UNIT => (ac_unit(), true),
        g::LEMON => (town_plants::lemon_tree(7109), true),
        g::OLIVE => (grow_one("town_olive"), true),
        g::TRAILING => (town_plants::trailing(7111), true),
        g::CANOPY => (town_plants::pergola_canopy(7113), true),
        g::POT_BELLY => (pot(Pot::Belly, 7123), true),
        g::JAR => (pot(Pot::Jar, 7124), true),
        g::VINE => (town_plants::vine_canopy(7114), true),
        _ => (town_plants::succulent(7112), true),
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
    c.register(prefab("pot_herb", 70.0, vec![leaf("pot", g::POT_BELLY, tr(0.0, 0.0, 0.0, 0.0, 0.9), 0.0, 1.0, PI, j), leaf("plant", g::HERB, tr(0.0, 0.19, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_agave", 110.0, vec![leaf("pot", g::POT_LARGE, tr(0.0, 0.0, 0.0, 0.0, 0.75), 0.0, 1.0, PI, j), leaf("plant", g::AGAVE, tr(0.0, 0.33, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_trailing", 80.0, vec![leaf("pot", g::POT_SMALL, tr(0.0, 0.0, 0.0, 0.0, 1.1), 0.0, 1.0, PI, j), leaf("plant", g::TRAILING, tr(0.0, 0.26, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_succulent", 50.0, vec![leaf("pot", g::POT_BELLY, tr(0.0, 0.0, 0.0, 0.0, 0.7), 0.0, 1.0, PI, j), leaf("plant", g::SUCCULENT, tr(0.0, 0.15, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
    c.register(prefab("pot_lemon", 220.0, vec![leaf("pot", g::POT_LARGE, tr(0.0, 0.0, 0.0, 0.0, 1.25), 0.0, 1.0, PI, [0.95, 1.05]), leaf("tree", g::LEMON, tr(0.0, 0.58, 0.0, 0.0, 0.8), 0.0, 1.0, PI, [0.85, 1.1])]));
    c.register(prefab("oil_jar", 140.0, vec![leaf("jar", g::JAR, tr(0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 1.0, PI, j)]));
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
            sub("l4", "oil_jar", tr(-1.75, 0.0, 0.3, 0.0, 1.0), 0.16, PI),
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
        .filter(|a| !matches!(a.kind, Kind::Ivy | Kind::Laundry))
        .map(|a| {
            let pt = PcgPoint { position: a.pos, rotation_yaw: a.yaw, scale: a.size, bounds_radius: a.size.max_element(), density: 1.0, steepness: 0.0, biome_tag: "town".into(), seed: a.seed, channels: Default::default() };
            AssemblyScatterPlacement::from_pcg_point(pt, a.kind.id())
        })
        .collect();
    let batch = expand_nanite_assemblies(&placements, &cat, &AssemblyExpansionConfig { max_total_instances: 60_000, ..Default::default() });
    let mut sets = Vec::new();
    for (gid, bucket) in &batch.buckets {
        let (steps, shadow) = proto_steps(*gid);
        let (mesh, far) = split(steps);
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
        sets.push(InstancedSet { name: format!("town_pcg_{}", PROTOS[*gid as usize]), mesh, instances, casts_shadow: shadow, far, ..InstancedSet::default() });
    }
    let lines: Vec<&Anchor> = anchors.iter().filter(|a| a.kind == Kind::Laundry).collect();
    if !lines.is_empty() {
        sets.extend(laundry(&lines, opaque));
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
                let (mesh, far) = split(town_plants::ivy_leaf(k == 1));
                sets.push(InstancedSet { name: format!("town_pcg_ivy_leaf_{k}"), mesh, instances: inst, casts_shadow: true, far, ..InstancedSet::default() });
            }
        }
    }
    sets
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

/// Metres from which the next lighter step of the washing is drawn.
const WASH_STEPS: [f32; 3] = [0.0, 9.0, 30.0];

/// Washing lines strung between two walls across a lane: sagging cords, which go into `opaque`, and
/// the washing pegged to them. White as made; every piece hung out has a dye of its own.
fn laundry(lines: &[&Anchor], opaque: &mut Mesh) -> Vec<InstancedSet> {
    // a towel comes plain or with woven bands
    let kinds = [(Wash::Shirt, false), (Wash::Trousers, false), (Wash::Socks, false), (Wash::Towel, false), (Wash::Towel, true)];
    let mut sets = Vec::new();
    let mut wides = Vec::new();
    for (n, (what, bands)) in kinds.into_iter().enumerate() {
        for k in 0..3 {
            let seed = 7130 + 3 * n as u64 + k;
            let steps = WASH_STEPS.into_iter().enumerate().map(|(step, from)| {
                let mut m = lit(wash(what, seed, step).0);
                for v in &mut m.vertices {
                    // pegged at the top, free at the foot
                    v.wind = (-v.pos[1] * 0.5).clamp(0.0, 0.4);
                    // the uv runs down the cloth
                    let band = bands && ((0.10..0.19).contains(&v.uv[1]) || (0.24..0.29).contains(&v.uv[1]));
                    v.color[..3].fill(if band { 0.42 } else { 1.0 });
                }
                (from, m)
            });
            let (mesh, far) = split(steps.collect());
            wides.push(wash(what, seed, 2).1 as f32);
            sets.push(InstancedSet { name: format!("laundry_{what:?}_{n}{k}").to_lowercase(), mesh, casts_shadow: true, far, ..InstancedSet::default() });
        }
    }
    let mut pegs = Vec::new();
    let hook = lit(hook());
    let dyes: [[f32; 3]; 10] = [[0.80, 0.80, 0.77], [0.74, 0.73, 0.68], [0.085, 0.120, 0.210], [0.330, 0.085, 0.065], [0.560, 0.400, 0.150], [0.115, 0.185, 0.125], [0.480, 0.270, 0.250], [0.060, 0.062, 0.068], [0.250, 0.350, 0.440], [0.450, 0.360, 0.250]];
    for l in lines {
        let (a, b) = (l.pos, l.pos + l.size);
        let mut rng = Rng::new(l.seed);
        let len = a.distance(b);
        let sag = 0.06 * len + 0.08;
        let along = (b - a).normalize_or_zero();
        let side = along.cross(Vec3::Y).normalize_or(Vec3::X);
        let pt = |t: f32| a + (b - a) * t - Vec3::Y * sag * 4.0 * t * (1.0 - t);
        let line = cord(&(0..=12).map(|i| pt(i as f32 / 12.0).as_dvec3()).collect::<Vec<_>>());
        let first = opaque.vertices.len() as u32;
        for v in &line.vertices {
            opaque.vertex(v.pos.into(), v.normal.into(), v.uv.into(), &p(mat::FABRIC, [0.32, 0.31, 0.29]));
        }
        opaque.indices.extend(line.indices.iter().map(|i| i + first));
        for (end, out) in [(a, along), (b, -along)] {
            let out = Vec3::new(out.x, 0.0, out.z).normalize_or(Vec3::Z);
            opaque.append(&hook, Mat4::from_rotation_translation(Quat::from_rotation_y(out.x.atan2(out.z)), end - out * 0.05));
        }
        let mut t = rng.range(0.06, 0.15);
        loop {
            let n = (rng.next_u64() % sets.len() as u64) as usize;
            let wide = wides[n];
            let t1 = t + wide / len.max(0.1);
            if t1 > 0.94 {
                break;
            }
            let (p0, p1) = (pt(t), pt(t1));
            // its frame: x along the line, y up, now and then the other way round
            let x = (p1 - p0).normalize_or(along);
            let z = side * if rng.f() < 0.5 { 1.0 } else { -1.0 };
            let (from, x) = if x.cross(Vec3::Y).dot(z) > 0.0 { (p0, x) } else { (p1, -x) };
            let turn = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z));
            let (yaw, tx, tz) = turn.to_euler(EulerRot::YXZ);
            let hung = |pos: Vec3, tint: [f32; 3], phase: f32| Instance { pos, yaw, scale: Vec3::ONE, tilt: Vec2::new(tx, tz), tint, phase };
            sets[n].instances.push(hung(from, *rng.pick(&dyes), rng.f()));
            pegs.extend([PEGGED as f32, wide - PEGGED as f32].map(|k| hung(from + x * k, [1.0; 3], 0.0)));
            t = t1 + rng.range(0.03, 0.16) / len.max(1.0) * 2.0;
        }
    }
    sets.push(InstancedSet { name: "laundry_peg".into(), mesh: lit(peg(0)), instances: pegs, casts_shadow: false, far: vec![(6.0, lit(peg(1)))], ..InstancedSet::default() });
    sets.retain(|s| !s.instances.is_empty());
    sets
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
