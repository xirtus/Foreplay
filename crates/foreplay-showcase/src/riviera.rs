// SPDX-License-Identifier: GPL-3.0-only
//! What stands in the harbour and in the hill town, by its role.
//!
//! `data/riviera.json` names a builder from Bouquet's shelf and its settings for every role, such
//! as "harbour.fountain". The level code only says where a role stands. So a newer builder or
//! other settings take over by changing one line there, and nothing is modelled in this crate.

use crate::mesh::{Mesh, Paint, mat};
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_bouquet::{Ask, Grown, Pick, SettingKind, Settings, Shelf, Value};
use foreplay_riviera::bake::{Baked, Care, bake, bake_with};
use foreplay_riviera::church::Structure;
use foreplay_riviera::house::{House, Opening};
use foreplay_riviera::kinds::{CLEAR, DECK, EDGE, GLOW, ICE, LAMP, PANE, SIGNAL, house_spec, plain_colour};
use foreplay_riviera::street::{StreetSpec, Thing};
use foreplay_riviera::{BuildingModel, Fountain, Stuff};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::TAU;
use std::sync::{Arc, LazyLock, Mutex};

/// How far a piece can shade another, in metres.
const SHADE_REACH: f32 = 1.2;

#[derive(Clone, Debug, Deserialize)]
struct Role {
    seed: u64,
    pick: Pick,
}

static ROLES: LazyLock<BTreeMap<String, Role>> = LazyLock::new(|| serde_json::from_str(include_str!("../data/riviera.json")).expect("data/riviera.json"));

/// The builders this level can name.
static SHELF: LazyLock<Shelf> = LazyLock::new(|| {
    let mut s = Shelf::default();
    foreplay_riviera::kinds::stock(&mut s);
    s
});

/// A role grown and made ready for the renderer, foot on the origin and front along +z.
#[derive(Clone, Debug, Default)]
pub struct Ready {
    pub solid: Mesh,
    /// Water and clear glass, for the transparent pass.
    pub water: Mesh,
    /// Planes of tiled roof.
    pub roofs: Vec<Vec<Vec3>>,
    /// Radius of the ground it takes.
    pub foot: f32,
    /// Height of the eaves, for the streaks on plaster.
    pub eave: f32,
    /// Stands on walls of its own, so its plaster gets damp from their foot, not from its floor.
    pub raised: bool,
}

static KEPT: LazyLock<Mutex<HashMap<String, Arc<Ready>>>> = LazyLock::new(Mutex::default);

/// Placement copies each role into the destination mesh. Drop prototypes used only by the
/// finished batch before assembling the island. Retain anything still held by another caller.
pub(crate) fn release_unused() {
    let Ok(mut kept) = KEPT.lock() else { return };
    let (mut count, mut bytes) = (0, 0);
    kept.retain(|_, ready| {
        if Arc::strong_count(ready) > 1 {
            return true;
        }
        count += 1;
        for mesh in [&ready.solid, &ready.water] {
            bytes += std::mem::size_of_val(mesh.vertices.as_slice()) + std::mem::size_of_val(mesh.indices.as_slice());
        }
        false
    });
    drop(kept);
    if count > 0 {
        crate::load_log::note(&format!("[riviera] released {count} prototypes ({bytes} mesh bytes)"));
    }
}

/// Grows a role; the second time it is only looked up.
#[must_use]
pub fn ready(role: &str) -> Arc<Ready> {
    ready_with(role, &[])
}

/// The same with settings that only the level knows, such as how wide a river is. "seed" makes
/// another one of the same sort.
///
/// # Panics
/// When the data file names a role, kind or setting that does not exist: the tests grow them all.
#[must_use]
pub fn ready_with(role: &str, own: &[(&str, f32)]) -> Arc<Ready> {
    let key = format!("{role} {own:?}");
    if let Some(r) = KEPT.lock().unwrap().get(&key) {
        return r.clone();
    }
    let out = Arc::new(fresh(role, own));
    KEPT.lock().unwrap().insert(key, out.clone());
    out
}

/// Grows it, whether or not it is known already.
pub(crate) fn fresh(role: &str, own: &[(&str, f32)]) -> Ready {
    let t = std::time::Instant::now();
    let r = ROLES.get(role).unwrap_or_else(|| panic!("no role {role} in data/riviera.json"));
    let kind = SHELF.get(&r.pick.kind).unwrap_or_else(|| panic!("no builder {}", r.pick.kind));
    let more = own.iter().find(|(k, _)| *k == "seed").map_or(0, |(_, v)| *v as u64);
    let mut settings = r.pick.settings.clone();
    settings.0.extend(own.iter().filter(|(k, _)| *k != "seed").map(|(k, v)| {
        // a level says 1 or 0 for a switch
        let switch = kind.settings().iter().any(|s| s.key == *k && matches!(s.kind, SettingKind::Switch { .. }));
        ((*k).into(), if switch { Value::Switch(*v > 0.5) } else { Value::Number(*v) })
    }));
    let grown = kind.grow(&Ask::new(&settings, r.seed + more)).unwrap_or_else(|e| panic!("{role}: {e}"));
    let out = dress(grown);
    crate::load_log::note(&format!("[riviera] {role}: {} triangles in {:?}", out.solid.triangle_count(), t.elapsed()));
    out
}

/// Tiles of what is no house.
const TILE: [f32; 3] = [0.95, 0.88, 0.82];

/// One of a few alike things that differ a little, chosen by `seed`, as a prop of the street.
pub fn prop(solid: &mut Mesh, role: &str, own: &[(&str, f32)], seed: u64, at: Vec3, yaw: f32) {
    let mut own = own.to_vec();
    own.push(("seed", (seed % 5) as f32));
    place_with(solid, &mut Mesh::new(), role, &own, at, yaw);
}

/// The chairs of a café table that [`prop`] puts at `at`: their places in the world, and the way
/// whoever sits there looks.
pub fn cafe_chairs(role: &str, seed: u64, at: Vec3, yaw: f32) -> Vec<(Vec3, f32)> {
    let spec = StreetSpec { seed: ROLES[role].seed + seed % 5, ..StreetSpec::new(Thing::ShadedCafe) };
    let turn = bevy_math::Quat::from_rotation_y(yaw);
    foreplay_riviera::street::cafe_chairs(&spec).iter().map(|c| (at + turn * c.at.as_vec3(), yaw + c.yaw as f32)).collect()
}

/// Puts one of a few alike small things on sloping ground, whose upward side is `up`.
pub fn lay_down(solid: &mut Mesh, role: &str, seed: u64, at: Vec3, up: Vec3, yaw: f32) {
    let r = ready_with(role, &[("seed", (seed % 5) as f32)]);
    let turn = bevy_math::Quat::from_rotation_arc(Vec3::Y, up.normalize()) * bevy_math::Quat::from_rotation_y(yaw);
    solid.append(&r.solid, Mat4::from_rotation_translation(turn, at));
}

/// The foot (as plaster's `aux` has it) of a wall that is painted every spring: the damp is far
/// under it, and of the levels there it is the one whose throw (`wall_heights` in scene.wgsl)
/// lets least plaster fall.
fn painted(foot: f32) -> f32 {
    let throw = |step: f32| {
        let f = |v: f32| (v * 0.1031).rem_euclid(1.0);
        let q = Vec3::new(f(step), f(17.0), f(step));
        let q = q + q.dot(Vec3::new(q.y, q.z, q.x) + 33.33);
        ((q.x + q.y) * q.z).rem_euclid(1.0)
    };
    let low = ((foot - 2.0) * 64.0).floor();
    let step = (0..40).map(|i| low - i as f32).min_by(|a, b| throw(*a).total_cmp(&throw(*b))).unwrap_or(low);
    (step + 0.5) / 64.0 + 1000.0
}

/// [`place`] for a house that is looked after: whole plaster, freshly painted.
pub fn place_kept(solid: &mut Mesh, water: &mut Mesh, role: &str, at: Vec3, yaw: f32) -> f32 {
    let first = solid.vertices.len();
    let foot = place(solid, water, role, at, yaw);
    let damp = painted(at.y);
    for v in &mut solid.vertices[first..] {
        if v.mat == mat::PLASTER {
            v.aux = damp;
        }
        // white rooms throw the light about
        v.ao = v.ao.max(0.35 + 0.65 * v.ao);
    }
    foot
}

/// Bends a role along a way: `way` tells where a point goes, and how far it is turned there.
/// Stone with its foot under `wet` stands in water.
pub fn bend(solid: &mut Mesh, role: &str, own: &[(&str, f32)], wet: f32, way: impl Fn(Vec3) -> (Vec3, f32)) {
    let r = ready_with(role, own);
    let first = solid.vertices.len();
    solid.append(&r.solid, Mat4::IDENTITY);
    // limewash on the ground is painted every spring
    let damp = painted(wet);
    for v in &mut solid.vertices[first..] {
        let (p, yaw) = way(Vec3::from(v.pos));
        v.pos = p.to_array();
        v.normal = (bevy_math::Quat::from_rotation_y(yaw) * Vec3::from(v.normal)).to_array();
        if v.mat == mat::WORN_STONE {
            // worn stone wants to know where the ground is
            v.color[3] = if v.normal[1] > 0.7 { p.y } else { wet };
            if v.normal[1] > 0.7 {
                underfoot(v);
            }
        } else if v.mat == mat::PLASTER {
            v.aux = damp;
            v.color[3] = p.y + 4.0;
        }
    }
}

/// Worn stone that lies flat to walk on is sawn and honed, not carved.
fn underfoot(v: &mut crate::mesh::Vertex) {
    v.mat = mat::FLAGSTONE;
    v.aux += 1.0;
    v.color[3] = 1.0;
}

/// Puts a role at a place, its front turned by `yaw` about the vertical.
pub fn place(solid: &mut Mesh, water: &mut Mesh, role: &str, at: Vec3, yaw: f32) -> f32 {
    place_with(solid, water, role, &[], at, yaw)
}

/// [`place`] with settings that only the level knows.
pub fn place_with(solid: &mut Mesh, water: &mut Mesh, role: &str, own: &[(&str, f32)], at: Vec3, yaw: f32) -> f32 {
    let r = ready_with(role, own);
    place_prepared(solid, water, &r, own, at, yaw)
}

/// Place an already baked role using the original wear and roof-face rules.
/// Unique procedural lots can drop their prototype as soon as it is placed.
pub(crate) fn place_prepared(solid: &mut Mesh, water: &mut Mesh, r: &Ready, own: &[(&str, f32)], at: Vec3, yaw: f32) -> f32 {
    let xf = Mat4::from_translation(at) * Mat4::from_rotation_y(yaw);
    let first = solid.vertices.len();
    solid.append(&r.solid, xf);
    // worn stone wants to know where the ground is: before a town wall it lies lower
    let drop = own.iter().find(|(k, _)| *k == "drop").map_or(0.0, |(_, v)| *v);
    let field = xf.transform_vector3(Vec3::Z);
    let sunk = own.iter().find(|(k, _)| *k == "sunk").map_or(0.0, |(_, v)| *v);
    let foot = if r.raised { at.y - (sunk - 0.3).max(0.0) } else { at.y };
    for v in &mut solid.vertices[first..] {
        if v.mat == mat::WORN_STONE {
            v.color[3] = if (Vec3::from(v.pos) - at).dot(field) > 0.0 { at.y - drop } else { at.y };
        } else if v.mat == mat::PLASTER {
            v.aux = foot + 1000.0;
            v.color[3] = at.y + r.eave;
        }
    }
    water.append(&r.water, xf);
    for r in &r.roofs {
        let line: Vec<Vec3> = r.iter().map(|p| xf.transform_point3(*p)).collect();
        crate::rooftile::record(&line, TILE);
    }
    r.foot
}

fn dress(mut g: Grown) -> Ready {
    let mut out = Ready { foot: g.foot, ..Ready::default() };
    let Some(native) = g.native.take() else { return out };
    // The level uses the native builder result. Release Bouquet's preview meshes before
    // allocating the full-resolution light bake and take ownership of unshared models.
    drop(g);
    if let Some(f) = native.downcast_ref::<Fountain>() {
        out.solid = solid(bake(&f.model, SHADE_REACH));
        pour(&mut out.water, f);
    } else if native.is::<BuildingModel>() {
        let mut up = Arc::unwrap_or_clone(native.downcast::<BuildingModel>().expect("building model"));
        // what hangs from its height 0 has no ground there to shade it
        let hangs = up.bounds().is_some_and(|(lo, hi)| lo.y < -0.3 && hi.y < 0.5);
        let lift = if hangs { 8.0 } else { 0.0 };
        up.pieces.iter_mut().for_each(|p| p.m[1][3] += lift);
        let mut b = bake_with(&up, Care { reach: 0.6, rays: 40, alike: false });
        b.points.iter_mut().for_each(|p| p.pos.y -= lift);
        // thin iron often starts and ends inside something else, but is seen between
        b.drop_where(|t| t.iter().all(|p| p.open < 0.01 && !matches!(p.stuff, Stuff::CastIron | Stuff::WroughtIron | Stuff::Bronze)));
        panes(&mut b, &mut out.water);
        out.solid = solid(b);
        out.eave = out.solid.vertices.iter().filter(|v| v.mat == mat::PLASTER).map(|v| v.pos[1]).fold(0.0, f32::max);
        out.raised = true;
    } else if let Some(c) = native.downcast_ref::<Structure>() {
        let mut b = c.baked();
        panes(&mut b, &mut out.water);
        out.solid = solid(b);
        // cleaner and paler stone than the fountains in their spray
        for v in out.solid.vertices.iter_mut().filter(|v| v.mat == mat::WORN_STONE && v.color[0] > 0.3) {
            v.color = [v.color[0] * 1.28, v.color[1] * 1.32, v.color[2] * 1.36, v.color[3]];
        }
        out.eave = c.eave as f32;
        out.roofs = c.roofs.iter().map(|r| r.iter().map(|p| p.as_vec3()).collect()).collect();
    }
    out
}

/// Clear panes go with the water, to be drawn over what stands behind them.
fn panes(b: &mut Baked, water: &mut Mesh) {
    let mut panes = Vec::new();
    let clear = |p: &foreplay_riviera::bake::Point| p.stuff == Stuff::Glass && p.tint >= CLEAR;
    b.indices = b.indices.chunks_exact(3).filter(|t| { let pane = clear(&b.points[t[0] as usize]); if pane { panes.extend_from_slice(t); } !pane }).flatten().copied().collect();
    let paint = Paint { color: [0.85, 0.9, 0.9, 1.0], mat: mat::GLASS_CLEAR, aux: 0.0, wind: 0.0, ao: 1.0 };
    for i in panes {
        let p = &b.points[i as usize];
        // what the glass shader calls them: a wall of panes, a floor of them, a ring or blade
        let aux = if p.tint == PANE { 1.05 } else if p.tint == DECK { 1.2 } else if p.tint == EDGE { 1.4 } else { 0.0 };
        let v = water.vertex(p.pos, p.normal, p.uv, &paint.aux(aux));
        water.indices.push(v);
    }
}

fn solid(b: Baked) -> Mesh {
    let mut out = Mesh::new();
    for p in &b.points {
        let c = plain_colour(p.stuff, p.tint);
        // slabs of roof have no tint, ridge tiles do
        if p.stuff == Stuff::Terracotta && p.tint == 0.0 {
            let (rgb, mat) = if p.normal.y > 0.3 { (TILE, mat::ROOF_TILE) } else { ([0.5, 0.42, 0.34], mat::WOOD_PLANK) };
            out.vertex(p.pos, p.normal, p.uv, &Paint { color: [rgb[0], rgb[1], rgb[2], 1.0], mat, aux: 0.0, wind: 0.0, ao: p.open });
            continue;
        }
        let (mat, aux) = match p.stuff {
            Stuff::Glass if [GLOW, ICE, LAMP, SIGNAL].contains(&p.tint) => (mat::EMISSIVE, 0.0),
            Stuff::Glass | Stuff::StainedGlass => (mat::GLASS_DARK, 0.0),
            Stuff::Dark => (mat::IRON, 0.0),
            Stuff::GlazedTile | Stuff::Steel | Stuff::PaintedSteel => (mat::GLOSS_PAINT, 0.0),
            Stuff::Bronze | Stuff::Verdigris => (mat::COPPER, 0.72),
            Stuff::Lead | Stuff::Zinc | Stuff::Aluminium => (mat::METAL, 0.0),
            Stuff::Concrete => (mat::CONCRETE, 0.0),
            Stuff::WroughtIron | Stuff::CastIron => (mat::IRON, 0.0),
            Stuff::Terracotta => (mat::TERRACOTTA, 0.0),
            Stuff::PaintedWood => (mat::WOOD_PAINT, 0.0),
            Stuff::Timber => (mat::WOOD_PLANK, 0.0),
            Stuff::Cloth | Stuff::Rope => (mat::FABRIC, 0.0),
            Stuff::Stucco if p.tint == foreplay_riviera::chapel::BLUE => (mat::GLOSS_PAINT, 0.0),
            Stuff::Stucco => (mat::PLASTER, 0.0),
            Stuff::Paving => (mat::FLAGSTONE, p.own),
            Stuff::Plaster => (mat::FLAGSTONE, -1.0),
            _ => (mat::WORN_STONE, p.own),
        };
        let shade = match p.stuff {
            Stuff::GlazedTile => 0.88 + 0.24 * p.own,
            // a lamp for ships
            Stuff::Glass if p.tint == GLOW => 14.0,
            Stuff::Glass if p.tint == SIGNAL => 10.0,
            Stuff::Glass if p.tint == LAMP => 5.0,
            _ => 1.0,
        };
        let paint = Paint { color: [c[0] * shade, c[1] * shade, c[2] * shade, 0.0], mat, aux, wind: 0.0, ao: p.open };
        out.vertex(p.pos, p.normal, p.uv, &paint);
    }
    for v in &mut out.vertices {
        if v.mat != mat::WORN_STONE {
            v.color[3] = 1.0;
        }
    }
    out.indices = b.indices;
    out
}

/// What the level decides about a house; the rest comes from its role and its seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lot {
    pub wide: f32,
    pub deep: f32,
    pub floors: u32,
    /// How far the walls go on under the floor.
    pub sunk: f32,
    /// Left, right and back stand free.
    pub open: [bool; 3],
    pub annex: bool,
    /// Outside stair on the left side, or else the right, and the street at its foot over the floor.
    pub stair: Option<(bool, f32)>,
}

/// Grows the house of a role for a lot.
///
/// # Panics
/// When the data file names a builder that does not grow houses.
#[must_use]
pub fn house(role: &str, seed: u64, lot: &Lot) -> Arc<House> {
    let r = ROLES.get(role).unwrap_or_else(|| panic!("no role {role} in data/riviera.json"));
    let kind = SHELF.get(&r.pick.kind).unwrap_or_else(|| panic!("no builder {}", r.pick.kind));
    let settings = settings(role, lot);
    let grown = kind.grow(&Ask::new(&settings, r.seed ^ seed)).unwrap_or_else(|e| panic!("{role}: {e}"));
    grown.native.and_then(|n| n.downcast::<House>().ok()).unwrap_or_else(|| panic!("{} grows no houses", r.pick.kind))
}

/// The settings of [`house`] on a lot.
fn settings(role: &str, lot: &Lot) -> Settings {
    let r = ROLES.get(role).unwrap_or_else(|| panic!("no role {role} in data/riviera.json"));
    let mut settings = r.pick.settings.clone();
    let mut say = |key: &str, v: Value| {
        settings.0.insert(key.into(), v);
    };
    say("wide", Value::Number(lot.wide));
    say("deep", Value::Number(lot.deep));
    say("floors", Value::Number(lot.floors as f32));
    say("sunk", Value::Number(lot.sunk));
    for (key, on) in ["left", "right", "back"].into_iter().zip(lot.open) {
        say(key, Value::Switch(on));
    }
    say("annex", Value::Switch(lot.annex));
    if let Some((left, street)) = lot.stair {
        say("stair", Value::Choice(if left { "left" } else { "right" }.into()));
        say("street", Value::Number(street));
    }
    settings
}

/// The openings in the front of [`house`], quickly: the house itself is not built.
#[must_use]
pub fn front(role: &str, seed: u64, lot: &Lot) -> Vec<Opening> {
    foreplay_riviera::house::front(&house_spec(&settings(role, lot), ROLES[role].seed ^ seed))
}

/// Paints of a house.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub wall: Paint,
    pub stone: [f32; 4],
    pub shutter: [f32; 4],
    pub door: [f32; 4],
    pub frame: [f32; 4],
    pub glass: [f32; 4],
    pub cloth: [f32; 3],
    pub tile: [f32; 3],
}

/// Puts a house in the static mesh, its floor at `at`, and leaves word where its roofs want tiles.
pub fn raise(m: &mut Mesh, h: &House, look: &Look, at: Vec3, yaw: f32) {
    let b: Baked = h.baked();
    let xf = Mat4::from_translation(at) * Mat4::from_rotation_y(yaw);
    let eave = at.y + h.top as f32;
    let white = look.wall.color[0].min(look.wall.color[2]) > 0.85;
    let pale = if white { look.wall.color } else { [0.93, 0.89, 0.80, 1.0] };
    // the stone of this house, a little warmer or greyer than the next
    let quarry = plain_colour(Stuff::Limestone, 0.0);
    let own: [f32; 3] = std::array::from_fn(|k| quarry[k] * look.stone[k] / [0.89, 0.85, 0.78][k]);
    let solid = |c: [f32; 4], mat: u32, aux: f32| Paint { color: [c[0], c[1], c[2], 1.0], mat, aux, wind: 0.0, ao: 1.0 };
    let base = m.vertices.len() as u32;
    for p in &b.points {
        let (pos, n) = (xf.transform_point3(p.pos), xf.transform_vector3(p.normal));
        let mut uv = p.uv;
        let grey = |c: [f32; 3], mat, aux| solid([c[0], c[1], c[2], 1.0], mat, aux);
        let mut q = match p.stuff {
            Stuff::Stucco if p.tint > 0.5 => crate::mesh::wall_paint(solid(pale, mat::PLASTER, 0.0), at.y, eave),
            Stuff::Stucco => crate::mesh::wall_paint(look.wall, at.y, eave),
            Stuff::PaintedWood => {
                let c = if p.tint < 0.25 { look.shutter } else if p.tint < 0.55 { look.door } else { look.frame };
                solid(c, mat::WOOD_PAINT, 0.0)
            }
            Stuff::Glass => solid(look.glass, mat::GLASS_DARK, 0.0),
            // slabs of roof have no tint, cover tiles do
            Stuff::Terracotta if p.tint == 0.0 && n.y > 0.3 => {
                let u = Vec3::Y.cross(n).normalize_or(Vec3::X);
                uv = Vec2::new(pos.dot(u), pos.dot(n.cross(u)));
                grey(look.tile, mat::ROOF_TILE, 0.0)
            }
            Stuff::Terracotta if p.tint == 0.0 && n.y < -0.3 => grey([0.5, 0.42, 0.34], mat::WOOD_PLANK, 0.0),
            Stuff::Terracotta => {
                let w = 0.72 + 0.4 * p.tint;
                grey([look.tile[0] * 0.80 * w, look.tile[1] * 0.42 * w, look.tile[2] * 0.26 * w], mat::TERRACOTTA, 0.0)
            }
            Stuff::Timber => grey([0.52, 0.42, 0.32], mat::WOOD_PLANK, 0.0),
            Stuff::Cloth => grey(look.cloth, mat::FABRIC, 0.0),
            Stuff::WroughtIron => grey([0.035, 0.035, 0.033], mat::IRON, 0.0),
            Stuff::Verdigris | Stuff::Bronze => grey([1.0; 3], mat::COPPER, 0.72),
            Stuff::Zinc => grey([0.42, 0.43, 0.42], mat::METAL, 0.0),
            Stuff::Dark => grey([0.02; 3], mat::IRON, 0.0),
            Stuff::Brick => grey([0.62, 0.34, 0.24], mat::TERRACOTTA, 0.0),
            _ => Paint { color: [own[0], own[1], own[2], at.y - 0.12], mat: mat::WORN_STONE, aux: p.own, wind: 0.0, ao: 1.0 },
        };
        q.ao = p.open;
        m.vertex(pos, n, uv, &q);
    }
    m.indices.extend(b.indices.iter().map(|i| i + base));
    for r in &h.roofs {
        let line: Vec<Vec3> = r.iter().map(|p| xf.transform_point3(p.as_vec3())).collect();
        crate::rooftile::record(&line, look.tile);
    }
}

/// Still water, the strands that fall into it, and the rings they make there. `aux` tells the
/// shader which: 2 still water, 3 a strand (uv: round it, metres along it), 4 a ring (uv: -1 to 1).
fn pour(m: &mut Mesh, f: &Fountain) {
    let paint = |aux: f32, own: f32| Paint { color: [own, 0.0, 0.0, 1.0], mat: mat::GLASS_CLEAR, aux, wind: 0.0, ao: 1.0 };
    for p in &f.pools {
        let y = p.level as f32;
        let n = p.outline.len();
        let q = paint(2.0, 0.0);
        let mid = m.vertex(Vec3::new(0.0, y, 0.0), Vec3::Y, Vec2::ZERO, &q);
        for o in &p.outline {
            let o = o.as_vec2();
            m.vertex(Vec3::new(o.x, y, -o.y), Vec3::Y, o, &q);
        }
        for i in 0..n as u32 {
            m.tri(mid, mid + 1 + i, mid + 1 + (i + 1) % n as u32);
        }
    }
    const SIDES: u32 = 7;
    for (k, s) in f.streams.iter().enumerate() {
        let own = (k as f32 * 0.618_034).fract();
        let q = paint(3.0, own);
        let line: Vec<Vec3> = s.line.iter().map(|p| p.as_vec3()).collect();
        let first = m.vertices.len() as u32;
        let mut run = 0.0;
        // water that falls faster is thinner
        let speed = |i: usize| line[i.min(line.len() - 2) + 1].distance(line[i.min(line.len() - 2)]).max(1e-4);
        for (i, p) in line.iter().enumerate() {
            let along = (line[(i + 1).min(line.len() - 1)] - line[i.max(1) - 1]).normalize_or(Vec3::NEG_Y);
            let side = along.any_orthonormal_vector();
            let up = along.cross(side);
            let r = s.radius as f32 * (speed(0) / speed(i)).sqrt().clamp(0.62, 1.0);
            if i > 0 {
                run += p.distance(line[i - 1]);
            }
            for j in 0..=SIDES {
                let a = TAU * j as f32 / SIDES as f32;
                let o = side * a.cos() + up * a.sin();
                m.vertex(*p + o * r, o, Vec2::new(j as f32 / SIDES as f32, run), &q);
            }
        }
        for i in 0..line.len() as u32 - 1 {
            for j in 0..SIDES {
                let a = first + i * (SIDES + 1) + j;
                let b = a + SIDES + 1;
                m.quad_idx(a, a + 1, b + 1, b);
            }
        }
        // where it meets the water
        let end = line[line.len() - 1] + Vec3::Y * 0.004;
        let r = 0.05 + s.radius as f32 * 6.0;
        let q = paint(4.0, own);
        let c = [Vec2::new(-1.0, -1.0), Vec2::new(-1.0, 1.0), Vec2::ONE, Vec2::new(1.0, -1.0)];
        let id = c.map(|c| m.vertex(end + Vec3::new(c.x, 0.0, c.y) * r, Vec3::Y, c, &q));
        m.quad_idx(id[0], id[1], id[2], id[3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_lamp_shines() {
        for role in ["street.lamp", "quay.lamp", "wall.lamp", "station.lamp"] {
            let m = &ready(role).solid;
            let lit: Vec<_> = m.indices.iter().map(|i| &m.vertices[*i as usize]).filter(|v| v.mat == mat::EMISSIVE).collect();
            assert!(lit.len() >= 24, "{role}: {} corners shine", lit.len());
            assert!(lit.iter().all(|v| v.color[0] > 1.0), "{role}: {:?} {}", lit[0].color, lit[0].ao);
        }
    }

    #[test]
    fn every_role_grows_from_the_shelf() {
        for role in ROLES.keys().filter(|r| !r.ends_with("house") && !r.ends_with("arcade")) {
            let r = ready(role);
            assert!(r.foot > 0.2 && r.solid.triangle_count() > 100, "{role}");
            let known = &SHELF.get(&ROLES[role].pick.kind).unwrap().settings();
            for key in ROLES[role].pick.settings.0.keys() {
                assert!(known.iter().any(|s| s.key == key), "{role} has no setting {key}");
            }
            assert!(r.solid.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite())), "{role}");
        }
    }

    #[test]
    fn a_house_keeps_to_its_lot_and_takes_its_tiles() {
        for role in ["town.house", "harbour.house", "harbour.arcade", "white.house"] {
            let lot = Lot { wide: 6.4, deep: 8.0, floors: 3, sunk: 1.2, open: [true, false, true], annex: false, stair: Some((true, -0.3)) };
            let h = house(role, 7, &lot);
            let look = Look { wall: Paint { color: [0.9, 0.7, 0.4, 1.0], mat: mat::PLASTER, aux: 0.0, wind: 0.0, ao: 1.0 }, stone: [0.9; 4], shutter: [0.1; 4], door: [0.1; 4], frame: [0.8; 4], glass: [1.0; 4], cloth: [0.5; 3], tile: [0.9; 3] };
            let mut m = Mesh::new();
            let ((), roofs) = crate::rooftile::collect(|| raise(&mut m, &h, &look, Vec3::new(5.0, 20.0, -3.0), 0.7));
            assert_eq!(roofs.len(), h.roofs.len(), "{role}");
            assert!((4_000..60_000).contains(&m.triangle_count()), "{role} {}", m.triangle_count());
            assert!(m.vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite()) && v.pos[1] > 17.5 && v.pos[1] < 40.0));
        }
    }
}
