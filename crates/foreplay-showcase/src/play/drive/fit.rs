//! Fit the `foreplay_gameplay::Vehicle` rig to one of Andreas's car models.
//!
//! For each GLB: normalise the frame (+Z forward, +Y up, metres, ground at
//! y = 0), find the four wheels (named `Wheel FL` / `Wheel_FL` nodes, or
//! geometry: connected components clustered at the four lower corners),
//! classify every other triangle into the body, the detachable panels (hood,
//! trunk, doors, bumpers — cut by per-family bounding planes) and the four
//! glass panes, and derive a [`VehicleSpec`]: wheelbase, track, wheel radius,
//! ride height, chassis box, mass by size and a per-family tune.
//!
//! The result ([`CarModel`]) is immutable and shared by every car spawned
//! from that model; damage is applied on top by [`super::skin`].

use super::glb::{Material, Model, Prim};
use crate::mesh::mat;
use crate::play::Texture;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_gameplay::vehicle::{Pane, PartKind, VehicleSpec};
use foreplay_gameplay::VehicleArchetype;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Handling family of an imported car.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Bronco, Land Cruiser, Tacoma, Cherokee, Wrangler, 4Runner: AWD, long travel.
    OffRoad,
    /// Beetle, 911: light, rear engine, RWD.
    LightRwd,
    /// Crown Victoria: heavy body-on-frame sedan.
    HeavySedan,
    /// VW bus, custom van: tall, soft, slow.
    Van,
    /// The 4x4 rock crawler: huge travel, crawl gears, AWD.
    Crawler,
    /// The Katana: low sports coupe.
    Sport,
}

/// One importable car.
#[derive(Clone, Copy, Debug)]
pub struct CarDef {
    pub id: &'static str,
    /// Path under [`crate::play::asset_root`].
    pub file: &'static str,
    pub label: &'static str,
    pub family: Family,
    /// Rescale to this overall length (m) when the source is not in metres.
    pub target_len: Option<f32>,
    /// Quarter turns about +Y to bring the nose to +Z.
    pub yaw_quarters: i32,
}

/// Every car model in `vehicles/` (and the Katana, shipped in `weapons/`).
pub(crate) const K10: CarDef = CarDef {
    id: "k10",
    file: "assets/k10/K10.glb",
    label: "Chevrolet K10",
    family: Family::OffRoad,
    target_len: None,
    yaw_quarters: 1,
};
pub(crate) const K10_SHA256: &str = "cc698c13d7945ec4e6337e15955cbc08fccf6761f38afd059958be0cf351e45f";

pub const CARS: &[CarDef] = &[
    CarDef { id: "bronco", file: "vehicles/bronco.glb", label: "Ford Bronco", family: Family::OffRoad, target_len: None, yaw_quarters: 0 },
    CarDef { id: "land-cruiser", file: "vehicles/land-cruiser.glb", label: "Land Cruiser", family: Family::OffRoad, target_len: None, yaw_quarters: 0 },
    CarDef { id: "tacoma", file: "vehicles/tacoma.glb", label: "Tacoma", family: Family::OffRoad, target_len: None, yaw_quarters: 0 },
    CarDef { id: "cherokee", file: "vehicles/cherokee.glb", label: "Cherokee XJ", family: Family::OffRoad, target_len: None, yaw_quarters: 0 },
    CarDef { id: "jeep-wrangler", file: "vehicles/jeep-wrangler.glb", label: "Wrangler YJ", family: Family::OffRoad, target_len: None, yaw_quarters: 0 },
    CarDef { id: "toyota-4runner", file: "vehicles/toyota-4runner.glb", label: "4Runner", family: Family::OffRoad, target_len: None, yaw_quarters: 0 },
    CarDef { id: "vw-beetle", file: "vehicles/vw-beetle.glb", label: "VW Beetle", family: Family::LightRwd, target_len: None, yaw_quarters: 0 },
    CarDef { id: "porsche-930", file: "vehicles/porsche-930.glb", label: "Porsche 930", family: Family::LightRwd, target_len: None, yaw_quarters: 0 },
    CarDef { id: "crownvic", file: "vehicles/crownvic.glb", label: "Crown Victoria", family: Family::HeavySedan, target_len: None, yaw_quarters: 0 },
    CarDef { id: "vw-bus", file: "vehicles/vw-bus.glb", label: "VW Bus", family: Family::Van, target_len: None, yaw_quarters: 0 },
    CarDef { id: "custom-van", file: "vehicles/custom-van.glb", label: "Custom Van", family: Family::Van, target_len: None, yaw_quarters: 0 },
    CarDef { id: "rock-crawler", file: "vehicles/4x4ROCKCRAWLER_VEHICLE.glb", label: "Rock Crawler", family: Family::Crawler, target_len: Some(4.3), yaw_quarters: 1 },
    CarDef { id: "katana", file: "weapons/katana_rig.glb", label: "Katana", family: Family::Sport, target_len: None, yaw_quarters: 0 },
];

/// Which piece of the car a triangle belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Region {
    Body,
    K10(foreplay_gameplay::vehicle::k10::Part),
    Panel(PartKind),
    Glass(Pane),
}

/// A drawable piece of an imported car (car-local or hub-local space).
#[derive(Clone, Debug)]
pub struct Piece {
    pub region: Region,
    /// Island material id (lighting model) for untextured pieces.
    pub mat: u32,
    /// Metallic (chrome = 1) for untextured pieces.
    pub aux: f32,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    /// Linear RGBA per vertex (base colour factor x vertex colour).
    pub colors: Vec<[f32; 4]>,
    /// `_PAINT` mask per vertex (1 = body paint).
    pub paint: Vec<f32>,
    pub indices: Vec<u32>,
    /// glTF material (textured pieces become `TexturedDraw`s).
    pub material: Arc<Material>,
}

impl Piece {
    #[must_use]
    pub fn textured(&self) -> bool {
        self.material.albedo.is_some()
    }
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for p in &self.positions {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        (lo, hi)
    }
}

/// A car model fitted to the rig.
#[derive(Debug)]
pub struct CarModel {
    pub def: CarDef,
    pub archetype: VehicleArchetype,
    pub spec: VehicleSpec,
    /// Body, panel and glass pieces in car-local space (+Z fwd, +X left,
    /// origin at the rig's centre of mass).
    pub pieces: Vec<Piece>,
    /// Wheel pieces per corner (FL, FR, RL, RR), hub-local (axle along X).
    pub wheels: [Vec<Piece>; 4],
    /// Each wheel's own radius (m); the rig uses their mean.
    pub wheel_radius: [f32; 4],
    /// Debris boxes (centre, half extents) per [`PartKind::index`].
    pub part_boxes: [(Vec3, Vec3); 10],
    /// Model space (after the frame fix) -> car-local: subtract this.
    pub origin: Vec3,
    pub triangles: usize,
}

/// Union-find.
struct Dsu(Vec<u32>);
impl Dsu {
    fn find(&mut self, mut a: u32) -> u32 {
        while self.0[a as usize] != a {
            let p = self.0[a as usize];
            self.0[a as usize] = self.0[p as usize];
            a = p;
        }
        a
    }
    fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.0[a.max(b) as usize] = a.min(b);
        }
    }
}

/// A connected set of triangles of one primitive.
#[derive(Clone, Debug)]
struct Comp {
    prim: usize,
    tris: Vec<u32>,
    lo: Vec3,
    hi: Vec3,
}

fn components(p: &Prim, prim: usize) -> Vec<Comp> {
    let n = p.positions.len();
    let mut d = Dsu((0..n as u32).collect());
    for t in p.indices.chunks_exact(3) {
        d.union(t[0], t[1]);
        d.union(t[1], t[2]);
    }
    // weld split vertices (normal / uv seams) by position
    let mut seen: HashMap<[i32; 3], u32> = HashMap::new();
    for (i, v) in p.positions.iter().enumerate() {
        let k = [(v.x * 2000.0).round() as i32, (v.y * 2000.0).round() as i32, (v.z * 2000.0).round() as i32];
        match seen.get(&k) {
            Some(&j) => d.union(i as u32, j),
            None => {
                seen.insert(k, i as u32);
            }
        }
    }
    let mut map: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<Comp> = Vec::new();
    for (ti, t) in p.indices.chunks_exact(3).enumerate() {
        let r = d.find(t[0]);
        let ci = *map.entry(r).or_insert_with(|| {
            out.push(Comp { prim, tris: Vec::new(), lo: Vec3::splat(f32::MAX), hi: Vec3::splat(f32::MIN) });
            out.len() - 1
        });
        let c = &mut out[ci];
        c.tris.push(ti as u32);
        for &i in t {
            let v = p.positions[i as usize];
            c.lo = c.lo.min(v);
            c.hi = c.hi.max(v);
        }
    }
    out
}

fn lname(m: &Material) -> String {
    m.name.to_ascii_lowercase()
}

fn is_glass(m: &Material) -> bool {
    let n = lname(m);
    (n.contains("glass") || n.contains("window")) && !(n.contains("orange") || n.contains("red") || n.contains("tail") || n.contains("signal") || n.contains("light"))
        || (m.blend && m.base_color[3] < 0.5 && m.albedo.is_none())
}

/// Island material + metallic for a glTF material / vertex colour.
fn island_mat(m: &Material, rgb: [f32; 3], paint: bool) -> (u32, f32) {
    let n = lname(m);
    let lum = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
    if m.emissive.iter().any(|&e| e > 0.05) {
        return (mat::EMISSIVE, 0.0);
    }
    if is_glass(m) {
        return (mat::GLASS_DARK, 0.0);
    }
    if paint || n.contains("body") || n.contains("paint") {
        return (mat::GLOSS_PAINT, 0.0);
    }
    if n.contains("chrome") || n.contains("rim") {
        return (mat::METAL, 1.0);
    }
    if n.contains("tire") || n.contains("tyre") || n.contains("interior") || n.contains("rubber") {
        return (mat::FABRIC, 0.0);
    }
    if n.contains("light") || n.contains("lamp") {
        return (mat::GLOSS_PAINT, 0.0);
    }
    if n.contains("black") || n.contains("trim") || n.contains("plastic") || lum < 0.035 {
        return (mat::FABRIC, 0.0);
    }
    if n.contains("metal") || m.metallic > 0.6 && m.albedo.is_none() {
        return (mat::METAL, 0.3);
    }
    (mat::GLOSS_PAINT, 0.0)
}

/// Fitted wheel: centre (model space after frame fix), radius, half width,
/// and the (prim, triangle) set that forms it.
#[derive(Clone, Debug, Default)]
struct WheelFit {
    center: Vec3,
    radius: f32,
    tris: Vec<(usize, u32)>,
}

/// Frame fix: rotate the nose to +Z, scale to metres, put the ground at y = 0.
fn normalise(model: &Model, def: &CarDef) -> Vec<Prim> {
    let rot = Quat::from_rotation_y(def.yaw_quarters as f32 * std::f32::consts::FRAC_PI_2);
    let (lo, hi) = model.bounds();
    let ext = Mat4::from_quat(rot).transform_vector3(hi - lo).abs();
    let s = def.target_len.map_or(1.0, |l| l / ext.z.max(1e-3));
    let m = Mat4::from_scale_rotation_translation(Vec3::splat(s), rot, Vec3::ZERO);
    let mut prims: Vec<Prim> = model
        .prims
        .iter()
        .map(|p| {
            let mut q = p.clone();
            for v in &mut q.positions {
                *v = m.transform_point3(*v);
            }
            for n in &mut q.normals {
                *n = rot * *n;
            }
            q
        })
        .collect();
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for p in &prims {
        for v in &p.positions {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
    }
    let shift = Vec3::new(-(lo.x + hi.x) * 0.5, -lo.y, 0.0);
    for p in &mut prims {
        for v in &mut p.positions {
            *v += shift;
        }
    }
    prims
}

const CORNERS: [(f32, f32); 4] = [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];

fn corner_of(c: Vec3) -> usize {
    match (c.x >= 0.0, c.z >= 0.0) {
        (true, true) => 0,
        (false, true) => 1,
        (true, false) => 2,
        (false, false) => 3,
    }
}

/// Wheels from `Wheel FL` / `Wheel_FL`-style nodes.
fn named_wheels(prims: &[Prim]) -> Option<[WheelFit; 4]> {
    let mut out: [WheelFit; 4] = Default::default();
    let mut found = [false; 4];
    for (pi, p) in prims.iter().enumerate() {
        let tag = p.path.iter().find_map(|n| {
            let l = n.to_ascii_lowercase().replace(['_', ' '], "");
            l.strip_prefix("wheel").and_then(|r| ["fl", "fr", "rl", "rr"].iter().position(|c| r.starts_with(c)))
        });
        let Some(k) = tag else { continue };
        found[k] = true;
        out[k].tris.extend((0..(p.indices.len() / 3) as u32).map(|t| (pi, t)));
    }
    if !found.iter().all(|f| *f) {
        return None;
    }
    for w in &mut out {
        let (lo, hi) = tri_bounds(prims, &w.tris);
        w.center = (lo + hi) * 0.5;
        w.radius = ((hi.y - lo.y) * 0.5).max((hi.z - lo.z) * 0.5 * 0.98);
    }
    // the node names are the source's corners: keep them, but a model whose
    // "left" wheels sit at -x (mirrored rig) is re-sorted by position
    let mut sorted: [WheelFit; 4] = Default::default();
    for w in out {
        let k = corner_of(w.center);
        sorted[k] = w;
    }
    sorted.iter().all(|w| !w.tris.is_empty()).then_some(sorted)
}

fn tri_bounds(prims: &[Prim], tris: &[(usize, u32)]) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for &(p, t) in tris {
        for k in 0..3 {
            let v = prims[p].positions[prims[p].indices[t as usize * 3 + k] as usize];
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    (lo, hi)
}

/// Wheels from geometry: in each lower corner, the round component that
/// touches the ground (the tyre), plus every component inside its cylinder.
fn geometric_wheels(prims: &[Prim], comps: &[Comp], hw: f32) -> Option<[WheelFit; 4]> {
    let mut best: [Option<(Vec3, Vec3)>; 4] = [None; 4];
    if std::env::var_os("FP_FIT_DEBUG").is_some() {
        for c in comps.iter().filter(|c| c.lo.y < 0.3 && c.tris.len() > 20) {
            eprintln!("  comp prim {} tris {} lo {:.2} hi {:.2}", c.prim, c.tris.len(), c.lo, c.hi);
        }
    }
    for c in comps {
        if is_glass(&prims[c.prim].material) {
            continue;
        }
        let e = c.hi - c.lo;
        let ctr = (c.lo + c.hi) * 0.5;
        let round = e.y / e.z.max(1e-3);
        if c.lo.y > 0.06 || e.y < 0.3 || e.y > 1.6 || !(0.8..1.25).contains(&round) || e.x > 0.75 || ctr.x.abs() < hw * 0.35 {
            continue;
        }
        let k = corner_of(ctr);
        // the biggest round thing on the ground in that corner is the tyre
        if best[k].is_none_or(|(lo, hi)| (hi - lo).y < e.y) {
            best[k] = Some((c.lo, c.hi));
        }
    }
    let mut out: [WheelFit; 4] = Default::default();
    for k in 0..4 {
        let (lo, hi) = best[k]?;
        // merge tread / sidewall splits: any ground-touching round piece overlapping it
        let (mut lo, mut hi) = (lo, hi);
        for c in comps {
            let e = c.hi - c.lo;
            if corner_of((c.lo + c.hi) * 0.5) == k && c.lo.y < 0.06 && e.y > (hi.y - lo.y) * 0.8 && c.lo.z < hi.z && c.hi.z > lo.z && c.lo.x < hi.x + 0.05 && c.hi.x > lo.x - 0.05 {
                lo = lo.min(c.lo);
                hi = hi.max(c.hi);
            }
        }
        let center = (lo + hi) * 0.5;
        let radius = (hi.y - lo.y) * 0.5;
        let w = &mut out[k];
        w.center = center;
        w.radius = radius;
        let pad = Vec3::new(0.04, radius * 0.04 + 0.01, radius * 0.04 + 0.01);
        for c in comps {
            if c.lo.cmpge(lo - pad).all() && c.hi.cmple(hi + pad).all() && !is_glass(&prims[c.prim].material) {
                w.tris.extend(c.tris.iter().map(|&t| (c.prim, t)));
            }
        }
    }
    Some(out)
}

/// Per-family tune on top of the base archetype table.
fn tune(family: Family) -> (VehicleArchetype, VehicleSpec) {
    let mut s;
    let a;
    match family {
        Family::OffRoad => {
            a = VehicleArchetype::Outlander4x4;
            s = a.spec();
            s.suspension_rest_m = 0.40;
            s.suspension_travel_m = 0.30;
        }
        Family::LightRwd => {
            a = VehicleArchetype::ApexGT;
            s = a.spec();
            s.front_drive_bias = 0.0;
            s.suspension_rest_m = 0.24;
            s.suspension_travel_m = 0.15;
            s.tire_grip = 1.1;
            s.top_speed_mps = 58.0;
            s.rear_wing = false;
        }
        Family::HeavySedan => {
            a = VehicleArchetype::VanguardMuscle;
            s = a.spec();
            s.suspension_rest_m = 0.30;
            s.suspension_travel_m = 0.2;
            s.tire_grip = 1.0;
        }
        Family::Van => {
            a = VehicleArchetype::VanguardMuscle;
            s = a.spec();
            s.suspension_rest_m = 0.32;
            s.suspension_travel_m = 0.22;
            s.top_speed_mps = 42.0;
            s.peak_drive_force_n = 16_000.0;
            s.tire_grip = 0.98;
            s.max_steer_rad = 0.6;
            s.drag_area = 1.3;
            s.redline_rpm = 5200.0;
        }
        Family::Crawler => {
            a = VehicleArchetype::Outlander4x4;
            s = a.spec();
            s.suspension_rest_m = 0.62;
            s.suspension_travel_m = 0.50;
            s.top_speed_mps = 30.0;
            s.peak_drive_force_n = 30_000.0;
            s.tire_grip = 1.35;
            s.gear_ratios = [5.2, 3.4, 2.3, 1.6, 1.15, 0.9];
            s.redline_rpm = 5200.0;
            s.max_steer_rad = 0.66;
            s.drag_area = 1.4;
        }
        Family::Sport => {
            a = VehicleArchetype::ApexGT;
            s = a.spec();
            s.rear_wing = false;
        }
    }
    (a, s)
}

fn mass_for(family: Family, l: f32, w: f32, h: f32) -> f32 {
    let k = match family {
        Family::OffRoad => 112.0,
        Family::LightRwd => 92.0,
        Family::HeavySedan => 86.0,
        Family::Van => 88.0,
        Family::Crawler => 105.0,
        Family::Sport => 100.0,
    };
    (l * w * h * k).clamp(850.0, 3200.0)
}

/// Load and fit one car. `root` is [`crate::play::asset_root`].
pub fn load_car(root: &Path, def: &CarDef) -> Result<Arc<CarModel>, String> {
    let model = super::glb::load_cached(&root.join(def.file))?;
    fit(&model, def)
}

/// Fit a decoded model to the rig.
pub fn fit(model: &Model, def: &CarDef) -> Result<Arc<CarModel>, String> {
    let prims = normalise(model, def);
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for p in &prims {
        for v in &p.positions {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
    }
    let hw_all = (hi.x - lo.x) * 0.5;
    let wheels = match named_wheels(&prims) {
        Some(w) => w,
        None => {
            let comps: Vec<Comp> = prims.iter().enumerate().flat_map(|(i, p)| components(p, i)).collect();
            geometric_wheels(&prims, &comps, hw_all).ok_or_else(|| format!("{}: could not find four wheels", def.id))?
        }
    };
    let mut in_wheel: HashMap<(usize, u32), usize> = HashMap::new();
    for (k, w) in wheels.iter().enumerate() {
        for &t in &w.tris {
            in_wheel.insert(t, k);
        }
    }
    // rig geometry
    let r_mean = wheels.iter().map(|w| w.radius).sum::<f32>() / 4.0;
    let zf = (wheels[0].center.z + wheels[1].center.z) * 0.5;
    let zr = (wheels[2].center.z + wheels[3].center.z) * 0.5;
    if zf <= zr {
        return Err(format!("{}: front wheels behind the rear ones", def.id));
    }
    let track = wheels.iter().map(|w| w.center.x.abs()).sum::<f32>() / 4.0;
    let z_mid = (zf + zr) * 0.5;
    // body extents without the wheels (mirrors excluded by a 97 % width)
    let (mut blo, mut bhi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for (pi, p) in prims.iter().enumerate() {
        for (ti, t) in p.indices.chunks_exact(3).enumerate() {
            if in_wheel.contains_key(&(pi, ti as u32)) {
                continue;
            }
            for &i in t {
                let v = p.positions[i as usize];
                blo = blo.min(v);
                bhi = bhi.max(v);
            }
        }
    }
    let height = bhi.y.max(hi.y);
    let length = bhi.z - blo.z;
    let width = (bhi.x - blo.x).max(track * 2.0 + 0.2);
    let (archetype, mut spec) = tune(def.family);
    let base_mass = spec.mass_kg;
    spec.mass_kg = mass_for(def.family, length, width, height);
    let mr = spec.mass_kg / base_mass;
    spec.suspension_stiffness *= mr;
    spec.suspension_damping *= mr.sqrt() * mr.sqrt().sqrt();
    spec.brake_force_n *= mr;
    spec.peak_drive_force_n *= mr.powf(0.8);
    spec.wheel_radius_m = r_mean;
    spec.wheel_width_m = wheels.iter().map(|w| tri_bounds(&prims, &w.tris)).map(|(a, b)| b.x - a.x).sum::<f32>() / 4.0;
    spec.wheelbase_half_z = (zf - zr) * 0.5;
    spec.track_half_x = track;
    spec.ride_offset = 0.0;
    // chassis box: bottom at the sill, top at the belt; cabin above
    let sill = (r_mean * 0.6).max(0.18);
    let hy = ((r_mean - sill) / 0.45).clamp(0.3, 0.7).max((height - r_mean) * 0.22);
    spec.cabin_height_m = (height - r_mean - 1.45 * hy).max(0.25);
    spec.half_extents = [width * 0.5 * 0.97, hy, length * 0.5];
    let origin = Vec3::new(0.0, r_mean + 0.55 * hy, z_mid);

    // ---- pieces
    let nz_of = |p: Vec3| (p.z - z_mid) / (length * 0.5);
    let ny_of = |p: Vec3| p.y / height.max(0.5);
    let nx_of = |p: Vec3| p.x / (width * 0.5);
    let fam = def.family;
    let classify = |c: Vec3, n: Vec3, glass: bool| -> Region {
        let (nx, ny, nz) = (nx_of(c), ny_of(c), nz_of(c));
        if glass {
            return if n.z > 0.45 && nz > -0.2 {
                Region::Glass(Pane::Windshield)
            } else if n.z < -0.45 && nz < 0.2 {
                Region::Glass(Pane::Rear)
            } else if nx >= 0.0 {
                Region::Glass(Pane::Left)
            } else {
                Region::Glass(Pane::Right)
            };
        }
        let belt = match fam {
            Family::Van => 0.42,
            Family::LightRwd | Family::Sport => 0.62,
            _ => 0.55,
        };
        if nz > 0.86 && ny < 0.42 && nx.abs() < 0.98 {
            return Region::Panel(PartKind::BumperFront);
        }
        if nz < -0.86 && ny < 0.42 && nx.abs() < 0.98 {
            return Region::Panel(PartKind::BumperRear);
        }
        if fam != Family::Van && nz > 0.42 && ny > 0.4 && ny < belt + 0.18 && nx.abs() < 0.82 && n.y > 0.35 {
            return Region::Panel(PartKind::Hood);
        }
        if nz < -0.6 && ny > 0.36 && ny < belt + 0.2 && nx.abs() < 0.8 && (n.y > 0.45 || n.z < -0.6) {
            return Region::Panel(PartKind::Trunk);
        }
        if nx.abs() > 0.7 && (-0.3..0.32).contains(&nz) && ny > 0.2 && ny < belt + 0.05 && n.x.abs() > 0.45 {
            return Region::Panel(if nx > 0.0 { PartKind::DoorLeft } else { PartKind::DoorRight });
        }
        Region::Body
    };
    let mut buckets: HashMap<(usize, Region, Option<usize>), Vec<u32>> = HashMap::new();
    for (pi, p) in prims.iter().enumerate() {
        let glass = is_glass(&p.material);
        for (ti, t) in p.indices.chunks_exact(3).enumerate() {
            let w = in_wheel.get(&(pi, ti as u32)).copied();
            let region = if w.is_some() {
                Region::Body
            } else {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| p.positions[i as usize]);
                let n = (b - a).cross(c - a).normalize_or((p.normals[t[0] as usize] + p.normals[t[1] as usize] + p.normals[t[2] as usize]).normalize_or(Vec3::Y));
                classify((a + b + c) / 3.0, n, glass)
            };
            buckets.entry((pi, region, w)).or_default().push(ti as u32);
        }
    }
    let mut pieces = Vec::new();
    let mut wheel_pieces: [Vec<Piece>; 4] = Default::default();
    let mut keys: Vec<_> = buckets.keys().copied().collect();
    keys.sort_by_key(|(p, r, w)| (*p, format!("{r:?}"), *w));
    for key in keys {
        let (pi, region, w) = key;
        let p = &prims[pi];
        let tris = &buckets[&key];
        let shift = match w {
            Some(k) => wheels[k].center,
            None => origin,
        };
        let piece = cut(p, tris, shift, region);
        // split the untextured vertex-colour primitives by island material
        for mut piece in split_by_mat(piece, p) {
            match w {
                Some(k) => {
                    rubberise(&mut piece, wheels[k].radius);
                    wheel_pieces[k].push(piece);
                }
                None => pieces.push(piece),
            }
        }
    }
    // debris boxes from the cut panels
    let mut part_boxes = [(Vec3::ZERO, Vec3::splat(0.1)); 10];
    for pk in PartKind::ALL {
        let (mut plo, mut phi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        if pk.is_wheel() {
            let k = pk.index() - PartKind::WheelFL.index();
            let c = wheels[k].center - origin;
            part_boxes[pk.index()] = (c, Vec3::new(spec.wheel_width_m * 0.5, wheels[k].radius, wheels[k].radius));
            continue;
        }
        for pc in pieces.iter().filter(|pc| pc.region == Region::Panel(pk)) {
            let (a, b) = pc.bounds();
            plo = plo.min(a);
            phi = phi.max(b);
        }
        part_boxes[pk.index()] = if plo.x <= phi.x {
            ((plo + phi) * 0.5, ((phi - plo) * 0.5).max(Vec3::splat(0.04)))
        } else {
            foreplay_gameplay::vehicle::mesh::part_box(pk, &spec)
        };
    }
    let triangles = pieces.iter().chain(wheel_pieces.iter().flatten()).map(|p| p.indices.len() / 3).sum();
    Ok(Arc::new(CarModel {
        def: *def,
        archetype,
        spec,
        pieces,
        wheels: wheel_pieces,
        wheel_radius: [0, 1, 2, 3].map(|k| wheels[k].radius),
        part_boxes,
        origin,
        triangles,
    }))
}

/// Wheel pieces: the outer ring is a tyre (dark rubber, whatever the source
/// painted it); light inner parts are metal rims.
fn rubberise(pc: &mut Piece, radius: f32) {
    if pc.textured() || pc.mat == mat::EMISSIVE {
        return;
    }
    let (lo, hi) = pc.bounds();
    let r = ((hi.y - lo.y).max(hi.z - lo.z)) * 0.5;
    let n = lcase(&pc.material.name);
    if n.contains("rim") || n.contains("chrome") {
        return;
    }
    let lum = |c: &[f32; 4]| c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
    if r > radius * 0.86 {
        for c in &mut pc.colors {
            if lum(c) > 0.06 {
                *c = [0.035, 0.035, 0.04, 1.0];
            }
        }
        pc.mat = mat::FABRIC;
        pc.aux = 0.0;
    } else if pc.colors.iter().map(lum).sum::<f32>() / pc.colors.len().max(1) as f32 > 0.2 {
        pc.mat = mat::METAL;
        pc.aux = 0.8;
    } else {
        pc.mat = mat::FABRIC;
    }
}

fn lcase(s: &str) -> String {
    s.to_ascii_lowercase()
}

/// Opaque copy of a texture whose alpha is a paint mask (the prepared car
/// textures keep "which texels are body paint" in base-colour alpha).
fn opaque(t: &Texture) -> Texture {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<usize, (Texture, Texture)>>> = OnceLock::new();
    let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut c = c.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    c.entry(Arc::as_ptr(t) as usize)
        .or_insert_with(|| {
            let mut img = (**t).clone();
            for p in img.pixels_mut() {
                p.0[3] = 255;
            }
            (t.clone(), Arc::new(img))
        })
        .1
        .clone()
}

/// Copy the triangles `tris` of `p` into a compact piece, shifted by `-shift`.
fn cut(p: &Prim, tris: &[u32], shift: Vec3, region: Region) -> Piece {
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let bc = p.material.base_color;
    let mut out = Piece {
        region,
        mat: 0,
        aux: 0.0,
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        colors: Vec::new(),
        paint: Vec::new(),
        indices: Vec::with_capacity(tris.len() * 3),
        material: Arc::new({
            let mut m = p.material.clone();
            if !m.blend {
                m.albedo = m.albedo.as_ref().map(opaque);
            }
            m
        }),
    };
    for &t in tris {
        for k in 0..3 {
            let i = p.indices[t as usize * 3 + k];
            let j = *remap.entry(i).or_insert_with(|| {
                let iu = i as usize;
                out.positions.push(p.positions[iu] - shift);
                out.normals.push(p.normals[iu]);
                out.uvs.push(p.uvs.get(iu).copied().unwrap_or([0.0; 2]));
                let vc = p.colors.as_ref().map_or([1.0; 4], |c| c[iu]);
                out.colors.push([bc[0] * vc[0], bc[1] * vc[1], bc[2] * vc[2], bc[3] * vc[3]]);
                out.paint.push(p.paint.as_ref().map_or(0.0, |m| m[iu]));
                (out.positions.len() - 1) as u32
            });
            out.indices.push(j);
        }
    }
    out
}

/// Assign island materials; a vertex-colour primitive (paint, trim, tyres and
/// lamps in one) is split per triangle by its colour / paint mask.
fn split_by_mat(mut piece: Piece, p: &Prim) -> Vec<Piece> {
    let m = &p.material;
    if p.colors.is_none() || m.albedo.is_some() {
        let (id, aux) = island_mat(m, [m.base_color[0], m.base_color[1], m.base_color[2]], false);
        piece.mat = id;
        piece.aux = aux;
        if id == mat::EMISSIVE {
            for c in &mut piece.colors {
                *c = [m.emissive[0].max(c[0]), m.emissive[1].max(c[1]), m.emissive[2].max(c[2]), 1.0];
            }
        }
        return vec![piece];
    }
    // per triangle: paint (mask) or by colour
    let mut groups: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for t in piece.indices.chunks_exact(3) {
        let c = t.iter().fold([0.0f32; 3], |a, &i| {
            let c = piece.colors[i as usize];
            [a[0] + c[0] / 3.0, a[1] + c[1] / 3.0, a[2] + c[2] / 3.0]
        });
        let paint = t.iter().all(|&i| piece.paint[i as usize] > 0.5);
        let (id, aux) = island_mat(m, c, paint);
        groups.entry((id, aux.to_bits())).or_default().extend_from_slice(t);
    }
    let mut out = Vec::new();
    let mut keys: Vec<_> = groups.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let idx = &groups[&k];
        let mut q = Piece { indices: Vec::new(), positions: Vec::new(), normals: Vec::new(), uvs: Vec::new(), colors: Vec::new(), paint: Vec::new(), ..piece.clone() };
        let mut remap: HashMap<u32, u32> = HashMap::new();
        for &i in idx {
            let j = *remap.entry(i).or_insert_with(|| {
                let iu = i as usize;
                q.positions.push(piece.positions[iu]);
                q.normals.push(piece.normals[iu]);
                q.uvs.push(piece.uvs[iu]);
                q.colors.push(piece.colors[iu]);
                q.paint.push(piece.paint[iu]);
                (q.positions.len() - 1) as u32
            });
            q.indices.push(j);
        }
        q.mat = k.0;
        q.aux = f32::from_bits(k.1);
        out.push(q);
    }
    out
}

/// The stock sandbox truck carries its authored body, exact wheel hubs and
/// separately moving suspension from the native Causeway K10 study.
pub(crate) fn load_k10() -> Result<Arc<CarModel>, String> {
    use foreplay_gameplay::vehicle::k10::{self, Part};
    use std::sync::OnceLock;

    static TRUCK: OnceLock<Result<Arc<CarModel>, String>> = OnceLock::new();
    TRUCK.get_or_init(|| {
        let asset = Path::new(env!("CARGO_MANIFEST_DIR")).join(K10.file);
        let bytes = std::fs::read(&asset).map_err(|error| format!("{}: {error}", asset.display()))?;
        let revision = foreplay_assets::fernbank_cook::sha256_hex(&bytes);
        if revision != K10_SHA256 {
            return Err(format!("{} has revision {revision}; expected {K10_SHA256}", asset.display()));
        }
        let model = super::glb::parse_glb(&bytes).map_err(|error| format!("{}: {error}", asset.display()))?;
        eprintln!("[vehicle] loaded k10 GLB sha256 {revision}");
        let to_native = Mat4::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        let to_local = k10::native_to_local();
        let transform = to_local * to_native;
        let mut pieces = Vec::new();
        let mut wheels: [Vec<Piece>; 4] = Default::default();
        let mut batches = HashMap::new();
        let mut wheel_batches: [HashMap<_, _>; 4] = Default::default();
        for source in &model.prims {
            let name = source.path.first().map_or("", String::as_str);
            if name.starts_with("Stock ") {
                continue;
            }
            let kind = k10::classify(name);
            let mut prim = source.clone();
            for p in &mut prim.positions {
                *p = transform.transform_point3(*p);
            }
            for n in &mut prim.normals {
                *n = transform.transform_vector3(*n);
            }
            let region = match kind {
                Part::Body => match name {
                    n if n.starts_with("Glass_L") => Region::Glass(Pane::Left),
                    n if n.starts_with("Glass_R") => Region::Glass(Pane::Right),
                    "Glass_windshield" => Region::Glass(Pane::Windshield),
                    "Glass_sliding_rear" => Region::Glass(Pane::Rear),
                    n if n.starts_with("Hood_") => Region::Panel(PartKind::Hood),
                    n if n.starts_with("Tailgate_") => Region::Panel(PartKind::Trunk),
                    "L_door_skin" => Region::Panel(PartKind::DoorLeft),
                    "R_door_skin" => Region::Panel(PartKind::DoorRight),
                    _ => Region::Body,
                },
                Part::Wheel(_) => Region::Body,
                _ => Region::K10(kind),
            };
            let ids = 0..(prim.indices.len() / 3) as u32;
            match kind {
                Part::Wheel(i) => {
                    let hub = to_local.transform_point3(k10::hub(i));
                    for part in split_by_mat(cut(&prim, &ids.collect::<Vec<_>>(), hub, region), &prim) {
                        batch_k10_piece(&mut wheels[i], &mut wheel_batches[i], part);
                    }
                }
                Part::Leaf(i) => {
                    let z = to_local.transform_point3(k10::hub(i)).z;
                    let (front, rear): (Vec<_>, Vec<_>) = ids.partition(|&id| {
                        prim.indices[id as usize * 3..][..3].iter().map(|&i| prim.positions[i as usize].z).sum::<f32>() > 3.0 * z
                    });
                    for (ids, region) in [(front, region), (rear, Region::K10(Part::RearLeaf(i)))] {
                        if !ids.is_empty() {
                            for part in split_by_mat(cut(&prim, &ids, Vec3::ZERO, region), &prim) {
                                batch_k10_piece(&mut pieces, &mut batches, part);
                            }
                        }
                    }
                }
                _ => {
                    for part in split_by_mat(cut(&prim, &ids.collect::<Vec<_>>(), Vec3::ZERO, region), &prim) {
                        batch_k10_piece(&mut pieces, &mut batches, part);
                    }
                }
            }
        }
        if wheels.iter().any(Vec::is_empty) || !pieces.iter().any(|p| p.region == Region::K10(Part::Axle(0))) {
            return Err("stock K10 is missing its wheel or suspension meshes".into());
        }
        let (archetype, mut spec) = tune(Family::OffRoad);
        spec.mass_kg = 2220.0;
        spec.half_extents = [1.02, 0.57, 2.42];
        spec.cabin_height_m = 0.56;
        spec.track_half_x = k10::TRACK * 0.5;
        spec.wheelbase_half_z = k10::WB * 0.5;
        spec.wheel_radius_m = k10::R;
        spec.wheel_width_m = 0.279;
        spec.ride_offset = 0.0;
        spec.suspension_rest_m = 0.48 + k10::DROOP;
        spec.suspension_travel_m = 0.20;
        spec.brake_force_n = 20_700.0;
        spec.max_steer_rad = 30.0_f32.to_radians();
        let part_boxes = std::array::from_fn(|i| {
            let part = PartKind::ALL[i];
            if part.is_wheel() {
                let hub = to_local.transform_point3(k10::hub(i - PartKind::WheelFL.index()));
                (hub, Vec3::new(spec.wheel_width_m * 0.5, k10::R, k10::R))
            } else {
                foreplay_gameplay::vehicle::mesh::part_box(part, &spec)
            }
        });
        let triangles = pieces.iter().chain(wheels.iter().flatten()).map(|p| p.indices.len() / 3).sum();
        Ok(Arc::new(CarModel {
            def: K10,
            archetype,
            spec,
            pieces,
            wheels,
            wheel_radius: [k10::R; 4],
            part_boxes,
            origin: Vec3::ZERO,
            triangles,
        }))
    }).clone()
}

/// Preserve authored part and material boundaries without a draw call per GLB node.
fn batch_k10_piece(
    pieces: &mut Vec<Piece>,
    batches: &mut HashMap<(Region, u32, u32), usize>,
    piece: Piece,
) {
    if piece.textured() {
        pieces.push(piece);
        return;
    }
    let key = (piece.region, piece.mat, piece.aux.to_bits());
    if let Some(&index) = batches.get(&key) {
        let dest = &mut pieces[index];
        let base = dest.positions.len() as u32;
        dest.positions.extend(piece.positions);
        dest.normals.extend(piece.normals);
        dest.uvs.extend(piece.uvs);
        dest.colors.extend(piece.colors);
        dest.paint.extend(piece.paint);
        dest.indices.extend(piece.indices.into_iter().map(|i| i + base));
    } else {
        batches.insert(key, pieces.len());
        pieces.push(piece);
    }
}
