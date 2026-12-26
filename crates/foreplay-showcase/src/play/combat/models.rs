//! Andreas's weapon models (SupraSurfer `weapons/`), fitted to the grip frame.
//!
//! - carbine: `m4_fp.glb` (the rifle body of the first-person rig; the
//!   spare magazine and the baked arms are dropped: our arms are the IK arms),
//! - marksman rifle: `sniper_tp_v2.glb` (third person) / `sniper_fp_v2.glb`,
//! - coil gun: `coil_tp_v2.glb` / `coil_fp_v2.glb`.
//!
//! The `*_fp_v2` rigs only make sense posed by their animations (the gun
//! bones' rest pose is ~40x off scale), so when the first-person body does
//! not come out the same length as the third-person one, the first-person
//! view uses the third-person mesh (same texture set).
//!
//! Each model is turned so the barrel is +Z and up is +Y, scaled to real
//! length, and shifted so the origin sits in the palm on the pistol grip.
//! The grip, muzzle, sight line and support-hand points are measured from
//! the geometry: the bore line is the centre of the muzzle slice, the pistol
//! grip is the rear-most deep protrusion below the bore in the rear half.
//!
//! First-person pieces are stored mirrored in X (with flipped winding): the
//! viewmodel's camera frame is a reflection (+X = screen right), the hand
//! socket in third person is a proper rotation.

use super::meshes::GunGeometry;
use super::weapons::WeaponKind;
use crate::mesh::{mat, Mesh, Vertex};
use crate::play::drive::glb::{self, Prim};
use crate::play::{asset_root, DynDraw, TexturedDraw, Texture};
use bevy_math::{Mat4, Vec3};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// One drawable part of a weapon model (grip frame).
#[derive(Clone)]
pub struct WeaponPiece {
    pub mesh: Arc<Mesh>,
    pub albedo: Option<Texture>,
    pub normal: Option<Texture>,
    pub metal_rough: Option<Texture>,
    pub blend: bool,
}

impl WeaponPiece {
    /// Push this piece at `m` (textured or island-material draw).
    pub fn emit(&self, m: Mat4, dyn_out: &mut Vec<DynDraw>, tex_out: &mut Vec<TexturedDraw>) {
        match &self.albedo {
            Some(a) => tex_out.push(TexturedDraw { mesh: self.mesh.clone(), model: m, albedo: a.clone(), normal: self.normal.clone(), metal_rough: self.metal_rough.clone(), blend: self.blend, wet: 0.0, skin: None }),
            None => dyn_out.push(DynDraw { skin: None, mesh: self.mesh.clone(), model: m }),
        }
    }
}

/// A fitted weapon model.
pub struct WeaponModel {
    pub file: &'static str,
    /// Third-person pieces (proper rotation, +X = the gun's left).
    pub tp: Vec<WeaponPiece>,
    /// First-person pieces (mirrored X, for the camera-frame viewmodel).
    pub fp: Vec<WeaponPiece>,
    pub geo: GunGeometry,
    /// Overall length (m).
    pub length: f32,
    pub triangles: usize,
}

impl std::fmt::Debug for WeaponModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeaponModel").field("file", &self.file).field("geo", &self.geo).field("length", &self.length).finish()
    }
}

struct Src {
    tp: &'static str,
    fp: Option<&'static str>,
    /// Barrel and up directions in the source file.
    fwd: Vec3,
    up: Vec3,
    /// Real overall length (m); `None` keeps the file's scale.
    length: Option<f32>,
}

fn src(kind: WeaponKind) -> Option<Src> {
    match kind {
        WeaponKind::Rifle => Some(Src { tp: "weapons/m4_fp.glb", fp: None, fwd: Vec3::Z, up: Vec3::Y, length: None }),
        WeaponKind::Sniper => Some(Src { tp: "weapons/sniper_tp_v2.glb", fp: Some("weapons/sniper_fp_v2.glb"), fwd: Vec3::Z, up: Vec3::Y, length: Some(1.18) }),
        WeaponKind::Coil => Some(Src { tp: "weapons/coil_tp_v2.glb", fp: Some("weapons/coil_fp_v2.glb"), fwd: Vec3::NEG_X, up: Vec3::Y, length: Some(0.95) }),
        _ => None,
    }
}

/// Parts of the source rigs that are not the gun.
fn keep(p: &Prim) -> bool {
    let m = p.material.name.to_ascii_lowercase();
    !(m.contains("arm") || m.contains("hand") || m.contains("glove") || p.path_has("Mag2") || p.path_has("v2_arms"))
}

/// The fitted model for `kind` (loaded once), if the models are present.
pub fn load(kind: WeaponKind) -> Option<Arc<WeaponModel>> {
    static CACHE: OnceLock<Mutex<HashMap<u8, Option<Arc<WeaponModel>>>>> = OnceLock::new();
    let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = kind as u8;
    if let Some(m) = c.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
        return m.clone();
    }
    let m = asset_root().filter(|_| src(kind).is_some()).and_then(|root| match fit(&root, kind) {
        Ok(m) => Some(Arc::new(m)),
        Err(e) => {
            eprintln!("suprasurfer weapon {kind:?}: {e}");
            None
        }
    });
    c.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key, m.clone());
    m
}

/// Source -> axis frame (x = up x fwd, y = up, z = fwd), unscaled.
fn axes(s: &Src) -> (Vec3, Vec3, Vec3) {
    let z = s.fwd.normalize();
    let y = (s.up - z * s.up.dot(z)).normalize();
    (y.cross(z), y, z)
}

fn gather(prims: &[Prim], x: Vec3, y: Vec3, z: Vec3) -> Vec<Vec3> {
    prims.iter().filter(|p| keep(p)).flat_map(|p| p.positions.iter().map(|v| Vec3::new(v.dot(x), v.dot(y), v.dot(z)))).collect()
}

/// Measure the grip frame on axis-frame points (already scaled to metres).
/// Returns (palm, geometry relative to the palm).
pub(crate) fn measure(pts: &[Vec3]) -> (Vec3, GunGeometry) {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in pts {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let len = hi.z - lo.z;
    let s_of = |p: &Vec3| (p.z - lo.z) / len.max(1e-4);
    // bore: centre of the muzzle slice
    let tip: Vec<&Vec3> = pts.iter().filter(|p| s_of(p) > 0.97).collect();
    let n = tip.len().max(1) as f32;
    let bore = tip.iter().fold(Vec3::ZERO, |a, p| a + **p) / n;
    let muzzle = Vec3::new(bore.x, bore.y, hi.z);
    // depth below the bore per slice
    const BINS: usize = 50;
    let mut low = [f32::MAX; BINS];
    let mut top = [f32::MIN; BINS];
    for p in pts {
        let b = ((s_of(p) * BINS as f32) as usize).min(BINS - 1);
        low[b] = low[b].min(p.y);
        top[b] = top[b].max(p.y);
    }
    let depth: Vec<f32> = low.iter().map(|l| if *l == f32::MAX { 0.0 } else { (bore.y - l).max(0.0) }).collect();
    let (b0, b1) = ((0.16 * BINS as f32) as usize, (0.55 * BINS as f32) as usize);
    let dmax = depth[b0..b1].iter().copied().fold(0.0, f32::max);
    let grip_bin = (b0..b1).find(|&b| depth[b] >= dmax * 0.6).unwrap_or((b0 + b1) / 2);
    let gz = lo.z + (grip_bin as f32 + 1.0) / BINS as f32 * len;
    let palm = Vec3::new(bore.x, bore.y - (depth[grip_bin] * 0.45).clamp(0.04, 0.085), gz);
    // sight line: top of the receiver / scope over the grip .. mid section
    let (s0, s1) = ((0.3 * BINS as f32) as usize, (0.62 * BINS as f32) as usize);
    let sight_y = top[s0..s1].iter().copied().fold(f32::MIN, f32::max) - 0.02;
    let geo = GunGeometry {
        muzzle: muzzle - palm,
        sight: Vec3::new(bore.x, sight_y, gz + 0.06) - palm,
        eject_port: Vec3::new(bore.x + 0.03, bore.y, gz + 0.08) - palm,
        support_grip: Vec3::new(bore.x, bore.y - 0.035, lo.z + 0.7 * len) - palm,
    };
    (palm, geo)
}

/// Convert the kept primitives to grip-frame pieces.
fn pieces(prims: &[Prim], to_axis: Mat4, mirror: bool) -> Vec<WeaponPiece> {
    let m = if mirror { Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)) * to_axis } else { to_axis };
    let nm = bevy_math::Mat3::from_mat4(m).inverse().transpose();
    prims
        .iter()
        .filter(|p| keep(p))
        .map(|p| {
            let mt = &p.material;
            let textured = mt.albedo.is_some();
            let glass = mt.blend && !textured;
            let vertices = p
                .positions
                .iter()
                .zip(&p.normals)
                .enumerate()
                .map(|(i, (v, nn))| {
                    let c = mt.base_color;
                    let (id, aux, wind) = if textured {
                        (mat::GLOSS_PAINT, mt.metallic, mt.roughness)
                    } else if glass {
                        (mat::GLASS_DARK, 0.0, 0.0)
                    } else if mt.metallic > 0.5 {
                        (mat::METAL, 0.6, 0.0)
                    } else {
                        (mat::GLOSS_PAINT, 0.0, 0.0)
                    };
                    Vertex {
                        pos: m.transform_point3(*v).to_array(),
                        normal: (nm * *nn).normalize_or(Vec3::Y).to_array(),
                        uv: p.uvs.get(i).copied().unwrap_or([0.0; 2]),
                        color: c,
                        mat: id,
                        aux,
                        wind,
                        ao: 1.0,
                    }
                })
                .collect();
            let mut indices = p.indices.clone();
            if mirror {
                for t in indices.chunks_exact_mut(3) {
                    t.swap(1, 2);
                }
            }
            WeaponPiece {
                mesh: Arc::new(Mesh { vertices, indices }),
                albedo: mt.albedo.clone(),
                normal: mt.normal.clone(),
                metal_rough: mt.metal_rough.clone(),
                blend: mt.blend,
            }
        })
        .collect()
}

fn fit(root: &std::path::Path, kind: WeaponKind) -> Result<WeaponModel, String> {
    let s = src(kind).ok_or("no model for this weapon")?;
    let tp = glb::load_cached(&root.join(s.tp))?;
    let (x, y, z) = axes(&s);
    let raw = gather(&tp.prims, x, y, z);
    if raw.is_empty() {
        return Err("empty model".into());
    }
    let (zlo, zhi) = raw.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.z), a.1.max(p.z)));
    let raw_len = zhi - zlo;
    let scale = s.length.map_or(1.0, |l| l / raw_len.max(1e-4));
    let pts: Vec<Vec3> = raw.iter().map(|p| *p * scale).collect();
    let (palm, geo) = measure(&pts);
    // source -> grip frame: rotate to axes, scale, move the palm to the origin
    let rot = Mat4::from_cols(Vec3::new(x.x, y.x, z.x).extend(0.0), Vec3::new(x.y, y.y, z.y).extend(0.0), Vec3::new(x.z, y.z, z.z).extend(0.0), bevy_math::Vec4::W);
    let to_grip = Mat4::from_translation(-palm) * Mat4::from_scale(Vec3::splat(scale)) * rot;
    let tp_pieces = pieces(&tp.prims, to_grip, false);
    // first person: the fp rig's body if it measures sane, else the tp mesh
    let fp_pieces = match s.fp.map(|f| glb::load_cached(&root.join(f))) {
        Some(Ok(fpm)) => {
            let fr = gather(&fpm.prims, x, y, z);
            let (a, b) = fr.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.z), a.1.max(p.z)));
            if fr.is_empty() || ((b - a) / raw_len - 1.0).abs() > 0.1 {
                pieces(&tp.prims, to_grip, true)
            } else {
                pieces(&fpm.prims, to_grip, true)
            }
        }
        _ => pieces(&tp.prims, to_grip, true),
    };
    let triangles = tp_pieces.iter().map(|p| p.mesh.indices.len() / 3).sum();
    Ok(WeaponModel { file: s.tp, tp: tp_pieces, fp: fp_pieces, geo, length: raw_len * scale, triangles })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weapon_models_fit_the_grip_frame() {
        if asset_root().is_none() {
            return;
        }
        for (kind, len) in [(WeaponKind::Rifle, (0.7, 1.0)), (WeaponKind::Sniper, (1.0, 1.3)), (WeaponKind::Coil, (0.8, 1.1))] {
            let m = load(kind).unwrap_or_else(|| panic!("{kind:?} model"));
            eprintln!("{kind:?}: {} len {:.2} tris {} geo {:?}", m.file, m.length, m.triangles, m.geo);
            assert!((len.0..len.1).contains(&m.length), "{kind:?} length {}", m.length);
            let g = m.geo;
            // the muzzle is ahead of the palm, on the bore above it; the
            // support hand between them; the sight above the bore
            assert!(g.muzzle.z > 0.35 && g.muzzle.z < m.length, "{kind:?} muzzle {:?}", g.muzzle);
            assert!(g.muzzle.y > 0.02 && g.muzzle.y < 0.12 && g.muzzle.x.abs() < 0.03, "{kind:?} bore {:?}", g.muzzle);
            assert!(g.support_grip.z > 0.1 && g.support_grip.z < g.muzzle.z);
            assert!(g.sight.y > g.muzzle.y);
            assert!(!m.tp.is_empty() && !m.fp.is_empty());
            assert!(m.tp.iter().any(|p| p.albedo.is_some()), "{kind:?} lost its textures");
            // grip frame: the palm sits in the model (some vertex within 6 cm)
            let near = m.tp.iter().flat_map(|p| p.mesh.vertices.iter()).map(|v| Vec3::from(v.pos).length()).fold(f32::MAX, f32::min);
            assert!(near < 0.06, "{kind:?}: palm {near} m from the model");
        }
    }
}
