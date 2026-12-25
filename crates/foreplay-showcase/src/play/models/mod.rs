//! Imported SupraSurfer models (Andreas Xirtus, the Meshy townsfolk, props):
//! glTF import with PBR textures ([`import`]), skeletons with canonical
//! Mixamo-family bone names and retargeting ([`skel`]), baked clips and a
//! cross-fading player ([`clip`]), and CPU linear-blend skinning into
//! `Arc<Mesh>` drawn as [`TexturedDraw`]s ([`Instance`]).
//!
//! Everything here is optional: when [`crate::play::asset_root`] is `None`
//! the loaders return `None` and the game keeps its procedural stand-ins.

pub mod clip;
pub mod import;
pub mod skel;

use crate::mesh::{Mesh, Vertex};
use crate::play::TexturedDraw;
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use clip::{Clip, LocalPose};
use import::{Model, Opts, RawClip};
use skel::{Bone, Skel, Trs};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Clip baking rate.
pub const BAKE_FPS: f32 = 30.0;

/// The hero model file (see `characters/`). `andreas_xirtus_mixamo_all.glb`
/// won the side-by-side against `andreas-xirtus.glb` (see the module docs of
/// `play::hero`).
pub const HERO_FILE: &str = "characters/andreas_xirtus_mixamo_all.glb";
pub const HERO_ALT_FILE: &str = "characters/andreas-xirtus.glb";

pub fn asset(rel: &str) -> Option<PathBuf> {
    let p = crate::play::asset_root()?.join(rel);
    p.is_file().then_some(p)
}

/// A clip source: a skeleton and raw clips on it.
#[derive(Debug)]
pub struct AnimSource {
    pub skel: Arc<Skel>,
    pub clips: Vec<RawClip>,
}

impl AnimSource {
    pub fn load(rel: &str) -> Option<Self> {
        let m = import::load(&asset(rel)?, Opts { textures: false, ..Default::default() }).map_err(|e| crate::load_log::note(&format!("[models] {rel}: {e}"))).ok()?;
        Some(Self { skel: m.skel?, clips: m.clips })
    }
    pub fn get(&self, name: &str) -> Option<&RawClip> {
        self.clips.iter().find(|c| c.name == name)
    }
}

/// Shared clip sources: Andreas's own Walking/Running, the surf set
/// (`surf_anims.glb`, Mixamo names without the colon) and the blade set
/// (`sword.glb`).
#[derive(Debug)]
pub struct AnimLib {
    pub andreas: Option<AnimSource>,
    pub surf: Option<AnimSource>,
    pub sword: Option<AnimSource>,
    /// `anims/swim-techniques.glb`: 70 swim clips (strokes, treading, dives).
    pub swim: Option<AnimSource>,
}

/// The swim-techniques clips the hero uses, baked as `swim/<name>`.
pub const SWIM_CLIPS: [&str; 7] = ["CrawlForward", "BreaststrokeForward", "TreadWater01", "TreadWater03", "Dive01", "Resurface01", "BackstrokeForward"];

/// Loaded once per process (animation data only, a few MB).
pub fn anim_lib() -> Option<&'static AnimLib> {
    static LIB: OnceLock<Option<AnimLib>> = OnceLock::new();
    LIB.get_or_init(|| {
        crate::play::asset_root()?;
        Some(AnimLib { andreas: AnimSource::load(HERO_FILE), surf: AnimSource::load("anims/surf_anims.glb"), sword: AnimSource::load("anims/sword.glb"), swim: AnimSource::load("anims/swim-techniques.glb") })
    })
    .as_ref()
}

/// A skinned model with clips baked onto its skeleton.
#[derive(Debug)]
pub struct CharacterAsset {
    pub model: Model,
    pub skel: Arc<Skel>,
    pub clips: Vec<Clip>,
    /// Bind-pose height (scene units, feet to crown).
    pub height: f32,
    /// Lowest bind-pose point (the sole).
    pub floor: f32,
}

impl CharacterAsset {
    /// Import `rel` (relative to the asset root). Textures are capped at
    /// `max_tex` pixels.
    pub fn load(rel: &str, max_tex: u32) -> Option<Self> {
        let path = asset(rel)?;
        let model = import::load(&path, Opts { max_tex, textures: true }).map_err(|e| crate::load_log::note(&format!("[models] {rel}: {e}"))).ok()?;
        Self::from_model(model)
    }

    pub fn from_model(model: Model) -> Option<Self> {
        let skel = model.skel.clone()?;
        let (lo, hi) = model.bounds();
        Some(Self { skel, clips: Vec::new(), height: hi.y - lo.y, floor: lo.y, model })
    }

    /// Bake `raw` (on `src`) onto this skeleton under `name`.
    pub fn add_clip(&mut self, name: &str, raw: &RawClip, src: &Skel) {
        let mut c = Clip::bake(raw, src, &self.skel, BAKE_FPS);
        c.name = name.to_string();
        self.clips.retain(|k| k.name != name);
        self.clips.push(c);
    }

    /// Bake every clip of a source, optionally prefixed.
    pub fn add_all(&mut self, src: &AnimSource, prefix: &str) {
        for raw in &src.clips {
            self.add_clip(&format!("{prefix}{}", raw.name), raw, &src.skel);
        }
    }

    pub fn clip(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }

    /// The file's own clips that actually move (Meshy exports a 1-frame bind
    /// "clip" on unanimated rigs).
    pub fn own_clips(&self) -> Vec<&RawClip> {
        self.model.clips.iter().filter(|c| c.duration > 0.1 && c.tracks.iter().any(|t| t.times.len() > 2)).collect()
    }
}

/// A posed copy of a [`CharacterAsset`]: skinned meshes reused every frame.
pub struct Instance {
    pub asset: Arc<CharacterAsset>,
    meshes: Vec<Arc<Mesh>>,
    local: Vec<Trs>,
    /// Scene-space joint matrices of the last pose.
    pub globals: Vec<Mat4>,
    skin: Vec<Mat4>,
    /// The last pose's skinning matrices for the GPU skinner (when it is on,
    /// `meshes` stay in the bind pose).
    gpu_mats: Option<Arc<Vec<Mat4>>>,
    /// GPU skin sources of the skinned parts (by part index), made on first use.
    gpu_parts: Vec<Option<Arc<dyn crate::gpu_skin::SkinSource>>>,
}

/// One skinned part of an imported character, as a GPU skin source.
struct PartSkin {
    asset: Arc<CharacterAsset>,
    part: usize,
}

impl crate::gpu_skin::SkinSource for PartSkin {
    fn vertices(&self) -> &[Vertex] {
        &self.asset.model.parts[self.part].mesh.vertices
    }
    fn influences(&self) -> Vec<([u32; 4], [f32; 4])> {
        self.asset.model.parts[self.part].weights.iter().map(|w| (w.j.map(u32::from), w.w)).collect()
    }
}

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Instance").field("model", &self.asset.model.name).finish()
    }
}

impl Instance {
    pub fn new(asset: Arc<CharacterAsset>) -> Self {
        let meshes = asset.model.parts.iter().map(|p| p.mesh.clone()).collect();
        let globals = asset.skel.rest_global.clone();
        Self { asset, meshes, local: Vec::new(), globals, skin: Vec::new(), gpu_mats: None, gpu_parts: Vec::new() }
    }

    pub fn skel(&self) -> &Skel {
        &self.asset.skel
    }

    /// Pose (FK) and skin every skinned part.
    pub fn pose(&mut self, pose: &LocalPose) {
        let a = self.asset.clone();
        let sk = &a.skel;
        pose.to_trs(sk, &mut self.local);
        sk.globals(&self.local, &mut self.globals);
        self.skin.clear();
        self.skin.extend(self.globals.iter().zip(&a.model.inv_bind).map(|(g, ib)| *g * *ib));
        if crate::gpu_skin::enabled() {
            self.gpu_mats = Some(Arc::new(self.skin.clone()));
            return;
        }
        self.gpu_mats = None;
        for (k, part) in a.model.parts.iter().enumerate() {
            if part.weights.is_empty() {
                continue;
            }
            // `make_mut` moves the mesh to a fresh allocation while the
            // renderer holds a Weak to it, so a re-skinned mesh never hits a
            // stale GPU cache entry.
            let out = Arc::make_mut(&mut self.meshes[k]);
            skin_into(&self.skin, &part.mesh.vertices, &part.weights, &mut out.vertices);
        }
    }

    /// Textured draws of the last pose, placed by `model` (scene -> world).
    pub fn draws(&mut self, model: Mat4, out: &mut Vec<TexturedDraw>) {
        if self.gpu_parts.len() != self.asset.model.parts.len() {
            self.gpu_parts = (0..self.asset.model.parts.len())
                .map(|k| (!self.asset.model.parts[k].weights.is_empty()).then(|| Arc::new(PartSkin { asset: self.asset.clone(), part: k }) as Arc<dyn crate::gpu_skin::SkinSource>))
                .collect();
        }
        for (k, part) in self.asset.model.parts.iter().enumerate() {
            let m = &self.asset.model.materials[part.material];
            let skin = self.gpu_mats.as_ref().zip(self.gpu_parts[k].as_ref()).map(|(mats, src)| crate::gpu_skin::SkinRef { source: src.clone(), mats: mats.clone() });
            let mesh = if skin.is_some() { part.mesh.clone() } else { self.meshes[k].clone() };
            out.push(TexturedDraw { mesh, model, albedo: m.albedo.clone(), normal: m.normal.clone(), metal_rough: m.metal_rough.clone(), blend: m.blend, wet: 0.0, skin });
        }
    }

    /// Scene-space transform of a bone in the last pose.
    pub fn bone(&self, b: Bone) -> Option<Mat4> {
        self.asset.skel.bone(b).map(|j| self.globals[j])
    }

    /// Scene-space rotation of a bone relative to its rest orientation
    /// (`G * G_rest^-1`: identity in the rest pose).
    pub fn bone_delta(&self, b: Bone) -> Option<Quat> {
        let j = self.asset.skel.bone(b)?;
        let g = self.globals[j].to_scale_rotation_translation().1;
        Some((g * self.asset.skel.rest_rot[j].inverse()).normalize())
    }
}

/// CPU linear-blend skinning (split over threads for big meshes).
pub fn skin_into(mats: &[Mat4], src: &[Vertex], w: &[import::Weights], dst: &mut Vec<Vertex>) {
    if dst.len() != src.len() {
        *dst = src.to_vec();
    }
    let work = |src: &[Vertex], w: &[import::Weights], dst: &mut [Vertex]| {
        for ((s, i), d) in src.iter().zip(w).zip(dst.iter_mut()) {
            let mut m = Mat4::ZERO;
            for k in 0..4 {
                if i.w[k] > 0.0 {
                    if let Some(mj) = mats.get(i.j[k] as usize) {
                        m += *mj * i.w[k];
                    }
                }
            }
            d.pos = m.transform_point3(Vec3::from(s.pos)).to_array();
            d.normal = (Mat3::from_mat4(m) * Vec3::from(s.normal)).normalize_or_zero().to_array();
        }
    };
    let n = src.len();
    let threads = if n > 24_000 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 4) } else { 1 };
    if threads == 1 {
        work(src, w, dst);
        return;
    }
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for ((s, i), d) in src.chunks(chunk).zip(w.chunks(chunk)).zip(dst.chunks_mut(chunk)) {
            sc.spawn(move || work(s, i, d));
        }
    });
}

/// Skeleton of our procedural 30-joint rig (bind rotations identity, A-pose
/// arms), so its poses can be retargeted onto imported rigs.
pub fn procedural_skel(sk: &crate::play::hero::rig::Skeleton) -> Skel {
    use crate::play::hero::rig::{JOINT_NAMES, NJ, PARENT};
    let joints = (0..NJ)
        .map(|j| skel::Joint { name: JOINT_NAMES[j].to_string(), parent: (j != 0).then_some(PARENT[j]), rest: Trs { t: sk.offset(j), ..Default::default() } })
        .collect();
    Skel::new(joints, vec![Mat4::IDENTITY; NJ])
}

/// Local transforms of a procedural pose on [`procedural_skel`].
pub fn procedural_local(sk: &crate::play::hero::rig::Skeleton, pose: &crate::play::hero::rig::Pose, out: &mut Vec<Trs>) {
    use crate::play::hero::rig::{HIPS, NJ};
    out.clear();
    out.extend((0..NJ).map(|j| Trs { t: sk.offset(j) + if j == HIPS { pose.hips } else { Vec3::ZERO }, r: pose.rot[j], s: Vec3::ONE }));
}

/// A static (rigid) prop as an untextured island mesh, e.g. the surfboard.
pub fn load_prop_mesh(rel: &str, material: u32) -> Option<Mesh> {
    let m = import::load(&asset(rel)?, Opts { textures: false, ..Default::default() }).ok()?;
    Some(m.merged_mesh(material))
}

/// Load the hero: the model plus every clip it uses, baked onto its rig.
/// Returns `None` without assets.
pub fn hero_asset() -> Option<Arc<CharacterAsset>> {
    static HERO: OnceLock<Option<Arc<CharacterAsset>>> = OnceLock::new();
    HERO.get_or_init(|| {
        let t0 = std::time::Instant::now();
        // FP_HERO_MODEL swaps the file (side-by-side comparisons)
        let file = std::env::var("FP_HERO_MODEL").unwrap_or_else(|_| HERO_FILE.to_string());
        let mut a = CharacterAsset::load(&file, 2048)?;
        bake_standard(&mut a, true);
        crate::load_log::note(&format!("[models] hero {} ({} tris, {} clips) in {:?}", file, a.model.triangle_count(), a.clips.len(), t0.elapsed()));
        Some(Arc::new(a))
    })
    .clone()
}

/// Bake the shared clip set onto `a`: own Walking/Running (else Andreas's,
/// retargeted), the surf set as `surf/<name>` and, for the hero, the blade
/// set as `sword/<name>`.
pub fn bake_standard(a: &mut CharacterAsset, hero: bool) {
    let own: Vec<RawClip> = a.own_clips().into_iter().cloned().collect();
    let skel = a.skel.clone();
    for raw in &own {
        a.add_clip(&raw.name, raw, &skel);
    }
    let lib = anim_lib();
    if let Some(src) = lib.and_then(|l| l.andreas.as_ref()) {
        for name in ["Walking", "Running"] {
            if a.clip(name).is_none() {
                if let Some(raw) = src.get(name) {
                    a.add_clip(name, raw, &src.skel);
                }
            }
        }
    }
    if let Some(src) = lib.and_then(|l| l.surf.as_ref()) {
        if hero {
            a.add_all(src, "surf/");
        } else {
            for n in ["wave", "dance", "fistpump", "joyful", "taunt", "victory"] {
                if let Some(raw) = src.get(n) {
                    a.add_clip(&format!("surf/{n}"), raw, &src.skel);
                }
            }
        }
    }
    if hero {
        if let Some(src) = lib.and_then(|l| l.sword.as_ref()) {
            a.add_all(src, "sword/");
        }
        if let Some(src) = lib.and_then(|l| l.swim.as_ref()) {
            for n in SWIM_CLIPS {
                if let Some(raw) = src.get(n) {
                    a.add_clip(&format!("swim/{n}"), raw, &src.skel);
                }
            }
        }
    }
}

/// Every NPC model file (relative to the asset root).
pub const NPC_FILES: [&str; 14] = [
    "npcs/Rigged Man in Swim Trunks.glb",
    "npcs/Rigged Man in Swim Shorts.glb",
    "npcs/Rigged Woman in Swimsuit.glb",
    "npcs/summer_girl_rigged.glb",
    "npcs/tropical_girl_rigged.glb",
    "npcs/hawaiian_shirt_man_rigged.glb",
    "npcs/Rigged Man in Hawaiian Tank Top.glb",
    "npcs/Rigged Senior Man.glb",
    "npcs/Casual Woman Rigged.glb",
    "npcs/Athletic Man Rigged.glb",
    "npcs/SwimmerRigged.glb",
    "npcs/Rigged Tropical Shirt Man.glb",
    "npcs/Meshy_AI_Beach_Heiress_Rigged_20261217_animate.glb",
    "npcs/Meshy_AI_Beach_Mom_30k_Rigged_v2_20261217_animate.glb",
];

/// Load one townsperson model with 1K textures and the NPC clip set.
pub fn npc_asset(rel: &str) -> Option<Arc<CharacterAsset>> {
    let t0 = std::time::Instant::now();
    let mut a = CharacterAsset::load(rel, 1024)?;
    bake_standard(&mut a, false);
    if std::env::var_os("FP_MODELS_VERBOSE").is_some() {
        crate::load_log::note(&format!("[models] npc {rel} ({} tris, {} clips) in {:?}", a.model.triangle_count(), a.clips.len(), t0.elapsed()));
    }
    Some(Arc::new(a))
}

/// Path helper for tests and tools.
pub fn exists(rel: &str) -> bool {
    asset(rel).is_some_and(|p| Path::new(&p).is_file())
}

#[cfg(test)]
mod tests;
