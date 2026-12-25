//! Turns a body + look into a skinned island mesh: polygonises every piece
//! (head, hands, limbs, garments, hair, shoes) at its own resolution, paints
//! vertex colour and material, bakes SDF ambient occlusion and computes
//! four-bone skin weights from bone capsules.

use super::body::{eye_center, finger_segments, BodyField, Build, EYE_R, HEAD_C};
use super::look::*;
use super::rig::{self, arm_dir, palm_dir, Influence, Proportions, Skeleton, NJ};
use super::sdf::*;
use crate::mesh::{mat, Vertex};
use bevy_math::{Quat, Vec2, Vec3};

/// Material used for human skin. FABRIC with zero UVs shades as a matte,
/// back-lit (translucent) surface which reads as skin under the island sun.
pub const MAT_SKIN: u32 = mat::FABRIC;
/// Hair / beard: matte fabric shading; strand detail is painted.
pub const MAT_HAIR: u32 = mat::FABRIC;

/// Mesh resolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Detail {
    /// The player character: ~2 mm face, ~2 mm fingers.
    Hero,
    /// Townsfolk.
    Npc,
    /// Coarse (unit tests in debug builds).
    Coarse,
}

impl Detail {
    fn k(self) -> f32 {
        match self {
            Detail::Hero => 1.0,
            Detail::Npc => 1.65,
            Detail::Coarse => 4.5,
        }
    }
}

/// Who to build.
#[derive(Clone, Copy, Debug)]
pub struct Preset {
    pub prop: Proportions,
    pub build: Build,
    pub look: Look,
    /// Garment pattern: 0 plain, 1 horizontal stripes, 2 dots, 3 checks.
    pub pattern: u8,
}

impl Preset {
    pub fn andreas() -> Self {
        Self { prop: Proportions::andreas(), build: Build::andreas(), look: Look::andreas(), pattern: 0 }
    }
}

/// A skinned character mesh in the bind pose (character space, metres).
#[derive(Clone, Debug, Default)]
pub struct CharacterMesh {
    pub verts: Vec<Vertex>,
    pub infl: Vec<Influence>,
    pub idx: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Skin,
    Top,
    Bottom,
    Belt,
    Hair,
    Beard,
    Hat,
    Shoe,
}

struct Bones {
    segs: Vec<(usize, Vec3, Vec3, f32)>,
}

impl Bones {
    fn new(bf: &BodyField) -> Self {
        let j = &bf.j;
        let mut segs = vec![
            (rig::HIPS, Vec3::new(0.0, 0.86, -0.01), Vec3::new(0.0, 1.02, -0.01), 0.10),
            (rig::SPINE, Vec3::new(0.0, 1.04, 0.0), Vec3::new(0.0, 1.14, 0.0), 0.10),
            (rig::SPINE1, Vec3::new(0.0, 1.16, -0.01), Vec3::new(0.0, 1.26, -0.01), 0.11),
            (rig::CHEST, Vec3::new(0.0, 1.28, -0.01), Vec3::new(0.0, 1.44, -0.02), 0.12),
            (rig::NECK, j[rig::NECK], Vec3::new(0.0, 1.60, -0.012), 0.04),
            (rig::HEAD, Vec3::new(0.0, 1.66, 0.0), Vec3::new(0.0, 1.76, 0.0), 0.07),
        ];
        for side in [1.0f32, -1.0] {
            let l = side > 0.0;
            let (cl, ua, fa, ha) = if l { (rig::L_CLAV, rig::L_UARM, rig::L_FARM, rig::L_HAND) } else { (rig::R_CLAV, rig::R_UARM, rig::R_FARM, rig::R_HAND) };
            let (th, sh, ft, tb) = if l { (rig::L_THIGH, rig::L_SHIN, rig::L_FOOT, rig::L_TOE) } else { (rig::R_THIGH, rig::R_SHIN, rig::R_FOOT, rig::R_TOE) };
            segs.push((cl, j[cl] + Vec3::new(side * 0.03, 0.0, 0.0), j[ua] - arm_dir(side) * 0.035, 0.04));
            segs.push((ua, j[ua], j[fa], 0.04));
            segs.push((fa, j[fa], j[ha], 0.032));
            for (b, a, e) in finger_segments(bf, side) {
                let r = if b == ha { 0.018 } else { 0.006 };
                segs.push((b, a, e, r));
            }
            let fwd = Vec3::new(j[tb].x - j[ft].x, 0.0, j[tb].z - j[ft].z).normalize();
            segs.push((th, j[th], j[sh], 0.06));
            segs.push((sh, j[sh], j[ft], 0.04));
            segs.push((ft, j[ft] - fwd * 0.03, j[tb] - fwd * 0.01, 0.03));
            segs.push((tb, j[tb] + fwd * 0.012, j[tb] + fwd * 0.07, 0.02));
        }
        Self { segs }
    }

    /// Soft-min weights among `cand` bones.
    fn weights(&self, p: Vec3, cand: &[usize], k: f32) -> Influence {
        let mut best = [f32::MAX; NJ];
        for &(b, a, e, r) in &self.segs {
            if !cand.contains(&b) {
                continue;
            }
            let (d, _) = seg_dist(p, a, e);
            let d = (d - r * 0.6).max(0.0);
            best[b] = best[b].min(d);
        }
        let dmin = best.iter().cloned().fold(f32::MAX, f32::min);
        let mut ws: Vec<(usize, f32)> = (0..NJ).filter(|&b| best[b] < f32::MAX).map(|b| (b, (-(best[b] - dmin) / k).exp())).collect();
        ws.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ws.truncate(4);
        let tot: f32 = ws.iter().map(|w| w.1).sum();
        let mut inf = Influence::default();
        for (i, (b, w)) in ws.iter().enumerate() {
            inf.j[i] = *b as u8;
            inf.w[i] = w / tot;
        }
        // drop negligible weights
        let mut s = 0.0;
        for i in 0..4 {
            if inf.w[i] < 0.03 {
                inf.w[i] = 0.0;
            }
            s += inf.w[i];
        }
        for i in 0..4 {
            inf.w[i] /= s.max(1e-6);
        }
        inf
    }
}

fn single(b: usize) -> Influence {
    Influence { j: [b as u8, 0, 0, 0], w: [1.0, 0.0, 0.0, 0.0] }
}

/// Jaw share of a head-region point (head coordinates).
fn jaw_mask(q: Vec3) -> f32 {
    let below_mouth = sstep(-0.060, -0.068, q.y + 0.004 * (q.x / 0.03).powi(2));
    let front = sstep(-0.035, -0.005, q.z);
    let neck = sstep(-0.10, -0.12, q.y) * sstep(0.02, -0.02, q.z);
    (below_mouth * front * (1.0 - neck)).clamp(0.0, 1.0)
}

/// Build the skeleton and the skinned mesh for a preset.
pub fn build_character(pre: &Preset, detail: Detail) -> (Skeleton, CharacterMesh) {
    let sk = Skeleton::new(pre.prop);
    let s = sk.scale();
    let bf_store = BodyField::new(&sk, pre.build);
    let bf = &bf_store;
    let look = pre.look;
    let bones = Bones::new(&bf);
    let k = detail.k();
    let mut out = CharacterMesh::default();

    // ---------------- pieces
    let all = |p: Vec3| -> f32 {
        let mut d = bf.body(p);
        d = d.min(top_field(&bf, &look, p)).min(collar_field(&look, p));
        d = d.min(bottom_field(&bf, &look, p));
        if (p - HEAD_C).length() < 0.25 {
            d = d.min(hair_field(&look, p)).min(hat_field(&look, p));
        }
        d
    };
    let cov = |p: Vec3| -> f32 { -covered(&bf, &look, p) - 0.016 };
    let head_r = |p: Vec3| 1.505 - p.y;
    let arm_r = |p: Vec3, side: f32| {
        let (ua, ha) = if side > 0.0 { (rig::L_UARM, rig::L_HAND) } else { (rig::R_UARM, rig::R_HAND) };
        let a = arm_dir(side);
        (bf.j[ua] - p).dot(a).max(capsule(p, bf.j[ua], bf.j[ha] + a * 0.3, 0.13))
    };
    let wrist_r = |p: Vec3, side: f32| {
        let ha = if side > 0.0 { rig::L_HAND } else { rig::R_HAND };
        (bf.j[ha] - arm_dir(side) * 0.004 - p).dot(arm_dir(side))
    };
    let hand_reg = |p: Vec3, side: f32| wrist_r(p, side).max(arm_r(p, side));
    let foot_r = |p: Vec3| p.y - 0.10;

    type F<'a> = Box<dyn Fn(Vec3) -> f32 + Sync + 'a>;
    let mut pieces: Vec<(Kind, F, Vec3, Vec3, f32, &str)> = Vec::new();
    let hb = (Vec3::new(-0.115, 1.49, -0.135), Vec3::new(0.115, 1.84, 0.152));
    // the head piece dips 3 mm under the neck cut so no seam opens between pieces
    pieces.push((Kind::Skin, Box::new(|p| bf.body(p).max(head_r(p) - 0.003).max(cov(p))), hb.0 - Vec3::Y * 0.004, hb.1, 0.0021, "head"));
    for side in [1.0f32, -1.0] {
        let ha = if side > 0.0 { rig::L_HAND } else { rig::R_HAND };
        let wr = bf.j[ha];
        let a = arm_dir(side);
        let hc = wr + a * 0.085;
        pieces.push((
            Kind::Skin,
            Box::new(move |p| bf.body(p).max(-head_r(p)).max(arm_r(p, side)).max(wrist_r(p, side)).max(cov(p))),
            hc - Vec3::splat(0.125),
            hc + Vec3::splat(0.125),
            0.0019,
            "hand",
        ));
        let x0 = if side > 0.0 { 0.0 } else { -0.26 };
        if matches!(look.shoes, Shoes::Barefoot | Shoes::Sandals) {
            pieces.push((
                Kind::Skin,
                Box::new(move |p| bf.body(p).max(-head_r(p)).max(-p.x * side).max(foot_r(p)).max(cov(p))),
                Vec3::new(x0, -0.01, -0.12),
                Vec3::new(x0 + 0.26, 0.12, 0.22),
                0.0028,
                "foot",
            ));
        }
        if look.shoes != Shoes::Barefoot {
            pieces.push((Kind::Shoe, Box::new(move |p| shoe_field(&look, &bf, p, side)), Vec3::new(x0, -0.01, -0.12), Vec3::new(x0 + 0.26, 0.20, 0.25), 0.0032, "shoe"));
        }
    }
    // torso + limbs in one piece (no visible seams across exposed skin)
    pieces.push((
        Kind::Skin,
        Box::new(|p| bf.body(p).max(-head_r(p)).max(-hand_reg(p, 1.0)).max(-hand_reg(p, -1.0)).max(-foot_r(p)).max(cov(p))),
        Vec3::new(-0.52, 0.08, -0.20),
        Vec3::new(0.52, 1.53, 0.20),
        0.0042,
        "body",
    ));
    if look.top != Top::None {
        // full-length garments (wetsuit legs) reach the ankles
        let y0 = if look.top == Top::Wetsuit { 0.05 } else { 0.40 };
        pieces.push((Kind::Top, Box::new(|p| top_field(&bf, &look, p)), Vec3::new(-0.62, y0, -0.21), Vec3::new(0.62, 1.58, 0.21), 0.0058, "top"));
    }
    if look.top == Top::Jacket {
        pieces.push((Kind::Top, Box::new(|p| collar_field(&look, p)), Vec3::new(-0.10, 1.44, -0.13), Vec3::new(0.10, 1.585, 0.09), 0.0024, "collar"));
    }
    if look.bottom != Bottom::None {
        pieces.push((Kind::Bottom, Box::new(|p| bottom_field(&bf, &look, p)), Vec3::new(-0.28, 0.05, -0.19), Vec3::new(0.28, 1.07, 0.19), 0.0060, "bottom"));
        pieces.push((Kind::Belt, Box::new(|p| belt_field(&look, &bf, p)), Vec3::new(-0.20, 0.97, -0.16), Vec3::new(0.20, 1.05, 0.17), 0.003, "belt"));
    }
    if look.hair != Hair::Bald {
        let lo = if look.hair == Hair::Long { Vec3::new(-0.14, 1.45, -0.18) } else { hb.0 };
        pieces.push((Kind::Hair, Box::new(|p| hair_field(&look, p)), lo, hb.1 + Vec3::new(0.02, 0.03, 0.0), 0.0024, "hair"));
    }
    if matches!(look.beard, Beard::Short | Beard::Full) {
        pieces.push((Kind::Beard, Box::new(|p| beard_field(&look, &bf, p)), Vec3::new(-0.10, 1.56, -0.06), Vec3::new(0.10, 1.70, 0.14), 0.0020, "beard"));
    }
    if look.hat != Hat::None {
        pieces.push((Kind::Hat, Box::new(|p| hat_field(&look, p)), Vec3::new(-0.23, 1.68, -0.24), Vec3::new(0.23, 1.89, 0.24), 0.003, "hat"));
    }

    for (kind, f, lo, hi, vox, name) in &pieces {
        let t = std::time::Instant::now();
        let mut surf = polygonize(f, *lo, *hi, vox * k);
        if *kind == Kind::Skin {
            // shade with the uncut body so piece boundaries are seamless
            let e = vox * k * 0.35;
            let body = |p: Vec3| bf.body(p);
            let fixed: Vec<Vec3> = par_map(surf.pos.len(), |i| gradient(&body, surf.pos[i], e).try_normalize().unwrap_or(surf.nrm[i]));
            surf.nrm = fixed;
        }
        let base = out.verts.len() as u32;
        let ao_scale = match (*kind, *name) {
            (Kind::Skin, "head") | (Kind::Skin, "hand") | (Kind::Beard, _) => 0.022,
            (Kind::Hair, _) => 0.03,
            _ => 0.05,
        };
        let n = surf.pos.len();
        let results: Vec<(Vertex, Influence)> = par_map(n, |i| {
            let p = surf.pos[i];
            let nrm = surf.nrm[i];
            let ao = sdf_ao(&all, p + nrm * 0.0005, nrm, ao_scale);
            let (col, m, uv, aux) = paint(*kind, name, &bf, &look, pre.pattern, p, nrm);
            let inf = influence(*kind, name, &bones, &bf, p);
            let v = Vertex {
                pos: (p * s).to_array(),
                normal: nrm.to_array(),
                uv: uv.to_array(),
                color: [col.x, col.y, col.z, 1.0],
                mat: m,
                aux,
                wind: 0.0,
                // faces are lit softly: deep AO turns small creases into dark streaks
                ao: if *name == "head" { 0.58 + 0.42 * ao } else { 0.25 + 0.75 * ao }.clamp(0.0, 1.0),
            };
            (v, inf)
        });
        for (v, inf) in results {
            out.verts.push(v);
            out.infl.push(inf);
        }
        out.idx.extend(surf.idx.iter().map(|i| i + base));
        if std::env::var_os("HERO_BUILD_LOG").is_some() {
            crate::load_log::note(&format!("[hero] {name}: {} verts {} tris in {:?}", n, surf.idx.len() / 3, t.elapsed()));
        }
    }

    // ---------------- eyes
    for side in [1.0f32, -1.0] {
        let c = HEAD_C + eye_center(side, &bf.face);
        let fwd = (Quat::from_rotation_y(side * 0.06) * Vec3::Z).normalize();
        append_eye(&mut out, c, fwd, EYE_R, lin(look.eye_color), s, detail);
    }
    (sk, out)
}

fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).clamp(1, 8);
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let mut hs = Vec::new();
        for t in 0..threads {
            let f = &f;
            let a = t * chunk;
            let b = ((t + 1) * chunk).min(n);
            hs.push(s.spawn(move || (a..b).map(f).collect::<Vec<T>>()));
        }
        hs.into_iter().flat_map(|h| h.join().expect("worker")).collect()
    })
}

fn influence(kind: Kind, name: &str, bones: &Bones, bf: &BodyField, p: Vec3) -> Influence {
    use rig::*;
    const TORSO: [usize; 6] = [HIPS, SPINE, SPINE1, CHEST, NECK, HEAD];
    match kind {
        Kind::Hair | Kind::Hat => single(HEAD),
        Kind::Beard => head_jaw(bf, p),
        Kind::Shoe => bones.weights(p, &[L_FOOT, L_TOE, R_FOOT, R_TOE, L_SHIN, R_SHIN], 0.012),
        Kind::Bottom | Kind::Belt => bones.weights(p, &[HIPS, SPINE, L_THIGH, R_THIGH, L_SHIN, R_SHIN, L_FOOT, R_FOOT], 0.03),
        Kind::Top => {
            let c = [HIPS, SPINE, SPINE1, CHEST, NECK, L_CLAV, R_CLAV, L_UARM, R_UARM, L_FARM, R_FARM, L_THIGH, R_THIGH, L_SHIN, R_SHIN];
            bones.weights(p, &c, 0.028)
        }
        Kind::Skin => match name {
            "head" => {
                if p.y > 1.60 {
                    head_jaw(bf, p)
                } else {
                    let w = bones.weights(p, &[NECK, HEAD, CHEST], 0.03);
                    if w.j.contains(&(HEAD as u8)) && p.y > 1.56 { blend_jaw(w, bf, p) } else { w }
                }
            }
            "hand" => bones.weights(p, &[L_FARM, L_HAND, L_FING1, L_FING2, L_THUMB, R_FARM, R_HAND, R_FING1, R_FING2, R_THUMB], 0.006),
            "foot" => bones.weights(p, &[HIPS, L_THIGH, R_THIGH, L_SHIN, R_SHIN, L_FOOT, R_FOOT, L_TOE, R_TOE], 0.02),
            _ => {
                let mut c: Vec<usize> = TORSO.to_vec();
                c.extend([L_CLAV, R_CLAV, L_UARM, R_UARM, L_FARM, R_FARM, L_HAND, R_HAND, L_THIGH, R_THIGH, L_SHIN, R_SHIN, L_FOOT, R_FOOT]);
                bones.weights(p, &c, 0.028)
            }
        },
    }
}

fn head_jaw(_bf: &BodyField, p: Vec3) -> Influence {
    let m = jaw_mask(p - HEAD_C);
    if m < 0.01 {
        single(rig::HEAD)
    } else {
        Influence { j: [rig::HEAD as u8, rig::JAW as u8, 0, 0], w: [1.0 - m, m, 0.0, 0.0] }
    }
}

fn blend_jaw(w: Influence, _bf: &BodyField, p: Vec3) -> Influence {
    let m = jaw_mask(p - HEAD_C);
    let mut out = w;
    for i in 0..4 {
        if out.j[i] == rig::HEAD as u8 && out.w[i] > 0.0 {
            let hw = out.w[i];
            out.w[i] = hw * (1.0 - m);
            // put the jaw share into a free slot
            if let Some(f) = (0..4).find(|&k| out.w[k] == 0.0) {
                out.j[f] = rig::JAW as u8;
                out.w[f] = hw * m;
            } else {
                out.w[i] = hw;
            }
        }
    }
    out
}

// ------------------------------------------------------------ painting

/// Hue-preserving floor so near-black dyes still read as cloth.
fn dye(hex: u32) -> Vec3 {
    let c = lin(hex);
    let m = c.max_element().max(1e-4);
    c.max(c / m * 0.05) * 1.25
}

fn noise_tone(p: Vec3, f: f32, seed: u32) -> f32 {
    fbm3(p * f, 3, seed) - 0.5
}

/// (colour, material, uv, aux) for a surface point.
fn paint(kind: Kind, name: &str, bf: &BodyField, look: &Look, pattern: u8, p: Vec3, n: Vec3) -> (Vec3, u32, Vec2, f32) {
    match kind {
        Kind::Skin => (skin_color(name, bf, look, p, n), MAT_SKIN, Vec2::ZERO, 0.0),
        Kind::Top => {
            let mut c = dye(look.top_color);
            c = garment_pattern(c, lin(look.accent), pattern, p);
            c *= 1.0 + noise_tone(p, 9.0, 3) * 0.16;
            if look.top == Top::Jacket {
                c = jacket_trim(bf, look, p, n, c);
            }
            let uv = if look.top == Top::Jacket || look.top == Top::Wetsuit { Vec2::ZERO } else { Vec2::new(p.x + p.z, p.y) };
            let m = if look.top == Top::Wetsuit { mat::SKIN } else { mat::FABRIC };
            (c, m, uv, 0.0)
        }
        Kind::Bottom => {
            let mut c = dye(look.bottom_color) * (1.0 + noise_tone(p, 8.0, 5) * 0.18);
            if look.bottom == Bottom::SwimShorts {
                c = garment_pattern(c, lin(look.accent), 2, p);
            }
            // faded thighs / knees on trousers
            if look.bottom == Bottom::Trousers {
                c *= 1.0 + 0.10 * sstep(0.02, 0.07, p.z) * sstep(0.35, 0.75, p.y);
                // side seam
                let seam = (p.x.abs() - (bf.j[rig::L_THIGH].x + 0.06)).abs();
                c *= 1.0 - 0.25 * sstep(0.004, 0.0, seam) * sstep(-0.02, 0.0, -p.z.abs() + 0.02);
            }
            (c, mat::FABRIC, Vec2::new(p.x + p.z * 0.7, p.y), 0.0)
        }
        Kind::Belt => {
            let buckle = p.x.abs() < 0.022 && p.z > 0.05;
            if buckle {
                (Vec3::new(0.55, 0.52, 0.45), mat::METAL, Vec2::ZERO, 0.0)
            } else {
                (lin(0x3a2618), mat::SKIN, Vec2::ZERO, 0.0)
            }
        }
        Kind::Hair | Kind::Beard => {
            let q = p - HEAD_C;
            let base = dye(look.hair_color) * 1.2;
            let strand = vnoise3(Vec3::new(q.x * 600.0, q.y * 250.0, q.z * 120.0), 51);
            let clump = fbm3(Vec3::new(q.x * 95.0, q.y * 70.0 + q.z * 20.0, q.z * 26.0), 3, 17);
            let mut c = base * (0.55 + 0.55 * strand + 0.4 * (clump - 0.5));
            // sun-lightened tips on top
            c += Vec3::new(0.06, 0.035, 0.02) * sstep(0.08, 0.12, q.y) * strand * (base.length() < 0.2) as u8 as f32;
            if kind == Kind::Beard {
                c *= 0.9;
            }
            (c, MAT_HAIR, Vec2::ZERO, 0.0)
        }
        Kind::Hat => {
            let c = lin(look.hat_color) * (1.0 + noise_tone(p, 20.0, 61) * 0.2);
            (c, mat::FABRIC, Vec2::new(p.x * 1.3 + p.z, p.y + p.z), 0.0)
        }
        Kind::Shoe => {
            let sole_h = if look.shoes == Shoes::Boots { 0.032 } else { 0.028 };
            if p.y < sole_h - 0.001 || look.shoes == Shoes::Sandals && p.y < 0.019 {
                let c = if look.shoes == Shoes::Boots { lin(0x2a1d14) } else { lin(0xe8e4da) * (1.0 - 0.5 * sstep(0.006, 0.0, p.y)) };
                (c, mat::FABRIC, Vec2::ZERO, 0.0)
            } else {
                let mut c = dye(look.shoe_color) * (1.0 + noise_tone(p, 30.0, 71) * 0.15);
                if look.shoes == Shoes::Sneakers {
                    // accent side flash
                    let side_on = n.x.abs() > 0.55;
                    let band = (p.y - (0.045 + (p.z - 0.0) * 0.25)).abs() < 0.007;
                    if side_on && band {
                        c = lin(look.accent);
                    }
                    // laces
                    if n.y > 0.55 && p.y > 0.05 && (p.z * 160.0).sin() > 0.3 {
                        c = lin(0xd8d4cc);
                    }
                    // heel tab
                    if n.z < -0.6 && p.y > 0.06 {
                        c = lin(look.accent);
                    }
                }
                let m = if look.shoes == Shoes::Boots { mat::SKIN } else { mat::FABRIC };
                (c, m, Vec2::ZERO, 0.0)
            }
        }
    }
}

fn garment_pattern(base: Vec3, accent: Vec3, pattern: u8, p: Vec3) -> Vec3 {
    match pattern {
        1 => {
            let s = ((p.y * 2.0 * std::f32::consts::PI / 0.03).sin() > 0.2) as u8 as f32;
            base.lerp(accent, s)
        }
        2 => {
            let c = (p * 28.0).round() / 28.0;
            let d = (p - c).length();
            base.lerp(accent, sstep(0.009, 0.006, d) * (vnoise3(c * 50.0, 81) > 0.45) as u8 as f32)
        }
        3 => {
            let a = ((p.y * 60.0).sin() > 0.0) as u8 as f32;
            let b = (((p.x + p.z) * 60.0).sin() > 0.0) as u8 as f32;
            base.lerp(accent, (a + b) * 0.25)
        }
        _ => base,
    }
}

fn jacket_trim(bf: &BodyField, look: &Look, p: Vec3, n: Vec3, c: Vec3) -> Vec3 {
    let acc = lin(look.accent);
    let mut c = c;
    // zip: dark teeth with accent tape
    if p.z > 0.04 && p.y > 0.9 && p.y < 1.545 {
        let x = p.x.abs();
        if x < 0.0017 {
            return Vec3::splat(0.018);
        }
        if x < 0.0048 {
            return acc;
        }
    }
    for side in [1.0f32, -1.0] {
        let ua = if side > 0.0 { rig::L_UARM } else { rig::R_UARM };
        let sh = bf.j[ua];
        let t = arm_t(bf, p, side);
        let l = arm_len(bf, side);
        let on_side = p.x * side > 0.04;
        if !on_side {
            continue;
        }
        let stripe = (p.z - sh.z + 0.004).abs() < 0.0042;
        let outer = (p - sh).dot(palm_dir(side)) < 0.0;
        if stripe && ((t > 0.02 && outer && t < l - 0.08) || (t <= 0.02 && p.y > 1.43)) {
            c = acc;
        }
        // cuff trim line
        if t > 0.2 && (t - (l - 0.072)).abs() < 0.0035 {
            c = acc;
        }
        // rib knit on the cuffs
        if t > l - 0.068 {
            c *= 0.85 + 0.15 * ((p.z + p.y) * 900.0).sin().abs();
        }
    }
    // hem rib + trim
    if p.y < 0.94 {
        c *= 0.85 + 0.15 * ((p.x + p.z) * 900.0).sin().abs();
    }
    if (p.y - 0.944).abs() < 0.003 {
        c = acc;
    }
    // collar edge piping
    if p.y > 1.548 + 0.012 * sstep(0.0, -0.06, p.z) && n.y > -0.3 {
        c = acc;
    }
    // chest pocket zip (left chest, diagonal)
    let a = Vec3::new(0.035, 1.37, 0.0);
    let b = Vec3::new(0.115, 1.405, 0.0);
    let (d2, _) = seg_dist(Vec3::new(p.x, p.y, 0.0), a, b);
    if p.z > 0.05 && d2 < 0.0016 {
        c = Vec3::splat(0.02);
    }
    c
}

fn brow_mask(q: Vec3, face: &super::body::Face) -> f32 {
    let ax = q.x.abs();
    if q.z < 0.055 || ax > 0.062 || ax < 0.008 {
        return 0.0;
    }
    let u = (ax - 0.010) / 0.050;
    let yc = 0.0255 + 0.009 * (u * std::f32::consts::PI).sin().max(0.0) * (1.0 - u * 0.3) - 0.004 * u * u;
    let thick = 0.0058 * (1.0 - 0.6 * u) * (0.7 + 0.4 * face.brow.clamp(0.4, 1.6));
    let d = (q.y - yc).abs() / thick;
    let strands = 0.75 + 0.25 * vnoise3(Vec3::new(q.x * 900.0, q.y * 300.0, 0.0), 91);
    (sstep(1.0, 0.55, d) * strands).clamp(0.0, 1.0)
}

fn skin_color(name: &str, bf: &BodyField, look: &Look, p: Vec3, n: Vec3) -> Vec3 {
    let raw = lin(look.skin);
    let lum = raw.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let base = raw.lerp(Vec3::splat(lum), 0.18);
    let mot = 1.0 + noise_tone(p, 60.0, 101) * 0.07 + noise_tone(p, 9.0, 103) * 0.06;
    let mut c = base * mot;
    let red = base * Vec3::new(1.06, 0.74, 0.70);
    let q = p - HEAD_C;
    if name == "head" {
        let face = &bf.face;
        let mut r = 0.0f32;
        for side in [1.0f32, -1.0] {
            r += (-(q - Vec3::new(side * 0.046, -0.028, 0.064)).length_squared() / 0.019f32.powi(2)).exp() * 0.45;
            if (q.x * side) > 0.068 && q.y > -0.035 && q.y < 0.035 && q.z < 0.02 {
                r += 0.35; // ears
            }
        }
        r += (-(q - Vec3::new(0.0, -0.030, 0.115)).length_squared() / 0.013f32.powi(2)).exp() * 0.45;
        c = c.lerp(red, r.min(0.8));
        // lips
        let lips = ellipse2(Vec2::new(q.x, q.y + 0.0618), Vec2::new(0.0245, 0.0098 * face.lip)).max(0.083 - q.z);
        let lip_col = if bf.b.female { lin(0xb4555a) } else { lin(0xb07068) };
        c = c.lerp(lip_col, sstep(0.0012, -0.0015, lips) * 0.5);
        // mouth interior
        let yl = -0.0620 + 0.0015 * (q.x / 0.024).powi(2);
        if (q.y - yl).abs() < 0.0018 && q.x.abs() < 0.024 && q.z < 0.1 && n.y.abs() > 0.6 {
            c = lin(0x3a1512);
        }
        // eyebrows and lash line
        let bm = brow_mask(q, face);
        let hair = lin(look.hair_color);
        c = c.lerp(hair * 0.8, bm * 0.92);
        for side in [1.0f32, -1.0] {
            let l = q - eye_center(side, face);
            let xs = l.x * side;
            let open_h = 0.0049 * (1.0 - (xs / 0.0150).powi(2)).max(0.0) + 0.0006;
            let edge = ((l.y - 0.0015 * (xs / 0.015) + 0.0010).abs() - open_h).abs();
            if l.length() < EYE_R + 0.004 && edge < 0.0011 && xs.abs() < 0.016 {
                let upper = l.y > 0.0;
                c = c.lerp(Vec3::splat(0.012), if upper { 0.9 } else { 0.45 });
            }
            // inner-eye caruncle pink
            if (l - Vec3::new(-side * 0.0135, 0.0, 0.006)).length() < 0.0028 {
                c = c.lerp(lin(0xc07070), 0.6);
            }
        }
        // beard shadow
        if !bf.b.female {
            let reg = beard_region(q);
            let amt = match look.beard {
                Beard::Stubble => 0.55,
                Beard::Short | Beard::Full => 0.55,
                Beard::None => 0.10,
            };
            let m = sstep(0.004, -0.004, reg) * amt * (0.8 + 0.4 * vnoise3(q * 700.0, 107));
            c = c.lerp(hair * 0.7 + base * 0.15, m);
        }
        // scalp under the hair
        if look.hair != Hair::Bald {
            let q2 = q;
            let inside_hair = hair_field(look, p + n * 0.003) < 0.0005 || hair_field(look, p + n * 0.012) < 0.0;
            if inside_hair && q2.y > -0.08 {
                c = c.lerp(lin(look.hair_color), 0.8);
            }
        }
    } else if name == "hand" {
        for side in [1.0f32, -1.0] {
            let (l, tx) = bf.hand_local(p, side);
            if l.y < -0.01 || l.length() > 0.25 {
                continue;
            }
            // knuckles & fingertips redden
            if l.y > 0.08 {
                c = c.lerp(red, 0.25 * sstep(0.08, 0.17, l.y));
            }
            // nails on the back of the last phalanx
            let _ = tx;
            if l.z > 0.0 && n.dot(back_of_hand(side)) > 0.35 && l.y > 0.150 {
                c = c.lerp(lin(0xe8c4b8), 0.75);
            }
            // palm lighter
            if l.z < -0.008 {
                c = c.lerp(c * Vec3::new(1.08, 1.0, 0.96), 0.6);
            }
        }
    }
    c
}

fn back_of_hand(side: f32) -> Vec3 {
    -palm_dir(side)
}

// ------------------------------------------------------------ eyes

fn append_eye(out: &mut CharacterMesh, c: Vec3, fwd: Vec3, r: f32, iris: Vec3, s: f32, detail: Detail) {
    let (rings, segs) = match detail {
        Detail::Hero => (28u32, 32u32),
        Detail::Npc => (18, 20),
        Detail::Coarse => (8, 10),
    };
    let rot = Quat::from_rotation_arc(Vec3::Z, fwd);
    let base = out.verts.len() as u32;
    // rings by angle from the front pole, denser around the iris
    for i in 0..=rings {
        let u = i as f32 / rings as f32;
        let th = std::f32::consts::PI * u.powf(1.6);
        for k in 0..segs {
            let ph = k as f32 / segs as f32 * std::f32::consts::TAU;
            let dir = Vec3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos());
            let deg = th.to_degrees();
            // cornea bulge
            let bulge = 1.0 + 0.06 * sstep(32.0, 0.0, deg);
            let p = c + rot * (dir * r * bulge);
            let col = if deg < 7.5 {
                Vec3::splat(0.006)
            } else if deg < 27.0 {
                let fib = 0.75 + 0.35 * vnoise3(Vec3::new(ph * 6.0, deg * 0.6, 0.0), 131);
                let rim = sstep(22.0, 27.0, deg);
                (iris * fib * (1.0 + 0.6 * sstep(14.0, 8.0, deg))).lerp(Vec3::splat(0.02), rim * 0.8)
            } else {
                let vein = 0.04 * sstep(60.0, 90.0, deg);
                Vec3::new(0.80, 0.76 - vein, 0.72 - vein) * 0.95
            };
            out.verts.push(Vertex {
                pos: (p * s).to_array(),
                normal: (rot * dir).to_array(),
                uv: [0.0, 0.0],
                color: [col.x, col.y, col.z, 1.0],
                mat: mat::GLOSS_PAINT,
                aux: 0.0,
                wind: 0.0,
                ao: 1.0,
            });
            out.infl.push(single(rig::HEAD));
        }
    }
    for i in 0..rings {
        for k in 0..segs {
            let a = base + i * segs + k;
            let b = base + i * segs + (k + 1) % segs;
            let c2 = base + (i + 1) * segs + (k + 1) % segs;
            let d = base + (i + 1) * segs + k;
            out.idx.extend_from_slice(&[a, d, c2, a, c2, b]);
        }
    }
}
