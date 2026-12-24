//! A real human shape under the parka: MHR's mean body (Meta, Apache-2.0), fitted onto the walker's
//! thirteen bones and dressed by region. The file is made by `scripts/snow/fetch_body.sh` and never
//! committed; without it the walker keeps its drawn figure.
//!
//! How it fits: every MHR joint belongs to one of the walker's bones (the nearest named ancestor).
//! Each bone's MHR rest frame is carried onto the walker's rest frame, stretched along the bone to its
//! length, and a vertex moves by its own weights over those carries. So the body takes the walker's
//! rest pose and proportions exactly and skins with the walker's own bones.
use super::glove::{Skin, strongest};
use crate::volume::Mesh;
use bevy_math::{Mat3, Mat4, Vec3};

/// Where the body file is looked for: `FOREPLAY_SNOW_BODY`, else `assets/snow/body.grig` in the
/// workspace.
pub fn path() -> std::path::PathBuf {
    std::env::var_os("FOREPLAY_SNOW_BODY").map_or_else(
        || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/snow/body.grig"),
        Into::into,
    )
}

/// MHR's mean body as `scripts/snow/mhr_to_grig.py` writes it.
#[derive(Debug)]
pub struct Grig {
    pub pos: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub joints: Vec<(i32, Vec3, String)>,
    /// eight joints and weights per vertex
    pub skin: Vec<([u16; 8], [f32; 8])>,
}
impl Grig {
    pub fn read(b: &[u8]) -> Option<Grig> {
        if b.get(..8)? != b"GRIG0001" {
            return None;
        }
        let mut at = 8;
        let mut u32_ = || {
            let v = u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?);
            at += 4;
            Some(v)
        };
        let (nv, nt, nj, ni) = (
            u32_()? as usize,
            u32_()? as usize,
            u32_()? as usize,
            u32_()? as usize,
        );
        if ni != 8 || nv == 0 || nv > 1 << 22 || nt > 1 << 23 || nj > 4096 {
            return None;
        }
        let f = |at: usize| Some(f32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?));
        let u = |at: usize| Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?));
        let mut pos = Vec::with_capacity(nv);
        for k in 0..nv {
            let o = at + k * 12;
            pos.push(Vec3::new(f(o)?, f(o + 4)?, f(o + 8)?));
        }
        at += nv * 12;
        let mut tris = Vec::with_capacity(nt);
        for k in 0..nt {
            let o = at + k * 12;
            let t = [u(o)?, u(o + 4)?, u(o + 8)?];
            if t.iter().any(|&i| i as usize >= nv) {
                return None;
            }
            tris.push(t);
        }
        at += nt * 12;
        let mut joints = Vec::with_capacity(nj);
        for k in 0..nj {
            let o = at + k * 48;
            let parent = u(o)? as i32;
            if parent >= k as i32 {
                return None;
            }
            let p = Vec3::new(f(o + 4)?, f(o + 8)?, f(o + 12)?);
            let name = b.get(o + 16..o + 48)?;
            let end = name.iter().position(|&c| c == 0).unwrap_or(32);
            joints.push((
                parent,
                p,
                String::from_utf8_lossy(&name[..end]).into_owned(),
            ));
        }
        at += nj * 48;
        let (ji, wi) = (at, at + nv * 16);
        if b.len() < wi + nv * 32 {
            return None;
        }
        let mut skin = Vec::with_capacity(nv);
        for k in 0..nv {
            let mut j = [0u16; 8];
            let mut w = [0f32; 8];
            for i in 0..8 {
                let o = ji + (k * 8 + i) * 2;
                j[i] = u16::from_le_bytes([b[o], b[o + 1]]);
                if j[i] as usize >= nj {
                    return None;
                }
                w[i] = f(wi + (k * 8 + i) * 4)?;
            }
            skin.push((j, w));
        }
        Some(Grig {
            pos,
            tris,
            joints,
            skin,
        })
    }
    pub fn load() -> Option<Grig> {
        Grig::read(&std::fs::read(path()).ok()?)
    }
    fn find(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.2 == name)
    }
}

/// The walker's bones by MHR joint name at both ends, and the joint names that start each bone.
const ENDS: [(&str, &str); 13] = [
    ("root", "c_spine2"),
    ("c_spine2", "c_neck"),
    ("c_head", "c_head_null"),
    ("r_uparm", "r_lowarm"),
    ("r_lowarm", "r_wrist"),
    ("l_uparm", "l_lowarm"),
    ("l_lowarm", "l_wrist"),
    ("r_upleg", "r_lowleg"),
    ("r_lowleg", "r_foot"),
    ("r_foot", "r_ball"),
    ("l_upleg", "l_lowleg"),
    ("l_lowleg", "l_foot"),
    ("l_foot", "l_ball"),
];
/// Joints that hand their vertices to a bone other than the one they start.
const ALSO: [(&str, usize); 5] = [
    ("body_world", 0),
    ("c_spine0", 0),
    ("c_spine1", 0),
    ("r_clavicle", 1),
    ("l_clavicle", 1),
];
/// The parka's pockets (back and front, in z) on this body's belly.
pub const POCKETS: Option<(f32, f32)> = Some((0.15, 0.205));
/// Garments, as `body::parts` numbers them.
const PARKA: u8 = 1;
const TROUSERS: u8 = 2;
const FACE: u8 = 5;
const KNIT: u8 = 6;

fn frame(a: Vec3, b: Vec3, pole: Vec3) -> Mat3 {
    let y = (b - a).normalize_or(Vec3::Y);
    let z = pole.reject_from_normalized(y).normalize_or(Vec3::Z);
    Mat3::from_cols(y.cross(z), y, z)
}

/// The body fitted to `seg` (the walker's rest bones), dressed: the hands in red knit (MHR's hands
/// are smooth, like mittens; first person hides them for its own gloves) and the feet left to the
/// boots. Vertices are laid out as the snow meshes are: position, normal, garment, 0.
pub fn dress(g: &Grig, seg: &[(Vec3, Vec3); 13]) -> Option<(Mesh, Skin)> {
    // which walker bone each joint belongs to, and whether it is a hand or a foot
    let mut bone = vec![u8::MAX; g.joints.len()];
    let mut cut = vec![false; g.joints.len()];
    for (k, (a, _)) in ENDS.iter().enumerate() {
        bone[g.find(a)?] = k as u8;
    }
    for (n, k) in ALSO {
        if let Some(j) = g.find(n) {
            bone[j] = k as u8;
        }
    }
    let (rw, lw, rf, lf) = (
        g.find("r_wrist")?,
        g.find("l_wrist")?,
        g.find("r_foot")?,
        g.find("l_foot")?,
    );
    for j in 0..g.joints.len() {
        let p = g.joints[j].0;
        if bone[j] == u8::MAX {
            bone[j] = if p >= 0 { bone[p as usize] } else { 0 };
        }
        cut[j] = [rw, lw, rf, lf].contains(&j) || (p >= 0 && cut[p as usize]);
    }
    // each bone's carry from MHR's rest onto the walker's
    let mut carry = [Mat4::IDENTITY; 13];
    for (k, (a, b)) in ENDS.iter().enumerate() {
        let (ma, mb) = (g.joints[g.find(a)?].1, g.joints[g.find(b)?].1);
        let (wa, wb) = seg[k];
        let pole = if k == 9 || k == 12 { Vec3::Y } else { Vec3::Z };
        // the head keeps its own size; limbs and trunk take the walker's lengths
        let stretch = if k == 2 {
            1.0
        } else {
            (wa.distance(wb) / ma.distance(mb).max(1e-4)).clamp(0.8, 1.25)
        };
        let to = Mat4::from_translation(wa)
            * Mat4::from_mat3(frame(wa, wb, pole))
            * Mat4::from_scale(Vec3::new(1.0, stretch, 1.0));
        let from = Mat4::from_translation(ma) * Mat4::from_mat3(frame(ma, mb, pole));
        carry[k] = to * from.inverse();
    }
    // fit, and the walker's own weights
    let nv = g.pos.len();
    let mut pos = Vec::with_capacity(nv);
    let mut skin: Skin = Vec::with_capacity(nv);
    let mut hidden = vec![false; nv];
    let mut hand = vec![false; nv];
    let mut main = vec![0u8; nv];
    for (k, (p, (js, ws))) in g.pos.iter().zip(&g.skin).enumerate() {
        let mut w = [0f32; 13];
        let (mut foot, mut palm) = (0.0, 0.0);
        for (j, x) in js.iter().zip(ws) {
            w[bone[*j as usize] as usize] += x;
            if cut[*j as usize] {
                if matches!(bone[*j as usize], 4 | 6) {
                    palm += x;
                } else {
                    foot += x;
                }
            }
        }
        hidden[k] = foot > 0.5;
        hand[k] = palm > 0.5;
        let s: f32 = w.iter().sum::<f32>().max(1e-6);
        let mut q = Vec3::ZERO;
        for (b, x) in w.iter().enumerate() {
            if *x > 0.0 {
                q += carry[b].transform_point3(*p) * (x / s);
            }
        }
        pos.push(q);
        let list: Vec<(u8, f32)> = (0..13u8).map(|b| (b, w[b as usize])).collect();
        let sk = strongest(list);
        main[k] = sk.0[0];
        skin.push(sk);
    }
    // garments by region, then a little room for what is under each
    let garment = |k: usize| -> u8 {
        let y = pos[k].y;
        if hand[k] {
            return KNIT;
        }
        match main[k] {
            2 => FACE,
            1 if y > seg[1].1.y - 0.03 => FACE, // the neck, under the scarf
            0 if y < 0.86 => TROUSERS,
            0 | 1 | 3..=6 => PARKA,
            _ => TROUSERS,
        }
    };
    let ids: Vec<u8> = (0..nv).map(garment).collect();
    let normals = |pos: &[Vec3]| {
        let mut n = vec![Vec3::ZERO; nv];
        for t in &g.tris {
            let [a, b, c] = t.map(|i| pos[i as usize]);
            let f = (b - a).cross(c - a);
            for i in t {
                n[*i as usize] += f;
            }
        }
        n.iter()
            .map(|v| v.normalize_or(Vec3::Y))
            .collect::<Vec<_>>()
    };
    let n0 = normals(&pos);
    for k in 0..nv {
        let arm = (3..=6).contains(&main[k]);
        let room = match ids[k] {
            KNIT => 0.004,
            PARKA if arm => 0.016,
            PARKA => 0.026,
            TROUSERS => 0.009,
            _ => 0.0,
        };
        pos[k] += n0[k] * room;
    }
    let n1 = normals(&pos);
    let mut m = Mesh::default();
    for k in 0..nv {
        let (p, n) = (pos[k], n1[k]);
        m.v.extend_from_slice(&[p.x, p.y, p.z, n.x, n.y, n.z, ids[k] as f32, 0.0]);
    }
    for t in &g.tris {
        if t.iter().any(|&i| hidden[i as usize]) {
            continue;
        }
        m.i.extend_from_slice(t);
    }
    Some((m, skin))
}
#[cfg(test)]
mod tests {
    #[test]
    fn the_body_fits_the_walker() {
        let Some(g) = super::Grig::load() else {
            eprintln!("no body file at {:?}; skipped", super::path());
            return;
        };
        let seg = super::super::body::segments();
        let (m, skin) = super::dress(&g, &seg).expect("the joints are all there");
        assert_eq!(m.v.len() / 8, skin.len());
        let ys: Vec<f32> = m.v.chunks(8).map(|v| v[1]).collect();
        let (lo, hi) = ys
            .iter()
            .fold((9f32, -9f32), |a, y| (a.0.min(*y), a.1.max(*y)));
        eprintln!(
            "{} verts {} tris, y {lo:.3}..{hi:.3}",
            ys.len(),
            m.i.len() / 3
        );
        assert!(hi > 1.7 && hi < 1.9 && lo < 0.2, "{lo} {hi}");
    }
}
