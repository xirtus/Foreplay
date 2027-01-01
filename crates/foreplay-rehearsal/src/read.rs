// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reads animation files into one plain form: every joint's place and turn in
//! the world, frame by frame, plus the pose the skeleton was built in.

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_core::mounted_motion::MountedMotion;
use foreplay_motion::skeleton::Globals;
use std::path::{Path, PathBuf};

/// Frames per second everything is read at.
pub const FPS: f32 = 30.0;

/// One move as the file tells it, on the file's own skeleton.
#[derive(Clone, Debug)]
pub struct Take {
    pub file: PathBuf,
    pub name: String,
    pub joints: Vec<String>,
    pub parents: Vec<Option<usize>>,
    /// World places and turns, one per frame, Y up, in the file's own units.
    pub frames: Vec<Globals>,
    /// Places and turns while the skeleton stands in its rest pose, if the
    /// file has a skin that says so. Its up may be any axis.
    pub rest: Option<Vec<Option<(Vec3, Quat)>>>,
    /// Indices into `joints` belonging to the primary skin skeleton, when the
    /// source format distinguishes bone nodes from mesh/camera/prop nodes (glTF).
    pub skin_joints: Option<Vec<usize>>,
}

/// Every animation file under a folder, in a steady order.
pub fn find(folder: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut todo = vec![folder.to_path_buf()];
    while let Some(d) = todo.pop() {
        if d.is_file() {
            out.push(d);
            continue;
        }
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                todo.push(p);
            } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| ["glb", "gltf", "bvh", "fbx", "uasset", "fpclip"].contains(&x.to_lowercase().as_str())) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// All moves in one file. An error names what is wrong with it.
pub fn read(path: &Path) -> Result<Vec<Take>, String> {
    let ext = path.extension().and_then(|x| x.to_str()).unwrap_or("").to_lowercase();
    match ext.as_str() {
        "bvh" => read_bvh(path),
        "fbx" => crate::fbx::read(path),
        "uasset" => crate::unreal::read(path),
        "fpclip" => read_mounted(path),
        _ => read_gltf(path),
    }
}

/// A clip mounted for the engine (`foreplay_core::mounted_motion`): an index
/// and, beside it, the cooked keys.
fn read_mounted(path: &Path) -> Result<Vec<Take>, String> {
    let index = std::fs::read(path).map_err(|e| e.to_string())?;
    let keys = std::fs::read(path.with_extension("fpclip.fp")).map_err(|_| "has no keys beside it")?;
    let mut m = MountedMotion::from_cooked(&index, &keys, false).map_err(|e| e.to_string())?;
    let n = (m.duration as f32 * FPS).round() as usize + 1;
    let mut world = vec![Mat4::IDENTITY; m.parents.len()];
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64 / f64::from(FPS)).min(m.duration);
        m.sample_world(t, false, &mut world).map_err(|e| e.to_string())?;
        frames.push(Globals { pos: world.iter().map(|w| w.w_axis.truncate()).collect(), rot: world.iter().map(|w| w.to_scale_rotation_translation().1).collect() });
    }
    let joints = m.joint_names.iter().map(|n| n.to_lowercase()).collect();
    let parents = m.parents.iter().map(|p| usize::try_from(*p).ok()).collect();
    Ok(vec![Take { file: path.to_path_buf(), name: stem(path), joints, parents, frames, rest: None, skin_joints: None }])
}

pub fn stem(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Detects BVH linear unit scale (`cm -> 0.01`, `in -> 0.0254`, `m -> 1.0`)
/// directly from the `HIERARCHY` block so meter-scale (`g1-moves`), inch-scale,
/// and centimeter-scale (`ACCAD`, `100STYLE`) BVHs all fit at true human size.
fn bvh_unit_scale(text: &str) -> f32 {
    let mut stack: Vec<String> = Vec::new();
    let mut in_end = false;
    let mut leg_sum = 0.0f32;
    let mut leg_hits = 0u32;
    let mut y_span = 0.0f32;
    for raw in text.lines() {
        let mut toks = raw.split_whitespace();
        let Some(key) = toks.next() else { continue };
        match key {
            "MOTION" => break,
            "ROOT" | "JOINT" => {
                stack.push(toks.collect::<Vec<_>>().join(" ").to_ascii_lowercase());
                in_end = false;
            }
            "End" => in_end = true,
            "}" => {
                if in_end {
                    in_end = false;
                } else {
                    stack.pop();
                }
            }
            "OFFSET" if !in_end => {
                let (Some(x), Some(y), Some(z)) = (
                    toks.next().and_then(|s| s.parse::<f32>().ok()),
                    toks.next().and_then(|s| s.parse::<f32>().ok()),
                    toks.next().and_then(|s| s.parse::<f32>().ok()),
                ) else {
                    continue;
                };
                let len = (x * x + y * y + z * z).sqrt();
                if len.is_finite() {
                    y_span = y_span.max(len);
                    if let Some(j) = stack.last() {
                        let base = j.rsplit(':').next().unwrap_or(j);
                        let is_left_leg = matches!(
                            base,
                            "leftleg" | "leftshin" | "leftknee" | "leftcalf" | "leftfoot" | "leftankle" | "ltibia" | "lfoot"
                        );
                        if is_left_leg && len > 0.05 {
                            leg_sum += len;
                            leg_hits += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let metric = if leg_hits >= 2 { leg_sum } else { y_span * 2.0 };
    if metric > 50.0 {
        0.01
    } else if metric > 10.0 {
        0.0254
    } else {
        1.0
    }
}

fn read_bvh(path: &Path) -> Result<Vec<Take>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let scale = bvh_unit_scale(&text);
    let (sk, clip) = foreplay_motion::bvh::parse(&text, scale).map_err(|e| e.to_string())?;
    if clip.is_empty() {
        return Err("BVH clip has no frames".into());
    }
    let src_fps = if clip.fps.is_finite() && clip.fps > 0.0 { clip.fps } else { FPS };
    let n = ((clip.len() as f32 / src_fps * FPS) as usize).max(1);
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let k = ((i as f32 / FPS * src_fps).round() as usize).min(clip.len() - 1);
        let mut g = Globals::default();
        sk.fk(clip.root[k], &clip.rot[k], &mut g);
        frames.push(g);
    }
    // A BVH stands in its rest pose when no joint turns.
    let mut g = Globals::default();
    sk.fk(Vec3::ZERO, &vec![Quat::IDENTITY; sk.len()], &mut g);
    let rest = g.pos.iter().zip(&g.rot).map(|(p, r)| Some((*p, *r))).collect();
    Ok(vec![Take { file: path.into(), name: stem(path), parents: sk.parents, joints: sk.names, frames, rest: Some(rest), skin_joints: None }])
}

enum Track {
    Place(Vec<f32>, Vec<Vec3>, How),
    Turn(Vec<f32>, Vec<Quat>, How),
    Size(Vec<f32>, Vec<Vec3>, How),
}

#[derive(Clone, Copy, PartialEq)]
enum How {
    Step,
    Line,
    Cubic,
}

/// Where time `t` falls: key before, key after, and how far between.
fn between(times: &[f32], t: f32) -> (usize, usize, f32) {
    let k = times.partition_point(|x| *x <= t);
    if k == 0 {
        (0, 0, 0.0)
    } else if k >= times.len() {
        (times.len() - 1, times.len() - 1, 0.0)
    } else {
        (k - 1, k, (t - times[k - 1]) / (times[k] - times[k - 1]).max(1e-6))
    }
}

/// Cubic keys are stored as in-slope, value, out-slope; the values are enough
/// at our rate, because exporters bake densely.
fn value(how: How, k: usize) -> usize {
    if how == How::Cubic { 3 * k + 1 } else { k }
}

#[cfg(test)]
mod bvh_unit_tests {
    use super::bvh_unit_scale;

    #[test]
    fn bvh_auto_scales_meters_cm_and_inches() {
        let cm = "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  JOINT LeftUpLeg\n  {\n    OFFSET 11 0 0\n    JOINT LeftLeg\n    {\n      OFFSET 0 -44.1 0\n      JOINT LeftFoot\n      {\n        OFFSET 0 -36.2 0\n      }\n    }\n  }\n}\nMOTION\n";
        let inch = "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  JOINT LeftUpLeg\n  {\n    OFFSET 4 0 0\n    JOINT LeftLeg\n    {\n      OFFSET 0 -17.3 0\n      JOINT LeftFoot\n      {\n        OFFSET 0 -14.2 0\n      }\n    }\n  }\n}\nMOTION\n";
        let meters = "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  JOINT LeftUpLeg\n  {\n    OFFSET 0.098 0 0\n    JOINT LeftLeg\n    {\n      OFFSET 0 -0.392 0\n      JOINT LeftFoot\n      {\n        OFFSET 0 -0.393 0\n      }\n    }\n  }\n}\nMOTION\n";
        assert_eq!(bvh_unit_scale(cm), 0.01);
        assert_eq!(bvh_unit_scale(inch), 0.0254);
        assert_eq!(bvh_unit_scale(meters), 1.0);
    }
}

fn read_gltf(path: &Path) -> Result<Vec<Take>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    read_gltf_bytes(&bytes, path)
}

fn read_gltf_bytes(bytes: &[u8], path: &Path) -> Result<Vec<Take>, String> {
    let g = foreplay_assets::parse_gltf_from_slice_checked(bytes).map_err(|e| e.to_string())?;
    if g.animations().len() == 0 {
        return Ok(vec![]);
    }
    let mut buffers: Vec<Vec<u8>> = vec![];
    for b in g.buffers() {
        buffers.push(match b.source() {
            gltf::buffer::Source::Bin => g.blob.clone().ok_or("no binary chunk")?,
            gltf::buffer::Source::Uri(u) if u.starts_with("data:") => return Err("its data is packed as text; save it as .glb".into()),
            gltf::buffer::Source::Uri(u) => {
                let near = Path::new(u);
                if near.is_absolute() || near.components().any(|c| c.as_os_str() == "..") {
                    return Err("points outside its own folder".into());
                }
                std::fs::read(path.with_file_name(u)).map_err(|e| format!("{u}: {e}"))?
            }
        });
    }
    let nodes: Vec<_> = g.nodes().collect();
    let mut parent = vec![None; nodes.len()];
    for n in &nodes {
        for c in n.children() {
            parent[c.index()] = Some(n.index());
        }
    }
    let mut order = vec![];
    let mut todo: Vec<usize> = (0..nodes.len()).filter(|i| parent[*i].is_none()).collect();
    while let Some(i) = todo.pop() {
        order.push(i);
        todo.extend(nodes[i].children().map(|c| c.index()));
    }
    if order.len() != nodes.len() {
        return Err("its joints go round in a circle".into());
    }
    let start: Vec<(Vec3, Quat, Vec3)> = nodes.iter().map(|n| { let (t, r, s) = n.transform().decomposed(); (t.into(), Quat::from_array(r), s.into()) }).collect();
    let joints: Vec<String> = nodes.iter().map(|n| n.name().unwrap_or("").to_string()).collect();
    let rest = rest_of(&g, &buffers, nodes.len());
    let skin_joints: Option<Vec<usize>> = g
        .skins()
        .max_by_key(|s| s.joints().count())
        .map(|s| s.joints().map(|j| j.index()).collect());
    let mut out = vec![];
    for a in g.animations() {
        let mut tracks = vec![];
        // Many files put their clips one after another on one line of time.
        let (mut begin, mut end) = (f32::MAX, 0.0f32);
        for c in a.channels() {
            let s = c.sampler();
            let how = match s.interpolation() {
                gltf::animation::Interpolation::Step => How::Step,
                gltf::animation::Interpolation::Linear => How::Line,
                gltf::animation::Interpolation::CubicSpline => How::Cubic,
            };
            let r = c.reader(|b| buffers.get(b.index()).map(|v| v.as_slice()));
            let (Some(times), Some(vals)) = (r.read_inputs(), r.read_outputs()) else { continue };
            let times: Vec<f32> = times.collect();
            let need = times.len() * if how == How::Cubic { 3 } else { 1 };
            let node = c.target().node().index();
            let track = match vals {
                gltf::animation::util::ReadOutputs::Translations(v) => Track::Place(times, v.map(Vec3::from).collect(), how),
                gltf::animation::util::ReadOutputs::Rotations(v) => Track::Turn(times, v.into_f32().map(|q| Quat::from_array(q).normalize()).collect(), how),
                gltf::animation::util::ReadOutputs::Scales(v) => Track::Size(times, v.map(Vec3::from).collect(), how),
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            let (n, last) = match &track {
                Track::Place(t, v, _) | Track::Size(t, v, _) => (v.len(), t.last().copied()),
                Track::Turn(t, v, _) => (v.len(), t.last().copied()),
            };
            if n < need || need == 0 { continue }
            let (Track::Place(t, ..) | Track::Size(t, ..) | Track::Turn(t, ..)) = &track;
            if t.len() > 1 {
                begin = begin.min(t[0]);
            }
            end = end.max(last.unwrap_or(0.0));
            tracks.push((node, track));
        }
        let turns = tracks.iter().filter(|t| matches!(t.1, Track::Turn(..))).count();
        let begin = if begin < end { begin.max(0.0) } else { 0.0 };
        if turns < 10 || !(0.1..=600.0).contains(&(end - begin)) {
            continue;
        }
        let n = ((end - begin) * FPS).round() as usize + 1;
        let mut frames = Vec::with_capacity(n);
        for i in 0..n {
            let t = begin + i as f32 / FPS;
            let mut local = start.clone();
            for (node, track) in &tracks {
                match track {
                    Track::Place(ts, v, how) | Track::Size(ts, v, how) => {
                        let (a, b, k) = between(ts, t);
                        let k = if *how == How::Step { 0.0 } else { k };
                        let p = v[value(*how, a)].lerp(v[value(*how, b)], k);
                        if matches!(track, Track::Place(..)) { local[*node].0 = p } else { local[*node].2 = p }
                    }
                    Track::Turn(ts, v, how) => {
                        let (a, b, k) = between(ts, t);
                        local[*node].1 = if *how == How::Step { v[value(*how, a)] } else { v[value(*how, a)].slerp(v[value(*how, b)], k) };
                    }
                }
            }
            let mut world = vec![(Mat4::IDENTITY, Quat::IDENTITY); nodes.len()];
            for &j in &order {
                let m = Mat4::from_scale_rotation_translation(local[j].2, local[j].1, local[j].0);
                world[j] = match parent[j] {
                    Some(p) => (world[p].0 * m, (world[p].1 * local[j].1).normalize()),
                    None => (m, local[j].1),
                };
            }
            frames.push(Globals { pos: world.iter().map(|w| w.0.w_axis.truncate()).collect(), rot: world.iter().map(|w| w.1).collect() });
        }
        if frames.iter().any(|f| f.pos.iter().any(|p| !p.is_finite())) {
            return Err("has places that are not numbers".into());
        }
        let own = a.name().unwrap_or("");
        let plain = own.is_empty() || ["animation", "take 001", "take 01", "default take", "mixamo.com", "armature"].iter().any(|s| own.to_lowercase().contains(s));
        out.push(Take { file: path.into(), name: if plain || g.animations().len() == 1 { stem(path) } else { own.into() }, joints: joints.clone(), parents: parent.clone(), frames, rest: rest.clone(), skin_joints: skin_joints.clone() });
    }
    Ok(out)
}

/// The pose a skin was bound in: the inverse of each joint's inverse bind.
fn rest_of(g: &gltf::Gltf, buffers: &[Vec<u8>], n: usize) -> Option<Vec<Option<(Vec3, Quat)>>> {
    let skin = g.skins().max_by_key(|s| s.joints().count())?;
    let r = skin.reader(|b| buffers.get(b.index()).map(|v| v.as_slice()));
    let mut out = vec![None; n];
    for (j, m) in skin.joints().zip(r.read_inverse_bind_matrices()?) {
        let m = Mat4::from_cols_array_2d(&m);
        if m.determinant().abs() < 1e-20 { continue }
        let m = m.inverse();
        let (_, q, p) = m.to_scale_rotation_translation();
        if p.is_finite() && q.is_finite() { out[j.index()] = Some((p, q)) }
    }
    Some(out)
}

#[cfg(test)]
mod gltf_guard_tests {
    use super::read_gltf_bytes;
    use std::path::Path;

    fn minimal_glb(json: &[u8]) -> Vec<u8> {
        let padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + padded_len;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(padded_len as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(json);
        out.resize(total_len, b' ');
        out
    }

    #[test]
    fn hostile_truncated_glb_header_returns_err_without_panic() {
        let mut bad = minimal_glb(br#"{"asset":{"version":"2.0"}}"#);
        bad[8..12].copy_from_slice(&8u32.to_le_bytes());
        let err = read_gltf_bytes(&bad, Path::new("hostile.glb"))
            .expect_err("total_len=8 < 12 must return Err without panicking");
        assert!(!err.is_empty());
    }

    #[test]
    fn hostile_glb_framing_and_oob_links_never_panic() {
        let valid = minimal_glb(br#"{"asset":{"version":"2.0"}}"#);
        for prefix_len in 0..=19 {
            assert!(read_gltf_bytes(&valid[..prefix_len], Path::new("short.glb")).is_err());
        }
        for total_len in [0u32, 4, 8, 11, 13, valid.len() as u32 + 4, u32::MAX] {
            let mut buf = valid.clone();
            buf[8..12].copy_from_slice(&total_len.to_le_bytes());
            assert!(read_gltf_bytes(&buf, Path::new("len.glb")).is_err());
        }
        for chunk_len in [1u32, 5, 999_999, u32::MAX - 3, u32::MAX] {
            let mut buf = valid.clone();
            buf[12..16].copy_from_slice(&chunk_len.to_le_bytes());
            assert!(read_gltf_bytes(&buf, Path::new("chunk.glb")).is_err());
        }
        // Out-of-bounds POSITION accessor index.
        let oob_pos = br#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":99}}]}]}"#;
        assert!(read_gltf_bytes(oob_pos, Path::new("oob_pos.gltf")).is_err());
        // Out-of-bounds animation target node index.
        let oob_anim = br#"{"asset":{"version":"2.0"},"nodes":[{}],"animations":[{"samplers":[{"input":0,"output":0}],"channels":[{"sampler":0,"target":{"node":42,"path":"rotation"}}]}],"accessors":[]}"#;
        assert!(read_gltf_bytes(oob_anim, Path::new("oob_anim.gltf")).is_err());
        // Valid minimal GLB with trailing bytes past total_len still succeeds.
        let mut with_trailing = valid.clone();
        with_trailing.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(
            read_gltf_bytes(&with_trailing, Path::new("ok.glb"))
                .expect("valid GLB should parse")
                .len(),
            0
        );
        assert_eq!(
            read_gltf_bytes(br#"{"asset":{"version":"2.0"}}"#, Path::new("ok.gltf"))
                .expect("valid JSON glTF should parse")
                .len(),
            0
        );
    }
}
