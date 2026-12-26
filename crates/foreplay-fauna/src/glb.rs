//! An animal as one `.glb` file, for any program that reads glTF 2.0: skin,
//! bones, colours, eyes and its movements, with nothing beside it.
//!
//! Every joint hangs on the root by itself, as a [`Pose`] gives it, so a
//! movement comes out exactly as it was. What a file cannot carry: muscles that
//! swell under the skin, and hair that streams in the wind.

use crate::flesh::Body;
use crate::gait::Pose;
use crate::lids::Eyeball;
use crate::moon_jelly::Clear;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_eyes::{Eye, EyeRecipe, UvLayout};
use std::f32::consts::TAU;
use std::fmt::Write as _;

/// Pictures a second a [`Clip`] is taken down with.
const FINE: f32 = 240.0;

/// Every bone at one moment: its turn, and where it starts.
pub type Joints = Vec<(Quat, Vec3)>;

/// A movement that goes round and round on the spot.
#[derive(Clone, Debug)]
pub struct Clip {
    pub name: &'static str,
    /// Metres a second it would get ahead, along `z`.
    pub speed: f32,
    /// Pictures a second: 30 for a whale, 240 for the feet of a mouse.
    pub rate: f32,
    /// The last is the first again.
    pub frames: Vec<Joints>,
}

impl Clip {
    /// Takes down `seconds` of whatever `step` moves by the seconds it is given.
    /// The way it goes is taken out, and its end is led back into its beginning.
    /// Only as many pictures are kept as it needs.
    pub fn film(name: &'static str, seconds: f32, mut step: impl FnMut(f32) -> Pose) -> Self {
        // Whole at a rate of 30 too.
        let count = ((seconds * FINE / 8.0).round() as usize).max(2) * 8;
        let over = (count / 4).min(96);
        let dt = seconds / count as f32;
        let mut frames: Vec<Joints> = (0..=count + over).map(|_| step(dt).joints).collect();
        let way = (frames[count][0].1 - frames[0][0].1) / count as f32;
        let start = frames[0][0].1 * vec3(1.0, 0.0, 1.0);
        for (i, f) in frames.iter_mut().enumerate() {
            f.iter_mut().for_each(|j| j.1 -= start + way * i as f32);
        }
        for i in 0..over {
            let t = i as f32 / over as f32;
            let t = t * t * (3.0 - 2.0 * t);
            for j in 0..frames[i].len() {
                let (past, own) = (frames[count + i][j], frames[i][j]);
                frames[i][j] = (past.0.slerp(own.0, t), past.1.lerp(own.1, t));
            }
        }
        frames.truncate(count);
        frames.push(frames[0].clone());
        // From end to end, as its joints lie.
        let long = frames[0]
            .iter()
            .flat_map(|a| frames[0].iter().map(|b| a.1.distance(b.1)))
            .fold(1e-6, f32::max);
        let every = [8, 4, 2]
            .into_iter()
            .find(|&n| strays(&frames, n, long) < 1.0)
            .unwrap_or(1);
        let mut frames: Vec<Joints> = frames.into_iter().step_by(every).collect();
        for i in 1..frames.len() {
            for j in 0..frames[i].len() {
                if frames[i][j].0.dot(frames[i - 1][j].0) < 0.0 {
                    frames[i][j].0 = -frames[i][j].0;
                }
            }
        }
        Self {
            name,
            speed: way.length() * count as f32 / seconds,
            rate: count as f32 / seconds / every as f32,
            frames,
        }
    }

    #[must_use]
    pub fn seconds(&self) -> f32 {
        (self.frames.len() - 1) as f32 / self.rate
    }
}

/// How far a movement goes astray if only every `n`th picture is kept: 1 is as
/// much as an eye may see, half a hundredth of the animal or three degrees.
fn strays(frames: &[Joints], n: usize, long: f32) -> f32 {
    let mut most = 0.0f32;
    for (i, f) in frames.iter().enumerate().filter(|(i, _)| i % n != 0) {
        let (a, b) = (&frames[i / n * n], &frames[i / n * n + n]);
        let t = (i % n) as f32 / n as f32;
        for (j, own) in f.iter().enumerate() {
            let off = a[j].1.lerp(b[j].1, t).distance(own.1) / (0.005 * long);
            let turn = a[j].0.slerp(b[j].0, t).angle_between(own.0) / 0.052;
            most = most.max(off).max(turn);
        }
    }
    most
}

/// The parts of the file as they are written: bytes, and what lies where.
#[derive(Default)]
struct File {
    bytes: Vec<u8>,
    views: Vec<String>,
    accessors: Vec<String>,
}

impl File {
    /// Puts numbers down and gives the place of their accessor. `kind` is the
    /// component type of glTF, `target` what the graphics card uses them as.
    fn put(
        &mut self,
        data: &[u8],
        kind: u32,
        of: &str,
        count: usize,
        target: Option<u32>,
        more: &str,
    ) -> usize {
        let at = self.bytes.len();
        self.bytes.extend_from_slice(data);
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        let target = target.map_or(String::new(), |t| format!(r#","target":{t}"#));
        self.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{at},"byteLength":{}{target}}}"#,
            data.len()
        ));
        self.accessors.push(format!(
            r#"{{"bufferView":{},"componentType":{kind},"count":{count},"type":"{of}"{more}}}"#,
            self.views.len() - 1
        ));
        self.accessors.len() - 1
    }

    fn floats(
        &mut self,
        all: &[f32],
        of: &str,
        wide: usize,
        target: Option<u32>,
        more: &str,
    ) -> usize {
        let bytes: Vec<u8> = all.iter().flat_map(|f| f.to_le_bytes()).collect();
        self.put(&bytes, 5126, of, all.len() / wide, target, more)
    }
}

const FLOATS: u32 = 34962;
const FACES: u32 = 34963;

/// What a corner of the skin needs in a file.
struct Corner {
    pos: Vec3,
    normal: Vec3,
    colour: [f32; 4],
    bones: [u8; 4],
    weights: [f32; 4],
}

/// Shares of a whole as bytes that add up to 255.
fn shares(w: [f32; 4]) -> [u8; 4] {
    let all = w.iter().sum::<f32>().max(1e-6);
    let mut out = w.map(|w| (w / all * 255.0).round() as i32);
    let most = (0..4).fold(0, |m, k| if out[k] > out[m] { k } else { m });
    out[most] += 255 - out.iter().sum::<i32>();
    out.map(|w| w.clamp(0, 255) as u8)
}

/// One piece of the mesh, with a material.
fn primitive(file: &mut File, corners: &[Corner], faces: &[u32], material: usize) -> String {
    let flat = |f: fn(&Corner) -> Vec3| {
        corners
            .iter()
            .flat_map(|c| f(c).to_array())
            .collect::<Vec<f32>>()
    };
    let (low, high) = corners.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), c| {
        (l.min(c.pos), h.max(c.pos))
    });
    let ends = format!(
        r#","min":[{},{},{}],"max":[{},{},{}]"#,
        low.x, low.y, low.z, high.x, high.y, high.z
    );
    let n = corners.len();
    let pos = file.floats(&flat(|c| c.pos), "VEC3", 3, Some(FLOATS), &ends);
    let normal = file.floats(&flat(|c| c.normal), "VEC3", 3, Some(FLOATS), "");
    let colour: Vec<u8> = corners
        .iter()
        .flat_map(|c| c.colour)
        .flat_map(|x| ((x.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes())
        .collect();
    let colour = file.put(
        &colour,
        5123,
        "VEC4",
        n,
        Some(FLOATS),
        r#","normalized":true"#,
    );
    // No bone twice, and one that holds nothing has to be nought.
    let held: Vec<([u8; 4], [u8; 4])> = corners
        .iter()
        .map(|c| {
            let mut own = c.weights.map(|w| w.max(0.0));
            for k in 1..4 {
                if let Some(first) = (0..k).find(|&f| c.bones[f] == c.bones[k]) {
                    own[first] += std::mem::take(&mut own[k]);
                }
            }
            let w = shares(own);
            (
                std::array::from_fn(|k| if w[k] > 0 { c.bones[k] } else { 0 }),
                w,
            )
        })
        .collect();
    let bones: Vec<u8> = held.iter().flat_map(|h| h.0).collect();
    let bones = file.put(&bones, 5121, "VEC4", n, Some(FLOATS), "");
    let weights: Vec<u8> = held.iter().flat_map(|h| h.1).collect();
    let weights = file.put(
        &weights,
        5121,
        "VEC4",
        n,
        Some(FLOATS),
        r#","normalized":true"#,
    );
    // Readers tell the front of a face by the way round it goes, and turn the
    // light of a back over. Ours go by the normals of the corners alone.
    let round = |t: &[u32]| {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| &corners[i as usize]);
        let front = (b.pos - a.pos).cross(c.pos - a.pos);
        if front.dot(a.normal + b.normal + c.normal) < 0.0 {
            [t[0], t[2], t[1]]
        } else {
            [t[0], t[1], t[2]]
        }
    };
    let bytes: Vec<u8> = faces
        .chunks_exact(3)
        .flat_map(round)
        .flat_map(u32::to_le_bytes)
        .collect();
    let faces = file.put(&bytes, 5125, "SCALAR", faces.len(), Some(FACES), "");
    format!(
        r#"{{"attributes":{{"POSITION":{pos},"NORMAL":{normal},"COLOR_0":{colour},"JOINTS_0":{bones},"WEIGHTS_0":{weights}}},"indices":{faces},"material":{material}}}"#
    )
}

fn corners(body: &Body, stop: Option<&[f32]>) -> Vec<Corner> {
    let one = |(i, v): (usize, &crate::Vertex)| Corner {
        pos: v.pos,
        normal: v.normal.normalize_or(Vec3::Y),
        colour: v.colour.extend(stop.map_or(1.0, |s| s[i])).to_array(),
        bones: v.bones,
        weights: v.weights,
    };
    body.vertices.iter().enumerate().map(one).collect()
}

/// One of our own eyes as a ball with the colours of its iris on the corners.
fn ball(e: &Eyeball, corners: &mut Vec<Corner>, faces: &mut Vec<u32>) {
    const ROUND: usize = 64;
    const RINGS: usize = 44;
    let recipe = EyeRecipe::animal(e.who, 3);
    let eye = Eye::new(recipe.anatomy, &recipe.iris, &recipe.sclera);
    let layout = UvLayout::default();
    let k = e.radius / eye.anatomy.globe_radius;
    let x = e.up.cross(e.gaze).normalize_or(Vec3::X);
    let own = bevy_math::Mat3::from_cols(x, e.gaze.cross(x), e.gaze);
    let first = corners.len() as u32;
    for r in 0..=RINGS {
        let (out, deep) = (r as f32 / RINGS as f32 * 1.55).sin_cos();
        for a in 0..=ROUND {
            let (s, c) = (a as f32 / ROUND as f32 * TAU).sin_cos();
            let d = vec3(c * out, s * out, deep);
            let (p, n) = eye.anatomy.outer_point(d);
            let (colour, ..) = eye.flat_albedo(&layout, layout.uv_of_direction(&eye.anatomy, d));
            corners.push(Corner {
                pos: e.at + own * p * k,
                normal: (own * n).normalize_or(e.gaze),
                colour: colour.extend(1.0).to_array(),
                bones: [e.bone as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }
    let wide = ROUND as u32 + 1;
    for r in 0..RINGS as u32 {
        for a in 0..ROUND as u32 {
            let i = first + r * wide + a;
            faces.extend([i, i + wide, i + 1, i + 1, i + wide, i + wide + 1]);
        }
    }
}

/// The whole file. `stands` is how it is held where nothing moves it, `clear`
/// what the light goes through, on the same bones.
#[must_use]
pub fn write(
    name: &str,
    body: &Body,
    clear: Option<&Clear>,
    stands: &Joints,
    clips: &[Clip],
) -> Vec<u8> {
    let mut file = File::default();
    let mut parts = Vec::new();
    // The plain balls make way for real eyes.
    let mut faces: Vec<u32> = Vec::with_capacity(body.indices.len());
    for (i, t) in body.indices.chunks_exact(3).enumerate() {
        if !body.eyes.iter().any(|e| e.indices.contains(&(3 * i))) {
            faces.extend(t);
        }
    }
    let rough =
        body.vertices.iter().map(|v| v.rough).sum::<f32>() / body.vertices.len().max(1) as f32;
    if !faces.is_empty() {
        parts.push(primitive(&mut file, &corners(body, None), &faces, 0));
    }
    if !body.eyes.is_empty() {
        let (mut c, mut f) = (Vec::new(), Vec::new());
        body.eyes.iter().for_each(|e| ball(e, &mut c, &mut f));
        parts.push(primitive(&mut file, &c, &f, 1));
    }
    if let Some(clear) = clear {
        parts.push(primitive(
            &mut file,
            &corners(&clear.body, Some(&clear.stop)),
            &clear.body.indices,
            2,
        ));
    }
    let bones = body.rest.len();
    let unbind: Vec<f32> = body
        .rest
        .iter()
        .flat_map(|p| {
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -p.x, -p.y, -p.z, 1.0,
            ]
        })
        .collect();
    let unbind = file.floats(&unbind, "MAT4", 16, None, "");
    let mut films = Vec::new();
    for clip in clips {
        let times: Vec<f32> = (0..clip.frames.len())
            .map(|i| i as f32 / clip.rate)
            .collect();
        let ends = format!(r#","min":[0],"max":[{}]"#, clip.seconds());
        let times = file.floats(&times, "SCALAR", 1, None, &ends);
        let (mut samplers, mut channels) = (Vec::new(), Vec::new());
        for b in 0..bones {
            let turns: Vec<f32> = clip
                .frames
                .iter()
                .flat_map(|f| f[b].0.normalize().to_array())
                .collect();
            let places: Vec<f32> = clip.frames.iter().flat_map(|f| f[b].1.to_array()).collect();
            for (what, at) in [
                ("rotation", file.floats(&turns, "VEC4", 4, None, "")),
                ("translation", file.floats(&places, "VEC3", 3, None, "")),
            ] {
                channels.push(format!(
                    r#"{{"sampler":{},"target":{{"node":{},"path":"{what}"}}}}"#,
                    samplers.len(),
                    b + 2
                ));
                samplers.push(format!(r#"{{"input":{times},"output":{at}}}"#));
            }
        }
        films.push(format!(
            r#"{{"name":"{}","samplers":[{}],"channels":[{}],"extras":{{"metres_per_second":{:.3}}}}}"#,
            text(clip.name),
            samplers.join(","),
            channels.join(","),
            clip.speed
        ));
    }
    let children = |from: usize| {
        (from..bones + 2)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let name = text(name);
    let mut nodes = vec![
        format!(r#"{{"name":"{name}","children":[{}]}}"#, children(2)),
        r#"{"name":"skin","mesh":0,"skin":0}"#.to_owned(),
    ];
    nodes.extend(stands.iter().enumerate().map(|(i, (q, p))| {
        let q = q.normalize();
        format!(
            r#"{{"name":"bone{i:02}","rotation":[{},{},{},{}],"translation":[{},{},{}]}}"#,
            q.x, q.y, q.z, q.w, p.x, p.y, p.z
        )
    }));
    let mut json = String::from(
        r#"{"asset":{"version":"2.0","generator":"Fauna, part of Foreplay"},"scene":0,"#,
    );
    let _ = write!(
        json,
        r#""scenes":[{{"nodes":[0,1]}}],"nodes":[{}],"meshes":[{{"name":"{name}","primitives":[{}]}}],"skins":[{{"skeleton":0,"inverseBindMatrices":{unbind},"joints":[{}]}}],"materials":[{{"name":"coat","doubleSided":true,"pbrMetallicRoughness":{{"metallicFactor":0,"roughnessFactor":{:.3}}}}},{{"name":"eye","pbrMetallicRoughness":{{"metallicFactor":0,"roughnessFactor":0.06}}}},{{"name":"clear","doubleSided":true,"alphaMode":"BLEND","pbrMetallicRoughness":{{"metallicFactor":0,"roughnessFactor":0.25}}}}],"#,
        nodes.join(","),
        parts.join(","),
        children(2),
        rough.clamp(0.3, 1.0)
    );
    if !films.is_empty() {
        let _ = write!(json, r#""animations":[{}],"#, films.join(","));
    }
    let _ = write!(
        json,
        r#""accessors":[{}],"bufferViews":[{}],"buffers":[{{"byteLength":{}}}]}}"#,
        file.accessors.join(","),
        file.views.join(","),
        file.bytes.len()
    );
    while json.len() % 4 != 0 {
        json.push(' ');
    }
    let long = 12 + 8 + json.len() + 8 + file.bytes.len();
    let mut out = Vec::with_capacity(long);
    let word = |out: &mut Vec<u8>, w: u32| out.extend_from_slice(&w.to_le_bytes());
    for w in [0x4654_6C67, 2, long as u32, json.len() as u32, 0x4E4F_534A] {
        word(&mut out, w);
    }
    out.extend_from_slice(json.as_bytes());
    word(&mut out, file.bytes.len() as u32);
    word(&mut out, 0x004E_4942);
    out.extend_from_slice(&file.bytes);
    out
}

/// A name as it may stand between the quotes of a JSON text.
fn text(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A length in the head of the file, and whether all its parts add up.
    fn whole(file: &[u8]) -> bool {
        let at = |i: usize| u32::from_le_bytes(file[i..i + 4].try_into().unwrap()) as usize;
        let json = at(12);
        &file[..4] == b"glTF" && at(8) == file.len() && 28 + json + at(20 + json) == file.len()
    }

    #[test]
    fn a_file_holds_together() {
        for name in ["mouse", "orca", "honey-bee", "moon-jelly", "jumping-spider"] {
            let one = crate::zoo::called(name).unwrap().grow(&crate::zoo::Want {
                locks: Some(0),
                ..Default::default()
            });
            assert!(whole(&one.glb()), "{name}");
            assert_eq!(one.stands.len(), one.body.rest.len(), "{name}");
        }
    }

    #[test]
    fn any_name_can_be_written() {
        assert_eq!(text("a \"big\" cat\\\n"), r#"a \"big\" cat\\\u000a"#);
        assert_eq!(text("honey-bee é"), "honey-bee é");
    }

    #[test]
    fn shares_add_up() {
        for w in [
            [1.0, 0.0, 0.0, 0.0],
            [0.33, 0.33, 0.33, 0.01],
            [0.2, 0.1, 0.05, 0.0],
            [0.0; 4],
        ] {
            assert_eq!(shares(w).iter().map(|&x| u32::from(x)).sum::<u32>(), 255);
        }
    }
}
