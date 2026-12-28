// SPDX-License-Identifier: MPL-2.0
//! Render the local crossing export without a browser or a showcase dependency.
//! Pose evaluation already happened at export time. Skinning and expression
//! deltas are applied here before the player's ordinary shadow and color passes.
use super::*;
use bevy_math::Quat;
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Deserialize)]
struct Mesh {
    pos: Vec<f32>,
    rgb: Vec<f32>,
    tri: Vec<usize>,
    // Terrain carries instance placements alongside the ordinary mesh.
    // Decode numeric arrays directly. serde(flatten) buffers decimals as
    // maps when the workspace enables serde_json/arbitrary_precision.
    #[serde(default)]
    plants: Vec<[f32; 5]>,
    #[serde(default)]
    cabin: [f32; 3],
    #[serde(default)]
    branch: [f32; 3],
}
#[derive(Deserialize)]
struct Actor {
    positions: Vec<f32>,
    colors: Vec<f32>,
    indices: Vec<usize>,
    #[serde(rename = "inverseBind")]
    inverse: Vec<f32>,
    joints: Vec<usize>,
    weights: Vec<f32>,
    morphs: BTreeMap<String, Vec<f32>>,
}
#[derive(Deserialize)]
struct Geometry {
    actor: Actor,
    scenery: BTreeMap<String, Mesh>,
}
#[derive(Deserialize)]
struct Pose {
    b: Vec<f32>,
    face: [f32; 8],
    wet: f32,
    duck: f32,
    slide: f32,
    depth: f32,
    snow: f32,
    follow: f32,
    flex: f32,
    load: f32,
    mix: [f32; 3],
}
type Print = (f32, f32, f32, f32, f32, [f32; 3], f32, usize);
#[derive(Deserialize)]
struct Record {
    frames: Vec<([Pose; 2], [f32; 2])>,
    terrain: Mesh,
    marks: Vec<Print>,
}

impl Record {
    // Select events by measured state, so a changed simulation cannot
    // silently replace a swimming or skid test with a dry walking frame.
    fn views(&self) -> Result<[(&'static str, usize); 7], String> {
        if self.frames.iter().any(|(pair, _)| {
            pair.iter().any(|p| {
                p.b.len() != 196
                    || p.mix.iter().any(|x| !(0.0..=1.0001).contains(x))
                    || (p.mix.iter().sum::<f32>() - 1.).abs() > 0.0001
            })
        }) {
            return Err("Invalid joints or adviser weights".into());
        }
        let first = |name: &str, test: fn(&Pose) -> bool| {
            self.frames
                .iter()
                .position(|(pair, _)| test(&pair[0]))
                .ok_or_else(|| format!("Missing {name} event"))
        };
        if self.marks.is_empty() || !self.frames.iter().any(|(pair, _)| pair[1].follow > 0.1) {
            return Err("Missing trail or follower response".into());
        }
        Ok([
            (
                "land",
                first("carry", |p| {
                    p.load > 0. && p.mix[0] > 0.99 && p.b[2] > 13000.
                })?,
            ),
            (
                "powder",
                first("deep snow", |p| p.snow > 0.28 && p.mix[1] > 0.9)?,
            ),
            ("branch", first("duck", |p| p.duck > 0.95)?),
            ("ice", first("skid", |p| p.slide > 0.05)?),
            (
                "river",
                first("wade", |p| p.depth > 0.5 && (0.4..0.6).contains(&p.mix[2]))?,
            ),
            (
                "swim",
                first("swim", |p| {
                    p.depth > 2. && p.mix[2] > 0.99 && p.b[2] > 219000.
                })?,
            ),
            (
                "face",
                first("effort", |p| {
                    p.face[3] > 0.6 && p.face[0] < 0.1 && p.flex > 0.
                })?,
            ),
        ])
    }
}

fn v(a: &[f32]) -> Vec3 {
    vec3(a[0], a[1], a[2])
}
fn rgb(c: Vec3) -> u32 {
    let [r, g, b] = (c.clamp(Vec3::ZERO, Vec3::ONE).sqrt() * 225.)
        .to_array()
        .map(|x| x.round() as u32);
    (r << 16) | (g << 8) | b
}
impl Mesh {
    fn emit(&self, out: &mut Vec<Vertex>, transform: Mat4) -> Result<(), String> {
        if self.pos.len() != self.rgb.len()
            || !self.pos.len().is_multiple_of(3)
            || !self.tri.len().is_multiple_of(3)
        {
            return Err("Malformed mesh".into());
        }
        let pos: Vec<_> = self
            .pos
            .chunks_exact(3)
            .map(|p| transform.transform_point3(v(p)))
            .collect();
        if pos.iter().any(|p| !p.is_finite()) {
            return Err("Non-finite position".into());
        }
        for t in self.tri.chunks_exact(3) {
            let ids = [t[0], t[1], t[2]];
            if ids.iter().any(|&i| i >= pos.len()) {
                return Err("Triangle outside mesh".into());
            }
            let color = ids.map(|i| v(&self.rgb[3 * i..])).into_iter().sum::<Vec3>() / 3.;
            Vertex::face(out, ids.map(|i| pos[i]), rgb(color));
        }
        Ok(())
    }
}
impl Actor {
    fn skin(&self, p: &Pose, second: bool) -> Result<Mesh, String> {
        let n = self.positions.len() / 3;
        if self.colors.len() != 3 * n
            || self.joints.len() != 4 * n
            || self.weights.len() != 4 * n
            || self.inverse.len() != 28 * 16
            || p.b.len() != 28 * 7
        {
            return Err("Incorrect joint or vertex count".into());
        }
        let mut bones = Vec::new();
        for (b, m) in p.b.chunks_exact(7).zip(self.inverse.chunks_exact(16)) {
            let q = Quat::from_xyzw(b[3], b[4], b[5], b[6]);
            if !q.is_finite() || q.length_squared() < 1e-8 {
                return Err("Invalid bone rotation".into());
            }
            bones.push(
                Mat4::from_rotation_translation(q.normalize(), v(b) * 0.0001)
                    * Mat4::from_cols_slice(m),
            );
        }
        let mut pos = self.positions.clone();
        let mut color = self.colors.clone();
        for c in color.chunks_exact_mut(3) {
            if second && c[0] > 3. * c[1] && c[0] > 4. * c[2] {
                c.copy_from_slice(&[0.022, 0.32, 0.36]);
            }
        }
        for (key, w) in [
            "blink", "breath", "smile", "strain", "left", "right", "up", "down",
        ]
        .into_iter()
        .zip(p.face)
        {
            let deltas = self.morphs.get(key).ok_or("Missing face channel")?;
            if deltas.len() % 7 != 0 {
                return Err("Malformed face channel".into());
            }
            for d in deltas.chunks_exact(7) {
                let i = d[0] as usize;
                if i >= n || d[0] != i as f32 {
                    return Err("Bad morph vertex".into());
                }
                for j in 0..3 {
                    pos[i * 3 + j] += w * d[1 + j];
                    color[i * 3 + j] += w * d[4 + j];
                }
            }
        }
        for (i, xyz) in pos.chunks_exact_mut(3).enumerate() {
            let mut point = Vec3::ZERO;
            for k in 4 * i..4 * i + 4 {
                point += bones
                    .get(self.joints[k])
                    .ok_or("Missing bone")?
                    .transform_point3(v(xyz))
                    * self.weights[k];
            }
            xyz.copy_from_slice(&point.to_array());
        }
        for c in &mut color {
            *c *= 1. - 0.35 * p.wet;
        }
        Ok(Mesh {
            pos,
            rgb: color,
            tri: self.indices.clone(),
            plants: Vec::new(),
            cabin: [0.; 3],
            branch: [0.; 3],
        })
    }
}
fn prep(
    g: &Geometry,
    r: &Record,
    index: usize,
    portrait: bool,
    out: &mut Vec<Vertex>,
) -> Result<Camera, String> {
    out.clear();
    let (pair, wind) = &r.frames[index];
    let t = index as f32 / 30.;
    let root = v(&pair[0].b) * 0.0001;
    let focus = if portrait {
        v(&pair[0].b[42..]) * 0.0001 + Vec3::Y * 0.08
    } else {
        root + vec3(0., 0.15, -0.6)
    };
    let eye = focus
        + if portrait {
            vec3(0.45, 0.15, 0.95)
        } else {
            vec3(3.4, 1.25, 1.95)
        };
    let clip = proj::perspective(43_f32.to_radians(), 16. / 9., 0.04, 160.) * look_at(eye, focus);
    let sun = vec3(0.6, 1., 0.62).normalize();
    let light_clip =
        proj::orthographic(-8., 8., -8., 8., 0.1, 80.) * look_at(focus + sun * 40., focus);
    let land = &r.terrain;
    land.emit(out, Mat4::IDENTITY)?;
    let mut prop = |key: &str, at: Vec3, scale: Vec3, q: Quat| {
        g.scenery
            .get(key)
            .ok_or("Missing scenery")?
            .emit(out, Mat4::from_scale_rotation_translation(scale, q, at))
    };
    prop("cabin", land.cabin.into(), Vec3::ONE, Quat::IDENTITY)?;
    prop(
        "branch",
        land.branch.into(),
        vec3(2.3, 1., 1.),
        Quat::IDENTITY,
    )?;
    for (j, &[x, y, z, kind, s]) in land.plants.iter().enumerate() {
        let tree = kind == 0.;
        let sway = if tree {
            0.003 * wind[0].hypot(wind[1]) * (z * 0.44 - t * 1.8).sin()
        } else {
            0.
        };
        prop(
            if tree { "tree" } else { "rock" },
            vec3(x, y, z),
            Vec3::splat(if tree { s } else { s * 3. }),
            Quat::from_rotation_z(sway) * Quat::from_rotation_y(j as f32 * 2.4),
        )?;
    }
    let release = r
        .frames
        .iter()
        .position(|(pair, _)| pair[0].load == 0.)
        .unwrap_or(index);
    let mut hand = v(&r.frames[index.min(release)].0[0].b[147..]) * 0.0001;
    if index >= release {
        hand.y = (hand.y - 4.905 * ((index - release) as f32 / 30.).powi(2)).max(0.98);
    }
    prop("bag", hand, Vec3::ONE, Quat::from_rotation_z(0.12))?;
    for (i, p) in pair.iter().enumerate() {
        g.actor.skin(p, i == 1)?.emit(out, Mat4::IDENTITY)?;
    }
    for &(time, x, y, z, yaw, tint, ao, _) in &r.marks {
        if time > t {
            continue;
        }
        let center = vec3(x, y + 0.01, z);
        let rim = |j: i32| {
            let (s, c) = (j as f32 * std::f32::consts::TAU / 12.).sin_cos();
            center + Quat::from_rotation_y(yaw) * vec3(s * 0.09, 0., c * 0.18)
        };
        for j in 0..12 {
            Vertex::face(
                out,
                [center, rim(j), rim(j + 1)],
                rgb(Vec3::from(tint) * (0.75 - ao * 0.35)),
            );
        }
    }
    Ok(Camera {
        clip: clip.to_cols_array_2d(),
        inverse_clip: clip.inverse().to_cols_array_2d(),
        light_clip: light_clip.to_cols_array_2d(),
        eye: eye.extend(t).to_array(),
        sun: sun.extend(12.).to_array(),
        horizon: [0.82, 0.88, 0.94, -1.],
        zenith: [0.36, 0.56, 0.8, 0.],
        ground: root.extend(0.).to_array(),
        course: [0.; 4],
        wet: [0.; 4],
    })
}

pub(crate) fn gallery(args: &[String]) -> Result<(), String> {
    let arg = |flag: &str| {
        args.windows(2)
            .find(|a| a[0] == flag && !a[1].starts_with("--"))
            .map(|a| Path::new(&a[1]))
            .ok_or_else(|| format!("{flag} needs a path"))
    };
    let input = arg("--winter-gallery")?;
    let output = arg("--gallery")?;
    let read = |name: &str| fs::read(input.join(name)).map_err(|e| format!("{name}: {e}"));
    let r: Record = serde_json::from_slice(&read("crossing.json")?).map_err(|e| e.to_string())?;
    let g: Geometry =
        serde_json::from_slice(&read("winter-geometry.json")?).map_err(|e| e.to_string())?;
    let views = r.views()?;
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    super::report_adapter(&gpu);
    let info = gpu.adapter().ok_or("Missing adapter")?.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err("Hardware GPU required".into());
    }
    let device = gpu.device().ok_or("Missing device")?;
    let queue = gpu.queue().ok_or("Missing queue")?;
    let format = TextureFormat::Rgba8Unorm;
    let mut graphics = Graphics::new(device, queue, format)?;
    let target = texture(device, [1280, 720], format, 1, Usage::COPY_SRC);
    fs::create_dir(output).map_err(|e| format!("Use a new gallery directory: {e}"))?;
    let mut frames = Vec::new();
    for (name, i) in views {
        let camera = prep(&g, &r, i, name == "face", &mut graphics.vertices)?;
        let (encoder, _) = graphics.world_pass(device, queue, &target, &camera, false)?;
        queue.submit([encoder.finish()]);
        read_pixels(device, queue, &target, name, |pixels, w, h| {
            image::save_buffer(
                output.join(format!("{name}.png")),
                pixels,
                w,
                h,
                image::ColorType::Rgba8,
            )
            .map_err(|e| e.to_string())
        })?;
        let (pair, wind) = &r.frames[i];
        let p = &pair[0];
        frames.push(serde_json::json!({
            "view":name,"frame":i,"triangles":graphics.vertices.len()/3,
            "mix":p.mix,"snow_m":p.snow,"water_m":p.depth,"wind":wind,
            "duck":p.duck,"slide":p.slide,"flex":p.flex,"face":p.face,"follow":pair[1].follow,
            "prints":r.marks.iter().filter(|m|m.0<=i as f32/30.).count()
        }));
    }
    let receipt =
        serde_json::json!({"gpu":info.name,"backend":format!("{:?}",info.backend),"frames":frames});
    fs::write(output.join("receipt.json"), receipt.to_string()).map_err(|e| e.to_string())?;
    println!("{receipt}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_mesh_arrays_work_with_workspace_json_features() {
        let terrain: Mesh = serde_json::from_str(
            r#"{
            "pos":[0.1,1.2,-2.3], "rgb":[0.25,0.5,0.75], "tri":[],
            "plants":[[0.1,0.2,0.3,0.0,0.4]], "branch":[0.0,1.8,8.6],
            "cabin":[1.0,0.0,2.0]
        }"#,
        )
        .unwrap();
        assert_eq!(terrain.pos, [0.1, 1.2, -2.3]);
        assert_eq!(terrain.plants[0][4], 0.4);
        let actor: Actor = serde_json::from_str(
            r#"{
            "positions":[0.1,1.2,-2.3],"colors":[0.25,0.5,0.75],"indices":[],
            "joints":[0,0,0,0],"weights":[1.0,0.0,0.0,0.0],
            "inverseBind":[],"morphs":{"blink":[0.0,0.001]}
        }"#,
        )
        .unwrap();
        assert_eq!(actor.positions, terrain.pos);
        assert_eq!(actor.colors, terrain.rgb);
    }
}
