// SPDX-License-Identifier: MPL-2.0
//! Render the local crossing export without a browser or a showcase dependency.
//! Pose evaluation already happened at export time. Skinning and expression
//! deltas are applied here before the snowfield renderer's HDR and shadow passes.
use super::*;
use bevy_math::Quat;
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Deserialize)]
struct Mesh {
    pos: Vec<f32>,
    rgb: Vec<f32>,
    tri: Vec<usize>,
    #[serde(default)]
    group: Vec<u8>,
    #[serde(default)]
    snow_depth: Vec<f32>,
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
    #[serde(default)]
    material: Vec<u8>,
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
                    p.load > 0. && p.mix[0] > 0.99 && p.b[2] > 18000.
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
            group: Vec::new(),
            snow_depth: Vec::new(),
            plants: Vec::new(),
            cabin: [0.; 3],
            branch: [0.; 3],
        })
    }
}
// Interpolate the same triangles that are sent to the shadow and color passes.
fn surface_height(mesh: &Mesh, p: Vec3) -> Option<f32> {
    let vertex = |i: usize| v(&mesh.pos[i * 3..]);
    let plane = |a: Vec3| bevy_math::Vec2::new(a.x, a.z);
    for tri in mesh.tri.chunks_exact(3) {
        let a = vertex(tri[0]);
        let ab = vertex(tri[1]) - a;
        let ac = vertex(tri[2]) - a;
        let det = plane(ab).perp_dot(plane(ac));
        if det.abs() < 1e-8 {
            continue;
        }
        let ap = plane(p - a);
        let u = ap.perp_dot(plane(ac)) / det;
        let w = plane(ab).perp_dot(ap) / det;
        if u >= -1e-5 && w >= -1e-5 && u + w <= 1.00001 {
            return Some(a.y + u * ab.y + w * ac.y);
        }
    }
    None
}

mod ground;
use foreplay_snow::{
    play::env::Env,
    render::{Draw, Frame, Look, Mat, Paint, Renderer},
    volume::Mesh as Surface,
};
const OFFSET: Vec3 = Vec3::new(0., 0., 10.);

impl Mesh {
    fn surface(&self, transform: Mat4, group: Option<u8>) -> Result<Surface, String> {
        let n = self.pos.len() / 3;
        if !self.pos.len().is_multiple_of(3)
            || !self.tri.len().is_multiple_of(3)
            || self.tri.iter().any(|&i| i >= n)
            || self.rgb.len() != self.pos.len()
            || (!self.group.is_empty() && self.group.len() != n)
        {
            return Err("Malformed winter mesh".into());
        }
        let points: Vec<_> = self
            .pos
            .chunks_exact(3)
            .map(|a| transform.transform_point3(v(a)))
            .collect();
        if points.iter().any(|a| !a.is_finite()) {
            return Err("Nonfinite point".into());
        }
        let mut normals = vec![Vec3::ZERO; n];
        let mut surface = Surface::default();
        for f in self.tri.chunks_exact(3) {
            if group.is_some_and(|k| self.group.get(f[0]).copied().unwrap_or(0) != k) {
                continue;
            }
            let [a, b, c] = [f[0], f[1], f[2]].map(|i| points[i]);
            let normal = (b - a).cross(c - a);
            for &i in f {
                normals[i] += normal;
                surface.i.push(i as u32)
            }
        }
        for (p, n) in points.into_iter().zip(normals) {
            surface.v.extend(p.to_array());
            surface
                .v
                .extend(n.try_normalize().unwrap_or(Vec3::Y).to_array());
            surface.v.extend([0., 1.]);
        }
        Ok(surface)
    }
}

fn static_scene(renderer: &mut Renderer, g: &Geometry, r: &Record) -> Result<Vec<Draw>, String> {
    let mut draws = Vec::new();
    let wood = Mat::stuff(8., vec3(0.135, 0.068, 0.029), vec3(0.40, 0.23, 0.106));
    let stone = Mat::stuff(9., Vec3::splat(0.21), Vec3::ZERO);
    let cabin = g.scenery.get("cabin").ok_or("Missing cabin")?;
    let mut add = |surface: Surface, paint, mat| {
        if !surface.i.is_empty() {
            draws.push(Draw {
                mesh: renderer.mesh(&surface),
                paint,
                mat,
                show: true,
                cast: true,
            })
        }
    };
    for (k, mat) in [
        wood,
        stone,
        Mat::stuff(14., Vec3::ONE, Vec3::ZERO),
        Mat::snow(0.22, 0.1, 0.5, 0.0),
        Mat::stuff(11., Vec3::splat(0.08), Vec3::ZERO),
        wood,
    ]
    .into_iter()
    .enumerate()
    {
        let transform = Mat4::from_translation(Vec3::from(r.terrain.cabin) - OFFSET);
        let mut surface = cabin.surface(transform, Some(k as u8))?;
        // The wood and stone shaders use aux.y for diffuse occlusion. Retain
        // variations in the MatSynth finish underneath their detailed grain.
        if matches!(k, 0 | 1 | 5) {
            for (vertex, color) in surface.v.chunks_exact_mut(8).zip(cabin.rgb.chunks_exact(3)) {
                let luminance = v(color).dot(vec3(0.2126, 0.7152, 0.0722));
                vertex[7] = (luminance / 0.19).sqrt().clamp(0.34, 1.0);
            }
        }
        add(
            surface,
            if k == 3 { Paint::Snow } else { Paint::Stuff },
            mat,
        );
    }
    let branch = g.scenery.get("branch").ok_or("Missing branch")?;
    add(
        branch.surface(
            Mat4::from_scale_rotation_translation(
                vec3(2.3, 1., 1.),
                Quat::IDENTITY,
                Vec3::from(r.terrain.branch) - OFFSET,
            ),
            None,
        )?,
        Paint::Stuff,
        Mat::stuff(10., Vec3::ZERO, Vec3::ZERO),
    );
    let rock = g.scenery.get("rock").ok_or("Missing rock")?;
    let mut stones = Surface::default();
    for (j, &[x, y, z, kind, s]) in r.terrain.plants.iter().enumerate() {
        if kind == 0. {
            continue;
        }
        let m = rock.surface(
            Mat4::from_scale_rotation_translation(
                Vec3::splat(s * 3.),
                Quat::from_rotation_y(j as f32 * 2.4),
                vec3(x, y, z) - OFFSET,
            ),
            None,
        )?;
        let base = (stones.v.len() / 8) as u32;
        stones.v.extend(m.v);
        stones.i.extend(m.i.into_iter().map(|x| base + x));
    }
    add(stones, Paint::Stuff, stone);
    // Build solid treads from the exported support heights.
    let mut boards = Surface::default();
    for row in 0..24 {
        let z = 2.4 - (row as f32 + 0.5) * 0.22;
        let y = surface_height(&r.terrain, vec3(0., 0., z)).ok_or("Missing tread")?;
        let center = vec3(0., y - 0.066, z) - OFFSET;
        let half = vec3(1.49, 0.066, 0.108);
        for (n, u) in [
            (Vec3::Y, Vec3::X),
            (Vec3::Z, Vec3::X),
            (-Vec3::Z, Vec3::X),
            (Vec3::X, Vec3::Y),
            (-Vec3::X, Vec3::Y),
        ] {
            let base = (boards.v.len() / 8) as u32;
            for (s, t) in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)] {
                boards
                    .v
                    .extend((center + half * (n + u * s + n.cross(u) * t)).to_array());
                boards.v.extend(n.to_array());
                boards.v.extend([0., 0.86]);
            }
            boards.i.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
        }
    }
    add(boards, Paint::Stuff, wood);
    Ok(draws)
}

fn pose(
    g: &Geometry,
    r: &Record,
    index: usize,
    portrait: bool,
    renderer: &mut Renderer,
    frame: &mut Frame,
) -> Result<usize, String> {
    let (pair, wind) = &r.frames[index];
    let root = v(&pair[0].b) * 0.0001 - OFFSET;
    let focus = if portrait {
        v(&pair[0].b[42..]) * 0.0001 + Vec3::Y * 0.13 - OFFSET
    } else {
        root + vec3(0., 0.14, -0.55)
    };
    let offset = if portrait {
        vec3(-0.45, 0.1, 1.15)
    } else if root.z < -8. {
        vec3(-2.8, 0.96, 4.0)
    } else if pair[0].depth > 0.5 {
        vec3(2.4, 0.55, 1.95)
    } else {
        vec3(2.35, 0.72, 3.15)
    };
    frame.eye = focus + offset;
    frame.turn = Quat::from_mat4(&look_at(frame.eye, focus).inverse());
    frame.fov = if portrait { 36.0_f32 } else { 42.0_f32 }.to_radians();
    frame.near = (focus, 5.8);
    frame.time = index as f32 / 30.;
    frame.focus = (offset.length(), if portrait { 0.012 } else { 0.002 });
    frame.flake_wind = vec3(wind[0], 0., wind[1]);
    let mut count = 0;
    for (i, p) in pair.iter().enumerate() {
        let person = g.actor.skin(p, i == 1)?;
        let mut mesh = person.surface(Mat4::from_translation(-OFFSET), None)?;
        if !g.actor.material.is_empty() && g.actor.material.len() != mesh.v.len() / 8 {
            return Err("Mismatched Genny materials".into());
        }
        for (vertex, &material) in mesh.v.chunks_exact_mut(8).zip(&g.actor.material) {
            vertex[6] = material as f32;
        }
        let colors = person
            .rgb
            .chunks_exact(3)
            .map(|c| v(c).to_array())
            .collect::<Vec<_>>();
        let id = renderer.mesh(&mesh);
        renderer.folk(id, &mesh.v, &mesh.i, &colors);
        frame.draws.push(Draw {
            mesh: id,
            paint: Paint::Folk,
            mat: Mat::stuff(0., Vec3::ONE, Vec3::ZERO),
            cast: true,
            show: true,
        });
        count += mesh.i.len() / 3;
    }
    let land = &r.terrain;
    let release = r
        .frames
        .iter()
        .position(|(pair, _)| pair[0].load == 0.)
        .unwrap_or(index);
    let mut hand = v(&r.frames[index.min(release)].0[0].b[147..]) * 0.0001;
    let tilt = Quat::from_rotation_z(0.12);
    if index >= release {
        let bag = g.scenery.get("bag").ok_or("Missing bag")?;
        let bottom = bag
            .pos
            .chunks_exact(3)
            .map(|xyz| (tilt * v(xyz)).y)
            .reduce(f32::min)
            .ok_or("Empty bag")?;
        let floor = surface_height(land, hand).ok_or("Bag outside terrain")?;
        hand.y = (hand.y - 4.905 * ((index - release) as f32 / 30.).powi(2)).max(floor - bottom);
    }
    let bag = g.scenery.get("bag").ok_or("Missing bag")?;
    let mesh = bag.surface(Mat4::from_rotation_translation(tilt, hand - OFFSET), None)?;
    frame.draws.push(Draw {
        mesh: renderer.mesh(&mesh),
        paint: Paint::Stuff,
        mat: Mat::stuff(11., Vec3::splat(0.029), Vec3::ZERO),
        cast: true,
        show: true,
    });
    Ok(count)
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
    let mut views = r.views()?;
    // Contacts accumulate, even when the portrait precedes the first step.
    views.sort_by_key(|v| v.1);
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    super::report_adapter(&gpu);
    let info = gpu.adapter().ok_or("Missing adapter")?.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err("Hardware GPU required".into());
    }
    let device = gpu.device().ok_or("Missing device")?;
    let queue = gpu.queue().ok_or("Missing queue")?;
    let format = TextureFormat::Rgba8Unorm;
    let mut snow = ground::field(&r)?;
    // Same trunk and overhanging branch as the portable replay.
    let mut sites = vec![(-1.54, r.terrain.branch[2] - OFFSET.z, 6.72)];
    for &[x, _, z, kind, s] in &r.terrain.plants {
        if kind == 0.
            && x.abs() > 3.6
            && (z > 1. || x.abs() > 5.)
            && sites
                .iter()
                .all(|&(a, b, _): &(f32, f32, f32)| (x - a).hypot(z - 10. - b) > 2.6)
        {
            sites.push((x, z - 10., s * 21.));
        }
    }
    let mut grove = Env::grove(&snow, &sites);
    let mut renderer = Renderer::new(device.clone(), queue.clone(), format, Look::FINE, &mut snow);
    renderer.water_level = Some(0.);
    // Skylight keeps the sheltered side of the cast legible.
    renderer.light.sky *= 1.25;
    let scenery = static_scene(&mut renderer, &g, &r)?;
    let mut contacts = r.marks.clone();
    contacts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut contacts = contacts.iter().enumerate().peekable();
    let target = texture(device, [1280, 720], format, 1, Usage::COPY_SRC);
    fs::create_dir(output).map_err(|e| format!("Use a new gallery directory: {e}"))?;
    let mut frames = Vec::new();
    for (name, i) in views {
        let mut frame = Frame {
            draws: scenery.clone(),
            ..Default::default()
        };
        let count = pose(&g, &r, i, name == "face", &mut renderer, &mut frame)?;
        while let Some((seed, &(_, x, _, z, yaw, _, _, _))) =
            contacts.next_if(|(_, m)| m.0 <= frame.time)
        {
            if snow.f.depth(x, z - 10.) > 0.04 {
                snow.f
                    .stamp_foot(x, z - 10., yaw, 0.29, 0.108, 54., seed as u32 + 1);
            }
        }
        grove.draw(&mut renderer, &mut snow, &mut frame);
        renderer.render(
            &mut snow,
            &frame,
            &target.create_view(&Default::default()),
            1280,
            720,
        );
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
            "view":name,"frame":i,"actor_triangles":count,"firs":sites.len(),
            "mix":p.mix,"snow_m":p.snow,"water_m":p.depth,"wind":wind,
            "duck":p.duck,"slide":p.slide,"flex":p.flex,"face":p.face,"follow":pair[1].follow,
            "prints":r.marks.iter().filter(|m|m.0<=i as f32/30.).count()
        }));
    }
    let receipt = serde_json::json!({"renderer":"foreplay-snow/fine","cell_m":snow.f.g.cell,"cabin_groups":g.scenery["cabin"].group.iter().collect::<std::collections::BTreeSet<_>>().len(),"gpu":info.name,"backend":format!("{:?}",info.backend),"frames":frames});
    fs::write(output.join("receipt.json"), receipt.to_string()).map_err(|e| e.to_string())?;
    println!("{receipt}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_load_follows_sloped_ground_and_skips_degenerate_faces() {
        let mesh: Mesh = serde_json::from_str(
            r#"{"pos":[0,1,0, 1,2,0, 0,3,1],"rgb":[0,0,0,0,0,0,0,0,0],"tri":[0,0,1,2,1,0]}"#,
        )
        .unwrap();
        assert_eq!(surface_height(&mesh, vec3(0.25, 10., 0.5)), Some(2.25));
        assert_eq!(surface_height(&mesh, vec3(1., 0., 1.)), None);
    }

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
