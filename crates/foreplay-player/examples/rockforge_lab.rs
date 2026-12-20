// SPDX-License-Identifier: MPL-2.0
//! Loopback-only RockForge review page powered by the live player renderer.
#[path = "rockforge_lab/catalog.rs"]
mod catalog;

use std::{
    collections::{HashMap, VecDeque},
    error::Error,
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

use bevy_math::{Mat4, Vec3};
use catalog::SPECIMENS;
use foreplay_ir::{
    EditorCommand, IrScene, IrValue, NodeId,
    rock_recipe::{
        RockAttributeSplat, RockRecipe, RockRecipeBinding, RockSilhouette, RockSplatTarget,
        RockWeathering, RockWeatheringKind,
    },
};
use foreplay_player::runtime::{cook_rock_preview_draw, create_ir_node};
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, PerspectiveCamera3D, WgpuRenderDevice,
    rays_house::causal_matsynth::rock_material::LiveRockMaterial,
    unified_pipeline::{UnifiedDrawExtras, UnifiedPipelineConfig, UnifiedRenderFrameInput},
};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

const PAGE: &str = include_str!("rockforge_lab/index.html");
const CACHE_LIMIT: usize = 8;
type CachedRock = (RockRecipe, HardwareDrawItem3D, LiveRockMaterial);

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("--scene") {
        let path = args.next().ok_or("--scene takes an output .fscn path")?;
        return write_playable_scene(Path::new(&path));
    }
    let port = first.as_deref().unwrap_or("8094").parse::<u16>()?;
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    let mut lab = Lab::new()?;
    println!("RockForge Lab at http://{}", listener.local_addr()?);
    for connection in listener.incoming() {
        let mut socket = connection?;
        socket.set_read_timeout(Some(Duration::from_secs(2)))?;
        socket.set_write_timeout(Some(Duration::from_secs(3)))?;
        if let Err(error) = handle(&mut socket, &mut lab)
            && !matches!(
                error.kind(),
                std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
            )
        {
            eprintln!("gallery request: {error}");
        }
    }
    Ok(())
}

fn write_playable_scene(path: &Path) -> Result<(), Box<dyn Error>> {
    let mut scene = IrScene::new("RockForge talus and erosion");
    let base = RockRecipe::silhouette_preset(RockSilhouette::TalusOutcrop, 42);
    let mut worn = base.clone();
    worn.weathering.push(RockWeathering {
        kind: RockWeatheringKind::WindAbrasion,
        intensity: 0.92,
        feature_scale_m: 1.15,
        azimuth_deg: 47.0,
        elevation_deg: 12.0,
        height_range_m: None,
    });
    for (index, (name, recipe, x)) in [("Fresh talus", base, -2.6), ("Wind-worn talus", worn, 2.6)]
        .into_iter()
        .enumerate()
    {
        let id = NodeId::new(index as u32 + 1, 1).expect("nonzero generation");
        let EditorCommand::InsertNode { mut node } =
            (RockRecipeBinding { recipe }).insert_command(id, name.into())?
        else {
            unreachable!("RockForge inserts a typed scene node");
        };
        node.properties
            .insert("position".into(), IrValue::Vec3([x, 1.44, 0.0]));
        scene.nodes.insert(id, node);
    }
    let camera_id = NodeId::new(3, 1).expect("nonzero generation");
    let mut camera = create_ir_node(camera_id, "Field camera", "Camera3D");
    camera
        .properties
        .insert("position".into(), IrValue::Vec3([3.3, 4.1, 14.6]));
    camera
        .properties
        .insert("target".into(), IrValue::Vec3([0.0, 1.2, 0.0]));
    camera.properties.insert("fov".into(), IrValue::F64(40.0));
    scene.nodes.insert(camera_id, camera);
    let ground_id = NodeId::new(4, 1).expect("nonzero generation");
    let mut ground = create_ir_node(ground_id, "Review ground", "StaticBody3D");
    ground
        .properties
        .insert("position".into(), IrValue::Vec3([0.0, -0.35, 0.0]));
    ground
        .properties
        .insert("size".into(), IrValue::Vec3([25.0, 0.7, 25.0]));
    ground.properties.insert(
        "albedo_color".into(),
        IrValue::Color([0.11, 0.13, 0.12, 1.0]),
    );
    scene.nodes.insert(ground_id, ground);
    std::fs::write(path, scene.to_fscn_string())?;
    Ok(())
}

struct Lab {
    device: WgpuRenderDevice,
    cache: VecDeque<CachedRock>,
    config: UnifiedPipelineConfig,
}

impl Lab {
    fn new() -> Result<Self, Box<dyn Error>> {
        let device = WgpuRenderDevice::new_or_fallback();
        if !device.is_hardware_accelerated() {
            return Err("RockForge Lab needs the player's hardware renderer".into());
        }
        let mut config = UnifiedPipelineConfig {
            enable_volumetric_fog: false,
            enable_ssgi: false,
            enable_ssr: false,
            enable_decals: false,
            ..Default::default()
        };
        config.scene.clear_color = [0.041, 0.046, 0.044, 1.0];
        config.scene.hdr.exposure_ev = -1.4;
        config.scene.gi.ambient_color = [0.13, 0.15, 0.17];
        config.scene.gi.sky_ibl_intensity = 0.38;
        Ok(Self {
            device,
            cache: VecDeque::new(),
            config,
        })
    }

    fn frame(&mut self, query: &HashMap<&str, &str>) -> Result<(Vec<u8>, usize, f64), String> {
        let index = query
            .get("id")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let specimen = SPECIMENS.get(index).ok_or("Unknown specimen")?;
        let seed = query.get("seed").and_then(|v| v.parse().ok());
        let mut fresh = specimen.recipe(index, seed);
        let thumbnail = query.get("thumb") == Some(&"1");
        if thumbnail {
            fresh.subdivisions = fresh.subdivisions.min(10);
        }
        let mut recipe = fresh.clone();
        let strength = number(query, "strength", 0.0, 0.0, 1.0)?;
        if strength > 0.0 {
            let kind = query
                .get("kind")
                .and_then(|v| RockWeatheringKind::from_key(v))
                .ok_or("Unknown weathering process")?;
            let floor = number(query, "floor", 0.0, 0.0, 0.98)?;
            let ceiling = number(query, "ceiling", 1.0, floor + 0.01, 1.0)?;
            let height_range_m = (floor > 0.0 || ceiling < 1.0).then_some([
                (floor - 0.5) * recipe.height_m,
                (ceiling - 0.5) * recipe.height_m,
            ]);
            recipe.weathering.push(RockWeathering {
                kind,
                intensity: strength,
                feature_scale_m: recipe.diameter_m * number(query, "scale", 0.35, 0.04, 1.0)?,
                azimuth_deg: number(query, "direction", 35.0, -360.0, 360.0)?,
                elevation_deg: number(query, "elevation", 15.0, -90.0, 90.0)?,
                height_range_m,
            });
        }

        if let Some(target) = query.get("splat").filter(|&&value| value != "none") {
            let target = RockSplatTarget::from_key(target).ok_or("Unknown splat attribute")?;
            let bearing = number(query, "splat_bearing", 36.0, -180.0, 180.0)?.to_radians();
            let height = number(query, "splat_height", 0.55, 0.0, 1.0)?;
            let spread = number(query, "splat_spread", 0.19, 0.03, 0.55)?;
            let width = recipe.diameter_m;
            let y = recipe.height_m;
            recipe.attribute_splats.push(RockAttributeSplat {
                target,
                center_m: [
                    bearing.sin() * width * 0.30,
                    (height - 0.5) * y,
                    bearing.cos() * width * 0.30,
                ],
                sigma_m: [
                    (width * spread).max(0.001),
                    (y * spread).max(0.001),
                    (width * spread).max(0.001),
                ],
                strength: number(query, "splat_strength", 0.9, 0.0, 1.0)?,
            });
        }

        let started = Instant::now();
        let (min, max) = self
            .draw(fresh)?
            .1
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.position))
            .fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(a, b), p| (a.min(p), b.max(p)),
            );
        let (_, draw, material) = self.draw(recipe)?;
        let mut rock = draw.clone();
        let material = *material;
        let triangles = rock.indices.len() / 3;

        let center = (min + max) * 0.5;
        let span = (max - min).max_element();
        let scale = 2.0 / span;
        // Normalize only the review camera and stage. The shader keeps recipe metres.
        rock.model_matrix = Mat4::from_scale(Vec3::splat(scale)) * Mat4::from_translation(-center);
        let floor_y = (min.y - center.y) * scale + 0.015;
        let azimuth = number(query, "view", 36.0, -360.0, 360.0)?.to_radians();
        let elevation = number(query, "pitch", 20.0, -8.0, 75.0)?.to_radians();
        let zoom = number(query, "zoom", 1.0, 0.85, 3.0)?;
        let eye = (if zoom > 1.5 { 4.3 } else { 4.55 }) / zoom
            * Vec3::new(
                azimuth.sin() * elevation.cos(),
                elevation.sin(),
                azimuth.cos() * elevation.cos(),
            );
        let target = Vec3::new(0.0, -0.05, 0.0);
        let (width, height) = if thumbnail { (256, 160) } else { (650, 430) };
        let mut camera = PerspectiveCamera3D::new(eye, 35.0, width as f32 / height as f32);
        camera.look_at(target, Vec3::Y);
        let mut frame = UnifiedRenderFrameInput::new(width, height, camera);
        frame.config.clone_from(&self.config);
        let mut floor = HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_scale_rotation_translation(
                Vec3::new(120.0, 0.1, 120.0),
                Default::default(),
                Vec3::new(0.0, floor_y - 0.05, 0.0),
            ),
            [0.055, 0.068, 0.063, 1.0],
            0.92,
            0.0,
        );
        floor.cast_shadows = false;
        frame.draw_items.extend([rock, floor]);
        let live = query.get("surface") != Some(&"vertex");
        frame.draw_item_extras.push(UnifiedDrawExtras {
            live_rock: live.then_some(material),
            ..Default::default()
        });
        let light_angle = number(query, "light", -36.0, -360.0, 360.0)?.to_radians();
        frame.lights.extend([
            ClusteredLight3D::directional(
                [-light_angle.sin(), -0.75, -light_angle.cos()],
                [1.0, 0.91, 0.80],
                2.3,
                true,
            ),
            ClusteredLight3D::directional([0.49, -0.46, 0.72], [0.69, 0.81, 1.0], 0.72, false),
        ]);
        let pixels = self
            .device
            .render_scene_unified_hdr(&frame)
            .map_err(|e| e.to_string())?;
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&pixels.rgba8, width, height, ExtendedColorType::Rgba8)
            .map_err(|e| e.to_string())?;
        Ok((png, triangles, started.elapsed().as_secs_f64() * 1000.0))
    }

    fn draw(&mut self, recipe: RockRecipe) -> Result<&CachedRock, String> {
        let found = self.cache.iter().position(|(entry, _, _)| entry == &recipe);
        let cached = if let Some(index) = found {
            self.cache
                .remove(index)
                .expect("position came from the cache")
        } else {
            let (draw, material) = cook_rock_preview_draw(&recipe)?;
            (recipe, draw, material)
        };
        self.cache.push_front(cached);
        self.cache.truncate(CACHE_LIMIT);
        Ok(self.cache.front().expect("a rock was just cached"))
    }
}

fn number(
    query: &HashMap<&str, &str>,
    key: &str,
    default: f32,
    min: f32,
    max: f32,
) -> Result<f32, String> {
    match query.get(key) {
        Some(&s) => s
            .parse()
            .ok()
            .filter(|x| (min..=max).contains(x))
            .ok_or_else(|| format!("Invalid {key}")),
        None => Ok(default),
    }
}

fn handle(socket: &mut TcpStream, lab: &mut Lab) -> std::io::Result<()> {
    let mut request = String::new();
    BufReader::new(&mut *socket)
        .take(2048)
        .read_line(&mut request)?;
    if request.is_empty() {
        return Ok(());
    }
    let mut parts = request.split_ascii_whitespace();
    if parts.next() != Some("GET") {
        return respond(
            socket,
            "405 Method Not Allowed",
            "text/plain",
            "",
            b"GET requests only",
        );
    }
    let target = parts.next().unwrap_or("/");
    let (path, params) = target.split_once('?').unwrap_or((target, ""));
    match path {
        "/" | "/index.html" => respond(
            socket,
            "200 OK",
            "text/html; charset=utf-8",
            "",
            PAGE.as_bytes(),
        ),
        "/catalog.json" => {
            let entries: Vec<_> = SPECIMENS.iter().enumerate().map(|(id, spec)| {
                let recipe = spec.recipe(id, None);
                serde_json::json!({"id": id, "name": spec.name, "family": spec.family, "recipe": recipe})
            }).collect();
            respond(
                socket,
                "200 OK",
                "application/json",
                "",
                serde_json::to_string(&entries)?.as_bytes(),
            )
        }
        "/frame.png" => {
            let query = params
                .split('&')
                .filter_map(|pair| pair.split_once('='))
                .collect();
            match lab.frame(&query) {
                Ok((png, triangles, ms)) => respond(
                    socket,
                    "200 OK",
                    "image/png",
                    &format!(
                        "X-RockForge-Triangles: {triangles}\r\nX-RockForge-Review-Ms: {ms:.0}\r\n"
                    ),
                    &png,
                ),
                Err(error) => respond(
                    socket,
                    "422 Unprocessable Content",
                    "text/plain; charset=utf-8",
                    "",
                    error.as_bytes(),
                ),
            }
        }
        _ => respond(
            socket,
            "404 Not Found",
            "text/plain",
            "",
            b"Unknown gallery endpoint",
        ),
    }
}

fn respond(
    socket: &mut TcpStream,
    status: &str,
    media: &str,
    headers: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write!(
        socket,
        "HTTP/1.1 {status}\r\nContent-Type: {media}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n{headers}\r\n",
        body.len()
    )?;
    socket.write_all(body)
}
