//! Head close-ups of a published Persona through the real Player renderer,
//! for side-by-side hair comparisons (no gate, pictures for people).
//!
//! Renders the shipping 1280x720 / FOV 60 view with the camera at head height (0.72 m above the placement origin, which sits at hip height)
//! at each distance, then crops a square around the head and scales it up
//! (nearest) so far tiers stay visible. Writes `<out>/<label>_d<d>.png`.
//!
//!   cargo run --release -p foreplay-player --example persona_hair_views -- \
//!       <Scene.fscn> <out dir> <label> [ladder e.g. 68005,34002,17001,0]
//! Env: FOREPLAY_PERSONA_HAIR_WIDTH_COMP=0 renders without LOD widening.

use std::fs;
use std::path::PathBuf;

use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::portable_persona::PortablePersonaScene;
use foreplay_player::runtime::{PlayerRuntime, create_ir_node};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const FOV_Y_DEG: f32 = 60.0;
fn head_height_m() -> f32 {
    std::env::var("FOREPLAY_HAIR_VIEWS_HEAD_Y").ok().and_then(|v| v.parse().ok()).unwrap_or(0.72)
}
const DISTANCES: [f32; 4] = [1.0, 6.0, 18.0, 45.0];
const TILE: u32 = 512;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let scene_path = fs::canonicalize(PathBuf::from(&args[1])).expect("scene path");
    let out = PathBuf::from(&args[2]);
    let label = &args[3];
    fs::create_dir_all(&out).unwrap();

    let mut scene = IrScene::from_fscn_str(&fs::read_to_string(&scene_path).unwrap()).unwrap();
    let persona = scene
        .nodes
        .iter()
        .find(|(_, node)| node.properties.contains_key("persona_document"))
        .map(|(id, _)| *id)
        .expect("one Persona node");
    let camera = NodeId::new(1, 1000 + scene.nodes.len() as u32).unwrap();
    let mut camera_node = create_ir_node(camera, "Hair view camera", "Camera3D");
    camera_node.properties.insert("fov".into(), IrValue::F64(FOV_Y_DEG as f64));
    scene.nodes.insert(camera, camera_node);

    let loaded = PortablePersonaScene::load(&scene_path, &scene).expect("load Persona scene");
    let origin = loaded.instances()[&persona]
        .placement_origin(&scene.nodes[&persona])
        .to_array();
    let mut runtime = PlayerRuntime::new(scene.clone());
    eprintln!("adapter: {} origin {origin:?}", runtime.render_device.adapter_summary());
    runtime.set_portable_personas(loaded);
    if let Some(spec) = args.get(4) {
        let v: Vec<usize> = spec.split(',').map(|x| x.trim().parse().unwrap()).collect();
        runtime
            .portable_personas_mut()
            .set_authored_groom_lod_budget_ladder([v[0], v[1], v[2], v[3]])
            .expect("ladder");
    }

    let head = [origin[0], origin[1] + head_height_m(), origin[2]];
    if std::env::var("FOREPLAY_HAIR_VIEWS_ZOOM").is_ok() {
        zoom_views(&mut runtime, camera, persona, head, &out, label);
        return;
    }
    for distance in DISTANCES {
        let position = [head[0], head[1], head[2] + distance];
        let node = runtime.scene_tree.active_scene.nodes.get_mut(&camera).unwrap();
        node.properties.insert("position".into(), IrValue::Vec3(position));
        node.properties.insert("target".into(), IrValue::Vec3(head));
        let frame = runtime
            .render_offscreen_unified_hdr(WIDTH, HEIGHT)
            .unwrap_or_else(|error| panic!("render at {distance} m: {error:?}"));
        let ps = runtime.portable_personas();
        let tier = ps.lod_tiers()[&persona];
        let curves = ps.instances()[&persona].authored_groom_rendered_curves();
        // Square crop ~0.6 m wide around the head (min 24 px), scaled to TILE.
        let px_per_m = HEIGHT as f32 / (2.0 * distance * (FOV_Y_DEG.to_radians() / 2.0).tan());
        let side = ((0.6 * px_per_m) as u32).clamp(24, HEIGHT);
        let image = image::RgbaImage::from_raw(WIDTH, HEIGHT, frame.rgba8).unwrap();
        if std::env::var("FOREPLAY_HAIR_VIEWS_FULL").is_ok() {
            image.save(out.join(format!("{label}_d{distance:.0}_full.png"))).unwrap();
        }
        let x0 = WIDTH / 2 - side / 2;
        let y0 = HEIGHT / 2 - side / 2;
        let crop = image::imageops::crop_imm(&image, x0, y0, side, side).to_image();
        let tile = image::imageops::resize(&crop, TILE, TILE, image::imageops::FilterType::Nearest);
        let path = out.join(format!("{label}_d{distance:.0}.png"));
        tile.save(&path).unwrap();
        println!(
            "{label} d={distance} tier={tier:?} curves={curves:?} crop={side}px frame_ms={:.0} -> {}",
            frame.total_frame_ms,
            path.display()
        );
    }
}

/// Sharp views for people: each tier is rendered at its real camera distance
/// (so the Player picks the same LOD) through a narrow lens that fills a
/// 1024x1024 frame with the head, instead of enlarging a few pixels.
/// `context_*` frames are the true-size shipping view (1280x720, FOV 60).
fn zoom_views(
    runtime: &mut PlayerRuntime,
    camera: NodeId,
    persona: NodeId,
    head: [f32; 3],
    out: &std::path::Path,
    label: &str,
) {
    // (name, camera offset from head, look-at offset, frame height in m, size)
    let views: [(&str, [f32; 3], [f32; 3], f32, (u32, u32)); 9] = [
        ("hairline", [0.0, 0.10, 0.55], [0.0, 0.06, 0.06], 0.22, (1024, 1024)),
        ("crown", [0.35, 0.55, 0.75], [0.0, 0.08, 0.0], 0.42, (1024, 1024)),
        ("d1", [0.0, 0.0, 1.0], [0.0; 3], 0.7, (1024, 1024)),
        ("d6", [0.0, 0.0, 6.0], [0.0; 3], 0.7, (1024, 1024)),
        ("d18", [0.0, 0.0, 18.0], [0.0; 3], 0.7, (1024, 1024)),
        ("d45", [0.0, 0.0, 45.0], [0.0; 3], 0.7, (1024, 1024)),
        ("context_d6", [0.0, 0.0, 6.0], [0.0; 3], 0.0, (WIDTH, HEIGHT)),
        ("context_d18", [0.0, 0.0, 18.0], [0.0; 3], 0.0, (WIDTH, HEIGHT)),
        ("context_d45", [0.0, 0.0, 45.0], [0.0; 3], 0.0, (WIDTH, HEIGHT)),
    ];
    let only = std::env::var("FOREPLAY_HAIR_VIEWS_ONLY").ok();
    for (name, offset, look, frame_m, (w, h)) in views {
        if only.as_deref().is_some_and(|list| !list.split(',').any(|v| v == name)) {
            continue;
        }
        let position = [head[0] + offset[0], head[1] + offset[1], head[2] + offset[2]];
        let target = [head[0] + look[0], head[1] + look[1], head[2] + look[2]];
        let distance = (0..3).map(|i| (position[i] - target[i]).powi(2)).sum::<f32>().sqrt();
        let fov = if frame_m > 0.0 {
            (2.0 * (frame_m / 2.0 / distance).atan()).to_degrees()
        } else {
            FOV_Y_DEG
        };
        let node = runtime.scene_tree.active_scene.nodes.get_mut(&camera).unwrap();
        node.properties.insert("position".into(), IrValue::Vec3(position));
        node.properties.insert("target".into(), IrValue::Vec3(target));
        node.properties.insert("fov".into(), IrValue::F64(fov as f64));
        let warmup: usize = std::env::var("FOREPLAY_HAIR_VIEWS_WARMUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        for _ in 0..warmup {
            runtime.render_offscreen_unified_hdr(w, h).expect("warm-up frame");
        }
        let mut input = runtime.unified_scene_input(w, h).expect("scene input");
        // Screen-space GI is single-frame noise in an offscreen capture (dark,
        // speckled skin); it is off unless FOREPLAY_HAIR_VIEWS_OFF says otherwise.
        if let Ok(flags) = std::env::var("FOREPLAY_HAIR_VIEWS_OFF").or_else(|_| Ok::<_, ()>("ssgi".into())) {
            for flag in flags.split(',').filter(|f| !f.is_empty()) {
                match flag {
                    "ssgi" => input.config.enable_ssgi = false,
                    "ssr" => input.config.enable_ssr = false,
                    "fog" => input.config.enable_volumetric_fog = false,
                    "rays" => input.config.rays = Default::default(),
                    other => panic!("unknown flag {other}"),
                }
            }
        }
        let frame = runtime
            .render_device
            .render_scene_unified_hdr(&input)
            .unwrap_or_else(|error| panic!("render {name}: {error:?}"));
        let ps = runtime.portable_personas();
        let tier = ps.lod_tiers()[&persona];
        let curves = ps.instances()[&persona].authored_groom_rendered_curves();
        let image = image::RgbaImage::from_raw(w, h, frame.rgba8).unwrap();
        let path = out.join(format!("{label}_{name}.png"));
        image.save(&path).unwrap();
        println!(
            "{label} {name} dist={distance:.2} fov={fov:.2} tier={tier:?} curves={curves:?} frame_ms={:.0} -> {}",
            frame.total_frame_ms,
            path.display()
        );
    }
}
