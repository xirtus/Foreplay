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
