// SPDX-License-Identifier: GPL-3.0-only
//! Generate a portable RockForge gallery with the production Three.js scene compiler.

use foreplay_ir::rock_recipe::{
    RockFormation, RockOutput, RockRecipe, RockRecipeBinding, RockWeathering,
};
use foreplay_ir::{EditorCommand, IrScene, IrValue, NodeId};
use foreplay_threejs::{ThreeJsExportOptions, compile_ir_to_threejs_project};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).map(PathBuf::from).ok_or(
        "Usage: cargo run -p foreplay-threejs --example rockforge_preview -- <new output directory>",
    )?;
    let mut scene = IrScene::new("RockForge gallery");
    let samples = [
        (
            "Layered sandstone",
            RockFormation::LayeredSandstone,
            RockOutput::SingleStone,
        ),
        (
            "Basalt fracture kit",
            RockFormation::ColumnarBasalt,
            RockOutput::FractureKit,
        ),
        (
            "River cobble",
            RockFormation::RiverCobble,
            RockOutput::SingleStone,
        ),
        (
            "Carved limestone",
            RockFormation::Limestone,
            RockOutput::Tunnel,
        ),
        (
            "Raw emerald",
            RockFormation::Emerald,
            RockOutput::RawCrystal,
        ),
        ("Cut diamond", RockFormation::Diamond, RockOutput::CutGem),
    ];
    for (index, (label, formation, output)) in samples.into_iter().enumerate() {
        let id = NodeId::new(index as u32 + 1, 1).expect("nonzero generation");
        let mut recipe = RockRecipe::preset(formation, 1.55, 1.35, 50 + index as u64);
        recipe.output = output;
        if output == RockOutput::FractureKit {
            recipe.fracture_count = Some(7);
        }
        if formation == RockFormation::LayeredSandstone {
            recipe.weathering.push(RockWeathering {
                azimuth_deg: 38.0,
                ..RockWeathering::default()
            });
        }
        let EditorCommand::InsertNode { mut node } =
            (RockRecipeBinding { recipe }).insert_command(id, label.into())?
        else {
            unreachable!("RockForge insertion produces an insert command");
        };
        node.properties.insert(
            "position".into(),
            IrValue::Vec3([
                (index % 3) as f32 * 2.65 - 2.65,
                0.0,
                (index / 3) as f32 * 2.65 - 1.325,
            ]),
        );
        scene.nodes.insert(id, node);
    }

    let options = ThreeJsExportOptions {
        project_name: "RockForge Gallery".into(),
        use_webgpu_renderer: false,
        include_feel_dev_hud: false,
        include_atlas_json: false,
        ..ThreeJsExportOptions::default()
    };
    let mut bundle =
        compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &options)?;
    bundle.files.insert("src/main.ts".into(), PREVIEW.into());
    if let Some(html) = bundle.files.get_mut("index.html") {
        *html = html.replacen("<head>", "<head><link rel=\"icon\" href=\"data:,\">", 1);
    }
    fs::create_dir(&path)?;
    for (name, contents) in bundle.files {
        let file = path.join(name);
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(file, contents)?;
    }
    println!("Gallery written to {}", path.display());
    println!("Run npm install, then npm run dev in that directory.");
    Ok(())
}

const PREVIEW: &str = r#"
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildScene } from './scene';
import { feelStore } from './feel';
import { SignalBus } from './signals';

const canvas = document.getElementById('canvas') as HTMLCanvasElement;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
const { scene, camera, nodes, lights } = buildScene(new SignalBus(), feelStore);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.AgXToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
scene.background = new THREE.Color('#151920');
for (const light of lights) light.removeFromParent();
const key = new THREE.DirectionalLight('#fff1d5', 2.9);
key.position.set(-3.5, 7.5, 4.5);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024);
key.shadow.camera.left = key.shadow.camera.bottom = -5;
key.shadow.camera.right = key.shadow.camera.top = 5;
key.shadow.normalBias = 0.015;
scene.add(key);
const rim = new THREE.DirectionalLight('#b4c6ff', 1.75);
rim.position.set(2, 4, -6);
scene.add(rim);

const pmrem = new THREE.PMREMGenerator(renderer);
const room = new RoomEnvironment();
const environment = pmrem.fromScene(room);
scene.environment = environment.texture;
scene.environmentIntensity = 0.45;
room.dispose();
pmrem.dispose();

const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(100, 100),
    new THREE.MeshStandardMaterial({ color: '#363d49', roughness: 0.86 }),
);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

const overview = new THREE.Vector3(2.7, 4.2, 6.6);
camera.fov = 42;
camera.position.copy(overview);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;
controls.target.set(0, 0, 0);

const picker = document.createElement('select');
picker.setAttribute('aria-label', 'Focus rock');
picker.style.cssText = 'position:fixed;top:16px;left:16px;padding:8px;color:white;background:#21252b';
picker.add(new Option('View gallery', ''));
for (const [id, node] of nodes) {
    if (node instanceof THREE.Mesh && node.userData.rockForgeMaterial) {
        node.geometry.computeBoundingBox();
        node.position.y = -(node.geometry.boundingBox?.min.y ?? 0);
        picker.add(new Option(node.name, String(id)));
    }
}
picker.addEventListener('change', () => {
    const node = nodes.get(Number(picker.value));
    for (const entry of nodes.values()) {
        if (entry instanceof THREE.Mesh) entry.visible = !node || entry === node;
    }
    if (node instanceof THREE.Mesh) {
        controls.target.copy(node.position);
        camera.position.copy(node.position).add(new THREE.Vector3(1.4, 0.85, 2.3));
    } else {
        controls.target.set(0, 0, 0);
        camera.position.copy(overview);
    }
    controls.update();
});
document.body.appendChild(picker);

function resize() {
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();
renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
});
"#;
