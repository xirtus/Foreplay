// SPDX-License-Identifier: MPL-2.0
//! Original native environment study with fixed review cameras and free walking.

mod ambient;
mod blossoms;
mod checkpoint;
mod contact_play_review;
mod contact_trail;
mod deep_snow;
mod flock;
mod flora;
mod flora_patch;
mod foot_play_review;
mod foot_surface;
mod graphics;
mod ground;
mod interchange;
#[path = "../interchange_drive/replay.rs"]
mod interchange_replay;
mod live_cave;
mod live_reach;
mod live_replay;
mod mud_cinema;
mod mud_cinema_audio;
mod mud_coat;
mod mud_drive;
mod mud_film;
mod mud_k10;
mod mud_k10_model;
mod mud_spray;
mod mud_trail;
mod mud_wiper;
mod player_save;
mod rain_wet;
mod road;
mod salmon_run;
mod scans;
mod season_visual;
mod seasonal_play;
mod seasonal_water;
mod snow_caps;
mod snow_clumps;
mod snow_impact;
mod snow_ledge;
mod snow_ledge_mesh;
mod snow_tools;
mod snowman_play;
mod walk;
mod water;
mod sores;
mod wildlife;

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use bytemuck::{Pod, Zeroable};
use foreplay_ir::{
    IrScene, NodeId,
    flora_patch::FloraPatchRecipe,
    flora_recipe::{FLORA_TREE_CLASS, FloraRecipe},
};
use std::error::Error;
use std::io::Read;
use std::net::SocketAddr;
use std::path::Path;
use std::time::Instant;

use ground::{river_surface, river_x, terrain_height};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub surface: u32,
    pub uv: [f32; 2],
    pub hinge: [f32; 3],
    pub hinge_axis: u32,
    pub skin: [u32; 2],
}

impl Vertex {
    pub fn new(position: Vec3, normal: Vec3, color: [f32; 3], surface: u32) -> Self {
        Self {
            position: position.to_array(),
            normal: normal.to_array(),
            color,
            surface,
            uv: [0.0; 2],
            hinge: [0.0; 3],
            hinge_axis: 0,
            skin: [0; 2],
        }
    }

    pub fn with_uv(mut self, offset_m: f32, station_m: f32) -> Self {
        self.uv = [offset_m, station_m];
        self
    }

    pub fn with_hinge(mut self, pivot: Vec3, axis: Vec3) -> Self {
        let [x, y, z] = axis
            .to_array()
            .map(|v| ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u32);
        self.hinge = pivot.to_array();
        self.hinge_axis = x | (y << 8) | (z << 16);
        self
    }

    fn with_wind(mut self, binding: foreplay_flora::hornbeam::HornbeamWindBinding) -> Self {
        let [a, b] = binding.joints;
        self.skin = [a | (b << 16), binding.weight.to_bits()];
        self
    }
}

#[derive(Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl Mesh {
    fn append(&mut self, other: Mesh) {
        let base = self.vertices.len() as u32;
        self.vertices.extend(other.vertices);
        self.indices
            .extend(other.indices.into_iter().map(|index| index + base));
    }

    fn validate(&self) -> Result<(), String> {
        if self.indices.is_empty() || !self.indices.len().is_multiple_of(3) {
            return Err("empty or incomplete triangle list".into());
        }
        if self
            .indices
            .iter()
            .any(|index| *index as usize >= self.vertices.len())
        {
            return Err("mesh index exceeds vertex count".into());
        }
        if self.vertices.iter().any(|v| {
            (v.surface > interchange::SURFACE_MAX && !matches!(v.surface, 38..=39 | 60..=78))
                || v.position
                    .iter()
                    .chain(&v.normal)
                    .chain(&v.color)
                    .chain(&v.uv)
                    .chain(&v.hinge)
                    .any(|x| !x.is_finite())
        }) {
            return Err("non-finite vertex or unknown surface".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct View {
    eye: Vec3,
    target: Vec3,
    fov: f32,
}

fn view(index: usize) -> View {
    let make = |eye, target, fov| View { eye, target, fov };
    match index {
        0 => make(Vec3::new(-14.7, 4.15, 31.0), Vec3::new(1.5, 3.4, 5.0), 53.),
        1 => make(Vec3::new(7.5, 2.85, 5.0), Vec3::new(-2.5, 4.0, -24.5), 53.),
        5 => make(
            Vec3::new(2.8, 2.84, -7.9),
            Vec3::new(-3.15, 3.15, -22.9),
            50.,
        ),
        _ => make(
            Vec3::new(13.0, 8.3, -7.5),
            Vec3::new(-3.10, 4.05, -24.3),
            53.,
        ),
    }
}

struct World {
    solid: Mesh,
    hero: flora::HeroTree,
    water: Mesh,
    mud: Option<(Mesh, mud_trail::MudReceipt)>,
    lips: Vec<neptune::GpuLipSegment>,
    bank_film: water::bank_film::BankFilm,
    river_floes: Option<seasonal_water::RiverFloes>,
    scan_layers: Vec<(image::RgbaImage, image::RgbaImage)>,
    reach: Option<live_reach::Reach>,
}

impl World {
    fn build() -> Result<Self, String> {
        Self::with_hornbeam(&FloraRecipe::rainline_hero())
    }

    fn with_hornbeam(recipe: &FloraRecipe) -> Result<Self, String> {
        Self::assemble(recipe, None, water::CavePressureInputs::new())
    }

    fn live() -> Result<Self, String> {
        Self::assemble(
            &FloraRecipe::rainline_hero(),
            Some(live_cave::LiveCave::build()?),
            water::CavePressureInputs::new(),
        )
    }

    fn live_project(path: &Path) -> Result<Self, String> {
        let mut world = Self::live()?;
        world.open_project(path)?;
        Ok(world)
    }

    fn live_cave_scene(
        project: &Path,
        fscn: &Path,
        source: NodeId,
        passage: usize,
        endpoint: live_cave::CaveEndpoint,
    ) -> Result<Self, String> {
        const MAX_SCENE_BYTES: u64 = 32 * 1024 * 1024;
        let file =
            std::fs::File::open(fscn).map_err(|error| format!("open Rainline FSCN: {error}"))?;
        if !file
            .metadata()
            .map_err(|error| error.to_string())?
            .is_file()
        {
            return Err("Rainline cave source must be an FSCN file".into());
        }
        let mut data = String::new();
        file.take(MAX_SCENE_BYTES + 1)
            .read_to_string(&mut data)
            .map_err(|error| error.to_string())?;
        if data.len() as u64 > MAX_SCENE_BYTES {
            return Err("Rainline cave FSCN exceeds the scene file budget".into());
        }
        let scene = IrScene::from_fscn_str(&data).map_err(|error| error.to_string())?;
        let cave = live_cave::LiveCave::from_scene(&scene, source, passage, endpoint)?;
        let road_route = road::route()?;
        let ditch = road::LiveDitch::patch_bounds();
        let mud = mud_trail::bounds();
        for &[low, high] in cave.patches() {
            if low.cmple(ditch[1]).all() && high.cmpge(ditch[0]).all()
                || low.cmple(mud[1]).all() && high.cmpge(mud[0]).all()
                || road_route.iter().any(|p| {
                    let p = p.xz();
                    (p + Vec2::splat(2.4)).cmpge(low).all()
                        && (p - Vec2::splat(2.4)).cmple(high).all()
                })
            {
                return Err(
                    "Rainline FSCN cave overlay intersects existing Causeway support".into(),
                );
            }
        }
        println!(
            "Rainline FSCN cave overlay: {} terrain tiles, {} RockForge sources, selected {:?}/{} {:?}",
            cave.patches().len(),
            cave.accepted_recipes().count(),
            cave.source_id(),
            cave.passage_index(),
            cave.endpoint(),
        );
        let pressure = water::authored_pressure(&scene, &cave)?;
        let mut world = Self::assemble(&FloraRecipe::rainline_hero(), Some(cave), pressure)?;
        let reach = world
            .reach
            .as_mut()
            .ok_or("Rainline cave reach is unavailable")?;
        reach.set_cave_scene(checkpoint::CaveSceneSource {
            fingerprint: foreplay_player::embedded_pack::fnv1a_64(
                scene.to_fscn_string().as_bytes(),
            ),
            source,
            passage,
            end: matches!(endpoint, live_cave::CaveEndpoint::End),
        });
        world.open_project(project)?;
        Ok(world)
    }

    fn open_project(&mut self, path: &Path) -> Result<(), String> {
        let reach = self
            .reach
            .as_mut()
            .ok_or("Rainline live reach is unavailable")?;
        reach.open_project(path.to_owned())?;
        (self.water, self.lips) = reach.render_water()?;
        self.bank_film = reach.bank_film(&self.lips);
        Ok(())
    }

    fn assemble(
        recipe: &FloraRecipe,
        cave: Option<live_cave::LiveCave>,
        pressure: water::CavePressureInputs,
    ) -> Result<Self, String> {
        Self::assemble_with_patch(recipe, cave, pressure, None)
    }

    fn assemble_with_patch(
        recipe: &FloraRecipe,
        cave: Option<live_cave::LiveCave>,
        pressure: water::CavePressureInputs,
        patch: Option<&FloraPatchRecipe>,
    ) -> Result<Self, String> {
        let start = Instant::now();
        // The granite boulder takes a few seconds to cook: do it beside everything else.
        let granite = std::thread::spawn(ground::granite_boulder);
        let woodland = scans::Woodland::load()?;
        let cave_patches = cave.as_ref().map_or(&[][..], |cave| cave.patches());
        let live = cave.is_some();
        let mut cutouts = cave_patches.to_vec();
        cutouts.push(mud_trail::bounds());
        cutouts.extend(live.then(road::LiveDitch::patch_bounds));
        let mut solid = ground::build(&cutouts)?;
        ground::dress(&mut solid, &woodland.rocks, &woodland.ferns);
        let (forest, hero) = flora::build_with_patch(&woodland, recipe, cave_patches, true, patch)?;
        forest.validate()?;
        let road = road::build()?;
        road.validate()?;
        let obstacles = ground::river_obstacles()?;
        let ditch = live.then(road::LiveDitch::build).transpose()?;
        let mut creek = water::Creek::build(&obstacles)?;
        creek.set_cave_pressure(pressure);
        if let Some(ditch) = &ditch {
            creek.apply_initial_ditch(ditch)?;
        }
        if let Some(cave) = &cave {
            creek.apply_initial_cave(cave)?;
        }
        let (water, lips) = creek.render()?;
        let bank_film = creek.bank_film(&lips);
        let river_floes = seasonal_water::RiverFloes::from_creek(&creek);
        water.validate()?;
        let route = crate::road::route()?;
        if route.len() < 10 || route.iter().any(|p| !p.is_finite()) {
            return Err("walk route did not produce usable foot-level samples".into());
        }
        println!(
            "Rainline: terrain/rock={} forest={} hornbeam={} road={} river={} triangles, {} road stations, {:.2}s",
            solid.indices.len() / 3,
            forest.indices.len() / 3,
            hero.flora.indices.len() / 3,
            road.indices.len() / 3,
            water.indices.len() / 3,
            route.len(),
            start.elapsed().as_secs_f32()
        );
        solid.append(forest);
        solid.append(road);
        solid.append(
            granite
                .join()
                .map_err(|_| "the granite boulder did not cook")??,
        );
        let mud = mud_trail::build()?;
        mud.solid.validate()?;
        mud.water.validate()?;
        solid.append(mud.solid);
        let reach = if let (Some(ditch), Some(cave)) = (ditch, cave) {
            let [moving, fixed] = obstacles;
            solid.append(fixed);
            Some(live_reach::Reach::new(
                ground::RiverBoulder::new(moving)?,
                ditch,
                cave,
                creek,
            )?)
        } else {
            for rock in obstacles {
                solid.append(rock);
            }
            None
        };
        solid.validate()?;
        Ok(Self {
            solid,
            hero,
            water,
            mud: Some((mud.water, mud.receipt)),
            lips,
            bank_film,
            river_floes: Some(river_floes),
            scan_layers: woodland.layers,
            reach,
        })
    }
}

fn capture_hornbeam(output: &Path, recipe: &FloraRecipe) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let world = World::with_hornbeam(recipe)?;
    let mut device = graphics::Graphics::offscreen(&world, 1440, 900)?;
    let adapter = device.adapter();
    if adapter.backend != wgpu::Backend::Metal && cfg!(target_os = "macos") {
        return Err("Rainline hornbeam comparison did not use Metal".into());
    }
    let hero = &world.hero;
    let mut receipt = format!(
        "adapter={} backend={:?} seed={} root={:?} flora_height_m={:.3} control_height_m={:.3} flora_triangles={} control_triangles={} shoots={} blades={} welded_forks={}\n",
        adapter.name,
        adapter.backend,
        recipe.seed,
        hero.root,
        hero.flora_height,
        hero.control_height,
        hero.flora.indices.len() / 3,
        hero.control.indices.len() / 3,
        hero.shoot_count,
        hero.leaf_count,
        hero.welded_forks,
    );
    for (index, (name, camera)) in ["trunk", "crown"].into_iter().zip(hero.views()).enumerate() {
        let time = 3.2 + index as f32;
        let scan = device.capture_hero(camera, time, true)?;
        let procedural = device.capture_hero(camera, time, false)?;
        let changed = scan
            .pixels()
            .zip(procedural.pixels())
            .filter(|(a, b)| (0..3).any(|channel| a[channel].abs_diff(b[channel]) > 14))
            .count();
        if changed < 450 {
            return Err(format!("Hornbeam {name} camera did not show a distinct hero").into());
        }
        scan.save(output.join(format!("hornbeam-{name}-control.png")))?;
        procedural.save(output.join(format!("hornbeam-{name}-flora.png")))?;
        receipt.push_str(&format!(
            "{name}: {}x{} eye={:?} target={:?} fov={} time={time} changed_pixels={changed}\n",
            scan.width(),
            scan.height(),
            camera.eye,
            camera.target,
            camera.fov,
        ));
        if name == "crown" {
            let scan_cover = device.hero_foliage_pixels(camera, time, true)?;
            let flora_cover = device.hero_foliage_pixels(camera, time, false)?;
            if scan_cover == 0 || flora_cover == 0 {
                return Err(
                    "Rainline crown coverage requires foliage in both hero variants".into(),
                );
            }
            receipt.push_str(&format!(
                "isolated crown foliage pixels: flora={flora_cover} beech={scan_cover} ratio={:.3}\n",
                flora_cover as f64 / scan_cover as f64,
            ));
        }
    }
    let camera = hero.shoot_view;
    let time = 4.8;
    let shoot = device.capture_hero(camera, time, false)?;
    shoot.save(output.join("hornbeam-shoot-flora.png"))?;
    receipt.push_str(&format!(
        "shoot: {}x{} eye={:?} target={:?} fov={} time={time} selected_leaf_length_m={:.3}\n",
        shoot.width(),
        shoot.height(),
        camera.eye,
        camera.target,
        camera.fov,
        hero.shoot_leaf_length_m
    ));
    if *recipe == FloraRecipe::rainline_hero() {
        // Pin the original macro composition so bark and forks can be
        // compared on the same part of the tree after recipe changes.
        let reference = flora::REFERENCE_SHOOT;
        device
            .capture_hero(reference, time, false)?
            .save(output.join("hornbeam-reference-shoot-flora.png"))?;
        device
            .capture_hero(flora::PREVIOUS_SHOOT, time, false)?
            .save(output.join("hornbeam-previous-shoot-flora.png"))?;
    }
    std::fs::write(output.join("hornbeam-hero.flora.json"), recipe.to_json()?)?;
    std::fs::write(output.join("hornbeam-receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn capture_hornbeam_wind(output: &Path, recipe: &FloraRecipe) -> Result<(), Box<dyn Error>> {
    const RATE: u32 = 24;
    const FRAMES: u32 = 120;
    const START: f32 = 4.8;
    const WIDTH: u32 = 1152;
    const HEIGHT: u32 = 720;
    std::fs::create_dir_all(output)?;
    let world = World::with_hornbeam(recipe)?;
    let camera = if *recipe == FloraRecipe::rainline_hero() {
        flora::REFERENCE_SHOOT
    } else {
        world.hero.shoot_view
    };
    let mut device = graphics::Graphics::offscreen(&world, WIDTH, HEIGHT)?;
    let adapter = device.adapter();
    if adapter.backend != wgpu::Backend::Metal && cfg!(target_os = "macos") {
        return Err("Rainline hornbeam wind capture did not use Metal".into());
    }
    let mut reference = None::<image::RgbaImage>;
    let mut changed_pixels = 0;
    let mut sway = foreplay_flora::hornbeam::HornbeamWindSway::default();
    for frame in 0..FRAMES {
        let time = START + frame as f32 / RATE as f32;
        let image = device.capture_hero(camera, time, false)?;
        let motion = device.hornbeam_sway();
        sway.root = sway.root.max(motion.root);
        sway.thick = sway.thick.max(motion.thick);
        sway.twig = sway.twig.max(motion.twig);
        if let Some(first) = &reference {
            let delta = image
                .pixels()
                .zip(first.pixels())
                .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) >= 12))
                .count();
            changed_pixels = changed_pixels.max(delta);
        }
        image.save(output.join(format!("frame-{frame:04}.png")))?;
        if reference.is_none() {
            reference = Some(image);
        }
        if (frame + 1) % RATE == 0 {
            println!("Rainline hornbeam wind: {}/{FRAMES} frames", frame + 1);
        }
    }
    if changed_pixels < 200 {
        return Err("hornbeam wind capture showed insufficient motion".into());
    }
    let adapter = device.adapter();
    let receipt = format!(
        "adapter={} backend={:?} triangles={} shoots={} blades={} welded_forks={} joints={}\n{FRAMES} frames {RATE} fps {WIDTH}x{HEIGHT} eye={:?} target={:?} fov={} time_start={START} peak_changed_pixels={changed_pixels}\npeak_pivot_sway_mm: root={:.3} thick_radius_at_least_60mm={:.3} twig_radius_at_most_4mm={:.3}\n",
        adapter.name,
        adapter.backend,
        world.hero.flora.indices.len() / 3,
        world.hero.shoot_count,
        world.hero.leaf_count,
        world.hero.welded_forks,
        world.hero.wind_rig.joint_count(),
        camera.eye,
        camera.target,
        camera.fov,
        sway.root * 1_000.0,
        sway.thick * 1_000.0,
        sway.twig * 1_000.0,
    );
    std::fs::write(output.join("wind-receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn read_hornbeam_recipe(input: &Path) -> Result<FloraRecipe, Box<dyn Error>> {
    let source = std::fs::read_to_string(input)?;
    if !input
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("fscn"))
    {
        return Ok(FloraRecipe::from_json(&source)?);
    }
    let scene = IrScene::from_fscn_str(&source)?;
    let mut trees = scene
        .nodes
        .values()
        .filter(|node| node.class_name == FLORA_TREE_CLASS);
    let Some(tree) = trees.next() else {
        return Err("WorldForge scene has no FloraTree3D to compare".into());
    };
    if trees.next().is_some() {
        return Err("WorldForge comparison requires exactly one FloraTree3D".into());
    }
    FloraRecipe::from_node(tree)?.ok_or_else(|| "FloraTree3D has no saved Flora recipe".into())
}

fn road_detail(route: &[Vec3]) -> Result<View, String> {
    let anchor = Vec3::new(-15.0, 2.2, 31.0);
    let start = route
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            anchor
                .distance_squared(**a)
                .total_cmp(&anchor.distance_squared(**b))
        })
        .map(|(index, point)| (index, *point))
        .ok_or("empty road route")?;
    let target = route[(start.0 + 13).min(route.len() - 1)];
    Ok(View {
        eye: start.1 + Vec3::Y * 1.51,
        target: target + Vec3::Y * 0.65,
        fov: 48.,
    })
}

fn capture(output: &Path, world: &World) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let mut device = graphics::Graphics::offscreen(world, 1440, 900)?;
    let adapter = device.adapter();
    let mut receipt = format!("adapter={} backend={:?}\n", adapter.name, adapter.backend);
    let route = road::route()?;
    for (index, name) in [
        "causeway",
        "creek",
        "falls",
        "road-detail",
        "rock-wake",
        "plunge-pool",
    ]
    .into_iter()
    .enumerate()
    {
        let camera = match name {
            "road-detail" => road_detail(&route)?,
            "rock-wake" => View {
                eye: Vec3::new(river_x(-10.3) + 3.55, 4.6, -10.3),
                target: Vec3::new(river_x(-14.1) + 0.85, river_surface(-14.1), -14.1),
                fov: 46.0,
            },
            _ => view(index),
        };
        let image = device.capture(camera, 2.8 + index as f32)?;
        let mut low = 0usize;
        let mut high = 0usize;
        for p in image.pixels() {
            let luma = (54 * u32::from(p[0]) + 183 * u32::from(p[1]) + 19 * u32::from(p[2])) / 256;
            low += usize::from(luma < 25);
            high += usize::from(luma > 125);
        }
        let pixels = (image.width() * image.height()) as usize;
        if low == pixels || high == pixels || high == 0 {
            return Err(format!("{name} capture has no useful exposure range").into());
        }
        image.save(output.join(format!("{name}.png")))?;
        receipt.push_str(&format!(
            "{name} {}x{} low_luma_pixels={low} bright_luma_pixels={high}\n",
            image.width(),
            image.height()
        ));
    }
    ambient::write_preview(&output.join("ravine.wav"), &world.lips)?;
    std::fs::write(output.join("causeway-support.fscn"), road::fixture_fscn()?)?;
    std::fs::write(output.join("receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

/// The owl on its branch and in the air, the crows on the ground, at a carcass
/// and up, and the salmon, each picture once one of them does it.
fn capture_flock(output: &Path, only: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    use foreplay_eris::living::life::Species;
    std::fs::create_dir_all(output)?;
    let world = World::build()?;
    let mut wild = wildlife::Wildlife::new(&world)?;
    wild.arrive(&wildlife::Wildlife::grow()?);
    let mut graphics = graphics::Graphics::offscreen(&world, 1200, 750)?;
    graphics.set_wildlife(&wild.meshes, wild.bones(), wild.herd().count());
    let mut shoot = |wild: &wildlife::Wildlife, name: &str, eye: Vec3, at: Vec3| {
        graphics.pose_wildlife(&wild.poses());
        let view = View {
            eye,
            target: at,
            fov: 36.0,
        };
        println!("{name}: {at:.1}");
        let image = graphics.capture(view, 0.0)?;
        image.save(output.join(format!("{name}.png")))?;
        Ok::<_, Box<dyn Error>>(())
    };
    let beside = |yaw: f32, round: f32, up: f32| {
        Vec3::new((yaw + round).sin(), up, (yaw + round).cos()).normalize()
    };
    // Who, in the air, on a branch, how far off, from which side.
    let mut wanted = vec![
        (Species::Owl, false, true, 1.5, 0.5, "owl"),
        (Species::Owl, false, true, 5.0, 0.9, "owl-tree"),
        (Species::Owl, true, true, 2.6, 0.8, "owl-flies"),
        (Species::Owl, false, false, 1.6, 0.6, "owl-lands"),
        (Species::Crow, false, false, 1.1, 1.0, "crow"),
        (Species::Crow, false, false, 3.2, 0.7, "crows"),
        (Species::Crow, true, false, 1.9, 0.9, "crow-flies"),
        (Species::Crow, false, true, 1.3, 0.8, "crow-branch"),
        (Species::Eagle, true, false, 4.2, 0.8, "eagle-soars"),
        (Species::Eagle, false, true, 2.2, 0.6, "eagle-branch"),
        (Species::Vulture, true, false, 3.6, 0.9, "vulture-soars"),
        (Species::Vulture, false, true, 1.9, 0.7, "vulture-branch"),
        (Species::Vulture, false, false, 2.4, 0.8, "vulture-ground"),
    ];
    wanted.retain(|w| only.is_empty() || only.iter().any(|o| o.to_str().is_some_and(|o| w.5.starts_with(o))));
    for (name, k, far, up) in [
        ("salmon", 0, 1.8, 2.4),
        ("salmon-near", 1, 1.1, 2.0),
        ("salmon-run", 2, 3.6, 1.1),
    ] {
        if !only.is_empty() {
            break;
        }
        for _ in 0..200 {
            wild.frame(0.05, None);
        }
        let Some((at, yaw)) = wild.run.fish().nth(k) else {
            println!("no salmon");
            break;
        };
        // Not from behind a rock.
        let eyes = [1.7f32, 1.1, 2.3, -1.7, -1.1, -2.3].map(|a| at + beside(yaw, a, up) * far);
        let dark = |eye: &Vec3| wild.flock.hidden(*eye, at);
        let best = eyes.into_iter().min_by(|a, b| dark(a).total_cmp(&dark(b)));
        shoot(&wild, name, best.unwrap_or(eyes[0]), at)?;
    }
    for n in 0..90_000 {
        wild.frame(0.05, None);
        let found = wanted.iter().enumerate().find_map(|(k, w)| {
            let mut birds = wild.flock.birds();
            let b = birds.find(|b| (b.0, b.3, b.4) == (w.0, w.1, w.2))?;
            (w.1 || n % 60 == 0).then_some((k, b.1, b.2))
        });
        let Some((k, mut at, mut yaw)) = found else {
            continue;
        };
        let (who, up, ..) = wanted[k];
        if up {
            // Well on its way.
            for _ in 0..14 {
                wild.frame(0.05, None);
            }
            let now = wild.flock.birds().find(|b| b.0 == who && b.3);
            let Some(b) = now else { continue };
            (at, yaw) = (b.1, b.2);
        }
        let (_, _, _, far, round, name) = wanted.remove(k);
        let mid = at + Vec3::Y * if up { 0.0 } else { 0.18 };
        // From where it is seen best, close to the side that was asked for.
        let eyes = (-12..=12).flat_map(|a| {
            [0.22f32, 0.5, -0.1].map(|up| {
                let eye = mid + beside(yaw, round + a as f32 * 0.25, up) * far;
                let low = road::ground_height(eye.x, eye.z) + 0.15;
                let off = 0.12 * (a as f32).abs() + (low - eye.y).max(0.0) * 9.0;
                (wild.flock.hidden(eye, mid) + off, eye.with_y(eye.y.max(low)))
            })
        });
        let best = eyes.min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, eye)) = best else { continue };
        shoot(&wild, name, eye, mid)?;
        if wanted.is_empty() {
            break;
        }
    }
    for w in wanted {
        println!("never {}", w.5);
    }
    Ok(())
}

/// The place from where an animal at `at` is seen best, close to the side of its face.
fn seen_best(wild: &wildlife::Wildlife, at: Vec3, yaw: f32, far: f32) -> Vec3 {
    let sides = [1.1f32, 0.8, 1.4, -1.1, -0.8, -1.4, 0.5, -0.5, 1.9, -1.9];
    let eyes = sides.map(|a| {
        let side = Vec3::new((yaw + a).sin(), 0.0, (yaw + a).cos());
        let eye = at + side * far;
        let low = road::ground_height(eye.x, eye.z) + 0.28 * far;
        eye.with_y(low.max(at.y + (0.2 * far).min(0.4)))
    });
    let hides = |e: &Vec3| wild.hides(*e, at + Vec3::Y * 0.12 * far);
    let best = eyes.into_iter().min_by(|a, b| hides(a).total_cmp(&hides(b)));
    best.unwrap_or(eyes[0])
}

/// Everything that grows and stands round a place, triangle by triangle: a leaf before the
/// camera hides more than a tree behind it.
struct Stands(Vec<[Vec3; 3]>);

impl Stands {
    /// As `bodies` press the plants aside.
    fn round(world: &World, bodies: &[(Vec3, Vec3, f32)], at: Vec3, far: f32) -> Self {
        let mut all = Vec::new();
        for mesh in [&world.solid, &world.hero.flora] {
            for t in mesh.indices.chunks_exact(3) {
                let p = [t[0], t[1], t[2]].map(|i| Vec3::from(mesh.vertices[i as usize].position));
                if p[0].distance(at) > far {
                    continue;
                }
                let bends = foliage(mesh.vertices[t[0] as usize].surface);
                let p = if bends { p.map(|p| pressed(p, bodies)) } else { p };
                if p.iter().any(|p| p.y > road::ground_height(p.x, p.z) + 0.04) {
                    all.push(p);
                }
            }
        }
        Self(all)
    }

    /// Which part of what lies round `at`, as wide as `wide`, somebody at `eye` does not see.
    fn hide(&self, eye: Vec3, at: Vec3, wide: f32) -> f32 {
        let side = (at - eye).cross(Vec3::Y).normalize_or(Vec3::X);
        let up = side.cross(at - eye).normalize_or(Vec3::Y);
        const N: i32 = 5;
        let to = (-N..=N).flat_map(|x| (-N..=N).map(move |y| (x, y)));
        let to = to.map(|(x, y)| at + (side * x as f32 + up * (0.6 * y as f32)) * (wide / N as f32));
        // What stands at the place itself hides nothing.
        let hidden = to.filter(|&p| self.0.iter().any(|t| crosses(t, eye, (p - eye) * 0.88)));
        hidden.count() as f32 / ((2 * N + 1) * (2 * N + 1)) as f32
    }
}

/// As `foliage` in environment.wgsl.
fn foliage(surface: u32) -> bool {
    matches!(surface, 4 | 13 | 16 | 17 | 18 | 20 | 22 | 24 | 26 | 29 | 38 | 39)
}

/// Where a leaf at `p` is once it went round the `bodies`, as `pressed` in environment.wgsl.
fn pressed(p: Vec3, bodies: &[(Vec3, Vec3, f32)]) -> Vec3 {
    let smooth = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    bodies.iter().take(8).fold(p, |p, &(a, b, thick)| {
        let along = b - a;
        let on = a + along * ((p - a).dot(along) / along.length_squared().max(1e-6)).clamp(0.0, 1.0);
        let (off, over) = ((p - on).with_y(0.0), p.y - on.y);
        let far = off.length();
        if far >= 3.2 * thick {
            return p;
        }
        let above = 1.0 - smooth(4.0 * thick, 7.0 * thick, over);
        let much = 1.25 * (thick - far / 3.2) * above * smooth(-1.7 * thick, -1.1 * thick, over);
        let side = off.try_normalize().unwrap_or(along.cross(Vec3::Y).normalize_or(Vec3::X));
        p + side * much - Vec3::Y * (0.5 * much).min(0.6 * (over + thick).max(0.0))
    })
}

/// Whether the way from `from` along `way`, to its end, goes through a triangle.
fn crosses(t: &[Vec3; 3], from: Vec3, way: Vec3) -> bool {
    let (a, b, o) = (t[1] - t[0], t[2] - t[0], from - t[0]);
    let n = a.cross(b);
    let all = -way.dot(n);
    if all.abs() < 1e-12 {
        return false;
    }
    let far = o.dot(n) / all;
    let m = o.cross(way);
    let (u, v) = (-b.dot(m) / all, a.dot(m) / all);
    (0.0..=1.0).contains(&far) && u >= 0.0 && v >= 0.0 && u + v <= 1.0
}

/// As [`seen_best`], from all round and without a leaf before the camera.
fn film_best(wild: &wildlife::Wildlife, world: &World, at: Vec3, yaw: f32, far: f32) -> Vec3 {
    let at = at + Vec3::Y * 0.12 * far;
    let stands = Stands::round(world, &wild.bodies(at), at, 1.2 * far);
    let eyes = (0..24).map(|n| {
        let a = std::f32::consts::TAU * n as f32 / 24.0 - std::f32::consts::PI;
        let eye = at + Vec3::new((yaw + a).sin(), 0.0, (yaw + a).cos()) * far;
        let low = road::ground_height(eye.x, eye.z) + 0.28 * far;
        let eye = eye.with_y(low.max(at.y + (0.2 * far).min(0.4)));
        (eye, wild.hides(eye, at) + 1.5 * (a.abs() - 1.1).abs() + 12.0 * stands.hide(eye, at, 0.35 * far))
    });
    eyes.min_by(|a, b| a.1.total_cmp(&b.1)).map_or(at, |e| e.0)
}

/// The place from where the teeth of the one at `k`, which faces along `yaw`, are seen best.
fn seen_teeth(wild: &wildlife::Wildlife, world: &World, k: usize, yaw: f32, wanted: f32, far: f32) -> Vec3 {
    let at = wild.teeth(k, Vec3::Y * 1000.0).0;
    let stands = Stands::round(world, &wild.bodies(at), at, 1.3 * far);
    let mut best = (f32::MAX, at);
    for n in 0..24 {
        let a = std::f32::consts::TAU * n as f32 / 24.0 - std::f32::consts::PI;
        for up in [0.22, 0.38, 0.55, 0.9] {
            let side = Vec3::new((yaw + a).sin(), up, (yaw + a).cos()).normalize();
            let eye = at + side * far;
            let eye = eye.with_y(eye.y.max(road::ground_height(eye.x, eye.z) + 0.2));
            let cost = wild.teeth(k, eye).1 + 1.2 * (a.abs() - wanted).abs() + 0.5 * (up - 0.38f32).abs() + 40.0 * stands.hide(eye, at, 0.4 * far);
            if cost < best.0 {
                best = (cost, eye);
            }
        }
    }
    best.1
}

/// A cat's hunt as pictures for a film, 24 a second, in three shots: its rush, its
/// leap and the fall; how it holds on; how it eats.
fn film_hunt(
    world: &World,
    wild: &mut wildlife::Wildlife,
    graphics: &mut graphics::Graphics,
    [hunter, prey]: [foreplay_eris::living::life::Species; 2],
    far: f32,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    use foreplay_eris::living::stalk::Move;
    const STEP: f32 = 1.0 / 24.0;
    std::fs::create_dir_all(output)?;
    wild.sores.film = Some(hunter);
    if !wild.hunt(hunter, prey) {
        return Err("no such hunt".into());
    }
    // Which shot it is, how many pictures it has, where the camera stands and looks.
    let (mut shot, mut taken, mut count) = (0, 0, 0);
    let mut view: Option<View> = None;
    for _ in 0..24_000 {
        wild.frame(STEP, None);
        let caught = wild.catch(hunter);
        let now = match (caught, wild.stalker(hunter)) {
            (Some((_, _, true)), _) => 4,
            (Some(_), _) if wild.drags(hunter) => 3,
            // It kicks in bursts: not while it lies still between two of them.
            (Some((_, [_, down], _)), _) if down > 7.3 => 2,
            (Some((_, [_, down], _)), _) if down > 3.0 => 0,
            (Some(_), _) | (_, Some((_, Move::Rush, _))) => 1,
            _ => 0,
        };
        let ends = [0, 400, 100, 260, 220];
        if now > shot {
            (shot, taken, view) = (now, 0, None);
        }
        if now == 0 || now < shot || taken >= ends[shot] {
            if shot == 4 {
                break;
            }
            continue;
        }
        // It drags its prey a long way: from a second place half way.
        if shot == 3 && taken == 130 {
            view = None;
        }
        let who = caught.map(|c| c.0).or(wild.stalker(hunter).map(|s| s.0));
        let Some([k, i]) = who else { continue };
        let (h, d) = (wild.herd().nth(k), wild.herd().nth(i));
        let (Some(h), Some(d)) = (h, d) else { continue };
        // The bite and the meal from near, at the teeth.
        let near = matches!(shot, 2 | 4);
        let looks = if near { wild.teeth(k, h.0).0 } else { d.0.lerp(h.0, 0.4) + Vec3::Y * if shot == 3 { 0.04 } else { 0.12 } * far };
        let shown = view.get_or_insert_with(|| {
            // The rush from the cat's side of its prey, which hides the cat otherwise.
            let back = h.0 - d.0;
            // Its second half from the side its prey is on: else one sees only the cat's back.
            let right = Vec3::new(h.1.cos(), 0.0, -h.1.sin());
            let side = if taken < 130 { 1.0 } else { right.dot(-back).signum() };
            let yaw = [d.1, back.x.atan2(back.z), h.1 + 1.2, h.1 + 1.6 * side, h.1][shot];
            let far = far * [1.0, 0.85, 0.7, 0.55, 0.8][shot];
            let eye = if near {
                seen_teeth(wild, world, k, h.1, if shot == 2 { 0.9 } else { 1.25 }, 0.55 * far)
            } else {
                film_best(wild, world, d.0, yaw, far)
            };
            View { eye, target: looks, fov: 40.0 }
        });
        shown.target = shown.target.lerp(looks, if near { 0.03 } else { 0.12 });
        // The camera comes along when they get away from it.
        let away = shown.target - shown.eye;
        let much = away.with_y(0.0).length() - 1.1 * far;
        if much > 0.0 {
            shown.eye += away.with_y(0.0).normalize_or_zero() * much;
            let low = road::ground_height(shown.eye.x, shown.eye.z) + 0.25 * far;
            shown.eye.y += 0.1 * (low.max(shown.eye.y) - shown.eye.y);
        }
        // And steps back when a drag comes towards it.
        let little = 0.5 * far - away.with_y(0.0).length();
        if shot == 3 && little > 0.0 {
            shown.eye -= away.with_y(0.0).normalize_or_zero() * 0.1 * little;
            let low = road::ground_height(shown.eye.x, shown.eye.z) + 0.2 * far;
            shown.eye.y += 0.1 * (low.max(shown.eye.y) - shown.eye.y);
        }
        // The meal is come closer to, slowly, until the opening fills the picture.
        let t = if shot == 4 { ((taken as f32 - 40.0) / 110.0).clamp(0.0, 1.0) } else { 0.0 };
        let fov = shown.fov - 23.0 * t * t * (3.0 - 2.0 * t);
        let view = View { eye: shown.eye, target: shown.target, fov };
        // A film that was stopped goes on where it was.
        let name = output.join(format!("{count:04}.png"));
        if !name.exists() {
            graphics.pose_wildlife(&wild.poses());
            graphics.press_plants(&wild.bodies(view.eye));
            graphics.sore_wildlife(&mut wild.sores);
            graphics.capture(view, count as f32 * STEP)?.save(name)?;
        }
        (taken, count) = (taken + 1, count + 1);
    }
    println!("{}: {count} pictures", output.display());
    Ok(())
}

/// The animals at what they do, each picture once one of them does it. Then a deer
/// that runs from somebody, and what the hunters get. With names in `only`, just the
/// pictures whose names begin so.
fn capture_wildlife(output: &Path, only: &[std::ffi::OsString]) -> Result<(), Box<dyn Error>> {
    use foreplay_eris::living::life::Species;
    use foreplay_eris::living::stalk::Move;
    use wildlife::Doing;
    let wants = |name: &str| only.is_empty() || only.iter().any(|o| o.to_str().is_some_and(|o| name.starts_with(o)));
    std::fs::create_dir_all(output)?;
    let world = World::build()?;
    let mut wild = wildlife::Wildlife::new(&world)?;
    wild.arrive(&wildlife::Wildlife::grow()?);
    let size = std::env::var("RAINLINE_WILDLIFE_SIZE").unwrap_or_else(|_| "960x600".into());
    let (wide, high) = size.split_once('x').ok_or("a size is like 960x600")?;
    let mut graphics = graphics::Graphics::offscreen(&world, wide.parse()?, high.parse()?)?;
    graphics.set_wildlife(&wild.meshes, wild.bones(), wild.herd().count());
    // The condors, from the air beside one.
    for _ in 0..400 {
        wild.frame(0.05, None);
    }
    for (name, i, off) in [
        ("condor-front", 0, Vec3::new(1.6, 0.9, 3.6)),
        ("condor-below", 0, Vec3::new(2.4, -4.2, 1.5)),
        ("condor-beat", 1, Vec3::new(-3.4, 1.7, -2.6)),
    ] {
        if !wants(name) {
            continue;
        }
        let bird = wild.condors()[i].at;
        graphics.pose_wildlife(&wild.poses());
        let view = View {
            eye: bird + off,
            target: bird,
            fov: 40.0,
        };
        let image = graphics.capture(view, 0.0)?;
        image.save(output.join(format!("{name}.png")))?;
        for _ in 0..70 {
            wild.frame(0.05, None);
        }
    }
    // The hummingbirds, each time one drinks.
    for (name, i, far, round) in [
        ("hummingbird", 0, 0.30, 1.3),
        ("hummingbird-back", 1, 0.36, -2.2),
        ("hummingbird-flowers", 0, 1.5, 1.0),
        ("hummingbird-clump", 1, 3.6, 0.8),
    ] {
        if !wants(name) {
            continue;
        }
        let drinks = |wild: &wildlife::Wildlife| wild.blossoms.birds().nth(i).is_some_and(|b| b.2);
        // To the start of the next drink, and well into it.
        for wanted in [false, true] {
            for _ in 0..4000 {
                if drinks(&wild) == wanted {
                    break;
                }
                wild.frame(1.0 / 60.0, None);
            }
        }
        for _ in 0..52 {
            wild.frame(1.0 / 60.0, None);
        }
        let (at, yaw, _) = wild.blossoms.birds().nth(i).ok_or("no hummingbird")?;
        let side = Vec3::new((yaw + round).sin(), 0.20, (yaw + round).cos());
        graphics.pose_wildlife(&wild.poses());
        println!("{name} at {at:.1}, drinks: {}", drinks(&wild));
        let view = View {
            eye: at + side * far,
            target: at - Vec3::Y * (0.01 + 0.09 * far),
            fov: 36.0,
        };
        let image = graphics.capture(view, 0.0)?;
        image.save(output.join(format!("{name}.png")))?;
    }
    // And a monarch that sits, then one on its way.
    for (name, sits) in [("monarch", true), ("monarch-flies", false)] {
        if !wants(name) {
            continue;
        }
        for _ in 0..4000 {
            wild.frame(1.0 / 60.0, None);
            if wild.blossoms.monarchs().any(|m| m.2 == sits) {
                break;
            }
        }
        for _ in 0..30 {
            wild.frame(1.0 / 60.0, None);
        }
        let one = wild.blossoms.monarchs().find(|m| m.2 == sits);
        let Some((at, yaw, _)) = one else { continue };
        let side = Vec3::new((yaw + 0.9).sin(), 0.45, (yaw + 0.9).cos());
        graphics.pose_wildlife(&wild.poses());
        let view = View {
            eye: at + side * 0.42,
            target: at + Vec3::Y * 0.01,
            fov: 36.0,
        };
        let image = graphics.capture(view, 0.0)?;
        image.save(output.join(format!("{name}.png")))?;
    }
    for (hunter, prey, far, name) in [
        (Species::Puma, Species::Deer, 4.6, "film-puma-deer"),
        (Species::Puma, Species::Elk, 5.5, "film-puma-elk"),
        (Species::Lynx, Species::Rabbit, 2.8, "film-lynx-hare"),
        (Species::Bobcat, Species::Rabbit, 2.4, "film-bobcat-hare"),
    ] {
        // Only when asked for: hundreds of pictures.
        if !only.is_empty() && wants(name) {
            film_hunt(&world, &mut wild, &mut graphics, [hunter, prey], far, &output.join(name))?;
        }
    }
    let mut time = 0.0;
    // 0.5 goes twice as near to them.
    let near = std::env::var("RAINLINE_WILDLIFE_NEAR").map_or(Ok(1.0f32), |n| n.parse())?;
    let mut shoot = |wild: &wildlife::Wildlife, i: usize, far: f32, name: &str, time: f32| {
        let (at, yaw, doing, who) = wild.herd().nth(i).ok_or("no such animal")?;
        let far = far * near;
        let eye = seen_best(wild, at, yaw, far);
        graphics.pose_wildlife(&wild.poses());
        let target = at + Vec3::Y * 0.12 * far;
        println!("{name}: {who:?} {i} {doing:?} at {at:.1} after {time:.0} s");
        let image = graphics.capture(
            View {
                eye,
                target,
                fov: 40.0,
            },
            time,
        )?;
        image.save(output.join(format!("{name}.png")))?;
        Ok::<_, Box<dyn Error>>(())
    };
    let mut wanted = vec![
        (Species::Deer, Doing::Grazing, 4.6, "deer-graze"),
        (Species::Deer, Doing::Drinking, 4.6, "deer-drink"),
        (Species::Deer, Doing::Resting, 4.6, "deer-rest"),
        (Species::Bear, Doing::Going, 5.0, "bear-walk"),
        (Species::Bear, Doing::Grazing, 5.0, "bear-forage"),
        (Species::Bear, Doing::Drinking, 5.0, "bear-drink"),
        (Species::Wolf, Doing::Going, 4.0, "wolf-walk"),
        (Species::Wolf, Doing::Resting, 4.0, "wolf-rest"),
        (Species::Lynx, Doing::Going, 3.4, "lynx-walk"),
        (Species::Raccoon, Doing::Going, 1.9, "raccoon-walk"),
        (Species::Raccoon, Doing::Grazing, 1.9, "raccoon-forage"),
        (Species::Raccoon, Doing::Drinking, 1.9, "raccoon-drink"),
        (Species::Elk, Doing::Going, 4.6, "elk-walk"),
        (Species::Elk, Doing::Grazing, 4.6, "elk-graze"),
        (Species::Elk, Doing::Drinking, 4.6, "elk-drink"),
        (Species::Rabbit, Doing::Going, 0.85, "hare-hop"),
        (Species::Rabbit, Doing::Grazing, 0.85, "hare-graze"),
        (Species::Rabbit, Doing::Resting, 0.85, "hare-rest"),
        (Species::Squirrel, Doing::Going, 0.5, "squirrel-hop"),
        (Species::Squirrel, Doing::Grazing, 0.5, "squirrel-forage"),
        (Species::Coyote, Doing::Going, 2.0, "coyote-walk"),
        (Species::Coyote, Doing::Grazing, 2.0, "coyote-forage"),
        (Species::Fox, Doing::Going, 1.6, "fox-walk"),
        (Species::Fox, Doing::Standing, 1.6, "fox-listen"),
        (Species::Puma, Doing::Going, 2.9, "puma-walk"),
        (Species::Puma, Doing::Drinking, 2.9, "puma-drink"),
        (Species::Bobcat, Doing::Going, 1.9, "bobcat-walk"),
        (Species::Bobcat, Doing::Resting, 1.9, "bobcat-rest"),
    ];
    wanted.retain(|w| wants(w.3));
    while !wanted.is_empty() && time < 5400.0 {
        for _ in 0..40 {
            wild.frame(0.05, None);
        }
        time += 2.0;
        let next = wild.herd().enumerate().find_map(|(i, d)| {
            let k = wanted.iter().position(|w| (w.0, w.1) == (d.3, d.2))?;
            Some((i, k))
        });
        if let Some((i, k)) = next {
            // Long enough at it for the head, or the body, to be down.
            for _ in 0..80 {
                wild.frame(0.05, None);
            }
            time += 4.0;
            if wild.herd().nth(i).is_some_and(|d| d.2 == wanted[k].1) {
                let (_, _, far, name) = wanted.remove(k);
                shoot(&wild, i, far, name, time)?;
            }
        }
    }
    for w in &wanted {
        println!("never {}", w.3);
    }
    // Everybody who hunts gets something.
    for (hunter, prey, far, name) in [
        (Species::Puma, Species::Deer, 4.6, "hunt-puma-deer"),
        (Species::Puma, Species::Elk, 5.5, "hunt-puma-elk"),
        (Species::Bear, Species::Deer, 4.6, "hunt-bear-deer"),
        (Species::Coyote, Species::Rabbit, 2.5, "hunt-coyote-hare"),
        (Species::Fox, Species::Rabbit, 2.1, "hunt-fox-hare"),
        (Species::Bobcat, Species::Squirrel, 2.0, "hunt-bobcat-squirrel"),
        (Species::Bobcat, Species::Rabbit, 2.4, "hunt-bobcat-hare"),
        (Species::Lynx, Species::Rabbit, 2.8, "hunt-lynx-hare"),
        (Species::Eagle, Species::Rabbit, 4.0, "hunt-eagle-hare"),
    ] {
        if !wants(name) {
            continue;
        }
        let dead = |wild: &wildlife::Wildlife| {
            let mut herd = wild.herd();
            herd.position(|d| d.3 == prey && d.2 == Doing::Dead)
        };
        // Days on, until all that is left of the last one is gone.
        while dead(&wild).is_some() {
            wild.later(24.0);
            wild.frame(0.05, None);
        }
        if !wild.hunt(hunter, prey) {
            println!("never {name}");
            continue;
        }
        let mut shots = 0;
        // A bird comes from above the picture.
        let close = if hunter == Species::Eagle { [3.0, 1.6] } else { [7.0, 2.5] };
        // A cat takes its time: four minutes and more.
        let (mut crept, mut waited, mut leapt, mut whom) = (0, 0, 0, None);
        let mut held = 0;
        for n in 0..12_000 {
            wild.frame(0.05, None);
            time += 0.05;
            // Then how it holds on, brings it down and eats.
            if let Some(([k, i], [since, down], eats)) = wild.catch(hunter) {
                whom = None;
                let parts = [(since, 0.05), (since, 0.3), (since, 0.7), (down, 0.4), (down, 1.5), (down, 20.0)];
                if let Some((t, from)) = parts.get(held) {
                    if t >= from {
                        held += 1;
                        shoot(&wild, i, far, &format!("{name}-held-{held}"), time)?;
                    }
                }
                if eats {
                    // (It may still have some way to go, round to the belly.)
                    let mut meal = 0;
                    for _ in 0..600 {
                        wild.frame(0.05, None);
                        meal = if wild.catch(hunter).is_some_and(|c| c.2) { meal + 1 } else { 0 };
                        if meal == 60 {
                            break;
                        }
                    }
                    shoot(&wild, k, far, &format!("{name}-eats"), time)?;
                    break;
                }
                continue;
            }
            // What it does step by step, and its leap from take-off to landing.
            if let Some(([k, i], now, leap)) = wild.stalker(hunter) {
                whom = Some(i);
                let part = match (now, leap) {
                    (_, Some(t)) if t >= [0.15, 0.35, 0.55, 0.80, 9.0][leapt] => {
                        leapt += 1;
                        Some(format!("{name}-leap-{leapt}"))
                    }
                    (Move::Creep, _) => {
                        crept += 1;
                        (crept == 60).then(|| format!("{name}-creep"))
                    }
                    (Move::Wait, _) => {
                        waited += 1;
                        (waited == 25).then(|| format!("{name}-wait"))
                    }
                    _ => None,
                };
                if let Some(part) = part {
                    shoot(&wild, k, far, &part, time)?;
                }
            }
            // Others hunt too: the one that a cat was after counts.
            let fell = |i: &usize| wild.herd().nth(*i).is_some_and(|d| d.2 == Doing::Dead);
            if let Some(i) = whom.filter(fell).or_else(|| dead(&wild).filter(|_| whom.is_none())) {
                for _ in 0..120 {
                    wild.frame(0.05, None);
                }
                shoot(&wild, i, far, &format!("{name}-caught"), time)?;
                break;
            }
            let after = wild.herd().position(|d| d.3 == hunter && d.2 == Doing::Chasing);
            // The bird from beside its way down, and the four-legged from theirs.
            if whom.is_none()
                && let Some(near) = wild.chased(prey)
                && (near < close[0] && shots == 0 || near < close[1] && shots == 1)
            {
                shots += 1;
                let i = after.or_else(|| {
                    let mut herd = wild.herd();
                    herd.position(|d| d.3 == prey && d.2 == Doing::Fleeing)
                });
                if let Some(i) = i {
                    shoot(&wild, i, far, &format!("{name}-{shots}"), time)?;
                }
            }
            if n == 11_999 {
                println!("{name}: not caught");
            }
        }
    }
    if !wants("watch") {
        return Ok(());
    }
    // Somebody walks up to the deer.
    let at = wild.herd().next().ok_or("no deer")?.0;
    let from = at + Vec3::new(17.0, 1.6, 6.0);
    let mut k = 0;
    while wild.herd().next().is_some_and(|d| d.2 != Doing::Fleeing) && k < 400 {
        wild.frame(0.05, Some(from.lerp(at, k as f32 / 400.0)));
        k += 1;
        if k == 40 {
            shoot(&wild, 0, 5.5, "watch", time)?;
        }
    }
    for _ in 0..20 {
        wild.frame(0.05, None);
    }
    shoot(&wild, 0, 5.0, "run", time)?;
    // And the wolves are hungry.
    if wild.hunt(Species::Wolf, Species::Deer) {
        let of = |wild: &wildlife::Wildlife, what| wild.herd().position(|d| d.2 == what);
        for n in 0..900 {
            wild.frame(0.05, None);
            if n == 2
                && let Some(i) = of(&wild, Doing::Chasing)
            {
                shoot(&wild, i, 6.5, "chase", time)?;
            }
            if let Some(i) = of(&wild, Doing::Dead) {
                for _ in 0..160 {
                    wild.frame(0.05, None);
                }
                shoot(&wild, i, 5.0, "caught", time)?;
                break;
            }
        }
    }
    Ok(())
}

fn capture_bank_film(output: &Path) -> Result<(), Box<dyn Error>> {
    use water::bank_film::{BankFilm, CELL_M, ORIGIN_XZ, SIDE};

    let world = World::build()?;
    let film = &world.bank_film;
    let [x0, z0] = ORIGIN_XZ;
    let (index, [_, height]) = film
        .texels
        .iter()
        .copied()
        .enumerate()
        .max_by(|(_, a), (_, b)| a[0].total_cmp(&b[0]))
        .filter(|(_, texel)| texel[0] > 0.0)
        .ok_or("Rainline waterfall committed no bank film")?;
    let x = x0 + ((index as u32 % SIDE) as f32 + 0.5) * CELL_M;
    let z = z0 + ((index as u32 / SIDE) as f32 + 0.5) * CELL_M;
    let target = Vec3::new(x, height, z);
    let inward = -1.0_f32.copysign(x - river_x(z));
    let close = View {
        eye: target + Vec3::new(4.0 * inward, 2.45, 4.6),
        target,
        fov: 49.0,
    };
    let mut graphics = graphics::Graphics::offscreen(&world, 1152, 720)?;
    let adapter = graphics.adapter();
    let mut receipt = format!(
        "adapter={} backend={:?}\n{:?}\n",
        adapter.name, adapter.backend, film.receipt
    );
    let mut total_darkened = 0;
    std::fs::create_dir_all(output)?;
    let dry = BankFilm::dry();
    for (name, camera) in [("waterfall", view(5)), ("shore", close)] {
        graphics.publish_bank_film(&dry);
        let without = graphics.capture_opaque(camera, 3.25)?;
        graphics.publish_bank_film(film);
        let with = graphics.capture_opaque(camera, 3.25)?;
        graphics.publish_bank_film(&dry);
        if graphics.capture_opaque(camera, 3.25)? != without {
            return Err(
                "Rainline bank film changed opaque pixels after restoring the dry control".into(),
            );
        }
        let lightness = |p: &image::Rgba<u8>| {
            i32::from(p[0]) * 54 + i32::from(p[1]) * 183 + i32::from(p[2]) * 19
        };
        let darkened = without
            .pixels()
            .zip(with.pixels())
            .filter(|(a, b)| lightness(a) - lightness(b) >= 4 * 256)
            .count();
        total_darkened += darkened;
        receipt.push_str(&format!(
            "{name} darkened_pixels={darkened} dry_restore_equal=true\n"
        ));
        without.save(output.join(format!("{name}-terrain-dry.png")))?;
        with.save(output.join(format!("{name}-terrain-wet.png")))?;
        graphics.publish_bank_film(film);
        graphics
            .capture(camera, 3.25)?
            .save(output.join(format!("{name}-scene-wet.png")))?;
    }
    if total_darkened < 50 {
        return Err("Rainline bank film did not visibly change the shoreline".into());
    }
    std::fs::write(output.join("bank-film-receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn capture_mud_trail(output: &Path) -> Result<(), Box<dyn Error>> {
    let world = World::build()?;
    let (_, receipt) = world.mud.as_ref().ok_or("Rainline mud trail is missing")?;
    let mut graphics = graphics::Graphics::offscreen(&world, 1440, 900)?;
    std::fs::create_dir_all(output)?;
    let mut cameras = Vec::with_capacity(3);
    let camera_receipt = |name, camera: View, time| {
        serde_json::json!({
            "name": name,
            "eye_m": camera.eye.to_array(),
            "target_m": camera.target.to_array(),
            "fov_deg": camera.fov,
            "time_s": time,
        })
    };
    for (name, camera) in ["mud-trail", "mud-rut-detail"]
        .into_iter()
        .zip(mud_trail::views())
    {
        graphics
            .capture(camera, 3.2)?
            .save(output.join(format!("{name}.png")))?;
        cameras.push(camera_receipt(name, camera, 3.2));
    }
    let (drive_receipt, wet_pass) = mud_drive::replay()?;
    let car = mud_k10_model::Model::load()?;
    graphics.set_mud_vehicle(Some(&car));
    graphics.update_mud_pose(
        wet_pass.pose,
        wet_pass.wetness,
        wet_pass.tread_cake_m,
        wet_pass.contact_shadows,
        0.0,
    );
    graphics.set_mud_deposits(&wet_pass.deposits);
    graphics.set_mud_motion(&wet_pass.spray, wet_pass.wakes);
    graphics.set_mud_coating(&wet_pass.body_coat, wet_pass.mud_film);
    let camera = wet_pass.view;
    graphics
        .capture(camera, 5.3)?
        .save(output.join("mud-wheeling.png"))?;
    cameras.push(camera_receipt("mud-wheeling", camera, 5.3));
    let adapter = graphics.adapter();
    println!(
        "Rainline mud trail rendered on {} {:?}",
        adapter.name, adapter.backend
    );
    let receipt = serde_json::to_string_pretty(&serde_json::json!({
        "terrain": receipt,
        "drive": drive_receipt,
        "adapter": adapter.name,
        "backend": format!("{:?}", adapter.backend),
        "frames": cameras,
        "vehicle": car.receipt,
    }))?;
    std::fs::write(output.join("mud-receipt.json"), &receipt)?;
    println!("{receipt}");
    Ok(())
}

fn capture_road_review(output: &Path, paved: bool) -> Result<(), Box<dyn Error>> {
    if paved {
        road::select_paved_review();
    }
    std::fs::create_dir_all(output)?;
    let world = World::build()?;
    let mut device = graphics::Graphics::offscreen(&world, 1440, 900)?;
    let adapter = device.adapter();
    let mut receipt = format!("adapter={} backend={:?}\n", adapter.name, adapter.backend);
    for (name, camera) in [
        (
            "road-look",
            View {
                eye: Vec3::new(-14.9, 3.55, 31.3),
                target: Vec3::new(-3.4, 3.25, 20.5),
                fov: 51.0,
            },
        ),
        (
            // standing in the road, looking down along the wheel ruts
            "road-ruts",
            View {
                eye: Vec3::new(-19.2, 4.9, 37.9),
                target: Vec3::new(-15.4, 3.1, 32.2),
                fov: 54.0,
            },
        ),
        ("causeway", view(0)),
    ] {
        device
            .capture(camera, 2.8)?
            .save(output.join(format!("{name}.png")))?;
        receipt.push_str(&format!("{name} 1440x900\n"));
    }
    if paved {
        receipt.push_str(&road::paved_review_receipt()?);
    }
    std::fs::write(output.join("causeway-support.fscn"), road::fixture_fscn()?)?;
    std::fs::write(output.join("receipt.txt"), &receipt)?;
    print!("{receipt}");
    Ok(())
}

fn tour(output: &Path, world: &World) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(output)?;
    let mut device = graphics::Graphics::offscreen(world, 960, 600)?;
    let route = road::route()?;
    for frame in 0..192 {
        let (shot, start, duration) = match frame {
            0..48 => (0, 0, 48),
            48..96 => (1, 48, 48),
            96..136 => (2, 96, 40),
            _ => (5, 136, 56),
        };
        let phase = (frame - start) as f32 / (duration - 1) as f32;
        let mut camera = view(shot);
        match shot {
            0 => {
                let start = route
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        camera
                            .eye
                            .distance_squared(**a)
                            .total_cmp(&camera.eye.distance_squared(**b))
                    })
                    .map(|(index, _)| index)
                    .ok_or("empty causeway route")?;
                let step = phase * 10.0;
                let index = (start + step as usize).min(route.len() - 2);
                let foot = route[index].lerp(route[index + 1], step.fract());
                camera.eye = foot + Vec3::Y * (1.66 + (phase * 25.0).sin() * 0.025);
            }
            1 => {
                camera.eye += Vec3::new(-0.42, 0.05, -1.46) * phase;
            }
            5 => {
                camera.eye += Vec3::new(-0.24, -0.16, -1.35) * phase;
            }
            _ => {
                camera.eye += Vec3::new(-0.44, -0.42, -0.85) * phase;
            }
        }
        let shot = device.capture(camera, frame as f32 / 24.0)?;
        shot.save(output.join(format!("frame-{frame:04}.png")))?;
    }
    println!("Rainline tour: 192 frames at 24 fps (8.0 s)");
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => graphics::windowed(World::build()?, false, None)?,
        [flag] if flag == "--mute" => graphics::windowed(World::build()?, true, None)?,
        [flag, directory] if flag == "--player-save-dir" => {
            graphics::windowed_player(World::build()?, false, Some(Path::new(directory)), None)?;
        }
        [flag, phase, output, directory] if flag == "--contact-play-review" => {
            let phase = phase.to_str().ok_or("review phase must be UTF-8")?;
            let review = contact_play_review::Review::new(phase, Path::new(output))?;
            graphics::windowed_player(
                World::build()?,
                true,
                Some(Path::new(directory)),
                Some(review),
            )?;
        }
        [flag, phase, output, directory] if flag == "--foot-play-review" => {
            let phase = phase.to_str().ok_or("foot review phase must be UTF-8")?;
            let review = foot_play_review::Review::new(phase, Path::new(output))?;
            graphics::windowed_foot_review(World::build()?, Path::new(directory), review)?;
        }
                [flag, output, only @ ..] if flag == "--capture-flock" => capture_flock(Path::new(output), only)?,
        [flag, output, only @ ..] if flag == "--capture-wildlife" => {
            capture_wildlife(Path::new(output), only)?;
        }
        [flag] if flag == "--live-authoring" => {
            let address = foreplay_polyamour::RAINLINE_AUTHORING_DEFAULT_ADDR.parse()?;
            graphics::windowed(World::live()?, false, Some(address))?;
        }
        [flag, address] if flag == "--live-authoring" => {
            let address: SocketAddr = address
                .to_str()
                .ok_or("invalid authoring address")?
                .parse()?;
            graphics::windowed(World::live()?, false, Some(address))?;
        }
        [flag, project] if flag == "--live-project" => {
            let address = foreplay_polyamour::RAINLINE_AUTHORING_DEFAULT_ADDR.parse()?;
            graphics::windowed(
                World::live_project(Path::new(project))?,
                false,
                Some(address),
            )?;
        }
        [flag, project, address] if flag == "--live-project" => {
            let address = address
                .to_str()
                .ok_or("invalid authoring address")?
                .parse()?;
            graphics::windowed(
                World::live_project(Path::new(project))?,
                false,
                Some(address),
            )?;
        }
        [flag, fscn, project, portal, address @ ..]
            if flag == "--live-caves" && address.len() <= 1 =>
        {
            let [index, generation, passage, endpoint] = portal
                .to_str()
                .ok_or("cave portal ID must be UTF-8")?
                .split(':')
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| "cave portal ID must be NODE_INDEX:GENERATION:PASSAGE:start|end")?;
            let source = NodeId::new(index.parse()?, generation.parse()?)
                .ok_or("cave source generation must be nonzero")?;
            let endpoint = match endpoint {
                "start" => live_cave::CaveEndpoint::Start,
                "end" => live_cave::CaveEndpoint::End,
                _ => return Err("cave portal endpoint must be start or end".into()),
            };
            let address = address
                .first()
                .map(|address| address.to_str().ok_or("invalid authoring address"))
                .transpose()?
                .unwrap_or(foreplay_polyamour::RAINLINE_AUTHORING_DEFAULT_ADDR)
                .parse()?;
            let world = World::live_cave_scene(
                Path::new(project),
                Path::new(fscn),
                source,
                passage.parse()?,
                endpoint,
            )?;
            graphics::windowed(world, false, Some(address))?;
        }
        [flag, output] if flag == "--verify-live-edit" => {
            live_replay::run(World::live()?, Path::new(output))?;
        }
        [flag, output] if flag == "--capture-live-rock" => {
            live_replay::run_rock_motion(Path::new(output))?;
        }
        [flag, output] if flag == "--capture-live-bank" => {
            live_replay::run_bank_motion(Path::new(output))?;
        }
        [flag, output] if flag == "--capture-live-ditch" => {
            live_replay::run_ditch_motion(Path::new(output))?;
        }
        [flag, output] if flag == "--verify-live-ditch" => {
            live_replay::run_ditch(World::live()?, Path::new(output))?;
        }
        [flag, output] if flag == "--verify-live-cave" => {
            live_replay::run_cave(Path::new(output))?;
        }
        [flag, output] if flag == "--verify-live-cave-scene" => {
            live_replay::run_cave_scene(Path::new(output))?;
        }
        [flag, output] if flag == "--verify-live-cave-pressure" => {
            live_replay::run_cave_pressure(Path::new(output))?;
        }
        [flag, output] if flag == "--verify-live-project" => {
            live_replay::run_project(Path::new(output))?;
        }
        [flag] if flag == "--check" => {
            World::build()?;
        }
        [flag, output] if flag == "--capture" => capture(Path::new(output), &World::build()?)?,
        [flag, output] if flag == "--capture-bank-film" => capture_bank_film(Path::new(output))?,
        [flag, output] if flag == "--capture-seasons" => {
            graphics::capture_seasons(World::build()?, Path::new(output))?
        }
        [flag, output] if flag == "--capture-precipitation" => {
            graphics::capture_precipitation(World::build()?, Path::new(output))?
        }
        [flag, output] if flag == "--capture-rain-lens" => {
            graphics::capture_rain_lens(World::build()?, Path::new(output))?
        }
        [flag, output] if flag == "--capture-rain-wetting" => {
            graphics::capture_rain_wetting(World::build()?, Path::new(output))?
        }
        [flag, output] if flag == "--capture-rain-cinema" => {
            graphics::capture_rain_cinema(World::build()?, Path::new(output))?
        }
        [flag, output] if flag == "--capture-rain-lens-cinematic" => {
            graphics::capture_rain_lens_cinematic(World::build()?, Path::new(output))?
        }
        [flag, output] if flag == "--capture-snow-drive" || flag == "--verify-snow-drive" => {
            graphics::capture_snow_drive(Path::new(output), flag == "--capture-snow-drive")?;
        }
        [flag, output] if flag == "--capture-snow-ledge" || flag == "--verify-snow-ledge" => {
            graphics::capture_snow_ledge(Path::new(output), flag == "--capture-snow-ledge")?;
        }
        [flag, output] if flag == "--capture-ledge-loads" || flag == "--verify-ledge-loads" => {
            graphics::capture_ledge_loads(Path::new(output), flag == "--capture-ledge-loads")?;
        }
        [flag, output] if flag == "--capture-winter-shedding" => {
            graphics::capture_winter_shedding(Path::new(output))?;
        }
        [flag] if flag == "--play-deep-snow" => {
            graphics::windowed_deep_snow(World::build()?, None)?;
        }
        [flag, directory] if flag == "--play-deep-snow" => {
            graphics::windowed_deep_snow(World::build()?, Some(Path::new(directory)))?;
        }
        [flag, output] if flag == "--capture-shared-snow" || flag == "--verify-shared-snow" => {
            deep_snow::capture_shared(Path::new(output), flag == "--capture-shared-snow")?;
        }
        [flag, output] if flag == "--capture-deep-snow" => {
            deep_snow::capture(Path::new(output))?;
        }
        [flag, output] if flag == "--capture-snow-bow-wave" => {
            deep_snow::capture_bow_wave(Path::new(output))?;
        }
        [flag, output] if flag == "--capture-deep-boots" => {
            deep_snow::capture_boots(Path::new(output))?;
        }
        [flag, output] if flag == "--capture-snowman" => {
            snowman_play::capture(Path::new(output))?;
        }
        [flag, output] if flag == "--capture-road-look" => {
            capture_road_review(Path::new(output), false)?
        }
        [flag, output] if flag == "--capture-mud-trail" => capture_mud_trail(Path::new(output))?,
        [flag, output] if flag == "--verify-contact-trail" => {
            contact_trail::verify(Path::new(output))?
        }
        [flag, output] if flag == "--capture-contact-trail" => {
            contact_trail::capture(Path::new(output))?
        }
        [flag, output] if flag == "--capture-mud-splats" => {
            mud_cinema::capture_deep(Path::new(output), false)?
        }
        [flag, output] if flag == "--preview-mud-splats" => {
            mud_cinema::capture_deep(Path::new(output), true)?
        }
        [flag, output] if flag == "--capture-mud-cinema" => {
            mud_cinema::capture(Path::new(output), false)?
        }
        [flag, output] if flag == "--preview-mud-cinema" => {
            mud_cinema::capture(Path::new(output), true)?
        }
        [flag, output] if flag == "--capture-mud-comparison" => {
            mud_film::capture(Path::new(output), false)?
        }
        [flag, output] if flag == "--preview-mud-comparison" => {
            mud_film::capture(Path::new(output), true)?
        }
        [flag, output] if flag == "--capture-paved" => {
            capture_road_review(Path::new(output), true)?
        }
        [flag, output, family @ ..] if flag == "--capture-interchange" && family.len() <= 1 => {
            let family = family
                .first()
                .map(|value| value.to_str().ok_or("invalid interchange family"))
                .transpose()?
                .unwrap_or("both");
            interchange::capture(Path::new(output), family)?;
        }
        [flag, output, file @ ..] if flag == "--capture-flora-patch" && file.len() <= 1 => {
            flora_patch::capture(Path::new(output), file.first().map(Path::new))?;
        }
        [flag, file] if flag == "--flora-patch" => {
            let world = flora_patch::load(Path::new(file))?;
            graphics::windowed(world, false, None)?;
        }
        [flag, output] if flag == "--capture-hornbeam" => {
            capture_hornbeam(Path::new(output), &FloraRecipe::rainline_hero())?;
        }
        [flag, output, input] if flag == "--capture-hornbeam" => {
            capture_hornbeam(Path::new(output), &read_hornbeam_recipe(Path::new(input))?)?;
        }
        [flag, output] if flag == "--capture-hornbeam-wind" => {
            capture_hornbeam_wind(Path::new(output), &FloraRecipe::rainline_hero())?;
        }
        [flag, output, input] if flag == "--capture-hornbeam-wind" => {
            capture_hornbeam_wind(Path::new(output), &read_hornbeam_recipe(Path::new(input))?)?;
        }
        [flag, output] if flag == "--tour" => tour(Path::new(output), &World::build()?)?,
        _ => {
            return Err(
                "Usage: rainline [--mute | --player-save-dir SAVE_DIR | --contact-play-review record|reload EVIDENCE_DIR SAVE_DIR | --foot-play-review record|reload EVIDENCE_DIR SAVE_DIR | --live-authoring [LOOPBACK:PORT] | --live-project PATH [LOOPBACK:PORT] | --live-caves FSCN PROJECT NODE_INDEX:GENERATION:PASSAGE:start|end [LOOPBACK:PORT] | --verify-live-edit OUTPUT_DIR | --capture-live-rock OUTPUT_DIR | --capture-live-ditch OUTPUT_DIR | --capture-live-bank OUTPUT_DIR | --verify-live-ditch OUTPUT_DIR | --verify-live-cave OUTPUT_DIR | --verify-live-cave-scene OUTPUT_DIR | --verify-live-cave-pressure OUTPUT_DIR | --verify-live-project OUTPUT_DIR | --check | --capture OUTPUT_DIR | --capture-bank-film OUTPUT_DIR | --capture-seasons OUTPUT_DIR | --capture-precipitation OUTPUT_DIR | --capture-rain-lens OUTPUT_DIR | --capture-rain-lens-cinematic OUTPUT_DIR | --capture-rain-cinema OUTPUT_DIR | --capture-rain-wetting OUTPUT_DIR | --capture-snow-drive OUTPUT_DIR | --verify-snow-drive OUTPUT_DIR | --capture-snow-ledge OUTPUT_DIR | --verify-snow-ledge OUTPUT_DIR | --capture-ledge-loads OUTPUT_DIR | --verify-ledge-loads OUTPUT_DIR | --capture-winter-shedding OUTPUT_DIR | --play-deep-snow | --capture-shared-snow OUTPUT_DIR | --verify-shared-snow OUTPUT_DIR | --capture-deep-snow OUTPUT_DIR | --capture-snow-bow-wave OUTPUT_DIR | --capture-deep-boots OUTPUT_DIR | --capture-snowman OUTPUT_DIR | --capture-road-look OUTPUT_DIR | --capture-mud-trail OUTPUT_DIR | --verify-contact-trail OUTPUT_DIR | --capture-contact-trail OUTPUT_DIR | --capture-mud-comparison OUTPUT_DIR | --capture-mud-cinema OUTPUT_DIR | --capture-mud-splats OUTPUT_DIR | --preview-mud-cinema OUTPUT_DIR | --capture-paved OUTPUT_DIR | --capture-interchange OUTPUT_DIR [both|freeway|divided-highway] | --capture-flora-patch OUTPUT_DIR [FSCN] | --flora-patch FSCN | --capture-hornbeam OUTPUT_DIR [RECIPE_JSON_OR_FSCN] | --capture-hornbeam-wind FRAME_DIR [RECIPE_JSON_OR_FSCN] | --tour FRAME_DIR]".into(),
            );
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Rainline Ravine: {error}");
        std::process::exit(1);
    }
}
