// SPDX-License-Identifier: MPL-2.0
//! Render the native botanical mesh, two-sided material, and wind audit.

#[path = "botanical_gallery/gpu.rs"]
mod gpu;

use bevy_math::{Quat, Vec3};
use foreplay_flora::{
    RelightableFloraSplat48,
    flowers::{
        FlowerLod, FlowerOrgan, FlowerRecipe, FlowerSpecies, FlowerStage, FlowerWind, grow_flower,
    },
    grass::{GrassLod, GrassPatch, GrassPose, GrassSpecies},
    plant_lod::{PlantSurfaceVertex as Vertex, bake_plant_splats},
    understory::{UnderstoryLod, UnderstoryPlant, UnderstorySpecies, UnderstoryWind},
};
use gpu::{Gpu, View};
use std::{error::Error, fmt::Write as _, fs, path::Path};

const SEED: u64 = 23_718;
const PORTRAIT: (u32, u32) = (768, 678);
const WIND: Vec3 = Vec3::new(3.6, 0.25, 1.35);
const ISOLATED: View = View {
    target: Vec3::ZERO,
    radius: 1.0,
    direction: Vec3::new(0.91, 0.66, 1.25),
};

#[derive(Default)]
struct Scene {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl Scene {
    fn add(
        &mut self,
        vertices: impl IntoIterator<Item = Vertex>,
        indices: Vec<u32>,
        origin: Vec3,
        turn: f32,
        scale: f32,
    ) {
        let rotation = Quat::from_rotation_y(turn);
        let base = self.vertices.len() as u32;
        self.vertices.extend(vertices.into_iter().map(|mut v| {
            v.position = (rotation * Vec3::from(v.position) * scale + origin).to_array();
            v.normal = (rotation * Vec3::from(v.normal)).to_array();
            v
        }));
        self.indices.extend(indices.into_iter().map(|i| base + i));
    }

    fn flower(
        &mut self,
        recipe: FlowerRecipe,
        lod: FlowerLod,
        time: Option<f32>,
        origin: Vec3,
        turn: f32,
    ) {
        let plant = grow_flower(&recipe);
        let wind = time.map_or_else(FlowerWind::still, |time_s| FlowerWind {
            direction: Quat::from_rotation_y(-turn) * WIND.normalize(),
            speed_mps: WIND.length(),
            time_s: time_s - origin.dot(WIND.normalize()) * 0.38,
        });
        let mesh = plant.mesh(lod, wind);
        self.add(
            mesh.vertices.into_iter().map(|v| Vertex {
                position: v.position.to_array(),
                normal: v.normal.to_array(),
                color: v.color,
                transmission: v.transmission,
            }),
            mesh.indices,
            origin,
            turn,
            1.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn grass(
        &mut self,
        species: GrassSpecies,
        lod: GrassLod,
        time: Option<f32>,
        origin: Vec3,
        seed: u64,
        heads: f32,
        scale: f32,
    ) {
        let patch = GrassPatch::grow(species, seed);
        let mesh = patch.mesh_with_seed_heads(
            lod,
            GrassPose {
                origin_m: origin,
                time_s: time.unwrap_or(0.0),
                wind_mps: time.map_or(Vec3::ZERO, |_| WIND),
                ..Default::default()
            },
            heads,
        );
        // Preserve world-space wind sampling and scale each tuft around its root.
        self.add(
            mesh.vertices.into_iter().map(|v| Vertex {
                position: (Vec3::from(v.position) - origin).to_array(),
                normal: v.normal,
                color: v.color,
                transmission: v.translucency,
            }),
            mesh.indices,
            origin,
            0.0,
            scale,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn understory(
        &mut self,
        species: UnderstorySpecies,
        lod: UnderstoryLod,
        time: Option<f32>,
        origin: Vec3,
        turn: f32,
        seed: u64,
        scale: f32,
    ) {
        let wind = UnderstoryWind {
            origin_m: Quat::from_rotation_y(-turn) * origin,
            velocity_mps: time.map_or(Vec3::ZERO, |_| Quat::from_rotation_y(-turn) * WIND),
            time_s: time.unwrap_or(0.0),
        };
        let mesh = UnderstoryPlant::grow(species, seed).mesh(lod, wind);
        self.add(
            mesh.vertices.into_iter().map(|v| Vertex {
                position: v.position,
                normal: v.normal,
                color: v.color,
                transmission: v.transmission,
            }),
            mesh.indices,
            origin,
            turn,
            scale,
        );
    }

    fn fit(&self, direction: Vec3) -> View {
        let (lo, hi) = self.vertices.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), vertex| {
                let p = Vec3::from(vertex.position);
                (lo.min(p), hi.max(p))
            },
        );
        View {
            target: (lo + hi) * 0.5,
            radius: (hi - lo).max_element() * 0.47,
            direction,
        }
    }

    fn save(
        self,
        gpu: &Gpu,
        view: View,
        size: (u32, u32),
        path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        self.save_representation(gpu, view, size, path, &[])
    }

    fn save_representation(
        self,
        gpu: &Gpu,
        view: View,
        size: (u32, u32),
        path: &Path,
        splats: &[RelightableFloraSplat48],
    ) -> Result<(), Box<dyn Error>> {
        let Self {
            mut vertices,
            mut indices,
        } = self;
        let count = indices.len() as u32;
        let origin = vertices.len() as u32;
        let edge = view.radius * 120.0;
        vertices.extend(
            [
                [-edge, -0.003, -edge],
                [-edge, -0.003, edge],
                [edge, -0.003, edge],
                [edge, -0.003, -edge],
            ]
            .map(|position| Vertex {
                position,
                normal: Vec3::Y.to_array(),
                color: [0.0; 3],
                transmission: -1.0,
            }),
        );
        indices.extend([
            origin,
            origin + 1,
            origin + 2,
            origin,
            origin + 2,
            origin + 3,
        ]);
        gpu.capture(&vertices, &indices, count, splats, view, size.0, size.1)?
            .save(path)?;
        Ok(())
    }
}

fn specimens(
    gpu: &Gpu,
    dir: &Path,
    rows: &mut String,
    family: &str,
    names: (&str, &str, &str),
    id: u8,
    direction: Vec3,
    mut build: impl FnMut(usize) -> Scene,
) -> Result<(), Box<dyn Error>> {
    let near = build(0);
    let middle = build(1);
    let far = build(2);
    let view = near.fit(direction);
    let splats = bake_plant_splats(&middle.vertices, &middle.indices, view.radius * 0.27, id);
    if splats.is_empty() {
        return Err(format!("{} produced no Gaussian proxies", names.0).into());
    }
    let packed = bytemuck::cast_slice(&splats);
    fs::write(dir.join("splats").join(format!("{}.bin", names.0)), packed)?;
    writeln!(
        rows,
        "{family}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        names.0,
        names.1,
        names.2,
        near.indices.len() / 3,
        middle.indices.len() / 3,
        far.indices.len() / 3,
        splats.len(),
        packed.len()
    )?;
    println!(
        "{:>17} {:>6} / {:>6} / {:>6} tris, {:>4} splats",
        names.0,
        near.indices.len() / 3,
        middle.indices.len() / 3,
        far.indices.len() / 3,
        splats.len()
    );
    if matches!(names.0, "sword-fern" | "moth-orchid" | "kentucky-bluegrass") {
        let mut distant = view;
        distant.radius *= 2.65;
        far.save(
            gpu,
            distant,
            (544, 375),
            &dir.join("images")
                .join(format!("{}-mesh-distance.png", names.0)),
        )?;
        Scene::default().save_representation(
            gpu,
            distant,
            (544, 375),
            &dir.join("images")
                .join(format!("{}-gauss-distance.png", names.0)),
            &splats,
        )?;
    }
    near.save(
        gpu,
        view,
        PORTRAIT,
        &dir.join("images").join(format!("{}.png", names.0)),
    )
}

fn bloom_portrait(
    gpu: &Gpu,
    output: &Path,
    recipe: FlowerRecipe,
    direction: Vec3,
) -> Result<(), Box<dyn Error>> {
    let mesh = grow_flower(&recipe).mesh(FlowerLod::Close, FlowerWind::still());
    let (lo, hi) = mesh
        .vertices
        .iter()
        .filter(|v| {
            matches!(
                v.organ,
                FlowerOrgan::Petal | FlowerOrgan::Stamen | FlowerOrgan::Center
            )
        })
        .fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), v| (lo.min(v.position), hi.max(v.position)),
        );
    let focus = View {
        target: (lo + hi) * 0.5,
        radius: (hi - lo).max_element() * 0.46,
        direction,
    };
    let mut scene = Scene::default();
    scene.flower(recipe, FlowerLod::Close, None, Vec3::ZERO, 0.0);
    scene.save(gpu, focus, PORTRAIT, output)
}

fn meadow(time: Option<f32>) -> Scene {
    let mut scene = Scene::default();
    for (n, species, x, z, scale) in [
        (170, UnderstorySpecies::SwordFern, 0.86, -0.56, 1.01),
        (183, UnderstorySpecies::LadyFern, -0.69, -0.59, 1.00),
        (198, UnderstorySpecies::Maidenhair, -0.37, 0.19, 0.90),
        (218, UnderstorySpecies::WoodSorrel, 0.22, 0.58, 1.14),
        (231, UnderstorySpecies::HartsTongue, 0.49, -0.02, 0.91),
        (247, UnderstorySpecies::RibwortPlantain, 0.80, 0.31, 1.01),
        (571, UnderstorySpecies::WoodSorrel, -0.51, 0.53, 0.84),
    ] {
        scene.understory(
            species,
            UnderstoryLod::Medium,
            time,
            Vec3::new(x, 0.0, z),
            x * 4.3,
            n,
            scale,
        );
    }
    for (species, x, z, scale) in [
        (FlowerSpecies::CornPoppy, -0.48, -0.17, 0.92),
        (FlowerSpecies::CornPoppy, -0.69, -0.11, 0.70),
        (FlowerSpecies::OxeyeDaisy, 0.13, -0.34, 0.86),
        (FlowerSpecies::OxeyeDaisy, 0.28, -0.37, 0.74),
        (FlowerSpecies::WildGeranium, -0.04, 0.37, 0.86),
        (FlowerSpecies::WildGeranium, -0.19, 0.31, 0.75),
        (FlowerSpecies::EnglishBluebell, 0.46, 0.34, 0.74),
        (FlowerSpecies::EnglishBluebell, 0.36, 0.49, 0.69),
        (FlowerSpecies::SeaThrift, -0.47, 0.08, 0.83),
        (FlowerSpecies::Daffodil, 0.64, -0.18, 0.83),
    ] {
        let recipe = FlowerRecipe {
            scale,
            ..FlowerRecipe::new(species, (x * 300.0_f32).abs() as u64 + SEED)
        };
        scene.flower(
            recipe,
            FlowerLod::Mid,
            time,
            Vec3::new(x, 0.001, z),
            z * 1.5,
        );
    }
    let mut rng = foreplay_flora::rng::Rng::new(254);
    for i in 0..270 {
        let x = rng.range(-1.09, 1.09);
        let z = rng.range(-0.74, 0.74);
        if (x / 1.15_f32).powi(2) + (z / 0.76_f32).powi(2) > 1.0 {
            continue;
        }
        let species = if i % 9 == 0 {
            GrassSpecies::TuftedHairGrass
        } else {
            GrassSpecies::RedFescue
        };
        let height = rng.range(0.27, 0.64);
        let heads = if i % 13 == 0 { 0.92 } else { 0.0 };
        scene.grass(
            species,
            GrassLod::Middle,
            time,
            Vec3::new(x, 0.0, z),
            SEED + i,
            heads,
            height,
        );
    }
    for i in 0..26 {
        let x = rng.range(-0.94, 0.93);
        let z = rng.range(0.29, 0.71);
        let height = rng.range(0.57, 0.83);
        scene.grass(
            GrassSpecies::KentuckyBluegrass,
            GrassLod::Near,
            time,
            Vec3::new(x, 0.0, z),
            SEED + 800 + i,
            if i % 9 == 0 { 0.56 } else { 0.0 },
            height,
        );
    }
    scene
}

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args_os()
        .nth(1)
        .ok_or("pass a gallery output directory")?;
    let dir = Path::new(&output);
    for sub in ["images", "splats", "frames"] {
        fs::create_dir_all(dir.join(sub))?;
    }
    let gpu = Gpu::new()?;
    println!("Capture adapter: {}", gpu.adapter);
    fs::write(dir.join("adapter.txt"), &gpu.adapter)?;
    let mut rows = String::from(
        "family\tslug\tname\tspecies\tclose_tris\tmid_tris\tfar_tris\tsplats\tsplat_bytes\n",
    );
    for (id, species) in FlowerSpecies::ALL.into_iter().enumerate() {
        let direction = match species {
            FlowerSpecies::MothOrchid => Vec3::new(0.52, 0.46, 1.22),
            FlowerSpecies::DogRose
            | FlowerSpecies::ApothecaryRose
            | FlowerSpecies::CornPoppy
            | FlowerSpecies::OxeyeDaisy
            | FlowerSpecies::SeaThrift => Vec3::new(0.79, 1.15, 1.20),
            _ => ISOLATED.direction,
        };
        specimens(
            &gpu,
            dir,
            &mut rows,
            "Flowers",
            (species.slug(), species.name(), species.scientific_name()),
            id as u8,
            direction,
            |i| {
                let mut scene = Scene::default();
                scene.flower(
                    FlowerRecipe::new(species, SEED),
                    [FlowerLod::Close, FlowerLod::Mid, FlowerLod::Far][i],
                    None,
                    Vec3::ZERO,
                    0.0,
                );
                scene
            },
        )?;
        bloom_portrait(
            &gpu,
            &dir.join("images")
                .join(format!("{}-bloom.png", species.slug())),
            FlowerRecipe::new(species, SEED),
            direction,
        )?;
    }
    for (i, stage) in [
        FlowerStage::Bud,
        FlowerStage::Opening(0.52),
        FlowerStage::Open,
        FlowerStage::Spent,
    ]
    .into_iter()
    .enumerate()
    {
        let mut scene = Scene::default();
        scene.flower(
            FlowerRecipe {
                stage,
                ..FlowerRecipe::new(FlowerSpecies::ApothecaryRose, SEED)
            },
            FlowerLod::Close,
            None,
            Vec3::ZERO,
            0.0,
        );
        let mut view = scene.fit(Vec3::new(0.8, 1.10, 1.2));
        view.target.y *= 1.56;
        view.radius *= 0.70;
        scene.save(
            &gpu,
            view,
            (512, 478),
            &dir.join("images").join(format!("rose-stage-{i}.png")),
        )?;
    }
    for (id, species) in GrassSpecies::ALL.into_iter().enumerate() {
        let botanical = match species {
            GrassSpecies::RedFescue => "Festuca rubra",
            GrassSpecies::TuftedHairGrass => "Deschampsia cespitosa",
            GrassSpecies::AmericanBeachgrass => "Ammophila breviligulata",
            GrassSpecies::KentuckyBluegrass => "Poa pratensis",
        };
        specimens(
            &gpu,
            dir,
            &mut rows,
            "Grasses",
            (species.slug(), species.name(), botanical),
            id as u8 + 32,
            ISOLATED.direction,
            |i| {
                let lod = [GrassLod::Near, GrassLod::Middle, GrassLod::Far][i];
                let mut scene = Scene::default();
                let scale = if species == GrassSpecies::AmericanBeachgrass {
                    1.2
                } else {
                    1.0
                };
                for (k, x, z, heads) in [
                    (0, 0.0, 0.0, 0.98),
                    (1, -0.08, 0.06, 0.0),
                    (2, 0.10, 0.03, 0.0),
                    (3, 0.03, -0.08, 0.75),
                ] {
                    scene.grass(
                        species,
                        lod,
                        None,
                        Vec3::new(x, 0.0, z) * scale,
                        SEED + k,
                        heads,
                        1.0,
                    );
                }
                scene
            },
        )?;
    }
    for (id, species) in UnderstorySpecies::ALL.into_iter().enumerate() {
        specimens(
            &gpu,
            dir,
            &mut rows,
            "Understory",
            species.names(),
            id as u8 + 64,
            Vec3::new(0.91, 0.98, 1.14),
            |i| {
                let mut scene = Scene::default();
                scene.understory(
                    species,
                    [
                        UnderstoryLod::Close,
                        UnderstoryLod::Medium,
                        UnderstoryLod::Far,
                    ][i],
                    None,
                    Vec3::ZERO,
                    0.0,
                    SEED,
                    1.0,
                );
                scene
            },
        )?;
    }
    fs::write(dir.join("specimens.tsv"), rows)?;
    let patch = meadow(None);
    let view = View {
        target: Vec3::new(0.03, 0.22, 0.02),
        radius: 0.66,
        direction: Vec3::new(0.24, 0.53, 1.0),
    };
    println!("Mixed planting: {} triangles", patch.indices.len() / 3);
    fs::write(
        dir.join("meadow.txt"),
        format!("{}\n", patch.indices.len() / 3),
    )?;
    patch.save(
        &gpu,
        view,
        (1440, 900),
        &dir.join("images/woodland-study.png"),
    )?;
    for frame in 0..48 {
        meadow(Some(frame as f32 / 24.0)).save(
            &gpu,
            view,
            (864, 540),
            &dir.join("frames").join(format!("{frame:03}.png")),
        )?;
    }
    Ok(())
}
