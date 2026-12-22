// SPDX-License-Identifier: MPL-2.0
//! Capture Flora Wave A fixtures with the existing native botanical renderer.

#[path = "botanical_gallery/gpu.rs"]
mod gpu;

use bevy_math::Vec3;
use foreplay_flora::{
    flowers::{
        FlowerLod, FlowerOrgan, FlowerRecipe, FlowerSpecies, FlowerWaterSample, FlowerWind,
        grow_flower,
    },
    plant_lod::PlantSurfaceVertex as Vertex,
    wave_fruit::{WaveFruitLod, WaveFruitPatch, WaveFruitPose, WaveFruitSpecies},
    wave_ground::{WaveGroundLod, WaveGroundPatch, WaveGroundPose, WaveGroundSpecies},
    wave_woody::{WaveWoodyLod, WaveWoodyPose, WaveWoodySpecies, grow_woody},
};
use gpu::{Gpu, View};
use image::{Rgba, RgbaImage, imageops};
use std::{error::Error, fmt::Write as _, fs, path::Path};

const SEED: u64 = 23_718;
const SIZE: (u32, u32) = (960, 800);
const POND_HEIGHT: f32 = 0.315;

#[derive(Clone, Copy)]
enum Subject {
    Flower(FlowerSpecies),
    Ground(WaveGroundSpecies),
    Woody(WaveWoodySpecies),
    Fruit(WaveFruitSpecies),
}

#[derive(Clone, Copy)]
struct Label {
    id: &'static str,
    name: &'static str,
    scientific: &'static str,
    evidence: &'static str,
}

#[derive(Clone, Copy)]
enum Stage {
    Soil,
    Pond,
    Open,
}

struct Mesh {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    bloom: Vec<Vec3>,
}

impl Mesh {
    fn new(vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        Self {
            vertices,
            indices,
            bloom: Vec::new(),
        }
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        self.points().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        )
    }

    fn points(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.vertices.iter().map(|v| Vec3::from(v.position))
    }

    fn verify(&self) -> Result<(), Box<dyn Error>> {
        if self.vertices.is_empty()
            || self.indices.is_empty()
            || self.indices.len() % 3 != 0
            || !self
                .indices
                .iter()
                .all(|&i| (i as usize) < self.vertices.len())
            || !self
                .vertices
                .iter()
                .all(|v| Vec3::from(v.position).is_finite() && Vec3::from(v.normal).is_finite())
        {
            return Err("capture mesh is empty or malformed".into());
        }
        Ok(())
    }
}

impl Subject {
    fn label(self) -> Label {
        match self {
            Self::Flower(species) => {
                let (id, evidence) = match species {
                    FlowerSpecies::YellowLadysSlipper => (
                        "F06",
                        "An elevated view reveals the open rim and inner wall of the gold slipper beneath the twisted petals.",
                    ),
                    FlowerSpecies::CommonSunflower => (
                        "F21",
                        "Marginal rays surround a spiral disc with individual florets and a green backing.",
                    ),
                    FlowerSpecies::FragrantWaterLily => (
                        "F26",
                        "A layered bloom and notched pads share a sampled pond height. The studio pond plane illustrates the water datum.",
                    ),
                    _ => unreachable!("the gallery registers the three Wave A flowers"),
                };
                Label {
                    id,
                    name: species.name(),
                    scientific: species.scientific_name(),
                    evidence,
                }
            }
            Self::Ground(species) => {
                let (id, scientific, evidence) = match species {
                    WaveGroundSpecies::BlueGrama => (
                        "G04",
                        "Bouteloua gracilis",
                        "The camera isolates the one-sided combs above the fine tuft and its tapered blades.",
                    ),
                    WaveGroundSpecies::ResurrectionFern => (
                        "G15",
                        "Pleopeltis polypodioides",
                        "Hydrated fronds radiate from the fixed crown with repeated, individually shaped pinnae.",
                    ),
                    WaveGroundSpecies::Eelgrass => (
                        "G31",
                        "Zostera marina",
                        "A low studio view shows the rooted ribbons leaning into a 0.52 m/s current.",
                    ),
                };
                Label {
                    id,
                    name: species.name(),
                    scientific,
                    evidence,
                }
            }
            Self::Woody(species) => {
                let (id, name, scientific, evidence) = match species {
                    WaveWoodySpecies::CoastRedwood => (
                        "T01",
                        "Coast redwood",
                        "Sequoia sempervirens",
                        "The whole profile records trunk taper and alternating branch tiers. The detail view shows branching sprays.",
                    ),
                    WaveWoodySpecies::RedMangrove => (
                        "T30",
                        "Red mangrove",
                        "Rhizophora mangle",
                        "A low camera exposes the prop roots and their contact with the substrate.",
                    ),
                    WaveWoodySpecies::MosoBamboo => (
                        "B01",
                        "Moso bamboo",
                        "Phyllostachys edulis",
                        "A single procedural tile carries an uneven grove of segmented culms and lateral foliage.",
                    ),
                };
                Label {
                    id,
                    name,
                    scientific,
                    evidence,
                }
            }
            Self::Fruit(species) => {
                let (id, evidence) = match species {
                    WaveFruitSpecies::Apple => (
                        "R01",
                        "An oblique view shows the attachment stem, dimpled shoulder, and shaded skin.",
                    ),
                    WaveFruitSpecies::Raspberry => (
                        "R29",
                        "A macro view shows the aggregate drupelets, calyx and attached stem.",
                    ),
                    WaveFruitSpecies::Jackfruit => (
                        "R35",
                        "The complete fruit and a low close-up show the thick peduncle and raised surface units.",
                    ),
                };
                Label {
                    id,
                    name: species.name(),
                    scientific: species.scientific_name(),
                    evidence,
                }
            }
        }
    }

    fn slug(self) -> &'static str {
        match self {
            Self::Flower(s) => s.slug(),
            Self::Ground(s) => s.slug(),
            Self::Woody(s) => s.slug(),
            Self::Fruit(s) => s.slug(),
        }
    }

    fn stage(self) -> Stage {
        match self {
            Self::Fruit(_) => Stage::Open,
            Self::Flower(FlowerSpecies::FragrantWaterLily) => Stage::Pond,
            _ => Stage::Soil,
        }
    }

    fn mesh(self, tier: usize) -> Mesh {
        match self {
            Self::Flower(s) => {
                let plant = grow_flower(&FlowerRecipe::new(s, SEED));
                let lod = [FlowerLod::Close, FlowerLod::Mid, FlowerLod::Far][tier];
                let mesh = plant.mesh_with_water(
                    lod,
                    FlowerWind::still(),
                    FlowerWaterSample::flat(POND_HEIGHT),
                );
                let mut bloom = Vec::new();
                let vertices = mesh
                    .vertices
                    .into_iter()
                    .map(|v| {
                        if matches!(
                            v.organ,
                            FlowerOrgan::Petal | FlowerOrgan::Sepal | FlowerOrgan::Center
                        ) {
                            bloom.push(v.position);
                        }
                        Vertex {
                            position: v.position.to_array(),
                            normal: v.normal.to_array(),
                            color: v.color,
                            transmission: v.transmission,
                        }
                    })
                    .collect();
                Mesh {
                    vertices,
                    indices: mesh.indices,
                    bloom,
                }
            }
            Self::Ground(s) => {
                let flow = if s == WaveGroundSpecies::Eelgrass {
                    Vec3::new(0.49, 0.0, 0.174)
                } else {
                    Vec3::ZERO
                };
                let pose = WaveGroundPose {
                    flow_mps: flow,
                    time_s: 1.7,
                    ..Default::default()
                };
                let mesh = WaveGroundPatch::grow(s, SEED).mesh(
                    [
                        WaveGroundLod::Near,
                        WaveGroundLod::Middle,
                        WaveGroundLod::Far,
                    ][tier],
                    pose,
                );
                Mesh::new(mesh.vertices, mesh.indices)
            }
            Self::Woody(s) => {
                let mesh = grow_woody(
                    s,
                    SEED,
                    [WaveWoodyLod::Near, WaveWoodyLod::Middle, WaveWoodyLod::Far][tier],
                    WaveWoodyPose::default(),
                );
                Mesh::new(mesh.vertices, mesh.indices)
            }
            Self::Fruit(s) => {
                let mesh = WaveFruitPatch::grow(s, SEED).mesh(
                    [WaveFruitLod::Near, WaveFruitLod::Middle, WaveFruitLod::Far][tier],
                    WaveFruitPose::default(),
                );
                Mesh::new(mesh.vertices, mesh.indices)
            }
        }
    }

    fn view(self, mesh: &Mesh) -> View {
        let full = |direction| fit(mesh.points(), direction);
        match self {
            Self::Flower(FlowerSpecies::YellowLadysSlipper | FlowerSpecies::CommonSunflower) => {
                let center = mesh.bloom.iter().copied().sum::<Vec3>() / mesh.bloom.len() as f32;
                let forward = center.with_y(0.0).normalize_or(Vec3::Z);
                let side = Vec3::Y.cross(forward);
                let elevation = if matches!(self, Self::Flower(FlowerSpecies::YellowLadysSlipper)) {
                    0.64
                } else {
                    0.28
                };
                fit(
                    mesh.bloom.iter().copied(),
                    forward + Vec3::Y * elevation - side * 0.19,
                )
            }
            Self::Flower(_) => fit(
                mesh.points().filter(|p| p.y >= POND_HEIGHT - 0.005),
                Vec3::new(0.55, 1.65, 0.85),
            ),
            Self::Ground(WaveGroundSpecies::BlueGrama) => full(Vec3::new(0.15, 0.24, 1.0)),
            Self::Ground(WaveGroundSpecies::ResurrectionFern) => full(Vec3::new(0.49, 1.35, 0.85)),
            Self::Ground(WaveGroundSpecies::Eelgrass) => full(Vec3::new(0.72, 0.52, 1.0)),
            Self::Woody(WaveWoodySpecies::CoastRedwood) => full(Vec3::new(0.52, 0.095, 1.0)),
            Self::Woody(WaveWoodySpecies::RedMangrove) => full(Vec3::new(0.85, 0.17, 1.0)),
            Self::Woody(WaveWoodySpecies::MosoBamboo) => full(Vec3::new(0.89, 0.28, 1.0)),
            Self::Fruit(WaveFruitSpecies::Apple) => full(Vec3::new(0.49, 0.62, 1.0)),
            Self::Fruit(WaveFruitSpecies::Raspberry) => full(Vec3::new(0.46, 0.35, 1.0)),
            Self::Fruit(WaveFruitSpecies::Jackfruit) => full(Vec3::new(0.53, -0.10, 1.0)),
        }
    }

    fn detail(self, mesh: &Mesh) -> Option<(&'static str, View)> {
        let (_, hi) = mesh.bounds();
        match self {
            Self::Woody(WaveWoodySpecies::CoastRedwood) => Some((
                "Branch tiers and sprays",
                fit(
                    mesh.points()
                        .filter(|p| p.y > hi.y * 0.34 && p.y < hi.y * 0.56),
                    Vec3::new(0.54, 0.14, 1.0),
                ),
            )),
            Self::Woody(WaveWoodySpecies::RedMangrove) => Some((
                "Prop-root attachments",
                fit(
                    mesh.points().filter(|p| p.y < hi.y * 0.45),
                    Vec3::new(0.76, 0.29, 1.0),
                ),
            )),
            Self::Fruit(WaveFruitSpecies::Jackfruit) => Some((
                "Peduncle and surface close-up",
                fit(
                    mesh.points().filter(|p| p.y > hi.y - 0.24),
                    Vec3::new(0.56, -0.25, 1.0),
                ),
            )),
            _ => None,
        }
    }
}

fn fit(points: impl Iterator<Item = Vec3>, direction: Vec3) -> View {
    let back = direction.normalize();
    let right = Vec3::Y.cross(back).normalize();
    let up = back.cross(right);
    let (lo, hi) = points.fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), p| {
            let local = Vec3::new(p.dot(right), p.dot(up), p.dot(back));
            (lo.min(local), hi.max(local))
        },
    );
    let center = (lo + hi) * 0.5;
    let span = hi - lo;
    let aspect = SIZE.0 as f32 / SIZE.1 as f32;
    View {
        target: right * center.x + up * center.y + back * center.z,
        radius: (0.49 * span.y.max(span.x / aspect) + 0.11 * span.z).max(0.004),
        direction,
    }
}

fn capture(
    mesh: &mut Mesh,
    gpu: &Gpu,
    view: View,
    stage: Stage,
) -> Result<RgbaImage, Box<dyn Error>> {
    let plant_indices = mesh.indices.len() as u32;
    let base = mesh.vertices.len();
    if let Stage::Soil | Stage::Pond = stage {
        let edge = 80.0 * view.radius;
        let (height, color, transmission) = match stage {
            Stage::Soil => (-0.003, [0.0; 3], -1.0),
            Stage::Pond => (POND_HEIGHT, [0.021, 0.071, 0.064], 0.0),
            Stage::Open => unreachable!(),
        };
        mesh.vertices.extend(
            [
                [-edge, height, -edge],
                [-edge, height, edge],
                [edge, height, edge],
                [edge, height, -edge],
            ]
            .map(|p| Vertex {
                position: p,
                normal: Vec3::Y.to_array(),
                color,
                transmission,
            }),
        );
        let i = base as u32;
        mesh.indices.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
    }
    let image = gpu.capture(
        &mesh.vertices,
        &mesh.indices,
        plant_indices,
        &[],
        view,
        SIZE.0,
        SIZE.1,
    )?;
    mesh.vertices.truncate(base);
    mesh.indices.truncate(plant_indices as usize);
    Ok(image)
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for slice in bytes.chunks(3) {
        let a = usize::from(slice[0]);
        let b = usize::from(*slice.get(1).unwrap_or(&0));
        let c = usize::from(*slice.get(2).unwrap_or(&0));
        output.push(ALPHABET[a >> 2] as char);
        output.push(ALPHABET[(a & 3) << 4 | b >> 4] as char);
        output.push(if slice.len() > 1 {
            ALPHABET[(b & 15) << 2 | c >> 6] as char
        } else {
            '='
        });
        output.push(if slice.len() > 2 {
            ALPHABET[c & 63] as char
        } else {
            '='
        });
    }
    output
}

fn figure(html: &mut String, file: &Path, alt: &str) -> Result<(), Box<dyn Error>> {
    let data = base64(&fs::read(file)?);
    write!(
        html,
        "<figure><img width=\"960\" height=\"800\" loading=\"lazy\" alt=\"{alt}\" src=\"data:image/png;base64,{data}\"><figcaption>{alt}</figcaption></figure>"
    )?;
    Ok(())
}

const HTML: &str = r##"<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flora Wave A specimens</title><style>
:root{color-scheme:dark;background:#131913;color:#e4eadf;font:16px/1.52 system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0}.wrap{max-width:1400px;margin:auto;padding:clamp(1rem,4vw,3.8rem)}
h1,h2,h3{line-height:1.14}h1{font-size:clamp(2.5rem,6vw,5rem);margin:.2em 0}
h2{font-size:1.9rem;margin:1.4em 0 .45em}h3{margin:0;font-size:1.35rem}p{margin:.55rem 0}
.intro{max-width:65ch;color:#b9c5b4}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:1rem}
article{padding:1rem;border:1px solid #364434;background:#1c251b;border-radius:.7rem}
figure{margin:.85rem 0 .5rem}img{display:block;aspect-ratio:6/5;width:100%;height:auto;border-radius:.4rem}
figcaption,.meta{color:#b7c3b1;font-size:.88rem}.metrics{font: .88rem/1.6 ui-monospace,monospace;margin:.55rem 0}
small{color:#a4b4a0}
</style><body><main class="wrap"><h1>Flora Wave A specimens</h1>
<p class="intro">Twelve procedural fixtures rendered with Flora’s native botanical renderer. These studio views expose anatomy and geometry tiers using a fixed seed and authored proportions. The flower pond view uses a flat studio surface to show freeboard.</p>
"##;

fn main() -> Result<(), Box<dyn Error>> {
    let output = std::env::args_os()
        .nth(1)
        .ok_or("pass a gallery output directory")?;
    let dir = Path::new(&output);
    let image_dir = dir.join("images");
    fs::create_dir_all(&image_dir)?;
    let gpu = Gpu::new()?;
    println!("Capture adapter: {}", gpu.adapter);
    fs::write(dir.join("adapter.txt"), &gpu.adapter)?;
    let adapter = gpu
        .adapter
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    let mut html = String::from(HTML);
    writeln!(
        html,
        "<p class=\"meta\">{adapter} · Seed {SEED} · 960 × 800 per capture</p>"
    )?;
    let mut receipt = String::from(
        "id\tfamily\tslug\tnear_triangles\tmiddle_triangles\tfar_triangles\twidth_m\theight_m\tdepth_m\n",
    );
    let mut previews = RgbaImage::from_pixel(3 * 360, 4 * 300, Rgba([25, 32, 24, 255]));
    let families = [
        ("Flowers", FlowerSpecies::WAVE_A.map(Subject::Flower)),
        ("Ground cover", WaveGroundSpecies::ALL.map(Subject::Ground)),
        (
            "Trees and bamboo",
            WaveWoodySpecies::ALL.map(Subject::Woody),
        ),
        ("Fruit", WaveFruitSpecies::ALL.map(Subject::Fruit)),
    ];
    for (family_index, (family, specimens)) in families.into_iter().enumerate() {
        writeln!(html, "<section><h2>{family}</h2><div class=\"grid\">")?;
        for (specimen_index, subject) in specimens.into_iter().enumerate() {
            let label = subject.label();
            let slug = subject.slug();
            let mut near = subject.mesh(0);
            let middle = subject.mesh(1);
            let far = subject.mesh(2);
            [&near, &middle, &far]
                .into_iter()
                .try_for_each(|mesh| mesh.verify())?;
            let [n, m, f] = [&near, &middle, &far].map(|mesh| mesh.indices.len() / 3);
            let (lo, hi) = near.bounds();
            let [x, y, z] = (hi - lo).to_array();
            let view = subject.view(&near);
            let file = image_dir.join(format!("{slug}.png"));
            let image = capture(&mut near, &gpu, view, subject.stage())?;
            image.save(&file)?;
            imageops::replace(
                &mut previews,
                &imageops::thumbnail(&image, 360, 300),
                specimen_index as i64 * 360,
                family_index as i64 * 300,
            );

            writeln!(
                html,
                "<article><small>{}</small><h3>{}</h3><p><i>{}</i></p>",
                label.id, label.name, label.scientific
            )?;
            figure(&mut html, &file, label.evidence)?;
            if let Some((name, camera)) = subject.detail(&near) {
                let file = image_dir.join(format!("{slug}-detail.png"));
                capture(&mut near, &gpu, camera, subject.stage())?.save(&file)?;
                figure(&mut html, &file, name)?;
            }
            writeln!(
                html,
                "<p class=\"metrics\">Triangles, near / middle / far<br>{n} / {m} / {f}<br>Mesh extent {x:.3} × {y:.3} × {z:.3} m</p></article>"
            )?;
            writeln!(
                receipt,
                "{}\t{family}\t{slug}\t{n}\t{m}\t{f}\t{x:.3}\t{y:.3}\t{z:.3}",
                label.id
            )?;
            println!("{} {slug}: {n} / {m} / {f} triangles", label.id);
        }
        writeln!(html, "</div></section>")?;
    }
    html.push_str("</main></body></html>\n");
    fs::write(dir.join("index.html"), html)?;
    fs::write(dir.join("measurements.tsv"), receipt)?;
    previews.save(dir.join("contact-sheet.png"))?;
    Ok(())
}
