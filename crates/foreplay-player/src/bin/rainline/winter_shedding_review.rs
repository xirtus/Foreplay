// SPDX-License-Identifier: MPL-2.0
//! Authored winter gusts, snow-cap silhouettes and camera-locked review frames.

use super::{ContactPlay, Graphics, Season, View, World, road};
use crate::rainline::{Mesh, Vertex, snow_caps::CapAnchor, snow_ledge_mesh};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::VehicleInput;
use serde_json::{Value, json};
use std::{error::Error, fs, path::Path};

type Review<T> = Result<T, Box<dyn Error>>;
const SIZE: [u32; 2] = [960, 600];
const FPS: usize = 24;
const START_S: f32 = 5.25;
const ROAD_CLEARANCE_M: f32 = 4.0;

fn camera(anchor: CapAnchor, y_ground: f32) -> View {
    let p = anchor.center;
    let distance =
        if anchor.branch { 2.35 } else { 1.85 } + (anchor.mass_kg as f32 * 0.24).min(1.7);
    let span = if anchor.branch {
        (p.y - y_ground).clamp(0.5, 4.0)
    } else {
        0.25
    };
    View {
        eye: p + Vec3::new(-0.74 * distance, 0.5 + 0.28 * span, 0.79 * distance),
        target: p - Vec3::Y * (0.31 * span),
        fov: if anchor.branch { 53.0 } else { 48.0 },
    }
}

fn save_view(graphics: &mut Graphics, path: &Path, view: View, t: f32) -> Review<()> {
    graphics.capture(view, t)?.save(path)?;
    Ok(())
}

fn choose_cap(play: &ContactPlay, branch: bool) -> Review<CapAnchor> {
    play.snow_caps
        .patches
        .iter()
        .copied()
        .filter(|a| {
            a.branch == branch
                && (0.05..=18.0).contains(&a.mass_kg)
                && road::clears_causeway(a.center.xz(), ROAD_CLEARANCE_M)
                && play
                    .session
                    .season
                    .as_ref()
                    .and_then(|s| s.sample(a.center.xz()))
                    .is_some()
                && (!branch || a.center.y - super::base_height(a.center.xz()) < 5.7)
        })
        .max_by(|a, b| {
            let score = |p: CapAnchor| {
                if branch {
                    let height = p.center.y - super::base_height(p.center.xz());
                    p.mass_kg / f64::from(1.0 + 0.35 * (height - 2.2).abs())
                } else {
                    let distance = p.center.xz().distance(Vec2::new(28.5, 34.0));
                    p.mass_kg / f64::from(1.0 + distance * distance * 0.23)
                }
            };
            score(*a).total_cmp(&score(*b))
        })
        .ok_or_else(|| {
            format!(
                "no eligible {} cap for a conservative gust",
                if branch { "branch" } else { "rock" }
            )
            .into()
        })
}

fn render_caps(play: &mut ContactPlay, g: &mut Graphics, focus: Vec2, force: bool) -> Review<()> {
    play.project_season(g, focus, if force { 0.9 } else { 1.0 / FPS as f32 });
    play.project(g, if force { 0.0 } else { 1.0 / FPS as f32 }, force)?;
    Ok(())
}

fn shot(name: &str, view: View, groups: &[(&str, [f32; 3], f32, &Mesh)]) -> Value {
    json!({
        "name": name, "eye": view.eye.to_array(), "target": view.target.to_array(), "fov_deg": view.fov,
        "layers": groups.iter().filter(|(_, _, _, m)| !m.indices.is_empty()).map(|(material, albedo, roughness, m)| json!({
            "material":material, "albedo":albedo, "roughness":roughness,
            "vertices": m.vertices.iter().map(|v| v.position).collect::<Vec<_>>(),
            "normals": m.vertices.iter().map(|v| v.normal).collect::<Vec<_>>(),
            "triangles": m.indices.chunks_exact(3).collect::<Vec<_>>()
        })).collect::<Vec<_>>()
    })
}

fn host_patch(solid: &Mesh, origin: Vec3, radius: f32) -> Mesh {
    use std::collections::BTreeMap;
    let mut mesh = Mesh::default();
    let mut index = BTreeMap::new();
    for tri in solid.indices.chunks_exact(3) {
        if !tri.iter().all(|&i| {
            let p = Vec3::from_array(solid.vertices[i as usize].position);
            (p.xz() - origin.xz()).length_squared() <= radius * radius
                && (p.y - origin.y).abs() < 2.8
        }) {
            continue;
        }
        if mesh.indices.len() >= 105_000 {
            break;
        }
        for &i in tri {
            let slot = *index.entry(i).or_insert_with(|| {
                let slot = mesh.vertices.len() as u32;
                mesh.vertices.push(solid.vertices[i as usize]);
                slot
            });
            mesh.indices.push(slot);
        }
    }
    mesh
}

fn cap_patch(caps: &super::Caps, id: u32) -> Mesh {
    let omitted: Vec<_> = caps
        .patches
        .iter()
        .filter(|p| p.id != id)
        .map(|p| p.id)
        .collect();
    caps.mesh(&omitted)
}

fn snowman(at: Vec3) -> (Mesh, usize) {
    // Three packed volumes share a one-cell seam, so surface extraction welds
    // across them and the author can edit their sizes without a hidden seam.
    const PITCH: f32 = 0.035;
    let puffs = [
        (Vec3::new(0.0, 0.42, 0.0), Vec3::new(0.51, 0.45, 0.49)),
        (Vec3::new(-0.06, 1.01, 0.025), Vec3::new(0.37, 0.38, 0.36)),
        (Vec3::new(-0.10, 1.51, 0.040), Vec3::new(0.28, 0.29, 0.26)),
    ];
    let mut cells = Vec::new();
    for y in 0..=53 {
        for z in -16..=16 {
            for x in -17..=17 {
                let p = Vec3::new(x as f32, y as f32, z as f32) * PITCH;
                let signed = puffs
                    .iter()
                    .map(|&(center, radius)| ((p - center) / radius).length())
                    .fold(f32::INFINITY, f32::min);
                let ruffle =
                    (p.x * 19.0 + p.y * 5.8).sin() * (p.z * 15.2 - p.y * 2.9).cos() * 0.029;
                if signed < 1.0 + ruffle {
                    cells.push([x, y, z]);
                }
            }
        }
    }
    let mut m = snow_ledge_mesh::surface(&cells, PITCH, 0.02);
    for v in &mut m.vertices {
        v.position = (Vec3::from_array(v.position) + at).to_array();
    }
    let eyes = [
        (Vec3::new(-0.205, 1.61, 0.254), 0.045),
        (Vec3::new(0.005, 1.61, 0.252), 0.044),
        (Vec3::new(-0.085, 1.19, 0.347), 0.046),
        (Vec3::new(-0.05, 0.95, 0.39), 0.045),
        (Vec3::new(-0.02, 0.73, 0.40), 0.036),
    ];
    for (p, r) in eyes {
        solid_marker(
            &mut m,
            at + p,
            Vec3::Z,
            r,
            r * 2.0,
            75,
            Vec3::new(0.035, 0.028, 0.023),
        );
    }
    solid_marker(
        &mut m,
        at + Vec3::new(-0.10, 1.51, 0.26),
        Vec3::Z,
        0.053,
        0.19,
        75,
        Vec3::new(0.83, 0.18, 0.026),
    );
    (m, cells.len())
}

fn solid_marker(
    m: &mut Mesh,
    at: Vec3,
    axis: Vec3,
    radius: f32,
    depth: f32,
    surface: u32,
    color: Vec3,
) {
    let across = axis.cross(Vec3::X).normalize_or(Vec3::Z);
    let side = axis.cross(across);
    let first = m.vertices.len() as u32;
    for i in 0..9 {
        let a = std::f32::consts::TAU * i as f32 / 9.0;
        let radial = across * a.cos() + side * a.sin();
        m.vertices.push(Vertex::new(
            at + radial * radius,
            radial,
            color.to_array(),
            surface,
        ));
    }
    m.vertices.push(Vertex::new(
        at + axis * depth * 0.75,
        axis,
        color.to_array(),
        surface,
    ));
    m.vertices.push(Vertex::new(
        at - axis * depth * 0.30,
        -axis,
        color.to_array(),
        surface,
    ));
    for i in 0..9 {
        let a = first + i;
        let b = first + (i + 1) % 9;
        m.indices.extend([a, b, first + 9, b, a, first + 10]);
    }
}

pub(crate) fn capture_winter_shedding(out: &Path) -> Review<()> {
    fs::create_dir_all(out)?;
    let journal = out.join("player-journal");
    if journal.exists() {
        return Err("winter shedding capture needs a fresh output directory".into());
    }
    fs::create_dir(out.join("frames"))?;
    let mut world = World::build()?;
    let (mut play, _) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    play.session.select_season(Season::Winter);
    let tree = choose_cap(&play, true)?;
    let rock = choose_cap(&play, false)?;
    let tree_view = camera(tree, super::base_height(tree.center.xz()));
    let rock_view = camera(rock, super::base_height(rock.center.xz()));
    let rig = world.hero.wind_rig.clone();
    let patch = cap_patch(&play.snow_caps, rock.id);
    let host = host_patch(&world.solid, rock.center, 3.7);
    patch.validate()?;
    host.validate()?;
    let rock_fixture = shot(
        "rock-cap",
        rock_view,
        &[
            ("Rock", [0.31, 0.27, 0.21], 0.84, &host),
            ("SettledSnow", [0.88, 0.91, 0.94], 0.91, &patch),
        ],
    );
    fs::write(
        out.join("comparison-fixture.json"),
        serde_json::to_vec(&json!({
            "resolution": SIZE, "sun_direction": [-0.50, 0.72, 0.48], "shots": [rock_fixture],
        }))?,
    )?;
    let mut graphics = Graphics::offscreen(&world, SIZE[0], SIZE[1])?;
    render_caps(&mut play, &mut graphics, rock.center.xz(), true)?;
    save_view(&mut graphics, &out.join("rock-cap.png"), rock_view, START_S)?;
    graphics.snow_caps = None;
    save_view(
        &mut graphics,
        &out.join("rock-painted-control.png"),
        rock_view,
        START_S,
    )?;
    play.snow_caps_projection = None;
    render_caps(&mut play, &mut graphics, tree.center.xz(), true)?;
    save_view(&mut graphics, &out.join("tree-cap.png"), tree_view, START_S)?;
    println!("Winter cap review tree {:?}, rock {:?}", tree, rock);

    let road_points = road::route()?;
    let road_before: Vec<_> = road_points
        .iter()
        .map(|p| play.session.snow_tire_support(p.xz()))
        .collect();
    let mut timeline = Vec::new();
    let mut clump_peak = 0usize;
    // Two live contacts: a strong crown gust, then a separate ledge slip.
    for (cap, view, label) in [(tree, tree_view, "Crown"), (rock, rock_view, "Rock shelf")] {
        for local in 0..42 {
            let time = START_S + timeline.len() as f32 / FPS as f32;
            if local == 8 {
                let direction = if cap.branch {
                    Vec3::new(0.75, -0.10, -0.56)
                } else {
                    Vec3::new(0.35, -0.16, 0.22)
                };
                if play.release_snow_cap(&rig, cap, time, direction) <= 0.0 {
                    return Err(format!(
                        "{label} rejected supported donor {} with {:.3} kg",
                        cap.id, cap.mass_kg
                    )
                    .into());
                }
            }
            for _ in 0..5 {
                play.session.step_120hz(&VehicleInput::default())?;
            }
            render_caps(&mut play, &mut graphics, cap.center.xz(), false)?;
            let late = ((local as f32 - 11.0) / 16.0).clamp(0.0, 1.0);
            let camera = View {
                target: view.target - Vec3::Y * if cap.branch { late * 0.64 } else { late * 0.12 },
                ..view
            };
            let clumps = play
                .session
                .season
                .as_ref()
                .ok_or("snow season missing")?
                .clumps()
                .receipt();
            clump_peak = clump_peak.max(clumps.airborne);
            let file = format!("frame-{:04}.png", timeline.len());
            save_view(&mut graphics, &out.join("frames").join(&file), camera, time)?;
            timeline.push(json!({"file": file, "host":label, "released":local>=8, "airborne":clumps.airborne}));
        }
    }
    for _ in 0..210 {
        play.session.step_120hz(&VehicleInput::default())?;
    }
    render_caps(&mut play, &mut graphics, rock.center.xz(), true)?;
    save_view(
        &mut graphics,
        &out.join("rock-shed.png"),
        rock_view,
        START_S,
    )?;
    render_caps(&mut play, &mut graphics, tree.center.xz(), true)?;
    save_view(
        &mut graphics,
        &out.join("tree-shed.png"),
        tree_view,
        START_S,
    )?;
    let state = play
        .session
        .season
        .as_ref()
        .ok_or("snow season missing")?
        .checkpoint();
    let clumps = play
        .session
        .season
        .as_ref()
        .ok_or("snow season missing")?
        .clumps()
        .receipt();
    let paid = play.session.shed_snow_cap_mass_kg();
    let omitted = play.session.shed_snow_cap_ids().to_vec();
    if omitted.len() != 2
        || clump_peak == 0
        || clumps.cap_deposited_kg <= 0.0
        || (paid - tree.mass_kg - rock.mass_kg).abs() > 1.0e-6
        || clumps.residual_kg.abs() > 1.0e-6
        || road_points
            .iter()
            .zip(&road_before)
            .any(|(p, &y)| play.session.snow_tire_support(p.xz()) != y)
    {
        return Err(format!(
            "invalid snow shedding state: donors {omitted:?}, paid {paid}, clumps {clumps:?}"
        )
        .into());
    }
    play.save(tree_view.eye, 0.0, -0.3, 53.0)?;
    drop(graphics);
    drop(play);
    let mut world = World::build()?;
    let (mut cold, saved) = ContactPlay::prepare(&mut world, Some(&journal), None, false)?;
    if saved.is_none()
        || cold
            .session
            .season
            .as_ref()
            .ok_or("restored winter missing")?
            .checkpoint()
            != state
        || road_points
            .iter()
            .zip(&road_before)
            .any(|(p, &y)| cold.session.snow_tire_support(p.xz()) != y)
    {
        return Err("cold winter changed cap donors, clumps, snowpack, or protected road".into());
    }
    let mut graphics = Graphics::offscreen(&world, SIZE[0], SIZE[1])?;
    render_caps(&mut cold, &mut graphics, rock.center.xz(), true)?;
    save_view(
        &mut graphics,
        &out.join("rock-shed-reopened.png"),
        rock_view,
        START_S,
    )?;
    let at = Vec3::new(
        rock.center.x + 1.3,
        super::base_height(rock.center.xz() + Vec2::new(1.3, 0.7)) + 0.07,
        rock.center.z + 0.7,
    );
    let (person, cells) = snowman(at);
    person.validate()?;
    graphics.set_snow_caps(&person);
    let snowman_view = View {
        eye: at + Vec3::new(1.4, 1.14, 3.15),
        target: at + Vec3::Y * 0.91,
        fov: 44.0,
    };
    save_view(
        &mut graphics,
        &out.join("voxel-snowman.png"),
        snowman_view,
        START_S,
    )?;
    let receipt = json!({
        "adapter":graphics.adapter().name, "backend":format!("{:?}",graphics.adapter().backend),
        "resolution":SIZE,"fps":FPS,"frames":timeline,"cap_patches":cold.snow_caps.patches.len(),
        "tree_donor_kg":tree.mass_kg,"rock_donor_kg":rock.mass_kg,"shed_ids":omitted,"released_kg":paid,
        "clumps":clumps,"airborne_peak":clump_peak,"road_stations":road_points.len(),"cold_state":"exact",
        "snowman":{"voxel_count":cells,"triangles":person.indices.len()/3,"pitch_m":0.035},
    });
    fs::write(
        out.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    Ok(())
}
