// SPDX-License-Identifier: MPL-2.0
//! Build and verify three native, terrain-bound cave journeys.
#[path = "rockforge_cave_walk/fixture.rs"]
mod fixture;
#[path = "rockforge_cave_walk/studies.rs"]
mod studies;

use std::{error::Error, fs, path::Path};

use bevy_math::{Vec2, Vec3};
use fixture::{ANGLE_VIEWS, Family, ORIGINAL_WALK, WalkLayout, built_scene, rebuild_branch};
use foreplay_ir::{IrScene, IrValue};
use foreplay_player::rockforge_walk::RockForgeWalk;
use foreplay_player::runtime::PlayerRuntime;
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

const STEP: f32 = 1.0 / 60.0;
const RADIUS: f32 = 0.27;
const HALF_HEIGHT: f32 = 0.49;
const SPEED_MPS: f32 = 2.4;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let destination = args.next().ok_or(
        "Usage: rockforge_cave_walk OUTPUT_DIR [--capture] [--primitive | --studies [--details [--connected]]]",
    )?;
    let mut capture = false;
    let mut natural = true;
    let mut study_edition = false;
    let mut detail_edition = false;
    let mut connected = false;
    for arg in args {
        if arg == "--capture" {
            capture = true;
        } else if arg == "--primitive" {
            natural = false;
        } else if arg == "--studies" {
            study_edition = true;
        } else if arg == "--details" {
            detail_edition = true;
        } else if arg == "--connected" {
            connected = true;
        } else {
            return Err(format!("Unknown cave walk option: {}", arg.to_string_lossy()).into());
        }
    }
    if connected && !detail_edition {
        return Err("--connected requires --studies --details".into());
    }
    if detail_edition && !study_edition {
        return Err("--details requires --studies".into());
    }
    if study_edition && !natural {
        return Err("--studies and --primitive are separate editions".into());
    }
    let families = if study_edition {
        [Family::Basalt, Family::Karst, Family::Sandstone]
    } else {
        Family::ALL
    };
    let root = Path::new(&destination);
    fs::create_dir_all(root)?;
    let mut report = Vec::new();
    for family in families {
        let study = study_edition.then(|| studies::for_family(family));
        let walk = study.map_or(ORIGINAL_WALK, |study| study.walk);
        let mut views = study.map_or(ANGLE_VIEWS, studies::Study::views).to_vec();
        if detail_edition {
            views[0] = studies::portal_view(family);
            views.push(studies::detail_view(family));
        }
        let folder = root.join(family.key());
        fs::create_dir_all(&folder)?;
        let original = built_scene(family, natural, study, detail_edition, connected)?;
        let regenerated = rebuild_branch(original.clone(), &walk.rebuilt)?;
        let initial_text = original.to_fscn_string();
        let repeat_text =
            built_scene(family, natural, study, detail_edition, connected)?.to_fscn_string();
        assert_eq!(
            initial_text, repeat_text,
            "same recipe and seed must replay"
        );
        let regenerated_text = regenerated.to_fscn_string();
        assert_ne!(
            initial_text, regenerated_text,
            "regeneration must change the authored branch"
        );
        for node in [fixture::WEST, fixture::EAST, fixture::ROAD] {
            if node != fixture::WEST {
                assert_eq!(
                    original.nodes[&node], regenerated.nodes[&node],
                    "unchanged terrain or road"
                );
            } else {
                use foreplay_ir::terrain_recipe::TerrainRecipeBinding;
                assert_eq!(
                    TerrainRecipeBinding::from_node(&original.nodes[&node])?,
                    TerrainRecipeBinding::from_node(&regenerated.nodes[&node])?,
                    "unchanged anchor terrain"
                );
            }
        }
        fs::write(folder.join("authored.fscn"), &initial_text)?;
        fs::write(folder.join("regenerated.fscn"), &regenerated_text)?;

        let initial = verify(
            IrScene::from_fscn_str(&initial_text)?,
            &walk,
            &walk.branch,
            &views,
            detail_edition,
            None,
        )?;
        let rebuilt = verify(
            IrScene::from_fscn_str(&regenerated_text)?,
            &walk,
            &walk.rebuilt,
            &views,
            detail_edition,
            capture.then_some(folder.as_path()),
        )?;
        assert!((initial.approach_height - rebuilt.approach_height).abs() < 0.001);
        assert!(
            rebuilt.branch_tip_height > initial.branch_tip_height + 0.035,
            "{} branch floor did not move: {:?} -> {:?}",
            family.key(),
            initial,
            rebuilt
        );
        println!(
            "{}: cave and terrace round trips passed before and after recook; floor {:.3} m → {:.3} m",
            family.key(),
            initial.branch_tip_height,
            rebuilt.branch_tip_height
        );
        assert!((initial.terrace_climb - rebuilt.terrace_climb).abs() < 0.001);
        let mut receipt = format!(
            "{} · {} initial and {} regenerated controller ticks · branch floor {:.3} → {:.3} m · terrace rise {:.2} m",
            study.map_or(family.name(), |study| study.name),
            initial.ticks,
            rebuilt.ticks,
            initial.branch_tip_height,
            rebuilt.branch_tip_height,
            rebuilt.terrace_climb,
        );
        if detail_edition {
            let contacts = rebuilt.contacts;
            receipt.push_str(&format!(
                " · embedded pieces at the rim {} / walls {} / ceiling {} / floor {}",
                contacts.portal, contacts.walls, contacts.ceiling, contacts.floor,
            ));
        }
        if connected {
            for receipt in [&initial, &rebuilt] {
                assert!(
                    receipt.contacts.portal_ledges.iter().all(|&runs| runs >= 2),
                    "both portals need connected ledges"
                );
            }
            receipt.push_str(&format!(
                " · connected ledge runs at entrance {} / exit {}",
                rebuilt.contacts.portal_ledges[0], rebuilt.contacts.portal_ledges[1]
            ));
        }
        if capture {
            receipt.push_str(&format!(
                " · up to {} submitted triangles",
                rebuilt.max_frame_triangles
            ));
        }
        report.push(receipt);
    }
    fs::write(root.join("verification.txt"), report.join("\n") + "\n")?;
    if capture {
        write_gallery(
            root,
            families,
            study_edition,
            detail_edition,
            connected,
            &report,
        )?;
    }
    Ok(())
}

#[derive(Debug)]
struct Proof {
    ticks: usize,
    approach_height: f32,
    branch_tip_height: f32,
    terrace_climb: f32,
    max_frame_triangles: u32,
    contacts: foreplay_player::runtime::CaveDressingStats,
}

fn verify(
    scene: IrScene,
    walk_layout: &WalkLayout,
    branch: &[[f32; 3]],
    views: &[fixture::View],
    detailed: bool,
    capture: Option<&Path>,
) -> Result<Proof, Box<dyn Error>> {
    let mut player = PlayerRuntime::new(scene);
    let diagnostics = player.authored_terrain_diagnostics();
    if !diagnostics.is_empty() {
        return Err(format!("terrain cook rejected the scene: {diagnostics:?}").into());
    }
    let contacts = player.cave_dressing_stats();
    if detailed {
        assert!(
            contacts.portal >= 12
                && contacts.walls >= 16
                && contacts.floor >= 12
                && contacts.ceiling >= 3,
            "sparse carved support sampling: {contacts:?}"
        );
    } else {
        assert_eq!(contacts, Default::default());
    }
    let live_walk =
        RockForgeWalk::start(&mut player)?.ok_or("scene missing its live walk spawn")?;
    // Keep the starting foot height and the transition floor tied to real support,
    // with no fallback plane or generated visible-only terrain.
    let floor = |x: f32, z: f32| {
        player
            .physics_space
            .direct_state()
            .intersect_ray(Vec3::new(x, 1.4, z), Vec3::new(x, -1.0, z), 1, &[])
            .unwrap_or_else(|| panic!("no committed floor at [{x}, {z}]"))
    };
    let main = &walk_layout.main;
    let approach = floor(main[0][0], main[0][2]);
    assert_eq!(
        approach.body_id,
        Some(fixture::ROAD),
        "Causeway tread support"
    );
    let mut seam_height = [0.0; 2];
    for (side, x) in [-0.21, 0.21].into_iter().enumerate() {
        let hit = floor(x, main[5][2]);
        seam_height[side] = hit.point.y;
        let owner = if x < 0.0 {
            fixture::ROAD
        } else {
            fixture::EAST
        };
        assert_eq!(
            hit.body_id,
            Some(owner),
            "natural cave floor on both terrains"
        );
        assert!(
            (hit.point.y - 0.02).abs() < 0.16,
            "unexpected seam floor at {x}: {:?}",
            hit.point
        );
    }
    assert!(
        (seam_height[0] - seam_height[1]).abs() < 0.06,
        "step at tile seam"
    );
    let terrace_samples = fixture::TERRACE.map(|point| {
        let hit = floor(point[0], point[2]);
        assert_eq!(
            hit.body_id,
            Some(fixture::ROAD),
            "terrace uses Causeway support"
        );
        hit.point.y
    });
    let terrace_climb = terrace_samples[terrace_samples.len() - 1] - terrace_samples[0];
    assert!(
        terrace_climb > 0.16,
        "terrace trail should climb the flank: {terrace_samples:?}"
    );
    let tip = branch.last().expect("branch terminal");
    let tip_hit = floor(tip[0], tip[2]);
    assert_eq!(
        tip_hit.body_id,
        Some(fixture::EAST),
        "optional branch uses east support"
    );
    let roof = player
        .physics_space
        .direct_state()
        .intersect_ray(
            Vec3::new(tip[0], 1.75, tip[2]),
            Vec3::new(tip[0], 5.5, tip[2]),
            1,
            &[],
        )
        .ok_or("no closed chamber roof above the branch terminus")?;
    assert_eq!(roof.body_id, Some(fixture::EAST), "natural chamber ceiling");
    assert!(roof.point.y - tip_hit.point.y > HALF_HEIGHT * 2.0 + RADIUS * 2.0);
    let approach_height = approach.point.y;
    let branch_tip_height = tip_hit.point.y;
    let mut ticks = 0;
    let mut walk = |route: &[[f32; 3]]| -> Result<(), Box<dyn Error>> {
        for point in route {
            let target = Vec2::new(point[0], point[2]);
            let mut reached = false;
            let initial = player.character_controller.position;
            for _ in 0..400 {
                let position = player.character_controller.position;
                let delta = target - Vec2::new(position.x, position.z);
                if delta.length() < 0.055 {
                    reached = true;
                    break;
                }
                let steering = delta.normalize() * SPEED_MPS;
                live_walk.move_world(&mut player, steering, STEP);
                let controller = &player.character_controller;
                ticks += 1;
                assert!(
                    (0.32..=2.45).contains(&controller.position.y),
                    "capsule left the designed floor approaching {point:?}: {:?}",
                    controller.position
                );
                assert!(
                    !controller.is_on_ceiling(),
                    "ceiling contact on protected route at {:?}",
                    controller.position
                );
            }
            if !reached {
                return Err(format!(
                    "controller blocked from {initial:?} approaching {point:?}: {:?}",
                    player.character_controller.position
                )
                .into());
            }
        }
        Ok(())
    };
    walk(&main[1..=fixture::FORK])?;
    walk(&branch[1..])?;
    for point in branch.iter().rev().skip(1) {
        walk(std::slice::from_ref(point))?;
    }
    walk(&main[fixture::FORK + 1..])?;
    for point in main.iter().rev().skip(1) {
        walk(std::slice::from_ref(point))?;
    }

    walk(&fixture::TERRACE)?;
    for point in fixture::TERRACE.iter().rev().skip(1) {
        walk(std::slice::from_ref(point))?;
    }
    walk(&main[..1])?;

    let mut max_frame_triangles = 0;
    if let Some(folder) = capture {
        if !player.render_device.is_hardware_accelerated() {
            return Err("cave reference capture needs the Foreplay hardware renderer".into());
        }
        for &(name, eye, target) in views {
            let camera = player
                .scene_tree
                .active_scene
                .nodes
                .get_mut(&fixture::CAMERA)
                .unwrap();
            camera
                .properties
                .insert("position".into(), IrValue::Vec3(eye));
            camera
                .properties
                .insert("target".into(), IrValue::Vec3(target));
            let frame = player.render_offscreen_rockforge(960, 590)?;
            assert!(frame.used_hardware_gpu);
            max_frame_triangles = max_frame_triangles.max(frame.telemetry.triangles);
            let file = fs::File::create(folder.join(format!("{name}.png")))?;
            PngEncoder::new(file).write_image(
                &frame.rgba8,
                frame.width,
                frame.height,
                ExtendedColorType::Rgba8,
            )?;
        }
    }
    Ok(Proof {
        ticks,
        approach_height,
        branch_tip_height,
        terrace_climb,
        max_frame_triangles,
        contacts,
    })
}

fn write_gallery(
    root: &Path,
    families: [Family; 3],
    study_edition: bool,
    detail_edition: bool,
    connected: bool,
    proof: &[String],
) -> Result<(), Box<dyn Error>> {
    let mut sections = String::new();
    for (family, result) in families.into_iter().zip(proof) {
        let study = study_edition.then(|| studies::for_family(family));
        let key = family.key();
        let mut frames = ANGLE_VIEWS.to_vec();
        if detail_edition {
            frames[0] = studies::portal_view(family);
            frames.push(studies::detail_view(family));
        }
        if study_edition {
            let hero = if connected && !matches!(family, Family::Sandstone) {
                "portal"
            } else if detail_edition {
                "detail"
            } else if matches!(family, Family::Karst) {
                "chamber"
            } else {
                "seam"
            };
            frames.sort_by_key(|&(name, _, _)| name != hero);
        }
        let stills: String = frames.iter().map(|(shot, _, _)| {
            let caption = match *shot {
                "approach" => "Causeway approach",
                "portal" if connected => "Connected cliff ledges and graded scree",
                "portal" => "Embedded breakdown at the cave entrance",
                "detail" => "Close-up of ribs, joints and embedded fragments",
                "seam" => "RockForge passage at the tile seam",
                "chamber" => "Optional chamber",
                "exit" => "Natural floor at the exit",
                _ => "Causeway dirt rollers on the cliff terrace",
            };
            format!("<figure><img loading=\"lazy\" src=\"{key}/{shot}.png\" alt=\"{caption}\"><figcaption>{caption}</figcaption></figure>")
        }).collect();
        sections.push_str(&format!(
            "<section><h2>{}</h2><p>{}</p><p class=\"receipt\">{result}</p><div class=\"frames{}\">{stills}</div><a href=\"{key}/regenerated.fscn\">Regenerated Foreplay scene</a></section>",
            study.map_or(family.name(), |study| study.name),
            study.map_or(family.description(), |study| study.description),
            if study_edition { " study" } else { "" },
        ));
    }
    let title = if connected {
        "RockForge Cave Studies — Ledges and Ribs"
    } else if detail_edition {
        "RockForge Cave Studies — Close Detail"
    } else if study_edition {
        "RockForge Cave Studies"
    } else {
        "RockForge Cave Traverse"
    };
    fs::write(
        root.join("index.html"),
        format!(
            r#"<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#171c19;color:#eef0e7;font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1400px;margin:auto;padding:32px 28px}} h1,h2{{font-family:Georgia,serif;font-weight:500;line-height:1.06;letter-spacing:-.04em;margin:0}}
h1{{font-size:clamp(2.7rem,7vw,6rem)}}h2{{font-size:clamp(2rem,4vw,3.1rem)}}
p{{color:#c5cdbf;margin:10px 0 15px}} header{{padding:34px 0 20px}} section{{padding:26px 0 38px;border-top:1px solid #414c42}}
.frames{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:12px 0 16px}}
.frames.study figure:first-child{{grid-column:1/-1}}
figure{{margin:0;border-radius:8px;overflow:hidden;background:#29312a}}img{{width:100%;display:block}}
figcaption{{padding:8px 11px;color:#e1e6d8}}a{{color:#adcca5}} .receipt{{color:#acd19f;font-size:.85rem}}
@media(max-width:650px){{.frames{{grid-template-columns:1fr}}}}
</style><main><header><h1>{title}</h1><p>Causeway terrace trail · natural stone floor · underground seam · branch chamber</p></header>{sections}</main></html>"#
        ),
    )?;
    Ok(())
}
