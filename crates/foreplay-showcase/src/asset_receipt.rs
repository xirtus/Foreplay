//! Startup evidence from the assembled scene and garage, alongside the declared project map.

use crate::launch::{LaunchOptions, PluginGate};
use crate::play::{drive::fit::K10_SHA256, game::IslandGame};
use crate::sandbox_systems::{FLORA_RECIPES, ROCKFORGE_RECIPES};
use crate::scene::Scene;
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn verify_scene(scene: &Scene, options: &LaunchOptions) -> Result<(), String> {
    let require_family = |family: &str, provider| {
        if scene.content.instanced_providers.get(family) != Some(&provider)
            || !scene
                .content
                .instanced
                .iter()
                .any(|set| set.name == family && set.mesh.triangle_count() > 0)
        {
            return Err(format!(
                "Fernbank requires {provider} geometry for {family}"
            ));
        }
        Ok(())
    };
    if options.selected("flora") {
        for recipe in FLORA_RECIPES {
            require_family(recipe.name, "flora")?;
        }
    }
    if options.selected("rockforge") {
        for (family, _, _) in ROCKFORGE_RECIPES {
            require_family(family, "rockforge")?;
        }
    }
    if options.selected("causeway")
        && scene.layout.causeway.as_ref().is_none_or(|support| {
            let (roads, bridges, approaches) = support.triangle_counts();
            roads == 0 || roads + bridges + approaches != scene.roads.triangle_count()
        })
    {
        return Err("Fernbank requires Causeway road support".into());
    }
    Ok(())
}

fn game_assets(game: &PluginGate<IslandGame>) -> Value {
    let inner = &game.inner;
    let default_vehicle = game
        .enabled("vehicles")
        .then(|| inner.garage.default_k10())
        .flatten();
    let vehicles: Vec<_> = inner.garage.cars.iter().enumerate().map(|(i, car)| {
        let model = inner.garage.model(i);
        json!({
            "slot": i,
            "default": Some(i) == default_vehicle,
            "body": model.as_ref().map(|m| m.def.id),
            "display_name": model.as_ref().map_or(car.archetype.display_name(), |m| m.def.label),
            "body_source": match model.as_ref().map(|m| m.def.id) {
                Some("k10") => "bundled-authored",
                Some(_) => "local-import",
                None => "legacy-procedural",
            },
            "body_sha256": (Some(i) == default_vehicle).then_some(K10_SHA256),
            "archetype": format!("{:?}", car.archetype),
            "suspension": if car.k10.is_some() { "k10-solid-axle" } else { "foreplay-vehicle" },
            "drivetrain": if car.kotor_range().is_some() { "kotor-drive" } else { "foreplay-vehicle" },
        })
    }).collect();
    let player = match &inner.hero.body_model {
        Some(body) => json!({
            "body_source": "local-import",
            "model": body.inst.asset.model.name,
            "clip_count": body.inst.asset.clips.len(),
        }),
        None => json!({ "body_source": "legacy-procedural", "model": "andreas-sdf" }),
    };
    json!({
        "player": player,
        "player_position": inner.avatar.pos.to_array(),
        "vehicle_interaction_enabled": game.enabled("vehicles"),
        "default_vehicle_slot": default_vehicle,
        "vehicles": vehicles,
        "interactable_vegetation_and_lamps": inner.react.flora.len(),
    })
}

pub(crate) fn write(
    path: &Path,
    scene: &Scene,
    options: &LaunchOptions,
    game: Option<&PluginGate<IslandGame>>,
) -> Result<(), String> {
    let families: Vec<_> = scene.content.instanced.iter().map(|set| {
        json!({
            "id": set.name,
            "provider": scene.content.instanced_providers.get(&set.name).copied().unwrap_or("fernbank-built-in"),
            "static_instances": set.instances.len(),
            "prototype_triangles": set.mesh.triangle_count(),
        })
    }).collect();
    let overrides: Vec<_> = [
        "FP_SUPRASURFER_ASSETS",
        "FP_HERO_MODEL",
        "FP_SHADER_DIR",
        "GRASS_OFF",
        "GC_OFF",
        "FP_DENSIFY",
    ]
    .into_iter()
    .filter(|key| std::env::var_os(key).is_some())
    .collect();
    let road_support = scene.layout.causeway.as_ref().map(|support| {
        let (roads, bridges, approaches) = support.triangle_counts();
        json!({ "carriageways": roads, "bridge_decks": bridges, "approaches": approaches })
    });
    let receipt = json!({
        "schema_version": 1,
        "project_manifest_sha256": options.project_manifest_sha256,
        "selected_plugins": options.plugins,
        "world": "fernbank-island",
        "spawn": options.spawn,
        "capture_stage": if game.is_some() { "game-startup" } else { "static-scene" },
        "instanced_families": families,
        "roads": {
            "provider": if scene.layout.causeway.is_some() { "causeway" } else { "legacy-road-ribbons" },
            "draw_triangles": scene.roads.triangle_count(),
            "support_triangles": road_support,
        },
        "local_art_pack_present": crate::play::asset_root().is_some(),
        "environment_overrides": overrides,
        "game": game.map(game_assets),
    });
    let mut bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    eprintln!("[launch] wrote asset receipt {}", path.display());
    Ok(())
}
