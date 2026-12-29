// SPDX-License-Identifier: GPL-3.0-only
//! One startup schedule for windowed, embedded, and scripted island games.
//! Overlap independent work. Do not present until all visible inputs are ready.

use super::{IslandGame, LaunchOptions, PluginGate, Scene, island_game_with_hero, play_scene};
use crate::material_stream::Materials;
use crate::play::{hero::StartupHero, world::IslandWorld};
use crate::render::Renderer;
use crate::settings::GraphicsSettings;
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct IslandStart {
    pub(super) scene: Scene,
    hero: Option<StartupHero>,
    materials: Materials,
    graphics: GraphicsSettings,
    began: Instant,
}

pub(super) fn wants_person(o: &LaunchOptions) -> bool {
    o.plugins
        .as_deref()
        .is_none_or(|l| l.iter().any(|p| p == "persona-people"))
}

impl IslandStart {
    pub(crate) fn begin(o: &LaunchOptions, graphics: GraphicsSettings) -> Self {
        let began = Instant::now();
        crate::load_log::begin();
        crate::play::wardrobe::choose(graphics.clothes);
        let hero = wants_person(o).then(|| StartupHero::begin(graphics.clothes));
        let materials = Materials::bundled();
        let scene = play_scene(&o.level);
        Self {
            scene,
            hero,
            materials,
            graphics,
            began,
        }
    }

    /// Keep the device and queue on their calling thread. The renderer takes
    /// ownership of uploaded buffers while gameplay retains the exact layout.
    pub(crate) fn finish(
        self,
        o: &LaunchOptions,
        surface_device: Option<(wgpu::Device, wgpu::Queue)>,
    ) -> Result<(Renderer, PluginGate<IslandGame>), String> {
        let Self {
            scene,
            hero,
            materials,
            graphics,
            began,
        } = self;
        let scene_ms = began.elapsed().as_secs_f64() * 1000.;
        let (renderer, colliders) = std::thread::scope(|s| {
            let world = std::thread::Builder::new()
                .name("island-collision".into())
                .stack_size(8 << 20)
                .spawn_scoped(s, || {
                    // Same OnceLocks that IslandGame uses, including prop
                    // bounds from the complete post-extraction instance list.
                    IslandWorld::register_props(&scene.content.instanced);
                    IslandWorld::new(&scene.layout).collider_counts()
                })
                .map_err(|e| format!("collision preparation: {e}"))?;
            let renderer = match surface_device {
                Some((device, queue)) => {
                    Renderer::try_with_stream(device, queue, &scene, graphics, Some(materials))
                }
                None => Renderer::new_with_stream(&scene, graphics, Some(materials)),
            }?;
            Ok::<_, String>((
                renderer,
                world.join().map_err(|_| "collision preparation failed")?,
            ))
        })?;
        let renderer_ms = began.elapsed().as_secs_f64() * 1000.;
        let (scene, released) = release_uploads(scene);
        let game = island_game_with_hero(scene, o, hero);
        eprintln!(
            "{}",
            serde_json::json!({
                "schema": "foreplay.island.upload/1",
                "scene_ms": scene_ms, "renderer_ms": renderer_ms,
                "ready_ms": began.elapsed().as_secs_f64() * 1000.,
                "released_bytes": released, "colliders": colliders,
            })
        );
        Ok((renderer, game))
    }
}

/// CPU copies of the static triangles, instance prototypes and textures
/// serve only the upload, grass/lighting pass and collider construction.
/// Never strip caller-owned scenes used for inspection or additional views.
fn release_uploads(mut scene: Scene) -> (Arc<Scene>, usize) {
    let bytes = |m: &crate::mesh::Mesh| {
        std::mem::size_of_val(m.vertices.as_slice()) + std::mem::size_of_val(m.indices.as_slice())
    };
    let mut released = bytes(&scene.content.opaque)
        + bytes(&scene.content.glass)
        + bytes(&scene.roads)
        + bytes(&scene.inland_water)
        + scene.atlas.as_raw().len();
    for set in &scene.content.instanced {
        released += bytes(&set.mesh) + std::mem::size_of_val(set.instances.as_slice());
        released += set.far.iter().map(|(_, m)| bytes(m)).sum::<usize>();
    }
    scene.content = Default::default();
    scene.roads = Default::default();
    scene.inland_water = Default::default();
    scene.atlas = Default::default();
    (Arc::new(scene), released)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hero_job_respects_project_plugins() {
        let mut opts = LaunchOptions::default();
        assert!(wants_person(&opts));
        opts.plugins = Some(vec!["learned-motion".into()]);
        assert!(!wants_person(&opts));
        opts.plugins = Some(vec!["persona-people".into()]);
        assert!(wants_person(&opts));
    }
}
