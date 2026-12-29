// SPDX-License-Identifier: GPL-3.0-only
//! One startup schedule for windowed, embedded, and scripted island games.
//! Overlap independent work. Do not present until all visible inputs are ready.

use super::{Game, IslandGame, LaunchOptions, PluginGate, Scene, island_game_with_hero};
use crate::material_stream::Materials;
use crate::play::{hero::StartupHero, world::IslandWorld};
use crate::render::{IslandPipelines, Renderer};
use crate::settings::GraphicsSettings;
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct SurfaceStart<'a> {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) view: wgpu::TextureFormat,
    pub(super) progress: &'a crate::play::app::WindowProgress,
}

pub(crate) struct IslandStart {
    pub(super) layout: crate::layout::Layout,
    pub(super) near: Option<(bevy_math::Vec3, f32)>,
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

pub(super) fn wants_motion(o: &LaunchOptions) -> bool {
    o.plugins
        .as_deref()
        .is_none_or(|l| l.iter().any(|p| p == "learned-motion"))
}

fn check_window(progress: Option<&crate::play::app::WindowProgress>) -> Result<(), String> {
    if progress.is_some_and(|p| p.cancelled()) {
        Err(String::from("window closed during startup"))
    } else {
        Ok(())
    }
}

/// Join even on cancellation so a worker failure is handled here instead
/// of unwinding the scope as it exits. Preserve the first local error.
fn join_stage<A, B>(
    worker: std::thread::ScopedJoinHandle<'_, Result<B, String>>,
    failure: &'static str,
    prepare: impl FnOnce() -> Result<A, String>,
) -> Result<(A, B), String> {
    let local = prepare();
    let other = worker.join().map_err(|_| failure.to_owned());
    Ok((local?, other??))
}

impl IslandStart {
    pub(crate) fn begin(o: &LaunchOptions, graphics: GraphicsSettings) -> Self {
        Self::begin_while(o, graphics, &|| true).expect("unconditional island start")
    }

    pub(super) fn begin_while(
        o: &LaunchOptions,
        graphics: GraphicsSettings,
        wanted: &(dyn Fn() -> bool + Sync),
    ) -> Option<Self> {
        wanted().then_some(())?;
        let began = Instant::now();
        crate::load_log::begin();
        crate::play::wardrobe::choose(graphics.clothes);
        let hero = wants_person(o).then(|| StartupHero::begin(graphics.clothes, wants_motion(o)));
        let materials = Materials::bundled();
        let layout = Scene::level_layout_while(&o.level, wanted)?;
        Some(Self {
            layout,
            near: None,
            hero,
            materials,
            graphics,
            began,
        })
    }

    /// The window owns adapter selection. Build GPU pipelines against the
    /// exact same layout and cave data that the scene workers consume.
    pub(crate) fn finish(
        self,
        o: &LaunchOptions,
        surface: Option<SurfaceStart<'_>>,
    ) -> Result<(Renderer, PluginGate<IslandGame>), String> {
        let Self {
            layout,
            near,
            hero,
            materials,
            graphics,
            began,
        } = self;
        // Both scripted and embedded sessions draw the HUD into OUT.
        // Offscreen scene-only renderers can still omit a target entirely.
        let (view, progress) = surface
            .as_ref()
            .map(|s| (s.view, Some(s.progress)))
            .unwrap_or((crate::render::OUT, None));
        let active = || check_window(progress);
        let stage = |message| {
            if let Some(p) = progress {
                p.stage(message);
            }
        };
        active()?;
        stage("Building the island");
        let (device, queue) = match surface {
            Some(s) => (s.device, s.queue),
            None => Renderer::offscreen_device()?,
        };
        let materials = Materials::for_layout(&layout, Some(materials));
        let (assets, (prepared, materials)) = std::thread::scope(|s| {
            let shaders = std::thread::Builder::new()
                .name("island-pipelines".into())
                .stack_size(8 << 20)
                .spawn_scoped(s, || {
                    active()?;
                    let pipelines = IslandPipelines::compile_for_view(&device, &queue, &layout, Some(view));
                    let textures = materials.upload(&device, &queue, &active)?;
                    Ok((pipelines, textures))
                })
                .map_err(|e| format!("pipeline worker: {e}"))?;
            join_stage(shaders, "pipeline preparation failed", || {
                Scene::assets_checked(&o.level, &layout, &active)
            })
        })?;
        active()?;
        let mut scene = assets.with_layout(layout);
        crate::play::flora::extract(&mut scene);
        if let Some((at, radius)) = near {
            scene = scene.within(at, radius);
        }

        // Register from the full post-extraction instance set before the
        // game observes it. No GPU draw buffers are needed in the simulation.
        active()?;
        IslandWorld::register_props(&scene.layout, &scene.content.instanced);
        let released = upload_bytes(&scene);
        let upload = scene.take_upload();
        let scene = Arc::new(scene);
        let scene_ms = began.elapsed().as_secs_f64() * 1000.;
        active()?;
        stage("Preparing the scene");
        let (game, (renderer, renderer_ms)) = std::thread::scope(|s| {
            let ground = &scene.layout;
            let (overlay_device, overlay_queue) = (device.clone(), queue.clone());
            let gpu = std::thread::Builder::new()
                .name("island-upload".into())
                .stack_size(8 << 20)
                .spawn_scoped(s, move || {
                    let renderer = Renderer::try_with_stream_checked(
                        device,
                        queue,
                        upload.into_draw_inputs(ground),
                        graphics,
                        materials,
                        prepared,
                        &active,
                    )?;
                    Ok::<_, String>((renderer, began.elapsed().as_secs_f64() * 1000.))
                })
                .map_err(|e| format!("upload worker: {e}"))?;
            join_stage(gpu, "island GPU upload failed", || {
                // Keep the handoff cancellable until the first outfit is ready.
                // Do not start crowd or fauna workers for a closed window.
                let hero = hero.map(|job| job.finish(active)).transpose()?;
                active()?;
                // Build gameplay and its colliders alongside the upload.
                stage("Setting up gameplay");
                let mut game = island_game_with_hero(scene.clone(), o, hero);
                active()?;
                stage("Finishing graphics");
                Renderer::prepare_overlays_on(&overlay_device, &overlay_queue, &mut game.overlays());
                Ok(game)
            })
        })?;
        active()?;
        let colliders = IslandWorld::new(&scene.layout).collider_counts();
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
fn upload_bytes(scene: &Scene) -> usize {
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
    released
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_landscape_never_starts_an_island() {
        for level in super::super::LEVELS {
            let opts = LaunchOptions { level: (*level).into(), ..Default::default() };
            let graphics = opts.fixed_graphics().unwrap();
            assert!(IslandStart::begin_while(&opts, graphics, &|| false).is_none());
            assert!(Scene::level_layout_while(level, &|| false).is_none());
        }
    }

    #[test]
    fn cancelled_stage_joins_worker_before_returning() {
        let progress = crate::play::app::WindowProgress::default();
        let (release, next_pass) = std::sync::mpsc::channel();
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let window = Some(&progress);
            let worker = s.spawn(move || {
                next_pass.recv().unwrap();
                let state = check_window(window);
                done.send(state.clone()).unwrap();
                state
            });
            let result = join_stage(worker, "worker failed", || {
                check_window(window)?;
                progress.cancel();
                release.send(()).unwrap();
                check_window(window)
            });
            let closed = String::from("window closed during startup");
            assert_eq!(result, Err(closed.clone()));
            assert_eq!(finished.try_recv(), Ok(Err(closed)));
            assert!(check_window(None).is_ok());
        });
    }

    #[test]
    fn hero_job_respects_project_plugins() {
        let mut opts = LaunchOptions::default();
        assert!(wants_person(&opts));
        assert!(wants_motion(&opts));
        opts.plugins = Some(vec!["learned-motion".into()]);
        assert!(wants_motion(&opts));
        assert!(!wants_person(&opts));
        opts.plugins = Some(vec!["persona-people".into()]);
        assert!(!wants_motion(&opts));
        assert!(wants_person(&opts));
    }
}
