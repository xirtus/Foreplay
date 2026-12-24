// SPDX-License-Identifier: MPL-2.0
//! Mirrors the selected-work and continue-after-preparation phases of
//! HyperPSOLoadingSession and HyperPSORenderWarmup. A renderer owns one
//! device, output format and layout family. Only successfully created wgpu
//! handles count as ready. No geometry, images or fake elapsed-work ticks.
use super::*;
use crate::showcase_draw::warmup::checked;
use foreplay_core::scene_residency::LoadingGate;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Stage {
    Canopy,
    CanopySun,
    ShapeAll,
    ShapeDepth,
    Edge,
    PaperAll,
    PaperDepth,
    Paper,
    Horizon,
    Solids,
    Vapor,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Preparation {
    pub queued: usize,
    pub ready: usize,
    pub failed: usize,
    pub flora: usize,
    pub outlines: usize,
    pub rooms: usize,
    pub millis: f64,
    pub wait_ms: f64,
}
#[derive(Default)]
pub(crate) struct Bank {
    gate: LoadingGate<Stage, RenderPipeline, String>,
    status: Preparation,
}

impl Bank {
    pub(crate) fn compile(
        &mut self,
        d: &Device,
        keys: &[Stage],
        build: impl Fn(Stage) -> RenderPipeline,
    ) -> Result<(), String> {
        for &stage in keys {
            self.gate.request(stage, true);
        }
        while self.gate.prepare(1, |&stage| checked(d, || build(stage))) != 0 {}
        let counts = self.gate.progress().required;
        self.status.ready = counts.ready;
        self.status.queued = counts.pending;
        self.status.failed = counts.failed;
        for &k in keys {
            if let Some(e) = self.gate.error(&k) {
                return Err(format!("Preparation failed for {k:?}: {e}"));
            }
        }
        if !self.gate.progress().can_enter() {
            return Err("Incomplete graphics preparation".into());
        }
        Ok(())
    }
    pub(crate) fn get(&self, key: Stage) -> RenderPipeline {
        self.gate
            .ready(&key)
            .expect("feature prepared before binding")
            .clone()
    }
}

impl Renderer {
    #[cfg(test)]
    pub(crate) fn outline_cache_size(&self) -> Option<[u32; 2]> {
        self.outliner.as_ref().map(|o| o.dimensions())
    }
    pub(crate) fn preparation(&self) -> Preparation {
        self.bank.status
    }
    pub(crate) fn prewarm(&mut self, d: &Device, golden: bool) -> Result<(), String> {
        self.bank.prepare(d, self.format, self.features, golden)
    }

    /// Native wgpu validation scopes are thread-local. Overlap at most
    /// one CPU worker with synchronous surface, actor and terrain loading.
    /// Always join before interactive use, even on a world loading error.
    pub(crate) fn prepared(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        archive: &Path,
        root: &Path,
        game: &Campaign,
        golden: bool,
    ) -> Result<Self, String> {
        let open = || Self::new(d, q, format, archive, root, game);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let plan = Features::select(game);
            if plan.outline || plan.room || golden && plan.cover {
                return std::thread::scope(|scope| {
                    let worker = std::thread::Builder::new()
                        .name("world-pipelines".into())
                        .spawn_scoped(scope, move || {
                            let mut bank = Bank::default();
                            bank.prepare(d, format, plan, golden)?;
                            Ok::<_, String>(bank)
                        });
                    let renderer = open();
                    let wait = Instant::now();
                    if let Ok(job) = worker {
                        let bank = job
                            .join()
                            .map_err(|_| "Pipeline preparation worker failed")??;
                        let mut renderer = renderer?;
                        renderer.bank = bank;
                        renderer.bank.status.wait_ms = wait.elapsed().as_secs_f64() * 1e3;
                        Ok(renderer)
                    } else {
                        let mut renderer = renderer?;
                        renderer.prewarm(d, golden)?;
                        Ok(renderer)
                    }
                });
            }
        }
        let mut renderer = open()?;
        renderer.prewarm(d, golden)?;
        Ok(renderer)
    }
}
#[derive(Clone, Copy)]
pub(super) struct Features {
    pub(super) cover: bool,
    outline: bool,
    room: bool,
}
impl Features {
    pub(super) fn select(game: &Campaign) -> Self {
        Self {
            cover: game.floor.landscape.is_some()
                || game
                    .placements
                    .iter()
                    .any(|p| matches!(p.mesh, 7216 | 7215 | 9464)),
            outline: game.outline_sprites().next().is_some(),
            room: game.play.has_loading_portal(),
        }
    }
}
impl Bank {
    fn prepare(
        &mut self,
        d: &Device,
        format: TextureFormat,
        plan: Features,
        golden: bool,
    ) -> Result<(), String> {
        let outline = plan.outline && self.status.outlines == 0;
        let room = plan.room && self.status.rooms == 0;
        let foliage = golden && plan.cover && self.status.flora == 0;
        if !(outline || room || foliage) {
            return Ok(());
        }
        let started = Instant::now();
        let bank = self;
        if outline {
            crate::hyper_geometry::outliner::compile(d, format, bank)?;
            bank.status.outlines = bank.status.ready - bank.status.rooms - bank.status.flora;
        }
        if room {
            crate::hyper_view::loading::compile(d, format, bank)?;
            bank.status.rooms = bank.status.ready - bank.status.outlines - bank.status.flora;
        }
        if foliage {
            flora::compile(d, format, bank)?;
            bank.status.flora = bank.status.ready - bank.status.outlines - bank.status.rooms;
        }
        bank.status.millis += started.elapsed().as_secs_f64() * 1e3;
        debug_assert_eq!(
            bank.status.ready,
            bank.status.rooms + bank.status.outlines + bank.status.flora
        );
        Ok(())
    }
}

#[test]
#[ignore = "requires a mounted Hyper archive and render device"]
fn mounted_precache_retains_device_handles() -> Result<(), String> {
    use foreplay_player::hyper::Project;
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let root = std::env::var_os("FOREPLAY_HYPER_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| archive.join("motion/native"));
    let project = Project::mount(&archive)?;
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let d = gpu.device().ok_or("GPU required")?;
    let q = gpu.queue().ok_or("Missing queue")?;
    // The same validation scope must reject an absent entry point before
    // the first layout lookup. A failed item is never counted as prepared.
    let mut invalid = Bank::default();
    let shader = d.create_shader_module(ShaderModuleDescriptor {
        label: Some("Preparation fault test"),
        source: ShaderSource::Wgsl(
            "@vertex fn valid()->@builtin(position) vec4f{return vec4f(0.);}".into(),
        ),
    });
    let result = invalid.compile(d, &[Stage::Canopy], |_| {
        d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Missing entry"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("absent"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        })
    });
    assert!(result.is_err());
    assert_eq!((invalid.status.failed, invalid.status.ready), (1, 0));
    assert!(invalid.gate.ready(&Stage::Canopy).is_none());
    let format = TextureFormat::Rgba8Unorm;
    for (map, arrival) in [(project.showcase, Some("5642")), (9113, None), (5729, None)] {
        let game = Campaign::open(&archive, &project, map, arrival)?;
        let before = d
            .generate_allocator_report()
            .map(|a| a.total_allocated_bytes);
        let mut r = Renderer::prepared(
            d,
            q,
            format,
            &archive,
            &root,
            &game,
            map == project.showcase,
        )?;

        r.prewarm(d, false)?;
        if map != project.showcase {
            assert_eq!(r.preparation().flora, 0);
        }
        r.prewarm(d, true)?;
        let warm = r.preparation();
        let after = d
            .generate_allocator_report()
            .map(|a| a.total_allocated_bytes);
        eprintln!("map {map}: {warm:?}, allocator {before:?} -> {after:?}");
        assert_eq!(warm.failed + warm.queued, 0);
        assert_eq!(warm.ready, warm.rooms + warm.flora + warm.outlines);
        if map == project.showcase {
            assert_eq!((warm.flora, warm.outlines), (2, 6));
        } else if map == 9113 {
            assert_eq!(warm.rooms, 3);
        } else {
            assert_eq!(warm.ready, 0);
        }
        assert!(r.grove.is_none() && r.outliner.is_none());
        let saved = [
            Stage::Canopy,
            Stage::CanopySun,
            Stage::ShapeDepth,
            Stage::Paper,
            Stage::Edge,
            Stage::Solids,
        ]
        .into_iter()
        .filter_map(|k| r.bank.gate.ready(&k).map(|p| (k, p.clone())))
        .collect::<Vec<_>>();
        for (s, style) in [(320, true), (384, false), (320, true)] {
            r.golden = style;
            r.prewarm(d, style)?;
            let image = target(d, s, 224);
            r.draw(d, q, &image, &game, 3., true, false, |_| {})?;
            let _ = pixels(d, q, &image)?;
            assert_eq!(r.preparation(), warm);
            for (k, held) in &saved {
                assert_eq!(&r.bank.get(*k), held);
            }
        }
        if map == project.showcase {
            assert!(r.grove.is_some());
        }
    }
    Ok(())
}
