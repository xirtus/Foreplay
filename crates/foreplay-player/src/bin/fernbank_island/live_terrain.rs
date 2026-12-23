// SPDX-License-Identifier: MPL-2.0
//! Install accepted TerrainForge revisions and retain a paired runoff receipt.

use std::{
    collections::VecDeque,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, Receiver, TryRecvError},
    },
    time::{Duration, Instant, SystemTime},
};

use bevy_math::{Vec2, Vec3};
use foreplay_ir::terrain_recipe::{TerrainFeature, TerrainRecipeBinding};
use foreplay_terrain::{
    terrain_brush::{TerrainBrushStroke, cook_terrain_brush},
    terrain_recipe::cook_terrain_recipe_with_residual,
};
use serde::Serialize;
use serde_json::json;

use super::{
    ISLAND_SEED, IslandRenderer, IslandState, IslandWorld, coastal_relief,
    live_terrain_runoff::{RunoffComparison, replay_pair},
    terrain_benchmark::{load_binding, overlay, protected_probes},
    types::{CameraFrame, WeatherPreset},
};

const POLL_PERIOD: Duration = Duration::from_millis(250);
const REVIEW_STROKES: [TerrainBrushStroke; 2] = [
    TerrainBrushStroke {
        center_xz_m: [38.0, -98.0],
        radius_m: 12.0,
        strength_m: -1.05,
    },
    TerrainBrushStroke {
        center_xz_m: [45.0, -93.0],
        radius_m: 9.0,
        strength_m: 0.76,
    },
];

pub(super) struct AcceptedEdit {
    pub binding: TerrainRecipeBinding,
    pub world: IslandWorld,
    pub bounds: [[f32; 2]; 2],
    pub changed_samples: usize,
    pub support_probes: usize,
    pub max_delta_m: f32,
    pub runoff: RunoffComparison,
    pub replay_ms: f64,
    pub prepared: Option<PreparedDisplay>,
}

pub(super) struct PreparedDisplay {
    pub terrain: Vec<(usize, Vec<super::types::IslandVertex>)>,
    pub flora: super::pcg_flora::FloraUpdate,
    pub prepare_ms: f64,
}

impl AcceptedEdit {
    pub(super) fn prepare_display(
        &self,
        flora: &mut super::pcg_flora::FloraCache,
    ) -> PreparedDisplay {
        let start = Instant::now();
        let pitch = self.binding.source.cell_size_m;
        let terrain =
            super::arch_mesh::prepare_terrain_vertex_patches(&self.world, self.bounds, pitch);
        let [min, max] = self.bounds.map(Vec2::from_array);
        let flora = flora.update(&self.world, min - pitch, max + pitch);
        PreparedDisplay {
            terrain,
            flora,
            prepare_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

#[derive(Serialize)]
pub(super) struct EditDisplayUpdate {
    pub flora: super::pcg_flora::FloraUpdate,
    pub terrain_vertices: usize,
    pub terrain_bytes: usize,
    pub flora_solid_bytes: usize,
    pub grass_buffer_bytes: usize,
    pub prepare_ms: f64,
    pub update_ms: f64,
}

struct RevisionWorker {
    edit: Result<Option<AcceptedEdit>, String>,
    flora: Option<super::pcg_flora::FloraCache>,
}

pub(super) struct LiveTerrain {
    path: PathBuf,
    binding: TerrainRecipeBinding,
    last_journal: Option<PathBuf>,
    active_journal: Option<PathBuf>,
    queue_stamp: Option<(SystemTime, u64)>,
    pending_revisions: VecDeque<PathBuf>,
    snapshot_stamp: Option<(SystemTime, u64)>,
    next_check: Instant,
    worker: Option<Receiver<RevisionWorker>>,
}

fn stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let metadata = fs::metadata(path).ok()?;
    Some((metadata.modified().ok()?, metadata.len()))
}

fn journal_entries(path: &Path) -> Result<Vec<PathBuf>, String> {
    let directory = path.with_extension("terrainforge-queue");
    let files = match fs::read_dir(&directory) {
        Ok(files) => files,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("{}: {error}", directory.display())),
    };
    let mut revisions: Vec<_> = files
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|file| {
            file.extension().is_some_and(|ext| ext == "fscn")
                && file
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| {
                        name.len() == 39 && name.bytes().all(|byte| byte.is_ascii_digit())
                    })
        })
        .collect();
    revisions.sort_unstable();
    Ok(revisions)
}

impl LiveTerrain {
    pub(super) fn open(path: PathBuf) -> Result<(IslandWorld, Self), String> {
        let (world, baseline) = initial_world()?;
        let entries = journal_entries(&path)?;
        let mut last_journal = None;
        let mut last_accepted = None;
        for revision in &entries {
            if revision.with_extension("runoff.json").is_file() {
                last_accepted = Some(revision.as_path());
            } else if !revision
                .with_extension("terrainforge-status.json")
                .is_file()
            {
                break;
            }
            last_journal = Some(revision.clone());
        }
        // A queue is authoritative. A latest snapshot may contain pending edits.
        let startup = if entries.is_empty() && path.exists() {
            Some(path.as_path())
        } else {
            last_accepted
        };
        let (world, binding) = if let Some(startup) = startup {
            let candidate = load_binding(startup)?;
            match accept_snapshot(&world, &baseline, candidate)? {
                Some(edit) => (edit.world, edit.binding),
                None => (world, baseline),
            }
        } else if !path.exists() && entries.is_empty() {
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                fs::create_dir_all(parent)
                    .map_err(|error| format!("{}: {error}", parent.display()))?;
            }
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            file.write_all(coastal_relief::to_fscn(&baseline)?.as_bytes())
                .map_err(|error| format!("{}: {error}", path.display()))?;
            (world, baseline)
        } else {
            (world, baseline)
        };
        println!("TerrainForge listening on {}", path.display());
        let state = Self {
            snapshot_stamp: stamp(&path),
            queue_stamp: None,
            path,
            binding,
            last_journal,
            active_journal: None,
            pending_revisions: VecDeque::new(),
            next_check: Instant::now(),
            worker: None,
        };
        Ok((world, state))
    }

    pub(super) fn poll(
        &mut self,
        world: &IslandWorld,
        flora: &mut Option<super::pcg_flora::FloraCache>,
    ) -> Result<Option<AcceptedEdit>, String> {
        if let Some(worker) = &self.worker {
            let result = match worker.try_recv() {
                Ok(result) => {
                    *flora = result.flora;
                    result.edit
                }
                Err(TryRecvError::Empty) => return Ok(None),
                Err(TryRecvError::Disconnected) => Err("TerrainForge replay worker exited".into()),
            };
            self.worker = None;
            if !matches!(result, Ok(Some(_)))
                && let Some(path) = self.active_journal.take()
            {
                let status = match &result {
                    Ok(_) => json!({"status": "unchanged"}),
                    Err(error) => json!({"status": "rejected", "message": error}),
                };
                if let Err(error) =
                    atomic_receipt(&path.with_extension("terrainforge-status.json"), &status)
                {
                    eprintln!("TerrainForge revision status: {error}");
                }
            }
            return result;
        }
        let now = Instant::now();
        if now < self.next_check {
            return Ok(None);
        }
        self.next_check = now + POLL_PERIOD;
        let queue_stamp = stamp(&self.path.with_extension("terrainforge-queue"));
        if queue_stamp != self.queue_stamp {
            self.pending_revisions = journal_entries(&self.path)?
                .into_iter()
                .filter(|path| {
                    self.last_journal
                        .as_ref()
                        .is_none_or(|previous| path > previous)
                })
                .collect();
            self.queue_stamp = queue_stamp;
        }
        let next = self.pending_revisions.pop_front();
        let watched = match next {
            Some(path) => {
                self.last_journal = Some(path.clone());
                self.active_journal = Some(path.clone());
                path
            }
            None if self.queue_stamp.is_some() => return Ok(None),
            None => {
                let revision = stamp(&self.path);
                if revision.is_none() || revision == self.snapshot_stamp {
                    return Ok(None);
                }
                self.snapshot_stamp = revision;
                self.path.clone()
            }
        };
        let old = self.binding.clone();
        let world = world.clone();
        let mut flora_cache = flora.take();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut edit =
                load_binding(&watched).and_then(|binding| accept_snapshot(&world, &old, binding));
            if let (Ok(Some(accepted)), Some(cache)) = (&mut edit, &mut flora_cache) {
                accepted.prepared = Some(accepted.prepare_display(cache));
            }
            let _ = tx.send(RevisionWorker {
                edit,
                flora: flora_cache,
            });
        });
        self.worker = Some(rx);
        Ok(None)
    }

    pub(super) fn complete(&mut self, edit: AcceptedEdit, display: EditDisplayUpdate) {
        let receipt = review_receipt(&edit, &display);
        self.binding = edit.binding;
        let output = self.path.with_extension("runoff.json");
        let result = atomic_receipt(&output, &receipt);
        if let Some(snapshot) = self.active_journal.take() {
            let archive = snapshot.with_extension("runoff.json");
            if let Err(error) = atomic_receipt(&archive, &receipt) {
                eprintln!("TerrainForge replay archive {}: {error}", archive.display());
            }
        }
        match result {
            Ok(()) => println!(
                "TerrainForge applied {} changed samples and replayed runoff ({})",
                edit.changed_samples,
                output.display()
            ),
            Err(error) => eprintln!("TerrainForge runoff receipt {}: {error}", output.display()),
        }
    }
}

fn initial_world() -> Result<(IslandWorld, TerrainRecipeBinding), String> {
    let (world, binding) = coastal_relief::prepare(IslandWorld::new(ISLAND_SEED))?;
    Ok((world.with_paved_causeway()?.with_habitat_trail()?, binding))
}

fn brush_history(binding: &TerrainRecipeBinding) -> &[TerrainBrushStroke] {
    binding
        .recipe
        .features
        .iter()
        .find_map(|feature| match feature {
            TerrainFeature::GroundSculpt { strokes, .. } => Some(strokes.as_slice()),
            _ => None,
        })
        .unwrap_or_default()
}

fn accept_snapshot(
    before_world: &IslandWorld,
    before: &TerrainRecipeBinding,
    candidate: TerrainRecipeBinding,
) -> Result<Option<AcceptedEdit>, String> {
    if candidate == *before {
        return Ok(None);
    }
    let non_brush = |binding: &TerrainRecipeBinding| {
        let mut recipe = binding.recipe.clone();
        recipe
            .features
            .retain(|feature| !matches!(feature, TerrainFeature::GroundSculpt { .. }));
        recipe
    };
    if candidate.source != before.source
        || candidate.residual_m != before.residual_m
        || non_brush(&candidate) != non_brush(before)
    {
        return Err("Fernbank live TerrainForge requires the original survey, fixed supports and coastal recipe".into());
    }
    let history = brush_history(&candidate);
    let old_history = brush_history(before);
    let reproduced = if history.starts_with(old_history) && history.len() > old_history.len() {
        cook_terrain_brush(before, &history[old_history.len()..])
            .map_err(|error| error.to_string())?
            .binding
            .terrain
    } else {
        // Undo, redo after divergent history, and explicit replacement snapshots.
        cook_terrain_recipe_with_residual(
            &candidate.source,
            &candidate.recipe,
            candidate.residual_m.as_deref(),
        )
        .map_err(|error| error.to_string())?
        .terrain
    };
    if reproduced != candidate.terrain {
        return Err("Fernbank terrain does not match its replayable brush history".into());
    }
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut changed_samples = 0;
    let mut max_delta_m = 0.0_f32;
    let tile = &candidate.terrain;
    for (index, (a, b)) in before
        .terrain
        .heights_m
        .iter()
        .zip(&tile.heights_m)
        .enumerate()
    {
        if a.to_bits() != b.to_bits() {
            let x = index % tile.width as usize;
            let z = index / tile.width as usize;
            let point = Vec2::from_array(tile.origin_xz_m)
                + Vec2::new(x as f32, z as f32) * tile.cell_size_m;
            min = min.min(point);
            max = max.max(point);
            changed_samples += 1;
            max_delta_m = max_delta_m.max((a - b).abs());
        }
    }
    if changed_samples == 0 {
        return Ok(None);
    }
    let world = overlay(before_world.clone(), &candidate)?;
    if !Arc::ptr_eq(
        before_world
            .paved
            .as_ref()
            .ok_or("live survey has no Causeway")?,
        world.paved.as_ref().ok_or("live edit removed Causeway")?,
    ) {
        return Err("TerrainForge replaced the accepted Causeway support".into());
    }
    let probes = protected_probes(before_world);
    for &p in &probes {
        if before_world.terrain_height(p.x, p.y).to_bits()
            != world.terrain_height(p.x, p.y).to_bits()
        {
            return Err(format!(
                "TerrainForge moved protected road or river support at {p}"
            ));
        }
    }
    let start = Instant::now();
    let runoff = replay_pair(before_world, &world, &before.terrain, &candidate)?;
    Ok(Some(AcceptedEdit {
        binding: candidate,
        world,
        bounds: [min.to_array(), max.to_array()],
        changed_samples,
        support_probes: probes.len(),
        max_delta_m,
        runoff,
        replay_ms: start.elapsed().as_secs_f64() * 1000.0,
        prepared: None,
    }))
}

fn review_receipt(edit: &AcceptedEdit, display: &EditDisplayUpdate) -> serde_json::Value {
    json!({
        "changed_samples": edit.changed_samples, "changed_bounds_xz_m": edit.bounds,
        "max_delta_m": edit.max_delta_m, "protected_probes": edit.support_probes,
        "runoff_ms": edit.replay_ms, "display": display, "runoff": edit.runoff,
    })
}

fn save(path: &Path, data: impl AsRef<[u8]>) -> Result<(), String> {
    fs::write(path, data).map_err(|error| format!("{}: {error}", path.display()))
}

fn atomic_receipt(path: &Path, receipt: &serde_json::Value) -> std::io::Result<()> {
    let mut temporary = path.as_os_str().to_os_string();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, receipt.to_string())?;
    fs::rename(temporary, path)
}

fn save_runoff_plot(path: &Path, replays: &[RunoffComparison]) -> Result<f32, String> {
    const PANEL: u32 = 320;
    const GUTTER: u32 = 10;
    let depth_scale = replays
        .iter()
        .flat_map(|pair| [&pair.before, &pair.after])
        .flat_map(|replay| replay.peak_depth_m.iter().copied())
        .fold(0.0_f32, f32::max)
        .max(0.001);
    let mut output = image::RgbImage::from_pixel(
        2 * PANEL + GUTTER,
        (PANEL + GUTTER) * replays.len() as u32 - GUTTER,
        image::Rgb([18, 25, 27]),
    );
    for (row, pair) in replays.iter().enumerate() {
        let [width, height] = pair.grid_size;
        let mut receivers = vec![false; width * height];
        for cell in pair.after.outlets.iter().flat_map(|outlet| &outlet.cells) {
            receivers[cell[1] * width + cell[0]] = true;
        }
        for (col, replay) in [&pair.before, &pair.after].into_iter().enumerate() {
            let scale = PANEL as f32 / width.max(height) as f32;
            let dim_x = (width as f32 * scale).round() as u32;
            let dim_z = (height as f32 * scale).round() as u32;
            let offset_x = col as u32 * (PANEL + GUTTER) + (PANEL - dim_x) / 2;
            let offset_z = row as u32 * (PANEL + GUTTER) + (PANEL - dim_z) / 2;
            for z in 0..dim_z {
                for x in 0..dim_x {
                    let index = (height - 1 - z as usize * height / dim_z as usize) * width
                        + x as usize * width / dim_x as usize;
                    let t = (replay.peak_depth_m[index] / depth_scale)
                        .sqrt()
                        .clamp(0.0, 1.0);
                    let color = if receivers[index] {
                        [220, 194, 123]
                    } else {
                        [26.0 + 94.0 * t, 37.0 + 161.0 * t, 39.0 + 197.0 * t].map(|c| c as u8)
                    };
                    output.put_pixel(offset_x + x, offset_z + z, image::Rgb(color));
                }
            }
        }
    }
    output
        .save(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(depth_scale)
}

fn save_height_delta(
    path: &Path,
    before: &foreplay_ir::road::RoadTerrain,
    after: &foreplay_ir::road::RoadTerrain,
) -> Result<f32, String> {
    let width = before.width as usize;
    let mut min = [before.width, before.height];
    let mut max = [0, 0];
    let mut extent = 0.0_f32;
    for (index, (&a, &b)) in before.heights_m.iter().zip(&after.heights_m).enumerate() {
        if a.to_bits() == b.to_bits() {
            continue;
        }
        let [x, z] = [(index % width) as u32, (index / width) as u32];
        min = [min[0].min(x), min[1].min(z)];
        max = [max[0].max(x), max[1].max(z)];
        extent = extent.max((b - a).abs());
    }
    if extent == 0.0 {
        return Err("height difference image requires at least one changed sample".into());
    }
    let padding = 4;
    min = min.map(|v| v.saturating_sub(padding));
    max = [
        (max[0] + padding).min(before.width - 1),
        (max[1] + padding).min(before.height - 1),
    ];
    let scale = 16;
    let output = image::RgbImage::from_fn(
        (max[0] - min[0] + 1) * scale,
        (max[1] - min[1] + 1) * scale,
        |x, y| {
            let index = (max[1] - y / scale) as usize * width + (min[0] + x / scale) as usize;
            let delta = (after.heights_m[index] - before.heights_m[index]) / extent;
            let color = if delta < 0.0 {
                [86.0, 178.0, 221.0]
            } else {
                [241.0, 169.0, 91.0]
            };
            let dark = [27.0, 38.0, 39.0];
            image::Rgb(std::array::from_fn(|i| {
                (dark[i] + (color[i] - dark[i]) * delta.abs().sqrt()).round() as u8
            }))
        },
    );
    output
        .save(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(extent)
}

pub(super) fn capture_review(directory: &Path, width: u32, height: u32) -> Result<(), String> {
    fs::create_dir_all(directory).map_err(|error| error.to_string())?;
    let (world, mut binding) = initial_world()?;
    let baseline = binding.terrain.clone();
    save(
        &directory.join("fernbank-before.fscn"),
        coastal_relief::to_fscn(&binding)?,
    )?;
    let center = Vec2::new(38.0, -98.0);
    let height_at = |p: Vec2| world.terrain_height(p.x, p.y);
    let eye = Vec2::new(55.0, -123.0);
    let detail_eye = Vec2::new(45.0, -108.0);
    let camera = |eye: Vec2, lift, target: Vec2, lens| CameraFrame {
        eye: Vec3::new(eye.x, height_at(eye) + lift, eye.y),
        target: Vec3::new(target.x, height_at(target), target.y),
        up: Vec3::Y,
        fov_deg: lens,
        near: 0.15,
        far: 1400.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    };
    let cameras = [
        ("bank", camera(eye, 14.0, center, 55.0)),
        ("detail", camera(detail_eye, 3.2, center, 52.0)),
        (
            "singletrack",
            camera(Vec2::new(74.0, -78.0), 8.0, Vec2::new(88.0, -53.0), 51.0),
        ),
        (
            "escarpment",
            camera(Vec2::new(91.0, -45.0), 13.5, Vec2::new(83.0, -3.0), 63.0),
        ),
    ];

    let mut renderer = IslandRenderer::new_headless(width, height)?;
    let mut state = IslandState::from_world_with_live_flora(world, true);
    state.upload_to_renderer(&mut renderer);
    for (name, camera) in &cameras {
        renderer.render_to_png(
            &directory.join(format!("{name}-before.png")),
            camera,
            WeatherPreset::GoldenHour,
            1.5,
            &[],
        )?;
    }
    let strokes = REVIEW_STROKES;
    let mut receipts = Vec::new();
    let mut replays = Vec::new();
    for stroke in strokes {
        let start = Instant::now();
        let cooked = cook_terrain_brush(&binding, &[stroke]).map_err(|error| error.to_string())?;
        let brush_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut edit = accept_snapshot(&state.world, &binding, cooked.binding)?
            .ok_or("Fernbank review stroke did not change accepted terrain")?;
        let display = state.install_live_terrain(&mut renderer, &mut edit);
        let mut receipt = review_receipt(&edit, &display);
        receipt["brush_ms"] = json!(brush_ms);
        receipts.push(receipt);
        replays.push(edit.runoff);
        binding = edit.binding;
    }
    for (name, camera) in &cameras {
        renderer.render_to_png(
            &directory.join(format!("{name}-after.png")),
            camera,
            WeatherPreset::GoldenHour,
            1.5,
            &[],
        )?;
    }
    save(
        &directory.join("fernbank-after.fscn"),
        coastal_relief::to_fscn(&binding)?,
    )?;
    let depth_scale = save_runoff_plot(&directory.join("runoff-pair.png"), &replays)?;
    let delta_scale = save_height_delta(
        &directory.join("height-delta.png"),
        &baseline,
        &binding.terrain,
    )?;
    let report = json!({
        "schema": "foreplay.fernbank-terrain-live/1", "resolution": [width, height],
        "adapter": renderer.adapter_info().name, "backend": format!("{:?}", renderer.adapter_info().backend),
        "source_pitch_m": binding.source.cell_size_m, "source_samples": binding.source.heights_m.len(),
        "strokes": strokes, "edits": receipts, "runoff_plot_max_depth_m": depth_scale,
        "height_plot_max_delta_m": delta_scale,
    });
    save(
        &directory.join("live-terrain-receipt.json"),
        serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
    )?;
    println!(
        "Captured {} accepted terrain revisions in {}",
        receipts.len(),
        directory.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fernbank_processes_every_queued_revision_and_replays_undo() {
        let (mut world, baseline) = initial_world().unwrap();
        let first = cook_terrain_brush(&baseline, &REVIEW_STROKES[..1])
            .unwrap()
            .binding;
        let second = cook_terrain_brush(&first, &REVIEW_STROKES[1..])
            .unwrap()
            .binding;
        assert_ne!(first.terrain, baseline.terrain);
        assert_ne!(second.terrain, first.terrain);
        let key = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temp =
            std::env::temp_dir().join(format!("fernbank-live-queue-{}-{key}", std::process::id()));
        let scene = temp.join("coastal.fscn");
        let queue = scene.with_extension("terrainforge-queue");
        fs::create_dir_all(&queue).unwrap();
        let mut live = LiveTerrain {
            path: scene,
            binding: baseline.clone(),
            last_journal: None,
            active_journal: None,
            queue_stamp: None,
            pending_revisions: VecDeque::new(),
            snapshot_stamp: None,
            next_check: Instant::now(),
            worker: None,
        };
        // Create files out of order. The newest state undoes both intermediate edits.
        for (index, binding) in [(3, &baseline), (2, &second), (1, &first)] {
            save(
                &queue.join(format!("{index:039}.fscn")),
                coastal_relief::to_fscn(binding).unwrap(),
            )
            .unwrap();
        }
        for (offset, expected) in [&first, &second, &baseline].into_iter().enumerate() {
            let deadline = Instant::now() + Duration::from_secs(45);
            let edit = loop {
                if let Some(edit) = live.poll(&world, &mut None).unwrap() {
                    break edit;
                }
                assert!(
                    Instant::now() < deadline,
                    "queued TerrainForge replay timed out"
                );
                std::thread::sleep(Duration::from_millis(10));
            };
            assert_eq!(&edit.binding, expected);
            assert!(edit.runoff.before.rain_m3 > 0.0);
            assert_eq!(edit.runoff.before.rain_m3, edit.runoff.after.rain_m3);
            assert!(edit.support_probes > 100);
            assert!(Arc::ptr_eq(
                world.paved.as_ref().unwrap(),
                edit.world.paved.as_ref().unwrap()
            ));
            let archived = live
                .active_journal
                .take()
                .unwrap()
                .with_extension("runoff.json");
            atomic_receipt(&archived, &json!({"changed_samples": edit.changed_samples})).unwrap();
            live.binding = edit.binding;
            world = edit.world;
            if offset == 0 {
                // An editor may have published a newer revision to the latest path before the player restarts.
                save(&live.path, coastal_relief::to_fscn(&baseline).unwrap()).unwrap();
                (world, live) = LiveTerrain::open(live.path.clone()).unwrap();
                assert_eq!(live.binding, first);
            }
        }
        assert!(live.poll(&world, &mut None).unwrap().is_none());
        fs::remove_dir_all(temp).unwrap();
    }
}
