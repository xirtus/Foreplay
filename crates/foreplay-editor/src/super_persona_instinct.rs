// SPDX-License-Identifier: GPL-3.0-only

//! Instinct `.fipack` (`FPACK01` / `FPACK02`) multi-bus router, core/face neural
//! model host, posed-tip derivation, and background folder trainer for Super
//! Persona Studio.
//!
//! Loads any `.fipack` pack, retains and hashes both `core` (`FPINST01`) and
//! `face` (`FPFACE01`) weights with real FNV-1a 64-bit digests, exposes every
//! OSC/MIDI bus (`/rig/biped/core`, `/rig/biped/face`, `/rig/biped/aux`,
//! `/rig/biped/anatomy`, `/rig/quadruped`, `/rig/arachnid`, etc.) with per-bus
//! enable/mute toggles, and routes strictly through checked APIs so
//! [`RigError::ClassMismatch`] prevents cross-class signals and
//! `/rig/biped/anatomy` stays silent unless the anatomy plugin is enabled.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use bevy_math::{Mat3, Quat, Vec3};
use foreplay_motion::face_instinct::{
    FACE_MUSCLE_CHANNELS, FaceContext, FaceInstinct, FaceMuscleState,
};
use foreplay_motion::instinct::{Instinct, JOINTS as CORE_JOINTS, SkeletonJointMap};
use foreplay_motion::pack::{InstinctPack, PackMetadata, fnv1a_64};
use foreplay_motion::rig_instinct::{InstinctBus, RigClass, RigError, RigInstinct};
use foreplay_rehearsal::pack::{
    PackConfig, PackOutput, PipelineProgress, ScanOptions, default_pack_dir, scan_and_fit,
    train_and_export,
};

/// Canonical OSC namespace for the core humanoid body bus (`FPINST01`).
pub const CORE_BUS_NAMESPACE: &str = "/rig/biped/core";

/// Canonical OSC namespace for the facial-muscle bus (`FPFACE01`).
pub const FACE_BUS_NAMESPACE: &str = "/rig/biped/face";

/// Canonical OSC namespace for the separate pelvic/anatomy bus.
pub const ANATOMY_BUS_NAMESPACE: &str = "/rig/biped/anatomy";

/// Read-only descriptor for one bus in the loaded `.fipack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstinctBusEntry {
    pub namespace: String,
    pub rig_class: RigClass,
    pub schema_hash: u64,
    pub channel_count: usize,
    pub muted: bool,
    pub is_core_v1: bool,
}

enum TrainWorkerEvent {
    Progress(PipelineProgress),
    Done(Result<PackOutput, String>),
}

struct FolderTrainJob {
    rx: mpsc::Receiver<TrainWorkerEvent>,
    cancel: Arc<AtomicBool>,
}

impl std::fmt::Debug for FolderTrainJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FolderTrainJob")
            .field("cancelled", &self.cancel.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// Standing anatomical biped root + 5 tip positions `[LeftHand, RightHand,
/// LeftFoot, RightFoot, Head]` used when no preview mesh is loaded yet.
#[must_use]
pub fn standing_biped_root_and_tips() -> ((Vec3, Quat), [Vec3; 5]) {
    (
        (Vec3::new(0.0, 0.92, 0.0), Quat::IDENTITY),
        [
            Vec3::new(0.42, 0.88, 0.05),
            Vec3::new(-0.42, 0.88, 0.05),
            Vec3::new(0.10, 0.02, 0.04),
            Vec3::new(-0.10, 0.02, 0.04),
            Vec3::new(0.0, 1.66, 0.02),
        ],
    )
}

/// Derives real posed `(hips_pos, hips_rot)` and the 5 `foreplay_motion::instinct::TIPS`
/// `[LeftHand, RightHand, LeftFoot, RightFoot, Head]` from a deformed Y-up,
/// `+Z`-forward biped mesh. Falls back to [`standing_biped_root_and_tips`] when
/// `vertices` is empty or degenerate.
#[must_use]
pub fn derive_posed_root_and_tips(vertices: &[Vec3]) -> ((Vec3, Quat), [Vec3; 5]) {
    if vertices.len() < 16 {
        return standing_biped_root_and_tips();
    }
    let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
    for p in vertices {
        if p.is_finite() {
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
    }
    let h = max_y - min_y;
    if !h.is_finite() || h < 0.3 {
        return standing_biped_root_and_tips();
    }

    let avg_or = |sum: Vec3, count: usize, fallback: Vec3| -> Vec3 {
        if count > 0 {
            let v = sum / count as f32;
            if v.is_finite() { v } else { fallback }
        } else {
            fallback
        }
    };

    // Pass 1: hips, head, and lateral hand bounds.
    let mut hip_sum = Vec3::ZERO;
    let mut hip_n = 0usize;
    let mut head_sum = Vec3::ZERO;
    let mut head_n = 0usize;
    let mut arm_min_x = f32::MAX;
    let mut arm_max_x = f32::MIN;
    for &p in vertices {
        if !p.is_finite() {
            continue;
        }
        let yn = (p.y - min_y) / h;
        if (0.45..=0.56).contains(&yn) && p.x.abs() <= 0.16 * h {
            hip_sum += p;
            hip_n += 1;
        }
        if yn >= 0.90 {
            head_sum += p;
            head_n += 1;
        }
        if (0.25..=0.85).contains(&yn) {
            arm_min_x = arm_min_x.min(p.x);
            arm_max_x = arm_max_x.max(p.x);
        }
    }

    let hips_pos = avg_or(hip_sum, hip_n, Vec3::new(0.0, min_y + 0.52 * h, 0.0));
    let head_pos = avg_or(head_sum, head_n, Vec3::new(hips_pos.x, min_y + 0.95 * h, hips_pos.z));
    let hand_band = 0.06 * h;

    // Pass 2: left/right hands (+X is character's left in Y-up, +Z-forward) and feet.
    let mut lh_sum = Vec3::ZERO;
    let mut lh_n = 0usize;
    let mut rh_sum = Vec3::ZERO;
    let mut rh_n = 0usize;
    let mut lf_sum = Vec3::ZERO;
    let mut lf_n = 0usize;
    let mut rf_sum = Vec3::ZERO;
    let mut rf_n = 0usize;
    for &p in vertices {
        if !p.is_finite() {
            continue;
        }
        let yn = (p.y - min_y) / h;
        if yn <= 0.08 {
            if p.x >= hips_pos.x {
                lf_sum += p;
                lf_n += 1;
            } else {
                rf_sum += p;
                rf_n += 1;
            }
        }
        if (0.25..=0.85).contains(&yn) {
            if arm_max_x.is_finite() && p.x >= arm_max_x - hand_band {
                lh_sum += p;
                lh_n += 1;
            }
            if arm_min_x.is_finite() && p.x <= arm_min_x + hand_band {
                rh_sum += p;
                rh_n += 1;
            }
        }
    }

    let left_hand = avg_or(lh_sum, lh_n, hips_pos + Vec3::new(0.24 * h, -0.02 * h, 0.02 * h));
    let right_hand = avg_or(rh_sum, rh_n, hips_pos + Vec3::new(-0.24 * h, -0.02 * h, 0.02 * h));
    let left_foot = avg_or(lf_sum, lf_n, Vec3::new(hips_pos.x + 0.06 * h, min_y + 0.01 * h, hips_pos.z));
    let right_foot = avg_or(rf_sum, rf_n, Vec3::new(hips_pos.x - 0.06 * h, min_y + 0.01 * h, hips_pos.z));

    let up = (head_pos - hips_pos).normalize_or(Vec3::Y);
    let lateral = (left_foot - right_foot).normalize_or(Vec3::X);
    let fwd = lateral.cross(up).normalize_or(Vec3::Z);
    let left = up.cross(fwd).normalize_or(Vec3::X);
    let hips_rot = Quat::from_mat3(&Mat3::from_cols(left, up, fwd)).normalize();

    (
        (hips_pos, hips_rot),
        [left_hand, right_hand, left_foot, right_foot, head_pos],
    )
}

/// Studio state managing a loaded `.fipack` (`FPACK01` or `FPACK02`), retained
/// `core` (`FPINST01`) and `face` (`FPFACE01`) neural weights, its isolated
/// [`InstinctBus`] router, and an optional background folder-training job.
#[derive(Clone, Debug, Default)]
pub struct SuperPersonaInstinctState {
    pub pack_path_input: String,
    pub metadata: Option<PackMetadata>,
    pub has_core_v1: bool,
    core: Option<Instinct>,
    core_hash: u64,
    face: Option<FaceInstinct>,
    face_hash: u64,
    pub router: InstinctBus,
    pub anatomy_plugin_enabled: bool,
    pub last_status: Option<String>,
    pub last_error: Option<String>,
    /// Folder path input for 1-click in-Studio `.fipack` training.
    pub train_folder_input: String,
    /// Pack name input for 1-click in-Studio `.fipack` training.
    pub train_pack_name_input: String,
    /// Progress fraction (`0.0..=1.0`) of the active background training job.
    pub train_progress: f32,
    /// Latest human-readable status from background folder training.
    pub train_status: Option<String>,
    /// Whether a background folder-training job is currently running.
    pub train_running: bool,
    train_job: Option<Arc<Mutex<FolderTrainJob>>>,
}

impl SuperPersonaInstinctState {
    /// Loads a `.fipack` (`FPACK01` or `FPACK02`) from disk.
    pub fn load_path(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let path_ref = path.as_ref();
        let pack = InstinctPack::load(path_ref)
            .map_err(|err| format!("failed to load '{}': {err}", path_ref.display()))?;
        self.pack_path_input = path_ref.display().to_string();
        self.install_pack(pack);
        Ok(())
    }

    /// Loads a `.fipack` (`FPACK01` or `FPACK02`) from raw bytes.
    pub fn load_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let pack = InstinctPack::from_bytes(bytes)
            .map_err(|err| format!("invalid .fipack bytes: {err}"))?;
        self.install_pack(pack);
        Ok(())
    }

    fn install_pack(&mut self, pack: InstinctPack) {
        let mut router = pack.router();
        let (metadata, core, _buses, face) = pack.into_all_parts();
        let core_hash = core
            .as_ref()
            .map_or(0, |net| fnv1a_64(&net.to_bytes()));
        let face_hash = face
            .as_ref()
            .map_or(0, |net| fnv1a_64(&net.to_bytes()));
        let has_core_v1 = core.is_some();
        let has_face = face.is_some();
        // Safety gate: `/rig/biped/anatomy` stays silent unless anatomy plugin is enabled.
        if !self.anatomy_plugin_enabled && router.get(ANATOMY_BUS_NAMESPACE).is_some() {
            router.set_muted(ANATOMY_BUS_NAMESPACE, true);
        }
        let bus_count = router.buses().len() + usize::from(has_core_v1) + usize::from(has_face);
        self.metadata = Some(metadata);
        self.has_core_v1 = has_core_v1;
        self.core = core;
        self.core_hash = core_hash;
        self.face = face;
        self.face_hash = face_hash;
        self.router = router;
        self.last_error = None;
        self.last_status = Some(format!(
            "Loaded .fipack ({bus_count} bus(es), core={has_core_v1}, face={has_face}, anatomy_plugin={})",
            self.anatomy_plugin_enabled
        ));
    }

    /// Returns `true` when a real `FPINST01` core humanoid network is retained.
    #[must_use]
    pub fn has_core_instinct(&self) -> bool {
        self.core.is_some()
    }

    /// Borrowed view of the retained `FPINST01` core humanoid controller.
    #[must_use]
    pub fn core_instinct(&self) -> Option<&Instinct> {
        self.core.as_ref()
    }

    /// Real FNV-1a 64-bit hash of the retained `FPINST01` payload (`0` only when unloaded).
    #[must_use]
    pub fn core_hash(&self) -> u64 {
        self.core_hash
    }

    /// Borrowed view of the retained `FPFACE01` facial-muscle controller.
    #[must_use]
    pub fn face_instinct(&self) -> Option<&FaceInstinct> {
        self.face.as_ref()
    }

    /// Real FNV-1a 64-bit hash of the retained `FPFACE01` payload (`0` only when unloaded).
    #[must_use]
    pub fn face_hash(&self) -> u64 {
        self.face_hash
    }

    /// Enables or disables the anatomy plugin, automatically muting
    /// `/rig/biped/anatomy` whenever disabled.
    pub fn set_anatomy_plugin_enabled(&mut self, enabled: bool) {
        self.anatomy_plugin_enabled = enabled;
        if self.router.get(ANATOMY_BUS_NAMESPACE).is_some() {
            self.router.set_muted(ANATOMY_BUS_NAMESPACE, !enabled);
        }
    }

    /// Sets mute state for `namespace`. Refuses to unmute `/rig/biped/anatomy`
    /// while `anatomy_plugin_enabled` is `false`.
    pub fn set_bus_muted(&mut self, namespace: &str, muted: bool) -> Result<(), String> {
        if namespace == ANATOMY_BUS_NAMESPACE && !muted && !self.anatomy_plugin_enabled {
            let msg = "cannot unmute /rig/biped/anatomy while anatomy plugin is disabled".to_string();
            self.last_error = Some(msg.clone());
            return Err(msg);
        }
        self.router.set_muted(namespace, muted);
        self.last_error = None;
        Ok(())
    }

    /// Returns all retained buses in the loaded `.fipack` in display order,
    /// using real FNV-1a hashes for `core` and `face` and schema hashes for
    /// `FPINST02` buses.
    #[must_use]
    pub fn bus_entries(&self) -> Vec<InstinctBusEntry> {
        let mut out = Vec::new();
        if self.core.is_some() {
            out.push(InstinctBusEntry {
                namespace: CORE_BUS_NAMESPACE.to_string(),
                rig_class: RigClass::BipedCore,
                schema_hash: self.core_hash,
                channel_count: CORE_JOINTS.len(),
                muted: self.router.is_muted(CORE_BUS_NAMESPACE),
                is_core_v1: true,
            });
        }
        if self.face.is_some() {
            out.push(InstinctBusEntry {
                namespace: FACE_BUS_NAMESPACE.to_string(),
                rig_class: RigClass::BipedFace,
                schema_hash: self.face_hash,
                channel_count: FACE_MUSCLE_CHANNELS,
                muted: self.router.is_muted(FACE_BUS_NAMESPACE),
                is_core_v1: false,
            });
        }
        for bus in self.router.buses() {
            let ns = bus.namespace().to_string();
            let muted = self.router.is_muted(&ns)
                || (ns == ANATOMY_BUS_NAMESPACE && !self.anatomy_plugin_enabled);
            out.push(InstinctBusEntry {
                namespace: ns,
                rig_class: bus.rig_class().clone(),
                schema_hash: bus.schema_hash(),
                channel_count: bus.schema.channels.len(),
                muted,
                is_core_v1: false,
            });
        }
        out
    }

    /// Zero-alloc class-checked evaluation of the retained `FPINST01` core
    /// controller via [`Instinct::answer_into`].
    pub fn answer_core_into(
        &self,
        target_class: &RigClass,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<usize, RigError> {
        if target_class != &RigClass::BipedCore {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedCore,
                got: target_class.clone(),
            });
        }
        if self.router.is_muted(CORE_BUS_NAMESPACE) {
            return Err(RigError::BusMuted(CORE_BUS_NAMESPACE.to_string()));
        }
        let core = self
            .core
            .as_ref()
            .ok_or_else(|| RigError::BusNotFound(CORE_BUS_NAMESPACE.to_string()))?;
        let n = core.answer_into(input, out);
        if n == 0 {
            return Err(RigError::InvalidNetwork);
        }
        Ok(n)
    }

    /// Zero-alloc class-checked skeletal pose evaluation via [`Instinct::pose_into`].
    pub fn pose_core_into(
        &self,
        target_class: &RigClass,
        hips: (Vec3, Quat),
        tips: [Vec3; 5],
        map: &SkeletonJointMap,
        rot: &mut [Quat],
    ) -> Result<(), RigError> {
        if target_class != &RigClass::BipedCore {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedCore,
                got: target_class.clone(),
            });
        }
        if self.router.is_muted(CORE_BUS_NAMESPACE) {
            return Err(RigError::BusMuted(CORE_BUS_NAMESPACE.to_string()));
        }
        let core = self
            .core
            .as_ref()
            .ok_or_else(|| RigError::BusNotFound(CORE_BUS_NAMESPACE.to_string()))?;
        core.pose_into(hips, tips, map, rot);
        Ok(())
    }

    /// Class-checked temporal step of the retained `FPFACE01` controller via
    /// [`FaceInstinct::step_checked`].
    pub fn step_face_checked(
        &self,
        target_class: &RigClass,
        ctx: &FaceContext,
        state: &mut FaceMuscleState,
        dt: f32,
    ) -> Result<(), RigError> {
        if target_class != &RigClass::BipedFace {
            return Err(RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: target_class.clone(),
            });
        }
        if self.router.is_muted(FACE_BUS_NAMESPACE) {
            return Err(RigError::BusMuted(FACE_BUS_NAMESPACE.to_string()));
        }
        let face = self
            .face
            .as_ref()
            .ok_or_else(|| RigError::BusNotFound(FACE_BUS_NAMESPACE.to_string()))?;
        face.step_checked(target_class, ctx, state, dt)
    }

    /// Zero-alloc class-checked raw prediction into `out` for any `FPINST02`
    /// bus, enforcing [`RigError::ClassMismatch`] and anatomy plugin isolation.
    pub fn predict_bus_checked_into(
        &self,
        namespace: &str,
        target_class: &RigClass,
        root: (Vec3, Quat),
        tips: &[Vec3],
        out: &mut [f32],
    ) -> Result<usize, RigError> {
        if namespace == ANATOMY_BUS_NAMESPACE && !self.anatomy_plugin_enabled {
            return Err(RigError::BusMuted(namespace.to_string()));
        }
        let bus: &RigInstinct = self.router.route_checked(namespace, target_class, None)?;
        bus.predict_checked_into(target_class, root, tips, out)
    }

    /// Routes and predicts a single bus strictly through [`InstinctBus::route_checked`]
    /// and [`RigInstinct::predict_checked`], enforcing [`RigError::ClassMismatch`]
    /// and anatomy plugin isolation.
    pub fn predict_bus_checked(
        &self,
        namespace: &str,
        target_class: &RigClass,
        root: (Vec3, Quat),
        tips: &[Vec3],
    ) -> Result<Vec<(Quat, Option<Vec3>)>, RigError> {
        if namespace == ANATOMY_BUS_NAMESPACE && !self.anatomy_plugin_enabled {
            return Err(RigError::BusMuted(namespace.to_string()));
        }
        let bus: &RigInstinct = self.router.route_checked(namespace, target_class, None)?;
        bus.predict_checked(target_class, root, tips)
    }

    /// Starts non-blocking background training of a `.fipack` from `dir` into
    /// `default_pack_dir(pack_name)` using `foreplay_rehearsal::pack::{scan_and_fit, train_and_export}`.
    /// Call [`Self::poll_folder_training`] each frame to track progress and
    /// auto-mount the exported pack on completion.
    pub fn start_folder_training(
        &mut self,
        dir: impl AsRef<Path>,
        pack_name: &str,
        seed: Option<u64>,
    ) -> Result<(), String> {
        let trimmed_name = if pack_name.trim().is_empty() {
            "Studio Instinct Pack"
        } else {
            pack_name.trim()
        };
        let out_dir = default_pack_dir(trimmed_name);
        self.start_folder_training_with_out_dir(dir, out_dir, trimmed_name, 0.1, 64, seed)
    }

    /// Same as [`Self::start_folder_training`] with explicit output directory
    /// (must lie outside any git repository), training budget (`minutes`), and
    /// `hidden_width`.
    pub fn start_folder_training_with_out_dir(
        &mut self,
        dir: impl AsRef<Path>,
        out_dir: impl AsRef<Path>,
        pack_name: &str,
        minutes: f32,
        hidden_width: usize,
        seed: Option<u64>,
    ) -> Result<(), String> {
        if self.train_running {
            return Err("folder training is already running".to_string());
        }
        let dir_buf = dir.as_ref().to_path_buf();
        if !dir_buf.is_dir() {
            let msg = format!("training folder '{}' does not exist or is not a directory", dir_buf.display());
            self.last_error = Some(msg.clone());
            self.train_status = Some(msg.clone());
            return Err(msg);
        }
        let name = if pack_name.trim().is_empty() {
            "Studio Instinct Pack".to_string()
        } else {
            pack_name.trim().to_string()
        };
        let out_buf = out_dir.as_ref().to_path_buf();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.train_folder_input = dir_buf.display().to_string();
        self.train_pack_name_input = name.clone();
        self.train_progress = 0.02;
        self.train_running = true;
        self.train_status = Some(format!("Scanning {}...", dir_buf.display()));
        self.last_error = None;
        self.train_job = Some(Arc::new(Mutex::new(FolderTrainJob { rx, cancel })));

        thread::spawn(move || {
            let tx_scan = tx.clone();
            let scan_res = scan_and_fit(&[dir_buf], &ScanOptions::default(), move |p| {
                let _ = tx_scan.send(TrainWorkerEvent::Progress(p));
            });
            let scan = match scan_res {
                Ok(scan) => scan,
                Err(err) => {
                    let _ = tx.send(TrainWorkerEvent::Done(Err(err)));
                    return;
                }
            };
            if scan.trainable_count() == 0 {
                let _ = tx.send(TrainWorkerEvent::Done(Err(
                    "no trainable animation clips found in folder".to_string(),
                )));
                return;
            }
            let selected = scan.default_selection();
            let config = PackConfig {
                name,
                out_dir: out_buf,
                minutes,
                size: hidden_width,
                seed,
                ..PackConfig::default()
            };
            let tx_train = tx.clone();
            let result = train_and_export(
                &scan,
                &selected,
                &config,
                Some(&worker_cancel),
                move |p| {
                    let _ = tx_train.send(TrainWorkerEvent::Progress(p));
                },
            );
            let _ = tx.send(TrainWorkerEvent::Done(result));
        });
        Ok(())
    }

    /// Requests cancellation of an active background folder-training job.
    pub fn cancel_folder_training(&mut self) {
        if let Some(job_arc) = &self.train_job
            && let Ok(job) = job_arc.lock()
        {
            job.cancel.store(true, Ordering::Relaxed);
            self.train_status = Some("Cancelling training...".to_string());
        }
    }

    /// Polls background folder training without blocking. Auto-mounts the
    /// trained `.fipack` via `install_pack` on completion.
    pub fn poll_folder_training(&mut self) -> Option<Result<PathBuf, String>> {
        let job_arc = self.train_job.clone()?;
        let mut completed: Option<Result<PackOutput, String>> = None;
        let mut disconnected = false;
        if let Ok(job) = job_arc.lock() {
            loop {
                match job.rx.try_recv() {
                    Ok(TrainWorkerEvent::Progress(p)) => {
                        self.train_progress = p.fraction.clamp(0.0, 1.0);
                        self.train_status = Some(p.message);
                    }
                    Ok(TrainWorkerEvent::Done(res)) => {
                        completed = Some(res);
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if let Some(res) = completed {
            self.train_running = false;
            self.train_job = None;
            return match res {
                Ok(output) => {
                    let pack_path = output.pack_path;
                    self.train_progress = 1.0;
                    self.pack_path_input = pack_path.display().to_string();
                    self.install_pack(output.pack);
                    self.train_status = Some(format!(
                        "Trained & mounted {}",
                        pack_path.display()
                    ));
                    Some(Ok(pack_path))
                }
                Err(err) => {
                    self.last_error = Some(err.clone());
                    self.train_status = Some(format!("Training failed: {err}"));
                    Some(Err(err))
                }
            };
        }
        if disconnected && self.train_running {
            self.train_running = false;
            self.train_job = None;
            let err = "training worker exited unexpectedly".to_string();
            self.last_error = Some(err.clone());
            self.train_status = Some(err.clone());
            return Some(Err(err));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::instinct::{IN as CORE_IN, OUT as CORE_OUT};
    use foreplay_motion::pack::{PackLicense, PackMetadata};
    use foreplay_motion::rig_instinct::{RigChannel, RigInstinct, RigSchema};
    use foreplay_motion::skeleton::Skeleton;

    fn make_core_instinct() -> Instinct {
        let hidden = 16usize;
        let w1: Vec<f32> = (0..hidden * CORE_IN)
            .map(|i| ((i as f32) * 0.017).sin() * 0.15)
            .collect();
        let b1 = vec![0.05; hidden];
        let w2: Vec<f32> = (0..CORE_OUT * hidden)
            .map(|i| ((i as f32) * 0.013).cos() * 0.12)
            .collect();
        let b2 = vec![0.0; CORE_OUT];
        Instinct {
            mean: [0.0; CORE_IN],
            scale: [1.0; CORE_IN],
            sizes: vec![CORE_IN, hidden, CORE_OUT],
            layers: vec![(w1, b1), (w2, b2)],
            sources: "open core test".into(),
        }
    }

    fn make_bus(class: RigClass, bone: &str) -> RigInstinct {
        let ch = RigChannel::new(
            &class,
            bone.into(),
            "root".into(),
            false,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        );
        let schema = RigSchema::new(class, "root".into(), 1.0, vec!["tip".into()], vec![ch]);
        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        RigInstinct {
            schema,
            mean: vec![0.0; in_dim],
            scale: vec![1.0; in_dim],
            sizes: vec![in_dim, out_dim],
            layers: vec![(vec![0.0; in_dim * out_dim], vec![0.0; out_dim])],
            sources: "open test".into(),
        }
    }

    #[test]
    fn fpack02_retains_executes_core_and_face_with_nonzero_hashes_and_bus_isolation() {
        let core = make_core_instinct();
        let face = FaceInstinct::train_from_samples(&[], 0, 7, "test-face-bus");
        let buses = vec![
            make_bus(RigClass::BipedAux, "hair_root"),
            make_bus(RigClass::BipedAnatomy, "pelvis_tissue"),
            make_bus(RigClass::Quadruped, "tail_01"),
            make_bus(RigClass::Arachnid, "leg_fl_1"),
        ];
        let meta = PackMetadata {
            name: "multi-rig-test".into(),
            license: PackLicense::Open.as_str().into(),
            author: "test".into(),
            rig_mode: "multi-bus".into(),
            ..PackMetadata::default()
        };
        let pack = InstinctPack::new_multi_bus(meta, Some(core), buses).with_face(face);
        let bytes = pack.to_bytes();

        let mut state = SuperPersonaInstinctState::default();
        state.load_bytes(&bytes).expect("load FPACK02");

        // Core and face weights are genuinely retained with real non-zero FNV-1a hashes.
        assert!(state.has_core_instinct());
        assert!(state.core_instinct().is_some());
        assert!(state.face_instinct().is_some());
        assert_ne!(state.core_hash(), 0);
        assert_ne!(state.face_hash(), 0);

        let entries = state.bus_entries();
        assert_eq!(entries.len(), 6);
        let core_entry = entries.iter().find(|e| e.namespace == CORE_BUS_NAMESPACE).unwrap();
        assert_eq!(core_entry.schema_hash, state.core_hash());
        assert_ne!(core_entry.schema_hash, 0);
        let face_entry = entries.iter().find(|e| e.namespace == FACE_BUS_NAMESPACE).unwrap();
        assert_eq!(face_entry.schema_hash, state.face_hash());
        assert_eq!(face_entry.channel_count, FACE_MUSCLE_CHANNELS);

        // Execute core via zero-alloc answer_into & pose_into.
        let ((hips_pos, hips_rot), tips) = standing_biped_root_and_tips();
        let mut core_out = [0.0f32; CORE_OUT];
        let input = foreplay_motion::instinct::ask((hips_pos, hips_rot), tips);
        let n = state
            .answer_core_into(&RigClass::BipedCore, &input, &mut core_out)
            .expect("core answer_into");
        assert_eq!(n, CORE_OUT);
        assert!(core_out.iter().any(|&v| v.abs() > 1e-6));
        assert!(matches!(
            state.answer_core_into(&RigClass::Quadruped, &input, &mut core_out),
            Err(RigError::ClassMismatch { .. })
        ));

        let sk = Skeleton {
            names: CORE_JOINTS.iter().map(|s| (*s).to_string()).collect(),
            parents: (0..CORE_JOINTS.len())
                .map(|i| (i > 0).then_some(i - 1))
                .collect(),
            offsets: vec![Vec3::new(0.0, 0.1, 0.0); CORE_JOINTS.len()],
        };
        let map = SkeletonJointMap::build(&sk);
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        state
            .pose_core_into(&RigClass::BipedCore, (hips_pos, hips_rot), tips, &map, &mut rot)
            .expect("core pose_into");

        // Execute face via FaceInstinct::step_checked.
        let mut face_state = FaceMuscleState::neutral();
        let ctx = FaceContext {
            fear: 0.8,
            heart_norm: 0.9,
            ..FaceContext::default()
        };
        assert!(matches!(
            state.step_face_checked(&RigClass::BipedAux, &ctx, &mut face_state, 0.1),
            Err(RigError::ClassMismatch { .. })
        ));
        state
            .step_face_checked(&RigClass::BipedFace, &ctx, &mut face_state, 0.1)
            .expect("face step_checked");

        // `/rig/biped/anatomy` stays silent while `anatomy_plugin_enabled == false`.
        let anat_err = state
            .predict_bus_checked(
                ANATOMY_BUS_NAMESPACE,
                &RigClass::BipedAnatomy,
                (hips_pos, hips_rot),
                &tips[..1],
            )
            .unwrap_err();
        assert!(matches!(anat_err, RigError::BusMuted(_)));
        assert!(state.set_bus_muted(ANATOMY_BUS_NAMESPACE, false).is_err());

        // Cross-class routing returns `RigError::ClassMismatch`.
        let mismatch = state
            .predict_bus_checked(
                "/rig/quadruped",
                &RigClass::BipedAux,
                (hips_pos, hips_rot),
                &tips[..1],
            )
            .unwrap_err();
        assert!(matches!(mismatch, RigError::ClassMismatch { .. }));

        // Zero-alloc predict_bus_checked_into succeeds on matching class.
        let mut raw_aux = [0.0f32; 16];
        let written = state
            .predict_bus_checked_into(
                "/rig/biped/aux",
                &RigClass::BipedAux,
                (hips_pos, hips_rot),
                &tips[..1],
                &mut raw_aux,
            )
            .expect("aux predict_checked_into");
        assert!(written > 0);

        // Enabling anatomy plugin unmutes `/rig/biped/anatomy` and allows checked routing.
        state.set_anatomy_plugin_enabled(true);
        let anat_ok = state
            .predict_bus_checked(
                ANATOMY_BUS_NAMESPACE,
                &RigClass::BipedAnatomy,
                (hips_pos, hips_rot),
                &tips[..1],
            )
            .expect("anatomy bus routes when plugin enabled");
        assert_eq!(anat_ok.len(), 1);
    }

    #[test]
    fn derive_posed_root_and_tips_extracts_anatomical_extremities() {
        let mut verts = Vec::new();
        for iy in 0..=20 {
            let y = iy as f32 * 0.09; // 0.0 .. 1.80
            verts.push(Vec3::new(-0.08, y, 0.0));
            verts.push(Vec3::new(0.08, y, 0.0));
        }
        verts.push(Vec3::new(0.55, 1.05, 0.12)); // LeftHand (+X)
        verts.push(Vec3::new(-0.55, 1.05, 0.12)); // RightHand (-X)
        let ((hips, rot), tips) = derive_posed_root_and_tips(&verts);
        assert!(hips.y > 0.75 && hips.y < 1.05);
        assert!(rot.is_finite());
        assert!(tips[0].x > 0.45); // LeftHand
        assert!(tips[1].x < -0.45); // RightHand
        assert!(tips[2].y < 0.2 && tips[3].y < 0.2); // Feet
        assert!(tips[4].y > 1.6); // Head
    }

    #[test]
    fn folder_training_reports_clean_error_on_missing_and_empty_dirs() {
        let mut state = SuperPersonaInstinctState::default();
        let missing = std::env::temp_dir().join("foreplay-missing-instinct-dir-nonexistent");
        assert!(state.start_folder_training(&missing, "missing-pack", Some(42)).is_err());

        let empty = std::env::temp_dir().join(format!(
            "foreplay-empty-instinct-dir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&empty);
        std::fs::create_dir_all(&empty).unwrap();
        let out_dir = std::env::temp_dir().join(format!(
            "foreplay-empty-instinct-out-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&out_dir);
        state
            .start_folder_training_with_out_dir(&empty, &out_dir, "empty-pack", 0.05, 16, Some(42))
            .expect("spawn empty folder scan");
        let mut final_res = None;
        for _ in 0..1000 {
            if let Some(res) = state.poll_folder_training() {
                final_res = Some(res);
                break;
            }
            thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = std::fs::remove_dir_all(&empty);
        let _ = std::fs::remove_dir_all(&out_dir);
        assert!(
            matches!(final_res, Some(Err(_))),
            "unexpected final_res={final_res:?}, status={:?}, last_error={:?}",
            state.train_status,
            state.last_error
        );
        assert!(!state.train_running);
    }
}
