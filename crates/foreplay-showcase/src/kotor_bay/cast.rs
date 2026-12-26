//! Local SupraSurfer Meshy extras for the bay. Authored placements share the
//! imported rig and textures. Only the actors near the camera are posed.

use crate::{
    kotor_assets::asset_root,
    play::{
        TexturedDraw,
        hero::{
            anim::{Animator, Gait, Held},
            idle::IdleStyle,
            model::ModelBody,
            rig::{Proportions, Skeleton},
        },
        models::{
            CharacterAsset,
            import::{self, Opts},
        },
    },
};
use bevy_math::Vec3;
use foreplay_gameplay::{AnimState, WorldQuery};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, Receiver, SyncSender, TryRecvError},
    },
};

/// Exact, case-sensitive roster in SupraSurfer's `meshy/` folder.
/// Indices are stable so a placement keeps the same local donor identity.
pub const DONORS: [&str; 24] = [
    "Athletic Man Rigged.glb",
    "Casual Woman Rigged.glb",
    "Hawaiian Shirt Man Rig.glb",
    "Man in Suit Rigged.glb",
    "Man_Rigged.glb",
    "Retro Fitness Rigged.glb",
    "Retro Runner Rigged.glb",
    "Rigged Hawaiian Shirt Man.glb",
    "Rigged Man in Hawaiian Tank Top.glb",
    "Rigged Man in Swim Shorts.glb",
    "Rigged Man in Swim Trunks.glb",
    "Rigged Senior Man.glb",
    "Rigged Tropical Shirt Man.glb",
    "Rigged Woman in Swimsuit.glb",
    "RiggedCharacter.glb",
    "SwimmerRigged.glb",
    "T-Pose Woman Rigged.glb",
    "T_Pose_Man_Rigged.glb",
    "Traditional Robed Character Rigged.glb",
    "hawaiian_shirt_man_rigged.glb",
    "summer_girl_rigged.glb",
    "tropical_girl_rigged.glb",
    "woman_rigged_30k.glb",
    "woman_t_pose_rigged.glb",
];

pub const DONOR_COUNT: usize = DONORS.len();
const LOAD_RADIUS_M: f32 = 85.0;
const DRAW_RADIUS_M: f32 = 55.0;
const MAX_VISIBLE: usize = 6;
const MAX_RESIDENT: usize = 8;

/// A surveyed or authored foot anchor. Interior placements use the real
/// finished-floor Y. Yaw is in radians with zero facing +Z.
#[derive(Clone, Copy, Debug)]
pub struct CastPlacement {
    pub donor: usize,
    pub feet: Vec3,
    pub yaw: f32,
}

struct Actor {
    skeleton: Skeleton,
    animator: Animator,
    body: ModelBody,
    last_pose: Option<u64>,
}

impl Actor {
    fn new(asset: Arc<CharacterAsset>, placement: usize) -> Self {
        let skeleton = Skeleton::new(Proportions {
            height: asset.height,
            ..Proportions::andreas()
        });
        let body = ModelBody::new(asset, &skeleton, skeleton.prop.height);
        let mut animator = Animator::new(Gait::NEUTRAL);
        animator.idle = IdleStyle::varied(placement as u32 + 1);
        Self {
            skeleton,
            animator,
            body,
            last_pose: None,
        }
    }

    fn draw(
        &mut self,
        placement: CastPlacement,
        world: &dyn WorldQuery,
        time: f32,
        out: &mut Vec<TexturedDraw>,
    ) {
        // Standing extras share a stable pose between render frames. The
        // source GLBs have one-frame bind clips, so the shared idle pose
        // driver animates the imported clothes, faces and bodies.
        let pose_tick = (time.max(0.0) * 24.0) as u64;
        if self.last_pose != Some(pose_tick) {
            let state = AnimState {
                pos: placement.feet,
                yaw: placement.yaw,
                grounded: true,
                action: -1.0,
                ..AnimState::default()
            };
            let (pose, model) = self.animator.evaluate(&self.skeleton, &state, world, time);
            self.body.update(
                &self.skeleton,
                &pose,
                &state,
                Held::None,
                model,
                time,
                false,
                None,
                world,
                0.0,
            );
            self.last_pose = Some(pose_tick);
        }
        out.extend(self.body.draws.iter().cloned());
    }
}

struct Resident {
    asset: Arc<CharacterAsset>,
    used_at: u64,
}

type Loaded = (usize, Result<Arc<CharacterAsset>, String>);

/// Streams exact local Meshy donors with one import in flight. Construction
/// validates every original, even if the player's starting cell is empty.
pub struct BayCast {
    root: PathBuf,
    placements: Vec<CastPlacement>,
    active: Vec<(usize, Actor)>,
    resident: [Option<Resident>; DONOR_COUNT],
    request: SyncSender<usize>,
    results: Receiver<Loaded>,
    pending: bool,
    frame: u64,
}

impl BayCast {
    pub fn new(placements: Vec<CastPlacement>) -> Result<Self, String> {
        Self::with_root(placements, asset_root().join("characters/meshy"))
    }

    fn with_root(placements: Vec<CastPlacement>, root: PathBuf) -> Result<Self, String> {
        // the people are local models; without them the streets are empty
        let placements = if root.is_dir() { placements } else { Vec::new() };
        let mut covered = [false; DONOR_COUNT];
        for (index, placement) in placements.iter().enumerate() {
            if placement.donor >= DONOR_COUNT
                || !placement.feet.is_finite()
                || !placement.yaw.is_finite()
            {
                return Err(format!("invalid Kotor cast placement {index}"));
            }
            covered[placement.donor] = true;
        }
        for (index, file) in DONORS.iter().enumerate().take(if placements.is_empty() { 0 } else { DONOR_COUNT }) {
            if !covered[index] {
                return Err(format!("Kotor cast is missing a placement for {file}"));
            }
            check_glb(&root.join(file))?;
        }

        let (request, requests) = mpsc::sync_channel(1);
        let (finished, results) = mpsc::sync_channel(1);
        let worker_root = root.clone();
        std::thread::Builder::new()
            .name("kotor-cast-import".into())
            .spawn(move || {
                while let Ok(donor) = requests.recv() {
                    if finished
                        .send((donor, import_donor(&worker_root, donor)))
                        .is_err()
                    {
                        return;
                    }
                }
            })
            .map_err(|error| format!("could not start Kotor cast importer: {error}"))?;
        Ok(Self {
            root,
            placements,
            active: Vec::new(),
            resident: Default::default(),
            request,
            results,
            pending: false,
            frame: 0,
        })
    }

    fn nearest(&self, eye: Vec3) -> Vec<(f32, usize)> {
        let mut nearby: Vec<_> = self
            .placements
            .iter()
            .enumerate()
            .filter_map(|(index, placement)| {
                let d = eye.distance_squared(placement.feet);
                (d <= LOAD_RADIUS_M * LOAD_RADIUS_M).then_some((d, index))
            })
            .collect();
        nearby.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        nearby.truncate(MAX_VISIBLE);
        nearby
    }

    fn admit(&mut self, donor: usize, asset: Arc<CharacterAsset>) {
        if self.resident.iter().flatten().count() == MAX_RESIDENT {
            if let Some((oldest, _)) = self
                .resident
                .iter()
                .enumerate()
                .filter_map(|(index, entry)| Some((index, entry.as_ref()?.used_at)))
                .min_by_key(|(_, last_use)| *last_use)
            {
                self.resident[oldest] = None;
            }
        }
        self.resident[donor] = Some(Resident {
            asset,
            used_at: self.frame,
        });
    }

    /// Prepare the starting cell for deterministic capture. Call this on the
    /// loading screen. Moving the camera thereafter keeps imports off-frame.
    pub fn warm_near(&mut self, eye: Vec3) -> Result<(), String> {
        self.frame += 1;
        let nearby = self.nearest(eye);
        let visible_end =
            nearby.partition_point(|&(distance, _)| distance <= DRAW_RADIUS_M * DRAW_RADIUS_M);
        let visible = &nearby[..visible_end];
        self.active
            .retain(|(index, _)| visible.iter().any(|&(_, keep)| *index == keep));
        self.touch(&nearby);
        if self.pending {
            let (donor, asset) = self
                .results
                .recv()
                .map_err(|_| "Kotor cast importer stopped".to_string())?;
            self.pending = false;
            self.admit(donor, asset?);
        }
        for &(_, index) in visible {
            let donor = self.placements[index].donor;
            if self.resident[donor].is_none() {
                self.admit(donor, import_donor(&self.root, donor)?);
            }
        }
        Ok(())
    }

    fn touch(&mut self, nearby: &[(f32, usize)]) {
        for &(_, index) in nearby {
            if let Some(resident) = &mut self.resident[self.placements[index].donor] {
                resident.used_at = self.frame;
            }
        }
    }

    pub fn draws(
        &mut self,
        eye: Vec3,
        world: &dyn WorldQuery,
        time: f32,
        out: &mut Vec<TexturedDraw>,
    ) -> Result<(), String> {
        self.frame += 1;
        let nearby = self.nearest(eye);
        let visible_end =
            nearby.partition_point(|&(distance, _)| distance <= DRAW_RADIUS_M * DRAW_RADIUS_M);
        let visible = &nearby[..visible_end];
        self.active
            .retain(|(index, _)| visible.iter().any(|&(_, keep)| *index == keep));
        self.touch(&nearby);
        if self.pending {
            match self.results.try_recv() {
                Ok((donor, asset)) => {
                    self.pending = false;
                    self.admit(donor, asset?);
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => return Err("Kotor cast importer stopped".into()),
            }
        }

        for &(_, index) in visible {
            let placement = self.placements[index];
            let Some(resident) = &self.resident[placement.donor] else {
                continue;
            };
            let active_index = self
                .active
                .iter()
                .position(|(active_index, _)| *active_index == index)
                .unwrap_or_else(|| {
                    self.active
                        .push((index, Actor::new(resident.asset.clone(), index)));
                    self.active.len() - 1
                });
            self.active[active_index]
                .1
                .draw(placement, world, time, out);
        }

        if !self.pending {
            if let Some(donor) = nearby
                .iter()
                .map(|&(_, index)| self.placements[index].donor)
                .find(|&donor| self.resident[donor].is_none())
            {
                self.request
                    .send(donor)
                    .map_err(|_| "Kotor cast importer stopped".to_string())?;
                self.pending = true;
            }
        }
        Ok(())
    }
}

fn check_glb(path: &Path) -> Result<(), String> {
    let err = |error| format!("Kotor cast {}: {error}", path.display());
    let mut file = File::open(path).map_err(err)?;
    let mut header = [0_u8; 12];
    file.read_exact(&mut header).map_err(err)?;
    let recorded_len = u64::from(u32::from_le_bytes([
        header[8], header[9], header[10], header[11],
    ]));
    if &header[..8] != b"glTF\x02\0\0\0" || recorded_len != file.metadata().map_err(err)?.len() {
        return Err(format!(
            "Kotor cast {}: invalid or incomplete GLB",
            path.display()
        ));
    }
    Ok(())
}

fn import_donor(root: &Path, donor: usize) -> Result<Arc<CharacterAsset>, String> {
    let path = root.join(DONORS[donor]);
    let model = import::load(
        &path,
        Opts {
            textures: true,
            max_tex: 1024,
        },
    )?;
    if model.parts.iter().any(|part| {
        let material = &model.materials[part.material];
        material.albedo.width().max(material.albedo.height()) <= 4
            || material.normal.is_none()
            || material.metal_rough.is_none()
    }) {
        return Err(format!(
            "Kotor cast {}: incomplete donor textures",
            path.display()
        ));
    }

    let asset = CharacterAsset::from_model(model)
        .filter(|asset| {
            asset.height.is_finite()
                && asset.height > 0.5
                && asset
                    .model
                    .parts
                    .iter()
                    .any(|part| !part.weights.is_empty())
        })
        .ok_or_else(|| format!("Kotor cast {}: no usable imported skin", path.display()))?;
    Ok(Arc::new(asset))
}
