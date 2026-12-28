// SPDX-License-Identifier: MPL-2.0
use super::facewarp::{FaceWarp, Metrics as FaceMetrics};
use super::v5::V5;
use bevy_math::{Vec3, Vec3Swizzles};
use foreplay_anatomy::pose::{
    Affine, PoseSpec, ProtocolPose, affine_point, bone_index, protocol_activation, protocol_pose,
    skinning_matrices,
};
use foreplay_anatomy::rigged::fit_dna;
use foreplay_anatomy::{AnatomyAsset, AnatomyDna, generate_anatomy};
use foreplay_motion::face_instinct::FaceInstinct;
use foreplay_people::FaceMuscles;
use foreplay_people::inner_body::{BodyScan, Tissue};
use foreplay_people::inner_rig::InnerRig;
use foreplay_people::{LooseGarment, Person, Piece};
use foreplay_persona::face_cast::{CAST_SETS, cast_person};
use foreplay_player::living_runtime::LivingPlayerActor;
use foreplay_render::anatomy::{
    AnatomySchedule, GennyCharacter, GennyConfig, MeshSmoother, SkinEmbedding,
};
use std::path::Path;
use std::time::Instant;

use super::draw::{Mesh, Vertex};
use super::seat::{self, ContactMetrics, Seat};
pub const DT: f32 = 1.0 / 60.0;
pub const WARMUP: u32 = 20;
pub const DESCENT: u32 = 60;
pub const HOLD: u32 = 20;
pub const FRAMES: u32 = WARMUP + DESCENT * 2 + HOLD + 20;
pub const PEAK: u32 = WARMUP + DESCENT + 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Skin,
    Cutaway,
    Bones,
}
impl View {
    pub fn name(self) -> &'static str {
        match self {
            Self::Skin => "Skin",
            Self::Cutaway => "Cutaway",
            Self::Bones => "Bones",
        }
    }
}

pub fn replay_depth(frame: u32) -> f32 {
    let motion = frame.saturating_sub(WARMUP) as f32 / DESCENT as f32;
    (motion.min(1.0) - (motion - 1.0 - HOLD as f32 / DESCENT as f32).max(0.0)).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Family {
    #[default]
    V5,
    Caveman,
    Character,
}
impl Family {
    pub fn name(self) -> &'static str {
        match self {
            Self::V5 => "V5",
            Self::Caveman => "Caveman",
            Self::Character => "Character",
        }
    }
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "v5" => Ok(Self::V5),
            "caveman" => Ok(Self::Caveman),
            "character" => Ok(Self::Character),
            _ => Err("--family expects v5, caveman, or character".into()),
        }
    }
}
enum Body {
    V5(Box<V5>),
    Cast {
        person: Box<Person>,
        inner: Box<InnerRig>,
        colors: Vec<[f32; 3]>,
        clothes: Vec<LooseGarment>,
        indices: Vec<[u32; 3]>,
    },
}
pub struct Scene {
    body: Body,
    genny: GennyCharacter,
    actor: LivingPlayerActor,
    embedding: SkinEmbedding,
    smoother: Option<MeshSmoother>,
    feet: [usize; 2],
    pub family: Family,
    pub ground: f32,
    pub height: f32,
    pub skin: Mesh,
    pub inside: Mesh,
    pub bones: Mesh,
    pub skin_delta_mm: f32,
    pub ankle_slip_mm: f32,
    pub ankle_height_mm: f32,
    pub sole_clearance_mm: f32,
    pub heart_bpm: f32,
    pub transfer_ms: f64,
    pub tissue_valid: bool,
    pub seat: Option<Seat>,
    pub contact: Option<ContactMetrics>,
    pub facewarp: Option<FaceWarp>,
    pub face_metrics: Option<FaceMetrics>,
    pub face_frame: u32,
}

fn xyz(point: [f32; 4]) -> [f32; 3] {
    [point[0], point[1], point[2]]
}

fn posed_feet(asset: &AnatomyAsset, feet: [usize; 2], mats: &[Affine]) -> [Vec3; 2] {
    feet.map(|i| Vec3::from_array(affine_point(&mats[i], xyz(asset.bones()[i].head))))
}

fn squat(
    asset: &AnatomyAsset,
    feet: [usize; 2],
    depth: f32,
    planted: bool,
    chair: bool,
    relaxation: f32,
) -> PoseSpec {
    let phase = 24.0 * depth;
    let mut pose = protocol_pose(asset, ProtocolPose::Squat { frame: phase });
    let t = depth * depth * (3.0 - 2.0 * depth);
    // Blend the protocol's balance pose from an everyday arms-down idle.
    pose.rotate_sym("humerus", [0.0, 0.0, 1.0], -78.0 * (1.0 - t));
    if planted {
        // Allow the knees to come forward while the spine leans to balance.
        // The added shin rotation and its opposite at the ankle keep the
        // foot flat. These angles are a demonstration pose, not a gait fit.
        let sagittal = [1.0, 0.0, 0.0];
        if chair {
            let (thigh, shin, pitch) = seat::supported_angles(relaxation);
            pose.rotate("root", sagittal, pitch * t);
            pose.rotate_sym("femur", sagittal, (thigh - pitch + 90.0) * t);
            pose.rotate_sym("tibia", sagittal, (shin - thigh - 90.0) * t);
            pose.rotate_sym("talus", sagittal, -shin * t);
            pose.rotate("lumbar_1", sagittal, seat::trunk_degrees(t) - pitch * t);
        } else {
            pose.rotate_sym("tibia", sagittal, 12.0 * t);
            pose.rotate_sym("talus", sagittal, -12.0 * t);
            pose.rotate("lumbar_1", sagittal, 28.0 * t);
        }
        let mats = skinning_matrices(asset, &pose).expect("named squat bones are present");
        let now = posed_feet(asset, feet, &mats);
        let rest = feet.map(|i| Vec3::from_array(xyz(asset.bones()[i].head)));
        // Solve the shared root position against ground-space support points
        // on both sides, using this body's actual segment lengths.
        let correction = ((rest[0] - now[0]) + (rest[1] - now[1])) * 0.5;
        pose.root_translation = (Vec3::from_array(pose.root_translation) + correction).to_array();
    }
    pose
}

impl Scene {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        family: Family,
        bundle: &Path,
    ) -> Result<Self, String> {
        let (body, anatomy, ground, height, skin, smoother) = match family {
            Family::V5 => {
                let model = V5::load(bundle)?;
                let dna = fit_dna(&model.landmarks(), &AnatomyDna::default())
                    .map_err(|e| e.to_string())?;
                let anatomy = generate_anatomy(&dna).map_err(|e| e.to_string())?;
                let (ground, height) = (model.ground, model.height);
                (
                    Body::V5(Box::new(model)),
                    anatomy,
                    ground,
                    height,
                    Mesh::empty(),
                    None,
                )
            }
            Family::Caveman | Family::Character => {
                let wanted = if family == Family::Caveman {
                    "cavepeople"
                } else {
                    "characters"
                };
                let cast = CAST_SETS
                    .iter()
                    .find(|(name, _)| *name == wanted)
                    .ok_or("Genny cast is missing")?
                    .1;
                let member = cast.first().ok_or("Genny cast is empty")?;
                let mut person = cast_person(member).map_err(|e| e.to_string())?;
                // Cut the fabric from the cast's garment regions, then use
                // the bare skin palette underneath the separate cloth mesh.
                let outfit = person.outfit;
                person.set_outfit(foreplay_people::Outfit {
                    plain: false,
                    barefoot: true,
                    ..outfit
                });
                let clothes = LooseGarment::outfit(&person);
                person.set_outfit(outfit.base_body());
                let rest = person.mesh(&person.body.rest_positions);
                let ground = rest
                    .positions
                    .iter()
                    .map(|p| p[1])
                    .fold(f32::INFINITY, f32::min);
                let height = person.rest_height();
                let anatomy = person.anatomy.clone();
                let smoother =
                    MeshSmoother::new(person.body.rest_positions.len(), person.triangles());
                let inner =
                    InnerRig::new(&person, BodyScan::builtin()).map_err(|e| e.to_string())?;
                let body = Body::Cast {
                    person: Box::new(person),
                    inner: Box::new(inner),
                    colors: rest.colors,
                    clothes,
                    indices: rest
                        .indices
                        .chunks_exact(3)
                        .map(|tri| [tri[0], tri[1], tri[2]])
                        .collect(),
                };
                (body, anatomy, ground, height, Mesh::empty(), Some(smoother))
            }
        };
        let mut actor = LivingPlayerActor::default();
        let mut genny = GennyCharacter::with_config(
            device,
            anatomy,
            &GennyConfig {
                tether_weight: 0.035,
            },
        )
        .map_err(|e| e.to_string())?;
        genny.schedule = AnatomySchedule {
            substeps: 4,
            ..AnatomySchedule::HERO
        };
        genny
            .settle(device, queue, 1.0)
            .map_err(|e| e.to_string())?;
        let rest = match &body {
            Body::V5(model) => model.rest_positions(),
            Body::Cast { person, .. } => &person.body.rest_positions,
        };
        let embedding = genny.embed_mesh(rest, 0.04);
        let feet = ["talus.L", "talus.R"]
            .map(|name| bone_index(genny.asset(), name).expect("Genny has ankles"));
        actor.face.poll_starter();
        if actor.face.awaiting_starter {
            actor
                .face
                .set_instinct(FaceInstinct::train_default_starter());
        }
        Ok(Self {
            body,
            genny,
            actor,
            embedding,
            smoother,
            feet,
            family,
            ground,
            height,
            skin,
            inside: Mesh::empty(),
            bones: Mesh::empty(),
            skin_delta_mm: 0.0,
            ankle_slip_mm: 0.0,
            ankle_height_mm: 0.0,
            sole_clearance_mm: 0.0,
            heart_bpm: 0.0,
            transfer_ms: 0.0,
            tissue_valid: true,
            seat: None,
            contact: None,
            facewarp: None,
            face_metrics: None,
            face_frame: 0,
        })
    }

    pub fn enable_facewarp(&mut self, profile: &Path) -> Result<(), String> {
        let Body::V5(model) = &self.body else {
            return Err("FaceWarp requires Genny V5".into());
        };
        self.facewarp = Some(FaceWarp::load(
            profile,
            model.rest_positions(),
            model.lower_oral_vertices(),
            model.wink(),
            model.jaw_open(),
            model.upper_vertices(),
        )?);
        Ok(())
    }

    pub fn enable_chair(&mut self) -> Result<(), String> {
        let Body::V5(model) = &self.body else {
            return Err("chair contact requires the V5 character".into());
        };
        self.seat = Some(model.chair());
        Ok(())
    }

    pub fn step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        depth: f32,
        view: View,
        corrected: bool,
        query: Option<(&wgpu::QuerySet, u32, u32)>,
    ) -> Result<(), String> {
        let chair = self.seat.is_some();
        let face_replay = self.facewarp.is_some();
        let planted = chair || face_replay || corrected;
        let relaxation = self.seat.as_ref().map_or(0.0, Seat::relaxation);
        let mut pose = squat(
            self.genny.asset(),
            self.feet,
            depth,
            planted,
            chair,
            relaxation,
        );
        if self.family == Family::V5 {
            // The external V5 rest shape already has arms down. The GPU T-pose
            // cage supplies lower-body tissue; V5 keeps its native arm rig.
            pose.joints
                .retain(|joint| !joint.bone.starts_with("humerus."));
        }
        let activation = protocol_activation(ProtocolPose::Squat {
            frame: depth * 24.0,
        });
        let living = self.actor.step(DT, depth * 0.80, 0.0, 0.0, None);
        self.heart_bpm = living.sim.heart_bpm;
        if let Some(query) = query {
            self.genny
                .step_timed(device, queue, &pose, &activation, DT, query)
        } else {
            self.genny.step(device, queue, &pose, &activation, DT)
        }
        .map_err(|e| e.to_string())?;

        let sync = Instant::now();
        let cage = self
            .genny
            .read_cage(device, queue)
            .map_err(|e| e.to_string())?;
        self.transfer_ms = sync.elapsed().as_secs_f64() * 1000.0;
        let cage_delta = self.genny.cage_correction(&cage);
        self.tissue_valid = cage_delta.iter().all(|&p| {
            Vec3::from_array(p).is_finite() && Vec3::from_array(p).length_squared() < 0.25
        });
        let mut correction = if self.tissue_valid {
            self.genny.correction_for(&cage_delta, &self.embedding)
        } else {
            // Keep the approved shell renderable and make dropped physical
            // frames visible in the receipt. Never submit invalid skin data.
            self.genny.solver().reset_to_rest(queue);
            vec![[0.0; 3]; self.embedding.strength.len()]
        };
        if let Some(smoother) = &self.smoother {
            smoother.smooth(&mut correction, 30);
        }
        let rest = match &self.body {
            Body::V5(body) => body.rest_positions(),
            Body::Cast { person, .. } => &person.body.rest_positions,
        };
        let mut largest = 0.0_f32;
        for (delta, rest) in correction.iter_mut().zip(rest) {
            let above = ((rest[1] - self.ground - 0.045) / 0.09).clamp(0.0, 1.0);
            let mut offset = Vec3::from_array(*delta) * above;
            if self.family == Family::V5 {
                // Direct correction transfer stays on the lower-body overlap
                // shared by the two rest rigs, outside of head and arms.
                let lower = ((self.ground + self.height * 0.66 - rest[1]) / 0.20).clamp(0.0, 1.0);
                let middle = ((0.31 - rest[0].abs()) / 0.08).clamp(0.0, 1.0);
                offset = offset.clamp_length_max(0.045) * lower * middle;
            }
            largest = largest.max(offset.length());
            *delta = offset.to_array();
        }
        self.skin_delta_mm = largest * 1000.0;

        match &mut self.body {
            Body::V5(model) => {
                let (mats, slip, vertical) = model.pose(depth, planted, chair, relaxation);
                self.ankle_slip_mm = slip;
                self.ankle_height_mm = vertical;
                // Keep both replay arms at the same neutral expression so
                // independent blinks cannot obscure the tracked deformation.
                let neutral = FaceMuscles::default();
                let face = if face_replay {
                    &neutral
                } else {
                    &living.face.muscles
                };
                (self.sole_clearance_mm, self.contact) = model.skin(
                    &mats,
                    face,
                    &correction,
                    &mut self.skin,
                    self.seat.as_mut().map(|seat| (seat, corrected)),
                );
                if let Some(warp) = self.facewarp.as_mut() {
                    self.face_metrics =
                        Some(warp.apply(self.face_frame, &mut self.skin, corrected));
                }
                if let Some(metrics) = self.contact.as_mut() {
                    model.record_pelvis_shift(depth, &mats, metrics);
                }
                if view != View::Skin {
                    model.cutaway(
                        &mats,
                        &mut self.bones,
                        (view == View::Cutaway).then_some(&mut self.inside),
                    );
                    if let Some((seat, metrics)) = self.seat.as_mut().zip(self.contact.as_mut()) {
                        metrics.bone_penetration_mm = Some(seat.measure(&self.bones).0);
                        if view == View::Cutaway {
                            if corrected {
                                seat.deform(&mut self.inside, false);
                            }
                            metrics.muscle_penetration_mm = Some(seat.measure(&self.inside).0);
                        }
                    }
                }
            }
            Body::Cast {
                person,
                inner,
                colors,
                clothes,
                indices,
            } => {
                person.set_face(&living.face.muscles);
                let mats = person.bone_matrices(&pose).map_err(|e| e.to_string())?;
                let now = posed_feet(&person.anatomy, self.feet, &mats);
                let rest = self
                    .feet
                    .map(|i| Vec3::from_array(xyz(person.anatomy.bones()[i].head)));
                let drift = [now[0] - rest[0], now[1] - rest[1]];
                self.ankle_slip_mm =
                    1000.0 * drift.iter().map(|v| v.xz().length()).fold(0.0, f32::max);
                self.ankle_height_mm = 1000.0 * drift.iter().map(|v| v.y.abs()).fold(0.0, f32::max);
                let mut skin = person.skin(&mats);
                for (p, delta) in skin.iter_mut().zip(correction) {
                    *p = (Vec3::from_array(*p) + Vec3::from_array(delta)).to_array();
                }
                let (positions, normals) = person.surface(&skin);
                self.sole_clearance_mm = 1000.0
                    * (positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min) - self.ground);
                self.skin.clear();
                self.skin.push(
                    positions
                        .into_iter()
                        .zip(normals)
                        .zip(colors)
                        .map(|((position, normal), rgb)| Vertex::surface(position, *rgb, normal)),
                    indices,
                );
                for garment in clothes {
                    garment.step(&skin, DT);
                    if view == View::Skin {
                        let (positions, normals) = garment.mesh();
                        let rgb = match garment.piece {
                            Piece::Shirt => person.outfit.top,
                            Piece::Trousers => person.outfit.bottom,
                            Piece::Shoes => person.outfit.shoes,
                        };
                        self.skin.push(
                            positions
                                .into_iter()
                                .zip(normals)
                                .map(|(p, n)| Vertex::surface(p.to_array(), rgb, n.to_array())),
                            &garment.triangles,
                        );
                    }
                }
                if view != View::Skin {
                    self.bones.clear();
                    self.inside.clear();
                    let positions = inner.pose(&mats, &skin);
                    for (part, points) in inner.scan.parts.iter().zip(positions) {
                        let (mesh, rgb) = match part.tissue {
                            Tissue::Bone | Tissue::Tooth => (&mut self.bones, [0.64, 0.52, 0.37]),
                            Tissue::Cartilage => (&mut self.bones, [0.36, 0.53, 0.59]),
                            Tissue::Muscle if view == View::Cutaway => {
                                (&mut self.inside, [0.37, 0.060, 0.040])
                            }
                            _ => continue,
                        };
                        mesh.push(
                            points
                                .into_iter()
                                .map(|p| Vertex::new(p.to_array(), rgb, 2.0)),
                            &part.triangles,
                        );
                    }
                }
            }
        }
        if !self.sole_clearance_mm.is_finite() {
            return Err("non-finite posed skin".into());
        }
        Ok(())
    }
}

#[test]
fn replay_lowers_holds_and_returns_to_idle() {
    assert_eq!(replay_depth(0), 0.0);
    assert_eq!(replay_depth(PEAK), 1.0);
    assert_eq!(replay_depth(FRAMES - 1), 0.0);
}

#[test]
fn planted_squat_keeps_both_ankles_in_world_space() {
    let asset =
        foreplay_anatomy::generate_anatomy(&foreplay_anatomy::AnatomyDna::default()).unwrap();
    let feet = ["talus.L", "talus.R"].map(|name| bone_index(&asset, name).unwrap());
    let rest = feet.map(|i| Vec3::from_array(xyz(asset.bones()[i].head)));
    let move_for = |depth, planted| {
        let pose = squat(&asset, feet, depth, planted, false, 0.0);
        let mats = skinning_matrices(&asset, &pose).unwrap();
        posed_feet(&asset, feet, &mats)
            .into_iter()
            .zip(rest)
            .map(|(a, b)| a.distance(b))
            .fold(0.0, f32::max)
    };
    assert!(move_for(1.0, false) > 0.30);
    for frame in 0..=120 {
        let error = move_for(frame as f32 / 120.0, true);
        assert!(error < 0.001, "ankle drift at frame {frame}: {error} m");
    }
}
