// SPDX-License-Identifier: MPL-2.0
//! Local SupraSurfer Meshy exports and render-only locomotion for the island.
use super::*;

#[path = "hyper_motion.rs"]
mod hyper_motion;
use hyper_motion::{HyperMotion, HyperStride};

#[derive(Clone, Copy)]
pub(super) struct WeaponGrip {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
}

const JOINT_COUNT: usize = 24;

const RIGS: [(CreatureArchetype, &str); 3] = [
    (CreatureArchetype::Echo, "Casual Woman Rigged.glb"),
    (CreatureArchetype::Quinn, "Athletic Man Rigged.glb"),
    (CreatureArchetype::Khaimera, "Hawaiian Shirt Man Rig.glb"),
];

fn directory() -> Option<PathBuf> {
    std::env::var_os("OXIDE_CHARACTER_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            let mount = "port_mounts/oxide/characters";
            [
                PathBuf::from(mount),
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../..")
                    .join(mount),
            ]
            .into_iter()
            .find(|p| p.is_dir())
        })
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Projects/suprasurfer/meshy"))
        })
}

const ANDREAS_MESHY_EXPORT: &str =
    "Projects/Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb";

fn andreas_path() -> Option<PathBuf> {
    std::env::var_os("OXIDE_ANDREAS_GLB")
        .map(PathBuf::from)
        .or_else(|| {
            directory()
                .map(|root| root.join("andreas-floral.glb"))
                .filter(|path| path.is_file())
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(ANDREAS_MESHY_EXPORT))
                .filter(|path| path.is_file())
        })
}

// Only accept the known single-primitive, embedded, parent-first donor format.
fn decode(bytes: &[u8]) -> Option<(ParsedFpaMesh, image::RgbaImage)> {
    let glb = foreplay_assets::parse_gltf_from_slice_checked(bytes).ok()?;
    let blob = glb.blob.as_deref()?;
    let buffer = |b: gltf::Buffer<'_>| (b.index() == 0).then_some(blob);
    let node = glb.nodes().find(|n| n.skin().is_some())?;
    let skin = node.skin()?;
    let nodes: Vec<_> = skin.joints().collect();
    let names: Vec<_> = nodes
        .iter()
        .map(|joint| {
            let name = joint.name().unwrap_or_default();
            match name.strip_prefix("mixamorig:") {
                Some("Spine") => "Spine02",
                Some("Spine1") => "Spine01",
                Some("Spine2") => "Spine",
                other => other.unwrap_or(name),
            }
            .to_owned()
        })
        .collect();
    let inv_binds: Vec<_> = skin
        .reader(buffer)
        .read_inverse_bind_matrices()?
        .map(|m| Mat4::from_cols_array_2d(&m))
        .collect();
    if names.len() != JOINT_COUNT || inv_binds.len() != JOINT_COUNT || names[0] != "Hips" {
        return None;
    }
    let mut parents = vec![-1];
    let mut local_binds = Vec::new();
    for (i, joint) in nodes.iter().enumerate() {
        let world = inv_binds[i].inverse();
        let local = if i == 0 {
            world
        } else {
            let parent = nodes[..i]
                .iter()
                .position(|j| j.children().any(|c| c.index() == joint.index()))?;
            parents.push(parent as i32);
            inv_binds[parent] * world
        };
        if !local.is_finite() {
            return None;
        }
        let (s, r, t) = local.to_scale_rotation_translation();
        local_binds.push(JointTrs::new(t, r, s));
    }
    let skeleton = FpaSkeleton {
        names,
        parents,
        local_binds,
        inv_binds,
    };
    let mesh = node.mesh()?;
    if mesh.primitives().len() != 1 {
        return None;
    }
    let prim = mesh.primitives().next()?;
    let reader = prim.reader(buffer);
    let positions: Vec<_> = reader.read_positions()?.collect();
    let normals: Vec<_> = reader.read_normals()?.collect();
    let uvs: Vec<_> = reader.read_tex_coords(0)?.into_f32().collect();
    let indices: Vec<_> = reader.read_indices()?.into_u32().collect();
    let mut joints = Vec::with_capacity(positions.len());
    for (ids, weights) in reader
        .read_joints(0)?
        .into_u16()
        .zip(reader.read_weights(0)?.into_f32())
    {
        let mut pack = [0; 12];
        for i in 0..4 {
            if usize::from(ids[i]) >= JOINT_COUNT {
                return None;
            }
            pack[i] =
                (u32::from(ids[i]) << 16) | (weights[i].clamp(0., 1.) * 65535.).round() as u32;
        }
        joints.push(pack);
    }
    let n = positions.len();
    if !(1..=FPSKIN_MAX_VERTS).contains(&n)
        || [normals.len(), uvs.len(), joints.len()] != [n; 3]
        || !(3..=FPSKIN_MAX_INDICES).contains(&indices.len())
        || !indices.len().is_multiple_of(3)
        || indices.iter().any(|&idx| idx as usize >= n)
    {
        return None;
    }
    let sections = vec![MeshSectionRange {
        slot: 0,
        _material_id: 0,
        index_range: 0..indices.len(),
    }];
    let source = prim
        .material()
        .pbr_metallic_roughness()
        .base_color_texture()?
        .texture()
        .source();
    let gltf::image::Source::View { view, .. } = source.source() else {
        return None;
    };
    let png = blob.get(view.offset()..view.offset().checked_add(view.length())?)?;
    let pixels = image::load_from_memory(png).ok()?.into_rgba8();
    Some((
        ParsedFpaMesh {
            skeleton,
            positions,
            normals,
            uvs,
            joints,
            indices,
            sections,
        },
        pixels,
    ))
}

// The giant keeps its replacement regardless of where the host spawns or moves it.
pub(super) fn eligible_giant(c: &CreatureActor) -> bool {
    c.archetype == CreatureArchetype::Khaimera
}

impl OxideMstRenderer {
    pub(super) fn mount_characters(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim: &OxideSim,
    ) {
        if sim.active_map != MstMapId::MstProIsland {
            return;
        }
        self.island_animation.mount();
        if !self.skinned_gpu.contains_key(&SkinnedAssetKey::Andreas)
            && let Some(path) = andreas_path()
        {
            self.mount_island_rig(device, queue, SkinnedAssetKey::Andreas, "Andreas", &path);
        }
        let Some(dir) = directory() else { return };
        for (arch, file) in RIGS {
            let key = SkinnedAssetKey::Island(arch);
            if self.skinned_gpu.contains_key(&key) {
                continue;
            }
            self.mount_island_rig(device, queue, key, arch.label(), &dir.join(file));
        }
    }

    fn mount_island_rig(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: SkinnedAssetKey,
        label: &str,
        path: &Path,
    ) {
        let Some((mesh, pixels)) = std::fs::read(path).ok().and_then(|bytes| decode(&bytes)) else {
            eprintln!("[oxide] could not mount {label} from {}", path.display());
            return;
        };
        let albedo = upload_rgba8_mipmapped(
            device,
            queue,
            label,
            pixels.width(),
            pixels.height(),
            &pixels,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            true,
        );
        drop(pixels);
        let mut gpu = upload_skinned_fpa_to_gpu(device, &mesh, label);
        gpu.material = Some(create_gpu_material(
            device,
            &self.mat_bgl,
            &self.sampler,
            label,
            &albedo.view,
            &self.flat_normal_tex.view,
            &self.default_orm_tex.view,
            &self.black_tex.view,
            MaterialUniforms {
                base_color: [1.; 4],
                emissive: [0.; 4],
                params: [1., 0.35, 0., 0.],
            },
            true,
        ));
        self.skinned_gpu.insert(key, gpu);
        eprintln!(
            "[oxide] island skin {label} mounted from {}",
            path.display()
        );
    }

    pub(super) fn stage_traveler(
        &mut self,
        traveler: TravelerLook,
        pos: Vec3,
        yaw: f32,
        motion: Motion,
        draws: &mut Vec<(SkinnedAssetKey, usize)>,
    ) -> Option<WeaponGrip> {
        if traveler == TravelerLook::Andreas
            && let Some(grip) =
                self.stage_island_rig(SkinnedAssetKey::Andreas, pos, yaw, 1.0, motion, draws)
        {
            return Some(grip);
        }
        self.stage_island_skin(traveler.body(), pos, yaw, motion, draws)
    }

    fn stage_island_skin(
        &mut self,
        arch: CreatureArchetype,
        pos: Vec3,
        yaw: f32,
        motion: Motion,
        draws: &mut Vec<(SkinnedAssetKey, usize)>,
    ) -> Option<WeaponGrip> {
        let scale = if arch == CreatureArchetype::Khaimera {
            2.10 / 1.69
        } else {
            1.0
        };
        self.stage_island_rig(
            SkinnedAssetKey::Island(arch),
            pos,
            yaw,
            scale,
            motion,
            draws,
        )
    }

    pub(super) fn stage_island_giant(
        &mut self,
        creature: &CreatureActor,
        draws: &mut Vec<(SkinnedAssetKey, usize)>,
    ) -> bool {
        if !eligible_giant(creature) {
            return false;
        }
        let motion = giant_motion(creature);
        self.stage_island_skin(
            creature.archetype,
            creature.pos,
            creature.yaw,
            motion,
            draws,
        )
        .is_some()
    }

    fn stage_island_rig(
        &mut self,
        key: SkinnedAssetKey,
        pos: Vec3,
        yaw: f32,
        scale: f32,
        motion: Motion,
        draws: &mut Vec<(SkinnedAssetKey, usize)>,
    ) -> Option<WeaponGrip> {
        let mesh = self.skinned_gpu.get(&key)?;
        let pal = self.island_animation.palette(&mesh.skeleton, motion);
        // Donor faces +Z. The island controller looks down -Z at zero yaw.
        let mut model = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(yaw + PI),
            pos,
        );
        if motion.wingsuit > 0.01 {
            let hip = Vec3::Y * 0.93;
            model = model
                * Mat4::from_translation(hip)
                * Mat4::from_rotation_x(1.24 * motion.wingsuit)
                * Mat4::from_translation(-hip);
            if motion.wingsuit > 0.55 {
                stage_wing_membranes(&mut self.dyn_verts, model, motion.wingsuit);
            }
        }
        let grip = posed_weapon_grip(&mesh.skeleton, &pal, model)
            .unwrap_or_else(|| weapon_grip_fallback(pos, yaw));
        self.stage_palette(model, [1.; 4], &pal);
        draws.push((key, draws.len()));
        Some(grip)
    }
}

fn stage_wing_membranes(out: &mut Vec<DynColorVertex>, model: Mat4, deployment: f32) {
    let navy = [0.10, 0.18, 0.22, 0.86];
    let amber = [0.72, 0.40, 0.15, 0.84];
    for side in [-1.0, 1.0] {
        let root = Vec3::new(side * 0.16, 1.40, -0.025);
        let cuff = Vec3::new(side * (0.30 + 0.38 * deployment), 1.27, -0.022);
        let seam = Vec3::new(side * 0.50, 1.07, -0.042);
        let ankle = Vec3::new(side * 0.13, 0.54, -0.023);
        for (points, color) in [([root, cuff, seam], amber), ([root, seam, ankle], navy)] {
            let [a, b, c] = points.map(|p| model.transform_point3(p));
            for [x, y, z] in [[a, b, c], [a, c, b]] {
                let normal = (y - x).cross(z - x).normalize_or(Vec3::Y).to_array();
                out.extend([x, y, z].map(|p| DynColorVertex {
                    pos: p.to_array(),
                    normal,
                    uv: [0.5; 2],
                    color_rough: color,
                    metal_emissive: [0.0, 0.0, 0.0, 1.0],
                }));
            }
        }
    }
}

pub(super) fn weapon_grip_fallback(feet: Vec3, yaw: f32) -> WeaponGrip {
    let facing = Quat::from_rotation_y(yaw);
    WeaponGrip {
        position: feet + facing * Vec3::new(0.24, 1.18, -0.28),
        forward: facing * Vec3::NEG_Z,
        up: Vec3::Y,
    }
}

fn posed_weapon_grip(
    skeleton: &FpaSkeleton,
    palette: &BonePaletteUniform,
    model: Mat4,
) -> Option<WeaponGrip> {
    let posed_point = |name| {
        let index = skeleton.names.iter().position(|joint| joint == name)?;
        let bind = skeleton.inv_binds[index].inverse().w_axis.truncate();
        Some(Mat4::from_cols_array_2d(&palette.mats[index]).transform_point3(bind))
    };
    let wrist = posed_point("RightHand")?;
    let elbow = posed_point("RightForeArm").unwrap_or(wrist);
    let forearm = (wrist - elbow).normalize_or(Vec3::Z);
    let forward = model.transform_vector3(forearm).normalize_or(Vec3::NEG_Z);
    // Use the traveler's lateral axis to keep the blade's bevel stable
    // when the forearm hangs vertically during idle or a follow-through.
    let side = model.transform_vector3(Vec3::X).normalize_or(Vec3::X);
    Some(WeaponGrip {
        position: model.transform_point3(wrist + forearm * 0.048),
        forward,
        up: side.cross(forward).normalize_or(Vec3::Y),
    })
}

const WALK_SPEED: f32 = 4.6;
const RUN_SPEED: f32 = 7.4;
const GIANT_FOLLOW_THROUGH_S: f32 = 0.46;
const GIANT_FALL_S: f32 = 1.26;

fn giant_motion(creature: &CreatureActor) -> Motion {
    use super::lan_combat::{ATTACK_RECOVERY_S, GIANT_WINDUP_S, HIT_REACTION_S};

    if creature.hp <= 0.0 {
        return Motion::ground(creature.phase, 0.0, 0.0).with_combat_action(
            None,
            None,
            Some(creature.death_time / GIANT_FALL_S),
        );
    }
    let strike = if creature.attack_windup > 0.0 {
        Some(0.5 * (1.0 - creature.attack_windup / GIANT_WINDUP_S))
    } else if creature.attack_cd > ATTACK_RECOVERY_S - GIANT_FOLLOW_THROUGH_S {
        let elapsed = (ATTACK_RECOVERY_S - creature.attack_cd) / GIANT_FOLLOW_THROUGH_S;
        Some(0.5 + elapsed * 0.5)
    } else {
        None
    };
    let hurt = (creature.hit_reaction > 0.0).then(|| 1.0 - creature.hit_reaction / HIT_REACTION_S);
    Motion::ground(creature.phase, creature.speed, 0.0).with_combat_action(strike, hurt, None)
}

#[derive(Clone, Copy)]
pub(super) struct Motion {
    time: f32,
    speed: f32,
    reach: f32,
    phase: f32,
    airborne: f32,
    rising: f32,
    landing: f32,
    air_time: f32,
    recovery: f32,
    wingsuit: f32,
    combat: CombatMotion,
}

#[derive(Clone, Copy, Default)]
struct CombatMotion {
    // Normalized phases. The strike makes contact halfway through its presentation.
    strike: Option<f32>,
    hurt: Option<f32>,
    fall: Option<f32>,
}

impl CombatMotion {
    fn fallback_rotation(self, joint: &str) -> Quat {
        let side = if joint.starts_with("Left") { 1.0 } else { -1.0 };
        if let Some(fall) = self.fall {
            let pitch = fall * fall * (3.0 - 2.0 * fall);
            return match joint {
                "Hips" => Quat::from_rotation_x(-1.52 * pitch),
                "LeftArm" | "RightArm" => Quat::from_rotation_x(0.28 * pitch * side),
                "LeftLeg" | "RightLeg" => Quat::from_rotation_x(0.25 * pitch),
                _ => Quat::IDENTITY,
            };
        }
        let strike = self.strike.map_or(0.0, |phase| (phase * PI).sin());
        let recoil = self.hurt.map_or(0.0, |phase| (phase * PI).sin());
        match joint {
            "Spine01" => Quat::from_rotation_x(0.24 * strike - 0.36 * recoil),
            "Hips" => Quat::from_rotation_y(-0.22 * strike),
            "RightArm" => Quat::from_rotation_x(-1.58 * strike),
            "LeftArm" => Quat::from_rotation_x(-0.62 * strike),
            "RightForeArm" => Quat::from_rotation_y(0.68 * strike),
            _ => Quat::IDENTITY,
        }
    }
}

impl Motion {
    pub(super) fn ground(time: f32, speed: f32, reach: f32) -> Self {
        Self {
            time,
            speed,
            reach,
            phase: (time * 1.75).fract(),
            airborne: 0.0,
            rising: 0.0,
            landing: 0.0,
            air_time: 0.0,
            recovery: 1.0,
            wingsuit: 0.0,
            combat: CombatMotion::default(),
        }
    }

    fn running(self) -> f32 {
        ((self.speed - WALK_SPEED) / (RUN_SPEED - WALK_SPEED)).clamp(0.0, 1.0)
    }

    pub(super) fn with_reach(mut self, reach: f32) -> Self {
        self.reach = reach;
        self
    }

    pub(super) fn with_combat_action(
        mut self,
        strike: Option<f32>,
        hurt: Option<f32>,
        fall: Option<f32>,
    ) -> Self {
        self.combat = CombatMotion {
            strike: strike.map(|s| s.clamp(0.0, 1.0)),
            hurt: hurt.map(|h| h.clamp(0.0, 1.0)),
            fall: fall.map(|f| f.clamp(0.0, 1.0)),
        };
        self
    }
}

struct Gait {
    clip: MountedMotion,
    rest: Vec<Quat>,
    world: Vec<Mat4>,
    contact_phase: f64,
}

impl Gait {
    fn load(dir: &Path, role: &str) -> Option<Self> {
        let clip = load_cooked_clip(
            dir,
            &format!("fernbank_{role}.fpclip"),
            &format!("fernbank_{role}.fpclip.fp"),
        )?;
        let mut rest = Vec::<Quat>::with_capacity(clip.parents.len());
        for (&parent, joint) in clip.parents.iter().zip(&clip.rest.joints) {
            let rotation = if parent < 0 {
                joint.rotation
            } else {
                rest[parent as usize] * joint.rotation
            };
            rest.push(rotation.normalize());
        }
        let mut gait = Self {
            world: vec![Mat4::IDENTITY; rest.len()],
            rest,
            clip,
            contact_phase: 0.0,
        };
        let left = gait.joint("LeftFoot")?;
        let right = gait.joint("RightFoot")?;
        // Align the two loops at the same lead-foot extension before blending.
        let mut extension = f32::NEG_INFINITY;
        for frame in 0..32 {
            let phase = f64::from(frame) / 32.0;
            gait.clip
                .sample_world(gait.clip.duration * phase, true, &mut gait.world)
                .ok()?;
            let split = gait.world[left].w_axis.x - gait.world[right].w_axis.x;
            if split > extension {
                extension = split;
                gait.contact_phase = phase;
            }
        }
        (extension > 0.02).then_some(gait)
    }

    fn joint(&self, name: &str) -> Option<usize> {
        self.clip
            .joint_names
            .iter()
            .position(|joint| joint.rsplit(':').next() == Some(name))
    }

    fn sample(&mut self, phase: f32, skeleton: &FpaSkeleton) -> Option<[Quat; JOINT_COUNT]> {
        let time = (f64::from(phase) + self.contact_phase).fract() * self.clip.duration;
        self.clip.sample_world(time, true, &mut self.world).ok()?;
        let basis = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
        let mut rotations = [Quat::IDENTITY; JOINT_COUNT];
        for (i, name) in skeleton.names.iter().enumerate() {
            let source_name = match name.as_str() {
                "Spine02" => "Spine",
                "Spine01" => "Spine1",
                "Spine" => "Spine2",
                "neck" => "Neck",
                "head_end" => "HeadTop_End",
                name => name,
            };
            let source = self.joint(source_name)?;
            let (_, rotation, _) = self.world[source].to_scale_rotation_translation();
            // Transfer the component-space rotation delta to the target's basis.
            // Bone lengths and horizontal displacement stay with the target rig and controller.
            rotations[i] =
                (basis * rotation * self.rest[source].inverse() * basis.inverse()).normalize();
        }
        Some(rotations)
    }
}

#[derive(Default)]
pub(super) struct IslandAnimation {
    tried_mount: bool,
    hyper: Option<HyperMotion>,
    gaits: Option<[Gait; 2]>,
    player: MotionState,
}

impl IslandAnimation {
    fn mount(&mut self) {
        if self.tried_mount {
            return;
        }
        self.tried_mount = true;
        self.hyper = find_oxide_mst_archive_dir()
            .and_then(|archive| HyperMotion::load(&archive.join("motion")));
        if self.hyper.is_some() {
            eprintln!("[oxide] loaded locomotion clips");
        }
        let mount = "port_mounts/fernbank/motion";
        let root = std::env::var_os("OXIDE_MOTION_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                [
                    PathBuf::from(mount),
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../..")
                        .join(mount),
                ]
                .into_iter()
                .find(|path| path.is_dir())
            });
        self.gaits =
            root.and_then(|dir| Some([Gait::load(&dir, "walk")?, Gait::load(&dir, "run")?]));
        if self.gaits.is_some() {
            eprintln!("[oxide] mounted Fernbank walk and run for island rigs");
        } else {
            eprintln!(
                "[oxide] Fernbank gait mount unavailable, using procedural island locomotion"
            );
        }
    }

    pub(super) fn hero_motion(&mut self, sim: &OxideSim, reach: f32) -> Motion {
        let periods = self.periods();
        self.player.advance(
            sim.map_epoch,
            sim.time_s,
            sim.player_vel,
            sim.grounded && !sim.swimming,
            !sim.grounded && !sim.swimming,
            sim.avatar_mode() == foreplay_gameplay::AvatarMode::Wingsuit,
            reach,
            periods,
            self.hyper.as_ref().map(HyperMotion::stride),
        )
    }

    pub(super) fn remote_motion(
        &self,
        state: &mut MotionState,
        epoch: u64,
        time: f32,
        velocity: Vec3,
        grounded: bool,
        swimming: bool,
        wingsuit: bool,
    ) -> Motion {
        state.advance(
            epoch,
            time,
            velocity,
            grounded && !swimming,
            !grounded && !swimming,
            wingsuit,
            0.0,
            self.periods(),
            self.hyper.as_ref().map(HyperMotion::stride),
        )
    }

    fn periods(&self) -> Option<[f32; 2]> {
        self.gaits
            .as_ref()
            .map(|[walk, run]| [walk.clip.duration as f32, run.clip.duration as f32])
    }

    fn palette(&mut self, skeleton: &FpaSkeleton, motion: Motion) -> BonePaletteUniform {
        if let Some((rotations, handled_action)) = self
            .hyper
            .as_mut()
            .and_then(|hyper| hyper.sample(skeleton, motion))
        {
            return palette(
                skeleton,
                motion,
                BodyPose::Authored(rotations, handled_action),
            );
        }
        let native = self.gaits.as_mut().and_then(|[walk, run]| {
            let walk = walk.sample(motion.phase, skeleton)?;
            let run = run.sample(motion.phase, skeleton)?;
            Some(std::array::from_fn(|i| {
                walk[i].slerp(run[i], motion.running())
            }))
        });
        palette(skeleton, motion, BodyPose::Fallback(native))
    }
}

#[derive(Default)]
pub(super) struct MotionState {
    previous: Option<(u64, Motion)>,
    vertical_velocity: f32,
    touchdown: f32,
    impact: f32,
}

impl MotionState {
    #[allow(clippy::too_many_arguments)]
    fn advance(
        &mut self,
        epoch: u64,
        time: f32,
        velocity: Vec3,
        grounded: bool,
        airborne: bool,
        wingsuit: bool,
        reach: f32,
        periods: Option<[f32; 2]>,
        authored_stride: Option<HyperStride>,
    ) -> Motion {
        let speed = velocity.with_y(0.0).length();
        let mut pose = self
            .previous
            .filter(|(previous_epoch, _)| *previous_epoch == epoch)
            .map(|(_, pose)| pose)
            .unwrap_or_else(|| {
                self.vertical_velocity = if airborne { velocity.y } else { 0.0 };
                self.impact = 0.0;
                let mut initial = Motion::ground(time, speed, reach);
                initial.airborne = f32::from(airborne);
                initial.wingsuit = f32::from(wingsuit);
                initial.rising = if airborne {
                    ((velocity.y + 1.0) / 7.0).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                initial
            });
        let dt = (time - pose.time).clamp(0.0, 0.10);
        pose.time = time;
        pose.reach = reach;
        pose.wingsuit += (f32::from(wingsuit) - pose.wingsuit) * (1.0 - (-dt * 15.0).exp());
        pose.speed += (speed - pose.speed) * (1.0 - (-dt * 16.0).exp());
        let phase_delta = if let Some(stride) = authored_stride {
            dt * pose.speed / stride.distance_at(pose.speed)
        } else {
            let run = pose.running();
            let [walk_period, run_period] = periods.unwrap_or([1.03, 0.63]);
            let period = walk_period + (run_period - walk_period) * run;
            let rate = (pose.speed / (WALK_SPEED + (RUN_SPEED - WALK_SPEED) * run)).clamp(0.0, 1.4);
            dt * rate / period
        };
        pose.phase = (pose.phase + phase_delta).fract();

        // Render-only counterpart to Hyper's velocity-driven Jump / Fall / Land roles.
        let response = if airborne { 24.0 } else { 18.0 };
        pose.airborne += (f32::from(airborne) - pose.airborne) * (1.0 - (-dt * response).exp());
        if airborne {
            pose.air_time += dt;
            self.impact = 0.0;
            let rising = ((velocity.y + 1.0) / 7.0).clamp(0.0, 1.0);
            pose.rising += (rising - pose.rising) * (1.0 - (-dt * 18.0).exp());
        } else if grounded && self.vertical_velocity < -1.0 {
            self.touchdown = time;
            self.impact = (-self.vertical_velocity / 7.0).clamp(0.0, 1.0);
        }
        self.vertical_velocity = if airborne { velocity.y } else { 0.0 };
        let recovery = ((time - self.touchdown) / 0.26).clamp(0.0, 1.0);
        pose.recovery = if grounded && self.impact > 0.0 {
            recovery
        } else {
            1.0
        };
        if pose.recovery >= 1.0 && grounded {
            pose.air_time = 0.0;
        }
        pose.landing = if grounded {
            (recovery * PI).sin() * self.impact
        } else {
            0.0
        };
        self.previous = Some((epoch, pose));
        pose
    }
}

enum BodyPose {
    Authored([Quat; JOINT_COUNT], bool),
    Fallback(Option<[Quat; JOINT_COUNT]>),
}

fn palette(sk: &FpaSkeleton, motion: Motion, pose: BodyPose) -> BonePaletteUniform {
    let mut pal = BonePaletteUniform {
        mats: [Mat4::IDENTITY.to_cols_array_2d(); MAX_BONES],
    };
    let run = motion.running();
    let walk = (motion.speed / WALK_SPEED).clamp(0., 1.);
    let stride = walk * 0.54 + run * 0.24;
    let phase = motion.phase * std::f32::consts::TAU;
    let breathe = (motion.time * 2.6).sin();
    let mut transforms = [Mat4::IDENTITY; JOINT_COUNT];
    let mut floor = f32::INFINITY;
    let mut bind_floor = f32::INFINITY;
    let fallback_action = !matches!(pose, BodyPose::Authored(_, true));
    let reach = if motion
        .combat
        .strike
        .or(motion.combat.hurt)
        .or(motion.combat.fall)
        .is_some()
    {
        0.0
    } else {
        motion.reach
    };
    for (i, name) in sk.names.iter().enumerate() {
        let side = if name.starts_with("Left") { 1. } else { -1. };
        let swing = stride * phase.sin() * side;
        let bend = stride * (phase.cos() * side).max(0.) * 1.45;
        let rx = Quat::from_rotation_x;
        let ry = Quat::from_rotation_y;
        let rz = Quat::from_rotation_z;
        let arms_at_rest = rz(-side * (1.38 + 0.024 * breathe));
        let fallback = match name.as_str() {
            "Hips" => ry(-0.10 * swing),
            "Spine" => ry(0.13 * swing) * rx(0.015 * breathe + 0.12 * run),
            "LeftArm" | "RightArm" => rx(swing * 0.78) * arms_at_rest,
            "LeftForeArm" | "RightForeArm" => ry(-side * (0.22 + 0.53 * run)),
            "LeftUpLeg" | "RightUpLeg" => rx(-swing - 0.35 * bend),
            "LeftLeg" | "RightLeg" => rx(bend),
            "LeftFoot" | "RightFoot" => rx(swing - 0.65 * bend),
            _ => Quat::IDENTITY,
        };
        let parent = if i == 0 {
            Mat4::IDENTITY
        } else {
            transforms[sk.parents[i] as usize]
        };
        let (_, parent_rotation, _) = parent.to_scale_rotation_translation();
        let idle = match name.as_str() {
            "LeftArm" | "RightArm" => arms_at_rest,
            "LeftForeArm" | "RightForeArm" => ry(-side * 0.22),
            _ => Quat::IDENTITY,
        };
        let rise = motion.rising;
        let drift = (motion.time * 6.0).sin() * 0.08;
        let air = match name.as_str() {
            "Spine" => rx(0.20 - 0.12 * rise),
            "LeftUpLeg" | "RightUpLeg" => rx(-0.26 - 0.25 * rise - side * (0.12 + drift)),
            "LeftLeg" | "RightLeg" => rx(0.48 + 0.35 * rise - side * drift),
            "LeftFoot" | "RightFoot" => rx(-0.15 - 0.18 * rise),
            "LeftArm" | "RightArm" => {
                rx(-0.40 - 0.48 * rise + side * drift) * rz(-side * (0.91 - (1.0 - rise) * 0.26))
            }
            "LeftForeArm" | "RightForeArm" => ry(-side * (0.50 + 0.30 * rise)),
            _ => Quat::IDENTITY,
        };
        let reach_rotation = match name.as_str() {
            "Spine" => rx(0.13 * reach),
            "LeftArm" | "RightArm" => rx(-1.1 * reach),
            "LeftForeArm" | "RightForeArm" => ry(-side * 0.38 * reach),
            _ => Quat::IDENTITY,
        };
        let body = match &pose {
            BodyPose::Authored(native, _) => {
                let parent = sk.parents[i];
                if parent < 0 {
                    native[i]
                } else {
                    native[parent as usize].inverse() * native[i]
                }
            }
            BodyPose::Fallback(native) => {
                let gait = native.as_ref().map_or(fallback, |native| {
                    idle.slerp(parent_rotation.inverse() * native[i], walk)
                });
                let settle = match name.as_str() {
                    "Spine" => rx(0.25 * motion.landing),
                    "LeftUpLeg" | "RightUpLeg" => rx(-0.25 * motion.landing),
                    "LeftLeg" | "RightLeg" => rx(0.48 * motion.landing),
                    "LeftFoot" | "RightFoot" => rx(-0.23 * motion.landing),
                    _ => Quat::IDENTITY,
                };
                settle * gait.slerp(air, motion.airborne)
            }
        };
        let action = if fallback_action {
            motion.combat.fallback_rotation(name)
        } else {
            Quat::IDENTITY
        };
        let glide_rotation = match name.as_str() {
            "LeftArm" | "RightArm" => rz(-side * 0.28),
            "LeftForeArm" | "RightForeArm" => ry(-side * 0.14),
            "LeftUpLeg" | "RightUpLeg" => rz(side * 0.08),
            "LeftLeg" | "RightLeg" => rx(0.12),
            "neck" => rx(-0.27),
            _ => Quat::IDENTITY,
        };
        let delta = (reach_rotation * action * body).slerp(glide_rotation, motion.wingsuit);
        let pivot = sk.inv_binds[i].inverse().w_axis.truncate();
        transforms[i] = parent
            * Mat4::from_translation(pivot)
            * Mat4::from_quat(delta)
            * Mat4::from_translation(-pivot);
        let posed_y = transforms[i].transform_point3(pivot).y;
        if matches!(
            name.as_str(),
            "LeftFoot" | "RightFoot" | "LeftToeBase" | "RightToeBase"
        ) {
            floor = floor.min(posed_y - pivot.y);
            bind_floor = bind_floor.min(pivot.y);
        }
    }
    if let Some(fall) = motion.combat.fall {
        settle_fallen_body(sk, &mut transforms, fall);
        // Settled contacts include the trunk and arms. Grounding a fallen
        // actor by its feet alone can drive its shoulders through the floor.
        let fall_floor = sk
            .names
            .iter()
            .enumerate()
            .fold(f32::INFINITY, |low, (i, name)| {
                let skin_radius = match name.as_str() {
                    "Hips" | "Spine" => 0.13,
                    "Head" => 0.10,
                    "LeftArm" | "RightArm" => 0.06,
                    _ => 0.0,
                };
                let bind = sk.inv_binds[i].inverse().w_axis.truncate();
                low.min(transforms[i].transform_point3(bind).y - skin_radius)
            });
        // Blend in body contacts after the first grounded frames to avoid a pop.
        let contact = (fall / 0.18).clamp(0.0, 1.0);
        floor += ((fall_floor - bind_floor) - floor) * contact;
    }
    let ground = Mat4::from_translation(Vec3::NEG_Y * floor * (1.0 - motion.airborne));
    for (matrix, transform) in pal.mats.iter_mut().zip(transforms) {
        *matrix = (ground * transform).to_cols_array_2d();
    }
    pal
}

fn settle_fallen_body(sk: &FpaSkeleton, transforms: &mut [Mat4; JOINT_COUNT], fall: f32) {
    let settle = ((fall - 0.57) / 0.43).clamp(0.0, 1.0);
    if settle == 0.0 {
        return;
    }
    let point = |index: usize, transforms: &[Mat4; JOINT_COUNT]| {
        let bind = sk.inv_binds[index].inverse().w_axis.truncate();
        transforms[index].transform_point3(bind)
    };
    let Some(neck) = sk
        .names
        .iter()
        .position(|joint| matches!(joint.as_str(), "neck" | "Neck"))
    else {
        return;
    };
    let hip = point(0, transforms);
    let trunk = (point(neck, transforms) - hip).normalize_or(Vec3::Y);
    // The mounted clip ends partway through the side roll. Finish the turn onto
    // the contact plane while preserving its authored arm and leg articulation.
    let prone = trunk.with_y(0.0).normalize_or(Vec3::NEG_X);
    let weight = settle * settle * (3.0 - 2.0 * settle);
    let turn = Quat::IDENTITY.slerp(Quat::from_rotation_arc(trunk, prone), weight);
    let roll = Mat4::from_translation(hip) * Mat4::from_quat(turn) * Mat4::from_translation(-hip);
    for transform in &mut *transforms {
        *transform = roll * *transform;
    }

    for (thigh, ankle, side) in [
        ("LeftUpLeg", "LeftFoot", 1.0),
        ("RightUpLeg", "RightFoot", -1.0),
    ] {
        let (Some(thigh), Some(ankle)) = (
            sk.names.iter().position(|joint| joint == thigh),
            sk.names.iter().position(|joint| joint == ankle),
        ) else {
            continue;
        };
        let pivot = point(thigh, transforms);
        let leg = (point(ankle, transforms) - pivot).normalize_or(Vec3::NEG_Y);
        // Keep the knee bend from the authored clip and lay the entire leg
        // onto the floor. The donor has different hip widths and leg lengths.
        let spread = side * Vec3::Y.cross(prone) * 0.24;
        let target = (spread - prone).normalize_or(-prone);
        let swing = Quat::IDENTITY.slerp(Quat::from_rotation_arc(leg, target), weight);
        let swing =
            Mat4::from_translation(pivot) * Mat4::from_quat(swing) * Mat4::from_translation(-pivot);
        let mut limb = [false; JOINT_COUNT];
        limb[thigh] = true;
        for i in thigh..sk.names.len() {
            limb[i] |= limb[sk.parents[i] as usize];
            if limb[i] {
                transforms[i] = swing * transforms[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rejects_underflowing_glb_header_without_panicking() {
        let bad = *b"glTF\x02\x00\x00\x00\x08\x00\x00\x00";
        assert!(decode(&bad).is_none());
    }

    #[test]
    #[ignore = "requires local SupraSurfer GLB and Hyper motion mounts"]
    fn mounted_island_rigs_use_authored_combat_and_settle() {
        let mut animation = IslandAnimation::default();
        animation.mount();
        let dir = directory().expect("SupraSurfer character mount");
        let paths = RIGS
            .into_iter()
            .map(|(_, file)| dir.join(file))
            .chain(andreas_path());
        for path in paths {
            let (mesh, _) = decode(&std::fs::read(&path).unwrap()).expect("mounted island donor");
            let skeleton = &mesh.skeleton;
            let joint_position = |pose: &BonePaletteUniform, name| {
                let index = skeleton
                    .names
                    .iter()
                    .position(|joint| joint == name)
                    .unwrap();
                let bind = skeleton.inv_binds[index].inverse().w_axis.truncate();
                Mat4::from_cols_array_2d(&pose.mats[index]).transform_point3(bind)
            };
            let idle = Motion::ground(0.1, 0.0, 0.0);
            let ready = animation.palette(skeleton, idle);
            let mut actions = Vec::new();
            for action in [
                idle.with_combat_action(Some(0.22), None, None),
                idle.with_combat_action(Some(0.50), None, None),
                idle.with_combat_action(None, Some(0.50), None),
                idle.with_combat_action(None, None, Some(1.0)),
            ] {
                let (_, authored) = animation
                    .hyper
                    .as_mut()
                    .unwrap()
                    .sample(skeleton, action)
                    .unwrap();
                assert!(authored, "expected authored island combat action");
                let pose = animation.palette(skeleton, action);
                assert_ne!(ready.mats, pose.mats);
                assert!(
                    pose.mats
                        .iter()
                        .all(|matrix| Mat4::from_cols_array_2d(matrix).is_finite())
                );
                actions.push(pose);
            }
            let [windup, punch, _hit, fallen]: [_; 4] = actions.try_into().ok().unwrap();
            let travel = ["LeftHand", "RightHand"]
                .into_iter()
                .map(|joint| joint_position(&windup, joint).distance(joint_position(&punch, joint)))
                .fold(0.0f32, f32::max);
            assert!(
                travel > 0.15,
                "the strike needs a clear change between windup and contact"
            );
            let standing_head = joint_position(&ready, "Head").y;
            let fallen_head = joint_position(&fallen, "Head").y;
            assert!(
                fallen_head < standing_head * 0.35,
                "the defeated actor should be down on the ground"
            );
            let settled =
                animation.palette(skeleton, idle.with_combat_action(None, None, Some(2.0)));
            assert_eq!(
                fallen.mats, settled.mats,
                "the defeated pose should hold its last frame"
            );
            eprintln!(
                "{}: windup to contact {:.2} m, settled head {:.2} m",
                path.display(),
                travel,
                fallen_head
            );
        }
    }

    #[test]
    #[ignore = "requires local SupraSurfer GLBs and the Fernbank motion mount"]
    fn mounted_characters_deform() {
        let mut animation = IslandAnimation::default();
        animation.mount();
        assert!(
            animation.hyper.is_some(),
            "Hyper locomotion mount must load"
        );
        let dir = directory().expect("SupraSurfer character mount");
        let paths = RIGS
            .into_iter()
            .map(|(_, file)| dir.join(file))
            .chain(andreas_path());
        for file in paths {
            let (mesh, pixels) = decode(&std::fs::read(&file).unwrap()).unwrap();
            assert!(pixels.width() > 0);
            let idle = animation.palette(&mesh.skeleton, Motion::ground(0.15, 0.0, 0.0));
            let walk_motion = Motion::ground(0.15, WALK_SPEED, 0.0);
            assert!(
                animation
                    .hyper
                    .as_mut()
                    .unwrap()
                    .sample(&mesh.skeleton, walk_motion)
                    .is_some(),
                "authored Hyper retarget rejected {}",
                file.display()
            );
            let walk = animation.palette(&mesh.skeleton, walk_motion);
            let fallback_walk = palette(&mesh.skeleton, walk_motion, BodyPose::Fallback(None));
            assert_ne!(
                walk.mats,
                fallback_walk.mats,
                "native retarget must be active for {}",
                file.display()
            );
            for frame in 0..60 {
                let pose = animation.palette(
                    &mesh.skeleton,
                    Motion::ground(frame as f32 * 0.16, 0.0, 0.0),
                );
                let posed_joint = |name| {
                    let i = mesh.skeleton.names.iter().position(|n| n == name).unwrap();
                    let bind = mesh.skeleton.inv_binds[i].inverse().w_axis.truncate();
                    Mat4::from_cols_array_2d(&pose.mats[i]).transform_point3(bind)
                };
                for (shoulder, elbow, wrist) in [
                    ("LeftArm", "LeftForeArm", "LeftHand"),
                    ("RightArm", "RightForeArm", "RightHand"),
                ] {
                    let shoulder = posed_joint(shoulder);
                    let arm = posed_joint(elbow) - shoulder;
                    let hand = posed_joint(wrist) - shoulder;
                    assert!(
                        arm.normalize().dot(Vec3::NEG_Y) > 0.85
                            && hand.normalize().dot(Vec3::NEG_Y) > 0.85,
                        "idle arms must point down on {} at frame {frame}: {arm:?}, {hand:?}",
                        file.display(),
                    );
                }
            }
            let mut state = MotionState::default();
            let ground =
                animation.remote_motion(&mut state, 1, 0.0, Vec3::ZERO, true, false, false);
            let takeoff =
                animation.remote_motion(&mut state, 1, 0.07, Vec3::Y * 6.0, false, false, false);
            let fall = animation.remote_motion(
                &mut state,
                1,
                0.60,
                Vec3::NEG_Y * 6.0,
                false,
                false,
                false,
            );
            animation.remote_motion(&mut state, 1, 0.65, Vec3::ZERO, true, false, false);
            let recovery =
                animation.remote_motion(&mut state, 1, 0.75, Vec3::ZERO, true, false, false);
            assert!(takeoff.airborne > 0.5 && takeoff.rising > fall.rising);
            assert!(recovery.landing > 0.5 && recovery.airborne < fall.airborne);
            let mut last_pose = animation.palette(&mesh.skeleton, ground);
            for motion in [takeoff, fall, recovery] {
                let pose = animation.palette(&mesh.skeleton, motion);
                assert_ne!(last_pose.mats, pose.mats);
                last_pose = pose;
            }
            for frame in 0..32 {
                let pose = animation.palette(
                    &mesh.skeleton,
                    Motion::ground(frame as f32 * 0.035, RUN_SPEED, 0.0),
                );
                let lowest = ["LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"]
                    .into_iter()
                    .filter(|name| mesh.skeleton.names.iter().any(|joint| joint == name))
                    .map(|name| {
                        let i = mesh.skeleton.names.iter().position(|n| n == name).unwrap();
                        let foot = mesh.skeleton.inv_binds[i].inverse().w_axis.truncate();
                        Mat4::from_cols_array_2d(&pose.mats[i])
                            .transform_point3(foot)
                            .y
                            - foot.y
                    })
                    .fold(f32::INFINITY, f32::min);
                assert!(lowest.abs() < 1e-5);
            }
            for name in ["LeftUpLeg", "RightUpLeg", "LeftArm", "RightArm"] {
                let i = mesh.skeleton.names.iter().position(|n| n == name).unwrap();
                assert_ne!(idle.mats[i], walk.mats[i]);
                assert!(Mat4::from_cols_array_2d(&walk.mats[i]).is_finite());
            }
            for speed in [WALK_SPEED, RUN_SPEED] {
                let mut cycle = Motion::ground(0.0, speed, 0.0);
                cycle.phase = 0.999;
                let end = animation.palette(&mesh.skeleton, cycle);
                cycle.phase = 0.001;
                let start = animation.palette(&mesh.skeleton, cycle);
                for i in 0..mesh.skeleton.names.len() {
                    let end = Mat4::from_cols_array_2d(&end.mats[i]);
                    let start = Mat4::from_cols_array_2d(&start.mats[i]);
                    let bind = mesh.skeleton.inv_binds[i].inverse().w_axis.truncate();
                    assert!(
                        end.transform_point3(bind)
                            .distance(start.transform_point3(bind))
                            < 0.055,
                        "gait wrap popped in {} at {}",
                        file.display(),
                        mesh.skeleton.names[i]
                    );
                }
            }
        }
    }
}
