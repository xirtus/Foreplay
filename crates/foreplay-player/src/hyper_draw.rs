// SPDX-License-Identifier: MPL-2.0
//! Offscreen and interactive presentation share the same game and rendering code.
use crate::{hyper_actor::HyperActor, hyper_geometry::HyperGeometry, hyper_land::Land};
use crate::{
    fernbank_grade::{FernbankGradeParams, FernbankGradePass},
    fernbank_vfx_pass::{FernbankVfxPass, sun_tint_for_sky},
    fernbank_world_props::{
        CookedMeshId, EnemyModelArchetype, EnemyTelegraphState, FernbankWorldPropsPass,
        OceanWildlifeKind, PropVertex, VoyagerOpticModelKind, VoyagerWeaponModelKind,
        material_kind,
    },
    hyper_actor::Residents,
    hyper_light::{Optics, sunlight},
    hyper_signs::Signs,
    showcase_draw::look_at,
};
use bevy_math::{Mat3, Mat4, Quat, Vec3, proj};
use foreplay_core::rea_living_ecosystems::{
    BirdSpecies, OceanGpuTransform, OceanSpecies, SkyFlockOutput,
};
use foreplay_player::{
    asset_profile::{AssetProfile, AssetResolver},
    hyper::session::Campaign,
};
use std::path::Path;
use wgpu::*;

#[path = "hyper_cable.rs"]
mod cable;
#[path = "hyper_climate.rs"]
pub(crate) mod climate;
#[path = "hyper_flora.rs"]
mod flora;
#[path = "hyper_wisp.rs"]
mod wisp;
const SAMPLES: u32 = 1;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Lens {
    pub eye: Vec3,
    pub focus: Vec3,
    pub fov: f32,
    pub hour: f64,
    pub time: f64,
}

#[path = "hyper_precache.rs"]
pub(crate) mod precache;

struct WaterfallLayerStaging {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    foam_weights: Vec<f32>,
    indices: Vec<u32>,
    alpha: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FernbankVoyagerViewState {
    pub show_viewmodel: bool,
    pub weapon: VoyagerWeaponModelKind,
    pub optic: VoyagerOpticModelKind,
    pub optic_idx: u8,
    pub ads_blend: f32,
    pub recoil: f32,
}

impl Default for FernbankVoyagerViewState {
    fn default() -> Self {
        Self {
            show_viewmodel: false,
            weapon: VoyagerWeaponModelKind::Carbine,
            optic: VoyagerOpticModelKind::IronSights,
            optic_idx: 0,
            ads_blend: 0.0,
            recoil: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FernbankCookedPoseSnapshot {
    pub vehicle_archetype: crate::fernbank_vehicles::VehicleArchetype,
    pub vehicle_pos: [f32; 3],
    pub vehicle_yaw_rad: f32,
    pub vehicle_pitch_rad: f32,
    pub vehicle_roll_rad: f32,
    pub vehicle_ride_height_m: f32,
    pub snowboard_pos: [f32; 3],
    pub snowboard_yaw_rad: f32,
    pub snowboard_pitch_rad: f32,
    pub snowboard_roll_rad: f32,
    pub skateboard_pos: [f32; 3],
    pub skateboard_yaw_rad: f32,
    pub skateboard_pitch_rad: f32,
    pub skateboard_roll_rad: f32,
    pub water_surface_y: f32,
}

fn discover_fernbank_props_dir(overrides: &AssetResolver) -> Option<std::path::PathBuf> {
    if let Some(p) = overrides
        .override_root()
        .map(|r| r.join("props"))
        .filter(|p| p.is_dir())
    {
        return Some(p);
    }
    let rel = std::path::Path::new("port_mounts/fernbank/props");
    if rel.is_dir() {
        return Some(rel.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            let cand = anc.join("port_mounts/fernbank/props");
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }
    let manifest_cand = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/fernbank/props");
    manifest_cand.is_dir().then_some(manifest_cand)
}

fn vehicle_model_matrix(
    pos: [f32; 3],
    yaw_rad: f32,
    pitch_rad: f32,
    roll_rad: f32,
    ride_height_m: f32,
) -> Mat4 {
    let (sy, cy) = yaw_rad.sin_cos();
    let (sp, cp) = pitch_rad.sin_cos();
    let (sr, cr) = roll_rad.sin_cos();
    let f0 = Vec3::new(sy, 0.0, cy);
    let r0 = Vec3::new(cy, 0.0, -sy);
    let u0 = Vec3::Y;
    let f1 = (f0 * cp + u0 * sp).normalize_or(Vec3::Z);
    let u1 = (u0 * cp - f0 * sp).normalize_or(Vec3::Y);
    let r2 = (r0 * cr - u1 * sr).normalize_or(Vec3::X);
    let u2 = (r0 * sr + u1 * cr).normalize_or(Vec3::Y);
    let origin = Vec3::from_array(pos) - u2 * ride_height_m;
    Mat4::from_cols(
        r2.extend(0.0),
        u2.extend(0.0),
        f1.extend(0.0),
        origin.extend(1.0),
    )
}

pub(crate) struct Renderer {
    pub(crate) bank: precache::Bank,
    features: precache::Features,
    pub(crate) save_preview: Option<Texture>,
    pub(crate) lens: Option<Lens>,
    // Thin placards have no camera collision. Keep nearby ones from
    // obscuring the subject when the camera crosses a board.
    placards: Vec<(usize, Mat4)>,
    surface: HyperGeometry,
    outliner: Option<crate::hyper_geometry::outliner::Outliner>,
    gallery_icon: Option<TextureView>,
    rail: Option<cable::Rail>,
    land: Land,
    grove: Option<flora::Grove>,
    cover_archive: std::path::PathBuf,
    format: TextureFormat,
    profile: AssetProfile,
    grade: Option<FernbankGradePass>,
    grade_target: Option<([u32; 2], TextureView)>,
    vfx: Option<FernbankVfxPass>,
    world_props: Option<Box<FernbankWorldPropsPass>>,
    fernbank_waterfall_layers: Vec<WaterfallLayerStaging>,
    fernbank_flood_surge: f32,
    fernbank_zone_name: &'static str,
    fernbank_mode_pill: Option<String>,
    fernbank_camera_override: Option<(Vec3, Vec3, f32)>,
    vfx_last_time: Option<f64>,
    vfx_last_buttons: u32,
    fernbank_enemies: crate::fernbank_enemies::FernbankEnemyOverlay,
    fernbank_enemy_snapshots: Vec<crate::fernbank_enemies::EnemyVisualSnapshot>,
    fernbank_enemy_actor: Option<HyperActor>,
    fernbank_enemy_instances: Vec<crate::hyper_actor::ActorInstance>,
    fernbank_ocean_transforms: Vec<OceanGpuTransform>,
    fernbank_sky_transforms: Vec<SkyFlockOutput>,
    fernbank_voyager_view: FernbankVoyagerViewState,
    fernbank_cooked_poses: FernbankCookedPoseSnapshot,
    fernbank_show_zone_map: bool,
    fernbank_lens_wetness: f32,
    fernbank_camera_offset: Vec3,
    last_clip: Option<(Mat4, Vec3)>,
    smooth_fov: Option<f32>,
    smooth_fov_time: Option<f64>,
    pub(crate) sky: climate::Atmosphere,
    pub(crate) golden: bool,
    pub(crate) actor: HyperActor,
    pub(crate) optics: Optics,
    pub(crate) follow: Option<f32>,
    pub(crate) link: crate::hyper_link::Link,
    signs: Signs,
    wisps: Option<wisp::Wisps>,
    pub(crate) residents: Residents,
    pub(crate) ui: egui::Context,
    hud: egui_wgpu::Renderer,
}
pub(crate) fn scale([x, y]: [u32; 2]) -> f32 {
    (x as f32 / 1280.).min(y as f32 / 720.).clamp(0.34, 3.)
}

/// Exponentially smooth the horizontal FOV under `AssetProfile::Fernbank` so
/// 3P <-> 1P perspective toggles glide smoothly over ~0.2 s instead of snapping.
fn blend_smooth_fov(current: Option<f32>, target: f32, dt: f32) -> f32 {
    const TAU_SECONDS: f32 = 0.065;
    let Some(cur) = current else {
        return target;
    };
    if !cur.is_finite() || !dt.is_finite() || dt > 0.5 {
        return target;
    }
    if dt <= 0.0 {
        return cur;
    }
    let alpha = 1.0 - (-dt / TAU_SECONDS).exp();
    let next = cur + (target - cur) * alpha;
    if (target - next).abs() < 0.05 {
        target
    } else {
        next
    }
}
/// Compute the world-space muzzle origin and normalized aim direction for a Fernbank 3D combat tracer.
fn fernbank_muzzle_ray(
    eye: Vec3,
    look: Vec3,
    player_pos: Vec3,
    first_person: bool,
) -> (Vec3, Vec3) {
    let forward = (look - eye).try_normalize().unwrap_or(Vec3::NEG_Z);
    let right = forward.cross(Vec3::Y).try_normalize().unwrap_or(Vec3::X);
    let origin = if first_person {
        eye + forward * 0.55 + right * 0.14 - Vec3::Y * 0.10
    } else {
        player_pos + Vec3::Y * 1.38 + forward * 0.45 + right * 0.22
    };
    (origin, forward)
}
/// Keep the angler, rod tip and float in one shot, including at a strike.
/// The camera never steers the player, and either bank can block a shoulder.
fn angling(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if game.player.first_person || !game.play.walking() {
        return None;
    }
    use foreplay_player::hyper::session::FieldKind;
    let site = game
        .field_sites()
        .find(|s| s.kind == FieldKind::Shore && s.planted)?;
    let float = site
        .position
        .with_y(game.water_surface_at(site.position)? + 0.1)
        - Vec3::Z * 5.5;
    let hands = game.player.position + Vec3::Y * 1.21;
    let dir = (float - hands).with_y(0.).try_normalize()?;
    let side = dir.cross(Vec3::Y);
    let center = hands.lerp(float, 0.38) + Vec3::Y * 0.22;
    let reach = (float - hands).length().clamp(3.3, 9.);
    for bias in [1., -1.] {
        let eye = hands + side * (bias * reach * 0.72) - dir * (reach * 0.43) + Vec3::Y * 1.58;
        if [hands, float].iter().all(|target| {
            (0..18).all(|i| !game.floor.obstructed(eye.lerp(*target, i as f32 / 20.)))
        }) {
            return Some((
                eye,
                center,
                2. * (0.61f32.max(0.34 * ratio)).atan().to_degrees(),
            ));
        }
    }
    None
}
/// Frame both participants on the same side of the eyeline. Recheck both
/// sight lines against the dynamic floor so walls and doors remain solid.
fn conversation(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if game.player.first_person {
        return None;
    }
    let pivot = game.play.speaking_pivot()?;
    let actor = game.player.position;
    let delta = (pivot - actor).with_y(0.);
    if !(0.35..=3.4).contains(&delta.length()) {
        return None;
    }
    let along = delta.normalize();
    let side = along.cross(Vec3::Y);
    let a = actor + Vec3::Y * 1.48;
    let b = pivot + Vec3::Y * 0.58;
    let center = a.lerp(b, 0.53);
    let distance = 1.23 + delta.length() * 0.79;
    for weight in [0.28, -0.29, 0.53] {
        for sign in [1., -1.] {
            let view = (side * sign - along * weight).normalize();
            let eye = center + view * distance + Vec3::Y * 0.16;
            let clear =
                |aim: Vec3| (0..18).all(|i| !game.floor.obstructed(eye.lerp(aim, i as f32 / 20.)));
            if clear(a) && clear(b) {
                let angle = 2. * (0.49f32.max(ratio * 0.265)).atan().to_degrees();
                return Some((eye, center, angle));
            }
        }
    }
    None
}
// Keep the station mouth between the order list and the recipe card.
// The camera may sit on either shoulder. Stop before clipping a nearby wall.
fn hearth_camera(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if game.player.first_person {
        return None;
    }
    let (fire, front, ceramic) = game.focused_hearth()?;
    let delta = (game.player.position - fire).with_y(0.);
    if !(0.2..=4.).contains(&delta.length()) {
        return None;
    }
    let side = front.cross(Vec3::Y);
    let target = fire + Vec3::Y * 0.14;
    let views = if ceramic {
        [
            (1.25, 1.23),
            (-1.25, 1.23),
            (1.55, 0.38),
            (-1.55, 0.38),
            (0., 1.55),
        ]
    } else {
        [
            (0.6, 1.65),
            (-0.65, 1.65),
            (0., 1.55),
            (0.57, 1.),
            (-0.63, 1.),
        ]
    };
    for (sx, back) in views {
        let eye =
            target + front * back + side * sx + Vec3::Y * if ceramic { 0.68 } else { 0.27 * back };
        let dir = (target - eye).normalize();
        let across = dir.cross(Vec3::Y).normalize();
        // Close to the furnace the registered collision box reaches above
        // the tray surface, which remains visible at the top of the real mesh.
        let samples = if ceramic { 13 } else { 18 };
        if !(0..samples).all(|i| {
            let q = eye.lerp(target, i as f32 / 25.);
            (q - game.player.position).with_y(0.).length_squared() > 0.27
                && !game.floor.obstructed(q)
        }) {
            continue;
        }
        let tan = (0.355 * ratio).max(0.56);
        let shift = tan * eye.distance(target);
        let center = target - across * shift * 0.29 + Vec3::Y * 0.045;
        return Some((eye, center, 2. * tan.atan().to_degrees()));
    }
    None
}

// Keep the moving grip, platform edge and both hands in frame, even
// while the follow camera would look directly along the cable.
fn crossing(game: &Campaign, ratio: f32) -> Option<(Vec3, Vec3, f32)> {
    if !game.riding() || game.player.first_person {
        return None;
    }
    let [a, b] = game.zipline()?;
    let dir = (b - a).with_y(0.).normalize_or_zero();
    let side = dir.cross(Vec3::Y);
    let focus = game.player.position + Vec3::Y * 1.13;
    for sign in [-1., 1.] {
        let eye = focus + side * sign * 4.0 - dir * 1.42 + Vec3::Y * 0.72;
        if (0..24).all(|i| !game.floor.obstructed(focus.lerp(eye, i as f32 / 23.))) {
            let fov = 2. * (0.40 * ratio).max(0.52).atan().to_degrees();
            return Some((eye, focus + dir * 0.32, fov));
        }
    }
    None
}

impl Renderer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepared_with_overrides(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        archive: &Path,
        root: &Path,
        game: &Campaign,
        golden: bool,
        overrides: &AssetResolver,
    ) -> Result<Self, String> {
        if overrides.profile() == AssetProfile::Hyper {
            return Self::prepared(d, q, format, archive, root, game, golden);
        }
        let mut renderer = Self::new_with_overrides(d, q, format, archive, root, game, overrides)?;
        renderer.prewarm(d, golden)?;
        Ok(renderer)
    }

    pub(crate) fn new(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        archive: &Path,
        root: &Path,
        game: &Campaign,
    ) -> Result<Self, String> {
        Self::new_with_overrides(d, q, format, archive, root, game, &AssetResolver::hyper())
    }

    pub(crate) fn new_with_overrides(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        archive: &Path,
        root: &Path,
        game: &Campaign,
        overrides: &AssetResolver,
    ) -> Result<Self, String> {
        let sky = climate::Atmosphere::open(archive)?;
        let meshes = archive.join("scene/meshes");
        let mut draws: Vec<_> = game.placements.iter().map(|p| p.draw()).collect();
        let mut dynamic = game.play.build_assets();
        crate::hyper_geometry::field::gates::mount(game, &mut draws, &mut dynamic);
        crate::hyper_geometry::field::mount(game, &mut dynamic);
        if game.replica_triggers().next().is_some() {
            dynamic.push((1_000_001, Vec::new()));
        }
        dynamic.extend(
            game.play
                .field_tool_meshes()
                .into_iter()
                .map(|asset| (asset, Vec::new())),
        );
        let rail = game
            .zipline()
            .map(|ends| cable::Rail::mount(ends, &mut dynamic));
        let profile = overrides.profile();
        let scene_format = if profile == AssetProfile::Fernbank {
            TextureFormat::Rgba16Float
        } else {
            format
        };
        let mut surface =
            HyperGeometry::mounted(d, q, scene_format, SAMPLES, &meshes, &draws, &dynamic)?;
        surface.index_world(game)?;
        if let Some((index, _, _)) = game.water {
            surface.hide(index);
        }
        let actor = HyperActor::new(d, q, scene_format, SAMPLES, archive, root)?;
        let fernbank_enemy_actor = if profile == AssetProfile::Fernbank {
            Some(HyperActor::body_with_overrides(
                d,
                q,
                scene_format,
                SAMPLES,
                archive,
                root,
                "2855",
                overrides,
            )?)
        } else {
            None
        };
        let mut optics = Optics::new(d, scene_format)?;
        let (grade, vfx, world_props) = if profile == AssetProfile::Fernbank {
            optics.set_fernbank_hdr(true);
            let mut props_pass = Box::new(FernbankWorldPropsPass::new(
                d,
                scene_format,
                TextureFormat::Depth32Float,
            )?);
            if let Some(props_dir) = discover_fernbank_props_dir(overrides) {
                props_pass.load_cooked_props_from_dir(d, &props_dir);
            }
            (
                Some(FernbankGradePass::new_hdr(d, scene_format, format)?),
                Some(FernbankVfxPass::new(
                    d,
                    scene_format,
                    TextureFormat::Depth32Float,
                )?),
                Some(props_pass),
            )
        } else {
            (None, None, None)
        };
        let residents = Residents::new(
            d,
            q,
            scene_format,
            SAMPLES,
            archive,
            root,
            &game.world.scene,
            overrides,
        )?;
        let signs = Signs::new(d, q, scene_format, SAMPLES, game)?;
        let mut land = Land::new(
            d,
            q,
            scene_format,
            SAMPLES,
            game.floor.landscape.as_ref(),
            game.water.map(|(_, h, r)| (h, r)),
            game.pools(),
            &surface.detail.layout,
        )?;
        if profile == AssetProfile::Fernbank {
            land.enable_coastal_shoaling_waves(true, 0.55, 4.8);
        }
        println!(
            "{}   {} mesh instances   {} absent   {} triangles before culling   {} colliders",
            game.world.scene.name,
            surface.loaded,
            surface.missing,
            surface.triangles,
            game.floor.volumes()
        );
        let ui = egui::Context::default();
        crate::showcase_hud::golden::fonts(&ui);
        let hud = egui_wgpu::Renderer::new(d, format, Default::default());
        Ok(Self {
            lens: None,
            bank: Default::default(),
            features: precache::Features::select(game),
            placards: game
                .placements
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    if p.mesh != 1_000_001
                        || !matches!(p.materials.first(), Some(7117 | 7123 | 7124))
                    {
                        return None;
                    }
                    let m = p.matrix;
                    let size =
                        Vec3::new(m.x_axis.length(), m.y_axis.length(), m.z_axis.length()) * 100.;
                    let narrow = size.x.min(size.y);
                    let inv = m.inverse();
                    let panel = size.z > 0.36 && narrow < 0.22 && p.materials[0] != 7117;
                    let header = size.x.max(size.y) > 3.
                        && size.z <= 0.85
                        && narrow <= 1.25
                        && p.materials[0] != 7123;
                    ((panel || header) && inv.is_finite()).then_some((i, inv))
                })
                .collect(),
            surface,
            outliner: None,
            gallery_icon: crate::hyper_geometry::outliner::Outliner::icon(
                d,
                q,
                archive,
                game,
                scene_format,
            )?,
            rail,
            sky,
            grove: None,
            cover_archive: archive.to_owned(),
            save_preview: None,
            format: scene_format,
            profile,
            grade,
            grade_target: None,
            vfx,
            world_props,
            fernbank_waterfall_layers: Vec::new(),
            fernbank_flood_surge: 0.0,
            fernbank_zone_name: "COASTAL BAY",
            fernbank_mode_pill: None,
            fernbank_camera_override: None,
            vfx_last_time: None,
            vfx_last_buttons: 0,
            fernbank_enemies: {
                let mut overlay = crate::fernbank_enemies::FernbankEnemyOverlay::new();
                overlay.use_3d_meshes = profile == AssetProfile::Fernbank;
                overlay
            },
            fernbank_enemy_snapshots: Vec::new(),
            fernbank_enemy_actor,
            fernbank_enemy_instances: Vec::new(),
            fernbank_ocean_transforms: Vec::new(),
            fernbank_sky_transforms: Vec::new(),
            fernbank_voyager_view: FernbankVoyagerViewState::default(),
            fernbank_cooked_poses: FernbankCookedPoseSnapshot::default(),
            fernbank_show_zone_map: false,
            fernbank_lens_wetness: 0.0,
            fernbank_camera_offset: Vec3::ZERO,
            last_clip: None,
            smooth_fov: None,
            smooth_fov_time: None,
            golden: false,
            land,
            actor,
            ui,
            hud,
            optics,
            follow: None,
            link: crate::hyper_link::Link::new(scene_format, SAMPLES, archive, root),
            signs,
            wisps: game
                .play
                .wayfarer()
                .is_some()
                .then(|| wisp::Wisps::new(d, scene_format)),
            residents,
        })
    }
    /// User interface textures live as long as the player view, across
    /// render worlds. Keep egui's ID allocator and its GPU bindings together.
    pub(crate) fn swap_interface(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.ui, &mut other.ui);
        std::mem::swap(&mut self.hud, &mut other.hud);
    }
    pub(crate) fn reset_residents(&mut self) {
        self.residents.reset();
        self.link.ping_clear();
        self.sky.reset();
        self.smooth_fov = None;
        self.smooth_fov_time = None;
        self.vfx_last_time = None;
        self.vfx_last_buttons = 0;
        self.fernbank_enemies.reset();
        self.fernbank_enemy_snapshots.clear();
        self.fernbank_ocean_transforms.clear();
        self.fernbank_sky_transforms.clear();
        self.fernbank_voyager_view = FernbankVoyagerViewState::default();
        self.fernbank_show_zone_map = false;
        self.fernbank_lens_wetness = 0.0;
        self.fernbank_camera_offset = Vec3::ZERO;
        self.fernbank_camera_override = None;
        self.fernbank_mode_pill = None;
        self.fernbank_waterfall_layers.clear();
        self.fernbank_flood_surge = 0.0;
        self.last_clip = None;
        if let Some(vfx) = &mut self.vfx {
            vfx.clear_tracers();
        }
        if let Some(props) = &mut self.world_props {
            props.clear();
        }
    }
    pub(crate) fn set_fernbank_hud_context(
        &mut self,
        zone_name: &'static str,
        mode_pill: Option<String>,
        camera_override: Option<(Vec3, Vec3, f32)>,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_zone_name = zone_name;
            self.fernbank_mode_pill = mode_pill;
            self.fernbank_camera_override = camera_override;
        }
    }
    pub(crate) fn set_fernbank_ecosystem(
        &mut self,
        ocean: &[OceanGpuTransform],
        sky: &[SkyFlockOutput],
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_ocean_transforms.clear();
            self.fernbank_ocean_transforms.extend_from_slice(ocean);
            self.fernbank_sky_transforms.clear();
            self.fernbank_sky_transforms.extend_from_slice(sky);
        }
    }
    pub(crate) fn set_fernbank_voyager_view(
        &mut self,
        view: FernbankVoyagerViewState,
        show_zone_map: bool,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_voyager_view = view;
            self.fernbank_show_zone_map = show_zone_map;
        }
    }
    pub(crate) fn set_fernbank_cooked_poses(&mut self, poses: FernbankCookedPoseSnapshot) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_cooked_poses = poses;
        }
    }
    pub(crate) fn inject_fernbank_player_wake(
        &mut self,
        world_xz: [f32; 2],
        radius_m: f32,
        velocity_xz: [f32; 2],
        splash_strength: f32,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.land
                .inject_player_wake(world_xz, radius_m, velocity_xz, splash_strength);
        }
    }
    pub(crate) fn inject_fernbank_waterfall_plunge(
        &mut self,
        plunge_xz: [f32; 2],
        cliff_lip_xz: [f32; 2],
        discharge_m3_s: f32,
        flood_surge: f32,
    ) {
        if self.profile == AssetProfile::Fernbank {
            self.land.inject_waterfall_plunge(
                plunge_xz,
                cliff_lip_xz,
                discharge_m3_s,
                flood_surge,
            );
        }
    }
    pub(crate) fn clear_fernbank_world_props(&mut self) {
        self.fernbank_waterfall_layers.clear();
        self.fernbank_camera_override = None;
        self.fernbank_mode_pill = None;
        self.fernbank_ocean_transforms.clear();
        self.fernbank_sky_transforms.clear();
        self.fernbank_voyager_view = FernbankVoyagerViewState::default();
        if let Some(props) = &mut self.world_props {
            props.clear();
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_fernbank_world_props(
        &mut self,
        waterfall: &crate::fernbank_waterfall::WaterfallCascadeMesh,
        flood_surge: f32,
        vehicle_data: &crate::fernbank_vehicles::LiveVehicleRenderData,
        voyager_boxes: &[crate::fernbank_zones::ArenaPropBox],
        sports_meshes: &[crate::fernbank_sports::SportPropMesh],
        time_s: f32,
    ) {
        if self.profile != AssetProfile::Fernbank {
            return;
        }
        let Some(props) = &mut self.world_props else {
            return;
        };
        props.clear();
        self.fernbank_flood_surge = if flood_surge.is_finite() {
            flood_surge.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let push_vehicle_indexed =
            |props: &mut FernbankWorldPropsPass,
             verts: &[crate::fernbank_vehicles::VehicleRenderVertex],
             indices: &[u32],
             mat_kind: f32| {
                for tri in indices.chunks_exact(3) {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
                        continue;
                    }
                    let mk = |v: &crate::fernbank_vehicles::VehicleRenderVertex| {
                        PropVertex::new(
                            Vec3::from_array(v.position),
                            Vec3::from_array(v.normal),
                            [v.position[0] * 0.25, v.position[2] * 0.25],
                            [v.color[0], v.color[1], v.color[2]],
                            v.roughness,
                            v.metallic,
                            0.0,
                            mat_kind,
                            v.color[3],
                        )
                    };
                    props.push_opaque_triangle(mk(&verts[i0]), mk(&verts[i1]), mk(&verts[i2]));
                }
            };

        let push_arena_box = |props: &mut FernbankWorldPropsPass, b: &crate::fernbank_zones::ArenaPropBox| {
            use crate::fernbank_zones::ArenaPropKind;
            let mat = match b.kind {
                ArenaPropKind::RangeFloorPad
                | ArenaPropKind::CoverWall
                | ArenaPropKind::BarrierLow => material_kind::CONCRETE,
                ArenaPropKind::TargetStand
                | ArenaPropKind::TargetPlate
                | ArenaPropKind::TargetHeadPlate
                | ArenaPropKind::ArmoredDrone => material_kind::BRUSHED_STEEL,
                ArenaPropKind::DroneCore => material_kind::EMISSIVE_TECH,
            };
            let rot = Quat::from_rotation_y(b.yaw_rad) * Quat::from_rotation_x(b.pitch_rad);
            props.push_box(
                Vec3::from_array(b.center),
                Vec3::from_array(b.half_extents),
                rot,
                [b.color_rgba[0], b.color_rgba[1], b.color_rgba[2]],
                b.roughness,
                b.metallic,
                b.emissive_strength,
                mat,
            );
        };

        let push_sport_mesh =
            |props: &mut FernbankWorldPropsPass, mesh: &crate::fernbank_sports::SportPropMesh| {
                let (mat, roughness, metallic) = if mesh.label.contains("rail") {
                    (material_kind::BRUSHED_STEEL, 0.24, 0.88)
                } else if mesh.label.contains("kicker")
                    || mesh.label.contains("trench")
                    || mesh.label.contains("snow")
                {
                    (material_kind::SNOW_PACK, 0.68, 0.02)
                } else if mesh.label.contains("quarter_pipe") {
                    (material_kind::CONCRETE, 0.82, 0.06)
                } else {
                    (material_kind::GENERIC_PBR, 0.45, 0.25)
                };
                for tri in mesh.indices.chunks_exact(3) {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= mesh.vertices.len()
                        || i1 >= mesh.vertices.len()
                        || i2 >= mesh.vertices.len()
                    {
                        continue;
                    }
                    let mk = |v: &crate::fernbank_sports::SportPropVertex| {
                        PropVertex::new(
                            Vec3::from_array(v.position),
                            Vec3::from_array(v.normal),
                            v.uv,
                            [v.color[0], v.color[1], v.color[2]],
                            roughness,
                            metallic,
                            0.0,
                            mat,
                            v.color[3],
                        )
                    };
                    props.push_opaque_triangle(
                        mk(&mesh.vertices[i0]),
                        mk(&mesh.vertices[i1]),
                        mk(&mesh.vertices[i2]),
                    );
                }
            };

        let is_static_arena_box = |b: &crate::fernbank_zones::ArenaPropBox| {
            use crate::fernbank_zones::ArenaPropKind;
            matches!(
                b.kind,
                ArenaPropKind::RangeFloorPad | ArenaPropKind::CoverWall | ArenaPropKind::BarrierLow
            )
        };
        let is_dynamic_sport_mesh = |mesh: &crate::fernbank_sports::SportPropMesh| {
            mesh.label.contains("trench") || mesh.label.contains("skateboard")
        };

        // 0. Static GPU Prop Cache (uploaded once to GPU VRAM with zero per-frame re-upload).
        if !props.has_static_opaque() {
            for g in crate::fernbank_waterfall::WaterfallCliffSite::fernbank_coastal_overlook()
                .gorge_prop_boxes()
            {
                use crate::fernbank_waterfall::GorgePropKind;
                let mat = match g.kind {
                    GorgePropKind::PlungeLagoon | GorgePropKind::SpillwayWater => {
                        material_kind::EMISSIVE_TECH
                    }
                    GorgePropKind::OverlookPlatform
                    | GorgePropKind::StoneParapet
                    | GorgePropKind::ApproachRamp
                    | GorgePropKind::GorgeCliffWall => material_kind::CONCRETE,
                    GorgePropKind::SpillwayBed
                    | GorgePropKind::RockLedge
                    | GorgePropKind::PlungeBoulder => material_kind::GENERIC_PBR,
                };
                let rot = Quat::from_rotation_y(g.yaw_rad) * Quat::from_rotation_x(g.pitch_rad);
                let color = [g.color_rgba[0], g.color_rgba[1], g.color_rgba[2]];
                if g.is_ramp {
                    props.push_ramp(
                        Vec3::from_array(g.center),
                        Vec3::from_array(g.half_extents),
                        rot,
                        color,
                        g.roughness,
                        g.metallic,
                        g.emissive_strength,
                        mat,
                    );
                } else {
                    props.push_box(
                        Vec3::from_array(g.center),
                        Vec3::from_array(g.half_extents),
                        rot,
                        color,
                        g.roughness,
                        g.metallic,
                        g.emissive_strength,
                        mat,
                    );
                }
            }
            push_vehicle_indexed(
                props,
                &vehicle_data.world_prop_vertices,
                &vehicle_data.world_prop_indices,
                material_kind::CONCRETE,
            );
            for b in voyager_boxes {
                if is_static_arena_box(b) {
                    push_arena_box(props, b);
                }
            }
            for mesh in sports_meshes {
                if !is_dynamic_sport_mesh(mesh) {
                    push_sport_mesh(props, mesh);
                }
            }
            props.commit_static_opaque();
        }

        // 1. Live 3D Deformable CitySample Vehicle (real cooked FPSKIN01 or procedural fallback) + debris.
        let poses = self.fernbank_cooked_poses;
        let veh_cooked_id = match poses.vehicle_archetype {
            crate::fernbank_vehicles::VehicleArchetype::ApexGT => CookedMeshId::VehicleChallenger,
            crate::fernbank_vehicles::VehicleArchetype::VanguardMuscle => {
                CookedMeshId::VehicleBmw1m
            }
            crate::fernbank_vehicles::VehicleArchetype::Outlander4x4 => {
                CookedMeshId::VehicleGuntruck
            }
        };
        if props.has_cooked_mesh(veh_cooked_id) {
            let veh_model = vehicle_model_matrix(
                poses.vehicle_pos,
                poses.vehicle_yaw_rad,
                poses.vehicle_pitch_rad,
                poses.vehicle_roll_rad,
                poses.vehicle_ride_height_m,
            );
            props.push_cooked_instance(veh_cooked_id, veh_model, None, None);
        } else {
            push_vehicle_indexed(
                props,
                &vehicle_data.chassis_vertices,
                &vehicle_data.chassis_indices,
                material_kind::CAR_PAINT,
            );
            push_vehicle_indexed(
                props,
                &vehicle_data.wheel_vertices,
                &vehicle_data.wheel_indices,
                material_kind::TIRE_RUBBER,
            );
        }
        push_vehicle_indexed(
            props,
            &vehicle_data.debris_vertices,
            &vehicle_data.debris_indices,
            material_kind::CAR_PAINT,
        );

        // 2. Live 3D Voyager Tactical Arena pop-up steel targets & 3 orbiting Nighthawk drones.
        for b in voyager_boxes {
            if !is_static_arena_box(b) {
                if b.kind == crate::fernbank_zones::ArenaPropKind::ArmoredDrone
                    && props.has_cooked_mesh(CookedMeshId::VoyagerNighthawkDrone)
                {
                    let rot = Quat::from_rotation_y(b.yaw_rad) * Quat::from_rotation_x(b.pitch_rad);
                    let model = Mat4::from_rotation_translation(rot, Vec3::from_array(b.center));
                    let tint = (b.emissive_strength > 0.0).then_some([1.0, 0.55, 0.22]);
                    props.push_cooked_instance(
                        CookedMeshId::VoyagerNighthawkDrone,
                        model,
                        tint,
                        None,
                    );
                } else {
                    push_arena_box(props, b);
                }
            }
        }

        // 3. Live 3D X-Tricky snowboard & carved trenches + Skate3 carbon skateboard.
        if props.has_cooked_mesh(CookedMeshId::SportSnowboard) {
            let snow_rot = Quat::from_rotation_y(-poses.snowboard_yaw_rad)
                * Quat::from_rotation_x(poses.snowboard_pitch_rad)
                * Quat::from_rotation_z(poses.snowboard_roll_rad);
            let snow_pos = Vec3::from_array(poses.snowboard_pos) + snow_rot * Vec3::new(0.0, 0.03, 0.0);
            props.push_cooked_instance(
                CookedMeshId::SportSnowboard,
                Mat4::from_rotation_translation(snow_rot, snow_pos),
                None,
                None,
            );
        }
        for mesh in sports_meshes {
            if mesh.label == "skate3_live_skateboard"
                && props.has_cooked_mesh(CookedMeshId::SportSkateboard)
            {
                let skate_rot = Quat::from_rotation_y(-poses.skateboard_yaw_rad)
                    * Quat::from_rotation_x(poses.skateboard_pitch_rad)
                    * Quat::from_rotation_z(poses.skateboard_roll_rad);
                let skate_pos =
                    Vec3::from_array(poses.skateboard_pos) - skate_rot * Vec3::new(0.0, 0.06, 0.0);
                props.push_cooked_instance(
                    CookedMeshId::SportSkateboard,
                    Mat4::from_rotation_translation(skate_rot, skate_pos),
                    None,
                    None,
                );
            } else if is_dynamic_sport_mesh(mesh) {
                push_sport_mesh(props, mesh);
            }
        }

        // 4. Live 3D Articulated Enemies.
        for enemy in &self.fernbank_enemy_snapshots {
            use foreplay_sim::fernbank_encounter::{EnemyAiBehavior, EnemyArchetype};
            let arch = match enemy.archetype {
                EnemyArchetype::BanditRaider => EnemyModelArchetype::BanditRaider,
                EnemyArchetype::ShieldSentinel => EnemyModelArchetype::ShieldSentinel,
                EnemyArchetype::WildWolf => EnemyModelArchetype::WildWolf,
                EnemyArchetype::CoastalStalker => EnemyModelArchetype::CoastalStalker,
            };
            let state = if !enemy.is_alive() {
                EnemyTelegraphState::Defeated
            } else if enemy.behavior == EnemyAiBehavior::Staggered
                || enemy.counter_crit_window_ticks > 0
            {
                EnemyTelegraphState::Staggered
            } else if matches!(enemy.behavior, EnemyAiBehavior::Telegraphing { .. }) {
                EnemyTelegraphState::Windup
            } else {
                EnemyTelegraphState::Patrol
            };
            let facing_yaw = (-enemy.facing.x).atan2(-enemy.facing.z);
            if enemy.archetype != EnemyArchetype::WildWolf && self.fernbank_enemy_actor.is_some() {
                props.push_ground_telegraph_ring(
                    enemy.position,
                    facing_yaw,
                    arch,
                    state,
                    time_s,
                );
            } else {
                props.push_articulated_enemy(
                    enemy.position,
                    facing_yaw,
                    arch,
                    state,
                    enemy.health_fraction(),
                    time_s,
                );
            }
        }

        // 5. Live 3D Ocean Wildlife (Hammerhead Sharks & Sea Turtles, with procedural fallback).
        for animal in &self.fernbank_ocean_transforms {
            let cooked_id = match animal.species {
                OceanSpecies::CoastalDolphin | OceanSpecies::DeepLeviathan => {
                    CookedMeshId::WildlifeHammerheadShark
                }
                OceanSpecies::SchoolingFish | OceanSpecies::MantaRay => {
                    CookedMeshId::WildlifeSeaTurtle
                }
            };
            if props.has_cooked_mesh(cooked_id) {
                let tail_sway =
                    Quat::from_rotation_y((time_s * 3.5 + animal.swim_tail_phase).sin() * 0.08);
                let model = Mat4::from_scale_rotation_translation(
                    Vec3::splat(animal.scale.max(0.2)),
                    animal.rotation * tail_sway,
                    animal.position,
                );
                props.push_cooked_instance(cooked_id, model, None, None);
            } else {
                let kind = match animal.species {
                    OceanSpecies::CoastalDolphin | OceanSpecies::DeepLeviathan => {
                        OceanWildlifeKind::Dolphin
                    }
                    OceanSpecies::SchoolingFish | OceanSpecies::MantaRay => {
                        OceanWildlifeKind::ReefFish
                    }
                };
                let fwd = animal.rotation * Vec3::NEG_Z;
                let yaw = (-fwd.x).atan2(-fwd.z);
                let pitch = fwd.y.clamp(-0.99, 0.99).asin();
                props.push_dolphin_or_fish(
                    animal.position,
                    yaw,
                    pitch,
                    kind,
                    animal.scale,
                    time_s + animal.swim_tail_phase * 0.15,
                );
            }
        }

        // 6. Live 3D Sky Seagulls & Pelicans.
        for bird in &self.fernbank_sky_transforms {
            let fwd = bird.rotation * Vec3::NEG_Z;
            let yaw = (-fwd.x).atan2(-fwd.z);
            let scale = match bird.species {
                BirdSpecies::CoastalSeagull => 1.0,
                BirdSpecies::BrownPelican => 1.35,
            };
            props.push_seagull(
                bird.position,
                yaw,
                bird.soaring_bank_rad,
                scale,
                bird.wing_flap_phase,
            );
        }

        // 7. Anchored Coastal Bay Yacht & Channel Buoys (with subtle ocean wave heave/roll).
        let water_y = poses.water_surface_y;
        if props.has_cooked_mesh(CookedMeshId::CoastalYacht) {
            let yacht_heave = (time_s * 0.85).sin() * 0.14;
            let yacht_roll = (time_s * 0.65).cos() * 0.025;
            let yacht_rot = Quat::from_rotation_y(-0.55) * Quat::from_rotation_z(yacht_roll);
            props.push_cooked_instance(
                CookedMeshId::CoastalYacht,
                Mat4::from_rotation_translation(yacht_rot, Vec3::new(26.0, water_y + yacht_heave, 38.0)),
                None,
                None,
            );
        }
        if props.has_cooked_mesh(CookedMeshId::CoastalBuoy) {
            for (idx, (bx, bz)) in [(12.0_f32, 24.0_f32), (-14.0_f32, 32.0_f32)]
                .iter()
                .enumerate()
            {
                let phase = time_s * 1.4 + idx as f32 * 1.9;
                let bob_y = phase.sin() * 0.09;
                let sway = Quat::from_rotation_z(phase.cos() * 0.07)
                    * Quat::from_rotation_x((phase * 0.8).sin() * 0.06);
                props.push_cooked_instance(
                    CookedMeshId::CoastalBuoy,
                    Mat4::from_rotation_translation(sway, Vec3::new(*bx, water_y + bob_y, *bz)),
                    None,
                    None,
                );
            }
        }

        // 4. Stage live 3D Translucent Waterfall Curtain + rock-ledge splashes for post-water draw.
        self.fernbank_waterfall_layers.clear();
        let stage_ribbon = |verts: &[crate::fernbank_waterfall::WaterfallVertex],
                            indices: &[u32],
                            alpha: f32|
         -> WaterfallLayerStaging {
            let mut positions = Vec::with_capacity(verts.len());
            let mut normals = Vec::with_capacity(verts.len());
            let mut uvs = Vec::with_capacity(verts.len());
            let mut foam_weights = Vec::with_capacity(verts.len());
            for v in verts {
                positions.push(v.position);
                normals.push(v.normal);
                uvs.push(v.uv);
                foam_weights.push(v.foam_weight);
            }
            WaterfallLayerStaging {
                positions,
                normals,
                uvs,
                foam_weights,
                indices: indices.to_vec(),
                alpha,
            }
        };
        if !waterfall.indices.is_empty() {
            self.fernbank_waterfall_layers.push(stage_ribbon(
                &waterfall.vertices,
                &waterfall.indices,
                0.90,
            ));
        }
        for ledge in &waterfall.ledge_splashes {
            if !ledge.indices.is_empty() {
                self.fernbank_waterfall_layers.push(stage_ribbon(
                    &ledge.vertices,
                    &ledge.indices,
                    0.82,
                ));
            }
        }
    }
    pub(crate) fn set_fernbank_enemies(
        &mut self,
        director: &foreplay_sim::fernbank_encounter::FernbankEncounterDirector,
    ) {
        if self.profile == AssetProfile::Fernbank {
            crate::fernbank_enemies::snapshot_enemies_from_director(
                director,
                &mut self.fernbank_enemy_snapshots,
            );
        }
    }
    pub(crate) fn clear_fernbank_enemies(&mut self) {
        self.fernbank_enemy_snapshots.clear();
    }
    pub(crate) fn set_fernbank_micro_camera(&mut self, lens_wetness: f32, camera_offset: Vec3) {
        if self.profile == AssetProfile::Fernbank {
            self.fernbank_lens_wetness = if lens_wetness.is_finite() {
                lens_wetness.clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.fernbank_camera_offset = if camera_offset.is_finite() {
                camera_offset
            } else {
                Vec3::ZERO
            };
        }
    }
    pub(crate) fn spawn_fernbank_tracer(&mut self, origin: Vec3, dir: Vec3, color: [f32; 3]) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_tracer(origin.to_array(), dir.to_array(), color);
        }
    }
    pub(crate) fn spawn_fernbank_tracer_with_lifetime(
        &mut self,
        origin: Vec3,
        dir: Vec3,
        color: [f32; 3],
        max_age_s: f32,
    ) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_tracer_with_lifetime(origin.to_array(), dir.to_array(), color, max_age_s);
        }
    }
    pub(crate) fn spawn_fernbank_muzzle_flash(&mut self, origin: Vec3, dir: Vec3) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_muzzle_flash(origin.to_array(), dir.to_array());
        }
    }
    pub(crate) fn spawn_fernbank_parry_sparks(&mut self, origin: Vec3, normal: Vec3) {
        if let Some(vfx) = &mut self.vfx {
            vfx.spawn_parry_sparks(origin.to_array(), normal.to_array());
        }
    }
    #[cfg(test)]
    pub(crate) fn active_fernbank_tracers(&self) -> usize {
        self.vfx.as_ref().map_or(0, |vfx| vfx.active_tracer_count())
    }
    #[cfg(test)]
    pub(crate) fn clear_fernbank_tracers(&mut self) {
        if let Some(vfx) = &mut self.vfx {
            vfx.clear_tracers();
        }
    }
    pub(crate) fn people(&self) -> (usize, usize) {
        (self.residents.visible(), self.residents.len())
    }
    pub(crate) fn vegetation(&self) -> (usize, usize) {
        self.grove.as_ref().map_or((0, 0), flora::Grove::counts)
    }
    pub(crate) fn stats(&self) -> (usize, usize, usize) {
        (
            self.surface.visible(),
            self.surface.loaded,
            self.surface.missing,
        )
    }
    pub(crate) fn draw(
        &mut self,
        d: &Device,
        q: &Queue,
        output: &Texture,
        game: &Campaign,
        zoom: f32,
        world: bool,
        pins: bool,
        paint: impl FnMut(&mut egui::Ui),
    ) -> Result<(), String> {
        let (w, h) = (output.width(), output.height());
        if w == 0 || h == 0 {
            return Ok(());
        }
        let mut encoder = d.create_command_encoder(&Default::default());
        let screen = output.create_view(&Default::default());
        let game_time = game.tick as f64 / 120.;
        let time = self.lens.map_or(game_time, |l| l.time);
        if world {
            self.prewarm(d, self.golden)?;
            let ratio = w as f32 / h as f32;
            // Mirrors the active camera cut (MovieSceneCameraCutTrack). Preserve
            // roll and the horizontal angle. Use relative coordinates even at
            // the highest camera key so nearby surfaces keep their precision.
            let shot = game.play.cinematic().filter(|_| self.lens.is_none());
            let (mut eye, mut look, target_horizontal, player_cam) = self
                .lens
                .map(|l| (l.eye, l.focus, l.fov, false))
                .or_else(|| {
                    shot.as_ref().map(|s| {
                        (
                            s.eye,
                            s.eye + s.forward * 25.,
                            s.horizontal_fov.to_degrees(),
                            false,
                        )
                    })
                })
                .or_else(|| angling(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| hearth_camera(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| crossing(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| conversation(game, ratio).map(|(e, l, f)| (e, l, f, false)))
                .or_else(|| {
                    if self.profile == AssetProfile::Fernbank {
                        self.fernbank_camera_override.map(|(ov_eye, ov_look, ov_vfov)| {
                            let horiz = 2.0
                                * ((ov_vfov.to_radians() * 0.5).tan() * ratio)
                                    .atan()
                                    .to_degrees();
                            (ov_eye, ov_look, horiz.clamp(22.0, 112.0), true)
                        })
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| {
                    let (eye, look) = game.camera_facing(zoom, self.follow);
                    (
                        eye,
                        look,
                        if game.player.first_person {
                            if self.profile == AssetProfile::Fernbank {
                                (game.tuning.first_fov + 12.0).min(104.0)
                            } else {
                                game.tuning.first_fov
                            }
                        } else {
                            game.tuning.fov
                        },
                        true,
                    )
                });
            if self.profile == AssetProfile::Fernbank && player_cam {
                eye += self.fernbank_camera_offset;
                look += self.fernbank_camera_offset;
            }
            let horizontal = if self.profile == AssetProfile::Fernbank && player_cam {
                let dt = self
                    .smooth_fov_time
                    .map_or(0.0, |prev| (time - prev).max(0.0) as f32);
                let next = blend_smooth_fov(self.smooth_fov, target_horizontal, dt);
                self.smooth_fov = Some(next);
                self.smooth_fov_time = Some(time);
                next
            } else {
                self.smooth_fov = None;
                self.smooth_fov_time = None;
                target_horizontal
            };
            let vertical = 2. * ((horizontal.to_radians() * 0.5).tan() / ratio).atan();
            let orientation = if let Some(s) = shot {
                let back = -s.forward.normalize();
                let right = s.up.cross(back).normalize();
                let up = back.cross(right);
                Mat4::from_cols(
                    right.extend(0.),
                    up.extend(0.),
                    back.extend(0.),
                    bevy_math::Vec4::W,
                )
                .transpose()
            } else {
                look_at(Vec3::ZERO, look - eye)
            };
            let relative = proj::perspective(vertical, ratio, 0.065, 2250.) * orientation;
            let clip = relative * Mat4::from_translation(-eye);
            if !clip.is_finite() {
                return Err("Invalid camera".into());
            }
            self.last_clip = Some((clip, eye));
            for &(index, node) in &game.pickup_parts {
                self.surface.set_hidden(index, game.play.taken(node));
                let base = game
                    .placements
                    .get(index)
                    .ok_or("Unknown pickup placement")?
                    .matrix;
                self.surface.move_pickup(
                    index,
                    Mat4::from_translation(game.play.pickup_offset(node)) * base,
                )?;
            }
            for (index, model) in game.symbol_motion() {
                self.surface.place(index, model)?;
            }
            for (index, model) in game.floor.doors() {
                self.surface.place(index, model)?;
            }
            if let Some((i, m)) = game.ping_target() {
                self.surface.place(i, m)?;
            }
            self.link.ping_camera(clip, eye, look);
            let sky = if let Some(lens) = self.lens {
                self.sky.scenic(time, lens.hour)
            } else {
                self.sky.update(time, game.play.environment_request());
                self.sky.sample(time)
            };
            self.surface.detail.configure(d, q, self.golden, sky.wet)?;
            self.land.style(self.golden);
            self.land.water_motion(game.player.velocity, w, horizontal);
            self.actor.sun(sky.light);
            self.residents.sun(sky.light);
            self.link.sun(sky.light);
            self.land
                .prepare(q, clip, eye, game.player.position, time as f32, sky);
            let speed = game.player.velocity.with_y(0.).length();
            use crate::hyper_actor::ActorMode;
            use foreplay_physics::expedition::Mode;
            use foreplay_player::hyper::session::{CROUCH, INTERACT};
            self.actor.outfit(d, q, game.play.hero().equipped())?;
            self.link.look(self.actor.look());
            self.actor.equip_jetpack(game.jet);
            self.actor.mode(match game.player.mode {
                _ if game.player.jetpack_active() => ActorMode::Jetpack,
                Mode::Swimming => ActorMode::Swim,
                Mode::Vaulting => ActorMode::Dodge,
                Mode::Recovering => ActorMode::Land,
                Mode::Airborne if game.player.velocity.y > 0. => ActorMode::Jump,
                Mode::Airborne => ActorMode::Fall,
                _ if game.last_command.buttons & INTERACT != 0 => ActorMode::Interact,
                _ if game.last_command.buttons & CROUCH != 0 => ActorMode::Crouch,
                _ => ActorMode::Ground,
            });
            self.actor.context(game);
            let replica = game.replica();
            self.actor.replica(replica);
            let body = if self.lens.is_none() && shot.is_none() {
                self.actor.body_clip(game, clip, eye)
            } else {
                None
            };
            self.actor
                .prepare_player(q, body.unwrap_or(clip), eye, game, speed, game_time);
            let mut props = self
                .rail
                .as_ref()
                .map_or_else(Vec::new, |r| r.props(game.player.position, game.riding()));
            if self.lens.is_none() && !game.player.first_person {
                for (asset, model) in self.actor.equipment_models(&game.play)? {
                    props.push((asset, model, Vec::new()));
                }
            }
            self.link.action(self.actor.action());
            self.link.prepare(d, q, clip, eye, time);
            if self.lens.is_none()
                && !game.player.first_person
                && replica.spawned()
                && let Some(m) = self.actor.head_socket()
            {
                props.push((1_000_001, m, Vec::new()));
            }
            if let Some(m) = self.link.replica_cube() {
                props.push((1_000_001, m, Vec::new()));
            }
            crate::hyper_geometry::field::draw(game, &mut props);
            crate::hyper_geometry::field::gates::present(game, &self.surface, &mut props);
            self.surface.sync_props(game.play.build_draws(), props)?;
            let sun = sunlight(eye, look, sky.light);
            if self.golden && self.features.cover && self.grove.is_none() {
                self.grove = Some(flora::Grove::new(
                    d,
                    q,
                    &self.bank,
                    game,
                    &self.cover_archive,
                )?);
            }
            if let Some(g) = &mut self.grove {
                g.prepare(
                    q,
                    &self.surface,
                    game,
                    flora::Lighting {
                        eye,
                        clip,
                        sun,
                        sky,
                        time: time as f32,
                    },
                )?;
            }
            for (index, pose) in game.moving_display_parts() {
                self.surface.place(index, pose)?;
            }
            let preview = self.residents.showing_treasure();
            for &(i, inv) in &self.placards {
                let model = game.placements[i].matrix;
                let nearest = |pos: Vec3| {
                    let p = inv
                        .transform_point3(pos)
                        .clamp(Vec3::splat(-50.), Vec3::splat(50.));
                    pos.distance_squared(model.transform_point3(p))
                };
                self.surface.set_hidden(
                    i,
                    (!game.player.first_person && nearest(eye) < 2.56)
                        || (preview && nearest(look) < 5.3),
                );
            }
            for (i, enabled) in game.village_parts().chain(game.cube_parts()) {
                self.surface.set_hidden(i, !enabled);
            }
            self.signs.paint_meters(game, &mut self.surface)?;
            for (i, rgb) in game.color_boxes() {
                self.surface.tint(i, rgb)?;
            }
            self.surface.prepare(q, clip, eye, sky.light);
            self.residents.behavior(game);
            self.residents
                .conversation(game.play.narrative_actor(), game.play.narrative_montage());
            self.residents
                .prepare(q, clip, eye, game.player.position, game_time);
            if self.profile == AssetProfile::Fernbank
                && let Some(enemy_actor) = &mut self.fernbank_enemy_actor
            {
                use foreplay_sim::fernbank_encounter::{EnemyAiBehavior, EnemyArchetype};
                enemy_actor.sun(sky.light);
                enemy_actor.prepare_camera(q, clip, eye);
                if self.optics.shadows {
                    enemy_actor.prepare_shadow(q, sun);
                }
                for inst in &mut self.fernbank_enemy_instances {
                    inst.visible = false;
                    inst.casts = false;
                }
                let mut idx = 0usize;
                for enemy in &self.fernbank_enemy_snapshots {
                    if !enemy.is_alive() || enemy.archetype == EnemyArchetype::WildWolf {
                        continue;
                    }
                    if idx >= self.fernbank_enemy_instances.len() {
                        self.fernbank_enemy_instances
                            .push(enemy_actor.create_instance(d));
                    }
                    let facing_yaw = (-enemy.facing.x).atan2(-enemy.facing.z);
                    let rot = Quat::from_rotation_y(facing_yaw + std::f32::consts::FRAC_PI_2);
                    let scale = match enemy.archetype {
                        EnemyArchetype::ShieldSentinel => 1.10,
                        EnemyArchetype::CoastalStalker => 0.95,
                        _ => 1.0,
                    };
                    let xf = Mat4::from_scale_rotation_translation(
                        Vec3::splat(scale),
                        rot,
                        enemy.position,
                    );
                    let (clip_name, weight) = if enemy.behavior == EnemyAiBehavior::Staggered
                        || enemy.counter_crit_window_ticks > 0
                    {
                        (Some("break_0"), 1.0)
                    } else if matches!(enemy.behavior, EnemyAiBehavior::Telegraphing { .. }) {
                        (Some("single_2558"), 1.0)
                    } else if enemy.behavior == EnemyAiBehavior::Chasing {
                        (Some("run"), 1.0)
                    } else if matches!(
                        enemy.behavior,
                        EnemyAiBehavior::Patrolling | EnemyAiBehavior::Investigating
                    ) {
                        (Some("walk"), 1.0)
                    } else {
                        (None, 0.0)
                    };
                    let dist = eye.distance(enemy.position + Vec3::Y * 0.95);
                    let visible = dist < 120.0;
                    let casts = dist < 34.0;
                    let phase_time = game_time + (enemy.id as f64) * 0.73;
                    enemy_actor.prepare_extra_instance(
                        q,
                        &mut self.fernbank_enemy_instances[idx],
                        xf,
                        clip_name,
                        phase_time,
                        weight,
                        visible,
                        casts,
                    );
                    idx += 1;
                }
            }
            self.signs.prepare(
                q,
                clip,
                eye,
                if game.player.first_person { 0.18 } else { 1.75 },
                Some(game),
            );
            if let Some(w) = &mut self.wisps {
                w.prepare(q, game, clip, eye);
            }
            self.optics.emitters(game, eye, clip);
            if self.optics.shadows {
                self.surface.prepare_shadow(q, sun);
                self.actor.prepare_shadow(q, sun);
                self.residents.prepare_shadow(q, sun);
                self.link.prepare_shadow(q, sun);
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Sunlight"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &self.optics.shadow,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.surface.draw_shadow(&mut pass);
                if let Some(g) = &self.grove {
                    g.draw(&mut pass, &self.surface, true);
                }
                if self.lens.is_none() {
                    self.actor.draw_shadow(&mut pass);
                }
                self.residents.draw_shadow(&mut pass);
                if self.profile == AssetProfile::Fernbank
                    && let Some(enemy_actor) = &self.fernbank_enemy_actor
                {
                    for inst in &self.fernbank_enemy_instances {
                        enemy_actor.draw_instance_shadow(&mut pass, inst);
                    }
                }
                self.link.draw_shadow(&mut pass);
            }
            let scene = self.optics.prepare(
                d,
                q,
                [w, h],
                relative.inverse(),
                sun * Mat4::from_translation(eye),
                (sky, eye, time as f32),
            );
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Mounted level"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &scene.color,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::BLACK),
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &scene.depth,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.land.draw_opaque(&mut pass, &self.surface.detail.group);
                self.surface.draw(&mut pass);
                if let Some(g) = &self.grove {
                    g.draw(&mut pass, &self.surface, false);
                }
                self.residents.draw(&mut pass);
                if self.profile == AssetProfile::Fernbank
                    && let Some(enemy_actor) = &self.fernbank_enemy_actor
                {
                    for inst in &self.fernbank_enemy_instances {
                        enemy_actor.draw_instance(&mut pass, inst);
                    }
                }
                self.link.draw(&mut pass);
                if body.is_some() {
                    self.actor.draw_body(&mut pass);
                } else if self.lens.is_none()
                    && !game.player.first_person
                    && eye.distance(game.player.position + Vec3::Y * 1.45) > 0.45
                {
                    self.actor.draw(&mut pass)
                }
                if self.lens.is_none() && shot.is_none() {
                    self.signs.draw(&mut pass);
                }
                if self.lens.is_none()
                    && let Some(w) = &self.wisps
                {
                    w.draw(&mut pass);
                }
                if self.profile == AssetProfile::Fernbank
                    && let Some(props) = &mut self.world_props
                {
                    if self.fernbank_voyager_view.show_viewmodel && self.lens.is_none() {
                        let fwd = if let Some(s) = shot {
                            s.forward.normalize_or(Vec3::NEG_Z)
                        } else {
                            (look - eye).normalize_or(Vec3::NEG_Z)
                        };
                        let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
                        let up = right.cross(fwd);
                        let cam_rot = Quat::from_mat3(&Mat3::from_cols(right, up, -fwd));
                        props.push_voyager_1p_viewmodel(
                            eye,
                            cam_rot,
                            self.fernbank_voyager_view.weapon,
                            self.fernbank_voyager_view.optic,
                            self.fernbank_voyager_view.ads_blend,
                            self.fernbank_voyager_view.recoil,
                            time as f32,
                        );
                    }
                    props.upload_and_draw(
                        d,
                        q,
                        &mut pass,
                        clip,
                        eye,
                        sky.light,
                        time as f32,
                        self.fernbank_flood_surge,
                    );
                }
            }
            if self.land.has_water() {
                self.land
                    .capture_scene_color(&mut encoder, &scene.color, [w, h]);
                self.land
                    .capture_scene_depth(&mut encoder, &scene.depth, [w, h]);
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("Water refraction and SSR"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &scene.color,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &scene.depth,
                        depth_ops: Some(Operations {
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.land.draw_sea(&mut pass, &self.surface.detail.group);
            }
            if self.profile == AssetProfile::Fernbank
                && !self.fernbank_waterfall_layers.is_empty()
                && let Some(props) = &mut self.world_props
            {
                props.clear();
                for layer in &self.fernbank_waterfall_layers {
                    props.push_waterfall_indexed(
                        &layer.positions,
                        &layer.normals,
                        &layer.uvs,
                        &layer.foam_weights,
                        &layer.indices,
                        layer.alpha,
                    );
                }
                if props.waterfall_vertex_count() > 0 {
                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Fernbank translucent waterfall curtain"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: &scene.color,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: &scene.depth,
                            depth_ops: Some(Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    props.upload_and_draw(
                        d,
                        q,
                        &mut pass,
                        clip,
                        eye,
                        sky.light,
                        time as f32,
                        self.fernbank_flood_surge,
                    );
                }
            }
            self.surface.outline(
                &mut self.outliner,
                self.gallery_icon.as_ref(),
                d,
                q,
                &mut encoder,
                &self.bank,
                [w, h],
                scene,
                clip,
                game,
            );
            let vfx_depth = self.vfx.as_ref().map(|_| scene.depth.clone());
            if let Some(grade) = &self.grade {
                if self.grade_target.as_ref().is_none_or(|(sz, _)| *sz != [w, h]) {
                    let intermediate = d
                        .create_texture(&TextureDescriptor {
                            label: Some("Fernbank pre-grade scene"),
                            size: Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: TextureDimension::D2,
                            format: self.format,
                            usage: TextureUsages::RENDER_ATTACHMENT
                                | TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        })
                        .create_view(&Default::default());
                    self.grade_target = Some(([w, h], intermediate));
                }
                let (_, grade_view) = self.grade_target.as_ref().unwrap();
                self.optics.finish(&mut encoder, grade_view, false);
                if let (Some(vfx), Some(depth_view)) = (&mut self.vfx, &vfx_depth) {
                    let vfx_dt = self
                        .vfx_last_time
                        .map_or(0.0, |prev| (time - prev).clamp(0.0, 0.1) as f32);
                    self.vfx_last_time = Some(time);
                    vfx.step_tracers(vfx_dt);

                    let cur_buttons = game.last_command.buttons;
                    let pressed = cur_buttons & !self.vfx_last_buttons;
                    self.vfx_last_buttons = cur_buttons;
                    if self.lens.is_none() {
                        use foreplay_player::hyper::session::{ALTERNATE, VAULT};
                        let (muzzle_origin, aim_dir) =
                            fernbank_muzzle_ray(eye, look, game.player.position, game.player.first_person);
                        if pressed & ALTERNATE != 0 {
                            vfx.spawn_muzzle_flash(muzzle_origin.to_array(), aim_dir.to_array());
                        }
                        if pressed & VAULT != 0 {
                            let guard_origin = game.player.position + Vec3::Y * 1.25 + aim_dir * 0.55;
                            vfx.spawn_parry_sparks(guard_origin.to_array(), (-aim_dir).to_array());
                        }
                    }

                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("Fernbank atmospheric VFX"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: grade_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                            view: depth_view,
                            depth_ops: Some(Operations {
                                load: LoadOp::Load,
                                store: StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    vfx.draw(
                        q,
                        &mut pass,
                        clip,
                        eye,
                        time as f32,
                        sky.wet,
                        sun_tint_for_sky(sky.light, sky.day),
                    );
                }
                let grade_wetness = sky.wet.max(self.fernbank_lens_wetness);
                grade.render(
                    d,
                    q,
                    &mut encoder,
                    grade_view,
                    &screen,
                    FernbankGradeParams::for_view(game.player.first_person, grade_wetness),
                );
            } else {
                self.optics.finish(&mut encoder, &screen, false);
            }
            if let Some(texture) = &self.save_preview {
                if let (Some(grade), Some((_, grade_view))) = (&self.grade, &self.grade_target) {
                    let grade_wetness = sky.wet.max(self.fernbank_lens_wetness);
                    grade.render(
                        d,
                        q,
                        &mut encoder,
                        grade_view,
                        &texture.create_view(&Default::default()),
                        FernbankGradeParams::for_view(game.player.first_person, grade_wetness),
                    );
                } else {
                    self.optics.finish(
                        &mut encoder,
                        &texture.create_view(&Default::default()),
                        true,
                    );
                }
            }
        }
        self.overlay(
            d, q, output, screen, encoder, game, time, world, pins, paint,
        )
    }
    pub(crate) fn overlay(
        &mut self,
        d: &Device,
        q: &Queue,
        output: &Texture,
        screen: TextureView,
        mut encoder: CommandEncoder,
        game: &Campaign,
        time: f64,
        world: bool,
        pins: bool,
        mut paint: impl FnMut(&mut egui::Ui),
    ) -> Result<(), String> {
        let (w, h) = (output.width(), output.height());
        let scale = scale([w, h]);
        let mut raw = egui::RawInput {
            time: Some(time),
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(w as f32, h as f32) / scale,
            )),
            ..Default::default()
        };
        raw.viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        let mut ui = self.ui.run_ui(raw, |ui| {
            if world && pins {
                self.link.paint_pings(ui, game);
            }
            paint(ui);
            if self.profile == AssetProfile::Fernbank && world {
                if self.lens.is_none()
                    && let Some((clip, eye)) = self.last_clip
                {
                    self.fernbank_enemies.paint_enemies(
                        ui,
                        clip,
                        eye,
                        game.player.position,
                        time,
                        &self.fernbank_enemy_snapshots,
                    );
                }
                let hud_state = crate::fernbank_hud::FernbankHudState {
                    first_person: game.player.first_person,
                    speed_mps: game.player.velocity.with_y(0.).length(),
                    altitude_m: game.player.position.y,
                    wetness: self.sky.sample(time).wet,
                    show_hud: self.lens.is_none(),
                    zone_name: self.fernbank_zone_name,
                    mode_pill: self.fernbank_mode_pill.clone(),
                };
                let extras = crate::fernbank_hud::FernbankHudExtras {
                    show_zone_map: self.fernbank_show_zone_map,
                    voyager_optic: if game.player.first_person
                        && self.fernbank_voyager_view.show_viewmodel
                        && self.fernbank_voyager_view.ads_blend > 0.05
                    {
                        Some((
                            self.fernbank_voyager_view.optic_idx,
                            self.fernbank_voyager_view.ads_blend,
                        ))
                    } else {
                        None
                    },
                };
                if extras == crate::fernbank_hud::FernbankHudExtras::default() {
                    crate::fernbank_hud::paint_fernbank_hud(ui, &hud_state);
                } else {
                    crate::fernbank_hud::paint_fernbank_hud_with_extras(ui, &hud_state, &extras);
                }
            }
            self.link.paint(ui);
        });
        for (id, set) in &ui.textures_delta.set {
            for change in set {
                self.hud.update_texture(d, q, *id, change);
            }
        }
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: ui.pixels_per_point,
        };
        let jobs = self.ui.tessellate(ui.shapes, ui.pixels_per_point);
        let extra = self.hud.update_buffers(d, q, &mut encoder, &jobs, &desc);
        {
            let pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Mounted HUD"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &screen,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: if world {
                            LoadOp::Load
                        } else {
                            LoadOp::Clear(Color::BLACK)
                        },
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.hud.render(&mut pass.forget_lifetime(), &jobs, &desc);
        }
        q.submit(extra.into_iter().chain([encoder.finish()]));
        for id in &ui.textures_delta.free {
            self.hud.free_texture(id)
        }
        ui.textures_delta.clear();
        Ok(())
    }
}

pub(crate) fn target(d: &Device, w: u32, h: u32) -> Texture {
    d.create_texture(&TextureDescriptor {
        label: Some("Hyper frame"),
        size: Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
pub(crate) fn pixels(d: &Device, q: &Queue, t: &Texture) -> Result<Vec<u8>, String> {
    let (w, h) = (t.width(), t.height());
    read_pixels(d, q, t, w, h, None)
}
pub(crate) fn preview_pixels(d: &Device, q: &Queue, t: &Texture) -> Result<Vec<u8>, String> {
    read_pixels(
        d,
        q,
        t,
        t.width(),
        t.height(),
        Some(std::time::Duration::from_secs(10)),
    )
}
fn read_pixels(
    d: &Device,
    q: &Queue,
    t: &Texture,
    w: u32,
    h: u32,
    timeout: Option<std::time::Duration>,
) -> Result<Vec<u8>, String> {
    let stride = (w * 4).next_multiple_of(256);
    let buffer = d.create_buffer(&BufferDescriptor {
        label: Some("Readback"),
        size: u64::from(h) * u64::from(stride),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = d.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        t.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(h),
            },
        },
        t.size(),
    );
    q.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let slice = buffer.slice(..);
    slice.map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(PollType::Wait {
        submission_index: None,
        timeout,
    })
    .map_err(|e| e.to_string())?;
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let bytes = slice.get_mapped_range().map_err(|e| e.to_string())?;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for row in bytes.chunks_exact(stride as usize) {
        pixels.extend_from_slice(&row[..w as usize * 4]);
    }
    if pixels.chunks_exact(4).all(|px| px == &pixels[..4]) {
        return Err("Empty frame".into());
    }
    Ok(pixels)
}
pub(crate) fn capture(d: &Device, q: &Queue, t: &Texture, path: &Path) -> Result<u64, String> {
    let pixels = pixels(d, q, t)?;
    let (w, h) = (t.width(), t.height());
    let digest = pixels.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    image::save_buffer(path, &pixels, w, h, image::ColorType::Rgba8).map_err(|e| e.to_string())?;
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::{blend_smooth_fov, fernbank_muzzle_ray};
    use bevy_math::Vec3;

    #[test]
    fn fernbank_muzzle_ray_is_normalized_and_forward_offset() {
        let eye = Vec3::new(0.0, 1.7, 5.0);
        let look = Vec3::new(0.0, 1.7, -5.0);
        let player = Vec3::new(0.0, 0.0, 5.0);
        let (origin_1p, dir_1p) = fernbank_muzzle_ray(eye, look, player, true);
        assert!((dir_1p.length() - 1.0).abs() < 1e-5);
        assert!(origin_1p.z < eye.z, "1P muzzle should sit forward of eye");
        let (origin_3p, dir_3p) = fernbank_muzzle_ray(eye, look, player, false);
        assert!((dir_3p.length() - 1.0).abs() < 1e-5);
        assert!(origin_3p.y > player.y + 1.0);
    }

    #[test]
    fn smooth_fov_glides_over_about_200ms_and_snaps_on_first_frame() {
        // First frame initializes directly to target with no ramp.
        assert_eq!(blend_smooth_fov(None, 90.0, 0.016), 90.0);

        // Zero dt holds current FOV steady.
        assert_eq!(blend_smooth_fov(Some(90.0), 102.0, 0.0), 90.0);

        // Stepping 12 frames at 60 fps (~0.20 s) glides monotonically and reaches >95% of target.
        let mut fov = 90.0_f32;
        for _ in 0..12 {
            let next = blend_smooth_fov(Some(fov), 102.0, 1.0 / 60.0);
            assert!(next > fov && next <= 102.0);
            fov = next;
        }
        assert!(
            fov > 101.3 && fov <= 102.0,
            "expected >95% convergence after ~0.2 s, got {fov}"
        );

        // Continuing a few more frames snaps cleanly onto the exact target.
        for _ in 0..15 {
            fov = blend_smooth_fov(Some(fov), 102.0, 1.0 / 60.0);
        }
        assert_eq!(fov, 102.0);
    }
}
