//! `IslandGame`: the playable island with every gameplay system wired in.
//!
//! An on-foot avatar driven by `foreplay_physics::expedition::Expedition`
//! (walk / sprint / jump / vault / swim) over [`IslandWorld`], a third-person
//! spring-arm camera, a first-person view and a free-fly camera (`V` cycles
//! them), a placeholder capsule body drawn as a [`DynDraw`], and a HUD with
//! mode, speed, stamina and frame rate. Everything steps at a fixed 120 Hz
//! and is deterministic for the scripted runner.

use super::world::IslandWorld;
use super::{DynDraw, Game, HudRect, HudText, OverlayPass, PlayFrame, PlayInput};
use crate::layout::Layout;
use crate::mesh::{mat, Mesh, Paint};
use crate::noise::smoothstep;
use crate::render::View;
use crate::scene::Scene;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use super::causal::{CausalFields, ImpulseKind};
use super::combat::weapons::WeaponKind;
use super::combat::Combat;
use super::drive::react::DriveReact;
use super::drive::Garage;
use super::smash::Smash;
use super::ragdoll::{fall_damage, landing_knocks_down, Hit, Physique, Zone};
use super::hero::{Held, Hero};
use super::rpg::{Rpg, Unlock};
use super::screen::*;
use super::skate::{SkateControls, SkateEvent, SkateSession};
use super::world::skate_spot;
use foreplay_gameplay::avatar::{Avatar, AvatarEvent, AvatarInput};
use foreplay_gameplay::vehicle::seat::Cockpit;
use foreplay_gameplay::vehicle::{VehicleEvent, VehicleInput};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use std::sync::Arc;

pub const DT: f32 = 1.0 / 120.0;
/// How near one stands to a thing in town to use it (metres).
const BESIDE: f32 = 1.7;

/// Lens in a railway carriage, degrees from top to bottom.
const ROOM_FOV: f32 = 86.0;
/// How far (m) before the middle of the head the eyes are.
const BEFORE_THE_HEAD: f32 = 0.1;

/// Named spawn points: `plaza` (town plaza), `surf_beach`, `harbor`,
/// `lookout`, `falls` (plunge-pool shore), `lake`, `cave` (before its mouth).
pub const SPAWNS: [&str; 7] = ["plaza", "surf_beach", "harbor", "lookout", "falls", "lake", "cave"];
/// On the glass floors under the sea: `tunnel` (in the tube, looking along it), `dome` (in the
/// first dome, looking out to sea) and `hall` (in the round hall, looking down the tube).
pub const SEA_SPAWNS: [&str; 3] = ["tunnel", "dome", "hall"];
/// Beside one of the things in town that people use ([`super::stands`]).
pub const THING_SPAWNS: [&str; 9] = ["bar", "fountain", "smoke", "court", "band", "soccer", "hacky", "hockey", "roller"];
/// Spawns that only Trail Island has: `trail` (the start of its longest bike trail) and `mine`
/// (before one of its mouths).
pub const TRAIL_SPAWNS: [&str; 2] = ["trail", "mine"];
/// On its railway: `station` (on a platform, the train standing there), `train` (in the saloon)
/// and `footplate` (at the regulator).
pub const RAIL_SPAWNS: [&str; 5] = ["station", "train", "dining", "sleeping", "footplate"];
/// Spawns that start an activity: `car` (beside a car), `skydive` (falling
/// above the lookout), `surf` (paddling past the break), `skate` (board out,
/// rolling into the plaza skate spot), `skatepark` (board out on the deck above
/// the big park's run).
pub const ACTIVITY_SPAWNS: [&str; 5] = ["car", "skydive", "surf", "skate", "skatepark"];
/// Driving showcases: `props_smash` (a gauntlet of street props ahead of a
/// car), `parts` and `parts_crash` (the same two with the cars made of all their parts),
/// `parts_clash` (one turns across in front of another at speed, seen from the roadside), `parts_seat` (the same from
/// the driver's seat), `explode` (a car with a burning engine beside the crash lineup),
/// `beach` (an off-roader on the dry sand above the surf beach, facing the sea),
/// `ford` (an off-roader on the track down to the river ford), `crawl` (an
/// off-roader at the foot of the rock-crawl trail under the escarpment),
/// `palms` / `lamps` (an off-roader lined up on a knockable roadside palm /
/// street lamp).
pub const DRIVE_SPAWNS: [&str; 7] = ["props_smash", "explode", "beach", "ford", "crawl", "palms", "lamps"];

/// Feet position and facing yaw (0 = -Z, positive turns toward +X) for a named spawn, or for
/// `x,z,yaw`.
pub fn spawn_point(lay: &Layout, name: &str) -> Option<(Vec3, f32)> {
    let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
    // Any spot at all: `x,z,yaw`.
    if let [x, z, yaw] = name.split(',').filter_map(|n| n.trim().parse::<f32>().ok()).collect::<Vec<_>>()[..] {
        return Some((Vec3::new(x, lay.h(x, z), z), yaw));
    }
    if SEA_SPAWNS.contains(&name) {
        use crate::sea_door::HUB_T;
        let tn = &lay.tunnel;
        let floor = tn.y - 2.2 * tn.radius / 3.4;
        let (p, d) = match name {
            // a little way round the ring from the hall, clear of the domes
            "tunnel" => (tn.point(HUB_T + 0.3), tn.tangent(HUB_T + 0.3)),
            // beside the middle
            "hall" => (tn.point(HUB_T) - tn.tangent(HUB_T) * 2.0, tn.tangent(HUB_T)),
            _ => {
                let c = *tn.domes.first()?;
                let out = flat(c - Vec3::new(tn.center.x, 0.0, tn.center.y)).normalize_or(Vec3::X);
                (c - out * 2.0, out)
            }
        };
        return Some((Vec3::new(p.x, floor, p.z), d.x.atan2(-d.z)));
    }
    let (p, look_at) = match name {
        "plaza" => {
            // a third of the way up a radial street (clear of plaza furniture), facing the plaza
            let c = lay.town.plaza;
            match lay.town.radials.get(4).filter(|r| r.len() > 3) {
                Some(r) => (r[r.len() / 3], c),
                None => (c + Vec3::new(0.0, 0.0, lay.town.plaza_radius + 6.0), c),
            }
        }
        "surf_beach" => {
            let sea = Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y);
            // walk inland from the beach centre until the sand is dry
            let mut p = lay.surf_beach;
            for _ in 0..60 {
                if lay.h(p.x, p.z) > 1.0 {
                    break;
                }
                p -= sea;
            }
            (p, p + sea * 10.0)
        }
        "harbor" => (lay.harbor.plaza, lay.harbor.bay_center),
        "lookout" => (lay.lookout, lay.lake_center),
        "falls" => {
            let c = lay.pool_center;
            let mut p = c + Vec3::new(0.0, 0.0, lay.pool_radius + 4.0);
            for _ in 0..40 {
                if lay.h(p.x, p.z) > crate::layout::POOL_LEVEL + 0.3 {
                    break;
                }
                p.z += 1.0;
            }
            (p, c)
        }
        "lake" => {
            let c = lay.lake_center;
            let mut p = c + Vec3::new(70.0, 0.0, 0.0);
            for _ in 0..60 {
                if lay.h(p.x, p.z) > crate::layout::LAKE_LEVEL + 0.3 {
                    break;
                }
                p.x += 1.0;
            }
            (p, c)
        }
        // the start of the longest bike trail, looking down it
        "trail" => {
            let t = lay.trails.iter().filter(|t| t.len() > 12).max_by_key(|t| t.len())?;
            (t[2], t[12])
        }
        "cave" => {
            let v = |s: f32| lay.cave.at(s, 0.0).extend(0.0);
            let (a, b) = (v(-11.0), v(0.0));
            (Vec3::new(a.x, 0.0, a.y), Vec3::new(b.x, 0.0, b.y))
        }
        "mine" => {
            let [site, _] = lay.mine?;
            let v = |s: f32| site.at(s, 0.0).extend(0.0);
            let (a, b) = (v(-11.0), v(0.0));
            (Vec3::new(a.x, 0.0, a.y), Vec3::new(b.x, 0.0, b.y))
        }
        _ => return None,
    };
    let d = flat(look_at - p);
    let yaw = if d.length_squared() > 1e-4 { d.x.atan2(-d.z) } else { 0.0 };
    Some((Vec3::new(p.x, lay.h(p.x, p.z), p.z), yaw))
}

/// How far down and up the player can look (radians).
const PITCH_MIN: f32 = -1.25;
const PITCH_MAX: f32 = 1.2;

/// Horizontal forward / right for a yaw (0 = -Z, positive toward +X).
pub fn yaw_axes(yaw: f32) -> (Vec3, Vec3) {
    let (s, c) = yaw.sin_cos();
    (Vec3::new(s, 0.0, -c), Vec3::new(c, 0.0, s))
}

fn wrap_pi(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI
}

/// Anti-clipping camera boom: pulls in at once when the terrain blocks it and
/// eases back out. Mirrors `SpringArm::resolve` (foreplay-core/src/camera_rig.rs).
#[derive(Clone, Copy, Debug)]
pub struct SpringArm {
    pub desired_length: f32,
    pub min_length: f32,
    pub probe_radius: f32,
    pub recovery_speed: f32,
    pub current_length: f32,
}

impl Default for SpringArm {
    fn default() -> Self {
        Self { desired_length: 4.2, min_length: 0.6, probe_radius: 0.3, recovery_speed: 6.0, current_length: 4.2 }
    }
}

impl SpringArm {
    pub fn resolve(&mut self, pivot: Vec3, dir: Vec3, dt: f32, raycast: impl Fn(Vec3, Vec3, f32) -> Option<f32>) -> Vec3 {
        let dir = dir.try_normalize().unwrap_or(Vec3::Z);
        let desired = self.desired_length.max(self.min_length);
        let target = match raycast(pivot, dir, desired + self.probe_radius) {
            Some(hit) => (hit - self.probe_radius).clamp(self.min_length, desired),
            None => desired,
        };
        if target <= self.current_length {
            self.current_length = target;
        } else {
            let a = 1.0 - (-self.recovery_speed * dt.max(0.0)).exp();
            self.current_length += (target - self.current_length) * a;
        }
        pivot + dir * self.current_length
    }
}

/// Distance along `dir` from `o` to the terrain (0.25 m march, bisection refine).
pub fn terrain_ray(w: &impl WorldQuery, o: Vec3, dir: Vec3, max: f32) -> Option<f32> {
    // terrain, buildings, walls and props all stop the boom; away from the
    // pivot the camera is a small sphere, so it never parks with its near
    // plane inside a palm trunk, lamp post or wall corner
    const CAM_R: f32 = 0.3;
    let clear = |t: f32| {
        let p = o + dir * t;
        if w.solid(p) || t > 0.8 && w.blocked(p, CAM_R) { -1.0 } else { p.y - w.height(p.x, p.z) - 0.15 }
    };
    if clear(0.0) <= 0.0 {
        return Some(0.0);
    }
    let step = 0.25;
    let mut t = 0.0;
    while t < max {
        let t1 = (t + step).min(max);
        if clear(t1) <= 0.0 {
            let (mut a, mut b) = (t, t1);
            for _ in 0..8 {
                let m = 0.5 * (a + b);
                if clear(m) <= 0.0 {
                    b = m;
                } else {
                    a = m;
                }
            }
            return Some(a);
        }
        t = t1;
    }
    None
}

/// First distance along `dir` from `o` (up to `max`) where a sphere of the
/// camera's radius touches one of the capsules `(a, b, r)`.
pub fn capsules_ray(caps: &[(Vec3, Vec3, f32)], o: Vec3, dir: Vec3, max: f32) -> Option<f32> {
    const CAM_R: f32 = 0.3;
    let dist = |p: Vec3, a: Vec3, b: Vec3| {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
        p.distance(a + ab * t)
    };
    let mut best: Option<f32> = None;
    for &(a, b, r) in caps {
        let hit = |t: f32| dist(o + dir * t, a, b) < r + CAM_R;
        // the pivot itself inside (hero brushing a fallen trunk): ignore it,
        // the boom only has to stop at the far side's entry
        if hit(0.0) {
            continue;
        }
        let lim = best.unwrap_or(max);
        let step = 0.1;
        let mut t = 0.0;
        while t < lim {
            let t1 = (t + step).min(lim);
            if hit(t1) {
                let (mut lo, mut hi) = (t, t1);
                for _ in 0..6 {
                    let m = 0.5 * (lo + hi);
                    if hit(m) {
                        hi = m;
                    } else {
                        lo = m;
                    }
                }
                best = Some(lo);
                break;
            }
            t = t1;
        }
    }
    best
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Third,
    First,
    Free,
}

/// Placeholder body: a jacketed capsule, a head and a dark visor that shows
/// the facing (-Z in model space). Feet at the origin.
pub fn capsule_body() -> Mesh {
    let mut m = Mesh::new();
    let jacket = Paint::new(mat::FABRIC, [0.10, 0.30, 0.42]);
    let skin = Paint::new(mat::PLASTER, [0.86, 0.66, 0.54]);
    let visor = Paint::new(mat::GLOSS_PAINT, [0.03, 0.03, 0.04]);
    // capsule from y = 0.05 to 1.50, radius 0.27: rings on the hemispheres and a straight belly
    let (r, y0, y1) = (0.27f32, 0.05 + 0.27, 1.50 - 0.27);
    let segs = 20usize;
    let mut rings: Vec<(f32, f32)> = Vec::new(); // (y, ring radius)
    for k in 0..=6 {
        let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_2 * k as f32 / 6.0;
        rings.push((y0 + a.sin() * r, a.cos() * r));
    }
    for k in 0..=6 {
        let a = std::f32::consts::FRAC_PI_2 * k as f32 / 6.0;
        rings.push((y1 + a.sin() * r, a.cos() * r));
    }
    let base = m.vertices.len() as u32;
    for (i, &(y, rr)) in rings.iter().enumerate() {
        let cy = if i <= 6 { y0 } else { y1 };
        for s in 0..=segs {
            let a = std::f32::consts::TAU * s as f32 / segs as f32;
            let p = Vec3::new(a.cos() * rr, y, a.sin() * rr);
            let n = (p - Vec3::new(0.0, cy, 0.0)).normalize_or(Vec3::Y);
            m.vertex(p, n, Vec2::new(s as f32 / segs as f32 * 1.7, y), &jacket);
        }
    }
    let row = segs as u32 + 1;
    for i in 0..rings.len() as u32 - 1 {
        for s in 0..segs as u32 {
            let a = base + i * row + s;
            m.quad_idx(a, a + 1, a + row + 1, a + row);
        }
    }
    // head
    let hc = Vec3::new(0.0, 1.66, 0.0);
    let hb = m.vertices.len() as u32;
    let (hs, hr) = (14u32, 0.13f32);
    for j in 0..=hs {
        let v = std::f32::consts::PI * j as f32 / hs as f32;
        for s in 0..=hs {
            let u = std::f32::consts::TAU * s as f32 / hs as f32;
            let n = Vec3::new(v.sin() * u.cos(), -v.cos(), v.sin() * u.sin());
            m.vertex(hc + n * Vec3::new(hr, hr * 1.18, hr), n, Vec2::new(u, v), &skin);
        }
    }
    for j in 0..hs {
        for s in 0..hs {
            let a = hb + j * (hs + 1) + s;
            m.quad_idx(a, a + 1, a + hs + 2, a + hs + 1);
        }
    }
    // visor and a chest stripe, both facing -Z
    m.cuboid(Mat4::from_translation(Vec3::new(0.0, 1.68, -0.105)), Vec3::new(0.09, 0.035, 0.04), &visor);
    m.cuboid(Mat4::from_translation(Vec3::new(0.0, 1.18, -0.255)), Vec3::new(0.16, 0.035, 0.03), &Paint::new(mat::GLOSS_PAINT, [0.95, 0.55, 0.08]));
    m
}

/// The player on the way to a thing or at it.
struct AtThing {
    spot: super::stands::Spot,
    since: f32,
    /// Since when they use it, and until when.
    at_it: Option<(f32, f32)>,
    going: bool,
}

/// Game-convention yaw (0 = -Z, + toward +X) to animation yaw (0 = +Z, + toward +X).
pub fn to_anim_yaw(facing: f32) -> f32 {
    wrap_pi(std::f32::consts::PI - facing)
}

fn mode_name(m: AvatarMode) -> &'static str {
    match m {
        AvatarMode::Walk => "ON FOOT",
        AvatarMode::Sprint => "SPRINT",
        AvatarMode::Crouch => "CROUCH",
        AvatarMode::Slide => "SLIDE",
        AvatarMode::Air => "AIRBORNE",
        AvatarMode::Climb => "CLIMBING",
        AvatarMode::Wingsuit => "WINGSUIT",
        AvatarMode::Parachute => "PARACHUTE",
        AvatarMode::Swim => "SWIMMING",
        AvatarMode::Dive => "DIVING",
        AvatarMode::Paddle => "PADDLING",
        AvatarMode::Surf => "SURFING",
        AvatarMode::Wipeout => "WIPEOUT",
        AvatarMode::Driving => "DRIVING",
        AvatarMode::Skate => "SKATING",
        AvatarMode::Grind => "GRINDING",
        AvatarMode::Jetpack => "JETPACK",
        AvatarMode::Roll => "ROLL",
        AvatarMode::WallRun => "WALL RUN",
    }
}

/// The playable island: every system wired together.
pub struct IslandGame {
    scene: Arc<Scene>,
    /// Body locomotion (on foot, wingsuit, swim, surf).
    pub avatar: Avatar,
    pub hero: Hero,
    pub garage: Garage,
    /// Car the player sits in.
    pub driving: Option<usize>,
    /// The skateboard session while the board is out (K).
    pub skate: Option<SkateSession>,
    pub rpg: Rpg,
    pub combat: Combat,
    /// Weapons and enemies on (the `combat` plugin; projects can leave it out).
    pub combat_enabled: bool,
    /// Oxide survival vitals (plugin `oxide-mst`): food, water, stamina, health.
    pub survival: Option<super::survival::Survival>,
    pub causal: CausalFields,
    prev_anim: AnimState,
    anim: AnimState,
    /// Camera yaw / pitch (rad, game convention); movement is camera relative.
    pub cam_yaw: f32,
    /// The last frame's camera when the mouse turns it (`late_look`); `None` in
    /// cars, dialogue and board aiming, where it does something else.
    pub late_view: Option<crate::late_look::LateView>,
    pub cam_pitch: f32,
    pub view_mode: ViewMode,
    free_pos: Vec3,
    prev_free_pos: Vec3,
    arm: SpringArm,
    pivot: Option<Vec3>,
    /// The eye of the last picture and the way it looked.
    seen: (Vec3, Vec3),
    /// Where the last frame was seen from.
    posed_from: Vec3,
    /// The player poses beside the game where that can be, a picture late ([`super::hero::person::PersonBody::aside`]).
    pub pose_aside: bool,
    /// Whom the camera watches of the townspeople: the first of these who is out.
    watched: Vec<Watch>,
    /// The camera is to stand still and turn after one of them (`still;` before the names), and
    /// where it stands, whom it follows and where it looks once it does.
    still: Option<Option<(Vec3, usize, Vec3)>>,
    /// Who stands in the middle of the picture, what they do and what is wrong with them.
    beheld: Option<(String, String, Vec<String>)>,
    fov: f32,
    fov_scale: f32,
    shake: f32,
    shoulder_aim: bool,
    /// How wet the hero is 0..1: soaked by the sea, a river or rain, dries
    /// in the air over a minute or two (drives the textured `wet`).
    hero_wet: f32,
    in_dialogue: bool,
    chase: Option<(Vec3, Vec3)>,
    last_frame_t: Option<f32>,
    prev_input: PlayInput,
    /// What the player uses or walks up to.
    at_thing: Option<AtThing>,
    own_hands: Option<super::stands::Hands>,
    /// The player's own way with a basketball, once it is worked out.
    baller: Option<super::court::Baller>,
    baller_rx: Option<std::sync::mpsc::Receiver<Option<super::court::Baller>>>,
    playing: bool,
    /// They stand beside the ball, and have been told.
    by_ball: bool,
    /// They stand by friends who play.
    by_friends: bool,
    /// The thing whose hint has been shown.
    hinted: Option<usize>,
    stats: Option<(f32, f32, f32)>,
    pub ticks: u64,
    wake_timer: f32,
    toast: Option<(String, f32)>,
    /// What cars look like from the side, for walking round and over them.
    outlines: super::parked::Outlines,
    sim_t: f32,
    /// Driving reactions: reactive props, tyre / engine / crash FX, explosions.
    pub react: DriveReact,
    /// [alive] clock, weather, rain FX, sound, traffic, crowds, ground marks.
    pub alive: super::weather_fx::Alive,
    /// The hero's physical reactions (flinch, stumble, ragdoll, get-up).
    pub phys: Physique,
    /// Per-body cooldown after a car strike: hero, townsfolk, then hostiles.
    strike_cool: Vec<f32>,
    /// Traversal state (ledge hang, ladders, warped mantles).
    pub traverse: super::traverse::Traverse,
    /// How wide the eye has opened in the train.
    dusk: f32,
    /// The steam train, where the level has a railway.
    pub train: Option<super::train::IslandTrain>,
    phys_control: f32,
    phys_push: Vec3,
}

/// Move the first off-road car to `p` facing `dir` (xz), settled on its
/// wheels; returns the driver's door point and the camera yaw behind it.
fn park_offroader(garage: &mut Garage, world: &IslandWorld<'_>, p: Vec2, dir: Vec2) -> (Vec3, f32) {
    let pick = ["bronco", "land-cruiser", "toyota-4runner", "jeep-wrangler", "rock-crawler"]
        .iter()
        .find_map(|id| (0..garage.cars.len()).find(|&i| garage.model(i).is_some_and(|m| m.def.id == *id)))
        .or_else(|| (0..garage.cars.len()).find(|&i| garage.cars[i].crawl.capable))
        .unwrap_or(0);
    let fresh = foreplay_gameplay::Vehicle::with_spec(garage.cars[pick].archetype, garage.cars[pick].spec, Vec3::new(p.x, 0.0, p.y), dir.x.atan2(dir.y), world);
    let car = &mut garage.cars[pick];
    car.pos = fresh.pos;
    car.rot = fresh.rot;
    car.vel = Vec3::ZERO;
    car.ang = Vec3::ZERO;
    for (w, fw) in car.wheels.iter_mut().zip(fresh.wheels) {
        w.hub = fw.hub;
    }
    let d = car.exit_point();
    (Vec3::new(d.x, world.height(d.x, d.z), d.z), dir.x.atan2(-dir.y))
}

/// They let people out at this hour.
const LET_OUT: f32 = 8.0;

impl IslandGame {
    /// Who has been taken in is let out in front of the police station the next morning.
    fn is_arrested(&mut self, world: &dyn WorldQuery) {
        let Some(c) = self.alive.crowd.as_mut() else { return };
        let Some(by) = c.street.taken.take() else { return };
        let Some((name, door)) = c.police(by, world) else { return };
        self.avatar.place(door.0, door.1);
        self.cam_yaw = door.1;
        self.alive.weather.hour = LET_OUT;
        self.toast(format!("{name} arrested you. They let you go the next morning."));
    }
}

impl IslandGame {
    /// Moving obstacles near `at` as capsules `(a, b, radius)` for the camera
    /// boom: felled palms and folded lamps, loose / standing street props and
    /// every car but the one being driven.
    fn camera_obstacles(&self, at: Vec3, range: f32) -> Vec<(Vec3, Vec3, f32)> {
        let mut out = self.react.flora.knocked_capsules(at, range);
        let near = |p: Vec3, r: f32| p.distance(at) < range + r;
        for p in &self.react.smash.props {
            let sp = p.class.spec();
            if p.state == super::smash::PropState::Standing && near(p.pos, sp.height) {
                out.push((p.pos + Vec3::Y * sp.radius.min(sp.height * 0.5), p.pos + Vec3::Y * (sp.height - sp.radius).max(sp.radius), sp.radius));
            }
        }
        for b in &self.react.smash.bodies {
            let h = b.half;
            if !near(b.pos, h.max_element()) {
                continue;
            }
            // capsule along the box's longest axis
            let (axis, len, r) = if h.x >= h.y && h.x >= h.z {
                (Vec3::X, h.x, h.y.max(h.z))
            } else if h.y >= h.z {
                (Vec3::Y, h.y, h.x.max(h.z))
            } else {
                (Vec3::Z, h.z, h.x.max(h.y))
            };
            let a = b.rot * (axis * (len - r).max(0.0));
            out.push((b.pos - a, b.pos + a, r));
        }
        out
    }

    /// Start at a named spawn (see [`SPAWNS`]); unknown names fall back to the plaza.
    /// Switch on the Oxide survival layer (plugin `oxide-mst`).
    pub fn enable_survival(&mut self) {
        if self.survival.is_none() {
            self.survival = super::survival::Survival::new(&self.combat);
        }
    }

    /// The player walks and runs with our learned motion (plugin
    /// `learned-motion`) instead of looping clips.
    pub fn use_learned_motion(&mut self) {
        self.hero.use_learned_motion(foreplay_motion::own::Style::confident());
    }

    /// The player and the passers-by as Persona people (plugin `persona-people`).
    /// Place and facing of whom the camera is to watch: somebody of the crowd, or, as "story 4",
    /// one of the people with a story while they are out.
    fn whereabouts(&self, who: &str) -> Option<(Vec3, f32)> {
        let Some(n) = who.strip_prefix("story ") else { return self.alive.crowd.as_ref()?.whereabouts(who) };
        let n = n.parse().ok().filter(|n| *n < self.rpg.npc_count())?;
        let s = self.rpg.npc_state(n);
        (!s.indoors).then_some((s.pos, s.yaw))
    }

    pub fn use_persona_people(&mut self) {
        // Callers constructing a game directly may not have had a chance to
        // start the player alongside scene generation.
        if self.hero.person.is_none() {
            self.hero.use_person(super::people::PLAYER);
            self.hero.finish_startup_body();
        }
        self.use_persona_npcs();
    }

    pub(crate) fn use_persona_npcs(&mut self) {
        if let Some(c) = self.alive.crowd.as_mut() {
            c.use_persona_people(7);
        }
        self.rpg.use_persona_people();
        self.alive.riders = Some(super::riders::Riders::default());
        self.combat.use_persona_people(11);
    }

    pub fn new(scene: Arc<Scene>, spawn: &str) -> Self {
        Self::with_startup_hero(scene, spawn, None)
    }

    pub(crate) fn with_startup_hero(scene: Arc<Scene>, spawn: &str, startup: Option<Hero>) -> Self {
        IslandWorld::register_props(&scene.layout, &scene.content.instanced);
        // `parts:denim,tweed` and `parts_crash:..` name the cars
        let (spawn, names) = spawn.split_once(':').unwrap_or((spawn, ""));
        let base = match spawn {
            "car" | "lineup" | "crash" | "parts" | "parts_crash" | "parts_clash" | "parts_seat" | "parts_kick" | "parts_traffic" | "props_smash" | "explode" | "beach" | "ford" | "crawl" | "palms" | "lamps" => "harbor",
            "skydive" => "lookout",
            "surf" => "surf_beach",
            "skate" | "skatepark" => "plaza",
            s => s,
        };
        let (pos, mut yaw) = spawn_point(&scene.layout, base).or_else(|| spawn_point(&scene.layout, "plaza")).unwrap_or((Vec3::new(0.0, 30.0, 0.0), 0.0));
        let avatar = Avatar::new(pos, to_anim_yaw(yaw));
        let lay = &scene.layout;
        let world = IslandWorld::new(lay);
        let mut garage = if spawn.starts_with("parts") { Garage::parts_cars(lay, &world, names) } else { Garage::spawn_island(lay, &world) };
        if garage.cars.iter().all(|c| c.shell().is_none()) && !cfg!(test) {
            garage.order_parts_cars(lay, &world);
        }
        // The launch installs the Persona cast before simulation starts.
        // Don't queue a second roster of GLB/SDF figures that it would discard.
        let persona_follows = startup.is_some();
        let rpg = Rpg::for_start(lay, Default::default(), persona_follows);
        let routes = rpg.town_routes();
        let combat = Combat::new(lay);
        let causal = CausalFields::new(lay);
        let mut avatar = avatar;
        let mut driving = None;
        let parked: Vec<Vec3> = garage.cars.iter().map(|c| c.pos).collect();
        let mut smash = Smash::for_island(lay, &world, &parked);
        match spawn {
            // beside the first parked car, facing its door
            "car" => {
                // the car with the longest clear road ahead
                let clear = |c: &foreplay_gameplay::vehicle::Vehicle| {
                    let f = c.rot * Vec3::Z;
                    (1..60).take_while(|&k| world.push_out(c.pos + f * k as f32, 1.0) == Vec2::ZERO).count()
                };
                if let Some(c) = garage.cars.iter().max_by_key(|c| clear(c)) {
                    let d = c.exit_point();
                    avatar.place(Vec3::new(d.x, world.height(d.x, d.z), d.z), 0.0);
                }
            }
            // every car side by side on the coast road, the hero facing them
            "lineup" | "parts" => {
                if let Some((p, face)) = garage.line_up(lay, &world) {
                    yaw = face.x.atan2(-face.z);
                    avatar.place(p, to_anim_yaw(yaw));
                }
            }
            // beside the car with the longest clear road, a prop gauntlet ahead
            "props_smash" => {
                let clear = |c: &foreplay_gameplay::vehicle::Vehicle| {
                    let f = c.rot * Vec3::Z;
                    (1..80)
                        .take_while(|&k| {
                            let p = c.pos + f * k as f32;
                            world.push_out(p, 1.0) == Vec2::ZERO && (world.height(p.x, p.z) - c.pos.y).abs() < 6.0 && lay.masks(p.x, p.z).road > 0.5
                        })
                        .count()
                };
                if let Some(c) = garage.cars.iter().max_by_key(|c| clear(c)) {
                    smash.props.retain(|p| p.pos.distance(c.pos) > 90.0);
                    smash.gauntlet(c.pos, c.forward(), &world);
                    let d = c.exit_point();
                    avatar.place(Vec3::new(d.x, world.height(d.x, d.z), d.z), 0.0);
                    let f = c.forward();
                    yaw = f.x.atan2(-f.z);
                }
            }
            // the crash lineup with its first car's engine on fire
            "explode" => {
                if let Some(p) = garage.crash_course(lay, &world) {
                    garage.cars[0].engine_health = 149.0;
                    let t = garage.cars[0].pos;
                    // close enough to feel it, far enough to live
                    let q = t + (p - t).normalize_or(Vec3::X) * 13.0;
                    let p = Vec3::new(q.x, world.height(q.x, q.z), q.z);
                    avatar.place(p, 0.0);
                    let d = t - p;
                    yaw = d.x.atan2(-d.z);
                }
            }
            // an off-roader on the dry sand above the surf beach, facing the sea:
            // loose dry sand, the firm wet line, then the shallows
            "beach" => {
                let sea = Vec2::new(lay.surf_dir.x, lay.surf_dir.y).normalize_or(Vec2::Y);
                let mut p = Vec2::new(lay.surf_beach.x, lay.surf_beach.z);
                for _ in 0..160 {
                    if lay.h(p.x, p.y) > 1.5 && !world.blocked(Vec3::new(p.x, lay.h(p.x, p.y), p.y), 2.5) {
                        break;
                    }
                    p -= sea;
                }
                let pick = ["bronco", "land-cruiser", "toyota-4runner", "jeep-wrangler", "rock-crawler"].iter().find_map(|id| (0..garage.cars.len()).find(|&i| garage.model(i).is_some_and(|m| m.def.id == *id))).unwrap_or(0);
                let start = Vec3::new(p.x, 0.0, p.y);
                let yaw_car = sea.x.atan2(sea.y);
                let spec = garage.cars[pick].spec;
                let fresh = foreplay_gameplay::Vehicle::with_spec(garage.cars[pick].archetype, spec, start, yaw_car, &world);
                let car = &mut garage.cars[pick];
                car.pos = fresh.pos;
                car.rot = fresh.rot;
                car.vel = Vec3::ZERO;
                for (w, fw) in car.wheels.iter_mut().zip(fresh.wheels) {
                    w.hub = fw.hub;
                }
                let d = car.exit_point();
                avatar.place(Vec3::new(d.x, world.height(d.x, d.z), d.z), 0.0);
                yaw = sea.x.atan2(-sea.y);
            }
            // an off-roader on the dirt track above the ford / below the crawl trail
            "ford" | "crawl" => {
                let at = if spawn == "ford" {
                    lay.ford.as_ref().map(|f| {
                        let c = Vec2::new(f.centre.x, f.centre.z);
                        // straight down the track onto the bar (the capped current
                        // only sets the car down a few metres)
                        (c - f.across * (f.river_half + 14.0), f.across)
                    })
                } else {
                    (lay.crawl_trail.len() > 6).then(|| {
                        let a = lay.crawl_trail[0];
                        let b = lay.crawl_trail[5];
                        (Vec2::new(a.x, a.z), Vec2::new(b.x - a.x, b.z - a.z).normalize_or(Vec2::X))
                    })
                };
                if let Some((p, dir)) = at {
                    let (d, y) = park_offroader(&mut garage, &world, p, dir);
                    avatar.place(d, 0.0);
                    yaw = y;
                }
            }
            // beside a car 30 m from the lineup, to ram it
            "crash" | "parts_crash" => {
                if let Some(p) = garage.crash_course(lay, &world) {
                    avatar.place(p, 0.0);
                }
            }
            // two cars about to touch at speed, seen from the roadside
            "parts_clash" => {
                if let Some((p, face)) = garage.clash_course(lay, &world, 100.0) {
                    yaw = face.x.atan2(-face.z);
                    avatar.place(p, to_anim_yaw(yaw));
                }
            }
            // an arm's length from the front door of a parked car, facing it
            "parts_kick" => {
                if let Some(c) = garage.cars.first() {
                    let p = c.pos + c.rot * Vec3::new(c.spec.half_extents[0] + 0.75, 0.0, 0.35);
                    let face = c.rot * Vec3::NEG_X;
                    yaw = face.x.atan2(-face.z);
                    avatar.place(p.with_y(world.height(p.x, p.z)), to_anim_yaw(yaw));
                }
            }
            // two streams of traffic on the coast road; an oncoming driver nods off
            "parts_traffic" => {
                if let Some((p, face)) = super::traffic::Traffic::head_on_view(lay) {
                    garage.head_on = Some((95.0, 1.5));
                    yaw = face.x.atan2(-face.z);
                    avatar.place(p.with_y(world.height(p.x, p.z)), to_anim_yaw(yaw));
                }
            }
            // the same as `parts_clash`, at the wheel of the one that goes straight on
            "parts_seat" => {
                if garage.clash_course(lay, &world, 100.0).is_some() {
                    garage.autopilot.remove(&0);
                    driving = Some(0);
                    avatar.enter_vehicle();
                }
            }
            // 220 m above the escarpment lookout, falling: press G for the wingsuit
            "skydive" => {
                let p = lay.lookout + Vec3::new(0.0, 220.0, 0.0);
                avatar.exit_vehicle(p, avatar.yaw, Vec3::ZERO);
            }
            // on the board beyond the surf beach break
            "surf" => {
                let sea = Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y);
                let mut p = lay.surf_beach;
                for _ in 0..200 {
                    if lay.h(p.x, p.z) < -2.5 {
                        break;
                    }
                    p += sea;
                }
                avatar.place(Vec3::new(p.x, 0.0, p.z), (-sea.x).atan2(-sea.z));
                avatar.start_paddling(&world, 0.0);
                // camera behind the rider, looking at the beach
                yaw = (-sea.x).atan2(sea.z);
            }
            // board out at the top of the plaza skate spot's run, rolling towards the kicker
            "skate" => {
                let spot = skate_spot(lay);
                let p2 = Vec2::new(spot.center.x, spot.center.z) + spot.run * -10.5;
                let p = Vec3::new(p2.x, world.height(p2.x, p2.y), p2.y);
                let ayaw = spot.run.x.atan2(spot.run.y);
                avatar.place(p, ayaw);
                yaw = to_anim_yaw(ayaw);
            }
            "skatepark" => {
                if let Some(park) = lay.skatepark.as_ref() {
                    let (p, run) = park.start();
                    let ayaw = run.x.atan2(run.y);
                    avatar.place(p, ayaw);
                    yaw = to_anim_yaw(ayaw);
                }
            }
            _ => {}
        }
        // tests build many games: only those that ask for the train wait for its carriages
        let by_rail = RAIL_SPAWNS.contains(&spawn);
        let mut train = lay.railway.clone().filter(|_| by_rail || !cfg!(test)).map(super::train::IslandTrain::new);
        if by_rail && let Some(t) = &mut train {
            t.fetch(true);
            if let Some((p, y)) = t.start(spawn) {
                avatar.place(p, y);
                yaw = to_anim_yaw(y);
            }
            if spawn == "footplate" && let Some((_, Some((p, y)))) = t.cab_step().and_then(|p| t.climb(p, |p| p.y)) {
                avatar.place(p, y);
                yaw = to_anim_yaw(y);
            }
        }
        let mut react = DriveReact::new(smash);
        react.flora = super::flora::take(lay);
        // a car lined up on a roadside palm / street lamp, 20 m back
        if spawn == "palms" || spawn == "lamps" {
            let kind = if spawn == "palms" { super::flora::FloraKind::Palm } else { super::flora::FloraKind::Lamp };
            let road_dir = |p: Vec3| {
                lay.roads.iter().flat_map(|r| r.pts.windows(2)).min_by(|a, b| {
                    let d = |w: &[Vec3]| Vec2::new(w[0].x - p.x, w[0].z - p.z).length();
                    d(a).total_cmp(&d(b))
                }).map(|w| (Vec2::new(w[1].x - w[0].x, w[1].z - w[0].z).normalize_or(Vec2::X), Vec2::new(w[0].x, w[0].z)))
            };
            // a target with a clear run-up: from the road when there is one
            // (start on it, steer off into the trunk), else any open side
            let clear_run = |start: Vec2, p: Vec3| {
                let aim = (Vec2::new(p.x, p.z) - start).normalize_or(Vec2::X);
                let len = Vec2::new(p.x, p.z).distance(start);
                let ok = (3..(len as i32 - 2)).all(|k| {
                    let q = start + aim * k as f32;
                    world.push_out(Vec3::new(q.x, lay.h(q.x, q.y) + 0.5, q.y), 1.3) == Vec2::ZERO
                }) && (lay.h(start.x, start.y) - p.y).abs() < 2.5;
                ok.then_some((start, aim))
            };
            let target = react.flora.standing(kind).into_iter().find_map(|p| {
                if let Some((d, on)) = road_dir(p)
                    && on.distance(Vec2::new(p.x, p.z)) < 9.0
                    && let Some(t) = clear_run(on - d * 22.0, p)
                {
                    return Some(t);
                }
                (0..8).find_map(|k| {
                    let a = k as f32 * std::f32::consts::FRAC_PI_4;
                    clear_run(Vec2::new(p.x, p.z) + Vec2::new(a.sin(), a.cos()) * 20.0, p)
                })
            });
            if let Some((start, d)) = target {
                let (door, y) = park_offroader(&mut garage, &world, start, d);
                avatar.place(door, 0.0);
                yaw = y;
            }
        }
        let skate = matches!(spawn, "skate" | "skatepark").then(|| {
            avatar.enter_skate();
            let fwd = Vec3::new(avatar.yaw.sin(), 0.0, avatar.yaw.cos());
            SkateSession::new(avatar.pos, avatar.yaw, fwd * 3.5, &skate_spot(lay), floors(&scene))
        });
        let mut anim = avatar.anim();
        if let Some(s) = &skate {
            anim = s.anim(0.0);
        }
        let mut me = Self {
            avatar,
            hero: startup.unwrap_or_else(Hero::andreas),
            garage,
            driving,
            skate,
            rpg,
            combat,
            combat_enabled: true,
            survival: None,
            causal,
            prev_anim: anim,
            anim,
            late_view: None,
            cam_yaw: yaw,
            cam_pitch: -0.18,
            view_mode: ViewMode::Third,
            free_pos: pos + Vec3::new(0.0, 3.0, 0.0),
            prev_free_pos: pos + Vec3::new(0.0, 3.0, 0.0),
            arm: SpringArm::default(),
            pivot: None,
            seen: (Vec3::ZERO, Vec3::Z),
            posed_from: Vec3::ZERO,
            pose_aside: false,
            beheld: None,
            watched: watch(&std::env::var("FP_WATCH_LIFE").unwrap_or_default()),
            still: None,
            fov: 68.0,
            fov_scale: 1.0,
            shake: 0.0,
            shoulder_aim: false,
            hero_wet: 0.0,
            in_dialogue: false,
            chase: None,
            last_frame_t: None,
            prev_input: PlayInput::default(),
            at_thing: None,
            own_hands: None,
            baller: None,
            baller_rx: None,
            playing: false,
            by_ball: false,
            by_friends: false,
            hinted: None,
            stats: None,
            ticks: 0,
            wake_timer: 0.0,
            toast: None,
            outlines: Default::default(),
            sim_t: 0.0,
            react,
            alive: super::weather_fx::Alive::for_start(scene.clone(), persona_follows, Some(routes)),
            phys: Physique::new(1.82),
            strike_cool: Vec::new(),
            traverse: super::traverse::Traverse::default(),
            dusk: train.as_ref().map_or(1.0, |t| t.dusk()),
            train,
            phys_control: 1.0,
            phys_push: Vec3::ZERO,
            scene,
        };
        if THING_SPAWNS.contains(&spawn) {
            me.stand_beside(spawn);
        }
        me
    }

    /// Puts the player a step away from the thing whose name has `name` in it.
    pub fn stand_beside(&mut self, name: &str) {
        let Some(c) = &self.alive.crowd else { return };
        if let (Some(court), "court") = (&c.stands.court, name) {
            let yaw = wrap_pi(court.yaw + std::f32::consts::PI);
            self.avatar.place(court.line() + court.hoop.out * 0.4, yaw);
            self.anim = self.avatar.anim();
            self.cam_yaw = to_anim_yaw(yaw);
            return;
        }
        if let Some(g) = self.alive.games.all.iter().find(|g| g.name.starts_with(name)) {
            let at = g.field.at + Quat::from_rotation_y(g.field.heading()) * Vec3::X * (g.field.half.x + if g.field.floor == crate::grounds::Floor::Grass { 1.2 } else { -0.9 });
            let to = g.field.at - at;
            let yaw = to.x.atan2(to.z);
            self.avatar.place(at.with_y(IslandWorld::new(&self.scene.layout).ground_below(at + Vec3::Y * 0.8)), yaw);
            self.anim = self.avatar.anim();
            self.cam_yaw = to_anim_yaw(yaw);
            return;
        }
        if let (Some(band), "band") = (&c.stands.band, name) {
            // Beside the dance floor, looking over it at the three.
            let ahead = Quat::from_rotation_y(band.yaw) * Vec3::Z;
            let aside = Vec3::Y.cross(ahead);
            let to = band.floor + aside * (band.radius * 0.75) - ahead * (band.radius * 0.25);
            let look = band.at - to;
            let yaw = look.x.atan2(look.z);
            self.avatar.place(to, yaw);
            self.anim = self.avatar.anim();
            self.cam_yaw = to_anim_yaw(yaw);
            return;
        }
        let Some(i) = c.stands.stands.iter().position(|s| s.knack.id.contains(name)) else { return };
        let s = &c.stands.stands[i];
        let spot = c.stands.near(s.at, 9.0, &[]).filter(|p| p.stand == i).or_else(|| c.stands.near(s.at, 9.0, &[]));
        if let Some(spot) = spot {
            let back = Vec3::new(spot.yaw.sin(), 0.0, spot.yaw.cos()) * -1.1;
            self.avatar.place(spot.enter + back, spot.yaw);
            self.anim = self.avatar.anim();
            self.cam_yaw = to_anim_yaw(spot.yaw);
        }
    }

    /// The previous tick's input ([`super::weather_fx::Alive::step`] runs
    /// before the game stores the current one).
    pub(crate) fn prev_input_for_alive(&self) -> PlayInput {
        self.prev_input
    }

    pub fn layout(&self) -> &Layout {
        &self.scene.layout
    }

    /// Compact read-only snapshot of live island society, traffic, and acoustics.
    #[must_use]
    pub fn society_snapshot(&self) -> super::society_live::IslandSocietySnapshot {
        self.alive.society_snapshot()
    }

    /// What the body is doing, for the HUD and animation.
    pub fn avatar_mode(&self) -> AvatarMode {
        if self.driving.is_some() { AvatarMode::Driving } else { self.anim.mode }
    }

    fn step_free(&mut self, input: &PlayInput) {
        self.prev_free_pos = self.free_pos;
        let (f, r) = yaw_axes(self.cam_yaw);
        let (sp, cp) = self.cam_pitch.sin_cos();
        let fwd = f * cp + Vec3::Y * sp;
        let mut v = fwd * input.mv.y + r * input.mv.x;
        if input.jump {
            v.y += 1.0;
        }
        if input.crouch {
            v.y -= 1.0;
        }
        let speed = if input.sprint { 60.0 } else { 14.0 };
        self.free_pos += v.clamp_length_max(1.0) * speed * DT;
        let ground = self.scene.layout.h(self.free_pos.x, self.free_pos.z).max(0.0);
        self.free_pos.y = self.free_pos.y.max(ground + 0.5);
    }

    /// The player on the basketball court ([`super::court`]): `key` beside the
    /// ball begins and ends it, walking dribbles, `shoot` shoots. True while
    /// they play.
    fn play_ball(&mut self, key: bool, shoot: bool, wish: Vec3, world: &dyn WorldQuery) -> bool {
        let Some(stands) = self.alive.crowd.as_mut().map(|c| &mut c.stands) else { return false };
        let Some(court) = &mut stands.court else { return false };
        let feet = self.avatar.pos;
        if self.playing && let Some(b) = &mut self.baller {
            if key || feet.with_y(0.0).distance(court.line().with_y(0.0)) > super::court::REACH {
                b.leave();
            }
            let on = b.step(DT, court, world, Some(super::court::Keys { wish, shoot }));
            let (at, yaw, v) = b.place();
            self.avatar.place(at, yaw);
            self.avatar.vel = v;
            if !on {
                self.playing = false;
                court.busy = false;
            }
            return true;
        }
        if feet.distance(court.at) > 14.0 {
            return false;
        }
        // Working out how they play takes a moment, before they ask for it.
        if self.baller.is_none() && self.baller_rx.is_none() && let Some(p) = &self.hero.person {
            let (tx, rx) = std::sync::mpsc::channel();
            let person = p.body.person.clone();
            let work = move || {
                let own = super::people::shared_motion(&foreplay_people::Style::default());
                tx.send(super::court::Baller::new(&person, &own, 2)).ok();
            };
            std::thread::Builder::new().name("player-ball".into()).spawn(work).ok();
            self.baller_rx = Some(rx);
        }
        if let Some(b) = self.baller_rx.as_ref().and_then(|rx| if std::env::var_os("FP_WAIT_MODELS").is_some() && self.baller.is_none() { rx.recv().ok() } else { rx.try_recv().ok() }) {
            self.baller = b;
            if self.baller.is_some() {
                self.baller_rx = None;
            }
        }
        let near = feet.distance(court.ball.at) < 1.6;
        let said = std::mem::replace(&mut self.by_ball, near);
        if !near || !self.avatar.grounded || !matches!(self.avatar.mode, AvatarMode::Walk) {
            return false;
        }
        if key && let (Some(b), Some(p)) = (&mut self.baller, &self.hero.person) {
            let (at, floor) = (feet, court.at.y);
            // Whoever is still on the way here has to wait.
            if !court.busy {
                b.begin(&p.body.person, at.with_y(floor), self.avatar.yaw, 2);
                court.busy = true;
                self.playing = true;
                self.toast("Walk to dribble, fire to shoot, E to stop");
                return true;
            }
            self.toast("Somebody is playing, wait a moment");
        } else if key {
            self.toast("One moment");
        } else if !said {
            self.toast("E: play basketball");
        }
        false
    }

    /// The player among friends at soccer, hacky sack or hockey ([`super::pitch`]):
    /// `key` beside them joins in and leaves again. True while they play.
    fn join_in(&mut self, key: bool, inp: &PlayInput, wish: Vec3) -> bool {
        let games = &mut self.alive.games;
        if games.playing() {
            if key {
                games.leave();
            }
            let (f, _) = yaw_axes(self.cam_yaw);
            games.keys(super::pitch::Keys { wish, look: f, kick: inp.fire, hard: inp.sprint || inp.aim });
            if let Some((at, yaw, v)) = games.guest() {
                self.avatar.place(at, yaw);
                self.avatar.vel = v;
            }
            return true;
        }
        // while they are being drawn, a later step will do
        if let Some(b) = self.hero.person.as_mut().and_then(|p| p.body.here()) {
            games.sees(b, self.avatar.pos);
        }
        let near = games.beside(self.avatar.pos).filter(|_| self.avatar.grounded && matches!(self.avatar.mode, AvatarMode::Walk));
        let said = std::mem::replace(&mut self.by_friends, near.is_some());
        let Some(name) = near else { return false };
        if key {
            let joins = self.hero.person.as_mut().is_some_and(|p| games.enter(&mut p.body, self.avatar.pos, self.avatar.yaw));
            self.toast(match name {
                _ if !joins && name.contains("hockey") => "One moment, your skates are being laced",
                _ if !joins => "One moment",
                "soccer" => "Walk with the ball, fire to pass or shoot, E to stop",
                "hockey" => "You are number 10 of the Harbour Foxes: skate with the puck, fire to pass or shoot, aim and fire for a slap shot, E to stop",
                "roller hockey" => "Skate with the puck, fire to pass or shoot, aim and fire for a slap shot, E to stop",
                _ => "Fire to kick it on, aim to catch it on your foot, E to stop",
            });
            return joins;
        } else if !said {
            self.toast(format!("E: play {name}"));
        }
        false
    }

    /// The player and the things in town ([`super::stands`]): `key` walks up to
    /// the nearest and uses it, `key` again or walking off stops. The wish to
    /// walk that comes out.
    fn use_things(&mut self, key: bool, jump: bool, wish: Vec3) -> Vec3 {
        let Some(crowd) = self.alive.crowd.as_mut() else { return wish };
        let moves = wish.length() > 0.3 || jump;
        let feet = self.avatar.pos;
        let Some(u) = &mut self.at_thing else {
            if !self.avatar.grounded || !matches!(self.avatar.mode, AvatarMode::Walk) {
                return wish;
            }
            let hint = crowd.stands.near(feet, BESIDE, &[]).map(|s| s.stand);
            let mut say = None;
            if key && self.hero.person.is_some() && let Some(spot) = crowd.spot_for_player(feet, 2.0) {
                self.at_thing = Some(AtThing { spot, since: 0.0, at_it: None, going: false });
            } else if key && hint.is_some() {
                say = Some("Somebody is there, wait a moment");
            } else if key && let Some(i) = crowd.passer_by(feet) {
                crowd.hello(i);
            } else if key && let Some(i) = crowd.talker(feet) {
                crowd.greets(i);
            } else if hint != self.hinted && let Some(i) = hint {
                say = Some(match crowd.stands.stands[i].knack.id.as_str() {
                    "bar" => "E: sit at the bar",
                    "drinking fountain" => "E: drink",
                    "smoke break" => "E: have a smoke",
                    "bench" => "E: sit on the bench",
                    "chair" => "E: sit down",
                    "cafe table" => "E: sit at the café",
                    "bed" => "E: lie down",
                    _ => "E: use it",
                });
            }
            self.hinted = hint;
            if let Some(s) = say {
                self.toast(s);
            }
            return wish;
        };
        let stands = &mut crowd.stands;
        u.since += DT;
        let done = match &mut u.at_it {
            None => {
                let off = (u.spot.enter - feet).with_y(0.0);
                let turn = wrap_pi(u.spot.yaw - self.avatar.yaw);
                if moves || u.since > 5.0 {
                    true
                } else if off.length() > 0.10 {
                    return off.normalize() * (0.15 + 0.5 * off.length()).min(0.5);
                } else {
                    // Turns on the spot, then begins.
                    self.avatar.vel = Vec3::ZERO;
                    self.avatar.pos += off * (8.0 * DT);
                    self.avatar.yaw = wrap_pi(self.avatar.yaw + turn.clamp(-4.0 * DT, 4.0 * DT));
                    if turn.abs() < 0.03 && off.length() < 0.02 {
                        self.avatar.place(u.spot.enter, u.spot.yaw);
                        if self.own_hands.is_none() {
                            self.own_hands = self.hero.person.as_ref().and_then(|p| super::stands::Hands::new(&p.body, 1));
                        }
                        match &mut self.own_hands {
                            Some(h) => u.at_it = Some((0.0, h.start(stands, &u.spot, None, 600.0))),
                            None => return Vec3::ZERO,
                        }
                    }
                    return Vec3::ZERO;
                }
            }
            Some((t, long)) => {
                *t += DT;
                if (moves || key) && !u.going && *t > 0.5 {
                    u.going = true;
                    if let Some(h) = &mut self.own_hands {
                        *long = h.hurry(*t);
                    }
                }
                *t >= *long
            }
        };
        if done {
            stands.left(&u.spot);
            self.at_thing = None;
            return wish;
        }
        Vec3::ZERO
    }

    fn toast(&mut self, s: impl Into<String>) {
        self.toast = Some((s.into(), self.sim_t + 3.5));
    }

    /// Seat hip point and yaw (animation convention) of car `i`.
    fn seat(&self, i: usize) -> (Vec3, f32) {
        let car = &self.garage.cars[i];
        let fwd = car.rot * Vec3::Z;
        let hip = match (car.cockpit(), car.saddle()) {
            (Some(c), _) => car.pos + car.rot * c.hip,
            (None, Some(s)) => car.pos + car.rot * (s.seat + Vec3::Y * 0.10),
            (None, None) => car.seat_eye() - car.rot * Vec3::new(0.0, 0.72, 0.0),
        };
        (hip, fwd.x.atan2(fwd.z))
    }

    /// A rider whose bike went down flies on without it.
    fn come_off(&mut self, i: usize, world: &IslandWorld) {
        let car = &self.garage.cars[i];
        let Some(v) = car.events().iter().find_map(|e| if let VehicleEvent::Thrown { velocity } = e { Some(*velocity) } else { None }) else { return };
        let (hip, yaw) = self.seat(i);
        let feet = hip - Vec3::Y * 0.75;
        let feet = feet.with_y(feet.y.max(world.height(feet.x, feet.z)));
        self.driving = None;
        self.avatar.exit_vehicle(feet, yaw, v);
        self.avatar.vel = v;
        // the bike that slides along beside them is not another accident
        if let Some(c) = self.strike_cool.first_mut() {
            *c = 1.5;
        }
        let speed = v.length();
        self.phys.hit(Hit { point: hip, impulse: v * 6.0 + Vec3::Y * (12.0 * speed).min(140.0), zone: Zone::Belly, knockdown: speed > 2.5 });
        self.combat.damage_player(((speed - 6.0).max(0.0).powi(2) * 0.12).min(60.0));
        self.toast(format!("Thrown off at {:.0} km/h: get back on and it is picked up", speed * 3.6));
    }

    /// Whether the player is in a carriage or on the footplate.
    fn in_train(&self) -> bool {
        self.driving.is_none() && self.train.as_ref().is_some_and(|t| t.inside)
    }

    /// Runs the train and takes along whoever stands in it.
    fn ride(&mut self, input: &PlayInput) {
        let on_foot = self.driving.is_none() && self.skate.is_none();
        let Some(tr) = &mut self.train else { return };
        let was = tr.aboard.is_some();
        let stick = if self.view_mode == ViewMode::Free { 0.0 } else { input.mv.y };
        let carried = tr.step(on_foot.then_some(self.avatar.pos), stick, DT);
        // one keeps the train's speed on leaving it, and loses it on boarding
        let v = tr.velocity();
        match (was, tr.aboard.is_some()) {
            (false, true) => self.avatar.vel -= v,
            (true, false) if on_foot => self.avatar.vel += v,
            _ => {}
        }
        if let Some(c) = carried {
            self.avatar.pos = c.feet;
            self.avatar.yaw = wrap_pi(self.avatar.yaw + c.turn);
            self.cam_yaw = wrap_pi(self.cam_yaw - c.turn);
        } else if on_foot && !self.phys.is_down() && v.length() > 2.5 && tr.cars().is_some_and(|c| c.push_out(self.avatar.pos, 0.3) != Vec2::ZERO) {
            // in its way
            let p = self.avatar.pos + Vec3::Y;
            self.combat.damage_player(v.length() * 5.0);
            self.phys.hit(Hit { point: p, impulse: (v + Vec3::Y * 1.5) * 70.0, zone: super::ragdoll::Zone::Chest, knockdown: true });
        }
    }

    fn step_play(&mut self, input: &PlayInput, t: f32) {
        let scene = self.scene.clone();
        self.ride(input);
        let world = IslandWorld::new(&scene.layout).with_cars(self.train.as_ref().and_then(|t| t.cars()));
        let mut vehicle_edge = input.vehicle && !self.prev_input.vehicle;
        let mut open_edge = input.open && !self.prev_input.open;
        let lock_edge = input.melee && input.aim && !(self.prev_input.melee && self.prev_input.aim);

        // ---- conversations, inventory, quests
        // E is for whatever is nearer: a stool, or the barman behind the bar.
        let ball = self.alive.crowd.as_ref().and_then(|c| c.stands.court.as_ref()).is_some_and(|c| c.ball.at.distance(self.avatar.pos) < 1.6);
        let friends = self.alive.games.playing() || self.alive.games.beside(self.avatar.pos).is_some();
        self.rpg.hands_first = self.playing || ball || friends || self.at_thing.is_some() || {
            let spot = self.alive.crowd.as_ref().and_then(|c| c.stands.near(self.avatar.pos, BESIDE, &[]));
            spot.is_some_and(|s| self.rpg.talks_from(&self.anim).is_none_or(|far| s.enter.distance(self.avatar.pos) < far))
        };
        let ev = self.rpg.step_120hz(input, &self.anim, &world, t);
        self.in_dialogue = ev.in_dialogue;
        if let Some(s) = self.survival.as_mut().filter(|_| ev.ate > 0.0) {
            s.eat(ev.ate);
        }
        for u in &ev.unlocks {
            match u {
                Unlock::WingsuitLicence => self.toast("Wingsuit licence granted: jump from the lookout and press G"),
                Unlock::Car(i) => self.toast(format!("Car {} unlocked at the harbour", i + 1)),
                Unlock::BoardTier(k) => self.toast(format!("New surfboard (tier {k}): press B in the surf")),
            }
        }
        for q in &ev.quests_completed {
            self.toast(format!("Quest complete: {q}"));
        }
        self.hero.set_board_tier(self.rpg.board_tier().max(1));
        let busy = ev.in_dialogue || ev.inventory_open;
        let mut inp = *input;
        if busy {
            inp = PlayInput { look: input.look, ..PlayInput::default() };
        }

        // ---- the steam train
        if self.driving.is_none() && !busy && let Some(tr) = &mut self.train {
            let feet = self.avatar.pos;
            let say = if vehicle_edge && let Some((say, place)) = tr.climb(feet, |p| world.ground_below(p)) {
                vehicle_edge = false;
                if let Some((p, y)) = place {
                    self.avatar.place(p, y);
                    self.cam_yaw = to_anim_yaw(y);
                    self.pivot = None;
                }
                Some(say.to_string())
            } else if inp.interact && !self.prev_input.interact {
                tr.turn().or_else(|| tr.ask(feet))
            } else if open_edge && let Some(say) = tr.open_up(feet) {
                open_edge = false;
                Some(say)
            } else {
                None
            };
            let say = tr.hold(inp.interact, DT).or(say);
            let say = tr.fit(feet, self.seen.0, self.seen.1, self.stats.is_none(), DT).or(say);
            if tr.driven() {
                inp.mv = Vec2::ZERO;
            }
            if tr.inside {
                // nothing one would do in a drawing room
                inp = PlayInput { mv: inp.mv, look: inp.look, interact: inp.interact, crouch: inp.crouch, ..PlayInput::default() };
                vehicle_edge = false;
            }
            if let Some(s) = say {
                self.toast(s);
            }
        }

        // ---- vehicles
        if vehicle_edge && !busy {
            if let Some(i) = self.driving.take() {
                let car = &self.garage.cars[i];
                let (p, v) = (car.exit_point(), car.vel);
                let fwd = car.rot * Vec3::Z;
                self.avatar.exit_vehicle(Vec3::new(p.x, world.height(p.x, p.z).max(p.y - 1.0), p.z), fwd.x.atan2(fwd.z), v);
                self.toast("On foot");
            } else if let Some(i) = self.garage.nearest_enterable(self.anim.pos) {
                self.driving = Some(i);
                self.avatar.enter_vehicle();
                self.toast(match self.garage.cars[i].ride() {
                    None => "Driving: W/S throttle and brake, A/D steer, Space handbrake, Shift boost, F get out",
                    Some(r) if r.hops() => "Riding: W/S pedal and brake, A/D lean, Shift stand up, Space load and hop, F get off",
                    Some(r) if r.bike().pedalled() => "Riding: W/S pedal and brake, A/D lean, Shift stand up, F get off",
                    Some(_) => "Riding: W/S throttle and brake, A/D lean, R pick it up, F get off",
                });
            }
        }
        if input.thoughts && !self.prev_input.thoughts {
            self.combat.show_thoughts = !self.combat.show_thoughts;
        }
        if open_edge && !busy {
            let (from, own) = self.driving.map_or((self.anim.pos, None), |i| (self.garage.cars[i].seat_eye(), Some(i)));
            if let Some((i, k)) = self.garage.door_at(from, own) {
                let car = &mut self.garage.cars[i];
                let open = car.shell().is_some_and(|s| !s.door_is_open(k));
                car.open_door(k, open);
            }
        }
        let here = self.driving.map_or(self.anim.pos, |i| self.garage.cars[i].pos);
        self.garage.fetch_near(here);
        self.garage.seen_from(here);
        if let Some(i) = self.driving {
            let vi = VehicleInput {
                throttle: inp.mv.y.max(0.0),
                brake: (-inp.mv.y).max(0.0),
                steer: inp.mv.x,
                handbrake: inp.jump,
                boost: inp.sprint,
            };
            self.garage.step_120hz(Some((i, &vi)), &world.without_flora());
            if inp.reload && !self.prev_input.reload {
                self.garage.cars[i].recover_upright(&world);
            }
            // Ctrl: transfer case high / low range; Q: rig or drop the winch
            if inp.crouch && !self.prev_input.crouch && self.garage.cars[i].crawl.capable {
                let c = &mut self.garage.cars[i];
                c.crawl.toggle_low();
                let msg = if c.crawl.low_range { "4L: crawl governor, lockers, sway bars off, airing down" } else { "4H" };
                self.toast(msg);
            }
            if inp.melee && !self.prev_input.melee && self.garage.cars[i].crawl.capable {
                let had = self.garage.cars[i].winch.is_some();
                let on = self.garage.cars[i].toggle_winch(&world);
                self.toast(if on { "Winch rigged: lift off the throttle to reel in" } else if had { "Winch stowed" } else { "Nothing to winch to ahead" });
            }
            self.hero.set_steer(vi.steer);
            self.come_off(i, &world);
        } else {
            self.garage.step_120hz(None, &world.without_flora());
        }
        let ro = self.react.step(&mut self.garage, &mut self.causal, &world, self.driving, self.anim.pos);
        self.shake = (self.shake + ro.shake).min(1.0);
        self.garage.hold(ro.stop);
        if ro.player_damage > 0.0 && self.driving.is_none() {
            self.combat.damage_player(ro.player_damage);
        }
        if ro.exploded {
            self.toast("BOOM");
        } else if !ro.failed.is_empty() {
            let mut line = ro.failed.iter().take(3).map(|f| f.says()).collect::<Vec<_>>().join(", ");
            line[..1].make_ascii_uppercase();
            self.toast(line);
        }
        for &c in &ro.blasts {
            self.blast_bodies(c, &world);
        }
        self.car_strikes(&world);

        // ---- skateboard: K drops the board under the feet / picks it up
        let skate_edge = inp.skate && !self.prev_input.skate && !busy && self.driving.is_none();
        if skate_edge {
            if let Some(s) = self.skate.take() {
                let (f, yaw) = (s.feet(), s.yaw());
                let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
                self.avatar.place(f, yaw);
                self.avatar.vel = fwd * s.speed().min(4.0);
                self.toast("Board picked up");
            } else if matches!(self.avatar.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch) && self.avatar.grounded {
                let spot = skate_spot(&scene.layout);
                self.avatar.enter_skate();
                self.skate = Some(SkateSession::new(self.avatar.pos, self.avatar.yaw, self.avatar.vel, &spot, floors(&scene)));
                self.toast("A or D with Space: kickflip, heelflip. In the air they spin");
            }
        }
        if self.skate.is_some() && self.driving.is_none() {
            let spot = skate_spot(&scene.layout);
            let c = SkateControls {
                mv: inp.mv,
                pop: inp.jump,
                powerslide: inp.sprint,
                manual: inp.crouch,
                revert: inp.melee,
                grab: inp.interact,
                mouse_stick: inp.aim,
                look: input.look,
            };
            let (mut splash, mut on_foot) = (false, false);
            if let Some(s) = self.skate.as_mut() {
                if let Some(scale) = self.hero.rider_scale() {
                    s.fit(scale);
                }
                s.step(&c, &world, &spot, t);
                for e in s.events.clone() {
                    match e {
                        SkateEvent::Bailed => {
                            self.causal.impulse(s.feet(), 1.2, ImpulseKind::ImpactDust);
                            self.shake = (self.shake + 0.35).min(1.0);
                        }
                        SkateEvent::Landed(_) => {}
                        SkateEvent::Splash => splash = true,
                        SkateEvent::OnFoot => on_foot = true,
                        _ => {}
                    }
                }
                self.avatar.pos = s.feet();
                self.avatar.yaw = s.yaw();
                self.avatar.set_external_mode(s.mode());
                // the chase camera swings in behind the board unless the mouse is flicking or looking
                if !inp.aim && input.look.length_squared() < 1e-8 && s.speed() > 1.5 && !s.is_bailed() {
                    let goal = to_anim_yaw(s.rig.rider_yaw);
                    self.cam_yaw = wrap_pi(self.cam_yaw + wrap_pi(goal - self.cam_yaw) * (1.0 - (-2.2 * DT).exp()));
                }
            }
            if splash {
                let s = self.skate.take().expect("skating");
                self.avatar.exit_vehicle(s.feet(), s.rig.rider_yaw, s.rig.rider_vel);
                self.toast("Splash: the board is gone");
            } else if on_foot {
                let s = self.skate.take().expect("skating");
                self.avatar.place(s.feet(), s.yaw());
                self.toast("Ran it out  (K: back on the board)");
            }
        }

        // ---- body
        if let Some(i) = self.driving {
            let (hip, yaw) = self.seat(i);
            self.avatar.pos = hip;
            self.avatar.yaw = yaw;
        } else if self.skate.is_some() {
            // the skate session owns the body this tick
        } else if self.step_physique(&world, t) {
            // down or getting up: the reaction layer owns the body this tick
        } else {
            let (f, r) = yaw_axes(self.cam_yaw);
            let wish = (r * inp.mv.x + f * inp.mv.y).clamp_length_max(1.0) * self.phys_control * if self.combat.fight.acting() { 0.0 } else { 1.0 };
            let key = inp.interact && !self.prev_input.interact;
            let playing = self.at_thing.is_none() && (self.play_ball(key, inp.fire, wish, &world) || self.join_in(key, &inp, wish));
            let wish = if playing { Vec3::ZERO } else { self.use_things(key, inp.jump, wish) };
            let ai = AvatarInput {
                mv: Vec2::new(wish.x, wish.z),
                jump: inp.jump,
                sprint: inp.sprint,
                crouch: inp.crouch,
                wingsuit: inp.wingsuit,
                jetpack: inp.jetpack,
                dodge: inp.dodge,
                surf: inp.surf,
                pump: inp.jump,
                aim_pitch: self.cam_pitch,
            };
            let indoors = self.in_train();
            let hulls = self.outlines.near(self.garage.cars.iter(), self.avatar.pos, 6.0);
            let world = world.clone().with_parked(&hulls);
            let ai = if indoors { ai } else { self.traverse.pre_step(ai, &mut self.avatar, &world) };
            match &mut self.survival {
                _ if playing || self.at_thing.as_ref().is_some_and(|u| u.at_it.is_some()) => {}
                Some(s) => s.step(&mut self.avatar, &mut self.combat, &ai, &world, t),
                None => self.avatar.step_120hz(&ai, &world, t),
            }
            if !indoors {
                self.traverse.post_step(&mut self.avatar, &world, &ai);
            }
            self.clear_of_cars(&world);
            if self.phys_push != Vec3::ZERO && !self.combat.fight.acting() {
                // stagger steps: the body walks off the disturbance
                let q = self.avatar.pos + self.phys_push * DT;
                if !world.blocked(q + Vec3::Y * 0.3, 0.3) {
                    let g = world.ground_below(q + Vec3::Y * 0.5);
                    if (g - self.avatar.pos.y).abs() < 0.5 {
                        self.avatar.pos = Vec3::new(q.x, if self.avatar.grounded { g } else { q.y }, q.z);
                    }
                }
            }
            // soaked by what the body is in; rain wets slowly; air dries
            {
                let a = &self.avatar;
                let depth = world.water_at(a.pos + Vec3::Y * 0.3, t).map_or(0.0, |w| w.height - a.pos.y);
                let in_water = match a.mode {
                    AvatarMode::Swim | AvatarMode::Dive | AvatarMode::Wipeout => 1.0,
                    AvatarMode::Paddle | AvatarMode::Surf => 0.85,
                    _ => smoothstep(0.1, 1.3, depth),
                };
                let rain = if indoors { 0.0 } else { self.alive.weather.env().rain };
                let w = (self.hero_wet - DT / 100.0 * (1.0 - rain)).max(0.0) + rain * DT / 25.0;
                self.hero_wet = w.max(in_water).min(1.0);
            }
            for e in self.avatar.events().to_vec() {
                let p = self.avatar.pos;
                match e {
                    AvatarEvent::Splash { speed } => self.causal.impulse(p, (speed / 4.0).clamp(0.5, 5.0), ImpulseKind::Splash),
                    AvatarEvent::HardLanding { speed } | AvatarEvent::Crashed { speed } => {
                        self.causal.impulse(p, (speed / 6.0).clamp(0.5, 4.0), ImpulseKind::ImpactDust);
                        self.shake = (self.shake + speed / 30.0).min(1.0);
                        // fall damage by drop height; a long drop goes limp on landing
                        let dmg = fall_damage(speed, self.avatar.tuning.gravity);
                        if dmg > 0.0 {
                            self.combat.damage_player(dmg);
                            self.toast(format!("Fall damage {dmg:.0}"));
                        }
                        if matches!(e, AvatarEvent::Crashed { .. }) && speed > 9.0 {
                            // flew into the ground / a wall: thrown on along the
                            // flight path, tumbling from the chest (the avatar
                            // kept 35 % of its velocity through the impact)
                            let dir = (self.avatar.vel / 0.35).normalize_or(Vec3::Z);
                            let throw = Vec3::new(dir.x, dir.y.max(0.0) + 0.25, dir.z).normalize_or(Vec3::Y);
                            let j = (speed * 78.0 * 0.35).min(1800.0);
                            self.phys.hit(Hit { point: p + Vec3::Y * 1.3, impulse: throw * j, zone: super::ragdoll::Zone::Chest, knockdown: true });
                        } else if landing_knocks_down(speed, self.avatar.tuning.gravity) || self.combat.vitals().health <= 0.0 {
                            let v = self.avatar.vel + Vec3::new(0.0, -speed * 0.3, 0.0);
                            self.phys.hit(Hit { point: p + Vec3::Y * 0.2, impulse: v * 78.0 * 0.4, zone: super::ragdoll::Zone::LeftLeg, knockdown: true });
                        }
                    }
                    AvatarEvent::LandingRoll { .. } => {
                        self.causal.impulse(p, 0.8, ImpulseKind::ImpactDust);
                        self.shake = (self.shake + 0.15).min(1.0);
                    }
                    AvatarEvent::Wipeout => self.causal.impulse(p, 2.0, ImpulseKind::Splash),
                    _ => {}
                }
            }
        }
        let mut anim = self.avatar.anim();
        if let Some(s) = self.skate.as_ref().filter(|_| self.driving.is_none()) {
            anim = s.anim(self.cam_pitch);
        }
        if let Some(i) = self.driving {
            let (hip, yaw) = self.seat(i);
            anim.mode = AvatarMode::Driving;
            anim.pos = hip;
            anim.yaw = yaw;
            anim.velocity = self.garage.cars[i].vel;
        }
        self.hero.set_seat(self.driving.and_then(|i| {
            let car = &self.garage.cars[i];
            car.cockpit().map(|c| {
                let wheel = c.wheel + self.garage.wheel_pushed(i);
                let ahead = car.lurch().dot(car.rot * Vec3::Z);
                (Cockpit { recline: (c.recline - 1.1 * ahead).clamp(-0.6, 1.2), turned: car.helm(), wheel, ..*c }, Quat::from_rotation_y(-self.seat(i).1) * car.rot)
            })
        }));
        self.wake_timer -= DT;
        if matches!(anim.mode, AvatarMode::Wingsuit) && self.wake_timer <= 0.0 {
            self.wake_timer = 0.08;
            self.causal.impulse(anim.pos + Vec3::Y, anim.velocity.length(), ImpulseKind::WingsuitWake);
        }

        // ---- combat (on foot only)
        // (nor does anyone who stands and watches the traffic, nor where a film is made of the town)
        self.combat.holstered = !self.watched.is_empty() || self.playing || self.alive.games.among(self.avatar.pos) || self.at_thing.is_some() || self.in_train() || self.train.as_ref().is_some_and(|t| t.at_work()) || self.garage.head_on.is_some();
        if let Some(c) = self.alive.crowd.as_mut() {
            c.street.gun = None;
            // What they did in this step reaches the player now or never.
            self.combat.town_acts = std::mem::take(&mut c.street.acts);
            if let Some(s) = c.street.said.pop() {
                c.street.said.clear();
                self.toast(format!("{}: {}", s.name, s.words));
            } else if let Some(n) = c.street.news.take() {
                self.toast(n);
            }
        }
        self.is_arrested(&world);
        if self.combat_enabled && self.driving.is_none() && self.skate.is_none() && !busy && !self.combat.holstered {
            if lock_edge {
                self.combat.toggle_lock_on();
            }
            let (f, _) = yaw_axes(self.cam_yaw);
            let (sp, cp) = self.cam_pitch.sin_cos();
            let dir = f * cp + Vec3::Y * sp;
            let first = self.view_mode == ViewMode::First;
            let eye = if first { self.hero.head_pos() } else { anim.pos + Vec3::Y * 1.6 - dir * 3.5 };
            self.combat.car_targets = DriveReact::car_targets(&self.garage, anim.pos);
            if let Some((feet, size)) = self.hero.fight_feet() {
                (self.combat.fight.feet, self.combat.fight.scale) = (Some(feet), size);
            }
            if let Some(c) = self.alive.crowd.as_mut().filter(|_| (inp.aim || inp.fire) && self.combat.current_gun().is_some()) {
                c.street.gun = Some(dir);
            }
            if let Some(c) = self.alive.crowd.as_mut() {
                self.combat.townsfolk = c.targets(anim.pos);
            }
            let ce = self.combat.step_120hz(&inp, &anim, eye, dir, first, &world, t);
            if let Some(c) = self.alive.crowd.as_mut() {
                c.street.bang |= self.combat.has_just_fired();
                for h in &ce.town_hits {
                    c.is_struck(h);
                }
            }
            self.alive.on_combat(&ce, self.combat.weapon, anim.pos);
            let dead_now = ce.player_dead && !self.phys.is_down();
            for &(p, d, dmg) in &ce.player_hits {
                self.phys.hit(Hit::bullet(self.avatar.pos, self.avatar.yaw, p, d, dmg, dead_now));
            }
            if dead_now && ce.player_hits.is_empty() {
                self.phys.collapse(self.avatar.vel);
            }
            for &(ci, p, d, dmg) in &ce.car_hits {
                if let Some(car) = self.garage.cars.get_mut(ci) {
                    car.bullet_hit(p, d, dmg);
                }
            }
            for b in &ce.car_blows {
                if let Some(car) = self.garage.cars.get_mut(b.car)
                    && let Some((at, _)) = car.struck(b.from, b.dir, b.reach, b.wide, b.joules, b.push)
                {
                    self.combat.car_struck(b, at);
                }
            }
            for (p, s, k) in &ce.causal {
                self.causal.impulse(*p, *s, *k);
            }
            if let Some((id, prog)) = ce.anim_action {
                anim.action_id = id;
                anim.action = prog;
            }
            if ce.root_motion.length_squared() > 0.0 {
                let p = self.avatar.pos + ce.root_motion;
                if !world.blocked(p, 0.3) {
                    self.avatar.pos = Vec3::new(p.x, p.y.max(world.height(p.x, p.z)), p.z);
                }
                self.clear_of_cars(&world);
            }
            if let Some(y) = ce.face_yaw {
                self.avatar.yaw = y;
            }
            self.cam_yaw = wrap_pi(self.cam_yaw + ce.look_kick.x);
            self.cam_pitch = (self.cam_pitch + ce.look_kick.y).clamp(PITCH_MIN, PITCH_MAX);
            self.fov_scale = ce.fov_scale;
            self.shake = (self.shake + ce.camera_shake).min(1.0);
            self.shoulder_aim = ce.shoulder_aim;
            if ce.player_dead && !self.prev_input.interact && inp.interact {
                self.combat.revive();
            }
            if ce.kills > 0 {
                self.toast(format!("{} down", ce.kills));
            }
        } else {
            self.fov_scale = 1.0;
            self.shoulder_aim = false;
            self.combat.fight.cue = None;
        }
        self.hero.set_fight(self.combat.fight.cue.as_ref());
        self.hero.set_gun(self.combat.gun_in_hand());
        self.hero.set_held(match self.combat.weapon {
            WeaponKind::Rifle | WeaponKind::Shotgun | WeaponKind::Sniper | WeaponKind::Coil => Held::Rifle,
            WeaponKind::Pistol => Held::Pistol,
            WeaponKind::Blade => Held::Machete,
            WeaponKind::Great => Held::Great,
            WeaponKind::Dual => Held::Dual,
            WeaponKind::Staff => Held::Staff,
            WeaponKind::Spear => Held::Spear,
            WeaponKind::Dagger => Held::Dagger,
            WeaponKind::Hatchet => Held::Hatchet,
            WeaponKind::Fists => Held::None,
        });
        self.hero.set_look_at(self.combat.locked_target());
        self.hero.set_gaze((self.view_mode != ViewMode::Free).then(|| yaw_axes(self.cam_yaw).0));
        self.hero.set_feels(self.combat.minds.yours());
        self.hero.set_tired(1.0 - self.avatar.stamina);
        self.anim = anim;
    }

    /// Step the hero's reaction layer. Returns true while the body is down
    /// (ragdoll or get-up): the locomotion rig is frozen under it.
    fn step_physique(&mut self, world: &IslandWorld, t: f32) -> bool {
        self.phys_control = 1.0;
        self.phys_push = Vec3::ZERO;
        if !self.phys.active() {
            // Over a kerb nobody saw: the body lies where it fell. The camera
            // goes there in a third of a second.
            let Some((p, yaw)) = self.hero.lies() else { return false };
            self.avatar.pos = self.avatar.pos.lerp(p, 0.05);
            self.avatar.yaw = yaw;
            self.avatar.vel = Vec3::ZERO;
            return true;
        }
        let sk = self.hero.ch.sk.clone();
        let g = self.hero.drawn_globals();
        let m = self.hero.model();
        let dead = self.combat.vitals().health <= 0.0;
        let o = self.phys.step(self.avatar.pos, self.avatar.vel, self.avatar.yaw, world, t, Some((&sk, &g, m)), dead);
        for (p, v) in o.thuds.iter().flatten() {
            self.causal.impulse(*p, (v / 6.0).clamp(0.3, 1.5), ImpulseKind::ImpactDust);
        }
        if o.fell {
            self.shake = (self.shake + 0.4).min(1.0);
        }
        if o.down {
            if let Some((p, y)) = o.feet {
                self.avatar.pos = p;
                self.avatar.yaw = y;
            }
            self.avatar.vel = Vec3::ZERO;
            return true;
        }
        if o.stood_up {
            if let Some((p, y)) = o.feet {
                self.avatar.place(p, y);
            }
        }
        self.phys_control = o.control;
        self.phys_push = o.push;
        false
    }

    /// An explosion at `c` throws every body near it.
    fn blast_bodies(&mut self, c: Vec3, world: &IslandWorld) {
        let _ = world;
        let falloff = |d: f32| (1.0 / (1.0 + d * d / 40.0)) * if d < 22.0 { 1.0 } else { 0.0 };
        if self.driving.is_none() {
            let s = falloff(self.avatar.pos.distance(c));
            if s > 0.05 {
                self.phys.hit(Hit::blast(self.avatar.pos, c, s));
            }
        }
        for i in 0..self.rpg.npc_count() {
            let p = self.rpg.npc_state(i).pos;
            let s = falloff(p.distance(c));
            if s > 0.05 {
                self.rpg.phys[i].hit(Hit::blast(p, c, s));
            }
        }
        for e in &mut self.combat.enemies {
            let s = falloff(e.pos.distance(c));
            if s > 0.05 {
                let h = Hit::blast(e.pos, c, s);
                e.knock(h.point, h.impulse, h.knockdown);
                if s > 0.5 {
                    e.take_hit(120.0 * s, 80.0, h.impulse.normalize_or(Vec3::Y));
                }
            }
        }
    }

    /// A car that stands or creeps is as solid as a wall to someone on foot; a faster one strikes
    /// ([`Self::car_strikes`]).
    fn clear_of_cars(&mut self, world: &IslandWorld) {
        if self.driving.is_some() || self.skate.is_some() || !matches!(self.avatar.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch) {
            return;
        }
        for c in &self.garage.cars {
            if c.pos.distance_squared(self.avatar.pos) > 15.0 * 15.0 || c.vel.length_squared() > 2.5 * 2.5 {
                continue;
            }
            let aside = c.step_aside(self.avatar.pos, 0.3);
            let p = self.avatar.pos + aside;
            if aside == Vec3::ZERO || world.blocked(p + Vec3::Y * 0.3, 0.25) {
                continue;
            }
            self.avatar.pos = p;
            let out = aside.normalize_or_zero();
            self.avatar.vel -= out * self.avatar.vel.dot(out).min(0.0);
        }
    }

    /// Cars hitting people: the hero on foot, townsfolk and raiders. The body
    /// reacts by zone and speed (stumble, or thrown into a ragdoll), takes
    /// damage, and the car loses the momentum it gave away.
    fn car_strikes(&mut self, world: &IslandWorld) {
        let _ = world;
        let n_npc = self.rpg.npc_count();
        let n_foe = self.combat.enemies.len();
        let n_out = self.alive.bailout.people.len();
        let n = 1 + n_npc + n_foe + n_out + self.alive.crowd.as_ref().map_or(0, |c| c.walkers.len());
        self.strike_cool.resize(n, 0.0);
        for c in &mut self.strike_cool {
            *c = (*c - DT).max(0.0);
        }
        for ci in 0..self.garage.cars.len() {
            let (pos, rot, vel, he, mass) = {
                let c = &self.garage.cars[ci];
                (c.pos, c.rot, c.vel, c.spec.half_extents, c.spec.mass_kg)
            };
            if vel.length() < 2.5 {
                continue;
            }
            let inv = rot.inverse();
            // (body index, feet, velocity, yaw)
            let mut bodies: Vec<(usize, Vec3, Vec3, f32)> = Vec::new();
            if self.driving != Some(ci) && self.driving.is_none() && self.skate.is_none() {
                bodies.push((0, self.avatar.pos, self.avatar.vel, self.avatar.yaw));
            }
            for i in 0..n_npc {
                let s = self.rpg.npc_state(i);
                if !s.indoors {
                    bodies.push((1 + i, s.pos, Vec3::ZERO, s.yaw));
                }
            }
            for (i, e) in self.combat.enemies.iter().enumerate() {
                if e.kind == super::combat::enemies::EnemyKind::Raider && e.alive() {
                    bodies.push((1 + n_npc + i, e.pos, e.vel, e.yaw));
                }
            }
            // whoever has got out stands on the road, too
            for (i, p) in self.alive.bailout.people.iter().enumerate() {
                if !p.phys.is_down() {
                    bodies.push((1 + n_npc + n_foe + i, p.feet, Vec3::ZERO, p.yaw));
                }
            }
            if let Some(c) = &self.alive.crowd {
                bodies.extend(c.on_foot().map(|(i, at, v, yaw)| (1 + n_npc + n_foe + n_out + i, at, v, yaw)));
            }
            for (k, feet, bvel, yaw) in bodies {
                if self.strike_cool[k] > 0.0 {
                    continue;
                }
                let b = feet + Vec3::Y * 0.9;
                let l = inv * (b - pos);
                if l.x.abs() > he[0] + 0.3 || l.z.abs() > he[2] + 0.3 || l.y < -he[1] - 1.3 || l.y > he[1] + 0.9 {
                    continue;
                }
                let rel = vel - bvel;
                // only when the car is moving into the body
                if rel.dot(b - pos) < 0.0 && l.z.abs() < he[2] - 0.2 && l.x.abs() < he[0] - 0.2 {
                    continue;
                }
                let speed = rel.length();
                if speed < 2.5 {
                    continue;
                }
                self.strike_cool[k] = 0.6;
                let bumper = pos + rot * Vec3::new(l.x.clamp(-he[0], he[0]), (-he[1] + 0.35).max(l.y.min(he[1])), l.z.clamp(-he[2], he[2]));
                let contact = Vec3::new(b.x, bumper.y.clamp(feet.y + 0.3, feet.y + 1.4), b.z);
                let hit = Hit::vehicle(feet, yaw, contact, rel, mass);
                let dmg = ((speed - 2.0) * (speed - 2.0) * 0.45).min(400.0);
                {
                    let car = &mut self.garage.cars[ci];
                    car.vel -= rel * (78.0 / mass) * 0.9;
                }
                if self.driving == Some(ci) {
                    self.shake = (self.shake + (speed / 40.0).min(0.3)).min(1.0);
                }
                self.causal.impulse(contact, (speed / 8.0).clamp(0.3, 1.5), ImpulseKind::ImpactDust);
                if k == 0 {
                    self.phys.hit(hit);
                    self.combat.damage_player(dmg);
                    self.toast(format!("Hit by a car at {:.0} km/h", speed * 3.6));
                } else if k <= n_npc {
                    self.rpg.phys[k - 1].hit(hit);
                } else if k > n_npc + n_foe + n_out {
                    if let Some(c) = &mut self.alive.crowd {
                        c.run_over_by(k - 1 - n_npc - n_foe - n_out, hit, speed, self.driving == Some(ci));
                    }
                } else if k > n_npc + n_foe {
                    self.alive.bailout.people[k - 1 - n_npc - n_foe].phys.hit(hit);
                } else {
                    let e = &mut self.combat.enemies[k - 1 - n_npc];
                    e.knock(hit.point, hit.impulse, hit.knockdown);
                    e.take_hit(dmg, 100.0, rel.normalize_or(Vec3::Z));
                }
            }
        }
    }

    /// What the player reads, and apart from it the numbers for testing.
    fn hud(&self, frame_time: f32) -> (Screen, Vec<HudText>, (Vec<HudText>, Vec<HudRect>)) {
        let mut s = Screen::default();
        let free = self.view_mode == ViewMode::Free;
        let first = self.view_mode == ViewMode::First;
        let numbers = self.numbers(frame_time);
        let thoughts = if free || self.driving.is_some() { Vec::new() } else { self.combat.thoughts() };
        if free {
            s.text(TOP, Vec2::new(0.0, MARGIN), 22.0, Align::Centre, QUIET, "Free camera");
            return (s, thoughts, numbers);
        }
        let talking = self.in_dialogue;
        let skating = self.skate.is_some();
        // the wheel and the board leave no hand for a gun
        let armed = !self.combat.holstered && !skating && !matches!(self.anim.mode, AvatarMode::Surf | AvatarMode::Paddle | AvatarMode::Wingsuit | AvatarMode::Parachute);
        let car = self.driving.map(|i| &self.garage.cars[i]);
        if let Some(c) = car {
            let v = self.combat.vitals();
            s.vitals(v.health / v.max_health, v.stamina / v.max_stamina);
            self.dashboard(&mut s, c);
        } else if !talking {
            self.combat.show(&mut s, first, armed);
        }
        if let Some(n) = self.survival.as_ref().filter(|_| !talking) {
            s.needs(n.needs());
            if let Some(w) = n.word() {
                s.text(LEFT_LOW, Vec2::new(MARGIN, -MARGIN - 48.0), 21.0, Align::Left, PAPER, w);
            }
        }
        self.rpg.show(&mut s);
        if talking {
            return (s, thoughts, numbers);
        }
        // how fast, for whoever is not simply on foot
        if car.is_none() {
            let fast = match self.anim.mode {
                AvatarMode::Jetpack => Some((self.avatar.vel.length(), "Jetpack")),
                AvatarMode::Wingsuit => Some((self.anim.speed, "Wingsuit")),
                AvatarMode::Parachute => Some((self.anim.speed, "Parachute")),
                AvatarMode::Surf => Some((self.anim.speed, "Surfing")),
                AvatarMode::Skate | AvatarMode::Grind => Some((self.anim.speed, "")),
                _ => None,
            };
            if let Some((v, what)) = fast.filter(|_| !armed) {
                s.pace(v * 3.6, what);
            }
            if self.anim.mode == AvatarMode::Jetpack {
                let (fuel, _) = self.avatar.jetpack_gauge();
                s.bar(LOW, Vec2::new(-110.0, -MARGIN - 8.0), Vec2::new(220.0, 8.0), fuel, if fuel < 0.25 { EMBER } else { GOLD });
                s.text(LOW, Vec2::new(0.0, -MARGIN - 28.0), 19.0, Align::Centre, QUIET, "Fuel");
            }
        }
        if let Some((msg, until)) = &self.toast {
            let left = until - self.sim_t;
            if left > 0.0 {
                s.prompt(TOP, Vec2::new(0.0, 150.0), msg, (left * 3.0).min(1.0));
            }
        }
        // what can be done right here, one under the other
        let mut y = 130.0;
        let mut offer = |s: &mut Screen, text: &str| {
            s.prompt(MIDDLE, Vec2::new(0.0, y), text, 1.0);
            y += 58.0;
        };
        if let Some(tr) = &self.train {
            if let Some(h) = tr.hint(self.anim.pos).filter(|_| car.is_none()) {
                offer(&mut s, &h);
            }
            if tr.at_work() {
                s.text(LOW, Vec2::new(0.0, -MARGIN), 20.0, Align::Centre, QUIET, "Hold E for more, O for all of it, walk away to leave it");
            }
            if let Some([r, b, v]) = tr.gauges() {
                s.pace(v * 3.6, "Engine");
                for (k, (what, f)) in [("Regulator", r), ("Brake", b)].into_iter().enumerate() {
                    let x = -230.0 + 250.0 * k as f32;
                    s.text(LOW, Vec2::new(x, -MARGIN - 26.0), 20.0, Align::Left, QUIET, what);
                    s.bar(LOW, Vec2::new(x, -MARGIN - 8.0), Vec2::new(210.0, 8.0), f, if k == 0 { GOLD } else { EMBER });
                }
            }
        }
        if car.is_none() && !skating {
            if let Some(i) = self.garage.nearest_enterable(self.anim.pos) {
                offer(&mut s, if self.garage.cars[i].ride().is_some() { "F  Ride" } else { "F  Drive" });
            }
            if let Some((i, k)) = self.garage.door_at(self.anim.pos, None) {
                if let Some(shell) = self.garage.cars[i].shell() {
                    // which side it is on goes without saying
                    let name = shell.doors()[k].name.replace(" left", "").replace(" right", "");
                    offer(&mut s, &format!("O  {} {name}", if shell.door_is_open(k) { "Shut" } else { "Open" }));
                }
            }
        }
        if let Some(sk) = &self.skate {
            if let Some((line, pts, state)) = sk.hud_line() {
                let (c, points) = match state {
                    -1 => (EMBER, "Bailed".to_string()),
                    1 => (LEAF, format!("+ {pts}")),
                    _ => (GOLD, format!("{pts}")),
                };
                s.text(LOW, Vec2::new(0.0, -210.0), 46.0, Align::Centre, c, points);
                s.text(LOW, Vec2::new(0.0, -164.0), 25.0, Align::Centre, PAPER, line);
            }
            // the balance on rails and manuals: a bow with a bead that must not run off
            use foreplay_physics::skate_v2::SkateState;
            if matches!(sk.rig.state, SkateState::Grinding | SkateState::Manual | SkateState::NoseManual) && !sk.is_bailed() {
                let b = sk.rig.balance_meter.clamp(-1.0, 1.0);
                let (r, wide) = (150.0, 0.7);
                s.arc(MIDDLE, Vec2::ZERO, r, 5.0, -wide, wide, faded(PAPER, 0.35));
                let a = b * wide;
                s.dot(MIDDLE, Vec2::new(a.sin(), -a.cos()) * r, 8.0, if b.abs() > 0.7 { EMBER } else { LEAF });
            }
        }
        // in the first half minute, where to find the rest
        let a = (26.0 - self.sim_t).min(self.sim_t - 1.5).clamp(0.0, 1.0);
        if a > 0.0 && car.is_none() {
            s.prompt(LOW, Vec2::new(0.0, -MARGIN - 14.0), if skating { "Space  Pop     Shift  Slide     Ctrl  Manual     K  Step off" } else { "K  Skate     G  Wingsuit     J  Jetpack     P  All keys" }, a);
        }
        (s, thoughts, numbers)
    }

    /// The driver's display: the dial, and what is wrong or switched on.
    fn dashboard(&self, s: &mut Screen, c: &foreplay_gameplay::Vehicle) {
        s.dial(c.speed_kmh(), c.spec.top_speed_mps * 3.6, &match c.gear {
            g if g < 0 => "R".to_string(),
            0 => "N".to_string(),
            g => g.to_string(),
        });
        let mut y = -MARGIN - 236.0;
        let mut say = |s: &mut Screen, rgba, t: String| {
            s.text(RIGHT_LOW, Vec2::new(-MARGIN, y), 21.0, Align::Right, rgba, t);
            y -= 30.0;
        };
        if c.wrecked {
            say(s, EMBER, "Wrecked".into());
        } else if c.burning {
            say(s, EMBER, "Engine on fire, get out".into());
        } else if c.submerged > 0.6 {
            say(s, EMBER, "Engine flooded".into());
        } else if let Some(f) = c.bay.as_ref().and_then(|b| b.faults().next()) {
            say(s, GOLD, f.says().into());
        } else if c.engine_health < 650.0 {
            say(s, GOLD, "Engine damaged".into());
        }
        if let Some(b) = c.bay.as_ref().filter(|b| b.heat > 108.0) {
            say(s, GOLD, format!("Running hot, {:.0} °C", b.heat));
        }
        if c.wheels.iter().any(|w| !w.attached) {
            say(s, EMBER, "Lost a wheel".into());
        }
        if c.crawl.capable {
            let cr = &c.crawl;
            if cr.low_range {
                say(s, SEA, "Low range".into());
            }
            match cr.lockers {
                [true, true] => say(s, SEA, "Both axles locked".into()),
                [true, false] => say(s, SEA, "Front axle locked".into()),
                [false, true] => say(s, SEA, "Rear axle locked".into()),
                _ => {}
            }
            if cr.pressure_bar < 2.1 {
                say(s, SEA, format!("Tyres at {:.1} bar", cr.pressure_bar));
            }
            if let Some(w) = &c.winch {
                say(s, SEA, format!("Winch {:.0} kN", w.tension / 1000.0));
            }
        }
    }

    /// Place, frame times and tyres: for testing, asked for in the settings panel.
    fn numbers(&self, frame_time: f32) -> (Vec<HudText>, Vec<HudRect>) {
        let p = if self.view_mode == ViewMode::Free { self.free_pos } else { self.anim.pos };
        let mode = if self.driving.is_some() { "DRIVING" } else { mode_name(self.anim.mode) };
        let fps = match self.stats {
            Some((fps, ms, scale)) => format!("{fps:.0} fps  {ms:.1} ms  res {:.0}%", scale * 100.0),
            None => format!("scripted  t {frame_time:.2}s"),
        };
        let soc = self.alive.society_snapshot();
        let society = format!(
            "society  d{} {:02}:00  drv {}  cong {:.0}%  disp {}  news {}  {:.0} dB",
            soc.day,
            soc.hour,
            soc.active_drivers,
            soc.mean_congestion * 100.0,
            soc.active_dispatches,
            soc.active_memes,
            soc.ambient_db_spl,
        );
        let lines = [
            mode.to_string(),
            format!("x {:.0}  y {:.1}  z {:.0}   {}", p.x, p.y, p.z, self.alive.weather.label()),
            fps,
            society,
        ];
        let mut texts: Vec<HudText> = lines.into_iter().enumerate().map(|(k, text)| HudText { pos: Vec2::new(0.025, 0.035 + 0.025 * k as f32), size_px: 14.0, rgba: [0.85, 0.9, 0.95, 0.85], text }).collect();
        let mut rects = Vec::new();
        if let (Some(i), true) = (self.driving, self.view_mode != ViewMode::Free) {
            let (t, r) = DriveReact::telemetry(&self.garage.cars[i]);
            texts.extend(t);
            rects.extend(r);
        }
        (texts, rects)
    }
}

/// The island's floors for a skate session.
fn floors(scene: &Arc<Scene>) -> super::skate::Floors {
    let scene = scene.clone();
    Arc::new(move |p| IslandWorld::new(&scene.layout).ground_below(p))
}

impl Game for IslandGame {
    fn step_120hz(&mut self, input: &PlayInput, t: f32) {
        self.ticks += 1;
        self.sim_t = t;
        if !(self.skate.is_some() && input.aim) {
            self.cam_yaw = wrap_pi(self.cam_yaw + input.look.x);
            self.cam_pitch = (self.cam_pitch + input.look.y).clamp(PITCH_MIN, PITCH_MAX);
        }
        if input.toggle_view && !self.prev_input.toggle_view {
            self.view_mode = match self.view_mode {
                ViewMode::Third => ViewMode::First,
                ViewMode::First => {
                    self.free_pos = self.anim.pos + Vec3::Y * 1.7;
                    self.prev_free_pos = self.free_pos;
                    ViewMode::Free
                }
                ViewMode::Free => ViewMode::Third,
            };
        }
        self.prev_anim = self.anim;
        if self.view_mode == ViewMode::Free {
            self.ride(input);
            self.step_free(input);
        } else {
            self.step_play(input, t);
        }
        self.shake *= (-4.0 * DT).exp();
        super::weather_fx::Alive::step(self, input, t);
        self.prev_input = *input;
    }

    fn frame(&mut self, alpha: f32, t: f32) -> PlayFrame {
        let dt = self.last_frame_t.map(|l| (t - l).clamp(0.0, 0.25)).unwrap_or(0.0);
        self.last_frame_t = Some(t);
        let a = alpha.clamp(0.0, 1.0);
        let mut anim = self.anim;
        anim.pos = self.prev_anim.pos.lerp(self.anim.pos, a);
        anim.yaw = self.prev_anim.yaw + wrap_pi(self.anim.yaw - self.prev_anim.yaw) * a;
        // cars are drawn where they are now, and so is who sits in one: a tick is 20 cm at speed
        if self.driving.is_some() {
            (anim.pos, anim.yaw) = (self.anim.pos, self.anim.yaw);
        }
        let feet = anim.pos;
        let (fwd_flat, right) = yaw_axes(self.cam_yaw);
        let (sp, cp) = self.cam_pitch.sin_cos();
        let look = fwd_flat * cp + Vec3::Y * sp;
        let scene = self.scene.clone();
        let lay = &scene.layout;
        let world = IslandWorld::new(lay).with_cars(self.train.as_ref().and_then(|t| t.cars()));
        let speed = anim.speed;

        // body first: the 1P camera sits at the posed head
        let mut draws = Vec::new();
        // feet stand on what is drawn (road ribbons over the gameplay floor)
        let feet_ground = super::hero::ground::FootGround { world: &world, roads: super::hero::ground::island_roads(lay) };
        self.hero.limb_ik = if self.driving.is_none() && self.skate.is_none() && !self.phys.is_down() { self.traverse.limbs(&self.avatar, dt) } else { None };
        {
            let e = self.alive.weather.env();
            let a = &self.avatar;
            let depth = world.water_at(a.pos + Vec3::Y * 0.3, t).map_or(0.0, |w| w.height - a.pos.y);
            let air = super::weather::wind_at(e.wind, a.pos, t, super::weather::canopy(lay, a.pos));
            self.hero.around = super::skin::outdoors(e.rain, e.night, air.length(), (depth / 1.6).clamp(0.0, 1.0));
        }
        self.hero.rider = self.skate.as_ref().filter(|_| self.driving.is_none()).and_then(|s| s.rider(a));
        self.hero.bike = self.driving.and_then(|i| {
            let car = &self.garage.cars[i];
            let perch = car.saddle()?.perch(car.footholds(&world)?, 0.022);
            Some((perch, Mat4::from_rotation_translation(car.rot, car.pos)))
        });
        let in_train = self.in_train();
        let at_it = matches!((&self.at_thing, &self.own_hands, &self.alive.crowd), (Some(AtThing { at_it: Some(_), .. }), Some(_), Some(_)));
        if let Some(p) = &mut self.hero.person {
            p.busy = at_it || self.playing && self.baller.is_some() || self.alive.games.playing();
            // Their body can be a picture late where nobody looks out of it and no saddle or wheel goes on without it.
            (p.aside, p.steady) = (self.pose_aside && !p.busy && self.driving.is_none() && self.view_mode == ViewMode::Third && !in_train, true);
        }
        // Everybody takes their pose at the same time as the player. How near they are is judged from
        // the last frame's eye; this one's hangs on the player's pose.
        let from = self.posed_from;
        let (combat, alive, hero, phys, garage) = (&mut self.combat, &mut self.alive, &mut self.hero, &mut self.phys, &self.garage);
        let (body, mut raiders) = crate::workers::both(|| if phys.active() && self.driving.is_none() { hero.pose_with(&anim, &feet_ground, t, Some(phys)) } else { hero.pose(&anim, &feet_ground, t) }, || {
            crate::workers::both(|| combat.draw_people(from, &world, t), || alive.pose_people(from, &world, garage, t)).0
        });
        let body = match (&self.at_thing, &mut self.own_hands, &self.alive.crowd) {
            (Some(AtThing { spot, at_it: Some((since, _)), .. }), Some(hands), Some(crowd)) => {
                let model = self.hero.model();
                self.hero.person.as_mut().map(|p| p.uses(hands, &crowd.stands, spot, *since, model, t)).unwrap_or(body)
            }
            _ if self.playing => {
                let model = self.hero.model();
                match (&mut self.hero.person, &mut self.baller) {
                    (Some(p), Some(b)) => p.plays(b, model, t),
                    _ => body,
                }
            }
            _ if self.alive.games.playing() => {
                let model = self.hero.model();
                self.hero.person.as_mut().and_then(|p| p.joins(&mut self.alive.games, model, t)).unwrap_or(body)
            }
            _ => body,
        };
        // a carriage is too narrow for a camera behind one's back
        let seen = if self.view_mode == ViewMode::Third && self.in_train() { ViewMode::First } else { self.view_mode };
        let first = seen == ViewMode::First && self.driving.is_none();
        // combat's flashes, cases and imported guns go where the hero holds the weapon
        let place = self.hero.weapon_place(self.anim.mode).filter(|_| self.driving.is_none());
        let (hp, hq) = self.hero.joint_world(super::hero::rig::R_HAND);
        self.combat.set_hand(place.unwrap_or_else(|| Mat4::from_rotation_translation(hq, hp)), place.is_some());
        // imported models (Andreas, townsfolk) go to the textured pass
        let mut textured = Vec::new();
        let shift = self.combat.into_view(first && self.hero.person.is_some(), place, self.hero.head_pos() + look * BEFORE_THE_HEAD, look);
        if let Some(shift) = shift {
            // the player's own arms hold the gun before the eyes
            draws.extend(self.hero.arms_only(body).into_iter().map(|d| DynDraw { model: shift * d.model, ..d }));
        } else if !first && self.still.is_none() {
            // at the wheel the eyes are inside the head, which is thrown about in a crash
            if seen == ViewMode::First {
                draws.extend(self.hero.headless(body));
            } else {
                draws.extend(body);
            }
            let wet = self.hero_wet;
            textured.extend(self.hero.textured().into_iter().map(|mut d| {
                d.wet = wet;
                d
            }));
        }

        let (mut eye, mut target, fov_goal) = if let Some((e, tg, fov)) = self.rpg.camera_override() {
            self.chase = None;
            (e, tg, fov.to_degrees())
        } else {
            match (seen, self.driving) {
                (ViewMode::Free, _) => {
                    let e = self.prev_free_pos.lerp(self.free_pos, a);
                    (e, e + look, 70.0)
                }
                (ViewMode::First, Some(i)) => {
                    let car = &self.garage.cars[i];
                    if car.ride().is_some() {
                        let e = self.hero.head_pos() + car.rot * Vec3::Z * 0.12;
                        (e, e + car.rot * Vec3::Z * 10.0 + Vec3::Y * sp * 5.0, 72.0)
                    } else {
                        // the head flies on and nods, until the belt has it
                        let thrown = car.lurch();
                        let ahead = thrown.dot(car.rot * Vec3::Z);
                        let e = car.seat_eye() + thrown * 0.8 - car.rot * Vec3::Y * (0.35 * ahead.abs());
                        (e, e + car.rot * Vec3::new(0.0, -7.0 * ahead, 10.0) + Vec3::Y * sp * 5.0, 72.0)
                    }
                }
                (_, Some(i)) => {
                    let c = self.garage.chase_camera(i);
                    let k = if dt == 0.0 { 1.0 } else { 1.0 - (-10.0 * dt).exp() };
                    let (e, tg) = match self.chase {
                        Some((e0, t0)) => {
                            // it goes along with the car, or at speed it falls metres behind
                            let along = self.garage.cars[i].vel * (dt * 0.7);
                            ((e0 + along).lerp(c.eye, k), (t0 + along).lerp(c.target, k))
                        }
                        None => (c.eye, c.target),
                    };
                    self.chase = Some((e, tg));
                    self.shake = self.shake.max(c.trauma * 0.5);
                    // whoever films from behind is thrown forward as well (not smoothed away)
                    let thrown = self.garage.cars[i].lurch();
                    (e + thrown * 4.0, tg + thrown * 1.5, c.fov_deg)
                }
                (ViewMode::First, None) => {
                    let own = self.at_thing.as_ref().filter(|u| u.at_it.is_some()).and(self.own_hands.as_ref()).and_then(|h| h.eyes());
                    let own = own.or_else(|| self.baller.as_ref().filter(|_| self.playing).and_then(|b| b.eyes())).or_else(|| self.alive.games.eyes());
                    let e = own.unwrap_or_else(|| self.hero.head_pos()) + look * BEFORE_THE_HEAD;
                    // a carriage is narrow: a wider lens, bent so that its sides are not stretched
                    (e, e + look, if self.in_train() { ROOM_FOV } else { 74.0 })
                }
                (ViewMode::Third, None) => {
                    self.chase = None;
                    let side = if self.shoulder_aim { 0.62 } else { 0.38 };
                    let goal = feet + Vec3::Y * 1.55 + right * side;
                    let pv = match self.pivot {
                        Some(p) => {
                            let k = 1.0 - (-14.0 * dt).exp();
                            let ky = 1.0 - (-7.0 * dt).exp();
                            Vec3::new(p.x + (goal.x - p.x) * k.max(0.5), p.y + (goal.y - p.y) * ky, p.z + (goal.z - p.z) * k.max(0.5))
                        }
                        None => goal,
                    };
                    self.pivot = Some(pv);
                    self.arm.desired_length = match self.anim.mode {
                        AvatarMode::Wingsuit | AvatarMode::Parachute => 7.5,
                        AvatarMode::Surf | AvatarMode::Paddle => 5.5,
                        AvatarMode::Skate | AvatarMode::Grind => 4.4,
                        _ if self.shoulder_aim => 2.2,
                        _ => 4.2,
                    };
                    // knocked palms and lamps, loose props and parked cars move:
                    // the boom keeps clear of them as of the static world
                    let obstacles = self.camera_obstacles(pv, self.arm.desired_length + 2.0);
                    let hulls = self.outlines.near(self.garage.cars.iter(), pv, self.arm.desired_length + 1.0);
                    let cave = world.in_cave(pv).then(|| crate::cave::IslandCave::around(lay, pv)).flatten();
                    let e = self.arm.resolve(pv, -look, dt, |o, d, m| {
                        let t = match cave {
                            Some(c) => c.ray(lay, o, d, m, 0.22),
                            None => terrain_ray(&world, o, d, m),
                        };
                        let u = capsules_ray(&obstacles, o, d, t.unwrap_or(m));
                        let t = u.or(t);
                        super::parked::ray(&hulls, o, d, t.unwrap_or(m)).or(t)
                    });
                    let fov = match self.anim.mode {
                        AvatarMode::Wingsuit => 80.0 + speed.min(60.0) * 0.15,
                        AvatarMode::Sprint => 76.0,
                        _ => 68.0 + speed.min(10.0) * 0.3,
                    };
                    (e, pv + look * 2.0, fov)
                }
            }
        };
        let fov_goal = fov_goal * self.fov_scale;
        self.fov += (fov_goal - self.fov) * (1.0 - (-8.0 * dt).exp());
        if dt == 0.0 {
            self.fov = fov_goal;
        }
        if self.shake > 0.01 {
            let s = self.shake * self.shake * 0.12;
            let j = Vec3::new((t * 37.0).sin(), (t * 41.0 + 1.3).sin(), (t * 29.0 + 2.1).sin()) * s;
            eye += j;
            target += j * 0.5;
        }
        self.seen = (eye, look);
        let ground = lay.ground(eye.x, eye.z);
        if self.view_mode != ViewMode::Free && eye.y < ground + 0.2 && self.rpg.camera_override().is_none() && self.driving.is_none() && !world.in_cave(eye) {
            eye.y = ground + 0.2;
        }
        let mouse_turns = self.rpg.camera_override().is_none() && self.driving.is_none() && !(self.skate.is_some() && self.prev_input.aim);
        self.late_view = mouse_turns.then(|| crate::late_look::LateView {
            pivot: if self.view_mode == ViewMode::Third { self.pivot.unwrap_or(eye) } else { eye },
            yaw: self.cam_yaw,
            pitch: self.cam_pitch,
            pitch_min: PITCH_MIN,
            pitch_max: PITCH_MAX,
        });
        let shadow_radius = (140.0 + (eye.y - ground.max(0.0)).max(0.0) * 1.5).min(760.0);
        let focus = if self.view_mode == ViewMode::Free { eye + look * 30.0 } else { feet };
        let goal = if self.view_mode == ViewMode::Free || self.driving.is_some() { 1.0 } else { self.train.as_ref().map_or(1.0, |t| t.dusk()) };
        self.dusk += (goal - self.dusk) * if dt == 0.0 { 1.0 } else { 1.0 - (-2.5 * dt).exp() };
        let at_wheel = self.driving.is_some() && seen == ViewMode::First;
        // for films: `FP_WATCH=1,4,2,-3` stays that far (m) from whoever drives car 1, in and out of it
        let watch = std::env::var("FP_WATCH").ok().and_then(|w| {
            let n: Vec<f32> = w.split(',').filter_map(|x| x.parse().ok()).collect();
            let at = self.alive.bailout.whereabouts(n[0] as usize).or_else(|| self.garage.cars.get(n[0] as usize).map(|c| c.pos))?;
            Some((at, Vec3::new(*n.get(1)?, *n.get(2)?, *n.get(3)?)))
        });
        let (eye, target) = watch.map_or((eye, target), |(at, off)| ((at + off).with_y((at.y + off.y).max(world.height(at.x + off.x, at.z + off.z) + 0.4)), at));
        // FP_WATCH_LIFE=who,metres,degrees[;…]: the same for passers-by; who is a number, or what
        // somebody uses, as "cafe table", "bench" or "chat". 0 degrees is from their front. A fourth
        // number is how high to look, level: 1.55 for a face.
        let watched = self.watched.iter().find_map(|(who, far, a, high)| Some((self.whereabouts(who)?, *far, a.to_radians(), high)));
        let (eye, target) = match watched {
            Some(((at, yaw), far, a, high)) => (at + Vec3::new((yaw + a).sin() * far, high.unwrap_or(1.25 + 0.12 * far), (yaw + a).cos() * far), at + Vec3::Y * high.unwrap_or(0.95)),
            None => (eye, target),
        };
        let (eye, target) = match self.stands_still(dt, t) {
            Some(shot) => {
                self.fov = LENS;
                shot
            }
            None => (eye, target),
        };
        // the camera was somewhere else (at the start, or after a jump across the island)
        if eye.distance(from) > 8.0 {
            raiders = self.combat.draw_people(eye, &world, t);
            self.alive.pose_people(eye, &world, &self.garage, t);
        }
        self.posed_from = eye;
        // FP_WATCH_FOE=n: a picture of hostile n from its front left, for a look at it in play
        static WATCH: std::sync::LazyLock<Option<usize>> = std::sync::LazyLock::new(|| std::env::var("FP_WATCH_FOE").ok()?.parse().ok());
        let (eye, target) = match WATCH.and_then(|n| self.combat.enemies.get(n)) {
            Some(e) => (e.pos + e.forward() * 1.5 + Vec3::new(e.forward().z, 0.0, -e.forward().x) * 0.8 - Vec3::Y * 0.15, e.pos),
            None => (eye, target),
        };
        // FP_WATCH_BIRD=n,metres[;n,metres…]: the same for birds, each for half a second in turn
        static BIRD: std::sync::LazyLock<Vec<(usize, f32)>> = std::sync::LazyLock::new(|| {
            let v = std::env::var("FP_WATCH_BIRD").unwrap_or_default();
            v.split(';').filter_map(|b| b.split_once(',')).filter_map(|(n, far)| Some((n.parse().ok()?, far.parse().ok()?))).collect()
        });
        let (eye, target) = match BIRD.get((t * 2.0) as usize % BIRD.len().max(1)).and_then(|(n, far)| Some((self.alive.birds.whereabouts(*n)?, *far))) {
            Some(((at, ahead), far)) => (at + (ahead * 0.6 + Vec3::new(ahead.z, 0.25, -ahead.x)).normalize() * far, at),
            None => (eye, target),
        };
        let finds = &crate::play::rpg::pickups::WATCHED;
        let (eye, target) = match finds.get((t * 2.0) as usize % finds.len().max(1)).and_then(|(n, far)| Some((self.rpg.pickup_at(*n)?, *far))) {
            Some((at, far)) => (at + Vec3::new(0.55, 0.6, 0.75).normalize() * far, at + Vec3::Y * far * 0.12),
            None => (eye, target),
        };
        // FP_WATCH_PROP=class,metres[;…]: the first street prop of that class (smash.rs), 8 = the skate spot, from 100 on the animals (beasts.rs)
        static PROP: std::sync::LazyLock<Vec<(usize, f32)>> = std::sync::LazyLock::new(|| {
            let v = std::env::var("FP_WATCH_PROP").unwrap_or_default();
            v.split(';').filter_map(|b| b.split_once(',')).filter_map(|(n, far)| Some((n.parse().ok()?, far.parse().ok()?))).collect()
        });
        let (eye, target) = match PROP.get((t * 2.0) as usize % PROP.len().max(1)).and_then(|(n, far)| Some((if *n >= 100 { let (p, y, h) = self.alive.beasts.whereabouts(*n - 100)?; (p, y + 0.5, h) } else if *n == 8 { let s = skate_spot(lay); (s.center, s.run.x.atan2(s.run.y), 0.4) } else { self.react.smash.whereabouts(*n, feet)? }, *far))) {
            Some(((at, yaw, high), far)) => (at + Quat::from_rotation_y(yaw) * Vec3::new(0.5, 0.30, 0.8).normalize() * far + Vec3::Y * high * 0.5, at + Vec3::Y * high * 0.5),
            None => (eye, target),
        };
        let view = View { name: if at_wheel { crate::render::AT_THE_WHEEL } else if first && !self.combat.holstered { crate::render::IN_HAND } else { "play" }.into(), eye, target, fov_deg: self.fov, time: t, shadow_center: Vec3::new(focus.x, focus.y.max(0.0), focus.z), shadow_radius, exposure: 0.78 * self.dusk };

        // the plaza skate spot (our own geometry, drawn when near)
        {
            let spot = skate_spot(lay);
            if spot.center.distance(eye) < 180.0 {
                draws.push(DynDraw { skin: None, mesh: spot.mesh.clone(), model: spot.stands });
            }
        }
        self.react.draws(eye, &mut draws);
        let (car_draws, car_tex) = self.garage.draws_all(Some((eye, self.fov)));
        draws.extend(car_draws);
        textured.extend(car_tex);
        if let Some(tr) = &self.train {
            let w = super::weather::wind_at(self.alive.weather.wind(), eye, t, super::weather::canopy(lay, eye));
            tr.draws(eye, a, Vec3::new(w.x, 0.0, w.y) * 0.5, self.stats.is_none(), &mut textured);
        }
        self.rpg.set_camera(eye);
        draws.extend(self.rpg.draws(t));
        textured.extend(self.rpg.textured());
        draws.extend(raiders);
        draws.extend(self.combat.draws(t));
        textured.extend(self.combat.take_textured());
        // rain wets everything out in the open (people, cars) at least as
        // much as the ground looks wet
        let rain_wet = self.alive.weather.env().wet;
        for d in &mut textured {
            d.wet = d.wet.max(rain_wet);
        }
        self.causal.set_camera(eye);
        let base = self.alive.weather.wind();
        self.causal.step(dt.max(1.0 / 120.0), t, Vec3::new(base.x, 0.0, base.y));
        let (mut screen, hud, numbers) = self.hud(t);
        if !self.in_dialogue && self.driving.is_none() && let Some(them) = self.alive.crowd.as_ref().and_then(|c| c.read(eye, target - eye)) {
            screen.somebody(&them.0, &them.1, &them.2);
            self.beheld = Some(them);
        } else {
            self.beheld = None;
        }
        let mut frame = PlayFrame { view, draws, hud, rects: Vec::new(), marks: screen.marks, numbers, textured, trample: crate::grassfield::trample_spheres(self.driving.is_none().then_some(feet), self.garage.cars.iter().flat_map(|c| c.wheels.iter().filter(|w| w.contact).map(|w| w.contact_point))), env: Default::default(), ground_stamps: Vec::new(), veins: self.hero.veins(), wrinkles: self.hero.wrinkles().into_iter().collect() };
        super::weather_fx::Alive::frame(self, &mut frame, dt, t);
        if self.in_train() && self.view_mode == ViewMode::First {
            frame.env.bend = 0.35 * ((self.fov - 74.0) / (ROOM_FOV - 74.0)).clamp(0.0, 1.0);
        }
        // muzzle flashes light the scene for a frame or two
        for (slot, l) in frame.env.point_lights.iter_mut().zip(self.combat.fx.lights()) {
            *slot = l;
        }
        frame
    }

    fn overlays(&mut self) -> Vec<&mut dyn OverlayPass> {
        vec![&mut self.causal, &mut self.alive.rain]
    }

    fn frame_stats(&mut self, fps: f32, frame_ms: f32, render_scale: f32) {
        self.stats = Some((fps, frame_ms, render_scale));
        self.alive.live = true;
    }

    fn goes_on_to(&mut self, hour: f32) {
        self.alive.weather.hour = hour.rem_euclid(24.0);
    }

    fn tells(&self) -> Option<String> {
        let (who, what, ails) = self.beheld.as_ref()?;
        Some([&[format!("{:05.2} h", self.alive.weather.hour), who.clone(), what.clone()][..], ails].concat().join(" | "))
    }

    fn watches(&mut self, whom: &str) {
        let (still, whom) = whom.strip_prefix("still;").map_or((false, whom), |w| (true, w));
        self.watched = watch(whom);
        self.still = still.then_some(None);
    }
}

/// The lens of a camera that stands still, degrees from top to bottom.
const LENS: f32 = 42.0;

impl IslandGame {
    /// Eye and target of a camera on its own feet that turns after one person of the crowd. It
    /// takes the first who can be seen without a break for four and a half seconds; whoever walks
    /// comes towards it.
    fn stands_still(&mut self, dt: f32, t: f32) -> Option<(Vec3, Vec3)> {
        let shot = self.still?;
        let scene = self.scene.clone();
        let world = IslandWorld::new(&scene.layout);
        let crowd = self.alive.crowd.as_ref()?;
        if let Some((eye, i, looks)) = shot {
            let (at, _) = crowd.whereabouts(&i.to_string()).unwrap_or((looks, 0.0));
            let looks = looks.lerp(at, 1.0 - (-5.0 * dt).exp());
            self.still = Some(Some((eye, i, looks)));
            return Some((eye, looks + Vec3::Y * 1.05));
        }
        let mut places = self.watched.iter().flat_map(|(who, far, a, high)| crowd.answers(who).map(move |i| (i, *far, a.to_radians(), high.unwrap_or(1.5))));
        let found = places.find_map(|(i, far, a, high)| {
            let (at, yaw) = crowd.whereabouts(&i.to_string())?;
            let way = Vec3::new(yaw.sin(), 0.0, yaw.cos()) * crowd.pace(i) * 4.5;
            [0.0f32, 0.35, -0.35, 0.7, -0.7, 1.2, -1.2, 1.8, -1.8].iter().flat_map(|more| [a + more, -a - more]).find_map(|a| {
                let foot = at + way + Vec3::new((yaw + a).sin(), 0.0, (yaw + a).cos()) * far;
                let eye = foot.with_y(world.height(foot.x, foot.z) + high);
                // the head and the hips, all the way
                let seen = |k: usize| {
                    let p = at + way * (k as f32 / 4.0);
                    [0.95, 1.5].iter().all(|h| {
                        let to = p + Vec3::Y * *h;
                        crate::play::combat::raycast::line_of_sight(&world, eye, to + (eye - to).normalize() * 0.55, t)
                    })
                };
                (!world.blocked_span(eye - Vec3::Y * 0.6, 0.7, 1.2) && (0..5).all(seen)).then_some((eye, i, at))
            })
        });
        self.still = Some(found);
        found.map(|(eye, _, at)| (eye, at + Vec3::Y * 1.05))
    }
}

/// Who, metres, degrees and how high to look: see `FP_WATCH_LIFE`.
type Watch = (String, f32, f32, Option<f32>);

fn watch(all: &str) -> Vec<Watch> {
    let one = |b: &str| {
        let [w, far, a, high @ ..] = &b.split(',').collect::<Vec<_>>()[..] else { return None };
        Some((w.to_string(), far.parse().ok()?, a.parse().ok()?, high.first().and_then(|h| h.parse().ok())))
    };
    all.split(';').filter_map(one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    fn scene() -> Arc<Scene> {
        static S: OnceLock<Arc<Scene>> = OnceLock::new();
        // These tests walk the authored plaza kerbs and join the sports
        // pitches of Fernbank. The TerrainForge trail map has different sites.
        S.get_or_init(|| Arc::new(Scene::build_level("fernbank-island"))).clone()
    }

    fn run(g: &mut IslandGame, secs: f32, input: PlayInput, t: &mut f32) {
        for _ in 0..(secs * 120.0).round() as u32 {
            *t += DT;
            g.step_120hz(&input, *t);
        }
    }

    #[test]
    fn skate_spawn_rides_and_k_toggles_the_board() {
        let s = scene();
        let mut g = IslandGame::new(s.clone(), "skate");
        assert_eq!(g.avatar_mode(), AvatarMode::Skate);
        let start = g.avatar.pos;
        let mut t = 0.0;
        run(&mut g, 1.5, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
        let sk = g.skate.as_ref().expect("board out");
        assert!(sk.speed() > 4.0, "pushing: {}", sk.speed());
        assert!((g.avatar.pos - start).length() > 5.0);
        let f = g.frame(0.0, t);
        assert!(f.draws.len() >= 2, "board + spot drawn");
        // K: pick the board up, walk; K again: back on it
        run(&mut g, 2.0, PlayInput::default(), &mut t);
        run(&mut g, 0.1, PlayInput { skate: true, ..Default::default() }, &mut t);
        run(&mut g, 0.5, PlayInput::default(), &mut t);
        assert!(g.skate.is_none());
        assert!(matches!(g.avatar_mode(), AvatarMode::Walk | AvatarMode::Air), "{:?}", g.avatar_mode());
        run(&mut g, 0.1, PlayInput { skate: true, ..Default::default() }, &mut t);
        assert!(g.skate.is_some(), "board dropped again");
        assert_eq!(g.avatar_mode(), AvatarMode::Skate);
    }

    /// Dev aid: trace the skate capture script (`cargo test trace_skate_script -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn trace_skate_script() {
        let s = scene();
        let mut g = IslandGame::new(s.clone(), "skate");
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("play-scripts/skate.json");
        let script = super::super::app::PlayScript::load(&path).expect("script");
        let mut player = super::super::app::ScriptPlayer::new(&script);
        for n in 1..=script.ticks() {
            let (inp, shots) = player.tick(n);
            g.step_120hz(&inp, n as f32 / 120.0);
            let sk = g.skate.as_ref().expect("board");
            if n % 6 == 0 || !shots.is_empty() {
                println!(
                    "t {:.2} {:?} {:?} v {:.1} board {:.2} feet {:.2} {:?} {:?}",
                    n as f32 / 120.0,
                    sk.rig.state,
                    sk.rig.active_trick,
                    sk.speed(),
                    sk.rig.board.position.y,
                    sk.feet(),
                    shots,
                    sk.hud_line().map(|h| h.0)
                );
            }
        }
    }

    /// Dev aid: running over the edges of the harbour quay, looking ahead and
    /// looking aside (`cargo test trace_stumbles -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn trace_stumbles() {
        let s = scene();
        let edges = [([252.9, 173.3], [-0.10, -0.99]), ([259.5, 199.9], [0.37, 0.93]), ([266.0, 194.3], [0.85, 0.53]), ([252.2, 246.6], [-0.03, 1.0])];
        let one = |([x, z], [dx, dz]): ([f32; 2], [f32; 2])| {
            for back in [3.0f32, 3.4, 3.8] {
                for aside in [0.0f32, 1.5] {
                    let mut g = IslandGame::new(s.clone(), "harbor");
                    g.use_learned_motion();
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let world = IslandWorld::new(&s.layout);
                    let p = Vec3::new(x - dx * back, 0.0, z - dz * back);
                    g.avatar.pos = p.with_y(world.height(p.x, p.z));
                    g.cam_yaw = dx.atan2(-dz) + aside;
                    let feet = super::super::hero::ground::FootGround { world: &world, roads: super::super::hero::ground::island_roads(&s.layout) };
                    let mut t = 0.0;
                    let mut told = Vec::new();
                    for _ in 0..60 * 3 {
                        run(&mut g, 2.0 * DT, PlayInput { mv: Vec2::new(-aside.sin(), aside.cos()), ..Default::default() }, &mut t);
                        g.hero.pose(&g.anim, &feet, t);
                        if let Some(s) = g.hero.startle() {
                            told.push(format!("{t:.2} s {:?} {:.2}", s.kind, s.strength));
                        }
                    }
                    println!("edge {x} back {back} aside {aside} learned {} to {:.1}: {told:?}", g.hero.moves_learned(), g.avatar.pos);
                }
            }
        };
        std::thread::scope(|s| {
            for e in edges {
                let one = &one;
                s.spawn(move || one(e));
            }
        });
    }

    /// Running up the kerbs of the town with the eyes elsewhere until it ends
    /// on the ground: they stay there, stand up, run on.
    #[test]
    fn a_careless_player_falls_and_runs_on() {
        let s = scene();
        let world = IslandWorld::new(&s.layout);
        let feet = super::super::hero::ground::FootGround { world: &world, roads: super::super::hero::ground::island_roads(&s.layout) };
        let aside = 1.5f32;
        let ahead = PlayInput { mv: Vec2::new(-aside.sin(), aside.cos()), ..Default::default() };
        let mut g = IslandGame::new(s.clone(), "plaza");
        g.use_learned_motion();
        std::thread::sleep(std::time::Duration::from_millis(500));
        let mut t = 0.0;
        // Kerbs, edges of the road, low rocks: a step up from fairly level
        // ground onto fairly level ground.
        let high = |p: Vec3| feet.ground_below(p.with_y(world.height(p.x, p.z) + 1.0));
        let middle = g.avatar.pos;
        let mut kerbs = Vec::new();
        for i in 0..240 * 240 {
            let p = middle + Vec3::new((i % 240) as f32 - 120.0, 0.0, (i / 240) as f32 - 120.0);
            for d in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
                // The step somewhere in this metre.
                let (low, up) = (high(p), high(p + d));
                if !(0.09..0.25).contains(&(up - low)) {
                    continue;
                }
                let at = (0..20).map(|k| p + d * 0.05 * k as f32).find(|q| high(*q + d * 0.05) - high(*q) > 0.07);
                let level = |from: f32, to: f32, h: f32| (0..8).all(|k| (high(p + d * (from + (to - from) * k as f32 / 7.0)) - h).abs() < 0.15);
                if let Some(at) = at.filter(|_| level(-4.0, 0.0, low) && level(0.1, 1.2, up)) {
                    kerbs.push((at, d));
                }
            }
        }
        println!("{} kerbs around {middle}", kerbs.len());
        assert!(!kerbs.is_empty());
        for n in 0..400 {
            let (at, d) = kerbs[n * 37 % kerbs.len()];
            let (dx, dz) = (d.x, d.z);
            let p = at - d * (3.0 + 0.1 * (n % 10) as f32 + 0.013 * (n / 10) as f32);
            g.avatar.pos = p.with_y(world.height(p.x, p.z));
            g.avatar.vel = Vec3::ZERO;
            g.cam_yaw = dx.atan2(-dz) + aside;
            let step = |g: &mut IslandGame, t: &mut f32| {
                run(g, 2.0 * DT, ahead, t);
                g.hero.pose(&g.anim, &feet, *t);
            };
            for _ in 0..90 {
                step(&mut g, &mut t);
                if g.hero.lies().is_some() {
                    break;
                }
            }
            if g.hero.lies().is_none() {
                continue;
            }
            let (since, from) = (t, g.avatar.pos);
            while g.hero.lies().is_some() {
                let was = g.avatar.pos;
                step(&mut g, &mut t);
                assert!(g.avatar.pos.distance(was) < 0.1, "thrown about: {was} to {}", g.avatar.pos);
                assert!(t - since < 8.0, "still down after {} s", t - since);
            }
            assert!(t - since > 2.0, "up after {} s", t - since);
            let up = g.avatar.pos;
            assert!(up.distance(from) < 3.0, "fell at {from}, stands at {up}");
            for _ in 0..60 {
                step(&mut g, &mut t);
            }
            assert!(g.avatar.pos.distance(up) > 1.0, "does not run on");
            println!("edge {n}: down for {:.1} s, {:.1} m on", t - since - 1.0, up.distance(from));
            return;
        }
        panic!("four hundred edges and never fell");
    }

    #[test]
    fn yaw_axes_are_right_handed() {
        let (f, r) = yaw_axes(0.0);
        assert!((f - Vec3::NEG_Z).length() < 1e-6 && (r - Vec3::X).length() < 1e-6);
        let (f, _) = yaw_axes(std::f32::consts::FRAC_PI_2);
        assert!((f - Vec3::X).length() < 1e-6);
    }

    #[test]
    fn camera_boom_stops_short_of_a_felled_palm() {
        // a trunk lying across the boom 2.5 m behind the pivot
        let caps = [(Vec3::new(-4.0, 0.3, 2.5), Vec3::new(4.0, 0.6, 2.5), 0.2)];
        let t = capsules_ray(&caps, Vec3::new(0.0, 0.5, 0.0), Vec3::Z, 4.2).expect("hits the trunk");
        assert!((t - 2.0).abs() < 0.12, "{t}");
        // passing above it is free
        assert!(capsules_ray(&caps, Vec3::new(0.0, 2.0, 0.0), Vec3::Z, 4.2).is_none());
        // the arm pulls in to it, then recovers once it is gone
        let mut a = SpringArm::default();
        let e = a.resolve(Vec3::new(0.0, 0.5, 0.0), Vec3::Z, 1.0 / 60.0, |o, d, m| capsules_ray(&caps, o, d, m));
        assert!(e.z < 2.0, "{e:?}");
        for _ in 0..120 {
            a.resolve(Vec3::new(0.0, 0.5, 0.0), Vec3::Z, 1.0 / 60.0, |_, _, _| None);
        }
        assert!(a.current_length > 4.0);
    }

    #[test]
    fn spring_arm_pulls_in_then_recovers() {
        let mut a = SpringArm::default();
        let p = a.resolve(Vec3::ZERO, Vec3::Z, DT, |_, _, _| Some(1.5));
        assert!((p.z - 1.2).abs() < 1e-4);
        for _ in 0..240 {
            a.resolve(Vec3::ZERO, Vec3::Z, DT, |_, _, _| None);
        }
        assert!((a.current_length - a.desired_length).abs() < 0.05);
    }

    #[test]
    fn capsule_body_is_closed_and_upright() {
        let m = capsule_body();
        let (lo, hi) = m.bounds();
        assert!(lo.y >= 0.0 && hi.y > 1.7 && hi.y < 1.9);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
    }

    #[test]
    fn spawns_are_on_dry_land() {
        let s = scene();
        let trail = crate::launch::level_layout("trail-island");
        let here = SPAWNS.map(|n| (&s.layout, n));
        for (lay, name) in here.into_iter().chain(SPAWNS.into_iter().chain(TRAIL_SPAWNS).map(|n| (&trail, n))) {
            let (p, yaw) = spawn_point(lay, name).expect(name);
            assert!(p.y > 0.0, "{name} spawn under the sea ({p})");
            assert!(yaw.is_finite());
            assert!((p.y - lay.h(p.x, p.z)).abs() < 1e-3);
        }
    }

    #[test]
    fn starts_under_the_sea_are_dry_and_on_the_glass() {
        let s = scene();
        let world = IslandWorld::new(&s.layout);
        for name in SEA_SPAWNS {
            let mut g = IslandGame::new(s.clone(), name);
            let from = g.avatar.pos;
            let near = s.layout.tunnel.domes.iter().map(|d| (*d - from).with_y(0.0).length()).fold(f32::MAX, f32::min);
            assert_eq!(name == "dome", near < s.layout.tunnel.dome_radius, "{name}: {near} m from a dome");
            assert!(!world.blocked(from, 0.33), "{name} starts in something");
            let mut t = 0.0;
            run(&mut g, 2.0, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
            let to = g.avatar.pos;
            assert!((to.y - from.y).abs() < 0.15, "{name}: from {from} to {to}");
            assert!((to - from).length() > 1.5, "{name}: does not walk ({from} to {to})");
            assert!(world.water_at(to + Vec3::Y * 0.9, t).is_none(), "{name} is wet");
        }
    }

    #[test]
    fn walks_sprints_jumps_deterministically() {
        let s = scene();
        let play = || {
            let mut g = IslandGame::new(s.clone(), "plaza");
            let start = g.avatar.pos;
            let mut t = 0.0;
            run(&mut g, 1.5, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
            let walked = (g.avatar.pos - start) * Vec3::new(1.0, 0.0, 1.0);
            run(&mut g, 1.0, PlayInput { mv: Vec2::new(0.0, 1.0), sprint: true, ..Default::default() }, &mut t);
            let sprint_v = Vec2::new(g.avatar.vel.x, g.avatar.vel.z).length();
            run(&mut g, 1.0 / 120.0, PlayInput { mv: Vec2::new(0.0, 1.0), jump: true, ..Default::default() }, &mut t);
            let mut peak: f32 = 0.0;
            let ground = g.avatar.pos.y;
            let mut airborne = false;
            for _ in 0..120 {
                t += DT;
                g.step_120hz(&PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, t);
                peak = peak.max(g.avatar.pos.y - ground);
                airborne |= g.avatar_mode() == AvatarMode::Air;
            }
            (walked.length(), sprint_v, peak, airborne, g.avatar.pos, g.avatar.yaw)
        };
        let a = play();
        assert!(a.0 > 3.0, "walked only {} m in 1.5 s", a.0);
        assert!(a.1 > 6.0, "sprint speed {}", a.1);
        assert!(a.3 && a.2 > 0.5, "jump peak {}", a.2);
        let b = play();
        assert_eq!(a.4, b.4, "simulation is not deterministic");
        assert_eq!(a.5, b.5);
    }

    /// E beside the bar: they walk to the stool, sit until they move, and
    /// stand free again.
    #[test]
    fn the_player_sits_at_the_bar() {
        let mut g = IslandGame::new(scene(), "bar");
        let mut t = 0.0;
        let body = super::super::people::GamePerson::named(super::super::people::PLAYER, 300).unwrap();
        g.hero.person = super::super::hero::person::PersonBody::new(body).map(|p| p.0);
        assert!(g.hero.person.is_some());
        let from = g.avatar.pos;
        run(&mut g, 0.1, PlayInput { interact: true, ..Default::default() }, &mut t);
        assert!(!g.in_dialogue, "talks to the barman instead");
        assert!(g.at_thing.is_some(), "nothing near {from}");
        run(&mut g, 6.0, PlayInput::default(), &mut t);
        let there = g.at_thing.as_ref().expect("still there");
        assert!(there.at_it.is_some_and(|a| a.0 > 2.0), "sits after {:?}", there.at_it);
        assert!(g.avatar.pos.distance(there.spot.enter) < 0.01);
        assert!(g.combat.holstered, "a gun in the hand that holds the glass");
        let frame = g.frame(0.0, t);
        assert!(frame.draws.iter().any(|d| d.mesh.vertices.len() > 5_000));
        let mut long = 0.0;
        while g.at_thing.is_some() && long < 14.0 {
            run(&mut g, 0.1, PlayInput { mv: Vec2::new(0.0, -1.0), ..Default::default() }, &mut t);
            long += 0.1;
        }
        assert!(long < 13.0, "up after {long} s");
        run(&mut g, 1.0, PlayInput { mv: Vec2::new(0.0, -1.0), ..Default::default() }, &mut t);
        assert!(g.avatar.pos.distance(from) > 0.8, "walks off");
    }

    /// E beside the ball: they pick it up, dribble, shoot, and stop with E.
    #[test]
    fn the_player_plays_basketball() {
        let mut g = IslandGame::new(scene(), "court");
        let mut t = 0.0;
        let body = super::super::people::GamePerson::named(super::super::people::PLAYER, 300).unwrap();
        g.hero.person = super::super::hero::person::PersonBody::new(body).map(|p| p.0);
        run(&mut g, 0.1, PlayInput::default(), &mut t);
        if g.baller.is_none() {
            let rx = g.baller_rx.take().expect("works out how to play");
            g.baller = rx.recv().unwrap();
        }
        run(&mut g, 0.1, PlayInput { interact: true, ..Default::default() }, &mut t);
        assert!(!g.in_dialogue, "talks instead");
        assert!(g.playing, "at {} in {:?}", g.avatar.pos, g.avatar.mode);
        run(&mut g, 3.0, PlayInput::default(), &mut t);
        assert!(g.combat.holstered);
        run(&mut g, 2.0, PlayInput { mv: Vec2::new(1.0, 0.0), ..Default::default() }, &mut t);
        let ball = |g: &IslandGame| g.alive.crowd.as_ref().unwrap().stands.court.as_ref().unwrap().ball;
        assert!(ball(&g).at.distance(g.avatar.pos) < 2.0, "the ball stays behind");
        assert!(!g.frame(0.0, t).draws.is_empty());
        run(&mut g, 0.2, PlayInput { fire: true, ..Default::default() }, &mut t);
        let mut high = 0.0f32;
        for _ in 0..40 {
            run(&mut g, 0.1, PlayInput::default(), &mut t);
            high = high.max(ball(&g).at.y - g.avatar.pos.y);
        }
        assert!(high > 2.8, "a shot goes {high} m up");
        run(&mut g, 0.1, PlayInput { interact: true, ..Default::default() }, &mut t);
        run(&mut g, 2.5, PlayInput::default(), &mut t);
        assert!(!g.playing);
    }

    /// E beside friends who play: the player joins in, gets the ball or the
    /// bag, sends it on, and leaves with E.
    #[test]
    fn the_player_joins_friends() {
        let only = std::env::var("ONLY").unwrap_or_default();
        for spawn in ["soccer", "hacky", "hockey", "roller"].into_iter().filter(|s| s.contains(&only)) {
            let mut g = IslandGame::new(scene(), spawn);
            assert!(g.alive.games.all.iter().any(|g| g.name.starts_with(spawn)), "no place for {spawn}");
            g.alive.games.wait_ready(g.avatar.pos);
            let mut t = 0.0;
            let body = super::super::people::GamePerson::named(super::super::people::PLAYER, 300).unwrap();
            g.hero.person = super::super::hero::person::PersonBody::new(body).map(|p| p.0);
            let began = std::time::Instant::now();
            while g.alive.games.beside(g.avatar.pos).is_none() {
                assert!(began.elapsed().as_secs() < 600, "{spawn}: nobody comes to {}", g.avatar.pos);
                run(&mut g, 0.1, PlayInput::default(), &mut t);
                assert!(g.alive.games.among(g.avatar.pos), "{spawn}: the player is gone, to {}", g.avatar.pos);
            }
            run(&mut g, 0.1, PlayInput { interact: true, ..Default::default() }, &mut t);
            assert!(!g.in_dialogue && g.alive.games.playing(), "{spawn}");
            let start = g.avatar.pos;
            let (mut sent, mut most) = (0, 0.0f32);
            for i in 0..600 {
                // After the ball; every few seconds a kick.
                let ball = g.alive.games.ball().unwrap();
                let to = (ball - g.avatar.pos).with_y(0.0);
                // In a 3v3 ice hockey match AI skaters move at 5.6-7.2 m/s while jogging is 3.6 m/s:
                // sprint (5.4 m/s) and look toward the play instead of staring sideways across mid-ice.
                if spawn == "hockey" && to.length() > 0.2 {
                    g.cam_yaw = to.x.atan2(-to.z);
                }
                let (f, r) = yaw_axes(g.cam_yaw);
                let mv = if spawn != "hacky" && to.length() > 0.9 { Vec2::new(to.dot(r), to.dot(f)).normalize() } else { Vec2::ZERO };
                let was = g.avatar.pos;
                run(&mut g, 0.1, PlayInput { mv, sprint: spawn == "hockey", fire: i % 20 < 5, ..Default::default() }, &mut t);
                sent += usize::from(g.alive.games.guest_kicked());
                most = most.max(was.distance(g.avatar.pos));
                assert!(g.combat.holstered);
                if i % 100 == 0 {
                    assert!(!g.frame(0.0, t).draws.is_empty());
                }
            }
            println!("{spawn}: {sent} looks at a kick, {:.1} m from the start, {most:.2} m in a tenth", start.distance(g.avatar.pos));
            assert!(sent > 0 && most < 0.8, "{spawn}: {sent} {most}");
            run(&mut g, 0.1, PlayInput { interact: true, ..Default::default() }, &mut t);
            run(&mut g, 4.0, PlayInput::default(), &mut t);
            assert!(!g.alive.games.playing(), "{spawn}: never leaves");
            let from = g.avatar.pos;
            // To where there is room: boards and goals are all round.
            let field = g.alive.games.all.iter().find(|g| g.name.starts_with(spawn)).unwrap().field;
            let local = field.local(from);
            let aim = if field.floor != crate::grounds::Floor::Grass && local.z.abs() > field.half.y - 3.0 && local.x.abs() < 2.5 {
                // Behind a goal cage: skate laterally into the open corner lane instead of into the net.
                let side = if local.x >= 0.0 { 1.0 } else { -1.0 };
                field.frame().transform_point3(Vec3::new(side * (field.half.x - 2.5).max(1.0), 0.0, local.z.clamp(-field.half.y + 2.5, field.half.y - 2.5)))
            } else {
                field.at
            };
            let to = (aim - from).with_y(0.0);
            let (f, r) = yaw_axes(g.cam_yaw);
            let mv = if to.length() > 2.0 { Vec2::new(to.dot(r), to.dot(f)).normalize() } else { Vec2::NEG_Y };
            run(&mut g, 1.0, PlayInput { mv, ..Default::default() }, &mut t);
            let walked = g.avatar.pos.distance(from);
            assert!(walked > 0.8, "{spawn}: walks off, {walked} m from {} on the field, {:?}", field.local(from), g.avatar.mode);
        }
    }

    #[test]
    fn rides_a_bike_gets_off_and_is_thrown_off() {
        let s = scene();
        for name in ["habotai", "jersey"] {
            let mut g = IslandGame::new(s.clone(), &format!("parts:{name}"));
            assert_eq!(g.garage.cars.len(), 1, "{name} is on the island");
            let mut t = 0.0;
            let f_key = PlayInput { vehicle: true, ..Default::default() };
            let world_floor = |p: Vec3| s.layout.h(p.x, p.z);
            let mount = |g: &mut IslandGame, t: &mut f32| {
                let c = &g.garage.cars[0];
                let (p, floor) = (c.pos + c.rot * Vec3::X * 0.9, world_floor(c.pos));
                g.avatar.place(p.with_y(floor), 0.0);
                run(g, 0.1, PlayInput::default(), t);
                run(g, 0.1, f_key, t);
                let c = &g.garage.cars[0];
                assert_eq!(g.driving, Some(0), "{name}: on it: hero {} mode {:?} busy {} bike {} down {} exit {}", g.anim.pos, g.avatar_mode(), g.in_dialogue, c.pos, c.ride().unwrap().down(), c.exit_point());
            };
            mount(&mut g, &mut t);
            let start = g.garage.cars[0].pos;
            run(&mut g, 2.0, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
            let car = &g.garage.cars[0];
            assert!(car.pos.distance(start) > 3.0, "{name} went {} m", car.pos.distance(start));
            let grips = car.saddle().expect("ridden").grips.map(|p| car.pos + car.rot * p);
            assert!(!g.frame(0.0, t).draws.is_empty());
            assert!(g.hero.head_pos().distance(grips[0]) < 1.2, "{name}: the rider is on the bike: head {} grips {grips:?}", g.hero.head_pos());
            // off, and on again
            run(&mut g, 0.1, PlayInput::default(), &mut t);
            run(&mut g, 0.1, f_key, &mut t);
            assert_eq!(g.driving, None);
            run(&mut g, 4.0, PlayInput::default(), &mut t);
            mount(&mut g, &mut t);
            run(&mut g, 1.5, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
            // landing on its side at speed
            let c = &mut g.garage.cars[0];
            c.pos.y += 1.0;
            c.rot *= Quat::from_rotation_z(1.7);
            c.vel = c.rot * Vec3::Z * 12.0;
            run(&mut g, 1.5, PlayInput::default(), &mut t);
            assert_eq!(g.driving, None, "{name}: thrown off");
            assert!(g.avatar.pos.is_finite() && g.avatar.pos.distance(g.garage.cars[0].pos) < 40.0);
            assert!(g.frame(0.0, t).view.eye.is_finite());
        }
    }

    #[test]
    fn view_cycles_and_free_fly_moves() {
        let s = scene();
        let mut g = IslandGame::new(s, "plaza");
        let mut t = 0.0;
        let v = PlayInput { toggle_view: true, ..Default::default() };
        run(&mut g, DT, v, &mut t);
        assert_eq!(g.view_mode, ViewMode::First);
        run(&mut g, DT, PlayInput::default(), &mut t);
        run(&mut g, DT, v, &mut t);
        assert_eq!(g.view_mode, ViewMode::Free);
        let p0 = g.free_pos;
        run(&mut g, 1.0, PlayInput { mv: Vec2::new(0.0, 1.0), ..Default::default() }, &mut t);
        assert!((g.free_pos - p0).length() > 10.0);
        let f = g.frame(0.5, t);
        assert!(!f.draws.is_empty() && f.view.eye.is_finite());
    }

    /// The keys reach the people of the town: E beside one says hello, and a raised gun is a raised gun.
    #[test]
    fn hello_and_a_raised_gun_reach_the_passers_by() {
        let mut g = IslandGame::new(scene(), "plaza");
        g.alive.weather.hour = 11.0;
        let mut t = 0.0;
        let beside = |g: &IslandGame| {
            let c = g.alive.crowd.as_ref()?;
            c.on_foot().filter(|w| w.2.length() > 0.8).map(|w| w.1 + Vec3::new(1.0, 0.0, 0.4)).find(|p| c.passer_by(*p).is_some())
        };
        let mut words = None;
        for _ in 0..3_000 {
            run(&mut g, 0.1, PlayInput::default(), &mut t);
            if let Some(at) = beside(&g) {
                let yaw = g.avatar.yaw;
                g.avatar.place(at, yaw);
                run(&mut g, 0.05, PlayInput { interact: true, ..Default::default() }, &mut t);
                run(&mut g, 0.05, PlayInput::default(), &mut t);
                words = g.toast.as_ref().map(|t| t.0.clone()).filter(|t| t.contains(": ") && !t.starts_with("E:"));
                if words.is_some() {
                    break;
                }
            }
        }
        println!("{words:?}");
        assert!(words.is_some(), "nobody answers");
        assert!(g.alive.crowd.as_ref().unwrap().street.gun.is_none(), "a gun that hangs down frightens nobody");
        run(&mut g, 0.1, PlayInput { aim: true, ..Default::default() }, &mut t);
        assert!(g.alive.crowd.as_ref().unwrap().street.gun.is_some());
    }

    /// Whoever is arrested wakes up a free person, on the street, the next morning.
    #[test]
    fn an_arrest_ends_outside_the_police_station() {
        let mut g = IslandGame::new(scene(), "plaza");
        g.alive.weather.hour = 15.0;
        let mut t = 0.0;
        run(&mut g, 0.2, PlayInput::default(), &mut t);
        let from = g.avatar.pos;
        g.alive.crowd.as_mut().unwrap().street.taken = Some(0);
        run(&mut g, 1.0, PlayInput::default(), &mut t);
        println!("{:?}, {} m away, {:.2} h", g.toast, g.avatar.pos.distance(from), g.alive.weather.hour);
        assert!(g.avatar.pos.distance(from) > 3.0 && (8.0..8.1).contains(&g.alive.weather.hour));
        assert!(g.toast.as_ref().is_some_and(|t| t.0.contains("arrested you")));
        let world = crate::play::world::IslandWorld::new(&g.scene.layout);
        assert!(!world.blocked(g.avatar.pos, 0.2), "in a wall");
    }

    #[test]
    fn third_person_camera_stays_above_terrain() {
        let s = scene();
        let mut g = IslandGame::new(s.clone(), "lookout");
        let mut t = 0.0;
        // look steeply down and around: the boom must never sink into the hill
        for k in 0..240 {
            t += DT;
            g.step_120hz(&PlayInput { look: Vec2::new(0.03, if k < 60 { 0.02 } else { -0.02 }), ..Default::default() }, t);
            let f = g.frame(1.0, t);
            let e = f.view.eye;
            assert!(e.y > s.layout.h(e.x, e.z) + 0.05, "camera inside terrain at {e}");
        }
    }
}
