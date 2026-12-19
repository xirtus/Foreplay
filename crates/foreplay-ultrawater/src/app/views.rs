//! The 15 release views: `src/scene/showcaseTour.js` (tour order),
//! `src/scene/composition.js` (`composeView`) and the view half of `src/main.js`
//! (`sceneSun`, `presets`, `coast`, `sunBearing`, `WATER_PRESETS`, `selectView`'s
//! per-view water and wave settings).
//!
//! Ported from Ultra Water (MIT, (c) 2026 Humpalumps).
//!
//! Track views (`routes.js` `trackPose`, owned by the routes port) start from a
//! static pose: `trackPose(name, 0)` with the pilot as `JetPilot`'s constructor
//! leaves it, printed by `tools/rec/host_views.mjs`. TODO(routes): follow the
//! track every frame through [`crate::app::frame::Frame::track`].

/// `releaseTour`: the public menu / tour order with seconds per shot.
pub const RELEASE_TOUR: [(&str, f64); 15] = [
    ("Beach walk", 9.0),
    ("Breakers", 6.0),
    ("Lagoon", 7.0),
    ("Underwater", 7.0),
    ("River", 7.0),
    ("Waterfall", 7.0),
    ("Headwaters", 7.0),
    ("Aerial", 6.0),
    ("Jet ski chase", 10.0),
    ("Surf run", 9.0),
    ("Pier dive", 10.0),
    ("Flotsam", 6.0),
    ("Surf rock", 6.0),
    ("Open ocean", 6.0),
    ("Golden hour", 6.0),
];

/// `releaseScenes`.
pub fn release_scenes() -> impl Iterator<Item = &'static str> {
    RELEASE_TOUR.iter().map(|(n, _)| *n)
}

/// `nextTourIndex(index, repeat)`.
pub fn next_tour_index(index: usize, repeat: bool) -> Option<usize> {
    if index + 1 < RELEASE_TOUR.len() {
        Some(index + 1)
    } else if repeat {
        Some(0)
    } else {
        None
    }
}

/// `LIP_LEVEL` (src/scene/headwaters.js): the main waterfall lip height.
pub const LIP_LEVEL: f64 = 16.25;

/// An eye/target camera pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub eye: [f64; 3],
    pub target: [f64; 3],
}

/// `composeView(name, aspect = 16 / 9, progress = .5)`.
pub fn compose_view(name: &str, aspect: f64, progress: f64) -> Option<Pose> {
    let narrow = 1f64.min(0f64.max((1.0 - aspect) / 0.55));
    let t = 1f64.min(0f64.max(progress)) - 0.5;
    match name {
        // Look down over the partly submerged boulders into the long bend.
        "River" => Some(Pose {
            eye: [-3.15 + 1.9 * narrow + 0.95 * t, 7.45 + 0.3 * narrow - 0.75 * t, 73.75 + 0.4 * narrow - 4.4 * t],
            target: [1.65 - 1.05 * narrow + 0.58 * t, 0.0, 54.5 - 3.9 * t],
        }),
        // A shallow arc broadside to the curtain, just under the sill.
        "Waterfall" => Some(Pose {
            eye: [8.8 - 1.3 * narrow - 3.6 * t, LIP_LEVEL - 0.75 + 0.4 * narrow - 1.2 * t, 28.6 + 1.4 * narrow - 2.0 * t],
            target: [-0.17 + 0.32 * narrow, 7.85, 0.0],
        }),
        // Follow the upper pools diagonally, keeping the main lip in front.
        "Headwaters" => Some(Pose {
            eye: [-15.1 + 9.0 * narrow + 2.1 * t, 29.4 + 4.6 * narrow - 2.1 * t, 15.4 + 5.6 * narrow - 1.9 * t],
            target: [1.2 - 0.7 * narrow, 17.95 + 0.65 * narrow + 0.6 * t, -6.0 - 1.25 * t],
        }),
        _ => None,
    }
}

/// `sceneSun[name]`: (elevation, azimuth, cloud coverage); `setSun` defaults the cover to .36.
pub fn scene_sun(name: &str) -> Option<(f32, f32, f32)> {
    let s = |e, a, c| Some((e, a, c));
    match name {
        "Jet ski chase" => s(24.0, 116.0, 0.32),
        "Beach walk" => s(49.0, 107.0, 0.26),
        "Pier dive" => s(55.0, 52.0, 0.36),
        "Surf run" => s(37.0, 51.0, 0.36),
        "Golden hour" => s(3.5, 205.0, 0.22),
        "Breakers" => s(38.0, 205.0, 0.36),
        "Lagoon" => s(24.0, 103.0, 0.27),
        "Surf rock" => s(32.0, 205.0, 0.36),
        "Open ocean" => s(14.0, 205.0, 0.36),
        "Aerial" => s(30.0, 205.0, 0.36),
        "Flotsam" => s(40.0, 205.0, 0.36),
        "Underwater" => s(48.0, 190.0, 0.36),
        "Waterfall" => s(41.0, 44.0, 0.32),
        "River" => s(36.0, 111.0, 0.31),
        "Headwaters" => s(54.0, 45.0, 0.32),
        _ => None,
    }
}

/// `tracks` / `isTrack` (routes.js).
pub const TRACKS: [&str; 5] = ["Jet ski chase", "Beach walk", "Pier dive", "Surf run", "Falls sweep"];
pub fn is_track(name: &str) -> bool {
    TRACKS.contains(&name)
}

/// `isInland(parent)` (main.js).
pub fn is_inland(parent: &str) -> bool {
    matches!(parent, "Waterfall" | "River" | "Headwaters")
}

/// `coast(bearingDeg)` (main.js): first dry-to-sea crossing outwards from r = 100 m.
pub fn coast(bearing_deg: f64, height: &dyn Fn(f64, f64) -> f64) -> [f64; 2] {
    let a = (bearing_deg * std::f64::consts::PI) / 180.0;
    let mut r = 100.0;
    while r < 800.0 && height(a.cos() * r, a.sin() * r) > 0.0 {
        r += 2.0;
    }
    [a.cos() * r, a.sin() * r]
}

/// `sunBearing()` (main.js) for a sky azimuth in degrees.
pub fn sun_bearing(azimuth_deg: f64) -> f64 {
    std::f64::consts::FRAC_PI_2 - azimuth_deg * std::f64::consts::PI / 180.0
}

/// `surfRockEye(rock)` (routes.js). TODO(routes): move to the routes port.
pub fn surf_rock_eye(rock: (f64, f64)) -> [f64; 3] {
    let length = rock.0.hypot(rock.1);
    let length = if length == 0.0 { 1.0 } else { length };
    let (x, z) = (rock.0 / length, rock.1 / length);
    [rock.0 + x * 13.0 - z * 23.0, 7.3, rock.1 + z * 13.0 + x * 23.0]
}

/// `waterlineState(previous, delta, dt)` (routes.js): lens submersion with
/// hysteresis and the droplet fade after surfacing. TODO(routes): move.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Waterline {
    pub submerged: bool,
    pub droplets: f64,
}
pub fn waterline_state(previous: Waterline, delta: f64, dt: f64) -> Waterline {
    let submerged = if previous.submerged { delta < 0.18 } else { delta < -0.28 };
    let droplets = if submerged { 0.0 } else if previous.submerged { 1.0 } else { 0f64.max(previous.droplets - dt / 5.0) };
    Waterline { submerged, droplets }
}

/// One `WATER_PRESETS` entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterPreset {
    pub absorption: [f32; 3],
    pub scatter: [f32; 3],
    pub foam: [f32; 3],
    pub turbidity: f32,
}

/// `WATER_PRESETS` (main.js).
pub fn water_preset(name: &str) -> Option<WaterPreset> {
    let p = |absorption, scatter, foam, turbidity| Some(WaterPreset { absorption, scatter, foam, turbidity });
    match name {
        "reef" => p([0.134, 0.051, 0.035], [0.002, 0.067, 0.115], [0.68, 0.83, 0.86], 0.033),
        "clear" => p([0.29, 0.079, 0.051], [0.002, 0.031, 0.046], [0.64, 0.75, 0.80], 0.03),
        "tropical" => p([0.255, 0.082, 0.051], [0.003, 0.037, 0.059], [0.73, 0.82, 0.86], 0.02),
        "jade" => p([0.207, 0.085, 0.079], [0.003, 0.024, 0.028], [0.71, 0.81, 0.85], 0.022),
        "toxic green" => p([0.45, 0.1, 1.1], [0.05, 0.1, 0.004], [0.74, 0.84, 0.42], 0.08),
        "purple" => p([0.22, 0.85, 0.1], [0.05, 0.0, 0.09], [0.8, 0.66, 0.88], 0.04),
        "rust orange" => p([0.1, 0.34, 1.2], [0.11, 0.035, 0.004], [0.9, 0.72, 0.55], 0.1),
        "murky brown" => p([0.55, 0.62, 0.9], [0.045, 0.045, 0.022], [0.78, 0.74, 0.6], 0.25),
        _ => None,
    }
}

/// `linToSrgbByte` (main.js colour helper).
pub fn lin_to_srgb_byte(x: f64) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    // Math.round: half rounds up.
    (s.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

/// `srgbByteToLin` (main.js colour helper).
pub fn srgb_byte_to_lin(b: u8) -> f64 {
    let s = b as f64 / 255.0;
    if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

/// `hexToLinear(linearToHex(rgb))`: the lil-gui colour round trip `applyPreset`
/// puts the scatter colour through (8-bit sRGB quantisation).
pub fn scatter_round_trip(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(|c| srgb_byte_to_lin(lin_to_srgb_byte(c as f64)) as f32)
}

/// Everything `selectView(name)` decides for a view (main.js), as data. The
/// frame host applies it to the sky, ocean, surface, post and camera.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewSetup {
    pub name: String,
    /// `inspection[name] ?? name` (no inspection views are registered here).
    pub parent: String,
    pub pose: Pose,
    /// `setSun(...sceneSun[parent])`.
    pub sun: (f32, f32, f32),
    pub inland: bool,
    /// `isTrack(parent) && parent !== 'Jet ski chase'`.
    pub in_cove: bool,
    pub tracking: bool,
    /// `composed`: inland and Aerial poses depend on the aspect ratio.
    pub composed: bool,
    /// `op.swellDirection`: 83 in the cove, else -15.
    pub swell_direction: f32,
    /// `sp.waveDamp[1]`: the enclosed lagoon fades the gravity waves.
    pub chop_damp: f32,
    /// `sp.optics[3]`: sea mist density.
    pub mist: f32,
    /// `shoreUi.amplitude` -> `sp.shoreWave[0]`.
    pub shore_amplitude: f32,
    /// `w.preset`.
    pub preset: &'static str,
    /// The lens starts submerged (`waterline.submerged`).
    pub submerged: bool,
    /// Extra exposure (`ui.view === 'Beach walk' ? 1.19 : 1`).
    pub exposure_scale: f32,
    /// The view spawns floaters (`coveProps` / `floaters.spawn`): needs the floater port.
    pub floaters: bool,
    /// The view drives a `JetPilot` (needs the routes / jet ski port).
    pub pilot: bool,
}

/// Static first-frame poses of the track views: upstream `trackPose(name, 0)`
/// at 16:9 (`tools/rec/host_views.mjs`). TODO(routes): replace with `trackPose`.
pub fn track_start_pose(name: &str) -> Option<Pose> {
    let p = |eye, target| Some(Pose { eye, target });
    match name {
        "Beach walk" => p([-37.057465705437394, 1.99, 129.63354054097192], [-23.44036827926353, 0.67, 135.92437972871858]),
        "Pier dive" => p([9.5, 2.28, 169.0], [19.7, 1.57, 161.0]),
        "Jet ski chase" => p([-5.442726769440034, 1.49, 396.7363507736874], [-7.0461663139654, 0.5, 391.50421110780917]),
        "Surf run" => p([-25.171224199838527, 3.68, 193.88586423905525], [-23.813120854874686, 0.5, 184.26274067347563]),
        "Falls sweep" => p([4.4, 27.4, -1.760454555146034], [0.0, 15.0, 0.6]),
        _ => None,
    }
}

/// `views[name]()` (the `presets` table of main.js): the camera pose of a view.
/// `azimuth` is the scene's sun azimuth (`sky.params.azimuth` after `setSun`);
/// `width`/`height` are `curW`/`curH`; `height_fn` is the island height
/// (`islandHeight`); `hero_rock` is `heroRock` (terrain.js).
pub fn view_pose(name: &str, azimuth: f64, width: f64, height: f64, height_fn: &dyn Fn(f64, f64) -> f64, hero_rock: (f64, f64)) -> Option<Pose> {
    let aspect = width / height.max(1.0);
    let bearing = sun_bearing(azimuth);
    let pose = |eye, target| Some(Pose { eye, target });
    match name {
        "Golden hour" => {
            let b = bearing;
            let c = coast((b * 180.0) / std::f64::consts::PI + 18.0, height_fn);
            pose([c[0] + b.cos() * 120.0, 5.0, c[1] + b.sin() * 120.0], [c[0] + b.cos() * 400.0, 0.0, c[1] + b.sin() * 400.0])
        }
        "Breakers" => {
            let b = bearing + 1.9;
            let c = coast((b * 180.0) / std::f64::consts::PI, height_fn);
            let (ox, oz) = (b.cos(), b.sin());
            let (sx, sz) = (-oz, ox);
            pose([c[0] + ox * 53.0 - sx * 39.0, 11.5, c[1] + oz * 53.0 - sz * 39.0], [c[0] + ox * 20.0 - sx * 10.0, 3.0, c[1] + oz * 20.0 - sz * 10.0])
        }
        "Lagoon" => pose([-37.0, 8.5, 182.0], [5.0, 3.7, 124.0]),
        "Surf rock" => pose(surf_rock_eye(hero_rock), [hero_rock.0, 0.0, hero_rock.1]),
        "Open ocean" => {
            let b = bearing + 0.5;
            pose([b.cos() * 1500.0, 9.0, b.sin() * 1500.0], [b.cos() * 2400.0, 0.0, b.sin() * 2400.0 + 600.0])
        }
        "Aerial" => {
            // Pull back along the same sightline on tall displays.
            let scale = 1f64.max(1.42 * height / width.max(1.0));
            pose([284.0 * scale, 6.0 + 364.0 * scale, 85.0 + 545.0 * scale], [0.0, 6.0, 85.0])
        }
        "Flotsam" => {
            let b = bearing + 1.2;
            let c = coast((b * 180.0) / std::f64::consts::PI, height_fn);
            let (ox, oz) = (b.cos(), b.sin());
            let (sx, sz) = (-oz, ox);
            // TODO(floaters): floaters.spawn(eye, tgt - eye).
            pose([c[0] + ox * 75.0 + sx * 10.0, 9.0, c[1] + oz * 75.0 + sz * 10.0], [c[0] + ox * 53.5 - sx * 8.0, 0.0, c[1] + oz * 53.5 - sz * 8.0])
        }
        "Underwater" => pose([0.0, -4.0, 250.0], [0.0, -4.8, 242.0]),
        "Waterfall" | "River" | "Headwaters" => compose_view(name, aspect, 0.5),
        // The track views: Jet ski chase / Surf run (JetPilot), Beach walk / Pier dive (coveProps).
        _ => track_start_pose(name),
    }
}

/// `selectView(name)` as data (main.js). `None` for an unknown view.
pub fn select_view(name: &str, width: f64, height: f64, height_fn: &dyn Fn(f64, f64) -> f64, hero_rock: (f64, f64)) -> Option<ViewSetup> {
    if !RELEASE_TOUR.iter().any(|(n, _)| *n == name) {
        return None;
    }
    let parent = name;
    let inland = is_inland(parent);
    let in_cove = is_track(parent) && parent != "Jet ski chase";
    let sun = scene_sun(parent)?;
    let pose = view_pose(name, sun.1 as f64, width, height, height_fn, hero_rock)?;
    let preset = if parent == "Underwater" {
        "reef"
    } else if parent == "Lagoon" || inland {
        "jade"
    } else if is_track(parent) {
        "tropical"
    } else {
        "clear"
    };
    Some(ViewSetup {
        name: name.to_string(),
        parent: parent.to_string(),
        pose,
        sun,
        inland,
        in_cove,
        tracking: is_track(name),
        composed: inland || name == "Aerial",
        swell_direction: if in_cove { 83.0 } else { -15.0 },
        chop_damp: if parent == "Lagoon" { 0.21 } else { 0.55 },
        mist: if inland { 0.0024 } else if parent == "Lagoon" { 0.0027 } else { 0.00112 },
        shore_amplitude: if inland { 0.0 } else if in_cove { 0.81 } else if parent == "Lagoon" { 0.145 } else { 0.55 },
        preset,
        submerged: parent == "Underwater",
        exposure_scale: if name == "Beach walk" { 1.19 } else { 1.0 },
        floaters: matches!(parent, "Beach walk" | "Pier dive" | "Surf run" | "Flotsam" | "Jet ski chase"),
        pilot: matches!(parent, "Jet ski chase" | "Surf run"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tour_order() {
        assert_eq!(release_scenes().count(), 15);
        assert_eq!(next_tour_index(13, false), Some(14));
        assert_eq!(next_tour_index(14, false), None);
        assert_eq!(next_tour_index(14, true), Some(0));
        for n in release_scenes() {
            assert!(scene_sun(n).is_some(), "{n}");
        }
    }

    #[test]
    fn colour_round_trip() {
        // linearToHex([.002, .031, .046]) = #0731 3c -> back to linear.
        let s = scatter_round_trip([0.002, 0.031, 0.046]);
        assert_eq!(lin_to_srgb_byte(0.002), 7);
        assert!((s[0] as f64 - srgb_byte_to_lin(7)).abs() < 1e-9);
    }
}
