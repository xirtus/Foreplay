// SPDX-License-Identifier: GPL-3.0-only

//! Physical portrait optics, studio lighting rigs, turntable orbit, comparison
//! split state, and live auto-preview controls for Super Persona Studio.
//!
//! All camera math uses a full-frame 35 mm sensor (`36 × 24 mm`). Switching
//! between `35 mm`, `50 mm`, `85 mm`, and `135 mm` solves the sensor-matched
//! pullback distance so the subject fills the exact same vertical height while
//! perspective foreshortening relaxes monotonically toward telephoto compression.

use bevy_math::Vec3;
use egui::{Color32, RichText, Ui};
use foreplay_render::persona_gpu::{PersonaCameraOverride, PersonaStudioLightingOverride};
use foreplay_render::persona_portrait::PortraitLookdevPreset;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

use crate::theme::{CHROMA_CYAN_2D, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL};

/// Full-frame 35 mm sensor width in millimetres.
pub const FULL_FRAME_SENSOR_WIDTH_MM: f32 = 36.0;
/// Full-frame 35 mm sensor height in millimetres.
pub const FULL_FRAME_SENSOR_HEIGHT_MM: f32 = 24.0;
/// Standard full-frame circle-of-confusion diameter in millimetres.
pub const FULL_FRAME_COC_MM: f32 = 0.030;
/// Reference nose-to-ear half-depth used to report perspective foreshortening.
pub const PORTRAIT_DEPTH_SPAN_M: f32 = 0.11;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_u64(state: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *state ^= u64::from(byte);
        *state = state.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_f32(state: &mut u64, value: f32) {
    let canonical = if value.is_finite() {
        if value == 0.0 { 0.0 } else { value }
    } else {
        0.0
    };
    fnv_u64(state, &canonical.to_bits().to_le_bytes());
}

fn linear_to_srgb_u8(linear: f32) -> u8 {
    let c = if linear.is_finite() {
        linear.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let srgb = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn srgb_to_linear(c: f32) -> f32 {
    let s = c.clamp(0.0, 1.0);
    if s <= 0.040_45 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a correlated color temperature in Kelvin (`1500..=15000 K`) into
/// finite linear RGB in `[0.0, 1.0]` using Tanner Helland's blackbody fit.
#[must_use]
pub fn kelvin_to_linear_rgb(kelvin: f32) -> [f32; 3] {
    let k = if kelvin.is_finite() {
        kelvin.clamp(1500.0, 15_000.0)
    } else {
        6500.0
    };
    let temp = k / 100.0;

    let r = if temp <= 66.0 {
        255.0
    } else {
        329.698_73 * (temp - 60.0).powf(-0.133_204_76)
    };
    let g = if temp <= 66.0 {
        99.470_8 * temp.ln() - 161.119_57
    } else {
        288.122_16 * (temp - 60.0).powf(-0.075_514_85)
    };
    let b = if temp >= 66.0 {
        255.0
    } else if temp <= 19.0 {
        0.0
    } else {
        138.517_73 * (temp - 10.0).ln() - 305.044_8
    };

    [
        srgb_to_linear(r / 255.0),
        srgb_to_linear(g / 255.0),
        srgb_to_linear(b / 255.0),
    ]
}

fn kelvin_color32(kelvin: f32) -> Color32 {
    let rgb = kelvin_to_linear_rgb(kelvin);
    Color32::from_rgb(
        linear_to_srgb_u8(rgb[0]),
        linear_to_srgb_u8(rgb[1]),
        linear_to_srgb_u8(rgb[2]),
    )
}

/// Constant-framing vertical target height presets for portrait & body lookdev.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortraitFraming {
    /// Tight head-and-shoulders framing (`0.52 m` vertical height).
    #[default]
    HeadAndShoulders,
    /// Upper-torso portrait framing (`0.95 m` vertical height).
    UpperBody,
    /// Head-to-toe figure framing (`1.95 m` vertical height).
    FullBody,
}

impl PortraitFraming {
    pub const ALL: [Self; 3] = [Self::HeadAndShoulders, Self::UpperBody, Self::FullBody];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::HeadAndShoulders => "Head & Shoulders",
            Self::UpperBody => "Upper Body",
            Self::FullBody => "Full Body",
        }
    }

    /// Subject plane vertical height in metres preserved across lens presets.
    #[must_use]
    pub const fn frame_height_m(self) -> f32 {
        match self {
            Self::HeadAndShoulders => 0.52,
            Self::UpperBody => 0.95,
            Self::FullBody => 1.95,
        }
    }

    /// Default Y target height in metres (for a ~1.72 m Y-up human).
    #[must_use]
    pub const fn target_y_m(self) -> f32 {
        match self {
            Self::HeadAndShoulders => 1.56,
            Self::UpperBody => 1.32,
            Self::FullBody => 0.92,
        }
    }
}

/// Physical full-frame portrait camera lens presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StudioLensPreset {
    /// Wide environmental portrait (`35 mm`, f/4.0).
    Wide35mm,
    /// Natural eye-perspective lens (`50 mm`, f/2.8).
    Normal50mm,
    /// Classic portrait compression (`85 mm`, f/2.0).
    #[default]
    Portrait85mm,
    /// Telephoto compression (`135 mm`, f/2.8).
    Telephoto135mm,
}

impl StudioLensPreset {
    pub const ALL: [Self; 4] = [
        Self::Wide35mm,
        Self::Normal50mm,
        Self::Portrait85mm,
        Self::Telephoto135mm,
    ];

    #[must_use]
    pub const fn focal_length_mm(self) -> f32 {
        match self {
            Self::Wide35mm => 35.0,
            Self::Normal50mm => 50.0,
            Self::Portrait85mm => 85.0,
            Self::Telephoto135mm => 135.0,
        }
    }

    #[must_use]
    pub const fn default_f_stop(self) -> f32 {
        match self {
            Self::Wide35mm => 4.0,
            Self::Normal50mm => 2.8,
            Self::Portrait85mm => 2.0,
            Self::Telephoto135mm => 2.8,
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Wide35mm => "35 mm",
            Self::Normal50mm => "50 mm",
            Self::Portrait85mm => "85 mm",
            Self::Telephoto135mm => "135 mm",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wide35mm => "35 mm (Environmental)",
            Self::Normal50mm => "50 mm (Natural)",
            Self::Portrait85mm => "85 mm (Portrait)",
            Self::Telephoto135mm => "135 mm (Telephoto Compression)",
        }
    }

    /// Exact vertical field of view in degrees on a `36 × 24 mm` sensor.
    #[must_use]
    pub fn vfov_deg(self) -> f32 {
        let f = self.focal_length_mm();
        2.0 * (FULL_FRAME_SENSOR_HEIGHT_MM / (2.0 * f)).atan() * (180.0 / PI)
    }

    /// Exact horizontal field of view in degrees on a `36 × 24 mm` sensor.
    #[must_use]
    pub fn hfov_deg(self) -> f32 {
        let f = self.focal_length_mm();
        2.0 * (FULL_FRAME_SENSOR_WIDTH_MM / (2.0 * f)).atan() * (180.0 / PI)
    }

    /// Exact sensor-matched camera pullback distance preserving `frame_height_m`
    /// identically at the focus plane across all focal lengths.
    #[must_use]
    pub fn pullback_distance_m(self, frame_height_m: f32) -> f32 {
        let h = if frame_height_m.is_finite() {
            frame_height_m.max(0.05)
        } else {
            PortraitFraming::HeadAndShoulders.frame_height_m()
        };
        h * self.focal_length_mm() / FULL_FRAME_SENSOR_HEIGHT_MM
    }

    /// Hyperfocal distance in metres for the given aperture `f_stop`.
    #[must_use]
    pub fn hyperfocal_distance_m(self, f_stop: f32) -> f32 {
        let f = self.focal_length_mm();
        let n = if f_stop.is_finite() {
            f_stop.clamp(0.7, 32.0)
        } else {
            self.default_f_stop()
        };
        ((f * f) / (n * FULL_FRAME_COC_MM) + f) * 0.001
    }

    /// Near and far sharp focus plane distances in metres.
    #[must_use]
    pub fn depth_of_field_bounds_m(self, focus_distance_m: f32, f_stop: f32) -> (f32, f32) {
        let d = focus_distance_m.max(0.1);
        let h = self.hyperfocal_distance_m(f_stop);
        let f_m = self.focal_length_mm() * 0.001;
        let near = (d * (h - f_m)) / (h + d - 2.0 * f_m).max(1e-4);
        let far = if d >= h {
            f32::INFINITY
        } else {
            (d * (h - f_m)) / (h - d).max(1e-4)
        };
        (near.max(0.05), far)
    }

    /// Ratio of apparent size of a feature `depth_span_m` closer vs farther
    /// from the subject plane. Monotonically decreases toward `1.0` as focal
    /// length grows (`35 -> 50 -> 85 -> 135 mm`).
    #[must_use]
    pub fn perspective_distortion_ratio(self, distance_m: f32, depth_span_m: f32) -> f32 {
        let d = distance_m.max(0.2);
        let span = depth_span_m.abs().min(d * 0.8);
        (d + span) / (d - span).max(1e-3)
    }
}

/// Studio lookdev lighting rig presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StudioLightRigPreset {
    /// Balanced three-point beauty softbox.
    #[default]
    StudioSoftbox,
    /// Warm directional 45° key with classic shadow cheek triangle.
    RembrandtWarm,
    /// Cool, high-contrast silhouette rim lighting.
    RimDrama,
    /// Even neutral 5600 K daylight calibration rig.
    DaylightNeutral,
    /// Hard low-key cinema chiaroscuro.
    CinemaNoir,
}

impl StudioLightRigPreset {
    pub const ALL: [Self; 5] = [
        Self::StudioSoftbox,
        Self::RembrandtWarm,
        Self::RimDrama,
        Self::DaylightNeutral,
        Self::CinemaNoir,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::StudioSoftbox => "Studio Softbox",
            Self::RembrandtWarm => "Rembrandt Warm",
            Self::RimDrama => "Rim Drama",
            Self::DaylightNeutral => "Daylight Neutral",
            Self::CinemaNoir => "Cinema Noir",
        }
    }

    /// Maps this 5-preset Studio lighting rig onto `foreplay-render`'s live
    /// GPU portrait lookdev presets (`Dario`, `Ellis`, `Malik`).
    ///
    /// `CinemaNoir` shares the obsidian low-key `PortraitLookdevPreset::RimDrama`
    /// rig until a dedicated chiaroscuro portrait preset lands in `foreplay-render`.
    #[must_use]
    pub const fn to_portrait_lookdev_preset(self) -> PortraitLookdevPreset {
        match self {
            Self::StudioSoftbox => PortraitLookdevPreset::StudioNeutral,
            Self::RembrandtWarm => PortraitLookdevPreset::RembrandtWarm,
            Self::RimDrama | Self::CinemaNoir => PortraitLookdevPreset::RimDrama,
            Self::DaylightNeutral => PortraitLookdevPreset::DaylightSoft,
        }
    }

    #[must_use]
    pub const fn spec(self) -> StudioLightRigSpec {
        match self {
            Self::StudioSoftbox => StudioLightRigSpec {
                key: StudioLightSpec {
                    azimuth_deg: 32.0,
                    elevation_deg: 28.0,
                    intensity: 3.2,
                    kelvin: 5500.0,
                },
                fill: StudioLightSpec {
                    azimuth_deg: -45.0,
                    elevation_deg: 12.0,
                    intensity: 1.35,
                    kelvin: 6200.0,
                },
                rim: StudioLightSpec {
                    azimuth_deg: -145.0,
                    elevation_deg: 34.0,
                    intensity: 1.85,
                    kelvin: 6800.0,
                },
                exposure_ev: 0.0,
                bounce_fill: 0.28,
                bounce_kelvin: 5600.0,
            },
            Self::RembrandtWarm => StudioLightRigSpec {
                key: StudioLightSpec {
                    azimuth_deg: 46.0,
                    elevation_deg: 38.0,
                    intensity: 4.2,
                    kelvin: 3600.0,
                },
                fill: StudioLightSpec {
                    azimuth_deg: -58.0,
                    elevation_deg: 6.0,
                    intensity: 0.55,
                    kelvin: 6800.0,
                },
                rim: StudioLightSpec {
                    azimuth_deg: -135.0,
                    elevation_deg: 24.0,
                    intensity: 1.6,
                    kelvin: 4800.0,
                },
                exposure_ev: -0.25,
                bounce_fill: 0.14,
                bounce_kelvin: 3800.0,
            },
            Self::RimDrama => StudioLightRigSpec {
                key: StudioLightSpec {
                    azimuth_deg: 72.0,
                    elevation_deg: 22.0,
                    intensity: 2.6,
                    kelvin: 5200.0,
                },
                fill: StudioLightSpec {
                    azimuth_deg: -80.0,
                    elevation_deg: 10.0,
                    intensity: 0.35,
                    kelvin: 7800.0,
                },
                rim: StudioLightSpec {
                    azimuth_deg: -162.0,
                    elevation_deg: 32.0,
                    intensity: 5.0,
                    kelvin: 7400.0,
                },
                exposure_ev: -0.40,
                bounce_fill: 0.09,
                bounce_kelvin: 7200.0,
            },
            Self::DaylightNeutral => StudioLightRigSpec {
                key: StudioLightSpec {
                    azimuth_deg: 24.0,
                    elevation_deg: 42.0,
                    intensity: 3.0,
                    kelvin: 5600.0,
                },
                fill: StudioLightSpec {
                    azimuth_deg: -36.0,
                    elevation_deg: 24.0,
                    intensity: 1.8,
                    kelvin: 6000.0,
                },
                rim: StudioLightSpec {
                    azimuth_deg: 168.0,
                    elevation_deg: 46.0,
                    intensity: 1.25,
                    kelvin: 6500.0,
                },
                exposure_ev: 0.10,
                bounce_fill: 0.38,
                bounce_kelvin: 5600.0,
            },
            Self::CinemaNoir => StudioLightRigSpec {
                key: StudioLightSpec {
                    azimuth_deg: 64.0,
                    elevation_deg: 32.0,
                    intensity: 4.8,
                    kelvin: 4400.0,
                },
                fill: StudioLightSpec {
                    azimuth_deg: -68.0,
                    elevation_deg: 4.0,
                    intensity: 0.18,
                    kelvin: 8500.0,
                },
                rim: StudioLightSpec {
                    azimuth_deg: -152.0,
                    elevation_deg: 28.0,
                    intensity: 3.1,
                    kelvin: 7200.0,
                },
                exposure_ev: -0.65,
                bounce_fill: 0.04,
                bounce_kelvin: 4800.0,
            },
        }
    }
}

/// Parameters for one directional studio light (Y-up, subject facing `+Z`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudioLightSpec {
    /// Horizontal angle in degrees (`0°` front `+Z`, `+90°` subject's left `+X`).
    pub azimuth_deg: f32,
    /// Vertical angle above the horizon in degrees.
    pub elevation_deg: f32,
    /// Relative luminous intensity (`>= 0.0`).
    pub intensity: f32,
    /// Correlated color temperature in Kelvin.
    pub kelvin: f32,
}

impl StudioLightSpec {
    /// Unit vector pointing from the subject toward this light.
    #[must_use]
    pub fn direction(&self) -> Vec3 {
        let az = if self.azimuth_deg.is_finite() {
            self.azimuth_deg.to_radians()
        } else {
            0.0
        };
        let el = if self.elevation_deg.is_finite() {
            self.elevation_deg.clamp(-85.0, 85.0).to_radians()
        } else {
            0.0
        };
        let cos_el = el.cos();
        let v = Vec3::new(cos_el * az.sin(), el.sin(), cos_el * az.cos());
        let len = v.length();
        if len.is_finite() && len > 1e-6 {
            v / len
        } else {
            Vec3::Z
        }
    }

    /// Finite linear RGB color in `[0.0, 1.0]` derived from `kelvin`.
    #[must_use]
    pub fn linear_rgb(&self) -> [f32; 3] {
        kelvin_to_linear_rgb(self.kelvin)
    }

    /// Clamped non-negative intensity.
    #[must_use]
    pub fn clamped_intensity(&self) -> f32 {
        if self.intensity.is_finite() {
            self.intensity.clamp(0.0, 12.0)
        } else {
            0.0
        }
    }

    fn hash_into(&self, state: &mut u64) {
        fnv_f32(state, self.azimuth_deg);
        fnv_f32(state, self.elevation_deg);
        fnv_f32(state, self.intensity);
        fnv_f32(state, self.kelvin);
    }
}

/// Complete three-point + cyclorama bounce lighting rig specification.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudioLightRigSpec {
    pub key: StudioLightSpec,
    pub fill: StudioLightSpec,
    pub rim: StudioLightSpec,
    /// Photographic exposure compensation in EV stops (`-4.0..=4.0`).
    pub exposure_ev: f32,
    /// Indirect floor/cyclorama bounce fill (`0.0..=1.0`).
    pub bounce_fill: f32,
    /// Correlated color temperature of the indirect bounce in Kelvin.
    pub bounce_kelvin: f32,
}

impl Default for StudioLightRigSpec {
    fn default() -> Self {
        StudioLightRigPreset::StudioSoftbox.spec()
    }
}

impl StudioLightRigSpec {
    /// Linear camera exposure multiplier (`2^EV`).
    #[must_use]
    pub fn exposure_gain(&self) -> f32 {
        let ev = if self.exposure_ev.is_finite() {
            self.exposure_ev.clamp(-4.0, 4.0)
        } else {
            0.0
        };
        2.0_f32.powf(ev)
    }

    /// Key-to-fill contrast ratio (`∞` avoided by small floor).
    #[must_use]
    pub fn key_to_fill_ratio(&self) -> f32 {
        self.key.clamped_intensity() / self.fill.clamped_intensity().max(0.05)
    }

    /// Indirect bounce linear RGB color.
    #[must_use]
    pub fn bounce_rgb(&self) -> [f32; 3] {
        kelvin_to_linear_rgb(self.bounce_kelvin)
    }

    fn hash_into(&self, state: &mut u64) {
        self.key.hash_into(state);
        self.fill.hash_into(state);
        self.rim.hash_into(state);
        fnv_f32(state, self.exposure_ev);
        fnv_f32(state, self.bounce_fill);
        fnv_f32(state, self.bounce_kelvin);
    }
}

/// Viewport comparison mode for side-by-side scan/clay/shaded inspection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompareViewMode {
    #[default]
    Shaded,
    Clay,
    SplitScanClay,
    SplitShadedClay,
}

impl CompareViewMode {
    pub const ALL: [Self; 4] = [
        Self::Shaded,
        Self::Clay,
        Self::SplitScanClay,
        Self::SplitShadedClay,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Shaded => "Shaded",
            Self::Clay => "Clay",
            Self::SplitScanClay => "Split: Scan | Clay",
            Self::SplitShadedClay => "Split: Shaded | Clay",
        }
    }

    #[must_use]
    pub const fn is_split(self) -> bool {
        matches!(self, Self::SplitScanClay | Self::SplitShadedClay)
    }
}

/// Evaluated physical portrait camera transform for the current lookdev state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudioCameraTransform {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub distance_m: f32,
    pub visible_frame_height_m: f32,
    pub focal_length_mm: f32,
    pub vfov_deg: f32,
    pub hfov_deg: f32,
    pub f_stop: f32,
    pub dof_near_m: f32,
    pub dof_far_m: f32,
    pub perspective_distortion_ratio: f32,
}

/// Complete Studio lookdev state: lens, framing, lighting rig, turntable orbit,
/// split compare slider, and live auto-preview toggle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudioLookdevRig {
    pub lens_preset: StudioLensPreset,
    pub framing: PortraitFraming,
    pub f_stop: f32,
    pub light_preset: StudioLightRigPreset,
    pub lights: StudioLightRigSpec,
    pub turntable_auto_spin: bool,
    pub turntable_speed_deg_per_sec: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub zoom: f32,
    pub compare_mode: CompareViewMode,
    pub split_compare_ratio: f32,
    /// Automatically invalidate and refresh the Studio preview on any change
    /// (default `true`).
    pub live_auto_preview: bool,
}

impl Default for StudioLookdevRig {
    fn default() -> Self {
        let lens_preset = StudioLensPreset::Portrait85mm;
        let light_preset = StudioLightRigPreset::StudioSoftbox;
        Self {
            lens_preset,
            framing: PortraitFraming::HeadAndShoulders,
            f_stop: lens_preset.default_f_stop(),
            light_preset,
            lights: light_preset.spec(),
            turntable_auto_spin: false,
            turntable_speed_deg_per_sec: 18.0,
            yaw_deg: 0.0,
            pitch_deg: 2.0,
            zoom: 1.0,
            compare_mode: CompareViewMode::Shaded,
            split_compare_ratio: 0.5,
            live_auto_preview: true,
        }
    }
}

impl StudioLookdevRig {
    /// Applies a lens preset and resets aperture to its default portrait stop.
    pub fn set_lens_preset(&mut self, preset: StudioLensPreset) {
        self.lens_preset = preset;
        self.f_stop = preset.default_f_stop();
    }

    /// Applies one of the 5 studio lighting presets.
    pub fn set_light_preset(&mut self, preset: StudioLightRigPreset) {
        self.light_preset = preset;
        self.lights = preset.spec();
    }

    /// Advances the turntable yaw when `turntable_auto_spin` is enabled.
    /// Returns `true` when the yaw changed.
    pub fn step_turntable(&mut self, dt_sec: f32) -> bool {
        if !self.turntable_auto_spin || !dt_sec.is_finite() || dt_sec <= 0.0 {
            return false;
        }
        let dt = dt_sec.clamp(0.0, 0.25);
        let speed = if self.turntable_speed_deg_per_sec.is_finite() {
            self.turntable_speed_deg_per_sec.clamp(-180.0, 180.0)
        } else {
            0.0
        };
        if speed.abs() <= f32::EPSILON {
            return false;
        }
        let next = (self.yaw_deg + speed * dt).rem_euclid(360.0);
        self.yaw_deg = if next > 180.0 { next - 360.0 } else { next };
        true
    }

    /// Computes the exact constant-framing physical camera transform.
    #[must_use]
    pub fn camera_transform(&self) -> StudioCameraTransform {
        let zoom = if self.zoom.is_finite() {
            self.zoom.clamp(0.35, 3.0)
        } else {
            1.0
        };
        let visible_frame_height_m = self.framing.frame_height_m() / zoom;
        let distance_m = self.lens_preset.pullback_distance_m(visible_frame_height_m);
        let yaw = if self.yaw_deg.is_finite() {
            self.yaw_deg.to_radians()
        } else {
            0.0
        };
        let pitch = if self.pitch_deg.is_finite() {
            self.pitch_deg.clamp(-60.0, 60.0).to_radians()
        } else {
            0.0
        };
        let cos_p = pitch.cos();
        let target = Vec3::new(0.0, self.framing.target_y_m(), 0.0);
        let offset = Vec3::new(cos_p * yaw.sin(), pitch.sin(), cos_p * yaw.cos()) * distance_m;
        let f_stop = if self.f_stop.is_finite() {
            self.f_stop.clamp(0.95, 16.0)
        } else {
            self.lens_preset.default_f_stop()
        };
        let (dof_near_m, dof_far_m) = self.lens_preset.depth_of_field_bounds_m(distance_m, f_stop);
        let perspective_distortion_ratio = self
            .lens_preset
            .perspective_distortion_ratio(distance_m, PORTRAIT_DEPTH_SPAN_M);

        StudioCameraTransform {
            eye: target + offset,
            target,
            up: Vec3::Y,
            distance_m,
            visible_frame_height_m,
            focal_length_mm: self.lens_preset.focal_length_mm(),
            vfov_deg: self.lens_preset.vfov_deg(),
            hfov_deg: self.lens_preset.hfov_deg(),
            f_stop,
            dof_near_m,
            dof_far_m,
            perspective_distortion_ratio,
        }
    }

    /// Converts the active lens preset and orbit state into a GPU camera override
    /// consumed by `render_persona_mesh_with_camera_and_lighting_rgba`.
    #[must_use]
    pub fn to_camera_override(&self) -> PersonaCameraOverride {
        let mut cam = PersonaCameraOverride::from_focal_mm(self.lens_preset.focal_length_mm());
        cam.yaw_deg = if self.yaw_deg.is_finite() {
            self.yaw_deg
        } else {
            0.0
        };
        cam.pitch_deg = if self.pitch_deg.is_finite() {
            self.pitch_deg.clamp(-60.0, 60.0)
        } else {
            0.0
        };
        cam.zoom = if self.zoom.is_finite() {
            self.zoom.clamp(0.35, 3.0)
        } else {
            1.0
        };
        cam.target_y_bias = 0.0;
        cam
    }

    /// Converts all 5 lighting rig presets plus user azimuth, elevation,
    /// intensity, Kelvin, exposure, and bounce controls into finite normalized
    /// world-space directional lights and linear RGB intensities for the GPU.
    #[must_use]
    pub fn to_lighting_override(&self) -> PersonaStudioLightingOverride {
        let spec = self.lights;
        let bounce = if spec.bounce_fill.is_finite() {
            spec.bounce_fill.clamp(0.0, 1.0)
        } else {
            StudioLightRigPreset::StudioSoftbox.spec().bounce_fill
        };
        let exposure = (1.15 * spec.exposure_gain()).clamp(0.05, 8.0);
        PersonaStudioLightingOverride {
            key_direction: spec.key.direction().to_array(),
            key_intensity: spec.key.clamped_intensity(),
            key_color: spec.key.linear_rgb(),
            fill_direction: spec.fill.direction().to_array(),
            fill_intensity: spec.fill.clamped_intensity(),
            fill_color: spec.fill.linear_rgb(),
            rim_direction: spec.rim.direction().to_array(),
            rim_intensity: spec.rim.clamped_intensity(),
            rim_color: spec.rim.linear_rgb(),
            ambient_scale: (bounce * 3.0).clamp(0.0, 3.0),
            exposure,
            black_background: matches!(
                self.light_preset,
                StudioLightRigPreset::RimDrama | StudioLightRigPreset::CinemaNoir
            ),
        }
    }

    /// Canonical FNV-1a 64-bit hash over ONLY the wired GPU camera and lighting
    /// parameters (`to_camera_override()` + `to_lighting_override()`). Excludes
    /// `live_auto_preview`, turntable flags, and unwired inspection controls so
    /// toggling auto-preview never thrashes renders.
    #[must_use]
    pub fn camera_and_lighting_hash(&self) -> u64 {
        let cam = self.to_camera_override();
        let light = self.to_lighting_override();
        let mut h = FNV_OFFSET_BASIS;
        fnv_u64(&mut h, &[self.lens_preset as u8, self.light_preset as u8]);
        fnv_f32(&mut h, cam.fov_y_deg);
        fnv_f32(&mut h, cam.yaw_deg);
        fnv_f32(&mut h, cam.pitch_deg);
        fnv_f32(&mut h, cam.zoom);
        fnv_f32(&mut h, cam.target_y_bias);
        for v in light.key_direction {
            fnv_f32(&mut h, v);
        }
        fnv_f32(&mut h, light.key_intensity);
        for v in light.key_color {
            fnv_f32(&mut h, v);
        }
        for v in light.fill_direction {
            fnv_f32(&mut h, v);
        }
        fnv_f32(&mut h, light.fill_intensity);
        for v in light.fill_color {
            fnv_f32(&mut h, v);
        }
        for v in light.rim_direction {
            fnv_f32(&mut h, v);
        }
        fnv_f32(&mut h, light.rim_intensity);
        for v in light.rim_color {
            fnv_f32(&mut h, v);
        }
        fnv_f32(&mut h, light.ambient_scale);
        fnv_f32(&mut h, light.exposure);
        fnv_u64(&mut h, &[u8::from(light.black_background)]);
        h
    }

    /// Canonical FNV-1a 64-bit hash over all render-affecting lookdev state.
    /// Deliberately excludes `live_auto_preview` so toggling auto-refresh does
    /// not discard an already-current render.
    #[must_use]
    pub fn render_hash(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        fnv_u64(&mut h, &[self.lens_preset as u8, self.framing as u8]);
        fnv_f32(&mut h, self.f_stop);
        fnv_u64(&mut h, &[self.light_preset as u8]);
        self.lights.hash_into(&mut h);
        fnv_f32(&mut h, self.yaw_deg);
        fnv_f32(&mut h, self.pitch_deg);
        fnv_f32(&mut h, self.zoom);
        fnv_u64(&mut h, &[self.compare_mode as u8]);
        fnv_f32(&mut h, self.split_compare_ratio);
        h
    }

    /// One-line readout of camera optics and lighting rig telemetry.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let cam = self.camera_transform();
        format!(
            "{} · f/{:.1} · vFOV {:.1}° · dist {:.2} m · persp {:.3}× · {} · EV {:+.2} · K:F {:.1}:1",
            self.lens_preset.short_label(),
            cam.f_stop,
            cam.vfov_deg,
            cam.distance_m,
            cam.perspective_distortion_ratio,
            self.light_preset.label(),
            self.lights.exposure_ev,
            self.lights.key_to_fill_ratio(),
        )
    }

    /// Renders the Studio Lookdev controls in `egui`. Returns `true` if any
    /// render-affecting parameter changed (triggering live preview invalidation
    /// / auto-refresh in `PersonaStudioPanel`).
    pub fn draw_ui(&mut self, ui: &mut Ui) -> bool {
        let mut changed = false;

        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.live_auto_preview, "Live auto-preview")
                .on_hover_text(
                    "Automatically invalidate and refresh wired MHR previews (body controls, \
                     skin look, complexion). Lookdev lighting presets re-light the live GPU \
                     Library Portrait directly without thrashing unwired MHR renders.",
                );
            ui.label(
                RichText::new(self.summary_line())
                    .small()
                    .monospace()
                    .color(CHROMA_CYAN_2D),
            );
        });

        ui.separator();
        ui.label(
            RichText::new("Portrait Lens & Framing (35 mm Full Frame)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal_wrapped(|ui| {
            for lens in StudioLensPreset::ALL {
                let selected = self.lens_preset == lens;
                if ui.selectable_label(selected, lens.label()).clicked() && !selected {
                    self.set_lens_preset(lens);
                    changed = true;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            for framing in PortraitFraming::ALL {
                let selected = self.framing == framing;
                if ui.selectable_label(selected, framing.label()).clicked() && !selected {
                    self.framing = framing;
                    changed = true;
                }
            }
            changed |= ui
                .add(egui::Slider::new(&mut self.f_stop, 1.2..=16.0).prefix("f/"))
                .changed();
        });
        let cam = self.camera_transform();
        let far_text = if cam.dof_far_m.is_finite() {
            format!("{:.2} m", cam.dof_far_m)
        } else {
            "∞".to_string()
        };
        ui.label(
            RichText::new(format!(
                "Constant frame {:.2} m · vFOV {:.1}° / hFOV {:.1}° · Pullback {:.2} m · DoF {:.2} m → {} · Fore-to-aft ratio {:.3}×",
                cam.visible_frame_height_m,
                cam.vfov_deg,
                cam.hfov_deg,
                cam.distance_m,
                cam.dof_near_m,
                far_text,
                cam.perspective_distortion_ratio,
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Studio Lighting Rig")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal_wrapped(|ui| {
            for preset in StudioLightRigPreset::ALL {
                let selected = self.light_preset == preset;
                if ui.selectable_label(selected, preset.label()).clicked() && !selected {
                    self.set_light_preset(preset);
                    changed = true;
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.lights.exposure_ev, -3.0..=3.0)
                        .text("Exposure (EV)"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.lights.bounce_fill, 0.0..=1.0).text("Bounce Fill"),
                )
                .changed();
        });

        for (label, light) in [
            ("Key", &mut self.lights.key),
            ("Fill", &mut self.lights.fill),
            ("Rim", &mut self.lights.rim),
        ] {
            ui.horizontal_wrapped(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                ui.painter()
                    .rect_filled(rect, 2.0, kelvin_color32(light.kelvin));
                ui.label(RichText::new(label).strong());
                changed |= ui
                    .add(
                        egui::Slider::new(&mut light.azimuth_deg, -180.0..=180.0)
                            .suffix("°")
                            .text("Az"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut light.elevation_deg, -30.0..=85.0)
                            .suffix("°")
                            .text("El"),
                    )
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut light.intensity, 0.0..=8.0).text("Int"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut light.kelvin, 2000.0..=10_000.0)
                            .suffix(" K")
                            .text("CCT"),
                    )
                    .changed();
            });
        }

        ui.separator();
        ui.label(
            RichText::new("Turntable Orbit & Split Inspection")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.turntable_auto_spin, "Auto-spin");
            ui.add(
                egui::Slider::new(&mut self.turntable_speed_deg_per_sec, -90.0..=90.0)
                    .suffix("°/s")
                    .text("Spin"),
            );
            if ui.button("Reset Orbit").clicked() {
                self.yaw_deg = 0.0;
                self.pitch_deg = 2.0;
                self.zoom = 1.0;
                changed = true;
            }
        });
        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.yaw_deg, -180.0..=180.0)
                        .suffix("°")
                        .text("Yaw"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.pitch_deg, -60.0..=60.0)
                        .suffix("°")
                        .text("Pitch"),
                )
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.zoom, 0.35..=3.0).text("Zoom"))
                .changed();
        });
        ui.horizontal_wrapped(|ui| {
            for mode in CompareViewMode::ALL {
                let selected = self.compare_mode == mode;
                if ui.selectable_label(selected, mode.label()).clicked() && !selected {
                    self.compare_mode = mode;
                    changed = true;
                }
            }
            if self.compare_mode.is_split() {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.split_compare_ratio, 0.0..=1.0).text("Split"),
                    )
                    .changed();
            }
        });

        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_presets_preserve_constant_framing_and_reduce_perspective_distortion() {
        let presets = StudioLensPreset::ALL;
        assert_eq!(presets.len(), 4);

        for framing in PortraitFraming::ALL {
            let target_h = framing.frame_height_m();
            let mut prev_dist = 0.0_f32;
            let mut prev_ratio = f32::INFINITY;
            let mut prev_vfov = f32::INFINITY;

            for preset in presets {
                let dist = preset.pullback_distance_m(target_h);
                let vfov_rad = preset.vfov_deg().to_radians();
                let framed_h = 2.0 * dist * (vfov_rad * 0.5).tan();
                assert!(
                    (framed_h - target_h).abs() < 1e-4,
                    "{preset:?} framed height {framed_h} != {target_h}"
                );
                assert!(dist > prev_dist, "{preset:?} pullback must grow with focal length");
                assert!(
                    preset.vfov_deg() < prev_vfov,
                    "{preset:?} vFOV must narrow with focal length"
                );
                let ratio = preset.perspective_distortion_ratio(dist, PORTRAIT_DEPTH_SPAN_M);
                assert!(ratio > 1.0 && ratio.is_finite());
                assert!(
                    ratio < prev_ratio,
                    "{preset:?} perspective ratio {ratio} must drop below {prev_ratio}"
                );
                prev_dist = dist;
                prev_ratio = ratio;
                prev_vfov = preset.vfov_deg();
            }
        }
    }

    #[test]
    fn all_five_studio_light_presets_produce_normalized_vectors_and_valid_rgb() {
        assert_eq!(StudioLightRigPreset::ALL.len(), 5);
        assert_eq!(
            StudioLightRigPreset::StudioSoftbox.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::StudioNeutral
        );
        assert_eq!(
            StudioLightRigPreset::RembrandtWarm.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::RembrandtWarm
        );
        assert_eq!(
            StudioLightRigPreset::RimDrama.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::RimDrama
        );
        assert_eq!(
            StudioLightRigPreset::DaylightNeutral.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::DaylightSoft
        );
        assert_eq!(
            StudioLightRigPreset::CinemaNoir.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::RimDrama
        );
        for preset in StudioLightRigPreset::ALL {
            let spec = preset.spec();
            let gain = spec.exposure_gain();
            assert!(gain.is_finite() && gain > 0.0, "{preset:?} exposure gain invalid");
            assert!(
                spec.bounce_fill.is_finite() && (0.0..=1.0).contains(&spec.bounce_fill),
                "{preset:?} bounce_fill invalid"
            );
            for &c in &spec.bounce_rgb() {
                assert!(c.is_finite() && (0.0..=1.0).contains(&c));
            }
            for light in [spec.key, spec.fill, spec.rim] {
                let dir = light.direction();
                assert!(dir.is_finite(), "{preset:?} dir not finite");
                assert!(
                    (dir.length() - 1.0).abs() < 1e-5,
                    "{preset:?} dir length {} != 1",
                    dir.length()
                );
                assert!(light.clamped_intensity() >= 0.0);
                for &c in &light.linear_rgb() {
                    assert!(
                        c.is_finite() && (0.0..=1.0).contains(&c),
                        "{preset:?} rgb channel {c} out of range"
                    );
                }
            }
        }
    }

    #[test]
    fn lookdev_hash_changes_on_render_edits_but_not_auto_preview_toggle() {
        let mut rig = StudioLookdevRig::default();
        assert!(rig.live_auto_preview);
        let h0 = rig.render_hash();

        rig.live_auto_preview = false;
        assert_eq!(rig.render_hash(), h0);
        rig.live_auto_preview = true;

        rig.set_lens_preset(StudioLensPreset::Wide35mm);
        let h1 = rig.render_hash();
        assert_ne!(h1, h0);

        rig.set_light_preset(StudioLightRigPreset::RembrandtWarm);
        let h2 = rig.render_hash();
        assert_ne!(h2, h1);

        rig.turntable_auto_spin = true;
        assert!(rig.step_turntable(0.5));
        assert_ne!(rig.render_hash(), h2);

        let json = serde_json::to_string(&rig).expect("lookdev rig serializes");
        let back: StudioLookdevRig = serde_json::from_str(&json).expect("lookdev rig deserializes");
        assert_eq!(back, rig);
    }

    #[test]
    fn camera_and_lighting_overrides_normalize_all_five_presets_and_hash_wired_only() {
        let mut rig = StudioLookdevRig::default();
        let mut seen_hashes = std::collections::BTreeSet::new();
        for preset in StudioLightRigPreset::ALL {
            rig.set_light_preset(preset);
            let light = rig.to_lighting_override();
            assert!(light.exposure.is_finite() && light.exposure > 0.0);
            assert!(light.ambient_scale.is_finite() && light.ambient_scale >= 0.0);
            for (label, dir, intensity, color) in [
                ("key", light.key_direction, light.key_intensity, light.key_color),
                ("fill", light.fill_direction, light.fill_intensity, light.fill_color),
                ("rim", light.rim_direction, light.rim_intensity, light.rim_color),
            ] {
                let v = Vec3::from_array(dir);
                assert!(v.is_finite(), "{preset:?} {label} dir not finite");
                assert!(
                    (v.length() - 1.0).abs() < 1e-5,
                    "{preset:?} {label} dir length {} != 1",
                    v.length()
                );
                assert!(
                    intensity.is_finite() && intensity >= 0.0,
                    "{preset:?} {label} intensity invalid"
                );
                for c in color {
                    assert!(
                        c.is_finite() && (0.0..=1.0).contains(&c),
                        "{preset:?} {label} color {c} out of range"
                    );
                }
            }
            assert!(
                seen_hashes.insert(rig.camera_and_lighting_hash()),
                "{preset:?} must produce a distinct wired camera+lighting hash"
            );
        }
        assert_eq!(seen_hashes.len(), 5);

        rig.set_lens_preset(StudioLensPreset::Wide35mm);
        let cam_35 = rig.to_camera_override();
        let h_35 = rig.camera_and_lighting_hash();
        rig.set_lens_preset(StudioLensPreset::Telephoto135mm);
        let cam_135 = rig.to_camera_override();
        let h_135 = rig.camera_and_lighting_hash();
        assert!((cam_35.fov_y_deg - StudioLensPreset::Wide35mm.vfov_deg()).abs() < 1e-4);
        assert!((cam_135.fov_y_deg - StudioLensPreset::Telephoto135mm.vfov_deg()).abs() < 1e-4);
        assert!(cam_35.fov_y_deg > cam_135.fov_y_deg + 20.0);
        assert_eq!(cam_35.target_y_bias, 0.0);
        assert_ne!(h_35, h_135);

        // Toggling live_auto_preview or changing unwired f_stop/framing must not change wired hash.
        rig.live_auto_preview = false;
        rig.f_stop = 8.0;
        rig.framing = PortraitFraming::FullBody;
        rig.compare_mode = CompareViewMode::SplitScanClay;
        assert_eq!(rig.camera_and_lighting_hash(), h_135);

        // Orbit & light slider edits must change wired hash.
        rig.yaw_deg = 25.0;
        let h_yaw = rig.camera_and_lighting_hash();
        assert_ne!(h_yaw, h_135);
        rig.pitch_deg = -10.0;
        let h_pitch = rig.camera_and_lighting_hash();
        assert_ne!(h_pitch, h_yaw);
        rig.zoom = 1.6;
        let h_zoom = rig.camera_and_lighting_hash();
        assert_ne!(h_zoom, h_pitch);
        rig.lights.key.kelvin = 3200.0;
        assert_ne!(rig.camera_and_lighting_hash(), h_zoom);
    }
}
