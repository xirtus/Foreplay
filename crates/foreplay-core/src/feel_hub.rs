//! Live game-feel tuning hub (`FeelHub`): dials, calibrated presets, applier, A/B slots and
//! changed-only export, all built on the existing `FeelSpec` pipeline
//! (`IrScene::feel_overrides` + invertible `EditorCommand::TuneFeelSpec`).
//!
//! Design rules:
//! - Nothing here mutates a scene directly. Every change is returned as an `EditorCommand`
//!   so the editor's Undo/Redo, the Atlas time-travel recorder and PIE snapshot/restore all
//!   keep working. Stopping PIE restores the pre-play scene, so live tuning never alters
//!   real defaults until the changes are exported and written back on purpose.
//! - Values are per *target* (`player`, `npc`, a node name, ...). A dial `combat.hit_stop_ms`
//!   for target `player` is stored under the scene feel key `player.combat.hit_stop_ms`, so
//!   one character can feel like one game while an NPC feels like another.
//! - Preset numbers come from public documentation and community frame data about how the
//!   referenced games behave. No code or assets from those games are used. Every preset
//!   value carries a [`Confidence`] tag and a short source note; see `docs/FEEL_HUB.md`.

use bevy_ecs::prelude::*;
use foreplay_ir::{EditorCommand, FeelSpecKnob, IrScene};
use std::collections::BTreeMap;

/// The panel tab a dial lives on (mirrors the five-tab layout: four dial tabs + Presets).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum FeelTab {
    Combat,
    Movement,
    Stealth,
    Mount,
}

impl FeelTab {
    pub const ALL: [FeelTab; 4] = [FeelTab::Combat, FeelTab::Movement, FeelTab::Stealth, FeelTab::Mount];

    pub const fn label(self) -> &'static str {
        match self {
            FeelTab::Combat => "Combat",
            FeelTab::Movement => "Movement",
            FeelTab::Stealth => "Stealth",
            FeelTab::Mount => "Mount",
        }
    }
}

/// One tunable game-feel variable with a safe range.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FeelDial {
    /// Dial key without target prefix, e.g. `combat.hit_stop_ms`.
    pub key: &'static str,
    pub tab: FeelTab,
    pub label: &'static str,
    pub unit: &'static str,
    pub min: f64,
    pub max: f64,
    pub default_value: f64,
    pub step: f64,
    /// Where the value is read at runtime (reported in the changed-only export).
    pub read_by: &'static str,
}

impl FeelDial {
    /// Converts this dial into the IR-level `FeelSpecKnob` for one target.
    pub fn to_knob(&self, target: &str) -> FeelSpecKnob {
        FeelSpecKnob {
            key: feel_key(target, self.key),
            intent: self.label.to_string(),
            unit: self.unit.to_string(),
            min: self.min,
            max: self.max,
            default_value: self.default_value,
        }
    }

    pub fn clamp(&self, v: f64) -> f64 {
        if v.is_nan() {
            self.default_value
        } else {
            v.clamp(self.min, self.max)
        }
    }
}

const READ_BY_PROFILE: &str = "crates/foreplay-core/src/feel_hub.rs (GameFeelProfile)";

macro_rules! dial {
    ($key:literal, $tab:ident, $label:literal, $unit:literal, $min:expr, $max:expr, $def:expr, $step:expr) => {
        FeelDial {
            key: $key,
            tab: FeelTab::$tab,
            label: $label,
            unit: $unit,
            min: $min,
            max: $max,
            default_value: $def,
            step: $step,
            read_by: READ_BY_PROFILE,
        }
    };
}

/// The built-in dial set. Ranges are the "safe min/max" a slider can reach; presets are
/// validated against them in tests.
pub const FEEL_DIALS: &[FeelDial] = &[
    // --- Combat ---
    dial!("combat.swing_speed_scale", Combat, "Swing speed", "x", 0.4, 2.5, 1.0, 0.05),
    dial!("combat.hit_stop_ms", Combat, "Hit-stop", "ms", 0.0, 300.0, 60.0, 5.0),
    dial!("combat.attack_recovery_ms", Combat, "Attack recovery", "ms", 0.0, 1500.0, 450.0, 10.0),
    dial!("combat.parry_window_ms", Combat, "Parry window", "ms", 0.0, 500.0, 150.0, 5.0),
    dial!("combat.dodge_iframes_ms", Combat, "Dodge i-frames", "ms", 0.0, 800.0, 400.0, 5.0),
    dial!("combat.dodge_duration_ms", Combat, "Dodge total time", "ms", 100.0, 2000.0, 800.0, 10.0),
    dial!("combat.dodge_distance_m", Combat, "Dodge distance", "m", 0.0, 10.0, 3.5, 0.1),
    dial!("combat.stamina_per_swing", Combat, "Stamina per swing", "pts", 0.0, 60.0, 15.0, 1.0),
    dial!("combat.hit_shake", Combat, "Hit camera shake", "0-1", 0.0, 1.0, 0.25, 0.05),
    dial!("combat.trail_vfx_intensity", Combat, "Blade trail / spark VFX", "x", 0.0, 3.0, 1.0, 0.05),
    // --- Movement & camera ---
    dial!("move.walk_speed_mps", Movement, "Walk speed", "m/s", 0.0, 12.0, 3.0, 0.1),
    dial!("move.run_speed_mps", Movement, "Run speed", "m/s", 0.0, 20.0, 6.0, 0.1),
    dial!("move.accel_mps2", Movement, "Ground acceleration", "m/s²", 1.0, 200.0, 40.0, 1.0),
    dial!("move.air_control", Movement, "Air control", "0-1", 0.0, 1.0, 0.5, 0.05),
    dial!("move.jump_velocity_mps", Movement, "Jump velocity", "m/s", 0.0, 25.0, 7.0, 0.1),
    dial!("move.gravity_mps2", Movement, "Gravity", "m/s²", 1.0, 150.0, 20.0, 0.5),
    dial!("move.coyote_time_s", Movement, "Coyote time", "s", 0.0, 0.5, 0.1, 0.01),
    dial!("move.turn_rate_dps", Movement, "Turn rate", "deg/s", 45.0, 1440.0, 720.0, 5.0),
    dial!("camera.distance_m", Movement, "Camera distance", "m", 0.5, 15.0, 4.5, 0.1),
    dial!("camera.fov_deg", Movement, "Camera FOV", "deg", 30.0, 110.0, 70.0, 1.0),
    // --- Stealth ---
    dial!("stealth.detection_time_s", Stealth, "Guard detection time", "s", 0.1, 10.0, 1.5, 0.05),
    dial!("stealth.shadow_visibility", Stealth, "Visibility in shadow", "0-1", 0.0, 1.0, 0.4, 0.05),
    dial!("stealth.sound_radius_m", Stealth, "Footstep sound radius", "m", 0.0, 30.0, 8.0, 0.5),
    dial!("stealth.hunt_duration_s", Stealth, "Hunt duration", "s", 0.0, 120.0, 20.0, 1.0),
    dial!("stealth.vision_cone_deg", Stealth, "Guard vision cone", "deg", 20.0, 180.0, 90.0, 1.0),
    dial!("stealth.vision_range_m", Stealth, "Guard vision range", "m", 2.0, 60.0, 20.0, 0.5),
    // --- Mount ---
    dial!("mount.gallop_speed_mps", Mount, "Gallop speed", "m/s", 0.0, 30.0, 13.0, 0.1),
    dial!("mount.accel_mps2", Mount, "Mount acceleration", "m/s²", 0.5, 40.0, 8.0, 0.5),
    dial!("mount.turn_rate_dps", Mount, "Mount turn rate", "deg/s", 30.0, 540.0, 180.0, 5.0),
    dial!("mount.swing_speed_scale", Mount, "Mounted swing speed", "x", 0.4, 2.5, 1.0, 0.05),
];

/// Looks up a built-in dial by its unprefixed key.
pub fn find_dial(key: &str) -> Option<&'static FeelDial> {
    FEEL_DIALS.iter().find(|d| d.key == key)
}

/// Builds the scene feel key for a target, e.g. `feel_key("player", "combat.hit_stop_ms")`.
pub fn feel_key(target: &str, dial_key: &str) -> String {
    format!("{target}.{dial_key}")
}

/// Splits a scene feel key into `(target, dial)` when it names a built-in dial.
pub fn split_feel_key(full_key: &str) -> Option<(&str, &'static FeelDial)> {
    FEEL_DIALS.iter().find_map(|d| {
        let target = full_key.strip_suffix(d.key)?.strip_suffix('.')?;
        (!target.is_empty()).then_some((target, d))
    })
}

/// All knobs for one target, ready for `FeelSpecValidator` or the Three.js DevHUD codegen.
pub fn knobs_for_target(target: &str) -> Vec<FeelSpecKnob> {
    FEEL_DIALS.iter().map(|d| d.to_knob(target)).collect()
}

/// How a preset number was obtained.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Confidence {
    /// Read from the game's own published source code or official material.
    Documented,
    /// Community frame data / measurements (wikis, frame counts), converted to our units.
    Measured,
    /// A feel approximation chosen to match the referenced style; not a measured number.
    Estimated,
}

impl Confidence {
    pub const fn label(self) -> &'static str {
        match self {
            Confidence::Documented => "documented",
            Confidence::Measured => "measured",
            Confidence::Estimated => "estimated",
        }
    }
}

/// One calibrated value inside a preset.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PresetValue {
    pub dial: &'static str,
    pub value: f64,
    pub confidence: Confidence,
    pub source: &'static str,
}

/// A named feel preset. Applying it only touches the dials it lists, so a movement preset can
/// be layered over a combat preset.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FeelPreset {
    pub id: &'static str,
    pub name: &'static str,
    /// The game or genre this preset is calibrated against.
    pub reference: &'static str,
    pub blurb: &'static str,
    pub values: &'static [PresetValue],
}

macro_rules! pv {
    ($dial:literal, $v:expr, $c:ident, $src:literal) => {
        PresetValue {
            dial: $dial,
            value: $v,
            confidence: Confidence::$c,
            source: $src,
        }
    };
}

// Frame-count conversions used below: 30 fps baseline => 1 frame = 33.33 ms.

/// The built-in preset library.
pub const FEEL_PRESETS: &[FeelPreset] = &[
    FeelPreset {
        id: "snappy_souls",
        name: "Snappy Souls",
        reference: "Elden Ring (light/medium equip load)",
        blurb: "Quick roll with a generous i-frame window, short hit-stop, committed swings.",
        values: &[
            pv!("combat.dodge_iframes_ms", 466.7, Measured, "eldenring.wiki.gg I-Frame: roll 14 i-frames @30fps (light/medium load)"),
            pv!("combat.dodge_duration_ms", 800.0, Estimated, "feel approximation for this style"),
            pv!("combat.dodge_distance_m", 3.0, Estimated, "feel approximation for this style"),
            pv!("combat.hit_stop_ms", 50.0, Estimated, "feel approximation for this style"),
            pv!("combat.swing_speed_scale", 1.0, Estimated, "feel approximation for this style"),
            pv!("combat.attack_recovery_ms", 500.0, Estimated, "feel approximation for this style"),
            pv!("combat.parry_window_ms", 150.0, Estimated, "feel approximation for this style"),
            pv!("combat.stamina_per_swing", 18.0, Estimated, "feel approximation for this style"),
            pv!("camera.distance_m", 4.5, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "classic_souls_mid_roll",
        name: "Classic Souls (mid roll)",
        reference: "Dark Souls (2011), 33-50% equip load",
        blurb: "Shorter i-frames than modern souls games and a longer roll you have to commit to.",
        values: &[
            pv!("combat.dodge_iframes_ms", 366.7, Measured, "darksouls.fandom.com Rolling: all rolls 11 i-frames @30fps"),
            pv!("combat.dodge_duration_ms", 1066.7, Measured, "darksouls.fandom.com Rolling: mid roll 31-33 frames total @30fps"),
            pv!("combat.hit_stop_ms", 60.0, Estimated, "feel approximation for this style"),
            pv!("combat.attack_recovery_ms", 600.0, Estimated, "feel approximation for this style"),
            pv!("combat.stamina_per_swing", 20.0, Estimated, "feel approximation for this style"),
            pv!("move.run_speed_mps", 5.0, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "heavyweight",
        name: "Heavyweight",
        reference: "Dark Souls fat roll + Monster Hunter World hitstop",
        blurb: "Slow, heavy swings with big hit-stop and a long, punishing roll.",
        values: &[
            pv!("combat.dodge_iframes_ms", 366.7, Measured, "darksouls.fandom.com Rolling: all rolls 11 i-frames @30fps"),
            pv!("combat.dodge_duration_ms", 1566.7, Measured, "darksouls.fandom.com Rolling: fat roll 46-48 frames total @30fps"),
            pv!("combat.dodge_distance_m", 2.0, Estimated, "feel approximation for this style"),
            pv!("combat.hit_stop_ms", 200.0, Measured, "GamesRadar (Wilds beta hitstop analysis): MH World Switch Axe overhead ~0.2 s"),
            pv!("combat.swing_speed_scale", 0.7, Estimated, "feel approximation for this style"),
            pv!("combat.attack_recovery_ms", 900.0, Estimated, "feel approximation for this style"),
            pv!("combat.hit_shake", 0.6, Estimated, "feel approximation for this style"),
            pv!("combat.stamina_per_swing", 30.0, Estimated, "feel approximation for this style"),
            pv!("move.run_speed_mps", 4.5, Estimated, "feel approximation for this style"),
            pv!("move.turn_rate_dps", 360.0, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "hack_and_slash",
        name: "Hack and Slash",
        reference: "Character-action genre (fast combo games)",
        blurb: "Fast swings, tiny hit-stop, short recovery and lots of trail VFX.",
        values: &[
            pv!("combat.swing_speed_scale", 1.6, Estimated, "feel approximation for this style"),
            pv!("combat.hit_stop_ms", 35.0, Estimated, "feel approximation for this style"),
            pv!("combat.attack_recovery_ms", 180.0, Estimated, "feel approximation for this style"),
            pv!("combat.dodge_iframes_ms", 300.0, Estimated, "feel approximation for this style"),
            pv!("combat.dodge_duration_ms", 450.0, Estimated, "feel approximation for this style"),
            pv!("combat.stamina_per_swing", 0.0, Estimated, "feel approximation for this style"),
            pv!("combat.trail_vfx_intensity", 2.2, Estimated, "feel approximation for this style"),
            pv!("move.run_speed_mps", 8.0, Estimated, "feel approximation for this style"),
            pv!("move.turn_rate_dps", 1080.0, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "sekiro_duel",
        name: "Sekiro Duel",
        reference: "Sekiro: Shadows Die Twice",
        blurb: "Parry-first dueling: a 0.2 s deflect window, quick swings, no stamina cost.",
        values: &[
            pv!("combat.parry_window_ms", 200.0, Measured, "Sekiro Fextralife wiki Deflection: 12 frames (0.2 s) default window"),
            pv!("combat.swing_speed_scale", 1.25, Estimated, "feel approximation for this style"),
            pv!("combat.hit_stop_ms", 70.0, Estimated, "feel approximation for this style"),
            pv!("combat.attack_recovery_ms", 300.0, Estimated, "feel approximation for this style"),
            pv!("combat.dodge_iframes_ms", 250.0, Estimated, "feel approximation for this style"),
            pv!("combat.dodge_duration_ms", 500.0, Estimated, "feel approximation for this style"),
            pv!("combat.stamina_per_swing", 0.0, Estimated, "feel approximation for this style"),
            pv!("combat.trail_vfx_intensity", 1.4, Estimated, "feel approximation for this style"),
            pv!("move.jump_velocity_mps", 8.5, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "cinematic_close",
        name: "Cinematic Close",
        reference: "Over-the-shoulder cinematic action style",
        blurb: "Tight camera, narrow FOV, long hit-stop and strong shake on every hit.",
        values: &[
            pv!("camera.distance_m", 2.2, Estimated, "feel approximation for this style"),
            pv!("camera.fov_deg", 55.0, Estimated, "feel approximation for this style"),
            pv!("combat.hit_stop_ms", 120.0, Estimated, "feel approximation for this style"),
            pv!("combat.hit_shake", 0.7, Estimated, "feel approximation for this style"),
            pv!("combat.swing_speed_scale", 0.9, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "no_hitstop",
        name: "Flowing (no hit-stop)",
        reference: "Monster Hunter Wilds beta",
        blurb: "Zero hit-stop, for A/B comparison against any heavy preset.",
        values: &[pv!("combat.hit_stop_ms", 0.0, Measured, "GamesRadar (Wilds beta hitstop analysis): Wilds beta overhead had no hitstop")],
    },
    FeelPreset {
        id: "precision_platformer",
        name: "Precision Platformer",
        reference: "Celeste (2018)",
        blurb: "Very fast acceleration, 0.1 s coyote time, short dash. Converted at 8 px = 1 m.",
        values: &[
            pv!("move.run_speed_mps", 11.25, Documented, "NoelFB/Celeste Player.cs (MIT): MaxRun 90 px/s"),
            pv!("move.accel_mps2", 125.0, Documented, "NoelFB/Celeste Player.cs (MIT): RunAccel 1000 px/s²"),
            pv!("move.air_control", 0.65, Documented, "NoelFB/Celeste Player.cs (MIT): AirMult 0.65"),
            pv!("move.gravity_mps2", 112.5, Documented, "NoelFB/Celeste Player.cs (MIT): Gravity 900 px/s²"),
            pv!("move.jump_velocity_mps", 13.125, Documented, "NoelFB/Celeste Player.cs (MIT): JumpSpeed 105 px/s"),
            pv!("move.coyote_time_s", 0.1, Documented, "NoelFB/Celeste Player.cs (MIT): JumpGraceTime 0.1 s"),
            pv!("combat.dodge_duration_ms", 150.0, Documented, "NoelFB/Celeste Player.cs (MIT): DashTime 0.15 s"),
            pv!("combat.dodge_distance_m", 4.5, Documented, "NoelFB/Celeste Player.cs (MIT): DashSpeed 240 px/s x 0.15 s"),
        ],
    },
    FeelPreset {
        id: "patient_stealth",
        name: "Patient Stealth",
        reference: "Slow-burn stealth genre",
        blurb: "Guards notice slowly, shadows hide you well, and searches last 30 s.",
        values: &[
            pv!("stealth.detection_time_s", 3.0, Estimated, "feel approximation for this style"),
            pv!("stealth.shadow_visibility", 0.2, Estimated, "feel approximation for this style"),
            pv!("stealth.sound_radius_m", 6.0, Estimated, "feel approximation for this style"),
            pv!("stealth.hunt_duration_s", 30.0, Estimated, "feel approximation for this style"),
            pv!("stealth.vision_cone_deg", 70.0, Estimated, "feel approximation for this style"),
            pv!("stealth.vision_range_m", 18.0, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "arcade_stealth",
        name: "Arcade Stealth",
        reference: "Action-stealth genre",
        blurb: "Guards react fast but give up after 10 s, so getting spotted is cheap.",
        values: &[
            pv!("stealth.detection_time_s", 0.8, Estimated, "feel approximation for this style"),
            pv!("stealth.shadow_visibility", 0.5, Estimated, "feel approximation for this style"),
            pv!("stealth.sound_radius_m", 10.0, Estimated, "feel approximation for this style"),
            pv!("stealth.hunt_duration_s", 10.0, Estimated, "feel approximation for this style"),
            pv!("stealth.vision_cone_deg", 100.0, Estimated, "feel approximation for this style"),
        ],
    },
    FeelPreset {
        id: "open_world_horse",
        name: "Open-World Horse",
        reference: "Open-world mounted travel genre",
        blurb: "Fast gallop with a wide, weighty turn and slower mounted swings.",
        values: &[
            pv!("mount.gallop_speed_mps", 16.0, Estimated, "feel approximation for this style"),
            pv!("mount.accel_mps2", 6.0, Estimated, "feel approximation for this style"),
            pv!("mount.turn_rate_dps", 120.0, Estimated, "feel approximation for this style"),
            pv!("mount.swing_speed_scale", 0.85, Estimated, "feel approximation for this style"),
        ],
    },
];

/// Looks up a built-in preset by id.
pub fn find_preset(id: &str) -> Option<&'static FeelPreset> {
    FEEL_PRESETS.iter().find(|p| p.id == id)
}

/// Effective value of a dial for a target: the scene override if present, else the dial default.
pub fn effective_value(scene: &IrScene, target: &str, dial: &FeelDial) -> f64 {
    scene
        .feel_overrides
        .get(&feel_key(target, dial.key))
        .copied()
        .unwrap_or(dial.default_value)
}

/// Builds a single clamped `TuneFeelSpec` command for one dial.
pub fn tune_command(scene: &IrScene, target: &str, dial: &FeelDial, value: f64) -> EditorCommand {
    let key = feel_key(target, dial.key);
    EditorCommand::TuneFeelSpec {
        old_value: scene.feel_overrides.get(&key).copied(),
        new_value: Some(dial.clamp(value)),
        key,
    }
}

/// Builds one undoable batch that applies a preset to a target. Unknown dials are skipped.
pub fn preset_command(scene: &IrScene, target: &str, preset: &FeelPreset) -> EditorCommand {
    let commands = preset
        .values
        .iter()
        .filter_map(|pv| find_dial(pv.dial).map(|d| tune_command(scene, target, d, pv.value)))
        .collect();
    EditorCommand::Batch {
        label: format!("Feel preset '{}' -> {target}", preset.name),
        commands,
    }
}

/// A/B comparison slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FeelSlot {
    A,
    B,
}

/// One row of the changed-only export.
#[derive(Clone, PartialEq, Debug)]
pub struct FeelChange {
    pub target: String,
    pub dial: &'static str,
    pub unit: &'static str,
    pub before: f64,
    pub after: f64,
    pub read_by: &'static str,
}

/// The applier: remembers the originals it saw when tuning began, holds A/B slots and
/// produces reset / recall / export data. It never writes to the scene itself.
#[derive(Clone, Debug, Default)]
pub struct FeelTuner {
    /// Original raw override per full feel key (`None` = no override, dial default applies).
    baseline: BTreeMap<String, Option<f64>>,
    slot_a: Option<BTreeMap<String, Option<f64>>>,
    slot_b: Option<BTreeMap<String, Option<f64>>>,
    targets: Vec<String>,
}

impl FeelTuner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the originals for every built-in dial of `target` (only the first time a target
    /// is seen, so later tuning never overwrites the true originals).
    pub fn track_target(&mut self, scene: &IrScene, target: &str) {
        if self.targets.iter().any(|t| t == target) {
            return;
        }
        self.targets.push(target.to_string());
        for dial in FEEL_DIALS {
            let key = feel_key(target, dial.key);
            let raw = scene.feel_overrides.get(&key).copied();
            self.baseline.entry(key).or_insert(raw);
        }
    }

    pub fn targets(&self) -> &[String] {
        &self.targets
    }

    fn snapshot(&self, scene: &IrScene) -> BTreeMap<String, Option<f64>> {
        self.baseline
            .keys()
            .map(|k| (k.clone(), scene.feel_overrides.get(k).copied()))
            .collect()
    }

    fn restore_command(&self, scene: &IrScene, wanted: &BTreeMap<String, Option<f64>>, label: &str) -> EditorCommand {
        let commands = wanted
            .iter()
            .filter_map(|(k, &want)| {
                let now = scene.feel_overrides.get(k).copied();
                (now != want).then(|| EditorCommand::TuneFeelSpec {
                    key: k.clone(),
                    old_value: now,
                    new_value: want,
                })
            })
            .collect();
        EditorCommand::Batch {
            label: label.to_string(),
            commands,
        }
    }

    /// Saves the current values of all tracked dials into slot A or B.
    pub fn save_slot(&mut self, scene: &IrScene, slot: FeelSlot) {
        let snap = self.snapshot(scene);
        match slot {
            FeelSlot::A => self.slot_a = Some(snap),
            FeelSlot::B => self.slot_b = Some(snap),
        }
    }

    pub fn has_slot(&self, slot: FeelSlot) -> bool {
        match slot {
            FeelSlot::A => self.slot_a.is_some(),
            FeelSlot::B => self.slot_b.is_some(),
        }
    }

    /// Command that switches the scene to a saved slot (for mid-fight A/B toggling).
    pub fn recall_slot_command(&self, scene: &IrScene, slot: FeelSlot) -> Option<EditorCommand> {
        let saved = match slot {
            FeelSlot::A => self.slot_a.as_ref()?,
            FeelSlot::B => self.slot_b.as_ref()?,
        };
        Some(self.restore_command(scene, saved, &format!("Feel A/B -> {slot:?}")))
    }

    /// Command that restores every tracked dial to the originals.
    pub fn reset_command(&self, scene: &IrScene) -> EditorCommand {
        self.restore_command(scene, &self.baseline, "Feel reset to originals")
    }

    /// Lists only the dials whose effective value differs from the originals.
    pub fn changed(&self, scene: &IrScene) -> Vec<FeelChange> {
        self.baseline
            .iter()
            .filter_map(|(k, &orig)| {
                let (target, dial) = split_feel_key(k)?;
                let before = orig.unwrap_or(dial.default_value);
                let after = scene.feel_overrides.get(k).copied().unwrap_or(dial.default_value);
                ((after - before).abs() > 1e-9).then(|| FeelChange {
                    target: target.to_string(),
                    dial: dial.key,
                    unit: dial.unit,
                    before,
                    after,
                    read_by: dial.read_by,
                })
            })
            .collect()
    }

    /// Changed-only export, formatted so it can be pasted straight to a person or an AI to
    /// update the real defaults. Each line carries the feel key, before/after and where it
    /// is stored and read.
    pub fn export_changed(&self, scene: &IrScene) -> String {
        let changes = self.changed(scene);
        if changes.is_empty() {
            return "# Foreplay Feel Hub export: no changes from the originals.\n".to_string();
        }
        let mut out = format!(
            "# Foreplay Feel Hub export: {} changed value(s) in scene '{}'\n\
             # Stored as IrScene.feel_overrides (.fscn [feel_spec] lines); read by the file noted.\n",
            changes.len(),
            scene.name
        );
        for c in &changes {
            out.push_str(&format!(
                "{}.{} = {} {}  # was {} | read by {}\n",
                c.target,
                c.dial,
                fmt_num(c.after),
                c.unit,
                fmt_num(c.before),
                c.read_by
            ));
        }
        out
    }
}

fn fmt_num(v: f64) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Typed, per-target view of all dials, used by gameplay code.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct GameFeelProfile {
    pub swing_speed_scale: f32,
    pub hit_stop_s: f32,
    pub attack_recovery_s: f32,
    pub parry_window_s: f32,
    pub dodge_iframes_s: f32,
    pub dodge_duration_s: f32,
    pub dodge_distance_m: f32,
    pub stamina_per_swing: f32,
    pub hit_shake: f32,
    pub trail_vfx_intensity: f32,
    pub walk_speed_mps: f32,
    pub run_speed_mps: f32,
    pub accel_mps2: f32,
    pub air_control: f32,
    pub jump_velocity_mps: f32,
    pub gravity_mps2: f32,
    pub coyote_time_s: f32,
    pub turn_rate_dps: f32,
    pub camera_distance_m: f32,
    pub camera_fov_deg: f32,
    pub detection_time_s: f32,
    pub shadow_visibility: f32,
    pub sound_radius_m: f32,
    pub hunt_duration_s: f32,
    pub vision_cone_deg: f32,
    pub vision_range_m: f32,
    pub gallop_speed_mps: f32,
    pub mount_accel_mps2: f32,
    pub mount_turn_rate_dps: f32,
    pub mounted_swing_speed_scale: f32,
}

impl GameFeelProfile {
    /// Reads every dial for `target` from the scene (falling back to dial defaults) and clamps
    /// to the safe range, so a hand-edited `.fscn` can never push gameplay out of bounds.
    pub fn from_scene(scene: &IrScene, target: &str) -> Self {
        let get = |key: &str| -> f32 {
            let dial = find_dial(key).expect("built-in dial");
            dial.clamp(effective_value(scene, target, dial)) as f32
        };
        let ms = |key: &str| get(key) / 1000.0;
        Self {
            swing_speed_scale: get("combat.swing_speed_scale"),
            hit_stop_s: ms("combat.hit_stop_ms"),
            attack_recovery_s: ms("combat.attack_recovery_ms"),
            parry_window_s: ms("combat.parry_window_ms"),
            dodge_iframes_s: ms("combat.dodge_iframes_ms"),
            dodge_duration_s: ms("combat.dodge_duration_ms"),
            dodge_distance_m: get("combat.dodge_distance_m"),
            stamina_per_swing: get("combat.stamina_per_swing"),
            hit_shake: get("combat.hit_shake"),
            trail_vfx_intensity: get("combat.trail_vfx_intensity"),
            walk_speed_mps: get("move.walk_speed_mps"),
            run_speed_mps: get("move.run_speed_mps"),
            accel_mps2: get("move.accel_mps2"),
            air_control: get("move.air_control"),
            jump_velocity_mps: get("move.jump_velocity_mps"),
            gravity_mps2: get("move.gravity_mps2"),
            coyote_time_s: get("move.coyote_time_s"),
            turn_rate_dps: get("move.turn_rate_dps"),
            camera_distance_m: get("camera.distance_m"),
            camera_fov_deg: get("camera.fov_deg"),
            detection_time_s: get("stealth.detection_time_s"),
            shadow_visibility: get("stealth.shadow_visibility"),
            sound_radius_m: get("stealth.sound_radius_m"),
            hunt_duration_s: get("stealth.hunt_duration_s"),
            vision_cone_deg: get("stealth.vision_cone_deg"),
            vision_range_m: get("stealth.vision_range_m"),
            gallop_speed_mps: get("mount.gallop_speed_mps"),
            mount_accel_mps2: get("mount.accel_mps2"),
            mount_turn_rate_dps: get("mount.turn_rate_dps"),
            mounted_swing_speed_scale: get("mount.swing_speed_scale"),
        }
    }

    /// Scales an authored animation length by swing speed (`base / scale`).
    pub fn swing_duration_s(&self, base_s: f32) -> f32 {
        base_s / self.swing_speed_scale.max(0.01)
    }

    /// True while a dodge that started `elapsed_s` ago is still invulnerable.
    pub fn in_dodge_iframes(&self, elapsed_s: f32) -> bool {
        (0.0..self.dodge_iframes_s).contains(&elapsed_s)
    }

    /// True when a block pressed `lead_s` before the hit lands inside the parry window.
    pub fn in_parry_window(&self, lead_s: f32) -> bool {
        (0.0..=self.parry_window_s).contains(&lead_s)
    }

    /// Seconds a guard needs to spot the player, scaled up in shadow.
    pub fn time_to_detect_s(&self, in_shadow: bool) -> f32 {
        if in_shadow {
            self.detection_time_s / self.shadow_visibility.max(0.05)
        } else {
            self.detection_time_s
        }
    }
}

/// Marks an entity (player, NPC, ...) as reading its feel from a target's dials.
#[derive(Component, Clone, PartialEq, Eq, Debug)]
pub struct FeelTarget(pub String);

/// The resolved profile for an entity, refreshed by [`sync_feel_profiles`].
#[derive(Component, Clone, Copy, PartialEq, Debug)]
pub struct ActiveFeelProfile(pub GameFeelProfile);

/// Copies the current dial values into every entity tagged with [`FeelTarget`]. Call once per
/// tick after commands apply, so slider moves and preset switches take effect the same frame.
pub fn sync_feel_profiles(world: &mut World, scene: &IrScene) {
    let mut cache: BTreeMap<String, GameFeelProfile> = BTreeMap::new();
    let mut query = world.query::<(Entity, &FeelTarget)>();
    let pairs: Vec<(Entity, String)> = query.iter(world).map(|(e, t)| (e, t.0.clone())).collect();
    for (entity, target) in pairs {
        let profile = *cache
            .entry(target.clone())
            .or_insert_with(|| GameFeelProfile::from_scene(scene, &target));
        world.entity_mut(entity).insert(ActiveFeelProfile(profile));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(scene: &mut IrScene, cmd: &EditorCommand) {
        cmd.apply(scene).expect("command applies");
    }

    #[test]
    fn dial_keys_unique_and_defaults_in_range() {
        let mut seen = std::collections::BTreeSet::new();
        for d in FEEL_DIALS {
            assert!(seen.insert(d.key), "duplicate dial {}", d.key);
            assert!(d.min < d.max, "{}", d.key);
            assert!((d.min..=d.max).contains(&d.default_value), "{} default out of range", d.key);
            assert!(d.step > 0.0);
        }
    }

    #[test]
    fn every_preset_value_names_a_dial_and_is_in_range() {
        let mut ids = std::collections::BTreeSet::new();
        for p in FEEL_PRESETS {
            assert!(ids.insert(p.id), "duplicate preset {}", p.id);
            assert!(!p.values.is_empty());
            for v in p.values {
                let dial = find_dial(v.dial).unwrap_or_else(|| panic!("{} names unknown dial {}", p.id, v.dial));
                assert!((dial.min..=dial.max).contains(&v.value), "{}:{} = {} out of range", p.id, v.dial, v.value);
                assert!(!v.source.is_empty());
            }
        }
    }

    #[test]
    fn feel_key_round_trips() {
        let key = feel_key("npc.guard", "combat.hit_stop_ms");
        let (target, dial) = split_feel_key(&key).unwrap();
        assert_eq!(target, "npc.guard");
        assert_eq!(dial.key, "combat.hit_stop_ms");
        assert!(split_feel_key("skate_speed").is_none());
    }

    #[test]
    fn preset_switches_one_target_and_undoes_cleanly() {
        let mut scene = IrScene::new("Arena");
        let before = scene.clone();
        let cmd = preset_command(&scene, "player", find_preset("sekiro_duel").unwrap());
        apply(&mut scene, &cmd);
        let player = GameFeelProfile::from_scene(&scene, "player");
        let npc = GameFeelProfile::from_scene(&scene, "npc");
        assert!((player.parry_window_s - 0.2).abs() < 1e-6);
        assert!((npc.parry_window_s - 0.15).abs() < 1e-6, "npc keeps defaults");
        apply(&mut scene, &cmd.inverse());
        assert_eq!(scene, before);
    }

    #[test]
    fn changed_only_export_reset_and_ab() {
        let mut scene = IrScene::new("Arena");
        scene.feel_overrides.insert("skate_speed".into(), 18.0);
        let mut tuner = FeelTuner::new();
        tuner.track_target(&scene, "player");
        assert!(tuner.changed(&scene).is_empty());

        // Overshoot then walk back, the way you would on a slider.
        let hs = find_dial("combat.hit_stop_ms").unwrap();
        let cmd = tune_command(&scene, "player", hs, 9999.0);
        apply(&mut scene, &cmd);
        assert_eq!(scene.feel_overrides["player.combat.hit_stop_ms"], 300.0, "clamped");
        let cmd = tune_command(&scene, "player", hs, 90.0);
        apply(&mut scene, &cmd);
        tuner.save_slot(&scene, FeelSlot::A);

        let cmd = preset_command(&scene, "player", find_preset("heavyweight").unwrap());
        apply(&mut scene, &cmd);
        tuner.save_slot(&scene, FeelSlot::B);

        let changes = tuner.changed(&scene);
        assert!(changes.iter().any(|c| c.dial == "combat.hit_stop_ms" && c.before == 60.0 && c.after == 200.0));
        let text = tuner.export_changed(&scene);
        assert!(text.contains("player.combat.hit_stop_ms = 200 ms  # was 60"));
        assert!(!text.contains("skate_speed"), "unrelated knobs stay out");

        // A/B toggle mid-fight.
        let cmd = tuner.recall_slot_command(&scene, FeelSlot::A).unwrap();
        apply(&mut scene, &cmd);
        assert_eq!(scene.feel_overrides["player.combat.hit_stop_ms"], 90.0);
        assert!(!scene.feel_overrides.contains_key("player.combat.swing_speed_scale"));
        let cmd = tuner.recall_slot_command(&scene, FeelSlot::B).unwrap();
        apply(&mut scene, &cmd);
        assert_eq!(scene.feel_overrides["player.combat.swing_speed_scale"], 0.7);

        // Reset restores originals exactly, including "no override".
        let cmd = tuner.reset_command(&scene);
        apply(&mut scene, &cmd);
        assert!(tuner.changed(&scene).is_empty());
        assert_eq!(scene.feel_overrides.len(), 1);
        assert_eq!(scene.feel_overrides["skate_speed"], 18.0);
    }

    #[test]
    fn profile_clamps_hand_edited_values_and_helpers_work() {
        let mut scene = IrScene::new("Arena");
        scene.feel_overrides.insert("player.combat.swing_speed_scale".into(), 50.0);
        scene.feel_overrides.insert("player.combat.dodge_iframes_ms".into(), 400.0);
        let p = GameFeelProfile::from_scene(&scene, "player");
        assert_eq!(p.swing_speed_scale, 2.5);
        assert!((p.swing_duration_s(1.0) - 0.4).abs() < 1e-6);
        assert!(p.in_dodge_iframes(0.39) && !p.in_dodge_iframes(0.41));
        assert!(p.time_to_detect_s(true) > p.time_to_detect_s(false));
    }

    #[test]
    fn sync_writes_profiles_onto_entities() {
        let mut scene = IrScene::new("Arena");
        let cmd = preset_command(&scene, "npc", find_preset("heavyweight").unwrap());
        apply(&mut scene, &cmd);
        let mut world = World::new();
        let player = world.spawn(FeelTarget("player".into())).id();
        let npc = world.spawn(FeelTarget("npc".into())).id();
        sync_feel_profiles(&mut world, &scene);
        let p = world.get::<ActiveFeelProfile>(player).unwrap().0;
        let n = world.get::<ActiveFeelProfile>(npc).unwrap().0;
        assert!((p.hit_stop_s - 0.06).abs() < 1e-6);
        assert!((n.hit_stop_s - 0.2).abs() < 1e-6);
    }
}
