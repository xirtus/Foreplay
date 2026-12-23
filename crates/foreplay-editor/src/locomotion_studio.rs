//! Mannequins, Cross-Rig Retargeting, Procedural Wardrobe & 2D Locomotion Studio (`foreplay-editor`, GPL-3.0-only).
//!
//! Provides [`LocomotionStudioState`], hosted inside [`crate::toolkit_inspectors::UniversalToolkitPanel`]
//! as the 5th Studio Toolkit tab (`ToolkitTab::MannequinsAndLocomotion`).
//!
//! Strictly follows the Single Source of Truth rule: every preset switch, bind-stance toggle,
//! wardrobe swatch, 2D BlendSpace XY drag, feather slider, and Clip Crafter rotary knob emits
//! mathematically invertible [`EditorCommand`]s onto [`IrScene`].

use std::collections::BTreeMap;

use egui::{
    Align2, Color32, FontId, Pos2, Rect, Response, RichText, Sense, Stroke, StrokeKind, Ui, Vec2,
};
use foreplay_ir::{EditorCommand, FeelSpecKnob, IrNode, IrScene, IrValue, NodeId};

use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM,
    STUDIO_OBSIDIAN_BORDER, STUDIO_OBSIDIAN_CANVAS, STUDIO_OBSIDIAN_PANEL,
    STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};
use crate::widgets::rotary_arc_knob_f64;

/// Supported cross-rig skeleton dialects for standard heroes and retarget hubs.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum RigDialect {
    #[default]
    Ue5_25,
    Mixamo54,
    Anima44,
    MhxDaz,
    RigifyDef,
}

impl RigDialect {
    /// Ordered list of all 5 supported skeleton dialects.
    pub const ALL: [Self; 5] = [
        Self::Ue5_25,
        Self::Mixamo54,
        Self::Anima44,
        Self::MhxDaz,
        Self::RigifyDef,
    ];

    /// Canonical identifier stored on `IrNode` properties.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Ue5_25 => "ue5_25",
            Self::Mixamo54 => "mixamo_54",
            Self::Anima44 => "anima_44",
            Self::MhxDaz => "mhx_daz",
            Self::RigifyDef => "rigify_def",
        }
    }

    /// Display badge label.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Ue5_25 => "UE5-25",
            Self::Mixamo54 => "Mixamo-54",
            Self::Anima44 => "Anima-44",
            Self::MhxDaz => "MHX-Daz",
            Self::RigifyDef => "Rigify-DEF",
        }
    }

    /// Bone count / topology hint shown beside the dialect badge.
    #[must_use]
    pub const fn topology_summary(self) -> &'static str {
        match self {
            Self::Ue5_25 => "25 core UE5 mannequin bones",
            Self::Mixamo54 => "54 Mixamo bones + 30 finger joints",
            Self::Anima44 => "44 Anima crowd-optimized joints",
            Self::MhxDaz => "MHX/Daz anatomical spine + twist",
            Self::RigifyDef => "Blender Rigify DEF-deformation hierarchy",
        }
    }

    /// Accent color for the dialect badge.
    #[must_use]
    pub const fn accent_color(self) -> Color32 {
        match self {
            Self::Ue5_25 => CHROMA_CYAN_2D,
            Self::Mixamo54 => CHROMA_VIOLET_ANIM,
            Self::Anima44 => CHROMA_EMERALD_THREEJS,
            Self::MhxDaz => CHROMA_MAGENTA_AI,
            Self::RigifyDef => CHROMA_AMBER_AUDIO,
        }
    }

    /// Parses a rig dialect identifier or badge string.
    #[must_use]
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ue5_25" | "ue5-25" => Some(Self::Ue5_25),
            "mixamo_54" | "mixamo-54" => Some(Self::Mixamo54),
            "anima_44" | "anima-44" => Some(Self::Anima44),
            "mhx_daz" | "mhx-daz" => Some(Self::MhxDaz),
            "rigify_def" | "rigify-def" => Some(Self::RigifyDef),
            _ => None,
        }
    }
}

/// Bind stance pose used for cross-rig rest alignment.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum BindStance {
    TPose,
    #[default]
    APose,
}

impl BindStance {
    /// Canonical label stored in `bind_stance`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TPose => "T-Pose",
            Self::APose => "A-Pose",
        }
    }

    /// Returns the opposite bind stance.
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::TPose => Self::APose,
            Self::APose => Self::TPose,
        }
    }

    /// Numeric FeelSpec flag (`0.0` = T-Pose, `1.0` = A-Pose).
    #[must_use]
    pub const fn as_feel_flag(self) -> f64 {
        match self {
            Self::TPose => 0.0,
            Self::APose => 1.0,
        }
    }
}

/// Selectable Standard Engine Mannequin presets.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum StandardMannequinPreset {
    #[default]
    AndreasXirtus,
    AndreasGraphene,
    SuprasurferBlondeHipster,
    IanCrossland,
    SuprasurferRosebudMhx,
}

impl StandardMannequinPreset {
    /// All 5 selectable standard hero mannequins.
    pub const ALL: [Self; 5] = [
        Self::AndreasXirtus,
        Self::AndreasGraphene,
        Self::SuprasurferBlondeHipster,
        Self::IanCrossland,
        Self::SuprasurferRosebudMhx,
    ];

    /// Canonical preset identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::AndreasXirtus => "andreas_xirtus",
            Self::AndreasGraphene => "andreas_graphene",
            Self::SuprasurferBlondeHipster => "suprasurfer_blonde_hipster",
            Self::IanCrossland => "ian_crossland",
            Self::SuprasurferRosebudMhx => "white_woman_mhx",
        }
    }

    /// Display title shown in the Studio UI.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::AndreasXirtus => "Andreas Xirtus (UE5-25 Standard Male)",
            Self::AndreasGraphene => "Andreas Xirtus · Graphene (Mixamo-54 Fingers)",
            Self::SuprasurferBlondeHipster => {
                "Suprasurfer Blonde Hipster (Colorful Outfit · Standard Female)"
            }
            Self::IanCrossland => "Ian Crossland (Mixamo-54 Male)",
            Self::SuprasurferRosebudMhx => "Suprasurfer Rosebud Heroine (MHX/Daz Female)",
        }
    }

    /// Compact pill label for narrow inspector panes.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::AndreasXirtus => "Andreas Xirtus",
            Self::AndreasGraphene => "Andreas Graphene",
            Self::SuprasurferBlondeHipster => "Blonde Hipster",
            Self::IanCrossland => "Ian Crossland",
            Self::SuprasurferRosebudMhx => "Rosebud MHX",
        }
    }

    /// Canonical `res://characters/*.glb` mesh resource path.
    #[must_use]
    pub const fn asset_path(self) -> &'static str {
        match self {
            Self::AndreasXirtus => "res://characters/andreas_xirtus.glb",
            Self::AndreasGraphene => "res://characters/andreas_graphene.glb",
            Self::SuprasurferBlondeHipster => "res://characters/suprasurfer_blonde_hipster.glb",
            Self::IanCrossland => "res://characters/ian_crossland.glb",
            Self::SuprasurferRosebudMhx => "res://characters/white_woman_mhx.glb",
        }
    }

    /// Default skeleton dialect for this mannequin.
    #[must_use]
    pub const fn default_dialect(self) -> RigDialect {
        match self {
            Self::AndreasXirtus => RigDialect::Ue5_25,
            Self::AndreasGraphene => RigDialect::Mixamo54,
            Self::SuprasurferBlondeHipster => RigDialect::Ue5_25,
            Self::IanCrossland => RigDialect::Mixamo54,
            Self::SuprasurferRosebudMhx => RigDialect::MhxDaz,
        }
    }

    /// Default bind stance for this mannequin.
    #[must_use]
    pub const fn default_bind_stance(self) -> BindStance {
        match self {
            Self::AndreasXirtus | Self::SuprasurferBlondeHipster | Self::SuprasurferRosebudMhx => {
                BindStance::APose
            }
            Self::AndreasGraphene | Self::IanCrossland => BindStance::TPose,
        }
    }

    /// Default node name when spawning a `StandardMannequin3D`.
    #[must_use]
    pub const fn default_node_name(self) -> &'static str {
        match self {
            Self::AndreasXirtus => "AndreasXirtusHero",
            Self::AndreasGraphene => "AndreasGrapheneHero",
            Self::SuprasurferBlondeHipster => "BlondeHipsterHeroine",
            Self::IanCrossland => "IanCrosslandHero",
            Self::SuprasurferRosebudMhx => "RosebudMhxHeroine",
        }
    }

    /// Default wardrobe paired with this mannequin.
    #[must_use]
    pub const fn default_wardrobe(self) -> WardrobePreset {
        match self {
            Self::AndreasXirtus | Self::AndreasGraphene => WardrobePreset::AndreasGrapheneSlate,
            Self::SuprasurferBlondeHipster => WardrobePreset::BlondeHipsterColorful,
            Self::IanCrossland => WardrobePreset::Havana1960sRetro,
            Self::SuprasurferRosebudMhx => WardrobePreset::DystopiaCyberNoir,
        }
    }

    /// Resolves a preset from an `IrNode`'s `mannequin_preset` / `hero_rig` / `rig_path`.
    #[must_use]
    pub fn from_node(node: &IrNode) -> Option<Self> {
        if let Some(IrValue::String(id)) = node.properties.get("mannequin_preset")
            && let Some(found) = Self::ALL.iter().copied().find(|p| p.id() == id)
        {
            return Some(found);
        }
        if let Some(IrValue::ResourcePath(path)) = node.properties.get("rig_path")
            && let Some(found) = Self::ALL.iter().copied().find(|p| p.asset_path() == path)
        {
            return Some(found);
        }
        if let Some(IrValue::String(id)) = node.properties.get("hero_rig") {
            return match id.as_str() {
                "andreas" | "andreas_xirtus" => Some(Self::AndreasXirtus),
                "andreas_graphene" => Some(Self::AndreasGraphene),
                "suprasurfer" | "suprasurfer_blonde_hipster" => {
                    Some(Self::SuprasurferBlondeHipster)
                }
                "ian_crossland" => Some(Self::IanCrossland),
                "white_woman_mhx" | "suprasurfer_rosebud" => Some(Self::SuprasurferRosebudMhx),
                _ => None,
            };
        }
        None
    }
}

/// Procedural wardrobe outfit presets for standard engine mannequins.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum WardrobePreset {
    #[default]
    BlondeHipsterColorful,
    AndreasGrapheneSlate,
    Havana1960sRetro,
    DystopiaCyberNoir,
}

impl WardrobePreset {
    /// All 4 procedural wardrobe presets.
    pub const ALL: [Self; 4] = [
        Self::BlondeHipsterColorful,
        Self::AndreasGrapheneSlate,
        Self::Havana1960sRetro,
        Self::DystopiaCyberNoir,
    ];

    /// Canonical identifier stored on `wardrobe_preset`.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::BlondeHipsterColorful => "blonde_hipster_colorful",
            Self::AndreasGrapheneSlate => "andreas_graphene_slate",
            Self::Havana1960sRetro => "havana_1960s_retro",
            Self::DystopiaCyberNoir => "dystopia_cyber_noir",
        }
    }

    /// Display label in the Studio UI.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::BlondeHipsterColorful => "Blonde Hipster Colorful",
            Self::AndreasGrapheneSlate => "Andreas Graphene Slate",
            Self::Havana1960sRetro => "Havana 1960s Retro",
            Self::DystopiaCyberNoir => "Dystopia Cyber-Noir",
        }
    }

    /// Shirt / top layer hex color (`wardrobe_top_hex`).
    #[must_use]
    pub const fn top_hex(self) -> &'static str {
        match self {
            Self::BlondeHipsterColorful => "#FF5E7E",
            Self::AndreasGrapheneSlate => "#2B303A",
            Self::Havana1960sRetro => "#FFF3E0",
            Self::DystopiaCyberNoir => "#141824",
        }
    }

    /// Jacket / outer layer hex color (`wardrobe_jacket_hex`).
    #[must_use]
    pub const fn jacket_hex(self) -> &'static str {
        match self {
            Self::BlondeHipsterColorful => "#FFD166",
            Self::AndreasGrapheneSlate => "#161922",
            Self::Havana1960sRetro => "#E76F51",
            Self::DystopiaCyberNoir => "#A855F7",
        }
    }

    /// Pants / bottom garment hex color (`wardrobe_bottom_hex`).
    #[must_use]
    pub const fn bottom_hex(self) -> &'static str {
        match self {
            Self::BlondeHipsterColorful => "#2EC4B6",
            Self::AndreasGrapheneSlate => "#3A4454",
            Self::Havana1960sRetro => "#264653",
            Self::DystopiaCyberNoir => "#0F172A",
        }
    }

    /// Hair tint hex color (`wardrobe_hair_hex`).
    #[must_use]
    pub const fn hair_hex(self) -> &'static str {
        match self {
            Self::BlondeHipsterColorful => "#F4D35E",
            Self::AndreasGrapheneSlate => "#1E1B18",
            Self::Havana1960sRetro => "#3D2B1F",
            Self::DystopiaCyberNoir => "#38BDF8",
        }
    }

    /// Sleeve silhouette style (`wardrobe_sleeve_style`).
    #[must_use]
    pub const fn sleeve_style(self) -> &'static str {
        match self {
            Self::BlondeHipsterColorful => "RolledCuff",
            Self::AndreasGrapheneSlate => "LongTech",
            Self::Havana1960sRetro => "ShortGuayabera",
            Self::DystopiaCyberNoir => "SleevelessTrench",
        }
    }
}

/// Supported procedural sleeve styles for mannequin outfits.
pub const SLEEVE_STYLES: [&str; 5] = [
    "ShortSleeve",
    "RolledCuff",
    "LongTech",
    "ShortGuayabera",
    "SleevelessTrench",
];

/// Sample point inside the 2D Locomotion BlendSpace XY canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSpacePoint {
    pub name: &'static str,
    pub strafe_x: f32,
    pub forward_y: f32,
    pub accent: Color32,
}

/// Canonical 7-point 2D locomotion BlendSpace layout.
pub const BLEND_SPACE_POINTS: [BlendSpacePoint; 7] = [
    BlendSpacePoint {
        name: "Idle",
        strafe_x: 0.0,
        forward_y: 0.0,
        accent: STUDIO_OBSIDIAN_TEXT_NORMAL,
    },
    BlendSpacePoint {
        name: "WalkFwd",
        strafe_x: 0.0,
        forward_y: 0.5,
        accent: CHROMA_CYAN_2D,
    },
    BlendSpacePoint {
        name: "WalkBwd",
        strafe_x: 0.0,
        forward_y: -0.75,
        accent: CHROMA_AMBER_AUDIO,
    },
    BlendSpacePoint {
        name: "StrafeL",
        strafe_x: -0.85,
        forward_y: 0.0,
        accent: CHROMA_MINT_UI,
    },
    BlendSpacePoint {
        name: "StrafeR",
        strafe_x: 0.85,
        forward_y: 0.0,
        accent: CHROMA_MINT_UI,
    },
    BlendSpacePoint {
        name: "JogFwd",
        strafe_x: 0.0,
        forward_y: 1.0,
        accent: CHROMA_VIOLET_ANIM,
    },
    BlendSpacePoint {
        name: "SprintFwd",
        strafe_x: 0.0,
        forward_y: 1.45,
        accent: CHROMA_CORAL_3D,
    },
];

/// Procedural gait style presets baked by the Clip Crafter.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub enum GaitCrafterPreset {
    #[default]
    HipsterSwagger,
    HeavyBrawler,
    StealthCrouch,
    AthleticSprint,
}

impl GaitCrafterPreset {
    /// All 4 procedural gait crafter presets.
    pub const ALL: [Self; 4] = [
        Self::HipsterSwagger,
        Self::HeavyBrawler,
        Self::StealthCrouch,
        Self::AthleticSprint,
    ];

    /// Canonical identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::HipsterSwagger => "hipster_swagger",
            Self::HeavyBrawler => "heavy_brawler",
            Self::StealthCrouch => "stealth_crouch",
            Self::AthleticSprint => "athletic_sprint",
        }
    }

    /// Display label.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::HipsterSwagger => "Hipster Swagger",
            Self::HeavyBrawler => "Heavy Brawler",
            Self::StealthCrouch => "Stealth Crouch",
            Self::AthleticSprint => "Athletic Sprint",
        }
    }

    /// `(key, value)` pairs for the 7 procedural clip-crafter parameters.
    #[must_use]
    pub const fn parameter_values(self) -> [(&'static str, f64); 7] {
        match self {
            Self::HipsterSwagger => [
                ("loco.craft.hip_sway", 0.92),
                ("loco.craft.shoulder_swagger", 0.85),
                ("loco.craft.vertical_bounce", 0.09),
                ("loco.craft.arm_swing", 0.78),
                ("loco.craft.torso_lean", -0.04),
                ("loco.craft.crouch_depth", 0.02),
                ("loco.craft.cadence_hz", 1.75),
            ],
            Self::HeavyBrawler => [
                ("loco.craft.hip_sway", 0.35),
                ("loco.craft.shoulder_swagger", 1.15),
                ("loco.craft.vertical_bounce", 0.04),
                ("loco.craft.arm_swing", 0.90),
                ("loco.craft.torso_lean", 0.24),
                ("loco.craft.crouch_depth", 0.14),
                ("loco.craft.cadence_hz", 1.35),
            ],
            Self::StealthCrouch => [
                ("loco.craft.hip_sway", 0.18),
                ("loco.craft.shoulder_swagger", 0.15),
                ("loco.craft.vertical_bounce", 0.02),
                ("loco.craft.arm_swing", 0.32),
                ("loco.craft.torso_lean", 0.38),
                ("loco.craft.crouch_depth", 0.62),
                ("loco.craft.cadence_hz", 1.45),
            ],
            Self::AthleticSprint => [
                ("loco.craft.hip_sway", 0.42),
                ("loco.craft.shoulder_swagger", 0.65),
                ("loco.craft.vertical_bounce", 0.14),
                ("loco.craft.arm_swing", 1.32),
                ("loco.craft.torso_lean", 0.46),
                ("loco.craft.crouch_depth", 0.06),
                ("loco.craft.cadence_hz", 3.10),
            ],
        }
    }
}

/// Descriptor for a Clip Crafter rotary knob.
#[derive(Clone, Copy, Debug)]
pub struct CrafterKnobSpec {
    pub label: &'static str,
    pub key: &'static str,
    pub min: f64,
    pub max: f64,
    pub default_val: f64,
    pub accent: Color32,
}

/// All 7 procedural Clip Crafter rotary knobs.
pub const CRAFTER_KNOB_SPECS: [CrafterKnobSpec; 7] = [
    CrafterKnobSpec {
        label: "Hip Sway",
        key: "loco.craft.hip_sway",
        min: 0.0,
        max: 1.5,
        default_val: 0.45,
        accent: CHROMA_MAGENTA_AI,
    },
    CrafterKnobSpec {
        label: "Swagger",
        key: "loco.craft.shoulder_swagger",
        min: 0.0,
        max: 1.5,
        default_val: 0.40,
        accent: CHROMA_VIOLET_ANIM,
    },
    CrafterKnobSpec {
        label: "Bounce",
        key: "loco.craft.vertical_bounce",
        min: 0.0,
        max: 0.25,
        default_val: 0.06,
        accent: CHROMA_CYAN_2D,
    },
    CrafterKnobSpec {
        label: "Arm Swing",
        key: "loco.craft.arm_swing",
        min: 0.0,
        max: 1.5,
        default_val: 0.65,
        accent: CHROMA_MINT_UI,
    },
    CrafterKnobSpec {
        label: "Torso Lean",
        key: "loco.craft.torso_lean",
        min: -0.5,
        max: 0.8,
        default_val: 0.12,
        accent: CHROMA_AMBER_AUDIO,
    },
    CrafterKnobSpec {
        label: "Crouch",
        key: "loco.craft.crouch_depth",
        min: 0.0,
        max: 0.8,
        default_val: 0.0,
        accent: CHROMA_CORAL_3D,
    },
    CrafterKnobSpec {
        label: "Cadence Hz",
        key: "loco.craft.cadence_hz",
        min: 0.8,
        max: 3.6,
        default_val: 1.85,
        accent: CHROMA_GOLD_POLYAMOUR,
    },
];

/// Studio UI state for Mannequins, Cross-Rig Retargeting, Wardrobe & 2D Locomotion.
#[derive(Clone, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct LocomotionStudioState {
    /// Currently targeted character/mannequin node in the active `IrScene`.
    pub selected_target_node: Option<NodeId>,
}

impl LocomotionStudioState {
    /// Creates a new [`LocomotionStudioState`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolves the active mannequin/hero [`NodeId`] in `scene`, if any exists.
    #[must_use]
    pub fn active_character_node_id(&self, scene: &IrScene) -> Option<NodeId> {
        if let Some(id) = self.selected_target_node
            && scene.nodes.contains_key(&id)
        {
            return Some(id);
        }
        find_character_node(scene).map(|n| n.id)
    }

    /// Switches the active standard engine mannequin preset, spawning a `StandardMannequin3D`
    /// node via [`EditorCommand::InsertNode`] if no character node exists in `scene`.
    pub fn select_mannequin_preset(
        &mut self,
        scene: &IrScene,
        preset: StandardMannequinPreset,
        preset_index: usize,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let dialect = preset.default_dialect();
        let bind_stance = preset.default_bind_stance();
        let wardrobe = preset.default_wardrobe();

        push_tune_feel(
            scene,
            "loco.mannequin_preset_index",
            preset_index as f64,
            cmds,
        );
        push_tune_feel(
            scene,
            "loco.rig_dialect_index",
            RigDialect::ALL
                .iter()
                .position(|d| *d == dialect)
                .unwrap_or(0) as f64,
            cmds,
        );
        push_tune_feel(
            scene,
            "loco.bind_stance_a_pose",
            bind_stance.as_feel_flag(),
            cmds,
        );

        let node_id = self.ensure_or_find_character_node(scene, preset, cmds);
        if let Some(node) = scene.nodes.get(&node_id) {
            push_set_property(
                node,
                "mannequin_preset",
                IrValue::String(preset.id().to_owned()),
                cmds,
            );
            push_set_property(
                node,
                "hero_rig",
                IrValue::String(preset.id().to_owned()),
                cmds,
            );
            push_set_property(
                node,
                "rig_path",
                IrValue::ResourcePath(preset.asset_path().to_owned()),
                cmds,
            );
            push_set_property(
                node,
                "rig_dialect",
                IrValue::String(dialect.badge().to_owned()),
                cmds,
            );
            push_set_property(
                node,
                "bind_stance",
                IrValue::String(bind_stance.as_str().to_owned()),
                cmds,
            );
            emit_wardrobe_properties_for_node(node, wardrobe, cmds);
        } else {
            // Node was just scheduled via InsertNode; ensure its properties match preset via SetProperty
            // only if needed (InsertNode already initializes them, so keep history minimal & exact).
            let _ = wardrobe;
        }
    }

    /// Switches the active skeleton rig dialect on the character node and FeelSpec.
    pub fn select_rig_dialect(
        &mut self,
        scene: &IrScene,
        dialect: RigDialect,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let idx = RigDialect::ALL
            .iter()
            .position(|d| *d == dialect)
            .unwrap_or(0);
        push_tune_feel(scene, "loco.rig_dialect_index", idx as f64, cmds);
        let node_id =
            self.ensure_or_find_character_node(scene, StandardMannequinPreset::default(), cmds);
        push_set_property_by_id(
            scene,
            node_id,
            "rig_dialect",
            IrValue::String(dialect.badge().to_owned()),
            cmds,
        );
    }

    /// Toggles bind stance between `T-Pose` and `A-Pose`.
    pub fn toggle_bind_stance(&mut self, scene: &IrScene, cmds: &mut Vec<EditorCommand>) {
        let next = active_bind_stance(scene, self.selected_target_node).toggled();
        push_tune_feel(scene, "loco.bind_stance_a_pose", next.as_feel_flag(), cmds);
        let node_id =
            self.ensure_or_find_character_node(scene, StandardMannequinPreset::default(), cmds);
        push_set_property_by_id(
            scene,
            node_id,
            "bind_stance",
            IrValue::String(next.as_str().to_owned()),
            cmds,
        );
    }

    /// Toggles Leg-Ratio Pelvis Scaling on the active mannequin node and FeelSpec.
    pub fn toggle_leg_ratio_pelvis_scale(
        &mut self,
        scene: &IrScene,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let next = !active_leg_ratio_pelvis_scale(scene, self.selected_target_node);
        push_tune_feel(
            scene,
            "loco.leg_ratio_pelvis_scale",
            if next { 1.0 } else { 0.0 },
            cmds,
        );
        let node_id =
            self.ensure_or_find_character_node(scene, StandardMannequinPreset::default(), cmds);
        push_set_property_by_id(
            scene,
            node_id,
            "leg_ratio_pelvis_scale",
            IrValue::Bool(next),
            cmds,
        );
    }

    /// Applies one of the 4 procedural wardrobe presets to the active mannequin node.
    pub fn apply_wardrobe_preset(
        &mut self,
        scene: &IrScene,
        preset: WardrobePreset,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let node_id =
            self.ensure_or_find_character_node(scene, StandardMannequinPreset::default(), cmds);
        if let Some(node) = scene.nodes.get(&node_id) {
            emit_wardrobe_properties_for_node(node, preset, cmds);
        } else {
            let pairs = [
                ("wardrobe_preset", IrValue::String(preset.id().to_owned())),
                (
                    "wardrobe_top_hex",
                    IrValue::String(preset.top_hex().to_owned()),
                ),
                (
                    "wardrobe_jacket_hex",
                    IrValue::String(preset.jacket_hex().to_owned()),
                ),
                (
                    "wardrobe_bottom_hex",
                    IrValue::String(preset.bottom_hex().to_owned()),
                ),
                (
                    "wardrobe_hair_hex",
                    IrValue::String(preset.hair_hex().to_owned()),
                ),
                (
                    "wardrobe_sleeve_style",
                    IrValue::String(preset.sleeve_style().to_owned()),
                ),
            ];
            for (k, v) in pairs {
                push_set_property_by_id(scene, node_id, k, v, cmds);
            }
        }
    }

    /// Updates a single wardrobe hex color property (`wardrobe_top_hex`, etc.).
    pub fn set_wardrobe_color_hex(
        &mut self,
        scene: &IrScene,
        prop_key: &str,
        hex: &str,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let node_id =
            self.ensure_or_find_character_node(scene, StandardMannequinPreset::default(), cmds);
        push_set_property_by_id(
            scene,
            node_id,
            prop_key,
            IrValue::String(hex.to_owned()),
            cmds,
        );
    }

    /// Updates the `wardrobe_sleeve_style` property on the active mannequin node.
    pub fn set_wardrobe_sleeve_style(
        &mut self,
        scene: &IrScene,
        style: &str,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let node_id =
            self.ensure_or_find_character_node(scene, StandardMannequinPreset::default(), cmds);
        push_set_property_by_id(
            scene,
            node_id,
            "wardrobe_sleeve_style",
            IrValue::String(style.to_owned()),
            cmds,
        );
    }

    /// Sets the 2D Locomotion BlendSpace XY coordinates (`strafe_x in [-1, 1]`, `forward_y in [-1, 1.5]`).
    pub fn set_blend_xy(
        &self,
        scene: &IrScene,
        strafe_x: f64,
        forward_y: f64,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let x = strafe_x.clamp(-1.0, 1.0);
        let y = forward_y.clamp(-1.0, 1.5);
        push_tune_feel(scene, "loco.blend_x", x, cmds);
        push_tune_feel(scene, "loco.blend_y", y, cmds);
    }

    /// Sets Bollo Quintic Inertialization transition duration (`0.05..=0.60` seconds).
    pub fn set_inertial_blend_sec(
        &self,
        scene: &IrScene,
        seconds: f64,
        cmds: &mut Vec<EditorCommand>,
    ) {
        push_tune_feel(
            scene,
            "loco.inertial_blend_sec",
            seconds.clamp(0.05, 0.60),
            cmds,
        );
    }

    /// Toggles `Stride Warp` (`loco.stride_warp`).
    pub fn toggle_stride_warp(&self, scene: &IrScene, cmds: &mut Vec<EditorCommand>) {
        let cur = feel_f64(scene, "loco.stride_warp", 1.0) >= 0.5;
        push_tune_feel(scene, "loco.stride_warp", if cur { 0.0 } else { 1.0 }, cmds);
    }

    /// Toggles `Orientation Warp` (`loco.orientation_warp`).
    pub fn toggle_orientation_warp(&self, scene: &IrScene, cmds: &mut Vec<EditorCommand>) {
        let cur = feel_f64(scene, "loco.orientation_warp", 1.0) >= 0.5;
        push_tune_feel(
            scene,
            "loco.orientation_warp",
            if cur { 0.0 } else { 1.0 },
            cmds,
        );
    }

    /// Sets a per-bone layer feather weight (`0.0..=1.0`).
    pub fn set_feather_weight(
        &self,
        scene: &IrScene,
        key: &str,
        weight: f64,
        cmds: &mut Vec<EditorCommand>,
    ) {
        push_tune_feel(scene, key, weight.clamp(0.0, 1.0), cmds);
    }

    /// Sets one of the Clip Crafter procedural gait FeelSpec knobs.
    pub fn set_crafter_knob(
        &self,
        scene: &IrScene,
        spec: &CrafterKnobSpec,
        value: f64,
        cmds: &mut Vec<EditorCommand>,
    ) {
        push_tune_feel(scene, spec.key, value.clamp(spec.min, spec.max), cmds);
    }

    /// Bakes a procedural gait preset onto `loco.craft.*` FeelSpecs and the active mannequin's `gait_preset` property.
    pub fn bake_gait_preset(
        &mut self,
        scene: &IrScene,
        preset: GaitCrafterPreset,
        cmds: &mut Vec<EditorCommand>,
    ) {
        for (key, val) in preset.parameter_values() {
            push_tune_feel(scene, key, val, cmds);
        }
        let node_id =
            self.ensure_or_find_character_node(scene, StandardMannequinPreset::default(), cmds);
        push_set_property_by_id(
            scene,
            node_id,
            "gait_preset",
            IrValue::String(preset.id().to_owned()),
            cmds,
        );
    }

    /// Renders the complete Mannequins & Locomotion Studio tab into `ui`, recording widget
    /// rectangles into `widget_rects` and pushing invertible commands into `cmds`.
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        widget_rects: &mut BTreeMap<String, Rect>,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let character_nodes: Vec<&IrNode> = scene
            .nodes
            .values()
            .filter(|n| is_character_or_mannequin_node(n))
            .collect();
        let active_node = self
            .active_character_node_id(scene)
            .and_then(|id| scene.nodes.get(&id));

        // 1. Standard Engine Mannequin & Cross-Rig Switcher
        self.render_mannequin_and_cross_rig_section(
            ui,
            scene,
            &character_nodes,
            active_node,
            widget_rects,
            cmds,
        );
        ui.add_space(4.0);

        // 2. Procedural Wardrobe & Colorful Outfit Customizer
        self.render_wardrobe_section(ui, scene, active_node, widget_rects, cmds);
        ui.add_space(4.0);

        // 3. Interactive 2D Locomotion BlendSpace XY Canvas & Inertialization Preview
        self.render_blendspace_and_inertialization_section(ui, scene, widget_rects, cmds);
        ui.add_space(4.0);

        // 4. Per-Bone Upper/Lower Layer Feather Controls & Procedural Clip Crafter Knobs
        self.render_feather_and_clip_crafter_section(ui, scene, active_node, widget_rects, cmds);
    }

    fn ensure_or_find_character_node(
        &mut self,
        scene: &IrScene,
        preset: StandardMannequinPreset,
        cmds: &mut Vec<EditorCommand>,
    ) -> NodeId {
        if let Some(id) = self.active_character_node_id(scene) {
            self.selected_target_node = Some(id);
            return id;
        }
        // Check if a previous command in this batch already inserted a character node
        for cmd in cmds.iter() {
            if let EditorCommand::InsertNode { node } = cmd
                && is_character_or_mannequin_node(node)
            {
                self.selected_target_node = Some(node.id);
                return node.id;
            }
        }

        let next_idx = scene
            .nodes
            .keys()
            .map(|id| id.index)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let new_id = NodeId::new(next_idx, 1).unwrap_or(NodeId {
            index: 1,
            generation: std::num::NonZeroU32::MIN,
        });
        let parent = find_root_node(scene).map(|n| n.id);
        let dialect = preset.default_dialect();
        let bind_stance = preset.default_bind_stance();
        let wardrobe = preset.default_wardrobe();

        let mut props = BTreeMap::new();
        props.insert(
            "bind_stance".into(),
            IrValue::String(bind_stance.as_str().to_owned()),
        );
        props.insert("hero_rig".into(), IrValue::String(preset.id().to_owned()));
        props.insert("leg_ratio_pelvis_scale".into(), IrValue::Bool(true));
        props.insert(
            "mannequin_preset".into(),
            IrValue::String(preset.id().to_owned()),
        );
        props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        props.insert(
            "rig_dialect".into(),
            IrValue::String(dialect.badge().to_owned()),
        );
        props.insert(
            "rig_path".into(),
            IrValue::ResourcePath(preset.asset_path().to_owned()),
        );
        props.insert("rotation".into(), IrValue::Quat([0.0, 0.0, 0.0, 1.0]));
        props.insert("scale".into(), IrValue::Vec3([1.0, 1.0, 1.0]));
        props.insert(
            "wardrobe_bottom_hex".into(),
            IrValue::String(wardrobe.bottom_hex().to_owned()),
        );
        props.insert(
            "wardrobe_hair_hex".into(),
            IrValue::String(wardrobe.hair_hex().to_owned()),
        );
        props.insert(
            "wardrobe_jacket_hex".into(),
            IrValue::String(wardrobe.jacket_hex().to_owned()),
        );
        props.insert(
            "wardrobe_preset".into(),
            IrValue::String(wardrobe.id().to_owned()),
        );
        props.insert(
            "wardrobe_sleeve_style".into(),
            IrValue::String(wardrobe.sleeve_style().to_owned()),
        );
        props.insert(
            "wardrobe_top_hex".into(),
            IrValue::String(wardrobe.top_hex().to_owned()),
        );

        let node = IrNode {
            id: new_id,
            name: preset.default_node_name().to_owned(),
            class_name: "StandardMannequin3D".to_owned(),
            parent,
            instance_scene: None,
            properties: props,
            groups: vec!["players".into(), "hero".into(), "mannequin".into()],
        };
        cmds.push(EditorCommand::InsertNode { node });
        self.selected_target_node = Some(new_id);
        new_id
    }

    fn render_mannequin_and_cross_rig_section(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        character_nodes: &[&IrNode],
        active_node: Option<&IrNode>,
        widget_rects: &mut BTreeMap<String, Rect>,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let active_preset = active_mannequin_preset(scene, active_node);
        let active_dialect = active_rig_dialect(scene, active_node, active_preset);
        let bind_stance = active_bind_stance(scene, active_node.map(|n| n.id));
        let leg_pelvis_scale = active_leg_ratio_pelvis_scale(scene, active_node.map(|n| n.id));

        ui.group(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Standard Engine Mannequin & Cross-Rig Switcher")
                        .strong()
                        .color(CHROMA_VIOLET_ANIM),
                );
                // Rig Dialect Badge
                let badge_frame = egui::Frame::NONE
                    .fill(STUDIO_OBSIDIAN_CANVAS)
                    .stroke(Stroke::new(1.2, active_dialect.accent_color()))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::symmetric(8, 2));
                badge_frame.show(ui, |ui| {
                    ui.colored_label(
                        active_dialect.accent_color(),
                        format!(
                            "Dialect: {} ({})",
                            active_dialect.badge(),
                            active_dialect.topology_summary()
                        ),
                    );
                });
            });

            if character_nodes.len() > 1 {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "Target Actor:");
                    for node in character_nodes {
                        let is_target = active_node.is_some_and(|a| a.id == node.id);
                        let resp =
                            studio_pill_button(ui, &node.name, is_target, CHROMA_GOLD_POLYAMOUR);
                        widget_rects.insert(format!("loco:target:{}", node.name), resp.rect);
                        if resp.clicked() {
                            self.selected_target_node = Some(node.id);
                        }
                    }
                });
            } else if let Some(node) = active_node {
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!("Target Node: {} ({})", node.name, node.class_name),
                );
            } else {
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    "No mannequin in scene — selecting a hero spawns StandardMannequin3D via InsertNode",
                );
            }

            // Selectable Standard Heroes (5 presets)
            ui.horizontal_wrapped(|ui| {
                for (idx, preset) in StandardMannequinPreset::ALL.iter().enumerate() {
                    let selected = *preset == active_preset && active_node.is_some();
                    let resp = studio_pill_button(
                        ui,
                        preset.display_name(),
                        selected,
                        CHROMA_VIOLET_ANIM,
                    );
                    widget_rects.insert(format!("loco:mannequin:{}", preset.id()), resp.rect);
                    if resp.clicked() {
                        self.select_mannequin_preset(scene, *preset, idx, cmds);
                    }
                }
            });

            ui.colored_label(
                STUDIO_OBSIDIAN_TEXT_MUTED,
                format!("Mesh Asset: {}", active_preset.asset_path()),
            );

            // Rig Dialect pills + Bind-Stance Auto-Align & Leg-Ratio Pelvis Scaling
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "Rig Dialect:");
                for dialect in RigDialect::ALL {
                    let selected = dialect == active_dialect;
                    let resp =
                        studio_pill_button(ui, dialect.badge(), selected, dialect.accent_color());
                    widget_rects.insert(format!("loco:dialect:{}", dialect.id()), resp.rect);
                    if resp.clicked() {
                        self.select_rig_dialect(scene, dialect, cmds);
                    }
                }
            });

            ui.horizontal_wrapped(|ui| {
                let stance_label = format!("Bind-Stance Auto-Align: {}", bind_stance.as_str());
                let stance_resp = studio_pill_button(
                    ui,
                    &stance_label,
                    bind_stance == BindStance::APose,
                    CHROMA_CYAN_2D,
                );
                widget_rects.insert("loco:bind_stance_toggle".into(), stance_resp.rect);
                if stance_resp.clicked() {
                    self.toggle_bind_stance(scene, cmds);
                }

                let pelvis_label = if leg_pelvis_scale {
                    "Leg-Ratio Pelvis Scaling: ON"
                } else {
                    "Leg-Ratio Pelvis Scaling: OFF"
                };
                let pelvis_resp =
                    studio_pill_button(ui, pelvis_label, leg_pelvis_scale, CHROMA_MINT_UI);
                widget_rects.insert("loco:leg_ratio_pelvis_scale".into(), pelvis_resp.rect);
                if pelvis_resp.clicked() {
                    self.toggle_leg_ratio_pelvis_scale(scene, cmds);
                }
            });
        });
    }

    fn render_wardrobe_section(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        active_node: Option<&IrNode>,
        widget_rects: &mut BTreeMap<String, Rect>,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let active_preset = active_wardrobe_preset(active_node);
        let top_hex = node_str_prop(active_node, "wardrobe_top_hex")
            .unwrap_or_else(|| active_preset.top_hex().to_owned());
        let jacket_hex = node_str_prop(active_node, "wardrobe_jacket_hex")
            .unwrap_or_else(|| active_preset.jacket_hex().to_owned());
        let bottom_hex = node_str_prop(active_node, "wardrobe_bottom_hex")
            .unwrap_or_else(|| active_preset.bottom_hex().to_owned());
        let hair_hex = node_str_prop(active_node, "wardrobe_hair_hex")
            .unwrap_or_else(|| active_preset.hair_hex().to_owned());
        let sleeve_style = node_str_prop(active_node, "wardrobe_sleeve_style")
            .unwrap_or_else(|| active_preset.sleeve_style().to_owned());

        ui.group(|ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Procedural Wardrobe & Colorful Outfit Customizer")
                        .strong()
                        .color(CHROMA_GOLD_POLYAMOUR),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!(
                        "Outfit: {} | Sleeve: {sleeve_style}",
                        active_preset.display_name()
                    ),
                );
            });

            // 4 Wardrobe Presets
            ui.horizontal_wrapped(|ui| {
                for preset in WardrobePreset::ALL {
                    let selected = preset == active_preset && active_node.is_some();
                    let resp = studio_pill_button(
                        ui,
                        preset.display_name(),
                        selected,
                        CHROMA_GOLD_POLYAMOUR,
                    );
                    widget_rects.insert(format!("loco:wardrobe:{}", preset.id()), resp.rect);
                    if resp.clicked() {
                        self.apply_wardrobe_preset(scene, preset, cmds);
                    }
                }
            });

            // Color Swatch Editors
            ui.horizontal_wrapped(|ui| {
                let slots = [
                    ("Top", "wardrobe_top_hex", &top_hex),
                    ("Jacket", "wardrobe_jacket_hex", &jacket_hex),
                    ("Bottom", "wardrobe_bottom_hex", &bottom_hex),
                    ("Hair", "wardrobe_hair_hex", &hair_hex),
                ];
                for (label, prop_key, hex_val) in slots {
                    let mut c = parse_hex_color(hex_val).unwrap_or(Color32::WHITE);
                    let resp = ui.horizontal(|ui| {
                        ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, format!("{label}:"));
                        let edit_resp = ui.color_edit_button_srgba(&mut c);
                        ui.colored_label(STUDIO_OBSIDIAN_TEXT_NORMAL, hex_val);
                        edit_resp
                    });
                    widget_rects.insert(format!("loco:swatch:{prop_key}"), resp.inner.rect);
                    if resp.inner.changed() {
                        let next_hex = format_hex_color(c);
                        if next_hex != *hex_val {
                            self.set_wardrobe_color_hex(scene, prop_key, &next_hex, cmds);
                        }
                    }
                }
            });

            // Sleeve Style Selector
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "Sleeve Style:");
                for style in SLEEVE_STYLES {
                    let selected = sleeve_style == style;
                    let resp = studio_pill_button(ui, style, selected, CHROMA_CORAL_3D);
                    widget_rects.insert(format!("loco:sleeve:{style}"), resp.rect);
                    if resp.clicked() {
                        self.set_wardrobe_sleeve_style(scene, style, cmds);
                    }
                }
            });
        });
    }

    fn render_blendspace_and_inertialization_section(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        widget_rects: &mut BTreeMap<String, Rect>,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let blend_x = feel_f32(scene, "loco.blend_x", 0.0).clamp(-1.0, 1.0);
        let blend_y = feel_f32(scene, "loco.blend_y", 0.0).clamp(-1.0, 1.5);
        let foot_phase = feel_f32(scene, "loco.foot_phase", 0.25).clamp(0.0, 1.0);
        let inertial_sec = feel_f64(scene, "loco.inertial_blend_sec", 0.18).clamp(0.05, 0.60);
        let stride_warp = feel_f64(scene, "loco.stride_warp", 1.0) >= 0.5;
        let orientation_warp = feel_f64(scene, "loco.orientation_warp", 1.0) >= 0.5;

        let weights = compute_blendspace_weights(blend_x, blend_y);

        ui.group(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("2D Locomotion BlendSpace XY & Bollo Inertialization")
                        .strong()
                        .color(CHROMA_CYAN_2D),
                );
                ui.colored_label(
                    STUDIO_OBSIDIAN_TEXT_MUTED,
                    format!(
                        "Strafe X: {blend_x:+.2} | Forward Y: {blend_y:+.2} | Inertial: {inertial_sec:.2}s"
                    ),
                );
            });

            // Quick-Snap BlendSpace Point Buttons
            ui.horizontal_wrapped(|ui| {
                for pt in BLEND_SPACE_POINTS {
                    let near = (blend_x - pt.strafe_x).hypot(blend_y - pt.forward_y) < 0.08;
                    let resp = studio_pill_button(ui, pt.name, near, pt.accent);
                    widget_rects.insert(format!("loco:blend_pt:{}", pt.name), resp.rect);
                    if resp.clicked() {
                        self.set_blend_xy(
                            scene,
                            f64::from(pt.strafe_x),
                            f64::from(pt.forward_y),
                            cmds,
                        );
                    }
                }
            });

            ui.columns(2, |cols| {
                // Left Column: Interactive 2D BlendSpace XY Canvas
                let (canvas_rect, new_xy) =
                    draw_blendspace_xy_canvas(&mut cols[0], blend_x, blend_y);
                widget_rects.insert("loco:blend_canvas".into(), canvas_rect);
                if let Some((nx, ny)) = new_xy {
                    self.set_blend_xy(scene, f64::from(nx), f64::from(ny), cmds);
                }

                // Right Column: Live Barycentric Weight Bars + Foot-Phase Sync + Inertialization & Warps
                cols[1].label(
                    RichText::new("Live Barycentric Sample Weights")
                        .small()
                        .strong()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                for (pt, w) in BLEND_SPACE_POINTS.iter().zip(weights.iter()) {
                    draw_weight_bar(&mut cols[1], pt.name, *w, pt.accent);
                }

                cols[1].add_space(4.0);
                // Foot-Phase Sync Group Indicator + Slider
                let mut phase = foot_phase;
                let phase_resp = cols[1].add(
                    egui::Slider::new(&mut phase, 0.0..=1.0)
                        .text("Foot-Phase Sync")
                        .show_value(true),
                );
                widget_rects.insert("loco:foot_phase_slider".into(), phase_resp.rect);
                if (phase - foot_phase).abs() > 1e-4 {
                    push_tune_feel(scene, "loco.foot_phase", f64::from(phase), cmds);
                }
                draw_foot_phase_sync_bar(&mut cols[1], foot_phase);

                cols[1].add_space(4.0);
                // Inertialization Knob + Warps
                cols[1].horizontal_wrapped(|ui| {
                    let mut blend_val = inertial_sec;
                    let knob_scope = ui.scope(|ui| {
                        if rotary_arc_knob_f64(
                            ui,
                            "Inertial s",
                            &mut blend_val,
                            0.05,
                            0.60,
                            CHROMA_VIOLET_ANIM,
                        ) && (blend_val - inertial_sec).abs() > 1e-5
                        {
                            self.set_inertial_blend_sec(scene, blend_val, cmds);
                        }
                    });
                    widget_rects.insert("loco:inertial_knob".into(), knob_scope.response.rect);

                    ui.vertical(|ui| {
                        draw_inertialization_curve_preview(ui, inertial_sec as f32);
                        ui.horizontal_wrapped(|ui| {
                            let sw_resp =
                                studio_pill_button(ui, "Stride Warp", stride_warp, CHROMA_MINT_UI);
                            widget_rects.insert("loco:stride_warp".into(), sw_resp.rect);
                            if sw_resp.clicked() {
                                self.toggle_stride_warp(scene, cmds);
                            }

                            let ow_resp = studio_pill_button(
                                ui,
                                "Orientation Warp",
                                orientation_warp,
                                CHROMA_CYAN_2D,
                            );
                            widget_rects.insert("loco:orientation_warp".into(), ow_resp.rect);
                            if ow_resp.clicked() {
                                self.toggle_orientation_warp(scene, cmds);
                            }
                        });
                    });
                });
            });
        });
    }

    fn render_feather_and_clip_crafter_section(
        &mut self,
        ui: &mut Ui,
        scene: &IrScene,
        active_node: Option<&IrNode>,
        widget_rects: &mut BTreeMap<String, Rect>,
        cmds: &mut Vec<EditorCommand>,
    ) {
        let active_gait = node_str_prop(active_node, "gait_preset");

        // 1. Per-Bone Upper/Lower Layer Feather Controls
        ui.group(|ui| {
            ui.label(
                RichText::new("Per-Bone Upper / Lower Layer Feather Mask")
                    .strong()
                    .color(CHROMA_MINT_UI),
            );
            for knob in feather_mask_knobs() {
                let current = feel_f64(scene, &knob.key, knob.default_value);
                let mut val = current;
                let rect = render_compact_feel_slider(ui, &knob, &mut val, CHROMA_MINT_UI);
                widget_rects.insert(format!("feel:{}", knob.key), rect);
                if (val - current).abs() > 1e-5 {
                    self.set_feather_weight(scene, &knob.key, val, cmds);
                }
            }
        });

        ui.add_space(4.0);

        // 2. Procedural Clip Crafter Style Rotary Knobs + Bake Presets
        ui.group(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Procedural Clip Crafter & Gait Style Knobs")
                        .strong()
                        .color(CHROMA_MAGENTA_AI),
                );
                if let Some(ref gait_id) = active_gait {
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                        format!("| Baked Gait: {gait_id}"),
                    );
                }
            });

            // 7 Rotary Arc Knobs
            ui.horizontal_wrapped(|ui| {
                for spec in &CRAFTER_KNOB_SPECS {
                    let current = feel_f64(scene, spec.key, spec.default_val);
                    let mut val = current;
                    let scope = ui.scope(|ui| {
                        if rotary_arc_knob_f64(
                            ui,
                            spec.label,
                            &mut val,
                            spec.min,
                            spec.max,
                            spec.accent,
                        ) && (val - current).abs() > 1e-5
                        {
                            self.set_crafter_knob(scene, spec, val, cmds);
                        }
                    });
                    widget_rects.insert(format!("loco:knob:{}", spec.key), scope.response.rect);
                }
            });

            // Bake Procedural Gait Preset Buttons
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "Bake Procedural Gait Preset:");
                for preset in GaitCrafterPreset::ALL {
                    let selected = active_gait.as_deref() == Some(preset.id());
                    let resp =
                        studio_pill_button(ui, preset.display_name(), selected, CHROMA_MAGENTA_AI);
                    widget_rects.insert(format!("loco:gait:{}", preset.id()), resp.rect);
                    if resp.clicked() {
                        self.bake_gait_preset(scene, preset, cmds);
                    }
                }
            });
        });
    }
}

/// Computes normalized barycentric-style blend weights for the 7 [`BLEND_SPACE_POINTS`].
#[must_use]
pub fn compute_blendspace_weights(strafe_x: f32, forward_y: f32) -> [f32; 7] {
    let mut weights = [0.0_f32; 7];
    let mut sum = 0.0_f32;
    for (idx, pt) in BLEND_SPACE_POINTS.iter().enumerate() {
        let dx = strafe_x - pt.strafe_x;
        let dy = forward_y - pt.forward_y;
        let dist_sq = dx * dx + dy * dy;
        if dist_sq < 1e-5 {
            weights = [0.0; 7];
            weights[idx] = 1.0;
            return weights;
        }
        let w = 1.0 / (dist_sq + 0.035);
        weights[idx] = w;
        sum += w;
    }
    if sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    }
    weights
}

/// Returns the 4 per-bone upper/lower layer feather mask [`FeelSpecKnob`]s.
#[must_use]
pub fn feather_mask_knobs() -> Vec<FeelSpecKnob> {
    vec![
        FeelSpecKnob {
            key: "loco.mask.spine_01".into(),
            intent: "Lower lumbar spine upper-layer blend feather".into(),
            unit: "wt".into(),
            min: 0.0,
            max: 1.0,
            default_value: 0.35,
        },
        FeelSpecKnob {
            key: "loco.mask.spine_02".into(),
            intent: "Thoracic chest upper-layer blend feather".into(),
            unit: "wt".into(),
            min: 0.0,
            max: 1.0,
            default_value: 0.65,
        },
        FeelSpecKnob {
            key: "loco.mask.arms".into(),
            intent: "Clavicle, shoulder, forearm & hand upper-layer feather".into(),
            unit: "wt".into(),
            min: 0.0,
            max: 1.0,
            default_value: 0.90,
        },
        FeelSpecKnob {
            key: "loco.mask.head_look".into(),
            intent: "Neck & head aim-look upper-layer feather".into(),
            unit: "wt".into(),
            min: 0.0,
            max: 1.0,
            default_value: 1.00,
        },
    ]
}

fn draw_blendspace_xy_canvas(
    ui: &mut Ui,
    blend_x: f32,
    blend_y: f32,
) -> (Rect, Option<(f32, f32)>) {
    let side = ui.available_width().clamp(180.0, 260.0);
    let (rect, response) = ui.allocate_exact_size(Vec2::new(side, 210.0), Sense::click_and_drag());
    let inner = rect.shrink(14.0);

    let to_screen = |x: f32, y: f32| -> Pos2 {
        let nx = (x.clamp(-1.0, 1.0) + 1.0) * 0.5;
        let ny = (1.5 - y.clamp(-1.0, 1.5)) / 2.5;
        Pos2::new(
            inner.min.x + nx * inner.width(),
            inner.min.y + ny * inner.height(),
        )
    };

    let mut updated_xy = None;
    if (response.clicked() || response.dragged())
        && let Some(pos) = response.interact_pointer_pos()
    {
        let nx = ((pos.x - inner.min.x) / inner.width().max(1.0)).clamp(0.0, 1.0);
        let ny = ((pos.y - inner.min.y) / inner.height().max(1.0)).clamp(0.0, 1.0);
        let x = -1.0 + nx * 2.0;
        let y = 1.5 - ny * 2.5;
        if (x - blend_x).abs() > 1e-4 || (y - blend_y).abs() > 1e-4 {
            updated_xy = Some((x, y));
        }
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter_at(rect);
        painter.rect(
            rect,
            6.0,
            STUDIO_OBSIDIAN_CANVAS,
            Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
            StrokeKind::Inside,
        );

        // Grid lines
        for gx in [-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
            let p0 = to_screen(gx, -1.0);
            let p1 = to_screen(gx, 1.5);
            let stroke = if gx.abs() < 1e-4 {
                Stroke::new(1.2, Color32::from_rgb(0x3a, 0x45, 0x5c))
            } else {
                Stroke::new(0.7, Color32::from_rgb(0x20, 0x26, 0x34))
            };
            painter.line_segment([p0, p1], stroke);
        }
        for gy in [-1.0_f32, -0.5, 0.0, 0.5, 1.0, 1.5] {
            let p0 = to_screen(-1.0, gy);
            let p1 = to_screen(1.0, gy);
            let stroke = if gy.abs() < 1e-4 {
                Stroke::new(1.2, Color32::from_rgb(0x3a, 0x45, 0x5c))
            } else {
                Stroke::new(0.7, Color32::from_rgb(0x20, 0x26, 0x34))
            };
            painter.line_segment([p0, p1], stroke);
        }

        // Sample points
        for pt in BLEND_SPACE_POINTS {
            let p = to_screen(pt.strafe_x, pt.forward_y);
            painter.circle(p, 4.5, pt.accent, Stroke::new(1.0, Color32::BLACK));
            painter.text(
                p + Vec2::new(6.0, -6.0),
                Align2::LEFT_BOTTOM,
                pt.name,
                FontId::monospace(9.5),
                STUDIO_OBSIDIAN_TEXT_MUTED,
            );
        }

        // Active blend handle
        let handle = to_screen(blend_x, blend_y);
        painter.circle(
            handle,
            7.0,
            Color32::from_rgba_unmultiplied(56, 189, 248, 80),
            Stroke::new(2.0, CHROMA_CYAN_2D),
        );
        painter.circle_filled(handle, 3.0, Color32::WHITE);
    }

    (rect, updated_xy)
}

fn draw_weight_bar(ui: &mut Ui, label: &str, weight: f32, accent: Color32) {
    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(68.0, 14.0),
            egui::Label::new(RichText::new(label).small()),
        );
        let bar_w = (ui.available_width() - 42.0).max(50.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 10.0), Sense::hover());
        if ui.is_rect_visible(rect) {
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 3.0, STUDIO_OBSIDIAN_CANVAS);
            let fill_w = (rect.width() * weight.clamp(0.0, 1.0)).max(2.0);
            let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
            painter.rect_filled(fill_rect, 3.0, accent);
        }
        ui.colored_label(
            STUDIO_OBSIDIAN_TEXT_MUTED,
            format!("{:3.0}%", weight * 100.0),
        );
    });
}

fn draw_foot_phase_sync_bar(ui: &mut Ui, phase: f32) {
    let width = ui.available_width().max(140.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 26.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        4.0,
        STUDIO_OBSIDIAN_CANVAS,
        Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
        StrokeKind::Inside,
    );
    let inner = rect.shrink(3.0);
    let mid_x = inner.center().x;
    let left_rect = Rect::from_min_max(inner.min, Pos2::new(mid_x - 1.0, inner.max.y));
    let right_rect = Rect::from_min_max(Pos2::new(mid_x + 1.0, inner.min.y), inner.max);

    let is_left = phase < 0.5;
    painter.rect_filled(
        left_rect,
        2.0,
        if is_left {
            Color32::from_rgba_unmultiplied(52, 211, 153, 95)
        } else {
            Color32::from_rgb(0x18, 0x1e, 0x2a)
        },
    );
    painter.rect_filled(
        right_rect,
        2.0,
        if !is_left {
            Color32::from_rgba_unmultiplied(56, 189, 248, 95)
        } else {
            Color32::from_rgb(0x18, 0x1e, 0x2a)
        },
    );
    painter.text(
        left_rect.center(),
        Align2::CENTER_CENTER,
        "L-Strike [0.0..0.5]",
        FontId::monospace(9.5),
        STUDIO_OBSIDIAN_TEXT_NORMAL,
    );
    painter.text(
        right_rect.center(),
        Align2::CENTER_CENTER,
        "R-Strike [0.5..1.0]",
        FontId::monospace(9.5),
        STUDIO_OBSIDIAN_TEXT_NORMAL,
    );

    let cursor_x = inner.min.x + phase.clamp(0.0, 1.0) * inner.width();
    painter.line_segment(
        [
            Pos2::new(cursor_x, rect.min.y + 1.0),
            Pos2::new(cursor_x, rect.max.y - 1.0),
        ],
        Stroke::new(2.0, CHROMA_GOLD_POLYAMOUR),
    );
}

fn draw_inertialization_curve_preview(ui: &mut Ui, duration_sec: f32) {
    let width = ui.available_width().max(110.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 32.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        4.0,
        STUDIO_OBSIDIAN_CANVAS,
        Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER),
        StrokeKind::Inside,
    );
    let inner = rect.shrink(4.0);
    let mut pts = Vec::with_capacity(21);
    for i in 0..=20 {
        let u = i as f32 / 20.0;
        // Bollo quintic C2 inertialization decay envelope: 1 - (10u^3 - 15u^4 + 6u^5)
        let s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
        let amp = (1.0 - s).clamp(0.0, 1.0);
        pts.push(Pos2::new(
            inner.min.x + u * inner.width(),
            inner.max.y - amp * inner.height(),
        ));
    }
    for seg in pts.windows(2) {
        painter.line_segment([seg[0], seg[1]], Stroke::new(1.8, CHROMA_VIOLET_ANIM));
    }
    painter.text(
        Pos2::new(inner.max.x - 2.0, inner.min.y + 4.0),
        Align2::RIGHT_TOP,
        format!("Bollo Quintic {duration_sec:.2}s"),
        FontId::monospace(9.0),
        STUDIO_OBSIDIAN_TEXT_MUTED,
    );
}

fn render_compact_feel_slider(
    ui: &mut Ui,
    knob: &FeelSpecKnob,
    val: &mut f64,
    accent: Color32,
) -> Rect {
    let mut slider_rect = Rect::NOTHING;
    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(148.0, 18.0),
            egui::Label::new(RichText::new(&knob.key).small().strong().color(accent)),
        );
        let resp = ui.add(
            egui::Slider::new(val, knob.min..=knob.max)
                .suffix(format!(" {}", knob.unit))
                .show_value(true),
        );
        slider_rect = resp.rect;
        ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, &knob.intent);
    });
    slider_rect
}

fn studio_pill_button(ui: &mut Ui, label: &str, selected: bool, accent: Color32) -> Response {
    let text = if selected {
        RichText::new(label).strong().color(Color32::WHITE)
    } else {
        RichText::new(label).color(STUDIO_OBSIDIAN_TEXT_NORMAL)
    };
    let fill = if selected {
        Color32::from_rgb(
            accent.r() / 4 + 18,
            accent.g() / 4 + 20,
            accent.b() / 4 + 28,
        )
    } else {
        STUDIO_OBSIDIAN_PANEL
    };
    let stroke = if selected {
        Stroke::new(1.5, accent)
    } else {
        Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER)
    };
    ui.add(egui::Button::new(text).fill(fill).stroke(stroke))
}

fn emit_wardrobe_properties_for_node(
    node: &IrNode,
    preset: WardrobePreset,
    cmds: &mut Vec<EditorCommand>,
) {
    push_set_property(
        node,
        "wardrobe_preset",
        IrValue::String(preset.id().to_owned()),
        cmds,
    );
    push_set_property(
        node,
        "wardrobe_top_hex",
        IrValue::String(preset.top_hex().to_owned()),
        cmds,
    );
    push_set_property(
        node,
        "wardrobe_jacket_hex",
        IrValue::String(preset.jacket_hex().to_owned()),
        cmds,
    );
    push_set_property(
        node,
        "wardrobe_bottom_hex",
        IrValue::String(preset.bottom_hex().to_owned()),
        cmds,
    );
    push_set_property(
        node,
        "wardrobe_hair_hex",
        IrValue::String(preset.hair_hex().to_owned()),
        cmds,
    );
    push_set_property(
        node,
        "wardrobe_sleeve_style",
        IrValue::String(preset.sleeve_style().to_owned()),
        cmds,
    );
}

fn is_character_or_mannequin_node(node: &IrNode) -> bool {
    node.class_name == "StandardMannequin3D"
        || node.class_name == "CharacterBody3D"
        || node.groups.iter().any(|g| g == "mannequin")
}

fn find_character_node(scene: &IrScene) -> Option<&IrNode> {
    scene
        .nodes
        .values()
        .find(|n| n.class_name == "StandardMannequin3D")
        .or_else(|| {
            scene.nodes.values().find(|n| {
                n.class_name == "CharacterBody3D"
                    && n.groups
                        .iter()
                        .any(|g| g == "players" || g == "hero" || g == "mannequin")
            })
        })
        .or_else(|| {
            scene
                .nodes
                .values()
                .find(|n| n.class_name == "CharacterBody3D")
        })
}

fn find_root_node(scene: &IrScene) -> Option<&IrNode> {
    scene
        .nodes
        .values()
        .find(|n| n.parent.is_none())
        .or_else(|| scene.nodes.values().next())
}

fn active_mannequin_preset(
    scene: &IrScene,
    active_node: Option<&IrNode>,
) -> StandardMannequinPreset {
    if let Some(node) = active_node
        && let Some(found) = StandardMannequinPreset::from_node(node)
    {
        return found;
    }
    let idx = feel_f64(scene, "loco.mannequin_preset_index", 0.0).round() as usize;
    StandardMannequinPreset::ALL
        .get(idx)
        .copied()
        .unwrap_or_default()
}

fn active_rig_dialect(
    scene: &IrScene,
    active_node: Option<&IrNode>,
    preset: StandardMannequinPreset,
) -> RigDialect {
    if let Some(node) = active_node
        && let Some(IrValue::String(s)) = node.properties.get("rig_dialect")
        && let Some(d) = RigDialect::from_str_loose(s)
    {
        return d;
    }
    if let Some(&idx) = scene.feel_overrides.get("loco.rig_dialect_index") {
        let i = idx.round().max(0.0) as usize;
        if let Some(d) = RigDialect::ALL.get(i).copied() {
            return d;
        }
    }
    preset.default_dialect()
}

fn active_bind_stance(scene: &IrScene, target_id: Option<NodeId>) -> BindStance {
    let node = target_id
        .and_then(|id| scene.nodes.get(&id))
        .or_else(|| find_character_node(scene));
    if let Some(n) = node
        && let Some(IrValue::String(s)) = n.properties.get("bind_stance")
    {
        if s.eq_ignore_ascii_case("T-Pose") {
            return BindStance::TPose;
        }
        if s.eq_ignore_ascii_case("A-Pose") {
            return BindStance::APose;
        }
    }
    if feel_f64(scene, "loco.bind_stance_a_pose", 1.0) >= 0.5 {
        BindStance::APose
    } else {
        BindStance::TPose
    }
}

fn active_leg_ratio_pelvis_scale(scene: &IrScene, target_id: Option<NodeId>) -> bool {
    let node = target_id
        .and_then(|id| scene.nodes.get(&id))
        .or_else(|| find_character_node(scene));
    if let Some(n) = node
        && let Some(IrValue::Bool(b)) = n.properties.get("leg_ratio_pelvis_scale")
    {
        return *b;
    }
    feel_f64(scene, "loco.leg_ratio_pelvis_scale", 1.0) >= 0.5
}

fn active_wardrobe_preset(active_node: Option<&IrNode>) -> WardrobePreset {
    if let Some(node) = active_node
        && let Some(IrValue::String(id)) = node.properties.get("wardrobe_preset")
        && let Some(found) = WardrobePreset::ALL.iter().copied().find(|p| p.id() == id)
    {
        return found;
    }
    WardrobePreset::BlondeHipsterColorful
}

fn node_str_prop(node: Option<&IrNode>, key: &str) -> Option<String> {
    node.and_then(|n| match n.properties.get(key) {
        Some(IrValue::String(s)) => Some(s.clone()),
        _ => None,
    })
}

fn parse_hex_color(hex: &str) -> Option<Color32> {
    let trimmed = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if trimmed.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&trimmed[0..2], 16).ok()?;
    let g = u8::from_str_radix(&trimmed[2..4], 16).ok()?;
    let b = u8::from_str_radix(&trimmed[4..6], 16).ok()?;
    Some(Color32::from_rgb(r, g, b))
}

fn format_hex_color(c: Color32) -> String {
    format!("#{:02X}{:02X}{:02X}", c.r(), c.g(), c.b())
}

fn push_tune_feel(scene: &IrScene, key: &str, new_val: f64, cmds: &mut Vec<EditorCommand>) {
    let old_value = scene.feel_overrides.get(key).copied();
    if old_value.is_some_and(|v| (v - new_val).abs() < 1e-6) {
        return;
    }
    cmds.push(EditorCommand::TuneFeelSpec {
        key: key.to_owned(),
        old_value,
        new_value: Some(new_val),
    });
}

fn push_set_property(node: &IrNode, key: &str, new_val: IrValue, cmds: &mut Vec<EditorCommand>) {
    let old_value = node.properties.get(key).cloned();
    if old_value.as_ref() == Some(&new_val) {
        return;
    }
    cmds.push(EditorCommand::SetProperty {
        node_id: node.id,
        key: key.to_owned(),
        old_value,
        new_value: Some(new_val),
    });
}

fn push_set_property_by_id(
    scene: &IrScene,
    node_id: NodeId,
    key: &str,
    new_val: IrValue,
    cmds: &mut Vec<EditorCommand>,
) {
    let old_value = scene
        .nodes
        .get(&node_id)
        .and_then(|n| n.properties.get(key).cloned());
    if old_value.as_ref() == Some(&new_val) {
        return;
    }
    cmds.push(EditorCommand::SetProperty {
        node_id,
        key: key.to_owned(),
        old_value,
        new_value: Some(new_val),
    });
}

fn feel_f32(scene: &IrScene, key: &str, default_val: f32) -> f32 {
    scene
        .feel_overrides
        .get(key)
        .map(|v| *v as f32)
        .unwrap_or(default_val)
}

fn feel_f64(scene: &IrScene, key: &str, default_val: f64) -> f64 {
    scene
        .feel_overrides
        .get(key)
        .copied()
        .unwrap_or(default_val)
}
