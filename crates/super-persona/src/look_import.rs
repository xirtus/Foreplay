// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Final logical texture-key resolution for [`MhpkgLookSpec`].
//!
//! The source look stores generated face/body payloads under fixed source-type
//! keys (`Basecolor`, `Body_Underwear_Mask`, ...). This module emits the full
//! final 9-face / 11-body logical key set, applies enabled explicit texture
//! overrides as the final source, keeps unresolved high-resolution slots
//! explicit (never a grey placeholder), and records the one known runtime
//! parameter exception (`Cavity_Chest VT`) as unsupported.
//!
//! The logical-key and runtime-parameter names come from the documented
//! reflection tables in `docs/persona/mhpkg-material-contract.md` and the
//! captured MC Tina look JSON. No texture bytes are loaded here.

use foreplay_persona::mhpkg_look::{MhpkgLookSpec, TextureInfo};
use foreplay_persona::mhpkg_plan::MhpkgCharacterPlan;
use serde::{Deserialize, Serialize};

/// The exact nine face source-type logical keys in canonical (fixture) order.
pub const FACE_LOGICAL_TEXTURE_KEYS: [&str; 9] = [
    "Basecolor",
    "Basecolor_Animated_CM1",
    "Basecolor_Animated_CM2",
    "Basecolor_Animated_CM3",
    "Cavity",
    "Normal",
    "Normal_Animated_WM1",
    "Normal_Animated_WM2",
    "Normal_Animated_WM3",
];

/// The exact eleven body source-type logical keys in canonical (fixture) order.
pub const BODY_LOGICAL_TEXTURE_KEYS: [&str; 11] = [
    "Body_Basecolor",
    "Body_Cavity",
    "Body_Normal",
    "Body_Underwear_Basecolor",
    "Body_Underwear_Mask",
    "Body_Underwear_Normal",
    "Chest_Basecolor",
    "Chest_Cavity",
    "Chest_Normal",
    "Chest_Underwear_Basecolor",
    "Chest_Underwear_Normal",
];

/// Face or body texture side.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookTextureSide {
    Face,
    Body,
}

impl LookTextureSide {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Face => "face",
            Self::Body => "body",
        }
    }
}

/// Runtime virtual-texture parameter mapping for a logical key.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum LookVtParameter {
    /// The source type has no documented VT variant.
    Absent,
    /// The VT variant exists in the runtime material parameter table.
    Supported(String),
    /// The documented VT variant is absent from the runtime material
    /// parameter table and must not be guessed or set.
    Unsupported(String),
}

/// The actual final source chosen for one logical texture key.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LookFinalTextureSource {
    /// An explicit authored override is enabled and non-empty; it is final.
    ExplicitOverride { path: String },
    /// No final override; the stored high-resolution payload metadata exists
    /// and generates the transient texture at editor load.
    HighResolution { info: TextureInfo },
    /// No final override and no usable high-resolution payload: an explicit
    /// unresolved state, never a grey placeholder path.
    UnresolvedHighResolution,
}

/// One resolved final logical texture key.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LookFinalTextureKey {
    pub side: LookTextureSide,
    pub logical_key: String,
    /// Runtime MID texture parameter for this source type (documented table).
    pub runtime_parameter: String,
    /// Documented VT parameter; `Unsupported` for `Cavity_Chest VT`.
    pub vt_parameter: LookVtParameter,
    pub source: LookFinalTextureSource,
}

/// A documented runtime parameter that is explicitly unsupported.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LookUnsupportedTextureParameter {
    pub side: LookTextureSide,
    pub logical_key: String,
    pub parameter: String,
    pub reason: String,
}

/// Complete final logical texture-key resolution.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LookTextureKeyResolution {
    pub overrides_enabled: bool,
    /// Exactly the nine face logical keys in canonical order.
    pub face: Vec<LookFinalTextureKey>,
    /// Exactly the eleven body logical keys in canonical order.
    pub body: Vec<LookFinalTextureKey>,
    /// Unresolved override/high-resolution warnings (no placeholder substitution).
    pub warnings: Vec<String>,
    /// Known unsupported runtime parameters (currently `Cavity_Chest VT`).
    pub unsupported_parameters: Vec<LookUnsupportedTextureParameter>,
}

impl LookTextureKeyResolution {
    /// The final logical keys emitted for the face side, in canonical order.
    pub fn face_keys(&self) -> impl Iterator<Item = &str> {
        self.face.iter().map(|key| key.logical_key.as_str())
    }

    /// The final logical keys emitted for the body side, in canonical order.
    pub fn body_keys(&self) -> impl Iterator<Item = &str> {
        self.body.iter().map(|key| key.logical_key.as_str())
    }

    /// The resolved final entry for a side and logical key.
    #[must_use]
    pub fn entry(&self, side: LookTextureSide, logical_key: &str) -> Option<&LookFinalTextureKey> {
        match side {
            LookTextureSide::Face => self.face.iter().find(|key| key.logical_key == logical_key),
            LookTextureSide::Body => self.body.iter().find(|key| key.logical_key == logical_key),
        }
    }
}

struct TextureKeySpec {
    logical_key: &'static str,
    runtime_parameter: &'static str,
    vt_parameter: VtSpec,
}

enum VtSpec {
    Absent,
    Supported(&'static str),
    /// `(parameter name, reason)`.
    Unsupported(&'static str, &'static str),
}

const FACE_TEXTURE_SPECS: [TextureKeySpec; 9] = [
    TextureKeySpec {
        logical_key: "Basecolor",
        runtime_parameter: "Basecolor",
        vt_parameter: VtSpec::Supported("Basecolor VT"),
    },
    TextureKeySpec {
        logical_key: "Basecolor_Animated_CM1",
        runtime_parameter: "Basecolor Animated Delta cm1",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Basecolor_Animated_CM2",
        runtime_parameter: "Basecolor Animated Delta cm2",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Basecolor_Animated_CM3",
        runtime_parameter: "Basecolor Animated Delta cm3",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Cavity",
        runtime_parameter: "Cavity",
        vt_parameter: VtSpec::Supported("Cavity VT"),
    },
    TextureKeySpec {
        logical_key: "Normal",
        runtime_parameter: "Normal",
        vt_parameter: VtSpec::Supported("Normal VT"),
    },
    TextureKeySpec {
        logical_key: "Normal_Animated_WM1",
        runtime_parameter: "Normal Animated Delta wm1",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Normal_Animated_WM2",
        runtime_parameter: "Normal Animated Delta wm2",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Normal_Animated_WM3",
        runtime_parameter: "Normal Animated Delta wm3",
        vt_parameter: VtSpec::Absent,
    },
];

const BODY_TEXTURE_SPECS: [TextureKeySpec; 11] = [
    TextureKeySpec {
        logical_key: "Body_Basecolor",
        runtime_parameter: "Basecolor",
        vt_parameter: VtSpec::Supported("Basecolor VT"),
    },
    TextureKeySpec {
        logical_key: "Body_Cavity",
        runtime_parameter: "Cavity",
        vt_parameter: VtSpec::Supported("Cavity VT"),
    },
    TextureKeySpec {
        logical_key: "Body_Normal",
        runtime_parameter: "Normal",
        vt_parameter: VtSpec::Supported("Normal VT"),
    },
    TextureKeySpec {
        logical_key: "Body_Underwear_Basecolor",
        runtime_parameter: "Underwear_Body_BaseColor",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Body_Underwear_Mask",
        runtime_parameter: "Underwear_Mask",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Body_Underwear_Normal",
        runtime_parameter: "Underwear_Body_Normal",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Chest_Basecolor",
        runtime_parameter: "Color_CHEST",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Chest_Cavity",
        runtime_parameter: "Cavity_Chest",
        vt_parameter: VtSpec::Unsupported(
            "Cavity_Chest VT",
            "the runtime MI_Skin_Head_UI_LOD0 parameter table has Cavity_Chest but no Cavity_Chest VT parameter",
        ),
    },
    TextureKeySpec {
        logical_key: "Chest_Normal",
        runtime_parameter: "Normal_CHEST",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Chest_Underwear_Basecolor",
        runtime_parameter: "Underwear_Chest_BaseColor",
        vt_parameter: VtSpec::Absent,
    },
    TextureKeySpec {
        logical_key: "Chest_Underwear_Normal",
        runtime_parameter: "Underwear_Chest_Normal",
        vt_parameter: VtSpec::Absent,
    },
];

/// Resolve the final 9-face / 11-body logical texture keys for a look.
///
/// Precedence per logical key:
/// 1. when `enable_texture_overrides` is true and the side map has a non-empty
///    path for that key, the explicit override is the final source (with plan
///    resolution warnings from [`crate::unresolved_look_texture_warnings`]);
/// 2. otherwise, when `has_high_resolution_textures` is true and the stored
///    info map has the key, the final source is `HighResolution { info }`;
/// 3. otherwise the slot is `UnresolvedHighResolution` and a warning is added —
///    it is never replaced by a grey placeholder.
///
/// The runtime parameter and VT-variant names come from the documented
/// reflection table. Every `Chest_Cavity` result still exposes the supported
/// runtime parameter `Cavity_Chest`, while its documented VT variant
/// `Cavity_Chest VT` is reported in `unsupported_parameters` and as
/// [`LookVtParameter::Unsupported`] rather than being guessed.
#[must_use]
pub fn resolve_look_texture_keys(
    look: &MhpkgLookSpec,
    plan: &MhpkgCharacterPlan,
) -> LookTextureKeyResolution {
    let overrides = &look.skin_settings.texture_material_overrides;
    let overrides_enabled = overrides.enable_texture_overrides;
    let mut warnings = Vec::new();
    if overrides_enabled {
        warnings.extend(crate::project::unresolved_look_texture_warnings(plan, look));
    }

    let mut face = Vec::with_capacity(FACE_TEXTURE_SPECS.len());
    for spec in &FACE_TEXTURE_SPECS {
        face.push(resolve_key(
            LookTextureSide::Face,
            spec,
            &overrides.texture_overrides.face,
            look.has_high_resolution_textures,
            &look.synthesized_face_textures_info,
            overrides_enabled,
            &mut warnings,
        ));
    }
    let mut body = Vec::with_capacity(BODY_TEXTURE_SPECS.len());
    for spec in &BODY_TEXTURE_SPECS {
        body.push(resolve_key(
            LookTextureSide::Body,
            spec,
            &overrides.texture_overrides.body,
            look.has_high_resolution_textures,
            &look.high_res_body_textures_info,
            overrides_enabled,
            &mut warnings,
        ));
    }

    let mut unsupported_parameters = Vec::new();
    for (side, specs) in [
        (LookTextureSide::Face, &FACE_TEXTURE_SPECS[..]),
        (LookTextureSide::Body, &BODY_TEXTURE_SPECS[..]),
    ] {
        for spec in specs {
            if let VtSpec::Unsupported(parameter, reason) = spec.vt_parameter {
                unsupported_parameters.push(LookUnsupportedTextureParameter {
                    side,
                    logical_key: spec.logical_key.to_string(),
                    parameter: parameter.to_string(),
                    reason: reason.to_string(),
                });
            }
        }
    }

    LookTextureKeyResolution {
        overrides_enabled,
        face,
        body,
        warnings,
        unsupported_parameters,
    }
}

fn resolve_key(
    side: LookTextureSide,
    spec: &TextureKeySpec,
    overrides: &std::collections::BTreeMap<String, Option<String>>,
    has_high_resolution_textures: bool,
    high_res_info: &std::collections::BTreeMap<String, TextureInfo>,
    overrides_enabled: bool,
    warnings: &mut Vec<String>,
) -> LookFinalTextureKey {
    let override_path = if overrides_enabled {
        overrides
            .get(spec.logical_key)
            .and_then(|path| path.as_deref())
            .map(str::trim)
            .filter(|path| !path.is_empty())
    } else {
        None
    };
    let source = if let Some(path) = override_path {
        LookFinalTextureSource::ExplicitOverride {
            path: path.to_string(),
        }
    } else if has_high_resolution_textures && let Some(info) = high_res_info.get(spec.logical_key) {
        LookFinalTextureSource::HighResolution { info: *info }
    } else {
        warnings.push(format!(
            "unresolved look texture slot {}.{}: no final explicit override and no stored high-resolution payload; kept explicit (no grey placeholder)",
            side.as_str(),
            spec.logical_key
        ));
        LookFinalTextureSource::UnresolvedHighResolution
    };
    let vt_parameter = match spec.vt_parameter {
        VtSpec::Absent => LookVtParameter::Absent,
        VtSpec::Supported(parameter) => LookVtParameter::Supported(parameter.to_string()),
        VtSpec::Unsupported(parameter, _) => LookVtParameter::Unsupported(parameter.to_string()),
    };
    LookFinalTextureKey {
        side,
        logical_key: spec.logical_key.to_string(),
        runtime_parameter: spec.runtime_parameter.to_string(),
        vt_parameter,
        source,
    }
}
