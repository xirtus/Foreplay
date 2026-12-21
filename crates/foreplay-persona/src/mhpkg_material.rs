// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Bridge measured reference-character baked skin channels to Persona's skin preview.
//!
//! The source channel contract is the UE 5.9 reflection study in
//! `docs/persona/mhpkg-material-contract.md` (§2.1, §2.3, §4):
//!
//! - `SRMF Baked` (linear): R specular, G roughness, **B metallic, A fuzz**.
//! - `Scatter Baked`: RGB -> MaterialAttributes `Opacity` -> **Mean Free Path**
//!   (`Scatter Anisotropy (PT)` is a separate scalar, 0.0 on Tina).
//! - `T_Skin_Microtiling_M`: **R MaskA, G MaskB, B MaskC, A MaskD**.
//! - `T_head_wm_msk_Array`: 10 texture slices in a fixed `source_textures` order.
//! - Runtime UI MID setter names and baked-pipeline family names differ.
//!
//! Persona's preview shader uses a *different* SRMF layout: R specular,
//! G roughness, B micro-cavity/AO, A vascular flush. `compile_baked_skin_srmf_preview`
//! therefore maps authored R/G onto the shader's R/G and supplies neutral
//! cavity (255) and zero flush (0) — the authored B/A are neither cavity nor
//! flush. Their per-texel values are carried in `metallic` / `fuzz` so no
//! authored channel is collapsed to a boolean. See
//! [`MH_SKIN_SRMF_PREVIEW_COVERAGE`] for exactly what the preview shades.

/// Authored channel meaning of one `SRMF Baked` texel channel (R,G,B,A order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhpkgSrmfChannel {
    Specular,
    Roughness,
    Metallic,
    Fuzz,
}

/// The `SRMF Baked` channel order from `MF_skin_bakedInputs` (R,G,B,A).
pub const MH_SKIN_SRMF_CHANNEL_ORDER: [MhpkgSrmfChannel; 4] = [
    MhpkgSrmfChannel::Specular,
    MhpkgSrmfChannel::Roughness,
    MhpkgSrmfChannel::Metallic,
    MhpkgSrmfChannel::Fuzz,
];

/// Numeric summary of one linear 8-bit channel plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MhpkgChannelStats {
    pub texels: usize,
    pub min: u8,
    pub max: u8,
    pub mean: f64,
    pub nonzero: usize,
}

impl MhpkgChannelStats {
    fn from_plane(plane: &[u8]) -> Option<Self> {
        let first = *plane.first()?;
        let mut min = first;
        let mut max = first;
        let mut sum = 0.0_f64;
        let mut nonzero = 0usize;
        for &value in plane {
            min = min.min(value);
            max = max.max(value);
            sum += f64::from(value);
            if value != 0 {
                nonzero += 1;
            }
        }
        Some(Self {
            texels: plane.len(),
            min,
            max,
            mean: sum / plane.len() as f64,
            nonzero,
        })
    }
}

/// What the Persona preview material does with one authored channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhpkgChannelConsumption {
    /// The authored per-texel value drives a Persona preview shader term.
    Shaded,
    /// The value is carried per texel in the preview struct but Persona's
    /// preview shader has no matching input; it is not approximated.
    CarriedNotShaded,
    /// The authored value is replaced by a documented constant in the preview
    /// because Persona's layout uses that channel for a different quantity.
    ReplacedByConstant,
}

/// One row of the exact preview coverage table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MhpkgChannelCoverage {
    pub source_channel: MhpkgSrmfChannel,
    pub authored_role: &'static str,
    /// Where the value goes in [`MhpkgSkinSrmfPreview`].
    pub preview_target: &'static str,
    pub consumption: MhpkgChannelConsumption,
}

/// Exact coverage of the four authored `SRMF Baked` channels in the Persona
/// skin preview. Persona's shader has no metallic or fuzz input; those two
/// authored values are carried per texel and reported, not faked.
pub const MH_SKIN_SRMF_PREVIEW_COVERAGE: [MhpkgChannelCoverage; 4] = [
    MhpkgChannelCoverage {
        source_channel: MhpkgSrmfChannel::Specular,
        authored_role: "Specular",
        preview_target: "rgba.r (Persona Specular)",
        consumption: MhpkgChannelConsumption::Shaded,
    },
    MhpkgChannelCoverage {
        source_channel: MhpkgSrmfChannel::Roughness,
        authored_role: "Roughness",
        preview_target: "rgba.g (Persona Roughness)",
        consumption: MhpkgChannelConsumption::Shaded,
    },
    MhpkgChannelCoverage {
        source_channel: MhpkgSrmfChannel::Metallic,
        authored_role: "Metallic",
        preview_target: "metallic[] (per-texel source B)",
        consumption: MhpkgChannelConsumption::CarriedNotShaded,
    },
    MhpkgChannelCoverage {
        source_channel: MhpkgSrmfChannel::Fuzz,
        authored_role: "Fuzz",
        preview_target: "fuzz[] (per-texel source A)",
        consumption: MhpkgChannelConsumption::CarriedNotShaded,
    },
];

/// Compiled, linear RGBA8 skin preview texture plus all authored SRMF channels.
#[derive(Debug, PartialEq)]
pub struct MhpkgSkinSrmfPreview {
    /// Persona shader layout: R specular, G roughness, B cavity/AO, A flush.
    /// Authored R/G are copied; B is neutral 255 and A is zero because the
    /// authored B/A are metallic/fuzz, not cavity/flush.
    pub rgba: Vec<u8>,
    /// Authored linear metallic per texel = source `SRMF Baked` channel B.
    /// `T_Body_SRMF.B` is constant zero, so every entry is zero (not absent).
    pub metallic: Vec<u8>,
    /// Authored linear fuzz per texel = source `SRMF Baked` channel A.
    pub fuzz: Vec<u8>,
    /// Numeric summary of the four source channels in R,G,B,A order.
    pub source_stats: [MhpkgChannelStats; 4],
    /// Derived: at least one source texel authored a nonzero metallic value.
    pub has_metallic: bool,
    /// Derived: at least one source texel authored a nonzero fuzz value.
    pub has_fuzz: bool,
}

impl MhpkgSkinSrmfPreview {
    /// Number of texels in each per-texel plane.
    #[must_use]
    pub fn texel_count(&self) -> usize {
        self.metallic.len()
    }

    /// `true` when the authored metallic channel is zero everywhere
    /// (`T_Body_SRMF.B = 0` on the reference character).
    #[must_use]
    pub fn metallic_is_zero(&self) -> bool {
        self.metallic.iter().all(|&value| value == 0)
    }

    /// RGBA8 expansion of the authored metallic plane for GPU upload:
    /// `R` = metallic, G/B = 0, A = 255 (four bytes per texel).
    #[must_use]
    pub fn metallic_rgba8(&self) -> Vec<u8> {
        self.metallic
            .iter()
            .flat_map(|&value| [value, 0, 0, 255])
            .collect()
    }

    /// RGBA8 expansion of the authored fuzz plane for GPU upload:
    /// `R` = fuzz, G/B = 0, A = 255 (four bytes per texel).
    #[must_use]
    pub fn fuzz_rgba8(&self) -> Vec<u8> {
        self.fuzz
            .iter()
            .flat_map(|&value| [value, 0, 0, 255])
            .collect()
    }
}

/// Converts linear `SRMF Baked` texels into the Persona skin shader's layout.
///
/// Authored R/G become the Persona specular/roughness; authored B (metallic)
/// and A (fuzz) are carried as per-texel [`Self::metallic`] / [`Self::fuzz`]
/// planes with numeric stats. Persona's preview SRMF B/A are micro-cavity and
/// vascular flush, so the preview writes neutral 255 / zero 0 there and the
/// authored values are never reinterpreted as cavity/flush.
///
/// Returns `None` for empty input or a partial texel.
pub fn compile_baked_skin_srmf_preview(source_rgba: &[u8]) -> Option<MhpkgSkinSrmfPreview> {
    if source_rgba.is_empty() || !source_rgba.len().is_multiple_of(4) {
        return None;
    }
    let texels = source_rgba.len() / 4;
    let mut rgba = Vec::with_capacity(source_rgba.len());
    let mut metallic = Vec::with_capacity(texels);
    let mut fuzz = Vec::with_capacity(texels);
    for pixel in source_rgba.chunks_exact(4) {
        metallic.push(pixel[2]);
        fuzz.push(pixel[3]);
        rgba.extend_from_slice(&[pixel[0], pixel[1], u8::MAX, 0]);
    }
    let source_stats = [0, 1, 2, 3].map(|channel| {
        let plane: Vec<u8> = source_rgba
            .chunks_exact(4)
            .map(|pixel| pixel[channel])
            .collect();
        MhpkgChannelStats::from_plane(&plane).expect("non-empty source")
    });
    Some(MhpkgSkinSrmfPreview {
        has_metallic: source_stats[2].nonzero != 0,
        has_fuzz: source_stats[3].nonzero != 0,
        rgba,
        metallic,
        fuzz,
        source_stats,
    })
}

/// `Scatter Baked` compiled as Persona's mean-free-path input.
#[derive(Debug, PartialEq)]
pub struct MhpkgSkinScatterPreview {
    /// Per-texel linear mean-free-path vector (source RGB, unchanged). The UE
    /// graph routes this RGB through `MaterialAttributes.Opacity` and
    /// `MF_skin_scatterAnisotropyPT` re-exports it as `Mean Free Path`.
    /// Source alpha is not part of the contract and is dropped.
    pub mfp_rgb: Vec<u8>,
    /// Numeric summary of the R, G and B MFP components.
    pub stats: [MhpkgChannelStats; 3],
    /// `Scatter Anisotropy (PT)` from the active instance (0.0 on MC Tina).
    pub anisotropy: f32,
}

impl MhpkgSkinScatterPreview {
    /// RGBA8 expansion of the mean-free-path vector for GPU upload:
    /// RGB = MFP, A = 255 (four bytes per texel).
    #[must_use]
    pub fn mfp_rgba8(&self) -> Vec<u8> {
        self.mfp_rgb
            .chunks_exact(3)
            .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
            .collect()
    }
}

/// Compiles a linear `Scatter Baked` RGBA8 texture into the Persona MFP vector.
///
/// The texture is sampled as data (`SAMPLERTYPE_MASKS`) and no sRGB decode is
/// applied: the bytes are copied unchanged. Returns `None` for empty input or
/// a partial texel.
#[must_use]
pub fn compile_baked_skin_scatter_preview(source_rgba: &[u8]) -> Option<MhpkgSkinScatterPreview> {
    if source_rgba.is_empty() || !source_rgba.len().is_multiple_of(4) {
        return None;
    }
    let texels = source_rgba.len() / 4;
    let mut mfp_rgb = Vec::with_capacity(texels * 3);
    for pixel in source_rgba.chunks_exact(4) {
        mfp_rgb.extend_from_slice(&pixel[..3]);
    }
    let stats = [0usize, 1, 2].map(|channel| {
        let plane: Vec<u8> = source_rgba
            .chunks_exact(4)
            .map(|pixel| pixel[channel])
            .collect();
        MhpkgChannelStats::from_plane(&plane).expect("non-empty source")
    });
    Some(MhpkgSkinScatterPreview {
        mfp_rgb,
        stats,
        anisotropy: 0.0,
    })
}

/// `T_Skin_Microtiling_M` channel role in R,G,B,A order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhpkgMicroMaskChannel {
    MaskA,
    MaskB,
    MaskC,
    MaskD,
}

/// `T_Skin_Microtiling_M`: R=MaskA, G=MaskB, B=MaskC, A=MaskD.
pub const MH_SKIN_MICRO_MASK_ORDER: [MhpkgMicroMaskChannel; 4] = [
    MhpkgMicroMaskChannel::MaskA,
    MhpkgMicroMaskChannel::MaskB,
    MhpkgMicroMaskChannel::MaskC,
    MhpkgMicroMaskChannel::MaskD,
];

/// Effective `Micro MaskA..D Strength` on `MI_Body_Baked`: A=1, B=1, C=0, D=0.
pub const MH_BODY_MICRO_MASK_STRENGTHS: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
/// Effective `Micro MaskA..D Strength` on `MI_Head_Baked_LOD0`: A=0, B=0, C=0, D=1
/// (the head mask texture is `T_Flat_Black_M`, all zero).
pub const MH_HEAD_MICRO_MASK_STRENGTHS: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Compiled micro-mask channels after the instance's per-channel strengths.
#[derive(Debug, PartialEq)]
pub struct MhpkgMicroMaskPreview {
    /// Per-texel RGBA with each channel multiplied by its `Micro MaskX Strength`
    /// (rounded to the nearest u8). The body strengths keep only R/G.
    pub masked_rgba: Vec<u8>,
    /// The strengths applied, in R,G,B,A (MaskA..MaskD) order.
    pub strengths: [f32; 4],
    /// `true` where the channel's strength is nonzero.
    pub active_channels: [bool; 4],
}

fn strength_to_u8(value: u8, strength: f32) -> u8 {
    let scaled = (f32::from(value) * strength.clamp(0.0, 1.0)).round();
    scaled.clamp(0.0, 255.0) as u8
}

/// Applies the effective per-channel `Micro MaskX Strength` to
/// `T_Skin_Microtiling_M` (R MaskA, G MaskB, B MaskC, A MaskD).
///
/// The body instance enables R/G only (A=1, B=1, C=0, D=0). Disabled channels
/// become zero rather than being silently treated as data. Returns `None` for
/// empty input or a partial texel.
#[must_use]
pub fn compile_skin_micro_mask_preview(
    source_rgba: &[u8],
    strengths: [f32; 4],
) -> Option<MhpkgMicroMaskPreview> {
    if source_rgba.is_empty() || !source_rgba.len().is_multiple_of(4) {
        return None;
    }
    let mut masked_rgba = Vec::with_capacity(source_rgba.len());
    for pixel in source_rgba.chunks_exact(4) {
        for channel in 0..4 {
            masked_rgba.push(strength_to_u8(pixel[channel], strengths[channel]));
        }
    }
    Some(MhpkgMicroMaskPreview {
        masked_rgba,
        strengths,
        active_channels: strengths.map(|strength| strength != 0.0),
    })
}

/// `MF_skin_microSkinDetails` scalar state on the two baked instances:
/// `Micro Skin Tiling` = 70 (body) / 44 (head), `Micro Skin Normal Strength`
/// = 0.7 and `Micro Skin Cavity Specular Multiply` = 0.6 on both.
/// `T_SkinMicro3_N` RGB is the tiled detail normal; `T_skinMicro3_CAV` R is
/// the cavity map (only R is read); `T_Skin_Microtiling_M` RGBA are the four
/// mask channels above (body strengths A=1, B=1, C=0, D=0).
pub const MH_BODY_MICRO_SKIN_TILING: f32 = 70.0;
pub const MH_HEAD_MICRO_SKIN_TILING: f32 = 44.0;
pub const MH_MICRO_SKIN_NORMAL_STRENGTH: f32 = 0.7;
pub const MH_MICRO_SKIN_CAVITY_SPECULAR_MULTIPLY: f32 = 0.6;

/// One `T_head_wm_msk_Array` slice, in the `source_textures` order that
/// `MF_HeadMask_TexArraySample` indexes (UV0 + slice index as Z).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MhpkgHeadMaskSlice {
    pub index: u8,
    pub texture: &'static str,
    /// Weight function(s) that read this slice (`MF_HeadMask_01A/02A/03A`).
    pub weight_function: &'static str,
}

/// Exact slice order 0..9 from `T_head_wm_msk_Array.source_textures`.
pub const MH_SKIN_HEAD_MASK_SLICES: [MhpkgHeadMaskSlice; 10] = [
    MhpkgHeadMaskSlice {
        index: 0,
        texture: "T_head_wm1_msk_01",
        weight_function: "MF_HeadMask_01A",
    },
    MhpkgHeadMaskSlice {
        index: 1,
        texture: "T_head_wm1_msk_02",
        weight_function: "MF_HeadMask_01A",
    },
    MhpkgHeadMaskSlice {
        index: 2,
        texture: "T_head_wm1_msk_03",
        weight_function: "MF_HeadMask_01A",
    },
    MhpkgHeadMaskSlice {
        index: 3,
        texture: "T_head_wm1_msk_04a",
        weight_function: "MF_HeadMask_01A",
    },
    MhpkgHeadMaskSlice {
        index: 4,
        texture: "T_head_wm2_msk_01",
        weight_function: "MF_HeadMask_02A",
    },
    MhpkgHeadMaskSlice {
        index: 5,
        texture: "T_head_wm2_msk_02",
        weight_function: "MF_HeadMask_02A",
    },
    MhpkgHeadMaskSlice {
        index: 6,
        texture: "T_head_wm2_msk_03a",
        weight_function: "MF_HeadMask_02A",
    },
    MhpkgHeadMaskSlice {
        index: 7,
        texture: "T_head_wm3_msk_01",
        weight_function: "MF_HeadMask_03A",
    },
    MhpkgHeadMaskSlice {
        index: 8,
        texture: "T_head_wm3_msk_02",
        weight_function: "MF_HeadMask_03A",
    },
    MhpkgHeadMaskSlice {
        index: 9,
        texture: "T_head_wm13_msk_01",
        weight_function: "MF_HeadMask_01A and MF_HeadMask_03A",
    },
];

/// Slice index for a `T_head_wm_msk_Array` source texture stem, in array order.
#[must_use]
pub fn head_mask_slice_index(texture: &str) -> Option<u8> {
    let stem = texture
        .rsplit('/')
        .next()
        .unwrap_or(texture)
        .split('.')
        .next()
        .unwrap_or(texture);
    MH_SKIN_HEAD_MASK_SLICES
        .iter()
        .find(|slice| slice.texture == stem)
        .map(|slice| slice.index)
}

/// The four-slice weighted sum from `MF_HeadMask_TexArraySample`:
/// `sum = dot(weights, 1); contribution = if sum > 0 { dot(weights, sample) } else { 0 }`.
///
/// All saved MC Tina `head_wm*` scalar weights are 0.0, so the saved look
/// contributes zero from this array (the slices are still carried in order).
#[must_use]
pub fn head_mask_weighted_contribution(weights: [f32; 4], sample: [f32; 4]) -> f32 {
    let sum = weights.iter().sum::<f32>();
    if sum > 0.0 {
        weights
            .iter()
            .zip(sample)
            .map(|(weight, value)| weight * value)
            .sum()
    } else {
        0.0
    }
}

/// Runtime UI MID texture-parameter names written by the MetaHuman character
/// setters (`GetFaceTextureParameterName` / `GetBodyTextureParameterName`).
/// These are the *UI* family names, not the baked-pipeline names.
pub const MH_SKIN_UI_SETTER_TEXTURE_NAMES: [&str; 21] = [
    "Basecolor",
    "Basecolor VT",
    "Basecolor Animated Delta cm1",
    "Basecolor Animated Delta cm2",
    "Basecolor Animated Delta cm3",
    "Normal",
    "Normal VT",
    "Normal Animated Delta wm1",
    "Normal Animated Delta wm2",
    "Normal Animated Delta wm3",
    "Cavity",
    "Cavity VT",
    "Underwear_Body_BaseColor",
    "Underwear_Body_Normal",
    "Underwear_Mask",
    "Color_CHEST",
    "Normal_CHEST",
    "Cavity_Chest",
    "Cavity_Chest VT",
    "Underwear_Chest_BaseColor",
    "Underwear_Chest_Normal",
];

/// `M_skin_unified_baked` parameter names this contract consumes; these are
/// the baked family names, not runtime UI MID setter names (§3.1).
pub const MH_SKIN_BAKED_PARAMETER_NAMES: [&str; 11] = [
    "Basecolor Baked",
    "Basecolor Baked VT",
    "Normal Baked",
    "Normal Baked VT",
    "SRMF Baked",
    "Scatter Baked",
    "Scatter Baked VT",
    "Micro Skin Details Normal",
    "Micro Skin Details Cavity",
    "Micro Skin Details Mask",
    "Normal LOD Baked",
];

/// Material families on the baked path (`Use Baked Material = true`).
pub const MH_SKIN_BAKED_MATERIAL_FAMILY: [&str; 3] = [
    "M_skin_unified_baked",
    "MI_Head_Baked_LOD0",
    "MI_Body_Baked",
];

/// Material families on the editable runtime UI path (transient MID parents).
pub const MH_SKIN_UI_MATERIAL_FAMILY: [&str; 4] = [
    "M_skin_unified_UI",
    "MI_skin_unified",
    "MI_Skin_Head_UI_LOD0",
    "MI_Skin_Body_MHC",
];

/// `true` if the name is one of the UI-family setter parameter names.
#[must_use]
pub fn is_skin_ui_setter_name(name: &str) -> bool {
    MH_SKIN_UI_SETTER_TEXTURE_NAMES.contains(&name)
}

/// What backs one skin/eye/teeth channel on the real MC Tina package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhpkgChannelSourceKind {
    /// Authored character-look texture override (present; wired by the preview).
    LookOverride,
    /// Authored baked-instance texture on the skin material (present).
    BakedInstance,
    /// Only the material's placeholder texture exists (not authored data).
    MaterialPlaceholder,
    /// A default gray material texture exists (not authored skin/beauty data).
    DefaultMaterialTexture,
    /// The package has no texture for this channel.
    Absent,
    /// Engine shader generated; no texture asset (e.g. procedural iris).
    Procedural,
}

/// One row of the per-surface channel availability evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MhpkgSurfaceChannelRow {
    pub surface: &'static str,
    pub channel: &'static str,
    pub kind: MhpkgChannelSourceKind,
    /// The real texture asset (or the material parameter placeholder).
    pub asset: &'static str,
    /// What the preview uses when no authored channel exists.
    pub fallback: &'static str,
}

/// Availability of the real MC Tina per-surface channels (texture-pixel evidence
/// `persona-mc-tina-texture-pixels.json`, `persona-mc-tina-textures.json` and the
/// look JSON overrides). No channel here is invented: missing ones are explicit.
pub const MC_TINA_SURFACE_CHANNEL_COVERAGE: [MhpkgSurfaceChannelRow; 16] = [
    MhpkgSurfaceChannelRow {
        surface: "face",
        channel: "basecolor",
        kind: MhpkgChannelSourceKind::LookOverride,
        asset: "Head.png 4096 (Tex/head/Head)",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "face",
        channel: "normal",
        kind: MhpkgChannelSourceKind::LookOverride,
        asset: "2__5a7ff111.png 4096 (Tex/head/2)",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "face",
        channel: "srmf",
        kind: MhpkgChannelSourceKind::MaterialPlaceholder,
        asset: "T_Flat_Black_M (SRMF Baked placeholder)",
        fallback: "constant CLAY_SRMF [112,184,255,0]",
    },
    MhpkgSurfaceChannelRow {
        surface: "face",
        channel: "scatter",
        kind: MhpkgChannelSourceKind::MaterialPlaceholder,
        asset: "T_Flat_White_C (Scatter Baked placeholder)",
        fallback: "scalar scatter_radius_mm 0.06",
    },
    MhpkgSurfaceChannelRow {
        surface: "teeth",
        channel: "basecolor",
        kind: MhpkgChannelSourceKind::DefaultMaterialTexture,
        asset: "T_Gray_Teeth_D 1024 sRGB",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "teeth",
        channel: "normal",
        kind: MhpkgChannelSourceKind::DefaultMaterialTexture,
        asset: "T_Gray_N 64 normal (MF_GrayNormal)",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "teeth",
        channel: "srmf",
        kind: MhpkgChannelSourceKind::Absent,
        asset: "none",
        fallback: "constant CLAY_SRMF [112,184,255,0]",
    },
    MhpkgSurfaceChannelRow {
        surface: "teeth",
        channel: "scatter",
        kind: MhpkgChannelSourceKind::Absent,
        asset: "none",
        fallback: "none",
    },
    MhpkgSurfaceChannelRow {
        surface: "eyes",
        channel: "basecolor",
        kind: MhpkgChannelSourceKind::DefaultMaterialTexture,
        asset: "T_Gray_Eyes_D 1024 sRGB",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "eyes",
        channel: "normal",
        kind: MhpkgChannelSourceKind::Absent,
        asset: "none",
        fallback: "procedural eye shader only",
    },
    MhpkgSurfaceChannelRow {
        surface: "eyes",
        channel: "srmf",
        kind: MhpkgChannelSourceKind::Absent,
        asset: "none",
        fallback: "constant CLAY_SRMF [112,184,255,0]",
    },
    MhpkgSurfaceChannelRow {
        surface: "eyes",
        channel: "scatter",
        kind: MhpkgChannelSourceKind::Absent,
        asset: "none",
        fallback: "none",
    },
    MhpkgSurfaceChannelRow {
        surface: "body",
        channel: "basecolor",
        kind: MhpkgChannelSourceKind::LookOverride,
        asset: "Body.png 4096 (Tex/Body/Body)",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "body",
        channel: "normal",
        kind: MhpkgChannelSourceKind::LookOverride,
        asset: "2__7db508b9.png 4096 flat (Tex/Body/2)",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "body",
        channel: "srmf",
        kind: MhpkgChannelSourceKind::BakedInstance,
        asset: "T_Body_SRMF 4096",
        fallback: "",
    },
    MhpkgSurfaceChannelRow {
        surface: "body",
        channel: "scatter",
        kind: MhpkgChannelSourceKind::BakedInstance,
        asset: "T_Body_Scatter 512",
        fallback: "",
    },
];

/// The MC Tina rows that have no authored source data (placeholder or absent).
#[must_use]
pub fn mc_tina_unbacked_surface_channels() -> Vec<&'static MhpkgSurfaceChannelRow> {
    MC_TINA_SURFACE_CHANNEL_COVERAGE
        .iter()
        .filter(|row| {
            matches!(
                row.kind,
                MhpkgChannelSourceKind::MaterialPlaceholder | MhpkgChannelSourceKind::Absent
            )
        })
        .collect()
}

/// Explicit, gate-usable warning lines for channels without authored source data.
/// These are reported rather than fabricated.
#[must_use]
pub fn mc_tina_unbacked_channel_warnings() -> Vec<String> {
    mc_tina_unbacked_surface_channels()
        .into_iter()
        .map(|row| {
            format!(
                "warning: MC Tina {} {} has no authored source ({}); preview fallback: {}",
                row.surface, row.channel, row.asset, row.fallback
            )
        })
        .collect()
}

/// `true` when the package has an authored per-texel SRMF map for this surface.
#[must_use]
pub fn surface_has_authored_srmf(surface: &str) -> bool {
    MC_TINA_SURFACE_CHANNEL_COVERAGE.iter().any(|row| {
        row.surface == surface
            && row.channel == "srmf"
            && matches!(
                row.kind,
                MhpkgChannelSourceKind::LookOverride | MhpkgChannelSourceKind::BakedInstance
            )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_keeps_response_and_carries_metallic_and_fuzz_values() {
        let source = [71, 119, 240, 221, 150, 224, 240, 0];
        let preview = compile_baked_skin_srmf_preview(&source).unwrap();
        // Persona layout keeps R/G; its B/A are cavity/flush, not authored B/A.
        assert_eq!(preview.rgba, [71, 119, 255, 0, 150, 224, 255, 0]);
        // Authored B (metallic) and A (fuzz) are carried per texel, not as booleans.
        assert_eq!(preview.metallic, [240, 240]);
        assert_eq!(preview.fuzz, [221, 0]);
        assert!(preview.has_metallic);
        assert!(preview.has_fuzz);
        assert_eq!(preview.source_stats[2].min, 240);
        assert_eq!(preview.source_stats[2].max, 240);
        assert_eq!(preview.source_stats[2].mean, 240.0);
        assert_eq!(preview.source_stats[2].nonzero, 2);
        assert_eq!(preview.source_stats[3].max, 221);
        assert_eq!(preview.source_stats[3].nonzero, 1);
        assert_eq!(preview.fuzz[0] as usize, 221);
        assert_eq!(preview.metallic_rgba8(), [240, 0, 0, 255, 240, 0, 0, 255]);
        assert_eq!(preview.fuzz_rgba8(), [221, 0, 0, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn srmf_b_zero_yields_zero_metallic_channel_not_a_flag() {
        // Two T_Body_SRMF-like texels: B is authored zero everywhere, A fuzz varies.
        let source = [61, 78, 0, 255, 255, 255, 0, 0];
        let preview = compile_baked_skin_srmf_preview(&source).unwrap();
        assert_eq!(preview.metallic, [0, 0]);
        assert!(preview.metallic_is_zero());
        assert!(!preview.has_metallic);
        assert_eq!(preview.source_stats[2].min, 0);
        assert_eq!(preview.source_stats[2].max, 0);
        assert_eq!(preview.source_stats[2].mean, 0.0);
        assert_eq!(preview.source_stats[2].nonzero, 0);
        // Fuzz is still carried even when metallic is zero.
        assert_eq!(preview.fuzz, [255, 0]);
        assert!(preview.has_fuzz);
        // The preview SRMF keeps neutral cavity and zero flush, not authored B/A.
        assert_eq!(preview.rgba, [61, 78, 255, 0, 255, 255, 255, 0]);
    }

    #[test]
    fn preview_requires_complete_texels() {
        assert!(compile_baked_skin_srmf_preview(&[]).is_none());
        assert!(compile_baked_skin_srmf_preview(&[0; 7]).is_none());
    }

    #[test]
    fn coverage_reports_metallic_and_fuzz_as_carried_not_shaded() {
        assert_eq!(MH_SKIN_SRMF_CHANNEL_ORDER[0], MhpkgSrmfChannel::Specular);
        assert_eq!(MH_SKIN_SRMF_CHANNEL_ORDER[1], MhpkgSrmfChannel::Roughness);
        assert_eq!(MH_SKIN_SRMF_CHANNEL_ORDER[2], MhpkgSrmfChannel::Metallic);
        assert_eq!(MH_SKIN_SRMF_CHANNEL_ORDER[3], MhpkgSrmfChannel::Fuzz);
        assert_eq!(
            MH_SKIN_SRMF_PREVIEW_COVERAGE[0].consumption,
            MhpkgChannelConsumption::Shaded
        );
        assert_eq!(
            MH_SKIN_SRMF_PREVIEW_COVERAGE[1].consumption,
            MhpkgChannelConsumption::Shaded
        );
        assert_eq!(
            MH_SKIN_SRMF_PREVIEW_COVERAGE[2].consumption,
            MhpkgChannelConsumption::CarriedNotShaded
        );
        assert_eq!(
            MH_SKIN_SRMF_PREVIEW_COVERAGE[3].consumption,
            MhpkgChannelConsumption::CarriedNotShaded
        );
        assert_eq!(
            MH_SKIN_SRMF_PREVIEW_COVERAGE[2].preview_target,
            "metallic[] (per-texel source B)"
        );
        assert_eq!(
            MH_SKIN_SRMF_PREVIEW_COVERAGE[3].preview_target,
            "fuzz[] (per-texel source A)"
        );
    }

    #[test]
    fn scatter_rgb_becomes_mean_free_path_without_srgb_decode() {
        // Values chosen at the T_Body_Scatter observed maximum (169) and arbitrary data.
        let source = [10, 20, 30, 255, 169, 0, 169, 255];
        let scatter = compile_baked_skin_scatter_preview(&source).unwrap();
        assert_eq!(scatter.mfp_rgb, [10, 20, 30, 169, 0, 169]);
        assert_eq!(scatter.stats[0].min, 10);
        assert_eq!(scatter.stats[0].max, 169);
        assert_eq!(scatter.stats[0].mean, 89.5);
        assert_eq!(scatter.stats[1].max, 20);
        assert_eq!(scatter.stats[2].nonzero, 2);
        assert_eq!(scatter.anisotropy, 0.0);
        assert_eq!(scatter.mfp_rgba8(), [10, 20, 30, 255, 169, 0, 169, 255]);
        assert!(compile_baked_skin_scatter_preview(&[]).is_none());
        assert!(compile_baked_skin_scatter_preview(&[0; 6]).is_none());
    }

    #[test]
    fn micro_mask_channels_and_effective_body_head_strengths() {
        assert_eq!(MH_SKIN_MICRO_MASK_ORDER[0], MhpkgMicroMaskChannel::MaskA);
        assert_eq!(MH_SKIN_MICRO_MASK_ORDER[1], MhpkgMicroMaskChannel::MaskB);
        assert_eq!(MH_SKIN_MICRO_MASK_ORDER[2], MhpkgMicroMaskChannel::MaskC);
        assert_eq!(MH_SKIN_MICRO_MASK_ORDER[3], MhpkgMicroMaskChannel::MaskD);
        assert_eq!(MH_BODY_MICRO_MASK_STRENGTHS, [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(MH_HEAD_MICRO_MASK_STRENGTHS, [0.0, 0.0, 0.0, 1.0]);

        let source = [100, 50, 200, 25];
        let body = compile_skin_micro_mask_preview(&source, MH_BODY_MICRO_MASK_STRENGTHS).unwrap();
        // Body enables MaskA (R) and MaskB (G) only.
        assert_eq!(body.masked_rgba, [100, 50, 0, 0]);
        assert_eq!(body.active_channels, [true, true, false, false]);
        let head = compile_skin_micro_mask_preview(&source, MH_HEAD_MICRO_MASK_STRENGTHS).unwrap();
        // Head enables MaskD (A) only (its texture is flat black anyway).
        assert_eq!(head.masked_rgba, [0, 0, 0, 25]);
        assert_eq!(head.active_channels, [false, false, false, true]);
        assert!(compile_skin_micro_mask_preview(&[], [1.0; 4]).is_none());
        assert!(compile_skin_micro_mask_preview(&[0; 5], [1.0; 4]).is_none());
    }

    #[test]
    fn head_mask_array_slice_order_and_weighted_contribution() {
        let textures: Vec<&str> = MH_SKIN_HEAD_MASK_SLICES.iter().map(|s| s.texture).collect();
        assert_eq!(
            textures,
            [
                "T_head_wm1_msk_01",
                "T_head_wm1_msk_02",
                "T_head_wm1_msk_03",
                "T_head_wm1_msk_04a",
                "T_head_wm2_msk_01",
                "T_head_wm2_msk_02",
                "T_head_wm2_msk_03a",
                "T_head_wm3_msk_01",
                "T_head_wm3_msk_02",
                "T_head_wm13_msk_01",
            ]
        );
        for (index, slice) in MH_SKIN_HEAD_MASK_SLICES.iter().enumerate() {
            assert_eq!(usize::from(slice.index), index);
        }
        assert_eq!(head_mask_slice_index("T_head_wm13_msk_01"), Some(9));
        assert_eq!(
            head_mask_slice_index("/Game/X/T_head_wm2_msk_03a.T_head_wm2_msk_03a"),
            Some(6)
        );
        assert_eq!(head_mask_slice_index("T_head_wm1_msk_99"), None);
        assert_eq!(
            MH_SKIN_HEAD_MASK_SLICES[9].weight_function,
            "MF_HeadMask_01A and MF_HeadMask_03A"
        );
        assert_eq!(
            MH_SKIN_HEAD_MASK_SLICES[4].weight_function,
            "MF_HeadMask_02A"
        );

        // Weighted sum: dot(weights, sample) only when sum(weights) > 0.
        assert_eq!(
            head_mask_weighted_contribution([0.5, 0.25, 0.0, 0.25], [1.0, 2.0, 3.0, 4.0]),
            0.5 * 1.0 + 0.25 * 2.0 + 0.25 * 4.0
        );
        // All saved MC Tina head_wm weights are 0 -> zero contribution.
        assert_eq!(
            head_mask_weighted_contribution([0.0; 4], [1.0, 1.0, 1.0, 1.0]),
            0.0
        );
        // Negative sum falls into the false branch as well.
        assert_eq!(
            head_mask_weighted_contribution([-1.0, 0.0, 0.0, 0.0], [1.0; 4]),
            0.0
        );
    }

    #[test]
    fn runtime_ui_setter_names_and_baked_families_are_distinct() {
        assert!(is_skin_ui_setter_name("Basecolor"));
        assert!(is_skin_ui_setter_name("Normal VT"));
        assert!(is_skin_ui_setter_name("Cavity_Chest VT"));
        assert!(is_skin_ui_setter_name("Underwear_Mask"));
        assert!(is_skin_ui_setter_name("Color_CHEST"));
        // The baked-pipeline names are a different family; the runtime setter
        // never writes them for character source maps.
        assert!(!is_skin_ui_setter_name("SRMF Baked"));
        assert!(!is_skin_ui_setter_name("Scatter Baked"));
        assert!(!is_skin_ui_setter_name("Basecolor Baked"));
        assert!(!is_skin_ui_setter_name("Basecolor Animated cm1"));
        assert_eq!(MH_SKIN_UI_SETTER_TEXTURE_NAMES.len(), 21);
        assert_eq!(MH_SKIN_BAKED_MATERIAL_FAMILY[2], "MI_Body_Baked");
        assert_eq!(MH_SKIN_UI_MATERIAL_FAMILY[0], "M_skin_unified_UI");
        assert!(
            MH_SKIN_BAKED_MATERIAL_FAMILY
                .iter()
                .all(|name| !MH_SKIN_UI_MATERIAL_FAMILY.contains(name))
        );
    }

    #[test]
    fn micro_detail_scalar_contract_matches_instance_state() {
        assert_eq!(MH_BODY_MICRO_SKIN_TILING, 70.0);
        assert_eq!(MH_HEAD_MICRO_SKIN_TILING, 44.0);
        assert_eq!(MH_MICRO_SKIN_NORMAL_STRENGTH, 0.7);
        assert_eq!(MH_MICRO_SKIN_CAVITY_SPECULAR_MULTIPLY, 0.6);
    }

    #[test]
    fn baked_parameter_names_are_the_baked_family_not_ui_setters() {
        assert!(MH_SKIN_BAKED_PARAMETER_NAMES.contains(&"SRMF Baked"));
        assert!(MH_SKIN_BAKED_PARAMETER_NAMES.contains(&"Scatter Baked"));
        assert!(MH_SKIN_BAKED_PARAMETER_NAMES.contains(&"Micro Skin Details Mask"));
        assert!(
            MH_SKIN_BAKED_PARAMETER_NAMES
                .iter()
                .all(|name| !is_skin_ui_setter_name(name))
        );
    }

    #[test]
    fn mc_tina_surface_channel_coverage_reports_missing_face_teeth_eye_srmf_and_scatter() {
        // Only the body has authored per-texel SRMF (and scatter).
        assert!(surface_has_authored_srmf("body"));
        assert!(!surface_has_authored_srmf("face"));
        assert!(!surface_has_authored_srmf("teeth"));
        assert!(!surface_has_authored_srmf("eyes"));
        let unbacked = mc_tina_unbacked_surface_channels();
        let keys: Vec<(&str, &str)> = unbacked
            .iter()
            .map(|row| (row.surface, row.channel))
            .collect();
        assert_eq!(keys.len(), 7);
        assert!(keys.contains(&("face", "srmf")));
        assert!(keys.contains(&("face", "scatter")));
        assert!(keys.contains(&("teeth", "srmf")));
        assert!(keys.contains(&("eyes", "normal")));
        assert!(keys.contains(&("eyes", "srmf")));
        // The authored face normal override exists and is wired (not a placeholder).
        let face_normal = MC_TINA_SURFACE_CHANNEL_COVERAGE
            .iter()
            .find(|row| row.surface == "face" && row.channel == "normal")
            .unwrap();
        assert_eq!(face_normal.kind, MhpkgChannelSourceKind::LookOverride);
        assert!(face_normal.asset.contains("2__5a7ff111"));
        let warnings = mc_tina_unbacked_channel_warnings();
        assert_eq!(warnings.len(), 7);
        assert!(
            warnings
                .iter()
                .all(|line| line.starts_with("warning: MC Tina "))
        );
        assert!(
            warnings
                .iter()
                .any(|line| line.contains("face srmf") && line.contains("T_Flat_Black_M"))
        );
    }
}
