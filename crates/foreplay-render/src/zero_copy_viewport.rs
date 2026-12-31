// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-Copy `egui_wgpu` Native Texture Viewport Bridge & 120Hz `SurfaceSwapchainPresenter`.
//!
//! Provides `ZeroCopyViewportBridge` for binding GPU-resident textures directly into `egui_wgpu::Renderer`
//! without CPU staging readbacks (enabling high-framerate 120Hz GUI rendering), and `SurfaceSwapchainPresenter`
//! for standalone window swapchain lifecycle with opt-in cross-OS HDR10/PQ, macOS EDR, Windows scRGB,
//! VRR (`Immediate`/`Mailbox`/`Fifo`) selection, and automatic `SurfaceError::Outdated`/`Lost` recovery.

use crate::RenderHardwareError;

/// Peak reference luminance in nits for SMPTE ST 2084 Perceptual Quantizer (PQ).
pub const ST2084_PEAK_NITS: f32 = 10_000.0;

/// SMPTE ST 2084 PQ constants (exact rational definitions).
const ST2084_M1: f32 = 2610.0 / 16384.0;
const ST2084_M2: f32 = (2523.0 / 4096.0) * 128.0;
const ST2084_C1: f32 = 3424.0 / 4096.0;
const ST2084_C2: f32 = (2413.0 / 4096.0) * 32.0;
const ST2084_C3: f32 = (2392.0 / 4096.0) * 32.0;

/// Opt-in display output encoding and pixel format for viewports and swapchains.
///
/// Defaults to [`Self::Sdr8`] for 100% backward compatibility with existing SDR paths.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum DisplayOutputMode {
    /// Standard 8-bit SDR output (`Rgba8Unorm` viewport / sRGB swapchain).
    #[default]
    Sdr8,
    /// macOS Extended Dynamic Range (`Rgba16Float`, linear `ExtendedSrgbLinear`, >1.0 headroom).
    MacOsEdr16,
    /// HDR10 10-bit Perceptual Quantizer (`Rgb10a2Unorm`, `Bt2100Pq`, SMPTE ST 2084 + BT.2020).
    Hdr10Pq10,
    /// Windows scRGB (`Rgba16Float`, linear `ExtendedSrgbLinear`, 1.0 = 80 nits SDR white).
    WindowsScRgb16,
}

impl DisplayOutputMode {
    /// Underlying `wgpu::TextureFormat` for this output mode.
    #[inline]
    #[must_use]
    pub const fn texture_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Sdr8 => wgpu::TextureFormat::Rgba8Unorm,
            Self::MacOsEdr16 | Self::WindowsScRgb16 => wgpu::TextureFormat::Rgba16Float,
            Self::Hdr10Pq10 => wgpu::TextureFormat::Rgb10a2Unorm,
        }
    }

    /// Target `wgpu::SurfaceColorSpace` when configuring a swapchain in this mode.
    #[inline]
    #[must_use]
    pub const fn surface_color_space(self) -> wgpu::SurfaceColorSpace {
        match self {
            Self::Sdr8 => wgpu::SurfaceColorSpace::Auto,
            Self::MacOsEdr16 | Self::WindowsScRgb16 => {
                wgpu::SurfaceColorSpace::ExtendedSrgbLinear
            }
            Self::Hdr10Pq10 => wgpu::SurfaceColorSpace::Bt2100Pq,
        }
    }

    /// Surface color-space bitflag required to advertise support for this output mode.
    #[inline]
    #[must_use]
    pub const fn required_surface_color_space_flag(self) -> wgpu::SurfaceColorSpaces {
        match self {
            Self::Sdr8 => wgpu::SurfaceColorSpaces::SRGB,
            Self::MacOsEdr16 | Self::WindowsScRgb16 => {
                wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR
            }
            Self::Hdr10Pq10 => wgpu::SurfaceColorSpaces::BT2100_PQ,
        }
    }

    /// Optional alternate view formats compatible with this texture format.
    #[inline]
    #[must_use]
    pub const fn view_formats(self) -> &'static [wgpu::TextureFormat] {
        match self {
            Self::Sdr8 => &[wgpu::TextureFormat::Rgba8UnormSrgb],
            Self::MacOsEdr16 | Self::Hdr10Pq10 | Self::WindowsScRgb16 => &[],
        }
    }

    /// Whether this mode targets high dynamic range (> 1.0 SDR white).
    #[inline]
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        !matches!(self, Self::Sdr8)
    }

    /// Uncompressed texel byte stride for this output mode.
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Sdr8 | Self::Hdr10Pq10 => 4,
            Self::MacOsEdr16 | Self::WindowsScRgb16 => 8,
        }
    }
}

/// Opt-in variable refresh rate (VRR) / presentation latency policy.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum VrrPresentPreference {
    /// Standard vsync (`AutoVsync` -> `Fifo`).
    #[default]
    Vsync,
    /// Low-latency triple-buffered (`Mailbox` -> `AutoVsync` -> `Fifo`).
    LowLatencyMailbox,
    /// Uncapped / VRR tearing-capable (`Immediate` -> `Mailbox` -> `Fifo`).
    VrrImmediate,
}

impl VrrPresentPreference {
    /// Resolve the best supported `wgpu::PresentMode` with clean fallback to `Fifo`.
    #[must_use]
    pub fn resolve_present_mode(self, supported: &[wgpu::PresentMode]) -> wgpu::PresentMode {
        match self {
            Self::VrrImmediate => {
                if supported.contains(&wgpu::PresentMode::Immediate) {
                    wgpu::PresentMode::Immediate
                } else if supported.contains(&wgpu::PresentMode::Mailbox) {
                    wgpu::PresentMode::Mailbox
                } else {
                    wgpu::PresentMode::Fifo
                }
            }
            Self::LowLatencyMailbox => {
                if supported.contains(&wgpu::PresentMode::Mailbox) {
                    wgpu::PresentMode::Mailbox
                } else if supported.contains(&wgpu::PresentMode::AutoVsync) {
                    wgpu::PresentMode::AutoVsync
                } else {
                    wgpu::PresentMode::Fifo
                }
            }
            Self::Vsync => {
                if supported.contains(&wgpu::PresentMode::AutoVsync) {
                    wgpu::PresentMode::AutoVsync
                } else {
                    wgpu::PresentMode::Fifo
                }
            }
        }
    }

    /// Recommended maximum frame latency for this presentation preference.
    #[inline]
    #[must_use]
    pub const fn desired_frame_latency(self) -> u32 {
        match self {
            Self::VrrImmediate | Self::LowLatencyMailbox => 1,
            Self::Vsync => 2,
        }
    }
}

/// Resolved swapchain configuration derived from [`wgpu::SurfaceCapabilities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedSurfaceOutput {
    pub mode: DisplayOutputMode,
    pub format: wgpu::TextureFormat,
    pub color_space: wgpu::SurfaceColorSpace,
    pub present_mode: wgpu::PresentMode,
    pub desired_maximum_frame_latency: u32,
    pub fell_back_to_sdr: bool,
}

/// Resolve an opt-in [`DisplayOutputMode`] and [`VrrPresentPreference`] against real
/// [`wgpu::SurfaceCapabilities`], falling back cleanly to [`DisplayOutputMode::Sdr8`] whenever
/// the surface lacks the requested HDR format or color space.
#[must_use]
pub fn resolve_surface_output(
    caps: &wgpu::SurfaceCapabilities,
    requested_mode: DisplayOutputMode,
    vrr: VrrPresentPreference,
) -> ResolvedSurfaceOutput {
    let present_mode = vrr.resolve_present_mode(&caps.present_modes);
    let desired_maximum_frame_latency = vrr.desired_frame_latency();

    if requested_mode.is_hdr() {
        let target_format = requested_mode.texture_format();
        let required_cs = requested_mode.required_surface_color_space_flag();
        let hdr_supported = caps
            .format_capabilities
            .iter()
            .any(|fc| fc.format == target_format && fc.color_spaces.contains(required_cs));
        if hdr_supported {
            return ResolvedSurfaceOutput {
                mode: requested_mode,
                format: target_format,
                color_space: requested_mode.surface_color_space(),
                present_mode,
                desired_maximum_frame_latency,
                fell_back_to_sdr: false,
            };
        }
    }

    let sdr_format = caps
        .formats
        .iter()
        .copied()
        .find(|f| f.is_srgb())
        .or_else(|| caps.formats.first().copied())
        .unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb);

    ResolvedSurfaceOutput {
        mode: DisplayOutputMode::Sdr8,
        format: sdr_format,
        color_space: wgpu::SurfaceColorSpace::Auto,
        present_mode,
        desired_maximum_frame_latency,
        fell_back_to_sdr: requested_mode.is_hdr(),
    }
}

/// SMPTE ST 2084 Perceptual Quantizer (PQ) OETF for a single linear luminance channel in nits
/// (`0.0..=10_000.0` nits -> `0.0..=1.0`). Non-finite or negative values clamp cleanly to `0.0`.
#[inline]
#[must_use]
pub fn st2084_pq_encode_channel(linear_nits: f32) -> f32 {
    if !linear_nits.is_finite() || linear_nits <= 0.0 {
        return 0.0;
    }
    let y = (linear_nits / ST2084_PEAK_NITS).clamp(0.0, 1.0);
    let ym1 = y.powf(ST2084_M1);
    let encoded = ((ST2084_C1 + ST2084_C2 * ym1) / (1.0 + ST2084_C3 * ym1)).powf(ST2084_M2);
    if encoded.is_finite() {
        encoded.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// SMPTE ST 2084 Perceptual Quantizer (PQ) inverse EOTF for a single PQ-encoded channel
/// (`0.0..=1.0` -> `0.0..=10_000.0` linear nits). Non-finite or negative values clamp to `0.0`.
#[inline]
#[must_use]
pub fn st2084_pq_decode_channel(pq: f32) -> f32 {
    if !pq.is_finite() || pq <= 0.0 {
        return 0.0;
    }
    let p = pq.clamp(0.0, 1.0);
    let pm2 = p.powf(1.0 / ST2084_M2);
    let num = (pm2 - ST2084_C1).max(0.0);
    let den = (ST2084_C2 - ST2084_C3 * pm2).max(1e-12);
    let decoded = (num / den).powf(1.0 / ST2084_M1) * ST2084_PEAK_NITS;
    if decoded.is_finite() {
        decoded.clamp(0.0, ST2084_PEAK_NITS)
    } else {
        0.0
    }
}

/// SMPTE ST 2084 PQ OETF for RGB linear BT.2020 luminance in nits (`0.0..=10_000.0`).
#[inline]
#[must_use]
pub fn st2084_pq_encode(linear_bt2020_nits: [f32; 3]) -> [f32; 3] {
    [
        st2084_pq_encode_channel(linear_bt2020_nits[0]),
        st2084_pq_encode_channel(linear_bt2020_nits[1]),
        st2084_pq_encode_channel(linear_bt2020_nits[2]),
    ]
}

/// SMPTE ST 2084 PQ inverse EOTF for RGB PQ-encoded BT.2020 values (`0.0..=1.0` -> nits).
#[inline]
#[must_use]
pub fn st2084_pq_decode(pq_bt2020: [f32; 3]) -> [f32; 3] {
    [
        st2084_pq_decode_channel(pq_bt2020[0]),
        st2084_pq_decode_channel(pq_bt2020[1]),
        st2084_pq_decode_channel(pq_bt2020[2]),
    ]
}

/// Exact ITU-R BT.2087 linear Rec.709 / sRGB (D65) -> linear BT.2020 (D65) 3x3 gamut matrix.
///
/// Non-finite channels are sanitized to `0.0` so outputs are always finite.
#[inline]
#[must_use]
pub fn linear_rec709_to_bt2020(rgb: [f32; 3]) -> [f32; 3] {
    let r = if rgb[0].is_finite() { rgb[0] } else { 0.0 };
    let g = if rgb[1].is_finite() { rgb[1] } else { 0.0 };
    let b = if rgb[2].is_finite() { rgb[2] } else { 0.0 };
    [
        0.627_403_9 * r + 0.329_283_0 * g + 0.043_313_1 * b,
        0.069_097_3 * r + 0.919_540_4 * g + 0.011_362_3 * b,
        0.016_391_4 * r + 0.088_013_3 * g + 0.895_595_3 * b,
    ]
}

/// Exact inverse ITU-R BT.2087 linear BT.2020 (D65) -> linear Rec.709 / sRGB (D65) 3x3 matrix.
///
/// Non-finite channels are sanitized to `0.0` so outputs are always finite.
#[inline]
#[must_use]
pub fn linear_bt2020_to_rec709(rgb: [f32; 3]) -> [f32; 3] {
    let r = if rgb[0].is_finite() { rgb[0] } else { 0.0 };
    let g = if rgb[1].is_finite() { rgb[1] } else { 0.0 };
    let b = if rgb[2].is_finite() { rgb[2] } else { 0.0 };
    [
        1.660_491_0 * r - 0.587_641_1 * g - 0.072_849_9 * b,
        -0.124_550_5 * r + 1.132_899_9 * g - 0.008_349_4 * b,
        -0.018_150_8 * r - 0.100_578_9 * g + 1.118_729_7 * b,
    ]
}

/// Convert scene-linear Rec.709 RGB (where `1.0` equals `sdr_white_nits`, e.g., `80.0` or `203.0`)
/// into BT.2020 SMPTE ST 2084 PQ (`0.0..=1.0`) suitable for `Rgb10a2Unorm` HDR10 output.
#[inline]
#[must_use]
pub fn encode_linear_rec709_to_hdr10_pq(linear_rec709: [f32; 3], sdr_white_nits: f32) -> [f32; 3] {
    let scale = if sdr_white_nits.is_finite() && sdr_white_nits > 0.0 {
        sdr_white_nits
    } else {
        80.0
    };
    let bt2020 = linear_rec709_to_bt2020(linear_rec709);
    st2084_pq_encode([bt2020[0] * scale, bt2020[1] * scale, bt2020[2] * scale])
}

/// Inverse of [`encode_linear_rec709_to_hdr10_pq`]: decode BT.2020 PQ (`0.0..=1.0`) back into
/// scene-linear Rec.709 RGB normalized by `sdr_white_nits`.
#[inline]
#[must_use]
pub fn decode_hdr10_pq_to_linear_rec709(pq_bt2020: [f32; 3], sdr_white_nits: f32) -> [f32; 3] {
    let scale = if sdr_white_nits.is_finite() && sdr_white_nits > 0.0 {
        sdr_white_nits
    } else {
        80.0
    };
    let nits = st2084_pq_decode(pq_bt2020);
    linear_bt2020_to_rec709([nits[0] / scale, nits[1] / scale, nits[2] / scale])
}

/// Fullscreen WGSL shader converting either an SDR `Rgba8Unorm` viewport texture or a pre-tonemap
/// linear Rec.709 `Rgba16Float` HDR scene target into the active [`DisplayOutputMode`]
/// (`MacOsEdr16`, `Hdr10Pq10` ST.2084 PQ + BT.2020, `WindowsScRgb16`, or `Sdr8`).
const HDR_DISPLAY_RESOLVE_WGSL: &str = r#"
struct ResolveUniforms {
    // x: mode (0=Sdr8, 1=MacOsEdr16, 2=Hdr10Pq10, 3=WindowsScRgb16)
    // y: sdr_white_nits (e.g. 203.0)
    // z: src_is_linear_hdr (0.0=sRGB SDR Rgba8Unorm, 1.0=linear Rec.709 HDR Rgba16Float)
    // w: exposure multiplier (applied when src_is_linear_hdr > 0.5)
    params: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> u_resolve: ResolveUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var out: VsOut;
    let x = f32((idx << 1u) & 2u);
    let y = f32(idx & 2u);
    out.uv = vec2<f32>(x, 1.0 - y);
    out.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(rgb.r),
        srgb_to_linear_ch(rgb.g),
        srgb_to_linear_ch(rgb.b),
    );
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn sanitize_hdr_ch(v: f32) -> f32 {
    // Branchless: NaN and negatives become 0.0; +Inf clamps to 1000.0 (safe for f16 and ST.2084).
    return select(0.0, min(v, 1000.0), v > 0.0);
}

fn rec709_to_bt2020(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.6274039 * rgb.r + 0.3292830 * rgb.g + 0.0433131 * rgb.b,
        0.0690973 * rgb.r + 0.9195404 * rgb.g + 0.0113623 * rgb.b,
        0.0163914 * rgb.r + 0.0880133 * rgb.g + 0.8955953 * rgb.b,
    );
}

fn st2084_pq_encode_ch(nits: f32) -> f32 {
    let y = clamp(nits / 10000.0, 0.0, 1.0);
    let m1 = 2610.0 / 16384.0;
    let m2 = (2523.0 / 4096.0) * 128.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = (2413.0 / 4096.0) * 32.0;
    let c3 = (2392.0 / 4096.0) * 32.0;
    let ym1 = pow(y, m1);
    return clamp(pow((c1 + c2 * ym1) / (1.0 + c3 * ym1), m2), 0.0, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let s = textureSample(src_tex, src_sampler, in.uv);
    let mode = u32(u_resolve.params.x + 0.5);
    let sdr_white_nits = max(u_resolve.params.y, 1.0);
    let src_is_linear_hdr = u_resolve.params.z > 0.5;
    let alpha = clamp(s.a, 0.0, 1.0);

    var lin709: vec3<f32>;
    if (src_is_linear_hdr) {
        let exp_scale = select(1.0, u_resolve.params.w, u_resolve.params.w > 0.0);
        lin709 = vec3<f32>(
            sanitize_hdr_ch(s.r * exp_scale),
            sanitize_hdr_ch(s.g * exp_scale),
            sanitize_hdr_ch(s.b * exp_scale),
        );
    } else {
        if (mode == 0u) {
            return vec4<f32>(s.rgb, alpha);
        }
        lin709 = srgb_to_linear(s.rgb);
    }

    if (mode == 0u) {
        let srgb = vec3<f32>(
            linear_to_srgb_ch(lin709.r),
            linear_to_srgb_ch(lin709.g),
            linear_to_srgb_ch(lin709.b),
        );
        return vec4<f32>(srgb, alpha);
    }
    if (mode == 1u) {
        // macOS EDR linear extended sRGB (1.0 = reference SDR white, >1.0 preserves HDR headroom)
        return vec4<f32>(lin709, alpha);
    }
    if (mode == 2u) {
        // HDR10: BT.2020 + SMPTE ST 2084 PQ
        let bt2020_nits = max(rec709_to_bt2020(lin709) * sdr_white_nits, vec3<f32>(0.0));
        let pq = vec3<f32>(
            st2084_pq_encode_ch(bt2020_nits.r),
            st2084_pq_encode_ch(bt2020_nits.g),
            st2084_pq_encode_ch(bt2020_nits.b),
        );
        return vec4<f32>(pq, alpha);
    }
    // Windows scRGB linear extended sRGB (1.0 = 80 nits, >1.0 preserves HDR headroom)
    let scrgb = lin709 * (sdr_white_nits / 80.0);
    return vec4<f32>(scrgb, alpha);
}
"#;

#[derive(Debug)]
struct HdrResolvePipeline {
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
}

/// Zero-copy GPU viewport bridge between hardware 3D rendering and `egui-wgpu`.
///
/// Keeps the rendered frame completely resident on the GPU (defaulting to `Rgba8Unorm` via
/// [`DisplayOutputMode::Sdr8`], with opt-in `Rgba16Float` EDR/scRGB and `Rgb10a2Unorm` HDR10/PQ),
/// registering and updating native textures inside `egui_wgpu::Renderer` to eliminate expensive
/// staging buffer `MAP_READ` copies.
#[derive(Debug, Default)]
pub struct ZeroCopyViewportBridge {
    texture: Option<wgpu::Texture>,
    view: Option<wgpu::TextureView>,
    width: u32,
    height: u32,
    output_mode: DisplayOutputMode,
    allocated_format: Option<wgpu::TextureFormat>,
    egui_texture_id: Option<egui::TextureId>,
    egui_target_dirty: bool,
    hdr_resolve: Option<HdrResolvePipeline>,
}

impl ZeroCopyViewportBridge {
    /// Create a new unallocated zero-copy viewport bridge (defaulting to [`DisplayOutputMode::Sdr8`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new unallocated zero-copy viewport bridge with an explicit [`DisplayOutputMode`].
    #[must_use]
    pub fn with_output_mode(output_mode: DisplayOutputMode) -> Self {
        Self {
            output_mode,
            ..Self::default()
        }
    }

    /// Create a new zero-copy viewport bridge with initial dimensions.
    #[must_use]
    pub fn with_dimensions(width: u32, height: u32) -> Self {
        Self {
            texture: None,
            view: None,
            width,
            height,
            output_mode: DisplayOutputMode::Sdr8,
            allocated_format: None,
            egui_texture_id: None,
            egui_target_dirty: false,
            hdr_resolve: None,
        }
    }

    /// Configured display output mode (defaults to [`DisplayOutputMode::Sdr8`]).
    #[must_use]
    pub fn output_mode(&self) -> DisplayOutputMode {
        self.output_mode
    }

    /// Target `wgpu::TextureFormat` for the configured [`DisplayOutputMode`].
    #[must_use]
    pub fn texture_format(&self) -> wgpu::TextureFormat {
        self.output_mode.texture_format()
    }

    /// Switch the bridge's display output mode. If the format changes, the next
    /// [`Self::ensure_target`] call reallocates the GPU target with the new format.
    pub fn set_output_mode(&mut self, output_mode: DisplayOutputMode) {
        if self.output_mode != output_mode {
            self.output_mode = output_mode;
            if self.allocated_format != Some(output_mode.texture_format()) {
                self.texture = None;
                self.view = None;
                self.allocated_format = None;
                self.egui_target_dirty = true;
            }
        }
    }

    /// Current allocated viewport width.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Current allocated viewport height.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Current allocated viewport dimensions (width, height).
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Access GPU-resident SDR (`Rgba8Unorm`) texture reference for direct `copy_texture_to_texture`
    /// blits. Returns `None` when the bridge is unallocated or configured for an opt-in HDR format
    /// (preventing `Rgba8Unorm` -> `Rgba16Float`/`Rgb10a2Unorm` copy mismatches); use
    /// [`Self::target_texture`] to inspect the allocated texture in any [`DisplayOutputMode`].
    #[must_use]
    pub fn texture(&self) -> Option<&wgpu::Texture> {
        if self.allocated_format == Some(wgpu::TextureFormat::Rgba8Unorm) {
            self.texture.as_ref()
        } else {
            None
        }
    }

    /// Access the allocated GPU-resident texture reference in any [`DisplayOutputMode`]
    /// (`Rgba8Unorm`, `Rgba16Float`, or `Rgb10a2Unorm`).
    #[must_use]
    pub fn target_texture(&self) -> Option<&wgpu::Texture> {
        self.texture.as_ref()
    }

    /// Access GPU-resident texture view reference if allocated.
    #[must_use]
    pub fn texture_view(&self) -> Option<&wgpu::TextureView> {
        self.view.as_ref()
    }

    /// Registered `egui::TextureId` if registered with `egui_wgpu::Renderer`.
    #[must_use]
    pub fn egui_texture_id(&self) -> Option<egui::TextureId> {
        self.egui_texture_id
    }

    /// Allocate or resize a GPU target for a native presenter or an egui viewport.
    pub fn ensure_target(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        let format = self.output_mode.texture_format();

        if self.texture.is_none()
            || self.width != w
            || self.height != h
            || self.allocated_format != Some(format)
        {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zero_copy_viewport_texture"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: self.output_mode.view_formats(),
            });

            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("zero_copy_viewport_view"),
                format: Some(format),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
                usage: None,
            });

            self.texture = Some(texture);
            self.view = Some(view);
            self.width = w;
            self.height = h;
            self.allocated_format = Some(format);
            self.egui_target_dirty = true;
        }
    }

    /// Register or resize the native viewport texture in egui.
    pub fn register_or_update_in_egui_wgpu(
        &mut self,
        wgpu_renderer: &mut egui_wgpu::Renderer,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> egui::TextureId {
        self.ensure_target(device, width, height);
        if self.egui_target_dirty {
            let view = self.view.as_ref().expect("allocated viewport target");
            if let Some(id) = self.egui_texture_id {
                wgpu_renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    view,
                    wgpu::FilterMode::Linear,
                    id,
                );
            } else {
                let id =
                    wgpu_renderer.register_native_texture(device, view, wgpu::FilterMode::Linear);
                self.egui_texture_id = Some(id);
            }

            self.egui_target_dirty = false;
        }
        self.egui_texture_id
            .expect("egui texture id must be initialized")
    }

    /// Render directly into the registered GPU-resident native texture view.
    ///
    /// Executes the provided render pass callback directly targeting the zero-copy texture,
    /// with zero CPU memory staging buffer copies.
    pub fn render_3d_into_native_texture<F>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        clear_color: Option<wgpu::Color>,
        draw_fn: F,
    ) -> Result<(), RenderHardwareError>
    where
        F: FnOnce(&mut wgpu::RenderPass<'_>),
    {
        let view = self
            .view
            .as_ref()
            .ok_or(RenderHardwareError::InvalidDimensions(
                self.width,
                self.height,
            ))?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("zero_copy_render_encoder"),
        });

        {
            let load_op = match clear_color {
                Some(c) => wgpu::LoadOp::Clear(c),
                None => wgpu::LoadOp::Load,
            };

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zero_copy_native_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: load_op,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            draw_fn(&mut pass);
        }

        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Resolve a pre-tonemap linear Rec.709 HDR (`Rgba16Float`) scene texture view directly into
    /// this bridge's GPU target using the active [`DisplayOutputMode`] (`MacOsEdr16`,
    /// `Hdr10Pq10` ST.2084 PQ + BT.2020, `WindowsScRgb16`, or `Sdr8`), preserving super-white
    /// highlights (`> 1.0`) with zero SDR clamping, zero staging allocation, and zero CPU readbacks.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_linear_hdr_view_to_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_hdr_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        sdr_white_nits: f32,
        exposure: f32,
    ) -> Result<(), RenderHardwareError> {
        let safe_exposure = if exposure.is_finite() && exposure > 0.0 {
            exposure
        } else {
            1.0
        };
        self.resolve_view_to_target(
            device,
            queue,
            src_hdr_view,
            width,
            height,
            sdr_white_nits,
            true,
            safe_exposure,
        )
    }

    /// Resolve an SDR (`Rgba8Unorm`) source texture view directly into this bridge's GPU target
    /// using the active [`DisplayOutputMode`] (`MacOsEdr16`, `Hdr10Pq10` ST.2084 PQ + BT.2020,
    /// `WindowsScRgb16`, or `Sdr8`) with zero CPU readbacks and zero format-mismatch copies.
    pub fn resolve_sdr_view_to_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_sdr_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        sdr_white_nits: f32,
    ) -> Result<(), RenderHardwareError> {
        self.resolve_view_to_target(
            device,
            queue,
            src_sdr_view,
            width,
            height,
            sdr_white_nits,
            false,
            1.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_view_to_target(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        sdr_white_nits: f32,
        src_is_linear_hdr: bool,
        exposure: f32,
    ) -> Result<(), RenderHardwareError> {
        self.ensure_target(device, width, height);
        let format = self.output_mode.texture_format();

        let needs_rebuild = self
            .hdr_resolve
            .as_ref()
            .is_none_or(|p| p.format != format);
        if needs_rebuild {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("zero_copy_hdr_resolve_shader"),
                source: wgpu::ShaderSource::Wgsl(HDR_DISPLAY_RESOLVE_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("zero_copy_hdr_resolve_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("zero_copy_hdr_resolve_layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("zero_copy_hdr_resolve_pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("zero_copy_hdr_resolve_sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            });
            let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zero_copy_hdr_resolve_uniform"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.hdr_resolve = Some(HdrResolvePipeline {
                format,
                pipeline,
                bgl,
                sampler,
                uniform_buf,
            });
        }

        let mode_id = match self.output_mode {
            DisplayOutputMode::Sdr8 => 0.0_f32,
            DisplayOutputMode::MacOsEdr16 => 1.0_f32,
            DisplayOutputMode::Hdr10Pq10 => 2.0_f32,
            DisplayOutputMode::WindowsScRgb16 => 3.0_f32,
        };
        let white_nits = if sdr_white_nits.is_finite() && sdr_white_nits > 0.0 {
            sdr_white_nits
        } else {
            203.0
        };
        let src_flag = if src_is_linear_hdr { 1.0_f32 } else { 0.0_f32 };
        let resolve = self.hdr_resolve.as_ref().expect("hdr resolve pipeline");
        let params: [f32; 4] = [mode_id, white_nits, src_flag, exposure];
        queue.write_buffer(&resolve.uniform_buf, 0, bytemuck::bytes_of(&params));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("zero_copy_hdr_resolve_bg"),
            layout: &resolve.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&resolve.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: resolve.uniform_buf.as_entire_binding(),
                },
            ],
        });

        let view = self
            .view
            .as_ref()
            .ok_or(RenderHardwareError::InvalidDimensions(
                self.width,
                self.height,
            ))?;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("zero_copy_hdr_resolve_encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("zero_copy_hdr_resolve_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&resolve.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Verification-only synchronous CPU readback of the GPU-resident tonemapped `Rgba8Unorm`
    /// viewport target.
    ///
    /// This is **not** part of any render path: it copies the texture into a staging buffer and
    /// blocks in [`crate::gpu_scratch::map_and_wait_read_buffers`]. Call it after a timed /
    /// readback-free frame loop for golden images, hashes and pixel diffs.
    pub fn readback_rgba8(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, RenderHardwareError> {
        if self.output_mode != DisplayOutputMode::Sdr8 {
            return Err(RenderHardwareError::Execution(format!(
                "readback_rgba8 requires DisplayOutputMode::Sdr8, active mode is {:?}",
                self.output_mode
            )));
        }
        let Some(texture) = self.texture.as_ref() else {
            return Err(RenderHardwareError::InvalidDimensions(
                self.width,
                self.height,
            ));
        };
        let w = self.width.max(1);
        let h = self.height.max(1);
        let unpadded = w * 4;
        let padded = crate::gpu_scratch::align_up_u32(unpadded, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("zero_copy_verify_readback_staging"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("zero_copy_verify_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        crate::gpu_scratch::map_and_wait_read_buffers(device, &[&staging])?;
        let slice = staging.slice(..);
        let mapped = slice.get_mapped_range().map_err(|e| {
            RenderHardwareError::Execution(format!("zero-copy viewport readback map failed: {e}"))
        })?;
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h {
            let start = (row * padded) as usize;
            out.extend_from_slice(&mapped[start..start + unpadded as usize]);
        }
        drop(mapped);
        staging.unmap();
        Ok(out)
    }
}

/// Standalone 120Hz swapchain presenter managing `wgpu::Surface` configuration and frame acquisition.
///
/// Handles opt-in HDR10/PQ, macOS EDR, Windows scRGB, VRR (`Immediate`/`Mailbox`/`Fifo`) selection,
/// automatic swapchain resizing, and transparent recovery from `SurfaceError::Outdated` and
/// `SurfaceError::Lost`.
#[derive(Debug)]
pub struct SurfaceSwapchainPresenter<'window> {
    surface: wgpu::Surface<'window>,
    config: wgpu::SurfaceConfiguration,
    target_present_mode: wgpu::PresentMode,
    output_mode: DisplayOutputMode,
    vrr_preference: VrrPresentPreference,
    fell_back_to_sdr: bool,
    is_low_latency: bool,
}

/// Swapchain presentation and acquisition errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SurfaceError {
    #[error("Surface outdated")]
    Outdated,
    #[error("Surface lost")]
    Lost,
    #[error("Surface timeout")]
    Timeout,
    #[error("Surface occluded")]
    Occluded,
    #[error("Surface validation error")]
    Validation,
}

impl<'window> SurfaceSwapchainPresenter<'window> {
    /// Create and configure a swapchain presenter for a window surface in default SDR mode.
    ///
    /// If `low_latency_120hz` is enabled, prioritizes uncapped triple-buffering `PresentMode::Mailbox`
    /// or low-latency `Fifo` with single frame latency (latency = 1).
    #[must_use]
    pub fn new(
        surface: wgpu::Surface<'window>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        low_latency_120hz: bool,
    ) -> Self {
        let vrr = if low_latency_120hz {
            VrrPresentPreference::LowLatencyMailbox
        } else {
            VrrPresentPreference::Vsync
        };
        Self::new_with_output(
            surface,
            adapter,
            device,
            width,
            height,
            DisplayOutputMode::Sdr8,
            vrr,
        )
    }

    /// Create and configure a swapchain presenter with an opt-in [`DisplayOutputMode`] (SDR,
    /// macOS EDR, HDR10/PQ, or Windows scRGB) and [`VrrPresentPreference`].
    ///
    /// Automatically falls back to [`DisplayOutputMode::Sdr8`] if the surface capabilities do not
    /// advertise the requested HDR format and color space.
    #[must_use]
    pub fn new_with_output(
        surface: wgpu::Surface<'window>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        requested_mode: DisplayOutputMode,
        vrr: VrrPresentPreference,
    ) -> Self {
        let caps = surface.get_capabilities(adapter);
        let resolved = resolve_surface_output(&caps, requested_mode, vrr);

        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: resolved.format,
            width: width.max(1),
            height: height.max(1),
            present_mode: resolved.present_mode,
            desired_maximum_frame_latency: resolved.desired_maximum_frame_latency,
            alpha_mode,
            view_formats: vec![],
            color_space: resolved.color_space,
        };

        surface.configure(device, &config);

        Self {
            surface,
            config,
            target_present_mode: resolved.present_mode,
            output_mode: resolved.mode,
            vrr_preference: vrr,
            fell_back_to_sdr: resolved.fell_back_to_sdr,
            is_low_latency: !matches!(vrr, VrrPresentPreference::Vsync),
        }
    }

    /// Resize swapchain when window dimensions change.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.config.width != w || self.config.height != h {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(device, &self.config);
        }
    }

    /// Acquire the next surface texture for rendering.
    ///
    /// Automatically detects and recovers from `SurfaceError::Outdated` or `SurfaceError::Lost`
    /// by re-configuring the surface and retrying acquisition once.
    pub fn acquire_frame(
        &mut self,
        device: &wgpu::Device,
    ) -> Result<wgpu::SurfaceTexture, SurfaceError> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Ok(frame),
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(device, &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Ok(frame),
                    wgpu::CurrentSurfaceTexture::Outdated => Err(SurfaceError::Outdated),
                    wgpu::CurrentSurfaceTexture::Lost => Err(SurfaceError::Lost),
                    wgpu::CurrentSurfaceTexture::Timeout => Err(SurfaceError::Timeout),
                    wgpu::CurrentSurfaceTexture::Occluded => Err(SurfaceError::Occluded),
                    wgpu::CurrentSurfaceTexture::Validation => Err(SurfaceError::Validation),
                }
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(device, &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Ok(frame),
                    wgpu::CurrentSurfaceTexture::Outdated => Err(SurfaceError::Outdated),
                    wgpu::CurrentSurfaceTexture::Lost => Err(SurfaceError::Lost),
                    wgpu::CurrentSurfaceTexture::Timeout => Err(SurfaceError::Timeout),
                    wgpu::CurrentSurfaceTexture::Occluded => Err(SurfaceError::Occluded),
                    wgpu::CurrentSurfaceTexture::Validation => Err(SurfaceError::Validation),
                }
            }
            wgpu::CurrentSurfaceTexture::Timeout => Err(SurfaceError::Timeout),
            wgpu::CurrentSurfaceTexture::Occluded => Err(SurfaceError::Occluded),
            wgpu::CurrentSurfaceTexture::Validation => Err(SurfaceError::Validation),
        }
    }

    /// Present a rendered frame to the physical display via the GPU queue.
    pub fn present(&self, queue: &wgpu::Queue, frame: wgpu::SurfaceTexture) {
        queue.present(frame);
    }

    /// Change presentation mode (e.g. Fifo vs Mailbox vs Immediate).
    pub fn set_present_mode(&mut self, device: &wgpu::Device, mode: wgpu::PresentMode) {
        self.config.present_mode = mode;
        self.target_present_mode = mode;
        self.surface.configure(device, &self.config);
    }

    /// Surface reference.
    #[must_use]
    pub fn surface(&self) -> &wgpu::Surface<'window> {
        &self.surface
    }

    /// SurfaceConfiguration reference.
    #[must_use]
    pub fn config(&self) -> &wgpu::SurfaceConfiguration {
        &self.config
    }

    /// Surface texture format.
    #[must_use]
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Active presentation mode.
    #[must_use]
    pub fn present_mode(&self) -> wgpu::PresentMode {
        self.config.present_mode
    }

    /// Current width and height.
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Whether low-latency 120Hz mode is enabled.
    #[must_use]
    pub fn is_low_latency(&self) -> bool {
        self.is_low_latency
    }

    /// Active resolved display output mode.
    #[must_use]
    pub fn output_mode(&self) -> DisplayOutputMode {
        self.output_mode
    }

    /// Active surface color space.
    #[must_use]
    pub fn color_space(&self) -> wgpu::SurfaceColorSpace {
        self.config.color_space
    }

    /// Requested VRR presentation preference.
    #[must_use]
    pub fn vrr_preference(&self) -> VrrPresentPreference {
        self.vrr_preference
    }

    /// Whether an HDR request cleanly fell back to [`DisplayOutputMode::Sdr8`].
    #[must_use]
    pub fn fell_back_to_sdr(&self) -> bool {
        self.fell_back_to_sdr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;

    #[test]
    fn test_zero_copy_viewport_bridge_default() {
        let bridge = ZeroCopyViewportBridge::new();
        assert_eq!(bridge.width(), 0);
        assert_eq!(bridge.height(), 0);
        assert_eq!(bridge.dimensions(), (0, 0));
        assert!(bridge.texture().is_none());
        assert!(bridge.texture_view().is_none());
        assert!(bridge.egui_texture_id().is_none());
    }

    #[test]
    fn test_zero_copy_viewport_invalid_dimensions_error() {
        let device_wrapper = WgpuRenderDevice::new_or_fallback();
        if let (Some(device), Some(queue)) = (device_wrapper.device(), device_wrapper.queue()) {
            let bridge = ZeroCopyViewportBridge::new();
            let res = bridge.render_3d_into_native_texture(device, queue, None, |_pass| {});
            assert!(
                res.is_err(),
                "Rendering into unallocated bridge must fail with InvalidDimensions"
            );
        }
    }

    #[test]
    fn test_zero_copy_viewport_bridge_hardware_egui_registration() {
        let device_wrapper = WgpuRenderDevice::new_or_fallback();
        if !device_wrapper.is_hardware_accelerated() {
            return;
        }

        let device = device_wrapper.device().expect("device");
        let queue = device_wrapper.queue().expect("queue");

        let mut wgpu_renderer = egui_wgpu::Renderer::new(
            device,
            wgpu::TextureFormat::Rgba8Unorm,
            egui_wgpu::RendererOptions::default(),
        );

        let mut bridge = ZeroCopyViewportBridge::new();

        // 1. First registration
        let id1 = bridge.register_or_update_in_egui_wgpu(&mut wgpu_renderer, device, 320, 240);
        assert_eq!(bridge.dimensions(), (320, 240));
        assert!(bridge.texture().is_some());
        assert!(bridge.texture_view().is_some());
        assert_eq!(bridge.egui_texture_id(), Some(id1));

        // 2. Direct GPU render pass without CPU staging readback
        let render_res = bridge.render_3d_into_native_texture(
            device,
            queue,
            Some(wgpu::Color {
                r: 0.1,
                g: 0.2,
                b: 0.3,
                a: 1.0,
            }),
            |_pass| {},
        );
        assert!(render_res.is_ok(), "Direct 3D render pass must succeed");

        // 3. Resize: TextureId must be preserved in-place
        let id2 = bridge.register_or_update_in_egui_wgpu(&mut wgpu_renderer, device, 640, 480);
        assert_eq!(id1, id2, "egui TextureId must be reused across resizes");
        assert_eq!(bridge.dimensions(), (640, 480));
    }

    #[test]
    fn test_surface_error_variants_and_display() {
        let err_outdated = SurfaceError::Outdated;
        assert_eq!(format!("{err_outdated}"), "Surface outdated");

        let err_lost = SurfaceError::Lost;
        assert_eq!(format!("{err_lost}"), "Surface lost");

        let err_timeout = SurfaceError::Timeout;
        assert_eq!(format!("{err_timeout}"), "Surface timeout");

        let err_occluded = SurfaceError::Occluded;
        assert_eq!(format!("{err_occluded}"), "Surface occluded");

        let err_val = SurfaceError::Validation;
        assert_eq!(format!("{err_val}"), "Surface validation error");
    }

    #[test]
    fn test_st2084_pq_and_bt2020_round_trip_1000_to_10000_nits_zero_non_finite() {
        let sample_nits = [
            0.0_f32, 0.5, 18.0, 80.0, 203.0, 500.0, 1_000.0, 4_000.0, 10_000.0,
        ];
        let mut non_finite = 0usize;

        for &nits in &sample_nits {
            let pq = st2084_pq_encode_channel(nits);
            let rt = st2084_pq_decode_channel(pq);
            if !pq.is_finite() || !rt.is_finite() {
                non_finite += 1;
            }
            assert!((0.0..=1.0).contains(&pq), "PQ out of bounds for {nits}: {pq}");
            let tol = (nits * 1e-4).max(1e-3);
            assert!(
                (rt - nits).abs() <= tol,
                "PQ round-trip mismatch at {nits} nits: pq={pq}, rt={rt}"
            );
        }

        // Verify 1,000-nit and 10,000-nit peak headroom in PQ code space
        let pq_1000 = st2084_pq_encode_channel(1_000.0);
        let pq_10000 = st2084_pq_encode_channel(10_000.0);
        assert!(pq_1000 > 0.74 && pq_1000 < 0.76, "1000 nits PQ ~= 0.7518, got {pq_1000}");
        assert!((pq_10000 - 1.0).abs() < 1e-5, "10000 nits PQ must be 1.0, got {pq_10000}");

        // Full Rec.709 -> BT.2020 -> ST.2084 PQ -> BT.2020 -> Rec.709 round-trip at 1000 & 10000 nits
        let sdr_white_nits = 203.0_f32;
        let test_colors = [
            [1.0, 1.0, 1.0],
            [1_000.0 / sdr_white_nits, 800.0 / sdr_white_nits, 400.0 / sdr_white_nits],
            [10_000.0 / sdr_white_nits, 10_000.0 / sdr_white_nits, 10_000.0 / sdr_white_nits],
            [0.8, 0.2, 0.1],
            [0.1, 0.9, 0.3],
            [0.05, 0.15, 0.95],
        ];
        for rgb in test_colors {
            let bt2020 = linear_rec709_to_bt2020(rgb);
            let rec709 = linear_bt2020_to_rec709(bt2020);
            let pq = encode_linear_rec709_to_hdr10_pq(rgb, sdr_white_nits);
            let decoded = decode_hdr10_pq_to_linear_rec709(pq, sdr_white_nits);
            for c in 0..3 {
                if !bt2020[c].is_finite()
                    || !rec709[c].is_finite()
                    || !pq[c].is_finite()
                    || !decoded[c].is_finite()
                {
                    non_finite += 1;
                }
                let mat_tol = (rgb[c].abs() * 1e-4).max(1e-4);
                assert!(
                    (rec709[c] - rgb[c]).abs() <= mat_tol,
                    "BT.2020 matrix round-trip failed for {rgb:?}: got {rec709:?}"
                );
                let pq_tol = (rgb[c].abs() * 1e-3).max(1e-3);
                assert!(
                    (decoded[c] - rgb[c]).abs() <= pq_tol,
                    "HDR10 PQ round-trip failed for {rgb:?}: got {decoded:?}"
                );
            }
        }

        // Edge-case sanitization: NaN / +/-Inf / negative values never produce non-finite output
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -42.0] {
            let pq = st2084_pq_encode([bad, bad, bad]);
            let dec = st2084_pq_decode([bad, bad, bad]);
            let m = linear_rec709_to_bt2020([bad, 1.0, bad]);
            for v in pq.into_iter().chain(dec).chain(m) {
                if !v.is_finite() {
                    non_finite += 1;
                }
            }
        }

        assert_eq!(non_finite, 0, "HDR10/PQ math must never emit non-finite values");
    }

    #[test]
    fn test_surface_output_resolution_hdr_modes_vrr_and_sdr_fallback() {
        let sdr_only_caps = wgpu::SurfaceCapabilities {
            formats: vec![wgpu::TextureFormat::Bgra8UnormSrgb],
            format_capabilities: vec![wgpu::SurfaceFormatCapabilities {
                format: wgpu::TextureFormat::Bgra8UnormSrgb,
                color_spaces: wgpu::SurfaceColorSpaces::SRGB,
            }],
            present_modes: vec![wgpu::PresentMode::Fifo],
            alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
            usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
        };

        // Every HDR mode must fall back cleanly to Sdr8 when surface lacks HDR capabilities
        for hdr_mode in [
            DisplayOutputMode::MacOsEdr16,
            DisplayOutputMode::Hdr10Pq10,
            DisplayOutputMode::WindowsScRgb16,
        ] {
            let resolved = resolve_surface_output(
                &sdr_only_caps,
                hdr_mode,
                VrrPresentPreference::VrrImmediate,
            );
            assert_eq!(resolved.mode, DisplayOutputMode::Sdr8);
            assert_eq!(resolved.format, wgpu::TextureFormat::Bgra8UnormSrgb);
            assert_eq!(resolved.color_space, wgpu::SurfaceColorSpace::Auto);
            assert_eq!(resolved.present_mode, wgpu::PresentMode::Fifo);
            assert!(resolved.fell_back_to_sdr);
        }

        let hdr_vrr_caps = wgpu::SurfaceCapabilities {
            formats: vec![
                wgpu::TextureFormat::Bgra8UnormSrgb,
                wgpu::TextureFormat::Rgba16Float,
            ],
            format_capabilities: vec![
                wgpu::SurfaceFormatCapabilities {
                    format: wgpu::TextureFormat::Bgra8UnormSrgb,
                    color_spaces: wgpu::SurfaceColorSpaces::SRGB,
                },
                wgpu::SurfaceFormatCapabilities {
                    format: wgpu::TextureFormat::Rgba16Float,
                    color_spaces: wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
                },
                wgpu::SurfaceFormatCapabilities {
                    format: wgpu::TextureFormat::Rgb10a2Unorm,
                    color_spaces: wgpu::SurfaceColorSpaces::BT2100_PQ,
                },
            ],
            present_modes: vec![
                wgpu::PresentMode::Fifo,
                wgpu::PresentMode::Mailbox,
                wgpu::PresentMode::Immediate,
            ],
            alpha_modes: vec![wgpu::CompositeAlphaMode::Opaque],
            usages: wgpu::TextureUsages::RENDER_ATTACHMENT,
        };

        let edr = resolve_surface_output(
            &hdr_vrr_caps,
            DisplayOutputMode::MacOsEdr16,
            VrrPresentPreference::VrrImmediate,
        );
        assert_eq!(edr.mode, DisplayOutputMode::MacOsEdr16);
        assert_eq!(edr.format, wgpu::TextureFormat::Rgba16Float);
        assert_eq!(edr.color_space, wgpu::SurfaceColorSpace::ExtendedSrgbLinear);
        assert_eq!(edr.present_mode, wgpu::PresentMode::Immediate);
        assert_eq!(edr.desired_maximum_frame_latency, 1);
        assert!(!edr.fell_back_to_sdr);

        let pq = resolve_surface_output(
            &hdr_vrr_caps,
            DisplayOutputMode::Hdr10Pq10,
            VrrPresentPreference::LowLatencyMailbox,
        );
        assert_eq!(pq.mode, DisplayOutputMode::Hdr10Pq10);
        assert_eq!(pq.format, wgpu::TextureFormat::Rgb10a2Unorm);
        assert_eq!(pq.color_space, wgpu::SurfaceColorSpace::Bt2100Pq);
        assert_eq!(pq.present_mode, wgpu::PresentMode::Mailbox);
        assert!(!pq.fell_back_to_sdr);

        let scrgb = resolve_surface_output(
            &hdr_vrr_caps,
            DisplayOutputMode::WindowsScRgb16,
            VrrPresentPreference::Vsync,
        );
        assert_eq!(scrgb.mode, DisplayOutputMode::WindowsScRgb16);
        assert_eq!(scrgb.format, wgpu::TextureFormat::Rgba16Float);
        assert_eq!(scrgb.color_space, wgpu::SurfaceColorSpace::ExtendedSrgbLinear);
        assert_eq!(scrgb.present_mode, wgpu::PresentMode::Fifo);
        assert_eq!(scrgb.desired_maximum_frame_latency, 2);
        assert!(!scrgb.fell_back_to_sdr);
    }

    #[test]
    fn test_zero_copy_viewport_bridge_opt_in_hdr_modes() {
        let mut bridge = ZeroCopyViewportBridge::with_output_mode(DisplayOutputMode::MacOsEdr16);
        assert_eq!(bridge.output_mode(), DisplayOutputMode::MacOsEdr16);
        assert_eq!(bridge.texture_format(), wgpu::TextureFormat::Rgba16Float);

        bridge.set_output_mode(DisplayOutputMode::Hdr10Pq10);
        assert_eq!(bridge.texture_format(), wgpu::TextureFormat::Rgb10a2Unorm);

        let device_wrapper = WgpuRenderDevice::new_or_fallback();
        if let (Some(device), Some(queue)) = (device_wrapper.device(), device_wrapper.queue()) {
            bridge.ensure_target(device, 64, 64);
            assert!(
                bridge.texture().is_none(),
                "HDR bridge must not expose Rgba8Unorm copy target via texture()"
            );
            assert_eq!(
                bridge.target_texture().expect("hdr10 texture").format(),
                wgpu::TextureFormat::Rgb10a2Unorm
            );
            assert!(bridge.readback_rgba8(device, queue).is_err());

            bridge.set_output_mode(DisplayOutputMode::MacOsEdr16);
            bridge.ensure_target(device, 64, 64);
            assert!(bridge.texture().is_none());
            assert_eq!(
                bridge.target_texture().expect("edr16 texture").format(),
                wgpu::TextureFormat::Rgba16Float
            );
        }
    }

    #[test]
    fn test_resolve_linear_hdr_preserves_super_white_and_pq_encoding() {
        use crate::gaussian_causal_splats::{f16_to_f32, f32_to_f16};

        let wrapper = WgpuRenderDevice::new_or_fallback();
        if !wrapper.is_hardware_accelerated() {
            return;
        }
        let (Some(device), Some(queue)) = (wrapper.device(), wrapper.queue()) else {
            return;
        };

        // 4x4 super-white linear Rec.709 HDR source (4.0, 2.0, 1.0, 1.0) -> 812, 406, 203 nits.
        let src_rgb = [4.0_f32, 2.0, 1.0];
        let src_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_super_white_hdr_src"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let px_f16: [u16; 4] = [
            f32_to_f16(src_rgb[0]),
            f32_to_f16(src_rgb[1]),
            f32_to_f16(src_rgb[2]),
            f32_to_f16(1.0),
        ];
        let mut src_bytes = Vec::with_capacity(4 * 4 * 8);
        for _ in 0..16 {
            src_bytes.extend_from_slice(bytemuck::bytes_of(&px_f16));
        }
        queue.write_texture(
            src_tex.as_image_copy(),
            &src_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * 8),
                rows_per_image: Some(4),
            },
            wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let read_first_texel = |tex: &wgpu::Texture, bytes_per_pixel: u32| -> Vec<u8> {
            let row_pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test_hdr_resolve_rb"),
                size: u64::from(row_pitch) * 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_hdr_resolve_rb_enc"),
            });
            enc.copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row_pitch),
                        rows_per_image: Some(4),
                    },
                },
                wgpu::Extent3d {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(Some(enc.finish()));
            crate::gpu_scratch::map_and_wait_read_buffers(device, &[&buf])
                .expect("readback HDR resolve output");
            let slice = buf.slice(..);
            let mapped = slice.get_mapped_range().expect("map HDR readback");
            let result = mapped[..bytes_per_pixel as usize].to_vec();
            drop(mapped);
            buf.unmap();
            result
        };

        let sdr_white_nits = 203.0_f32;
        let expected_pq = encode_linear_rec709_to_hdr10_pq(src_rgb, sdr_white_nits);

        // 1. macOS EDR: preserves super-white > 1.0 linearly.
        let mut edr = ZeroCopyViewportBridge::with_output_mode(DisplayOutputMode::MacOsEdr16);
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        edr.resolve_linear_hdr_view_to_target(device, queue, &src_view, 4, 4, sdr_white_nits, 1.0)
            .expect("EDR resolve");
        assert!(pollster::block_on(guard.pop()).is_none());
        let edr_bytes = read_first_texel(edr.target_texture().expect("edr target"), 8);
        let edr_px: [u16; 4] = *bytemuck::from_bytes(&edr_bytes);
        assert!(
            (f16_to_f32(edr_px[0]) - 4.0).abs() < 0.02,
            "EDR must preserve super-white R=4.0, got {}",
            f16_to_f32(edr_px[0])
        );
        assert!((f16_to_f32(edr_px[1]) - 2.0).abs() < 0.02);

        // 2. Windows scRGB: 1.0 = 80 nits, so linear 4.0 at 203 nits white = 10.15.
        let mut scrgb = ZeroCopyViewportBridge::with_output_mode(DisplayOutputMode::WindowsScRgb16);
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        scrgb
            .resolve_linear_hdr_view_to_target(device, queue, &src_view, 4, 4, sdr_white_nits, 1.0)
            .expect("scRGB resolve");
        assert!(pollster::block_on(guard.pop()).is_none());
        let scrgb_bytes = read_first_texel(scrgb.target_texture().expect("scrgb target"), 8);
        let scrgb_px: [u16; 4] = *bytemuck::from_bytes(&scrgb_bytes);
        let expected_scrgb_r = 4.0 * (sdr_white_nits / 80.0);
        assert!(
            (f16_to_f32(scrgb_px[0]) - expected_scrgb_r).abs() < 0.05,
            "scRGB must scale super-white to {expected_scrgb_r}, got {}",
            f16_to_f32(scrgb_px[0])
        );

        // 3. HDR10 PQ: BT.2020 + ST.2084 PQ encodes super-white above SDR white (~0.581).
        let mut hdr10 = ZeroCopyViewportBridge::with_output_mode(DisplayOutputMode::Hdr10Pq10);
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        hdr10
            .resolve_linear_hdr_view_to_target(device, queue, &src_view, 4, 4, sdr_white_nits, 1.0)
            .expect("HDR10 PQ resolve");
        assert!(pollster::block_on(guard.pop()).is_none());
        let pq_bytes = read_first_texel(hdr10.target_texture().expect("hdr10 target"), 4);
        let packed = u32::from_le_bytes(pq_bytes.try_into().expect("4 bytes"));
        let r_pq = (packed & 0x3ff) as f32 / 1023.0;
        let g_pq = ((packed >> 10) & 0x3ff) as f32 / 1023.0;
        let b_pq = ((packed >> 20) & 0x3ff) as f32 / 1023.0;
        assert!(
            r_pq > 0.65 && (r_pq - expected_pq[0]).abs() < 0.01,
            "HDR10 R PQ mismatch: expected {}, got {r_pq}",
            expected_pq[0]
        );
        assert!((g_pq - expected_pq[1]).abs() < 0.01);
        assert!((b_pq - expected_pq[2]).abs() < 0.01);
    }
}
